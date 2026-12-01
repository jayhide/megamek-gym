"""A skid into a unit (accidental charge): the sim against Java's dice (no JVM).

``TestAgainstJava`` replays every stored Java move whose skid met a unit in
the way (tests/data/skid_unit_states.json.gz, built by
tools/validation/skid_unit_states.py from dual-bot games on City (Downtown)
and BattleForce 2 with megamek branch ``rl-skid-charge-log``, which logs the
avoid roll and the charge's to-hit roll) through ``Game._execute_move`` on
Java's dice in the roll log's order, on Java's path, and compares both units
afterwards, exactly. ``TestSeededErrors`` shows that the replay notices a rule
changed by one point.
"""

from collections import Counter, deque
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.pytest_plugin import megamek_dir_for
from megamek_gym.sim import firing, melee
from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.game import Game
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.reconstruct import reconstruct_unit
from tests.sim_validation.test_unit_template import _java_slot_label, _sim_slot_label
from megamek_gym.sim.movement import skid_checks
from tools.validation.skid_unit_states import FIXTURE, SKID_KINDS, SKID_TRIGGER, load_fixture

LOCUST = "Locust LCT-1V"
#: Java ToHitData.HIT_* / SIDE_* of the skid_charge record
JAVA_TABLE = {0: "normal", 1: "punch", 2: "kick"}
JAVA_SIDE = {0: "front", 1: "rear", 2: "left", 3: "right"}


def _split(total):
    a = min(6, total - 1)
    return [a, total - a]


class _JavaDice(ReplayRng):
    """Java's dice of one move in the roll log's order. A ``("fall", id,
    facing)`` entry is the direction die of a fall of unit *id*, stored as the
    facing Java's unit had after it: the sim draws ``randint(0, 5)`` for the
    offset from the unit's facing at that moment."""

    def __init__(self, rolls, units):
        super().__init__(rolls)
        self.units = units

    def randint(self, a, b):
        if self.index < len(self.rolls) and isinstance(self.rolls[self.index], tuple):
            _tag, eid, facing = self.rolls[self.index]
            self.index += 1
            assert (a, b) == (0, 5), "a 2d6 die where Java rolled the fall direction"
            return (facing - self.units[eid].facing) % 6
        return super().randint(a, b)


def _dice(log):
    """Every die of the roll log, in Java's order (``seq``)."""
    events = [(p["seq"], "psr", p) for p in log["psrs"]]
    events += [(h["seq"], "hit", h) for h in log["hit_locations"]]
    events += [(c["seq"], "crew", c) for c in log["crew_rolls"]]
    events += [(p["seq"], "skid", p) for p in log["physical_attacks"]
               if p["attack_type"] in SKID_KINDS]
    # a critical roll's record is written once its hits are applied, before
    # any die after it (the slot dice are not in the log: ``_java_crits``)
    events += [(c["seq"], "crit", c) for c in log["crits"]]
    # a hull-breach roll (a location without armor in water): 2d6
    events += [(b["seq"], "breach", b) for b in log["breaches"] if b["roll"] >= 0]
    out = []
    for _seq, kind, e in sorted(events, key=lambda t: t[0]):
        if kind == "crew" and e["roll"] < 0:
            continue                    # an automatic roll: no dice
        if kind == "crew" and e["kind"] == "wake_up":
            continue                    # the END phase's (a record that reaches the next round)
        if kind == "skid":
            if e["to_hit_roll"] >= 0:
                out += _split(e["to_hit_roll"])
            continue
        if kind == "hit" and e["table"] in ("kick", "punch"):
            out.append(e["roll"])       # 1d6 tables
            continue
        if kind == "psr" and e["roll"] < 0:
            continue
        out += _split(e["roll"])
        if kind == "psr" and not e["passed"]:
            out.append(("fall", e["entity_id"], e["fall_facing"]))
    return out


def _armor(java_unit):
    """Java's armor / rear armor / internal structure per location, Java's
    negative markers of a destroyed location (``IArmorState``) as 0."""
    return {a["location"]: tuple(max(0, v) for v in (a["armor"], a.get("rear_armor") or 0,
                                                      a["internal"]))
            for a in java_unit["armor"]}


@lru_cache(maxsize=None)
def _board(megamek_dir, name):
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{name}.board")


def _name(u):
    return f"{u['chassis']} {u['model']}"


_SYSTEM_NAMES = {"Life Support", "Sensors", "Engine", "Hip", "Upper Leg", "Lower Leg",
                 "Foot", "Shoulder", "Upper Arm", "Lower Arm", "Hand"}


@contextmanager
def _java_crits(rec, errors):
    """The sim's critical hits land on the slots Java's record names: Java's
    roll is in the dice (``_dice``), the slot choice (Java's dice not logged)
    is taken from the record's ``crits_applied``, in order, per unit."""
    names = {u["id"]: {w["name"] for w in u["weapons"]} for u in (rec["before"], rec["other"])}
    queue = {}
    for c in sorted(rec["roll_log"]["crits"], key=lambda c: c["seq"]):
        queue.setdefault(c["entity_id"], deque()).extend(c["crits_applied"])
    orig = firing._apply_critical

    def apply_critical(target, loc, rng=None, board=None):
        q = queue.get(target.entity_id)
        if not q:
            errors.append(f"unit {target.entity_id}: a critical hit in {LOC_NAMES[loc]} "
                          "Java did not apply")
            return
        name = q.popleft()
        kind = ("system" if name in _SYSTEM_NAMES or name.endswith("Gyro")
                or name.endswith("Cockpit") else "equipment")
        label = _java_slot_label({"type": kind, "name": name}, names[target.entity_id])
        matches = [e for e in firing.critical_pool(target, loc)
                   if _sim_slot_label(e, target.template) == label]
        if not matches:
            errors.append(f"unit {target.entity_id}: Java's critical {name!r} not in the "
                          f"sim's {LOC_NAMES[loc]} pool")
            return
        firing._apply_critical_choice(target, loc, *matches[0], rng, board)

    firing._apply_critical = apply_critical
    try:
        yield queue
    finally:
        firing._apply_critical = orig


def replay(rec, megamek_dir, errors=None):
    """Play *rec*'s move in the sim on Java's dice; when the other unit had
    moved before it, the end-of-phase piloting rolls too (the next record is
    the next round). Returns (skidder, other, move info, dice left)."""
    board = _board(megamek_dir, rec["board"])
    before, other = rec["before"], rec["other"]
    game = Game(rl_unit_name=_name(before), opponent_unit_names=_name(other), board=board,
                rl_start=(before["x"], before["y"]), opp_starts=(other["x"], other["y"]))
    game.reset(seed=0)
    me = reconstruct_unit(before, _name(before))
    you = reconstruct_unit(other, _name(other))
    you.moved_this_phase = rec["other_done"]
    # the other unit's move this round (Java's delta_distance and the type of
    # its move, read from the game's records: the unit's observation has no
    # movement type)
    you.moved_hexes = other["delta_distance"]
    you.mp_used = other["mp_used"]
    you.movement_type = rec["other_movement_type"]
    game.rl_unit, game.opp_units = me, [you]
    move = dict(rec["move"], path=tuple(map(tuple, rec["move"]["path"])))
    game.rng = rng = _JavaDice(_dice(rec["roll_log"]), {me.entity_id: me, you.entity_id: you})
    errors = [] if errors is None else errors
    with _java_crits(rec, errors) as left:
        info = game._execute_move(me, [move], 0, (other["x"], other["y"]))
        if rec["other_done"] and not game._check_game_end():
            game._resolve_movement_end(info, [None])
    errors += [f"unit {eid}: Java's criticals {list(q)} not applied in the sim"
               for eid, q in left.items() if q]
    return me, you, info, rng.remaining


#: Java IEntityRemovalConditions.REMOVE_PUSHED
REMOVE_PUSHED = 0x0110


def _state_diffs(unit, after):
    tag = f"unit {unit.entity_id}"
    if after is None:
        return [] if unit.destroyed else [f"{tag}: gone in Java, not in the sim"]
    removal = after.get("removal_condition", 0)
    if removal:
        if not unit.destroyed or unit.pushed_off_board != (removal == REMOVE_PUSHED):
            return [f"{tag}: removed in Java ({removal:#x}), sim destroyed "
                    f"{unit.destroyed} pushed {unit.pushed_off_board}"]
        if removal == REMOVE_PUSHED:
            return []                   # Java's last hex is off the board
    diffs = []
    if unit.destroyed:
        diffs.append(f"{tag}: destroyed in the sim, not in Java")
    if (unit.x, unit.y) != (after["x"], after["y"]):
        diffs.append(f"{tag} hex sim {(unit.x, unit.y)} java {(after['x'], after['y'])}")
    if unit.facing != after["facing"] or unit.prone != after["prone"]:
        diffs.append(f"{tag} facing / prone sim {unit.facing, unit.prone} "
                     f"java {after['facing'], after['prone']}")
    java_armor = _armor(after)
    for loc in Location:
        if tuple(max(0, v) for v in unit.armor[loc]) != java_armor[LOC_NAMES[loc]]:
            diffs.append(f"{tag} {LOC_NAMES[loc]} sim {tuple(unit.armor[loc])} "
                         f"java {java_armor[LOC_NAMES[loc]]}")
    if unit.pilot_hits != after["crit_state"]["pilot_hits"]:
        diffs.append(f"{tag} pilot hits sim {unit.pilot_hits} "
                     f"java {after['crit_state']['pilot_hits']}")
    return diffs


def _java_rolls(rec):
    return [p for p in rec["roll_log"]["physical_attacks"] if p["attack_type"] in SKID_KINDS]


def check(rec, megamek_dir) -> tuple[str, list]:
    """Replay one record; (class, differences). The class names what Java
    did (avoid / charge hit / miss) and how the record compares."""
    diffs = []
    me, you, info, dice_left = replay(rec, megamek_dir, diffs)
    encs = info.get("skid_units", [])
    java = _java_rolls(rec)
    sim = []
    for e in encs:
        if "avoid" in e:
            a = e["avoid"]
            sim.append(("skid_avoid", a["target"] if a["roll"] is not None else None,
                        a["roll"] if a["roll"] is not None else -1, a["passed"]))
        if "charge" in e:
            c = e["charge"]
            sim.append(("skid_charge", c["tn"], c["roll"], c["hit"], c["table"], c["side"]))
    want = []
    for p in java:
        if p["attack_type"] == "skid_avoid":
            want.append(("skid_avoid", p["to_hit_tn"] if p["to_hit_roll"] >= 0 else None,
                         p["to_hit_roll"], p["hit"]))
        else:
            tbl, rest = p["hit_location"].split("/")
            side = rest.split("@")[0]
            tn = None if p["to_hit_tn"] == 2**31 - 1 else p["to_hit_tn"]
            want.append(("skid_charge", tn, p["to_hit_roll"], p["hit"],
                         JAVA_TABLE[int(tbl)], JAVA_SIDE[int(side)]))
    if sim != want:
        diffs.append(f"rolls sim {sim} java {want}")
    after = rec["after"]
    for unit in (me, you):
        diffs += _state_diffs(unit, after.get(str(unit.entity_id), after.get(unit.entity_id)))
    if dice_left:
        diffs.append(f"{dice_left} of Java's dice left")
    kind = "+".join("avoid" if w[0] == "skid_avoid" and w[3] else
                    "no avoid" if w[0] == "skid_avoid" else
                    "hit" if w[3] else "miss" for w in want)
    return kind, diffs


@pytest.fixture(scope="module")
def java_moves(request):
    try:
        megamek_dir = megamek_dir_for(request.config)
    except ValueError:
        megamek_dir = None
    if not megamek_dir or not FIXTURE.exists():
        pytest.skip("needs the megamek tree (board files) and the skid-into-unit fixture")
    return megamek_dir, load_fixture()


def _inside_building(megamek_dir, rec, unit):
    board = _board(megamek_dir, rec["board"])
    x, y = unit["x"], unit["y"]
    return board._bldg_cf[x][y] > 0 and unit["elevation"] < board._bldg_roof[x][y]


def _fall_hex_on_deck(megamek_dir, rec) -> bool:
    """Is the hex the skidder falls in (the one the failed step leaves) a
    bridge deck?"""
    board = _board(megamek_dir, rec["board"])
    b, m = rec["before"], rec["move"]
    path = tuple(map(tuple, m["path"]))
    checks = skid_checks(board, b["x"], b["y"], b["facing"], path, m["backward_mask"],
                         b["prone"])
    k = sum(1 for p in rec["roll_log"]["psrs"]
            if p["entity_id"] == b["id"] and p["trigger"] == SKID_TRIGGER and p["passed"])
    step = checks[k][0]
    x, y = (b["x"], b["y"]) if step == 0 else path[step - 1]
    return board.on_bridge_deck(x, y)


def _skip_reason(rec, megamek_dir):
    if any(_inside_building(megamek_dir, rec, u) for u in (rec["before"], rec["other"])):
        return "a unit inside a building"   # the sim has none (buildings port, B2)
    if any(e["kind"] == "skid_charge" for e in rec["roll_log"]["building_events"]):
        return "skid into a building"       # stops before it in the sim (buildings port, B2)
    if _fall_hex_on_deck(megamek_dir, rec):
        # the failed roll's fall in place from a bridge deck: Java's height runs
        # from the deck (lastElevation), the sim's is 0 (older than this port:
        # docs/sim-status.md "Skidding", BACKLOG "Fall heights the hull-breach
        # port left unchecked")
        return "skidder falls on the bridge deck"
    if rec["truncated"]:
        return "round cap"
    return None


class TestAgainstJava:

    def test_moves_replayed_on_javas_dice(self, java_moves):
        """Every move: Java's avoid and charge rolls (target numbers, hit
        table, side) and both units afterwards (hex, facing, prone, armor and
        internal structure of every location, pilot hits, removal from play),
        critical hits (Java's roll, the slots Java's record names), no die
        left or missing (the END phase's wake-up rolls of a move that is the
        last of its round are not played). Left out, counted: moves with a
        unit inside a building (the sim has none) or whose skid goes on into
        a building (it stops before it in the sim): the buildings port, B2;
        and the last move of a game cut at the round cap."""
        megamek_dir, recs = java_moves
        n = Counter()
        bad = []
        for r in recs:
            why = _skip_reason(r, megamek_dir)
            if why:
                n[f"skipped: {why}"] += 1
                continue
            kind, diffs = check(r, megamek_dir)
            if diffs:
                bad.append((r["id"], kind, diffs))
            n[kind] += 1
        assert not bad, bad[:10]
        assert dict(n) == {
            "avoid": 68, "miss": 56, "hit": 23, "no avoid+hit": 9, "no avoid+miss": 7,
            "skipped: a unit inside a building": 5, "skipped: skid into a building": 2,
            "skipped: skidder falls on the bridge deck": 2, "skipped: round cap": 2,
        }, dict(n)

    def test_fixture(self, java_moves):
        """174 moves from 279 dual-bot games (one more game stopped on Java's
        exception, ``skid_unit_states._play``): 87 avoid rolls (71 made), 103
        charges (34 hits)."""
        _, recs = java_moves
        assert len(recs) == 174
        kinds = Counter((p["attack_type"], p["hit"]) for r in recs for p in _java_rolls(r))
        assert kinds == {("skid_avoid", True): 71, ("skid_avoid", False): 16,
                         ("skid_charge", True): 34, ("skid_charge", False): 69}


class TestSeededErrors:
    """The replay notices a rule changed by one point (each control must fail
    on at least one stored move)."""

    def _failures(self, java_moves):
        megamek_dir, recs = java_moves
        n = 0
        for r in recs:
            if _skip_reason(r, megamek_dir):
                continue
            try:
                n += bool(check(r, megamek_dir)[1])
            except (IndexError, ValueError, AssertionError):
                n += 1                  # the dice ran out or went out of step
        return n

    def test_charge_target_number(self, java_moves, monkeypatch):
        orig = melee.skid_charge_to_hit

        def plus_one(*a, **k):
            tn, table, side = orig(*a, **k)
            return (None if tn is None else tn + 1), table, side
        monkeypatch.setattr(melee, "skid_charge_to_hit", plus_one)
        assert self._failures(java_moves) > 0

    def test_charge_damage(self, java_moves, monkeypatch):
        orig = melee.charge_damage
        monkeypatch.setattr(melee, "charge_damage",
                            lambda a, t, h: tuple(d + 1 for d in orig(a, t, h)))
        assert self._failures(java_moves) > 0

    def test_no_avoid_roll(self, java_moves, monkeypatch):
        """Every unit counted as moved: no avoid roll, rolls at phase end."""
        from megamek_gym.sim import game_movement
        orig = game_movement.MovementPhaseMixin._skid_into_unit

        def done(self, unit, other, *a):
            other.moved_this_phase = True
            return orig(self, unit, other, *a)
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_skid_into_unit", done)
        assert self._failures(java_moves) > 0

    def test_no_displacement(self, java_moves, monkeypatch):
        from megamek_gym.sim import game_movement
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_valid_displacement",
                            lambda self, unit, src, dest: False)
        assert self._failures(java_moves) > 0


# ---------------------------------------------------------------------------
# Rule tests without the fixture
# ---------------------------------------------------------------------------

def _road(width=10, height=10, extra=None):
    hexes = {(x, y): HexData(0, Terrain.ROAD, paved=True) for x in range(width)
             for y in range(height)}
    hexes.update(extra or {})
    return Board(width, height, hexes)


def _game(board, me_xy, you_xy, facing=0):
    g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=board,
             rl_start=me_xy, opp_starts=you_xy)
    g.reset(seed=1)
    g.rl_unit.x, g.rl_unit.y = me_xy
    g.opp_units[0].x, g.opp_units[0].y = you_xy
    g.rl_unit.facing = g.opp_units[0].facing = facing
    for u in (g.rl_unit, g.opp_units[0]):
        u.clear_turn_state()            # whoever moved in reset's first round
    return g, g.rl_unit, g.opp_units[0]


class TestRule:
    def test_charge_damage(self):
        """ceil(tons / 10 x (hexes - 1)) to the target, 0 hexes as 1;
        ceil(target tons / 10) to the attacker; halved with a wet CT."""
        from megamek_gym.sim.breach import WET
        g, me, you = _game(_road(), (5, 8), (5, 2))
        assert melee.charge_damage(me, you, 0) == (0, 2)
        assert melee.charge_damage(me, you, 1) == (0, 2)
        assert melee.charge_damage(me, you, 6) == (10, 2)
        me.loc_status[Location.CT] = WET
        assert melee.charge_damage(me, you, 6) == (5, 1)

    def test_to_hit_and_tables(self):
        """Piloting 5 + 3 unintentional; the target's movement; -2 prone; a
        prone attacker on a standing target uses the kick table."""
        g, me, you = _game(_road(), (5, 6), (5, 5))
        me.prone = True
        tn, table, side = melee.skid_charge_to_hit(me, you, g.board, (5, 6), 0)
        assert (tn, table, side) == (8, "kick", "rear")
        you.moved_hexes, you.movement_type = 5, "run"
        assert melee.skid_charge_to_hit(me, you, g.board, (5, 6), 0)[0] == 10
        you.prone = True
        tn, table, _ = melee.skid_charge_to_hit(me, you, g.board, (5, 6), 0)
        assert (tn, table) == (8, "normal")

    def test_elevation_rule(self):
        """Impossible when the attacker's base is above the target's top or
        its top below the target's base, both read on the *target* hex's
        level (ChargeAttackAction.java:151-167, 229-232): a hill under the
        target does not matter, the attacker's elevation does."""
        b = _road(extra={(5, 5): HexData(2, Terrain.ROAD, paved=True)})
        g, me, you = _game(b, (5, 6), (5, 5))
        me.prone = True
        assert melee.skid_charge_to_hit(me, you, g.board, (5, 6), 0)[0] == 8
        assert melee.skid_charge_to_hit(me, you, g.board, (5, 6), 1)[0] == 8
        assert melee.skid_charge_to_hit(me, you, g.board, (5, 6), 2) == (None, "normal", "front")

    def test_hit_on_a_target_that_cannot_be_displaced(self):
        """The hex ahead is 3 levels up: no displacement by the charge; the
        attacker ends in the target's hex all the same (TWGameManager.java:
        4642-4647) and the end-of-skid displacement moves the target to the
        first valid hex, the skid's direction + 1 (no roll)."""
        b = _road(extra={(5, 4): HexData(3, Terrain.CLEAR)})
        g, me, you = _game(b, (5, 6), (5, 5))
        g.rng = ReplayRng([0, 3, 4, 6, 6, 1, 1, 6, 6, 3, 3])
        north = 0
        assert b.neighbor_table[5][6][north] == (5, 5)
        info = g._skid(me, 5, 6, north, 2, False, 6, 2, 0)
        assert g.rng.remaining == 0
        enc, = info["skid_units"]
        assert enc["charge"]["hit"] and "target_displaced" not in enc
        assert (me.x, me.y) == (5, 5)
        assert (you.x, you.y) == b.neighbor_table[5][5][1]
        assert info["skid_displaced"][0]["to"] == b.neighbor_table[5][5][1]
        assert you.pending_psrs == []

    def test_valid_displacement(self):
        b = _road(extra={(5, 3): HexData(3, Terrain.CLEAR)})
        g, me, you = _game(b, (5, 6), (5, 4))
        nb = b.neighbor_table[5][4]
        assert not g._valid_displacement(you, (5, 4), nb[0])      # up 3 levels
        assert g._valid_displacement(you, (5, 4), nb[1])
        assert g._valid_displacement(you, (0, 0), (-1, -1))       # off the board
        assert g._get_valid_displacement(you, (5, 4), 0) == nb[1]

    def _skid_north(self, me_xy, you_xy, dice, you_moved=False):
        g, me, you = _game(_road(), me_xy, you_xy)
        you.moved_this_phase = you_moved
        g.rng = ReplayRng(dice)
        north = next(d for d in range(6) if g.board.neighbor_table[me_xy[0]][me_xy[1]][d]
                     == (me_xy[0], me_xy[1] - 1))
        # a failed check after two hexes: fall in place, a one-hex skid north
        info = g._skid(me, *me_xy, north, 2, False, 6, 2, 0)
        return g, me, you, info

    def test_avoid_then_displacement(self):
        """An unmoved unit that makes its roll steps aside: the skid goes on
        into its hex, and the unit is then displaced (no roll) on in the
        skid's direction (processSkidDisplacement); its turn comes next."""
        # fall: direction die, location 3+4, pilot 6+6; avoid 6+6 (passes);
        # one hex skidded: 1 point on the front, location 3+4
        g, me, you, info = self._skid_north((5, 6), (5, 5), [0, 3, 4, 6, 6, 6, 6, 3, 4])
        assert g.rng.remaining == 0
        enc, = info["skid_units"]
        assert enc["avoid"] == {"target": 5, "roll": 12, "passed": True} and "charge" not in enc
        assert (me.x, me.y) == (5, 5) and (you.x, you.y) == (5, 4) and not you.prone
        assert info["skid_hexes"] == 1 and info["skid_stop"] == "distance"
        assert g._skid_avoiders == [you.entity_id]

    def test_moved_target_does_not_avoid(self):
        # fall; charge 8 on 2+2: a miss; through the hex; displaced; 1 damage
        g, me, you, info = self._skid_north((5, 6), (5, 5), [0, 3, 4, 6, 6, 2, 2, 3, 4],
                                            you_moved=True)
        assert g.rng.remaining == 0
        enc, = info["skid_units"]
        assert "avoid" not in enc and enc["charge"]["tn"] == 8 and not enc["charge"]["hit"]
        assert (me.x, me.y) == (5, 5) and (you.x, you.y) == (5, 4)

    def test_charge_hit_stops_the_skid(self):
        """A hit: 2 to the attacker and 2 to the target (a Locust, 2 hexes
        before the step), kick-table locations (1d6), the target displaced
        on with a +2 roll it makes at once (it has not moved), the attacker
        in its hex, no skid damage (no hex skidded)."""
        # fall; avoid 1+1; charge 6+6; attacker cluster 3; target cluster 3;
        # the target's "was charged" roll 6+6 (base 5 + 2)
        g, me, you, info = self._skid_north((5, 6), (5, 5),
                                            [0, 3, 4, 6, 6, 1, 1, 6, 6, 3, 3, 6, 6])
        assert g.rng.remaining == 0
        enc, = info["skid_units"]
        assert enc["charge"]["hit"] and (enc["charge"]["damage"], enc["charge"]["damage_taken"]) == (2, 2)
        assert info["skid_stop"] == "charge" and info["skid_hexes"] == 0
        assert (me.x, me.y) == (5, 5) and (you.x, you.y) == (5, 4) and not you.prone
        assert you.pending_psrs == []

    def test_charge_pushes_an_unmoved_unit_off_the_board(self):
        """Displaced off the board: removed from play. (Java throws here,
        resolving the piloting rolls of a unit with no hex: TWGameManager.java:
        4590 -> 17662-17663; the sim removes the unit and the skid goes on.)"""
        g, me, you, info = self._skid_north((5, 1), (5, 0),
                                            [0, 3, 4, 6, 6, 1, 1, 6, 6, 3, 3, 3, 4])
        assert g.rng.remaining == 0
        assert you.destroyed and you.pushed_off_board
        assert (me.x, me.y) == (5, 0) and info["skid_hexes"] == 1
