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
from tools.validation.skid_unit_states import (FIXTURE, SKID_KINDS, SKID_TRIGGER, fixture_megamek,
                                               load_fixture)
from tools.validation.building_states import apply_state
from megamek_gym.sim.elevation import unit_elevation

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
    # buildings (B2): the basement roll (2d6) and the direction die of a fall
    # into a basement (a d6 read from ``basement_fall``'s facings, 6 = no
    # turn), placed before that fall's other dice: right after the building
    # record before it
    events += [(e["seq"], "bldg", e) for e in log.get("building_events", [])]
    out = []
    last_bldg = 0
    events.sort(key=lambda t: t[0])
    # a fall into a basement no mek falls into (the merged Java's basement roll
    # 9, ONE_DEEP_NORMAL_INFANTRY_ONLY: the fall is logged, no die rolled; as
    # tests/test_buildings_inside.py's ``_dice``)
    no_fall = set()
    for k, (seq, kind, e) in enumerate(events):
        if kind == "bldg" and e["kind"] == "basement_fall":
            nxt = next((b for _s, kb, b in events[k + 1:] if kb == "bldg"
                        and b["kind"] == "basement_collapse" and (b["x"], b["y"]) == (e["x"], e["y"])), None)
            if nxt is not None and nxt["detail"] == "ONE_DEEP_NORMAL_INFANTRY_ONLY":
                no_fall.add(seq)
    for seq, kind, e in events:
        if kind == "bldg":
            if e["kind"] == "basement_roll":
                out += _split(e["value"])
            elif e["kind"] == "basement_fall" and seq not in no_fall:
                out.insert(last_bldg, (e["value2"] - e["value"]) % 6 or 6)
            last_bldg = len(out)
            continue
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
        if kind == "psr":
            # an automatic failure (roll -1: a destroyed leg) rolls no dice
            # but still falls; a failed roll that is not a fall roll (a
            # building wall: damage, fall_facing -1) rolls no fall direction
            # (T-705: dt:Jenner-Preta:14:1, dt:Locust-Locust:34:11)
            if e["roll"] >= 0:
                out += _split(e["roll"])
            if not e["passed"] and e["fall_facing"] >= 0:
                out.append(("fall", e["entity_id"], e["fall_facing"]))
            continue
        out += _split(e["roll"])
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
    if rec.get("state"):
        # Java's building state at the move (CF, phase CF, basements, rubble)
        apply_state(game.board, rec["state"])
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
    return me, you, info, rng.remaining, game


#: Java IEntityRemovalConditions.REMOVE_PUSHED
REMOVE_PUSHED = 0x0110


def _damage_diffs(unit, after, tag):
    """Armor, rear armor and internal structure of every location, and the
    pilot's hits, against Java's unit."""
    diffs = []
    java_armor = _armor(after)
    for loc in Location:
        if tuple(max(0, v) for v in unit.armor[loc]) != java_armor[LOC_NAMES[loc]]:
            diffs.append(f"{tag} {LOC_NAMES[loc]} sim {tuple(unit.armor[loc])} "
                         f"java {java_armor[LOC_NAMES[loc]]}")
    if unit.pilot_hits != after["crit_state"]["pilot_hits"]:
        diffs.append(f"{tag} pilot hits sim {unit.pilot_hits} "
                     f"java {after['crit_state']['pilot_hits']}")
    return diffs


def _state_diffs(unit, after, game=None):
    tag = f"unit {unit.entity_id}"
    if after is None:
        # removed from play in the middle of the phase: Java's next
        # observation (not a terminal one) lists only the units still in play
        return [] if unit.destroyed else [f"{tag}: gone in Java, not in the sim"]
    removal = after.get("removal_condition", 0)
    if removal:
        if not unit.destroyed or unit.pushed_off_board != (removal == REMOVE_PUSHED):
            return [f"{tag}: removed in Java ({removal:#x}), sim destroyed "
                    f"{unit.destroyed} pushed {unit.pushed_off_board}"]
        # gone (off the board, or crushed / killed): a terminal observation's
        # ``final_units`` still carries its damage at removal; its hex, facing
        # and prone state are no longer the board's
        return _damage_diffs(unit, after, tag)
    diffs = []
    if unit.destroyed:
        diffs.append(f"{tag}: destroyed in the sim, not in Java")
    if (unit.x, unit.y) != (after["x"], after["y"]):
        diffs.append(f"{tag} hex sim {(unit.x, unit.y)} java {(after['x'], after['y'])}")
    elif game is not None and unit_elevation(unit, game.board) != after["elevation"]:
        diffs.append(f"{tag} elevation sim {unit_elevation(unit, game.board)} "
                     f"java {after['elevation']}")
    if unit.facing != after["facing"] or unit.prone != after["prone"]:
        diffs.append(f"{tag} facing / prone sim {unit.facing, unit.prone} "
                     f"java {after['facing'], after['prone']}")
    return diffs + _damage_diffs(unit, after, tag)


def _java_rolls(rec):
    return [p for p in rec["roll_log"]["physical_attacks"] if p["attack_type"] in SKID_KINDS]


def check(rec, megamek_dir) -> tuple[str, list]:
    """Replay one record; (class, differences). The class names what Java
    did (avoid / charge hit / miss) and how the record compares."""
    diffs = []
    me, you, info, dice_left, game = replay(rec, megamek_dir, diffs)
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
        diffs += _state_diffs(unit, after.get(str(unit.entity_id), after.get(unit.entity_id)), game)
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


class TestAgainstJava:

    def test_moves_replayed_on_javas_dice(self, java_moves):
        """Every move: Java's avoid and charge rolls (target numbers, hit
        table, side) and both units afterwards (hex, facing, prone, armor and
        internal structure of every location, pilot hits, removal from play),
        critical hits (Java's roll, the slots Java's record names), no die
        left or missing (the END phase's wake-up rolls of a move that is the
        last of its round are not played; the last move of a game cut at the
        round cap is compared too). Since the buildings port (B2) the moves
        whose unit in the way stands inside a building (4) or whose skid goes
        on into a building (2) are compared too, on Java's building state at
        the move (``state``) with the basement roll and the falls into a
        basement on Java's dice, and the units' elevations. Every move is
        compared, the two whose skidder falls on BattleForce 2's bridge deck
        (2, 6) included (the fall height from the deck, T-705). A unit
        removed from play (pushed off the board, crushed, killed) is compared
        on its removal and, when the move ends the game (Java's terminal
        observation carries it), on its armor, structure and pilot hits (9);
        one removed while the game goes on is not in Java's next observation
        (8): only its removal is checked."""
        megamek_dir, recs = java_moves
        n = Counter()
        bad = []
        for r in recs:
            kind, diffs = check(r, megamek_dir)
            if diffs:
                bad.append((r["id"], kind, diffs))
            n[kind] += 1
            if _fall_hex_on_deck(megamek_dir, r):
                n["of them: fall on the deck"] += 1
            for eid in (r["before"]["id"], r["other"]["id"]):
                a = r["after"].get(str(eid), r["after"].get(eid))
                if a is None:
                    n["units removed, not in Java's record"] += 1
                elif a.get("removal_condition"):
                    n["units removed, damage compared"] += 1
        assert not bad, bad[:10]
        assert dict(n) == {
            "avoid": 69, "miss": 65, "hit": 19, "no avoid+hit": 12, "no avoid+miss": 7,
            "of them: fall on the deck": 2,
            "units removed, damage compared": 9, "units removed, not in Java's record": 8,
        }, dict(n)

    def test_fixture(self, java_moves):
        """172 moves from 280 dual-bot games (megamek 6463b6e96d): 88 avoid
        rolls (69 made), 103 charges (31 hits)."""
        _, recs = java_moves
        assert len(recs) == 172
        assert fixture_megamek() == "6463b6e96d"
        kinds = Counter((p["attack_type"], p["hit"]) for r in recs for p in _java_rolls(r))
        assert kinds == {("skid_avoid", True): 69, ("skid_avoid", False): 19,
                         ("skid_charge", True): 31, ("skid_charge", False): 72}


class TestDeckFall:
    """T-705: the two stored moves whose skidder fails its roll on
    BattleForce 2's bridge deck (2, 6) and falls there. Both skids then push
    the skidder off the board; neither stays on it (``docs/TODO.md`` T-709)."""

    @staticmethod
    def _floor_zero(monkeypatch):
        """The sim before the rule: the skid's fall in place from height 0."""
        import sys
        from megamek_gym.sim.game import Game as G
        orig = G._apply_fall

        def apply_fall(self, *a, **k):
            if sys._getframe(1).f_code.co_name == "_skid":
                k["to_floor"] = None
            return orig(self, *a, **k)
        monkeypatch.setattr(G, "_apply_fall", apply_fall)

    def _deck_records(self, java_moves):
        megamek_dir, recs = java_moves
        out = {r["id"]: r for r in recs if _fall_hex_on_deck(megamek_dir, r)}
        assert sorted(out) == ["bf2:Locust-Locust:47:0", "bf2:Locust-Locust:55:7"]
        return out

    def test_damage_of_a_skidder_pushed_off_the_board(self, java_moves, monkeypatch):
        """``bf2:Locust-Locust:55:7`` ends the game: Java's terminal
        observation carries the pushed-off skidder (``final_units``) with its
        damage, CT rear armor 2 gone and structure 6 -> 4 (the 4 of a fall
        from the deck's height 1). The sim's unit matches. With the fall from
        height 0 (2 points, no structure hit) the replay runs out of Java's
        dice (the structure hit's critical roll is left over and the dice go
        out of step), and on the record without that roll the armor
        comparison itself fails."""
        import copy
        megamek_dir, _ = java_moves
        rec = self._deck_records(java_moves)["bf2:Locust-Locust:55:7"]
        after = rec["after"]["1"]
        assert after["removal_condition"] == REMOVE_PUSHED

        def diffs(r):
            errors = []
            me, _you, _info, left, game = replay(r, megamek_dir, errors)
            assert me.entity_id == 1 and left == 0 and errors == []
            return _state_diffs(me, after, game)
        assert diffs(rec) == []
        self._floor_zero(monkeypatch)
        with pytest.raises(IndexError):
            diffs(rec)
        no_crit = copy.deepcopy(rec)
        assert [c["entity_id"] for c in no_crit["roll_log"]["crits"]] == [1]
        no_crit["roll_log"]["crits"] = []
        assert diffs(no_crit) == ["unit 1 CT sim (10, 0, 6) java (10, 0, 4)"]

    def test_skidder_gone_mid_phase_is_not_in_javas_record(self, java_moves, monkeypatch):
        """``bf2:Locust-Locust:47:0`` does not end the game: Java's next
        observation (the other unit's turn, same round) lists only the units
        still in play, so the pushed-off skidder's damage is not in the
        record and the move passes with the fall from height 0 too (its
        dice are the same: no structure hit, no critical roll)."""
        megamek_dir, _ = java_moves
        rec = self._deck_records(java_moves)["bf2:Locust-Locust:47:0"]
        assert not rec["terminated"] and list(rec["after"]) == ["1"]
        assert check(rec, megamek_dir)[1] == []
        self._floor_zero(monkeypatch)
        assert check(rec, megamek_dir)[1] == []


class TestSeededErrors:
    """The replay notices a rule changed by one point (each control must fail
    on at least one stored move)."""

    def _failures(self, java_moves):
        megamek_dir, recs = java_moves
        n = 0
        for r in recs:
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


class TestTurnsAfterASkid:
    """1 vs 2: opponent A's skid charges opponent B, which has not moved yet.
    A B destroyed or pushed off the board loses its turn (Java removes it:
    TWGameManager.java:4609-4614, 9180-9184); a B knocked unconscious keeps
    it, with no path (Princess.getMovePathsAndSetNecessaryTargets; MoveStep
    .java:3146), and counts as moved from then on."""

    def _game(self):
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=[LOCUST, LOCUST], board=_road(),
                 rl_start=(8, 3), opp_starts=[(1, 0), (2, 0)])
        g.reset(seed=1)
        # A on (1, 0), B on (2, 0), its neighbour in direction 1 (northeast)
        # and on the board's edge; A, further from the RL unit, moves first
        for u, xy in zip((g.rl_unit, *g.opp_units), ((8, 3), (1, 0), (2, 0))):
            u.x, u.y = xy
            u.facing = 1
            u.clear_turn_state()
        return g

    def _play(self, g, monkeypatch, effect):
        """Opponents' moves stubbed: the first to move applies *effect* to the
        other; returns the units whose move was asked for or executed."""
        asked, moved = [], []
        first = []

        def opponent_moves(unit, rl_has_moved):
            asked.append(unit.entity_id)
            return [{"dest_x": unit.x, "dest_y": unit.y}]

        def execute(unit, moves, action, enemy_xy=None):
            moved.append(unit.entity_id)
            if not first:
                first.append(unit)
                effect(g, unit, next(o for o in g.opp_units if o is not unit))
            unit.moved_this_phase = True
            return {}

        monkeypatch.setattr(g, "_opponent_moves", opponent_moves)
        monkeypatch.setattr(g, "_select_opponent_move", lambda *a, **k: 0)
        monkeypatch.setattr(g, "_record_princess_move", lambda *a, **k: None)
        monkeypatch.setattr(g, "_execute_move", execute)
        g._move_all_opponents(rl_has_moved=True)
        return first[0], asked, moved

    def test_pushed_off_unit_loses_its_turn(self, monkeypatch):
        """A skids northeast from (1, 0) into B on (2, 0); B fails its avoid
        roll, the charge hits and pushes B off the board (the dice of
        TestRule.test_charge_pushes_an_unmoved_unit_off_the_board, the
        geometry turned one hex side)."""
        g = self._game()
        a_unit, b_unit = g.opp_units

        def skid(g, a, b):
            assert a is a_unit
            g.rng = ReplayRng([0, 3, 4, 6, 6, 1, 1, 6, 6, 3, 3, 3, 4])
            assert g.board.neighbor_table[1][0][1] == (2, 0)
            assert g.board.neighbor_table[2][0][1][0] < 0
            g._skid(a, 1, 0, 1, 2, False, 6, 2, 0)
            assert g.rng.remaining == 0

        a, asked, moved = self._play(g, monkeypatch, skid)
        assert a is a_unit and b_unit.pushed_off_board
        assert asked == moved == [a_unit.entity_id]

    def test_destroyed_unit_loses_its_turn(self, monkeypatch):
        g = self._game()

        def destroy(g, a, b):
            b.destroyed = True
        a, asked, moved = self._play(g, monkeypatch, destroy)
        assert asked == moved == [a.entity_id]

    def test_unit_knocked_out_keeps_its_turn_without_a_move(self, monkeypatch):
        g = self._game()
        knocked = []

        def knock_out(g, a, b):
            b.unconscious = True
            knocked.append(b)
        a, asked, moved = self._play(g, monkeypatch, knock_out)
        assert asked == moved == [a.entity_id]
        assert knocked[0].moved_this_phase


DOWNTOWN = "Map Set 6/16x17 City (Downtown)"


class TestDisplacementRules:

    def test_standing_mek_in_depth_1_water_not_into_deeper(self, request):
        """Mek.isLocationProhibited (Mek.java:4317-4321), read at the unit's
        own elevation (Compute.java:979-986, Entity.java:3753-3755): a mek
        standing in depth-1 water (elevation -1) may not be displaced into
        water deeper than 1; a prone one may. Downtown (7, 7) is depth 1, its
        neighbour (7, 8) in direction 3 depth 2; getValidDisplacement then
        takes direction 4, (6, 8)."""
        try:
            megamek_dir = megamek_dir_for(request.config)
        except ValueError:
            megamek_dir = None
        if not megamek_dir:
            pytest.skip("needs the megamek tree (board files)")
        b = _board(megamek_dir, DOWNTOWN)
        assert b._depth[7][7] == 1 and b._depth[7][8] == 2
        assert b.neighbor_table[7][7][3] == (7, 8) and b.neighbor_table[7][7][4] == (6, 8)
        g, me, you = _game(b, (2, 2), (7, 7))
        assert unit_elevation(you, g.board) == -1
        assert not g._valid_displacement(you, (7, 7), (7, 8))
        assert g._get_valid_displacement(you, (7, 7), 3) == (6, 8)
        you.prone = True
        assert g._valid_displacement(you, (7, 7), (7, 8))
        assert g._get_valid_displacement(you, (7, 7), 3) == (7, 8)
        # a standing mek out of the water may go into the depth-2 hex (the
        # unit's own elevation, read where it stands: B2)
        you.prone = False
        you.place(6, 8, 0)
        assert g._valid_displacement(you, (6, 8), (7, 8))

    def test_into_a_building(self):
        """Buildings step B2 (was the roof stand-in): a mek displaced from the
        street into a building hex goes inside, at its own elevation (Java
        ``calcElevation`` with climb mode off, TWGameManager.java:9262), passes
        the wall (a "moving through" piloting roll: base + 1 for a medium
        building, :9265-9277 -> passBuildingWall; the building loses ceil(tons
        / 10)), is checked for a collapse under its load (none: 20 tons on CF
        40) and rolls the basement (:9313-9321), in that order, no flag."""
        b = _road(extra={(5, 4): HexData(0, Terrain.ROAD, bldg_cf=40, bldg_elev=3,
                                         bldg_type=2, bldg_exits=0)})
        g, me, you = _game(b, (2, 2), (5, 5))
        assert g._valid_displacement(you, (5, 5), (5, 4))
        g.rng = _JavaDice([4, 4, 3, 4], {})      # the wall roll 8 (target 6), basement 7
        rec = g._displace(you, (5, 5), (5, 4), None)
        assert "unported" not in rec and "fall" not in rec
        assert (you.x, you.y) == (5, 4) and unit_elevation(you, g.board) == 0
        assert rec["wall"] == {"target": 6, "roll": 8, "passed": True, "cf": 38}
        assert rec["basement_roll"] == {"roll": 7, "basement": "NONE"}
        assert g.rng.remaining == 0 and not you.prone


class TestRollLogReaders:
    """megamek branch ``rl-skid-charge-log`` writes a skid's avoid and charge
    rolls into the roll log's ``physical_attacks``; the readers of kicks and
    punches leave them out (``reconstruct.physical_phase_attacks``)."""

    SKIDS = [
        {"seq": 3, "attacker_id": 1, "target_id": 2, "attack_type": "skid_avoid",
         "to_hit_tn": 5, "to_hit_roll": 4, "hit": False, "hit_location": "8,5", "damage": -1},
        {"seq": 4, "attacker_id": 1, "target_id": 2, "attack_type": "skid_charge",
         "to_hit_tn": 8, "to_hit_roll": 9, "hit": True, "hit_location": "0/0@8,5",
         "damage": 2},
    ]
    KICK = {"seq": 9, "attacker_id": 2, "target_id": 1, "attack_type": "kick_left",
            "to_hit_tn": 7, "to_hit_roll": 5, "hit": False, "hit_location": "", "damage": 0}

    def test_filter(self):
        from tests.sim_validation.reconstruct import physical_phase_attacks
        log = {"physical_attacks": [*self.SKIDS, self.KICK]}
        assert physical_phase_attacks(log) == [self.KICK]
        assert physical_phase_attacks(None) == [] and physical_phase_attacks({}) == []

    def test_outcome_parity_counts_physical_phase_only(self):
        from tools.validation.outcome_parity import JavaLane
        rolls, trig = Counter(), Counter()
        JavaLane._tally_rolls({"roll_log": {"physical_attacks": [*self.SKIDS, self.KICK]}},
                              rolls, trig)
        assert rolls["physical"] == 1 and rolls["physical_hit"] == 0

    def test_physical_attacks_trace_ignores_skids(self):
        from types import SimpleNamespace
        from tests.sim_validation.test_roll_log import validate_physical_attacks_trace
        obs = {"units": [{"id": 1, "chassis": "Locust", "model": "LCT-1V"},
                         {"id": 2, "chassis": "Locust", "model": "LCT-1V"}],
               "roll_log": {"physical_attacks": list(self.SKIDS), "psrs": []}}
        res = validate_physical_attacks_trace([SimpleNamespace(step_idx=0, raw_obs=obs)])
        assert res.total == 0 and not res.errors

    def test_breach_replay_names_the_skid(self):
        from tests.sim_validation.breach_replay import _why_not
        assert _why_not({"physical_attacks": self.SKIDS}, 2, []) == \
            "skid into a unit in the same log"
        assert _why_not({"physical_attacks": [*self.SKIDS, self.KICK]}, 2, []) == \
            "physical attack in the same log"
