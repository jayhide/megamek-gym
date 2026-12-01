"""Units and buildings, scope step B2: a skid into a building, the basement,
a unit inside (no JVM).

``TestSkidIntoBuilding`` replays every stored Java move whose skid entered a
building (tests/data/building_states.json.gz, built by
tools/validation/building_states.py from the bridge-fields collections,
megamek 4df46c5cb8: 157 City (Downtown) games) through
``Game._execute_move`` on Java's dice in the roll log's order -- the skid
checks, the fall, the collision's hit location, the basement roll, the falls
of a basement collapse (their direction die read from the ``basement_fall``
record), critical hits on the slots Java's record names -- and compares both
units afterwards (hex, **elevation**, facing, prone, armor and structure of
every location, pilot hits, removal) and the building state of every hex
(current CF, the phase CF while the phase lasts, basement type, basement
collapsed, rubble), with no die left over. ``TestInsideDecisions`` compares
the legal-move list of every decision of a unit Java has inside a building
and replays the moves made there. ``TestSeededErrors`` shows that the replay
notices a rule changed by one step.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.pytest_plugin import megamek_dir_for
from megamek_gym.sim import game_movement
from megamek_gym.sim.board import (
    BASEMENT_NAMES, BASEMENT_NONE, Board, HexData, Terrain,
)
from megamek_gym.sim.elevation import calc_elevation, in_building, unit_elevation
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess_paths import candidate_paths
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.reconstruct import reconstruct_unit
from tests.test_skid_unit import _armor, _java_crits, _JavaDice, _split, REMOVE_PUSHED
from tools.validation.building_states import DOWNTOWN, FIXTURE, apply_state, load_fixture


@lru_cache(maxsize=None)
def _file_board(megamek_dir):
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{DOWNTOWN}.board")


def _name(u):
    return f"{u['chassis']} {u['model']}"


def sim_state(board: Board, file_board: Board, phase: bool) -> dict:
    """The sim board's building state in ``building_diff``'s form."""
    out = []
    rubble = []
    for x in range(board.width):
        for y in range(board.height):
            if file_board._bldg_cf[x][y] <= 0:
                continue
            if board._bldg_group[x][y] < 0:
                rubble.append([x, y])
                continue
            cf, pcf = board._bldg_cf[x][y], board._bldg_phase_cf[x][y] if phase else board._bldg_cf[x][y]
            bas = BASEMENT_NAMES[board._bldg_basement[x][y]]
            col = board._bldg_basement_collapsed[x][y]
            if cf != file_board._bldg_cf[x][y] or pcf != file_board._bldg_cf[x][y] or bas != "UNKNOWN" or col:
                out.append([x, y, cf, pcf, bas, col])
    return {"bld": sorted(out), "rubble": sorted(rubble)}


def _java_state(state: dict, phase: bool) -> dict:
    """Java's state with the phase CF read as the current CF when *phase* is
    False (the next observation is of a later phase: Java's phase-end
    ``applyBuildingDamage`` has set it)."""
    if phase:
        return state
    bld = [[x, y, cf, cf, b, c] for x, y, cf, _p, b, c in state["bld"]]
    return {"bld": sorted(b for b in bld if b[2] != 0 or True), "rubble": state["rubble"]}


def _dice(log: dict):
    """Java's dice of the movement phase in the roll log's order (``seq``):
    piloting rolls (a failed one with its fall's direction), hit locations
    (1d6 on the kick and punch tables), the pilot's rolls, critical rolls,
    hull-breach rolls, the basement roll, and the direction die of every
    fall into a basement (a d6, 6 = no turn: ``basement_fall``'s facings
    before and after), placed before that fall's other dice, i.e. right after
    the building record before it."""
    events = [(p["seq"], "psr", p) for p in log["psrs"]]
    events += [(h["seq"], "hit", h) for h in log["hit_locations"]]
    events += [(c["seq"], "crew", c) for c in log["crew_rolls"]]
    events += [(c["seq"], "crit", c) for c in log["crits"]]
    events += [(b["seq"], "breach", b) for b in log["breaches"] if b["roll"] >= 0]
    events += [(e["seq"], "bldg", e) for e in log["building_events"]]
    first_fire = min((w["seq"] for w in log["weapon_attacks"]), default=None)
    out = []
    last_bldg = 0           # index in out after the last building record
    for seq, kind, e in sorted(events, key=lambda t: t[0]):
        if first_fire is not None and seq > first_fire:
            break
        if kind == "bldg":
            if e["kind"] == "basement_roll":
                out += _split(e["value"])
            elif e["kind"] == "basement_fall":
                turn = (e["value2"] - e["value"]) % 6
                out.insert(last_bldg, turn or 6)
            last_bldg = len(out)
            continue
        if kind == "crew" and (e["roll"] < 0 or e["kind"] == "wake_up"):
            continue
        if kind == "hit" and e["table"] in ("kick", "punch"):
            out.append(e["roll"])
            continue
        if kind == "psr" and e["roll"] < 0:
            continue
        out += _split(e["roll"])
        if kind == "psr" and not e["passed"]:
            out.append(("fall", e["entity_id"], e["fall_facing"]))
    return out


def _game(megamek_dir, rec):
    file_board = _file_board(megamek_dir)
    before, other = rec["before"], rec["other"]
    # a unit alone on the board (the other one gone): a stand-in opponent at
    # the board's far corner, taken out of the game below
    far = (other["x"], other["y"]) if other else (0, 0) if before["x"] > 7 else (15, 16)
    game = Game(rl_unit_name=_name(before), opponent_unit_names=_name(other or before),
                board=file_board, rl_start=(before["x"], before["y"]), opp_starts=far)
    game.reset(seed=0)
    apply_state(game.board, rec["state"])
    game._board_hexes = None
    me = reconstruct_unit(before, _name(before))
    you = None
    if other is not None:
        you = reconstruct_unit(other, _name(other))
        you.moved_this_phase = rec["other_done"]
        you.moved_hexes = other["delta_distance"]
        you.mp_used = other["mp_used"]
        you.movement_type = rec["other_movement_type"]
    game.rl_unit, game.opp_units = me, [you] if you is not None else []
    return game, me, you


def replay(rec, megamek_dir, errors, move, single_attempt=False):
    """Play *move* for *rec*'s unit on Java's dice; the end-of-phase rolls
    when the other unit had moved. Returns (game, mover, other, info, dice left)."""
    game, me, you = _game(megamek_dir, rec)
    units = {u.entity_id: u for u in (me, you) if u is not None}
    game.rng = rng = _JavaDice(_dice(rec["roll_log"]), units)
    if single_attempt:
        # one GET_UP attempt per decision: Java hands the unit another turn
        # after a failed one (a decision of its own in the record)
        orig = game._stand_up
        game._stand_up = lambda u, m, e, retry=True: orig(u, m, e, retry=False)
    with _java_crits(dict(rec, other=rec["other"] or rec["before"]), errors) as left:
        info = game._execute_move(me, [move], 0, (you.x, you.y) if you is not None else None)
        if rec["other_done"] and not game._check_game_end():
            game._resolve_movement_end(info, [None])
    errors += [f"unit {eid}: Java's criticals {list(q)} not applied in the sim"
               for eid, q in left.items() if q]
    return game, me, you, info, rng.remaining


def unit_diffs(game, unit, after) -> list[str]:
    tag = f"unit {unit.entity_id}"
    if after is None:
        return [] if unit.destroyed else [f"{tag}: gone in Java, not in the sim"]
    removal = after.get("removal_condition", 0)
    if removal:
        if not unit.destroyed or unit.pushed_off_board != (removal == REMOVE_PUSHED):
            return [f"{tag}: removed in Java ({removal:#x}), sim destroyed {unit.destroyed}"]
        if removal == REMOVE_PUSHED:
            return []
    diffs = []
    if unit.destroyed and not after.get("destroyed"):
        diffs.append(f"{tag}: destroyed in the sim, not in Java")
    if (unit.x, unit.y) != (after["x"], after["y"]):
        diffs.append(f"{tag} hex sim {(unit.x, unit.y)} java {(after['x'], after['y'])}")
    elif unit_elevation(unit, game.board) != after["elevation"]:
        diffs.append(f"{tag} elevation sim {unit_elevation(unit, game.board)} "
                     f"java {after['elevation']}")
    if unit.facing != after["facing"] or unit.prone != after["prone"]:
        diffs.append(f"{tag} facing / prone sim {unit.facing, unit.prone} "
                     f"java {after['facing'], after['prone']}")
    java_armor = _armor(after)
    for loc in Location:
        if tuple(max(0, v) for v in unit.armor[loc]) != java_armor[LOC_NAMES[loc]]:
            diffs.append(f"{tag} {LOC_NAMES[loc]} sim {tuple(unit.armor[loc])} "
                         f"java {java_armor[LOC_NAMES[loc]]}")
    if unit.pilot_hits != after["crit_state"]["pilot_hits"]:
        diffs.append(f"{tag} pilot hits sim {unit.pilot_hits} java {after['crit_state']['pilot_hits']}")
    return diffs


def check(rec, megamek_dir, move=None, single_attempt=False) -> tuple[list, dict]:
    """Replay one record; (differences, move info)."""
    diffs: list[str] = []
    game, me, you, info, left = replay(rec, megamek_dir, diffs, move or _move(rec),
                                       single_attempt)
    for unit in (me, you):
        if unit is not None:
            diffs += unit_diffs(game, unit, rec["after"].get(str(unit.entity_id)))
    phase = rec["same_round"]
    sim = sim_state(game.board, _file_board(megamek_dir), phase)
    if rec["state_after"] is not None:
        java = _java_state(rec["state_after"], phase)
        if sim != java:
            diffs.append(f"buildings sim {sim} java {java}")
    else:
        # the game's terminal observation has no board: the hexes that
        # collapsed, from the roll log's ``collapse`` records
        java = sorted({(e["x"], e["y"]) for e in rec["roll_log"]["building_events"]
                       if e["kind"] == "collapse"} | {tuple(x) for x in rec["state"]["rubble"]})
        if sorted(map(tuple, sim["rubble"])) != java:
            diffs.append(f"collapsed hexes sim {sim['rubble']} java {java}")
    if left:
        diffs.append(f"{left} of Java's dice left")
    return diffs, info


def _move(rec):
    return dict(rec["move"], path=tuple(map(tuple, rec["move"]["path"])))


@pytest.fixture(scope="module")
def fixture(request):
    try:
        megamek_dir = megamek_dir_for(request.config)
    except ValueError:
        megamek_dir = None
    if not megamek_dir or not FIXTURE.exists():
        pytest.skip("needs the megamek tree (board files) and the buildings fixture")
    return megamek_dir, load_fixture()


def _skid_skip(rec, megamek_dir) -> str | None:
    """Why a stored skid is not compared, None when it is."""
    log = rec["roll_log"]
    if log["weapon_attacks"]:
        return "weapon fire in the same log"
    if rec["truncated"]:
        return "round cap"
    if any(c["source"] == "explosion" for c in log["crew_damage"]):
        # an ammunition explosion set off by a critical hit: Java writes the
        # critical record after the explosion's dice (the pilot's rolls), so
        # the roll log's order is not the order of the dice
        return "ammunition explosion"
    return None


class TestSkidIntoBuilding:

    def test_fixture(self, fixture):
        """64 skids into a building in 157 Downtown games; 56 kept (the move
        identified by Java's own records), 5 whose records leave several
        skid lines and 3 with another roll before the skid left out."""
        _, fx = fixture
        assert fx["games"] == 157
        assert fx["counts"] == {
            "inside: decisions": 289, "skid: kept": 56,
            "skid: left out, another roll before the skid": 3,
            "skid: left out, several skid lines": 5, "skid: skid_charge records": 64}
        assert sum(r["kind"] == "skid" for r in fx["records"]) == 56

    def test_replayed_on_javas_dice(self, fixture):
        megamek_dir, fx = fixture
        n = Counter()
        bad = []
        for r in fx["records"]:
            if r["kind"] != "skid":
                continue
            why = _skid_skip(r, megamek_dir)
            if why:
                n[f"skipped: {why}"] += 1
                continue
            diffs, info = check(r, megamek_dir)
            kinds = {e["kind"] for e in r["roll_log"]["building_events"]}
            tag = ("collapse" if "collapse" in kinds else
                   "basement collapse" if "basement_collapse" in kinds else "inside")
            if diffs:
                bad.append((r["id"], tag, diffs))
            n[tag] += 1
        assert not bad, bad[:5]
        # inside: the skid stops on the ground floor (basement none, or one
        # that holds); basement collapse: the double fall into it; collapse:
        # the hex at CF 0 collapses at the end of the movement phase on a unit
        # in its basement (crushed)
        assert dict(n) == {
            "inside": 43, "basement collapse": 6, "collapse": 4,
            "skipped: ammunition explosion": 1, "skipped: round cap": 1,
            "skipped: weapon fire in the same log": 1,
        }, dict(n)


def _mask(moves) -> list:
    return sorted({(m["dest_x"], m["dest_y"], m["facing"], bool(m.get("is_jump"))) for m in moves})


def _inside_skip(rec) -> str | None:
    """Why a decision inside is not compared, None when it is."""
    if rec["before"]["mp_used"] > 0 and rec["before"]["prone"]:
        # a continued turn after a failed "getting up" (Java's path carries the
        # MP already spent, MoveStep.setFromEntity); the sim retries within
        # the move (``_stand_up``) and never asks twice
        return "continued turn after a failed get-up"
    return None


def inside_move(rec, game, me):
    """The move Java's unit made from inside, as a sim move of the unit's
    list, or (None, why). From inside the sim offers the moves that stay in
    the hex (``movement.inside_in_place``); Java's records name which: a
    "getting up" roll (failed: any get-up of the list, the fall ends the
    move; passed: the end state's facing), else the stay or a turn to the
    end state's facing."""
    eid = me.entity_id
    after = rec["after"].get(str(eid))
    log = rec["roll_log"]
    first_fire = min((w["seq"] for w in log["weapon_attacks"]), default=None)
    psrs = [p for p in log["psrs"] if p["entity_id"] == eid
            and (first_fire is None or p["seq"] < first_fire)]
    if after is None or (after["x"], after["y"]) != (me.x, me.y):
        return None, "moved out of the hex (scope step B3)"
    moves = [m for m in enumerate_moves(me, game.board, list(game.opp_units))]
    getup = [p for p in psrs if p["trigger"] == "getting up"]
    if getup and not getup[0]["passed"]:
        cands = [m for m in moves if m["mp_used"] > 0]
        return ((cands[0], None) if cands else
                (None, "a get-up on a move the sim does not offer from inside (scope step B3)"))
    want_mp = after["mp_used"] if rec["same_round"] else None
    cands = [m for m in moves if m["facing"] == after["facing"]
             and (not me.prone or bool(m["mp_used"] > 0) == bool(getup))
             and (want_mp is None or m["mp_used"] == want_mp)]
    return (cands[0], None) if cands else (None, "no move of the sim's list ends in Java's state")


def check_inside(rec, megamek_dir) -> tuple[str, list]:
    """Replay one decision inside; (kind, differences)."""
    if rec["roll_log"]["weapon_attacks"]:
        # absorption and the firing phase's building damage: scope step B4
        return "skipped: weapon fire in the same log", []
    game, me, you = _game(megamek_dir, rec)
    move, why = inside_move(rec, game, me)
    if move is None:
        return f"skipped: {why}", []
    getup = any(p["trigger"] == "getting up" for p in rec["roll_log"]["psrs"]
                if p["entity_id"] == me.entity_id)
    diffs, _info = check(rec, megamek_dir, move=move, single_attempt=True)
    return ("get-up" if getup else "stay"), diffs


class TestInsideDecisions:

    def test_fixture(self, fixture):
        _, fx = fixture
        assert fx["counts"]["inside: decisions"] == 289

    def test_legal_lists(self, fixture):
        """Every decision of a unit Java has inside a building: the sim's
        legal-move list (end hex, facing, jump) is Java's wherever Java's is
        the stay alone -- the collapse filter's lock-in (own mass in the
        start hex) on the ground floor and in the basement. Where Java offers
        more, the sim offers the moves that stay in the hex, a subset: the
        moves out of the building are scope step B3, pinned by count."""
        megamek_dir, fx = fixture
        n = Counter()
        bad = []
        for r in fx["records"]:
            if r["kind"] != "inside":
                continue
            why = _inside_skip(r)
            if why:
                n[f"skipped: {why}"] += 1
                continue
            game, me, you = _game(megamek_dir, r)
            assert in_building(me, game.board), r["id"]
            sim = _mask(enumerate_moves(me, game.board, list(game.opp_units)))
            java = sorted({(m[0], m[1], m[2], m[5]) for m in r["legal"]})
            where = "basement" if r["before"]["elevation"] < 0 else "ground floor"
            if len(java) == 1:
                if sim != java:
                    bad.append((r["id"], sim, java))
                n[f"stay only, {where}"] += 1
            else:
                assert set(sim) < set(java), r["id"]
                assert all((x, y) == (me.x, me.y) and not j for x, y, _f, j in sim), r["id"]
                n[f"more ({'prone' if me.prone else 'standing'}): B3"] += 1
        assert not bad, bad[:5]
        assert dict(n) == {
            "stay only, ground floor": 209, "stay only, basement": 45,
            "more (prone): B3": 26, "more (standing): B3": 7,
            "skipped: continued turn after a failed get-up": 2,
        }, dict(n)

    def test_moves_replayed_on_javas_dice(self, fixture):
        """The moves made from inside (the stay, turns, getting up; a failed
        "getting up" falls in place: Java's height inside, ``Game
        .in_place_fall_height``), and the end-of-phase rolls when the round's
        movement ended with it: both units and the buildings afterwards, the
        unit's elevation kept, no die left."""
        megamek_dir, fx = fixture
        n = Counter()
        bad = []
        for r in fx["records"]:
            if r["kind"] != "inside":
                continue
            why = _inside_skip(r)
            if why:
                n[f"skipped: {why}"] += 1
                continue
            kind, diffs = check_inside(r, megamek_dir)
            if diffs:
                bad.append((r["id"], kind, diffs))
            n[kind] += 1
        assert not bad, bad[:5]
        assert dict(n) == {
            "stay": 238, "get-up": 5,
            "skipped: moved out of the hex (scope step B3)": 20,
            "skipped: a get-up on a move the sim does not offer from inside (scope step B3)": 1,
            "skipped: continued turn after a failed get-up": 2,
            "skipped: weapon fire in the same log": 23,
        }, dict(n)


def _skid_failures(megamek_dir, fx) -> int:
    n = 0
    for r in fx["records"]:
        if r["kind"] != "skid" or _skid_skip(r, megamek_dir):
            continue
        try:
            n += bool(check(r, megamek_dir)[0])
        except (IndexError, ValueError, AssertionError):
            n += 1                  # the dice ran out or went out of step
    return n


def _inside_failures(megamek_dir, fx) -> int:
    n = 0
    for r in fx["records"]:
        if r["kind"] != "inside" or _inside_skip(r):
            continue
        game, me, you = _game(megamek_dir, r)
        sim = _mask(enumerate_moves(me, game.board, list(game.opp_units)))
        java = sorted({(m[0], m[1], m[2], m[5]) for m in r["legal"]})
        if (sim != java) if len(java) == 1 else not set(sim) < set(java):
            n += 1
            continue
        try:
            n += bool(check_inside(r, megamek_dir)[1])
        except (IndexError, ValueError, AssertionError):
            n += 1
    return n


class TestSeededErrors:
    """The replays notice a rule changed by one step (each control must fail
    on at least one stored move or decision)."""

    def test_building_charge_damage(self, fixture, monkeypatch):
        from megamek_gym.sim import melee
        orig = melee.charge_damage
        monkeypatch.setattr(melee, "charge_damage",
                            lambda a, t, h: tuple(v + 1 for v in orig(a, t, h)))
        assert _skid_failures(*fixture) > 0

    def test_basement_collapse_once(self, fixture, monkeypatch):
        """Java's recheck loop runs the basement collapse twice."""
        orig = game_movement.MovementPhaseMixin._collapse_basement

        def once(self, x, y, units):
            if self.board._bldg_basement_collapsed[x][y]:
                return {"hex": (x, y), "falls": []}
            return orig(self, x, y, units)
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_collapse_basement", once)
        assert _skid_failures(*fixture) > 0

    def test_basement_table_unknown_as_none(self, fixture, monkeypatch):
        """A basement roll of 4 read as none (``Building.rollBasement``: one
        deep)."""
        orig = game_movement.MovementPhaseMixin._roll_basement

        def roll(self, x, y):
            rec = orig(self, x, y)
            if rec is not None and rec["roll"] == 4:
                self.board._bldg_basement[x][y] = BASEMENT_NONE
            return rec
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_roll_basement", roll)
        assert _skid_failures(*fixture) > 0

    def test_no_phase_end_collapse(self, fixture, monkeypatch):
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_apply_building_damage",
                            lambda self: None)
        assert _skid_failures(*fixture) > 0

    def test_stay_seats_on_the_roof(self, fixture, monkeypatch):
        """B1's seating: a move that stays in its hex puts the unit where a
        move into the hex would (the roof)."""
        from megamek_gym.sim import elevation
        orig = game_movement.MovementPhaseMixin._execute_move_steps

        def steps(self, unit, moves, action, enemy_xy=None):
            info = orig(self, unit, moves, action, enemy_xy)
            elevation.place(unit, self.board, unit.x, unit.y)
            return info
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_execute_move_steps", steps)
        assert _inside_failures(*fixture) > 0

    def test_default_search_from_inside(self, fixture, monkeypatch):
        """No inside gate: the roof-based search."""
        from megamek_gym.sim import movement
        monkeypatch.setattr(movement, "_is_inside", lambda unit, board: False)
        assert _inside_failures(*fixture) > 0

    def test_collapse_filter_without_own_mass(self, fixture, monkeypatch):
        """Scope decision U1 (b), not taken: the unit's own mass left out."""
        from megamek_gym.sim import movement
        orig = movement._rl_collapse_filter

        def no_own(moves, unit, board, others):
            start = (unit.x, unit.y)
            return orig(moves, unit, board,
                        dict(others, **{}) | {start: others.get(start, 0) - unit.template.tonnage})
        monkeypatch.setattr(movement, "_rl_collapse_filter", no_own)
        assert _inside_failures(*fixture) > 0


def _town(width=8, height=8, bldg=None):
    """A flat paved board with building hexes {(x, y): (cf, height, type)}."""
    hexes = {(x, y): HexData(0, Terrain.ROAD, paved=True) for x in range(width) for y in range(height)}
    for (x, y), (cf, h, t) in (bldg or {}).items():
        hexes[(x, y)] = HexData(0, Terrain.BUILDING, bldg_cf=cf, bldg_elev=h, bldg_type=t)
    return Board(width, height, hexes)


def _two(board, me_xy, you_xy, me="Locust LCT-1V", you="Locust LCT-1V"):
    g = Game(rl_unit_name=me, opponent_unit_names=you, board=board,
             rl_start=me_xy, opp_starts=you_xy)
    g.reset(seed=0)
    return g, g.rl_unit, g.opp_units[0]


class TestRule:

    def test_calc_elevation(self):
        """Entity.calcElevation with climb mode off (a displacement): from the
        street onto the ground floor; into a collapsed known basement its
        floor; from a roof into a taller building at the roof's level;
        in place the elevation kept; from inside out onto the street."""
        b = _town(bldg={(3, 3): (40, 3, 2), (3, 4): (40, 5, 2), (4, 4): (40, 1, 2)})
        assert calc_elevation(b, (2, 3), (3, 3), 0, False, 0) == 0
        b._bldg_basement[3][3] = BASEMENT_NAMES.index("ONE_DEEP_NORMAL")
        b._bldg_basement_collapsed[3][3] = True
        assert calc_elevation(b, (2, 3), (3, 3), 0, False, 0) == -1
        assert calc_elevation(b, (4, 4), (3, 4), 1, False, 1) == 1          # roof 1 -> inside floor 1
        assert calc_elevation(b, (3, 4), (3, 4), 0, False, 0) == 0
        assert calc_elevation(b, (3, 4), (2, 4), 0, False, 0) == 0

    def test_in_place_fall_heights(self):
        """Java's in-place fall heights inside (``Game.in_place_fall_height``):
        a failed roll in the move (doEntityFallsInto) on the ground floor of
        a hex whose basement is rolled: the basement's depth; not rolled: the
        floor below the building's top (negative: no damage); the end of the
        phase (doEntityFall): elevation + the rolled basement's depth; on the
        roof or the street: None (the sim's 0)."""
        b = _town(bldg={(3, 3): (90, 3, 4)})
        g, me, you = _two(b, (6, 6), (0, 0))
        me.place(3, 3, 0)
        assert g.in_place_fall_height(me, moving=True) == -3
        g.board._bldg_basement[3][3] = BASEMENT_NONE
        assert g.in_place_fall_height(me, moving=True) == 0
        g.board._bldg_basement[3][3] = BASEMENT_NAMES.index("ONE_DEEP_HEAD")
        assert g.in_place_fall_height(me, moving=True) == 1
        assert g.in_place_fall_height(me, moving=False) == 1
        me.place(3, 3, -1)
        assert g.in_place_fall_height(me, moving=False) == 0
        me.place(3, 3, 3)
        assert g.in_place_fall_height(me, moving=True) is None

    def test_a_stay_keeps_the_unit_inside(self):
        """A unit inside keeps its elevation through a stay, a turn, getting
        up and a fall in place (Java changes a unit's elevation only by a
        step into a hex)."""
        b = _town(bldg={(3, 3): (90, 3, 4)})
        g, me, you = _two(b, (6, 6), (0, 0))
        me.place(3, 3, 0)
        me.prone = True
        g.board._bldg_basement[3][3] = BASEMENT_NONE
        moves = enumerate_moves(me, g.board, [you])
        assert {(m["dest_x"], m["dest_y"]) for m in moves} == {(3, 3)}
        assert sorted(m["mp_used"] for m in moves) == [0, 2, 2, 2, 2, 2, 2]
        up = next(m for m in moves if m["mp_used"] == 2 and m["facing"] == 4)
        g.rng = _JavaDice([6, 6], {})            # the get-up roll made
        g._execute_move(me, moves, moves.index(up), (you.x, you.y))
        assert not me.prone and me.facing == 4 and unit_elevation(me, g.board) == 0
        g._seat_after_fall(me, 3, 3)
        assert unit_elevation(me, g.board) == 0

    def test_locked_in_and_princess(self):
        """The collapse filter's lock-in (own mass on the start hex): a prone
        Locust in a light building (2 x 20 + 10 > 15) has the stay alone, in
        the RL list and in Princess's validated paths alike (her stay prone
        has no step); a hardened one (90) lets it get up."""
        from megamek_gym.sim.princess_paths import validate_paths
        b = _town(bldg={(3, 3): (15, 2, 1), (4, 4): (90, 2, 4)})
        g, me, you = _two(b, (0, 0), (3, 3))
        you.place(3, 3, 0)
        you.prone = True
        assert len(enumerate_moves(you, g.board, [me])) == 1
        paths = candidate_paths(you, g.board, me)
        assert {m["mp_used"] for m in paths} == {0, 1, 2, 3, 2}
        valid = validate_paths(paths, you, g.board, (me.x, me.y), others={})
        assert [(m["mp_used"], bool(m.get("prone"))) for m in valid] == [(0, True)]
        you.place(4, 4, 0)
        assert len(enumerate_moves(you, g.board, [me])) == 7

    def test_basement_unit_crushed_by_a_collapse(self):
        """A unit in a basement is destroyed when the building collapses: at
        CF 0 at the end of the movement phase (``_apply_building_damage``,
        collapse damage from the phase CF), and when absorbed fire brings the
        hex down."""
        from megamek_gym.sim.firing import apply_damage
        from megamek_gym.sim.unit import Location
        b = _town(bldg={(3, 3): (15, 2, 1)})
        g, me, you = _two(b, (6, 6), (0, 0))
        me.place(3, 3, -1)
        g.board._bldg_basement[3][3] = BASEMENT_NAMES.index("ONE_DEEP_NORMAL")
        g.board._bldg_cf[3][3] = g.board._bldg_phase_cf[3][3] = 0
        g._apply_building_damage()
        assert me.destroyed and g.board._bldg_group[3][3] == -1
        b2 = _town(bldg={(3, 3): (1, 2, 1)})
        g2, me2, _ = _two(b2, (6, 6), (0, 0))
        me2.place(3, 3, -1)
        g2.board._bldg_basement[3][3] = BASEMENT_NAMES.index("ONE_DEEP_NORMAL")
        apply_damage(me2, Location.CT, 5, board=g2.board, rng=_JavaDice([], {}))
        assert me2.destroyed and g2.board._bldg_group[3][3] == -1
