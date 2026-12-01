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
from megamek_gym.sim.princess_paths import RoundPaths, candidate_paths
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
            if r["before"].get("crew_unconscious") and len(java) > 1:
                # the harness's M-pilot-out (java_corpus mechanism): Java
                # enumerates for the client's woken copy (RLBotClient.java:
                # 549-552); the server's unit, and the sim's, stand still
                assert sim == [(me.x, me.y, me.facing, False)], r["id"]
                n["M-pilot-out: unconscious, Java lists the woken copy's moves"] += 1
                continue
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
            "more (prone): B3": 25, "more (standing): B3": 7,
            "M-pilot-out: unconscious, Java lists the woken copy's moves": 1,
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


def _town_exits(width=8, height=8, bldg=None):
    """``_town`` with building hexes {(x, y): (cf, height, type, exits)}."""
    hexes = {(x, y): HexData(0, Terrain.ROAD, paved=True) for x in range(width) for y in range(height)}
    for (x, y), (cf, h, t, ex) in (bldg or {}).items():
        hexes[(x, y)] = HexData(0, Terrain.BUILDING, bldg_cf=cf, bldg_elev=h, bldg_type=t,
                                bldg_exits=ex)
    return Board(width, height, hexes)


def _facing_towards(board, frm, to):
    return board.neighbor_table[frm[0]][frm[1]].index(to)


class TestPhysicalIntoBuilding:
    """A kick or punch at a unit inside a building from outside it, or from
    inside another building, is impossible (PhysicalAttackAction.java:140-151,
    ``melee.building_allows_physical``): Princess's choice
    (``select_best_physical``) and the attacks it scores."""

    def _setup(self, height=2, attacker_xy=(3, 2), target_elev=0, bldg=None):
        b = _town_exits(bldg=bldg or {(3, 3): (90, height, 4, 0)})
        g, me, you = _two(b, (6, 6), (0, 0), me="Hunchback HBK-4G", you="Hunchback HBK-4G")
        me.place(3, 3, target_elev)
        me.prone = False
        you.place(*attacker_xy, 0)            # the street, or inside on the ground floor
        you.facing = _facing_towards(b, attacker_xy, (3, 3))
        return g, b, me, you

    def test_from_outside_impossible(self):
        from megamek_gym.sim import melee
        g, b, me, you = self._setup()
        assert in_building(me, b) and not in_building(you, b)
        # the levels alone allow both (same base level 0)
        assert melee.kick_elevation_ok(you, me, b) and melee.punch_elevation_ok(you, me, b)
        assert not melee.can_kick(you, me, b)
        assert not any(melee.can_punch(you, me, arm, b) for arm in (0, 1))
        assert melee.physical_options(you, me, b) == []
        assert melee.select_best_physical(you, me, board=b) is None

    def test_seeded_control_without_the_rule(self, monkeypatch):
        """The same attack with the building rule switched off is possible,
        and so is the same geometry with the target outside the building
        (its hex without a building): the rule is what refuses it."""
        from megamek_gym.sim import melee
        g, b, me, you = self._setup()
        monkeypatch.setattr(melee, "building_allows_physical", lambda a, t, bd: True)
        assert melee.can_kick(you, me, b)
        # Princess's own refusal of a target inside (PhysicalCalculator.java:
        # 418-424) still holds; with it off as well she attacks the unit
        assert melee.select_best_physical(you, me, board=b) is None
        monkeypatch.setattr(melee, "in_building", lambda u, bd: False)
        assert melee.select_best_physical(you, me, board=b) is not None
        monkeypatch.undo()
        b2 = _town_exits()
        g2, me2, you2 = _two(b2, (6, 6), (0, 0), me="Hunchback HBK-4G", you="Hunchback HBK-4G")
        me2.place(3, 3, 0)
        you2.place(3, 2, 0)
        you2.facing = _facing_towards(b2, (3, 2), (3, 3))
        assert melee.can_kick(you2, me2, b2)

    def test_on_the_roof_is_not_inside(self):
        """A target on the roof (elevation = the building's height) is not
        inside: from the street of a 1-level building it can be punched."""
        from megamek_gym.sim import melee
        g, b, me, you = self._setup(height=1, target_elev=1)
        assert not in_building(me, b)
        assert any(melee.can_punch(you, me, arm, b) for arm in (0, 1))

    def test_same_building_and_another_building(self):
        """From inside the same building (two connected hexes) the attack is
        possible; from inside another building it is not."""
        from megamek_gym.sim import melee
        same = {(3, 3): (90, 2, 4, 63), (3, 2): (90, 2, 4, 63)}
        g, b, me, you = self._setup(bldg=same)
        assert b._bldg_group[3][3] == b._bldg_group[3][2]
        assert in_building(you, b) and in_building(me, b)
        assert melee.can_kick(you, me, b)
        other = {(3, 3): (90, 2, 4, 0), (3, 2): (90, 2, 4, 0)}
        g, b, me, you = self._setup(bldg=other)
        assert b._bldg_group[3][3] != b._bldg_group[3][2]
        assert in_building(you, b) and in_building(me, b)
        assert not melee.can_kick(you, me, b)
        assert melee.select_best_physical(you, me, board=b) is None

    def test_princess_in_the_same_building_targets_the_building(self):
        """Inside the same building the kick is possible by the attack's own
        rule, but Java's Princess scores her attacks against a
        ``BuildingTarget`` whenever the target is inside a building, wherever
        she stands (PhysicalCalculator.java:418-424): her choice is no attack
        on the unit, and the physical phase flags the unported building
        attack. Control: the same two hexes as one building with the target
        on the roof (not inside) -- she attacks the unit, no flag."""
        from megamek_gym.sim import melee
        same = {(3, 3): (90, 2, 4, 63), (3, 2): (90, 2, 4, 63)}
        g, b, me, you = self._setup(bldg=same)
        assert in_building(you, b) and in_building(me, b)
        assert melee.can_kick(you, me, b)
        assert melee.select_best_physical(you, me, board=b) is None
        assert melee.attacks_the_building_unported(you, me, b)
        assert g._resolve_physical([{}]) == []
        assert g.physical_unported == [{"attacker": you.entity_id, "target": me.entity_id,
                                        "unported": "physical attack at the building of a "
                                                    "unit inside (B4)"}]
        g, b, me, you = self._setup(bldg={(3, 3): (90, 1, 4, 63), (3, 2): (90, 1, 4, 63)},
                                    target_elev=1)
        you.place(3, 2, 1)
        assert not in_building(me, b)
        assert melee.select_best_physical(you, me, board=b) is not None
        assert not melee.attacks_the_building_unported(you, me, b)
        assert len(g._resolve_physical([{}])) == 1
        assert not getattr(g, "physical_unported", None)

    def test_physical_phase_flags_the_building_attack(self):
        """The game's physical phase: Princess next to the RL unit inside the
        building makes no attack on it; Java's Princess would attack the
        building (a BuildingTarget, PhysicalCalculator.java:420-424; not
        ported, B4), so the round log flags it. Control: the RL unit on the
        street, attacked as usual, no flag."""
        g, b, me, you = self._setup()
        assert g._resolve_physical([{}]) == []
        assert g.physical_unported == [{"attacker": you.entity_id, "target": me.entity_id,
                                        "unported": "physical attack at the building of a "
                                                    "unit inside (B4)"}]
        b2 = _town_exits()
        g2, me2, you2 = _two(b2, (6, 6), (0, 0), me="Hunchback HBK-4G", you="Hunchback HBK-4G")
        me2.place(3, 3, 0)
        you2.place(3, 2, 0)
        you2.facing = _facing_towards(b2, (3, 2), (3, 3))
        assert len(g2._resolve_physical([{}])) == 1
        assert not getattr(g2, "physical_unported", None)

    def test_attacker_inside_target_outside(self):
        """Java checks the target only: from inside a building a unit may
        kick one standing on the street."""
        from megamek_gym.sim import melee
        b = _town_exits(bldg={(3, 3): (90, 2, 4, 0)})
        g, me, you = _two(b, (6, 6), (0, 0), me="Hunchback HBK-4G", you="Hunchback HBK-4G")
        you.place(3, 3, 0)
        me.place(3, 2, 0)
        you.facing = _facing_towards(b, (3, 3), (3, 2))
        assert in_building(you, b) and not in_building(me, b)
        assert melee.can_kick(you, me, b)


class TestReplyElevation:
    """``reply.predict_replies`` hands Princess's ranking the RL unit with its
    own elevation (``obs_with_elevation``, as ``Game._opponent_moves`` does)
    and, per destination, the elevation the representative move leaves it at
    (``elevation.move_end_elevation``): inside its hex it stays inside."""

    def test_rl_unit_inside_keeps_its_elevation(self, monkeypatch):
        from megamek_gym.sim import reply
        b = _town_exits(bldg={(3, 3): (120, 3, 4, 0)})
        g, me, you = _two(b, (6, 6), (3, 5), me="Locust LCT-1V", you="Hunchback HBK-4G")
        me.place(3, 3, 0)
        me.prone = False
        g.rl_moves_first = True
        assert in_building(me, b)
        seen = {}
        orig = reply.select_move

        def spy(cands, opp_obs, e_obs, *a, **kw):
            seen[(e_obs["x"], e_obs["y"])] = e_obs.get("elevation")
            return orig(cands, opp_obs, e_obs, *a, **kw)
        monkeypatch.setattr(reply, "select_move", spy)
        legal = enumerate_moves(me, b, [you])
        reply.predict_replies(g, legal)
        assert seen[(3, 3)] == 0                   # inside, not the roof's 3
        for (x, y), e in seen.items():
            if (x, y) != (3, 3):
                assert e == b._bldg_elev[x][y], (x, y)


class TestPrincessPhysicalElevation:
    """Princess's physical guess reads the units' own elevations
    (FireControl.guessToHitModifierPhysical, FireControl.java:524-527:
    ``getElevation()``), not where a move puts a unit in their hexes."""

    def test_kick_guess_from_inside(self):
        from megamek_gym.sim import princess_physical as pp
        b = _town_exits(bldg={(3, 3): (90, 2, 4, 0)})
        g, me, you = _two(b, (6, 6), (0, 0), me="Hunchback HBK-4G", you="Hunchback HBK-4G")
        you.place(3, 3, 0)                    # Princess inside, ground floor
        me.place(3, 2, 0)                     # the enemy on the street
        f = _facing_towards(b, (3, 3), (3, 2))
        you.facing = f
        move = {"dest_x": 3, "dest_y": 3, "facing": f, "mp_used": 0, "hexes_moved": 0}
        unit_obs = pp.obs_with_elevation(you, b)
        assert unit_obs["elevation"] == 0
        ctx = pp.physical_context(unit_obs, pp.obs_with_elevation(me, b), b, True)
        assert ctx.my_elev == 0
        assert pp.my_kick_tn(move, unit_obs, ctx, b) is not None
        # control: without the unit's elevation the guess puts her on the
        # roof (2), above the enemy's top (1): no kick
        bare = you.to_obs_dict()
        ctx0 = pp.physical_context(bare, me.to_obs_dict(), b, True)
        assert ctx0.my_elev == 2 and pp.my_kick_tn(move, bare, ctx0, b) is None


class TestStackingLevels:
    """Java's level-aware stacking (Compute.stackingViolation, Compute.
    isEnemyIn) against a unit inside a building, in the RL list and in
    Princess's paths (``movement.stacking_ok``)."""

    def _setup(self, height, cf=500, mover="Hunchback HBK-4G", mover_xy=(3, 2)):
        b = _town_exits(bldg={(3, 3): (cf, height, 4, 0)})
        g = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names=mover, board=b,
                 rl_start=(6, 6), opp_starts=(3, 1))
        g.reset(seed=0)
        me, you = g.rl_unit, g.opp_units[0]
        me.place(3, 3, 0)
        me.prone = False
        you.place(*mover_xy, 0)
        you.facing = _facing_towards(b, mover_xy, (3, 3)) if b.hex_distance(*mover_xy, 3, 3) == 1 else 3
        return g, b, me, you

    @staticmethod
    def _ends(moves):
        return {(m["dest_x"], m["dest_y"]) for m in moves}

    def test_roof_above_an_enemy_inside(self):
        """Height 2: a mek from the street climbs onto the roof, two levels
        above the enemy on the ground floor (no overlap): the hex is in both
        lists. Height 1: the roof step overlaps the enemy's levels
        (isEnemyIn): refused."""
        g, b, me, you = self._setup(2)
        assert (3, 3) in self._ends(enumerate_moves(you, b, [me]))
        assert (3, 3) in self._ends(candidate_paths(you, b, me))
        g, b, me, you = self._setup(1)
        assert (3, 3) not in self._ends(enumerate_moves(you, b, [me]))
        assert (3, 3) not in self._ends(candidate_paths(you, b, me))

    def test_control_enemy_on_the_roof(self):
        """The roof rule (``_building_allows_stacking``): an enemy on the roof
        of a height-2 building blocks it."""
        g, b, me, you = self._setup(2)
        me.place(3, 3, 2)
        assert (3, 3) not in self._ends(enumerate_moves(you, b, [me]))
        assert (3, 3) not in self._ends(candidate_paths(you, b, me))

    def test_paths_around_the_hex_the_rl_unit_left(self):
        """Princess's paths found when the round began around the hex the RL
        unit has since left (``RoundPaths`` on ``_rl_moved_from``) see it as
        it stood there then: inside a height-2 building the hex is in her list
        (the roof above it is free); the roof rule (the unit on the roof)
        would refuse it. The RL unit's new hex is beyond her reach, so the
        paths are not found again."""
        b = _town_exits(width=14, height=14, bldg={(3, 3): (500, 2, 4, 0)})
        g = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names="Hunchback HBK-4G",
                 board=b, rl_start=(13, 13), opp_starts=(3, 1))
        g.reset(seed=0)
        me, you = g.rl_unit, g.opp_units[0]
        you.place(3, 1, 0)
        me.place(3, 3, 0)
        me.prone = False
        g._move_rl([{"dest_x": 3, "dest_y": 3, "facing": me.facing, "mp_used": 0,
                     "hexes_moved": 0, "success_probability": 1.0, "path": ()}], 0)
        assert g._rl_moved_from == (3, 3) and g._rl_moved_from_occupant == (0, False)
        me.place(3, 9, 0)                   # 8 hexes from her: not found again
        assert (3, 9) not in RoundPaths(you, b, (3, 3), (0, False)).ends
        assert (3, 3) in self._ends(g._opponent_moves(you, rl_has_moved=True))
        g._rl_moved_from_occupant = None                # the roof rule
        assert (3, 3) not in self._ends(g._opponent_moves(you, rl_has_moved=True))

    def test_jump_onto_a_tall_building_with_an_enemy_inside(self):
        """A jump onto a building of height 3 (entering at its ground floor,
        calcElevation) with an enemy on that floor is a stacking violation;
        the roof rule alone lets it land."""
        from megamek_gym.sim import movement
        g, b, me, you = self._setup(3, mover="Jenner JR7-D", mover_xy=(3, 0))
        jumps = movement._enumerate_jump_moves(you, b, enemy_xy=(3, 3),
                                               occupant=movement.stacking_occupant(me, b))
        assert (3, 3) not in self._ends(jumps)
        assert (3, 3) not in self._ends(enumerate_moves(you, b, [me]))
        roof_rule = movement._enumerate_jump_moves(you, b, enemy_xy=(3, 3))
        assert (3, 3) in self._ends(roof_rule)

    def test_against_the_roof_rule_for_a_unit_on_the_roof(self, fixture):
        """A unit on the roof: the level checks are the old roof rule
        (``_building_allows_stacking``) on every building hex of City
        (Downtown), every mover hex within 6 (a jump) or next to it with a
        climb of at most 2 levels onto the roof (a step the sim's searches
        take), standing / prone -- except one class, where the roof rule let
        a mek walk onto the occupied roof: a step from a lower roof onto a
        building whose top is above level 2. Java's ``stackingViolation``
        reads the hex's level there (``calcElevation`` branch B from the start
        hex: no overlap with the roof), but the step itself overlaps the unit
        on the roof (``Compute.isEnemyIn`` at the roof) and is refused."""
        from megamek_gym.sim import movement
        from megamek_gym.sim.elevation import hex_elevation
        b = _file_board(fixture[0])

        class _M:
            def __init__(self, x, y, prone):
                self.x, self.y, self.prone = x, y, prone
                self.elevation, self.elevation_at = hex_elevation(b, x, y), (x, y)
        n = 0
        differ = set()
        for dx in range(b.width):
            for dy in range(b.height):
                h = b._bldg_elev[dx][dy]
                if h <= 0:
                    continue
                for sx in range(b.width):
                    for sy in range(b.height):
                        d = b.hex_distance(sx, sy, dx, dy)
                        if not 0 < d <= 6:
                            continue
                        climb = abs(b._elev[dx][dy] + h
                                    - b._elev[sx][sy] - hex_elevation(b, sx, sy)) <= 2
                        for jumping in ((False, True) if d == 1 and climb else (True,)):
                            want = movement._building_allows_stacking(b, sx, sy, dx, dy,
                                                                     jumping=jumping)
                            entering = movement._calc_entering_building_elevation(
                                b, sx, sy, dx, dy, h, jumping=jumping)
                            for mp in (False, True):
                                for op in (False, True):
                                    got = movement.stacking_ok(
                                        b, _M(sx, sy, mp), dx, dy,
                                        (hex_elevation(b, dx, dy), op), jumping=jumping)
                                    n += 1
                                    if got != want:
                                        assert (not jumping and want and not got
                                                and entering != h
                                                and b._elev[dx][dy] + h > 2
                                                and hex_elevation(b, sx, sy) > 0), \
                                            (sx, sy, dx, dy, mp, op, jumping)
                                        differ.add((sx, sy, dx, dy))
        assert n > 10000
        assert differ          # the class exists on Downtown


class TestExitFromABuilding:
    """Princess's move from inside a building either stays in its hex or is
    executed flagged ``unported`` (scope step B3: Java's exit rules --
    passBuildingWall, the per-step collapse check -- are not ported)."""

    @pytest.mark.parametrize("prone", [True, False])
    @pytest.mark.parametrize("rl_xy", [(0, 0), (8, 14)])
    def test_stays_or_flagged(self, prone, rl_xy):
        b = _town(16, 17, bldg={(8, 8): (15, 2, 1)})
        g = Game(rl_unit_name="Locust LCT-1V", opponent_unit_names="Locust LCT-1V", board=b,
                 rl_start=rl_xy, opp_starts=(8, 3))
        g.reset(seed=1)
        you = g.opp_units[0]
        you.place(8, 8, 0)
        you.prone = prone
        you.facing = 0
        assert in_building(you, g.board)
        g.board.begin_phase()
        info, = g._move_all_opponents(rl_has_moved=True)
        left = (you.x, you.y) != (8, 8)
        assert left == bool(info.get("unported")), info
        if left:
            assert info["unported"] == "move out of a building (scope step B3)"
        # the far start (0, 0): MoveToContact walks her out (Java does too,
        # PathRanker.java:271-273); the near one keeps her inside
        assert left == (rl_xy == (0, 0))

    def test_outcome_parity_counts_it(self, monkeypatch):
        """``outcome_parity``'s sim record counts a flagged move
        (``exit_<side>_unported``; the gate's ``exits``,
        tests/test_parity_gate.py)."""
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))
        import outcome_parity as op
        real = game_movement.MovementPhaseMixin._execute_move

        def flagged(self, unit, moves, action, enemy_xy=None):
            info = real(self, unit, moves, action, enemy_xy)
            if info is not None and unit is not self.rl_unit:
                info["unported"] = "move out of a building (scope step B3)"
            return info
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_execute_move", flagged)
        cell = dict(arm="princess", rl_unit="Locust LCT-1V", opp_unit="Locust LCT-1V",
                    board=DOWNTOWN, rl_start=[8, 1], opp_start=[8, 16], max_rounds=3,
                    epsilon=0.2, standoff=None, policy="engage")
        rec = op.play_sim_game(cell, 0)
        assert rec["rolls"].get("exit_opp_unported", 0) >= 1
        assert "exit_rl_unported" not in rec["rolls"]


class TestSkidDisplacementClimb:
    """``processSkidDisplacement`` rechecks stacking after a displacement
    with the skidder's climb mode (TWGameManager.java:4135; on), the first
    check with climb mode off (:4108). 1 vs N only."""

    def test_recheck_with_climb_mode(self):
        b = _town(bldg={(3, 3): (500, 2, 4)})
        g = Game(rl_unit_name="Locust LCT-1V",
                 opponent_unit_names=["Locust LCT-1V", "Locust LCT-1V"], board=b,
                 rl_start=(6, 6), opp_starts=[(0, 0), (0, 7)])
        g.reset(seed=0)
        skidder, a, roof = g.rl_unit, g.opp_units[0], g.opp_units[1]
        g.board._bldg_basement[3][3] = BASEMENT_NONE
        skidder.place(3, 3, 0)               # skidded in: ground floor
        a.place(3, 3, 0)                     # in its way on the ground floor
        roof.place(3, 3, 2)                  # on the roof
        info = {}
        g._skid_displacement(skidder, 0, info)
        moved = {r["target"] for r in info.get("skid_displaced", [])}
        # climb off: the skidder at 0 meets the unit on the ground floor;
        # then climb on (calcElevation branch C: at the bottom of its hex in
        # climb mode -> the roof, 2) meets the unit on the roof
        assert moved == {a.entity_id, roof.entity_id}
        assert (roof.x, roof.y) != (3, 3)

    def test_control_climb_off_throughout(self, monkeypatch):
        b = _town(bldg={(3, 3): (500, 2, 4)})
        g = Game(rl_unit_name="Locust LCT-1V",
                 opponent_unit_names=["Locust LCT-1V", "Locust LCT-1V"], board=b,
                 rl_start=(6, 6), opp_starts=[(0, 0), (0, 7)])
        g.reset(seed=0)
        skidder, a, roof = g.rl_unit, g.opp_units[0], g.opp_units[1]
        g.board._bldg_basement[3][3] = BASEMENT_NONE
        skidder.place(3, 3, 0)
        a.place(3, 3, 0)
        roof.place(3, 3, 2)
        real = type(g)._stacked_with
        monkeypatch.setattr(type(g), "_stacked_with",
                            lambda self, unit, climb=False: real(self, unit, False))
        info = {}
        g._skid_displacement(skidder, 0, info)
        moved = {r["target"] for r in info.get("skid_displaced", [])}
        assert moved == {a.entity_id}
        assert (roof.x, roof.y) == (3, 3)
