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

import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest

from megamek_gym.pytest_plugin import megamek_dir_for
from megamek_gym.sim import game_movement
from megamek_gym.sim.board import (
    BASEMENT_NAMES, BASEMENT_NONE, Board, HexData, Terrain,
)
from megamek_gym.sim.elevation import calc_elevation, in_building, unit_elevation
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves, skid_checks
from megamek_gym.sim.princess_paths import RoundPaths, candidate_paths
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.reconstruct import reconstruct_unit
from tests.test_skid_unit import _armor, _java_crits, _JavaDice, _split, REMOVE_PUSHED
from tools.validation.building_states import (
    DOWNTOWN, FIXTURE, SKID_TRIGGER, apply_state, load_fixture,
)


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
    the building record before it. A basement for infantry only (the merged
    Java's roll of 9) logs the fall and rolls nothing: no unit falls into it
    (BuildingCollapseHandler.java:308-311; the kind from the hex's next
    ``basement_collapse`` record)."""
    events = [(p["seq"], "psr", p) for p in log["psrs"]]
    events += [(h["seq"], "hit", h) for h in log["hit_locations"]]
    events += [(c["seq"], "crew", c) for c in log["crew_rolls"]]
    events += [(c["seq"], "crit", c) for c in log["crits"]]
    events += [(b["seq"], "breach", b) for b in log["breaches"] if b["roll"] >= 0]
    events += [(e["seq"], "bldg", e) for e in log["building_events"]]
    first_fire = min((w["seq"] for w in log["weapon_attacks"]), default=None)
    out = []
    last_bldg = 0           # index in out after the last building record
    events.sort(key=lambda t: t[0])
    no_fall = set()         # seq of the falls into a basement no mek falls into
    for k, (seq, kind, e) in enumerate(events):
        if kind == "bldg" and e["kind"] == "basement_fall":
            nxt = next((b for _s, kb, b in events[k + 1:] if kb == "bldg"
                        and b["kind"] == "basement_collapse" and (b["x"], b["y"]) == (e["x"], e["y"])), None)
            if nxt is not None and nxt["detail"] == "ONE_DEEP_NORMAL_INFANTRY_ONLY":
                no_fall.add(seq)
    for seq, kind, e in events:
        if first_fire is not None and seq > first_fire:
            break
        if kind == "bldg":
            if e["kind"] == "basement_roll":
                out += _split(e["value"])
            elif e["kind"] == "basement_fall" and seq not in no_fall:
                turn = (e["value2"] - e["value"]) % 6
                out.insert(last_bldg, turn or 6)
            last_bldg = len(out)
            continue
        if kind == "crew" and (e["roll"] < 0 or e["kind"] == "wake_up"):
            continue
        if kind == "hit" and e["table"] in ("kick", "punch"):
            out.append(e["roll"])
            continue
        if kind == "psr":
            # an automatic failure rolls no dice but still falls; a failed
            # roll that is not a fall roll (fall_facing -1) rolls no direction
            # (as tests/test_skid_unit.py's ``_dice``, T-705)
            if e["roll"] >= 0:
                out += _split(e["roll"])
            if not e["passed"] and e["fall_facing"] >= 0:
                out.append(("fall", e["entity_id"], e["fall_facing"]))
            continue
        out += _split(e["roll"])
    return out


def _rebuild(u: dict):
    """The sim unit of a Java unit dict, with the jump jets a critical hit
    destroyed taken off (the state corpus's ``rebuild_unit``: ``jj_out``
    from the slots that are no longer hittable; ``reconstruct_unit`` alone
    keeps every jet, and a Jenner that lost two would be offered Java's jumps
    of 5 MP instead of 3)."""
    from tests.sim_validation.corpus import slim_unit
    from megamek_gym.sim.unit import LOC_NAMES as _LN
    unit = reconstruct_unit(u, _name(u))
    for loc, n in (slim_unit(u).get("jj_out") or {}).items():
        key = Location(_LN.index(loc))
        if key in unit.jump_jets_remaining:
            unit.jump_jets_remaining[key] = max(0, unit.jump_jets_remaining[key] - n)
    return unit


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
    me = _rebuild(before)
    you = None
    if other is not None:
        you = _rebuild(other)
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


#: skids into a building the sim does not replay: record id -> (tag, owner)
SKID_KNOWN = {
    # a skid into an occupied building hex whose charge collapses it, on into
    # the next building (its basement roll and collapse): the target's avoid
    # roll, the collapse damage and the onward skid (TWGameManager.java:
    # 5140-5440); the sim leaves 10 of Java's dice
    "topup/downtown_preta_preta_s1_4:4": ("collapse", "TODO.md T-701"),
}


class TestSkidIntoBuilding:

    def test_fixture(self, fixture):
        """61 skids into a building in 157 Downtown games (megamek
        6463b6e96d); 51 kept (the move identified by Java's own records), 6
        whose records leave several skid lines, 3 with another roll before the
        skid and 1 with no legal move carrying Java's skid left out."""
        _, fx = fixture
        assert fx["games"] == 157
        assert fx["counts"] == {
            "inside: decisions": 357, "skid: kept": 51,
            "skid: left out, another roll before the skid": 3,
            "skid: left out, no legal move has Java's skid": 1,
            "skid: left out, several skid lines": 6, "skid: skid_charge records": 61}
        assert sum(r["kind"] == "skid" for r in fx["records"]) == 51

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
        assert {b[0]: b[1] for b in bad} == {k: v[0] for k, v in SKID_KNOWN.items()}, bad[:5]
        # inside: the skid stops on the ground floor (basement none, or one
        # that holds); basement collapse: the double fall into it; collapse:
        # the hex at CF 0 collapses at the end of the movement phase on a unit
        # in its basement (crushed); 3 of the basement collapses are a
        # basement for infantry only (no mek falls in); 1 collapse: SKID_KNOWN
        assert dict(n) == {
            "inside": 37, "basement collapse": 8, "collapse": 4,
            "skipped: ammunition explosion": 1,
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


def _variants(moves) -> set:
    """(end hex, facing, jump, MP, hexes moved) of a move list (Java lists the
    stay up to three times -- the empty path and each pass's start node --,
    the sim once: compared as sets, as the state corpus does)."""
    return {(m["dest_x"], m["dest_y"], m["facing"], bool(m.get("is_jump")), m["mp_used"],
             m["hexes_moved"]) for m in moves}


def _java_variants(rec) -> set:
    return {(m[0], m[1], m[2], m[5], m[3], m[4]) for m in rec["legal"]}


def _skid_targets(rec, eid) -> list:
    return [(p["target_number"], p["passed"]) for p in sorted(rec["roll_log"]["psrs"],
                                                               key=lambda p: p["seq"])
            if p["entity_id"] == eid and p["trigger"] == SKID_TRIGGER]


#: the side a fall lands on by its turn, the fall's d6 - 1 (TWGameManager.java:24885-24901)
FALL_SIDES = ("front", "right", "right", "rear", "left", "left")



def _makes_roll(m, trigger, me) -> bool:
    """Whether move *m* can make the end-of-move roll *trigger*: running with
    damage follows a run (Entity.checkRunningWithDamage, MovePathHandler.java:
    1328), a landing roll a jump; any move for the other rolls."""
    if trigger == "running with damaged hip actuator or gyro":
        return not m.get("is_jump") and m["mp_used"] > me.walk_mp
    if trigger.startswith(("landing", "jumping")):
        return bool(m.get("is_jump"))
    return True


def inside_move(rec, game, me):
    """The move Java's unit made from inside, as a move of the sim's list
    (Java's list, ``test_legal_lists``), or (None, why). The raw observations
    do not store the action: the move is the one of the list Java's records
    single out -- the end state (hex, facing, prone, and MP and hexes moved
    while the round lasts) for a move that did not fall (one that fell at its
    end hex: the facing whose turn to Java's fall facing gives the fall's hit
    side; docs/experiments/2026-12-17-t950-standup-roof.md), and for every run the
    skid checks of its path (``movement.skid_checks``: target numbers in order,
    up to the failed one); a "getting up" roll that failed ends any get-up of
    the list in a fall in place. Several candidates whose paths differ before
    the end (or the failure) leave it out (counted)."""
    eid = me.entity_id
    after = rec["after"].get(str(eid))
    log = rec["roll_log"]
    first_fire = min((w["seq"] for w in log["weapon_attacks"]), default=None)
    psrs = [p for p in log["psrs"] if p["entity_id"] == eid
            and (first_fire is None or p["seq"] < first_fire)]
    moves = enumerate_moves(me, game.board, list(game.opp_units))
    getup = [p for p in psrs if p["trigger"] == "getting up"]
    if getup and not getup[0]["passed"]:
        # (a jump of a prone unit starts with GET_UP too: the first get-up
        # of the list, the fall in place is the same)
        cands = [m for m in moves if m["mp_used"] > 0]
        return ((cands[0], None) if cands else (None, "a failed get-up with no get-up listed"))
    skids = [(p["target_number"], p["passed"]) for p in psrs if p["trigger"] == SKID_TRIGGER]
    failed = bool(skids) and not skids[-1][1]
    base = me.base_piloting_target()

    def skid_ok(m):
        if m.get("is_jump") or not (m["mp_used"] > me.walk_mp) or me.run_mp <= 1:
            return not skids
        checks = skid_checks(game.board, me.x, me.y, me.facing, tuple(map(tuple, m["path"])),
                             m.get("backward_mask", 0), me.prone)
        ts = [(base + c[1], None) for c in checks]
        if failed:
            return [t for t, _ in ts[:len(skids)]] == [t for t, _ in skids]
        return [t for t, _ in ts] == [t for t, _ in skids]
    cands = [m for m in moves if skid_ok(m) and (not me.prone or (m["mp_used"] > 0) == bool(getup))]
    if not failed:
        if after is None:
            return None, "the unit is gone after the move"
        # a fall at the end of the move (running with damage, a jump's
        # landing) turns the unit: Java's facing after it is the fall's,
        # (move's facing + the fall's d6 - 1) % 6, and the fall's hit side
        # names the turn (TWGameManager.java:24885-24901, :25124-25128)
        fall = next((p for p in psrs if not p["passed"] and p["fall_facing"] >= 0), None)
        if fall is None:
            cands = [m for m in cands if (m["dest_x"], m["dest_y"], m["facing"]) ==
                     (after["x"], after["y"], after["facing"])]
        else:
            side = next((h["side"] for h in sorted(log["hit_locations"], key=lambda h: h["seq"])
                         if h["entity_id"] == eid and h["seq"] > fall["seq"]), None)
            cands = [m for m in cands if (m["dest_x"], m["dest_y"]) == (after["x"], after["y"])
                     and (side is None
                          or FALL_SIDES[(fall["fall_facing"] - m["facing"]) % 6] == side)
                     and _makes_roll(m, fall["trigger"], me)]
        if rec["same_round"]:
            cands = [m for m in cands if (m["mp_used"], m["hexes_moved"]) ==
                     (after["mp_used"], after["delta_distance"])]
        if not cands:
            return None, "no move of the sim's list ends in Java's state"
    else:
        n = len(skids)

        def prefix(m):
            checks = skid_checks(game.board, me.x, me.y, me.facing, tuple(map(tuple, m["path"])),
                                 m.get("backward_mask", 0), me.prone)
            k = checks[n - 1][0]
            return tuple(map(tuple, m["path"][:k + 1])), m.get("backward_mask", 0) & ((2 << k) - 1)
        if not cands:
            return None, "no move of the sim's list has Java's skid checks"
        groups = {}
        for m in cands:
            groups.setdefault(prefix(m), m)
        if len(groups) > 1:
            # the paths up to the skid differ: one per prefix, the caller
            # keeps the one whose skid ends where Java's did
            return list(groups.values()), None
    if len({(tuple(map(tuple, m.get("path", ()))), m.get("backward_mask", 0), m["mp_used"],
             m["hexes_moved"], bool(m.get("is_jump"))) for m in cands}) > 1 and not failed:
        return None, "several moves end in Java's state"
    return cands[0], None


def check_inside(rec, megamek_dir) -> tuple[str, list]:
    """Replay one decision inside; (kind, differences)."""
    if rec["roll_log"]["weapon_attacks"]:
        # absorption and the firing phase's building damage: scope step B4
        return "skipped: weapon fire in the same log", []
    game, me, you = _game(megamek_dir, rec)
    move, why = inside_move(rec, game, me)
    if move is None:
        return f"skipped: {why}", []
    if isinstance(move, list):
        # a skid whose path before the failed check Java's records leave open:
        # the candidate whose skid ends in Java's state (each replayed on
        # Java's dice); none or several of them: a difference / left out
        def replays(m):
            try:
                return not check(rec, megamek_dir, move=m, single_attempt=True)[0]
            except (IndexError, ValueError, AssertionError):
                return False                # Java's dice ran out or out of step
        good = [m for m in move if replays(m)]
        if len(good) != 1:
            return ("walk / run out, skid (several paths)" if good else "walk / run out, skid",
                    [] if good else [f"no candidate of {len(move)} replays Java's skid"])
        move = good[0]
    psrs = {p["trigger"] for p in rec["roll_log"]["psrs"] if p["entity_id"] == me.entity_id}
    left = _leaves_hex_of(move, me)
    kind = ("jump out" if move.get("is_jump") else "walk / run out" if left
            else "get-up" if "getting up" in psrs else "stay")
    if SKID_TRIGGER in psrs and any(not p["passed"] for p in rec["roll_log"]["psrs"]
                                    if p["entity_id"] == me.entity_id
                                    and p["trigger"] == SKID_TRIGGER):
        kind += ", skid"
    diffs, _info = check(rec, megamek_dir, move=move, single_attempt=True)
    return kind, diffs


def _leaves_hex_of(move, unit) -> bool:
    return ((move["dest_x"], move["dest_y"]) != (unit.x, unit.y)
            or any(tuple(h) != (unit.x, unit.y) for h in move.get("path", ())))


class TestInsideDecisions:

    def test_fixture(self, fixture):
        _, fx = fixture
        assert fx["counts"]["inside: decisions"] == 357

    def test_legal_lists(self, fixture):
        """Every decision of a unit Java has inside a building: the sim's
        legal-move list is Java's -- every (end hex, facing, jump, MP, hexes
        moved) both ways: the stay alone where the collapse filter locks the
        unit in (own mass in the start hex), on the ground floor and in the
        basement; the walks, runs and jumps out of the building where it does
        not (buildings step B3; the 32 decisions B2 left short)."""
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
            sim = _variants(enumerate_moves(me, game.board, list(game.opp_units)))
            java = _java_variants(r)
            where = "basement" if r["before"]["elevation"] < 0 else "ground floor"
            if r["before"].get("crew_unconscious") and len(java) > 1:
                # the harness's M-pilot-out (java_corpus mechanism): Java
                # enumerates for the client's woken copy (RLBotClient.java:
                # 549-552); the server's unit, and the sim's, stand still
                assert _mask(enumerate_moves(me, game.board, list(game.opp_units))) == \
                    [(me.x, me.y, me.facing, False)], r["id"]
                n["M-pilot-out: unconscious, Java lists the woken copy's moves"] += 1
                continue
            if sim != java:
                bad.append((r["id"], sorted(sim - java)[:4], sorted(java - sim)[:4]))
            if len({v[:4] for v in java}) == 1:
                n[f"stay only, {where}"] += 1
            else:
                n[f"more ({'prone' if me.prone else 'standing'})"] += 1
        assert not bad, bad[:5]
        assert dict(n) == {
            "stay only, ground floor": 298, "stay only, basement": 35,
            "more (prone)": 13, "more (standing)": 2,
            "M-pilot-out: unconscious, Java lists the woken copy's moves": 1,
            "skipped: continued turn after a failed get-up": 8,
        }, dict(n)

    def test_moves_replayed_on_javas_dice(self, fixture):
        """The moves made from inside -- the stay, turns, getting up (a failed
        "getting up" falls in place: Java's height inside), and the walks,
        runs and jumps out of the building (buildings step B3), skid checks
        and skids after leaving included -- and the end-of-phase rolls when
        the round's movement ended with it: both units and the buildings
        afterwards, the unit's elevation, no die left."""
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
        # "several paths": the skid's path before the failed check is open in
        # Java's records, and more than one candidate replays Java's state
        assert dict(n) == {
            "stay": 298, "jump out": 4, "walk / run out": 9,
            "walk / run out, skid (several paths)": 1,
            "skipped: a failed get-up with no get-up listed": 1,
            "skipped: continued turn after a failed get-up": 8,
            "skipped: weapon fire in the same log": 36,
        }, dict(n)


# ---------------------------------------------------------------------------
# Inside probes (buildings step B3): every Downtown building hex, five ways
# ---------------------------------------------------------------------------

_PROBE_UNITS = {"Jenner": "Jenner JR7-D", "Locust": "Locust LCT-1V",
                "Trebuchet": "Trebuchet TBT-5S", "UrbanMech": "UrbanMech UM-R60"}


@pytest.fixture(scope="module")
def probes(request):
    from tools.validation.building_states import PROBES, load_probes
    try:
        megamek_dir = megamek_dir_for(request.config)
    except ValueError:
        megamek_dir = None
    if not megamek_dir or not PROBES.exists():
        pytest.skip("needs the megamek tree (board files) and the inside-probe fixture")
    return megamek_dir, load_probes()


def probe_lists(megamek_dir, data, only=None):
    """Per probe (unit, row index): the sim's list as the fixture stores
    Java's (variants with the success probability to 6 places; the ground
    paths' digest)."""
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
    from tools.validation.building_states import path_digest
    base = _file_board(megamek_dir)
    ex, ey = data["enemy"]
    for u, rows in data["probes"].items():
        if only and u not in only:
            continue
        for i, (x, y, f, elev, prone, basement, collapsed, _v, _p) in enumerate(rows):
            b = base.snapshot()
            b._bldg_basement[x][y] = BASEMENT_NAMES.index(basement)
            b._bldg_basement_collapsed[x][y] = bool(collapsed)
            me = Unit(template=UNIT_TEMPLATES[_PROBE_UNITS[u]], entity_id=1, owner=0)
            you = Unit(template=UNIT_TEMPLATES[_PROBE_UNITS[u]], entity_id=2, owner=1)
            me.place(x, y, elev)
            me.facing, me.prone = f, bool(prone)
            you.place(ex, ey, 0)
            moves = enumerate_moves(me, b, [you])
            v = sorted({(m["dest_x"], m["dest_y"], m["facing"], int(bool(m.get("is_jump"))),
                         m["mp_used"], m["hexes_moved"], round(m["success_probability"], 6))
                        for m in moves})
            paths = path_digest(
                (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
                 tuple(c for h in m.get("path", ()) for c in h), m.get("backward_mask", 0))
                for m in moves if not m.get("is_jump"))
            yield u, i, v, paths


def probe_failures(megamek_dir, data, only=None) -> list:
    bad = []
    for u, i, v, paths in probe_lists(megamek_dir, data, only):
        row = data["probes"][u][i]
        java = [tuple(t) for t in row[7]]
        if v != java or paths != row[8]:
            bad.append((u, tuple(row[:7]), sorted(set(v) - set(java))[:3],
                        sorted(set(java) - set(v))[:3], paths == row[8]))
    return bad


class TestInsideProbes:
    """Java's RL list of a pristine unit inside every Downtown building hex
    (tests/data/building_probe_states.json.gz: 2,660 probes, a Jenner, a
    Locust, a Trebuchet and a UrbanMech standing and prone on the ground floor
    without a basement and above a one-deep one, prone in a collapsed one) --
    the sim's list is Java's in every probe: each (end hex, facing, jump, MP,
    hexes moved) both ways, its success probability (building rolls by type
    and distance, the backward elevation-change roll, skid checks) and the
    path every ground move carries (``inside.search``, ``inside.jump_search``)."""

    def test_fixture(self, probes):
        _, data = probes
        assert {u: len(r) for u, r in data["probes"].items()} == {
            "Jenner": 665, "Locust": 665, "Trebuchet": 665, "UrbanMech": 665}

    def test_every_probe_exact(self, probes):
        bad = probe_failures(*probes)
        assert not bad, (len(bad), bad[:5])


class TestInsideSeededErrors:
    """The inside comparisons notice a rule of buildings step B3 changed by
    one step (each control fails on at least one probe or decision)."""

    def _fails(self, probes, units=("Locust", "Jenner")):
        return len(probe_failures(*probes, only=units))

    def test_branch_c_off(self, probes, monkeypatch):
        """``calcElevation`` branch C (the entity at the bottom of its hex
        rises onto the next roof) never firing."""
        from megamek_gym.sim import inside
        orig = inside.calc_elevation
        monkeypatch.setattr(inside, "calc_elevation",
                            lambda b, c, n, a, cl, own: orig(b, c, n, a, cl, own + 99))
        assert self._fails(probes) > 0

    def test_destination_floor_off(self, probes, monkeypatch):
        """The destination altitude of a building hex read from the step's
        elevation instead of the hex's floor (MoveStep.java:3170-3179)."""
        from megamek_gym.sim import inside
        monkeypatch.setattr(inside, "_floor_rule", False)
        assert self._fails(probes) > 0

    def test_no_building_surcharge(self, probes, monkeypatch):
        from megamek_gym.sim import inside
        orig = inside.step

        def step(*a):
            s = orig(*a)
            if s is not None and s[4]:
                board, nx, ny = a[0], a[4], a[5]
                s = (s[0], s[1] - board._bldg_type[nx][ny]) + s[2:]
            return s
        monkeypatch.setattr(inside, "step", step)
        assert self._fails(probes) > 0

    def test_building_roll_distance_modifier(self, monkeypatch):
        """Rule test (no probe reaches it: around a probed hex the basements
        are unrolled, so the second step inside rises onto a roof, calcElevation
        branch C): a Locust walking three hexes through the ground floor of a
        medium building whose basements are known rolls at base + 1 (medium)
        for each, + 1 for the third (3-4 hexes moved, Entity.java:8844-8856).
        Control: without the distance modifier the number changes."""
        from megamek_gym.sim import inside
        from megamek_gym.sim.board import BASEMENT_ONE_DEEP_NORMAL
        from megamek_gym.sim.movement import _PSR_PROBS
        row = {(3, y): (120, 8, 2) for y in range(0, 8)}
        b = _town(bldg=row)
        g, me, you = _two(b, (6, 6), (0, 0))
        for y in range(8):
            b._bldg_basement[3][y] = BASEMENT_ONE_DEEP_NORMAL
        me.place(3, 6, 0)
        me.facing = 0
        base = me.base_piloting_target()
        want = _PSR_PROBS[base + 1] ** 2 * _PSR_PROBS[base + 2]

        def prob():
            ms = [m for m in enumerate_moves(me, b, [you])
                  if (m["dest_x"], m["dest_y"], m["facing"]) == (3, 3, 0)]
            assert len(ms) == 1 and ms[0]["end_elevation"] == 0
            assert tuple(map(tuple, ms[0]["path"])) == ((3, 5), (3, 4), (3, 3))
            return ms[0]["success_probability"]
        assert prob() == pytest.approx(want)
        monkeypatch.setattr(inside, "distance_roll_mod", lambda d: 0)
        assert prob() == pytest.approx(_PSR_PROBS[base + 1] ** 3)

    def test_backward_elevation_roll_off(self, probes, monkeypatch):
        from megamek_gym.sim import inside
        orig = inside.step

        def step(*a):
            s = orig(*a)
            return s if s is None else s[:5] + (False,)
        monkeypatch.setattr(inside, "step", step)
        assert self._fails(probes) > 0

    def test_backward_pass_capped_at_walk(self, probes, monkeypatch):
        """The RL list's backward pass searched to walk MP only (Java: to run
        MP, the run-prohibited paths competing, RLBotClient.java:1677)."""
        from megamek_gym.sim import inside
        orig = inside.search

        def search(board, sx, sy, sf, own, walk, run, *a, backward=False, **kw):
            return orig(board, sx, sy, sf, own, walk, walk if backward else run, *a,
                        backward=backward, **kw)
        monkeypatch.setattr(inside, "search", search)
        assert self._fails(probes) > 0

    def test_prone_search_from_the_prone_start(self, probes, monkeypatch):
        """The RL list's prone search started from the empty prone path
        (Princess's) instead of GET_UP (RLBotClient.java:1811-1821)."""
        from megamek_gym.sim import inside
        orig = inside.search
        monkeypatch.setattr(inside, "search",
                            lambda *a, **kw: orig(*a, **dict(kw, from_get_up=False)))
        assert self._fails(probes) > 0

    def test_jump_start_turns_always_legal(self, probes, monkeypatch):
        """``performIllegalCheck``'s building test off for the start hex: a
        turn there legal whatever the building's height."""
        from megamek_gym.sim import inside
        monkeypatch.setattr(inside, "_jump_start_turn_check", False)
        assert self._fails(probes, units=("Jenner", "UrbanMech")) > 0

    def test_jump_same_building_allowed(self, probes, monkeypatch):
        from megamek_gym.sim import inside
        monkeypatch.setattr(inside, "_jump_same_building_check", False)
        assert self._fails(probes, units=("Jenner", "UrbanMech")) > 0

    def test_illegal_jump_steps_not_filtered(self, probes, monkeypatch):
        """An illegal jump step kept in the search without the ground steps'
        up / down limit (the filter reads the finished step, MOVE_ILLEGAL)."""
        from megamek_gym.sim import inside
        monkeypatch.setattr(inside, "_illegal_jump_ground_limit", False)
        assert self._fails(probes, units=("Jenner", "UrbanMech")) > 0

    def test_turn_on_a_high_roof(self, probes, monkeypatch):
        """A turn allowed on a roof more than 2 levels up (the floor rule for
        turns, MoveStep.java:3170-3179, 3333-3346)."""
        from megamek_gym.sim import inside
        monkeypatch.setattr(inside, "_turn_floor_check", False)
        assert self._fails(probes) > 0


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

    def test_in_place_fall_from_the_basement_roll_of_9(self):
        """A basement roll of 9 (Building.java:357, merged Java: one deep,
        infantry only, depth 1, BasementType.java:48) counts in ``Hex.depth(true)``
        (Hex.java:413-429): a mek on the ground floor falls in place from
        height 1, in the move (doEntityFallsInto, TWGameManager.java:9680-9683)
        and at the end of the phase (doEntityFall(entity, roll),
        :25381-25404), and does not go down into it (doEntityFall skips an
        infantry-only basement, :24955-24958). Not pinned live: no stored or
        live fixture falls on the rolled hex (T-211)."""
        from megamek_gym.sim.game_movement import MovementPhaseMixin
        from megamek_gym.sim.replay_rng import ReplayRng
        b = _town(bldg={(3, 3): (90, 3, 4)})
        g, me, you = _two(b, (6, 6), (0, 0))
        me.place(3, 3, 0)
        rec = MovementPhaseMixin._roll_basement(SimpleNamespace(board=g.board, rng=ReplayRng([4, 5])), 3, 3)
        assert rec == {"roll": 9, "basement": "ONE_DEEP_NORMAL_INFANTRY_ONLY"}
        assert g.in_place_fall_height(me, moving=True) == 1
        assert g.in_place_fall_height(me, moving=False) == 1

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
        here = [m for m in moves if (m["dest_x"], m["dest_y"]) == (3, 3) and not m.get("path")]
        # (each pass lists the get-ups, as Java's two searches from GET_UP do)
        assert {(m["facing"], m["mp_used"]) for m in here} == {(me.facing, 0)} | {
            (f, 2) for f in range(6)}
        # (2 x 20 + 10 <= 90: the Locust is not locked in, B3: it can walk out)
        assert any((m["dest_x"], m["dest_y"]) != (3, 3) for m in moves)
        up = next(m for m in here if m["mp_used"] == 2 and m["facing"] == 4)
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
        # her prone paths (stay, turns lying down) and the get-up paths out
        # (B3), which the collapse rule drops (every one starts with GET_UP)
        assert {m["mp_used"] for m in paths if m.get("prone")} == {0, 1, 2, 3}
        assert any(m.get("path") for m in paths)
        valid = validate_paths(paths, you, g.board, (me.x, me.y), others={})
        assert [(m["mp_used"], bool(m.get("prone"))) for m in valid] == [(0, True)]
        you.place(4, 4, 0)
        moves = enumerate_moves(you, g.board, [me])
        assert {(m["facing"], m["mp_used"]) for m in moves if not m.get("path")} == {
            (you.facing, 0)} | {(f, 2) for f in range(6)}
        assert any(m.get("path") for m in moves)        # and out of the building (B3)

    def test_basement_unit_crushed_by_a_collapse(self):
        """A unit in a basement is destroyed when the building collapses: at
        CF 0 at the end of the movement phase (``_apply_building_damage``,
        collapse damage from the phase CF), and when absorbed fire brings the
        hex down."""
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
        # (the firing phase's building damage still collapses a hex at CF 0
        # at once: scope step B5)
        from megamek_gym.sim.firing import damage_building_at
        damage_building_at(g2.board, 3, 3, 5, [me2])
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
        # Princess attacks the building instead (B4, PhysicalCalculator.java:418-424)
        assert melee.select_best_physical(you, me, board=b)["building"]

    def test_seeded_control_without_the_rule(self, monkeypatch):
        """The same attack with the building rule switched off is possible,
        and so is the same geometry with the target outside the building
        (its hex without a building): the rule is what refuses it."""
        from megamek_gym.sim import melee
        g, b, me, you = self._setup()
        monkeypatch.setattr(melee, "building_allows_physical", lambda a, t, bd: True)
        assert melee.can_kick(you, me, b)
        # Princess's own swap to the building of a target inside
        # (PhysicalCalculator.java:418-424) still holds; with it off as well
        # she attacks the unit
        assert melee.select_best_physical(you, me, board=b)["building"]
        monkeypatch.setattr(melee, "in_building", lambda u, bd: False)
        best = melee.select_best_physical(you, me, board=b)
        assert best is not None and not best.get("building")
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
        assert melee.select_best_physical(you, me, board=b)["building"]

    def test_princess_in_the_same_building_targets_the_building(self):
        """Inside the same building the kick is possible by the attack's own
        rule, but Java's Princess scores her attacks against a
        ``BuildingTarget`` whenever the target is inside a building, wherever
        she stands (PhysicalCalculator.java:418-424): her choice is no attack
        on the unit: she attacks the building (B4). Control: the same two
        hexes as one building with the target on the roof (not inside) -- she
        attacks the unit."""
        from megamek_gym.sim import melee
        same = {(3, 3): (90, 2, 4, 63), (3, 2): (90, 2, 4, 63)}
        g, b, me, you = self._setup(bldg=same)
        assert in_building(you, b) and in_building(me, b)
        assert melee.can_kick(you, me, b)
        assert melee.select_best_physical(you, me, board=b)["building"]
        res = g._resolve_physical([{}])
        assert len(res) == 1 and res[0]["building"] == (3, 3)
        assert not getattr(g, "physical_unported", None)
        g, b, me, you = self._setup(bldg={(3, 3): (90, 1, 4, 63), (3, 2): (90, 1, 4, 63)},
                                    target_elev=1)
        you.place(3, 2, 1)
        assert not in_building(me, b)
        best = melee.select_best_physical(you, me, board=b)
        assert best is not None and not best.get("building")
        res = g._resolve_physical([{}])
        assert len(res) == 1 and "building" not in res[0]

    def test_physical_phase_attacks_the_building(self):
        """The game's physical phase: Princess next to the RL unit inside the
        building attacks the building (a BuildingTarget, PhysicalCalculator.
        java:420-424; B4): an automatic hit, the kick's damage off the hex's
        CF, nothing on the unit. Control: the RL unit on the street, attacked
        as usual."""
        from megamek_gym.sim import melee
        g, b, me, you = self._setup()
        armor = [list(a) for a in me.armor]
        res = g._resolve_physical([{}])
        assert len(res) == 1 and res[0]["building"] == (3, 3) and res[0]["attack_type"] == "kick"
        assert g.board._bldg_cf[3][3] == 90 - melee.kick_damage(you, res[0]["leg_idx"], g.board)
        assert [list(a) for a in me.armor] == armor and not me.pending_psrs
        assert not getattr(g, "physical_unported", None)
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
    """Princess's move from inside a building is executed with Java's exit
    rules (``_inside_move_steps``, buildings step B3): nothing is flagged
    ``unported`` any more, and a move that leaves the hex ends on the street
    at its level (its last step's elevation)."""

    @pytest.mark.parametrize("prone", [True, False])
    @pytest.mark.parametrize("rl_xy", [(0, 0), (8, 14)])
    def test_executed_unflagged(self, prone, rl_xy):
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
        assert "unported" not in info, info
        if (you.x, you.y) != (8, 8) and not you.prone:
            assert unit_elevation(you, g.board) == 0

    def test_outcome_parity_counts_it(self, monkeypatch):
        """``outcome_parity``'s sim record still counts a flagged move
        (``exit_<side>_unported``; the gate's ``exits``,
        tests/test_parity_gate.py) -- the counter stays for a later step that
        leaves a case unported; B3 flags none."""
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


class _Dice(random.Random):
    """A stand-in rng: ``randint`` returns the next value of *seq* (a 2d6
    roll is two values), then *rest*."""

    def __new__(cls, *_a, **_k):
        return super().__new__(cls, 0)

    def __init__(self, seq, rest=4):
        super().__init__(0)
        self.seq, self.rest, self.used = list(seq), rest, 0

    def randint(self, a, b):
        self.used += 1
        v = self.seq.pop(0) if self.seq else self.rest
        return min(b, max(a, v))


class TestMovesThroughBuildings:
    """Executing a move from inside a building (``_inside_move_steps``,
    buildings step B3): rule tests for what Java's records of the inside
    decisions (all of whose moves went straight out to the street) do not
    reach, each with a control that the rule changes the result."""

    def _row(self, height=8, btype=2, cf=120, basement=True):
        from megamek_gym.sim.board import BASEMENT_ONE_DEEP_NORMAL
        b = _town(bldg={(3, y): (cf, height, btype) for y in range(8)})
        g, me, you = _two(b, (6, 6), (0, 0))
        b = g.board
        if basement:
            for y in range(8):
                b._bldg_basement[3][y] = BASEMENT_ONE_DEEP_NORMAL
        me.place(3, 6, 0)
        me.facing = 0
        me.prone = False
        # back on its start hex: reset() may have moved it first (Princess's
        # choice on this board is no rule of the tests below)
        you.place(0, 0, 0)
        return g, b, me, you

    def _move(self, me, b, you, dest, path):
        ms = [m for m in enumerate_moves(me, b, [you])
              if (m["dest_x"], m["dest_y"]) == dest and tuple(map(tuple, m.get("path", ()))) == path]
        assert ms, (dest, path)
        return min(ms, key=lambda m: m["mp_used"])

    def test_wall_rolls_with_the_distance(self):
        """Two steps through the ground floor of a medium building: a roll at
        each wall (passBuildingWall, TWGameManager.java:27565-27647; base + 1
        medium + the distance modifier, none at 1 and 2 hexes): the first
        passed, the second failed -- ceil(CF / 10) to the unit (front table) --,
        and each hex loses ceil(20 / 10) = 2 CF whatever the roll. The unit
        ends inside (elevation 0)."""
        g, b, me, you = self._row()
        m = self._move(me, b, you, (3, 4), ((3, 5), (3, 4)))
        armor = sum(sum(a) for a in me.armor)
        g.rng = _Dice([6, 6, 1, 1, 3, 4])       # pass, fail, hit location 7 (CT)
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        walls = info["building_steps"]["walls"]
        base = me.base_piloting_target()
        assert [(w["hex"], w["target"], w["passed"]) for w in walls] == [
            ((3, 5), base + 1, True), ((3, 4), base + 1, False)]
        assert walls[1]["damage"] == 12                          # ceil(120 / 10)
        assert armor - sum(sum(a) for a in me.armor) == 12
        assert b._bldg_cf[3][5] == 118 and b._bldg_cf[3][4] == 118
        assert (me.x, me.y) == (3, 4) and unit_elevation(me, b) == 0 and in_building(me, b)

    def test_no_wall_roll_leaving_or_on_a_roof(self):
        """Leaving a building for the street and stepping onto a roof roll
        nothing (checkMovementInBuilding bit 2 only for a step below the hex's
        BLDG_ELEV, Entity.java:8720-8728): no dice drawn, no CF lost. Control:
        the step into the ground floor of the next hex does roll."""
        g, b, me, you = self._row(basement=False)
        m = next(m for m in enumerate_moves(me, b, [you])
                 if m.get("path") and m["mp_used"] <= me.walk_mp
                 and all(b._bldg_cf[x][y] <= 0 for x, y in m["path"]))
        g.rng = _Dice([])
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        assert g.rng.used == 0 and "building_steps" not in info
        assert unit_elevation(me, b) == 0 and not in_building(me, b)
        g, b, me, you = self._row()
        m = self._move(me, b, you, (3, 5), ((3, 5),))
        g.rng = _Dice([6, 6])
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        assert g.rng.used == 2 and info["building_steps"]["walls"]

    def test_a_backward_step_onto_a_roof_rolls_and_falls_in_the_hex_left(self):
        """From inside a hex without a basement a backward step into the next
        hex of the same height rises onto its roof (calcElevation branch C) --
        legal, the destination altitude is the floor (MoveStep.java:3170-3179)
        -- and rolls "moving backwards over an elevation change"
        (MovePathHandler.java:3460-3492). Failed, the unit falls in the hex it
        left, from its elevation there (lastElevation); ``doEntityFall`` seats
        it at the step's elevation, the roof at most (TWGameManager.java:
        24513-24531): on the start hex's roof. Control: passed, it stands on
        the next roof."""
        from megamek_gym.sim.board import BASEMENT_NONE
        g, b, me, you = self._row(height=2, basement=False)
        b._bldg_basement[3][6] = BASEMENT_NONE
        me.facing = 3                           # the rear is (3, 5)
        m = self._move(me, b, you, (3, 5), ((3, 5),))
        assert m["backward_mask"] == 1 and m["end_elevation"] == 2
        g.rng = _Dice([1, 1])                   # the roll failed; then 4s
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        assert info["psr_reason"] == "backwards_elevation_change" and info["fell"]
        assert (me.x, me.y) == (3, 6) and me.prone and unit_elevation(me, b) == 2
        g, b, me, you = self._row(height=2, basement=False)
        b._bldg_basement[3][6] = BASEMENT_NONE
        me.facing = 3
        m = self._move(me, b, you, (3, 5), ((3, 5),))
        g.rng = _Dice([6, 6])
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        assert not info["fell"] and (me.x, me.y) == (3, 5) and unit_elevation(me, b) == 2

    def test_a_roof_step_checks_the_collapse(self):
        """A step onto a roof (clearance 0) checks the building under the
        unit (checkBuildingCollapseWhileMoving, MovePathHandler.java:3555-3566):
        a roof that carries less than the unit collapses. The RL list never
        offers such a step (its collapse filter has a 10-ton margin); a move
        built by hand reaches it. Control: with the check off the roof holds."""
        from megamek_gym.sim.board import BASEMENT_NONE

        def play(check=True, monkeypatch=None):
            g, b, me, you = self._row(height=2, basement=False)
            b._bldg_basement[3][6] = BASEMENT_NONE
            b._bldg_cf[3][5] = 15                       # less than the Locust's 20 tons
            m = {"dest_x": 3, "dest_y": 5, "facing": 0, "mp_used": 3, "hexes_moved": 1,
                 "success_probability": 1.0, "path": ((3, 5),), "backward_mask": 0,
                 "elevations": (2,), "end_elevation": 2}
            if not check:
                g._check_for_collapse = lambda x, y, d: {"hex": (x, y)}
            g.rng = _Dice([])
            g._execute_move(me, [m], 0, (you.x, you.y))
            return b
        assert play()._bldg_group[3][5] < 0             # rubble
        assert play(check=False)._bldg_group[3][5] >= 0

    def test_a_step_inside_rolls_an_unknown_basement(self):
        """A step that ends below a roof in a hex whose basement is unknown
        rolls it (MovePathHandler.java:2464-2474: ``isOnGround``, elevation
        below 1): into a building taller than 2 from inside a lower one the
        step stays on the ground floor (calcElevation branch B)."""
        from megamek_gym.sim.board import BASEMENT_NONE, BASEMENT_UNKNOWN
        g, me, you = _two(_town(bldg={(3, 6): (120, 2, 2), (3, 5): (120, 6, 2)}), (6, 6), (0, 0))
        b = g.board
        b._bldg_basement[3][6] = BASEMENT_NONE
        me.place(3, 6, 0)
        me.facing = 0
        m = self._move(me, b, you, (3, 5), ((3, 5),))
        assert m["end_elevation"] == 0
        g.rng = _Dice([1, 1, 6, 6])             # basement 2 (two deep, feet), the wall passed
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        assert info["building_steps"]["basements"][0]["roll"] == 2
        assert b._bldg_basement[3][5] != BASEMENT_UNKNOWN

    def test_path_elevations_are_the_searches(self, probes):
        """``inside.path_elevations`` (a path's step elevations worked out
        from the path alone: Princess's long-range moves from inside) gives
        the elevations the searches carry, on every move of a sample of the
        inside probes."""
        from megamek_gym.sim import inside
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        megamek_dir, data = probes
        base = _file_board(megamek_dir)
        n = 0
        for u in ("Locust", "Trebuchet"):
            for x, y, f, elev, prone, basement, collapsed, _v, _p in data["probes"][u][::7]:
                b = base.snapshot()
                b._bldg_basement[x][y] = BASEMENT_NAMES.index(basement)
                b._bldg_basement_collapsed[x][y] = bool(collapsed)
                me = Unit(template=UNIT_TEMPLATES[_PROBE_UNITS[u]], entity_id=1, owner=0)
                me.place(x, y, elev)
                me.facing, me.prone = f, bool(prone)
                for m in inside.rl_moves(me, b, []):
                    if m.get("path"):
                        assert inside.path_elevations(b, x, y, elev, m["path"]) == m["elevations"]
                        n += 1
        assert n > 1000

    def _refusing_long_path(self, g, b, me):
        """Princess's long-range path from inside of the gate's two crashed
        Princess Locust games, on the row: from the ground floor of a 3-high
        hex without a basement the first step rises onto the next hex's roof
        (branch C), and the second, to the next hex of the same height, is
        refused -- the floor rule puts its destination 3 levels down
        (MoveStep.java:3170-3179, 3333-3346). The long-range search plans
        without the steps' elevations and finds it legal."""
        from megamek_gym.sim import princess_longrange as lr
        from megamek_gym.sim.board import BASEMENT_NONE
        b._bldg_basement[3][6] = BASEMENT_NONE
        path = ((3, 5), (3, 4))
        return lr.LongPath("FF", path, 3, 4, 0, 6, 2, (3, 6), (True, True), (), (), (),
                           (3, 4), False, 3)

    def test_a_long_range_path_is_clipped_before_a_refused_step(self):
        """Java compiles a step ``isMovementPossible`` refuses to MOVE_ILLEGAL
        (MoveStep.java:2640-2645) and Princess clips her long-range path at
        the first illegal step (``prunedPath.clipToPossible()``,
        Princess.java:2992; MovePath.java:1130-1149): the path she ranks and
        moves ends on the first roof, and the refused step is never executed.
        Control: the path as the search found it holds the refused step, and
        the execution stops before it (Java's server, MovePathHandler.java:
        1512-1514; ``refused_step`` recorded: the guard)."""
        from megamek_gym.sim import inside, princess_longrange as lr
        g, b, me, you = self._row(height=3, basement=False)
        lp = self._refusing_long_path(g, b, me)
        assert inside.path_elevations(b, 3, 6, 0, lp.path) == (3, 3)
        assert inside.step(b, 3, 5, 3, 3, 4, 0, False, 1, ()) is None
        assert inside.possible_steps(b, 3, 6, 0, 0, "FF") == 1
        judged = lr.judged_from_inside(me, b, lp)
        assert judged.step_legal == (True, False)
        n = lr.clip_to_possible(judged, me, (you.x, you.y))
        assert n == 1
        m = lr.path_move(me, b, judged, n)
        assert (m["dest_x"], m["dest_y"]) == (3, 5) and m["path"] == ((3, 5),)
        assert not m.get("illegal")
        g.rng = _Dice([])
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        assert not info["fell"] and (me.x, me.y) == (3, 5) and unit_elevation(me, b) == 3
        assert "refused_step" not in info
        # control: unjudged, the clip keeps both steps and the execution stops
        # before the second, where the judged path ends
        g2, b2, me2, you2 = self._row(height=3, basement=False)
        lp2 = self._refusing_long_path(g2, b2, me2)
        assert lr.clip_to_possible(lp2, me2, (you2.x, you2.y)) == 2
        g2.rng = _Dice([])
        info2 = g2._execute_move(me2, [lr.path_move(me2, b2, lp2, 2)], 0, (you2.x, you2.y))
        assert info2["refused_step"]["index"] == 1 and not info2["fell"]
        assert (me2.x, me2.y, me2.facing) == (3, 5, 0) and unit_elevation(me2, b2) == 3
        assert me2.mp_used == m["mp_used"] == 3 and me2.moved_hexes == 1

    def test_the_clip_is_the_floor_rule(self, monkeypatch):
        """Seeded error: the clip follows ``inside.step``'s rules, it is not a
        blanket cut of a path from inside -- with the floor rule off the
        destination altitudes are the roofs, the first step climbs 3 and is
        refused itself. A unit on a roof (not inside): the path as found."""
        from megamek_gym.sim import inside, princess_longrange as lr
        g, b, me, you = self._row(height=3, basement=False)
        lp = self._refusing_long_path(g, b, me)
        monkeypatch.setattr(inside, "_floor_rule", False)
        assert lr.judged_from_inside(me, b, lp).step_legal == (False, False)
        monkeypatch.setattr(inside, "_floor_rule", True)
        assert lr.judged_from_inside(me, b, lp).step_legal == (True, False)
        me.place(3, 7, 3)                                 # on a roof: not inside
        assert lr.judged_from_inside(me, b, lp) is lp

    def test_decorations_through_a_refused_step_are_left_out(self, monkeypatch):
        """Java's decoration search (``LongestPathFinder``,
        PathDecorator.java:171-178) never expands a step ``isMovementPossible``
        refuses (``MovePathLegalityFilter``, MovePathLegalityFilter.java:
        55-95); the sim's, planned without the steps' elevations (B7), finds
        such paths from the roof the clipped path ends on. None of them is in
        the decorations. Control: without the judgment some are."""
        from megamek_gym.sim import inside, princess_longrange as lr
        g, b, me, you = self._row(height=3, basement=False)
        lp = lr.judged_from_inside(me, b, self._refusing_long_path(g, b, me))
        n = lr.clip_to_possible(lp, me, (you.x, you.y))

        def refused(deco):
            return [d for d in deco if d.get("steps") is not None
                    and inside.possible_steps(b, 3, 6, 0, 0, d["steps"]) < len(d["steps"])]

        deco = lr.decorate(me, b, lp, n, (you.x, you.y))
        assert deco and not refused(deco)
        real = inside.judge_steps
        calls = []

        def everything(*a):
            calls.append(a)
            return len(a[5]), len(a[5])
        monkeypatch.setattr(inside, "judge_steps", everything)
        unjudged = lr.decorate(me, b, lp, n, (you.x, you.y))
        monkeypatch.setattr(inside, "judge_steps", real)
        assert calls and refused(unjudged)

    def test_find_path_from_inside_is_judged(self, monkeypatch):
        """``find_path`` -- what ``RoundPaths.long_paths`` hands Princess --
        returns her ground long-range path from inside judged step by step
        (``judged_from_inside``): on the row (3-high, no basement under her),
        enemy north, the search's path up the row is legal throughout as
        found, and only its first step is legal as Java compiles it (the floor
        rule refuses the second, every later step cascades). The same through
        ``RoundPaths.long_paths``. Control (the mutation the review named):
        without the judgment ``find_path`` returns every step legal."""
        from megamek_gym.sim import princess_longrange as lr
        g, b, me, you = self._row(height=3, basement=False)
        b._bldg_basement[3][6] = BASEMENT_NONE
        at = (3, 2)
        dests = lr.destinations([at])
        lp = lr.find_path(me, b, dests, at, 5.0)
        assert lp.path == ((3, 5), (3, 4), (3, 3)) and lp.steps == "FFF"
        assert lp.step_legal == (True, False, False)
        assert lr.clip_to_possible(lp, me, at) == 1
        rp = RoundPaths(me, b, at)
        ground = [p for p in rp.long_paths(at, 5.0, False) if not p.jumping]
        assert ground and ground[0].step_legal == (True, False, False)
        monkeypatch.setattr(lr, "judged_from_inside", lambda unit, board, p, occ=None: p)
        assert lr.find_path(me, b, dests, at, 5.0).step_legal == (True, True, True)

    def test_long_paths_judged_with_the_enemy_where_they_were_found(self, monkeypatch):
        """``RoundPaths.long_paths`` compiles her long-range paths with the
        enemy where they were found (``Compute.isEnemyIn`` at the steps'
        elevations, MoveStep.java:3478-3485): the occupant of the phase's
        enemy hex given to ``RoundPaths``, else the one ``long_paths`` is
        given for a hex they were found again around."""
        from megamek_gym.sim import princess_longrange as lr
        g, b, me, you = self._row(height=3, basement=False)
        seen = []
        real = lr.find_path

        def spy(*a, **k):
            seen.append((a[3], k.get("enemy_occupant")))
            return real(*a, **k)
        monkeypatch.setattr(lr, "find_path", spy)
        rp = RoundPaths(me, b, (3, 2), (0, False))
        rp.long_paths((3, 2), 5.0, False, occupant=(2, True))
        assert seen and all(s == ((3, 2), (0, False)) for s in seen)
        seen.clear()
        rp.ends.add((4, 2))
        rp.base = rp.base or [{}]
        rp.long_paths((4, 2), 5.0, False, occupant=(1, True))
        assert seen and all(s == ((4, 2), (1, True)) for s in seen)

    def test_possible_steps_cuts_on_compile_illegal(self):
        """``compileIllegal``'s climb check (MoveStep.java:2543-2565) makes a
        step MOVE_ILLEGAL that ``isMovementPossible`` lets through, and
        ``clipToPossible`` cuts there too (MovePath.java:1130-1149): from the
        ground floor of a hex without a basement out to the street and on
        into a 3-high building -- the floor rule (own elevation 0) puts the
        destination altitude at its floor, so the step is possible, but it
        compiles onto the roof, a climb of 3 from the street. Control: a
        2-high building, a climb of 2, keeps both steps; and
        ``isMovementPossible`` alone (``judge_steps``' first value) refuses
        neither."""
        from megamek_gym.sim import inside
        for h, kept in ((3, 1), (2, 2)):
            b = _town(bldg={(3, 6): (120, 3, 2), (3, 4): (120, h, 2)})
            b._bldg_basement[3][6] = BASEMENT_NONE
            assert inside.path_elevations(b, 3, 6, 0, ((3, 5), (3, 4))) == (0, h)
            assert inside.judge_steps(b, 3, 6, 0, 0, "FF") == (2, kept)
            assert inside.possible_steps(b, 3, 6, 0, 0, "FF") == kept

    def test_possible_steps_applies_is_enemy_in(self):
        """``isMovementPossible`` refuses a step into a hex with an enemy mek
        whose levels overlap the step's (``Compute.isEnemyIn``, MoveStep.java:
        3478-3485, Compute.java:723-745) at the elevation Java compiles the
        step to: through the ground floor of the row an enemy inside the next
        hex (elevation 0) cuts the path there, one on its roof (8) does not.
        Control: without occupants both steps are possible."""
        from megamek_gym.sim import inside
        g, b, me, you = self._row()
        assert inside.path_elevations(b, 3, 6, 0, ((3, 5), (3, 4))) == (0, 0)
        assert inside.possible_steps(b, 3, 6, 0, 0, "FF") == 2
        assert inside.possible_steps(b, 3, 6, 0, 0, "FF", {(3, 4): [(0, 1)]}) == 1
        assert inside.possible_steps(b, 3, 6, 0, 0, "FF", {(3, 4): [(8, 1)]}) == 2
        assert inside.possible_steps(b, 3, 6, 0, 0, "FF", {(3, 5): [(0, 0)]}) == 0
        # judged_from_inside passes them on
        from megamek_gym.sim import princess_longrange as lr
        lp = lr.LongPath("FF", ((3, 5), (3, 4)), 3, 4, 0, 6, 2, (3, 6), (True, True), (), (),
                         (), (3, 4), False, 0)
        assert lr.judged_from_inside(me, b, lp).step_legal == (True, True)
        assert lr.judged_from_inside(me, b, lp, {(3, 4): [(0, 1)]}).step_legal == (True, False)

    def test_execution_stops_before_a_refused_step(self):
        """A move from inside whose step Java compiles to MOVE_ILLEGAL ends
        before it: the server compiles the path unclipped and
        ``processSteps`` breaks at the first such step (MovePathHandler.java:
        376-378, 1512-1514) before taking its position, facing, MP or
        elevation; the unit stays where the last legal step left it. Here a
        move without step records (as the RL list's), so the MP are the hex
        steps' and the facing the last hex step's; ``refused_step`` records
        it (the parity gate's REFUSED verdict: in play a guard). Both
        MOVE_ILLEGAL causes: the floor rule (``isMovementPossible``), and the
        climb check onto a 3-high building from the street
        (``compileIllegal``). Control: a 2-high building is entered."""
        for h, refused in ((3, True), (2, False)):
            b = _town(bldg={(3, 6): (120, 3, 2), (3, 4): (120, h, 2)})
            g, me, you = _two(b, (6, 6), (0, 0))
            b = g.board
            b._bldg_basement[3][6] = BASEMENT_NONE
            me.place(3, 6, 0)
            me.facing, me.prone = 0, False
            m = {"dest_x": 3, "dest_y": 4, "facing": 0, "mp_used": 4, "hexes_moved": 2,
                 "success_probability": 1.0, "path": ((3, 5), (3, 4)), "backward_mask": 0}
            g.rng = _Dice([], rest=6)
            info = g._execute_move(me, [m], 0, (you.x, you.y))
            if refused:
                assert info["refused_step"]["index"] == 1 and not info["fell"]
                assert (me.x, me.y, me.facing, unit_elevation(me, b)) == (3, 5, 0, 0)
                assert me.mp_used == 1 and me.moved_hexes == 1 and me.movement_type == "walk"
            else:
                assert "refused_step" not in info
                assert (me.x, me.y, unit_elevation(me, b)) == (3, 4, 2)
        # the floor rule: the row's second step, a move without step records
        g, b, me, you = self._row(height=3, basement=False)
        m = {"dest_x": 3, "dest_y": 4, "facing": 0, "mp_used": 6, "hexes_moved": 2,
             "success_probability": 1.0, "path": ((3, 5), (3, 4)), "backward_mask": 0}
        g.rng = _Dice([])
        info = g._execute_move(me, [m], 0, (you.x, you.y))
        assert info["refused_step"]["index"] == 1
        assert (me.x, me.y, unit_elevation(me, b)) == (3, 5, 3)

    def test_gate_seed_no_crash_regression(self, monkeypatch):
        """No-crash regression, not a test of the judgment: the parity gate's
        Princess Locust game on City (Downtown) that crashed on the unjudged
        long-range path (``princess__locust_v_locust__citydowntown``, start
        pair ``rl8-1_opp8-16``, seed 128) plays out with no move stopped
        before a refused step, and ``judged_from_inside`` is called in it (a
        spy, not a control).

        It does not prove the mutation (``judged_from_inside`` removed): the
        whole-game control of buildings-b4 (without the judgment the game
        reaches the step from (13, 10) at elevation 12 into (12, 10) and stops
        a move there; the B3 entry's ``test_gate_seed_that_crashed_plays_out``)
        does not carry over to buildings-on-batch: batch-1201's Princess fixes
        change her moves, and in no game of the 14 Princess City (Downtown)
        gate cells x seeds 0-119 (seeds 0-299 for the refused step) does the
        judgment change one of her paths, nor does its removal make a move
        stop (scan 2026-12-01). The mutation is covered at the state level
        (``test_find_path_from_inside_is_judged``,
        ``test_a_long_range_path_is_clipped_before_a_refused_step``)."""
        import json
        import sys as _sys
        from megamek_gym.sim import princess_longrange as lr
        _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))
        import outcome_parity as op
        ref = json.loads((Path(__file__).resolve().parents[1] / "tools" / "validation"
                          / "parity_reference.json").read_text())
        cell = ref["cells"]["princess__locust_v_locust__citydowntown__rl8-1_opp8-16"]["cell"]
        real, calls = lr.judged_from_inside, []

        def spy(unit, board, p, occ=None):
            calls.append(p)
            return real(unit, board, p, occ)
        monkeypatch.setattr(lr, "judged_from_inside", spy)
        rec = op.play_sim_game(cell, 128)
        assert not any(k.startswith("refused_") for k in rec["rolls"])
        assert calls
