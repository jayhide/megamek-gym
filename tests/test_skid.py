"""The pavement skid rule: execution against Java's dice, and rule tests (no JVM).

``TestAgainstJava`` replays every move of the stored Java games in which Java
rolled "running & turning on pavement" (tests/data/skid_states.json.gz, built
by tools/validation/skid_states.py from dual-bot games on City (Downtown) and
BattleForce 2) through ``Game._execute_move`` on Java's dice, on Java's own
path, and compares the unit afterwards. The success-probability side is in
tests/test_val_skid.py (live JVM).
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.pytest_plugin import megamek_dir_for
from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.firing import compute_to_hit
from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import apply_heat
from megamek_gym.sim.movement import (
    enumerate_moves, skid_checks, skid_modifier, skid_probability,
)
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.reconstruct import (
    as_rl_list_move, java_armor as java_armor_of, reconstruct_unit,
)
from tools.validation.skid_states import FIXTURE, SKID_TRIGGER, fixture_megamek, load_fixture

LOCUST = "Locust LCT-1V"


def _split(total):
    a = min(6, total - 1)
    return [a, total - a]


class _JavaDice(ReplayRng):
    """Java's dice of one move in the roll log's order. A ``("fall", facing)``
    entry is the direction die of a fall, stored as the facing Java's unit had
    after it: the sim draws ``randint(0, 5)`` for the offset from the unit's
    facing at that moment."""

    def __init__(self, rolls, unit):
        super().__init__(rolls)
        self.unit = unit

    def randint(self, a, b):
        if self.index < len(self.rolls) and isinstance(self.rolls[self.index], tuple):
            _tag, facing = self.rolls[self.index]
            self.index += 1
            assert (a, b) == (0, 5), "a 2d6 die where Java rolled the fall direction"
            return (facing - self.unit.facing) % 6
        return super().randint(a, b)


def _dice(rec):
    events = [(p["seq"], "psr", p) for p in rec["psrs"]]
    events += [(h["seq"], "hit", h) for h in rec["hit_locations"]]
    events += [(c["seq"], "crew", c) for c in rec["crew_rolls"]]
    out = []
    for _seq, kind, e in sorted(events, key=lambda t: t[0]):
        if kind == "crew" and e["roll"] < 0:
            continue                    # an automatic roll: no dice
        out += _split(e["roll"])
        if kind == "psr" and not e["passed"]:
            out.append(("fall", e["fall_facing"]))
    return out


def _armor(java_unit):
    return {a["location"]: (a["armor"], a.get("rear_armor", 0), a["internal"])
            for a in java_unit["armor"]}


@lru_cache(maxsize=None)
def _board(megamek_dir, name):
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{name}.board")


def replay(rec, megamek_dir):
    """Play *rec*'s move in the sim on Java's dice. Returns (unit, move info,
    dice left, game)."""
    board = _board(megamek_dir, rec["board"])
    before, other = rec["before"], rec["other"]
    game = Game(rl_unit_name=rec["unit"], opponent_unit_names=rec["unit"], board=board,
                rl_start=(before["x"], before["y"]), opp_starts=(other["x"], other["y"]))
    game.reset(seed=0)
    me = reconstruct_unit(before, rec["unit"])
    game.rl_unit = me
    game.opp_units = [reconstruct_unit(other, rec["unit"])]
    # (a Downtown street / roof move with its step elevations, as the RL list
    # carries it since T-741)
    move = as_rl_list_move(rec["move"], me, board)
    game.rng = rng = _JavaDice(_dice(rec), me)
    info = game._execute_move(me, [move], 0, (other["x"], other["y"]))
    return me, info, rng.remaining, game


def _state_diffs(me, rec):
    after = rec["after"]
    diffs = []
    if (me.x, me.y) != (after["x"], after["y"]):
        diffs.append(f"hex sim {(me.x, me.y)} java {(after['x'], after['y'])}")
    if me.facing != after["facing"] or me.prone != after["prone"]:
        diffs.append(f"facing / prone sim {me.facing, me.prone} "
                     f"java {after['facing'], after['prone']}")
    java_armor = _armor(after)
    for loc in Location:
        # (a live location's overflowed armor in Java's form, -3)
        if java_armor_of(me, loc) != java_armor[LOC_NAMES[loc]]:
            diffs.append(f"{LOC_NAMES[loc]} sim {java_armor_of(me, loc)} "
                         f"java {java_armor[LOC_NAMES[loc]]}")
    if me.pilot_hits != after["crit_state"]["pilot_hits"]:
        diffs.append(f"pilot hits sim {me.pilot_hits} java {after['crit_state']['pilot_hits']}")
    if rec["same_round"]:       # the movement record is cleared at a new round
        if (me.mp_used, me.moved_hexes) != (after["mp_used"], after["delta_distance"]):
            diffs.append(f"MP used / delta_distance sim {me.mp_used, me.moved_hexes} "
                         f"java {after['mp_used'], after['delta_distance']}")
    return diffs


@pytest.fixture(scope="module")
def java_moves(request):
    try:
        megamek_dir = megamek_dir_for(request.config)
    except ValueError:
        megamek_dir = None
    if not megamek_dir or not FIXTURE.exists():
        pytest.skip("needs the megamek tree (board files) and the skid fixture")
    return megamek_dir, load_fixture()


class TestAgainstJava:
    """416 Java moves with a skid check (570 checks, 75 moves with a failed
    one), six units, both paved boards."""

    def test_fixture(self, java_moves):
        _, recs = java_moves
        checks = [p for r in recs for p in r["psrs"] if p["trigger"] == SKID_TRIGGER]
        assert len(recs) == 452 and len(checks) == 643
        assert fixture_megamek() == "6463b6e96d"
        assert sum(not p["passed"] for p in checks) == 69
        assert {r["unit"].split()[0] for r in recs} == {
            "Locust", "Jenner", "Trebuchet", "Preta", "Hunchback", "UrbanMech"}

    def test_checks_and_targets_are_javas(self, java_moves):
        """On Java's path the sim finds Java's skid checks, in order, with
        Java's target numbers (the checks after a failed one are never made),
        and the path's success probability is Java's."""
        megamek_dir, recs = java_moves
        n = 0
        for r in recs:
            board = _board(megamek_dir, r["board"])
            b, m = r["before"], r["move"]
            me = reconstruct_unit(b, r["unit"])
            base = me.base_piloting_target()
            path = tuple(map(tuple, m["path"]))
            assert m["mp_used"] > me.walk_mp, r["id"]          # only a run rolls
            checks = skid_checks(board, me.x, me.y, me.facing, path, m["backward_mask"],
                                 me.prone)
            java = [p for p in r["psrs"] if p["trigger"] == SKID_TRIGGER]
            assert len(java) <= len(checks), r["id"]
            assert all(p["passed"] for p in java[:-1]), r["id"]
            if len(java) < len(checks):
                assert not java[-1]["passed"], r["id"]
            assert [base + c[1] for c in checks[:len(java)]] == [
                p["target_number"] for p in java], r["id"]
            # no other roll on these paths but the get-up, which Java's
            # probability leaves out: water entry would be in it
            wet = any(board._depth[x][y] > 0 and not board.on_bridge_deck(x, y)
                      for x, y in path)
            if not wet:
                assert skid_probability(board, me.x, me.y, me.facing, path,
                                        m["backward_mask"], base, me.prone) == \
                    m["success_probability"], r["id"]
                n += 1
        assert n == 452

    def test_moves_replayed_on_javas_dice(self, java_moves):
        """Every move, on Java's path and dice: hex, facing, prone, armor and
        internal structure of every location, pilot hits, MP used and
        ``delta_distance``, removal from play, and no die left or missing.

        Left out, counted: moves whose log holds a critical-hit roll (the
        critical dice are not replayed here), moves made after the other unit
        had left the board, and the last move of a game cut at the round cap
        (the terminal observation carries no unit).

        A skid into a building (buildings step B2): the move is checked
        through its twin in the building collection -- the same game and
        seed, the same unit state and skid dice --, which
        ``tests/test_buildings_inside.py`` replays with the basement roll and
        the basement falls (``_building_twin``). A unit whose rear centre torso armor the fall took and which
        then skids into water is gone in Java: a hull breach by exposure when
        its move is over (MovePathHandler.java:1076), which the sim has too
        since 2026-11-29 (until then this case was pinned as a difference:
        the sim kept the unit); the collection on megamek 6463b6e96d has no
        such move (coverage lost, the branch stays). A skid that meets the
        other unit is ``tests/test_skid_unit.py``'s."""
        megamek_dir, recs = java_moves
        n = Counter()
        bad = []
        for r in recs:
            if r["crits"]:
                n["skipped: critical roll"] += 1
                continue
            if r["other"] is None:
                n["skipped: alone"] += 1
                continue
            if r.get("skid_unit"):
                # the skid met the other unit (tests/test_skid_unit.py)
                n["skipped: into the other unit"] += 1
                continue
            if r["truncated"]:
                n["skipped: round cap"] += 1
                continue
            twin = _building_twin(r, megamek_dir)
            if twin is not None:
                # a skid into a building: the record has no basement roll
                # (megamek before the building fields); its twin in the raw
                # building-fields collection (same game, seed, state and dice)
                # replays exactly with it (tests/test_buildings_inside.py)
                kind, twin_rec = twin
                if twin_rec is None:
                    n[f"into a building: {kind}"] += 1
                    continue
                from tests.test_buildings_inside import check as check_building
                assert not check_building(twin_rec, megamek_dir)[0], (r["id"], twin_rec["id"])
                n["into a building: its twin replays exactly"] += 1
                continue
            me, info, dice_left, _game = replay(r, megamek_dir)
            failed = any(not p["passed"] for p in r["psrs"] if p["trigger"] == SKID_TRIGGER)
            assert bool(info.get("skid")) == failed, r["id"]
            stop = info.get("skid_stop") if failed else "no skid"
            if failed:
                assert me.movement_type == "skid" and me.prone, r["id"]
                assert me.mp_used == me.run_mp, r["id"]
            if r["after"] is None:
                assert dice_left == 0, (r["id"], dice_left)
                if stop == "water":
                    # Java: gone after sliding into the water with no rear
                    # centre torso armor left (breach); so is the sim's unit
                    assert me.destroyed and not me.pushed_off_board, r["id"]
                    assert me.armor[Location.CT][1] == 0, r["id"]
                    assert {"kind": "breach", "loc": "CT", "cause": "exposure"} in me.breach_log, r["id"]
                    assert reconstruct_unit(r["before"], r["unit"]).armor[Location.CT][1] > 0
                    n["java breach in water"] += 1
                    continue
                assert stop == "off_board" and me.pushed_off_board and me.destroyed, r["id"]
                n["pushed off the board"] += 1
                continue
            assert not me.pushed_off_board and not me.destroyed, r["id"]
            diffs = _state_diffs(me, r)
            if diffs or dice_left:
                bad.append((r["id"], stop, diffs, dice_left))
            n[f"exact: {stop}"] += 1
        assert not bad, bad[:10]
        assert dict(n) == {
            "skipped: critical roll": 6, "skipped: alone": 1, "skipped: round cap": 10,
            "skipped: into the other unit": 1,
            "exact: no skid": 372, "exact: distance": 33, "exact: terrain": 1,
            "exact: water": 6, "pushed off the board": 9,
            "into a building: its twin replays exactly": 10,
            "into a building: its twin left out (several skid lines)": 3,
        }, dict(n)


_SHORT = {"Jenner": "jenner", "Locust": "locust", "Preta": "preta", "Trebuchet": "treb",
          "Hunchback": "hbk", "UrbanMech": "urbie"}


@lru_cache(maxsize=None)
def _building_records():
    from tools.validation.building_states import FIXTURE as BFIX, load_fixture as load_b
    return {r["id"]: r for r in load_b()["records"]} if BFIX.exists() else {}


def _building_twin(rec, megamek_dir):
    """For a skid of *rec* into a building (Java's unit inside a building hex
    after the move): (why, the building-fields record of the same move or
    None). None for any other move."""
    after = rec["after"]
    if after is None or not any(not p["passed"] for p in rec["psrs"] if p["trigger"] == SKID_TRIGGER):
        return None
    board = _board(megamek_dir, rec["board"])
    ax, ay = after["x"], after["y"]
    if not (board._bldg_cf[ax][ay] > 0 and after["elevation"] < board._bldg_elev[ax][ay]):
        return None
    _b, unit, game, i = rec["id"].split(":")
    twin = _building_records().get(f"skid/dt_{_SHORT[unit]}_{game}:{i}")
    if twin is None or twin["kind"] != "skid":
        return "its twin left out (several skid lines)", None
    for k in ("x", "y", "facing", "prone"):
        assert twin["before"][k] == rec["before"][k], (rec["id"], k)
    assert ([(a["location"], a["armor"], a["internal"]) for a in twin["before"]["armor"]]
            == [(a["location"], a["armor"], a["internal"]) for a in rec["before"]["armor"]])
    assert [p["roll"] for p in rec["psrs"]] == [p["roll"] for p in twin["roll_log"]["psrs"]][:len(rec["psrs"])]
    return "twin", twin


def _flat_board(paved=(), width=10, height=10, extra=None):
    hexes = {(x, y): HexData(0, Terrain.CLEAR) for x in range(width) for y in range(height)}
    for xy in paved:
        hexes[xy] = HexData(0, Terrain.ROAD, paved=True)
    hexes.update(extra or {})
    return Board(width, height, hexes)


class TestRule:
    def test_modifier_table(self):
        """Entity.getMovementBeforeSkidPSRModifier (Entity.java:8937-8960)."""
        assert [skid_modifier(d) for d in (0, 2, 3, 4, 5, 7, 8, 10, 11, 17, 18, 24, 25)] == [
            -1, -1, 0, 0, 1, 1, 2, 2, 4, 4, 5, 5, 6]

    def test_pavement_is_paved_road_bridge_or_pavement(self):
        from megamek_gym.sim.board import _parse_paved
        assert _parse_paved("road:1:18") and _parse_paved("road:1") and _parse_paved("road:2")
        assert not _parse_paved("road:3") and not _parse_paved("road:4:9")   # dirt, gravel
        assert _parse_paved("pavement:1") and not _parse_paved("woods:1;foliage_elev:2")
        b = _flat_board(extra={(3, 3): HexData(0, Terrain.WATER, depth=1, bridge_cf=40,
                                               bridge_elev=0, bridge_exits=18)})
        assert b.has_pavement(3, 3) and b.has_any_pavement
        b.collapse_bridge(3, 3)
        assert not b.has_pavement(3, 3)
        assert not _flat_board().has_any_pavement

    def test_check_needs_a_turn_made_on_pavement(self):
        b = _flat_board(paved=[(4, 4), (4, 3)])
        # facing 0 = north: (4,4) -> (4,3) -> (4,2) straight: no check
        assert skid_checks(b, 4, 4, 0, ((4, 3), (4, 2))) == []
        # a turn in the start hex (paved), then a step: check with 0 hexes before
        assert skid_checks(b, 4, 4, 3, ((4, 3),)) == [(0, -1, 3, 0, 0)]
        # the turn made in (4,3) (paved) after one hex
        nb = b.neighbor_table[4][3]
        side = nb[1]
        assert skid_checks(b, 4, 4, 0, ((4, 3), side)) == [(1, -1, 0, 1, 1)]
        # the same turn on an unpaved hex: none
        b2 = _flat_board(paved=[(4, 4)])
        assert skid_checks(b2, 4, 4, 0, ((4, 3), side)) == []
        # just stood up: the first hex step is exempt, later ones are not
        assert skid_checks(b, 4, 4, 3, ((4, 3),), just_stood=True) == []
        assert skid_checks(b, 4, 4, 3, ((4, 3), side), just_stood=True) == [(1, -1, 0, 1, 1)]

    def test_only_a_run_carries_the_roll(self):
        b = _flat_board(paved=[(x, y) for x in range(10) for y in range(10)])
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=b,
                 rl_start=(4, 4), opp_starts=(9, 9))
        g.reset(seed=1)
        u = g.rl_unit
        u.facing = 0
        moves = enumerate_moves(u, g.board, g.opp_units)
        base = u.base_piloting_target()
        for m in moves:
            if m.get("is_jump"):
                continue
            want = 1.0
            if m["mp_used"] > u.walk_mp:
                want = skid_probability(g.board, 4, 4, 0, m["path"],
                                        m.get("backward_mask", 0), base)
            assert m["success_probability"] == want
        assert any(m["success_probability"] < 1.0 for m in moves)
        assert all(m["success_probability"] >= 0.3 for m in moves)

    def _skid_game(self, start, facing, dice):
        b = _flat_board(paved=[start])
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=b,
                 rl_start=start, opp_starts=(9, 9))
        g.reset(seed=1)
        u = g.rl_unit
        u.facing = facing
        g.rng = ReplayRng(dice)
        return g, u

    def test_skid_off_the_board_removes_the_unit(self):
        # (0,2) facing 5 (north-west: off the west edge); three hexes moved
        # before the turn give a 2-hex skid. Build the path by hand.
        b = _flat_board(paved=[(3, 0), (2, 0), (1, 0), (0, 0)])
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=b,
                 rl_start=(3, 0), opp_starts=(9, 9))
        g.reset(seed=1)
        u = g.rl_unit
        d = next(d for d in range(6) if b.neighbor_table[3][0][d] == (2, 0))
        u.facing = d
        path = [(2, 0)]
        while True:
            nxt = b.neighbor_table[path[-1][0]][path[-1][1]][d]
            if nxt[0] < 0:
                break
            path.append(nxt)
        last = path[-1]
        turn_to = next(t for t in range(6) if t != d and b.neighbor_table[last[0]][last[1]][t][0] >= 0)
        end = b.neighbor_table[last[0]][last[1]][turn_to]
        paved = [(3, 0)] + path
        b2 = _flat_board(paved=paved)
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=b2,
                 rl_start=(3, 0), opp_starts=(9, 9))
        g.reset(seed=1)
        u = g.rl_unit
        u.facing = d
        move = {"dest_x": end[0], "dest_y": end[1], "facing": turn_to, "mp_used": 12,
                "hexes_moved": len(path) + 1, "success_probability": 0.9,
                "path": tuple(path) + (end,)}
        # failed roll (1+1), fall direction die, fall damage location (3+4),
        # pilot's roll passes (6+6)
        g.rng = ReplayRng([1, 1, 0, 3, 4, 6, 6])
        info = g._execute_move(u, [move], 0, (9, 9))
        assert info["skid"] and info["skid_stop"] == "off_board"
        assert u.pushed_off_board and u.destroyed
        assert g._check_game_end() and g.game_outcome == "LOSS"
        assert g.rng.remaining == 0          # no skid damage for a unit that left

    def test_skid_distance_and_damage(self):
        """Fall in the hex left, round(hexes / 2) hexes on in the old
        direction, hexes x ceil(round(tons / 10) / 2) damage on the front."""
        paved = [(5, y) for y in range(10)]
        b = _flat_board(paved=paved)
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=b,
                 rl_start=(5, 0), opp_starts=(9, 9))
        g.reset(seed=1)
        u = g.rl_unit
        u.facing = 3                                   # south
        side = next(t for t in (2, 4) if b.neighbor_table[5][3][t][0] >= 0)
        end = b.neighbor_table[5][3][side]
        move = {"dest_x": end[0], "dest_y": end[1], "facing": side, "mp_used": 9,
                "hexes_moved": 4, "success_probability": 0.9,
                "path": ((5, 1), (5, 2), (5, 3), end)}
        hp = sum(sum(a) for a in u.armor)
        # target 5 + 0 (3 hexes before): 2+2 fails; fall direction; fall hit
        # (3+4); pilot (6+6); two skid hexes x 1 damage = one 2-point group
        g.rng = ReplayRng([2, 2, 0, 3, 4, 6, 6, 3, 4])
        info = g._execute_move(u, [move], 0, (9, 9))
        assert info["psr_target"] == 5 and info["skid_distance"] == 2
        assert (u.x, u.y) == (5, 5) and u.prone and info["skid_stop"] == "distance"
        assert info["fall_damage"] == 2 and info["skid_damage"] == 2
        assert sum(sum(a) for a in u.armor) == hp - 4
        assert (u.movement_type, u.mp_used, u.moved_hexes) == ("skid", u.run_mp, 3)
        assert g.rng.remaining == 0

    @staticmethod
    def _deck_skid(bridge_elev, dice):
        """A Locust running north-east over a bridge deck at *bridge_elev*
        over depth-1 water at (2, 6), turning on the deck after 2 hexes."""
        deck = HexData(0, Terrain.WATER, depth=1, bridge_cf=40, bridge_elev=bridge_elev,
                       bridge_exits=(1 << 1) | (1 << 4))
        b = _flat_board(paved=[(1, 6), (0, 7)], width=16, height=17,
                        extra={(2, 6): deck})
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=b,
                 rl_start=(0, 7), opp_starts=(12, 12))
        g.reset(seed=1)
        u = g.rl_unit
        u.facing = 1                                   # north-east, along the deck
        move = {"dest_x": 2, "dest_y": 5, "facing": 0, "mp_used": 9,
                "hexes_moved": 3, "success_probability": 0.9,
                "path": ((1, 6), (2, 6), (2, 5))}
        hp = sum(sum(a) for a in u.armor)
        g.rng = ReplayRng(dice)
        info = g._execute_move(u, [move], 0, (12, 12))
        assert g.rng.remaining == 0
        return info, u, hp - sum(sum(a) for a in u.armor)

    def test_skid_fall_on_a_bridge_deck_over_water(self):
        """The failed roll's fall in place starts at ``lastElevation``
        (MovePathHandler.java:3747-3752) and its height runs to the floor of
        the hex (TWGameManager.java:9672-9676): elevation + water depth. On
        BattleForce 2's deck (2, 6), at the water's surface over depth-1
        water, the height is 1: a Locust takes round(20 / 10) x (1 + 1) = 4,
        not the 2 of a fall at height 0 (T-705, record
        ``bf2:Locust-Locust:55:7`` of ``test_skid_unit``). The pilot's roll
        takes fallHeight - 1 under Total Warfare (TWGameManager.java:
        25281-25284, TWRulesPilot.java:107): +0 at height 1 as at height 0,
        so on this deck no roll tells the two heights apart; a roll of
        exactly the target (4) passes, as it would not with +1."""
        # the turn on the deck after 2 hexes fails (1+1); fall direction; fall
        # hit (3+4); pilot (2+2); one skid hex x 1 damage (3+4)
        info, u, lost = self._deck_skid(0, [1, 1, 0, 3, 4, 2, 2, 3, 4])
        assert info["skid"] and info["skid_distance"] == 1
        assert info["fall_height"] == 1
        assert info["fall_damage"] == 4 and info["skid_damage"] == 1 and lost == 5
        assert (info["pilot_avoid_target"], info["pilot_avoid_roll"], info["pilot_hit"]) == (4, 4, False)
        assert u.pilot_hits == 0

    def test_skid_fall_from_a_higher_deck_raises_the_pilots_roll(self):
        """The same skid on a deck at elevation 1 over depth-1 water (not on
        a supported board: no Java record checks it): height 2, 3 x 2 = 6
        damage in two hits (5 + 1), and the pilot's target 4 + (2 - 1) = 5, so
        the roll of 4 that passes from height 0 or 1 is a pilot hit (its
        consciousness roll 6+6 follows)."""
        # skid roll (1+1); fall direction; two fall hits (3+4, 3+4); pilot
        # (2+2); consciousness (6+6); one skid hex x 1 damage (3+4)
        info, u, lost = self._deck_skid(1, [1, 1, 0, 3, 4, 3, 4, 2, 2, 6, 6, 3, 4])
        assert info["fall_height"] == 2
        assert info["fall_damage"] == 6 and info["skid_damage"] == 1 and lost == 7
        assert (info["pilot_avoid_target"], info["pilot_avoid_roll"], info["pilot_hit"]) == (5, 4, True)
        assert u.pilot_hits == 1

    def test_skid_movement_type_modifiers_and_heat(self):
        """MOVE_SKID: +3 as the attacker, +2 as the target on top of the
        hexes moved, run heat (Compute.java:2812, 2987; TWGameManager.java:8370)."""
        g = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=_flat_board(),
                 rl_start=(4, 4), opp_starts=(4, 7))
        g.reset(seed=1)
        a, t = g.rl_unit, g.opp_units[0]
        a.facing, t.facing = 3, 0
        w = a.template.weapons[0]

        def tn():
            return compute_to_hit(a, t, w, g.board, g.los_table)
        base = tn()
        a.movement_type = "run"
        assert tn() == base + 2
        a.movement_type = "skid"
        assert tn() == base + 3
        a.movement_type = "none"
        t.movement_type, t.moved_hexes = "skid", 3
        skid_target = tn()
        t.movement_type = "run"
        assert skid_target == tn() + 2
        a.heat = 0
        a.movement_type = "skid"
        h0 = a.heat
        apply_heat(a, 0)
        run_heat = a.heat - h0
        b = Game(rl_unit_name=LOCUST, opponent_unit_names=LOCUST, board=_flat_board(),
                 rl_start=(4, 4), opp_starts=(4, 7))
        b.reset(seed=1)
        b.rl_unit.movement_type = "run"
        h1 = b.rl_unit.heat
        apply_heat(b.rl_unit, 0)
        assert run_heat == b.rl_unit.heat - h1
