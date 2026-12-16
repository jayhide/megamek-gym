"""No jump from water deeper than 1 (``movement.jump_mp_with_terrain``), no JVM.

Java moves a mek with ``Entity.getJumpMPWithTerrain()`` (Entity.java:3621-3623,
Mek.java:1100-1106): 0 below the surface of water deeper than 1, the torso
jets in depth 1; MoveStep refuses a jump step beyond it (MoveStep.java:
1923-1933, :3739-3741) and caps the jump's altitude at elevation (-depth in
water) + hex level + it (:3524-3532). Princess's enumerator searches with
``getAnyTypeMaxJumpMP()`` (STANDARD: submerged jets kept) and drops the
illegal paths with ``isMoveLegal()`` (PathEnumerator.java:306-333), so her
candidates follow the same rule.

``TestPrincessAgainstJava``: her candidate paths on real-Princess decisions
(``tests/data/princess_water_jump_states.json.gz``, upstream megamek ``6463b6e96d``:
Downtown, the Jenner and the UrbanMech starting in the depth-2 hex (7, 8)
(seeds 0-2) and the depth-1 hex (7, 7) (seeds 3-5), 3 rounds; collected with
``tools/validation/princess_path_states.py --opp-start``). The RL list against
Java: ``tests/test_val_water_jump.py``.
"""
from __future__ import annotations

import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402
from megamek_gym.sim import princess_paths as pp  # noqa: E402
from megamek_gym.sim.movement import enumerate_moves, jump_mp_with_terrain  # noqa: E402
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit  # noqa: E402

FIXTURE = ROOT / "tests" / "data" / "princess_water_jump_states.json.gz"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
BF2 = "Map Set 6/16x17 BattleForce 2"
JENNER, URBIE = "Jenner JR7-D", "UrbanMech UM-R60"


@lru_cache(maxsize=None)
def _board(name):
    from megamek_gym.sim.board import Board
    return Board.from_file(ROOT.parent / "megamek" / "megamek" / "data" / "boards"
                           / (name + ".board"))


def _unit(name, x, y, facing=3):
    u = Unit(UNIT_TEMPLATES[name], 1, 0)
    u.reset_state()
    u.x, u.y, u.facing = x, y, facing
    return u


def _jumps(moves):
    return {(m["dest_x"], m["dest_y"], m["facing"]) for m in moves if m.get("is_jump")}


class TestRule:
    def test_jump_mp_where_it_stands(self):
        """Depth 2: none; depth 1: the torso jets (all of the Jenner's and the
        UrbanMech's are in the torsos, MTF); dry and on a bridge deck (over
        water: BattleForce 2 (2, 6)): all of them."""
        dt, bf = _board(DOWNTOWN), _board(BF2)
        assert dt.water_depth(7, 8) == 2 and dt.water_depth(7, 7) == 1
        assert bf.has_bridge(2, 6) and bf.water_depth(2, 6) > 0
        for name, mp in ((JENNER, 5), (URBIE, 2)):
            assert jump_mp_with_terrain(_unit(name, 7, 8), dt) == 0
            assert jump_mp_with_terrain(_unit(name, 7, 7), dt) == mp
            assert jump_mp_with_terrain(_unit(name, 6, 8), dt) == mp
            assert jump_mp_with_terrain(_unit(name, 2, 6), bf) == mp
            assert _unit(name, 7, 8).jump_mp == mp       # Unit.jump_mp: STANDARD, kept

    def test_depth_one_counts_torso_jets_only(self):
        """Mek.java:1104-1105 (``torsoJumpJets``, Mek.java:1317-1326): a jet
        moved to a leg (no supported unit has one) does not count in depth 1;
        a hit torso jet counts nowhere."""
        dt = _board(DOWNTOWN)
        u = _unit(JENNER, 7, 7)
        u.jump_jets_remaining = {Location.LT: 2, Location.RT: 2, Location.RL: 1}
        assert u.jump_mp == 5 and jump_mp_with_terrain(u, dt) == 4
        u.x, u.y = 6, 8
        assert jump_mp_with_terrain(u, dt) == 5
        u = _unit(URBIE, 7, 7)
        u.jump_jets_remaining = {Location.CT: 1}
        assert jump_mp_with_terrain(u, dt) == u.jump_mp == 1

    def test_no_jump_moves_from_depth_two(self):
        """Neither list holds a jump from (7, 8); its walks are kept. The
        observation's ``mp_jump`` keeps the jump MP (Java's field is
        ``getJumpMP()``, STANDARD)."""
        dt = _board(DOWNTOWN)
        for name in (JENNER, URBIE):
            u = _unit(name, 7, 8)
            rl = enumerate_moves(u, dt)
            assert rl and not _jumps(rl)
            assert not _jumps(pp.candidate_paths(u, dt, []))
            assert u.to_obs_dict()["mp_jump"] == u.template.jump_mp
            u.x, u.y = 7, 7
            rl, hers = _jumps(enumerate_moves(u, dt)), _jumps(pp.candidate_paths(u, dt, []))
            # hers also land on roofs her weight + 10 would collapse (no
            # collapse margin in her enumerator: validatePaths cuts them, T-641)
            assert rl and rl <= hers
            weak = {(x, y) for x, y, *_ in hers - rl}
            assert all(0 < dt._bldg_cf[x][y] < u.template.tonnage + 10 for x, y in weak), weak

    def test_altitude_from_the_bottom(self):
        """From depth 1 the Jenner's cap is level 0 - 1 + 5 = 4: the level-5
        roofs north-east of (7, 7) close the straight lines to (9, 3) and
        (10, 4) (Java's probe: neither reached); from the dry (6, 8) the
        cap is 5 and both are reached."""
        dt = _board(DOWNTOWN)
        assert dt.elevation(7, 7) == 0 and dt._bldg_elev[8][4] == 5
        wet = _jumps(enumerate_moves(_unit(JENNER, 7, 7), dt))
        far = {(x, y) for x, y, _f in wet}
        assert (9, 3) not in far and (10, 4) not in far
        assert len(wet) == 288                                   # Java's probe count

    def test_bridge_deck_jumps(self):
        """On BattleForce 2's bridge deck the mek is at elevation 0 over the
        water: no deduction (Java's probe jumps from it too, test_val_water_jump)."""
        bf = _board(BF2)
        assert _jumps(enumerate_moves(_unit(JENNER, 2, 6), bf))


@lru_cache(maxsize=1)
def _fixture():
    return ps.load_fixture(FIXTURE)


def _cmp():
    from tests import test_princess_candidates as tc
    out = []
    for d in _fixture()[1]:
        opp, rl, cands, ranked = tc._sim_lists(d)
        board = tc._game(d["unit"], d["board"]).board
        legal, jranked, _on = tc._java_sets(d, rl)
        out.append(dict(d=d, id=tc._ident(d), opp=opp, board=board, cands=cands, ranked=ranked,
                        legal=legal, jranked=jranked, sim=tc._keys(cands, opp),
                        sim_ranked=tc._keys(ranked, opp),
                        skip=d["opp"]["mp_used"] > 0 or d["stale"] or tc._mp(opp) != tc._java_mp(d)))
    return out


def _jump(v):
    return bool(v >> 26 & 1)


def _collapses(v, opp, board):
    """A path ending in a building its weight brings down (tonnage + 10 >
    CF: RLBotClient.willBuildingCollapse, validatePaths' collapse rule)."""
    x, y = v & 31, v >> 5 & 31
    cf = board._bldg_cf[x][y]
    return cf > 0 and opp.template.tonnage + 10 > cf


# Java ranked jumps the collapse rule of the test (``_collapses``) drops:
# decision -> (end hexes, owner)
RANKED_COLLAPSE = {("Downtown", "Jenner", 3, 2, 0): ([(6, 2)], "T-338")}


class TestPrincessAgainstJava:
    def test_fixture(self):
        meta, decs = _fixture()
        assert meta["megamek_git"] == "6463b6e96d"
        assert {d["board"] for d in decs} == {DOWNTOWN}
        start = Counter((d["unit"], (d["opp"]["x"], d["opp"]["y"])) for d in decs if d["round"] == 1)
        assert start == {(JENNER, (7, 8)): 3, (URBIE, (7, 8)): 3, (JENNER, (7, 7)): 3,
                         (URBIE, (7, 7)): 3}
        # one decision skipped: UrbanMech seed 0 round 2, a stale list (her
        # lists are an earlier state's: test_princess_candidates "stale")
        assert len(decs) == 24
        assert [r["id"] for r in _cmp() if r["skip"]] == [("Downtown", "UrbanMech", 0, 2, 0)]

    def test_depth_two_lists_are_javas(self):
        """From (7, 8) her enumerated paths are Java's, both ways (Jenner 229,
        and 211 in one decision; UrbanMech 7; before the rule the sim held
        282 / 96 jumps more), none a jump; where she ranked them (not
        MoveToContact's long-range list) the ranked set is Java's too."""
        n = Counter()
        for r in _cmp():
            if r["board"].water_depth(r["opp"].x, r["opp"].y) < 2:
                continue
            assert r["sim"] == r["legal"], r["id"]
            assert not any(_jump(v) for v in r["legal"]), r["id"]
            n[(r["id"][1], len(r["legal"]))] += 1
            if r["d"]["java"]["behavior"] != "MoveToContact" and not r["d"]["other"]:
                assert r["sim_ranked"] == r["jranked"], r["id"]
                n["ranked"] += 1
        assert n == {("Jenner", 229): 2, ("Jenner", 211): 1, ("UrbanMech", 7): 5, "ranked": 4}

    def test_jump_paths_are_javas(self):
        """Every decision (depth 2, depth 1 and the dry hexes of round 2): her
        jump paths are Java's legal jump paths, both ways, Java's jumps into a
        building the Jenner's weight + 10 collapses included (her enumerator
        has no collapse margin: ``validatePaths`` drops them, T-641,
        2026-12-16-port-roof-steps; counted here by start hex). Upstream Java
        ranks some of them: Jenner seed 3 round 2, six jumps into (6, 2) (CF
        40), her collapse rule no longer drops them (TODO.md T-338;
        ``RANKED_COLLAPSE``). Depth 1 (7, 7): before the rule the sim held 12
        more Jenner jumps (the altitude cap from the bottom)."""
        collapse, ranked = Counter(), {}
        for r in _cmp():
            if r["skip"]:
                continue
            opp, b = r["opp"], r["board"]
            java = {v for v in r["legal"] if _jump(v)}
            sim = {v for v in r["sim"] if _jump(v)}
            dropped = {v for v in java if _collapses(v, opp, b)}
            assert sim == java, r["id"]
            if dropped & r["jranked"]:
                ranked[r["id"]] = sorted({(v & 31, v >> 5 & 31) for v in dropped & r["jranked"]})
            if dropped:
                collapse[(r["id"][1], (opp.x, opp.y))] += len(dropped)
        assert collapse == {("Jenner", (7, 7)): 234, ("Jenner", (7, 1)): 156,
                            ("Jenner", (7, 6)): 150, ("Jenner", (9, 6)): 96,
                            ("Jenner", (14, 4)): 72, ("Jenner", (15, 3)): 60,
                            ("Jenner", (13, 11)): 18}
        assert ranked == {k: v[0] for k, v in RANKED_COLLAPSE.items()}


@pytest.mark.parametrize("name", [JENNER, URBIE])
def test_rl_and_princess_jumps_agree_in_water(name):
    """The RL list's jumps and her candidates' jumps from the same hex are one
    enumeration (``_enumerate_jump_moves``), wet or dry: the same set but her
    landings on roofs her weight + 10 would collapse (the RL list's margin,
    not her enumerator's: T-641)."""
    dt = _board(DOWNTOWN)
    for xy in ((7, 8), (7, 7), (6, 8)):
        u = _unit(name, *xy)
        rl, hers = _jumps(enumerate_moves(u, dt)), _jumps(pp.candidate_paths(u, dt, []))
        assert rl <= hers
        assert all(0 < dt._bldg_cf[x][y] < u.template.tonnage + 10 for x, y, _f in hers - rl)
