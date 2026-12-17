"""Opponent start hexes Princess never fights from are cut out of the opponent's zone.

``megamek_gym/sim/deploy.py`` + ``passive_opponent_starts.json`` (measured by
``tools/analysis/princess_start_hexes.py``), applied by ``MegaMekSimEnv`` unless
``exclude_passive_opponent_starts`` is false.
"""
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import deploy
from megamek_gym.sim.env import MegaMekSimEnv

REPO = Path(__file__).resolve().parents[1]
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
WOODLAND = "Map Set 6/16x17 Woodland"
HBK = "Hunchback HBK-4G"
URBIE = "UrbanMech UM-R60"
# Hunchback on Downtown: the six south-edge starts from which Princess walks into the
# (9,12) / (10,12) / (10,13) cul-de-sac (docs/experiments/2026-11-16-downtown-draw-cause.md)
CUL_DE_SAC = {(9, 15), (10, 15), (11, 16), (12, 15), (12, 16), (13, 16)}
# The UrbanMech's south-west corner: Java's Princess steps to (1,15) and stays (3 / 3
# games; docs/experiments/2026-12-04-desert-princess-parking.md Q4)
SW_CORNER = (0, 16)


def _env(unit, board, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = MegaMekConfig(rl_unit=unit, opponent_unit=unit, board=board,
                            megamek_dir="../megamek", randomize_start=True, **kw)
        return MegaMekSimEnv(config=cfg)


TRB = "Trebuchet TBT-5S"
PRETA = "Preta C-PRT-O Invictus"
# Downtown, every strip: the starts with at least 3 Java games, two thirds of them
# parked (user decision 2026-12-16; megamek 6463b6e96d, 435 Java games; P6,
# docs/experiments/2026-12-16-recollect-p6-passive-starts.md, which lists each hex's
# counts). South is the strip the opponent starts on unless swap_start_sides (north)
# or deploy_axis: ew (west / east). North-west starts park in the (4,3) / (4,4) /
# (5,3) bowl, east-edge UrbanMech starts on the east edge. Jenner: no start asked
# (no sim share >= 1/2); Locust: 0 of 3 parked from each start asked.
EXCLUDED_DOWNTOWN = {
    HBK: {"north": {(1, 0), (1, 1), (3, 1), (4, 1), (5, 0)}, "south": CUL_DE_SAC,
          "west": {(0, 2), (0, 13), (1, 0), (1, 1)}, "east": {(14, 13), (15, 13), (15, 14), (15, 16)}},
    TRB: {"north": {(1, 0), (1, 1), (3, 1), (4, 1)}, "south": CUL_DE_SAC - {(9, 15)},
          "west": {(1, 0)}, "east": set()},
    PRETA: {"north": {(1, 0), (1, 1), (3, 1), (4, 1)}, "south": {(8, 16), (10, 15), (12, 15)},
            "west": {(1, 0), (1, 1)}, "east": set()},
    URBIE: {"north": {(1, 1), (3, 1), (4, 1)}, "south": CUL_DE_SAC | {SW_CORNER},
            "west": {SW_CORNER, (1, 0), (1, 1), (1, 2)}, "east": {(15, 6), (15, 7), (15, 8), (15, 9), (15, 16)}},
    "Jenner JR7-D": {"north": set(), "south": set(), "west": set(), "east": set()},
    "Locust LCT-1V": {"north": set(), "south": set(), "west": set(), "east": set()},
}

# test_data_file_reproduces_the_tool: a cut and a kept hex of one strip
# (Hunchback south: (12,16) 0.82, Java 4 / 6; (9,16) 0.52, Java 2 / 6)
REPRODUCE_HEXES = [(HBK, (12, 16)), (HBK, (9, 16))]

# Synthetic table for the per-strip semantics: a corner hex cut on one strip only
SYNTH = {DOWNTOWN: {URBIE: {"north": [[1, 1]], "south": [], "west": [[0, 16]], "east": []},
                    HBK: {"north": [], "south": [[3, 16]], "west": [], "east": [[15, 9]]}}}


@pytest.fixture
def synth(monkeypatch):
    monkeypatch.setattr(deploy, "_passive_table", lambda: SYNTH)


class TestData:
    def test_file_names_its_criterion(self):
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert "line of sight" in data["criterion"] and data["tool"].endswith("princess_start_hexes.py")
        assert "two thirds" in data["default_rule"] and "Java" in data["criterion"]
        assert data["megamek_commit"] == ["6463b6e96dff1f3ef027066226625e1ddeaa9cea"]
        assert all(c for units in data["sim_commits"].values() for c in units.values())
        assert DOWNTOWN in data["excluded"] and WOODLAND in data["measured"]

    def test_default_cut_per_unit_and_strip(self):
        for unit, strips in EXCLUDED_DOWNTOWN.items():
            for strip, cut in strips.items():
                assert deploy.passive_opponent_starts(DOWNTOWN, unit, strip) == cut, (unit, strip)

    def test_excluded_is_the_java_rule_on_the_stored_counts(self):
        from tools.analysis.princess_start_hexes import excluded_from_java
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert data["excluded"] == excluded_from_java(data["java"])
        assert set(data["java"]) == {DOWNTOWN}

    #: starts within one game of the threshold with fewer than six Java games
    #: (``java_split`` since the P6 review), still to play: docs/TODO.md T-750
    UNSETTLED = {(HBK, "south", "15,16"), ("UrbanMech UM-R60", "south", "15,16"),
                 ("UrbanMech UM-R60", "west", "0,16")}

    def test_every_asked_start_was_played_out(self):
        """Every Downtown start the sim finds passive (share >= 1/2) has Java
        games, at least 3 everywhere, and no start within one game of the
        threshold is left below six games but the listed ``UNSETTLED``."""
        from tools.analysis.princess_start_hexes import JAVA_MIN_GAMES, SIM_ASK, java_split, share
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        java = data["java"][DOWNTOWN]
        for unit, strips in data["measured"][DOWNTOWN].items():
            for strip, m in strips.items():
                for k, v in m.items():
                    if share(v) >= SIM_ASK:
                        assert k in java.get(unit, {}).get(strip, {}), (unit, strip, k)
        split = set()
        for unit, strips in java.items():
            for strip, hexes in strips.items():
                for k, (parked, games) in hexes.items():
                    assert games >= JAVA_MIN_GAMES, (unit, strip, k)
                    if java_split(parked, games):
                        split.add((unit, strip, k))
        assert split == self.UNSETTLED

    def test_nothing_cut_outside_downtown(self):
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert set(data["excluded"]) == {DOWNTOWN}

    def test_sw_corner(self):
        """The UrbanMech's south-west corner (0,16): Java's Princess steps to
        (1,15) and stays in every game against the north edge; the sim's in
        most (share >= 1/2 south, below on the west strip, where Java's
        parks in 3 of 4)."""
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert data["java"][DOWNTOWN][URBIE]["south"]["0,16"] == [3, 3]
        assert data["java"][DOWNTOWN][URBIE]["west"]["0,16"] == [3, 4]
        quiet, games = data["measured"][DOWNTOWN][URBIE]["south"]["0,16"]
        assert 2 * quiet >= games

    def test_every_listed_hex_is_a_hex_of_its_strip(self):
        from tools.analysis.princess_start_hexes import load_board, zone_pairs
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        for board_name, units in data["measured"].items():
            board, w, h = load_board(board_name)
            for unit, strips in units.items():
                zones = {label: {tuple(x) for x in zone} for label, zone, _ in zone_pairs(board, w, h, unit)}
                for strip, m in strips.items():
                    assert {tuple(int(c) for c in k.split(",")) for k in m} == zones[strip], (board_name, unit, strip)

    def test_unmeasured_board_unit_or_strip_has_none(self):
        assert deploy.passive_opponent_starts("no such board", HBK, "south") == frozenset()
        assert deploy.passive_opponent_starts(DOWNTOWN, "no such unit", "south") == frozenset()
        assert deploy.passive_opponent_starts(DOWNTOWN, HBK, "up") == frozenset()


class _Los:
    """A line-of-sight table stand-in: sight only to the marker hex (99, 99)."""

    def __init__(self, board=None):
        pass

    def has_los(self, ax, ay, bx, by):
        return (99, 99) in ((ax, ay), (bx, by))


def _jgame(unit, start, rl, seed=1, rounds=39, princess=None, seen=None, hit=None):
    """A Java record: the RL unit on *rl*, Princess on *start* (then *princess*
    from round 2); line of sight in round *seen*, damage in round *hit*."""
    track = []
    for r in range(1, rounds + 1):
        b = list(princess if princess and r >= 2 else start)
        hb = 100 - (5 if hit and r >= hit else 0)
        track.append([r, [*rl, 0], [*b, 0], 100, hb])
    if seen:
        track[seen - 1][2] = [99, 99, 0]                     # the pair _Los sees
    return {"board": DOWNTOWN, "unit": unit, "start": list(start), "rl": list(rl), "seed": seed,
            "track": track}


class TestJavaRule:
    def test_cut_needs_three_games_and_two_thirds(self):
        from tools.analysis.princess_start_hexes import java_cut, java_split
        assert java_cut(2, 3) and java_cut(3, 3) and java_cut(4, 6) and not java_cut(3, 6)
        assert not java_cut(1, 3) and not java_cut(2, 2) and not java_cut(1, 1)
        assert java_split(1, 3) and java_split(2, 3)
        assert not java_split(0, 3) and not java_split(3, 3) and not java_split(4, 6) and not java_split(1, 1)
        # within one game of the threshold below six games, whatever the count (corner starts: 4, 5, 7)
        assert java_split(3, 4) and java_split(2, 4) and java_split(3, 5) and java_split(4, 5)
        assert not java_split(1, 4) and not java_split(4, 4) and not java_split(2, 5) and not java_split(5, 5)
        assert not java_split(5, 7) and not java_split(3, 6) and not java_split(2, 2)

    def test_a_game_is_parked_when_it_runs_to_the_cap_out_of_sight(self):
        from tools.analysis.princess_start_hexes import classify_java_game
        los = _Los()
        quiet = classify_java_game(_jgame(HBK, (12, 15), (8, 0), princess=(10, 13)), los)
        assert quiet == {"contact": None, "parked": True, "end": [10, 13]}
        assert classify_java_game(_jgame(HBK, (12, 15), (8, 0), seen=7), los)["contact"] == 7
        hit = classify_java_game(_jgame(HBK, (12, 15), (8, 0), hit=12), los)
        assert hit["contact"] == 12 and not hit["parked"]                    # damage is contact
        short = classify_java_game(_jgame(HBK, (12, 15), (8, 0), rounds=7), los)
        assert short["contact"] is None and not short["parked"]              # ended early: not parked

    def test_evidence_counts_a_game_on_every_strip_it_belongs_to(self, monkeypatch):
        """A corner start lies on two strips; a game counts on the strip whose
        opposite strip holds the RL unit's hex (both when it lies on both)."""
        from tools.analysis.princess_start_hexes import java_evidence, load_board, zone_pairs
        monkeypatch.setattr("megamek_gym.sim.los.LosTable", _Los)
        board, w, h = load_board(DOWNTOWN)
        z = {lab: (zone, other) for lab, zone, other in zone_pairs(board, w, h, HBK)}
        corner = next(hx for hx in z["north"][0] if hx in z["west"][0])
        south_only = next(hx for hx in z["south"][0] if hx not in z["east"][0])
        east_only = next(hx for hx in z["east"][0] if hx not in z["south"][0])
        both = next(hx for hx in z["south"][0] if hx in z["east"][0])
        games = [_jgame(HBK, corner, south_only), _jgame(HBK, corner, east_only, seen=3),
                 _jgame(HBK, corner, both, rounds=5)]
        ev = java_evidence(games, DOWNTOWN)
        key = f"{corner[0]},{corner[1]}"
        assert ev[HBK]["north"][key] == [1, 2] and ev[HBK]["west"][key] == [0, 2]

    def test_plan_fills_asks_and_repeats_splits(self, monkeypatch):
        """(a) a start with a game is filled to the three spread hexes, (b) a
        start the sim finds passive is asked, (c) a 1- or 2-of-3 start gets the
        same three hexes again with seed 2; nothing on disk is planned twice."""
        from tools.analysis import princess_start_hexes as psh
        board, w, h = psh.load_board(DOWNTOWN)
        z = {lab: (zone, other) for lab, zone, other in psh.zone_pairs(board, w, h, HBK)}
        zone, other = z["south"]
        three = [tuple(x) for x in psh.spread(other, 3)]
        side = set(z["west"][0]) | set(z["east"][0])
        a, b, c = [hx for hx in zone if hx not in side][:3]                  # south-only starts
        monkeypatch.setattr("megamek_gym.sim.los.LosTable", _Los)
        games = [_jgame(HBK, a, three[0])]                                    # (a): one game
        games += [_jgame(HBK, c, rl) for rl in three[:2]] + [_jgame(HBK, c, three[2], seen=3)]  # (c): 2 of 3
        sim = {DOWNTOWN: {HBK: {"measured": {"south": {f"{b[0]},{b[1]}": [5, 10],
                                                       f"{a[0]},{a[1]}": [0, 10]}}}}}
        jobs = psh.java_plan(games, sim, DOWNTOWN)
        south = {tuple(j[1]) for j in jobs if tuple(j[2]) in {tuple(x) for x in other}}
        assert {(tuple(j[1]), tuple(j[2]), j[3]) for j in jobs if tuple(j[1]) == a} == \
            {(a, rl, 1) for rl in three[1:]}
        assert {(tuple(j[2]), j[3]) for j in jobs if tuple(j[1]) == b} == {(rl, 1) for rl in three}
        assert {(tuple(j[2]), j[3]) for j in jobs if tuple(j[1]) == c} == {(rl, 2) for rl in three}
        assert south == {a, b, c}
        done = games + [_jgame(HBK, j[1], j[2], seed=j[3]) for j in jobs]
        assert psh.java_plan(done, sim, DOWNTOWN) == []                       # (a) and (b): 3 of 3 parked

    def test_plan_repeats_a_start_within_one_game_below_six_games(self, monkeypatch):
        """(c) beyond three games: a start at 3 of 4 (cut, one game from not)
        gets the rest of the next seed's hexes; at 3 of 6 it is settled."""
        from tools.analysis import princess_start_hexes as psh
        board, w, h = psh.load_board(DOWNTOWN)
        z = {lab: (zone, other) for lab, zone, other in psh.zone_pairs(board, w, h, HBK)}
        zone, other = z["south"]
        three = [tuple(x) for x in psh.spread(other, 3)]
        side = set(z["west"][0]) | set(z["east"][0])
        d = next(hx for hx in zone if hx not in side)
        monkeypatch.setattr("megamek_gym.sim.los.LosTable", _Los)
        games = [_jgame(HBK, d, rl) for rl in three[:2]] + [_jgame(HBK, d, three[2], seen=3)]
        games.append(_jgame(HBK, d, three[0], seed=2))                       # 3 of 4: the old rule stopped here
        assert psh.java_evidence(games, DOWNTOWN)[HBK]["south"][f"{d[0]},{d[1]}"] == [3, 4]
        jobs = psh.java_plan(games, {}, DOWNTOWN)
        assert {(tuple(j[1]), tuple(j[2]), j[3]) for j in jobs} == {(d, rl, 2) for rl in three[1:]}
        done = games + [_jgame(HBK, d, rl, seed=2, seen=3) for rl in three[1:]]    # 3 of 6
        assert psh.java_plan(done, {}, DOWNTOWN) == []

    def test_excluded_from_java(self):
        from tools.analysis.princess_start_hexes import excluded_from_java
        java = {DOWNTOWN: {HBK: {"south": {"9,15": [2, 3], "3,16": [1, 3], "10,15": [4, 6], "1,1": [3, 6]},
                                 "north": {"1,1": [2, 2]}}}}
        assert excluded_from_java(java) == {DOWNTOWN: {HBK: {"south": [[9, 15], [10, 15]], "north": []}}}


class TestDropPassiveStarts:
    def test_keeps_order_and_drops_listed(self):
        zone = [(8, 16), (9, 15), (10, 15), (3, 16)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK], "south") == [(8, 16), (3, 16)]

    def test_per_strip(self, synth):
        """A corner hex belongs to two strips and is judged per strip."""
        north = [(1, 1), (5, 0)]
        west = [(1, 1), (0, 16)]
        assert deploy.drop_passive_starts(north, DOWNTOWN, [URBIE], "north") == [(5, 0)]
        assert deploy.drop_passive_starts(west, DOWNTOWN, [URBIE], "west") == [(1, 1)]
        assert deploy.drop_passive_starts(north, DOWNTOWN, [URBIE], "south") == north

    def test_never_empties_a_zone(self):
        zone = [(9, 15), (10, 15)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK], "south") == zone

    def test_union_over_opponents(self, synth):
        zone = [(3, 16), (4, 15), (15, 9)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK, URBIE], "south") == [(4, 15), (15, 9)]


class TestBaseZones:
    @pytest.mark.parametrize("axis", ["ns", "ew"])
    def test_env_zones_are_the_base_zones_on_an_open_board(self, axis):
        env = _env(HBK, WOODLAND, deploy_axis=axis)
        a, b = deploy.base_zones(env._game.board, env.board_width, env.board_height, axis)
        assert (a, b) == (env._zone_a, env._zone_b)
        assert env._opp_zone_a == env._zone_a and env._opp_zone_b == env._zone_b


class TestEnvZones:
    def test_default_cuts_the_cul_de_sac_starts(self):
        env = _env(HBK, DOWNTOWN)
        assert CUL_DE_SAC <= set(env._zone_b)                  # the RL-side list is untouched
        assert set(env._opp_zone_b) == set(env._zone_b) - CUL_DE_SAC
        assert set(env._opp_zone_a) == set(env._zone_a) - EXCLUDED_DOWNTOWN[HBK]["north"]
        for seed in range(60):
            env.reset(seed=seed)
            assert env._game.deploy_hexes[1] not in CUL_DE_SAC

    def test_switch_restores_the_old_zone(self):
        env = _env(HBK, DOWNTOWN, exclude_passive_opponent_starts=False)
        assert env._opp_zone_b == env._zone_b and CUL_DE_SAC <= set(env._opp_zone_b)
        seen = set()
        for seed in range(200):
            env.reset(seed=seed)
            seen.add(env._game.deploy_hexes[1])
        assert seen & CUL_DE_SAC

    def test_rl_start_is_the_same_draw_with_and_without(self):
        on, off = _env(HBK, DOWNTOWN), _env(HBK, DOWNTOWN, exclude_passive_opponent_starts=False)
        for seed in range(30):
            on.reset(seed=seed)
            off.reset(seed=seed)
            assert on._game.deploy_hexes[0] == off._game.deploy_hexes[0]

    def test_urbanmech_zone_loses_the_corner_and_the_cul_de_sac(self):
        """22 -> 15 south starts (before P6: the corner only, 21)."""
        env = _env(URBIE, DOWNTOWN)
        assert set(env._zone_a) - set(env._opp_zone_a) == EXCLUDED_DOWNTOWN[URBIE]["north"]
        assert SW_CORNER in env._zone_b and len(env._zone_b) == 22
        assert env._opp_zone_b == [h for h in env._zone_b if h not in EXCLUDED_DOWNTOWN[URBIE]["south"]]
        assert len(env._opp_zone_b) == 15
        for seed in range(60):
            env.reset(seed=seed)
            assert env._game.deploy_hexes[1] not in EXCLUDED_DOWNTOWN[URBIE]["south"]

    def test_sw_corner_is_out_of_reach_for_heavier_rl_units(self):
        """The corner is in a zone only when every unit of the game can leave it
        (``connected_deploy_hexes``): with a Hunchback (or Trebuchet, Preta,
        Locust) on the RL side it was never a start; the rest of the UrbanMech
        opponent's list applies."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = MegaMekSimEnv(config=MegaMekConfig(rl_unit=HBK, opponent_unit=URBIE, board=DOWNTOWN,
                                                     megamek_dir="../megamek", randomize_start=True,
                                                     max_bv_ratio=0))
        assert SW_CORNER not in env._zone_b
        assert set(env._zone_b) - set(env._opp_zone_b) == EXCLUDED_DOWNTOWN[URBIE]["south"] - {SW_CORNER}

    def test_filter_is_keyed_by_the_opponent_unit(self):
        """Asymmetric pairing: a Trebuchet RL unit against a Preta has the
        Preta's cut; a Preta against a Trebuchet the Trebuchet's."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = MegaMekSimEnv(config=MegaMekConfig(rl_unit=TRB, opponent_unit=PRETA, board=DOWNTOWN,
                                                   megamek_dir="../megamek", randomize_start=True,
                                                   max_bv_ratio=0))
            b = MegaMekSimEnv(config=MegaMekConfig(rl_unit=PRETA, opponent_unit=TRB, board=DOWNTOWN,
                                                   megamek_dir="../megamek", randomize_start=True,
                                                   max_bv_ratio=0))
        assert set(a._zone_b) - set(a._opp_zone_b) == EXCLUDED_DOWNTOWN[PRETA]["south"]
        assert set(b._zone_b) - set(b._opp_zone_b) == EXCLUDED_DOWNTOWN[TRB]["south"]

    def test_swapped_sides_use_the_north_list(self, synth):
        """The opponent drawn on the north strip is filtered with the north list."""
        env = _env(URBIE, DOWNTOWN, swap_start_sides=True)
        assert set(env._zone_a) - set(env._opp_zone_a) == {(1, 1)}
        assert env._opp_zone_b == env._zone_b                  # south list of the synthetic table: empty
        north = 0
        for seed in range(80):
            env.reset(seed=seed)
            assert env._game.deploy_hexes[1] != (1, 1)
            north += env._game.deploy_hexes[1][1] < 2
        assert 0 < north < 80

    def test_east_west_axis_uses_the_west_and_east_lists(self, synth):
        env = _env(URBIE, DOWNTOWN, deploy_axis="ew", swap_start_sides=True)
        assert set(env._zone_a) - set(env._opp_zone_a) == {(0, 16)}       # west list
        assert (1, 1) in env._opp_zone_a                                  # north-only cut: kept
        env = _env(HBK, DOWNTOWN, deploy_axis="ew")
        assert set(env._zone_b) - set(env._opp_zone_b) == {(15, 9)}       # east list

    def test_open_board_deployments_unchanged(self):
        on, off = _env(HBK, WOODLAND), _env(HBK, WOODLAND, exclude_passive_opponent_starts=False)
        for seed in range(30):
            on.reset(seed=seed)
            off.reset(seed=seed)
            assert on._game.deploy_hexes == off._game.deploy_hexes

    def test_missing_board_means_no_filter(self, monkeypatch):
        monkeypatch.setattr(deploy, "_passive_table", lambda: {})
        env = _env(HBK, DOWNTOWN)
        assert env._opp_zone_b == env._zone_b

    def test_config_default_and_roundtrip(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = MegaMekConfig()
            assert cfg.exclude_passive_opponent_starts is True
            cfg.exclude_passive_opponent_starts = False
            cfg.save(tmp_path / "c.yaml")
            assert MegaMekConfig.load(tmp_path / "c.yaml").exclude_passive_opponent_starts is False


class TestSavedConfigs:
    def test_old_checkpoint_config_loads_off(self):
        """A config saved before the key existed trained on the old zones."""
        import dataclasses
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = dataclasses.asdict(MegaMekConfig(board=DOWNTOWN, randomize_start=True))
            del d["exclude_passive_opponent_starts"]
            d["critic_obs_size"] = 7                                  # unknown keys dropped
            assert MegaMekConfig.from_saved(d).exclude_passive_opponent_starts is False
            d["exclude_passive_opponent_starts"] = True
            assert MegaMekConfig.from_saved(d).exclude_passive_opponent_starts is True

    def test_hand_written_yaml_gets_the_default(self, tmp_path):
        (tmp_path / "c.yaml").write_text(f"board: '{DOWNTOWN}'\nrandomize_start: true\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert MegaMekConfig.load(tmp_path / "c.yaml").exclude_passive_opponent_starts is True


class TestZoneRecords:
    def test_summary_names_flag_sizes_and_cut(self):
        env = _env(HBK, DOWNTOWN)
        z = env.deploy_zone_summary()
        assert z["exclude_passive_opponent_starts"] is True and z["axis"] == "ns"
        assert z["opp_zone_sizes"]["south"] == z["rl_zone_sizes"]["south"] - 6
        assert {tuple(h) for h in z["opp_excluded"]["south"]} == CUL_DE_SAC
        off = _env(HBK, DOWNTOWN, exclude_passive_opponent_starts=False).deploy_zone_summary()
        assert off["opp_excluded"] == {"north": [], "south": []} and off["hash"] != z["hash"]
        json.dumps(z)

    def test_static_summary_equals_the_env_one(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = MegaMekConfig(rl_unit=HBK, opponent_unit=HBK, board=DOWNTOWN,
                                megamek_dir="../megamek", randomize_start=True)
        assert MegaMekSimEnv.zone_summary_for_config(cfg) == {DOWNTOWN: _env(HBK, DOWNTOWN).deploy_zone_summary()}
        cfg.randomize_start = False
        assert MegaMekSimEnv.zone_summary_for_config(cfg) is None

    def test_survey_table_marks_changed_and_mixed_zones(self):
        sys.path.insert(0, str(REPO / "tools" / "analysis"))
        import survey_table
        z_on = _env(HBK, DOWNTOWN).deploy_zone_summary()
        z_wood = _env(HBK, WOODLAND).deploy_zone_summary()
        assert survey_table.zones_tag({"deploy_zones": z_wood}) == "old"
        assert survey_table.zones_tag({"deploy_zones": z_on}).startswith("cut11-")   # north 5 + south 6
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        assert survey_table.zones_tag({"git": {"megamek_gym": {"commit": head}}}) == "44d9392"
        old = "cc0c0bdbc630eb144afcf1dd0faf6253bcb350dc"            # a survey-era commit
        if survey_table._has_first_filter(old) is not None:
            assert survey_table.zones_tag({"git": {"megamek_gym": {"commit": old}}}) == "old"
        ev = lambda tag: (1, 50.0, 1, 1, 0, 10.0, tag)
        assert survey_table.zones_marker({"evs": [ev("old"), ev("old")]}) == ""
        assert survey_table.zones_marker({"evs": [ev("old"), ev("cut6-x")]}) == "‡"
        assert survey_table.zones_marker({"evs": [ev("cut6-x")]}) == "†"
        assert survey_table.zones_marker({"evs": [ev("44d9392")]}) == "§"


class TestMeasurement:
    """The tool's game: Princess against a unit that stands still."""

    def test_passive_start_never_gets_line_of_sight(self):
        from tools.analysis.princess_start_hexes import load_board, play
        board, _, _ = load_board(DOWNTOWN)
        g = play(board, HBK, (12, 15), (8, 0), max_rounds=40, seed=1)
        assert g["first_los"] is None and g["rounds"] >= 40 and g["outcome"] == "DRAW"
        # (9, 12) since T-880 (Java's deployment facings and initiative roll:
        # other dice); (10, 13) from the MoveToContact port (2026-11-28): she
        # keeps moving inside the pocket; (9, 12) or (10, 12) before
        assert tuple(g["opp_end"]) == (9, 12)

    def test_normal_start_comes_into_sight(self):
        from tools.analysis.princess_start_hexes import load_board, play
        board, _, _ = load_board(DOWNTOWN)
        g = play(board, HBK, (3, 16), (8, 0), max_rounds=40, seed=1)
        # round 15 since T-880 (Java's deployment facings and initiative
        # roll); within 12 before
        assert g["first_los"] == 15

    def test_spread_and_strips(self):
        from tools.analysis.princess_start_hexes import load_board, spread, zone_pairs
        assert spread(list(range(10)), 4) == [0, 3, 6, 9] and spread([1, 2], 6) == [1, 2]
        board, w, h = load_board(DOWNTOWN)
        pairs = zone_pairs(board, w, h, HBK)
        assert [p[0] for p in pairs] == ["north", "south", "west", "east"]
        south = next(p for p in pairs if p[0] == "south")
        assert len(south[1]) == 19 and len(south[2]) == 18     # the sealed pocket is already out

    def test_cli_measure_and_build(self, tmp_path):
        out = tmp_path / "starts"
        r = subprocess.run([sys.executable, "tools/analysis/princess_start_hexes.py", "measure",
                            "--out", str(out), "--units", "Jenner", "--boards", "Downtown",
                            "-k", "2", "--max-rounds", "12", "--workers", "1"],
                           cwd=REPO, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        from tools.analysis.princess_start_hexes import sim_commit
        raw = json.loads(next(out.glob("*.json")).read_text())
        assert raw["rep0"] == 0 and raw["sim_commit"] == sim_commit()
        r = subprocess.run([sys.executable, "tools/analysis/princess_start_hexes.py", "build", str(out),
                            "--json", str(tmp_path / "t.json")],
                           cwd=REPO, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        table = json.loads((tmp_path / "t.json").read_text())
        cell = table["sim"][DOWNTOWN]["Jenner JR7-D"]
        assert sum(len(m) for m in cell["measured"].values()) > 50 and cell["k"] == 2
        assert set(cell["measured"]) == {"north", "south", "west", "east"}
        assert table["java"] == {} and table["excluded"] == {}          # no Java records: nothing cut

    # one hex per test item: the two run on separate xdist workers
    @pytest.mark.parametrize("unit, hx", REPRODUCE_HEXES)
    def test_data_file_reproduces_the_tool(self, unit, hx, monkeypatch):
        """Two Downtown south hexes re-measured with the file's settings (k,
        rounds, dice streams) give the stored counts exactly, on the merged sim
        with no old-rule switch (P6, docs/experiments/2026-12-16-recollect-p6-passive-starts.md).

        The file was measured before T-880: the units deployed facing each
        other, no deployment initiative rolled. That deployment is put back
        here (the counts it gives are the file's provenance); the sim's own
        deployment moves them (re-measure: TODO.md T-882)."""
        from megamek_gym.reward import hex_bearing
        from megamek_gym.sim import game as game_mod

        def facing_each_other(width, height, rl_hex, opp_hexes, rl_deploys_first, princess=True):
            rl = round(hex_bearing(*rl_hex, *opp_hexes[0]) / 60) % 6
            return rl, [round(hex_bearing(*h, *rl_hex) / 60) % 6 for h in opp_hexes]

        monkeypatch.setattr(game_mod, "deployment_facings", facing_each_other)
        monkeypatch.setattr(game_mod.Game, "_roll_deployment_initiative", lambda self: False)
        from tools.analysis.princess_start_hexes import hex_stats, load_board, measure_hex, zone_pairs
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        board, w, h = load_board(DOWNTOWN)
        _, zone, other = next(p for p in zone_pairs(board, w, h, unit) if p[0] == "south")
        assert hx in zone
        games = measure_hex(board, unit, hx, other, data["k"][0], data["max_rounds"][0],
                            data["reps"][DOWNTOWN][unit])
        assert hex_stats({"games": games}) == data["measured"][DOWNTOWN][unit]["south"][f"{hx[0]},{hx[1]}"], hx


def _cell(rep0=0, reps=1, commit="a" * 40, hexes=("1,0", "2,0"), board=DOWNTOWN, unit=HBK, quiet=True):
    game = {"first_los": None if quiet else 3, "opp_end": [9, 12]}
    return {"board": board, "unit": unit, "k": 2, "max_rounds": 12, "reps": reps, "rep0": rep0,
            "sim_commit": commit, "seconds": 1.0,
            "strips": {"south": {h: {"hex": [int(c) for c in h.split(",")], "games": [dict(game)] * reps}
                                 for h in hexes}}}


class TestMerge:
    """`merge` adds a later --rep0 run only when it follows on exactly; all or nothing."""

    def _dirs(self, tmp_path, base_cells, extra_cells):
        out, extra = tmp_path / "out", tmp_path / "extra"
        for d, cells in ((out, base_cells), (extra, extra_cells)):
            d.mkdir()
            for name, cell in cells.items():
                if cell is not None:
                    (d / name).write_text(json.dumps(cell))
        return out, extra

    def _merge(self, out, extra, *flags):
        from tools.analysis.princess_start_hexes import main
        return main(["merge", str(out), str(extra), *flags])

    def test_merges_same_commit(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell()}, {"c.json": _cell(rep0=1, reps=2, quiet=False)})
        assert self._merge(out, extra) == 0
        cell = json.loads((out / "c.json").read_text())
        assert cell["reps"] == 3 and cell["rep0"] == 0 and cell["sim_commit"] == "a" * 40
        assert [len(v["games"]) for v in cell["strips"]["south"].values()] == [3, 3]
        assert not list(out.glob("*.merge-tmp"))

    def test_different_commits_refused(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell()}, {"c.json": _cell(rep0=1, commit="b" * 40)})
        before = (out / "c.json").read_text()
        assert self._merge(out, extra) == 1
        assert self._merge(out, extra, "--allow-unknown-commit") == 1     # known commits must agree
        assert (out / "c.json").read_text() == before

    @pytest.mark.parametrize("base_commit, extra_commit", [
        (None, "a" * 40), ("a" * 40, None), ("a" * 40, "a" * 40 + "+dirty"), (None, None)])
    def test_unknown_or_dirty_commit_needs_the_flag(self, tmp_path, base_commit, extra_commit):
        base = _cell(commit=base_commit)
        if base_commit is None:
            del base["sim_commit"]                       # a cell written before the field existed
        out, extra = self._dirs(tmp_path, {"c.json": base}, {"c.json": _cell(rep0=1, commit=extra_commit)})
        before = (out / "c.json").read_text()
        assert self._merge(out, extra) == 1
        assert (out / "c.json").read_text() == before
        assert self._merge(out, extra, "--allow-unknown-commit") == 0
        cell = json.loads((out / "c.json").read_text())
        assert cell["reps"] == 2 and cell["sim_commit"] is None
        assert cell["sim_commit_unverified"] == [base_commit, extra_commit]

    def test_hex_set_must_match(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell()}, {"c.json": _cell(rep0=1, hexes=("1,0",))})
        assert self._merge(out, extra) == 1
        assert json.loads((out / "c.json").read_text())["reps"] == 1

    def test_streams_must_follow_on(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell(reps=2)}, {"c.json": _cell(rep0=1)})
        assert self._merge(out, extra) == 1

    def test_all_or_nothing(self, tmp_path):
        """One bad cell (or one without a base) and no cell is written."""
        out, extra = self._dirs(tmp_path, {"a.json": _cell(), "b.json": _cell()},
                                {"a.json": _cell(rep0=1), "b.json": _cell(rep0=1, commit="b" * 40)})
        before = {p.name: p.read_text() for p in out.glob("*.json")}
        assert self._merge(out, extra) == 1
        assert {p.name: p.read_text() for p in out.glob("*.json")} == before
        (extra / "b.json").unlink()
        (extra / "z.json").write_text(json.dumps(_cell(rep0=1)))
        assert self._merge(out, extra) == 1
        assert {p.name: p.read_text() for p in out.glob("*.json")} == before

    def test_build_refuses_java_records_without_a_commit(self, tmp_path, monkeypatch):
        """``build`` (CLI) refuses Java records that name no megamek commit
        unless ``--java-commit`` gives it; the file records the given one."""
        cells, java = tmp_path / "cells", tmp_path / "java"
        cells.mkdir()
        java.mkdir()
        (cells / "c.json").write_text(json.dumps(_cell()))
        (java / "g.json").write_text(json.dumps(_jgame(HBK, (12, 15), (8, 0))))
        cmd = [sys.executable, "tools/analysis/princess_start_hexes.py", "build", str(cells),
               "--java", str(java), "--json", str(tmp_path / "t.json")]
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300)
        assert r.returncode == 1 and "--java-commit" in r.stderr and not (tmp_path / "t.json").exists()
        r = subprocess.run(cmd + ["--java-commit", "c" * 40], cwd=REPO, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        from tools.analysis.princess_start_hexes import main
        target = tmp_path / "passive.json"
        monkeypatch.setattr(deploy, "PASSIVE_STARTS_FILE", target)
        assert main(["build", str(cells), "--java", str(java), "--write"]) == 1 and not target.exists()
        assert main(["build", str(cells), "--java", str(java), "--java-commit", "c" * 40, "--write"]) == 0
        assert json.loads(target.read_text())["megamek_commit"] == ["c" * 40]
        named = {**_jgame(HBK, (12, 15), (8, 0)), "megamek_commit": "d" * 40}
        (java / "g.json").write_text(json.dumps(named))
        assert main(["build", str(cells), "--java", str(java), "--write"]) == 0
        assert json.loads(target.read_text())["megamek_commit"] == ["d" * 40]

    def test_build_refuses_an_unmerged_extension(self, tmp_path):
        from tools.analysis.princess_start_hexes import main, summarize
        d = tmp_path / "cells"
        d.mkdir()
        (d / "c.json").write_text(json.dumps(_cell(rep0=1)))
        with pytest.raises(ValueError, match="rep0"):
            summarize(d)
        assert main(["build", str(d)]) == 1
        (d / "c.json").write_text(json.dumps(_cell()))
        assert summarize(d)[DOWNTOWN][HBK]["reps"] == 1

    def test_measure_records_the_commit(self):
        from tools.analysis.princess_start_hexes import sim_commit
        c = sim_commit()
        assert c is not None and len(c.split("+")[0]) == 40
