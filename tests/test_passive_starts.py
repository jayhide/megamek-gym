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
# (9,12) / (10,12) cul-de-sac (docs/experiments/2026-11-16-downtown-draw-cause.md)
CUL_DE_SAC = {(9, 15), (10, 15), (11, 16), (12, 15), (12, 16), (13, 16)}
SW_POCKET = {(0, 16), (1, 15), (1, 16)}


def _env(unit, board, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = MegaMekConfig(rl_unit=unit, opponent_unit=unit, board=board,
                            megamek_dir="../megamek", randomize_start=True, **kw)
        return MegaMekSimEnv(config=cfg)


class TestData:
    def test_file_names_its_criterion(self):
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert "line of sight" in data["criterion"] and data["tool"].endswith("princess_start_hexes.py")
        assert DOWNTOWN in data["boards"] and WOODLAND in data["boards"]

    def test_known_downtown_groups_are_measured_passive(self):
        assert CUL_DE_SAC <= deploy.passive_opponent_starts(DOWNTOWN, HBK)
        assert SW_POCKET <= deploy.passive_opponent_starts(DOWNTOWN, URBIE)

    def test_woodland_has_none(self):
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert all(not hexes for hexes in data["boards"][WOODLAND].values())

    def test_every_listed_hex_is_a_deployment_hex(self):
        from tools.analysis.princess_start_hexes import load_board
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        for board_name, units in data["boards"].items():
            board, w, h = load_board(board_name)
            strips = set()
            for axis in ("ns", "ew"):
                a, b = deploy.base_zones(board, w, h, axis)
                strips |= set(a) | set(b)
            for unit, hexes in units.items():
                assert {tuple(x) for x in hexes} <= strips, (board_name, unit)

    def test_unmeasured_board_or_unit_has_none(self):
        assert deploy.passive_opponent_starts("no such board", HBK) == frozenset()
        assert deploy.passive_opponent_starts(DOWNTOWN, "no such unit") == frozenset()


class TestDropPassiveStarts:
    def test_keeps_order_and_drops_listed(self):
        zone = [(8, 16), (9, 15), (10, 15), (3, 16)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK]) == [(8, 16), (3, 16)]

    def test_never_empties_a_zone(self):
        zone = [(9, 15), (10, 15)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK]) == zone

    def test_union_over_opponents(self):
        zone = [(0, 16), (9, 15), (3, 16), (4, 15)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK, URBIE]) == [(3, 16), (4, 15)]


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
        assert not (set(env._opp_zone_b) & CUL_DE_SAC)
        assert set(env._opp_zone_b) == set(env._zone_b) - deploy.passive_opponent_starts(DOWNTOWN, HBK)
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

    def test_urbanmech_pocket_no_longer_an_opponent_start(self):
        env = _env(URBIE, DOWNTOWN)
        assert SW_POCKET <= set(env._zone_b) and not (set(env._opp_zone_b) & SW_POCKET)

    def test_swapped_sides_use_the_filtered_north_zone(self):
        env = _env(HBK, DOWNTOWN, swap_start_sides=True)
        passive = deploy.passive_opponent_starts(DOWNTOWN, HBK)
        assert set(env._opp_zone_a) == set(env._zone_a) - passive
        for seed in range(80):
            env.reset(seed=seed)
            assert env._game.deploy_hexes[1] not in passive

    def test_open_board_deployments_unchanged(self):
        on, off = _env(HBK, WOODLAND), _env(HBK, WOODLAND, exclude_passive_opponent_starts=False)
        for seed in range(30):
            on.reset(seed=seed)
            off.reset(seed=seed)
            assert on._game.deploy_hexes == off._game.deploy_hexes

    def test_config_default_and_roundtrip(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = MegaMekConfig()
            assert cfg.exclude_passive_opponent_starts is True
            cfg.exclude_passive_opponent_starts = False
            cfg.save(tmp_path / "c.yaml")
            assert MegaMekConfig.load(tmp_path / "c.yaml").exclude_passive_opponent_starts is False


class TestMeasurement:
    """The tool's game: Princess against a unit that stands still."""

    def test_passive_start_never_gets_line_of_sight(self):
        from tools.analysis.princess_start_hexes import load_board, play
        board, _, _ = load_board(DOWNTOWN)
        g = play(board, HBK, (12, 15), (8, 0), max_rounds=40, seed=1)
        assert g["first_los"] is None and g["rounds"] >= 40 and g["outcome"] == "DRAW"
        assert tuple(g["opp_end"]) in {(9, 12), (10, 12)}

    def test_normal_start_comes_into_sight(self):
        from tools.analysis.princess_start_hexes import load_board, play
        board, _, _ = load_board(DOWNTOWN)
        g = play(board, HBK, (3, 16), (8, 0), max_rounds=40, seed=1)
        assert g["first_los"] is not None and g["first_los"] <= 12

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
        r = subprocess.run([sys.executable, "tools/analysis/princess_start_hexes.py", "build", str(out),
                            "--json", str(tmp_path / "t.json")],
                           cwd=REPO, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        table = json.loads((tmp_path / "t.json").read_text())
        cell = table[DOWNTOWN]["Jenner JR7-D"]
        assert cell["hexes"] > 50 and cell["k"] == 2
