"""The batch scoreboard retrain's prepared files (D-036, docs/experiments/2026-12-18-batch-retrain.md).

configs/batch_retrain_1218/ and configs/queue_batch_retrain_1218*.yaml are what
tools/analysis/batch_retrain_configs.py writes for the choices named in the queue header; every config loads without a
warning, carries the decided recipe, and differs from its cell's last scoreboard config only by the recipe keys, the
two open switches, the seed, the run name and the retired keys; the queue covers every standing scoreboard cell once
per seed with evals chained; each switch value writes the keys it names and nothing else. With ``--d038`` the first
file also holds D-038's two runs: the retrain's UrbanMech Woodland configs with ``unit_state_channels`` on and a run
name ``survey_table.py --suffix br1218`` does not read, right after the retrain's own two.
"""

from __future__ import annotations

import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import yaml

from megamek_gym.config import RETIRED_KEYS, MegaMekConfig

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "analysis" / "batch_retrain_configs.py"
sys.path.insert(0, str(TOOL.parent))

import batch_retrain_configs as br  # noqa: E402

#: the recipe, written out here rather than read from the tool (STATE.md "Retrain recipe", DECISIONS.md)
RECIPE = {
    "total_timesteps": 3_000_000, "ent_coef_end": 0.005, "enemy_reach_channels": True,
    "known_reply_channels": True, "known_reply_fill": "zero", "obs_divided_java": True,
    "water_cover_channel": True, "auto_wake_pilot": False, "exclude_passive_opponent_starts": True,
    "cover_requires_los": True,
}
PENALTY = {"none": {"no_contact_cost": 0.0, "no_contact_grace": 0, "contact_counter_channel": False},
           "nc": {"no_contact_cost": 0.1, "no_contact_grace": 0, "contact_counter_channel": False},
           "grace": {"no_contact_cost": 0.1, "no_contact_grace": 2, "contact_counter_channel": True}}
PLANES = {"none": (False, False), "us": (True, False), "dm": (False, True), "both": (True, True)}
UNITS = ("locust", "jenner", "preta", "treb", "hbk", "urbie")
BOARDS = ("woodland", "desert", "grass", "grassew", "bf2", "downtown")


def _is_d038(r: dict) -> bool:
    return r["config"].startswith(br.D038_DIR + "/")


def _queue_runs(d038: bool = False) -> list[dict]:
    """The retrain's runs (or, with ``d038``, D-038's) of every queue file on disk."""
    runs = []
    for q in sorted((ROOT / "configs").glob("queue_batch_retrain_1218*.yaml")):
        runs += [r for r in yaml.safe_load(q.read_text())["runs"] if _is_d038(r) == d038]
    return runs


def test_files_match_generator():
    proc = subprocess.run([sys.executable, str(TOOL), "--check"], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_queue_covers_every_cell_once():
    runs = _queue_runs()
    want = {(u, b, s) for u in UNITS for b in BOARDS for s in (9401, 9402)}
    want |= {(p, "woodland", s) for p in ("preta-hb", "hb-preta") for s in (9501, 9502, 9503)}
    seen = []
    for r in runs:
        cell, board, s = Path(r["config"]).stem.rsplit("_", 2)
        seen.append((cell, board, int(s[1:])))
        assert r["evals"]["seeds"] == [1, 2] and "after" not in r, r
    assert len(seen) == len(set(seen)) == len(want) == 78
    assert set(seen) == want
    assert len({r["name"] for r in runs + _queue_runs(d038=True)}) == len(runs) + len(_queue_runs(d038=True))
    # longest first within each file (the estimate's order; a D-038 run counts as its cell)
    for q in sorted((ROOT / "configs").glob("queue_batch_retrain_1218*.yaml")):
        cfgs = [Path(r["config"]).stem for r in yaml.safe_load(q.read_text())["runs"]]
        hours = [br.run_hours(*c.rsplit("_", 2)[:2]) for c in cfgs]
        assert hours == sorted(hours, reverse=True), q


def test_d038_runs():
    """D-038 (docs/experiments/2026-12-17-unit-state-block.md): when the header names --d038, the first file holds
    two UrbanMech Woodland runs, seeds 9401 / 9402, each the retrain's config of its seed with unit_state_channels on
    and a run name outside survey_table's br1218 column, queued right after the retrain's own two."""
    choices = br.header_choices()
    extra = _queue_runs(d038=True)
    if not choices["d038"]:
        assert extra == []
        return
    assert len(extra) == 2
    queues = sorted((ROOT / "configs").glob("queue_batch_retrain_1218*.yaml"))
    first = yaml.safe_load(queues[0].read_text())["runs"]
    names = [r["config"] for r in first]
    for seed, r in zip((9401, 9402), extra):
        assert r["config"] == f"{br.D038_DIR}/urbie_woodland_s{seed}.yaml" and r["evals"]["seeds"] == [1, 2], r
        assert r in first and "after" not in r
        ctl = br.config_path("urbie", "woodland", seed)
        assert names.index(r["config"]) > names.index(ctl)
        y = yaml.safe_load((ROOT / r["config"]).read_text())
        base = yaml.safe_load((ROOT / ctl).read_text())
        assert {k for k in set(base) | set(y) if base.get(k) != y.get(k)} == {"unit_state_channels", "exp_name"}
        assert y["unit_state_channels"] is True and y["seed"] == seed and y["total_timesteps"] == 3_000_000
        assert y["exp_name"] == "cnn-mir-urbie-woodland-br1218us"
        assert not re.match(r"cnn-mir-[a-z]+-[a-z0-9]+-br1218$", y["exp_name"])  # survey_table.load's pattern
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = MegaMekConfig.load(ROOT / r["config"])
        for k, v in PENALTY[choices["penalty"]].items():
            assert getattr(cfg, k) == v, (r, k)
    # the two directly after the retrain's own UrbanMech Woodland runs
    i = max(names.index(br.config_path("urbie", "woodland", s)) for s in (9401, 9402))
    assert names[i + 1:i + 3] == [r["config"] for r in extra]


@pytest.mark.parametrize("split", sorted(br.INBOX))
def test_d038_option_adds_two_runs(split):
    plain, with_d038 = br.parts(split), br.parts(split, d038=True)
    assert with_d038[1:] == plain[1:]
    assert [r for r in with_d038[0] if len(r) == 3] == plain[0]
    assert [r for r in with_d038[0] if len(r) > 3] == [("urbie", "woodland", 9401, "us"), ("urbie", "woodland", 9402, "us")]
    files = br.files("grace", "none", split, d038=True)
    assert set(files) - set(br.files("grace", "none", split)) == {br.d038_path(9401), br.d038_path(9402)}


def test_every_config_loads_with_the_recipe():
    choices = br.header_choices()
    runs = _queue_runs()
    assert len(runs) == 78
    for r in runs:
        path = ROOT / r["config"]
        y = yaml.safe_load(path.read_text())
        cell, board, s = path.stem.rsplit("_", 2)
        seed = int(s[1:])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = MegaMekConfig.load(path)
        for k, v in RECIPE.items():
            assert y[k] == v and getattr(cfg, k) == v, (path, k)
        for k, v in PENALTY[choices["penalty"]].items():
            assert getattr(cfg, k) == v, (path, k)
        assert (cfg.unit_state_channels, cfg.dest_move_channels) == PLANES[choices["planes"]], path
        assert cfg.seed == seed and cfg.backend == "sim" and cfg.opponent_type == "princess"
        assert cfg.max_game_rounds == 40 and cfg.randomize_start and cfg.num_envs == 38
        assert not cfg.princess_reply_channels and not cfg.predicted_reply_channels and not cfg.obs_los_rule and not cfg.board_pool
        assert cfg.ent_anneal_start == 0.0 and cfg.ent_coef == 0.05
        assert y["exp_name"] == (f"cnn-{cell}-br1218" if cell in br.ASYM else f"cnn-mir-{cell}-{board}-br1218")
        # the cell's last scoreboard config, changed only where the recipe says
        base = yaml.safe_load((ROOT / br.base_path(cell, board, seed)).read_text())
        assert base["board"] == y["board"] and base["rl_unit"] == y["rl_unit"]
        assert base["opponent_unit"] == y["opponent_unit"]
        if cell not in br.ASYM:
            assert y["rl_unit"] == y["opponent_unit"][0]
        assert y["deploy_axis"] == ("ew" if board == "grassew" else "ns")
        allowed = set(RECIPE) | set(PENALTY["grace"]) | {"unit_state_channels", "dest_move_channels",
                                                          "seed", "exp_name"}
        delta = {k for k in set(base) | set(y) if base.get(k) != y.get(k)}
        assert delta - set(RETIRED_KEYS) <= allowed, (path, delta - allowed)
        assert not set(RETIRED_KEYS) & set(y)


@pytest.mark.parametrize("penalty", sorted(br.PENALTY))
@pytest.mark.parametrize("planes", sorted(br.PLANES))
def test_switches_write_their_keys(penalty, planes):
    """Each switch value, on every config: the recipe unchanged, the penalty / plane keys as named."""
    for cell, board, seed in br.cells():
        y = br.config(cell, board, seed, penalty, planes)
        cfg = MegaMekConfig.from_dict(y)
        for k, v in RECIPE.items():
            assert getattr(cfg, k) == v
        for k, v in PENALTY[penalty].items():
            assert getattr(cfg, k) == v
        assert (cfg.unit_state_channels, cfg.dest_move_channels) == PLANES[planes]


@pytest.mark.parametrize("split", sorted(br.INBOX))
def test_splits_partition_the_runs(split):
    parts = br.parts(split)
    flat = [r for p in parts for r in p]
    assert sorted(flat) == sorted(br.cells()) and len(flat) == len(set(flat))
    assert len(parts) == len(br.queue_paths(split))
    if split == "board":
        assert all(not b.startswith("grass") for _, b, _ in parts[0])
    if split == "ew":
        assert {b for _, b, _ in parts[1]} == {"grassew"}
    if split == "seed":
        assert all(s in (9401, 9501) for _, _, s in parts[0])
