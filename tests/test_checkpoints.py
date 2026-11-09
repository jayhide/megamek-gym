"""Checkpoint retention (megamek_gym/checkpoints.py)."""
import json
from pathlib import Path

import pytest

from megamek_gym import checkpoints


def _write(ckpt_dir, steps):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for s in steps:
        (ckpt_dir / f"step_{s}.pt").write_bytes(b"x")
    (ckpt_dir / "latest.pt").write_bytes(b"x")


def _steps(ckpt_dir):
    return [int(p.name[5:-3]) for p in checkpoints.step_checkpoints(ckpt_dir)]


class TestKeepFromEnv:
    def test_unset_means_keep_all(self):
        assert checkpoints.keep_checkpoints(env={}) == 0

    @pytest.mark.parametrize("raw,expected", [("5", 5), ("0", 0), ("-3", 0), ("many", 0)])
    def test_parsing(self, raw, expected):
        assert checkpoints.keep_checkpoints(env={checkpoints.ENV_VAR: raw}) == expected


class TestPrune:
    def test_keep_zero_deletes_nothing(self, tmp_path):
        _write(tmp_path, range(100, 1100, 100))
        assert checkpoints.prune_checkpoints(tmp_path, 0) == []
        assert len(_steps(tmp_path)) == 10

    def test_under_limit_untouched(self, tmp_path):
        _write(tmp_path, [100, 200, 300])
        assert checkpoints.prune_checkpoints(tmp_path, 5) == []
        assert _steps(tmp_path) == [100, 200, 300]

    def test_thins_older_files_keeps_newest(self, tmp_path):
        _write(tmp_path, range(100, 700, 100))        # 6 files, keep 5
        deleted = checkpoints.prune_checkpoints(tmp_path, 5)
        assert [p.name for p in deleted] == ["step_100.pt", "step_300.pt", "step_500.pt"]
        assert _steps(tmp_path) == [200, 400, 600]
        assert (tmp_path / "latest.pt").exists()

    def test_sorted_numerically_not_lexically(self, tmp_path):
        _write(tmp_path, [900, 1000, 1100, 1200])     # lexical order would put 1000 first
        checkpoints.prune_checkpoints(tmp_path, 3)
        assert 1200 in _steps(tmp_path)               # newest survives
        assert 900 not in _steps(tmp_path)

    def test_incremental_saves_stay_between_half_and_keep(self, tmp_path):
        keep = 5
        tmp_path.mkdir(exist_ok=True)
        for s in range(100, 3100, 100):                # 30 saves, pruning after each
            _write(tmp_path, [s])
            checkpoints.prune_checkpoints(tmp_path, keep)
            n = len(_steps(tmp_path))
            assert n <= keep
            assert _steps(tmp_path)[-1] == s
        assert len(_steps(tmp_path)) >= keep // 2
        kept = _steps(tmp_path)
        assert kept[0] < 3000 // 2                     # milestones spread over the run, not just the tail

    def test_missing_dir(self, tmp_path):
        assert checkpoints.prune_checkpoints(tmp_path / "nope", 3) == []


# ---------------------------------------------------------------------------
# load_checkpoint: weights_only=True for every .pt we open
# ---------------------------------------------------------------------------

class _Arbitrary:
    """Stands in for any object a hostile checkpoint could carry; the
    weights-only unpickler must refuse to rebuild it."""
    def __reduce__(self):
        return (_Arbitrary, ())


class TestLoadCheckpoint:
    def _trainer_checkpoint(self):
        """The dict train_ppo.py saves (same keys/types), on a tiny agent."""
        import dataclasses
        import torch
        from megamek_gym.agent import SpatialHierarchicalAgent
        from megamek_gym.config import MegaMekConfig

        agent = SpatialHierarchicalAgent(hidden_channels=2, hidden_size=8)
        optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
        # one step so the optimizer state (exp_avg tensors, step counters) is populated
        loss = sum(p.sum() for p in agent.parameters())
        loss.backward()
        optimizer.step()
        cfg_dict = dataclasses.asdict(MegaMekConfig(rl_fixed_coords=(3, 4)))
        cfg_dict["critic_obs_size"] = 121
        return {
            "model": agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": 4096,
            "update": 2,
            "config": cfg_dict,
            "run_name": "unit__1__20261107_000000",
            "total_games": 7, "total_wins": 3, "total_losses": 2, "total_draws": 2,
            "total_crashes": 0, "total_early_terms": 1,
            "total_moves_truncated_steps": 0, "total_moves_truncated_count": 0,
            "rolling_outcomes": [1, 0, 1, 1, 0, 0, 1],
        }

    def test_trainer_checkpoint_round_trips(self, tmp_path):
        import torch

        saved = self._trainer_checkpoint()
        path = tmp_path / "latest.pt"
        torch.save(saved, path)

        loaded = checkpoints.load_checkpoint(path)

        assert set(loaded) == set(saved)
        for key in ("global_step", "update", "run_name", "total_games", "total_wins",
                    "total_losses", "total_draws", "total_crashes", "total_early_terms",
                    "total_moves_truncated_steps", "total_moves_truncated_count",
                    "rolling_outcomes"):
            assert loaded[key] == saved[key]
        assert loaded["config"] == saved["config"]           # dataclass dict incl. tuple coords
        assert loaded["config"]["rl_fixed_coords"] == (3, 4)
        assert set(loaded["model"]) == set(saved["model"])
        for k, v in saved["model"].items():
            assert torch.equal(loaded["model"][k], v)
        assert set(loaded["optimizer"]) == {"state", "param_groups"}
        assert loaded["optimizer"]["param_groups"][0]["lr"] == 1e-3
        assert set(loaded["optimizer"]["state"]) == set(saved["optimizer"]["state"])

    def test_bc_checkpoint_round_trips(self, tmp_path):
        """train_bc.py adds a `bc` block of plain scalars/lists/dicts."""
        import torch

        saved = self._trainer_checkpoint()
        saved["bc"] = {"source_checkpoint": "runs/x/checkpoints/latest.pt", "init": "fine_tune",
                       "datasets": ["a.npz"], "best_val": {"acc": 0.5}, "label": None,
                       "args": {"epochs": 3, "train": "dest", "ids": [1, 2]}}
        path = tmp_path / "latest.pt"
        torch.save(saved, path)
        assert checkpoints.load_checkpoint(path)["bc"] == saved["bc"]

    def test_refuses_arbitrary_objects(self, tmp_path):
        import pickle
        import torch

        path = tmp_path / "evil.pt"
        torch.save({"model": {}, "payload": _Arbitrary()}, path)
        with pytest.raises(pickle.UnpicklingError):
            checkpoints.load_checkpoint(path)

    def test_refuses_pickled_callable(self, tmp_path):
        import pickle
        import torch

        path = tmp_path / "evil.pt"
        torch.save({"fn": checkpoints.keep_checkpoints}, path)   # any function by reference
        with pytest.raises(pickle.UnpicklingError):
            checkpoints.load_checkpoint(path)

    def test_map_location_passes_through(self, tmp_path):
        import torch

        path = tmp_path / "latest.pt"
        torch.save({"t": torch.zeros(2)}, path)
        loaded = checkpoints.load_checkpoint(path, map_location=torch.device("cpu"))
        assert loaded["t"].device.type == "cpu"


def test_no_bare_torch_load_outside_the_loader():
    """Every .pt read goes through checkpoints.load_checkpoint (weights_only=True):
    checkpoints come back from the rented box, and a bare torch.load on an
    older torch is a pickle load. Guards eval.py/agent.py/train_ppo.py too."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in list(root.glob("*.py")) + list((root / "megamek_gym").rglob("*.py")):
        if path.name == "checkpoints.py":
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\btorch\.load\(", line):
                offenders.append(f"{path.relative_to(root)}:{n}")
    assert offenders == [], offenders


def test_final_checkpoint_written_off_save_boundary(tmp_path):
    """train_ppo.py saves latest.pt at the end of training even when the last
    update is not a save_interval boundary (9 updates, save every 2)."""
    import subprocess
    import sys

    import torch
    import yaml

    repo = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((repo / "configs" / "docker_smoke.yaml").read_text())
    cfg["total_timesteps"] = cfg["num_envs"] * cfg["num_steps"] * 9
    cfg["save_interval"] = 2
    cfg["exp_name"] = "final-ckpt-test"
    cfg["megamek_dir"] = str(repo.parent / "megamek")   # .board lookup is relative to megamek_dir, cwd is tmp
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    proc = subprocess.run([sys.executable, str(repo / "train_ppo.py"), "--config", str(cfg_path)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    runs = list((tmp_path / "runs").glob("final-ckpt-test__*"))
    assert len(runs) == 1
    ckpt = torch.load(runs[0] / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["update"] == 9
    assert ckpt["global_step"] == cfg["total_timesteps"]
    assert (runs[0] / "checkpoints" / f"step_{cfg['total_timesteps']}.pt").exists()
    record = json.loads((runs[0] / "run.json").read_text())
    assert record["progress"]["update"] == 9
