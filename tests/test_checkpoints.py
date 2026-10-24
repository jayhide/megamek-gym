"""Checkpoint retention (megamek_gym/checkpoints.py)."""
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
