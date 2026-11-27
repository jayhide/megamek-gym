"""Per-lane torch thread sizing and the PPO update chunk size (megamek_gym/resources.py)."""
import pytest

from megamek_gym import resources


class TestLaneTorchThreads:
    @pytest.mark.parametrize("cpus,parallel,expected", [
        (16, 1, 8),   # workstation, solo lane: half the logical CPUs
        (16, 2, 4),   # workstation, two lanes
        (32, 4, 4),   # Hetzner AX102 at 4 lanes
        (96, 8, 6),   # Hetzner AX162 at 8 lanes
        (4, 8, 1),    # never below 1
    ])
    def test_divides_half_the_cpus_among_lanes(self, cpus, parallel, expected):
        assert resources.lane_torch_threads(parallel, cpu_count=cpus) == expected

    def test_parallel_none_or_zero_means_one_lane(self):
        assert resources.lane_torch_threads(None, cpu_count=16) == 8
        assert resources.lane_torch_threads(0, cpu_count=16) == 8


class TestTorchThreads:
    def test_cpu_default_is_half_the_cpus(self):
        assert resources.torch_threads("cpu", cpu_count=16, env={}) == 8
        assert resources.torch_threads("cpu", cpu_count=1, env={}) == 1

    def test_gpu_default(self):
        assert resources.torch_threads("cuda", cpu_count=16, env={}) == 2

    def test_env_var_wins_on_cpu_and_gpu(self):
        env = {resources.ENV_VAR: "3"}
        assert resources.torch_threads("cpu", cpu_count=16, env=env) == 3
        assert resources.torch_threads("cuda", cpu_count=16, env=env) == 3

    @pytest.mark.parametrize("raw", ["", "0", "-2", "four"])
    def test_unusable_env_var_is_ignored(self, raw):
        env = {resources.ENV_VAR: raw}
        assert resources.torch_threads("cpu", cpu_count=16, env=env) == 8
        assert resources.torch_threads("cuda", cpu_count=16, env=env) == 2


class TestUpdateChunk:
    def test_defaults(self):
        assert resources.update_chunk("cpu", env={}) == 64
        assert resources.update_chunk("cuda", env={}) == 0

    def test_env_var_wins_on_cpu_and_gpu(self):
        env = {resources.CHUNK_ENV_VAR: "128"}
        assert resources.update_chunk("cpu", env=env) == 128
        assert resources.update_chunk("cuda", env=env) == 128

    def test_zero_turns_chunking_off(self):
        assert resources.update_chunk("cpu", env={resources.CHUNK_ENV_VAR: "0"}) == 0

    @pytest.mark.parametrize("raw", ["", "-1", "big"])
    def test_unusable_env_var_is_ignored(self, raw):
        env = {resources.CHUNK_ENV_VAR: raw}
        assert resources.update_chunk("cpu", env=env) == 64
        assert resources.update_chunk("cuda", env=env) == 0


class TestEvalTorchThreads:
    def test_default_is_one_thread(self):
        assert resources.eval_torch_threads(env={}) == 1

    def test_training_lane_cap_does_not_apply(self):
        assert resources.eval_torch_threads(env={resources.ENV_VAR: "4"}) == 1

    def test_env_var_wins(self):
        assert resources.eval_torch_threads(env={resources.EVAL_ENV_VAR: "3"}) == 3

    @pytest.mark.parametrize("raw", ["", "0", "-2", "many"])
    def test_unusable_env_var_is_ignored(self, raw):
        assert resources.eval_torch_threads(env={resources.EVAL_ENV_VAR: raw}) == 1
