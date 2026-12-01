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


class TestGcTuning:
    """`tune_gc`: the cyclic GC of a sim process (freeze + young threshold)."""

    @pytest.fixture
    def gc_state(self):
        import gc
        before = gc.get_threshold()
        # start from CPython's defaults: a test earlier in the same process
        # (tests/test_melee_variants.py::test_cli runs the tool's main, which
        # tunes the GC) may have frozen and raised the threshold already
        gc.unfreeze()
        gc.set_threshold(700, *before[1:])
        yield gc
        gc.set_threshold(*before)
        gc.unfreeze()

    def test_default_on_and_the_switch(self):
        assert resources.gc_tuning_enabled(env={})
        assert resources.gc_tuning_enabled(env={"MEGAMEK_GC_TUNING": "1"})
        for off in ("0", "false", "OFF", " no "):
            assert not resources.gc_tuning_enabled(env={"MEGAMEK_GC_TUNING": off})

    def test_tune_freezes_and_raises_the_young_threshold(self, gc_state):
        gc = gc_state
        g1, g2 = gc.get_threshold()[1:]
        assert gc.get_freeze_count() == 0
        assert resources.tune_gc(env={}) is True
        assert gc.get_freeze_count() > 0
        assert gc.get_threshold() == (resources.GC_GEN0_THRESHOLD, g1, g2)
        assert gc.isenabled()

    def test_switched_off_touches_nothing(self, gc_state):
        gc = gc_state
        before = gc.get_threshold()
        assert resources.tune_gc(env={"MEGAMEK_GC_TUNING": "0"}) is False
        assert gc.get_threshold() == before and gc.get_freeze_count() == 0

    def test_garbage_cycles_are_still_collected(self, gc_state):
        import weakref
        gc = gc_state
        resources.tune_gc(env={})

        class Node:
            pass
        a, b = Node(), Node()
        a.other, b.other = b, a
        ref = weakref.ref(a)
        del a, b
        gc.collect()
        assert ref() is None

    @pytest.mark.parametrize("switch,tuned", [(None, True), ("0", False)])
    def test_env_wrapper_tunes_once_after_the_first_episode(self, gc_state, monkeypatch,
                                                            switch, tuned):
        import gymnasium as gym
        gc = gc_state
        if switch is None:
            monkeypatch.delenv(resources.GC_ENV_VAR, raising=False)
        else:
            monkeypatch.setenv(resources.GC_ENV_VAR, switch)
        calls = []
        real = resources.tune_gc
        monkeypatch.setattr(resources, "tune_gc", lambda *a, **k: calls.append(real(*a, **k)))

        class Three(gym.Env):
            observation_space = gym.spaces.Discrete(2)
            action_space = gym.spaces.Discrete(2)

            def reset(self, seed=None, options=None):
                self.t = 0
                return 0, {}

            def step(self, action):
                self.t += 1
                return 0, 1.0, self.t == 3, False, {"t": self.t}

        inner = Three()
        env = resources.gc_tune_after_first_episode(inner)
        assert env.unwrapped is inner
        before = gc.get_threshold()
        env.reset()
        assert env.step(0) == (0, 1.0, False, False, {"t": 1})
        env.step(0)
        assert calls == [] and gc.get_freeze_count() == 0
        assert env.step(0) == (0, 1.0, True, False, {"t": 3})
        assert calls == [tuned]
        assert (gc.get_freeze_count() > 0) is tuned
        assert (gc.get_threshold() != before) is tuned
        env.reset()
        for _ in range(3):
            env.step(0)
        assert calls == [tuned]          # once per process, not per episode

    def test_trainer_env_thunk_wraps_the_sim_env(self, gc_state):
        import train_ppo
        from megamek_gym.config import MegaMekConfig
        env = train_ppo.make_env(0, MegaMekConfig())()
        try:
            names = []
            e = env
            while e is not e.unwrapped:
                names.append(type(e).__name__)
                e = e.env
            assert "GcTuneAfterFirstEpisode" in names
        finally:
            env.close()
