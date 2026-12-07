"""The smoke tests' harness without a JVM (tools/validation/smoke_test_all.py,
tests/test_smoke.py): a crash step is an error, not a game end; the pytest
wrapper passes, fails with the script's detail, or skips."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_smoke import SMOKE_TASKS, SmokeSkipped, _script_check
from tools.validation import smoke_test_all as smoke


class _FakeEnv:
    """A Java-env stand-in whose step returns the given (terminated, truncated, info)."""

    def __init__(self, megamek_dir, port, steps):
        self._steps = list(steps)
        self.unwrapped = SimpleNamespace(
            _port=port, _hierarchical=False,
            config=SimpleNamespace(megamek_dir=str(megamek_dir), rl_port=port))

    def step(self, action):
        terminated, truncated, info = self._steps.pop(0)
        return np.zeros(3), 0.0, terminated, truncated, info


ASSERTION_LINE = ('Exception in thread "Princess Turn 1 Calc Thread" '
                  "java.lang.AssertionError: LOS cache mismatch: table says CLEAR "
                  "but computed says BLOCKED")


class TestStepChecked:
    def test_crash_step_raises_with_the_java_exception(self, tmp_path):
        (tmp_path / "rl_java_16003.log").write_text(
            "INFO something\n" + ASSERTION_LINE + "\n\tat megamek.Foo\n")
        env = _FakeEnv(tmp_path, 16003, [(True, False, {"java_crash": 1, "round": 2})])
        with pytest.raises(smoke.JavaCrash, match="LOS cache mismatch") as exc:
            smoke.step_checked(env, 0)
        assert "round 2" in str(exc.value) and "port 16003" in str(exc.value)

    def test_crash_without_a_log_still_raises(self, tmp_path):
        env = _FakeEnv(tmp_path, 16004, [(True, False, {"java_crash": 1})])
        with pytest.raises(smoke.JavaCrash, match="no 'Exception in thread' line"):
            smoke.step_checked(env, 0)

    def test_normal_steps_pass_through(self, tmp_path):
        """Control: a game end that is not a crash (java_crash 0 or absent)."""
        env = _FakeEnv(tmp_path, 16005, [(False, False, {"java_crash": 0}),
                                         (True, False, {}), (False, True, {"java_crash": 0})])
        assert smoke.step_checked(env, 0)[2:4] == (False, False)
        assert smoke.step_checked(env, 0)[2:4] == (True, False)
        assert smoke.step_checked(env, 0)[2:4] == (False, True)

    def test_run_episode_and_play_out_raise_on_a_crash(self, tmp_path):
        """A crash at the end of a stand-still game is not read as terminated."""
        env = _FakeEnv(tmp_path, 16006, [(False, False, {}), (True, False, {"java_crash": 1})])
        with pytest.raises(smoke.JavaCrash):
            smoke.play_out(env, {"n_legal_moves": 1})
        env = _FakeEnv(tmp_path, 16006, [(False, False, {}), (False, True, {})])
        assert smoke.play_out(env, {"n_legal_moves": 1}) == (2, False, True)

    def test_play_out_gives_up(self, tmp_path):
        env = _FakeEnv(tmp_path, 16007, [(False, False, {})] * 3)
        assert smoke.play_out(env, {"n_legal_moves": 1}, max_steps=3) == (3, False, False)


class TestScriptCheck:
    def test_pass_fail_skip(self):
        assert _script_check(lambda d, p, v: (True, "ok"))("dir", 1) is None
        with pytest.raises(AssertionError, match="unit at \\(0, 0\\)"):
            _script_check(lambda d, p, v: (False, "unit at (0, 0)"))("dir", 1)
        with pytest.raises(SmokeSkipped, match="Insufficient"):
            _script_check(lambda d, p, v: (None, "Insufficient data"))("dir", 1)

    def test_every_script_check_is_wrapped_once(self):
        """The registry runs each of the script's checks, with the script's port offsets."""
        wrapped = {name: (fn.__name__, off) for name, (fn, off) in SMOKE_TASKS.items()}
        script = {fn.__name__[len("test_"):]: (f"_run_{fn.__name__[len('test_'):]}", off)
                  for _, fn, off in smoke.TESTS}
        assert wrapped == script
