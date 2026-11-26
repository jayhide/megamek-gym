"""JavaProcess helpers that need no JVM: the bridge's cross-validation dump switches."""
import pytest

from megamek_gym.java_process import _JVM_OPTIONS, RL_DEBUG_ALWAYS_ON, RL_DEBUG_FLAGS, rl_debug_options


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("MEGAMEK_RL_DEBUG", raising=False)
    assert rl_debug_options() == []


def test_names_from_the_environment(monkeypatch):
    monkeypatch.setenv("MEGAMEK_RL_DEBUG", "melee, physk")
    assert rl_debug_options() == ["-Drl.debug.physk=true", "-Drl.debug.melee=true"]
    assert rl_debug_options(",".join(RL_DEBUG_FLAGS)) == [
        f"-Drl.debug.{n}=true" for n in RL_DEBUG_FLAGS]


def test_unknown_name_is_an_error():
    with pytest.raises(ValueError, match="bogus"):
        rl_debug_options("heat,bogus")


def test_always_on_name_is_accepted_and_adds_nothing():
    """``moves`` is set on every JVM already; naming it is not an error and
    does not repeat the option."""
    assert RL_DEBUG_ALWAYS_ON == ("moves",)
    assert all(f"-Drl.debug.{n}=true" in _JVM_OPTIONS for n in RL_DEBUG_ALWAYS_ON)
    assert rl_debug_options("moves") == []
    assert rl_debug_options("heat,moves") == ["-Drl.debug.heat=true"]
