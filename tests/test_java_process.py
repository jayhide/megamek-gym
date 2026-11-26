"""JavaProcess helpers that need no JVM: the bridge's cross-validation dump switches."""
import pytest

from megamek_gym.java_process import RL_DEBUG_FLAGS, rl_debug_options


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("MEGAMEK_RL_DEBUG", raising=False)
    assert rl_debug_options() == []


def test_names_from_the_environment(monkeypatch):
    monkeypatch.setenv("MEGAMEK_RL_DEBUG", "melee, physk")
    assert rl_debug_options() == ["-Drl.debug.physk=true", "-Drl.debug.melee=true"]
    assert rl_debug_options(",".join(RL_DEBUG_FLAGS)) == [
        f"-Drl.debug.{n}=true" for n in RL_DEBUG_FLAGS]


def test_unknown_name_is_an_error():
    with pytest.raises(ValueError):
        rl_debug_options("heat,moves")
