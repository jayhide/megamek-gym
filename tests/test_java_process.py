"""JavaProcess helpers that need no JVM: the bridge's cross-validation dump switches,
the fixed-coordinate launcher arguments."""
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.java_process import (
    _JVM_OPTIONS, RL_DEBUG_ALWAYS_ON, RL_DEBUG_FLAGS, opponent_fixed_coord_args, rl_debug_options)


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


def test_opponent_fixed_coord_args():
    """A config without fixed opponent coordinates normalises them to ``[None]``;
    the launcher sends -1 for it (it used to index the ``None`` and crash)."""
    assert opponent_fixed_coord_args(MegaMekConfig().opponent_fixed_coords) == ("-1", "-1")
    assert opponent_fixed_coord_args(None) == ("-1", "-1")
    assert opponent_fixed_coord_args((8, 14)) == ("8", "14")
    assert opponent_fixed_coord_args([(5, 3), (10, 12)]) == ("5,10", "3,12")
    assert opponent_fixed_coord_args([(5, 3), None]) == ("5,-1", "3,-1")
    fixed = MegaMekConfig(opponent_fixed_coords=(8, 14)).opponent_fixed_coords
    assert opponent_fixed_coord_args(fixed) == ("8", "14")


def test_auto_wake_pilot_off_by_default(monkeypatch):
    """The bridge's ``autoWakePilot`` is off unless asked for (user decision
    2026-12-16, follow Java; T-361): in the config, the launcher and the parity
    gate's Java lane, which passes a cell's ``java_auto_wake_pilot``."""
    import inspect
    import sys
    from pathlib import Path

    from megamek_gym import java_process
    assert MegaMekConfig().auto_wake_pilot is False
    assert inspect.signature(java_process.JavaProcess).parameters["auto_wake_pilot"].default is False

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))
    import outcome_parity as op
    seen = []

    class Fake:
        def __init__(self, **kw):
            seen.append(kw["auto_wake_pilot"])

        def start(self):
            raise RuntimeError("no JVM in a unit test")

    monkeypatch.setattr(java_process, "JavaProcess", Fake)
    cell = {"arm": "princess", "rl_unit": "Trebuchet TBT-5S", "opp_unit": "Trebuchet TBT-5S",
            "board": "Map Set 6/16x17 Woodland", "max_rounds": 5, "rl_start": [8, 1], "opp_start": [8, 16]}
    for c in (cell, dict(cell, java_auto_wake_pilot=True)):
        with pytest.raises(RuntimeError, match="no JVM"):
            op.JavaLane(c, "../megamek", 1)._start()
    assert seen == [False, True]
