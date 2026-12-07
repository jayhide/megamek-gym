"""`tools/validation/java_corpus.py collect` restores `outcome_parity.policy_move`.

`cmd_collect` swaps the outcome-parity module's scripted policy for its mixed
random-move policy per cell; it must hand the module its own policy back when
it returns or raises. No JVM: the lane is a stub that records the policy it
would have played with.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "tools" / "validation")]

import java_corpus as J  # noqa: E402
import outcome_parity as op  # noqa: E402


def _args(tmp_path, **kw) -> argparse.Namespace:
    base = dict(cells="all", megamek_dir=str(tmp_path), set="t", out=str(tmp_path / "out"), seeds=None,
                boards=None, lane=0, lanes=1, limit=None, port=0, raw=None)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def stub_lane(monkeypatch, tmp_path):
    seen = []

    class FakeLane:
        def __init__(self, cell, megamek_dir, port):
            self.cell = cell

        def _read(self):
            return {}

        def play(self, seed):
            seen.append(op.policy_move)
            if getattr(FakeLane, "fail", None):
                raise FakeLane.fail
            return {"outcome": "DRAW", "rounds": 1}

        def close(self):
            pass

    monkeypatch.setattr(op, "JavaLane", FakeLane)
    monkeypatch.setattr(J, "megamek_head", lambda d: "abc")
    monkeypatch.setattr(J, "megamek_branch", lambda d: "main")
    monkeypatch.setattr(J.C, "write_game", lambda *a, **k: None)
    # the unmixed cell first: the last cell played is a mixed one
    cells = [dict(tag="b", rl_unit="u", opp_unit="u", board="b", rl_start=[0, 0], opp_start=[1, 1],
                  seeds=[0], mixed=False),
             dict(tag="a", rl_unit="u", opp_unit="u", board="b", rl_start=[0, 0], opp_start=[1, 1],
                  seeds=[0, 1])]
    monkeypatch.setattr(J, "build_cells", lambda: cells)
    return FakeLane, seen


def test_policy_restored_after_collect(tmp_path, stub_lane):
    FakeLane, seen = stub_lane
    orig = op.policy_move
    assert J.cmd_collect(_args(tmp_path)) == 0
    assert op.policy_move is orig
    # mixed cell plays the mixed policy, the unmixed cell the module's own
    assert len(seen) == 3 and seen[0] is orig and seen[1] is not orig and seen[2] is seen[1]


def test_policy_restored_when_collect_raises(tmp_path, stub_lane):
    FakeLane, seen = stub_lane
    orig = op.policy_move
    FakeLane.fail = KeyboardInterrupt()   # not caught by the lane's retry loop
    with pytest.raises(KeyboardInterrupt):
        J.cmd_collect(_args(tmp_path))
    assert seen == [orig]
    seen.clear()
    with pytest.raises(KeyboardInterrupt):
        J.cmd_collect(_args(tmp_path, limit=None, lane=1, lanes=2))   # the mixed cell only
    assert len(seen) == 1 and seen[0] is not orig   # the swap happened
    assert op.policy_move is orig
