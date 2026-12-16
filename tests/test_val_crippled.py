"""``Mek.isCrippled`` of upstream MegaMek against a live JVM: an engine hit with
two or more gyro hits is crippling (Mek.java:6975, ``>= 1`` each; before the
merge ``== 1`` each, so engine 1 + gyro 2 was HEAVY).

The bridge injects no engine hits, so the state is played: an RL Trebuchet with
its gyro destroyed (``crit_state`` gyro 2) and no center-torso armor stands still
while the real Princess's Locust shoots it, until a critical roll hits the
engine (seeded games until one shows engine 1 with gyro 2+, coverage.py).
Every unit's ``crippled`` flag at every step must be ``Unit.is_crippled()`` on
the unit rebuilt from the observation (``validate_crippled_trace``); a seeded
error (the rule before the merge) is caught on the same steps.

Usage:
    poetry run pytest -m validation --megamek-dir=../megamek -n0 tests/test_val_crippled.py -v
"""
from __future__ import annotations

import pytest

from megamek_gym.sim.unit import Unit
from tests.sim_validation.test_ammo import validate_crippled_trace

pytestmark = pytest.mark.validation

TBT, LCT = "Trebuchet TBT-5S", "Locust LCT-1V"
# Port offset inside the session's span no other trace uses (test_val_melee_rules.py: 193-197)
PORT_OFFSET = 198
SEEDS = range(1, 7)


def _engine_one_gyro_two(trace) -> int:
    """Steps where Java shows the RL unit with one engine hit and 2+ gyro hits."""
    n = 0
    for s in trace.steps:
        for u in s.raw_obs.get("units", []):
            cs = u.get("crit_state") or {}
            if (u["owner"] == 0 and not u.get("destroyed") and cs.get("engine_hits") == 1
                    and cs.get("gyro_hits", 0) >= 2):
                n += 1
    return n


@pytest.fixture(scope="module")
def engine_gyro_trace(megamek_dir, base_port):
    from tests.sim_validation.collector import collect_game_trace
    from tests.sim_validation.coverage import collect_until_covered

    def seeded(seed):
        return collect_game_trace(
            megamek_dir=megamek_dir, port=base_port + PORT_OFFSET, max_rounds=20, rl_unit=TBT,
            opponent_unit=LCT, board="Map Set 6/16x17 Woodland", rl_fixed_coords=(8, 8),
            opponent_fixed_coords=(8, 12), firing_strategy="none", rng_seed=seed,
            initial_state={"entities": [{"owner": 0, "crit_state": {"gyro_hits": 2},
                                         "armor": {"CT": 0}}]})
    return collect_until_covered(
        "crippled_engine_gyro", seeded, SEEDS,
        lambda tr: [] if _engine_one_gyro_two(tr) else ["engine 1 with gyro 2+"])


def _rl_steps(trace):
    """The trace's steps with the RL unit only (``validate_crippled_trace``
    rebuilds every unit on one template; Princess's Locust is not compared)."""
    from types import SimpleNamespace
    return [SimpleNamespace(step_idx=s.step_idx, raw_obs={
        **s.raw_obs, "units": [u for u in s.raw_obs.get("units", []) if u["owner"] == 0]})
        for s in trace.steps]


def test_crippled_flag_as_java(engine_gyro_trace):
    assert _engine_one_gyro_two(engine_gyro_trace) >= 1
    result = validate_crippled_trace(_rl_steps(engine_gyro_trace), TBT)
    assert not result.errors, "\n".join(result.errors[:20])
    assert result.crippled_true >= 1


def test_seeded_error_is_caught(engine_gyro_trace, monkeypatch):
    """The rule before the merge (engine and gyro hits exactly 1) misses Java's flag."""
    orig = Unit.is_crippled

    def old(self, pilot_hits=None):
        if self.engine_hits == 1 and self.gyro_hits >= 2:
            saved = self.engine_hits
            self.engine_hits = 0
            try:
                return orig(self, pilot_hits)
            finally:
                self.engine_hits = saved
        return orig(self, pilot_hits)
    monkeypatch.setattr(Unit, "is_crippled", old)
    result = validate_crippled_trace(_rl_steps(engine_gyro_trace), TBT)
    assert any("crippled java=True sim=False" in e for e in result.errors), result.errors[:5]
