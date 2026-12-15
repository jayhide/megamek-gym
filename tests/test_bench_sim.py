"""tools/bench/bench_sim.py: its timing wrappers are removed after a benchmark."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench_sim", ROOT / "tools" / "bench" / "bench_sim.py")
bench_sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_sim)


def _hooked() -> dict:
    import megamek_gym.sim.env as env_mod
    import megamek_gym.sim.game as game_mod
    import megamek_gym.sim.game_combat as game_combat_mod
    import megamek_gym.sim.game_movement as game_movement_mod
    import megamek_gym.sim.reach as reach_mod
    from megamek_gym.reward import CompositeReward
    owners = {game_mod: ["enumerate_moves"], game_movement_mod: ["select_move"],
              game_combat_mod: ["declare_fire", "resolve_volley", "apply_heat", "dissipate_heat",
                                "check_overheat"],
              env_mod: ["flatten_observation_spatial"], reach_mod: ["compute_reach"],
              CompositeReward: ["compute"]}
    return {(id(o), n): (n in vars(o), vars(o).get(n)) for o, names in owners.items() for n in names}


def test_hooks_are_removed_after_the_benchmark(pytestconfig):
    from megamek_gym.pytest_plugin import megamek_dir_for
    before = _hooked()
    res = bench_sim.run_benchmark(num_games=1, seed=3, use_tracemalloc=False, verbose=False,
                                  megamek_dir=megamek_dir_for(pytestconfig))
    assert res["total_steps"] > 0 and res["phase_stats"]["princess"]["mean"] > 0
    assert _hooked() == before


def test_hooks_installed_once_and_removed_on_error():
    before = _hooked()
    with pytest.raises(ZeroDivisionError):
        with bench_sim.installed_hooks():
            assert _hooked() != before
            with pytest.raises(RuntimeError):
                with bench_sim.installed_hooks():
                    pass
            1 / 0  # noqa: B018
    assert _hooked() == before
