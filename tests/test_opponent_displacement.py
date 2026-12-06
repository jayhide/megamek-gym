"""tools/analysis/opponent_displacement.py: perturbation sizing for opponent_move_epsilon probes."""
import pytest

from megamek_gym import MegaMekConfig
from megamek_gym.sim import game_movement
from megamek_gym.sim.game import Game
from tools.analysis.opponent_displacement import format_report, main, measure_displacement


def _cfg():
    return MegaMekConfig(backend="sim", max_game_rounds=6, opponent_move_epsilon=0.0)


def test_measure_displacement_random_policy_top5():
    stats = measure_displacement(_cfg(), None, num_games=1, seed=3, top_k=5)
    assert stats["games"] == 1 and stats["perturbed_moves"] > 0
    assert stats["top_k"] == 5
    assert 0.0 <= stats["same_hex_frac"] <= 1.0
    assert stats["displacement_mean"] >= 0.0
    assert 1.0 <= stats["distinct_hexes_mean"] <= 5.0
    assert stats["displacement_ge3_frac"] <= stats["displacement_ge2_frac"]
    assert stats["range_delta_abs_ge2_frac"] <= stats["range_delta_abs_ge1_frac"]
    assert "perturbed opponent moves" in format_report(stats)


def test_patches_are_restored():
    rank_before, perturb_before = game_movement.rank_moves, Game._perturbed_opponent_move
    measure_displacement(_cfg(), None, num_games=1, seed=4, top_k=3)
    assert game_movement.rank_moves is rank_before
    assert Game._perturbed_opponent_move is perturb_before
    # nothing pinned on Game: an inherited method restored by setattr would hide later
    # patches of its mixin (tests/test_pred_step_profile.py after this file in one worker)
    pinned = {n for n, v in vars(Game).items()
              if any(n in vars(b) and vars(b)[n] is v for b in Game.__mro__[1:])}
    assert not pinned


def test_top_k_zero_pool_is_the_legal_list():
    """top-k 0: the pool is her whole legal-move list, more distinct hexes
    than her best five candidates."""
    all_ = measure_displacement(_cfg(), None, num_games=1, seed=3, top_k=0)
    top5 = measure_displacement(_cfg(), None, num_games=1, seed=3, top_k=5)
    assert all_["perturbed_moves"] > 0 and all_["top_k"] == 0
    assert all_["distinct_hexes_mean"] > top5["distinct_hexes_mean"]


def test_seeded_runs_match():
    a = measure_displacement(_cfg(), None, num_games=1, seed=5, top_k=4)
    b = measure_displacement(_cfg(), None, num_games=1, seed=5, top_k=4)
    assert a == b


def test_cli_requires_exactly_one_policy(tmp_path):
    cfg_path = tmp_path / "c.yaml"
    _cfg().save(str(cfg_path))
    with pytest.raises(SystemExit):
        main(["--config", str(cfg_path)])
    with pytest.raises(SystemExit):
        main(["--config", str(cfg_path), "--random", "--checkpoint", "x.pt"])


def test_cli_random_runs(tmp_path, capsys):
    cfg_path = tmp_path / "c.yaml"
    _cfg().save(str(cfg_path))
    assert main(["--config", str(cfg_path), "--random", "--num-games", "1", "--top-k", "0", "--seed", "2"]) == 0
    out = capsys.readouterr().out
    assert "top-k all" in out and "range-to-RL change" in out
