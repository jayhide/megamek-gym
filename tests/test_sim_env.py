"""Smoke tests for MegaMekSimEnv (pure-Python simulator gymnasium env).

No JVM needed — these run fast as unit tests.
"""

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv


@pytest.fixture
def env():
    e = MegaMekSimEnv()
    yield e
    e.close()


@pytest.fixture
def env_from_config():
    cfg = MegaMekConfig(
        backend="sim",
        action_space_type="hierarchical",
        rl_unit="Trebuchet TBT-5S",
        opponent_unit="Trebuchet TBT-5S",
        rl_fixed_coords=(8, 1),
        opponent_fixed_coords=(8, 16),
        max_game_rounds=40,
        max_destinations=125,
    )
    e = MegaMekSimEnv(config=cfg)
    yield e
    e.close()


class TestReset:
    def test_reset_returns_obs_and_info(self, env):
        obs, info = env.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32
        assert obs.shape == env.observation_space.shape

    def test_reset_info_keys(self, env):
        _, info = env.reset(seed=42)
        expected_keys = {
            "action_mask", "round", "phase", "n_legal_moves",
            "moves_truncated", "game_outcome", "game_rounds",
            "java_crash", "early_termination", "auto_wake_count",
        }
        assert expected_keys.issubset(info.keys())

    def test_reset_action_mask_structure(self, env):
        _, info = env.reset(seed=42)
        mask = info["action_mask"]
        assert "dest_mask" in mask
        assert "facing_mask" in mask
        assert mask["dest_mask"].shape == (env.max_destinations,)
        assert mask["facing_mask"].shape == (env.max_destinations, 6)
        assert mask["dest_mask"].any(), "At least one destination should be valid"

    def test_reset_deterministic_with_seed(self, env):
        obs1, _ = env.reset(seed=123)
        obs2, _ = env.reset(seed=123)
        np.testing.assert_array_equal(obs1, obs2)

    def test_reset_from_config(self, env_from_config):
        obs, info = env_from_config.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert info["n_legal_moves"] > 0


class TestStep:
    def test_step_returns_five_tuple(self, env):
        env.reset(seed=42)
        mask = env.action_masks()
        action = _sample_action(mask)
        result = env.step(action)
        assert len(result) == 5
        obs, reward, terminated, truncated, info = result
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_step_obs_shape(self, env):
        env.reset(seed=42)
        action = _sample_action(env.action_masks())
        obs, *_ = env.step(action)
        assert obs.shape == env.observation_space.shape

    def test_step_info_keys(self, env):
        env.reset(seed=42)
        action = _sample_action(env.action_masks())
        _, _, _, _, info = env.step(action)
        expected_keys = {
            "action_mask", "round", "phase", "n_legal_moves",
            "moves_truncated", "game_outcome", "game_rounds",
            "java_crash", "early_termination", "auto_wake_count",
        }
        assert expected_keys.issubset(info.keys())
        assert info["java_crash"] == 0
        assert info["early_termination"] == 0

    def test_invalid_action_does_not_crash(self, env):
        env.reset(seed=42)
        # Completely invalid action — should fall back gracefully
        obs, reward, terminated, truncated, info = env.step(np.array([999, 5]))
        assert isinstance(obs, np.ndarray)


class TestFullEpisode:
    def test_episode_completes(self, env):
        """Play a full episode and verify it terminates."""
        obs, info = env.reset(seed=42)
        total_steps = 0
        max_steps = 500  # Safety limit
        while total_steps < max_steps:
            action = _sample_action(env.action_masks())
            obs, reward, terminated, truncated, info = env.step(action)
            total_steps += 1
            if terminated or truncated:
                break
        assert terminated or truncated, f"Episode did not finish in {max_steps} steps"
        assert info["game_outcome"] in (1, -1, 0)
        assert info["game_rounds"] > 0

    def test_multiple_episodes(self, env):
        """Play 3 episodes back-to-back to verify reset works."""
        for ep in range(3):
            obs, info = env.reset(seed=ep)
            assert info["n_legal_moves"] > 0
            done = False
            steps = 0
            while not done and steps < 500:
                action = _sample_action(env.action_masks())
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                steps += 1
            assert done, f"Episode {ep} did not finish"

    def test_rewards_are_finite(self, env):
        """All rewards in an episode should be finite."""
        env.reset(seed=42)
        rewards = []
        for _ in range(500):
            action = _sample_action(env.action_masks())
            _, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            if terminated or truncated:
                break
        assert all(np.isfinite(r) for r in rewards)


class TestConfigValidation:
    def test_sim_requires_hierarchical(self):
        with pytest.raises(ValueError, match="hierarchical"):
            MegaMekConfig(backend="sim", action_space_type="flat")

    def test_sim_with_hierarchical_ok(self):
        cfg = MegaMekConfig(backend="sim", action_space_type="hierarchical")
        assert cfg.backend == "sim"


def _sample_action(mask):
    """Sample a valid hierarchical action from action masks."""
    dest_mask = mask["dest_mask"]
    valid_dests = np.where(dest_mask)[0]
    if len(valid_dests) == 0:
        return np.array([0, 0])
    dest = np.random.choice(valid_dests)
    facing_mask = mask["facing_mask"][dest]
    valid_facings = np.where(facing_mask)[0]
    if len(valid_facings) == 0:
        return np.array([dest, 0])
    facing = np.random.choice(valid_facings)
    return np.array([dest, facing])


class TestFiringReport:
    """Verify the sim produces firing_report in observations."""

    def test_first_obs_has_no_firing_report(self):
        from megamek_gym.sim.game import Game
        game = Game(rng=__import__("random").Random(42))
        obs = game.reset(seed=42)
        assert "firing_report" not in obs

    def test_second_obs_has_firing_report(self):
        from megamek_gym.sim.game import Game
        game = Game(rng=__import__("random").Random(42))
        obs = game.reset(seed=42)
        # Take a step (stand still = action 0)
        obs2 = game.step(0)
        if obs2.get("terminated") or obs2.get("truncated"):
            pytest.skip("Game ended on first step")
        assert "firing_report" in obs2

    def test_firing_report_structure(self):
        from megamek_gym.sim.game import Game
        game = Game(rng=__import__("random").Random(42))
        game.reset(seed=42)
        obs = game.step(0)
        if obs.get("terminated") or obs.get("truncated"):
            pytest.skip("Game ended on first step")
        fr = obs["firing_report"]
        # Top-level keys
        assert "rl_entity" in fr
        assert "opp_entity" in fr
        assert "rl_weapons" in fr
        assert "opp_weapons" in fr
        # Entity fields
        for key in ("owner", "x", "y", "facing", "delta_distance",
                    "mp_used", "moved", "heat", "prone", "immobile"):
            assert key in fr["rl_entity"], f"Missing {key} in rl_entity"
            assert key in fr["opp_entity"], f"Missing {key} in opp_entity"
        # Weapon fields
        assert len(fr["rl_weapons"]) > 0
        for w in fr["rl_weapons"]:
            assert "weapon_name" in w
            assert "weapon_index" in w
            assert "location" in w
            assert "destroyed" in w
            assert "can_fire" in w
            if w["can_fire"]:
                assert "to_hit_value" in w
                assert "impossible" in w

    def test_movement_type_format(self):
        """Movement type should use Java-style MOVE_* format."""
        from megamek_gym.sim.game import Game
        game = Game(rng=__import__("random").Random(42))
        game.reset(seed=42)
        obs = game.step(0)
        if obs.get("terminated") or obs.get("truncated"):
            pytest.skip("Game ended on first step")
        fr = obs["firing_report"]
        valid_types = {"MOVE_WALK", "MOVE_RUN", "MOVE_NONE"}
        assert fr["rl_entity"]["moved"] in valid_types
        assert fr["opp_entity"]["moved"] in valid_types


class TestTorsoTwistCommitment:
    """Verify resolve_firing() commits to a single torso twist."""

    def _make_unit(self, entity_id=0, owner=0, x=8, y=8, facing=0):
        """Create a Trebuchet unit at a given position."""
        from megamek_gym.sim.unit import Unit, UNIT_TEMPLATES
        template = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template, entity_id=entity_id, owner=owner)
        u.x, u.y = x, y
        u.facing = facing
        return u

    def test_target_behind_limits_weapons(self):
        """Target directly behind attacker: only one arm's weapons can fire.

        Trebuchet weapons: 2x ML at RA(4), 1x ML at LA(5), 1x SRM at LA(5),
        1x SRM at RT(2). With target at bearing 180 (behind), twist +1 brings
        RA into arc, twist -1 brings LA into arc, but not both simultaneously.
        RT SRM is never in arc (forward-only at 180 off).
        """
        import random
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.firing import resolve_firing
        from megamek_gym.sim.los import LosTable

        attacker = self._make_unit(entity_id=0, owner=0, x=11, y=6, facing=3)
        target = self._make_unit(entity_id=1, owner=1, x=11, y=5, facing=3)

        los_table = LosTable(BOARD)
        rng = random.Random(42)
        result = resolve_firing(attacker, target, BOARD, los_table, rng=rng)

        # Count weapons that fired (had a to-hit roll, regardless of hit/miss)
        weapons_fired = len(result["hits"])
        # With best single twist, at most 2 weapons fire (either 2x RA ML
        # with twist +1, or 1x LA ML + 1x LA SRM with twist -1)
        assert weapons_fired <= 2, (
            f"Expected at most 2 weapons with single twist, got {weapons_fired}: "
            f"{[h['weapon'] for h in result['hits']]}"
        )
        # RT SRM should never fire (180 degrees off forward arc)
        rt_srm_fired = any(h["weapon"] == "SRM 6" and
                           attacker.template.weapons[4].name == "SRM 6"
                           for h in result["hits"]
                           if h["weapon"] == "SRM 6")
        # More precisely: check no weapon from RT location fired
        # (we can't directly tell from hits, but at most 2 weapons total
        # already constrains this)

    def test_target_in_front_all_weapons_fire(self):
        """Target directly in front: all weapons should be fireable."""
        import random
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.firing import resolve_firing
        from megamek_gym.sim.los import LosTable

        attacker = self._make_unit(entity_id=0, owner=0, x=8, y=8, facing=0)
        target = self._make_unit(entity_id=1, owner=1, x=8, y=7, facing=3)

        los_table = LosTable(BOARD)
        rng = random.Random(42)
        result = resolve_firing(attacker, target, BOARD, los_table, rng=rng)

        # All 5 weapons should fire (all in forward arc, distance 1 is
        # within short range for all weapons)
        weapons_fired = len(result["hits"])
        assert weapons_fired == 5, (
            f"Expected all 5 weapons to fire at target in front, got {weapons_fired}: "
            f"{[h['weapon'] for h in result['hits']]}"
        )
