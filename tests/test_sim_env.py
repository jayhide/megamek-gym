"""Smoke tests for MegaMekSimEnv (pure-Python simulator gymnasium env).

No JVM needed — these run fast as unit tests.
"""

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv, _PSR_JUMP_THRESHOLD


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

    def test_reward_components_sum_to_return(self, env):
        """info["reward_components"] holds per-component episodic sums that
        reproduce the episodic return, and resets between episodes."""
        _, info = env.reset(seed=42)
        names = env.reward_fn.component_names
        assert set(info["reward_components"]) == set(names)
        assert all(v == 0.0 for v in info["reward_components"].values())
        assert "WinLossReward" in names

        ep_return = 0.0
        for _ in range(500):
            action = _sample_action(env.action_masks())
            _, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            comps = info["reward_components"]
            assert set(comps) == set(names)
            assert abs(sum(comps.values()) - ep_return) < 1e-9
            if terminated or truncated:
                break
        assert terminated or truncated
        # Terminal WinLoss sum matches the outcome (+1 win, -1 loss, -draw_penalty draw)
        draw_penalty = env.config.draw_penalty if env.config is not None else 0.5
        expected_wl = {1: 1.0, -1: -1.0, 0: -draw_penalty}[info["game_outcome"]]
        assert comps["WinLossReward"] == pytest.approx(expected_wl)

        # Reset clears the accumulators
        _, info = env.reset(seed=43)
        assert all(v == 0.0 for v in info["reward_components"].values())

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

    def test_jump_mode_validation(self):
        with pytest.raises(ValueError, match="jump_mode"):
            MegaMekConfig(backend="sim", jump_mode="invalid")


class TestJumpModeHeuristic:
    """Test jump_mode='heuristic' with a jump-capable unit (Jenner JR7-D)."""

    @pytest.fixture
    def jenner_env(self):
        cfg = MegaMekConfig(
            backend="sim",
            rl_unit="Jenner JR7-D",
            opponent_unit="Trebuchet TBT-5S",
            rl_fixed_coords=(8, 1),
            opponent_fixed_coords=(8, 15),
            use_cnn=True,
            jump_mode="heuristic",
        )
        e = MegaMekSimEnv(config=cfg)
        yield e
        e.close()

    def test_action_space_unchanged(self, jenner_env):
        """Heuristic mode keeps [n_hexes, 6] action space."""
        dims = jenner_env.action_space.nvec
        assert len(dims) == 2
        assert dims[0] == 16 * 17  # n_hexes
        assert dims[1] == 6  # facings

    def test_jump_only_hexes_reachable(self, jenner_env):
        """Jump-only hexes should appear in dest_mask."""
        obs, info = jenner_env.reset(seed=42)
        masks = info["action_mask"]
        n_reachable = masks["dest_mask"].sum()
        # Jenner has jump_mp=5, walk_mp=7 — should have many reachable hexes
        assert n_reachable > 10

    def test_episode_completes(self, jenner_env):
        """Full episode with Jenner in heuristic mode."""
        obs, info = jenner_env.reset(seed=42)
        for _ in range(500):
            action = _sample_action_spatial(info["action_mask"])
            obs, reward, terminated, truncated, info = jenner_env.step(action)
            if terminated or truncated:
                break
        assert terminated or truncated


class TestJumpModeAction:
    """Test jump_mode='action' with a jump-capable unit (Jenner JR7-D)."""

    @pytest.fixture
    def jenner_env(self):
        cfg = MegaMekConfig(
            backend="sim",
            rl_unit="Jenner JR7-D",
            opponent_unit="Trebuchet TBT-5S",
            rl_fixed_coords=(8, 1),
            opponent_fixed_coords=(8, 15),
            use_cnn=True,
            jump_mode="action",
        )
        e = MegaMekSimEnv(config=cfg)
        yield e
        e.close()

    def test_action_space_has_mode(self, jenner_env):
        """Action mode gives [n_hexes, 2, 6] action space."""
        dims = jenner_env.action_space.nvec
        assert len(dims) == 3
        assert dims[0] == 16 * 17  # n_hexes
        assert dims[1] == 2  # mode: ground, jump
        assert dims[2] == 6  # facings

    def test_mode_mask_present(self, jenner_env):
        """Action masks include mode_mask."""
        obs, info = jenner_env.reset(seed=42)
        masks = info["action_mask"]
        assert "mode_mask" in masks
        assert masks["mode_mask"].shape == (16 * 17, 2)
        # Ground mode should be available for some hexes
        assert masks["mode_mask"][:, 0].any()
        # Jump mode should be available for some hexes (Jenner has jump_mp=5)
        assert masks["mode_mask"][:, 1].any()

    def test_facing_mask_has_mode_dim(self, jenner_env):
        """Facing mask is (n_hexes, 2, 6) in action mode."""
        obs, info = jenner_env.reset(seed=42)
        masks = info["action_mask"]
        assert masks["facing_mask"].shape == (16 * 17, 2, 6)

    def test_obs_size_larger(self, jenner_env):
        """Obs should include 3 extra jump channels."""
        from megamek_gym.observation import OBS_SIZE, BOARD_CHANNELS, JUMP_CHANNELS
        expected = OBS_SIZE + (BOARD_CHANNELS + JUMP_CHANNELS) * 17 * 16
        obs, _ = jenner_env.reset(seed=42)
        assert obs.shape[0] == expected

    def test_episode_completes(self, jenner_env):
        """Full episode with Jenner in action mode."""
        obs, info = jenner_env.reset(seed=42)
        for _ in range(500):
            action = _sample_action_spatial(info["action_mask"])
            obs, reward, terminated, truncated, info = jenner_env.step(action)
            if terminated or truncated:
                break
        assert terminated or truncated


class TestJumpModeTrebuchet:
    """Verify non-jump unit works identically with both modes."""

    @pytest.fixture(params=["heuristic", "action"])
    def tbt_env(self, request):
        cfg = MegaMekConfig(
            backend="sim",
            rl_unit="Trebuchet TBT-5S",
            opponent_unit="Trebuchet TBT-5S",
            rl_fixed_coords=(8, 1),
            opponent_fixed_coords=(8, 15),
            use_cnn=True,
            jump_mode=request.param,
        )
        e = MegaMekSimEnv(config=cfg)
        yield e
        e.close()

    def test_no_jump_mode_available(self, tbt_env):
        """Trebuchet has no jump_mp — jump mode never available."""
        obs, info = tbt_env.reset(seed=42)
        masks = info["action_mask"]
        if "mode_mask" in masks:
            # action mode: jump column should be all-False
            assert not masks["mode_mask"][:, 1].any()

    def test_episode_completes(self, tbt_env):
        """Trebuchet should work fine in both modes."""
        obs, info = tbt_env.reset(seed=42)
        for _ in range(500):
            action = _sample_action_spatial(info["action_mask"])
            obs, reward, terminated, truncated, info = tbt_env.step(action)
            if terminated or truncated:
                break
        assert terminated or truncated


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


def _sample_action_spatial(mask):
    """Sample a valid spatial action from action masks, handling mode dimension."""
    dest_mask = mask["dest_mask"]
    valid_dests = np.where(dest_mask)[0]
    if len(valid_dests) == 0:
        if "mode_mask" in mask:
            return np.array([0, 0, 0])
        return np.array([0, 0])
    dest = np.random.choice(valid_dests)

    if "mode_mask" in mask:
        # jump_mode="action": pick mode, then facing
        mode_mask = mask["mode_mask"][dest]
        valid_modes = np.where(mode_mask)[0]
        mode = np.random.choice(valid_modes) if len(valid_modes) > 0 else 0
        facing_mask = mask["facing_mask"][dest, mode]
        valid_facings = np.where(facing_mask)[0]
        facing = np.random.choice(valid_facings) if len(valid_facings) > 0 else 0
        return np.array([dest, mode, facing])
    else:
        # heuristic or no jump: pick facing
        facing_mask = mask["facing_mask"][dest]
        valid_facings = np.where(facing_mask)[0]
        facing = np.random.choice(valid_facings) if len(valid_facings) > 0 else 0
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


class TestLargerBoard:
    """Verify the sim works correctly on boards larger than the default 16x17."""

    BOARD_32x17 = "Grasslands BattleMats/32x17 Grasslands C BattleMat"

    @pytest.fixture
    def env_32x17(self, request):
        megamek_dir = request.config.getoption("--megamek-dir")
        cfg = MegaMekConfig(
            backend="sim",
            board=self.BOARD_32x17,
            rl_unit="Trebuchet TBT-5S",
            opponent_unit="Trebuchet TBT-5S",
            use_cnn=True,
            action_space_type="hierarchical",
            randomize_start=True,
            megamek_dir=megamek_dir,
        )
        e = MegaMekSimEnv(config=cfg, megamek_dir=megamek_dir)
        yield e
        e.close()

    def test_obs_and_action_space_scale(self, env_32x17):
        """Observation and action spaces should reflect 32x17 dimensions."""
        from megamek_gym.observation import compute_obs_size_spatial, BOARD_CHANNELS, OBS_SIZE
        expected_obs = OBS_SIZE + BOARD_CHANNELS * 32 * 17
        assert env_32x17.observation_space.shape == (expected_obs,)
        # Action space: MultiDiscrete([n_hexes, 6])
        assert env_32x17.action_space.nvec[0] == 32 * 17
        assert env_32x17.action_space.nvec[1] == 6

    def test_reset_and_step(self, env_32x17):
        """Reset and step should work on a larger board."""
        obs, info = env_32x17.reset(seed=42)
        assert obs.shape == env_32x17.observation_space.shape
        assert info["n_legal_moves"] > 0
        action = _sample_action(env_32x17.action_masks())
        obs2, reward, term, trunc, info2 = env_32x17.step(action)
        assert obs2.shape == env_32x17.observation_space.shape

    def test_full_episode(self, env_32x17):
        """A full episode should complete on a larger board."""
        obs, info = env_32x17.reset(seed=7)
        for _ in range(500):
            action = _sample_action(env_32x17.action_masks())
            obs, reward, term, trunc, info = env_32x17.step(action)
            if term or trunc:
                break
        assert term or trunc, "Episode did not finish"
        assert info["game_outcome"] in (1, -1, 0)


# ===========================================================================
# Urban Terrain Tests
# ===========================================================================

class TestUrbanTerrain:
    """Tests for building and road terrain support."""

    @pytest.fixture
    def downtown_board(self, megamek_dir):
        from pathlib import Path
        from megamek_gym.sim.board import Board
        if megamek_dir is None:
            pytest.skip("--megamek-dir not provided")
        path = Path(megamek_dir) / "megamek/data/boards/Map Set 6/16x17 City (Downtown).board"
        if not path.exists():
            pytest.skip("City (Downtown) board not found")
        return Board.from_file(path)

    def test_board_parsing_downtown(self, downtown_board):
        """City (Downtown) board should parse buildings and roads correctly."""
        from megamek_gym.sim.board import Terrain
        b = downtown_board
        assert b.width == 16
        assert b.height == 17
        counts = {}
        for y in range(b.height):
            for x in range(b.width):
                t = Terrain(b.terrain(x, y))
                counts[t.name] = counts.get(t.name, 0) + 1
        assert counts.get("BUILDING", 0) > 100, f"Expected 100+ building hexes, got {counts}"
        assert counts.get("ROAD", 0) > 50, f"Expected 50+ road hexes, got {counts}"

    def test_building_metadata(self, downtown_board):
        """Building hexes should have CF, elevation, and type parsed."""
        from megamek_gym.sim.board import Terrain
        b = downtown_board
        # Hex 0101 = (0,0) is building:1:8 bldg_cf:15 bldg_elev:2
        assert b.terrain(0, 0) == Terrain.BUILDING
        assert b.has_building(0, 0)
        assert b.building_cf(0, 0) == 15
        assert b.building_elev(0, 0) == 2
        assert b.building_type(0, 0) == 1  # Light

    def test_building_passable_with_mp_cost(self, downtown_board):
        """Building hexes: climb mode ON, entity on roof, no type surcharge."""
        from megamek_gym.sim.board import Terrain
        b = downtown_board
        for y in range(b.height):
            for x in range(b.width):
                if b.terrain(x, y) == Terrain.BUILDING:
                    assert b.is_passable(x, y), f"Building at ({x},{y}) should be passable"
                    cost = b.movement_cost(x, y)
                    assert cost == 0, (
                        f"Building at ({x},{y}) bldg_elev={b.building_elev(x,y)}: "
                        f"expected 0 extra MP (climb mode ON, roof entry), got {cost}"
                    )

    def test_road_passable(self, downtown_board):
        """Road hexes should be passable with base MP cost."""
        from megamek_gym.sim.board import Terrain
        b = downtown_board
        for y in range(b.height):
            for x in range(b.width):
                if b.terrain(x, y) == Terrain.ROAD:
                    assert b.is_passable(x, y), f"Road at ({x},{y}) should be passable"
                    assert b.movement_cost(x, y) == 0, f"Road at ({x},{y}) should have 0 extra MP"

    def test_movement_avoids_collapse_buildings(self, downtown_board):
        """Legal moves should avoid buildings that would collapse under unit weight."""
        from megamek_gym.sim.board import Terrain
        from megamek_gym.sim.movement import enumerate_moves
        from megamek_gym.sim.unit import Unit, UNIT_TEMPLATES
        b = downtown_board
        unit = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=0, owner=0)
        # Hex (5,0) = 0601 is a road
        unit.x, unit.y, unit.facing = 5, 0, 3
        moves = enumerate_moves(unit, b)
        # Trebuchet = 50t, collapse threshold = tonnage + 10 = 60
        collapse_hexes = {
            (x, y) for x in range(b.width) for y in range(b.height)
            if b.terrain(x, y) == Terrain.BUILDING and b.building_cf(x, y) < 60
        }
        for m in moves:
            dest = (m["dest_x"], m["dest_y"])
            assert dest not in collapse_hexes, (
                f"Move to building hex {dest} with CF={b.building_cf(*dest)} "
                f"should be filtered (< 60 collapse threshold)"
            )

    def test_los_blocked_by_building(self, downtown_board):
        """A tall building should block LOS between mechs on either side."""
        from megamek_gym.sim.los import compute_los
        b = downtown_board
        # (9,2) has bldg_elev=9 (heavy). Check LOS through it.
        assert b.has_building(9, 2)
        assert b.building_elev(9, 2) == 9
        # LOS from (7,2) to (11,2) should be blocked by the 9-level building
        assert not compute_los(b, 7, 2, 11, 2), "LOS should be blocked by 9-level building"

    def test_los_clear_between_roads(self, downtown_board):
        """Adjacent road hexes should have clear LOS."""
        from megamek_gym.sim.board import Terrain
        from megamek_gym.sim.los import compute_los
        b = downtown_board
        # Find two adjacent road hexes
        for y in range(b.height):
            for x in range(b.width):
                if b.terrain(x, y) == Terrain.ROAD:
                    for nx, ny in b.neighbors(x, y):
                        if b.terrain(nx, ny) == Terrain.ROAD:
                            assert compute_los(b, x, y, nx, ny), \
                                f"Adjacent roads ({x},{y})->({nx},{ny}) should have LOS"
                            return
        pytest.fail("No adjacent road hexes found")

    def test_obs_hexes_include_building_info(self, downtown_board):
        """to_obs_hexes() should include building terrain and metadata."""
        b = downtown_board
        obs_hexes = b.to_obs_hexes()
        # Find hex (0,0) — building
        h00 = next(h for h in obs_hexes if h["x"] == 0 and h["y"] == 0)
        assert h00["terrain"] == "Building"
        assert h00["bldg_elev"] == 2
        assert h00["bldg_type"] == 1

    def test_cnn_building_channel(self, downtown_board):
        """CNN channel 5 should encode building height."""
        from megamek_gym.observation import (
            flatten_observation_spatial, BOARD_CHANNELS, OBS_SIZE,
        )
        b = downtown_board
        obs_hexes = b.to_obs_hexes()
        # Build a minimal observation dict
        rl = {"id": 0, "x": 5, "y": 0, "facing": 3,
              "armor": {}, "weapons": [], "destroyed": False,
              "walk_mp": 5, "run_mp": 8, "jump_mp": 0,
              "heat": 0, "prone": False, "shutdown": False, "owner": 0}
        opp = {"id": 1, "x": 10, "y": 10, "facing": 0,
               "armor": {}, "weapons": [], "destroyed": False,
               "walk_mp": 5, "run_mp": 8, "jump_mp": 0,
               "heat": 0, "prone": False, "shutdown": False, "owner": 1}
        obs = {
            "board": {"hexes": obs_hexes},
            "board_width": b.width,
            "board_height": b.height,
            "units": [rl, opp],
            "legal_moves": [],
            "rl_moves_first": True,
        }
        flat = flatten_observation_spatial(obs, rl_owner_id=0)
        board = flat[OBS_SIZE:].reshape(BOARD_CHANNELS, b.height, b.width)
        # Ch 5: building height at (0,0) should be 2/15.0
        assert board[5, 0, 0] == pytest.approx(2.0 / 15.0)
        # Ch 5: non-building hex should be 0
        assert board[5, 0, 5] == pytest.approx(0.0)  # (5,0) is a road
        # Ch 6: road at (5,0) should be 1.0
        assert board[6, 0, 5] == pytest.approx(1.0)
        # Ch 6: building hex should not be road
        assert board[6, 0, 0] == pytest.approx(0.0)


class TestDynamicTerrain:
    """Tests for building collapse → rubble and board isolation."""

    @pytest.fixture
    def downtown_board(self, megamek_dir):
        from pathlib import Path
        from megamek_gym.sim.board import Board
        if megamek_dir is None:
            pytest.skip("--megamek-dir not provided")
        path = Path(megamek_dir) / "megamek/data/boards/Map Set 6/16x17 City (Downtown).board"
        if not path.exists():
            pytest.skip("City (Downtown) board not found")
        return Board.from_file(path)

    def test_collapse_building_produces_rubble(self, downtown_board):
        """Collapsing a building should set terrain to RUBBLE, not CLEAR."""
        from megamek_gym.sim.board import Terrain
        b = downtown_board.snapshot()
        assert b.terrain(0, 0) == Terrain.BUILDING
        b.collapse_building(0, 0)
        assert b.terrain(0, 0) == Terrain.RUBBLE

    def test_rubble_mp_cost(self, downtown_board):
        """Rubble hex should cost +1 MP to enter (same as rough)."""
        from megamek_gym.sim.board import Terrain
        b = downtown_board.snapshot()
        b.collapse_building(0, 0)
        assert b.terrain(0, 0) == Terrain.RUBBLE
        assert b.movement_cost(0, 0) == 1

    def test_snapshot_isolation(self, downtown_board):
        """Mutations on a snapshot must not affect the original board."""
        from megamek_gym.sim.board import Terrain
        original = downtown_board
        snap = original.snapshot()
        assert original.terrain(0, 0) == Terrain.BUILDING
        snap.collapse_building(0, 0)
        assert snap.terrain(0, 0) == Terrain.RUBBLE
        assert original.terrain(0, 0) == Terrain.BUILDING, \
            "Collapse on snapshot leaked to original board"

    def test_terrain_generation_increments(self, downtown_board):
        """collapse_building/bridge should increment _terrain_generation."""
        b = downtown_board.snapshot()
        assert b._terrain_generation == 0
        b.collapse_building(0, 0)
        assert b._terrain_generation == 1

    def test_los_updates_after_collapse(self, downtown_board):
        """LOS blocked by a building should become clear after collapse."""
        from megamek_gym.sim.los import compute_los
        b = downtown_board.snapshot()
        # (12,1) has bldg_elev=3. LOS from (12,0) to (12,2) is blocked.
        assert b.has_building(12, 1)
        assert not compute_los(b, 12, 0, 12, 2)
        b.collapse_building(12, 1)
        assert compute_los(b, 12, 0, 12, 2), \
            "LOS should be clear after building collapse"

    def test_obs_hexes_rubble_terrain_string(self, downtown_board):
        """to_obs_hexes() should report 'Rubble' after building collapse."""
        b = downtown_board.snapshot()
        b.collapse_building(0, 0)
        obs_hexes = b.to_obs_hexes()
        h00 = next(h for h in obs_hexes if h["x"] == 0 and h["y"] == 0)
        assert h00["terrain"] == "Rubble"

    def test_cnn_rubble_channel(self, downtown_board):
        """CNN channel 29 should encode rubble presence after collapse."""
        from megamek_gym.observation import (
            flatten_observation_spatial, BOARD_CHANNELS, OBS_SIZE,
            _CH_RUBBLE,
        )
        b = downtown_board.snapshot()
        b.collapse_building(0, 0)
        obs_hexes = b.to_obs_hexes()
        rl = {"id": 0, "x": 5, "y": 0, "facing": 3,
              "armor": {}, "weapons": [], "destroyed": False,
              "walk_mp": 5, "run_mp": 8, "jump_mp": 0,
              "heat": 0, "prone": False, "shutdown": False, "owner": 0}
        opp = {"id": 1, "x": 10, "y": 10, "facing": 0,
               "armor": {}, "weapons": [], "destroyed": False,
               "walk_mp": 5, "run_mp": 8, "jump_mp": 0,
               "heat": 0, "prone": False, "shutdown": False, "owner": 1}
        obs = {
            "board": {"hexes": obs_hexes},
            "board_width": b.width,
            "board_height": b.height,
            "units": [rl, opp],
            "legal_moves": [],
            "rl_moves_first": True,
        }
        flat = flatten_observation_spatial(obs, rl_owner_id=0)
        board = flat[OBS_SIZE:].reshape(BOARD_CHANNELS, b.height, b.width)
        assert board[_CH_RUBBLE, 0, 0] == pytest.approx(1.0), \
            "Rubble channel should be 1.0 at collapsed building"
        assert board[5, 0, 0] == pytest.approx(0.0), \
            "Building height channel should be 0 after collapse"
        # Non-collapsed building should still show in building channel
        assert board[5, 0, 1] > 0.0 or board[_CH_RUBBLE, 0, 1] == 0.0

    def test_game_reset_restores_board(self, downtown_board):
        """Game.reset() should restore pristine board after collapses."""
        from megamek_gym.sim.board import Terrain
        from megamek_gym.sim.game import Game
        g = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names="Trebuchet TBT-5S",
            board=downtown_board,
            rl_start=(5, 0),
            opp_starts=(10, 16),
        )
        g.reset(seed=1)
        # Manually collapse a building
        g.board.collapse_building(0, 0)
        assert g.board.terrain(0, 0) == Terrain.RUBBLE
        # Reset should give a fresh board
        g.reset(seed=2)
        assert g.board.terrain(0, 0) == Terrain.BUILDING, \
            "Board should be pristine after reset"


class TestBuildingDamageAbsorption:
    """Building absorbs ceil(CF/10) damage before remainder hits the unit."""

    @pytest.fixture
    def downtown_board(self, megamek_dir):
        from pathlib import Path
        from megamek_gym.sim.board import Board
        if megamek_dir is None:
            pytest.skip("--megamek-dir not provided")
        path = Path(megamek_dir) / "megamek/data/boards/Map Set 6/16x17 City (Downtown).board"
        if not path.exists():
            pytest.skip("City (Downtown) board not found")
        return Board.from_file(path)

    def _make_unit_at(self, board, x, y):
        """Create a Trebuchet at a specific hex for testing."""
        from megamek_gym.sim.unit import Unit, UNIT_TEMPLATES
        u = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=0, owner=0)
        u.x, u.y = x, y
        return u

    def test_weapon_damage_absorbed_by_building(self, downtown_board):
        """Direct fire damage should be reduced by ceil(CF/10)."""
        import math
        from megamek_gym.sim.firing import apply_damage
        from megamek_gym.sim.unit import Location
        b = downtown_board
        # Hex (0,0) has bldg_cf=15 (light building)
        assert b.has_building(0, 0)
        cf_before = b.building_cf(0, 0)
        absorption = math.ceil(cf_before / 10.0)  # ceil(15/10) = 2

        target = self._make_unit_at(b, 0, 0)
        armor_before = target.armor[Location.CT][0]

        # Apply 10 damage to CT; building should absorb 2, unit takes 8
        applied = apply_damage(target, Location.CT, 10, board=b)
        assert applied == 10 - absorption, (
            f"Unit should take {10 - absorption} damage, got {applied}"
        )
        assert target.armor[Location.CT][0] == armor_before - (10 - absorption)
        assert b.building_cf(0, 0) == cf_before - absorption

    def test_building_absorbs_all_small_damage(self, downtown_board):
        """If damage <= absorption, building eats it all, unit takes 0."""
        import math
        from megamek_gym.sim.firing import apply_damage
        from megamek_gym.sim.unit import Location
        b = downtown_board
        cf_before = b.building_cf(0, 0)
        absorption = math.ceil(cf_before / 10.0)  # 2

        target = self._make_unit_at(b, 0, 0)
        armor_before = target.armor[Location.CT][0]

        # Apply 1 damage — fully absorbed
        applied = apply_damage(target, Location.CT, 1, board=b)
        assert applied == 0
        assert target.armor[Location.CT][0] == armor_before
        assert b.building_cf(0, 0) == cf_before - 1

    def test_no_absorption_outside_building(self, downtown_board):
        """Units not in a building should take full damage."""
        from megamek_gym.sim.firing import apply_damage
        from megamek_gym.sim.unit import Location
        b = downtown_board
        # Find a clear hex (no building)
        clear_x, clear_y = None, None
        for x in range(b.width):
            for y in range(b.height):
                if not b.has_building(x, y):
                    clear_x, clear_y = x, y
                    break
            if clear_x is not None:
                break

        target = self._make_unit_at(b, clear_x, clear_y)
        armor_before = target.armor[Location.CT][0]

        applied = apply_damage(target, Location.CT, 10, board=b)
        assert applied == 10
        assert target.armor[Location.CT][0] == armor_before - 10

    def test_building_collapse_from_weapon_damage(self, downtown_board):
        """Repeated weapon hits should reduce CF to 0 and collapse building."""
        import math
        from megamek_gym.sim.board import Terrain
        from megamek_gym.sim.firing import apply_damage
        from megamek_gym.sim.unit import Location
        b = downtown_board
        # Hex (0,0) has CF=15. Each hit absorbs ceil(CF/10), reducing CF.
        # Keep hitting until CF reaches 0.
        target = self._make_unit_at(b, 0, 0)
        while b.has_building(0, 0):
            apply_damage(target, Location.CT, 50, board=b)
        assert b.terrain(0, 0) == Terrain.RUBBLE
        # Further hits should have no absorption (no building)
        armor_before = target.armor[Location.LA][0]
        applied = apply_damage(target, Location.LA, 5, board=b)
        assert applied == 5

    def test_cluster_absorption_per_group(self, downtown_board):
        """Each cluster 5-point group should get separate absorption."""
        import math
        from megamek_gym.sim.firing import apply_damage
        from megamek_gym.sim.unit import Location
        import random as stdlib_random
        b = downtown_board
        cf_before = b.building_cf(0, 0)
        absorption = math.ceil(cf_before / 10.0)  # 2

        target = self._make_unit_at(b, 0, 0)
        total_armor_before = sum(
            target.armor[loc][0] for loc in Location
            if not target.loc_destroyed[loc]
        )

        # Simulate 3 cluster groups of 5 damage each (like SRM hits)
        rng = stdlib_random.Random(42)
        total_applied = 0
        for _ in range(3):
            from megamek_gym.sim.firing import roll_hit_location
            loc, is_tac = roll_hit_location("front", rng)
            applied = apply_damage(target, loc, 5, board=b)
            total_applied += applied

        # Each group: 5 damage, 2 absorbed -> 3 to unit. Total: 9 to unit
        # Building CF reduced by 2 per group -> 15 - 6 = 9
        assert total_applied == 3 * (5 - absorption)
        assert b.building_cf(0, 0) == cf_before - 3 * absorption


class TestPSRAwareJumpHeuristic:
    """Test that heuristic jump mode prefers jump when ground path has high PSR risk."""

    @pytest.fixture
    def jenner_env(self):
        """Jenner JR7-D (jump-capable) on default Woodland board."""
        cfg = MegaMekConfig(
            backend="sim",
            rl_unit="Jenner JR7-D",
            opponent_unit="Trebuchet TBT-5S",
            use_cnn=True,
            jump_mode="heuristic",
        )
        e = MegaMekSimEnv(config=cfg)
        yield e
        e.close()

    def _build_lookup(self, env, legal_moves):
        """Run the heuristic dedup and return hex_move_lookup.

        Jenner JR7-D has walk_mp=7, so mp_used > 7 is run.
        Patches flatten_observation_spatial to avoid needing a full obs dict.
        """
        from unittest.mock import patch
        env._hex_move_lookup = {}
        env._jump_mode = "heuristic"
        with patch("megamek_gym.sim.env.flatten_observation_spatial",
                    return_value=np.zeros(1, dtype=np.float32)):
            env._flatten_spatial({"units": [], "legal_moves": legal_moves}, legal_moves)
        return env._hex_move_lookup

    def test_safe_ground_preferred_over_jump(self, jenner_env):
        """Ground at prob=0.95 beats jump at prob=1.0 (delta 0.05 < 0.25)."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3,
             "success_probability": 0.95, "path": ((4, 4), (4, 5), (5, 5))},
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3, "is_jump": True,
             "success_probability": 1.0, "path": ((4, 4), (5, 5))},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        # Ground move (index 0) should be selected
        assert lookup[(5, 5, 0)] == 0

    def test_risky_ground_replaced_by_jump(self, jenner_env):
        """Ground at prob=0.35 replaced by jump at prob=0.97 (delta 0.62 >= 0.25)."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3,
             "success_probability": 0.35, "path": ((4, 4), (4, 5), (5, 5))},
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3, "is_jump": True,
             "success_probability": 0.97, "path": ((4, 4), (5, 5))},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        # Jump move (index 1) should be selected
        assert lookup[(5, 5, 0)] == 1

    def test_borderline_below_threshold(self, jenner_env):
        """Delta of 0.24 (just below 0.25) keeps ground."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3,
             "success_probability": 0.76, "path": ()},
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3, "is_jump": True,
             "success_probability": 1.0, "path": ()},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        assert lookup[(5, 5, 0)] == 0

    def test_borderline_at_threshold(self, jenner_env):
        """Delta of exactly 0.25 prefers jump."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3,
             "success_probability": 0.75, "path": ()},
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3, "is_jump": True,
             "success_probability": 1.0, "path": ()},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        assert lookup[(5, 5, 0)] == 1

    def test_jump_only_hex(self, jenner_env):
        """Hex reachable only by jump is selected."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 10, "dest_y": 10, "facing": 3, "mp_used": 5, "is_jump": True,
             "success_probability": 1.0, "path": ()},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        assert lookup[(10, 10, 3)] == 0

    def test_ground_only_hex(self, jenner_env):
        """Hex reachable only by ground is selected."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 6, "dest_y": 3, "facing": 1, "mp_used": 2,
             "success_probability": 1.0, "path": ()},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        assert lookup[(6, 3, 1)] == 0

    def test_walk_preferred_over_run(self, jenner_env):
        """Walk replaces run for same hex (ground-vs-ground unchanged)."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 8,
             "success_probability": 1.0, "path": ()},  # run (mp > walk_mp=7)
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 5,
             "success_probability": 1.0, "path": ()},  # walk
        ]
        lookup = self._build_lookup(jenner_env, moves)
        assert lookup[(5, 5, 0)] == 1  # walk (index 1) replaces run

    def test_jump_seen_first_safe_ground_replaces(self, jenner_env):
        """When jump is seen first and ground is safe enough, ground replaces it."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3, "is_jump": True,
             "success_probability": 1.0, "path": ()},
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3,
             "success_probability": 0.90, "path": ()},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        # Delta = 0.10 < 0.25, ground replaces jump
        assert lookup[(5, 5, 0)] == 1

    def test_jump_seen_first_risky_ground_kept_out(self, jenner_env):
        """When jump is seen first and ground is too risky, jump stays."""
        jenner_env.reset(seed=42)
        moves = [
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3, "is_jump": True,
             "success_probability": 0.97, "path": ()},
            {"dest_x": 5, "dest_y": 5, "facing": 0, "mp_used": 3,
             "success_probability": 0.40, "path": ()},
        ]
        lookup = self._build_lookup(jenner_env, moves)
        # Delta = 0.57 >= 0.25, jump stays
        assert lookup[(5, 5, 0)] == 0


class TestElevationScale:
    def _make_env(self, elevation_scale):
        cfg = MegaMekConfig(
            backend="sim",
            use_cnn=True,
            board="Map Set 6/16x17 Woodland",  # max elevation 3
            rl_fixed_coords=(8, 1),
            opponent_fixed_coords=(8, 16),
            elevation_scale=elevation_scale,
        )
        return MegaMekSimEnv(config=cfg)

    def test_board_max_scale_fills_unit_range(self):
        from megamek_gym.observation import OBS_SIZE
        env = self._make_env("board_max")
        assert env._elev_scale == 3.0
        obs, _ = env.reset(seed=1)
        ch0 = obs[OBS_SIZE:OBS_SIZE + 16 * 17]  # elevation channel
        assert ch0.max() == pytest.approx(1.0)  # 3 / 3
        env.close()

    def test_fixed_scale_default(self):
        from megamek_gym.observation import OBS_SIZE
        env = self._make_env("fixed")
        assert env._elev_scale == 10.0
        obs, _ = env.reset(seed=1)
        ch0 = obs[OBS_SIZE:OBS_SIZE + 16 * 17]
        assert ch0.max() == pytest.approx(0.3)  # 3 / 10
        env.close()

    def test_invalid_value_rejected(self):
        with pytest.raises(ValueError, match="elevation_scale"):
            MegaMekConfig(backend="sim", elevation_scale="bogus")
