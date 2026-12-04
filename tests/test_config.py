"""Tests for MegaMekConfig."""

import tempfile
import warnings
from pathlib import Path

import pytest

from megamek_gym.config import MegaMekConfig, parse_board_dimensions


class TestParseBoardDimensions:
    def test_standard_board(self):
        assert parse_board_dimensions("Map Set 6/16x17 BattleForce 2") == (16, 17)

    def test_simple_dimensions(self):
        assert parse_board_dimensions("32x32 Arena") == (32, 32)

    def test_no_dimensions(self):
        assert parse_board_dimensions("Random Board Name") is None

    def test_dimensions_only(self):
        assert parse_board_dimensions("20x24") == (20, 24)


class TestMegaMekConfig:
    def test_defaults(self):
        cfg = MegaMekConfig()
        assert cfg.rl_unit == "Trebuchet TBT-5S"
        assert cfg.resolved_board_width == 16
        assert cfg.resolved_board_height == 17

    def test_auto_derive_dimensions(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cfg = MegaMekConfig(board="Map Set 2/32x34 Something")
        assert cfg.board_width is None
        assert cfg.resolved_board_width == 32
        assert cfg.resolved_board_height == 34

    def test_explicit_dimensions_override(self):
        cfg = MegaMekConfig(board="Map Set 6/16x17 BattleForce 2",
                            board_width=20, board_height=24)
        assert cfg.resolved_board_width == 20
        assert cfg.resolved_board_height == 24

    def test_unparseable_board_no_dims_raises(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(ValueError, match="Cannot derive board width"):
                MegaMekConfig(board="Custom Board Without Dims")

    def test_unparseable_board_with_explicit_dims(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cfg = MegaMekConfig(board="Custom Board", board_width=10, board_height=12)
        assert cfg.resolved_board_width == 10
        assert cfg.resolved_board_height == 12

    def test_yaml_roundtrip(self):
        cfg = MegaMekConfig(
            rl_unit="Locust LCT-1V",
            opponent_unit="Hunchback HBK-4G",
            rl_port=10000,
            max_bv_ratio=0,  # intentionally lopsided matchup; silence the BV warning
        )
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            path = f.name
        cfg.save(path)
        loaded = MegaMekConfig.load(path)
        assert loaded.rl_unit == "Locust LCT-1V"
        assert loaded.opponent_unit == ["Hunchback HBK-4G"]
        assert loaded.rl_port == 10000
        assert loaded.max_bv_ratio == 0
        assert loaded.board == cfg.board
        Path(path).unlink()

    def test_yaml_omits_none_board_dims(self):
        cfg = MegaMekConfig()
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            path = f.name
        cfg.save(path)
        content = Path(path).read_text()
        assert "board_width" not in content
        assert "board_height" not in content
        Path(path).unlink()

    def test_yaml_includes_explicit_board_dims(self):
        cfg = MegaMekConfig(board_width=20, board_height=24)
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            path = f.name
        cfg.save(path)
        content = Path(path).read_text()
        assert "board_width: 20" in content
        assert "board_height: 24" in content
        Path(path).unlink()

    def test_opponent_type_default(self):
        cfg = MegaMekConfig()
        assert cfg.opponent_type == "princess"

    def test_opponent_type_yaml_roundtrip(self):
        cfg = MegaMekConfig(opponent_type="rl")
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            path = f.name
        cfg.save(path)
        loaded = MegaMekConfig.load(path)
        assert loaded.opponent_type == "rl"
        Path(path).unlink()

    def test_fixed_coords_default_none(self):
        cfg = MegaMekConfig()
        assert cfg.rl_fixed_coords is None
        # opponent_fixed_coords is normalized to list of None
        assert cfg.opponent_fixed_coords == [None]

    def test_fixed_coords_tuple(self):
        cfg = MegaMekConfig(rl_fixed_coords=(8, 2), opponent_fixed_coords=(8, 14))
        assert cfg.rl_fixed_coords == (8, 2)
        # Single tuple replicated for all opponents (num_opponents=1)
        assert cfg.opponent_fixed_coords == [(8, 14)]

    def test_fixed_coords_list_converted_to_tuple(self):
        """YAML deserializes [8, 2] as a list; __post_init__ converts to tuple."""
        cfg = MegaMekConfig(rl_fixed_coords=[8, 2], opponent_fixed_coords=[8, 14])
        assert cfg.rl_fixed_coords == (8, 2)
        assert isinstance(cfg.rl_fixed_coords, tuple)
        # Single tuple replicated for all opponents
        assert cfg.opponent_fixed_coords == [(8, 14)]

    def test_fixed_coords_yaml_roundtrip(self):
        cfg = MegaMekConfig(rl_fixed_coords=(8, 2), opponent_fixed_coords=(8, 14))
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            path = f.name
        cfg.save(path)
        loaded = MegaMekConfig.load(path)
        assert loaded.rl_fixed_coords == (8, 2)
        assert loaded.opponent_fixed_coords == [(8, 14)]
        Path(path).unlink()

    def test_fixed_coords_none_omitted_from_yaml(self):
        cfg = MegaMekConfig()
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            path = f.name
        cfg.save(path)
        content = Path(path).read_text()
        assert "rl_fixed_coords" not in content
        # opponent_fixed_coords [None] is serialized but that's fine
        Path(path).unlink()

    def test_num_opponents(self):
        cfg = MegaMekConfig(num_opponents=2, opponent_unit=["A", "B"],
                            opponent_fixed_coords=[(1, 1), (2, 2)])
        assert len(cfg.opponent_unit) == 2
        assert len(cfg.opponent_fixed_coords) == 2

    def test_num_opponents_single_unit_replicated(self):
        cfg = MegaMekConfig(num_opponents=2, opponent_unit="Trebuchet TBT-5S")
        assert cfg.opponent_unit == ["Trebuchet TBT-5S", "Trebuchet TBT-5S"]

    def test_num_opponents_mismatch_raises(self):
        with pytest.raises(ValueError, match="num_opponents"):
            MegaMekConfig(num_opponents=2, opponent_unit=["A", "B", "C"])

    def test_config_defaults(self):
        cfg = MegaMekConfig()
        assert cfg.backend == "sim"
        assert cfg.action_space_type == "hierarchical"
        assert cfg.use_cnn is True
        assert cfg.max_destinations == 100

    def test_flat_mode_warns_deprecation(self):
        with pytest.warns(DeprecationWarning, match="flat.*deprecated"):
            MegaMekConfig(action_space_type="flat", use_cnn=False, backend="java")

    def test_hierarchical_mlp_warns_deprecation(self):
        with pytest.warns(DeprecationWarning, match="use_cnn=False.*deprecated"):
            MegaMekConfig(action_space_type="hierarchical", use_cnn=False)

    def test_cnn_mode_no_deprecation_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MegaMekConfig()

    def test_sim_backend_warns_unsupported_rl_unit(self):
        with pytest.warns(UserWarning, match="not in SUPPORTED_UNITS"):
            MegaMekConfig(backend="sim", rl_unit="Commando COM-2D")

    def test_sim_backend_warns_unsupported_opponent_unit(self):
        with pytest.warns(UserWarning, match="not in SUPPORTED_UNITS"):
            MegaMekConfig(backend="sim", opponent_unit="Flea FLE-15")

    def test_bv_summary_even_matchup(self):
        rl_bv, opp_bv, ratio = MegaMekConfig().bv_summary()
        assert rl_bv == opp_bv
        assert ratio == 1.0

    def test_bv_summary_sums_multiple_opponents(self):
        from megamek_gym.sim.unit import UNIT_BV
        cfg = MegaMekConfig(
            num_opponents=2, opponent_unit=["Locust LCT-1V", "UrbanMech UM-R60"]
        )
        rl_bv, opp_bv, _ = cfg.bv_summary()
        assert rl_bv == UNIT_BV["Trebuchet TBT-5S"]
        assert opp_bv == UNIT_BV["Locust LCT-1V"] + UNIT_BV["UrbanMech UM-R60"]

    def test_bv_summary_none_for_unknown_units(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = MegaMekConfig(backend="java", rl_unit="Commando COM-2D")
        assert cfg.bv_summary() is None

    def test_unbalanced_matchup_warns(self):
        with pytest.warns(UserWarning, match="Unbalanced matchup.*rl_unit is stronger"):
            MegaMekConfig(opponent_unit="Locust LCT-1V")

    def test_unbalanced_matchup_warns_when_opponent_stronger(self):
        with pytest.warns(UserWarning, match="Unbalanced matchup.*opponent_unit is stronger"):
            MegaMekConfig(rl_unit="Locust LCT-1V")

    def test_balanced_matchup_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MegaMekConfig(opponent_unit="Hunchback HBK-4G")

    def test_max_bv_ratio_zero_disables_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MegaMekConfig(opponent_unit="Locust LCT-1V", max_bv_ratio=0)

    def test_max_bv_ratio_negative_rejected(self):
        with pytest.raises(ValueError, match="max_bv_ratio"):
            MegaMekConfig(max_bv_ratio=-1)

    def test_rl_physical_with_expected_reward_warns_of_the_asymmetry(self):
        """rl_physical on under reward_mode='expected': a warning (not a refusal)
        naming the asymmetry -- Princess's expected melee is charged to the RL side,
        the RL unit's own attack has no expected term."""
        with pytest.warns(UserWarning, match=r"rl_physical='princess'.*opp_melee_expected"
                                             r".*no expected term for the RL"):
            cfg = MegaMekConfig(rl_physical="princess", reward_mode="expected")
        assert cfg.rl_physical == "princess"
        # neither half alone warns
        for kw in ({"rl_physical": "princess"}, {"reward_mode": "expected"}):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                MegaMekConfig(**kw)

    def test_cnn_requires_hierarchical(self):
        with pytest.raises(ValueError, match="use_cnn.*hierarchical"):
            MegaMekConfig(action_space_type="flat", use_cnn=True, backend="java")


class TestStrToBool:
    def test_accepted_spellings(self):
        from megamek_gym.argutil import strtobool
        for text in ("true", "True", "1", "yes", "on", "t", "y"):
            assert strtobool(text) is True
        for text in ("false", "False", "0", "no", "off", "f", "n"):
            assert strtobool(text) is False

    def test_rejects_anything_else(self):
        from megamek_gym.argutil import strtobool
        with pytest.raises(ValueError):
            strtobool("maybe")
