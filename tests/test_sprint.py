"""Tests for TacOps sprint movement support.

No JVM needed — these run fast as unit tests.
"""

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


@pytest.fixture
def tbt_unit():
    """Create a fresh Trebuchet TBT-5S unit deployed at center of board."""
    tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
    u = Unit(template=tmpl, entity_id=1, owner=0)
    u.deploy(8, 8, 0)
    return u


@pytest.fixture
def enemy_unit():
    """Create an enemy unit deployed far away."""
    tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
    u = Unit(template=tmpl, entity_id=2, owner=1)
    u.deploy(1, 15, 3)
    return u


class TestSprintMP:
    def test_sprint_mp_normal(self, tbt_unit):
        """Sprint MP should be 2x walk MP."""
        assert tbt_unit.walk_mp == 5
        assert tbt_unit.run_mp == 8
        assert tbt_unit.sprint_mp == 10

    def test_sprint_mp_hip_fallback(self, tbt_unit):
        """Sprint MP falls back to run_mp when hip is damaged."""
        tbt_unit.hip_hits[0] = True  # damage right leg hip
        assert tbt_unit.sprint_mp == tbt_unit.run_mp

    def test_sprint_mp_both_hips(self, tbt_unit):
        """Sprint MP with both hips damaged."""
        tbt_unit.hip_hits[0] = True
        tbt_unit.hip_hits[1] = True
        assert tbt_unit.sprint_mp == tbt_unit.run_mp

    def test_sprint_mp_in_obs_dict(self, tbt_unit):
        """sprint_mp should appear in to_obs_dict."""
        obs = tbt_unit.to_obs_dict()
        assert "mp_sprint" in obs
        assert obs["mp_sprint"] == 10


class TestSprintMovement:
    def test_no_sprint_by_default(self, tbt_unit, enemy_unit):
        """Sprint moves should not appear when allow_sprint=False."""
        moves = enumerate_moves(tbt_unit, BOARD, enemy_unit, allow_sprint=False)
        assert not any(m.get("is_sprint") for m in moves)

    def test_sprint_moves_appear(self, tbt_unit, enemy_unit):
        """Sprint moves should appear when allow_sprint=True."""
        moves = enumerate_moves(tbt_unit, BOARD, enemy_unit, allow_sprint=True)
        sprint_moves = [m for m in moves if m.get("is_sprint")]
        assert len(sprint_moves) > 0

    def test_sprint_moves_beyond_run(self, tbt_unit, enemy_unit):
        """Some sprint moves should reach hexes beyond run range."""
        moves = enumerate_moves(tbt_unit, BOARD, enemy_unit, allow_sprint=True)
        sprint_moves = [m for m in moves if m.get("is_sprint")]
        non_sprint = [m for m in moves if not m.get("is_sprint")]

        non_sprint_hexes = {(m["dest_x"], m["dest_y"]) for m in non_sprint}
        sprint_only_hexes = {(m["dest_x"], m["dest_y"]) for m in sprint_moves} - non_sprint_hexes
        # Sprint should reach at least some hexes that walk/run cannot
        assert len(sprint_only_hexes) > 0

    def test_sprint_mp_used_above_run(self, tbt_unit, enemy_unit):
        """Sprint moves should have mp_used > run_mp."""
        run_mp = tbt_unit.run_mp
        moves = enumerate_moves(tbt_unit, BOARD, enemy_unit, allow_sprint=True)
        sprint_moves = [m for m in moves if m.get("is_sprint")]
        for m in sprint_moves:
            assert m["mp_used"] > run_mp, f"Sprint move has mp_used={m['mp_used']} <= run_mp={run_mp}"

    def test_sprint_from_prone(self, tbt_unit, enemy_unit):
        """A prone mek may get up and sprint: Java's GET_UP step is followed by
        a sprint when the path's MP exceed run MP (MoveStep.compileMovementType,
        MoveStep.java:2163-2186; no prone check in Entity.canUseSprint). The
        get-up's MP count toward the sprint."""
        tbt_unit.prone = True
        moves = enumerate_moves(tbt_unit, BOARD, enemy_unit, allow_sprint=True)
        sprints = [m for m in moves if m.get("is_sprint")]
        assert sprints
        assert all(tbt_unit.run_mp < m["mp_used"] <= tbt_unit.sprint_mp for m in sprints)

    def test_one_legged_prone_mek_sprints_after_getting_up(self):
        """A mek on one leg (walk 1, run 1, sprint 2: its hip hit is in the
        lost leg) lying down: GET_UP (1 MP) + one hex is a sprint in Java's
        list (stored Java sprint 2:Jenner:0:5 of tests/data/sprint_states);
        the sim offered none (the walk / run search has no MP left after the
        get-up)."""
        from megamek_gym.sim.unit import Location
        u = Unit(template=UNIT_TEMPLATES["Jenner JR7-D"], entity_id=1, owner=0)
        u.deploy(8, 8, 0)
        u.loc_destroyed[Location.RL] = True
        u.armor[Location.RL] = [0, 0, 0]
        u.hip_hits[0] = True
        u.apply_damage_marks()
        u.prone = True
        assert (u.walk_mp, u.run_mp, u.sprint_mp) == (1, 1, 2)
        e = Unit(template=UNIT_TEMPLATES["Jenner JR7-D"], entity_id=2, owner=1)
        e.deploy(1, 15, 3)
        sprints = [m for m in enumerate_moves(u, BOARD, e, allow_sprint=True)
                   if m.get("is_sprint")]
        assert sprints and all((m["mp_used"], m["hexes_moved"]) == (2, 1) for m in sprints)
        assert not [m for m in enumerate_moves(u, BOARD, e, allow_sprint=False)
                    if m["mp_used"] > 1]

    def test_sprint_mp_hip_in_destroyed_leg(self, tbt_unit):
        """Mek.hasHipCrit skips a leg that is destroyed (Mek.java:680-703):
        the hip hit of a blown-off leg does not cap sprint MP."""
        from megamek_gym.sim.unit import Location
        tbt_unit.hip_hits[0] = True
        tbt_unit.loc_destroyed[Location.RL] = True
        assert tbt_unit.sprint_mp == tbt_unit.walk_mp * 2

    def test_walk_and_run_unchanged_by_sprint(self, tbt_unit, enemy_unit):
        """Switching sprint on adds moves above run MP and changes no walk or
        run move (Java's lists are the same with the option on: the bridge's
        walk / run search runs at run MP either way)."""
        def key(m):
            return (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
                    m.get("is_jump", False), m["success_probability"])
        off = {key(m) for m in enumerate_moves(tbt_unit, BOARD, enemy_unit, allow_sprint=False)}
        on = {key(m) for m in enumerate_moves(tbt_unit, BOARD, enemy_unit, allow_sprint=True)
              if not m.get("is_sprint")}
        assert on == off

    def test_sprint_rolls_carry_plus_two(self):
        """The +2 'Sprinting' modifier (Entity.addConditionBonuses,
        Entity.java:8013-8015) is in a sprint's success probability: a sprint
        and a run along the same path with a roll differ."""
        from megamek_gym.sim.movement import sprint_piloting
        from megamek_gym.sim.unit import AUTOMATIC_FAIL
        assert sprint_piloting(5) == 7
        assert sprint_piloting(AUTOMATIC_FAIL) == AUTOMATIC_FAIL

    def test_deque_algorithm_sprint(self, tbt_unit, enemy_unit):
        """Sprint should work with the deque pathfinder."""
        moves = enumerate_moves(tbt_unit, BOARD, enemy_unit,
                                allow_sprint=True)
        sprint_moves = [m for m in moves if m.get("is_sprint")]
        assert len(sprint_moves) > 0


class TestSprintGameMechanics:
    def test_sprint_heat(self):
        """Sprint should generate +3 heat."""
        from megamek_gym.sim.heat import apply_heat
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        unit = Unit(template=tmpl, entity_id=1, owner=0)
        unit.movement_type = "sprint"
        unit.heat = 0
        apply_heat(unit, 0)
        assert unit.heat == 3

    def test_sprint_no_fire(self):
        """Sprint should prevent firing."""
        from megamek_gym.sim.firing import compute_to_hit, resolve_firing
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        attacker = Unit(template=tmpl, entity_id=1, owner=0)
        attacker.deploy(8, 8, 3)
        attacker.movement_type = "sprint"

        target = Unit(template=tmpl, entity_id=2, owner=1)
        target.deploy(8, 10, 0)

        from megamek_gym.sim.los import LosTable
        los = LosTable(BOARD)

        # compute_to_hit should return None for all weapons
        for w in attacker.template.weapons:
            tn = compute_to_hit(attacker, target, w, BOARD, los)
            assert tn is None, f"Expected None for sprinting attacker, got {tn}"

        # resolve_firing should return zero damage
        result = resolve_firing(attacker, target, BOARD, los)
        assert result["total_damage"] == 0
        assert result["heat_generated"] == 0

    def test_sprint_tmm_penalty(self):
        """Sprinting target should be easier to hit (-1 TN)."""
        from megamek_gym.sim.firing import compute_to_hit
        from megamek_gym.sim.los import LosTable
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]

        attacker = Unit(template=tmpl, entity_id=1, owner=0)
        attacker.deploy(8, 8, 3)
        attacker.movement_type = "walk"
        attacker.mp_used = 1

        target = Unit(template=tmpl, entity_id=2, owner=1)
        target.deploy(8, 10, 0)

        los = LosTable(BOARD)
        w = attacker.template.weapons[0]

        # Baseline: target walked 4 hexes
        target.movement_type = "walk"
        target.moved_hexes = 4
        tn_walk = compute_to_hit(attacker, target, w, BOARD, los)

        # Sprint: same hexes moved but sprint penalty
        target.movement_type = "sprint"
        target.moved_hexes = 4
        tn_sprint = compute_to_hit(attacker, target, w, BOARD, los)

        assert tn_sprint == tn_walk - 1, (
            f"Sprint should reduce TN by 1: walk={tn_walk}, sprint={tn_sprint}"
        )

    def test_jump_tmm_bonus(self):
        """Jumped target should be +1 harder to hit (Compute.java:3056)."""
        from megamek_gym.sim.firing import compute_to_hit
        from megamek_gym.sim.los import LosTable
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]

        attacker = Unit(template=tmpl, entity_id=1, owner=0)
        attacker.deploy(8, 8, 3)
        attacker.movement_type = "walk"
        attacker.mp_used = 1

        target = Unit(template=tmpl, entity_id=2, owner=1)
        target.deploy(8, 10, 0)

        los = LosTable(BOARD)
        w = attacker.template.weapons[0]

        # Baseline: target walked 5 hexes (TMM = 2)
        target.movement_type = "walk"
        target.moved_hexes = 5
        tn_walk = compute_to_hit(attacker, target, w, BOARD, los)

        # Jump: same hexes moved but +1 TMM bonus
        target.movement_type = "jump"
        target.moved_hexes = 5
        tn_jump = compute_to_hit(attacker, target, w, BOARD, los)

        assert tn_jump == tn_walk + 1, (
            f"Jump should increase TN by 1: walk={tn_walk}, jump={tn_jump}"
        )


class TestSprintMovementType:
    def test_movement_type_classification(self):
        """Game should classify sprint moves correctly."""
        game = Game(allow_sprint=True)
        game.reset(seed=42)

        # Find a sprint move in the RL unit's legal moves
        moves = enumerate_moves(game.rl_unit, game.board, game.opp_unit,
                                allow_sprint=True)
        sprint_moves = [m for m in moves if m.get("is_sprint")]
        if sprint_moves:
            move = sprint_moves[0]
            game._execute_move(game.rl_unit, moves, move["index"],
                               enemy_xy=(game.opp_unit.x, game.opp_unit.y))
            assert game.rl_unit.movement_type == "sprint"


class TestSprintIntegration:
    def test_full_game_with_sprint(self):
        """A full game with sprint enabled should complete without errors."""
        cfg = MegaMekConfig(
            backend="sim",
            action_space_type="hierarchical",
            rl_unit="Trebuchet TBT-5S",
            opponent_unit="Trebuchet TBT-5S",
            rl_fixed_coords=(8, 1),
            opponent_fixed_coords=(8, 16),
            max_game_rounds=10,
            allow_sprint=True,
        )
        env = MegaMekSimEnv(config=cfg)
        try:
            obs, info = env.reset(seed=42)
            assert isinstance(obs, np.ndarray)

            for _ in range(50):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    obs, info = env.reset()
        finally:
            env.close()

    def test_sprint_disabled_backward_compat(self):
        """Games with allow_sprint=False should work exactly as before."""
        cfg = MegaMekConfig(
            backend="sim",
            action_space_type="hierarchical",
            rl_unit="Trebuchet TBT-5S",
            opponent_unit="Trebuchet TBT-5S",
            max_game_rounds=5,
            allow_sprint=False,
        )
        env = MegaMekSimEnv(config=cfg)
        try:
            obs, info = env.reset(seed=42)
            for _ in range(20):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
        finally:
            env.close()


class TestSprintedTargetPhysical:
    def test_physical_to_hit_at_sprinted_target(self):
        """A kick or punch at a mek that sprinted gets -1 'target sprinted'
        (PhysicalAttackAction.setCommonModifiers -> Compute.getTargetMovementModifier,
        Compute.java:2991-2995), as weapon fire does."""
        from megamek_gym.sim.melee import _common_modifiers
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        a = Unit(template=tmpl, entity_id=1, owner=0)
        a.deploy(8, 8, 0)
        t = Unit(template=tmpl, entity_id=2, owner=1)
        t.deploy(8, 7, 3)
        t.moved_hexes = 7
        t.movement_type = "run"
        run_tn = _common_modifiers(a, t, BOARD)
        t.movement_type = "sprint"
        assert _common_modifiers(a, t, BOARD) == run_tn - 1

    def test_princess_kick_guess_at_sprint_path(self):
        """Princess's guess of the enemy's kick at one of her paths carries
        TH_TAR_SPRINT when the path sprints (FireControl.java:384-387)."""
        from megamek_gym.sim.princess_physical import physical_context, their_kick_tn
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        me = Unit(template=tmpl, entity_id=1, owner=0)
        me.deploy(8, 12, 0)
        en = Unit(template=tmpl, entity_id=2, owner=1)
        en.deploy(8, 7, 3)
        uo, eo = me.to_obs_dict(), en.to_obs_dict()
        ctx = physical_context(uo, eo, BOARD, True)
        move = {"dest_x": 8, "dest_y": 8, "facing": 0, "mp_used": 8, "hexes_moved": 4}
        run_tn = their_kick_tn(move, uo, ctx, BOARD)
        assert run_tn is not None
        assert their_kick_tn(dict(move, mp_used=10, is_sprint=True), uo, ctx, BOARD) == run_tn - 1
