"""Sim unit template facts fixed on 2026-11-25 (no JVM).

Each was confirmed against Java first (pristine unit dicts and a scripted heat
trace, docs/experiments/2026-11-25-unit-template-crossval.md); the exact
Java comparison is tests/test_val_unit_state.py::TestEveryUnitTemplate.
"""

from megamek_gym.sim.firing import critical_pool
from megamek_gym.sim.heat import apply_heat, compute_water_heat_bonus, dissipate_heat
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit


def _unit(name: str) -> Unit:
    return Unit(UNIT_TEMPLATES[name], entity_id=0, owner=0)


def _labels(unit: Unit, loc: Location) -> list:
    out = []
    for kind, idx in critical_pool(unit, loc):
        if kind == "equipment":
            out.append(unit.template.equipment[idx].name)
        elif kind == "weapon":
            out.append(unit.template.weapons[idx].name)
        else:
            out.append(idx if kind == "system" else kind)
    return out


def test_trebuchet_leg_sinks_cool_in_depth_1_water():
    """Java trace: a standing Trebuchet at heat 28 in depth-1 water ends at 6."""
    unit = _unit("Trebuchet TBT-5S")
    assert compute_water_heat_bonus(unit, 1) == 4
    assert unit.heat_capacity + compute_water_heat_bonus(unit, 1) == 22
    assert compute_water_heat_bonus(unit, 2) == 6
    assert compute_water_heat_bonus(unit, 0) == 0


def test_leg_heat_sinks_match_leg_slot_tables():
    """leg_heat_sinks is the leg entries of heat_sink_slots, for every unit."""
    for name, t in UNIT_TEMPLATES.items():
        leg_slots = (t.heat_sink_slots.get(Location.RL, 0)
                     + t.heat_sink_slots.get(Location.LL, 0))
        assert t.leg_heat_sinks == leg_slots // t.dhs_slots, name


def test_urbanmech_head_has_a_heat_sink_slot():
    labels = _labels(_unit("UrbanMech UM-R60"), Location.HD)
    assert sorted(labels) == sorted(
        ["life_support", "life_support", "sensors", "sensors", "cockpit", "heat_sink"])


def test_preta_case_is_not_a_hittable_slot():
    labels = _labels(_unit("Preta C-PRT-O Invictus"), Location.LT)
    assert sorted(labels) == sorted(["engine", "engine", "AMS", "ammo"])


def test_stand_up_attempt_builds_one_heat():
    """Java trace: a prone Trebuchet at heat 19 that stands in place (2 MP,
    one get-up roll) ends the round at 3 = 19 + 1 walk + 1 stand-up - 18."""
    unit = _unit("Trebuchet TBT-5S")
    unit.heat = 19
    unit.movement_type = "walk"
    unit.standup_attempts = 1
    apply_heat(unit, 0)
    dissipate_heat(unit, 0)
    assert unit.heat == 3
    unit.clear_turn_state()
    assert unit.standup_attempts == 0


def test_execute_move_counts_the_stand_up():
    from megamek_gym.sim.game import Game

    game = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S",
                rl_start=(14, 1), opp_starts=(1, 15))
    game.reset()
    unit = game.rl_unit
    unit.prone = True
    from megamek_gym.sim.movement import enumerate_moves
    moves = enumerate_moves(unit, game.board, game.opp_unit)
    stand = next(i for i, m in enumerate(moves) if m["mp_used"] > 0)
    stay = next(i for i, m in enumerate(moves) if m["mp_used"] == 0)
    game._execute_move(unit, moves, stay, (1, 15))
    assert unit.standup_attempts == 0 and unit.prone
    from megamek_gym.sim.replay_rng import ReplayRng
    game.rng = ReplayRng([3, 4])            # the get-up roll passes
    game._execute_move(unit, moves, stand, (1, 15))
    assert unit.standup_attempts == 1 and not unit.prone
