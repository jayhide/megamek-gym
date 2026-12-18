"""The roll-log validators read the terminal observation (T-893 closed,
2026-12-17): it carries the firing report and the roll log of the exchange that
ended the game, and ``final_units`` instead of ``units``. No JVM: a synthetic
two-step Trebuchet duel whose last exchange destroys the opponent."""

from __future__ import annotations

import copy
from types import SimpleNamespace

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import compute_to_hit
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
from tests.sim_validation.reconstruct import with_final_units
from tests.sim_validation.test_firing import validate_firing_vs_roll_log
from tests.sim_validation.test_roll_log import validate_roll_log_trace

TREB = "Trebuchet TBT-5S"
# Java equipment numbers of the Trebuchet's weapons (firing reports of the
# stored dual-bot traces): not the template's indices 0-4
JAVA_IDX = [5, 6, 7, 8, 14]


def _unit_dict(owner: int, uid: int, x: int, y: int, facing: int, destroyed: bool = False) -> dict:
    u = Unit(UNIT_TEMPLATES[TREB], entity_id=uid, owner=owner)
    u.x, u.y, u.facing = x, y, facing
    d = u.to_obs_dict()
    d.update(id=uid, owner=owner, destroyed=destroyed)
    return d


def _entity(owner: int, x: int, y: int, facing: int) -> dict:
    return dict(owner=owner, x=x, y=y, facing=facing, prone=False, mp_used=0, delta_distance=0,
                moved="MOVE_NONE", heat=0, immobile=False, shutdown=False, crew_unconscious=False,
                sensor_hits=0, secondary_facing=facing)


def _trace():
    a, b = (8, 8, 0), (8, 5, 3)            # three hexes apart, facing each other
    pre = {"round": 3, "units": [_unit_dict(0, 1, *a), _unit_dict(1, 2, *b)]}
    # the TN the sim gives the opponent's first Medium Laser: the roll log's
    att, tgt = (Unit(UNIT_TEMPLATES[TREB], entity_id=i, owner=i - 1) for i in (1, 2))
    att.x, att.y, att.facing = b
    tgt.x, tgt.y, tgt.facing = a
    w = att.template.weapons[0]
    tn = compute_to_hit(att, tgt, w, BOARD, LosTable(BOARD))
    weapons = [dict(weapon_name=x.name, weapon_index=j, location=int(x.location), destroyed=False,
                    can_fire=True, impossible=False, to_hit_value=tn, to_hit_desc="")
               for x, j in zip(att.template.weapons, JAVA_IDX)]
    terminal = {
        "round": 3, "terminated": True, "truncated": False, "units": [],
        "final_units": [_unit_dict(0, 1, *a), _unit_dict(1, 2, *b, destroyed=True)],
        "firing_report": {"rl_entity": _entity(1, *b), "opp_entity": _entity(0, *a),
                          "rl_weapons": weapons, "opp_weapons": copy.deepcopy(weapons)},
        "roll_log": {"weapon_attacks": [dict(attacker_id=2, target_id=1, weapon_name=w.name,
                                             weapon_index=JAVA_IDX[0], to_hit_tn=tn,
                                             to_hit_roll=12, hit=True, damage_per_hit=5)]},
    }
    steps = [SimpleNamespace(step_idx=0, raw_obs=pre), SimpleNamespace(step_idx=1, raw_obs=terminal)]
    return steps, tn


def test_with_final_units_reads_the_terminal_units():
    steps, _ = _trace()
    t = with_final_units(steps[1].raw_obs)
    assert [u["id"] for u in t["units"]] == [1, 2]
    assert with_final_units(steps[0].raw_obs) is steps[0].raw_obs


def test_roll_log_trace_counts_the_ending_exchange():
    steps, _ = _trace()
    r = validate_roll_log_trace(steps)
    assert r.total_weapon_attacks == 1 and r.hit_miss_consistent == 1 and not r.inconsistencies


def test_firing_vs_roll_log_compares_the_ending_exchange_three_ways():
    """Java's weapon_index (an equipment number) is mapped to the template's
    weapon by name and location, and the attacker the exchange destroyed is
    rebuilt from the state before it: the Python leg runs on the last exchange."""
    steps, tn = _trace()
    r = validate_firing_vs_roll_log(steps, rl_owner_id=0, template_name=TREB)
    assert tn is not None
    assert (r.total_attacks, r.fr_tn_total, r.fr_tn_matches) == (1, 1, 1)
    assert (r.py_tn_total, r.py_tn_matches) == (1, 1), r.py_mismatches + r.py_unmatched
