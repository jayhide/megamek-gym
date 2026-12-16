"""The pre-merge switches (``tests/sim_validation/pre_merge.py``) hold the
sim's own functions, whatever was patched when the module was first imported.

``pre_merge`` keeps the sim's (the merged Java's) functions to tell a switch
already applied, or a test's own seeded error, from the rule in force, and to
put the rule back (``merged_rules``). A copy imported while a test has one of
them patched must not take the patch for the sim's rule.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from megamek_gym.sim import firing, game_movement, movement

_PATH = Path(__file__).resolve().parent / "sim_validation" / "pre_merge.py"


def _fresh_copy():
    """``pre_merge`` executed anew (a first import), under whatever is patched now."""
    spec = importlib.util.spec_from_file_location("_pre_merge_fresh_copy", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("mod, name", [
    (firing, "short_building_cover"),
    (firing, "inside_hit_table"),
    (firing, "water_cover_plus"),
    (movement, "jump_water_psr_modifier"),
])
def test_first_import_under_a_patch_keeps_the_sims_rule(monkeypatch, mod, name):
    own = getattr(mod, name)
    monkeypatch.setattr(mod, name, lambda *a, **k: "patched")
    pm = _fresh_copy()
    # the patch is a test's own replacement: the switch leaves it alone
    m = pytest.MonkeyPatch()
    try:
        pm.pre_merge_rules(m)
        assert getattr(mod, name)() == "patched"
    finally:
        m.undo()
    # and is never taken for the sim's rule
    m = pytest.MonkeyPatch()
    try:
        with pytest.raises(AssertionError, match=name):
            pm.merged_rules(m)
    finally:
        m.undo()
    monkeypatch.undo()
    m = pytest.MonkeyPatch()
    try:
        pm.merged_rules(m)
        assert getattr(mod, name) is own
    finally:
        m.undo()


def test_first_import_under_a_basement_patch(monkeypatch):
    cls = game_movement.MovementPhaseMixin
    own = cls.__dict__["_roll_basement"]
    monkeypatch.setattr(cls, "_roll_basement", lambda self, x, y: "patched")
    pm = _fresh_copy()
    m = pytest.MonkeyPatch()
    try:
        pm.pre_merge_basement(m)
        assert cls._roll_basement(None, 0, 0) == "patched"
    finally:
        m.undo()
    with pytest.raises(AssertionError, match="_roll_basement"):
        _ = pm.NEW_ROLL_BASEMENT
    monkeypatch.undo()
    assert pm.NEW_ROLL_BASEMENT is own


def test_switches_apply_and_undo():
    from tests.sim_validation import pre_merge as pm
    own = (firing.short_building_cover, firing.inside_hit_table, firing.water_cover_plus,
           movement.jump_water_psr_modifier, game_movement.jump_water_psr_modifier)
    m = pytest.MonkeyPatch()
    try:
        pm.pre_merge_rules(m)
        assert firing.short_building_cover is pm.old_short_building_cover
        assert firing.inside_hit_table is pm.old_inside_hit_table
        assert firing.water_cover_plus is not own[2]
        assert game_movement.jump_water_psr_modifier is movement.water_psr_modifier
        pm.merged_rules(m)
        assert (firing.short_building_cover, firing.inside_hit_table, firing.water_cover_plus,
                movement.jump_water_psr_modifier, game_movement.jump_water_psr_modifier) == own
    finally:
        m.undo()


def test_fire_control_switch_applies_and_undoes():
    """``fire_control``: the pre-merge fire control (T-212, T-339, T-340), the
    spot rule in ``game_combat`` too; ``merged_rules`` puts the sim's back."""
    from megamek_gym.sim import game_combat
    from tests.sim_validation import pre_merge as pm
    from tests.sim_validation.fire_plan import PRE_MERGE_FIRE_CONTROL
    names = [(firing, a) for a, _ in PRE_MERGE_FIRE_CONTROL.values()] + [
        (game_combat, "spots_instead_of_firing")]
    own = [getattr(mod, a) for mod, a in names]
    m = pytest.MonkeyPatch()
    try:
        pm.pre_merge_rules(m, cover=False, jump_water=False)
        assert all(getattr(mod, a) is not o for (mod, a), o in zip(names, own))
        assert game_combat.spots_instead_of_firing is firing.spots_instead_of_firing
        pm.merged_rules(m)
        assert [getattr(mod, a) for mod, a in names] == own
    finally:
        m.undo()
