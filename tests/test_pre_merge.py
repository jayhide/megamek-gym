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

from megamek_gym.sim import firing, game_movement, movement, princess, princess_hazard, princess_paths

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
    (princess, "close_range_incentive"),
    (princess, "attacker_movement_damage_discount"),
    (princess, "incoming_fire_terrain_discount"),
    (princess, "physical_context"),
    (princess, "my_physical_damage_of"),
    (princess, "their_physical_threat"),
    (princess, "position_hold_credit"),
    (princess_paths, "water_entry_odds"),
    (princess_hazard, "hex_hazard"),
    (princess_hazard, "standing_hazard"),
    (princess_paths, "_ground_start"),
])
def test_first_import_under_a_patch_keeps_the_sims_rule(monkeypatch, mod, name):
    own = getattr(mod, name)
    monkeypatch.setattr(mod, name, lambda *a, **k: "patched")
    pm = _fresh_copy()
    # the patch is a test's own replacement: the switch leaves it alone
    m = pytest.MonkeyPatch()
    try:
        pm.pre_merge_rules(m, unmoved=True)
        assert getattr(mod, name)() == "patched"
    finally:
        m.undo()
    # and is never taken for the sim's rule
    m = pytest.MonkeyPatch()
    try:
        # the assertion that the sim's own *name* was never seen, not another
        with pytest.raises(AssertionError, match=rf"^pre_merge: \S+ is patched .* the sim's own {name} was never seen$"):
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
    with pytest.raises(AssertionError,
                       match=r"^pre_merge: \S+ is patched .* the sim's own _roll_basement was never seen$"):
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
        assert princess.close_range_incentive is pm.old_close_range_incentive
        assert princess.attacker_movement_damage_discount is pm.NEW_MOVE_DISCOUNT    # unmoved: asked for
        assert princess.physical_context is pm.old_physical_context                 # physical: default
        assert princess.my_physical_damage_of is pm.old_my_kick_damage
        assert princess.their_physical_threat is pm.old_their_kick_damage
        assert princess.position_hold_credit is pm.old_position_hold_credit         # hold: default
        pm.pre_merge_rules(m, unmoved=True)
        assert princess.attacker_movement_damage_discount is pm.old_attacker_movement_damage_discount
        assert princess.incoming_fire_terrain_discount is pm.old_incoming_fire_terrain_discount
        pm.merged_rules(m)
        assert princess.close_range_incentive is pm.NEW_CLOSING
        assert princess.attacker_movement_damage_discount is pm.NEW_MOVE_DISCOUNT
        assert princess.incoming_fire_terrain_discount is pm.NEW_TERRAIN_DISCOUNT
        pm.pre_merge_rules(m, unmoved=True)
        pm.merged_unmoved(m)
        assert princess.incoming_fire_terrain_discount is pm.NEW_TERRAIN_DISCOUNT
        assert princess.close_range_incentive is pm.old_close_range_incentive
        pm.merged_rules(m)
        pm.pre_merge_rules(m, cover=False, jump_water=False)
        assert firing.short_building_cover is own[0]
        assert princess.close_range_incentive is pm.old_close_range_incentive
        pm.merged_closing(m)
        assert princess.close_range_incentive is pm.NEW_CLOSING
        assert princess.their_physical_threat is pm.old_their_kick_damage
        pm.merged_physical(m)
        assert (princess.physical_context, princess.my_physical_damage_of,
                princess.their_physical_threat) == (pm.NEW_PHYS_CONTEXT, pm.NEW_MY_PHYSICAL,
                                                    pm.NEW_THEIR_PHYSICAL)
        pm.pre_merge_rules(m, physical=False)
        assert princess.physical_context is pm.NEW_PHYS_CONTEXT
        pm.merged_rules(m)
        # hold (T-331): on by default, undone by merged_hold / merged_rules, off when asked
        assert princess.position_hold_credit is pm.NEW_HOLD
        pm.pre_merge_rules(m, cover=False, jump_water=False, closing=False, physical=False)
        assert princess.position_hold_credit is pm.old_position_hold_credit
        pm.merged_hold(m)
        assert princess.position_hold_credit is pm.NEW_HOLD
        pm.pre_merge_rules(m, cover=False, jump_water=False, closing=False, physical=False, hold=False)
        assert princess.position_hold_credit is pm.NEW_HOLD
        pm.merged_rules(m)
        # posture (T-330): off unless asked, both hooks, undone by merged_posture / merged_rules
        mixin = game_movement.MovementPhaseMixin
        assert mixin.princess_defends is pm.NEW_DEFENDS
        pm.pre_merge_rules(m, cover=False, jump_water=False, closing=False, posture=True)
        assert mixin.princess_defends is pm._old_princess_defends
        assert mixin.princess_defends_preview is pm._old_princess_defends_preview
        pm.merged_posture(m)
        assert mixin.princess_defends is pm.NEW_DEFENDS
        assert mixin.princess_defends_preview is pm.NEW_DEFENDS_PREVIEW
        pm.pre_merge_rules(m, cover=False, jump_water=False, closing=False, posture=True)
        pm.merged_rules(m)
        assert mixin.princess_defends is pm.NEW_DEFENDS
        # water (T-334 / T-351): on by default, all three hooks, undone by
        # merged_water / merged_rules, off when asked
        hooks = ((princess_paths, "water_entry_odds"), (princess_hazard, "hex_hazard"),
                 (princess_hazard, "standing_hazard"))
        assert [getattr(h, a) for h, a in hooks] == [pm.NEW_WATER_ODDS, pm.NEW_HEX_HAZARD,
                                                     pm.NEW_STANDING_HAZARD]
        pm.pre_merge_rules(m, cover=False, jump_water=False, closing=False, physical=False, hold=False)
        assert [getattr(h, a) for h, a in hooks] == [pm.old_water_entry_odds, pm.old_hex_hazard,
                                                     pm.old_standing_hazard]
        pm.merged_water(m)
        assert [getattr(h, a) for h, a in hooks] == [pm.NEW_WATER_ODDS, pm.NEW_HEX_HAZARD,
                                                     pm.NEW_STANDING_HAZARD]
        pm.pre_merge_rules(m, water=False)
        assert princess_hazard.hex_hazard is pm.NEW_HEX_HAZARD
        # bsteps (T-454): off by default, undone by merged_bsteps / merged_rules
        assert princess_paths._ground_start is pm.NEW_GROUND_START
        pm.pre_merge_rules(m, cover=False, jump_water=False, closing=False, bsteps=True)
        assert princess_paths._ground_start is pm.old_ground_start
        pm.merged_bsteps(m)
        assert princess_paths._ground_start is pm.NEW_GROUND_START
        pm.pre_merge_rules(m, bsteps=True)
        pm.merged_rules(m)
        assert princess_paths._ground_start is pm.NEW_GROUND_START
        pm.pre_merge_rules(m)
        pm.merged_rules(m)
        assert princess_paths.water_entry_odds is pm.NEW_WATER_ODDS
        assert (firing.short_building_cover, firing.inside_hit_table, firing.water_cover_plus,
                movement.jump_water_psr_modifier, game_movement.jump_water_psr_modifier) == own
    finally:
        m.undo()


@pytest.mark.parametrize("holder, name, key", [
    ("RoundPaths", "search_hex", "NEW_SEARCH_HEX"),
    ("lr", "first_use_paths", "NEW_FIRST_USE"),
    ("_Search", "_wade", "NEW_WADE"),
    ("_Search", "_note_illegal", "NEW_NOTE_ILLEGAL"),
])
def test_first_import_under_a_longrange_patch(monkeypatch, holder, name, key):
    """The ``longrange`` switch (2026-12-16-port-longrange-destinations): a test's own replacement stays
    in place, is never taken for the sim's rule, and ``merged_longrange``
    puts the sim's back."""
    from megamek_gym.sim import princess_longrange as lr
    from megamek_gym.sim import princess_paths
    obj = {"RoundPaths": princess_paths.RoundPaths, "lr": lr, "_Search": lr._Search}[holder]
    own = obj.__dict__[name] if isinstance(obj, type) else getattr(obj, name)

    def patched(*a, **k):
        return "patched"
    monkeypatch.setattr(obj, name, patched)
    pm = _fresh_copy()
    m = pytest.MonkeyPatch()
    try:
        pm.pre_merge_longrange(m)
        assert getattr(obj, name) is patched
    finally:
        m.undo()
    with pytest.raises(AssertionError, match=name):
        getattr(pm, key)
    monkeypatch.undo()
    m = pytest.MonkeyPatch()
    try:
        pm.merged_longrange(m)
        assert (obj.__dict__[name] if isinstance(obj, type) else getattr(obj, name)) is own
    finally:
        m.undo()


def _switch_holder(name: str):
    from megamek_gym.sim import princess_heatmap
    return {"FriendlyHeatMap": princess_heatmap.FriendlyHeatMap, "princess": princess}[name]


@pytest.mark.parametrize("holder, name, key, switch", [
    ("FriendlyHeatMap", "hot_spot", "NEW_HOT_SPOT", "hot_spot"),
    ("princess", "sprint_forfeits_attacks", "NEW_SPRINT_FORFEITS", "sprint_penalty"),
    ("princess", "sprint_exposure_penalty", "NEW_SPRINT_PENALTY", "sprint_penalty"),
])
def test_first_import_under_a_small_terrain_patch(monkeypatch, holder, name, key, switch):
    """The ``hot_spot`` / ``sprint_penalty`` switches
    (2026-12-16-port-small-terrain-terms): applied, they replace the sim's
    rule; a test's own replacement stays in place and is never taken for the
    sim's rule; ``merged_*`` puts the sim's back."""
    obj = _switch_holder(holder)
    own = obj.__dict__[name] if isinstance(obj, type) else getattr(obj, name)
    pm = _fresh_copy()
    m = pytest.MonkeyPatch()
    try:
        getattr(pm, "pre_merge_" + switch)(m)
        assert getattr(obj, name) is not own
    finally:
        m.undo()

    def patched(*a, **k):
        return "patched"
    monkeypatch.setattr(obj, name, patched)
    pm = _fresh_copy()
    m = pytest.MonkeyPatch()
    try:
        getattr(pm, "pre_merge_" + switch)(m)
        assert getattr(obj, name) is patched
    finally:
        m.undo()
    with pytest.raises(AssertionError, match=name):
        getattr(pm, key)
    monkeypatch.undo()
    m = pytest.MonkeyPatch()
    try:
        getattr(pm, "merged_" + switch)(m)
        assert (obj.__dict__[name] if isinstance(obj, type) else getattr(obj, name)) is own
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
