"""The pre-merge Java's rules where the upstream merge changed them, for the
stored records collected from it (docs/experiments/2026-12-16-port-cover-water.md).

A fixture collected from the Java before the upstream merge (T-208) records
that Java's rules. Until it is re-collected from the merged Java, a test that
replays it applies ``pre_merge_rules`` (a ``monkeypatch``): every other rule
stays the sim's, so the record still checks all of them exactly. The merged
Java's rules are pinned live (``tests/test_val_water_cover.py``,
``tests/test_val_building_cover.py``, ``tests/test_val_water_jump.py``,
``tests/test_val_basement.py``). Remove a switch with the re-collection of the
records that use it.

* ``cover`` (T-210): no +1 for the depth-1 water a mek stands in; short-building
  cover for a standing mek on the ground floor of any building
  (``relHeight() == 1``); the hit tables inside one building from the
  attacker's firing height (1 standing, 0 prone).
* ``jump_water`` (T-211): a jump landing in water takes the walking table
  (depth 1 -1, 2 0, 3+ +1).
"""
from __future__ import annotations

from megamek_gym.sim import firing, game_movement, movement, princess_paths
from megamek_gym.sim.elevation import unit_elevation

NEW_SHORT_COVER = firing.short_building_cover
NEW_INSIDE_TABLE = firing.inside_hit_table
NEW_WATER_PLUS = firing.water_cover_plus
NEW_JUMP_WATER = movement.jump_water_psr_modifier


def old_short_building_cover(t, b) -> bool:
    """The pre-merge ``targetInShortCoverBuilding``: ``relHeight() == 1``."""
    return not t.prone and b._bldg_cf[t.x][t.y] > 0 and unit_elevation(t, b) == 0


def old_inside_hit_table(a, t, b, thru: int) -> str:
    """The pre-merge table: the attacker's firing height (1 standing, 0 prone)."""
    if thru < 0 or firing.short_building_cover(t, b):
        return "normal"
    a_elev, t_elev = (0 if a.prone else 1), unit_elevation(t, b)
    if a_elev == t_elev:
        return "normal"
    return "above" if a_elev > t_elev else "below"


def pre_merge_rules(m, cover: bool = True, jump_water: bool = True) -> None:
    """Apply the pre-merge rules with the ``monkeypatch`` *m*. A rule a test
    has already replaced (a seeded-error control) stays as the test set it."""
    if cover:
        if firing.short_building_cover is NEW_SHORT_COVER:
            m.setattr(firing, "short_building_cover", old_short_building_cover)
        if firing.inside_hit_table is NEW_INSIDE_TABLE:
            m.setattr(firing, "inside_hit_table", old_inside_hit_table)
        if firing.water_cover_plus is NEW_WATER_PLUS:
            m.setattr(firing, "water_cover_plus", lambda *a, **k: False)
    if jump_water and movement.jump_water_psr_modifier is NEW_JUMP_WATER:
        old = movement.water_psr_modifier
        m.setattr(movement, "jump_water_psr_modifier", old)
        m.setattr(game_movement, "jump_water_psr_modifier", old)
        m.setattr(princess_paths, "jump_water_psr_modifier", old)


def merged_rules(m) -> None:
    """Undo ``pre_merge_rules`` with the ``monkeypatch`` *m*: the sim's own
    (the merged Java's) rules."""
    m.setattr(firing, "short_building_cover", NEW_SHORT_COVER)
    m.setattr(firing, "inside_hit_table", NEW_INSIDE_TABLE)
    m.setattr(firing, "water_cover_plus", NEW_WATER_PLUS)
    for mod in (movement, game_movement, princess_paths):
        m.setattr(mod, "jump_water_psr_modifier", NEW_JUMP_WATER)
