"""The pre-merge Java's rules where the upstream merge changed them, for the
stored records collected from it (docs/experiments/2026-12-16-port-cover-water.md).

A fixture collected from the Java before the upstream merge (T-208) records
that Java's rules. Until it is re-collected from the merged Java, a test that
replays it applies ``pre_merge_rules`` (a ``monkeypatch``): every other rule
stays the sim's, so the record still checks all of them exactly. The merged
Java's rules are pinned live (``tests/test_val_water_cover.py``,
``tests/test_val_building_cover.py``, ``tests/test_val_water_jump.py``,
``tests/test_val_basement.py``; T-350). Remove a switch with the re-collection of the
records that use it.

* ``cover`` (T-210): no +1 for the depth-1 water a mek stands in; short-building
  cover for a standing mek on the ground floor of any building
  (``relHeight() == 1``); the hit tables inside one building from the
  attacker's firing height (1 standing, 0 prone).
* ``jump_water`` (T-211): a jump landing in water takes the walking table
  (depth 1 -1, 2 0, 3+ +1).
* ``pre_merge_basement`` (T-211): a basement roll of 9 is no basement.
* ``fire_control`` (T-212, T-339, T-340; ``fire_plan.PRE_MERGE_FIRE_CONTROL``):
  the heat tolerance without this round's movement and engine heat, the kill /
  crit terms on the expected damage, every launcher rated at the whole shared
  pool, no shot dropped by ``loadAmmo``, and Princess firing every plan (no
  spot instead of a trivial shot).
"""
from __future__ import annotations

from megamek_gym.sim import firing, game_combat, game_movement, movement, princess_paths
from megamek_gym.sim.elevation import unit_elevation

# The sim's own functions (the merged Java's rules), resolved at use
# (``_own``): a name -> (the object holding it, the attribute, the module that
# defines the function, its qualified name). A function counts as the sim's
# only when it is the one its module defines, so a test's patch in force when
# this module is first imported (or a switch already applied) is never taken
# for the sim's rule; the first genuine sighting is kept.
_OWN_SPEC = {
    "NEW_SHORT_COVER": (firing, "short_building_cover", firing.__name__, "short_building_cover"),
    "NEW_INSIDE_TABLE": (firing, "inside_hit_table", firing.__name__, "inside_hit_table"),
    "NEW_WATER_PLUS": (firing, "water_cover_plus", firing.__name__, "water_cover_plus"),
    "NEW_JUMP_WATER": (movement, "jump_water_psr_modifier", movement.__name__,
                       "jump_water_psr_modifier"),
    "NEW_ROLL_BASEMENT": (game_movement.MovementPhaseMixin, "_roll_basement",
                          game_movement.__name__, "MovementPhaseMixin._roll_basement"),
    "NEW_HEAT_TOLERANCE": (firing, "heat_tolerance", firing.__name__, "heat_tolerance"),
    "NEW_CRITS_AND_KILL": (firing, "_criticals_and_kill", firing.__name__, "_criticals_and_kill"),
    "NEW_CONSERVATION": (firing, "conservation_shots", firing.__name__, "conservation_shots"),
    "NEW_LOAD_AMMO": (firing, "_load_ammo", firing.__name__, "_load_ammo"),
    "NEW_SPOT": (firing, "spots_instead_of_firing", firing.__name__, "spots_instead_of_firing"),
}

# fire-control key -> (its PRE_MERGE_FIRE_CONTROL rule, the modules that hold the name)
_FIRE_CONTROL = {
    "NEW_HEAT_TOLERANCE": ("tolerance", (firing,)),
    "NEW_CRITS_AND_KILL": ("valuation", (firing,)),
    "NEW_CONSERVATION": ("pooled", (firing,)),
    "NEW_LOAD_AMMO": ("load_ammo", (firing,)),
    "NEW_SPOT": ("spot", (firing, game_combat)),
}
_OWN: dict = {}


def _is_own(fn, module: str, qualname: str) -> bool:
    return getattr(fn, "__module__", None) == module and getattr(fn, "__qualname__", None) == qualname


def _current(holder, attr: str):
    return holder.__dict__.get(attr) if isinstance(holder, type) else getattr(holder, attr)


def _own(key: str):
    """The sim's own function of ``_OWN_SPEC[key]``: the one seen first in
    place, or the one in place now; an assertion when neither (a patch in
    force since before this module first looked)."""
    if key not in _OWN:
        holder, attr, module, qualname = _OWN_SPEC[key]
        fn = _current(holder, attr)
        assert _is_own(fn, module, qualname), (
            f"pre_merge: {module}.{qualname} is patched ({fn!r}) and the sim's own "
            f"{attr} was never seen")
        _OWN[key] = fn
    return _OWN[key]


def _in_force(key: str) -> bool:
    """Whether the sim's own function of ``_OWN_SPEC[key]`` is the one in place
    (no switch applied, no test's replacement)."""
    holder, attr, module, qualname = _OWN_SPEC[key]
    fn = _current(holder, attr)
    if _is_own(fn, module, qualname):
        _OWN.setdefault(key, fn)
        return True
    return False


def __getattr__(name: str):
    """``NEW_*``: the sim's own functions, resolved at use (``_own``)."""
    if name in _OWN_SPEC:
        return _own(name)
    raise AttributeError(name)


for _key in _OWN_SPEC:      # seen at import when in place (a later patch is then told apart)
    _in_force(_key)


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


def pre_merge_rules(m, cover: bool = True, jump_water: bool = True,
                    fire_control: bool = True) -> None:
    """Apply the pre-merge rules with the ``monkeypatch`` *m*. A rule a test
    has already replaced (a seeded-error control) stays as the test set it."""
    if fire_control:
        from tests.sim_validation.fire_plan import PRE_MERGE_FIRE_CONTROL
        for key, (rule, mods) in _FIRE_CONTROL.items():
            if _in_force(key) and all(getattr(mod, _OWN_SPEC[key][1]) is _own(key) for mod in mods):
                for mod in mods:
                    m.setattr(mod, _OWN_SPEC[key][1], PRE_MERGE_FIRE_CONTROL[rule][1])
    if cover:
        if _in_force("NEW_SHORT_COVER"):
            m.setattr(firing, "short_building_cover", old_short_building_cover)
        if _in_force("NEW_INSIDE_TABLE"):
            m.setattr(firing, "inside_hit_table", old_inside_hit_table)
        if _in_force("NEW_WATER_PLUS"):
            m.setattr(firing, "water_cover_plus", lambda *a, **k: False)
    if jump_water and _in_force("NEW_JUMP_WATER"):
        old = movement.water_psr_modifier
        m.setattr(movement, "jump_water_psr_modifier", old)
        m.setattr(game_movement, "jump_water_psr_modifier", old)
        m.setattr(princess_paths, "jump_water_psr_modifier", old)


def merged_rules(m) -> None:
    """Undo ``pre_merge_rules`` with the ``monkeypatch`` *m*: the sim's own
    (the merged Java's) rules."""
    m.setattr(firing, "short_building_cover", _own("NEW_SHORT_COVER"))
    m.setattr(firing, "inside_hit_table", _own("NEW_INSIDE_TABLE"))
    m.setattr(firing, "water_cover_plus", _own("NEW_WATER_PLUS"))
    for mod in (movement, game_movement, princess_paths):
        m.setattr(mod, "jump_water_psr_modifier", _own("NEW_JUMP_WATER"))
    for key, (_rule, mods) in _FIRE_CONTROL.items():
        for mod in mods:
            m.setattr(mod, _OWN_SPEC[key][1], _own(key))


def _old_roll_basement(self, x: int, y: int):
    """The pre-merge ``basementTypeForRoll``: a 9 is no basement."""
    from megamek_gym.sim import board as B
    from megamek_gym.sim.firing import d6
    b = self.board
    if b._bldg_basement[x][y] != B.BASEMENT_UNKNOWN:
        return None
    roll = d6(2, self.rng)
    kind = {2: B.BASEMENT_TWO_DEEP_FEET, 3: B.BASEMENT_ONE_DEEP_FEET,
            4: B.BASEMENT_ONE_DEEP_NORMAL, 10: B.BASEMENT_ONE_DEEP_NORMAL,
            11: B.BASEMENT_ONE_DEEP_HEAD, 12: B.BASEMENT_TWO_DEEP_HEAD}.get(roll, B.BASEMENT_NONE)
    b._bldg_basement[x][y] = kind
    return {"roll": roll, "basement": B.BASEMENT_NAMES[kind]}


def pre_merge_basement(m) -> None:
    """The pre-merge basement table (a 9 is none, T-211) with the
    ``monkeypatch`` *m*."""
    if _in_force("NEW_ROLL_BASEMENT"):
        m.setattr(game_movement.MovementPhaseMixin, "_roll_basement", _old_roll_basement)
