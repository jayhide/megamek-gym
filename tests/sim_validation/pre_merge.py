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
* ``closing`` (T-214): Princess's path rank without the closing incentive
  (``princess.close_range_incentive`` 0, so no square-up: the old facing rule
  on every path). Every stored Princess decision set from the old Java replays
  under it; the merged Java's rule is pinned by
  ``tests/test_princess_rank_terms.py``.
* ``unmoved`` (T-332, off unless asked): Princess's estimates against an
  unmoved enemy without upstream's discounts (``princess.attacker_movement_damage_discount``
  and ``princess.incoming_fire_terrain_discount`` 1.0). Only the stored sets
  that disagree under them ask for it (each with its
  ``test_the_merged_unmoved_rule_differs``); the merged Java's rule is pinned
  by ``tests/test_princess_rank_terms.py``.
* ``physical`` (T-213): Princess's physical path terms as the pre-merge Java
  scored them: her own right kick and the enemy's right kick only, each 0 at
  P(hit) <= 0.5, at plain expected damage, the elevations of the guess from
  her current elevation (``old_physical_context``, ``old_my_kick_tn``,
  ``old_their_kick_tn``). Every stored Princess decision set from the old
  Java replays under it (a set without a path next to the enemy is not
  touched); the merged Java's terms are pinned by
  ``tests/test_princess_rank_terms.py`` and ``tests/test_princess_physical.py``.
* ``posture`` (T-330, off unless asked): Princess without upstream's combat
  posture (``Game.princess_defends`` / ``princess_defends_preview`` False:
  ATTACK every round, the aggression term on every path). Only game-level
  replays need it; the stored old-Java decision sets score single decisions
  through ``princess`` directly, under ATTACK (``defend`` False), the old
  Java's only rule. The merged rule is pinned by
  ``tests/test_princess_rank_terms.py`` and ``tests/test_princess_posture.py``.
* ``hold`` (T-331): Princess without upstream's position-hold credit
  (``princess.position_hold_credit`` 0: the pre-merge Java had no such term).
  On by default in ``pre_merge_rules``, as ``physical``: every stored
  old-Java Princess set predates it (a set without a zero-hex path in contact
  with a positive exchange is not touched); the merged rule is pinned by
  ``tests/test_princess_rank_terms.py`` and ``tests/test_princess_hold.py``.
* ``water`` (T-334 / T-351): Princess's water estimates as the pre-merge Java
  made them: no water-entry forgiveness in her path success probability
  (``princess_paths.water_entry_odds`` the raw odds), base's water hazard
  (``princess_hazard.hex_hazard``: the right torso deadly too, no
  fall-contingent breach) and nothing for standing still in water
  (``princess_hazard.standing_hazard`` 0). On by default in
  ``pre_merge_rules``, as ``physical``: every stored old-Java Princess set
  predates it (a set without water is not touched); the merged rule is
  pinned by ``tests/test_princess_rank_terms_terrain.py`` (water set) and
  ``tests/test_princess_rank_terms.py`` (BattleForce 2).
* ``fire_control`` (T-212, T-339, T-340; ``fire_plan.PRE_MERGE_FIRE_CONTROL``):
  the heat tolerance without this round's movement and engine heat, the kill /
  crit terms on the expected damage, every launcher rated at the whole shared
  pool, no shot dropped by ``loadAmmo``, and Princess firing every plan (no
  spot instead of a trivial shot).
* ``bsteps`` (T-454): Princess's unit-path search without Java's building
  steps (``princess_paths._ground_start`` False: no illegal roof climbs in
  her queue, no backward step onto a low roof). Not an old-Java rule -- the
  pre-merge Java searched the same way, and its stored sets replay closer to
  Java with the steps -- but the sim's own rule before the port: off by
  default, for data the sim measured before it
  (``megamek_gym/sim/passive_opponent_starts.json``, TODO.md T-400); the
  merged rule is pinned by ``tests/test_princess_rank_terms_terrain.py``
  (Downtown set).
"""
from __future__ import annotations

from megamek_gym.sim import firing, game_combat, game_movement, movement, princess, princess_hazard, princess_hold, princess_paths
from megamek_gym.sim import princess_physical as pp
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
    "NEW_CLOSING": (princess, "close_range_incentive", princess.__name__, "close_range_incentive"),
    "NEW_MOVE_DISCOUNT": (princess, "attacker_movement_damage_discount", princess.__name__,
                          "attacker_movement_damage_discount"),
    "NEW_TERRAIN_DISCOUNT": (princess, "incoming_fire_terrain_discount", princess.__name__,
                             "incoming_fire_terrain_discount"),
    "NEW_PHYS_CONTEXT": (princess, "physical_context", pp.__name__, "physical_context"),
    "NEW_MY_PHYSICAL": (princess, "my_physical_damage_of", pp.__name__, "my_physical_damage"),
    "NEW_THEIR_PHYSICAL": (princess, "their_physical_threat", pp.__name__, "their_physical_threat"),
    "NEW_HOLD": (princess, "position_hold_credit", princess_hold.__name__, "position_hold_credit"),
    "NEW_WATER_ODDS": (princess_paths, "water_entry_odds", princess_paths.__name__, "water_entry_odds"),
    "NEW_GROUND_START": (princess_paths, "_ground_start", princess_paths.__name__, "_ground_start"),
    "NEW_HEX_HAZARD": (princess_hazard, "hex_hazard", princess_hazard.__name__, "hex_hazard"),
    "NEW_STANDING_HAZARD": (princess_hazard, "standing_hazard", princess_hazard.__name__, "standing_hazard"),
    "NEW_DEFENDS": (game_movement.MovementPhaseMixin, "princess_defends", game_movement.__name__,
                    "MovementPhaseMixin.princess_defends"),
    "NEW_DEFENDS_PREVIEW": (game_movement.MovementPhaseMixin, "princess_defends_preview",
                            game_movement.__name__, "MovementPhaseMixin.princess_defends_preview"),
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


def old_close_range_incentive(unit_obs, dist, melee, mine):
    """The pre-merge rank: no closing incentive (``(incentive, premium,
    proximity)`` = 0, none, none), hence no square-up."""
    return 0.0, None, None


def old_attacker_movement_damage_discount(move, unit_obs) -> float:
    """The pre-merge unmoved-enemy estimate: her damage undiscounted."""
    return 1.0


def old_incoming_fire_terrain_discount(board, x, y) -> float:
    """The pre-merge unmoved-enemy estimate: the enemy's damage undiscounted."""
    return 1.0


class OldPhysicalContext:
    """The merged ``princess_physical.PhysicalContext`` with what the
    pre-merge kick guess read besides: the enemy's top from its current
    stance (``tgt_top``) and her current height (``my_height_now``)."""

    def __init__(self, ctx, tgt_top: int, my_height_now: int):
        self._ctx, self.tgt_top, self.my_height_now = ctx, tgt_top, my_height_now

    def __getattr__(self, name):
        return getattr(self._ctx, name)


def old_physical_context(unit_obs: dict, enemy_obs: dict, board, enemy_has_moved: bool,
                         enemy_ends=None) -> OldPhysicalContext:
    """The decision's constants of the pre-merge terms."""
    ctx = _own("NEW_PHYS_CONTEXT")(unit_obs, enemy_obs, board, enemy_has_moved, enemy_ends)
    return OldPhysicalContext(ctx, ctx.tgt_elev + (0 if enemy_obs.get("prone") else 1),
                              0 if unit_obs.get("prone") else 1)


def old_my_kick_tn(move: dict, unit_obs: dict, ctx, board) -> int | None:
    """The pre-merge guess of her right kick (no hip critical, a weapon in
    range, the enemy in her forward arc, her current elevation on the end
    hex's level between the enemy's base and its current top)."""
    dx, dy, f = move["dest_x"], move["dest_y"], move["facing"]
    if ctx.my_any is None or ctx.my_kick is None or board.hex_distance(dx, dy, ctx.ex, ctx.ey) > 1:
        return None
    mt = pp.path_movement_type(move, ctx.walk_mp, unit_obs)
    if mt == "sprint" or pp.path_final_prone(move, unit_obs):
        return None
    if not pp._in_forward_arc(board, dx, dy, f, ctx.ex, ctx.ey):
        return None
    a_elev = ctx.my_elev + board.elevation(dx, dy)
    if a_elev < ctx.tgt_elev or a_elev > ctx.tgt_top:
        return None
    return ctx.my_any + ctx.my_kick + pp._ATTACKER_MOVE_MOD[mt]


def old_their_kick_tn(move: dict, unit_obs: dict, ctx, board) -> int | None:
    """The pre-merge guess of the enemy's right kick at her path's end (her
    current elevation and height on the end hex's level)."""
    dx, dy = move["dest_x"], move["dest_y"]
    if (ctx.their_any is None or ctx.their_kick is None
            or board.hex_distance(dx, dy, ctx.ex, ctx.ey) > 1):
        return None
    if not pp._in_forward_arc(board, ctx.ex, ctx.ey, ctx.their_facing, dx, dy):
        return None
    t_elev = ctx.my_elev + board.elevation(dx, dy)
    if ctx.att_elev < t_elev or ctx.att_elev > t_elev + ctx.my_height_now:
        return None
    mt = pp.path_movement_type(move, ctx.walk_mp, unit_obs)
    tn = ctx.their_any + ctx.their_kick + firing.target_movement_modifier(
        move.get("hexes_moved", 0), is_jump=(mt == "jump"))
    if mt == "sprint":
        tn -= 1
    tn += pp._woods_mod(board, dx, dy, ctx.their_woods_los)
    if pp.path_final_prone(move, unit_obs):
        tn -= 2
    return tn


def old_kick_expected(dmg: int, tn: int | None) -> float:
    """The pre-merge ``PhysicalInfo``: 0 at P(hit) <= 0.5."""
    if tn is None or tn > 12:
        return 0.0
    p = firing.to_hit_probability(tn)
    return 0.0 if p <= 0.5 else dmg * p


def old_my_kick_damage(move: dict, unit_obs: dict, ctx, board) -> float:
    """The pre-merge ``calculateMyKickDamagePotential``."""
    if not ctx.moved:
        return 0.0
    return old_kick_expected(ctx.my_kick_dmg, old_my_kick_tn(move, unit_obs, ctx, board))


def old_their_kick_damage(move: dict, unit_obs: dict, ctx, board) -> float:
    """The pre-merge ``calculateKickDamagePotential``."""
    if not ctx.moved:
        return 0.0
    return old_kick_expected(ctx.their_kick_dmg, old_their_kick_tn(move, unit_obs, ctx, board))


def old_position_hold_credit(*_args, **_kw) -> tuple[float, float, None]:
    """The pre-merge Princess: no hold credit (T-331)."""
    return 0.0, 0.0, None


def old_water_entry_odds(odds: float, depth: int) -> float:
    """The pre-merge path success probability: a water-entry roll at its odds
    (T-334)."""
    return odds


# base's breach test: Mek.LOC_HEAD, Mek.LOC_CENTER_TORSO, ProtoMek.LOC_HEAD (1)
# and ProtoMek.LOC_TORSO (2 = Mek.LOC_RIGHT_TORSO) against one index
_OLD_DEADLY = frozenset((0, 1, 2))
_OLD_LEGS = (6, 7)


def old_hex_hazard(depth: int, prone: bool, bare: frozenset, fall=None) -> float:
    """The pre-merge ``calcWaterHazard`` of one hex (T-334): every location
    submerged in depth 2+ or prone, else the legs; a submerged location
    without armor adds 50, the head, the center torso or the right torso make
    it 1000; no fall-contingent breach (*fall* unread)."""
    if depth <= 0 or not bare:
        return 0.0
    if depth >= 2 or prone:
        if not _OLD_DEADLY.isdisjoint(bare):
            return princess_hazard.UNIT_DESTRUCTION_FACTOR
        return princess_hazard.BREACH_HAZARD * len(bare)
    return princess_hazard.BREACH_HAZARD * sum(loc in bare for loc in _OLD_LEGS)


def old_standing_hazard(depth: int, prone: bool, bare: frozenset) -> float:
    """The pre-merge empty path: no hazard (T-334)."""
    return 0.0


def _old_princess_defends(self) -> bool:
    """The pre-merge Princess: no posture (ATTACK)."""
    return False


def _old_princess_defends_preview(self, enemy_xy) -> bool:
    """The pre-merge Princess: no posture (ATTACK)."""
    return False


def old_ground_start(board, x: int, y: int) -> bool:
    """Her search before T-454: the board's own step rule from every start."""
    return False


def pre_merge_rules(m, cover: bool = True, jump_water: bool = True, closing: bool = True,
                    unmoved: bool = False, physical: bool = True, posture: bool = False,
                    hold: bool = True, water: bool = True, fire_control: bool = True,
                    bsteps: bool = False) -> None:
    """Apply the pre-merge rules with the ``monkeypatch`` *m*. A rule a test
    has already replaced (a seeded-error control) stays as the test set it."""
    if fire_control:
        from tests.sim_validation.fire_plan import PRE_MERGE_FIRE_CONTROL
        for key, (rule, mods) in _FIRE_CONTROL.items():
            if _in_force(key) and all(getattr(mod, _OWN_SPEC[key][1]) is _own(key) for mod in mods):
                for mod in mods:
                    m.setattr(mod, _OWN_SPEC[key][1], PRE_MERGE_FIRE_CONTROL[rule][1])
    if bsteps and _in_force("NEW_GROUND_START"):
        m.setattr(princess_paths, "_ground_start", old_ground_start)
    if water:
        for key, holder, attr, old in (
                ("NEW_WATER_ODDS", princess_paths, "water_entry_odds", old_water_entry_odds),
                ("NEW_HEX_HAZARD", princess_hazard, "hex_hazard", old_hex_hazard),
                ("NEW_STANDING_HAZARD", princess_hazard, "standing_hazard", old_standing_hazard)):
            if _in_force(key):
                m.setattr(holder, attr, old)
    if posture:
        if _in_force("NEW_DEFENDS"):
            m.setattr(game_movement.MovementPhaseMixin, "princess_defends", _old_princess_defends)
        if _in_force("NEW_DEFENDS_PREVIEW"):
            m.setattr(game_movement.MovementPhaseMixin, "princess_defends_preview",
                      _old_princess_defends_preview)
    if hold and _in_force("NEW_HOLD"):
        m.setattr(princess, "position_hold_credit", old_position_hold_credit)
    if closing and _in_force("NEW_CLOSING"):
        m.setattr(princess, "close_range_incentive", old_close_range_incentive)
    if physical:
        for key, attr, old in (("NEW_PHYS_CONTEXT", "physical_context", old_physical_context),
                               ("NEW_MY_PHYSICAL", "my_physical_damage_of", old_my_kick_damage),
                               ("NEW_THEIR_PHYSICAL", "their_physical_threat", old_their_kick_damage)):
            if _in_force(key):
                m.setattr(princess, attr, old)
    if unmoved:
        if _in_force("NEW_MOVE_DISCOUNT"):
            m.setattr(princess, "attacker_movement_damage_discount",
                      old_attacker_movement_damage_discount)
        if _in_force("NEW_TERRAIN_DISCOUNT"):
            m.setattr(princess, "incoming_fire_terrain_discount", old_incoming_fire_terrain_discount)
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
    m.setattr(princess, "close_range_incentive", _own("NEW_CLOSING"))
    merged_unmoved(m)
    merged_physical(m)
    merged_posture(m)
    merged_hold(m)
    merged_water(m)
    for key, (_rule, mods) in _FIRE_CONTROL.items():
        for mod in mods:
            m.setattr(mod, _OWN_SPEC[key][1], _own(key))
    merged_bsteps(m)


def merged_bsteps(m) -> None:
    """Java's building steps in her search with the ``monkeypatch`` *m*
    (T-454): the control that the ``bsteps`` switch is load-bearing."""
    m.setattr(princess_paths, "_ground_start", _own("NEW_GROUND_START"))


def merged_water(m) -> None:
    """The merged Java's water estimates alone with the ``monkeypatch`` *m*:
    the old-record tests' control that the ``water`` switch is load-bearing
    (T-334 / T-351)."""
    m.setattr(princess_paths, "water_entry_odds", _own("NEW_WATER_ODDS"))
    m.setattr(princess_hazard, "hex_hazard", _own("NEW_HEX_HAZARD"))
    m.setattr(princess_hazard, "standing_hazard", _own("NEW_STANDING_HAZARD"))


def merged_hold(m) -> None:
    """The merged Java's position-hold credit alone with the ``monkeypatch``
    *m*: the old-record tests' control that the ``hold`` switch is
    load-bearing (T-331)."""
    m.setattr(princess, "position_hold_credit", _own("NEW_HOLD"))


def merged_physical(m) -> None:
    """The merged Java's physical path terms alone with the ``monkeypatch``
    *m*: the old-record tests' control that the ``physical`` switch is
    load-bearing (T-213)."""
    m.setattr(princess, "physical_context", _own("NEW_PHYS_CONTEXT"))
    m.setattr(princess, "my_physical_damage_of", _own("NEW_MY_PHYSICAL"))
    m.setattr(princess, "their_physical_threat", _own("NEW_THEIR_PHYSICAL"))


def merged_posture(m) -> None:
    """The merged Java's combat posture alone with the ``monkeypatch`` *m*
    (T-330)."""
    m.setattr(game_movement.MovementPhaseMixin, "princess_defends", _own("NEW_DEFENDS"))
    m.setattr(game_movement.MovementPhaseMixin, "princess_defends_preview", _own("NEW_DEFENDS_PREVIEW"))


def merged_unmoved(m) -> None:
    """The merged Java's unmoved-enemy discounts alone with the
    ``monkeypatch`` *m*: the old-record tests' control that the ``unmoved``
    switch is load-bearing (T-332)."""
    m.setattr(princess, "attacker_movement_damage_discount", _own("NEW_MOVE_DISCOUNT"))
    m.setattr(princess, "incoming_fire_terrain_discount", _own("NEW_TERRAIN_DISCOUNT"))


def merged_closing(m) -> None:
    """The merged Java's closing incentive alone (``princess.close_range_incentive``)
    with the ``monkeypatch`` *m*: the old-record tests' control that the
    ``closing`` switch is load-bearing (T-214)."""
    m.setattr(princess, "close_range_incentive", _own("NEW_CLOSING"))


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


# ---------------------------------------------------------------------------
# longrange (2026-12-16-port-longrange-destinations): Princess's long-range paths as the pre-merge Java
# found them. Kept apart from the switches above (``pre_merge_longrange``):
#
# * built with her unit paths, around the enemy hex those were found around
#   (``RoundPaths.calc_hex``), to the enemy's hex and ring whatever her
#   behaviour (the merged Java builds them at their first use, with the enemy
#   where it stands and, under MoveToContact, to her enemy heat map's hot
#   spots or the far edge: ``RoundPaths.search_hex``,
#   ``princess_longrange.first_use_paths``);
# * a ground step into water costs 1 more only when the path is no legal
#   move there (the merged Java: the forfeited running speed + 1 or 3 on every
#   step, ``_Search._wade``).
# ---------------------------------------------------------------------------

from megamek_gym.sim import princess_longrange as _lr  # noqa: E402

_OWN_SPEC.update({
    "NEW_SEARCH_HEX": (princess_paths.RoundPaths, "search_hex", princess_paths.__name__,
                       "RoundPaths.search_hex"),
    "NEW_FIRST_USE": (_lr, "first_use_paths", _lr.__name__, "first_use_paths"),
    "NEW_WADE": (_lr._Search, "_wade", _lr.__name__, "_Search._wade"),
    "NEW_NOTE_ILLEGAL": (_lr._Search, "_note_illegal", _lr.__name__, "_Search._note_illegal"),
})
for _key in ("NEW_SEARCH_HEX", "NEW_FIRST_USE", "NEW_WADE", "NEW_NOTE_ILLEGAL"):
    _in_force(_key)


def old_first_use_paths(behavior, long_paths, contact_paths):
    """Pre-merge: the paths found with her unit paths, the ring's."""
    return long_paths()


def old_note_illegal(self, n: dict) -> None:
    """Pre-merge ``BulldozerMovePath.addStep``: an illegal ground step's
    leveling cost, and 1 more for a water hex (a walker's)."""
    x, y = n["x"], n["y"]
    lev = _lr.leveling_cost(self.board, x, y, self.damage_at_1, self.run_mp)
    if lev > _lr.CANNOT_LEVEL:
        n["lev"] = {**n["lev"], (x, y): lev}
        n["to_level"] = n["to_level"] + ((x, y),)
        n["lev_total"] = sum(n["lev"].values())
    if self.board._depth[x][y] > 0:
        n["add"] = {**n["add"], (x, y): 1}
        n["add_total"] = sum(n["add"].values())


def _old_wade(self, n: dict, x: int, y: int) -> None:
    """Pre-merge: no cost on a legal step."""


def pre_merge_longrange(m) -> None:
    """The pre-merge Java's long-range search with the ``monkeypatch`` *m*
    (see the block above). A rule a test has already replaced stays."""
    if _in_force("NEW_SEARCH_HEX"):
        m.setattr(princess_paths.RoundPaths, "search_hex", princess_paths.RoundPaths.calc_hex)
    if _in_force("NEW_FIRST_USE"):
        m.setattr(_lr, "first_use_paths", old_first_use_paths)
    if _in_force("NEW_WADE"):
        m.setattr(_lr._Search, "_wade", _old_wade)
    if _in_force("NEW_NOTE_ILLEGAL"):
        m.setattr(_lr._Search, "_note_illegal", old_note_illegal)


def merged_longrange(m) -> None:
    """Undo ``pre_merge_longrange`` with the ``monkeypatch`` *m*: the old-record
    tests' control that the ``longrange`` switch is load-bearing."""
    m.setattr(princess_paths.RoundPaths, "search_hex", _own("NEW_SEARCH_HEX"))
    m.setattr(_lr, "first_use_paths", _own("NEW_FIRST_USE"))
    m.setattr(_lr._Search, "_wade", _own("NEW_WADE"))
    m.setattr(_lr._Search, "_note_illegal", _own("NEW_NOTE_ILLEGAL"))


# ---------------------------------------------------------------------------
# hot_spot (2026-12-16-port-small-terrain-terms, T-338's hot-spot half): the
# pre-merge ``HeatMap.getHotSpot`` set its bound to ``Coords.direction`` after
# the first nearer top-rated entry (HeatMap.java:373-380 of the pre-merge
# Java); the merged Java keeps the distance (:391-400). Her friendly
# heat-map anchor on the old-Java herding records (``pre_merge_hot_spot``).
# ---------------------------------------------------------------------------

from megamek_gym.sim import princess_heatmap as _hm  # noqa: E402

_OWN_SPEC["NEW_HOT_SPOT"] = (_hm.FriendlyHeatMap, "hot_spot", _hm.__name__, "FriendlyHeatMap.hot_spot")
_in_force("NEW_HOT_SPOT")


def old_hot_spot(self, test):
    """Pre-merge ``getHotSpot(test, true)``: the bound after a nearer entry
    is that entry's direction to *test*, not its distance."""
    items = self.activity.items()
    if not items or all(w == 0 for _, w in items):
        return None
    working = [k for k, w in items if w > 0]
    ratings = [self.rating(k) for k in working]
    top = max(ratings)
    shortest, best = 2 ** 31 - 1, None
    tx, ty = test
    for (x, y), r in zip(working, ratings):
        if r == top and shortest > _hm._hex_distance(x, y, tx, ty):
            best = (x, y)
            shortest = _hm.java_direction(x, y, tx, ty)
    return best


def pre_merge_hot_spot(m) -> None:
    """The pre-merge hot spot with the ``monkeypatch`` *m*; a test's own
    replacement stays."""
    if _in_force("NEW_HOT_SPOT"):
        m.setattr(_hm.FriendlyHeatMap, "hot_spot", old_hot_spot)


def merged_hot_spot(m) -> None:
    """Undo ``pre_merge_hot_spot``: the old-record tests' control."""
    m.setattr(_hm.FriendlyHeatMap, "hot_spot", _own("NEW_HOT_SPOT"))


# ---------------------------------------------------------------------------
# sprint_penalty (2026-12-16-port-small-terrain-terms, T-333's port): the
# pre-merge Java scored a sprint path's own damage against a moved enemy like
# any other path's and had no ``calculateSprintExposurePenalty``
# (``princess.sprint_forfeits_attacks`` / ``princess.sprint_exposure_penalty``;
# the merged Java: BasicPathRanker.java:874-883, :1010-1056). Its unmoved
# side (no movement discount) is the ``unmoved`` switch's.
# ---------------------------------------------------------------------------

_OWN_SPEC.update({
    "NEW_SPRINT_FORFEITS": (princess, "sprint_forfeits_attacks", princess.__name__,
                            "sprint_forfeits_attacks"),
    "NEW_SPRINT_PENALTY": (princess, "sprint_exposure_penalty", princess.__name__,
                           "sprint_exposure_penalty"),
})
for _key in ("NEW_SPRINT_FORFEITS", "NEW_SPRINT_PENALTY"):
    _in_force(_key)


def old_sprint_forfeits_attacks(move) -> bool:
    """Pre-merge: a sprint's own damage counts."""
    return False


def old_sprint_exposure_penalty(move, enemy_obs, enemy_has_moved, enemy_area) -> float:
    """Pre-merge: no sprint exposure penalty."""
    return 0.0


def pre_merge_sprint_penalty(m) -> None:
    """The pre-merge sprint scoring with the ``monkeypatch`` *m*; a test's own
    replacement stays."""
    if _in_force("NEW_SPRINT_FORFEITS"):
        m.setattr(princess, "sprint_forfeits_attacks", old_sprint_forfeits_attacks)
    if _in_force("NEW_SPRINT_PENALTY"):
        m.setattr(princess, "sprint_exposure_penalty", old_sprint_exposure_penalty)


def merged_sprint_penalty(m) -> None:
    """Undo ``pre_merge_sprint_penalty``: the old-record tests' control."""
    m.setattr(princess, "sprint_forfeits_attacks", _own("NEW_SPRINT_FORFEITS"))
    m.setattr(princess, "sprint_exposure_penalty", _own("NEW_SPRINT_PENALTY"))
