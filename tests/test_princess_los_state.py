"""Princess's line of sight in her moved-enemy estimates (``princess.los_as_they_stand``) against Java.

Java's ``BasicPathRanker.getCachedLos`` (BasicPathRanker.java:350-375) gives
her fire estimate and the enemy's (``calculateMyDamagePotential`` /
``calculateDamagePotential``, :389-398, :464-472) a line only where

* Java's precomputed table (``LosLookupTable``: standing meks on hex *floors*,
  ``LosEffects.prepLosAttackInfo``, LosEffects.java:401-407) has one, and
* ``LosEffects.calculateLOS`` with each entity's *current* height and elevation
  at the given hexes has one (LosEffects.java:563-631),

so a prone or submerged unit is scored as it lies, on every path. The
water-hazard fixture (``tests/data/princess_hazard_states.json.gz``) stores
Java's expected damage per ranked path (``RankedPath.getExpectedDamage``: her
fire + her kick estimate), which pins her direction path by path; the enemy's
direction shows in the ranks (``test_princess_hazard.SIM_DECISIONS``,
``test_princess_longrange``, ``test_princess_herding``).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_princess_hazard as T  # noqa: E402

from megamek_gym.sim import princess as P  # noqa: E402
from megamek_gym.sim.los import compute_los  # noqa: E402

ps = T.ps
_REAL = P.los_as_they_stand
_REAL_TABLE = P.java_table_los


def _expected_damage(variant: str | None = None, physical: bool = True) -> Counter:
    """Per stored ranked path of every compared decision with the RL unit
    moved: Java's expected damage against the sim's, by state class (both
    units standing on dry ground, or a unit prone / in water). *variant*: a
    rule changed on purpose (the controls). The records are the pre-merge
    Java's: her kick estimate as it scored it (``pre_merge``'s ``physical``
    switch, T-213 / T-350; *physical* False: the merged terms)."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    n = Counter()
    with pytest.MonkeyPatch.context() as mp:
        pre_merge_rules(mp, cover=False, jump_water=False, closing=False, physical=physical)
        from tests.sim_validation.pre_merge import pre_merge_longrange
        pre_merge_longrange(mp)  # the pre-merge long-range search (2026-12-16-port-longrange-destinations)
        if variant is not None:
            mp.setattr(P, "los_as_they_stand", _VARIANTS[variant])
        for d in T._fixture()[1]:
            if not (d["rl_moved"] or d["rl_immobile"]):
                continue
            skip, choice, opp, obs, _keys_fn = T._sim_decision(d)
            if skip:
                n["not compared"] += 1
                continue
            b = T._board(d["board"])
            rl_obs = T._units(d)[1].to_obs_dict()
            lying = (P.current_rel_height(obs, b), P.current_rel_height(rl_obs, b)) != (1, 1) or any(
                b.water_depth(u["x"], u["y"]) for u in (obs, rl_obs))
            cls = "a unit prone, in water or above its hex" if lying else "both standing on dry ground"
            sim: dict = {}
            for m, k in zip(choice.paths, choice.keys):
                sim.setdefault(ps.sim_path_key(m, opp, obs), set()).add(k[2])
            for packed, _steps, _rank, ed, _hz in d["ranked"]:
                if packed in sim:
                    hit = any(abs(e - float(ed)) <= 1e-9 for e in sim[packed])
                    n[f"{cls}: {'exact' if hit else 'off'}"] += 1
                    if not hit:
                        n[("off", T._ident(d))] += 1
    return n


def _standing(t, b, ax, ay, ar, tx, ty, tr, *heights):
    """The rule before 2026-11-30: the sim's standing table only."""
    return t.has_los(ax, ay, tx, ty)


_VARIANTS = {
    "the sim's standing table only": _standing,
    "the sim's surface table for Java's": lambda t, b, ax, ay, ar, tx, ty, tr, *h: (
        t.has_los(ax, ay, tx, ty) and (ar == tr == 1 and not (b.water_depth(ax, ay) or b.water_depth(tx, ty))
                                       or t.effects(ax, ay, b.elevation(ax, ay) + ar,
                                                    tx, ty, b.elevation(tx, ty) + tr)[0])),
    "no table, the current state only": lambda t, b, ax, ay, ar, tx, ty, tr, *h: t.effects(
        ax, ay, b.elevation(ax, ay) + ar, tx, ty, b.elevation(tx, ty) + tr)[0],
    "attacker and target heights swapped": lambda t, b, ax, ay, ar, tx, ty, tr, ah=1, th=1: _REAL(
        t, b, ax, ay, tr, tx, ty, ar, th, ah),
    "the attacker standing": lambda t, b, ax, ay, ar, tx, ty, tr, ah=1, th=1: _REAL(
        t, b, ax, ay, 1, tx, ty, tr, 1, th),
    "the target standing": lambda t, b, ax, ay, ar, tx, ty, tr, ah=1, th=1: _REAL(
        t, b, ax, ay, ar, tx, ty, 1, ah, 1),
}

# Stored ranked paths of the compared moved-enemy decisions (hazard fixture),
# Java's expected damage against the sim's. The 4 off: BattleForce 2 pondarm
# Jenner seed 2 round 8 (both units in the pond, Java 12.292 = sim 12.88 -
# 0.588): off under every variant of the line of sight -- another term (not
# traced). Before the port (the sim's standing table) 2,541 paths were off
# (131 of them with both units on dry ground: paths ending in Downtown's
# depth-2 hex, Java's floor table) and 42 decisions were not compared (their
# behaviour not Java's); with the surface table in place of Java's floor table
# 185 (the 131 among them). Measured on branch princess-los-state's base
# (eb14930); on batch-1201, with the hazard fixture harness's RL jump jets
# matched to Java's (60a74d5) and her prone-start water roll (dc910b4), 16
# more prone / in-water paths are exact (12,531 -> 12,547) and the controls
# report 6 / 6 / 4 more paths off: the same 4 off. With the deck-to-water
# rule (rl-list-legal, movement._deck_water_steps) 37 more paths of units on
# dry ground are compared (decisions whose unit paths became Java's), all exact.
# With the buildings line merged (buildings-on-batch, 2026-12-01) her line of
# sight reads each unit's own elevation (``current_rel_height``): a mek on a
# roof is drawn on it (Java's heights; before, on the hex surface), so 375
# paths of decisions with a unit on a Downtown roof moved from the first class
# to the second (rel != 1), all still exact (21,613 / 12,547 before).
# The 4 paths off are exact since 2026-12-07: the other term was the
# harness's -- ``reconstruct_unit`` did not give a rebuilt unit its leg
# actuator hits one by one, which her kick guesses read (the RL Jenner's
# damaged leg); every control reports those 4 paths no longer. 29 more paths
# compared since the success-probability cache is filled in validatePaths
# order (2026-12-15: paths a dropped walk's roll had pushed under her fall
# tolerance are ranked), all exact. 5 more decisions compared since her
# long-range ground search never steps into water with a leg's armor gone
# (2026-12-16-port-small-terrain-terms; 117 more paths), all exact. More paths
# compared since her search takes Java's building steps (T-454,
# 2026-12-16-port-success-probability: the decisions whose unit paths became
# Java's; 187 / 39 more), all exact.
EXPECTED_DAMAGE = {
    "both standing on dry ground: exact": 21454,
    "a unit prone, in water or above its hex: exact": 13082,
    "not compared": 2,
}


# Stored paths off under the merged Java's physical terms (the old-record
# control, ``test_the_merged_physical_rule_differs``)
MERGED_PHYSICAL_OFF = {"both standing on dry ground: off": 462,
                       "a unit prone, in water or above its hex: off": 437}
# Stored paths off (both classes) under each control
CONTROLS = {
    "the sim's standing table only": 2546,
    "the sim's surface table for Java's": 181,
    # 185 before the buildings line: the variant now draws a unit on a roof at
    # its roof (no floor table to gate it), 55 more paths off
    "no table, the current state only": 236,
    "attacker and target heights swapped": 500,
    "the attacker standing": 2013,
    "the target standing": 376,
}


class TestAgainstJava:
    def test_expected_damage_of_the_stored_paths(self):
        assert dict(_expected_damage()) == EXPECTED_DAMAGE

    def test_the_merged_physical_rule_differs(self):
        """Under the merged Java's physical path terms (T-213) the pre-merge
        records no longer replay as pinned: the ``physical`` switch is
        load-bearing."""
        got = _expected_damage(physical=False)
        off = {k: v for k, v in got.items() if isinstance(k, str) and k.endswith(": off")}
        assert off == MERGED_PHYSICAL_OFF

    @pytest.mark.parametrize("variant", sorted(_VARIANTS))
    def test_control(self, variant):
        """Each rule changed is reported: stored paths off (``CONTROLS``;
        the port: 4)."""
        got = _expected_damage(variant)
        off = sum(v for k, v in got.items() if isinstance(k, str) and k.endswith(": off"))
        assert off == CONTROLS[variant]


def _board(name=T.BATTLEFORCE):
    return T._board(name)


class TestRules:
    def test_dry_and_standing_is_the_table(self):
        """Both units standing on dry ground: the sim's standing table, pair
        for pair (Woodland, every pair from one hex row)."""
        b, t = T._board(T.WOODLAND), T._los(T.WOODLAND)
        for ax in range(b.width):
            for tx in range(b.width):
                for ty in range(b.height):
                    assert _REAL(t, b, ax, 8, 1, tx, ty, 1) == t.has_los(ax, 8, tx, ty)

    def test_javas_table_puts_meks_on_hex_floors(self):
        """Java's table: a standing mek on the floor of a water hex (its top at
        the surface in depth 1, below it in depth 2), drawn without the water
        rules; the sim's table on dry pairs."""
        b, t = T._board(T.DOWNTOWN), T._los(T.DOWNTOWN)
        n = Counter()
        for x in range(b.width):
            for y in range(b.height):
                if (x, y) == (7, 8):
                    continue
                java = _REAL_TABLE(t, b, 7, 8, x, y)
                assert java == compute_los(b, 7, 8, x, y, b.elevation(7, 8) - 2 + 1,
                                           b.elevation(x, y) - b.water_depth(x, y) + 1, False)
                n[(t.has_los(7, 8, x, y), java)] += 1
                if not b.water_depth(x, y):
                    assert _REAL_TABLE(t, b, 6, 8, x, y) == t.has_los(6, 8, x, y)
        # the depth-2 hex (271 other hexes): the floor table keeps 6 of the
        # surface table's 65 lines and adds none
        assert dict(n) == {(False, False): 206, (True, False): 59, (True, True): 6}

    def test_a_unit_lying_in_water_is_submerged(self):
        """A mek lying in depth-1 water has its top below the surface: no line
        to or from a unit on land (LosEffects.java:787-793) on any path,
        also those that stand her up; standing in it, the line is there."""
        b, t = _board(), T._los(T.BATTLEFORCE)
        lying = P.current_rel_height({"x": 4, "y": 14, "prone": True}, b)
        standing = P.current_rel_height({"x": 4, "y": 14, "prone": False}, b)
        assert (lying, standing) == (-1, 0)
        for tx, ty in ((7, 14), (6, 12), (8, 10)):
            if not t.has_los(4, 14, tx, ty):
                continue
            assert not P.los_as_they_stand(t, b, 4, 14, lying, tx, ty, 1)
            assert not P.los_as_they_stand(t, b, tx, ty, 1, 4, 14, lying)
            assert P.los_as_they_stand(t, b, 4, 14, standing, tx, ty, 1)

    def test_her_current_state_is_read_at_every_end_hex(self):
        """Her height above the hex is the one she has now, wherever the path
        ends: lying on dry ground she is drawn lying at every end hex."""
        b = _board()
        her = {"x": 8, "y": 10, "prone": True}
        assert P.current_rel_height(her, b) == 0
        assert P.current_rel_height(dict(her, prone=False), b) == 1
        # ... and the score reads it once per decision (cache "rel")
        cache = {"bias": 0, "mine": {}, "theirs": {}}
        move = {"dest_x": 8, "dest_y": 9, "facing": 0, "mp_used": 1}
        en = {"x": 8, "y": 5, "facing": 3, "weapons": [], "prone": False}
        P.score_move_parts(move, dict(her, weapons=[], armor=[], facing=0), en, b, b.to_obs_hexes(),
                           T._los(T.BATTLEFORCE), True, None, cache=cache)
        assert cache["rel"] == (0, 1, False, 0, 1)

    def test_each_direction_at_its_own_heights(self):
        """Her fire and the enemy's, each with each unit's height at its own
        hex. Java: her direction is ``calculateLOS(attacker = her unit at the
        end hex, target = the enemy)``, the enemy's ``calculateLOS(attacker =
        the enemy, target = her unit at the end hex)``; the attacker's top at
        ``getHeight() + getElevation() + level`` and the target's at
        ``relHeight() + level`` (LosEffects.java:642-653), the same for a mek
        (``Entity.getHeight() = height()``, Entity.java:1941). An intervening
        hill blocks when higher than both tops, or than the top of a unit it is
        adjacent to (``losForCoords``, LosEffects.java:1345-1347).

        BattleForce 2: her unit lying (top at level + 0) at the end hex (2,0),
        level 0; the enemy standing at (2,2), level 1 (top 2); between them
        (2,1), level 1, adjacent to both. Her top 0 < 1 and the hill is
        adjacent to her: no line either way. With the heights on the wrong
        hexes (her standing, the enemy lying: tops 1 and 1) the hill blocks
        nothing and both directions have a line.

        The two directions are equal: for two meks with TacOps partial cover
        off (``GameOptions``: default false; the harness leaves it) Java's
        line of sight is symmetric under swapping attacker and target with
        their heights, and so is the floor table, so ``theirs = mine`` is not a
        distinguishable mutation; the heights on the wrong hexes are (and the
        ``"attacker and target heights swapped"`` control)."""
        b, t = _board(), T._los(T.BATTLEFORCE)
        assert (b.elevation(2, 0), b.elevation(2, 1), b.elevation(2, 2)) == (0, 1, 1)
        assert not any(b.water_depth(x, y) for x, y in ((2, 0), (2, 1), (2, 2)))
        her = {"x": 6, "y": 3, "prone": True, "weapons": [], "armor": [], "facing": 0}
        en = {"x": 2, "y": 2, "facing": 3, "weapons": [], "prone": False}
        assert (P.current_rel_height(her, b), P.current_rel_height(en, b)) == (0, 1)
        cache = {"bias": 0, "mine": {}, "theirs": {}}
        P.score_move_parts({"dest_x": 2, "dest_y": 0, "facing": 3, "mp_used": 4}, her, en, b,
                           b.to_obs_hexes(), t, True, None, cache=cache)
        # (her line, the enemy's line) at the end hex: none, none
        assert cache["los"][(2, 0)] == (False, False)
        # the floor table has a line both ways: the heights decide
        assert P.java_table_los(t, b, 2, 0, 2, 2) and P.java_table_los(t, b, 2, 2, 2, 0)
        # each direction from Java's rule: attacker / target tops at level + height
        assert compute_los(b, 2, 0, 2, 2, 0 + 0, 1 + 1) is False
        assert compute_los(b, 2, 2, 2, 0, 1 + 1, 0 + 0) is False
        # the heights on the wrong hexes: a line both ways
        assert P.los_as_they_stand(t, b, 2, 0, 1, 2, 2, 0)
        assert P.los_as_they_stand(t, b, 2, 2, 0, 2, 0, 1)

    def test_enemy_on_a_deck_over_water_is_not_the_table(self):
        """``rel_is_table``'s enemy-water clause is not implied by its height:
        a mek standing on the bridge deck at elevation 0 over depth-1 water
        (BattleForce 2 (2,6)) stands 1 above the hex level, yet Java's table
        puts it on the hex floor, so the score must not take the sim's surface
        table for it."""
        b = _board()
        en = {"x": 2, "y": 6, "prone": False}
        assert b.on_bridge_deck(2, 6) and b.bridge_elev(2, 6) == 0 and b.water_depth(2, 6) == 1
        assert P.current_rel_height(en, b) == 1
        assert not P.rel_is_table({"x": 5, "y": 6, "prone": False}, en, b)

    def test_los_at_is_effects(self):
        """``LosTable.los_at`` (her line of sight, ``los_as_they_stand``) =
        ``LosTable.effects(...)[0]`` (BattleForce 2, every pair from one hex
        row, every pair of heights above the level that occur on the board;
        the whole of the five boards checked once, entry 2026-11-30)."""
        b, t = _board(), T._los(T.BATTLEFORCE)
        rels = sorted({P.current_rel_height({"x": x, "y": y, "prone": pr}, b)
                       for x in range(b.width) for y in range(b.height) for pr in (False, True)})
        assert rels == [-1, 0, 1]   # prone in depth 1; standing in it or lying on land; standing on land or the deck
        n = Counter()
        for ax in range(b.width):
            for tx in range(b.width):
                for ty in range(b.height):
                    for ra in rels:
                        for rt in rels:
                            sa, st = b.elevation(ax, 14) + ra, b.elevation(tx, ty) + rt
                            got = t.los_at(ax, 14, sa, tx, ty, st)
                            assert got is t.effects(ax, 14, sa, tx, ty, st)[0]
                            assert got is t.los_at(ax, 14, sa, tx, ty, st)
                            n[got] += 1
        assert n[True] and n[False]


class TestInsideBuildings:
    """A unit inside a building (buildings step B2: ground floor, prone,
    basement) in her line of sight: Java's ``getCachedLos`` ->
    ``calculateLOS`` draws each unit at ``getElevation() + getHeight()``
    above the hex level (LosEffects.java:642-653), its own elevation, not the
    roof; and when both tops are inside a building at the given hexes the
    line is the one with ``thruBldg`` (``losStraight`` / ``losDivided``,
    LosEffects.java:962-977, 1016-1031; ``los.java_los``)."""

    @staticmethod
    def _tall(b, storeys: int):
        return next((x, y) for x in range(b.width) for y in range(b.height)
                    if b._bldg_cf[x][y] > 0 and b._bldg_elev[x][y] == storeys)

    def test_rel_height_is_the_units_own_elevation(self):
        """Downtown, a 4-storey building hex: standing on its ground floor
        (the observation's ``elevation`` 0) the top is 1 above the level,
        prone 0, on the roof 5; without an ``elevation`` the hex puts the unit
        on the roof. Control: the hex reading (``los.los_height``, the rule
        before 2026-12-01) gives 5 for the unit inside."""
        from megamek_gym.sim.los import los_height
        b = T._board(T.DOWNTOWN)
        x, y = self._tall(b, 4)
        inside = {"x": x, "y": y, "prone": False, "elevation": 0}
        assert P.current_rel_height(inside, b) == 1
        assert P.current_rel_height(dict(inside, prone=True), b) == 0
        assert P.current_rel_height(dict(inside, elevation=4), b) == 5
        assert P.current_rel_height({"x": x, "y": y, "prone": False}, b) == 5
        assert los_height(b, x, y, False) - b.elevation(x, y) == 5        # control
        # the score reads it (cache "rel"), and the shortcut to the sim's
        # standing table is off with the enemy inside the building
        cache = {"bias": 0, "mine": {}, "theirs": {}}
        her = {"x": 8, "y": 8, "prone": False, "facing": 0, "weapons": [], "armor": []}
        en = dict(inside, facing=3, weapons=[])
        assert not b._bldg_cf[8][8]
        P.score_move_parts({"dest_x": 8, "dest_y": 8, "facing": 0, "mp_used": 0}, her, en, b,
                           b.to_obs_hexes(), T._los(T.DOWNTOWN), True, None, cache=cache)
        assert cache["rel"] == (1, 1, False, 1, 1)
        assert P.rel_is_table(her, dict(inside, x=8, y=8), b)       # control: outside

    def test_both_inside_is_javas_line_through_the_building(self):
        """Both tops inside a building at the given hexes: her line is
        ``java_los`` with ``thruBldg`` (``LosTable.effects_inside``), not the
        plain line at the two heights. On Downtown, units at elevation 0
        (standing or prone) on every pair of building hexes where both tops are
        inside: the two rules differ on 44 directed pairs (Java's line sees
        through its own building where the plain line is blocked), equal on the
        rest; outside the both-inside case the plain line."""
        from megamek_gym.sim.los import java_los, los_in_building
        b, t = T._board(T.DOWNTOWN), T._los(T.DOWNTOWN)
        hs = [(x, y) for x in range(b.width) for y in range(b.height) if b._bldg_cf[x][y] > 0]
        n = Counter()
        for ax, ay in hs:
            for tx, ty in hs:
                if (ax, ay) == (tx, ty):
                    continue
                for ah in (0, 1):
                    for th in (0, 1):
                        got = P.los_as_they_stand(t, b, ax, ay, ah, tx, ty, th, ah, th)
                        a_abs, t_abs = b.elevation(ax, ay) + ah, b.elevation(tx, ty) + th
                        plain = (P.java_table_los(t, b, ax, ay, tx, ty)
                                 and t.los_at(ax, ay, a_abs, tx, ty, t_abs))
                        if not (los_in_building(b, ax, ay, ah) and los_in_building(b, tx, ty, th)):
                            assert got == plain
                            continue
                        java = (P.java_table_los(t, b, ax, ay, tx, ty) and java_los(
                            b, ax, ay, a_abs, ah, tx, ty, t_abs, th, both_inside=True).has_los())
                        assert got == java
                        n[(got, plain)] += 1
        # the control: the plain line differs on 44 pairs (so the branch is
        # what makes these Java's)
        assert n[(True, False)] == 44 and n[(False, True)] == 0
        assert n[(True, True)] and n[(False, False)]
