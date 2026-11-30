"""Princess's morale check, for the one thing it decides in the sim: which BV
weighs her move in her friendly heat map.

Java's ``Princess.initMovement`` calls ``checkMorale`` (``MoraleUtil
.checkMorale``, MoraleUtil.java:86-162) when each movement phase begins.
Nothing in Princess acts on a broken unit (``MoraleUtil.isUnitBroken`` has
no caller), but the check's BV ratio (``calcBvRatioMod``, :190-233) is the
only place that computes her own unit's Battle Value, and it skips a unit
that is broken: her unit's client object is new every round, so for a broken
unit ``retrieveBV()`` is -1 and ``HeatMap.getTeamWeightAdjustment`` falls
back to the initial BV (``Entity.getInitialBV``, the base BV), while an
unbroken unit is weighed with its current BV.

Per round, before anyone moves, with the units as they are then:

* BV ratio = her unbroken units' current BV / the enemies' current BV, a
  Java ``float``; ``>= 3`` -4, ``>= 2.5`` -3, ``>= 2`` -2, ``>= 1.5`` -1,
  ``>= 0.67`` 0, ``> 0.5`` +1, ``> 0.4`` +2, ``> 0.33`` +3, else +4;
* per unit: target 2 (6 for a broken unit, which rallies on a pass), + the
  damage level (``Entity.getDamageLevel``: crippled 4, heavy 3, moderate 2,
  light 1, none 0; 12 for a crippled unit under forced withdrawal, off in the
  harness), 12 or more breaks it; - 1 (gunnery 4 / piloting 5: regular),
  bravery and self-preservation index 5 (0 each), + the ratio's term; 12 or
  more breaks it, 2 or less passes without a roll; else 2d6 (``Compute.d6``,
  the dice: ``Game.rng``) below the target breaks it.

Pinned per round on the real Princess's logged checks
(``tests/test_princess_herding.py``). Crew hits are ``Unit.pilot_hits``
where the unit has them (pilot damage is on its way into the sim), else 0
(Java's light / moderate / heavy at 1 / 2 / 3 hits, crippled at 4).
"""
from __future__ import annotations

import struct

from megamek_gym.sim.battle_value import current_bv
from megamek_gym.sim.firing import d6
from megamek_gym.sim.unit import Location, Unit

_LIMBS = (Location.RL, Location.LL, Location.LA, Location.RA)
_TORSOS = (Location.CT, Location.LT, Location.RT)


def _crew_hits(u: Unit) -> int:
    return int(getattr(u, "pilot_hits", 0) or 0)


def _weapons_crippled_share(u: Unit) -> float:
    """``Mounted.isCrippled`` over ``getTotalWeaponList`` (the AMS included)."""
    t = u.template
    total = len(t.weapons) + (1 if t.has_ams else 0)
    bad = sum(u.weapon_inoperable(i) for i in range(len(t.weapons)))
    if t.has_ams:
        # usable rounds: none from a breached bin (getTotalAmmoOfType ->
        # getUsableShotsLeft); a breached AMS is crippled (``useless``)
        ammo = sum(n for i, (n, ab) in enumerate(zip(u.ammo_remaining, t.ammo))
                   if ab.weapon_name == "AMS" and not u.bin_breached(i))
        if (u.ams_destroyed or u.loc_destroyed[t.ams_location]
                or u.loc_breached(t.ams_location) or ammo < 1):
            bad += 1
    return bad / total if total else 0.0


def damage_level(u: Unit) -> int:
    """Java ``Mek.getDamageLevel(true)``."""
    t = u.template
    if u.is_crippled(_crew_hits(u)):
        return 4
    head = (u.armor[Location.HD][0] if not u.loc_destroyed[Location.HD] else -1) / t.armor[Location.HD][0]
    total = sum(max(u.armor[l][0], 0) + max(u.armor[l][1], 0) for l in Location if not u.loc_destroyed[l])
    total_o = sum(t.armor[l][0] + t.armor[l][1] for l in Location)
    armor_pct = total / total_o
    limbs = sum(u.armor[l][2] < t.armor[l][2] for l in _LIMBS)
    torsos = sum(u.armor[l][2] < t.armor[l][2] and u.armor[l][0] < 1 for l in _TORSOS)
    crew = _crew_hits(u)
    weapons = _weapons_crippled_share(u)
    if (head <= 0.33 or armor_pct <= 0.25 or limbs == 2 or torsos == 1 or u.engine_hits == 1
            or u.gyro_hits == 1 or crew == 3 or weapons >= 0.75):
        return 3
    if head <= 0.67 or armor_pct <= 0.5 or limbs == 1 or crew == 2 or weapons >= 0.5:
        return 2
    if (u.armor[Location.HD][0] < t.armor[Location.HD][0] or armor_pct <= 0.75 or crew == 1
            or weapons >= 0.5):
        return 1
    return 0


def _float32(v: float) -> float:
    return struct.unpack("f", struct.pack("f", v))[0]


def bv_ratio_mod(friendly: int, enemy: int) -> int:
    """``calcBvRatioMod``: ``(float) friendly / enemy`` against the thresholds."""
    if enemy == 0:
        ratio = float("nan") if friendly == 0 else float("inf")
    else:
        ratio = _float32(friendly / enemy)
    for bound, mod in ((3.0, -4), (2.5, -3), (2.0, -2), (1.5, -1), (0.67, 0)):
        if ratio >= bound:
            return mod
    for bound, mod in ((0.5, 1), (0.4, 2), (0.33, 3)):
        if ratio > bound:
            return mod
    return 4


def experience_mod(u: Unit) -> int:
    """``calcExperienceMod``: (gunnery + piloting) / 2 against 5.5 / 4.0 / 2.5."""
    avg = (u.template.gunnery + u.template.piloting) / 2.0
    if avg >= 5.5:
        return 0
    if avg >= 4.0:
        return -1
    if avg >= 2.5:
        return -2
    return -3


def check_morale(game) -> None:
    """Princess's morale check of this round's movement phase on *game*:
    updates ``game.princess_broken`` (opponent indices) and
    ``game.princess_round_bv`` (index -> the BV her heat map weighs the
    unit's move with this round)."""
    broken: set[int] = game.princess_broken
    opps = [(i, o) for i, o in enumerate(game.opp_units) if not o.destroyed and o.deployed]
    enemies = [u for u in (game.rl_unit,) if not u.destroyed and u.deployed]
    round_bv = {}
    friendly = 0
    for i, o in opps:
        if i not in broken:
            bv = current_bv(o)
            round_bv[i] = bv
            friendly += bv
    enemy = sum(current_bv(u) for u in enemies)
    bv_mod = bv_ratio_mod(friendly, enemy)
    forced = bool(getattr(game, "forced_withdrawal", False))
    for i, o in opps:
        rally = i in broken
        target = 6 if rally else 2
        target += 12 if (forced and o.is_crippled(_crew_hits(o))) else damage_level(o)
        if target >= 12:
            broken.add(i)
            continue
        target += experience_mod(o) + bv_mod          # bravery / self-preservation 5: 0
        if target >= 12:
            broken.add(i)
            continue
        if target <= 2:
            if rally:
                broken.discard(i)
            continue
        if d6(2, game.rng) < target:
            broken.add(i)
        elif rally:
            broken.discard(i)
    game.princess_round_bv = round_bv
