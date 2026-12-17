"""Hull breach: a mek's location under water floods when it has no armor left
or when damage to it rolls 10+.

Port of Java ``TWGameManager.doSetLocationsExposure`` (TWGameManager.java:
8394-8453), ``breachCheck`` (:23320-23434) and ``breachLocation``
(:23446-23561) for the sim's biped meks under the harness's options (no
vacuum, no HarJel, no ammunition dumping, no surface vessels, TW armor).

**Exposure** (``Unit.loc_status``, Java ``Entity.exposure[]``).  Java sets it

* at deployment (DeploymentProcessor.java:356),
* at every step of a move (MovePathHandler.java:3019, after the step's
  water-entry roll, :2973-2987; a jump step sets every location NORMAL) and
  once more when the move is over (:1076),
* in a fall: every location WET between the surface damage and the water
  damage, then for the hex fallen in (TWGameManager.java:24707-24723),

and nowhere else a sim rule reaches (a displacement, :9285, and a grapple,
:14381, are not sim rules).  A skid does not set it (``processSkid``): the
unit keeps the statuses of the hex it fell in until its move is over.

In water below the surface (``elevation < 0``: not on a bridge deck), a
standing mek in depth 1 has its legs WET and everything else NORMAL; a prone
mek, or any mek in depth 2+, is WET everywhere (``relHeight() < 0``).  Out of
the water everything is NORMAL.  A breached location stays BREACHED
(``Entity.setLocationStatus``, Entity.java:4230-4234).

**The check** (``breach_check``) is made for a WET location only

* when exposure is set, without dice (Java's ``hex != null``): the location
  is breached if it has no armor (front, or rear on a torso);
* after every application of damage to the location (TWDamageManager.java:
  1149: weapon, kick / punch, fall, ammunition explosion; once per location
  of a transfer chain, after the armor and structure are marked off and
  before the location's critical-hit rolls, :1146-1152 → ``dealSpecialCritEffects``,
  the head hit's pilot damage and ``destroyLocation``): 2d6, breached on 10+
  while front (and, on a torso, rear) armor is left; breached without a roll
  when it is not.

**A breach** (``breach_location``): every mount of the location is breached
(weapons, ammunition bins, heat sinks, jump jets, the AMS) and every critical
slot; a standing mek's leg queues a piloting roll per actuator slot that was
still hittable (+1 upper leg / lower leg / foot, +0 hip); a center-torso
breach destroys the unit (the crew abandons it), a head breach kills the
pilot with it; breached engine slots are engine hits (three destroy the
unit); a side torso takes its arm with it.  A location already destroyed
(``getInternal(loc) < 0``) or breached is skipped.

How the sim's state carries it (``Unit``):

* mounts: ``Unit.weapon_breached`` / ``bin_breached`` /
  ``loc_breached(ams_location)`` are read where Java reads ``isBreached`` /
  ``useless``; ``weapon_destroyed`` and ``ammo_remaining`` keep Java's
  ``isDestroyed`` and ``getBaseShotsLeft`` (a breached slot can still take a
  critical hit; a breached bin still explodes);
* critical-slot state that Java reads through ``getGoodCriticalSlots`` /
  ``getBadCriticalSlots`` / ``getHitCriticalSlots`` / ``hasWorkingSystem``,
  all of which count a breached slot as not working (Entity.java:5592-5615,
  5763-5775): the sim's flags are set (hip, leg and arm actuators, engine
  slots, jump jets, heat-sink slots, head and gyro slots) and each slot that
  was still hittable goes to ``Unit.spent_slots`` under a ``breached:`` label,
  because ``CriticalSlot.isHittable()`` does not look at the breach flag
  (CriticalSlot.java:161-163): a later critical hit can land on it.
"""

from __future__ import annotations

import random

from megamek_gym.sim.unit import LOC_NAMES, Location, Unit

# Java ILocationExposureStatus (ILocationExposureStatus.java:40-45)
BREACHED = -1
NORMAL = 0
WET = 2

#: 2d6 needed to breach an armored wet location hit by damage
#: (TWGameManager.java:23346: ``int target = 10``; no trace atmosphere, no
#: surface vessel, no HarJel II / III, no impact-resistant armor)
BREACH_TARGET = 10

_TORSOS = (Location.CT, Location.RT, Location.LT)
_LEGS = (Location.RL, Location.LL)
_ARM_OF = {Location.RT: Location.RA, Location.LT: Location.LA}


def _set_status(unit: Unit, loc: Location, status: int) -> None:
    """Java ``Entity.setLocationStatus(loc, status)``: "can't change BREACHED
    status" (Entity.java:4230-4234)."""
    if unit.loc_status[loc] > BREACHED:
        unit.loc_status[loc] = status


def water_depth_below(unit: Unit, board) -> int:
    """Depth of the water the unit stands or lies in at its hex; 0 out of the
    water and on a bridge deck (Java ``hex.terrainLevel(WATER) > 0 &&
    elevation < 0``, TWGameManager.java:8401: a unit on a deck is at the deck's
    elevation)."""
    if board.on_bridge_deck(unit.x, unit.y):
        return 0
    return board.water_depth(unit.x, unit.y)


def set_locations_exposure(unit: Unit, depth: int, prone: bool | None = None) -> None:
    """Java ``doSetLocationsExposure(entity, hex, false, elevation)``
    (TWGameManager.java:8394-8453) for a mek *depth* levels of water deep
    (``water_depth_below``; 0: not in water), with the unit's current prone
    state: sets every location's status and checks each WET one for a breach
    by exposure (no dice).

    *prone* overrides ``unit.prone`` for the call (the steps of a move: the
    unit is up there, MovePathHandler.java:3135; since 2026-12-17 the sim's flag
    says so too after a successful get-up roll, so the override is a guard)."""
    if prone is not None and prone != unit.prone:
        was = unit.prone
        unit.prone = prone
        try:
            set_locations_exposure(unit, depth)
        finally:
            unit.prone = was
        return
    if depth > 0:
        if not unit.prone and depth <= 1:
            # :8405-8419: everything NORMAL, the legs WET, then the right
            # leg's check and the left leg's
            for loc in Location:
                _set_status(unit, loc, NORMAL)
            for loc in _LEGS:
                _set_status(unit, loc, WET)
            for loc in _LEGS:
                breach_check(unit, loc)
        else:
            # :8430-8442: relHeight() < 0 (prone: height 0; depth 2+: the
            # head is under), every location WET and checked in turn
            for loc in Location:
                _set_status(unit, loc, WET)
                breach_check(unit, loc)
    else:
        # :8444-8451
        for loc in Location:
            _set_status(unit, loc, NORMAL)


def set_all_wet(unit: Unit) -> None:
    """Java ``doEntityFall``: every location WET before the water damage of a
    fall into water (TWGameManager.java:24707-24711); no check here."""
    for loc in Location:
        _set_status(unit, loc, WET)


def set_all_normal(unit: Unit) -> None:
    """A jump step: ``doSetLocationsExposure(.., isJump = true, ..)`` sets
    every location NORMAL (TWGameManager.java:8401, :8444-8451)."""
    for loc in Location:
        _set_status(unit, loc, NORMAL)


def _armored(unit: Unit, loc: Location) -> bool:
    """``entity.getArmor(loc) > 0 && entity.getArmor(loc, true) > 0``
    (TWGameManager.java:23362-23363): front armor, and rear armor where the
    location has it (a torso, Mek.hasRearArmor, Mek.java:1763-1765; elsewhere
    ``getArmor(loc, true)`` is the front armor, Mek.java:1779-1784)."""
    if unit.armor[loc][0] <= 0:
        return False
    return loc not in _TORSOS or unit.armor[loc][1] > 0


def breach_check(unit: Unit, loc: Location, rng=None, from_damage: bool = False) -> bool:
    """Java ``breachCheck(entity, loc, hex)`` (TWGameManager.java:23320-23434).

    *from_damage* is Java's ``hex == null`` (the check after damage,
    TWDamageManager.java:1149): only then are dice rolled, 2d6 against 10,
    and only while the location has armor left.  Without armor the location
    is breached in either kind of check.  Nothing happens to a location that
    is not WET (:23341).  Returns whether the location was breached by this
    call.

    *rng*: the dice of the roll.  Java always rolls here (``Compute.rollD6``,
    :23395), so there is no call without dice: None is the module generator,
    as for every roll of ``firing`` (``firing.d6``: ``rng or random``) — the
    callers that take an optional generator themselves (``firing.apply_damage``,
    ``firing._apply_critical_choice``) pass theirs on as it is.
    """
    loc = Location(loc)
    if unit.loc_status[loc] <= NORMAL:
        return False
    armored = _armored(unit, loc)
    roll = 0
    if armored and from_damage:
        r = rng or random
        roll = r.randint(1, 6) + r.randint(1, 6)            # Compute.rollD6(2), :23395
        unit.breach_log.append({
            "kind": "roll", "loc": LOC_NAMES[loc], "cause": "damage",
            "target": BREACH_TARGET, "roll": roll, "success": roll >= BREACH_TARGET})
    if roll >= BREACH_TARGET or not armored:                 # :23412-23419
        return breach_location(unit, loc, "damage" if from_damage else "exposure")
    return False


def breach_location(unit: Unit, loc: Location, cause: str) -> bool:
    """Java ``breachLocation(entity, loc, hex, false)`` (TWGameManager.java:
    23446-23561).  Returns False for a location already destroyed or breached
    (:23450-23453)."""
    loc = Location(loc)
    # ``getInternal(loc) < 0``: destroyed (doomed, destroyed or blown off). A
    # location whose structure the current hit took to 0 is not destroyed yet
    # (``destroyLocation`` follows the check, TWDamageManager.java:1166-1168)
    # and is breached first.
    if unit.loc_destroyed[loc] or unit.loc_status[loc] < NORMAL:
        return False
    unit.breach_log.append({"kind": "breach", "loc": LOC_NAMES[loc], "cause": cause})
    dying = unit.armor[loc][2] <= 0
    spent = unit.spent_slots.setdefault(loc, [])

    # --- mounts (:23478-23482). Weapons, bins and equipment are read through
    # Unit.weapon_breached / bin_breached / loc_breached; their slots stay in
    # the critical pool as they are. Heat sinks and jump jets:
    dhs = unit.template.dhs_slots
    hs_slots = unit.heat_sink_slots_remaining.get(loc, 0)
    if hs_slots > 0:
        unit.breached_sinks[loc] = unit.breached_sinks.get(loc, 0) + hs_slots // dhs
        unit.heat_sink_slots_remaining[loc] = 0
        spent.extend(["breached:heat_sink"] * hs_slots)
    # a jet only hit this phase is useless now too (isOperable)
    unit.jets_hit_this_phase.pop(loc, None)
    jj = unit.jump_jets_remaining.get(loc, 0)
    if jj > 0:
        unit.breached_jets[loc] = unit.breached_jets.get(loc, 0) + jj
        unit.jump_jets_remaining[loc] = 0
        spent.extend(["breached:jump_jet"] * jj)

    # --- critical slots (:23484-23510)
    if loc in _LEGS:
        i = 0 if loc == Location.RL else 1
        # "for every undamaged actuator destroyed by breaching, we make a
        # PSR": slot order hip, upper leg, lower leg, foot; a mek that can
        # fall (``canFall(true)``: not prone, Mek.java:1365-1367)
        can_fall = not unit.prone
        if not unit.hip_hits[i]:
            unit.hip_hits[i] = True
            spent.append("breached:hip")
            if can_fall:
                unit.pending_psrs.append(("hip actuator hit", 0))
        for name, flags in (("upper_leg", unit.upper_leg_destroyed),
                            ("lower_leg", unit.lower_leg_destroyed),
                            ("foot", unit.foot_destroyed)):
            if not flags[i]:
                flags[i] = True
                unit.leg_actuator_hits[i] = min(3, unit.leg_actuator_hits[i] + 1)
                spent.append(f"breached:{name}")
                if can_fall:
                    unit.pending_psrs.append(("leg/foot actuator hit", 1))
        # a breached slot is "bad" at once (getBadCriticalSlots,
        # Entity.java:5599-5601), also one a critical hit only "hit" earlier
        # in this phase
        unit.hip_hit_this_phase[i] = False
        unit.leg_actuator_hits_this_phase[i] = 0
        unit.leg_slots_hit_this_phase[i] = set()
    elif loc in (Location.RA, Location.LA):
        i = 0 if loc == Location.RA else 1
        t = unit.template
        for name, flags, present in (
                ("shoulder", unit.shoulder_destroyed, True),
                ("upper_arm", unit.upper_arm_destroyed, True),
                ("lower_arm", unit.lower_arm_destroyed, t.has_lower_arm[i]),
                ("hand", unit.hand_destroyed, t.has_hand[i])):
            if present and not flags[i]:
                flags[i] = True
                spent.append(f"breached:{name}")
    elif loc in (Location.RT, Location.LT):
        side = unit.template.engine_side_slots
        lost = side - unit.engine_slot_hits.get(loc, 0)
        if side and lost > 0:
            unit.engine_slot_hits[loc] = side
            unit.engine_hits += lost
            spent.extend(["breached:engine"] * lost)
    elif loc == Location.CT:
        lost = 6 - unit.engine_slot_hits.get(loc, 0)
        if lost > 0:
            spent.extend(["breached:engine"] * lost)
            unit.engine_slot_hits[loc] = 6
            unit.engine_hits += lost
        gyro = max(0, 4 - unit.gyro_hits)
        if gyro:
            unit.gyro_hits = 4
            spent.extend(["breached:gyro"] * gyro)
    elif loc == Location.HD:
        ls_slots = 1 if unit.template.cockpit_modifier > 0 else 2
        ls = max(0, ls_slots - unit.life_support_hits)
        if ls:
            unit.life_support_hits = ls_slots
            spent.extend(["breached:life_support"] * ls)
        sensors = max(0, 2 - unit.sensor_hits)
        if sensors:
            unit.sensor_hits = 2
            spent.extend(["breached:sensors"] * sensors)

    # --- "Check location for engine/cockpit breach" (:23512-23530)
    if loc == Location.CT:
        unit.destroyed = True               # destroyEntity(entity, "hull breach")
        unit.abandon()                      # shouldAutoEjectOnDestruction: abandonEntity
    if loc == Location.HD:
        unit.kill_crew()                    # entity.getCrew().setDoomed(true)
        unit.destroyed = True

    # --- :23532-23536
    unit.loc_status[loc] = BREACHED

    # --- "Did the hull breach destroy the engine?" (:23538-23551)
    if unit.engine_hits >= 3 and not unit.destroyed:
        unit.destroyed = True
        unit.abandon()

    # --- the arm goes with its side torso (:23553-23558). When the torso's
    # structure is gone its arm has just been blown off
    # (TWDamageManager.java:953-965: ``getInternal`` is negative) or was
    # destroyed before: ``loc_destroyed`` / *dying* skip it.
    arm = _ARM_OF.get(loc)
    if arm is not None and not dying:
        breach_location(unit, arm, cause)
    return True


def on_breached_slot_hit(unit: Unit, loc: Location, label: str) -> None:
    """A critical hit on a slot of a breached location that was still
    hittable (``Unit.spent_slots`` label ``breached:<what>``).  Java
    ``applyCriticalHit`` marks the slot hit and runs the slot's effect
    (TWGameManager.java:20186-20215, ``applyMekSystemCritical`` :20380-20520,
    ``applyEquipmentCritical``):

    * a leg actuator queues its piloting roll again (+2 hip, +1 the others;
      :20464-20520, ``canFall(true)`` is checked when the rolls are resolved
      here as for every trigger);
    * a heat sink / jump jet mount becomes destroyed: it leaves the "breached
      and not destroyed" count, a sink joins ``heat_sinks_destroyed``
      (``Mek.damagedHeatSinks``); capacity and jump MP do not change;
    * an engine, gyro, head or arm-actuator slot: nothing more (the slot was
      already counted as hit by ``getHitCriticalSlots``).
    """
    what = label.split(":", 1)[1]
    if what == "hip":
        unit.pending_psrs.append(("hip actuator hit", 2))
    elif what in ("upper_leg", "lower_leg", "foot"):
        unit.pending_psrs.append(("leg actuator hit", 1))
    elif what == "heat_sink":
        if unit.breached_sinks.get(loc, 0) > 0:
            unit.breached_sinks[loc] -= 1
            unit.heat_sinks_destroyed += 1
            # the sink's other slots (a double sink has three) stay hittable
            # and do nothing more
            dhs = unit.template.dhs_slots
            slots = unit.spent_slots.get(loc, [])
            for _ in range(dhs - 1):
                if "breached:heat_sink" in slots:
                    slots[slots.index("breached:heat_sink")] = "heat_sink"
    elif what == "jump_jet":
        if unit.breached_jets.get(loc, 0) > 0:
            unit.breached_jets[loc] -= 1


def on_location_destroyed(unit: Unit, loc: Location) -> None:
    """A breached location is destroyed: its sinks and jets are destroyed
    mounts now (``Entity.destroyLocation`` sets them hit), no longer "breached
    and not destroyed"."""
    n = unit.breached_sinks.pop(loc, 0)
    if n:
        unit.heat_sinks_destroyed += n
    unit.breached_jets.pop(loc, None)
