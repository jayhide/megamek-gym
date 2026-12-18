"""Reconstruct a sim.Unit from a Java observation dict."""

from __future__ import annotations

from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit, LOC_NAMES

#: IArmorState.ARMOR_DESTROYED (IArmorState.java:43)
ARMOR_DESTROYED = -3


def java_armor(unit: Unit, loc: Location) -> tuple[int, int, int]:
    """(front, rear, structure) of a live location as Java writes them: the
    armor a hit overflowed ARMOR_DESTROYED (-3, ``Unit.armor_overshot``;
    TWDamageManager.java:3561), the sim's 0 otherwise."""
    front, rear, internal = unit.armor[loc]
    over = unit.armor_overshot[loc]
    return (ARMOR_DESTROYED if over[0] else front, ARMOR_DESTROYED if over[1] else rear, internal)


def compared_armor(unit: Unit, loc: Location, a: dict) -> tuple[tuple, tuple]:
    """(sim, Java) (front, rear, structure) of one location as the replays
    compare them, *a* Java's armor entry of the location. A live location
    (Java's structure > 0) exactly: Java's raw values against ``java_armor``,
    so the ARMOR_DESTROYED (-3) of armor a hit overflowed (front or rear,
    ``Unit.armor_overshot``) is pinned. A destroyed or blown-off one with
    Java's ARMOR_DOOMED / ARMOR_DESTROYED sentinels read as the sim's 0
    (``firing._destroy_location``; Entity.java:12494-12500, 7418-7422)."""
    raw = (a["armor"], a.get("rear_armor") or 0, a["internal"])
    if raw[2] > 0:
        return java_armor(unit, loc), raw
    return tuple(max(0, v) for v in unit.armor[loc]), tuple(max(0, v) for v in raw)


def reconstruct_unit(java_unit_dict: dict, template_name: str = "Trebuchet TBT-5S",
                     exposure: bool = True) -> Unit:
    """Create a sim.Unit matching the Java unit's current state.

    Reads position, facing, armor, weapon status, heat, and prone flag
    from the Java observation dict and sets them on a fresh Unit, and the
    hull-breach state where the record has it (``apply_exposure``;
    ``exposure=False`` leaves it out: the unit as the sim rebuilt it before
    it had the rule, for ``apply_breach``'s reference emulation).
    """
    tmpl = UNIT_TEMPLATES[template_name]
    unit = Unit(template=tmpl, entity_id=java_unit_dict["id"],
                owner=java_unit_dict["owner"])

    # Position and facing
    unit.x = java_unit_dict["x"]
    unit.y = java_unit_dict["y"]
    unit.facing = java_unit_dict["facing"]
    if "elevation" in java_unit_dict:
        # Java's own elevation above the hex (buildings step B2: a unit inside
        # a building, in a basement; worklist row 15 of the unit-elevation
        # entry). A record without it reads the hex's (``unit_elevation``).
        unit.place(unit.x, unit.y, java_unit_dict["elevation"])

    # Status
    unit.heat = java_unit_dict.get("heat", 0)
    unit.prone = java_unit_dict.get("prone", False)
    unit.shutdown = java_unit_dict.get("shutdown", False)
    unit.destroyed = java_unit_dict.get("destroyed", False)

    # Armor: Java obs has per-location dicts
    java_armor = java_unit_dict.get("armor", [])
    for loc_dict in java_armor:
        loc_name = loc_dict["location"]
        if loc_name not in LOC_NAMES:
            continue  # skip non-mech locations (e.g. ejected pilot)
        loc_idx = LOC_NAMES.index(loc_name)

        front = loc_dict.get("armor", 0)
        rear = loc_dict.get("rear_armor", 0)
        internal = loc_dict.get("internal", 0)

        # Java's IArmorState sentinels (ARMOR_DOOMED -2, ARMOR_DESTROYED -3,
        # IArmorState.java:41-43). A destroyed location (structure <= 0;
        # Entity.destroyLocation, Entity.java:12494-12500, then applyDamage,
        # :7419-7422) is all zeros in the sim (firing._destroy_location), so
        # it rebuilds as zeros; the raw structure still marks it below.
        # A live location's armor (front or rear) reads ARMOR_DESTROYED when
        # a hit overflowed it (TWDamageManager.java:3548-3561; exactly used
        # up it reads 0, :3492-3507): the sim's armor 0 with
        # ``Unit.armor_overshot`` set, which only Princess reads (her facing
        # bias, her aimed-shot threshold).
        if internal <= 0:
            unit.armor[loc_idx] = [max(0, front), max(0, rear), max(0, internal)]
        else:
            unit.armor[loc_idx] = [max(0, front), max(0, rear), internal]
            unit.armor_overshot[loc_idx] = [front == ARMOR_DESTROYED, rear == ARMOR_DESTROYED]

        # Track location destruction
        internal_max = loc_dict.get("internal_max", tmpl.armor[Location(loc_idx)][2])
        if internal <= 0 and internal_max > 0:
            unit.loc_destroyed[loc_idx] = True
        # Java writes ``Entity.getInternal`` raw: IArmorState.ARMOR_DOOMED (-2)
        # for a location lost in the current phase, ARMOR_DESTROYED (-3) once
        # ``Entity.applyDamage`` has run (IArmorState.java:41-43,
        # ObservationBuilder.java:692). Doomed is the sim's
        # ``locs_lost_this_phase`` (``Unit.leg_bad``: MP and piloting count the
        # leg from ``apply_damage_marks`` on, BipedMek.getWalkMP / isLocationBad).
        if internal == -2:
            unit.locs_lost_this_phase.add(Location(loc_idx))

    # Weapon destroyed flags
    # Matched by name (n-th weapon of that name), not by list position: Java's
    # weapon list can hold entries the sim template keeps elsewhere (the Preta's
    # Anti-Missile System sits between its two PPCs), which shifts the indices.
    java_weapons = java_unit_dict.get("weapons", [])
    # ... and by location: two weapons of one name in different locations can be
    # listed in a different order (Trebuchet: Java LA laser first, sim RA first).
    java_by_name: dict[tuple, list[dict]] = {}
    for jw in java_weapons:
        java_by_name.setdefault((jw.get("name"), jw.get("location")), []).append(jw)
    seen: dict[tuple, int] = {}
    for i, w in enumerate(tmpl.weapons):
        key = (w.name, int(w.location))
        k = seen.get(key, 0)
        seen[key] = k + 1
        same_name = java_by_name.get(key, [])
        if k < len(same_name):
            unit.weapon_destroyed[i] = same_name[k].get("destroyed", False)
        elif i < len(java_weapons):
            unit.weapon_destroyed[i] = java_weapons[i].get("destroyed", False)
        # Java's "destroyed" is Mounted.isDestroyed(): the sim's mount state
        # (False for a missing mount of a blown-off limb)
        unit.weapon_mount_destroyed[i] = unit.weapon_destroyed[i]
        if k < len(same_name) and "mount_destroyed" in same_name[k]:
            # a sim record (``Unit.to_obs_dict``) carries the mount state apart
            unit.weapon_mount_destroyed[i] = same_name[k]["mount_destroyed"]

    # The AMS is a weapon in Java's list and equipment in the sim template
    for jw in java_weapons:
        if jw.get("name") == "Anti-Missile System" and jw.get("destroyed", False):
            unit.ams_destroyed = True
            unit.equipment_mount_destroyed[
                next(j for j, e in enumerate(tmpl.equipment) if e.name == "AMS")] = True

    # Crit state (from writeCritState in ObservationBuilder)
    crit = java_unit_dict.get("crit_state")
    if crit:
        unit.engine_hits = crit.get("engine_hits", 0)
        unit.gyro_hits = crit.get("gyro_hits", 0)
        unit.sensor_hits = crit.get("sensor_hits", 0)
        unit.life_support_hits = crit.get("life_support_hits", 0)
        # Pilot (sim crew rules since 2026-11-26). Java's units carry no
        # consciousness flag unless the bridge adds ``crew_unconscious``; with
        # ``auto_wake_pilot`` on, the RL client's own copy is woken
        # (RLBotClient.continueMovementFor), so the firing report's
        # ``immobile`` is the server's state.
        unit.pilot_hits = crit.get("pilot_hits", 0)
        unit.cockpit_hits = crit.get("cockpit_hits", 0)

        rl = crit.get("right_leg", {})
        ll = crit.get("left_leg", {})
        unit.hip_hits = [rl.get("hip_hits", 0) > 0, ll.get("hip_hits", 0) > 0]
        # Sum upper_leg + lower_leg + foot hits per leg (sim tracks as single counter)
        unit.leg_actuator_hits = [
            rl.get("upper_leg_hits", 0) + rl.get("lower_leg_hits", 0) + rl.get("foot_hits", 0),
            ll.get("upper_leg_hits", 0) + ll.get("lower_leg_hits", 0) + ll.get("foot_hits", 0),
        ]
        # ... and per actuator (melee to-hit / damage, Princess's kick guess:
        # ``Unit._leg_crit_obs`` reports these back as ``crit_state``)
        unit.upper_leg_destroyed = [rl.get("upper_leg_hits", 0) > 0, ll.get("upper_leg_hits", 0) > 0]
        unit.lower_leg_destroyed = [rl.get("lower_leg_hits", 0) > 0, ll.get("lower_leg_hits", 0) > 0]
        unit.foot_destroyed = [rl.get("foot_hits", 0) > 0, ll.get("foot_hits", 0) > 0]

        ra = crit.get("right_arm", {})
        la = crit.get("left_arm", {})
        unit.shoulder_destroyed = [ra.get("shoulder_hits", 0) > 0, la.get("shoulder_hits", 0) > 0]
        unit.upper_arm_destroyed = [ra.get("upper_arm_hits", 0) > 0, la.get("upper_arm_hits", 0) > 0]
        unit.lower_arm_destroyed = [ra.get("lower_arm_hits", 0) > 0, la.get("lower_arm_hits", 0) > 0]

        unit.heat_sinks_destroyed = crit.get("heat_sinks_destroyed", 0)

        # Which engine slots are hit, per location (``Unit.engine_slot_hits``:
        # the critical pool's engine slots, and the hits a side torso's loss
        # still adds, firing._destroy_location): Java's slots no longer
        # hittable. Without it a light engine's side torso destroyed after
        # one of its slots was hit counted that slot again (a third engine
        # hit: a replayed Preta destroyed where Java's plays on).
        for name, slots in (crit.get("crit_slots") or {}).items():
            if name in LOC_NAMES:
                n = sum(1 for sl in slots if sl.get("type") == "system"
                        and sl.get("name") == "Engine" and not sl.get("hittable", True))
                if n:
                    unit.engine_slot_hits[Location(LOC_NAMES.index(name))] = n

    if "crew_unconscious" in java_unit_dict:
        unit.unconscious = bool(java_unit_dict["crew_unconscious"])

    # Fields only a sim record carries (``Unit.to_obs_dict``; absent from
    # Java's observation): limbs blown off, equipment mounts destroyed (Battle
    # Value), a dead pilot. Read when present, so that a sim unit's record
    # rebuilds the unit it came from (tests/test_reconstruct_roundtrip.py).
    if "blown_off" in java_unit_dict:
        unit.blown_off_locs = {Location(loc) for loc in java_unit_dict["blown_off"]}
    if "equipment_mount_destroyed" in java_unit_dict:
        unit.equipment_mount_destroyed = list(java_unit_dict["equipment_mount_destroyed"])
    if java_unit_dict.get("crew_dead"):
        unit.crew_dead = True

    # Ammo state (from writeAmmo in ObservationBuilder)
    java_ammo = java_unit_dict.get("ammo", [])
    for i, ja in enumerate(java_ammo):
        if i < len(unit.ammo_remaining):
            unit.ammo_slot_hit[i] = ja.get("destroyed", False)
            # A destroyed bin (crit, or its location gone) feeds nothing, whatever
            # count Java still shows for it.
            unit.ammo_remaining[i] = (0 if unit.ammo_slot_hit[i]
                                      else ja.get("shots_remaining", 0))

    # Override walk MP from Java's reported value (accounts for heat/damage
    # effects that the sim may not model identically)
    java_walk = java_unit_dict.get("mp_walk")
    if java_walk is not None:
        unit._mp_walk_override = java_walk

    # Hull breach (records of megamek rl-building-fields): Java's exposure
    # status per location, as the sim keeps it (megamek_gym.sim.breach)
    if exposure and has_breach_fields(java_unit_dict):
        apply_exposure(unit, [a.get("exposure", 0) for a in java_unit_dict["armor"]
                              if a["location"] in LOC_NAMES],
                       (crit or {}).get("heat_sinks_breached", 0),
                       (crit or {}).get("crit_slots"))

    # A sim record lists no AMS among its weapons (Java's does: read above);
    # it carries ``ams_ready``. Not ready with its location intact and dry:
    # the AMS mount itself was destroyed.
    if (tmpl.has_ams and java_unit_dict.get("ams_ready") is False
            and not unit.loc_destroyed[tmpl.ams_location]
            and not unit.loc_breached(tmpl.ams_location)):
        unit.ams_destroyed = True

    return unit


def seat_as_live(unit: Unit, board) -> None:
    """Re-seat a rebuilt *unit* at the elevation the live game holds a unit
    at in its hex: where a move or a fall puts it (``elevation.settle``:
    ``hex_elevation``, the deck, the roof or the bottom of the water), unless
    the record has it inside a building (``in_building``: a skid, a basement),
    the one place the live game seats a unit elsewhere (the
    ``MEGAMEK_CHECK_ELEVATION=hex`` invariant). Java's observation field
    ``elevation`` can be stale (the Jenner on dry ground at (0,16) reading -1,
    a unit prone in depth-1 water reading 0); ``reconstruct_unit`` stores it."""
    from megamek_gym.sim.elevation import in_building, settle
    if not in_building(unit, board):
        settle(unit, board)


def seat_at_decision(d: dict, opp: Unit, rl: Unit, board) -> None:
    """The units' elevations at a stored Princess decision (the path-state and
    rank-term sets), one rule for every replay of them. Each unit is seated as
    the live game holds it in its hex (``seat_as_live``: where a move puts it
    -- the roof, the deck, the bottom of the water -- unless the record has it
    inside a building). Her stored elevation can be the wrong moment (T-520,
    T-562): the stored units are the RL client's observation of the round with
    her hex, facing and prone state replaced by her own state line
    (``princess_path_states.attach_states``); the observation is the RL unit's
    movement turn, so when the RL unit moves after her (``rl_moved`` false) it
    shows her after her move, its elevation her end hex's (a ground hex's 0 on
    a roof, a roof's height on the ground). Her search ran from her start hex
    as a move leaves her there (``[rl-search]`` traces: from the roof, pop for
    pop the board's step rule): there she is seated on its surface
    (``elevation.hex_elevation``), whatever the stale record says."""
    from megamek_gym.sim.elevation import hex_elevation
    seat_as_live(opp, board)
    seat_as_live(rl, board)
    if not d["rl_moved"]:
        opp.place(opp.x, opp.y, hex_elevation(board, opp.x, opp.y))


def board_at_decision(d: dict, b0, collapse_fallen: bool = False):
    """``(board, why)``: the sim board as Java's Princess saw it at a stored
    decision (``bstate``: the building / bridge CF the observation of the
    round reports where it differs from the game's start, and the hexes whose
    building fell), or ``(None, why)`` when it is not rebuilt. A fallen
    building is rebuilt only with *collapse_fallen* (``Board.collapse_building``
    on each rubble hex, as the live game leaves it): the board's line-of-sight
    table stays the board file's, so only a replay that reads no line of sight
    (her path enumeration and ``validate_paths``) may ask for it."""
    st = d.get("bstate")
    if not st or (not st["cf"] and not st["rubble"]):
        return b0, None
    fallen = [(x, y) for x, y in st["rubble"] if b0._bldg_cf[x][y] > 0 or b0._bridge_cf[x][y] > 0]
    if fallen and not collapse_fallen:
        return None, "a building fell (line-of-sight table not rebuilt)"
    b = b0.snapshot()
    for x, y in fallen:
        if b._bldg_cf[x][y] > 0:
            b.collapse_building(x, y)
        else:
            b.collapse_bridge(x, y)
    for x, y, cf in st["cf"]:
        if b._bldg_cf[x][y] > 0:
            b._bldg_cf[x][y] = cf
        elif b._bridge_cf[x][y] > 0:
            b._bridge_cf[x][y] = cf
    return b, None


def arms_lost_with_torso(unit: Unit, java_unit_dict: dict) -> None:
    """An arm lost with its side torso is blown off (Java
    ``Entity.destroyLocation``'s dependent location, Entity.java:13970-13973:
    ``destroyLocation(arm, true)``, its slots missing, not hit; the sim's
    ``firing.py`` does the same): its actuators are then not damaged
    (``hasWorkingSystem``), which Princess's punch / club guess reads (T-213).
    The observation's bad-slot counts include missing slots, so
    ``reconstruct_unit`` marks them destroyed; an actuator hit before the arm
    went is not told apart (taken as intact), nor an arm destroyed before its
    torso (taken as blown off; TODO.md T-510). A sim record (``blown_off``,
    which ``reconstruct_unit`` reads) says which limbs were blown off: left
    as it is."""
    if "blown_off" in java_unit_dict:
        return
    gone ={a["location"] for a in java_unit_dict.get("armor", []) if a["internal"] == -3}
    for i, (arm, torso) in enumerate(((Location.RA, "RT"), (Location.LA, "LT"))):
        if arm.name in gone and torso in gone:
            unit.blown_off_locs.add(arm)
            unit.shoulder_destroyed[i] = unit.upper_arm_destroyed[i] = False
            unit.lower_arm_destroyed[i] = unit.hand_destroyed[i] = False


def apply_exposure(unit: Unit, exposure: list[int], sinks_breached: int = 0,
                   slots: dict | None = None) -> None:
    """Put Java's location statuses (``ILocationExposureStatus`` per location,
    index = location: the unit observation's ``armor[].exposure`` or the
    firing report's ``exposure``) on a rebuilt unit in the form the sim's own
    rule leaves them (``megamek_gym.sim.breach.breach_location``):

    * ``Unit.loc_status``; everything the sim reads through it (weapons, bins,
      the AMS of a breached location) follows;
    * jump jets still counted in a breached location are breached jets;
    * *sinks_breached* (Java's count of sinks breached and not destroyed,
      ``heat_sinks_breached``) is taken as given: a rebuilt unit does not know
      which sink of a location an earlier critical hit destroyed. With
      Java's slot table (*slots*) the count is put in the locations whose
      slots show it; otherwise all in the first breached location with
      sinks. No sink slot of a breached location counts for the water bonus.

    The critical-slot flags of a breached location (hip, leg and arm
    actuators, engine slots) are not touched: Java's ``crit_state`` counts a
    breached slot already (``getBadCriticalSlots`` / ``getHitCriticalSlots``)
    and ``reconstruct_unit`` has read them. A state for comparators, not a
    replay of the breach."""
    from megamek_gym.sim.breach import BREACHED, WET
    first = None
    for loc in Location:
        st = exposure[loc] if loc < len(exposure) else 0
        unit.loc_status[loc] = BREACHED if st < 0 else (WET if st == 2 else 0)
        if st >= 0 or unit.loc_destroyed[loc]:
            continue
        jets = unit.jump_jets_remaining.get(loc, 0)
        if jets:
            unit.breached_jets[loc] = jets
            unit.jump_jets_remaining[loc] = 0
        if unit.heat_sink_slots_remaining.get(loc, 0):
            unit.heat_sink_slots_remaining[loc] = 0
            if first is None:
                first = loc
    unit.breached_sinks = {}
    if sinks_breached:
        per_loc = _breached_sinks_by_slot(unit, slots) if slots else {}
        if sum(per_loc.values()) == sinks_breached:
            unit.breached_sinks = {loc: n for loc, n in per_loc.items() if n}
        else:
            unit.breached_sinks[first if first is not None else Location.CT] = sinks_breached


def _breached_sinks_by_slot(unit, slots: dict) -> dict:
    """Sinks breached and not destroyed per location, from Java's slot table
    (``crit_state.crit_slots``: a breached sink slot still hittable belongs to
    a sink no critical hit destroyed; a double sink counts once its every slot
    is, the leftovers of a destroyed one being fewer)."""
    dhs = unit.template.dhs_slots
    out = {}
    for loc in Location:
        if unit.loc_destroyed[loc] or unit.loc_status[loc] >= 0:
            continue
        n = sum(1 for sl in slots.get(LOC_NAMES[loc], [])
                if "Heat Sink" in sl.get("name", "") and sl.get("breached") and sl.get("hittable"))
        out[loc] = n // dhs
    return out


def breached_locations(java_unit_dict: dict) -> list[str]:
    """Location abbreviations Java's record shows as hull-breached
    (``armor[].breached``, megamek branch ``rl-building-fields``); [] for a
    record without the field."""
    return [a["location"] for a in java_unit_dict.get("armor", []) if a.get("breached")]


def has_breach_fields(java_unit_dict: dict) -> bool:
    """Whether the Java unit dict carries the hull-breach fields at all."""
    return any("breached" in a for a in java_unit_dict.get("armor", []))


def apply_breach(unit: Unit, java_unit_dict: dict, bins: bool = True) -> list[str]:
    """Put Java's hull-breach state on a reconstructed unit, with the sim's
    existing state only (the sim has no breach rule): what Java's
    ``Mounted.isBreached()`` rules out is treated as out.

    * a weapon in a breached location cannot fire (``Mounted.canFire``) and
      is no viable weapon (``Mek.isCrippled``): ``weapon_destroyed``;
    * a heat sink in a breached location sinks nothing
      (``Mek.getHeatCapacity``): ``heat_sinks_destroyed`` grows by
      ``crit_state.heat_sinks_breached`` (sinks breached and not destroyed);
    * a jump jet in a breached location gives no MP (``Mek.getJumpMP``):
      ``jump_jets_remaining`` of the location drops by the record's breached
      jets (``jj_br`` in a slim corpus unit, else counted from ``crit_slots``);
    * an ammunition bin in a breached location feeds nothing
      (``ammo[].breached``): its count is 0, so a weapon elsewhere that it
      alone feeds is no viable weapon (a Jenner's SRM 4 in the centre torso
      with its bin in a breached side torso).  Added after the first reading
      of the 2026-11-29 collection; ``bins=False`` gives the emulation as it
      was pre-registered.

    Returns the breached locations.  A reconstruction for cross-validation
    readers; nothing in the sim calls it."""
    locs = breached_locations(java_unit_dict)
    if not locs:
        return locs
    idx = {LOC_NAMES.index(name) for name in locs if name in LOC_NAMES}
    for i, w in enumerate(unit.template.weapons):
        if int(w.location) in idx:
            unit.weapon_destroyed[i] = True
    crit = java_unit_dict.get("crit_state") or {}
    unit.heat_sinks_destroyed += crit.get("heat_sinks_breached", 0)
    jj = java_unit_dict.get("jj_br")
    if jj is None:
        jj = {}
        for loc, slots in (crit.get("crit_slots") or {}).items():
            n = sum(1 for s in slots if s.get("name") == "Jump Jet" and s.get("breached")
                    and s.get("hittable", True))
            if n:
                jj[loc] = n
    for loc, n in jj.items():
        key = Location(LOC_NAMES.index(loc))
        if key in unit.jump_jets_remaining:
            unit.jump_jets_remaining[key] = max(0, unit.jump_jets_remaining[key] - n)
    if bins:
        for i, ja in enumerate(java_unit_dict.get("ammo", [])):
            if ja.get("breached") and i < len(unit.ammo_remaining):
                unit.ammo_remaining[i] = 0
    return locs


_JAVA_MOVED_TO_PYTHON = {
    "MOVE_WALK": "walk",
    "MOVE_RUN": "run",
    "MOVE_JUMP": "jump",
    "MOVE_NONE": "none",
    "MOVE_SPRINT": "sprint",  # its own modifiers: no fire, -1 as a target (TacOps)
    "MOVE_SKID": "skid",  # ran and skidded: +3 to fire, +2 to be hit (Compute.java:2987-2989)
}


def set_firing_state(unit: Unit, firing_entity: dict) -> None:
    """Override unit state with firing-time values from firing_report.

    The firing_report captures position/movement/heat at the start of the
    firing phase (post-movement, pre-firing).  This ensures compute_to_hit()
    uses the same inputs as Java's WeaponAttackAction.toHit().
    """
    unit.x = firing_entity["x"]
    unit.y = firing_entity["y"]
    unit.facing = firing_entity["facing"]
    unit.moved_hexes = firing_entity["delta_distance"]
    unit.heat = firing_entity["heat"]
    moved = firing_entity["moved"]
    unit.movement_type = _JAVA_MOVED_TO_PYTHON.get(moved, "none")

    # Prone flag at firing time (may differ from obs dict if unit stood up)
    if "prone" in firing_entity:
        unit.prone = firing_entity["prone"]

    # Target immobile flag (from Java's Entity.isImmobile())
    unit.immobile = firing_entity.get("immobile", False)
    unit.spotting = firing_entity.get("spotting", False)

    # Arm actuator damage
    if "ra_shoulder_destroyed" in firing_entity:
        unit.shoulder_destroyed[0] = firing_entity["ra_shoulder_destroyed"]
        unit.upper_arm_destroyed[0] = firing_entity["ra_upper_arm_destroyed"]
        unit.lower_arm_destroyed[0] = firing_entity["ra_lower_arm_destroyed"]
    if "la_shoulder_destroyed" in firing_entity:
        unit.shoulder_destroyed[1] = firing_entity["la_shoulder_destroyed"]
        unit.upper_arm_destroyed[1] = firing_entity["la_upper_arm_destroyed"]
        unit.lower_arm_destroyed[1] = firing_entity["la_lower_arm_destroyed"]

    # Sensor damage (for to-hit modifier)
    if "sensor_hits" in firing_entity:
        unit.sensor_hits = firing_entity["sensor_hits"]


def is_terminal(raw_obs: dict) -> bool:
    return bool(raw_obs.get("terminated") or raw_obs.get("truncated"))


def with_final_units(raw_obs: dict) -> dict:
    """An observation read as a step: the terminal one with its ``final_units``
    as ``units`` (``ObservationBuilder.writeFinalUnits``: every Mek, the ones
    removed from the game included). It carries the ``firing_report`` and the
    ``roll_log`` of the exchange that ended the game, which the roll-log
    validators compare like any other round's. Other observations unchanged."""
    if is_terminal(raw_obs) and not raw_obs.get("units"):
        return dict(raw_obs, units=list(raw_obs.get("final_units") or []))
    return raw_obs


def extract_unit_state(raw_obs: dict, owner_id: int) -> dict | None:
    """Extract the unit dict for a given owner from a raw observation."""
    for u in raw_obs.get("units", []):
        if u.get("owner") == owner_id and u.get("crit_state") is not None:
            return u
    return None


def extract_crit_state(raw_obs: dict, owner_id: int) -> dict | None:
    """Extract the crit_state dict for a given owner from a raw observation."""
    unit = extract_unit_state(raw_obs, owner_id)
    if unit is None:
        return None
    return unit.get("crit_state")


def extract_ammo_state(raw_obs: dict, owner_id: int) -> list[dict] | None:
    """Extract ammo bin state from a raw observation."""
    unit = extract_unit_state(raw_obs, owner_id)
    if unit is None:
        return None
    return unit.get("ammo")


def compute_armor_deltas(prev_unit: dict, curr_unit: dict) -> list[dict]:
    """Compute per-location armor/internal changes between two observations.

    Returns a list of dicts, one per location that changed:
    {
        "location": str,
        "loc_idx": int,
        "front_delta": int,  # positive = damage taken
        "rear_delta": int,
        "internal_delta": int,
        "prev_front": int, "curr_front": int,
        "prev_rear": int, "curr_rear": int,
        "prev_internal": int, "curr_internal": int,
        "location_destroyed": bool,  # internal went to 0
    }
    """
    deltas = []
    prev_armor = prev_unit.get("armor", [])
    curr_armor = curr_unit.get("armor", [])

    for i, (pa, ca) in enumerate(zip(prev_armor, curr_armor)):
        pf = pa.get("armor", 0)
        cf = ca.get("armor", 0)
        pr = pa.get("rear_armor", 0)
        cr = ca.get("rear_armor", 0)
        pi = pa.get("internal", 0)
        ci = ca.get("internal", 0)

        fd = pf - cf
        rd = pr - cr
        id_ = pi - ci

        if fd != 0 or rd != 0 or id_ != 0:
            deltas.append({
                "location": pa.get("location", LOC_NAMES[i]),
                "loc_idx": i,
                "front_delta": fd,
                "rear_delta": rd,
                "internal_delta": id_,
                "prev_front": pf, "curr_front": cf,
                "prev_rear": pr, "curr_rear": cr,
                "prev_internal": pi, "curr_internal": ci,
                "location_destroyed": ci <= 0 and pi > 0,
            })

    return deltas


def extract_sim_phase_snapshot(
    round_entry: dict, phase: str, unit_index: int
) -> dict | None:
    """Extract a unit state dict from a sim round_log's phase_snapshots.

    Args:
        round_entry: One entry from Game.round_log.
        phase: Phase name — "post_movement", "post_firing",
               "post_physical", or "post_heat".
        unit_index: 0 for RL unit, 1+ for opponents.

    Returns:
        Unit state dict (same format as to_obs_dict()), or None if the
        phase snapshot doesn't exist (e.g., early termination before that
        phase completed).
    """
    snapshots = round_entry.get("phase_snapshots", {})
    phase_units = snapshots.get(phase)
    if phase_units is None or unit_index >= len(phase_units):
        return None
    return phase_units[unit_index]


def compute_phase_deltas(
    round_entry: dict, phase_before: str, phase_after: str, unit_index: int
) -> list[dict]:
    """Compute per-location armor deltas between two phases in one round.

    Args:
        round_entry: One entry from Game.round_log.
        phase_before: Starting phase (e.g., "post_movement").
        phase_after: Ending phase (e.g., "post_firing").
        unit_index: 0 for RL unit, 1+ for opponents.

    Returns:
        List of location deltas (same format as compute_armor_deltas()),
        or empty list if either snapshot is missing.
    """
    before = extract_sim_phase_snapshot(round_entry, phase_before, unit_index)
    after = extract_sim_phase_snapshot(round_entry, phase_after, unit_index)
    if before is None or after is None:
        return []
    return compute_armor_deltas(before, after)


def extract_roll_log(raw_obs: dict) -> dict | None:
    """Extract the roll_log dict from a raw observation.

    Returns None if the observation doesn't contain a roll_log
    (e.g., first round before any resolution has occurred).
    """
    return raw_obs.get("roll_log")


#: The roll log's records of a skid into a unit in ``physical_attacks``
#: (megamek branch ``rl-skid-charge-log``: the avoid roll of an unmoved unit
#: in the way and the accidental charge's to-hit roll, movement phase). Not
#: physical-phase attacks: a reader of kicks and punches leaves them out
#: (``physical_phase_attacks``), a reader that needs them reads them by type.
SKID_KINDS = ("skid_avoid", "skid_charge")


def physical_phase_attacks(roll_log: dict | None) -> list[dict]:
    """The physical-phase attacks (kicks, punches) of a roll log's
    ``physical_attacks``: its skid records (``SKID_KINDS``) left out."""
    return [a for a in (roll_log or {}).get("physical_attacks") or []
            if a.get("attack_type") not in SKID_KINDS]


def extract_raw_rolls(raw_obs: dict) -> list[list[int]] | None:
    """Extract the raw_rolls list from a raw observation.

    Returns None if the observation doesn't contain raw_rolls
    (e.g., ScriptedRng not installed on Java side).
    """
    return raw_obs.get("raw_rolls")


def compute_firing_damage_from_roll_log(
    raw_obs: dict, target_entity_id: int,
) -> int | None:
    """Sum weapon damage dealt to a target during the firing phase.

    Uses roll_log weapon_attacks to compute exact firing-phase damage.
    For cluster weapons (SRM/LRM), uses cluster_hits × damage_per_hit.
    For non-cluster weapons, uses damage_per_hit directly.

    Returns:
        Total damage from weapon hits, or None if no roll_log present.
        Returns 0 if roll_log present but no hits on target.
    """
    roll_log = extract_roll_log(raw_obs)
    if roll_log is None:
        return None

    total = 0
    for wa in roll_log.get("weapon_attacks", []):
        if wa["target_id"] != target_entity_id:
            continue
        if not wa["hit"]:
            continue
        dmg = wa["damage_per_hit"]
        cluster = wa.get("cluster_hits", -1)
        if cluster > 0:
            total += dmg * cluster
        else:
            total += dmg

    return total


def as_rl_list_move(move: dict, unit: Unit, board) -> dict:
    """A stored Java RL move as the sim's RL list carries it: since T-741 a
    ground move from a street or roof start on a board with buildings carries
    the elevation of each hex step (``inside.rl_moves``), and the sim plays it
    along them (``game_movement._execute_move_steps``: the basement rolls,
    walls, roof collapse checks of the path); the elevations are the ones
    Java compiles the path to (``inside.path_elevations``, the searches'
    elevations: tests/test_buildings_inside.py). A move from inside a building,
    a jump, an empty path or a board without buildings is returned as is."""
    from megamek_gym.sim.elevation import in_building, unit_elevation
    from megamek_gym.sim.inside import path_elevations
    move = dict(move, path=tuple(map(tuple, move.get("path", ()))))
    if (board.has_any_building and move["path"] and not move.get("is_jump")
            and move.get("elevations") is None and not in_building(unit, board)):
        move["elevations"] = path_elevations(board, unit.x, unit.y,
                                             unit_elevation(unit, board), move["path"])
    return move
