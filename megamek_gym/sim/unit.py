"""Unit state model for Trebuchet TBT-5S (and future units)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import NamedTuple


# Java TargetRoll.AUTOMATIC_FAIL (Integer.MAX_VALUE - 1): a piloting roll that
# fails without dice (both legs destroyed).
AUTOMATIC_FAIL = 2**31 - 2
# Java TargetRoll.IMPOSSIBLE (Integer.MAX_VALUE): what Entity.getBasePilotingRoll
# returns for an unconscious pilot. Fails like AUTOMATIC_FAIL, but it survives
# TargetRoll.removeAutos, so the roll to avoid pilot damage in a fall is lost too.
IMPOSSIBLE = 2**31 - 1


class Location(IntEnum):
    HD = 0
    CT = 1
    RT = 2
    LT = 3
    RA = 4
    LA = 5
    RL = 6
    LL = 7


LOC_NAMES = ["HD", "CT", "RT", "LT", "RA", "LA", "RL", "LL"]

# Damage transfer: when a location is destroyed, excess damage goes here
TRANSFER_TABLE = {
    Location.RA: Location.RT,
    Location.LA: Location.LT,
    Location.RL: Location.RT,
    Location.LL: Location.LT,
    Location.RT: Location.CT,
    Location.LT: Location.CT,
    Location.HD: None,  # nothing transfers out of a destroyed head (Java Mek.getTransferLocation)
    Location.CT: None,  # CT destruction = mech kill
}


class WeaponData(NamedTuple):
    name: str
    location: Location
    damage: int       # Per-hit damage (5 for ML, 2 for SRM missile)
    heat: int
    min_range: int
    short_range: int
    medium_range: int
    long_range: int
    is_cluster: bool  # True for SRM/LRM
    cluster_size: int  # Number of missiles (6 for SRM-6)
    # Variable-damage weapons (e.g. Snub-Nose PPC): if damage_short > 0,
    # use range-dependent damage instead of flat damage field.
    damage_short: int = 0
    damage_medium: int = 0
    damage_long: int = 0
    slots: int = 1    # Number of critical slots occupied


def weapon_damage_at_range(w: WeaponData, distance: int) -> int:
    """Return weapon damage accounting for variable-damage weapons (e.g. SNPPC)."""
    if w.damage_short > 0:
        if distance <= w.short_range:
            return w.damage_short
        elif distance <= w.medium_range:
            return w.damage_medium
        return w.damage_long
    return w.damage


class AmmoBin(NamedTuple):
    weapon_name: str   # Which weapon type this feeds
    location: Location
    shots: int         # Starting ammo count


class EquipmentData(NamedTuple):
    """Non-weapon equipment mounted on a unit (for crit tracking)."""
    name: str
    location: Location
    slots: int = 1  # Number of crit slots occupied


class UnitTemplate(NamedTuple):
    """Static data for a unit type."""
    name: str
    chassis: str
    model: str
    tonnage: int
    # MegaMek Battle Value (base BV: undamaged, no C3, gunnery 4 / piloting 5).
    # Computed by Java's Entity.calculateBattleValue(true, true); cross-validated
    # against the bridge's per-unit "bv" field in test_val_unit_state.py.
    bv: int
    walk_mp: int
    run_mp: int
    jump_mp: int
    heat_sinks: int  # Total heat sink count
    gunnery: int     # Gunnery skill (default 4)
    piloting: int    # Piloting skill (default 5)
    # Per-location: (front_armor, rear_armor, internal_structure)
    # For locations without rear armor, rear_armor = 0
    armor: dict[Location, tuple[int, int, int]]
    weapons: list[WeaponData]
    ammo: list[AmmoBin]
    # AMS (Anti-Missile System) fields
    has_ams: bool = False
    ams_location: Location = Location.CT
    # Small cockpit adds +1 to piloting rolls
    cockpit_modifier: int = 0
    # Which arms have lower arm actuators: (RA, LA)
    has_lower_arm: tuple[bool, bool] = (True, True)
    # Non-weapon equipment for crit tracking
    equipment: list[EquipmentData] = []
    # Heat sinks mounted in leg locations (for water cooling bonus)
    leg_heat_sinks: int = 0
    # Crit slot layout: engine side torso slots (0=standard, 2=light, 3=XL)
    engine_side_slots: int = 0
    # Hand actuators per arm: (RA, LA).  Needed as crit absorbers.
    has_hand: tuple[bool, bool] = (True, True)
    # Extra heat sink crit slots per location (from MTF data)
    heat_sink_slots: dict[Location, int] = {}
    # Crit slots per extra heat sink (1=single, 3=IS double)
    dhs_slots: int = 1
    # Heat sunk per working sink (1=single, 2=double). `heat_sinks` is a count;
    # capacity is count x this (Java Mek.getHeatCapacity: +2 per F_DOUBLE_HEAT_SINK).
    heat_sink_capacity: int = 1
    # Jump jet crit slots per location (from MTF data)
    jump_jet_locations: dict[Location, int] = {}
    # Whether the pilot ejects on an ammo explosion, taking the unit out of the
    # game. Java Game.addEntity: off for a unit with CASE / CASE II anywhere
    # (the Preta); cross-validated against the bridge's `auto_eject`.
    auto_eject: bool = True
    # Quirk names present on this unit (for SUPPORTED_QUIRKS derivation)
    quirks: tuple[str, ...] = ()
    # Design quirks are listed in `quirks` for reference, but they are inert: the
    # Java game the sim reproduces (RLGameRunner) leaves the StratOps quirks option
    # off, so `Entity.hasQuirk()` is false for every quirk.
    # Max torso twist in hex-sides. 1 for every unit: the extended-twist quirk is
    # inert (quirks option off). Until 2026-11-25 the UrbanMech had 2 as a
    # stand-in for arm flipping, which is now modeled (`can_flip_arms`).
    max_torso_twist: int = 1
    # +1 attacker to-hit TN. Not a MegaMek rule at all: Java's low_profile quirk
    # turns near-miss hits into glancing blows and adds no to-hit modifier.
    low_profile: bool = False
    # Weapon indices in the order of Java's Entity.getWeaponList(), where it
    # differs from the order of `weapons` (empty: same order). Princess's fire
    # control walks the weapons in that order and keeps the first of two equally
    # good plans, so the order decides which of two identical lasers fires.
    # Cross-validated against the bridge's firing_report (test_val_fire_plan.py).
    fire_order: tuple[int, ...] = ()

    @property
    def weapon_fire_order(self) -> tuple[int, ...]:
        return self.fire_order or tuple(range(len(self.weapons)))

    @property
    def can_flip_arms(self) -> bool:
        """Neither arm has a lower-arm or hand actuator (Java
        MekWithArms.canFlipArms, which also requires the unit not to be prone):
        the Jenner, the Locust and the UrbanMech."""
        return not any(self.has_lower_arm) and not any(self.has_hand)


# Trebuchet TBT-5S template
TBT_5S = UnitTemplate(
    name="Trebuchet TBT-5S",
    chassis="Trebuchet",
    model="TBT-5S",
    tonnage=50,
    bv=984,
    walk_mp=5,
    run_mp=8,
    jump_mp=0,
    heat_sinks=18,
    gunnery=4,
    piloting=5,
    armor={
        #                  front, rear, internal
        Location.HD: (9, 0, 3),
        Location.CT: (22, 7, 16),
        Location.RT: (11, 5, 12),
        Location.LT: (11, 5, 12),
        Location.RA: (10, 0, 8),
        Location.LA: (10, 0, 8),
        Location.RL: (15, 0, 12),
        Location.LL: (15, 0, 12),
    },
    fire_order=(3, 2, 0, 1, 4),
    weapons=[
        WeaponData("Medium Laser", Location.RA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Medium Laser", Location.RA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Medium Laser", Location.LA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("SRM 6", Location.LA, 2, 4, 0, 3, 6, 9, True, 6, slots=2),
        WeaponData("SRM 6", Location.RT, 2, 4, 0, 3, 6, 9, True, 6, slots=2),
    ],
    ammo=[
        AmmoBin("SRM 6", Location.LT, 15),
        AmmoBin("SRM 6", Location.RT, 15),
    ],
    has_hand=(False, True),
    # Two sinks per leg: standing in depth-1 water sinks min(6, 4) more (Java
    # trace 2026-11-25: heat 28 -> 6 with 18 sinks). 0 until 2026-11-25.
    leg_heat_sinks=4,
    heat_sink_slots={Location.RT: 2, Location.LT: 2, Location.RL: 2, Location.LL: 2},
)

# Preta C-PRT-O Invictus (Prime) template
# 45-ton Word of Blake Celestial OmniMech, Small Cockpit, Light Engine, Endo Steel
PRETA_INVICTUS = UnitTemplate(
    name="Preta C-PRT-O Invictus",
    chassis="Preta",
    model="C-PRT-O Invictus",
    tonnage=45,
    bv=1067,
    walk_mp=6,
    run_mp=9,
    jump_mp=0,
    heat_sinks=11,  # 10 base + 1 omnipod, all double (capacity 22)
    gunnery=4,
    piloting=5,
    armor={
        #                  front, rear, internal
        Location.HD: (9, 0, 3),
        Location.CT: (20, 7, 14),
        Location.RT: (16, 5, 11),
        Location.LT: (16, 5, 11),
        Location.RA: (13, 0, 7),
        Location.LA: (13, 0, 7),
        Location.RL: (20, 0, 11),
        Location.LL: (20, 0, 11),
    },
    weapons=[
        # Snub-Nose PPC: variable damage 10/8/5 by range bracket
        WeaponData("Snub-Nose PPC", Location.RA, 10, 10, 0, 9, 13, 15, False, 0,
                   damage_short=10, damage_medium=8, damage_long=5, slots=2),
        # Light PPC: 5 damage, min range 3
        WeaponData("Light PPC", Location.HD, 5, 5, 3, 6, 12, 18, False, 0, slots=2),
    ],
    ammo=[
        AmmoBin("AMS", Location.LT, 12),
    ],
    has_ams=True,
    ams_location=Location.LT,
    cockpit_modifier=1,  # Small Cockpit +1 to piloting rolls
    has_lower_arm=(False, True),  # RA: no lower arm actuator; LA: has it (for blade)
    equipment=[
        EquipmentData("Retractable Blade", Location.LA, 4),
        EquipmentData("AMS", Location.LT, 1),
        # CASE occupies a slot a critical hit can never land on (Java
        # MiscType CASE: hittable = false), so it takes none in the crit pool.
        # 1 until 2026-11-25, which made every other LT slot 4/5 as likely.
        EquipmentData("CASE", Location.LT, 0),
        EquipmentData("C3i", Location.CT, 2),
    ],
    engine_side_slots=2,
    has_hand=(False, True),
    heat_sink_slots={Location.RT: 3},
    dhs_slots=3,
    heat_sink_capacity=2,  # MTF: "Heat Sinks:11 Double" -> 22 heat per turn
    auto_eject=False,      # CASE in the left torso: no ejection on an ammo explosion
)

# Hunchback HBK-4G template
# 50-ton Inner Sphere medium mech, AC/20 brawler
HBK_4G = UnitTemplate(
    name="Hunchback HBK-4G",
    chassis="Hunchback",
    model="HBK-4G",
    tonnage=50,
    bv=1041,
    walk_mp=4,
    run_mp=6,
    jump_mp=0,
    heat_sinks=13,
    gunnery=4,
    piloting=5,
    armor={
        #                  front, rear, internal
        Location.HD: (9, 0, 3),
        Location.CT: (26, 5, 16),
        Location.RT: (20, 4, 12),
        Location.LT: (20, 4, 12),
        Location.RA: (16, 0, 8),
        Location.LA: (16, 0, 8),
        Location.RL: (20, 0, 12),
        Location.LL: (20, 0, 12),
    },
    fire_order=(1, 2, 0, 3),
    weapons=[
        WeaponData("AC/20", Location.RT, 20, 7, 0, 3, 6, 9, False, 0, slots=10),
        WeaponData("Medium Laser", Location.LA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Medium Laser", Location.RA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Small Laser", Location.HD, 3, 1, 0, 1, 2, 3, False, 0),
    ],
    ammo=[
        AmmoBin("AC/20", Location.LT, 5),
        AmmoBin("AC/20", Location.LT, 5),
    ],
    leg_heat_sinks=4,
    heat_sink_slots={Location.CT: 1, Location.RL: 2, Location.LL: 2},
)

# Locust LCT-1V template
# 20-ton Inner Sphere light scout mech, fast with light armament
LCT_1V = UnitTemplate(
    name="Locust LCT-1V",
    chassis="Locust",
    model="LCT-1V",
    tonnage=20,
    bv=432,
    walk_mp=8,
    run_mp=12,
    jump_mp=0,
    heat_sinks=10,
    gunnery=4,
    piloting=5,
    armor={
        #                  front, rear, internal
        Location.HD: (8, 0, 3),
        Location.CT: (10, 2, 6),
        Location.RT: (8, 2, 5),
        Location.LT: (8, 2, 5),
        Location.RA: (4, 0, 3),
        Location.LA: (4, 0, 3),
        Location.RL: (8, 0, 4),
        Location.LL: (8, 0, 4),
    },
    fire_order=(1, 2, 0),
    weapons=[
        WeaponData("Medium Laser", Location.CT, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Machine Gun", Location.LA, 2, 0, 0, 1, 2, 3, False, 0),
        WeaponData("Machine Gun", Location.RA, 2, 0, 0, 1, 2, 3, False, 0),
    ],
    ammo=[
        AmmoBin("Machine Gun", Location.CT, 200),
    ],
    has_lower_arm=(False, False),  # no_arms quirk
    leg_heat_sinks=4,
    has_hand=(False, False),
    heat_sink_slots={Location.RL: 2, Location.LL: 2},
)

# Jenner JR7-D template
# 35-ton IS light striker, fast with jump jets, 4x ML + SRM-4
JR7_D = UnitTemplate(
    name="Jenner JR7-D",
    chassis="Jenner",
    model="JR7-D",
    tonnage=35,
    bv=875,
    walk_mp=7,
    run_mp=11,
    jump_mp=5,
    heat_sinks=10,
    gunnery=4,
    piloting=5,
    armor={
        #                  front, rear, internal
        Location.HD: (7, 0, 3),
        Location.CT: (10, 3, 11),
        Location.RT: (8, 4, 8),
        Location.LT: (8, 4, 8),
        Location.RA: (4, 0, 6),
        Location.LA: (4, 0, 6),
        Location.RL: (6, 0, 8),
        Location.LL: (6, 0, 8),
    },
    weapons=[
        WeaponData("Medium Laser", Location.LA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Medium Laser", Location.LA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Medium Laser", Location.RA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("Medium Laser", Location.RA, 5, 3, 0, 3, 6, 9, False, 0),
        WeaponData("SRM 4", Location.CT, 2, 3, 0, 3, 6, 9, True, 4),
    ],
    ammo=[AmmoBin("SRM 4", Location.RT, 25)],
    has_lower_arm=(False, False),  # no_arms quirk (no lower arm actuators)
    has_hand=(False, False),
    heat_sink_slots={Location.HD: 1},
    jump_jet_locations={Location.LT: 2, Location.RT: 2, Location.CT: 1},
)

# UrbanMech UM-R60 template
# 30-ton IS light mech, extremely slow urban garrison ambusher
# Listed quirks: ext_twist, low_profile, no_arms. Inert (quirks option off in the
# Java game): until 2026-11-24 the sim gave it +1 to be hit for low_profile, which
# Java never applies. Both weapons are arm-mounted and neither arm has a lower-arm
# / hand actuator: it covers its rear by flipping the arms (`can_flip_arms`), and
# twists one hex-side like every other mek.
UM_R60 = UnitTemplate(
    name="UrbanMech UM-R60",
    chassis="UrbanMech",
    model="UM-R60",
    tonnage=30,
    bv=504,
    walk_mp=2,
    run_mp=3,
    jump_mp=2,
    heat_sinks=11,
    gunnery=4,
    piloting=5,
    armor={
        #                  front, rear, internal
        Location.HD: (9, 0, 3),
        Location.CT: (11, 8, 10),
        Location.RT: (8, 4, 7),
        Location.LT: (8, 4, 7),
        Location.RA: (10, 0, 5),
        Location.LA: (10, 0, 5),
        Location.RL: (12, 0, 7),
        Location.LL: (12, 0, 7),
    },
    fire_order=(1, 0),
    weapons=[
        WeaponData("AC/10", Location.RA, 10, 3, 0, 5, 10, 15, False, 0, slots=7),
        WeaponData("Small Laser", Location.LA, 3, 1, 0, 1, 2, 3, False, 0),
    ],
    ammo=[
        AmmoBin("AC/10", Location.RT, 10),
    ],
    has_lower_arm=(False, False),  # no_arms quirk
    has_hand=(False, False),
    leg_heat_sinks=4,
    # Head sink included (MTF head slot 4); missing until 2026-11-25.
    heat_sink_slots={Location.HD: 1, Location.LT: 2, Location.RT: 2,
                     Location.RL: 2, Location.LL: 2},
    jump_jet_locations={Location.CT: 2},
    quirks=("ext_twist", "low_profile", "no_arms"),
)

UNIT_TEMPLATES = {
    "Trebuchet TBT-5S": TBT_5S,
    "Preta C-PRT-O Invictus": PRETA_INVICTUS,
    "Hunchback HBK-4G": HBK_4G,
    "Locust LCT-1V": LCT_1V,
    "Jenner JR7-D": JR7_D,
    "UrbanMech UM-R60": UM_R60,
}

# Canonical set of units the sim supports.
SUPPORTED_UNITS: frozenset[str] = frozenset(UNIT_TEMPLATES)

# Battle Value per supported unit, for matchup balancing when writing configs.
UNIT_BV: dict[str, int] = {name: t.bv for name, t in UNIT_TEMPLATES.items()}

# Component types present across all supported units. The sim has specific
# code paths for these (cluster handling, variable damage, AMS, crit slots).
# A unit with an unlisted type will silently malfunction.
SUPPORTED_WEAPON_TYPES: frozenset[str] = frozenset(
    w.name for t in UNIT_TEMPLATES.values() for w in t.weapons
)
SUPPORTED_AMMO_TYPES: frozenset[str] = frozenset(
    a.weapon_name for t in UNIT_TEMPLATES.values() for a in t.ammo
)
SUPPORTED_EQUIPMENT_TYPES: frozenset[str] = frozenset(
    e.name for t in UNIT_TEMPLATES.values() for e in t.equipment
)
SUPPORTED_QUIRKS: frozenset[str] = frozenset(
    q for t in UNIT_TEMPLATES.values() for q in t.quirks
)


# Cluster hit table: Java ``Compute.clusterHitsTable`` (Compute.java:155-186),
# rack size -> missiles that hit on a 2d6 roll of 2..12, every row Java has
# (racks 1-30 and 40), checked against the Java source by
# tests/test_cluster_table_java.py. Until 2026-11-25 the 4-rack column had 1 at
# roll 3 and 2 at roll 7 (Java: 2 and 3) and the 2-rack column 2 at rolls 6 and 7
# (Java: 1).
CLUSTER_HITS: dict[int, tuple[int, ...]] = {
    1: (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    2: (1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2),
    3: (1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3),
    4: (1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4),
    5: (1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5),
    6: (2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6),
    7: (2, 2, 3, 4, 4, 4, 4, 6, 6, 7, 7),
    8: (2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8),
    9: (3, 3, 4, 5, 5, 5, 5, 7, 7, 9, 9),
    10: (3, 3, 4, 6, 6, 6, 6, 8, 8, 10, 10),
    11: (4, 4, 5, 7, 7, 7, 7, 9, 9, 11, 11),
    12: (4, 4, 5, 8, 8, 8, 8, 10, 10, 12, 12),
    13: (4, 4, 5, 8, 8, 8, 8, 11, 11, 13, 13),
    14: (5, 5, 6, 9, 9, 9, 9, 11, 11, 14, 14),
    15: (5, 5, 6, 9, 9, 9, 9, 12, 12, 15, 15),
    16: (5, 5, 7, 10, 10, 10, 10, 13, 13, 16, 16),
    17: (5, 5, 7, 10, 10, 10, 10, 14, 14, 17, 17),
    18: (6, 6, 8, 11, 11, 11, 11, 14, 14, 18, 18),
    19: (6, 6, 8, 11, 11, 11, 11, 15, 15, 19, 19),
    20: (6, 6, 9, 12, 12, 12, 12, 16, 16, 20, 20),
    21: (7, 7, 9, 13, 13, 13, 13, 17, 17, 21, 21),
    22: (7, 7, 9, 14, 14, 14, 14, 18, 18, 22, 22),
    23: (7, 7, 10, 15, 15, 15, 15, 19, 19, 23, 23),
    24: (8, 8, 10, 16, 16, 16, 16, 20, 20, 24, 24),
    25: (8, 8, 10, 16, 16, 16, 16, 21, 21, 25, 25),
    26: (9, 9, 11, 17, 17, 17, 17, 21, 21, 26, 26),
    27: (9, 9, 11, 17, 17, 17, 17, 22, 22, 27, 27),
    28: (9, 9, 11, 17, 17, 17, 17, 23, 23, 28, 28),
    29: (10, 10, 12, 18, 18, 18, 18, 23, 23, 29, 29),
    30: (10, 10, 12, 18, 18, 18, 18, 24, 24, 30, 30),
    40: (12, 12, 18, 24, 24, 24, 24, 32, 32, 40, 40),
}


def cluster_hits(roll: int, rack_size: int) -> int:
    """Missiles of a *rack_size* rack that hit on a (modified) roll of *roll*:
    Java ``Compute.missilesHit`` (Compute.java:5406-5457) without hot-loading,
    streak or advanced AMS: the roll clamped to 2..12, then the rack's own row.

    A rack size without a row (0, 31-39, above 40: battle armor only) is
    refused: Java splits it into a 30- or 40-rack and the rest, which it rolls
    again (:5449-5454), a second roll this lookup has no way to make."""
    row = CLUSTER_HITS.get(rack_size)
    if row is None:
        raise ValueError(f"cluster table: no row for a {rack_size}-missile rack "
                         f"(Java's rows: 1-30, 40)")
    return row[max(2, min(12, roll)) - 2]


# Hit location tables (2d6 roll → Location)
HIT_TABLE_FRONT = {
    2: Location.CT,   # TAC
    3: Location.RA,
    4: Location.RA,
    5: Location.RL,
    6: Location.RT,
    7: Location.CT,
    8: Location.LT,
    9: Location.LL,
    10: Location.LA,
    11: Location.LA,
    12: Location.HD,
}

HIT_TABLE_LEFT = {
    2: Location.LT,   # TAC
    3: Location.LL,
    4: Location.LA,
    5: Location.LA,
    6: Location.LL,
    7: Location.LT,
    8: Location.CT,
    9: Location.RT,
    10: Location.RA,
    11: Location.RL,
    12: Location.HD,
}

HIT_TABLE_RIGHT = {
    2: Location.RT,   # TAC
    3: Location.RL,
    4: Location.RA,
    5: Location.RA,
    6: Location.RL,
    7: Location.RT,
    8: Location.CT,
    9: Location.LT,
    10: Location.LA,
    11: Location.LL,
    12: Location.HD,
}

HIT_TABLE_REAR = {
    2: Location.CT,   # TAC
    3: Location.RA,
    4: Location.RA,
    5: Location.RL,
    6: Location.RT,
    7: Location.CT,
    8: Location.LT,
    9: Location.LL,
    10: Location.LA,
    11: Location.LA,
    12: Location.HD,
}

# Physical attack hit tables (1d6, not 2d6) — from Mek.java:2160-2279
# Kick: front/rear — 1-3=RL, 4-6=LL
HIT_TABLE_KICK_FRONT = {
    1: Location.RL, 2: Location.RL, 3: Location.RL,
    4: Location.LL, 5: Location.LL, 6: Location.LL,
}
HIT_TABLE_KICK_REAR = HIT_TABLE_KICK_FRONT  # Same distribution, rear armor flag handled separately
HIT_TABLE_KICK_LEFT = {i: Location.LL for i in range(1, 7)}
HIT_TABLE_KICK_RIGHT = {i: Location.RL for i in range(1, 7)}

# Punch: front (1d6) — 1=LA, 2=LT, 3=CT, 4=RT, 5=RA, 6=HD
HIT_TABLE_PUNCH_FRONT = {
    1: Location.LA, 2: Location.LT, 3: Location.CT,
    4: Location.RT, 5: Location.RA, 6: Location.HD,
}
HIT_TABLE_PUNCH_LEFT = {
    1: Location.LT, 2: Location.LT, 3: Location.CT,
    4: Location.LA, 5: Location.LA, 6: Location.HD,
}
HIT_TABLE_PUNCH_RIGHT = {
    1: Location.RT, 2: Location.RT, 3: Location.CT,
    4: Location.RA, 5: Location.RA, 6: Location.HD,
}
HIT_TABLE_PUNCH_REAR = {
    1: Location.LA, 2: Location.LT, 3: Location.CT,
    4: Location.RT, 5: Location.RA, 6: Location.HD,
}


@dataclass
class Unit:
    """Mutable game state for a single mech."""

    template: UnitTemplate
    entity_id: int
    owner: int  # Player ID (0 = RL, 1 = opponent)

    # Position
    x: int = -1
    y: int = -1
    facing: int = 0  # 0-5
    # Elevation of the unit's base above the level of its hex (Java
    # ``Entity.getElevation()``: 0 on the ground, -depth on the bottom of
    # water, the building's height on a roof, the bridge's elevation on a
    # deck) and the hex it was set for. Set with ``place`` (``sim/elevation.py``:
    # ``place`` / ``settle`` seat a unit where its hex implies); read with
    # ``elevation.unit_elevation(unit, board)``, never directly.
    elevation: int = 0
    elevation_at: tuple = ()

    # Per-location state: [front_armor, rear_armor, internal]
    armor: list[list[int]] = field(default_factory=list)
    # Track which locations are destroyed
    loc_destroyed: list[bool] = field(default_factory=list)

    # Weapon states (parallel to template.weapons)
    weapon_destroyed: list[bool] = field(default_factory=list)

    # Ammo remaining (parallel to template.ammo)
    ammo_remaining: list[int] = field(default_factory=list)
    # Bin's critical slot already hit (parallel to template.ammo). A bin that was
    # fired dry still occupies a hittable slot until a crit lands on it.
    ammo_slot_hit: list[bool] = field(default_factory=list)

    # Heat
    heat: int = 0
    heat_sinks_destroyed: int = 0

    # Status
    prone: bool = False
    destroyed: bool = False
    shutdown: bool = False
    spotting: bool = False

    # Pilot (Java Crew, one slot): hits taken (6 kill), unconscious, knocked out
    # this round (no wake-up roll in this round's end phase; cleared at the next
    # round, Entity.newRound), dead from hits, killed with the cockpit / head
    # (Crew.setDoomed), ejected. ``crew_log`` records hits and rolls (sim-only).
    pilot_hits: int = 0
    unconscious: bool = False
    ko_this_round: bool = False
    crew_dead: bool = False
    crew_killed: bool = False
    crew_ejected: bool = False
    cockpit_hits: int = 0
    crew_log: list = field(default_factory=list)

    # Movement tracking (reset each turn)
    moved_hexes: int = 0
    movement_type: str = "none"  # "none", "walk", "run", "sprint", "jump", "skid"
    # Java's ``Entity.moved`` while this unit's own move is processed: the type
    # it had before the move (MovePathHandler.java:1116; ``entity.moved =
    # moveType`` only at the move's end, :1279), which ``getBasePilotingRoll()``
    # without a type reads (Entity.java:8874-8876). None outside the move
    # (``Game._execute_move``), where ``movement_type`` is Java's ``moved``.
    moved_before_move: str | None = None
    # Java IEntityRemovalConditions.REMOVE_PUSHED: skidded off the board
    # (game_movement._skid); destroyed is set with it.
    pushed_off_board: bool = False
    # Had its movement turn this phase (Java ``Entity.isDone``): a unit that
    # has not rolls to avoid a skid into it and resolves the charge's piloting
    # rolls at once (TWGameManager.processSkid :4475, :4589).
    moved_this_phase: bool = False
    mp_used: int = 0
    # Stand-up attempts this turn: 1 heat each (Java MovePathHandler:
    # heatBuildup += 1 whenever a get-up roll is required, pass or fail).
    standup_attempts: int = 0
    # Fell at any point this round, standing again or not (Java Entity.hasFallen,
    # cleared by newRound). Princess does not torso-twist a mek that has.
    fell: bool = False

    # Engine/gyro critical tracking
    engine_hits: int = 0
    gyro_hits: int = 0

    # Leg actuator damage (index 0=RL, 1=LL)
    hip_hits: list = field(default_factory=lambda: [False, False])
    leg_actuator_hits: list = field(default_factory=lambda: [0, 0])
    # Per-actuator detail for melee TN/damage modifiers (index 0=RL, 1=LL)
    upper_leg_destroyed: list = field(default_factory=lambda: [False, False])
    lower_leg_destroyed: list = field(default_factory=lambda: [False, False])
    foot_destroyed: list = field(default_factory=lambda: [False, False])

    # Damage-induced fall tracking
    damage_this_phase: int = 0
    pending_psrs: list = field(default_factory=list)
    # Locations destroyed since the current phase's damage started (Java
    # IArmorState.ARMOR_DOOMED: "destroyed earlier this phase"). A hit on one
    # transfers inward like any destroyed location but loses its through-armor
    # critical chance.
    locs_lost_this_phase: set = field(default_factory=set)
    # Locations in which a critical slot was hit since the current phase's
    # damage started. Java marks such a slot "hit" and only "destroyed" when
    # the phase is over (Entity.applyDamage), and critical hits move inward
    # from a location only when every slot in it is destroyed
    # (Entity.canTransferCriticalSlots; firing.critical_transfer_location).
    crit_locs_this_phase: set = field(default_factory=set)
    # Gyro / leg actuator slots hit since the current phase's damage started:
    # Java marks them "hit" and only "destroyed" when the phase is over
    # (Entity.applyDamage, Entity.java:7402-7410). The base piloting roll
    # counts destroyed slots for its +3 gyro / hip / actuator terms
    # (getBadCriticalSlots), so these are left out of it until then.
    gyro_hits_this_phase: int = 0
    # Limbs blown off this phase (Entity.destroyLocation(loc, true): their
    # slots are "missing" at once, which getBadCriticalSlots counts, while
    # isLocationBad waits for the phase's end: a leg blown off this phase adds
    # its missing hip's +2 to the base piloting roll, BipedMek.java:315-330;
    # Java trace: fire-exchange duel, RL blown off in round 1, base 5 + 2)
    blown_off_this_phase: set = field(default_factory=set)
    hip_hit_this_phase: list = field(default_factory=lambda: [False, False])
    leg_actuator_hits_this_phase: list = field(default_factory=lambda: [0, 0])
    # The same for what the observation and Princess read (Java's own methods
    # before / after applyDamage, tools/validation/DamageTimingObsProbe.java):
    # leg actuator slots hit this phase per leg (names "upper_leg",
    # "lower_leg", "foot": ``getBadCriticalSlots`` counts them from
    # applyDamage on), weapon mounts hit this phase (indices: Java
    # ``Mounted.isHit`` without ``isDestroyed``, a weapon crit or its location
    # destroyed by damage; ``Mounted.isDestroyed`` from applyDamage on,
    # Entity.java:7394-7400) and jump jets hit this phase per location (taken
    # out of ``jump_jets_remaining`` at the hit, still operable for
    # ``Mek.getJumpMP`` / ``torsoJumpJets`` until applyDamage,
    # Mek.java:1095-1098, 1317-1326). A blown-off location's mounts are
    # missing at once and a breached one's useless at once: neither waits.
    leg_slots_hit_this_phase: list = field(default_factory=lambda: [set(), set()])
    weapons_hit_this_phase: set = field(default_factory=set)
    jets_hit_this_phase: dict = field(default_factory=dict)

    # Arm actuator damage (index 0=RA, 1=LA)
    shoulder_destroyed: list = field(default_factory=lambda: [False, False])
    upper_arm_destroyed: list = field(default_factory=lambda: [False, False])
    lower_arm_destroyed: list = field(default_factory=lambda: [False, False])

    # Hand actuator damage (index 0=RA, 1=LA) — no mechanical effect, crit absorber
    hand_destroyed: list = field(default_factory=lambda: [False, False])

    # Head system damage
    sensor_hits: int = 0
    life_support_hits: int = 0

    # AMS state
    ams_destroyed: bool = False

    # Equipment destroyed (parallel to template.equipment)
    equipment_destroyed: list[bool] = field(default_factory=list)

    # Per-location heat sink crit slots remaining (initialized from template)
    heat_sink_slots_remaining: dict = field(default_factory=dict)

    # Per-location jump jet crit slots remaining (initialized from template)
    jump_jets_remaining: dict = field(default_factory=dict)

    # Engine critical slots hit, per location (CT has 6, a side torso
    # `engine_side_slots`); `engine_hits` is their sum plus the slots lost with
    # a destroyed side torso.
    engine_slot_hits: dict = field(default_factory=dict)

    # Critical slots that are still hittable but belong to an item a crit has
    # already destroyed (the other slots of a multi-slot weapon, equipment or
    # double heat sink), per location, as pool labels. Java marks only the slot
    # hit (`cs.setHit(true)`), so later crits can land on these and do nothing.
    spent_slots: dict = field(default_factory=dict)
    # Locations blown off (Java Entity.destroyLocation(loc, true): a limb on a
    # critical roll of 12, an intact arm with its side torso): their mounts are
    # *missing*, not hit (Entity.java:12519-12553), so they keep the
    # ``*_mount_destroyed`` state they had
    blown_off_locs: set = field(default_factory=set)
    # Working heat sinks of a blown-off location, per location: missing, not
    # destroyed, so they keep dissipating (``Mek.getHeatCapacity`` and
    # ``sinksUnderwater`` skip only destroyed / breached sinks, Mek.java:1576,
    # 1650; a Hunchback whose left leg a kick's 12 blew off reports 13, Java
    # trace 2026-11-30). Not hittable: the location's slots are gone.
    blown_off_sinks: dict = field(default_factory=dict)
    # Java ``Mounted.isDestroyed()`` per weapon / equipment mount (parallel to
    # template.weapons / template.equipment): hit by a critical slot, or its
    # location destroyed by damage (``destroyLocation(loc, false)`` sets the
    # mounts hit, ``Entity.applyDamage`` turns hit into destroyed when the
    # phase ends, Entity.java:7394-7400); a blown-off mount is missing and
    # keeps the flag (a critical hit before the limb went stays destroyed).
    # Read by Battle Value only (``battle_value``: BVCalculator skips
    # ``isDestroyed()`` mounts, keeps missing ones); everything else reads
    # ``weapon_destroyed`` / ``equipment_destroyed``, set for every mount of a
    # lost location.
    weapon_mount_destroyed: list = field(default_factory=list)
    equipment_mount_destroyed: list = field(default_factory=list)

    # Hull breach (megamek_gym.sim.breach). ``loc_status`` is Java's
    # ``Entity.exposure[]`` per location (ILocationExposureStatus.java:40-45:
    # -1 breached, 0 normal, 2 wet): set where Java sets it (deployment, every
    # movement step and the end of a move, a fall) and never changed once
    # breached (Entity.setLocationStatus, Entity.java:4230-4234). It is state,
    # not a function of the hex: a unit a skid carries into water keeps the
    # statuses of the hex it fell in until its next move.
    loc_status: list = field(default_factory=list)
    # Heat sinks / jump jets whose mount is breached and not destroyed, per
    # location (Java ``Mounted.isBreached() && !isDestroyed()``; the bridge's
    # ``crit_state.heat_sinks_breached`` / ``jump_jets_breached``). They sink
    # and lift nothing (Mek.getHeatCapacity, Mek.java:1576; Mek.getJumpMP,
    # Mek.java:1095-1098 ``isOperable``); ``heat_sinks_destroyed`` does not
    # count them (Mek.damagedHeatSinks).
    breached_sinks: dict = field(default_factory=dict)
    breached_jets: dict = field(default_factory=dict)
    # Breach rolls and breaches, in order (sim-only record, as ``crew_log``):
    # {"kind": "roll" | "breach", "loc", "cause", "target", "roll", "success"}
    breach_log: list = field(default_factory=list)
    # Per location, [front, rear]: a hit larger than the armor left there
    # (``firing.apply_damage``). Java then writes ARMOR_DESTROYED (-3) as the
    # armor of the live location (TWDamageManager.java:3561; exactly used up
    # it writes 0, :3492-3507, and armor at 0 or below is not hit again,
    # :3342), which Princess reads where Java does not clamp it: her facing
    # bias (``princess._armor_bias``, through ``obs_with_elevation``) and her
    # aimed-shot threshold (``firing.resolve_volley``). Princess-only: the
    # armor reads 0 everywhere else -- the observation (``to_obs_dict``), the
    # rewards. Meaningless once the location is destroyed (cleared there).
    armor_overshot: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.armor:
            self.reset_state()
        if not self.armor_overshot:
            self.armor_overshot = [[False, False] for _ in Location]
        if not self.loc_status:
            self.loc_status = [0] * 8

    def reset_state(self) -> None:
        """Reset to full health for a new game."""
        t = self.template
        self.armor = []
        for loc in Location:
            front, rear, internal = t.armor[loc]
            self.armor.append([front, rear, internal])
        self.loc_destroyed = [False] * 8
        self.armor_overshot = [[False, False] for _ in Location]
        self.weapon_destroyed = [False] * len(t.weapons)
        self.ammo_remaining = [a.shots for a in t.ammo]
        self.ammo_slot_hit = [False] * len(t.ammo)
        self.heat = 0
        self.heat_sinks_destroyed = 0
        self.prone = False
        self.destroyed = False
        self.shutdown = False
        self.spotting = False
        self.pilot_hits = 0
        self.unconscious = False
        self.ko_this_round = False
        self.crew_dead = False
        self.crew_killed = False
        self.crew_ejected = False
        self.cockpit_hits = 0
        self.crew_log = []
        self.moved_hexes = 0
        self.movement_type = "none"
        self.pushed_off_board = False
        self.moved_this_phase = False
        self.mp_used = 0
        self.standup_attempts = 0
        self.fell = False
        self.engine_hits = 0
        self.gyro_hits = 0
        self.hip_hits = [False, False]
        self.leg_actuator_hits = [0, 0]
        self.upper_leg_destroyed = [False, False]
        self.lower_leg_destroyed = [False, False]
        self.foot_destroyed = [False, False]
        self.damage_this_phase = 0
        self.locs_lost_this_phase = set()
        self.crit_locs_this_phase = set()
        self.gyro_hits_this_phase = 0
        self.blown_off_this_phase = set()
        self.hip_hit_this_phase = [False, False]
        self.leg_actuator_hits_this_phase = [0, 0]
        self.leg_slots_hit_this_phase = [set(), set()]
        self.weapons_hit_this_phase = set()
        self.jets_hit_this_phase = {}
        self.pending_psrs = []
        self.shoulder_destroyed = [False, False]
        self.upper_arm_destroyed = [False, False]
        self.lower_arm_destroyed = [False, False]
        self.hand_destroyed = [False, False]
        self.sensor_hits = 0
        self.life_support_hits = 0
        self.ams_destroyed = False
        self.equipment_destroyed = [False] * len(t.equipment)
        self.heat_sink_slots_remaining = dict(t.heat_sink_slots)
        self.jump_jets_remaining = dict(t.jump_jet_locations)
        self.engine_slot_hits = {}
        self.spent_slots = {}
        self.blown_off_locs = set()
        self.blown_off_sinks = {}
        self.weapon_mount_destroyed = [False] * len(t.weapons)
        self.equipment_mount_destroyed = [False] * len(t.equipment)
        self.loc_status = [0] * 8
        self.breached_sinks = {}
        self.breached_jets = {}
        self.breach_log = []

    def loc_breached(self, loc) -> bool:
        """Java ``getLocationStatus(loc) == ILocationExposureStatus.BREACHED``."""
        return self.loc_status[loc] < 0

    @property
    def heat_sinks_breached(self) -> int:
        """Sinks breached and not destroyed (``breached_sinks``)."""
        return sum(self.breached_sinks.values())

    def weapon_breached(self, weapon_idx: int) -> bool:
        """Java ``Mounted.isBreached()`` for a weapon: its location is breached
        (TWGameManager.breachLocation, TWGameManager.java:23478-23482). It
        cannot fire (Mounted.canFire, Mounted.java:1212), is not ready
        (``isReady``: ``!useless``, Mounted.java:594-602), is inoperable and
        crippled (Mounted.java:678-680, 1242)."""
        return self.loc_status[self.template.weapons[weapon_idx].location] < 0

    def bin_breached(self, ammo_idx: int) -> bool:
        """Java ``Mounted.isBreached()`` for an ammunition bin: it feeds
        nothing (``getUsableShotsLeft`` 0, Mounted.java:787-792;
        ``isAmmoUsable``, Mounted.java:1264-1266), while its rounds are still
        there to explode (``getHittableShotsLeft``, Mounted.java:770-775)."""
        return self.loc_status[self.template.ammo[ammo_idx].location] < 0

    def deploy(self, x: int, y: int, facing: int) -> None:
        self.x = x
        self.y = y
        self.facing = facing

    def place(self, x: int, y: int, elevation: int) -> None:
        """Put the unit in hex (x, y) at *elevation* above the hex level (the
        one way position and elevation are set together; ``elevation.place``
        supplies the elevation a move into the hex gives)."""
        self.x = x
        self.y = y
        self.elevation = elevation
        self.elevation_at = (x, y)

    @property
    def immobile(self) -> bool:
        """Java ``Entity.isImmobile()`` (Entity.java:2091-2093): shut down or an
        unconscious pilot. -4 to be hit, no movement."""
        return self.shutdown or self.unconscious

    @immobile.setter
    def immobile(self, value: bool) -> None:
        # Cross-validation fixtures give Java's firing-report ``immobile``; the
        # part of it that is not a shutdown is an unconscious pilot.
        self.unconscious = bool(value) and not self.shutdown

    def kill_crew(self) -> None:
        """Java ``Crew.setDoomed(true)`` (cockpit hit, head destroyed): the crew
        dies with the unit, its hits set to 6 (Crew.java:749-758). A crew that
        has left the unit (ejected, or abandoned it when the unit was destroyed:
        ``abandon``) is not touched ("Ejected pilots stop taking hits")."""
        if self.crew_ejected:
            return
        self.crew_killed = True
        self.unconscious = False
        self.pilot_hits = max(self.pilot_hits, 6)

    def abandon(self) -> None:
        """Java ``abandonEntity`` (TWGameManager.java:29430-29571) after a mek is
        destroyed by damage (center torso or engine destroyed;
        TWDamageManager.java:1088-1090, :1189-1190; TWGameManager.java:20410-20413,
        :23460-23462, :23493-23495): the harness turns on "ejected pilots flee"
        (``RLGameRunner.initializeServer``), so ``shouldAutoEjectOnDestruction``
        holds and the crew leaves the unit (``Crew.setEjected``), unless it is
        already gone, doomed or dead. Later pilot damage in the same phase then
        does nothing and rolls no dice (``damageCrew`` skips an ejected crew;
        ``Crew.setHits`` / ``setDoomed`` ignore it)."""
        if self.crew_ejected or self.crew_killed or self.crew_dead:
            return
        self.crew_ejected = True

    @property
    def crew_active(self) -> bool:
        """Java ``Crew.isActive()``: conscious and alive (and still aboard)."""
        return not (self.unconscious or self.crew_dead or self.crew_killed
                    or self.crew_ejected)

    @property
    def deployed(self) -> bool:
        return self.x >= 0 and self.y >= 0

    @property
    def walk_mp(self) -> int:
        """Current walk MP (reduced by leg damage and heat).

        Matches Java BipedMek.getWalkMP() + Entity.getHeatMPReduction()
        (non-PLAYTEST2, non-TAC_OPS_LEG_DAMAGE):
        - Pass 1: count destroyed legs, hip hits, actuator hits
          (skip actuator counting for legs with hip crits)
        - Destroyed leg: 1 destroyed → MP=1, both → MP=0
        - Hip hits: 1 → ceil(MP/2), 2+ → MP=0
        - Actuator hits (from non-hip legs only): MP -= count
        - Heat penalty: MP -= heat // 5

        Damage counts from ``Entity.applyDamage`` on (``apply_damage_marks``):
        a leg is destroyed when ``isLocationBad`` (``leg_bad``: lost in an
        earlier phase), a hip / leg actuator when its slot is destroyed or
        breached (``legHasHipCrit`` / ``countLegActuatorCrits`` read
        ``getGoodCriticalSlots``, Mek.java:692-750): a hit taken this phase,
        a leg destroyed or blown off this phase, does not reduce the MP yet
        (tests/test_damage_timing.py, Java's own methods).

        If _mp_walk_override is set (e.g. by reconstruct_unit from Java obs),
        it is used directly, bypassing the damage/heat calculation.
        """
        if hasattr(self, '_mp_walk_override') and self._mp_walk_override is not None:
            return self._mp_walk_override
        mp = self.template.walk_mp

        # Pass 1: count destroyed legs, hip hits, actuator hits
        # Java skips countLegActuatorCrits for legs with hip crits (continue)
        legs_destroyed = 0
        hip_hits = 0
        actuator_hits = 0
        for i in range(2):
            if self.leg_bad(i):
                legs_destroyed += 1
            elif self.hip_bad(i):
                hip_hits += 1
                # Java: continue -- skip actuator counting for hip-crit legs
            else:
                actuator_hits += self.leg_actuators_bad(i)

        # Pass 2: apply damage effects
        if legs_destroyed > 0:
            mp = 1 if legs_destroyed == 1 else 0
        else:
            if hip_hits == 1:
                mp = math.ceil(mp / 2)
            elif hip_hits >= 2:
                mp = 0

        mp -= actuator_hits
        mp -= self.heat // 5
        return max(0, mp)

    @property
    def legs_destroyed(self) -> int:
        """Number of destroyed legs, this phase's included (``loc_destroyed``;
        Java's ``countBadLegs`` is ``bad_legs``)."""
        return int(self.loc_destroyed[Location.RL]) + int(self.loc_destroyed[Location.LL])

    @property
    def bad_legs(self) -> int:
        """Java ``Mek.countBadLegs`` (Mek.java:654-662): legs lost in an earlier
        phase (``leg_bad``)."""
        return int(self.leg_bad(0)) + int(self.leg_bad(1))

    @property
    def run_mp(self) -> int:
        """Current run MP: ceil(walk * 1.5), or the walk MP once a leg is gone
        (Java ``MekWithArms.getRunMP``, MekWithArms.java:450-451, ``countBadLegs``;
        trace 2026-11-25: a Hunchback and a Jenner on one leg report walk 1 /
        run 1)."""
        if self.bad_legs:
            return self.walk_mp
        return int(self.walk_mp * 1.5) + (self.walk_mp % 2)  # ceil(walk * 1.5)

    def destroyed_leg_piloting_modifier(self) -> int:
        """The destroyed-leg part of Java's base piloting roll: +5 per leg lost
        (``BipedMek.addEntityBonuses``, BipedMek.java:315-322), and
        ``AUTOMATIC_FAIL`` with both legs gone (``Entity.getBasePilotingRoll``,
        Entity.java:7909-7924). Java trace 2026-11-25: a one-legged Hunchback
        stands at 10.

        Counts only legs lost before the current phase: a leg destroyed this
        phase is still "doomed", not destroyed (``Entity.destroyLocation`` sets
        ARMOR_DOOMED; ``isLocationBad`` tests ARMOR_DESTROYED, which
        ``applyDamage`` sets after the phase's piloting rolls, TWPhaseEndManager
        FIRING / PHYSICAL then ``resetEntityPhase``)."""
        lost = [i for i in range(2) if self.leg_bad(i)]
        if len(lost) == 2:
            return AUTOMATIC_FAIL
        return 5 * len(lost)

    def leg_bad(self, i: int) -> bool:
        """Java ``isLocationBad`` for leg *i* (0 = RL, 1 = LL) in a piloting
        roll: destroyed in an earlier phase (``destroyed_leg_piloting_modifier``)."""
        loc = (Location.RL, Location.LL)[i]
        return self.loc_destroyed[loc] and loc not in self.locs_lost_this_phase

    def hip_bad(self, i: int) -> bool:
        """The hip slot of leg *i* is destroyed or breached: hit in an earlier
        phase (``Entity.applyDamage`` turns hit into destroyed), or flooded
        (``breach.breach_location`` clears ``hip_hit_this_phase``). Java
        ``getGoodCriticalSlots(HIP) == 0`` (Entity.java:5591-5593: a slot only
        *hit* this phase is still good)."""
        return self.hip_hits[i] and not self.hip_hit_this_phase[i]

    def leg_actuators_bad(self, i: int) -> int:
        """Destroyed or breached upper leg / lower leg / foot slots of leg *i*
        (Java ``countLegActuatorCrits``, Mek.java:734-750, before its
        ``isLocationBad`` test): hits of earlier phases."""
        return self.leg_actuator_hits[i] - self.leg_actuator_hits_this_phase[i]

    def has_hip_crit(self) -> bool:
        """Java ``Mek.hasHipCrit`` (Mek.java:680-703): a destroyed or breached
        hip slot (``hip_bad``: a hip only hit this phase does not count, Java
        ``getGoodCriticalSlots``, until ``applyDamage``) in a leg that is not bad
        (``legHasHipCrit``: ``isLocationBad``, ``leg_bad`` -- a leg lost this
        phase is only doomed). The one predicate of sprint MP (``sprint_mp``),
        Princess's decoration MPs (``princess_longrange.desired_mps``) and the
        running-with-damage term (``runs_with_damage``)."""
        return any(self.hip_bad(i) and not self.leg_bad(i) for i in range(2))

    def gyro_bad(self) -> bool:
        """A destroyed (or breached) gyro slot: Java ``getBadCriticalSlots(GYRO)``
        > 0, a hit of an earlier phase."""
        return self.gyro_hits - self.gyro_hits_this_phase > 0

    def runs_with_damage(self) -> bool:
        """The damage of Java ``Entity.checkRunningWithDamage`` (Entity.java:
        8171-8186): a bad gyro slot or a hip crit (``has_hip_crit``)."""
        return self.gyro_bad() or self.has_hip_crit()

    def lands_with_damage(self) -> bool:
        """The damage of Java ``Entity.checkLandingWithDamage`` (Entity.java:
        8338-8356): a bad gyro slot, or ``hasLegActuatorCrit`` (Entity.java:
        5743-5758): a bad hip / upper leg / lower leg / foot slot in either leg
        -- destroyed (a hit of an earlier phase, or every slot of a leg lost in
        an earlier phase), breached, or missing (a leg blown off, at once:
        Entity.destroyLocation marks the slots missing, :12524-12534). A leg
        destroyed by damage this phase has its slots only *hit*: not yet."""
        if self.gyro_bad():
            return True
        for i, loc in enumerate((Location.RL, Location.LL)):
            if (self.leg_bad(i) or loc in self.blown_off_locs
                    or self.hip_bad(i) or self.leg_actuators_bad(i) > 0):
                return True
        return False

    def base_piloting_target(self, movement_type: str | None = None) -> int:
        """Java ``Entity.getBasePilotingRoll(moved)`` for the sim's biped meks
        (*movement_type*: Java's ``getBasePilotingRoll(moveType)``, the unit's
        ``movement_type`` when None)
        (Entity.java:7874-8003), the one base every piloting roll of the sim
        uses. In Java's order:

        - a dead / doomed pilot (6+ hits): ``AUTOMATIC_FAIL``; an unconscious
          one: ``IMPOSSIBLE`` (:7880-7891);
        - a destroyed gyro on a mek that can fall (not prone): ``AUTOMATIC_FAIL``
          (:7892-7906). ``Mek.isGyroDestroyed`` counts *hit* slots
          (``getHitCriticalSlots``, Mek.java:5818-5830), so the second gyro hit
          counts the moment it is taken;
        - both legs destroyed (in earlier phases, ``destroyed_leg_piloting_modifier``):
          ``AUTOMATIC_FAIL`` (:7909-7924); shut down: ``AUTOMATIC_FAIL`` (:7940-7951);
        - else skill + ``addEntityBonuses``: +3 once for a gyro with a
          *destroyed* slot (``getBadCriticalSlots``, standard gyro, Mek.java:
          3411-3437), the small cockpit +1 (:3459-3469), and per leg
          (BipedMek.java:315-348) +5 destroyed, else +2 for a destroyed hip
          (and nothing for that leg's other actuators: TacOps leg damage is
          off), else +1 per destroyed upper leg / lower leg / foot actuator.
          A slot hit this phase is only "hit" until ``Entity.applyDamage``
          ends the phase (:7402-7410), so it is not in these terms yet
          (``gyro_hits_this_phase`` / ``hip_hit_this_phase`` /
          ``leg_actuator_hits_this_phase``); the trigger it queued carries it.
          A leg blown off this phase has its slots *missing* at once, which
          counts: +2 for its hip (``blown_off_this_phase``), +5 from the next
          phase on.
          ``addConditionBonuses``: +2 after a sprint (:8013-8015); no weather
          on the harness's boards. Quirks are off (``hasQuirk`` needs the
          StratOps quirks option, default false, Entity.java:13838-13841), so
          the Locust's cramped cockpit adds nothing. The terrain modifier of
          the movement-phase rolls (``addPilotingModifierForTerrain``) is 0 on
          every sim terrain (``movement.terrain_psr_modifier``)."""
        # Entity.java:7880-7891: a dead pilot fails, an unconscious one cannot roll
        if self.crew_dead or self.crew_killed or self.pilot_hits >= 6:
            return AUTOMATIC_FAIL
        if self.unconscious:
            return IMPOSSIBLE
        if self.gyro_hits >= 2 and not self.prone:
            return AUTOMATIC_FAIL
        legs = self.destroyed_leg_piloting_modifier()
        if legs >= AUTOMATIC_FAIL:
            return AUTOMATIC_FAIL
        # A shut-down mek fails every piloting roll (Entity.java:7937-7947)
        if self.shutdown:
            return AUTOMATIC_FAIL
        target = (self.template.piloting + self.template.cockpit_modifier
                  + (3 if self.gyro_bad() else 0) + legs)
        for i in range(2):
            if self.leg_bad(i):
                continue
            if (Location.RL, Location.LL)[i] in self.blown_off_this_phase:
                target += 2             # its hip slot "missing" (a missing slot is bad)
                continue
            if self.hip_bad(i):
                target += 2
                continue
            target += self.leg_actuators_bad(i)
        if (self.movement_type if movement_type is None else movement_type) == "sprint":
            target += 2
        return target

    def java_moved(self) -> str:
        """Java's ``Entity.moved`` now: the type before the move while the
        unit's own move is processed (``moved_before_move``), else
        ``movement_type``."""
        return self.movement_type if self.moved_before_move is None else self.moved_before_move

    @property
    def sprint_mp(self) -> int:
        """Current sprint MP (TacOps; ``Mek.getSprintMP``, Mek.java:1050-1069):
        twice the walk MP, the run MP with a hip hit (``has_hip_crit``: a hip
        in a destroyed leg does not count)."""
        if self.has_hip_crit():
            return self.run_mp
        return self.walk_mp * 2

    @property
    def jump_mp(self) -> int:
        """Current jump MP: one per working jump jet.

        Matches Java ``Mek.getJumpMP()``: not reduced by heat (unlike walk
        MP), nor by a destroyed leg (Java trace 2026-11-25: a Jenner on one leg
        reports jump 5); a jet in a destroyed location is lost with it. Jumps
        of a legged unit are still filtered out by the landing roll at +5
        (``movement._enumerate_jump_moves``). Java counts ``Mounted::isOperable``
        jets (Mek.java:1095-1098): a jet hit this phase, or in a location
        destroyed by damage this phase, still lifts until ``applyDamage``
        (``jets_hit_this_phase``; tests/test_damage_timing.py, Java's probe).
        """
        if self.template.jump_mp == 0:
            return 0
        total_jj = sum(self.template.jump_jet_locations.values())
        operable_jj = (sum(self.jump_jets_remaining.values())
                       + sum(self.jets_hit_this_phase.values()))
        destroyed_jj = total_jj - operable_jj
        return max(0, self.template.jump_mp - destroyed_jj)

    def operable_jets(self, loc) -> int:
        """Jump jets of *loc* that lift (Java ``isOperable``; for a torso
        ``Mek.torsoJumpJets``' ``!isDestroyed() && !isBreached()``,
        Mek.java:1317-1326): not destroyed in an earlier phase, breached or
        missing; a jet hit this phase counts (``jets_hit_this_phase``)."""
        return self.jump_jets_remaining.get(loc, 0) + self.jets_hit_this_phase.get(loc, 0)

    @property
    def effective_heat_sinks(self) -> int:
        """Working heat sinks (a count; see ``heat_capacity`` for what they sink)."""
        return max(0, self.template.heat_sinks - self.heat_sinks_destroyed
                   - self.heat_sinks_breached)

    @property
    def heat_capacity(self) -> int:
        """Heat sunk per turn out of water: working sinks x heat per sink.

        Matches Java ``Mek.getHeatCapacity()`` (1 per single sink, 2 per double;
        a destroyed double sink removes 2; a sink in a breached location is
        skipped like a destroyed one, Mek.java:1576).
        """
        return self.effective_heat_sinks * self.template.heat_sink_capacity

    @property
    def gunnery_modifier(self) -> int:
        """Heat-based gunnery penalty (Java Entity.getHeatFiringModifier): +1 at
        heat 8, 13, 17 and 24; nothing beyond +4 without the TacOps heat option."""
        return sum(self.heat >= h for h in (8, 13, 17, 24))

    def arm_actuator_modifier(self, loc: Location) -> int:
        """To-hit modifier from arm actuator damage for weapons in the given location."""
        if loc == Location.RA:
            arm_idx = 0
        elif loc == Location.LA:
            arm_idx = 1
        else:
            return 0
        if self.shoulder_destroyed[arm_idx]:
            return 4
        mod = 0
        if self.upper_arm_destroyed[arm_idx]:
            mod += 1
        if self.lower_arm_destroyed[arm_idx]:
            mod += 1
        return mod

    def is_alive(self) -> bool:
        """Unit is still in the fight."""
        return not self.destroyed

    def clear_turn_state(self) -> None:
        """Reset per-turn tracking."""
        self.moved_hexes = 0
        self.movement_type = "none"
        self.moved_this_phase = False
        self.mp_used = 0
        self.standup_attempts = 0
        self.fell = False
        self.ko_this_round = False      # Java Entity.newRound -> Crew.setKoThisRound(false)
        self.spotting = False           # Java Entity.newRound -> setSpotting(false)
        self.start_damage_phase()
        self.pending_psrs = []

    def start_damage_phase(self) -> None:
        """Reset what is tracked per phase of damage (firing, physical)."""
        self.damage_this_phase = 0
        self.apply_damage_marks()

    def apply_damage_marks(self) -> None:
        """Java ``Entity.applyDamage``: slots hit so far become destroyed and
        locations lost so far stop being "destroyed this phase".  Called at the
        start of every damage phase and before each continued movement turn
        after a fall (``MovePathHandler``).  ``damage_this_phase`` is not reset
        here (Java resets ``damageThisPhase`` only between phases)."""
        self.locs_lost_this_phase = set()
        self.crit_locs_this_phase = set()
        self.gyro_hits_this_phase = 0
        self.blown_off_this_phase = set()
        self.hip_hit_this_phase = [False, False]
        self.leg_actuator_hits_this_phase = [0, 0]
        self.leg_slots_hit_this_phase = [set(), set()]
        self.weapons_hit_this_phase = set()
        self.jets_hit_this_phase = {}

    def front_armor(self, loc: Location) -> int:
        return self.armor[loc][0]

    def rear_armor(self, loc: Location) -> int:
        return self.armor[loc][1]

    def internal(self, loc: Location) -> int:
        return self.armor[loc][2]

    def max_front_armor(self, loc: Location) -> int:
        return self.template.armor[loc][0]

    def max_rear_armor(self, loc: Location) -> int:
        return self.template.armor[loc][1]

    def max_internal(self, loc: Location) -> int:
        return self.template.armor[loc][2]

    def to_obs_dict(self) -> dict:
        """Produce unit dict matching Java's ObservationBuilder format."""
        armor_list = []
        exposed = any(self.loc_status)
        for loc in Location:
            loc_dict: dict = {
                "location": LOC_NAMES[loc],
                "armor": self.armor[loc][0],
                "armor_max": self.template.armor[loc][0],
                "internal": self.armor[loc][2],
                "internal_max": self.template.armor[loc][2],
            }
            rear_max = self.template.armor[loc][1]
            if rear_max > 0:
                loc_dict["rear_armor"] = self.armor[loc][1]
                loc_dict["rear_armor_max"] = rear_max
            if exposed:
                # Java ObservationBuilder.writeArmor (megamek rl-building-fields):
                # ILocationExposureStatus and the hull-breach flag. Written only
                # for a unit with a location that is not NORMAL, so the record
                # of a game without water is what it was before the rule.
                loc_dict["exposure"] = self.loc_status[loc]
                loc_dict["breached"] = self.loc_status[loc] < 0
            armor_list.append(loc_dict)

        weapons_list = []
        for i, w in enumerate(self.template.weapons):
            eff_damage = w.damage * w.cluster_size if w.is_cluster else w.damage
            wdict: dict = {
                "name": w.name,
                "location": int(w.location),
                "damage": eff_damage,
                "min_range": w.min_range,
                "short_range": w.short_range,
                "medium_range": w.medium_range,
                "long_range": w.long_range,
                # Java's field: ``Mounted.isDestroyed()`` (ObservationBuilder
                # writeWeapons): a mount hit this phase reads destroyed only
                # from ``applyDamage`` on, a breached one is ``breached``
                # (written below when a location is exposed), a missing one (a
                # blown-off limb: the location is in ``blown_off``) never
                # reads destroyed. Readers that mean "cannot be used" (Java
                # ``isCrippled`` / ``isReady``: destroyed, breached or missing)
                # read ``reward.weapon_unusable``.
                "destroyed": self.weapon_mount_destroyed[i] and i not in self.weapons_hit_this_phase,
                # Java's Mounted.isDestroyed() (Unit.weapon_mount_destroyed):
                # False for a missing mount of a blown-off limb
                "mount_destroyed": self.weapon_mount_destroyed[i],
                # Dry ammo-fed weapon: Princess leaves it out of her damage
                # estimates (Java FireControl.getMaxDamageAtRange skips
                # weapon.isCrippled()).
                "out_of_ammo": not self.has_ammo_for(i),
            }
            if w.damage_short > 0:
                wdict["damage_short"] = w.damage_short
                wdict["damage_medium"] = w.damage_medium
                wdict["damage_long"] = w.damage_long
            if exposed:
                wdict["breached"] = self.weapon_breached(i)
            weapons_list.append(wdict)

        return {
            "id": self.entity_id,
            "owner": self.owner,
            "chassis": self.template.chassis,
            "model": self.template.model,
            "tonnage": self.template.tonnage,
            "bv": self.template.bv,
            "x": self.x,
            "y": self.y,
            "facing": self.facing,
            "mp_walk": self.walk_mp,
            "mp_run": self.run_mp,
            "mp_sprint": self.sprint_mp,
            "mp_jump": self.jump_mp,
            "heat": self.heat,
            # This round's movement so far (Java Entity.mpUsed / delta_distance):
            # zero until the unit has moved, so in the observation of a round
            # the RL unit moves second they are the enemy's finished move.
            # delta_distance is moved_hexes = Java's Entity.delta_distance
            # (MovePath.getHexesMoved(): hexes since the last forward / backward
            # gear change; movement.java_step_distances).
            "mp_used": self.mp_used,
            "delta_distance": self.moved_hexes,
            "prone": self.prone,
            "destroyed": self.destroyed,
            "deployed": self.deployed,
            "retreated": False,
            "armor": armor_list,
            "weapons": weapons_list,
            # Battle Value state (battle_value): equipment mounts Java counts
            # destroyed (Unit.equipment_mount_destroyed), limbs blown off
            "equipment_mount_destroyed": list(self.equipment_mount_destroyed),
            "blown_off": sorted(int(loc) for loc in self.blown_off_locs),
            # The AMS is not in the sim's weapon list (Java's observation lists
            # it there); Princess's range check counts it as a ready weapon
            # (princess_physical._in_weapon_range). None: no AMS.
            "ams_ready": (not self.ams_destroyed
                          and not self.loc_destroyed[self.template.ams_location]
                          and not self.loc_breached(self.template.ams_location))
                         if self.template.has_ams else None,
            # AMS ammunition left (Princess's damage estimate counts the AMS
            # only then, princess._sum_weapon_damage); None: no AMS
            "ams_ammo": self.has_ams_ammo() if self.template.has_ams else None,
            # Princess's physical-attack guess reads these (princess_physical.py),
            # as Java's observation carries them; movement_type is sim-only
            # (Java's Entity.moved, which the observation does not carry).
            "piloting": self.template.piloting,
            "shutdown": self.shutdown,
            # sim-only (Java's observation has no consciousness field; its
            # firing report's ``immobile`` covers it): Princess's physical guess
            # reads it as Java's EntityState.isImmobile()
            "crew_unconscious": self.unconscious,
            "crew_dead": self.crew_dead or self.crew_killed,
            "movement_type": self.movement_type,
            "crit_state": {
                "engine_hits": self.engine_hits,
                "gyro_hits": self.gyro_hits,
                "sensor_hits": self.sensor_hits,
                # Java ObservationBuilder.writeCritState: crew hits (not read
                # by observation.py: no feature, see the pilot-damage entry)
                "pilot_hits": self.pilot_hits,
                "cockpit_hits": self.cockpit_hits,
                "right_leg": self._leg_crit_obs(0),
                "left_leg": self._leg_crit_obs(1),
            },
        }

    def _leg_crit_obs(self, i: int) -> dict:
        """One leg's actuator hits as Java's ``crit_state`` reports them
        (leg 0 = right, 1 = left)."""
        loc = (Location.RL, Location.LL)[i]
        # every slot as Java's ``getBadCriticalSlots`` counts it (destroyed,
        # breached or missing, Entity.java:5599-5601: not a hit of this
        # phase): a leg destroyed by damage has every slot destroyed from
        # ``applyDamage`` on (``leg_bad``), a blown-off one every slot missing
        # at once (DamageTimingObsProbe.java)
        gone = self.leg_bad(i) or loc in self.blown_off_locs
        hit_now = self.leg_slots_hit_this_phase[i]
        hip = self.hip_bad(i) or gone

        def bad(flags, name):
            return int(gone or (flags[i] and name not in hit_now))
        # ``destroyed``: Java ``isLocationBad`` (sim-only field; Java's
        # observation has none, princess_physical._loc_bad)
        return {"destroyed": bool(self.leg_bad(i)),
                "hip_hits": int(hip),
                "upper_leg_hits": bad(self.upper_leg_destroyed, "upper_leg"),
                "lower_leg_hits": bad(self.lower_leg_destroyed, "lower_leg"),
                "foot_hits": bad(self.foot_destroyed, "foot")}

    def kick_leg_state(self) -> dict:
        """What Princess's kick guess reads off the unit itself (Java
        FireControl.guessToHitModifierPhysical, FireControl.java:570-585), in
        the dict ``princess_physical.obs_with_elevation`` builds:
        ``hip_crit`` = ``Mek.hasHipCrit`` (a destroyed or breached hip in a
        leg that is not bad; a hip only hit this phase, or missing with its
        limb, is still good: ``getGoodCriticalSlots``, Mek.java:680-703) and
        ``right_leg_damaged`` = not ``hasWorkingSystem`` per right-leg
        actuator (upper leg, lower leg, foot; Entity.java:5763-5775:
        ``isDamaged`` = hit or destroyed, so a hit of this phase and every
        slot of a leg destroyed by damage count at once, a missing slot of a
        blown-off leg does not; breached counts)."""
        return {"hip_crit": self.has_hip_crit(),
                "right_leg_damaged": self.leg_actuators_damaged(0)}

    def leg_actuators_damaged(self, i: int) -> list:
        """Not ``hasWorkingSystem`` for the upper leg, lower leg and foot of
        leg *i* (0 = RL, 1 = LL): see ``kick_leg_state``."""
        loc = (Location.RL, Location.LL)[i]
        lost = self.loc_destroyed[loc] and loc not in self.blown_off_locs
        return [bool(flags[i] or lost) for flags in
                (self.upper_leg_destroyed, self.lower_leg_destroyed, self.foot_destroyed)]

    def has_ammo_for(self, weapon_idx: int) -> bool:
        """Check if there's ammo available for the given weapon."""
        w = self.template.weapons[weapon_idx]
        # Ammo-fed weapons are the ones the template carries a bin for (missiles,
        # autocannon, machine guns); energy weapons have none and always fire.
        bins = [i for i, ab in enumerate(self.template.ammo) if ab.weapon_name == w.name]
        if not bins:
            return True
        # a bin in a breached location feeds nothing (``bin_breached``)
        return any(self.ammo_remaining[i] > 0 and not self.bin_breached(i) for i in bins)

    def shots_left_for(self, weapon_idx: int) -> int | None:
        """Rounds left across every bin that feeds the weapon; None for energy weapons."""
        w = self.template.weapons[weapon_idx]
        bins = [i for i, ab in enumerate(self.template.ammo) if ab.weapon_name == w.name]
        if not bins:
            return None
        return sum(self.ammo_remaining[i] for i in bins if not self.bin_breached(i))

    def weapon_inoperable(self, weapon_idx: int) -> bool:
        """Java ``Mounted.isCrippled()`` for a weapon (Mounted.java:1233-1251):
        destroyed, its location gone or breached (``useless``), or ammo-fed
        with no usable round left in any bin of its type
        (``getTotalAmmoOfType`` sums ``getUsableShotsLeft``: nothing from a
        breached bin)."""
        w = self.template.weapons[weapon_idx]
        return (self.weapon_destroyed[weapon_idx] or self.loc_destroyed[w.location]
                or self.weapon_breached(weapon_idx)
                or not self.has_ammo_for(weapon_idx))

    def has_viable_weapons(self) -> bool:
        """Java ``Entity.hasViableWeapons()``: the operable weapons add up to at least
        5 points of damage, or one of them reaches 6+ hexes.

        Damage is ``Compute.computeTotalDamage``: the weapon's listed damage, or the
        rack size for cluster (SRM / LRM) and variable-damage weapons.
        """
        total = 0
        for i, w in enumerate(self.template.weapons):
            if self.weapon_inoperable(i):
                continue
            if w.long_range >= 6:
                return True
            if w.is_cluster:
                total += w.cluster_size
            elif w.damage_short > 0:
                total += w.damage_short
            else:
                total += w.damage
        return total >= 5

    def is_crippled(self, pilot_hits: int | None = None) -> bool:
        """Java ``Mek.isCrippled()``: the Forced Withdrawal trigger (TW p.258).

        True when 3+ limbs or 2+ torsos have taken internal damage (a torso counts
        once its front armor is gone), a side torso is destroyed, the engine has 2
        hits or 1 with one or more gyro hits, both sensor slots are hit, the pilot has taken
        4+ hits, or no viable weapon is left (``has_viable_weapons``) — which is how
        an UrbanMech whose AC/10 bin runs dry becomes crippled with full armor.

        Status only: the sim does not act on it (its Princess never withdraws; see
        docs/sim-status.md "Forced withdrawal"). The sim tracks pilot damage
        since 2026-11-26: ``pilot_hits`` defaults to the unit's own
        (cross-validation callers may pass Java's).
        The AMS (an ammo weapon in Java's list, equipment here) is not counted; it
        never decides the result for a supported unit.
        """
        t = self.template
        def internal_damaged(loc: Location) -> bool:
            return self.armor[loc][2] < t.armor[loc][2]
        limbs = sum(internal_damaged(loc) for loc in
                    (Location.RL, Location.LL, Location.LA, Location.RA))
        if limbs >= 3:
            return True
        torsos = sum(internal_damaged(loc) and self.armor[loc][0] < 1 for loc in
                     (Location.CT, Location.LT, Location.RT))
        if torsos >= 2:
            return True
        if self.loc_destroyed[Location.LT] or self.loc_destroyed[Location.RT]:
            return True
        # an engine hit with any gyro hit (upstream Mek.isCrippled, Mek.java:6975:
        # >= 1 each; engine 1 + gyro 2 was HEAVY before the merge)
        if self.engine_hits >= 2 or (self.engine_hits >= 1 and self.gyro_hits >= 1):
            return True
        if self.sensor_hits > 1:
            return True
        if (self.pilot_hits if pilot_hits is None else pilot_hits) >= 4:
            return True
        return not self.has_viable_weapons()

    def consume_ammo(self, weapon_idx: int) -> None:
        """Consume one shot of ammo for the given weapon."""
        w = self.template.weapons[weapon_idx]
        for i, ab in enumerate(self.template.ammo):
            if (ab.weapon_name == w.name and self.ammo_remaining[i] > 0
                    and not self.bin_breached(i)):
                self.ammo_remaining[i] -= 1
                return

    def has_ams_ammo(self) -> bool:
        """AMS ammunition left: Java's ``Entity.getTotalAmmoOfType(...) >= 1``
        (Entity.java:4605-4614), which sums ``getUsableShotsLeft`` -- 0 for a
        bin that is destroyed (a critical hit: ``ammo_slot_hit``) or missing /
        in a destroyed location (Mounted.java:787-792). The sim also empties
        such a bin (``firing._apply_critical_choice``, ``_destroy_location``);
        the checks make the rule explicit."""
        for i, ab in enumerate(self.template.ammo):
            if (ab.weapon_name == "AMS" and self.ammo_remaining[i] > 0
                    and not self.ammo_slot_hit[i] and not self.loc_destroyed[ab.location]
                    and not self.bin_breached(i)):
                return True
        return False

    def consume_ams_ammo(self) -> None:
        """Consume one shot of AMS ammo."""
        for i, ab in enumerate(self.template.ammo):
            if (ab.weapon_name == "AMS" and self.ammo_remaining[i] > 0
                    and not self.bin_breached(i)):
                self.ammo_remaining[i] -= 1
                return
