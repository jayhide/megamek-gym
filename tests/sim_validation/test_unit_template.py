"""Tier 1: Unit template validation (armor, weapons, MP at game start)."""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.sim.unit import UNIT_TEMPLATES, LOC_NAMES


@dataclass
class UnitTemplateResult:
    unit_name: str = ""
    mismatches: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches


@dataclass
class InitialFacingResult:
    mismatches: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches


def validate_initial_facing(
    raw_obs: dict,
    rl_owner_id: int,
    template_name: str = "Trebuchet TBT-5S",
    princess: bool = True,
) -> InitialFacingResult:
    """Compare initial unit facings between sim Game and Java observation.

    Deploys a sim Game on Java's deployment hexes (``deployment_state``,
    captured before any movement, regardless of initiative order) once for
    each deployment order and compares its deployment facings with Java's
    (T-880). The order is not in the observation (Java's round-0 initiative
    roll is overwritten by round 1's), so Java's facings must be the sim's for
    one of the two orders; in a dual-bot game (*princess* False) the order
    does not matter. Any number of opponents.
    """
    from megamek_gym.sim.game import Game

    result = InitialFacingResult()

    deployment = raw_obs.get("deployment_state")
    if deployment is None:
        result.mismatches.append(
            "deployment_state missing from observation "
            "(Java bridge may need updating)"
        )
        return result

    rl = [u for u in deployment if u.get("owner") == rl_owner_id]
    opps = sorted((u for u in deployment if u.get("owner") != rl_owner_id), key=lambda u: u["id"])
    if len(rl) != 1 or not opps:
        result.mismatches.append(f"deployment_state: {len(rl)} RL units, {len(opps)} opponents")
        return result
    java = [rl[0]["facing"]] + [u["facing"] for u in opps]

    by_order = {}
    for rl_first in (True, False):
        game = Game(
            rl_unit_name=template_name,
            opponent_unit_names=[template_name] * len(opps),
            rl_start=(rl[0]["x"], rl[0]["y"]),
            opp_starts=[(u["x"], u["y"]) for u in opps],
        )
        if not princess:
            game.opponent_move_source = "legal"
        game._roll_deployment_initiative = lambda first=rl_first: first
        game.reset()
        by_order[rl_first] = list(game.deploy_facings)

    if java not in by_order.values():
        result.mismatches.append(
            f"facings (RL unit first): java={java} sim={by_order[True]} if the RL unit "
            f"deployed first, {by_order[False]} if it deployed last"
        )

    return result


def validate_unit_template(java_unit_dict: dict,
                           template_name: str = "Trebuchet TBT-5S") -> UnitTemplateResult:
    """Compare sim unit template against Java unit at game start (round 1)."""
    result = UnitTemplateResult(unit_name=template_name)
    tmpl = UNIT_TEMPLATES.get(template_name)

    if tmpl is None:
        result.mismatches.append(f"Template '{template_name}' not found in sim")
        return result

    # Battle Value (base BV, registered by RLGameRunner at load time)
    java_bv = java_unit_dict.get("bv")
    if java_bv is None:
        result.mismatches.append("bv missing from Java obs (Java bridge may need updating)")
    elif java_bv != tmpl.bv:
        result.mismatches.append(f"bv: sim={tmpl.bv} java={java_bv}")

    # Walk/run/jump MP
    java_walk = java_unit_dict.get("mp_walk", -1)
    java_run = java_unit_dict.get("mp_run", -1)
    java_jump = java_unit_dict.get("mp_jump", -1)

    if java_walk != tmpl.walk_mp:
        result.mismatches.append(f"walk_mp: sim={tmpl.walk_mp} java={java_walk}")
    if java_run != tmpl.run_mp:
        result.mismatches.append(f"run_mp: sim={tmpl.run_mp} java={java_run}")
    if java_jump != tmpl.jump_mp:
        result.mismatches.append(f"jump_mp: sim={tmpl.jump_mp} java={java_jump}")

    # Per-location armor
    java_armor = java_unit_dict.get("armor", [])
    for ja in java_armor:
        loc_name = ja.get("location", "")
        if loc_name not in LOC_NAMES:
            result.mismatches.append(f"Unknown location in Java obs: {loc_name}")
            continue

        from megamek_gym.sim.unit import Location
        loc_idx = LOC_NAMES.index(loc_name)
        loc = Location(loc_idx)
        sim_front, sim_rear, sim_internal = tmpl.armor[loc]

        java_front = ja.get("armor_max", -1)
        java_rear = ja.get("rear_armor_max", 0)
        java_internal = ja.get("internal_max", -1)

        if java_front != sim_front:
            result.mismatches.append(
                f"{loc_name} front_armor_max: sim={sim_front} java={java_front}"
            )
        if java_rear != sim_rear:
            result.mismatches.append(
                f"{loc_name} rear_armor_max: sim={sim_rear} java={java_rear}"
            )
        if java_internal != sim_internal:
            result.mismatches.append(
                f"{loc_name} internal_max: sim={sim_internal} java={java_internal}"
            )

    # Weapons
    # (Java lists an Anti-Missile System as a weapon; the sim models it as
    # has_ams / ams_location, compared in _validate_pristine_details.)
    java_weapons = [w for w in java_unit_dict.get("weapons", [])
                    if w.get("name") != _JAVA_AMS_WEAPON]
    sim_weapons = tmpl.weapons

    # Java may list weapons in a different order, so match by name+location
    if len(java_weapons) != len(sim_weapons):
        result.mismatches.append(
            f"weapon count: sim={len(sim_weapons)} java={len(java_weapons)}"
        )

    # Validate ranges on matched weapons (ignoring order differences)
    java_by_key: dict[tuple, dict] = {}
    for jw in java_weapons:
        key = (jw.get("name", ""), jw.get("location", -1))
        java_by_key.setdefault(key, []).append(jw)

    sim_by_key: dict[tuple, list] = {}
    for sw in sim_weapons:
        key = (sw.name, int(sw.location))
        sim_by_key.setdefault(key, []).append(sw)

    for key, sim_list in sim_by_key.items():
        java_list = java_by_key.get(key, [])
        if len(java_list) != len(sim_list):
            result.mismatches.append(
                f"weapon '{key[0]}' at loc {key[1]}: "
                f"sim count={len(sim_list)} java count={len(java_list)}"
            )
            continue

        for sw, jw in zip(sim_list, java_list):
            # Java serializes effective damage for all weapons:
            # direct-fire: raw damage, cluster: rackSize * per-missile damage
            java_dmg = jw.get("damage", -1)
            if sw.is_cluster:
                expected = sw.damage * sw.cluster_size
            else:
                expected = sw.damage
            if java_dmg >= 0 and java_dmg != expected:
                result.mismatches.append(
                    f"weapon '{sw.name}' damage: sim={expected} java={java_dmg}"
                )

            # Ranges: Java sends Integer.MIN_VALUE for "no min range"
            for rng_name in ("short_range", "medium_range", "long_range"):
                java_val = jw.get(rng_name, -1)
                sim_val = getattr(sw, rng_name)
                if java_val != sim_val:
                    result.mismatches.append(
                        f"weapon '{sw.name}' {rng_name}: sim={sim_val} java={java_val}"
                    )

            # min_range: Java sends Integer.MIN_VALUE when there's no min range
            java_min = jw.get("min_range", 0)
            if java_min == -2147483648:  # Integer.MIN_VALUE = no min range
                java_min = 0
            if java_min != sw.min_range:
                result.mismatches.append(
                    f"weapon '{sw.name}' min_range: sim={sw.min_range} java={java_min}"
                )

    result.mismatches += _validate_pristine_details(java_unit_dict, tmpl)
    return result


# Java ammo type (AmmoType internal name) -> the sim weapon it feeds.
_JAVA_AMMO_WEAPON = {
    "IS Ammo AC/20": "AC/20",
    "IS Ammo AC/10": "AC/10",
    "IS Ammo SRM-4": "SRM 4",
    "IS Ammo SRM-6": "SRM 6",
    "IS Ammo MG - Full": "Machine Gun",
    "ISAMS Ammo": "AMS",
}

# Java critical-slot names -> the label of the sim's critical_pool entry.
_JAVA_SYSTEM_SLOT = {
    "Life Support": "life_support", "Sensors": "sensors", "Engine": "engine",
    "Hip": "hip", "Upper Leg": "upper_leg", "Lower Leg": "lower_leg", "Foot": "foot",
    "Shoulder": "shoulder", "Upper Arm": "upper_arm", "Lower Arm": "lower_arm",
    "Hand": "hand",
}
_JAVA_EQUIPMENT_SLOT = {
    "Heat Sink": "heat_sink", "Double Heat Sink": "heat_sink", "Jump Jet": "jump_jet",
    "Anti-Missile System": "equipment:AMS",
    "Improved C3 Computer (C3I)": "equipment:C3i",
}
_JAVA_AMS_WEAPON = "Anti-Missile System"


def _java_slot_label(slot: dict, weapon_names: set[str]) -> str:
    name = slot["name"]
    if slot["type"] == "system":
        if name.endswith("Cockpit"):
            return "cockpit"
        if name.endswith("Gyro"):
            return "gyro"
        return _JAVA_SYSTEM_SLOT.get(name, f"system:{name}")
    if name in _JAVA_EQUIPMENT_SLOT:
        return _JAVA_EQUIPMENT_SLOT[name]
    if "Ammo" in name:
        return "ammo"
    if name in weapon_names:
        return f"weapon:{name}"
    return f"equipment:{name}"


def _sim_slot_label(entry: tuple, tmpl) -> str:
    kind, idx = entry
    if kind == "weapon":
        return f"weapon:{tmpl.weapons[idx].name}"
    if kind == "ammo":
        return "ammo"
    if kind == "equipment":
        return f"equipment:{tmpl.equipment[idx].name}"
    if kind == "spent":
        return idx
    return str(idx)


def _validate_pristine_details(java: dict, tmpl) -> list[str]:
    """Everything else the bridge reports for a pristine unit, exact.

    Tonnage, pilot skills, weapon heat and critical-slot count, the AMS, ammo
    bins (weapon fed, location, shots, explosion damage) and the per-location
    table of *hittable* critical slots against the sim's ``critical_pool``.
    Added 2026-11-25 (docs/experiments/2026-11-25-unit-template-crossval.md):
    the comparison above ran on one unit and saw none of these.
    """
    from collections import Counter

    from megamek_gym.sim.firing import _ammo_explosion_damage, critical_pool
    from megamek_gym.sim.unit import Location, Unit

    out: list[str] = []

    def need(d: dict, key: str, what: str):
        if key not in d:
            out.append(f"{what} missing from Java obs (recompile ../megamek: "
                       "./gradlew :megamek:compileJava -q)")
            return None
        return d[key]

    weight = need(java, "weight", "weight")
    if weight is not None and weight != tmpl.tonnage:
        out.append(f"tonnage: sim={tmpl.tonnage} java={weight}")
    auto_eject = need(java, "auto_eject", "auto_eject")
    if auto_eject is not None and auto_eject != tmpl.auto_eject:
        out.append(f"auto_eject: sim={tmpl.auto_eject} java={auto_eject}")
    sim_case = any(e.name == "CASE" for e in tmpl.equipment)
    if java.get("has_case") != sim_case:
        out.append(f"has_case: sim={sim_case} java={java.get('has_case')}")
    for skill in ("gunnery", "piloting"):
        if java.get(skill) != getattr(tmpl, skill):
            out.append(f"{skill}: sim={getattr(tmpl, skill)} java={java.get(skill)}")

    # Weapon heat / slots, by (name, location); Java lists the AMS as a weapon,
    # the sim carries it as has_ams / ams_location.
    java_weapons = java.get("weapons", [])
    java_ams = [w for w in java_weapons if w.get("name") == _JAVA_AMS_WEAPON]
    if bool(java_ams) != tmpl.has_ams:
        out.append(f"has_ams: sim={tmpl.has_ams} java={bool(java_ams)}")
    elif java_ams and java_ams[0].get("location") != int(tmpl.ams_location):
        out.append(f"ams_location: sim={int(tmpl.ams_location)} "
                   f"java={java_ams[0].get('location')}")
    java_hs = Counter()
    for w in java_weapons:
        if w.get("name") == _JAVA_AMS_WEAPON:
            continue
        if need(w, "heat", "weapon heat") is None or need(w, "slots", "weapon slots") is None:
            return out
        java_hs[(w["name"], w["location"], w["heat"], w["slots"])] += 1
    sim_hs = Counter((w.name, int(w.location), w.heat, w.slots) for w in tmpl.weapons)
    if java_hs != sim_hs:
        out.append("weapons (name, location, heat, slots): "
                   f"sim-only={sorted((sim_hs - java_hs).elements())} "
                   f"java-only={sorted((java_hs - sim_hs).elements())}")

    # Ammo bins
    unit = Unit(tmpl, entity_id=0, owner=0)
    java_bins = Counter()
    for a in java.get("ammo", []):
        if need(a, "explosion_damage", "ammo explosion_damage") is None:
            return out
        java_bins[(_JAVA_AMMO_WEAPON.get(a["type"], a["type"]), a["location"],
                   a["shots_remaining"], a["explosion_damage"])] += 1
    sim_bins = Counter(
        (a.weapon_name, int(a.location), a.shots,
         a.shots * _ammo_explosion_damage(unit, i))
        for i, a in enumerate(tmpl.ammo))
    if java_bins != sim_bins:
        out.append("ammo (weapon, location, shots, explosion damage): "
                   f"sim-only={sorted((sim_bins - java_bins).elements())} "
                   f"java-only={sorted((java_bins - sim_bins).elements())}")

    # Hittable critical slots per location
    crit_slots = need(java.get("crit_state") or {}, "crit_slots", "crit_slots")
    if crit_slots is None:
        return out
    weapon_names = {w.get("name") for w in java_weapons}
    leg_sink_slots = 0
    for loc in Location:
        loc_name = LOC_NAMES[loc]
        java_pool = Counter(
            _java_slot_label(s, weapon_names)
            for s in crit_slots.get(loc_name, []) if s["hittable"])
        sim_pool = Counter(_sim_slot_label(e, tmpl) for e in critical_pool(unit, loc))
        if java_pool != sim_pool:
            out.append(f"{loc_name} hittable crit slots: "
                       f"sim-only={sorted((sim_pool - java_pool).elements())} "
                       f"java-only={sorted((java_pool - sim_pool).elements())}")
        if loc in (Location.RL, Location.LL):
            leg_sink_slots += java_pool["heat_sink"]

    # Leg-mounted sinks (depth-1 water cooling, Mek.sinksUnderwater)
    java_leg_sinks = leg_sink_slots // tmpl.dhs_slots
    if java_leg_sinks != tmpl.leg_heat_sinks:
        out.append(f"leg_heat_sinks: sim={tmpl.leg_heat_sinks} java={java_leg_sinks}")
    return out


def validate_heat_sinks(java_unit_dict: dict, template_name: str) -> UnitTemplateResult:
    """Compare the sim template's heat sinks with Java's for a pristine unit.

    Two numbers, both exact: the sink *count* (``Mek.heatSinks()``) and the heat
    *capacity* (``Mek.getHeatCapacity()``, 2 per double sink). The sim used the
    count as capacity until 2026-11-24, which a count comparison cannot see
    (docs/experiments/2026-11-24-preta-double-heat-sinks.md).
    """
    result = UnitTemplateResult(unit_name=template_name)
    tmpl = UNIT_TEMPLATES.get(template_name)
    if tmpl is None:
        result.mismatches.append(f"Template '{template_name}' not found in sim")
        return result
    crit = java_unit_dict.get("crit_state") or {}
    java_count = crit.get("heat_sinks_total")
    java_capacity = crit.get("heat_capacity")
    if java_count is None:
        result.mismatches.append("heat_sinks_total missing from Java obs")
    elif java_count != tmpl.heat_sinks:
        result.mismatches.append(f"heat sink count: sim={tmpl.heat_sinks} java={java_count}")
    sim_capacity = tmpl.heat_sinks * tmpl.heat_sink_capacity
    if java_capacity is None:
        result.mismatches.append(
            "heat_capacity missing from Java obs (recompile ../megamek: "
            "./gradlew :megamek:compileJava -q)")
    elif java_capacity != sim_capacity:
        result.mismatches.append(f"heat capacity: sim={sim_capacity} java={java_capacity}")
    return result
