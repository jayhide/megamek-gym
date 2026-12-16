"""Critical-slot state of a damaged unit against Java, step by step.

Java's own critical hits (roll log ``crits_applied``) are applied to a sim unit
through ``firing.critical_pool`` / ``_apply_critical_choice``; after every
observation the sim's hittable slots of every surviving location must equal
Java's (``crit_state.crit_slots``), and with them the engine hits, destroyed
heat sinks, heat capacity and jump MP. Armor, ammo counts and which locations
are gone are taken from Java (damage resolution is validated elsewhere), so
what is compared is the bookkeeping of critical hits and location loss.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from contextlib import contextmanager

from megamek_gym.sim import firing
from megamek_gym.sim.firing import (
    _apply_critical_choice, _destroy_location, critical_pool,
)
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import LOC_NAMES, UNIT_TEMPLATES, Location, Unit
from tests.sim_validation.crew_rolls import (
    crew_events_of, explosion_dice, explosion_pilot_states,
)
from tests.sim_validation.test_unit_template import _java_slot_label, _sim_slot_label


@dataclass
class CritStateResult:
    steps_compared: int = 0
    crits_applied: int = 0
    locations_lost: int = 0
    repeat_hits: int = 0          # crits on a slot of an already-destroyed item
    mismatches: list[str] = field(default_factory=list)


@contextmanager
def _explosion_damage_from_java():
    """An ammunition explosion's damage left out of ``_apply_critical_choice``
    (``firing.apply_damage(.., ammo_explosion=True)``): its critical
    rolls are Java's records, applied one by one by this replay (written
    before the record of the roll that set it off), and its damage is Java's
    armor and lost locations, read after each observation. The damage itself
    is pinned on Java's dice in ``test_physical_replay_games.py``."""
    orig = firing.apply_damage

    def apply_damage(target, loc, damage, *a, ammo_explosion=False, **kw):
        return 0 if ammo_explosion else orig(target, loc, damage, *a, **kw)
    firing.apply_damage = apply_damage
    try:
        yield
    finally:
        firing.apply_damage = orig


def validate_crit_state_trace(trace, owner: int, template_name: str) -> CritStateResult:
    result = CritStateResult()
    tmpl = UNIT_TEMPLATES[template_name]
    unit = Unit(tmpl, entity_id=0, owner=owner)
    first = True

    prev_java = None
    # the board, for an ejection's landing hex (crew.ejection_target)
    from tests.conftest import load_board_for_trace
    board = load_board_for_trace(trace, "") if getattr(trace, "config", None) else None
    for st in trace.steps:
        obs = st.raw_obs
        units = obs.get("units") or obs.get("final_units") or []
        java = next((u for u in units if u["owner"] == owner), None)
        if java is None:
            continue
        where = f"step {st.step_idx} round {obs.get('round')}"
        if first:
            unit.ammo_remaining = [a["shots_remaining"] for a in java["ammo"]]
            first = False
        # the pilot as Java had it before this observation's events, and the
        # dice of the pilot rolls of each ammo explosion in it (an explosion's
        # crit rolls the pilot's consciousness and ejection: Java's dice)
        src = prev_java or java
        unit.pilot_hits = (src.get("crit_state") or {}).get("pilot_hits", 0)
        unit.unconscious = bool(src.get("crew_unconscious", False))
        unit.x, unit.y, unit.facing = src["x"], src["y"], src["facing"]
        unit.prone = bool(src.get("prone", False))
        prev_java = java
        events = (crew_events_of([obs], java["id"])
                  if "crew_rolls" in (obs.get("roll_log") or {}) else [])
        pilot_dice = explosion_dice(events)
        # the pilot as each explosion finds it: an earlier hit of the same
        # phase (a head hit, seed-repins entry: preta_case_trace seed 4, round 6) has
        # added hits, or knocked it out, after the observation above
        pilot_before = explosion_pilot_states(events, unit.unconscious)

        weapon_names = {w["name"] for w in java["weapons"]}
        for crit in (obs.get("roll_log") or {}).get("crits", []):
            if crit["entity_id"] != java["id"]:
                continue
            loc = Location(LOC_NAMES.index(crit["location"]))
            for name in crit["crits_applied"]:
                if name.endswith("_blown_off"):
                    # the sim's blow-off (firing.py's critical 12 on a limb):
                    # the location is lost with its mounts missing, so its
                    # sinks keep dissipating (tohit-floor-and-missing-sinks
                    # entry; the replay used to lose it below as destroyed by
                    # damage, sinks and all)
                    gone = Location(LOC_NAMES.index(name[:-len("_blown_off")]))
                    if not unit.loc_destroyed[gone]:
                        unit.loc_destroyed[gone] = True
                        unit.blown_off_this_phase.add(gone)
                        unit.blown_off_locs.add(gone)
                        was_destroyed = unit.destroyed
                        _destroy_location(unit, gone)
                        unit.destroyed = was_destroyed
                        result.locations_lost += 1
                    continue
                label = _java_slot_label({"type": _slot_type(name), "name": name},
                                         weapon_names)
                pool = critical_pool(unit, loc)
                matches = [e for e in pool if _sim_slot_label(e, tmpl) == label]
                if label == "ammo" and len(matches) > 1:
                    # several bins in the location: the one Java now reports hit
                    matches = [e for e in matches if java["ammo"][e[1]]["destroyed"]
                               and java["ammo"][e[1]]["shots_remaining"] == 0] or matches
                match = matches[0] if matches else None
                if match is None:
                    result.mismatches.append(
                        f"{where}: Java crit on {crit['location']} {name!r} "
                        f"({label}) but the sim pool has no such slot: "
                        f"{sorted(Counter(_sim_slot_label(e, tmpl) for e in pool).items())}")
                    continue
                if match[0] == "spent":
                    result.repeat_hits += 1
                was_destroyed = unit.destroyed
                rng = None
                if match[0] == "ammo" and unit.ammo_remaining[match[1]] > 0:
                    rng = ReplayRng(pilot_dice.pop(0) if pilot_dice else [])
                    if pilot_before:
                        unit.pilot_hits, unit.unconscious = pilot_before.pop(0)
                try:
                    with _explosion_damage_from_java():
                        _apply_critical_choice(unit, loc, *match, rng, board)
                except IndexError as e:
                    result.mismatches.append(f"{where}: the sim's pilot rolls for the explosion "
                                             f"on {crit['location']} need more dice than Java "
                                             f"recorded ({e})")
                if rng is not None and rng.index != len(rng.rolls):
                    result.mismatches.append(f"{where}: {len(rng.rolls) - rng.index} of Java's "
                                             f"pilot dice of the explosion not used by the sim")
                unit.destroyed = was_destroyed    # game end is not what is compared
                result.crits_applied += 1

        # Weapons Java reports destroyed without a crit (state injection)
        _sync_injected_weapons(unit, java)
        # Java's armor, ammo and lost locations
        unit.ammo_remaining = [a["shots_remaining"] for a in java["ammo"]]
        java_armor = {a["location"]: a for a in java["armor"]}
        for loc in Location:
            a = java_armor[LOC_NAMES[loc]]
            unit.armor[loc] = [max(0, a["armor"]), max(0, a.get("rear_armor", 0)),
                               max(0, a["internal"])]
        for loc in Location:
            if java_armor[LOC_NAMES[loc]]["internal"] <= 0 and not unit.loc_destroyed[loc]:
                unit.loc_destroyed[loc] = True
                was_destroyed = unit.destroyed
                _destroy_location(unit, loc)
                unit.destroyed = was_destroyed
                result.locations_lost += 1
        unit.pending_psrs = []
        # Java's observation is read after the phase's resetEntityPhase
        # (Entity.applyDamage): the hits replayed above count as applied
        # (jump MP: jets hit this phase lift until then, Unit.jets_hit_this_phase)
        unit.apply_damage_marks()

        if java.get("destroyed"):
            continue                              # out of the game: nothing left to hit
        crit_state = java["crit_state"]
        slots = crit_state.get("crit_slots")
        if slots is None:
            result.mismatches.append(f"{where}: crit_slots missing from Java obs")
            return result
        result.steps_compared += 1
        for loc in Location:
            # a destroyed location too: Java's slots are hit or missing, none
            # hittable (the sim's pool listed a blown-off limb's actuators
            # until 2026-12-09)
            java_pool = Counter(_java_slot_label(s, weapon_names)
                                for s in slots.get(LOC_NAMES[loc], []) if s["hittable"])
            sim_pool = Counter(_sim_slot_label(e, tmpl) for e in critical_pool(unit, loc))
            if unit.engine_hits >= 3:
                java_pool.pop("engine", None)
                sim_pool.pop("engine", None)
            if java_pool != sim_pool:
                result.mismatches.append(
                    f"{where}: {LOC_NAMES[loc]} hittable slots "
                    f"sim-only={sorted((sim_pool - java_pool).elements())} "
                    f"java-only={sorted((java_pool - sim_pool).elements())}")
        ct_gone = unit.loc_destroyed[Location.CT]
        for what, sim_val, java_val in (
                ("engine_hits", unit.engine_hits, crit_state["engine_hits"]),
                ("heat_sinks_destroyed", unit.heat_sinks_destroyed,
                 crit_state["heat_sinks_destroyed"]),
                ("heat_capacity", unit.heat_capacity, crit_state["heat_capacity"]),
                ("jump MP", unit.jump_mp, java["mp_jump"])):
            if ct_gone and what == "engine_hits":
                continue                          # Java counts all six slots of a lost CT
            if sim_val != java_val:
                result.mismatches.append(f"{where}: {what} sim={sim_val} java={java_val}")
    return result


_SYSTEM_NAMES = {"Life Support", "Sensors", "Engine", "Hip", "Upper Leg", "Lower Leg",
                 "Foot", "Shoulder", "Upper Arm", "Lower Arm", "Hand"}


def _slot_type(name: str) -> str:
    if name in _SYSTEM_NAMES or name.endswith("Cockpit") or name.endswith("Gyro"):
        return "system"
    return "equipment"


def _sync_injected_weapons(unit: Unit, java: dict) -> None:
    by_key: dict[tuple, list[int]] = {}
    for i, w in enumerate(unit.template.weapons):
        by_key.setdefault((w.name, int(w.location)), []).append(i)
    for jw in java["weapons"]:
        idxs = by_key.get((jw["name"], jw["location"]))
        if not idxs:
            continue
        i = idxs.pop(0)
        w = unit.template.weapons[i]
        if (jw["destroyed"] and not unit.weapon_destroyed[i]
                and not unit.loc_destroyed[w.location]):
            # The injection destroys the mount, not its slots: they stay
            # hittable and a crit on them does nothing.
            unit.weapon_destroyed[i] = True
            unit.spent_slots.setdefault(w.location, []).extend(
                [f"weapon:{w.name}"] * w.slots)
