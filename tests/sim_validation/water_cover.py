"""Per-weapon to-hit numbers and lines of sight of a duel's firing reports
against the sim (``tests/test_val_water_cover.py``).

Every firing report (Java's ``WeaponAttackAction.toHit`` per weapon, best over
the torso twists and arm flips the unit can make) is compared with
``firing.compute_to_hit`` / ``firing.unit_los`` on the state the report gives:
"LOS blocked ..." exactly where the sim has no line, the to-hit number of every
weapon both can fire exactly, and "target has partial cover" in Java's
description exactly where the sim adds the +1 for partial cover
(``firing.partial_cover_plus``: the line's, the short building's, or "(water)"
for the depth-1 water the target stands in). Every weapon Java rules
out (``can_fire`` false, or every twist impossible) must be ruled out by the
sim too, or it is recorded in ``ReportResult.sim_only`` as (weapon, Java's
reason): the caller pins that list exactly. The only expected entries are
Java's underwater weapon rules (``Compute.java:1426-1466``: "Weapon cannot fire
underwater.", "Weapon underwater, but not target.", "Target underwater, but not
weapon."), which the sim does not port: it fires every weapon at full range in
underwater combat.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from megamek_gym.sim import firing
from tests.sim_validation.fire_plan import _apply_fire_state, _steps_by_round, trace_unit_names
from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit


_WATER_BLOCKS_SHOT = "Cannot shoot in to or out of water."


@dataclass
class ReportResult:
    errors: list[str] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    # weapons Java rules out and the sim can fire: (weapon name, Java's reason)
    sim_only: Counter = field(default_factory=Counter)


def compare_reports(steps, board, los_table) -> ReportResult:
    res = ReportResult()
    names = trace_unit_names(steps)
    by_round = _steps_by_round(steps)
    for rnd in sorted(by_round):
        pre_obs = by_round[rnd][-1].raw_obs
        done = set()
        for step in by_round.get(rnd + 1, []):
            fr = step.raw_obs.get("firing_report")
            if not fr or "rl_entity" not in fr or "opp_entity" not in fr:
                continue
            owner, enemy = fr["rl_entity"]["owner"], fr["opp_entity"]["owner"]
            if owner in done:
                continue
            done.add(owner)
            pm, pe = extract_unit_state(pre_obs, owner), extract_unit_state(pre_obs, enemy)
            if pm is None or pe is None:
                continue
            me, en = reconstruct_unit(pm, names[owner]), reconstruct_unit(pe, names[enemy])
            _apply_fire_state(me, fr["rl_entity"])
            _apply_fire_state(en, fr["opp_entity"])
            sim_los = firing.unit_los(me, en, board, los_table)[0]
            java = [w for w in fr.get("rl_weapons", []) if w["weapon_name"] != "Anti-Missile System"]
            where = (f"round {rnd} owner {owner} ({me.x},{me.y}){' prone' if me.prone else ''}"
                     f" -> ({en.x},{en.y}){' prone' if en.prone else ''}")
            for jw, wi in zip(java, me.template.weapon_fire_order):
                w = me.template.weapons[wi]
                desc = jw.get("to_hit_desc", "") if jw.get("can_fire") else "cannot fire"
                # the merged Java reports a land / submerged line as "Cannot
                # shoot in to or out of water." (``isShotBlockedByWater``,
                # ComputeToHitIsImpossible.java:171-172), the old one as
                # "LOS blocked ..."
                if desc.startswith("LOS blocked") or desc == _WATER_BLOCKS_SHOT:
                    res.counts["no_los"] += 1
                    if sim_los:
                        res.errors.append(f"{where}: {w.name}: Java {desc!r}, the sim has a line")
                    continue
                tn = firing.compute_to_hit(me, en, w, board, los_table)
                if not jw.get("can_fire") or jw.get("impossible"):
                    res.counts["java_out"] += 1
                    # the sim's own fireability filter (declare_fire,
                    # firing.py: destroyed weapon or location, no ammo) and
                    # compute_to_hit
                    sim_fires = (tn is not None and not me.weapon_destroyed[wi]
                                 and not me.loc_destroyed[w.location] and me.has_ammo_for(wi))
                    if sim_fires:
                        res.sim_only[(w.name, desc)] += 1
                    continue
                res.counts["to_hit"] += 1
                java_cover = "target has partial cover" in desc
                res.counts["java_cover"] += java_cover
                res.counts["java_water_cover"] += "target has partial cover (water)" in desc
                sim_plus = firing.partial_cover_plus(me, en, board, los_table, w)
                if tn != jw["to_hit_value"] or java_cover != sim_plus:
                    res.errors.append(f"{where}: {w.name}: sim {tn} cover {sim_plus}, "
                                      f"Java {jw['to_hit_value']} [{desc}]")
    return res


@dataclass
class PlanResult:
    errors: list[str] = field(default_factory=list)
    checked: int = 0            # Java-declared weapons whose plan to-hit number was compared
    submerged: int = 0          # ... of them fired from a submerged location
    # weapons the sim's plan fires and Java's does not: weapon name -> plans
    sim_only: Counter = field(default_factory=Counter)


def compare_plans(steps, board, los_table) -> PlanResult:
    """Princess's fire-phase plan of every firing report against the sim's.

    Java's fire phase rates each shot at the real to-hit number
    (Princess.java:1931 ``getBestFiringPlan`` -> ``getFullFiringPlan``,
    FireControl.java:2377 -> ``buildWeaponFireInfo(..., guess=false)`` ->
    ``calcRealToHit``, WeaponFireInfo.java:1084-1085), the same ComputeToHit
    the report's telemetry carries per weapon (``to_hit_value``); its plan
    sends no probability, so that number is the plan's. For every weapon of
    Java's plan (``fire_plan``) the sim's ``best_firing_plan`` must fire it too,
    rated at that number (``_Shot.tn``). Weapons the sim's plan fires on top
    are counted in ``sim_only`` for the caller to pin."""
    res = PlanResult()
    names = trace_unit_names(steps)
    by_round = _steps_by_round(steps)
    for rnd in sorted(by_round):
        pre_obs = by_round[rnd][-1].raw_obs
        done = set()
        for step in by_round.get(rnd + 1, []):
            fr = step.raw_obs.get("firing_report")
            if not fr or "rl_entity" not in fr or "opp_entity" not in fr or not fr.get("fire_plan"):
                continue
            owner, enemy = fr["rl_entity"]["owner"], fr["opp_entity"]["owner"]
            if owner in done:
                continue
            done.add(owner)
            pm, pe = extract_unit_state(pre_obs, owner), extract_unit_state(pre_obs, enemy)
            if pm is None or pe is None:
                continue
            me, en = reconstruct_unit(pm, names[owner]), reconstruct_unit(pe, names[enemy])
            _apply_fire_state(me, fr["rl_entity"])
            _apply_fire_state(en, fr["opp_entity"])
            where = f"round {rnd} owner {owner} ({me.x},{me.y}) -> ({en.x},{en.y})"
            rated: dict[int, set[int]] = {}
            make_shot = firing._make_base_shot   # the plan search rates each weapon once (tests/test_fire_plan_sharing.py)

            def recording(*args, **kwargs):
                shot = make_shot(*args, **kwargs)
                if shot is not None:
                    rated.setdefault(shot.weapon, set()).add(shot.tn)
                return shot
            firing._make_base_shot = recording
            try:
                plan = firing.best_firing_plan(me, en, board, los_table)
            finally:
                firing._make_base_shot = make_shot
            tel = {w["weapon_index"]: w for w in fr.get("rl_weapons") or []}
            sim = Counter(me.template.weapons[wi].name for wi in plan.weapons)
            java = Counter()
            # Java's weapon indices are equipment numbers; the sim's plan is
            # matched by name, the to-hit number by the sim weapon of that name
            for jw in fr["fire_plan"]["weapons"]:
                java[jw["weapon_name"]] += 1
                t = tel.get(jw["weapon_index"]) or {}
                want = t.get("to_hit_value")
                cands = [wi for wi in plan.weapons
                         if me.template.weapons[wi].name == jw["weapon_name"]
                         and int(me.template.weapons[wi].location) == int(jw["location"])]
                if not cands:
                    res.errors.append(f"{where}: Java's plan fires {jw['weapon_name']}, the sim's does not")
                    continue
                got = set().union(*(rated.get(wi, set()) for wi in cands))
                res.checked += 1
                res.submerged += any(firing.weapon_submerged(me, me.template.weapons[wi]) for wi in cands)
                if got != {want}:
                    res.errors.append(f"{where}: {jw['weapon_name']}: sim plan to-hit {sorted(got)}, "
                                      f"Java {want}")
            for name, n in (sim - java).items():
                res.sim_only[name] += n
    return res
