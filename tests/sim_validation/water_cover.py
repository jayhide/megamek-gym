"""Per-weapon to-hit numbers and lines of sight of a duel's firing reports
against the sim (``tests/test_val_water_cover.py``).

Every firing report (Java's ``WeaponAttackAction.toHit`` per weapon, best over
the torso twists and arm flips the unit can make) is compared with
``firing.compute_to_hit`` / ``firing.unit_los`` on the state the report gives:
"LOS blocked ..." exactly where the sim has no line, the to-hit number of every
weapon both can fire exactly, and "target has partial cover" in Java's
description exactly where the sim's line gives cover. Weapons Java rules out
for being, or aiming, underwater (``Compute.java:1446-1467``, not in the sim)
are counted and skipped.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from megamek_gym.sim import firing
from tests.sim_validation.fire_plan import _apply_fire_state, _steps_by_round, trace_unit_names
from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit


@dataclass
class ReportResult:
    errors: list[str] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)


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
            sim_los, _, sim_cover = firing.unit_los(me, en, board, los_table)
            java = [w for w in fr.get("rl_weapons", []) if w["weapon_name"] != "Anti-Missile System"]
            where = (f"round {rnd} owner {owner} ({me.x},{me.y}){' prone' if me.prone else ''}"
                     f" -> ({en.x},{en.y}){' prone' if en.prone else ''}")
            for jw, wi in zip(java, me.template.weapon_fire_order):
                if not jw.get("can_fire"):
                    continue
                w = me.template.weapons[wi]
                desc = jw.get("to_hit_desc", "")
                if "nderwater" in desc:
                    res.counts["underwater_skipped"] += 1
                    continue
                if desc.startswith("LOS blocked"):
                    res.counts["no_los"] += 1
                    if sim_los:
                        res.errors.append(f"{where}: {w.name}: Java {desc!r}, the sim has a line")
                    continue
                if jw.get("impossible"):
                    continue
                tn = firing.compute_to_hit(me, en, w, board, los_table)
                res.counts["to_hit"] += 1
                java_cover = "target has partial cover" in desc
                res.counts["java_cover"] += java_cover
                if tn != max(2, jw["to_hit_value"]) or java_cover != sim_cover:
                    res.errors.append(f"{where}: {w.name}: sim {tn} cover {sim_cover}, "
                                      f"Java {jw['to_hit_value']} [{desc}]")
    return res
