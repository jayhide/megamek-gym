"""Fire-plan parity: which weapons fire, with which torso twist and arm flip.

Java side: dual-bot games with ``firing_strategy="princess"``; each RL client
reports the plan Princess's fire control sent for its unit in
``firing_report.fire_plan`` (target, signed twist, arm flip, weapons in firing
order) and the fire-control inputs at firing time (armor, heat capacity, ...).

Sim side: both units are rebuilt at the firing phase and the sim's own plan
(``firing.best_firing_plan``) must equal Java's exactly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from megamek_gym.sim import firing
from megamek_gym.sim.unit import LOC_NAMES, UNIT_TEMPLATES, Location
from tests.sim_validation.reconstruct import (
    ARMOR_DESTROYED,
    extract_unit_state,
    reconstruct_unit,
    set_firing_state,
)

# ---------------------------------------------------------------------------
# Java traces
# ---------------------------------------------------------------------------

# Heat tolerance before movement (capacity - heat + 5) the units are held at,
# by heat mode; the plan's tolerance also subtracts this round's movement heat.
# None: no injection, heat is whatever the game produced.
HEAT_MODES = {"natural": None, "warm": 12, "hot": 8, "very_hot": 4, "critical": 1}

# Per-unit damage states (inject_state fields) for the "damaged" games:
# a destroyed weapon, a nearly dry bin, armor stripped so that the critical /
# kill terms of the plan utility are non-zero.
DAMAGE_VARIANTS = {
    "none": {},
    "weapon": {"weapons_destroyed": [0]},
    "weapon_last": {"weapons_destroyed": [-1]},      # resolved to the last weapon
    "low_ammo": {"ammo": "low"},                     # resolved to 2 shots per bin
    "stripped": {"armor": {"CT": 0, "LT": 0, "RT": 0, "LA": 0, "RA": 0, "HD": 0},
                 "internal": {"CT": 4, "LT": 3, "RT": 3, "HD": 1}},
}


JR7D, LCT, URBIE = "Jenner JR7-D", "Locust LCT-1V", "UrbanMech UM-R60"
HBK, PRETA, TBT = "Hunchback HBK-4G", "Preta C-PRT-O Invictus", "Trebuchet TBT-5S"

# Traces collected for the test suite (tests/test_val_fire_plan.py): every unit
# as shooter, hot, with the enemy to the front, side and rear; damaged targets;
# a destroyed weapon; nearly dry bins.
FIRE_PLAN_FIXTURES = {
    "fire_plan_jenner": dict(rl=JR7D, opp=JR7D, seed=7, facing="any", heat="hot", damage="none"),
    "fire_plan_locust": dict(rl=LCT, opp=LCT, seed=10, facing="any", heat="critical", damage="none"),
    "fire_plan_urbanmech": dict(rl=URBIE, opp=URBIE, seed=7, facing="any", heat="hot",
                                damage="low_ammo"),
    "fire_plan_hunchback": dict(rl=HBK, opp=HBK, seed=4, facing="face", heat="very_hot", damage="none"),
    "fire_plan_trebuchet": dict(rl=TBT, opp=TBT, seed=13, facing="any", heat="hot", damage="low_ammo"),
    "fire_plan_preta": dict(rl=PRETA, opp=PRETA, seed=3, facing="face", heat="hot", damage="none"),
    "fire_plan_preta_hunchback": dict(rl=PRETA, opp=HBK, seed=5, facing="any", heat="hot",
                                      damage="weapon_last"),
    "fire_plan_jenner_hunchback": dict(rl=JR7D, opp=HBK, seed=6, facing="any", heat="warm",
                                       damage="weapon"),
}


# Hex pairs on Woodland (low hex, high hex) whose line of sight runs along
# hex boundaries through woods no taller than the higher unit. The sim added
# +1 to the uphill shot until 2026-11-25 (``los._terrain_modifier_divided``
# took the hex behind the first split pair for one adjacent to the attacker):
# found in review of the fire-control port on fresh Java games
# (docs/experiments/2026-11-25-fire-plan-parity.md).
UPHILL_WOODS_PAIRS = {
    "uphill_woods_a": ((7, 9), (5, 6)),       # 0 -> 1: Java +0, the sim had +1
    "uphill_woods_b": ((11, 5), (7, 11)),     # 0 -> 2: Java +2, the sim had +3
    "uphill_woods_c": ((2, 12), (6, 12)),     # 0 -> 2: Java +2, the sim had +3
}


# Hex pairs on Desert Mountain 2 whose line runs along the north board edge:
# one hex of every split pair is off the board. Java keeps it in the line
# (``Coords.intervening``) and scores it empty (``LosEffects.losForCoords``);
# the sim dropped it until 2026-11-25, which shifted the (left, right, centre)
# stride of the rest of the line, so the on-board hex of the pair was read as
# a centre hex or not at all.
EDGE_LINE_PAIRS = {
    # (7,0) is one level up beside the line: partial cover both ways (sim: none)
    "edge_line_cover": ((6, 0), (8, 0)),
    # (5,0) is a level-4 hill beside the line: no line of sight (sim: clear)
    "edge_line_blocked": ((4, 0), (6, 0)),
}
EDGE_LINE_BOARD = "Map Set 3/16x17 Desert Mountain 2"


def unit_name(java_unit: dict) -> str:
    """Sim template name of a Java observation unit (chassis + model)."""
    return f"{java_unit['chassis']} {java_unit['model']}".strip()


def _damage_fields(variant: str, unit_name: str) -> dict:
    spec = dict(DAMAGE_VARIANTS[variant])
    tmpl = UNIT_TEMPLATES[unit_name]
    if spec.get("weapons_destroyed") == [-1]:
        spec["weapons_destroyed"] = [len(tmpl.weapons) - 1]
    if spec.get("ammo") == "low":
        # AMS bins are left alone (-1 = unchanged)
        spec["ammo"] = [2 if any(w.name == b.weapon_name for w in tmpl.weapons) else -1
                        for b in tmpl.ammo]
        if not spec["ammo"]:
            del spec["ammo"]
    return spec


def make_walk_action(seed: int, facing_mode: str = "face",
                     dist_range: tuple[int, int] = (1, 9)):
    """Seeded random walk that keeps the two units in each other's range.

    Each unit moves to a random legal destination with line of sight at
    ``dist_range`` hexes from the enemy, not ending prone. ``facing_mode``:
    ``"face"`` ends facing the enemy, ``"any"`` any facing (enemy to the side
    and rear: torso twists, arm flips), ``"hold"`` stays put facing the enemy.
    """
    from megamek_gym.sim.princess import _hex_direction
    rng = random.Random(seed)

    def action(obs: dict, owner: int, legal_moves: list[dict]) -> int:
        me = next((u for u in obs.get("units", []) if u.get("owner") == owner), None)
        enemy = next((u for u in obs.get("units", []) if u.get("owner") != owner), None)
        if me is None or enemy is None or not legal_moves:
            return 0
        cands = []
        for m in legal_moves:
            if m.get("prone") or not m.get("has_los", True):
                continue
            d = m.get("java_dist_to_enemy")
            if d is None or not (dist_range[0] <= d <= dist_range[1]):
                continue
            here = (m["dest_x"], m["dest_y"]) == (me["x"], me["y"])
            if facing_mode == "hold" and not here:
                continue
            if facing_mode in ("face", "hold") and m["facing"] != _hex_direction(
                    m["dest_x"], m["dest_y"], enemy["x"], enemy["y"]):
                continue
            cands.append(m)
        if not cands:
            return 0
        return rng.choice(cands)["index"]

    return action


def collect_fire_plan_trace(megamek_dir: str, port: int, rl_unit: str, opponent_unit: str,
                            seed: int = 1, facing_mode: str = "face",
                            heat_mode: str = "natural", damage: str = "none",
                            max_rounds: int = 10,
                            board: str = "Map Set 6/16x17 Woodland",
                            start: tuple[tuple[int, int], tuple[int, int]] = ((8, 8), (8, 11))):
    """One dual-bot Java game for the fire-plan comparison (see module docstring)."""
    from tests.sim_validation.dual_collector import collect_dual_game_trace
    tol = HEAT_MODES[heat_mode]
    damaged: set[int] = set()

    def state_fn(obs: dict, owner: int) -> dict | None:
        me = next((u for u in obs.get("units", []) if u.get("owner") == owner), None)
        if me is None:
            return None
        fields: dict = {}
        if damage != "none" and owner not in damaged:
            damaged.add(owner)
            fields.update(_damage_fields(damage, unit_name(me)))
        cap = (me.get("crit_state") or {}).get("heat_capacity")
        if tol is not None and cap is not None:
            fields["heat"] = max(0, cap + 5 - tol)
        return fields or None

    trace = collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=max_rounds,
        rl_unit=rl_unit, opponent_unit=opponent_unit, board=board,
        rl_fixed_coords=start[0], opponent_fixed_coords=start[1],
        firing_strategy="princess", rng_seed=seed,
        action_fn=make_walk_action(seed, facing_mode),
        state_fn=state_fn,
    )
    return trace


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@dataclass
class PlanRecord:
    round_num: int
    owner: int
    unit: str
    java: tuple          # (target, twist, flip, sorted weapon keys)
    sim: tuple
    java_order: tuple
    sim_order: tuple
    heat: int
    tolerance: int
    full_heat: int       # heat of every weapon the sim could fire (free twist / flip)
    rear: bool           # enemy outside every untwisted, unflipped upper-body arc
    detail: str = ""

    @property
    def match(self) -> bool:
        return self.java == self.sim

    @property
    def heat_stressed(self) -> bool:
        return self.full_heat > self.tolerance


@dataclass
class PlanResult:
    records: list[PlanRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # Per-weapon to-hit numbers (Java ``firing_report.rl_weapons``) that differ
    # from ``firing.compute_to_hit`` on the same state, and how many were compared
    tn_errors: list[str] = field(default_factory=list)
    tn_compared: int = 0

    @property
    def mismatches(self) -> list[PlanRecord]:
        return [r for r in self.records if not r.match]

    def summary(self) -> str:
        n = len(self.records)
        hs = [r for r in self.records if r.heat_stressed]
        return (f"{n} phases, {len(self.mismatches)} plan mismatches; heat-stressed "
                f"{len(hs)}, mismatched {sum(not r.match for r in hs)}; "
                f"order mismatches {sum(r.match and r.java_order != r.sim_order for r in self.records)}")


def _weapon_key(name: str, location: int) -> tuple[str, int]:
    return (name, int(location))


def java_plan(fr: dict) -> tuple[tuple, tuple] | None:
    plan = fr.get("fire_plan")
    if plan is None:
        return None
    order = tuple(_weapon_key(w["weapon_name"], w["location"]) for w in plan["weapons"])
    if not order:
        return (None, 0, False, ()), ()
    return (plan["target_id"], plan["twist"], bool(plan["flip_arms"]), tuple(sorted(order))), order


def sim_plan(attacker, target, board, los_table) -> tuple[tuple, tuple]:
    plan = firing.best_firing_plan(attacker, target, board, los_table)
    order = tuple(_weapon_key(attacker.template.weapons[wi].name,
                              attacker.template.weapons[wi].location) for wi in plan.weapons)
    if not order:
        return (None, 0, False, ()), ()
    return (target.entity_id, plan.twist, plan.flip_arms, tuple(sorted(order))), order


def _apply_fire_state(unit, state: dict) -> None:
    set_firing_state(unit, state)
    unit.shutdown = state.get("shutdown", unit.shutdown)
    unit.fell = state.get("has_fallen", False)
    front, rear, internal = (state.get("armor_front"), state.get("armor_rear"),
                             state.get("internal"))
    if front is not None:
        for loc in range(min(len(LOC_NAMES), len(front))):
            unit.armor[loc] = [max(0, front[loc]), max(0, rear[loc]), max(0, internal[loc])]
            if internal[loc] <= 0:
                unit.loc_destroyed[loc] = True
                unit.armor_overshot[loc] = [False, False]
            else:
                # armor a hit overflowed: Java's ARMOR_DESTROYED (-3), the
                # sim's 0 and Unit.armor_overshot, which Princess's aimed-shot
                # threshold reads (firing.declare_fire; Princess.java:1099-1103)
                unit.armor_overshot[loc] = [front[loc] == ARMOR_DESTROYED,
                                            rear[loc] == ARMOR_DESTROYED]
    if "exposure" in state:
        # hull breach at the volley (megamek rl-building-fields)
        from tests.sim_validation.reconstruct import apply_exposure
        apply_exposure(unit, state["exposure"], state.get("heat_sinks_breached", 0))


def _compare_to_hit(result: PlanResult, where: str, fr: dict, me, en, board, los_table) -> None:
    """Every weapon Java could shoot with (``can_fire``, not ``impossible``):
    its to-hit number against the sim's, exact. Java's report is made before the
    torso twist, so a weapon it calls impossible may be in arc for the sim after
    a twist: only numbers both sides have are compared."""
    java = [w for w in fr.get("rl_weapons", []) if w["weapon_name"] != "Anti-Missile System"]
    order = me.template.weapon_fire_order
    if len(java) != len(order):
        return
    for jw, wi in zip(java, order):
        if not jw.get("can_fire") or jw.get("impossible"):
            continue
        w = me.template.weapons[wi]
        sim_tn = firing.compute_to_hit(me, en, w, board, los_table)
        if sim_tn is None:
            continue
        result.tn_compared += 1
        if sim_tn != max(2, jw["to_hit_value"]):
            result.tn_errors.append(
                f"{where}: {w.name} ({me.x},{me.y})->({en.x},{en.y}) to-hit sim {sim_tn} "
                f"java {jw['to_hit_value']} [{jw.get('to_hit_desc', '')}]"
                f"{' target prone' if en.prone else ''}{' attacker prone' if me.prone else ''}")


def trace_unit_names(steps) -> dict[int, str]:
    """owner id -> sim template name, from the units of a trace."""
    names: dict[int, str] = {}
    for s in steps:
        for u in s.raw_obs.get("units", []):
            names[u["owner"]] = unit_name(u)
    return names


def _steps_by_round(steps) -> dict[int, list]:
    by_round: dict[int, list] = {}
    for s in steps:
        o = s.raw_obs
        if o.get("terminated") or o.get("truncated") or not o.get("units"):
            continue
        by_round.setdefault(o.get("round", -1), []).append(s)
    return by_round


def validate_fire_plan_trace(steps, unit_names: dict[int, str], board, los_table,
                             plan_fn=None) -> PlanResult:
    """Compare the sim's firing plan with Java's for every reported firing phase.

    Args:
        steps: dual-bot trace steps (``firing_strategy="princess"``).
        unit_names: owner id -> sim template name.
        plan_fn: sim plan function ``(attacker, target, board, los_table) ->
            ((target, twist, flip, weapons), order)``; default ``sim_plan``.
    """
    plan_fn = plan_fn or sim_plan
    result = PlanResult()
    by_round = _steps_by_round(steps)
    for rnd in sorted(by_round):
        nxt = by_round.get(rnd + 1)
        if not nxt:
            continue
        pre_obs = by_round[rnd][-1].raw_obs
        for step in nxt:
            fr = step.raw_obs.get("firing_report")
            if not fr or "rl_entity" not in fr or "opp_entity" not in fr:
                continue
            jp = java_plan(fr)
            if jp is None:
                continue
            owner = fr["rl_entity"]["owner"]
            enemy = fr["opp_entity"]["owner"]
            if any(r.round_num == rnd and r.owner == owner for r in result.records):
                continue
            pre_me, pre_en = extract_unit_state(pre_obs, owner), extract_unit_state(pre_obs, enemy)
            if pre_me is None or pre_en is None:
                continue
            me = reconstruct_unit(pre_me, unit_names[owner])
            en = reconstruct_unit(pre_en, unit_names[enemy])
            _apply_fire_state(me, fr["rl_entity"])
            _apply_fire_state(en, fr["opp_entity"])
            where = f"round {rnd} owner {owner} ({unit_names[owner]})"
            if fr["rl_entity"].get("heat_capacity") != me.heat_capacity:
                result.errors.append(f"{where}: heat capacity java="
                                     f"{fr['rl_entity'].get('heat_capacity')} sim={me.heat_capacity}")
            java_order = [_weapon_key(w["weapon_name"], w["location"])
                          for w in fr.get("rl_weapons", [])
                          if w["weapon_name"] != "Anti-Missile System"]
            sim_order = [_weapon_key(me.template.weapons[wi].name,
                                     me.template.weapons[wi].location)
                         for wi in me.template.weapon_fire_order]
            if java_order != sim_order:
                result.errors.append(f"{where}: weapon list order java={java_order} "
                                     f"sim={sim_order}")
            for key, java_val, sim_val in (
                    ("can_flip_arms", fr["rl_entity"].get("can_flip_arms"),
                     firing.can_flip_arms(me)),
                    ("can_twist", fr["rl_entity"].get("can_twist"),
                     firing.max_torso_twist(me) > 0)):
                if java_val is not None and java_val != sim_val:
                    result.errors.append(f"{where}: {key} java={java_val} sim={sim_val}")
            _compare_to_hit(result, where, fr, me, en, board, los_table)
            sp, sorder = plan_fn(me, en, board, los_table)
            tol = firing.heat_tolerance(me)
            full_heat, frontal = 0, False
            for wi, w in enumerate(me.template.weapons):
                if (me.weapon_destroyed[wi] or me.loc_destroyed[w.location]
                        or not me.has_ammo_for(wi)):
                    continue
                if firing.compute_to_hit(me, en, w, board, los_table) is not None:
                    full_heat += w.heat
                if (w.location not in (Location.RL, Location.LL)
                        and firing.compute_to_hit(me, en, w, board, los_table,
                                                  twisted_facing=me.facing) is not None):
                    frontal = True
            rec = PlanRecord(
                round_num=rnd, owner=owner, unit=unit_names[owner],
                java=jp[0], sim=sp, java_order=jp[1], sim_order=sorder,
                heat=me.heat, tolerance=tol, full_heat=full_heat, rear=not frontal,
                detail=(f"{where}: at ({me.x},{me.y}) f{me.facing} heat {me.heat} tol {tol} "
                        f"{me.movement_type}{' prone' if me.prone else ''} -> enemy ({en.x},{en.y}) "
                        f"dist {board.hex_distance(me.x, me.y, en.x, en.y)}"),
            )
            result.records.append(rec)
    return result
