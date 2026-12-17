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
    # seed 3 since 2026-12-16 (T-437: seed 7 compares 6 to-hit numbers on the
    # new Java; seeds 1-24, validation-coverage-floors entry)
    "fire_plan_urbanmech": dict(rl=URBIE, opp=URBIE, seed=3, facing="any", heat="hot",
                                damage="low_ammo"),
    "fire_plan_hunchback": dict(rl=HBK, opp=HBK, seed=4, facing="face", heat="very_hot", damage="none"),
    "fire_plan_trebuchet": dict(rl=TBT, opp=TBT, seed=13, facing="any", heat="hot", damage="low_ammo"),
    "fire_plan_preta": dict(rl=PRETA, opp=PRETA, seed=3, facing="face", heat="hot", damage="none"),
    "fire_plan_preta_hunchback": dict(rl=PRETA, opp=HBK, seed=5, facing="any", heat="hot",
                                      damage="weapon_last"),
    "fire_plan_jenner_hunchback": dict(rl=JR7D, opp=HBK, seed=6, facing="any", heat="warm",
                                       damage="weapon"),
    # Shared bins, re-filled every round (``ammo``; T-339): the Trebuchet's two
    # SRM 6 on one round per bin (each launcher's conservation share is 1;
    # the second SRM 6 is dropped when it has to switch bins out of arc) and on
    # one round in all (the second one is dropped); the Locust's two machine
    # guns on two rounds. Need the report's ``ammo_shots`` (megamek
    # ``rl-firectl-dump``): the injection is not always in force by the firing
    # phase. Conftest ports 180-182.
    "fire_plan_trebuchet_pooled": dict(rl=TBT, opp=TBT, seed=1, facing="any", heat="natural",
                                       damage="none", ammo=[1, 1], port=180),
    "fire_plan_trebuchet_last_round": dict(rl=TBT, opp=TBT, seed=2, facing="any", heat="natural",
                                           damage="none", ammo=[1, 0], port=181),
    "fire_plan_locust_pooled": dict(rl=LCT, opp=LCT, seed=4, facing="any", heat="natural",
                                    damage="none", ammo=[2], port=182),
    # seed 19: round 3 both shots run along a divided line, heavy
    # woods on one side, the target's cover on the other; Java takes the woods
    # side only (LosEffects.losDivided), the sim added the cover too and its
    # 13 fired nothing where Java's 12 fires the Small Laser.
    # Conftest port 184. docs/experiments/2026-12-16-jumped-target-tohit.md
    "fire_plan_urbanmech_divided": dict(rl=URBIE, opp=URBIE, seed=19, facing="any", heat="hot",
                                        damage="low_ammo", port=184),
}


def needs_ammo_shots(name: str) -> bool:
    """Whether the fixture is only valid with the report's ``ammo_shots``."""
    return FIRE_PLAN_FIXTURES[name].get("ammo") is not None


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
                            max_rounds: int = 10, ammo: list[int] | None = None,
                            board: str = "Map Set 6/16x17 Woodland",
                            start: tuple[tuple[int, int], tuple[int, int]] = ((8, 8), (8, 11))):
    """One dual-bot Java game for the fire-plan comparison (see module docstring).

    ``ammo``: rounds per bin (-1 = unchanged) injected into both units at every
    movement decision, so every firing phase starts with these bins."""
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
        if ammo is not None:
            fields["ammo"] = list(ammo)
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
    # Java's plan leaves out an ammunition weapon that has rounds in its bins,
    # can hit and would fit the heat tolerance (ammo conservation, loadAmmo)
    ammo_left_out: bool = False
    # the shooter's ammunition weapons are linked to different bins in Java's
    # report (``ammo_linked``; megamek ``rl-firectl-dump``)
    split_links: bool = False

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
    # the reports carried the firing-time bins (``ammo_shots``)
    ammo_shots: bool = False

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
        # (validator audit 2026-12-17: was a silent return, never taken)
        result.tn_errors.append(f"{where}: Java reports {len(java)} weapons, the sim's "
                                f"fire order has {len(order)}")
        return
    for jw, wi in zip(java, order):
        if not jw.get("can_fire") or jw.get("impossible"):
            continue
        w = me.template.weapons[wi]
        sim_tn = firing.compute_to_hit(me, en, w, board, los_table)
        if sim_tn is None:
            # Java can fire it; the sim tries every twist, so it must too
            # (validator audit 2026-12-17: was a silent skip, never taken)
            result.tn_errors.append(
                f"{where}: {w.name} ({me.x},{me.y})->({en.x},{en.y}) impossible in the sim, "
                f"Java to-hit {jw['to_hit_value']} [{jw.get('to_hit_desc', '')}]")
            continue
        result.tn_compared += 1
        if sim_tn != jw["to_hit_value"]:
            result.tn_errors.append(
                f"{where}: {w.name} ({me.x},{me.y})->({en.x},{en.y}) to-hit sim {sim_tn} "
                f"java {jw['to_hit_value']} [{jw.get('to_hit_desc', '')}]"
                f"{' target prone' if en.prone else ''}{' attacker prone' if me.prone else ''}")


def trace_unit_names(steps) -> dict[int, str]:
    """owner id -> sim template name, from the units of a trace."""
    names: dict[int, str] = {}
    for s in steps:
        for u in s.raw_obs.get("units", []):
            if u.get("crit_state") is not None:        # not an ejected pilot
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


def _standup_attempts(round_steps, ent: dict) -> int:
    """Stand-up attempts of a unit this round (1 heat each, ``heat.movement_heat``):
    one if it was prone at its own movement decision and then moved or is
    standing at the firing phase (a random-walk move from prone starts with a
    get-up step; the report has no count)."""
    for st in round_steps:
        active = getattr(st, "active_entity_id", None)
        if active is None:
            active = st.raw_obs.get("active_entity_id")
        if active != ent.get("entity_id"):
            continue
        me = next((u for u in st.raw_obs.get("units", []) if u.get("id") == ent.get("entity_id")), None)
        if me is not None and me.get("prone"):
            return int(ent.get("moved") != "MOVE_NONE" or not ent.get("prone"))
        return 0
    return 0


def validate_fire_plan_trace(steps, unit_names: dict[int, str], board, los_table,
                             plan_fn=None) -> PlanResult:
    """Compare the sim's firing plan with Java's for every reported firing phase.

    Args:
        steps: dual-bot trace steps (``firing_strategy="princess"``).
        unit_names: owner id -> sim template name.
        plan_fn: sim plan function ``(attacker, target, board, los_table) ->
            ((target, twist, flip, weapons), order)``; default ``sim_plan``.

    The bins both units fire from are the report's ``ammo_shots`` (usable
    rounds per bin at the firing turn; megamek ``rl-firectl-dump``) when the
    Java build sends them: an injection made at a movement decision is not
    always in force by the firing phase, so the observation's bins can be
    wrong. The report's ``heat_buildup`` (Java ``Entity.heatBuildup``) must
    equal the sim's ``heat.movement_heat`` of the rebuilt unit.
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
            for u, ent in ((me, fr["rl_entity"]), (en, fr["opp_entity"])):
                shots = ent.get("ammo_shots")
                if shots is not None:
                    result.ammo_shots = True
                    if len(shots) != len(u.ammo_remaining):
                        result.errors.append(f"round {rnd} owner {owner}: {len(shots)} Java bins, "
                                             f"{len(u.ammo_remaining)} sim bins")
                    else:
                        u.ammo_remaining[:] = list(shots)
            links = java_ammo_links(me, fr["rl_entity"])
            me.java_ammo_linked = links          # read by linked_bin_load_ammo (control) only
            where = f"round {rnd} owner {owner} ({unit_names[owner]})"
            for u, ent in ((me, fr["rl_entity"]), (en, fr["opp_entity"])):
                u.standup_attempts = _standup_attempts(by_round[rnd], ent)
            if "heat_buildup" in fr["rl_entity"]:
                from megamek_gym.sim.heat import movement_heat
                if fr["rl_entity"]["heat_buildup"] != movement_heat(me):
                    result.errors.append(
                        f"{where}: heatBuildup java={fr['rl_entity']['heat_buildup']} "
                        f"sim movement heat={movement_heat(me)} ({me.movement_type}, "
                        f"{me.moved_hexes} hexes)")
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
            java_keys = set(jp[0][3])
            java_heat = sum(w.heat for w in me.template.weapons
                            if _weapon_key(w.name, w.location) in java_keys)
            ammo_left_out = False
            for wi, w in enumerate(me.template.weapons):
                if (me.weapon_destroyed[wi] or me.loc_destroyed[w.location]
                        or not me.has_ammo_for(wi)):
                    continue
                if firing.compute_to_hit(me, en, w, board, los_table) is not None:
                    full_heat += w.heat
                    if (me.shots_left_for(wi) and java_keys
                            and _weapon_key(w.name, w.location) not in java_keys
                            and java_heat + w.heat <= tol):
                        ammo_left_out = True
                if (w.location not in (Location.RL, Location.LL)
                        and firing.compute_to_hit(me, en, w, board, los_table,
                                                  twisted_facing=me.facing) is not None):
                    frontal = True
            rec = PlanRecord(
                round_num=rnd, owner=owner, unit=unit_names[owner],
                java=jp[0], sim=sp, java_order=jp[1], sim_order=sorder,
                heat=me.heat, tolerance=tol, full_heat=full_heat, rear=not frontal,
                ammo_left_out=ammo_left_out,
                split_links=bool(links) and len({b for b in links.values() if b >= 0}) > 1,
                detail=(f"{where}: at ({me.x},{me.y}) f{me.facing} heat {me.heat} tol {tol} "
                        f"{me.movement_type}{' prone' if me.prone else ''} -> enemy ({en.x},{en.y}) "
                        f"dist {board.hex_distance(me.x, me.y, en.x, en.y)}"),
            )
            result.records.append(rec)
    return result


def java_ammo_links(unit, state: dict) -> dict[int, int] | None:
    """sim weapon index -> the bin Java's report says it is linked to
    (``ammo_linked``: ``getWeaponList()`` order, an index into ``getAmmo()``),
    for the ammunition weapons; None without the field."""
    links = state.get("ammo_linked")
    order = unit.template.weapon_fire_order
    if links is None or len(links) != len(order):
        return None
    ammo_names = {b.weapon_name for b in unit.template.ammo}
    return {wi: links[j] for j, wi in enumerate(order)
            if unit.template.weapons[wi].name in ammo_names}


def linked_bin_load_ammo(attacker, target, shots, board, los_table):
    """A seeded-error control for ``firing._load_ammo``: each weapon's planned
    bin is the one it is linked to (Java's ``ammo_linked``) instead of the
    first bin with a round. Java's exact plan (``getFullFiringPlan``,
    FireControl.java:2377-2422) plans with ``shooter.getAmmo(weapon)``, the
    first usable bin; only the guess paths (:2058, :2207) take the linked one.
    The pooled Trebuchet reaches twisted rounds with its two SRM 6 on different
    bins, where this rule keeps the second launcher and Java drops it
    (docs/experiments/2026-12-16-port-fire-control.md)."""
    links = getattr(attacker, "java_ammo_linked", None) or {}
    tmpl = attacker.template
    taken: dict[int, int] = {}
    kept = []

    def left(b):
        return 0 if attacker.bin_breached(b) else attacker.ammo_remaining[b] - taken.get(b, 0)

    for s in shots:
        w = tmpl.weapons[s.weapon]
        bins = [b for b, ab in enumerate(tmpl.ammo) if ab.weapon_name == w.name]
        if not bins:
            kept.append(s)
            continue
        usable = [b for b in bins if left(b) + taken.get(b, 0) > 0]
        planned = links.get(s.weapon, usable[0] if usable else -1)
        chosen = planned if planned in bins and left(planned) >= 1 else None
        if chosen is None:
            tn = firing.compute_to_hit(attacker, target, w, board, los_table,
                                       twisted_facing=attacker.facing, arms_flipped=False)
            threshold = firing.ammo_conservation_threshold(firing.conservation_shots(attacker, s.weapon))
            if tn is not None and tn <= 12 and firing.to_hit_probability(tn) > threshold:
                chosen = next((b for b in bins if left(b) >= 1), None)
        if chosen is None:
            continue
        taken[chosen] = taken.get(chosen, 0) + 1
        kept.append(s)
    return kept


# ---------------------------------------------------------------------------
# The pre-merge Java's fire control, for the seeded-error controls
# ---------------------------------------------------------------------------

def _pre_merge_criticals_and_kill(target, damage, prob, direction):
    """``firing._criticals_and_kill`` as the pre-merge Java had it: the
    expected damage (P(hit) x damage on a hit) against the location, ``>``."""
    expected = prob * damage
    criticals = firing._ROLL_TWO * firing._EXPECTED_CRITICAL_HIT_COUNT * prob
    kill = 0.0
    table = (firing._HIT_PROB_RIGHT if direction == 2
             else firing._HIT_PROB_LEFT if direction == 4 else firing._HIT_PROB_FRONT)
    rear = direction == 3
    headless_odds = 0.0
    for i in range(8):
        loc = Location(i)
        while target.loc_destroyed[loc] and loc != Location.CT:
            if loc == Location.HD:
                headless_odds = table[Location.HD]
                break
            loc = firing._INNER_LOCATION[loc]
        p_loc = table[loc] + table[loc] * headless_odds
        front_a, rear_a, internal = target.armor[loc]
        has_rear = target.template.armor[loc][1] > 0
        armor = max(0, rear_a if (rear and has_rear) else front_a)
        internal = max(0, internal)
        if expected > armor + internal:
            criticals += p_loc * prob
            if loc in (Location.CT, Location.HD):
                kill += p_loc * prob
        elif expected > armor:
            criticals += p_loc * prob * firing._EXPECTED_CRITICAL_HIT_COUNT
    return criticals, kill


#: rule -> (firing attribute, the pre-merge Java's version)
PRE_MERGE_FIRE_CONTROL = {
    # T-212: capacity - heat + 5, this round's movement and engine heat left out
    "tolerance": ("heat_tolerance", lambda a: a.heat_capacity - a.heat + 5),
    # T-339: kill / crit terms on the expected damage
    "valuation": ("_criticals_and_kill", _pre_merge_criticals_and_kill),
    # T-339: every launcher rates the whole pool of its bins
    "pooled": ("conservation_shots", lambda a, wi: a.shots_left_for(wi)),
    # T-339: no shot dropped by loadAmmo
    "load_ammo": ("_load_ammo", lambda a, t, shots, board, los: shots),
    # T-340: Princess fires every plan (``Game._fire_plan``; not a plan rule)
    "spot": ("spots_instead_of_firing", lambda plan: False),
}

#: the rules of the plan itself (``validate_fire_plan_trace`` compares them)
PLAN_RULES = ("tolerance", "valuation", "pooled", "load_ammo")


def pre_merge_fire_control(monkeypatch, *rules: str) -> None:
    """Switch ``firing`` back to the pre-merge Java's fire control for *rules*
    (keys of ``PRE_MERGE_FIRE_CONTROL``), through ``monkeypatch``: seeded-error
    controls only, never a production switch."""
    for rule in rules:
        attr, fn = PRE_MERGE_FIRE_CONTROL[rule]
        monkeypatch.setattr(firing, attr, fn)


# ---------------------------------------------------------------------------
# The real Princess's firing turn: weapons sent or a spot action (T-340)
# ---------------------------------------------------------------------------

@dataclass
class PrincessFireRecord:
    round_num: int
    unit: str
    java: tuple          # (sorted weapon keys sent, spot action sent)
    sim: tuple           # the same from the sim's plan; spot None: not modelled (no plan, T-057)
    expected: float      # the sim plan's expected damage
    detail: str = ""

    @property
    def spot_instead_of_fire(self) -> bool:
        """The sim's plan has a weapon and Princess spots instead (T-340)."""
        return bool(self.sim[1])

    @property
    def match(self) -> bool:
        if self.sim[1] is None:
            return self.java[0] == ()
        return self.java == self.sim


@dataclass
class PrincessFireResult:
    records: list[PrincessFireRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def mismatches(self) -> list[PrincessFireRecord]:
        return [r for r in self.records if not r.match]


def _fire_actions(round_steps, entity_id: int) -> dict | None:
    for st in round_steps:
        for fa in (st.raw_obs.get("roll_log") or {}).get("fire_actions", []):
            if fa["entity_id"] == entity_id:
                return fa
    return None


def validate_princess_fire_trace(steps, unit_names: dict[int, str], board,
                                 los_table) -> PrincessFireResult:
    """Single-bot games against the real Princess: per firing phase, the attack
    vector she sent (``roll_log.fire_actions``, megamek ``rl-firectl-dump``:
    weapons and a spot action) against the sim's on her firing-time state
    (``firing_report.opp_entity``): ``best_firing_plan``'s weapons, or none and a
    spot action when ``firing.spots_instead_of_firing``. A phase where the sim
    has no plan is compared on the weapons only (her spot without a plan is
    T-057)."""
    result = PrincessFireResult()
    by_round = _steps_by_round(steps)
    for rnd in sorted(by_round):
        nxt = by_round.get(rnd + 1, [])
        # the last round's records reach the terminal observation
        tail = [s for s in steps if s.raw_obs.get("round") == rnd + 1 or
                (s.raw_obs.get("terminated") or s.raw_obs.get("truncated"))]
        fr = next((s.raw_obs["firing_report"] for s in nxt
                   if (s.raw_obs.get("firing_report") or {}).get("opp_entity")), None)
        if fr is None:
            continue
        rl_owner, owner = fr["rl_entity"]["owner"], fr["opp_entity"]["owner"]
        fa = _fire_actions(nxt or tail, fr["opp_entity"]["entity_id"])
        if fa is None:
            continue
        pre_obs = by_round[rnd][-1].raw_obs
        pre_me, pre_en = extract_unit_state(pre_obs, owner), extract_unit_state(pre_obs, rl_owner)
        if pre_me is None or pre_en is None:
            continue
        me = reconstruct_unit(pre_me, unit_names[owner])
        en = reconstruct_unit(pre_en, unit_names[rl_owner])
        _apply_fire_state(me, fr["opp_entity"])
        _apply_fire_state(en, fr["rl_entity"])
        me.spotting = False                      # Entity.newRound; she may have spotted already
        for u, ent in ((me, fr["opp_entity"]), (en, fr["rl_entity"])):
            if ent.get("ammo_shots") is not None and len(ent["ammo_shots"]) == len(u.ammo_remaining):
                u.ammo_remaining[:] = list(ent["ammo_shots"])
            u.standup_attempts = _standup_attempts(by_round[rnd], ent)
        where = f"round {rnd} Princess ({unit_names[owner]})"
        if "heat_buildup" in fr["opp_entity"]:
            from megamek_gym.sim.heat import movement_heat
            if fr["opp_entity"]["heat_buildup"] != movement_heat(me):
                result.errors.append(f"{where}: heatBuildup java={fr['opp_entity']['heat_buildup']} "
                                     f"sim movement heat={movement_heat(me)}")
        plan = firing.best_firing_plan(me, en, board, los_table)
        keys = tuple(sorted(_weapon_key(me.template.weapons[wi].name, me.template.weapons[wi].location)
                            for wi in plan.weapons))
        if not plan.weapons:
            sim = ((), None)
        elif firing.spots_instead_of_firing(plan):
            sim = ((), True)
        else:
            sim = (keys, False)
        java = (tuple(sorted(_weapon_key(n, loc) for n, loc in
                             zip((w["weapon_name"] for w in fa["weapons"]),
                                 (w["location"] for w in fa["weapons"])))),
                fa["spot_target_id"] >= 0)
        result.records.append(PrincessFireRecord(
            round_num=rnd, unit=unit_names[owner], java=java, sim=sim,
            expected=plan.expected_damage,
            detail=(f"{where}: at ({me.x},{me.y}) f{me.facing} heat {me.heat} {me.movement_type} -> "
                    f"({en.x},{en.y}) dist {board.hex_distance(me.x, me.y, en.x, en.y)}, "
                    f"plan {keys} expected {plan.expected_damage:.3f}")))
    return result
