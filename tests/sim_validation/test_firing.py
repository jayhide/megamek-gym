"""Firing behavior cross-validation: Python sim vs Java MegaMek.

Compares per-weapon fireability and to-hit target numbers (TNs) computed by
the Python sim's compute_to_hit() against Java's authoritative
WeaponAttackAction.toHit().  Hit/miss outcomes are non-deterministic and
are NOT compared.

The firing_report field in Java observations captures both entities'
positions, movement state, and per-weapon TNs at the start of each
firing phase (post-movement, pre-firing).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import compute_to_hit
from megamek_gym.sim.los import LosTable
from tests.sim_validation.reconstruct import (
    extract_roll_log,
    extract_unit_state,
    is_terminal,
    reconstruct_unit,
    set_firing_state,
    with_final_units,
)


@dataclass
class WeaponComparison:
    """Single weapon comparison result."""
    weapon_name: str
    weapon_index: int
    location: int
    # Java side
    java_can_fire: bool
    java_impossible: bool
    java_tn: int | None  # None if not fireable or impossible
    java_desc: str
    # Python side
    python_can_fire: bool
    python_tn: int | None  # None if not fireable
    # Match results
    fireable_match: bool = False
    tn_match: bool | None = None  # None if not mutually fireable
    tn_delta: int | None = None

    def __post_init__(self):
        # A weapon is "effectively fireable" in Java if can_fire and not impossible
        java_fireable = self.java_can_fire and not self.java_impossible
        self.fireable_match = (java_fireable == self.python_can_fire)
        if java_fireable and self.python_can_fire:
            self.tn_delta = (self.python_tn or 0) - (self.java_tn or 0)
            self.tn_match = (self.tn_delta == 0)
        else:
            self.tn_match = None
            self.tn_delta = None


@dataclass
class FiringRoundComparison:
    """Per-round comparison for one entity."""
    round_num: int
    entity_label: str  # "rl" or "opp"
    weapons: list[WeaponComparison] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str = ""

    @property
    def fireable_match_count(self) -> int:
        return sum(1 for w in self.weapons if w.fireable_match)

    @property
    def fireable_total(self) -> int:
        return len(self.weapons)

    @property
    def tn_match_count(self) -> int:
        return sum(1 for w in self.weapons if w.tn_match is True)

    @property
    def tn_total(self) -> int:
        return sum(1 for w in self.weapons if w.tn_match is not None)


@dataclass
class FiringValidationSummary:
    """Aggregate metrics across a full game."""
    total_rounds: int = 0
    compared_rounds: int = 0
    skipped_rounds: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    # Opponent aggregate
    opp_fireable_matches: int = 0
    opp_fireable_total: int = 0
    opp_tn_matches: int = 0
    opp_tn_total: int = 0
    # RL aggregate
    rl_fireable_matches: int = 0
    rl_fireable_total: int = 0
    rl_tn_matches: int = 0
    rl_tn_total: int = 0
    # Detailed
    tn_delta_histogram: dict[int, int] = field(default_factory=dict)
    comparisons: list[FiringRoundComparison] = field(default_factory=list)

    @property
    def opp_fireable_match_rate(self) -> float:
        return self.opp_fireable_matches / self.opp_fireable_total if self.opp_fireable_total else 1.0

    @property
    def opp_tn_match_rate(self) -> float:
        return self.opp_tn_matches / self.opp_tn_total if self.opp_tn_total else 1.0

    @property
    def rl_fireable_match_rate(self) -> float:
        return self.rl_fireable_matches / self.rl_fireable_total if self.rl_fireable_total else 1.0

    @property
    def rl_tn_match_rate(self) -> float:
        return self.rl_tn_matches / self.rl_tn_total if self.rl_tn_total else 1.0


def _compare_weapons_for_entity(
    entity_label: str,
    round_num: int,
    unit,
    target,
    java_weapons: list[dict],
    board,
    los_table,
) -> FiringRoundComparison:
    """Compare Python fireability + TNs against Java for one entity."""
    comparisons = []

    # Build index of Python weapons by (name, location) for matching.
    # Track which Python weapons have been claimed to handle duplicates.
    py_by_name_loc: dict[tuple[str, int], list[int]] = {}
    for i, w in enumerate(unit.template.weapons):
        key = (w.name, int(w.location))
        py_by_name_loc.setdefault(key, []).append(i)
    py_claimed: set[int] = set()

    for jw in java_weapons:
        weapon_name = jw["weapon_name"]
        weapon_index = jw["weapon_index"]
        location = jw["location"]
        java_can_fire = jw["can_fire"]
        java_impossible = jw.get("impossible", False)
        java_tn = jw.get("to_hit_value") if java_can_fire and not java_impossible else None
        java_desc = jw.get("to_hit_desc", "")

        # Match Java weapon to Python weapon by name + location
        python_can_fire = False
        python_tn = None
        key = (weapon_name, location)
        candidates = py_by_name_loc.get(key, [])
        py_weapon_idx = None
        for idx in candidates:
            if idx not in py_claimed:
                py_weapon_idx = idx
                py_claimed.add(idx)
                break

        if py_weapon_idx is not None:
            w = unit.template.weapons[py_weapon_idx]
            # Check Python fireability
            if (not unit.weapon_destroyed[py_weapon_idx]
                    and not unit.loc_destroyed[w.location]
                    and unit.has_ammo_for(py_weapon_idx)):
                tn = compute_to_hit(unit, target, w, board, los_table)
                if tn is not None:
                    python_can_fire = True
                    python_tn = tn

        comparisons.append(WeaponComparison(
            weapon_name=weapon_name,
            weapon_index=weapon_index,
            location=location,
            java_can_fire=java_can_fire,
            java_impossible=java_impossible,
            java_tn=java_tn,
            java_desc=java_desc,
            python_can_fire=python_can_fire,
            python_tn=python_tn,
        ))

    return FiringRoundComparison(
        round_num=round_num,
        entity_label=entity_label,
        weapons=comparisons,
    )


def validate_firing_single_round(
    raw_obs: dict,
    rl_owner_id: int,
    board=None,
    los_table=None,
    template_name: str = "Trebuchet TBT-5S",
    before_units: dict[int, dict] | None = None,
) -> list[FiringRoundComparison]:
    """Compare Python vs Java firing for both entities in one round.

    Returns a list of FiringRoundComparison (one for RL, one for opponent),
    or comparisons with skipped=True if the round should be skipped.
    *before_units* (owner -> unit dict) stands in for a unit the observation
    reports destroyed: the terminal observation's final units, read with the
    last live state of a unit the exchange destroyed.
    """
    if board is None:
        board = BOARD
    if los_table is None:
        los_table = LosTable(board)

    firing_report = raw_obs.get("firing_report")
    if not firing_report:
        skip = FiringRoundComparison(
            round_num=raw_obs.get("round", -1),
            entity_label="both",
            skipped=True,
            skip_reason="no firing_report",
        )
        return [skip]

    round_num = raw_obs.get("round", -1)

    # Determine which owner is opponent
    opp_owner_id = None
    for u in raw_obs.get("units", []):
        if u.get("owner") != rl_owner_id:
            opp_owner_id = u["owner"]
            break

    # In dual-bot mode, each bot labels ITSELF as "rl" in its firing report.
    # Use the owner field (added to entity firing state) to correctly map
    # firing_report entities to the test's RL/opponent entities.
    rl_entity_state = firing_report.get("rl_entity")
    fr_rl_owner = rl_entity_state.get("owner") if rl_entity_state else None
    if fr_rl_owner is not None and fr_rl_owner != rl_owner_id:
        # Swap: firing_report's "rl" is actually the test's opponent
        rl_key, opp_key = "opp_entity", "rl_entity"
        rl_wkey, opp_wkey = "opp_weapons", "rl_weapons"
    else:
        rl_key, opp_key = "rl_entity", "opp_entity"
        rl_wkey, opp_wkey = "rl_weapons", "opp_weapons"

    results = []
    for entity_label, entity_key, weapons_key, owner_id, target_owner_id in [
        ("rl", rl_key, rl_wkey, rl_owner_id, opp_owner_id),
        ("opp", opp_key, opp_wkey, opp_owner_id, rl_owner_id),
    ]:
        java_weapons = firing_report.get(weapons_key, [])
        # Java always emits opp_weapons as list-of-lists; flatten for 1v1
        if java_weapons and isinstance(java_weapons[0], list):
            java_weapons = java_weapons[0]
        entity_state = firing_report.get(entity_key)

        if not java_weapons or not entity_state:
            results.append(FiringRoundComparison(
                round_num=round_num,
                entity_label=entity_label,
                skipped=True,
                skip_reason=f"no {weapons_key} or {entity_key} in firing_report",
            ))
            continue

        # Get unit dicts from observation (for armor/weapon state)
        unit_dict = extract_unit_state(raw_obs, owner_id)
        target_dict = extract_unit_state(raw_obs, target_owner_id)
        if before_units:
            if unit_dict and unit_dict.get("destroyed"):
                unit_dict = before_units.get(owner_id)
            if target_dict and target_dict.get("destroyed"):
                target_dict = before_units.get(target_owner_id)
        if not unit_dict or not target_dict:
            results.append(FiringRoundComparison(
                round_num=round_num,
                entity_label=entity_label,
                skipped=True,
                skip_reason="missing unit dict in observation",
            ))
            continue

        # Check for destroyed/shutdown units
        if unit_dict.get("destroyed") or target_dict.get("destroyed"):
            results.append(FiringRoundComparison(
                round_num=round_num,
                entity_label=entity_label,
                skipped=True,
                skip_reason="destroyed unit",
            ))
            continue

        # Reconstruct units and override with firing-time state
        unit = reconstruct_unit(unit_dict, template_name)
        target = reconstruct_unit(target_dict, template_name)
        set_firing_state(unit, entity_state)

        target_entity_key = opp_key if entity_label == "rl" else rl_key
        target_state = firing_report.get(target_entity_key)
        if target_state:
            set_firing_state(target, target_state)

        result = _compare_weapons_for_entity(
            entity_label, round_num,
            unit, target, java_weapons, board, los_table,
        )
        results.append(result)

    return results


def validate_firing_trace(
    steps: list,
    rl_owner_id: int,
    template_name: str = "Trebuchet TBT-5S",
) -> FiringValidationSummary:
    """Validate firing across all rounds in a Java game trace.

    Returns aggregate metrics comparing Python vs Java firing decisions.
    """
    board = BOARD
    los_table = LosTable(board)
    summary = FiringValidationSummary()

    last_alive: dict[int, dict] = {}       # owner -> latest unit dict of a live observation
    for step in steps:
        # the terminal observation too: its firing report is the exchange
        # that ended the game (final_units as its units)
        terminal = is_terminal(step.raw_obs)
        raw_obs = with_final_units(step.raw_obs)
        if not terminal:
            for u in raw_obs.get("units", []):
                if u.get("crit_state") is not None and not u.get("destroyed"):
                    last_alive[u["owner"]] = u

        firing_report = raw_obs.get("firing_report")
        if not firing_report:
            continue

        summary.total_rounds += 1

        round_comparisons = validate_firing_single_round(
            raw_obs, rl_owner_id,
            board=board, los_table=los_table,
            template_name=template_name,
            before_units=last_alive if terminal else None,
        )

        any_compared = False
        for comp in round_comparisons:
            summary.comparisons.append(comp)
            if comp.skipped:
                reason = comp.skip_reason
                summary.skip_reasons[reason] = summary.skip_reasons.get(reason, 0) + 1
                continue

            any_compared = True

            if comp.entity_label == "opp":
                summary.opp_fireable_matches += comp.fireable_match_count
                summary.opp_fireable_total += comp.fireable_total
                summary.opp_tn_matches += comp.tn_match_count
                summary.opp_tn_total += comp.tn_total
            elif comp.entity_label == "rl":
                summary.rl_fireable_matches += comp.fireable_match_count
                summary.rl_fireable_total += comp.fireable_total
                summary.rl_tn_matches += comp.tn_match_count
                summary.rl_tn_total += comp.tn_total

            # Accumulate TN delta histogram
            for w in comp.weapons:
                if w.tn_delta is not None:
                    summary.tn_delta_histogram[w.tn_delta] = (
                        summary.tn_delta_histogram.get(w.tn_delta, 0) + 1
                    )

        if any_compared:
            summary.compared_rounds += 1
        else:
            summary.skipped_rounds += 1

    _print_summary(summary)
    return summary


def _print_summary(summary: FiringValidationSummary) -> None:
    """Print a human-readable summary of firing validation results."""
    print("\n=== FIRING VALIDATION SUMMARY ===")
    print(f"Rounds: {summary.total_rounds} total, "
          f"{summary.compared_rounds} compared, "
          f"{summary.skipped_rounds} skipped")

    if summary.skip_reasons:
        for reason, count in summary.skip_reasons.items():
            print(f"  Skip: {reason} ({count})")

    if summary.opp_fireable_total:
        print("\nOPPONENT:")
        print(f"  Fireability: {summary.opp_fireable_matches}/{summary.opp_fireable_total} "
              f"({summary.opp_fireable_match_rate:.1%})")
        print(f"  To-hit TNs:  {summary.opp_tn_matches}/{summary.opp_tn_total} "
              f"({summary.opp_tn_match_rate:.1%})")

    if summary.rl_fireable_total:
        print("\nRL UNIT:")
        print(f"  Fireability: {summary.rl_fireable_matches}/{summary.rl_fireable_total} "
              f"({summary.rl_fireable_match_rate:.1%})")
        print(f"  To-hit TNs:  {summary.rl_tn_matches}/{summary.rl_tn_total} "
              f"({summary.rl_tn_match_rate:.1%})")

    if summary.tn_delta_histogram:
        print("\n  TN delta histogram (python - java):")
        for delta in sorted(summary.tn_delta_histogram.keys()):
            count = summary.tn_delta_histogram[delta]
            print(f"    {delta:+d}: {count}")

    # Print details for mismatches
    mismatches = []
    for comp in summary.comparisons:
        if comp.skipped:
            continue
        for w in comp.weapons:
            if not w.fireable_match:
                java_f = w.java_can_fire and not w.java_impossible
                mismatches.append(
                    f"  Round {comp.round_num} {comp.entity_label} "
                    f"{w.weapon_name}: java_fireable={java_f} "
                    f"python_fireable={w.python_can_fire}"
                )
            elif w.tn_match is False:
                mismatches.append(
                    f"  Round {comp.round_num} {comp.entity_label} "
                    f"{w.weapon_name}: java_tn={w.java_tn} "
                    f"python_tn={w.python_tn} (delta={w.tn_delta:+d}) "
                    f"java_desc=\"{w.java_desc}\""
                )

    if mismatches:
        print(f"\n  MISMATCHES ({len(mismatches)}):")
        for m in mismatches[:20]:  # cap output
            print(m)
        if len(mismatches) > 20:
            print(f"  ... and {len(mismatches) - 20} more")


# ---------------------------------------------------------------------------
# Roll-log TN cross-validation
# ---------------------------------------------------------------------------

@dataclass
class RollLogTNComparison:
    """Single weapon TN comparison between Python, firing_report, and roll_log."""
    weapon_name: str
    weapon_index: int
    attacker_entity_label: str  # "rl" or "opp"
    roll_log_tn: int
    firing_report_tn: int | None
    python_tn: int | None
    fr_matches_rl: bool | None = None   # firing_report TN == roll_log TN
    py_matches_rl: bool | None = None   # python TN == roll_log TN

    def __post_init__(self):
        if self.firing_report_tn is not None:
            self.fr_matches_rl = (self.firing_report_tn == self.roll_log_tn)
        if self.python_tn is not None:
            self.py_matches_rl = (self.python_tn == self.roll_log_tn)


@dataclass
class RollLogTNValidationResult:
    """Aggregate results of roll-log TN cross-validation."""
    total_attacks: int = 0
    matched_to_fr: int = 0          # roll_log attacks matched to a firing_report weapon
    fr_tn_matches: int = 0
    fr_tn_total: int = 0
    py_tn_matches: int = 0
    py_tn_total: int = 0
    fr_mismatches: list[str] = field(default_factory=list)
    py_mismatches: list[str] = field(default_factory=list)
    py_unmatched: list[str] = field(default_factory=list)   # no sim weapon for Java's
    skipped_attacks: int = 0

    @property
    def passed(self) -> bool:
        return not self.fr_mismatches and not self.py_mismatches and not self.py_unmatched


def validate_firing_vs_roll_log(
    steps: list,
    rl_owner_id: int,
    template_name: str = "Trebuchet TBT-5S",
) -> RollLogTNValidationResult:
    """Cross-validate Python TNs and firing_report TNs against roll_log TNs.

    For each weapon attack in roll_log:
    1. Match to a firing_report weapon by name + weapon_index
    2. Compare firing_report TN vs roll_log TN (Java consistency)
    3. Reconstruct sim units from firing_report state, compute Python TN,
       compare vs roll_log TN

    Only processes steps that have both a firing_report and roll_log, the
    terminal observation included (its ``final_units`` as units).

    The sim units are reconstructed from the state *before* the exchange (the
    latest earlier observation with the unit alive), then given the firing
    report's state: the observation that reports an exchange already carries
    its damage (a weapon destroyed by the volley it fired in, an actuator hit,
    a unit destroyed by it).
    """
    board = BOARD
    los_table = LosTable(board)
    result = RollLogTNValidationResult()
    last_alive: dict[int, dict] = {}       # owner -> latest unit dict of a live observation

    for step in steps:
        terminal = is_terminal(step.raw_obs)
        raw_obs = with_final_units(step.raw_obs)
        before = dict(last_alive)
        if not terminal:
            for u in raw_obs.get("units", []):
                if u.get("crit_state") is not None and not u.get("destroyed"):
                    last_alive[u["owner"]] = u

        roll_log = extract_roll_log(raw_obs)
        firing_report = raw_obs.get("firing_report")
        if roll_log is None or firing_report is None:
            continue

        weapon_attacks = roll_log.get("weapon_attacks", [])
        if not weapon_attacks:
            continue

        round_num = raw_obs.get("round", -1)

        # Build entity_id → owner mapping
        id_to_owner = {}
        for u in raw_obs.get("units", []):
            id_to_owner[u["id"]] = u["owner"]

        # Resolve firing_report key mapping (dual-bot swaps rl/opp)
        rl_entity_state = firing_report.get("rl_entity")
        fr_rl_owner = rl_entity_state.get("owner") if rl_entity_state else None
        if fr_rl_owner is not None and fr_rl_owner != rl_owner_id:
            owner_to_keys = {
                rl_owner_id: ("opp_entity", "opp_weapons"),
                1 - rl_owner_id: ("rl_entity", "rl_weapons"),
            }
        else:
            owner_to_keys = {
                rl_owner_id: ("rl_entity", "rl_weapons"),
                1 - rl_owner_id: ("opp_entity", "opp_weapons"),
            }

        # Build firing_report weapon lookup: (owner, weapon_name, weapon_index) → java_tn
        fr_weapon_tns: dict[tuple[int, str, int], int | None] = {}
        # Java's weapon_index is its equipment number (5, 6, 14 ...), not the
        # sim template's weapon index: (owner, Java index) -> template index,
        # matched by name and location in the report's order (as
        # _compare_weapons_for_entity). Until 2026-12-17 the two were compared
        # as equal and the Python leg never ran (py_tn_total 0 on every trace).
        fr_locations: dict[tuple[int, int], tuple[str, int]] = {}
        for owner_id, (_, wkey) in owner_to_keys.items():
            java_weapons = firing_report.get(wkey, [])
            if java_weapons and isinstance(java_weapons[0], list):
                java_weapons = java_weapons[0]
            for jw in java_weapons:
                can_fire = jw.get("can_fire", False)
                impossible = jw.get("impossible", False)
                tn = jw.get("to_hit_value") if can_fire and not impossible else None
                fr_weapon_tns[(owner_id, jw["weapon_name"], jw["weapon_index"])] = tn
                fr_locations[(owner_id, jw["weapon_index"])] = (jw["weapon_name"], int(jw["location"]))

        # Reconstruct sim units for Python TN computation
        sim_units: dict[int, object] = {}  # owner_id → sim.Unit
        for owner_id, (ekey, _) in owner_to_keys.items():
            entity_state = firing_report.get(ekey)
            unit_dict = before.get(owner_id) or extract_unit_state(raw_obs, owner_id)
            if entity_state and unit_dict and not unit_dict.get("destroyed"):
                unit = reconstruct_unit(unit_dict, template_name)
                set_firing_state(unit, entity_state)
                sim_units[owner_id] = unit

        java_to_py: dict[tuple[int, int], int] = {}
        for owner_id, unit in sim_units.items():
            free = list(enumerate(unit.template.weapons))
            for (o, jidx), (name, loc) in sorted(fr_locations.items()):
                if o != owner_id:
                    continue
                k = next((n for n, (_, w) in enumerate(free)
                          if w.name == name and int(w.location) == loc), None)
                if k is not None:
                    java_to_py[(o, jidx)] = free.pop(k)[0]

        for wa in weapon_attacks:
            result.total_attacks += 1
            attacker_id = wa["attacker_id"]
            rl_tn = wa["to_hit_tn"]

            # Skip special TNs (AUTOMATIC_SUCCESS/FAIL)
            if not (2 <= rl_tn <= 12):
                result.skipped_attacks += 1
                continue

            attacker_owner = id_to_owner.get(attacker_id)
            if attacker_owner is None:
                result.skipped_attacks += 1
                continue

            target_owner = 1 - attacker_owner  # 1v1
            entity_label = "rl" if attacker_owner == rl_owner_id else "opp"

            # Match to firing_report weapon
            fr_key = (attacker_owner, wa["weapon_name"], wa["weapon_index"])
            fr_tn = fr_weapon_tns.get(fr_key)

            if fr_tn is not None:
                result.matched_to_fr += 1
                result.fr_tn_total += 1
                if fr_tn == rl_tn:
                    result.fr_tn_matches += 1
                else:
                    result.fr_mismatches.append(
                        f"Round {round_num} {entity_label} {wa['weapon_name']}"
                        f"[{wa['weapon_index']}]: "
                        f"firing_report TN={fr_tn} vs roll_log TN={rl_tn}"
                    )

            # Compute Python TN
            attacker_unit = sim_units.get(attacker_owner)
            target_unit = sim_units.get(target_owner)
            if attacker_unit and target_unit:
                # Find matching weapon in template
                py_tn = None
                wi = java_to_py.get((attacker_owner, wa["weapon_index"]))
                if wi is None:
                    result.py_unmatched.append(
                        f"Round {round_num} {entity_label} {wa['weapon_name']}"
                        f"[{wa['weapon_index']}]: no sim weapon of that name and location")
                else:
                    w = attacker_unit.template.weapons[wi]
                    if (not attacker_unit.weapon_destroyed[wi]
                            and not attacker_unit.loc_destroyed[w.location]
                            and attacker_unit.has_ammo_for(wi)):
                        py_tn = compute_to_hit(
                            attacker_unit, target_unit, w, board, los_table,
                        )
                    if py_tn is None:
                        result.py_mismatches.append(
                            f"Round {round_num} {entity_label} "
                            f"{wa['weapon_name']}[{wa['weapon_index']}]: "
                            f"python cannot fire, roll_log TN={rl_tn}")

                if py_tn is not None:
                    result.py_tn_total += 1
                    if py_tn == rl_tn:
                        result.py_tn_matches += 1
                    else:
                        result.py_mismatches.append(
                            f"Round {round_num} {entity_label} "
                            f"{wa['weapon_name']}[{wa['weapon_index']}]: "
                            f"python TN={py_tn} vs roll_log TN={rl_tn}"
                        )

    return result
