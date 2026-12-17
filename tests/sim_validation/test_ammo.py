"""Ammo consumption cross-validation: bins that run low and run dry.

For every firing phase of a Java trace this module rebuilds both units as the
sim sees them *at firing time* and compares, per ammo-fed weapon:

* **Counter**: Java spends exactly one round per shot and never goes below 0.
* **Fireability / TN**: Java's per-weapon telemetry (``firing_report``: can fire,
  not impossible, to-hit number) against the sim's ``has_ammo_for`` +
  ``compute_to_hit``.
* **Princess's choice**: whether Java's Princess fire control actually fired the
  weapon (the bin lost a round) against the sim's ``select_weapons_under_heat``
  — this is where ammo conservation (``Princess.calcAmmoConservation``) shows.
* **Crippled status**: Java's ``Entity.isCrippled()`` (the forced-withdrawal
  trigger; an UrbanMech with a dry AC/10 has no viable weapon left) against the
  sim's ``Unit.is_crippled()``.

State timing: the ``firing_report`` in an observation of round R+1 describes the
firing phase of round R, computed before any shot of that phase. The matching
bin counts are therefore the ones in round R's observations (movement spends no
ammo), and the counts in round R+1 are the post-firing ones.

``roll_log.weapon_attacks`` is not used to count shots: it records hits only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import compute_to_hit, select_weapons_under_heat
from megamek_gym.sim.los import LosTable
from tests.sim_validation.reconstruct import (
    extract_unit_state,
    is_terminal,
    reconstruct_unit,
    set_firing_state,
    with_final_units,
)


@dataclass
class AmmoWeaponRound:
    """One ammo-fed weapon of one unit in one firing phase."""
    round_num: int
    owner: int
    weapon_name: str
    shots_before: int
    shots_after: int
    java_fireable: bool
    java_tn: int | None
    java_desc: str
    sim_fireable: bool
    sim_tn: int | None
    sim_selected: bool
    #: Java's firing entity was out at the firing phase: its pilot unconscious
    #: or the unit shut down (no attack at all, ComputeToHitIsImpossible.java:245)
    java_attacker_out: bool = False

    @property
    def java_fired(self) -> bool:
        return self.shots_after < self.shots_before


@dataclass
class AmmoValidationResult:
    rounds: list[AmmoWeaponRound] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    crippled_checks: int = 0
    crippled_true: int = 0

    def summary(self) -> str:
        fired = sum(r.java_fired for r in self.rounds)
        dry = sum(r.shots_before == 0 for r in self.rounds)
        held = sum((not r.java_fired) and r.shots_before > 0 and r.java_fireable
                   for r in self.rounds)
        return (f"{len(self.rounds)} weapon-rounds: {fired} shots fired, {dry} with a dry bin, "
                f"{held} held with rounds left; crippled checks {self.crippled_checks} "
                f"({self.crippled_true} crippled); {len(self.errors)} errors")


def _steps_by_round(steps) -> dict[int, list]:
    by_round: dict[int, list] = {}
    for s in steps:
        o = s.raw_obs
        if o.get("terminated") or o.get("truncated") or not o.get("units"):
            continue
        by_round.setdefault(o.get("round", -1), []).append(s)
    return by_round


def _firing_report_sides(fr: dict) -> dict[int, tuple[dict, list[dict]]]:
    """Map owner id -> (entity firing state, per-weapon telemetry) for a 1v1 report."""
    sides: dict[int, tuple[dict, list[dict]]] = {}
    for ekey, wkey in (("rl_entity", "rl_weapons"), ("opp_entity", "opp_weapons")):
        ent = fr.get(ekey)
        weapons = fr.get(wkey) or []
        if weapons and isinstance(weapons[0], list):
            weapons = weapons[0]
        if ent is None or "owner" not in ent:
            continue
        sides[ent["owner"]] = (ent, weapons)
    return sides


def _can_attack(unit) -> bool:
    """The sim's gate on any attack (``firing.resolve_volley``, Java's
    ComputeToHitIsImpossible.java:245 "AttackerNotReady"): not shut down, the
    pilot conscious and aboard, sensors not destroyed, not sprinted. Since the
    Java harness stopped waking a knocked-out pilot (T-361) a duel can reach a
    firing phase with an attacker out; ``set_firing_state`` reads that from the
    firing report's ``immobile``."""
    return not (unit.shutdown or not unit.crew_active or unit.sensor_hits >= 2
                or unit.movement_type == "sprint")


def listed_sum_errors(rounds) -> list[str]:
    """Java itemises every to-hit modifier in ``to_hit_desc`` (``ToHitData.getDesc``):
    the signed terms (``to_hit_java.terms``: "- 4 (target immobile)" is -4) must add up
    to Java's number, and the sim's must equal it. One line per fireable round that
    does not."""
    from tests.sim_validation.to_hit_java import terms
    errors = []
    for r in rounds:
        ts = terms(r.java_desc)
        if not ts or sum(v for v, _ in ts) != r.java_tn or r.sim_tn != r.java_tn:
            errors.append(f"round {r.round_num} owner {r.owner} {r.weapon_name}: "
                          f"{r.java_desc!r} sums to {sum(v for v, _ in ts)}, "
                          f"Java TN {r.java_tn}, sim TN {r.sim_tn}")
    return errors


def _bin_shots(unit_dict: dict) -> list[int]:
    return [a["shots_remaining"] for a in unit_dict.get("ammo", [])]


def validate_ammo_trace(steps, template_name: str, board=None, los_table=None,
                        check_selection: bool = True) -> AmmoValidationResult:
    """Compare ammo counters, fireability and Princess's firing choice per firing phase.

    Args:
        steps: trace steps (single-bot or dual-bot), 1v1, both units ``template_name``.
        check_selection: also require Java's "fired this weapon" to equal the sim's
            ``select_weapons_under_heat`` (only meaningful when the Java side fires
            with Princess's fire control: ``firing_strategy="princess"`` or the real
            Princess; the caller excludes units that are withdrawing).
    """
    board = board or BOARD
    los_table = los_table or LosTable(board)
    result = AmmoValidationResult()
    by_round = _steps_by_round(steps)
    # the terminal observation closes the last round: the exchange that ended
    # the game, read with its final_units
    terminal = next((s.raw_obs for s in steps if is_terminal(s.raw_obs)), None)
    last = max(by_round) if by_round else None

    for rnd in sorted(by_round):
        nxt = by_round.get(rnd + 1)
        pre_obs = by_round[rnd][-1].raw_obs      # latest pre-firing state of round rnd
        if nxt:
            post_obs = nxt[0].raw_obs            # first observation after that firing phase
        elif rnd == last and terminal is not None and terminal.get("round") in (rnd, rnd + 1):
            post_obs = with_final_units(terminal)
        else:
            continue
        fr = post_obs.get("firing_report")
        if not fr:
            continue
        sides = _firing_report_sides(fr)
        if len(sides) != 2:
            continue
        owners = sorted(sides)

        units = {}
        for owner in owners:
            pre = extract_unit_state(pre_obs, owner)
            if pre is None or pre.get("destroyed"):
                break
            u = reconstruct_unit(pre, template_name)
            set_firing_state(u, sides[owner][0])
            u.mp_used = sides[owner][0].get("mp_used", 0)
            units[owner] = u
        if len(units) != 2:
            continue

        for owner in owners:
            unit, target = units[owner], units[owners[1 - owners.index(owner)]]
            pre = extract_unit_state(pre_obs, owner)
            post = extract_unit_state(post_obs, owner)
            if post is None:
                continue
            before, after = _bin_shots(pre), _bin_shots(post)
            where = f"round {rnd} owner {owner}"
            if len(before) != len(unit.template.ammo):
                result.errors.append(f"{where}: Java has {len(before)} bins, sim template "
                                     f"{len(unit.template.ammo)}")
                continue
            selected = set(select_weapons_under_heat(unit, target, board, los_table))
            java_weapons = {(jw["weapon_name"], jw["location"]): jw for jw in sides[owner][1]}

            for wi, w in enumerate(unit.template.weapons):
                bins = [i for i, ab in enumerate(unit.template.ammo) if ab.weapon_name == w.name]
                if not bins:
                    continue
                # One weapon per ammo type on the units validated here; a second
                # launcher of the same type would share the bins and need per-weapon
                # shot attribution.
                if sum(x.name == w.name for x in unit.template.weapons) != 1:
                    continue
                sb, sa = sum(before[i] for i in bins), sum(after[i] for i in bins)
                jw = java_weapons.get((w.name, int(w.location)))
                if jw is None:
                    result.errors.append(f"{where}: {w.name} missing from Java firing_report")
                    continue
                java_fireable = bool(jw["can_fire"]) and not jw.get("impossible", False)
                java_tn = jw.get("to_hit_value") if java_fireable else None
                sim_tn = None
                if (_can_attack(unit) and not unit.weapon_destroyed[wi]
                        and not unit.loc_destroyed[w.location] and unit.has_ammo_for(wi)):
                    sim_tn = compute_to_hit(unit, target, w, board, los_table)
                rec = AmmoWeaponRound(
                    round_num=rnd, owner=owner, weapon_name=w.name,
                    shots_before=sb, shots_after=sa,
                    java_fireable=java_fireable, java_tn=java_tn,
                    java_desc=jw.get("to_hit_desc", ""),
                    sim_fireable=sim_tn is not None, sim_tn=sim_tn,
                    sim_selected=wi in selected,
                    java_attacker_out=bool(sides[owner][0].get("crew_unconscious")
                                           or sides[owner][0].get("shutdown")),
                )
                result.rounds.append(rec)

                # A bin destroyed by damage (crit / location loss) in this phase is not
                # a shot count; only bins that are still intact are compared.
                bins_intact = all(not post["ammo"][i].get("destroyed", False) for i in bins)

                if sa < 0:
                    result.errors.append(f"{where}: {w.name} bin below zero ({sa})")
                if bins_intact and not (0 <= sb - sa <= 1):
                    result.errors.append(f"{where}: {w.name} spent {sb - sa} rounds in one phase "
                                         f"({sb} -> {sa})")
                if sb == 0 and java_fireable:
                    result.errors.append(f"{where}: Java reports {w.name} fireable with a dry bin "
                                         f"({jw.get('to_hit_desc')})")
                if sb == 0 and sa != 0:
                    result.errors.append(f"{where}: dry {w.name} bin changed to {sa}")
                if java_fireable != rec.sim_fireable:
                    result.errors.append(
                        f"{where}: {w.name} fireable java={java_fireable} sim={rec.sim_fireable} "
                        f"(shots {sb}, java desc {jw.get('to_hit_desc')!r})")
                elif java_fireable and java_tn != sim_tn:
                    result.errors.append(
                        f"{where}: {w.name} TN java={java_tn} sim={sim_tn} "
                        f"(java desc {jw.get('to_hit_desc')!r})")
                if rec.java_fired and not java_fireable:
                    result.errors.append(f"{where}: {w.name} lost a round while Java reports it "
                                         f"unfireable")
                if check_selection and bins_intact and rec.java_fired != rec.sim_selected:
                    result.errors.append(
                        f"{where}: {w.name} fired java={rec.java_fired} sim_selected={rec.sim_selected} "
                        f"(shots {sb}, TN java={java_tn} sim={sim_tn})")
    return result


def validate_crippled_trace(steps, template_name: str,
                            result: AmmoValidationResult | None = None) -> AmmoValidationResult:
    """Compare Java's ``crippled`` flag with ``Unit.is_crippled()`` for every unit at every step.

    The sim does not track pilot damage, so Java's ``crit_state.pilot_hits`` is
    passed through to the one condition that needs it.
    """
    result = result or AmmoValidationResult()
    for s in steps:
        o = s.raw_obs
        if o.get("terminated") or o.get("truncated"):
            continue
        for u in o.get("units", []):
            if "crippled" not in u or u.get("crit_state") is None or u.get("destroyed"):
                continue
            unit = reconstruct_unit(u, template_name)
            sim = unit.is_crippled(pilot_hits=u["crit_state"].get("pilot_hits", 0))
            result.crippled_checks += 1
            result.crippled_true += bool(u["crippled"])
            if sim != u["crippled"]:
                result.errors.append(
                    f"step {s.step_idx} round {o.get('round')} owner {u.get('owner')}: "
                    f"crippled java={u['crippled']} sim={sim} (ammo {_bin_shots(u)})")
    return result
