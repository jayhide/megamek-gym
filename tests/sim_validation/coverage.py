"""Coverage requirements of the single-bot fixtures played against the real Princess.

Java's Princess is not reproducible run to run, seeded or not: her path ranking
breaks ties in ``RankedPath.compareTo`` on ``hashCode() > 0`` (RankedPath.java:107),
and ``RankedPath.hashCode`` hashes the ``MovePath`` (MovePath.java:2050-2057), whose
``MoveStep``s have no ``hashCode`` of their own (identity) and whose
``containedStepTypes`` is a ``HashSet`` of enum constants (``Enum.hashCode`` is the
identity hash). Identity hashes change from JVM to JVM, so among equally ranked
paths her pick, and every die after it, differs between runs with the same seed.

A test that asserts a coverage floor (a roll, an attack, an order seen at least
once) on such a game can therefore fail by luck; so can one on a dual-bot duel,
reproducible by seed, whose floor rests on the dice (``urbie_arcs``). The fixture collects games on a
fixed seed sequence until the trace meets the requirement below, bounded, and
fails with each seed's shortfall when none does (``conftest._until_covered``). The
requirement states what the test's floor needs; the test keeps its own asserts.
"""

from __future__ import annotations

from tests.sim_validation.reconstruct import SKID_KINDS


def _obs(trace):
    return [s.raw_obs for s in trace.steps]


def _logs(trace):
    return [(o.get("roll_log") or {}) for o in _obs(trace)]


def _count(trace, key, pred=lambda r: True):
    return sum(1 for log in _logs(trace) for r in log.get(key, []) if pred(r))


def _need(conds: dict) -> list[str]:
    return [name for name, ok in conds.items() if not ok]


def asked_order(trace) -> list[str]:
    """test_val_decision_state._check_asked_after_opponents: a round the RL unit
    moves first, one it moves second, and one of those in which an opponent
    moved before it was asked."""
    first = second = moved = 0
    seen = set()
    for o in _obs(trace):
        rnd = o.get("round")
        if not (o.get("units") and o.get("legal_moves")) or rnd in seen:
            continue
        seen.add(rnd)
        rl_id = o["active_entity_id"]
        if o["rl_moves_first"]:
            first += 1
        else:
            second += 1
            moved += any(u["mp_used"] > 0 for u in o["units"]
                         if u["id"] != rl_id and not u["destroyed"])
    return _need({"a round moving first": first, "a round moving second": second,
                  "an opponent moved before the RL unit was asked": moved})


def _crippled_dry_steps(trace) -> int:
    rl = trace.rl_owner_id
    n = 0
    for o in _obs(trace):
        units = {u["owner"]: u for u in o.get("units", [])}
        opp = next((u for k, u in units.items() if k != rl), None)
        if rl in units and opp is not None and sum(a["shots_remaining"] for a in opp["ammo"]) == 0:
            n += 1
    return n


def dry_bin(trace) -> list[str]:
    """test_val_ammo.TestPrincessDryBin: two observations with her bin dry (the
    distance series and the crippled flag seen twice)."""
    return _need({"two observations of the dry, crippled Princess": _crippled_dry_steps(trace) >= 2})


def aimed_shot(trace) -> list[str]:
    """TestAimedShots: an aimed hit-location record (roll -1)."""
    return _need({"an aimed shot": _count(trace, "hit_locations", lambda r: r["roll"] == -1)})


def aim_cover(trace) -> list[str]:
    """TestAimDecisions: a laser / PPC / autocannon hit by Princess on the
    immobile RL unit standing in depth-1 water (partial-cover table)."""
    rl = trace.rl_owner_id
    ids = {u["id"] for o in _obs(trace) for u in o.get("units", []) if u["owner"] == rl}
    n = 0
    for o in _obs(trace):
        st = ((o.get("firing_report") or {}).get("rl_entity") or {})
        if not st.get("immobile"):
            continue
        log = o.get("roll_log") or {}
        attacks = sorted(log.get("weapon_attacks", []), key=lambda a: a["seq"])
        for h in log.get("hit_locations", []):
            prior = [a for a in attacks if a["seq"] < h["seq"] and a["target_id"] == h["entity_id"]]
            if (h["entity_id"] in ids and h["table"] == "partial_cover" and prior
                    and not prior[-1]["weapon_name"].startswith(("SRM", "LRM"))):
                n += 1
    return _need({"a partial-cover hit on the immobile unit": n})


def princess_legged(trace) -> list[str]:
    """test_val_leg_loss.test_she_rolls_to_stand: Princess rolls to stand."""
    opp = {u["id"] for o in _obs(trace) for u in o.get("units", []) if u["owner"] == 1}
    return _need({"a getting-up roll by Princess": _count(
        trace, "psrs", lambda p: p["entity_id"] in opp and p["trigger"] == "getting up")})


def _attacks(trace, kind):
    return _count(trace, "physical_attacks", lambda a: a["attack_type"].startswith(kind))


def melee_punch(trace) -> list[str]:
    """test_val_melee_elevation: a punch (prone or standing target one level up)."""
    return _need({"a punch": _attacks(trace, "punch")})


def melee_kick(trace) -> list[str]:
    """test_val_melee_elevation.test_prone_target_same_level: a kick."""
    return _need({"a kick": _attacks(trace, "kick")})


def _crew(trace, kind, rolled=True):
    return _count(trace, "crew_rolls",
                  lambda r: r["kind"] == kind and ((r["roll"] >= 0) == rolled))


def pilot_ko_rl(trace) -> list[str]:
    """TestUnconsciousRlUnit: a firing phase with the RL unit out (not shut
    down), a kick at it, a wake-up roll."""
    out = sum(1 for o in _obs(trace)
              if ((o.get("firing_report") or {}).get("rl_entity") or {}).get("immobile")
              and not o["firing_report"]["rl_entity"].get("shutdown"))
    return _need({"a firing phase out": out,
                  "a kick": _attacks(trace, "kick"),
                  "a wake-up roll": _crew(trace, "wake_up"),
                  "an aimed shot that hit its location": _count(
                      trace, "hit_locations", lambda r: r["roll"] == -1)})


def pilot_ko_princess(trace) -> list[str]:
    """TestUnconsciousPrincess: she is out before her first move (the RL unit
    moves first in round 1, where the injection lands: seed-repins entry, seed 8 lost
    that on the new Java), a firing phase with her out, a shot at her then, a
    wake-up roll."""
    out = shots = 0
    for o in _obs(trace):
        st = (o.get("firing_report") or {}).get("opp_entity") or {}
        if st.get("immobile") and not st.get("shutdown"):
            out += 1
            shots += sum(1 for a in (o.get("roll_log") or {}).get("weapon_attacks", [])
                         if a["target_id"] == st["entity_id"])
    first = _obs(trace)[0].get("rl_moves_first", False) if trace.steps else False
    return _need({"the RL unit moves first in round 1": first,
                  "a firing phase out": out, "a shot at her while out": shots,
                  "a wake-up roll": _crew(trace, "wake_up")})


def melee_game(trace) -> list[str]:
    """melee_trace: physical attacks and their piloting rolls, hit locations,
    critical rolls (test_val_combat roll-log tests) and a rolled fall-avoid and
    consciousness roll (test_val_pilot._RECORD_FLOORS)."""
    return _need({"a physical attack": _count(trace, "physical_attacks",
                                              lambda a: a["attack_type"] not in SKID_KINDS),
                  "a piloting roll": _count(trace, "psrs"),
                  "a hit location": _count(trace, "hit_locations"),
                  "a critical roll": _count(trace, "crits"),
                  "a rolled fall-avoid roll": _crew(trace, "fall_avoid"),
                  "a rolled consciousness roll": _crew(trace, "consciousness")})


def roll_log_game(trace) -> list[str]:
    """roll_log_trace: weapon attacks, hit locations, critical rolls,
    initiative (test_val_combat), a rolled consciousness roll
    (test_val_pilot._RECORD_FLOORS)."""
    return _need({"a weapon attack": _count(trace, "weapon_attacks"),
                  "a hit location": _count(trace, "hit_locations"),
                  "a critical roll": _count(trace, "crits"),
                  "an initiative roll": _count(trace, "initiative"),
                  "a rolled consciousness roll": _crew(trace, "consciousness")})


def princess_spot(trace) -> list[str]:
    """princess_spot_trace (test_val_fire_plan.TestPrincessFireTurn): a phase
    where the sim's plan has a weapon and Java's Princess spots instead (T-340),
    and one where she fires. Met at once on a Java build without
    ``roll_log.fire_actions`` (the tests skip)."""
    if not any("fire_actions" in log for log in _logs(trace)):
        return []
    from megamek_gym.sim.board import BOARD
    from megamek_gym.sim.los import LosTable
    from tests.sim_validation.fire_plan import trace_unit_names, validate_princess_fire_trace
    res = validate_princess_fire_trace(trace.steps, trace_unit_names(trace.steps), BOARD,
                                       LosTable(BOARD))
    return _need({"a spot instead of a trivial shot": any(
                      r.spot_instead_of_fire and r.java[1] for r in res.records),
                  "a phase she fires": any(r.java[0] for r in res.records)})


def urbie_arcs(trace) -> list[str]:
    """test_val_ammo.TestUrbanMechArcs.test_prone_no_twist_and_arm_flip: three
    firing phases of the prone unit's AC/10 and three of the standing unit's
    with its pilot conscious. A dual-bot duel, reproducible by seed, but the
    floor rests on the dice: a hit on the prone unit's AC/10 bin explodes it and
    ends the game (seed 5 in round 1), a knocked-out pilot does not shoot."""
    from tests.sim_validation.test_ammo import validate_ammo_trace
    ac = [r for r in validate_ammo_trace(trace.steps, "UrbanMech UM-R60").rounds
          if r.weapon_name == "AC/10"]
    return _need({"three firing phases of the prone unit":
                      sum(r.owner == 0 for r in ac) >= 3,
                  "three firing phases of the standing unit, not out":
                      sum(r.owner == 1 and not r.java_attacker_out for r in ac) >= 3})


def heated_patrol(trace) -> list[str]:
    """test_val_combat.test_roll_log_tns_heated: a weapon hit in an observation
    the roll-log validator reads (not the terminal one, which has no units).
    Seed 15 has none: the heated Trebuchet's ammo explodes in the first exchange
    (round 3) and ends the game."""
    from tests.sim_validation.test_firing import validate_firing_vs_roll_log
    return _need({"a weapon hit before the game ends":
                      validate_firing_vs_roll_log(trace.steps, trace.rl_owner_id).total_attacks})


#: fixture name -> requirement
REQUIREMENTS = {
    "java_trace": asked_order,
    "one_v_two_trace": asked_order,
    "princess_dry_bin_trace": dry_bin,
    "princess_dry_bin_fights_trace": dry_bin,
    "aimed_shot_trace": aimed_shot,
    "aim_cover_water_trace": aim_cover,
    "princess_legged_trace": princess_legged,
    "melee_prone_hill_trace": melee_punch,
    "melee_prone_flat_trace": melee_kick,
    "melee_standing_hill_trace": melee_punch,
    "pilot_ko_rl_trace": pilot_ko_rl,
    "pilot_ko_princess_trace": pilot_ko_princess,
    "melee_trace": melee_game,
    "roll_log_trace": roll_log_game,
    "princess_spot_trace": princess_spot,
    "urbie_arc_trace": urbie_arcs,
    "heated_patrol_trace": heated_patrol,
}


def collect_until_covered(name, collect_seeded, seeds, requirement=None):
    """Play ``collect_seeded(seed)`` on *seeds* in order until the trace meets
    the fixture's requirement; the trace records the seed that did
    (``coverage_seed``) and the earlier seeds' shortfalls. Raises with every
    seed's shortfall when none does."""
    requirement = requirement or REQUIREMENTS[name]
    shortfalls = {}
    for seed in seeds:
        trace = collect_seeded(seed)
        if any((getattr(s, "raw_obs", None) or {}).get("phase") == "CRASH"
               for s in getattr(trace, "steps", ())):
            # the collectors raise on it (collector.check_crash_observation); a
            # crashed game is no shortfall to try the next seed on
            from tests.sim_validation.collector import JavaCollectionError
            raise JavaCollectionError(f"{name}: seed {seed}: the trace holds the "
                                      "bridge's CRASH observation")
        missing = requirement(trace)
        if not missing:
            trace.coverage_seed = seed
            trace.coverage_shortfalls = shortfalls
            return trace
        shortfalls[seed] = missing
    raise RuntimeError(f"{name}: no seed of {list(seeds)} meets the tests' coverage floors: "
                       f"{shortfalls}")
