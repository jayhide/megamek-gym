"""Weapon fire with a unit inside a building, against Java (buildings step B4).

Java side: dual-bot hold duels on City (Downtown) in which one unit, or both,
is seated inside a building hex on the server's copy (``inject_state``
``place_on_server``: elevation, prone; the hex's CF and basement set through the
top-level ``buildings`` spec, megamek ``4df46c5cb8`` and later), both units hold
and fire with Princess's fire control. The observation after each firing phase
carries the phase's roll log (every hit, its location, critical rolls, the
building events: CF taken by absorption, a missed shot or a hit on partial
cover) and the board's building state.

Sim side: ``fire_exchange.validate_fire_exchange_trace(..., buildings=True)``
replays each firing phase on Java's dice on a board carrying Java's building
state when the phase began, and compares, besides everything the hold duels
compare, the CF of every building hex after the phase.

What the fixtures are for (rules of ``los.java_los`` / ``firing``):

* ``inside_prone`` / ``inside_standing`` / ``inside_basement``: a unit inside a
  building (prone, standing -- short-building cover --, in a basement) shot at
  from the street one hex away: absorption ``ceil(phase CF / 10)`` per hit, the
  building damaged by a missed shot (TW p. 171), a leg hit on the short-building
  cover damaging the unit's own hex; and its fire out of the building.
* ``inside_short``: standing inside a one-storey building: the unit sticks out
  (no absorption), short-building cover.
* ``same_building_*``: both units inside the same building: ``thruBldg`` (no
  absorption), +1 "target in a building hex", building levels or hexes between
  them; ``same_building_above``: one level apart, Java's hits from above and
  below (the units' levels, ComputeToHit.attackerLevelForHitTables).
"""
from __future__ import annotations

HBK, TBT, LCT = "Hunchback HBK-4G", "Trebuchet TBT-5S", "Locust LCT-1V"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"


def _seat(x: int, y: int, elevation: int = 0, prone: bool = False, facing: int = 0) -> dict:
    spec = {"x": x, "y": y, "facing": facing, "elevation": elevation, "place_on_server": True}
    if prone:
        spec["prone"] = True
    return spec


def _bldg(x: int, y: int, cf: int | None = None, basement: str = "NONE") -> dict:
    out = {"x": x, "y": y, "basement": basement}
    if cf is not None:
        out["cf"] = cf
    return out


# name -> (owner 0 unit, its seat, owner 1 unit, its seat, building specs, rounds,
#          prone owners, seed). Hexes: group 17 (medium, height 5) at (10, 5) with the
#          street hex (10, 6) beside it; group 12 (light, height 1) at (4, 8), street
#          (4, 9); group 20 (hardened, height 6) at (14, 7) / (14, 8) / (14, 9).
BUILDING_FIRE_FIXTURES = {
    "inside_prone": (TBT, _seat(10, 5, prone=True), HBK, _seat(10, 6),
                     [_bldg(10, 5, 60)], 6, (0,), 1),
    "inside_standing": (TBT, _seat(10, 5), HBK, _seat(10, 6),
                        [_bldg(10, 5, 60)], 6, (), 1),
    "inside_basement": (TBT, _seat(10, 5, elevation=-1, prone=True), HBK, _seat(10, 6),
                        [_bldg(10, 5, 60, "ONE_DEEP_NORMAL")], 6, (0,), 1),
    "inside_short": (TBT, _seat(4, 8), HBK, _seat(4, 9),
                     [_bldg(4, 8, 90)], 6, (), 1),
    "same_building_adjacent": (TBT, _seat(14, 8), HBK, _seat(14, 9),
                               [_bldg(14, 8, 150), _bldg(14, 9, 150)], 6, (), 1),
    "same_building_prone": (TBT, _seat(14, 8, prone=True), HBK, _seat(14, 9),
                            [_bldg(14, 8, 150), _bldg(14, 9, 150)], 6, (0,), 1),
    "same_building_apart": (TBT, _seat(14, 7), HBK, _seat(14, 9),
                            [_bldg(14, 7, 150), _bldg(14, 8, 150), _bldg(14, 9, 150)], 6, (), 1),
    # the target one level up in the same building (added 2026-12-16, stored;
    # ``same_building_floors`` below is two up, live only): the merged Java's
    # hits from above / below inside one building compare the units' levels
    # (ComputeToHit.attackerLevelForHitTables), so the same-floor duels above
    # no longer take them
    "same_building_above": (TBT, _seat(14, 8), HBK, _seat(14, 9, elevation=1),
                            [_bldg(14, 8, 150), _bldg(14, 9, 150)], 6, (), 1),
}

# Further dice seeds of the duels whose games end early on the merged Java's
# dice (a head shot in round 2; re-collection of 2026-12-16), so that the
# stored set still exercises what ``tests/test_buildings_fire.py``
# ``test_the_duels_cover_the_rules`` asks for; each stored as ``name/seed``.
BUILDING_FIRE_SEEDS: dict[str, tuple[int, ...]] = {
    "inside_prone": (2,), "inside_basement": (2,), "inside_short": (2, 3, 4, 5, 6)}


def duel_keys() -> list[tuple[str, str, int | None]]:
    """(fixture key, duel, seed) of every stored B4 duel: the duel at its own
    seed (key = name, seed None), then ``BUILDING_FIRE_SEEDS``."""
    out = [(n, n, None) for n in BUILDING_FIRE_FIXTURES]
    out += [(f"{n}/{s}", n, s) for n, seeds in BUILDING_FIRE_SEEDS.items() for s in seeds]
    return out


# Kept apart from the B4 fixture (``tests/data/building_same_attack_states.json.gz``,
# ``building_fire_states.py collect-same``): a floor apart inside one building
# (review of the buildings merge, F2): Compute.effectiveDistance adds the
# elevation difference to the range (Compute.java:2068-2073) -- the Hunchback's
# small laser two floors up at the hex next door is at long range.
SAME_BUILDING_FIRE_FIXTURES = {
    "same_building_floors": (TBT, _seat(14, 8), HBK, _seat(14, 9, elevation=2),
                             [_bldg(14, 8, 150), _bldg(14, 9, 150)], 6, (), 1),
}


# The cover rules of the upstream merge (T-210, tests/test_val_building_cover.py,
# live): short-building cover needs the target's top at roof level
# (WeaponAttackAction.java:796-817) and is not added on top of the line's
# (ComputeToHit.java:694-709). City (Downtown): the building hex (6, 11),
# height 2, with the street hex (7, 11) beside it; the building hex (12, 4),
# height 1, with the street hex (12, 2) two hexes north and the height-1
# building hex (12, 3) between them.
COVER_FIRE_FIXTURES = {
    # one floor below the roof of a 2-storey building: cover (new)
    "upper_floor": (TBT, _seat(6, 11, elevation=1, facing=2), HBK, _seat(7, 11, facing=5),
                    [_bldg(6, 11, 150)], 6, (), 1),
    # the ground floor of the same building: no cover (the old rule gave it)
    "ground_floor_two_storey": (TBT, _seat(6, 11, facing=2), HBK, _seat(7, 11, facing=5),
                                [_bldg(6, 11, 150)], 6, (), 1),
    # a level-1 building's ground floor behind a level-1 building hex: the
    # line's cover and the building's, +1 once
    "line_and_short": (TBT, _seat(12, 4, facing=0), HBK, _seat(12, 2, facing=3),
                       [_bldg(12, 4, 150)], 6, (), 1),
}


def collect_building_fire_trace(megamek_dir: str, port: int, name: str, seed: int | None = None):
    """One duel of ``BUILDING_FIRE_FIXTURES`` / ``SAME_BUILDING_FIRE_FIXTURES`` /
    ``COVER_FIRE_FIXTURES`` (both hold and fire)."""
    from tests.sim_validation.dual_collector import collect_dual_game_trace, make_hold_action
    rl, rl_seat, opp, opp_seat, bldgs, rounds, prone, fseed = (
        BUILDING_FIRE_FIXTURES.get(name) or SAME_BUILDING_FIRE_FIXTURES.get(name)
        or COVER_FIRE_FIXTURES[name])
    ents = [dict(owner=0, **rl_seat), dict(owner=1, **opp_seat)]
    return collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=rounds,
        rl_unit=rl, opponent_unit=opp, board=DOWNTOWN,
        rl_fixed_coords=(8, 1), opponent_fixed_coords=(8, 16),
        firing_strategy="princess", rng_seed=fseed if seed is None else seed,
        initial_state={"entities": ents, "buildings": bldgs},
        action_fn=make_hold_action(stay_prone=prone))


# ---------------------------------------------------------------------------
# Princess's attack on the building of a unit inside it (real Princess)
# ---------------------------------------------------------------------------

HBK_, PRETA, JR7D, UM = HBK, "Preta C-PRT-O Invictus", "Jenner JR7-D", "UrbanMech UM-R60"

# name -> (RL unit, its seat (x, y, elevation, prone), Princess's unit, her seat
# (x, y, facing), the RL hex's CF, its basement, rounds). Seed = index + 1.
BUILDING_ATTACK_CASES = {
    "hbk_kicks_treb": (TBT, (10, 5, 0, True), HBK, (10, 6, 0), 60, "NONE", 6),
    "treb_kicks_locust": (LCT, (10, 5, 0, True), TBT, (10, 6, 0), 40, "NONE", 6),
    "hbk_kicks_standing": (TBT, (10, 5, 0, False), HBK, (10, 6, 0), 60, "NONE", 6),
    "preta_kicks_low_cf": (HBK, (10, 5, 0, True), PRETA, (10, 6, 0), 12, "NONE", 6),
    "jenner_short_bldg": (LCT, (4, 8, 0, True), JR7D, (4, 9, 0), 60, "NONE", 6),
    "urbie_basement": (TBT, (10, 5, -1, True), UM, (10, 6, 0), 60, "ONE_DEEP_NORMAL", 6),
    "hbk_hardened": (TBT, (14, 8, 0, True), HBK, (15, 8, 4), 150, "NONE", 6),
    "treb_hardened": (HBK, (14, 8, 0, True), TBT, (15, 8, 4), 120, "NONE", 6),
}


def collect_building_attack(megamek_dir: str, port: int, name: str):
    """One real-Princess game of ``BUILDING_ATTACK_CASES`` with the bridge's
    ``rl.debug.melee`` dump on (Princess's ``getBestPhysicalAttack0`` inputs,
    to-hit numbers -- against the ``BuildingTarget`` of a unit inside -- and
    choice per call): (trace, dump records). The RL unit holds (its stay)."""
    import json
    import os
    import re
    from pathlib import Path
    from tests.sim_validation.collector import collect_game_trace
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    if "melee" not in names:
        os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + ["melee"])
    rl, rs, opp, os_, cf, bas, rounds = BUILDING_ATTACK_CASES[name]
    seed = list(BUILDING_ATTACK_CASES).index(name) + 1

    def stay(raw, legal):
        me = next((u for u in raw.get("units", []) if u["id"] == raw.get("active_entity_id")), None)
        for i, m in enumerate(legal):
            if me and (m["dest_x"], m["dest_y"]) == (me["x"], me["y"]) and m.get("mp_used", 0) == 0:
                return i
        return 0

    init = {"entities": [
        {"owner": 0, "x": rs[0], "y": rs[1], "facing": 3, "elevation": rs[2],
         "place_on_server": True, **({"prone": True} if rs[3] else {})},
        {"owner": 1, "x": os_[0], "y": os_[1], "facing": os_[2], "elevation": 0,
         "place_on_server": True}],
        "buildings": [{"x": rs[0], "y": rs[1], "cf": cf, "basement": bas}]}
    trace = collect_game_trace(megamek_dir, port, max_rounds=rounds, action_fn=stay, rl_unit=rl,
                               opponent_unit=opp, board=DOWNTOWN, rl_fixed_coords=(8, 1),
                               opponent_fixed_coords=(8, 16), firing_strategy="princess",
                               initial_state=init, rng_seed=seed)
    log = Path(megamek_dir) / f"rl_java_{port}.log"
    recs = [json.loads(m.group(1)) for line in open(log, errors="replace")
            if (m := re.search(r"\[rl-melee\] (\{.*\})\s*$", line))]
    return trace, recs


# ---------------------------------------------------------------------------
# Princess inside the same building as the RL unit (review of the buildings
# merge, findings F1 / F2)
# ---------------------------------------------------------------------------

# Group 20 of City (Downtown): hardened, height 6, hexes (14, 7) / (14, 8) /
# (14, 9) in one column. The RL unit holds (its stay) on (14, 9), Princess's
# unit -- every weapon destroyed, so her moves and her turn are about melee --
# starts on (14, 8) facing it. name -> (RL unit, its elevation, prone, Princess's
# unit, her elevation, basement of (14, 8), basement of (14, 9), rounds,
# seeds). What each pins (``tests/test_buildings_same.py``):
#
# * ``same_level``: both on the ground floor -- her punches and kicks at the
#   ``BuildingTarget`` from inside, ``eff_dist`` 1, the kick she picks.
# * ``same_level_basement``: both in basements -- her kick at the building is
#   impossible (her base below the building's), so she scores the punches and
#   both punches: the right arm's to-hit against the *unit* (``odds_a``,
#   PhysicalCalculator.java:485-486) with the "target in a building hex" +1
#   (PhysicalAttackAction.java:171, 205; Compute.java:3135-3138) in her score.
# * ``floor_above`` / ``basement_below``: the RL unit one level above / below
#   her, so ``Compute.effectiveDistance`` is 2 (Compute.java:2068-2073) and she
#   skips the target (PhysicalCalculator.java:288): no dump record, no attack.
SAME_BUILDING_HEXES = ((14, 9), (14, 8))           # RL, Princess
SAME_BUILDING_ATTACK_CASES = {
    "same_level": (TBT, 0, False, HBK, 0, "NONE", "NONE", 6, (1, 2)),
    "same_level_basement": (TBT, -1, False, HBK, -1, "ONE_DEEP_NORMAL", "ONE_DEEP_NORMAL", 6,
                            (3, 4)),
    "same_level_preta": (HBK, 0, False, PRETA, 0, "NONE", "NONE", 6, (5,)),
    "floor_above": (TBT, 1, False, HBK, 0, "NONE", "NONE", 6, (6, 7)),
    "basement_below": (TBT, -1, False, HBK, 0, "NONE", "ONE_DEEP_NORMAL", 6, (8, 9)),
}


def collect_same_building_attack(megamek_dir: str, port: int, name: str, seed: int):
    """One real-Princess game of ``SAME_BUILDING_ATTACK_CASES`` with the
    ``rl.debug.melee`` dump on: (trace, dump records). Princess's weapons are
    destroyed (``weapons_destroyed``), the RL unit holds and does not fire."""
    import json
    import os
    import re
    from pathlib import Path
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    from tests.sim_validation.collector import collect_game_trace
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    if "melee" not in names:
        os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + ["melee"])
    rl, r_el, r_prone, opp, o_el, o_bas, r_bas, rounds, _ = SAME_BUILDING_ATTACK_CASES[name]
    (rx, ry), (ox, oy) = SAME_BUILDING_HEXES
    tmpl = UNIT_TEMPLATES[opp]

    def stay(raw, legal):
        me = next((u for u in raw.get("units", []) if u["id"] == raw.get("active_entity_id")), None)
        for i, m in enumerate(legal):
            if me and (m["dest_x"], m["dest_y"]) == (me["x"], me["y"]) and m.get("mp_used", 0) == 0:
                return i
        return 0

    init = {"entities": [
        {"owner": 0, "x": rx, "y": ry, "facing": 0, "elevation": r_el,
         "place_on_server": True, **({"prone": True} if r_prone else {})},
        {"owner": 1, "x": ox, "y": oy, "facing": 3, "elevation": o_el,
         "place_on_server": True,
         "weapons_destroyed": list(range(len(tmpl.weapons) + tmpl.has_ams))}],
        "buildings": [{"x": rx, "y": ry, "cf": 150, "basement": r_bas},
                      {"x": ox, "y": oy, "cf": 150, "basement": o_bas}]}
    log = Path(megamek_dir) / f"rl_java_{port}.log"
    trace = collect_game_trace(megamek_dir, port, max_rounds=rounds, action_fn=stay, rl_unit=rl,
                               opponent_unit=opp, board=DOWNTOWN, rl_fixed_coords=(8, 1),
                               opponent_fixed_coords=(8, 16), firing_strategy="none",
                               initial_state=init, rng_seed=seed)
    recs = [json.loads(m.group(1)) for line in open(log, errors="replace")
            if (m := re.search(r"\[rl-melee\] (\{.*\})\s*$", line))]
    return trace, recs


# ---------------------------------------------------------------------------
# Fixture (tests/data/building_fire_states.json.gz)
# ---------------------------------------------------------------------------

_DROP_KEYS = ("board", "pre_filter_legal_moves")


def slim_obs(o: dict) -> dict:
    out = {k: v for k, v in o.items() if k not in _DROP_KEYS}
    b = o.get("board") or {}
    out["board"] = {"buildings": b.get("buildings") or [], "rubble": b.get("rubble") or []}
    if "legal_moves" in out:
        out["legal_moves"] = [{k: m.get(k) for k in ("dest_x", "dest_y", "facing", "mp_used",
                                                      "prone", "jumping", "move_type",
                                                      "movement_type", "hexes_moved")}
                              for m in out["legal_moves"]]
    return out


class _Step:
    __slots__ = ("step_idx", "raw_obs", "action_taken", "active_entity_id")

    def __init__(self, d: dict) -> None:
        self.step_idx = d["i"]
        self.raw_obs = d["obs"]
        self.action_taken = d["a"]
        self.active_entity_id = d.get("e")


class FixtureTrace:
    """A stored trace with the attributes ``validate_fire_exchange_trace`` reads."""

    def __init__(self, d: dict) -> None:
        self.steps = [_Step(s) for s in d["steps"]]


def slim_trace(trace) -> dict:
    return {"steps": [{"i": s.step_idx, "obs": slim_obs(s.raw_obs), "a": s.action_taken,
                       "e": getattr(s, "active_entity_id", None)} for s in trace.steps]}
