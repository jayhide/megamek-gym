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
  them, Java's hits from above (a standing attacker at a target at elevation 0).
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
}


def collect_building_fire_trace(megamek_dir: str, port: int, name: str, seed: int | None = None):
    """One duel of ``BUILDING_FIRE_FIXTURES`` (both hold and fire)."""
    from tests.sim_validation.dual_collector import collect_dual_game_trace, make_hold_action
    rl, rl_seat, opp, opp_seat, bldgs, rounds, prone, fseed = BUILDING_FIRE_FIXTURES[name]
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
