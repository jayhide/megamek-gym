"""Hull breach on Java's dice: falls and water entries of stored Java games
replayed through the sim's fall / exposure / damage code.

Java side: the full observations of the hull-breach collections
(``runs/java_corpus/4df46c5cb8/raw``, megamek ``rl-building-fields``): dual-bot
games whose roll log carries, with one sequence number (``seq``) over all
record kinds, every piloting roll, hit-location roll, breach roll
(``breaches`` ``kind: roll``), breach (``kind: breach``, cause ``damage`` /
``exposure``), critical roll and pilot roll.

An **episode** is what one unit's records between two observations say
happened to it, when that is a sequence of the events the sim has a rule for
and nothing else touched the unit (``extract_episodes``; everything left out
is counted by reason):

* ``entering Depth N Water`` passed: the step's exposure (legs WET in depth 1,
  everything in depth 2+; a location without armor is breached, no dice);
* ``entering Depth N Water`` / ``getting up`` failed: a fall into the water
  (surface damage, every location WET, water damage in 5-point groups, each
  group's breach roll before its critical roll, then the exposure of the hex,
  then the pilot's roll);
* ``getting up`` passed: the unit stands (the legs stay WET in depth 1);
* the piloting rolls a breached leg queued (``hip actuator hit`` /
  ``leg/foot actuator hit``), resolved when the movement phase ends, and the
  fall of a failed one.

Sim side (``replay_episode``): the unit is rebuilt from the observation
before, with Java's location statuses, and the sim's own functions run
(``PsrMixin._apply_fall``, ``breach.set_locations_exposure``,
``PsrMixin._resolve_pending_psrs``) on dice that come from Java's records **in
``seq`` order**: every sim roll must be the next record of the right kind
(hit location, breach roll, critical, pilot) and location, every breach the
sim makes must be Java's next ``breach`` record, and every record must be used
up.  A breach roll the sim makes that Java did not, one it misses, a roll in
another place among the hit's rolls, a breach without Java's or Java's
without the sim's: each is an error.  Then the unit is compared with Java's
next observation: armor and structure per location, location statuses,
breached / destroyed weapons and bins, breached and destroyed sinks, heat
capacity, jump jets, leg / arm actuator and engine / gyro slot counts, walk /
run MP, the crippled flag, prone, destroyed, pilot hits.

Not replayed (counted in the fixture's meta): a unit that weapon fire hit in
the same log (its state at the fall is not in the record), skids and jumps
(the damage of the skid's hexes, the landing hex), falls with an ammunition
explosion, an unconscious pilot.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from contextlib import contextmanager

from megamek_gym.sim import breach as breach_rules
from megamek_gym.sim import crew as crew_rules
from megamek_gym.sim import firing, game_psr
from megamek_gym.sim.game import Game
from megamek_gym.sim.game_psr import assemble_pending_psrs
from megamek_gym.sim.movement import water_psr_modifier
from megamek_gym.sim.unit import AUTOMATIC_FAIL, LOC_NAMES, Location
from tests.sim_validation.reconstruct import reconstruct_unit
from tests.sim_validation.test_unit_template import _java_slot_label, _sim_slot_label

KINDS = ("psrs", "hit_locations", "breaches", "crits", "crew_rolls", "crew_damage")
_DEPTH = re.compile(r"entering Depth (\d+) Water")
_ACTUATOR = ("hip actuator hit", "leg/foot actuator hit")
_UNIT_KEYS = ("id", "owner", "chassis", "model", "x", "y", "facing", "elevation", "prone", "heat",
              "shutdown", "destroyed", "mp_walk", "mp_run", "mp_jump", "crippled",
              "crew_unconscious", "delta_distance", "mp_used", "in_building")
_SIDE_OFFSET = {"front": 0, "right": 1, "rear": 3, "left": 4}
_SYSTEM = {"Life Support", "Sensors", "Engine", "Hip", "Upper Leg", "Lower Leg", "Foot",
           "Shoulder", "Upper Arm", "Lower Arm", "Hand"}


# ---------------------------------------------------------------------------
# Extraction (raw Java observations -> episodes)
# ---------------------------------------------------------------------------

def trim_unit(u: dict) -> dict:
    out = {k: u[k] for k in _UNIT_KEYS if k in u}
    out["armor"] = u["armor"]
    out["weapons"] = [{k: w[k] for k in ("name", "location", "destroyed", "breached") if k in w}
                      for w in u["weapons"]]
    out["ammo"] = [{k: a[k] for k in ("shots_remaining", "destroyed", "breached") if k in a}
                   for a in u.get("ammo", [])]
    cs = dict(u.get("crit_state") or {})
    slots = cs.pop("crit_slots", None) or {}
    cs["crit_slots"] = {loc: [{k: s[k] for k in ("type", "name", "hittable", "breached") if k in s}
                              for s in v] for loc, v in slots.items()}
    out["crit_state"] = cs
    return out


def unit_records(roll_log: dict, eid: int) -> list[list]:
    recs = []
    for kind in KINDS:
        for r in roll_log.get(kind) or []:
            if r.get("entity_id") == eid:
                recs.append((r.get("seq", -1), kind, {k: v for k, v in r.items()
                                                      if k not in ("seq", "modifiers")}))
    recs.sort(key=lambda t: t[0])
    return [[kind, r] for _seq, kind, r in recs]


def _why_not(log: dict, eid: int, recs: list[list]) -> str | None:
    """Why a unit's records of one log are not an episode (None: they are)."""
    if any(a.get("target_id") == eid and a.get("hit") for a in log.get("weapon_attacks") or []):
        return "weapon fire hit the unit in the same log"
    if any(p.get("target_id") == eid or p.get("attacker_id") == eid
           for p in log.get("physical_attacks") or []):
        return "physical attack in the same log"
    if any(h.get("entity_id") == eid and h.get("ammo_exploded") for h in log.get("heat_checks") or []):
        return "ammunition explosion in the heat phase"
    for kind, r in recs:
        if kind == "psrs":
            t = r["trigger"]
            if not (_DEPTH.fullmatch(t) or t == "getting up" or t in _ACTUATOR):
                return f"trigger: {t.split(';')[0][:32]}"
        elif kind == "crits" and any("Ammo" in n for n in r["crits_applied"]):
            return "ammunition explosion in a fall"
        elif kind == "crew_rolls" and r["kind"] not in ("fall_avoid", "consciousness"):
            return f"pilot roll: {r['kind']}"
        elif kind == "crew_damage" and r["source"] not in ("fall", "head"):
            return f"pilot damage: {r['source']}"
    return None


def extract_episodes(game: dict, rel: str) -> tuple[list[dict], Counter]:
    """(episodes, skipped by reason) of one raw corpus game."""
    obs = game["obs"]
    episodes: list[dict] = []
    skipped: Counter = Counter()
    last: dict[int, dict] = {}          # eid -> the episode of the previous log, if any
    for i in range(1, len(obs)):
        log = obs[i].get("roll_log") or {}
        before = {u["id"]: u for u in obs[i - 1].get("units", [])}
        after = {u["id"]: u for u in obs[i].get("units", [])}
        now: dict[int, dict] = {}
        for eid in sorted(before):
            recs = unit_records(log, eid)
            if not any(k in ("psrs", "breaches") for k, _ in recs):
                if recs:
                    skipped["no piloting roll and no breach record"] += 1
                continue
            why = _why_not(log, eid, recs)
            start, end = before[eid], after.get(eid)
            if why is None and (end is None or start.get("crit_state") is None
                                or start.get("destroyed")):
                why = "unit not in both observations"
            if why is None and start.get("crew_unconscious"):
                why = "pilot unconscious"
            if why is None and (start.get("in_building") or end.get("in_building")):
                why = "unit inside a building"
            first = next(r for k, r in recs if k in ("psrs", "breaches"))
            queued = recs[0][0] == "psrs" and first.get("trigger") in _ACTUATOR
            if why is None and queued:
                # the rolls a leg breach of the previous log queued: one
                # episode with it (start: the observation before that log)
                prev = last.get(eid)
                if prev is None or not prev.get("_leg_breach"):
                    why = "actuator trigger not queued by a replayed breach"
                else:
                    prev["recs"] += [["end_of_movement", {}]] + recs
                    prev["end"] = trim_unit(end)
                    prev["i"] = i
                    prev["applied"] = True
                    prev.pop("_leg_breach")
                    continue
            if why is not None:
                skipped[why] += 1
                continue
            # the rolls of a leg breached in this log's own move: the
            # movement phase ended in the same log
            k = next((n for n, (kd, r) in enumerate(recs)
                      if kd == "psrs" and r["trigger"] in _ACTUATOR), None)
            if k is not None:
                recs = recs[:k] + [["end_of_movement", {}]] + recs[k:]
            # Java turns "hit" slots into "destroyed" ones (Entity.applyDamage)
            # when a phase ends and before a unit's continued turn after a
            # fall (MovePathHandler.java:1084-1096): by the next observation
            # if that is a new round or the same unit's turn again
            applied = (obs[i].get("round") != obs[i - 1].get("round")
                       or obs[i].get("active_entity_id") == eid or k is not None)
            ep = {"g": rel, "i": i, "board": game["meta"]["board"], "eid": eid,
                  "start": trim_unit(start), "recs": recs, "end": trim_unit(end),
                  "applied": bool(applied)}
            if (any(k == "breaches" and r["kind"] == "breach" and r["location"] in ("RL", "LL")
                    for k, r in recs) and not end.get("prone")):
                ep["_leg_breach"] = True
            episodes.append(ep)
            now[eid] = ep
        last = now
    for ep in episodes:
        ep.pop("_leg_breach", None)
    return episodes, skipped


# ---------------------------------------------------------------------------
# Java's records as the sim's dice
# ---------------------------------------------------------------------------

class _Stream:
    """One unit's records in ``seq`` order."""

    def __init__(self, recs: list, errors: list[str], where: str) -> None:
        self.q = deque((k, r) for k, r in recs)
        self.errors, self.where = errors, where
        self.used = Counter()

    def peek(self):
        return self.q[0] if self.q else (None, None)

    def take(self, kind: str, sub: str | None = None, what: str = ""):
        """The next record, which must be of *kind* (and ``kind`` field *sub*)."""
        k, r = self.peek()
        if k != kind or (sub is not None and r.get("kind") != sub):
            self.errors.append(f"{self.where}: the sim {what or 'needs a ' + kind + ' record'} where "
                               f"Java's next record is {k} {r}")
            return None
        self.q.popleft()
        self.used[kind if sub is None else f"{kind}:{sub}"] += 1
        return r


class _Dice:
    """``Game.rng`` that only returns Java's dice."""

    def __init__(self, stream: _Stream) -> None:
        self.q: deque[int] = deque()
        self.stream = stream
        self.fall_offset: int | None = None

    def push2d6(self, total: int) -> None:
        total = max(2, min(12, total))
        a = min(6, total - 1)
        self.q.extend((a, total - a))

    def randint(self, a: int, b: int) -> int:
        if (a, b) == (0, 5):
            # the fall's direction die
            if self.fall_offset is None:
                self.stream.errors.append(f"{self.stream.where}: a fall Java has no record of")
                return 0
            off, self.fall_offset = self.fall_offset, None
            return off
        assert (a, b) == (1, 6), (a, b)
        if not self.q:
            # a roll outside the wrapped rolls: a piloting roll or a pilot's
            # roll (avoid damage, consciousness); Java's next record says which
            k, r = self.stream.peek()
            if k not in ("psrs", "crew_rolls") or r.get("roll", -1) < 2:
                self.stream.errors.append(
                    f"{self.stream.where}: the sim rolls 2d6 where Java's next record is {k} {r}")
                self.q.extend((1, 1))
            else:
                self.stream.q.popleft()
                self.stream.used[k] += 1
                self.push2d6(r["roll"])
        return self.q.popleft()

    def choice(self, seq):
        self.stream.errors.append(f"{self.stream.where}: unexpected rng.choice({len(seq)} items)")
        return seq[0]


@contextmanager
def _java_dice(stream: _Stream, dice: _Dice, names: set):
    errors, where = stream.errors, stream.where
    o_loc = game_psr.roll_hit_location
    o_check, o_apply = firing._check_critical, firing._apply_critical
    o_bcheck, o_bloc = firing.breach_check, breach_rules.breach_location
    o_crew, o_fcrew = crew_rules.damage_crew, firing.damage_crew
    o_avoid = game_psr.pilot_avoid_fall_damage
    state = {"crit": deque(), "rec": None}

    def roll_hit_location(side, rng=None):
        rec = stream.take("hit_locations", what="rolls a hit location")
        if rec is None:
            dice.push2d6(7)
            return o_loc(side, dice)
        dice.push2d6(rec["roll"])
        loc, tac = o_loc(side, dice)
        if (rec["table"], rec["side"], rec["location"]) != ("normal", side, LOC_NAMES[loc]):
            errors.append(f"{where}: hit location roll {rec['roll']} on the {side} table gives "
                          f"{LOC_NAMES[loc]}, Java {rec['location']} ({rec['side']} / {rec['table']})")
        return loc, tac

    def breach_check(unit, loc, rng=None, from_damage=False):
        rolls = (from_damage and unit.loc_status[loc] > 0 and breach_rules._armored(unit, Location(loc)))
        rec = None
        if rolls:
            rec = stream.take("breaches", "roll", what=f"rolls for a breach of {LOC_NAMES[loc]}")
            if rec is not None and (rec["location"], rec["target"], rec["exposure"]) != (
                    LOC_NAMES[loc], breach_rules.BREACH_TARGET, breach_rules.WET):
                errors.append(f"{where}: breach roll: sim {LOC_NAMES[loc]} target "
                              f"{breach_rules.BREACH_TARGET}, Java {rec}")
            dice.push2d6(rec["roll"] if rec is not None else 2)
        out = o_bcheck(unit, loc, dice, from_damage)
        if rec is not None and bool(rec["breached"]) != bool(out):
            errors.append(f"{where}: breach roll {rec['roll']} on {LOC_NAMES[loc]}: sim "
                          f"{'breached' if out else 'held'}, Java {rec}")
        return out

    def breach_location(unit, loc, cause):
        if not (unit.loc_destroyed[loc] or unit.loc_status[loc] < 0):
            rec = stream.take("breaches", "breach", what=f"breaches {LOC_NAMES[loc]} ({cause})")
            if rec is not None and (rec["location"], rec["cause"]) != (LOC_NAMES[loc], cause):
                errors.append(f"{where}: breach: sim {LOC_NAMES[loc]} by {cause}, Java {rec}")
        return o_bloc(unit, loc, cause)

    def check_critical(target, loc, rng=None, board=None):
        rec = stream.take("crits", what=f"rolls for a critical hit on {LOC_NAMES[loc]}")
        if rec is None:
            dice.push2d6(2)
            return o_check(target, loc, dice, board)
        blown = any(n.endswith("_blown_off") for n in rec["crits_applied"])
        want = loc if (rec["roll"] <= 7 or blown) else firing.critical_transfer_location(target, loc)
        if rec["location"] != LOC_NAMES[want]:
            errors.append(f"{where}: critical roll {rec['roll']}: sim on {LOC_NAMES[loc]} "
                          f"(hits in {LOC_NAMES[want]}), Java in {rec['location']}")
        state["crit"] = deque(n for n in rec["crits_applied"] if not n.endswith("_blown_off"))
        dice.push2d6(rec["roll"])
        o_check(target, loc, dice, board)
        if state["crit"]:
            errors.append(f"{where}: Java applied {list(state['crit'])} in {rec['location']} "
                          f"(roll {rec['roll']}) that the sim did not")
            state["crit"] = deque()

    def apply_critical(target, loc, rng=None, board=None):
        if not state["crit"]:
            return          # Java ran out of slots
        name = state["crit"].popleft()
        kind = ("system" if name in _SYSTEM or name.endswith("Gyro") or name.endswith("Cockpit")
                else "equipment")
        label = _java_slot_label({"type": kind, "name": name}, names)
        pool = firing.critical_pool(target, loc)
        matches = [e for e in pool if _pool_label(e, target.template) == label]
        # a slot of a breached location before a plain spent one of the same label
        matches.sort(key=lambda e: not (e[0] == "spent" and str(e[1]).startswith("breached:")))
        if not matches:
            errors.append(f"{where}: Java critical on {LOC_NAMES[loc]} {name!r} ({label}): "
                          f"no such slot in the sim's pool")
            return
        firing._apply_critical_choice(target, loc, *matches[0], dice, board)

    def damage_crew(target, damage, rng=None, source=""):
        k, r = stream.peek()
        if k == "crew_damage":
            stream.q.popleft()
            stream.used[k] += 1
            if r["hits"] != damage:
                errors.append(f"{where}: pilot damage: sim {damage} ({source}), Java {r}")
        elif not (target.crew_dead or target.crew_killed or target.crew_ejected):
            errors.append(f"{where}: the sim damages the pilot ({source}) where Java's next "
                          f"record is {k} {r}")
        return o_crew(target, damage, dice, source)

    def pilot_avoid(unit, avoid_target, fall_height, rng=None):
        k, r = stream.peek()
        if k != "crew_rolls" or r["kind"] != "fall_avoid":
            if avoid_target < AUTOMATIC_FAIL:
                errors.append(f"{where}: the pilot's roll to avoid fall damage where Java's "
                              f"next record is {k} {r}")
        elif avoid_target < AUTOMATIC_FAIL and r["target"] != avoid_target:
            errors.append(f"{where}: pilot's avoid target: sim {avoid_target}, Java {r['target']}")
        return o_avoid(unit, avoid_target, fall_height, dice)

    game_psr.roll_hit_location = roll_hit_location
    firing._check_critical, firing._apply_critical = check_critical, apply_critical
    firing.breach_check, breach_rules.breach_location = breach_check, breach_location
    crew_rules.damage_crew = firing.damage_crew = damage_crew
    game_psr.pilot_avoid_fall_damage = pilot_avoid
    try:
        yield
    finally:
        game_psr.roll_hit_location = o_loc
        firing._check_critical, firing._apply_critical = o_check, o_apply
        firing.breach_check, breach_rules.breach_location = o_bcheck, o_bloc
        crew_rules.damage_crew, firing.damage_crew = o_crew, o_fcrew
        game_psr.pilot_avoid_fall_damage = o_avoid


def _pool_label(entry, tmpl) -> str:
    label = _sim_slot_label(entry, tmpl)
    return label.split(":", 1)[1] if label.startswith("breached:") else label


def sync_slots(unit, java_unit: dict) -> None:
    """Give the rebuilt unit the hittable critical slots Java's record shows
    and the rebuilt state cannot: the unhit slots of an item an earlier
    critical hit destroyed (``Unit.spent_slots``, as ``fire_exchange.
    _sync_spent_slots``) and, in a breached location, every slot that is
    breached and still hittable (``breached:`` labels, as
    ``breach.breach_location`` leaves them)."""
    slots = (java_unit.get("crit_state") or {}).get("crit_slots") or {}
    names = {w["name"] for w in java_unit["weapons"]}
    for loc in Location:
        if unit.loc_destroyed[loc]:
            # what the sim's own destruction leaves (firing._destroy_location)
            unit.heat_sink_slots_remaining[loc] = 0
            unit.jump_jets_remaining[loc] = 0
            continue
        java = Counter(_java_slot_label(sl, names) for sl in slots.get(LOC_NAMES[loc], [])
                       if sl.get("hittable"))
        sim = Counter(_pool_label(e, unit.template) for e in firing.critical_pool(unit, loc))
        breached = unit.loc_breached(loc)
        if breached:
            # jets breached and not destroyed (the rebuilt unit took every jet
            # of the template for one)
            n = sum(1 for sl in slots.get(LOC_NAMES[loc], [])
                    if sl.get("name") == "Jump Jet" and sl.get("breached") and sl.get("hittable"))
            if LOC_NAMES[loc] in slots:
                unit.breached_jets.pop(loc, None)
                if n:
                    unit.breached_jets[loc] = n
        if not breached:
            # which sink / jet slots of the location an earlier critical hit
            # took (the rebuilt unit has the template's counts and the totals)
            for label, store in (("heat_sink", unit.heat_sink_slots_remaining),
                                 ("jump_jet", unit.jump_jets_remaining)):
                if loc in store and LOC_NAMES[loc] in slots:
                    store[loc] = min(store[loc], java[label])
            sim = Counter(_pool_label(e, unit.template) for e in firing.critical_pool(unit, loc))
        for label, n in java.items():
            if n <= sim[label]:
                continue
            plain = label.startswith(("weapon:", "equipment:")) or label == "heat_sink"
            if breached and not label.startswith(("weapon:", "equipment:")) and label != "ammo":
                unit.spent_slots.setdefault(loc, []).extend([f"breached:{label}"] * (n - sim[label]))
            elif plain:
                unit.spent_slots.setdefault(loc, []).extend([label] * (n - sim[label]))


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

_GAMES: dict[tuple, Game] = {}


def _game(board, name: str) -> Game:
    key = (id(board), name)
    if key not in _GAMES:
        _GAMES[key] = Game(rl_unit_name=name, opponent_unit_names=name, board=board)
    return _GAMES[key]


def _depth(board, u: dict) -> int:
    """Water the Java unit is in (0 on a bridge deck or a roof: elevation >= 0)."""
    if u.get("elevation", -1) >= 0:
        return 0
    return board.water_depth(u["x"], u["y"])


def entry_falls(ep: dict) -> list[int]:
    """Water depth of each failed water-entry roll of the episode, in order."""
    return [int(_DEPTH.fullmatch(r["trigger"]).group(1)) for k, r in ep["recs"]
            if k == "psrs" and not r["passed"] and _DEPTH.fullmatch(r["trigger"])]


def geometric(ep: dict, board) -> bool:
    """Whether the hex the unit left when it fell is in the record: one
    water-entry fall, first thing in the unit's move, on its first hex step
    (``delta_distance`` 1: the fall step's distance, MovePathHandler.java:
    2144), one hex from where the move began, the unit lying where it fell."""
    first = next((r for k, r in ep["recs"] if k == "psrs"), None)
    start, end = ep["start"], ep["end"]
    return (len(entry_falls(ep)) == 1 and first is not None and not first["passed"]
            and bool(_DEPTH.fullmatch(first["trigger"]))
            and sum(1 for k, _ in ep["recs"] if k == "psrs") == 1
            and not start.get("prone") and bool(end.get("prone"))
            and end.get("delta_distance") == 1
            and board.hex_distance(start["x"], start["y"], end["x"], end["y"]) == 1)


def replay(ep: dict, board) -> tuple[list[str], str]:
    """(errors, how the height of the episode's water-entry falls was had).

    ``moving_fall``: from the board, by the sim's rule (``PsrMixin.moving_fall``
    on the hex the move began in and the hex the unit lies in). ``java damage``:
    the hex left is not in the record; the height is the one of 0 .. depth + 2
    with which the replay has no error (the damage Java dealt fixes it: the
    episode pins the breach rolls and the state, not the height rule).
    ``none``: no such fall."""
    depths = entry_falls(ep)
    if not depths:
        return replay_episode(ep, board), "none"
    if geometric(ep, board):
        s, e = ep["start"], ep["end"]
        name = f"{s['chassis']} {s['model']}".strip()
        hex_, floor = _game(board, name).moving_fall((s["x"], s["y"]), (e["x"], e["y"]))
        errs = replay_episode(ep, board, [floor])
        if hex_ != (e["x"], e["y"]):
            errs.append(f"{ep['g']} obs {ep['i']}: the sim falls into {hex_}, Java's unit lies in "
                        f"({e['x']},{e['y']})")
        return errs, "moving_fall"
    import itertools
    best = None
    for floors in itertools.product(*[[d, 0, d + 1, d + 2] + list(range(1, d)) for d in depths]):
        errs = replay_episode(ep, board, list(floors))
        if not errs:
            return errs, "java damage"
        if best is None:
            best = errs
    return best, "java damage"


def replay_episode(ep: dict, board, floors: list[int] | None = None) -> list[str]:
    """Errors of one episode (empty: the sim did what Java did). *floors*:
    Java's fall height of each water-entry fall, in order (``replay``)."""
    floors = list(floors or [])
    errors: list[str] = []
    where = f"{ep['g']} obs {ep['i']} unit {ep['eid']}"
    start, end = ep["start"], ep["end"]
    name = f"{start['chassis']} {start['model']}".strip()
    unit = reconstruct_unit(start, name)
    unit._mp_walk_override = None
    # per leg actuator (reconstruct_unit keeps their sum only)
    cs = start["crit_state"]
    for i, key in enumerate(("right_leg", "left_leg")):
        unit.upper_leg_destroyed[i] = cs[key]["upper_leg_hits"] > 0
        unit.lower_leg_destroyed[i] = cs[key]["lower_leg_hits"] > 0
        unit.foot_destroyed[i] = cs[key]["foot_hits"] > 0
    sync_slots(unit, start)
    game = _game(board, name)
    stream = _Stream(ep["recs"], errors, where)
    dice = _Dice(stream)
    game.rng = dice
    depth = _depth(board, start)
    game._fall_water_depth = lambda x, y: depth          # the hex is known by its depth only
    names = {w["name"] for w in start["weapons"]}
    lost_before = list(unit.loc_destroyed)
    dhs = unit.template.dhs_slots
    sinks_before = {loc: unit.heat_sink_slots_remaining.get(loc, 0) // dhs
                    + unit.breached_sinks.get(loc, 0) for loc in Location}
    moving = True       # the unit's own move is under way (until end_of_movement)
    # the unit's facing is the record's while it has not turned: a prone unit
    # before its first get-up roll, any unit right after a fall
    facing_known = [bool(start.get("prone"))]
    pending: list[tuple] = []           # (location, slot label) hit by a critical in the episode

    def fall(rec, target, avoid=None, to_floor=None):
        # the direction die: exact for a fall in place; for a fall on entering
        # a hex the unit's facing at the step is not in the record, so the die
        # is the one that gives Java's hit-table side
        k, nxt = next(((k, r) for k, r in stream.q if k == "hit_locations"), (None, None))
        exact = (rec["fall_facing"] - unit.facing) % 6
        side = nxt["side"] if nxt else None
        if not facing_known[0]:
            dice.fall_offset = _SIDE_OFFSET.get(side, exact)
        else:
            dice.fall_offset = exact
            want = ("front", "right", "right", "rear", "left", "left")[exact]
            if side is not None and side != want:
                errors.append(f"{where}: fall facing {unit.facing} -> {rec['fall_facing']}: "
                              f"sim table {want}, Java {side}")
        game._apply_fall(unit, unit.x, unit.y, 0, 0, psr_target=target, avoid_target=avoid,
                         to_floor=to_floor)
        unit.facing = rec["fall_facing"]
        facing_known[0] = True

    try:
        with _java_dice(stream, dice, names):
            while stream.q:
                kind, rec = stream.peek()
                if kind == "end_of_movement":
                    stream.q.popleft()
                    # the unit's move is over (MovePathHandler.java:1076), then
                    # the phase's piloting rolls (TWPhaseEndManager.java:118-119)
                    breach_rules.set_locations_exposure(unit, depth)
                    moving = False
                    batch = list(unit.pending_psrs)
                    if batch and not unit.prone:
                        target, _avoid = assemble_pending_psrs(unit, batch)
                        k, r = stream.peek()
                        if k == "psrs" and target < AUTOMATIC_FAIL and r["target_number"] != target:
                            errors.append(f"{where}: end-of-movement piloting target: sim "
                                          f"{target} for {batch}, Java {r}")
                        if k == "psrs":
                            f = next((r2 for k2, r2 in stream.q if k2 == "psrs" and not r2["passed"]), None)
                            h = next((r2 for k2, r2 in stream.q if k2 == "hit_locations"), None)
                            if f is not None:
                                dice.fall_offset = _SIDE_OFFSET.get(
                                    h["side"] if h else None, (f["fall_facing"] - unit.facing) % 6)
                    falls = game._resolve_pending_psrs(unit)
                    if falls:
                        f = next(r2 for k2, r2 in ep["recs"] if k2 == "psrs"
                                 and r2.get("trigger") in _ACTUATOR and not r2["passed"])
                        unit.facing = f["fall_facing"]
                    continue
                if kind != "psrs":
                    errors.append(f"{where}: Java record the sim did not produce: {kind} {rec}")
                    stream.q.popleft()
                    continue
                stream.q.popleft()
                stream.used["psrs"] += 1
                trig = rec["trigger"]
                m = _DEPTH.fullmatch(trig)
                if m:
                    depth = int(m.group(1))
                    target = game.piloting_target(unit, water_psr_modifier(depth))
                    if target != rec["target_number"]:
                        errors.append(f"{where}: {trig}: sim target {target}, Java {rec['target_number']}")
                    facing_known[0] = False
                    if rec["passed"]:
                        breach_rules.set_locations_exposure(unit, depth, prone=False)
                    else:
                        fall(rec, rec["target_number"],
                             to_floor=floors.pop(0) if floors else depth)
                elif trig == "getting up":
                    unit.pending_psrs = []          # resetPSRs at the GET_UP step
                    target = game.piloting_target(unit)
                    if target != rec["target_number"]:
                        errors.append(f"{where}: getting up: sim target {target}, Java {rec['target_number']}")
                    if rec["passed"]:
                        unit.prone = False
                        facing_known[0] = False     # it may turn and walk on
                        breach_rules.set_locations_exposure(unit, depth)
                    else:
                        fall(rec, rec["target_number"])
                else:
                    errors.append(f"{where}: piloting roll {trig!r} outside the end of the movement phase")
            if moving:
                # the end of the unit's move (MovePathHandler.java:1076)
                breach_rules.set_locations_exposure(unit, _depth(board, end))
    finally:
        del game._fall_water_depth
    if dice.q:
        errors.append(f"{where}: {len(dice.q)} of Java's dice not used")
    for k, r in ep["recs"]:
        if k == "crits":
            pending += [(r["location"], n) for n in r["crits_applied"]]
    # ... and the sinks of a location the episode destroyed (hit with it)
    for loc in Location:
        if unit.loc_destroyed[loc] and not lost_before[loc]:
            pending += [(LOC_NAMES[loc], "Heat Sink")] * sinks_before[loc]
    errors += [f"{where}: {e}" for e in compare_end(
        unit, end, board, [] if ep.get("applied", True) else pending)]
    return errors


def compare_end(unit, java: dict, board, pending=()) -> list[str]:
    """The sim unit after the episode against Java's next observation.

    *pending*: (location, slot) of the critical hits of the episode when
    Java's observation was taken before ``Entity.applyDamage`` (the phase not
    over, no continued turn): those slots are "hit", not "destroyed" yet, so
    Java's destroyed-sink count, heat capacity, actuator counts
    (``getBadCriticalSlots``) and weapon flags do not show them, while the
    sim's state has them at once. The comparison leaves exactly those out."""
    out: list[str] = []
    hit_locs = {loc for loc, _n in pending}
    sinks_hit = Counter(loc for loc, n in pending if "Heat Sink" in n)

    def eq(what, sim, jv):
        if sim != jv:
            out.append(f"{what}: sim {sim}, Java {jv}")

    for a in java["armor"]:
        if a["location"] not in LOC_NAMES:
            continue
        loc = LOC_NAMES.index(a["location"])
        lost = a["internal"] <= 0
        eq(f"{a['location']} destroyed", bool(unit.loc_destroyed[loc]), lost)
        if lost:
            continue
        eq(f"{a['location']} armor", max(0, unit.armor[loc][0]), max(0, a["armor"]))
        if "rear_armor" in a:
            eq(f"{a['location']} rear armor", max(0, unit.armor[loc][1]), max(0, a["rear_armor"]))
        eq(f"{a['location']} structure", unit.armor[loc][2], a["internal"])
        eq(f"{a['location']} exposure", unit.loc_status[loc], a["exposure"])
    eq("destroyed", bool(unit.destroyed), bool(java["destroyed"]))
    if java["destroyed"]:
        return out
    eq("prone", bool(unit.prone), bool(java["prone"]))
    cs = java["crit_state"]
    # a sink hit and not yet destroyed: Java still counts it (as working, or
    # as breached in a breached location)
    n_hit = sum(sinks_hit.values())
    n_hit_breached = sum(n for loc, n in sinks_hit.items()
                         if unit.loc_breached(LOC_NAMES.index(loc)))
    eq("heat sinks breached", unit.heat_sinks_breached + n_hit_breached, cs["heat_sinks_breached"])
    eq("heat sinks destroyed", unit.heat_sinks_destroyed - n_hit, cs["heat_sinks_destroyed"])
    eq("heat capacity", unit.heat_capacity
       + (n_hit - n_hit_breached) * unit.template.heat_sink_capacity, cs["heat_capacity"])
    eq("jump jets breached", sum(unit.breached_jets.values()), cs["jump_jets_breached"])
    eq("engine hits", unit.engine_hits, cs["engine_hits"])
    eq("gyro hits", unit.gyro_hits, cs["gyro_hits"])
    eq("pilot hits", unit.pilot_hits, cs.get("pilot_hits", unit.pilot_hits))
    for i, key in enumerate(("right_leg", "left_leg")):
        leg = cs[key]
        if unit.loc_destroyed[(Location.RL, Location.LL)[i]] or ("RL", "LL")[i] in hit_locs:
            continue
        eq(f"{key} slots", (int(unit.hip_hits[i]), int(unit.upper_leg_destroyed[i]),
                            int(unit.lower_leg_destroyed[i]), int(unit.foot_destroyed[i])),
           (leg["hip_hits"], leg["upper_leg_hits"], leg["lower_leg_hits"], leg["foot_hits"]))
    for i, key in enumerate(("right_arm", "left_arm")):
        arm = cs[key]
        if unit.loc_destroyed[(Location.RA, Location.LA)[i]] or ("RA", "LA")[i] in hit_locs:
            continue
        t = unit.template
        eq(f"{key} slots", (int(unit.shoulder_destroyed[i]), int(unit.upper_arm_destroyed[i]),
                            int(unit.lower_arm_destroyed[i]) if t.has_lower_arm[i] else 0),
           (arm["shoulder_hits"], arm["upper_arm_hits"], arm["lower_arm_hits"]))
    java_w = [w for w in java["weapons"] if w["name"] != "Anti-Missile System"]
    by_key: dict[tuple, list] = {}
    for w in java_w:
        by_key.setdefault((w["name"], w["location"]), []).append(w)
    for i, w in enumerate(unit.template.weapons):
        jw = by_key[(w.name, int(w.location))].pop(0)
        eq(f"weapon {i} {w.name} breached", unit.weapon_breached(i), jw["breached"])
        if not unit.loc_destroyed[w.location] and LOC_NAMES[w.location] not in hit_locs:
            eq(f"weapon {i} {w.name} destroyed", bool(unit.weapon_destroyed[i]), jw["destroyed"])
    for i, ja in enumerate(java["ammo"][:len(unit.ammo_remaining)]):
        eq(f"bin {i} breached", unit.bin_breached(i), ja["breached"])
    # shots fired between the two observations are not the episode's
    for i, ja in enumerate(java["ammo"][:len(unit.ammo_remaining)]):
        if not ja["destroyed"]:
            unit.ammo_remaining[i] = ja["shots_remaining"]
    heat = java.get("heat", 0)
    unit.heat = heat
    unit.x, unit.y = java["x"], java["y"]
    eq("walk MP", unit.walk_mp, java["mp_walk"])
    eq("run MP", unit.run_mp, java["mp_run"])
    # ObservationBuilder writes getJumpMP() (STANDARD: no deduction for the
    # water the unit stands in)
    eq("jump MP", unit.jump_mp, java["mp_jump"])
    eq("crippled", unit.is_crippled(), java["crippled"])
    return out
