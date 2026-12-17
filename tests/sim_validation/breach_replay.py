"""Hull breach on Java's dice: falls and water entries of stored Java games
replayed through the sim's fall / exposure / damage code.

Java side: the full observations of the hull-breach collections
(``runs/java_corpus/6463b6e96d/raw``, megamek ``6463b6e96d``): dual-bot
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
the same log (its state at the fall is not in the record), skids (the damage
of the skid's hexes), falls with an ammunition explosion, an unconscious
pilot.

Second replay (``replay_move``): the unit's move itself, as Java's records
identify it (``own_move``), through ``Game._execute_move`` and
``Game._resolve_movement_end`` — the sim's own order of rolls, fall heights,
exposure per step, a jump's dry locations and landing rolls, movement type.
It also takes the episodes with a roll ``replay_episode`` has no rule for
(``MOVE_ONLY_TRIGGERS``: a jump's landing with a damaged leg or gyro).
"""

from __future__ import annotations

import re
from collections import Counter, deque
from contextlib import contextmanager

from megamek_gym.sim import breach as breach_rules
from megamek_gym.sim import crew as crew_rules
from megamek_gym.sim import firing, game_movement, game_psr
from megamek_gym.sim.game import Game
from megamek_gym.sim.game_psr import assemble_pending_psrs
from megamek_gym.sim.movement import jump_water_psr_modifier, water_psr_modifier
from megamek_gym.sim.unit import AUTOMATIC_FAIL, LOC_NAMES, Location
from tests.sim_validation.reconstruct import SKID_KINDS, compared_armor, reconstruct_unit
from tests.sim_validation.test_unit_template import _java_slot_label, _sim_slot_label

KINDS = ("psrs", "hit_locations", "breaches", "crits", "crew_rolls", "crew_damage")
_DEPTH = re.compile(r"entering Depth (\d+) Water")
#: the merged Java's jump landing in water (Entity.checkWaterMove with
#: MOVE_JUMP, Entity.java:9672-9678; T-211): its own trigger, a flat 0
_JUMP_DEPTH = re.compile(r"jumping into depth (\d+) water")


def water_trigger(t: str) -> tuple[int, int] | None:
    """(depth, the roll's modifier) of a water-entry trigger -- a step into
    water (the walking table) or a jump's landing in it (0) --, None for any
    other trigger."""
    m = _DEPTH.fullmatch(t)
    if m:
        return int(m.group(1)), water_psr_modifier(int(m.group(1)))
    m = _JUMP_DEPTH.fullmatch(t)
    if m:
        return int(m.group(1)), jump_water_psr_modifier(int(m.group(1)))
    return None


_ACTUATOR = ("hip actuator hit", "leg/foot actuator hit")
#: Entity.checkLandingWithDamage (Entity.java:9363; "landing with damaged leg actuator or gyro"
#: on the pre-merge Java)
LANDING_TRIGGER = "landing with damaged leg or gyro"
#: Entity.checkRunningWithDamage (Entity.java:8187)
RUN_TRIGGER = "running with damaged hip actuator or gyro"
#: Skip bucket of the logs with that roll in which the game ended
#: (``extract_episodes``)
RUN_GAME_END = "trigger: running with damaged hip actuato: the game ended in the log"
#: Triggers only the move replay (``replay_move``) takes: an episode with one
#: is kept when the unit's move is in the record (``own_move``).
MOVE_ONLY_TRIGGERS: tuple = (LANDING_TRIGGER, RUN_TRIGGER)
_SIDES = ("front", "right", "right", "rear", "left", "left")
#: Whether the move replay sets aside the movement type of a failed get-up
#: (``replay_move``): True while ``MovementPhaseMixin._stand_up`` reads it off
#: the MP after the fall (branch ``hull-breach``; corrected here).
GET_UP_TYPE_RESIDUAL = False
_MOVED = {"MOVE_NONE": "none", "MOVE_WALK": "walk", "MOVE_RUN": "run", "MOVE_JUMP": "jump",
          "MOVE_SPRINT": "sprint", "MOVE_SKID": "skid"}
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
    mine = [p for p in log.get("physical_attacks") or []
            if p.get("target_id") == eid or p.get("attacker_id") == eid]
    if any(p.get("attack_type") not in SKID_KINDS for p in mine):
        return "physical attack in the same log"
    if mine:
        # megamek rl-skid-charge-log: an avoid roll or a charge, a displacement
        return "skid into a unit in the same log"
    if any(h.get("entity_id") == eid and h.get("ammo_exploded") for h in log.get("heat_checks") or []):
        return "ammunition explosion in the heat phase"
    for kind, r in recs:
        if kind == "psrs":
            t = r["trigger"]
            if not (water_trigger(t) or t == "getting up" or t in _ACTUATOR
                    or t in MOVE_ONLY_TRIGGERS):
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
                if (end is None and "final_units" in obs[i]
                        and any(k == "psrs" and r["trigger"] == RUN_TRIGGER for k, r in recs)):
                    # the game ended in this log (the units only in
                    # ``final_units``, after the end of the game): 3 logs with
                    # the roll for running with damage, by the other unit's
                    # destruction, the round cap, and once by this unit's own
                    # (topup/bf2_treb_urbie_s5_4, observation 15: water entry,
                    # a leg breach, a failed run roll, a fall that breaches
                    # every torso)
                    why = RUN_GAME_END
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
            if end.get("prone"):
                ep["next_turn"] = further_turn(obs, i, eid)
            move, why_no_move = own_move(obs, i, eid, recs, start, end)
            if move is not None:
                ep["move"] = move
            else:
                ep["no_move"] = why_no_move
            t = next((r["trigger"] for kd, r in recs
                      if kd == "psrs" and r["trigger"] in MOVE_ONLY_TRIGGERS), None)
            if t is not None:
                if move is None:
                    skipped[f"trigger: {t[:32]}: {why_no_move}"] += 1
                    continue
                ep["move_only"] = True
            if (any(k == "breaches" and r["kind"] == "breach" and r["location"] in ("RL", "LL")
                    for k, r in recs) and not end.get("prone")):
                ep["_leg_breach"] = True
            episodes.append(ep)
            now[eid] = ep
        last = now
    for ep in episodes:
        ep.pop("_leg_breach", None)
    return episodes, skipped


_WATER_START = "run-prohibited(water-start)"


def further_turn(obs: list, i: int, eid: int) -> dict | None:
    """What Java offered a unit that ends the log ``obs[i]`` prone: None when
    the next decision is not its own further movement turn of the round
    (a continued turn after a fall, MovePathHandler.java:1084-1094); else
    whether the turn's legal list has a move that stands up
    (``get_up_offered``) and how many of the turn's paths Java's legality
    filter dropped as run-prohibited by a start in water (``water_start``:
    MoveStep.java:1023-1041, ``pre_filter_legal_moves`` reason
    ``run-prohibited(water-start)``)."""
    nxt = obs[i]
    if (nxt.get("phase") != "MOVEMENT" or nxt.get("active_entity_id") != eid
            or nxt.get("round") != obs[i - 1].get("round") or not nxt.get("legal_moves")):
        return None
    return {"get_up_offered": any(not m["prone"] for m in nxt["legal_moves"]),
            "water_start": sum(p["filter_status"] != "legal" and _WATER_START in p["illegal_reason"]
                               for p in nxt.get("pre_filter_legal_moves") or [])}


def _firing_record(obs: list, i: int, eid: int) -> dict | None:
    """The unit's record in the firing report of the round of its move
    (the decision ``obs[i - 1]``): Java's ``moved``, ``mp_used`` and
    ``delta_distance`` of the round. None when the unit moved again in the
    round (a continued turn after a fall: the record is that move's) or the
    game ended before the report."""
    rnd = obs[i - 1].get("round")
    for o in obs[i:]:
        if (o.get("round") == rnd and o.get("active_entity_id") == eid
                and o.get("phase") == "MOVEMENT" and o.get("legal_moves")):
            return None
        fr = o.get("firing_report") or {}
        if fr.get("round") == rnd:
            for e in [fr.get("rl_entity"), *(fr.get("opp_entities") or [])]:
                if e and e.get("entity_id") == eid:
                    return e
            return None
    return None


def own_move(obs: list, i: int, eid: int, recs: list[list], start: dict,
             mid: dict) -> tuple[dict | None, str | None]:
    """The move Java's unit made in the log of ``obs[i]``, as a sim move
    record (``Game._execute_move``), or (None, why it is not in the record).

    The raw observations do not store the action. The move is the entry of
    Java's legal-move list (the decision ``obs[i - 1]``, with Java's path)
    that Java's later records identify — the unit's next observation *mid*
    and its record in the round's firing report (``_firing_record``: jump or
    not, MP used, ``delta_distance``); nothing the sim computes is used:

    * no failed roll during the move: the entry that ends in the unit's hex
      with its facing and prone flag, its MP and distance, jumping or not;
    * the path was moved to its end and the unit fell in place there (a
      jump's failed landing or water-landing roll, a failed
      ``running with damaged hip actuator or gyro``, a failed roll of the end
      of the movement phase in the same log): the same, the facing before
      the fall being any that gives the hit-table side of Java's fall (the
      replay does not depend on which: ``fall_in_place``);
    * a failed ``getting up``: the unit is where it was and the move it had
      chosen has no part in what follows (``any``);
    * one failed water-entry roll on the first hex step of a walk
      (``geometric``): an entry whose path begins with the hex the unit lies
      in (``first_step``; the rest of the path is not walked).

    Not in the record: a water-entry fall further along a path, an end state
    that a jump and a walk both reach when the firing report does not say
    which, several different paths to the end state."""
    o = obs[i - 1]
    if o.get("active_entity_id") != eid:
        return None, "not the unit's own move"
    legal = o.get("legal_moves") or []
    if not legal:
        return None, "no legal-move list"
    same_round = obs[i].get("round") == o.get("round")
    fr = _firing_record(obs, i, eid)
    jumped = None if fr is None else fr["moved"] == "MOVE_JUMP"
    k = next((n for n, (kd, r) in enumerate(recs)
              if kd == "psrs" and r["trigger"] in _ACTUATOR), len(recs))
    psrs = [(n, r) for n, (kd, r) in enumerate(recs) if kd == "psrs"]
    failed = [(n, r) for n, r in psrs if not r["passed"]]
    mine = [(n, r) for n, r in failed if n < k]

    def record(m: dict, **extra) -> dict:
        steps = m.get("path_steps") or []
        out = {"dest_x": m["dest_x"], "dest_y": m["dest_y"], "facing": m["facing"],
               "mp_used": m["mp_used"], "hexes_moved": m["hexes_moved"],
               "success_probability": m.get("success_probability", 1.0),
               "is_jump": bool(m.get("jumping")),
               "path": [[st["x"], st["y"]] for st in steps],
               "backward_mask": sum(1 << n for n, st in enumerate(steps)
                                    if st["step_type"] == "BACKWARDS"), **extra}
        if m.get("prone"):
            out["prone"] = True
        if fr is not None:
            out["java"] = [fr["moved"], fr["mp_used"], fr["delta_distance"]]
        elif same_round:
            out["java"] = [None, mid.get("mp_used"), mid.get("delta_distance")]
        return out

    def key(r: dict) -> tuple:
        # the facing before a fall in place has no effect on the replay
        f = None if r.get("fall_in_place") else r["facing"]
        return (r["dest_x"], r["dest_y"], f, r["mp_used"], r["hexes_moved"], r["is_jump"],
                tuple(map(tuple, r["path"])), r["backward_mask"])

    def one(cands: list[dict], **extra):
        keyed: dict = {}
        for m in cands:
            r = record(m, **extra)
            keyed.setdefault(key(r), r)
        if not keyed:
            return None, "no legal move ends in the unit's next state"
        if len({r["is_jump"] for r in keyed.values()}) > 1:
            return None, "a jump or a walk: not in the record"
        if len(keyed) > 1:
            return None, "several paths to the unit's next state"
        return next(iter(keyed.values())), None

    def ends_there(m: dict) -> bool:
        if (m["dest_x"], m["dest_y"]) != (mid["x"], mid["y"]):
            return False
        if jumped is not None and bool(m.get("jumping")) != jumped:
            return False
        if fr is not None:
            return (m["mp_used"], m["hexes_moved"]) == (fr["mp_used"], fr["delta_distance"])
        if same_round:
            return (m["mp_used"], m["hexes_moved"]) == (mid.get("mp_used"), mid.get("delta_distance"))
        return True

    def in_place(n: int, r: dict):
        side = next((r2["side"] for kd, r2 in recs[n:] if kd == "hit_locations"), None)
        cands = [m for m in legal if ends_there(m) and not m.get("prone")
                 and (side is None or _SIDES[(r["fall_facing"] - m["facing"]) % 6] == side)]
        return one(cands, fall_in_place=True)

    if mine:
        n, r = mine[0]
        t = r["trigger"]
        if len(mine) > 1:
            return None, "two failed rolls in one move"
        if t == "getting up":
            cands = [m for m in legal if m["mp_used"] > 0 and not m.get("prone")
                     and (jumped is None or bool(m.get("jumping")) == jumped)]
            return (record(cands[0], any=True), None) if cands else (None, "no move with MP")
        if water_trigger(t) and jumped:
            return in_place(n, r)           # the jump's water landing
        if _DEPTH.fullmatch(t):
            if not (psrs[0][0] == n and len([1 for q, _ in psrs if q < k]) == 1
                    and not start.get("prone") and mid.get("prone")
                    and mid.get("delta_distance") == 1 and same_round):
                return None, "water-entry fall: the hex left is not in the record"
            cands = [m for m in legal if not m.get("jumping") and m.get("path_steps")
                     and (m["path_steps"][0]["x"], m["path_steps"][0]["y"]) == (mid["x"], mid["y"])]
            if not cands:
                return None, ("water-entry fall: no walk begins with the hex the unit lies in "
                              "(a jump, the firing report not in the record)")
            return record(cands[0], first_step=True), None
        if t in (LANDING_TRIGGER, RUN_TRIGGER):
            return in_place(n, r)
        return None, f"failed roll: {t[:32]}"
    # the path was moved to its end ...
    fall = next(((n, r) for n, r in failed if r["trigger"] in _ACTUATOR and n >= k), None)
    if fall is not None:
        # ... and a roll of the end of the movement phase failed in this log
        return in_place(*fall)
    cands = [m for m in legal if ends_there(m) and m["facing"] == mid["facing"]
             and bool(m.get("prone")) == bool(mid.get("prone"))]
    return one(cands)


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
        # the move replay (``replay_move``): the unit, so that the direction
        # die of a fall is taken from its facing at the fall; the piloting
        # records taken, in order; whether a fall's direction was only known
        # by its hit-table side
        self.unit = None
        self.walk = False
        self.psrs: list[dict] = []
        self.facing_lost = False

    def push2d6(self, total: int) -> None:
        total = max(2, min(12, total))
        a = min(6, total - 1)
        self.q.extend((a, total - a))

    def randint(self, a: int, b: int) -> int:
        if (a, b) == (0, 5):
            # the fall's direction die
            if self.fall_offset is None and self.unit is not None:
                rec = self.psrs[-1] if self.psrs else None
                if rec is None or rec["passed"]:
                    self.stream.errors.append(f"{self.stream.where}: a fall Java has no record of")
                    return 0
                if self.walk and _DEPTH.fullmatch(rec["trigger"]):
                    # a fall on a step of a walk: the sim falls from the facing
                    # the move began with, Java from the step's, which is not
                    # in the record; the die is the one of Java's table side
                    self.facing_lost = True
                    side = next((r["side"] for k, r in self.stream.q if k == "hit_locations"), None)
                    return _SIDE_OFFSET.get(side, 0)
                return (rec["fall_facing"] - self.unit.facing) % 6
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
                if k == "psrs":
                    self.psrs.append(r)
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
        if (source == "fall" and k == "crew_rolls" and r["kind"] == "fall_avoid"
                and r.get("roll", -1) == -1 and not r["passed"] and target.unconscious):
            # the merged Java's dice-less avoid roll of an unconscious pilot
            # (RollLog.CrewRollOutcome); the sim skips straight to the damage
            stream.q.popleft()
            stream.used[k] += 1
            k, r = stream.peek()
        if k == "crew_damage":
            stream.q.popleft()
            stream.used[k] += 1
            if r["hits"] != damage:
                errors.append(f"{where}: pilot damage: sim {damage} ({source}), Java {r}")
        elif not (target.crew_dead or target.crew_killed or target.crew_ejected):
            errors.append(f"{where}: the sim damages the pilot ({source}) where Java's next "
                          f"record is {k} {r}")
        out = o_crew(target, damage, dice, source)
        # the merged Java logs a consciousness check the rules settle without
        # dice (roll -1: the crew already out, RollLog.CrewRollOutcome): the
        # sim rolls nothing there either
        k, r = stream.peek()
        if (k == "crew_rolls" and r["kind"] == "consciousness" and r.get("roll", -1) == -1
                and (target.unconscious or target.crew_dead or target.crew_killed)):
            stream.q.popleft()
            stream.used[k] += 1
        return out

    def pilot_avoid(unit, avoid_target, fall_height, rng=None):
        # Java's recorded target is the whole roll of checkPilotAvoidFallDamage,
        # the height of the fall included (+height - 1, TWGameManager.java:
        # 24844-24846), so the sim's is compared after its own composition
        # (the target pilot_avoid_fall_damage rolled against), not before it:
        # a wrong fall height shows here as well as a wrong failed roll.
        k, r = stream.peek()
        java = None
        if k != "crew_rolls" or r["kind"] != "fall_avoid":
            if avoid_target < AUTOMATIC_FAIL:
                errors.append(f"{where}: the pilot's roll to avoid fall damage where Java's "
                              f"next record is {k} {r}")
        elif avoid_target < AUTOMATIC_FAIL:
            java = r["target"]
        elif r.get("roll", -1) == -1:
            # the merged Java's record of an avoid roll the pilot cannot make
            # (unconscious / IMPOSSIBLE: no dice, the hit taken; RollLog.
            # CrewRollOutcome): the sim makes none either
            stream.q.popleft()
            stream.used[k] += 1
            if r["passed"]:
                errors.append(f"{where}: Java's dice-less avoid roll passed: {r}")
        else:
            errors.append(f"{where}: the sim's pilot cannot avoid the fall damage, Java rolls {r}")
        out = o_avoid(unit, avoid_target, fall_height, dice)
        if java is not None and out["pilot_avoid_target"] != java:
            errors.append(f"{where}: pilot's avoid target: sim {out['pilot_avoid_target']} "
                          f"({avoid_target} + fall height {fall_height}), Java {java}")
        return out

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
    return [water_trigger(r["trigger"])[0] for k, r in ep["recs"]
            if k == "psrs" and not r["passed"] and water_trigger(r["trigger"])]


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


def start_unit(ep: dict):
    """The sim unit of the episode's first observation."""
    start = ep["start"]
    unit = reconstruct_unit(start, f"{start['chassis']} {start['model']}".strip())
    unit._mp_walk_override = None
    # per leg actuator (reconstruct_unit keeps their sum only)
    cs = start["crit_state"]
    for i, key in enumerate(("right_leg", "left_leg")):
        unit.upper_leg_destroyed[i] = cs[key]["upper_leg_hits"] > 0
        unit.lower_leg_destroyed[i] = cs[key]["lower_leg_hits"] > 0
        unit.foot_destroyed[i] = cs[key]["foot_hits"] > 0
    sync_slots(unit, start)
    return unit


def continued_turn(ep: dict) -> bool:
    """Java's next observation is the unit's own continued movement turn after
    a fall (``applyDamage`` at MovePathHandler.java:1092-1094, before the new
    turn), not a later phase or round: ``applied`` with MP already used in the
    round (a new round's observation has ``mp_used`` 0, Entity.newRound; a
    continued turn after a fall has spent at least the failed step's)."""
    return bool(ep.get("applied", True)) and bool(ep["end"].get("mp_used"))


def lost_location_sinks(pending, loc: str, before: int) -> int:
    """The sinks a location lost in the episode takes with it, hit (Java
    ``destroyLocation``: every slot hit, Entity.java:13897-13945): its *before*
    sinks not destroyed at the episode's start, less those one of the
    episode's critical hits already hit (a breached sink can still take a
    critical hit, then go with its location: one sink, hit once)."""
    crit_sinks = sum(1 for lc, n in pending if lc == loc and n == "Heat Sink")
    return max(0, before - crit_sinks)


def _end_errors(ep: dict, unit, board, lost_before, sinks_before,
                sim_applies: bool = False) -> list[str]:
    """``compare_end`` with the slots the episode's critical hits only "hit".
    *sim_applies*: the replay ran the sim's own code that applies the damage
    before a continued turn (``replay_move``: ``Game._stand_up`` /
    ``_resolve_movement_psrs``), so on a continued-turn episode the
    comparison does not apply it for the sim."""
    pending: list[tuple] = []
    for k, r in ep["recs"]:
        if k == "crits":
            pending += [(r["location"], n) for n in r["crits_applied"]]
    # ... and the sinks of a location the episode destroyed (hit with it)
    for loc in Location:
        if unit.loc_destroyed[loc] and not lost_before[loc]:
            pending += [(LOC_NAMES[loc], "Heat Sink")] * lost_location_sinks(
                pending, LOC_NAMES[loc], sinks_before[loc])
            pending.append((LOC_NAMES[loc], "location destroyed"))
    applied = ep.get("applied", True)
    return compare_end(unit, ep["end"], board, [] if applied else pending,
                       apply_marks=applied and not (sim_applies and continued_turn(ep)))


def replay_episode(ep: dict, board, floors: list[int] | None = None) -> list[str]:
    """Errors of one episode (empty: the sim did what Java did). *floors*:
    Java's fall height of each water-entry fall, in order (``replay``)."""
    floors = list(floors or [])
    errors: list[str] = []
    where = f"{ep['g']} obs {ep['i']} unit {ep['eid']}"
    start, end = ep["start"], ep["end"]
    name = f"{start['chassis']} {start['model']}".strip()
    unit = start_unit(ep)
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
                wt = water_trigger(trig)
                if wt:
                    depth = wt[0]
                    target = game.piloting_target(unit, wt[1])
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
    errors += [f"{where}: {e}" for e in _end_errors(ep, unit, board, lost_before, sinks_before)]
    return errors


# ---------------------------------------------------------------------------
# Replay of the unit's move through the sim's move execution
# ---------------------------------------------------------------------------

_MOVE_GAMES: dict[tuple, Game] = {}


def _move_game(board, name: str) -> Game:
    key = (id(board), name)
    if key not in _MOVE_GAMES:
        g = Game(rl_unit_name=name, opponent_unit_names=name, board=board)
        g.reset(seed=0)
        _MOVE_GAMES[key] = g
    return _MOVE_GAMES[key]


@contextmanager
def _one_turn(game: Game, dice: _Dice, errors: list[str], where: str):
    """The replayed log is one movement turn of Java's unit. The sim plays a
    unit's further turns after a fall inside the same call (a retry of a
    failed get-up, the automatic recovery after a fall on a step:
    ``_stand_up``, ``_resolve_movement_psrs``), which in Java are the bot's
    next decision and the next log: ``_can_stand`` False keeps the sim to the
    one turn.

    Every target the sim's own roll sites hand out is compared with Java's
    record of the roll: ``PsrMixin._roll_psr`` (a water entry, the roll for
    running with a damaged hip or gyro) and ``assemble_pending_psrs`` (the
    rolls of the end of the movement phase). The targets of ``_stand_up`` and
    of a jump's landing rolls are local to those functions: compared before
    the move for the first roll (``replay_move``) and through the fall record
    for a failed one."""
    o_stand, o_roll, o_asm = game_movement._can_stand, game._roll_psr, game_psr.assemble_pending_psrs

    def roll_psr(unit, modifier=0):
        n = len(dice.psrs)
        out = o_roll(unit, modifier)
        if len(dice.psrs) != n + 1:
            return out          # no record taken: reported by the dice
        rec, target = dice.psrs[-1], out[1]
        wt = water_trigger(rec["trigger"])
        want = wt[1] if wt else 0 if rec["trigger"] == RUN_TRIGGER else None
        if want is None or want != modifier:
            errors.append(f"{where}: the sim rolls piloting at {modifier:+d} where Java's record "
                          f"is {rec['trigger']!r}")
        elif target < AUTOMATIC_FAIL and target != rec["target_number"]:
            errors.append(f"{where}: {rec['trigger']}: sim target {target}, Java {rec['target_number']}")
        return out

    def assemble(unit, batch):
        out = o_asm(unit, batch)
        if unit is dice.unit and out[1] is not None and not unit.prone:
            java = [(r["trigger"], r["target_number"]) for k, r in dice.stream.q if k == "psrs"]
            n = next((i for i, (k, r) in enumerate(
                [(k, r) for k, r in dice.stream.q if k == "psrs"]) if not r["passed"]), len(java) - 1)
            sim = [(d, out[0]) for d, _m in batch][:n + 1]
            if out[0] < AUTOMATIC_FAIL and sim != java[:n + 1]:
                errors.append(f"{where}: rolls of the end of the movement phase: sim {sim}, "
                              f"Java {java[:n + 1]}")
        return out

    game_movement._can_stand = lambda unit: False
    game._roll_psr = roll_psr
    game_psr.assemble_pending_psrs = assemble
    try:
        yield
    finally:
        game_movement._can_stand = o_stand
        del game._roll_psr
        game_psr.assemble_pending_psrs = o_asm


def replay_move(ep: dict, board, residual: list[str] | None = None) -> list[str]:
    """Errors of one episode played through the sim's move execution: the
    unit's move in Java's record (``ep["move"]``, ``own_move``) is handed to
    ``Game._execute_move`` on the real board, then, when the log holds the
    rolls of the end of the movement phase, ``Game._resolve_movement_end`` —
    the code a game runs, where ``replay_episode`` calls the fall and exposure
    functions itself. Java's dice in ``seq`` order and the same checks of
    every record (``_java_dice``); the unit is compared with Java's next
    observation (``compare_end``), with its hex, facing, MP used, distance
    and movement type on top. *residual* collects the known differences of
    the sim's fall on a step that are not errors of this replay (named
    there)."""
    mv = ep["move"]
    errors: list[str] = []
    residual = residual if residual is not None else []
    where = f"{ep['g']} obs {ep['i']} unit {ep['eid']} (move)"
    start, end = ep["start"], ep["end"]
    name = f"{start['chassis']} {start['model']}".strip()
    unit = start_unit(ep)
    unit.clear_turn_state()
    game = _move_game(board, name)
    game.rl_unit = unit         # the opponent of the reset game is a bystander
    stream = _Stream(ep["recs"], errors, where)
    dice = _Dice(stream)
    dice.unit, dice.walk = unit, bool(mv.get("first_step"))
    game.rng = dice
    names = {w["name"] for w in start["weapons"]}
    lost_before = list(unit.loc_destroyed)
    dhs = unit.template.dhs_slots
    sinks_before = {loc: unit.heat_sink_slots_remaining.get(loc, 0) // dhs
                    + unit.breached_sinks.get(loc, 0) for loc in Location}
    move = dict(mv, path=tuple(map(tuple, mv["path"])))
    if any(board.has_bridge(x, y) and unit.template.tonnage > board.bridge_cf(x, y)
           for x, y in move["path"]):
        return [f"{where}: the path would collapse a bridge of the shared board"]
    # the first roll of the move, where its target is local to the sim's
    # function: the unit is still as the record has it
    kind, first = stream.peek()
    if kind == "psrs":
        want = None
        if first["trigger"] in ("getting up", LANDING_TRIGGER):
            want = game.piloting_target(unit)
        elif mv["is_jump"] and water_trigger(first["trigger"]):
            want = game.piloting_target(unit, water_trigger(first["trigger"])[1])
        if want is not None and want < AUTOMATIC_FAIL and want != first["target_number"]:
            errors.append(f"{where}: {first['trigger']}: sim target {want}, Java "
                          f"{first['target_number']}")
    with _java_dice(stream, dice, names), _one_turn(game, dice, errors, where):
        info = game._execute_move(unit, [move], 0, None)
        if stream.peek()[0] == "end_of_movement":
            stream.q.popleft()
            game._resolve_movement_end(info, [])
    for kind, rec in stream.q:
        errors.append(f"{where}: Java record the sim did not produce: {kind} {rec}")
    if dice.q:
        errors.append(f"{where}: {len(dice.q)} of Java's dice not used")
    # the failed rolls as the sim's move record has them
    # (``game_movement.move_falls``: the record's own fall and its get-ups'
    # in order; until 2026-12-15 the get-ups' last was dropped as a copy of
    # the record's, which it is only from ``_stand_up``)
    sim_falls = [f for f in [*game_movement.move_falls(info), *info.get("end_phase_falls", ())]
                 if f.get("psr_roll") is not None and f.get("fall_damage") is not None
                 or f.get("psr_reason") in ("jump_landing_damage", "water_landing")]
    java_falls = [r for r in dice.psrs if not r["passed"]]
    if len(sim_falls) == len(java_falls):
        for f, r in zip(sim_falls, java_falls):
            if f.get("psr_target") is not None and f["psr_target"] < AUTOMATIC_FAIL \
                    and (f["psr_target"], f.get("psr_roll")) != (r["target_number"], r["roll"]):
                errors.append(f"{where}: failed roll {r['trigger']!r}: sim target / roll "
                              f"{f['psr_target'], f.get('psr_roll')}, Java {r['target_number'], r['roll']}")
    else:
        errors.append(f"{where}: {len(sim_falls)} falls in the sim's move record, {len(java_falls)} "
                      f"failed rolls in Java's")
    if (unit.x, unit.y) != (end["x"], end["y"]):
        errors.append(f"{where}: hex: sim {(unit.x, unit.y)}, Java {(end['x'], end['y'])}")
    if not dice.facing_lost and not end.get("destroyed") and unit.facing != end["facing"]:
        errors.append(f"{where}: facing: sim {unit.facing}, Java {end['facing']}")
    java = mv.get("java")
    # (a continued turn after a fall, the unit's ``mp_used`` not 0 at its
    # decision: Java's MP and type are the round's, the sim's the turn's)
    if java is not None and not end.get("destroyed") and not start.get("mp_used"):
        moved, mp, dist = java
        if mv.get("first_step"):
            # a fall on a step of a walk: two known differences of the sim's
            # mid-path fall, neither part of the breach port (docs/TODO.md T-047): its MP
            # leave out the turns made before the step, and its movement type
            # is always "walk" (Java: the step's)
            if unit.moved_hexes != dist:
                errors.append(f"{where}: distance: sim {unit.moved_hexes}, Java {dist}")
            if unit.mp_used != mp:
                residual.append("MP at a fall on a step")
            if moved is not None and unit.movement_type != _MOVED.get(moved, moved):
                residual.append("movement type after a fall on a step")
        else:
            if (unit.mp_used, unit.moved_hexes) != (mp, dist):
                errors.append(f"{where}: MP used / distance: sim {unit.mp_used, unit.moved_hexes}, "
                              f"Java {mp, dist}")
            if moved is not None and unit.movement_type != _MOVED.get(moved, moved):
                if mv.get("any") and GET_UP_TYPE_RESIDUAL:
                    # a failed get-up whose fall cost MP: the sim reads the
                    # type off the MP after the fall (as on master; corrected
                    # on the branch that may change open-board games)
                    residual.append("movement type after a failed get-up")
                else:
                    errors.append(f"{where}: movement type: sim {unit.movement_type}, Java {moved}")
    errors += [f"{where}: {e}" for e in _end_errors(ep, unit, board, lost_before, sinks_before,
                                                     sim_applies=True)]
    return errors


def compare_end(unit, java: dict, board, pending=(), apply_marks: bool | None = None) -> list[str]:
    """The sim unit after the episode against Java's next observation.

    *apply_marks* (default: when nothing is *pending*): Java's observation was
    taken after ``Entity.applyDamage`` and the replay did not run the sim code
    that applies it (``Unit.apply_damage_marks``: the next phase's
    ``start_damage_phase`` / ``clear_turn_state``, or ``replay_episode``,
    which calls the fall functions itself), so it is applied here before the
    MP comparison; False when the sim applied it itself (``replay_move`` on a
    continued turn: the sim's own timing is under test there) or nothing was
    applied (*pending*: Java's MP leave out the episode's hits, and the sim's
    do too while its marks stand).

    *pending*: (location, slot) of the critical hits of the episode when
    Java's observation was taken before ``Entity.applyDamage`` (the phase not
    over, no continued turn): those slots are "hit", not "destroyed" yet, so
    Java's destroyed-sink count, heat capacity, actuator counts
    (``getBadCriticalSlots``) and weapon flags do not show them, while the
    sim's state has them at once. The comparison leaves exactly those out;
    with a jump jet hit or a location lost in the episode (``"location
    destroyed"``: doomed, not destroyed yet, so still in Java's MP) the MP
    they would change."""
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
        # every location, destroyed or not, no location masked: a live one
        # exactly, the -3 of overflowed armor included; a destroyed one's
        # sentinels as the sim's 0 (reconstruct.compared_armor)
        sim_vals, java_vals = compared_armor(unit, loc, a)
        eq(f"{a['location']} armor", sim_vals[0], java_vals[0])
        if "rear_armor" in a:
            eq(f"{a['location']} rear armor", sim_vals[1], java_vals[1])
        eq(f"{a['location']} structure", sim_vals[2], java_vals[2])
        # a destroyed location's status too (T-204): Java's setLocationStatus
        # does not skip one (a lost arm goes WET with the unit, and NORMAL again)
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
    # (the sinks of a location lost in the episode are in *pending* as hit:
    # doomed in Java, not destroyed, ``damagedHeatSinks`` / the breached count
    # do not show them yet, Mek.java:2334-2343, ObservationBuilder
    # ``breachedSinksAndJets``)
    eq("heat sinks breached", unit.heat_sinks_breached + n_hit_breached,
       cs["heat_sinks_breached"])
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
    # Java's critical record names the item, not the slot: of two like
    # weapons in one location (a Jenner's right-arm lasers) the replay hits the
    # first, Java the one its die chose, so like weapons are compared as a
    # count of destroyed ones
    sim_by_key: dict[tuple, list] = {}
    for i, w in enumerate(unit.template.weapons):
        sim_by_key.setdefault((w.name, int(w.location)), []).append(i)
    for (name, wloc), idx in sim_by_key.items():
        jws = by_key[(name, wloc)][:len(idx)]
        for i, jw in zip(idx, jws):
            eq(f"weapon {i} {name} breached", unit.weapon_breached(i), jw["breached"])
        if not unit.loc_destroyed[wloc] and LOC_NAMES[wloc] not in hit_locs:
            eq(f"weapons {idx} {name} destroyed",
               sum(bool(unit.weapon_destroyed[i]) for i in idx),
               sum(bool(jw["destroyed"]) for jw in jws))
    for i, ja in enumerate(java["ammo"][:len(unit.ammo_remaining)]):
        eq(f"bin {i} breached", unit.bin_breached(i), ja["breached"])
    # shots fired between the two observations are not the episode's
    for i, ja in enumerate(java["ammo"][:len(unit.ammo_remaining)]):
        if not ja["destroyed"]:
            unit.ammo_remaining[i] = ja["shots_remaining"]
    heat = java.get("heat", 0)
    unit.heat = heat
    unit.x, unit.y = java["x"], java["y"]
    lost = {loc for loc, n in pending if n == "location destroyed"}
    if apply_marks is None:
        apply_marks = not pending
    if apply_marks:
        # Java's next observation comes after ``Entity.applyDamage`` (the slot
        # counts above are its getBadCriticalSlots): the episode's hits and
        # lost locations count in the MP from there on (Unit.walk_mp)
        unit.apply_damage_marks()
    # without it (pending), a leg lost in the episode is doomed on both sides
    # (Java isLocationBad false, the sim's ``leg_bad`` false): compared too
    eq("walk MP", unit.walk_mp, java["mp_walk"])
    eq("run MP", unit.run_mp, java["mp_run"])
    # ObservationBuilder writes getJumpMP() (STANDARD: no deduction for the
    # water the unit stands in)
    if not lost and not any(n == "Jump Jet" for _loc, n in pending):
        eq("jump MP", unit.jump_mp, java["mp_jump"])
    # Java's isCrippled at the observation: a side torso lost this phase is
    # doomed, not bad, and the weapons hit this phase are not destroyed yet
    # (``crippled_before_apply``; the same as ``Unit.is_crippled`` once the
    # marks are applied)
    eq("crippled", crippled_before_apply(unit), java["crippled"])
    return out


def crippled_before_apply(unit) -> bool:
    """Java ``Mek.isCrippled`` (Mek.java:6948-7009) of *unit* while the damage
    of the phase is not applied (``Entity.applyDamage``, Entity.java:8349-8376;
    the sim's marks ``locs_lost_this_phase`` / ``weapons_hit_this_phase``):
    a location lost this phase is ARMOR_DOOMED, so ``isLocationBad`` is false
    for it (the side-torso clauses do not fire), and its mounts and the mounts
    a critical hit took this phase are hit, not destroyed, so
    ``Mounted.isCrippled`` (Mounted.java:1523-1534) does not rule them out of
    ``hasViableWeapons``. The internal-damage clauses read a doomed location's
    -2 as damaged, as the sim's 0. With no marks standing it is
    ``Unit.is_crippled``. Comparator only: ``Unit.is_crippled`` reads the
    applied state (docs/TODO.md T-708)."""
    import copy
    if not unit.locs_lost_this_phase and not unit.weapons_hit_this_phase:
        return unit.is_crippled()
    u = copy.deepcopy(unit)
    for loc in u.locs_lost_this_phase:
        u.loc_destroyed[loc] = False
    for i in u.weapons_hit_this_phase:
        u.weapon_destroyed[i] = False
    return u.is_crippled()
