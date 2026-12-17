"""The critical slot a hit lands on, on Java's dice stream (docs/TODO.md T-070).

Every other replay feeds the sim the slot Java's record names, so the sim's own
choice of slot is never put against Java's. Java picks a slot this way
(``TWGameManager.criticalEntity``, TWGameManager.java:23497-23628, megamek
``6463b6e96d``): ``Compute.randomInt(getNumberOfCriticalSlots(loc))`` (6 for the
head and legs, 12 elsewhere, BipedMek.java:60), the slot at that index taken if
it is there and ``isHittable()``, the draw repeated otherwise -- an empty
index, a slot hit earlier (in this roll, this phase or before) or destroyed --
until the roll's hits are placed or no hittable slot is left (:23500-23506).
The sim draws once per hit, uniformly, from ``firing.critical_pool``
(``firing._apply_critical``). Both give every hittable slot the same
probability, so the sim's choice is Java's in distribution exactly when its
pool is the location's hittable slots at the moment of each draw. The
dice-to-slot mapping is not Java's (one ``choice`` over the pool, no reroll:
T-215): on Java's dice the sim lands elsewhere, which moves a seeded stream,
not the odds.

The physical fixtures play on a known stream (``rngSeed``,
``physical_stream.java_stream``), and ``physical_stream`` places each
one-attack hit phase on it by playing the sim's own phase from every start the
initiative records allow, up to the sim's first critical slot. This module
picks up there. For every placed phase whose first critical roll (the one the
placement reproduces) lands slots, and every (start, searchlight) pair that
reproduces the record in the windows of the placements tied for the most
phases (``StreamResult.placed_window``: which of them is Java's the count
cannot tell):

* **pool**: the sim's pool at that draw (the ``items`` of its ``rng.choice``:
  the sim's own unit state after its own phase, in the location its own
  transfer rule chose) against Java's hittable slots of the location the
  record names (the pre-phase observation's ``crit_slots``), label for label
  (``test_unit_template._java_slot_label``). Exact for every pair.

  The unit is rebuilt from Java's pre-phase observation, and the other
  physical replays then raise or set its weapon, equipment, heat-sink and
  jump-jet slots to Java's (``fire_exchange._sync_spent_slots``,
  ``physical_exchange._sync_sink_and_jet_slots``): on that unit the pool
  would be Java's against Java's. Here those two syncs are replaced
  (``own_slots``): every slot of the location is the sim's own table
  (``firing.location_slots`` of a pristine unit of the template), less the
  slots Java's record shows hit before the phase (``hittable`` false) --
  the history a rebuilt unit cannot know, taken explicitly -- and a slot of
  a destroyed multi-slot item that is not hit stays as a spent slot. A
  history the sim's table cannot hold (Java hit more slots of an item than
  the sim's table has) is an error. What still comes from Java: which
  slots were hit before the phase, and the flags ``reconstruct_unit``
  reads (destroyed weapons, actuators, engine / gyro hits, ammo bins
  hit) -- history, not the slot table.
* **slots**: a slot rule replayed on the stream from that position, its slot
  labels in order against the record's ``crits_applied``. Under Java's rule
  (``java_slot_draws``) every phase must be reproduced by one of its pairs; a
  rule that is not Java's (the sim's own mapping, ``sim_slot_draws``; Java's
  without the reroll) reproduces a phase only by chance.

A phase can be placed by more than one pair (a searchlight state not known:
both tried, the draws two apart), so the slot check is an aggregate in the
manner of ``physical_stream``: Java's rule against the controls on the same
pairs (``tests/test_crit_slot_stream.py`` states the counts and the chance).
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from dataclasses import dataclass, field

from megamek_gym.sim import firing
from megamek_gym.sim.unit import LOC_NAMES, Location, Unit
from tests.sim_validation import physical_exchange as pe
from tests.sim_validation import physical_stream as ps
from tests.sim_validation.test_unit_template import _java_slot_label, _sim_slot_label

# BipedMek.NUM_OF_SLOTS (BipedMek.java:60): HD, CT, RT, LT, RA, LA, RL, LL
NUM_SLOTS = {"HD": 6, "CT": 12, "RT": 12, "LT": 12, "RA": 12, "LA": 12, "RL": 6, "LL": 6}


@dataclass
class Draw:
    """The sim's first critical slot draw from one placed (start, searchlight)."""
    pos: int            # stream position of the draw
    loc: str            # the location the sim draws in
    pool: Counter       # the labels of its pool
    unit: object        # a copy of the sim's target unit at the draw
    loc_enum: object    # the sim's Location


@dataclass
class Case:
    """What a slot rule needs of one placed pair."""
    stream: list
    draw: Draw
    table: dict         # Java slot index -> (label, hittable), the record's location
    n_slots: int
    hits: int


def java_slot_draws(case: Case) -> tuple[list[str], list[int]]:
    """Java's slot loop (module docstring) on the stream from the draw's
    position: the labels hit in order, every index drawn (rerolls included)."""
    hittable = {i for i, (_, ok) in case.table.items() if ok}
    hits, pos = case.hits, case.draw.pos
    labels: list[str] = []
    drawn: list[int] = []
    while hits > 0 and hittable:
        idx = ps.java_next_int(case.stream[pos], case.n_slots)
        pos += 1
        drawn.append(idx)
        if idx in hittable:
            hittable.discard(idx)
            labels.append(case.table[idx][0])
            hits -= 1
    return labels, drawn


def java_no_reroll_draws(case: Case) -> tuple[list[str], list[int]]:
    """Control: Java's table without the reroll -- one ``randomInt`` over the
    location's hittable slots, in index order, per hit."""
    hittable = sorted(i for i, (_, ok) in case.table.items() if ok)
    pos = case.draw.pos
    labels, drawn = [], []
    for _ in range(case.hits):
        if not hittable:
            break
        k = ps.java_next_int(case.stream[pos], len(hittable))
        pos += 1
        drawn.append(hittable[k])
        labels.append(case.table[hittable.pop(k)][0])
    return labels, drawn


def sim_slot_draws(case: Case) -> tuple[list[str], list[int]]:
    """The sim's own mapping on Java's dice: per hit one ``randomInt`` over
    ``critical_pool`` in the sim's order (``rng.choice``), the hit applied to
    the sim's unit before the next."""
    unit = copy.deepcopy(case.draw.unit)
    loc, pos = case.draw.loc_enum, case.draw.pos
    labels, drawn = [], []
    for _ in range(case.hits):
        pool = firing.critical_pool(unit, loc)
        if not pool:
            break
        k = ps.java_next_int(case.stream[pos], len(pool))
        pos += 1
        drawn.append(k)
        labels.append(_sim_slot_label(pool[k], unit.template))
        firing._apply_critical_choice(unit, loc, *pool[k], random.Random(0), None)
    return labels, drawn


RULES = {"java": java_slot_draws, "java_no_reroll": java_no_reroll_draws,
         "sim": sim_slot_draws}


def java_slot_table(unit: dict, loc: str) -> dict[int, tuple[str, bool]]:
    """A unit's critical slot table of *loc* from the bridge's ``crit_state``,
    index -> (label, hittable); an index not in it is empty."""
    weapon_names = {w["name"] for w in unit.get("weapons", [])}
    slots = (unit.get("crit_state") or {}).get("crit_slots", {}).get(loc, [])
    return {s["index"]: (_java_slot_label(s, weapon_names), bool(s["hittable"])) for s in slots}


@dataclass
class PhaseCheck:
    where: str
    loc: str
    record: list        # Java's slot labels in order
    pairs: list         # ((start, searchlight), Case)
    pool_errors: list = field(default_factory=list)

    def reproduced(self, rule) -> list:
        """The pairs whose slots *rule* reproduces."""
        return [key for key, case in self.pairs if rule(case)[0] == self.record]

    def chance(self) -> float:
        """The probability that slots drawn at random from the hittable ones
        (each equally likely, without replacement: the odds of Java's rule and
        the sim's) match the record at one of the phase's pairs. Pairs that
        draw at the same stream position (the two searchlight states of one
        start, when the light is not rolled before the slot) are one try;
        distinct positions are taken as independent."""
        table = self.pairs[0][1].table
        left = Counter(lab for lab, ok in table.values() if ok)
        p = 1.0
        for lab in self.record:
            p *= left[lab] / max(1, sum(left.values()))
            left[lab] -= 1
        return 1 - (1 - p) ** len({case.draw.pos for _, case in self.pairs})


@dataclass
class GameCheck:
    phases: list = field(default_factory=list)       # PhaseCheck, phases with slots
    no_slot: int = 0            # placed phases whose first critical roll landed none
    unreached: list = field(default_factory=list)    # placed, no pair reached a slot
    history_errors: list = field(default_factory=list)  # own_slots: Java's hits vs the sim's table


_OWN_KINDS = ("weapon:", "equipment:")


def own_slots(unit, java_unit: dict, errors: list | None = None) -> None:
    """Replaces ``_sync_spent_slots`` + ``_sync_sink_and_jet_slots`` here
    (module docstring, **pool**): weapon, equipment, heat-sink and jump-jet
    slots of every standing location are the sim's own table less the slots
    Java's record shows hit. Per label: the sim's count (``location_slots``
    of a pristine unit) minus Java's hit count is what stays hittable; for
    sinks and jets that is the location's remaining count, for a weapon or
    equipment the difference to its live slots (a destroyed item's unhit
    slots) becomes spent slots. A label Java shows hit more often than the
    sim's table has it goes to *errors*; nothing is raised to Java's count."""
    slots = (java_unit.get("crit_state") or {}).get("crit_slots") or {}
    names = {w["name"] for w in java_unit["weapons"]}
    pristine = Unit(template=unit.template, entity_id=unit.entity_id, owner=unit.owner)
    for loc in Location:
        if unit.loc_destroyed[loc]:
            continue
        own = Counter(_sim_slot_label(e, unit.template) for e in firing.location_slots(pristine, loc))
        hit = Counter(_java_slot_label(sl, names) for sl in slots.get(LOC_NAMES[loc], [])
                      if not sl.get("hittable"))
        keep = {}
        for label, n in own.items():
            if not (label.startswith(_OWN_KINDS) or label in ("heat_sink", "jump_jet")):
                continue
            keep[label] = n - hit[label]
            if keep[label] < 0 and errors is not None:
                errors.append(f"unit {unit.entity_id} {LOC_NAMES[loc]}: Java shows {hit[label]} "
                              f"{label} slots hit, the sim's table has {n}")
        for label in hit:
            # equipment the sim's table leaves out is not checked here: Java
            # reports its never-hittable slots (Endo Steel) as not hittable too
            if (label.startswith("weapon:") or label in ("heat_sink", "jump_jet")) \
                    and label not in own and errors is not None:
                errors.append(f"unit {unit.entity_id} {LOC_NAMES[loc]}: Java shows {label} "
                              f"slots hit, the sim's table has none")
        for label, store in (("heat_sink", unit.heat_sink_slots_remaining),
                             ("jump_jet", unit.jump_jets_remaining)):
            if label in keep:
                store[loc] = max(0, keep[label])
            elif loc in store:
                store[loc] = 0
        live = Counter(_sim_slot_label(e, unit.template) for e in firing.critical_pool(unit, loc))
        for label, n in keep.items():
            if label.startswith(_OWN_KINDS) and n > live[label]:
                unit.spent_slots.setdefault(loc, []).extend([label] * (n - live[label]))


def _capture():
    """Patch the stream replay so every tried (start, searchlight) pair records
    the sim's first critical slot draw."""
    state: dict = {"key": None, "draws": {}, "loc": None, "history": set()}
    orig_try, orig_apply = ps._try, firing._apply_critical
    orig_choice = ps.StreamDice.choice
    orig_sync = pe._sync_spent_slots, pe._sync_sink_and_jet_slots

    def own(unit, java_unit):
        errors: list = []
        own_slots(unit, java_unit, errors)
        state["history"].update(errors)

    def tried(stream, p, light, *inputs):
        state["key"] = (inputs[-1], p, light)
        state["loc"] = None
        return orig_try(stream, p, light, *inputs)

    def apply(target, loc, rng, board=None):
        state["loc"] = (loc, target)
        return orig_apply(target, loc, rng, board)

    def choice(self, items):
        if state["loc"] is not None:
            loc, target = state["loc"]
            state["draws"][state["key"]] = Draw(
                self.i, LOC_NAMES[loc],
                Counter(_sim_slot_label(e, target.template) for e in items),
                copy.deepcopy(target), loc)
        raise ps._Stop

    ps._try, firing._apply_critical, ps.StreamDice.choice = tried, apply, choice
    pe._sync_spent_slots, pe._sync_sink_and_jet_slots = own, lambda unit, java_unit: None

    def undo():
        ps._try, firing._apply_critical, ps.StreamDice.choice = orig_try, orig_apply, orig_choice
        pe._sync_spent_slots, pe._sync_sink_and_jet_slots = orig_sync
    return state, undo


def _play(obs: list[dict], seed: int, board):
    """The stream replay of a game with the draws captured: (its result, its
    phases by ``where``, the capture state)."""
    state, undo = _capture()
    phases: dict = {}
    orig_phase = ps._Phase

    def phase(*a, **kw):
        ph = orig_phase(*a, **kw)
        phases[ph.where] = ph
        return ph
    ps._Phase = phase
    try:
        res = ps.stream_physical_game(obs, seed, board)
    finally:
        ps._Phase = orig_phase
        undo()
    return res, phases, state


def _record(ph):
    """A phase's first critical roll as (its crit record, the location, Java's
    slot table there, the record's slot labels); None when it landed no slot."""
    pre, _fr, _board, _attacks, rec, crits, _w = ph.inputs
    if not crits:
        return None
    crit = crits[0]             # the roll the placement reproduces
    if not crit["crits_applied"] or any(n.endswith("_blown_off") for n in crit["crits_applied"]):
        return None
    target = next(u for u in pre["units"] if u["id"] == rec["target_id"])
    loc = crit["location"]
    weapon_names = {w["name"] for w in target.get("weapons", [])}
    by_name = {s["name"]: _java_slot_label(s, weapon_names)
               for s in target["crit_state"]["crit_slots"].get(loc, [])}
    return crit, loc, java_slot_table(target, loc), [by_name[n] for n in crit["crits_applied"]]


def check_game(obs: list[dict], seed: int, board) -> GameCheck:
    """The placed one-attack hit phases of a seeded game (module docstring)."""
    res, phases, state = _play(obs, seed, board)
    stream = ps.java_stream(seed)
    out = GameCheck(history_errors=sorted(state["history"]))
    for where, ph in sorted(phases.items()):
        if where not in res.placed_window or not ph.inputs[5]:
            continue
        got = _record(ph)
        if got is None:
            out.no_slot += 1
            continue
        crit, loc, table, record = got
        want = Counter(lab for lab, ok in table.values() if ok)
        windows = res.placed_window[where]
        check = PhaseCheck(where, loc, record, [])
        for key, d in sorted(state["draws"].items(), key=lambda kv: (kv[0][1], kv[0][2])):
            if key[0] != where or not any(lo <= key[1] < hi for lo, hi in windows) \
                    or ph.tried.get(key[1:]) is ps._NO:
                continue
            if d.loc != loc:
                check.pool_errors.append(f"{key[1:]}: sim draws in {d.loc}, Java's record {loc}")
            elif d.pool != want:
                check.pool_errors.append(
                    f"{key[1:]}: pool sim-only={sorted((d.pool - want).elements())} "
                    f"java-only={sorted((want - d.pool).elements())}")
            check.pairs.append((key[1:], Case(stream, d, table, NUM_SLOTS[loc], crit["num_crits"])))
        if not check.pairs:
            out.unreached.append(where)
        else:
            out.phases.append(check)
    return out


def fitting_starts(obs: list[dict], seed: int, board, where: str, starts) -> tuple[list, list]:
    """Every start of *starts* (either searchlight state) from which the sim's
    phase *where* reproduces Java's record (the placement's test) and Java's
    slot rule then the record's slots: (those starts, the windows the
    placements tied for the most phases give the phase)."""
    res, phases, _ = _play(obs, seed, board)
    ph = phases[where]
    crit, loc, table, record = _record(ph)
    stream = ps.java_stream(seed)
    state, undo = _capture()
    fits = set()
    try:
        for p in starts:
            for light in (True, False):
                state["key"], state["loc"] = (where, p, light), None
                try:
                    placed = ps._try(stream, p, light, *ph.inputs) is not ps._NO
                except IndexError:
                    placed = False
                d = state["draws"].get((where, p, light))
                if placed and d is not None:
                    case = Case(stream, d, table, NUM_SLOTS[loc], crit["num_crits"])
                    if java_slot_draws(case)[0] == record:
                        fits.add(p)
    finally:
        undo()
    return sorted(fits), res.placed_window.get(where, [])
