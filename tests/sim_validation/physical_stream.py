"""The physical phase's dice in the order Java draws them, on Java's dice stream.

``physical_exchange.py`` routes each of Java's recorded rolls to the draw the
sim makes for it, so it compares what a roll does, not where in the stream it
was drawn: a roll Java draws and never uses (the other arm's to-hit roll of a
single punch: ``preTreatPhysicalAttack`` draws ``pr.roll`` for every attack
and ``pr.rollRight`` for every punch, TWGameManager.java:28485, 28591) leaves
no record. This replay reads the stream itself.

The physical fixtures play with ``rngSeed`` (``SeededRandom``: one
``java.util.Random(seed)`` behind every ``Compute`` roll, one ``next(31)`` per
``randomInt`` call), so the stream is known: ``java_stream``. Other code in the
JVM draws from it too (Princess's thread, between the server's phases), so a
phase's position is searched for, not counted: the initiative records of
consecutive rounds (``initiative_chains``) bound the stretch of the stream a
round's draws lie in (7 to 117 positions here), and the sim's physical phase
-- the game's own code, Java's attack in place of Princess's choice, as
``physical_exchange`` -- is played on the stream from every position of that
stretch (``StreamDice``). A phase is *placed* when some start reproduces
Java's record of it: the to-hit roll, hit or miss and location of its one
attack, and its first critical roll. A game's initiative records can lie on
the stream in several ways (up to 1,216 here); the replay keeps the placement
that places the most phases.

What this shows is an aggregate, not each phase: a draw order that is not
Java's still reproduces a record by chance about once per 100 (start,
searchlight) pairs tried, so in a window of 36-136 pairs a phase is placed by
chance with probability 0.3-0.75, and under Java's order many windows hold two
matching starts. The evidence is how many phases an order places against how
many chance places (``tests/test_physical_stream.py::test_chance_level``: the
wrong order's match rate per pair tried, the pairs each phase was tried on,
the probability that chance places as many as Java's order does).

The sim's draws stop at the first critical slot: Java rerolls
``randomInt(slots in the location)`` until a hittable one comes up
(TWGameManager.java:23202), the sim draws once from the hittable slots, so the
streams part there (the odds are the same; docs/TODO.md T-215, "Critical slot draw order").

Java draws one roll the sim does not make: every mek gets an external
searchlight when the game starts (``Mek.getsAutoExternalSearchlight``,
TWGameManager.java:2066), and every damage application to a mek's torso rolls
2d6 for it before the damage (TWDamageManager.java:840-866), a 7+ destroying
it, after which no torso hit rolls again (``Entity.destroyOneSearchlight``).
The replay draws it after a torso hit location (``_sim_phase``) and follows the
target's searchlight through the game: up at the start, gone after a modelled
roll of 7+, not known -- both tried -- after a torso damage application whose
roll the replay does not make (a hit on a torso in a phase not read, damage
moved inward from a destroyed location: ``_torso_iterations``,
``_destroyed_locations``). The sim itself does not draw it (no light rules:
the odds of every other roll are unchanged, the stream order is not; docs/TODO.md
T-217, "Searchlight roll on mek torso hits").

Only phases with one attack that hits are read (a miss leaves a single roll,
found almost anywhere). A left single punch decides the draw order: its roll is
Java's first draw and the location die comes after the unused second, so a sim
that draws one roll per punch places it only by chance; a right one does not
(its roll is the second draw either way), nor does a kick (one roll).
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field

from megamek_gym.sim import firing, game_combat, melee
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.physical_exchange import (
    PhysicalResult, _java_choice, _phase_game, _phase_units, _split,
)

_MASK = (1 << 48) - 1
_LEN = 6000                     # draws generated per game (a 20-round game draws < 1,500)
_MAX_GAP = 120                  # draws between two initiative records, at most
_TORSO = (Location.CT, Location.LT, Location.RT)
_TORSO_NAMES = ("CT", "LT", "RT")
_LIGHT_BREAKS = 7               # a searchlight roll this high destroys it (TWDamageManager.java:857)


def java_stream(seed: int, n: int = _LEN) -> list[int]:
    """``java.util.Random(seed).next(31)`` n times (Random.java: the seed
    scrambled with 0x5DEECE66D, a 48-bit LCG)."""
    s = (seed ^ 0x5DEECE66D) & _MASK
    out = []
    for _ in range(n):
        s = (s * 0x5DEECE66D + 0xB) & _MASK
        out.append(s >> 17)
    return out


def java_next_int(u: int, bound: int) -> int:
    """``Random.nextInt(bound)`` of one ``next(31)`` value *u*."""
    if bound & -bound == bound:
        return (bound * u) >> 31
    r = u % bound
    # the rejection branch (u - r + bound - 1 overflows) draws again: never
    # met at these lengths (p ~ bound / 2^31 per draw), refused if it is
    assert u - r + bound - 1 < 2 ** 31, "Random.nextInt rejection"
    return r


class _Stop(Exception):
    """The sim's first critical slot: the streams part (module docstring)."""


class StreamDice:
    """``Game.rng`` on Java's stream from position *start*: every ``randint``
    is one ``randomInt`` call (Compute.d6: ``randomInt(6) + 1`` per die)."""

    def __init__(self, stream: list[int], start: int) -> None:
        self.stream = stream
        self.i = start
        self.draws: list[int] = []

    def randint(self, a: int, b: int) -> int:
        v = java_next_int(self.stream[self.i], b - a + 1) + a
        self.i += 1
        self.draws.append(v)
        return v

    def choice(self, items):
        raise _Stop


def initiative_chains(obs: list[dict], stream: list[int]) -> list[dict[int, tuple[int, int]]]:
    """Every placement of the game's initiative records on the stream (2d6
    per player in record order, ties rerolled; consecutive records at most
    ``_MAX_GAP`` draws apart), each as step index -> the stretch
    ``[start, end)`` the draws of the round whose physical phase that step's
    roll log records lie in: from the end of the round's initiative draws (the
    previous step's record) to the start of the next (this step's)."""
    d6 = [java_next_int(u, 6) + 1 for u in stream]
    logs = [o.get("roll_log") or {} for o in obs]
    inits = [(k, [r["roll"] for r in log["initiative"]["rolls"]])
             for k, log in enumerate(logs) if log.get("initiative")]
    if len(inits) < 2:
        return []

    def at(vals):
        n = len(d6) - 2 * len(vals)
        return [p for p in range(n)
                if all(d6[p + 2 * j] + d6[p + 2 * j + 1] == v for j, v in enumerate(vals))]
    positions = [at(vals) for _, vals in inits]
    chains = [[p] for p in positions[0]]
    for i in range(1, len(inits)):
        width = 2 * len(inits[i - 1][1])
        chains = [c + [p] for c in chains for p in positions[i]
                  if c[-1] + width <= p <= c[-1] + width + _MAX_GAP]
    return [{inits[i][0]: (c[i - 1] + 2 * len(inits[i - 1][1]), c[i])
             for i in range(1, len(inits))} for c in chains]


@dataclass
class StreamResult:
    phases: Counter = field(default_factory=Counter)     # attack type -> phases read
    placed: Counter = field(default_factory=Counter)     # attack type -> placed
    unplaced: list = field(default_factory=list)         # (where, attack type)
    unbounded: int = 0          # phases without an initiative window (first round, ...)
    chains: int = 0             # placements of the game's initiative records
    # where -> (attack type, (start, searchlight) pairs tried over every
    # placement, those that reproduce Java's record)
    windows: dict = field(default_factory=dict)
    searchlight: dict = field(default_factory=dict)   # where -> the target's searchlight in the best placement, if not up
    # where -> the stretches [start, end) that the placements placing as many
    # phases as the best one give a phase the best one places: which of them
    # is Java's the count cannot tell (the first in stream order is not:
    # docs/experiments/2026-12-16-test-gaps-1.md, T-070; crit_slot_stream.py
    # reads the starts in them)
    placed_window: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (f"placed {dict(self.placed)} of {dict(self.phases)} ({self.chains} initiative "
                f"placements); {self.unbounded} without a window; unplaced {self.unplaced}")


@contextmanager
def _sim_phase(attacks: list[dict], seen: dict):
    """Java's attack in place of Princess's choice; each resolving attack's
    roll and hit, its hit location and the first critical roll recorded in
    *seen* (before a critical slot can stop the phase); after a torso hit
    location, Java's searchlight roll while ``seen["light"]`` is up (module
    docstring)."""
    orig = (game_combat.select_best_physical, melee._resolve_part, firing._check_critical,
            melee.roll_melee_hit_location, melee.roll_hit_location)

    def select(attacker, target, rng=None, **kw):
        return _java_choice([a for a in attacks if a["attacker_id"] == attacker.entity_id])

    def part(attacker, target, p, side, rng, board):
        seen.setdefault("parts", []).append((p["kind"], p["idx"], p["roll"], p["roll"] >= p["tn"]))
        return orig[1](attacker, target, p, side, rng, board)

    def crit(target, loc, rng, board=None):
        n = len(rng.draws)
        try:
            return orig[2](target, loc, rng, board)
        finally:
            if "crit" not in seen and len(rng.draws) >= n + 2:
                seen["crit"] = rng.draws[n] + rng.draws[n + 1]

    def searchlight(loc, rng):
        # Java's searchlight roll on a mek's torso hit (module docstring)
        if loc in _TORSO and seen.get("light"):
            roll = rng.randint(1, 6) + rng.randint(1, 6)
            seen.setdefault("searchlight", []).append(roll)
            if roll >= _LIGHT_BREAKS:
                seen["light"] = False

    def melee_loc(attack_type, side, rng):
        loc = orig[3](attack_type, side, rng)
        seen.setdefault("locs", []).append(loc)
        searchlight(loc, rng)
        return loc

    def normal_loc(side, rng=None):
        out = orig[4](side, rng)
        seen.setdefault("locs", []).append(out[0])
        searchlight(out[0], rng)
        return out

    (game_combat.select_best_physical, melee._resolve_part, firing._check_critical,
     melee.roll_melee_hit_location, melee.roll_hit_location) = (select, part, crit,
                                                                 melee_loc, normal_loc)
    try:
        yield
    finally:
        (game_combat.select_best_physical, melee._resolve_part, firing._check_critical,
         melee.roll_melee_hit_location, melee.roll_hit_location) = orig


def _try(stream, p, light, pre, fr, board, attacks, rec, crits, where):
    """The sim's physical phase from stream position *p* with the target's
    searchlight *light* (True: up, False: gone): the target's searchlight
    after the first hit location if the phase reproduces Java's record of it
    (module docstring), else ``_NO``; ``IndexError`` past the generated
    stream."""
    built = _phase_units(pre, fr, PhysicalResult(), where)
    if built is None:
        return _NO
    units, names, rl, opp = built
    game = _phase_game(units, names, rl, opp, board)
    game.rng = StreamDice(stream, p)
    seen: dict = {"light": light}
    with _sim_phase(attacks, seen):
        try:
            game._resolve_physical([{}])
        except _Stop:
            pass
    parts, locs = seen.get("parts", []), seen.get("locs", [])
    if len(parts) != 1 or len(locs) != 1:
        return _NO
    if parts[0][2:] != (rec["to_hit_roll"], rec["hit"]):
        return _NO
    if LOC_NAMES[locs[0]] != rec["hit_location"]:
        return _NO
    if crits and seen.get("crit") != crits[0]["roll"]:
        return _NO
    return seen["light"]


_NO = "no match"


def _torso_iterations(records: list[dict]) -> Counter:
    """Per entity, the damage applications to a torso location Java's records
    show (each one a searchlight roll while the light is up,
    TWDamageManager.java:840): a hit on a torso, or a critical roll on a torso
    after a record of another location (damage moved inward from a destroyed
    location, TWDamageManager.java:1028; the critical rolls of each location
    come before the transfer, :1151)."""
    out: Counter = Counter()
    last: dict = {}
    for r in sorted(records, key=lambda r: r["seq"]):
        e, loc = r["entity_id"], r["location"]
        if loc in _TORSO_NAMES and (r["kind"] == "hit" or last.get(e) != loc):
            out[e] += 1
        last[e] = loc
    return out


def _destroyed_locations(before: list[dict], after: list[dict]) -> set:
    """Entities with a limb or side torso destroyed between two observations:
    damage that may have moved into a torso without a critical roll there
    (all of it absorbed by the armor), so a searchlight roll not in the
    records."""
    def gone(units):
        return {(u["id"], a["location"]) for u in units for a in u.get("armor", [])
                if a["location"] not in ("HD", "CT") and a["internal"] <= 0}
    return {e for e, _ in gone(after) - gone(before)}


@dataclass
class _Phase:
    kind: str
    where: str
    target: int
    inputs: tuple
    tried: dict = field(default_factory=dict)     # (position, light) -> light after / _NO


def _place(stream, phase: _Phase, start: int, end: int, light) -> tuple[bool, object]:
    """Every start in ``[start, end)`` with the target's searchlight *light*
    (True / False; None = not known: both): (placed, the light after the
    phase's first hit location over the starts that reproduce Java's record:
    True / False, None when they disagree)."""
    afters = set()
    for state in ((True, False) if light is None else (light,)):
        for p in range(start, end):
            key = (p, state)
            if key not in phase.tried:
                try:
                    phase.tried[key] = _try(stream, p, state, *phase.inputs)
                except IndexError:
                    phase.tried[key] = _NO          # ran off the generated stream
            if phase.tried[key] is not _NO:
                afters.add(phase.tried[key])
    if not afters:
        return False, light
    return True, afters.pop() if len(afters) == 1 else None


def stream_physical_game(obs: list[dict], seed: int, board) -> StreamResult:
    """Place the one-attack hit phases of a physical fixture's game (its
    observations, ``slim_observation``; its ``rngSeed``) on Java's stream
    (module docstring): each phase in the stretch every placement of the
    initiative records gives its round; the game's placement is the one that
    places the most phases (``placed``: those). The target's searchlight is
    followed through the game in each placement: up at the start, gone after
    a modelled roll of 7+, not known (both tried) after a torso damage
    application whose roll the replay does not make (``_torso_iterations``,
    ``_destroyed_locations``)."""
    out = StreamResult()
    stream = java_stream(seed)
    chains = initiative_chains(obs, stream)
    phases: dict = {}                   # step index -> _Phase
    unseen: dict = {}                   # step index -> (torso iterations, destroyed)
    steps = list(enumerate(obs))
    for (_, pre), (k, after) in zip(steps, steps[1:]):
        log = after.get("roll_log") or {}
        recs = ([dict(h, kind="hit") for h in log.get("hit_locations", [])]
                + [dict(c, kind="crit") for c in log.get("crits", [])])
        unseen[k] = (_torso_iterations(recs),
                     _destroyed_locations(pre.get("units") or [], after.get("units") or []))
        now, _nxt = _split(log)
        fr = after.get("firing_report")
        if not pre.get("units") or not fr or "opp_entity" not in fr:
            continue
        attacks = now["physical_attacks"]
        if len(attacks) != 1 or not attacks[0]["hit"] or now["weapon_attacks"]:
            continue
        if any(p.get("base_modifier_count", -1) < 0 for p in now["psrs"]):
            continue            # a movement-phase roll: not this replay's
        rec = attacks[0]
        crits = sorted((c for c in now["crits"] if c["seq"] > rec["seq"]), key=lambda c: c["seq"])
        where = f"round {fr['round']}"
        phases[k] = _Phase(rec["attack_type"], where, rec["target_id"],
                           (pre, fr, board, attacks, rec, crits, where))
    cache: dict = {}
    best: set = set()
    best_lights: dict = {}
    ties: list = []             # the chains that place as many phases as the best
    for chain in chains:
        placed, light, lights = set(), {}, {}
        for k in sorted(unseen):
            iters, destroyed = unseen[k]
            iters = Counter(iters)
            if k in phases and k in chain:
                ph = phases[k]
                state = light.get(ph.target, True)
                lights[k] = state
                key = (k, chain[k], state)
                if key not in cache:
                    cache[key] = _place(stream, ph, *chain[k], state)
                ok, after_first = cache[key]
                if ok:
                    placed.add(k)
                    light[ph.target] = after_first
                    if ph.inputs[4]["hit_location"] in _TORSO_NAMES:
                        iters[ph.target] -= 1       # the roll the replay made
            for e in set(iters) | destroyed:
                if (iters[e] > 0 or e in destroyed) and light.get(e, True) is not False:
                    light[e] = None
        if len(placed) > len(best):
            best, best_lights, ties = placed, lights, []
        if placed and len(placed) == len(best):
            ties.append((placed, chain))
    bounded = {k for k in phases if any(k in c for c in chains)}
    for k, ph in sorted(phases.items()):
        if k not in bounded:
            out.unbounded += 1
            continue
        out.phases[ph.kind] += 1
        tried = list(ph.tried.values())
        out.windows[ph.where] = (ph.kind, len(tried), sum(v is not _NO for v in tried))
        if best_lights.get(k, True) is not True:
            out.searchlight[ph.where] = best_lights[k]
        if k in best:
            out.placed[ph.kind] += 1
            out.placed_window[ph.where] = sorted({c[k] for p, c in ties if k in p})
        else:
            out.unplaced.append((ph.where, ph.kind))
    out.chains = len(chains)
    return out


def chance_tail(probs: list[float], k: int) -> float:
    """P(at least *k* of independent events with probabilities *probs*)
    (Poisson binomial, exact by convolution)."""
    dist = [1.0]
    for p in probs:
        new = [0.0] * (len(dist) + 1)
        for i, x in enumerate(dist):
            new[i] += x * (1 - p)
            new[i + 1] += x * p
        dist = new
    return sum(dist[k:])


def slim_observation(raw: dict) -> dict:
    """What the stream replay reads of an observation (the fixture's record)."""
    return {k: raw[k] for k in ("units", "firing_report", "roll_log", "round") if k in raw}


def game_record(trace) -> dict:
    """A collected physical fixture game as the stream replay's fixture holds it."""
    return {"seed": trace.config.rng_seed,
            "obs": [slim_observation(s.raw_obs) for s in trace.steps]}
