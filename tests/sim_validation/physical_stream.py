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
round's draws lie in, and the sim's physical phase -- the game's own code, Java's
attack in place of Princess's choice, as ``physical_exchange`` -- is played on
the stream from every position of that stretch (``StreamDice``). A phase is
*placed* when some start reproduces Java's record of it: the to-hit roll, hit
or miss and location of its one attack, and its first critical roll.

The sim's draws stop at the first critical slot: Java rerolls
``randomInt(slots in the location)`` until a hittable one comes up
(TWGameManager.java:23202), the sim draws once from the hittable slots, so the
streams part there (the odds are the same; BACKLOG "Critical slot draw order").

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
from megamek_gym.sim.unit import LOC_NAMES
from tests.sim_validation.physical_exchange import (
    PhysicalResult, _java_choice, _phase_game, _phase_units, _split,
)

_MASK = (1 << 48) - 1
_LEN = 6000                     # draws generated per game (a 20-round game draws < 1,500)
_MAX_GAP = 120                  # draws between two initiative records, at most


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

    def summary(self) -> str:
        return (f"placed {dict(self.placed)} of {dict(self.phases)} ({self.chains} initiative "
                f"placements); {self.unbounded} without a window; unplaced {self.unplaced}")


@contextmanager
def _sim_phase(attacks: list[dict], seen: dict):
    """Java's attack in place of Princess's choice; each resolving attack's
    roll and hit, its hit location and the first critical roll recorded in
    *seen* (before a critical slot can stop the phase)."""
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

    def melee_loc(attack_type, side, rng):
        loc = orig[3](attack_type, side, rng)
        seen.setdefault("locs", []).append(loc)
        return loc

    def normal_loc(side, rng=None):
        out = orig[4](side, rng)
        seen.setdefault("locs", []).append(out[0])
        return out

    (game_combat.select_best_physical, melee._resolve_part, firing._check_critical,
     melee.roll_melee_hit_location, melee.roll_hit_location) = (select, part, crit,
                                                                 melee_loc, normal_loc)
    try:
        yield
    finally:
        (game_combat.select_best_physical, melee._resolve_part, firing._check_critical,
         melee.roll_melee_hit_location, melee.roll_hit_location) = orig


def _place(stream, start, end, pre, fr, board, attacks, rec, crits, where) -> bool:
    """Some start in ``[start, end)`` from which the sim's physical phase
    reproduces Java's record of it (module docstring)."""
    for p in range(start, end):
        built = _phase_units(pre, fr, PhysicalResult(), where)
        if built is None:
            return False
        units, names, rl, opp = built
        game = _phase_game(units, names, rl, opp, board)
        game.rng = StreamDice(stream, p)
        seen: dict = {}
        with _sim_phase(attacks, seen):
            try:
                game._resolve_physical([{}])
            except _Stop:
                pass
            except IndexError:
                return False            # ran off the generated stream
        parts, locs = seen.get("parts", []), seen.get("locs", [])
        if len(parts) != 1 or len(locs) != 1:
            continue
        if parts[0][2:] != (rec["to_hit_roll"], rec["hit"]):
            continue
        if LOC_NAMES[locs[0]] != rec["hit_location"]:
            continue
        if crits and seen.get("crit") != crits[0]["roll"]:
            continue
        return True
    return False


def stream_physical_game(obs: list[dict], seed: int, board) -> StreamResult:
    """Place the one-attack hit phases of a physical fixture's game (its
    observations, ``slim_observation``; its ``rngSeed``) on Java's stream
    (module docstring): each phase in the stretch every placement of the
    initiative records gives its round; the game's placement is the one that
    places the most phases (``placed``: those)."""
    out = StreamResult()
    stream = java_stream(seed)
    chains = initiative_chains(obs, stream)
    phases = {}                         # step index -> (kind, where, inputs)
    steps = list(enumerate(obs))
    for (_, pre), (k, after) in zip(steps, steps[1:]):
        fr = after.get("firing_report")
        if not pre.get("units") or not fr or "opp_entity" not in fr:
            continue
        now, _nxt = _split(after.get("roll_log") or {})
        attacks = now["physical_attacks"]
        if len(attacks) != 1 or not attacks[0]["hit"] or now["weapon_attacks"]:
            continue
        if any(p.get("base_modifier_count", -1) < 0 for p in now["psrs"]):
            continue            # a movement-phase roll: not this replay's
        rec = attacks[0]
        crits = sorted((c for c in now["crits"] if c["seq"] > rec["seq"]), key=lambda c: c["seq"])
        phases[k] = (rec["attack_type"], f"round {fr['round']}",
                     (pre, fr, board, attacks, rec, crits, f"round {fr['round']}"))
    cache: dict = {}
    best: set = set()
    for chain in chains:
        placed = set()
        for k, (_kind, _where, inputs) in phases.items():
            if k not in chain:
                continue
            key = (k, chain[k])
            if key not in cache:
                cache[key] = _place(stream, *chain[k], *inputs)
            if cache[key]:
                placed.add(k)
        if len(placed) > len(best):
            best = placed
    bounded = {k for k in phases if any(k in c for c in chains)}
    for k, (kind, where, _inputs) in sorted(phases.items()):
        if k not in bounded:
            out.unbounded += 1
            continue
        out.phases[kind] += 1
        if k in best:
            out.placed[kind] += 1
        else:
            out.unplaced.append((where, kind))
    out.chains = len(chains)
    return out


def slim_observation(raw: dict) -> dict:
    """What the stream replay reads of an observation (the fixture's record)."""
    return {k: raw[k] for k in ("units", "firing_report", "roll_log", "round") if k in raw}


def game_record(trace) -> dict:
    """A collected physical fixture game as the stream replay's fixture holds it."""
    return {"seed": trace.config.rng_seed,
            "obs": [slim_observation(s.raw_obs) for s in trace.steps]}
