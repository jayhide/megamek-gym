"""Sim self-consistency (T-098; no JVM): where two code paths of the sim answer one question,
the answers agree, or the places where they differ are pinned by count and cause.

The states are reached by play (``_states``): seeded games on Woodland, Desert Mountain 2,
BattleForce 2 and City (Downtown), two pairings (a Jenner -- jumper, SRM rack -- against a
Trebuchet's LRM racks; an UrbanMech, run MP 3, against the Preta's double heat sinks and
variable-damage PPC), the RL side walking toward the enemy most of the time so that the units
meet, fall, get up, wade and burn. Every RL decision of those games is a *decision state*;
every firing phase, as it opens (both sides moved), a *firing state*. Line-of-sight functions
are also compared on random hex pairs at random heights (prone, in water, on roofs).

The pairs (``PAIRS``; the table with counts is in
docs/experiments/2026-12-16-t098-self-consistency.md):

Line of sight and cover

* ``table_standing``: the precomputed table (``LosTable``: ``compute_los`` /
  ``compute_terrain_modifier`` / ``compute_partial_cover`` without heights) against
  ``los.los_effects`` at standing heights (the per-state path). Equal.
* ``los_only``: ``los.los_only`` (Princess's line, ``LosTable.los_at``) against
  ``los_effects(...)[0]`` at random heights. Equal.
* ``java_los``: ``los.java_los`` (the port fire and the observation take on divided lines)
  against ``los_effects`` (the table's and Princess's line) at the played units' heights and
  at random heights, lines not under water and not both inside a building: the line is
  equal; modifier and cover differ on divided lines only (Java takes one side whole, its
  woods with its cover; Princess's side: T-079).
* ``rule_fire``: ``firing.unit_los`` on the observation's table (``Game.obs_los_table``: the
  observation's line under ``obs_los_rule``, Java's side under ``obs_divided_java``, the
  default) against ``firing.unit_fire_los`` (the line ``compute_to_hit`` reads), firing
  states: equal.
* ``table_rule``: the observation's table at the units' hexes (the default observation's
  ``has_los_current``, the cover reward's gate) against ``unit_los``, firing states: equal
  while both units stand on their hex surface, else the ``obs_los_rule`` class (off by
  default; switched on with the batch retrain).
* ``gate_fire``: the RL fire gate (``Game._find_closest_enemy_with_los``: the table) against
  the line fire draws (``unit_fire_los``): T-007, by why a unit is off its hex surface.
* ``princess_rule``: Princess's line in her moved-enemy estimates
  (``princess.los_as_they_stand``) against ``unit_los``: she ANDs Java's floor table
  (BasicPathRanker.java:350-375), so she has no line where that table has none; else equal.
* ``obs_fire``: per offered RL move, the observation's per-move fields (``has_los_per_enemy``,
  defensive / offensive partial cover: the table) against what fire reads after the move is
  played with every die a 6 (``unit_fire_los``; the +1 cover = the fire line's, the short
  building's or the depth-1 water's): every difference is the ``obs_los_rule`` class (the
  rule's value is fire's). The states' games observe with ``obs_divided_java`` (the
  default; before it, divided lines were a class of their own, T-023).

Movement

* ``rl_end_state`` / ``princess_end_state``: every offered move (the RL list; Princess's
  validated candidate paths) against the state after executing it with every die a 6: hex,
  facing, MP used, hexes moved, elevation (``elevation.move_end_elevation``), prone
  (``obs_los.move_ends_prone``), and the movement type and movement heat the reply blocks'
  ghost gives the move (``reply._ghost``; its fire plan is heat-constrained by it) against
  ``heat.movement_heat`` of the played unit. Equal (the ghost's stand-up heat and run-MP-1
  stand-up type, T-781, fixed on branch ``t780-reply-damage``).
* ``success_prob``: the RL list's ``success_probability`` against Princess's ``psr_raw`` for the
  same path (end hex, facing, steps, gear, MP, jump, prone, bridge climb flags): equal but on
  paths into water, where she forgives each water-entry roll (T-334, PathRanker.java:576-584),
  and on City (Downtown) on a backward step that changes the absolute height: the RL list's
  step search rolls "moving backwards over an elevation change", her default search does not
  (her street / roof candidates are not on the step search, T-008); checked per move.
* ``end_states``: ``princess_paths.candidate_end_states`` against the end states of
  ``candidate_paths``, both units of every decision state. Equal.

Expected damage and to-hit

* ``to_hit``: per weapon of each fire plan, the firing report's to-hit number (what
  ``ExpectedDamageReward`` reads), the plan's (``_Shot.tn``) and the declared one
  (``firing.declare_fire``): equal but a prone mek's arm weapon declared after one in the other
  arm, which the plan counts and the declaration drops (Compute.java:2582-2586, 2611
  ``isFiringFromArmAlready``; T-934), and the report counts unless it is the opponent and declared first (marked 13).
* ``expected_damage``: ``ExpectedDamageReward`` on the firing report against the reply blocks'
  ``reply.expected_damage`` for the same attacker and target: they differ by the damage per hit
  only, the reward's static convention (D-031: the observation's ``damage``, a cluster rack
  whole, a variable-damage weapon at short range) against the reply blocks' expected damage on
  a hit (a rack's expected cluster hits x per-missile damage, the variable-damage weapon at its
  range; T-780 fixed the reply side, which counted one missile); and on a prone opponent that
  declared first, by the arm weapons its report marks impossible (T-934: Java's report sees its
  attacks; the reply blocks value the plan, as Princess does).

Covered elsewhere, not repeated: compiled against Python pathfinder (tests/test_pathfind_ext.py,
test_pathfind_moves.py, test_pathfind_exhaustive.py, game_hash); the eager, cached and lazy LOS
tables (test_los_cache.py, test_lazy_los.py); the observation against ``unit_los`` under
``obs_los_rule`` (test_obs_los_rule.py).

City (Downtown): the RL list and its execution from streets and roofs come from Java's step
search since T-741. Its counts live in ``DOWNTOWN`` below, apart from the other boards'.

Re-record after a sim change that moves games: ``python tests/test_self_consistency.py``
prints the table (``--exhaustive``: the sweep's). Never to make a difference pass: a difference
without a known cause counts as ``other...`` and the tests require none.
"""
from __future__ import annotations

import collections
import functools
import random
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import ExpectedDamageReward, hit_probability
from megamek_gym.sim import elevation, firing, game_combat, heat, los as L, movement, obs_los
from megamek_gym.sim import princess, princess_hold, princess_paths, reply
from megamek_gym.sim.unit import weapon_damage_at_range

ROOT = Path(__file__).resolve().parents[1]

BOARDS = {
    "woodland": "Map Set 6/16x17 Woodland",
    "desert": "Map Set 3/16x17 Desert Mountain 2",
    "bf2": "Map Set 6/16x17 BattleForce 2",
    "downtown": "Map Set 6/16x17 City (Downtown)",
}
PAIRINGS = (("Jenner JR7-D", "Trebuchet TBT-5S"), ("UrbanMech UM-R60", "Preta C-PRT-O Invictus"))
EXHAUSTIVE_PAIRINGS = PAIRINGS + (("Hunchback HBK-4G", "Locust LCT-1V"),
                                  ("Trebuchet TBT-5S", "Jenner JR7-D"))


class Size(NamedTuple):
    seeds: tuple
    rounds: int     # per game
    every: int      # every k-th decision state has its moves played ...
    stride: int     # ... every stride-th of them (offset by the state's index)
    pairs: int      # random hex pairs per board (table_standing: every pair when 0)


DEFAULT = Size((0, 1, 2), 10, 2, 7, 1000)
EXHAUSTIVE = Size(tuple(range(8)), 25, 1, 1, 0)


class States(NamedTuple):
    board: str
    decisions: list
    firings: list       # as played, then each again with the RL unit / the opponent prone
    size: Size


# ---------------------------------------------------------------------------
# States reached by play
# ---------------------------------------------------------------------------

class SixDice(random.Random):
    """Every die a 6: every roll that can pass passes."""

    def randint(self, a, b):
        return b

    def random(self):
        return 0.999999

    def choice(self, seq):
        return seq[0]


def _board(board: str):
    from megamek_gym.sim.env import MegaMekSimEnv
    cfg = MegaMekConfig(backend="sim", board=BOARDS[board])
    cfg.megamek_dir = str(ROOT.parent / "megamek")
    return MegaMekSimEnv._load_board(cfg)


def _starts(b, seed: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """(RL start, opponent start): random dry hexes without a building on the north and the
    south edge rows."""
    rng = random.Random(1000 + seed)

    def pick(rows):
        return rng.choice([(x, y) for y in rows for x in range(b.width)
                           if not b.water_depth(x, y) and not b.has_building(x, y)])
    return pick((0, 1)), pick((b.height - 2, b.height - 1))


def _play(board: str, rl_name: str, opp_name: str, seed: int, rounds: int,
          decisions: list, firings: list) -> None:
    """One seeded game: the RL unit takes a move that ends nearest the enemy (a random one of
    those) with probability 0.7, else a random legal move. Each decision state and each firing
    state (cloned as ``_resolve_firing`` opens) is appended."""
    from megamek_gym.sim.game import Game
    b = _board(board)
    rl_start, opp_start = _starts(b, seed)
    g = Game(rl_unit_name=rl_name, opponent_unit_names=[opp_name], board=b, max_rounds=40)
    g.obs_divided_java = True       # the default observation (MegaMekConfig, T-023)
    g.reset(seed=seed, rl_start=rl_start, opp_starts=[opp_start])
    rng = random.Random(seed)
    resolve = g._resolve_firing

    def hook():
        firings.append(g.clone(seed=0))
        return resolve()
    g._resolve_firing = hook
    for r in range(rounds):
        moves = g._cached_rl_moves
        if g.terminated or g.truncated or not moves:
            break
        decisions.append(g.clone(seed=r))
        o = g.opp_units[0]
        if rng.random() < 0.7:
            d = [g.board.hex_distance(m["dest_x"], m["dest_y"], o.x, o.y) for m in moves]
            best = min((x for x in d if x > 0), default=0)
            pick = rng.choice([i for i, x in enumerate(d) if x == best])
        else:
            pick = rng.randrange(len(moves))
        g.step(pick)


def _states(board: str, exhaustive: bool = False) -> States:
    """The decision and firing states of ``board`` (built once per process)."""
    return _states_cached(board, bool(exhaustive))


@functools.lru_cache(maxsize=None)
def _states_cached(board: str, exhaustive: bool) -> States:
    size = EXHAUSTIVE if exhaustive else DEFAULT
    decisions: list = []
    firings: list = []
    for rl, opp in (EXHAUSTIVE_PAIRINGS if exhaustive else PAIRINGS):
        for s in size.seeds:
            _play(board, rl, opp, s, size.rounds, decisions, firings)
    return States(board, decisions, firings + _posed(firings), size)


def _posed(firings: list) -> list:
    """Each firing state again with one unit lying where it stands (a fall puts a unit
    there): the lines from and to a prone mek, prone in water, prone on a roof."""
    out = []
    for g in firings:
        for k in (0, 1):
            c = g.clone(seed=0)
            u = c.rl_unit if k == 0 else c.opp_units[0]
            if u.prone or not _live(c.rl_unit, c.opp_units[0]):
                continue
            u.prone = True
            out.append(c)
    return out


@functools.lru_cache(maxsize=None)
def _few() -> States:
    """A small set of Woodland states (the seeded-error tests): one game of each pairing."""
    decisions: list = []
    firings: list = []
    for rl, opp in PAIRINGS:
        _play("woodland", rl, opp, 0, 8, decisions, firings)
    return States("woodland", decisions, firings + _posed(firings), Size((0,), 8, 3, 9, 200))


def _live(*units) -> bool:
    return all(u.deployed and not u.destroyed for u in units)


def _sides(g):
    """(attacker, target) both ways between the RL unit and the (single) opponent."""
    rl, opp = g.rl_unit, g.opp_units[0]
    return [(rl, opp), (opp, rl)] if _live(rl, opp) else []


def _surface(u, b) -> bool:
    """Standing on its hex surface: where the standing table draws a mek."""
    return not u.prone and firing.unit_top(u, b)[0] == b.elevation(u.x, u.y) + 1


def _off_reason(a, d, b) -> str:
    """Why the two units are not both standing on their hex surfaces (the first that applies)."""
    if a.prone or d.prone:
        return "prone"
    if any(b.water_depth(u.x, u.y) and not b.on_bridge_deck(u.x, u.y) for u in (a, d)):
        return "water"
    if any(b.has_building(u.x, u.y) for u in (a, d)):
        return "building"
    return "elevation"


def _divided(a, d) -> bool:
    return L._degree(a.x, a.y, d.x, d.y) % 60 == 30


def _line(t) -> tuple:
    """(line, modifier, cover), the modifier and cover only where there is a line."""
    return (True, t[1], bool(t[2])) if t[0] else (False,)


def _hex_tops(b, x: int, y: int) -> list[tuple[int, int]]:
    """(top, height) a mek can have in (x, y): standing / prone on the surface, on the bottom of
    water, on a roof."""
    e = b.elevation(x, y)
    out = [(e + 1, 1), (e, 0)]
    dep = b.water_depth(x, y)
    if dep:
        out += [(e - dep + 1, 1), (e - dep, 0)]
    if b.has_building(x, y):
        h = b.building_elev(x, y)
        out += [(e + h + 1, 1), (e + h, 0)]
    return out


def _random_height_pairs(b, n: int, seed: int):
    rng = random.Random(seed)
    hexes = [(x, y) for x in range(b.width) for y in range(b.height)]
    for _ in range(n):
        (ax, ay), (tx, ty) = rng.choice(hexes), rng.choice(hexes)
        (aa, ah), (ta, th) = rng.choice(_hex_tops(b, ax, ay)), rng.choice(_hex_tops(b, tx, ty))
        yield ax, ay, aa, ah, tx, ty, ta, th


# ---------------------------------------------------------------------------
# The pairs: each returns a Counter of compared items ("n ...") and difference classes;
# a difference without a known cause is "other ..."
# ---------------------------------------------------------------------------

def pair_table_standing(S: States) -> collections.Counter:
    g = S.decisions[0]
    b, t = g.board, g.los_table
    hexes = [(x, y) for x in range(b.width) for y in range(b.height)]
    if S.size.pairs:
        rng = random.Random(11)
        pairs = [(rng.choice(hexes), rng.choice(hexes)) for _ in range(S.size.pairs)]
    else:
        pairs = [(p, q) for p in hexes for q in hexes]
    out = collections.Counter()
    for (ax, ay), (tx, ty) in pairs:
        out["n"] += 1
        tab = (t.has_los(ax, ay, tx, ty), t.terrain_modifier(ax, ay, tx, ty),
               t.has_partial_cover(ax, ay, tx, ty))
        ref = L.los_effects(b, ax, ay, b.elevation(ax, ay) + 1, tx, ty, b.elevation(tx, ty) + 1)
        if tuple(tab) != tuple(ref):
            out["other"] += 1
    return out


def pair_los_only(S: States) -> collections.Counter:
    b = S.decisions[0].board
    out = collections.Counter()
    for ax, ay, aa, _ah, tx, ty, ta, th in _random_height_pairs(b, S.size.pairs or 20_000, 12):
        out["n"] += 1
        if L.los_only(b, ax, ay, aa, tx, ty, ta) != L.los_effects(b, ax, ay, aa, tx, ty, ta,
                                                                   th > 0)[0]:
            out["other"] += 1
    return out


def _java_vs_effects(b, ax, ay, aa, ah, tx, ty, ta, th, out) -> None:
    if (ax, ay) == (tx, ty) or L._water_rules(b, ax, ay, aa, tx, ty, ta) is not False:
        return      # one hex; under water, or a submerged unit (java_los does not model them)
    if (b.has_any_building and L.los_in_building(b, ax, ay, aa - b.elevation(ax, ay))
            and L.los_in_building(b, tx, ty, ta - b.elevation(tx, ty))):
        return      # both inside: java_los's own rule (tests/test_buildings_fire.py)
    out["n"] += 1
    ref = L.los_effects(b, ax, ay, aa, tx, ty, ta, th > 0)
    j = L.java_los(b, ax, ay, aa, ah, tx, ty, ta, th)
    if j.has_los() != ref[0]:
        out["other: line"] += 1
        return
    if not ref[0]:
        return
    tw = {L.Terrain.LIGHT_WOODS: 1, L.Terrain.HEAVY_WOODS: 2}.get(b.terrain(tx, ty), 0)
    # on a divided line Java takes one side whole, its woods with its cover (los_effects, the
    # table's and Princess's line, either side's: T-079): where the cover is on the side whose
    # woods lose, the modifier differs too
    why = "T-079 divided line" if L._degree(ax, ay, tx, ty) % 60 == 30 else "other"
    if j.light + 2 * j.heavy + j.levels + tw != ref[1]:
        out[why + ": modifier"] += 1
    elif bool(j.tcover) != bool(ref[2]):
        out[why + ": cover"] += 1


def pair_java_los(S: States) -> collections.Counter:
    b = S.decisions[0].board
    out = collections.Counter()
    for g in S.firings:
        for a, d in _sides(g):
            (aa, ah), (ta, th) = firing.unit_top(a, g.board), firing.unit_top(d, g.board)
            _java_vs_effects(g.board, a.x, a.y, aa, ah, d.x, d.y, ta, th, out)
    for args in _random_height_pairs(b, S.size.pairs or 20_000, 13):
        _java_vs_effects(b, *args, out)
    return out


def pair_rule_fire(S: States) -> collections.Counter:
    out = collections.Counter()
    for g in S.firings:
        for a, d in _sides(g):
            out["n"] += 1
            if _line(firing.unit_los(a, d, g.board, g.obs_los_table)) != _line(
                    firing.unit_fire_los(a, d, g.board, g.los_table)):
                out["other"] += 1
    return out


def pair_table_rule(S: States) -> collections.Counter:
    out = collections.Counter()
    for g in S.firings:
        b, t = g.board, g.obs_los_table
        for a, d in _sides(g):
            out["n"] += 1
            tab = (t.has_los(a.x, a.y, d.x, d.y), t.terrain_modifier(a.x, a.y, d.x, d.y),
                   t.has_partial_cover(a.x, a.y, d.x, d.y))
            if _line(tab) != _line(firing.unit_los(a, d, b, t)):
                both = _surface(a, b) and _surface(d, b)
                out["other" if both else "obs_los_rule/" + _off_reason(a, d, b)] += 1
    return out


def pair_gate_fire(S: States) -> collections.Counter:
    out = collections.Counter()
    for g in S.firings:
        rl, opp = g.rl_unit, g.opp_units[0]
        if not _live(rl, opp):
            continue
        out["n"] += 1
        gate = g._find_closest_enemy_with_los() is opp
        fire = bool(firing.unit_fire_los(rl, opp, g.board, g.los_table)[0])
        if gate != fire:
            both = _surface(rl, g.board) and _surface(opp, g.board)
            out["other" if both else "T-007/" + _off_reason(rl, opp, g.board)] += 1
    return out


def pair_princess_rule(S: States) -> collections.Counter:
    out = collections.Counter()
    for g in S.firings:
        b, t = g.board, g.los_table
        for a, d in _sides(g):
            out["n"] += 1
            (aa, ah), (ta, th) = firing.unit_top(a, b), firing.unit_top(d, b)
            pr = princess.los_as_they_stand(t, b, a.x, a.y, aa - b.elevation(a.x, a.y),
                                            d.x, d.y, ta - b.elevation(d.x, d.y), ah, th)
            rule = bool(firing.unit_los(a, d, b, t)[0])
            if pr != rule:
                floor = princess.java_table_los(t, b, a.x, a.y, d.x, d.y)
                out["java floor table" if (rule and not floor) else "other"] += 1
    return out


# -- moves played with every die a 6 ------------------------------------------

def _played(g, unit, moves, i):
    """A clone of ``g`` after ``unit`` (its RL unit or its opponent) plays ``moves[i]`` with every
    die a 6; returns (clone, the clone's unit)."""
    c = g.clone(seed=1)
    c.rng = SixDice()
    if unit is g.rl_unit:
        c._move_rl(moves, i)
        return c, c.rl_unit
    u = c.opp_units[g.opp_units.index(unit)]
    c._execute_move(u, moves, i, enemy_xy=(c.rl_unit.x, c.rl_unit.y))
    return c, u


def _offered(g, unit, m) -> dict:
    gh = reply._ghost(unit, m["dest_x"], m["dest_y"], m["facing"], m)
    return {"hex": (m["dest_x"], m["dest_y"]), "facing": m["facing"], "mp": m["mp_used"],
            "hexes": m["hexes_moved"], "elevation": elevation.move_end_elevation(unit, g.board, m),
            "prone": obs_los.move_ends_prone(g, unit, m),
            "type": gh.movement_type, "heat": heat.movement_heat(gh)}


def _got(c, u) -> dict:
    return {"hex": (u.x, u.y), "facing": u.facing, "mp": u.mp_used, "hexes": u.moved_hexes,
            "elevation": elevation.unit_elevation(u, c.board), "prone": u.prone,
            "type": u.movement_type, "heat": heat.movement_heat(u)}


def _end_state_classes(unit, m, exp: dict, got: dict) -> list[str]:
    """The cause of each field that differs (``other: <field>`` without a known cause)."""
    bad = [k for k in exp if exp[k] != got[k]]
    if not bad:
        return []
    if unit.prone and m["mp_used"] > 0 and exp["prone"]:
        # a get-up that cannot succeed (obs_los.move_ends_prone): offered, rolled and failed as
        # Java's server would, the unit lies where it lay and its turns never happen
        return ["get-up cannot succeed: " + k for k in bad]
    return ["other: " + k for k in bad]


def _fire_cover_plus(a, d, b, t) -> bool:
    """The +1 for partial cover ``compute_to_hit`` adds (no submerged weapon): the fire line's
    cover, the short building the target stands in, the depth-1 water it stands in."""
    return bool(firing.unit_fire_los(a, d, b, t)[2]
                or (b.has_any_building and firing.short_building_cover(d, b))
                or firing.water_partial_cover(d, b))


def _obs_fire_classes(m, c, s, e, out) -> None:
    b, t = c.board, c.obs_los_table
    obs = (m["has_los_per_enemy"][0], m["defensive_partial_cover_per_enemy"][0],
           m["offensive_partial_cover_per_enemy"][0])
    line = bool(firing.unit_fire_los(s, e, b, t)[0])
    fire = (line, line and _fire_cover_plus(e, s, b, t), line and _fire_cover_plus(s, e, b, t))
    rl_line = bool(firing.unit_los(s, e, b, t)[0])
    rule = (rl_line, rl_line and firing.partial_cover_plus(e, s, b, t),
            rl_line and firing.partial_cover_plus(s, e, b, t))
    for k, name in enumerate(("los", "defensive cover", "offensive cover")):
        if k and not line:
            continue        # cover is compared where fire has a line
        out["n " + name] += 1
        if bool(obs[k]) == fire[k]:
            continue
        if rule[k] == fire[k] and not (_surface(s, b) and _surface(e, b)):
            out[f"obs_los_rule/{_off_reason(s, e, b)}: {name}"] += 1
        else:
            out[f"other: {name}"] += 1


def _rl_moves_pass(S: States) -> tuple[collections.Counter, collections.Counter]:
    """(``rl_end_state``, ``obs_fire``): every RL move of every k-th decision state, played once."""
    end, obs = collections.Counter(), collections.Counter()
    for j, g in enumerate(S.decisions[::S.size.every]):
        rl = g.rl_unit
        moves = g._cached_rl_moves
        for i, m in enumerate(moves):
            if (i + j) % S.size.stride:
                continue
            end["n"] += 1
            c, u = _played(g, rl, moves, i)
            for k in _end_state_classes(rl, m, _offered(g, rl, m), _got(c, u)):
                end[k] += 1
            if _live(u, c.opp_units[0]):
                _obs_fire_classes(m, c, u, c.opp_units[0], obs)
    return end, obs


@functools.lru_cache(maxsize=None)
def _rl_moves_cached(board: str, exhaustive: bool):
    return _rl_moves_pass(_states(board, exhaustive))


def pair_rl_end_state(S: States) -> collections.Counter:
    return _rl_moves_pass(S)[0]


def pair_obs_fire(S: States) -> collections.Counter:
    return _rl_moves_pass(S)[1]


def pair_princess_end_state(S: States) -> collections.Counter:
    out = collections.Counter()
    for j, g in enumerate(S.decisions[::S.size.every]):
        opp, rl = g.opp_units[0], g.rl_unit
        if not _live(opp, rl):
            continue
        # what she ranks (Game._opponent_moves without the long-range list): her candidates
        # through PathRanker.validatePaths (a path over a bridge her weight brings down is out)
        moves = princess_paths.validate_paths(
            princess_paths.candidate_paths(opp, g.board, rl, sprint=g.allow_sprint), opp, g.board,
            (rl.x, rl.y), others=g._masses_but(opp))
        for i, m in enumerate(moves):
            if (i + j) % S.size.stride:
                continue
            out["n"] += 1
            c, u = _played(g, opp, moves, i)
            for k in _end_state_classes(opp, m, _offered(g, opp, m), _got(c, u)):
                out[k] += 1
    return out


# -- success probability, end states -------------------------------------------

def _path_key(m: dict) -> tuple:
    return (m["dest_x"], m["dest_y"], m["facing"], tuple(m.get("path") or ()),
            m.get("backward_mask", 0), m["mp_used"], bool(m.get("is_jump")), bool(m.get("prone")),
            bool(m.get("climb_off")), bool(m.get("climb_start")))


def _raw_water_psr(path, b, piloting: int) -> float:
    """``princess_paths._forgiven_water_psr`` without the forgiveness."""
    p = 1.0
    for x, y in path:
        d = b._depth[x][y]
        if d > 0 and not b.on_bridge_deck(x, y):
            p *= movement._PSR_PROBS.get(piloting + movement.water_psr_modifier(d), 0.0)
    return p


def _backward_level_rolls(u, b, m: dict) -> int:
    """How many "moving backwards over an elevation change" rolls the RL list's move *m*
    carries: its backward hex steps whose absolute height (level + the step's elevation,
    ``elevations``: the step search) differs from the step before's (inside.step,
    MovePathHandler.java:4749-4773). 0 for a move without step elevations."""
    elevs = m.get("elevations")
    if not elevs:
        return 0
    prev = b._elev[u.x][u.y] + elevation.unit_elevation(u, b)
    n = 0
    for i, ((x, y), e) in enumerate(zip(m.get("path") or (), elevs)):
        cur = b._elev[x][y] + e
        n += bool(m.get("backward_mask", 0) >> i & 1) and cur != prev
        prev = cur
    return n


def pair_success_prob(S: States) -> collections.Counter:
    out = collections.Counter()
    for g in S.decisions:
        b = g.board
        for u, other in _sides(g):
            rl = {_path_key(m): m for m in movement.enumerate_moves(u, b, [other],
                                                                     allow_sprint=g.allow_sprint)}
            pr = {_path_key(m): m for m in princess_paths.candidate_paths(u, b, other,
                                                                          sprint=g.allow_sprint)}
            for k in rl.keys() & pr.keys():
                out["n"] += 1
                a = rl[k]["success_probability"]
                p = pr[k].get("psr_raw", pr[k]["success_probability"])
                if a == p:
                    continue
                path = rl[k].get("path") or ()
                pil = princess_paths.water_roll_piloting(u)
                if (not rl[k].get("is_jump") and any(b._depth[x][y] for x, y in path)
                        and a == _raw_water_psr(path, b, pil)
                        and p == princess_paths._forgiven_water_psr(path, b, pil)):
                    out["T-334 water forgiveness"] += 1
                elif (n := _backward_level_rolls(u, b, rl[k])) and a == p * movement._PSR_PROBS.get(
                        movement.sprint_piloting(u.base_piloting_target()) if rl[k].get("is_sprint")
                        else u.base_piloting_target(), 0.0) ** n:
                    # the step search's backward elevation-change roll, which Princess's
                    # default search (her street / roof candidates, T-008) does not roll
                    out["T-008 backward elevation change"] += 1
                else:
                    out["other"] += 1
    return out


def pair_end_states(S: States) -> collections.Counter:
    out = collections.Counter()
    for g in S.decisions:
        for u, other in _sides(g):
            out["n"] += 1
            paths = {(m["dest_x"], m["dest_y"], m["facing"])
                     for m in princess_paths.candidate_paths(u, g.board, other, sprint=g.allow_sprint)}
            if princess_paths.candidate_end_states(u, g.board, other, sprint=g.allow_sprint) != paths:
                out["other"] += 1
    return out


# -- to-hit and expected damage ------------------------------------------------

def _fire_sides(g):
    """(clone, firing report, [(attacker, target, report weapons, report entity)]) of the
    firing state ``g``: the sides with a plan that fires (the RL side only when its gate found
    the target)."""
    c = g.clone(seed=5)
    if not _live(c.rl_unit, c.opp_units[0]):
        return c, None, []
    c._fire_plans = {}
    c._spotters = set()
    rep = c._build_firing_report()
    rl, opp = c.rl_unit, c.opp_units[0]
    sides = []
    if rep.get("rl_target_entity_id") is not None:
        sides.append((rl, opp, rep["rl_weapons"], rep["rl_entity"]))
    sides.append((opp, rl, rep["opp_weapons"][0], rep["opp_entities"][0]))
    return c, rep, [s for s in sides if c._fire_plan(s[0], s[1]).weapons]


def _plan_tns(a, d, c, plan) -> dict:
    """The plan's own to-hit number per weapon (``_Shot.tn``), at its facing and arm flip."""
    facing = (a.facing + plan.twist) % 6
    dist = firing.effective_distance(a, d, c.board)
    direction = firing._damage_direction(a, d, c.board)
    out = {}
    for wi in plan.weapons:
        s = firing._make_shot(a, d, wi, c.board, c.los_table, facing, plan.flip_arms, dist, direction)
        out[wi] = None if s is None else s.tn
    return out


def pair_to_hit(S: States) -> collections.Counter:
    out = collections.Counter()
    for g in S.firings:
        c, _rep, sides = _fire_sides(g)
        for a, d, tele, _ent in sides:
            plan = c._fire_plan(a, d)
            planned = _plan_tns(a, d, c, plan)
            cc = c.clone(seed=1)
            aa, dd = ((cc.rl_unit, cc.opp_units[0]) if a is c.rl_unit
                      else (cc.opp_units[0], cc.rl_unit))
            v = firing.declare_fire(aa, dd, cc.board, cc.los_table, cc.rng,
                                    weapon_indices=list(plan.weapons), twist=plan.twist,
                                    flip_arms=plan.flip_arms)
            declared = {s.weapon_index: s.tn for s in v.shots}
            report = {w["weapon_index"]: w.get("to_hit_value") for w in tele if w.get("can_fire")}
            blocked = dict(zip(plan.weapons, firing.prone_arm_blocked(a, list(plan.weapons))))
            # the report marks a blocked weapon (13) only for the opponent when she declared
            # first (Java builds the RL client's report before its own attacks)
            marked = _report_marks(a, c)
            for wi in plan.weapons:
                out["n"] += 1
                r, p, dcl = report.get(wi), planned[wi], declared.get(wi)
                if r == p == dcl:
                    continue
                # T-934: impossible at resolution after an earlier declared attack in the
                # other arm; the report marks it (13) only for the opponent who declared first
                if dcl is None and blocked[wi] and p is not None and r == (13 if marked else p):
                    out["prone: second arm"] += 1
                else:
                    out["other"] += 1
    return out


def _report_marks(a, c) -> bool:
    """Whether the firing report marks ``a``'s blocked prone arm weapons impossible
    (``Game._build_firing_report``, T-934): ``a`` is the opponent and declared first."""
    return a is not c.rl_unit and not c.rl_moves_first


def pair_expected_damage(S: States) -> collections.Counter:
    out = collections.Counter()
    reward = ExpectedDamageReward()
    for g in S.firings:
        c, _rep, sides = _fire_sides(g)
        units = [c.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in c.opp_units]
        for a, d, tele, ent in sides:
            out["n"] += 1
            r = reward._calc_expected_damage(tele, ent, units, entity_id=a.entity_id)
            p = reply.expected_damage(a, d, c.board, c.los_table)
            if r == p:
                continue
            out[_expected_damage_cause(a, d, c, tele, r, p)] += 1
    return out


def _expected_damage_cause(a, d, c, tele, r: float, p: float) -> str:
    """Why the reward's ``r`` and the reply blocks' ``p`` differ, term by term (no tolerance):
    each side's terms, P(hit) x damage per weapon, summed in that side's own order, must give
    its value exactly; then the weapons and to-hit numbers must be the same, and a term may
    differ only by the damage per hit -- the reward's static damage (the observation's
    ``damage``: a cluster rack whole, a variable-damage weapon at short range; D-031) against the
    reply blocks' expected damage on a hit (expected cluster hits x per-missile damage, written
    out here from ``princess_hold.expected_cluster_hits``; the variable-damage weapon at range).
    Equal terms in another order: the floating-point sum's order alone."""
    dist = c.board.hex_distance(a.x, a.y, d.x, d.y)
    weapons = a.template.weapons
    rt = {}
    for w in tele:
        if w.get("can_fire") and not w.get("impossible"):
            wd = weapons[w["weapon_index"]]
            obs_damage = wd.damage * wd.cluster_size if wd.is_cluster else wd.damage
            rt[w["weapon_index"]] = (w["to_hit_value"], obs_damage)
    pt = {}
    for wi in firing.select_weapons_under_heat(a, d, c.board, c.los_table):
        tn = firing.compute_to_hit(a, d, weapons[wi], c.board, c.los_table)
        if tn is not None:
            w = weapons[wi]
            pt[wi] = (tn, princess_hold.expected_cluster_hits(w.cluster_size) * w.damage
                      if w.is_cluster else weapon_damage_at_range(w, dist))

    def total(terms):
        s = 0.0
        for tn, dmg in terms:
            if hit_probability(tn) > 0:
                s += hit_probability(tn) * dmg
        return s
    if total(rt.values()) != r or total(pt.values()) != p:
        return "other: recomputation"
    # T-934: the report of the opponent who declared first marks her prone arm weapons after
    # one in the other arm impossible (Java's report sees her attacks); the reply blocks value
    # her plan, as Princess does. Those weapons leave the reply side; the rest are classified
    # as any other pair's
    marked = ""
    if _report_marks(a, c):
        plan = list(c._fire_plan(a, d).weapons)
        blocked = {wi for wi, b in zip(plan, firing.prone_arm_blocked(a, plan)) if b}
        if blocked and blocked <= set(pt) and not blocked & set(rt):
            marked = "T-934 report: blocked prone arm"
            pt = {wi: t for wi, t in pt.items() if wi not in blocked}
    if set(rt) != set(pt) or any(rt[w][0] != pt[w][0] for w in rt):
        return "other: weapons or to-hit"
    causes = set()
    for wi in rt:
        if rt[wi][1] != pt[wi][1]:
            causes.add("cluster rack" if weapons[wi].is_cluster else "variable damage")
    if not causes:
        return marked or "summation order"
    cause = "D-031 reward static damage: " + " + ".join(sorted(causes))
    return f"{marked} + {cause}" if marked else cause


PAIRS = {
    "table_standing": pair_table_standing,
    "los_only": pair_los_only,
    "java_los": pair_java_los,
    "rule_fire": pair_rule_fire,
    "table_rule": pair_table_rule,
    "gate_fire": pair_gate_fire,
    "princess_rule": pair_princess_rule,
    "obs_fire": pair_obs_fire,
    "rl_end_state": pair_rl_end_state,
    "princess_end_state": pair_princess_end_state,
    "success_prob": pair_success_prob,
    "end_states": pair_end_states,
    "to_hit": pair_to_hit,
    "expected_damage": pair_expected_damage,
}


def measure(name: str, board: str, exhaustive: bool = False) -> dict:
    if name in ("rl_end_state", "obs_fire"):
        c = _rl_moves_cached(board, exhaustive)[name == "obs_fire"]
    else:
        c = PAIRS[name](_states(board, exhaustive))
    return dict(sorted(c.items()))


def survey(exhaustive: bool = False) -> dict:
    return {board: {name: measure(name, board, exhaustive) for name in PAIRS} for board in BOARDS}

# ---------------------------------------------------------------------------
# Pinned: Woodland, Desert Mountain 2, BattleForce 2 (the default states); re-recorded since
# T-880 (Java's deployment facings and initiative roll: other dice). T-934: the same states;
# "prone: second arm" +9 each (Java's rule also blocks the first arm's weapons declared after
# the other arm's), and the report's marks of a prone unit that declared first (5 / 3 / 4)
# ---------------------------------------------------------------------------

PINNED: dict = {'woodland': {'table_standing': {'n': 1000},
              'los_only': {'n': 1000},
              'java_los': {'T-079 divided line: cover': 1, 'n': 1190},
              'rule_fire': {'n': 192},
              'table_rule': {'n': 192, 'obs_los_rule/prone': 8},
              'gate_fire': {'T-007/prone': 1, 'n': 96},
              'princess_rule': {'n': 192},
              'obs_fire': {'n defensive cover': 845,
                           'n los': 1135,
                           'n offensive cover': 845},
              'rl_end_state': {'n': 1135},
              'princess_end_state': {'n': 916},
              'success_prob': {'n': 23195},
              'end_states': {'n': 68},
              'to_hit': {'n': 347, 'prone: second arm': 32},
              'expected_damage': {'D-031 reward static damage: cluster rack': 28,
                                  'T-934 report: blocked prone arm + D-031 reward static damage: cluster rack': 5,
                                  'n': 124}},
 'desert': {'table_standing': {'n': 1000},
            'los_only': {'n': 1000},
            'java_los': {'n': 1198},
            'rule_fire': {'n': 200},
            'table_rule': {'n': 200},
            'gate_fire': {'n': 100},
            'princess_rule': {'n': 200},
            'obs_fire': {'n defensive cover': 289, 'n los': 758, 'n offensive cover': 289},
            'rl_end_state': {'n': 758},
            'princess_end_state': {'n': 587},
            'success_prob': {'n': 16394},
            'end_states': {'n': 68},
            'to_hit': {'n': 245, 'prone: second arm': 34},
            'expected_damage': {'D-031 reward static damage: cluster rack': 24,
                                'T-934 report: blocked prone arm + D-031 reward static damage: cluster rack': 3,
                                'n': 76}},
 'bf2': {'table_standing': {'n': 1000},
         'los_only': {'n': 1000},
         'java_los': {'n': 1072},
         'rule_fire': {'n': 138},
         'table_rule': {'n': 138, 'obs_los_rule/prone': 8},
         'gate_fire': {'T-007/prone': 4, 'n': 69},
         'princess_rule': {'n': 138},
         'obs_fire': {'n defensive cover': 641,
                      'n los': 769,
                      'n offensive cover': 641,
                      'obs_los_rule/water: defensive cover': 25},
         'rl_end_state': {'n': 769},
         'princess_end_state': {'n': 508},
         'success_prob': {'T-334 water forgiveness': 16, 'n': 15317},
         'end_states': {'n': 52},
         'to_hit': {'n': 277, 'prone: second arm': 35},
         'expected_damage': {'D-031 reward static damage: cluster rack': 21,
                             'T-934 report: blocked prone arm + D-031 reward static damage: cluster rack': 4,
                             'n': 95}}}

# ---------------------------------------------------------------------------
# City (Downtown): the RL list from Java's step search (T-741); re-recorded on its merge and
# since T-880 (Java's deployment facings and initiative roll: other dice) and T-934 (a prone
# mek's blocked arm weapons roll their dice: other games).
# ---------------------------------------------------------------------------

DOWNTOWN: dict = {'table_standing': {'n': 1000},
 'los_only': {'n': 1000},
 'java_los': {'n': 1157},
 'rule_fire': {'n': 222},
 'table_rule': {'n': 222},
 'gate_fire': {'n': 111},
 'princess_rule': {'n': 222},
 'obs_fire': {'n defensive cover': 51, 'n los': 529, 'n offensive cover': 51},
 'rl_end_state': {'n': 529},
 'princess_end_state': {'n': 229},
 'success_prob': {'n': 11338},
 'end_states': {'n': 84},
 'to_hit': {'n': 151, 'prone: second arm': 16},
 'expected_damage': {'D-031 reward static damage: cluster rack': 11,
                     'T-934 report: blocked prone arm + D-031 reward static damage: cluster rack': 1,
                     'n': 56}}

#: the difference classes the sweep may meet (with any count); anything else fails it
KNOWN_CAUSES = ("T-079 divided line", "obs_los_rule/", "T-007/", "java floor table",
                "get-up cannot succeed", "T-334 water forgiveness", "prone: second arm",
                "T-008 backward elevation change",
                "D-031 reward static damage: ", "summation order",
                "T-934 report: blocked prone arm")


def _differences(got: dict) -> dict:
    return {k: v for k, v in got.items() if not k.startswith("n")}


@pytest.mark.parametrize("board", list(BOARDS))
def test_pairs(board):
    """Every pair on the board's default states: no difference without a known cause, and the
    known ones at their pinned counts (``n``: how many were compared)."""
    _assert_reached_by_play(_states(board))
    want = DOWNTOWN if board == "downtown" else PINNED[board]
    got = {name: measure(name, board) for name in PAIRS}
    unknown = {n: _differences(c) for n, c in got.items()
               if any(k.startswith("other") for k in c)}
    assert not unknown, f"differences without a known cause on {board}: {unknown}"
    moved = {n: (got[n], want.get(n)) for n in PAIRS if got[n] != want.get(n)}
    assert not moved, (
        f"{board}: counts moved (got, pinned): {moved}. After a sim change that moves games, "
        "re-record with python tests/test_self_consistency.py")


def _assert_reached_by_play(S: States) -> None:
    """The states are not only fresh starts: rounds past the third, damage, heat, a prone
    unit, both initiative orders."""
    units = [u for g in S.decisions for u in (g.rl_unit, *g.opp_units)]
    assert len(S.decisions) >= 15 and S.firings
    assert any(g.round > 3 for g in S.decisions)
    assert any(u.heat > 0 for u in units)
    assert any(u.armor[loc][0] < u.template.armor[loc][0] for u in units for loc in range(len(u.armor)))
    if S.board != "downtown":   # (its streets keep the units apart in ten rounds)
        assert any(u.prone for g in S.decisions[1:] for u in (g.rl_unit, *g.opp_units))
    assert {g.rl_moves_first for g in S.decisions} == {True, False}


@pytest.mark.exhaustive
@pytest.mark.parametrize("board", list(BOARDS))
@pytest.mark.parametrize("name", list(PAIRS))
def test_pair_exhaustive(name, board):
    """The sweep (``EXHAUSTIVE``: four pairings, eight games each of 25 rounds, every move of
    every decision state, every hex pair): every difference has a known cause."""
    got = measure(name, board, True)
    bad = [k for k in _differences(got) if not k.startswith(KNOWN_CAUSES)]
    assert got and not bad, (name, board, got)


# ---------------------------------------------------------------------------
# Seeded errors: an error put into one side of each pair fails its comparison
# ---------------------------------------------------------------------------

def _flip(fn, every=5):
    """``fn`` with its boolean result inverted on some inputs (those whose int arguments sum to
    a multiple of ``every``)."""
    def wrapped(*a, **k):
        r = fn(*a, **k)
        return (not r) if sum(x for x in a if type(x) is int) % every == 0 else r
    return wrapped


def _seed_los_effects(mp):
    orig = L.los_effects

    def f(*a, **k):
        los, mod, cover = orig(*a, **k)
        return (los, mod + 1, cover) if los and sum(a[1:3]) % 3 == 0 else (los, mod, cover)
    mp.setattr(L, "los_effects", f)


def _seed_java_los(mp):
    orig = L.java_los

    def f(*a, **k):
        j = orig(*a, **k)
        if j.has_los() and a[1] % 2 == 0:
            j.light += 1
        return j
    mp.setattr(L, "java_los", f)


def _seed_fire_line(mp):
    orig = firing.unit_fire_los

    def f(a, d, *rest):
        los, mod, cover = orig(a, d, *rest)
        return (los, mod, not cover) if los and not _divided(a, d) else (los, mod, cover)
    mp.setattr(firing, "unit_fire_los", f)


def _seed_obs_line(mp):
    """The observation's line (``unit_los`` on ``Game.obs_los_table``) loses the line's cover:
    the observation's side, since with ``obs_divided_java`` it reads fire's own function."""
    orig = firing.unit_los

    def f(a, d, *rest):
        los, mod, cover = orig(a, d, *rest)
        return (los, mod, not cover) if los else (los, mod, cover)
    mp.setattr(firing, "unit_los", f)


def _seed_table(mp):
    mp.setattr(L.LosTable, "has_los", _flip(L.LosTable.has_los, 3))
    mp.setattr(L.JavaSideLos, "has_los", _flip(L.JavaSideLos.has_los, 3))   # the observation's view


def _seed_gate(mp):
    mp.setattr(game_combat.CombatPhaseMixin, "_find_closest_enemy_with_los", lambda self: None)


def _seed_princess(mp):
    mp.setattr(princess, "java_table_los", lambda *a, **k: True)


def _seed_execution(mp):
    """Execution counts one hex too many on a long move."""
    from megamek_gym.sim import game_movement
    orig = game_movement.MovementPhaseMixin._execute_move_steps

    def f(self, unit, moves, action, enemy_xy=None):
        info = orig(self, unit, moves, action, enemy_xy)
        if unit.moved_hexes >= 2:
            unit.moved_hexes += 1
        return info
    mp.setattr(game_movement.MovementPhaseMixin, "_execute_move_steps", f)


def _seed_rl_probability(mp):
    orig = movement.enumerate_moves

    def f(unit, *a, **k):
        out = orig(unit, *a, **k)
        for m in out:
            if m["mp_used"] > unit.walk_mp:
                m["success_probability"] *= 0.99
        return out
    mp.setattr(movement, "enumerate_moves", f)


def _seed_end_states(mp):
    orig = princess_paths.candidate_end_states
    mp.setattr(princess_paths, "candidate_end_states",
               lambda *a, **k: set(sorted(orig(*a, **k))[1:]))


def _seed_to_hit(mp):
    orig = firing.compute_to_hit

    def f(*a, **k):
        tn = orig(*a, **k)
        return tn + 1 if tn is not None and k.get("twisted_facing") is not None else tn
    mp.setattr(firing, "compute_to_hit", f)


def _seed_expected(mp):
    orig = reply.expected_damage
    mp.setattr(reply, "expected_damage", lambda *a, **k: orig(*a, **k) * 1.25)


SEEDED = {
    "table_standing": _seed_los_effects,
    "los_only": lambda mp: mp.setattr(L, "los_only", _flip(L.los_only)),
    "java_los": _seed_java_los,
    "rule_fire": _seed_obs_line,
    "table_rule": _seed_table,
    "gate_fire": _seed_gate,
    "princess_rule": _seed_princess,
    "obs_fire": _seed_fire_line,
    "rl_end_state": _seed_execution,
    "princess_end_state": _seed_execution,
    "success_prob": _seed_rl_probability,
    "end_states": _seed_end_states,
    "to_hit": _seed_to_hit,
    "expected_damage": _seed_expected,
}


def test_seeded_errors_fail():
    """For every pair, an error seeded into one side makes it report a difference without a
    known cause (on a few Woodland states, where it reports none without the error). One test,
    so that the states are built once."""
    assert set(SEEDED) == set(PAIRS)
    S = _few()
    missed = {}
    for name, seed in SEEDED.items():
        base = PAIRS[name](S)
        assert base and not [k for k in base if k.startswith("other")], (name, base)
        with pytest.MonkeyPatch.context() as mp:
            seed(mp)
            seeded = PAIRS[name](S)
        if not [k for k in seeded if k.startswith("other")]:
            missed[name] = (dict(base), dict(seeded))
    assert not missed, missed


def test_backward_elevation_change_class():
    """The ``T-008 backward elevation change`` class of ``success_prob``, on a Downtown state of
    the exhaustive sweep (a Locust on the street at (10, 12) facing north, backward paths onto
    the roof of (13, 14) / (13, 15)): those moves carry the step search's roll and are classed;
    with the RL side's probability on them off by 1 % they are ``other``, so the class is
    checked per move, not a catch-all."""
    from megamek_gym.sim.game import Game
    from tests.sim_validation.corpus import board_for
    b = board_for(BOARDS["downtown"])
    g = Game(rl_unit_name="Locust LCT-1V", opponent_unit_names="Locust LCT-1V", board=b,
             rl_start=(10, 12), opp_starts=(1, 1))
    g.reset(seed=0)
    g.rl_unit.place(10, 12, 0)
    g.rl_unit.facing = 0
    g.rl_unit.prone = False
    S = States("downtown", [g], [], DEFAULT)
    got = pair_success_prob(S)
    assert got["T-008 backward elevation change"] > 0 and not got["other"], dict(got)
    with pytest.MonkeyPatch.context() as mp:
        orig = movement.enumerate_moves

        def f(unit, board, *a, **k):
            out = orig(unit, board, *a, **k)
            for m in out:
                if _backward_level_rolls(unit, board, m):
                    m["success_probability"] *= 0.99
            return out
        mp.setattr(movement, "enumerate_moves", f)
        seeded = pair_success_prob(S)
    assert not seeded["T-008 backward elevation change"]
    assert seeded["other"] == got["T-008 backward elevation change"], (dict(got), dict(seeded))


def _literal(d: dict) -> str:
    import pprint
    return pprint.pformat(d, width=100, sort_dicts=False)


if __name__ == "__main__":
    ex = "--exhaustive" in sys.argv
    table = survey(ex)
    if ex:
        print(_literal(table))
    else:
        print("PINNED = " + _literal({b: v for b, v in table.items() if b != "downtown"}))
        print("DOWNTOWN = " + _literal(table["downtown"]))
