"""Princess's water hazard (``megamek_gym/sim/princess_hazard.py``) against the real Princess.

Java's ``BasicPathRanker.rankPath`` adds ``checkPathForHazards`` to the damage
she expects to take on a path (BasicPathRanker.java:852). The fixture
``tests/data/princess_hazard_states.json.gz``
(``tools/validation/princess_hazard_states.py``; megamek branch
``rl-hazard-dump``: the ``[rl-paths-hazard]`` line of ``rl.debug.paths``) holds
real-Princess decisions on BattleForce 2 and City (Downtown) with, per ranked
path, its steps, Java's rank and Java's ``damageExpectedPath``, and the armor
per location the ranker read.

``TestAgainstJava``:

* ``test_hazard_of_javas_own_paths``: Java's value on **every** stored ranked
  path without a building step, from Java's own steps (a walk over the step
  list written here, the module's ``hex_hazard`` per hex) -- the rule itself,
  whatever the sim enumerates; ``COVERAGE``: the cases the stored paths hold;
* ``test_the_building_term_is_not_ported``: on the paths with a step in a
  building hex Java's value is above the water term (``calcBuildingHazard``);
* ``test_hazard_and_rank_of_the_sims_paths``: the sim's own decision for the
  stored state (``princess_longrange.ranked_list`` as ``Game._opponent_moves``
  calls it: her unit paths or her long-range list): ``path_hazard`` of every
  sim path whose end state Java ranked, and its rank bit for bit unless
  another term of her score is off for the path (the score without the
  hazard is not Java's either);
* controls: each rule taken away or added is reported, in both directions.

``TestRules`` needs no fixture.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_hazard_states as hs  # noqa: E402
import princess_path_states as ps  # noqa: E402

from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess, princess_hazard as ph  # noqa: E402
from megamek_gym.sim import princess_longrange as lr  # noqa: E402
from megamek_gym.sim import princess_paths as pp  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402
from megamek_gym.sim.los import LosTable  # noqa: E402
from megamek_gym.sim.unit import Location, Unit, UNIT_TEMPLATES  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "princess_hazard_states.json.gz"
BATTLEFORCE = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
WOODLAND = "Map Set 6/16x17 Woodland"
SHORT = {BATTLEFORCE: "BattleForce", DOWNTOWN: "Downtown"}

HD, CT, RT, LT, RA, LA, RL, LL = range(8)


@lru_cache(maxsize=1)
def _fixture():
    return hs.load_fixture(FIXTURE)


@lru_cache(maxsize=None)
def _board(name: str):
    import warnings
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MegaMekSimEnv._load_board(MegaMekConfig(board=name, backend="sim",
                                                       megamek_dir="../megamek"))


@lru_cache(maxsize=None)
def _los(name: str) -> LosTable:
    return LosTable(_board(name))


def _ident(d: dict) -> tuple:
    return (d["scenario"], d["unit"].split()[0], d["seed"], d["round"], d["k"])


def _bare(d: dict) -> frozenset[int]:
    """Her locations without armor: ``getArmor(loc) <= 0`` as Java logged it
    for the entity the ranker read."""
    return frozenset(i for i, a in enumerate(d["armor"]) if a <= 0)


# ---------------------------------------------------------------------------
# Java's own paths
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"<[^>]*>|.")


def _java_steps(steps: str, x: int, y: int, facing: int, prone: bool, board):
    """Java's step list walked from her state: per step the hex it is in,
    ``MoveStep.isProne`` after it and the step; and whether the path jumps."""
    seq, jump = [], False
    for t in _TOKEN.findall(steps):
        if t == "U":
            prone = False
        elif t == "L":
            facing = (facing + 5) % 6
        elif t == "R":
            facing = (facing + 1) % 6
        elif t in "FB":
            x, y = board.neighbor_table[x][y][facing if t == "F" else (facing + 3) % 6]
        elif t == "J":
            jump = True
        seq.append(((x, y), prone, t))
    return seq, jump


def _water(board, h, bridge_is_water: bool = False) -> int:
    """Depth of the water a unit in hex *h* stands in: none on a bridge deck."""
    if board._bridge_cf[h[0]][h[1]] > 0 and not bridge_is_water:
        return 0
    return board._depth[h[0]][h[1]]


def _hazard_of_java_path(seq, jump, bare, board, variant: str | None = None) -> float:
    """``checkPathForHazards`` on Java's own step list (BasicPathRanker.java
    :1394-1445): a jump -> the landing hex with the last step; else every
    step whose hex is not the hex of the step before it. *variant*: a rule
    changed on purpose (the controls)."""
    hex_hazard = _VARIANT_HEX.get(variant, ph.hex_hazard)
    bridge = variant == "a bridge hex is water"
    if not seq:
        return 0.0
    if jump and variant != "a jump is scored like a walk":
        return hex_hazard(_water(board, seq[-1][0], bridge), seq[-1][1], bare)
    start = seq[0][0] if seq[0][2] not in ("F", "B") else None     # a step on her start hex
    total, prev = 0.0, None
    if variant == "the start hex always counts" and start is None and not jump:
        # a path whose first step leaves her hex
        total += hex_hazard(_water(board, _START[0], bridge), _START[1], bare)
    for h, prone, _t in seq:
        if h == prev:
            continue
        prev = h
        if variant == "the start hex never counts" and h == start:
            start = None
            continue
        if variant == "a prone step is scored standing":
            prone = False
        total += hex_hazard(_water(board, h, bridge), prone, bare)
    return total


# the start hex and prone state of the decision being walked (the
# "start hex always counts" control reads it)
_START = [(0, 0), False]


def _legs_only(depth, prone, bare):
    return ph.hex_hazard(min(depth, 1), False, bare)


def _deadly(*locs):
    locs = frozenset(locs)

    def hex_hazard(depth, prone, bare):
        if depth <= 0 or not bare:
            return 0.0
        if depth >= 2 or prone:
            return 1000.0 if locs & bare else 50.0 * len(bare)
        return 50.0 * len(bare & {RL, LL})
    return hex_hazard


_VARIANT_HEX = {
    "depth 2 submerges the legs only": _legs_only,
    "the right torso is not deadly": _deadly(HD, CT),
    "the left torso is deadly too": _deadly(HD, CT, RT, LT),
    "the center torso is not deadly": _deadly(HD, RT),
    "a standing mek's arms are in the water": lambda d, p, b: ph.hex_hazard(d, True, b),
}


def _java_paths(d: dict):
    """Per stored ranked path: (packed record, rank, Java's hazard, the walk
    of its steps, jumping, has a non-jump step in a building hex)."""
    b, o = _board(d["board"]), d["opp"]
    out = []
    for packed, steps, rank, _dmg, hz in d["ranked"]:
        seq, jump = _java_steps(steps, o["x"], o["y"], o["facing"], d["path_prone"], b)
        building = not jump and any(b.has_building(*s[0]) for s in seq)
        out.append((packed, rank, float(hz), seq, jump, building))
    return out


def _replays(d: dict) -> bool:
    """Do the stored paths end where their records say, walked from her
    logged state? (False: a list Java's enumerator found from an earlier
    state.)"""
    b, o = _board(d["board"]), d["opp"]
    for packed, steps, *_ in d["ranked"]:
        seq, _jump = _java_steps(steps, o["x"], o["y"], o["facing"], d["path_prone"], b)
        end = seq[-1][0] if seq else (o["x"], o["y"])
        if end != (packed & 31, packed >> 5 & 31):
            return False
    return True


def _java_differences(variant: str | None = None, bare_fn=_bare) -> int:
    """Stored ranked paths (no building step) whose Java hazard the walk does
    not give."""
    n = 0
    for d in _fixture()[1]:
        if not _replays(d):
            continue
        b, bare = _board(d["board"]), bare_fn(d)
        _START[:] = [(d["opp"]["x"], d["opp"]["y"]), d["path_prone"]]
        for _packed, _rank, hz, seq, jump, building in _java_paths(d):
            if not building:
                n += _hazard_of_java_path(seq, jump, bare, b, variant) != hz
    return n


def _coverage() -> Counter:
    """What the stored paths with a hazard exercise (paths per case)."""
    n = Counter()
    for d in _fixture()[1]:
        if not _replays(d):
            continue
        b, bare, o = _board(d["board"]), _bare(d), d["opp"]
        destroyed = frozenset(i for i, a in enumerate(d["armor"]) if a < 0)
        start = (o["x"], o["y"])
        for _packed, _rank, hz, seq, jump, building in _java_paths(d):
            if building:
                continue
            n["paths"] += 1
            on_deck = [s for s in seq if b._bridge_cf[s[0][0]][s[0][1]] > 0]
            if on_deck and bare & {RL, LL} and not jump:
                n["bridge deck stepped on with a bare leg (no term for the hex)"] += 1
            if (not seq and _water(b, start)
                    and ph.hex_hazard(_water(b, start), d["path_prone"], bare)):
                n["the empty path in water that would score (0)"] += 1
            if (seq and seq[0][2] in "FB" and ph.hex_hazard(_water(b, start), False, bare)
                    and not jump):
                n["first step leaves a water hex that would score (not counted)"] += 1
            if not hz:
                continue
            n["with a hazard"] += 1
            n[f"value {hz:g}"] += 1
            if jump:
                depth = _water(b, seq[-1][0])
                n[f"jump landing, depth {depth}"] += 1
                if depth >= 2 and hz == 1000:
                    n[f"jump into depth 2, 1000 by {sorted(bare & {HD, CT, RT})}"] += 1
                continue
            prev = None
            for i, (h, prone, tok) in enumerate(seq):
                if h == prev:
                    continue
                prev = h
                depth = _water(b, h)
                v = ph.hex_hazard(depth, prone, bare)
                if not v:
                    continue
                at_start = h == start and all(s[0] == h for s in seq[:i + 1])
                if at_start:
                    n[f"start hex counted, {'prone' if prone else 'standing'} step {tok}"] += 1
                else:
                    n[f"hex of depth {depth} entered"] += 1
                if v == 1000:
                    n[f"1000 by {sorted(bare & {HD, CT, RT})}"] += 1
                elif depth >= 2 or prone:
                    n["every location submerged, 50 a bare one"
                      + (" (left torso among them)" if LT in bare else "")] += 1
                if destroyed & ({RL, LL} if depth < 2 and not prone else destroyed):
                    n["a destroyed location counted"] += 1
    return n


# ---------------------------------------------------------------------------
# The sim's decision on the stored state
# ---------------------------------------------------------------------------

def _units(d: dict):
    """The stored units as the sim holds them (``test_princess_longrange``'s
    reconstruction: weapons of destroyed locations, jets as Java's jump MP)."""
    import tests.test_princess_longrange as tl
    return tl._units(d)


def _sim_decision(d: dict):
    """``Game._opponent_moves`` on a stored decision -> (reason it is not
    compared, or None; ``Choice``; her unit; her observation dict; the
    ranking function of the decision, paths -> order keys)."""
    b, o = _board(d["board"]), d["opp"]
    if o["mp_used"] > 0:
        return "her unit has moved", None, None, None, None
    if not _replays(d):
        return "stale list", None, None, None, None
    try:
        opp, rl = _units(d)
    except AssertionError:
        return "jump MP not reproducible", None, None, None, None
    if (opp.walk_mp, opp.run_mp, opp.jump_mp) != tuple(d["java"][k] for k in ("wmp", "rmp", "jmp")):
        return "MP not Java's", None, None, None, None
    obs = princess_view(opp)
    if ph.bare_locations(obs) != _bare(d) or opp.prone != d["path_prone"]:
        # the observation is the round's, the ranker's entity can be older
        # (the round a location is destroyed by inject_state) or the armor
        # can have changed since (a failed get-up's fall)
        return "stored units are not the ranker's", None, None, None, None
    rl_xy = (rl.x, rl.y)
    was = tuple(d["rl_was"]) if d["rl_moved"] else None
    paths = pp.RoundPaths(opp, b, was if was is not None else rl_xy)
    cands = paths.after_enemy_move(rl_xy)
    as_moved = d["rl_moved"] or d["rl_immobile"]
    ends, reach = None, set()
    if not as_moved:
        ends = {(m["dest_x"], m["dest_y"], m["facing"]) for m in pp.candidate_paths(rl, b, [opp])}
        reach = {(x, y) for x, y, _f in ends}
    anchor = tuple(d["anchor"]) if d["anchor"] else None
    rl_obs, hexes, los = princess_view(rl), b.to_obs_hexes(), _los(d["board"])
    dmg = princess._sum_weapon_damage(obs, 1)

    def keys_fn(moves):
        return princess._order_keys(moves, obs, rl_obs, b, hexes, los, as_moved, anchor,
                                    reach, ends)

    choice = lr.ranked_list(opp, b, cands, rl_xy,
                            lambda: paths.long_paths(rl_xy, dmg, rl.is_crippled()),
                            keys_fn, dmg, calc_enemy_xy=paths.calc_hex(rl_xy),
                            others={rl_xy: rl.template.tonnage})
    if choice.behavior != d["java"]["behavior"]:
        return "behaviour is not Java's", None, None, None, None
    return None, choice, opp, obs, keys_fn


def _compare_decisions(path_hazard=None):
    """Every fixture decision in which a path Java ranked has a water hazard,
    through the sim's decision. Per end state Java ranked and the sim holds
    (an end state listed several times -- a long-range list holds a path and
    its copies -- entry by entry, as multisets):

    * the hazard: Java's values among the sim's, and no other value there;
    * the rank: Java's, bit for bit -- or *another term* of her score is off
      for the path: the sim's score without the hazard is not Java's rank +
      hazard either (to 1e-6). A path whose score without the hazard is
      Java's and whose rank is not is the term's fault.

    Returns (counts per board, decisions with a hazard that differs, end
    states whose rank is the term's fault). A decision whose hazard values
    agree but where Java's list holds an end state more often than the sim's
    (list composition, not the term) is counted under "end state listed more
    often in Java's list" and is not a hazard difference."""
    path_hazard = path_hazard or ph.path_hazard
    counts = {"BattleForce": Counter(), "Downtown": Counter()}
    hazard_diff, faults = [], []
    for d in _fixture()[1]:
        java = _java_paths(d)
        if not any(hz for _p, _r, hz, _s, _j, building in java if not building):
            continue
        n = counts[SHORT[d["board"]]]
        n["decisions"] += 1
        skip, choice, opp, obs, keys_fn = _sim_decision(d)
        if skip:
            n["not compared: " + skip] += 1
            continue
        long_range = choice.long_range is not None and choice.long_range.result == "long"
        n["compared, " + ("long-range list" if long_range else "unit paths")] += 1
        ctx = ph.hazard_context(obs, _board(d["board"]))
        # the same paths scored without the term
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(princess, "hazard_context", lambda *a: None)
            bare_keys = keys_fn(choice.paths)
        sim_h: dict = {}
        sim_r: dict = {}
        for m, k, k0 in zip(choice.paths, choice.keys, bare_keys):
            key = ps.sim_path_key(m, opp, obs)
            sim_h.setdefault(key, Counter())[path_hazard(m, ctx)] += 1
            sim_r.setdefault(key, []).append((k[0], k0[0]))
        java_h: dict = {}
        java_r: dict = {}
        in_building = set()
        for packed, rank, hz, _seq, _jump, building in java:
            java_h.setdefault(packed, Counter())[hz] += 1
            java_r.setdefault(packed, []).append((rank, hz))
            if building:
                in_building.add(packed)
        common = (set(sim_h) & set(java_h)) - in_building
        if any(set(sim_h[k]) != set(java_h[k]) for k in common):
            hazard_diff.append(_ident(d))
        elif any(java_h[k] - sim_h[k] for k in common):
            n["end state listed more often in Java's list"] += 1
        clean = True
        for k in common:
            wet = "with a hazard" if any(java_h[k]) else "without a hazard"
            left = list(sim_r[k])
            exact = True
            for rank, hz in java_r[k]:
                hit = next((e for e in left if e[0] == rank), None)
                if hit is not None:
                    left.remove(hit)
                    continue
                exact = False
                if any(abs(e[1] - (rank + hz)) <= 1e-6 for e in left):
                    faults.append((_ident(d), k, rank, hz))
            n[f"end states {wet}"] += 1
            n[f"end states {wet}: rank exact"] += exact
            clean = clean and exact
        n["decisions with every rank exact"] += clean
    return {b: dict(n) for b, n in counts.items()}, hazard_diff, faults


# Fixture: 412 of the 4,878 decisions collected in 534 Java games
# (tools/validation/princess_hazard_states.py build: per scenario and unit up
# to 8 of the 581 decisions with a water hazard, spread over the state
# classes seen, and one with a bare location and no hazard). Scenarios:
# start hexes at the pond / the bridge of BattleForce 2 and at / in
# Downtown's two water hexes; "...leg / arm / rt / lt", "deepin...": a
# location of her unit destroyed before the first move (inject_state
# destroy_locations: the only armor state the bridge can give her unit)
FIXTURE_DECISIONS = {"bridge": 18, "bridgeleg": 38, "corner": 18, "deep": 23, "deeparm": 25,
                     "deepin": 35, "deepinlt": 35, "deepleg": 45, "deeplt": 25, "deeprt": 26,
                     "north": 19, "pond": 27, "pondarm": 12, "pondleg": 35, "pondlt": 15,
                     "pondrt": 16}
# decisions whose ranked paths hold an entity object older than the game's
# (the logged armor is that object's): none made it into the fixture (the
# collection has 97 of 4,878)
FIXTURE_OLD_ENTITY = 0
# test_hazard_of_javas_own_paths: every stored path, 0 differences
JAVA_PATHS = {"decisions": 412, "paths": 67622, "with a hazard": 7161,
              "paths with a building step": 36}
# What the stored paths exercise (paths per case). Not in any stored path, so
# from source only (TestRules): a bare head (a mek without head armor is
# rare and short-lived)
COVERAGE = {
    "paths": 67622, "with a hazard": 7161,
    "value 50": 5611, "value 100": 1282, "value 150": 23, "value 200": 12, "value 1000": 233,
    "hex of depth 1 entered": 294, "hex of depth 2 entered": 30,
    "jump landing, depth 1": 1921, "jump landing, depth 2": 450,
    "start hex counted, standing step L": 692, "start hex counted, standing step R": 1522,
    "start hex counted, standing step U": 960,
    "start hex counted, standing step <CLIMB_MODE_ON>": 510,
    "start hex counted, prone step L": 103, "start hex counted, prone step R": 115,
    "start hex counted, prone step <CLIMB_MODE_ON>": 607,
    "first step leaves a water hex that would score (not counted)": 857,
    "the empty path in water that would score (0)": 201,
    "bridge deck stepped on with a bare leg (no term for the hex)": 48,
    "a destroyed location counted": 4786,
    "every location submerged, 50 a bare one": 2346,
    "every location submerged, 50 a bare one (left torso among them)": 1074,
    # the right torso alone makes the hex 1000 (ProtoMek.LOC_TORSO == 2)
    "1000 by [2]": 39, "jump into depth 2, 1000 by [2]": 144,
    "1000 by [1]": 2, "jump into depth 2, 1000 by [1]": 42,
    "jump into depth 2, 1000 by [1, 2]": 6,
}
# test_hazard_and_rank_of_the_sims_paths, per board: the 320 decisions with a
# water hazard. Hazard: every end state compared, 0 differences. Rank: per
# end state Java's bit for bit, or another term of her score is off for the
# path (0 the term's fault). Those other terms are older than this port and
# show here because every ranked path is compared, not the first 20, on
# states the older fixtures do not hold -- her unit or the enemy in or at
# the water, often lying in it (former backlog row "Princess's ranks below the first 20
# on water boards"; on Downtown also the building term and her estimates in
# the depth-2 hex). "behaviour is not Java's": all 26 on BattleForce 2 with
# her unit prone in the pond before her line of sight was Java's). Since
# 2026-11-30 the RL unit's jump jets are Java's too (``test_princess_longrange._units``):
# before, a Jenner that had lost jets was rebuilt with 5 jump MP, and its
# potential locations (flank kick, unmoved-enemy area) were the sim's for
# 5 MP -- BattleForce 2 80 -> 86 decisions with every rank exact. Since
# 2026-11-30 her paths from a prone start have no water-entry roll in their
# success probability (``princess_paths.water_roll_piloting``;
# ``TestProneStartWaterRoll``): BattleForce 2 86 -> 88.
# Since 2026-11-30 her moved-enemy line of sight is Java's
# ``getCachedLos`` (``princess.los_as_they_stand``: Java's table of standing
# meks on hex floors, and the units as they stand;
# docs/experiments/2026-11-30-princess-los-state.md): before it 26 BattleForce 2
# and 20 Downtown decisions were "behaviour is not Java's". With all three
# (merged on batch-1201, 2026-12-01) BattleForce 2 has 105 decisions with
# every rank exact (88 with the jets and the roll alone, 91 with the line of
# sight alone), Downtown 129 (71 / 128). And since 2026-12-01 her searches
# no longer step off the deck into the water (movement._deck_water_steps;
# Java's legality filter, Entity.calcElevation + isElevationValid; alone:
# BattleForce 2 88 -> 99 decisions with every rank exact): with all four
# BattleForce 2 105 -> 116, 38 more end states compared, 117 more exact;
# Downtown unchanged. Since 2026-12-16 her long-range ground search never
# steps into water with a leg's armor gone (``underwaterLegBreachCheck``,
# 2026-12-16-port-small-terrain-terms): 10 pondleg decisions (a destroyed
# leg: MoveToContact against NoPathToDestination before) are compared, all
# exact, and the north Locust seed 4 round 14 long-range list (once "end
# state listed more often in Java's list") is exact: BattleForce 2 125 -> 136
# decisions with every rank exact. The 4 still not Java's all have her unit
# lying in depth-1 water: BattleForce 2 3 (pondleg Hunchback seed 1 round 3
# and bridgeleg Locust seed 0 round 5, a destroyed leg: Java MoveToContact,
# the sim NoPathToDestination, her long-range search, not in this dump; pond
# Hunchback seed 6 round 3: Engaged in Java, MoveToContact in the sim; the two
# one-legged ones are TODO.md T-500),
# Downtown 1 (deepleg Trebuchet seed 2 round 4, a destroyed leg: Engaged in
# Java, NoPathToDestination in the sim).
# Under each merged rule alone (the old-record controls): the hazard is
# still Java's on every path (no hazard difference, no fault of the term),
# and the rank-exact counts per board drop to these (decisions with every
# rank exact, end states with / without a hazard ranked exactly): the rank
# term the switch owns
_RANK_EXACT_KEYS = ("decisions with every rank exact", "end states with a hazard: rank exact",
                    "end states without a hazard: rank exact")
RANK_EXACT_MERGED = {
    "closing": {"BattleForce": (43, 361, 561), "Downtown": (29, 210, 419)},
    "unmoved": {"BattleForce": (77, 1012, 19315), "Downtown": (97, 2818, 19622)},
    "physical": {"BattleForce": (86, 2228, 19949), "Downtown": (81, 2751, 20675)},
    "hold": {"BattleForce": (128, 2485, 20614), "Downtown": (146, 3008, 21724)},
}


def _merged_rank_exact() -> dict:
    """``_compare_decisions``'s rank-exact counts per board; asserts the
    hazard itself is Java's everywhere (a control's switch owns a rank term,
    not the hazard)."""
    n, hazard_diff, faults = _compare_decisions()
    assert hazard_diff == [] and faults == []
    return {b: tuple(c[k] for k in _RANK_EXACT_KEYS) for b, c in n.items()}


SIM_DECISIONS = {
    "BattleForce": {"decisions": 147, "compared, unit paths": 101, "compared, long-range list": 40,
                    # 117 / 20,617 / 20,526 before the success-probability cache was
                    # filled in validation (a path the collapse rule drops seeds
                    # nothing) and a bridge-wrapped jump onto the deck rolled for
                    # the water (princess_paths._climb_off_landings), 2026-12-15;
                    # 125 / 2,405 / 2,403 / 20,650 / 20,586 before the leg-breach
                    # water rule (2026-12-16)
                    "decisions with every rank exact": 136,
                    "end states with a hazard": 2487,
                    "end states with a hazard: rank exact": 2485,
                    "end states without a hazard": 20696,
                    "end states without a hazard: rank exact": 20634,
                    "not compared: behaviour is not Java's": 3,
                    "not compared: her unit has moved": 2,
                    "not compared: stored units are not the ranker's": 1},
    "Downtown": {"decisions": 173, "compared, unit paths": 128, "compared, long-range list": 43,
                 # 129 / 22,116 / 21,046 before her search took Java's
                 # building steps (T-454, 2026-12-16)
                 "decisions with every rank exact": 153,
                 "end states with a hazard": 3108,
                 "end states with a hazard: rank exact": 3008,
                 "end states without a hazard": 22387,
                 "end states without a hazard: rank exact": 21745,   # 21035 before the cache fix
                 "not compared: behaviour is not Java's": 1,
                 "not compared: her unit has moved": 1},
}


@pytest.fixture
def _pre_merge_java_TestAgainstJava(monkeypatch):
    """Pre-merge Java records (T-208): replayed under that Java's jump-into-water rule
    (T-211; ``tests/sim_validation/pre_merge.py``, T-350) until re-collected."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    pre_merge_rules(monkeypatch, cover=False, unmoved=True)
    from tests.sim_validation.pre_merge import pre_merge_longrange
    pre_merge_longrange(monkeypatch)  # the pre-merge long-range search (2026-12-16-port-longrange-destinations)


@pytest.mark.usefixtures("_pre_merge_java_TestAgainstJava")
class TestAgainstJava:
    def test_fixture(self):
        meta, decs = _fixture()
        assert Counter(d["scenario"] for d in decs) == FIXTURE_DECISIONS
        assert {s["name"] for s in meta["scenarios"]} == set(FIXTURE_DECISIONS)
        assert {d["board"] for d in decs} == {BATTLEFORCE, DOWNTOWN}
        # one megamek build: main ce1c938d5f + bridge fields + the hazard dump
        assert meta["megamek_git"] == ["af5702608a"]
        # the armor is the one the ranker read: of the entity her paths
        # hold, which is not always the game's current object
        assert sum(1 for d in decs if not d["same_entity"]) == FIXTURE_OLD_ENTITY

    def test_hazard_of_javas_own_paths(self):
        """Java's hazard on every stored ranked path that has no step in a
        building hex = the water term on Java's own steps."""
        n = Counter()
        for d in _fixture()[1]:
            if not _replays(d):
                n["stale decisions"] += 1
                continue
            n["decisions"] += 1
            b, bare = _board(d["board"]), _bare(d)
            for _packed, _rank, hz, seq, jump, building in _java_paths(d):
                if building:
                    n["paths with a building step"] += 1
                    continue
                n["paths"] += 1
                n["with a hazard"] += hz > 0
                assert _hazard_of_java_path(seq, jump, bare, b) == hz, (_ident(d), seq, hz)
        assert dict(n) == JAVA_PATHS
        assert dict(_coverage()) == COVERAGE

    def test_the_building_term_is_not_ported(self):
        """A non-jump step in a building hex adds ``calcBuildingHazard``
        (current CF / 10 x the odds of failing the piloting roll,
        BasicPathRanker.java:1531-1556) in Java; the sim has the water term
        only (docs/sim-status.md)."""
        n = 0
        for d in _fixture()[1]:
            if not _replays(d):
                continue
            b, bare = _board(d["board"]), _bare(d)
            for _packed, _rank, hz, seq, jump, building in _java_paths(d):
                if building:
                    n += 1
                    assert d["board"] == DOWNTOWN
                    assert hz > _hazard_of_java_path(seq, jump, bare, b), _ident(d)
        assert n == JAVA_PATHS["paths with a building step"]

    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        assert _merged_rank_exact() == RANK_EXACT_MERGED["closing"]

    def test_the_merged_unmoved_rule_differs(self, monkeypatch):
        """Under the merged Java's unmoved-enemy discounts (T-332)
        the pre-merge records no longer replay as pinned: the ``unmoved``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_unmoved
        merged_unmoved(monkeypatch)
        assert _merged_rank_exact() == RANK_EXACT_MERGED["unmoved"]

    def test_the_merged_physical_rule_differs(self, monkeypatch):
        """Under the merged Java's physical path terms (T-213: best of kick /
        punches / club, the priced threat, no gate) the pre-merge records no
        longer replay as pinned: the ``physical`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_physical
        merged_physical(monkeypatch)
        assert _merged_rank_exact() == RANK_EXACT_MERGED["physical"]

    def test_the_merged_hold_rule_differs(self, monkeypatch):
        """Under the merged Java's position-hold credit (T-331: a zero-hex
        path in contact earns its exchange) the pre-merge records no longer
        replay as pinned: the ``hold`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_hold
        merged_hold(monkeypatch)
        assert _merged_rank_exact() == RANK_EXACT_MERGED["hold"]

    def test_the_merged_water_rule_differs(self, monkeypatch):
        """Under the merged Java's water estimates (T-334 / T-351: the
        water-entry forgiveness, upstream's water hazard) the pre-merge
        records no longer replay as pinned: the ``water`` switch is
        load-bearing."""
        from tests.sim_validation.pre_merge import merged_water
        merged_water(monkeypatch)
        with pytest.raises(AssertionError):
            self.test_hazard_and_rank_of_the_sims_paths()

    def test_hazard_and_rank_of_the_sims_paths(self):
        """The sim's decision on the stored state: the hazard of every path
        whose end state Java ranked is Java's, and its rank is Java's bit for
        bit unless another term of her score is off for that path
        (``_compare_decisions``)."""
        n, hazard_diff, faults = _compare_decisions()
        assert hazard_diff == []
        assert faults == []
        assert n == SIM_DECISIONS


    # --- controls: a changed rule is reported -------------------------------

    @pytest.mark.parametrize("variant", [
        "the right torso is not deadly", "the left torso is deadly too",
        "the center torso is not deadly", "depth 2 submerges the legs only",
        "a standing mek's arms are in the water", "a prone step is scored standing",
        "the start hex always counts", "the start hex never counts",
        "a bridge hex is water", "a jump is scored like a walk",
    ])
    def test_control_rule(self, variant):
        assert _java_differences() == 0
        assert _java_differences(variant) > 0

    def test_control_armor(self):
        """Her bare locations, both ways: a destroyed location left out, an
        armored leg taken for bare."""
        assert _java_differences(bare_fn=lambda d: frozenset(
            i for i, a in enumerate(d["armor"]) if a == 0)) > 0
        assert _java_differences(bare_fn=lambda d: _bare(d) | {LL}) > 0
        assert _java_differences(bare_fn=lambda d: _bare(d) - {RL, LL}) > 0

    def test_control_sim_side(self, monkeypatch):
        """The sim's own function with a rule changed, and the term left out
        of the score: every one is reported."""
        real = ph.path_hazard

        def entered_only(m, ctx):       # her start hex never counted
            if ctx is None or m.get("is_jump"):
                return real(m, ctx)
            return sum(ph.hex_hazard(ctx.water.get((h[0], h[1]), 0), False, ctx.bare)
                       for h in m.get("path", ()))

        def jump_counts_its_start(m, ctx):
            if ctx is None or not m.get("is_jump"):
                return real(m, ctx)
            return real(m, ctx) + ph.hex_hazard(ctx.water.get((ctx.start.x, ctx.start.y), 0),
                                                ctx.start.prone, ctx.bare)

        for wrong in (entered_only, jump_counts_its_start, lambda m, ctx: 0.0, lambda m, ctx: real(m, ctx) + 50):
            _n, hazard_diff, _r = _compare_decisions(wrong)
            assert hazard_diff, wrong
        # the term out of the rank: the decisions that were exact are not
        monkeypatch.setattr(princess, "hazard_context", lambda *a: None)
        n, _h, faults = _compare_decisions()
        # every end state with a hazard whose rank was exact is the term's
        # fault now (each at least once: a long-range list holds copies)
        want = sum(c["end states with a hazard: rank exact"] for c in SIM_DECISIONS.values())
        assert len({(f[0], f[1]) for f in faults}) == want
        assert all(c["end states with a hazard: rank exact"] == 0 for c in n.values())


# ---------------------------------------------------------------------------
# The rules, without the fixture
# ---------------------------------------------------------------------------

def _unit(name="Trebuchet TBT-5S", x=8, y=10, facing=0) -> Unit:
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=2, owner=1)
    u.x, u.y, u.facing = x, y, facing
    return u


def _strip(u: Unit, *locs) -> Unit:
    for loc in locs:
        u.armor[loc][0] = 0
    return u


def _ctx(u: Unit, board):
    return ph.hazard_context(princess_view(u), board)


def _paths(u: Unit, board) -> list[dict]:
    return pp.candidate_paths(u, board, None)


def _fall(u: Unit, depth: int = 1, jump: bool = False) -> float:
    """``waterEntryFallProbability`` restated (BasicPathRanker.java:3219-3233):
    1 - oddsAbove(base piloting + the walking table, or the jump's 0) / 100."""
    from megamek_gym.sim.movement import _PSR_PROBS, water_psr_modifier
    return 1.0 - _PSR_PROBS[u.base_piloting_target() + (0 if jump else water_psr_modifier(depth))]


class TestRules:
    """The merged Java's water hazard (``waterHazard``, T-334 / T-351); the
    pre-merge rule of the stored records is ``pre_merge.old_hex_hazard``."""

    def test_hex_term(self):
        """``waterHazard`` per hex (BasicPathRanker.java:3046-3153)."""
        legs, arm = frozenset((RL, LL)), frozenset((LA,))
        assert ph.hex_hazard(0, False, legs) == 0                       # no water
        assert ph.hex_hazard(1, False, frozenset()) == 0                # armor everywhere
        assert ph.hex_hazard(1, False, frozenset((RL,))) == 50
        assert ph.hex_hazard(1, False, legs) == 100
        # standing in depth 1 without a roll (standing still): the legs only
        assert ph.hex_hazard(1, False, arm) == 0
        assert ph.hex_hazard(1, False, frozenset((CT, HD, RT, LT, RA, LA))) == 0
        # prone, or depth 2: every location
        assert ph.hex_hazard(1, True, arm) == 50
        assert ph.hex_hazard(2, False, arm) == 50
        assert ph.hex_hazard(2, False, frozenset((LA, RA, LT, RL))) == 200
        # head and center torso only (breachConsequence by the unit's type)
        for deadly in (HD, CT):
            assert ph.hex_hazard(2, False, frozenset((deadly, LA))) == 1000
            assert ph.hex_hazard(1, True, frozenset((deadly,))) == 1000
        assert ph.hex_hazard(2, False, frozenset((RT, LA))) == 100
        assert ph.hex_hazard(1, True, frozenset((RT,))) == 50
        assert ph.hex_hazard(2, False, frozenset((LT,))) == 50
        # a bare non-critical location before a critical one: the term is 1000
        assert ph.hex_hazard(2, False, frozenset((HD, RL))) == 1000

    def test_fall_contingent_breaches(self):
        """A moving path in depth 1, standing (BasicPathRanker.java:3134-3149):
        a location submerged only when prone and without armor adds its
        weight times the fall probability, read once and only when needed;
        prone or in depth 2 there is none (the location is already in)."""
        calls = []

        def fall():
            calls.append(1)
            return 0.25
        assert ph.hex_hazard(1, False, frozenset((LA,)), fall) == 0.25 * 50 and len(calls) == 1
        assert ph.hex_hazard(1, False, frozenset((CT,)), fall) == 0.25 * 1000
        assert ph.hex_hazard(1, False, frozenset((HD, LA, RL)), fall) == 50 + 0.25 * 1000 + 0.25 * 50
        assert ph.hex_hazard(1, False, frozenset((RT, LT)), fall) == 0.25 * 50 + 0.25 * 50
        calls.clear()
        assert ph.hex_hazard(1, False, frozenset((RL, LL)), fall) == 100 and not calls     # legs only
        assert ph.hex_hazard(1, True, frozenset((LA,)), fall) == 50 and not calls
        assert ph.hex_hazard(2, False, frozenset((LA,)), fall) == 50 and not calls
        assert ph.hex_hazard(1, False, frozenset((LA,))) == 0                             # no roll

    def test_fall_probability_and_the_jump_table(self):
        """``waterEntryFallProbability``: the raw odds of
        ``checkWaterMove(depth, movement type)``, no forgiveness; a jump
        takes the jump table (T-351: 0 at every depth, ``jump_water_psr_modifier``)."""
        bf = _board(BATTLEFORCE)
        u = _strip(_unit("Jenner JR7-D", x=6, y=13, facing=5), Location.LA)
        ctx = _ctx(u, bf)
        assert ctx.fall(1, False)() == _fall(u) == 1.0 - 91.6 / 100        # piloting 5, depth 1: 4
        assert ctx.fall(1, True)() == _fall(u, jump=True) == 1.0 - 83.3 / 100      # the jump: 5
        assert ctx.fall(2, False)() == _fall(u, 2)
        jumps = [m for m in _paths(u, bf) if m.get("is_jump") and (m["dest_x"], m["dest_y"]) in ctx.water]
        assert jumps and {ph.path_hazard(m, ctx) for m in jumps} == {_fall(u, jump=True) * 50}

    def test_standing_still_in_water(self):
        """The empty path pays the certain breaches of the hex she stays in,
        in her pose, with no roll (BasicPathRanker.java:2837-2850); off water
        or on a bridge deck nothing."""
        bf = _board(BATTLEFORCE)
        still = {"dest_x": 5, "dest_y": 12, "facing": 0, "mp_used": 0, "path": (), "hexes_moved": 0}
        u = _strip(_unit(x=5, y=12, facing=0), Location.LL, Location.LA)
        assert ph.path_hazard(still, _ctx(u, bf)) == 50
        u.prone = True
        assert ph.path_hazard(dict(still, prone=True), _ctx(u, bf)) == 100
        w = _strip(_unit(x=5, y=12, facing=0), Location.CT)
        assert ph.path_hazard(still, _ctx(w, bf)) == 0               # dry while she stands
        w.prone = True
        assert ph.path_hazard(dict(still, prone=True), _ctx(w, bf)) == 1000
        d = _strip(_unit(x=5, y=11, facing=0), Location.LL)           # on land
        assert ph.path_hazard(dict(still, dest_y=11), _ctx(d, bf)) == 0
        b = _strip(_unit("Locust LCT-1V", x=2, y=6, facing=0), Location.LL)   # the bridge deck
        assert ph.path_hazard(dict(still, dest_x=2, dest_y=6), _ctx(b, bf)) == 0

    def test_bare_locations_read_front_armor_and_destroyed_locations(self):
        """``Entity.getArmor(loc)``: the front armor; ``ARMOR_DESTROYED`` for
        a destroyed location. Rear armor and a breach are not looked at."""
        u = _unit()
        assert ph.bare_locations(princess_view(u)) == frozenset()
        u.armor[Location.CT][1] = 0                    # rear armor gone
        assert ph.bare_locations(princess_view(u)) == frozenset()
        _strip(u, Location.LL)
        assert ph.bare_locations(princess_view(u)) == {LL}
        u.armor[Location.RA] = [3, 0, 0]               # destroyed with armor left on it
        u.loc_destroyed[Location.RA] = True
        assert ph.bare_locations(princess_view(u)) == {LL, RA}
        # Java's observation of a destroyed location: -3 everywhere
        obs = princess_view(u)
        obs["armor"][Location.LA].update(armor=-3, internal=-3)
        assert ph.bare_locations(obs) == {LL, RA, LA}

    def test_the_arm_of_a_destroyed_side_torso_is_bare(self):
        """A side torso destroyed by damage takes its arm with it, blown off
        (``Entity.destroyLocation``'s dependent location, Entity.java:12558-12560;
        Mek.java:2483-2489), and ``Mek.getArmor`` reads ``ARMOR_DESTROYED``
        for a blown-off location (Mek.java:1771-1776) whatever armor it held.
        The sim's arm keeps no armor or structure (``firing._destroy_location``),
        so it is bare on its armor alone; the ``blown_off`` list agrees."""
        from megamek_gym.sim.firing import apply_damage
        dt = _board(DOWNTOWN)
        u = _unit(x=7, y=9, facing=0)
        lt = u.armor[Location.LT]
        # exactly the torso's armor and structure (no transfer); seed 1: its
        # critical roll explodes no ammunition, the unit stands
        apply_damage(u, Location.LT, lt[0] + lt[2], rng=__import__("random").Random(1))
        assert not u.destroyed
        assert u.loc_destroyed[Location.LT] and u.loc_destroyed[Location.LA]
        assert u.armor[Location.LA] == [0, 0, 0]    # gone with its armor and structure
        obs = princess_view(u)
        assert ph.bare_locations(obs) == {LT, LA}
        # every location in the depth-2 hex: 50 for the torso and 50 for its arm
        assert ph.hex_hazard(2, False, ph.bare_locations(obs)) == 100
        walks = [m for m in _paths(u, dt) if not m.get("is_jump")
                 and [tuple(h) for h in m["path"]].count((7, 8)) == 1
                 and (7, 7) not in [tuple(h) for h in m["path"]]]
        assert walks and {ph.path_hazard(m, _ctx(u, dt)) for m in walks} == {100}
        # without the blown-off list the arm is bare on its armor too
        obs.pop("blown_off")
        assert ph.bare_locations(obs) == {LT, LA}

    def test_no_term_without_water_or_without_a_bare_location(self):
        wood, bf = _board(WOODLAND), _board(BATTLEFORCE)
        assert _ctx(_strip(_unit(), Location.LL, Location.CT), wood) is None
        assert _ctx(_unit(), bf) is None
        ctx = _ctx(_strip(_unit(), Location.LL), bf)
        assert ctx is not None and len(ctx.water) == 30 and (2, 6) not in ctx.water
        assert set(ctx.water.values()) == {1}
        dt = _ctx(_strip(_unit(), Location.LL), _board(DOWNTOWN))
        assert dt.water == {(7, 7): 1, (7, 8): 2}

    def test_every_water_hex_entered_counts_and_the_start_hex_only_with_a_step_on_it(self):
        """BasicPathRanker.java:1423-1442: every step whose hex is not the
        hex of the step before it."""
        bf = _board(BATTLEFORCE)
        u = _strip(_unit(x=5, y=12, facing=0), Location.LL)      # in the pond, at its edge
        ctx = _ctx(u, bf)
        assert ctx.water[(5, 12)] == 1 and (5, 11) not in ctx.water
        moves = _paths(u, bf)
        by_hz = Counter()
        for m in moves:
            hexes = [tuple(h) for h in m["path"]]
            wet = sum(1 for h in hexes if h in ctx.water)
            starts = pp._starts_with_a_step_on_the_start_hex(m, u, bf)
            # no step at all: the hex she stays in (T-334), the bare leg
            assert ph.path_hazard(m, ctx) == 50 * (wet + starts or not hexes), m
            by_hz[(wet, starts)] += 1
        # standing still: no step, the hex she stays in (T-334); a turn in the hex: one
        still = next(m for m in moves if m["mp_used"] == 0)
        assert ph.path_hazard(still, ctx) == 50
        assert any(not w and s for w, s in by_hz) and any(w and not s for w, s in by_hz)
        assert any(w >= 2 for w, _s in by_hz)
        # a forward step out of the pond onto land: the start hex is not counted
        assert (0, False) in by_hz
        assert any(m["path"] and tuple(m["path"][0]) == (5, 11) and ph.path_hazard(m, ctx) == 0
                   for m in moves)

    def test_a_water_hex_left_and_entered_again_counts_twice(self):
        """BasicPathRanker.java:1423-1442 skips a step only when its hex is
        the hex of the step *before* it, so a path that leaves a water hex and
        comes back into it scores the hex twice (a hand-made path: forward
        into the pond, back out, forward in again)."""
        bf = _board(BATTLEFORCE)
        u = _strip(_unit(x=5, y=11, facing=3), Location.LL)        # on land, facing the pond
        ctx = _ctx(u, bf)
        assert (5, 11) not in ctx.water and ctx.water[(5, 12)] == 1
        assert bf.neighbor_table[5][11].index((5, 12)) == 3       # the first step goes forward
        m = {"path": [(5, 12), (5, 11), (5, 12)], "backward_mask": 0b010,
             "dest_x": 5, "dest_y": 12, "facing": 3, "mp_used": 3}
        assert not pp._starts_with_a_step_on_the_start_hex(m, u, bf)
        assert ph.path_hazard(m, ctx) == 100
        # one entry: 50; a hex repeated by consecutive entries (a turn in it) once
        assert ph.path_hazard(dict(m, path=[(5, 12)]), ctx) == 50
        assert ph.path_hazard(dict(m, path=[(5, 12), (5, 12)]), ctx) == 50

    def test_both_legs(self):
        bf = _board(BATTLEFORCE)
        u = _strip(_unit(x=6, y=13, facing=5), Location.LL, Location.RL)
        ctx = _ctx(u, bf)
        m = next(m for m in _paths(u, bf) if [tuple(h) for h in m["path"]] == [(5, 13)])
        assert ph.path_hazard(m, ctx) == 100

    def test_bridge_deck_is_no_water_until_it_falls(self):
        """BasicPathRanker.java:1648-1657; in the sim a unit in a hex with a
        standing bridge is on the deck."""
        bf = _board(BATTLEFORCE).snapshot()
        assert bf.water_depth(2, 6) == 1 and bf.has_bridge(2, 6)
        u = _strip(_unit("Locust LCT-1V", x=3, y=6, facing=5), Location.LL)
        over = next(m for m in _paths(u, bf) if [tuple(h) for h in m["path"]] == [(2, 6)])
        assert ph.path_hazard(over, _ctx(u, bf)) == 0
        bf.collapse_bridge(2, 6)
        assert ph.path_hazard(over, _ctx(u, bf)) == 50

    def test_a_jump_reads_its_landing_hex_only(self):
        """BasicPathRanker.java:1410-1421."""
        bf = _board(BATTLEFORCE)
        u = _strip(_unit("Jenner JR7-D", x=6, y=13, facing=5), Location.RL)
        ctx = _ctx(u, bf)
        jumps = [m for m in _paths(u, bf) if m.get("is_jump")]
        assert jumps
        for m in jumps:
            wet = (m["dest_x"], m["dest_y"]) in ctx.water
            assert ph.path_hazard(m, ctx) == (50 if wet else 0)
        assert any((m["dest_x"], m["dest_y"]) in ctx.water for m in jumps)
        # ... from inside the pond too: the start hex is no step of a jump
        u2 = _strip(_unit("Jenner JR7-D", x=4, y=13, facing=0), Location.RL)
        ctx2 = _ctx(u2, bf)
        out = [m for m in _paths(u2, bf) if m.get("is_jump")
               and (m["dest_x"], m["dest_y"]) not in ctx2.water]
        assert out and all(ph.path_hazard(m, ctx2) == 0 for m in out)

    def test_prone_in_water(self):
        """A prone step submerges every location (``submergedLocations``,
        BasicPathRanker.java:3169); ``GET_UP`` is not a prone step
        (MoveStep.java:2695-2697); staying down without a turn is the empty
        path, which pays her hex in her pose (T-334). Standing, the arm is
        submerged only if she falls: the water-entry fall probability times
        50 per water hex of the path, her start hex among them."""
        bf = _board(BATTLEFORCE)
        u = _strip(_unit(x=4, y=13, facing=0), Location.LA)       # an arm: dry while she stands
        u.prone = True
        ctx = _ctx(u, bf)
        moves = _paths(u, bf)
        down = [m for m in moves if m.get("prone")]
        assert {m["mp_used"]: ph.path_hazard(m, ctx) for m in down} == {0: 50, 1: 50, 2: 50, 3: 50}
        up = [m for m in moves if not m.get("prone")]
        assert up
        for m in up:
            wet = 1 + sum(1 for h in m["path"] if tuple(h) in ctx.water)   # GET_UP on the start hex
            want = 0.0
            for _ in range(wet):
                want += _fall(u) * 50
            assert ph.path_hazard(m, ctx) == want, m
        # a bare leg: the get-up step is a step on the start hex, standing
        v = _strip(_unit(x=4, y=13, facing=0), Location.LL)
        v.prone = True
        vctx = _ctx(v, bf)
        stand = next(m for m in _paths(v, bf) if not m.get("prone") and not m["path"])
        assert ph.path_hazard(stand, vctx) == 50
        # the center torso: 1000 lying down, the fall odds x 1000 per water
        # hex standing
        w = _strip(_unit(x=4, y=13, facing=0), Location.CT)
        w.prone = True
        wctx = _ctx(w, bf)
        assert {ph.path_hazard(m, wctx) for m in _paths(w, bf) if m.get("prone")} == {1000}
        stood = {ph.path_hazard(m, wctx) for m in _paths(w, bf) if not m.get("prone")}
        assert _fall(w) * 1000 in stood and 0 not in stood

    def test_long_range_path_shapes(self):
        """A long-range ground path opens with ``CLIMB_MODE_ON`` on her start
        hex (``"climb_start"``): a step there, prone if she is; a path given
        by its steps says whether it turns or stands first."""
        bf = _board(BATTLEFORCE)
        u = _strip(_unit(x=4, y=13, facing=0), Location.LA, Location.LL)
        ctx = _ctx(u, bf)
        hex_ = 50 + _fall(u) * 50          # the leg, and the arm if she falls
        base = {"dest_x": 4, "dest_y": 13, "facing": 0, "mp_used": 0, "path": ()}
        assert ph.path_hazard(dict(base, steps=""), ctx) == 50                      # standing still: the leg
        assert ph.path_hazard(dict(base, steps="", climb_start=True), ctx) == hex_
        assert ph.path_hazard(dict(base, steps="F", path=((4, 12),)), ctx) == hex_    # (4, 12) is water
        assert ph.path_hazard(dict(base, steps="RF", path=((5, 13),)), ctx) == hex_ + hex_
        u.prone = True
        pctx = _ctx(u, bf)
        assert ph.path_hazard(dict(base, steps="", climb_start=True), pctx) == 100    # prone: arm and leg
        assert ph.path_hazard(dict(base, steps="U"), pctx) == hex_                    # GET_UP: standing
        assert ph.path_hazard(dict(base, steps="R"), pctx) == 100                     # a turn lying down

    def test_depth_two(self):
        dt = _board(DOWNTOWN)
        u = _strip(_unit("UrbanMech UM-R60", x=7, y=9, facing=0), Location.LA, Location.LT)
        ctx = _ctx(u, dt)
        # the UrbanMech reaches the depth-2 hex by a jump only: its landing hex
        m = next(m for m in _paths(u, dt) if m.get("is_jump") and (m["dest_x"], m["dest_y"]) == (7, 8))
        assert ph.path_hazard(m, ctx) == 100
        _strip(u, Location.RT)
        assert ph.path_hazard(m, _ctx(u, dt)) == 150          # the right torso: 50 (T-334)
        _strip(u, Location.CT)
        assert ph.path_hazard(m, _ctx(u, dt)) == 1000
        # walking: every location in the deep hex (the arm and the leg), the
        # leg in the shallow one, and the arm if she falls there
        t = _strip(_unit(x=7, y=9, facing=0), Location.LA, Location.LL)
        tctx = _ctx(t, dt)
        walks = [m for m in _paths(t, dt) if not m.get("is_jump")]
        seen = set()
        for m in walks:
            want, prev = 0.0, None
            for h in (tuple(h) for h in m["path"]):
                if h != prev:
                    want += 100.0 if h == (7, 8) else (50 + _fall(t) * 50) if h == (7, 7) else 0.0
                prev = h
            assert ph.path_hazard(m, tctx) == want
            seen.add(want)
        assert seen >= {0, 100}

    def test_the_term_is_subtracted_from_the_rank(self):
        """``expectedDamageTaken`` starts with the hazard
        (BasicPathRanker.java:851-852): the rank falls by it, the expected
        damage (her own fire) does not move, and two paths to one end state
        are scored apart."""
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S",
                 board=_board(BATTLEFORCE), rl_start=(8, 6), opp_starts=(6, 13))
        g.reset(seed=1)
        opp, rl = g.opp_unit, g.rl_unit
        opp.x, opp.y, opp.facing = 6, 13, 5
        moves = pp.candidate_paths(opp, g.board, [rl])
        args = (princess_view(rl), g.board, g.board_hexes, g.los_table, True, None, set(), None)
        before = princess._order_keys(moves, princess_view(opp), *args)
        _strip(opp, Location.LL, Location.RL)      # both: her facing bias stays where it was
        obs = princess_view(opp)
        after = princess._order_keys(moves, obs, *args)
        ctx = ph.hazard_context(obs, g.board)
        hz = [ph.path_hazard(m, ctx) for m in moves]
        assert set(hz) >= {0, 100, 200}
        for b, a, h, m in zip(before, after, hz, moves):
            assert a[1:] == b[1:]
            # (the sum order is pinned on Java's ranks, TestAgainstJava)
            assert (a[0] == pytest.approx(b[0] - h, abs=1e-9)) if h else a[0] == b[0], m
            assert princess.score_move_parts(m, obs, *args[:4], True, None)[0] == a[0]
        # the same end state by a wet and by a dry path: two scores
        m = next(m for m, h in zip(moves, hz) if h)
        dry = dict(m, path=(), steps="")
        k = princess._order_keys([m, dry], obs, *args)
        assert k[0][0] == pytest.approx(k[1][0] - ph.path_hazard(m, ctx), abs=1e-9)

    def test_lying_in_the_pond_she_does_not_turn(self, monkeypatch):
        """The whole decision (docs/experiments/2026-11-30-princess-water-hazard.md):
        a unit lying in water that cannot stand turns towards the enemy. With
        a location without armor the turn is a prone step in water; under
        the pre-merge rule the empty path had no step and she lay still;
        upstream prices the hex she stays in (T-334), every path pays the
        same 50 and she turns as without the term."""
        def pick(term: bool):
            g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S",
                     board=_board(BATTLEFORCE), rl_start=(8, 1), opp_starts=(5, 2))
            g.reset(seed=1)
            opp = g.opp_unit
            opp.x, opp.y, opp.facing = 5, 2, 3
            opp.prone, opp.gyro_hits = True, 2
            _strip(opp, Location.LA)
            with monkeypatch.context() as mp:
                if not term:
                    mp.setattr(princess, "hazard_context", lambda *a: None)
                moves = g._opponent_moves(opp, rl_has_moved=True)
                m = moves[g._select_opponent_move(opp, moves, rl_has_moved=True)]
            assert len(moves) == 3 and all(x.get("prone") for x in moves)
            ctx = ph.hazard_context(princess_view(opp), g.board)
            assert {ph.path_hazard(x, ctx) for x in moves} == {50.0}
            return m["facing"], m["mp_used"]
        assert pick(False) == (4, 1)
        assert pick(True) == (4, 1)


# ---------------------------------------------------------------------------
# A prone start: no water-entry roll in her paths' success probability
# ---------------------------------------------------------------------------

def _decision_reading(d: dict):
    """(Java's ranked set reproduced, every common rank exact, Java's pick in
    the sim's set tied for best) of one stored decision, or None when it is
    not compared (``_sim_decision``)."""
    skip, choice, opp, obs, _k = _sim_decision(d)
    if skip:
        return None
    sim, java = {}, {}
    for m, k in zip(choice.paths, choice.keys):
        sim.setdefault(ps.sim_path_key(m, opp, obs), []).append(k[0])
    for packed, _steps, rank, _dmg, _hz in d["ranked"]:
        java.setdefault(packed, []).append(rank)
    same = Counter({k: len(v) for k, v in sim.items()}) == Counter({k: len(v) for k, v in java.items()})
    exact = all(sorted(sim[k]) == sorted(java[k]) for k in set(sim) & set(java))
    best = max(choice.keys)[:3] if choice.keys else None
    tied = {ps.sim_path_key(m, opp, obs) for m, k in zip(choice.paths, choice.keys) if k[:3] == best}
    return same, exact, d["java"]["best"] in tied


# The decisions of the fixture the rule changes (her unit lying in water):
# (ranked set Java's, every rank exact, Java's pick in the sim's tied top)
# with the rule / with the roll counted as before. Six on the rule's branch;
# ten since her line of sight at the units' current state is Java's too
# (batch-1201, 2026-12-01): the four more were exact neither way before.
# The one still not exact (pondarm Jenner seed 2 round 8) has another term
# off (test_princess_los_state.EXPECTED_DAMAGE's 4 paths off) -- until
# 2026-12-07: the term was the harness's (``reconstruct_unit`` without the
# leg actuator hits one by one, read by her kick guesses); exact with the
# rule since.
PRONE_WATER_DECISIONS = {
    ("corner", "Preta", 1, 8, 0): ((True, True, True), (True, False, True)),
    ("deeplt", "Locust", 1, 3, 0): ((True, True, True), (True, False, True)),
    ("pond", "Hunchback", 7, 2, 0): ((True, True, True), (True, False, False)),
    ("pondarm", "Jenner", 2, 8, 0): ((True, True, True), (False, True, True)),
    ("pondarm", "Preta", 2, 8, 0): ((True, True, True), (False, False, True)),
    ("pondarm", "Trebuchet", 0, 3, 0): ((True, True, True), (True, False, False)),
    ("pondlt", "Hunchback", 2, 4, 0): ((True, True, True), (True, False, False)),
    ("pondlt", "Preta", 0, 7, 0): ((True, True, True), (False, False, True)),
    ("pondlt", "Trebuchet", 1, 2, 0): ((True, True, True), (True, False, False)),
    ("pondrt", "Hunchback", 0, 2, 0): ((True, True, True), (True, False, False)),
}


@pytest.mark.usefixtures("_pre_merge_java_TestAgainstJava")
class TestProneStartWaterRoll:
    """Java's path success probability asks ``Entity.checkWaterMove(step,
    ...)`` per step, which needs ``canFall()`` (Entity.java:8598-8617), false
    while the unit lies prone (Mek.java:1365-1367): a prone start has no
    water-entry roll on any path of her list, also after its ``GET_UP``
    (``princess_paths.water_roll_piloting``; the RL list's rule,
    ``test_legal_list_fixes.TestProneWaterRoll``)."""

    @staticmethod
    def _readings():
        return {_ident(d): _decision_reading(d) for d in _fixture()[1]
                if any(hz for _p, _r, hz, _s, _j, b in _java_paths(d) if not b)}

    def test_javas_ranks_on_the_stored_decisions(self, monkeypatch):
        """With the rule the decisions of ``PRONE_WATER_DECISIONS`` read as
        pinned; with the roll put back (the seeded error) they read as before
        and no other decision of the fixture moves."""
        now = self._readings()
        monkeypatch.setattr(pp, "water_roll_piloting", lambda u: u.base_piloting_target())
        before = self._readings()
        changed = {k: (now[k], before[k]) for k in now if now[k] != before[k]}
        assert changed == PRONE_WATER_DECISIONS

    def test_rule(self):
        """A prone unit at the pond: every unit path and long-range path into
        water has success probability 1.0 (no other roll on them here); the
        same unit standing has the roll on every one."""
        bf = _board(BATTLEFORCE)
        water = _ctx(_strip(_unit(), Location.LL), bf).water
        u = _unit(x=5, y=11, facing=3)          # a Trebuchet on land, beside the pond
        u.prone = True
        assert pp.water_roll_piloting(u) < 2
        wet = [m for m in _paths(u, bf) if any(tuple(h) in water for h in m["path"])]
        assert {tuple(m["path"]) for m in wet} == {((5, 12),), ((4, 12),)}
        assert all(m["success_probability"] == 1.0 for m in wet)
        p, w = lr._water_psr(u, bf, ((5, 12), (5, 13)), u.base_piloting_target())
        assert (p, w) == (1.0, True)
        lm = lr.steps_move(u, bf, "UF", (2, 5), True, {"climb_start": True})
        assert lm["path"] == ((5, 12),) and lm["success_probability"] == 1.0
        u.prone = False
        assert pp.water_roll_piloting(u) == u.base_piloting_target()
        wet_up = [m for m in _paths(u, bf) if any(tuple(h) in water for h in m["path"])]
        assert wet_up and all(m["success_probability"] < 1.0 for m in wet_up)
        assert lr.steps_move(u, bf, "F", (3,), True, {"climb_start": True})["success_probability"] < 1.0
        assert lr._water_psr(u, bf, ((5, 12),))[0] < 1.0
