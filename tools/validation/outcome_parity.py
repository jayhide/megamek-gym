"""Outcome parity: do the Python sim and Java MegaMek play the same game?

Top-down cross-validation. Plays whole games on both backends with the same
units, board, deployment and the same scripted movement policy, and compares
the *distributions* of what comes out: who wins, how the game ends, how long
it lasts, how much damage is dealt, how often units fall, overheat, lose
legs. Every other validation in the repo compares one mechanism on one
situation; this one cannot say which rule is wrong, only that the games
differ, by how many games in a hundred, and through which kind of ending.

Arms
----
``princess``  the training configuration: the RL side follows the scripted
              policy, the other side is Princess (the sim's port against
              Java's bot, forced withdrawal and all).
``dual``      both sides follow the scripted policy (Java ``opponentType=rl``;
              the sim's opponent mover is replaced, its kicks switched off).
              No Princess movement, no forced withdrawal, no melee: what is
              left is the rules and the shared fire control.

Sim-side switches: none left. Three are gone because the sim itself now does
what they patched in, all since 2026-11-25:

``--sim-leg-end on|off``  ``off`` removed the sim's "prone with a destroyed
              leg, or both legs gone, ends the game" rule; the sim no longer has
              it (docs/experiments/2026-11-25-leg-rule-removal.md). Records made
              before carry ``leg-on`` / ``leg-off`` in their file name, current
              ones ``legs-play-on``; ``leg-off`` removed only the one-leg half.

              (The other two: ``--sim-order java`` let
              the policy decide after the opponent's move in rounds the
              opponent moves first, while the sim built that observation
              before the move; records made with the switch carry ``order-sim``
              / ``order-java`` in their file name, and ``order-java`` is the
              one to compare a current record with.
              ``--sim-fire simultaneous`` resolved weapon fire on the pre-phase
              state while the sim resolved the RL unit's volley first; its
              records carry ``_fire-simul``.)
Usage
-----
    # collect (sim + Java) for the six mirrors, then print the report
    poetry run python tools/validation/outcome_parity.py run \
        --megamek-dir ../megamek --out runs/outcome_parity/first --port 25000 \
        --arms princess dual --java-games 400 --sim-games 2000 --lanes 12
    poetry run python tools/validation/outcome_parity.py report runs/outcome_parity/first

    # sim only (seconds per cell): a regression check after a sim rule change
    # against Java records collected earlier in the same --out directory
    poetry run python tools/validation/outcome_parity.py run --out <dir> --backends sim

    # the parking policy (go to a hex and stand there) instead of engaging
    ... run ... --units Jenner --board "Map Set 6/16x17 BattleForce 2" --policy park:3,13

    # whole-game parity gate: this tree's sim against every stored Java cell,
    # read through docs/experiments/parity_accepted.json (parity_gate.py)
    poetry run python tools/validation/outcome_parity.py gate --workers 4
    # rebuild the checked-in Java reference from the stored records
    poetry run python tools/validation/outcome_parity.py reference build
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import socket
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from megamek_gym.java_process import DEFAULT_JVM_POOL  # noqa: E402
from megamek_gym.reward import hex_distance  # noqa: E402
from megamek_gym.sim.princess import _hex_direction  # noqa: E402
from tests.sim_validation.reconstruct import physical_phase_attacks  # noqa: E402

MIRROR_UNITS = [
    "Trebuchet TBT-5S",
    "Hunchback HBK-4G",
    "Preta C-PRT-O Invictus",
    "Jenner JR7-D",
    "Locust LCT-1V",
    "UrbanMech UM-R60",
]
DEFAULT_BOARD = "Map Set 6/16x17 Woodland"
DEFAULT_RL_START = (8, 1)
DEFAULT_OPP_START = (8, 16)
DEFAULT_MAX_ROUNDS = 40
STANDOFFS = (1, 4, 7)
EPSILON = 0.2

LEGS = ("RL", "LL")


# ---------------------------------------------------------------------------
# The scripted policy (identical code on both backends)
# ---------------------------------------------------------------------------

class PolicyState:
    """Per-unit, per-game policy state: a private RNG and the range it holds."""

    def __init__(self, seed: int, standoff: int | None = None, epsilon: float = EPSILON,
                 park: tuple[int, int] | None = None):
        self.rng = random.Random(seed)
        self.standoff = standoff if standoff is not None else self.rng.choice(STANDOFFS)
        self.epsilon = epsilon
        # ``park:X,Y`` policy: go to hex (X, Y) and stand there (see policy_move)
        self.park = tuple(park) if park is not None else None


ENGAGE = "engage"


def parse_policy(spec: str | None) -> tuple[int, int] | None:
    """``engage`` (or None) -> None; ``park:X,Y`` -> (X, Y)."""
    if spec is None or spec == ENGAGE:
        return None
    if spec.startswith("park:"):
        try:
            x, y = (int(v) for v in spec[len("park:"):].split(","))
        except ValueError:
            raise ValueError(f"bad policy {spec!r}: want park:X,Y") from None
        return (x, y)
    raise ValueError(f"unknown policy {spec!r}: want {ENGAGE} or park:X,Y")


def rl_policy_state(cell: dict, seed: int) -> PolicyState:
    """The RL side's policy state for one game of *cell* (the cell's ``policy``
    applies to the RL side only; a ``dual`` opponent always engages)."""
    return PolicyState(seed * 2 + 1, cell.get("standoff"), cell.get("epsilon", EPSILON),
                       park=parse_policy(cell.get("policy")))


def _is_jump(m: dict) -> bool:
    return bool(m.get("jumping", False) or m.get("is_jump", False))


def policy_move(me: dict, enemy: dict | None, legal_moves: list[dict], st: PolicyState) -> int:
    """Index of the move the scripted policy takes.

    Close to (or back off to) ``st.standoff`` hexes from the enemy and face it;
    with probability ``st.epsilon`` go to a uniformly random reachable hex
    instead (still facing the enemy). Among moves to the same hex and facing:
    on foot before jumping, then fewest MP. A prone unit always spends MP (it
    tries to stand). Everything is decided from (hex, facing, mode, MP), so two
    backends that enumerate the same destinations in a different order, or
    with extra duplicate paths, take the same move.

    ``st.park = (X, Y)`` (the ``park:X,Y`` policy) replaces the standoff target
    with the reachable hex nearest (X, Y) (ties: nearer the enemy, then the hex)
    and never takes the random branch: the unit goes there as directly as its
    moves allow and stands, facing the enemy (the trained Jenner's style on
    BattleForce 2 (3,13) / Woodland (6,5); the scratch wrapper
    ``runs/outcome_parity/parking-e79768e/fortress_parity.py`` the Java parking
    records were made with). The two draws per decision are kept, so a park
    game and an engage game of one seed share the stream.
    """
    if not legal_moves:
        return 0
    cand = list(range(len(legal_moves)))
    if me.get("prone"):
        up = [i for i in cand if legal_moves[i].get("mp_used", 0) > 0
              and not legal_moves[i].get("prone", False)]
        if not up:
            up = [i for i in cand if legal_moves[i].get("mp_used", 0) > 0]
        if up:
            cand = up
    if enemy is None:
        return cand[0]
    ex, ey = enemy["x"], enemy["y"]

    # One draw per decision whatever the branch, so the stream stays aligned.
    u = st.rng.random()
    pick = st.rng.random()
    hexes = sorted({(legal_moves[i]["dest_x"], legal_moves[i]["dest_y"]) for i in cand})
    park = getattr(st, "park", None)
    if park is not None:
        px, py = park
        target = min(hexes, key=lambda h: (hex_distance(h[0], h[1], px, py),
                                           hex_distance(h[0], h[1], ex, ey), h))
    elif u < st.epsilon:
        target = hexes[min(int(pick * len(hexes)), len(hexes) - 1)]
    else:
        target = min(hexes, key=lambda h: (abs(hex_distance(h[0], h[1], ex, ey) - st.standoff),
                                           hex_distance(h[0], h[1], ex, ey), h))

    def key(i: int):
        m = legal_moves[i]
        want = _hex_direction(m["dest_x"], m["dest_y"], ex, ey) if (m["dest_x"], m["dest_y"]) != (ex, ey) else m["facing"]
        err = min((m["facing"] - want) % 6, (want - m["facing"]) % 6)
        return (err, _is_jump(m), m.get("mp_used", 0), m["facing"])

    at = [i for i in cand if (legal_moves[i]["dest_x"], legal_moves[i]["dest_y"]) == target]
    return min(at, key=key)


# ---------------------------------------------------------------------------
# Normalised unit state (same fields from a sim Unit and a Java unit dict)
# ---------------------------------------------------------------------------

def _norm_from_dict(u: dict) -> dict:
    internal = {a["location"]: a["internal"] for a in u.get("armor", [])}
    # Java reports destroyed armor / structure as negative sentinels
    hp = sum(max(0, a.get("armor", 0)) + max(0, a.get("internal", 0))
             + max(0, a.get("rear_armor", 0)) for a in u.get("armor", []))
    hp_max = sum(a.get("armor_max", 0) + a.get("internal_max", 0) + a.get("rear_armor_max", 0)
                 for a in u.get("armor", []))
    cs = u.get("crit_state", {}) or {}
    return {
        "x": u.get("x", -1), "y": u.get("y", -1), "facing": u.get("facing", 0),
        "heat": u.get("heat", 0), "prone": bool(u.get("prone", False)),
        "shutdown": bool(u.get("shutdown", False)),
        "destroyed": bool(u.get("destroyed", False)),
        "hp": hp, "hp_max": hp_max, "internal": internal,
        "legs_gone": sum(1 for leg in LEGS if internal.get(leg, 1) <= 0),
        "engine_hits": cs.get("engine_hits", 0), "gyro_hits": cs.get("gyro_hits", 0),
        "sensor_hits": cs.get("sensor_hits", 0), "pilot_hits": cs.get("pilot_hits", 0),
        "cockpit_hits": cs.get("cockpit_hits", 0),
        # Java's own field on both sides (``Mounted.isDestroyed``: a breached or
        # a missing mount is not destroyed; the sim's record writes the same,
        # Unit.to_obs_dict), read on final states with every hit applied
        "weapons_destroyed": sum(1 for w in u.get("weapons", []) if w.get("destroyed")),
        "ammo": sum(max(0, a.get("shots_remaining", 0)) for a in u.get("ammo", [])),
        "crippled": bool(u.get("crippled", False)),
        "retreated": bool(u.get("retreated", False)),
        "removal": u.get("removal_condition", 0),
        # removal by ejection (an ammo explosion's auto-eject). `crew_ejected` is
        # also true after an ordinary kill, so it is not used.
        "ejected": bool(u.get("ejected", False)),
        "crew_dead": bool(u.get("crew_dead", False)),
        # Java final units (bridge since 2026-11-26): a cockpit critical, hit or
        # destroyed. None when the record has no such field.
        "cockpit_hit": u.get("cockpit_hit"),
    }


def norm_java(u: dict) -> dict:
    return _norm_from_dict(u)


def norm_sim(unit) -> dict:
    d = _norm_from_dict(unit.to_obs_dict())
    d["shutdown"] = bool(unit.shutdown)
    d["ammo"] = int(sum(unit.ammo_remaining))
    d["crippled"] = bool(unit.is_crippled())
    d["cockpit_hit"] = unit.cockpit_hits > 0
    d["pushed"] = bool(getattr(unit, "pushed_off_board", False))
    d["ammo_ejected"] = bool(unit.destroyed and getattr(unit, "op_ammo_exploded", False)
                             and unit.template.auto_eject)
    return d


_SIM_INSTRUMENTED = [False]


@contextlib.contextmanager
def instrumented_sim():
    """Note ammo explosions on a unit not yet destroyed (``op_ammo_exploded``) so
    a game ended by one can be told from a cockpit hit, for the duration of the
    block. Wraps the sim's crit application (``firing`` / ``heat``
    ``_apply_critical_choice``) and restores it after; behaviour is unchanged.
    Re-entrant: an inner block inside an outer one changes nothing."""
    if _SIM_INSTRUMENTED[0]:
        yield
        return
    from megamek_gym.sim import firing, heat
    orig = firing._apply_critical_choice
    saved = [(mod, vars(mod)["_apply_critical_choice"]) for mod in (firing, heat)]

    def wrapped(target, loc, crit_type, crit_idx, *a, **k):
        # Only an explosion on a unit still in the game: Java removes a unit on
        # its first destruction, so one already destroyed (a third engine hit
        # earlier in the same roll, a cockpit hit) keeps that ending class.
        if (crit_type == "ammo" and target.ammo_remaining[crit_idx] > 0
                and not target.destroyed):
            target.op_ammo_exploded = True
        return orig(target, loc, crit_type, crit_idx, *a, **k)

    firing._apply_critical_choice = wrapped
    heat._apply_critical_choice = wrapped
    _SIM_INSTRUMENTED[0] = True
    try:
        yield
    finally:
        for mod, fn in saved:
            mod._apply_critical_choice = fn
        _SIM_INSTRUMENTED[0] = False


def end_cause(n: dict, backend: str) -> str:
    """How a unit left the game, from its final state. Same taxonomy on both
    backends; ``retreat`` / ``pilot`` (pilot damage) only occur in Java. (Sim
    records made before 2026-11-25's leg-rule removal also have ``leg_prone``
    / ``both_legs``.)"""
    if n["retreated"] or n["removal"] == 0x0100:
        return "retreat"
    # Skidded off the board (Java REMOVE_PUSHED 0x0110, TWGameManager.java:
    # 4183-4190; the sim's ``Unit.pushed_off_board``). Java records made before
    # 2026-11-28 read it as ``destroyed_other``.
    if n["removal"] == 0x0110 or n.get("pushed"):
        return "pushed"
    # Java: an ammo explosion removes the unit as EJECTED (0x210) when the
    # center torso survives it and as DEVASTATED (0x400) when it does not.
    if n["removal"] in (0x0210, 0x0400) or n.get("ammo_ejected"):
        return "ammo"
    if n["internal"].get("CT", 1) <= 0:
        return "ct"
    if n["internal"].get("HD", 1) <= 0:
        return "head"
    if n["crew_dead"]:
        # A cockpit critical dooms the crew (``cockpit``); six pilot hits kill it
        # (``pilot``). Java's crit_state ``cockpit_hits`` counts destroyed slots,
        # and a unit removed at the end of the phase keeps its slots only "hit"
        # (resetEntityPhase: newPhase + removal before applyDamage,
        # TWGameManager.java:1070-1111), so a kill in the final phase needs the
        # final unit's ``cockpit_hit``; without it (records before 2026-11-26)
        # a cockpit kill reads as ``pilot`` (``crew_end_exact`` false).
        hit = n.get("cockpit_hit")
        if hit is None:
            hit = n["cockpit_hits"] > 0
        return "cockpit" if hit else "pilot"
    if n["engine_hits"] >= 3:
        return "engine"
    if backend == "sim" and n["destroyed"]:
        return "cockpit"
    if backend == "java" and n["destroyed"]:
        # Destroyed with the center torso, head, engine and pilot intact: an
        # ammo explosion the center torso survived. The pilot auto-ejects and
        # the unit is removed as SALVAGEABLE (final states captured 2026-11-25:
        # an AC/20 Ammo crit in the last roll log, crew_ejected, CT internal 3).
        return "ammo"
    if n["destroyed"] or n["removal"] not in (0,):
        return "destroyed_other"
    return "alive"


def _out(cause: str) -> bool:
    return cause != "alive"


def outcome_from(rl_cause: str, opp_cause: str) -> str:
    if _out(rl_cause) and _out(opp_cause):
        return "DRAW"
    if _out(rl_cause):
        return "LOSS"
    if _out(opp_cause):
        return "WIN"
    return "DRAW"


# ---------------------------------------------------------------------------
# Per-game record assembly (shared)
# ---------------------------------------------------------------------------

class GameLog:
    """Accumulates per-round snapshots of both units and turns them into the
    per-game record. A snapshot is the state at the round's first observation
    on the Java side: the RL unit's turn in the Princess arm (only the RL
    client is asked), the first mover's turn, before anyone moves, in the
    dual arm (both clients are; the sim's dual row is taken where the
    movement phase opens; docs/experiments/2026-12-17-dual-opponent-falls.md)."""

    def __init__(self):
        self.rows: dict[int, dict] = {}     # round -> {"rl": norm, "opp": norm}
        self.fire_range: dict[int, int] = {}
        self.stale_obs = [0, 0]             # rounds the RL unit moves second: [enemy moved after the obs, rounds]

    def snapshot(self, rnd: int, rl: dict, opp: dict) -> None:
        self.rows[rnd] = {"rl": rl, "opp": opp}

    def finish(self, backend: str, final_round: int, truncated: bool,
               rl: dict, opp: dict) -> dict:
        causes = {"rl": end_cause(rl, backend), "opp": end_cause(opp, backend)}
        rounds = sorted(self.rows)
        seq = [self.rows[r] for r in rounds] + [{"rl": rl, "opp": opp}]
        sides = {}
        for s in ("rl", "opp"):
            states = [row[s] for row in seq]
            first = states[0]
            falls = sum(1 for a, b in zip(states, states[1:]) if b["prone"] and not a["prone"])
            first_dmg = next((r for r, row in zip(rounds[1:] + [final_round + 1], seq[1:])
                              if row[s]["hp"] < first["hp"]), None)
            leg_round = next((r for r, row in zip(rounds + [final_round + 1], seq)
                              if row[s]["legs_gone"] >= 1), None)
            crip_round = next((r for r, row in zip(rounds + [final_round + 1], seq)
                               if row[s]["crippled"]), None)
            mid = states[:-1] or states
            sides[s] = {
                "dmg_taken": first["hp_max"] - states[-1]["hp"],
                # up to the start of the last round: the last round's damage
                # includes the kill itself (in Java an ammo explosion guts
                # every location on its way to the center torso)
                "dmg_pre_final": first["hp_max"] - mid[-1]["hp"],
                "hp_max": first["hp_max"],
                "falls": falls,
                "prone_rounds": sum(1 for x in mid if x["prone"]),
                "shutdown_rounds": sum(1 for x in mid if x["shutdown"]),
                "heat_mean": sum(x["heat"] for x in mid) / len(mid),
                "heat_max": max(x["heat"] for x in states),
                "hot_rounds": sum(1 for x in mid if x["heat"] >= 14),
                "first_dmg_round": first_dmg,
                "leg_round": leg_round,
                "crippled_round": crip_round,
                # crits as of the start of the last round: Java marks every slot
                # of a destroyed location, so the final state overcounts
                "engine_hits": mid[-1]["engine_hits"],
                "gyro_hits": mid[-1]["gyro_hits"],
                "sensor_hits": mid[-1]["sensor_hits"],
                "pilot_hits": states[-1]["pilot_hits"],
                "legs_gone": states[-1]["legs_gone"],
                "weapons_destroyed": states[-1]["weapons_destroyed"],
                "ammo_used": first["ammo"] - states[-1]["ammo"],
                "final_heat": states[-1]["heat"],
            }
        ranges = list(self.fire_range.values())
        # per-round rows (state at the round's first observation, as above; the last row is the final
        # state) so that further quantities can be derived without replaying
        trace = []
        for r, row in zip(rounds + [final_round + 1], seq):
            a, b = row["rl"], row["opp"]
            trace.append([r, a["hp"], b["hp"], a["heat"], b["heat"], int(a["prone"]), int(b["prone"]),
                          int(a["shutdown"]), int(b["shutdown"]), a["x"], a["y"], b["x"], b["y"],
                          a["ammo"], b["ammo"], int(a["crippled"]), int(b["crippled"]),
                          a["legs_gone"], b["legs_gone"], a["pilot_hits"], b["pilot_hits"],
                          self.fire_range.get(r)])
        return {
            "n_snapshots": len(rounds),
            "trace": trace,
            "outcome": outcome_from(causes["rl"], causes["opp"]),
            "rounds": final_round,
            "truncated": bool(truncated),
            "end": causes,
            # pilot / cockpit endings told apart (always in the sim; in Java when
            # the final units carry the bridge's cockpit_hit)
            "crew_end_exact": backend == "sim" or (rl.get("cockpit_hit") is not None
                                                   and opp.get("cockpit_hit") is not None),
            "sides": sides,
            "fire_range_mean": (sum(ranges) / len(ranges)) if ranges else None,
            "stale_obs": self.stale_obs,
        }


# ---------------------------------------------------------------------------
# Sim side
# ---------------------------------------------------------------------------

_SIM_BOARDS: dict[str, object] = {}


def _sim_board(name: str):
    if name not in _SIM_BOARDS:
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.env import MegaMekSimEnv
        cfg = MegaMekConfig(board=name, backend="sim")
        _SIM_BOARDS[name] = MegaMekSimEnv._load_board(cfg)
    return _SIM_BOARDS[name]


def _unit_view(unit) -> dict | None:
    """The policy's view of a unit; None for a destroyed one: Java's client
    has removed a unit destroyed in the movement phase by the time the other
    side is asked (MovePathHandler.java:2095-2099), and the Java driver's
    policy then sees no enemy (T-012)."""
    if unit.destroyed:
        return None
    return {"x": unit.x, "y": unit.y, "facing": unit.facing, "prone": unit.prone}


def play_sim_game(cell: dict, seed: int) -> dict:
    """One sim game of ``cell``; returns its record."""
    with instrumented_sim():
        return _play_sim_game(cell, seed)


def _play_sim_game(cell: dict, seed: int) -> dict:
    from megamek_gym.sim.game import Game
    arm = cell["arm"]
    game = Game(
        rl_unit_name=cell["rl_unit"], opponent_unit_names=cell["opp_unit"],
        rl_start=tuple(cell["rl_start"]), opp_starts=tuple(cell["opp_start"]),
        max_rounds=cell["max_rounds"], board=_sim_board(cell["board"]),
    )
    rl_st = rl_policy_state(cell, seed)
    opp_st = PolicyState(seed * 2 + 2, cell.get("standoff"), cell.get("epsilon", EPSILON))
    rl, opp = game.rl_unit, game.opp_unit
    if arm == "dual":
        def _opp_select(o, moves, rl_has_moved=False):
            return policy_move(_unit_view(o), _unit_view(rl), moves, opp_st)
        game._select_opponent_move = _opp_select
        # the scripted side picks from the legal-move list, as Java's RL bot
        game.opponent_move_source = "legal"
        game._resolve_physical = lambda opp_firing_results: []
        # Java's dual arm: both sides are RL clients firing through
        # PrincessFireProxy, which never aims (Game.opponent_aims)
        game.opponent_aims = False

    log = GameLog()
    rolls = Counter()
    if arm == "dual":
        # Java's dual arm snapshots a round at its first observation: the
        # first mover's turn, before anyone moves (JavaLane.play). Take the
        # sim's row where the movement phase opens, so that an opponent that
        # moved first is seen as the round found it (at the RL unit's turn an
        # opponent that fell, then got up first thing next round, was never
        # seen prone: docs/experiments/2026-12-17-dual-opponent-falls.md). The
        # Princess arm keeps the RL unit's turn: Java's Princess arm has only
        # the RL client's observations.
        open_round = game._open_round

        def _open_round_snapshot():
            if not (opp.destroyed or rl.destroyed):
                log.snapshot(game.round, norm_sim(rl), norm_sim(opp))
            return open_round()
        game._open_round = _open_round_snapshot
    obs = game.reset(seed=seed)
    while not (obs.get("terminated") or obs.get("truncated")):
        rnd = game.round
        if not opp.destroyed and rnd not in log.rows:
            # the Java driver snapshots a round only from an observation with
            # both units (a decision after the opponent was destroyed in its
            # opening move has the RL unit alone, T-012)
            log.snapshot(rnd, norm_sim(rl), norm_sim(opp))
        seen = (opp.x, opp.y)
        moved_first = bool(game.rl_moves_first)
        moves = obs["legal_moves"]
        action = policy_move(_unit_view(rl), _unit_view(opp), moves, rl_st)
        obs = game.step(action)
        # The round just played: the last entry, or the one before it when the
        # opponent's opening move of the next round ended the game.
        entry = next((e for e in reversed(game.round_log[-2:]) if e["round"] == rnd), None)
        if entry is not None:
            for pr in entry.get("physical_results", []) or []:
                rolls["physical"] += 1
                rolls["physical_hit"] += int(bool(pr.get("hit")))
            for pu in entry.get("physical_unported", []) or []:
                # Java's Princess attacks the building of the RL unit inside
                # it (ported in scope step B4: nothing flags it now; older records)
                rolls["bldg_attack_opp_unported"] += 1
            snap = entry.get("phase_snapshots", {}).get("post_movement")
            # a firing phase with both units (Java's firing report; none after
            # a unit was destroyed in the movement phase, T-012)
            if snap and not (snap[0]["destroyed"] or snap[1]["destroyed"]):
                log.fire_range[rnd] = hex_distance(snap[0]["x"], snap[0]["y"],
                                                   snap[1]["x"], snap[1]["y"])
                if not moved_first:
                    log.stale_obs[1] += 1
                    log.stale_obs[0] += int((snap[1]["x"], snap[1]["y"]) != seen)
    # failed skid checks by side and by how the skid ended (game_movement._skid
    # ``skid_stop``; "building" is where the port stops), the skids that met a
    # unit, and those with a part of a skid into a unit that is not ported
    # (``skid_unported``: a displacement fall, into a building, a domino), over
    # the whole round log (an opponent's opening move that ends the game
    # included)
    for entry in game.round_log:
        for side, mv in (("rl", entry.get("rl_movement")),
                         *(("opp", m) for m in entry.get("opp_movements") or [])):
            if mv and mv.get("skid"):
                rolls[f"skid_{side}_{mv.get('skid_stop')}"] += 1
                if mv.get("skid_units"):
                    rolls[f"skid_{side}_unit_met"] += 1
                if skid_unported(mv):
                    rolls[f"skid_{side}_unported"] += 1
            if mv and mv.get("refused_step"):
                # a move from inside stopped before a step of MOVE_ILLEGAL
                # type (game_movement._inside_move_steps: a guard, planned and
                # executed with different elevations; expected never)
                rolls[f"refused_{side}"] += 1
            if mv and mv.get("unported"):
                # a move out of a building without Java's exit rules (scope
                # step B3; game_movement._execute_move)
                rolls[f"exit_{side}_unported"] += 1
    rec = log.finish("sim", game.round, bool(game.truncated), norm_sim(rl), norm_sim(opp))
    rec.update(backend="sim", seed=seed, standoff_rl=rl_st.standoff,
               standoff_opp=opp_st.standoff if arm == "dual" else None,
               reported_outcome=game.game_outcome, rolls=dict(rolls))
    return rec


def skid_unported(mv: dict) -> bool:
    """Does a move record hold a part of a skid into a unit the sim does not
    port (``game_movement._displace``: a displacement fall, a displacement
    into a building, a domino; the turn order of an RL unit that stepped
    aside with opponents still to move)?"""
    recs = list(mv.get("skid_displaced") or [])
    for enc in mv.get("skid_units") or []:
        recs += [enc[k] for k in ("target_displaced", "attacker_displaced") if k in enc]
    return bool(mv.get("skid_unported")) or any(r.get("unported") for r in recs)


def _sim_worker(args):
    cell, seeds = args
    out = []
    for s in seeds:
        try:
            out.append(play_sim_game(cell, s))
        except Exception as e:  # a crash is a finding, not a reason to stop
            out.append({"backend": "sim", "seed": s, "error": f"{type(e).__name__}: {e}"})
    return out


def run_sim(cell: dict, n_games: int, workers: int, seed0: int = 0) -> list[dict]:
    seeds = list(range(seed0, seed0 + n_games))
    chunks = [seeds[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        parts = list(pool.map(_sim_worker, [(cell, c) for c in chunks]))
    recs = [r for p in parts for r in p]
    recs.sort(key=lambda r: r["seed"])
    return recs


# ---------------------------------------------------------------------------
# Java side
# ---------------------------------------------------------------------------

class JavaLane:
    """One persistent JVM playing games of a cell over the RL bridge socket."""

    def __init__(self, cell: dict, megamek_dir: str, port: int):
        self.cell = cell
        self.megamek_dir = megamek_dir
        self.port = port
        self.java = None
        self.sock = None
        self.reader = None
        self.fresh = True

    def _start(self) -> None:
        from megamek_gym.java_process import JavaProcess
        c = self.cell
        self.java = JavaProcess(
            megamek_dir=self.megamek_dir, rl_unit=c["rl_unit"], opponent_unit=c["opp_unit"],
            board=c["board"], port=self.port, timeout_minutes=c.get("timeout_minutes", 10),
            max_rotating_round_saves=0, firing_strategy="princess",
            max_game_rounds=c["max_rounds"],
            opponent_type="rl" if c["arm"] == "dual" else "princess",
            # off unless the cell asks (T-361 / T-800: the 6463b6e96d reference of
            # 2026-12-16 and every earlier Java set were collected with it on)
            auto_wake_pilot=bool(c.get("java_auto_wake_pilot", False)), force_gc=True,
            rl_fixed_coords=tuple(c["rl_start"]), opponent_fixed_coords=tuple(c["opp_start"]),
            forced_withdrawal=bool(c.get("java_forced_withdrawal", False)),
        )
        self.java.start()
        deadline = time.time() + 90
        while True:
            try:
                self.sock = socket.create_connection(("localhost", self.port), timeout=5)
                break
            except OSError:
                if time.time() > deadline or not self.java.is_alive():
                    self.close()
                    raise ConnectionError(f"no bridge on port {self.port}")
                time.sleep(0.5)
        self.sock.settimeout(120)
        self.reader = self.sock.makefile("r", encoding="utf-8")
        self.fresh = True

    def close(self) -> None:
        try:
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass
        self.sock = self.reader = None
        if self.java is not None:
            try:
                self.java.stop()
            except Exception:
                pass
        self.java = None

    def _read(self) -> dict:
        line = self.reader.readline()
        if not line:
            raise ConnectionError("bridge closed")
        return json.loads(line)

    def _send(self, msg: dict) -> None:
        self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def play(self, seed: int) -> dict:
        """One game. Raises on any bridge failure (the caller restarts the JVM
        and replays the seed; a failed game is never counted)."""
        c = self.cell
        if self.java is None or not self.java.is_alive() or self.sock is None:
            self.close()
            self._start()
        if not self.fresh:
            self._send({"type": "reset"})
        self.fresh = False

        rl_st = rl_policy_state(c, seed)
        opp_st = PolicyState(seed * 2 + 2, c.get("standoff"), c.get("epsilon", EPSILON))
        log = GameLog()
        rl_owner = None
        rolls = Counter()
        psr_triggers = Counter()
        pending_seen: dict[int, tuple] = {}     # round -> enemy hex the RL obs showed
        n_obs = 0
        while True:
            obs = self._read()
            if (obs.get("terminated") or obs.get("truncated")) and n_obs == 0:
                continue        # the other client's terminal line of the previous game
            n_obs += 1
            self._tally_rolls(obs, rolls, psr_triggers)
            if obs.get("terminated") or obs.get("truncated"):
                break
            units = obs.get("units", [])
            active = obs.get("active_entity_id", -1)
            owner = next((u["owner"] for u in units if u["id"] == active), None)
            if rl_owner is None:
                if c["arm"] == "dual":
                    rl_owner = next((u["owner"] for u in units
                                     if (u["x"], u["y"]) == tuple(c["rl_start"])), owner)
                else:
                    rl_owner = owner
            me = next((u for u in units if u["owner"] == owner), None)
            enemy = next((u for u in units if u["owner"] != owner), None)
            rl_u = next((u for u in units if u["owner"] == rl_owner), None)
            opp_u = next((u for u in units if u["owner"] != rl_owner), None)
            rnd = obs.get("round", 0)
            if rl_u is not None and opp_u is not None:
                if rnd not in log.rows:
                    log.snapshot(rnd, norm_java(rl_u), norm_java(opp_u))
            fr = obs.get("firing_report")
            if fr and fr.get("rl_entity") and fr.get("opp_entity") and owner == rl_owner:
                a, b = fr["rl_entity"], fr["opp_entity"]
                if (rnd - 1) not in log.fire_range:
                    log.fire_range[rnd - 1] = hex_distance(a["x"], a["y"], b["x"], b["y"])
                    if (rnd - 1) in pending_seen:
                        log.stale_obs[1] += 1
                        log.stale_obs[0] += int(pending_seen[rnd - 1] != (b["x"], b["y"]))
            if (owner == rl_owner and enemy is not None and rnd not in pending_seen
                    and obs.get("rl_moves_first") is False):
                pending_seen[rnd] = (enemy["x"], enemy["y"])
            moves = obs.get("legal_moves", [])
            st = rl_st if owner == rl_owner else opp_st
            action = policy_move(me, enemy, moves, st) if (me is not None and moves) else 0
            self._send({"type": "action", "move_index": action})

        finals = {u["owner"]: u for u in obs.get("final_units", [])}
        if rl_owner is None or len(finals) < 2:
            raise ConnectionError("terminal observation without final_units")
        rl_f = norm_java(finals[rl_owner])
        opp_f = norm_java(next(u for o, u in finals.items() if o != rl_owner))
        rec = log.finish("java", obs.get("round", 0), bool(obs.get("truncated")), rl_f, opp_f)
        rec.update(backend="java", seed=seed, standoff_rl=rl_st.standoff,
                   standoff_opp=opp_st.standoff if c["arm"] == "dual" else None,
                   reported_outcome=obs.get("game_outcome"),
                   rolls=dict(rolls), psr_triggers=dict(psr_triggers),
                   java_auto_wake_pilot=bool(c.get("java_auto_wake_pilot", False)))
        return rec

    @staticmethod
    def _tally_rolls(obs: dict, rolls: Counter, psr_triggers: Counter) -> None:
        rl = obs.get("roll_log") or {}
        for p in rl.get("psrs", []):
            rolls["psr"] += 1
            rolls["psr_failed"] += int(not p.get("passed", True))
            psr_triggers[str(p.get("trigger", "?"))[:60]] += 1
        for h in rl.get("heat_checks", []):
            rolls["shutdown"] += int(bool(h.get("shutdown")))
            rolls["ammo_cookoff"] += int(bool(h.get("ammo_exploded")))
        # physical-phase attacks only, as the sim's count (``physical_results``):
        # a skid's avoid / charge records (megamek rl-skid-charge-log) left out
        for a in physical_phase_attacks(rl):
            rolls["physical"] += 1
            rolls["physical_hit"] += int(bool(a.get("hit")))
        rolls["weapon_hits"] += len(rl.get("weapon_attacks", []))
        for cr in rl.get("crits", []):
            rolls["crit_rolls"] += 1
            rolls["crits_applied"] += len(cr.get("crits_applied", []))


def _java_lane_worker(cell: dict, megamek_dir: str, port: int, seeds: list[int],
                      progress: list) -> list[dict]:
    lane = JavaLane(cell, megamek_dir, port)
    out = []
    try:
        for s in seeds:
            for attempt in range(4):
                try:
                    out.append(lane.play(s))
                    if cell.get("java_fresh_jvm"):
                        lane.close()
                    break
                except Exception as e:  # BindException at startup, bridge drop, timeout
                    progress.append(("retry", port, s, f"{type(e).__name__}: {e}"))
                    lane.close()
                    time.sleep(1.0 + attempt)
            else:
                out.append({"backend": "java", "seed": s, "error": "4 attempts failed"})
            progress.append(("done", port, s, ""))
    finally:
        lane.close()
    return out


# ---------------------------------------------------------------------------
# Statistics and report
# ---------------------------------------------------------------------------

def _rate(recs, pred):
    n = len(recs)
    k = sum(1 for r in recs if pred(r))
    return k, n


def _prop_z(k1, n1, k2, n2):
    if not n1 or not n2:
        return 0.0
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-12))
    return (p1 - p2) / se


def _mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1) if len(xs) > 1 else 0.0
    return m, math.sqrt(v), len(xs)


def _welch_z(a, b):
    ma, sa, na = _mean_sd(a)
    mb, sb, nb = _mean_sd(b)
    if not na or not nb:
        return None
    se = math.sqrt(sa * sa / na + sb * sb / nb)
    if abs(ma - mb) <= 1e-9 * max(1.0, abs(ma), abs(mb)):
        return 0.0
    return (ma - mb) / max(se, 1e-9)


CREW_ENDS = ("pilot", "cockpit")


def end_label(r: dict, merge_crew: bool = False) -> str:
    """One label per game: outcome plus how the loser(s) left. *merge_crew*
    reads ``pilot`` and ``cockpit`` as one class, ``pilot_or_cockpit`` (what a
    Java record without ``crew_end_exact`` can tell)."""
    if r.get("backend") == "java":      # records written before the rule above
        r["end"] = {k: ("ammo" if v == "destroyed_other" else v) for k, v in r["end"].items()}
    if merge_crew:
        r = {**r, "end": {k: ("pilot_or_cockpit" if v in CREW_ENDS else v)
                          for k, v in r["end"].items()}}
    if r["truncated"]:
        return "DRAW:round_cap"
    o = r["outcome"]
    if o == "WIN":
        return f"WIN:{r['end']['opp']}"
    if o == "LOSS":
        return f"LOSS:{r['end']['rl']}"
    return f"DRAW:{r['end']['rl']}+{r['end']['opp']}"


def _ammo_firing_share(r: dict, col: int) -> float | None:
    """Share of rounds in which the unit's ammunition count dropped by 1-5: it
    fired an ammo weapon. Larger drops are a bin lost to an explosion or with
    its location, which the sim zeroes at once and Java's observation does not,
    so total "ammo used" is not comparable between the backends."""
    t = r.get("trace") or []
    steps = [a[col] - b[col] for a, b in zip(t, t[1:-1])]
    if not steps:
        return None
    return sum(1 for d in steps if 0 < d <= 5) / len(steps)


SCALARS = [
    ("rounds", lambda r: r["rounds"]),
    ("fire range (mean)", lambda r: r.get("fire_range_mean")),
    ("rl dmg before last round", lambda r: r["sides"]["rl"]["dmg_pre_final"]),
    ("opp dmg before last round", lambda r: r["sides"]["opp"]["dmg_pre_final"]),
    ("rl dmg/round (before last)", lambda r: r["sides"]["rl"]["dmg_pre_final"] / (r["n_snapshots"] - 1)
     if r["n_snapshots"] > 1 else None),
    ("opp dmg/round (before last)", lambda r: r["sides"]["opp"]["dmg_pre_final"] / (r["n_snapshots"] - 1)
     if r["n_snapshots"] > 1 else None),
    ("first dmg round (rl)", lambda r: r["sides"]["rl"]["first_dmg_round"]),
    ("rl falls", lambda r: r["sides"]["rl"]["falls"]),
    ("opp falls", lambda r: r["sides"]["opp"]["falls"]),
    ("rl prone rounds", lambda r: r["sides"]["rl"]["prone_rounds"]),
    ("opp prone rounds", lambda r: r["sides"]["opp"]["prone_rounds"]),
    ("rl heat mean", lambda r: r["sides"]["rl"]["heat_mean"]),
    ("opp heat mean", lambda r: r["sides"]["opp"]["heat_mean"]),
    ("rl hot rounds (14+)", lambda r: r["sides"]["rl"]["hot_rounds"]),
    ("opp hot rounds (14+)", lambda r: r["sides"]["opp"]["hot_rounds"]),
    ("rl shutdown rounds", lambda r: r["sides"]["rl"]["shutdown_rounds"]),
    ("opp shutdown rounds", lambda r: r["sides"]["opp"]["shutdown_rounds"]),
    ("rl rounds firing ammo (share)", lambda r: _ammo_firing_share(r, 13)),
    ("opp rounds firing ammo (share)", lambda r: _ammo_firing_share(r, 14)),
    ("rl engine hits", lambda r: r["sides"]["rl"]["engine_hits"]),
    ("opp engine hits", lambda r: r["sides"]["opp"]["engine_hits"]),
    ("rl gyro hits", lambda r: r["sides"]["rl"]["gyro_hits"]),
    ("opp gyro hits", lambda r: r["sides"]["opp"]["gyro_hits"]),
    ("rl legs gone", lambda r: r["sides"]["rl"]["legs_gone"]),
    ("opp legs gone", lambda r: r["sides"]["opp"]["legs_gone"]),
]

# Pre-registered thresholds (docs/experiments/2026-11-25-outcome-parity.md)
Z_OUTCOME = 2.58        # 99 %: win / loss / draw share and each ending class
Z_METRIC = 3.29         # 99.9 %: the scalar panel (25 rows per cell)
MIN_GAP = 3.0           # points: a significant gap smaller than this is reported, not flagged


def relabel_java_no_retreat(r: dict) -> str | None:
    """None when the game ended by a retreat (its outcome without forced
    withdrawal is unknown); otherwise the outcome."""
    if "retreat" in (r["end"]["rl"], r["end"]["opp"]):
        return None
    return r["outcome"]


def summarize_cell(sim: list[dict], java: list[dict]) -> dict:
    sim = [r for r in sim if "error" not in r]
    java = [r for r in java if "error" not in r]
    out = {"n_sim": len(sim), "n_java": len(java), "outcome": {}, "endings": {},
           "scalars": {}, "flags": []}
    if not sim or not java:
        return out
    for o in ("WIN", "LOSS", "DRAW"):
        ks, ns = _rate(sim, lambda r: r["outcome"] == o)
        kj, nj = _rate(java, lambda r: r["outcome"] == o)
        z = _prop_z(ks, ns, kj, nj)
        gap = 100 * (ks / ns - kj / nj)
        out["outcome"][o] = {"sim": 100 * ks / ns, "java": 100 * kj / nj, "gap": gap, "z": z}
        if abs(z) >= Z_OUTCOME and abs(gap) >= MIN_GAP:
            out["flags"].append(f"outcome {o}: sim {100*ks/ns:.1f} vs java {100*kj/nj:.1f} (z={z:+.1f})")
    # Java records without the cockpit flag cannot tell a cockpit kill from a
    # pilot death: compare the two as one class then
    merge = not all(r.get("crew_end_exact") for r in java)
    out["crew_endings_merged"] = merge
    cs = Counter(end_label(r, merge) for r in sim)
    cj = Counter(end_label(r, merge) for r in java)
    labels = cs + cj
    for lab in sorted(labels, key=lambda x: -labels[x]):
        z = _prop_z(cs[lab], len(sim), cj[lab], len(java))
        gap = 100 * (cs[lab] / len(sim) - cj[lab] / len(java))
        out["endings"][lab] = {"sim": 100 * cs[lab] / len(sim), "java": 100 * cj[lab] / len(java),
                               "gap": gap, "z": z}
        if abs(z) >= Z_OUTCOME and abs(gap) >= MIN_GAP:
            out["flags"].append(f"ending {lab}: sim {100*cs[lab]/len(sim):.1f} vs java {100*cj[lab]/len(java):.1f} (z={z:+.1f})")
    for name, fn in SCALARS:
        a, b = [fn(r) for r in sim], [fn(r) for r in java]
        ma, _, na = _mean_sd(a)
        mb, _, nb = _mean_sd(b)
        z = _welch_z(a, b)
        out["scalars"][name] = {"sim": ma, "java": mb, "z": z, "n_sim": na, "n_java": nb}
        if z is not None and abs(z) >= Z_METRIC:
            out["flags"].append(f"{name}: sim {ma:.2f} vs java {mb:.2f} (z={z:+.1f})")
    # Java-only facts that size the known gaps
    nj = len(java)
    out["java_only"] = {
        "retreat_endings": 100 * sum(1 for r in java if "retreat" in r["end"].values()) / nj,
        "opp_crippled_ever": 100 * sum(1 for r in java if r["sides"]["opp"]["crippled_round"] is not None) / nj,
        "pilot_endings": 100 * sum(1 for r in java if "pilot" in r["end"].values()) / nj,
        "cockpit_endings": 100 * sum(1 for r in java if "cockpit" in r["end"].values()) / nj,
        "leg_lost_any": 100 * sum(1 for r in java if r["sides"]["rl"]["leg_round"] is not None
                                  or r["sides"]["opp"]["leg_round"] is not None) / nj,
        "pilot_hits_rl": sum(r["sides"]["rl"]["pilot_hits"] for r in java) / nj,
        "pilot_hits_opp": sum(r["sides"]["opp"]["pilot_hits"] for r in java) / nj,
        "stale_obs": _stale(java),
    }
    def per_game(recs, key):
        return sum(r.get("rolls", {}).get(key, 0) for r in recs) / len(recs)
    out["physical"] = {b: {"attacks": per_game(rs, "physical"), "hits": per_game(rs, "physical_hit")}
                       for b, rs in (("sim", sim), ("java", java))}
    out["sim_only"] = {
        "leg_lost_any": 100 * sum(1 for r in sim if r["sides"]["rl"]["leg_round"] is not None
                                  or r["sides"]["opp"]["leg_round"] is not None) / len(sim),
        "opp_crippled_ever": 100 * sum(1 for r in sim if r["sides"]["opp"]["crippled_round"] is not None) / len(sim),
        "stale_obs": _stale(sim),
    }
    kept = [r for r in java if relabel_java_no_retreat(r) is not None]
    rel2 = Counter(r["outcome"] for r in kept)
    out["java_no_retreat"] = {"n": len(kept), **{o: 100 * rel2[o] / max(1, len(kept)) for o in ("WIN", "LOSS", "DRAW")}}
    return out


def _stale(recs):
    a = sum(r.get("stale_obs", [0, 0])[0] for r in recs)
    b = sum(r.get("stale_obs", [0, 0])[1] for r in recs)
    return (100 * a / b) if b else None


def cell_key(cell: dict) -> str:
    def short(u):
        return u.split()[0].lower()
    board = cell["board"].split("/")[-1].replace("16x17 ", "").replace(" ", "").replace("(", "").replace(")", "").lower()
    name = f"{cell['arm']}__{short(cell['rl_unit'])}_v_{short(cell['opp_unit'])}__{board}"
    park = parse_policy(cell.get("policy"))
    if park is not None:
        name += f"__park{park[0]}-{park[1]}"
    return name


def sim_variant(cell: dict) -> str:
    return "legs-play-on"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def format_cell(name: str, variant: str, s: dict, verbose: bool = False) -> str:
    lines = [f"== {name}  [sim {variant}]  sim n={s['n_sim']}  java n={s['n_java']}"]
    if not s["outcome"]:
        return lines[0] + "  (missing one side)"
    o = s["outcome"]
    lines.append("  outcome   " + "   ".join(
        f"{k} sim {o[k]['sim']:5.1f} java {o[k]['java']:5.1f} ({o[k]['gap']:+5.1f}, z={o[k]['z']:+.1f})"
        for k in ("WIN", "LOSS", "DRAW")))
    lines.append("  endings (% of games)        sim    java     gap      z")
    for lab, e in s["endings"].items():
        if max(e["sim"], e["java"]) < 1.0 and not verbose:
            continue
        lines.append(f"    {lab:<24} {e['sim']:6.1f} {e['java']:6.1f} {e['gap']:+7.1f} {e['z']:+6.1f}")
    lines.append("  scalars (per game)          sim    java       z")
    for nm, e in s["scalars"].items():
        if e["z"] is None:
            continue
        mark = " *" if abs(e["z"]) >= Z_METRIC else ""
        if verbose or mark:
            lines.append(f"    {nm:<24} {e['sim']:6.2f} {e['java']:6.2f} {e['z']:+7.1f}{mark}")
    j, si = s["java_only"], s["sim_only"]
    lines.append(f"  java: retreat endings {j['retreat_endings']:.1f} %, opp ever crippled {j['opp_crippled_ever']:.1f} %, "
                 f"pilot endings {j['pilot_endings']:.1f} %, "
                 f"a leg lost {j['leg_lost_any']:.1f} %, pilot hits rl/opp {j['pilot_hits_rl']:.2f}/{j['pilot_hits_opp']:.2f}")
    lines.append(f"  sim:  a leg lost {si['leg_lost_any']:.1f} %, opp ever crippled {si['opp_crippled_ever']:.1f} %")
    if j.get("stale_obs") is not None or si.get("stale_obs") is not None:
        lines.append(f"  enemy moved after the RL observation: sim {si.get('stale_obs') or 0:.1f} % of rounds, "
                     f"java {j.get('stale_obs') or 0:.1f} %")
    ph = s.get("physical")
    if ph:
        lines.append(f"  physical attacks per game (the sim counts a double punch once): sim {ph['sim']['attacks']:.2f} "
                     f"({ph['sim']['hits']:.2f} hit), java {ph['java']['attacks']:.2f} ({ph['java']['hits']:.2f} hit)")
    nr = s["java_no_retreat"]
    lines.append(f"  java games not ended by retreat (n={nr['n']}): WIN {nr['WIN']:.1f} LOSS {nr['LOSS']:.1f} DRAW {nr['DRAW']:.1f}")
    lines.append(f"  FLAGS: {len(s['flags'])}" + ("" if not s["flags"] else "\n    " + "\n    ".join(s["flags"])))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_cells(args) -> list[dict]:
    cells = []
    pairings = []
    for spec in args.pairings or []:
        a, b = spec.split(":")
        pairings.append((_unit_by_prefix(a), _unit_by_prefix(b)))
    if not pairings:
        units = [_unit_by_prefix(u) for u in args.units] if args.units else MIRROR_UNITS
        pairings = [(u, u) for u in units]
    for arm in args.arms:
        for rl_u, opp_u in pairings:
            cells.append({
                "arm": arm, "rl_unit": rl_u, "opp_unit": opp_u, "board": args.board,
                "rl_start": list(args.rl_start), "opp_start": list(args.opp_start),
                "max_rounds": args.max_rounds, "epsilon": args.epsilon,
                "standoff": args.standoff,
                "policy": args.policy,
                "java_fresh_jvm": bool(args.java_fresh_jvm),
                "java_forced_withdrawal": bool(args.java_forced_withdrawal),
                "java_auto_wake_pilot": bool(args.java_auto_wake_pilot),
            })
    return cells


def _unit_by_prefix(p: str) -> str:
    from megamek_gym.sim.unit import SUPPORTED_UNITS
    hits = [u for u in SUPPORTED_UNITS if u.lower().startswith(p.lower())]
    if len(hits) != 1:
        raise SystemExit(f"unit prefix {p!r} matches {hits}")
    return hits[0]


def cmd_run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = build_cells(args)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    meta["runs"].append({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv[1:],
        "git": _git_head(REPO), "megamek_git": _git_head(Path(args.megamek_dir)) if args.megamek_dir else None,
        "auto_wake_pilot": bool(args.java_auto_wake_pilot),
    })
    meta_path.write_text(json.dumps(meta, indent=1))
    for cell in cells:
        name = cell_key(cell)
        print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)
        if "sim" in args.backends:
            t0 = time.time()
            recs = run_sim(cell, args.sim_games, args.sim_workers, args.seed0)
            write_jsonl(out / f"{name}__sim__{sim_variant(cell)}.jsonl", recs)
            errs = sum(1 for r in recs if "error" in r)
            print(f"    sim {len(recs)} games ({errs} errors) {time.time() - t0:.0f}s", flush=True)
        if "java" in args.backends:
            path = out / f"{name}__java.jsonl"
            have = load_jsonl(path)
            done = {r["seed"] for r in have if "error" not in r}
            need = [s for s in range(args.seed0, args.seed0 + args.java_games) if s not in done]
            if need:
                t0 = time.time()
                # contiguous block of new seeds
                recs, retries = run_java_seeds(cell, need, args.megamek_dir, args.port, args.lanes)
                have = [r for r in have if "error" not in r] + recs
                have.sort(key=lambda r: r["seed"])
                write_jsonl(path, have)
                errs = sum(1 for r in recs if "error" in r)
                print(f"    java +{len(recs)} games ({errs} errors, {retries} retries) "
                      f"{time.time() - t0:.0f}s", flush=True)
            else:
                print(f"    java: {len(have)} games already collected", flush=True)
    return 0


def run_java_seeds(cell, seeds, megamek_dir, base_port, lanes):
    chunks = [c for c in (seeds[i::lanes] for i in range(lanes)) if c]
    progress: list = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        futs = [pool.submit(_java_lane_worker, cell, megamek_dir, base_port + i, c, progress)
                for i, c in enumerate(chunks)]
        last = 0
        while not all(f.done() for f in futs):
            time.sleep(5)
            if time.time() - last > 60:
                last = time.time()
                done = sum(1 for p in progress if p[0] == "done")
                print(f"    java {done}/{len(seeds)}  {time.time() - t0:.0f}s", flush=True)
        recs = [r for f in futs for r in f.result()]
    for p in progress:
        if p[0] == "retry":
            print(f"    retry port {p[1]} seed {p[2]}: {p[3]}", flush=True)
    return recs, sum(1 for p in progress if p[0] == "retry")


def _git_head(path: Path) -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short=10", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def collect_report(out: Path) -> dict:
    """{cell name: {sim variant: summary}} for every cell with both sides."""
    res: dict = defaultdict(dict)
    for jpath in sorted(out.glob("*__java.jsonl")):
        name = jpath.name[: -len("__java.jsonl")]
        java = load_jsonl(jpath)
        for spath in sorted(out.glob(f"{name}__sim__*.jsonl")):
            variant = spath.name[len(name) + len("__sim__"): -len(".jsonl")]
            res[name][variant] = summarize_cell(load_jsonl(spath), java)
    return res


def cmd_report(args) -> int:
    out = Path(args.out)
    res = collect_report(out)
    if not res:
        print("no cell with both a sim and a java file in", out)
        return 1
    n_flags = 0
    brief = ["| cell | sim variant | n sim / java | WIN sim / java (gap) | LOSS sim / java (gap) "
             "| DRAW sim / java (gap) | flags |", "|---|---|---|---|---|---|---|"]
    for name, variants in res.items():
        for variant, s in variants.items():
            if args.variant and variant != args.variant:
                continue
            if not args.brief:
                print(format_cell(name, variant, s, verbose=args.verbose))
                print()
            n_flags += len(s["flags"])
            if s["outcome"]:
                o = s["outcome"]
                brief.append(
                    f"| {name} | {variant} | {s['n_sim']} / {s['n_java']} | "
                    + " | ".join(f"{o[k]['sim']:.1f} / {o[k]['java']:.1f} ({o[k]['gap']:+.1f})"
                                 for k in ("WIN", "LOSS", "DRAW"))
                    + f" | {len(s['flags'])} |")
    if args.brief:
        print("\n".join(brief))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    print(f"total flags: {n_flags}")
    return 0 if n_flags == 0 or not args.strict else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="collect games")
    r.add_argument("--out", required=True)
    r.add_argument("--megamek-dir", default=None)
    r.add_argument("--port", type=int, default=25000)
    r.add_argument("--backends", nargs="+", default=["sim", "java"], choices=["sim", "java"])
    r.add_argument("--arms", nargs="+", default=["princess", "dual"], choices=["princess", "dual"])
    r.add_argument("--units", nargs="*", help="unit name prefixes for mirrors (default: all six)")
    r.add_argument("--pairings", nargs="*", help="rl:opp unit prefixes instead of mirrors")
    r.add_argument("--board", default=DEFAULT_BOARD)
    r.add_argument("--rl-start", type=int, nargs=2, default=DEFAULT_RL_START)
    r.add_argument("--opp-start", type=int, nargs=2, default=DEFAULT_OPP_START)
    r.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    r.add_argument("--epsilon", type=float, default=EPSILON)
    r.add_argument("--standoff", type=int, default=None, help="fixed range to hold (default: 1/4/7 drawn per game)")
    r.add_argument("--policy", default=ENGAGE,
                   help="the RL side's scripted policy: 'engage' (hold the standoff range, the default) or "
                        "'park:X,Y' (go to hex X,Y and stand there facing the enemy); a dual opponent engages")
    r.add_argument("--sim-games", type=int, default=2000)
    r.add_argument("--java-games", type=int, default=400)
    r.add_argument("--sim-workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    r.add_argument("--lanes", type=int, default=DEFAULT_JVM_POOL, help="JVMs at once")
    r.add_argument("--seed0", type=int, default=0)
    r.add_argument("--java-fresh-jvm", action="store_true",
                   help="a new JVM for every Java game. Was needed against Princess before megamek 98da86c89a "
                        "(one Princess object played every game of a reused JVM and carried her memory of "
                        "crippled enemies across; docs/experiments/2026-11-25-princess-reused-jvm.md). Kept as "
                        "the reference arm for checking the persistent reset")
    r.add_argument("--java-forced-withdrawal", action="store_true",
                   help="Java's Princess follows the Forced Withdrawal rule (upstream default). Off by default "
                        "in the harness since 2026-11-25, as in the sim; Java records collected before that "
                        "(reading-clean / reading-cold) had it on")
    r.add_argument("--java-auto-wake-pilot", action="store_true",
                   help="the bridge's autoWakePilot (the RL client wakes its copy of a knocked-out pilot and "
                        "is offered a conscious pilot's moves; T-361). Off by default since 2026-12-17; every "
                        "Java set collected before that (the 6463b6e96d reference included) had it on")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report", help="compare collected games")
    p.add_argument("out")
    p.add_argument("--variant", default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--json", default=None)
    p.add_argument("--brief", action="store_true", help="one markdown table row per cell and variant")
    p.add_argument("--strict", action="store_true", help="exit 2 when any cell is flagged")
    p.set_defaults(fn=cmd_report)
    # the whole-game parity gate (tools/validation/parity_gate.py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import parity_gate
    parity_gate.add_parsers(sub)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        try:
            parse_policy(args.policy)
        except ValueError as e:
            ap.error(str(e))
    if args.cmd == "run" and "java" in args.backends and not args.megamek_dir:
        ap.error("--megamek-dir is required for the java backend")
    return args.fn(args)


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=4, base_gb=2, per_worker_gb=0.3)
    sys.exit(main())
