"""Decision-time state against Java: what the RL side is shown when it is asked to move.

A dual-bot Java game (both units driven over the bridge, nobody fires) is
replayed move for move through ``Game.reset()`` / ``Game.step()``: Java's
initiative order per round, the opponent's Java move through the sim's
opponent mover, the RL unit's Java move as the step's action.  Every
observation the sim hands out is then compared with the observation Java gave
the same unit in the same round.

Java asks a bot on its own movement turn (``RLBotClient.calculateMoveTurn``),
so in a round the unit moves second the observation shows the enemy after its
move: new hex and facing, ``mp_used`` / ``delta_distance`` of that move, and
legal moves and per-move line of sight worked out around it.  The sim must
hand out the same thing (``Game._open_round``).

``delta_distance`` of a unit that has moved is compared exactly: Java's
``MovePath.getHexesMoved()`` (hex steps since the last forward / backward gear
change), which the sim's ``Unit.moved_hexes`` and every legal move's
``hexes_moved`` port (``movement.java_step_distances``). Decisions in which the
enemy's path was longer than its displacement are counted in ``path_longer``,
and those in which that changes the target movement modifier in
``tmm_longer`` (the to-hit number Java's firing uses; before the port the sim
used the displacement there). Every Java legal move's (hex, facing, MP, jump,
hexes moved) must be one of the sim's.

One thing is deliberately not compared with Java's value here:

* Java's per-move ``has_los`` where it is true, the sim's ``LosTable`` false
  and the line is divided (bearing an odd multiple of 30 degrees, the hex line
  runs between two hexes): Woodland (8,7) / (14,7) and (2,15) / (4,12) are
  the two pairs seen (docs/TODO.md T-079, "LOS pair Woodland (8,7) → (14,7)").  Which
  pairs a trace reaches depends on its initiative rolls (the collectors run
  unseeded), so the exception is the class, not a list; every accepted pair
  is recorded in ``known_los_pairs``.  Every other per-move ``has_los`` must
  equal Java's, and the sim's is also checked to be its LOS table read
  against the enemy hex Java shows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.sim.firing import target_movement_modifier
from megamek_gym.sim.game import Game

# The two pairs seen so far of the accepted class (module docstring)
SEEN_LOS_PAIRS = {("Map Set 6/16x17 Woodland", frozenset({(8, 7), (14, 7)})),
                  ("Map Set 6/16x17 Woodland", frozenset({(2, 15), (4, 12)}))}


def _divided(x1: int, y1: int, x2: int, y2: int) -> bool:
    from megamek_gym.sim.los import _degree
    return _degree(x1, y1, x2, y2) % 60 == 30

UNIT_FIELDS = ("x", "y", "facing", "prone", "heat", "mp_walk", "mp_run", "mp_jump",
               "mp_used", "delta_distance", "destroyed")


@dataclass
class DecisionResult:
    decisions: int = 0
    second: int = 0                 # decisions taken as the second mover
    second_enemy_moved: int = 0     # ... in which the enemy had left its hex of the round before
    moves_compared: int = 0
    los_compared: int = 0
    java_los_compared: int = 0      # per-move has_los compared with Java's
    known_los_pairs: set = field(default_factory=set)   # accepted divided-line pairs (board, {dest, enemy})
    path_longer: int = 0            # enemy moves whose path is longer than the displacement
    tmm_longer: int = 0             # ... in which the target movement modifier differs from the displacement's
    hexes_compared: int = 0         # legal moves whose hexes moved were compared with Java's
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"{self.decisions} decisions, {self.second} as second mover "
                f"({self.second_enemy_moved} with the enemy moved), "
                f"{self.moves_compared} legal moves, {self.los_compared} per-hex LOS values "
                f"({self.java_los_compared} against Java's, {len(self.known_los_pairs)} divided-line pairs "
                f"accepted), "
                f"{self.path_longer} enemy paths longer than the displacement "
                f"({self.tmm_longer} with another target movement modifier), "
                f"{self.hexes_compared} legal moves' hexes moved, "
                f"{len(self.errors)} errors")


def _name(u: dict) -> str:
    return f"{u['chassis']} {u['model']}"


def _key(m: dict) -> tuple:
    return (m["dest_x"], m["dest_y"], m["facing"])


def _pick(sim_moves: list[dict], java_move: dict) -> int | None:
    """Index of the sim move that is Java's: same hex, facing and movement
    mode, then the same MP, else the cheapest."""
    jump = bool(java_move.get("jumping"))
    cands = [i for i, m in enumerate(sim_moves)
             if _key(m) == _key(java_move) and bool(m.get("is_jump")) == jump]
    if not cands:
        return None
    same = [i for i in cands if sim_moves[i]["mp_used"] == java_move["mp_used"]]
    return same[0] if same else min(cands, key=lambda i: sim_moves[i]["mp_used"])


def java_rounds(trace) -> dict[int, list]:
    """{round: [(owner, observation, chosen Java move), ...] in turn order}."""
    rounds: dict[int, list] = {}
    for st in trace.steps:
        o = st.raw_obs
        if o.get("terminated") or o.get("truncated") or not o.get("legal_moves"):
            continue
        owner = next(u["owner"] for u in o["units"] if u["id"] == o["active_entity_id"])
        rounds.setdefault(o["round"], []).append((owner, o, o["legal_moves"][st.action_taken]))
    return rounds


def replay_decisions(trace, board, rl_owner: int | None = None,
                     board_name: str | None = None) -> DecisionResult:
    """Replay ``trace`` through the sim's round loop with ``rl_owner`` as the RL
    side (default: the unit on the config's RL start hex) and compare every
    decision-time observation with Java's."""
    res = DecisionResult()
    if board_name is None:
        board_name = getattr(getattr(trace, "config", None), "board", None)
    rounds = java_rounds(trace)
    first_obs = rounds[min(rounds)][0][1]
    if rl_owner is None:
        rl_owner = trace.rl_owner_id
    java_units = {u["owner"]: u for u in first_obs["units"]}
    opp_owner = next(o for o in java_units if o != rl_owner)
    for rnd, steps in rounds.items():
        if sorted(s[0] for s in steps) != sorted(java_units):
            res.errors.append(f"round {rnd}: Java gave movement turns to owners "
                              f"{[s[0] for s in steps]} (a second turn after a fall is not replayed)")
            return res
        flags = [s[1]["rl_moves_first"] for s in steps]
        if flags != [True, False]:
            res.errors.append(f"round {rnd}: Java rl_moves_first in turn order is {flags}")

    game = Game(rl_unit_name=_name(java_units[rl_owner]),
                opponent_unit_names=[_name(java_units[opp_owner])],
                rl_start=(java_units[rl_owner]["x"], java_units[rl_owner]["y"]),
                opp_starts=[(java_units[opp_owner]["x"], java_units[opp_owner]["y"])],
                max_rounds=max(rounds), board=board)
    stop = {"hit": False}

    def roll_initiative():
        steps = rounds.get(game.round)
        if steps is None:           # past the Java game: nothing to compare
            stop["hit"] = True
            game.rl_moves_first = True
            return
        game.rl_moves_first = steps[0][0] == rl_owner
        game._last_initiative = {"rl_roll": 0, "opp_roll": 0}

    def select_opponent_move(opp, moves, rl_has_moved=False):
        steps = rounds[game.round]
        if rl_has_moved != (steps[0][0] == rl_owner):
            res.errors.append(f"round {game.round}: the sim moves the opponent "
                              f"{'after' if rl_has_moved else 'before'} the RL unit, Java the reverse")
        java_move = next(s[2] for s in steps if s[0] == opp_owner)
        idx = _pick(moves, java_move)
        if idx is None:
            res.errors.append(f"round {game.round}: Java's opponent move {_key(java_move)} "
                              f"is not a sim legal move")
            return 0
        return idx

    game._roll_initiative = roll_initiative
    game._select_opponent_move = select_opponent_move
    # Java's move comes from the RL bridge's list (a dual-bot game), not from
    # Princess's own candidate paths
    game.opponent_move_source = "legal"
    # both units fire through PrincessFireProxy in a dual-bot game, which never
    # aims (Game.opponent_aims); the firing is stubbed below, this keeps it
    # Java's if it is ever resolved here
    game.opponent_aims = False
    game._resolve_firing = lambda: ({}, [{}])
    game._resolve_physical = lambda opp_firing_results: []

    obs = game.reset()
    prev_enemy_hex = None
    while not stop["hit"] and not obs.get("terminated") and not obs.get("truncated"):
        rnd = game.round
        steps = rounds[rnd]
        jobs = next(s[1] for s in steps if s[0] == rl_owner)
        jmove = next(s[2] for s in steps if s[0] == rl_owner)
        where = f"round {rnd} ({'second' if steps[0][0] != rl_owner else 'first'} mover)"
        res.decisions += 1

        if obs["round"] != jobs["round"]:
            res.errors.append(f"{where}: round sim {obs['round']} java {jobs['round']}")
        if obs["rl_moves_first"] != jobs["rl_moves_first"]:
            res.errors.append(f"{where}: rl_moves_first sim {obs['rl_moves_first']} "
                              f"java {jobs['rl_moves_first']}")
        sim_units = {u["owner"]: u for u in obs["units"]}
        sim_owner = {rl_owner: 0, opp_owner: 1}
        for owner, ju in ((o, next(u for u in jobs["units"] if u["owner"] == o))
                          for o in (rl_owner, opp_owner)):
            su = sim_units[sim_owner[owner]]
            diff = {f: (su[f], ju[f]) for f in UNIT_FIELDS if su[f] != ju[f]}
            if owner == opp_owner and steps[0][0] != rl_owner:
                start = prev_enemy_hex or (java_units[opp_owner]["x"], java_units[opp_owner]["y"])
                disp = board.hex_distance(*start, ju["x"], ju["y"])
                if ju["delta_distance"] > disp:
                    res.path_longer += 1
                    jumped = steps[0][2].get("jumping", False)
                    res.tmm_longer += (target_movement_modifier(ju["delta_distance"], jumped)
                                       != target_movement_modifier(disp, jumped))
            if diff:
                who = "RL unit" if owner == rl_owner else "enemy"
                res.errors.append(f"{where}: {who} (sim, java) {diff}")
        je = next(u for u in jobs["units"] if u["owner"] == opp_owner)
        if steps[0][0] != rl_owner:
            res.second += 1
            res.second_enemy_moved += prev_enemy_hex is not None and (je["x"], je["y"]) != prev_enemy_hex
        if rnd > min(rounds):
            for f in ("prev_round_enemy_x", "prev_round_enemy_y", "prev_round_enemy_facing"):
                if list(obs[f]) != list(jobs[f]):
                    res.errors.append(f"{where}: {f} sim {obs[f]} java {jobs[f]}")

        sim_moves, java_moves = obs["legal_moves"], jobs["legal_moves"]
        sk, jk = {_key(m) for m in sim_moves}, {_key(m) for m in java_moves}
        res.moves_compared += len(jk)
        if sk != jk:
            res.errors.append(f"{where}: legal moves differ: sim only {sorted(sk - jk)[:6]} "
                              f"({len(sk - jk)}), java only {sorted(jk - sk)[:6]} ({len(jk - sk)})")
        sh = {_key(m) + (m["mp_used"], bool(m.get("is_jump")), m["hexes_moved"]) for m in sim_moves}
        jh = {_key(m) + (m["mp_used"], bool(m.get("jumping")), m["hexes_moved"]) for m in java_moves}
        res.hexes_compared += len(jh)
        # Both ways: on these traces the sim offers exactly Java's
        # (hex, facing, MP, jump, hexes moved) set (2026-11-25: 47,817 Java
        # moves compared over the four traces and both sides, no sim extra).
        if jh != sh:
            res.errors.append(f"{where}: legal moves (hex, facing, MP, jump, hexes moved) differ: "
                              f"Java only {sorted(jh - sh)[:6]} ({len(jh - sh)}), "
                              f"sim only {sorted(sh - jh)[:6]} ({len(sh - jh)})")
        s_los = {(m["dest_x"], m["dest_y"]): m["has_los"] for m in sim_moves}
        res.los_compared += len(s_los)
        bad = sorted(h for h, v in s_los.items()
                     if v != game.los_table.has_los(h[0], h[1], je["x"], je["y"]))
        if bad:
            res.errors.append(f"{where}: per-move has_los is not LOS to Java's enemy hex "
                              f"({je['x']},{je['y']}) at {bad[:6]} ({len(bad)} hexes)")
        j_los = {(m["dest_x"], m["dest_y"]): m["has_los"] for m in java_moves if "has_los" in m}
        los_diff = []
        for h, jv in j_los.items():
            if h not in s_los:
                continue
            res.java_los_compared += 1
            if bool(jv) == bool(s_los[h]):
                continue
            if jv and _divided(h[0], h[1], je["x"], je["y"]):
                res.known_los_pairs.add((board_name, frozenset({h, (je["x"], je["y"])})))
                continue
            los_diff.append((h, s_los[h], jv))
        if los_diff:
            res.errors.append(f"{where}: per-move has_los (dest, sim, java) differs from Java's with "
                              f"the enemy at ({je['x']},{je['y']}): {los_diff[:6]} ({len(los_diff)} hexes)")

        idx = _pick(sim_moves, jmove)
        if idx is None:
            res.errors.append(f"{where}: Java's RL move {_key(jmove)} is not a sim legal move")
            return res
        obs = game.step(idx)
        entry = next(e for e in game.round_log if e["round"] == rnd)
        end = entry["phase_snapshots"]["post_movement"][1]
        prev_enemy_hex = (end["x"], end["y"])
    return res
