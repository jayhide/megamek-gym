"""Disarmed in-sight standoffs: who keeps the distance, and does closing for a kick end them.

Eval-only instrument for D-001 (``docs/experiments/2026-12-15-urbie-disarmed-standoff.md``). Plays
greedy sim games of a checkpoint, one env seed per game (``env.reset(seed=s)``, the per-seed scheme
of ``weapon_loss.py`` / ``mirror_draw_diagnosis.py``), to ``--cap`` rounds with the round feature
read against the checkpoint's own cap (``weapon_loss.round_feature``), and records per round:

* at the RL unit's decision: who moves first, both hexes, the RL unit's legal destinations' least
  distance to the enemy's current hex (``rl_min_d``) and whether one of its legal (hex, facing)
  pairs would let it kick the enemy where the enemy stands (``rl_kick_avail``; ``melee.can_kick``
  on a clone with the RL unit placed there, standing);
* at Princess's movement (a hook on ``Game._move_all_opponents``, which only reads): both hexes and
  her RL-bridge legal destinations' least distance to the RL unit's hex as it stands then
  (``opp_min_d``, ``Game._opponent_legal_moves``: every move the rules allow her, a superset of
  her own candidate paths) and the same kick test for her (``opp_kick_avail``);
* as the firing phase starts: distance, line of sight each way (``firing.unit_los``), each side's
  usable weapons (not destroyed / breached, ammunition left) and their longest long range, and
  whether each side could kick / punch the other there;
* after the round: weapon and physical damage dealt by each side.

Arms (``--arm``):

* ``base``: the checkpoint's policy, its own ``rl_physical`` (``none`` for every scoreboard run);
* ``rlphys``: the policy with ``rl_physical: princess`` (the RL unit declares Princess's own kick /
  punch choice; the baseline arm of the 2026-12-04 melee entry);
* ``close``: ``rlphys``, and on every **trigger** decision a scripted move instead of the policy's:
  a legal (hex, facing) from which the RL unit could kick the enemy where it stands if there is
  one (enemy straight ahead preferred), else the legal destination nearest the enemy, faced toward
  it. Trigger: round >= 10, either unit sees the other (``firing.unit_los`` as they stand at the
  decision), no usable weapon of either side reaches the current distance (long range < d), and
  no weapon or physical damage was dealt by either side in the previous round.

A scripted arm, not a design for a learned melee step: it asks whether closing for a kick is
available and whether it ends these games, against Princess as she reacts.

Usage:
    python tools/analysis/disarmed_standoff.py run --checkpoint runs/<run>/checkpoints/latest.pt \\
        --arm base --num-games 1000 --seed-base 1 --cap 160 --out rec.json.gz
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import megamek_gym.sim.env as sim_env  # noqa: E402
import megamek_gym.sim.firing as firing  # noqa: E402
from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402
from megamek_gym.sim.melee import can_kick, can_punch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from weapon_loss import _usable, read_json, round_feature, write_json  # noqa: E402,F401

ARMS = ("base", "rlphys", "close")
TRIGGER_MIN_ROUND = 10


# ---------------------------------------------------------------------------
# Rules facts on hypothetical placements
# ---------------------------------------------------------------------------

def reach(unit, units_weapons_ok: list[int]) -> int:
    """Longest long range among the unit's usable weapons (0: none usable)."""
    return max((unit.template.weapons[i].long_range for i in units_weapons_ok), default=0)


def kick_placements(game: Game, mover_is_rl: bool, keys) -> tuple[int, bool, list]:
    """(least distance from the mover's destinations to the other unit's hex, any kick-legal
    placement, the kick-legal (x, y, facing) keys) for the destinations ``keys`` ((x, y, facing)
    triples). Placement tested on a clone, the mover standing; the live game is not touched."""
    rl, opp = game.rl_unit, game.opp_units[0]
    tx, ty = (opp.x, opp.y) if mover_is_rl else (rl.x, rl.y)
    dmin = min((game.board.hex_distance(x, y, tx, ty) for x, y, _ in keys), default=99)
    if dmin > 1:
        return dmin, False, []
    c = game.clone(0)
    mover = c.rl_unit if mover_is_rl else c.opp_units[0]
    target = c.opp_units[0] if mover_is_rl else c.rl_unit
    mover.prone = False
    legal = []
    for x, y, f in keys:
        if game.board.hex_distance(x, y, tx, ty) != 1:
            continue
        mover.x, mover.y, mover.facing = x, y, f
        if can_kick(mover, target, c.board):
            legal.append((x, y, f))
    return dmin, bool(legal), legal


def physical_legal(a, b, board) -> bool:
    return bool(can_kick(a, b, board) or can_punch(a, b, 0, board) or can_punch(a, b, 1, board))


def round_damage(entry: dict, rl_id: int) -> list[int]:
    """[RL, opponent] weapon + physical damage dealt in a round-log entry."""
    fires = [entry.get("rl_firing") or {}, ((entry.get("opp_firings") or [None])[0]) or {}]
    dmg = [int(f.get("total_damage", 0) or 0) for f in fires]
    for p in entry.get("physical_results") or []:
        dmg[0 if p.get("attacker") == rl_id else 1] += p.get("damage", 0) or 0
    return dmg


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------

class Recorder:
    def __init__(self):
        self.game: Game | None = None
        self.rounds: dict[int, dict] = {}

    def rec(self, r: int) -> dict:
        return self.rounds.setdefault(r, {"r": r})

    def opp_moves(self, game: Game, rl_has_moved: bool) -> None:
        if game is not self.game:
            return
        rl, opp = game.rl_unit, game.opp_units[0]
        if opp.destroyed or rl.x < 0 or opp.x < 0:
            return
        r = self.rec(game.round)
        r["opp_from"] = [opp.x, opp.y]
        r["rl_at_opp_move"] = [rl.x, rl.y]
        if opp.immobile:
            r["opp_min_d"], r["opp_kick_avail"] = game.board.hex_distance(opp.x, opp.y, rl.x, rl.y), False
            return
        keys = {(m["dest_x"], m["dest_y"], m["facing"]) for m in game._opponent_legal_moves(opp, rl_has_moved)}
        keys.add((opp.x, opp.y, opp.facing))
        dmin, kick, _ = kick_placements(game, False, keys)
        r["opp_min_d"], r["opp_kick_avail"] = dmin, kick

    def firing_starts(self, game: Game) -> None:
        if game is not self.game:
            return
        rl, opp = game.rl_unit, game.opp_units[0]
        if rl.x < 0 or opp.x < 0:
            return
        r = self.rec(game.round)
        ok = [_usable(rl), _usable(opp)]
        r.update({
            "d": game.board.hex_distance(rl.x, rl.y, opp.x, opp.y),
            "sees": [bool(firing.unit_los(rl, opp, game.board, game.los_table)[0]),
                     bool(firing.unit_los(opp, rl, game.board, game.los_table)[0])],
            "pos": [[rl.x, rl.y, rl.facing], [opp.x, opp.y, opp.facing]],
            "prone": [bool(rl.prone), bool(opp.prone)],
            "ok": ok, "reach": [reach(rl, ok[0]), reach(opp, ok[1])],
            "phys_legal": [physical_legal(rl, opp, game.board), physical_legal(opp, rl, game.board)],
        })
        # distance each mover left between itself and the other unit as that unit stood when it moved
        b = game.board
        if "opp_at_rl_move" in r:
            ex, ey = r["opp_at_rl_move"] if r.get("rl_first") else (opp.x, opp.y)
            r["rl_end_d"] = b.hex_distance(rl.x, rl.y, ex, ey)
        if "rl_at_opp_move" in r:
            r["opp_end_d"] = b.hex_distance(opp.x, opp.y, *r["rl_at_opp_move"])


@contextlib.contextmanager
def hooks(rec: Recorder):
    saved = []

    def patch(obj, name, new):
        saved.append((obj, name, vars(obj).get(name), name in vars(obj)))
        setattr(obj, name, new)

    orig_move = Game._move_all_opponents
    orig_fire = Game._resolve_firing

    def move_all(self, rl_has_moved):
        rec.opp_moves(self, rl_has_moved)
        return orig_move(self, rl_has_moved)

    def resolve_firing(self):
        rec.firing_starts(self)
        return orig_fire(self)

    patch(Game, "_move_all_opponents", move_all)
    patch(Game, "_resolve_firing", resolve_firing)
    try:
        yield
    finally:
        for obj, name, val, own in reversed(saved):
            if own:
                setattr(obj, name, val)
            else:
                delattr(obj, name)


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def triggered(game: Game) -> bool:
    """The ``close`` arm's trigger on the state at the RL unit's decision."""
    rl, opp = game.rl_unit, game.opp_units[0]
    if game.round < TRIGGER_MIN_ROUND or rl.x < 0 or opp.x < 0 or opp.destroyed:
        return False
    if not (firing.unit_los(rl, opp, game.board, game.los_table)[0]
            or firing.unit_los(opp, rl, game.board, game.los_table)[0]):
        return False
    d = game.board.hex_distance(rl.x, rl.y, opp.x, opp.y)
    if reach(rl, _usable(rl)) >= d or reach(opp, _usable(opp)) >= d:
        return False
    prev = next((e for e in reversed(game.round_log) if e["round"] == game.round - 1), None)
    return prev is None or sum(round_damage(prev, rl.entity_id)) == 0


def close_action(game: Game, keys, width: int) -> np.ndarray:
    """The ``close`` arm's move: a kick-legal placement (enemy straight ahead first), else the
    destination nearest the enemy faced toward it; ties to the lowest (y, x, facing)."""
    opp = game.opp_units[0]
    b = game.board
    _, _, legal = kick_placements(game, True, keys)
    if legal:
        x, y, f = min(legal, key=lambda k: (b.hex_bearing(k[0], k[1], opp.x, opp.y) != k[2], k[1], k[0], k[2]))
    else:
        def score(k):
            x, y, f = k
            d = b.hex_distance(x, y, opp.x, opp.y)
            ahead = d == 0 or b.hex_bearing(x, y, opp.x, opp.y) == f
            return (d, not ahead, y, x, f)
        x, y, f = min(keys, key=score)
    return np.array([y * width + x, f], dtype=np.int64)


def run(checkpoint: str, seeds: list[int], arm: str, cap: int | None = None,
        instrument: bool = True) -> tuple[MegaMekConfig, list[dict]]:
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r}: one of {ARMS}")
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint))
    own_cap = cfg.max_game_rounds
    if cap is not None:
        cfg.max_game_rounds = cap
    if arm in ("rlphys", "close"):
        cfg.rl_physical = "princess"
    cfg.env_index = 0
    env = sim_env.MegaMekSimEnv(config=cfg)
    if env._jump_mode != "heuristic":
        raise ValueError("the close arm's action layout assumes jump_mode heuristic")
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(checkpoint, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    games = []
    rec = Recorder()
    ctx = hooks(rec) if instrument else contextlib.nullcontext()
    with round_feature("train", own_cap), ctx:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            game = env._game
            rec.game, rec.rounds = game, {}
            done, n_scripted = False, 0
            while not done:
                keys = list(env._hex_move_lookup.keys())
                action = None
                if instrument:
                    r = rec.rec(game.round)
                    rl, opp = game.rl_unit, game.opp_units[0]
                    r["rl_first"] = bool(game.rl_moves_first)
                    r["rl_from"] = [rl.x, rl.y]
                    r["opp_at_rl_move"] = [opp.x, opp.y]
                    dmin, kick, _ = kick_placements(game, True, keys)
                    r["rl_min_d"], r["rl_kick_avail"] = dmin, kick
                    if arm == "close" and triggered(game):
                        action = close_action(game, keys, env.board_width)
                        r["scripted"] = True
                        n_scripted += 1
                if action is None:
                    action = select_action_greedy(agent, obs, info["action_mask"], device)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
            outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
            rl_id = game.rl_unit.entity_id
            for e in game.round_log:
                if e["round"] in rec.rounds:
                    rec.rounds[e["round"]]["dmg"] = round_damage(e, rl_id)
                    rec.rounds[e["round"]]["phys_dmg"] = [0, 0]
                    for p in e.get("physical_results") or []:
                        rec.rounds[e["round"]]["phys_dmg"][0 if p.get("attacker") == rl_id else 1] += \
                            p.get("damage", 0) or 0
            games.append({"seed": seed, "outcome": outcome, "rounds": len(game.round_log),
                          "scripted": n_scripted,
                          "series": [rec.rounds[r] for r in sorted(rec.rounds)]})
    env.close()
    return cfg, games


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def outcome_at(g: dict, cap: int) -> str:
    """``weapon_loss.outcome_at``: the outcome under a cap of ``cap`` rounds (``CAP``: drawn at it)."""
    if g["rounds"] > cap or (g["outcome"] == "DRAW" and g["rounds"] >= cap):
        return "CAP"
    return g["outcome"]


def quiet(r: dict) -> bool:
    """No damage dealt, and no usable weapon of either side reaches the fire-time distance."""
    return ("d" in r and r.get("dmg", [0, 0]) == [0, 0]
            and r["reach"][0] < r["d"] and r["reach"][1] < r["d"])


def standoff_stretch(g: dict, cap: int) -> list[dict] | None:
    """The rounds of the disarmed in-sight standoff the game is in at round ``cap``, or None:
    drawn at ``cap``, round ``cap`` quiet and in sight (either way), no damage in rounds
    cap-9..cap; the stretch is the maximal run of quiet rounds ending at ``cap``."""
    if outcome_at(g, cap) != "CAP":
        return None
    by_r = {r["r"]: r for r in g["series"]}
    last = by_r.get(cap)
    if last is None or not quiet(last) or not any(last["sees"]):
        return None
    if any(by_r.get(k, {}).get("dmg", [0, 0]) != [0, 0] for k in range(cap - 9, cap + 1)):
        return None
    out = []
    k = cap
    while k in by_r and quiet(by_r[k]):
        out.append(by_r[k])
        k -= 1
    return out[::-1]


def spacing(stretch: list[dict]) -> dict:
    """Who keeps the distance over a stretch: per side, rounds it could end its move adjacent to
    the other unit (as that unit stood when it moved) and rounds it did."""
    c = {"rounds": 0, "rl_could": 0, "rl_did": 0, "opp_could": 0, "opp_did": 0,
         "rl_kick_avail": 0, "rl2_kick_avail": 0, "rl2_rounds": 0, "adj_fire": 0, "d": []}
    for r in stretch:
        if "rl_min_d" not in r or "pos" not in r:
            continue
        c["rounds"] += 1
        c["d"].append(r["d"])
        c["adj_fire"] += r["d"] == 1
        if r["rl_min_d"] <= 1:
            c["rl_could"] += 1
            c["rl_did"] += r["rl_end_d"] <= 1
        c["rl_kick_avail"] += bool(r["rl_kick_avail"])
        if not r["rl_first"]:
            c["rl2_rounds"] += 1
            c["rl2_kick_avail"] += bool(r["rl_kick_avail"])
        if "opp_min_d" in r and r["opp_min_d"] <= 1:
            c["opp_could"] += 1
            c["opp_did"] += r["opp_end_d"] <= 1
    return c


def report(cells: dict[str, dict[str, list[str]]], caps=(40, 160)) -> dict:
    """``cells``: cell -> arm -> record paths (one per training seed, same env seeds in each arm).
    Returns per cell and cap: the population (base-arm standoff games), their spacing counts and
    what the other arms make of the same seeds; plus whole-cell W / L / D per arm and cap."""
    out = {}
    for cell, arms in cells.items():
        data = {arm: [read_json(p) for p in paths] for arm, paths in arms.items()}
        res = {"whole": {}, "pop": {}}
        for arm, recs in data.items():
            for cap in caps:
                n = Counter(outcome_at(g, cap) for rec in recs for g in rec["games"])
                res["whole"].setdefault(arm, {})[cap] = dict(n)
        for cap in caps:
            pop, sp = [], Counter()
            ds = []
            for i, rec in enumerate(data["base"]):
                for g in rec["games"]:
                    st = standoff_stretch(g, cap)
                    if st is None:
                        continue
                    pop.append((i, g["seed"], st[0]["r"], len(st)))
                    s = spacing(st)
                    ds += s.pop("d")
                    sp.update(s)
            other = {}
            for arm, recs in data.items():
                if arm == "base":
                    continue
                idx = [{g["seed"]: g for g in rec["games"]} for rec in recs]
                oc, lc, phys = Counter(), Counter(), 0
                for i, seed, _, _ in pop:
                    g = idx[i][seed]
                    oc[outcome_at(g, 40)] += 1
                    lc[outcome_at(g, 160)] += 1
                    phys += any(r.get("phys_dmg", [0, 0])[0] > 0 for r in g["series"])
                other[arm] = {"by40": dict(oc), "by160": dict(lc), "rl_phys_landed": phys}
            res["pop"][cap] = {"n": len(pop), "games": pop, "spacing": dict(sp),
                               "d_hist": dict(sorted(Counter(ds).items())),
                               "onset_median": (sorted(p[2] for p in pop)[len(pop) // 2] if pop else None),
                               "arms": other}
        out[cell] = res
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--arm", choices=ARMS, default="base")
    r.add_argument("--num-games", type=int, default=100)
    r.add_argument("--seed-base", type=int, default=1)
    r.add_argument("--cap", type=int, default=None)
    r.add_argument("--no-instrument", action="store_true",
                   help="play without hooks or records (gate: the games must be the same)")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("specs", nargs="+", help="CELL:ARM=path (several paths per cell and arm: one per training seed)")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "report":
        cells: dict = {}
        for spec in a.specs:
            key, path = spec.split("=", 1)
            cell, arm = key.split(":")
            cells.setdefault(cell, {}).setdefault(arm, []).append(path)
        res = report(cells)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        return
    seeds = list(range(a.seed_base, a.seed_base + a.num_games))
    cfg, games = run(a.checkpoint, seeds, a.arm, a.cap, instrument=not a.no_instrument)
    write_json(a.out, {"checkpoint": a.checkpoint, "arm": a.arm, "cap": cfg.max_game_rounds,
                       "seeds": seeds, "games": games})


if __name__ == "__main__":
    main()
