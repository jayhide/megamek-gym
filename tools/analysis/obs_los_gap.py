"""How often the observation's line of sight / cover is not the rule's (record-only).

The sim's observation reads ``LosTable`` -- the table of standing meks on the hex surface:
``has_los_per_enemy`` and the two partial-cover fields per legal move (the CNN's LOS and cover
channels), ``has_los_current`` (base features) and the reach block's LOS planes (``reach.py``,
``los_block``).  The firing phase draws the line at the units as they stand (``firing.unit_los``:
prone one level lower, in water at the bottom, on a bridge deck) and gives partial cover by
``firing.target_has_partial_cover`` (adds the depth-1 water a standing mek stands in, none for a
prone target).  This tool plays seeded greedy games of a checkpoint (the seeding of
``mirror_draw_diagnosis.py`` / ``weapon_loss.py``) and at every RL decision compares, without
touching the game:

* per destination hex of the legal-move list: the table vs the rule for the RL unit at that hex
  in the state the move leaves it in (standing at ``hex_elevation``; at its own hex while prone:
  prone, the stay move) and the enemy as it stands now -- ``los`` (dest -> enemy), ``def_cover``
  (enemy -> dest), ``off_cover`` (dest -> enemy), and the cover pairs again only where the rule
  has a line (``def_cover_los`` / ``off_cover_los``);
* ``los_current``: the table vs ``unit_los`` on the current states;
* the reach block (configs with ``enemy_reach_channels``): channel 3 (LOS fraction) and channel 4
  (min range with LOS) per candidate hex with the rule's line (the enemy at each reachable hex
  standing at ``hex_elevation``, at its own hex as it is);
* whether the chosen destination is a differing hex, per feature;
* at fire: the table's line each way vs ``unit_los`` on the round log's ``post_movement`` states.

Cause of a differing pair, first match: enemy prone, self prone, water (a unit below the surface),
deck (a unit on a bridge hex), building (a unit on a building hex: on its roof or inside), other.
At fire, a pair with a unit on a building hex is skipped and counted (``skipped_building``): the
round log's snapshots carry no elevation, so a unit inside and one on the roof cannot be told
apart there.

``run --obs-los-rule`` plays the games with ``obs_los_rule`` switched on and reads, instead of the
table, what the observation actually holds -- every legal move's ``has_los_per_enemy`` and two
cover fields, the per-destination LOS / cover channels of the observation vector, the
``has_los_current`` it was built from and the reach planes 3 / 4 of the vector -- against the rule
recomputed here (``rule_reading``: ``firing.unit_los`` for the RL unit as the game leaves it
when it plays each move on a clone with six-dice -- every roll that can pass passes, the move as
planned; no posture rule restated here; a move that does not end on its destination, a get-up
that cannot succeed, is skipped and counted -- and the enemy as it stands; reach pairs with the
enemy standing at each reachable hex, as it is at its own).  Every count should be 0.
``report`` prints the switch-on records in their own table.

Usage:
    python tools/analysis/obs_los_gap.py run --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 200 --seed-base 1 --out rec/<run>.json.gz [--obs-los-rule]
    python tools/analysis/obs_los_gap.py report rec/*.json.gz        # tables by board / unit
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.sim import firing  # noqa: E402
from megamek_gym.sim.elevation import hex_elevation, move_end_elevation, unit_elevation  # noqa: E402
from megamek_gym.sim.los import _degree, los_in_building  # noqa: E402
from megamek_gym.sim.obs_los import hex_representatives  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402
from megamek_gym.sim.reach import enemy_reachable_hexes  # noqa: E402

CAUSES = ("enemy prone", "self prone", "water", "deck", "building", "divided line", "other")
DEST_FEATURES = ("los", "def_cover", "off_cover", "def_cover_los", "off_cover_los", "def_line", "off_line")
REACH_FEATURES = ("reach_frac", "reach_dmin")


def _ghost(x: int, y: int, prone: bool, elevation: int):
    """A unit as ``firing.unit_los`` / ``target_has_partial_cover`` read it."""
    return SimpleNamespace(x=x, y=y, prone=prone, elevation=elevation, elevation_at=(x, y))


def cause(a, b, board) -> str:
    """First-match cause of a table / rule difference between the RL-side unit *a* and the
    enemy *b* (``CAUSES``)."""
    if b.prone:
        return "enemy prone"
    if a.prone:
        return "self prone"
    if unit_elevation(a, board) < 0 or unit_elevation(b, board) < 0:
        return "water"
    if board._bridge_cf[a.x][a.y] > 0 or board._bridge_cf[b.x][b.y] > 0:
        return "deck"
    if board.has_building(a.x, a.y) or board.has_building(b.x, b.y):
        return "building"
    if _degree(a.x, a.y, b.x, b.y) % 60 == 30:
        # the rule takes one side's woods and cover (Java's losDivided), the
        # legacy table either side's cover (obs_divided_java off)
        return "divided line"
    return "other"


def _worst(causes) -> str | None:
    cs = set(causes)
    return next((c for c in CAUSES if c in cs), None)


def self_at(game, x: int, y: int, move: dict | None = None):
    """The RL unit at destination hex (x, y) in the state a move there leaves it in: prone on
    the stay of a prone unit; elevation ``move_end_elevation`` of *move* (a move from inside a
    building ends at its steps' elevation, a stay / turn / get-up keeps the unit's own) -- without
    *move*, the unit's own in its hex, else where a move puts a mek there (``hex_elevation``)."""
    rl = game.rl_unit
    if (x, y) == (rl.x, rl.y) and rl.prone:
        return _ghost(x, y, True, unit_elevation(rl, game.board))     # the stay move
    if move is not None:
        return _ghost(x, y, False, move_end_elevation(rl, game.board, move))
    if (x, y) == (rl.x, rl.y):
        return _ghost(x, y, False, unit_elevation(rl, game.board))
    return _ghost(x, y, False, hex_elevation(game.board, x, y))


def decision_reading(game, chosen: tuple[int, int], reach_on: bool) -> dict | None:
    """One RL decision: differing destination hexes per feature with their causes, the chosen
    destination's verdict per feature, ``los_current`` and the reach planes."""
    board, table = game.board, game.obs_los_table
    live = [o for o in game.opp_units if not o.destroyed and o.deployed]
    if not live or game.rl_unit.x < 0:
        return None
    e = live[0]
    dests = sorted({(m["dest_x"], m["dest_y"]) for m in game._cached_rl_moves})
    reps = hex_representatives(game._cached_rl_moves, game.rl_unit.walk_mp)
    diff = {f: defaultdict(int) for f in DEST_FEATURES}
    chosen_c = {}
    for (x, y) in dests:
        s = self_at(game, x, y, reps[(x, y)])
        los_rule = firing.unit_los(s, e, board, table)[0]
        obs = {"los": table.has_los(x, y, e.x, e.y),
               "def_cover": table.has_partial_cover(e.x, e.y, x, y),
               "off_cover": table.has_partial_cover(x, y, e.x, e.y)}
        obs["def_line"], obs["off_line"] = obs["def_cover"], obs["off_cover"]
        rule = {"los": los_rule,
                "def_cover": firing.target_has_partial_cover(e, s, board, table),
                "off_cover": firing.target_has_partial_cover(s, e, board, table),
                # the line's cover alone (the +1 to hit; no depth-1 water cover)
                "def_line": firing.unit_los(e, s, board, table)[2],
                "off_line": firing.unit_los(s, e, board, table)[2]}
        bad = {f for f in obs if bool(obs[f]) != bool(rule[f])}
        if los_rule:
            bad |= {f + "_los" for f in ("def_cover", "off_cover") if f in bad}
        if bad:
            c = cause(s, e, board)
            for f in bad:
                diff[f][c] += 1
                if (x, y) == chosen:
                    chosen_c[f] = c
    rl = game.rl_unit
    cur = None
    if bool(table.has_los(rl.x, rl.y, e.x, e.y)) != bool(firing.unit_los(rl, e, board, table)[0]):
        cur = cause(rl, e, board)
    rec = {"r": game.round, "n_dest": len(dests),
           "diff": {f: dict(v) for f, v in diff.items() if v}, "chosen": chosen_c, "cur": cur}
    if reach_on:
        rec.update(reach_reading(game, dests, e, chosen, reps))
    return rec


def reach_reading(game, dests, e, chosen, reps=None) -> dict:
    """Reach channels 3 / 4 (LOS fraction, min range with LOS) per candidate hex: the table's
    (``reach.compute_reach``) vs the rule's line, enemy standing at each reachable hex."""
    board, table = game.board, game.obs_los_table
    enemy = sorted(enemy_reachable_hexes(game))
    W = board.width
    egh = []
    for (x, y) in enemy:
        if (x, y) == (e.x, e.y):
            egh.append(e)
        else:
            egh.append(_ghost(x, y, False, hex_elevation(board, x, y)))
    # the rule's height: each unit's top as the firing phase draws it (``firing.unit_top``;
    # on a building hex since the buildings port B4 at its own elevation, was the surface + 1)
    e_h = [firing.unit_top(g, board)[0] for g in egh]
    e_std = [h == board.elevation(g.x, g.y) + 1 for g, h in zip(egh, e_h)]
    # both tops inside a building: Java's line through it (firing.unit_los_full), not the table
    e_in = [los_in_building(board, g.x, g.y, h - board.elevation(g.x, g.y)) for g, h in zip(egh, e_h)]
    c_idx = np.array([y * W + x for x, y in dests], dtype=np.int64)
    e_idx = np.array([y * W + x for x, y in enemy], dtype=np.int64)
    L = table.los_block(c_idx, e_idx)
    dist = np.array([[board.hex_distance(cx, cy, ex, ey) for ex, ey in enemy] for cx, cy in dests])
    out = {"n_cand": len(dests), "reach_diff": {}, "reach_chosen": {}}
    diff = {f: defaultdict(int) for f in REACH_FEATURES}
    for i, (cx, cy) in enumerate(dests):
        s = self_at(game, cx, cy, reps.get((cx, cy)) if reps else None)
        s_h = firing.unit_top(s, board)[0]
        s_std = s_h == board.elevation(cx, cy) + 1
        s_in = los_in_building(board, cx, cy, s_h - board.elevation(cx, cy))
        rule = L[i].copy()
        causes = []
        for j, g in enumerate(egh):
            if s_std and e_std[j] and not (s_in and e_in[j]):
                continue      # both on the hex surface: the rule reads the table
            v = bool(firing.unit_los(s, g, board, table)[0])
            if v != rule[j]:
                rule[j] = v
                causes.append(cause(s, g, board))
        if not causes:
            continue
        valid = dist[i] != 0
        if not valid.any():
            valid[:] = True

        def planes(los):
            lv = los & valid
            n = lv.sum()
            return n / valid.sum(), (dist[i][lv].min() if n else 0)
        (f0, d0), (f1, d1) = planes(L[i]), planes(rule)
        c = _worst(causes)
        for f, bad in (("reach_frac", f0 != f1), ("reach_dmin", d0 != d1)):
            if bad:
                diff[f][c] += 1
                if (cx, cy) == chosen:
                    out["reach_chosen"][f] = c
    out["reach_diff"] = {f: dict(v) for f, v in diff.items() if v}
    return out


RULE_FEATURES = ("move_los", "move_def", "move_off", "ch_los", "ch_def", "ch_off", "los_current",
                 "reach_frac", "reach_dmin")


class SixDice:
    """Every die a 6: a roll that can pass passes (the move as planned)."""

    def randint(self, a, b):
        return b

    def random(self):
        return 0.999999

    def choice(self, seq):
        return seq[0]


def played_self(game, i: int):
    """The RL unit after it plays legal move *i* on a clone of *game* with six-dice
    (``run --obs-los-rule``'s truth: the game's own execution, not a posture rule); None when
    the move does not end on its destination (a get-up that cannot succeed, to another hex)."""
    move = game._cached_rl_moves[i]
    c = game.clone(seed=1)
    c.rng = SixDice()
    e = c.opp_unit
    c._execute_move(c.rl_unit, c._cached_rl_moves, i, enemy_xy=(e.x, e.y))
    u = c.rl_unit
    if u.destroyed or (u.x, u.y) != (move["dest_x"], move["dest_y"]):
        return None
    return u


def encoder_representatives(moves: list[dict], walk_mp: int) -> dict[tuple[int, int], int]:
    """Per hex the position in *moves* of the move the per-destination channels read, from the
    encoder's grouping (``observation._group_moves_by_destination``: of the hex's lowest-MP
    group, its first facing option), not ``obs_los.hex_representatives``."""
    from megamek_gym.observation import _group_moves_by_destination
    groups, _ = _group_moves_by_destination(moves, walk_mp)
    best: dict[tuple[int, int], dict] = {}
    for g in groups:
        k = (g["dest_x"], g["dest_y"])
        if k not in best or g["mp_used"] < best[k]["mp_used"]:
            best[k] = g
    pos = {m["index"]: i for i, m in enumerate(moves)}
    return {k: pos[next(iter(g["facing_options"].values()))] for k, g in best.items()}


def rule_reading(env, game, vec: np.ndarray, reach_on: bool) -> dict | None:
    """``run --obs-los-rule``: per feature, how many values of the observation (move dicts, the
    observation vector *vec*, ``has_los_current``) differ from the rule recomputed here on the
    played moves (``played_self``), and how many were compared; ``skipped``: moves (and
    representatives) that did not end on their destination."""
    from megamek_gym.observation import (OBS_SIZE, _ENEMY1_CH_BASE, reach_channel_base)
    from megamek_gym.sim.reach import DIST_SCALE
    board, table = game.board, game.obs_los_table
    live = [o for o in game.opp_units if not o.destroyed and o.deployed]
    if not live or game.rl_unit.x < 0 or not game._cached_rl_moves:
        return None
    e = live[0]
    W, H = board.width, board.height
    hw = W * H
    n = {f: 0 for f in RULE_FEATURES}
    bad = {f: 0 for f in RULE_FEATURES}
    # values where the standing table is not the rule: the states the check exercised
    tbl = {f: 0 for f in RULE_FEATURES}

    memo: dict[int, tuple | None] = {}

    def rule_of(i):
        if i not in memo:
            s = played_self(game, i)
            memo[i] = None if s is None else (
                bool(firing.unit_los(s, e, board, table)[0]),
                bool(firing.partial_cover_plus(e, s, board, table)),
                bool(firing.partial_cover_plus(s, e, board, table)), s)
        return memo[i]
    def table_of(x, y):
        return (table.has_los(x, y, e.x, e.y), table.has_partial_cover(e.x, e.y, x, y),
                table.has_partial_cover(x, y, e.x, e.y))
    skipped = 0
    for i, m in enumerate(game._cached_rl_moves):
        r = rule_of(i)
        if r is None:
            skipped += 1
            continue
        los, dfn, off, _ = r
        t = table_of(m["dest_x"], m["dest_y"])
        for f, obs, rule, tv in (("move_los", m["has_los_per_enemy"][0], los, t[0]),
                                 ("move_def", m["defensive_partial_cover_per_enemy"][0], dfn, t[1]),
                                 ("move_off", m["offensive_partial_cover_per_enemy"][0], off, t[2])):
            n[f] += 1
            bad[f] += int(bool(obs) != rule)
            tbl[f] += int(bool(tv) != rule)
    rule_by_hex = {}
    for (x, y), i in encoder_representatives(game._cached_rl_moves, game.rl_unit.walk_mp).items():
        r = rule_of(i)
        if r is None:
            skipped += 1
            continue
        los, dfn, off, s = rule_by_hex[(x, y)] = r
        idx = y * W + x
        t = table_of(x, y)
        for f, ch, rule, tv in (("ch_los", 2, los, t[0]), ("ch_def", 4, dfn, t[1]),
                                ("ch_off", 5, off, t[2])):
            n[f] += 1
            bad[f] += int(bool(vec[OBS_SIZE + (_ENEMY1_CH_BASE + ch) * hw + idx]) != rule)
            tbl[f] += int(bool(tv) != rule)
    rl = game.rl_unit
    cur = bool(firing.unit_los(rl, e, board, table)[0])
    n["los_current"] += 1
    bad["los_current"] += int(bool(env._last_raw_obs["has_los_current_per_enemy"][0]) != cur)
    tbl["los_current"] += int(bool(table.has_los(rl.x, rl.y, e.x, e.y)) != cur)
    if reach_on:
        cfg = env.config
        base = OBS_SIZE + reach_channel_base(cfg.jump_mode, cfg.princess_reply_channels) * hw
        enemy = sorted(enemy_reachable_hexes(game))
        egh = [e if (x, y) == (e.x, e.y) else _ghost(x, y, False, hex_elevation(board, x, y))
               for x, y in enemy]
        for (cx, cy), (_, _, _, s) in rule_by_hex.items():
            ds = np.array([board.hex_distance(cx, cy, g.x, g.y) for g in egh])
            los = np.array([bool(firing.unit_los(s, g, board, table)[0]) for g in egh])
            valid = ds != 0
            if not valid.any():
                valid[:] = True

            def planes(los):
                lv = los & valid
                return (np.float32(lv.sum() / valid.sum()),
                        np.float32((ds[lv].min() if lv.any() else 0) / DIST_SCALE))
            rule_p = planes(los)
            table_p = planes(np.array([table.has_los(cx, cy, g.x, g.y) for g in egh]))
            idx = cy * W + cx
            for k, (f, ch) in enumerate((("reach_frac", 3), ("reach_dmin", 4))):
                n[f] += 1
                bad[f] += int(vec[base + ch * hw + idx] != rule_p[k])
                tbl[f] += int(table_p[k] != rule_p[k])
    return {"r": game.round, "n": n, "bad": bad, "tbl": tbl, "skipped": skipped}


def fire_reading(game) -> dict | None:
    """The table's line each way vs ``unit_los`` on the states the weapons fire from."""
    if not game.round_log:
        return None
    entry = game.round_log[-1]
    snap = (entry.get("phase_snapshots") or {}).get("post_movement")
    if not snap or len(snap) < 2:
        return None
    a, b = (SimpleNamespace(x=u["x"], y=u["y"], prone=bool(u.get("prone"))) for u in snap[:2])
    if min(a.x, a.y, b.x, b.y) < 0:
        return None
    board, table = game.board, game.obs_los_table
    out = {"r": entry.get("round")}
    if board.has_building(a.x, a.y) or board.has_building(b.x, b.y):
        out["skipped_building"] = True      # no elevation in the snapshot (module docstring)
        return out
    for key, (s, t), (cs, ct) in (("rl_sees", (a, b), (a, b)), ("opp_sees", (b, a), (a, b))):
        if bool(table.has_los(s.x, s.y, t.x, t.y)) != bool(firing.unit_los(s, t, board, table)[0]):
            out[key] = cause(cs, ct, board)
    return out


def run(checkpoint: str, seeds: list[int], config_path: str | None = None,
        instrument: bool = True, obs_los_rule: bool = False) -> tuple[MegaMekConfig, list[dict]]:
    cfg = (MegaMekConfig.load(config_path) if config_path
           else MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint)))
    cfg.env_index = 0
    if obs_los_rule:
        cfg.obs_los_rule = True
    env = MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(checkpoint, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    reach_on = bool(getattr(cfg, "enemy_reach_channels", False))
    W = cfg.resolved_board_width
    games = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        game = env._game
        decisions, fires, actions = [], [], []
        done = False
        while not done:
            action = select_action_greedy(agent, obs, info["action_mask"], device)
            actions.append([int(a) for a in action])
            if instrument and obs_los_rule:
                d = rule_reading(env, game, obs, reach_on)
                if d is not None:
                    decisions.append(d)
            elif instrument:
                h = int(action[0])
                d = decision_reading(game, (h % W, h // W), reach_on)
                if d is not None:
                    decisions.append(d)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            if instrument and not obs_los_rule:
                f = fire_reading(game)
                if f is not None:
                    fires.append(f)
        games.append({"seed": seed, "outcome": OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"),
                      "rounds": len(game.round_log), "actions": actions,
                      "decisions": decisions, "fires": fires})
    env.close()
    return cfg, games


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def cell_of(checkpoint: str) -> tuple[str, str, str]:
    """(unit, board, seed) from ``runs/cnn-mir-<unit>-<board>-<suffix>__<seed>__.../...``."""
    run_dir = Path(checkpoint).parent.parent.name
    stem, seed = run_dir.split("__")[:2]
    parts = stem.split("-")
    return parts[2], parts[3], seed


def aggregate(recs) -> dict:
    """Pooled counts over records (``run`` outputs): decisions, destination hexes, per-feature
    differing hexes / decisions with any / chosen, by cause; at-fire per direction."""
    A = {"decisions": 0, "dest": 0, "cand": 0, "fires": 0, "fires_skipped": 0, "games": 0,
         "hex": {f: defaultdict(int) for f in DEST_FEATURES + REACH_FEATURES},
         "any": {f: 0 for f in DEST_FEATURES + REACH_FEATURES},
         "chosen": {f: defaultdict(int) for f in DEST_FEATURES + REACH_FEATURES},
         "cur": defaultdict(int), "fire": {k: defaultdict(int) for k in ("rl_sees", "opp_sees", "either")}}
    for rec in recs:
        for g in rec["games"]:
            A["games"] += 1
            for d in g["decisions"]:
                A["decisions"] += 1
                A["dest"] += d["n_dest"]
                A["cand"] += d.get("n_cand", 0)
                for src in ("diff", "reach_diff"):
                    for f, cs in (d.get(src) or {}).items():
                        A["any"][f] += 1
                        for c, n in cs.items():
                            A["hex"][f][c] += n
                for src in ("chosen", "reach_chosen"):
                    for f, c in (d.get(src) or {}).items():
                        A["chosen"][f][c] += 1
                if d.get("cur"):
                    A["cur"][d["cur"]] += 1
            for f in g["fires"]:
                if f.get("skipped_building"):
                    A["fires_skipped"] += 1
                    continue
                A["fires"] += 1
                for k in ("rl_sees", "opp_sees"):
                    if f.get(k):
                        A["fire"][k][f[k]] += 1
                if f.get("rl_sees") or f.get("opp_sees"):
                    A["fire"]["either"][f.get("rl_sees") or f.get("opp_sees")] += 1
    return A


def _pct(n, d) -> str:
    return f"{100 * n / d:.2f}" if d else "—"


def _causes(cs: dict) -> str:
    return ", ".join(f"{c} {cs[c]}" for c in CAUSES if cs.get(c)) or "—"


def verdict(A: dict) -> str:
    """The entry's rule on the LOS features: chosen-destination ``los`` and at-fire (either way)."""
    if not A["decisions"] or not A["fires"]:
        return "—"
    ch = 100 * sum(A["chosen"]["los"].values()) / A["decisions"]
    fi = 100 * sum(A["fire"]["either"].values()) / A["fires"]
    if ch >= 3 or fi >= 3:
        return "worth an arm"
    if ch < 1 and fi < 1:
        return "no arm"
    return "between"


def rule_report(recs) -> str:
    """The ``run --obs-los-rule`` records: per board, values compared and values differing."""
    def zero():
        return {f: 0 for f in RULE_FEATURES}
    by_board = defaultdict(lambda: (zero(), zero(), zero(), [0, 0]))
    for r in recs:
        n, bad, tbl, gd = by_board[r["board"]]
        for g in r["games"]:
            gd[0] += 1
            for d in g["decisions"]:
                gd[1] += 1
                for f in RULE_FEATURES:
                    n[f] += d["n"][f]
                    bad[f] += d["bad"][f]
                    tbl[f] += d.get("tbl", {}).get(f, 0)
    out = ["## Observation vs the rule, `obs_los_rule` on (differing / compared; in brackets: values "
           "where the standing table is not the rule)\n",
           "| Board | games | decisions | " + " | ".join(f"`{f}`" for f in RULE_FEATURES) + " |",
           "|---|---|---|" + "---|" * len(RULE_FEATURES)]
    for b in sorted(by_board):
        n, bad, tbl, (games, decs) = by_board[b]
        out.append(f"| {b} | {games} | {decs} | " + " | ".join(
            f"{bad[f]} / {n[f]} ({tbl[f]})" if n[f] else "—" for f in RULE_FEATURES) + " |")
    return "\n".join(out) + "\n"


def report(paths: list[str]) -> str:
    recs = [json.loads(gzip.decompress(Path(p).read_bytes())) for p in paths]
    rule_recs = [r for r in recs if r.get("obs_los_rule")]
    recs = [r for r in recs if not r.get("obs_los_rule")]
    if rule_recs and not recs:
        return rule_report(rule_recs)
    if rule_recs:
        return report_table(recs) + "\n" + rule_report(rule_recs)
    return report_table(recs)


def report_table(recs) -> str:
    by_board, by_cell = defaultdict(list), defaultdict(list)
    for r in recs:
        u, b, _ = cell_of(r["checkpoint"])
        by_board[b].append(r)
        by_cell[(u, b)].append(r)
    out = ["## By board (pooled over units and seeds)\n",
           "| Board | games | decisions | dest hexes | `los` hex % | `los` chosen % | `los_current` % | "
           "`def_cover` hex % | `def_line` hex % | `def_cover_los` chosen % | `off_cover_los` chosen % | reach frac cand % | "
           "reach frac chosen % | fire either % (n) | verdict |",
           "|---|" + "---|" * 14]
    for b in sorted(by_board):
        A = aggregate(by_board[b])
        D = A["decisions"]
        out.append(f"| {b} | {A['games']} | {D} | {A['dest']} | {_pct(sum(A['hex']['los'].values()), A['dest'])} | "
                   f"{_pct(sum(A['chosen']['los'].values()), D)} | {_pct(sum(A['cur'].values()), D)} | "
                   f"{_pct(sum(A['hex']['def_cover'].values()), A['dest'])} | "
                   f"{_pct(sum(A['hex']['def_line'].values()), A['dest'])} | "
                   f"{_pct(sum(A['chosen']['def_cover_los'].values()), D)} | "
                   f"{_pct(sum(A['chosen']['off_cover_los'].values()), D)} | "
                   f"{_pct(sum(A['hex']['reach_frac'].values()), A['cand'])} | "
                   f"{_pct(sum(A['chosen']['reach_frac'].values()), D)} | "
                   f"{_pct(sum(A['fire']['either'].values()), A['fires'])} ({A['fires']}) | {verdict(A)} |")
    out += ["", "## Causes by board (counts)\n", "| Board | feature | differing hexes / candidates | chosen | "
            "decisions with any |", "|---|---|---|---|---|"]
    for b in sorted(by_board):
        A = aggregate(by_board[b])
        for f in DEST_FEATURES + REACH_FEATURES:
            if A["hex"][f]:
                out.append(f"| {b} | {f} | {_causes(A['hex'][f])} | {_causes(A['chosen'][f])} | {A['any'][f]} |")
        out.append(f"| {b} | los_current | | {_causes(A['cur'])} | |")
        for k in ("rl_sees", "opp_sees"):
            out.append(f"| {b} | fire {k} | | {_causes(A['fire'][k])} | |")
    out += ["", "## By cell (unit × board, pooled seeds)\n",
            "| Unit | Board | decisions | `los` hex % | `los` chosen % | `def_cover` hex % | reach frac chosen % | "
            "fire either % | verdict |", "|---|---|" + "---|" * 7]
    for (u, b) in sorted(by_cell):
        A = aggregate(by_cell[(u, b)])
        D = A["decisions"]
        out.append(f"| {u} | {b} | {D} | {_pct(sum(A['hex']['los'].values()), A['dest'])} | "
                   f"{_pct(sum(A['chosen']['los'].values()), D)} | "
                   f"{_pct(sum(A['hex']['def_cover'].values()), A['dest'])} | "
                   f"{_pct(sum(A['chosen']['reach_frac'].values()), D)} | "
                   f"{_pct(sum(A['fire']['either'].values()), A['fires'])} | {verdict(A)} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--config", default=None)
    r.add_argument("--num-games", type=int, default=200)
    r.add_argument("--seed-base", type=int, default=1)
    r.add_argument("--out", required=True)
    r.add_argument("--obs-los-rule", action="store_true",
                   help="play with obs_los_rule on and count observation values that differ from the rule")
    p = sub.add_parser("report")
    p.add_argument("records", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        seeds = list(range(args.seed_base, args.seed_base + args.num_games))
        cfg, games = run(args.checkpoint, seeds, args.config, obs_los_rule=args.obs_los_rule)
        rec = {"checkpoint": args.checkpoint, "board": cfg.board, "rl_unit": cfg.rl_unit,
               "cap": cfg.max_game_rounds, "games": games, "obs_los_rule": bool(args.obs_los_rule)}
        raw = json.dumps(rec).encode()
        Path(args.out).write_bytes(gzip.compress(raw) if args.out.endswith(".gz") else raw)
        if args.obs_los_rule:
            print(rule_report([rec]))
            return 0
        A = aggregate([rec])
        print(f"{len(games)} games, {A['decisions']} decisions, los hexes differ "
              f"{sum(A['hex']['los'].values())} / {A['dest']}, fire {sum(A['fire']['either'].values())} / {A['fires']}")
        return 0
    print(report(args.records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
