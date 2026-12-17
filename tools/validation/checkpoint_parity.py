"""Checkpoint parity (T-083): a trained checkpoint against the real Java Princess
and against the sim's, from the same starts, with the same input code.

At every decision of the RL unit the policy's input is built by the sim's own
observation code from a sim ``Game`` rebuilt from Java's observation
(``tests/sim_validation/policy_inputs.py``); the greedy (hex, facing) it picks
is mapped onto Java's legal-move list with the env's own rule and sent. The
sim arm plays the same driver on live sim games: each decision is exported in
Java's observation format, rebuilt and encoded the same way (and compared with
the live env's input, which must agree bit for bit).

    # sim arm: episodes 1..N of eval's episode-streams seeding (seed 1)
    checkpoint_parity.py sim  --checkpoint CK --games 1000 --out runs/outcome_parity/<dir>
    # Java arm: the same episodes' start hexes, a new JVM per game, auto-wake off
    checkpoint_parity.py java --checkpoint CK --games 100 --lanes 2 --out <dir> \
        --megamek-dir <dir holding megamek/rl_classpath.txt>
    checkpoint_parity.py report <dir>

Per game (``sim.jsonl`` / ``java.jsonl``): outcome, rounds, damage dealt and
taken (armor + structure lost, from the final unit records), decisions, and
per decision class counts (move matched exactly, other end state, fallback;
continued turns; input / mask disagreements). Java decisions are kept in the
Java observation, board and pre-filter list left out (``java_games/<k>.json.gz``) with the check results
beside each. Entry: docs/experiments/2026-12-17-checkpoint-parity.md.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import socket
import sys
import threading
import time
import warnings
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_SEED = 1        # eval.py --seed: episode k's env seed is k (episode-streams)


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------

class Policy:
    """A checkpoint, its config and an env used only to encode (one per thread)."""

    def __init__(self, checkpoint: str):
        import torch
        from megamek_gym.agent import load_config_from_checkpoint, load_spatial_agent
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.env import MegaMekSimEnv
        torch.set_num_threads(1)
        dev = torch.device("cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint, device=dev))
            self.env = MegaMekSimEnv(config=self.cfg)
        self.agent, ck, self.device = load_spatial_agent(checkpoint, device=dev)
        self.checkpoint = {"path": checkpoint, "global_step": ck.get("global_step"),
                           "update": ck.get("update")}
        self.board = self.env._game._pristine_board

    def act(self, enc):
        """Greedy spatial action -> (key of the env's lookup, sim move index)."""
        from megamek_gym.agent import select_action_greedy
        from megamek_gym.sim.env import decode_spatial_action, resolve_spatial_move
        a = select_action_greedy(self.agent, enc.obs, enc.masks, self.device)
        hex_idx, mode_idx, facing, _ = decode_spatial_action(a, self.cfg.jump_mode, False)
        W = self.env.board_width
        key = (hex_idx % W, hex_idx // W, facing) + ((mode_idx,) if mode_idx is not None else ())
        if key not in enc.lookup:       # never: the action is masked to the lookup
            raise RuntimeError(f"greedy key {key} not in the lookup")
        idx = resolve_spatial_move(enc.lookup, hex_idx, facing, W, self.cfg.jump_mode,
                                   mode_idx=mode_idx)
        return a, key, idx


def damage_lost(u: dict) -> int:
    """Armor and structure a unit record has lost (sentinels read as 0 left)."""
    tot = 0
    for a in u.get("armor", []):
        tot += max(0, a.get("armor_max", 0)) - max(0, a.get("armor", 0))
        tot += max(0, a.get("internal_max", 0)) - max(0, a.get("internal", 0))
        if a.get("rear_armor_max"):
            tot += a["rear_armor_max"] - max(0, a.get("rear_armor", 0))
    return tot


def episode_starts(policy: Policy, k: int, seed: int = DEFAULT_SEED):
    """Episode *k*'s deployment (eval's episode-streams seeding): (rl hex,
    opponent hex, rl facing, opponent facing) and the reset observation."""
    import eval as E
    env = policy.env
    obs, info = E.reset_episode(env, seed, k, E.EPISODE_STREAMS)
    g = env._game
    return (tuple(g.deploy_hexes[0]), tuple(g.deploy_hexes[1]),
            g.deploy_facings[0], g.deploy_facings[1]), obs, info


# ---------------------------------------------------------------------------
# Sim arm
# ---------------------------------------------------------------------------

def play_sim(policy: Policy, k: int, seed: int = DEFAULT_SEED) -> dict:
    """Episode *k* in the sim, decided through the Java-format round trip; every
    decision's rebuilt input is compared with the live env's."""
    import numpy as np
    from tests.sim_validation import policy_inputs as P
    env, cfg = policy.env, policy.cfg
    t0 = time.time()
    starts, obs, info = episode_starts(policy, k, seed)
    segs = P.input_segments(cfg, env.board_width, env.board_height)
    c = Counter()
    done = False
    while not done:
        game, od = env._game, env._last_raw_obs
        live_lookup = dict(env._hex_move_lookup)
        jobs = P.export_java_obs(game, od)
        g2, od2 = P.rebuilt_observation(jobs, policy.board, cfg)
        enc = P.encode(env, g2, od2)
        diff = P.compare_inputs(obs, enc.obs, segs)
        if diff or P.compare_masks(info["action_mask"], enc.masks) or enc.lookup != live_lookup:
            c["input_differs"] += 1
            for name in diff:
                c["input:" + name] += 1
        a, key, idx = policy.act(enc)
        c["decisions"] += 1
        c["moves_second"] += not od["rl_moves_first"]
        obs, _, te, tr, info = env.step(np.asarray(a))
        done = te or tr
    g = env._game
    rl, opp = (P.java_unit(u, g.board) for u in (g.rl_unit, g.opp_unit))
    return {"backend": "sim", "k": k, "starts": starts, "outcome": g.game_outcome,
            "rounds": g.round if not g.truncated else g.max_rounds,
            "truncated": bool(g.truncated), "dmg_taken": damage_lost(rl),
            "dmg_dealt": damage_lost(opp), "counts": dict(c), "secs": round(time.time() - t0, 2)}


def cmd_sim(args) -> int:
    from megamek_gym.sim import movement
    movement.require_compiled_if_expected()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = Policy(args.checkpoint)
    path = out / "sim.jsonl"
    done = {json.loads(line)["k"] for line in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for k in range(args.first, args.first + args.games):
            if k in done:
                continue
            rec = play_sim(policy, k, args.seed)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 50 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] sim {k}", flush=True)
    _write_meta(out, "sim", args, policy)
    return 0


# ---------------------------------------------------------------------------
# Java arm
# ---------------------------------------------------------------------------

def continued_turn_move(jobs: dict, prone_at_start: bool) -> int:
    """The move sent when Java gives the RL unit a further movement turn after
    a fall (its ``mp_used`` > 0 at the decision): the sim never asks the policy
    there. A unit that started the round prone and fell getting up tries to
    stand again, in place, as the sim's ``_stand_up`` retries (the cheapest
    get-up of its hex, its facing kept if it can); any other unit stays where
    it lies (the sim ends a move at a fall)."""
    me = next(u for u in jobs["units"] if u["id"] == jobs["active_entity_id"])
    moves = jobs["legal_moves"]
    here = [m for m in moves if (m["dest_x"], m["dest_y"]) == (me["x"], me["y"])
            and not m.get("jumping")]
    if me.get("prone") and prone_at_start:
        ups = [m for m in here if not m.get("prone")]
        if ups:
            return min(ups, key=lambda m: (m["mp_used"], m["facing"] != me["facing"]))["index"]
    stay = [m for m in here if not m.get("path_steps")]
    if stay:
        return min(stay, key=lambda m: (m["facing"] != me["facing"], m["mp_used"]))["index"]
    return min(here or moves, key=lambda m: m["mp_used"])["index"]


#: observation keys not stored with a Java decision (the board never changes
#: on the open boards the pilot plays; the pre-filter list is a diagnostic)
_DROP_KEYS = ("board", "pre_filter_legal_moves")


class JavaGame:
    """One game on a new JVM: auto-wake off, Princess with forced withdrawal off."""

    def __init__(self, policy: Policy, megamek_dir: str, port: int, starts, k: int):
        self.policy, self.megamek_dir, self.port, self.starts, self.k = (
            policy, megamek_dir, port, starts, k)
        self.java = self.sock = self.reader = None
        self.decisions: list = []
        self.last_jobs: dict | None = None

    def _start(self):
        from megamek_gym.java_process import JavaProcess
        cfg = self.policy.cfg
        rl_xy, opp_xy = self.starts[0], self.starts[1]
        self.java = JavaProcess(
            megamek_dir=self.megamek_dir, rl_unit=cfg.rl_unit, opponent_unit=cfg.opponent_unit,
            board=cfg.board, port=self.port, timeout_minutes=20, max_rotating_round_saves=0,
            firing_strategy="princess", max_game_rounds=cfg.max_game_rounds,
            opponent_type="princess", auto_wake_pilot=False, force_gc=False,
            rl_fixed_coords=tuple(rl_xy), opponent_fixed_coords=tuple(opp_xy),
            forced_withdrawal=False, rng_seed=-1)
        self.java.start()
        deadline = time.time() + 180
        while True:
            try:
                self.sock = socket.create_connection(("localhost", self.port), timeout=5)
                break
            except OSError:
                if time.time() > deadline or not self.java.is_alive():
                    raise ConnectionError(f"no bridge on port {self.port}")
                time.sleep(0.5)
        self.sock.settimeout(600)
        self.reader = self.sock.makefile("r", encoding="utf-8")

    def close(self):
        for x in (self.reader, self.sock):
            try:
                if x is not None:
                    x.close()
            except OSError:
                pass
        if self.java is not None:
            try:
                self.java.stop()
            except Exception:  # noqa: BLE001
                pass
        self.java = self.sock = self.reader = None

    def _read(self) -> dict:
        line = self.reader.readline()
        if not line:
            raise ConnectionError("bridge closed")
        return json.loads(line)

    def play(self) -> tuple[dict, list]:
        from tests.sim_validation import policy_inputs as P
        pol = self.policy
        cfg = pol.cfg
        t0 = time.time()
        self._start()
        t_up = time.time() - t0
        c = Counter()
        decisions = self.decisions = []
        prone_at_round_start: dict[int, bool] = {}
        # each enemy's record in the last observation that showed it: the
        # dead enemy of a turn Java asks with no enemy left
        # (P.with_destroyed_enemies)
        last_seen: dict[int, dict] = {}
        first = None
        try:
            while True:
                jobs = self.last_jobs = self._read()
                if jobs.get("phase") == "CRASH":
                    raise ConnectionError("CRASH observation")
                if jobs.get("terminated") or jobs.get("truncated"):
                    break
                me = next(u for u in jobs["units"] if u["id"] == jobs["active_entity_id"])
                enemies = [u for u in jobs["units"] if u["owner"] != me["owner"]]
                if first is None and enemies:
                    opp = enemies[0]
                    first = {"rl": (me["x"], me["y"], me["facing"]),
                             "opp": (opp["x"], opp["y"], opp["facing"]),
                             "round": jobs["round"], "rl_moves_first": jobs["rl_moves_first"]}
                rnd = jobs["round"]
                rec = {"round": rnd, "rl_moves_first": jobs["rl_moves_first"],
                       "n_java": len(jobs["legal_moves"])}
                prone_at_round_start.setdefault(rnd, bool(me.get("prone")))
                for u in enemies:
                    last_seen[u["id"]] = u
                if not enemies and me.get("mp_used", 0) == 0:
                    # the opponent was destroyed in its move earlier in this
                    # round (a fall, a breach, pushed off the board): Java's
                    # client removed it and asks the RL unit all the same, and
                    # so does the sim since T-012, with the enemy in its slot,
                    # flagged destroyed. The policy answers from the rebuilt
                    # decision with that enemy added as far as Java's message
                    # tells it (P.with_destroyed_enemies; what it cannot:
                    # P.DEAD_ENEMY_NOT_IN_JAVA_OBS), one it never saw at its
                    # deployment hex
                    if not last_seen:
                        own = {u["owner"] for u in jobs["units"]}
                        eid = max(u["id"] for u in jobs["units"]) + 1
                        last_seen[eid] = P.pristine_record(
                            cfg.opponent_unit[0] if isinstance(cfg.opponent_unit, list)
                            else cfg.opponent_unit, eid, 1 if 0 in own else 0,
                            *self.starts[1], self.starts[3], pol.board)
                    full = P.with_destroyed_enemies(jobs, last_seen)
                    game, od = P.rebuilt_observation(full, pol.board, cfg)
                    enc = P.encode(pol.env, game, od)
                    chk = P.java_side_check(full, game, od, enc, cfg.jump_mode)
                    _, key, sidx = pol.act(enc)
                    jl = P.java_lookup(jobs, cfg.jump_mode)
                    idx, status = P.match_move(key, od["legal_moves"][sidx], jl,
                                               jobs["legal_moves"], game.rl_unit)
                    c["no_enemy"] += 1
                    c["no_enemy_move_" + status] += 1
                    if chk["mask"] or chk["java_only"] or chk["sim_only"]:
                        c["no_enemy_mask_differs"] += 1
                    rec.update(kind="no_enemy", key=list(key), status=status, sent=idx,
                               dead_enemy=[u["id"] for u in full["units"]
                                           if u["id"] not in {v["id"] for v in jobs["units"]}])
                elif not enemies:
                    # a continued turn after a fall with no enemy left
                    idx = continued_turn_move(jobs, prone_at_round_start[rnd])
                    rec.update(kind="no_enemy_continued", sent=idx)
                    c["no_enemy_continued"] += 1
                elif me.get("mp_used", 0) > 0:
                    idx = continued_turn_move(jobs, prone_at_round_start[rnd])
                    rec.update(kind="continued", sent=idx)
                    c["continued"] += 1
                else:
                    game, od = P.rebuilt_observation(jobs, pol.board, cfg)
                    enc = P.encode(pol.env, game, od)
                    chk = P.java_side_check(jobs, game, od, enc, cfg.jump_mode)
                    _, key, sidx = pol.act(enc)
                    jl = P.java_lookup(jobs, cfg.jump_mode)
                    idx, status = P.match_move(key, od["legal_moves"][sidx], jl,
                                               jobs["legal_moves"], game.rl_unit)
                    c["decisions"] += 1
                    c["move_" + status] += 1
                    c["moves_second"] += not jobs["rl_moves_first"]
                    if chk["mask"] or chk["java_only"] or chk["sim_only"]:
                        c["mask_differs"] += 1
                    if chk["end_state"]:
                        c["end_state_differs"] += 1
                    if chk["success_prob"]:
                        c["success_prob_differs"] += 1
                    if chk["mp"]:
                        c["mp_differs"] += 1
                    rec.update(kind="policy", key=list(key), status=status, sent=idx,
                               sim_move=list(P.end_state(od["legal_moves"][sidx], game.rl_unit)),
                               java_move=list(P.end_state(jobs["legal_moves"][idx])),
                               check={k: (v if not isinstance(v, list) else [list(x) if isinstance(x, tuple) else x for x in v])
                                      for k, v in chk.items()})
                rec["obs"] = {k: v for k, v in jobs.items() if k not in _DROP_KEYS}
                decisions.append(rec)
                self.sock.sendall((json.dumps({"type": "action", "move_index": int(idx)}) + "\n").encode())
        finally:
            self.close()
        finals = {u["owner"]: u for u in jobs.get("final_units", [])}
        rl_owner = next(u["owner"] for u in decisions[0]["obs"]["units"]
                        if u["id"] == decisions[0]["obs"]["active_entity_id"]) if decisions else 0
        rl_f = finals.get(rl_owner)
        opp_f = next((u for o, u in finals.items() if o != rl_owner), None)
        if rl_f is None or opp_f is None:
            raise ConnectionError("terminal observation without final_units")
        rec = {"backend": "java", "k": self.k, "starts": self.starts, "first_obs": first,
               "outcome": jobs.get("game_outcome"), "rounds": jobs.get("round"),
               "truncated": bool(jobs.get("truncated")), "dmg_taken": damage_lost(rl_f),
               "dmg_dealt": damage_lost(opp_f), "counts": dict(c),
               "secs": round(time.time() - t0, 2), "jvm_start_secs": round(t_up, 2)}
        return rec, decisions


def _java_lane(checkpoint, megamek_dir, port, ks, starts, out: Path, lock, progress):
    policy = Policy(checkpoint)
    for k in ks:
        for attempt in range(3):
            g = JavaGame(policy, megamek_dir, port, starts[k], k)
            try:
                rec, decisions = g.play()
            except Exception as e:  # noqa: BLE001 -- a failed game is replayed, never counted
                g.close()
                with gzip.open(out / "java_games" / f"failed_{k}_{attempt}.json.gz", "wt") as f:
                    json.dump({"k": k, "error": repr(e), "decisions": g.decisions,
                               "last_obs": g.last_jobs}, f, separators=(",", ":"))
                import traceback
                tb = traceback.format_exc().strip().splitlines()
                progress.append(("retry", k, f"{type(e).__name__}: {e} at {' | '.join(tb[-3:-1])}"))
                time.sleep(2 + 3 * attempt)
                continue
            with gzip.open(out / "java_games" / f"{k}.json.gz", "wt") as f:
                json.dump({"k": k, "record": rec, "decisions": decisions}, f, separators=(",", ":"))
            with lock, (out / "java.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            progress.append(("done", k, rec["outcome"]))
            break
        else:
            progress.append(("failed", k, ""))


def cmd_java(args) -> int:
    from megamek_gym import workstation
    out = Path(args.out)
    (out / "java_games").mkdir(parents=True, exist_ok=True)
    policy = Policy(args.checkpoint)
    path = out / "java.jsonl"
    done = {json.loads(line)["k"] for line in path.open()} if path.exists() else set()
    ks = [k for k in range(args.first, args.first + args.games) if k not in done]
    starts = {k: episode_starts(policy, k, args.seed)[0] for k in ks}
    _write_meta(out, "java", args, policy)
    base = workstation.lease_port_blocks() or args.port
    lanes = [ks[i::args.lanes] for i in range(args.lanes)]
    lock = threading.Lock()
    progress: list = []
    threads = [threading.Thread(target=_java_lane, daemon=True,
                                args=(args.checkpoint, args.megamek_dir, base + i, lane, starts,
                                      out, lock, progress))
               for i, lane in enumerate(lanes) if lane]
    t0 = time.time()
    for t in threads:
        t.start()
    seen = 0
    while any(t.is_alive() for t in threads):
        time.sleep(10)
        while seen < len(progress):
            kind, k, msg = progress[seen]
            seen += 1
            n = sum(1 for p in progress if p[0] == "done")
            print(f"[{time.strftime('%H:%M:%S')}] {kind} game {k} {msg}  ({n}/{len(ks)}, "
                  f"{(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


def _write_meta(out: Path, arm: str, args, policy: Policy) -> None:
    import subprocess
    from megamek_gym.sim import movement
    pin = REPO / "PINNED_COMMIT"     # a code copy pinned at a commit (no .git)
    if pin.exists():
        git, dirty = pin.read_text().strip(), False
    else:
        git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=10", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--",
                                     "megamek_gym", "tests/sim_validation", "tools/validation"],
                                    capture_output=True, text=True).stdout.strip())
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv[1:], "git": git,
             "dirty": dirty, "checkpoint": policy.checkpoint, "pathfind": movement.pathfind_status()}
    if arm == "java":
        mm = Path(args.megamek_dir).resolve()
        cp = (mm / "megamek" / "rl_classpath.txt").read_text().split(":")[0]
        entry["megamek_git"] = subprocess.run(
            ["git", "-C", str(Path(cp).parents[4]), "rev-parse", "--short=10", "HEAD"],
            capture_output=True, text=True).stdout.strip()
    meta.setdefault(arm, []).append(entry)
    meta_path.write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _share(recs, outcome):
    n = len(recs)
    k = sum(1 for r in recs if r["outcome"] == outcome)
    p = k / n if n else float("nan")
    return 100 * p, 100 * math.sqrt(p * (1 - p) / n) if n else float("nan")


def _mean(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, sd / math.sqrt(n)


def summarize(recs) -> dict:
    s = {"n": len(recs)}
    for o in ("WIN", "LOSS", "DRAW"):
        s[o] = _share(recs, o)
    for key in ("rounds", "dmg_dealt", "dmg_taken"):
        s[key] = _mean([r[key] for r in recs])
    return s


def compare(a: dict, b: dict, key: str) -> tuple[float, float]:
    """(difference a - b, z) of a share or a mean."""
    (ma, sa), (mb, sb) = a[key], b[key]
    se = math.sqrt(sa ** 2 + sb ** 2)
    return ma - mb, (ma - mb) / se if se > 0 else float("nan")


def cmd_report(args) -> int:
    out = Path(args.dir)
    load = (lambda p: [json.loads(line) for line in p.open()] if p.exists() else [])
    java = sorted(load(out / "java.jsonl"), key=lambda r: r["k"])
    sim = sorted(load(out / "sim.jsonl"), key=lambda r: r["k"])
    jk = {r["k"] for r in java}
    paired = [r for r in sim if r["k"] in jk]
    rows = [("java", java), ("sim (all)", sim), ("sim (same starts)", paired)]
    print(f"{'arm':20s} {'n':>5s}  {'WIN':>11s} {'LOSS':>11s} {'DRAW':>10s}  {'rounds':>11s} "
          f"{'dealt':>12s} {'taken':>12s}")
    sums = {}
    for name, recs in rows:
        if not recs:
            continue
        s = sums[name] = summarize(recs)
        f = (lambda v: f"{v[0]:5.1f}±{v[1]:4.1f}")
        print(f"{name:20s} {s['n']:5d}  {f(s['WIN'])} {f(s['LOSS'])} {f(s['DRAW'])}  "
              f"{f(s['rounds'])} {f(s['dmg_dealt'])} {f(s['dmg_taken'])}")
    if "java" in sums and "sim (all)" in sums:
        print("\njava - sim (all):  " + "  ".join(
            f"{k} {d:+.1f} (z {z:+.2f})" for k in ("WIN", "LOSS", "DRAW", "rounds", "dmg_dealt",
                                                     "dmg_taken")
            for d, z in [compare(sums["java"], sums["sim (all)"], k)]))
    if java and paired:
        bym = {r["k"]: r for r in paired}
        same = sum(1 for r in java if bym[r["k"]]["outcome"] == r["outcome"])
        print(f"same outcome as the sim game from the same start: {same} of {len(java)}")
    for name, recs in rows[:2]:
        c = Counter()
        for r in recs:
            c.update(r.get("counts", {}))
        if c:
            print(f"\n{name} decision counts: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    if java:
        secs = sum(r["secs"] for r in java)
        lanes = json.loads((out / "meta.json").read_text())["java"][-1]["argv"]
        print(f"\njava: {sum(r['secs'] for r in java) / len(java):.0f} s per game "
              f"({sum(r['jvm_start_secs'] for r in java) / len(java):.0f} s JVM start), "
              f"{3600 * len(java) / secs:.1f} games per JVM-hour; argv {lanes}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sim", "java"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--games", type=int, required=True)
        p.add_argument("--first", type=int, default=1, help="first episode (1-based)")
        p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="eval --seed of the starts")
        p.add_argument("--out", required=True)
        if name == "java":
            p.add_argument("--megamek-dir", required=True)
            p.add_argument("--lanes", type=int, default=2, help="JVMs at once")
            p.add_argument("--port", type=int, default=46000,
                           help="base port when the workstation leases none")
    p = sub.add_parser("report")
    p.add_argument("dir")
    args = ap.parse_args(argv)
    return {"sim": cmd_sim, "java": cmd_java, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("sim", "java"):
        from megamek_gym import workstation
        workstation.ensure_job("tool", workers=2, base_gb=3, per_worker_gb=2)
    sys.exit(main())
