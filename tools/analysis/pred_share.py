"""Predictor shared across pairings: frozen predicted-reply policies played
with another cell's predictor (eval-only; docs/experiments/2026-12-07-pred-share.md).

Subcommands:

* ``null --source CKPT --out PATH`` — a no-information predictor: a copy of an
  ``EnemyHexHead`` checkpoint with the head's output layer zeroed, so every
  hex of the enemy's reachable set gets the same logit and the block's argmax
  is the lowest flat hex index of that set (the north-most row, then the
  west-most column) other than the candidate's own hex: a fixed guess that
  reads nothing of the state.
* ``run --policies CELL=RUN_DIR ... --predictors NAME=CKPT ... --out DIR`` — every
  policy × predictor (plus ``--oracle-hex``: the policy's own predictor with
  ``predicted_reply_oracle_hex: true``, a perfect predictor) × eval seed through
  ``eval.py --deterministic --predictor`` (records written with ``--out`` under
  DIR/records, never into the run's ``evals/``), ``--workers`` at a time,
  longest cells first; a record already present is not run again.
* ``report DIR [--reach CELL=RUN_DIR ...]`` — the table: per policy and arm W / L /
  D, W − L, the predictor's top-1 on the games (eval ``pred_reply_acc``); per
  cell and arm class the mean over seeds and the retained share of the
  policy's gain over reach, ``(arm − reach) / (own − reach)``.

Arm names: a predictor's NAME (``<unit>-<board>``, the cell it was trained
on), ``null``, ``oraclehex``.  A predictor is *own* for a policy whose CELL
equals its NAME, *same-board* when the board part matches, else *other-board*.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _board(cell: str) -> str:
    return cell.split("-", 1)[1]


def arm_class(cell: str, arm: str) -> str:
    """own / same-board / other-board / null / oraclehex for a policy of *cell*."""
    if arm in ("null", "oraclehex"):
        return arm
    if arm == cell:
        return "own"
    return "same-board" if _board(arm) == _board(cell) else "other-board"


def make_null_predictor(source: str, out: str) -> str:
    """Write *source* with ``aux_head.out`` zeroed to *out*; returns *out*."""
    import torch
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    model = ckpt["model"]
    keys = [k for k in model if k.startswith("aux_head.out.")]
    if not keys:
        raise SystemExit(f"{source} has no auxiliary enemy head (aux_head.out.*)")
    for k in keys:
        model[k] = torch.zeros_like(model[k])
    ckpt.pop("optimizer", None)
    ckpt["null_predictor_of"] = str(source)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    return out


def _kv(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected NAME=PATH, got {it!r}")
        out[k] = v
    return out


# Run from a worktree, import this tree: the shared virtualenv's editable
# install points at the main checkout (tests/test_scripts_help.py).
sys.path.insert(0, str(ROOT))


def oracle_hex_config(checkpoint: str, out: str) -> str:
    """An eval config: the checkpoint's own config with ``predicted_reply_oracle_hex``."""
    from megamek_gym.agent import load_config_from_checkpoint
    from megamek_gym.config import MegaMekConfig
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint))
    cfg.predicted_reply_oracle_hex = True
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cfg.save(out)
    return out


def jobs(policies: dict[str, list[str]], predictors: dict[str, str], seeds: list[int],
         oracle_hex: bool, out: Path) -> list[dict]:
    """One eval per (policy run, arm, eval seed)."""
    js = []
    for cell, runs in policies.items():
        for run in runs:
            ckpt = str(Path(run) / "checkpoints" / "latest.pt")
            tag = Path(run).name.split("__")[1] if "__" in Path(run).name else Path(run).name
            arms = list(predictors) + (["oraclehex"] if oracle_hex else [])
            for arm in arms:
                for s in seeds:
                    rec = out / "records" / f"{cell}__{tag}__{arm}__seed{s}.json"
                    # CPU, as the box's evals (and no GPU shared with other jobs)
                    cmd = ["--checkpoint", ckpt, "--deterministic", "--seed", str(s), "--cuda", "false",
                           "--label", f"pred-share | {cell} s{tag} | {arm} | eval seed {s}",
                           "--out", str(rec)]
                    if arm == "oraclehex":
                        cmd += ["--config", oracle_hex_config(
                            ckpt, str(out / "configs" / f"{cell}__{tag}__oraclehex.yaml"))]
                    else:
                        cmd += ["--predictor", predictors[arm]]
                    js.append(dict(cell=cell, seed_tag=tag, arm=arm, eval_seed=s, record=str(rec), cmd=cmd))
    return js


def _run_one(job: dict, episodes: int, python: str, log_dir: Path) -> tuple[dict, int]:
    if Path(job["record"]).exists():
        return job, 0
    log = log_dir / (Path(job["record"]).stem + ".log")
    with open(log, "w") as f:
        rc = subprocess.run([python, str(ROOT / "eval.py"), *job["cmd"], "--num-episodes", str(episodes),
                             "--megamek-dir", str(ROOT.parent / "megamek")],
                            stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT)).returncode
    return job, rc


def cmd_run(args) -> int:
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    policies: dict[str, list[str]] = {}
    for it in args.policies:
        k, _, v = it.partition("=")
        policies.setdefault(k, []).append(v)
    predictors = _kv(args.predictors)
    js = jobs(policies, predictors, args.seeds, args.oracle_hex, out)
    order = {c: i for i, c in enumerate(args.order or [])}
    js.sort(key=lambda j: (j["arm"] != "oraclehex", order.get(j["cell"], len(order))))
    (out / "jobs.json").write_text(json.dumps(js, indent=1))
    failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for job, rc in ex.map(lambda j: _run_one(j, args.episodes, args.python, out / "logs"), js):
            status = "ok" if rc == 0 else f"FAILED rc={rc}"
            failed += rc != 0
            print(f"{job['cell']} {job['seed_tag']} {job['arm']} seed {job['eval_seed']}: {status}", flush=True)
    return 1 if failed else 0


def load_records(out: Path) -> list[dict]:
    rows = []
    for f in sorted((out / "records").glob("*.json")):
        cell, tag, arm, seed = f.stem.split("__")
        e = json.loads(f.read_text())
        s = e["summary"]
        rows.append(dict(cell=cell, seed_tag=tag, arm=arm, eval_seed=int(seed.removeprefix("seed")),
                         wins=s["wins"], losses=s["losses"], draws=s["draws"], n=s["episodes"],
                         acc=s.get("pred_reply_acc"), valid=s.get("pred_reply_valid"),
                         rounds=s["avg_length"], record=e))
    return rows


def reach_wins(run_dirs: list[str]) -> float | None:
    """Mean win % of the runs' own-config greedy evals (seed mean, then run mean)."""
    sys.path.insert(0, str(ROOT))
    from megamek_gym import run_records
    per_run = []
    for d in run_dirs:
        ev = [e for e in run_records.load_eval_records(d)
              if not (e.get("args") or {}).get("config") and not run_records.is_altered_eval(e)
              and (e.get("args") or {}).get("deterministic")]
        if ev:
            per_run.append(sum(100 * e["summary"]["wins"] / e["summary"]["episodes"] for e in ev) / len(ev))
    return sum(per_run) / len(per_run) if per_run else None


def aggregate(rows: list[dict]) -> dict:
    """{(cell, seed_tag, arm): pooled W / L / D %, W − L, acc} over eval seeds."""
    acc: dict = {}
    for r in rows:
        a = acc.setdefault((r["cell"], r["seed_tag"], r["arm"]),
                           dict(w=0, l=0, d=0, n=0, hits=0.0, valid=0, seeds=[]))
        a["w"] += r["wins"]; a["l"] += r["losses"]; a["d"] += r["draws"]; a["n"] += r["n"]
        a["seeds"].append(r["eval_seed"])
        if r["valid"]:
            a["hits"] += r["acc"] * r["valid"]; a["valid"] += r["valid"]
    out = {}
    for k, a in acc.items():
        out[k] = dict(win=100 * a["w"] / a["n"], loss=100 * a["l"] / a["n"], draw=100 * a["d"] / a["n"],
                      wl=100 * (a["w"] - a["l"]) / a["n"], n=a["n"], seeds=sorted(a["seeds"]),
                      acc=(a["hits"] / a["valid"]) if a["valid"] else None)
    return out


def _fmt(x, spec: str) -> str:
    return "—" if x is None else format(x, spec)


def cmd_report(args) -> int:
    out = Path(args.out)
    agg = aggregate(load_records(out))
    reach = {}
    for it in args.reach or []:
        k, _, v = it.partition("=")
        reach.setdefault(k, []).append(v)
    reach_win = {c: reach_wins(v) for c, v in reach.items()}
    cells = sorted({k[0] for k in agg})
    lines = ["| Cell | Seed | Arm | Class | W % | L % | D % | W − L | top-1 | games |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    summary = ["", "| Cell | reach | Arm | Class | W % (s1 / s2) | mean | W − L mean | top-1 mean | share of own − reach |",
               "|---|---|---|---|---|---|---|---|---|"]
    for cell in cells:
        arms = sorted({k[2] for k in agg if k[0] == cell},
                      key=lambda a: (["own", "same-board", "other-board", "oraclehex", "null"]
                                     .index(arm_class(cell, a)), a))
        tags = sorted({k[1] for k in agg if k[0] == cell})
        for tag in tags:
            for arm in arms:
                v = agg.get((cell, tag, arm))
                if v is None:
                    continue
                lines.append(f"| {cell} | {tag} | {arm} | {arm_class(cell, arm)} | {v['win']:.2f} | {v['loss']:.2f} | "
                             f"{v['draw']:.2f} | {v['wl']:+.2f} | {_fmt(v['acc'], '.3f')} | {v['n']} |")
        own = [agg[(cell, t, cell)]["win"] for t in tags if (cell, t, cell) in agg]
        own_m = sum(own) / len(own) if own else None
        rw = reach_win.get(cell)
        for arm in arms:
            vs = [agg[(cell, t, arm)] for t in tags if (cell, t, arm) in agg]
            if not vs:
                continue
            m = sum(v["win"] for v in vs) / len(vs)
            wl = sum(v["wl"] for v in vs) / len(vs)
            accs = [v["acc"] for v in vs if v["acc"] is not None]
            share = ((m - rw) / (own_m - rw)) if (rw is not None and own_m is not None and own_m != rw) else None
            summary.append(f"| {cell} | {_fmt(rw, '.2f')} | {arm} | {arm_class(cell, arm)} | "
                           f"{' / '.join(_fmt(v['win'], '.2f') for v in vs)} | {m:.2f} | {wl:+.2f} | "
                           f"{_fmt(sum(accs) / len(accs) if accs else None, '.3f')} | "
                           f"{_fmt(share, '.2f')} |")
    text = "\n".join(lines + summary)
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"|".join(k): v for k, v in agg.items()} | {"reach": reach_win}, indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("null", help="write a no-information predictor (zeroed head output)")
    n.add_argument("--source", required=True)
    n.add_argument("--out", required=True)
    r = sub.add_parser("run", help="policy × predictor evals through eval.py --predictor")
    r.add_argument("--policies", nargs="+", required=True, help="CELL=RUN_DIR (repeat a CELL per seed)")
    r.add_argument("--predictors", nargs="+", required=True, help="NAME=CHECKPOINT (NAME = a CELL, or null)")
    r.add_argument("--oracle-hex", action="store_true", help="also the own predictor with predicted_reply_oracle_hex")
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    r.add_argument("--episodes", type=int, default=1000)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--order", nargs="*", help="cells in launch order (longest first)")
    r.add_argument("--python", default=sys.executable)
    r.add_argument("--out", required=True)
    rep = sub.add_parser("report", help="the policy × predictor table")
    rep.add_argument("out")
    rep.add_argument("--reach", nargs="*", help="CELL=REACH_RUN_DIR (repeat per seed)")
    rep.add_argument("--json", default=None)
    args = p.parse_args(argv)
    if args.cmd == "null":
        print(make_null_predictor(args.source, args.out))
        return 0
    return cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
