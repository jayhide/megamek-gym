"""What carries the pred column's gain: frozen predicted-reply policies played
with parts of their block ablated (eval-only; docs/experiments/2026-12-07-pred-ablate.md).
``--block oracle``: the same arms on frozen oracle policies' ``princess_reply_channels``
block (the ``princess_reply_ablate`` keys; docs/experiments/2026-12-09-oracle-ablate.md).

Subcommands:

* ``run --policies CELL=RUN_DIR ... --arms ARM ... --out DIR`` — every policy ×
  arm × eval seed through ``eval.py --deterministic --cuda false`` with an eval
  config = the checkpoint's own config plus the arm's
  ``predicted_reply_ablate*`` keys (written under DIR/configs; arm ``own``: no
  config, the checkpoint's own); records with ``--out`` under DIR/records (never
  into the run's ``evals/``), ``--workers`` at a time; a record already present
  is not run again.  ``--context-policies`` / ``--context-arms``: a second set of
  policies with their own arm list.
* ``same DIR --ref REF_DIR`` — game-for-game comparison of DIR's ``own`` records
  with REF_DIR's own-predictor records (``pred_share.py`` naming: arm = the
  cell): identical episode lists or the first difference.  ``same DIR
  --run-evals``: against the stored own-eval records in each policy's run
  ``evals/`` of the same eval seed and game count (the checkpoint's own result
  on its deploy: does this tree reproduce it?).
* ``report DIR [--reach CELL=RUN_DIR ...] [--extra NAME=REF_DIR:ARM ...]`` — per
  policy and arm W / L / D, W − L, decisions per class; per cell and arm the
  mean of the policies, D = own − arm and Q = (arm − reach) / (own − reach).
  ``--extra`` reads another tool's records of the same policies as an arm (pred
  share's ``null``).

Arms (``ARMS``): ``own`` and ``<decisions>-<kind>[-<planes>]`` as listed there.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from megamek_gym import run_records  # noqa: E402
from tools.analysis.pred_share import aggregate, reach_wins  # noqa: E402

# arm -> (predicted_reply_ablate, kind, planes) ; own = no ablation
ARMS: dict[str, tuple[str, str, list[int]] | None] = {
    "own": None,
    "all-flat": ("all", "flat", [0, 1, 2, 3]),
    "known-flat": ("known", "flat", [0, 1, 2, 3]),
    "pred-flat": ("predicted", "flat", [0, 1, 2, 3]),
    "known-flat-exp": ("known", "flat", [2, 3]),
    "all-flat-geo": ("all", "flat", [0, 1]),
    "all-flat-exp": ("all", "flat", [2, 3]),
    "pred-stay": ("predicted", "stay", [0, 1, 2, 3]),
    "all-zero": ("all", "zero", [0, 1, 2, 3]),
    "pred-zero": ("predicted", "zero", [0, 1, 2, 3]),
    "pred-flat-exp": ("predicted", "flat", [2, 3]),
    # no-op settings (tests / controls): an ablation that changes nothing
    "noop-none": ("none", "flat", [0, 1, 2, 3]),
}


# block -> the config keys' prefix (eval-only switches)
BLOCK_KEYS = {"pred": "predicted_reply_ablate", "oracle": "princess_reply_ablate"}


def arm_config(checkpoint: str, arm: str, out: str, block: str = "pred") -> str:
    """An eval config: the checkpoint's own config with the arm's ablation keys
    (``block``: which block's switch, ``BLOCK_KEYS``)."""
    from megamek_gym.agent import load_config_from_checkpoint
    from megamek_gym.config import MegaMekConfig
    which, kind, planes = ARMS[arm]
    key = BLOCK_KEYS[block]
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint))
    setattr(cfg, key, which)
    setattr(cfg, f"{key}_kind", kind)
    setattr(cfg, f"{key}_planes", list(planes))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cfg.save(out)
    MegaMekConfig.load(out)   # validates the keys (__post_init__)
    return out


def jobs(policies: dict[str, list[str]], arms: list[str], seeds: list[int], out: Path,
         block: str = "pred") -> list[dict]:
    js = []
    for cell, runs in policies.items():
        for run in runs:
            ckpt = str(Path(run) / "checkpoints" / "latest.pt")
            tag = Path(run).name.split("__")[1] if "__" in Path(run).name else Path(run).name
            for arm in arms:
                if arm not in ARMS:
                    raise SystemExit(f"unknown arm {arm!r} (one of {', '.join(ARMS)})")
                for s in seeds:
                    rec = out / "records" / f"{cell}__{tag}__{arm}__seed{s}.json"
                    cmd = ["--checkpoint", ckpt, "--deterministic", "--seed", str(s), "--cuda", "false",
                           "--label", f"{'pred' if block == 'pred' else 'oracle'}-ablate | {cell} s{tag} "
                                      f"| {arm} | eval seed {s}",
                           "--out", str(rec)]
                    if ARMS[arm] is not None:
                        cmd += ["--config", arm_config(ckpt, arm, str(out / "configs" / f"{cell}__{tag}__{arm}.yaml"),
                                                       block)]
                    js.append(dict(cell=cell, seed_tag=tag, arm=arm, eval_seed=s, record=str(rec), cmd=cmd,
                                   run=str(run)))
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


def _policies(items: list[str] | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected CELL=RUN_DIR, got {it!r}")
        out.setdefault(k, []).append(v)
    return out


def cmd_run(args) -> int:
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    js = jobs(_policies(args.policies), args.arms, args.seeds, out, args.block)
    if args.context_policies:
        js += jobs(_policies(args.context_policies), args.context_arms, args.seeds, out, args.block)
    (out / "jobs.json").write_text(json.dumps(js, indent=1))
    failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for job, rc in ex.map(lambda j: _run_one(j, args.episodes, args.python, out / "logs"), js):
            failed += rc != 0
            print(f"{job['cell']} {job['seed_tag']} {job['arm']} seed {job['eval_seed']}: "
                  f"{'ok' if rc == 0 else f'FAILED rc={rc}'}", flush=True)
    return 1 if failed else 0


def _records(directory: Path, arm_of=None) -> list[dict]:
    rows = []
    for f in sorted((directory / "records").glob("*.json")):
        cell, tag, arm, seed = f.stem.split("__")
        if arm_of is not None:
            arm = arm_of(cell, arm)
            if arm is None:
                continue
        e = json.loads(f.read_text())
        s = e["summary"]
        rows.append(dict(cell=cell, seed_tag=tag, arm=arm, eval_seed=int(seed.removeprefix("seed")),
                         wins=s["wins"], losses=s["losses"], draws=s["draws"], n=s["episodes"],
                         acc=s.get("pred_reply_acc"), valid=s.get("pred_reply_valid"),
                         rounds=s["avg_length"], steps=sum(ep["length"] for ep in e["episodes"]),
                         record=e))
    return rows


def _run_eval_ref(run_dir: Path, seed: int, n_games: int, seeding: str) -> list:
    """The run's own stored eval records (``evals/``) of eval seed ``seed``,
    ``n_games`` games and seeding scheme ``seeding`` (``run_records.eval_seeding``:
    one seed plays different games under different schemes), unaltered
    (``run_records.is_altered_eval``)."""
    out = []
    for f in sorted((run_dir / "evals").glob("eval_*.json")):
        e = json.loads(f.read_text())
        a = e.get("args") or {}
        if (a.get("seed") == seed and a.get("num_episodes") == n_games and a.get("deterministic")
                and not a.get("config") and not run_records.is_altered_eval(e)
                and run_records.eval_seeding(e) == seeding):
            out.append(f)
    return out


def cmd_same_run_evals(out: Path) -> int:
    """DIR's ``own`` records against each policy's stored own-eval records."""
    runs = {(j["cell"], j["seed_tag"]): Path(j.get("run") or Path(j["cmd"][j["cmd"].index("--checkpoint") + 1]).parents[1])
            for j in json.loads((out / "jobs.json").read_text())}
    bad = n = 0
    for f in sorted((out / "records").glob("*__own__seed*.json")):
        cell, tag, _, seed = f.stem.split("__")
        rec = json.loads(f.read_text())
        a = rec["episodes"]
        refs = _run_eval_ref(runs[(cell, tag)], int(seed.removeprefix("seed")), len(a),
                             run_records.eval_seeding(rec))
        n += 1
        if not refs:
            print(f"{f.stem}: no stored own-eval record of that seed, size and seeding scheme")
            bad += 1
            continue
        b = json.loads(refs[0].read_text())["episodes"]
        if a == b:
            print(f"{f.stem}: IDENTICAL to {refs[0].parent.parent.name}/evals/{refs[0].name} ({len(a)} games)")
        else:
            diff = sum(x != y for x, y in zip(a, b))
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"{f.stem}: DIFFERS from {refs[0].name} ({diff} games; first at game {first + 1}: "
                  f"{a[first] if first < len(a) else None} vs {b[first] if first < len(b) else None})")
            bad += 1
    print(f"{n - bad} / {n} identical")
    return 1 if bad or not n else 0


def cmd_same(args) -> int:
    if args.run_evals:
        return cmd_same_run_evals(Path(args.out))
    if not args.ref:
        raise SystemExit("same: give --ref REF_DIR or --run-evals")
    out, ref = Path(args.out), Path(args.ref)
    bad = 0
    n = 0
    for f in sorted((out / "records").glob("*__own__seed*.json")):
        cell, tag, _, seed = f.stem.split("__")
        g = ref / "records" / f"{cell}__{tag}__{cell}__{seed}.json"
        if not g.exists():
            print(f"{f.stem}: no reference record {g.name}")
            bad += 1
            continue
        a = json.loads(f.read_text())["episodes"]
        b = json.loads(g.read_text())["episodes"]
        n += 1
        if a == b:
            print(f"{f.stem}: IDENTICAL ({len(a)} games)")
        else:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"{f.stem}: DIFFERS (first at game {first + 1}: {a[first] if first < len(a) else None} "
                  f"vs {b[first] if first < len(b) else None})")
            bad += 1
    print(f"{n - bad if n >= bad else 0} / {n} identical")
    return 1 if bad or not n else 0


def cmd_report(args) -> int:
    out = Path(args.out)
    rows = _records(out)
    for it in args.extra or []:
        name, _, rest = it.partition("=")
        ref, _, ref_arm = rest.rpartition(":")
        rows += [r | {"arm": name} for r in _records(Path(ref), lambda c, a, ra=ref_arm: a if a == ra else None)
                 if (r["cell"], r["seed_tag"]) in {(x["cell"], x["seed_tag"]) for x in rows}]
    agg = aggregate(rows)
    steps: dict = {}
    for r in rows:
        s = steps.setdefault((r["cell"], r["seed_tag"], r["arm"]), [0, 0])
        s[0] += r["steps"]; s[1] += r["valid"] or 0
    reach = {k: reach_wins(v) for k, v in _policies(args.reach).items()}
    order = list(ARMS) + sorted({r["arm"] for r in rows} - set(ARMS))
    cells = sorted({k[0] for k in agg})
    lines = ["| Cell | Seed | Arm | W % | L % | D % | W − L | predicted decisions (share) | games |",
             "|---|---|---|---|---|---|---|---|---|"]
    summary = ["", "| Cell | reach | Arm | W % per seed | mean | W − L mean | D = own − arm | Q |",
               "|---|---|---|---|---|---|---|---|"]
    result: dict = {}
    for cell in cells:
        tags = sorted({k[1] for k in agg if k[0] == cell})
        arms = [a for a in order if any((cell, t, a) in agg for t in tags)]
        for t in tags:
            for a in arms:
                v = agg.get((cell, t, a))
                if v is None:
                    continue
                st, va = steps[(cell, t, a)]
                lines.append(f"| {cell} | {t} | {a} | {v['win']:.2f} | {v['loss']:.2f} | {v['draw']:.2f} | "
                             f"{v['wl']:+.2f} | {va} ({va / st:.2f}) | {v['n']} |")
        own = [agg[(cell, t, "own")]["win"] for t in tags if (cell, t, "own") in agg]
        own_m = sum(own) / len(own) if len(own) == len(tags) else None
        rw = reach.get(cell)
        for a in arms:
            vs = [agg[(cell, t, a)] for t in tags if (cell, t, a) in agg]
            m = sum(v["win"] for v in vs) / len(vs)
            wl = sum(v["wl"] for v in vs) / len(vs)
            d = (own_m - m) if own_m is not None and len(vs) == len(tags) else None
            q = ((m - rw) / (own_m - rw)) if (rw is not None and own_m is not None and own_m != rw
                                             and len(vs) == len(tags)) else None
            per = " / ".join(format(v["win"], ".2f") for v in vs)
            result[f"{cell}|{a}"] = dict(mean=m, wl=wl, D=d, Q=q, reach=rw, per_seed=[v["win"] for v in vs])
            summary.append(f"| {cell} | {'—' if rw is None else f'{rw:.2f}'} | {a} | "
                           f"{per} | {m:.2f} | {wl:+.2f} | "
                           f"{'—' if d is None else f'{d:+.2f}'} | {'—' if q is None else f'{q:.2f}'} |")
    text = "\n".join(lines + summary)
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="policy × ablation arm evals through eval.py")
    r.add_argument("--policies", nargs="+", required=True, help="CELL=RUN_DIR (repeat a CELL per seed)")
    r.add_argument("--arms", nargs="+", default=[a for a in ARMS if not a.startswith("noop")])
    r.add_argument("--context-policies", nargs="*", help="CELL=RUN_DIR, played with --context-arms")
    r.add_argument("--context-arms", nargs="*", default=["own", "all-flat", "pred-stay"])
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    r.add_argument("--episodes", type=int, default=1000)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--python", default=sys.executable)
    r.add_argument("--out", required=True)
    r.add_argument("--block", choices=sorted(BLOCK_KEYS), default="pred",
                   help="which block's switch the arms set (pred: predicted_reply_ablate; "
                        "oracle: princess_reply_ablate)")
    s = sub.add_parser("same", help="own records vs a pred_share.py run's own-predictor records, game for game")
    s.add_argument("out")
    s.add_argument("--ref", default=None)
    s.add_argument("--run-evals", action="store_true",
                   help="compare with each policy's stored own-eval records (run evals/)")
    rep = sub.add_parser("report", help="the policy × arm table")
    rep.add_argument("out")
    rep.add_argument("--reach", nargs="*", help="CELL=REACH_RUN_DIR (repeat per seed)")
    rep.add_argument("--extra", nargs="*", help="NAME=REF_DIR:ARM, e.g. null=runs/analysis/pred_share_1207:null")
    rep.add_argument("--json", default=None)
    args = p.parse_args(argv)
    return {"run": cmd_run, "same": cmd_same, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
