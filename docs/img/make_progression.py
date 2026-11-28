"""Regenerate the README training-progression figures from one training run.

    # 1. measure: greedy win % of a ladder of the run's checkpoints (+ random moves)
    poetry run python docs/img/make_progression.py eval --matchup preta_hb --run runs/<demo run>
    # 2. draw: learning curve + side-by-side game replays at the stages (light + dark)
    poetry run python docs/img/make_progression.py draw --matchup preta_hb --run runs/<demo run>

A matchup (`MATCHUPS`) is a demo run config under configs/demo/ (the scoreboard recipe with a
checkpoint every 4 updates). `eval` writes docs/img/progression_<matchup>.json (run name,
commit, win rates, replay seeds), which is checked in; `draw` writes
progression_<matchup>_curve_<theme>.png, progression_<matchup>_<theme>.gif (the stages side by
side) and trained_<matchup>_<theme>.gif (the final policy alone) and needs the run's checkpoints only for the replays
(`--curve-only` skips them). Evaluation: `eval.py --deterministic`, EPISODES seeded episodes,
eval seed 1, each checkpoint on its own saved config.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
REPO = OUT.parent.parent
EPISODES = 1000
LABEL = "demo progression"

# Per matchup: the demo config, the chart's wording, the stages shown as replay panels
# (training steps, nearest saved checkpoint; 0 = random moves), how many games each panel
# plays and the replay frame rate.
MATCHUPS = {
    "treb_mirror": dict(config="configs/demo/treb_woodland_progression.yaml",
                        what="Trebuchet mirror on Woodland", trained="Trained agent vs Princess",
                        stages=[0, 20_000, 100_000, 3_000_000], games=1, fps=9),
    "preta_hb": dict(config="configs/demo/preta_hb_progression.yaml",
                     what="Preta vs Hunchback on Woodland",
                     trained="Trained Preta vs Hunchback",
                     stages=[0, 20_000, 100_000, 3_000_000], games=1, fps=12),
}
M = {}       # the selected matchup's entry (+ "name", "data"), set in main()

# Games every panel plays, one after another: `games` consecutive seeds. With one game per panel
# (the default: one looping game per stage is easier to take in) the seed is the first one among
# seeds 1..SEED_POOL on which every stage's game ends the way most of its evaluated games do
# (won / lost / drew) and lasts a usual number of rounds for that outcome (the middle half of
# the pool's such games, so no freak early kill). With several, the window is the first one in which every panel wins the
# share of games nearest its measured win rate. The choice is recorded in the data file.
SEED_POOL = 150

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e4e4e4",
                  line="#257de0"),
    "dark": dict(surface="#0d1117", text="#efefef", text2="#9c9c9c", grid="#30363d",
                 line="#338ced"),
}


def checkpoints(run):
    found = []
    for p in (Path(run) / "checkpoints").glob("step_*.pt"):
        found.append((int(re.match(r"step_(\d+)", p.name).group(1)), p))
    return sorted(found)


def ladder(steps):
    """A geometric subset of the saved steps (each about 1.5x the last) plus the final one."""
    picked, nxt = [], 0
    for s in steps:
        if s >= nxt:
            picked.append(s)
            nxt = s * 1.5
    if steps and picked[-1] != steps[-1]:
        picked.append(steps[-1])
    return picked


def nearest(steps, target):
    return min(steps, key=lambda s: abs(s - target))


def _eval(args):
    out = subprocess.run([sys.executable, "eval.py", *args, "--num-episodes", str(EPISODES),
                          "--seed", "1"], cwd=REPO, capture_output=True, text=True)
    m = re.search(r"Win rate:\s+([\d.]+)% \((\d+)W / (\d+)L / (\d+)D\)", out.stdout)
    if not m:
        raise SystemExit(f"eval failed: {' '.join(args)}\n{out.stdout[-2000:]}{out.stderr[-2000:]}")
    return {"win_pct": float(m.group(1)), "wins": int(m.group(2)), "losses": int(m.group(3)),
            "draws": int(m.group(4))}


def cmd_eval(args):
    from concurrent.futures import ThreadPoolExecutor

    run = Path(args.run)
    ckpts = dict(checkpoints(run))
    data = json.loads(M["data"].read_text()) if M["data"].exists() else {}
    if data.get("run") != run.name:
        data = {"run": run.name, "points": {}}
    rec = json.loads((run / "run.json").read_text())
    data["config"] = M["config"]
    data["commit"] = ((rec.get("git") or {}).get("megamek_gym") or {}).get("commit")
    data["episodes"] = EPISODES
    todo = [s for s in ladder(sorted(ckpts)) if str(s) not in data["points"]]
    jobs = {s: ["--checkpoint", str(ckpts[s]), "--deterministic", "--label", LABEL] for s in todo}
    if "0" not in data["points"]:
        jobs[0] = ["--random", "--config", M["config"], "--no-save"]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for step, res in zip(jobs, pool.map(_eval, jobs.values())):
            data["points"][str(step)] = res
            print(f"{step:>9,}  {res['win_pct']:5.1f}%  ({res['wins']}W / {res['losses']}L / "
                  f"{res['draws']}D)")
    data["points"] = dict(sorted(data["points"].items(), key=lambda kv: int(kv[0])))
    M["data"].write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {M['data']}")


def _step_label(step):
    if step == 0:
        return "Untrained"
    if step >= 950_000:
        return f"{step / 1e6:.0f}M steps" if abs(step / 1e6 - round(step / 1e6)) < 0.05 \
            else f"{step / 1e6:.1f}M steps"
    return f"{round(step / 1000)}k steps"


def stage_steps(data):
    steps = sorted(int(s) for s in data["points"] if s != "0")
    return [0 if t == 0 else nearest(steps, t) for t in M["stages"]]


def draw_curve(data, name, t):
    pts = {int(k): v["win_pct"] for k, v in data["points"].items()}
    base = pts.pop(0)
    xs = sorted(pts)
    ys = [pts[x] for x in xs]
    fig, ax = plt.subplots(figsize=(9, 3.0), facecolor=t["surface"])
    ax.set_facecolor(t["surface"])
    ax.axhline(base, color=t["text2"], linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(xs[-1], base + 2.5, f"random moves: {base:.0f}%", color=t["text2"], fontsize=9,
            ha="right", va="bottom")
    ax.plot(xs, ys, color=t["line"], linewidth=2, zorder=3, solid_capstyle="round")
    for s in stage_steps(data)[1:]:
        ax.plot([s], [pts[s]], marker="o", markersize=8, color=t["line"],
                markeredgecolor=t["surface"], markeredgewidth=2, zorder=4)
        ax.annotate(f"{pts[s]:.0f}%", (s, pts[s]), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=10, fontweight="bold", color=t["text"])
        ax.annotate(_step_label(s), (s, pts[s]), textcoords="offset points", xytext=(0, -17),
                    ha="center", fontsize=8.5, color=t["text2"])
    ax.set_xscale("log")
    ax.set_xlim(xs[0] * 0.8, xs[-1] * 1.35)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xticks([t_ for t_ in (10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000)
                   if xs[0] * 0.8 <= t_ <= xs[-1] * 1.35])
    ax.set_xticklabels([_step_label(int(v)).replace(" steps", "") for v in ax.get_xticks()])
    ax.minorticks_off()
    ax.tick_params(colors=t["text2"], labelsize=9, length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("Games won against Princess as training proceeds", fontsize=11,
                 fontweight="bold", color=t["text"], loc="left")
    ax.set_xlabel(f"Training steps (log scale). Greedy play, {data['episodes']:,} seeded games "
                  f"per point, {M['what']}; draws count as not won.",
                  fontsize=8.5, color=t["text2"])
    fig.tight_layout()
    out = OUT / f"progression_{M['name']}_curve_{name}.png"
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    plt.close(fig)
    print(f"wrote {out}")


def play_stage(game_gif, src, seeds, cache, config):
    player, recs = None, []
    for seed in seeds:
        f = cache / f"{Path(src).stem}__seed{seed}.json"
        if f.exists():
            recs.append(json.loads(f.read_text()))
            continue
        player = player or game_gif.Player(src, str(REPO / config))
        recs.append(player.play(seed))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(recs[-1]))
    return recs


def _play_stage_job(job):
    src, seeds, cache, config = job
    sys.path.insert(0, str(REPO / "tools" / "viewer"))
    import game_gif
    return play_stage(game_gif, src, seeds, Path(cache), config)


def pick_seeds(data, sources, game_gif, cache):
    """First window of consecutive seeds whose per-stage wins match the measured win rates."""
    from concurrent.futures import ProcessPoolExecutor   # one process per stage: games seed
    import multiprocessing                                # the global RNGs, so no threads

    pool = list(range(1, SEED_POOL + 1))
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(sources), mp_context=ctx) as ex:
        games = list(ex.map(_play_stage_job, [(src, pool, str(cache), M["config"]) for src in sources]))
    N = M["games"]
    if N == 1:      # one game: each stage's most common outcome
        pts = [data["points"][str(s)] for s in stage_steps(data)]
        want = [max((("WIN", p["wins"]), ("LOSS", p["losses"]), ("DRAW", p["draws"])),
                    key=lambda kv: kv[1])[0] for p in pts]
    else:
        want = [round(N * data["points"][str(s)]["win_pct"] / 100) for s in stage_steps(data)]
    usual = []
    if N == 1:
        for g, t in zip(games, want):
            n = sorted(len(r["rounds"]) for r in g if r["outcome"] == t)
            usual.append((n[len(n) // 4], n[(3 * len(n)) // 4]))
    best = None
    for a in range(SEED_POOL - N + 1):
        if N == 1:      # ... at a usual length for it (middle half of the pool's such games)
            wins = [g[a]["outcome"] for g in games]
            miss = sum(w != t or not lo <= len(g[a]["rounds"]) <= hi
                       for g, w, t, (lo, hi) in zip(games, wins, want, usual))
        else:
            wins = [sum(r["outcome"] == "WIN" for r in g[a:a + N]) for g in games]
            miss = sum(abs(w - t) for w, t in zip(wins, want))
        if best is None or miss < best[0]:
            best = (miss, a, wins)
        if miss == 0:
            break
    miss, a, wins = best
    seeds = pool[a:a + N]
    print(f"replay seeds {seeds[0]}-{seeds[-1]}: per stage {wins}, wanted {want} {usual}")
    return seeds


def draw_replays(data, run, name, cache):
    sys.path.insert(0, str(REPO / "tools" / "viewer"))
    import game_gif

    ckpts = dict(checkpoints(run))
    sources = ["random" if s == 0 else str(ckpts[s]) for s in stage_steps(data)]
    if "replay_seeds" not in data:
        data["replay_seeds"] = pick_seeds(data, sources, game_gif, cache)
        M["data"].write_text(json.dumps(data, indent=1) + "\n")
    records, labels, subs = [], [], []
    for step, src in zip(stage_steps(data), sources):
        records.append(play_stage(game_gif, src, data["replay_seeds"], cache, M["config"]))
        labels.append(_step_label(step))
        win = data["points"][str(step)]["win_pct"]
        subs.append(f"wins {win:.0f}% of {data['episodes']:,} games")
    out = game_gif.render(records, labels, subs, OUT / f"progression_{M['name']}_{name}.gif",
                          theme=name, width_px=1000, fps=M["fps"])
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    # The trained agent alone, larger: the same games as its panel above
    out = game_gif.render(records[-1:], [M["trained"]], subs[-1:],
                          OUT / f"trained_{M['name']}_{name}.gif", theme=name, width_px=460,
                          fps=M["fps"])
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


def cmd_draw(args):
    data = json.loads(M["data"].read_text())
    for name, theme in THEMES.items():
        draw_curve(data, name, theme)
        if not args.curve_only:
            draw_replays(data, Path(args.run), name,
                         Path(args.cache or REPO / "runs" / f"progression_games_{M['name']}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--run", required=True)
    ev.add_argument("--jobs", type=int, default=6)
    ev.set_defaults(fn=cmd_eval)
    dr = sub.add_parser("draw")
    dr.add_argument("--run")
    dr.add_argument("--curve-only", action="store_true")
    dr.add_argument("--cache", default=None,
                    help="directory for the played games (JSON)")
    dr.set_defaults(fn=cmd_draw)
    for p_ in (ev, dr):
        p_.add_argument("--matchup", choices=sorted(MATCHUPS), required=True)
    args = ap.parse_args()
    M.update(MATCHUPS[args.matchup], name=args.matchup,
             data=OUT / f"progression_{args.matchup}.json")
    if args.cmd == "draw" and not args.curve_only and not args.run:
        ap.error("draw needs --run (or --curve-only)")
    args.fn(args)


if __name__ == "__main__":
    main()
