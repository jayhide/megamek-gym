# Princess-reply channels on the Woodland matchups (mirror + Preta vs Hunchback)

Date: 2026-11-09 · Status: in-progress
Git: megamek-gym `bdbab8b`, megamek `840699c` (no Java changes)

## Hypothesis

The [desert experiment](2026-10-22-princess-reply-feature.md) confirmed the
four per-destination Princess-reply channels on Desert Mountain 2: +13.4
greedy points on the mirror and +8.2 vs the Hunchback, every on-seed above
every off-seed. Two questions remain before the channels become the project
default everywhere:

1. **Does the gain carry to Woodland?** Desert is open terrain with
   elevation; Woodland is the project's reference board (cover, woods
   movement cost, short LOS). The reply hex is less predictable where woods
   break LOS, so the channels could be worth less — or more, since the
   post-reply LOS bit is exactly what cover decisions need. Expectation: a
   smaller but clear gain on the Woodland mirror (baseline 78.8 ± 1.9
   greedy, [2026-10-07](2026-10-07-woodland-baseline-preta-testbed.md)).

2. **Does it change how the Preta closes?** Preta vs Hunchback draws ~50%
   under every objective tried ([2026-10-20](2026-10-20-preta-objective.md)):
   the policy dances at 4–9 hexes, legs the Hunchback when it can, and never
   converts. The oracle probe under a 25-round cap found no per-decision
   regret there, so movement alone cannot convert *given the current
   observation*. The reply channels change the observation: the agent sees
   where the Hunchback will be at firing time for each candidate hex, which
   is the information a kite-at-10-13 policy needs (stay outside the AC/20's
   9, inside the Snub PPC's 13). On desert vs Hunchback the channels traded
   losses for draws (draws 2.3 → 8.8%), so the direction here is open.
   Expectation: greedy win rate up a few points; the interesting read is the
   W/L/D split and game length, not the win rate alone. Baseline greedy
   42.3 / 7.8 / 49.8, 34 rounds.

A null on both would mean the desert gain is board-specific (elevation / LOS
geometry) and the default should stay per-board.

**Framing revised mid-experiment (2026-11-09, after the training curves
separated):** the reply channels are an oracle of *this opponent's* decision
procedure. Princess is deterministic, so the sim can hand the agent her exact
reply; a different opponent (another bot, a self-play copy, a human) has no
such oracle, and a policy that leans on the channel would meet a feature that
is simply wrong. The project's long-term goal is a generalized policy
(`CLAUDE.md` "Project Goal"), so whatever this experiment finds, the channels
stay **off by default**. What it measures is still valuable: the value of
*perfect* reply knowledge — an upper bound on how much of the Preta plateau
was an information gap about the opponent's response rather than a movement
ceiling — which tells us whether opponent prediction is the skill worth
learning by generalizable means (enemy reachable set, an auxiliary prediction
head, a privileged critic; see the BACKLOG rows added with this revision).
The default flip of 2026-11-08 (`princess_reply_channels: true` in
`default.yaml` and the reference configs) was reverted the same day. The
companion probe [2026-11-10-reply-robustness.md](2026-11-10-reply-robustness.md)
evaluates these checkpoints against a randomized Princess to see how much of
the gain is oracle-reading.

## Setup

- Configs: `configs/reply_mirwood_on_s{1,2,3}.yaml` (seeds 9401–9403),
  `configs/reply_preta_on_s{1,2,3}.yaml` (seeds 9501–9503): the 2026-10-07
  baseline configs plus `princess_reply_channels: true`. Fresh off controls
  on the current code: `configs/reply_mirwood_off_s1.yaml`,
  `configs/reply_preta_off_s1.yaml` (seed 1 of each) — a drift check against
  the 2026-10-07 checkpoints, which were trained at `4b063cb`.
- Queue: `configs/queue_reply_woodland.yaml`, run on the remote box via the
  inbox (8 lanes, the result of the lane calibration of the same night; see Runs). Each run carries two dependent evals
  (`eval.py --deterministic --num-episodes 1000`, seeds 1 and 2).
- Baselines: `cnn-mir-woodland__940{1,2,3}` and `cnn-preta-hb-woodland__950{1,2,3}`
  (2026-10-07). Their original evals (200 games) predate the eval seeding
  fix of 2026-10-22, so they are re-evaluated on the workstation with the
  same seeded 1,000-episode protocol (`runs/<run>/evals/eval_20261108_*.json`,
  label "woodland off baseline, seeded 1000").
- Decision: pooled 2,000 greedy episodes per checkpoint, 3 on-seeds vs 3
  off-seeds per matchup. Confirmed when every on-seed beats every off-seed
  (as on desert); otherwise judged on pooled mean ± seed spread. For the
  Preta, report W/L/D and average rounds as well.
- Secondary: two `kind: oracle` probes on the desert reply-on seed-9201
  checkpoint (100 games each, agent-drive regret and oracle-drive win rate,
  `--no-facing-alts`, seed 3) to measure how much search-time headroom the
  channels left on desert (was 87 vs 67 greedy before them).

## Runs

Seeded re-evaluation of the 2026-10-07 off baselines (workstation, 2026-11-08,
2 × 1,000 deterministic episodes, seeds 1 and 2; `runs/<run>/evals/eval_202611*.json`):

| baseline | greedy win % | W / L / D | avg rounds |
|---|---|---|---|
| `cnn-mir-woodland__9401` | 78.2 | 78.2 / 20.8 / 1.0 | 8.2 |
| `cnn-mir-woodland__9402` | 78.5 | 78.5 / 20.8 / 0.8 | 8.2 |
| `cnn-mir-woodland__9403` | 79.6 | 79.6 / 19.8 / 0.6 | 8.1 |
| `cnn-preta-hb-woodland__9501` | 41.8 | 41.8 / 9.7 / 48.5 | 33.8 |
| `cnn-preta-hb-woodland__9502` | 39.4 | 39.4 / 9.8 / 50.8 | 34.1 |
| `cnn-preta-hb-woodland__9503` | 35.7 | 35.7 / 10.0 / 54.3 | 34.5 |

Mirror 78.8 ± 0.7 (matches the unseeded 200-game figure of 78.8 ± 1.9);
Preta 39.0 ± 3.1 win, 51.2 draw (the 200-game figures were 41.0 / 8.8 / 50.2).
These are the comparison targets; the fresh off controls in the queue check
that the current code still reproduces them.

Launched 2026-11-09 08:44 UTC on the box as inbox file `40-reply-woodland.yaml`,
queue `runs/queue__20261109_0844*`, **8 lanes** (the first queue at the
calibrated lane count, [remote-compute.md](../remote-compute.md) step 6): all
eight training runs started together, so no wave structure. Expected ~11–12 h
for the reply arms at ~70 SPS per lane, the off controls earlier; evals and
the two oracle probes fill lanes as runs finish.

Progress log (box clock, UTC):

- 10:43 — all 8 lanes running, no flags (RAM 22/125 GB, load 76/32). ETAs slower than
  planned: off controls ~24% (finish ~17:00), Preta reply ~16% (~21:00), mirror reply
  ~10% (~03:45 next day, ~19 h total vs the 11–12 h estimate; the mirror runs
  step slower than the Preta runs on the same lane budget).
- 12:43, 14:43, 16:43 — no change, no flags. Per-lane SPS at 8 lanes: off 97–100,
  Preta reply 66, mirror reply 41–42 (the mirror reply run is ~2.4× its off
  control, vs ~1.7× predicted from the desert calibration — the reply cost scales
  with the *opponent's* candidate paths, and the Trebuchet (5/8) has far more
  than the Hunchback (4/6)).
- 17:02 — `cnn-preta-hb-off__9501` SUCCESS, 8 h 17, training win 24.3% (89,890 games).
- 17:19 — `cnn-mir-woodland-off__9401` SUCCESS, 8 h 35, training win 65.3% (361,239 games).
- 18:05–18:23 — off-control evals (greedy, 1,000 episodes, `latest.pt` = update
  600 of 616 — the trainer only saves on `save_interval` boundaries, so every
  run in this and the October comparison is evaluated at update 600): Preta
  off seed 1 39.5 / 9.9 / 50.6 (34.3 rounds), seed 2 40.9 / 9.2 / 49.9 (33.6);
  mirror off seed 1 75.7 / 23.7 / 0.6 (8.1 rounds). Preta reproduces the
  October baseline (39.0 win / 51.2 draw); the mirror control is ~3 points
  under the 78.8 ± 0.7 baseline — one seed, check seed 2 before reading
  anything into it.
- 18:38 — mirror off seed 2 eval 77.8 / 21.3 / 0.9 (8.0 rounds); pooled mirror off
  control 76.8 vs the 78.8 ± 0.7 October baseline (~2 points under, ~2 SE of a
  2,000-episode pool — borderline, no action; the Preta control reproduced exactly).
  The two desert oracle probes took the freed lanes (18:38 UTC); 6 training lanes
  running, Preta reply 79% (finish ~21:20), mirror reply 50% (~04:45).
- 20:43 — no change, no flags (RAM 23/125 GB, load 64/32). Preta reply 93% (finish
  ~21:35), mirror reply 58% (~05:15); both oracle probes still running.
- 21:36 — `cnn-preta-hb-reply__950{1,2,3}` all SUCCESS, 12 h 52–53 each (64 SPS at 6
  training lanes + 2 probes). Cumulative training win 37.5 / 37.4 / 37.4% over ~92k
  games each (W/L/D ≈ 37 / 18 / 44) vs 24.3% (W/L/D 24 / 20 / 56) for the off control —
  the reply arms lose at about the same rate and convert ~12 points of draws into
  wins. Rolling win over the last window 42–44%. Evals seeds 1 and 2 started into the
  freed lanes (3 running, 3 waiting on the probes). 22:43 tick: no flags, RAM 15/125 GB,
  load 83/32; mirror reply 67% (finish ~05:20).
- 23:05–00:10 (Nov 10) — all six Preta reply evals SUCCESS (~1 h 27 each, greedy, 1,000
  episodes, `latest.pt` = update 600). W / L / D and avg rounds: 9501 s1 55.2 / 8.7 / 36.1
  (32.6), s2 56.1 / 6.9 / 37.0 (32.5); 9502 s1 54.4 / 6.9 / 38.7 (32.8), s2 56.0 / 8.7 / 35.3
  (32.0); 9503 s1 53.6 / 9.3 / 37.1 (32.5), s2 53.3 / 8.6 / 38.1 (32.7). Pooled 54.8 win /
  8.2 loss / 37.0 draw vs the 39.0 / 9.8 / 51.2 October baseline and 40.2 / 9.6 / 50.2 fresh
  control: +15 win points, every reply eval (min 53.3) above every off eval (max 41.8),
  losses unchanged, games ~1.5 rounds shorter. 00:43 tick: no flags, RAM 15/125 GB, load
  45/32; 5 lanes busy (mirror reply 77%, finish ~05:20; two oracle probes).
- 01:03 / 02:05 (Nov 10) — both desert oracle probes on `cnn-desert-reply__9201`
  SUCCESS (6 h 40 agent-drive, 7 h 26 oracle-drive; 100 games, k 8, 4 random, 32
  rollouts, rescored, seed 3, ~88 s/decision at 6 workers). Agent-drive live 94 / 4 / 2
  (16.1 rounds), mean rescored regret 0.0037, median 0, 3.3% of decisions > 0.1.
  Oracle-drive live 91 / 6 / 3 (18.2 rounds), regret 0.0028. The 1-ply search no longer
  adds anything on desert: before the channels it lifted the same recipe from 67 to 87
  ([2026-09-03](2026-09-03-search-oracle.md)); with the reply encoded the policy's own
  greedy play (90.7 eval, 94 here) already sits at the oracle's ceiling. The search-time
  headroom was the reply information, as the desert entry supposed. 02:43 tick: no
  flags, RAM 10/125 GB, load 40/32; 3 lanes busy, mirror reply 92–93% (finish ~04:10).
- Training curves at matched steps (sampled policy, 300k-step buckets, read
  from the synced event files at 16:50): Preta reply-on seeds 41–43% win /
  45–47% draw at 1.8–2.1M steps vs 29–30% / 56–58% for all four off runs — the
  gain comes out of the draw column, from ~300k steps on, 3/3 seeds above 4/4
  controls. Mirror reply-on 68–71% at 1.2–1.5M vs 67–71% for the off runs: no
  visible separation. Both fresh off controls track their October counterparts
  bucket for bucket (no code drift).

<!-- then: poetry run python experiments.py md 'runs/cnn-*-reply__*' --eval -->

## Results

## Conclusion

## Next steps
