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

## Setup

- Configs: `configs/reply_mirwood_on_s{1,2,3}.yaml` (seeds 9401–9403),
  `configs/reply_preta_on_s{1,2,3}.yaml` (seeds 9501–9503): the 2026-10-07
  baseline configs plus `princess_reply_channels: true`. Fresh off controls
  on the current code: `configs/reply_mirwood_off_s1.yaml`,
  `configs/reply_preta_off_s1.yaml` (seed 1 of each) — a drift check against
  the 2026-10-07 checkpoints, which were trained at `4b063cb`.
- Queue: `configs/queue_reply_woodland.yaml`, run on the remote box via the
  inbox (4 lanes unless the lane calibration of the same night says
  otherwise; see Runs). Each run carries two dependent evals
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

<!-- then: poetry run python experiments.py md 'runs/cnn-*-reply__*' --eval -->

## Results

## Conclusion

## Next steps
