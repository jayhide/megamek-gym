# Desert follow-up: seed replication + elevation scaling

> **Bottom line** — *Desert elevation follow-up* · kind `experiment` · verdict `rejected`
> **Q:** Was the desert wrapper-on outlier seed noise, elevation scaling, or channel suppression?
> **A:** The +17.6 outlier did not replicate (68.0 vs 65.2: a small real +2.8). Board-max elevation scaling rejected (63.4). Defaults unchanged.

Date: 2026-09-01 · Status: concluded (2026-09-01)
Git: megamek-gym (hashes in each run's `run.json`; includes `elevation_scale` config option), megamek `—` (no Java changes)

## Hypothesis

Follow-up to [2026-08-31-remove-obs-normalization.md](2026-08-31-remove-obs-normalization.md),
where the wrapper-on arm won desert/expected by +17.6 end-of-training win% (and
critic EV 0.60 vs 0.41) while every other pair was a tie or wrapper-off win.

Measured mechanism context: the wrapper **erases static terrain channels**
(constant per hex → running mean converges to the value; |x| ≈ 0.0005 after 400
steps) and amplifies dynamic channels (values up to ±6). So the desert win came
from one of:

1. **Seed noise** — n=1 per cell; PPO runs bifurcate.
2. **Static-channel suppression** — static terrain channels are redundant with
   the per-destination dynamic channels and act as noise.
3. **Dynamic-channel amplification** — standardized elevation-advantage /
   distance channels help on the board where elevation dominates tactics.

Three arms, 3 fresh seeds each (9101/9102/9103), desert/expected config:

- **off** — wrapper off, fixed /10 elevation (current default). Prediction under
  (1): mean ≈ the on-arm mean.
- **on** — `normalize_obs: true`. Prediction under (2)/(3): mean clearly above off.
- **elev** — wrapper off, `elevation_scale: board_max` (elevation and
  elevation-advantage features divided by the board max, 7, instead of 10 —
  a fixed-scaling amplification of the elevation facet of (3)). If elev ≈ on >
  off, better fixed scaling captures the wrapper's benefit without its costs;
  if elev ≈ off < on, the benefit lies in suppression (2) or in channels other
  than elevation.

The completed 2026-09-01 pair (seed 555601805) joins the off/on arms as a 4th
seed in analysis.

## Setup

- Configs: `configs/desert_rep_{off,on,elev}_s{1,2,3}.yaml`
- Queue: `configs/queue_desert_followup.yaml`
  (`poetry run python train_queue.py configs/queue_desert_followup.yaml --parallel 2`)
- Base: `configs/nonorm_desert_expected.yaml` (Trebuchet mirror, Desert
  Mountain 2, expected reward, randomize_start+swap sides, 3M steps)
- Metric: mean `rolling_win_pct` over final 20% of steps (per
  2026-08-31 lesson: cumulative win rate understates end-of-training skill),
  plus final explained variance.
- New code: `elevation_scale` config option ("fixed" default | "board_max"),
  threaded through all elevation features (ch0, ch17/23 elev advantage, unit
  elev_at_hex, tactical relative_elev, hierarchical/flat dest features).

## Runs

Queue `runs/queue__20260901_144142`, 9/9 succeeded. End win = mean
`rolling_win_pct` over final 20% of steps; EV = mean explained variance over
final 20% of updates.

| Arm | s9101 | s9102 | s9103 | Mean (spread) | EV mean | Prior seed 555601805 |
|---|---|---|---|---|---|---|
| off (wrapper off, /10) | 64.9 | 65.0 | 65.7 | **65.2** (0.8) | 0.409 | 65.2 |
| on (`normalize_obs`) | 68.3 | 68.0 | 67.8 | **68.0** (0.6) | 0.411 | 82.8 (EV 0.60) |
| elev (`board_max`) | 64.7 | 61.7 | 63.8 | **63.4** (3.0) | 0.402 | — |

## Results

Seed variance in this setup is tiny — under 1 point within the off and on
arms (off is 65.2 across *four* seeds: 64.9/65.0/65.7/65.2). That makes three
findings decisive:

1. **The +17.6 outlier did not replicate.** The 82.8% wrapper-on run sits ~14
   points above its own arm's tight fresh-seed cluster (67.8–68.3). It was a
   rare bifurcation — that run found a substantially better policy (its EV 0.60
   was a property of the policy it found, not of the wrapper; fresh wrapper-on
   seeds all sit at the same ~0.41 EV plateau as everything else, consistent
   with the transition-noise ceiling from the critic head probe).
2. **The wrapper does carry a small, reproducible benefit on desert:** +2.8
   points (68.0 vs 65.2, non-overlapping ranges). Since the wrapper erases
   static terrain channels and amplifies dynamic ones, and (3) below rules out
   the elevation facet, the benefit lies in static-channel suppression and/or
   amplified non-elevation dynamic channels.
3. **`elevation_scale: board_max` is rejected** — 63.4 vs 65.2, at best no
   help and likely a mild harm, with the widest within-arm spread. Amplifying
   elevation via fixed scaling does not capture the wrapper's benefit.

## Conclusion

The desert outlier was a policy-basin lottery ticket, not a normalization
effect of that size. Underneath it, the wrapper has a real but small (+2.8)
edge on this one board — while costing −8.6 on vs-hunchback/actual and tying
elsewhere (2026-08-31 experiment) — so **wrapper-off stays the default**, and
**`elevation_scale` keeps `"fixed"` as its default** (the field remains as an
ablation switch). The remaining interesting thread is *why* suppressing static
terrain channels helps on desert: they may act as noise the conv has to learn
to ignore.

## Next steps

- **Static terrain channel ablation** (added to BACKLOG): wrapper off, zero out
  channels 0–6 (+29) — if it recovers the +2.8 on desert without regressing
  Woodland matchups, drop or gate the static channels.
- Critic-side work continues per BACKLOG: `vf_coef: 0.25` A/B (shared-encoder
  gradient interference), per the critic head probe's findings.
