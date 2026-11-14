# Cross-board transfer of the mirror-survey checkpoints

Date: 2026-11-14 · Status: in-progress
Git: megamek-gym `2f94c57` (+ this entry's configs), megamek `984a23338e`

## Hypothesis

The reach-on recipe trains one policy per unit × board pairing
([BASELINES.md](BASELINES.md), 30 checkpoints). The Project Goal wants a policy that plays well on
*any* board, so the question is how much of each scoreboard cell is the board it was trained on.
Expectation: transfer among the four 16×17 boards loses some points (the Woodland / BattleForce 2 /
Desert checkpoints should be close to interchangeable, Downtown is a different game), and the
Grasslands 32×17 checkpoints transfer in both directions because the conv heads are board-size
agnostic (`load_spatial_agent` builds the agent at the eval board's size; verified locally on
3-episode smokes in both directions before dispatch). A checkpoint that collapses off its own board
(e.g. a 16×17 agent that never learned to close across 32 hexes) would mean the recipe is learning
the board's geometry, not the unit's play, and that multi-board training (Future Goal 2, starting-
location variety, extended to boards) comes before firing control in the recipe sequence.

## Setup

- Checkpoints: the 30 survey runs `runs/cnn-mir-<unit>-<board>-reach__9401__*/checkpoints/latest.pt`
  (the completed one per pairing; run ids in the per-pairing table of [BASELINES.md](BASELINES.md)).
- Evals: each checkpoint on the other four boards, `eval.py --config configs/mirror_survey/<unit>_<dst>.yaml
  --deterministic --num-episodes 1000 --seed 1` — the target board's own survey config, so the unit,
  deployment zones, 40-round cap and reach channels are the survey's; only the weights come from
  another board. 120 evals, one eval seed each (the ±1-point eval noise is far below the transfer
  effects of interest; the own-board cells have two seeds in BASELINES).
- Records land in the *source* run's `evals/` with `args.config` set to the target config;
  `tools/analysis/survey_table.py` skips such records so the own-board scoreboard stays clean.
- Queue: `configs/queue_transfer_downtown60.yaml` (shared with
  [2026-11-14-downtown-horizon-60.md](2026-11-14-downtown-horizon-60.md), whose two training runs
  lead the file), dispatched as inbox file `94-transfer-downtown60.yaml`. No code change on the box.

## Runs

<!-- dated progress lines from the watcher; table at close-out -->

- 2026-11-14 19:09 UTC — dispatched as inbox file `94-transfer-downtown60.yaml`, queue
  `runs/queue__20261114_190912` (8 lanes). The six eval lanes started on the four 60-round Downtown
  evals and the Preta → Grasslands transfers; the two Downtown 60-round training runs hold the other
  two lanes for ~5 h, so the 120 transfer evals share six lanes until then (~14 min each on average
  in the survey; the Grasslands-target and light-unit evals run 30–45 min).

## Results

<!-- 6 unit tables: trained-on (rows) × evaluated-on (columns), diagonal from BASELINES -->

## Conclusion

## Next steps
