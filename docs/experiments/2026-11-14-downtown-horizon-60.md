# Downtown horizon: does a 60-round cap change the never-met draws?

Date: 2026-11-14 · Status: in-progress
Git: megamek-gym `2f94c57` (+ this entry's configs), megamek `984a23338e`

## Hypothesis

The mirror survey's Downtown draws for the slow units are "never met" games: 40 rounds at 7–8 hexes
with no shot fired, both sides holding out of each other's line of sight
([2026-11-12-mirror-survey.md](2026-11-12-mirror-survey.md), follow-up 2026-11-13). The Grasslands
E/W test showed the horizon is not binding for the *approach* (contact across 32 hexes), but
Downtown's standoff is a different mechanism — the agent has learned that stepping into the open
against a hidden opponent is worse than waiting out the clock for a draw (`draw_penalty 0.5` vs an
expected exchange it loses). Two things a longer clock could change: (a) at eval time only, a
40-round policy given 60 rounds — if the standoff is a learned "wait for truncation" it stays a
standoff and the draw share does not move; (b) trained at 60 rounds, waiting costs 50 % more
shaping-free rounds per episode, which may or may not be enough to make closing the better policy.
Expectation: (a) draws stay ~unchanged (the never-met share is a positional equilibrium, not a clock
artefact); (b) small or no gain — the stalemate is a line-of-sight / firing-control problem, and the
fix is Future Goals 4 / 5, not the horizon. A large gain under (b) would send the survey back to a
longer cap on building boards instead.

## Setup

- Configs: `configs/downtown60/treb_downtown_r60.yaml`, `configs/downtown60/hbk_downtown_r60.yaml` —
  the survey's `configs/mirror_survey/<unit>_downtown.yaml` with `max_game_rounds: 60` and a new
  `exp_name` (`cnn-mir-<unit>-downtown60-reach`); recipe, seed 9401 and 3M steps unchanged.
- Baselines: `cnn-mir-treb-downtown-reach__9401__20261113_041810` (greedy 46.3, 35 % draws, 19.6 r)
  and `cnn-mir-hbk-downtown-reach__9401__20261113_094223` (31.2, 48 % draws, 24.3 r).
- Arms: (a) the two 40-round checkpoints evaluated under the 60-round configs (`--config`, eval
  seeds 1 / 2); (b) the two 60-round training runs with their chained evals (seeds 1 / 2, 60 rounds).
  Draw share and mean rounds decide it, not the win % alone: a 60-round eval of the same policy with
  the same draw share means the stalemate is positional.
- Queue: `configs/queue_transfer_downtown60.yaml` (the two training runs lead; the rest of the file
  is [2026-11-14-cross-board-transfer.md](2026-11-14-cross-board-transfer.md)), inbox file
  `94-transfer-downtown60.yaml`.

## Runs

<!-- dated progress lines from the watcher; table at close-out -->

- 2026-11-14 19:09 UTC — dispatched as inbox file `94-transfer-downtown60.yaml`, queue
  `runs/queue__20261114_190911`. Runs `cnn-mir-treb-downtown60-reach__9401__20261114_190912` and
  `cnn-mir-hbk-downtown60-reach__9401__20261114_190915` started with the four 60-round evals of the
  40-round checkpoints beside them.
- 2026-11-14 19:57 UTC — arm (a), Trebuchet: the 40-round checkpoint under a 60-round cap draws
  **709 / 2000 — the same 35 %** as at 40 rounds (709 / 2000 in the survey), greedy 43.2 / 45.5 vs
  47.2 / 45.4; mean game length 26.5 vs 19.6 rounds because the drawn games now run to 60. The
  standoff is positional: given 20 more rounds, neither side moves into sight.
- 2026-11-14 20:05 UTC — arm (a), Hunchback: 963 / 2000 draws at 60 rounds vs 950 / 2000 at 40
  (48 % both ways), greedy 30.3 / 30.4 vs 32.1 / 30.3, mean length 34.2 vs 24.3 rounds. Same answer
  as the Trebuchet: the extra 20 rounds change nothing but the length of the drawn games.
- 2026-11-15 01:08 UTC — `cnn-mir-hbk-downtown60-reach__9401__20261114_190915` finished: 5h58,
  139 SPS, sampled train win 18.9 % (rolling 22.0 %) vs 19.9 % for the 40-round survey run. Evals
  (seeds 1 / 2, 60 rounds) chained.
- 2026-11-15 01:33 UTC — `cnn-mir-treb-downtown60-reach__9401__20261114_190912` finished: 6h25,
  129 SPS, sampled train win 38.0 % (rolling 44.0 %) vs 35.1 % for the 40-round survey run. Evals
  chained.

## Results

| Arm | Checkpoint | Rounds cap | Greedy per eval seed | W / L / D | Rounds |
|---|---|---|---|---|---|
| Trebuchet baseline (survey) | `cnn-mir-treb-downtown-reach__9401__20261113_041810` | 40 | 47.2 / 45.4 | 926 / 365 / 709 | 19.6 |
| Trebuchet 40-round policy, 60-round eval | same | 60 | 43.2 / 45.5 | 887 / 404 / 709 | 26.5 |
| Trebuchet trained at 60 | `cnn-mir-treb-downtown60-reach__9401__*` | 60 | | | |
| Hunchback baseline (survey) | `cnn-mir-hbk-downtown-reach__9401__20261113_094223` | 40 | 32.1 / 30.3 | 624 / 426 / 950 | 24.3 |
| Hunchback 40-round policy, 60-round eval | same | 60 | 30.3 / 30.4 | 607 / 430 / 963 | 34.2 |
| Hunchback trained at 60 | `cnn-mir-hbk-downtown60-reach__9401__*` | 60 | | | |

## Conclusion

## Next steps
