# Downtown horizon: does a 60-round cap change the never-met draws?

> **Bottom line** — *Downtown horizon at 60 rounds* · kind `experiment` · verdict `rejected`
> **Q:** Are the survey's Downtown never-met draws an artefact of the 40-round cap?
> **A:** No: the same policies draw as often with 20 more rounds, and retraining at 60 leaves the Trebuchet unchanged (47.0) and makes the Hunchback wait more (25.1 vs 31.2). The standoff is positional, about line of sight.

Date: 2026-11-14 · Status: concluded (2026-11-15)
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
- 2026-11-15 02:35 UTC — all four arm (b) evals in (table below). Entry concluded; the transfer
  evals in the same queue file continue.

## Results

| Arm | Checkpoint | Rounds cap | Greedy per eval seed | W / L / D | Rounds |
|---|---|---|---|---|---|
| Trebuchet baseline (survey) | `cnn-mir-treb-downtown-reach__9401__20261113_041810` | 40 | 47.2 / 45.4 | 926 / 365 / 709 | 19.6 |
| Trebuchet 40-round policy, 60-round eval | same | 60 | 43.2 / 45.5 | 887 / 404 / 709 | 26.5 |
| Trebuchet trained at 60 | `cnn-mir-treb-downtown60-reach__9401__20261114_190912` | 60 | 47.2 / 46.7 | 939 / 386 / 675 | 25.4 |
| Hunchback baseline (survey) | `cnn-mir-hbk-downtown-reach__9401__20261113_094223` | 40 | 32.1 / 30.3 | 624 / 426 / 950 | 24.3 |
| Hunchback 40-round policy, 60-round eval | same | 60 | 30.3 / 30.4 | 607 / 430 / 963 | 34.2 |
| Hunchback trained at 60 | `cnn-mir-hbk-downtown60-reach__9401__20261114_190915` | 60 | 24.3 / 25.8 | 501 / 248 / 1251 | 43.2 |

Greedy = `eval.py --deterministic --num-episodes 1000`, eval seeds 1 / 2; W / L / D over the 2,000
games; Rounds = mean game length. The 60-round rows are evaluated under the 60-round cap.

- **Arm (a), same policy, longer clock:** the draw count does not move — Trebuchet 709 → 709,
  Hunchback 950 → 963 of 2,000. Every game that was a draw at 40 rounds is still a standoff at 60;
  the only change is that those games now last 60 rounds (mean length 19.6 → 26.5 and 24.3 → 34.2).
- **Arm (b), trained at 60:** the Trebuchet reproduces its 40-round result (47.0 vs 46.3 greedy,
  34 vs 35 % draws; training curve 38.0 vs 35.1 % sampled). The Hunchback gets *worse*: 25.1 vs
  31.2 greedy with the draw share up from 48 to 63 % and losses down from 21 to 12 % — with more
  clock to burn, the policy that waits out the opponent is rewarded more often (a draw at −0.5 beats
  the exchange it expects to lose), so it waits more. Mean length 43 rounds: the drawn games fill
  the cap, the decided ones are as short as before.
- Train time 6.0–6.4 h at 129–139 SPS for the same 3M steps (vs 4.1–4.9 h at 170–201 SPS in the
  survey) — the box was carrying eight lanes, and longer episodes mean fewer resets per step.

## Conclusion

**The 40-round cap is not what makes Downtown draw.** Both predictions held: a 40-round policy given
60 rounds draws exactly as often (arm a), and training with the longer cap buys nothing (Trebuchet)
or makes the standoff *more* attractive (Hunchback, 48 → 63 % draws). The never-met games are a
positional equilibrium — two units out of each other's line of sight, each having learned that
stepping into the open against a hidden opponent is worse than the draw — and more rounds just give
that equilibrium more time to sit. Together with the Grasslands E/W result (the horizon is not
binding on the approach either) this closes the "deployment / horizon" branch of the Downtown
diagnosis: the lever is what happens when the units *do* meet between buildings — firing control
and melee (Future Goals 4 / 5) — and, on the movement side, a reason to take the first shot at bad
odds that the current expected-damage shaping plus −0.5 draw penalty does not provide. The survey's
40-round, N/S protocol stands; no BASELINES column changes.

## Next steps

1. Do not revisit the cap or the deployment distance for Downtown; the remaining Downtown headroom
   is firing control / melee, per the Project Goal sequencing.
2. If a movement-only probe is wanted first: the draw penalty is the only knob that prices the
   standoff. The 2026-10-20 Preta battery found `draw_penalty 1.0` and a per-round time cost did not
   help *that* unit (its draws were slow attrition, not standoffs); on a never-met board the
   mechanism is different, so a Trebuchet Downtown `draw_penalty: 1.0` arm (one run, ~5 h) would say
   whether pricing the draw as a loss makes the agent close. Low priority — it would most likely
   trade draws for losses, as raising the win/loss scale did in the reward-shaping battery.
3. The Hunchback's response (waiting more when given more time) is a clean example of the
   shaping-vs-outcome gap for the write-up of the firing-control motivation.
