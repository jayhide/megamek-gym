# Predicted-reply follow-ups: the UrbanMech Desert standoff exit, and the predicted-reply step cost

Date: 2026-12-05 · Status: **in progress** — entry, predictions and decision rules committed before any quoted number.
Git: megamek-gym: this entry and the profiling tool (`tools/bench/pred_step_profile.py`, test
`tests/test_pred_step_profile.py`) committed before any quoted measurement; every quoted number from a clean worktree at
that commit (sim = last commit under `megamek_gym/`: `9c85b3c`; `git diff 609ff52..HEAD -- megamek_gym/` changes no rule
the default config reads: `rl_physical: none` leaves games identical by hash, [cap80](2026-12-04-scoreboard-cap80.md)),
compiled pathfinder built for it, main checkout's venv interpreter. megamek: not used (no JVM). Workstation, ≤ 6
processes, one torch thread each; eval-only / profiling, no training.

BACKLOG rows "UrbanMech Desert: predicted-reply standoff exit, block or seed?" and "Predicted-reply arm step cost",
both proposed by the [oracle-gap probe](2026-12-02-oracle-gap-probe.md). Both feed the open user decision whether
`predicted_reply_channels` becomes the recipe of the next scoreboard retrain.

## A. UrbanMech on Desert Mountain 2: what separates the checkpoints that leave the standoff?

**Carried over** (oracle-gap probe, eval seeds 1 / 2, 1,000 greedy games each): reach `sb1202` 9401 / 9402 draws 33.3 /
33.2 %, oracle 25.4 / 22.5 %, pred 9401 32.85 %, **pred 9402 18.45 %** (win 65.0 %, W − L +48.5 against reach +41.5).
The draws are the ridge standoff: Princess parked on (4,3) out of sight of the agent's stand
([Desert parking](2026-12-04-desert-princess-parking.md)), a P-class cap draw in the [cap-80](2026-12-04-scoreboard-cap80.md)
taxonomy; engaging from the policy's own standoff states loses more than it wins
([engage value](2026-12-04-desert-engage-value.md)). Both pred seeds read the **same** predictor file (sha256
`0da5378d3307…`), so the two pred checkpoints see identical inputs; they differ only in the policy's training seed.

**Question.** Is leaving the standoff tied to the observation block (reach / oracle / pred), or does it vary across
training seeds within an arm?

**Checkpoints** (all `latest.pt`, own config, cap 40), the *reach-observation group* R and the reply-informed ones:

| Group | Checkpoint (`runs/cnn-mir-urbie-desert-…`) | Note |
|---|---|---|
| R | `sb1202__9401`, `sb1202__9402` | reach recipe, this sim |
| R | `auxc05-og1202__9401` | reach + auxiliary enemy head (the predictor itself): same observation as reach |
| R | `sb1129__9401`, `sb1129__9402` | reach recipe trained on sim `7830c0d`, played here on this sim |
| oracle | `reachreply-og1202__9401`, `__9402` | reach + Princess-reply oracle |
| pred | `pred-og1202__9401`, `__9402` | reach + predicted reply |

**Protocol.** `tools/analysis/loss_anatomy.py run --arm base --num-games 1000 --seed-base 1` per checkpoint (env seeds
1–1,000, greedy; the same seed = the same start hexes and dice until the policies' games differ). Gate: the two `sb1202`
records equal the [melee baseline](2026-12-04-melee-baseline-arms.md) `base` records game for game (outcome, rounds;
same code by diff, same seeds). Classes per game: `WIN`, `LOSS`, `DRAW:<P|E|S-fight|S-idle|early>` (`loss_anatomy.game_class`).
Per checkpoint: **standoff share s** = % of the 1,000 games that are cap draws of class P or E (no line of sight in ≥ 80 %
of the last 10 rounds). Mechanism readings (analysis script in the entry's scratch dir, quoted with the numbers): the
RL unit's end hexes in its P draws; on the *reach-standoff seeds* (games both `sb1202` checkpoints draw P), the class each
other checkpoint gets; for those it does not draw, whether its RL unit ever stood ≥ 5 consecutive rounds out of sight on
one of the R group's stand hexes ("entered") and then left, or never entered; who moved into sight first.

**Prediction.** s(R) all within 25–40 %; pred 9401 inside R's range; pred 9402 ≥ 10 points below R's minimum; both oracle
checkpoints 5–12 points below R's minimum (their draw share 22–25 % carried over). Mechanism: the exiting checkpoints
mostly *never enter* the stand (they stand elsewhere, where Princess is not parked out of sight), not enter-and-leave;
the pred 9402 exits overlap the oracle's exits beyond chance. Confidence 55 %.

**Decision rule** (s per checkpoint; "below" = at least 5 points below the lowest R checkpoint):

1. **Seed, without any reply block**: some R checkpoint is itself ≥ 5 points below the other R checkpoints' minimum
   → exits occur without the block; the pred 9402 exit is not evidence for the block (P on this cell is not read as a
   block effect).
2. **Block**: no R exit (above not met) and all four reply-informed checkpoints below R → the exit is tied to the
   block; read P on this cell as a block effect (Princess-specific: it exploits less of her blind spot, noted for the
   design rule).
3. **Pred seed**: no R exit, pred 9402 below R, pred 9401 inside [min R − 5, max R + 5] → within the pred arm the
   training seed decides; with both oracle checkpoints below R the reading is "the oracle block exits on both seeds,
   the predicted block on one of two: the block makes the exit available, the seed decides whether it is learned",
   otherwise "seed, no block effect".
4. Anything else → inconclusive, reported per checkpoint.

What it changes: rule 1 or 3 (without oracle) → the UrbanMech Desert P = +6.3 is a seed draw, nothing for the default
question; rule 2 / 3-with-oracle → the reply block raises the chance of leaving a Princess blind-spot standoff, a
Princess-specific gain (it would not transfer to an opponent that comes round), reported as such.

## B. Where the predicted-reply step's time goes

**Carried over:** box training hours pred / reach 2.9× (Jenner Desert), 3.0× (UrbanMech Desert), 2.5× (Hunchback
Woodland) in the oracle-gap probe; 1.7× (Preta vs Hunchback, Woodland, pr1201). A pred env step (`sim/pred_reply.py`)
adds to the reach step: one frozen-predictor forward on RL-moves-first rounds, and per candidate destination hex the
reply planes, i.e. `reply.expected_damage` both ways = Princess's fire-control plan (`select_weapons_under_heat` →
`best_firing_plan`, the plan search since `054ebdd`) plus per-weapon to-hit.

**Protocol.** `tools/bench/pred_step_profile.py --num-games 100 --seed-base 1` (record-only timing wrappers, exclusive
ms per decision per piece, `--check`: the timed games equal the unwrapped games), one process per checkpoint, ≤ 4 at
once, one torch thread, on the pred checkpoint and the reach checkpoint of four cells: Jenner Desert, UrbanMech Desert,
Hunchback Woodland (`pred-og1202__9401` / `sb1202__9401`) and Preta vs Hunchback Woodland (`cnn-preta-hb-pred-pr1201__9501`
/ `cnn-preta-hb-reach-pr1201__9501`). Each on its own policy's greedy states (training samples; greedy keeps it
reproducible). Pred-specific time = predictor + plan + to_hit + planes_other + pred_other. Two ratios: **own states**
(pred env ms / reach env ms, the box ratio's analog) and **same states** (pred env ms / (pred env ms − pred-specific)).
Avoidability readings: plan calls vs distinct plan inputs within a decision (what a per-decision cache could save), the
to-hit recompute after the plan, and a `cProfile` of the plan search on the slowest cell (where inside it the time is).

**Prediction.** The plan search (plan + to_hit) is ≥ 50 % of the pred-specific time on every cell; the predictor
forward ≤ 25 %. Same-state ratio 2–4× on Jenner and Preta, 1.5–2.5× on UrbanMech and Hunchback. Within a decision the
plan inputs are all distinct (each candidate is its own hex), so a per-decision cache saves ~0. Confidence 60 %.

**Decision rule:**

1. **Plan-dominated**: plan + to_hit ≥ 50 % of the pred-specific time on ≥ 3 of 4 cells → the speed-up question is the
   plan search's; a proposed BACKLOG row names the hot spot and the gate (game-hash / pred block bit-identical).
2. **Predictor-dominated**: predictor ≥ 50 % on ≥ 3 cells → the row is predictor batching / placement (in the trainer
   rather than per env worker; bit-identity of the argmax to be checked).
3. **Box ratio explained** (per cell): own-state ratio within ±30 % of the box train-hours ratio → the env step explains
   the box cost; otherwise the box ratio has another source (lane mix / contention, PPO update), stated as such.
4. Neither 1 nor 2 → the pred-specific time is spread; reported per piece, no row.

No speed-up is implemented here.

## Results

(to be filled)

## Conclusion

(to be filled)
