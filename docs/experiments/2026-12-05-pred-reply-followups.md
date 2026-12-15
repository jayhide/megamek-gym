# Predicted-reply follow-ups: the UrbanMech Desert standoff exit, and the predicted-reply step cost

> **Bottom line** — *Predicted-reply follow-ups: UrbanMech exit, step cost* · kind `diagnostic` · verdict `measured`
> **Q:** Is leaving the UrbanMech Desert standoff tied to the reply block or the training seed, and where does the predicted-reply step time go?
> **A:** The exit is seed-dependent (oracle exits on both seeds, pred on one of two) and barely moves W-L. The extra step time is 66-92 % Princess's fire-control plan per candidate; the predictor costs at most 1.2 ms.

Date: 2026-12-05 · Status: **concluded 2026-12-05** — (A) rule 3, pred seed: the oracle block leaves the standoff on
both seeds, the predicted block on one of two (pred 9401 sits inside the reach-observation group), so the UrbanMech
Desert P = +6.3 is mostly a seed draw; the exit is "never take the stand", not "take it and leave". (B) rule 1,
plan-dominated: Princess's fire-control plan search is 66–92 % of the pred-specific step time, the predictor 3–21 %;
the probe's box ratio 2.5–3× is mostly that queue's box load, not the layout (the predictor runs, whose env step is the
reach step, trained at the pred runs' speed). Design committed (`08cbaa4`) before any quoted number.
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

## Runs

Workstation, 2026-12-05 06:34–06:52 PST, no JVM, ≤ 6 processes, one torch thread each, clean worktree at `08cbaa4`
(Part A, Part B greedy) / `cb7f138` (Part B `--policy random`: the tool's only change; no file under `megamek_gym/`
differs), compiled pathfinder built for it (fingerprint `82d9db2d1d6c7169`), main checkout's venv interpreter.
Records in the scratch dir `/tmp/claude-1000/s/145658309720/scratchpad/predfollow/rec/` (`anat_<ckpt>.json.gz`,
`prof_<cell>-<arm>.json`, `rand_<cell>-<arm>.json`); reading `standoff.py` → `standoff.json` beside it.

- A: 9 × 1,000 games, ~6 min wall at 6 processes. **Gate passed**: both `sb1202` records equal the melee-baseline
  `base` records game for game (1,000 / 1,000 outcomes and lengths each, round series spot-checked).
- B: 8 × 100 greedy games + 8 × 100 random-policy games, 4 processes at a time; every profile `--check` identical
  (the timed games = the unwrapped games). `cProfile` of 15 Jenner Desert pred games (shares only: cProfile inflates
  small calls).

**Test-suite finding (fixed, `5b65c5a`):** the unit suite at `-n 6` failed
`test_rl_physical.py::test_princess_mode_is_the_patched_rlphys_game` (3 cases) whenever `test_loss_anatomy.py` ran
earlier in the same worker: `loss_anatomy.hooks` (and `weapon_loss.py`'s hooks, and this entry's first tool version)
restored a patched mixin method with `setattr(Game, …)`, pinning it on `Game` and hiding the test's later patch of the
mixin. Restores now delete the override; the hook tests check that nothing is pinned (controls fail on the old tools).
No record changes (the games under the hooks were already identical to the unhooked games). Unit suite: 2,537 passed.

**Added to the protocol after the entry:** `--policy random` (seeded uniformly random legal destination), because the
greedy reading of rule 3 missed on three cells and training spends its early updates on near-random states; reported
beside greedy, the rule is scored on greedy as committed.

## Results

### A. UrbanMech Desert standoff (measured; env seeds 1–1,000, greedy, cap 40)

Classes in % of 1,000 games; s = P + E cap draws; "entered" = the RL unit stood ≥ 5 consecutive rounds out of sight on
one of the reach group's stand hexes; "left" = entered, and the game did not end as a P / E draw.

| Checkpoint | Group | W | L | D | W − L | **s (P+E)** | P | E | S-idle | entered | left | rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sb1202__9401` | R | 52.0 | 12.5 | 35.5 | +39.5 | **31.2** | 27.0 | 4.2 | 2.7 | 26.2 | 0.0 | 21.3 |
| `sb1202__9402` | R | 52.7 | 14.3 | 33.0 | +38.4 | **28.2** | 24.5 | 3.7 | 2.4 | 28.1 | 1.2 | 20.6 |
| `auxc05__9401` | R | 48.0 | 13.9 | 38.1 | +34.1 | **33.7** | 31.6 | 2.1 | 2.3 | 28.1 | 0.0 | 23.2 |
| `sb1129__9401` | R | 47.5 | 15.1 | 37.4 | +32.4 | **33.5** | 30.6 | 2.9 | 1.7 | 29.9 | 0.4 | 21.6 |
| `sb1129__9402` | R | 52.7 | 14.9 | 32.4 | +37.8 | **29.0** | 23.9 | 5.1 | 2.1 | 23.6 | 0.6 | 20.6 |
| `reachreply__9401` | oracle | 57.6 | 17.0 | 25.4 | +40.6 | **22.1** | 16.0 | 6.1 | 1.6 | 15.3 | 0.1 | 17.8 |
| `reachreply__9402` | oracle | 60.0 | 18.8 | 21.2 | +41.2 | **17.2** | 15.2 | 2.0 | 2.0 | 11.7 | 0.0 | 16.2 |
| `pred__9401` | pred | 53.3 | 13.1 | 33.6 | +40.2 | **29.2** | 26.1 | 3.1 | 3.2 | 22.9 | 0.2 | 20.8 |
| `pred__9402` | pred | 60.8 | 18.5 | 20.7 | +42.3 | **15.0** | 10.4 | 4.6 | 3.0 | 12.5 | 0.7 | 17.2 |

(These seeds reproduce the eval records' picture: pred 9402 draws 20.7 here vs 18.45 carried over, pred 9401 33.6 vs
32.85, reach 35.5 / 33.0 vs 33.3 / 33.2.)

**The standoff.** In the `sb1202` P draws the RL unit stands on (4,0) 47 %, (3,0) 18 %, (2,1) 9 %, (2,0) 7 % of the last
ten rounds; Princess on (4,3) 85 % — the parking entry's picture. 201 seeds are P draws for both `sb1202` checkpoints
(the *reach-standoff seeds*). On them: R checkpoints get a non-P/E result in 0–23 (auxc05 5, sb1129 6 / 23); oracle
81 / 118; **pred 9401 32, pred 9402 124** (61 wins, 55 losses).

**How the exits happen.** Exits are "never enter": the share of games in which the unit takes the stand is 23.6–29.9 %
in R, 11.7–15.3 % oracle, 12.5 % pred 9402, 22.9 % pred 9401, and a game that entered is left in ≤ 1.2 % of games for
every checkpoint. The exiting policies hold elsewhere or fight it out; the games they decide instead split about evenly
(pred 9402 on the reach-standoff seeds: 61 W / 55 L), so W − L moves little: pred 9402 +42.3 and oracle +40.6 / +41.2
against R +32.4 … +39.5 and pred 9401 +40.2.

**Overlap.** On the 201 reach-standoff seeds the games pred 9402 leaves overlap the oracle checkpoints' at chance
(47 vs 50.0 expected with oracle 9401, 73 vs 72.8 with oracle 9402); oracle 9401 ∩ 9402 67 vs 47.6 (above chance);
pred 9402 ∩ pred 9401 23 vs 19.7. The checkpoints leave the standoff on *different* games, not on the subset of games
where the reply information points to an exit.

**Rule.** R = 28.2 … 33.7 (min − 5 = 23.2). Step 1: no R checkpoint is ≥ 5 below the others (the lowest, 28.2, is 0.8
below the next). Step 2: not all reply-informed checkpoints below 23.2 (pred 9401 29.2). Step 3: pred 9402 15.0 < 23.2
and pred 9401 29.2 inside [23.2, 38.7] → **pred seed**; both oracle checkpoints below 23.2 (22.1, 17.2) → the reading
"**the oracle block exits on both seeds, the predicted block on one of two: the block makes the exit available, the
training seed decides whether it is learned**". (Oracle 9401 is 1.1 below the cut: the oracle half of the reading is
not strong.)

**Predictions scored.** s(R) within 25–40 %: confirmed (28.2–33.7). pred 9401 inside R: confirmed. pred 9402 ≥ 10 below
R's min: confirmed (13.2 below). Oracle 5–12 below R's min: confirmed (6.1, 11.0). Mechanism "never enter": confirmed.
pred 9402 exits overlap the oracle's beyond chance: **missed** (at chance).

### B. Pred step cost (measured; ms per decision, one process, compiled pathfinder)

Pred-specific = predictor + plan + to-hit + planes_other + pred_other (`tools/bench/pred_step_profile.py` docstring).
Own-state ratio = pred env ms / reach env ms (each on its own policy's games); same-state = pred env ms / (pred env ms −
pred-specific). Box = train-hours ratio pred / reach (carried over: oracle-gap probe, pr1201 entry).

**Greedy states (the rule's reading):**

| Cell | reach env | pred env | pred-specific | plan + to-hit | predictor | own-state | same-state | box | plan calls / dec |
|---|---|---|---|---|---|---|---|---|---|
| Jenner Desert | 12.25 | 51.14 | 37.15 | **92 %** (33.9 ms) | 3 % (1.06) | 4.18 | 3.66 | 2.9 | 116 |
| Preta vs Hunchback, Woodland | 6.22 | 25.65 | 18.56 | **87 %** | 5 % (0.88) | 4.12 | 3.62 | 1.7 | 109 |
| UrbanMech Desert | 5.14 | 6.69 | 1.57 | **66 %** | 21 % (0.33) | 1.30 | 1.31 | 3.0 | 9 |
| Hunchback Woodland | 3.65 | 9.24 | 5.15 | **84 %** | 9 % (0.44) | 2.53 | 2.26 | 2.5 | 25 |

**Random-policy states (early training):** Jenner 12.19 → 42.55 (own 3.49), Preta 6.90 → 24.62 (3.57), UrbanMech 4.77 →
6.96 (1.46), Hunchback 4.51 → 12.42 (2.76); plan + to-hit 71–91 % of the pred-specific time, predictor 4–18 %.

The rest of the pred-specific time: planes_other (distance, line of sight, hit probability) 2–3 %, pred_other (ghosts,
representative / cheapest moves) 4–10 %. The pathfinder and the reach block are not where the time is: enemy moves
0.04–0.62 ms, reach 0.08–0.20 ms. The policy forward on one observation is ~0.5–0.7 ms in both layouts (the trainer
batches it).

**Why the plan calls vary 13-fold** (9 UrbanMech, 116 Jenner per decision): `expected_damage` runs the plan only for
candidates with line of sight to the predicted enemy hex, both ways. The UrbanMech's Desert states are mostly out of
sight (the standoff), the Jenner's and the Preta's reach sets are large and open.

**Avoidable without changing the observation?**

- *A per-decision cache of the plan*: nothing — within a decision every plan call has distinct inputs (plan keys =
  calls on every cell: 168,382 / 168,382 on Jenner), as predicted.
- *The predictor*: ≤ 1.15 ms per decision on every cell; batching it across env workers would save at most that.
- *The to-hit recompute after the plan* (`reply.expected_damage` recomputes each chosen weapon's to-hit): 1.6 ms of
  37 on Jenner, 1.1 of 18.6 on Preta (≤ 6 %).
- *Inside the plan search* (cProfile, Jenner, 15 games, 33.5 s profiled): `best_firing_plan` 16.6 s of it, of which
  `_best_plan_for_facing` (2.9 facing / twist options per plan) → `full_plan` → `_make_shot` (9.0 s) → `compute_to_hit`
  (5.8 s, 719 k calls); `los._intervening` 6.1 s (206 k walks), called three times per to-hit pair — once each by
  `compute_los`, `compute_terrain_modifier` and `compute_partial_cover` — for the ghosted (off-table) positions. The
  same attacker / target pair is re-walked for every weapon, facing and twist of the plan. A memo of the line-of-sight
  effects (or of the to-hit modifiers that do not depend on the weapon) per pair inside one plan is the one candidate
  that keeps the block bit-identical; its saving is not measured here (bounded by ~1/3 of the plan time under
  cProfile).

**Why the box ratio is larger than the step (carried over, run records):** the og1202 predictor runs have the *reach*
env step (an auxiliary head changes the loss, not the observation), yet trained at the pred runs' speed on the box:
SPS predictor / pred / reach (`sb1202`, file 90) = Jenner 126 / 63–66 / 184–193, UrbanMech 127 / 123–125 / 370–376,
Hunchback 139 / 108 / 263–276. Against the predictor run on the same box load the pred arm costs 1.9× (Jenner), 1.0×
(UrbanMech), 1.3× (Hunchback) — near the workstation's step ratios for UrbanMech, below them elsewhere (the PPO update,
unchanged by the layout, dilutes it). The 2.5–3× of the probe is mostly the og1202 queue's box load (eight lanes of
oracle / pred / predictor runs: the same reach step ran 1.5–2.9× slower than in file 90's lanes), not the layout.

**Rule.** Step 1: plan + to-hit ≥ 50 % of the pred-specific time on 4 of 4 cells → **plan-dominated**. Step 3 (greedy,
own-state vs box within ±30 %): Hunchback 2.53 vs 2.5 explained; Jenner 4.18 vs 2.9, Preta 4.12 vs 1.7, UrbanMech 1.30
vs 3.0 not → on three cells the box ratio has another source: box load (above) for the og1202 cells; for Preta
(pr1201, box 1.7× against 4.1× per step) the box lane mix of that queue is not recorded well enough to say.

**Predictions scored.** Plan ≥ 50 % on every cell: confirmed (66–92 %). Predictor ≤ 25 %: confirmed (3–21 %).
Same-state 2–4× on Jenner and Preta: confirmed (3.66, 3.62). 1.5–2.5× on UrbanMech and Hunchback: UrbanMech **missed**
(1.31, lower), Hunchback confirmed (2.26). No within-decision duplicates: confirmed.

## Conclusion

**A.** Leaving the UrbanMech Desert ridge standoff is not a property of the predicted-reply block: one pred seed leaves
it (s 15 %) and the other stays with the five reach-observation checkpoints (29 % vs 28–34 %). The oracle block leaves
it on both seeds (22 %, 17 %), so reply information makes the exit easier to learn, but the policies that leave do so on
different games (overlap at chance) and by never taking the stand rather than by reading a moment to break it, and what
they gain is mostly decided games, about as many lost as won (W − L +40 to +42 for every reply-informed checkpoint
against +32 to +40 for reach). For the default question: the UrbanMech Desert cell's P = +6.3 is mostly a seed draw;
read the cell as "no measurable pred effect on W − L", and the exit, where it is learned, as exploiting less of a
Princess blind spot — not a carry-over gain.

**B.** The predicted-reply step's extra time is Princess's fire-control plan search, run per candidate destination both
ways (66–92 % of the extra time), scaling with how many candidates see the predicted enemy hex: +37 ms (×3.7) per step
on Jenner Desert, +19 ms (×3.6) on Preta vs Hunchback, +5 ms (×2.3) on Hunchback Woodland, +1.6 ms (×1.3) on UrbanMech
Desert. The predictor forward is ≤ 1.2 ms everywhere. The probe's box ratio 2.5–3× is mostly that queue's box load; a
pred cell's honest cost is its step ratio (1.3–3.7×) diluted by the PPO update, plus the ~6 h predictor run. The one
exact saving visible is inside the plan search (line-of-sight walks repeated per weapon / facing / twist for the same
pair), unmeasured, gate-bound.

## Next steps

Proposed as BACKLOG rows (not started), ranked:

1. **Exact memo inside the reply planes' plan search** (`firing.best_firing_plan` / `compute_to_hit` for ghosted pairs):
   the line-of-sight / terrain / partial-cover walks (`los._intervening`, three per to-hit call) cached per attacker /
   target pair within one plan, or across the plan's weapons / facings. Gate: game-hash references IDENTICAL in both
   pathfinder forms and the pred / oracle blocks bit-identical on recorded states. Workstation, implementation + gate
   ~half a day; payoff up to ~1/3 of the plan time on Jenner / Preta cells (unmeasured until built). Matters only if
   the user adopts predicted reply as the recipe.
2. **Box timing of a pred chain against its own reach arm in one queue** (no new run: read the next scoreboard
   retrain's records if it carries the pred arm): the cost figure for the default question should be pred vs reach on
   the same box load; today's 2.5–3× is not that.

Not proposed: a third pred seed on UrbanMech Desert (the reading would be about a Princess blind spot, and W − L does
not move with the exit).
