# What is engaging the parked opponent worth? (Hunchback, Downtown cul-de-sac starts)

> **Bottom line** — *What is engaging the parked opponent worth? (Hunchback, Downtown)* · kind `diagnostic` · verdict `confirmed`
> **Q:** When Princess parks in the Downtown cul-de-sac and the specialist waits, what do scripted go-round arms score, and what time cost would make engaging pay?
> **A:** Engaging beats the draw: best script 55 % wins vs the specialist's 12 % from those starts (+44 wins, W minus L unchanged). Break-even time cost 0.09 to 0.19 at gamma 0.9; no draw penalty works.

Date: 2026-11-24 · Status: concluded (2026-11-24)
Git: megamek-gym `cba54b0` (entry, tool; measured on it), megamek unchanged

BACKLOG row "Price the draw for the Hunchback (and UrbanMech) on Downtown", its no-training first
step. Hunchback only; the UrbanMech's Downtown specialist is being retrained under finite ammo
([urbie finite ammo](2026-11-24-urbie-finite-ammo.md)) and is measured with the same command when
that checkpoint exists (see Setup).

## Hypothesis

From six of her 19 start hexes on City (Downtown) Princess walks into the (9,12) / (10,12)
cul-de-sac and stays; the `cover_requires_los` Hunchback specialist then waits out of sight and
85 % of those games are never-met draws ([draw-cause entry](2026-11-16-downtown-draw-cause.md):
15 W / 6 L / 121 D on 142 games). The one existing number for going in is the scripted
walk-forward unit from the same starts, 68 W / 71 L / 3 D on 142 games: a coin flip fought by a
script that cannot fight. That bounds engaging from below only.

**Question:** what is going in worth when the *trained policy* does the fighting, and is there a
feasible `time_cost` / `draw_penalty` under which that beats waiting in the policy's own return?

**Predicted** (written before the measurement; a six-game smoke run of the tool on one start hex
had been seen, nothing else):

- `policy` (the specialist, greedy) on the six starts: ≈ 10 / 5 / 85.
- `walk` (always step to the legal destination nearest the enemy by street distance): ≈ 48 / 50 / 2,
  the earlier number; keeping 2 or 3 hexes away changes it by under 5 points.
- `hybrid` (the specialist, with the walk script playing only the decisions of a standoff — no
  line of sight and Princess in the same hex for 3 decisions — and the policy fighting once there
  is line of sight): **≈ 55 / 40 / 5**, a decided-game win share of ≈ 58 %, between the script's
  49 % and the 69 % the policy scores when Princess comes to it (it attacks from the south into a
  position it never trained on). Whole cell (all 19 starts): 40.8 → ≈ 54 % wins.
- Return at `gamma 0.9`: every engaging arm is *below* the waiting policy at the current reward
  (a draw is worth ≈ 0, fights are lopsided against the agent in the shaping terms), and the
  break-even `time_cost` for `hybrid` is small (≤ 0.05 per round), because a parked draw pays the
  cost for 40 rounds and a fight for ~12.

**Decision rule.** On the six cul-de-sac starts, 200 games per start hex (1,200 paired games per
arm, the same env seeds and start hexes for every arm). "Best engaging arm" = the highest win %
among `walk`, `walk:2`, `walk:3`, `hybrid`, `latch` (SE ≈ 1.4 points per arm, so picking the best
of five biases it by about a point against thresholds of 10–25).

| Best engaging arm vs `policy`, paired | Verdict | What it changes |
|---|---|---|
| wins ≥ +25 points **and** W − L margin not lower by more than 5 points | **engaging clearly beats the draw** | A training arm to price the draw is the next box candidate. Its size comes from the sizing table: the smallest `time_cost` (at `gamma 0.9`) at which the arm's return ≥ the waiting policy's. If that is ≤ 0.2 per round (the value already run in the Preta objective experiment) or a `draw_penalty` ≤ 1.0 does it, propose that value; if neither, say so — the arm then needs `gamma` raised as well |
| wins < +10 points, **or** W − L margin lower by ≥ 10 points | **the draw is the right answer for a movement-only agent** | Row closes; these draws are attributed to firing control / melee |
| anything between | partial | Reported as such; no training arm proposed without a second look |

Why both conditions: the scoreboard counts wins, so any engaging arm that converts draws into
coin flips raises it; the margin condition asks that the wins are not bought with more than their
number in losses, i.e. that the unit is at least as well off fighting as waiting.

What the scripts can and cannot bound: every arm is a *lower* bound on what a policy trained to
engage could score (the walker picks its approach by distance alone; the hybrid's fighter never
trained on this fight). So "clearly beats" is safe from these arms; "does not beat" is weaker and
would be reported with that caveat.

Secondary, no rule attached: the same arms on the normal random deployment (1,000 games) for the
whole-cell number and to check the standoff trigger does not cost games elsewhere; `hybrid` with
`--stall-rounds` 2 and 5.

## Setup

- Checkpoint: `cnn-mir-hbk-downtown-coverlos__9401__20261116_233823` (Hunchback HBK-4G mirror, City
  (Downtown), `cover_requires_los: true`, 3M steps; scoreboard 40.8 % wins / 36.3 % draws).
- Tool: `tools/analysis/engage_value.py` (new, `tests/test_engage_value.py`). Sim, greedy, env
  seeds 1000+; the opponent's start is pinned to one hex per worker, the RL unit's stays random.
  Returns are the checkpoint's own training reward (`reward_mode: expected`, `draw_penalty 0.5`,
  `time_cost 0`), discounted from round 1.
- Baseline: the `policy` arm of the same run (not the 2 × 1000 scoreboard eval).
- Commands:

```bash
CK=runs/cnn-mir-hbk-downtown-coverlos__9401__20261116_233823/checkpoints/latest.pt
poetry run python tools/analysis/engage_value.py --checkpoint $CK --opp-starts culdesac \
    --games-per-start 200 --workers 6 --out runs/engage_value/hbk_culdesac.json
poetry run python tools/analysis/engage_value.py --checkpoint $CK --opp-starts all \
    --games-per-start 1000 --arms policy walk hybrid latch --workers 6 --out runs/engage_value/hbk_all.json
```

- UrbanMech, once `cnn-mir-urbie-downtown-ammo__9401__*` has finished and synced (one command;
  add `pocket` to `--opp-starts` for the three south-west hexes):

```bash
poetry run python tools/analysis/engage_value.py \
    --checkpoint runs/cnn-mir-urbie-downtown-ammo__9401__20261125_055618/checkpoints/latest.pt \
    --opp-starts culdesac --games-per-start 200 --workers 6 --out runs/engage_value/urbie_culdesac.json
```

## Runs

No training and no box time. All on the workstation, sim, greedy, env seeds 1000+, 6 worker
processes; per-game records in `runs/engage_value/*.json` (local, gitignored).

- 2026-11-24: six cul-de-sac starts × 200 seeds, six arms (7,200 games, 4 min) →
  `hbk_culdesac.json`. A first launch died before playing a game (pool workers forked after the
  parent had initialised CUDA; the tool now spawns CPU-only workers).
- 2026-11-24: random deployment, 1,000 seeds, five arms → `hbk_all.json`.
- 2026-11-24: `policy` + `hybrid` on the six starts with `--stall-rounds 2` and `5` →
  `hbk_culdesac_stall{2,5}.json`.

The sim files another session was editing (`sim/heat.py`, `firing.py`, `unit.py`: double heat
sinks) changed on disk after the last of these runs finished, and do not touch a single-heat-sink
unit.

## Results

### The six cul-de-sac starts (decision rule)

1,200 games per arm, every arm on the same start hexes and seeds. Differences are paired, ± 1 SE.

| Arm | W / L / D | Win % | Draw % | W − L | Decided-game win % | Rounds | Wins vs `policy` | W − L vs `policy` |
|---|---|---|---|---|---|---|---|---|
| `policy` (specialist) | 138 / 40 / 1022 | 11.5 | 85.2 | +8.2 | 77.5 | 35.7 | | |
| `walk` | 615 / 570 / 15 | 51.2 | 1.2 | +3.8 | 51.9 | 6.8 | +39.8 ± 1.7 | −4.4 ± 3.1 |
| `walk:2` | 665 / 511 / 24 | **55.4** | 2.0 | +12.8 | 56.5 | 8.0 | **+43.9 ± 1.8** | **+4.7 ± 3.1** |
| `walk:3` | 536 / 637 / 27 | 44.7 | 2.2 | −8.4 | 45.7 | 7.7 | +33.2 ± 1.6 | −16.6 ± 3.0 |
| `hybrid` | 649 / 519 / 32 | 54.1 | 2.7 | +10.8 | 55.6 | 18.1 | +42.6 ± 1.5 | +2.7 ± 2.7 |
| `latch` | 632 / 540 / 28 | 52.7 | 2.3 | +7.7 | 53.9 | 12.4 | +41.2 ± 1.4 | −0.5 ± 2.7 |

- **Rule: "engaging clearly beats the draw".** The best engaging arm (`walk:2`) wins 44 points more
  games than the waiting specialist with a W − L margin that is not lower (+4.7 ± 3.1; the bar was
  +25 wins and a margin no more than 5 lower). `hybrid` and `latch` clear the bar as well; `walk`
  clears it by 0.6 on the margin; `walk:3` does not (−16.6).
- The baseline is the mechanism as described: 1,005 of the 1,022 draws are never-met and Princess
  ends them at (9,12) / (10,12) in 995. The standoff trigger fires in 1,041 of 1,200 games, first
  at round 5.7 on average, and the walk needs 5.3 scripted decisions; first damage at round 11.7.
- **Going in is a 55 : 45 fight, not more.** Every win the engaging arms add comes with almost one
  loss: +511 wins and +479 losses for `hybrid`. In W − L terms engaging and waiting are level
  (within ± 5 for four of the five arms); in scoreboard terms (wins) engaging is worth +40 to +44.
- **The trained policy does not fight this fight better than the script.** `hybrid` (policy plays
  every decision with line of sight) wins 55.6 % of its decided games, `walk:2` 56.5 %, `latch`
  53.9 %; the same policy wins 69 % of its decided games from the other 13 starts. Attacking into
  the cul-de-sac from the south is a position it never trained on, so these arms are lower bounds
  for a policy that did.
- How the approach is made matters by ± 10 points: stopping at 2 hexes (out of kick range) is the
  best script, 3 hexes the worst (−10.7 wins against `walk:2`).
- Trigger sensitivity (`hybrid`): `--stall-rounds 2` 673 / 493 / 34 (56.1 %, W − L +6.8 ± 2.7 vs
  `policy`), 3 as above, 5 614 / 500 / 86 (51.2 %, +1.3 ± 2.6). Going earlier is better; none
  changes the verdict.

### Whole cell (random deployment over the 19 starts, 1,000 games)

| Arm | W / L / D | Win % | Draw % | W − L | Six starts (333 games) | Other 13 (667 games) |
|---|---|---|---|---|---|---|
| `policy` | 434 / 192 / 374 | 43.4 | 37.4 | +24.2 | 33 / 12 / 288 | 401 / 180 / 86 |
| `walk` | 501 / 489 / 10 | 50.1 | 1.0 | +1.2 | 187 / 143 / 3 | 314 / 346 / 7 |
| `walk:2` | 471 / 518 / 11 | 47.1 | 1.1 | −4.7 | 177 / 153 / 3 | 294 / 365 / 8 |
| `hybrid` | 606 / 379 / 15 | **60.6** | 1.5 | +22.7 | 170 / 154 / 9 | 436 / 225 / 6 |
| `latch` | 594 / 396 / 10 | 59.4 | 1.0 | +19.8 | 167 / 161 / 5 | 427 / 235 / 5 |

- The specialist with one scripted rule on top (**walk toward an enemy that has been out of sight
  and parked for three decisions**) scores 60.6 % against its own 43.4 % on the same games
  (+17.2 ± 1.4 paired; scoreboard cell 40.8 %), draws 37 % → 1.5 %, W − L unchanged (−1.5 ± 2.3).
  That is the size of the prize for a training arm, and a floor for it.
- The standoff is not only the cul-de-sac. On the other 13 starts the trigger fires in 161 of 667
  games; there the policy alone scores 54 / 24 / 83 and the hybrid 89 / 69 / 3. Where it never
  fires the two arms play identical games (347 / 156 / 3).
- The pure scripts lose what the policy is good at: from the other 13 starts they win 44–47 %
  against the policy's 60 %.

### Sizing: what would make engaging pay under the training reward

Mean return from round 1 under the checkpoint's own reward (`expected`, `draw_penalty 0.5`), and
the smallest `time_cost` / `draw_penalty` at which the arm's return reaches the waiting policy's.
Six starts unless stated.

| `gamma` | Arm | Return | `policy` return | Gap | Break-even `time_cost` | Break-even `draw_penalty` |
|---|---|---|---|---|---|---|
| 0.9 (trained) | `walk:2` | −0.277 | +0.096 | 0.374 | 0.094 | 39 |
| 0.9 | `hybrid` | −0.084 | +0.096 | 0.180 | 0.138 | 16 |
| 0.9 | `hybrid`, stall 2 | −0.065 | +0.096 | 0.162 | 0.100 | 16 |
| 0.9 | `hybrid`, whole cell | +0.224 | +0.331 | 0.107 | 0.189 | 21 |
| 0.99 | `walk:2` | −0.310 | −0.020 | 0.289 | 0.013 | 1.02 |
| 0.99 | `hybrid` | −0.165 | −0.020 | 0.145 | 0.011 | 0.76 |
| 1.0 | `hybrid` | −0.165 | −0.127 | 0.039 | 0.002 | 0.55 |

- At the trained `gamma 0.9` waiting is the better-paid policy by 0.11–0.37 return, as the
  draw-cause entry inferred: a never-met draw returns −0.01 discounted, a `hybrid` win +0.56 and a
  loss −0.88 (the fight starts ~6 rounds after the decision to go, and the shaping terms are
  lopsided: ExpectedDamage −0.17, Prone −0.36 per game against WinLoss +0.10).
- **A draw penalty cannot fix it at `gamma 0.9`** (break-even 16–39 against a win worth 1): the
  penalty lands at round 40 and is discounted to nothing.
- **A time cost can, but not a small one**: break-even 0.09–0.14 per round on the six starts and
  0.19 over the whole cell, i.e. the value already run for the Preta (0.2) is the *minimum*, not
  a comfortable margin. At 0.2 a parked 40-round draw costs 1.97 discounted, twice a win.
- With `gamma 0.99` either lever is cheap (`time_cost` ≈ 0.011–0.013, or `draw_penalty` ≈ 0.8–1.0),
  but a longer horizon has hurt this recipe before (SUMMARY, reward experiments).
- These are break-evens between two whole policies. They do not say PPO would find the go-round:
  it is ~5 consecutive steps toward an enemy it cannot see, with no reward on the way.

### Against the prediction

| | Predicted | Measured |
|---|---|---|
| `policy`, six starts | ≈ 10 / 5 / 85 | 11.5 / 3.3 / 85.2 |
| `walk` | ≈ 48 / 50 / 2 | 51.2 / 47.5 / 1.2 |
| Stand-off distance | < 5 points either way | wrong: `walk:2` +4.2 wins, `walk:3` −6.5 wins and −12 on the margin |
| `hybrid` | ≈ 55 / 40 / 5, decided 58 % | 54.1 / 43.3 / 2.7, decided 55.6 %: no better than the best script |
| Whole cell with `hybrid` | ≈ 54 % | 60.6 % (the trigger also converts draws on the other 13 starts) |
| Break-even `time_cost`, `gamma 0.9` | ≤ 0.05 | wrong: 0.09–0.19 |

## Conclusion

**Confirmed: engaging clearly beats the draw on the scoreboard, and it is priceable only with a
large time cost.**

- From the six cul-de-sac starts, going in is worth ≈ 54 / 43 / 3 against the specialist's
  12 / 3 / 85: +43 wins per 100 games at an unchanged W − L margin. Over the whole cell a
  one-rule override takes the Hunchback Downtown specialist from 43.4 % to 60.6 % on the same
  1,000 games. The BACKLOG row's guess (45 / 40 / 15) had the wins 9 low and the draws 12 high;
  the earlier entry's "+15 wins" ceiling for the cell is met by the script alone (+17).
- The draw is **not** the right answer for a movement-only agent in the sense that matters to the
  scoreboard, and these draws are not a firing-control / melee limit: a script with no fighting
  skill removes them. What the draw-cause entry called an even fight is a 55 : 45 one.
- It is not a free win either. The policy does not out-fight the script there (55.6 % vs 56.5 %
  of decided games, against its usual 69 %), so the win rate of a policy *trained* to engage is
  bounded below by these numbers and open above.
- Under the trained reward the waiting policy is correctly the better-paid one. At `gamma 0.9`
  the draw penalty is irrelevant at any size and the time cost has to be ≥ 0.19 per round to
  make the hybrid's behaviour pay over the whole cell.
- Ruled out: "a small per-round cost suffices" (the BACKLOG row's and this entry's prediction);
  a draw-penalty arm at `gamma 0.9`; attributing these draws to firing control.
- Not measured: the UrbanMech (checkpoint not yet trained; command in Setup); whether PPO finds
  the go-round once it pays; the rule against any opponent other than Princess (the rule itself
  uses only line of sight and the enemy's observed hex, so it is opponent-agnostic, but its
  value is Princess's parking).

## Next steps

Proposed BACKLOG rows, in order:

1. **Hunchback Downtown with a time cost** (box, 2–3 lanes × ~2.5 h). Question: does the
   policy learn to go round when waiting is the worse-paid option? Arms on
   `configs/downtown_fix/hbk_downtown_coverlos.yaml`: `time_cost: 0.2` and `0.3`, seed 9401 (0.2
   is the break-even, so it alone could fail for being too small), standard eval. Bars from this
   entry: draws ≤ 10 % and wins ≥ 55 % is the script's floor reached; wins ≥ 60.6 % beats the
   override. Not predictable: the Preta's 0.2 arm changed nothing, but there the draw was a fight
   that stalled, here it is a walk not taken. Evaluate the result with `engage_value.py` (does the
   standoff trigger still fire?).
2. **UrbanMech sizing** once `cnn-mir-urbie-downtown-ammo__9401__*` lands: the Setup command, a
   few minutes on the workstation. Question: is an AC/10 duel with a ten-round bin still worth
   going in for? Decides whether row 1's arm is copied to the UrbanMech.
3. **If row 1 fails to learn the walk**: the same reward from the specialist's weights
   (`train_ppo.py --resume` semantics permitting) or with the override as the behaviour policy
   on standoff decisions during training. Only after row 1; the cheap check first is whether the
   failed run's policy ever takes the first step south.
4. Not proposed: a `draw_penalty` arm at `gamma 0.9` (cannot work, table above); shipping the
   override as part of the agent (a script for one opponent habit is not the policy the project
   is after, though it is the honest floor to quote next to the 40.8 % cell).
