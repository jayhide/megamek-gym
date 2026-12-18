# nc / grace tie-break on UrbanMech Desert at 3M

> **Bottom line** — *UrbanMech Desert nc / grace tie-break (D-035)* · kind `experiment` · verdict `in-progress`
> **Q:** On the one cell that still hides, does the constant no-contact charge (nc) or the grace form win, or is it a tie decided by the secondary evidence?
> **A:** Running.

Date: 2026-12-18 · Status: prepared, not dispatched (box file after `99zh-unit-state.yaml`)
Git: megamek-gym branch `d035-prep` off master `ae58e083`; megamek unchanged (no Java).

## Question

D-030's 3M confirmation ([hiding screen](2026-12-17-hiding-screen.md) "3M confirmation: results") found that both
no-contact forms end the UrbanMech Desert stand at no measured cost:
- `nc` = `no_contact_cost` 0.1;
- `grace` = the same cost with `no_contact_grace` 2 and the contact-counter input plane.

The two arms tied (grace − nc +1.13 W − L on the UrbanMech, SE 2.9). The Hunchback's control stopped hiding at 3M.
The Preta, with the recipe's known-reply block, does not hide either
([Preta check](2026-12-18-preta-desert-hiding-check.md)). The UrbanMech Desert is the only cell that can separate
the two arms. **On fresh seeds and the current master, does one form beat the other in W − L on that cell? If not,
the choice goes by the secondary evidence already measured, which this entry states now.**

Whether a charge joins the retrain recipe at all is the user's decision. This file gives that decision a measured
tie-break, or makes explicit that there is none.

## Arms and seeds

UrbanMech Desert Mountain 2 mirror, 3M steps (616 updates), 2 × 1,000 greedy evals chained per run (eval seeds 1, 2).
Every config is the D-030 3M config of its arm (`hiding_next_configs.config("urbie", arm, seed, "kzero")`):
- the cell's `sb1202` config;
- `ent_coef_end` 0.005;
- known reply with zero fill;
- the arm's keys.

Only the seed and the run-name tag (`-tb1218`) change. Written by `tools/analysis/hiding_tiebreak_configs.py` and
pinned by `tests/test_no_contact_grace.py::test_hiding_tiebreak_queue_configs`.

| Arm | Seeds | Role |
|---|---|---|
| `ctl` | 9407, 9408 | step-1 gate (does the cell still hide?) and the Δ baseline of step 2 |
| `nc` | 9407, 9408, 9409 | one side of the contrast |
| `grace` | 9407, 9408, 9409 | the other side |

8 runs fill the 8 lanes in one wave. The contrast the rule decides on is grace − nc, which needs no control. So the
spare runs go to the two arms (3 seeds each), and the control keeps two seeds, enough for the gate. Seeds 9407–9409
are unused by any earlier Desert run: 9401 / 9402 were the screen's, 9403 a Locust run, 9405 / 9406 the D-030 3M file's.

Not changed from the D-030 3M configs, so the two files differ only by sim and observation:
- `auto_wake_pilot: true` is pinned in the `sb1202` base (master's default is now off);
- `obs_divided_java` is absent from the YAML, so it takes master's default, **on**. The D-030 3M runs trained with it
  off: inputs on divided lines differ.

## The sim change since the confirmation, measured

The confirmation trained at `1b7f6a9`; this file trains on the deploy after `99zh` (master `ae58e083` or later).

To size the drift, I re-read the six D-030 UrbanMech 3M checkpoints on master `ae58e083`:
- reading: `loss_anatomy.py run --arm base`, env seeds 1–1,000, compiled pathfinder `0d549d9e3973a716`;
- the frozen checkpoints load with `obs_divided_java` off (legacy), so this measures the sim and Princess change
  alone;
- compared with their close-out records at `1b7f6a9`.

Of each run's 1,000 games, 977–996 end with the same outcome and the same round. Per run the readings move by:
- W − L at most 0.5;
- s at most 0.1;
- S-idle at most 0.1.

Records: `runs/analysis_records/d035-readers/drift/` [M].

| Run | W − L `1b7f6a9` → `ae58e083` | s | same games |
|---|---|---|---|
| ctl 9405 / 9406 | +31.9 → +31.4 / +33.5 → +33.8 | 22.2 → 22.3 / 15.5 → 15.4 | 986 / 977 |
| nc 9405 / 9406 | +32.8 → +32.8 / +33.5 → +33.6 | 2.1 / 3.1 unchanged | 996 / 996 |
| grace 9405 / 9406 | +32.3 → +32.3 / +36.4 → +36.4 | 2.1 / 3.0 unchanged | 996 / 996 |

**Pooling, decided here.**
- **The grace − nc contrast is pooled across the two files.** Each file's contrast is within-file: same deploy, sim
  and observation for both arms. The sim drift on this cell is measured negligible. The observation change
  (`obs_divided_java`) applies to both arms alike. So the two contrasts estimate the same quantity unless the
  observation change interacts with the arm. The interaction check below tests that, and pooling is dropped if it
  fails.
- **Not pooled:** the step-1 gate, each arm's s and its Δ against the control. These are levels, and the observation
  change can move levels, so they are read on this file alone. Raw W − L is never pooled across files.

## Readings (close-out)

Per run, at the deploy head, from a clean detached worktree with the compiled pathfinder (fingerprint recorded) and a
`../megamek` symlink beside it:

1. `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1`: env seeds 1–1,000, greedy, cap 40.
2. `standoff_score.py score`: W / L / D, s (P / E), never in sight.
3. `loss_anatomy.cap_class`: S-fight and S-idle in % of games.
4. **Draw classes** A / A′ / B / C / D / H, using the D-030 classifier ("UrbanMech in-sight draws"). Scripts, kept
   out of the scratchpad: `runs/analysis_records/d035-readers/` (`classify.py`, `stats.py`, `ammo.py`; path
   constants to edit).
5. **Pooled W − L** per run: the 1,000 env-seed games plus the two box eval records (2 × 1,000) = 3,000 games, as
   D-030.
6. **From the event files** (training, sampling policy): charged rounds per game, which is
   −`reward/NoContactCostReward` / 0.1 per episode (run mean and last 10 %), and the training draw share
   (`charts/game_outcome`). Use `tb_summary.py`, or the readers' `tbwin.py` on extracted arrays. If T-1040 has landed
   by then, also report charged rounds on the greedy games.

The confirmation's UrbanMech numbers for the pooled contrast come from `runs/analysis_records/d030-3m/final.txt`
(per-run pooled W − L):

| Arm | 9405 | 9406 |
|---|---|---|
| ctl | +33.70 | +33.23 |
| nc | +32.30 | +35.07 |
| grace | +32.67 | +36.97 |

## Decision rule (committed before any run)

Notation:
- **W − L** is a run's pooled 3,000-game W − L.
- **s_p** is the training-seed SD, pooled over every arm × file cell of both files (each cell's sample variance,
  weighted by its degrees of freedom: 3 from the confirmation, 5 from this file). The confirmation alone gives
  s_p ≈ 2.1.
- **D₁** = mean(grace) − mean(nc) in the confirmation = **+1.13** (2 seeds each).
- **D₂** = the same contrast in this file (3 seeds each).

0. **Validity.** Every run completed (616 updates, 2,996,224 steps) on the deploy head, clean, compiled. Every eval has
   1,000 episodes, is deterministic, and carries the deploy-zone hash. A failed run is rerun before reading.

1. **Gate: does the control hide?** `ctl` mean s ≥ 10 % with both seeds ≥ 5 % (the screen's step-1 line).
   **If not:** the UrbanMech no longer hides on the current master's default observation, at least on these seeds.
   With the confirmation's 18.9 that makes the stand seed-dependent and smaller than any earlier reading.
   - Conclusion: no measured cell on the recipe still needs a charge. Recommend **neither** for the retrain recipe;
     the keys stay opt-in.
   - Steps 2–4 are reported as guard readings only: an arm with Δ(W − L) ≤ −2.5 against this file's control is
     named.

2. **Each arm removes the stand** (this file alone, against its `ctl`). An arm passes if:
   - (a) s ≤ 5 % on every seed;
   - (b) mean Δ(W − L) ≥ −2.5 (the 12-09 "solved" line);
   - (c) **in-sight stand check:** B + D draws, in % of games, exceed the control's by ≤ 5 points. B + D are the cap
     draws in sight in which the RL unit still has a usable weapon and nothing was dealt in the last 10 rounds.

   **Pre-run change, made after reading the confirmation and declared:** D-030's supplement counted all of S-idle.
   At 3M its "+5.5" for `grace` was mostly class C: the RL unit had no usable weapon left, an ammunition-limited
   draw, not a stand. Class C is now reported and no longer decisive. Under (c) as written, the confirmation's
   `grace` was about +1 over its control and would have passed.
   - **Neither arm passes:** the confirmation does not replicate on fresh seeds. Recommend **neither**, reporting
     which part failed per arm.
   - **One arm passes:** that arm is recommended. Step 3 is reported only.
   - **Both pass:** go to step 3.

3. **The contrast.**
   - **Interaction check:** pool only if |D₂ − D₁| ≤ 2 · s_p · √(2/2 + 2/3).
     - If it holds: D = (2·D₁ + 3·D₂) / 5 with SE = s_p · √0.4. Expected SE about 1.3 W − L.
     - If not: D = D₂ with SE = s_p · √(2/3), expected about 1.7. The entry reports that the observation change
       interacts with the arms.
   - **D ≥ +2 SE and D ≥ +2.0 points: `grace`.**
   - **D ≤ −2 SE and D ≤ −2.0 points: `nc`.**
   - **Otherwise: tie**, decided by step 4. If 1 SE ≤ |D| < 2 SE, the entry reports the lean beside the tie.

4. **Tie: the secondary criteria, already measured (D-030 3M, `1b7f6a9`), give `grace`.** In order:
   - (i) **Guard breaches.** The only guard reading past −2.5 of either arm at 3M is `nc`'s Locust (−2.58 on 5,000
     games). `grace` has none.
   - (ii) **W − L on the other cells.** `grace` is at or above `nc` on three of the four 3M cells: grace − nc is
     +1.13 UrbanMech, +2.49 Hunchback, −1.29 Trebuchet, +3.61 Locust; mean +1.49.
   - (iii) **Charge on cells that do not hide.** `grace` charges the non-hiding cells half (Hunchback) to a tenth
     (Locust) of `nc`'s rounds. That is the property the screen's tie rule preferred it for.

   The cost of `grace` is one more input plane: no slower on the box at 1M or 3M (D-030 "Box time"). A tie therefore
   recommends `grace`. One exception, decided now: if `grace` passes step 2 only because of the change in (c), the tie
   recommends `nc`. That is the case where `grace` fails (c) as D-030 wrote it, with S-idle more than 5 points over
   the control, while `nc` passes both forms.

5. **Always reported:**
   - per run: W / L / D, s (P / E), never in sight, S-fight / S-idle, draw classes, pooled W − L, charged rounds;
   - per arm: Δ against the control;
   - D₁, D₂, the pooled D and SE, and the interaction check;
   - the training draw share by window;
   - box hours against the estimate;
   - every prediction scored.

## Predictions (committed before any run)

| Quantity | Prediction | Confidence |
|---|---|---|
| step 1: `ctl` hides (mean s ≥ 10, both seeds ≥ 5) | yes | 75 % |
| `nc` passes step 2 / `grace` passes step 2 | yes / yes | 80 % / 75 % |
| interaction check holds (pooled) | yes | 85 % |
| \|D\| < 2 SE (tie) | yes | 80 % |
| branch | `grace` (tie or win) 65 %, `nc` 10 %, neither (gate or step 2) 25 % | — |
| wall time within ±15 % of 3.6 h | yes | 70 % |

A tie is the likely outcome, and it leads to the same recommendation the secondary evidence already gives. What the
file can change: an `nc` win, or a failed gate / replication. Each of these would reverse or remove the
recommendation, together about 35 %. That is the decision value of about 30 lane-h.

## Cost

Estimated with `hiding_tiebreak_configs.py --estimate`: **28.3 lane-h, 3.6 h wall** on 8 lanes (32.4 lane-h, 4.1 h if
every run is 15 % slower). The basis is the D-030 3M UrbanMech runs at `1b7f6a9`, 1.07–1.20 h per 1M steps with
8 lanes busy, and Hunchback-sized evals (~3 min). The cost of `obs_divided_java` on training speed is not measured.
It runs in the `99zh` file now (`d59c89d1`), whose rates can be checked before dispatch.

## Dispatch (for the director)

1. After `99zh-unit-state.yaml` drains: review and merge `d035-prep`.
2. Deploy master as D-030 was:
   - `git push box master`;
   - `docker compose build queue` and `docker compose up -d queue` (rebuilds the compiled pathfinder);
   - both game-hash references IDENTICAL in the image;
   - the smoke config through the inbox.
3. Record the head.
4. Copy the queue file under a dotted name, then rename it:
   - `scp configs/queue_hiding_tiebreak_1218.yaml box:megamek-gym/runs/queue_inbox/.99zi-hiding-tiebreak.yaml`;
   - `ssh box 'cd megamek-gym/runs/queue_inbox && mv .99zi-hiding-tiebreak.yaml 99zi-hiding-tiebreak.yaml'`.

   Use the next free prefix if `99zi` is taken.
5. Confirm pickup with `box_watch.py --until-event`. Check the first `run.json`: deploy head, compiled, `seed` 9407,
   exp name `...-tb1218`.

## Records (preparation)

- `tools/analysis/hiding_tiebreak_configs.py` (`--check`, `--estimate`), 8 configs in `configs/hiding_tiebreak_1218/`,
  and `configs/queue_hiding_tiebreak_1218.yaml`.
- `train_queue.py ... --parallel 8 --dry-run`: 24 commands (8 training + 16 evals).
- Every config loads without a warning (`obs_divided_java` on, `contact_counter_channel` on for `grace`).
- `test_hiding_tiebreak_queue_configs` added.
- The sim-drift re-read above.

## Runs

## Results

## Conclusion

## Next steps
