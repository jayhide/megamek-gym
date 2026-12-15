# Oracle-gap probe on three mirror cells (predicted reply beyond Preta vs Hunchback)

> **Bottom line** — *Oracle-gap probe beyond Preta vs Hunchback* · kind `experiment` · verdict `mixed`
> **Q:** Is there an oracle-over-reach gap on mirror cells, and where there is, does predicted reply recover it as on Preta vs Hunchback?
> **A:** Recovery is not a pairing fact: Jenner Desert gap +11.9 with pred recovering 85 % (62.3 / 72.4 / 74.2); UrbanMech Desert +4.6 inconclusive; Hunchback Woodland no gap. Pred costs 2.5-3x reach plus a predictor.

Date: 2026-12-02 · Status: **concluded 2026-12-05** — one gap cell (Jenner Desert, G = 11.9) and predicted reply
recovers it (S = 0.85, every seed apart); UrbanMech Desert sized, inconclusive (G = 4.6, all draws); Hunchback
Woodland no gap (G = 0.7, P = 0.0). Rule 3: "S is not a pairing fact" — the default question goes to the user.
(Prepared on branch `oracle-gap-probe`, a fast-forward of master `e1ff1b3` with no code change; ran on the box as
inbox file 95 behind `90-open-board-retrain-1202.yaml`, "Runs" below)
Git: prepared on megamek-gym `e1ff1b3`; **sim commit `39f3d84`** (last commit under `megamek_gym/`; `git diff
381d7bc..e1ff1b3 -- megamek_gym/ train_ppo.py eval.py train_queue.py` is empty); megamek unchanged (no Java).
**Deploy head: the head of this branch once master is fast-forwarded onto it.**

## Question

Predicted reply is confirmed on Preta vs Hunchback (Woodland): reach 82.15, predicted reply 88.83, Princess-reply
oracle 91.15, share S = 0.74 of the gap G = 9.0 ([2026-12-01-pred-reply-arm.md](2026-12-01-pred-reply-arm.md)).
Before the default question (the user's; user 2026-12-02: "not default yet, probe first"), two things are unknown
off that pairing:

1. **Is there a gap on mirror cells?** G = oracle − reach is the ceiling any opponent-prediction feature can
   recover. On the old sim, without reach, the Trebuchet Woodland mirror gained only +2.4 from the oracle and the
   Trebuchet Desert mirror +13.4 ([reply-woodland](2026-11-09-reply-woodland.md),
   [desert](2026-10-22-princess-reply-feature.md)); no mirror cell has been measured with reach on, or on this sim.
2. **Where there is one, does predicted reply recover it?** I.e. is S = 0.74 a fact of Preta vs Hunchback.

BACKLOG row "Predicted reply beyond Preta vs Hunchback (before any default decision)".

Design rule (CLAUDE.md "Project Goal"): the oracle arm reads Princess's own reply and is a **ceiling measurement,
never a feature**. The predictor is supervised on what the opponent did and is retrained, not redesigned, for
another opponent; the predicted-reply arm is the candidate.

## Cells

Three mirror cells of the open-board retrain on this sim (`sb1202`), chosen to differ in what the reply is and how
games end (`sb1129` profile, sim `7830c0d`: win %, draws, rounds):

| Cell | Why | `sb1129` 9401 / 9402 | Draws | Rounds |
|---|---|---|---|---|
| **Jenner, Desert Mountain 2** | The jumper: Princess's Jenner jumps, so her reachable set is large and least informative, the case where knowing *which* hex she picks should be worth most. Desert is the board with the largest old oracle gain (+13.4); the cell is loss-dominated (37 % losses), so a gap would come from losses. | 61.6 / 62.3 | 1–2 % | 13 |
| **UrbanMech, Desert Mountain 2** | The slow unit (2/3 MP): her reachable set is small, so reach already nearly pins the reply; and the draw / standoff cell (32–38 % draws, 20+ rounds), the profile of Preta vs Hunchback's gap (half draws). Tests whether a small reach set leaves anything to the oracle. | 48.2 / 53.2 | 32–38 % | 20–22 |
| **Hunchback, Woodland** | Same board and same opponent unit as the confirmed pairing; only the RL unit differs. Separates "Woodland / a Hunchback's reply" from "the asymmetric pairing". Short, decided games (2–3 % draws, 7 rounds). | 77.8 / 78.5 | 2–3 % | 7 |

Not chosen: Jenner Woodland (the oracle costs ~11× reach per env step there, ~30 h per run, against ~6× on
Desert: timing below); Locust Desert (seed-sensitive, bimodal in `sb1129`: a gap would be unreadable against
its seed spread; Locust oracle ~7× reach on Woodland); Trebuchet (its Woodland mirror is the old +2.4 reference,
but 86.6 % leaves little room); Preta (it is one half of the confirmed pairing).

## Arms

Per cell, every config = the cell's `configs/open_board_retrain_1202/<cell>[_s9402].yaml` with `exp_name` changed and
one key added (checked: loading both, only those fields differ); all 15 load with warnings as errors.

| Arm | Config (`configs/oracle_gap_og1202/`) | Delta | Seeds |
|---|---|---|---|
| reach | — | the `sb1202` runs of file 90: `cnn-mir-<unit>-<board>-sb1202__940{1,2}` (identical recipe, same sim) | 9401, 9402 |
| oracle | `<cell>_reachreply_s{1,2}.yaml` | `princess_reply_channels: true`, `cnn-mir-<unit>-<board>-reachreply-og1202` | 9401, 9402 |
| predictor | `<cell>_auxc05.yaml` | `aux_enemy_coef: 0.5`, `…-auxc05-og1202` (the 2026-11-10 / pr1201 predictor recipe) | 9401 |
| predicted reply | `<cell>_pred_s{1,2}.yaml` | `predicted_reply_channels: <placeholder>`, chained on the cell's predictor, argmax mode, `…-pred-og1202` | 9401, 9402 |

Two seeds per arm, matched to the reach arm's two `sb1202` seeds (the pr1201 entry used three; the reach arm here
exists with two, and a third reach seed would add runs to file 90 or a reach block here).

**Why oracle + predictor + pred in one file, not oracle first.** The Jenner oracle runs (~16 h) set this file's
wall time whatever else is in it; the other cells' oracle runs finish at ~3.5–6 h and would leave 4–6 lanes idle
for ~10 h. The whole predicted-reply chain of every cell (predictor + 2 pred runs + evals, Jenner's ~15.5 h on its
critical path) fits in those lanes, so it costs lane-hours that would otherwise idle, not wall time (lane schedule
below: ~17.5 h either way). A second file after an oracle-only first one would add ~16 h of wall (Jenner predictor
~6 h + pred ~9.4 h + evals) for the cells that pass the gate. The decision step is the pre-registered rule below:
predicted reply is *read* only in cells whose gate passes; in the other cells its runs are reported but carry no
share. Cost of the choice: ~51 lane-h spent on chains that may not be read (vs ~59 for oracle-only).

Evals: chained, 2 × `eval.py --deterministic --num-episodes 1000`, eval seeds 1 and 2, own config, on `latest.pt`
(update 616); labels `oracle-gap 2026-12 | <unit> <board> <arm> | seed <s>`. 24 evals (none on the predictor runs).
The reach arm's evals are file 90's (same protocol).

## Hypothesis and prediction

The oracle's value is the consequence of Princess's reply (where she stands, line of sight, the exchange at the
firing phase) per candidate hex. Reach already tells the agent where she *can* be, so the oracle adds what reach
does not pin down: most where her reachable set is large and her choice in it matters (a jumper), least where her
set is small (a slow unit) or games are decided in a few rounds of closing (Woodland mirrors, old +2.4 without
reach). Where a gap exists, the predicted-reply mechanism is not specific to the Preta vs Hunchback pairing, so S
lands near its 0.74 there — lower for the Jenner, whose reply hex is hardest to predict.

| Quantity | Prediction | Confidence |
|---|---|---|
| reach (`sb1202`) | within ±4 of `sb1129`: Jenner Desert ~62, UrbanMech Desert ~51, Hunchback Woodland ~78 | 70 % |
| G, Jenner Desert | **4–10, central 6** (gate passes) | 50 % |
| G, UrbanMech Desert | 0–3 (no gap) | 55 % |
| G, Hunchback Woodland | 0–3 (no gap) | 65 % |
| cells passing the gate | 1 of 3 (the Jenner) | 45 % |
| S in a cell passing the gate | 0.4–0.8 (Jenner lower than 0.74) | 50 % |
| predictor top-1 accuracy (eval `summary.pred_reply_acc`) | UrbanMech 0.70–0.85 > Hunchback 0.55–0.70 > Jenner 0.30–0.50 | 60 % |
| P = pred − reach in a no-gap cell | within ±2 (the block costs nothing where there is nothing) | 60 % |

Resolution: one run's seed SD ≈ 1.7 points (`sb1129` pairs without Locust Desert), so a two-seed arm mean has SE
≈ 1.2 and a difference of two such means ≈ 1.7; G ≥ 5 is ~3 SE. At G ≈ 6, S has SE ≈ 0.3: S is read in bands,
not to the second decimal.

## Decision rule

Per training seed: mean of the two eval seeds (1,000 deterministic games each, own config, `latest.pt` at update
616). Per arm and cell: mean of the two seeds. reach = the cell's `sb1202` runs; G = oracle − reach,
P = pred − reach, S = P / G.

0. **Reach validity.** The reach arm counts only if the `sb1202` run commit and this file's deploy head have no
   difference under `megamek_gym/ train_ppo.py eval.py train_queue.py` (both on sim `39f3d84`). If a `sb1202` cell
   turns seed-sensitive (|9401 − 9402| > 10, file 90's own rule), that cell is reported per seed and passes the gate
   only if both oracle seeds are ≥ 5 above the higher reach seed.
1. **Gate per cell** (the probe):
   - **G ≥ 5 and both oracle seeds above both reach seeds → gap.** Go to 2.
   - **G ≤ 3 → no gap**: the opponent-information line has little to recover in this cell; S not read; P reported
     per seed (a cost check for a default, step 3).
   - 3 < G < 5, or overlapping seeds → **sized, inconclusive**: P reported, S not read.
2. **Share per gap cell:**
   - **S ≥ 0.5 and both pred seeds above both reach seeds → recovers** (as on Preta vs Hunchback).
   - **0.25 ≤ S < 0.5, pred seeds above reach seeds → partial.**
   - **S < 0.25 or pred seeds overlapping reach seeds → does not carry.** If the cell's predictor accuracy is < 0.4,
     the reading is "predictor" (the jumper's reply was not learnable at this budget), not "mechanism", and it is
     stated so.
3. **Across cells (the answer to the BACKLOG row, input to the user's default decision):**
   - **≥ 1 gap cell, every gap cell "recovers", and no cell with P < −2 (both pred seeds below both reach seeds)
     → S is not a pairing fact.** Predicted reply recovers most of the oracle gap wherever there is one and is
     harmless where there is none; the default question goes to the user with this table and the cost caveats
     of the pr1201 entry (per-pairing predictor, ~1.7× reach training time on the box).
   - **≥ 1 gap cell, some gap cell "partial" or "does not carry" → S varies by pairing**: stays opt-in; the next
     question is what separates the cells (predictor accuracy, reply-set size), by replay / offline probe, not
     training.
   - **No gap cell (every cell no-gap or inconclusive) → on these mirrors the reply is worth little beyond
     reach.** A default would buy nothing here and cost ~1.7× training time plus a predictor per cell; the
     recommendation would be "opt-in for pairings with a measured oracle gap", and the gap's location (asymmetric
     standoffs) is the reading. The pred runs are still reported (P per seed).
   - **Any cell with P < −2 (pred seeds below reach seeds) → the block hurts training there**: reported and
     diagnosed by replay before any default; it outweighs a "recovers" elsewhere for the default question.
4. **Always reported:** per-seed W / L / D and rounds per arm and cell; where G and P come from (draws vs losses);
   predictor accuracy (predictor run final `losses/aux_acc`, pred runs' `charts/pred_reply_acc` last 20 updates,
   eval `summary.pred_reply_acc`); train hours and SPS per arm (the oracle-cost estimate below scored); every
   prediction above scored confirmed / missed.

## Cost

**Env-step timing (workstation, 2026-12-02, this tree, random legal actions, 600 steps per layout, one thread per
process, 9–14 processes at once):** ms per step, reach vs reach + oracle reply:

| Layout | reach | + oracle | ratio |
|---|---|---|---|
| Preta vs Hunchback, Woodland (reference) | 9.3 | 47.7 | 5.1 |
| Jenner Desert | 25.2 | 145.4 | 5.8 |
| Jenner Woodland | 16.9 | 188.4 | 11.1 |
| UrbanMech Desert | 12.2 | 27.6 | 2.3 |
| UrbanMech Woodland | 4.7 | 14.3 | 3.0 |
| Hunchback Woodland | 6.3 | 22.0 | 3.5 |
| Hunchback Desert | 8.7 | 27.9 | 3.2 |
| Trebuchet Woodland / Desert | 9.7 / 13.8 | 58.6 / 49.8 | 6.0 / 3.6 |
| Preta Woodland / Desert | 19.3 / 16.4 | 108.8 / 66.1 | 5.6 / 4.0 |
| Locust Woodland | 35.5 | 244.0 | 6.9 |

(Absolute numbers vary with machine load between the two batches; the ratio is what is used.) Calibrated on the
reference pairing, whose box oracle run took 2.6× its reach run (12.5 vs 4.8 h) at a workstation ratio of 5.1:
box oracle ≈ box reach × (1 + 0.39 × (ratio − 1)); box reach = the cell's `sb1129` mean train hours. The pred arm
is taken at the pr1201 box ratio (8.2 / 4.8 = 1.7 × reach), the predictor at 1.05 × reach (5.0 / 4.8). Evals:
oracle ~1.5 / 0.5 / 0.3 h (Jenner / Hunchback / UrbanMech; pr1201 oracle 0.8 h), pred ~0.4 / 0.3 / 0.2 h.

| Cell | reach (`sb1129`) | oracle | predictor | pred |
|---|---|---|---|---|
| Jenner Desert | 5.5 h | **~16 h** (an additive-ms model gives ~22 h) | ~5.8 h | ~9.4 h |
| Hunchback Woodland | 2.9 h | ~5.7 h | ~3.0 h | ~4.9 h |
| UrbanMech Desert | 2.25 h | ~3.4 h | ~2.4 h | ~3.8 h |

Lane schedule on 8 lanes (the runner starts the first ready entry in file order; evals sit right after their run):
t = 0 the six oracle runs + the Jenner and Hunchback predictors; ~3 h the UrbanMech predictor; ~4 h the two
Hunchback pred runs; ~5.5–6.7 h the UrbanMech and Jenner pred runs; Jenner pred done ~15–16 h; Jenner oracle done
~16 h + evals → **~17.5 h wall (range 16–24 h, the Jenner oracle's)**; **~110 lane-h** (oracle 50, predictors 11,
pred 36, evals 13), ~79 % lane use. Oracle only would be ~59 lane-h at the same ~17.5 h.

## Queue

One file, `configs/queue_oracle_gap_og1202.yaml` (inbox name `95-oracle-gap-probe.yaml`): 15 training entries
(6 oracle, 3 predictors, 6 pred chained `after: og-<cell>-auxc05` + `checkpoint_field: predicted_reply_channels`) +
24 chained evals = **39 commands**, longest first. Dry run (`train_queue.py … --parallel 8 --dry-run`): 39 runs,
each pred entry printing `after og-<cell>-auxc05: trains from a copy of … with predicted_reply_channels: a copy of
<og-<cell>-auxc05>/checkpoints/latest.pt`. The chain mechanics are the pr1201 ones (docs/training.md "Chained
training entries"; immutable predictor copy per pred run, sha256-checked at every load).

**Smoke (workstation, 2026-12-02, this tree, compiled pathfinder, no JVM):** scratch copies of the Jenner Desert
predictor / pred / oracle, UrbanMech Desert predictor / pred and Hunchback Woodland oracle configs (2 envs × 64
steps × 2 updates) as one queue with chained 2-episode evals: 10 / 10 succeeded in 64 s. The pred runs' `config.yaml`
name the queue-dir copies (`checkpoints/01_j-aux.pt`, `06_u-aux.pt`) with their sha256; the Jenner predictor
logged `losses/aux_acc` and `charts/aux_valid_frac` (0.41–0.55), the Jenner pred run `charts/pred_reply_acc`, and
both pred evals `summary.pred_reply_acc` (an untrained predictor; 4 and 25 valid decisions).

## Runs

Box queue `runs/queue__20261204_080929` (inbox file 95), started 2026-12-04 08:09, finished 2026-12-05 14:05
(**~30 h wall**, against ~17.5 h planned); 39 / 39 entries `success` (15 training, 24 chained evals). Every run
and every eval record (the reach arm's included) is on megamek-gym **`609ff52`**, `dirty: false`, branch master,
pathfinder **compiled** (fingerprint `82d9db2d1d6c7169`), deploy-zones hash `ba2eda63870c`; every eval is greedy,
1,000 episodes, own config, `latest.pt` at update 616. Rule 0: the `sb1202` reach runs of file 90 ran on the same
commit `609ff52` (file 90 was deployed on a head containing this branch), so the diff is empty by identity.
Predictor copies: each pred run's `queue.after` names the cell's `…-auxc05-og1202__9401` `latest.pt`
(sha256 `e7e46bbc2c94…` Jenner, `0da5378d3307…` UrbanMech, `9eb397237338…` Hunchback); the queue-dir copy and the
source both re-hash to the recorded value (checked locally, 2026-12-05).

| Cell | Arm | Runs (`runs/cnn-mir-<cell>-…`) | Train h (s1 / s2) | SPS |
|---|---|---|---|---|
| Jenner Desert | reach | `sb1202__9401__20261203_174436`, `__9402__20261203_181453` | 4.30 / 4.52 | 193 / 184 |
| | oracle | `reachreply-og1202__9401__20261204_080930`, `__9402__…_080932` | 29.40 / 29.27 | 28 / 28 |
| | predictor | `auxc05-og1202__9401__20261204_080935` | 6.60 | 126 |
| | pred | `pred-og1202__9401__20261204_144553`, `__9402__…_162309` | 13.07 / 12.58 | 63 / 66 |
| UrbanMech Desert | reach | `sb1202__9401__20261204_055236`, `__9402__…_055255` | 2.25 / 2.21 | 370 / 376 |
| | oracle | `reachreply-og1202__9401__20261204_080946`, `__9402__…_080951` | 8.06 / 7.86 | 103 / 105 |
| | predictor | `auxc05-og1202__9401__20261204_140806` | 6.52 | 127 |
| | pred | `pred-og1202__9401__20261204_203921`, `__9402__…_203923` | 6.62 / 6.76 | 125 / 123 |
| Hunchback Woodland | reach | `sb1202__9401__20261204_024053`, `__9402__…_035707` | 3.16 / 3.01 | 263 / 276 |
| | oracle | `reachreply-og1202__9401__20261204_080937`, `__9402__…_080942` | 9.17 / 9.15 | 90 / 90 |
| | predictor | `auxc05-og1202__9401__20261204_080942` | 5.97 | 139 |
| | pred | `pred-og1202__9401__20261204_163150`, `__9402__…_173011` | 7.70 / 7.65 | 108 / 108 |

(`hbk` = `hbk-woodland`, `urbie` = `urbie-desert`, `jenner` = `jenner-desert` in the run names.)

## Results

Per training seed: mean of eval seeds 1 and 2 (1,000 greedy games each). W / L / D in % of games; rounds = mean
episode length; pred acc = eval `summary.pred_reply_acc` (eval 1 / eval 2).

**Jenner, Desert Mountain 2**

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 58.9 / 61.7 | 60.30 | 37.75 | 1.95 | +22.6 | 13.2 | — |
| reach | 9402 | 66.7 / 62.0 | 64.35 | 33.65 | 2.00 | +30.7 | 12.7 | — |
| oracle | 9401 | 73.4 / 74.7 | 74.05 | 22.70 | 3.25 | +51.4 | 13.4 | — |
| oracle | 9402 | 75.4 / 73.3 | 74.35 | 21.95 | 3.70 | +52.4 | 14.0 | — |
| pred | 9401 | 72.2 / 74.3 | 73.25 | 23.20 | 3.55 | +50.1 | 14.7 | 0.436 / 0.423 |
| pred | 9402 | 71.6 / 71.5 | 71.55 | 24.30 | 4.15 | +47.3 | 14.3 | 0.445 / 0.447 |
| **means** | | | reach **62.33**, oracle **74.20**, pred **72.40** | 35.70 / 22.33 / 23.75 | 2.0 / 3.5 / 3.9 | +26.6 / +51.9 / +48.7 | | |

**UrbanMech, Desert Mountain 2**

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 53.8 / 54.5 | 54.15 | 12.55 | 33.30 | +41.6 | 20.6 | — |
| reach | 9402 | 53.5 / 54.6 | 54.05 | 12.75 | 33.20 | +41.3 | 20.8 | — |
| oracle | 9401 | 58.3 / 57.6 | 57.95 | 16.65 | 25.40 | +41.3 | 17.7 | — |
| oracle | 9402 | 58.7 / 60.1 | 59.40 | 18.10 | 22.50 | +41.3 | 16.5 | — |
| pred | 9401 | 56.6 / 55.0 | 55.80 | 11.35 | 32.85 | +44.5 | 20.6 | 0.817 / 0.813 |
| pred | 9402 | 63.9 / 66.1 | 65.00 | 16.55 | 18.45 | +48.5 | 16.2 | 0.769 / 0.764 |
| **means** | | | reach **54.10**, oracle **58.68**, pred **60.40** | 12.65 / 17.38 / 13.95 | 33.3 / 24.0 / 25.7 | +41.5 / +41.3 / +46.5 | | |

**Hunchback, Woodland**

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 79.1 / 77.6 | 78.35 | 19.45 | 2.20 | +58.9 | 7.2 | — |
| reach | 9402 | 78.2 / 78.7 | 78.45 | 19.00 | 2.55 | +59.5 | 7.4 | — |
| oracle | 9401 | 78.1 / 78.5 | 78.30 | 19.05 | 2.65 | +59.3 | 7.6 | — |
| oracle | 9402 | 79.1 / 80.6 | 79.85 | 17.55 | 2.60 | +62.3 | 7.5 | — |
| pred | 9401 | 78.0 / 79.3 | 78.65 | 18.65 | 2.70 | +60.0 | 7.2 | 0.801 / 0.807 |
| pred | 9402 | 77.7 / 78.6 | 78.15 | 19.40 | 2.45 | +58.8 | 7.3 | 0.798 / 0.798 |
| **means** | | | reach **78.40**, oracle **79.08**, pred **78.40** | 19.23 / 18.30 / 19.03 | 2.4 / 2.6 / 2.6 | +59.2 / +60.8 / +59.4 | | |

### The rule, step by step

| Cell | Step 0 | G = oracle − reach | Gate (step 1) | P = pred − reach | S = P / G | Step 2 |
|---|---|---|---|---|---|---|
| Jenner Desert | valid; reach seeds 4.1 apart (not seed-sensitive) | **+11.88** | both oracle seeds (74.05, 74.35) above both reach seeds (60.30, 64.35) → **gap** | **+10.08**, both pred seeds (73.25, 71.55) above both reach seeds | **0.85** | **recovers** |
| UrbanMech Desert | valid; reach seeds 0.1 apart | **+4.58** | 3 < G < 5 → **sized, inconclusive** (oracle seeds above reach seeds, but G < 5) | +6.30 (seeds +1.70 / +10.90) | not read | — |
| Hunchback Woodland | valid; reach seeds 0.1 apart | **+0.68** | G ≤ 3 → **no gap** | **+0.00** (seeds +0.25 / −0.25) | not read | — |

**Step 3:** one gap cell (Jenner Desert), it "recovers", and no cell has P < −2 (the lowest per-seed P is −0.25,
Hunchback 9402) → **"S is not a pairing fact"**: predicted reply recovers most of the oracle gap where there is
one and is harmless where there is none. The branch is not ambiguous on these numbers: the one gap cell is far
past every threshold (G ≈ 7 SE, S 0.85 with every pred seed 7+ points above every reach seed), and the cells that
do not pass the gate do not enter the branch's conditions except through P < −2, which no seed approaches. Its
strength is limited by its breadth: **one** gap cell, so "wherever there is one" rests on Jenner Desert here plus
Preta vs Hunchback (S = 0.74) in the pr1201 entry.

### Where G and P come from (step 4)

- **Jenner Desert: losses.** The oracle cuts losses 35.7 → 22.3 (−13.4) with draws +1.5; pred cuts them to 23.8
  (−12.0) with draws +1.9. W − L +26.6 → +51.9 (oracle) / +48.7 (pred). Games 1–1.5 rounds longer.
- **UrbanMech Desert: draws, split both ways.** The oracle turns 9.3 points of draws into +4.6 wins and +4.7
  losses: W − L is unchanged (+41.5 → +41.3, both seeds +41.3), games 3.6 rounds shorter. So the win-% gap of 4.6 is
  "more games decided", not "better play" — on W − L the oracle buys nothing here. Pred seed 9402 is the arm's
  outlier: draws 33 → 18, wins +11, losses +4, W − L +48.5, i.e. above the oracle on both win % and W − L; pred
  9401 is nearly the reach policy (draws 32.9). This is the cell's known standoff (Princess parked at (4,3) behind
  the ridge, [Desert parking](2026-12-04-desert-princess-parking.md)), which one pred seed leaves and the other does
  not — the same picture as the Locust Desert draw plateau ([exposure readings](2026-12-04-exposure-readings.md) C);
  two seeds cannot say whether it is the block or a seed draw (not read: S is not read in an inconclusive cell).
- **Hunchback Woodland: nothing.** Every arm within 1.5 points on win %, losses and draws; the oracle's best seed
  (79.85) is +1.4 above the best reach seed, the other below both.

### Predictor accuracy

| Cell | predictor run final `losses/aux_acc` | pred runs `charts/pred_reply_acc`, last 20 updates (s1 / s2) | eval `pred_reply_acc` (mean of 4) |
|---|---|---|---|
| Jenner Desert | 0.449 (last 20: 0.460) | 0.429 / 0.434 | 0.438 |
| UrbanMech Desert | 0.809 (0.804) | 0.759 / 0.747 | 0.791 |
| Hunchback Woodland | 0.833 (0.840) | 0.787 / 0.763 | 0.801 |

The Jenner's predictor names Princess's firing-phase hex 44 % of the time under greedy play and still recovers
85 % of the gap: as on Preta vs Hunchback (0.59 → S 0.74), top-1 accuracy is not what binds — the misses are
presumably neighbouring hexes with near-identical planes (not measured).

### Cost (scored against the entry's estimate)

| Cell | oracle h (est. → measured) | predictor h | pred h | oracle / reach | pred / reach |
|---|---|---|---|---|---|
| Jenner Desert | ~16 → **29.3** | ~5.8 → 6.6 | ~9.4 → 12.8 | 6.6× | 2.9× |
| UrbanMech Desert | ~3.4 → **8.0** | ~2.4 → 6.5 | ~3.8 → 6.7 | 3.6× | 3.0× |
| Hunchback Woodland | ~5.7 → **9.2** | ~3.0 → 6.0 | ~4.9 → 7.7 | 3.0× | 2.5× |

(reach = the cell's `sb1202` mean train hours.) Every estimate was low: training lane-hours 166 (oracle 93,
predictors 19, pred 54) against ~97 planned, wall ~30 h against ~17.5 h. The calibration took box reach from
`sb1129` hours and the oracle factor from one pairing's ratio (2.6×); measured here the oracle costs 3–6.6× reach
and the pred arm 2.5–3× reach (pr1201: 1.7×), with eight oracle / predictor processes sharing the box. For a
default the training cost is the relevant number: **a predicted-reply cell costs ~2.5–3× its reach run plus a
~6 h predictor** on the box as it runs today.

### Predictions scored

| Prediction | Measured | Scored |
|---|---|---|
| reach within ±4 of `sb1129` (Jenner ~62, UrbanMech ~51, Hunchback ~78) | 62.3 / 54.1 / 78.4 | confirmed |
| G Jenner Desert 4–10, central 6 | 11.9 | **missed** (higher) |
| G UrbanMech Desert 0–3 | 4.6 | **missed** (higher; all draws) |
| G Hunchback Woodland 0–3 | 0.7 | confirmed |
| cells passing the gate: 1 of 3 (the Jenner) | 1 (the Jenner) | confirmed |
| S in a gap cell 0.4–0.8, Jenner below 0.74 | 0.85 | **missed** (higher) |
| predictor accuracy UrbanMech 0.70–0.85 > Hunchback 0.55–0.70 > Jenner 0.30–0.50 | 0.79 / 0.80 / 0.44 | **missed** (Hunchback above its band and ≈ UrbanMech; Jenner and UrbanMech in band) |
| P in a no-gap cell within ±2 | Hunchback +0.0 | confirmed |
| oracle / pred / wall cost | above | **missed** (1.4–2.4× low) |

The direction of every miss on the result is the same: the jumper's reply is worth more, and the learned version
of it recovers more, than predicted.

## Conclusion

On three mirror cells of the deployed sim, the Princess-reply oracle adds something beyond the reach planes in
one: the Jenner on Desert Mountain 2 (+11.9 win %, all of it fewer losses). There the opponent-agnostic predicted
reply recovers 85 % of it (+10.1, both seeds far apart from reach), with a predictor that names her hex only 44 %
of the time. On the Hunchback Woodland mirror there is nothing to recover (oracle +0.7) and the block costs nothing
(P = 0.0). The UrbanMech Desert cell is inconclusive by the rule (G = 4.6), and its gap is not a better exchange
but more decided games: the oracle's W − L is unchanged; one predicted-reply seed escapes the ridge standoff (65 %,
draws 18 %) and one does not. Rule 3's first branch fires: **the share S is not a fact of Preta vs Hunchback**; the
predicted-reply block recovers most of the oracle gap where there is one (two cells now, S 0.74 and 0.85) and is
harmless where there is none. The prediction that a jumper's reply is hard to learn was wrong in the useful
direction.

**Open decision (the user's), unchanged in form, now with breadth:** make `predicted_reply_channels` the
checked-in default (a "reach + predicted reply" scoreboard column)? For: +10 points where a gap exists (2 of 4
cells measured), ±0 elsewhere, opponent-agnostic in form (supervised on what the opponent did). Against: every cell
becomes a two-stage chain (a ~6 h predictor, hash-pinned, retrained per pairing and per opponent) and the policy run
costs ~2.5–3× reach on the box today; the gap cannot be known without an oracle run, which costs more than the pred
arm itself; and against a non-deterministic opponent (self-play, the roadmap's item 4) the predictor's value is
untested. **Experimenter recommendation:** adopt it as the recipe for the *next* full scoreboard retrain (a new
BASELINES column, reach column kept), not as a retrain now: the rule says it does not hurt, the cost is lane-hours
the box has, and doing it inside the next scheduled retrain avoids a separate ~3× retrain of 24 cells. Before then,
nothing about the melee roadmap item depends on it.

No default, recipe, BASELINES column or design statement was changed by this entry.

## Next steps

- **UrbanMech Desert: is the standoff exit the block or the seed?** (BACKLOG, proposed) Pred 9402 leaves the
  ridge standoff (draws 18 %) where pred 9401 and both reach seeds do not (33 %). Eval-only replay:
  `tools/analysis/mirror_draw_diagnosis.py` on the four reach / pred checkpoints (same seeds), classify the draws
  (never met / parked at (4,3) / other) and where the 9402 policy's games diverge. Decides whether the pred block
  helps against the parked-Princess standoff or one seed found the exit, as the Locust Desert runs do. Workstation,
  ≤ 4 processes, ~1 h.
- **Pred-arm step cost** (BACKLOG, proposed): the pred arm trains at 2.5–3× reach on the box (pr1201 measured
  1.7×); profile where its step time goes (`tools/bench/bench_sim.py` with the predicted-reply layout: predictor
  forward vs the reply plan search per candidate hex since `054ebdd`) before a default makes it every cell's cost.
  Workstation, ~1 h; code changes only if a speed-up is gate-identical.
- The default question is the user's (above); nothing else follows from this probe until it is decided.

## Dispatch (for the user / dispatcher)

1. **After** `90-open-board-retrain-1202.yaml` has drained (its `sb1202` Jenner Desert, Hunchback Woodland and
   UrbanMech Desert runs are this file's reach arm; dropping this file earlier only queues it behind file 90).
2. **Deploy**: `git merge --ff-only oracle-gap-probe` on master (configs and docs only), `git push box master`.
   Check rule 0: `git diff <sb1202 run commit>..master -- megamek_gym/ train_ppo.py eval.py train_queue.py` is empty;
   if anything was merged under those paths since file 90's deploy head, the reach arm must be added to this file
   (the `sb1202` configs with `exp_name …-reach-og1202`, ~32 lane-h, no wall cost) before dropping it. No container
   restart is needed (the daemon already runs chained training entries: pr1201 used them).
3. **Drop**: `scp configs/queue_oracle_gap_og1202.yaml box:megamek-gym/runs/queue_inbox/.95-oracle-gap-probe.yaml`
   then `ssh box 'cd megamek-gym/runs/queue_inbox && mv .95-oracle-gap-probe.yaml 95-oracle-gap-probe.yaml'`.
4. **Confirm 8 lanes**: `box_watch.py --until-event` until the eight first-fill `lane: … train started` lines
   (`og-jenner-desert-reachreply-s1`, `-s2`, `og-jenner-desert-auxc05`, `og-hbk-woodland-reachreply-s1`, `-s2`,
   `og-hbk-woodland-auxc05`, `og-urbie-desert-reachreply-s1`, `-s2`); spot-check one run's `run.json` after the next
   sync (commit = deploy head, `dirty: false`, `pathfind` compiled). Fill "Runs".
5. **Close-out**: per cell and arm the eval JSON `summary` blocks (`cnn-mir-<unit>-<board>-{reachreply,pred}-og1202__940*`
   and the `sb1202` reach runs), the predictor copies and sha256 from each pred run's `run.json` (`queue.after`),
   predictor accuracy from TensorBoard (`tb_summary.py`), the rule above; BACKLOG row, README index row, SUMMARY.md
   if the story moved.
