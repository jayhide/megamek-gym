# Oracle-gap probe, round two: five more cells for the predicted-reply default

> **Bottom line** — *Oracle-gap probe, round two* · kind `experiment` · verdict `mixed`
> **Q:** On which further cells does the reply oracle beat reach, and does predicted reply recover that gap?
> **A:** Pred gains on Preta Desert (64.0 to 77.2, oracle 79.9) and Hunchback Desert (56.7 to 72.0, oracle 77.3); 3 other cells +2 to +3, inconclusive. Over 9 cells never below reach, mean +6.6. Default left to the user.

Date: 2026-12-06 · Status: **concluded 2026-12-07 — rule 4 "broad"**: predicted reply gains in 2 of 5 new cells
(Preta Desert +13.1, Hunchback Desert +15.4; both gap cells, S 0.82 / 0.75), nothing hurts; Trebuchet Desert
(G +4.975, P +3.2), Jenner Woodland (P +2.2) and Preta Woodland (P +2.4) sized, inconclusive (inbox
`97-oracle-gap-round-two.yaml`, box queue `runs/queue__20261206_150842`, ran on deploy `330b77e`)
Git: prepared on megamek-gym `ca14ad2` (master); configs, queue and this entry only, no code change. Box deploy today:
`13fcbec`; `git diff 13fcbec ca14ad2 --stat -- megamek_gym train_ppo.py train_queue.py eval.py` is empty, so the
deploy is needed only to carry the new configs / queue file. Sim = `39f3d84` behaviour (below, "Reach arm"); megamek
unchanged (no Java).

## Question

On which further scoreboard cells does the Princess-reply oracle show a gap over the reach recipe, and does the
learned `predicted_reply_channels` block recover it there?

The open user decision (make predicted reply the recipe of the next scoreboard retrain) rests on two gap cells
(Preta vs Hunchback Woodland: G 9.0, S 0.74, [pr1201](2026-12-01-pred-reply-arm.md); Jenner Desert: G 11.9, S 0.85,
[round one](2026-12-02-oracle-gap-probe.md)), one cell with none (Hunchback Woodland: G 0.7, P 0.0) and one draw cell
whose gap is the standoff seed ([UrbanMech Desert](2026-12-05-pred-reply-followups.md) A). A pred column costs every
cell a ~6 h predictor and a pred run at ~2.5–3× reach on the box; whether it is worth that depends on how many cells
the block gains in, which two gap cells cannot say. BACKLOG row "Oracle-gap probe, round two".

Design rule (CLAUDE.md "Project Goal"): the oracle reads Princess's own reply and is a **ceiling measurement, never
a feature**. The predicted-reply arm is the candidate; its predictor is supervised on what the opponent did.

## Cells

**Selection rule.** The two gap cells admit three explanations of where opponent information pays beyond the reach
planes: **(H1) the jumper** (the Jenner: a large reachable set, her choice in it matters), **(H2) the board**
(Desert Mountain 2: ridges and pits make the exchange depend on which hex she takes), **(H3) the Preta as the RL
unit** (the confirmed pairing's unit, long-range PPC play). Round two takes the cells that separate them, among the
scoreboard cells where the losses are (the Desert column, 62.3 mean, is the scoreboard's weakest; the Jenner loses
20–36 % on every board), and leaves out (a) the seed-sensitive cell (Locust Desert, `sb1202` seeds 52 / 70: a gap is
unreadable against its spread), (b) the cells already measured, (c) cells at ≥ 85 % (Trebuchet Woodland 86.7). Draw
cells are kept but read with a W − L criterion (rule below), because round one's UrbanMech gap was draws traded both
ways.

| Cell | Tests | reach `sb1202` 9401 / 9402 (W / L / D %, mean) | Rounds | Arms |
|---|---|---|---|---|
| **Trebuchet, Desert Mtn 2** | H2 without H1 / H3: a non-jumper, decided games (6 % draws); on the old sim, without reach, this mirror's oracle gain was +13.4 ([desert](2026-10-22-princess-reply-feature.md)) | 75.55 / 75.55 (75.6 / 18.5 / 6.0) | 9 | full |
| **Preta, Desert Mtn 2** | H2 + H3; losses and draws (15 / 21 %) | 63.95 / 64.10 (64.0 / 15.2 / 20.8) | 20 | full |
| **Hunchback, Desert Mtn 2** | H2 on a draw cell (the ridge standoff, 28 % draws): does the UrbanMech's "decided games, W − L unchanged" repeat; cheapest oracle | 58.30 / 55.00 (56.6 / 15.4 / 28.0) | 18 | full |
| **Jenner, Woodland** | H1 without H2: the jumper off Desert; 20.5 % losses | 77.35 / 77.30 (77.3 / 20.5 / 2.2) | 9 | pred only |
| **Preta, Woodland** | H3 without H2 and without the asymmetric pairing (Preta mirror on the confirmed pairing's board) | 80.65 / 81.25 (81.0 / 14.6 / 4.5) | 21 | pred only |

**Full vs pred only.** For the user's decision the quantity that matters is P = pred − reach: what the
generalizable block gains. G = oracle − reach only adds the reading "nothing to recover" vs "not recovered" when P ≈ 0,
and in both gap cells measured so far S ≥ 0.74 with predictors of 0.44–0.59 top-1, so the "not recovered" branch
has the lower prior. The oracle is run where it costs about as much as the pred chain beside it (≤ ~15 h per run:
the three Desert cells). On Jenner Woodland and Preta Woodland it would cost ~46 h and ~27 h per run (table below):
Jenner Woodland's alone would set the wall time past 46 h, Preta Woodland's adds ~56 lane-h and 2.5–6 h of wall
(simulated schedule). Those two cells get the pred arm only, read by P (what opponent information is worth there to
a generalizable feature) with its own rule. Not chosen: Grasslands cells (reach 6–10 h on the box: the oracle
unaffordable, and a predictor + pred chain, not timed here, would be ~3× reach on the critical path), Locust Woodland
(round one's timing: 244 ms per oracle step, ~59 h per oracle run by the model below; a pred-only Locust cell is a
follow-up).

## Arms

Per cell, every config = the cell's `configs/open_board_retrain_1202/<cell>[_s9402].yaml` with `exp_name` changed
and one key added (checked: 3 diff lines per file, all 21 load with warnings as errors).

| Arm | Config (`configs/oracle_gap_og1206/`) | Delta | Seeds |
|---|---|---|---|
| reach | — | the `sb1202` runs of file 90: `cnn-mir-<cell>-sb1202__940{1,2}` and their eval records | 9401, 9402 |
| oracle (full cells) | `<cell>_reachreply_s{1,2}.yaml` | `princess_reply_channels: true`, `cnn-mir-<cell>-reachreply-og1206` | 9401, 9402 |
| predictor | `<cell>_auxc05.yaml` | `aux_enemy_coef: 0.5`, `…-auxc05-og1206` (the pr1201 / og1202 recipe) | 9401 |
| predicted reply | `<cell>_pred_s{1,2}.yaml` | `predicted_reply_channels: <placeholder>`, chained on the cell's predictor, argmax mode, `…-pred-og1206` | 9401, 9402 |

Recipe steps (3M, 616 updates) as the scoreboard and round one. The [6M budget](2026-12-04-budget-6m.md) experiment
(concluded `26cb668` while this was prepared: inconclusive overall, Locust Desert budget-limited, Hunchback Desert
+4.15 at 6M, Jenner Desert flat) does not move the recipe; every arm here shares the 3M budget, so the comparisons
stay like for like (a budget-limited Hunchback Desert limits reach, oracle and pred alike). Evals: chained, 2 × `eval.py --deterministic --num-episodes 1000`,
eval seeds 1 and 2, own config, `latest.pt`; labels `oracle-gap r2 2026-12 | <unit> <board> <arm> | seed <s>`.

**Reach arm.** The `sb1202` runs trained on `609ff52` (first-fill on `f4e75bf`, no `megamek_gym/` difference).
`git diff 609ff52 ca14ad2 -- megamek_gym train_ppo.py eval.py train_queue.py` touches the RL physical API
(`bb13acf`, `48b8cbe`: `rl_physical` default `none`, unset in these configs) and `passive_opponent_starts.json`
(`9c85b3c`: measured counts only, every excluded list unchanged; none on these boards). **Game-hash gate on
`ca14ad2`** (clean worktree, compiled pathfinder fingerprint `82d9db2d1d6c7169` = the deploy's):
`tools/validation/game_hash.py check tests/data/game_hashes.json --jobs 4` → 296 games in 37 cells, **IDENTICAL**
(reference sim `39f3d84`). The reach arm is like for like.

## Hypothesis and prediction

Round one's misses all went one way: the jumper's reply was worth more, and the learned version recovered more,
than predicted. The Desert board makes the exchange depend on which hex she takes (ridge lines, pits): a gap on both
Desert cells without the jumper is H2. The Woodland mirrors measured so far had none (Hunchback 0.7; Trebuchet +2.4
on the old sim), so off Desert a gain needs the jumper (H1).

| Quantity | Prediction | Confidence |
|---|---|---|
| G, Trebuchet Desert | 3–9, central 5; from losses | 50 % |
| G, Preta Desert | 4–10, central 6; losses and draws | 50 % |
| G, Hunchback Desert | 2–7, mostly draws; ΔW − L < 5 (not a gap in play) | 60 % |
| gap cells among the three full cells | 1–2 | 55 % |
| S in a gap cell | 0.6–1.0 | 55 % |
| P, Jenner Woodland | 3–8, central 5 (pred gains) | 45 % |
| P, Preta Woodland | 0–4, central 2 (no gain or inconclusive) | 55 % |
| any cell with P < −2 | none | 80 % |
| predictor top-1 (eval `pred_reply_acc`) | Hunchback D 0.75–0.85, Trebuchet D 0.55–0.75, Preta D / W 0.5–0.7, Jenner W 0.35–0.5 | 50 % |
| step 3 branch | broad 45 %, narrow 45 %, hurts 10 % | — |
| cost | below ("Cost"), each training run within ±25 % | 60 % |

Resolution (round one): one run's seed SD ≈ 1.7, a two-seed arm mean SE ≈ 1.2, a difference of two such means ≈ 1.7;
5 points ≈ 3 SE. W − L has about twice the SE of win % (two shares move).

## Decision rule

Per training seed: mean of the two eval seeds (1,000 greedy games each, own config, `latest.pt` at update 616). Per
arm and cell: mean of the two seeds. reach = the cell's `sb1202` runs; G = oracle − reach, P = pred − reach (win %),
S = P / G; ΔWL = change of W − L (points) against reach.

0. **Reach validity.** The reach arm counts if the deploy head's `megamek_gym/` differs from `ca14ad2`'s by nothing
   (game-hash gate above). If a cell's reach seeds are > 10 apart, the cell is reported per seed and passes a gate
   only if both arm seeds are ≥ 5 above the higher reach seed (round one's rule 0).
1. **Gate per full cell:**
   - **G ≥ 5, both oracle seeds above both reach seeds, and ΔWL(oracle) ≥ 5 → gap.** Go to 2.
   - **G ≥ 5 but ΔWL(oracle) < 5 → "decided games"** (draws traded into wins and losses, as UrbanMech Desert):
     not a gap in play; S not read; P and ΔWL(pred) reported.
   - **G ≤ 3 → no gap**; P reported (cost check).
   - otherwise (3 < G < 5, or overlapping seeds) → **sized, inconclusive**; P reported.
2. **Share per gap cell** (round one's): S ≥ 0.5 with both pred seeds above both reach seeds → **recovers**;
   0.25 ≤ S < 0.5, pred seeds above → **partial**; else **does not carry** (with predictor top-1 < 0.4: "predictor",
   not "mechanism").
3. **Pred reading per cell (all five cells; the only reading of the pred-only cells):**
   - **P ≥ 5, both pred seeds above both reach seeds, ΔWL(pred) ≥ 5 → pred gains.**
   - **|P| ≤ 2 → no gain** (in a pred-only cell: "gap unmeasured"; in a no-gap cell: as expected).
   - **P < −2 with both pred seeds below both reach seeds → hurts.**
   - otherwise → **sized, inconclusive**.
4. **Across cells (the input to the user's default decision):**
   - **Hurts:** any cell "hurts" → diagnosed by replay before any default; this branch outweighs the others.
   - **S varies:** any gap cell "partial" / "does not carry" → stays opt-in; next question by replay / offline probe
     (predictor accuracy, reply-set size), not training.
   - **Broad:** "pred gains" in ≥ 2 of the 5 new cells, nothing hurts → the gain is not confined to the Jenner and
     the asymmetric Preta pairing; with round one, the pred column gains in k of 9 measured cells.
   - **Narrow:** "pred gains" in ≤ 1 new cell, nothing hurts → the gain sits on few cells; the reading for the user
     is a cost-weighted one (mean P over all measured mirror cells against ~2.5–3× training cost plus a predictor
     per cell).
   - **Axes** (reported, not a branch): H2 if both Trebuchet and Preta Desert are gap cells; H1 if Jenner Woodland
     gains; H3 if Preta Woodland gains.
5. **Always reported:** per-seed W / L / D, W − L and rounds per arm and cell; mean P over every measured mirror cell
   (round one included) as the expected per-cell value of a pred column; predictor accuracy (predictor final
   `losses/aux_acc`, pred runs' `charts/pred_reply_acc` last 20 updates, eval `summary.pred_reply_acc`); train hours
   and SPS per arm against the cost table; every prediction scored.

## Cost

**Env-step timing (workstation, 2026-12-06, clean worktree at `ca14ad2`, compiled pathfinder; `tools/bench/
pred_step_profile.py --policy random --num-games 15 --seed-base 1`, one torch thread, 4 processes at a time, the
workstation shared with another agent's load):** ms per decision. The reach checkpoint is a placeholder (random
policy); the pred layout of the new cells uses a 2-update smoke predictor (untrained: its predicted hexes, and so the
plan calls per decision, are not a trained predictor's), the reference cells their og1202 predictors.

| Cell | reach | oracle | pred | oracle / reach | pred / reach |
|---|---|---|---|---|---|
| Trebuchet Desert | 6.3 | 37.9 | 21.2 | 6.0 | 3.4 |
| Preta Desert | 5.7 | 43.8 | 12.8 | 7.8 | 2.3 |
| Hunchback Desert | 4.4 | 16.9 | 9.4 | 3.9 | 2.2 |
| Jenner Woodland | 14.7 | 187.2 | 50.5 | 12.7 | 3.4 |
| Preta Woodland | 8.7 | 99.1 | 23.8 | 11.3 | 2.7 |
| *Jenner Desert (round one)* | 10.8 | 108.9 | 39.5 | 10.0 | 3.6 |
| *Hunchback Woodland (round one)* | 4.7 | 22.7 | 12.2 | 4.8 | 2.6 |
| *UrbanMech Desert (round one)* | 4.3 | 12.3 | 6.0 | 2.9 | 1.4 |

**Box model.** Round one's ratio model was 1.4–2.4× low. Instead, round one's nine training runs (box hours under
that queue's load: oracle, pred, predictor per cell) against this batch's ms of their layout fit **hours ≈ 4.86 +
0.221 × ms** (least squares; residuals −0.8 … +0.7 h, ≤ 11 %): ~4.9 h of update and load per run plus the env step.
It assumes this queue's box load is round one's (eight heavy lanes of the same kinds).

| Cell | predictor | oracle (per run) | pred (per run) | evals (per run, 2 × 1,000) |
|---|---|---|---|---|
| Trebuchet Desert | 6.3 h | 13.2 h | 9.6 h | 0.4 / 0.3 h |
| Preta Desert | 6.1 h | 14.6 h | 7.7 h | 0.5 / 0.2 h |
| Hunchback Desert | 5.8 h | 8.6 h | 7.0 h | 0.2 / 0.2 h |
| Jenner Woodland | 8.1 h | (46.3 h: not run) | 16.0 h | — / 0.6 h |
| Preta Woodland | 6.8 h | (26.8 h: not run) | 10.1 h | — / 0.3 h |

**Lane schedule** (simulated with the runner's rule: the first ready entry in file order takes a free lane): t = 0
the six oracle runs + the Jenner Woodland and Preta Woodland predictors; ~6.8–8.8 h the Trebuchet, Preta and
Hunchback Desert predictors and Jenner Woodland pred s1 (done ~25 h); ~13–15 h Jenner Woodland pred s2 (done ~29 h)
and the Preta Woodland, Trebuchet and Preta Desert pred runs (done ~23–24 h); ~23 h the Hunchback Desert pred runs;
last finish ~30 h → **~30 h wall** (range 26–36 h: ±10 % per run plus box load). **~212 lane-h** (oracle 73,
predictors 33, pred 101, evals ~6), ~89 % lane use on 8 lanes.

## Queue

One file, `configs/queue_oracle_gap_og1206.yaml` (inbox name `97-oracle-gap-round-two.yaml`): 21 training entries (6
oracle, 5 predictors, 10 pred chained `after: og6-<cell>-auxc05` + `checkpoint_field: predicted_reply_channels`) + 32
chained evals = **53 commands**. Order: oracle runs longest first (Preta, Trebuchet, Hunchback Desert), predictors
with the longest chain first (Jenner Woodland, Preta Woodland, Trebuchet, Preta, Hunchback Desert), pred runs in the
same order. Dry run (`train_queue.py … --parallel 8 --dry-run`): 53 entries, each pred entry printing `after
og6-<cell>-auxc05: trains from a copy of … with predicted_reply_channels: a copy of <og6-<cell>-auxc05>/checkpoints/
latest.pt`.

**Smoke (workstation, 2026-12-06, master `ca14ad2`, compiled pathfinder, no JVM):** scratch copies of the five cells'
predictor and pred-s1 configs (2 envs × 64 steps × 2 updates) as one queue, each pred chained on its predictor with a
chained 2-episode eval, `--parallel 4`: **15 / 15 succeeded** (`runs/queue__20261206_065913`, ~1.5 min). Every pred
run's `config.yaml` names the queue-dir copy (`checkpoints/<NN>_og6-<cell>-auxc05.pt`) with its sha256; every pred
eval wrote `summary.pred_reply_acc` and `pathfind: compiled` (fingerprint `82d9db2d1d6c7169`). Smoke runs deleted
afterwards (scratch).

## Runs

Box queue `runs/queue__20261206_150842` (inbox `97-oracle-gap-round-two.yaml`), 8 lanes, started 2026-12-06 15:08 UTC,
last eval written 2026-12-07 17:10 UTC: **53 / 53 commands `success`**, no crash, every training run one session to
update 616, `dirty: false`, deploy head **`330b77e`**, compiled pathfinder (fingerprint `82d9db2d1d6c7169`, every run
and eval record), deploy-zone hash `ba2eda63870c` on every eval of every arm (reach included).

**Rule 0 (reach validity):** `git diff --stat ca14ad2 330b77e -- megamek_gym train_ppo.py eval.py train_queue.py` is
empty (330b77e adds the configs, queue file and this entry on top of `26cb668`), so the game-hash gate on `ca14ad2`
(296 games IDENTICAL to the sim of the `sb1202` reach runs) holds for the deploy: the reach arm counts. No cell's reach
seeds are > 10 apart (largest spread: Hunchback Desert 3.30).

| Cell | reach (`sb1202`, file 90) | oracle | predictor (aux 0.5) | pred |
|---|---|---|---|---|
| Trebuchet Desert | `cnn-mir-treb-desert-sb1202__940{1,2}` | `cnn-mir-treb-desert-reachreply-og1206__940{1,2}` | `cnn-mir-treb-desert-auxc05-og1206__9401` (sha256 `e6a0fba5…`) | `cnn-mir-treb-desert-pred-og1206__940{1,2}` |
| Preta Desert | `cnn-mir-preta-desert-sb1202__940{1,2}` | `cnn-mir-preta-desert-reachreply-og1206__940{1,2}` | `cnn-mir-preta-desert-auxc05-og1206__9401` (`b40e9632…`) | `cnn-mir-preta-desert-pred-og1206__940{1,2}` |
| Hunchback Desert | `cnn-mir-hbk-desert-sb1202__940{1,2}` | `cnn-mir-hbk-desert-reachreply-og1206__940{1,2}` | `cnn-mir-hbk-desert-auxc05-og1206__9401` (`28eb5b34…`) | `cnn-mir-hbk-desert-pred-og1206__940{1,2}` |
| Jenner Woodland | `cnn-mir-jenner-woodland-sb1202__940{1,2}` | — | `cnn-mir-jenner-woodland-auxc05-og1206__9401` (`5a5239bb…`) | `cnn-mir-jenner-woodland-pred-og1206__940{1,2}` |
| Preta Woodland | `cnn-mir-preta-woodland-sb1202__940{1,2}` | — | `cnn-mir-preta-woodland-auxc05-og1206__9401` (`ad62d9ad…`) | `cnn-mir-preta-woodland-pred-og1206__940{1,2}` |

Every pred run's `run.json` `queue.after.parent_checkpoint_sha256` equals the sha256 of its predictor's
`checkpoints/latest.pt` and of both queue-dir copies (checked at close-out). Evals: 2 × 1,000 greedy games per run
(eval seeds 1 and 2, own config, `latest.pt` at update 616) — 20 new eval records (oracle, pred); the 20 reach eval
records are the `sb1202` ones (eval commit `609ff52`), carried over.

## Results

Per training seed: mean of eval seeds 1 and 2 (1,000 greedy games each). W / L / D in % of games; W − L in points;
rounds = mean episode length; pred acc = eval `summary.pred_reply_acc` (mean of the two evals). All numbers read at
close-out from the run / eval records (none carried over from another entry except round one's, in "Across cells").

**Trebuchet, Desert Mountain 2**

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 74.2 / 76.9 | 75.55 | 18.00 | 6.45 | +57.55 | 9.2 | — |
| reach | 9402 | 74.6 / 76.5 | 75.55 | 18.90 | 5.55 | +56.65 | 8.8 | — |
| oracle | 9401 | 81.6 / 79.9 | 80.75 | 15.50 | 3.75 | +65.25 | 9.3 | — |
| oracle | 9402 | 79.6 / 81.0 | 80.30 | 15.85 | 3.85 | +64.45 | 8.9 | — |
| pred | 9401 | 78.4 / 79.3 | 78.85 | 15.55 | 5.60 | +63.30 | 9.3 | 0.689 |
| pred | 9402 | 79.1 / 78.2 | 78.65 | 16.00 | 5.35 | +62.65 | 9.8 | 0.719 |
| **means** | | | reach **75.55**, oracle **80.525**, pred **78.75** | 18.45 / 15.68 / 15.78 | 6.0 / 3.8 / 5.5 | +57.10 / +64.85 / +62.98 | | |

**Preta, Desert Mountain 2**

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 62.3 / 65.6 | 63.95 | 15.35 | 20.70 | +48.60 | 20.4 | — |
| reach | 9402 | 64.1 / 64.1 | 64.10 | 15.05 | 20.85 | +49.05 | 20.3 | — |
| oracle | 9401 | 79.0 / 79.6 | 79.30 | 11.20 | 9.50 | +68.10 | 19.3 | — |
| oracle | 9402 | 79.4 / 81.8 | 80.60 | 10.25 | 9.15 | +70.35 | 19.6 | — |
| pred | 9401 | 76.2 / 77.3 | 76.75 | 13.70 | 9.55 | +63.05 | 19.9 | 0.536 |
| pred | 9402 | 76.7 / 78.4 | 77.55 | 13.60 | 8.85 | +63.95 | 19.5 | 0.548 |
| **means** | | | reach **64.025**, oracle **79.95**, pred **77.15** | 15.20 / 10.73 / 13.65 | 20.8 / 9.3 / 9.2 | +48.83 / +69.23 / +63.50 | | |

**Hunchback, Desert Mountain 2**

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 58.5 / 58.1 | 58.30 | 14.60 | 27.10 | +43.70 | 18.0 | — |
| reach | 9402 | 53.6 / 56.4 | 55.00 | 16.15 | 28.85 | +38.85 | 17.3 | — |
| oracle | 9401 | 77.5 / 76.4 | 76.95 | 17.15 | 5.90 | +59.80 | 11.5 | — |
| oracle | 9402 | 76.5 / 78.7 | 77.60 | 16.45 | 5.95 | +61.15 | 11.4 | — |
| pred | 9401 | 72.4 / 73.2 | 72.80 | 18.90 | 8.30 | +53.90 | 11.4 | 0.691 |
| pred | 9402 | 71.8 / 70.7 | 71.25 | 20.00 | 8.75 | +51.25 | 11.7 | 0.714 |
| **means** | | | reach **56.65**, oracle **77.275**, pred **72.025** | 15.38 / 16.80 / 19.45 | 28.0 / 5.9 / 8.5 | +41.28 / +60.48 / +52.58 | | |

**Jenner, Woodland** (pred only)

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 78.4 / 76.3 | 77.35 | 20.15 | 2.50 | +57.20 | 8.6 | — |
| reach | 9402 | 78.3 / 76.3 | 77.30 | 20.90 | 1.80 | +56.40 | 8.7 | — |
| pred | 9401 | 80.1 / 79.1 | 79.60 | 19.05 | 1.35 | +60.55 | 9.6 | 0.690 |
| pred | 9402 | 78.8 / 80.1 | 79.45 | 18.20 | 2.35 | +61.25 | 9.5 | 0.703 |
| **means** | | | reach **77.325**, pred **79.525** | 20.53 / 18.63 | 2.2 / 1.9 | +56.80 / +60.90 | | |

**Preta, Woodland** (pred only)

| Arm | Seed | eval 1 / 2 win % | Win % | L | D | W − L | Rounds | pred acc |
|---|---|---|---|---|---|---|---|---|
| reach | 9401 | 80.0 / 81.3 | 80.65 | 14.40 | 4.95 | +66.25 | 21.0 | — |
| reach | 9402 | 81.4 / 81.1 | 81.25 | 14.75 | 4.00 | +66.50 | 21.0 | — |
| pred | 9401 | 82.7 / 85.5 | 84.10 | 11.25 | 4.65 | +72.85 | 19.8 | 0.571 |
| pred | 9402 | 82.7 / 82.6 | 82.65 | 12.55 | 4.80 | +70.10 | 20.1 | 0.570 |
| **means** | | | reach **80.95**, pred **83.375** | 14.58 / 11.90 | 4.5 / 4.7 | +66.38 / +71.48 | | |

### The rule, step by step

Win % are exact game counts / 10 (1,000 games per eval), so G and P below are exact, not rounded.

| Cell | Step 1: G (ΔWL oracle) | Gate | Step 2: S | Step 3: P (ΔWL pred) | Pred reading |
|---|---|---|---|---|---|
| Trebuchet Desert | **+4.975** (+7.75); oracle seeds 80.75 / 80.30 above reach 75.55 / 75.55 | 3 < G < 5 → **sized, inconclusive** (short of the gap threshold by 0.025) | not read | **+3.20** (+5.88); pred seeds 78.85 / 78.65 above both reach seeds | 2 < P < 5 → **sized, inconclusive** |
| Preta Desert | **+15.925** (+20.40); oracle seeds 79.30 / 80.60 above 63.95 / 64.10 | **gap** | **0.82**, pred seeds above → **recovers** | **+13.125** (+14.68); pred seeds 76.75 / 77.55 above | **pred gains** |
| Hunchback Desert | **+20.625** (+19.20); oracle seeds 76.95 / 77.60 above 58.30 / 55.00 | **gap** | **0.75**, pred seeds above → **recovers** | **+15.375** (+11.30); pred seeds 72.80 / 71.25 above | **pred gains** |
| Jenner Woodland | — | — | — | **+2.20** (+4.10); pred seeds 79.60 / 79.45 above 77.35 / 77.30 | 2 < P < 5 → **sized, inconclusive** (not "no gain": \|P\| > 2) |
| Preta Woodland | — | — | — | **+2.425** (+5.10); pred seeds 84.10 / 82.65 above 80.65 / 81.25 | 2 < P < 5 → **sized, inconclusive** |

**Step 4 (across cells):** no cell hurts: every pred seed of every cell is above both of its reach seeds (smallest
margin Jenner Woodland, 79.45 vs 77.35, +2.10). No gap cell is
"partial" or "does not carry" (both recover). "Pred gains" in **2 of the 5 new cells** (Preta Desert, Hunchback
Desert) → **broad**: the gain is not confined to the Jenner and the asymmetric Preta pairing.

*k of 9.* Round one's cells had no W − L criterion; read by this entry's step 3 on their recorded numbers: Preta vs
Hunchback Woodland (pr1201: P +6.68, every pred seed above every reach seed, ΔWL ≈ +10.1) **gains**; Jenner Desert
(P +10.08, ΔWL +22.1) **gains**; UrbanMech Desert (P +6.30, pred seeds 55.80 / 65.00 above reach 54.15 / 54.05, ΔWL
**+5.00 exactly**) gains **by the letter, at the threshold** — round one read it as one pred seed leaving the ridge
standoff and one not; Hunchback Woodland (P 0.00) no gain. So the pred column gains in **5 of 9 measured cells (4
without the threshold cell)**, is sized-inconclusive (+2.2 to +3.2, every pred seed above every reach seed) in 3 and
flat in 1; it is below reach in none.

**Axes (reported, not a branch):** H2 (both Trebuchet and Preta Desert gap cells) is **not met as written**: the
Trebuchet's G is 4.975. The board still carries both clear gains — the Hunchback Desert cell, a non-jumper and not
the Preta, has the largest gap measured so far (+20.6) — so the Desert board, not the unit, is where opponent
information pays most among these cells. H1 (Jenner Woodland gains): no (P +2.2, inconclusive). H3 (Preta Woodland
gains): no (P +2.4, inconclusive).

**Mean P over every measured mirror cell** (round one's three and these five): (10.08 + 6.30 + 0.00 + 3.20 + 13.125 +
15.375 + 2.20 + 2.425) / 8 = **+6.59** win points per cell (+6.60 over nine with Preta vs Hunchback's +6.68). Median
+4.75; four of eight mirror cells ≥ +6.

### Where G and P come from

- **Preta and Hunchback Desert: draws into wins.** Reach draws 20.8 / 28.0 % (the Desert standoffs); the oracle
  brings them to 9.3 / 5.9 % and the pred block to 9.2 / 8.5 %. Unlike UrbanMech Desert (round one), the decided
  games go mostly the agent's way: Preta losses fall (15.2 → 10.7 oracle, 13.7 pred), Hunchback losses rise little
  (15.4 → 16.8 oracle, 19.5 pred). Games are shorter on the Hunchback (17.7 → 11.5 rounds), unchanged on the Preta
  (~20). The Hunchback Desert gain (+15.4) is larger than the [6M budget](2026-12-04-budget-6m.md)'s +4.15 for the
  same cell.
- **Trebuchet Desert: losses and draws, a little of each.** Oracle losses 18.5 → 15.7, draws 6.0 → 3.8; pred losses
  15.8, draws 5.5. Both seeds of both arms above both reach seeds (the reach seeds are identical, 75.55 / 75.55), so
  the direction is consistent; the size sits under the rule's 5-point gate.
- **Woodland cells: losses.** Jenner losses 20.5 → 18.6; Preta losses 14.6 → 11.9, draws unchanged. Small, every
  seed the same direction, under the gate.

### Predictor accuracy

| Cell | predictor final `losses/aux_acc` (last 20) | pred runs `charts/pred_reply_acc`, last 20 updates (s1 / s2) | eval `pred_reply_acc` (mean of 4) |
|---|---|---|---|
| Trebuchet Desert | 0.826 (0.813) | 0.657 / 0.687 | 0.704 |
| Preta Desert | 0.840 (0.840) | 0.547 / 0.540 | 0.542 |
| Hunchback Desert | 0.867 (0.871) | 0.671 / 0.703 | 0.703 |
| Jenner Woodland | 0.635 (0.639) | 0.632 / 0.619 | 0.696 |
| Preta Woodland | 0.581 (0.569) | 0.557 / 0.564 | 0.571 |

The predictors' accuracy on their own (sampling) training rollouts is 0.58–0.87; on the pred policies' greedy play
it is lower on the Desert cells (0.54–0.70: the pred policies go where the predictor did not see them) and about the
same on Woodland. The cell with the least accurate predictor under greedy play (Preta Desert, 0.54) has the largest
share (S 0.82): as in round one, top-1 accuracy is not what binds.

### Cost (measured against the entry's model)

Box hours per run (`progress.elapsed_seconds`); reach = the `sb1202` runs (file 90, a different queue load: eight
reach runs, no oracle).

| Cell | reach h (s1 / s2) | predictor h (model) | oracle h (model) | pred h (model) | oracle / reach | pred / reach | predictor + 2 pred vs 2 reach |
|---|---|---|---|---|---|---|---|
| Trebuchet Desert | 3.56 / 3.29 | 5.77 (6.3) | 11.64 / 11.53 (13.2) | 9.68 / 9.38 (9.6) | 3.4× | 2.8× | 3.6× |
| Preta Desert | 3.68 / 3.64 | 5.29 (6.1) | 17.46 / 17.47 (14.6) | 6.29 / 6.32 (7.7) | 4.8× | 1.7× | 2.5× |
| Hunchback Desert | 3.25 / 3.11 | 5.91 (5.8) | 7.15 / 6.80 (8.6) | 3.96 / 3.37 (7.0) | 2.2× | 1.2× | 2.1× |
| Jenner Woodland | 5.06 / 5.05 | 6.54 (8.1) | — | 14.98 / 13.51 (16.0) | — | 2.8× | 3.5× |
| Preta Woodland | 3.94 / 4.07 | 5.92 (6.8) | — | 10.12 / 10.45 (10.1) | — | 2.6× | 3.3× |

The Hunchback Desert pred runs were the queue's last entries (12:58–17:08 UTC on 2026-12-07, the box emptying: SPS
210 / 246 against reach's 255 / 267), so their 1.2× is a lightly loaded box, not the layout (workstation step ratio
2.2×). Lane-hours (queue `duration_seconds`): **197** (oracle 72.1, predictors 29.4, pred 88.1, evals 7.4) against
~212 planned; wall **26.0 h** against ~30 h (26–36). **For the default:** a pred column costs per cell a 5.3–6.5 h
predictor (1.3–1.9× one reach run) plus pred runs at 1.7–2.8× reach on a loaded box — the cell's whole pred column
2.1–3.6× its two reach runs, ~3× typical, as round one measured.

### Predictions scored

| Prediction | Measured | Scored |
|---|---|---|
| G Trebuchet Desert 3–9, central 5; from losses | +4.975; losses −2.8, draws −2.2 | confirmed (in range; losses and draws about equally) |
| G Preta Desert 4–10, central 6; losses and draws | +15.9; draws −11.5, losses −4.5 | **missed** (higher) |
| G Hunchback Desert 2–7, mostly draws, ΔWL < 5 | +20.6, draws −22.1, ΔWL +19.2 | **missed** (far higher; a gap in play, not decided games) |
| gap cells among the three full cells: 1–2 | 2 (Preta, Hunchback Desert) | confirmed (not the cells expected: the Trebuchet was predicted the clearer) |
| S in a gap cell 0.6–1.0 | 0.82 / 0.75 | confirmed |
| P Jenner Woodland 3–8, central 5 | +2.2 | **missed** (lower) |
| P Preta Woodland 0–4, central 2 | +2.4 | confirmed |
| no cell with P < −2 | lowest P +2.2 | confirmed |
| predictor top-1: Hunchback D 0.75–0.85, Trebuchet D 0.55–0.75, Preta D / W 0.5–0.7, Jenner W 0.35–0.5 | 0.703 / 0.704 / 0.542 / 0.571 / 0.696 | **missed** for Hunchback D (lower) and Jenner W (much higher); confirmed for the other three |
| step 4 branch: broad 45 %, narrow 45 %, hurts 10 % | broad | confirmed (at its prior) |
| cost: each training run within ±25 % of the model | 19 of 21 runs within; Hunchback Desert pred −43 / −52 % (box emptying) | **missed** for two runs |

The misses on the result again go one way: on Desert Mountain 2 the reply is worth more than predicted, and on the
two draw-heavy Desert cells most of it is the standoff decided in the agent's favour. The one prediction built on the
jumper (H1: Jenner Woodland gains) failed, and the Jenner's predictor names her hex far more often on Woodland (0.70)
than on Desert (0.44 in round one) without the block buying much there.

## Conclusion

On five more scoreboard cells of the deployed sim, the opponent-agnostic `predicted_reply_channels` block gains by
the rule in two — **Preta Desert (+13.1 win %, W − L +14.7) and Hunchback Desert (+15.4, W − L +11.3)**, both cells
where the Princess-reply oracle has a gap (+15.9 / +20.6) and the block recovers most of it (S 0.82 / 0.75) — and
is positive but under the 5-point gate in the other three (Trebuchet Desert +3.2, Jenner Woodland +2.2, Preta
Woodland +2.4), with every pred seed of every cell above both of its reach seeds. The Trebuchet Desert oracle gap is
+4.975: **sized, inconclusive by 0.025**, not a gap. Rule 4's **"broad"** branch fires: the gain is not confined to
the Jenner and the asymmetric Preta pairing. With round one, the pred column gains in 5 of 9 measured cells (4 if
UrbanMech Desert, exactly at the W − L threshold, is left out), is below reach in none, and is worth **+6.6 win
points per mirror cell on average** (+0 to +15). Where it pays is the board, not the jumper: the three Desert cells
with a standoff or a ridge exchange carry the large gains; the Woodland cells, the Jenner's included, gain ~2.

**Open decision (the user's), unchanged in form:** make predicted reply the recipe of the next scoreboard retrain?
What the rule adds: breadth (gains in 5 of 9 cells, never a loss), and the cost measured again — per cell a ~6 h
predictor (retrained per pairing / opponent) and pred runs at 1.7–2.8× reach on a loaded box, ~3× a reach column
overall. No default, recipe, BASELINES column or design statement was changed by this entry.

## Next steps

- **Desert standoff: does the pred block solve it?** (BACKLOG, proposed) On Preta and Hunchback Desert the gain is
  mostly standoff draws decided. Score the four pred and four reach checkpoints of the two cells with the
  [Desert standoff](2026-12-06-desert-standoff-scope.md) measure (`tools/analysis/loss_anatomy.py run` +
  `tools/analysis/standoff_score.py compare`): standoff share s and Δ(W − L) per seed. Decides whether opponent
  information is a fix for the standoff the file-98 arms target, and is the cheap comparison point for them.
  Workstation, eval-only, ≤ 4 processes, ~2 h.
- **One predictor per board instead of per cell** (BACKLOG, proposed): the predictor is ~6 h of every pred column
  and is retrained per pairing. Eval-only first: evaluate each Desert pred checkpoint with another Desert cell's
  predictor swapped in (same board, other unit pairing) — does P survive a predictor that was not trained on its
  pairing? If yes, a pooled-pairing predictor is the training arm. Workstation, eval-only, ~2 h; needs a config
  override of `predicted_reply_channels` (sha256 check) at eval.
- The default question is the user's; nothing else follows until it is decided.

## Dispatch (for the user / dispatcher)

1. **Deploy**: `git push box master` (master carries the configs, queue file and this entry; no code under
   `megamek_gym/ train_ppo.py eval.py train_queue.py` changed since the box's `13fcbec`). Rule 0 check on the box head:
   `git diff ca14ad2..<deploy head> -- megamek_gym/` empty (else re-run the game-hash gate there). No container
   restart (the daemon runs chained training entries).
2. **Drop**: `scp configs/queue_oracle_gap_og1206.yaml box:megamek-gym/runs/queue_inbox/.97-oracle-gap-round-two.yaml`
   then `ssh box 'cd megamek-gym/runs/queue_inbox && mv .97-oracle-gap-round-two.yaml 97-oracle-gap-round-two.yaml'`.
3. **Confirm 8 lanes**: `box_watch.py --until-event` until the eight first-fill `train started` lines
   (`og6-preta-desert-reachreply-s1`, `-s2`, `og6-treb-desert-reachreply-s1`, `-s2`, `og6-hbk-desert-reachreply-s1`,
   `-s2`, `og6-jenner-woodland-auxc05`, `og6-preta-woodland-auxc05`); spot-check one `run.json` after the next sync
   (commit = deploy head, `dirty: false`, `pathfind` compiled). Fill "Runs".
4. **Close-out**: eval `summary` blocks per cell and arm (`cnn-mir-<cell>-{reachreply,pred}-og1206__940*` and the
   `sb1202` reach runs), predictor copies and sha256 (`queue.after` in each pred run's `run.json`), predictor accuracy
   (`tb_summary.py`), the rule above; BACKLOG row, README index row, SUMMARY.md if the story moved.
