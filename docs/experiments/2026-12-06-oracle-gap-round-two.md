# Oracle-gap probe, round two: five more cells for the predicted-reply default

Date: 2026-12-06 · Status: **prepared, not dispatched** (inbox `97-oracle-gap-round-two.yaml`)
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

(to fill at dispatch / close-out)

## Results

(to fill)

## Conclusion

(to fill)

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
