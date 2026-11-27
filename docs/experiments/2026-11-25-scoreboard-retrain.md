# Scoreboard retrain on the corrected sim: a new BASELINES column

Date: 2026-11-25 · Status: **prepared for re-dispatch on current master** (2026-11-26, user decision; held in the box's inbox, not released; the director deploys and releases it after the box's lane calibration); was: dispatched 2026-11-26 at sim `1d3cb02` and held before it started; before that prepared, not dispatched
Git: prepared at megamek-gym `db2516f`; **retrain commit: `632bfc5`** (was `1d3cb02`) ← the sim the runs train on;
`git diff RETRAIN_COMMIT..<deployed> -- megamek_gym/` must be empty, and every counted record
carries `git.megamek_gym.commit` = the deployed head (`dirty: false`).

**Re-dispatch note (2026-11-26, master).** The user decided the retrain runs on current master
instead of `1d3cb02`. The retrain sim is **`632bfc5`**; the deploy head is the docs commit that carries this note (no change under `megamek_gym/` after `632bfc5`). Why master:
the sim at `1d3cb02` is two merges behind (Princess ranks Java's own candidate paths, `8a7b629`;
pilot damage and consciousness, Princess's aimed shots at an immobile mek, one base piloting roll,
the game ending in the END phase, `58e891a`; plus the ultra-rough 2 MP hex, `b869ead`), and a
column trained there would be stale on arrival. The [scoreboard pass](2026-11-25-scoreboard-pass.md),
which ran on `1d3cb02`, is now the "before" on an older sim, not a same-sim reference.
What changes in this entry because of that:

- **Same-sim comparisons.** The pathology guard and prediction 1 compare a retrained cell with its
  frozen checkpoint *on the same sim*; the pass's staleness group is on `1d3cb02`. The queue file
  therefore gains the staleness group again at its end (8 evals, 4 checkpoints × eval seeds 1, 2,
  own config, ~2.7 lane-h; label `scoreboard retrain 2026-11 | staleness on the retrain sim`), so
  both read on the retrain sim. The dry run now lists **134 commands** (126 + 8). The Downtown
  zone-worth, `time_cost` and wave-A frozen readings of the pass stay on `1d3cb02`: where the rule
  above cites them (the `time_cost` middle band, the wave-B gate's "differs from the pass's frozen
  reading"), they are cited as the older sim's.
- **Start zones.** Re-measured on `632bfc5` (clean worktree; `princess_start_hexes.py measure -k 100`, 40 rounds, the `2222747` design: Downtown 10 tie streams per stationary hex, Locust / Preta / UrbanMech 20; Woodland, Desert Mountain 2, BattleForce 2 all six units and Grasslands Hunchback / Trebuchet / UrbanMech / Preta one stream; 28 cells, ~45 min on 15 processes; raw cells in `runs/princess_starts_632bfc5/`). **Every cut list is unchanged** (112 board / unit / strip lists compared): Downtown south Hunchback and Trebuchet (9,15) (10,15) (11,16) (12,15) (12,16) (13,16), Preta (11,16) (12,16) (13,16), Jenner and Locust (11,16) (13,16), UrbanMech none; nothing elsewhere. So `passive_opponent_starts.json` is not rewritten (it keeps the `2222747` shares) and the retrain's deploy zones are those of the pass. The two margin cells sit where they were: Preta south 0.67 vs 0.36 (gap 0.31, cut), UrbanMech south 0.66 vs 0.37 (gap 0.29, none); Locust (13,16) 0.56.
- **Pre-dispatch checks on `632bfc5`** (workstation, megamek `ce1c938d5f`, 2026-11-26):
  unit 1663 passed, integration 17 passed, validation 180 passed; the 42 configs load with
  `exclude_passive_opponent_starts` and `cover_requires_los` on, `time_cost` 0, no reply channels or
  `board_pool`, no warning; smoke: `hbk_bf2` with 4 envs × 128 steps × 2 updates through
  `train_queue.py --detach` and its chained eval, both SUCCESS; `eval.py` on the checkpoint runs
  torch on 1 thread and OpenMP on 1 (`MEGAMEK_EVAL_THREADS=8` gives 8).
- **Eval thread fix included** (`97b7d4c`, merged `632bfc5`): the 84 chained evals run on one torch
  / OpenMP thread, ~4 h less than the time estimate below, which predates it.
- **Known not to be in this sim**: Java's herding anchor for Princess (branch `princess-herding`,
  unmerged; it closes the Preta's overshoot, so the Preta column's "Princess movement residual"
  flag below stands, re-read after that merge); Princess's unmoved-enemy damage estimate (BACKLOG,
  proposed) and `MoveToContact`; the skid rule for both sides (BACKLOG "Skid rule", proposed);
  pilot state in the observation (pilot hits / consciousness: the pilot-damage entry's options,
  undecided; the observation is unchanged, so the agent does not see a knocked-out enemy).
  Last whole-game reading of this sim's Woodland mirrors against Java (pilot-damage entry, third
  addendum, merged master `c5334f2`, same sim code as `632bfc5`): every cell within 2.2 σ, the Preta
  15.5 vs 19.0 (z −2.2) with Princess's hexes moved per round still 4.48 vs Java 4.06.
- **Workstation records are dirty**: the workstation checkout has an untracked `uv.lock`, so the
  smoke run's records say `dirty: true` (untracked files count, `run_records.py`). The box checkout
  must have no untracked file for the records to count.
- Master moved on at `93bc1e6`: fast-pathfinding merged, games identical by the hash gate; not deployed until this queue drains.

**Note at dispatch on `1d3cb02` (2026-11-26, superseded by the note above).**

**Note at dispatch (2026-11-26).** Read against what happened since the entry was written; the
design is unchanged. The sim deployed is current master (`1d3cb02`; validation 151 passed on it, unit suite 1506 passed at `e612fa1` (same code outside `tests/conftest.py`), 2026-11-26), which besides the
leg-rule removal has: Princess on Java's tie-break, physical path terms, hexes moved and
physical-attack choice; the opponent-melee reward term as plain P(hit) × damage; the passive start
zones re-measured with more tie streams, cut lists unchanged (`c08a9ad`). Final whole-game reading
before this retrain (addendum at the end of [princess tie-break](2026-11-25-princess-tie-break.md)):
five Woodland mirror cells within 2.6 win points of Java; **Preta −5.9** (z −3.9), attributed to
Princess's longer paths in the sim ([Preta cell split](2026-11-26-preta-cell-split.md); BACKLOG
"Princess's candidate paths: one per Java node, not the RL move set"). **The Preta column of this
retrain (five mirror cells, Grasslands E/W and Preta vs Hunchback) is flagged "Princess movement
residual"** and will be re-read after that port. Pilot damage / consciousness is not in the sim
(BACKLOG row "Pilot damage and consciousness are not in the sim"). The Jenner is released: the
file is dispatched with the Jenner block. The configs load at the deployed commit (dry run).

Step (4) of the BACKLOG row "Do first when work resumes", in the form the frozen-drop attribution
leaves it: not "retrain the cells that moved" but the whole column, because every cell moved or
cannot be told apart from a stale policy.

## Question

What does the current default recipe score in every mirror pairing of the survey (five boards +
Grasslands E/W) on the corrected sim, i.e. the sim that now matches Java on fire control,
simultaneous fire, the six damage-resolution rules (incl. Java's 60° rear arc), critical
transfer, observation order, get-up roll, Preta double heat sinks, ammo, forced withdrawal off,
the opponent start zones and the removed leg game-end rules? The answer is a new BASELINES column
tied to one sim commit, the reference every later recipe change (firing control first) is
measured against.

Why retrain, not re-measure: the frozen checkpoints lose 10–40 win points between the box sim
`367da2a` and master through three Java-pinned rule changes on which they were fitted (frozen-drop
attribution: observation order `f6983d3`, hit tables `8525c46`, fire control `054ebdd`), and for
the Locust and the Hunchback Downtown cells the recorded level was partly the old 120° rear-arc
error. A frozen re-measure therefore records staleness, not where the recipe stands; almost every
cell would fail the pass's "holds" rule. The reduced pass keeps only what a retrain does not
answer (its entry, "Revision").

## Design

- **Recipe = current defaults.** Configs `configs/scoreboard_retrain/<unit>_<board>.yaml` are the
  survey configs (`configs/mirror_survey/`, `configs/mirror_survey_ew/`) with two changes:
  `exp_name: cnn-mir-<unit>-<board>-sb1125` and `cover_requires_los: true` (a default since
  2026-11-17 that the survey configs predate; present in every current-recipe config, e.g.
  `configs/preta_dhs/`). Everything else is the survey recipe: CNN spatial, `enemy_reach_channels:
  true`, `jump_mode: heuristic`, expected-damage reward, `gamma 0.9`, `vf_coef 0.25`,
  `ent_coef 0.05`, 38 envs × 128 steps × 616 updates = 3M steps, `randomize_start`, N/S zones
  (E/W for `grassew`). Absent and therefore at the default (user decisions, `CLAUDE.md` "Project
  Goal"): `time_cost` 0, no reply channels, no `board_pool`, `exclude_passive_opponent_starts`
  true (the runs' saved `config.yaml` records it, so their own evals use the new zones). Checked:
  every config loads with those values and no validation warning.
- **Cells.** Five units × five boards + Grasslands E/W (30 runs): Locust, Preta, Trebuchet,
  Hunchback, UrbanMech. The UrbanMech column is in (its old cells are invalid: the +1 to-hit,
  no ammo conservation, forced withdrawal). The Preta row is retrained too: the wave A `dhs`
  cells were trained on `367da2a` and lose 9.5 on Woodland frozen (attribution).
- **Jenner block, separate** (6 runs, marked in the queue file between `# >>> JENNER BLOCK` and
  `# <<< JENNER BLOCK`): included only if the Jenner is released for training (BACKLOG "Sim fire
  control: Jenner over-fires", whole-game heat comparison against Java running now). The block is
  at the top of the file because its runs are among the longest; deleting it leaves the rest in
  order.
- **Asymmetric pairing: Preta vs Hunchback reach arm only** (`configs/scoreboard_retrain/preta_hb_reach_s{1,2,3}.yaml`,
  `configs/preta_dhs/hb_reach_s*.yaml` renamed, seeds 9501–9503): the same-sim anchor for wave B
  (`configs/queue_preta_dhs_reply.yaml`) and the re-anchored wave-B gate. No other asymmetric
  pairing: none has a standing cell or a pending decision, the scoreboard protocol is the mirror
  (equal BV by construction), and the next recipe experiments (firing control) are read on the
  mirror cells plus this pairing. Adding, say, Trebuchet vs Hunchback would be a new measurement
  with nothing to compare it to.
- **Seeds.** 9401 per cell (the protocol's seed; deployment and dice streams start as in the old
  column, though they diverge with the rules). A second seed, 9402, on the Trebuchet, Hunchback
  and Preta Downtown cells (`*_downtown_s9402.yaml`, same `exp_name`), for seed spread only (not
  in the table; `survey_table.py --seed 9401` ignores them): Downtown is the board where single
  seeds have split before (Preta 9.6 vs 23.8, pooled Trebuchet 48.9 vs 69.2), and the Hunchback
  Downtown cell is the `time_cost` 0 control of the recipe question below.
- **Eval protocol (unchanged from BASELINES):** 2 × `eval.py --deterministic --num-episodes 1000`,
  eval seeds 1 and 2, the run's own config, chained in the queue (`evals: {seeds: [1, 2]}`);
  labels `scoreboard retrain 2026-11 | <unit> <board> | seed <s>`. No `--config` evals, no
  cross-board transfer.
- **Queue:** `configs/queue_scoreboard_retrain.yaml`, 42 training entries (36 without the Jenner
  block) and 84 / 72 chained evals. Order: Jenner block; then the five decision inputs (Preta vs
  Hunchback × 3, Hunchback Downtown × 2), whose results then arrive within ~5 h instead of ~25 h
  at no cost in wall time (scheduler simulation: 27.7 vs 28.0 h); then the rest longest first
  (Locust Grasslands, Woodland, BattleForce 2, Desert, Preta Grasslands, Locust E/W, ...). Dry run
  read 2026-11-25 (`train_queue.py configs/queue_scoreboard_retrain.yaml --parallel 8 --dry-run`:
  126 commands; with the Jenner block deleted by the `sed` below: 108, no Jenner line).
- Generator: a scratch script (`<scratchpad>/sb/gen_retrain.py`, not checked in; the queue file
  and configs are the record). Regenerating is not needed at dispatch.

### Waves

It does not fit one fill of 8 lanes (36 runs); it is one file anyway, because the inbox runs one
file at a time and a split would leave lanes idle in the tail between files. The first fill
without the Jenner: Preta vs Hunchback × 3, Hunchback Downtown × 2, Locust Grasslands, Woodland,
BattleForce 2 — the Locust runs set the wall (~10–13 h each, four Locust cells over 8.8 h).
With the Jenner block, the six Jenner runs and two Preta vs Hunchback runs fill the first lanes.

## Time estimate

| Block | Runs | Training lane-h | Eval lane-h | Wall on 8 lanes |
|---|---|---|---|---|
| Main (Locust, Preta, Trebuchet, Hunchback, UrbanMech, Preta vs Hunchback) | 36 | 181 | 36 | **~28 h** (band 24–32) |
| Jenner block | 6 | 53 | 6 | +8 h → **~36 h** (band 31–41) |

How it was built (carried over, not measured here):

- **Training, from box run records** (`runs/*/run.json`, created → ended, all on the box with 8
  lanes busy). Cells with a recent box run of the same pairing take its duration: Preta mirror
  `cnn-mir-preta-<b>-dhs` (2026-11-25: 3.9–7.4 h), Preta vs Hunchback `cnn-preta-hb-reach-dhs`
  (4.8–4.9 h), UrbanMech `cnn-mir-urbie-<b>-ammo` (2.4–4.6 h), Hunchback Downtown the two
  `cnn-hbk-downtown-tc00` controls (2.0 / 2.5 h). The others take the survey's own duration
  (BASELINES "Train h") × 0.67: the box trains the same pairing in 0.57–0.76 of the survey's time
  today (UrbanMech ammo vs survey 0.57–0.70, Preta `dhs` vs survey 0.64–0.76, 6M Locust BattleForce 2
  of 2026-11-19 0.67 per 3M). Locust 6.9–12.6 h, Jenner 5.8–12.8 h, Trebuchet 3.3–6.6 h, Hunchback
  2.2–5.6 h. The band on training is that ratio's range (×0.85–1.15).
- **Per-step cost on the retrain commit = on the box's commit**, from the pass preparation's
  paired workstation evals (`9bb8f5a` vs `56d3c70`, reach layout: same seconds per game round;
  Locust Grasslands 41.9 vs 40.3 s for 40 games of 11.3 vs 9.3 rounds, Jenner Desert 12.0 vs
  13.1 s). The leg-rule removal changes game length, not per-step cost.
- **Evals** by the pass entry's model (workstation seconds per round × rounds per game of the old
  cell + 1 × box factor 6.5); wide band (box evals have run 6.5–14× workstation speed).

## Hypothesis and predictions

The recipe has not changed; the opponent and the rules have. Princess now fires Java's plans and
fire is simultaneous (harder opponent, more mutual kills), the rear arc is 60° instead of 120°
(the old flanking edge is gone), and the RL unit sees the enemy's finished move when it moves
second (better information). Predictions, against the 2026-11-13 column (BASELINES, "Reach-on
recipe") unless stated:

1. **Open boards (Woodland, Desert, BattleForce 2, Grasslands N/S) for Locust, Trebuchet,
   Hunchback:** every cell within −10 / +3 of the old one, the 12-cell mean −3 to −7. Locust
   Grasslands −5 to −12 (the largest rear-arc reliance measured). Every retrained cell is ≥ 5
   above the same checkpoint's frozen measurement on the same sim where one exists (pass
   "staleness" group: Trebuchet Woodland, Hunchback Woodland, Locust Grasslands, Preta Woodland).
2. **Preta row** within ±6 of the wave A `dhs` cells (Woodland 80.1, Desert 71.5, BattleForce 2
   78.8, Downtown 70.1, Grasslands 73.7) on every board.
3. **Downtown on the new zones:** Hunchback draws ≤ 20 % (37 % for the `cover_requires_los`
   specialist on the old zones), wins 50–65; Trebuchet ≥ 70 with draws ≤ 5 %; Locust ≥ 75; the
   9401 / 9402 pairs within 10 points of each other except possibly the Preta.
4. **UrbanMech:** open boards 45–70 (the finite-ammo retrain on the uncorrected sim scored
   32–65); Downtown and Desert keep ≥ 30 % draws (UrbanMech zones unchanged; finite AC/10).
5. **E/W block** within ±5 of the same unit's Grasslands N/S cell (the horizon was not the
   constraint before).
6. **Preta vs Hunchback reach:** wins 70–80, three-seed draw share 8–15 % (wave A: 75.7, 12.8 %).
7. (Jenner block, if run) open boards 60–72.

Confidence: 1 and 5 about 60 %; 3 (the Hunchback numbers) and 4 are the least certain (40 %).

## Decision rule

A record counts only if its run completed 616 updates on `RETRAIN_COMMIT` (`git.megamek_gym.commit`
in `run.json` and in every eval record, `dirty: false`). A crashed run is resumed on the same
commit (the inbox does that), never replaced by a run on another commit.

- **The column.** Every counted cell (seed 9401) enters one new BASELINES block "Reach-on recipe +
  `cover_requires_los`, corrected sim `RETRAIN_COMMIT`" with the old cell and Δ beside it (how it
  enters is the user's call; see Open decision). Tables from
  `tools/analysis/survey_table.py --prefix cnn-mir --suffix sb1125 --boards woodland,desert,bf2,downtown,grass`
  and `--boards grassew`; every record of these runs is on one commit, so the tool needs no commit
  filter for this close-out (the Downtown cells print with † — new zones, as intended).
- **Pathology guard, before a cell enters:** a retrained cell more than 5 points *below* the same
  pairing's frozen checkpoint on the same sim (pass staleness group; elsewhere the attribution's
  200-game reading at `9b3b5e3` where one exists), or an open-board cell below 50 % for any unit
  but the UrbanMech, is flagged: replays (`tools/analysis/mirror_draw_diagnosis.py`,
  `tools/viewer/game_viewer.py`) before it is entered, and the entry says what they showed.
- **Downtown seed pairs:** |9401 − 9402| > 10 → the cell is reported as the two-seed mean and marked
  seed-sensitive in the block; ≤ 10 → the 9401 value stands and the spread is noted.
- **`time_cost` as a recipe value (input to the user's decision, not the decision):** Hunchback
  Downtown, mean of both seeds, under the default zones. Draws ≤ 10 % → the standoff is gone under
  the current defaults; recommend closing the row's Downtown motivation (time cost remains a
  go-round tool, not a scoreboard fix). Draws ≥ 20 % → the standoff survives the zone change; the
  next arm is `time_cost 0.2` on this cell, same commit, two seeds, against these two runs. In
  between → reported with the pass's zone-worth numbers, the director decides.
- **Wave-B gate, re-anchored on the same sim as wave B:** D = three-seed mean draw share of the
  retrained reach arm. D ≥ 10 % → wave B, both arms; D ≤ 6 % → the pairing is closed for the
  opponent-information line; in between → wave B's oracle arm only. This D decides when it differs
  from the pass's frozen wave-A reading (same commit and recipe as wave B's arms). If wave B runs
  on `RETRAIN_COMMIT`, its own reach arm (three runs in `configs/queue_preta_dhs_reply.yaml`) is
  redundant with this one; dropping it is the wave-B dispatcher's call.
- Each of predictions 1–6 is scored confirmed / missed in Results, per cell where it is per cell.

## Dispatch (for the next agent, ~5 minutes; after the reduced pass is in the inbox)

*Re-dispatch 2026-11-26: the retrain commit is `632bfc5`, not `PASS_COMMIT` (the pass ran on `1d3cb02`); one deploy of master; the dry run lists 134 commands with the Jenner block (126 + the 8 staleness evals).*

1. Preconditions: as for the pass (leg-rule removal on master and reviewed; nobody's uncommitted
   sim edit; `box_status.py --brief` clean). The pass and the retrain run on the same commit: one
   deploy serves both.
2. Fill **retrain commit** above with `PASS_COMMIT` (the deployed commit), set Status to "running",
   flip the BACKLOG row "Scoreboard retrain on the corrected sim" to `running`; commit (docs only).
3. Jenner: released (its BACKLOG rows say so) → use the file as it is. Not released →
   `sed '/^# >>> JENNER BLOCK/,/^# <<< JENNER BLOCK/d' configs/queue_scoreboard_retrain.yaml > <scratch>/40-scoreboard-retrain.yaml`
   and dispatch that copy; write which one was dispatched under Runs.
4. `poetry run python train_queue.py <the file> --parallel 8 --dry-run`: 126 commands with the
   Jenner block, 108 without; nothing created.
5. Drop it behind the pass (filename order = priority; the daemon starts it when the pass drains):
   `scp <the file> box:megamek-gym/runs/queue_inbox/.40-scoreboard-retrain.yaml` then
   `ssh box 'cd megamek-gym/runs/queue_inbox && mv .40-scoreboard-retrain.yaml 40-scoreboard-retrain.yaml'`.
   No second deploy.
6. Monitor per the runbook (`box_watch.py --until-event`); the decision inputs finish first
   (Hunchback Downtown ~2.5 h, Preta vs Hunchback ~5 h after the queue starts).

## Runs

(dispatch time, queue dir, whether the Jenner block was included, then one line per finish)

- 2026-11-26 19:49 UTC: `configs/queue_scoreboard_retrain.yaml` as it is, **Jenner block included** (42 runs, 126 commands in the dry run), dropped as `40-scoreboard-retrain.yaml` behind the pass on the same deploy (`b4a9467`, sim `1d3cb02`); starts when the pass drains (~4 h); queue dir to be recorded when it goes active.
- 2026-11-26: held before it started; re-prepared for master `632bfc5` (re-dispatch note above), the queue file gaining the 8 staleness evals. Release and queue dir to be recorded by the director.

## Results

## Conclusion

## Open decision

How the column enters `BASELINES.md` is the user's call. Recommendation: a new dated section
above the 2026-11-13 one, "Reach-on recipe + `cover_requires_los`, corrected sim `RETRAIN_COMMIT`",
with the five-board table, the per-pairing table, the E/W block, a Δ-to-old column, the Downtown
seed pairs and the Preta vs Hunchback line; the 2026-11-13 section stays as history with one line
saying it is superseded and why (the attribution entry). The measurement protocol paragraph at the
top gains "`cover_requires_los: true`, start zones `exclude_passive_opponent_starts` (default)".
If the Jenner block did not run, its row reads "not released" rather than carrying the old cells.
