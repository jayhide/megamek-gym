# No-contact cost, first arms: does a stall price charged only out of contact solve the Desert standoff without the controls' tax?

> **Bottom line** — *No-contact cost, first arms* · kind `experiment` · verdict `rejected`
> **Q:** Does a per-round cost charged only on rounds ending out of contact solve the UrbanMech / Hunchback Desert standoff without time_cost's tax on the controls?
> **A:** Same tax: solves the standoff (UrbanMech 29.7 to 1.2 %, Hunchback 26.9 to 2.5 %; Preta at 0.2) but Trebuchet loses 3.5 / 5.7 W-L (re-read 2026-12-14; first -8.8) via a rushed approach. Next: grace period, user's call.

Date: 2026-12-09 · Status: **closed out 2026-12-10 — branch 3, "same tax"** (queue `configs/queue_no_contact_cost_1209.yaml`,
inbox `99z-no-contact-cost.yaml`, box queue `runs/queue__20261209_155635`, deploy `753d2ef`)
Git: megamek-gym branch `no-contact-cost` off master `99090b3` (sim = last commit under `megamek_gym/sim/`: `cb63d91`):
the reward term `NoContactCostReward` and its config keys (`no_contact_cost`, `no_contact_def`, `no_contact_anneal`;
default off), tests, the arm configs, the queue file and this entry. No change to the sim, the observation, the
trainer, any existing reward term or any default. megamek unchanged.

## Question

BACKLOG row "No-contact cost (user design)"; design note [`docs/no-contact-cost-design.md`](../no-contact-cost-design.md).
`time_cost 0.2` *solves* the UrbanMech and Hunchback Desert standoff but costs the no-standoff controls W − L (Jenner
−9.1, Trebuchet −5.7; [Desert standoff](2026-12-06-desert-standoff-scope.md), branch 2). **Does a per-round cost
charged only on rounds that end out of contact keep s ≤ 5 % on the UrbanMech / Hunchback Desert cells without the
controls' tax, and at which dose?**

The reward design is the user's and the note's questions are open. Standing guidance (open ML design choices that are
cheap as config keys: configurable, settings trained in parallel, starting on the leans, reassessed from results): the
term is an opt-in ablation switch whose first setting is the note's leans, and the one choice cheap enough to train in
parallel and not predicted "no change" — the dose — has two settings here.

What it changes: branch 1 below makes the no-contact cost the stall-price candidate for the next scoreboard recipe (a
recipe change: the user's decision); branches 2 / 3 make the grace period (B2, a contact-counter observation feature)
the next build; branch 4 sends the form back to the design note.

## The term (as built) and the note's questions

`reward.NoContactCostReward`: −1 on a step whose round ended without contact with any live enemy, weighted by
`no_contact_cost`; read on the reward view of the round (`MegaMekSimEnv._reward_view`, the state at its end). Docs:
`docs/observations-and-rewards.md` "NoContactCost", `megamek_gym/sim/CLAUDE.md` reward table.

| Note question | Setting in every arm here | Key | Why not an arm |
|---|---|---|---|
| 1. Contact definition | **A1**: `has_los_current` of the reward view — the observation's own line of sight from the RL unit to any live enemy. In the recipe (`obs_los_rule` off) the standing LOS table, symmetric (checked on Desert Mountain 2 / BattleForce 2: 0 of 73,984 hex pairs differ by direction), so "either way" holds; it is the pre-reading's **A1t** | `no_contact_def: los` (A2 = `los_range`: in sight and within the longer usable weapon range of the two units) | Pre-reading: A1t / A1r / A2 / A3 / A4 differ by ≤ 0.7 charged rounds per game on every cell, A2 = A1 on the Preta; a training arm on A2 is predicted "no change" |
| 2. When it starts | **B1**: every no-contact round | — | B2 / B3 need a contact-counter feature (new `OBS_SIZE`, checkpoints incompatible): not cheap, not built (below) |
| 3. Form | **C1**: plain per-round cost, **not annealed** | `no_contact_anneal: false` (true = decays with `shaping_anneal_start` like the shaping terms) | The recipe does not anneal (`shaping_anneal_start` 1.0): the key has no effect in these runs. C2 cannot move an optimum, C3 does not reach it at γ 0.9 (note §1 C): not built |
| 4. Dose | **0.2** (`nc02`) on all five cells; **0.1** (`nc01`) on UrbanMech / Hunchback / Jenner / Trebuchet | `no_contact_cost` | — (the parallel setting) |
| 5. Kill step | **never charged** — and neither is any step that ends the game (round cap, the opponents' opening move of the next round) | — | On master the terminal observation's line of sight is hard-coded False; the term ignores it. Charging the cap step correctly needs the terminal-step fix (below) |
| 6. Exemptions | **none** | — | A hand rule; the Preta is read as a predicted trade |
| 7. Baseline comparability | **(a)**: master without the terminal-step fix, against the stored `sb1202` / `tc02` runs, plus one reproduction run as the guard (below) | — | — |
| 8. Self-play / 1 vs N | Contact with **any** live enemy (`has_los_current` is the OR over live enemies; `los_range` per enemy) | — | Changes nothing in 1v1 |

**Every game-ending step is uncharged** — the kill step, the round-cap step and a step whose round the opponents'
opening move ends — wider than the design note's lean (question 5: skip the kill step only). Charging the cap step
correctly needs the cap round's real line of sight, which only the pending terminal-step fix supplies (master's terminal
observation reads False, so the term would charge every cap step regardless of contact); the cap step is left out
rather than charged wrongly. Its size: one round's cost discounted to the start, about c·γ^n for a cap round n
(0.2 · 0.9^40 ≈ 0.003 at the recipe's cap 40), and at most c on the step itself.

**Interaction with the terminal-step fix** (branch `terminal-obs-reward`, `a0435df`, not on master): it gives the
terminal observation a `round_end` with the real line of sight. The term gates on `terminated` / `truncated` first and
never reads a terminal step's line of sight, so its value is the same with or without the fix (checked: the new
tests pass on a scratch merge of this branch with `terminal-obs-reward` at `a43ca30`, whose `megamek_gym/` equals
its later head `81049b8`; see "Records"). What the fix would change in
these arms is the *other* terms' last-step reward (+0.27 mean, |Δ| 0.54 on the killing step), which is why the
deploy must not contain it (Comparability).

## Arms

Desert Mountain 2 mirrors, the `sb1202` recipe (`configs/open_board_retrain_1202/<unit>_desert[_s9402].yaml`: 3M
steps, γ 0.9, `reward_mode: expected`, `enemy_reach_channels`, `cover_requires_los`, `draw_penalty` 0.5, `time_cost` 0)
plus one delta, seeds 9401 / 9402, 2 × 1,000 greedy evals chained (eval seeds 1, 2).

| Arm | Delta | Cells | Runs |
|---|---|---|---|
| `nc02` | `no_contact_cost: 0.2` (`los`, not annealed) | UrbanMech, Hunchback (decisive), Preta (trade-predicted), Jenner, Trebuchet (controls) | 10 |
| `nc01` | `no_contact_cost: 0.1` | UrbanMech, Hunchback, Jenner, Trebuchet | 8 |
| `tc02rep` | none: `configs/desert_standoff_1206/urbie_desert_tc02.yaml` with only `exp_name` changed | UrbanMech, seed 9401 | 1 |
| `sbrep` | none: the `sb1202` config of the cell and seed with only `exp_name` changed (same-file baseline of the controls) | Jenner, Trebuchet | 4 |

Baselines: the same-file `sbrep` reruns for the controls (above), and stored: `sb1202` 3M runs (`runs/cnn-mir-<cell>-desert-sb1202__940{1,2}__*`, deploy
`609ff52`) and `tc02` (`runs/cnn-mir-<cell>-desert-tc02-ds1206__940{1,2}__*`, deploy `3a162de`); `tc01` UrbanMech /
Hunchback as the dose comparator. Locust (a `tc02` *trades* cell) is left out: not in the note's arm set, seed-split
baseline (s 18.9 / 2.5); +2 runs, +2.3 h wall if the director wants it (two lines in the queue file).

## Comparability

What on master since the baselines could make a new run not comparable:

- **Since `3a162de` (`tc02`)**: Princess sprints under `allow_sprint` (off in the recipe; the game-hash reference
  re-recorded at `6c3334d` changed only the two sprint cells, every Desert cell identical), opt-in blocks
  (`known_reply_channels`, `predicted_reply_ablate`), the run.json `scalar_summary` (logging) and a trainer refusal of
  an eval-only key: none reaches a recipe game or the trainer's random streams [argued from the diff]. This branch's
  term at 0 is bit-identical (game-hash check IDENTICAL on both references, below).
- **Since `609ff52` (`sb1202`)**: buildings (Downtown only), `obs_los_rule` (off), sprint validation (off), and the
  env-worker / trainer RNG seeding (`bf262c5`, `d6801aa`): a training run at the same seed is a different random draw
  than `sb1202`'s, as `tc02` already was; file 98 compared `tc02` with `sb1202` on that footing, and the scope
  close-out showed the stored `sb1202` checkpoints play identical games on the newer sim [C].
- **`trainer-hygiene`, merged on master since this branch point** (with the two-digest game-hash tool and
  `housekeeping-1209`), changes no recipe run: its trainer changes are logged loss scalars (means per update: logging
  only), a refusal at load of a minibatch layout with a one-sample minibatch (does not trigger for these runs: 38 envs ×
  128 steps in 4 minibatches, 1,216 samples each) and a change of the `agent_target` fire mask, which the recipe
  (`firing_mode: heuristic`) does not use. The reviewer ran deploy `3a162de`'s own `game_hash.py` and its reference
  against the merged tree: only the 11 sprint-cell games differ (Princess sprints, off in the recipe), every Desert cell
  IDENTICAL.
- **Pending branch** that could reach the deploy: `terminal-obs-reward` (changes every arm's last-step reward: the
  arms would no longer share the baselines' objective).

Guard: **`tc02rep`** re-trains the stored `ds-urbie-tc02` run (same config, seed 9401) on this deploy. Training is a
deterministic function of the config seed (`tests/test_train_seeding.py`; same box, same 8-lane torch thread count), so
on an unchanged training function it reproduces the stored run's totals (199,541 games: 111,635 W / 70,364 L / 17,542 D)
and both eval records (seed 1: 705 / 218 / 77; seed 2: 673 / 258 / 69) exactly. **Dispatch check:** the deploy head
must not contain `a0435df` (`git merge-base --is-ancestor a0435df <head>` must fail); if the fix has merged by then,
this file needs a same-file `sb1202` + `tc02` baseline (option (b), +20 runs) instead.

Same-file baseline of the controls: **`sbrep`** reruns the `sb1202` recipe (no cost) on the Jenner and Trebuchet
cells, both seeds. The decision turns on the controls' Δ(W − L) against a −2.5 guard, and the stored `sb1202` runs were
trained two deploys ago, before the trainer seeding change: a rerun cannot reproduce them, and the guard would be read
against a training-draw noise of unknown size. `sbrep` and the `nc` arms share the deploy and the seeding, so their
difference is the term's alone; `sbrep` − `sb1202` measures the draw noise on these cells.

## Readings

Per run, the scope entry's reading: `loss_anatomy.py run --arm base` (greedy, env seeds 1–1,000, cap 40), then
`standoff_score.py compare --base <sb1202 records> --arm <arm records>` per cell: s (standoff share: cap draws with line
of sight in ≤ 20 % of the last 10 rounds), W / L / W − L, two-seed means; the box eval records beside them. Also from
TensorBoard: `reward/NoContactCostReward` (the charge per episode) over training.

## Hypothesis and predictions (committed before any run)

By the note's [I] argument a C1 cost at c charges a stand as `time_cost` c does (every stand round is out of contact)
and an engaging line only for its out-of-contact rounds, so it should solve where `tc02` did. The controls' `tc02` tax
came from fewer short disengagements ([pre-reading](2026-12-08-no-contact-prereading.md)), which B1 also charges, but
the [disengagement value](2026-12-08-disengage-value.md) reading found the Jenner's disengagement is not the lever, so
part of the Jenner's tax likely came from the urgency `time_cost` puts on in-sight rounds, which this term does not.

- `nc02` UrbanMech **solved** or better 65 %; Hunchback **solved** or better 70 %.
- `nc02` Preta: no effect 50 %, partial 25 %, trades 15 %, solved 10 %.
- `nc02` control guard (Δ(W − L) ≥ −2.5 vs `sb1202`): Jenner 50 %, Trebuchet 40 %; each control's Δ(W − L) above
  `tc02`'s by ≥ 2.5: Jenner 65 %, Trebuchet 50 %.
- `nc01`: UrbanMech solved 45 % (`tc01` was partial), Hunchback solved 60 %; guard Jenner 65 %, Trebuchet 55 %.
- `tc02rep` reproduces `ds-urbie-tc02` exactly 70 %.
- Branch: 1 (works) 35 %, 2 (narrower, still taxed) 35 %, 3 (same tax) 20 %, 4 (does not reach) 10 %.

## Decision rule (committed before any run)

Per arm (`nc02`, `nc01`), the scope entry's per-cell rule against `sb1202` (solved: s ≤ 5 % on every seed and
Δ(W − L) ≥ −2.5; solved well: also Δ(W − L) ≥ +5; trades: mean s ≤ 10 % and Δ(W − L) ≤ −5; partial: mean s ≤ half
the baseline's; else no effect) on UrbanMech / Hunchback; on the controls the guard Δ(W − L) ≥ −2.5 (against the baseline step 0 names).

0. **Comparability first.** `tc02rep` identical to `ds-urbie-tc02` (totals and both eval records) → read as is. Not
   identical but within the scope's noise (|Δ(W − L)| ≤ 2.5 and s within 2 points of `tc02`'s on the reading) → read as
   is, noted. Beyond that → the deploy changed training: every verdict below is provisional and a same-file `sb1202` /
   `tc02` baseline follows before any recommendation.
   **Controls' baseline.** Each control's Δ(W − L) (guard and the comparison with `tc02`) is computed against both the
   same-file `sbrep` and the stored `sb1202`. When the two readings agree (same side of −2.5, and of `tc02`'s Δ + 2.5)
   the verdict stands. When they disagree, the **same-file `sbrep` governs** (same deploy and seeding as the arms) and
   the stored reading is reported beside it; if in addition `sbrep` − `sb1202` exceeds 2.5 in |Δ(W − L)| on that cell,
   the control's verdict is marked noise-limited (the guard's margin is within the measured training-draw noise) and a
   branch that rests on it is reported as provisional. The standoff cells stay read against the stored `sb1202` (their
   decisive gaps are large; no same-file baseline there).
1. **Narrow stall price works** — an arm *solves* (or better) both UrbanMech and Hunchback and both controls pass the
   guard. Recommend that arm (the lower dose if both qualify) as the stall-price candidate for the next scoreboard
   recipe: the user's decision; the Preta verdict reported beside it.
2. **Narrower, still taxed** — an arm solves both, a control fails the guard, and on every failing control the arm's
   Δ(W − L) is ≥ 2.5 above `tc02`'s: the form is preferred to `time_cost`, the remainder is the short-disengagement
   charge; propose building B2 (grace k = 3, a contact-counter observation feature: `OBS_SIZE` change, the user's call)
   as the next row.
3. **Same tax** — an arm solves both, and a failing control is not ≥ 2.5 above `tc02`'s Δ(W − L) (within 2.5 of it,
   or worse than it): the per-round form
   prices the controls as `time_cost` does (the pre-reading's [I] confirmed); B2 is the only no-contact lever left;
   propose it as in 2, with that evidence.
4. **Does not reach** — no arm solves both standoff cells: the narrow form loses what `time_cost` had (against the note's
   §3 [I]); read `reward/NoContactCostReward` and the stand's charged rounds before proposing anything.

Branches 1–4 are exhaustive. *Amended after review, before dispatch (nothing had run):* branch 3 first read "within 2.5
of `tc02`'s Δ", which left a failing control more than 2.5 worse than `tc02` in no branch; step 0's controls'
baseline (`sbrep` beside `sb1202`) was added in the same amendment.

Arms are read in the order `nc02`, `nc01`; when they land in different branches, the better branch (1 > 2 > 3 > 4)
decides and both are reported. The Preta is reported per arm, never decisive.

## Records (preparation)

- Tests: `tests/test_no_contact_cost.py` (30 after review; 29 before): constructed reward views (in / out of sight, beyond range, usable weapons
  only, 1 vs N, a destroyed enemy, game-ending steps by `terminated` and `truncated`), composite (component only when
  on, order, weight, anneal exemption both ways, episode totals), config (defaults, `LEGACY_DEFAULTS`, validation incl.
  Java refused, YAML round trip, a saved config without the keys loads off), seeded random-action games (Desert
  Mountain 2 Jenner 1v1 cap 12, Woodland Hunchback vs two Locusts) where every step's weighted term equals an
  independent recomputation from the round log's end-of-round snapshot and the LOS table (kill and cap endings seen),
  moves-first and moves-second decisions both seen and both charged (added after review), the term under
  `obs_los_rule` (the reward view follows the rule: the charge = `firing.unit_los` on the end-of-round units, on
  BattleForce 2 games where the rule and the standing table differ; added after review),
  a game ended by the opponents' opening move, seeded-error controls (charging the terminal step; reading the raw
  observation instead of the round's end view; the two definitions told apart), off = unchanged rewards, a short
  `train_ppo.py` run (TensorBoard `reward/NoContactCostReward`) + `eval.py`, the queue file's configs.
- Off is bit-identical: `tools/validation/game_hash.py check` IDENTICAL on `tests/data/game_hashes.json` (296 games)
  and `game_hashes_long.json` (64), compiled and pure-Python pathfinder (the digests fold the rewards).
- Unit suite on the branch: 3,115 passed (`-n 6`, 14 min on a loaded workstation).
- Scratch merge with `terminal-obs-reward` (`a43ca30`; code merged cleanly, conflicts in `CLAUDE.md` / the index only):
  `tests/test_no_contact_cost.py` 29 passed with `tests/test_terminal_reward.py` passing beside it. One control was
  master-specific on the first try (a term reading the terminal view's line of sight is caught on master, where it reads
  False, but not where the fix supplies a real one for a kill in sight); it now charges the last step outright and
  holds on both trees.
- `train_queue.py configs/queue_no_contact_cost_1209.yaml --parallel 8 --dry-run`: 23 training + 46 eval commands
  (after the review amendment: + 4 `sbrep` runs).

## Cost

Box, 8 lanes. Run times [M, carried from file 98's measured wall times, `runs/queue__20261207_171857`]: per cell the
`tc02` run (UrbanMech 3.0 / 3.1 h, Hunchback 3.1 / 3.2, Preta 3.8 / 3.8, Jenner 4.6 / 4.3, Trebuchet 3.6 / 3.6) for
`nc02` and `tc02rep`, `tc01` for `nc01` UrbanMech / Hunchback (2.3 / 2.4, 3.2 / 3.1), the control's `tc02` time for
`nc01` Jenner / Trebuchet (no `tc01` control run exists) [I], and the stored `sb1202` runs for `sbrep` (Jenner 4.3 /
4.5 h, Trebuchet 3.6 / 3.3 h, run.json created → ended) [M]. Evals 1.95 min each (file 98's 68 evals). Total **81.8
training lane-h + 1.5 eval lane-h, ~11.1 h wall** (scheduler simulation, longest first, evals first into a free lane);
~12.7 h with a 15 % margin (a cost that shortens games changes the per-step cost: `tc02` UrbanMech ran at 278 SPS
against `sb1202`'s 370).

## Dispatch (for the director)

1. After `99-known-reply.yaml` drains (inbox `done/`): merge `no-contact-cost` into master; check the head does not
   contain `a0435df` (Comparability); `git push box master`; `ssh box 'cd megamek-gym && docker compose restart queue'`.
2. `scp configs/queue_no_contact_cost_1209.yaml box:megamek-gym/runs/queue_inbox/.99z-no-contact-cost.yaml` then
   `ssh box 'cd megamek-gym/runs/queue_inbox && mv .99z-no-contact-cost.yaml 99z-no-contact-cost.yaml'`
   (`99z` sorts after `99-known-reply.yaml`; the inbox runs files in filename order).
3. Confirm pickup with `box_watch.py --until-event`; record the launch time and queue dir here.

## Runs

**Dispatched 2026-12-09 15:56 UTC** on the box at master `753d2ef` (does not contain `a0435df`; game-hash gate in
the image IDENTICAL on `game_hashes.json` and `game_hashes_long.json` in both pathfinder forms, compiled fingerprint
`f57cc0dd3a1bc2bc`), inbox file `99z-no-contact-cost.yaml` → `runs/queue__20261209_155635` (69 entries, 8 lanes).
Expected drain ~03:00–04:40 UTC 2026-12-10 (11.1–12.7 h).

<!-- after the run: experiments.py md 'runs/cnn-mir-*-desert-*-nc1209__*' --eval -->

## Results

### Runs and records

Box queue `runs/queue__20261209_155635`, deploy **`753d2ef`**, 2026-12-09 15:56 → 2026-12-10 03:44 UTC (11.8 h wall):
**all 69 entries SUCCESS** (23 training, 46 evals), no crash; every run.json `completed`, git `753d2ef`. Synced with
`sync_runs.py pull` (nothing left to transfer). Every eval record checked: 1,000 greedy games (`num_episodes`,
`episodes` and `summary` all 1,000), checkpoint = the run's own `latest.pt` at update 616 / step 2,996,224 (the final
one), own config (no `--config`), deploy-zone hash `ba2eda63870c` (= every `sb1202` / `tc02` / `tc01` baseline eval),
no altered-eval stamp (`run_records.is_altered_eval` false, `predictor_override` null).

Close-out readings on the workstation, 2026-12-10, from a clean detached worktree at **`753d2ef`** (the deploy; master's
`megamek_gym/` and `tools/` are unchanged since), compiled pathfinder built from it into a scratch dir (fingerprint
`f57cc0dd3a1bc2bc` = the box's), `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`, 8 processes, one torch thread each, no JVM:

- 24 × `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1` (the 23 runs + one reproduction): all exit 0,
  7.5 min wall. Records `runs/analysis/no_contact_cost_1209/rec/` (gitignored; `job.sh`, `jobs.txt`, `log/`).
- **Gate (tree = the baselines' games): passed.** The reproduction of `cnn-mir-urbie-desert-sb1202` 9401 equals the
  stored `runs/analysis/loss_anatomy_1204/rec/` record on every field that record holds, all 1,000 games. The `sb1202`,
  `tc02` and `tc01` rows below are carried records [C] (file 98's close-out) whose games this tree plays identically.
- Scripts and outputs in `runs/analysis/no_contact_cost_1209/scripts/`: `score.py` → `score.txt`, `verdicts.json`
  (`standoff_score.score_record` / `verdict`); `phases.py` (the pre-reading's `prereading.py` on these arms) →
  `phases.json`, `phase_report.py`; `tb_charge.py` → `tb/` (the TensorBoard charge per training episode).
- Check of the term against the games: the records' per-game `NoContactCostReward` / c equals the charged-round count
  the pre-reading's A1t predicate gives (standing LOS table, decided game's last round uncharged) in all but 4–37 of
  2,000 games per arm (≤ 0.02 rounds per game).

Every number below is measured here unless marked [C] (carried: stored records) or [E] (the box's eval records, eval
seeds 1 and 2, 1,000 greedy games each).

### Per run (env seeds 1–1,000, greedy, cap 40; % of games)

s = standoff share (P + E cap draws), never = never in sight; rounds = mean game length; [E] W − L = mean of the run's
two eval records.

| Cell | Arm | Seed | W | L | D | **W − L** | **s** (P / E) | never | rounds | [E] W − L |
|---|---|---|---|---|---|---|---|---|---|---|
| UrbanMech | `sb1202` [C] | 9401 | 52.0 | 12.5 | 35.5 | +39.5 | 31.2 (27.0 / 4.2) | 21.8 | 21.3 | +41.6 |
| | | 9402 | 52.7 | 14.3 | 33.0 | +38.4 | 28.2 (24.5 / 3.7) | 19.9 | 20.6 | +41.3 |
| | `tc02` [C] | 9401 | 66.0 | 26.0 | 8.0 | +40.0 | 2.1 (1.5 / 0.6) | 0.0 | 12.9 | +45.1 |
| | | 9402 | 66.6 | 26.2 | 7.2 | +40.4 | 2.0 (1.5 / 0.5) | 0.0 | 12.9 | +42.7 |
| | `tc02rep` | 9401 | 66.0 | 26.0 | 8.0 | +40.0 | 2.1 (1.5 / 0.6) | 0.0 | 12.9 | +45.1 |
| | `nc02` | 9401 | 65.1 | 28.3 | 6.6 | **+36.8** | **0.6** (0.5 / 0.1) | 0.0 | 13.2 | +40.8 |
| | | 9402 | 63.0 | 27.7 | 9.3 | **+35.3** | **0.7** (0.7 / 0.0) | 0.0 | 13.9 | +43.2 |
| | `nc01` | 9401 | 64.8 | 26.3 | 8.9 | **+38.5** | **1.3** (1.2 / 0.1) | 0.0 | 13.9 | +43.8 |
| | | 9402 | 65.8 | 25.6 | 8.6 | **+40.2** | **1.2** (1.1 / 0.1) | 0.0 | 13.4 | +44.8 |
| Hunchback | `sb1202` [C] | 9401 | 57.1 | 13.7 | 29.2 | +43.4 | 27.2 (17.2 / 10.0) | 14.6 | 18.9 | +43.7 |
| | | 9402 | 55.4 | 15.3 | 29.3 | +40.1 | 26.7 (16.2 / 10.5) | 23.1 | 17.7 | +38.9 |
| | `nc02` | 9401 | 69.5 | 26.2 | 4.3 | **+43.3** | **1.3** (1.2 / 0.1) | 0.0 | 8.5 | +36.0 |
| | | 9402 | 69.1 | 25.7 | 5.2 | **+43.4** | **1.9** (1.8 / 0.1) | 0.0 | 8.9 | +40.9 |
| | `nc01` | 9401 | 70.8 | 23.6 | 5.6 | **+47.2** | **2.8** (2.5 / 0.3) | 0.0 | 9.5 | +42.8 |
| | | 9402 | 68.4 | 26.1 | 5.5 | **+42.3** | **2.2** (2.1 / 0.1) | 0.0 | 9.2 | +43.0 |
| Preta | `sb1202` [C] | 9401 | 58.5 | 18.8 | 22.7 | +39.7 | 20.6 (11.1 / 9.5) | 0.7 | 20.7 | +48.6 |
| | | 9402 | 62.8 | 16.8 | 20.4 | +46.0 | 18.7 (9.5 / 9.2) | 0.0 | 20.0 | +49.0 |
| | `nc02` | 9401 | 74.2 | 22.9 | 2.9 | **+51.3** | **0.1** (0.1 / 0.0) | 0.0 | 18.0 | +49.4 |
| | | 9402 | 71.3 | 26.2 | 2.5 | **+45.1** | **0.4** (0.4 / 0.0) | 0.0 | 17.9 | +45.2 |
| Jenner (control) | `sb1202` [C] | 9401 | 64.7 | 33.6 | 1.7 | +31.1 | 0.5 | 0.0 | 13.3 | +22.5 |
| | | 9402 | 64.7 | 34.1 | 1.2 | +30.6 | 0.3 | 0.0 | 12.7 | +30.7 |
| | `tc02` [C] | 9401 / 9402 | 59.1 / 60.5 | 38.7 / 37.3 | 2.2 / 2.2 | +20.4 / +23.2 | 0.4 / 0.3 | 0.0 | 10.4 / 10.5 | +25.8 / +20.8 |
| | `sbrep` | 9401 | 63.4 | 34.3 | 2.3 | +29.1 | 0.4 | 0.0 | 13.5 | +23.8 |
| | | 9402 | 62.7 | 34.9 | 2.4 | +27.8 | 0.6 | 0.0 | 13.6 | +28.3 |
| | `nc02` | 9401 | 69.4 | 28.1 | 2.5 | **+41.3** | 0.8 | 0.0 | 12.4 | +38.5 |
| | | 9402 | 66.1 | 32.3 | 1.6 | **+33.8** | 0.5 | 0.0 | 12.3 | +35.7 |
| | `nc01` | 9401 | 64.6 | 33.6 | 1.8 | **+31.0** | 0.3 | 0.0 | 12.0 | +33.2 |
| | | 9402 | 69.0 | 29.3 | 1.7 | **+39.7** | 0.5 | 0.0 | 12.1 | +34.9 |
| Trebuchet (control) | `sb1202` [C] | 9401 | 75.0 | 17.2 | 7.8 | +57.8 | 3.3 | 1.6 | 9.3 | +57.5 |
| | | 9402 | 76.7 | 16.9 | 6.4 | +59.8 | 1.5 | 0.1 | 8.7 | +56.6 |
| | `tc02` [C] | 9401 / 9402 | 72.4 / 73.5 | 20.2 / 19.4 | 7.4 / 7.1 | +52.2 / +54.1 | 2.1 / 1.9 | 0.0 | 7.7 / 7.4 | +52.9 / +53.2 |
| | `sbrep` | 9401 | 77.4 | 16.2 | 6.4 | +61.2 | 2.1 | 0.0 | 9.2 | +57.9 |
| | | 9402 | 75.8 | 17.8 | 6.4 | +58.0 | 2.3 | 0.8 | 9.3 | +55.6 |
| | `nc02` | 9401 | 71.2 | 21.5 | 7.3 | **+49.7** | 2.2 | 0.0 | 7.7 | +50.2 |
| | | 9402 | 71.8 | 21.2 | 7.0 | **+50.6** | 2.1 | 0.0 | 7.6 | +53.0 |
| | `nc01` | 9401 | 72.0 | 20.8 | 7.2 | **+51.2** | 2.3 | 0.0 | 7.9 | +54.1 |
| | | 9402 | 72.9 | 22.4 | 4.7 | **+50.5** | 1.1 | 0.0 | 8.0 | +56.0 |

### Step 0: comparability

- **`tc02rep` is identical to `ds-urbie-tc02` 9401**: training totals 199,541 games, 111,635 / 70,364 / 17,542 (=);
  eval records seed 1 705 / 218 / 77 and seed 2 673 / 258 / 69 (=); final weights bit-identical (every tensor of
  `latest.pt`'s model); the 1,000 analysis games identical on every field. The deploy did not change training: **read
  as is.**
- **Controls' baseline.** `sbrep` − `sb1202` Δ(W − L): Jenner −2.4 (pooled with the eval records −1.2), Trebuchet +0.8
  (0.0): within 2.5, so no control verdict is noise-limited. Both baselines put every control reading on the same side
  of −2.5 and of `tc02`'s Δ + 2.5 (table below): the verdicts agree; the same-file `sbrep` reading is quoted first.

### The per-cell rule (`standoff_score.py` `verdict`, two-seed means)

Standoff cells against the stored `sb1202`; controls against `sbrep` (and `sb1202`). [E] / pooled: the same Δ(W − L)
on the box eval records (2 × 1,000 games per run, other seeds) and over all 3,000 games per run.

| Cell | Arm | s base → arm (seeds) | ΔW | **Δ(W − L)** | [E] / pooled | **Verdict** |
|---|---|---|---|---|---|---|
| UrbanMech | `nc02` | 29.7 → 0.6 (0.6, 0.7) | +11.7 | **−2.9** | +0.5 / −0.6 | **partial** (s met on both seeds; Δ(W − L) misses −2.5 by 0.4) |
| | `nc01` | 29.7 → 1.2 (1.3, 1.2) | +12.9 | **+0.4** | +2.9 / +2.0 | **solved** |
| | `tc02` [C] | 29.7 → 2.0 | +13.9 | +1.2 | +2.5 / +2.1 | solved |
| Hunchback | `nc02` | 26.9 → 1.6 (1.3, 1.9) | +13.0 | **+1.6** | −2.8 / −1.3 | **solved** |
| | `nc01` | 26.9 → 2.5 (2.8, 2.2) | +13.3 | **+3.0** | +1.6 / +2.1 | **solved** |
| | `tc02` [C] | 26.9 → 1.2 | +12.5 | −0.3 | −1.1 / −0.8 | solved |
| Preta | `nc02` | 19.6 → 0.2 (0.1, 0.4) | +12.1 | **+5.4** | −1.5 / +0.8 | **solved well** (never decisive) |
| | `tc02` [C] | 19.6 → 17.1 | +2.7 | +2.7 | −0.5 / +0.6 | no effect |
| Jenner | `nc02` | 0.5 → 0.7 | +4.7 | **+9.1** (vs `sb1202` +6.7) | +11.1 / +10.4 | guard **passed** |
| | `nc01` | 0.5 → 0.4 | +3.8 | **+6.9** (+4.5) | +8.0 / +7.6 | guard **passed** |
| | `tc02` [C] | 0.5 → 0.3 | −3.2 | −6.7 (−9.1) | −2.7 / −4.0 | failed |
| Trebuchet | `nc02` | 2.2 → 2.2 | −5.1 | **−9.4** (−8.6) | −5.1 / −6.6 | guard **failed** |
| | `nc01` | 2.2 → 1.7 | −4.1 | **−8.8** (−7.9) | −1.6 / −4.0 | guard **failed** |
| | `tc02` [C] | 2.2 → 2.0 | −3.6 | −6.4 (−5.6) | −3.6 / −4.6 | failed |

### Decision rule: which branch fired

- **`nc02`** solves Hunchback but not UrbanMech (*partial*: s 0.6 / 0.7, Δ(W − L) −2.9 against the −2.5 bar): it does
  not solve both standoff cells — on its own, branch 4.
- **`nc01`** solves both (UrbanMech s 1.2, +0.4; Hunchback s 2.5, +3.0). Controls: Jenner passes the guard (+6.9 vs
  `sbrep`, +4.5 vs `sb1202`), **Trebuchet fails it** (−8.8 / −7.9). On the failing control, is `nc01` ≥ 2.5 above
  `tc02`'s Δ? −8.8 vs −6.4 (`sbrep`), −7.9 vs −5.6 (`sb1202`): **2.4 / 2.3 below it** → not branch 2; **branch 3**.
- Better branch of the two arms (3 > 4): **branch 3, "same tax"** — the per-round no-contact form prices the
  Trebuchet as `time_cost` does; B2 (a grace period with a contact-counter feature) is the no-contact lever left.
- **How firm.** Branch 3 holds on every reading of the Trebuchet: env seeds (`nc01` 2.4 below `tc02`), pooled 3,000
  games (−4.0 vs `tc02`'s −4.6: 0.6 above, still < 2.5 above). The guard failure is firm on the rule's games
  (−8.8, both seeds −8.4 / −9.1 against `sbrep`'s mean) and pooled (−4.0), but **not on the eval records alone**
  (−1.6: would pass); on those `nc01` would read as branch 1. The Trebuchet `nc01` env-seed reading sits ~4 points
  below its own eval records (+50.9 vs +55.1), the largest such gap in the file; the size of the tax is therefore
  uncertain (−1.6 to −8.8), its sign is not: all 12 per-seed readings of `nc01` and `nc02` (2 seeds × {env, eval 1,
  eval 2}, each against `sbrep`'s mean on the same seeds) are negative, −0.5 to −9.9. The UrbanMech `nc02` miss is
  equally thin (−2.9 env, +0.5 eval, −0.6 pooled).

### Readings beside the rule

- **Where the charge went (greedy games, A1t = the term's predicate, charged rounds per game).** Standoff cells 13.9 /
  13.4 (`sb1202`) → 2.0–2.7 under `nc`; Preta 8.8 → 1.0; Jenner 2.0 (`sbrep`) → 0.7 / 0.9; Trebuchet 3.9 → 1.8 /
  2.1. Over training (TensorBoard, charged rounds per sampled episode, first 5 % → last 10 % of steps): UrbanMech `nc02`
  3.9 → 2.1, `nc01` 6.3 → 2.4; Hunchback 2.5 → 2.1 / 3.7 → 2.6; Preta 3.3 → 1.5; Jenner 1.5 → 0.9 / 1.6 → 1.3;
  Trebuchet 1.8 → 1.6 / 2.1 → 2.1 (flat).
- **The standoff cells: as `tc02`, an even fight.** Draws 29–34 % → 6–9 % (UrbanMech) / 4–6 % (Hunchback) split into
  W and L about equally (ΔW +11.7 to +13.3, ΔL +10.4 to +14.6 points); never-in-sight 15–23 % → 0; games 21.0 → 13.2–13.9 / 18.3 →
  8.5–9.5 rounds. Same as `tc02` on every count within ~2 points.
- **The Preta, which `time_cost` did not reach, is solved.** s 19.6 → 0.2, draws 21.6 → 2.7 %; E-class standoffs (out of
  sight after an exchange) 9.4 → 0.0; out-of-sight rounds after contact 7.6 → 0.7 per game, in-sight 11.4 → 16.8; the
  in-sight expected exchange +30.7 → +45.5 HP per game. Draws went to W (+12.1) and L (+6.7): Δ(W − L) +5.4 on the rule's
  games, +0.8 pooled ([E] −1.5). The [Preta stand](2026-12-08-preta-desert-stand.md) reading predicted a trade; it is
  not one on any reading worse than −1.5.
- **The controls split, and the Trebuchet's tax is in the approach, not the re-contacts.** Under both doses both controls
  meet earlier and farther away (first sight round / distance: Jenner 1.43 / 4.9 → 1.06–1.09 / 6.8–7.1; Trebuchet
  3.15 / 5.2 → 1.60–1.77 / 6.8–7.3; `tc02` 2.02 / 6.3). Rounds before first contact (P): Trebuchet 2.30 → 0.60 / 0.77
  (`tc02` 1.02); out of sight after contact (O) 1.97 → 1.52 / 1.50 (`tc02` 1.49). Net expected exchange per game by
  bucket (HP, RL − Princess): Trebuchet opening +2.74 → +0.65 / +0.80 (`tc02` +1.49), re-contact +5.37 → +3.13 / +3.21,
  continuing +19.66 → +21.59 / +21.31: the loss is the rushed approach. The Jenner — whose `tc02` tax the pre-reading put
  in fewer re-contacts — gains instead: O 1.69 → 0.99 / 1.02, but continuing in-sight exchange +11.8 → +17.7 / +16.2 HP
  per game, Δ(W − L) +9.1 / +6.9 (every reading positive, +4.5 to +11.1). Unlike `time_cost`, the in-sight rounds are
  free here, and the Jenner's in-sight play improved.

### Predictions scored

- `nc02` UrbanMech solved or better (65 %): **wrong** (partial by 0.4 W − L; s met). Hunchback solved or better (70 %):
  right.
- `nc02` Preta (no effect 50 / partial 25 / trades 15 / solved 10 %): **solved well** — the least-weighted outcome; the
  predicted trade did not happen.
- `nc02` guard Jenner (50 %): right (passed, +9.1); Trebuchet (40 %): wrong (failed, −9.4). Above `tc02`'s Δ by ≥ 2.5:
  Jenner (65 %) right (+15.8 above); Trebuchet (50 %) wrong (3.0 below).
- `nc01`: UrbanMech solved (45 %) right; Hunchback solved (60 %) right; guard Jenner (65 %) right; Trebuchet (55 %)
  wrong.
- `tc02rep` exact (70 %): right — bit-identical weights.
- Branch: 1 35 % / 2 35 % / **3 20 %** (fired) / 4 10 %.

### Training cost

88.4 training lane-h + 1.67 eval lane-h (2.2 min per eval), 11.8 h wall on 8 lanes, against 81.8 + 1.5 lane-h and
11.1 h estimated (12.7 h with margin). Per run (h): UrbanMech `nc` 2.4–2.6, Hunchback 2.7–3.5, Preta 4.7, Jenner
5.3–5.5 (`sbrep` 5.4–5.6), Trebuchet 3.4–3.6. Longer than file 98 on the Jenner / Preta (games no shorter than the
baseline's: Jenner 12.0–12.3 rounds vs `tc02`'s 10.4).

## Conclusion

**Branch 3, "same tax".** A per-round cost charged only out of contact solves the UrbanMech and Hunchback Desert standoff
as well as `time_cost` 0.2 did (`nc01`: s 29.7 → 1.2 / 26.9 → 2.5, Δ(W − L) +0.4 / +3.0), and at 0.2 it also solves the
Preta stand that `time_cost` never reached (s 19.6 → 0.2, Δ(W − L) +5.4 on the rule's games). It removes the Jenner's
`time_cost` tax and turns it into a gain (+6.9 / +9.1 W − L). But the Trebuchet control pays about what it paid under
`time_cost` (−8.8 / −9.4 on the rule's games, −4.0 / −6.6 pooled; `tc02` −6.4 / −4.6), so by the committed rule the
per-round form prices the controls as `time_cost` does. The mechanism moved: the Trebuchet's tax now sits in a rushed
approach (rounds before first sight 2.3 → 0.6–0.8, worse opening exchange), which a B1 cost charges every round of.
Per the rule, B2 (charge only after k consecutive no-contact rounds; a contact-counter observation feature, an
`OBS_SIZE` change) is the next no-contact lever; the Trebuchet's 2.3-round approach is mostly shorter than k = 3, so the
reading supports it. No recipe change is recommended from this file; the design note's questions stay the user's
(implications below).

### What the result implies for the design note's eight questions (`docs/no-contact-cost-design.md` §4)

1. **Contact definition** — A1 (`has_los_current`) did its job: the term matches the A1t round count in ≥ 98 % of games
   and removed every standoff class it was meant to (never-in-sight 15–23 % → 0, E-class → ≤ 0.3). Nothing here argues
   for A2. **Recommend A1.**
2. **When it starts** — B1 solves both standoff cells (and the Preta) but charges the Trebuchet's approach (P 2.3 rounds
   per baseline game) and costs it −8.8 W − L (pooled −4.0). B2 k = 3 would leave most of that approach uncharged and
   (pre-reading) still charge 78–80 % of the UrbanMech / Hunchback stand. **Recommend B2 k = 3 as the next build** —
   the user's call, since it changes `OBS_SIZE`.
3. **Form** — C1, not annealed: works at 3M, no sign of the stand returning late in training (charge per episode falls
   or stays flat to the end). **Recommend C1.**
4. **Dose** — 0.1 is the lowest dose that solves both (0.2 misses the UrbanMech by 0.4 W − L) and taxes the Trebuchet
   less pooled (−4.0 vs −6.6); 0.2 gains more on the Jenner (+9.1 vs +6.9) and is the measured dose on the Preta.
   **Recommend 0.1** (the rule's lower-dose preference), with the Preta's 0.1 unmeasured.
5. **Kill step** — never charged (nor any game-ending step); the term charged 0.7–2.7 rounds per greedy game and no
   reading needed the cap step. **Keep**; the terminal-step fix can charge the cap round correctly (≤ c·0.9^40 ≈ 0.003).
6. **Exemptions** — none needed: the Preta, the one case the note expected to need one, is *solved well* (no worse than
   −1.5 on any reading). **Recommend none.**
7. **Baseline comparability** — option (a) held: the `tc02` reproduction is bit-identical and the same-file `sbrep`
   differs from `sb1202` by −2.4 / +0.8 (−1.2 / 0.0 pooled). **(a) was sufficient**; the form meets the terminal-step
   fix in the next retrain.
8. **Self-play / 1 vs N** — not measured (1v1 only). The lean (both sides pay, contact with any enemy) is unaffected.

## Next steps

Proposed as BACKLOG rows (not started):

1. **No-contact cost with a grace period (B2, k = 3)** — the rule's branch-3 proposal: does charging only after 3
   no-contact rounds spare the Trebuchet's approach and keep UrbanMech / Hunchback solved? Needs a contact-counter
   feature (`OBS_SIZE` change: the user's call). Cheapest deciding arm after the build: `nc01` + k = 3 on Trebuchet,
   UrbanMech, Hunchback (+ Jenner), 2 seeds, box, ~8 runs / ~25 lane-h / ~5 h wall.
2. **Trebuchet approach under the no-contact cost (eval-only, before 1)** — is the rushed approach the lever? Frozen `nc01`
   Trebuchet checkpoints with their first rounds scripted to `sbrep`'s approach pace (a `pocket_opening.py`-style `hold`
   until first sight or round 3), paired env seeds 1–1,000: if Δ(W − L) recovers ≥ 5 the approach is the lever and B2
   is predicted to work. Workstation, ~1 h incl. a small tool change.
3. **Trebuchet Desert reading spread** — the `nc01` env-seed reading is ~4 points below its eval records (−8.8 vs −1.6
   against `sbrep`): a third 1,000-game reading (env seeds 1,001–2,000) of the Trebuchet `sbrep` / `nc01` / `nc02`
   checkpoints would size the tax. Workstation, ~10 min.
