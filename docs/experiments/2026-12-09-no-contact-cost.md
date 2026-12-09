# No-contact cost, first arms: does a stall price charged only out of contact solve the Desert standoff without the controls' tax?

Date: 2026-12-09 · Status: **prepared — not dispatched** (queue `configs/queue_no_contact_cost_1209.yaml`, inbox name
`99z-no-contact-cost.yaml`, after `99-known-reply.yaml` drains)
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

## Conclusion

## Next steps
