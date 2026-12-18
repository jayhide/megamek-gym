# Hiding screen: which no-contact charge stops Desert hiding on the new recipe without a fighting tax?

> **Bottom line** — *Hiding screen: no-contact charge variants (D-030)* · kind `experiment` · verdict `inconclusive`
> **Q:** On the new recipe and Princess, which no-contact charge (constant, grace, faded) stops Desert hiding without a W − L tax: 1M screen, 3M confirmation?
> **A:** 3M: inconclusive. nc and grace end the UrbanMech stand (s 19 → 2.6 / 2.5, ΔW−L +0.2 / +1.4; Trebuchet +0.3 / −1.0), but the Hunchback control no longer hides (s 7.2), so s ≤ 5 fails both: step 5 as written.

Date: 2026-12-17 · Status: closed 2026-12-18. Screen: the rule chose `nc`. 3M confirmation (queue
`runs/queue__20261217_172747`, `1b7f6a9`): step 5 as written, read as inconclusive ("3M confirmation: results")
Git: megamek-gym branch `d030-hiding-screen` off master `6410690` (sim unchanged: the last commit under
`megamek_gym/sim/` is master's; `env.py` gains only the opt-in counter); megamek unchanged (no Java).

## Question

Direction D-030. On Desert Mountain 2 trained agents learn to sit out of sight until the round cap: waiting earns 0,
and the fight from the parked states is worth less than 0 under the current objective
([scope](2026-12-06-desert-standoff-scope.md) R2). A constant out-of-contact charge (`no_contact_cost` 0.1 / 0.2)
removed the hiding at 3M on the UrbanMech, Hunchback and Preta and cost the Trebuchet, which does not hide, about
3.5 W − L ([no-contact cost](2026-12-09-no-contact-cost.md), [re-read](2026-12-14-treb-desert-nc-spread.md)), against
the old Princess, with no reply block and constant entropy. The user wants hiding discouraged rather than training
lengthened (2026-12-16) and asked for short, parallel runs exploring new directions instead of long ones.
**Which form of the charge stops the hiding on the new recipe without making the agent fight worse, and which one
earns a full-length confirmation?**

Why training, not a cheaper form: the frozen [approach swap](2026-12-14-treb-approach-swap.md) showed the Trebuchet
tax is a property of the whole trained policy, not of its approach rounds, so only retraining under each form can
measure its tax; and no Desert run exists against the new Princess (post-`66c6f3b`), so whether agents still hide is
itself unmeasured. Not predicted "no change" (Predictions). Already answered? No: no grace or fade arm has ever run. This screen's
`grace` arm also covers the former direction D-013 (no-contact cost with a k = 3 grace period; its line is deleted
with this entry).

## Arms

All arms: the cell's `sb1202` config (`configs/open_board_retrain_1202/<cell>_desert[_s9402].yaml`: γ 0.9,
`reward_mode: expected`, `enemy_reach_channels`, `cover_requires_los`, `draw_penalty` 0.5, `time_cost` 0, cap 40) plus
the **new recipe** (`ent_coef_end: 0.005`, the [D-029](2026-12-16-ent-anneal-new-princess.md) anneal; the known-reply
block `kzero` by default, see "Reply block") at **1,000,000 steps** (205 updates of 38 × 128), plus the arm's keys.
Configs and queue file are written by `tools/analysis/hiding_screen_configs.py` and pinned by
`tests/test_no_contact_grace.py::test_hiding_screen_queue_configs`.

| Arm | Keys | What it tests |
|---|---|---|
| `ctl` | — | same-file control: does the new recipe still hide at this length? |
| `nc` | `no_contact_cost: 0.1` | the constant charge (B1) of the 12-09 entry on the new recipe; 0.1 solved both hiding cells at 3M with the smaller UrbanMech cost |
| `grace` | + `no_contact_grace: 2`, `contact_counter_channel: true` | B2: rounds 1–2 of a spell out of contact free, round 3 on charged (the [pre-reading](2026-12-08-no-contact-prereading.md)'s "k = 3": it would charge the controls' baseline play 0.25 / 1.8 rounds per game instead of 2.1 / 4.2, and keep 78–80 % of the hiding cells' charge); the counter is an input plane, so the reward stays a function of what the agent observes. The arm therefore differs from `nc` by the extra input plane as well as by the charge: a difference between the two is not the grace period's alone |
| `fade` | `no_contact_cost: 0.1`, `no_contact_fade_start: 0.2`, `no_contact_fade_end: 0.5` | the charge at full weight while hiding would form (the first 5–15 % of training, below), linearly to 0 at half-way, none after; the other shaping terms untouched. Does a fight learned under the charge survive once the charge is gone? Its training-side `reward/NoContactCostReward` is logged already multiplied by the scale, so it undercounts rounds out of contact once the fade begins: count them from the draw share / greedy games, not from that log |

Cells (Desert Mountain 2 mirrors, seeds 9401 / 9402): **UrbanMech** and **Hunchback** (the hiding cells, decisive),
**Trebuchet** (does not hide; paid the tax: the guard), **Locust** (never run with this charge; its hiding is the E-class
evasion plateau that 6M or `time_cost` 0.2 removed: reported, not decisive). Preta and Jenner are left out (budget;
the Preta was solved by `nc02` and the Jenner gained under it).
4 cells × 4 arms × 2 seeds = **32 runs + 64 chained evals** (2 × 1,000 greedy games, eval seeds 1 / 2, own config).

**Reply block.** Whether known reply joins the recipe depends on D-028 (box, ETA 11:00–11:30 UTC 2026-12-17).
The files are generated with it (`--reply kzero`, default); if D-028 "breaks",
`tools/analysis/hiding_screen_configs.py --reply reach` rewrites every config and the queue file without it (run names
carry the tag), and the queue test follows the queue file's header. One command, nothing else changes.

### The new keys (all default off; the off value changes nothing)

- `no_contact_grace: k` (`reward.NoContactCostReward(grace=k)`): charges a non-final step iff the env's contact
  counter `no_contact_rounds` > k. 0 = the B1 term, code path unchanged.
- `contact_counter_channel` (`MegaMekSimEnv`): counts consecutive played rounds that ended out of contact
  (`reward.round_in_contact` on the round's reward view, by `no_contact_def`; reset to 0 by a round in contact and at
  reset; a game-ending step leaves it), passes it into the reward view and writes min(n, 10) / 10 on every hex of one
  board plane placed after every other block (`observation.contact_channel_base`). Off: no plane, the counter is not
  tracked. Required by `no_contact_grace` > 0; allowed alone.
- `no_contact_fade_start` / `_end` (`reward.no_contact_fade_scale`, `CompositeReward.set_component_scale`,
  `MegaMekSimEnv.set_no_contact_scale`): the trainer scales the no-contact weight alone each update and logs
  `charts/no_contact_scale`. Not with `no_contact_anneal`. Training only; eval builds the reward at scale 1.

## Run length: the evidence

Read from the stored event files of 57 Desert runs (`sb1202`, `tc01`, `tc02`, `nc01`, `nc02`, `sbrep`, `tc02rep` on
six units, the Trebuchet `ea1215` entropy runs), `charts/game_outcome` per training episode, in windows of the run's
fraction of training [M, this entry; extract and script in the scratchpad, `analyse.txt`]. All of them are 3M runs
against the **old** Princess with constant entropy (but the two `ea1215` ones) and no reply block: carried evidence
about timing, not about the new recipe.

**Hiding shows early and separates the arms early.** Training draw share of the sampling policy (two seeds):

| Cell | Arm | 2.5–5 % | 5–10 % | 10–15 % | 25–30 % | last 10 % |
|---|---|---|---|---|---|---|
| UrbanMech | `sb1202` | 64 / 58 | 72 / 67 | 60 / 62 | 34 / 49 | 31 / 27 |
| | `nc01` | 13 / 16 | 19 / 20 | 21 / 17 | 14 / 12 | 9 / 9 |
| Hunchback | `sb1202` | 10 / 17 | 19 / 19 | 19 / 17 | 21 / 20 | 21 / 22 |
| | `nc01` | 4 / 4 | 5 / 5 | 6 / 5 | 4 / 5 | 4 / 4 |
| Preta | `sb1202` / `nc02` | 31 / 15 → 2 / 3 | 30 / 27 → 3 / 3 | 31 / 31 → 3 / 3 | 28 / 30 → 3 / 3 | 22 / 22 → 3 / 3 |
| Locust | `sb1202` | 41 / 43 | 67 / 60 | 81 / 72 | 88 / 86 | 44 / 21 |
| | `tc02` | 16 / 19 | 33 / 37 | 53 / 43 | 23 / 21 | 2 / 2 |
| Trebuchet | every arm | 5–7 | 6–10 | 6–13 | 6–8 | 5–6 |

The control-minus-charge gap is complete by 5–15 % of a 3M run (150–450k steps) on the UrbanMech (−41 points at
10–17 %), Hunchback (−13) and Preta (−28) and stays to the end (−20 / −17 / −19). The Locust is the slow cell: its
evasion plateau forms at 10–40 % and `tc02` leaves it only at 30–40 % (0.9–1.2M steps).

**Small W − L differences are not readable early.** Δ(W − L) arm − control on the Trebuchet, training games of the
sampling policy at 25–33 % of training / last 10 %, against the final greedy evals and the pooled 5,000-game reading
[C, spread entry]:

| Δ vs `sbrep` | 25–33 % | last 10 % | eval (2 × 1,000) | pooled |
|---|---|---|---|---|
| `nc01` | −2.1 | −3.3 | −1.6 | −3.5 [−5.7, −1.3] |
| `nc02` | −2.4 | −3.8 | −5.1 | −5.7 [−8.0, −3.5] |
| `tc02` | −0.4 | −2.0 | −3.6 | −3.6 [−5.8, −1.4] |
| `sb1202` (seed noise only) | −1.1 | −1.4 | −0.4 | +0.5 [−1.6, +2.7] |

The sign at a third of training was right for `nc01` / `nc02`, near zero for `tc02`, and no size was right; on the
hiding cells the early differences swing by 5–10 points and settle elsewhere (UrbanMech `tc02` +10.9 at 25–33 %, +2.5
final). Across the 57 runs, with each cell's mean removed, training W − L at 25–33 % correlates 0.35 with the final
eval W − L (late training 0.35; early with late 0.60). As expected: hiding is readable early, small win-margin
differences are not.

**Choice: 1M steps.** Twice the step count at which the hiding gap is complete on the three hiding cells, inside
the 50–70 lane-hour budget with four cells, four arms and two seeds. 0.75M would leave less margin for the
Locust and for the fade's cost-free half; 1.5M would cost ~90 lane-h.

**A 1M run is not the first third of a 3M run.** It runs its own learning-rate anneal (to 0 at 1M) and entropy anneal
(0.05 → 0.005 over 1M), so its final policy is more settled than a 3M run's at 1M and less trained than at 3M. The
hiding attractor forms at high learning rate and entropy (the first 150–450k steps, where the 1M schedule is at
0.55–0.85 of its start values against 0.85–0.95 for 3M): expected to form in the control here too. Not measured.

### What the screen can and cannot decide

- **Can:** whether the control still hides on the new Princess and recipe at 1M (s on greedy games); whether each
  charged arm removes it on the UrbanMech and Hunchback; a gross tax (≥ 5 W − L) on the Trebuchet; how much each arm
  charges (`reward/NoContactCostReward`); whether hiding comes back in the fade arm's cost-free half (training draw share
  after 50 %).
- **Cannot:** the Trebuchet tax at the size seen at 3M (−3.5): a two-seed difference has SE ≈ 2.5–3 W − L here
  (training-seed noise ±2.4 on this cell plus ~1.4 per 3,000-game reading); whether a 3M policy keeps what a 1M policy
  shows; whether the fade arm's fight survives a long cost-free stretch (0.5M here at ≤ half the learning rate, 1.5M at
  3M); the Locust's end state (its plateau may outlast 1M).

## Readings (close-out)

Per run, as the 12-09 entry: `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1` (greedy, cap 40) on the
workstation from a clean worktree at the deploy, compiled pathfinder; `standoff_score.py` for s (cap draws with line of
sight in ≤ 20 % of the last 10 rounds) and W / L / D. **W − L for every decision: pooled over the env-seed games and the
two box eval records (3,000 games per run)**, two-seed means. Plus the training draw-share windows and
`reward/NoContactCostReward` from the event files (the scratchpad extractor: raw TFRecord, no CRC, 4 s per run).

## Predictions (committed before any run)

| Quantity | Prediction | Confidence |
|---|---|---|
| `ctl` hides (mean s ≥ 10 %): UrbanMech / Hunchback / Locust | yes / yes / yes | 70 / 60 / 65 % |
| `nc` removes it on every hiding cell (s ≤ 5 % both seeds) | yes | 75 % |
| `grace` removes it | yes | 60 % |
| `fade` removes it at the end of 1M | yes | 45 % |
| any charged arm taxes the Trebuchet by ≥ 5 | yes | 20 % |
| `grace` charges the Trebuchet ≤ half `nc`'s rounds per game | yes | 70 % |
| fade: hiding cells' training draw share rises after 50 % by ≥ 5 points | yes | 40 % |
| branch | arm chosen 60 % (grace 30, nc 15, fade 15) / none 15 % / N 15 % / S 10 % | — |
| wall time within ±15 % of 7.5 h | yes | 60 % |

## Decision rule (committed before any run)

Two-seed means against the same-file `ctl` of the cell; s from the env-seed records; W − L pooled (above).
**Pre-run change after review (2026-12-17, no result read):** step 1's N / S split made exhaustive (N needs s < 5 %
on every D-028 seed, everything else is S) and step 4 ranks on the mean Δ(W − L) of the three deciding cells with
a stated tie rule, instead of the Trebuchet alone (which could pick an arm that turns draws into losses on the
hiding cells).

0. **Validity.** Every run completed (205 updates, 997,120 steps), the deploy commit and the compiled pathfinder in
   every `run.json`, every eval 1,000 episodes with a deploy-zone hash. A failed run is rerun before reading its cell.
1. **Does the control hide?** A cell hides if `ctl` mean s ≥ 10 % with both seeds ≥ 5 % (old Princess, 3M:
   UrbanMech 28–31, Hunchback 27).
   If neither UrbanMech nor Hunchback `ctl` hides, D-028's Hunchback Desert 3M runs (new Princess; reach and kzero,
   two seeds each) are read by the same tool and decide between N and S, which cover every case:
   - **N — no hiding on the new Princess:** every one of those four runs reads s < 5 %. D-030 closes as moot: no
     confirmation run, the keys stay opt-in, the stall price leaves the retrain list; the Trebuchet and Locust readings
     are reported.
   - **S — screen too short (or not shown otherwise):** anything else: one of those runs at s ≥ 5 %, including
     5–10 % or seeds split across the line. The arms' s readings are uninformative; no arm is chosen from this screen;
     next is the two hiding cells × four arms × two seeds at 3M (~65 lane-h) instead of a confirmation.
   - If only one of the two hides, the steps below use that cell alone (stated).
2. **Qualify.** A charged arm qualifies if on every hiding cell it removes the hiding (s ≤ 5 % on both seeds) and is
   not a trade (Δ(W − L) > −5).
3. **Gross tax.** A qualifying arm with Trebuchet Δ(W − L) ≤ −5 is out. (The same guard applies to the Locust if its
   `ctl` does not hide.)
4. **Choice.** Of the arms left, the one with the highest **mean Δ(W − L) over the three deciding cells** (UrbanMech,
   Hunchback, Trebuchet, equal weight; Δ against each cell's `ctl`) goes to a **3M confirmation**. So an arm that
   turns hiding draws into losses on the hiding cells loses rank there even if it spares the Trebuchet.
   **Ties.** Two arms are tied when their mean Δs differ by less than one standard error of that difference: per cell
   and arm the variance of the two-seed mean (between-seed variance / 2 plus the binomial variance of the pooled
   W − L), SE = √(Σ over the three cells of var(arm A) + var(arm B)) / 3. Expected size from the stored runs:
   training-seed spread ±2.4 W − L on the Trebuchet and larger on the hiding cells, so SE ≈ 1.5–2.5 W − L, and the
   arms' differences are likely to be smaller than that: **a tie is the likely outcome**, and then the tie-break
   decides: grace > fade > nc. Reason: the constant charge's 3M tax is already measured (−3.5 on the Trebuchet), so
   confirming `nc` again buys the least new information; grace is the form built to leave short spells out of sight
   uncharged, which is where that tax was suspected to come from; the fade's risk (hiding coming back once the charge
   is gone) is the one a 1M run tests least, so it ranks below grace. Confirmation: the chosen arm and `ctl` on the
   four cells × two seeds at 3M (plus `nc` on the Trebuchet when the chosen arm is not `nc`), read by the 12-09 entry's
   rule with the Trebuchet guard on pooled 5,000-game readings.
5. **No arm.** Nothing left after 2–3 (no arm removes the hiding without a trade, or every one that does taxes the
   Trebuchet by ≥ 5): no no-contact form goes to 3M; the entry says which step failed and per arm why; the next lever
   is the [split discount](../split-discount-design.md) (the user's design) and not more budget.
6. **Always reported:** per run W / L / D, s, never-in-sight share, charged rounds per game; per cell × arm the Δs;
   the Locust per arm; the fade arm's draw share before and after 50 %; `ctl` against D-028's Hunchback Desert at 3M;
   box hours against the estimate; every prediction scored.

## Cost (estimated, not measured on the new recipe)

Box hours per 1M steps = the old-Princess `sb1202` 3M hours / 3 [M, run.json] × 1.25 (new Princess, D-028's factor)
× the known-reply factor (Trebuchet 1.19, Hunchback 1.10 from D-028's table; UrbanMech 1.1 and Locust 1.4 assumed from
the Woodland ratios) × the charged arms' own slowdown (UrbanMech 1.13: `nc01` 320 vs 370 SPS; Locust 1.07: `tc02`):
UrbanMech 1.02 / 1.15 (charged), Hunchback 1.46, Trebuchet 1.70, Locust 2.37 / 2.50, + 3 min start-up per run; evals
3–5 min. Scheduler simulation (8 lanes, file order, evals first into a free lane): **59.6 lane-h, 7.5 h wall**; 68.3
lane-h, 8.6 h if every run is 15 % slower. With `--reply reach` about 15 % less.

## Records (preparation)

- Code (default off): `reward.round_in_contact`, `NoContactCostReward(grace=)`, `CompositeReward.component_scale`,
  `reward.no_contact_fade_scale`; config keys with validation and `LEGACY_DEFAULTS`; `observation.CONTACT_CHANNELS`,
  `contact_channel_base`, `write_contact_plane`; the sim env's counter; `agent.spatial_agent_kwargs`; the trainer's fade;
  the training inspector's channel list. Search clones see the live count: TODO.md T-706.
- Tests written first: `tests/test_no_contact_grace.py` (33).
- Off is bit-identical: `tools/validation/game_hash.py check` IDENTICAL on `tests/data/game_hashes.json` (320 games)
  and `game_hashes_long.json` (88), compiled pathfinder (fingerprint `d7c9b24c4bdd4180`, = D-028's deploy) and pure
  Python.
- Local smoke of every arm (the queue's configs with 3 envs × 64 steps × 2 updates, CPU; one cell per arm: Locust
  `ctl`, Trebuchet `nc`, Hunchback `grace`, UrbanMech `fade`): all completed, `eval.py` and `loss_anatomy.py` +
  `standoff_score.py` ran on the checkpoints.
- `train_queue.py configs/queue_hiding_screen_1217.yaml --parallel 8 --dry-run`: 96 commands (32 training + 64 evals).

## Dispatch (for the director)

1. After D-028 drains (`99ze-known-reply-np.yaml` in `done/`) and its close-out: if its rule fired "breaks", run
   `tools/analysis/hiding_screen_configs.py --reply reach`, the queue test, and commit; otherwise nothing.
2. Review, merge `d030-hiding-screen` into master; unit suite on master.
3. Deploy as D-028 was: `git push box master`, restart the queue daemon, rebuild the compiled pathfinder in the image,
   smoke run; record the head.
4. `scp configs/queue_hiding_screen_1217.yaml box:megamek-gym/runs/queue_inbox/.99zf-hiding-screen.yaml`, then
   `ssh box 'cd megamek-gym/runs/queue_inbox && mv .99zf-hiding-screen.yaml 99zf-hiding-screen.yaml'`.
5. Confirm pickup with `box_watch.py --until-event`; record the launch time and queue dir below.

## Next files (prepared before the results)

Written on branch `d030-next` (from master `e51e6d7`) while the screen ran, with none of its outcomes read (only
the `progress` / timestamp fields of its `run.json` and eval records, for the rates below); the decision rule
above is unchanged. The rule leads to at most one of these files:

| Rule outcome | Queue file (inbox name) | Runs (3M steps, seeds 9405 / 9406, 2 × 1,000 evals chained) | Lane-h | Wall, 8 lanes |
|---|---|---|---|---|
| step 1 **S** | `configs/queue_hiding_next_1217_s3m.yaml` (`99zg-hiding-3m.yaml`) | Hunchback, UrbanMech × `ctl` `nc` `grace` `fade` × 2: 16 + 32 evals | 58.3 (66.9) | 7.3 h (8.4) |
| step 4 chose **grace** | `configs/queue_hiding_next_1217_grace.yaml` (`99zg-hiding-confirm-grace.yaml`) | `ctl`, `grace` on the four cells × 2, plus `nc` on the Trebuchet × 2: 18 + 36 | 94.1 (108.1) | 12.4 h (14.2) |
| step 4 chose **fade** | `configs/queue_hiding_next_1217_fade.yaml` (`99zg-hiding-confirm-fade.yaml`) | `ctl`, `fade` on the four cells × 2, plus `nc` on the Trebuchet × 2: 18 + 36 | 94.1 (108.1) | 12.4 h (14.2) |
| step 4 chose **nc** | `configs/queue_hiding_next_1217_nc.yaml` (`99zg-hiding-confirm-nc.yaml`) | `ctl`, `nc` on the four cells × 2: 16 + 32 | 83.7 (96.2) | 12.0 h (13.8) |
| step 1 **N**, or step 5 (no arm) | none | — | — | — |

In brackets: every run 15 % slower. All four files come from `tools/analysis/hiding_next_configs.py` (`--check`,
`--estimate`), pinned by `tests/test_no_contact_grace.py::test_hiding_next_queue_configs`; one config set
(`configs/hiding_next_1217/<cell>_<arm>_s<seed>.yaml`, 32 files) serves all four.

- **Configs.** Each is the screen's config of its cell and arm with three keys changed: `total_timesteps`
  3,000,000 (616 updates), `seed` 9405 / 9406, `exp_name` `...-kzero-hs3m` (screen: `-hs1217`). Nothing else
  scales: the entropy and learning-rate anneals run over the whole run, and the fade's keys are fractions of
  training, so the 3M `fade` is charged at full weight to 600k steps, faded to 0 at 1.5M and uncharged for the last
  1.5M (the length the screen "cannot" test, above). Reply block: the screen's (`kzero`, read from its queue header).
- **Seeds.** 9401 / 9402 are the screen's and every older Desert run's, 9403 a Locust Desert `b6m` run: the files
  use fresh 9405 / 9406, so a confirmation does not re-test the training draws its arm was chosen on. Run names
  `hs3m-<cell>-<arm>-s5|s6`; run dirs `cnn-mir-<cell>-desert-<arm>-kzero-hs3m__<seed>__<time>`, the pattern the
  screen's event-file extractor reads.
- **Order.** Longest cells first (Locust, Trebuchet, Hunchback, UrbanMech), each control beside its arm.
- **Evals as the rule reads them.** Each run chains `eval.py --deterministic` 2 × 1,000 on eval seeds 1, 2 (as the
  screen). The rest of a reading is close-out work on the workstation: `loss_anatomy.py run --arm base` on env seeds
  1–1,000 (s, W / L / D) for both files, plus 1,001–3,000 for the confirmation's pooled 5,000-game Trebuchet guard
  (12-09 rule), from a clean worktree **at the deploy head** with the compiled pathfinder. The screen's own
  checkpoints are read at `b08f455`, not at the new master: T-880 changes every seeded game.
- **Rates** (`--estimate`; box wall h per 1M steps, start-up included, 8 lanes busy, from the screen's `run.json`
  on `b08f455`): Locust 2.75, Trebuchet 1.72, Hunchback 1.25 (charged arms within 3 % of `ctl` on these three);
  UrbanMech (measured at close-out, all eight runs) `ctl` 1.19, charged arms 1.13–1.19, mean 1.17: the 1.35 first
  assumed here (× 1.13, the old `nc01` / `sb1202` ratio) was 15 % high, so the generator and the table above use 1.17.
  A 3M run: Locust 8.2 h, Trebuchet 5.1, Hunchback 3.7, UrbanMech 3.5 / 3.4; evals 3–9 min. D-028's
  3M Desert runs give the same per-step rate as the screen (Hunchback kzero 1.33 h/M, Trebuchet 1.68). Master's
  speed-up since `b08f455` is on Downtown only (step search in buildings); Desert has no buildings or water. Replace
  the UrbanMech constants with the screen's measured hours before dispatch if they differ by more than 10 %.

**Dispatch** (after the screen's queue drains and its close-out names the branch; nothing to do for N or step 5):

1. Review and merge `d030-next` into master; `tests/test_no_contact_grace.py` on master.
2. **Deploy first**: master has moved since `b08f455` (T-012 round played out after a movement-phase kill; T-880
   start facings and deployment roll as Java; T-772 compiled step search, new pathfinder fingerprint; the pytest
   plugin never collects from `runs/`). With the inbox drained: `git push box master`, then on the box
   `docker compose build queue` (`poetry.lock`, `Dockerfile`, `compose.yaml` unchanged since `b08f455`: expect a
   cache hit; confirm it builds) and `docker compose up -d queue` (or `restart queue`): the container start rebuilds
   the pathfinder (`tools/build_pathfind.py --build-lib /tmp/pathfind`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`).
3. **Verify before dropping the file**, as D-028 and the screen were:
   - the image builds and the daemon is up on the pushed head (`docker compose ps`, its log);
   - the compiled pathfinder loads: the log's fingerprint is the deployed head's (`build_pathfind.fingerprint()`;
     `01c7b9d41b523feb` at `e51e6d7`, was `d7c9b24c4bdd4180`);
   - both game-hash references IDENTICAL in the image, compiled: `docker compose run --rm queue sh -c "python
     tools/build_pathfind.py --build-lib /tmp/pathfind && python tools/validation/game_hash.py check
     tests/data/game_hashes.json --jobs 4 && python tools/validation/game_hash.py check
     tests/data/game_hashes_long.json --jobs 4"` (both recorded after T-880, `352e14c`);
   - a smoke run: `configs/docker_smoke.yaml` through the inbox (dotted name, then rename) completes, its `run.json`
     on the deployed head, clean, `pathfind.form: compiled`.
4. Drop the file: `scp configs/queue_hiding_next_1217_<branch>.yaml
   box:megamek-gym/runs/queue_inbox/.99zg-hiding-<name>.yaml`, then
   `ssh box 'cd megamek-gym/runs/queue_inbox && mv .99zg-hiding-<name>.yaml 99zg-hiding-<name>.yaml'` (the inbox
   names in the table).
5. Confirm pickup with `box_watch.py --until-event`; check the first `run.json`: deployed head, compiled, the new
   fingerprint, `deploy_zones` hash. Record launch time and queue dir in this entry.

**What the sim changes mean for the comparisons.** On Desert two of the changes since `b08f455` reach the games:
T-880 (a deployment initiative roll and Java's start facings: every seeded game differs, 57 % of the gate's env
starts face otherwise) and T-012 (a movement-phase kill plays the round out: one more decision against a dead enemy,
WinLoss one step, one γ = 0.9 factor, later; outcomes almost never change). T-741 and T-772 do not (no buildings;
the compiled search gives the same games). The gate has no Desert cell, so the size of the shift on Desert is
unmeasured. Hence:

- **3M file vs the screen's 1M runs:** different sim, length (own anneals) and seeds. No 3M number (s, W − L, Δ) is
  set against a 1M number as a measured difference; "the confirmation holds" means the chosen arm passes the rule
  against its own 3M `ctl`, never "3M arm − 1M arm".
- **vs D-028's 3M runs (`f75a1c2`):** besides the two changes above, D-028 had constant entropy (no
  `ent_coef_end`), reply planes before T-780 (cluster racks) and before the 18+ hex TMM fix, and seeds 9401 / 9402.
  A different recipe on a different sim: reported beside, never a baseline. The 12-09 runs (old Princess) likewise:
  the −3.5 Trebuchet tax is carried as the precedent only.
- **The same-file control covers every decision the rule takes from a 3M file:** arm and `ctl` share deploy head,
  sim, seeds, length and evals, so Δ(W − L), the s thresholds and the Trebuchet guard are within-file. It does not
  cover: the cross-file comparisons above; whether the screen would have ranked the arms the same on the new sim (an
  arm × facing interaction is possible, unmeasured; the confirmation tests the chosen arm on the new sim directly,
  so its verdict stands on its own, but a different ranking cannot be ruled out); the S file's readings pooled with
  the 1M screen's (they are not: S carries its own `ctl` per cell).

## Confirmation file (written after the 1M screen's decision, before any 3M run)

The rule's literal outcome is **nc** (step 4, the only arm through step 2). `grace` failed step 2 on one seed of one
cell by one game (Hunchback 9401: s 5.1 %, 51 of 1,000 games, limit 5 %) with the larger mean Δ(W − L) on the hiding
cells, and by the tie rule it would have ranked first had it passed. The step-2 limit cannot tell 5.1 % from 5.0 %, so the
director adds `grace` to the `nc` file as a **secondary arm**: `configs/queue_hiding_next_1217_nc_grace.yaml`
(`99zg-hiding-confirm-nc-grace.yaml`), `ctl` / `nc` / `grace` × four cells × seeds 9405 / 9406 at 3M, 24 runs + 48
evals, about 125 lane-h, 17 h wall (the `nc` file alone: 84 lane-h, 12 h). This is a choice made after reading the
screen, not part of the rule. It changes neither the screen's verdict nor how `nc` is judged.

Reading, fixed before the launch:

1. `nc` against `ctl` exactly as step 4 says (the 12-09 rule, the Trebuchet guard on pooled 5,000-game readings).
2. `grace` against `ctl` by the same rule, the same limits, no allowance for the near miss.
3. If both hold, the one with the higher mean Δ(W − L) over UrbanMech, Hunchback and Trebuchet is proposed for the
   recipe; within one standard error (step 4's formula) it is `grace`, as the screen's tie rule ranks them. If one
   holds, that one; if neither, step 5.
4. The 3M runs alone decide; the 1M screen's games are not pooled in.

## Runs

- 2026-12-17 09:30 UTC: master `b08f455` deployed after D-028 drained (no cell "hurts", so the files keep known reply);
  daemon restarted, compiled pathfinder `d7c9b24c4bdd4180`, both game-hash references IDENTICAL in the image; smoke
  `docker-smoke__614731393__20261217_093108` completed on that commit.
- 2026-12-17 09:31 UTC: dispatched as `99zf-hiding-screen.yaml`, queue `runs/queue__20261217_093144`; the eight Locust
  runs first, every `run.json` on `b08f455` (clean), compiled. At update 1: 100-104 SPS, ETA ~2 h 40.
- 2026-12-17 16:57 UTC: the queue drained, 32 runs + 64 evals, all `success` (7.43 h wall).
- 2026-12-17 17:27 UTC: confirmation dispatched as `99zg-hiding-confirm-nc-grace.yaml` ("Confirmation file"), queue
  `runs/queue__20261217_172747`; first eight runs on master `1b7f6a9`, clean, compiled `01c7b9d41b523feb`.
- 2026-12-18 09:40 UTC: the confirmation drained, 24 runs + 48 evals, all `success` (16.2 h wall).

## Results

Readings (measured at close-out): `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1` per run from a clean
detached worktree at `b08f455`, compiled pathfinder `d7c9b24c4bdd4180` (confirmed loaded), then `standoff_score.py`;
pooled W − L = those 1,000 env-seed games plus the two box eval records (2 × 1,000, eval seeds 1 / 2) = 3,000 games per
run. Training draw share and charged rounds from the event files (training, sampling policy). Records:
scratchpad `d030close/rec/`, `final.txt` [M].

**Step 0, validity.** All 32 runs `completed`, 205 updates, 997,120 steps, `b08f455` clean, compiled
`d7c9b24c4bdd4180`; all 64 evals 1,000 episodes, deterministic, eval seeds 1 and 2, deploy-zone hash `ba2eda63870c`,
same commit, compiled. The queue reported no failure (96 of 96 `success`).

**Per run** (seed 9401 / 9402; env seeds 1–1,000: W / L / D %, s %, never in sight %; then pooled 3,000-game W − L):

| Cell | Arm | 9401 W/L/D · s · never | 9402 W/L/D · s · never | pooled W − L 9401 / 9402 |
|---|---|---|---|---|
| UrbanMech | `ctl` | 32.1/9.0/58.9 · 45.7 · 25.0 | 31.0/9.7/59.3 · 51.6 · 23.8 | +24.03 / +22.60 |
| | `nc` | 43.6/23.2/33.2 · 4.0 · 0.0 | 48.2/21.7/30.1 · 2.4 · 0.0 | +23.43 / +27.23 |
| | `grace` | 47.8/17.8/34.4 · 3.1 · 0.0 | 49.3/21.4/29.3 · 3.6 · 0.0 | +29.70 / +28.13 |
| | `fade` | 38.9/9.0/52.1 · 28.9 · 22.4 | 40.0/12.4/47.6 · 24.1 · 18.3 | +29.47 / +28.87 |
| Hunchback | `ctl` | 63.6/19.5/16.9 · 14.1 · 8.2 | 54.7/19.2/26.1 · 23.4 · 17.1 | +42.03 / +35.50 |
| | `nc` | 70.5/24.3/5.2 · 2.1 · 0.0 | 68.4/26.6/5.0 · 1.8 · 0.5 | +44.40 / +40.93 |
| | `grace` | 67.4/24.4/8.2 · **5.1** · 0.0 | 68.6/25.5/5.9 · 2.7 · 0.0 | +43.47 / +40.03 |
| | `fade` | 66.8/22.1/11.1 · 7.3 · 1.1 | 69.3/22.8/7.9 · 3.8 · 0.0 | +44.13 / +41.50 |
| Trebuchet | `ctl` | 85.0/12.6/2.4 · 0.8 · 0 | 85.8/10.8/3.4 · 1.7 · 0 | +70.57 / +72.63 |
| | `nc` | 85.1/12.0/2.9 · 1.2 · 0 | 82.3/14.9/2.8 · 0.7 · 0 | +69.73 / +68.37 |
| | `grace` | 84.4/12.8/2.8 · 1.1 · 0 | 84.6/12.3/3.1 · 1.0 · 0 | +70.87 / +70.03 |
| | `fade` | 83.8/13.0/3.2 · 0.9 · 0 | 85.2/11.9/2.9 · 0.7 · 0 | +70.43 / +71.10 |
| Locust | `ctl` | 64.6/17.5/17.9 · 0.2 · 0 | 63.8/17.2/19.0 · 0.5 · 0 | +47.77 / +48.80 |
| | `nc` | 66.7/21.5/11.8 · 0.1 · 0 | 67.6/20.7/11.7 · 0.2 · 0 | +47.20 / +46.17 |
| | `grace` | 64.1/18.2/17.7 · 0.3 · 0 | 68.5/16.0/15.5 · 0.2 · 0 | +44.70 / +50.30 |
| | `fade` | 67.9/18.0/14.1 · 0.1 · 0 | 68.6/16.4/15.0 · 0.1 · 0 | +50.40 / +53.50 |

**Per cell × arm** (two-seed means; Δ against the cell's `ctl`; sd = √ of the step-4 variance of the two-seed mean):

| Cell | `ctl` s · W − L (sd) | `nc` s · Δ (sd) | `grace` s · Δ (sd) | `fade` s · Δ (sd) |
|---|---|---|---|---|
| UrbanMech | 48.7 · +23.32 (1.07) | 3.2 · +2.02 (2.16) | 3.4 · +5.60 (1.28) | 26.5 · +5.85 (0.89) |
| Hunchback | 18.8 · +38.77 (3.42) | 2.0 · +3.90 (2.07) | 3.9 · +2.98 (2.05) | 5.5 · +4.05 (1.72) |
| Trebuchet | 1.2 · +71.60 (1.34) | 0.9 · −2.55 (1.13) | 1.1 · −1.15 (0.98) | 0.8 · −0.83 (0.93) |
| Locust | 0.3 · +48.28 (1.12) | 0.2 · −1.60 (1.17) | 0.2 · −0.78 (2.97) | 0.1 · +3.67 (1.84) |
| mean Δ, three deciding cells | — | +1.12 | +2.48 | +3.02 |

**The rule, step by step.**

1. Both hiding cells hide: UrbanMech `ctl` s 45.7 / 51.6 (mean 48.7), Hunchback 14.1 / 23.4 (18.8), every seed ≥ 5.
   N / S does not apply; both cells are used below.
2. Qualify (s ≤ 5 % on both seeds of both hiding cells, Δ > −5): **`nc` qualifies** (4.0 / 2.4, 2.1 / 1.8; Δ +2.02,
   +3.90). **`grace` does not**: Hunchback 9401 s 5.1 % (51 of 1,000 games, limit 5 %); its Δs (+5.60, +2.98) would
   have passed. **`fade` does not**: UrbanMech 28.9 / 24.1, Hunchback 9401 7.3.
3. Gross tax: `nc`'s Trebuchet Δ −2.55 > −5, stays. The Locust `ctl` does not hide (s 0.2 / 0.5), so the guard applies
   to it too: `nc` −1.60, stays.
4. Choice: `nc`, the only arm left (no tie test arises). **Branch: step 4 chose nc**, the 3M confirmation
   `configs/queue_hiding_next_1217_nc.yaml`, dispatched with `grace` added as a secondary arm ("Confirmation file").

**Charged rounds per game** (training, sampling policy: −`reward/NoContactCostReward` / 0.1 per episode; mean over the
run / last 10 %; the fade's last 10 % is 0 by construction, its run mean undercounts after 20 %):

| Cell | `nc` | `grace` | `fade` |
|---|---|---|---|
| UrbanMech | 7.03 / 5.06, 7.50 / 4.02 | 5.49 / 2.70, 5.27 / 2.39 | 4.16 / 0, 4.58 / 0 |
| Hunchback | 4.55 / 3.63, 4.31 / 3.30 | 2.56 / 2.00, 2.46 / 1.70 | 2.09 / 0, 1.85 / 0 |
| Trebuchet | 2.36 / 2.15, 2.66 / 2.25 | 0.76 / 0.66, 0.72 / 0.60 | 0.93 / 0, 1.05 / 0 |
| Locust | 3.77 / 2.38, 3.77 / 2.45 | 0.54 / 0.19, 0.61 / 0.23 | 2.06 / 0, 1.95 / 0 |

`grace` charges the Trebuchet 30 % of `nc`'s rounds (0.74 against 2.51 per game) and its tax is about half (−1.15
against −2.55), both inside one sd. Not a graded greedy-game count (the records do not carry the reward's view).

**The fade arm's training draw share** (% of training games drawn, [20 %, 50 %) → [50 %, 100 %], seeds 9401, 9402):
UrbanMech 45.9 → 48.4, 47.3 → 51.5 (`nc` in the same windows 42.1 → 36.7, 43.1 → 34.0; `ctl` 71.4 → 54.7, 65.6 → 54.8);
Hunchback 5.0 → 7.3, 4.7 → 5.9 (`nc` 4.2 → 4.1, 4.1 → 3.8). The UrbanMech's draw share rises while the charge fades
and settles 12–18 points above `nc`'s; its greedy s ends at 24–29 % with 18–22 % of games never in sight: the hiding
comes back once the charge is gone, on the cell that hides most. Up to 20 % of training `fade` and `nc` of the same
seed are the same run (identical charge, same seed): identical charged rounds in that window, as expected.

**`ctl` against D-028's Hunchback Desert at 3M** (carried, [D-028](2026-12-16-known-reply-new-princess.md), `f75a1c2`,
constant entropy, older sim): kzero s 6.5 / 9.0 %, env-seed W − L +48.4 / +44.2; this screen's 1M `ctl` s 14.1 / 23.4,
+44.1 / +35.5. A different length, recipe and sim: reported beside, not a difference.

**Box time.** Queue 09:31:44 → 16:57:23 UTC: **7.43 h wall** (estimate 7.5 h); **59.2 lane-h** (55.1 training + 4.2
evals; estimate 59.6). Per 1M steps (run.json created → ended, per 997,120 steps): Locust 2.72–2.78, Trebuchet
1.60–1.76, Hunchback 1.21–1.27, UrbanMech `ctl` 1.19 / 1.19 (estimated here 1.02), charged 1.13–1.19 (mean 1.17; estimated here 1.15, in the next
files' generator 1.35, which now uses 1.17). The charged arms are no slower on this recipe (SPS
232–244 against `ctl` 232). Evals: Locust 7.7–10 min, the others 1.3–4.9.

**Predictions, scored.**

| Quantity | Predicted | Outcome |
|---|---|---|
| `ctl` hides: UrbanMech / Hunchback / Locust | yes / yes / yes | yes / yes / **no** (Locust s 0.2 / 0.5; its draws are in sight) |
| `nc` removes it on every hiding cell | yes, 75 % | yes |
| `grace` removes it | yes, 60 % | no by the limit (5.1 % on one seed; 2.7–3.6 on the other three) |
| `fade` removes it at the end of 1M | yes, 45 % | no (UrbanMech 26.5) |
| any charged arm taxes the Trebuchet by ≥ 5 | yes, 20 % | no (worst −2.55) |
| `grace` charges the Trebuchet ≤ half `nc`'s rounds | yes, 70 % | yes (30 %) |
| fade: training draw share rises after 50 % by ≥ 5 points | yes, 40 % | no on its own windows (+1.2 to +4.2); +12 to +18 against `nc` on the UrbanMech |
| branch | arm chosen 60 % (grace 30, nc 15, fade 15) | arm chosen: nc, the one rated least likely of the three |
| wall time within ±15 % of 7.5 h | yes, 60 % | yes (7.43 h) |

- *Carried from [D-028](2026-12-16-known-reply-new-princess.md) (not this screen's runs):* Hunchback Desert 3M, new Princess, this entry's reading (`loss_anatomy.py run --arm base`, env seeds 1–1,000, `standoff_score.py`) at `f75a1c2`: s reach 4.1 / 3.7 %, kzero 6.5 / 9.0 % (seeds 9401 / 9402); W − L +41.6 / +41.4, +48.4 / +44.2.

## UrbanMech in-sight draws (nc)

Diagnostic added 2026-12-17 after the close-out (no training): what the UrbanMech `nc` cap draws are (30–33 % of
games, s 2–4 %). Data: the eight UrbanMech env-seed records of this screen (1,000 games each, `b08f455`); scratchpad
scripts that read only the records. **Replays:** 58 cap draws (29 per `nc` seed, every class below) replayed with
`loss_anatomy.py run --seed-list` in a clean worktree at `b08f455` (compiled pathfinder): all 58 byte-identical to
their records. Whole games read: 16 of class A, 23 of B / C / D, 6 hidden (both seeds).

**Classification (written before any count).** A cap draw (40 rounds) is read over rounds 31–40 (`loss_anatomy`
`CAP_WINDOW`); a side's usable weapons are its `ok` list at the end of the previous round (not destroyed, not dry).
In order: **H** hidden: line of sight either way in ≤ 20 % of the window (= s); **A** fight: any weapon or physical
damage in the window (= `cap_class` S-fight), A′ if either AC/10 is still usable at round 30; then, no damage in the
window: **C** the RL unit has no usable weapon at round 30; **B** the RL unit has one and the opponent has a
destroyed leg, is prone or unconscious at round 30; **D** the rest (B + C + D = `cap_class` S-idle). The first
split (in reach / out of reach) was replaced by B / C / D after the counts, as it mixed these cases.

**Measured** (% of cap draws, seeds 9401 / 9402; in brackets % of games):

| Arm | cap draws | A fight | A′ | B crippled enemy | C RL disarmed | D other | H hidden |
|---|---|---|---|---|---|---|---|
| `nc` | 32.7 / 29.6 | 60.9 / 53.4 (19.9 / 15.8) | 1.2 / 0.3 | 7.0 / 15.9 (2.3 / 4.7) | 15.0 / 17.6 (4.9 / 5.2) | 3.7 / 4.7 | 12.2 / 8.1 (4.0 / 2.4) |
| `grace` | 33.3 / 29.1 | 44.4 / 56.0 (14.8 / 16.3) | 5.1 / 0.3 | 16.2 / 13.4 (5.4 / 3.9) | 19.5 / 12.0 (6.5 / 3.5) | 5.4 / 5.8 | 9.3 / 12.4 |
| `ctl` | 58.1 / 59.1 | 2.8 / 1.5 (1.6 / 0.9) | 0 / 0.3 | 7.4 / 4.4 (4.3 / 2.6) | 8.6 / 4.2 (5.0 / 2.5) | 2.6 / 2.2 | 78.7 / 87.3 (45.7 / 51.6) |

- Ammunition: in 92 / 90 % of `nc` cap draws both AC/10s are dry or destroyed by round 39 (`grace` 91 / 89, `ctl`
  52 / 39); median round both are gone 13–15. Each side fires 9–10 of its 10 rounds (RL TN mean 7.5 / 7.3 at a
  median 10 hexes, Princess 8.1 / 8.2); decided games end at a median round 12–13, before the bins run dry.
- Of the `nc` games that outlive both bins (49 / 43 % of all games) 61 / 61 % reach the cap, 25 / 26 % are won,
  14 / 13 % lost (`ctl`: 34 / 25 % of games, 89 / 93 % reach the cap).
- Class A is a Small Laser exchange (3 damage, range 3) at distance 2 in 52 / 60 % of window rounds, 3 in 30 / 26,
  adjacent 4 / 4: weapon damage per round RL 0.75 / 0.59, Princess 0.31 / 0.41 plus kicks 0.12 / 0.14; Princess has
  a median 92 / 94 of 147 hit points left at the cap. A′ (an AC/10 still loaded) is ≤ 1.2 % of `nc` cap draws.
- B: the RL unit (Small Laser only) stands still the whole window in 21 of 23 / 46 of 47 games, 4–12 hexes from a
  one-legged or prone Princess. C: the RL unit has nothing usable; Princess holds what she has: probed (replay,
  `firing.best_firing_plan`), she spots instead of firing whenever the plan's expected damage is < 1.0 (Small Laser at
  TN ≥ 9: seed 65 of 9401; AC/10 with two rounds left at TN 11: seed 82 of 9402), or, prone without a leg, has no shot.
- `cap_class` in % of games, `nc` S-fight 20.3 / 15.9, S-idle 8.4 / 11.3; `grace` 16.5 / 16.4, 13.7 / 9.1; `ctl` 1.6 /
  1.1, 10.8 / 6.4; Hunchback and Trebuchet S-idle ≤ 0.1 in every arm.

**Interpretation.** The remaining `nc` draws are not a stand of the hiding kind: s counts all the out-of-sight
ones, and the in-sight idle share (S-idle) is about `ctl`'s (two-seed means 9.9 against 8.6). They are
ammunition-limited: an UrbanMech carries 10 AC/10 rounds and, once both are spent, one Small Laser cannot kill 147
hit points in the 25 rounds left (A), or one side has nothing left (C), or the RL unit stays put out of Small Laser
range from a crippled enemy (B; plausibly because nothing tells it its AC/10 is empty, D-010). The charge
converted the hiding into fights that run dry. What would decide them is damage after the bins are empty: melee
(the agent never kicks; in A it keeps distance 2, outside Princess's kick) for A and C, the ammunition input for B.

**For the 3M reading (fixed before those results).** Supplement s, do not replace it. Per UrbanMech and Hunchback
run, from the same env-seed records, report `loss_anatomy.cap_class` S-fight and S-idle in % of games, two-seed
means beside the same-file `ctl`. "Hiding removed" stays the confirmation file's s rule. An arm that passes it is read
as "hiding solved, remaining draws ammunition-limited" if its S-idle exceeds the same-file `ctl`'s by ≤ 5 points;
above + 5 it is reported as having replaced the hiding with an in-sight stand (not solved), whatever s. The draw
share itself is not read as hiding: on the UrbanMech about 16–20 % of games are S-fight draws (screen, `nc`).

### Would closing for a kick finish them?

Measured 2026-12-17 [M]: `disarmed_standoff.py run` at `b08f455`, the two `nc` checkpoints (9401 / 9402), env seeds 1-1,000,
cap 40; `base` reproduces the records' W / L / D exactly. Princess's own kick / punch rule for the RL unit (`rlphys`)
changes nothing: draws 33.2 → 32.9 and 30.1 → 30.2 %, W − L +0.1 / +0.7. The scripted close-and-kick (`close`: once neither
side can shoot the other and nothing was dealt the round before) takes draws to 24.9 / 22.2 %; of the ended draws
55 / 69 become wins and 55 / 40 losses, W − L −0.9 / +2.5 (net of every game). So a kick ends about a quarter of these
draws as a roughly even fight: melee is worth little here unless movement trains with it. The script does not trigger
in the Small Laser fights (class A), so it says nothing about them. Records: `runs/analysis_records/d030-close/`.

## 3M confirmation: results

Queue `runs/queue__20261217_172747` drained 2026-12-18 09:40 UTC: 24 runs + 48 evals, all `success`. Readings
(measured at close-out, 2026-12-18): `loss_anatomy.py run --arm base --num-games 1000` per run from a clean detached
worktree at the deploy `1b7f6a9`, compiled pathfinder `01c7b9d41b523feb` (confirmed loaded), then `standoff_score.py`
and `loss_anatomy.cap_class`. Pooled W − L: env seeds 1–1,000 plus the two box eval records = 3,000 games per run
(UrbanMech, Hunchback); Trebuchet and Locust also env seeds 1,001–3,000 = 5,000. Draw classes and ammunition: the
"UrbanMech in-sight draws" classifier on the env-seed records. Training draw share and charged rounds from the event
files. Records: `runs/analysis_records/d030-3m/` (gzipped records, `final.txt`, `ammo.txt`, `tbwin.txt`, scripts) [M].

**Validity (step 0).** All 24 runs `completed`, 616 updates, 2,996,224 steps, `1b7f6a9` clean, compiled
`01c7b9d41b523feb`; all 48 evals 1,000 episodes, deterministic, eval seeds 1 and 2, update 616, deploy-zone hash
`ba2eda63870c`, same commit. 48 of 48 workstation readings exit 0.

**Per run** (seed 9405 / 9406; env seeds 1–1,000: W/L/D %, s % (P + E), S-fight / S-idle % of games; then pooled W − L):

| Cell | Arm | 9405 W/L/D · s · S-fight/S-idle | 9406 W/L/D · s · S-fight/S-idle | pooled W − L 9405 / 9406 |
|---|---|---|---|---|
| UrbanMech | `ctl` | 50.3/18.4/31.3 · 22.2 · 4.8/3.3 | 52.8/19.3/27.9 · 15.5 · 7.7/3.5 | +33.70 / +33.23 |
| | `nc` | 53.1/20.3/26.6 · 2.1 · 15.7/8.0 | 55.6/22.1/22.3 · 3.1 · 13.0/5.7 | +32.30 / +35.07 |
| | `grace` | 54.1/21.8/24.1 · 2.1 · 12.6/7.9 | 55.6/19.2/25.2 · 3.0 · 11.0/10.0 | +32.67 / +36.97 |
| Hunchback | `ctl` | 69.4/21.5/9.1 · 5.9 · 0.3/0.0 | 68.9/20.1/11.0 · 8.4 · 0.3/0.0 | +48.03 / +46.53 |
| | `nc` | 69.4/22.3/8.3 · 6.2 · 0.2/0.1 | 70.2/21.1/8.7 · 6.3 · 0.6/0.0 | +44.77 / +46.57 |
| | `grace` | 70.1/24.5/5.4 · 3.7 · 0.2/0.0 | 70.9/19.8/9.3 · 6.4 · 0.9/0.0 | +47.67 / +48.63 |
| Trebuchet | `ctl` | 86.1/10.4/3.5 · 1.3 · 0/0 | 86.6/9.5/3.9 · 1.4 · 0/0.1 | +73.88 / +72.86 (5,000) |
| | `nc` | 86.8/9.6/3.6 · 1.1 · 0/0.1 | 84.8/11.2/4.0 · 1.3 · 0.1/0 | +75.80 / +71.60 |
| | `grace` | 86.5/10.8/2.7 · 1.0 · 0/0.2 | 86.0/10.5/3.5 · 1.2 · 0/0 | +71.84 / +72.98 |
| Locust | `ctl` | 78.7/16.8/4.5 · 0.2 · 3.8/0.2 | 80.2/15.7/4.1 · 0.0 · 3.8/0 | +60.88 / +64.58 (5,000) |
| | `nc` | 78.7/18.0/3.3 · 0.0 · 2.9/0.1 | 78.2/19.0/2.8 · 0.0 · 2.3/0.3 | +60.04 / +60.26 |
| | `grace` | 81.9/14.3/3.8 · 0.0 · 3.3/0.1 | 78.8/16.7/4.5 · 0.2 · 3.4/0.5 | +64.28 / +63.24 |

Never in sight: 0.0 % in every run but UrbanMech `ctl` 9406 (0.6).

**Per cell × arm** (two-seed means; Δ against the same-file `ctl`; sd = √ of step 4's variance of the two-seed mean):

| Cell | `ctl` s · W − L (sd) | `nc` s · Δ (sd) · S-idle Δ | `grace` s · Δ (sd) · S-idle Δ |
|---|---|---|---|
| UrbanMech | 18.9 · +33.47 (1.02) | 2.6 · +0.22 (1.73) · +3.4 | 2.5 · +1.35 (2.38) · **+5.5** |
| Hunchback | **7.2** · +47.28 (1.31) | 6.2 · −1.62 (1.41) · +0.1 | 5.1 · +0.87 (1.18) · 0.0 |
| Trebuchet (5,000) | 1.4 · +73.37 (0.83) | 1.2 · +0.33 (2.20) | 1.1 · −0.96 (0.87) |
| Locust (5,000) | 0.1 · +62.73 (2.00) | 0.0 · −2.58 (0.79) | 0.1 · +1.03 (0.91) |
| mean Δ, UrbanMech / Hunchback / Trebuchet | — | −0.36 | +0.42 (grace − nc +0.78, SE 1.40) |

Env-seed games only (1,000 a run), Δ W − L: UrbanMech +0.45 / +1.65, Hunchback −0.25 / 0.00, Trebuchet −1.00 / −0.80,
Locust −3.25 / +1.65 (`nc` / `grace`). Locust at 3,000 pooled games (the hiding cells' reading): `nc` −2.03.

**The reading ("Confirmation file"), step by step.**

1. `nc` by the 12-09 rule: UrbanMech **solved** (s 2.1 / 3.1, Δ +0.22 ≥ −2.5; not "well", < +5); Hunchback **not
   solved**: s 6.2 / 6.3 > 5 on both seeds, and not partial (mean 6.2 against the control's 7.2, half would be 3.6):
   "no effect". The Trebuchet guard passes (+0.33 ≥ −2.5, pooled 5,000). An arm that does not solve both standoff
   cells is the 12-09 rule's branch 4: **`nc` does not hold.**
2. `grace` by the same rule: UrbanMech solved by s (2.1 / 3.0, Δ +1.35), but its S-idle exceeds the control's by 5.5
   points (> 5: the "UrbanMech in-sight draws" supplement reports it as an in-sight stand, not solved, whatever s);
   Hunchback not solved (s 3.7 / **6.4**, mean 5.1: no effect). Trebuchet guard passes (−0.96). **`grace` does not hold.**
3. Neither holds: **step 5 fired** (as the rule is written).
4. The 1M screen is not pooled in.

**Why step 5 does not mean what step 5 says.** Step 5 reads "no arm removes the hiding without a trade". Here the
cell that fails it is the Hunchback, and its own 3M control **does not hide** by the screen's step 1 line (s 5.9 / 8.4,
mean 7.2 < 10; P 1.4 / 1.6, the rest evasion E; never in sight 0 %): both arms sit at the control's level (6.2, 5.1)
and nothing is there to remove. The rule did not foresee a hiding cell's control falling below the line at 3M
(the confirmation's reading named no step-1 gate; the screen's had one), so the step-5 outcome is an artefact of a
premise that failed, not evidence against the charge. **Verdict: inconclusive.** Read the other way the rule could
have been written (the screen's step-1 gate carried over: the Hunchback drops out, the UrbanMech alone decides),
`nc` holds (solved, S-idle +3.4 ≤ 5, Trebuchet +0.33; the Hunchback as a guard cell −1.62) and `grace` fails only
the S-idle supplement; if that supplement were report-only, both hold, tie (+0.78 < SE 1.40) and the tie rule
gives `grace`. Three readings, three answers (none / `nc` / `grace`): not decidable from this file without choosing
a rule after the results, which this entry does not do.

**Not in the rule, reported.** The Locust (control does not hide, s 0.1) under `nc`: Δ −2.58 on 5,000 games
(−2.03 on 3,000, −3.25 on the env-seed games), 0.08 past a −2.5 control guard had one applied to it; the
confirmation file names only the Trebuchet guard, and the screen's Locust guard (−5) passes. `grace` +1.03.

**The UrbanMech's remaining draws** (% of cap draws, seeds 9405 / 9406; classes as "UrbanMech in-sight draws"):

| Arm | cap draws (% of games) | both AC/10 gone by r39 | A fight | A′ | B | C RL disarmed | D | H hidden |
|---|---|---|---|---|---|---|---|---|
| `ctl` | 30.3 / 26.7 | 30 / 37 | 10.6 / 13.1 | 5.3 / 15.7 | 4.0 / 4.1 | 5.6 / 8.2 | 1.3 / 0.7 | 73.3 / 58.1 |
| `nc` | 25.8 / 21.8 | 93 / 91 | 60.1 / 57.8 | 0.8 / 1.8 | 4.3 / 5.5 | 21.7 / 17.4 | 5.0 / 3.2 | 8.1 / 14.2 |
| `grace` | 22.6 / 24.0 | 92 / 90 | 53.1 / 41.2 | 2.7 / 4.6 | 8.4 / 6.7 | 22.1 / 33.3 | 4.4 / 1.7 | 9.3 / 12.5 |

As at 1M, the charged arms' draws are ammunition-limited: both AC/10s spent in 90–93 % of their cap draws (control
30–37 %). `grace`'s extra S-idle is mostly class C, the RL unit with no usable weapon left (33 % of 9406's cap
draws, 8 % of games), not a stand out of reach of a live gun; the supplement's +5 line counts it all the same.

**Charged rounds per game** (training, sampling policy, run mean / last 10 %, seeds 9405, 9406): UrbanMech `nc`
5.46 / 4.00, 6.38 / 5.08; `grace` 3.67 / 2.06, 3.53 / 2.26. Hunchback `nc` 4.47 / 3.77, 4.75 / 4.19; `grace` 2.19 /
1.70, 2.37 / 2.11. Trebuchet `nc` 2.25 / 1.99, 2.29 / 2.04; `grace` 0.62 / 0.47, 0.61 / 0.55. Locust `nc` 2.83 / 2.15,
3.00 / 1.99; `grace` 0.36 / 0.18, 0.27 / 0.06. `grace` charges the Trebuchet 27 % of `nc`'s rounds; neither taxes it.

**Training draw share** (5–10 % of training → last 10 %): UrbanMech `ctl` 74.2 / 78.0 → 32.2 / 30.7, `nc` 42.2 /
42.9 → 27.6 / 23.0, `grace` 42.0 / 41.2 → 22.9 / 24.7; Hunchback `ctl` 31.5 / 26.7 → 7.7 / 9.0, `nc` and `grace`
5–8 throughout. The controls hide early and train part of it away by 3M on this recipe; the charges prevent it
from forming. Beside the 1M screen (different sim, seeds and length: not a measured difference) the 3M controls
hide far less (UrbanMech s 18.9 against 48.7, Hunchback 7.2 against 18.8).

**Box time.** 17:27:48 → 09:40:39 UTC: **16.2 h wall** (estimate ~17 h); **123.1 lane-h of training** (evals not
summed; estimate ~125 with evals). Per 1M steps: Locust 2.58–2.65, Trebuchet `ctl` 2.09 / 2.25 (first in the queue,
eight lanes busy), charged 1.56–1.66, Hunchback 1.17–1.40, UrbanMech 1.07–1.20.

**The case for each option** (for the user; whether a charge joins the recipe is the user's decision):

- *Neither (keep today's recipe):* at 3M the control hides on the UrbanMech only (s 18.9, 29.6 % draws) and barely
  on the Hunchback (7.2); W − L is the same as either arm on every deciding cell (all |Δ| ≤ 1.6, within 1–2 sd).
- *`nc` 0.1:* ends the UrbanMech hiding (s 2.6), turns its draws into wins and losses about evenly (W +2.9, L +2.3);
  no measured tax on the Trebuchet at 5,000 games (+0.33), unlike the −3.5 on the old recipe; the Locust −2.58
  (1.2 SE of the difference with its control); its draws left are ammunition-limited (91–93 % both AC/10s spent).
- *`grace` 2:* the same on the UrbanMech (s 2.5, W − L +1.35) with about half `nc`'s charged rounds there (last 10 %),
  a quarter on the Trebuchet (W − L −0.96) and a tenth on the Locust (+1.03); more of its UrbanMech draws are the disarmed-idle class C (S-idle
  +5.5 over control, past the supplement's line); needs the contact-counter input plane (one more channel).

## Conclusion

On the new recipe and Princess the hiding is still there at 1M (UrbanMech s 49 %, Hunchback 19 %; the Locust no
longer stalls out of sight), and the constant charge (`no_contact_cost` 0.1) still removes it: s ≤ 4 % on all four
hiding-cell seeds, W − L +2.0 / +3.9 there and −2.6 on the Trebuchet, which is inside one two-seed sd and smaller
than the −3.5 measured at 3M on the old recipe (not a measured difference: other length, recipe and Princess). By
the pre-registered rule it is the screen's choice. The grace period did as well on every number but one: Hunchback
9401 at 5.1 %, one game over the limit, with the largest UrbanMech gain (+5.6) and half the Trebuchet charge; the rule
cannot tell 5.1 from 5.0, so the confirmation carries it as a declared secondary arm, read by the same rule without
allowance. The fade is out: on the UrbanMech the hiding returns once the charge is gone (s 24–29 %, draw share 12–18
points above `nc`'s after half-way), so a charge has to stay on to hold the fight on this cell, at least at this
length. What the screen does not settle: whether the Trebuchet's −2.6 is a tax (inside the noise; the 3M file's
pooled 5,000-game guard decides it), and what the UrbanMech's remaining 30 % draws under `nc` are (in sight by the s
definition, never-in-sight 0 %: not the stand).

**At 3M** (2026-12-18) both charges end the UrbanMech stand (s 18.9 → 2.6 / 2.5) at no measured cost anywhere: W − L
within 1.6 of the control on every deciding cell, the Trebuchet +0.33 / −0.96 on 5,000 games (the old recipe's −3.5
tax is not there). But the Hunchback's 3M control no longer hides (s 7.2), the rule still required s ≤ 5 there, and
both arms miss it at the control's own level (6.2 / 5.1): step 5 as written, read here as inconclusive, since the
failing premise is the control's, not the arms'. The choice between keeping the recipe, `nc` and `grace` is the
user's, on one hiding cell's evidence.

## Next steps

- **Done:** the 3M confirmation ("3M confirmation: results"): inconclusive; D-030 closed. Whether `nc` or `grace` joins
  the retrain recipe goes to the user with the case for each option listed there.
- D-034, done ([Preta Desert hiding check](2026-12-18-preta-desert-hiding-check.md), workstation): with the known-reply
  block the Preta does not hide (frozen 3M `kzero` s 4.0 % on today's sim, reach 18.8 %), so it cannot break the tie;
  no file prepared. The UrbanMech Desert stays the only hiding cell (D-035).
- Proposed engineering line: `standoff_score.py` (or `loss_anatomy.py`) has no count of charged rounds in greedy
  games: rule step 6's "charged rounds per game" is read from the training log of the sampling policy; recording
  `no_contact_rounds` per game would grade it on the eval games (T-1040).
- Done: the UrbanMech's in-sight draws under `nc` are ammunition-limited, not a stand ("UrbanMech in-sight draws
  (nc)"); the 3M reading adds S-fight / S-idle beside s as fixed there.
