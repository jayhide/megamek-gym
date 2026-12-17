# Hiding screen: which no-contact charge stops Desert hiding on the new recipe without a fighting tax?

> **Bottom line** — *Hiding screen: no-contact charge variants (D-030)* · kind `experiment` · verdict `in-progress`
> **Q:** On the new recipe and Princess, does a constant, grace-period or faded no-contact charge stop Desert hiding in 1M-step runs without a W − L tax?
> **A:** Running.

Date: 2026-12-17 · Status: prepared, not dispatched (branch `d030-hiding-screen`; dispatch after D-028 drains)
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

## Runs

- 2026-12-17 09:30 UTC: master `b08f455` deployed after D-028 drained (no cell "hurts", so the files keep known reply);
  daemon restarted, compiled pathfinder `d7c9b24c4bdd4180`, both game-hash references IDENTICAL in the image; smoke
  `docker-smoke__614731393__20261217_093108` completed on that commit.
- 2026-12-17 09:31 UTC: dispatched as `99zf-hiding-screen.yaml`, queue `runs/queue__20261217_093144`; the eight Locust
  runs first, every `run.json` on `b08f455` (clean), compiled. At update 1: 100-104 SPS, ETA ~2 h 40.

## Results

- *Carried from [D-028](2026-12-16-known-reply-new-princess.md) (not this screen's runs):* Hunchback Desert 3M, new Princess, this entry's reading (`loss_anatomy.py run --arm base`, env seeds 1–1,000, `standoff_score.py`) at `f75a1c2`: s reach 4.1 / 3.7 %, kzero 6.5 / 9.0 % (seeds 9401 / 9402); W − L +41.6 / +41.4, +48.4 / +44.2.

## Conclusion

## Next steps
