# Backlog archive (frozen 2026-12-14)

The open rows of the former `BACKLOG.md` in full, as they stood when it was split into [../TODO.md](../TODO.md) and [DIRECTIONS.md](DIRECTIONS.md). **Frozen: never edit or add.** `TODO.md` / `DIRECTIONS.md` lines link here (`B-n`) for the rationale that had no other home. Closed rows are not here: their results are in the linked experiment entries (the whole file is in git history before this commit).

<a id="b-2"></a>
## B-2: Ablate static terrain channels (0–6, 29) with wrapper off

**Status at freeze:** proposed

The wrapper's reproducible +2.8 on desert comes while it *erases* static channels; elevation rescaling didn't capture it, so suppression (or amplified non-elevation dynamics) is the live mechanism. Static channels may be noise the conv must learn to ignore — per-dest dynamic channels already encode terrain consequences.

**Result so far:** Test on desert/expected (expect ≈68 if suppression is the mechanism) AND a Woodland matchup (guard against regression where woods cover matters).

<a id="b-5"></a>
## B-5: Augment / adjust the 121 base critic features via return-regression probe

**Status at freeze:** proposed (low expected value)

Probe can rank candidate features cheaply (~10 s per fit on 100k samples, env-held-out split).

**Result so far:** Ceiling is tight: no current-state feature can recover the ~13 R² points lost to one round of dice/opponent randomness. Expect ≤1–2 points per feature. Return regression tests critic features only; actor features need a state+action probe against advantages.

**File:** [2026-09-01-critic-head-probe.md](2026-09-01-critic-head-probe.md)

<a id="b-14"></a>
## B-14: Stalemate breaker for greedy eval

**Status at freeze:** proposed

Deterministic no-LOS standoff on desert hill (7,2): greedy agent and Princess both stand still to truncation (1/100 greedy games; oracle wins 32/32 by stepping down). Invisible under sampling. Options: per-round time cost, or an eval-time tie-break after N motionless rounds. Worth ~1 pt; mainly removes an eval artifact.

**File:** [2026-09-03-search-oracle.md](2026-09-03-search-oracle.md)

<a id="b-21"></a>
## B-21: Predicted-reply channels (aux head → consequence features)

**Status at freeze:** **bar met — default candidate** (2026-11-11)

The reply oracle's value on Preta vs Hunchback is the *consequence* of the opponent's reply at each candidate destination (post-reply distance, LOS, expected exchange — the four `princess_reply_channels` planes), and the aux head shows a learned predictor of the reply hex itself is accurate (0.70 top-1) but useless as an encoder-shaping term. Close the step: run `EnemyHexHead` at observation time (pre-trained from reach-on experience, or jointly at coef 0.1, which is harmless) and derive the same four planes from the predicted hex (argmax, or expectation over the masked distribution) — opponent-agnostic, works in self-play, the policy receives the oracle's kind of feature from a learned source. Prerequisite: the valid-only cost fix for the head (1.30× → ≤ 1.05×). Judged on Preta vs Hunchback against 42.7 (reach) and 54.8 (oracle).

**Result so far:** Implemented as `predicted_reply_channels: <checkpoint>` (`megamek_gym/sim/pred_reply.py`): frozen `EnemyHexHead` from the coef-0.5 seed-9503 aux run (top-1 0.74), argmax hex per destination, oracle planes from `reply_from_ghosts`; valid-only aux cost fix done. Pred 50.0 ± 1.2 greedy vs reach-on 42.7 ± 1.4 vs reach + oracle-reply ceiling 56.1 ± 1.2 on the same 40-channel layout: 54 % of the oracle's gain, every pred seed above every reach seed, the oracle's W/L/D signature (draws → wins) about halfway. Online predictor accuracy 0.70–0.71 vs 0.74 at its source, so the gap is the wrong 30 % of hexes, not state drift. 1.35× per step (oracle 1.85×). Whether it becomes the checked-in default is the user's call (the flag is a checkpoint path; retrain per opponent / pairing). Follow-ups: the two rows below.

**File:** [2026-11-11-predicted-reply-channels.md](2026-11-11-predicted-reply-channels.md)

<a id="b-28"></a>
## B-28: Predictor data scaling (offline)

**Status at freeze:** proposed (2026-11-21)

The fine-tuned predictor was still gaining ~0.02 top-1 per 42k decisions at 126k (0.807 greedy); the linear dose-response says +1.5 win points needs ≈ 0.87. Extend the learning curve to ≈ 500k decisions on the workstation (`enemy_head_ceiling.py collect` / `fit --fractions`), no policy training. Predicted: flattens near 0.83–0.84, row stays closed. Low priority: only if +1.5 on Preta vs Hunchback becomes worth chasing.

**File:** [2026-11-20-predictor-accuracy.md](2026-11-20-predictor-accuracy.md)

<a id="b-37"></a>
## B-37: What decides the pool's Downtown standoff (seed, training deployment, Downtown steps)

**Status at freeze:** deferred (2026-11-20, with the pooled column)

Pool-vs-budget entry: the 6M Trebuchet pool seed 9402 (old cover reward, trained on the connected deployment) scores 69.2 on Downtown with 1.3 % draws; seed 9401 (trained with the sealed starts) 48.9 / 26.3 %; the 3M pool with `cover_requires_los` 45.4 / 54.1 with 17–26 % draws. Per-board curves (read 2026-11-20): seed 9402's Downtown envs draw 11–13 points less from the first 0.6M on — the size of the sealed-start floor — which points at the training deployment, not a late bifurcation. Cheapest next, no training: `mirror_draw_diagnosis.py` on both 6M checkpoints (where seed 9401's greedy draws happen). Then, only if still open, one 6M seed-9401 rerun on the current code (same seed ⇒ deployment; still drawing ⇒ seed). Decides whether a pooled column can trust its Downtown cell on one seed.

**File:** [2026-11-18-pool-vs-budget.md](2026-11-18-pool-vs-budget.md)

<a id="b-39"></a>
## B-39: `board_pool` as a BASELINES column

**Status at freeze:** deferred (user, 2026-11-20)

6M pool replicated on two seeds for Trebuchet and Locust and is within 1–4 points of 6M specialists on their own boards with a quarter of the per-board steps; level with the 3M specialists' four-board mean (above on two of four runs, below on two; the seed spread is the Downtown cell). Six units over the four 16×17 boards under the current default recipe, evaluated on five; ~6 lanes × 14–19 h at 6M. Predicted: open-board cells within 3 of the specialists; Downtown and the Hunchback are the cells at risk. **User decision** (budget; whether `board_pool` becomes the standard recipe).

**Result so far:** `board_pool` stays opt-in; no pooled column until specialist performance is saturated, firing control included. Reopen from the 6M numbers in the entry.

**File:** [2026-11-18-pool-vs-budget.md](2026-11-18-pool-vs-budget.md)

<a id="b-56"></a>
## B-56: Sim rules: piloting-roll target numbers are never compared with Java's

**Status at freeze:** proposed (2026-11-25)

`Game._roll_psr` (20+ damage, kicks, crit-triggered rolls, the stand-up after a mid-move fall) adds +1 per gyro hit and +2 per hip; Java's base roll (`BipedMek.addEntityBonuses`, source) adds +3 for a gyro hit, +2 per hip, +1 per other leg actuator and +5 for a destroyed leg. `validate_psrs_trace` checks Java's records against themselves, not the sim's TN against Java's `target_number`. The get-up roll uses the full formula (`Game.piloting_target`). Blocked on a test hook: `inject_state` gyro / actuator hits do not change Java's TN (the injection marks slots destroyed, the roll counts slots hit — seen 2026-11-25). Fix the injection, then one damaged-unit trace and an exact TN comparison for every trigger. Workstation, 2 h. Affects damaged units of every type.

**File:** [2026-11-25-get-up-roll.md](2026-11-25-get-up-roll.md)

<a id="b-60"></a>
## B-60: Validation: the crit-state validator checks bookkeeping only

**Status at freeze:** proposed (2026-11-25)

`tests/sim_validation/test_crit_state.py` applies Java's crits to a sim unit and compares the resulting slot state; it does not test the sim's own crit selection (uniform over the pool) or crit count (the 2d6 determination table), and `TestCaseUnitDoesNotEject` / `TestLocationLoss` assert Java-side facts with the sim side covered by unit tests only. Close with a scripted-RNG duel (the numbered slot table port listed in `docs/sim-status.md`) or a replay of Java's crit rolls through `_check_critical`.

**File:** [2026-11-25-get-up-roll.md](2026-11-25-get-up-roll.md)

<a id="b-61"></a>
## B-61: Java bridge: `weapons_fired_heat` under-reports torso-twisted plans

**Status at freeze:** proposed (2026-11-25)

`PrincessFiringStrategy.sumWeaponHeat` evaluates to-hit before the torso twist is applied, so a plan fired after a twist is reported with the heat of the weapons that bore without it (reviewer: Preta plans of two weapons reported as heat 0 or 10 instead of 15). The heat validators (`sim_validation/test_heat.py`) read this field. Compute the sum after the twist (or from the attacks actually declared), recompile, rerun the heat validators. Java + tests, an hour.

**File:** [2026-11-25-get-up-roll.md](2026-11-25-get-up-roll.md)

<a id="b-63"></a>
## B-63: Scripted-situation sweep of the sim-status rows marked Implemented

**Status at freeze:** proposed (2026-11-25)

The two rule errors found 2026-11-25 (ammo explosion, getting up) sat under rows marked Implemented whose validation is a patrol trace, which rarely produces the situation. For each such row (falls and stand-up, physical attacks on prone units, shutdown / restart, location destruction and what it takes with it, pilot hits), one injected-state Java game that forces the situation and one exact comparison, in the style of `tests/test_val_template_gaps.py`. Workstation, half a day; do after the terminal-observation row, which it needs.

**File:** [2026-11-25-unit-template-crossval.md](2026-11-25-unit-template-crossval.md)

<a id="b-67"></a>
## B-67: `time_cost` as a recipe value

**Status at freeze:** proposed (2026-11-25); retrain branch fired 2026-11-28: next arm `time_cost 0.2` on Hunchback Downtown; **default unchanged, user decision**

**User decision 2026-11-25: no decision until `time_cost` is re-measured on the corrected sim and the start-zone change is sized** (the reduced [scoreboard pass](2026-11-25-scoreboard-pass.md) sizes the zones and re-measures the frozen time-cost checkpoints; the [scoreboard retrain](2026-11-25-scoreboard-retrain.md)'s two Hunchback Downtown runs are the `time_cost 0` control on the corrected sim, with a pre-registered branch for the next arm). `time_cost 0.2` removes the Hunchback's Downtown standoff (+22 wins) but was only run on that cell. Arms: 0.2 on an open-board Hunchback mirror and one fast unit (does it cost wins where there is no standoff: predicted within ±3), and 0.1 on Downtown (lower end of the dose). After the opponent-start-zone decision, which may remove the standoff another way, and on the corrected sim. ~6 runs × 2.5–5 h. **User decision** if it is to become a default.

**Result so far:** Pass reading (sim `1d3cb02`, 2026-11-26): the frozen time-cost checkpoints keep 3–5 % draws but win 37–44, level with a scripted walk (40.2). The zone change removes 18–25 draw points from the controls, mostly into losses. Input only; the retrain's Hunchback Downtown controls on `632bfc5` decide the next arm. **Retrain controls on `632bfc5` (2026-11-28):** Hunchback Downtown, `time_cost` 0, default zones, two-seed mean W / L / D 50.5 / 22.8 / 26.8 % → rule branch "draws ≥ 20 %: the standoff survives the zone change; next arm `time_cost 0.2` on this cell, two seeds, same commit". Bimodal: 9401 38.4 / 42.7 % draws (stalled after contact, replays), 9402 62.5 / 10.9 %. Recommendation to the user: keep the default at 0; run the 0.2 arm (2 runs × ~4 lane-h + 4 evals) on the box while it is still on `632bfc5`, or fold it into the batched close-out's retrain. **Director note 2026-11-28, after the skid readings:** Hunchback Downtown is a skid-gap cell (WIN +9.4 / LOSS −12.4 sim − Java, `2026-11-28-skid-cells.md`), so the recommendation changes to: do not run the 0.2 arm on `632bfc5`; re-measure after the skid port. Awaiting the user.

**File:** [2026-11-25-scoreboard-retrain.md](2026-11-25-scoreboard-retrain.md), [2026-11-24-hbk-time-cost.md](2026-11-24-hbk-time-cost.md)

<a id="b-68"></a>
## B-68: UrbanMech Downtown: what is engaging worth under finite ammo

**Status at freeze:** proposed (2026-11-24)

Same sizing as the Hunchback's, one command (`tools/analysis/engage_value.py`, entry Setup) once the finite-ammo Downtown specialist exists *(2026-11-25: one exists, `cnn-mir-urbie-downtown-ammo`, 30.9 with 58 % draws, but trained on the superseded sim; use the corrected-sim specialist)*; minutes on the workstation. Decides whether the time-cost arm is copied to the UrbanMech.

**File:** [2026-11-24-engage-value.md](2026-11-24-engage-value.md)

<a id="b-69"></a>
## B-69: Validation infra: `roll_log_trace` does not guarantee what its tests assert

**Status at freeze:** proposed (2026-11-25)

The fixture (single-bot, RL armor zeroed, naive fire) is documented as guaranteeing weapon attacks, crits and heat steps, but the RL unit dies in rounds 3–9 (mostly 4–6) and hits are recorded only on non-terminal steps: six standalone runs gave 0 hit records in one and 0 crit records in three. The stochastic suite at `--rng-seed 42` failed on its coverage asserts in 6 of 10 runs before `270ee95` and 3 of 10 after (reviewer's worktree baseline; not caused by that commit). Fix: a fixture that cannot end before it has produced the records (e.g. a dual-bot duel holding position with armor zeroed and internals kept), or record the terminal step's roll log. No training.

**File:** [2026-11-24-empty-bin-crossval.md](2026-11-24-empty-bin-crossval.md)

<a id="b-70"></a>
## B-70: Seeded Java games are not reproducible (single-bot against Princess; dual-bot under load)

**Status at freeze:** proposed (merged 2026-12-09 from rows of 2026-11-25 and 2026-11-29); part (2) fixed 2026-11-26

Merged 2026-12-09 from four rows. (1) **Single-bot against Princess** (2026-11-25): two seed-42 runs of the same single-bot game (real Princess) differ from the first observation, while dual-bot traces are identical; across fresh JVMs with `rngSeed` and the same scripted policy 8 of 25 games agree and the rest split into two or three variants from round 3–11 (`2026-11-25-princess-reused-jvm.md` section 2; noted in `megamek_gym/sim/CLAUDE.md`). The source is on the Princess side: client threads drawing from the shared `Compute` RNG, or move-order nondeterminism — `CLAUDE.md` now names one: she breaks path-ranking ties on identity hash codes (`RankedPath.compareTo` / `hashCode`, RankedPath.java:107, 124-131), which change from JVM to JVM. Cheapest arm: log the RNG call sites (thread, count) per round for two JVMs on one seed and diff; would make single-bot fixtures replayable and state which fixtures a seed pins. The docs no longer claim reproducibility (`CLAUDE.md` "stochastic" marker, `docs/java-bridge.md` "Seeded Princess games are not reproducible"); the Princess fixtures with coverage floors play seeded games on a fixed sequence until the floor is met (`tests/sim_validation/coverage.py`). (2) **`rng_seed` never reached the JVM** from `MegaMekEnv` (read 2026-11-25): fixed 2026-11-26 (`megamek_gym/env.py` passes `rng_seed=cfg.rng_seed` to `JavaProcess`); every single-bot fixture collected through `collect_game_trace` before then ran unseeded whatever `--rng-seed` said (dual-bot collectors passed it themselves) — still to do: re-read which single-bot fixtures were tuned on "seeds" that were never applied. (3) **Dual-bot under load** (2026-11-29): megamek `ce1c938d5f` against itself, Hunchback mirror, Downtown, `rng_seed` 17, no weapon fire, random legal moves: two runs differ (a die at observation 17, a firing report at observation 2) with four JVM pairs running; a second cell differed once and was identical in five repeats. `docs/java-bridge.md` says such games are byte-reproducible: find the unseeded input (thread timing of the two clients?) or amend the doc; before / after checks of bridge changes rely on it. ~2 h. Workstation, about an hour for (1).

**File:** [2026-11-24-empty-bin-crossval.md](2026-11-24-empty-bin-crossval.md), [2026-11-25-princess-reused-jvm.md](2026-11-25-princess-reused-jvm.md), [2026-11-29-bridge-fields-and-breach.md](2026-11-29-bridge-fields-and-breach.md)

<a id="b-75"></a>
## B-75: Plan search per candidate hex in the reply blocks

**Status at freeze:** proposed (2026-11-25)

`reply.expected_damage` (`sim/reply.py:72-85`) calls the fire-control selector for every candidate destination, and since `054ebdd` that is the full plan search (three torso facings, arm flip, a plan per heat level) instead of one greedy pass. Reviewer, single 250-step runs: `princess_reply_channels` Trebuchet 16.4 → 13.0 steps/s, Jenner 3.8 → 3.3; `predicted_reply_channels` uses the same function. Options: share the per-facing shot lists across candidates that differ only in range / LOS, cache the target-side terms, or skip twists that put no weapon in arc. Measure with `tools/bench/bench_sim.py` first; exact plan parity (`test_val_fire_plan.py`) must stay. Workstation.

**File:** [2026-11-25-fire-plan-parity.md](2026-11-25-fire-plan-parity.md)

<a id="b-76"></a>
## B-76: `validate_to_hit_components` is a hand-typed table under the validation marker

**Status at freeze:** proposed (2026-11-25)

`tests/sim_validation/test_to_hit.py:33` compares the sim's modifier components with values typed into the test, no Java involved, while carrying the `validation` marker; the wrong heat to-hit steps (+4 at 21, +5 at 25; Java +4 at 24 and no more) lived in both the sim and that table until `054ebdd`. Replace with a Java-sourced check (the bridge's per-weapon to-hit breakdown at injected heat / range / movement states) or move it out of the validation marker and say what it is. Workstation.

**File:** [2026-11-25-fire-plan-parity.md](2026-11-25-fire-plan-parity.md)

<a id="b-77"></a>
## B-77: Cluster-hits table has no Java cross-check

**Status at freeze:** proposed (2026-11-25)

`unit.CLUSTER_HITS` was wrong in the 4-rack column (the Jenner's SRM 4, rolls 3 and 7) and the 2-rack column until `054ebdd`; it is now a transcription of `Compute.clusterHitsTable`, checked only against the same numbers typed into `test_fire_control.py`. The roll log already reports `cluster_roll` and `cluster_hits` per missile attack: assert `cluster_hits(roll, rack) == java` over the traces that fire missiles (and AMS-modified rolls). Workstation, existing traces.

**File:** [2026-11-25-fire-plan-parity.md](2026-11-25-fire-plan-parity.md)

<a id="b-80"></a>
## B-80: Multi-target fire control (1vN)

**Status at freeze:** proposed (2026-11-25)

`best_firing_plan` is the 1v1 plan; against several opponents the sim keeps the closest-enemy heuristic, where Java builds the best plan per enemy and takes the highest utility (commander bonus to one enemy, damage-allocation term across units). Only matters for 1vN configs, none of which is on the scoreboard. Port + a 1v2 fixture when 1vN returns.

**File:** [2026-11-25-fire-plan-parity.md](2026-11-25-fire-plan-parity.md)

<a id="b-85"></a>
## B-85: Partial cover on a divided line: the worse side, not either side

**Status at freeze:** proposed (2026-11-25)

`los._has_partial_cover_divided` gives cover when either path has a covering hex; Java (`LosEffects.losDivided`) takes the cover of the side with the higher total modifier (ties: right). Read in the source, not measured; the fire-plan review saw one partial cover Java does not give. Size with the per-weapon to-hit assertion on fresh fire-plan games on a hilly board. Workstation.

**File:** [2026-11-25-simultaneous-fire.md](2026-11-25-simultaneous-fire.md)

<a id="b-90"></a>
## B-90: Locust mirror asymmetry at the default start hexes on Woodland

**Status at freeze:** proposed (2026-11-25)

The one mirror outside 2 SE in the simultaneous-fire reading: pooled −3.6σ against the RL role over 4,000 dual-arm games (merge review), and gone with the two start hexes swapped — so it follows the board side, not the role. **Method note for every parity reading:** `outcome_parity.py` reuses seeds 0–1999 and fixed start hexes, so role is confounded with board side; a mirror reading needs both orientations (or `swap_start_sides`) before an asymmetry is attributed to a rule. Cheapest arm: rerun the six `--arms dual` cells with starts swapped and report the role effect as the mean of the two orientations. Workstation, minutes (sim only).

**File:** [2026-11-25-simultaneous-fire.md](2026-11-25-simultaneous-fire.md)

<a id="b-92"></a>
## B-92: Second critical roll on a limb blown off by the first

**Status at freeze:** proposed (2026-11-25)

`apply_damage` makes up to two critical rolls on one location (through-armor chance + internal damage). When the first is a 12 on a limb the limb is blown off, and the sim's second roll still draws from the destroyed limb's pool (`critical_pool` keeps the actuators of a destroyed arm / leg: a hip hit and its piloting roll on a leg that is gone). Java: the slots are missing, nothing hittable, no transfer (`Entity.canTransferCriticalSlots` needs destroyed slots) — the hits are lost. Source reading while porting the inward transfer; needs a location roll of 2 that reaches the structure and a 12, so rare. One guard in `_check_critical` + a no-JVM test.

**File:** [2026-11-25-simultaneous-fire.md](2026-11-25-simultaneous-fire.md)

<a id="b-93"></a>
## B-93: Locust ammunition-explosion endings after the critical-transfer fix

**Status at freeze:** proposed (2026-11-25)

Both-sides-scripted Locust mirror, sim `9681c36`: 28.0 % of games end with an ammunition explosion against Java's 22.5 % (400 games, z ≈ 2.4), center-torso kills 36.0 against 40.0; before the fix the sim was low (14.2). Either noise (one cell, Java n = 400) or the center torso's machine-gun bin is hit a little more often than in Java now that side-torso criticals land there. Cheapest check: 1,000 more Java games of that one cell (`outcome_parity.py --backends java --arms dual --units Locust`, ~15 min), then, if it holds, count `Machine Gun Ammo` critical records per center-torso roll in the Java roll logs against the sim's pool share (1 slot of 12).

**File:** [2026-11-25-simultaneous-fire.md](2026-11-25-simultaneous-fire.md)

<a id="b-94"></a>
## B-94: Fire-exchange replay: two differences seen while searching fixtures (not the transfer rule)

**Status at freeze:** proposed (2026-11-25)

(a) Java to-hit number 0 where the sim has 4, in the last phase of two duels against a disarmed Hunchback that had taken head hits (Jenner seed 24 round 6, Locust seed 7 round 10; `collect_fire_exchange_trace(..., HBK, seed, 2, 12, ({}, DRY_LEFT), {1: 2})`): looks like an unconscious pilot making the target immobile (−4), which the sim does not model (pilot damage: open user decision) — not verified, the observation carries no pilot state. (b) A prone Locust with a leg gone spends two machine-gun rounds in Java, one in the sim (Locust mirror, `BARE_SIDES`, seed 1, round 3): prone fire control or ammunition accounting of a unit the replay normally skips. Each is one trace to read.

**File:** [2026-11-25-simultaneous-fire.md](2026-11-25-simultaneous-fire.md)

<a id="b-98"></a>
## B-98: Reconstructed units: per-leg heat-sink state

**Status at freeze:** proposed

Review of branch `physical-dice-replay` (2026-11-30). `tests/sim_validation/reconstruct.py::reconstruct_unit` sets `loc_destroyed` and the aggregate `heat_sinks_destroyed` from Java's observation but never `heat_sink_slots_remaining` or `blown_off_sinks`, so a rebuilt unit standing in depth-1 water counts every template leg sink: right for a blown-off leg (by accident), too many for a leg destroyed by damage or a leg sink lost to a critical hit. The observation cannot settle it: `crit_state` has only the aggregate `heat_sinks_destroyed` (`Mek.damagedHeatSinks`) and `heat_capacity`, `crit_slots` lists slots without hit / missing state, and nothing marks a location blown off (`ObservationBuilder.writeCritState` / `writeArmor`). Fix: have the bridge write per-location `blown_off` (`Entity.isLocationBlownOff`) and per-slot `destroyed` / `missing` in `crit_slots`, then derive both fields in `reconstruct_unit` with a synthetic-observation unit test and a Java-trace check in depth-1 water. No validator compares the water bonus of a rebuilt damaged unit today, so nothing reads wrong yet.

<a id="b-99"></a>
## B-99: Physical fixture with two Princess attackers in one phase

**Status at freeze:** proposed

Review of branch `physical-dice-replay` (2026-11-30). The physical dice replay (`tests/sim_validation/physical_exchange.py`, eight fixtures) has one Princess attacker per game, so two rules ported on that branch are compared only within one attacker (a double punch): the order in which several attackers' physical attacks resolve (`resolvePhysicalAttacks`, TWGameManager.java:11423-11446) and every attack's to-hit number, damage and roll fixed at declaration when 2+ attackers are in the phase (`preTreatPhysicalAttack`). Add a 2-vs-1 fixture (two disarmed Princess units, `num_opponents: 2`, the RL unit standing still) to the replay with a coverage floor of phases with two physical attacks.

<a id="b-100"></a>
## B-100: Seeded control: physical to-hit computed at resolution

**Status at freeze:** proposed

Review of branch `physical-dice-replay` (2026-11-30). `test_val_physical_exchange.py::test_seeded_error_is_caught` seeds the old double-punch order but not the other half of the rule: to-hit numbers computed when each attack resolves instead of at declaration (`melee.declare_physical_attack`). Add the control (patch `resolve_declared_attack` to recompute `tn` from the current state) and check that it fails on the stored traces; with one attacker it can fail only on a double punch whose left arm changes the right arm's number (pilot knocked out: immobile −4), which may be too rare in eight fixtures — then it needs the two-attacker fixture above. Not added on the branch: needs a JVM to confirm it fails.

<a id="b-103"></a>
## B-103: Mirror reading with the start hexes swapped

**Status at freeze:** proposed (2026-11-25)

Both sides scripted, sim `f6983d3`, 2,000 games: Locust 36.8 / 43.1 (z −3.2), Preta 51.1 / 44.2 (+3.2), Trebuchet 48.5 / 44.0 (+2.1); the other three within 1. Java (400 games) cannot resolve 5 points. Woodland and the two start hexes are not symmetric, so this may be the board. `outcome_parity.py run --backends sim --arms dual --rl-start 1 15 --opp-start 14 1` (2 minutes): if the sign follows the hex it is the board, if it follows the role a role asymmetry is left in the sim (then bisect over `2d11cf6` → `9681c36`, where the patched reading went from within 1.7 to these values: weapon-damage merge, critical transfer).

**File:** [2026-11-25-observation-order.md](2026-11-25-observation-order.md)

<a id="b-104"></a>
## B-104: LOS pair Woodland (8,7) → (14,7)

**Status at freeze:** proposed (2026-11-25)

Java's per-move `has_los` is true for a Jenner at (8,7) with the enemy at (14,7), the sim's `LosTable` says no LOS both ways (terrain modifier 3: a line between hexes, light woods at (10,7), heavy at (11,6) on one side, light at (11,7), elevation 1, on the other). Seen in a Jenner jump patrol trace (seed 7); a second pair of the same kind, Woodland (2,15) / (4,12) (divided line, sim terrain modifier 4), in an unseeded run of the same trace on 2026-11-25. `tests/sim_validation/decision_state.py` now compares Java's per-move `has_los` and accepts exactly this class (divided line, Java true, sim false; the pairs a trace reaches depend on its unseeded initiative rolls); `test_val_los` would fail on it if a fixture reached the pair. Either the sim picks the wrong side of the divided line here or Java's `LosLookupTable` differs from its attack LOS: a held dual fixture on the pair with `firing_strategy="princess"` decides (as the `uphill_woods_*` fixtures).

**File:** [2026-11-25-observation-order.md](2026-11-25-observation-order.md)

<a id="b-105"></a>
## B-105: Java's second movement turn after a failed stand-up

**Status at freeze:** proposed (2026-11-25)

After a failed get-up roll with MP left Java gives the unit another movement turn in the same round (`continueMovementFor`); the sim retries inside the one move. The extra observation has `rl_moves_first` false (`turnIndex != 0`) although no opponent has moved, and the agent chooses again with `mp_used` > 0. Seen in a 1 v 2 Java game (round 4). For the RL unit this is a decision the sim never offers; size: how often a trained policy's unit is prone with a failed first attempt (rounds-prone row above). Decide whether to model the second decision or document it as out of scope. **User decision 2026-11-25: size its frequency after the leg-rule removal lands** (more games now continue with a prone, legged unit). Sprinting adds to it (2026-12-06): 27 of the 367 stored Java sprints (`tests/data/sprint_states.json.gz`) end in or are such a further turn; `test_sprint_java.py::test_moves_up_to_the_end_of_javas_record` compares them up to the end of Java's record (targets, dice, criticals exact), the sim's retry inside the one move stays the gap.

**File:** [2026-11-25-observation-order.md](2026-11-25-observation-order.md)

<a id="b-107"></a>
## B-107: `sendPlayerInfo()` race on first connect in the RL harness

**Status at freeze:** proposed (2026-11-25)

A `ConcurrentModificationException` inside the send (logged, not thrown) drops the client about once in 270 connects. `connectPrincess()` now verifies on the server and reconnects; the RL client's own first-game connect has the same race without the check, and before `98da86c89a` a lost opponent meant a game started without its unit after a 5 s warning (now a CRASH terminal). Apply the same verify-and-retry to `RLBotClient` connects.

**File:** [2026-11-25-princess-reused-jvm.md](2026-11-25-princess-reused-jvm.md)

<a id="b-108"></a>
## B-108: Outcome parity `princess` arm back on reused JVMs

**Status at freeze:** proposed (2026-11-25)

Fresh JVMs were a workaround for the reused-Princess fault, fixed in megamek `98da86c89a`; the reset is about three times the games per hour. Re-collect when the sim fixes in flight land.

**File:** [2026-11-25-princess-reused-jvm.md](2026-11-25-princess-reused-jvm.md)

<a id="b-109"></a>
## B-109: Targeted comparison: engine / gyro critical hits and ammo explosions per unit

**Status at freeze:** proposed (2026-11-25)

Outcome parity, both sides scripted, every switch on: engine kills 0.4 % (sim) against 4.5 % (Java) for the Locust, 0.6 against 3.8 for the Jenner; engine hits a game 0.15 against 0.41–0.48 and gyro 0.10 against 0.32 (Locust); ammo-explosion kills 47 against 68 % (Trebuchet), 11 against 23 % (Locust). Compare which slot a critical hit lands on from Java roll logs of center-torso and side-torso crits, Locust and Jenner first.

**File:** [2026-11-25-outcome-parity.md](2026-11-25-outcome-parity.md)

<a id="b-110"></a>
## B-110: Targeted comparison: rounds spent prone

**Status at freeze:** proposed (2026-11-25)

Java units spend about twice as many rounds prone as sim units after a similar number of falls in five of six units, both arms (Jenner 1.74 against 0.83, UrbanMech 1.53 against 0.63, Locust 1.2–1.45 against 0.43). Candidates: the round a pilot is unconscious before auto-wake, get-up targets of damaged units (the open D2 row), the second movement turn after a failed stand.

**File:** [2026-11-25-outcome-parity.md](2026-11-25-outcome-parity.md)

<a id="b-111"></a>
## B-111: Princess's stand-off range, sim vs Java

**Status at freeze:** proposed (2026-11-25)

Against the scripted policy the sim's Princess fights 0.5–1.7 hexes closer than Java's in five of six units (mean firing range 2.29 against 3.11 Jenner, 2.40 against 4.11 Locust), and the unattributed outcome residual against Princess is Hunchback −11, Jenner −15, Locust +11 win points with every switch on. Compare path-ranker choices at ranges 2–5 on Java traces from fresh JVMs (the existing Princess-behaviour fixtures use the persistent reset).

**File:** [2026-11-25-outcome-parity.md](2026-11-25-outcome-parity.md)

<a id="b-117"></a>
## B-117: Java whole-game movement reference for Trebuchet / Hunchback / UrbanMech

**Status at freeze:** proposed (hold lifted 2026-11-28; was on hold — user decision 2026-11-27) (proposed 2026-11-26; Java collection, no sim implementation, run with the close-out)

The herding port cut Princess's hexes moved per round by 0.3–0.5 in these mirrors (Hunchback 2.52 → 2.00, stand 4.5 → 10.8 %; Trebuchet 3.39 → 3.03; UrbanMech 1.72 → 1.38) and no Java figure exists to say whether they now undershoot. Re-collect the movement panel (`cand/modes.py`-style counts from Java games of `outcome_parity.py`, 400 games per cell). Workstation, ~1 h of Java.

**File:** [2026-11-26-princess-herding.md](2026-11-26-princess-herding.md)

<a id="b-118"></a>
## B-118: Princess's morale check reads crew hits after pilot damage

**Status at freeze:** proposed (hold lifted 2026-11-28; was on hold — user decision 2026-11-27) (proposed 2026-11-26)

`princess_morale._crew_hits` reads `Unit.pilot_hits` (Java's damage level: light / moderate / heavy at 1 / 2 / 3 hits, crippled at 4); pinned with Java's crew hits from the fixture (336 compared morale checks with pilot hits > 0, 12 whose damage level they decide), unpinned on the sim's own pilot damage (merged to master after the herding branch's base). After the merge: re-run `test_princess_herding.py` and the whole-game reading. *(2026-11-27, merged `aca1cfc`: `test_princess_herding.py` passes on the merged tree (29, Java's crew hits from the fixture); the sim's own pilot damage now feeds `_crew_hits`, the whole-game reading on it is not re-run.)*

**File:** [2026-11-26-princess-herding.md](2026-11-26-princess-herding.md)

<a id="b-120"></a>
## B-120: Princess heat map: `HashMap` treeified buckets

**Status at freeze:** proposed (hold lifted 2026-11-28; was on hold — user decision 2026-11-27) (proposed 2026-11-26; detected and reported since the merge, Grasslands only)

`JavaCoordsMap` models Java's bucket order up to the resize `treeifyBin` does below capacity 64; at 64+ a ninth key in a bucket treeifies it (red-black `TreeNode`, root moved to the front, new nodes linked after their tree parent) and the anchor's tie order changes. Detected, not ported (`JavaCoordsMap.treeified`, round log `princess_heatmap_treeified`). Reachable only on Grasslands (32 columns) with a map past 48 entries; 200 Grasslands sim games (four mirrors, 60 rounds, random RL side) never got past 19 entries (measured 2026-11-26). Port `TreeNode` (treeify / putTreeVal / removeTreeNode / split, `moveRootToFront`) against `java.util.HashMap` on random key sequences only if Grasslands Princess games reach it.

**File:** [2026-11-26-princess-herding.md](2026-11-26-princess-herding.md)

<a id="b-122"></a>
## B-122: Housekeeping: CLAUDE.md suite timings

**Status at freeze:** proposed (hold lifted 2026-11-28; was on hold — user decision 2026-11-27)

The timing table in `CLAUDE.md` (unit ~90 s, validation ~60 s) is stale: under load the unit suite took ~3.5 min and validation 7–9 min in recent runs; on 2026-11-27 (load 4–15) unit 2 min 0 s, integration 55 s, validation 6 min 37 s. Take clean timings on a quiet machine (no lanes, no other agents) and correct the table and the ~-figures in the testing section.

<a id="b-123"></a>
## B-123: Preta / Locust over-read after the physical-terms port

**Status at freeze:** proposed (2026-11-25)

At master `8360144` the scripted RL side still wins +6.5 (Preta) / +7.4 (Locust) more often in the sim than against Java's Princess (z +4.4 / +5.5, 1,000–1,300 Java games), and no path-score term measured here moves it. Remeasure after the hexes-moved fix (`eb5714a`); then split by ending class / range / Princess heat (outcome_parity panel) to find where those games diverge. Workstation, sim-only, ~15 min.

**File:** [2026-11-25-princess-path-scores.md](2026-11-25-princess-path-scores.md), [2026-11-25-java-reference-cells.md](2026-11-25-java-reference-cells.md)

<a id="b-124"></a>
## B-124: Outcome parity: checkpoint arm

**Status at freeze:** proposed (2026-11-25)

The scoreboard reports trained policies, the first reading used a scripted one. The Java Gymnasium env cannot run a BASELINES checkpoint (`enemy_reach_channels` is sim-only). Build the sim's observation from the Java state per decision (`tests/sim_validation/reconstruct.py`) and drive Java with the checkpoint; fresh JVM per game.

**File:** [2026-11-25-outcome-parity.md](2026-11-25-outcome-parity.md)

<a id="b-125"></a>
## B-125: Outcome parity: rest of the grid and a regression gate

**Status at freeze:** proposed (2026-11-25)

First reading is six mirrors on Woodland at 300–400 Java games (7-point resolution per cell). Remaining: 2,000 Java games per cell for 3 points (about 7 h for the six Princess cells with fresh JVMs), the other four boards and Preta vs Hunchback (about 2 h of Java per board), and a stored accepted flag set so that `run --backends sim` + `report` fails on new flags after a sim rule change.

**File:** [2026-11-25-outcome-parity.md](2026-11-25-outcome-parity.md)

<a id="b-128"></a>
## B-128: Powered firing search (is a per-state choice worth more than a fixed rule?)

**Status at freeze:** proposed (2026-11-25)

The 12-rollout search picked the non-automatic plan in half the decisions with a choice on noise and could not resolve +3 (SE 4–5). 48 rollouts plus a re-score of the pick, Jenner and Hunchback mirrors, 200 games. Decides between a one-scalar "how hot to run" action and a fuller firing action space. Workstation, ~4–6 h at 6 processes. User 2026-11-25: the firing action-space design is deferred to a focused investigation later.

**File:** [2026-11-25-firing-headroom.md](2026-11-25-firing-headroom.md)

<a id="b-129"></a>
## B-129: Jenner co-trained with RL-side `cool` heat rule

**Status at freeze:** proposed (2026-11-28)

Frozen retrained Jenner movers gain +3.7 ± 1.2 from `cool` (stale movers +7.7): does a mover trained with the RL side on `cool` gain more? Needs an RL-side heat-tolerance config switch (implementation hold) and five 3M Jenner runs on the box (~30 lane-h); a per-unit recipe change, the user's call. Predicted: +3 to +8 over the retrained cells.

**File:** [2026-11-28-heat-tolerance-all-units.md](2026-11-28-heat-tolerance-all-units.md)

<a id="b-130"></a>
## B-130: Ammunition rule on the Locust (eval-only)

**Status at freeze:** proposed (2026-11-28)

`hold_ammo` changes the Locust's plan in 32–75 % of its firing phases (machine-gun ammo) and was never played on it. `fire_variants.py --variants princess,hold_ammo`, five open Locust cells, 500 paired games, sim `632bfc5` worktree; workstation ~20 min. Predicted: like the UrbanMech, draws traded for wins and losses, ΔW−L within ±2.

**File:** [2026-11-28-heat-tolerance-all-units.md](2026-11-28-heat-tolerance-all-units.md)

<a id="b-133"></a>
## B-133: Noise-controlled physical search (bound the per-state headroom tighter)

**Status at freeze:** proposed (2026-12-03), low priority

The learned-melee ceiling's search lost −1.1 ± 0.5 to the rule by following departures inside its own noise (70 % of them by ≤ 6 of 48 rollouts). If the user wants the per-state headroom bounded before deciding the physical step: re-run only the states where the 48-rollout search departed, 192 rollouts, depart only beyond 2 paired SE (per-rollout outcomes kept). Predicted ≈ 0 (a confirmation); `tools/analysis/melee_variants.py` + a margin option. Workstation, ~2 h.

**File:** [2026-12-02-learned-melee-ceiling.md](2026-12-02-learned-melee-ceiling.md)

<a id="b-135"></a>
## B-135: RL physical attack on Java's dice (bridge)

**Status at freeze:** partial check done 2026-12-03 (branch `rl-physical-api`, no bridge change): `test_val_physical_exchange.py::TestRoleSwapped` replays the eight single-bot physical fixtures with the roles swapped (Java's Princess unit as the sim's RL unit, her attack declared through `rl_physical_phase` / `resolve_physical_phase`, Princess's own attack off) on Java's dice: in the run of 2026-12-03 51 phases, 57 attacks (44 hits), 101 unit states exact (1 partial), 0 differences; the sim's rule choice for the RL unit = Java's Princess choice in every phase; seeded-error controls (kick damage, other limb, piloting base). Bridge part proposed; waits on design question 15 (bridge now or sim-only)

The sim's RL kick / punch (`rl_physical`, `Game.rl_physical_policy`): its plumbing is pinned on Java's dice by role swap (below), but no Java game has an RL attack (`RLBotClient.calculatePhysicalTurn` returns null) and no RL-attack parity cell exists. Remaining step: the bridge sends a physical-phase observation (options with `KickAttackAction` / `PunchAttackAction.toHit`), receives the choice (or plays Princess's `getBestPhysical` for the RL unit under a `rlPhysical` arg), then a replay fixture with RL attacks on Java's dice (the roll log already records physical attacks) and an `rl_physical: princess` cell in `parity_sources.json`; it would also pin what the swap cannot: the end-of-phase piloting-roll order between units (the sim loops the RL unit first; Java loops `inGameTWEntities`, TWGameManager.java:17533, the RL unit added first by `RLGameRunner` — source reading only), which no fixture phase exercises (a kick forces one unit's roll). ~2–3 days + recompile.

**Result so far:** Role swap: exact on every replayed phase; the cross-unit roll order compared but not exercised (0 phases with two units rolling).

**File:** [melee-step-design.md](../melee-step-design.md)

<a id="b-136"></a>
## B-136: Game-hash cells with the RL physical switch on

**Status at freeze:** proposed (2026-12-03)

`tools/validation/game_hash.py` covers only `rl_physical: none` (the references were not re-recorded). Once the RL attack is intended behaviour (after review of `rl-physical-api`): add cells with `rl_physical: princess` and with a seeded random legal declaration per phase (a `rl_physical_policy` hook), recorded from a clean commit in both pathfinder forms, so later sim speed-ups are gated on games with RL attacks too. ~0.5 day, workstation.

<a id="b-138"></a>
## B-138: Princess's long-range paths skip crippled enemies

**Status at freeze:** proposed (2026-11-25)

Independent of forced withdrawal, Java's `PathEnumerator` (long-range paths, used when no enemy is within reach of a normal move) leaves a crippled enemy (`Entity.isCrippled()`) out of its destinations; the sim's Princess has no such exclusion. Matters for a crippled RL unit far from her (she may not come for it). Source reading 2026-11-25, not measured: count Java rounds in which Princess is out of normal-move reach of a crippled RL unit, and compare her move with the sim's on those states.

**File:** [2026-11-24-empty-bin-crossval.md](2026-11-24-empty-bin-crossval.md)

<a id="b-139"></a>
## B-139: `roll_log_trace` fixture: Princess keeps full armor only because of forced withdrawal

**Status at freeze:** proposed (2026-11-25)

The fixture's comment says a crippled Princess would flee and end the game in ~3 rounds; with forced withdrawal off by default that constraint is gone, which widens the options for the open "`roll_log_trace` does not guarantee what its tests assert" row (e.g. both sides stripped). No change made.

**File:** [2026-11-24-empty-bin-crossval.md](2026-11-24-empty-bin-crossval.md)

<a id="b-142"></a>
## B-142: Princess stalls short of line of sight against a unit that does not come

**Status at freeze:** proposed (2026-11-25)

Sim, stationary opposing unit: for the slow units a large share of (start, target) pairs end with Princess parked out of sight for 40 rounds on Desert Mountain 2 (Hunchback: 93 of 116 start hexes have at least one such target; UrbanMech 105 of 116), BattleForce 2 north / west (she does not leave her start hex) and Downtown. Java's Princess does the same from two Downtown cul-de-sac starts (2 games), so part of it is her real play; on the open boards it is unchecked, and Java has long-range pathing (`PathEnumerator`) the sim's port does not. Cheapest arm: the same stationary-target game in Java for ~20 (start, target) pairs the sim stalls on, BattleForce 2 and Desert (`collect_game_trace`, firing none; ~1 min each). Decides whether stalling outside Downtown is Princess or the port (nothing outside Downtown is cut since the review fix; a Java-confirmed parking hex there would let the default rule cut it). Same arm for the Downtown north-west group (Hunchback / Trebuchet / Preta starting (1,0)–(5,0), parked at (4,4) / (5,3), sharply separated in the sim, not cut because unchecked in Java): one stationary-target Java game from (4,1).

**Result so far:** Answered for Desert Mountain 2 and Downtown (2026-12-04, [2026-12-04-desert-princess-parking.md](2026-12-04-desert-princess-parking.md)): Java's Princess stalls the same way on the same states (Desert (4,3) / (4,7) 32 / 32 Java games; Downtown cul-de-sac and the (0,16) → (1,15) pocket 2 / 2 each), and the sim reproduces her picks exactly; the stall is her end-state-only path score (straight-line distance, facing, herding), not missing long-range pathing. **BattleForce 2 north / west still unchecked.**

**File:** [2026-11-25-passive-opponent-starts.md](2026-11-25-passive-opponent-starts.md)

<a id="b-150"></a>
## B-150: Princess ranks paths ending in the enemy's hex

**Status at freeze:** proposed (2026-11-25, review)

Java's Princess ranks paths whose end hex is the enemy's (a run into its hex, with full own-kick credit): 8 such paths in the physical-terms fixture, one per decision, the best logged path in 5 of the 8 (review of `7d161bc`). The sim's moves never end in the enemy's hex, and `tests/test_princess_physical.py` skips them. Question: what Java executes when she picks one (clipped to the last free hex? refused and the next path taken?), and how often it is her choice. Cheapest arm: the physk-dump hook (`rl.debug.physk`) with the chosen path logged, 30 games per mirror, count choices that end in the enemy's hex and read the executed move.

**File:** [2026-11-25-princess-physical-terms.md](2026-11-25-princess-physical-terms.md)

<a id="b-157"></a>
## B-157: `test_val_fire_exchange.py::TestHitTableBoundary[boundary_open]` failed once in a full validation run

**Status at freeze:** proposed (2026-11-25)

Full `-m validation --trace-workers 8` run on the tree committed as `92b0685` (before its `fire_exchange.py` edit; port 12300): `test_table_of_every_hit_is_javas[boundary_open]` and `test_every_boundary_is_hit[boundary_open]` failed; the file alone (twice) and one more full run passed (the failure text was not captured). Pinned-seed dual trace, so a failure means Java played a different game: suspect a timing race under load (unverified). Not related to the leg change (no destroyed leg, no `destroy_locations`). Next: loop the boundary fixtures under load with `--tb=long` until it reproduces.

<a id="b-162"></a>
## B-162: Leg loss: the doomed-phase piloting rule has no Java pin

**Status at freeze:** proposed (2026-11-25)

Review of the leg-rule removal: the +5 destroyed-leg piloting term counts from the phase after the leg is lost (Java: the location is doomed, not destroyed, until `applyDamage` at the end of the phase), a rule taken from the source; `test_val_leg_loss.py` injects the loss before the game, so no fixture loses a leg mid-phase and rolls in the same phase. Cheapest arm: a hold duel where a leg is shot off in the firing phase and the unit rolls a 20+ damage roll the same phase (stored `outcome_parity.py` Java records may already hold one: grep the roll logs for a PSR in the round a leg's internal reaches 0).

**File:** [2026-11-25-leg-rule-removal.md](2026-11-25-leg-rule-removal.md)

<a id="b-163"></a>
## B-163: Leg loss: fire plans of legged units other than the Hunchback

**Status at freeze:** proposed (2026-11-25)

Review of the leg-rule removal: Princess's fire plans of prone legged units are pinned only on Hunchbacks (`legged_prone_trace`); the prone fire restrictions depend on where a unit's weapons sit, and the other templates carry more of theirs in the arms (Jenner, Trebuchet, UrbanMech, Preta). Cheapest arm: the `legged_prone_trace` duel with the other templates through `validate_fire_plan_trace`.

**File:** [2026-11-25-leg-rule-removal.md](2026-11-25-leg-rule-removal.md)

<a id="b-164"></a>
## B-164: Outcome parity against Java with forced withdrawal off

**Status at freeze:** proposed (2026-11-25)

Every Princess cell of the stored parity readings (`reading-clean`, `reading-cold`) was collected with forced withdrawal and honor on; the harness default is now off. First withdrawal-off cells (150 games, reused JVMs): scripted RL side wins 32.0 / 26.7 / 12.7 / 22.0 / 13.3 / 22.7 % (Trebuchet / Hunchback / Preta / Jenner / Locust / UrbanMech) against 45.0 / 43.7 / 30.0 / 42.0 / 19.0 / 70.3 with it on. Collect 400 per cell (`outcome_parity.py run --backends java --arms princess`, ~10 min per cell at 5 lanes) and re-read the sim against them; the `dual` cells have no Princess and stand. After the leg-rule row.

**File:** [2026-11-25-leg-rule.md](2026-11-25-leg-rule.md)

<a id="b-165"></a>
## B-165: `princess_start_hexes.py` is slow for fast units on the 32-wide board

**Status at freeze:** proposed (2026-11-25)

The Jenner and Locust Grasslands cells did not finish in 40 minutes (every hex of the opposite strip as target × 190 start hexes × many legal moves) and were stopped; they carry no exclusion. Either sample K targets there (`-k 12`) or cache the per-state move enumeration. Minutes of work.

**File:** [2026-11-25-passive-opponent-starts.md](2026-11-25-passive-opponent-starts.md)

<a id="b-167"></a>
## B-167: Engine slots after the third engine hit stay hittable

**Status at freeze:** proposed (2026-11-25, review of `9681c36`)

`firing.critical_pool` (`firing.py:1248`) drops the remaining engine slots from the center-torso pool once `engine_hits >= 3`; Java keeps unhit engine slots hittable (`CriticalSlot.isHittable` ignores the engine-hit count), so for the rest of the roll / phase the other slots' odds differ (Locust: an ammo slot 1/6 in the sim vs 1/9 in Java). The unit is already destroyed, so it matters only for what else the same roll / phase hits (ammo explosion vs not, the ending class). Port: keep `6 - engine_slot_hits` regardless; fire-exchange replay on a duel with a third engine hit. Workstation, an hour.

<a id="b-168"></a>
## B-168: Engine-critical heat from physical-phase hits

**Status at freeze:** proposed (2026-11-25, review)

`heat.apply_heat` runs inside `_resolve_firing`, before physical attacks, so an engine hit taken from a kick / punch adds its +5 only next round; Java adds `getEngineCritHeat()` in the end phase (`HeatResolver.java:322`), after physical attacks. Move the engine-heat term to the heat phase; a melee fixture with a CT kick that crits the engine pins it. Workstation, an hour.

<a id="b-169"></a>
## B-169: Walk-mode collector reduced run coverage

**Status at freeze:** proposed (2026-11-25, review)

Since the strict walk mode (`61f3197`) about 20 dual-bot fixtures walk where they used to run, so attacker-run (+2) and run-TMM to-hit and run-heat paths are exercised by fewer traces; the shutdown-engine-heat branch of the heat validator is probably never reached by any trace. Add a run-coverage assertion (count run moves / run TMM terms per suite) or run-mode variants of two fixtures, and a shutdown trace with an engine hit. Workstation, an hour.

<a id="b-170"></a>
## B-170: `outcome_parity.py` reuses Java records whatever their settings

**Status at freeze:** proposed (2026-11-25, review)

Stored `<cell>__java.jsonl` records are reused for any later run, whatever forced withdrawal (or fresh-JVM) setting they were collected under; put the settings in the record key or the record and refuse a mismatch. The module docstring's "forced withdrawal and all" is stale. Minutes.

<a id="b-171"></a>
## B-171: Critical transfer: remaining Java checks

**Status at freeze:** proposed (2026-11-25, review)

Not Java-checked: the limb → side torso → center torso chain, transfer on fall and physical damage, phases with an ammo explosion, and (since the review fix) a torso destroyed this phase with no slot left (source reading only: `Entity.destroyLocation` / `canTransferCriticalSlots`). Fire-exchange fixtures with the dry-binned Hunchback losing a side torso, plus a melee one. Workstation, half a day.

<a id="b-172"></a>
## B-172: Start-zone data: mirror-only, exact board key

**Status at freeze:** proposed (2026-11-25, review)

`passive_opponent_starts.json` is measured in mirror matches but applied to any RL unit (the filter is keyed by the opponent's unit only); and the board key is an exact string match (a renamed / differently spelled board name silently gets no filter). Measure one asymmetric pairing to see whether the cul-de-sac starts depend on the other unit; normalise board names or warn on a near miss. Minutes to an hour.

**File:** [2026-11-25-passive-opponent-starts.md](2026-11-25-passive-opponent-starts.md)

<a id="b-173"></a>
## B-173: `test_reply` seed range moved, `TestClone` vacuous assertion

**Status at freeze:** proposed (2026-11-25, review)

`tests/test_reply.py::test_reply_hex_matches_live_princess` moved its seed range to avoid the documented miss (seed shopping; the miss is pinned separately in `test_known_hex_miss`) — prefer counting misses ≤ the documented rate over a range chosen to have none; `TestClone` in `tests/test_oracle.py` has an assertion that cannot fail. Minutes.

<a id="b-174"></a>
## B-174: Condition `SpatialEncoder` / `dest_head` on `base` features and widen receptive field

**Status at freeze:** proposed (2026-11-25)

`SpatialHierarchicalAgent.dest_head` (`Conv2d(32, 1, 1)`) reads only `SpatialEncoder(board)` (three `3×3` convs, 7×7 receptive field) and never receives the 187 `base` scalar features (`agent.py:230-252, 561-568`). Destination selection — where the oracle found almost all decision regret — is therefore blind to armor/internals, heat, `rl_moves_first` (base layout), `round / max_game_rounds` (the critic sees the approaching draw, the actor does not), crits, prone status, and live `walk_mp` / `run_mp`. The 7×7 receptive field also cannot see map corridors > 3 hexes away (Downtown) or enemy reachable sets 4–10 hexes away (a structural bottleneck for `enemy_reach_channels` and `aux_enemy_head`). Inject a projected `base` embedding (e.g. FiLM or broadcast-add per block, as `EnemyHexHead` does) and widen the receptive field (residual + dilated blocks or global-pool broadcast); also test CleanRL orthogonal / `0.01`-gain policy-head init alongside it. Gate behind a config flag so old checkpoints stay loadable; run A/B on the corrected sim after the eval-only scoreboard pass.

<a id="b-175"></a>
## B-175: Sim terminal observation drops `firing_report` (and zeroes `has_los_current`)

**Status at freeze:** proposed (2026-11-25)

`Game._build_terminal_observation()` (`sim/game.py:593-618`) omits `firing_report` and hardcodes `has_los_current: False`. Under `reward_mode: expected` (the active recipe), `ExpectedDamageReward` returns `0.0` on every killing turn and round-cap truncation (and `CoverReward(requires_los=True)` also returns `0.0`), so a killing volley earns less expected-damage shaping than one that leaves the target at 1 HP. Clear `_last_firing_report = None` at step start (so movement-fall endings do not leak the prior round's report), attach it when firing ran, and compute real `has_los_current`. Secondary check in the same pass: `ExpectedDamageReward` reads static `w["damage"]` (full cluster rack instead of expected missile hits; short-range damage for variable-damage weapons like the Preta's Snub-Nose PPC at medium/long range). Reward-only fix: does not affect frozen-policy greedy evals.

<a id="b-176"></a>
## B-176: Anneal `ent_coef` over training (`0.05 → 0.005`)

**Status at freeze:** proposed (2026-11-25)

Recent 3M-step runs (`runs/queue__20261125_104712/logs/`) still finish at `ent = 1.75–2.91` nats (e.g. 2.91 / ~4.35 max on Hunchback Downtown — ~18 effective random actions out of 85), with `ent_coef * ent ≈ 0.09–0.15` dwarfing `abs(pg_loss) ≈ 0.0003–0.01`. Because PPO is on-policy, rollouts and GAE targets estimate the value of continuing with a high-entropy policy rather than greedy play (producing the large sampled-vs-greedy gap seen in the gamma sweep, e.g. 34 vs 44 %). Earlier noted as lower priority for greedy tie-breaking (gamma-sweep row), not tested for on-policy rollout distortion. Add an opt-in `ent_coef_end` linear anneal and A/B on 2–3 seeds judged by greedy eval.

<a id="b-177"></a>
## B-177: Add missing state features to the observation (`out_of_ammo` / ammo, `shutdown`, enemy movement state, per-dest TMM / tier)

**Status at freeze:** proposed (2026-11-25)

Partial-observability gaps even in `base` (`observation.py:305-391, 1300-1323`): (1) `_encode_unit` ignores `out_of_ammo` and carries no shot count, and `reward.range_quality` also ignores `out_of_ammo`, so CNN channels `best_rl_rq` / `enemy_rq` treat dry-binned UrbanMech / Hunchback weapons as active; (2) `unit.shutdown` is omitted; (3) `to_obs_dict` emits `mp_used` / `delta_distance` for the enemy's finished move on moves-second rounds, but `_encode_unit` discards them, hiding enemy TMM and attacker movement mod on half of all rounds; (4) base board channels carry only min `mp_used / 20`, not `hexes_moved` (TMM) or walk / run / jump tier, and in `jump_mode="heuristic"` `_encode_board_channels` reports the walk move's fall risk / MP on hexes where `build_hex_move_lookup` executes a safer jump. Changes obs layout (incompatible with old checkpoints), so bundle with the next recipe bump after the eval-only pass; coordinate `hexes_moved` with the path-length row and `range_quality` with the arm-flip row.

<a id="b-179"></a>
## B-179: `survey_table.py`: one sim commit per table, and own-board evals made with `--config`

**Status at freeze:** proposed (2026-11-25; not needed for the pass close-out after all: the pass regenerated no BASELINES table and its records were read directly, 2026-11-26; still wanted for any multi-commit survey)

Needed before the scoreboard pass is closed out, not before it runs. Today the tool (a) averages every own-config eval of a run, so the pass's records would be mixed with the old sim's in one cell, and (b) skips every eval made with `--config` (meant for cross-board transfer), which hides the pass's new-zone arm, the decision measurement on the Downtown cells. Add `--commit <sha>` / `--label-prefix` filters (records carry `git.megamek_gym.commit`), count a `--config` eval as own-board when its board is the run's (zones still from `deploy_zones`), and a Δ-against-reference column so the pass's rule can be read off. ~40 lines + tests, under an hour. Also: `eval.py` records no wall time, so lane-hour estimates come from `queue_state.yaml` durations.

**File:** [2026-11-25-scoreboard-pass.md](2026-11-25-scoreboard-pass.md)

<a id="b-185"></a>
## B-185: Jenner Desert / Grasslands: second training seed

**Status at freeze:** proposed (2026-11-28), low

The retrain's Jenner rose where it learned to stand and shoot (BF2 / Woodland / Downtown) and fell where it kept running (Desert 58.6 / Grasslands 58.8 replayed); replays cannot say whether the style is reachable there. Seed 9402 on both cells; read win % and the stationary share / to-hit from the replay profile. Seed outcome (style found, ≥ 6 up) vs board fact. Box, 2 runs ~6 h; on the sim the next column uses, after the batched post-herding pass.

**File:** [2026-11-28-retrain-spread-replays.md](2026-11-28-retrain-spread-replays.md)

<a id="b-187"></a>
## B-187: Parking cells as a Princess-fidelity check

**Status at freeze:** proposed (2026-11-28)

Under a scripted parking policy (walk to one hex, stand facing the enemy) the sim's Princess ends nearer the parked unit than Java's (fire range BF2 2.62 vs 3.12, Woodland 1.57 vs 2.69) and the RL win share differs by +15.4 / −21.8 points; the standoff script reads the same cell within 1 point. Split both cells by who moved first (Java records with the per-observation capture, sim round log): if the range gap sits in rounds Princess moves first, the unmoved-enemy estimate / `MoveToContact` ports are its carriers and these two cells become their whole-game acceptance check (scratch `fortress_parity.py` = `outcome_parity.py` with `policy_move` replaced; worth a `--policy park:X,Y` switch). Until then the Jenner BF2 / Woodland scoreboard cells are read with this flag (BF2 likely overstated, Woodland understated). Workstation, ~1 h.

**File:** [2026-11-28-stationary-jenner.md](2026-11-28-stationary-jenner.md)

<a id="b-188"></a>
## B-188: Frozen drop after `9b3b5e3`: which Princess port (conditional)

**Status at freeze:** not run (2026-11-28: condition not met, the retrain's pathology guard did not flag; frozen policies retired)

The [scoreboard pass](2026-11-25-scoreboard-pass.md) found frozen checkpoints losing a second step between `9b3b5e3` and `1d3cb02` on identical episode seeds: Locust Grasslands −43.0, Preta Woodland −26.5, Trebuchet Woodland −13.5, Hunchback Downtown +4.0 / +0.5. The range holds only the leg-rule removal and Java-pinned Princess ports (melee level rules, tie-break, physical path terms, physical-attack choice, hexes moved). So the likely reading is "the old sim Princess was easier and the policies exploited it", not a sim error. Bisect with the attribution's design (paired 200-game evals from clean worktrees, ~7 commits × 3 checkpoints, workstation, ~1 h). **Run only if** retrained Locust / Preta cells on `632bfc5` come in far below the retrain's predictions (pathology guard flags); otherwise the frozen policies it explains are retired.

**Result so far:** Retrained Locust / Preta cells are 40–46 above their frozen checkpoints on `632bfc5` (Locust Grasslands 77.7 vs 31.6, Preta Woodland 77.2 vs 37.5). The one Locust cell far below prediction (Downtown 25.3) has no frozen reading in the guard; it is a separate row (Locust Downtown stall).

**File:** [2026-11-25-scoreboard-retrain.md](2026-11-25-scoreboard-retrain.md)

<a id="b-191"></a>
## B-191: Bridge: pilot rolls in the roll log and server-side crew injection

**Status at freeze:** proposed (2026-11-26)

The pilot-damage port makes the sim roll consciousness / fall-avoid / wake-up / ejection dice Java rolls silently (`RollLog` has no entry), so the roll-log replays (`test_val_get_up.py`, `test_val_leg_loss.py`, the fire-exchange replay) lose alignment at the first pilot roll, and no fixture can hold a pilot unconscious server-side (`forceUnconsciousOnTurn` and `autoWakePilot` edit the client copy only). Exact change in the entry ("Java cross-validation"): `RollLog.recordCrewRoll` / `recordCrewDamage` at five TWGameManager lines, `roll_log.crew_rolls` / `crew_damage`, `inject_state` `crew_hits` / `crew_unconscious` via a server hook. Then run `test_val_pilot.py` + the two extended replays (written on branch `pilot-damage`). Workstation, megamek + gym, 1–2 h, needs the shared checkout.

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-192"></a>
## B-192: Fire-exchange replay: the head hits' consciousness dice

**Status at freeze:** proposed (2026-11-26)

`tests/sim_validation/fire_exchange.py` queues Java's dice from the roll log; with pilot damage the sim rolls a consciousness 2d6 after each head hit's critical rolls, which its `_Dice` flags as unrecorded, so the duels with head hits fail. Queue the `crew_rolls` consciousness records after the head hit's crits and compare pilot hits in the final state. After the bridge row; 1 h.

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-193"></a>
## B-193: Outcome parity: Java's `pilot` ending holds cockpit kills

**Status at freeze:** proposed (2026-11-26)

`outcome_parity.end_cause` calls a crew death `cockpit` only when `crit_state.cockpit_hits > 0`, and the bridge counts *destroyed* slots, which a slot hit in the game's last phase is not yet (likely; not traced): Java records show 4 `cockpit` endings in 7,600 unit-games against the sim's 51 in 12,000, and many `pilot` deaths with ≤ 3 hits before the last round. Cheapest: read the last observation's roll-log crits (a `Cockpit` entry) in `end_cause`, re-read the endings tables of the parity entries. Workstation, 30 min, no JVM.

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-194"></a>
## B-194: Sim: failed stand-up after a mid-move fall does not fall

**Status at freeze:** proposed (2026-11-26)

`game_movement._resolve_movement_psrs`: after a water-entry fall the automated recovery rolls a stand-up, and a failure leaves the unit prone with no fall (no direction die, no damage, no pilot roll); Java's failed get-up is a fall (`_stand_up` does it for prone starts). Found reading the code for the pilot port; size by replaying games with water falls. Workstation, 1 h.

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-195"></a>
## B-195: Knockdown value in the reward

**Status at freeze:** proposed (2026-11-26)

User idea 2026-11-26. `ExpectedDamageReward` pays the opponent's declared kick / punch at plain P(hit) × damage (`plain_expected_damage`, `34d1f59`; user confirmed). Princess's own attack score is 2.1–3.5× that, presumably because it also values the chance of knocking the target over — a real strategic gain the damage term misses (kicked units fail the roll ~28–30 % of the time in the Preta mirror, `2026-11-26-preta-cell-split.md`), and it applies to falls the agent causes or risks by any route, not only kicks. Cheapest first arm, no training: (1) read what Java's score is made of (`PhysicalCalculator`, `melee.select_best_physical`); (2) from stored whole games on both backends, the change in win share after a fall against matched no-fall rounds (damage taken while prone, rounds lost standing up), i.e. what a knockdown is worth in win points or in damage-equivalents. Only if that is large next to the damage term: a training arm with an explicit, opponent-agnostic term (expected falls caused minus risked, P(hit) × P(failed roll) × value; compare with the existing `PronePenaltyReward`), never Princess's score itself (design rule). Reward design is the user's: bring the sizing and the proposed term before training. Workstation, sizing ~1–2 h.

<a id="b-196"></a>
## B-196: Pilot state in the observation: pilot hits and an unconscious flag per unit

**Status at freeze:** proposed (hold lifted 2026-11-28; was on hold — user decision 2026-11-27) (proposed 2026-11-26)

User decision 2026-11-26 on the shape. User 2026-11-26: not a user decision — new observation features always follow the same process: test as an arm, adopt if it improves. Since the pilot-damage port (`58e891a`) a unit's pilot hits (0–6, death at 6) and consciousness are game state the agent cannot see: an unconscious enemy stands still, cannot fire and is hit at −4 (and Princess aims at an immobile RL unit), and each hit raises the next consciousness roll (3 / 5 / 7 / 10 / 11). Add two per-unit features, pilot hits / 6 and an unconscious flag (60 → 62 unit features; a rules fact valid against any opponent). Changes the observation shape, so every checkpoint needs a retrain: run it as an arm against the scoreboard retrain on sim `632bfc5` (`2026-11-25-scoreboard-retrain.md`) on the pairings where pilot hits are frequent (Preta mirror: 2.6 hits per game on the RL unit in Java) to test whether it improves win rate before it becomes the default. Java-side observation fields only if cross-validation needs them. *(2026-11-27: run it as an arm against the next BASELINES column — the retrain after the batched Princess ports — not against the `632bfc5` retrain; adopt if it improves.)*

<a id="b-197"></a>
## B-197: `test_val_melee_elevation.py` hill tests depend on the real Princess's arbitrary tie-break

**Status at freeze:** proposed (2026-11-25)

Both hill tests (`test_prone_target_one_level_up`, `test_standing_target_one_level_up`) failed once in a full `-m validation` run on 2026-11-25 (port 24300, workstation under load) and passed when the file ran alone right after; the failure message was not kept. The traces are single-bot games of the real Princess, whose pick among equally ranked paths is identity-hash random (`RankedPath.java:107`), so whether she ends adjacent to the RL Hunchback and punches varies run to run; the tests assert at least one punch (`seen.get(("punch", ...))`). Rerun the file 10× at `-n0` and keep the messages: if it is the punch-count assertion, pin her approach (fixed start hexes one step from the target, or a scripted second approach) instead of relying on her ranking. Workstation, minutes. A second full run the same day (final tree `aad0594`, clean worktree, port 24600, other agents' JVMs running) failed differently: `test_val_fire_exchange.py::TestHitTableBoundary[boundary_edge_left]` replayed 0 firing phases (an empty trace, no error raised), and the same fixture gave 15 phases and passed when the class ran alone right after. A dual-bot hold duel, no Princess involved: the collector seems to return an empty trace silently under load. Make an empty / short trace a collection error (with the Java log tail) rather than a 0-phase result.

**Result so far:** Collector half done (`9f3d343`): a lost JVM, a closed socket or a taken port is now a `JavaCollectionError` with the port and the JVM log tail, never a short / empty trace; fixture ports fit one 200-port span per session (`conftest.PORT_SPAN`). The hill tests' dependence on the real Princess's tie-break is still open.

**File:** [2026-11-25-princess-tie-break.md](2026-11-25-princess-tie-break.md)

<a id="b-199"></a>
## B-199: Hexes moved after a fall mid-path: no Java pin

**Status at freeze:** proposed (2026-11-25, review)

Since the hexes-moved port a unit that falls mid-path records the fall step's `getHexesMoved()` as `Unit.moved_hexes` (Java's `delta_distance` then), a rule read from the source (`MoveStep.java:484-488`); no Java trace pins `delta_distance` after a fall, and it feeds the target movement modifier of the shots at the fallen unit. Cheapest arm: a dual-bot trace with a scripted water / PSR fall mid-path (an existing fall fixture with the RL unit's `delta_distance` asserted from the next observation). Found by the review of `eb5714a`.

**File:** [2026-11-25-princess-tie-break.md](2026-11-25-princess-tie-break.md)

<a id="b-201"></a>
## B-201: Units inside buildings: WIN / LOSS share on Downtown

**Status at freeze:** proposed (2026-11-28)

After a skid into a building Java's unit lies inside it: 64 / 82 % of Java's RL prone rounds are on a building hex (Trebuchet / Preta Downtown), a unit is on a building hex in 20 / 45 % of Java's games (sim 1.1 / 3.8 %, roofs). It does not carry the stall draws (≤ 3 points) but may carry part of the WIN / LOSS gaps (−7.5 / −21.6, −7.3 / −6.1). Cheapest first step: split Java's games of the stored records by whether a unit entered a building, outcome per class against the sim's games of the same opening. Workstation, ~1 h, stored records only.

**File:** [2026-11-28-downtown-stall-after-skid.md](2026-11-28-downtown-stall-after-skid.md)

<a id="b-203"></a>
## B-203: Princess's paths on water, bridge and building boards

**Status at freeze:** proposed (2026-11-26)

The candidate port is exact on Woodland and Desert Mountain 2. **Since the review fixes (2026-11-26):** the ultra-rough hex costs Java's 2 MP (fixed, RL list included); BattleForce 2 candidate sets 30 / 39, every other one at the bridge hex (2,6) (`PathEnumerator` / `adjustPathsForBridges`: Java jumps onto it, the sim walks over it), ranked sets 26 / 35 (the bridge and the skid roll: row "Skid rule"); City (Downtown) candidates 41 / 80 (Java's enumerator enters light CF-15 buildings and drops them by `PathRanker.willBuildingCollapse` — the RL list's rule too, `RLBotClient` ports it; the sim's version lacks the mass term: row "Building collapse rule"), ranked 78 / 78 with slow units only (row "Downtown fast-unit path fixture"). Pinned by decision and cause in `test_princess_candidates.py`. Raw collections: `runs/princess_paths/full.json.gz`, `desert.json.gz`.

**File:** [2026-11-26-princess-candidate-paths.md](2026-11-26-princess-candidate-paths.md)

<a id="b-204"></a>
## B-204: Jump destinations: Java's `ShortestPathFinder` representatives

**Status at freeze:** proposed (2026-11-26)

The sim offers every facing of every hex in jump range; Java keeps one path per hex and facing from a search whose kept path limits the turns that follow, and where height closes the straight lines some hex / facing pairs are not reached (5 of 208 Desert Mountain fixture decisions: the sim holds 4–18 extra jump paths; none on Woodland). Same for the RL list (Tier 2 allows sim-only moves). Port the jump search in Java's queue order (`movement._java_pq_*`).

**File:** [2026-11-26-princess-candidate-paths.md](2026-11-26-princess-candidate-paths.md)

<a id="b-207"></a>
## B-207: Building collapse rule: mass already in the building, start-hex turns (RL list and Princess)

**Status at freeze:** proposed (2026-11-26)

Java's rule (`PathRanker.willBuildingCollapse`, PathRanker.java:531-573; the RL bridge's `RLBotClient.willBuildingCollapse`, RLBotClient.java:1560-1592, is a port of it, so the RL list uses it too) adds the mass of every unit already in or on the building at a step's hex (`BotClient.getMassOfAllInBuilding`, BotClient.java:753-768: the mover at its start hex, an enemy standing in it) and checks every step of the path, a turn at the start hex included. The sim's `movement._will_building_collapse` has neither term (its docstring now says so). Downtown only. Size: Downtown sim states where a unit stands in a building or next to an enemy in one; then port and pin with a Java legal-move probe on a building hex with a unit in it.

**File:** [2026-11-26-princess-candidate-paths.md](2026-11-26-princess-candidate-paths.md)

<a id="b-209"></a>
## B-209: outcome_parity: label Java's push off the board

**Status at freeze:** proposed (2026-11-28)

`end_label` folds every Java `destroyed_other` into `ammo` (`tools/validation/outcome_parity.py:704-705`), and the record does not keep `removal_condition`, so a `REMOVE_PUSHED` (0x0110, `TWGameManager.processSkid`, TWGameManager.java:4183-4190) reads as an ammo explosion: Locust Downtown `LOSS:ammo` 45.1 % in Java of which 30.5 points are pushes. Keep the removal code in the final-unit record and label 0x0110 `pushed`. Small tool fix + a unit test; matters for every reading on BattleForce 2 / Downtown.

**File:** [2026-11-28-locust-downtown-parity.md](2026-11-28-locust-downtown-parity.md)

<a id="b-210"></a>
## B-210: Re-read Locust Downtown after the skid port

**Status at freeze:** proposed (2026-11-28); waits on the Skid rule row (running, branch `skid-rule`, since the hold was lifted 2026-11-28)

Conditional on the "Skid rule" row. Sim-only rerun of both arms against the stored Java records (`runs/outcome_parity/locust-downtown-a210803/`, minutes): `dual` says whether the rules engine closes on Downtown, `princess` minus `dual` gives Princess's own Downtown residual (round-1 closure 5.65 vs 3.58 hexes, fire range 2.6 vs 4.7, line of sight 0.74 vs 0.36 in this reading).

**File:** [2026-11-28-locust-downtown-parity.md](2026-11-28-locust-downtown-parity.md)

<a id="b-211"></a>
## B-211: Re-read the Downtown cells after the skid port

**Status at freeze:** proposed (2026-11-28); waits on the Skid rule row (running, branch `skid-rule`, since the hold was lifted 2026-11-28)

Conditional on the "Skid rule" row; extends the Locust row above to the five other Downtown units. Sim-only reruns of `princess` + `dual` against the stored Java records (`runs/outcome_parity/skid-cells-8d67aeb/downtown/`, two start pairs, Java 300 + 150 games a cell; minutes). Decides whether the Hunchback's (B) (LOSS −12.4 with only 2.7 % pushes: Java RL falls 1.04 vs 0.74 a game, round-1 range 13.0 vs 10.5) closes with the rule, and gives Princess's own Downtown residual per unit (Java's Princess opens 1–6 hexes further back in round 1 on every Downtown cell). Prediction: Trebuchet / Preta / Jenner within 5 points after the port; Hunchback within 5 (60 %).

**File:** [2026-11-28-skid-cells.md](2026-11-28-skid-cells.md)

<a id="b-214"></a>
## B-214: outcome_parity: count usable ammunition

**Status at freeze:** proposed (2026-11-28)

Java's observation reports a bin's raw rounds (`ObservationBuilder.java:631`, `getBaseShotsLeft()`), also for a bin in a destroyed location; `outcome_parity._norm_from_dict` sums them, so Java's "armed" / "bin ran dry" / "capped with both bins empty" counts are off (12 % of UrbanMech phases at ≤ 6 hexes). Read the bin's `destroyed` flag (or its location's internal), or have the bridge write `getUsableShotsLeft()`; re-read the dual residual's bin rows. Tooling, minutes.

**File:** [2026-11-28-urbanmech-ac10-fire-rate.md](2026-11-28-urbanmech-ac10-fire-rate.md)

<a id="b-215"></a>
## B-215: Hull breach in depth-1 water

**Status at freeze:** cause verified 2026-11-29 (bridge fields); **ported 2026-11-29** on branch `hull-breach` (awaiting review)

On BattleForce 2 Java's AC/10 cannot fire with arm, weapon and crew intact in 3.0 % of armed UrbanMech phases, 141 of 158 after a prone stay in depth-1 water: fits Java's `breachCheck` (`TWGameManager.java:23315-23421`; 10+ on damage to a submerged location, `TWDamageManager.java:1149`; automatic on entering water without armor, `TWGameManager.java:8395-8435`; breached mounts cannot fire, `Mounted.java:1212`). The sim has no breach rule. Confirm first with a bridge breach field or game report (the bridge reports none), then port into the batched sim update. Every unit that goes prone in water on BattleForce 2 is affected.

**Result so far:** Verified by a pre-registered rule on 460 Java games of megamek branch `rl-building-fields` `4df46c5cb8`: of the corpus's four `F-breach` classes Java's own breach flags explain 508 of 508 ruled-out weapons, 459 of 465 lower heat capacities (the 6 are a stale comparator input), 314 of 323 crippled flags (323 with breached ammunition bins) and 70 of 70 lower jump MP. The port must breach weapons, sinks, jump jets and ammunition bins of the location. Ported on branch `hull-breach` (`d7cdfd5`, not merged): `F-breach` on the Java BattleForce 2 sets 1,287 → 6 stale-input cases, 1,375 Java episodes replay on Java's dice with 0 differences, the six BattleForce 2 Princess groups stay A, the both-scripted UrbanMech group (CAP +6.2 → +2.0) and the park cell lose their flags.

**File:** [2026-11-28-urbanmech-ac10-fire-rate.md](2026-11-28-urbanmech-ac10-fire-rate.md), [2026-11-29-bridge-fields-and-breach.md](2026-11-29-bridge-fields-and-breach.md), [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-217"></a>
## B-217: Divided lines: woods and cover chosen together

**Status at freeze:** proposed (2026-11-28)

On a line that runs between hexes Java takes one side with its woods **and** its partial cover (`LosEffects.losDivided`, `LosEffects.java:1187-1193`, worse `losModifiers` value, tie to the right unless the left has attacker cover); the sim takes the worse woods side and cover from either side separately, +1 too many on 5 of 4,413 Woodland weapon pairs of the UrbanMech dual games (0 on BattleForce 2). Cheapest arm: one combined side evaluation in `los.py`, the 5 records + a `test_val_fire_plan` divided fixture. Workstation, ~1 h.

**File:** [2026-11-28-water-cover.md](2026-11-28-water-cover.md)

<a id="b-218"></a>
## B-218: Underwater weapon rules

**Status at freeze:** proposed (2026-11-28)

A weapon in a submerged location uses underwater ranges or cannot fire, and a target underwater can only be hit by one (`Compute.java:1395-1467`); an underwater weapon against a mek in partial water hits the legs only (`COVER_UPPER`, `ComputeTerrainMods.java:184-187`). The sim fires normally: 9 of 989 BattleForce 2 off-surface weapon pairs (UrbanMech dual games), and the two underwater-combat duels of `test_val_water_cover.py` replay only their to-hit numbers (since the review fixes on branch `water-cover`, `f746476`: the sim-only shots there are pinned exactly, `SIM_ONLY`, 36 weapon reports; stated gap in `docs/sim-status.md`). Needs per-weapon underwater ranges in the templates. Workstation, ~half a day.

**File:** [2026-11-28-water-cover.md](2026-11-28-water-cover.md)

<a id="b-219"></a>
## B-219: Line of sight from a building roof

**Status at freeze:** proposed (2026-11-28)

`los.los_height` draws a mek on a roof at the hex surface (as the table always did); Java draws it at the roof (`LosEffects.java:640-652`, elevation = roof). Downtown only. Size first: share of Downtown firing phases with a unit on a roof; then the roof height in `los_height` and a Downtown roof duel through `test_val_water_cover`'s machinery. Workstation, ~1 h.

**File:** [2026-11-28-water-cover.md](2026-11-28-water-cover.md)

<a id="b-220"></a>
## B-220: RL fire's target gate reads the standing-height table (also under `obs_los_rule`)

**Status at freeze:** proposed (merged 2026-12-09)

Merged 2026-12-09 from three rows (2026-11-28, 2026-12-01 B4, 2026-12-06 review of `obs-los-rule`) and a new finding. The firing phase picks the RL unit's target with `Game._find_closest_enemy_with_los` (`megamek_gym/sim/game_combat.py` ~157) and validates an `agent_target` choice (~328) with `LosTable.has_los` — standing meks on hex surfaces — while weapon fire since branch `water-cover` resolves on the units' own heights (`firing.unit_los`: prone −1, in water at the bottom, on the bridge deck). Since B4 the closest-enemy gate also takes the real line on boards with buildings (two units inside one building see each other); elsewhere, and in the agent-target validation everywhere, the table alone. Java's fire proxy plans against the enemy on the line as the units stand (`FireControl.getBestFiringPlan`). The real fire gate is therefore table AND rule: a prone / in-water pair the table blocks and the rule does not is never fired at. With one opponent a wrong gate costs an empty or a skipped volley; with several (1vN) it can pick a target the shots cannot reach over one they can. **The gate reads the standing table even under `obs_los_rule`**: the agent-target fire mask (`sim/env.py` `spatial_target_mask`) reads the rule's line, so on moves-second decisions mask and gate can disagree — the mask offers a target the validation then refuses (on moves-first decisions a mobile opponent's slot is open since `5893bcd` and the gate decides). Fix: read `firing.unit_los` on the units as they stand in both places (a sim-rule change: the game-hash references move where the two differ; check which line Java's target choice reads in `Compute` before changing), with a test that plays a chosen target under the rule and checks the volley (the target the mask offered is fired at). Size first: share of firing phases where table and rule disagree (BattleForce 2 / Woodland corpus, one scratch pass; 1v2 configs). Workstation, ~1 h for the sizing.

**Result so far:** 0 practical cases measured today (review of `obs-los-rule`); matters once agent-target firing (`firing_mode: agent_target`, Future Goals item 2) is trained, and for 1vN.

**File:** [2026-11-28-water-cover.md](2026-11-28-water-cover.md), [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md), [2026-12-06-obs-los-gap-and-cap80-column.md](2026-12-06-obs-los-gap-and-cap80-column.md)

<a id="b-221"></a>
## B-221: Java env `_build_target_mask_spatial`: the pre-move gap fixed in the sim

**Status at freeze:** proposed (2026-12-09), low priority

`megamek_gym/env.py` `_build_target_mask_spatial` (the Java env's `agent_target` mask) opens an opponent's slot only at hexes whose legal moves have line of sight to the opponent where it stands, also on decisions before the opponents move; the sim's `spatial_target_mask` opens a mobile opponent's slot at every reachable hex there since `5893bcd` (the firing phase's gate decides). The Java env no longer keeps feature parity and no agent trains `agent_target` on it: align only if a Java-env `agent_target` run or cross-check is wanted.

<a id="b-223"></a>
## B-223: `minimumWaterDepth` line block in underwater combat

**Status at freeze:** proposed (2026-11-28)

Java blocks an underwater-combat line that crosses any intervening hex without water (`LosEffects.java:1273-1280`, applied at `:983` / `:1038`); the sim (`los._los_hex_score`) blocks such a hex only when it is higher than either unit. Latent on the current boards (reviewer enumerated the 948 + 8 underwater-combat pairs: none crosses a non-water hex), so port it with a synthetic-board test when a board with separated ponds is added. Workstation, ~1 h.

**File:** [2026-11-28-water-cover.md](2026-11-28-water-cover.md)

<a id="b-224"></a>
## B-224: Prone-in-water arc report

**Status at freeze:** proposed (2026-11-28)

Found by the tightened `test_val_water_cover.py::test_reports` (`water_prone_pond`, `SIM_ONLY_UNEXPLAINED`): the prone Locust at (4,14), reported facing 4, has the Jenner at (2,14) 30° right of its facing (inside the forward and left-arm arcs, `FacingArc.java`), yet Java's report calls its left-arm Machine Gun and centre-torso Medium Laser "Target not in arc." in all four rounds while the right-arm Machine Gun fires: Java's arc check sees another facing than the report's (bridge report state, or a prone-in-water facing rule). Read the bridge's `computeWeaponTelemetry` facing (RLBotClient.java:1035-1097) against the entity state at report time. Workstation, ~1 h.

**File:** [2026-11-28-water-cover.md](2026-11-28-water-cover.md)

<a id="b-225"></a>
## B-225: Validation suite memory: one at a time on the workstation

**Status at freeze:** proposed (2026-11-28)

The full `-m validation` suite's pytest process reaches ~8 GB RSS (trace collections held for the session); two suites side by side plus the JVMs OOM-killed test runs on 2026-11-28. Until the traces are released per module, run one validation suite at a time on the workstation (check `free -g` > 8 GB and `pgrep -af 'pytest -m validation'`); candidates: free each fixture's traces after its module, or stream them from disk. Tooling, ~1 h.

<a id="b-226"></a>
## B-226: Fixed deployment on a bridge hex

**Status at freeze:** proposed (2026-11-28)

Java's fixed-coordinate deployment on BattleForce 2's bridge hex (2,6) puts the mek in the water beneath the deck (elevation −1), the sim on the deck; only `rl_fixed_coords` / `opponent_fixed_coords` on that hex. Check whether any config or zone can deploy there; if so, refuse the hex or port the state. Workstation, minutes.

**File:** [2026-11-28-water-cover.md](2026-11-28-water-cover.md)

<a id="b-227"></a>
## B-227: outcome_parity: weapons destroyed in a lost location

**Status at freeze:** proposed (2026-11-28)

The `weapons_destroyed` field reads 0.46 vs 0.21 a unit-game (UrbanMech BattleForce 2 `dual`, z +15.9): the sim sets a weapon destroyed with its location (`firing.py:1605`), Java's observation sends `Mounted.isDestroyed()` (ObservationBuilder.java:605), not `isMissing()` / `isInoperable()`. Check what Java sends for a lost location's mounts and count alike (or drop the field). Tooling, minutes.

**File:** [2026-11-28-dual-residual.md](2026-11-28-dual-residual.md)

<a id="b-228"></a>
## B-228: Downtown fast-unit path fixture

**Status at freeze:** proposed (2026-11-26)

The Downtown part of Princess's path fixture has only the Hunchback and the UrbanMech (ranked sets 78 / 78); the skid roll (row above) and her building jumps matter for fast units. Collect Jenner and Locust Downtown decisions with `tools/validation/princess_path_states.py --board "Map Set 6/16x17 City (Downtown)"` (raw collections of the first fixture: `runs/princess_paths/full.json.gz`, `desert.json.gz`) and pin them as they are. Workstation, an hour.

**File:** [2026-11-26-princess-candidate-paths.md](2026-11-26-princess-candidate-paths.md)

<a id="b-229"></a>
## B-229: Princess's enemy-hex paths (kept lists)

**Status at freeze:** proposed (2026-11-26)

`PathEnumerator.getEntitiesWithLocation` reads facings 0–4 only (PathEnumerator.java:132): an RL unit that ends on a hex she reaches only at facing 5 leaves her list kept with a path onto it, and `validatePaths` does not recheck stacking. In the fixture: 3 decisions, ranked in 3, chosen in 1 (Woodland, Trebuchet, seed 4, round 4: run 8 MP onto (5,6)); Java's server then ends the move at the step before the occupied hex (end step `MOVE_ILLEGAL`, `break` at MovePathHandler.java:1512 before the position update; movement type and MP of the earlier steps). The sim drops such paths (`RoundPaths.after_enemy_move`). Port = keep the path in her list and play it truncated (needs the step list with turns; the sim's paths hold hexes only): about half a day plus a Java trace of a chosen case; rate ~0.4 % of decisions. Pinned: `test_princess_candidates.py::ON_ENEMY_HEX` / `ON_ENEMY_HEX_CHOSEN`.

**File:** [2026-11-26-princess-candidate-paths.md](2026-11-26-princess-candidate-paths.md)

<a id="b-230"></a>
## B-230: Passive start zones and BASELINES measured with the old Princess

**Status at freeze:** partly done (2026-11-26: zones re-measured, unchanged; 2026-11-28: BASELINES column on `632bfc5` in via the retrain; herding sim not re-measured, batched close-out row; **user decision 2026-12-01: Downtown zones keep the 0.3 margin rule, the lists re-measured on branch `zones-remeasure` go into the next sim batch**; 2026-12-01: the `zones-remeasure` lists merged on branch `batch-1201`)

`megamek_gym/sim/passive_opponent_starts.json` (`tools/analysis/princess_start_hexes.py`) and every BASELINES column were measured while the sim's Princess ranked the RL legal-move list; since the candidate-path merge (2026-11-26) she ranks Java's own candidates, and the ultra-rough hex of BattleForce 2 costs 2 MP. Re-measure the zones (`build --write`) and read the scoreboard on the new sim before comparing new runs with old cells. Not done in the merge. *(2026-11-26: they predate the pilot-damage merge as well — pilot hits / KOs / deaths, aimed shots, the END-phase game end, the base piloting roll in every fall tolerance — not re-measured there either.)* *(2026-11-26, zones part done: re-measured on master `632bfc5`, which has both merges, with the `2222747` design (Downtown 10 / 20 tie streams per stationary hex, other boards one; raw cells `runs/princess_starts_632bfc5/`): all 112 cut lists unchanged, so the data file is not rewritten; Preta south gap 0.31 and UrbanMech south 0.29 still sit on the 0.3 margin. The scoreboard part is the [scoreboard retrain](2026-11-25-scoreboard-retrain.md) on `632bfc5`.)* *(2026-11-27: the herding merge `aca1cfc` changes her play again (game-hash gate: 244 of 296 random-policy games and 58 of 64 long games differ in play); not re-measured — once, in the batched close-out row, after the remaining ports.)*

**File:** [2026-11-26-princess-candidate-paths.md](2026-11-26-princess-candidate-paths.md)

<a id="b-231"></a>
## B-231: Princess's spot action

**Status at freeze:** proposed (2026-11-25)

Java's Princess declares a `SpotAction` in the firing phase (`FireControl.getSpotAction`, `Princess.java:1157, 1200`); a spotting unit takes +1 on its own attacks that round (`PhysicalAttackAction.setCommonModifiers`, and the weapon to-hit's spotting term). The sim never sets `Unit.spotting` (the to-hit terms read it, set only by cross-validation). Seen: Java's UrbanMech spots in 14 of 120 physical decisions of the melee fixture. Size first: share of Java firing phases with a spot action per unit, from a firing-report field or a hook line.

**File:** [2026-11-25-princess-melee-choice.md](2026-11-25-princess-melee-choice.md)

<a id="b-234"></a>
## B-234: Java reference cells: re-collect with `cockpit_hit`

**Status at freeze:** proposed (2026-11-26)

Every stored Java record predates the bridge's final-unit `cockpit_hit` flag (megamek `a8b6100c77`): a crew death from a cockpit critical and one from six pilot hits are one ending class (`outcome_parity.end_cause` merges them). Re-collect the six Woodland cells (1,000 / 1,300 games, the reference-cells protocol, bridge `pilot-bridge` or its merge) to split pilot from cockpit endings and to pin the sim's pilot deaths separately; the same run gives fresh pooled cells at the current Java.

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-236"></a>
## B-236: Fire-exchange replay: run the end-of-phase roll loop on Java's dice

**Status at freeze:** proposed (2026-11-26)

`tests/sim_validation/fire_exchange.py` stubs `Game._resolve_pending_psrs` (falls are outside weapon fire) and compares the queue and its assembled target with Java's records; the rolls, the fall (direction, damage, criticals), the roll to avoid pilot damage and the consciousness rolls are not replayed there (they are in `test_val_get_up.py` / `test_val_leg_loss.py` / `test_val_pilot.py`). Run the real loop inside the `_java_dice` context with Java's PSR, fall-facing, hit-location, critical and `crew_rolls` records queued, and compare the falling unit's final state too. Test-only.

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-237"></a>
## B-237: Auxiliary enemy-position target when the enemy is immobile

**Status at freeze:** proposed (2026-11-26)

With pilot damage an enemy can be unconscious when the RL unit moves first: `aux_valid` is 1 (the target is its unchanged hex) while the predicted-reply block predicts nothing for an immobile enemy (`pred_reply.enemy_legal_moves`; `test_pred_reply.py::TestEnvBlock::test_info_fields` pins the exception). Decide whether the auxiliary head should be supervised on those trivially known hexes (opt-in feature, not a default). **User / ML decision.**

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-238"></a>
## B-238: Pilot hits from the ejection after an ammo explosion: sim above Java

**Status at freeze:** proposed (2026-11-26)

Six-cell reading after the pilot-damage merge (2026-11-26, third addendum): in games the RL unit's ammo explosion ends, its pilot takes 3.73 hits in that round in the sim vs 2.73 in Java (Locust; Hunchback 3.23 / 2.76, Jenner 3.61 / 3.17, Trebuchet 3.01 / 2.86, UrbanMech 2.79 / 2.94); the explosion's two hits are certain, the rest is the automatic ejection's roll (`(target − roll) // 2` when missed by 2+). Its target formula is Java's per record (`test_val_pilot.py`), so the candidate is the state at the ejection (prone, unconscious after the two hits: +3, head structure lost, landing hex). Cheapest arm: the sim's ejection targets per game vs Java's `crew_rolls` `eject` records in a re-collection of the Locust cell. Carries most of the Locust RL pilot-hit excess (+9 %).

**File:** [2026-11-26-pilot-damage.md](2026-11-26-pilot-damage.md)

<a id="b-240"></a>
## B-240: Lanes × threads for the retrain workloads (box calibration)

**Status at freeze:** proposed

2026-11-24/25 calibration was on Trebuchet Woodland; the sim step has grown 7–26 % since, Locust / Jenner cells are 91–95 % sim

**Result so far:** `tune_lanes.py` Locust Grasslands 8×2 / 8×1 / 10×2 / 6×2 + Hunchback BF2 8×2 / 8×4 / 8×1, ~55 min on the idle box (entry §6); change `.env` only at ≥ 5 %

**File:** [2026-11-26-training-efficiency.md](2026-11-26-training-efficiency.md)

<a id="b-243"></a>
## B-243: Skid output selection in C (paved boards)

**Status at freeze:** —

Postponed 2026-11-29 until after the open-board retrain (user). On paved boards `_search_outputs` runs the Java-order search a second time with `accepted_out` and selects the walk / run outputs in Python (`outputs()`, `_SkidFactors`, the bridge-run rule, the `run_floor` stand-ins): `enumerate_moves` 3.0 ms per call for a Locust on BattleForce 2, 1.3 ms on Downtown, against < 1 ms on open boards. Plan: both searches and the selection in one C call returning only the chosen outputs; per path node the skid factor (parent's factor × that step's odds, same multiplication order as `skid_probability`) and the bridge-run flag are prefix-incremental; decline to the Python body on anything not reproduced. Same gates as [2026-11-29-compiled-selection-and-jumps.md](2026-11-29-compiled-selection-and-jumps.md), plus paved cells in the timing.

<a id="b-244"></a>
## B-244: Box timing of the compiled pathfinder

**Status at freeze:** proposed (2026-11-26)

Workstation 3.10 numbers; the box's 3.12 speeds the Python remainder, not the C search (estimate Locust BF2 ~1.7× instead of 1.9×)

**Result so far:** One Locust lane, compiled vs `MEGAMEK_PURE_PYTHON_PATHFIND=1`, after deployment; ~20 min

**File:** [2026-11-26-fast-pathfinding.md](2026-11-26-fast-pathfinding.md)

<a id="b-245"></a>
## B-245: Downtown cells out of recipe comparisons until the skid port

**Status at freeze:** proposed (2026-11-28); **user decision pending**, director recommends yes

The skid readings (2026-11-28) put Locust, Preta, Trebuchet and Hunchback Downtown in branch (B) against Java and the Jenner under a caveat (15 % Java push-offs, outcomes agree). A recipe change read on those cells is read on a sim without a rule that decides 15–35 % of Java's games.

**Result so far:** Compare recipes on Woodland, Desert Mountain 2, Grasslands and BattleForce 2 only until the Skid rule row is done and the Downtown re-read is in. UrbanMech Downtown is unaffected by the skid (0 % push-offs) but is the known never-met standoff.

**File:** `2026-11-28-skid-cells.md`

<a id="b-248"></a>
## B-248: Tooling friction from the 2026-11-28 close-outs

**Status at freeze:** proposed (hold lifted 2026-11-28; was on hold — user decision 2026-11-27, implementation)

(a) `survey_table.py` takes one `--seed`, so a seed-sensitive cell (Hunchback Downtown two-seed mean) is edited by hand: add `--mean-seeds`. (b) `outcome_parity._sim_board` resolves boards relative to the working directory ("Unknown embedded board" from a scratch dir). (c) the skid analyses live in scratch scripts only: a small `tools/analysis/skid_parity.py` makes the post-port re-read one command. (d) sim games at the round cap record `rounds` 41 against Java's 40. (e) eval JSON keeps the eval seed under `args.seed`, not at the top level. See also the row "outcome_parity: label Java's push off the board".

**File:** `2026-11-28-skid-cells.md`, `2026-11-28-locust-downtown-parity.md`

<a id="b-249"></a>
## B-249: Infrastructure (not experiments), parked with the user 2026-11-27

**Status at freeze:** parked; the user's to schedule

(a) Box outbound-firewall hardening: deny outbound except what the project needs; needs the user's read-only check of the current firewall first, rules and procedure then go into the private box record, never the repo. (b) Claude Code sandboxed runtime for this project while keeping box work possible: install `bubblewrap` + `socat`, a `sandbox` settings block with ssh / box commands excluded, then test. (c) Box adoption of the compiled pathfinder: the user writes the Dockerfile change (`2026-11-26-fast-pathfinding.md` "Adoption on the box"); gate run once in the box image first.

<a id="b-251"></a>
## B-251: Validation: Java state corpus + two-sided comparators (legal moves, to-hit / LOS / fireability)

**Status at freeze:** proposed (2026-11-28)

The Java comparisons cover the states their authors arranged (pristine, dry open ground, Woodland) and run one way (no Java move missing). Audit M2, the suite's own validator on 36 stored Java games: Java-only end states in 10 of 602 observations (9 prone on pavement / on a building hex / pilot out), sim-only in 114; pristine probes carry 2,366 sim-only end states nothing counts. The water +1 was found this way (8,136 to-hit numbers from 320 carried games, no JVM). (a) **now**: copy today's full-observation records out of the session scratchpad (`skid/java`, `skid/probes`, `ac10/java`, `water/m2`, `stall`) to `runs/java_corpus/ce1c938d5f/`; (b) `outcome_parity.py --keep-obs` (units, firing report, sampled packed legal moves with Java's pre-filter verdict); (c) `tests/sim_validation/corpus.py` comparators, both directions, exact, compared / skipped counts; (d) `tests/test_java_corpus.py` on a checked-in slice ≤ 3 MB, residual classes pinned by state class and cause, one seeded-error control per comparator. ~8–10 h, ~40 JVM min once (≈ 1,200 `dual` games, six units, five boards), unit suite +30–60 s; no bridge change. Write on master after the `skid-rule` / `princess-unmoved` / `water-cover` merges.

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-252"></a>
## B-252: Validation: RL legal-move list differences on whole-game states (leads from the audit)

**Status at freeze:** proposed (2026-11-28)

Not diagnosed (skid-rule `e851b09` sim against 36 stored Java dual games): a prone Locust on BattleForce 2's bridge deck is offered the single stay move by Java for the rest of the game (every other path `building_collapse`; 10 observations, 2 games), the sim 397–462 end states; a prone Jenner on pavement lacks 24–35 Java end states (3 observations); units on a Downtown building hex after a skid: Java-only 438 end states in 4 of 24 observations, sim-only in 24 (includes Java's unit-inside-a-building states); a prone unit with an unconscious pilot in depth-1 water: Java 82 end states, the sim 1; pristine Trebuchet probes: sim-only end states from 24 of 30 depth-1 water starts on BattleForce 2 (167) and from 28 of 376 dry starts on both boards (47), Java's verdicts `run-prohibited` / `building_collapse`. Classify each with the corpus comparator (rule difference, bridge filter, declared skid boundary, probe artefact) before changing anything. Scripts: session scratchpad `audit/` (`val2.py`, `classify2.py`).

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-254"></a>
## B-254: Both-scripted Downtown after the skid port

**Status at freeze:** proposed (2026-11-28)

The parity gate's first table (2026-11-28, integrated `55be2c4`): with both sides scripted, Trebuchet / Preta / Hunchback / Locust Downtown stall less in the sim than in Java (CAP −14.8 / −16.8 / −11.3 / −6.8; Preta WIN +16.0); before the skid port the Locust read the other sign (DRAW +32.6). The skid-rule re-read covered the Princess arm only. Candidate: where the port stops short of Java (skid into a building or a unit: 0.3–1.1 such stops per sim game in these groups, `rolls skid_*_building / _unit`). Split the dual games by skid stop (`outcome_parity.py gate --out` keeps the sim records; Java's `obs_cap` records via `physical_split.py`), sim only first.

**File:** [parity_accepted.json](parity_accepted.json)

<a id="b-255"></a>
## B-255: Parity gate first table: unattributed cells

**Status at freeze:** proposed (2026-11-28)

Two (B) groups of the first accepted table have no measured cause: Princess Hunchback Downtown (DRAW +6.2, (A) on the skid branch, (B) on the integrated tree; the MoveToContact pocket stall presumed) and both-scripted UrbanMech Downtown (stall +6, no water). Re-read both after the `princess-mtc` merge before anything else; if Hunchback goes (A), the cause was MoveToContact.

**File:** [parity_accepted.json](parity_accepted.json)

<a id="b-256"></a>
## B-256: Validation: behaviour diff of a port against its base, by state class

**Status at freeze:** proposed (2026-11-28)

Five of the day's findings were changes outside a port's declared scope (prone meks on roofs, reach channels and walk paths on paved boards, reply-block inputs, observation LOS on the standing table, `end_cause` 0x0110). `tools/validation/behaviour_diff.py <base-ref>`: base tree (git archive, subprocess) and working tree on one generated grid (`unit_los` / `compute_to_hit` over hex pairs × standing / prone; `enumerate_moves` over hexes × facings × pristine / gyro / hip / prone; the observation by channel), differences reported by state class; the entry lists the classes it intends. Plus `tests/data/game_hashes.changed.json` on a behaviour branch (cells expected to differ, asserted exactly) so the unit suite is green before the batched re-record. ~5 h, no JVM, 2–5 min per branch. Master after the merges.

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-257"></a>
## B-257: Speed gate: paired per-step timing against the base ref

**Status at freeze:** proposed (2026-11-28)

The skid port slowed paved boards (review: 1.25–2.4×; `e211acb` took Locust Downtown 12.4 → 8.6 ms) and no entry records the pre-port figure. `game_hash.py time --against <base-ref>`: both trees interleaved in one invocation, compiled pathfinder, 4 paved + 2 open cells, ratio of medians; ≥ 1.10 on a cell is stated in the entry. ~2 h, 3–5 CPU min per branch. Master after `skid-rule`.

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-258"></a>
## B-258: Validation: sim self-consistency properties (no JVM)

**Status at freeze:** proposed (2026-11-28)

Where two code paths answer one question nothing compares them: weapon fire draws the line at true heights, the observation / reach / cover reward / RL fire gate read the standing table (rows of 2026-11-28 above). `tests/test_self_consistency.py` on seeded states: those lines agree or the differing state classes are pinned; the RL list's success probability = Princess's for the same path; every offered move, dice forced to succeed, ends on its offered hex and facing. ~3 h, unit suite +15 s. Master after `water-cover`.

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-259"></a>
## B-259: Validation: Princess score terms per ranked path, on every board (bridge change)

**Status at freeze:** proposed (2026-11-28)

The unmoved-enemy port's enemy-damage term is pinned only through rank: `rl.debug.paths` writes rank and expected damage, not the score map. Per-decision Princess fixtures hold 43 BattleForce 2 and 80 Downtown decisions of 727 (paths), 0 of 2,212 (herding), and drop `MoveToContact` decisions. megamek: `Princess.rlPathsDump` writes the score terms (~20 lines, recompile, both repos); recollect with BattleForce 2 / Downtown / parked-enemy decisions (~30 JVM min); terms compared exactly, `MoveToContact` a counted class. ~4 h. Master after `princess-unmoved`.

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-260"></a>
## B-260: Port bookkeeping: "where the port stops" in the entry template, `unported` counters in the sim

**Status at freeze:** proposed (2026-11-28)

The skid port's unported neighbours (skid through a unit, roof collapse, bridge-deck fall height, movement-phase game end) were listed in review, and sized only then (124 unit stops in 13,834 failed checks). `TEMPLATE.md` sections "Where the port stops" / "Side effects outside the rule", filled before review; `Game.unported[name]` incremented at each stop-short branch (skid into a building / unit, hull breach, underwater weapon, roof collapse, movement-phase end) and reported per cell by `outcome_parity.py`. ~2 h. Master after `skid-rule`.

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-261"></a>
## B-261: Validation: outcome-parity panel on fields that mean the same on both backends (bridge change)

**Status at freeze:** proposed (2026-11-28)

The fire-rate counter read Java's `getBaseShotsLeft()` (rounds in a destroyed bin) against the sim's zeroed bin: 72 % of a +12.7-point gap. With the bridge writing usable shots or a `destroyed` flag (row above), one replayed dual game with an injected destroyed torso in `test_val_decision_state.py`, and the panel computed from the Java record and from the sim replay of the same game equal. ~2 h + bridge, +20 s validation. Master after the merges. (The memory row "Validation suite memory: one at a time on the workstation" above is the audit's item 9: a disk cache per task keyed by megamek class hash, ~3 h.)

**File:** [2026-11-28-validation-gap-audit.md](2026-11-28-validation-gap-audit.md)

<a id="b-263"></a>
## B-263: Princess's collapse rule: validity pinned per shared path

**Status at freeze:** proposed (2026-11-29, batch-final review)

`princess_paths.will_building_collapse` (MoveToContact port) is pinned through ranked sets, not per path. Review scripts compare Java's and the sim's verdict on every path both hold (session scratch `mtc/val2.py`, `val3.py`, `val4.py`; copy into `tools/validation/` when taken up): Downtown Locust seed 0 round 6 has 28 of 285 shared paths disagreeing, likely path identity (a different path to the same end state crossing another roof), not the rule. Make it a fixture test with the disagreements pinned by decision and cause.

<a id="b-264"></a>
## B-264: Princess's fall-tolerance fallback is a stand-in

**Status at freeze:** proposed (2026-11-29, batch-final review)

When no path passes `validatePaths` Java ranks her long-range list unvalidated; the sim's fallback for the fall-tolerance (0.75) case is a stand-in, not a port of what Java ranks there (review finding, not measured). Collect real-Princess decisions in which every unit path fails the tolerance and compare the ranked list.

<a id="b-265"></a>
## B-265: Roof path identity among tied paths (RL legal list)

**Status at freeze:** proposed (2026-11-29, legal-list-fixes review)

On Downtown roofs the RL list and Java keep different paths among those tied for an end state (607 flips in the Java state corpus; pinned as `ROOF_PATH_IDENTITY` / `DOWNTOWN_ROOF_JAVA_ONLY`, `test_val_downtown.py`, `test_val_skid.py`), which changes the collapse and skid verdict of the end state. Port Java's tie order on roof hexes or show it is the search order of `LongestPathFinder` there.

<a id="b-266"></a>
## B-266: Princess's paths lack the prone-start water-roll and bridge-run rules

**Status at freeze:** proposed (2026-11-29, batch-final review)

The RL legal list got both on 2026-11-29 (`test_legal_list_fixes.py`: `TestProneWaterRoll`, `TestBridgeEntry`); her own enumeration and validation (`princess_paths`) did not (Java: `PathRanker.java:459`, `:211`; `PathEnumerator.java:329`). Size it on the state corpus's Princess decisions before porting.

<a id="b-267"></a>
## B-267: Bridge-run rule applied after the path choice (RL legal list)

**Status at freeze:** proposed (2026-11-29, legal-list-fixes review)

Java rules a run onto a bridge off pavement out after choosing the one path per end state; the sim applies the rule before the choice. Measured, not adopted (state-corpus entry, addendum 2): mask-exact 92.73 → 92.82 %, BattleForce 2 84.50 → 84.91, sim-only 16,268 → 16,182, Java-only 17,869 → 17,880. Patch: session scratch `legal/o/bridge_after_selection.patch`. A behaviour change on BattleForce 2: batch it with the next sim-fix batch, not during a retrain.

<a id="b-268"></a>
## B-268: Queue inbox: hold the next queue file until a deploy is done

**Status at freeze:** proposed (2026-11-29)

Friction reported while preparing the open-board retrain: the inbox daemon starts the next YAML the moment a lane frees, so a deploy planned between two queue files (the Jenner file after a speed-up) needs manual timing. Option: a `hold` marker (file or key) the daemon waits on, released by the deploy step; `experiments.py status` shows the held file.

<a id="b-269"></a>
## B-269: Env-worker startup on the box: ~7 minutes before the first update

**Status at freeze:** proposed (2026-11-29)

The open-board retrain's 8 lanes x 38 envs (304 workers) took ~7 minutes at load ~200 before the first update. Measure what each worker builds at start (board load, pristine LOS table ~2-5 s per board per process, move tables, compiled-module import, torch import) and whether it can be built once per lane and shared (fork after build, a cached LOS table on disk keyed by the board file's hash) or staggered across lanes.

<a id="b-273"></a>
## B-273: Java-order search ties at the BattleForce 2 deck

**Status at freeze:** proposed (2026-12-01)

After the deck-to-water fix (2026-12-01), 15 Java (hex, facing) the sim offered before (on sim-only variants) are missing in one corpus state recorded three times (`ce1c938d5f/water/bridge_deck.json.gz` obs 0 / 2 / 5, a Locust *under* the bridge at (2, 6), elevation -1, state class `under-bridge`, which the sim seats on the deck: the Java-order search keeps a path that turns in the start hex first at 5 end states, and the own-mass collapse filter drops it), and 5 Java variants of 2 prone-Locust states are carried at another (MP, hexes). Same tie order class as `M-deck` / `M-variant` path identity: the sim's Java-order queue is not Java's at the water and the bridge (docs/sim-status.md "Skidding"). Proposed: find where the queues diverge on that state (a Java PriorityQueue trace of the RL list's search, megamek `rl.debug.paths`-style dump).

**File:** [2026-11-29-buildings-and-paved-boards-scope.md](2026-11-29-buildings-and-paved-boards-scope.md) (addendum 2026-12-01)

<a id="b-274"></a>
## B-274: Paved batch P0–P4: release BattleForce 2 for retraining before the buildings port

**Status at freeze:** proposed (2026-11-29, scoping)

All six Princess BattleForce 2 parity groups read A; the board has no building. Residue: hull breach (`F-breach` 475 of 10,108 fire states, 4.7 %; the attributed cause of the one flagged both-scripted group), the deck residual (`M-deck` 41 decisions), skid into a unit (Locust: 16 of 600 games), path identity (declared). P1 hull breach with a bridge `breached` field (megamek worktree) 10–14 h, P2 deck residual 3–4 h, P3 skid into a unit 8–10 h (if U6; **done 2026-11-30 on branch `skid-into-unit`**, [entry](2026-11-30-skid-into-unit.md): 167 of 174 Java moves exact on Java's dice, the rest left out by cause), P4 one hash re-record + gate read 2–3 h; then BattleForce 2 is frozen and every buildings step must leave its hash cells IDENTICAL. 17–33 agent-hours, 1–1.5 days with two or three agents. Fallback R0: retrain on master as it is. Supersedes the timing of row 'Hull breach in depth-1 water'.

**File:** [2026-11-29-buildings-and-paved-boards-scope.md](2026-11-29-buildings-and-paved-boards-scope.md)

<a id="b-275"></a>
## B-275: Java stalls when a skid charge pushes an unmoved unit off the board

**Status at freeze:** proposed (2026-11-30)

`processSkid` resolves the piloting rolls of a charged unit that has not moved at once (TWGameManager.java:4589-4594); when the charge displaced it off the board that unit has no hex and `resolvePilotingRolls` throws a NullPointerException (:17662-17663) inside the movement packet: the game stalls and the harness times out (seen once in 280 collected games: BattleForce 2 Locust / Locust seed 12 of `tools/validation/skid_unit_states.py`). The sim removes the unit and plays on. Options: leave it (rare, a harness crash, not a rule), or guard it on the megamek side (a Java change to the harness's copy; not a rule port).

**File:** [2026-11-30-skid-into-unit.md](2026-11-30-skid-into-unit.md)

<a id="b-276"></a>
## B-276: Skid into a unit: the displacement cases not ported

**Status at freeze:** proposed (2026-11-30)

Flagged per move (`unported` / `skid_unported`, outcome-parity `rolls["skid_<side>_unported"]`), none in 280 Java games: a displacement over a drop of more than one level (Java `doEntityFallsInto` with the "was charged" roll, TWGameManager.java:9216-9228; the sim falls as the skid's own drop — goes with the row "Fall heights the hull-breach port left unchecked"), a domino (a unit in the hex a displaced unit enters, :9265-9282, 9351-9462: multi-unit only), and the turn of an RL unit that stepped aside from an opponent's skid while opponents are still to move (Java moves it next; the sim asks the RL side after all of them: 1 vs N only, Future Goals item 5).

**File:** [2026-11-30-skid-into-unit.md](2026-11-30-skid-into-unit.md)

<a id="b-278"></a>
## B-278: Skid into a unit: a Java move displacing a unit from depth-1 water

**Status at freeze:** proposed (2026-12-01, skid-into-unit review)

`Mek.isLocationProhibited` (Mek.java:4317-4321) bars a standing mek in depth-1 water from a displacement into deeper water; ported (review fix F4) and pinned by a synthetic rule test on Downtown (7, 7) → (7, 8), but no move of the 174-move Java fixture reaches it. Add a `skid_unit_states.py` scenario with the unit in the way on Downtown (7, 7) and a skid line toward (7, 8) (needs megamek `rl-skid-charge-log`, a JVM collection), and replay it on Java's dice.

**File:** [2026-11-30-skid-into-unit.md](2026-11-30-skid-into-unit.md)

<a id="b-282"></a>
## B-282: Buildings: a skid across a roof checked for collapse

**Status at freeze:** proposed (2026-12-01)

`processSkid` checks the building under every skid hex for collapse under the load (`checkForCollapse(roof, nextPos, true)`, TWGameManager.java:4744-4750; a load above the CF on a floor above the ground collapses the hex and drops its units); the sim does not. A unit only reaches a roof the collapse filter lets it onto, so mostly a skid from a roof onto a lower-CF roof. Port with B3 / B5 (collapse with occupants above the ground: falls, `getAFFATarget`).

**File:** [2026-12-01-buildings-b2.md](2026-12-01-buildings-b2.md)

<a id="b-283"></a>
## B-283: Buildings: phase-end building damage after the firing / physical phases

**Status at freeze:** proposed (2026-12-01)

B2 ports `applyBuildingDamage` at the end of the movement phase only (TWPhaseEndManager.java:117); after the firing phase the sim still collapses a hex the moment absorbed fire takes its CF to 0 (`firing.apply_damage`, a unit in the basement crushed since B2, collapse damage and falls not applied) where Java collapses it at the phase end with damage from the phase CF (:27799-27870). B5.

**File:** [2026-12-01-buildings-b2.md](2026-12-01-buildings-b2.md)

<a id="b-284"></a>
## B-284: Buildings: a moving fall into a building hex

**Status at freeze:** proposed (2026-12-01)

Java's `doEntityFall` keeps a unit's elevation when it falls into a building hex below the top (newElevation, TWGameManager.java:24502-24505): a unit failing a roll on a step onto a roof falls *inside* (the corpus's one arrival by a fall, a backward step across an elevation change). The sim seats it on the roof; it forbids the backward elevation-change step that causes it in Java (movement.py), so the case does not arise yet. B3 (2026-12-01) ports the fall for moves from inside (`game_psr.moving_fall_from`: `doEntityFallsInto` from `lastElevation`, the destination's `BLDG_ELEV` and basement, `doEntityFall`'s seating); for a street start it comes with the row 'the floor rule for a unit at elevation 0'.

**File:** [2026-12-01-buildings-b2.md](2026-12-01-buildings-b2.md)

<a id="b-285"></a>
## B-285: Buildings fixture: skid moves the raw records do not identify

**Status at freeze:** proposed (2026-12-01)

`tools/validation/building_states.py` identifies a skid's move from Java's records alone; 5 of 64 skids into a building leave several skid lines and 3 have another roll before the skid (counted, not replayed). A collection that stores the action (`dual_collector` `action_taken`, as `skid_unit_states.py`) closes them; also 1 arrival left out for an ammunition explosion inside a fall's critical hit (Java writes the critical record after the explosion's dice).

**File:** [2026-12-01-buildings-b2.md](2026-12-01-buildings-b2.md)

<a id="b-287"></a>
## B-287: Buildings: the floor rule for a unit at elevation 0 (default search)

**Status at freeze:** proposed (2026-12-01, B3)

`MoveStep.isMovementPossible` reads a building hex's *floor* as the destination altitude while the entity's own elevation is 0 in climb mode (MoveStep.java:3170-3179) -- a unit on the street as much as one inside. B3 ports it in the inside search; the default search (and `_pathfind.c`) still read the roof: (a) a backward step from the street onto a roof of height <= 2 is Java-legal (destination altitude = floor = the street) with the 'moving backwards over an elevation change' roll (SharedUtility.java:533-548; MovePathHandler.java:3460-3492, a failure falls in the hex left) -- **423 Java legal moves in 119 of 3,199 street decisions of the raw Downtown games** (`runs/java_corpus/4df46c5cb8/raw`, measured 2026-12-01), all Java-only in the sim; (b) from a roof more than 2 levels up (a Locust / UrbanMech that climbed 2 -> 4) every step onto another building hex and every turn is impossible (the floor is more than 2 down), where the sim lets it walk on (a part of the sim-only `M-building` entries, unmeasured). Port: per-call cost / elevation-difference tables for an own elevation of 0 (both forms read the tables passed in), the backward roll's factor in the search's success probability (a mirrored C change: exhaustive equivalence tests of `batch-1201`), the roll and its fall at execution (row 'a moving fall into a building hex'). Downtown only. 6-10 h.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-288"></a>
## B-288: RL list: prone search from GET_UP, backward pass to run MP (default search)

**Status at freeze:** proposed (2026-12-01, B3)

Java's RL list starts a prone unit's searches from the GET_UP path (RLBotClient.java:1811-1821) and runs the backward pass to run MP with its run-prohibited paths competing in the node deques (:1677; `BackwardStep` makes them illegal only afterwards); Princess starts from the empty prone path and runs the backward pass to walk MP (PathEnumerator.java:289-298). The default search uses Princess's prone seeding for the RL list's Java-order pass and caps every backward pass at walk MP. In the inside search (B3) both are needed for the 2,660 inside probes to be exact (seeded controls `test_prone_search_from_the_prone_start`, `test_backward_pass_capped_at_walk`); the default search may lose the same path identity (`M-superset`, `M-prob`, `M-path`). Measure on the corpus with the default search changed; a mirrored C change. 4-8 h.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-289"></a>
## B-289: Jumps: Java's one path per node with illegal steps competing

**Status at freeze:** proposed (2026-12-01, B3)

Java's jump search is a `ShortestPathFinder` (one path per (hex, facing), replaced only by a strictly better one, Java's queue order); `MovePath.performIllegalCheck` makes a step illegal *after* the legality filter (a step into a building taller than jump MP + elevation, a turn in one too; a step off the shortest line), the illegal path stays in the search and the filter then reads it as a ground step (up / down limit 2). An illegal path can take a node a legal one would have had, so a landing facing is missing (inside probes: the UrbanMech at (12, 1) and (2, 4)). B3 ports this for jumps from inside (`inside.jump_search`); the default `_enumerate_jump_moves` reaches any landing hex by any geodesic chain (`M-jump-path`, `M-roof-jump`). Port the same search for every jump and measure the two mechanisms. 4-6 h.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-290"></a>
## B-290: Java state corpus: building state for the checked-in slice

**Status at freeze:** proposed (2026-12-01, B3)

The corpus fixture (`tests/data/java_corpus_states.json.gz`, megamek ce1c938d5f) keeps no building state (basement types, CF, rubble), so the comparator reads the board file; after B3 the 662 `M-inside` entries left are in 7 decisions whose lists depend on that state (2 fit Java's list exactly with a one-deep basement under the unit; one is exact in `tests/data/building_states.json.gz`, which has it). Slice the 4df46c5cb8 corpus (bridge-fields: `bld` per observation) into the fixture, read `bld` in `compare_moves` (`building_states.apply_state`), re-pin. **Review of B3 (2026-12-01):** the B3 re-pin (`6cf0c0c`) did not only lower counts: it added sim-only residual classes (the 7 states' variants the sim now offers under the board file's building state; `M-path` +34), and only 3 of the 7 states are verified against a state that has Java's buildings (2 with a one-deep basement under the unit, `skid/dt_locust_1:15` in the building fixture); the other 4 are attributed to the missing state without a check. This row closes them: every `M-inside` entry either exact or with a verified cause. 2-3 h.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-291"></a>
## B-291: Buildings: Java collection for the rules of moves from inside that only rule tests pin

**Status at freeze:** proposed (2026-12-01, review of B3)

B3's execution of a move from inside (`game_movement._inside_move_steps`) and its searches carry rules no stored Java record reaches -- no executed exit in the 157 B2 games passes through another building hex: the **wall roll at a distance > 1 and its damage** (`passBuildingWall`, TWGameManager.java:27565-27629), the **distance modifier** of the building roll (Entity.java:8844-8856; no probe reaches 3 hexes inside), the **backward elevation-change roll and its fall** (MovePathHandler.java:3460-3498), the **roof collapse check** of a step onto a roof (:3561-3566, TWGameManager.java:27658-27672), the **basement roll on entering** a building hex on the ground (:2464-2474), and **`inside.end_stacking_ok`** (`Compute.stackingViolation` from inside, MoveStep.java:801-809). Each is a rule test with a control (`TestMovesThroughBuildings`, `TestInsideSeededErrors`). Proposal: a scripted dual-bot Java collection on Downtown (`dual_collector`, action stored) that (a) seats a unit inside a building whose neighbouring ground-floor hexes have known basements (`inject_state`, B0) and walks it through two and more building hexes forward and backward, prone and standing, so the walls, the distance modifier, the backward roll and the basement rolls are made on Java's dice; (b) probes with the enemy adjacent to the building and inside it on the ground floor and in the basement, so `isEnemyIn` and `stackingViolation` from inside are read off Java's lists. Replay with `test_moves_replayed_on_javas_dice`. 4-6 h.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-292"></a>
## B-292: Speed: mirror `inside.py` in `_pathfind.c` before Downtown training

**Status at freeze:** proposed (2026-12-01, review of B3)

B3's searches from inside a building (`megamek_gym/sim/inside.py`: `search`, `jump_search`, `possible_steps`) are Python only; the compiled pathfinder covers the default search. In the game-hash games the Locust Downtown cell went from 6.0 to 10.6 ms per step (reviewer's timing, `b3rev/time_*.txt`; not a clean A/B: the B3 games differ, units stay inside longer and leave by other paths). Measure on the same states (e.g. the 2,660 inside probes, RL list and Princess's paths) before deciding; if the inside search is a material share of a Downtown training step, mirror it in C with the exhaustive equivalence tests and branch coverage used for `_pathfind.c` (random searches from inside every building hex, every basement state, prone / standing, both passes) and the game-hash gate in both forms. Before any Downtown training run on B3. 1-2 h to measure; 8-12 h to mirror.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-293"></a>
## B-293: Princess's lists from inside: fixture and the 4 residual decisions

**Status at freeze:** proposed (2026-12-01, review of B3)

Review of B3 (2026-12-01, [entry](2026-12-01-buildings-b3.md) addendum): 400 real-Princess Locust Downtown games (megamek main's `rl.debug.paths` dump, Java's building state of the round's observation; scratch collection) give 429 decisions with her unit inside; her enumerated set is Java's in 427, the ranked set in 413 (12 of the rest rank the long-range list, B7). Left: (a) the sim's paths step onto the roof above the RL unit inside its building hex where Java has none (`Compute.isEnemyIn` with the RL unit's elevation / height inside, or the hex's state; 1 decision, 7 paths); (b) `validatePaths` keeps 6 fewer of her paths from inside than Java (2 decisions of one game, enumeration exact: the fall tolerance on the building / backward rolls of those paths?); (c) a `NoPathToDestination` decision where Java's list is her prone stay alone (1). Make the collection a checked-in fixture (`princess_path_states.py` keeping `bld` per decision, `--compact`), add the class to `test_princess_candidates.py`, close (a)-(c) on Java's source. 3-5 h.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-294"></a>
## B-294: Locust Downtown excess caps (gate DRAW / CAP flagged in both arms)

**Status at freeze:** proposed (2026-12-01, review of B3)

Review of B3 (2026-12-01, entry addendum F6), new Java records with a per-observation capture (150 games per start pair and arm) against the sim's: the lock-in (skid into a building -> collapse filter -> stand to the cap) is Java's too (29 of ~40 rounds inside in Java's capped games), but the sim has more: Princess arm caps 16.1 vs 10.5 %, failed skids that end inside a building 30.1 vs 24.2 % (z +3.3, same skids per game), decided games 14.6 vs 11.5 rounds; dual arm caps 25.3 vs 16.0 %, skid share equal (25.4 vs 24.6 %), capped given a unit inside 48.9 vs 35.1 %, capped with no unit ever inside 10.1 vs 4.5 %. Next: (1) per failed skid, Java's and the sim's start hex, facing, direction, distance and stopping hex (roll log `building_events` / the skid record) to find why the sim's Princess-arm skids enter buildings more often -- where they run (Princess's path choice on pavement) or the skid itself; (2) for games with a unit inside, rounds inside per stay and how stays end (stand-up attempts, exits, collapse) per arm; (3) the street caps: game length split by distance and line of sight. Fix only with a Java-cited cause.

**Result so far:** -- **B4 (2026-12-01):** no longer flagged in either arm (dual DRAW / CAP +6.5 / +7.2 -> +0.8 / +1.1; Princess +3.2 / +4.3 -> -2.0 / -1.2): fire with a unit inside drawn from its own height and Princess's building attack were the candidates; not attributed further

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-295"></a>
## B-295: Buildings: Java collection of displacements into buildings

**Status at freeze:** proposed (2026-12-01, review of B2)

No stored Java record has a unit *displaced* into a building hex (by a skid into it or a domino), so B2's `passBuildingWall` on a displacement, the collapse check after it and the level-aware `stackingViolation` at execution are covered by rule tests only: the review's seeded errors (wall modifiers 0, stacking level-blind) pass every replay. A dual-bot Downtown collection that drives skids at units standing next to buildings (scripted `skid_unit_states.py`-style, action stored) would pin them on Java's dice.

**File:** [2026-12-01-buildings-b2.md](2026-12-01-buildings-b2.md)

<a id="b-296"></a>
## B-296: Buildings: dice order when several hexes collapse at once (1 vs N)

**Status at freeze:** proposed (2026-12-01, review of B2)

Three orders the sim does not reproduce, each reached only when units in more than one hex collapse in the same step: `applyBuildingDamage` walks a `HashMap` of buildings (TWGameManager.java:27799-27870), a whole-building collapse its hexes in the building's coordinate order, and `collapseBasement` / `collapseBuilding` sort the units by Java's elevation comparator. In 1v1 at most one unit per hex is inside, so no game today; port with 1 vs N (Future Goal 5) and a fixture of such a collapse.

**File:** [2026-12-01-buildings-b2.md](2026-12-01-buildings-b2.md)

<a id="b-298"></a>
## B-298: Buildings B5: collapse with occupants, rubble

**Status at freeze:** proposed (2026-11-29, scoping)

`Board.collapse_building` leaves occupants untouched; Java damages them by floor in 5-point clusters, drops those above ground, destroys those in a basement (BuildingCollapseHandler.java:392-552) and rolls for entering rubble (11 rubble rolls in 157 corpus games). Observation planes must follow a collapse. Pins: Java collapse duels with injected CF (B0). 8–12 h, after B2.

**File:** [2026-11-29-buildings-and-paved-boards-scope.md](2026-11-29-buildings-and-paved-boards-scope.md)

<a id="b-299"></a>
## B-299: B5: the firing phase's CF-0 collapse at the phase end (one flag after B4)

**Status at freeze:** proposed (2026-12-01, B4)

Since B4 the firing phase ends with `applyBuildingDamage` (`Game._apply_building_damage`) and building damage is `firing.damage_building_at`, which still collapses a hex at CF 0 at once (`Board.damage_building(..., collapse=True)`): with `collapse=False` there the collapse would come at the phase end on its occupants (B2's `_collapse_building_hex`), as Java's. Until then a unit inside a hex that falls to CF 0 mid-phase loses its absorption for the rest of the phase and is re-seated on the rubble without the collapse damage. Pins: the 2 hold-duel phases B4 leaves out for a collapse (`tests/test_buildings_fire.py`, `fire_exchange` buildings mode skips phases with a Java collapse). Downtown only.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-300"></a>
## B-300: A single punch rolls two 2d6 in Java

**Status at freeze:** proposed (2026-12-01, B4 reading)

`TWGameManager.preTreatPhysicalAttack` rolls `pr.roll` for every physical attack and, for any `PunchAttackAction`, `pr.rollRight` too (TWGameManager.java:28484-28488, 28595-28599); a right-arm punch is resolved on the second roll. The sim's punch at a unit rolls once (`melee.declare_physical_attack` since batch-1201; `melee._resolve_punch` on buildings-b4); B4's building attack rolls both. Every die after a single punch is shifted against Java's stream (all boards; the punch at a unit is rare: Princess's left kick wins most ties). Read in the source; check on a Java melee trace with a punch (roll log `physical_attacks`), then port in `declare_physical_attack`.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-302"></a>
## B-302: `reach.py` / `reply.py` line-of-sight planes for units in buildings

**Status at freeze:** proposed (2026-12-01, B4)

The reach and reply blocks read the flat standing table (`los_block`, `has_los`) for hypothetical positions; for a unit inside or on a roof the line differs (B4 draws fire from the unit's own elevation). Observation features, not rules (U2 / U3 of the scope).

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-303"></a>
## B-303: B4 validation gap: damage to a building on the line (partial cover) never compared to Java

**Status at freeze:** proposed (2026-12-01, B4 review)

B4 ports `firing.cover_building_hex` / `los.java_los`'s `dmg_cover` (`WeaponHandler.handlePartialCoverHit`, WeaponHandler.java:1444-1535: a hit on the partial cover damages the cover's building), but no recorded Java phase has an intervening building giving the target cover: the B4 hold duels' cover hits are all short-building cover (the target's own hex). Case: a hold duel on Downtown with a building between the units that gives the target partial cover (fire_exchange buildings mode), every hit's building and CF compared. Seeded control: `cover_building_hex` returning the target's hex instead of the line's building. Raised by the B4 review.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-304"></a>
## B-304: B4 validation gap: hits from below never exercised

**Status at freeze:** proposed (2026-12-01, B4 review)

The HIT_BELOW table (`firing._BELOW`, a shot inside a building from a lower level, ComputeToHit) is ported but no Java phase of the B4 duels or corpus has it (the above table is exercised). Case: an upper-floor target shot from a prone attacker inside the same building (Downtown hold duel on Java's dice). Seeded control: BELOW mapped to ABOVE. Raised by the B4 review.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-305"></a>
## B-305: B4 validation gap: Princess's punch at a building unvalidated on Java's dice

**Status at freeze:** proposed (2026-12-01, B4 review)

`melee.building_attack_options` / `resolve_building_attack_decl` are exact on 21 dumped real-Princess choices, all kicks: her punch at the building (two 2d6 rolled, the arm's damage to the CF) has no Java record. Case: a Princess unit beside a building with the RL unit inside, legs unable to kick (hip / leg actuator gone, or the building out of the kick's level range) and arms free, on Java's dice with the roll log. Seeded control: the punch's second 2d6 not drawn (the dice stream shifts). Raised by the B4 review.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-307"></a>
## B-307: Princess's both-inside line has no Java ground truth

**Status at freeze:** proposed (2026-12-02, buildings-on-batch review)

`buildings-on-batch` gives Princess's line of sight (`los_as_they_stand`) Java's line through the building (`LosTable.effects_inside`, `thruBldg`) when both units' tops are inside a building (`tests/test_princess_los_state.py::TestInsideBuildings`), but the test compares the sim with its own `los.java_los(..., both_inside=True)`, not with Java: no stored real-Princess decision has both units inside. Collect real-Princess decisions with both units inside a building (a Princess unit and the RL unit seated inside one building by `inject_state`, `rl.debug.paths` dump: her per-path line / damage terms) and compare her rank inputs. With B7 (Princess at buildings). 2-4 h.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-308"></a>
## B-308: RL list legality: re-judge the moves carried on another path

**Status at freeze:** proposed (2026-12-02, buildings-on-batch review)

`tests/test_rl_list_legality.py` counts the judged legal moves whose (end state, MP, hexes) the sim still offers on another path apart (`ANOTHER_PATH`: 164 + 46 on BattleForce 2 since the rl-list-legal fix, 1 on Downtown since buildings B2 -- the 1448 -> 1447 case, topup `downtown_locust_locust_s1_6` state 20, (8,10) f2 now via (6,10), (7,10) at 0.722). Those paths have no Java verdict: re-judge them with Java's path judge (`tools/validation/path_legality.py`, megamek `rl-path-judge`) and pin them as legal / illegal by cause. At B8 (Downtown re-record). 1-2 h.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-310"></a>
## B-310: RL physical: attacks on building hexes with no opponent inside

**Status at freeze:** proposed (2026-12-06, buildings merge)

Java lets a mek punch / kick the `BuildingTarget` of any adjacent building hex (PunchAttackAction.java:290-296, KickAttackAction.java:289-295), occupied or not; the RL options (`melee.rl_building_options`) list only the building of an opponent *inside* it (the target Princess's rule takes). Left out: an empty building hex and the building under an opponent standing on its roof (taking that hex to CF 0 collapses it under the unit at the phase end). Decide with the learned melee step's action design (`docs/melee-step-design.md`): which targets the step offers; port then as options keyed by hex.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-311"></a>
## B-311: Java ground truth for the RL unit's physical attacks at buildings

**Status at freeze:** proposed (2026-12-06, buildings merge)

The RL side's attacks on a building and on a unit inside the same building (absorption ceil(phase CF / 10), a punch's absorbed part / a kick's remainder to the building, a miss's damage to the building; TWGameManager.java:11702-11784, 12023-12093) are read from the source only: the RL client never declares a physical attack (`RLBotClient.calculatePhysicalTurn` returns null) and Princess never attacks a unit inside (she attacks the building), so no stored record reaches the absorption path; the building attacks themselves share Princess's validated declaration / resolution (`test_buildings_fire.py::TestPrincessBuildingAttack`). A role-swapped replay cannot reach the unit-inside case. Since the merge review (2026-12-06) Java pins the pieces Princess's own calls reach (`tests/test_buildings_same.py`, real-Princess games inside one building): the to-hit modifiers of an attack on a unit inside the same building through her both-punches score (`odds_a`, the "target in a building hex" +1, PhysicalAttackAction.java:171, 205) and the range rule through her skip of a unit a floor away (`Compute.effectiveDistance`, PhysicalCalculator.java:288). Still from source: the RL unit's own declaration and its resolution on a unit inside (the punch / kick absorption asymmetry, a miss's damage). Needs an RL physical-declaration action in `RLBotClient` (megamek; the learned melee step's bridge part needs it anyway, `docs/melee-step-design.md`), then a collection of adjacent units inside one Downtown building on Java's dice.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-312"></a>
## B-312: Physical dice convention: building attacks draw Java's rolls, unit attacks only the used ones

**Status at freeze:** proposed (2026-12-06, buildings merge review)

`melee.declare_building_attack` draws Java's 2d6 per declared roll (a single punch rolls twice, TWGameManager.java:28590-28594; a kick once), `melee.declare_physical_attack` only the rolls the attack uses (no `pr.rollRight` for a single punch, TWGameManager.java:28531-28537). The odds of every roll are Java's; the order of the dice stream after a single punch differs between the two kinds in the same phase, so a seeded physical phase with both kinds is not Java's draw order. Decide one convention (Java's draw order for both, with the replay fixtures' dice routing adjusted) or document the split in `docs/sim-status.md`. Raised by the buildings-merge review (F5).

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-313"></a>
## B-313: Physical attacks inside buildings: open cases

**Status at freeze:** proposed (2026-12-06, buildings merge review)

Unverified against Java, raised by the buildings-merge review (F6): (a) a mek inside a one-level building and a mek on the roof of the same hex (distance 0, `Compute.effectiveDistance` 0 + the elevation term only when both are inside) -- the sim offers no attack at distance 0, Java's `PhysicalAttackAction.toHitIsImpossible` and the punch / kick elevation checks were not traced for it; (b) `plain_expected_damage` of an RL unit's attack on a unit inside the same building is P(hit) x damage, without the building's absorption ceil(phase CF / 10) that resolution takes off (the expected-damage reward's term). Case (a): a seated two-unit state on Downtown and the dump; case (b): decide whether the reward's term should subtract the absorption. (c) weapon fire between two units inside one building on different floors: the to-hit range and the resolved damage at range read `firing.effective_distance` since the review fixes, while the fire plan's damage term (`best_firing_plan`'s `dist`) and Princess's aimed-shot threshold stay on the hex distance -- Princess's estimate path (`WeaponFireInfo.computeExpectedDamage` -> `Compute.getExpectedDamage`, Compute.java:3460-3640) was not traced for it, and no Java duel has two units a floor apart (case: a hold duel of `building_fire.py` with the units on different floors of group 20). Observation side: no feature tells inside from roof (user decision U2, row 'User decisions before the paved / buildings work').

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-314"></a>
## B-314: Parity gate: `dual__preta_v_preta__citydowntown` LOSS gap on 150 Java games

**Status at freeze:** proposed (2026-12-06, buildings merge review)

Since buildings B2 the group's LOSS gap is -4.0 (sim − Java, unflagged) on 150 Java games, moved -5.3 away from Java while WIN / DRAW / CAP moved toward it; at this n the gap is within noise, and recording the accepted table on the integrated tree bakes it in. Resolve with ~600 Java games of the cell (`outcome_parity.py`, `parity_sources.json` + `reference build`), then re-read the gap. Raised by the buildings-merge review.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-315"></a>
## B-315: `obs_los_gap.py`: the rule's line for two units inside one building

**Status at freeze:** proposed (2026-12-06, buildings merge review)

`tools/analysis/obs_los_gap.py` reads the rule's line of sight from `LosTable.los_at` at `firing.unit_top` heights for every pair, while the fire rule draws the line for two units inside a building with Java's `LosEffects` through it (`firing.unit_los_full` -> `LosTable.effects_inside` / `los.java_los`, `thruBldg`). For such pairs the tool's 'rule' column is not the rule: count them, then read them through `firing.unit_los`. Raised by the buildings-merge review.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-316"></a>
## B-316: Fire-exchange replay: a missed shot's to-hit number is never compared

**Status at freeze:** proposed (2026-12-06, buildings merge review fixes)

`tests/sim_validation/fire_exchange.py` matches Java's *hits* to the sim's declared shots by weapon name and to-hit number (`_set_java_rolls`); Java's missed attacks (`phase.misses`) are read only for a cluster salvo's building damage, so a to-hit number that differs on a shot that missed in both, or a weapon the sim declares and Java did not (or the reverse) when it misses, passes every hold duel. Found by the buildings-merge review fixes: the floor-apart duel's small laser (Java TN 12 at effective distance 3, the pre-fix sim 8) replayed clean; `tests/test_buildings_same.py::TestFloorDuel` compares the (weapon, to-hit) multiset per attacker and phase for that duel only. Making it the replay's own check needs Java's roll log to carry every attack: on the seven B4 duels the multiset matches on six, while `same_building_apart` logs only the hits (round 1: the Hunchback's AC/20 and one medium laser, the Trebuchet's one SRM 6; its heat after the phase, 1, says all four of its weapons fired, as the sim declares) -- find which handler path leaves a miss out of `RollLog` (megamek `rl/RollLog.java`), then add the check to every duel and rerun `test_val_fire_exchange.py`, `test_buildings_fire.py`; any duel it breaks is a finding.

**File:** [2026-12-01-buildings-b4.md](2026-12-01-buildings-b4.md)

<a id="b-317"></a>
## B-317: Buildings B6 / B7: roof residue and Princess at buildings

**Status at freeze:** proposed (2026-11-29, scoping)

B6: jumps off a roof from the real elevation (`M-roof-jump` 1,878 in 27 states, 21 probes), the 1,342 sim-only 'run via / to a building' entries of `M-building` in 94 Locust decisions (cause unread; Locust probe from B0), Princess's building hazard term (BasicPathRanker.java:1531-1555, not in the sim). 8–12 h. B7: her decoration search into buildings, her own unit inside, the leveling target (likely stays declared). 10–16 h. Neither gates the Downtown hand-over if the six Princess groups read A after B5 (B8: hash re-record for Downtown cells, gate, timing, 4–6 h).

**File:** [2026-11-29-buildings-and-paved-boards-scope.md](2026-11-29-buildings-and-paved-boards-scope.md)

<a id="b-318"></a>
## B-318: B7 note: decorations from inside filtered after the search

**Status at freeze:** proposed (2026-12-01, B3 re-review)

Follow-up of the B3 re-review (2026-12-01, [entry](2026-12-01-buildings-b3.md) addendum 'Follow-ups'): `princess_longrange.decorate` takes the default decoration search's results (planned without the steps' elevations) and drops afterwards every path through a step `isMovementPossible` refuses at Java's elevation (`inside.judge_steps`). That can lose a legal path: in the search a refused path may have beaten it at its node (`candidateIsWorseThanTopOfStack` relaxes against the top of each node's deque), and the legal path was never kept, while Java never sees the refused path at all (`MovePathLegalityFilter` does not expand it, MovePathLegalityFilter.java:55-95), so its node keeps the legal one. Fix with B7: refuse those steps inside `_decoration_search` at expansion time (the step's elevation in the queue entry, as `inside.search`), then drop the post-filter. Not seen on a decision yet (no fixture of her decorations from inside; the 12 long-range decisions of the B3 review's 429 are not compared). Part of B7's 10-16 h.

**Result so far:** --

**File:** [2026-12-01-buildings-b3.md](2026-12-01-buildings-b3.md)

<a id="b-319"></a>
## B-319: Corpus entry correction: no mek walks into a building from the street

**Status at freeze:** proposed (2026-11-29, scoping)

`2026-11-29-java-state-corpus.md` mechanism 1 says 'verified for entry: a mek entering a building hex from ground level in climb mode takes the floor (MoveStep.java:3168-3178)'. Those lines set the altitude the movement-possible tests read; the step ends on the roof and is illegal above a rise of 2 (0 legal of 2,730 such steps in Java's own lists). Mechanism 10 inherits it. Amend the entry's cause column; no count changes. ~0.5 h.

**File:** [2026-11-29-buildings-and-paved-boards-scope.md](2026-11-29-buildings-and-paved-boards-scope.md)

<a id="b-329"></a>
## B-329: Reach no-contact cap draws (Preta vs Hunchback)

**Status at freeze:** proposed (2026-12-04)

50 of reach's 234 cap-40 draws keep the Snub-Nose and are mostly no-contact (`hidden`); 26 are still drawn at 160 rounds, against 8 / 2 such draws in the pred / oracle arms ([2026-12-03-preta-arm-loss-and-cap.md](2026-12-03-preta-arm-loss-and-cap.md)). Question: where do the two units park, from which starts, and does the reach arm lack an engagement behaviour the reply information supplies? Cheapest arm: viewer replays of the seeds in `runs/analysis/arm_loss_1204/run1_reach_*` (kept-arm cap draws), positions per round. Workstation, eval-only, ~1 h.

**File:** [2026-12-03-preta-arm-loss-and-cap.md](2026-12-03-preta-arm-loss-and-cap.md)

<a id="b-333"></a>
## B-333: A prone RL unit can rarely choose to stay down

**Status at freeze:** **user decision (action space)**

Pre-existing property of the action space, measured in the review of branch `obs-los-rule` (2026-12-06): `env.build_hex_move_lookup` maps each (hex, facing) to one move, and a get-up move ending at the stay's (hex, facing) replaces the stay's entry, so the stay (mp 0, prone) is not selectable whenever such a get-up exists. Greedy games, 150 each: stay not selectable in 50 of 69 prone decisions (Hunchback Woodland `sb1202`), 64 of 89 (Hunchback BattleForce 2 `sb1130`), 22 of 55 (Preta Desert Mountain 2 `sb1202`). The Java env's lookup has the same rule (read from code, not run). Options: keep the stay's entry when it competes with a get-up (the agent then cannot get up facing that way without turning), or a posture dimension / a separate stay action.

**Result so far:** Staying down is a real tactical option (a prone mek is +1 to hit beyond one hex and loses no MP or roll to a get-up); the decision is the action space's, not the observation's -- under `obs_los_rule` the observation already shows the hex in the posture of the move the lookup selects.

**File:** [2026-12-06-obs-los-gap-and-cap80-column.md](2026-12-06-obs-los-gap-and-cap80-column.md)

<a id="b-338"></a>
## B-338: Scope correction: a unit that can jump is not locked in a building

**Status at freeze:** proposed (2026-11-29)

The buildings scope (section 1) lists the Jenner among the units locked in wherever twice their mass + 10 exceeds the CF. Inside probes: of its 74 such hexes a prone Jenner gets the stay alone in 9 and jumps out of 65 (Java's collapse filter reads only the landing hex of a jumping path); the Locust and the UrbanMech are locked in all 74 of theirs. Amend the scope and B2 / B3 ("start inside: stay / get-up only until B3" is wrong for the Jenner). ~0.5 h.

**File:** [2026-11-29-bridge-fields-and-breach.md](2026-11-29-bridge-fields-and-breach.md)

<a id="b-339"></a>
## B-339: Bridge: building state in the terminal observation

**Status at freeze:** proposed (2026-11-29)

8 of 14 building collapses in 157 Downtown games happen in the game's last phase: they are in the terminal observation's roll log (`collapse`, `collapse_damage`) and in no board state, because the terminal observation has an empty board. Add `final_buildings` / `final_rubble` beside `final_units` (megamek branch `rl-building-fields`, observation only) when B5 needs end states. ~1 h.

**File:** [2026-11-29-bridge-fields-and-breach.md](2026-11-29-bridge-fields-and-breach.md)

<a id="b-340"></a>
## B-340: Corpus: the sim side's heat sinks at the volley

**Status at freeze:** proposed (2026-11-29)

`compare_plan` builds the attacker from the last observation before the volley, taken before the last mover's move; a sink lost in between (a fall) shows as a heat-capacity difference: 15 in the 460-game set, 9 of them on units never submerged (outside the breach class). The firing report now carries the volley's `exposure` and breached-sink count; adding the destroyed-sink count to it (bridge, one field) would close the class. ~1 h.

**File:** [2026-11-29-bridge-fields-and-breach.md](2026-11-29-bridge-fields-and-breach.md)

<a id="b-341"></a>
## B-341: Fall heights the hull-breach port left unchecked: bridge deck, collapsed bridge, a skid's drop

**Status at freeze:** proposed (2026-11-29)

Java measures a fall to the floor of the hex (`doEntityFallsInto`, TWGameManager.java:8962-8984): the port took that for a fall on entering a hex (42 Java falls with the hex left in the record replay exactly). Three callers keep their old heights: a fall in place on a bridge deck (Java: deck elevation + water depth, so a mek falling on the BattleForce 2 bridge takes the damage of a fall to the river bed; the sim: 0), a collapsed bridge, and a skid's drop of more than two levels. Collect get-up failures of a unit injected prone on the deck (2, 6) and a skid over the drop pairs; replay with `breach_replay`. ~3 h.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-342"></a>
## B-342: Breach roll after a kick or weapon damage, on Java's dice

**Status at freeze:** proposed (2026-11-29)

In 460 stored Java games every breach record follows a piloting roll: weapon fire reaches a wet location only in underwater combat (not ported) and dual-bot games have no kicks, so the roll after such damage is pinned from source only (`test_hull_breach.py::TestDamagePath`). Needs a physical-phase dice replay (`fire_exchange` is weapon fire only) and fixtures with a real Princess beside a unit, both standing in depth-1 water (a kick from the bank lands on the punch table); the weapon case comes with the underwater weapon rules. ~5 h.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-343"></a>
## B-343: Recovery walk after a mid-move fall: water entry and exposure per hex

**Status at freeze:** proposed (2026-11-29)

After a fall and a successful get-up in the same move the sim walks toward the destination with `_greedy_walk_toward`, which rolls no water-entry roll and sets no exposure per hex (only at the end of the move); Java gives the player a second movement turn with every step's checks. Older than the breach port; with it a bare leg walked through water on the recovery leg is checked only if the walk ends in water. Count how often the recovery walk crosses water in BattleForce 2 play before porting. ~2 h for the count.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-344"></a>
## B-344: P4 after the hull-breach review: re-record the game-hash references and the parity accepted table

**Status at freeze:** proposed (2026-11-29)

The port changes seeded games on BattleForce 2 and Downtown only (17 of 37 random cells, 4 of 8 long cells; every open-board cell IDENTICAL). The references and `parity_accepted.json` (recorded on `55be2c4`, older than master) are to be re-recorded once, on the integrated tree, from a clean commit, both pathfinder forms identical. ~1 h.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-346"></a>
## B-346: Ammunition explosion: damage transfer and its own critical roll

**Status at freeze:** proposed (2026-11-30)

The sim's ammunition explosion marks the damage off the bin's location and stops (`firing._apply_critical_choice`): no transfer inward of what the location cannot hold, no critical roll for the structure damage. Java sends it through `damageEntity` like any internal damage (`TWGameManager.explodeEquipment`, `:24240-24268` → `TWDamageManager`), where it transfers (CASE aside) and rolls criticals; the hull-breach check is made per location of that chain, in the sim for the bin's location only. Cheapest arm: the heat-phase explosion fixtures of `test_val_heat.py` / `test_val_template_gaps.py` read for the armor of the next location inward after an explosion larger than the location's structure. ~3 h.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-347"></a>
## B-347: Game end during the movement phase: Java checks victory in the END phase only

**Status at freeze:** proposed (2026-11-30)

The sim ends the game in the middle of the movement phase when a fall or a hull breach destroys a side (`Game.step`: `_check_game_end` after the RL move, after the opponents' moves and after the phase's piloting rolls, `game.py:371-395`; `_move_all_opponents`, `game_movement.py`). Java calls `gameManager.victory()` only when the END phase ends (`TWPhaseEndManager.java:290`) and in END_REPORT (`:317`); the MOVEMENT case (`:109-125`) has no victory check, so the round is played out: the other units move, the firing and physical phases run (nothing to attack), and the heat phase can still destroy the survivor (shutdown is not death, an ammunition explosion is) — a DRAW in Java, a WIN / LOSS in the sim. The firing- and physical-phase version of this was ported 2026-11-25 (`game.py`, the comment on the END phase). Cheapest arm: count, in the stored outcome-parity sim records, games that end in the movement phase with the survivor above its ammunition-explosion heat; then let `step` play the round out. ~2 h. Listed as unported under the skid port (`Port bookkeeping` row); this row gives it a home.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-348"></a>
## B-348: Kick / punch halving under water reads the hex, not the location status

**Status at freeze:** proposed (2026-11-30)

`melee._location_wet` derives WET from the hex and the prone flag; Java reads `Entity.getLocationStatus(loc)`, which is state (`Unit.loc_status` since the hull-breach port). They differ for a unit a skid carried into water in the same round (no exposure until its next move ends) and for a BREACHED location (status −1, not WET: Java does not halve). Cheapest arm: switch `_location_wet` to `loc_status == WET` and replay the physical-phase fixtures (`test_princess_physical.py`); a breached-leg kick needs a Java record (none stored: dual-bot games have no kicks). ~1 h for the switch, the Java record with the physical-phase replay row.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-349"></a>
## B-349: The sim's fall on a step of a walk: MP, movement type, facing

**Status at freeze:** proposed (2026-11-30)

Found by the move replay of the hull-breach review (38 Java falls on a walk's first step into water, `tests/test_breach_replay.py::TestMoveReplay`, set aside there by name). (1) MP used at the fall: the sim counts the hex costs only, Java the step's cumulative MP with the turns before it (20 of 38 differ, by 1-3 MP): the MP left for the recovery get-up. (2) Movement type: the sim calls every move that fell on a step a walk; Java keeps the step's type (1 of 38: an UrbanMech's run, Java `MOVE_RUN`): run heat 2 vs 1 and +2 vs +1 on its own shots that round. (3) Facing: the sim's fall turns the unit from the facing the move began with, Java from the facing at the step (not in the stored record; the replay takes the die that gives Java's hit-table side). Cheapest arm: carry the per-step MP and facing of the path into `_resolve_movement_psrs` (the path record has the hexes; turns need the facing sequence) and replay the 38. ~3 h.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-351"></a>
## B-351: A leg lost in this phase lowers the walk / run MP at once in the sim, at `applyDamage` in Java

**Status at freeze:** proposed (2026-11-30, review)

Java marks a location destroyed in this phase `ARMOR_DOOMED` (`Entity.destroyLocation`, Entity.java:12495-12498) and turns it into `ARMOR_DESTROYED` only in `Entity.applyDamage` (Entity.java:7394-7419); `isLocationBad` needs `ARMOR_DESTROYED` (Entity.java:4190-4193), so `BipedMek.getWalkMP` / `getRunMP` still count the leg until then. The sim's `Unit.walk_mp` / `run_mp` read `loc_destroyed` at once. Where it shows: `_stand_up`'s retry condition after a failed get-up whose fall blows off a leg (`mp_spent + stand_cost > unit.run_mp`, run MP already 1) against Java's `continueTurnFromFall` (`entity.mpUsed < entity.getRunMP()`, MovePathHandler.java:1084-1089, run MP still the undamaged one; `applyDamage` comes after, :1094); also any other read of the MP inside the phase of the loss (the movement type of the move that lost it is fixed separately, `mp_before`). Verified from source 2026-11-30 (the review of `hull-breach-run-damage`); no stored Java log checked yet. Cheapest arm: count the stored get-up falls that blow off a leg with MP left (breach episode fixture + the corpus) and replay one through the retry branch; then decide between reading MP off `locs_lost_this_phase` and leaving it. ~3 h.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-352"></a>
## B-352: `outcome_parity`: `leg_round` can exceed `rounds`

**Status at freeze:** proposed (2026-11-30, review)

`GameRecorder.finish` (tools/validation/outcome_parity.py:358-392) indexes the final state as round `final_round + 1`, so a leg lost in the last round reports `leg_round = rounds + 1` (seed 278 of the Trebuchet Princess cell on `hull-breach-run-damage`: rounds 5, opponent `leg_round` 6; also `crippled_round` / `first_dmg_round` by the same index). Readers that compare `leg_round` with `rounds` (e.g. "a leg lost before the last round", `test_outcome_parity.py::TestSim::test_a_legged_princess_plays_on`) must know the convention. Cheapest arm: document the index in the record or report the last round itself; check the panel quantities that use these fields on Java and sim alike (no gap changes if both sides share the convention). ~1 h.

**File:** [2026-11-29-hull-breach.md](2026-11-29-hull-breach.md)

<a id="b-356"></a>
## B-356: Princess's cached enemy weapon range

**Status at freeze:** proposed (2026-11-30)

`BasicPathRanker.calculateDamagePotential` returns 0 when `distance > getOwner().getMaxWeaponRange(enemy)` (:383-387), a value cached per entity id in `FireControlState.weaponRanges` (`Princess.java:444-447`) and cleared only in `initFiring` (`Princess.java:2848`); `Entity.getMaxWeaponRange` counts only `isReady()` weapons (not `usedThisRound`) and gives a `BipedMek` no floor of 1. A 0 cached after the enemy fired everything it has (between its fire and the next `initFiring`) zeroes the enemy's estimate on every path of her next move. Fits the rank-residue case R1 (`bridge` Trebuchet seed 4 round 9: every rank +4.2 = the enemy's whole estimate, adjacent paths included); not shown. Cheapest arm: a collection of the `bridge` scenario with `MEGAMEK_RL_DEBUG=paths,physk` — the `[rl-phys-state]` line already logs `erange` (cached) next to `erange0` (uncached); then port the cache's lifetime if it is the cause. Workstation + JVM, ~2 h.

**File:** [2026-11-30-princess-los-state.md](2026-11-30-princess-los-state.md)

<a id="b-357"></a>
## B-357: Observation `has_los`: Java's floor table

**Status at freeze:** proposed (2026-11-30)

Java's observation `has_los` per legal move is `LosLookupTable` (standing meks on hex *floors*, `LosEffects.prepLosAttackInfo`; ObservationBuilder.java:957-960); the sim's observation reads its `LosTable` (meks on hex *surfaces*). On the raw Java corpus 105 of 9,769 (destination, enemy) pairs with a water hex have a line in the sim and none in Java (BattleForce 2 15, Downtown 90), never the reverse. Princess reads the floor table since 2026-11-30 (`princess.java_table_los`); the observation, `reach.py`'s planes and the cover gate do not. Distinct from 'Observation / reward line of sight on true heights' (current heights; this is the standing table itself). Changes the observation: batch with the next retrain. Pin: the corpus pairs. Half a day.

**File:** [2026-11-30-princess-los-state.md](2026-11-30-princess-los-state.md)

<a id="b-358"></a>
## B-358: Java's LOS tables are not rebuilt after a collapse

**Status at freeze:** proposed (2026-11-30, review of the Princess LOS port, F1)

Java's `LosLookupTable` is built once per Princess at her first `getLosLookupTable` call and never rebuilt (`RLPrincess.java:87-92`; a new Princess per game, `RLGameRunner.replacePrincess`), and the RL client's (`RLBotClient.getLosTable`, :604-608, observation `has_los`) once per JVM, kept across resets. After a building or bridge collapse Java's Princess still ANDs `calculateLOS` with the pre-collapse table (`BasicPathRanker.getCachedLos`, :350-375), and the observation reads it alone; the sim reads `game.los_table`, a `LazyLosTable` of the current terrain (`princess.java_table_los`, the observation). They differ only on pairs a collapse opened (old table: no line, current terrain: a line) — Downtown, after a collapse. Port: a per-game copy of the table as first built (Princess: the terrain at her first moved-enemy ranking; the observation: the pristine board), read by `java_table_los` and the observation; pin with a Java game with a collapse and `rl.debug.paths` (her expected damage on paths whose line the collapse opened). Also applies to the row above (observation `has_los`). Small whole-game effect expected (collapses are rare outside Downtown). Workstation + JVM, half a day.

**File:** [2026-11-30-princess-los-state.md](2026-11-30-princess-los-state.md)

<a id="b-360"></a>
## B-360: `inject_state`: armor of a unit the RL client does not own

**Status at freeze:** proposed (2026-11-30)

The bridge refuses `armor` / `internal` for Princess's unit (owner-only keys), so a Princess decision with a location at 0 armor that is not destroyed can only be waited for in natural games; the water-hazard pin worked around it with `destroy_locations` (a destroyed location also reads as no armor) and start hexes in the water. A server-side armor injector like the existing ammunition / crew / placement hooks (`RLBotClient.setServer...Injector`) would let fixtures put her in a chosen damage state: the hazard term on a standing two-legged unit with one bare leg in the pond (not in the 4,878 collected decisions: Java's Princess keeps such a unit out of the water), fire control and morale on chosen armor states. megamek test hook only, no stock behaviour. ~2 h.

**File:** [2026-11-30-princess-water-hazard.md](2026-11-30-princess-water-hazard.md)

<a id="b-361"></a>
## B-361: Dependent arm's armor after a side-torso loss: every reader

**Status at freeze:** proposed (2026-11-30)

When a side torso is destroyed the sim destroys and blows off its arm (`firing._destroy_location`, Java `Entity.destroyLocation`'s dependent location, Entity.java:12558-12560) but leaves the arm's armor and structure in the unit (`Unit.armor`) and so in `to_obs_dict`; Java's observation reports `ARMOR_DESTROYED` (−3) for it (`Mek.getArmor` / `getInternal` of a blown-off location, Mek.java:1771-1776, 6305-6309). Readers that see the stale arm (read 2026-11-30): **the agent's observation** (`observation.py` per-location armor / internal fractions and the destroyed flag, :349-363, and the per-unit summary :1504-1511), **the reward** (`reward.py` armor / internal totals :30-32 — the arm's armor is never paid as damage — and the per-location internal map of `LocationDestruction` :175-177), **Princess's facing bias** (`princess._armor_bias`, Java `FacingDiffCalculator.getBiasTowardsFacing`: the arm's armor instead of −3 on its side), her morale damage level (`princess_morale.damage_level` limbs count, reads `Unit.armor`) and anything else reading `armor` / `internal` without `loc_destroyed`. The water hazard reads the `blown_off` list since 2026-11-30 (`princess_hazard.bare_locations`, review F1 of the hazard branch). Fix in one place (zero / −3 the dependent arm when it is blown off, as `firing.py` does for a limb blown off by a critical roll) and check each reader against Java; it changes the agent's observation and reward, so it goes with a batched sim update and the retrain. Cheapest arm: count the side-torso losses with an armored arm in the gate's games (how often each reader differs), then the fix with a Java trace of a side-torso loss. Sim only, ~2 h.

**File:** [2026-11-30-princess-water-hazard.md](2026-11-30-princess-water-hazard.md)

<a id="b-367"></a>
## B-367: Desert standoff re-read with firing control / melee

**Status at freeze:** proposed (2026-12-04)

The Desert go-round loses in the exchange, not the walk ([2026-12-04-desert-engage-value.md](2026-12-04-desert-engage-value.md): `hybrid` beats `latch`, decided-game win share 50–61 %). Question: once the agent controls fire / melee, does going round to the parked Princess still lose? Cheapest arm: `engage_value.py --opp-starts all --skip-unstalled` `hybrid` arms on the first firing-control / melee checkpoints of UrbanMech and Hunchback Desert, read on the standoff subset. Workstation, ~25 min, after those checkpoints exist. Prediction: still Δ(W − L) ≤ −5.

**File:** [2026-12-04-desert-engage-value.md](2026-12-04-desert-engage-value.md)

<a id="b-371"></a>
## B-371: UrbanMech disarmed standoff

**Status at freeze:** proposed (2026-12-04)

In the UrbanMech open-board cells 59–71 % of the draws no cap ends (160 rounds) are both units in sight with nothing that reaches: Small Lasers only (AC/10s dry or destroyed) at 4+ hexes, or no usable weapon on either side at range ≤ 3, for 120 rounds ([2026-12-04-scoreboard-cap80.md](2026-12-04-scoreboard-cap80.md)). Question: who keeps the distance (the agent, Princess, both), and would a kick by the agent (melee, Future Goal 1) end the adjacent disarmed games? Cheapest arm: viewer replays of the S-idle seeds of `runs/analysis/cap80_1204/rec/run1_*urbie-{grass,grassew,woodland}*` (`sidle.py`); eval-only, workstation, ~1 h. Prediction: the agent holds the distance in the Small-Laser games (its reward pays no approach); the adjacent games are both units prone / legged. Relevant to the melee step's evaluation.

**File:** [2026-12-04-scoreboard-cap80.md](2026-12-04-scoreboard-cap80.md)

<a id="b-376"></a>
## B-376: Draw-plateau screen for a longer budget

**Status at freeze:** proposed (2026-12-06)

[Budget 6M](2026-12-04-budget-6m.md): the end-of-training *win* slope did not predict which cells gain from 6M (ρ 0.10 over eight cells), but Locust Desert — the one cell that gained decisively (+16.7) — was the one whose training *draw* share was still falling fast at 3M (−0.19 / M; every other chosen cell ≥ −0.04). Question: over all 30 + BattleForce 2 scoreboard cells, which have a draw slope ≤ −0.1 / M in the last fifth of training, and do they share Locust Desert's shape (late plateau exit)? Cheapest arm: the event files of the `sb1202` / `sb1130` runs, `exposure_readings.load_scalars`, no training; any flagged cell is a candidate for a per-cell 6M arm. Workstation, < 1 h.

**File:** [2026-12-04-budget-6m.md](2026-12-04-budget-6m.md)

<a id="b-377"></a>
## B-377: First-mover counterfactual with the reply oracle

**Status at freeze:** proposed (2026-12-04)

Moves-first exposure cannot be read from stored records: Princess as second mover closes and kicks, the policy as second mover opens range, so the first mover's own hex is not separable ([exposure readings](2026-12-04-exposure-readings.md) B). Eval-only arm: per RL-moves-first decision of frozen Locust Woodland / Trebuchet flat checkpoints, Princess's reply (`sim/reply.py`) and both fire-plan expectations plus adjacency / her kick option for the chosen hex vs the best of the policy's top-k hexes by the same score; reports how often and by how much a different first-mover hex avoids her closing. Descriptive bound of a positioning lever only (frozen policy, Princess-specific reply: a diagnostic per the design rule). Predicted: a top-k hex lowers E_in + her kick expectation by ≥ 1 point in ≥ 30 % of Trebuchet flat moves-first decisions. Workstation, a few hours.

**File:** [2026-12-04-exposure-readings.md](2026-12-04-exposure-readings.md)

<a id="b-381"></a>
## B-381: RL expected-melee term under `reward_mode: expected` (user decision)

**Status at freeze:** proposed (2026-12-04)

Every scoreboard checkpoint trains with `reward_mode: expected`, which charges Princess's expected kick / punch (`opp_melee_expected`) to the RL side but has no term for the RL unit's own: measured, the missing term (the same quantity for the RL unit at the same moment) is 0.08 (Preta) to 0.49 (Hunchback) reward units per episode on the flat / BattleForce 2 classes, 0.7–1.4× the charged term except the Preta, ≤ 0.04 on Desert — present today too, not only with an RL melee step. A learned melee step trained under this reward is paid for her kicks and not for its own expected ones (only through `LocationDestruction` / outcome). Options for the user: add the symmetric term with the step, switch the step's arms to `reward_mode: actual`, or keep as is (design doc reward question). No experiment until decided.

**File:** [2026-12-04-melee-baseline-arms.md](2026-12-04-melee-baseline-arms.md)

<a id="b-384"></a>
## B-384: Exact memo inside the reply planes' plan search

**Status at freeze:** proposed (2026-12-05)

The predicted-reply (and oracle) step is 66–92 % Princess's fire-control plan run per candidate hex both ways ([2026-12-05-pred-reply-followups.md](2026-12-05-pred-reply-followups.md) B); inside it `los._intervening` is walked three times per to-hit call (`compute_los`, `compute_terrain_modifier`, `compute_partial_cover`) for the same ghosted attacker / target pair across every weapon, facing and twist (~1/3 of the plan time under cProfile on Jenner Desert). Arm: a per-pair memo within one plan; gate: game-hash references IDENTICAL in both pathfinder forms + pred / oracle blocks bit-identical on recorded states; measured with `tools/bench/pred_step_profile.py`. Predicted: −20–35 % pred step on Jenner / Preta cells, ~0 on UrbanMech Desert. Workstation, ~half a day. Only worth it if predicted reply becomes the recipe.

**File:** [2026-12-05-pred-reply-followups.md](2026-12-05-pred-reply-followups.md)

<a id="b-385"></a>
## B-385: Pred-arm cost on one box load

**Status at freeze:** proposed (2026-12-05)

The cost figure for the predicted-reply default (2.5–3× reach, oracle-gap probe) mixes the layout with that queue's box load: its predictor runs, whose env step is the reach step, trained at the pred runs' speed ([2026-12-05-pred-reply-followups.md](2026-12-05-pred-reply-followups.md) B). Arm: no new run — read pred vs reach train hours from one queue that carries both (the next scoreboard retrain, if it has the pred column), or the step ratio from `tools/bench/pred_step_profile.py` (1.3–3.7×) diluted by the PPO update. Predicted: 1.2–2.5× per cell. Records only.

**File:** [2026-12-05-pred-reply-followups.md](2026-12-05-pred-reply-followups.md)

<a id="b-397"></a>
## B-397: Oracle policies with the learned predictor's hex (eval-only)

**Status at freeze:** proposed (2026-12-09; deprioritised 2026-12-09: its condition failed, the known-reply arms reached the pred column, [known reply](2026-12-08-known-reply.md))

The frozen oracle policies read Princess's reply on pending decisions (pending-half flat −4.7 / −9.3, Preta / Hunchback Desert) and a reply-free substitute keeps ≤ 0.47 of their gain ([oracle ablate](2026-12-09-oracle-ablate.md)). How much of that pending-half dependence does the round-two learned predictor recover for a policy trained on exact replies? `reachreply-og1206` policies with the pending half replaced by the reply planes at the predictor's argmax hex (the pred block's ghosting), against own / pred-stay / pred-zero. A switch variant (`princess_reply_ablate_kind: predictor` + predictor path) + ~2 h of evals. Workstation. Worth running only if the known-reply arms land below the pred column.

**File:** [2026-12-09-oracle-ablate.md](2026-12-09-oracle-ablate.md)

<a id="b-398"></a>
## B-398: Known-reply breadth (kzero vs reach, seeded trainer)

**Status at freeze:** prepared, not dispatched (2026-12-09): 5 cells chosen for information — Jenner Desert (loss-driven pred gain), Preta vs Hunchback Woodland (pred gain off Desert), Hunchback Woodland (no-gap control), UrbanMech Desert (standoff), Hunchback Grasslands (no reply block trained there) — × {kzero, reach-kb} × 2 seeds = 20 runs + 40 evals, ~103 lane-h, ~14 h wall; Preta / Hunchback Desert carried from kr1208 (training function checked identical); inbox `99zb-known-reply-breadth.yaml`, `configs/queue_known_reply_breadth_1209.yaml`

`known_reply_channels` (fill `zero`) reproduced the pred column's gain on Preta / Hunchback Desert (R 1.26 / 1.14, [known reply](2026-12-08-known-reply.md)), the two cells with the largest pred gains. Does it keep pred's "never worse than reach" and its gains on the other measured cells (Trebuchet Desert, Jenner Desert, UrbanMech Desert, Jenner / Preta / Hunchback Woodland)? kzero + reach-kr × 6 cells × 2 seeds on one deploy. Predicted: kzero ≥ reach − 2 everywhere, gains ≥ 5 on Jenner Desert (70 %). Decides the "known reply as the default" user decision. Box, configs only, 24 runs, ~90–110 lane-h, ~12–14 h wall.

**File:** [2026-12-09-known-reply-breadth.md](2026-12-09-known-reply-breadth.md)

<a id="b-399"></a>
## B-399: Oracle column on the seeded trainer (Preta / Hunchback Desert)

**Status at freeze:** proposed (2026-12-09)

The kzero → oracle distance (1.6 / 6.6) is read across deploys (oracle og1206 on `330b77e`, pre-seeding-fix). Re-run the reachreply arm on the current deploy, 2 seeds per cell, beside the kr1208 records, to size what reply information on moves-first decisions is still worth like for like. Box, configs only, 4 runs at 2–5× reach (~40–60 lane-h); can ride with the breadth file.

**File:** [2026-12-08-known-reply.md](2026-12-08-known-reply.md)

<a id="b-402"></a>
## B-402: No-contact cost with a grace period (B2, k = 3)

**Status at freeze:** proposed (2026-12-10)

Branch 3 of the [no-contact cost](2026-12-09-no-contact-cost.md) file: a per-round no-contact cost (B1) solves UrbanMech / Hunchback Desert (and Preta) and helps the Jenner, but taxes the Trebuchet as `time_cost` did (−8.8 W − L at 0.1), now through a rushed approach (rounds before first sight 2.3 → 0.6–0.8). Question: does charging only after k = 3 consecutive no-contact rounds spare that approach and keep the standoff cells solved (pre-reading: B2 still charges 78–80 % of their stand)? Needs a contact-counter observation feature (`OBS_SIZE` change, checkpoints incompatible: **the user's call**). Arm after the build: `nc01` + k = 3 on Trebuchet, UrbanMech, Hunchback, Jenner Desert, 2 seeds, same-file `sbrep`; box, ~8 runs, ~25 lane-h, ~5 h wall. Do row "Trebuchet approach under the no-contact cost" first.

**File:** [2026-12-09-no-contact-cost.md](2026-12-09-no-contact-cost.md)

<a id="b-403"></a>
## B-403: Trebuchet approach under the no-contact cost (eval-only)

**Status at freeze:** proposed (2026-12-10)

Is the rushed approach the lever of the Trebuchet Desert tax under `no_contact_cost` 0.1 (first sight round 3.15 → 1.77, opening expected exchange +2.7 → +0.8 HP per game)? Frozen `nc01` Trebuchet checkpoints with the first rounds scripted to the `sbrep` policies' pace (a `pocket_opening.py`-style `hold` until first sight or round 3), paired env seeds 1–1,000 against the plain policy: if Δ(W − L) recovers ≥ 5, the approach is the lever and B2 (k = 3) is predicted to fix it; if not, B2 is predicted "no change" on the Trebuchet. Workstation, ~1 h incl. a small tool change.

**File:** [2026-12-09-no-contact-cost.md](2026-12-09-no-contact-cost.md)

<a id="b-404"></a>
## B-404: Trebuchet Desert reading spread (no-contact cost)

**Status at freeze:** proposed (2026-12-10)

The `nc01` Trebuchet's rule reading (env seeds 1–1,000) is −8.8 W − L against `sbrep`, its box eval records −1.6: the size of the tax decides whether the guard fails at 0.1 at all. A third 1,000-game `loss_anatomy.py run` (env seeds 1,001–2,000) of the Trebuchet `sbrep` / `nc01` / `nc02` checkpoints (6 runs). Workstation, ~10 min, records only.

**File:** [2026-12-09-no-contact-cost.md](2026-12-09-no-contact-cost.md)

<a id="b-406"></a>
## B-406: Trebuchet disengagement value with a reach-based restriction (eval-only)

**Status at freeze:** proposed (2026-12-08)

The [disengagement value](2026-12-08-disengage-value.md) reading left the Trebuchet inconclusive: masking destinations out of sight of the enemy's *current* hex cut its out-of-sight-after-contact rounds only 28 % (35 % of triggers had no in-sight hex; the enemy's own move breaks sight). Mask instead destinations out of sight of the enemy's reachable set (the reach block's LOS planes), same `swapm` / `swap` / first-trigger controls, frozen `sb1202` Trebuchet Desert, paired seeds 1–1,000: decides whether its ~3-point single-disengagement value is real. Workstation, < 1 h, small extension of `disengage_value.py`.

**File:** [2026-12-08-disengage-value.md](2026-12-08-disengage-value.md)

<a id="b-407"></a>
## B-407: Rank-matched control for the Jenner disengagement value (eval-only)

**Status at freeze:** proposed (2026-12-08)

The Jenner's full-restriction value is bracketed −6.5 (`swapm`, pushes further than `stay`: logit rank 11.4 vs 8.8) … +14.1 (`swap`, rank 1.5). A control whose out-of-sight substitute has the same logit rank as `stay`'s narrows it. Only worth running if the `nc02` arm's controls lose ≥ 5 W − L (then the disengagement question matters again). Workstation, < 1 h.

**File:** [2026-12-08-disengage-value.md](2026-12-08-disengage-value.md)

<a id="b-412"></a>
## B-412: Preta facing on another board

**Status at freeze:** proposed (2026-12-08)

The Preta Desert 6M policy turns its left side to Princess by choice (within-cell share 0.92), and the behaviour does not appear in Hunchback / UrbanMech Desert ([arm protection at 6M](2026-12-08-arm-protection-6m.md)). Is it a Preta-layout answer (Snub-Nose arm, head Light PPC) or a Desert-ridge answer? `weapon_loss.py run` + the entry's `facing.py` on Preta Woodland `sb1202` vs `b6m` (6M checkpoints from the budget-6M queue), 2 seeds × 1,000 env seeds, eval-only. Predicted: no left-side shift on Woodland (55 %). Does not change the budget reading. Workstation, ~15 min.

**File:** [2026-12-08-arm-protection-6m.md](2026-12-08-arm-protection-6m.md), [2026-12-08-preta-desert-arm-exposure.md](2026-12-08-preta-desert-arm-exposure.md)

<a id="b-413"></a>
## B-413: Desert cells' budget reading for the recipe-wide 6M decision

**Status at freeze:** proposed (2026-12-08)

File 98's `b6m` arm adds two Desert cells to the [budget 6M](2026-12-04-budget-6m.md) evidence: Preta Desert Δ(W − L) **+18.5** (+14.4 on the eval records), s 19.7 → 8.4; UrbanMech +4.6, s 29.7 → 8.1 (best UrbanMech W − L of the file). No new arm: fold into the budget entry's per-cell table when the user takes the open recipe-wide budget decision. Director / workstation, minutes.

**File:** [2026-12-06-desert-standoff-scope.md](2026-12-06-desert-standoff-scope.md)

<a id="b-417"></a>
## B-417: Princess's unit paths after an RL sprint past her: neither kept nor found again

**Status at freeze:** proposed (2026-12-07)

`tests/test_princess_sprint.py` exception `c1_wood_eng` Locust seed 10 round 6 (Woodland, option on but the same with the sim's flag off): her Locust at (7,8), the RL unit sprinted (7,7) → (9,8); Java's 997 unit paths hold paths through and onto (7,7) and none onto (9,8), with path costs no single blocking hex reproduces (64 differences at best). One search logged that round. Find the state her enumerator ran on (a second dump line at the enumeration: enemy positions it reads).

<a id="b-418"></a>
## B-418: Princess's Jenner: sim-only jump paths onto level-5 hexes (Desert Mountain 2)

**Status at freeze:** proposed (2026-12-07)

`tests/test_princess_sprint.py` exceptions `c1_des_eng` Jenner seed 11 rounds 6–7: her Jenner (both legs, left arm lost, standing at (5,6) facing 4, jump MP 5; the RL Jenner next to her at (4,6) is the one on one leg, prone): the sim's unit paths hold 12 jump paths Java's lack, onto (3,9) and (3,10) (level 5, every facing); nothing else differs. Independent of the sprint option (the same with the sim's flag off). Cause open: compare Java's jump enumeration (`PathEnumerator` jump paths, landing rule onto a hex 5 levels up) for this state. (Corrected 2026-12-07 by the review of `princess-sprint`: the row first named a one-legged Princess unit.)

<a id="b-419"></a>
## B-419: Sprint cells of Princess on BattleForce 2 / City (Downtown) not separated by cause

**Status at freeze:** proposed (2026-12-07)

`tests/test_princess_sprint.py` counts the paved / water boards with the option on (BattleForce 2 185 of 215 decisions reproduced, Downtown 57 of 203) without splitting what the option adds from the known unit-path gaps there (bridge hex, pavement path identity, buildings). Split by running each differing decision with the flag off, after the paved-board sprint rows below.

<a id="b-420"></a>
## B-420: Princess on a destination hex, prone, gyro destroyed: Java's long-range path is the get-up alone

**Status at freeze:** proposed (2026-12-07)

`tests/test_princess_sprint.py` exceptions `gyro_wood` Jenner seed 41 round 3 and Locust seed 42 round 6 (Woodland, her unit with a gyro hit injected, then a second): prone with a destroyed gyro on a hex of the destination set (next to the parked RL unit), Java's ground long-range path is `<CLIMB_MODE_ON>U` (MOVE_WALK, legal, its destination her own hex); the sim's search returns none for a unit that cannot stand (`princess_longrange._Search.start`, "if we can't even get up"), so its list and unit paths differ. Same with the option off. Read `DestructionAwareDestinationPathfinder.findPathToCoords` for a start already on a destination and the get-up legality of a destroyed gyro.

<a id="b-421"></a>
## B-421: Princess's success-probability cache seeded in Java's long-range list order (gyro / hip damage)

**Status at freeze:** proposed (2026-12-07)

`tests/test_princess_sprint.py` exceptions `gyro_wood` Jenner 42/3, Locust 40/2, 41/2, 42/2 (and `gyro_bf` Locust 40/6, counted): with a gyro hit, her long-range list holds paths to one end state with and without the running-with-damage roll (walk 1.0; run 0.42, sprint 0.17 < fall tolerance 0.75). `PathRanker.getMovePathSuccessProbability` caches by end state (`princess_paths.validate_paths(long_range=True)`): the first path in list order decides every path to that state. Java drops the whole end state (a run / sprint path first), the sim keeps it (the walk path first): Java's decoration order is a `HashSet<MovePath>`'s, not reproduced (`desired_mps`). Not sprint-specific (a run decoration does it alone). The `[rl-mtc-list]` dump holds Java's order: try seeding the cache from it, or reproduce the hash order.

<a id="b-422"></a>
## B-422: Downtown: sim-only decorations through buildings become legal sprints under `allow_sprint` (review F4 of `princess-sprint`)

**Status at freeze:** proposed (2026-12-07)

`c1_dt_eng` Preta seed 11 round 3 (counted cell of `tests/test_princess_sprint.py`): the sim's decoration search lists paths (8,10) → (7,10) → (6,11) → (5,11) → (4,12) through building hexes (CF 15 / 90, level 2 / 4) that Java's list does not hold as such (Java: one MOVE_SPRINT path to (5,11) facing 4); with the option off they are past run MP and dropped as illegal, with it on they are legal sprints the sim ranks. The decoration search planned without the steps' elevations (row "B7 note: decorations from inside filtered after the search") reaches the ranked set under the option. Not fixed in the sprint port; part of B7.

<a id="b-423"></a>
## B-423: The action cannot select a sprint where a walk or run reaches the same (hex, facing)

**Status at freeze:** user decision (action space; 2026-12-06)

`sim/env.py` `_build_dest_lookup` (~85-103) keeps one move per (hex, facing): a walk replaces a run / sprint, and a sprint is stored only where no walk or run reaches that end state. So with `allow_sprint` the policy cannot choose to sprint (−1 to be hit, +3 heat, no fire) to a hex it could also walk or run to. Measured share of the sprint end states hidden this way on Woodland: Trebuchet 51 %, Locust 61 %, Preta 52 %, Hunchback 40 %. The CNN has no per-destination sprint / no-fire channel either, so even a reachable sprint is not marked as one. Options: a mode dimension as `jump_mode="action"` (walk / run / sprint), a per-destination sprint plane plus the choice, or keep it as it is. Action-space change: **user decision**. Before any `allow_sprint` training (root Future Goal 3).

<a id="b-424"></a>
## B-424: BattleForce 2 bridge (2,6): sim-only sprint paths

**Status at freeze:** proposed (2026-12-06)

The sprint tier of the RL list on BattleForce 2 holds ~1 % of end states across the bridge at (2,6) that Java's search has no sprint path to (live probes, `tests/test_val_sprint.py`; cause open: Java's bridge handling in the sprint search, or the sim's pavement stand-in on the deck). Find the cause on a probe at the deck, then port or pin by cause. Before sprint training on BattleForce 2.

<a id="b-425"></a>
## B-425: Sprint paths on pavement: path identity (City (Downtown))

**Status at freeze:** proposed (2026-12-06)

On paved end states the sim's one-path-per-node sprint search carries another path with the same MP and hexes than Java's on part of the end states, and the skid probability differs (9 % of Downtown sprint end states, live probes); one stored Java sprint (`Downtown:Locust:0:10`, a 9-hex path with success 0.300352) is not in the sim's list (`test_sprint_java.py::test_sprint_is_in_the_sims_list`). The path-identity class of the paved boards (as the run tier's). Port Java's search order for the sprint tier or pin by cause.

<a id="b-426"></a>
## B-426: Sprint moves: the fall-tolerance superset on paved boards

**Status at freeze:** proposed (2026-12-06)

On BattleForce 2 / City (Downtown) the sim's sprint tier keeps a passing path where Java's one path per end state fails the RL list's 0.3 fall tolerance (the run tier's fallback; a superset: 7 % of BattleForce 2 Locust sprint end states, 3 % Downtown Trebuchet; live probes). Same mechanism as the run tier's `M-superset` (U5): declare with it, or keep Java's one path.

<a id="b-427"></a>
## B-427: The sim types a non-skid mid-move fall as a walk (latent)

**Status at freeze:** proposed (2026-12-06)

`game_movement` (`_execute_move_steps`, after `_resolve_movement_psrs`) sets `movement_type = "walk"` after every mid-move fall that is not a skid; Java keeps the movement type of the step the unit fell on (`moveType = stepMoveType`, MovePathHandler; a run's or sprint's type, with its heat and to-hit). Latent today: the only non-skid mid-move fall is a water-entry roll, and a run or sprint cannot enter water (`movement._runs_into_water`), so a walk is the only move that falls this way. Becomes live with any new mid-move roll on a run / sprint (e.g. building entry, `buildings-merge`). Fix with the next such rule, pinned on Java's dice.

<a id="b-428"></a>
## B-428: Sprint from inside a building

**Status at freeze:** proposed (2026-12-06, sprint × buildings integration)

A unit inside a building gets no sprint tier in the sim: `movement.enumerate_moves` hands it to `inside.rl_moves`, a search to run MP with Java's step elevations; Java's RL list (`RLBotClient.addSprintPaths`, megamek `rl-sprint`) runs the same `LongestPathFinder` to sprint MP from wherever the unit stands, so it offers sprints out of a building. Pinned in `tests/test_sprint_buildings.py::test_no_sprint_tier_inside_a_building`. Port: a sprint budget in `inside.rl_moves` with its rolls at +2 (`sprint_piloting`: the wall roll `inside.building_roll_target` and the skid checks; execution already adds it, `_pass_building_wall` reads `piloting_target`), validated on Java sprints from inside (needs megamek `rl-sprint` and `rl-building-fields` in one build). Before any `allow_sprint` training on City (Downtown).

<a id="b-429"></a>
## B-429: Java env: board channels 3-5 and the sprint tier read hex / move fields the bridge does not emit

**Status at freeze:** proposed (2026-12-07)

Found from source 2026-12-07 (branch `smoke-script`), not measured on a Java game. `observation._encode_board_channels` (observation.py ~957-975) reads, per hex of `board.hexes`: ch 3 water `h.get("depth", 1)`, ch 4 `h.get("bridge")`, ch 5 `h.get("bldg_elev", 0)` under `"Building" in terrain`. The sim's `Board.to_obs_hexes` (sim/board.py ~919-959) writes `depth`, `bridge`, `bldg_elev` and the terrain names `"Water"` / `"Building"`; the bridge (`ObservationBuilder.java:404-418`) writes only `x`, `y`, `elevation` and `terrain` = `Hex.toString()` (Hex.java:882-926: `"Water, depth: N"`, other terrains as `Terrains.getName(type)(level, factor)`, lowercase: `building(…)`, `bldg_elev(…)`, `bridge(…)`). So on the Java env ch 3 = 1/3 on every water hex whatever its depth (the depth is in the string, not read), ch 4 = 0 everywhere (a bridge flag exists only in the bridge's top-level `board.buildings` rows, `ObservationBuilder.java:483-500`, not per hex), ch 5 = 0 everywhere — correction to the first report: not only `bldg_elev` is missing, the `"Building"` gate itself never matches Java's lowercase `building(…)`. Sprint: `_group_moves_by_destination` (observation.py ~244) and the Java env's `_hex_move_lookup` (env.py ~518, ~548) read the move key `is_sprint`; the bridge sends `movement_type` (`MovePath.getLastStepMovementType().name()`, ObservationBuilder.java:944, `MOVE_SPRINT` for a sprint). Latent today: the Java env never switches TacOps sprinting on (`env.py` builds `JavaProcess` without `tacops_sprint`, default off), so the bridge lists no sprints there. Training uses the sim (CLAUDE.md), nothing trained is affected; the Java env's spatial observation is used by the smoke / integration tests only. Decide: (a) document as Java-env gaps (docs/java-bridge.md, beside the per-move `JAVA_UNEMITTED_MOVE_FEATURES`), or (b) add a held-to-zero / held-to-constant check like `JAVA_UNEMITTED_MOVE_FEATURES` on a board that has water, a bridge and buildings (BattleForce 2 has water and the bridge, City (Downtown) buildings): ch 3 ∈ {0, 1/3}, ch 4 and ch 5 all 0, failing the day the bridge emits the fields; (c) parse the fields from Java's terrain string in the Java env. Lean (b): it costs one smoke check and needs no Java change; (c) only if a Java-env spatial observation is ever needed for more than the smoke tests. Tooling, ~1 h.

<a id="b-432"></a>
## B-432: Document the LOS-table short-circuit as accepted harness behaviour

**Status at freeze:** proposed (2026-12-07)

[2026-12-07-los-table-shortcircuit](2026-12-07-los-table-shortcircuit.md): Downtown only, 0.52 % of her move decisions; classes roof / carried roof elevation / dry unit at a water end hex / both inside / stale. Javadoc of `getCachedLos` / `LosLookupTable`, `docs/java-bridge.md` pitfall, `docs/sim-status.md` Princess row.

**Result so far:** docs

**File:** workstation

<a id="b-433"></a>
## B-433: Trained Downtown agents' exposure to the LOS short-circuit classes

**Status at freeze:** proposed (2026-12-07)

[2026-12-07-los-table-shortcircuit](2026-12-07-los-table-shortcircuit.md): measured under a scripted policy; where a line differs her move changes 1 time in 7. Record-only sim reading (the sim reproduces the harness): share of Princess decisions with a unit on a roof / both inside / her at a water end hex in trained checkpoints' greedy Downtown games; decides whether the scripted share understates training.

**Result so far:** Downtown

**File:** workstation, sim

<a id="b-434"></a>
## B-434: Java harness: NullPointerException in a "Connection N" thread on every persistent reset

**Status at freeze:** proposed

`Server.getEmailService()` on a null `getServerInstance()`, once per reset in the `rl_java_*` logs (10 of 13 `rl_java_10003_2026112*` logs); games complete. Harmless today, but any log scan for "Exception in thread" counts it; find the call and guard it on the RL side.

**Result so far:** tooling

**File:** workstation, Java
