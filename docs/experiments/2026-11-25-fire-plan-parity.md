# Fire control parity: which weapons fire, with which twist and arm flip, sim vs Java

> **Bottom line** — *Fire control parity: weapons, twist and arm flip* · kind `sim-port` · verdict `ported`
> **Q:** Can the sim's automatic weapon selection choose Java's firing plan in every firing phase, for all six units, hot and cold?
> **A:** Ported Princess's fire control: 2,675 of 2,676 firing phases now match Java (28 to 59 % differed before). Frozen mirror policies moved up to -8 points; residual is line of sight to a prone target.

Date: 2026-11-25 · Status: concluded 2026-11-25
Git: megamek-gym `ba6ba72` (baseline) → `054ebdd` (port), megamek `adf8f69edb` → `e860de8d54`

## Hypothesis

The sim's automatic weapon selection (`firing.select_weapons_under_heat`, then one torso twist
picked by `resolve_firing._find_best_twist`) is used by the RL unit and by the sim Princess in
every firing phase. It is one greedy pass on raw damage per heat under Java's heat budget
(`c8b120e`). Java's `FireControl.getBestFiringPlan` instead, per torso facing (0, +1, −1): builds the
full plan and, for a unit that can flip its arms, the arms-flipped full plan, keeps the one with the
higher utility, builds the best plan for every heat level from it (a knapsack on utility) and picks
the heat level with the highest utility; utility = expected damage (hit probability × damage) + 10 ×
expected criticals + 50 × kill probability, scaled by the target's damage potential, − 30 × share of
target HP when that share is ≥ 0.5, − 5 per point of heat over capacity − heat + 5.

**Question.** Can the sim choose the same plan as Java in every firing phase, for all six units,
hot and cold?

**Instrument (built first).** The RL bridge reports the plan Princess's fire control sent for each
RL-client unit (`firing_report.fire_plan`: target, signed twist, arm flip, weapons in firing order;
read from the action vector) plus the fire-control inputs at firing time (armor / internals of both
units, heat capacity, `can_flip_arms`). Dual-bot Java games with `firing_strategy="princess"`, both
units moving on a seeded random walk to hexes 1–9 from the enemy with line of sight (facing the
enemy, or any facing so that the enemy also sits to the side and rear), with heat re-injected every
round at 0 / 6 / 10 / 14 and, in a third of the games, a destroyed weapon or a nearly dry bin. The
validator rebuilds both sim units at the firing phase and asserts the sim's plan equals Java's:
**target, twist, flip, and the set of weapons** (firing order reported separately). A phase is
"heat-stressed" when the full plan's heat exceeds capacity − heat + 5.

**Predictions (written before the first comparison run), sim as of `6f72a16`:**

| Unit | Predicted share of phases with a different plan | Mechanism expected to account for it |
|---|---|---|
| Jenner | 35–50 % of heat-stressed phases; 10–20 % of all | arms-flipped full plan as the base of the heat-limited plan (SRM alone); enemy in the rear wedge |
| Locust | 10–20 % of all (any-facing games), ~0 % facing the enemy | arm flip only (machine guns are heatless; the laser never binds below heat 12) |
| UrbanMech | 10–20 % of all, **all of them twist / flip state, none a different weapon set** | the sim's ±2 twist stands in for the flip; Java twists ±1 and flips |
| Hunchback | 5–10 % of heat-stressed phases | knapsack on expected damage vs greedy damage / heat; the "5 per point over" rule applied to the marginal weapon instead of the whole plan |
| Preta | 10–15 % of heat-stressed phases | same (two weapons: 10 and 5 heat) |
| Trebuchet | 10–20 % of heat-stressed phases | same, plus SRM expected damage (Java: the 7-roll cluster row, 4 of 6 missiles; the sim: all six) |

Across units a further few percent from twist tie-breaking (Java keeps the untwisted plan unless a
twist is strictly better, then tries +1 before −1) and, on badly damaged targets, from the critical /
kill / overkill terms the greedy pass does not have.

**Decision rule.** For each unit: *confirmed* = zero plan mismatches (target, twist, flip, weapon
set) over the measurement set after the port, with the exact test in the suite. Anything else is
reported per unit as the residual rate with the Java term that causes it, behind a strict `xfail`;
no tolerance is added to make a test pass. The Jenner is released for training only if its residual
is zero **and** the frozen-policy replay's heat profile (rounds at heat ≥ 10, shutdowns, cook-offs)
returns to the level before `c8b120e`.

**Sizing (after the port).** The frozen-checkpoint replays of the earlier entries (200 greedy
games, seed 1, clean worktree at a named commit): the six Woodland mirrors and Preta vs Hunchback
reach 9501, before vs after, with rounds at heat ≥ 5 / 10 / 14, shutdowns and cook-offs.
Prediction: Jenner mirror back toward 143 / 57 / 0 (heat ≥ 10 rounds under 20); Locust within ±3
points; UrbanMech, Hunchback, Preta, Trebuchet within ±4 points (the selector decides every unit's
damage rate, so no cell is assumed unchanged).

## Setup

- Workstation only; JVMs on ports 27000+. The box keeps training on sim `367da2a` and none of this
  is deployed there until that queue is closed out.
- Baseline: sim at `6f72a16` (selection code unchanged since `c8b120e`).

## Results

### A. The instrument

- **Bridge** (megamek, `rl/` only): `firing_report.fire_plan` = the plan Princess's fire control
  sent for the client's unit, read from the action vector (target, signed twist, arm flip, weapons
  in firing order, heat); the firing-time state of both units gains armor / internals per
  location, heat capacity, `can_flip_arms`, `can_twist`, `has_fallen`, `secondary_facing`,
  `shutdown`, `sensor_hits`. `weapons_fired_heat` is now the plan's heat: the old sum evaluated
  each shot's to-hit before the twist / flip actions were applied and dropped every weapon that
  needed one.
- **Collector**: `collect_dual_game_trace(state_fn=...)` re-injects state into the active unit on
  every movement observation; `tests/sim_validation/fire_plan.py` plays the seeded random walks
  (`collect_fire_plan_trace`) and compares (`validate_fire_plan_trace`).
- **Measurement sets** (Woodland, 10 rounds a game, both units' plans every round):
  *development* 112 games (six mirrors + Preta vs Hunchback × 16 scenarios: facing the enemy / any
  facing × natural / tolerance 12 / 8 / 4 / 1, plus destroyed weapon, 2-round bins, stripped
  armor), 1,374 phases; *held-out* 96 games collected after the port matched the development set
  (six mixed pairings + six mirrors × 8 scenarios, other seeds), 1,302 phases, with Java's debug
  log so that the utility Java prints for its plan could be compared with the sim's number for
  the same plan.

### B. Baseline: sim `ba6ba72` (selection unchanged since `c8b120e`), development set

| Unit | Phases | Plan differs | of heat-stressed phases | Different weapon set | Twist / flip only |
|---|---|---|---|---|---|
| Hunchback | 239 | 135 (56.5 %) | 122 / 177 (68.9 %) | 69 (sim more 13, fewer 21, same count 35) | 66 |
| Jenner | 224 | 112 (50.0 %) | 94 / 172 (54.7 %) | 81 (sim more 29, fewer 11) | 31 |
| Locust | 236 | 83 (35.2 %) | 8 / 29 | 15 (all: sim fires fewer) | 68 |
| Preta | 305 | 87 (28.5 %) | 62 / 208 (29.8 %) | 11 | 76 |
| Trebuchet | 166 | 98 (59.0 %) | 91 / 142 (64.1 %) | 91 (sim fewer 42) | 7 |
| UrbanMech | 204 | 121 (59.3 %) | 1 / 32 | 1 | 120 |

**Every prediction was too low**, by a factor of 3–6 for the Hunchback, Preta and Trebuchet. What
the predictions missed:

- *Twist / flip only* (same weapons, different twist): `_find_best_twist` walked the twists from
  −1 upward and kept the first with the most weapons in arc, so the sim twisted left whenever
  left was as good as straight ahead; Java stays untwisted. No weapon changes hands, but it is a
  third of all phases. Predicted "a few percent".
- *Weapon set, non-flippers*: not mainly the knapsack. The greedy pass ranked by raw damage per
  heat with every hit assumed (an SRM 6 as 12 points; Java: 4 × hit probability), and paid the
  overheat penalty per marginal weapon against raw damage instead of per plan against
  probability-weighted utility. And three things the prediction did not know about: the weapon
  list order (which of two equal lasers fires), and two to-hit bugs and one damage-table bug the
  instrument exposed (C).
- The UrbanMech prediction (all twist / flip state, no weapon difference) held: 120 of 121.
- The Jenner prediction held in kind (the arms-flipped base plan) and was low in size.

### C. The port, mechanism by mechanism (development set)

| Step | Hunchback | Jenner | Locust | Preta | Trebuchet | UrbanMech |
|---|---|---|---|---|---|---|
| Baseline | 135 / 239 | 112 / 224 | 83 / 236 | 87 / 305 | 98 / 166 | 121 / 204 |
| Plan per heat level on Java's utility, twist rule, plans before resolution; no flip | 0 | 84 | 16 | 0 | 0 | 39 |
| + arm flip | **0** | **0** | **0** | **0** | **0** | **0** |

The first row after the baseline already includes what the comparison of utilities against Java's
debug log turned up on the way (each was a mismatch until fixed):

1. **Java's odds table is truncated** (`Compute.oddsAbove`: 58.3, 41.6, 8.3 … not 21/36 …).
   Plans are compared on these values.
2. **The damage direction ignores the target's facing.** `WeaponFireInfo` builds the target state
   with `new EntityState(Targetable)`, whose facing is 0, so "rear" means "the shooter is due
   south of the target". The critical / kill terms use the rear armor then. Reproduced as is.
3. **`Coords.direction` at exactly 30° between two hex directions** (two hexes away, one column
   over) is decided by the last bit of the arctangent; ported step for step
   (`firing.java_hex_direction`).
4. **Weapon list order.** Java walks `getWeaponList()` and keeps the first of two equal plans; the
   sim templates list four units' weapons in another order (`UnitTemplate.fire_order`; the
   validator checks the order against Java's telemetry).
5. **A mek that fell this round does not twist**, standing again or not
   (`getValidFacingChanges`: `!hasFallen()`; `Unit.fell`). Found in the held-out set.
6. **Sim to-hit / damage rules that were wrong, independent of fire control:**
   - minimum range: Java adds (minimum − distance) + 1 at or inside the minimum; the sim added
     nothing at exactly the minimum and one too few inside. Only the Preta's Light PPC has one:
     its shots at 1–3 hexes were one point too easy.
   - heat to-hit modifier: Java +1 at 8 / 13 / 17 / 24; the sim had +4 at 21 and +5 at 25.
   - **cluster table, 4-rack column** (the Jenner's SRM 4): 1 missile at roll 3 and 2 at roll 7,
     Java 2 and 3 — every sixth hitting salvo (roll 7) one missile short. The 2-rack column (no
     sim unit) was wrong at rolls 6 and 7.

Not a mismatch but changed with it: plans for both sides are now made before any shot of the phase
is resolved (the opponent's plan used to see the damage the RL unit had just done), and weapons
fire in `FiringPlan.sortPlan` order (dice order).

### D. Held-out set (collected after C matched)

| Unit | Phases | Plan differs |
|---|---|---|
| Hunchback | 164 | 0 |
| Jenner | 213 | 0 |
| Locust | 244 | 1 |
| Preta | 244 | 0 |
| Trebuchet | 210 | 0 |
| UrbanMech | 227 | 0 |

First pass on this set: 7 of 1,302 differed. Three were the validator's reconstruction (a
destroyed ammo bin that still showed rounds; two same-name weapons in different locations
matched in the wrong order), two the fell-this-round rule (5 above; one game re-collected with
the new `has_fallen` field), one is left:

- **Residual, 1 phase (Locust, 9 hexes, target prone on a level-2 hex):** Java's to-hit is 13
  ("1 intervening light woods"), the sim's 12, so the sim fires a laser Java does not. The sim's
  line-of-sight table is built for standing units; a prone mek is one level lower in Java and the
  line dips into the woods. A to-hit gap (LOS height of prone units), not a fire-control one;
  BACKLOG row.

**Utilities.** For the 895 non-empty plans of the held-out games, the utility Java logs for its
plan was compared with the sim's number for the same plan: equal to five decimals in 890. The
other 5 are to-hit numbers one apart, with the plan still the same: in three the sim counts
intervening woods Java does not (or one wood too many), in one a partial cover Java does not
give, one not looked at (`pp_any_warm_low_ammo` r2 (10,8)→(8,11): sim +1 woods, Java none;
`uj_any_natural_none` r8 (9,6)→(5,6): sim +2, Java +1; `lu_any_hot_none` r5 (8,10)→(9,11)
and back: sim partial cover, Java none; `uj_any_very_hot_stripped` r8). To-hit / line-of-sight
gaps the existing validators have not met; BACKLOG row. A destroyed AMS on the target lowers its
"damage potential" by 2 in both (the validator's reconstruction had to learn that).

### E. Test suite

`tests/test_val_fire_plan.py` (`-m validation`): eight pinned-seed games (six mirrors, Preta vs
Hunchback, Jenner vs Hunchback), exact equality of target / twist / flip / weapon set and of the
firing order in every phase, plus a coverage test (heat-limited plans, both twist directions, a
flip for each of the three flippers, an enemy behind the unit, a phase without fire).
`tests/test_fire_control.py`: the rules above on hand-built states, no JVM.

### F. Sizing: frozen checkpoints, 200 greedy games, seed 1

Clean worktrees at `ba6ba72` (before) and `054ebdd` (after), `runs/` symlinked; wins / losses /
draws of 200, mean rounds; RL-unit rounds (of all its rounds) ending at heat ≥ 5 / ≥ 10 / ≥ 14,
shutdowns, cook-offs; the same for the opponent.

| Checkpoint | before | after | RL heat ≥5 / ≥10 / ≥14, shut, cook: before → after | Opponent: before → after |
|---|---|---|---|---|
| Jenner mirror | 63.0 (126/72/2; 10.3) | **56.0** (112/86/2; 9.2) | 1192 / 169 / 30, 7, 0 of 1858 → 1096 / 135 / 16, 1, 0 of 1643 | 869 / 80 / 17, 3, 1 → 846 / 151 / 43, 8, 2 |
| Locust mirror | 86.0 (172/27/1; 9.7) | 86.0 (172/28/0; 10.2) | 4 / 3 / 2, 1, 0 of 1734 → 0 / 0 / 0, 0, 0 of 1839 | 11 / 8 / 5, 0, 1 → 46 / 26 / 17, 4, 1 |
| UrbanMech mirror (`-ammo`) | 59.0 (118/48/34; 18.4) | 58.0 (116/39/45; 19.0) | 2 / 0 / 0 of 3513 → 0 / 0 / 0 of 3639 | 23 / 16 / 11, 3, 1 → 28 / 20 / 18, 13, 0 |
| Hunchback mirror | 72.0 (144/55/1; 7.6) | 75.5 (151/47/2; 7.4) | 146 / 10 / 1, 0, 0 of 1313 → 183 / 11 / 2, 1, 0 of 1276 | 249 / 14 / 1, 0, 0 → 317 / 17 / 2, 0, 0 |
| Trebuchet mirror | 85.0 (170/28/2; 6.5) | **77.0** (154/43/3; 6.3) | 42 / 3 / 0 of 1106 → 35 / 0 / 0 of 1064 | 36 / 13 / 2, 1, 0 → 37 / 17 / 6, 0, 0 |
| Preta mirror | 77.5 (155/42/3; 16.0) | **71.5** (143/54/3; 17.3) | 85 / 59 / 28, 1, 0 of 2994 → 82 / 52 / 19, 4, 0 of 3265 | 138 / 95 / 60, 6, 0 → 178 / 97 / 56, 3, 0 |
| Preta vs Hunchback, reach 9501 | 78.0 (156/11/33; 26.1) | 75.5 (151/8/41; 27.2) | 13 / 7 / 2, 1, 0 of 5059 → 20 / 7 / 6, 0, 0 of 5285 | 217 / 24 / 6, 0, 0 → 182 / 14 / 3, 0, 0 |

(The before column differs from section E of the get-up entry by the commits since `c8b120e`:
water falls, the heat-phase order, the hip rule.)

- **Sizing predictions.** Wrong for the Jenner (predicted back toward 143 / 57 / 0 with under 20
  rounds at heat ≥ 10: it is 112 / 86 / 2 with 135), for the Trebuchet (−8.0, predicted within
  ±4) and the Preta mirror (−6.0). Right for the Locust (0.0), UrbanMech (−1.0), Hunchback (+3.5)
  and Preta vs Hunchback (−2.5).
- **The Jenner does not go back to the cool profile it had before `c8b120e`, and that profile was
  the artifact.** With plans equal to Java's in 437 of 437 Jenner phases (198 + 186 of them
  heat-stressed), the frozen policy's Jenner still ends 8 % of its rounds at heat ≥ 10 (9 %
  before): Java's fire control does fire 12–15 heat from a 10-sink mek whenever the shots are
  worth more than 5 a point over the tolerance, and the arms-flipped fallback only takes over
  when they are not. What the port removes is the tail: RL rounds at heat ≥ 14 30 → 16, shutdowns
  7 → 1. Java's own Jenners in the natural-heat random-walk traces start 33 of 58 rounds at heat
  ≥ 5 and 2 at ≥ 10 (a different movement policy, small sample: an order of magnitude, not a
  comparison).
- The Jenner's losses rise (72 → 86) while its own heat falls; the opponent's fire control
  changed in the same commit (its rounds at heat ≥ 10: 80 → 151, and the SRM 4 column is
  corrected for both sides). Which of the changes carries the 7 points was not separated.
- Trebuchet −8 and Preta mirror −6 are frozen policies meeting an opponent whose weapon choice
  and to-hit rules changed (expected damage instead of raw damage per heat; the Light PPC's
  minimum range; plans made before the RL unit's volley lands), not a measurement of what a
  retrained policy scores. **Every BASELINES cell is "sim before `054ebdd`"**; the four mirrors
  that moved more than ±5 (Jenner, Trebuchet, Preta) would be re-measured first.

### G. Also changed by `054ebdd`, found by the independent review (not listed above)

The review of `054ebdd` / `e860de8d54` (14 fresh Java games, seeds 7101–7114, 210 phases: 0 plan
and 0 firing-order mismatches; the three rule fixes and the three test edits hold against Java;
default-layout step cost up about 3–4 %) also found consequences this entry had not listed:

1. **The reply blocks' expected-damage planes changed value.** `reply.expected_damage`
   (`megamek_gym/sim/reply.py:72-85`) calls the selector and `compute_to_hit`, so two of the four
   planes of `princess_reply_channels` and `predicted_reply_channels` (expected damage each way)
   are different numbers for the same state. Every checkpoint trained with either block — the
   frozen `EnemyHexHead` pipelines included, and the Preta vs Hunchback predicted-reply recipe
   through the Light PPC minimum-range fix — gets shifted inputs on top of the shifted dynamics.
   Those layouts are also slower, because the plan search now runs per candidate hex (reviewer,
   single 250-step runs: `princess_reply_channels` Trebuchet 16.4 → 13.0 steps/s, Jenner 3.8 →
   3.3). BACKLOG row for the cost.
2. **`compute_to_hit` without a committed twist** (the "what could the unit do" mode,
   `firing.py:102-110`) now accepts an arm weapon's rear shot for a unit that can flip its arms.
   That changes the firing report's `to_hit_value` / `impossible` for the Jenner, Locust and
   UrbanMech, which `reward_mode: expected` reads.
3. **The remaining simultaneity asymmetry.** The opponent's plan is made before the RL unit's
   volley and is resolved as planned, so it now fires a weapon the RL unit destroyed earlier in
   the same phase (as Java does); an opponent that the volley destroyed or left without sensors
   still does not fire at all (`firing.py:690-737`, `game_combat.py:267`), where Java resolves
   every declared attack.
4. The 2-rack cluster column changed with the 4-rack one (rolls 6 and 7); no sim unit carries a
   2-rack launcher, so it is inert.
5. **The to-hit residual is a rule gap, not noise.** Reviewer: 6 of 668 shootable weapons in 3 of
   210 phases, always sim = Java + 1, always a woods line to a *higher* target, and
   direction-dependent in the sim: (7,9)→(5,6), elevation 0→1: sim 1 / Java 0 (the reverse
   gives 0 in the sim); (11,5)→(7,11), 0→2: sim 3 / Java 2; (2,12)→(6,12), 0→2: sim 3 / Java 2.
   The terrain modifier in `megamek_gym/sim/los.py` gets the height of woods against the line
   of sight wrong for uphill shots, which occur in every game. This supersedes the "5 of 895
   plans" description in D; BACKLOG row updated.

## Conclusion

**Confirmed for five units, one phase short for the sixth, on the pre-registered rule; the
Jenner's second condition was mis-specified and is not met.**

- The sim's automatic fire control now chooses Java's plan — target, torso twist, arm flip,
  weapon set — in 2,675 of 2,676 compared firing phases (development 1,374 / 1,374; held-out
  1,301 / 1,302), for all six units, hot and cold, with the firing order equal wherever the plan
  is. Before the port 28–59 % of phases per unit differed (predicted 5–20 %).
- Hunchback, Jenner, Preta, Trebuchet, UrbanMech: zero residual. Locust: one phase, from the
  to-hit number (line of sight to a prone target), not from the plan. The suite test is exact and
  green; no xfail was needed because the residual case is not in the fixture games — it is a
  BACKLOG row with the trace named.
- What accounted for the mismatches, in order of size: the twist tie-break (a third of all
  phases, no weapon changed), expected-damage utility per heat level instead of raw damage per
  heat (Hunchback, Trebuchet, Preta), the arms-flipped base plan and rear arc (Jenner, Locust,
  UrbanMech), weapon list order (Trebuchet), and three plain rule bugs (minimum range, heat
  modifier, SRM 4 cluster column).
- **Jenner release.** The decision rule asked for a zero residual (met) *and* the heat profile of
  the sim before `c8b120e` (not met: 135 RL rounds at heat ≥ 10, not under 20). The second
  condition assumed the reviewer's reading that Java's Jenner falls back to the cool plan as a
  rule; the phase-by-phase comparison shows it does so only when the shots are poor. On the
  evidence the sim's Jenner now fires as Java's does, so the bar on Jenner training has lost its
  reason — but the rule as written did not fire, so this is an open decision, with the
  recommendation to release (and one cheap confirmation: Jenner heat per round, sim vs Java, in
  whole games under one scripted policy, which the outcome-parity tool can produce).

Not ported, and why: choosing between several targets (1vN keeps the closest-enemy heuristic);
aimed shots at an immobile target (real Princess only, not the fire proxy the traces use);
holding fire while crippled and ignoring a "broken" enemy (both are forced-withdrawal behavior,
which the sim does not model — as the assignment expected). The real Princess's plan was not
observed: Princess-owned units report no plan, and the dual-bot proxy runs the same
`FireControl.getBestFiringPlan` without those three branches.

## Next steps

1. **Re-measure the scoreboard cells on the new sim** (eval-only on the box once this is
   deployed: frozen-policy cells first, then decide which mirrors to retrain). Every cell moved
   by an unknown amount; Jenner, Trebuchet and Preta mirrors by 6–8 points frozen.
2. **Jenner heat per round, sim vs Java, whole games** — closes the release question with a
   measurement instead of an argument.
3. **Line of sight to and from prone units** (the residual): the sim's LOS table assumes standing
   meks; a prone mek is one level lower in Java. Size first: share of firing phases in replays
   with either unit prone and the TN changing.
4. **A unit destroyed earlier in the firing phase still fires in Java**; in the sim the RL unit's
   volley resolves first and a destroyed opponent does not answer (the outcome-parity agent's
   `--sim-fire simultaneous` switch measures this).
5. **Multi-target fire control** (1vN): the plan utility across targets, with the commander /
   damage-allocation terms that are constants in 1v1.
6. `reward.range_quality` discounts weapons that are out of arc after a twist but knows nothing
   of arm flips; for the Jenner / Locust / UrbanMech an enemy behind the unit is in arc now. A
   shaping-reward decision, not a rules one.
