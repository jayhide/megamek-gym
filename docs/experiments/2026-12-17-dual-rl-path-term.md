# T-1000 / T-1001: the RL-path term of the sim's dual arm

> **Bottom line** — *Dual-arm RL-path term (UrbanMech Woodland, Locust BF2)* · kind `diagnostic` · verdict `confirmed`
> **Q:** In the parity harness's dual arm, which per-round quantity makes the sim's RL-path unit fare differently from the same scripted policy on the opponent path?
> **A:** The scripted dual opponent spotted instead of trivial fire (Princess's rule); Java's never does. Fixed: term gone (UrbanMech +3.5 -> +0.2, Locust -6.8 -> -1.1); Locust's residual is a (0,0) corner term in Java (z 2.2).

Date: 2026-12-17 · Status: concluded
Git: megamek-gym `t1000-rl-path` (from master `95d3a623`); megamek `6463b6e96d` (read-only; no JVM used)

## Why

[T-887](2026-12-17-t887-dual-topup-desert-cells.md) left two real dual-arm gaps: dual UrbanMech Woodland (LOSS +5.3,
z 3.2: the sim's RL unit takes ~5 hp more from round 15) and dual Locust BattleForce 2 (WIN +7.3, z 4.05, mostly
(0,0): the RL unit takes less from round 3). With the start hexes swapped the term follows the RL code path. Java's
dual arm is two identical RL clients, so the sim's RL path and its scripted opponent path should be symmetric too.
Already ruled out there: move list, fire plan function, T-079, initiative, a general RL-side damage excess.

## Method

`tools/validation/dual_side_probe.py` (new): plays the harness's own sim games (`outcome_parity.play_sim_game`, dual
cell, epsilon 0.2, engage, 40 rounds) with `Game._resolve_firing` wrapped, and records for each side and each firing
phase with both units: distance, line of sight (`unit_fire_los`), the fire plan (weapons, expected damage, *spotted
instead of firing*), shots declared and hit, mean to-hit number, damage dealt, the side's own move (type, hexes, TMM),
heat and prone state. A per-side difference in the sim is checked against Java's two sides in the stored dual records
(`runs/outcome_parity/javaref-6463b6e96d-nowake*/`: per-round hp, heat, position, ammo of both sides).

Code reading before the probe (`megamek_gym/sim/game_combat.py:315-333`): the sim's `_fire_plan` replaces any
non-RL unit's plan with expected damage < 1.0 by a spot action (T-340, Princess's `Princess.java:2050-2058`), keyed on
`attacker is not self.rl_unit`, not on `princess_controls_opponents`. In Java's dual arm the second unit is an
`RLBotClient` firing through `PrincessFireProxy`, which never spots (`firing.spots_instead_of_firing` docstring says
so). Candidate 1: the sim's scripted dual opponent spots (skips low-value shots, keeps its ammunition and heat) while
the RL unit and both Java clients fire them. A 40-game smoke run of the probe (seeds 100,000-100,039, UrbanMech
Woodland) was read before this rule was written: opponent spots in 12 % of firing phases, the RL in 0 %.

## Decision rule (written before the measured runs)

Arms, sim only, seeds 100,000+: per pair (UrbanMech Woodland (8,1)/(8,16) and swapped; Locust BF2 (0,0)/(7,16) and
swapped), the probe at 5,000 games as is (**base**) and with the opponent's spot replaced by its plan
(**no-opp-spot**, `--no-opp-spot`: what `princess_controls_opponents` False would do).

- **Located (candidate 1)**: in *base* the opponent spots in >= 2 % of firing phases (the RL never), and in
  *no-opp-spot* the RL-path minus opponent-path term (RL out % minus scripted out % averaged over the pair and its
  swap, as T-887 measured it) shrinks to within 2 SE of 0 on both units, and the cell's gap to Java's pooled sample
  falls below |z| 2 on the gate's quantity (UrbanMech LOSS, Locust (0,0) WIN). Java check: sides' ammo used and heat
  symmetric in Java, asymmetric the same way in *base*.
- **Partial**: the term shrinks by at least half on a unit but not to noise, or on one unit only: report the residual
  and continue down the per-round diff for the rest.
- **Not it**: the term moves less than half: the probe's other per-side rows are read for the next candidate.

Prediction: located on both. UrbanMech (AC/10 with 10 rounds): the RL wastes ammunition on long shots the opponent
spots instead of, and runs dry first: RL takes more late. Locust: the opponent's skipped medium-laser shots at long
range leave the RL with less damage early. Signs as observed.

## Results (all measured; sim on `f02264f4`, 5,000 games an arm, seeds 100,000-104,999)

Records and logs: `runs/outcome_parity/t1000-probe-f02264f/` (`run.sh`, `run2.sh`). The probe's *base* arm reproduces
T-887's sim samples game for game (UrbanMech (8,1): LOSS 29.3, WIN 27.8, RL / opp dmg 46.80 / 45.00, as `big5000`).

**Per firing phase, base** (both units alive; RL / scripted opponent; LOS, distance, TMM, hexes moved, run / jump
share, heat and prone equal between the sides within 0.02-0.05):

| cell | plan non-empty | spots instead | shots | mean to-hit of shots | dmg dealt |
|---|---|---|---|---|---|
| UrbanMech Woodland (8,1) | 0.465 / 0.364 | 0 / **0.142** | 0.543 / 0.449 | 8.80 / 7.91 | 1.41 / 1.48 |
| Locust BF2 (0,0) | 0.714 / 0.460 | 0 / **0.248** | 1.012 / 0.749 | 8.65 / 7.53 | 1.55 / 1.39 |
| Locust BF2 (8,1) | 0.689 / 0.458 | 0 / **0.237** | 1.001 / 0.759 | 8.66 / 7.58 | 1.48 / 1.36 |

The one per-side quantity that differs: the scripted opponent replaces its plan by a spot action in 14-25 % of firing
phases, the RL never. The spotted shots are the long ones (the opponent's mean to-hit of what it does fire is ~1 lower),
so the RL side fires at long odds the opponent passes up. The code: `megamek_gym/sim/game_combat.py:325`
(`if attacker is not self.rl_unit and spots_instead_of_firing(plan)`), T-340's port of `Princess.java:2050-2058`. Java's
dual opponent is the second `RLBotClient` (`RLGameRunner.java:453-464`) firing through
`PrincessFiringStrategy.executeFiringTurn` -> `PrincessFireProxy.computeFiringActions` (`PrincessFireProxy.java:112-128`:
`getBestFiringPlan`, then `plan.getEntityActionVector()`, no spot action). So this is a **sim rule applied to the wrong
unit in the dual configuration** (`opponent_move_source "legal"`), not the harness: the harness configures the game as
documented, and `Game.princess_controls_opponents` (False there) is the switch the rule should read, as the morale check
already does (`game.py:569`). It touches no Princess-arm or training game (there the opponent is Princess, who spots).

Why the sign differs by unit: UrbanMech (AC/10, few rounds): the RL spends ammunition on long shots, opponent keeps
it (ammo used RL / opp 9.12 / 8.67; Java 8.86 / 8.81, sides equal), and the RL loses the late exchanges (the T-887
excess from round 15). Locust (medium laser + MGs, no ammo limit that binds): the opponent's skipped shots are damage
the RL never takes, from round 3 (RL / opp dmg 33.1 / 37.1; Java 37.8 / 33.9).

**The decision rule** (RL-path term = mean over the pair and its swap of RL-path L-W minus 0, points; gap to Java's
pooled sample, start pairs pooled with equal weights as the gate does):

| | term base | term no-opp-spot | group gap base | group gap no-opp-spot |
|---|---|---|---|---|
| UrbanMech Woodland | +3.54 ± 0.76 (z 4.7) | **+0.21 ± 0.73** (z 0.3) | LOSS +5.3 (z 3.20), DRAW -4.7 (z -2.49) | LOSS +2.1 (z 1.27), DRAW -0.4, WIN -1.7 (z -0.99) |
| Locust BF2 ((0,0) pair + swap) | -6.82 ± 0.94 (z -7.3) | **-1.05 ± 0.95** (z -1.1) | WIN +7.3 (z 4.05), LOSS -6.3 (z -3.44) | WIN +4.9 (z 2.76), LOSS -3.1 (z -1.69) |

With no-opp-spot UrbanMech's per-side numbers sit on Java's: RL / opp dmg 43.8 / 44.2 (Java 43.5 / 44.3), ammo
9.09 / 9.16. **UrbanMech: located** (every clause of the rule). **Locust: partial** by the rule's letter: the RL-path
term is gone, but the group still sits at WIN +4.9 (z 2.76), nearly all of it at (0,0): fixed-sim L-W there -1.7
(swap -0.4: the sim has no corner-hex term), Java +10.5 ± 4.7 ((8,1): sim +5.1 vs Java +9.0 ± 4.6). In Java the
corner unit loses more hp than the south unit from round 3 on (2.8 vs 2.3 at round 3, 25.3 vs 23.7 at 16, 35.3 vs
30.0 at 30; dmg 37.8 ± 1.1 vs 33.9 ± 1.0). Whether that is a corner-hex term the sim lacks or Java's two clients not
being symmetric cannot be told from Java records without the swapped cell (rl (7,16) / opp (0,0)); not collected (no
JVM in this assignment).

A strict-xfail test, `tests/test_outcome_parity.py::test_dual_opponent_never_spots` (three dual UrbanMech games, no
spotter), flips to XPASS with the one-line fix (checked locally, fix not committed).

On the way: Locust ammo used is about twice Java's on both sides (sim ~57, Java 26-33): the panel's known Java count
of bins in destroyed locations (the gate leaves ammo rows out), not followed.

## Conclusion

The RL-path term of both gaps is one rule: the sim's scripted dual opponent spots instead of firing a plan with
expected damage < 1 (Princess's rule, applied to every non-RL unit), while Java's dual opponent fires every plan.
Taking it out removes the term on both units and brings dual UrbanMech Woodland within noise of Java. The fix is a
one-line sim change (`and self.princess_controls_opponents` at `game_combat.py:325`) that changes no Princess or
training game; it is left to the director (assignment: no sim-rule fixes). The Princess arm is unaffected: there the
opponent is Princess and spots in Java too, and the RL side spots in neither backend, so this asymmetry has no
counterpart below the detection threshold in training games. Dual Locust BF2 keeps a residual at (0,0) that needs the
swapped Java cell.

## Part 2 (2026-12-18): the fix, the audit, the swapped Java cell

**Fix** (`f24e4d38`, on master `95d3a623`): `game_combat._fire_plan` spots only when `princess_controls_opponents`
(`game_combat.py:325`); the same class of error in the physical phase: `_resolve_physical` declared Princess's kick /
punch for every opponent (`princess_physical`, default on), while Java's dual opponent is an `RLBotClient` whose
`calculatePhysicalTurn` returns null (`RLBotClient.java:1480-1483`): now also gated on `princess_controls_opponents`.
Tests: `test_dual_opponent_never_spots` (now plain), `test_scripted_opponent_declares_no_physical_attack`.

**Audit** of Princess-only rules on a non-Princess opponent (every `is not self.rl_unit` / opponent branch in
`game*.py`, `firing.py`'s spot rule, the physical phase), each against Java's second `RLBotClient`:

| rule | sim before | Java's dual opponent | now |
|---|---|---|---|
| spot instead of trivial fire (T-340) | every non-RL unit | never (`PrincessFireProxy.java:112-128`) | gated (fix) |
| Princess's physical attack | every opponent unless `princess_physical` False | none (`calculatePhysicalTurn` null) | gated (fix) |
| aimed shot at an immobile target | `opponent_aims` (callers set False) | never aims | unchanged: the flag |
| morale, heat maps, posture, deployment | gated on `princess_controls_opponents` | none | unchanged |
| move choice | `opponent_move_source "legal"` | RL legal list | unchanged |
| fire only at a seen enemy | RL: `_rl_can_see`; opponent: no explicit gate | `getTargetableEnemyEntities` (both) | unchanged: 0 phases in 540,000 probe phases where either side had a plan without `unit_fire_los` |

**Who changes** (callers with `opponent_move_source = "legal"`): `outcome_parity.py`'s dual arm (spot; its physical
was already a no-op lambda), `tests/sim_validation/decision_state.py` (firing and physical stubbed: nothing),
tests `test_princess_herding.py`, `test_other_unit_lists_java.py`, `test_deploy_facings.py`,
`sim_validation/test_unit_template.py`, `test_princess_candidates.py` (move lists only). No Princess game, no
training or eval game (`game_hash` both references IDENTICAL, `behaviour_diff` no change: below).
`tests/sim_validation/fire_exchange.py` replays dual-bot Java fire with `opponent_aims = False` but
`opponent_move_source` "princess", so its opponent still spots: T-1010.

### T-1001 decision rule (written before the swapped cell was collected)

Java cell **Locust BF2 rl (7,16) / opp (0,0)**, 400 games, policy seeds 0-399, megamek `6463b6e96d`, auto-wake and
forced withdrawal off, `parity_recollect.py run` (driver unchanged since the T-887 sets but for a docstring), 4 JVMs.
With A = Java's stored RL-path L-W with the RL unit in the corner (+10.5 ± 4.7, 400 games) and B = the new cell's
(RL unit south), the corner-hex term H = (A - B) / 2 and the client term C = (A + B) / 2, SE about 3.3 each:

- **Corner-hex term the sim lacks**: |H| >= 2 SE and |C| < 2 SE (the corner unit loses more whichever client plays
  it); compared to the sim's H (-0.65 ± 0.65 on the fixed tree; the SE is 0.9, corrected in the results): a sim rule at the corner, followed down by start
  hex and round.
- **Java client asymmetry**: |C| >= 2 SE and |H| < 2 SE (the RL client loses more from either hex): a harness / bridge
  term on the Java side (which client is asked first, the RL client's observation), not a sim rule.
- **Neither** (both < 2 SE): the stored (0,0) reading was Java's sample; Locust BF2 is expected within noise of the
  sim when the cell is read as its own pair.
- Both >= 2 SE: reported as mixed.
Also read per side: damage taken by round (corner vs south). The cell is **not** added to `parity_sources.json`: the
gate's group pools its stored start pairs with equal weights, and a third pair (the swap of an existing one) would
change what the accepted table measures; it is a diagnostic of Java's symmetry. Its records stay under
`runs/outcome_parity/javaref-6463b6e96d-nowake-t1001/`.

Prediction: corner-hex term (the sim's swap shows the sim treating both hexes alike; a Java client asymmetry would
show in every dual cell, and UrbanMech Woodland's sides match Java).

### Part 2 results (measured)

**Checklist on `3a71fe23`** (= the fix `f24e4d38` + docs): `game_hash.py check` IDENTICAL on `game_hashes.json`
(320 games) and `game_hashes_long.json` (88), compiled pathfinder; `behaviour_diff.py --base master`: 1,083 states,
0 changed in every family, "no unexpected change" (no `--expect` needed: its grid plays Princess opponents). Unit suite (`-n 4`): 4,917 passed, 712 s. The
fixed tree's dual games equal the probe's no-opp-spot arm (500 of 500 Locust (7,16) games identical), so the
5,000-game numbers above are the fixed tree's.

**Gate** (`outcome_parity.py gate --workers 4 --verbose`, no `--record`, reference `84c1cd0e`; output, sim records
and JSON in `runs/outcome_parity/t1000-gate-3a71fe2/`; 33,600 sim games, 999 s): **no group MOVED or BRANCH**, one
KNOWN (dual Locust BF2: WIN +5.8*, move +0.2; LOSS -2.5, move +2.9), dual UrbanMech Woodland ok (LOSS +5.1, move
+0.2). At the gate's 800 sim games a pair the fix's expected moves (UrbanMech LOSS -3.2, Locust WIN -2.4, from the
5,000-game samples) are 1-1.5 SE of the gate's own sample: the gate's seeds 0-799 happen to land near the old
values (UrbanMech LOSS 28.9 -> 29.1 %, Locust WIN 44.8 -> 45.0 %), while its sides are now symmetric (UrbanMech ammo
used RL / opp 9.13 / 8.65 before, 9.13 / 9.14 after; damage taken 47.0 / 44.8 before, 45.4 / 44.4 after). Every
other group moved under 3 points.

**T-1001: the swapped Java cell** (`runs/outcome_parity/javaref-6463b6e96d-nowake-t1001/`, 00:24-00:46, 4 JVMs,
1,109 games/h): 400 / 400 games, seeds 0-399, 0 failed, every record `backend` java, auto-wake off, Total Warfare
and no Princess in every JVM check, `reported_outcome` = `outcome` in all 400.

| | Java | sim (fixed, 5,000) |
|---|---|---|
| A: RL corner (0,0), L-W (stored, 400) | +10.5 ± 4.7 | -1.7 ± 1.3 |
| B: RL south (7,16), opponent corner, L-W | **-4.5 ± 4.7** | -0.4 ± 1.3 |
| corner-hex term H = (A - B) / 2 | **+7.5 ± 3.3 (z 2.24)** | -0.65 ± 0.9 |
| client term C = (A + B) / 2 | +3.0 ± 3.3 (z 0.90) | -1.05 ± 0.9 |
| damage taken, corner / south unit, A | 37.8 / 33.9 | 36.2 / 35.9 |
| damage taken, corner / south unit, B | 35.5 / 33.9 | 36.2 / 35.3 |

The swapped cell alone sits on the sim (WIN -1.5, z -0.58; LOSS +2.6, z 1.02; DRAW -1.1). **Rule branch: corner-hex
term** (|H| 2.24 SE, |C| 0.9 SE), at the rule's edge: Java's corner unit does worse whichever client plays it, by
~7.5 points of L-W, the sim's by none (difference 8.1 ± 3.4, z 2.4). In both Java cells the corner unit's excess
damage is early: hp lost by round 3 2.8 vs 2.3 (A) and 2.6 vs 2.1 (B), round 8 13.9 vs 12.8 and 14.0 vs 12.4; the sim
2.2 / 2.2 at round 3. So the Locust BF2 residual is a sim-vs-Java difference at the (0,0) corner start in the first
rounds, not an asymmetry of Java's clients. Not followed further (stopping point); first suspects: the corner unit's
deployment facing (sim faces 2; no stored Java facing at (0,0): `tests/data/java_deploy_facings.json` has no such
start) and its first moves' MP / TMM out of the corner.

Prediction (corner-hex term): right, at z 2.24 only.

## Next steps

1. Review of the fix, then `--record --causes` on the integrated tree (proposed cause below).
2. T-1001: the (0,0) corner term: Java's deployment facing at (0,0) (one Java game's first observation, or a corpus
   game from that start) against the sim's 2, then the first two rounds' moves of the corner unit (MP, TMM) on
   both backends; S. If the facing differs, it is a deploy-facing port (T-880's rule) and the cell is re-read.
3. T-1010: `fire_exchange.py`'s dual-bot replays still let the opponent spot.

Proposed causes text for `--record --causes` (dual Locust BF2 stays KNOWN): `{"dual__locust_v_locust__battleforce2":
{"cause": "the (0,0) corner start: Java's corner unit does ~7.5 points of L-W worse from either client (swapped Java
cell), the sim's not; early rounds; RL-path term fixed", "ref": "docs/TODO.md T-1001"}}`.
