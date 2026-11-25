# Simultaneous weapon fire (and what the Java dice replay found behind it)

Date: 2026-11-25
Status: concluded
BACKLOG rows: "Sim: resolve weapon fire simultaneously" (from [outcome parity](2026-11-25-outcome-parity.md)),
"Terrain to-hit modifier: woods on the line to a higher target" (from [fire-plan parity](2026-11-25-fire-plan-parity.md))
Venue: workstation. Java: megamek `e860de8d54` compiled in a clean worktree (`../megamek-wt-simfire`), ports 31000+.

## Question

Two rule gaps against Java, both already measured from outside:

1. The sim resolved the RL unit's volley, applied it, and let the opponent fire with what was
   left: an opponent destroyed by the volley did not shoot back. Java resolves a firing phase on
   the state the phase starts with.
2. The sim gave +1 to hit too many for woods on a line to a higher target (6 of 668 weapons in
   the fire-plan review sample).

## What Java does (read from the source, then checked on Java's dice)

`TWPhaseEndManager`, FIRING: `resolveAllButWeaponAttacks` (torso twists) → `resolveOnlyWeaponAttacks`
→ `assignAMS` → `handleAttacks` → `applyBuildingDamage` → `checkForPSRFromDamage` →
`resolvePilotingRolls`.

- `resolveOnlyWeaponAttacks` builds one `WeaponHandler` per declared attack, in the order the
  attacks were received (firing turns follow initiative: the side that moved first fires first).
  The handler's constructor computes nothing new but **rolls the to-hit dice and spends the
  ammunition**; the to-hit number comes from `WeaponAttackAction.toHit` on the state at that
  moment. So every to-hit number, every to-hit roll and every round of ammunition of the phase is
  fixed before any damage.
- `assignAMS`: an anti-missile system is assigned to one attack per phase — among the missile
  attacks that hit and whose attacker is in its arc, the one with the highest expected damage,
  the first of equals.
- `handleAttacks` then applies the attacks one by one, in the same order. `WeaponHandler.handle`
  never looks at the attacker again: a unit destroyed, or a weapon or arm lost, earlier in the
  phase still delivers its attack (equipment hit in a phase is marked destroyed in
  `Entity.applyDamage`, at the end of the phase). The *target* takes damage as it stands when the
  attack is handled, and keeps taking it once doomed.
- Heat is collected and applied in the heat phase; piloting rolls (20+ damage, leg, gyro) are
  made after all attacks.

Consequences the old sim got wrong: the answer of a destroyed unit; to-hit numbers after sensor /
actuator hits taken in the same phase; a bin's last round still in it when a critical hit lands
on the bin (it explodes in the sim, not in Java).

## Prediction and decision rule (written before the measurement)

- Instrument: `tools/validation/outcome_parity.py run --backends sim --arms dual` (one scripted
  policy on both sides of each mirror, 2,000 games per unit) against the Java records in
  `runs/outcome_parity/reading-clean/` (400 games per unit).
- Before (sim `c22e637`, `runs/outcome_parity/sim-c22e637/`): RL-role WIN − LOSS summed over the
  six mirrors is positive; the outcome-parity entry measured 54.0 / 40.5 for the Trebuchet on the
  older sim, Java 46.5 / 45.0.
- **Confirmed** if, without any tool switch, |WIN − LOSS| is within 2 standard errors
  (≈ 4.4 points at 2,000 games) in every mirror. **Rejected** if a mirror keeps a role advantage
  beyond that. Agreement of the WIN / LOSS / DRAW split with Java's dual arm is reported per
  unit, not part of the rule (leg-loss end, pilot damage and withdrawal are still different).
- Java check of the rule itself: firing phases of pinned Java duels replayed through
  `Game._resolve_firing()` on Java's dice, final state exact (`tests/test_val_fire_exchange.py`).

## Result

Commits: `2d11cf6` (simultaneous fire), `7b2f8c1` (woods). Sim readings from clean worktrees at
those commits; Java `e860de8d54` from a clean worktree.

### 1. Simultaneous fire

`firing.declare_fire` (every unit: to-hit number, to-hit roll, ammunition, nothing damaged) →
`assign_ams` → `resolve_volley` per unit in firing-turn order (`Game._resolve_firing`).

Mirror symmetry, `outcome_parity.py --arms dual`, 2,000 sim games per unit (WIN / LOSS / DRAW of
the RL role, z of WIN − LOSS):

| unit | Java (400) | sim `c22e637` | sim `2d11cf6` | sim `2d11cf6`, `--sim-order java` |
|---|---|---|---|---|
| Hunchback | 44.5 / 38.8 / 16.8 (+1.3) | 44.8 / 44.4 / 10.8 (+0.2) | 42.5 / 45.0 / 12.4 (−1.2) | 42.0 / 43.3 / 14.8 (−0.7) |
| Jenner | 46.5 / 47.8 / 5.8 (−0.3) | 48.6 / 48.8 / 2.6 (−0.1) | 46.5 / 47.9 / 5.6 (−0.6) | 48.5 / 46.7 / 4.8 (+0.8) |
| Locust | 36.0 / 38.8 / 25.2 (−0.6) | 33.8 / 40.0 / 26.2 (−3.3) | 32.6 / 40.4 / 27.0 (−4.1) | 35.8 / 38.4 / 25.9 (−1.4) |
| Preta | 45.0 / 49.8 / 5.2 (−1.0) | 45.8 / 50.8 / 3.5 (−2.3) | 46.9 / 48.4 / 4.8 (−0.7) | 48.6 / 46.1 / 5.2 (+1.1) |
| Trebuchet | 46.5 / 45.0 / 8.5 (+0.3) | 49.2 / 45.9 / 5.0 (+1.5) | 47.0 / 47.3 / 5.7 (−0.1) | 47.5 / 43.8 / 8.8 (+1.7) |
| UrbanMech | 25.2 / 31.5 / 43.2 (−1.7) | 30.4 / 29.2 / 40.4 (+0.7) | 28.8 / 29.9 / 41.4 (−0.6) | 29.9 / 27.8 / 42.4 (+1.3) |

Reading against the rule: **five of six mirrors are within 2 standard errors; the Locust is not
(−4.1, against the RL role), so the rule as written is not met.** The asymmetry that is left is
not in the firing phase: with the tool's `--sim-order java` (the policy decides after the
opponent's move in rounds where the opponent moves first — the open "observation before the
opponent's move" decision) all six are within 2 standard errors (largest 1.7). The firing phase
itself is role-symmetric by construction, checked on one dice stream with the roles swapped
(`test_simultaneous_fire.py::test_roles_are_symmetric`).

The prediction was partly wrong about the starting point: on `c22e637` (after the fire-control
port) the summed RL-role advantage was already gone in this arm (the 54.0 / 40.5 of the
outcome-parity entry was measured on `367da2a`); what the fix changes at this commit is the
Trebuchet (+3.3 → −0.3), the Preta (−5.0 → −1.5) and the draws (every unit but the Locust within
1.7 points of Java's, was up to 6 below).

### 2. Woods on a line to a higher target

`los._terrain_modifier_divided` took a hex's position in the split-line list for its distance:
the hex behind the first split pair, two hexes out, counted as adjacent to the attacker, so woods
no taller than the higher unit were counted on the uphill shot. Java: hex distance 1. Changed hex
pairs with LOS: Woodland 167 of 41,960, BattleForce 2 50 of 49,900, Grasslands 259 of 178,818,
Desert Mountain 2 and Downtown none. The fire-plan validator now compares every to-hit number
Java reports per weapon: 286 numbers on 11 Java games, all equal (15 of the 30 on the three
review hex pairs differed before).

### Sizing for the scoreboard (not a re-measurement)

Frozen Woodland mirror checkpoints, 400 greedy games, seed 1 (`eval.py`, standard error ≈ 2.3):

| checkpoint | `0d4aa63` | master `7b2f8c1` | branch `8525c46` |
|---|---|---|---|
| `cnn-mir-hbk-woodland-reach` | 74.5 | 71.5 | 69.2 |
| `cnn-mir-jenner-woodland-reach` | 59.7 | 61.5 | 54.0 |
| `cnn-mir-locust-woodland-reach` | 85.7 | 85.2 | 78.7 |
| `cnn-mir-treb-woodland-reach` | 76.5 | 73.2 | 78.7 |

Scripted policy vs the sim Princess (`--arms princess`, 2,000 games, WIN %): `c22e637` →
`2d11cf6`: Hunchback 32.0 → 27.4, Jenner 27.2 → 26.9, Locust 14.2 → 15.2, Preta 25.4 → 24.9,
Trebuchet 41.5 → 38.1, UrbanMech 36.1 → 32.0. So the two master fixes cost the RL side 0–5 points
per cell; the branch moves cells by up to 7 more, in both directions.

### What else moved (incidental, all listed)

- AMS: one engagement per phase, only on an attacker in its arc, decided before damage (was:
  every salvo, any direction).
- A destroyed target keeps taking the rest of the phase's hits (terminal armor / damage reward
  include them).
- Dice are consumed in Java's order (all to-hit rolls first, loser of initiative first): every
  seeded game is a different game.
- `resolve_firing()` (one volley) returns `twist` / `flip_arms` also for a unit that cannot fire.
- `outcome_parity.py`: `--sim-fire` removed; with `--sim-leg-end off` a prone unit a leg short
  that survives the game is `alive`, not `leg_prone`.
- `test_reply` / `test_pred_reply`: seeded coverage assertions adjusted to the new trajectories;
  the reply predictor's path-filter approximation misses one reply hex in 22 on Desert Mountain
  (documented approximation, first counter-example).

Not changed: building absorption still uses the running CF (Java: CF at phase start).

## Branch `weapon-damage-resolution`: what the Java dice replay found behind the firing phase

Replaying Java's dice through `Game._resolve_firing()` (`tests/sim_validation/fire_exchange.py`)
needs the damage of each attack to come out as Java's, and it did not. Six rules of weapon-damage
resolution differed; each was read in the Java source and is fixed on this branch (not on master:
outside the assignment, parked for a decision):

| rule | Java | sim before |
|---|---|---|
| Through-armor critical (location roll 2) | one more roll on the critical table, made although the armor holds; lost if the location was destroyed earlier in the phase (`TWDamageManager`: `crits = 1`, `criticalEntity`) | a guaranteed critical, only when the hit reached the structure |
| SRM salvos | each missile rolls its own location (`SRMHandler.calculateNumCluster` = 1) | groups of 5 missiles on one location (10-point hits) |
| Critical roll of 12 on an arm or leg | the limb is blown off | three critical hits |
| Hit table | rear = 60° behind the unit, sides = 60° each next to it, front = the other 180°; on a boundary the defender's side of the divided line (`Entity.sideTable`) | front ±60°, sides 60°–120°, rear 120°–240° |
| Leg hit on a target behind partial cover | strikes the cover (`Mek.removePartialCoverHits`) | damages the leg |
| Hit on a destroyed head | nothing transfers (`Mek.getTransferLocation`) | transferred to the center torso |

With them, 56 Java duels (122 firing phases, 620 hits, 576 critical rolls, 79 hits landed by a unit
destroyed earlier in the phase, 19 mutual kills, 48 AMS phases, resolution order checked in 103
phases) replay without a difference; eight are pinned as `tests/test_val_fire_exchange.py`.
