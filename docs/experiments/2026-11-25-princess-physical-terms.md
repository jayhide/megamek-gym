# Princess's physical-attack terms in her path score, ported from Java

Date: 2026-11-25 · Status: in progress
Git: megamek-gym `40ed5e0` (before; `megamek_gym/` = `33eb912`) and the port commit (after), clean
worktrees; megamek `81194c0c13` + the scratch dump hook (branch `scratch/physk-dump`, logging only)

## Question

The physical-rate entry (`2026-11-25-princess-physical-rate.md`) found the sim's Princess ending
with her target in a side / rear hex in 13–26 % of adjacent rounds (Java 2–7 %), because
`princess.score_move_parts` credits her own kick at range ≤ 1 for any end facing. A partial scratch
port (arc and standing only, full damage kept) moved the scripted RL side's win share 2–6 points
toward Java in the Preta / Jenner / Locust cells. Port Java's physical terms of the path ranker
exactly, pin them per path against Java's own values on real-Princess decisions, and read what
they do to whole games.

## The rule (Java source, megamek `81194c0c13`)

`BasicPathRanker` has three physical terms, all on a `RIGHT_KICK` and all built on FireControl's
*guess* of the to-hit number (`guessToHitModifierPhysical`, FireControl.java:473–618), not on the
kick's real legality:

1. **Own kick** (`calculateMyKickDamagePotential`, :511–529; only in `evaluateMovedEnemy`, path
   within one hex): `PhysicalInfo(me, EntityState(path), enemy, null)`; 0 at P(hit) ≤ 0.5, else
   `floor(weight / 5) × P`. Into `FiringPhysicalDamage.physicalDamage`, i.e. the bravery term
   (× success probability × bravery 1.5) and `RankedPath.expectedDamage`, the tie-break's
   third key.
2. **The enemy's kick** (`calculateKickDamagePotential`, :428–448; same condition):
   `PhysicalInfo(enemy, null, me, EntityState(path))`, same gate and formula; into the expected
   damage taken.
3. **Flank kick** (`canFlankAndKick`, :209–224, in `evaluateUnmovedEnemy` :285–287): when the
   enemy has not moved, `ceil(weight / 5) × 0.25` if any of nine (hex, facing) combinations behind
   or beside the path's end is among the enemy's potential end positions
   (`PathEnumerator.getUnitPotentialLocations`); into the expected damage taken.

What the guess reads, each found on the logged values before it was written down:

- **The own kick's target state is a dummy.** `initDamage` builds the missing target state as
  `new EntityState(getTarget())` and `getTarget()` is a `Targetable`, so the `Targetable`
  constructor runs: immobile (−4), not prone, no movement — whatever the enemy did. Every own kick
  is therefore piloting − 2 − 4 + attacker movement (+0 / +1 / +2 / +3) + woods + right-leg
  actuators: at piloting 5 TN 1–2 in the open, so P = 1 and the term is the full kick damage
  whenever the kick is in arc, standing and on a legal level.
- **Woods count only on a wooded target hex.** `terrainLevel(WOODS)` of a hex without woods is
  `Terrain.LEVEL_NONE` (`Integer.MIN_VALUE`), so `woodsLevel = level + intervening woods` stays
  below 1 and adds nothing unless the target hex itself is wooded; then it is the level (light 1,
  heavy 2) plus the number of intervening light / heavy woods hexes (each 1) on the line of sight
  between the units' **current** hexes (`LosEffects.calculateLOS(game, shooter, target)`).
- Elevation: attacker base = its current elevation + the level of the path's end hex; for the
  enemy's kick, Princess's height is her current one (prone now: 0).
- Arc: `ARC_FORWARD` of the path's end facing (own kick) / the enemy's secondary facing.
- Impossible: prone at the path's end, a hip critical, sprinting; to-hit > 12 scores 0.
- A prone unit with 1 run MP that gets up runs (`MoveStep.java:2297–2303`): +2, not +1.

## Port

`megamek_gym/sim/princess_physical.py` (new): `physical_context` (the decision's constants),
`my_kick_damage`, `their_kick_damage`, `flank_kick_damage`, `los_woods_count` (the line-of-sight
woods count with Java's heights and divided-line side choice). `princess.score_move_parts` calls
them in place of the old `_kick_damage` terms (own kick: full damage at range ≤ 1 for any facing;
enemy kick: full damage × 0.833 at range ≤ 1; flank kick: omitted); `_order_keys` builds the
context once per decision. `Game._select_opponent_move` passes the RL unit's legal end positions
(hex, facing) for the flank term. `Unit.to_obs_dict` carries `piloting`, `shutdown`,
`movement_type` and per-leg actuator hits (Java's `crit_state` format).

## Pin on Java

`tools/validation/princess_physical_states.py` plays Java games (scripted RL policy against the
real Princess, Woodland mirrors, forced withdrawal off) on the hooked build and stores, per
decision, both units' state as Princess saw it and, per ranked path within one hex of the enemy,
Java's three terms and both kick to-hit numbers; for unmoved-enemy decisions every end hex /
facing with its flank flag and the enemy's potential end positions. Fixture
`tests/data/princess_physical_states.json.gz`; `tests/test_princess_physical.py` asserts the
sim's terms equal Java's per path, exactly.

## Hypothesis and prediction

The exact port makes the facing matter as Java's does: the side / rear share of adjacent rounds
falls from 21–32 % (sim `33eb912`) to within 4 points of Java's 2–7 % in every cell, and the attack
share per adjacent round rises to within 0.08 of Java's. The RL win share moves toward the pooled
Java reference by about what the partial patch did (Preta −4, Jenner −3, Locust −3), and less than
3 points elsewhere; the enemy-kick and flank terms add ≤ 1 point.

## Decision rule (fixed before the whole-game reading)

Six Woodland mirrors, `tools/validation/outcome_parity.py` sim-only, `princess` arm, 600 games per
cell on seeds 0–599, before (`40ed5e0`) and after (the port commit) from clean worktrees, paired by
seed; Java = every withdrawal-off Java game of the cell pooled (the java-reference entry's 1,300
Hunchback / Preta games, 300 for the others, plus any grown cells committed by then).

- **Closes toward Java**: in at least two of the four cells the sim over-reads (Trebuchet, Preta,
  Jenner, Locust) the gap to Java shrinks by ≥ 3 points with paired |z| ≥ 2, and no cell moves
  away from Java by more than 3.
- **Mixed**: some cells move toward and some away by ≥ 3 → report per cell; the port stands
  (it is Java's rule), the residual goes to the path-score row.
- **No change**: every cell within 3 → the side / rear share is still reported; the residual is
  elsewhere.

The port itself is decided by the exact per-path test, not by this reading.

## Runs

## Results

## Conclusion

## Next steps
