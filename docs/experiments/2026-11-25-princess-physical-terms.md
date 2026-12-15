# Princess's physical-attack terms in her path score, ported from Java

> **Bottom line** — *Princess's physical-attack terms in her path score, ported* · kind `sim-port` · verdict `ported`
> **Q:** Does porting Java's own-kick, enemy-kick and flank-kick terms of Princess's path score bring her adjacent play to Java's?
> **A:** Yes, toward Java: exact on 10,194 Java paths; side and rear endings 20-32 % down to 5-11 % (Java 2-7); RL wins fall 3-9 points; remaining gaps to the Java reference +2.8 to +7.8, Hunchback -4.8.

Date: 2026-11-25 · Status: concluded 2026-11-25 — **closes toward Java: the exact port (pinned per path on 120 real-Princess Java games) moves the scripted RL side's wins −9.2 / −6.8 / −6.3 (Trebuchet / Jenner / Locust, paired z −3.9 / −3.7 / −2.9) and −3.3 Preta (z −1.5) toward the pooled Java reference; the side / rear share of adjacent rounds falls from 20–32 % to 5–11 % (Java 2–7 %), the attack share per adjacent round from 0.46–0.70 to 0.69–0.89 (Java 0.61–0.88)**
Git: megamek-gym `40ed5e0` (before; `megamek_gym/` = `33eb912`) and `7d161bc` (after, the port), clean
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

- **Java fixture** (megamek `81194c0c13` + scratch hook `scratch/physk-dump` `4a1d65295e`, scratch worktree
  with its own build; main `../megamek` not touched): `princess_physical_states.py`, 20 games per
  Woodland mirror (six units), 5 lanes, ports 28000–28042, 2026-11-25 20:20–20:27; 544 decisions
  kept (every moved-enemy decision with a path within one hex, 25 unmoved-enemy decisions per
  unit). Two earlier collections with fewer logged fields (MP, weapon readiness, the enemy's
  potential set) were used to find the rules below and are not kept.
- **Whole games**: the physical-rate entry's instrumented runner (`physx/scripts/sim_phys3.py`, patch
  `base`: per adjacent round Princess's relative direction to her target, prone / shutdown, attacks;
  outcome-parity `princess` cell otherwise), 600 games per cell on seeds 0–599 from the `40ed5e0` and
  `7d161bc` worktrees, paired by seed; 6 processes. The before arm reproduces the stored
  `tiebreak-after` sim records' win shares in all six cells.

## Results

### A. The port against Java, per path (`tests/test_princess_physical.py`)

On the 544 decisions (394 moved-enemy, 150 unmoved-enemy): both kick to-hit numbers and all three terms equal Java's on every ranked
path within one hex of the enemy that the sim can represent (10,194 paths, incl. target in a
side / rear hex, a prone target, a target one level up or down, Princess prone, the enemy's kick
gated at P ≤ 0.5, a wooded target hex with woods on the line), and the flank flag on every end
position of the unmoved-enemy decisions (from Java's own potential set). Skipped as not
representable: 8 paths ending in the enemy's hex and 76 prone turns (the sim enumerates neither).
The rules the logged values forced, each a mismatch before it was ported: the dummy target state
of the own kick (−4, no TMM, not prone); `LEVEL_NONE` making line woods count only on a wooded target
hex; `losDivided`'s early return when the shared hexes already block; no kick without a ready weapon
(`getMaxWeaponRange`'s physical floor does not apply to a `BipedMek`); a 1-run-MP get-up runs.

The RL unit's legal end positions match Java's potential set in 143 of 150 unmoved-enemy decisions;
the rest are 2 with 1–2 sim-only positions (pathfinder), 2 prone legged units (Java's prone
turns) and 5 cached Java sets (Java recalculates the enemy's paths only when the enemy's own hex /
facing changed, so the set can be for Princess's or the enemy's earlier position). The flank term
inherits these differences; not reproduced.

### B. Whole games (sim `40ed5e0` → `7d161bc`, 600 paired games per cell; Java pooled reference)

| unit | Java RL win % (n) | before | after | Δ (paired z) | gap to Java before → after | side / rear, no attack: before → after (Java) | attack share per adj. round (Java) | adjacent rounds / game | game length |
|---|---|---|---|---|---|---|---|---|---|
| Trebuchet | 34.7 (300) | 48.2 | 39.0 | −9.2 (−3.9) | +13.5 → +4.3 | 0.27 → 0.05 (0.07) | 0.46 → 0.69 (0.66) | 2.01 → 2.07 | 7.4 → 7.3 |
| Hunchback | 34.6 (1,300) | 31.8 | 29.8 | −2.0 (−1.1) | −2.8 → −4.8 | 0.24 → 0.05 (0.03) | 0.53 → 0.72 (0.61) | 2.32 → 2.24 | 9.2 → 8.9 |
| Preta | 19.0 (1,300) | 29.5 | 26.2 | −3.3 (−1.5) | +10.5 → +7.2 | 0.27 → 0.07 (0.02) | 0.70 → 0.89 (0.88) | 8.19 → 7.53 | 15.2 → 14.4 |
| Jenner | 21.7 (300) | 31.3 | 24.5 | −6.8 (−3.7) | +9.6 → +2.8 | 0.20 → 0.06 (0.04) | 0.61 → 0.81 (0.79) | 3.94 → 3.66 | 8.3 → 7.2 |
| Locust | 12.0 (300) | 26.2 | 19.8 | −6.3 (−2.9) | +14.2 → +7.8 | 0.21 → 0.06 (0.05) | 0.62 → 0.87 (0.85) | 6.63 → 6.30 | 12.5 → 11.1 |
| UrbanMech | 25.7 (300) | 24.8 | 23.7 | −1.2 (−0.7) | −0.9 → −2.0 | 0.32 → 0.11 (0.04) | 0.56 → 0.79 (0.83) | 5.91 → 4.96 | 18.9 → 17.4 |

Java's side / rear and attack shares are carried over from the physical-rate entry (300 / 150-game
collections, `81194c0c13`); its win shares are the java-reference entry's pooled cells.

### C. The tie-break reading with the terms in

On the tie-break fixture (`tests/data/princess_tie_states.json.gz`, 564 decisions with Java's move
enumerated) Java's move is among the sim's best-rank moves in 365 decisions after the port, 393
before; the keys still put no jointly tied move above Java's except the three known longer paths
(`TestJavaTieBreak` unchanged). Of the −28: −16 with only the own kick ported (the old full credit
had tied her facings at range 1, which hid differences in the other terms: the path-score row's
topic), the rest from the enemy's kick, which reads the RL unit's movement type — the tie fixture
stores the RL unit with no movement when it moved first (scored as standing still: +0 instead of
+1–3); with its movement taken as a run the count is 377. A fixture gap, filed as a row. The
expected-damage key now carries Java's own-kick value, so among rank-tied paths the ones in kick
arc lead, as in Java.

### D. Incidental changes

- **Reply oracle** (`reply.py`, `princess_reply_channels` and the predicted-reply diagnostics): it
  now passes the moved RL unit's movement type, MP and prone state into Princess's score (the
  enemy's kick reads them). Seeds 120–125 match the live reply again; on Woodland seeds 0–59 the
  oracle misses 5 rounds (before the port: 2), 4 of the documented kind (the filter drops the
  path with most hexes moved through the RL hex), 1 a prone RL unit that stood up. Checkpoints
  trained with the reply blocks see a different reply.
- **`opponent_move_epsilon` / top-k**: `rank_moves` uses the new scores.
- **Shut-down RL unit**: scored as moved before its turn (`evaluateAsMoved`), so its reach set
  and flank term are not used and her own kick is.
- **Speed**: no measurable cost (7.4 vs 8.0 ms per Princess decision incl. the RL unit's
  enumeration, 160 decisions; noise).
- **`passive_opponent_starts.json`** (`exclude_passive_opponent_starts`) was re-measured with the
  tie-break port (`aad0594`), not with this one; its test still passes. Re-measure before the
  scoreboard retrain.
- **Seeded tests re-pinned**: `test_reply::test_known_hex_miss` Woodland seed 24 → 41 (24's miss is
  gone; 41's is of the documented kind). No other seeded test changed.

### E. What the port does and does not lean on

- The terms call none of `melee.select_best_physical`, `compute_kick_tn` / `compute_punch_tn` or
  `melee._P_2D6_GE`: the to-hit is the guess's own sum (no small-cockpit +1 — Java's guess has none
  either), the probability is `firing.to_hit_probability` (Java's truncated `oddsAbove` table), and
  no hit table is involved. The review findings on `select_best_physical` (kick-miss formula,
  target-fall term, evaluation order, double-punch damage, n/36 odds), the small-cockpit +1 on the
  real attacks and the kick-down punch table are therefore neither needed for nor masked by the
  per-path test; they do act in the whole-game reading (which attack she declares once adjacent).
- The whole-game reading is taken with the sim's `hexes_moved` cumulative across forward /
  backward gear changes (Java resets it, `MoveStep.java:484-488`), which inflates the tie-break's
  second key at board edges; the fixture test feeds Java's own `getHexesMoved` per path, so the
  enemy-kick TMM it pins is Java's, while the game passes the sim's value.

### F. Suites (final tree `7d161bc`)

Unit (1,460 passed), `-m integration` (17 passed), `-m validation` (port 28000, 5 trace workers): first run 149
passed, 1 failed — `test_val_leg_loss.py::TestMovement::test_legal_moves` (assertion message not
kept by the output filter); the test passed 5 times alone (ports 28200–28380) and in a second full
validation run (150 passed). The port does not touch move enumeration; filed with the flaky-trace
row (collector under load).

## Conclusion

**Decision rule: closes toward Java.** Three of the four over-read cells close by ≥ 3 points with
|z| ≥ 2 (Trebuchet +13.5 → +4.3, Jenner +9.6 → +2.8, Locust +14.2 → +7.8), the Preta by 3.3 at z −1.5;
no cell moves away by more than 3 (Hunchback −2.8 → −4.8, UrbanMech −0.9 → −2.0). The facing
mechanism is closed: side / rear 5–7 % in five cells (Java 2–7 %), UrbanMech 11 % (Java 4 %).

Prediction: right on the mechanism and the direction, wrong on the size — the Trebuchet moved
−9.2 (predicted < 3) and the Jenner / Locust about twice the partial patch's −3.3. The partial
patch kept full kick damage everywhere and had no woods / gate / enemy-kick rules; the exact port
also changes her choice between two in-arc facings and when she is credited at all. Side / rear
within 4 points of Java in every cell: wrong for the UrbanMech (7) and the Preta (5).

What remains of the gap: Preta +7.2, Locust +7.8 (Java cells of 1,300 / 300 games), Hunchback −4.8;
the run overshoot and path-score differences of the tie-break entry are the path-score row's.

## Next steps

BACKLOG rows (proposed): prone turns in Princess's paths; a 1-run-MP get-up is a run in the game
too; the tie-state fixture's RL movement. The path-score row gets the tie-fixture reading (C).

## Addendum (2026-11-25, review of `7d161bc`)

**Fix: the AMS is a ready weapon.** `princess_physical._in_weapon_range` (the range check of the
kick guess) counted only the sim's weapon list, which leaves out the AMS; Java's
`Entity.getMaxWeaponRange` loops every `WeaponMounted` (Entity.java:15786-15826) and the AMS is
one (`CLAMS`: long range 1, CLAMS.java:67-71), so a Preta with both PPCs gone and its AMS working
still kicks in Java's guess and did not in the sim's. The sim's observation dict now carries
`ams_ready` (None without an AMS) and the check reads it; Java's observation already lists the AMS
among the weapons. Test: `tests/test_princess_physical.py::TestInputs::test_ams_is_a_ready_weapon`.
No fixture decision has the state (a Preta with no PPC and a working AMS), so the per-path pin did
not see it.

**What the skipped paths are** (counted on the fixture, among the paths within one hex that Java
logged; "best" = highest rank among those, not necessarily her chosen path):
- the 8 paths ending in the enemy's hex (one per decision) are the best logged path in 5 of the 8
  decisions: Java ranks a run that ends in the enemy's hex, with full own-kick credit; the sim's
  moves never end there (the live game's legality filter refuses it), so Java's ranking apparently
  rests on such a path being clipped to the adjacent hex at execution. BACKLOG "Princess ranks
  paths ending in the enemy's hex".
- prone-turn paths (Java's `PronePathFinder`, not enumerated by the sim) occur in 15 decisions and
  are the best logged path in 9 (BACKLOG "Princess's prone turns", count added).

**Limits of the pin.** All decisions are Woodland mirrors with both units at elevation 0 above
their hexes; Princess is never immobile in them; per path, the MP used, hexes moved and jump flag
and the enemy's movement type are taken from Java's records, not from the sim's pathfinder (that
the sim produces the same paths and values is the tie-break / hexes-moved entries' question).

**Predictor checkpoints.** The frozen `EnemyHexHead` checkpoints behind `predicted_reply_channels`
were trained against the Princess before this port (and before the tie-break, hexes-moved and
melee ports): their predicted enemy hex is a model of the old Princess, so the predicted-reply
layout must be retrained before any comparison on the current sim.
