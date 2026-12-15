# Simultaneous weapon fire (and what the Java dice replay found behind it)

> **Bottom line** — *Simultaneous weapon fire and uphill-woods to-hit* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim resolve a firing phase, and woods on a line to a higher target, as Java does?
> **A:** Fixed both: all attacks declared before any resolves, AMS once a phase; woods gave +1 too many on 0.1-0.4 % of hex pairs. Costs frozen policies 0-5 points; critical-transfer fix brings Locust engine kills to Java's.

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
- `test_reply` / `test_pred_reply`: seeded coverage assertions adjusted to the new trajectories.
  *Corrected 2026-11-25 (merge review):* the reply predictor's path-filter approximation missing a
  reply hex is not new with `2d11cf6`. On 120 seeds per board the miss rate was 6 of 497 and 7 of
  426 compared rounds before that commit and 5 of 447 and 6 of 402 after it (about 1.3 % either
  way); the six seeds the test plays simply had none before and one after (Desert Mountain seed
  103, round 3). The test no longer allows "one miss": it compares the list of misses with the
  pinned one (see "Merged" below).

Not changed: building absorption still uses the running CF (Java: CF at phase start).

## Branch `weapon-damage-resolution`: what the Java dice replay found behind the firing phase

Replaying Java's dice through `Game._resolve_firing()` (`tests/sim_validation/fire_exchange.py`)
needs the damage of each attack to come out as Java's, and it did not. Six rules of weapon-damage
resolution differed; each was read in the Java source and fixed on the branch (`8525c46`; merged
into master 2026-11-25 as `63d7ed5` after an independent review, see "Merged" below):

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

### What the six rules also change (not in the table above)

- **Kicks, punches and falls go through the same code and are not covered by the Java replay.**
  `melee.resolve_physical_attack` takes its hit table from `determine_hit_side` (`melee.py:400`),
  and fall damage and physical damage are applied by `apply_damage` (`game_psr.py:117`): they now
  use the new side arcs, a limb is blown off on a critical roll of 12, nothing transfers out of a
  destroyed head, and a fall group located on a roll of 2 makes the through-armor critical roll.
  The replay (`test_val_fire_exchange.py`) skips every phase with a physical attack and compares
  units that fell on `destroyed` only, so these paths rest on the Java source reading and the
  older `test_val_psr_falls.py` / `test_val_get_up.py` / `melee_trace` checks.
- **A blown-off limb zeroes its armor and structure at once.** The damage-based reward terms
  (DamageDelta, LocationDestruction, terminal armor) see the whole remaining limb as lost in one
  step, on either side, where three critical hits cost no hit points before.
- **Leg hits on partial cover deal 0.** A located hit that deals nothing is new: on a covered
  target the legs' share of the table (front table: rolls 5 and 9, 8 of 36) no longer counts for
  damage, the 20-point piloting-roll threshold or the reward.
- **SRMs in buildings are absorbed per missile.** Building absorption is per located hit; with one
  location per missile a 2-point SRM hit is absorbed whole more often than a 10-point group was
  (Downtown).
- **The woods fix (`7b2f8c1`) moves every to-hit consumer**, not only the attack rolls: both
  units' fire plans (`best_firing_plan` ranks plans by to-hit odds), whatever else reads
  `LosTable.terrain_modifier` / `compute_to_hit`, and the expected-damage planes of both reply
  blocks (`princess_reply_channels`, `predicted_reply_channels`; `reply.py::expected_damage`) —
  checkpoints trained with either block see shifted inputs on the changed hex pairs. The
  board-edge fix below does the same on its (fewer) pairs.

### Merged (2026-11-25): three fixes from the review, each pinned on Java

1. **Lines along the board edge.** `los._intervening_split` walked the board's neighbour table and
   dropped hexes that are off the board, so on a line along the edge (one hex of every split pair
   is off it) the (left, right, centre) stride of the list was shifted: the on-board hex of a pair
   was read as a centre hex, or the pair was not scored at all. Java keeps off-board coordinates
   in the line (`Coords.intervening`, `Coords.java:585-611`) and scores them as empty
   (`LosEffects.losForCoords`, `LosEffects.java:1238`). The walk now does the same. This was not
   only the new `divided_left_better`: **all three older consumers were wrong on those lines**
   (divided-line LOS, terrain modifier, partial cover), a Java discrepancy that predates the
   branch. Changed hex pairs (LOS / terrain modifier / partial cover): Woodland 0 / 3 / 0, Desert
   Mountain 2 6 / 0 / 7, BattleForce 2 none, City (Downtown) 14 / 0 / 4, Grasslands 2 / 22 / 5.
   Java: woods beside the edge line (8,0)–(10,0) on Woodland are +1 to hit and the defender's
   side (`boundary_edge_*` duels: to-hit numbers 6 / 8 where the sim had 5 / 7, rear table where
   the sim had right); the hill beside (6,0)–(8,0) on Desert Mountain gives partial cover, the
   level-4 hill beside (4,0)–(6,0) blocks the line (`test_val_fire_plan.py::
   test_line_along_the_board_edge`; the sim had no cover and a clear line).
2. **Target height on a boundary line.** `divided_left_better` drew the line to the target hex's
   floor; Java to `curHex.floor() + getElevation()` (`Entity.java:12101-12107`,
   `LosEffects.buildAttackInfo`, `LosEffects.java:1677-1678`): a mek in depth-1 water is two below
   the surface, a mek on a roof or bridge deck is up by the roof / deck. Fixed
   (`los._mek_elevation`). On the five supported boards no hex pair within 3 hexes and with line of
   sight changes with a target in water or on a bridge; 17 change on Downtown with the target on a
   roof, all on roofs no supported mek can stand on (CF 15) or reach (9 levels). So no game moves;
   pinned on a synthetic board (`test_damage_resolution.py::TestDividedLineGeometry`), no Java
   fixture.
3. **The boundary rule itself, on Java.** The unit test of the "defender's side of the line" rule
   asserted the sim against its own function. Seven Java duels now pin it
   (`test_val_fire_exchange.py::TestHitTableBoundary`): a Locust fires at a disarmed Hunchback that
   turns through the four facings putting the attacker 90 / 150 / 210 / 270° off it, on lines with
   woods on one side (each side), a hill one level above the target on one side (each side), the
   board edge (each side) and open ground; 15 firing phases each, 201 located hits, the table of
   every hit equal to Java's, with to-hit number and partial cover. The unit test now asserts the
   tables Java gave on those hex pairs.

Also in the merge:

- The replay validator rebuilt a unit without the unhit slots of a multi-slot item destroyed in an
  earlier phase (`Unit.spent_slots`), and reported a Java critical on such a slot as "no such slot"
  (found on a 14-phase hold duel: second critical on an AC/20). `fire_exchange._sync_spent_slots`
  takes them from Java's slot table. Test harness only.
- `test_reply`: `hex_ok >= n - 1` replaced by an exact list of misses. On the merged sim the six
  seeds have none on either board (the seed-103 miss belonged to the `2d11cf6` trajectories), and
  the approximation is pinned as the documented exception on one known round per board
  (`test_known_hex_miss`: Desert Mountain seed 35 round 4, BattleForce 2 seed 97 round 3). Merged
  sim, seeds 0–119: 8 of 443 and 6 of 381 compared rounds.

Still not ported in the firing phase (sim-status "Weapon-fire simultaneity"): with several
opponents Java resolves attacks in the order the units' firing turns were played, interleaved per
unit turn (`TWGameManager.resolveOnlyWeaponAttacks`, ~line 10766; the sim: RL unit, then
opponents, or the reverse); a defender's AMS arc uses the torso twist it declared this phase;
building absorption from the CF at phase start. (The inward transfer of critical hits, listed here
until `9681c36`, is ported: next section.)

## Addendum 2026-11-25: critical hits move inward (`9681c36`)

**Java** (`TWGameManager.criticalEntity`, megamek `98da86c89a`, lines 23103–23112): after the
roll has given a number of hits, `while (en.canTransferCriticalSlots(loc) && transfer location
exists) loc = en.getTransferLocation(loc)`, then all the hits are rolled in that location.
`Entity.canTransferCriticalSlots` (5546): every slot of the location is null, never hittable, or
**destroyed**. A critical hit marks a slot *hit*; `Entity.applyDamage` (7402–7410) turns hit into
destroyed when the phase is over. `Mek.getTransferLocation` (2454): arm / leg → side torso →
center torso, nothing out of the head or the center torso. So:

- a location whose slots were all hit in earlier phases, or that never had one, passes every hit
  of the roll inward, through a side torso destroyed in an earlier phase as well;
- a slot hit in this phase blocks the transfer: a second roll on the location in the same phase
  stays there and is lost (report 6340);
- the transfer is decided once, before the first hit: the rest of a roll that uses up its own
  location is lost, not moved;
- the roll's table comes first: a 12 on a limb blows it off whatever its slots, a 12 on an empty
  side torso is three hits in the center torso.

The sim dropped all of these. Now `firing.critical_transfer_location`, called once per roll in
`_check_critical`; `Unit.crit_locs_this_phase` holds the locations with a slot hit since the
phase's damage started (reset with `locs_lost_this_phase`).

**What the row did not expect**: the Locust LCT-1V has no critical slot in either side torso (the
five other units have at least two in every location), so in Java every critical hit rolled on a
Locust side torso — location results 6 and 8 on the front table — goes to the center torso's
engine, gyro, laser or machine-gun ammunition from the first round. That is the Locust's share of
"engine and gyro critical hits two to three times as frequent in Java"
([outcome parity](2026-11-25-outcome-parity.md) §5).

**Pinned on Java's dice** (`tests/test_val_fire_exchange.py::TestCriticalTransfer`, three more
hold duels; the replay takes each critical record's location from Java and fails when the sim
applies the hits elsewhere; without the rule the three fixtures give 11, 2 and 10 differences):

| Fixture | What Java did |
|---|---|
| `exchange_crit_transfer_locust` (Locust at a disarmed Hunchback, AC/20 bins dry, left side bare) | round 2: roll 11 on LT takes both ammunition slots; rounds 3–5: rolls 11, 10, 10 on LT are applied in CT (gyro + engine, heat sink + engine, engine + gyro) |
| `exchange_crit_transfer_jenner` (Jenner at the same Hunchback) | round 1: roll 12 on LT, three hits, two slots, the third lost; a later roll of 8 on LT in the same phase stays in LT and is lost; round 3: roll 10 on LT applied in CT (gyro, engine) |
| `exchange_crit_transfer_bare_locusts` (two Locusts, no side-torso armor) | four rolls on RT / LT in rounds 1, 3 (two) and 5, all applied in CT (engine ×4, medium laser, gyro) |

Not Java-checked: the transfer on fall and physical damage (same code, phases the replay skips),
the arm → side torso → center torso chain and the pass through a side torso destroyed in an
earlier phase (source reading, `tests/test_damage_resolution.py::TestCriticalTransfer`).

**Sizing** (asked for with the fix; not a scoreboard re-measurement). Both sides scripted
(`outcome_parity.py --arms dual --sim-order java --sim-leg-end off`, Woodland mirrors), 2,000 sim
games per cell from clean worktrees at `97db09a` (before) and `9681c36` (after), against Java's
400 games per cell in `runs/outcome_parity/reading-clean/`; records in
`runs/outcome_parity/crit-transfer-{97db09a,9681c36}/`. Share of games in which a unit goes out
that way; hits per unit and game.

| Mirror | | engine kill % | ammo explosion % | center torso % | engine hits | gyro hits | W / L / D |
|---|---|---|---|---|---|---|---|
| Locust | sim before | 1.2 | 14.2 | 54.0 | 0.21 | 0.15 | 34.0 / 37.5 / 28.5 |
| | sim after | **9.9** | **28.0** | **36.0** | **0.42** | **0.29** | 34.6 / 41.1 / 24.3 |
| | Java | 8.8 | 22.5 | 40.0 | 0.45 | 0.33 | 36.0 / 38.8 / 25.2 |
| Jenner | sim before | 5.3 | 44.8 | 40.6 | 0.28 | 0.20 | 48.6 / 46.5 / 4.9 |
| | sim after | 6.1 | 44.4 | 39.9 | 0.29 | 0.22 | 48.9 / 46.2 / 4.9 |
| | Java | 7.0 | 44.5 | 40.2 | 0.28 | 0.24 | 46.5 / 47.8 / 5.8 |
| Trebuchet | sim before | 12.2 | 67.5 | 12.4 | 0.29 | 0.24 | 47.8 / 44.0 / 8.2 |
| | sim after | 12.6 | 67.6 | 12.1 | 0.29 | 0.24 | 47.9 / 44.0 / 8.2 |
| | Java | 10.2 | 69.5 | 10.8 | 0.26 | 0.23 | 46.5 / 45.0 / 8.5 |

- **Locust: the gap closes.** Engine kills 1.2 → 9.9 % against Java's 8.8, engine hits 0.21 →
  0.42 (0.45), gyro hits 0.15 → 0.29 (0.33), draws 28.5 → 24.3 (25.2), game length 27.1 → 25.2
  rounds (25.6). Ammunition explosions go from too few to slightly too many (28.0 against 22.5,
  z ≈ 2.4 on Java's 400 games; center torso 36.0 against 40.0): BACKLOG row. The Locust's loss
  share in the RL role (41.1 against 34.6 wins) is the start-hex asymmetry already in the BACKLOG.
- **Jenner, Trebuchet: no gap left to close and the rule does not move them** (every figure
  within Java's noise before and after). The two-to-three-fold difference the parity entry measured
  at sim `367da2a` was closed for these two by the weapon-damage merge (through-armor critical as
  a roll); they reach an empty location only after several critical hits.
- Not measured: the Princess arm, the other three mirrors, frozen policies. The Hunchback
  (left torso: two slots) and the UrbanMech after dry bins are where else the rule acts.

## Addendum 2026-11-30: two rules from the physical-phase dice replay (branch `physical-dice-replay`)

The kick / punch / fall replay (`tests/sim_validation/physical_exchange.py`, `92129c3`) pinned two
differences as strict xfails. Both are ported, from the Java source, and the replay now compares
those rounds exactly (its `known` filing is gone).

1. **Physical attacks are declared before any resolves; a double punch goes left arm first.**
   `TWGameManager.resolvePhysicalAttacks` runs `preTreatPhysicalAttack` on every declared attack
   (to-hit number and hit / side tables, damage, the to-hit roll; for a punch both arms, `pr.roll`
   then `pr.rollRight`, TWGameManager.java:11423-11446, 28419-28500) and only then resolves each
   (`resolvePhysicalAttack`: a double punch left, then right, :28600-28607). The sim now does the
   same: `melee.declare_physical_attack` / `resolve_declared_attack`, and `Game._resolve_physical`
   chooses and declares every opponent's attack before the first resolves. What changes: a double
   punch's dice order (left roll, right roll, then locations), its resolution order and its second
   to-hit (no −4 for a pilot the first punch knocked out); in 1 v N the second Princess chooses and
   rolls before the first one's damage, and a second attack still resolves after the first killed
   the RL unit (Java does not check; the game is over either way). Not ported: Java draws an unused
   right-arm roll for a single punch (`pr.rollRight` is always drawn); it changes nothing but the
   dice stream. Not checked: the order of several Princess units' physical turns (the sim keeps its
   unit order).
2. **A blown-off limb keeps its heat sinks.** `Entity.destroyLocation(loc, true)` marks the mounts
   missing (Entity.java:12518-12527, 12548-12549), and `Mek.getHeatCapacity` /
   `Mek.sinksUnderwater` skip only destroyed or breached sinks (Mek.java:1576, 1650):
   `Unit.blown_off_sinks`. Capacity feeds the heat phase, Princess's heat budget and Battle Value
   (`MekBVCalculator.java:323` reads `getHeatCapacity`), so all follow; a blown-off leg's sinks
   count toward the depth-1 bonus. Applies to a limb blown off by a 12 and to the arm a destroyed
   side torso takes (Java's dependent location is blown off). Left as it was after reading the
   source: the limb's jump jets are lost (`Mek.getJumpMP` counts `isOperable`, and missing is
   inoperable) and its slots are not hittable.

**Replay** (stored 40 games of `92129c3`'s collection, no JVM): 366 attacks, 96 double punches (23
with both landing), 1 limb with sinks blown off, 0 differences (before: 124 messages filed as
`double_punch_order`, 1 as `blown_off_heat_sinks`). One round reads differently and is now Java's:
`physical_trebuchet_jenner` round 2, where the left punch blew the Jenner's right leg off and the
right punch, landing on the leg that was gone, went to the right torso and set off its ammunition
(Java: Jenner destroyed; the sim used to make the fall that Java never rolled). Live session
(`-m validation`, 8 new games): 13 double punches, 2 Hunchback legs blown off with their sinks, all
exact; seeded controls catch the old punch order and the old sink rule.

**Game-hash gate** (both references, compiled and pure-Python pathfinder identical, references not
re-recorded): 6 of 360 games change, every one with a cause found by replaying the reference games
on the parent tree with the events logged — `locust_bf2_1v2` seeds 1000, 1001, 1002, 1004, 1005
(both Princesses attack in one physical phase with the first one hitting: the second attack's roll
now comes before the first's location; seeds 1003, 1006, 1007 have such phases only with the first
attack missing, so the dice are drawn in the same order) and `treb_woodland_long` 1002 (a
Trebuchet leg blown off in round 10 keeps its two sinks). Four other reference games blow off a limb
with sinks (`locust_grass` 1000, 1004, `locust_woodland` 1001, `treb_grass` 1001) and do not
change (the unit never runs hotter than its smaller capacity afterwards). No reference game has a
double punch.

**Whole-game parity gate** (`gate --workers 4`, 25,000 sim games): every Princess group within 0.3
points of the accepted table, every both-scripted group 0.0 but one: `dual__urbanmech_v_urbanmech__battleforce2`
**BRANCH** (DRAW move +0.1 to +6.2, z 2.6: crosses the flag bar; one game of 1,200 changed, by the
sink rule — RL start (0, 0) seed 45: the RL UrbanMech loses a leg in round 9 (blown off: both sides scripted make no physical attack, so the sink rule is the only change that acts here), its two leg
sinks now stay, heat peaks at 18 instead of 25, and the ammunition explosion that ended the game as
a LOSS in round 38 no longer happens: a DRAW at the round cap). Toward Java's rule, a one-game move
across the bar; the accepted table is not re-recorded here.
