# Princess's line of sight at the units' current state

Date: 2026-11-30 · Status: **in progress** (rule from Java's source, the port, its pin and the decision rule for the
whole-game reading written before any gate or game-hash run)
Git: megamek-gym branch `princess-los-state` from `princess-water-hazard` `eb14930`; Java read from megamek
`rl-hazard-dump` `af5702608a` (`main` `ce1c938d5f` + bridge fields + logging; the files read are main's).

BACKLOG row "Princess's line of sight at the units' current state" (proposed by the water-hazard entry's rank-residue
follow-up, class C).

## Question

Does an exact port of Java's `getCachedLos` into the sim Princess's moved-enemy estimates make her ranks Java's on the
stored decisions with a unit lying down or in water, and what does it do to whole games (it reaches every board:
prone units occur everywhere)?

## The rule (Java source)

`BasicPathRanker.evaluateMovedEnemy` (`BasicPathRanker.java:532-560`) scores the enemy's fire at her
(`calculateDamagePotential`, :380-398) and hers at it (`calculateMyDamagePotential`, :450-472), each 0 without a line
of sight from `getCachedLos(game, attacker, target, attackerPos, targetPos)` (:350-375):

1. **The table.** `getOwner().getLosLookupTable()` (`RLPrincess.java:87-92`: one `LosLookupTable` per Princess,
   built at the first call) says no line → a blocked sentinel. The table (`LosLookupTable.java:64-103`) is
   `LosEffects.calculateLos(game, prepLosAttackInfo(game, null, null, c1, c2, …, true, true))`, and
   `prepLosAttackInfo` (`LosEffects.java:401-407`) puts a standing mek on each hex's **floor**:
   `hex.floor() + 1`, `Hex.floor() = level − depth()`, `depth()` = the water depth (a basement only with
   `depth(true)`, `Hex.java:385-411`), with none of the water flags set (no underwater combat, no land / submerged
   block). **The sim's `LosTable` puts the mek on the hex surface** (`los.compute_los` without heights: level + 1),
   so the two differ wherever a hex of the pair is water: 132 of 16,802 pairs with a water hex on BattleForce 2 and
   118 of 1,084 on Downtown have a line in the sim's table and none in Java's.
2. **The units as they stand.** Where the table has a line, `LosEffects.calculateLOS(game, attacker, target,
   attackerPos, targetPos, false)` (`LosEffects.java:537-631`): the attacker's top at `attacker.getHeight() +
   attacker.getElevation() + level(attackerPos)`, the target's at `target.relHeight() + level(targetPos)`
   (`relHeight = getElevation() + height()`, `Entity.java:2790`; `Mek.height()` 0 prone, 1 standing), with the
   water rules (a submerged unit has no line to or from land, underwater combat drawn on hex floors). The
   *current* entity at *any* hex: her unit is the path's entity (`path.getEntity()`, as it is when the path was
   found), the enemy its game object. So a prone or submerged unit is drawn as it lies at every end hex, on the
   paths that stand her up too, and a unit standing on dry ground is drawn standing on the surface of a water hex
   it might end in.
3. **The cache.** `PathRankerState.getLosCache()` keyed by (attacker hex, target hex), cleared at the start of
   every `rankPaths` (`PathRanker.java:110`; `rankPath` is called only from there). Her fire is keyed (end hex,
   enemy hex) with attacker = her unit, the enemy's (enemy hex, end hex) with attacker = the enemy: with one enemy
   two keys with different entities coincide only for a path onto the enemy's hex, (P, P), symmetric. The memo
   returns what the two steps compute — **except** if paths of one list hold different entity objects of her unit
   (a stale and a current one, `[rl-paths-hazard] same=`): the first path ranked at an end hex decides it. The
   fixtures cannot show that case (the hazard fixture keeps no stale-entity decision); not ported, see below.
4. Unmoved enemy (`evaluateUnmovedEnemy`): no line-of-sight test (unchanged).

**The sim before**: both estimates read the sim's standing table only (`princess.py:339`, `:353`).

**Port** (`megamek_gym/sim/princess.py`): `java_table_los` (Java's floor table: the sim's table where neither hex is
water, else `compute_los` at the floor heights without the water rules, cached on the table object),
`current_rel_height` (her / the enemy's height above the hex level now: `los.los_height` − level — minus the depth
in water, the deck on a bridge deck, 0 / 1 lying / standing; a mek on a building hex stays drawn standing on the
surface, the sim's weapon-fire convention: the roof elevation is not ported), `los_as_they_stand` (table, then
`LosTable.effects` at level + current height for both ends), read by `score_move_parts` for both directions; both
heights once per decision (`_order_keys`' cache). Every consumer of her score gets it: `Game._opponent_moves` /
`_select_opponent_move`, the `opponent_move_epsilon` pool, and `reply.predict_replies` (the `princess_reply_channels`
block and its diagnostics), where the RL unit is placed at each candidate hex with the prone state it would have
there: the oracle's planes change for candidate hexes in water and for a prone RL unit that stays prone, and
wherever her own unit lies down or stands in water.

### The class-C case the stand-in did not reproduce (BattleForce 2 `bridge` Trebuchet seed 4 round 9)

Her unit at (0,10), the RL Trebuchet prone and crippled at (0,11), adjacent. Java's expected damage (her fire) is the
sim's on every stored path (40 paths, 8 end hexes at range 1-5); every rank differs by exactly +4.2 = the enemy's
whole fire estimate (10 × 0.42: its two right-arm medium lasers, the rest destroyed). **Not line of sight**: two
paths end adjacent to it (no intervening hex, nothing can block), and no keying of the LOS cache can give a
different entity for an (enemy hex, end hex) key (point 3). What zeroes the enemy's estimate on every path before
the line of sight is read is `calculateDamagePotential`'s range test (:383-387): `distance >
getOwner().getMaxWeaponRange(enemy)`, a value **cached per entity id** in `FireControlState.weaponRanges`
(`Princess.java:444-447`), cleared only in `initFiring` (`Princess.java:2848`, `clearTransientData`), and
`Entity.getMaxWeaponRange` counts only `isReady()` weapons (`Mounted.java:594-602`: not `usedThisRound`) and has no
floor of 1 for a `BipedMek` (`ETYPE_MEK | ETYPE_BIPED_MEK` ≠ `ETYPE_MEK`, `Entity.java:15794-15799`). A value of 0
cached after the RL unit fired both lasers in round 8 (any `getMaxWeaponRange(enemy)` between its fire and round 9's
`initFiring`, e.g. a physical-attack guess, `FireControl.java:338`) would give exactly this. **Not shown**: the
stored records have no range field. The dump field that decides it already exists: `rl.debug.physk`'s
`[rl-phys-state]` line logs `erange` (Princess's cached value) next to `erange0` (`enemy.getMaxWeaponRange(false)`
uncached, `BasicPathRanker.java:2214-2215`); a collection of the `bridge` scenario with `MEGAMEK_RL_DEBUG=paths,physk`
shows whether `erange` is 0 there (and, adding the RL unit's per-weapon `usedThisRound` to `rlWeapons`, why). The
physical fixture (`princess_physical_states`, 544 decisions) has `erange == erange0` in every decision. Out of scope
here (not a line-of-sight rule); BACKLOG row.

## The pin

**Java's expected damage per stored path** (`RankedPath.getExpectedDamage` = her fire + kick estimate; the
water-hazard fixture stores it for every ranked path), through the sim's own decision on the stored state
(`test_princess_hazard._sim_decision`), every compared decision with the RL unit moved
(`tests/test_princess_los_state.py`):

| | port | before (sim's standing table) |
|---|---|---|
| paths, both units standing on dry ground | 21,576 exact, 0 off | 21,445 exact, **131 off** (ending in Downtown's depth-2 hex: Java's floor table) |
| paths, a unit prone or in water | 12,531 exact, **4 off** | 8,526 exact, 2,410 off |
| decisions not compared (her behaviour not Java's, or her unit moved) | 7 | 42 |

The 4 off: BattleForce 2 `pondarm` Jenner seed 2 round 8, both units standing in the pond, Java 12.292 = sim
12.88 − 0.588, off under every variant of the line of sight (another term, not traced). Controls (each reports more
paths off): the sim's standing table only (the old rule, 2,541), the sim's surface table in place of Java's floor table
(185), no table (the current state only: 185), attacker and target heights swapped (501), the attacker drawn standing
(2,011), the target drawn standing (373). Rule tests: dry ground and both standing = the sim's table pair for pair;
Java's table at Downtown's depth-2 hex = `compute_los` at floor heights, fewer lines than the surface table, never
more; a mek lying in depth-1 water has no line to or from land, standing in it has; her current height is read at
every end hex, once per decision.

**The older pins move toward Java** (re-pinned by hand in the same commit, each with its cause):

| Pin | before | after |
|---|---|---|
| `test_princess_hazard.SIM_DECISIONS`, BattleForce 2: behaviour not Java's / compared / every rank exact | 26 / 118 / 80 | 13 / 131 / 91 |
| … Downtown | 20 / 152 / 71 | 1 / 171 / 128 |
| … end states with a hazard, rank exact (BattleForce 2; Downtown) | 2,129 of 2,244; 1,457 of 2,924 | 2,290 of 2,402; 3,006 of 3,108 |
| `test_princess_longrange.RL_ELEVATION_BEHAVIOR` (RL unit lying in depth-1 water: Java MoveToContact, sim Engaged) | 2 | **0** |
| … `DECISIONS` BattleForce 2 Preta `behavior` | 1 | 0 |
| … `RANKS` (long-range list ranked with Java's unit paths and behaviour: decisions / exact) | 146 / 135 | 147 / 136 |
| `test_princess_herding.CHOICE` (Woodland, moved enemy) exact | 746 | 748 (Hunchback seed 16 round 18, the RL unit prone, now rank-exact) |

The 14 hazard-fixture decisions still not Java's all have her unit lying in depth-1 water, 12 of them with a
destroyed leg (her long-range search for a legged unit lying in water: `NoPathToDestination` against
`MoveToContact`, not in this dump) and BattleForce 2 `pond` Hunchback seed 6 round 3 (Engaged in Java,
MoveToContact in the sim; the prone-start water roll of class B is a candidate, the other agent's row). One
newly compared decision (`north` Locust seed 4 round 14) shows a list-composition difference (Java's long-range
list holds an end state three times, the sim's once; hazard values equal): `_compare_decisions` now counts that
separately ("end state listed more often in Java's list", pinned 1) instead of as a hazard difference.

## Decision rule for the whole-game reading (pre-registered)

Gate: `tools/validation/outcome_parity.py gate --workers 4 --out <records>` on this branch (compiled pathfinder)
and on the base `eb14930` (same command; the water-hazard gate records `hazard/gate_out` are of `03bc64e`, before
the hazard review fix F1, which changes games itself, so they cannot attribute differences to this port alone; they
are compared too and named). Read game for game against the base records and against the accepted table.

1. **Both-scripted arm, every board**: identical game for game to the base (no Princess). Anything else is a bug.
2. **Princess arm**: games differ on every board (a prone unit is on every board). Predicted from the stand-in's
   sizing (63 of 4,000 BattleForce 2 games, 16 outcomes, ≤ 0.33 points a group) and the floor table's reach
   (Downtown's depth-2 hex, the pond): BattleForce 2 ≤ 150 games differ, Downtown ≤ 300, Woodland ≤ 100; no group
   moves more than 1.5 points in any quantity. A group that moves ≥ 5 points (`MOVED`) or changes flag (`BRANCH`)
   contradicts this and is investigated before anything else is read; it is named with its direction (toward /
   away from Java) and cause.
3. **No verdict class changes** (ok / KNOWN stays) is the expected outcome; any change is listed with its cause
   and the port is still kept if the pins above hold (it is Java's rule; a group moving away from Java would then
   point at a second difference, to be named).

Game hash (both pathfinder forms): cells are expected to move on every board (random-policy RL units fall often),
the compiled and pure-Python forms identical to each other; reported per cell, not re-recorded.

Speed: her scoring time per step before / after on six cells (`score_move_parts` timed inside seeded games);
predicted under 1 % of step time (one `effects` lookup per (end hex, decision) where a unit is off its surface,
cached by heights; the floor table only on pairs with a water hex).
