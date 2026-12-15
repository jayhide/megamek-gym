# Princess's line of sight at the units' current state

> **Bottom line** — *Princess's line of sight at the units' current state* · kind `sim-port` · verdict `ported`
> **Q:** Does an exact port of Java's cached line of sight (floor-height table, units at current height) make Princess's stored ranks Java's?
> **A:** Yes: Java's expected damage on 34,107 of 34,111 stored paths; hazard-fixture mismatches 26 to 13 (BattleForce 2), 20 to 1 (Downtown). Parity gate: 507 of 25,000 games differ, every group within 1.5 points.

Date: 2026-11-30 · Status: **concluded: ported, pinned exactly; gate rules 1 and 3 hold, rule 2's Downtown game-count
prediction did not (414 games, predicted ≤ 300; group moves ≤ 1.5 points as predicted), no verdict changes**
(rule, pin and the decision rule written before any gate or game-hash run; results below)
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

## Results (measured on `af10318`, compiled pathfinder unless said; base = `princess-water-hazard` `eb14930`)

Everything here was measured on this branch and on the base in the same session, not carried over.

**Java's table is the floor table** (measured after the entry above was written; the fixture had shown it on
Downtown's depth-2 hex): every per-move `has_los` of the raw Java state corpus (`runs/java_corpus/ce1c938d5f`,
`LosLookupTable(destination, enemy)`, `ObservationBuilder.java:957-960`) on a pair with a water hex — 9,769 distinct
pairs on BattleForce 2 and Downtown — is `java_table_los`'s value; the sim's surface table has a line where Java has
none on 105 (BattleForce 2 15, Downtown 90) and never the reverse. So the agent's observation `has_los` is not
Java's on those pairs either (RL side, not fixed: BACKLOG row below).

**Gate** (`outcome_parity.py gate --workers 4 --out`, 25,000 games each; records kept in scratch `princess-los/gate_port`
and `gate_base`; the water-hazard records `hazard/gate_out` of `03bc64e` are identical to `gate_base` game for game,
so F1 of the hazard review changes no gate game):

| Arm / board | games | differ from base | outcome differs |
|---|---|---|---|
| both scripted, every board | 10,400 | **0** | 0 |
| Princess, BattleForce 2 (six mirrors + park cell) | 4,000 | 63 | 14 |
| Princess, Downtown | 5,400 | 414 (Locust 271 of 2,400) | 178 |
| Princess, Woodland (six mirrors + park cell) | 5,200 | 30 | 10 |

Rule 1 holds. Rule 2: BattleForce 2 (63, predicted ≤ 150: the stand-in's 63 exactly) and Woodland (30, ≤ 100) as
predicted; **Downtown 414 against ≤ 300 predicted** — the prediction had no Downtown sizing behind it; every game
that differs is the current-state half (an attribution run with Java's floor table replaced by the sim's surface
table, `--only` the BattleForce 2 / Downtown Princess cells, reproduces all 477 differing games of those boards
exactly: the floor table changes no gate game). Largest group move in any quantity 1.5 points (Trebuchet Downtown
LOSS 63.2 → 61.7, Java 65.0: away), all others ≤ 0.7: within the predicted 1.5. Directions are mixed and within each
group's sampling noise (Locust Downtown WIN 14.9 → 15.5 and LOSS 74.2 → 73.5, toward Java; Preta Downtown LOSS 70.7 →
71.0, away; Trebuchet Downtown WIN 26.2 → 27.0, away). Rule 3: **every verdict class is the base's** — the gate lists
the same 2 KNOWN and 9 BRANCH groups on the base and on the port (the BRANCHes are against the accepted table and
older than this branch: both-scripted Downtown / UrbanMech after the skid port, Princess Downtown Hunchback /
Locust / Preta / Trebuchet, the BattleForce 2 park cell; their numbers move by ≤ 1.5 points between base and port, the Trebuchet Downtown LOSS above).

**Game hash** (both pathfinder forms identical to each other in every cell: the same games differ from the
reference in both). Against the base's own digests (recorded in scratch, `hrec_base*.json`; the base itself differs
from the checked-in references of `7830c0d` in 35 + 12 games, the branches merged since): 11 of 296 default games in
10 cells (locust_downtown, jenner_desert, preta_grass, treb_bf2, treb_downtown 2, hbk_downtown, urbie_desert,
urbie_grass, jenner_bf2_jumpaction, jenner_bf2_reply) and 4 of 64 long games (jenner_bf2_jumpaction_long,
locust_downtown_long 3): open boards move, as expected (a random-policy RL unit falls often). References not
re-recorded.

**Speed** (same states, both rules: in the port's seeded games every `_order_keys` call timed with the port's
module and the base's side by side, 6 games per cell, on a machine shared with other jobs). Ordinary cells: her
ranking +0.06 to +0.32 ms per step (locust_bf2_long 2.17 → 2.43, hbk_downtown_long 0.62 → 0.68, treb_woodland_long
1.47 → 1.80), about 1-2 % of the step. **The `princess_reply_channels` oracle cells pay more**: jenner_bf2_reply
53.6 → 67.1 ms per step (+25 % of her ranking, ≈ +10-12 % of the step), preta_woodland_reply 65.3 → 84.1 (+29 %):
the oracle ranks her reply once per RL candidate hex, each with the RL unit's state at that hex, so a prone RL unit
or a candidate in water takes the slow path (`LosTable.effects` at non-standing heights) in every one of ~20
decisions a step. Where the time goes (cProfile, jenner_bf2_reply, 3 games): `los_effects` 10,822 cache misses,
1.05 s of 7.0 s in `_order_keys`; `los_height` 0.28 s. The `effects` cache is per board and process and fills over a
run, so this is a cold-cache figure. The oracle is off by default (an opponent-specific diagnostic).

**Effect on `princess_reply_channels`.** `reply.predict_replies` ranks her replies through `_order_keys` with the RL
unit placed at each candidate hex with the prone state it would have there, so the block (and
`princess_reply_ghost`, `predicted_reply_oracle_hex`, `predicted_reply_correct_prob`) changes wherever her unit or
the RL unit at the candidate is prone or in water, and for candidates whose pair with her end hexes crosses Java's
floor table (water). Checkpoints trained with these blocks before this branch see shifted inputs (one of 8
jenner_bf2_reply hash games differs from the base).

## Reading

The port is Java's rule and makes the stored decisions Java's where they were not (34,107 of 34,111 stored paths'
expected damage; 13 + 19 more fixture decisions with Java's behaviour; every-rank-exact decisions 80 → 91 on
BattleForce 2, 71 → 128 on Downtown). Whole games move little: 507 of 25,000 differ, no group by more than 1.5 points,
no verdict changes. It changes open-board games, so it merges with the next sim batch, not before the running box
retrain.

## Follow-ups (BACKLOG rows)

1. **Princess's cached enemy weapon range** (class R1, `bridge` Trebuchet seed 4 round 9): `FireControlState.weaponRanges`
   cleared only in `initFiring`, `getMaxWeaponRange` 0 for a biped with no ready weapon; decide with one collection of
   the `bridge` scenario with `MEGAMEK_RL_DEBUG=paths,physk` (`erange` against `erange0`). Workstation + JVM, ~2 h.
2. **Observation `has_los`: Java's floor table** (RL side): 105 of 9,769 water pairs in the corpus differ; changes
   the observation (batch with the next retrain). Half a day with the corpus as the pin.
3. **Princess's stale path entity**: her unit's state read from `path.getEntity()` (~2 % of decisions); the sim reads
   her state now. Low priority; needs the dump's `same=` / `prone=` / `elev=` (already logged) on decisions where
   they differ from the game's object.

## Review follow-ups (2026-11-30)

An independent review: correct, merge with the next sim batch; follow-ups handled on this branch.

- **F1, Java's table is not rebuilt after a collapse** (verified in source): `RLPrincess.losLookupTable` is set once, at
  her first `getLosLookupTable` call (`RLPrincess.java:87-92`; called only from `getCachedLos`), and never reset; a new
  Princess every game (`RLGameRunner.replacePrincess`). The RL client's table (`RLBotClient.getLosTable`, :604-608,
  observation `has_los`) is built once per JVM and kept across resets. After a building / bridge collapse Java's
  Princess still ANDs `calculateLOS` with the pre-collapse table; `java_table_los` reads `game.los_table`, the current
  terrain (`LazyLosTable`). They differ only on pairs a collapse opened. Not changed (caveat in `java_table_los`'s
  docstring); BACKLOG row "Java's LOS tables are not rebuilt after a collapse" (also the observation `has_los` row).
- **F3, the enemy's direction.** `theirs = mine` is not a distinguishable mutation: for two meks Java's line of sight is
  symmetric under swapping attacker and target with their heights (attacker top `getHeight() + getElevation() + level`,
  target `relHeight() + level`, LosEffects.java:642-653, `Entity.getHeight() = height()`; the hill rule
  `losForCoords` :1345-1347 symmetric; TacOps partial cover, the only target-specific unblocking, off), and the floor
  table is too. Checked exhaustively on the sim side: `los_as_they_stand(a, ra, t, rt) == los_as_they_stand(t, rt, a, ra)`
  on every pair and height pair of BattleForce 2, Downtown and Woodland. The mutation that *is* distinguishable — the
  enemy's direction with the heights on the wrong hexes — passed every test before (it leaves her fire, the stored
  pin, unchanged); new rule test `test_each_direction_at_its_own_heights` (BattleForce 2: her unit lying at (2,0),
  the enemy standing at (2,2), the level-1 hill (2,1) adjacent to both: no line either way; with the heights swapped a
  line both ways) fails on it; `theirs = mine` passes it, as it must.
- **F4, `rel_is_table`'s enemy-water clause: kept, not redundant.** A mek standing on the bridge deck at elevation 0
  over depth-1 water (BattleForce 2 (2,6)) has `current_rel_height` 1 and a water hex; Java's table puts it on the
  floor. On (2,6) the floor and surface tables agree with every dry hex, so the clause changes no value on the
  supported boards. Docstring + rule test `test_enemy_on_a_deck_over_water_is_not_the_table`.
- **F5, speed (output-identical).** `los_as_they_stand` reads `LosTable.los_at` (new: the line of sight alone, the
  table on the surface, else `los.los_only` = `los_effects`' water rules and `compute_los` call, shared helper
  `_water_rules`, cached by both heights) instead of `LosTable.effects(...)[0]`. Cold lookup 66.9 → 24.3 µs per pair.
  Proof: `los_at` = `effects(...)[0]` and the new `los_as_they_stand` = the old one on every ordered hex pair × every
  pair of heights above the level that occur on the board (prone / standing, depth 0/1/2, deck; read at any hex) on
  the five boards (eager `LosTable`; `LazyLosTable` too on BattleForce 2 and Downtown): 0 differences in 5.5 M
  lookups; rule test `test_los_at_is_effects` (one row). Game hash against this branch's own records of `3517cb7`
  (default 296 + long 64 games, compiled): **IDENTICAL** in both pathfinder forms. `game_hash.py time` (8 games, two
  alternating runs each): jenner_bf2_reply 226.5 / 220.5 → 212.7 / 214.9 ms per step (≈ −4 %); preta_woodland_reply
  76.5 / 77.1 → 77.2 / 76.8 (no change).
- Suites after the follow-ups: `tests/test_princess_los_state.py` + `test_princess_hazard.py` (`-n 4`) 44 passed;
  unit suite `-n 4` **2,198 passed, 5 failed** (the same five known failures as below).

**Suites.** Unit suite `-n 4` on `af10318`: **2,195 passed, 5 failed** — the base's five (the four
`test_game_hash.py` reference tests `locust_bf2` / `jenner_downtown_sprint` in both forms, which the base already
fails against the `7830c0d` references, and `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool`,
failing on master). `tools/validation/test_delta.py eb14930 HEAD`: one new file (`test_princess_los_state.py`, 6
tests, controls and the floor table pinned exactly, no floors), pins moved toward Java (`SIM_DECISIONS`, `CHOICE`,
`DECISIONS`, `RANKS`, `RL_ELEVATION_BEHAVIOR`, each with its cause in a comment), and one helper changed:
`test_princess_hazard._compare_decisions` counts a decision whose hazard *values* agree but whose end state Java's
long-range list holds more often than the sim's as "end state listed more often in Java's list" (pinned: 1) instead of
a hazard difference — newly compared with this port, a list-composition difference, not the hazard term (the value
check is unchanged; the sim-side controls still report).

## Addendum 2026-12-14: the cached weapon range (T-013) does not occur; R1 is the harness

**Question.** Follow-up 1: is Princess's cached maximum weapon range (`FireControlState.weaponRanges`, cleared only
in `initFiring`) ever stale or 0 when she ranks, and does it explain R1?

**Collection** (measured; megamek main `9d1d9e9efe`, `MEGAMEK_RL_DEBUG=paths,physk`;
`tools/validation/princess_range_cache.py`, raw files in `runs/princess_range_cache/`): **800 Java games, 7,789
decisions** with the `[rl-phys-state]` ranges. 600 games: scenarios `bridge`, `pond`, `north`, `corner` (BattleForce 2)
and Woodland (8,1) / (8,16), six units, 20 seeds each; 200 more of R1's own cell (`bridge` Trebuchet, seeds 100-299).

| | decisions |
|---|---|
| enemy's cached range ≠ live (`erange` ≠ `erange0`) | **0** |
| her own cached range ≠ live | 1 (`pond` Trebuchet seed 10 round 3, her second decision of the round, her weapons out in the pond since the first: cached 9, live 0; her unit has moved: the sim has no such decision) |
| a live range of 0 (enemy 96, her own 59) | 152 |

**Sim against Java on the range-0 decisions** (`compare --flagged`, every end state Java ranked, Java's rank among the
sim's values): imposing Java's logged ranges on the sim's estimates changes **one** decision (`bridge` UrbanMech seed 4 round 6: 6 → 111 of 111 end states exact,
every other rank +4.2 as is; Java's live range 0 there, the stored observation's 15). Elsewhere the sim's live range is Java's.

**R1** (`bridge` Trebuchet seed 4 round 9; carried over: 43 Java entries, one decision; measured on today's fixture:
35 end states compared, every one Java = sim + 4.2, all 35 exact with the enemy's range set to 0) is that same class, and
it is **the test harness, not the cache and not a sim rule**: `princess_path_states.attach_states` rebuilds the RL unit
from the round's observation taken *before* its move (only hex, facing, prone and MP from her dump), so damage, a
breach or a blown-off location from a fall or water entry during the RL unit's own move is missing. In R1 the RL unit
ran 1 MP and ended prone: it fell in that move. Measured: in 20 of the 7,789 decisions Princess's view of the RL
unit's weapons (`eweap`) has a weapon not ready that the stored observation calls usable (the RL unit fell or
entered water in its move; 9 of 11 checked are breached in the next observation); with Java's readiness imposed
17 of 18 compared decisions are rank-exact (7 as is; end states 2,990 → 4,028 exact), among them three +4.2
twins of R1 (the UrbanMech above, Woodland UrbanMech seed 0 round 8, `bridge` Trebuchet seed 285 round 2: 1 → 245 of 245). In a sim game the sim reads the unit's current state, so
no game is affected. R1's own game cannot be replayed (Java's Princess is not reproducible); consistent, not shown.

**Reading.** No port: the cache is never stale for the enemy in her rankings here, and the one own-range case is a
second movement decision in a round, which the sim does not produce. A port would be a per-game dict per unit in the
sim's Princess, cleared at the firing phase, read by `score_move_parts`' moved-enemy gates and `validate_paths`. T-013
deleted; the harness gap is TODO.md T-206.

## Addendum 2026-12-15: the RL unit as Princess saw it (T-206)

**Change (harness only, no sim rule).** `princess_path_states.parse_log` reads the physk dump's `[rl-phys-state]`
line with each decision, `attach_states` stores Java's readiness of the RL unit's weapons (`eweap`) with the RL unit,
and `impose_readiness` turns out on the rebuilt unit every weapon Java's ranker saw not ready (shared reconstructions
`test_princess_longrange._units`, `test_princess_candidates._units`, `test_princess_herding._rl_unit`).
`enable_dump` turns `physk` on with `paths`, so every collection of these tools carries it from now on. The collection
of the addendum above (7,789 decisions, `runs/princess_range_cache/`) is the only stored set with the flags; the
older checked-in fixtures were collected without them and do not change (their suites pass unchanged; R1 in
`test_princess_hazard` stays as described above). New fixture `tests/data/princess_readiness_states.json.gz`
(`princess_range_cache.py build`, 171 decisions: the 20 whose readiness differs, the 151 others with a live range 0),
test `tests/test_princess_readiness.py`: with the flags the rebuilt RL unit's weapons are usable exactly where Java's
were ready on all 171 (as collected: 20 differ).

**Residues, measured this session** (`princess_range_cache.py compare --flagged [--as-collected]` on both files; the
fixture's test pins the same numbers):

| class | decisions compared | every rank exact: as collected → with readiness | end states exact |
|---|---|---|---|
| readiness differs | 18 (2 more: her unit has moved) | 7 → 17 | 2,990 → 4,028 of 4,143 |
| live range 0, readiness equal | 148 (3 not compared) | 121 → 121 | 12,152 of 12,384 both |

Gone with Java's readiness: R1's class (+4.2 on every rank) in `bridge` UrbanMech seed 4 round 6, Woodland UrbanMech
seed 0 round 8, `bridge` Trebuchet seed 285 round 2; +0.84 (a Locust's machine gun or the Preta's AMS × 0.42) in
`bridge` Locust 8/19 and 19/3, `pond` Locust 13/8, `corner` Locust 16/12, Woodland Locust 4/9 and Preta 15/4; +2.52 in
`north` Trebuchet 11/16 (seed/round). Left: 28 decisions, none a readiness or range term. 26 are a path's success
probability counted on one side only (Java's rank = the sim's ± 500 × (1 − p), her fall shame: 42 = one roll at
0.916, 80.472 = two): the sim rolls on walk paths around the bridge (2,6) and the pond's west bank that Java does not
(11: `north` Trebuchet 18, `corner` Trebuchet 13, `north` Locust 17, `bridge` Trebuchet 155 and 180), Java rolls on
her UrbanMech's jump landings on the deck (2,6) (14: `bridge` 6, `pond` 17 and 9, `corner` 3) and on the readiness
class's Jenner MoveToContact walks (`bridge` 14/11) where the sim does not (T-232). Two are no roll:
`corner` UrbanMech 3/28 (+1.1 to +2.6 on 80 end states) and `corner` Locust 4/25 (her weapons all out, −1.0 on her own
hex) (T-233; both closed in the next addendum). Reproduce any of them with `princess_range_cache.py explain
tests/data/princess_readiness_states.json.gz --ident SCENARIO,UNIT,SEED,ROUND,K`. T-206 deleted.

## Addendum 2026-12-15 (b): T-232 and T-233 closed

Branch `t232-princess-residues` from master `45d7dae`; Java read from megamek `9d1d9e9efe` (read only). Measured with
`princess_range_cache.py explain` on `tests/data/princess_readiness_states.json.gz` and on the full collection
(`runs/princess_range_cache/raw1/raw2`).

**T-232 (a), the sim's extra rolls (11 decisions), a cache-seeding rule.** `PathRanker.getMovePathSuccessProbability`
caches by `MovePath.getKey()` (end hex, facing, prone / jump / other; PathRanker.java:392-438, MovePath.java:164-166)
and is first called in `validatePaths` *after* the legality, range and collapse checks (:216-258). The sim seeded its
cache from every candidate. On BattleForce 2 a 50-ton Trebuchet's walk over the CF 40 deck (2,6) and back (two water
rolls) is dropped by the collapse rule in Java, but seeded the sim's cache, so her stand-still and short walks to the
same end states inherited p = 0.839 (+80.472) or 0.916 (+42). Fix: `validate_paths` fills the cache in its own order
from the paths that reach the check (the long-range list already did). All 10 Trebuchet decisions exact. On the
integration branch the copies `validate_paths` and `unvalidated_list` make with a cached probability keep the path's
own in `psr_raw`, so the move rolls on its own steps (a pond walk listed after a dry walk to the same key still makes
its water roll, as `MovePathHandler`; `test_princess_longrange.py::TestRules::test_cached_dry_probability_does_not_skip_the_water_roll`).

**T-232 (b), Java's extra roll on her UrbanMech's deck landings (14), a climb-mode rule.**
`PathEnumerator.adjustPathForBridge` (PathEnumerator.java:518-538) wraps every unit path through a bridge whose CF
holds her weight in `CLIMB_MODE_ON` ... `CLIMB_MODE_OFF`. The jump's landing check skips the water roll only for a
last step in climb mode on a bridge hex (`SharedUtility.doPSRCheck`, SharedUtility.java:637-641); the last step is
`CLIMB_MODE_OFF`, so a jump landing on the deck (2,6) over depth-1 water rolls at TN 4 although `MoveStep` puts the
mek on the deck (MoveStep.java:594-603). Every one of the 726 UrbanMech deck landings in the collection carries it.
The move makes the same roll (`MovePathHandler`, :842-845). Fix: `princess_paths._climb_off_landings` (her jump
candidates onto a water hex whose bridge CF ≥ her tonnage: the roll, flag `climb_off`), and `game_movement` rolls it
for a move with the flag. The RL list is not wrapped (no roll, as before). Long-range jump paths get no climb step
(only the long-range ground paths start with `CLIMB_MODE_ON`) and take the entity's default climb mode, on: no roll,
as before. All 14 decisions exact, the small companions (−0.095,
−0.756, +2.53 on the same decisions) with them.

**Integration.** Integrated with the other two 2026-12-15 sim branches on `sim-integ-1215b` (T-011 ammunition explosions, T-232 / T-233 Princess cache order and climb-off landings, T-234 weak buildings in the RL search; tree `7ad3b60`, sim `a51d051`): parity gate (`--workers 6`, 61 cells, 25,000 games) **no group moved**; game-hash references re-recorded there, 95 / 320 and 25 / 88 games differing from the T-011 references before recording (BattleForce 2 and Downtown cells, plus `locust_grassew` seed 1002, a digest-only change from the `psr_raw` key on Princess's cached-probability copies); `test_pred_reply.py::TestOracleHex` re-pinned to 290 decisions, 290 valid / 28 with a fall (new trajectories from seed 98, the RL list's path through the BattleForce 2 water).

**Left of T-232.** `bridge` Jenner 14/11 (MoveToContact): the decorations come from `PathDecorator`'s
`HashSet<MovePath>` (PathDecorator.java:60-153), whose order is the `MoveStep` identity hashes: which of two
decorations to an end state seeds the cache (a skidding run or a plain walk, −42 / −83.5) is fixed per JVM run, not
by the rules. Not reproducible; already TODO.md T-068's class. `north` Locust 17/35: not a probability rule; the
sim's forward search keeps four run paths entering the deck from (1,5) that Java's list does not hold, and their
skid roll seeds the cache (+42); T-250.

**T-233, no roll: Princess's precognition thread behind the game.** Both residues are the flank-kick term of
`evaluateUnmovedEnemy` (ceil(weight / 5) × 0.25, BasicPathRanker.java:209-290) read from
`PathEnumerator.getUnitPotentialLocations` of an *earlier* state of the RL unit: `corner` UrbanMech 3/28 is exact
on all 109 end states with the RL unit's reach computed prone (it stood up in place in round 27: same hex and
facing, so `Precognition.ensureUpToDate` does not mark it dirty, Precognition.java:407-441; her own unit had not
moved either, and her ranked paths hold the old entity, `same_entity` false), `corner` Locust 4/25 on all 9 with the
reach from its round-24 hex (2,12) facing 3 (the −1.0 is the Locust's flank kick, 20 / 5 × 0.25, not her weapons).
Whether the refresh happens depends on the precognition thread processing the movement-phase event
(`processGameEvents`, :515-575) before `continueMovementFor` pauses it (Princess.java:2620): a race. Across the
collection, of the 11 decisions where the RL unit's reach changed in place since her previous decision, 9 match the
fresh reach and 2 the stale one (the third, `bridge` Trebuchet 291/23, outside the fixture). The sim keeps the fresh
reach; both residues stay pinned in `test_princess_readiness.py` with this cause. No new line: the unmoved-estimate
row of `sim-status.md` already lists the cached potential set as not reproduced.

**Effect on the pinned suites** (all exact comparisons, measured): readiness fixture range-0 class every-rank-exact
121 → 145 of 148, end states exact 12,152 → 12,298 of 12,384; hazard fixture BattleForce 2 decisions every-rank-exact
117 → 125, end states without a hazard exact 20,526 → 20,586 (20,650 compared, was 20,617), Downtown 21,035 → 21,046;
long-range BattleForce 2 Preta 'ok' 39 → 44 ('set: unit paths ranked' 5 → 0); sprint cell `c1_bf_eng` 'decision ok'
83 → 84; line-of-sight state 21,238 → 21,267 exact paths. Which test should have caught them: these same suites
pinned the 25 decisions as residues with the cause unknown; the collapse-rule seeding was a documented
simplification in `princess_paths` (no test compared the cache against a dropped path); no fixture held a
jump-capable mek under 41 tons landing on a deck until the readiness collection. New rule tests:
`test_jump_landing_psr.py` `TestClimbOffDeckLanding`.

**Incidental behaviour change.** `game_movement`'s PSR quick exit now reads the path's own probability (`psr_raw`)
instead of the cached one: before, a Princess path whose same-key predecessor had p = 1 skipped its own water or
bridge rolls in the move.

**Gates** (tree `6881921`): `outcome_parity.py gate --workers 4`: no group moved (25,000 sim games, every group
`ok`; no MOVED or BRANCH group). `game_hash.py check`: 41 of 320 games differ (`game_hashes.json`; 14 cells, Downtown
included: the cache rule acts at buildings too) and 11 of 88 (`game_hashes_long.json`); references not re-recorded.

