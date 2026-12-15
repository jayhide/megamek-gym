# Bridge fields for buildings and hull breach; is hull breach the cause of the BattleForce 2 fire residue?

> **Bottom line** — *Bridge fields for buildings and hull breach* · kind `validation` · verdict `confirmed`
> **Q:** Is hull breach the cause of the four breach difference classes, and what does Java's building state change on Downtown?
> **A:** Confirmed on 460 Java games: breach flags explain 508/508 ruled-out weapons and nearly all heat, crippled and jump-MP differences. Building fields show 14 collapses in 157 Downtown games, basement collapses run twice.

Date: 2026-11-29 · Status: **concluded** (design and decision rule committed in `49f9659`, before the collections)
Git: megamek-gym branch `bridge-fields` from master `50f1031`; megamek branch `rl-building-fields`
`4df46c5cb8` from `main` `ce1c938d5f` (not merged: every stored Java reference record is tied to
`ce1c938d5f`; the director decides when).

Steps **B0** and the bridge / collection half of **P1** of the
[buildings and paved-boards scope](2026-11-29-buildings-and-paved-boards-scope.md). Instruments only: no sim
rule, no change of the sim's observation, nothing under `megamek_gym/`.

## Question

1. Is hull breach the cause of the four difference classes the [Java state corpus](2026-11-29-java-state-corpus.md)
   files under `F-breach` (mechanism 5: 338 weapons Java rules out and the sim fires, 387 lower heat capacities,
   252 crippled flags, 63 lower jump MP — "suspected, cause not in the record")?
2. What does the corpus classification of Downtown states look like once Java's record carries the building
   state (current CF, basement, collapse) and where a unit is (inside / roof / rubble)?

## What was added

### megamek (`rl-building-fields`, observation / roll log / test hooks; no rule, no Princess code)

| Field or hook | Where | Java source read |
|---|---|---|
| `board.buildings[]` per building hex: `cf`, `phase_cf`, `armor`, `height`, `type`, `bldg_class`, `basement`, `basement_depth`, `basement_collapsed`, `id`, `bridge`; `board.rubble[]`; `board.buildings_source` | `ObservationBuilder.writeBuildings` | the **server's** board (`RLBotClient.serverBoard`, a read-only view `RLGameRunner` installs): a client's building objects are only as new as the last `BLDG_UPDATE` packet |
| `units[].in_building`, `rel_height` | `ObservationBuilder.writeUnit` | `Compute.isInBuilding`, `Entity.relHeight` |
| `units[].armor[].exposure` / `breached`; `weapons[].breached`, `ammo[].breached`, `crit_slots[][].breached`; `crit_state.heat_sinks_breached` / `jump_jets_breached` | `writeArmor`, `writeWeapons`, `writeAmmo`, `writeCritState`, `breachedSinksAndJets` | `Entity.getLocationStatus`, `Mounted.isBreached`, `CriticalSlot.isBreached` |
| firing report, per entity: `elevation`, `in_building`, `rel_height`, `exposure[]`, `heat_sinks_breached`, `jump_jets_breached`; per weapon: `breached` | `RLBotClient.entityFiringState` / `computeWeaponTelemetry` and `ObservationBuilder.writeEntityFiringState` / `writeWeaponTelemetry` (both, as the serialization is explicit) | the same, at the volley |
| `roll_log.breaches[]`: `roll` (the 2d6 of a breach check after damage, target, outcome) and `breach` (every location breached, with cause `damage` / `exposure` / `harjel`) | `RollLog.recordBreach` from `TWGameManager.breachCheck` / `breachLocation` | — |
| `roll_log.building_events[]`: `basement_roll`, `damage`, `skid_charge`, `wall`, `basement_collapse`, `basement_fall`, `collapse`, `collapse_damage` | `RollLog.recordBuildingEvent` from `Building.rollBasement` / `BuildingTerrain.rollBasement`, `TWGameManager.damageBuilding` / `processSkid` / `passBuildingWall`, `BuildingCollapseHandler.collapseBasement` / `collapseBuilding` | — |
| `inject_state` `elevation` (entity spec), `place_on_server` (position / elevation / facing / prone on the server's copy, any owner), top-level `buildings` (`cf`, `basement`, `basement_collapsed` on the server's board, broadcast) | `RLBotClient.applyStateInjection` / `applyBuildingInjection` / `applyPlacement` / `applyBuildingState`; hooks installed in `RLGameRunner.installServerCrewHooks` | — |

All records carry `seq` (the roll log's one sequence), so the order of a skid's dice is read: collision damage,
displacement, basement roll, collapse check. The building-entry piloting roll was already a `psrs` record
(`doSkillCheckWhileMoving`); `wall` adds the CF it costs. The facing d6 of a fall into a basement is read from
the unit's facing before and after (no rule line was moved to capture it). No RLDebug switch was needed: nothing
added is a dump, and every hook sits behind `RollLog.isEnabled()` like the existing ones.

### megamek-gym (`bridge-fields`; tests and tools only)

- `tests/sim_validation/reconstruct.py`: `breached_locations`, `has_breach_fields`, `apply_breach` (Java's breach
  state put on a reconstructed unit with the sim's existing state: weapons of a breached location out, sinks and
  jump jets not working). Nothing in the sim calls it.
- `tests/sim_validation/corpus.py`: the slim format keeps the new fields (`bld` = building hexes that differ
  from the board file + rubble, `breaches`, `bev`, per-weapon `breached`, `jj_br`); `building_state`,
  `collapsed_hexes`; `level_tag` / `unit_tags` take the collapsed hexes (a unit on a collapsed building hex is
  `on-rubble`, mechanism `M-rubble`); the comparators add a `breach` attribution beside their unchanged results.
- `tests/sim_validation/dual_collector.py`: `inject_state` `buildings` passed through; position probes may carry
  `elevation`, `prone`, `place_on_server`, `buildings`, with a read-back of where the unit is.
- `tools/validation/java_corpus.py`: `collect --cells ac10|skid|topup --boards ... --set ...`, `probe --kind
  allhex|inside`, `breach` (the audit below), `buildings` (building-state audit); meta records the megamek commit
  and branch.
- Tests: `tests/test_val_bridge_fields.py` (@validation, 13: a unit placed inside reports the elevation asked
  for, in a basement, seated on the server over several rounds and in the firing report; a set CF / basement is
  reported and a street hex refused; a breach produced by a prone stay in depth-1 water without armor on one arm
  is reported per location, weapon, roll-log record and firing report), `tests/test_bridge_fields.py` (no JVM, 10).

## "No behaviour change" (checked before the collections)

- megamek-gym's integration and validation suites against the branch build: results in "Results".
- Seeded dual-bot games on `ce1c938d5f` (main checkout's classes, not recompiled) and on the branch build,
  compared observation by observation after removing the new fields and `seq` (one JVM-wide counter the new
  record kinds share): results in "Results".

## Decision rule for hull breach (pre-registered)

The corpus's four classes are differences between today's sim and Java in a state of a unit that "was prone in
water or in depth 2+ earlier in its game" (`submerged` water history); the attribution to hull breach was a
guess. With the new record each **single difference** is judged from Java's own flags, no sim rule involved:

| Class (as the corpus defines it) | The difference is **explained by breach** iff |
|---|---|
| weapon ruled out: Java `can_fire` false, not destroyed, the sim fires it | the firing report's entry of that weapon has `breached: true` |
| heat capacity: the sim's is higher than the firing report's | `heat_sinks_breached` > 0 in the report and the sim's capacity minus those sinks **equals** Java's |
| crippled: Java true, sim false | Java shows ≥ 1 breached location on the unit and the sim's `is_crippled()` is true once the weapons of the breached locations are out (`apply_breach`) |
| jump MP: the sim's is higher | Java shows ≥ 1 breached location and the sim's jump MP without the jets of the breached locations **equals** Java's |

A difference that is not explained is either `no breach` (Java's record shows no breached location / mount) or
`breach, not sufficient` (a breach is there, the numbers do not close). Per class, on the new collections
(BattleForce 2 set for all four, the Downtown re-collection for jump MP, where the old corpus has all of its 63):

- **verified as the cause**: ≥ 95 % of the differences explained, at least 30 differences in the class, and
  every unexplained one named with its other cause or left as a counted remainder below 5 %;
- **not the cause**: < 50 % explained;
- **inconclusive**: anything between, or fewer than 30 differences in the class.

The overall verdict is "verified" only if all four classes are; otherwise it is given per class. Two side
readings, reported and not part of the verdict: differences of the same four kinds on units with **no**
`submerged` history (breach by a damage roll on a wet leg, which the corpus's class key cannot see), and fields
that become *wrong* with the breach state applied (the emulation over-shoots).

Predicted: verified for weapons, heat capacity and jump MP; crippled verified but with a remainder (Java's
`isCrippled` counts a breached weapon as not viable, and a unit can also be crippled through an ammunition bin
the sim still counts).

## Collections (megamek `4df46c5cb8`, forced withdrawal off, ports 50000–51999, ≤ 4 JVM lanes)

Stored beside the existing set under `runs/java_corpus/4df46c5cb8/games/` (the `ce1c938d5f` set is not touched):

| Set | Games | Driver | For |
|---|---|---|---|
| `ac10` | 160 | UrbanMech mirror, BattleForce 2, outcome-parity engage script ε 0.2, 40 rounds, Princess fire control both sides (the stored `ac10/bf2_*` cell) | hull breach: 709 of the corpus's 1,040 `F-breach` entries came from this cell |
| `topup` (bf2) | 132 | the corpus's BattleForce 2 cells (6 mirrors × 2 starts × 8 seeds + 6 mixed pairs × 6 seeds; engage script mixed with 50 % random legal moves) | hull breach, other units |
| `topup` (downtown) | 132 | the corpus's Downtown cells, same recipe | building state; jump-MP class |
| `skid` | 36 | the stored skid set's games (random legal moves, 0.8 piloting-roll preference, no fire, seeded) | building events on Java's dice |
| `probe` | 2 | Locust and UrbanMech placed on every Downtown hex (roof on building hexes) | roofs these two can walk onto |
| `inside` | 4 | Locust, UrbanMech, Jenner, Trebuchet placed inside every Downtown building hex: standing and prone on the ground floor with the hex's basement rolled NONE / one deep, and prone in the basement | moves from inside (scope step B3) |

Princess games and seeded dice: the dual-bot games with Princess fire control are not seeded by the collector
(as in the stored set); the new set is a new sample of the same cells, not a replay.

## Results

### Verdict: hull breach is **verified as the cause** of all four classes

460 dual-bot games on megamek `4df46c5cb8` (`ac10` 160, `topup` 264, `skid` 36); 67 games with a breach in
Java's record, 1,922 of 26,916 unit observations on a unit with a breached location, 942 of 12,726 fire states
with a breach on the attacker. `java_corpus.py breach --games runs/java_corpus/4df46c5cb8/games --sets
ac10,topup,skid` (add `--no-bins` for the emulation exactly as pre-registered):

| Class (unit with a `submerged` water history, the corpus's key) | Differences | Explained by Java's breach flags | Not explained | Rule |
|---|---|---|---|---|
| weapon ruled out (Java `can_fire` false, the sim fires) | 508 | **508 (100 %)** | 0 | verified |
| heat capacity lower in Java | 465 | **459 (98.7 %)** | 6 | verified |
| crippled in Java, not in the sim | 323 | **314 (97.2 %)** as pre-registered; 323 (100 %) with breached ammunition bins | 9 → 0 | verified |
| jump MP lower in Java | 70 | **70 (100 %)** | 0 | verified |

By board: BattleForce 2 weapon 492, heat 439, crippled 299, jump 57; Downtown weapon 16, heat 26, crippled 24,
jump 13. Every class has more than 30 differences and more than 95 % explained; the prediction held (it named
the crippled class as the one with a remainder).

The remainder, named:

- **crippled, 9** (one Jenner, nine observations, `topup/bf2_jenner_jenner_s1_7`): right torso, left torso and
  right arm breached; its last weapon, the SRM 4, sits in the unbreached centre torso and its only bin in the
  breached right torso (`ammo[].breached`). The pre-registered emulation took the weapons of the breached
  locations out and left the bin. With breached bins feeding nothing (`apply_breach(bins=True)`, added after
  this reading and marked as such) all 323 close. **A port has to breach ammunition bins too.**
- **heat capacity, 6** (plus 9 of the same kind on units never submerged, outside the class): in all 15 the
  unit's destroyed-sink count rises between the observation the comparator takes the sim's units from (the last
  one before the volley, taken before the last mover's move) and the next one. The sim-side input is older than
  the volley; Java's own numbers close at every single observation (`heat_capacity` = total − destroyed −
  breached sinks, asserted in `test_val_bridge_fields.py`). Consistent with a sink lost in a fall during the
  move, not proven per case; a comparator artefact, not a breach question.

Side readings (not part of the verdict):

- No field becomes wrong with the breach state applied (0 "equal without, differs with" on 1,922 breached unit
  observations).
- Differences of the four kinds on units never `submerged`: 1 weapon (Downtown, a Medium Laser with `can_fire`
  false, not destroyed, not breached, unit never in water: unread) and the 9 heat-capacity cases above.
- 346 unit observations with a breached **leg**: walk and run MP equal the sim's in all of them (no MP effect of
  a leg breach in this sample); 20 carry a jump-MP difference, 19 closed by the breach state.
- 731 weapon entries are breached in Java where the sim does not fire the weapon either (out of range or arc):
  invisible to the comparator, they would show after a port only through the plan.

How breaches happen (roll log `breaches`, 460 games): 155 breach rolls after damage to a wet, armored location,
24 of them 10+ (15.5 %; 2d6 ≥ 10 is 16.7 %); 247 locations breached — 175 by exposure (a location without
armor under water after a move, a fall or a stay: no dice) and 72 by damage (the 24 rolls, hits on a wet
location without armor, and the arm that goes with its side torso). Locations: arms 102, side torsos 76, centre
torso 32, legs 31, head 6 (a breached centre torso or head destroys the unit).

What the classification of the new sets says with today's sim (same class keys as the stored corpus):
BattleForce 2 `F-breach` 1,287 entries in 907 states of 9,407 fire and 9,901 unit states; `F-plan-follows` 213.
The stored corpus had 917 in 707 on the same cells.

### "No behaviour change"

- **megamek-gym suites against the branch build** (`--megamek-dir` = the branch worktree): integration
  **17 passed** (105.7 s); validation **217 passed, 0 failed** (802 s at `-n0`), the 13 new tests among them;
  unit suite: see "Records".
- **Seeded dual-bot games, stock `ce1c938d5f` against the branch build**, observation by observation without
  the new fields and `seq`: 34 cells (Downtown, BattleForce 2, Woodland, Desert Mountain 2; five units; with
  and without Princess fire control). 32 identical at the first comparison, 14 of them games in which the new
  hooks fire (skids into buildings with basement rolls, breach rolls and breaches). The two that differed:
  Hunchback / Downtown / seed 17 differs between two runs of the **stock** build in the same places (dice at
  observation 17, a firing report at observation 2), and UrbanMech / BattleForce 2 / seed 21 was identical in
  five further runs on both builds. Seeded dual-bot games are therefore not always byte-reproducible under load
  on either build (friction item below); nothing separates the builds.

### Building state: what the new fields change in the Downtown classification

157 Downtown games (132 `topup`, 25 `skid`; `java_corpus.py buildings --match '^(downtown|dt)_'`), 7,128 unit
observations, 725 on a building hex of the board file. A new sample of the stored cells, so shares are compared,
not states.

| | Stored corpus (board file only) | New set (Java's building state) |
|---|---|---|
| unit observations "inside at ground level" | 550 | 512 by the board file → **498 inside, 14 on rubble** (9 prone, 5 standing) |
| ... standing | 21 | 19 → 14 inside, **5 on rubble** |
| move decisions "standing inside" | 10 | 10 → 7 inside, **3 on rubble** |
| move decisions prone inside: stay only | 232 of 257 | 210 of 237; in a basement 45 of 45; prone on rubble 5, none stay-only |
| `in_building` (Java's own flag) against the elevation reading | not in the record | agrees on all 711 not on rubble |
| mechanism `M-inside` | 12,605 in 98 states | 7,786 in 66; **`M-rubble` 1,076 in 10 states** split off |
| building hexes collapsed | not countable | **14 collapses in 14 of 157 games (8.9 %)**: 13 light hexes, 1 medium at phase CF 4 |
| ... visible as board state afterwards | — | 6; **8 are in the terminal observation's roll log only** (the collapse is in the game's last phase) |
| games with a building hex below its file CF | not in the record | 46 of 157 (29 %); 152 `damage` records: 138 absorbed hits, 14 shots a building blocked |
| skids into a building | 53 arrivals | 64 `skid_charge` records in 53 games, **every one entering at elevation 0** (heights 2–15) |
| basement rolls | 9 rolled hexes in 26 raw games | 64: NONE 39, one deep 20 (normal 10, head 7, feet 3), two deep 5 (head 3, feet 2) |
| basement collapses under the unit | 6 arrivals in a basement | 13 (of the 25 rolls with a basement), **each run twice by Java** (below) |
| wall passages (a chosen step that ends inside) | 3 "moving through" rolls | 1 `wall` record (a Locust, 2 CF to a hardened hex) |

New facts the scope did not have:

1. **Java runs a basement collapse twice.** `BuildingCollapseHandler.checkForCollapse`'s recheck loop
   (`for i < 2 && recheckLoop`) calls `collapseBasement` again with the flag of the first pass still set: the
   unit falls twice (two groups of hit locations, two rolls to avoid pilot damage, the facing die twice) and
   the building loses `ceil(tons / 10) × depth` CF twice. All 13 basement collapses of the set have exactly
   two `basement_fall` and two `basement_collapse` records on their hex (e.g. `skid/dt_preta_1` observation 2:
   CF 40 → 30 → 20, facing 0 → 0 → 2). Step B2 has to port it as Java plays it.
2. **The order of a skid's records is the scope's guess, now read**: building `damage` (absorbs the charge) →
   the unit's hit location → `skid_charge` → `basement_roll` → basement falls / collapse, or `collapse` at once
   when the charge takes the CF to 0 (1 of 64).
3. **A unit that can jump is not locked in.** Inside probes (below), prone on the ground floor: the Locust,
   the UrbanMech and the Jenner each have 74 building hexes whose CF their own mass twice + 10 exceeds. There
   the Locust and the UrbanMech (2 jump MP, all spent getting up) get the stay alone in all 74; the Jenner gets
   it in 9 and **jumps out of the other 65** (every move but the stay is a jump). Java's collapse filter reads
   only the landing hex of a jumping path (`RLBotClient.willBuildingCollapse`, as `PathRanker`'s). The scope's
   section 1 lists the Jenner among the locked-in units; it is not.
4. **Collapses mostly end the game they happen in** (8 of 14), so a board-state reader undercounts them; the
   roll log's `collapse` record is the count.

### Probe sets

- `probe` (Locust, UrbanMech; 271 hexes each, roof on building hexes): 542 move states, 266 on a roof. With
  today's sim: `M-roof` 979 entries in 47 states, `M-building` 888 in 51, `M-roof-jump` 678 in 25 — the roof
  material steps B3 / B6 asked for (the stored probes were a Jenner and a Trebuchet).
- `inside` (Locust, UrbanMech, Jenner, Trebuchet; 133 building hexes × standing / prone with the hex's basement
  rolled NONE or one deep, and prone in the basement): 2,660 move states. Java's list is the stay alone in 74 /
  74 / 9 / 106 of 133 prone ground-floor placements (Locust / UrbanMech / Jenner / Trebuchet) and in 3 / 3–11 /
  9 / 22–24 standing ones. The sim, which has no inside state, has Java's mask in 853 of the 2,660 states, almost
  all of them stay-only lists (`M-inside` 386,314 entries in 1,813 states). The basement type of the
  unit's hex changes Java's list (standing Locust: 17,692 (hex, facing) with no basement, 20,159 with one), as
  the scope's `calcElevation` reading says.

## Conclusion

1. **Hull breach verified** by the pre-registered rule, all four classes (100 % / 98.7 % / 97.2 % / 100 %
   explained, remainder named). The scope's P1 port can go ahead; it must cover weapons, sinks, jump jets **and
   ammunition bins** of a breached location, the roll (10+ after damage to a wet armored location), the
   automatic breach of an exposed location without armor, the arm with its side torso, and the destruction of
   the unit on a centre-torso or head breach.
2. **B0 is done as an instrument**: the bridge reports building state from the server's board, where a unit
   is, and every dice-relevant building event with its place in the roll sequence; a unit can be seated inside
   and a hex's CF / basement set; the corpus keeps the state per observation and 157 Downtown games, 2 roof
   probe sets and 4 inside probe sets are stored with it.

## What the next steps can now pin

| Step | Before | Now |
|---|---|---|
| **P1** hull-breach port | attribution a guess; no breach state to compare | per-location `exposure` / `breached`, per-mount flags, the breach roll and every breach in `roll_log.breaches` (155 rolls, 247 breaches in the set); a breach is scripted in one inject (`test_val_bridge_fields.py::breach_trace`); corpus `F-breach` on the new sets is the port's target (1,287 → 0 on BattleForce 2, the 6 stale-input heat cases apart) and `apply_breach` is the reference the port's unit state must equal |
| **B1** unit elevation as state | elevation in `units[]` only | `elevation`, `in_building`, `rel_height` at the volley too (firing report): the six hex-derived readings can be checked against Java at fire time |
| **B2** skid into a building, basement | end states only; dice order unread; current CF absent | `skid_charge` / `basement_roll` / `basement_fall` / `basement_collapse` / `collapse` with `seq` among the piloting and hit-location records: 64 skids, 64 basement rolls, 13 (double) basement collapses replayable on Java's dice from `raw/`; current and phase CF per hex after every step |
| **B3** moves from inside | 98 inexact states in play, no probes | 2,660 inside probe states with the basement type set; `inject_state` `elevation` / `buildings` for any further placement |
| **B4** fire with a unit inside | level "unknown" for a target whose observation is older than the volley | the report's own elevation and `in_building`; `place_on_server` + `buildings` build hold duels with a unit inside (CF and basement fixed) for `fire_exchange.py` |
| **B5** collapse with occupants | not countable | `collapse` / `collapse_damage` records (14 / 11), CF injection to stage a collapse; rubble per observation |
| **B6** roofs | Jenner / Trebuchet probes | Locust / UrbanMech all-hex probes |

## Records

- megamek `rl-building-fields` `4df46c5cb8` (the build every collection ran on); `0f4d8ec25c` after it is
  documentation only (same classes). `java_corpus.py` names a set's directory after the megamek HEAD, so a
  later collection from the branch head lands under another directory.
- megamek-gym `bridge-fields`: `49f9659` (entry with the rule, tooling, tests; before the collections), then the
  results commit.
- Corpus sets: `runs/java_corpus/4df46c5cb8/games/{ac10,topup,skid,probe,inside}` (466 games, 36 MB) and
  `runs/java_corpus/4df46c5cb8/raw/{ac10,topup,skid}` (full observations, 154 MB). Each game's meta has the
  megamek commit, branch, driver, firing and `forced_withdrawal: false`. The `ce1c938d5f` set is untouched.
- Suites: integration 17 passed, validation 217 passed (megamek branch build, `-n0`); unit suite on the branch
  (`-n 4`): 2,056 passed, 1 failed — `tests/test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool`,
  which fails with the same numbers on master `50f1031` in the main checkout and in both pathfinder forms (the
  passive-starts data file is older than the sim; its re-measurement is deferred to the batch,
  [MoveToContact entry](2026-11-28-princess-move-to-contact.md)). Not touched here.

## Follow-ups (proposed BACKLOG rows)

1. P1 port with ammunition bins (above); gate on the new sets.
2. B2: the double basement collapse.
3. Scope correction: a unit with jump MP is not locked in.
4. Bridge: building state in the terminal observation (8 of 14 collapses are seen only as roll-log records).
5. Corpus: take the sim side's sink count from the volley, not the observation before the last move (15
   heat-capacity differences are this, 9 of them outside any water class).
6. Seeded dual-bot games are not always reproducible under load (stock build).
7. Merge `rl-building-fields` into megamek `main` (director's call: the stored records are tied to
   `ce1c938d5f`; the branch is observation-identical apart from added fields, and `test_val_bridge_fields.py`
   fails on `main`).
