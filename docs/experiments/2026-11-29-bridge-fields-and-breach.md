# Bridge fields for buildings and hull breach; is hull breach the cause of the BattleForce 2 fire residue?

Date: 2026-11-29 · Status: **in progress** (design and decision rule committed before the collections)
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
  is reported per location, weapon, roll-log record and firing report), `tests/test_bridge_fields.py` (no JVM, 9).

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

*(to be filled in)*
