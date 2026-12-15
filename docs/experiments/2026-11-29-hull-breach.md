# Hull breach in the sim (step P1 of the paved-boards batch)

> **Bottom line** — *Hull breach in the sim* · kind `sim-port` · verdict `ported`
> **Q:** Does a port of Java's hull-breach rule close the breach difference class, match Java's breach rolls die for die and keep BattleForce 2 parity?
> **A:** Yes: breach differences 1,287 to 6 on BattleForce 2, 79 to 0 Downtown; 1,375 Java episodes replay with 0 differences; BattleForce 2 cells stay in parity, open boards unchanged. Board released for retraining.

Date: 2026-11-29 · Status: **concluded: BattleForce 2 is ready for retraining with this port** (rule and pins in
`d7cdfd5`, with the decision rule below, before the gate was run); **review fixes 2026-11-30** in the section
"Review fixes" at the end (two more rules of the sim corrected there; its numbers supersede the ones above where it
says so)
Git: megamek-gym branch `hull-breach` from master `50f1031` with `bridge-fields` `4b204c6` merged; Java read from
megamek `rl-building-fields` `4df46c5cb8` (= `main` `ce1c938d5f` + observation / roll-log fields), not changed.

Step **P1** of the [buildings and paved-boards scope](2026-11-29-buildings-and-paved-boards-scope.md), on the
groundwork of [bridge fields and breach](2026-11-29-bridge-fields-and-breach.md), which verified hull breach as the
cause of four classes of sim-vs-Java difference on water boards and stored the Java sets this port is pinned on.

## Question

Does a port of Java's hull-breach rule close the corpus mechanism `F-breach` on the BattleForce 2 sets (1,287 entries
in 907 states), reproduce Java's breach rolls and breaches die for die, and leave the whole-game parity of the
BattleForce 2 Princess cells where it is (all six read A), so that the board can be retrained?

## The rule (Java source: megamek `4df46c5cb8`, `megamek/src/megamek/...`)

| What | Java | Sim |
|---|---|---|
| Location status: NORMAL 0, WET 2, BREACHED −1; a breached location never changes again | `ILocationExposureStatus.java:40-45`; `Entity.setLocationStatus`, `Entity.java:4230-4234` | `Unit.loc_status` (state, not a function of the hex) |
| **When the status is set**: at deployment; at every step of a move, after the step's water-entry roll (a jump step: everything NORMAL), and once more when the move is over; in a fall. Not by a skid: a unit carried into water keeps the statuses of the hex it fell in until its move is over | `DeploymentProcessor.java:356`; `MovePathHandler.java:2973-2987` then `:3019`, `:1076`; `TWGameManager.java:24707-24723`; `processSkid` has no call | `Game.reset`; `MovementPhaseMixin._resolve_movement_psrs` (per step), `_execute_move` (end of move), `set_all_normal` for a jump; `PsrMixin._apply_fall_damage_parts` |
| **Which locations are WET** (water below the unit: `elevation < 0`, so not on a bridge deck): a standing mek in depth 1: the two legs, everything else NORMAL; prone, or any mek in depth 2+ (`relHeight() < 0`): every location | `TWGameManager.doSetLocationsExposure`, `:8394-8453` | `breach.set_locations_exposure` |
| **Breach by exposure** (no dice): when the status is set, a WET location with no armor left (front, or rear on a torso; on a limb "rear" is the front armor) is breached. Order: right leg, left leg (standing); else location by location | `breachCheck(entity, loc, hex)` with `hex != null`, `:23362-23364`, `:23412-23419`; `Mek.java:1763-1784` | `breach.breach_check(.., from_damage=False)`, `_armored` |
| **Breach roll after damage**: after every application of damage to a WET location — any source (weapon, kick / punch, fall, ammunition explosion), once per location of a transfer chain — when the armor and structure are marked off and **before the location's critical-hit rolls**, the head hit's pilot damage and `destroyLocation`: 2d6, breached on 10+, while front (and rear) armor is left; breached without a roll when it is not. A location destroyed earlier (`getInternal < 0`) is skipped; one whose structure the hit itself took to 0 is breached first, then destroyed | `TWDamageManager.java:1146-1152` (→ `dealSpecialCritEffects`, `:1154-1163`, `:1166-1168`); `breachCheck` `:23346` (`target = 10`), `:23395`, `:23412`; `breachLocation` `:23450-23453` | `firing.apply_damage` (before `_check_critical`), `_apply_critical_choice` (ammunition explosion); `breach.BREACH_TARGET` |
| **A fall into water**: surface damage in 5-point groups with the statuses the unit had; every location WET; water damage in 5-point groups (each group's breach roll, then its critical roll); the exposure of the hex; the pilot's roll | `doEntityFall`, `TWGameManager.java:24690-24726` | `PsrMixin._apply_fall_damage_parts` (the sim applied one total before) |
| **A breached location**: every mount breached (weapons, ammunition bins, heat sinks, jump jets, AMS) and every critical slot; a standing mek's leg queues a piloting roll per actuator slot not yet hit (+1 upper leg / lower leg / foot, +0 hip); center torso: unit destroyed ("hull breach"), crew abandons it; head: crew doomed, unit destroyed; breached engine slots count as engine hits, three destroy the unit; a side torso takes its arm (not one already destroyed or just blown off) | `breachLocation`, `:23446-23561` | `breach.breach_location` |
| Breached weapon cannot fire, is not ready, is inoperable, is crippled | `Mounted.java:1212`, `:594-602`, `:678-680`, `:1242` | `Unit.weapon_breached`: `firing.best_firing_plan` / `declare_fire` / telemetry, `princess_paths.max_weapon_range`, `Unit.weapon_inoperable` (`is_crippled`, Princess's damage estimate and morale), `aimed_shot_location` (`isOperable`, `Princess.java:1783`) |
| Breached bin feeds nothing, still explodes | `getUsableShotsLeft` `Mounted.java:787-792`, `isAmmoUsable` `:1264-1266`; `getHittableShotsLeft` `:770-775` | `Unit.bin_breached`: `has_ammo_for`, `shots_left_for`, `consume_ammo`, `has_ams_ammo`, BV; `ammo_remaining` unchanged (explosion) |
| Breached sink sinks nothing, also not for the water bonus; breached jet lifts nothing | `Mek.getHeatCapacity` `Mek.java:1576`, `sinksUnderwater` `:1651`; `getJumpMP` `:1095-1098`, `torsoJumpJets` `:1322` | `Unit.breached_sinks` → `heat_capacity`; `heat_sink_slots_remaining` / `jump_jets_remaining` of the location 0 |
| **A breached leg is a leg with every actuator out, not a lost leg**: `getGoodCriticalSlots` / `getBadCriticalSlots` / `hasWorkingSystem` count a breached slot as not working, `isLocationBad` does not look at the breach. Walk MP halved (hip), +2 on piloting rolls at once, no kick, a landing roll after a jump; no +5, the unit can stand | `Entity.java:5592-5601`, `:5763-5775`, `:4190-4193`; `BipedMek.getWalkMP` `:104-160`, `addEntityBonuses` `:310-348`; `KickAttackAction.java:219-225`; `Entity.hasLegActuatorCrit` `:5743-5758` | hip / actuator flags set on breach (`hip_hits`, `leg_actuator_hits`, ...), `*_this_phase` cleared |
| A breached slot can still take a critical hit (`isHittable` ignores the flag); the hit has the slot's own effect (a leg actuator queues its roll again, a sink / weapon mount becomes destroyed, a bin explodes) | `CriticalSlot.java:161-163`; `applyCriticalHit` `TWGameManager.java:20186-20215`, `:20464-20520` | weapons / bins / equipment stay in `critical_pool`; system, sink and jet slots move to `Unit.spent_slots` as `breached:<slot>` (`breach.on_breached_slot_hit`) |
| Battle Value (Princess's heat-map weight and morale): an inoperable weapon has no offensive value; the ammunition cap and the AMS's own value look at `isDestroyed()` only; a breached bin has no value and no explosive penalty; heat capacity, run and jump MP as above | `BVCalculator.java:926-943`, `:1202`, `:505`, `:549`, `:245` | `battle_value._weapon_working`, `_usable_shots` |

Two rules the breach rule rides on were not Java's and are ported with it (both found by the dice replay, below):

* **Fall on entering a hex**: Java falls into the lower of the two hexes and measures the fall from where the unit
  stood to the *floor* of the hex fallen into (`doEntityFallsInto`, `TWGameManager.java:8962-8984`; `doEntityFall`
  takes the water back out for the surface damage, `:24505-24508`, `:24570-24589`). Off a level bank into depth-1
  water the height is 1 and the damage `round(t / 10)`; the sim took the difference of the hex levels (0) and dealt
  half of that (`PsrMixin.moving_fall`, `_fall_facing_and_damage(to_floor=)`).
* **Piloting rolls at the end of the movement phase** (`TWPhaseEndManager.java:118-119`: `checkForPSRFromDamage`,
  `resolvePilotingRolls`) and the reset of a unit's queued rolls at its GET_UP step (`MovePathHandler.java:2075`).
  The sim had neither: a roll queued during movement waited for the end of the firing phase. A leg flooded as a mek
  walks into water rolls here (`MovementPhaseMixin._resolve_movement_end`).

## Where the port stops

* **megamek**: the pins need Java's breach records, which only the branch `rl-building-fields` writes (not merged
  into megamek `main`; the groundwork entry leaves that to the director). The stored fixtures are self-contained;
  the live test `test_val_get_up.py` (water fixture) skips on a build without the breach roll log, because the
  dice of the roll are then not in Java's record.

* **Underwater weapon rules** (`Compute.java:1426-1466`, `ComputeToHit.java:346`): unchanged, not ported. Weapon
  fire reaches a WET location only between a submerged mek and one in water, where the sim's line and to-hit are
  already a stated gap; the breach roll for such a hit is made (it is in the shared damage function), on damage the
  sim's unported rule decides.
* **Melee wet-location reads** (`melee._location_wet`: kick / punch damage halved under water) still derive WET
  from the hex, not from `loc_status`; they differ only for a unit a skid carried into water in the same round.
* **Ammunition explosion**: the sim's explosion stops at the bin's location (no transfer, no critical roll of its
  own); the breach check is made for that location only (BACKLOG row, 2026-11-30).
* **Princess's water hazard** (`BasicPathRanker.calcWaterHazard`, `BasicPathRanker.java:1619-1731`, summed over the
  path's steps by `checkPathForHazards` and added to her expected damage at `:852`): Java's Princess scores a path
  through water by the locations it would flood — 50 per submerged location without armor, the unit-destruction
  factor for a head or center torso — so she keeps a mek with a bare leg out of the pond. Not ported: the sim's
  Princess ranks water steps by the piloting roll alone and now floods locations Java's would have kept dry
  (BACKLOG row, 2026-11-30).
* **In-place falls on a bridge deck** keep height 0 (Java: deck elevation + depth, `:8980-8984`), **bridge collapse**
  and a **skid's drop** keep their previous totals (split into Java's two parts where there are two). Not
  Java-checked, as before.
* **Units inside buildings, swarmers**: not sim rules. **Drowning**: a mek does not drown in Java beyond the pilot's
  suffocation with a life-support hit under water, which the sim has (`crew.suffocation_check`); a head breach kills
  the pilot with the unit.
* **Observation**: no new feature. A weapon in a breached location reads as destroyed in the unit record and in the
  existing weapon-destroyed feature (`observation.py`: `destroyed or breached`); MP, heat-relevant state and the
  crit counts carry the rest. The unit record gets `exposure` / `breached` keys only when a location is not NORMAL,
  so records of games without water are byte-identical.

## Pins

| Pin | What | Result |
|---|---|---|
| `tests/test_java_corpus_breach.py` (no JVM) | every fire state with a breached attacker (942) and every distinct breached unit state (644) of the 460 Java games: fireability, to-hit, plan, heat capacity, MP, crippled, both directions, per state and per mechanism by hand | `F-breach` on the slice **1,125 without the rule → 6** (the six stale-input heat cases); controls: breach fields removed → the four classes back in the groundwork's numbers (508 / 465 / 115 / 37), a breach taken away / added → reported; native state = the groundwork's `apply_breach` on every unit |
| full sets, `java_corpus.py compare` | BattleForce 2 `F-breach` | **1,287 in 907 states → 6 in 6**; Downtown 79 → 0; `F-plan-follows` 213 → 16 (BattleForce 2), 60 → 52 (Downtown); `F-other` 21 → 17 (4 "Weapon out of ammo" were breached bins). No new class |
| `tests/test_breach_replay.py` (no JVM) | 1,375 episodes replayed on Java's dice in roll-log order: 330 falls, 123 breach rolls, 128 breaches (87 exposure, 41 damage), 79 critical rolls, 12 end-of-movement resolutions; 1,232 episodes without a breach in Java | **0 differences**; 42 water-entry falls take their height from the board by `moving_fall`; controls: target 9, no WET, no exposure check, rear armor ignored, arm not with its torso, old fall height, breach roll after the critical roll, a breach without Java's record: each reported |
| `tests/test_hull_breach.py` (no JVM, from source) | what the stored games cannot pin (below) and every consequence | 45 tests |

**What the stored data cannot pin** (rule tests from source, labelled in `tests/test_hull_breach.py`): the breach
roll after weapon or kick damage (in all 460 games every breach record follows a piloting roll; weapon fire reaches a
wet location only in underwater combat, and the dual-bot games have no kicks); a head or center-torso breach played
on; side-torso engine slots (the Preta); an ammunition explosion in a wet location; a critical hit on a breached
slot other than a heat sink (the heat-sink case is in the corpus: the six stale-input states show a breached sink
turn into a destroyed one with the capacity unchanged).

## Decision rule for the whole-game check (pre-registered)

`tools/validation/outcome_parity.py gate --workers 6` on this branch (compiled pathfinder), read against
`docs/experiments/parity_accepted.json` (recorded on master before this port).

1. **Woodland groups** (no water): every one `ok` with the accepted table's sim numbers to the game (the sim is
   byte-identical there: game-hash gate). Anything else is a bug in this branch.
2. **BattleForce 2, Princess arm** (the six mirror groups the retrain depends on): *ready* iff none has a flagged
   quantity (|z| ≥ 2.58 and |gap| ≥ 3), i.e. all six still read A. A `MOVED` verdict (a gap that moved ≥ 5 points)
   without a flag is named with its cause here and does not block. A group that becomes flagged blocks: BattleForce 2
   is then **not ready**, and the entry says what else is needed.
3. **Both scripted, UrbanMech, BattleForce 2** (accepted B: CAP +6.2, z 2.59; recorded cause "hull-breach candidate
   and line of sight to a prone unit in water"). Predicted: the draw / cap excess shrinks. (a) CAP no longer flagged
   → hull breach (with the water-fall damage) was the cause: `BRANCH` B → A, confirmed. (b) still flagged, CAP gap
   moved ≥ 2 points toward Java → part of the cause; the line-of-sight reading stays. (c) moved < 2 points or away →
   hull breach was not the cause of this residual; the recorded cause is corrected.
4. **Downtown and the BattleForce 2 park cell**: the rule changes them (water at (7,7) / (7,8), skids that end in
   water, the fall height, the end-of-movement rolls); every `MOVED` / `BRANCH` is named with a cause or a BACKLOG
   row. Not part of the BattleForce 2 verdict.

Predicted: rule 1 holds; rule 2 holds with every gap moving less than 5 points; rule 3 (b).

## Results

### Whole-game gate (25,000 sim games, 61 cells, compiled pathfinder, 264 s)

The accepted table was recorded on `55be2c4`, which is older than master: read against it alone, a group's move
mixes master's own drift with this port. So the gate was run twice on the same seeds: on the base (`4b204c6` =
master `50f1031` + `bridge-fields`, sim identical to master) and on the branch (`d7cdfd5`).

| Rule | Reading | Verdict |
|---|---|---|
| 1 Woodland (9 groups) | sim shares identical to the base in every group, to the game | **holds** |
| 2 BattleForce 2, Princess arm (6 mirrors) | all six `ok` against the accepted table, none flagged, no gap moved 5 points | **holds: ready** |
| 3 both scripted, UrbanMech, BattleForce 2 | CAP gap +6.2 (z 2.59, flagged; the same on the base) → **+2.0**, DRAW +6.2 → +1.8, no quantity flagged: `BRANCH` B → A | **(a) confirmed**; predicted (b) |
| 4 Downtown, park cell | named below | — |

BattleForce 2, gap = sim − Java in points, base → branch (`*` flagged):

| Group | WIN | LOSS | DRAW | CAP | Verdict (branch) |
|---|---|---|---|---|---|
| Princess, Hunchback | −1.7 → −4.7 | +0.8 → +4.0 | +0.8 → +0.7 | +0.8 → +0.5 | ok |
| Princess, Jenner | −1.0 → −3.8 | +2.0 → +3.8 | −1.0 → +0.0 | −1.0 → +0.3 | ok |
| Princess, Locust | −1.2 → −3.8 | +1.2 → +4.3 | +0.0 → −0.5 | −0.5 → −0.8 | ok |
| Princess, Preta | +5.3 → +1.8 | −7.2 → −3.7 | +1.8 → +1.8 | +1.2 → +1.0 | ok |
| Princess, Trebuchet | +7.3 → +5.5 | −7.3 → −5.7 | +0.0 → +0.2 | +0.3 → +0.5 | ok |
| Princess, UrbanMech | +3.5 → +2.0 | −6.7 → −4.2 | +3.2 → +2.2 | +2.7 → +1.7 | ok |
| Princess, Jenner, parked at (3,13) | +8.8 → +3.2 | −11.5* → −3.5 | +2.8 → +0.2 | +0.2 → −1.2 | BRANCH B → A |
| both scripted, Hunchback | −7.0 → −4.8 | +4.5 → +4.0 | +2.5 → +0.8 | +1.0 → −0.2 | ok |
| both scripted, Jenner | +5.0 → +3.8 | −7.5 → −5.7 | +2.5 → +1.8 | +1.0 → +0.3 | ok |
| both scripted, Locust | +2.5 → +5.3 | −4.8 → −5.0 | +2.3 → −0.3 | +3.7 → +1.0 | ok |
| both scripted, Preta | −5.6 → −2.5 | +5.2 → +2.2 | +0.3 → +0.3 | +0.1 → +0.3 | ok |
| both scripted, Trebuchet | +3.0 → +3.7 | −5.0 → −4.8 | +2.0 → +1.2 | +0.0 → −0.5 | ok |
| both scripted, UrbanMech | −4.1 → −1.7 | −2.1 → −0.1 | +6.2 → +1.8 | +6.2* → +2.0 | BRANCH B → A |

* **The six Princess mirrors stay A.** The port takes 1.5 to 3.5 points of wins from the scripted RL side in every
  one of them (water falls now cost Java's damage, flooded locations stop firing). Three gaps move toward Java
  (Preta, Trebuchet, UrbanMech), three away (Hunchback, Jenner, Locust); pooled over the six the WIN gap goes from
  +2.0 to −0.5 and the LOSS gap from −2.9 to −0.3. No group is flagged on either tree.
* **Both scripted, UrbanMech** (the group whose recorded cause was "hull-breach candidate and line of sight to a
  prone unit in water"): the draw / cap excess is gone (+6.2 → +2.0, z below the bar). Hull breach with Java's
  water-fall damage was the cause, or enough of it that nothing is left to flag; the line-of-sight reading needs no
  separate cause for this group. Where the prediction was wrong: (b) "still flagged" was predicted.
* **Park cell** (Jenner parked at (3,13), accepted B with the cause "the sim's Princess answers a parked Jenner
  differently"): LOSS gap −11.5 (flagged, also on the base) → −3.5, no flag. Not predicted. (3,13) is in the middle
  of the BattleForce 2 pond (depth 1, every neighbour water): the parked unit stands in water and Princess wades in
  to reach it, where the sim's meks fell at half of Java's damage and never flooded. The recorded cause (her answer to an unmoved enemy) explained part of the original gap;
  what was left on master was the water rule.

Downtown (rule 4). Six Downtown groups are `BRANCH` on the **base** already (the accepted table predates master's
batch-final merges), so their verdicts are not this port's. The port's own contribution, base → branch, is at most
1.5 points in any quantity of any Downtown group; two flags cross the bar with it:

| Group | Base (master) | Branch | Cause |
|---|---|---|---|
| both scripted, Hunchback | KNOWN: CAP −11.2*, DRAW −9.8 | DRAW −10.7* (newly flagged), CAP −11.7* | the accepted draw / cap deficit (skids that stop short of buildings and units); −0.9 points across the z bar |
| Princess, Locust | BRANCH: LOSS +3.7 | LOSS +4.9* (newly flagged) | +1.2 points across the z bar; Downtown's building rules (scope B0–B8) |
| both scripted, Locust; both scripted, UrbanMech; Princess Hunchback / Preta / Trebuchet | BRANCH on the base | BRANCH, every quantity within 1.5 points of the base | master's drift since `55be2c4`; not this port |

None of these is a BattleForce 2 group; Downtown is the buildings batch.

### Game-hash gate (seeded games against the committed references, sim `7830c0d`)

Every cell on Woodland, Desert Mountain 2 and Grasslands is **IDENTICAL** (the boards the running open-board
retrain uses): all 20 of the 37 random-action cells and all 3 of the 8 long-game cells on those boards, both
references (`urbie_downtown_long` is unchanged too). Changed (water boards
only; to be re-recorded once, after review, on the integrated tree):

* `game_hashes.json`: 35 of 296 games in 17 cells — `locust_bf2`, `jenner_bf2`, `preta_bf2`, `treb_bf2`, `hbk_bf2`,
  `urbie_bf2`, `locust_downtown`, `jenner_downtown`, `preta_downtown`, `treb_downtown`, `hbk_downtown`,
  `urbie_downtown`, `jenner_bf2_jumpaction`, `locust_bf2_sprint`, `jenner_downtown_sprint`, `locust_bf2_1v2`,
  `jenner_bf2_reply`.
* `game_hashes_long.json`: 12 of 64 games in 4 cells — `jenner_bf2_jumpaction_long`, `locust_downtown_long`,
  `locust_bf2_long`, `hbk_downtown_long`.

`tests/test_game_hash.py` fails on the reference subset it replays for `locust_bf2` and `jenner_downtown_sprint`
(both pathfinder forms): the four expected failures of the unit suite.

### Behaviour changes (everything a seeded game or a consumer can see)

* **New dice**: 2d6 after every application of damage to a wet location with armor left — each 5-point group of
  a fall into water, a kick between meks standing in the same water, weapon hits on a submerged unit, the Preta's
  ammunition explosion in a wet left torso. Before the location's critical rolls.
* **Fall on entering a hex**: Java's height and damage (off a level bank into depth 1: `round(t / 10)`, twice the
  sim's old number), the pilot's roll at +1 per level beyond the first, a fall back into the hex left when that one
  is lower (**from source only**: every stored Java fall whose move is in the record falls into the hex entered). A
  fall from a height into shallower water rolls its surface and water damage as two series of groups (**from source
  only**: the stored falls have height 0 or 1 into depth 1). The same two series, with every location WET between
  them, now apply to the falls whose height the port did not touch: a collapsed bridge's and a skid's drop into
  water.
* **Move records and the round log**: new keys `end_phase_falls` (a list, on the unit's move record) and
  `hull_breach` (a move ended by a breach that destroyed the unit); such a move has `fell: False`. `fall_hex` can
  be the hex left, and `fall_height` is Java's height to the floor of the hex (1 off a level bank, where it was 0).
* **Weapon fire under water**: a shot that lands on a WET location carries the breach roll, since the roll sits in
  the shared damage function (on damage the sim's unported underwater rules decide; "Where the port stops").
* **End of the movement phase**: a standing mek with 20+ damage taken in the phase, or with rolls a flooded leg
  queued, rolls there. A GET_UP attempt drops the unit's queued rolls: the triggers of a fall's critical hits are no
  longer rolled at the end of the firing phase after the unit stood up in the same move.
* **State**: flooded weapons, bins, sinks, jets, AMS; a flooded leg's MP and piloting modifier; units destroyed by a
  center-torso / head breach or by flooded engine slots; `is_crippled`; current BV.
* **`Game.clone` / reset**: `Unit.loc_status`, `breached_sinks`, `breached_jets`, `breach_log` are per-unit state,
  deep-copied by `clone` and cleared by `reset_state` (`test_hull_breach.py::TestExposure::test_reset_and_clone`).
* **Reply blocks** (`princess_reply_channels`, `predicted_reply_channels`, the ghost / oracle-hex diagnostics) on
  BattleForce 2 and Downtown: Princess's reply rank and the expected-damage planes read `weapon_inoperable`, the
  maximum weapon range, heat capacity, current BV and the crippled flag, so they change wherever a unit is
  flooded; checkpoints trained with those blocks on a water board see shifted inputs as well as shifted dynamics.
  Open boards: unchanged.
* **Observation**: no new feature. The weapon-destroyed feature is 1 for a flooded weapon; MP and the unit's
  crit counts carry a flooded leg, jet or engine slot. The unit record has `exposure` / `breached` keys only while
  a location is not NORMAL.
* **Range quality** (`reward.range_quality`): it reads the unit record's weapon `destroyed` flag, which
  `Unit.to_obs_dict` now sets for a flooded weapon (`destroyed or breached`). So the range-shaping reward
  (`RangeAdvantageReward`, `reward.py:507-514`) and the two range-quality observation features
  (`observation.py:431-438`) change on water boards wherever a weapon is flooded: a flooded weapon no longer counts
  toward either side's preferred range.
* **Speed**: no measurable change (`game_hash.py time`, pure-Python pathfinder, base / branch: `treb_bf2` 9.9 / 9.9
  ms per step, `treb_woodland` 8.4 / 8.5, `urbie_bf2` 3.6 / 3.6).

### Existing tests changed (`tools/validation/test_delta.py bridge-fields hull-breach`: 0 removed, 68 added, 0 shadowed)

| Test | Change | Why |
|---|---|---|
| `test_jump_landing_psr.py` (3), `test_pilot_damage.py::TestWaterEntryRoll` (1), `test_psr_falls.py` (4) | two dice (1 + 1) added to the scripted sequence after the fall's hit-location roll; one `rng.consumed == 7` → 9 | a fall into water now rolls for a breach of the location hit; the dice are a roll that holds, every assert is unchanged |
| `test_pred_reply.py::test_info_fields` | seed window 286–295 → 96–105 | seeded BattleForce 2 games are new trajectories; the window is one in which the enemy is immobile once (none of the 62 windows 286–905 has such a round) |
| `test_pred_reply.py::test_block_is_perfect_predictor_block` | 289 → 282 decisions, (286, 25) → (277, 18) valid / with a fall | the same: counts of a seeded BattleForce 2 trajectory set, re-pinned as at every sim change on this board |
| `test_skid.py::test_moves_replayed_on_javas_dice` | `not me.destroyed` → `me.destroyed`, + the breach record | the two cases pinned as "Java: gone (hull breach); the sim keeps it" are now Java's in the sim |
| `test_bridge_fields.py` (2) | the emulation starts from `reconstruct_unit(.., exposure=False)`; the comparator's jump difference is `[]` | `reconstruct_unit` now carries Java's breach state itself; the removed assert pinned the difference the port closes |
| `test_java_corpus.py` | `F-breach` status text (total 160 unchanged) | the old slice's records carry no breach state |
| `test_val_get_up.py::test_sim_replays_java` (@validation, live JVM) | Java's breach rolls (`roll_log.breaches`) are put into the replayed dice behind each fall's hit-location roll; new asserts: one roll per fall in water, target 10, the record right behind its hit location, the sim's breach log = Java's; skips the water fixture on a megamek build without the breach roll log | the sim's fall in water rolls for a breach; the first full run of the suite failed here (the replay had no dice for it). A live-JVM pin of the roll's place and target |

Three new asserts are floors by the tool's reading; all were made exact (`{10: 10, 11: 2}`, `== 751`, `== 1`).

### Suites on the final code

* Unit suite (`-n 4`, on `37862f4`): **2,134 passed, 5 failed** — the four `test_game_hash.py` reference tests above (water
  cells) and `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool` (fails on master; being
  fixed elsewhere).
* Validation suite (`-m validation -n0 --trace-workers 4`, megamek `rl-building-fields` `4df46c5cb8`, ports
  52000+): **217 passed, 0 failed** (583 s) on `37862f4`. The first full run, on `d7cdfd5`, was 216 passed, 1 failed:
  `test_val_get_up.py::test_sim_replays_java[water_fall_trace]`, whose replayed dice had no breach roll for the
  sim's fall in water (table above); with Java's breach rolls in the replay it passes.

## Gaps found on the way, and the test that should have caught each

| Gap | Should have been caught by | Why it was not |
|---|---|---|
| No hull breach at all | `test_val_water_cover.py`, `test_val_psr_falls.py`, the fire-plan / fire-exchange duels | their units have pristine armor in water (a breach by exposure needs a location without armor, one by damage a damaged wet location), and Java's record had no breach field: the state corpus found it as "can_fire false, cause not in the record" |
| A fall on entering water dealt half of Java's damage (height to the hex level, not its floor) | `test_val_psr_falls.py`, `test_val_pilot.py::TestWaterEntryTarget` | they compare the roll's target and that a fall happened; damage per location is compared only for falls in place (`test_val_get_up.py`, `water_fall_trace`), where the two heights agree |
| No piloting rolls at the end of the movement phase; queued rolls not dropped at a GET_UP step | `test_val_fire_exchange.py::TestPilotingRolls` | hold duels: nobody moves, every roll is queued and resolved in the firing phase; nothing in the sim queued a roll for a standing unit during movement before the breach rule |
| Fall into shallower water as one series of groups | `test_val_get_up.py` | no trace falls from a height into water |
| `reconstruct_unit` keeps the leg actuators as a sum and takes every sink / jet of the template as present | — | a reconstruction limit, not a sim rule: the replay harness reads the slots from Java's `crit_slots`; other users of `reconstruct_unit` are unchanged |

## Conclusion

(Of the first round, `fac946a`. After the review fixes: item 1 stands on `641dae5` — the six Princess mirrors `ok`
and unflagged, open-board cells identical; see "Part A: gate, game hash, suites".)

1. **BattleForce 2 is ready for retraining with this port.** All six Princess-arm mirror groups read A on the
   branch, the both-scripted UrbanMech group and the park cell lose their flags, `F-breach` is closed on the Java
   sets (1,287 → 6 stale-input cases) and Java's breach rolls replay die for die. What remains before the retrain is
   bookkeeping: the review of this branch, then P4 (hash references and the accepted table re-recorded on the
   integrated tree). The other paved-batch items (P2 deck residual, P3 skid into a unit) are the director's call;
   nothing in this entry depends on them.
2. The port found and closed two neighbouring rules (the fall on entering a hex, the end-of-movement rolls); both
   are pinned by the same Java replay.
3. Not closed, declared: underwater weapon rules; fall heights on a bridge deck / collapsed bridge / skid drop; the
   breach roll after kick or weapon damage is from source only.

## Follow-ups (proposed BACKLOG rows)

1. P4: re-record the hash references (21 cells) and the parity accepted table on the integrated tree. ~1 h.
2. Fall heights left unchecked (bridge deck, collapsed bridge, a skid's drop): Java collection + replay. ~3 h.
3. Breach roll after a kick or weapon damage on Java's dice (needs a physical-phase replay). ~5 h.
4. Recovery walk after a mid-move fall crosses water without rolls or exposure: count it first. ~2 h.

## Review fixes (2026-11-30)

An independent review of `fac946a` gave "merge after fixes". Part A (this section) answers its findings F1, F2, F5,
F6, F7; Part B (the piloting roll for running with a damaged hip or gyro, F3) has its own section below.

### The move replay (F1, F2, F5)

The review's point: the replay of `d7cdfd5` called the fall, exposure and phase-end functions itself, so three
things the *game* does were pinned only through the harness's copy of them — the height `_resolve_movement_psrs`
hands to `_apply_fall` (F1), `set_all_normal` on a jump (F2), and the rolls of the end of the movement phase (F5).

`breach_replay.replay_move` now plays the unit's move through `Game._execute_move` on the real board, and the phase
end through `Game._resolve_movement_end`, on Java's dice in `seq` order. The move is not stored in the raw
observations; `breach_replay.own_move` takes it from Java's legal-move list of the decision (with Java's path) by
Java's later records only: the unit's next observation and its record in the round's firing report (jump or not,
MP used, `delta_distance`). The one device: the sim plays a unit's further turns after a fall inside the same call
(the retry of a failed get-up, the recovery after a fall on a step), which in Java are the bot's next decision and
the next log; the replay holds the sim to one turn (`_can_stand` False).

| | Episodes (measured) |
|---|---|
| Fixture | 1,446 (the 1,375 of `d7cdfd5` + 71 with a jump's landing-with-damage roll, which only the move replay takes) |
| Move in the record | **1,408**: 682 jumps, 469 walks / runs / turns in place, 219 failed get-ups, 38 falls on a walk's first step into water |
| Not in the record | 38: 24 with several paths to the end state, 14 water-entry falls further along a path |
| Exact through `_execute_move` | **1,408 of 1,408**, after the two corrections below; hex, facing, MP used, distance and Java's `moved` compared on top of the unit state |
| Set aside by name (older than the port and not water rules: BACKLOG) | on the 38 first-step falls: MP at the fall (20: the sim leaves out the turns made before the step), movement type (1: a run's fall is "walk" in the sim); the facing after such a fall is not compared (the sim falls from the facing the move began with). On the 219 failed get-ups: movement type (2: the sim reads it off the MP after the fall; corrected on the branch `hull-breach-run-damage`, below) |

* **F1** (`test_fall_height_of_a_step_into_water`): the 38 first-step falls are 14 off a bank (height 1) and 24 from
  one water hex into the next (height 0). All 38 are exact; with the old height forced at the call (`to_floor`
  dropped) the 14 fail on armor / structure per location. Correction to the numbers above: of the "42 water-entry
  falls that take their height from the board" 38 are walks and **4 are one-hex jumps** (the move record says
  which), whose height is 1 for another reason (next item); and only the 14 + 4 tell the old height from the new.
  Rule test through the move: `test_hull_breach.py::TestMovement::test_fall_off_a_bank_through_the_move`.
* **F2** (`test_a_jump_dries_every_location`): pinned on a Java record. A Jenner jumps out of depth-1 water (both
  legs WET, 6 armor each) onto land and fails its landing roll; the fall hits the right leg; Java rolls no breach
  (`topup/bf2_jenner_jenner_s1_6`, observation 6). With `set_all_normal` removed the sim rolls for a breach of RL
  there. One record: of the 29 failed landing-with-damage rolls, 3 start in water and end on land, and one of
  those hits a leg.
* **F5** (`test_end_of_movement_through_the_game`): all 14 episodes with rolls of the end of the movement phase (the
  12 of `d7cdfd5` and 2 after a jump) run through `_resolve_movement_end`; with it switched off each of the 14
  leaves Java's rolls unproduced. Their targets are compared where the sim assembles them
  (`assemble_pending_psrs`). **Not driven by Java's records**: the reset of the queued rolls at the GET_UP step of
  the sim's recovery after a fall on a step (`game_movement.py`, `unit.pending_psrs = []`). The stored logs hold
  one turn each and the sim's recovery is its own stand-in for the bot's next turn, so there is no Java log to
  replay through it; it has a rule test from source through `_execute_move` and `_resolve_movement_end`
  (`TestMovement::test_recovery_get_up_drops_queued_rolls`). The reset in `_stand_up` is on the replayed path (219
  failed and 206 passed get-ups) but never has anything to drop there: a unit begins its turn with no queued roll.

### Two rules the move replay corrected

Both were found by the first run of the move replay (78 of 1,408 episodes differed) and are fixed with it; both
change seeded games on water boards only.

1. **A jump's failed water-landing roll falls from the surface, not in place.** Java rolls that check with the unit
   put at elevation 0 ("For falling elevation, Entity must not on hex surface", `MovePathHandler.java:845-853`), so
   the in-place fall (`doEntityFall(entity, roll)`, `TWGameManager.java:24934-24958`) has the height elevation +
   depth = the depth: `round(t / 10) × (depth + 1) / 2` of water damage, as off a level bank. The sim fell 0 (half
   of that in depth 1: 2 for a Jenner, Java 4). 47 Java jumps fail this roll; all replay exactly now, none with the
   old height (`test_fall_height_of_a_jump_into_water`). This is the same defect as the fall height of a step into
   water, in the jump path, which `d7cdfd5` did not touch; the old replay took these 47 for walks and read their
   height off Java's damage. *Outside the assignment's "a discrepancy becomes a row" rule: fixed because it is
   this entry's own rule (the fall into water), on Java's dice, and one argument at one call.* The landing-with-
   damage roll keeps the height 0 (Java rolls it before that elevation change): its 29 failed rolls replay
   exactly, three of them into water.
2. **The move's type is its path's.** `_execute_move` read the unit's walk MP *after* the move to call it a walk or
   a run. Since the port a leg flooded on the way halves the walk MP, so a walk at full walk MP into the pond
   became a "run" (run heat 2 instead of 1, +2 instead of +1 on its own shots). Java's type is the last step's,
   compiled before the move (`MovePathHandler.java:384`, `:472`). 6 stored walks had `moved` WALK where the sim
   said run; the type of a move played to its end now comes from the MP before it (`mp_before`,
   `_stand_movement_type(.., mp)`; `test_movement_type_is_the_paths`, rule test
   `test_a_flooded_leg_does_not_turn_the_walk_into_a_run`). Introduced by `d7cdfd5`: before it nothing changed a
   unit's MP during a move that it played to its end. It matters for Part B: the roll for running with damage is
   made for a run.

   **The same rule for a failed get-up is not corrected on this branch.** `_stand_up` reads the type off the MP
   after the fall of the failed attempt (Java: `moveType = stepMoveType`, `:2080`, the GET_UP step's); when the
   fall costs MP (a leg lost, a hip hit) a 2-MP get-up becomes a "run". 2 stored falls show it. That is master's
   behaviour on every board, not the port's: the first form of this fix (`c7666ec`) changed one open-board
   game-hash game (`jenner_grass` seed 1007), which this branch must not do while a retrain runs on that sim. So
   `_stand_up` is as on master here, the replay sets the two episodes aside by name, and the correction is on the
   branch `hull-breach-run-damage` with Part B.

### F6, F7

* **F6**: the two fall branches no stored Java fall reaches (a fall back into the lower hex left; a fall from a
  height into shallower water as two series) are labelled *from source only* in the behaviour-change list.
* **F7**: `breach_check` rolled on `rng.randint` with `rng` possibly None (`_apply_critical_choice` and
  `apply_damage` take an optional generator). Java always rolls there (`Compute.rollD6`,
  `TWGameManager.java:23395`), so there is no skip: `breach_check` uses the module generator for None, as every
  roll of `firing` does (`firing.d6`), and says so
  (`test_hull_breach.py::TestDamagePath::test_the_breach_roll_is_made_without_a_generator`).

### Existing tests changed in Part A

| Test | Change | Why |
|---|---|---|
| `test_jump_landing_psr.py::TestJumpWaterPsrExecution::test_jump_water_psr_fail` | `fall_damage == 2` → `== 4` | correction 1; the comment's "Java trace 2026-11-25" was a failed get-up in water, not a jump's landing |
| `test_breach_replay.py::TestFixture::test_meta`, `test_what_is_left_out_is_counted` | 1,375 → 1,446 episodes (1,375 kept for the first replay), the record counts, the skip reasons | the fixture is rebuilt with each episode's move and the 71 landing-roll episodes; the pins are by hand as before |
| `test_breach_replay.py::TestReplay`, `TestControls` | iterate `_episodes()` (the 1,375) instead of the whole fixture | the 71 new episodes hold a roll the first replay has no rule for; every assert unchanged |

| `breach_replay.compare_end` (helper of both replays) | walk / run MP not compared when the episode destroyed a leg, jump MP not when it destroyed a location or hit a jump jet, **and** Java's observation was taken before `Entity.applyDamage` | Java's MP still count a doomed location and a hit jet until the damage is applied, the sim's state has them at once: the same rule the helper had for sinks and actuators (`pending`). Met by two of the 71 new landing-roll episodes, by none of the 1,375 |
| `breach_replay._Dice`, `extract_episodes`, `_why_not`, `replay_episode` (helpers) | the move replay's fall direction and record of rolls; the move and the landing-roll trigger at extraction; the start of a replay factored out (`start_unit`) | no assert changed; `TestReplay` (the first replay) is exact on the same 1,375 episodes as before |

`tools/validation/test_delta.py fac946a hull-breach`: 0 removed, 13 added, 0 renamed, 0 shadowed, 3 flagged (the
three number changes of the first two rows), 0 new floors.

### Part A: gate, game hash, suites (measured on `641dae5`)

**Gate** (`outcome_parity.py gate --workers 4`, compiled pathfinder, 25,000 sim games, 487 s on a loaded machine;
run from a clean export of the commit), read against the branch's own gate before the fixes (`d7cdfd5`) on the same
seeds:

* Rule 1 holds. 20 of 33 groups are identical to the game: all nine Woodland groups and eleven water-board groups
  of units that do not jump. The other 13 move by at most 1.3 points in any quantity: four non-jumper groups by
  0.1 to 0.2 (one or two games: the move's type after a flooded leg), the nine Jenner and UrbanMech groups by at
  most 1.3 (both scripted, Jenner, BattleForce 2: WIN 44.5 → 45.8). Predicted: under 1 and under 3.
* Rule 2 holds: **the six BattleForce 2 Princess mirrors are `ok`, none flagged** (gap = sim − Java, `d7cdfd5` →
  `641dae5`):

  | Group | WIN | LOSS | DRAW | CAP |
  |---|---|---|---|---|
  | Princess, Hunchback | −4.7 → −4.7 | +4.0 → +4.0 | +0.7 → +0.7 | +0.5 → +0.5 |
  | Princess, Jenner | −3.8 → −3.7 | +3.8 → +3.7 | +0.0 → +0.0 | +0.3 → +0.3 |
  | Princess, Locust | −3.8 → −3.8 | +4.3 → +4.3 | −0.5 → −0.5 | −0.8 → −0.8 |
  | Princess, Preta | +1.8 → +2.0 | −3.7 → −3.8 | +1.8 → +1.8 | +1.0 → +1.0 |
  | Princess, Trebuchet | +5.5 → +5.7 | −5.7 → −5.8 | +0.2 → +0.2 | +0.5 → +0.5 |
  | Princess, UrbanMech | +2.0 → +1.7 | −4.2 → −4.2 | +2.2 → +2.5 | +1.7 → +2.0 |

  Pooled over the six: WIN gap −0.5 → −0.5, LOSS gap −0.2 → −0.3.
* Rule 4: Part A changes no verdict. The gate lists the same 9 `BRANCH` groups as on `d7cdfd5`, each with the cause
  named in "Whole-game gate" above (both scripted UrbanMech BattleForce 2 and the park cell: B → A by the port;
  the seven Downtown groups: master's drift since the accepted table, two flags that cross the bar by about a
  point), and the 2 `KNOWN` Downtown groups. No `MOVED`, `NEW` or `UNATTRIBUTED`. The both-scripted UrbanMech
  group stays unflagged (CAP +2.0 → +1.7), the park cell too (LOSS −3.5 → −3.0).

**Game hash** (`game_hash.py check`, both references, compiled and pure-Python forms: the two forms report the same
differing games): **every cell on Woodland, Desert Mountain 2 and Grasslands is IDENTICAL** to the committed
references (20 of 37 random cells, 3 of 8 long cells; plus `urbie_downtown_long`). Differing, water boards only:
35 of 296 games in the same 17 cells as on `d7cdfd5` and 12 of 64 long games in the same 4 cells (the lists in
"Game-hash gate" above stand; within them the Jenner and UrbanMech cells hold other games than before, by the
jump's water-landing fall). To be re-recorded once, on the integrated tree.

**Suites**: unit suite `-n 4` on `641dae5`: **2,154 passed, 5 failed** — the same five as before the fixes (the four
`test_game_hash.py` reference tests on `locust_bf2` and `jenner_downtown_sprint` in both forms, and
`test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool`, which fails on master). The
validation suite (live JVM) was **not rerun** on the review fixes (217 passed on `37862f4`, above): not measured.

### Part A: second review fixes (2026-11-30): A1, H1

A second independent review gave Part A "merge after one fix" (A1) and found a blind spot in the replay harness
(H1). Both are on `e0c9ad4`.

* **A1 — the pilot's roll after a jump's failed water-landing roll had height 0.** Java hands the fall's height to
  `checkPilotAvoidFallDamage(entity, fallHeight, roll)` (`TWGameManager.java:24755`), which adds `fallHeight − 1`
  when the height is above 1 (`:24844-24846`); the in-place fall of `doSkillCheckInPlace` has the height
  elevation + `depth(true)` (`:24934-24958`) with the elevation set to 0 for this check (`MovePathHandler.java:
  845-853`): the depth. The fall damage already used it (correction 1 above); the pilot's roll did not
  (`_resolve_jump_water_psr` passed 0). Now it passes the depth: **+1 in depth 2, +2 in depth 3**, nothing in
  depth 1. Rule test `test_jump_landing_psr.py::TestJumpWaterPsrExecution::test_failed_water_landing_pilot_roll_counts_the_depth`
  (Jenner, depth 1 / 2 / 3: water roll 4 / 5 / 6, avoid roll 4 / 6 / 8; with the old 0 the depth-2 and depth-3 cases
  fail, 5 and 6). *From source only*: all 47 stored jumps that fail this roll land in depth 1 (fall height 1 at the
  pilot's roll, no modifier), so no Java record tells the old from the new. Depth 2 is e.g. the Downtown pond at
  (7, 8). The landing-with-damage roll keeps height 0 (unchanged: Java rolls it before the elevation change).
* **H1 — the replay compared the pilot's avoid target before the height modifier.** `breach_replay._java_dice`'s
  wrapper of `pilot_avoid_fall_damage` compared the sim's failed-roll target with Java's recorded `fall_avoid`
  target, which is `roll.getValue()` after `addModifier(fallHeight − 1)` (`:24844`, logged at `:24891` / `:24899`).
  A wrong height could not show. It now compares the target the sim's roll was made against (the sim's own
  composition, height included). Measured on the fixture: the pilot's roll is reached with height 0 (286 falls in
  the move replay, 262 in the first replay) or 1 (61 / 75), **never above 1**, so the fix changes no replay result.
  Control on real fixture records, `test_breach_replay.py::TestMoveReplay::test_height_in_the_pilots_avoid_roll`:
  one level added to the 47 water-landing falls' height at the pilot's roll only — all 47 are reported; with the
  harness of `85976c2` the same control reports none of them (run: `0 == 47`).

**Prediction, written before the gate run**: A1 changes a game only where a jump into depth ≥ 2 water fails its
roll and the pilot's roll then comes out differently (a pilot hit, a consciousness roll, dice after it). Groups
without depth-2 water and groups whose units never jump: identical to the game against `85976c2`'s gate
(`gateA2_out`). Jenner / UrbanMech groups on BattleForce 2 / Downtown: at most a handful of games, under 1 point in
any quantity. Decision rule: rules 1, 2 and 4 of "Decision rule for the whole-game reading" below, read against
`641dae5`; any game that changes outside a jumper's water-board group is a defect to find before commit.

**Results (measured on `e0c9ad4`)**: the prediction held.

* **Gate** (`outcome_parity.py gate --workers 4`, compiled pathfinder, 25,000 sim games, 420 s; read game for game
  against the sim records of `85976c2`'s tree, `gateA2_out`, same seeds): **2 of 25,000 games differ**, both in
  the both-scripted UrbanMech Downtown group (`dual__urbanmech_v_urbanmech__citydowntown`, cells `rl8-1_opp8-16`
  seed 552: DRAW at the cap → WIN in round 37; `rl13-0_opp5-15` seed 326: DRAW → DRAW, another trajectory). Cause
  checked on both: an UrbanMech jumps into the depth-2 pond, fails the water roll, and its pilot rolls 5 against
  6 (was 5): a pilot hit where there was none. That group's gaps move by under 0.1 (WIN −1.17 → −1.08, DRAW
  +5.50 → +5.42, CAP +6.00 → +5.92; still `BRANCH`, nothing flagged). Every other group, the six BattleForce 2
  Princess mirrors included, is identical to the game (rule 2: still `ok`, unflagged, the gaps of `641dae5`
  above). Verdicts: 22 `ok`, 9 `BRANCH`, 2 `KNOWN`, as before; no `MOVED`, `NEW` or `UNATTRIBUTED` (rule 4: no
  new verdict to name).
* **Game hash** (both references, compiled and pure-Python forms, `--jobs 4`): **every open-board cell IDENTICAL**
  (Woodland, Desert Mountain 2, Grasslands). The differing games are exactly those of `85976c2`, digest for
  digest: 35 of 296 random games and 12 of 64 long games, all on water boards — random `hbk_bf2` 1,
  `hbk_downtown` 1, `jenner_bf2` 2, `jenner_bf2_jumpaction` 4, `jenner_bf2_reply` 2, `jenner_downtown` 1,
  `jenner_downtown_sprint` 1, `locust_bf2` 3, `locust_bf2_1v2` 1, `locust_bf2_sprint` 3, `locust_downtown` 2,
  `preta_bf2` 3, `preta_downtown` 2, `treb_bf2` 3, `treb_downtown` 2, `urbie_bf2` 2, `urbie_downtown` 2; long
  `hbk_downtown_long` 1, `jenner_bf2_jumpaction_long` 6, `locust_bf2_long` 1, `locust_downtown_long` 4. A1 moves
  no hash game; the two forms report the same games.
* **Suites**: the hull-breach test files (`test_hull_breach.py`, `test_breach_replay.py`,
  `test_java_corpus_breach.py`, `test_bridge_fields.py`, `test_jump_landing_psr.py`) `-n0`: 124 passed. Unit suite
  `-n 4`: **2,158 passed, 5 failed** — the same five as on `641dae5` (four `test_game_hash.py` reference tests on
  `locust_bf2` / `jenner_downtown_sprint` in both forms, `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool`,
  which fails on master). Validation suite (JVM) not run: not measured.
* **No reference re-recorded** (game hash, `parity_accepted.json`).

### Part B: the piloting roll for running with a damaged hip or gyro (F3) — rule and decision rule

**Java** (`4df46c5cb8`). After the steps of a move and after the unit's position, facing, distance, movement type
and MP are set (`MovePathHandler.java:470-475`), "if we ran with destroyed hip or gyro, we need a psr"
(`:516-520`): `Entity.checkRunningWithDamage(overallMoveType)` (`Entity.java:8171-8193`), and, unless it is a
check-false and the unit cannot fall, `doSkillCheckInPlace` (`TWGameManager.java:8692-8756`).

* **When**: the path's type is run or sprint (`overallMoveType = md.getLastStepMovementType()`, `:384`: fixed
  before the move), the mek can fall (`Mek.canFall`: not prone, `Mek.java:1365-1367` — so not after a fall earlier
  in the same path, not after a skid, not for a unit that stays down), and it has a gyro slot that is destroyed or
  breached (`getBadCriticalSlots`, `Entity.java:5599-5601`; a slot only hit this phase is not) or a hip crit
  (`Mek.hasHipCrit` / `legHasHipCrit`, `Mek.java:680-703`: a leg that is not destroyed whose hip has no good slot
  — a flooded leg's hip counts at once). A jump is not a run (its own landing roll, `:776`).
* **Target**: the base piloting roll for the move's type (`getBasePilotingRoll(overallMoveType)`: +3 gyro, +2 per
  bad hip, +1 per other actuator, +2 for a sprint) + 0 for the trigger + the terrain modifier of the hex (0 on the
  sim's terrains).
* **Place in the order of rolls**: after every step's rolls (get-up, skid checks, water entries and the exposure
  of each step) and before the exposure of the end of the move (`:1076`) and the rolls of the end of the movement
  phase. A prone unit that stands and whose move is a run rolls it after its get-up roll; a mek whose leg floods
  on a step of a run rolls it in the same move.
* **A failure** is a fall in place (`doEntityFall(entity, roll)`): prone, new facing, fall damage (in water: the
  water damage and breach rolls of any fall there), the pilot's roll against the failed roll's target. The unit
  keeps the move's MP, distance and movement type (run). No further turn follows from it (`fellDuringMovement` is
  not set, `:1087`).
* **Not ported**: Java makes the roll for a unit a breach destroyed on the last step too (`doSkillCheckInPlace`
  checks neither `isDoomed` nor `isDestroyed`), dice and a fall of a unit that is out of the game; the sim does not.
* **Princess**: her moves go through the same server code, so through the same sim function. Her ranking is not
  changed: the sim's path success probability has carried this roll since the candidate port
  (`princess_paths.py:327-334`, `movement.run_damage_probability`), as Java's does (`SharedUtility.java:599-601`).

**Java dice evidence**: 108 logs of the stored sets hold the trigger; 81 pass the episode rule (the others: weapon
fire on the unit in the same log, a skid check in the same move). The gyro case is among them (a gyro hit and no
hip damage: target 5 + 3).

**Where it is**: this branch, `hull-breach-run-damage`, stacked on `hull-breach` — not on `hull-breach`. The
prediction of the next paragraph held (the rule changes open-board games), which the assignment names as the
condition to stop and report, a retrain being under way on the open-board sim. `hull-breach` therefore carries the
rule's description and decision rule only; the implementation, its pins and its measurements are here ("Part B:
results", below).

**Scope warning, stated before any run**: this rule is not a water rule. A gyro or hip critical hit happens on
every board, so seeded games change on the open boards too wherever such a unit runs. The assignment expects the
open-board game-hash cells to stay identical and says to stop if one moves; the prediction is that some will.

**Decision rule for the whole-game reading** (written before any gate run of the review fixes; `outcome_parity.py
gate --workers 4`, compiled pathfinder, same seeds; four trees: the base `4b204c6`, the branch before the fixes
`d7cdfd5`, Part A, Part B; Part A was `c7666ec` when this was written and is read on `641dae5`, which took the
get-up's movement type back out of this branch):

1. **Part A against `d7cdfd5`** (a jump's water-landing fall, the move's type). Groups without water (Woodland):
   identical to the game. BattleForce 2 / Downtown groups of units that do not jump (Hunchback, Locust, Preta,
   Trebuchet): may differ only through the move's type (a flooded leg on a walk at full MP); predicted under 1
   point in every quantity. Jenner and UrbanMech groups: the water landing costs twice the damage; predicted under
   3 points in every quantity, no direction predicted (both sides jump).
2. **BattleForce 2, Princess arm, on Part A and on Part B**: *ready* iff none of the six mirror groups has a
   flagged quantity (|z| ≥ 2.58 and |gap| ≥ 3) — the rule of the first gate, unchanged. A group that becomes
   flagged blocks, and the entry says what else is needed.
3. **Part B against Part A**. The roll takes wins from whichever side runs more often with a damaged hip or gyro.
   The scripted RL policy does not look at a move's success probability (the legal list only drops moves under
   0.3), Princess does (her fall term): predicted that the scripted side loses 0.5 to 3 points of WIN against
   Princess on every board, less in the both-scripted groups (symmetric). Since Java makes this roll, a gap that
   moves must be read against Java: (a) the pooled |WIN gap| of the Princess arm does not grow by more than 1
   point → consistent with a correct port; (b) it grows by more → the port is exact on the 81 Java episodes but
   something around it is not Java's (candidates: the scripted side's legal list, Princess's avoidance), named
   with a BACKLOG row; not a reason to drop the rule.
4. Every `MOVED` / `BRANCH` verdict of Part A and of Part B is named with the tree that produced it (base →
   `d7cdfd5` → Part A → Part B) and a cause or a BACKLOG row.

### Part B: results (branch `hull-breach-run-damage`; sim and pins `11603fc`, seeded pins `91add62`)

**The rule on Java's dice.** Of the 81 stored logs with the roll that pass the episode rule, **77 are replayed
through `Game._execute_move`, all exact** (`tests/test_breach_replay.py::TestRunningWithDamage`); 3 units are not
in the next observation and one move is not in the record (several paths to its end state). Measured:

| | |
|---|---|
| Damage | gyro hit only **41** (24 passed, 17 failed) · a hip 34 (19 / 15) · both 1 · neither at the start, the leg flooded on the way 1 (failed) |
| Target | 7 (30), 8 (44), 9 (2), 10 (1): the base roll, nothing added |
| Unit | 45 lie prone at the start: the get-up roll, then this one; 13 of them move no hex (the get-up is the run) |
| Java's `moved` | `MOVE_RUN` in all 77, also after the fall of a failed roll |
| Two-sided | 176 stored runs without the roll (unit undamaged, or down at the end of the path) and 16 walks of damaged units that end standing: no roll in the sim either |

Controls, each reported by the replay: no roll (77 of 77), the roll for a walk too (16 of 16), the damage condition
dropped (96 of 96 standing runs), the target off by one (32 of 32 standing starts), the roll before the get-up roll
(45 of 45, on Java's records swapped), no exposure of the last step (the Preta of `topup/bf2_preta_hbk_s2_4`,
observation 20: it lay in the pond, got up, ran ashore and fell there; Java rolls no breach). The gyro case is
pinned on Java's dice (41 moves); no part of the roll is from source only except the sprint's +2 and the roll of
the opponent's unit, which goes through the same function (`tests/test_run_damage_roll.py`, 15 rule tests).

**One thing the replay added to the rule**: the exposure of the last step. Java sets the location statuses at
every step, a get-up or a turn in place included (`MovePathHandler.java:3014-3021`); the sim set them per step
only on the paths `_resolve_movement_psrs` walks, and at the end of the move. Nothing came between until this roll:
a mek that lay in water, got up and ran onto land was still WET when the roll failed there, and its fall rolled
for a breach. `_resolve_run_damage_psr` sets the exposure of the hex first.

**With it on this branch: the movement type of a failed get-up** (`_stand_up`, by the MP before the attempt; Java
`moveType = stepMoveType`, `MovePathHandler.java:2080`). 2 stored falls, exact here, set aside on `hull-breach`
(`TestMoveReplay::test_movement_type_of_a_failed_get_up`). Held with Part B for the same reason: it changed one
open-board hash game on its own.

**Game hash** (both references, both pathfinder forms, from a clean export of `11603fc`; the two forms report the
same games): **the stop condition is met.** 60 of 296 random games differ in 28 of 37 cells and 19 of 64 long games
in all 8 long cells. Random — `hbk_bf2`, `hbk_downtown`, `hbk_grass`, `jenner_bf2`,
`jenner_bf2_jumpaction`, `jenner_bf2_reply`, `jenner_desert`, `jenner_downtown`, `jenner_downtown_sprint`,
`jenner_grass`, `locust_bf2`, `locust_bf2_1v2`, `locust_bf2_sprint`, `locust_desert`, `locust_downtown`,
`locust_grass`, `locust_grassew`, `preta_bf2`, `preta_desert`, `preta_downtown`, `treb_bf2`, `treb_desert`,
`treb_downtown`, `treb_grass`, `treb_woodland`, `urbie_bf2`, `urbie_downtown`, `urbie_grass`; long —
`hbk_downtown_long`, `jenner_bf2_jumpaction_long`, `jenner_desert_long`, `locust_bf2_long`,
`locust_downtown_long`, `preta_grass_long`, `treb_woodland_long`, `urbie_downtown_long`. **Open boards: 23 games in
14 cells** (11 random, 3 long). The sim of this branch differs from `641dae5` in `_resolve_run_damage_psr` and in
the type of a failed get-up only, so these are games in which a unit with a gyro or hip hit runs, or falls getting
up with a leg lost. Both references need re-recording at the merge, for every board.

**Gate** (same command and seeds, 502 s; from the export), Part A `641dae5` → Part B:

* **Every one of the 33 groups changes**, the nine Woodland groups included; the largest move of any quantity is
  1.75 points (Princess, Locust, Woodland: LOSS). **No verdict changes**: the same 9 `BRANCH` and 2 `KNOWN` groups,
  no `MOVED`, no `NEW`. One quantity newly crosses the flag bar inside a group that is `BRANCH` already: Princess,
  Locust, Downtown, DRAW −2.8 → −3.2\* (0.4 points; LOSS in that group was flagged before, +4.9\* → +5.4\*): the
  Downtown building rules' group, moved by this rule by under half a point.
* Rule 2: **the six BattleForce 2 Princess mirrors stay `ok` and unflagged** (WIN / LOSS gap, Part A → Part B:
  Hunchback −4.7 / +4.0 → −4.7 / +3.7; Jenner −3.7 / +3.7 → −3.0 / +3.2; Locust −3.8 / +4.3 → −3.7 / +3.5; Preta
  +2.0 / −3.8 → +1.2 / −3.7; Trebuchet +5.7 / −5.8 → +4.7 / −4.7; UrbanMech +1.7 / −4.2 → +1.2 / −3.2). All six
  LOSS gaps and five of the six WIN gaps move toward Java (the sixth does not move).
* Rule 3: **(a)**. Over the 18 Princess-arm groups the pooled WIN gap is +0.42 → +0.43 and the mean |WIN gap| 2.57
  → 2.47 (BattleForce 2: 3.58 → 3.06; Woodland 2.05 → 2.24; Downtown 2.08 → 2.12). **The prediction was wrong**:
  the scripted side does not lose 0.5 to 3 points of WIN to the roll. Its sim WIN share moves −0.3 on BattleForce
  2, +0.4 on Woodland, −0.2 on Downtown — no direction; Princess's units run with damage too (her fall term weighs
  the roll, it does not forbid the run).
* Both scripted, UrbanMech, BattleForce 2 stays unflagged (CAP +1.7 → +0.7); the park cell too (LOSS −3.0 → −2.8).

**Suites** (unit, `-n 4`, on `11603fc`): 2,174 passed, 9 failed — six `test_game_hash.py` reference tests (the
cells `locust_bf2`, `jenner_downtown_sprint`, `jenner_bf2_jumpaction` in both forms: the references, to be
re-recorded at the merge), `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool` (fails on
master), and two seeded-game pins, re-measured in `91add62` and passing there:

| Test | Change | Why |
|---|---|---|
| `test_pred_reply.py::TestOracleHex::test_block_is_perfect_predictor_block` | 282 → 284 decisions, (277, 18) → (280, 20) valid / with a fall | counts of a seeded BattleForce 2 trajectory set, re-pinned as at every sim change; the bound (> 0.9 of the rounds without a fall hit: 252 of 260) is unchanged and holds |
| `test_outcome_parity.py::TestSim::test_a_legged_princess_plays_on` | seed 278 (leg lost in round 6 of 8) → seed 120 (round 7 of 9) | the test's rule is "the first game from seed 120 in which her unit loses a leg before the last round"; with the roll that is seed 120 itself. Both asserts kept |
| `test_breach_replay.py` (`TestFixture`, `MOVES`, `RECORDS`) | 1,446 → 1,523 episodes, 469 → 546 walks, the skip reasons | the 77 episodes with the roll; pins by hand |

`tools/validation/test_delta.py fac946a hull-breach-run-damage`: 0 removed, 0 renamed, 0 shadowed, 0 new floors.

**Left for the merge** (BACKLOG row "Merge `hull-breach-run-damage`"): ~~the docstring of
`movement.run_damage_probability`; the `docs/sim-status.md` row~~ — both done in the second review fixes (below).

**Reading.** The rule is Java's on 77 of 77 stored moves, changes no parity verdict and leaves BattleForce 2
ready. It is not mergeable while the open-board retrain runs: it changes those games.

### Part B: second review fixes (2026-11-30)

A second independent review gave Part B "merge after fixes" (and only after the box retrain drains). Its findings
and what was done, on this branch after merging `hull-breach` (`e0c9ad4`, the A1 / H1 fixes of Part A):

* **B1 — the run roll in the retry branch had no pin.** `_stand_up`'s retry (up after a failed get-up, then on
  toward the destination) makes the roll when the whole turn is a run, but the stored Java logs hold one turn each
  and the replay holds the sim to it (`_can_stand` False), so nothing reached it. Rule tests from source
  (`MovePathHandler.java:516-520`, `Entity.checkRunningWithDamage` Entity.java:8171-8193, `continueTurnFromFall`
  :1084-1096): `tests/test_run_damage_roll.py::TestOrder::test_up_after_a_failed_get_up_then_a_run` (a prone
  Hunchback with a gyro hit fails the first get-up, gets up at the second, walks two hexes: 6 MP, a run; the roll
  is made, target 5 + 3 = 8, fails, the fall is where it stopped, the get-up's fall stays in `standup_falls`) and
  its control `test_up_after_a_failed_get_up_in_place_is_no_run` (up in its hex at 4 MP = walk MP: a walk, no
  die). Mutation: the retry branch's roll removed — the first test fails, the 77-move replay does not notice
  (as the review said). *From source only.*
* **Sim-status row** for the roll added (`docs/sim-status.md`, "PSR & Falls"). **Docstring** of
  `movement.run_damage_probability` corrected (it said the sim does not roll when a unit moves). `movement.py` is
  a fingerprinted pathfinder source: the compiled pathfinder was rebuilt into scratch with
  `tools/build_pathfind.py --build-lib` (fingerprint `ec4d16b8497145f7`) and every run of this section used that
  build; a docstring changes no behaviour.
* **The three run-trigger logs with no end observation** have their own skip bucket
  (`breach_replay.RUN_GAME_END`, "the game ended in the log"; 3, and "unit not in both observations" 62 → 59). In
  all three the game ended in that log, so the units are only in `final_units`: the other unit destroyed
  (`topup/bf2_jenner_jenner_s0_0`, obs 30), the round cap (`topup/bf2_treb_urbie_s5_3`, obs 39), and the unit's
  own destruction (`topup/bf2_treb_urbie_s5_4`, obs 15: water entry, a leg breach, the failed run roll, a fall that
  breaches every torso). Not replayed to the end: that needs a comparison of a post-game state the replay does not
  have; not straightforward, so a bucket. The fixture was rebuilt from the same raw logs: the 1,523 episodes are
  identical, only `meta.skipped` changed.

**Behaviour changes of Part B the first write-up did not list** (in addition to "the roll is made" and "the type
of a failed get-up"):

1. **`fell` / `psr_reason` now also mark a fall at the destination.** A failed run roll sets `fell` True in the
   move record with `psr_reason` "running with damaged hip actuator or gyro" and `fall_hex` = the hex the unit
   reached. Every consumer that reads `fell` as "stopped short of its move" now also sees falls at the end of a
   completed move. Checked: `test_pred_reply.py::TestOracleHex::test_block_is_perfect_predictor_block` leaves
   "fell" rounds out of its bound because "a fall stops a unit short of its move". On its seeds (41-100, this
   branch) none of the 20 fall rounds is a run-roll fall (17 get-up falls, 3 water-entry falls), so the pin means
   what it says today; but its rationale no longer covers every `fell` round: a run-roll fall leaves the unit on
   the predicted hex (prone, another facing). **Not changed** — reported; a future pin shift there would need
   the filter to read `psr_reason`.
2. **Retry branch: the run fall overwrites the move record's fall keys.** Up after a failed get-up, a failed run
   roll merges its fall into the record (`{**stand_info, **run_fall}`): `psr_reason`, `psr_target`, `psr_roll`,
   `fall_hex`, `fall_damage`, the pilot's roll are the run fall's; the get-up falls remain in `standup_falls`.
3. **Every run by a damaged unit spends 2d6, pass or fail.** Any seeded game in which a mek with a gyro or hip hit
   runs draws two more dice from the game's generator, so it diverges from the old sim even when no one falls
   (so hash games can differ with no fall in them; how many of the 60 / 19 above are of that kind was not
   counted).

**Suites (second review fixes)**: on `d267f57` (merged `hull-breach` `e0c9ad4`), compiled pathfinder
from the scratch rebuild: the new and touched test files (`test_run_damage_roll.py`, `test_breach_replay.py`,
`test_hull_breach.py`, `test_jump_landing_psr.py`, `test_java_corpus_breach.py`, `test_bridge_fields.py`) `-n0`:
150 passed. Unit suite `-n 4`: **2,182 passed, 7 failed** — the six `test_game_hash.py` reference tests of the
first Part B run (`locust_bf2`, `jenner_downtown_sprint`, `jenner_bf2_jumpaction`, both forms: the references, to
re-record at the merge) and `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool` (fails
on master). No game-hash reference or accepted table re-recorded; no gate or hash run on this round (the fixes
change no sim behaviour: tests, a skip bucket, a docstring, docs — the Part B numbers above stand, plus A1's two
gate games carried in by the merge).

## Records

* megamek-gym `hull-breach`: `d7cdfd5` (rule, pins, entry with the decision rule), `37862f4` (gate results, the live
  get-up replay, exact floors, BACKLOG rows), then the suite numbers. Review fixes: `c7666ec` (Part A), `0183f55`
  (the decision rule of the fixes' gate), `641dae5` (the get-up's movement type back as on master: the tree the
  Part A numbers are measured on). Part B: branch `hull-breach-run-damage`. Java:
  megamek `rl-building-fields` `4df46c5cb8`, read only.
* Fixtures: `tests/data/breach_episodes.json.gz` (1,375 episodes), `tests/data/java_corpus_breach_states.json.gz`
  + `java_corpus_breach_expected.json` (1,586 states); built by `java_corpus.py breach-episodes` / `slice-breach` /
  `pin` from `runs/java_corpus/4df46c5cb8`.
* Gate records (scratch, not checked in): base and branch sim records per cell and the two result JSONs; for the
  review fixes the sim records and result JSON of `641dae5` and of the stacked branch.
