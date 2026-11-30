# Hull breach in the sim (step P1 of the paved-boards batch)

Date: 2026-11-29 · Status: **rule and pins committed; whole-game gate pending** (decision rule below, committed before
the gate was run)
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

* **Underwater weapon rules** (`Compute.java:1426-1466`, `ComputeToHit.java:346`): unchanged, not ported. Weapon
  fire reaches a WET location only between a submerged mek and one in water, where the sim's line and to-hit are
  already a stated gap; the breach roll for such a hit is made (it is in the shared damage function), on damage the
  sim's unported rule decides.
* **Melee wet-location reads** (`melee._location_wet`: kick / punch damage halved under water) still derive WET
  from the hex, not from `loc_status`; they differ only for a unit a skid carried into water in the same round.
* **Ammunition explosion**: the sim's explosion stops at the bin's location (no transfer, no critical roll of its
  own); the breach check is made for that location only.
* **In-place falls on a bridge deck** keep height 0 (Java: deck elevation + depth, `:8980-8984`), **bridge collapse**
  and a **skid's drop** keep their previous totals (split into Java's two parts where there are two). Not
  Java-checked, as before.
* **Units inside buildings, drowning, swarmers**: not sim rules. Java has no drowning rule for a mek.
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

*(pending: the gate has not been run at this commit)*
