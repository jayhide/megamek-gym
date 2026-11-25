# Sim Harness Feature Status

Single source of truth for the Python sim's rules coverage vs Java MegaMek. Scope: the sim harness only (`megamek_gym/sim/`). Project-wide RL goals live in the root `CLAUDE.md` "Future Goals" section.

**Maintenance rule:** when you implement, simplify, descope, or plan a sim feature — or add/extend its validation coverage — update the relevant row here in the same commit.

## Legend

| Status | Meaning |
|--------|---------|
| Implemented | Matches Java MegaMek for the supported scope; any divergence is a bug |
| Simplified | Deliberately diverges from Java; Notes describe the delta |
| Planned | Not yet implemented; intended future work (see [Planned Improvements](#planned-improvements)) |
| Not planned | Out of scope for the sim harness; no current intent |

**Validation column:** names the pytest file/class that cross-validates the row against Java (`tests/test_val_*.py`, `tests/sim_validation/*`, or unit tests), or `—` if uncovered. Reference test files, not match percentages — tests stay accurate as code evolves.

## Movement

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| Walk/run enumeration (deque `LongestPathFinder` port, default) | Implemented | `test_val_legal_moves.py` (Tier 1/2/3), `test_val_bf2.py` | Lazy relaxation, separate forward/backward passes (backward walk-only), walk/run dedup, turn constraints (no opposite turn, max 3 consecutive), FIFO PQ tie-breaking. Run-prohibited state is part of the node key so walk-capped (water) paths can't sterilize run-capable ones (sim reaches a superset of Java's surviving destinations; Tier 2 allows sim-only extras). ~2.1ms/call. Zero java-only hexes. |
| BFS alternative algorithm | Simplified | `test_val_legal_moves.py` | Non-default (`algorithm="bfs"`). Multi-objective, forward-only, ~1.0ms/call; small hex-coverage gap vs deque. |
| Jump movement | Implemented | `test_val_jump.py` | Terrain-ignoring, max(3, distance) heat, +3 to-hit. Jump onto collapsing buildings blocked (tonnage > CF). |
| Sprint (TacOps) | Implemented | `test_sprint.py` | `allow_sprint` config, off by default. 2× walk MP, +3 heat, no firing. Training integration pending (see Planned Improvements). |
| Prone movement / stand-up | Simplified | `test_val_legal_moves.py`, `test_val_get_up.py` (Java's own dice replayed through the sim: every fall and the final state exact), `test_get_up_roll.py`, `test_val_template_gaps.py` (`TestStandUpHeat`) | Java's `hasJustStood` free-turn chain from current facing; GET_UP costs 2 MP (`GetUpStep.java`, not ceil(walk/2)); standing still emits only the original facing. **"Getting up" piloting roll** (since 2026-11-25; before, a prone unit always stood): TN = `Game.piloting_target` (skill, small cockpit, +3 gyro hit, +2 hip, +1 other leg actuator) + terrain; each attempt costs 2 MP and 1 heat; a failure is a fall in place (see Fall damage) and the unit stays prone. Simplified: Java hands the unit another movement turn while its MP used are below its run MP and the player decides again; the sim has one decision per round, so the unit keeps trying while it has the MP (4 attempts at run MP 8) and, once up after a failure, takes the chosen facing if it meant to stay in its hex, or walks toward the chosen destination with the MP left. More than walk MP spent counts as a run. Sim Princess does not weigh the roll in her ranking (Java skips it in `getMovePathSuccessProbability`) but stays down when the roll is 10+ (`Princess.isImmobilized`, fall-shame index 5). |
| Backward movement | Implemented | `test_val_legal_moves.py`, `test_val_bf2.py` | Blocked across elevation changes (`MoveStep.isMovementPossible()`); backward pass limited to walk MP (`BackwardStep.setRunProhibited(true)`). Board-edge fallback matches `NextStepsAdjacencyMap`: when the hex behind is off-board, the backward pass generates a FORWARD step instead, so "backward" paths mix in forward movement near edges. |
| Enemy-hex blocking + stacking filter | Implemented | `test_val_legal_moves.py` | Pathfinder blocks entering enemy-occupied hexes (`MovePathLegalityFilter`); output filter prevents ending on enemy or teammate hexes. |
| Damaged-unit move restrictions | Implemented | `test_val_legal_moves.py`, `test_val_psr_falls.py` | `_apply_move_legality_filter()` matches `MoveStep.compileIllegal()`: gyro destroyed → turn-one-hexside (prone) or stand still; both arms + leg destroyed → no stand-up; shutdown → no moves. |
| Leg/hip actuator MP reduction | Implemented | `test_val_psr_falls.py` | Matches `BipedMek.getWalkMP()`: hip halves MP, each non-hip leg actuator crit = −1 MP. |
| Partial-move second turn after mid-move fall | Not planned | — | Java gives a prone entity a second movement turn in the same round with accumulated state (`mpUsed > 0`, `movedBackwards`); sim enumerates from clean state. Such steps (`mp_used > 0` in obs) are skipped during cross-validation. |
| Climb mode OFF | Not planned | — | Sim uses climb mode ON only (Java default for Meks, `GUIPreferences.java:583`): no under-building movement, no building-type MP surcharge. |
| Skidding | Not planned | — | Pavement/road skid mechanics absent. |
| Agent path choice (multiple paths per hex) | Planned | — | Currently one path per (hex, facing); paths to the same hex can differ in TMM and fall risk. Root Future Goal 1. |

## Combat / Firing

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| `compute_to_hit()` modifier stack | Implemented | `test_val_combat.py` | Base gunnery, range, min-range penalty, attacker movement (+1/+2 walk/run), TMM, heat gunnery modifier, terrain (intervening + target woods with elevation gating), partial cover (+1, precomputed in `LosTable`), attacker prone (+2, leg weapons impossible), target prone (−2 adjacent / +1 at range), target immobile (−4), arm actuator damage (shoulder +4, upper/lower arm +1 each), sensor damage (+2 per hit). Validated against `WeaponAttackAction.toHit()` via `firing_report` telemetry. |
| Firing arcs + torso twist | Implemented | `test_cross_validation.py`, `test_val_ammo.py` (`TestUrbanMechArcs`) | Reuses `in_firing_arc_with_twist()` from `reward.py`; ±1 hex-side, none while prone (`firing.max_torso_twist`, Java `Mek.canChangeSecondaryFacing()`; until 2026-11-24 a prone unit could twist, and the Java telemetry it was validated against forced the twist too). |
| Arm flipping | Simplified | `test_val_ammo.py` (`TestUrbanMechArcs`, UrbanMech only) | Java lets a mek with no lower-arm / hand actuator in either arm flip both arms to fire into the rear arc (`Entity.canFlipArms()`; Princess's "beta strike"). The sim has no flip. The UrbanMech (both weapons arm-mounted) gets the same all-round coverage from `max_torso_twist=2`, cross-validated standing and prone. **Gap**: the Jenner (4 arm Medium Lasers) and Locust (2 arm MGs) can flip in Java and cannot shoot to the rear in the sim. |
| Rare firing-arc edge cases | Simplified | `test_val_combat.py` | Known gap; specific edge cases in arc computation can diverge. |
| Cluster weapons (SRM/LRM), variable-damage weapons, AMS | Implemented | `test_val_combat.py`, `test_val_damage.py` | Cluster hit table; AMS reduces missile hits. |
| Prone / sensor-destroyed firing restrictions | Implemented | `test_val_combat.py` | Sensors destroyed (2+ hits) blocks all fire; prone biped fires arm weapons from only one arm. |
| Ammo conservation (Princess) | Implemented | `test_val_ammo.py` (`test_ammo_conservation_matches_java`), `test_ammo_rules.py` | Port of `Princess.calcAmmoConservation` at the default aggression: a shot is fired only when its hit probability is above a floor that rises as the weapon's bins drain (no TN-12 shot with ≤ 3 rounds left, no TN-11 shot with 1 left). **The floor is at least 0.01 for every weapon, so no shot at TN 13 or worse is ever fired, by any unit on either side** — the part of this change that reaches every pairing: before 2026-11-24 the sim fired them (5–7 % of legal weapon-shots in Trebuchet / Hunchback Woodland replays; 83.0 → 85.0 and 72.0 → 74.0 on 200 games each, reviewer's measurement in `docs/experiments/2026-11-24-empty-bin-crossval.md`). The conservation part proper withheld nothing in those games and matters for small bins (UrbanMech). Applied in `select_weapons_under_heat()` for RL and Princess units. Added 2026-11-24; before that the sim fired at any legal TN. |
| Heat-constrained weapon selection | Simplified | — | `select_weapons_under_heat()` is a simplified port of `FireControl.calcFiringPlansUnderHeat()`: heat budget = effective_sinks − current_heat − movement_heat + 5, greedy selection by damage/heat efficiency, `OVERHEAT_DISUTILITY = 5.0` per point over budget. Java iterates all heat levels building optimal plans; sim is greedy single-pass. Used by both RL and Princess units. |
| Building cover modifier for firing | Simplified | — | Absent. |
| RL agent firing control | Planned | — | `firing_mode="agent_target"` (agent picks target) exists; full weapon selection and torso-twist control not yet. Root Future Goal 4. |

## Damage & Critical Hits

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| Damage cascade (armor → internal → transfer) | Implemented | `test_val_damage.py`, `sim_validation/test_damage.py` | Damage transfer map; location destruction. |
| Hit location tables | Implemented | `test_val_damage.py` | Front/left/right/rear 2d6 tables; cluster hit table. |
| Slot-weighted crit selection | Implemented | `test_val_damage.py`, `sim_validation/test_crits.py`, `test_val_unit_state.py` (`TestEveryUnitTemplate`: the hittable slot table of every location of every unit against Java's `crit_state.crit_slots`, exact) | Matches Java's numbered crit slot table: each item appears once per slot occupied (`WeaponData.slots`; gyro=4, engine CT=6, engine side=0/2/3, sensors=2, life support=2/1, cockpit=1, actuators=1 each). Per-location `heat_sink_slots` / `jump_jet_locations` from MTF data. Hand actuators are no-op crit absorbers for correct weighting. Leg actuators individually tracked (hip, upper, lower, foot). DHS destruction removes `dhs_slots` from the pool. The pool is `firing.critical_pool`; slots Java marks un-hittable take no entry (the Preta's CASE, counted as a slot until 2026-11-25; Endo Steel). The UrbanMech's head heat sink was missing until 2026-11-25. |
| TW crit roll table + TAC | Implemented | `test_val_damage.py` | 8-9 = 1 crit, 10-11 = 2, 12 = 3 or head blown off. Through-armor crit on hit-location roll of 2 grants 1 guaranteed crit. |
| Head crits (cockpit / sensors / life support) | Implemented | `test_val_damage.py` | Cockpit crit kills pilot. |
| Heat sink / jump jet crits | Implemented | `test_val_damage.py` | HS crits in any location with extra sinks; each destroyed JJ = −1 jump MP. |
| Engine & sensor crit effects | Implemented | `test_engine_sensor_damage.py` | Engine hit = +5 heat/turn each; sensor hits add to-hit / block fire (see Combat). |
| Ammo consumption | Implemented | `test_val_ammo.py` (`TestAmmoRunsDry`), `test_weapon_selection.py`, `test_ammo_rules.py` | One shot per firing for every weapon with an ammo bin; a weapon with empty bins is not fireable. Cross-validated against Java games that empty an AC/10 bin (counter, fireability, to-hit number and Princess's fire / hold decision per firing phase; `docs/experiments/2026-11-24-empty-bin-crossval.md`). Princess's damage estimate skips dry weapons (`out_of_ammo` in the unit dict, Java `FireControl.getMaxDamageAtRange`; source reading, unit-tested). Until 2026-11-24 only missile weapons were counted (`docs/experiments/2026-11-24-urbanmech-downtown-draws.md`). The reply / expected-damage observation features still count dry weapons. |
| Crippled status | Implemented (status only) | `test_val_ammo.py` (`test_dry_ac10_cripples_the_urbanmech`, `TestPrincessDryBin`, `TestCrippledDamage` on eight damaged Trebuchet fixtures, `TestCrippledPreta`), `test_ammo_rules.py` | `Unit.is_crippled()` ports `Mek.isCrippled()` (3 limbs / 2 torsos with internal damage, side torso lost, engine / gyro / sensor hits, no viable weapon: < 5 damage and nothing reaching 6 hexes — an UrbanMech with a dry AC/10). Compared with the bridge's per-unit `crippled` field. Nothing in the sim acts on it: see Forced withdrawal under Princess AI Fidelity. Pilot hits are not tracked in the sim (cross-validation passes Java's). Java counts the Preta's Anti-Missile System as a weapon (2 damage, range 1) and the sim does not; it never decides the result (both PPCs gone → crippled in both, checked against Java). |
| Ammo explosion from crits | Simplified | `test_ammo_rules.py` (`TestEmptyBinCritSlot`), `test_val_template_gaps.py` (`TestAmmoExplosionRemovesTheUnit`: Java trace), `test_val_unit_state.py` (per-bin explosion damage, every unit) | Full bin explodes at once. Explosion damage uses actual per-round weapon damage (not hard-coded). A bin fired dry keeps its critical slot hittable until a crit lands on it (no explosion), as in Java (`CriticalSlot.isHittable`; source reading). **An explosion takes the unit out of the game whatever the damage** (since 2026-11-25): in Java the pilot auto-ejects on any ammo explosion (`TWDamageManager`: `ammoExplosion && mek.isAutoEject()`; auto-eject is on by default, conditional ejection off). Before, the sim destroyed only the location (plus the unit for a CT / head bin), so a side-torso bin never killed. Not modeled: the explosion's damage transferring inward (moot once the unit is out), CASE. |
| Fall damage | Implemented | `test_val_get_up.py` (direction, table side, location and damage of each fall against Java), `test_get_up_roll.py` (`TestFallRules`) | Java `doEntityFall` (since 2026-11-25): one d6 gives the direction of the fall (new facing = facing + d6 − 1) and the hit table (0 front, 1–2 right, 3 rear onto rear armor, 4–5 left); damage = round(tonnage / 10) × (levels + 1), half up (Preta 5, Jenner 4; the sim floored: 4 and 3), in 5-point groups each with its own location roll. Before: a uniform new facing, always the front table, one location. Not modeled: the pilot-damage roll of a fall (the sim has no pilot hits at all; seen in the Java trace). |

## Heat

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| Heat generation | Implemented | `test_val_heat.py`, `test_heat_mp.py`, `test_val_template_gaps.py` (`TestStandUpHeat`) | Walk +1, run +2, sprint +3, jump max(3, distance), per-weapon heat, +5 per engine hit per turn. +1 per stand-up attempt (since 2026-11-25; `sim_validation/test_heat.py` counts the "getting up" rolls of the roll log). |
| Dissipation + water cooling | Implemented | `test_val_heat.py` (`TestDoubleHeatSinkCapacity`: Preta trace, exact), `test_val_unit_state.py` (`TestHeatSinkCapacity`: every sim unit's sink count and heat capacity against Java's `heat_sinks_total` / `heat_capacity`), `test_heat_capacity.py` (every template's sink count and type against its MTF), `test_val_template_gaps.py` (`TestWaterCooling`: Trebuchet in depth-1 water and Locust on a bridge deck, Java trace), `test_val_unit_state.py` (`TestEveryUnitTemplate`: `leg_heat_sinks` against Java's leg slot tables) | Dissipate = min(heat, capacity + water bonus), capacity = working sinks × `heat_sink_capacity` (1 single, 2 double; Java `Mek.getHeatCapacity()`; a destroyed double sink removes 2). The same capacity feeds Princess's heat budget in `firing.select_weapons_under_heat`. Depth 2+ or prone in water: min(6, capacity); standing in depth 1: min(6, leg sinks × per-sink capacity). Fixed 2026-11-24: capacity was the sink *count*, so the Preta (11 double) sank 11 instead of 22 ([entry](experiments/2026-11-24-preta-double-heat-sinks.md)). Simplified: the depth-1 bonus counts the template's leg sinks whether or not they are destroyed (Java skips destroyed ones). Known gaps found 2026-11-25, not fixed: `TBT_5S.leg_heat_sinks` is 0 although the Trebuchet has two sinks per leg (no depth-1 bonus in the sim); Java adds 1 heat for a stand-up attempt (`MovePathHandler`, `heatBuildup += 1`), the sim and the heat validator do not (`-m stochastic --rng-seed 7`: `test_jenner_heat_generation` is off by exactly 1 on one round). Not cross-validated: capacity after a sink crit or with a sink-bearing location destroyed (the sim keeps a blown-off location's sinks). Since 2026-11-25: the Trebuchet's four leg sinks count (`leg_heat_sinks` was 0), and a unit on a bridge deck gets no water bonus (Java `Mek.sinksUnderwater`: elevation ≥ 0; the sim used the water under the bridge). Not modeled: a destroyed leg sink still counts toward the depth-1 bonus. |
| Shutdown / startup | Implemented | `test_val_heat.py` | TNs match Java's `HeatResolver`: 14→4, 18→6, 22→8, 26→10, 30→12. |
| Ammo cook-off (heat 19+) | Implemented | `test_val_heat.py` (`TestAmmoExplosionTN`), `sim_validation/test_princess_heat.py` | Java's `roll < tn` convention with TNs 19→4, 23→6, 28→8; boundary and statistical cross-validation. |

## PSR & Falls

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| Mid-movement falls | Implemented | `test_val_psr_falls.py`, `sim_validation/test_psr_falls.py` | `_resolve_movement_psrs()` walks the stored path hex-by-hex, rolls water-entry PSR; first failure = fall at that hex (prone, random 1d6 facing), fall damage `tonnage // 10 × (fall_height + 1)`, then automated recovery: if ≥2 MP remain, stand-up PSR and greedy walk toward original destination (walk only). |
| Damage-induced fall queue | Implemented | `test_val_psr_falls.py`, `sim_validation/test_psr_falls.py` | Pending-PSR queue on Unit. Triggers: 20+ damage in a phase (modifier `damage // 20`), gyro hit (+3; destroyed = auto-fall), hip crit (+2), leg actuator crit (+1); leg destruction = auto-fall. Resolved after firing via `Game._resolve_pending_psrs()` with cascading (fall damage can queue more PSRs). |
| Automated stand-up recovery | Implemented | `test_val_psr_falls.py` | Stand-up requires sufficient MP; validated via `gyro_destroyed_trace` / `hip_damaged_trace` deterministic state injection. |
| PSR path pre-filter (< 0.3) | Implemented | `test_val_legal_moves.py` | Cumulative water-entry PSR; matches `getMovePathSuccessProbability() < FALL_TOLERANCE`. GET_UP PSR excluded (matching Java). No false triggers for running-in-heavy-woods or forward elevation change (server-side-only checks in Java). |
| Water entry PSR | Implemented | `test_val_psr_falls.py`, `test_val_bf2.py` | Modifiers: depth 1 = −1, depth 2 = 0, depth 3+ = +1. |
| Building entry PSR | Not applicable (roof only) | `test_building_psr.py`, `test_val_downtown.py` | Java rolls `Entity.rollMovementInBuilding()` (and applies `passBuildingWall` CF / collision damage) only for steps that end *inside* a building (`checkMovementInBuilding` bit 2). With climb mode ON every sim building step ends on the roof (code 4), so there is no PSR, no entry CF damage and no collision — roof moves have success probability 1.0, as Java reports in the Downtown probes. Removed 2026-11-24 (the sim used to roll it on every roof step, which blocked all walking on hardened roofs). |
| Jump landing PSR | Implemented | `test_jump_landing_psr.py` | |
| Cliff / elevation PSR | Not planned | — | Java only triggers on explicit cliff terrain (`hasCliffTopTowards()`), not any 2-level drop. No supported board has cliff terrain. If added, gate PSR on a per-hex cliff flag. |
| Skid / rubble / ice PSR | Simplified | — | Absent (Java calls `Entity.checkRubbleMove()` etc.). Water PSR is implemented. |
| Weight-class PSR modifier | Not planned | — | TacOps optional rule. |

**Known validation limitation:** observation deltas span multiple sub-phases, so single-phase damage (the 20+ PSR trigger) can't be precisely isolated from total step damage in traces.

## Physical Attacks

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| Princess kick / punch | Implemented | `test_melee.py`, `TestPhysicalRollLog` in `test_val_combat.py` | Separate phase after firing, before heat. Kick = floor(tonnage/5), punch = ceil(tonnage/10); 1d6 hit location tables (kick→legs, punch→upper body); kick vs prone target uses the 2d6 full-body table with TAC on 2 (Java `KickAttackAction.toHit()`: prone mek height 0 → HIT_NORMAL — discovered via roll log Phase 2); per-actuator damage affects TN and damage; missed kick = attacker PSR, landed kick = target PSR. `select_best_physical()` ports Princess's decision. Elevation-based table shifts (attacker above standing target → punch table) not modeled. |
| RL melee action space | Planned | — | RL bot cannot melee; Princess can. Root Future Goal 5. |
| Charge / DFA | Planned | — | Low priority; part of root Future Goal 5. |
| Club attacks | Not planned | — | |

## Terrain & Boards

The canonical board list is `SUPPORTED_BOARDS` in `megamek_gym/sim/board.py`; config validation warns on unlisted boards and `test_val_board.py` validates all listed boards against Java. Any MegaMek `.board` file can be loaded by setting `board` in config; the `LosTable` recomputes automatically.

| Board | Source | Key Terrain | Notes |
|-------|--------|-------------|-------|
| Map Set 6/16x17 Woodland | Embedded (`Board.from_embedded()`) | Light/heavy woods, elevation 0-3 | Default. Max adj elev diff = 1 (no cliff PSR) |
| Map Set 3/16x17 Desert Mountain 2 | File-based | Rough, high elevation variation | Requires `megamek_dir` pointing to MegaMek checkout |
| Map Set 6/16x17 BattleForce 2 | File-based | Water, bridges (CF=40) | Requires `megamek_dir`. Bridge collapses under 50t+ mechs |
| Map Set 6/16x17 City (Downtown) | File-based | Buildings (light/medium/heavy), roads | Requires `megamek_dir`. Building roofs walkable where reachable (no PSR) |
| Grasslands BattleMats/32x17 Grasslands C BattleMat | File-based | Light/heavy woods, rough | Requires `megamek_dir`. 32×17 (non-default dimensions) |

**Supported terrain types** (from the `Terrain` enum and `SUPPORTED_TERRAINS` in `board.py`): Clear, Light Woods (+1 MP, +1 cover), Heavy Woods (+2 MP, +2 cover), Water (depth-dependent MP/PSR/cooling), Rough (+1 MP), Building (roof walkable where reachable, no PSR, blocks LOS, CNN channel for height), Road (clear terrain for bipedal mechs, CNN channel for awareness), Rubble (+1 MP, created when buildings collapse, CNN channel for presence). `test_val_board.py::TestSupportedTerrainTypes` validates every supported board contains only these types.

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| LOS (geometric hex-line algorithm) | Implemented | `test_val_los.py`, `sim_validation/test_los.py` | Port of Java's `IdealHex.isIntersectedBy()` cross-product test + `Coords.intervening()` neighbor walk; divided-line detection via `degree % 60 == 30`, triplet evaluation matching `losDivided()`. Building LOS blocking by height; collapsed buildings stop blocking (`LosTable` recomputed on `_terrain_generation` change). |
| Water movement / cover / cooling | Implemented | `test_val_bf2.py`, `test_val_heat.py` | Depth 1 = +1 extra MP, depth 2+ = +3; running into water prohibited (except onto a bridge deck — `MoveStep.java` `BRIDGE_ELEV == elevation` exemption); +1 to-hit partial cover for targets in depth 1+; cooling bonus (see Heat). Depth parsed from `water:N`. |
| Drowning / submerged weapons / ice | Simplified | — | Absent: no drowning when prone in deep water, no submerged weapon restrictions, no ice mechanics, no water level changes. |
| Building movement + collapse | Implemented | `test_val_downtown.py`, `test_building_psr.py` | Climb mode ON: entity always on roof (`hex_elev + bldg_elev`). Roof reachable if elev change ≤ 2 (`Mek.getMaxElevationChange()`); taller = impassable. Roof steps deal no CF damage (see Building entry PSR); buildings with CF < tonnage filtered from legal moves (`RLBotClient.willBuildingCollapse()`). Collapse at CF=0 converts hex to rubble and rebuilds cost/LOS tables. |
| Building exit-direction checks / hangar-fortress variants | Simplified | — | Each hex treated independently; only light/medium/heavy/hardened types. Building cover modifier for firing also absent (see Combat). |
| Bridge movement + collapse | Implemented | `test_val_bf2.py` | Parsed from `bridge:LEVEL:EXITS` + `bridge_cf` + `bridge_elev`. Climb mode ON: a mech entering a bridge hex ends on the deck from ANY direction (never wades below); exit-matching entries additionally get the pavement-step discount (no water/terrain MP cost), non-exit entries pay terrain cost to deck elevation. On the deck: no water run prohibition, no water-entry PSR (walk, run, and jump landings). Pathfinder and jump enumeration block bridges that would collapse (tonnage + 10 > CF, matching `willBuildingCollapse` — bridges are `Building` objects in Java); collapse in `_resolve_movement_psrs()` drops unit into base terrain with fall damage. BF2 bridge (CF=40) always blocked for 50t+ mechs. |
| Under-bridge movement / bridge weapon damage / multi-unit weight | Simplified | — | Absent: no walking under bridges (clearance), no bridge damage from weapons, no weight accumulation across units, no repair. |
| Road / pavement | Simplified | — | Roads are mechanically identical to clear terrain for bipedal mechs (Java's +1 MP road bonus is vehicles-only; sim has no vehicles). Pavement (Java terrain ID 12) not separately parsed — both map to `Terrain.ROAD`. Road-exit pavement steps (`Compute.canMoveOnPavement`: skip terrain MP cost + water run prohibition when moving between exit-connected paved-road hexes) are modeled only for bridge entry; no supported board stacks roads on woods/water/rough, so the road-to-road case is a no-op everywhere. |
| Rubble entry PSR | Simplified | — | Absent (see PSR & Falls). Rubble is +1 MP. |
| Fire / smoke | Not planned | — | Disabled on the Java side too (`tacops_start_fire`, `woods_burn_down` off); empirically negligible (~1 ignition per 70 rounds). |

## Units & Equipment

The canonical list is `SUPPORTED_UNITS` in `megamek_gym/sim/unit.py`, derived from `UNIT_TEMPLATES`. Component type constants (`SUPPORTED_WEAPON_TYPES`, `SUPPORTED_AMMO_TYPES`, `SUPPORTED_EQUIPMENT_TYPES`, `SUPPORTED_QUIRKS`) are also derived from templates and validated by `test_val_unit_state.py::TestSupportedUnitComponents`. Config validation warns if a sim-backend unit is not in the list. The sim has weapon-specific code paths, so unlisted component types will silently malfunction.

Six mechs are defined in `unit.py::UNIT_TEMPLATES`. All have gunnery 4 / piloting 5. BV is MegaMek's base Battle Value (undamaged, no C3, 4/5 pilot) from `Entity.calculateBattleValue(true, true)`; use it to keep matchups balanced when writing configs (`MegaMekConfig` warns when one side's total BV exceeds the other's by more than `max_bv_ratio`, default 1.5). `UNIT_BV` in `unit.py` exposes the name → BV map.

| Unit | Tons | BV | Walk/Run/Jump | HS | Weapons | Notes |
|------|------|----|---------------|-----|---------|-------|
| Trebuchet TBT-5S | 50 | 984 | 5/8/— | 18 | 3× ML, 2× SRM-6 | Default training unit |
| Preta C-PRT-O Invictus | 45 | 1067 | 6/9/— | 11 double (capacity 22) | Snub-Nose PPC, Light PPC | Small cockpit (+1 piloting), AMS, no RA lower arm |
| Hunchback HBK-4G | 50 | 1041 | 4/6/— | 13 | AC/20, 2× ML, SL | 4 leg heat sinks |
| Locust LCT-1V | 20 | 432 | 8/12/— | 10 | ML, 2× MG | No arms quirk |
| Jenner JR7-D | 35 | 875 | 7/11/5 | 10 | 4× ML, SRM-4 | Jump-capable, no arms quirk |
| UrbanMech UM-R60 | 30 | 504 | 2/3/2 | 11 | AC/10, SL | No lower-arm / hand actuators (arms flip in Java); crippled once the AC/10 bin is dry |

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| Battle Value | Implemented | `test_val_unit_state.py::TestUnitTemplate`, `TestBattleValue` | `UnitTemplate.bv` is a static per-template constant (not recomputed as the unit takes damage). Java registers base BV at load time (`RLGameRunner.addUnit` → `ObservationBuilder.registerBaseBV`) and emits it as the per-unit `bv` observation field; the template value must match exactly. |
| Quirks | Inert (as in Java) | `test_val_unit_state.py`, `test_val_ammo.py` (`test_no_low_profile_modifier`) | The `quirks` tuple lists what the unit file carries (`ext_twist`, `low_profile`, `no_arms`), but the Java game leaves the StratOps quirks option off, so no quirk has a mechanical effect. Until 2026-11-24 the sim added +1 to hit an UrbanMech for `low_profile` (Java never does: not with the option off, and with it on the quirk is a glancing-blow rule). `max_torso_twist=2` on the UrbanMech now stands for arm flipping (Combat / Firing), not for `ext_twist`. |
| Starting facing | Implemented | `test_val_unit_state.py` | Computed toward opponent via `hex_bearing`, matching Java's `Coords.direction()`. |
| Aerospace / vehicles / infantry | Not planned | — | Mechs only. |
| Agent deployment choice | Not planned | — | Deployment is config-driven (`rl_fixed_coords`, zones, `randomize_start`, `swap_start_sides`); the agent does not choose. |

## Princess AI Fidelity

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| `rankPath` utility formula | Implemented | `sim_validation/test_princess_behavior.py` | `utility = -fallMod + braveryMod - aggressionMod - herdingMod - facingMod` with Java default behavior weights. Herding in 1v1 = distance to own current position (self-herding). |
| Multi-unit coordination | Implemented | `test_princess_multi.py` | Move ordering by `distance_to_enemy / max_speed` (`Princess.calculateMoveIndex()`); friends-center excludes the moving unit (`calcAllyCenter()`, `None` in 1v1); friendly stacking prevention. |
| Moved / unmoved enemy evaluation | Implemented | `sim_validation/test_princess_behavior.py` | `evaluateMovedEnemy` (terrain LOS, actual positions, 0.42 discount, kick if adjacent) and `evaluateUnmovedEnemy` (forward-arc check, `max(1, dist − run_mp)` range approximation, 0.25 discount, flank kick if reachable). |
| Quick damage estimate | Implemented | `sim_validation/test_princess_behavior.py` | `maxDamageAtRange × 0.42`; cluster weapons contribute rackSize (not effective damage); ignores firing arcs — all matching Java's quick-estimate mode. |
| Crowding tolerance | Simplified | — | Anti-bunching penalty absent; only matters with 5+ units. |
| Self-preservation / movement modifiers | Simplified | — | Absent; movement modifier is usually 0 in Java too (enemies visible). |
| Forced withdrawal / honor | **Not implemented** | Java side pinned by `test_val_ammo.py` (`test_java_princess_withdraws`); sim gap marked by a strict xfail in `test_ammo_rules.py` (`TestForcedWithdrawalGap`) | Java's Princess runs `DEFAULT_BEHAVIOR` with forced withdrawal on: once her unit is crippled (`Mek.isCrippled()`) she stops attacking unless fired on, walks to the nearest board edge and leaves, and the game ends as a WIN for the other side; she also ignores a crippled enemy until it attacks her (`HonorUtil`). The sim's Princess fights to the death. Opponent crippled ≥ 1 round before the sim game ended in 34–75 % of 200 greedy games per checkpoint; the sim result was not a win in 3.5–4 % of all games for the Trebuchet / Hunchback and 12.5–24 % for the UrbanMech (an empty AC/10 bin alone cripples it). Open decision: model it in the sim, or turn it off in `RLGameRunner` (`docs/experiments/2026-11-24-empty-bin-crossval.md`). |

Heat-constrained weapon selection for Princess is tracked under [Combat / Firing](#combat--firing).

## Validation Infrastructure

| Feature | Status | Validation | Notes |
|---------|--------|------------|-------|
| Roll log Phase 1: weapon attack rolls | Implemented (hits only) | `sim_validation/test_roll_log.py`, `TestRollLog` in `test_val_combat.py` | `WeaponHandler`/`MissileWeaponHandler` instrumented; captures TN, 2d6 roll, damage, cluster hits for all weapon types. The `WeaponHandler` hook sits after the early return for an ordinary miss, so misses are not recorded (0 of 46 records in the 2026-11-24 traces were misses while 43 AC/10 rounds were spent): count shots from the ammo bins, not from this log. |
| `inject_state` ammo + `crippled` field | Implemented | `test_val_ammo.py` | `"ammo": [shots per bin]` (`Entity.getAmmo()` order, −1 = leave) sets bins for an RL-owned unit through its client and for a Princess-owned unit through a server-side hook (`RLBotClient.setServerAmmoInjector`; the server ignores a client's update for an enemy unit). Each unit in the observation carries `crippled` (`Entity.isCrippled()`). |
| Roll log: hit location rolls | Implemented | `sim_validation/test_roll_log.py`, `TestRollLog` in `test_val_combat.py` | `Mek.innerRollHitLocation()` wrapper records (table, side, roll, location, rear) for every roll — weapon fire, physicals, fall damage. Exact cross-check against sim `HIT_TABLE_*` lookups. Edge rerolls would emit one record per inner roll (RL crews have no Edge). |
| Roll log: critical hit rolls | Implemented | `sim_validation/test_roll_log.py`, `TestRollLog` in `test_val_combat.py` | `TWGameManager.criticalEntity()` records modified crit roll, num crits, applied slot names; limb/head blow-off marked `<LOC>_blown_off`. Validates roll→count mapping (≤7→0, 8-9→1, 10-11→2, 12→3/blow-off). |
| Roll log: PSR rolls | Implemented | `sim_validation/test_roll_log.py`, `TestPsrRollLog` in `test_val_psr_falls.py` | `doSkillCheckInPlace`, `doSkillCheckWhileMoving`, `resolvePilotingRolls` record (trigger, TN, roll, passed); auto-fails carry roll=-1; `doEntityFall` attaches post-fall facing. Gravity/skid checks not instrumented (inactive in RL configs). |
| Roll log: heat shutdown/startup/ammo rolls | Implemented | `sim_validation/test_roll_log.py`, `TestHeatRollLog` in `test_val_heat.py` | `HeatResolver.resolveHeat()` records one entry per Mek per heat phase; TN=-1 marks automatic outcomes. TNs exact-recomputed from the record's heat via the sim formulas. |
| Roll log: initiative rolls | Implemented | `sim_validation/test_roll_log.py`, `TestRollLog` in `test_val_combat.py` | `TWGameManager.rollInitiative()` records (playerId, roll) pairs after the team loop; tie rerolls append extra pairs. |
| Roll log: physical attack rolls | Implemented | `sim_validation/test_roll_log.py`, `TestPhysicalRollLog` in `test_val_combat.py` | `resolvePunchAttack`/`resolveKickAttack` record (type, TN, roll, hit, location, damage); misses pair with the missed-kick PSR. `melee_trace` fixture (adjacent start, Princess weapons destroyed) guarantees physicals. |
| Scripted RNG (dual-engine roll injection) | Implemented | used across `sim_validation/` deterministic tests | `ScriptedRng.java` + `RawReplayRng` consume identical `[maxValue, result]` sequences; maxValue assertion catches misalignment. |
| Scripted RNG crit-slot alignment | Simplified | — | Python uses `rng.choice(equipment_list)` while Java uses `randomInt(numCritSlots)` over a numbered slot table — maxValue mismatch at the first crit roll. Until Python ports the slot table, scripted sequences must avoid crits or stop before crit resolution. See Planned Improvements. |
| Per-phase snapshots (`Game.round_log`) | Implemented | `test_phase_snapshots.py` | `post_movement` / `post_firing` / `post_physical` / `post_heat` unit-state snapshots per round. |
| Pre-filter move metadata + `format_mismatch_diagnostic()` | Implemented | used by `test_val_downtown.py` | Java reports all moves pre-filter with `filter_status` / `illegal_reason` / `psr_probability` for rich mismatch diagnostics. |

## Planned Improvements

In priority order (sim-scope items; rows above carry per-feature detail):

1. **RL firing control** — weapon selection, target choice, torso twist as agent actions (sim subset of root Future Goal 4; `firing_mode="agent_target"` is the first step).
2. **RL melee action space + charge/DFA** — let the agent kick/punch when adjacent; implement charge and DFA (root Future Goal 5).
3. **Path-choice action dimension** — expose multiple paths per (hex, facing) so the agent can trade MP/TMM/fall risk (root Future Goal 1).
4. **Sprint training integration** — mechanics are implemented (`allow_sprint`); enable and evaluate in training (root Future Goal 3).
5. **Crit-slot table for scripted RNG** — port Java's numbered crit slot table so scripted sequences survive crit resolution.

Project-wide RL goals (self-play, deployment variety, CNN architecture work) are tracked in the root `CLAUDE.md` "Future Goals" section.
