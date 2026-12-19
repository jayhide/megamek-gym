# Python MegaMek Simulator

Pure-Python reimplementation of the MegaMek game engine for RL training. Replaces the Java bridge (JVM + TCP/JSON) with a direct Gymnasium env, eliminating all IPC overhead.

> **Sim status tracking**: [docs/sim-status.md](../../docs/sim-status.md) is the single source of truth for sim-harness feature status (implemented / simplified / planned / not planned, with validation coverage). When you implement, simplify, descope, or plan a sim feature — or add/extend its validation coverage — update the relevant row there in the same commit.

## Scope

Implements the subset of BattleTech rules exercised during RL training:
- **Matches**: 1v1 and 1vN (up to 4 opponents) on 16×17 hex boards
- **Units**: 6 mechs (20-50 tons) with full armor/weapons/ammo/crit tracking (see [docs/sim-status.md](../../docs/sim-status.md#units--equipment))
- **Boards**: 1 embedded (Woodland) + any MegaMek `.board` file (see [docs/sim-status.md](../../docs/sim-status.md#terrain--boards))
- **Movement**: Walk, run, jump (terrain-ignoring, max(3, distance) heat, +3 to-hit), sprint (TacOps optional)
- **Combat**: Weapon firing with 12+ to-hit modifiers, hit location tables, damage cascade, cluster weapons (SRM/LRM), variable-damage weapons, AMS
- **Critical hits**: Engine, gyro, actuator, sensor, heat sink, ammo explosion, cockpit (an ammo explosion removes a unit without CASE: Java's pilot auto-ejects; the Preta, with CASE, loses the location and plays on. The explosion's damage goes through `firing.apply_damage(.., ammo_explosion=True)`: armor skipped, a crit roll per location whose structure it hits, inward unless CASE holds it. A crit marks one slot: the other slots of a destroyed multi-slot item stay hittable, `Unit.spent_slots`. The pool of hittable slots is `firing.critical_pool`, cross-validated per unit and location, pristine and step by step on damaged units. A roll on a location with no slot left — hit in earlier phases, or never there: the Locust's side torsos — puts its hits in the next location inward, `firing.critical_transfer_location`)
- **Heat**: Generation, dissipation, water cooling, shutdown/startup, ammo cook-off
- **PSR/falls**: Elevation changes, damage-induced, gyro/hip/leg crits, mid-movement resolution; a prone unit rolls piloting to stand (2 MP and 1 heat an attempt, retries while MP remains); falls follow Java's `doEntityFall` (direction die → facing and hit table, damage rounded half up, 5-point groups)
- **Leg loss**: a unit with one or both legs destroyed stays in the game, as in Java (no leg game end since 2026-11-25): one leg = walk 1 / run 1, stand up for 1 MP at piloting + 5; both legs = no MP, every piloting roll an automatic failure (`Unit.base_piloting_target`, `Unit.destroyed_leg_piloting_modifier`; `tests/test_val_leg_loss.py`)
- **Opponent AI**: Princess AI (her own candidate paths, scoring-based move selection + heat-constrained weapon selection)
- **Physical attacks**: Kick and punch for Princess AI opponents; the RL unit attacks only when asked (`rl_physical: princess`, a baseline arm, or a caller's `Game.rl_physical_policy` hook; `Game.rl_physical_phase` lists its options; default: never, as the Java bridge). Separate phase after firing, before heat. Kick damage = floor(tonnage/5), punch = ceil(tonnage/10). Missed kicks force attacker PSR; successful kicks force target PSR. Per-actuator damage tracking for TN modifiers and damage reduction.

Authoritative feature status, simplifications, and planned work: see [docs/sim-status.md](../../docs/sim-status.md).

## Architecture

```
MegaMekSimEnv (gymnasium.Env)
  └── Game (game loop: initiative → movement → firing → physical → heat → end)
        ├── Board (hex grid from .board files or embedded data; terrain, elevation)
        ├── Unit × 2 (state: armor, weapons, heat, position)
        ├── Movement (BFS move enumeration, PSR filtering)
        ├── LosTable (precomputed LOS + terrain modifier + partial cover for all 272×272 hex pairs)
        ├── Firing (to-hit calc, hit location, damage, crits)
        ├── Melee (kick/punch to-hit, damage, hit location, Princess selection)
        ├── Heat (generation, dissipation, shutdown/explosion)
        └── Princess (heuristic opponent: score_move → select best)
```

## Module Reference

| Module | Purpose |
|--------|---------|
| `board.py` | Hex grid loaded from `.board` files via `Board.from_file()` or embedded data via `Board.from_embedded()`. Odd-column offset coords. Woodland embedded as default `BOARD` singleton. Terrain types: Clear, Light/Heavy Woods, Water (passable, depth-dependent MP cost), Rough (+1 MP), Building (roof walkable where reachable, LOS blocking), Road (clear terrain for bipedal mechs). Water depth parsed from board files (`water:N`), stored in `HexData.depth` and `Board._depth[x][y]`. Water movement costs: depth 1 = +1 MP extra, depth 2+ = +3 MP extra. Running into water is prohibited. **Bridge terrain**: parsed from board files (`bridge:LEVEL:EXITS;bridge_cf:CF;bridge_elev:ELEV`), stored in `HexData` fields and `Board._bridge_cf/elev/exits` arrays. Climb mode ON (Java default for Meks): a mech entering a bridge hex ends on the deck from ANY direction — exit-matching entries are pavement steps (clear terrain cost, no water cost), non-exit entries pay the underlying terrain cost to deck elevation. On the deck there is no water run prohibition and no water-entry PSR (`Board.on_bridge_deck()`). `Board.collapse_bridge(x, y)` removes bridge data and rebuilds local cost tables. **Building terrain**: parsed from board files (`bldg_elev:H;building:TYPE:EXITS;bldg_cf:CF`), stored in `HexData` fields and `Board._bldg_cf/elev/type/exits` arrays. Building elevation uses climb mode ON (Java default for Meks): entity always on building roof. Short buildings (roof reachable, elev change ≤ 2) are passable with elevation change cost. Tall buildings (roof unreachable, elev change > 2) are impassable. No building type MP surcharge applies (that's climb-mode-OFF behavior). Roof steps roll no PSR and deal no CF or collision damage — Java applies `rollMovementInBuilding` / `passBuildingWall` only to steps that end inside a building (`Entity.checkMovementInBuilding` bit 2), which never happens with climb mode ON. Buildings with CF < unit tonnage are filtered from legal moves (collapse prevention). `Board.damage_building(x, y, dmg)` reduces CF and triggers `collapse_building()` if CF reaches 0 (removes building, sets terrain to RUBBLE with +1 MP cost, rebuilds cost tables, increments `_terrain_generation`). Block LOS based on building height (`hex_elev + bldg_elev`); collapsed buildings (now rubble) no longer block LOS — when `_terrain_generation` changes the game switches to a `LazyLosTable` (pairs computed on first read, against a snapshot of that generation's terrain). CNN channel 5 encodes building height; CNN channel 29 encodes rubble presence. **Precomputed hex tables**: `Board._dist_table` and `Board._bearing_table` precompute hex distance and bearing for all 73,984 hex pairs at board init (~50ms one-time), enabling O(1) lookups via `Board.hex_distance(x1,y1,x2,y2)` and `Board.hex_bearing(x1,y1,x2,y2)`. Used by Princess scoring and observation flattening for ~2.4x throughput improvement. **Board isolation**: `Board.snapshot()` creates a mutable copy sharing only immutable data (`neighbor_table`, `_hexes`, `_dist_table`, `_bearing_table`) — `Game.reset()` snapshots the pristine board each game so collapses don't leak between parallel games. Simplification vs Java: no PSR on rubble entry (Java calls `Entity.checkRubbleMove()`). **Road terrain**: parsed from `road:LEVEL:EXITS`, mapped to `Terrain.ROAD`. Zero mechanical impact for bipedal mechs (same as clear). CNN channel 6 encodes road presence. **Building state (B2)**: besides the current CF, the phase CF (`_bldg_phase_cf`, `begin_phase` at the start of the movement phase), the basement type per hex (`_bldg_basement`, `BASEMENT_*` = Java `BasementType` ordinals, UNKNOWN until rolled) and whether it collapsed, Java's buildings (`_bldg_group`, `_building_groups`: the exit-connected groups, Java's building ids on Downtown) with their collapsed-hex counts (the "more than half collapsed" rule); `damage_building(..., collapse=False)` takes CF only. |
| `unit.py` | `UnitTemplate` (static data) + `Unit` (mutable game state). TBT-5S hardcoded. Hit location tables, cluster hit table, damage transfer map. `WeaponData.slots` for crit weighting. Per-location `heat_sink_slots`, `jump_jet_locations` from MTF data. `has_hand` for crit absorbers. |
| `elevation.py` | Where a unit is in its hex. `Unit.elevation` is Java's `Entity.getElevation()` (above the hex level: 0 on the ground, −depth on the bottom of water, the building height on a roof, the bridge elevation on a deck), stored with the hex it was set for (`Unit.elevation_at`) by `Unit.place(x, y, elevation)`. `hex_elevation(board, x, y)`: where a move puts a mek in a hex (deck, else the hex's own `bldg_elev` roof, else the bottom) — for hypothetical positions; `place` / `settle` / `settle_hex` seat a unit there (every position setter of the game calls them, and the code that collapses a hex re-seats its occupants); `unit_elevation(unit, board)` is **the** accessor (the stored value while the unit is on that hex, else the hex's: a unit whose `x` / `y` were assigned directly, a `reply._ghost` elsewhere); `base_level` (hex level + elevation). Line of sight and fire draw a mek at its own elevation (`firing.unit_top`, since buildings step B4; the former `legacy_los_height`, the hex surface + 1 on a building hex, is removed). Since B2 (2026-12-01) a skid, a displacement or a basement collapse seats a unit inside a building or in its basement, and a unit keeps its elevation through stays, turns, getting up and falls in place; `in_building` (Java `Compute.isInBuilding`) and `calc_elevation` (Java `Entity.calcElevation`, ground meks) live here. `MEGAMEK_CHECK_ELEVATION=stale|hex` (read at import) makes the accessor raise on a position set without `place` / on a stored value the hex does not imply, a unit inside a building excepted. Readers switched, readers left on a hex reading, and the agreement with Java per state class: `docs/experiments/2026-11-29-unit-elevation-state.md`, `tests/test_unit_elevation.py`. |
| `inside.py` | Java's step search with per-step elevations: the RL list on a board with buildings for every start (street, roof, inside; T-741), Princess's paths from inside (buildings step B3): `search` — Java's `LongestPathFinder` pass in Java's queue order with each step compiled from the unit's own elevation (`step`: `calc_elevation`, the floor as destination altitude of a building hex while the own elevation is 0, the up / down limit, the climb check as a path illegality, MP with the building type surcharge, the building roll by type and distance and the backward elevation-change roll in the success probability, `Compute.isEnemyIn` with the step's elevation); `rl_moves` (the RL list: forward and backward passes to run MP, prone from GET_UP, `addWalkAndRunPaths` with illegal paths competing; the sprint tier `sprint_paths` as `addSprintPaths`); a search's board-side steps are cached per board state (`_step_memo`, keyed by everything `step` reads; `_hex_step`); `search` and `best_paths` / `sprint_paths` run the compiled pathfinder's twins (`step_search`, `choose_paths`, T-772) when it is loaded and no mirror is replaced, the Python bodies otherwise (`tests/test_step_search_compiled.py`, `-m exhaustive` `test_step_search_exhaustive.py`); and `princess_moves` (`PathEnumerator`: backward to walk MP, prone from the empty prone path); `jump_search` / `jump_moves` (Java's `ShortestPathFinder` for jumps from inside: `performIllegalCheck`'s building test, the same-building rule, illegal steps under the ground limit); `end_stacking_ok`; `path_elevations` (a path's step elevations, for execution of moves that do not carry them); `judge_steps` / `possible_steps` (where Java's compile makes a path's step MOVE_ILLEGAL -- `isMovementPossible` with `Compute.isEnemyIn`, or `compileIllegal`'s climb check: Princess's long-range paths from inside are clipped there, `princess_longrange.judged_from_inside`, and her decorations through a refused step left out). Used by `movement.enumerate_moves` and `princess_paths._inside_paths`; execution in `game_movement._inside_move_steps` (inside starts) and `_resolve_movement_psrs` with *events* (a street / roof start's move carrying `elevations`: basement roll, wall pass, roof collapse check, the backward elevation-change roll per step) (a step of MOVE_ILLEGAL type ends the move before it, as Java's `processSteps`; recorded as `refused_step`, a guard the parity gate fails as REFUSED). Test: `tests/test_buildings_inside.py` (`TestInsideProbes`, `TestInsideDecisions`, `TestInsideSeededErrors`, `TestMovesThroughBuildings`). |
| `movement.py` | Move enumeration (default: deque-relaxation port of Java's `LongestPathFinder`; also has BFS). Tracks walk vs run paths, PSR probability filtering (< 0.3 = rejected). Pre-computed neighbor table. `_facing_bfs_deque` runs the optional compiled form of its search (`_pathfind.c`, module `_megamek_pathfind`, `tools/build_pathfind.py`) when it is built from the sources beside it (fingerprint of `_pathfind.c`, `movement.py`, `board.py` and `inside.py`, `pathfind_source.py`: any edit to those files makes a build stale until rebuilt), its Python body otherwise (and for any input the C form does not reproduce): **a change to the search goes into both** (`tests/test_pathfind_ext.py` compares them; `tools/validation/game_hash.py check` pins whole games). The same module holds the landing-hex loop of `_enumerate_jump_moves` (`enumerate_jump_moves`) and `_build_moves_deque` (`build_moves`), under the same rule: the Python loop stays, runs for any input the C form declines or when a mirrored helper is replaced (`terrain_psr_modifier`, `water_psr_modifier`, `Board.hex_distance` / `on_bridge_deck`, `_emit_walk_run`), and a change goes into both (`tests/test_pathfind_moves.py`). |
| `los.py` | Geometric hex-line LOS algorithm ported from Java's `IdealHex`/`Coords.intervening()`. `LosTable` precomputes LOS, terrain modifier, and partial cover for all pairs once (~2.3s), cached across resets and shared by every `Game` on the same pristine `Board` object within a process (`game._PRISTINE_LOS_CACHE`; built on the pristine board itself). The build is cached by board content (`los.cached_table_arrays`): an in-process memo plus files under `MEGAMEK_LOS_CACHE_DIR` (default `~/.cache/megamek-gym/los`, `off` disables), keyed by a digest of every keyed `Board` field and the source of `los.py` / `board.py` / `elevation.py`, written atomically under a lock (bounded wait) so concurrent workers build a board once, boards under 144 hexes in memory only, arrays as tuples (shared, never writable); any I/O failure builds as before; `LosTable(board, cache=False)` is the reference build (`tests/test_los_cache.py`). After a terrain change (collapse) `Game.los_table` hands out a `LazyLosTable`: each pair computed on first read with the eager build's per-pair functions, against a private `Board.snapshot()` of that generation (so clones sharing it read the terrain it was made for), instead of an 8–15 s rebuild per collapse on Downtown; `los_flat()` fills it whole for `reach.py` (`tests/test_lazy_los.py`). |
| `firing.py` | `compute_to_hit()` (gunnery + range + movement + TMM + terrain + partial cover + heat modifiers), `roll_hit_location()` (front/left/right/rear tables), `apply_damage()` (armor → internal → transfer → crits). Reuses `in_firing_arc_with_twist()` from `reward.py`. |
| `melee.py` | Physical attack resolution: `can_kick()`/`can_punch()` eligibility, `compute_kick_tn()`/`compute_punch_tn()` to-hit, `kick_damage()`/`punch_damage()`, `select_best_physical()` (Princess AI decision), `resolve_physical_attack()`. Hit location tables use 1d6 (kick→legs, punch→upper body). Reuses `apply_damage()` from `firing.py`. |
| `breach.py` | Hull breach (Java `doSetLocationsExposure` / `breachCheck` / `breachLocation`): `set_locations_exposure` (a unit's location statuses for the water it is in, `Unit.loc_status`, with the no-dice breach of a wet location without armor; called at deployment, per movement step, at the end of every move and in a fall), `breach_check` (the 2d6 / 10+ roll after damage to a wet location, `firing.apply_damage`), `breach_location` (the consequences: mounts read through `Unit.weapon_breached` / `bin_breached` / `loc_breached`, critical-slot flags set, still-hittable slots as `breached:` labels in `Unit.spent_slots`, leg actuator piloting rolls, engine hits, arm with its side torso, center torso / head destroy the unit). `docs/sim-status.md` "Hull breach" |
| `crew.py` | Pilot damage and consciousness (Java `damageCrew` / `resolveCrewDamage` / `resolveCrewWakeUp`): `damage_crew` (hits, a consciousness roll per new hit at 3 / 5 / 7 / 10 / 11, death at 6), the roll to avoid pilot damage after a fall, the ammo explosion's automatic ejection roll, heat with a life-support hit, suffocation, the end-phase wake-up roll. `Unit.immobile` = shut down or unconscious. Status and Java lines: docs/sim-status.md "Pilot damage / consciousness". |
| `heat.py` | Walking = +1 heat, running = +2 heat, weapon heat per weapon, engine damage = +5 heat per engine hit per turn while the engine is running (none while shut down, matching `Mek.getEngineCritHeat()`). Dissipate = min(heat, capacity + water_bonus), where capacity = working sinks × `UnitTemplate.heat_sink_capacity` (`Unit.heat_capacity`; 2 per double sink — the Preta's 11 double sinks sink 22). Water cooling bonus: depth 2+ or prone in water = min(6, capacity); standing in depth 1 = min(6, leg_heat_sinks × per-sink capacity). No water bonus on a bridge deck (Java: elevation ≥ 0). +1 heat per stand-up attempt (`Unit.standup_attempts`). Shutdown check at 14+ heat (TNs match Java's `HeatResolver`: 14→4, 18→6, 22→8, 26→10, 30→12). Ammo explosion at 19+ (roll < tn: 19→4, 23→6, 28→8, matching Java's convention). |
| `princess.py` | Ports Java's `BasicPathRanker.rankPath()` formula for 1v1: `utility = -fallMod + braveryMod - aggressionMod + closeRangeIncentive - herdingMod - facingMod`, applied to her own candidate paths (`princess_paths.py`); the closing incentive and its square-up facing are upstream's (`close_range_incentive`, T-214). Uses Java's default behavior weights and quick damage estimate (maxDmgAtRange × 0.42). Herding: the anchor is her friendly heat map's hot spot (`Game.princess_anchor`, `princess_heatmap.py`). Moves are ordered as upstream Java's `RankedPath.compareTo`: rank, then hexes moved, then expected damage, then the path ranked first (the creation counter): of fully tied paths the first of her list wins, and her list comes in Java's order (`princess_paths`, jump lists through `java_jump_order`; T-335). A sprint path's own damage is scored like any path's (Java's estimate does not read the movement type; the former zero removed 2026-12-07). |
| `princess_longrange.py` | Princess's `MoveToContact` switch and long-range paths (Java `PathRanker.rankPaths` / `validatePaths`, `Princess.getMovePathsAndSetNecessaryTargets`, `PathEnumerator.updateLongRangePaths`, `DestructionAwareDestinationPathfinder`, `PathDecorator`, `BoardClusterTracker`). `ranked_list(...)` returns the list she picks from (`Choice`: paths, order keys, behaviour): her valid unit paths, or — none valid, or none with expected damage while she has damage at range 1 — the long-range list: per long-range path (`find_path`: A* to the enemy's hex and ring, or under MoveToContact to her enemy heat map's hot spots / the far edge (`contact_destinations`, built at first use: `first_use_paths`), past her MP, buildings costed as leveling; ground and jump) the path clipped to its legal steps, its decorations (`decorate` / `decorate_jump`) and the similar unit paths. Called by `Game._opponent_moves` and `reply.predict_replies`; no per-game state, no dice. In a list ranked unvalidated a path cut to its legal steps carries `"clipped_from"`: `princess.score_move_parts` reads the path as listed for the unmoved-enemy estimate and the aggression distance, as Java does (BasicPathRanker.java:891, :974). Not ported: the leveling target (Java's Princess shoots the building and ranks her unit paths when it is in sight); decorations at buildings / the bridge share the unit-path search's gaps. Pinned per decision in `tests/test_princess_longrange.py`; docs/sim-status.md "Princess AI Fidelity". **TacOps sprinting (2026-12-07):** with `allow_sprint` (`sprint=` on `find_path`, `long_range_list`, `ranked_list`, `RoundPaths`) a ground step within sprint MP is legal (`legal_mp`; Java MoveStep.java:2165-2186), so the search's leveling costs, the clipped path and the decorations run to sprint MP as `is_sprint` moves with the sprint's +2 in their rolls; pinned on real-Princess games with the option on (`tests/test_princess_sprint.py`). |
| `princess_paths.py` | The paths Princess ranks: Java's own enumeration (`PathEnumerator`), not the RL legal-move list. `candidate_paths(unit, board, enemy, enemy_was)`: the last path of each pathfinder node of a forward pass (run MP) and a backward pass (walk MP), jump paths (in Java's order: `java_jump_order`, the `ShortestPathFinder` queue and `HashMap` order; T-381 on steep relief), a prone unit's stay / turns lying down (`"prone": True` moves: played without a get-up roll), as move dicts of `enumerate_moves`' shape; `validate_paths` (`PathRanker.validatePaths`: weapon-range rule, collapse, fall tolerance 0.75 on Java's success probability — running with a damaged gyro / hip included, cached by end state); `RoundPaths` (after an enemy move her paths are found again only if its new hex is one of her end hexes, else kept as found around the hex it left; the reply oracle asks it per RL destination); `max_weapon_range`. `validate_paths`' collapse rule is Java's for her paths (`will_building_collapse`: every step's hex, her weight + 10 plus every other unit in the building, upstream's `getMassOfAllInBuilding(..., entity)`; the RL list keeps `movement._will_building_collapse`, which counts the mover as `RLBotClient` does); a run onto a bridge deck off its exits is illegal as in the RL list, and a path over a bridge that carries her starts with `CLIMB_MODE_ON` (`_mark_bridge_climbs`). `Game._opponent_moves` returns the list she ranks last (`princess_longrange.ranked_list`: the validated list, or her long-range list when none passes or she switches to `MoveToContact`); a tool that scripts the opponent sets `game.opponent_move_source = "legal"` (`Game._opponent_legal_moves`, the RL-bridge list; an attribute, so `Game.clone` keeps it on the clone). Pinned per decision on the real Princess's lists (`tests/test_princess_candidates.py`); exact on boards without buildings; her `MoveToContact` switch is `princess_longrange.py` (docs/sim-status.md). With `allow_sprint` (`sprint=`) the searches stay at run MP as Java's; only a prone unit's turns lying down past run MP are sprints (`_prone_paths`: a mek on one leg, walk 1 / run 1 / sprint 2). |
| `princess_heatmap.py` | Princess's heat maps: `EnemyHeatMap` (the RL unit at each end phase, `Game._princess_end_phase`; its hot spots are her MoveToContact destinations, `Game.princess_hot_spots`) and the friendly heat map, her herding anchor (Java `HeatMap` as `Princess.initFriendlyHeatMap` sets it up): `FriendlyHeatMap` (activity map as `JavaCoordsMap`, Java's `HashMap` iteration order; `record_move` from `Game._record_princess_move`, `end_phase` from `Game._princess_end_phase`, `hot_spot` = `getHotSpot(her hex, true)`), `move_weight` (`max(BV − 100 × max(jump, walk), 1)`). On `Game` as `princess_heatmap` (reset per game, copied by `clone`). Pinned per decision and through whole games on the real Princess (`tests/test_princess_herding.py`). |
| `princess_morale.py` | Princess's morale check at movement start (`MoraleUtil.checkMorale`: damage level, BV ratio, 2d6 on `Game.rng`), which decides the BV her heat map weighs a move with (`Game.princess_round_bv`; a broken unit's: the initial BV). Check and heat map run only while Princess moves the opponent (`Game.princess_controls_opponents`; not for a scripted `opponent_move_source = "legal"` opponent). |
| `battle_value.py` | `current_bv`: a unit's current Battle Value as Java's `MekBVCalculator` computes it (armor, structure, AMS, explosive ammo, heat-sorted weapons, ammo, speed factor, cockpit); the pristine value is `UnitTemplate.bv` for every unit. Mounts count by Java's `isDestroyed()` (`Unit.weapon_mount_destroyed` / `equipment_mount_destroyed`: a blown-off limb's mounts are missing, not destroyed, unless a critical hit got them first); jump MP is `Unit.jump_mp` wherever the unit stands (Java's `BV_CALCULATION` ignores submerged jets, `MPCalculationSetting.java:112-123, 138`; a 2026-11-26 review fix that deducted them was reverted 2026-11-27). |
| `princess_area.py` | Princess's picture of an enemy that has not moved yet (Java `BasicPathRanker.evaluateUnmovedEnemy`): `ConvexBoardArea` / `HexLine` (line-for-line ports of `geometry/ConvexBoardArea.java` / `HexLine.java`, Java's integer arithmetic), `closest_range` (range from her end hex to the area's closest point; 0 inside it) and `in_my_los` (the whole area between the hex lines through the hex behind her end hex), `java_distance` / `translated` (`Coords`). The area's points are the RL unit's potential end hexes (`Game._princess_context`: `princess_paths.candidate_paths` on the RL unit). Pinned per path on the real Princess (`tests/test_princess_unmoved.py`). |
| `princess_physical.py` | Princess's physical-attack terms of the path score, ported from upstream `BasicPathRanker` on FireControl's guessed physical to-hit (T-213): her best of right kick / both punches / club at P × damage (moved enemy, within one hex; the target is Java's dummy immobile state), the enemy's same attacks against her priced with crits, pilot hits and kill odds and the enemy's flank kick when it has not moved (`ceil(weight / 5) × 0.25` if a hex behind / beside her end with a matching facing is among its legal end positions). `physical_context` holds the decision's constants (incl. the woods on the line between the units' current hexes, `los_woods_count`); `score_move_parts` adds the terms. Pinned per path on Java's values (`tests/test_princess_physical.py`). |
| `firing.py::best_firing_plan()` | Princess's fire control for one target, used for the RL unit and the sim Princess alike: which weapons fire, the torso twist and the arm flip (`FirePlan`). Port of Java `FireControl.determineBestFiringPlan`: per torso facing the better of the full plan and the arms-flipped full plan, the best plan per heat level on Java's plan utility (expected damage, criticals, kill probability, overkill, 5 per point over capacity − (heat + this round's movement, stand-up and engine heat) + 5), the first best level; a twist only when strictly better. Cross-validated per firing phase against Java's `firing_report.fire_plan` (`tests/test_val_fire_plan.py`). `select_weapons_under_heat()` returns the plan's weapon indices for callers that need only those. `Game._fire_plan` computes each unit's plan once, before the phase resolves. **Weapon fire is simultaneous**: `declare_fire` for every unit (to-hit number, to-hit roll, ammunition — nothing damaged), `assign_ams` (one missile attack per AMS per phase), then `resolve_volley` per unit in firing-turn order; `resolve_firing` is the one-volley convenience for tests and tools. Details and what is not ported: docs/sim-status.md "Fire control". |
| `game.py` | Round loop: initiative roll → movement (loser first) → simultaneous firing → physical attacks → heat → end checks. **The RL side is asked on its own movement turn, as in Java**: when the opponents lost initiative, `_open_round()` (called by `reset()` and at the end of `step()`) moves them first and only then builds the observation and the legal moves, so a moves-second observation shows the enemy's finished move (hex, facing, prone, `mp_used` / `delta_distance`) and `step()` moves the RL unit only; when the RL unit lost, `step()` moves it and then the opponents. Such an observation carries `round_end` (units and `has_los_current` before the opponents' move): the env computes rewards on end-of-round states (`MegaMekSimEnv._reward_view`), so a step is paid for its own round. The terminal observation carries the firing report of the step's own firing phase (none when a unit was destroyed before the firing phase) and a `round_end` with only the line of sight the game ended with, so the last step is paid by the same reward rule (its own `has_los_current` stays False: the observation vector is unchanged; `tests/test_terminal_reward.py`, `docs/experiments/2026-12-08-terminal-step-reward.md`). If the opponents' opening move destroys the RL unit, the round is played out without it and the terminal observation comes back from the `step()` that closed the previous round (or from `reset()`), the round logged with `rl_movement: None`; an opponent destroyed in its own opening move still leaves the RL unit its decision (T-012). `Game.deploy_hexes` keeps the deployment hexes (after `reset()` an opponent may already have moved). Caches RL legal moves between the observation and `step()`. **Cloning for search** (`Game.clone(seed)`): a ~0.15 ms copy that shares the pristine board, LOS table, unit templates, `board_hexes` and the legal-move dicts (read-only in `step()`), deep-copies units and the board snapshot, and installs a fresh `random.Random(seed)` so rollouts never consume the live game's RNG. `Board.snapshot()` zeroes `_terrain_generation`; `clone()` restores it so the shared LOS table stays valid (otherwise the `los_table` property would hand the clone a fresh lazy table). Call it between an observation and `step()` so a move index chosen for the live game is valid on the clone (in a moves-second round the clone carries the opponents' finished move and its log records). A building collapse inside a clone gives the clone its own `LazyLosTable`. All dice go through `Game.rng` and Princess is deterministic given the game (a full tie goes to the first path of her list), so two clones with the same seed replay identically. |
| `env.py` | `MegaMekSimEnv(gymnasium.Env)` — drop-in replacement for `MegaMekEnv`. Same obs/action spaces, reuses `observation.py` and `reward.py`. |
| `reach.py` | Enemy reachable-set block for the optional `enemy_reach_channels` (5 CNN channels): the destinations of the enemy's legal moves this round (its current hex once it has moved) and, per RL candidate hex, min / max range the enemy could force, LOS fraction and min range with LOS — vectorised over numpy mirrors of the distance and LOS tables, <1 ms per observation. Rules-derived, so valid against any opponent. |
| `pred_reply.py` | Predicted-reply block for the optional `predicted_reply_channels` (4 CNN channels): the reply block's planes computed at the enemy hex a frozen `EnemyHexHead` checkpoint (`aux_enemy_coef` run, reach-on layout) predicts per candidate destination — `ReplyPredictor` (loads / validates the checkpoint, a relative path found via `resolve_predictor_path`: cwd, this checkout, the main checkout, one encoder pass + one batched head pass per observation), `compute_pred_replies` (ghosts + `reply.reply_from_ghosts`), `enemy_legal_moves` (shared with `reach.py` so the enemy pathfinder runs once). Opponent-agnostic: the predictor learned from play. ~3.6 ms per moves-first observation. `predicted_reply_mode` selects the argmax planes (default), their expectation over the predictor's top-k hexes (`expect`, `PredPlanes`) or the argmax planes plus a confidence plane (`conf`, 5 channels). |
| `reply.py` | Princess-reply prediction for the optional per-destination channels (`princess_reply_channels`): for every reachable RL destination, the enemy's position at the firing phase (her `select_move` reply over the live game's candidate paths, `princess_paths.RoundPaths`, when the RL unit moves first; her current hex otherwise) plus distance / LOS / expected damage both ways. Read-only on the game; her hex and facing in every compared round of the test seeds (`tests/test_reply.py`); one pathfinder run per destination inside her reach on top of the ranking. |

## Performance

- **~154 steps/sec** for one env (5.9 ms/step) vs **1.8 steps/sec** (~490 ms/step) for one Java-bridge env: about 85× (79× at four envs against four JVMs). Measured 2026-12-18, Trebuchet mirror on Woodland, random legal actions, compiled pathfinder, idle workstation (`tools/bench/sim_vs_java.py`, `docs/benchmarking.md` "Sim against Java")
- **5 ms resets** (vs ~600 ms persistent with Java, `force_gc: true`)
- **0.7s** one-time LOS table precomputation (amortized across all games)
- No JVM, no TCP, no subprocess overhead

## Compatibility

Produces the same observation dict format as Java's `ObservationBuilder`, so:
- `observation.py::flatten_observation_spatial()` works unchanged
- `reward.py::CompositeReward` works unchanged
- `train_ppo.py` and `agent.py` work unchanged — just swap env class

## Usage

```python
from megamek_gym.sim.env import MegaMekSimEnv

env = MegaMekSimEnv()
obs, info = env.reset(seed=42)
while True:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

## Configuration Reference

These config options (from `MegaMekConfig` in `config.py`) affect the sim backend. Options not listed here (`rl_port`, `java_timeout_minutes`, `firing_strategy`, `opponent_type`, `connection_retries`, etc.) are Java-backend-only and have no effect when `backend="sim"`.

**Game setup:**

| Option | Default | Description |
|--------|---------|-------------|
| `backend` | `"sim"` | Must be `"sim"` for Python sim |
| `board` | `"Map Set 6/16x17 BattleForce 2"` | Board name (see [docs/sim-status.md](../../docs/sim-status.md#terrain--boards)) |
| `rl_unit` | `"Trebuchet TBT-5S"` | RL agent mech — must be in `SUPPORTED_UNITS` |
| `opponent_unit` | same as `rl_unit` | Opponent mech(s), string or list of strings |
| `num_opponents` | `1` | Number of opponent units (1-4) |
| `max_game_rounds` | `50` | Truncate game after this many rounds |
| `allow_sprint` | `false` | Enable TacOps sprint (2× walk MP, +3 heat, no firing) |
| `rl_physical` | `"none"` | The RL unit's kick / punch: `none` = never (as the Java bridge); `princess` = it declares Princess's own choice for it (`select_best_physical`, declared with hers in initiative order). Baseline / comparison arm only, never the recipe (user decision 2026-12-03). Sim only. With `reward_mode: expected` config validation warns: Princess's expected melee is charged to the RL side, the RL unit's own attack has no expected term |
| `firing_mode` | `"heuristic"` | `"heuristic"` (closest enemy) or `"agent_target"` (agent picks) |
| `jump_mode` | `"heuristic"` | `"heuristic"` (auto-pick walk/jump) or `"action"` (agent picks mode) |
| `opponent_move_epsilon` / `opponent_move_top_k` | `0.0` / `0` | Robustness probe (eval configs; `Game._perturbed_opponent_move`): with probability epsilon per opponent move the opponent makes a random pick instead of Princess's best. k > 0: uniform among the k best-scored of **her own validated candidates** (`princess_paths`; `princess.rank_moves`, Princess's full path order). k = 0: uniform over her **whole RL-bridge legal-move list** (`Game._opponent_legal_moves`, teammates' hexes left out), as before 2026-11-26 when that list was also what she ranked — so the ablation still means "any move the rules allow", not "any move she would consider" (`tests/test_opponent_epsilon.py`); drawn from the game RNG, so seeded evals stay reproducible. The reply channels still predict the deterministic reply. Size the perturbation with `tools/analysis/opponent_displacement.py` before choosing epsilon / top-k (top-5 moves the Hunchback only ~1 hex). Never a training default |

**Deployment:**

| Option | Default | Description |
|--------|---------|-------------|
| `rl_fixed_coords` | `null` | Fixed deploy hex `[x, y]` for RL unit |
| `opponent_fixed_coords` | `null` | Fixed deploy hex(es) for opponent(s) |
| `randomize_start` | `false` | Randomize deploy hex within zone each game. Zone = non-water, non-building hexes of the edge rows / columns, minus hexes from which a unit of the game can never reach the other zone (`movement.connected_deploy_hexes`; on City (Downtown) three walled-in south-edge hexes for the Hunchback, Trebuchet, Preta and Locust) |
| `swap_start_sides` | `false` | Randomly swap RL/opponent deployment zones |
| `exclude_passive_opponent_starts` | `true` | With `randomize_start`: each opponent zone leaves out, for its own strip and the opponent's unit, the City (Downtown) start hexes from which Java's Princess is shown to park (`sim/deploy.py`; data in `sim/passive_opponent_starts.json`, written by `tools/analysis/princess_start_hexes.py`: at least 3 Java games against a unit standing still on the opposite strip, two thirds of them 40 rounds without line of sight or damage; the sim's no-contact share >= 1/2 selects the starts Java is asked about). South strip: Hunchback 6, Trebuchet 5, UrbanMech 7, Preta 3 (lists under "Opponent start hexes" below). The RL unit's zone is unchanged. Default since 2026-11-25; a checkpoint config without the key loads with `false` (`MegaMekConfig.from_saved`), the zones earlier runs trained on; `MegaMekSimEnv.deploy_zone_summary()` / `zone_summary_for_config()` go into eval records and `run.json` |
| `deploy_axis` | `"ns"` | `"ns"` (north/south) or `"ew"` (east/west) deployment |

**Observation/action:**

| Option | Default | Description |
|--------|---------|-------------|
| `action_space_type` | `"hierarchical"` | The spatial CNN action space (`MultiDiscrete[n_hexes, 6]`); the only value the sim takes (`"flat"` is the Java env's collector mode). `use_cnn`, `max_destinations`, `cnn_embed_dim`: retired 2026-12-06 with the MLP / flat agents (`config.RETIRED_KEYS`: old values load, `use_cnn: false` is refused) |
| `elevation_scale` | `"fixed"` | Elevation feature divisor: `"fixed"` (/10) or `"board_max"` (/board max elevation) |
| `princess_reply_channels` | `false` | Add 4 CNN channels per reachable hex with the enemy's predicted position at firing time (see `reply.py`); CNN + 1v1 only, ~2–4× env step cost. Opponent-specific oracle: diagnostic only, never a default (`CLAUDE.md` Project Goal) |
| `princess_reply_ghost` | `false` | Diagnostic variant of `princess_reply_channels` (eval configs): Princess's reply hex, but the enemy's facing / movement state there guessed as the predicted-reply block does (toward the candidate, cheapest move). Isolates the hex from the exchange planes' facing input (`docs/experiments/2026-11-20-oracle-ghost-facing.md`) |
| `obs_los_rule` | `false` | Every line-of-sight / cover value of the observation (per-destination LOS and cover channels, the base `has_los` feature = `has_los_current`, which also gates `CoverReward` under `cover_requires_los`, the reach / reply / predicted-reply blocks' LOS planes, the `agent_target` fire mask) at the firing rule's heights (`firing.unit_los`) instead of the standing table: a prone RL unit prone on its stay, on a move the game keeps it down on (`game_movement.move_stays_down`) and on a get-up that cannot succeed (`Game.stand_up_target` > 12), else standing where a move puts it (reply ghosts: the same rule, Princess's prone turns keep her down); the enemy as it stands; cover is the rule's single "+1 to hit" (line, short building, a standing unit in depth-1 water; `firing.partial_cover_plus`); the leg-cover hit table is not represented. Same shape; off = bit-identical. `LEGACY_DEFAULTS` false. To ride the next scoreboard retrain as a correctness change (see `obs_los.py`, `docs/observations-and-rewards.md`, `docs/experiments/2026-12-06-obs-los-gap-and-cap80-column.md` addendum) |
| `obs_divided_java` | `true` (legacy `false`) | The observation's line on divided lines takes Java's side (`Game.obs_los_table`, `los.JavaSideLos`): per-move LOS / cover, `has_los_current`, reach / reply LOS planes, `agent_target` mask. Princess and the RL fire gate take Java's side themselves (`princess.standing_table`, `firing.unit_fire_los`). Same shape, different values. `docs/observations-and-rewards.md` |
| `enemy_reach_channels` | `false` | Add 5 CNN channels with the enemy's reachable set at firing time and per-destination min / max range, LOS fraction, min range with LOS (see `reach.py`); CNN + 1v1 only, ~1.15× env step cost. Generalizable (a rules fact), the candidate default replacement for the reply channels |
| `predicted_reply_channels` | `""` | Path to a checkpoint trained with `aux_enemy_coef > 0` on the reach-on layout; adds 4 CNN channels with the reply oracle's planes (distance / LOS / expected damage both ways at the firing phase) computed at that frozen head's predicted enemy hex per destination instead of Princess's actual reply (see `pred_reply.py`); CNN + 1v1, requires `enemy_reach_channels: true`, not with `princess_reply_channels`; ~1.4× env step cost. Opponent-agnostic: a learned opponent model, retrainable against any opponent. The trainer logs the predictor's online accuracy as `charts/pred_reply_acc` |
| `predicted_reply_mode` / `predicted_reply_top_k` | `"argmax"` / `5` | What the predicted-reply block carries of the predictor's distribution: `argmax` = the four planes at its most likely hex; `expect` = their expectation over its top-k most likely hexes (weights < 1 % dropped, renormalised; ~1.45× the argmax step cost); `conf` = the argmax planes plus a fifth channel with the top-1 probability (1.0 when the enemy's hex is known). Ignored unless `predicted_reply_channels` is set. Neither beats `argmax` (50.4 / 49.4 vs 50.0, `docs/experiments/2026-11-11-pred-reply-distribution.md`): ablation switches |
| `predicted_reply_oracle_hex` | `false` | Diagnostic (eval configs): the predicted-reply block takes the enemy hex from Princess's actual reply instead of the predictor — a perfect predictor, facing / movement still guessed. Needs `predicted_reply_channels`, mode `argmax`. Opponent-specific oracle, never a training default |
| `predicted_reply_correct_prob` | `0.0` | Diagnostic (eval configs): per decision, with this probability the predicted-reply block is the oracle-hex block instead of the predictor's — a dose of predictor accuracy between the predictor (0) and `predicted_reply_oracle_hex` (1). Own RNG, seeded at reset; the game's dice stream is untouched. `eval.py` records the resulting accuracy (`summary.pred_reply_acc`). Never a training default (`docs/experiments/2026-11-20-predictor-accuracy.md`) |
| `predicted_reply_ablate` / `_kind` / `_planes` | `"none"` / `"flat"` / all four | Diagnostic (eval configs only; `train_ppo.py` refuses it): ablate the predicted-reply block on `predicted` decisions (predictor consulted: RL moves first, enemy can move), `known` ones (enemy hex known) or `all`; `flat` = each plane's mean over the observation's destinations, `zero`, or `stay` (predicted decisions only: the planes with the enemy at its current hex, a predictor-free block). `pred_reply.ablate_pred_replies`; the eval record carries `pred_reply_ablation`. Needs `predicted_reply_channels`, mode `argmax`, not with the oracle-hex / correct-prob diagnostics. `LEGACY_DEFAULTS` none (`docs/experiments/2026-12-07-pred-ablate.md`) |
| `princess_reply_ablate` / `_kind` / `_planes` | `"none"` / `"flat"` / all four | Diagnostic (eval configs only; `train_ppo.py` refuses it): the same ablation on the `princess_reply_channels` (oracle) block, by its own class (`Reply.predicted`: `predicted` = Princess's reply computed, `known`, `all`); `stay` = the `known_reply_fill: stay` planes. `pred_reply.ablate_pred_replies` in `MegaMekSimEnv._reply_features`; the eval record carries `princess_reply_ablation` (`run_records.is_altered_eval`). Needs `princess_reply_channels`, not with `princess_reply_ghost`. `LEGACY_DEFAULTS` none (`docs/experiments/2026-12-09-oracle-ablate.md`) |
| `known_reply_channels` / `known_reply_fill` / `known_reply_flag` | `false` / `"zero"` / `false` | The predicted-reply block's four planes without a predictor (needs `enemy_reach_channels`, 1v1; not with `predicted_reply_channels` / `princess_reply_channels`): on decisions where the enemy's firing hex is known (RL moves second, enemy immobile / without a move) the planes at its actual hex; on pending ones `zero` = nothing (known-only) or `stay` = the enemy at its current hex, no movement. `flag`: a fifth plane, 1.0 on known decisions (the destination head never sees `rl_moves_first`). `pred_reply.compute_known_replies`; no predictor: the enemy's hex is a rules fact, the two expected-damage planes come from `firing.best_firing_plan` (the sim's port of Princess's fire control, which also fires the RL unit today; same as the predicted-reply block), so they are opponent-agnostic only while her fire control fires both sides; `LEGACY_DEFAULTS` off. Training arm, not a default (`docs/experiments/2026-12-08-known-reply.md`) |
| `aux_enemy_coef` | `0.0` | Weight of the auxiliary enemy-position loss (CNN + 1v1 only; 0 = off). The env reports the enemy's firing-phase hex for each step in `info["aux_target"]` / `info["aux_valid"]` (valid on RL-moves-first rounds where the enemy moved; read from the round log, since after `step()` the enemy may already have moved again for the next round); `train_ppo.py` trains `agent.EnemyHexHead` on it to make the shared encoder predict the opponent's reply from experience. Opponent-agnostic |

**Reward:**

| Option | Default | Description |
|--------|---------|-------------|
| `reward_mode` | `"actual"` | `"actual"` (HP deltas) or `"expected"` (P(hit)×damage) |
| `draw_penalty` | `0.5` | WinLoss penalty for draws/truncation (0.0-1.0), as a fraction of `win_loss_scale` |
| `win_loss_scale` | `1.0` | WinLoss terminal reward scale (win=+s, loss=-s, draw=-`draw_penalty`×s) |
| `potential_shaping` | `false` | Convert RangeAdvantage/Cover to potential-based shaping γΦ(s')−Φ(s) |
| `cover_requires_los` | `true` | CoverReward pays only while an enemy has line of sight to the RL unit (default since 2026-11-17; `false`: paid every round in woods, seen or not — farmable in a standoff, `docs/experiments/2026-11-16-downtown-draw-cause.md`; runs before that date trained with `false`). Ignored on the Java backend |
| `time_cost` | `0.0` | Flat per-round cost (−`time_cost` every step); 0 omits the component |
| `no_contact_cost` / `no_contact_def` / `no_contact_anneal` | `0.0` / `"los"` / `false` | Per-round cost only out of contact (`reward.NoContactCostReward`): −`no_contact_cost` on every step whose round ended without contact with a live enemy — `los` = `has_los_current` (the observation's own LOS), `los_range` = in sight and within the longer usable weapon range of the two units; the step that ends the game is never charged; never annealed unless `no_contact_anneal`. 0 omits the component (bit-identical). Sim only (refused on Java). `LEGACY_DEFAULTS` 0. Opt-in ablation switch, the stall price of `docs/no-contact-cost-design.md`; first arms `docs/experiments/2026-12-09-no-contact-cost.md` |
| `no_contact_grace` / `contact_counter_channel` | `0` / `false` | Grace period (B2): rounds 1..k of a spell out of contact free, k + 1 on charged, on the env's contact counter (`no_contact_rounds` in the reward view); needs the counter as an input: `contact_counter_channel` adds one board plane after every other block, min(counter, 10) / 10 (allowed alone). Off = no plane, counter not tracked (bit-identical). `LEGACY_DEFAULTS` off. D-030 (`docs/experiments/2026-12-17-hiding-screen.md`) |
| `no_contact_fade_start` / `no_contact_fade_end` | `1.0` / `1.0` | The no-contact cost's own schedule: weight × 1 until `fade_start`, linear to 0 at `fade_end`, 0 after (trainer: `set_no_contact_scale`, `charts/no_contact_scale`); the other shaping terms untouched; not with `no_contact_anneal`. 1.0 / 1.0 = off. D-030 |
| `unit_state_channels` / `dest_move_channels` | `false` / `false` | Observation blocks after the contact plane (15 / 3 planes; `observation.unit_state_values`, `dest_move_values`): per unit slot dry damage share, pilot hits, immobile, per enemy slot its move when it moved first (done, TMM, attacker modifier); per destination the best case over its facings' executed moves: largest TMM, that move's attacker modifier and fall risk (`build_hex_move_lookup`, `observation.planned_movement_type`). Off = no planes (bit-identical). `LEGACY_DEFAULTS` off. D-010 / D-011 (`docs/experiments/2026-12-17-unit-state-block.md`) |
| `water_cover_channel` | `false` | One plane last of all: destinations where the RL unit stands in depth-1 water (its legs covered: partial-cover hit table against every weapon, Java `PartialCover.isInPartialWater`; `obs_los.water_cover_hexes`). Rules fact; observation layout change. `docs/observations-and-rewards.md` |
| `shaping_anneal_start` | `1.0` | Fraction of training after which all non-WinLoss weights decay linearly to 0 (1.0 = off); driven by `train_ppo.py` via `env.set_shaping_scale()` |

> **Note:** The `config.py` default `rl_unit` is `"Trebuchet TBT-5S"`, which is in `SUPPORTED_UNITS`. Config validation warns if a unit is not in the supported list when using the sim backend.

## Rules and opponent notes

Longer notes on flags and rules whose one-line version is in the root `CLAUDE.md` (moved here 2026-12-14). Per-feature status is in `docs/sim-status.md`.

### Opponent start hexes

**Opponent start hexes (`exclude_passive_opponent_starts`, default true since 2026-11-25)**: with `randomize_start`, the opponent's deployment zone leaves out, per strip and per opponent unit, the City (Downtown) start hexes from which Java's Princess is shown to park: at least 3 Java games (real Princess, megamek `6463b6e96d`, firing on, forced withdrawal off, against the unit standing still on `spread(opposite strip, 3)`), two thirds of them running 40 rounds without line of sight or damage (user decision 2026-12-16; P6, `docs/experiments/2026-12-16-recollect-p6-passive-starts.md`, which tables every hex's counts). Java is asked about every start whose sim no-contact share is >= 1/2 (sim `8a9ced1`: Downtown 10 dice streams per stationary hex for the Hunchback / Jenner / Trebuchet, 20 for the Locust / Preta / UrbanMech, other boards one), and a start within one game of the threshold is played to at least 6 games (three starts still short: `docs/TODO.md` T-750). Today: **south** (the default strip) Hunchback (9,15) (10,15) (11,16) (12,15) (12,16) (13,16), Trebuchet the same without (9,15), UrbanMech the same six and (0,16), Preta (8,16) (10,15) (12,15); **north** (with `swap_start_sides`) the north-west bowl starts: Hunchback (1,0) (1,1) (3,1) (4,1) (5,0), Trebuchet and Preta (1,0) (1,1) (3,1) (4,1), UrbanMech (1,1) (3,1) (4,1); **west** (`deploy_axis: ew`) Hunchback (0,2) (0,13) (1,0) (1,1), Trebuchet (1,0), Preta (1,0) (1,1), UrbanMech (0,16) (1,0) (1,1) (1,2); **east** Hunchback (14,13) (15,13) (15,14) (15,16), UrbanMech (15,6) .. (15,9) (15,16); nothing for the Jenner (no sim share >= 1/2) or the Locust (0 parked), nothing off Downtown. The file keeps per hex [parked, Java games] (`java`) and the sim's [no-contact games, games] (`measured`, every board), and `excluded` is the rule applied to `java` (`tests/test_passive_starts.py`). Keyed by the opponent's unit; a board, unit or strip without Java games gets no exclusion. A checkpoint config saved before the key existed loads with it off (`MegaMekConfig.from_saved`), so old runs evaluate on their own zones; eval records and `run.json` carry `deploy_zones` (flag, sizes, cut hexes, hash) and `survey_table.py` marks cells on changed or mixed zones. History: until P6 the sim decided (share >= 1/2, a 0.3 margin to the rest of the strip, parking in the cul-de-sac) with one Java-confirmed start, the south lists Hunchback 6, Trebuchet 5, UrbanMech (0,16) (`docs/experiments/2026-11-25-passive-opponent-starts.md` and its addenda).

### RL physical attacks

- **RL physical attacks (sim API, 2026-12-03)**: `rl_physical: none | princess` (default `none`: the RL unit never kicks or punches, as on the Java bridge; `princess`: it declares Princess's own choice, a baseline / comparison arm only, never the recipe; config validation warns that under `reward_mode: expected` Princess's expected melee is charged to the RL side while the RL unit's own attack has no expected term). Under it: `Game.rl_physical_phase` (the RL unit's options with their rules facts and the rule's choice), `Game.rl_physical_policy` (a caller's hook deciding the declaration inside the phase; not carried by `clone`), `Game.resolve_physical_phase` (play the phase with a declaration on a clone). Next to an opponent inside a building (Downtown, since the buildings merge 2026-12-06) the options add Java's attacks on its building (`melee.rl_building_options`: automatic hits on the hex's CF, key `(target, type, limb, "building")`), the attacks Princess's rule takes there; the unit itself can be attacked only from inside the same building, where the building absorbs ceil(phase CF / 10) of a hit. The options, their facts and the declaration path are the pieces a learned step can reuse; the `Game.step` split it needs (`docs/melee-step-design.md` section 9: stop after the fire, return a physical-step observation, resume with the choice) is still to build — an env step cannot return control from inside the hook. No env decision step, action, observation or head: open design. See `docs/sim-status.md` "Physical Attacks".

### Princess, hull breach, forced withdrawal

- The opponent is MegaMek's built-in Princess AI. In the sim she ranks her own candidate paths (Java's `PathEnumerator` + `validatePaths`, `megamek_gym/sim/princess_paths.py`, since 2026-11-26), not the RL legal-move list; of the unmoved RL unit's paths she reads only the end states (`princess_paths.candidate_end_states`, the same enumeration without path records; folded into the game-hash digest since `7830c0d`); exact on open boards, on BattleForce 2 her lists too but 7 water ranked sets (TODO.md T-681), she herds to her friendly heat map's hot spot (Java's `HeatMap` anchor weighted by her current Battle Value and morale check, `princess_heatmap.py` / `battle_value.py` / `princess_morale.py`, merged 2026-11-27); her unmoved-enemy damage estimate is ported (2026-11-28) and so is her `MoveToContact` switch with its long-range paths (`princess_longrange.py`, branch `princess-mtc`, 2026-11-28: when no ranked path has expected damage, or none is valid, she ranks her clipped long-range paths, their variants and the unit paths near them; exact on open boards, on BattleForce 2 but for single decisions (`test_princess_longrange` `LIVE_KNOWN`), the leveling target — she shoots a building in her way — not ported); and the water term of her hazard (`princess_hazard.py`, branch `princess-water-hazard`, 2026-11-30: Java's `checkPathForHazards` adds 50 per submerged location without front armor, 1000 with the head, center torso or right torso among them, per water hex a path steps in, to the damage she expects to take; 0 on boards without water; and the building term, CF / 10 × the chance to fail a piloting roll per building hex a non-jump path steps in, ported on integ-1217a; the rubble term is not) ; under `allow_sprint` she sprints as Java's Princess does with the TacOps option on (long-range clipped path and decorations to sprint MP, a prone unit's turns; 2026-12-07, branch `princess-sprint`, `docs/experiments/2026-12-07-princess-sprint.md`) (`docs/sim-status.md` "Princess AI Fidelity")
- **Hull breach** (sim, 2026-11-29, branch `hull-breach`): a mek's location under water (legs standing in depth 1; everything when prone or in depth 2+) floods when it has no armor left, or on a 10+ after damage; its weapons, ammunition, sinks and jets are out for the rest of the game, a center-torso or head breach destroys the unit. Java's rule (`megamek_gym/sim/breach.py`), pinned on Java's dice and states; seeded BattleForce 2 / Downtown games changed with it, open boards did not (`docs/sim-status.md` "Hull breach", `docs/experiments/2026-11-29-hull-breach.md`). No new observation feature: a flooded weapon reads as destroyed.
- **Forced withdrawal is off on both backends** (user decision 2026-11-25): upstream's Princess leaves the board (a WIN for the RL side) once her unit is crippled — TW crippling damage, or no viable weapon left, such as an UrbanMech with a dry AC/10 — and holds her fire against a crippled enemy until it attacks her (honor). The sim's Princess fights to the death, and the Java harness now plays her the same way: `RLGameRunner` arg `forcedWithdrawal` / `MegaMekConfig.forced_withdrawal` default `false`; `true` restores upstream's rule and the honor rule with it (`tests/test_val_ammo.py::TestPrincessDryBin`, `tests/test_princess_reset.py`). `Unit.is_crippled()` reports the status and nothing acts on it. Java records collected before 2026-11-25 (outcome-parity `reading-clean` / `reading-cold` Princess cells) had it on. Row in `docs/sim-status.md`; decision history in `docs/experiments/2026-11-24-empty-bin-crossval.md`.

## Known Simplifications vs Java MegaMek

Moved to [docs/sim-status.md](../../docs/sim-status.md), the single source of truth for feature status. Update it in the same commit as any sim behavior change.

## Extending the Sim

Supported unit, board, and terrain inventories (with per-feature status) live in [docs/sim-status.md](../../docs/sim-status.md). The canonical lists in code are `SUPPORTED_UNITS` / `SUPPORTED_WEAPON_TYPES` / `SUPPORTED_AMMO_TYPES` / `SUPPORTED_EQUIPMENT_TYPES` / `SUPPORTED_QUIRKS` in `unit.py` (derived from `UNIT_TEMPLATES`, validated by `test_val_unit_state.py::TestSupportedUnitComponents`) and `SUPPORTED_BOARDS` / `SUPPORTED_TERRAINS` in `board.py` (validated by `test_val_board.py`).

**Adding a new unit**: Add a `UnitTemplate` to `unit.py::UNIT_TEMPLATES` with armor, weapons, and ammo data — `SUPPORTED_UNITS` and the component type constants are derived automatically. Ensure all weapon/ammo/equipment types are already in use by an existing unit, or add the necessary sim code paths first. For correct crit probabilities, also set `WeaponData.slots` for multi-slot weapons, `heat_sink_slots` (per-location extra HS crit slots from the unit's MTF file), `jump_jet_locations` (per-location JJ slots), `has_hand`, `engine_side_slots` (0/2/3 for standard/light/XL), and `dhs_slots` (1 for single HS, 3 for IS DHS). For quirks, set `quirks` tuple and corresponding mechanical fields (`max_torso_twist`, `low_profile`). Extract these from the unit's `.mtf` file in `megamek/data/mekfiles/unit_files.zip`. Add the unit's row in docs/sim-status.md.

**Adding a new board**: Add it to `SUPPORTED_BOARDS` in `board.py`; config validation warns on unlisted boards and `test_val_board.py` automatically validates all listed boards against Java. Any MegaMek `.board` file can also be loaded ad hoc by setting `board` in config; the `LosTable` recomputes automatically. Add the board's row in docs/sim-status.md.

**Adding new terrain types**: (1) Add to `Terrain` enum in `board.py`, (2) update `_parse_terrain()` to recognize the board file string, (3) update `_hex_mp_cost()` with movement cost, (4) add a CNN channel in `observation.py` (increment `BOARD_CHANNELS`). Update the terrain list in docs/sim-status.md.

## Cross-Validation Against Java MegaMek

The purpose of sim validation testing is to identify **all** gaps between the Python sim and Java MegaMek, then close those gaps by making the sim more accurate. Tests should be strict — they must not be lenient or accept known divergences as "good enough." If a test reveals a mismatch, the correct response is to fix the sim (or, rarely, the test), not to loosen tolerances or add exceptions. The sim's value as a training environment depends on faithfully reproducing Java MegaMek's behavior.

### Testing patterns

**Validate against Java directly.** The Java MegaMek implementation is the ground truth. Always compare sim behavior against actual Java game output — not against hand-written expected values or assumptions about how the rules work. This is the best way to prevent sim divergence from the original engine. Use the `collector.py` / `dual_collector.py` infrastructure to run a Java game and capture per-step traces, then reconstruct sim state from those traces and compare.

**Prefer deterministic tests over stochastic ones.** Implement scripted mech behaviors (fixed movement waypoints, specific weapon loadouts, forced positions) to reliably produce the interaction you want to test. Mock RNG (`Game._rng`) when necessary to force specific dice outcomes (e.g., guaranteed hits, specific hit locations, crit rolls). A test that deterministically produces a gyro crit and checks the resulting PSR is far more valuable than one that runs many games hoping a gyro crit happens naturally.

**Avoid slow multi-game statistical tests.** Do not spin up numerous games to fish for a particular event or test statistical distributions. These make the test suite slow and flaky. If you need to test a rare event (e.g., ammo explosion from heat), use deterministic state injection: set the unit's heat to the threshold, mock the dice roll, and verify the outcome directly. Reserve statistical tests (Tier 3) only for properties that genuinely cannot be tested any other way, and keep them out of the default test run.

Run `tools/validation/validate_sim.py` to compare the Python sim against a live Java MegaMek game:

```bash
# All tiers (requires Java MegaMek)
poetry run python tools/validation/validate_sim.py --megamek-dir ../megamek

# Tier 1 only (deterministic: board, unit, LOS, legal moves, distances, to-hit)
poetry run python tools/validation/validate_sim.py --megamek-dir ../megamek --tier 1 --verbose

# Tier 2 only (damage/heat consistency via armor deltas)
poetry run python tools/validation/validate_sim.py --megamek-dir ../megamek --tier 2 --random-actions --max-rounds 15

# Single test
poetry run python tools/validation/validate_sim.py --megamek-dir ../megamek --only legal_moves --verbose
```

### Per-phase snapshots (`Game.round_log`)

Within a single round, 4 phases execute sequentially: movement, firing, physical, heat. The sim captures unit state snapshots at each phase boundary, stored in `round_log[i]["phase_snapshots"]`:

| Key | Captured after | State reflects |
|-----|---------------|----------------|
| `post_movement` | All units moved | Positions updated, mid-movement falls applied |
| `post_firing` | `_resolve_firing()` | Weapon damage, crits, weapon heat applied |
| `post_physical` | `_resolve_physical()` | Kick/punch damage, physical-phase falls |
| `post_heat` | `_resolve_heat()` | Heat dissipation, shutdown, ammo explosion |

Each snapshot is a list of `unit.to_obs_dict()` dicts: `[rl_unit, opp_unit_0, ...]`. The existing `unit_states` key is a backward-compatible alias for `post_heat`.

**Early termination**: none. Java checks victory in the END phase only, so a unit destroyed (or pushed off the board) in any phase does not end the round: in the movement phase the units still to move move, then the movement phase's end rolls, firing, physical, heat and end phases are played (since 2026-11-26 for firing / physical kills, since T-012 for the movement phase, `docs/experiments/2026-12-17-t012-round-end.md`), so every round's entry has all four snapshots. An opponent destroyed in its opening move still leaves the RL unit its decision (the observation shows the enemy `destroyed`); an opening move that destroys the RL unit plays the round out without it and leaves a last entry with `rl_movement: None`, whose terminal observation comes back from the `step()` that closed the previous round. After `step()` the entry of the round just played is therefore `round_log[-1]` or `[-2]` — look it up by `round`. Always check for key presence before accessing.

**Helpers** (`tests/sim_validation/reconstruct.py`):
- `extract_sim_phase_snapshot(round_entry, phase, unit_index)` — pull one unit's state from a phase
- `compute_phase_deltas(round_entry, phase_before, phase_after, unit_index)` — armor deltas between two phases within a single round

**Usage in tests** (`tests/test_phase_snapshots.py`):
```python
from tests.sim_validation.reconstruct import compute_phase_deltas

# Isolate firing-phase damage for the opponent (unit_index=1)
firing_deltas = compute_phase_deltas(entry, "post_movement", "post_firing", 1)

# Verify no armor damage during heat phase
heat_deltas = compute_phase_deltas(entry, "post_physical", "post_heat", 0)
assert len(heat_deltas) == 0  # unless ammo explosion
```

**Key invariants** validated by `test_phase_snapshots.py`:
- Positions (x, y) don't change after movement phase
- Heat doesn't change during physical phase
- No armor damage occurs in heat phase (absent ammo explosions)
- `unit_states == phase_snapshots["post_heat"]` for backward compatibility

### Validation tiers

**Pathfinding validation** (`tests/test_val_legal_moves.py`) uses a three-tier structure, in priority order:

| Tier | Name | Severity | What it checks |
|------|------|----------|----------------|
| 1 | No Illegal Moves | Critical | Every sim-generated `(x, y, facing)` must be legal in Java. Uses inline `validate_moves` results collected during trace playback. A single illegal move is a hard failure. |
| 2 | Destination Coverage | Important | Sim must reach every hex and facing Java can reach (zero `java_only_hexes`, zero `java_only_moves`). Sim-only hexes are acceptable — their legality is already verified by Tier 1. |
| 3 | Path Optimality | Nice-to-have | Sim paths should not be less optimal (higher MP cost or higher PSR risk) than Java's. Sim-more-optimal paths are fine. Reports as warning, not hard failure. |

Test classes: `TestTier1NoIllegalMoves`, `TestTier2DestinationCoverage`, `TestTier3PathOptimality` in `tests/test_val_legal_moves.py`. Tier 1 uses inline Java-side validation (the `validate_moves` protocol in `conftest.py`); Tiers 2-3 use `LegalMoveResult` from `tests/sim_validation/test_legal_moves.py` which compares sim vs Java move sets offline.

**Other validation tiers:**

| Tier | Tests | Method |
|------|-------|--------|
| 1 (deterministic) | board, unit_template, los, distances, to_hit_components | Exact match against Java |
| 1.5 | weapon attack roll consistency | Exact match: `roll_log` reports to-hit rolls; verify roll >= TN iff hit |
| 2 (delta inference) | damage, heat, firing | Infer outcomes from Java armor/heat deltas; compare weapon fireability + TNs |

### Deterministic traces with `--rng-seed`

Pass `--rng-seed <int>` to pytest to make Java game outcomes deterministic and reproducible. This is invaluable for debugging validation failures — rerun the exact same game to isolate a mismatch.

```bash
# Deterministic traces (same game every time)
poetry run pytest -m validation --megamek-dir ../megamek --rng-seed 42

# Default: non-deterministic (rng_seed=-1, Java uses its own random init)
poetry run pytest -m validation --megamek-dir ../megamek
```

**How it flows:** `conftest.py` reads `--rng-seed` → `_build_trace_tasks()` binds it via `partial(collect_dual_game_trace, rng_seed=...)` → `dual_collector.py` passes it to `JavaProcess(rng_seed=...)` → Java installs `SeededRandom(seed)` via `Compute.setRNG()`.

Default value `-1` means Java uses its own random initialization (non-deterministic). Any other value produces a fully reproducible game sequence. Note: this is separate from the [Scripted RNG](#scripted-rng-deterministic-cross-validation) system which injects specific roll-by-roll values into both engines.

### Movement algorithm notes

Per-feature divergence status lives in [docs/sim-status.md](../../docs/sim-status.md). The notes below document the pathfinding implementation mechanics referenced there.

- **Legal moves**: Two algorithms available via `algorithm` parameter in `enumerate_moves()`:
  - **`"deque"`** (default): Faithful port of Java's `LongestPathFinder` with lazy Pareto-deque relaxation. Key features: **lazy relaxation** matching Java's `AbstractPathFinder.run()` (candidates relaxed at pop time, not at generation time); separate forward and backward passes (backward limited to walk MP, matching Java's `BackwardStep.setRunProhibited(true)`); **board-edge fallback in the backward pass** matching `NextStepsAdjacencyMap.getAdjacent()` — a BACKWARDS step is generated only when the hex behind is on the board, otherwise a FORWARD step is generated instead, so "backward" paths mix in forward movement near edges; backward movement blocked across elevation changes (matching `MoveStep.isMovementPossible()`); per-pass walk/run dedup matching Java's `addWalkAndRunPaths`; turn constraints matching Java (no opposite turn, max 3 consecutive); **enemy-hex blocking** during pathfinding matches Java's `MovePathLegalityFilter` → `isMovementPossible()` (Mechs cannot enter enemy-occupied hexes, preventing exploration through the enemy); stacking filter at output prevents ending on enemy hex (defense-in-depth). FIFO insertion counter for PQ tie-breaking approximates Java's `PriorityQueue` binary heap ordering for comparator-equal entries. **Run-prohibited state is part of the node key** — Java explores run-prohibited (water) paths uncapped and discards them in its end-stage legality filter, so a walk-capped path can occupy a Pareto slot without sterilizing the hex; the sim caps them during search instead, and splitting the node keeps run-capable paths alive (sim reaches a superset of Java's surviving destinations, which Tier 2 allows). ~2.1ms/call.
  - **`"bfs"`**: Multi-objective BFS, forward-only. Fast (~1.0ms/call), smaller hex coverage than deque.
  - **Partial-move steps**: When Java gives a prone entity a second movement turn in the same round after a mid-movement fall, the entity has accumulated state (`mpUsed > 0`, `movedBackwards=true`) that restricts its available moves; Python always enumerates from a clean state. These steps are detected by `mp_used > 0` in the observation and skipped during cross-validation. PSR triggers match Java's `SharedUtility.doPSRCheck()`: no false triggers for running-in-heavy-woods or forward-elevation-change (these are server-side enforcement only, not in pre-movement PSR). Standing-still emits only the original facing (matching Java's empty `MovePath`). GET_UP costs 2 MP (matching `GetUpStep.java`, not `ceil(walk/2)`).
  - **Prone (deque)**: Models Java's `hasJustStood` free-turn chain: starts from a single facing (the entity's current facing) and chains through free turns with proper turn constraints (no opposite turn, max 3 consecutive). The `_STEP_JS_TURN_LEFT/RIGHT` step types track the "just stood" state (free turns until first FORWARD). This replaces the previous all-6-facings seed, which missed turn constraints on the opposite facing (3 turns away, at max consecutive) causing sim-only divergence.
  - **`_apply_move_legality_filter()`**: Post-filter matching `MoveStep.compileIllegal()` edge cases for damaged units: gyro destroyed (2 hits) restricts to turn-one-hex-side when prone or stand-still when standing; both arms + leg destroyed prevents standing up. Also, Java's `shutdown` status is now reported in observations, preventing move enumeration for shut-down Mechs.
  - **PSR fall tolerance**: Both algorithms compute cumulative PSR for water entry and filter paths with `success_probability < 0.3`, matching Java's `getMovePathSuccessProbability() < FALL_TOLERANCE`. Elevation changes do NOT trigger PSR (only cliff terrain does, which no current board has). The GET_UP PSR is excluded (matching Java's skip of "getting up" rolls).
  - **Skid checks (2026-11-28)**: a run or sprint that turns on pavement and steps on rolls piloting (`movement.skid_checks`, Java `Entity.checkSkid`); the checks' odds are in a run path's `success_probability` (RL list: `movement._search_outputs`, which on a board with pavement takes the forward pass's paths from the search in Java's queue order, `java_search`, with the default search filling the end states that search misses; Princess: `princess_paths._longest_paths`), and a failed check is a fall and a skid (`game_movement._skid`: `skid_stop` in the move record says how it ended; `Unit.pushed_off_board` for a unit that left the board; movement type `skid`). Boards without pavement are untouched. Status and the cases not ported (a building or a unit in the way): `docs/sim-status.md` "Skidding".
  - **Hexes moved**: a move's `hexes_moved` is Java's `MovePath.getHexesMoved()` — hex steps since the last forward / backward gear change (`MoveStep.java:484-488`; `java_step_distances`, the move's `backward_mask` says which steps went backwards); the pathfinder orders and relaxes on it, keys a node's facing reversed after a backward step (`MovePathDestinationMap`) and picks the walk / run outputs in Java's `HashMap` order (`_java_node_order`). The executed move stores it as `Unit.moved_hexes` (Java's `Entity.delta_distance`; a fall mid-path: the fall step's count), which the target movement modifier reads.
  - **Path storage**: Each move dict includes a `"path"` field — a tuple of `(x, y)` hexes entered via FORWARD steps during BFS/deque enumeration. Used by `game.py` to walk the path hex-by-hex for PSR fall resolution. Paths are short (typically 3-5 hexes for Trebuchet).
  - **`java_search`** (`_facing_bfs_deque`, used by `princess_paths` only; the RL list's search is unchanged): Java's own search where the default one is a superset built for the RL list — candidates leave the queue in `java.util.PriorityQueue` order (`_java_pq_push` / `_java_pq_pop`: comparator-equal entries are not first-in first-out, and which of them is relaxed first decides a node's last path), one node per hex and keyed facing whatever the run-prohibited state, run-prohibited paths explored to the pass limit, a prone unit's turns lying down queued before the get-up (`prone_stand_cost`). `accepted_out` hands back each node's deque.
  - **`max_moves` cap removed**: `enumerate_moves()` returns all paths; truncation for the RL observation space is handled by the env layer (`config.max_legal_moves`).
  - Leg actuator damage reduces MP matching Java's `BipedMek.getWalkMP()` (hip = halve MP, each non-hip actuator crit = -1 MP).
- **LOS**: Ported Java's geometric hex-line tracing algorithm (`IdealHex.isIntersectedBy()` cross-product test + `Coords.intervening()` neighbor walk). Divided-line detection via `degree % 60 == 30`, triplet evaluation matching `losDivided()`, adjacency via actual hex distance. The split-line walk keeps hexes that are off the board (scored empty, as Java's `losForCoords`), so a line along the board edge keeps the (left, right, centre) stride. LosTable precomputation ~2.3s (up from ~0.7s with the old cube-coordinate interpolation).
- **Firing**: `compute_to_hit()` is validated against Java's `WeaponAttackAction.toHit()` via `firing_report` telemetry (modifier inventory in docs/sim-status.md).
- **PSR/Falls**: Cross-validated via deterministic state injection: `gyro_destroyed_trace` (both units gyro_hits=2, reduced limb armor) validates that PSR triggers cause falls when gyro auto-fails, `hip_damaged_trace` validates MP halving from hip actuator damage. `test_psr_falls.py` checks: every fall has a valid trigger, combat gyro destruction causes fall, stand-up requires sufficient MP, and fall events occur in damaged traces. Known limitation: observation deltas span multiple sub-phases, so single-phase damage (20+ PSR trigger) can't be accurately isolated from total step damage.

### Roll log (deterministic outcome validation)

The Java bridge reports actual dice roll outcomes via a `roll_log` field in each observation. This enables **exact** cross-validation of stochastic mechanics — instead of just checking consistency bounds, tests can verify the sim produces identical outcomes given the same roll values.

**Architecture:**

```
WeaponHandler / MissileWeaponHandler       ──→  RollLog.recordWeaponAttack(...)
Mek.innerRollHitLocation()                 ──→  RollLog.noteHitLocationRoll() + completeHitLocation()
TWGameManager.criticalEntity()             ──→  RollLog.recordCrit(...)
TWGameManager.doSkillCheckInPlace() /
  doSkillCheckWhileMoving() /
  resolvePilotingRolls()                   ──→  RollLog.recordPsr(...)
TWGameManager.doEntityFall()               ──→  RollLog.attachFallFacing(...)
HeatResolver.resolveHeat()                 ──→  RollLog.recordHeatCheck(...)
TWGameManager.rollInitiative()             ──→  RollLog.recordInitiative(...)
TWGameManager.resolvePunch/KickAttack()    ──→  RollLog.recordPhysicalAttack(...)
  ↓
ObservationBuilder.writeRollLog()  ──→  serialize to JSON + clear
  ↓
Python observation["roll_log"]  ──→  validate / replay
```

- **`RollLog.java`** (`../megamek/src/megamek/client/bot/rl/`): Static collector enabled per-game by `RLGameRunner`. Records structured outcomes from server-side resolution. Thread-safe (volatile flag, synchronized lists). Cleared after each observation serialization.
- **`ObservationBuilder.writeRollLog()`**: Serializes all recorded outcomes into the observation JSON, then clears the log.
- Hit locations use a two-step stash: `noteHitLocationRoll(roll)` right after each die roll inside `innerRollHitLocationImpl`, consumed by `completeHitLocation()` in the wrapper (single-threaded server resolution). Covers weapon fire, physical attacks, and fall damage uniformly. Quad/Tripod overrides bypass the wrapper (RL units are all bipeds); aimed shots record roll=-1.

**JSON format** (in each observation):
```json
{
  "roll_log": {
    "weapon_attacks": [
      {
        "attacker_id": 0, "target_id": 1,
        "weapon_name": "Medium Laser", "weapon_index": 3,
        "to_hit_tn": 7, "to_hit_roll": 8, "hit": true,
        "damage_per_hit": 5, "cluster_roll": -1, "cluster_hits": -1
      }
    ],
    "hit_locations": [
      {"entity_id": 1, "table": "normal", "side": "front",
       "roll": 7, "location": "CT", "rear": false}
    ],
    "crits": [
      {"entity_id": 1, "location": "LA", "roll": 9,
       "num_crits": 1, "crits_applied": ["Medium Laser"]}
    ],
    "psrs": [
      {"entity_id": 1, "trigger": "missed a kick", "target_number": 5,
       "roll": 4, "passed": false, "fall_facing": 2}
    ],
    "heat_checks": [
      {"entity_id": 1, "heat": 18, "shutdown_tn": 6, "shutdown_roll": 9,
       "shutdown": false, "ammo_explosion_tn": -1, "ammo_explosion_roll": -1,
       "ammo_exploded": false, "startup_tn": -1, "startup_roll": -1,
       "started_up": false}
    ],
    "physical_attacks": [
      {"attacker_id": 2, "target_id": 1, "attack_type": "kick_left",
       "to_hit_tn": 3, "to_hit_roll": 8, "hit": true,
       "hit_location": "LL", "damage": 10}
    ],
    "initiative": {"rolls": [{"player_id": 0, "roll": 5},
                             {"player_id": 1, "roll": 6}]}
  }
}
```

Semantics worth knowing: `hit_locations.table` is `"normal"`/`"partial_cover"` (2d6) or `"punch"`/`"kick"` (1d6) — kicks against prone targets legitimately produce `table="normal"`. `crits` marks limb/head blow-off (roll 12) as a single `"<LOC>_blown_off"` entry with `num_crits=0`; `crits_applied` can be shorter than `num_crits` when hittable slots run out. `psrs.roll=-1` is an auto-fail (destroyed gyro); `fall_facing` is attached by `doEntityFall` (−1 if the failure caused no fall). `heat_checks` TN=-1 marks automatic outcomes (startup below heat 14, shutdown at 30+/KO pilot). `initiative` tie rerolls append extra (player, roll) pairs. Correlation between `weapon_attacks`/`physical_attacks` and their `hit_locations`/`crits` is by within-step record ordering.

Per-phase roll-log coverage status (all six roll types implemented) is tracked in [docs/sim-status.md](../../docs/sim-status.md#validation-infrastructure). Phase 2 validators live in `tests/sim_validation/test_roll_log.py` (`validate_hit_locations_trace`, `validate_crits_trace`, `validate_psrs_trace`, `validate_heat_checks_trace`, `validate_initiative_trace`, `validate_physical_attacks_trace`); hit-location records are exact-checked against the sim's `HIT_TABLE_*` lookups and heat TNs are exact-recomputed from the record's own heat value.

**Python-side utilities:**
- **`ReplayRng`** (`megamek_gym/sim/replay_rng.py`): Mock RNG that replays final dice values (1-6 for d6) via `randint()` and `choice()`. Used to feed specific roll outcomes through the sim.
- **`RawReplayRng`** (`megamek_gym/sim/replay_rng.py`): Mock RNG that replays Java's raw `randomInt(maxValue)` calls as `[maxValue, result]` pairs, with maxValue assertions to catch roll-order misalignment. See [Scripted RNG](#scripted-rng-deterministic-cross-validation) section below.
- **`extract_roll_log()`** (`tests/sim_validation/reconstruct.py`): Extracts the `roll_log` dict from a raw observation.
- **`extract_raw_rolls()`** (`tests/sim_validation/reconstruct.py`): Extracts the `raw_rolls` list from a raw observation (when `ScriptedRng` is active on Java side).

**How to use for new tests:**
```python
from tests.sim_validation.reconstruct import extract_roll_log

# In a validation test with a trace that uses firing_strategy="naive":
for step in trace.steps:
    roll_log = extract_roll_log(step.raw_obs)
    if roll_log is None:
        continue
    for wa in roll_log.get("weapon_attacks", []):
        # wa["to_hit_tn"], wa["to_hit_roll"], wa["hit"]
        # Verify sim logic agrees: roll >= tn ↔ hit
        ...
```

**`weapon_attacks` records hits only.** The `WeaponHandler` hook sits after the early return taken on an ordinary miss (WeaponHandler.java:1101-1106, MissileWeaponHandler.java:884-886: `handleSpecialMiss` false, i.e. unless the miss damages a building from one hex; an impossible shot returns earlier still, WeaponHandler.java:968-975), so a missed shot leaves no record (the `roll >= tn ⇔ hit` check is vacuous for misses). Every declared shot, with its to-hit number, is `firing_report.fire_plan` (the weapons sent) joined with the same report's `rl_weapons` telemetry by `weapon_index` (`fire_exchange.java_declared`, T-017). To count shots, also the ammo bins (`units[].ammo[].shots_remaining` deltas, as `tests/sim_validation/test_ammo.py` does).

**Ammo bins and crippled status**: `inject_state` accepts `"ammo": [shots per bin]` (also for a Princess-owned unit, through a server-side hook; every other injected field is dropped for a unit the RL client does not own), and each unit carries `crippled` (`Entity.isCrippled()`). Fixtures: `ammo_empty_trace`, `ammo_conserve_trace`, `urbie_arc_trace` (dual-bot duels holding position via `make_hold_action`, `firing_strategy="princess"`), `princess_dry_bin_trace` (real Princess with a dry AC/10 and `forced_withdrawal=True`: she withdraws, which the sim does not model) and `princess_dry_bin_fights_trace` (the same game under the harness default, forced withdrawal off: she closes and attacks, as the sim's does). `inject_state` also accepts `"destroy_locations": ["RL", ...]` (any unit, Princess-owned included): Java's `Entity.destroyLocation` + `applyDamage` on the server's copy (and the client's), with the spec's `prone` — a unit with a destroyed leg as a game leaves it (slots hit, the automatic "leg destroyed" fall queued for a standing unit). Fixtures: `legged_prone_trace`, `legged_standing_trace`, `princess_legged_trace`.

**Seeds**: `--rng-seed` reproduces dual-bot traces exactly; single-bot traces (real Princess) differ run to run even at a fixed seed.

**Important:** The `roll_log` only contains data when the corresponding events occur. Traces using `firing_strategy="none"` (the dual_collector default) will have empty `weapon_attacks` arrays. Fixture guidance per roll type:
- **Weapon attacks / hit locations / crits**: `roll_log_trace` (single-bot vs Princess, naive firing, zero torso/arm armor with full internals) — Princess reliably closes to weapon range at any seed, unlike scripted dual-bot patrols which can end quietly. Dual traces like `damaged_patrol_trace` also work at seeds where shots land.
- **Physical attacks (+ missed-kick PSRs, kick/punch hit locations)**: `melee_trace` — adjacent start, Princess's weapons destroyed via `inject_state`, so kicking is her only offense.
- **Heat checks**: `shutdown_patrol_trace` (heat 35 → guaranteed round-1 shutdown check); `heated_patrol_trace` only produces checks when weapons fire.
- **PSR auto-fails + fall facing**: `gyro_destroyed_trace`. Rolled PSRs: `shutdown_patrol_trace` (reactor shutdown +3), `melee_trace` (missed kicks).
- **Initiative**: any trace (recorded every round).

### Scripted RNG (deterministic cross-validation)

Injects a predetermined roll sequence into **both** Java and Python so that both engines get identical dice values. This enables fully deterministic cross-validation tests — no stochastic flakiness, and the ability to force specific scenarios (all hits, specific hit locations, guaranteed crits).

**How it works:** All MegaMek RNG flows through `MMRandom.randomInt(int maxValue)` → returns `[0, maxValue)`. A d6 roll is `randomInt(6)` + 1. Each scripted roll is a `[maxValue, result]` pair. Both engines consume rolls in order; if they disagree on what `maxValue` should be next, the assertion catches the misalignment immediately.

**Java side:**
- **`ScriptedRng.java`** (`../megamek/src/megamek/client/bot/rl/`): Extends `MMRandom`, feeds from a `int[][] rolls` sequence. On each `randomInt(maxValue)` call, asserts caller's `maxValue` matches the scripted one and returns the scripted result. Falls back to default RNG when sequence is exhausted. Install via `ScriptedRng.install(rolls)` which calls `Compute.setRNG()`.
- **`ScriptedRng.loadRolls(path)`**: Loads rolls from a JSON file (`[[6, 3], [6, 5], ...]`).
- **`RLGameRunner`**: Accepts `scriptedRolls` arg (index 24) — path to JSON file. When set, installs `ScriptedRng` at game start.

**Python side:**
- **`RawReplayRng`** (`megamek_gym/sim/replay_rng.py`): Consumes `[maxValue, result]` pairs. `randint(a, b)` asserts `maxValue == (b - a + 1)` and returns `result + a`. `choice(items)` asserts `maxValue == len(items)` and returns `items[result]`. The maxValue assertion catches roll-order misalignment between Java and Python.
- **`scripted_rolls_path`** config option: Flows through `MegaMekConfig` → `JavaProcess` → JVM arg.
- **`collect_game_trace(scripted_rolls_path=...)`**: Passes the path to the Java game.

**Roll sequence format** (JSON file):
```json
[[6, 3], [6, 5], [6, 0], [6, 2], [8, 3]]
```
Each `[maxValue, result]` pair: `result` is in `[0, maxValue)`. For d6 rolls, `maxValue=6` and `result` 0-5 maps to dice 1-6.

**Usage for deterministic tests:**
```python
import json
from megamek_gym.sim.replay_rng import RawReplayRng

# Define rolls: two d6 rolls summing to 8 (to-hit), then hit location roll
rolls = [[6, 2], [6, 4], [6, 3], [6, 1]]  # to-hit: 3+5=8, location: 4+2=6

# Python sim
rng = RawReplayRng(rolls)
game = Game(rng=rng, ...)

# Java (via collector)
with open("/tmp/rolls.json", "w") as f:
    json.dump(rolls, f)
trace = collect_game_trace(..., scripted_rolls_path="/tmp/rolls.json")

# Compare resulting states
```

**Known limitation — crit slot divergence:** Python uses `rng.choice(equipment_list)` for crit slot selection while Java uses `randomInt(numCritSlots)` with a numbered slot table. These have different `maxValue`, so the maxValue assertion will fail at the first crit roll. Until the Python sim ports Java's slot table, tests using scripted RNG should use roll sequences that avoid internal structure exposure (no crits), or stop replay before crit resolution.

### Java-side per-move debug logging

Enable with `-Drl.debug.moves=true` JVM flag. Logs `[rl-jump-imp-blocked]` lines when `isMovementPossible()` blocks a jump step (with `illegalReason`), `[rl-jump-filter]` lines from `MovePathLegalityFilter` (with `illegalReason` and `rawMovType`), `[rl-moves-debug]` lines with full per-move details (destination, facing, MP, hexes moved, walk/run, PSR, step sequence), and `[rl-moves-filtered]` lines for paths filtered by legality, building collapse, or PSR with trigger details.

### Pre-filter move metadata (cross-validation diagnostics)

The Java observation JSON includes a `pre_filter_legal_moves` array containing ALL moves before the legality/building/PSR filters, annotated with why each was kept or rejected. Three fields per move:

| Field | Values | Description |
|-------|--------|-------------|
| `filter_status` | `"legal"`, `"illegal"`, `"building_collapse"`, `"psr"` | Which filter stage caught this move |
| `illegal_reason` | e.g. `"altitude"`, `"below-roof"`, `"elev-change srcAlt=..."`, `"cascade((2,0):altitude)"`, `"isMovementPossible"`, `""` | From `MoveStep.getIllegalReason()` — root cause for MOVE_ILLEGAL |
| `psr_probability` | `0.0`–`1.0` or `-1.0` | PSR success probability (`-1.0` if filtered before PSR check) |

**`illegalReason` values** (set in `MoveStep.java` during `compileMove()`):
- `"altitude"` — jump destination altitude exceeds jump MP
- `"below-roof"` — can't land below a building roof
- `"same-building"` — can't jump within same building
- `"elev-change srcAlt=N destAlt=N maxDown=N maxChange=N"` — elevation change exceeds limits
- `"isMovementPossible"` — generic `isMovementPossible()` failure (no specific sub-check identified)
- `"cascade(prevCoords:reason)"` — inherited illegality from a previous step in the path
- `""` — reason not captured (e.g. `isLegalEndPos()` failure, or move was legal)

**Architecture:**
```
MoveStep.compileMove()           →  sets illegalReason on MOVE_ILLEGAL
RLBotClient.enumerateLegalMoves() →  builds PreFilterMoveInfo(path, filterStatus, illegalReason, psrProb)
ObservationBuilder.writePreFilterMoves() →  serializes to JSON
Python format_mismatch_diagnostic()  →  consumes for diagnostic output
```

### `format_mismatch_diagnostic()` (Python)

**File:** `tests/sim_validation/test_legal_moves.py`

Produces rich diagnostic output explaining why legal moves disagree between sim and Java. Used in cross-validation test assertions (e.g. `test_val_downtown.py`).

```python
from tests.sim_validation.test_legal_moves import format_mismatch_diagnostic

diag = format_mismatch_diagnostic(result, obs, board)
# Returns multi-line string, or "" if no mismatches
```

**Inputs:**
- `result: LegalMoveResult` — from `validate_legal_moves()`
- `obs: dict` — raw Java observation (must contain `pre_filter_legal_moves` and `legal_moves`)
- `board: Board` — Python board for terrain context

**Output** (example):
```
=== Step 2 at (11,5,f=0) walk_mp=7 ===
  java=511 moves, sim=930 moves

  SIM-ONLY hexes (48) -- sim allows, Java rejects:
    (6,3) elev=0 terrain=BUILDING bldg=Medium cf=40 bldg_elev=5 | Java: building_collapse mp=5 jump=True | sim: mp=5 jump=True
    (8,2) elev=0 terrain=BUILDING bldg=Heavy cf=90 bldg_elev=9 | Java: not in Java pre-filter (unreachable by Java BFS)
    (8,3) elev=0 terrain=BUILDING bldg=Heavy cf=90 bldg_elev=9 | Java: illegal (altitude) mp=5 jump=True | sim: mp=5 jump=True
    ...and 38 more

  JAVA-ONLY hexes (2) -- Java allows, sim rejects:
    (10,3) elev=1 terrain=CLEAR | java: mp=4 f=2 jump=False
```

**Diagnostic categories for sim-only hexes:**
- **`building_collapse`** — sim's jump enumeration doesn't filter buildings where tonnage > CF
- **`illegal (reason)`** — Java's `isMovementPossible()` rejected the step (altitude, below-roof, etc.)
- **`psr (0.194 < 0.3)`** — PSR fall risk too high
- **`not in Java pre-filter`** — Java's pathfinder never reached this hex (unreachable by BFS)

## Princess AI Scoring Debug Logs

Each time the opponent (Princess) selects a move, the Java log emits a `[rl-princess-debug]` line with all scoring components for the **chosen** path. This is invaluable for comparing `princess.py` against Java's `BasicPathRanker.rankPath()`.

```bash
grep "rl-princess-debug" ../megamek/rl_java_9999.log
```

**Example output:**
```
[rl-princess-debug] entity=Trebuchet TBT-5S (Princess) dest=(13,4) facing=1 rank=-5.33
  successProb=1.0000 fallMod=0.00
  myFiring=11.34 myPhysical=0.00 damageExpTotal=11.34 dmgExpPath=0.00
  braveryMod=5.67 closestEnemyDist=2.00 aggressionMod=5.00
  facingDiff=0.00 facingMod=0.00
  herdingMod=6.00 movementMod=0.00
  friendsX=13 friendsY=4 friendsDist=0.0 utility=-5.33
```

**Field reference (maps to Java's `BasicPathRanker.rankPath()` scores):**

| Field | Java source | Formula |
|-------|-------------|---------|
| `successProb` | PSR success probability (1.0 = no fall risk) | Product of all piloting rolls |
| `fallMod` | `(1 - successProb) * fallShame` (500 default) | Subtracted from utility |
| `myFiring` | `calculateMyDamagePotential()` | `maxDamageAtRange × 0.42` (quick estimate) |
| `myPhysical` | `calculateMyKickDamagePotential()` | `kickDmg × hitProb` if adjacent |
| `damageExpTotal` | Sum of all enemy damage estimates | Firing × discount + kick + hazards |
| `dmgExpPath` | `calculateMovePathPSRDamage()` | Fall damage from PSR failures on path |
| `braveryMod` | `successProb × (firing + physical) × 1.5 - damageExpTotal` | Added to utility |
| `closestEnemyDist` | Hex distance to nearest enemy | Used for aggression |
| `aggressionMod` | `closestEnemyDist × 2.5` | Subtracted from utility |
| `facingDiff` | Hexsides off from optimal (after tolerance=1) | 0-2 range |
| `facingMod` | `50 × facingDiff` | Subtracted from utility |
| `herdingMod` | `distToFriends × 1.0` | In 1v1: distance to her friendly heat map's hot spot (`Game.princess_anchor`, `princess_heatmap.py`; none early in a game: 0) |
| `movementMod` | `TMM × (selfPreservation + favorHigherTMM)` | Usually 0 (enemies visible) |
| `friendsX/Y` | Ally centre / friendly hot spot | In 1v1: the heat map's hot spot (`Princess.getFriendlyHotSpot`), often her own hex |
| `friendsDist` | Distance from own current pos to friendsCoords | -1.0 if no friends (round 1) |
| `utility` | Final score = `-fall + bravery - aggr - herding + movement - facing` | Higher = better |

**Quick estimate mode**: `RLPrincess.useQuickDamageEstimate()` returns `true`, so all damage estimates use `maxDamageAtRange × 0.42` (approximate average hit probability) rather than weapon-by-weapon to-hit computation. `getMaxDamageAtRange` sums weapon damage for all weapons in range, ignoring firing arcs. Cluster weapons (SRM/LRM) contribute `rackSize` (missile count), not `rackSize × perMissileDamage`.

**Comparing Python vs Java**: Run a game, then side-by-side the Java log values with Python's `score_move()` output. The remaining divergences are typically in `closestEnemyDist` (enemy position reconstruction) rather than the scoring formula itself. See `tests/sim_validation/test_princess_behavior.py` for the automated comparison framework.

This logging is defined in `../megamek/src/megamek/client/bot/princess/Princess.java` in `calculateMoveTurn()`, right after `getBestPath()`.
