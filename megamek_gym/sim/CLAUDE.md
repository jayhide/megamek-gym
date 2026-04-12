# Python MegaMek Simulator

Pure-Python reimplementation of the MegaMek game engine for RL training. Replaces the Java bridge (JVM + TCP/JSON) with a direct Gymnasium env, eliminating all IPC overhead.

## Scope

Implements the subset of BattleTech rules exercised during RL training:
- **Matches**: 1v1 and 1vN (up to 4 opponents) on 16×17 hex boards
- **Units**: 5 mechs (20-50 tons) with full armor/weapons/ammo/crit tracking (see [Supported Units](#supported-units))
- **Boards**: 1 embedded (Woodland) + any MegaMek `.board` file (see [Supported Boards](#supported-boards))
- **Movement**: Walk, run, jump (terrain-ignoring, max(3, distance) heat, +3 to-hit), sprint (TacOps optional)
- **Combat**: Weapon firing with 12+ to-hit modifiers, hit location tables, damage cascade, cluster weapons (SRM/LRM), variable-damage weapons, AMS
- **Critical hits**: Engine, gyro, actuator, sensor, heat sink, ammo explosion, cockpit
- **Heat**: Generation, dissipation, water cooling, shutdown/startup, ammo cook-off
- **PSR/falls**: Elevation changes, damage-induced, gyro/hip/leg crits, mid-movement resolution
- **Opponent AI**: Princess AI (scoring-based move selection + heat-constrained weapon selection)
- **Physical attacks**: Kick and punch for Princess AI opponents (RL bot does not melee). Separate phase after firing, before heat. Kick damage = floor(tonnage/5), punch = ceil(tonnage/10). Missed kicks force attacker PSR; successful kicks force target PSR. Per-actuator damage tracking for TN modifiers and damage reduction.
- **Not implemented**: Charge/DFA attacks, club attacks, RL melee action space, aerospace, deployment choices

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
| `board.py` | Hex grid loaded from `.board` files via `Board.from_file()` or embedded data via `Board.from_embedded()`. Odd-column offset coords. Woodland embedded as default `BOARD` singleton. Terrain types: Clear, Light/Heavy Woods, Water (passable, depth-dependent MP cost), Rough (+1 MP), Building (enterable with type-dependent MP cost and PSR, LOS blocking), Road (clear terrain for bipedal mechs). Water depth parsed from board files (`water:N`), stored in `HexData.depth` and `Board._depth[x][y]`. Water movement costs: depth 1 = +1 MP extra, depth 2+ = +3 MP extra. Running into water is prohibited. **Bridge terrain**: parsed from board files (`bridge:LEVEL:EXITS;bridge_cf:CF;bridge_elev:ELEV`), stored in `HexData` fields and `Board._bridge_cf/elev/exits` arrays. Bridge hexes are passable from exit-matching directions (clear terrain cost), impassable from others (falls through to base terrain). `Board.collapse_bridge(x, y)` removes bridge data and rebuilds local cost tables. **Building terrain**: parsed from board files (`bldg_elev:H;building:TYPE:EXITS;bldg_cf:CF`), stored in `HexData` fields and `Board._bldg_cf/elev/type/exits` arrays. Building elevation uses climb mode ON (Java default for Meks): entity always on building roof. Short buildings (roof reachable, elev change ≤ 2) are passable with elevation change cost and PSR on entry (type modifier + distance modifier). Tall buildings (roof unreachable, elev change > 2) are impassable. No building type MP surcharge applies (that's climb-mode-OFF behavior). PSR failure causes collision damage (`ceil(CF/10)`). Building takes `ceil(tonnage/10)` CF damage on any entry. Buildings with CF < unit tonnage are filtered from legal moves (collapse prevention). `Board.damage_building(x, y, dmg)` reduces CF and triggers `collapse_building()` if CF reaches 0 (removes building, sets terrain to RUBBLE with +1 MP cost, rebuilds cost tables, increments `_terrain_generation`). Block LOS based on building height (`hex_elev + bldg_elev`); collapsed buildings (now rubble) no longer block LOS — the `LosTable` is recomputed on-demand when `_terrain_generation` changes. CNN channel 5 encodes building height; CNN channel 29 encodes rubble presence. **Precomputed hex tables**: `Board._dist_table` and `Board._bearing_table` precompute hex distance and bearing for all 73,984 hex pairs at board init (~50ms one-time), enabling O(1) lookups via `Board.hex_distance(x1,y1,x2,y2)` and `Board.hex_bearing(x1,y1,x2,y2)`. Used by Princess scoring and observation flattening for ~2.4x throughput improvement. **Board isolation**: `Board.snapshot()` creates a mutable copy sharing only immutable data (`neighbor_table`, `_hexes`, `_dist_table`, `_bearing_table`) — `Game.reset()` snapshots the pristine board each game so collapses don't leak between parallel games. Simplification vs Java: no PSR on rubble entry (Java calls `Entity.checkRubbleMove()`). **Road terrain**: parsed from `road:LEVEL:EXITS`, mapped to `Terrain.ROAD`. Zero mechanical impact for bipedal mechs (same as clear). CNN channel 6 encodes road presence. |
| `unit.py` | `UnitTemplate` (static data) + `Unit` (mutable game state). TBT-5S hardcoded. Hit location tables, cluster hit table, damage transfer map. `WeaponData.slots` for crit weighting. Per-location `heat_sink_slots`, `jump_jet_locations` from MTF data. `has_hand` for crit absorbers. |
| `movement.py` | Move enumeration (default: deque-relaxation port of Java's `LongestPathFinder`; also has BFS). Tracks walk vs run paths, PSR probability filtering (< 0.3 = rejected). Pre-computed neighbor table. |
| `los.py` | Geometric hex-line LOS algorithm ported from Java's `IdealHex`/`Coords.intervening()`. `LosTable` precomputes LOS, terrain modifier, and partial cover for all pairs once (~2.3s), cached across resets. |
| `firing.py` | `compute_to_hit()` (gunnery + range + movement + TMM + terrain + partial cover + heat modifiers), `roll_hit_location()` (front/left/right/rear tables), `apply_damage()` (armor → internal → transfer → crits). Reuses `in_firing_arc_with_twist()` from `reward.py`. |
| `melee.py` | Physical attack resolution: `can_kick()`/`can_punch()` eligibility, `compute_kick_tn()`/`compute_punch_tn()` to-hit, `kick_damage()`/`punch_damage()`, `select_best_physical()` (Princess AI decision), `resolve_physical_attack()`. Hit location tables use 1d6 (kick→legs, punch→upper body). Reuses `apply_damage()` from `firing.py`. |
| `heat.py` | Walking = +1 heat, running = +2 heat, weapon heat per weapon, engine damage = +5 heat per engine hit per turn. Dissipate = min(heat, sinks + water_bonus). Water cooling bonus: depth 2+ or prone in water = min(6, sinks); standing in depth 1 = min(6, leg_heat_sinks). Shutdown check at 14+ heat (TNs match Java's `HeatResolver`: 14→4, 18→6, 22→8, 26→10, 30→12). Ammo explosion at 19+ (roll < tn: 19→4, 23→6, 28→8, matching Java's convention). |
| `princess.py` | Ports Java's `BasicPathRanker.rankPath()` formula for 1v1: `utility = -fallMod + braveryMod - aggressionMod - herdingMod - facingMod`. Uses Java's default behavior weights and quick damage estimate (maxDmgAtRange × 0.42). Herding = distance to own current position × 1.0 (self-herding in 1v1). |
| `firing.py::select_weapons_under_heat()` | Heat-constrained weapon selection for Princess AI opponents. Simplified port of Java's `FireControl.calcFiringPlansUnderHeat()`: computes heat budget (effective_sinks - current_heat - movement_heat + 5), greedily selects weapons by damage/heat efficiency, applies overheat disutility (5.0 per point over budget). Both RL and Princess units use heat-constrained weapon selection via `select_weapons_under_heat()`. |
| `game.py` | Round loop: initiative roll → movement (loser first) → simultaneous firing → physical attacks → heat → end checks. Caches RL legal moves between `_build_observation()` and `step()`. |
| `env.py` | `MegaMekSimEnv(gymnasium.Env)` — drop-in replacement for `MegaMekEnv`. Same obs/action spaces, reuses `observation.py` and `reward.py`. |

## Performance

- **153 steps/sec** (vs ~20 SPS with Java bridge — 7.5x speedup)
- **5ms resets** (vs 500ms persistent / 3300ms cold with Java)
- **0.7s** one-time LOS table precomputation (amortized across all games)
- No JVM, no TCP, no subprocess overhead

## Compatibility

Produces the same observation dict format as Java's `ObservationBuilder`, so:
- `observation.py::flatten_observation_hierarchical()` works unchanged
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
| `board` | `"Map Set 6/16x17 BattleForce 2"` | Board name (see [Supported Boards](#supported-boards)) |
| `rl_unit` | `"Commando COM-2D"` | RL agent mech — must be in `UNIT_TEMPLATES` (see note below) |
| `opponent_unit` | same as `rl_unit` | Opponent mech(s), string or list of strings |
| `num_opponents` | `1` | Number of opponent units (1-4) |
| `max_game_rounds` | `50` | Truncate game after this many rounds |
| `allow_sprint` | `false` | Enable TacOps sprint (2× walk MP, +3 heat, no firing) |
| `firing_mode` | `"heuristic"` | `"heuristic"` (closest enemy) or `"agent_target"` (agent picks) |
| `jump_mode` | `"heuristic"` | `"heuristic"` (auto-pick walk/jump) or `"action"` (agent picks mode) |

**Deployment:**

| Option | Default | Description |
|--------|---------|-------------|
| `rl_fixed_coords` | `null` | Fixed deploy hex `[x, y]` for RL unit |
| `opponent_fixed_coords` | `null` | Fixed deploy hex(es) for opponent(s) |
| `randomize_start` | `false` | Randomize deploy hex within zone each game |
| `swap_start_sides` | `false` | Randomly swap RL/opponent deployment zones |
| `deploy_axis` | `"ns"` | `"ns"` (north/south) or `"ew"` (east/west) deployment |

**Observation/action:**

| Option | Default | Description |
|--------|---------|-------------|
| `use_cnn` | `true` | CNN spatial board encoding (recommended) |
| `action_space_type` | `"hierarchical"` | Only `"hierarchical"` supported with sim backend |
| `max_destinations` | `100` | Cap on destinations in hierarchical action space |
| `cnn_embed_dim` | `64` | CNN spatial embedding dimension |

**Reward:**

| Option | Default | Description |
|--------|---------|-------------|
| `reward_mode` | `"actual"` | `"actual"` (HP deltas) or `"expected"` (P(hit)×damage) |
| `draw_penalty` | `0.5` | WinLoss penalty for draws/truncation (0.0-1.0) |

> **Note:** The `config.py` default `rl_unit="Commando COM-2D"` is a Java-only unit not in `UNIT_TEMPLATES`. The standard training config `configs/default.yaml` overrides this to `"Trebuchet TBT-5S"`. Always use a YAML config or explicitly set `rl_unit` to a supported unit when using the sim backend.

## Known Simplifications vs Java MegaMek

- **Critical hits**: Slot-weighted random selection matching Java's numbered critical slot table. Each item appears once per crit slot it occupies (e.g. AC/20 = 10 entries in pool). Weapon `slots` field in `WeaponData`, system slot counts from Java source (gyro=4, engine CT=6, engine side=0/2/3, sensors=2, life_support=2/1, cockpit=1, all actuators=1 each). Per-location heat sink and jump jet crit slots from MTF data (`heat_sink_slots`, `jump_jet_locations` on `UnitTemplate`). Hand actuators included as no-op crit absorbers for correct probability weighting. Leg actuators individually tracked (hip, upper_leg, lower_leg, foot — each 1 slot). Jump jet destruction reduces jump MP by 1 per destroyed JJ. Crit roll uses TW table (8-9=1 crit, 10-11=2, 12=3 or head blown off). Through-armor crits (TAC) on hit location roll of 2 grant 1 guaranteed crit. Head crits include cockpit (kills pilot), sensors, life support. Heat sink crits in any location with extra sinks (from `heat_sink_slots`). DHS destruction removes `dhs_slots` worth of crit slots from the location pool. Ammo explosion damage uses actual per-round weapon damage (not hard-coded).
- **Princess AI**: Uses Java's `BasicPathRanker` formula: `utility = -fallMod + braveryMod - aggressionMod - herdingMod - facingMod`. Each opponent evaluates independently against the RL unit. **Multi-unit coordination** matches Java: move ordering uses `distance_to_enemy / max_speed` (far/slow units move first, matching `Princess.calculateMoveIndex()`); friends-center excludes the moving unit (matching `calcAllyCenter()`), returning `None` for 1v1 (herding=0); friendly stacking prevention blocks ending on teammate hexes. Two evaluation paths matching Java: `evaluateMovedEnemy` (terrain LOS, actual positions, 0.42 discount, includes kick if adjacent) and `evaluateUnmovedEnemy` (forward arc check instead of LOS, closest-reachable-hex range approximation via `max(1, dist - run_mp)`, no LOS for enemy damage, 0.25 discount, flank kick if enemy can reach adjacent). Cluster weapons use rackSize (not full effective damage) and `getMaxDamageAtRange` ignores firing arcs, matching Java. **Remaining gaps vs Java**: crowding tolerance (anti-bunching penalty for nearby units — only matters with 5+ units), self-preservation modifier, movement modifier. **Heat-constrained weapon selection**: `select_weapons_under_heat()` in `firing.py` is a simplified port of Java's `FireControl.calcFiringPlansUnderHeat()` — computes heat budget (effective_sinks - current_heat - pending_movement_heat + 5), greedily selects weapons by damage/heat efficiency, applies `OVERHEAT_DISUTILITY = 5.0` per point over budget. Prevents Princess-controlled mechs (especially jump-capable ones like Jenner JR7-D) from alpha-striking themselves into ammo explosions. RL agent fires all weapons (learns heat management through movement choices). Remaining gap vs Java: Java iterates through all heat levels building optimal plans per level; sim uses greedy single-pass selection.
- **LOS**: Ported from Java's `IdealHex`/`Coords.intervening()` geometric intersection algorithm. 0% mismatch vs Java on tested boards.
- **PSR / mid-movement falls**: The sim models mid-movement falls from PSR failures. Each move dict stores the full hex path traversed during enumeration. During move execution in `game.py`, `_resolve_movement_psrs()` walks the path hex-by-hex and rolls PSR for water entry. On the first failure: the unit falls at that hex (prone, random facing via 1d6), takes fall damage (`tonnage // 10 * (fall_height + 1)`, where fall_height is the elevation drop for downhill or 0 for uphill/flat), and attempts automated recovery — if enough remaining MP (>= 2), rolls a stand-up PSR, and on success walks greedily toward the original destination with remaining MP (walk only, no running after a fall). This replaces the previous atomic model. Paths with <30% cumulative PSR success are still pre-filtered during enumeration. **Elevation PSR**: In Java, elevation changes only trigger PSR when the hex has explicit cliff terrain (`hasCliffTopTowards()`), not for any 2-level elevation difference. None of the currently supported boards have cliff terrain, so no elevation PSR is applied during movement enumeration or execution. If cliff terrain support is added in the future, PSR checks should be gated on a per-hex cliff flag. Remaining simplifications vs Java: no skid PSR, no terrain-based PSR for rubble/ice (water PSR is implemented), no cliff terrain support, fall damage applied to a single random front-hit location rather than potentially multiple locations.
- **Damage-induced falls**: Implemented via a pending PSR queue on Unit. Three triggers: (1) 20+ damage in a phase — PSR with modifier `damage // 20`; (2) gyro crit — first hit PSR +3, second hit (destroyed) automatic fall; (3) hip actuator crit PSR +2, leg actuator crit PSR +1. Leg destruction also queues automatic fall (with fall damage + facing randomization, replacing the old direct `prone = True`). PSRs are resolved after firing via `Game._resolve_pending_psrs()` which handles cascading (fall damage can trigger crits that queue more PSRs). Weight class modifier not used (TAC OPS optional rule).
- **Ammo explosion from crits**: Simplified (full bin explodes at once)
- **Ammo explosion from heat**: Fixed — uses Java's `roll < tn` convention with correct TNs (19→4, 23→6, 28→8). Cross-validated via `TestAmmoExplosionTN` boundary and statistical tests.
- **Starting facing**: Computed toward opponent using `hex_bearing`, matching Java's `Coords.direction()`
- **Building terrain**: Building elevation uses climb mode ON (Java default for Meks, `GUIPreferences.java:583`): entity always on building roof (`hex_elev + bldg_elev`). Short buildings (roof reachable, elev change ≤ 2) are passable with normal elevation change cost (+1 MP per level). Tall buildings (roof unreachable, elev change > 2) are impassable. No building type MP surcharge applies (that's climb-mode-OFF behavior). The threshold 2 is `Mek.getMaxElevationChange()` for bipedal mechs. PSR on entry with building type modifier (Light=+0, Medium=+1, Heavy=+2, Hardened=+5) plus distance modifier (3-4 hexes=+1 through 25+=+6), matching `Entity.rollMovementInBuilding()`. Building takes `ceil(tonnage/10)` CF damage on every entry; PSR failure additionally deals `ceil(CF/10)` collision damage to the unit. Buildings that would collapse under unit weight (tonnage > CF) are filtered from legal moves during enumeration, matching Java's `RLBotClient.willBuildingCollapse()`. `Board.damage_building()` tracks CF reduction; `collapse_building()` removes the building on CF=0, converting the hex to rubble terrain (+1 MP, CNN channel 29). Simplifications vs Java: no building exit direction checks (each hex treated independently), no building cover modifier for firing, no hangar/fortress variants, no PSR on rubble entry.
- **Road terrain**: Roads are mechanically identical to clear terrain for bipedal mechs. In Java, only tracked/wheeled/hover vehicles get a +1 MP road bonus. Pavement terrain (ID 12 in Java) is not separately parsed — both map to `Terrain.ROAD`.
- **Water terrain**: Passable with depth-dependent MP costs (depth 1: +1 extra, depth 2+: +3 extra). Running into water is prohibited (pathfinder sets `run_blocked` flag). Water PSR on entry: depth 1 = modifier -1, depth 2 = 0, depth 3+ = +1. Water partial cover: +1 to-hit for targets standing in depth 1+ water. Water heat cooling: depth 2+ or prone in water grants `min(6, effective_heat_sinks)` extra dissipation; standing in depth 1 grants `min(6, leg_heat_sinks)` (0 for TBT-5S). CNN observation channel 3 encodes water depth. Simplifications vs Java: no drowning mechanics (prone in deep water), no submerged weapon restrictions, no ice mechanics, no terrain-based water level changes.
- **Bridge terrain**: Parsed from board files with 3 components: `bridge:LEVEL:EXITS`, `bridge_cf:CF`, `bridge_elev:ELEV`. Bridges are passable from exit-matching directions (treated as clear terrain for MP cost, using bridge surface elevation for elev diffs). Pathfinder blocks movement onto bridges that would collapse under unit weight (tonnage > CF), matching Java's `BoardEdgePathFinder` weight check. Bridge collapse in `_resolve_movement_psrs()`: removes bridge, applies fall damage, unit ends up in base terrain (e.g., water). CNN observation channel 4 encodes bridge presence. Simplifications vs Java: no walking under bridges (bridge_elev > 0 clearance), no bridge damage from weapons, no multi-unit weight accumulation, no bridge repair. BattleForce 2 bridge (CF=40) always collapses under Trebuchet (50t) — pathfinder blocks it.

## Supported Units

Five mechs are defined in `unit.py::UNIT_TEMPLATES`. All have gunnery 4 / piloting 5.

| Unit | Tons | Walk/Run/Jump | HS | Weapons | Notes |
|------|------|---------------|-----|---------|-------|
| Trebuchet TBT-5S | 50 | 5/8/— | 18 | 3× ML, 2× SRM-6 | Default training unit |
| Preta C-PRT-O Invictus | 45 | 6/9/— | 11 (DHS) | Snub-Nose PPC, Light PPC | Small cockpit (+1 piloting), AMS, no RA lower arm |
| Hunchback HBK-4G | 50 | 4/6/— | 13 | AC/20, 2× ML, SL | 4 leg heat sinks |
| Locust LCT-1V | 20 | 8/12/— | 10 | ML, 2× MG | No arms quirk |
| Jenner JR7-D | 35 | 7/11/5 | 10 | 4× ML, SRM-4 | Jump-capable, no arms quirk |

**Adding a new unit**: Add a `UnitTemplate` to `unit.py::UNIT_TEMPLATES` with armor, weapons, and ammo data, then pass the unit name to `MegaMekSimEnv(rl_unit="New Unit Name")`. For correct crit probabilities, also set `WeaponData.slots` for multi-slot weapons, `heat_sink_slots` (per-location extra HS crit slots from the unit's MTF file), `jump_jet_locations` (per-location JJ slots), `has_hand`, `engine_side_slots` (0/2/3 for standard/light/XL), and `dhs_slots` (1 for single HS, 3 for IS DHS). Extract these from the unit's `.mtf` file in `megamek/data/mekfiles/unit_files.zip`.

## Supported Boards

The canonical list is `SUPPORTED_BOARDS` in `megamek_gym/sim/board.py`. Add new boards there; config validation warns if a sim-backend board is not in the list, and `test_val_board.py` automatically validates all listed boards against Java.

Any MegaMek `.board` file can be loaded by setting `board` in config; the `LosTable` recomputes automatically.

| Board | Source | Key Terrain | Notes |
|-------|--------|-------------|-------|
| Map Set 6/16x17 Woodland | Embedded (`Board.from_embedded()`) | Light/heavy woods, elevation 0-2 | Default. Max adj elev diff = 1 (no cliff PSR) |
| Map Set 3/16x17 Desert Mountain 2 | File-based | Rough, high elevation variation | Requires `megamek_dir` pointing to MegaMek checkout |
| Map Set 6/16x17 BattleForce 2 | File-based | Water, bridges (CF=40) | Requires `megamek_dir`. Bridge collapses under 50t+ mechs |
| Map Set 6/16x17 City (Downtown) | File-based | Buildings (light/medium/heavy), roads | Requires `megamek_dir`. Buildings enterable with PSR |
| Grasslands BattleMats/32x17 Grasslands C BattleMat | File-based | Light/heavy woods, rough | Requires `megamek_dir`. 32×17 (non-default dimensions) |

**Supported terrain types** (from `Terrain` enum and `SUPPORTED_TERRAINS` set in `board.py`): Clear, Light Woods (+1 MP, +1 cover), Heavy Woods (+2 MP, +2 cover), Water (depth-dependent MP/PSR/cooling), Rough (+1 MP), Building (enterable, type-dependent MP/PSR, blocks LOS, CNN channel for height), Road (clear terrain for bipedal mechs, CNN channel for awareness), Rubble (+1 MP, created when buildings collapse, CNN channel for presence). The `test_val_board.py::TestSupportedTerrainTypes` test validates that every supported board contains only these terrain types.

**Adding new terrain types**: (1) Add to `Terrain` enum in `board.py`, (2) update `_parse_terrain()` to recognize the board file string, (3) update `_hex_mp_cost()` with movement cost, (4) add a CNN channel in `observation.py` (increment `BOARD_CHANNELS`).

## Cross-Validation Against Java MegaMek

The purpose of sim validation testing is to identify **all** gaps between the Python sim and Java MegaMek, then close those gaps by making the sim more accurate. Tests should be strict — they must not be lenient or accept known divergences as "good enough." If a test reveals a mismatch, the correct response is to fix the sim (or, rarely, the test), not to loosen tolerances or add exceptions. The sim's value as a training environment depends on faithfully reproducing Java MegaMek's behavior.

### Testing patterns

**Validate against Java directly.** The Java MegaMek implementation is the ground truth. Always compare sim behavior against actual Java game output — not against hand-written expected values or assumptions about how the rules work. This is the best way to prevent sim divergence from the original engine. Use the `collector.py` / `dual_collector.py` infrastructure to run a Java game and capture per-step traces, then reconstruct sim state from those traces and compare.

**Prefer deterministic tests over stochastic ones.** Implement scripted mech behaviors (fixed movement waypoints, specific weapon loadouts, forced positions) to reliably produce the interaction you want to test. Mock RNG (`Game._rng`) when necessary to force specific dice outcomes (e.g., guaranteed hits, specific hit locations, crit rolls). A test that deterministically produces a gyro crit and checks the resulting PSR is far more valuable than one that runs many games hoping a gyro crit happens naturally.

**Avoid slow multi-game statistical tests.** Do not spin up numerous games to fish for a particular event or test statistical distributions. These make the test suite slow and flaky. If you need to test a rare event (e.g., ammo explosion from heat), use deterministic state injection: set the unit's heat to the threshold, mock the dice roll, and verify the outcome directly. Reserve statistical tests (Tier 3) only for properties that genuinely cannot be tested any other way, and keep them out of the default test run.

Run `validate_sim.py` to compare the Python sim against a live Java MegaMek game:

```bash
# All tiers (requires Java MegaMek)
poetry run python validate_sim.py --megamek-dir ../megamek

# Tier 1 only (deterministic: board, unit, LOS, legal moves, distances, to-hit)
poetry run python validate_sim.py --megamek-dir ../megamek --tier 1 --verbose

# Tier 2 only (damage/heat consistency via armor deltas)
poetry run python validate_sim.py --megamek-dir ../megamek --tier 2 --random-actions --max-rounds 15

# Single test
poetry run python validate_sim.py --megamek-dir ../megamek --only legal_moves --verbose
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

**Early termination**: If a game ends mid-round (unit destroyed during firing), only completed phases appear in `phase_snapshots`. Always check for key presence before accessing.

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

### Current status (known divergences)

- **LOS**: 0% mismatch rate. Ported Java's geometric hex-line tracing algorithm (`IdealHex.isIntersectedBy()` cross-product test + `Coords.intervening()` neighbor walk). Divided-line detection via `degree % 60 == 30`, triplet evaluation matching `losDivided()`, adjacency via actual hex distance. LosTable precomputation ~2.3s (up from ~0.7s with the old cube-coordinate interpolation).
- **Legal moves**: Two algorithms available via `algorithm` parameter in `enumerate_moves()`:
  - **`"deque"`** (default): Faithful port of Java's `LongestPathFinder` with lazy Pareto-deque relaxation. Key features: **lazy relaxation** matching Java's `AbstractPathFinder.run()` (candidates relaxed at pop time, not at generation time); separate forward and backward passes (backward limited to walk MP, matching Java's `BackwardStep.setRunProhibited(true)`); backward movement blocked across elevation changes (matching `MoveStep.isMovementPossible()`); per-pass walk/run dedup matching Java's `addWalkAndRunPaths`; turn constraints matching Java (no opposite turn, max 3 consecutive); **enemy-hex blocking** during pathfinding matches Java's `MovePathLegalityFilter` → `isMovementPossible()` (Mechs cannot enter enemy-occupied hexes, preventing exploration through the enemy); stacking filter at output prevents ending on enemy hex (defense-in-depth). FIFO insertion counter for PQ tie-breaking approximates Java's `PriorityQueue` binary heap ordering for comparator-equal entries. ~2.1ms/call.
  - **`"bfs"`**: Multi-objective BFS, forward-only. Fast (~1.0ms/call), ~97% hex match vs Java.
  - **Deque match rate**: **100% for standing moves, 100% for prone moves on clean entity state**. Mismatches only occur on "partial-move" steps — when Java gives a prone entity a second movement turn in the same round after a mid-movement fall (PSR failure). In that case, the entity has accumulated state (`mpUsed > 0`, `movedBackwards=true`) that restricts its available moves. Python always enumerates from a clean state (`mpUsed=0`) because the sim doesn't model mid-movement falls (see PSR simplification above). These steps are detected by `mp_used > 0` in the observation and skipped during cross-validation. **Zero java-only hexes** (Python never misses a move Java finds). PSR triggers match Java's `SharedUtility.doPSRCheck()`: no false triggers for running-in-heavy-woods or forward-elevation-change (these are server-side enforcement only, not in pre-movement PSR). Standing-still emits only the original facing (matching Java's empty `MovePath`). GET_UP costs 2 MP (matching `GetUpStep.java`, not `ceil(walk/2)`).
  - **Prone (deque)**: Models Java's `hasJustStood` free-turn chain: starts from a single facing (the entity's current facing) and chains through free turns with proper turn constraints (no opposite turn, max 3 consecutive). The `_STEP_JS_TURN_LEFT/RIGHT` step types track the "just stood" state (free turns until first FORWARD). This replaces the previous all-6-facings seed, which missed turn constraints on the opposite facing (3 turns away, at max consecutive) causing sim-only divergence.
  - **`_apply_move_legality_filter()`**: Post-filter matching `MoveStep.compileIllegal()` edge cases for damaged units: gyro destroyed (2 hits) restricts to turn-one-hex-side when prone or stand-still when standing; both arms + leg destroyed prevents standing up. Also, Java's `shutdown` status is now reported in observations, preventing move enumeration for shut-down Mechs.
  - **PSR fall tolerance**: Both algorithms compute cumulative PSR for water entry and filter paths with `success_probability < 0.3`, matching Java's `getMovePathSuccessProbability() < FALL_TOLERANCE`. Elevation changes do NOT trigger PSR (only cliff terrain does, which no current board has). The GET_UP PSR is excluded (matching Java's skip of "getting up" rolls).
  - **Path storage**: Each move dict includes a `"path"` field — a tuple of `(x, y)` hexes entered via FORWARD steps during BFS/deque enumeration. Used by `game.py` to walk the path hex-by-hex for PSR fall resolution. Paths are short (typically 3-5 hexes for Trebuchet).
  - **`max_moves` cap removed**: `enumerate_moves()` returns all paths; truncation for the RL observation space is handled by the env layer (`config.max_legal_moves`).
  - Leg actuator damage reduces MP matching Java's `BipedMek.getWalkMP()` (hip = halve MP, each non-hip actuator crit = -1 MP).
- **Firing**: `compute_to_hit()` includes base gunnery, range modifier, min range penalty, attacker movement (+1/+2 walk/run), TMM, heat gunnery modifier, terrain (intervening + target woods with elevation gating), partial cover (+1 when intervening hex adjacent to target has elevation == target height, precomputed in `LosTable`), attacker prone (+2, leg weapons impossible), target prone (-2 adjacent / +1 at range), target immobile (-4), arm actuator damage (shoulder +4, upper/lower arm +1 each), sensor damage (+2 per sensor hit). `resolve_firing()` blocks all fire when sensors are destroyed (2+ hits) and enforces prone arm restriction (biped can only fire arm weapons from one arm when prone). Validated against Java's `WeaponAttackAction.toHit()` via `firing_report` telemetry. Known gaps: rare arc edge cases.
- **PSR/Falls**: Cross-validated via deterministic state injection: `gyro_destroyed_trace` (both units gyro_hits=2, reduced limb armor) validates that PSR triggers cause falls when gyro auto-fails, `hip_damaged_trace` validates MP halving from hip actuator damage. `test_psr_falls.py` checks: every fall has a valid trigger, combat gyro destruction causes fall, stand-up requires sufficient MP, and fall events occur in damaged traces. Known limitation: observation deltas span multiple sub-phases, so single-phase damage (20+ PSR trigger) can't be accurately isolated from total step damage.
- Board, unit template, distances, to-hit components, damage consistency, heat consistency all **pass**.

### Roll log (deterministic outcome validation)

The Java bridge reports actual dice roll outcomes via a `roll_log` field in each observation. This enables **exact** cross-validation of stochastic mechanics — instead of just checking consistency bounds, tests can verify the sim produces identical outcomes given the same roll values.

**Architecture:**

```
WeaponHandler.handle()          ──→  RollLog.recordWeaponAttack(...)
MissileWeaponHandler.handle()   ──→  RollLog.recordWeaponAttack(...)
  ↓
ObservationBuilder.writeRollLog()  ──→  serialize to JSON + clear
  ↓
Python observation["roll_log"]  ──→  validate / replay
```

- **`RollLog.java`** (`../megamek/src/megamek/client/bot/rl/`): Static collector enabled per-game by `RLGameRunner`. Records structured outcomes from weapon resolution. Thread-safe (volatile flag, synchronized lists). Cleared after each observation serialization.
- **`ObservationBuilder.writeRollLog()`**: Serializes all recorded outcomes into the observation JSON, then clears the log.
- **`WeaponHandler.java`** + **`MissileWeaponHandler.java`**: Instrumented to call `RollLog.recordWeaponAttack()` after hit/miss determination. Captures attacker/target IDs, weapon name/index, to-hit TN, actual 2d6 roll, hit/miss, damage per hit, and cluster hits.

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
    "hit_locations": [],
    "psrs": [],
    "heat_checks": [],
    "physical_attacks": [],
    "initiative": null
  }
}
```

**What's implemented (Phase 1):**
- Weapon attack to-hit rolls and hit/miss outcomes for all weapon types (energy, ballistic, missile)
- Validated via `test_roll_log.py` → `TestRollLog` in `test_val_combat.py`

**What's not yet implemented (Phase 2+):**
- Hit location rolls (requires instrumenting `Mek.innerRollHitLocation()` or `TWDamageManager`)
- Critical hit rolls (requires instrumenting `TWGameManager.criticalEntity()`)
- PSR rolls (requires instrumenting PSR resolution in `TWGameManager`)
- Heat shutdown/startup/ammo explosion rolls (requires instrumenting heat resolution)
- Initiative rolls (requires instrumenting `TWPhasePreparationManager`)
- Physical attack rolls (requires instrumenting physical attack resolution)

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

**Important:** The `roll_log` only contains data when weapons actually fire. Traces using `firing_strategy="none"` (the dual_collector default) will have empty `weapon_attacks` arrays. Use traces with `firing_strategy="naive"` (e.g., `damaged_patrol_trace`, `heated_patrol_trace`) to get weapon attack data.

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
| `herdingMod` | `distToFriends × 1.0` | In 1v1: dist to own position (self-herding) |
| `movementMod` | `TMM × (selfPreservation + favorHigherTMM)` | Usually 0 (enemies visible) |
| `friendsX/Y` | Median friendly position | In 1v1: the unit's own current position |
| `friendsDist` | Distance from own current pos to friendsCoords | -1.0 if no friends (round 1) |
| `utility` | Final score = `-fall + bravery - aggr - herding + movement - facing` | Higher = better |

**Quick estimate mode**: `RLPrincess.useQuickDamageEstimate()` returns `true`, so all damage estimates use `maxDamageAtRange × 0.42` (approximate average hit probability) rather than weapon-by-weapon to-hit computation. `getMaxDamageAtRange` sums weapon damage for all weapons in range, ignoring firing arcs. Cluster weapons (SRM/LRM) contribute `rackSize` (missile count), not `rackSize × perMissileDamage`.

**Comparing Python vs Java**: Run a game, then side-by-side the Java log values with Python's `score_move()` output. The remaining divergences are typically in `closestEnemyDist` (enemy position reconstruction) rather than the scoring formula itself. See `tests/sim_validation/test_princess_behavior.py` for the automated comparison framework.

This logging is defined in `../megamek/src/megamek/client/bot/princess/Princess.java` in `calculateMoveTurn()`, right after `getBestPath()`.
