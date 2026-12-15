# Unit elevation as explicit state, behaviour unchanged (buildings step B1)

> **Bottom line** — *Unit elevation as explicit state (buildings step B1)* · kind `sim-port` · verdict `confirmed`
> **Q:** Can the sim carry each unit's elevation as state, set wherever a position is set, without a single game changing?
> **A:** Yes: elevation stored and read through one accessor, every game hash identical in both pathfinder forms and every Java-corpus result unchanged. Groundwork for units inside buildings.

Date: 2026-11-29 · Status: **concluded** — every game unchanged
Git: megamek-gym branch `unit-elevation` from master `355e11c` with `bridge-fields` (`4b204c6`) merged
(`a291b59`); implementation `0312b81`. No megamek change. Not deployed.

Step **B1** of the [buildings and paved-boards scope](2026-11-29-buildings-and-paved-boards-scope.md), on the
instruments of [bridge fields](2026-11-29-bridge-fields-and-breach.md) (B0).

## Question and rule

Can the sim carry a per-unit elevation (Java `Entity.getElevation()`: above the level of the hex) as state, set
wherever a position is set and read through one accessor, **without one game changing** — and how far is that
state from Java's per state class today?

Decision rule (the assignment's, fixed before the code): accepted only if

- `game_hash.py check` is IDENTICAL against the committed references (`tests/data/game_hashes.json`,
  `game_hashes_long.json`) in both pathfinder forms;
- every Java-corpus comparator result equals the pre-change sim's (megamek `ce1c938d5f` corpus);
- a test walks every position-setting code path and finds the elevation set;
- unit and validation suites show nothing new; no existing test changed; per-step time within ±2 %.

Any switch of a reader that is not output-identical is not made; the reader stays on its own convention and goes
on the worklist.

## What was built

`megamek_gym/sim/elevation.py` (new) and two fields + one method in `unit.py`:

| | |
|---|---|
| `Unit.elevation: int`, `Unit.elevation_at: tuple` | the elevation and the hex it was set for |
| `Unit.place(x, y, elevation)` | the one way position and elevation are set together (needs no board: a later step passes the skid's / Java's value) |
| `elevation.hex_elevation(board, x, y)` | where a move puts a mek in a hex: the deck, else the roof (the hex's own `bldg_elev`), else the bottom of the water. The single definition of what were `los._mek_elevation` and `princess_longrange.unit_elevation` (both now aliases). For hypothetical positions |
| `elevation.place(unit, board, x, y)` / `settle(unit, board)` / `settle_hex(units, board, x, y)` | seat a unit where its hex implies; re-seat after the terrain under it changed |
| `elevation.unit_elevation(unit, board)` | **the accessor**: the stored value while the unit is on the hex it was set for, else `hex_elevation` of the hex it is on |
| `elevation.base_level(unit, board)` | hex level + elevation (Java `hex.getLevel() + getElevation()`) |
| `elevation.legacy_los_height(unit, board)` | the line-of-sight / fire convention, kept: level + elevation + height, **except on a building hex: surface + 1** |
| `MEGAMEK_CHECK_ELEVATION=stale` / `hex` | checker mode of the accessor (read at import): raise on a unit whose position was set without `place`; `hex` also on a stored value the hex does not imply (the B1 invariant) |

Why the stored value carries its hex. Test fixtures, tools, the reconstruction of Java states and the reply
oracle's ghosts assign `unit.x` / `unit.y` directly (hundreds of sites). A plain field would be stale after each of
them; a property on `x` / `y` would slow every read of a position. With `elevation_at` a directly assigned
position reads the hex's elevation (what a move there gives), a seated unit reads its state, and the checker mode
proves that the *game* never relies on the fallback: both hash references replay IDENTICAL with
`MEGAMEK_CHECK_ELEVATION=hex` (every read in 360 whole games found a seated unit at exactly the hex-implied
value).

### Position setters (all seat the unit)

| Path | Where |
|---|---|
| deployment / reset | `game.py:232`, `:241` (`Game.reset`; the env's random and fixed starts go through it; the sim has no RL-chosen deployment — that is a Java-bridge option) |
| move, no fall | `game_movement.py:736` |
| jump | `game_movement.py:671` |
| fall (failed piloting roll mid-move, bridge collapse, skid's drop, end-of-phase rolls, in place) | `game_psr.py:211` (`_apply_fall`) |
| walk after a fall and get-up | `game_movement.py:276`, `:622` |
| skid, every hex | `game_movement.py:460` (off the board: the unit stays seated in its last hex, destroyed) |
| building collapse under a unit (absorbed fire) | `firing.py:1248-1249` (`settle`: left standing on the rubble at 0, as before) |
| building collapse by a skid's charge, a unit on the roof | `game_movement.py:448-449` (`settle_hex`) |
| hull breach destroys the unit mid-move (master d7cdfd5; seated in the merge) | `game_movement.py:317` (`place_unit`; `test_unit_elevation.py::test_breach_death_mid_move`; every other `.x` / `.y` write is held to a seat by `TestNoUnseatedPosition`, an AST scan of `megamek_gym/sim` with its exceptions listed) |
| bridge collapse under the mover | `game_movement.py:165-181` → `_apply_fall` after the collapse (−depth) |
| `Game.clone` | deep copy of the units (state and its hex) |
| reply-oracle ghosts | `reply.py:104-106`: elsewhere = that hex's; at the unit's own hex the unit's state |

The sim has no displacement of one unit by another (skid into a unit stops short; charge / push not ported).

### Readers switched to the accessor (each output-identical)

| Reader | Where | Reads |
|---|---|---|
| melee base level (kick / punch elevation rules, prone target rules) | `melee.py:57-58, 73-74, 99-100, 104` via `elevation.base_level` | the unit's |
| kick: partial cover of a standing target in depth 1 | `melee.py:207` | the unit's |
| woods modifier, "above the woods" | `melee.py:221` | the unit's |
| Princess's physical hit table (elevation difference) | `melee.py:538-539` | the unit's |
| divided-line side, target elevation | `firing.py:228` → `los.divided_left_better(..., tgt_elev)` `los.py:716` | the unit's |
| line of sight between units; water partial cover | `firing.py:865-866`, `:877` via `legacy_los_height` | the unit's off building hexes |
| Princess long-range search: start altitude, start node, jump search start | `princess_longrange.py:224`, `:294`, `:924` | the unit's |

### Readers left on their own convention — the worklist

Where two subsystems disagree about the same unit, both behaviours are kept.

| # | Reader | Where | Reads today | Step |
|---|---|---|---|---|
| 1 | **Line of sight and fire, unit on a building hex** | `elevation.legacy_los_height` (`firing.py:865-866`, `:877`); hex form `los.los_height` `los.py:873-896` | hex surface + 1, standing or prone, whatever the elevation — melee / Princess / movement put the same unit on the roof (level + `bldg_elev`). Pinned by `test_water_cover.py::TestRoofUnchanged` and `test_unit_elevation.py::test_line_of_sight_keeps_its_own_building_convention` | B4 |
| 2 | Flat line-of-sight table (observation `has_los`, per-move LOS / cover planes, target choice, reach / reply blocks) | `game.py:499-504`, `:609-624`, `game_combat.py:103`, `:258-259`, `env.py:154`, `:830`, `reach.py`, table `los.py:937-1028` | a standing mek on the hex surface per hex pair; no unit elevation | B4 |
| 3 | Absorption | `firing.py:1242-1251` | every unit on a building hex, roof included (`board.has_building` of its hex) | B4 |
| 4 | **Skid: start elevation, a unit in the way, building height** | `game_movement.py:370-376` (`surface`, used `:381`, `:437`), `:404` | the building **group's** roof (`Board._bldg_roof`, the highest hex of the connected building): differs from the hex's own `bldg_elev` — what `hex_elevation`, melee, Princess and the cost tables read — on 49 of Downtown's 133 building hexes | B2 |
| 5 | Skid: the elevation it computes per hex | `game_movement.py:410` (`next_elev`), discarded at `:460`; `:462` (`skid_under_bridge` noted, unit seated on the deck) | — | B2 |
| 6 | **Jump start altitude** | `movement.py:2160-2162` | hex level + group roof, − depth off a deck; a deck's `bridge_elev` is not added (0 on BattleForce 2). Fingerprinted file, untouched | B6 |
| 7 | Entering-building elevation, stacking with an enemy "on the roof" | `movement.py:1978` (`_calc_entering_building_elevation`), `:2042-2059` (`_building_allows_stacking`) | hex-derived for mover and enemy | B3 |
| 8 | Step costs and elevation changes of the path search | `board.py:336` (`_build_cost_tables`), `:679-713` (`_rebuild_cost_entries`), `_pathfind.c` mirrors | hex-derived (deck, per-hex roof, bottom) | B3 (own search for a start inside) |
| 9 | "Depth of the water the unit is in" | `game_psr.py:133-138` (`_fall_water_depth`; callers `:215`, `game_movement.py:500`, `:532`), `crew.py:242-244` (suffocation), `game_combat.py:442-443` (heat), `game_movement.py:193`, `:687-688` (water rolls), `movement.py:2096-2097` (jump MP in water), `firing.py:876`, `princess_longrange.py:374`, `:676`, `:777`, `:865` | the hex's depth unless `Board.on_bridge_deck` (always true on a bridge hex); not the elevation, so a unit under the bridge would read dry | P2 / later |
| 10 | Wet locations | `melee.py:308` (`_location_wet`) | −`hex_elevation` as a depth (the hex form by name: `test_melee.py::TestLocationWet` patches `melee._mek_elevation`); a basement is not water | B2 |
| 11 | Princess's physical terms | `princess_physical.py:151` (`_abs_height`), `:274`, `:289` | `hex_elevation` of coordinates from the observation (own, enemy, candidate ends alike) | B4 / B7 |
| 12 | Princess long-range: entered hexes, jump elevations, cluster levels | `princess_longrange.py:345`, `:415-419`, `:501-509` (`jump_elevation`), `:513-523` (`standing_level`: `max(bridge, building)`), `:230-232` | own hex formulas (Java's `BoardEdgePathFinder` / jump step) | B7 |
| 13 | Collapse leaves the occupant standing | `firing.py:1248-1249`, `game_movement.py:448-449`, `board.py:663` | no fall, no damage; seated at 0 | B5 |
| 14 | Observation and snapshots | `Unit.to_obs_dict` | no `elevation` key (adding one changes `round_log`, which the hash gate folds) | B2 with the Downtown re-record / U2 |
| 15 | Reconstruction of Java states | `tests/sim_validation/reconstruct.py:19-20`, `corpus.rebuild_unit` | position assigned; Java's `elevation` not carried (deliberately: the comparator results must not move in B1) | B2 |
| 16 | **Fall height from a moving fall: the elevation of the hex left** (master, hull-breach port d7cdfd5) | `game_psr.py:141-150` (`_surface_elevation`), used by `moving_fall` `:166` | the building **group's** roof (`Board._bldg_roof`), as row 4; Java's `lastElevation` is the unit's own elevation (`MovePathHandler.java:338`, `entity.getElevation()`), on a roof the hex's own `BLDG_ELEV` (`Entity.java:2410-2412`): differs on the 49 Downtown hexes of row 4. Not fixed in the merge (rule change; proposed BACKLOG row "Moving fall from a roof: the hex's own roof"); the fix is `unit_elevation(unit, board)` at the step's start hex | B2 (with row 4) |
| 17 | Water depth of a unit's hex, added on master (hull breach, Princess's water hazard) | `breach.py:94-101` (`water_depth_below`), `game_psr.py:134-139` (`_fall_water_depth`, also row 9; callers `game.py:250`, `game_psr.py:305`, `game_movement.py:315`, `:530`, `:576`, `:696`), `princess_hazard.py:109-120` (`_water_hexes`: `board._depth` per hex, a bridge hex left out) and `:84-91` (`hex_hazard(depth, ...)`) | the hex's depth unless a bridge deck, as row 9: not the unit's elevation (a unit under a bridge, or in a basement after B2, would read the hex) | P2 / B2 |

## Results

### Every game unchanged

`tools/validation/game_hash.py check`, committed references (recorded on sim `7830c0d`), tree `0312b81` content:

| Reference | compiled | pure Python | compiled, `MEGAMEK_CHECK_ELEVATION=hex` |
|---|---|---|---|
| `game_hashes.json` (296 games, 37 cells) | IDENTICAL | IDENTICAL | IDENTICAL |
| `game_hashes_long.json` (64 games, 8 cells) | IDENTICAL | IDENTICAL | IDENTICAL |

Compiled form built with `tools/build_pathfind.py --build-lib <scratch>` (never in place). `movement.py`,
`board.py` and `_pathfind.c` are untouched: the fingerprint is master's (`1567c4c4de120dc0`), no rebuild is
needed on the box for this branch.

### Java corpus comparators

`java_corpus.py compare` with this branch's tooling on both sims (the merge commit `a291b59` = master's sim, and
the branch), pickles compared record by record:

| Corpus | Games | States (move / unit / fire) | Records that differ |
|---|---|---|---|
| megamek `ce1c938d5f` | 1,030 | 84,171 (19,055 / 33,977 / 31,139) | **0** |
| megamek `4df46c5cb8` (elevation fields) | 466 | 46,090 | **0** |

### Elevation against Java by state class (the baseline)

`tools/validation/unit_elevation_baseline.py --games runs/java_corpus/4df46c5cb8/games` — 466 games (`ac10`
160, `topup` 264, `skid` 36, `probe` 2, `inside` 4), 59,137 states (1,293 distinct). The sim unit is reconstructed
from the Java state (position assigned on the board file's terrain) and its `Unit.elevation` read through the
accessor. Class from Java's own record: board file terrain, `elevation`, `in_building`, and the building hexes
Java shows collapsed (`tests/sim_validation/elevation_states.py::state_class`).

| State class | Units of the observations: states | equal | Firing-report entities: states | equal |
|---|---|---|---|---|
| ground | 26,981 | 26,981 (100 %) | 22,415 | 22,415 (100 %) |
| water depth 1 | 2,501 | 2,501 (100 %) | 2,483 | 2,483 (100 %) |
| water depth 2+ | 50 | 50 (100 %) | 44 | 44 (100 %) |
| bridge deck | 131 | 131 (100 %) | 136 | 136 (100 %) |
| under the bridge | 3 | **0** | 2 | **0** |
| roof | 384 | 384 (100 %) | 119 | 118 (99.2 %) |
| inside a building | 2,626 | **0** | 511 | **0** |
| basement | 627 | **0** | 95 | **0** |
| rubble (collapsed building hex) | 14 | **0** | 15 | **0** |

3,894 states differ, every one with Java **below** the sim: inside Java 0 / the sim the roof (1–15), basement
−1 / −2, rubble 0 (the reconstruction's board is the board file, still a building), under the bridge −1 / the
sim's deck 0. The one roof state of the firing reports: Java has the unit at elevation 0 and not in a building on
a hex the record still shows as a standing height-3 building — the hex collapsed in that phase (collapses are
mostly seen only in the roll log, bridge-fields entry). 170 of the 384 roof states of the observations
(71 of the 119 of the firing reports) are on hexes whose building-group roof is higher than the hex's own
`bldg_elev`: Java's elevation is the hex's own in every one, so the group roof the skid and the jump start read
(worklist rows 4 and 6) is not where Java has a unit on those hexes. Pinned as exact
counts: `tests/test_unit_elevation.py::TestJavaBaseline` on `tests/data/java_elevation_states.json.gz`.

### Suites, test delta, timing

Tree `0312b81`, compiled pathfinder from `--build-lib <scratch>`:

- **Unit** (`-n 4`): 2,118 passed, 1 failed — `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool`,
  the one known failure on master `355e11c` (the data file re-measured on branch `zones-remeasure`, reverted on
  master). Nothing new.
- **Integration** (megamek `ce1c938d5f`): 17 passed.
- **Validation** (`-n0`): against megamek main `ce1c938d5f`, 204 passed and the 13 tests of
  `test_val_bridge_fields.py` failed / errored — they need the bridge fields of megamek `rl-building-fields`
  (`4df46c5cb8`; e.g. an `inside` probe at elevation 0 comes back at the roof, 2). The 13 rerun against a build that
  contains `4df46c5cb8` (`rl-hazard-dump` `af5702608a`: three logging- / docs-only commits on top, off by default):
  **13 passed**. 204 + 13 = 217, the bridge-fields entry's count on its branch build.
- **Test delta** (`tools/validation/test_delta.py a291b59 unit-elevation`): 27 tests added
  (`tests/test_unit_elevation.py`, helper `tests/sim_validation/elevation_states.py`), **0 removed, 0 renamed,
  0 changed**, 0 flagged; one floor in a new test (`test_whole_games`: `len(seen) > 1`, the games reach more than
  one state class). The deltas against `bridge-fields` / master's merge base list master's and bridge-fields'
  own commits (test_lazy_los, test_princess_unmoved pins, test_bridge_fields), none of them this change's.
- **Timing** (`game_hash.py time`, compiled, 1 job, 16 games per cell, base `a291b59` and branch alternated,
  3 repetitions each; ms per step, mean):

  | Cell | base | branch | |
  |---|---|---|---|
  | locust_woodland | 15.23 | 15.02 | −1.4 % |
  | jenner_desert | 10.18 | 10.35 | +1.7 % |
  | treb_downtown | 4.59 | 4.68 | +2.0 % |
  | locust_bf2 | 16.66 | 17.11 | +2.7 % |
  | all (step-weighted) | 12.25 | 12.38 | **+1.1 %** |

  Within the ±2 % rule overall; the per-cell differences are inside the repetitions' own spread (base
  locust_bf2 16.24–17.07, branch 16.51–17.75). No speed loss worth naming.

## Conclusion

B1 is done as specified: the state exists, every position setter of the game seats the unit, the readers of a
unit's own elevation in melee, the divided-line rule, fire between units (off building hexes) and Princess's
long-range starts go through one accessor, and no game, corpus result or existing test changed. Against Java the
state is exact wherever a move puts a unit and wrong in all 3,271 observation states (and 623 firing-report
states) in which only a skid, a fall, a collapse or a placement does — the count the next steps lower.

## What B2 and B3 need that is not here

1. **The skid must seat with its own elevation**: `game_movement.py:460` → `unit.place(nx, ny, next_elev)`, the
   `surface` helper replaced by `unit_elevation(other, board)` for a unit in the way, and the group-roof /
   hex-roof disagreement of worklist row 4 decided on Java's records first (B0's `skid_charge` records carry the
   elevation of entry).
2. **A unit must keep its elevation when its hex does not change.** `_apply_fall` (`game_psr.py:211`) and the
   end of a move (`game_movement.py:736`: a stay, a turn in place, a get-up) seat by `elevation.place`, i.e. by
   the hex: a unit inside would pop up to the roof on its next stay or fall. B2 needs a "same hex keeps the
   state" rule there (Java: elevation changes only by a step), or the elevation of the end state in the move.
3. **Move lists have no elevation.** `enumerate_moves` / Princess's candidate paths start from the hex; a move
   dict has no `elevation` of its end state. B2's "stay / get-up only for a unit inside" is a gate in
   `movement.py` (fingerprint changes → rebuild on the box); B3's search from inside returns end states that
   `_execute_move` must seat with their own elevation.
4. **Board state B2 reads is not in `Board`**: basement type per hex, basement collapsed, current against
   phase-start CF.
5. **Line of sight and absorption still read the hex** (rows 1–3): a unit seated inside by B2 is drawn at
   surface + 1 and absorbs as today until B4; B2's hash cells on Downtown change either way, so the order B2 → B4
   leaves an interval in which fire at a unit inside is the old approximation.
6. **The `hex` checker mode must be dropped** (or narrowed to units not below the roof) in the commit that first
   seats a unit inside; `stale` stays valid.
7. **`to_obs_dict` / snapshots / `reconstruct_unit` carry no elevation** (rows 14, 15): the corpus comparators
   and the replay tests of B2 need `unit.place(x, y, java["elevation"])` in the reconstruction, and the round log
   needs the key for the skid replays — a `round_log` change, so a hash re-record (Downtown cells change in B2
   anyway; the open-board and BattleForce 2 cells would change with it unless the key is written only when
   non-default — decide in B2).
8. **`TestJavaBaseline` is the target table**: B2 moves inside / basement (skid arrivals), B5 rubble, P2 or a
   later bridge step the 5 under-bridge states.
