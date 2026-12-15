# Units and buildings, step B4: fire with a unit inside a building, Princess's attack on the building

> **Bottom line** — *Buildings B4: fire at a unit inside a building* · kind `sim-port` · verdict `ported`
> **Q:** Does an exact port of Java's fire with a unit inside, in a basement or on a roof, and of Princess's building attack, reproduce Java's records?
> **A:** Ported, exact: every such fire state of the Java corpus, 7 new hold duels on Java's dice and 21 real-Princess physical choices match. Only Downtown games change; one parity-gate flag cleared.

Date: 2026-12-01 · Status: **concluded: ported; exact on every compared Java record** (game-hash, gate and speed readings
below; nothing re-recorded)
Git: megamek-gym branch `buildings-b4` from `buildings-b3` (`c71fb9b`); Java read at megamek main `2514e5fd00` (read
only). One Java collection on a megamek worktree of main at `2514e5fd00` (no change; ports 52000-52480).

Step **B4** of the [buildings and paved-boards scope](2026-11-29-buildings-and-paved-boards-scope.md) (rows 3, 4, 7, 8, 12,
13), after [B2](2026-12-01-buildings-b2.md) and [B3](2026-12-01-buildings-b3.md). Out of scope (left as they were): the
firing phase's collapse at CF 0 (B5: the sim still collapses at once, Java at the phase end), Princess's long-range lists
from inside (B7), observation features for "inside" (U2).

## Question

Does an exact port of Java's line of sight, to-hit, absorption and building damage for a unit inside a building, in its
basement or on its roof -- and of Princess's attack on the building of a unit inside it -- reproduce Java's fire and her
physical choice on Java's own records?

## The rules ported (megamek `2514e5fd00`)

| Rule | Java | Sim |
|---|---|---|
| A mek is drawn at hex level + its elevation + its height (1 standing, 0 prone): on the roof, inside on the ground floor (prone: at the floor), in a basement; until B4 every unit on a building hex was drawn at the surface + 1 (`legacy_los_height`, removed) | LosEffects.java:642-653 | `firing.unit_top`; `los.los_height` (a position no unit is in) reads the roof |
| Both units inside a building on the line's terms (their tops below the roof: `isInBuilding(relHeight)`): the line starts through the attacker's building (`thruBldg`), the difference of the units' base levels counts as building levels; a hex of that building blocks nothing while the line stays in it, the first hex that is not (an off-board one too) drops `thruBldg` for the rest of the line; every hex between them counts one level when both are in the same building; more than 2 levels: no line ("LOS blocked by building hexes or levels"); on a divided line `thruBldg` is fixed for both sides after the shared hexes and always none at the end | LosEffects.java:957-1196, 1228-1268, 213-249, 862-863 | `los.java_los` (`JavaLos`, the full port of `losStraight` / `losDivided` / `losForCoords` / `add` / `losModifiers`), `LosTable.effects_inside` (cached in the state cache by both tops and heights; the lazy table's snapshot after a collapse), `firing.unit_los_full` |
| +1 "target in a building hex": attacker and target inside the same building (`isInSameBuilding`, at the entities' own elevations) | Compute.java:3135-3138, 6270-6282; ComputeToHit.java:329 | `firing.in_same_building` in `compute_to_hit` |
| Short-building cover: a standing mek at `relHeight() == 1` in a building hex (the ground floor of any building) has horizontal partial cover of its own: +1 on top of the line's, the partial-cover table, a leg hit damages its own hex | WeaponAttackAction.java:764-784; ComputeToHit.java:693-707 | `firing.short_building_cover` |
| Hits from above / below: the line runs through the building (`thruBldg`) and the attacker's weapon firing height (`getHeight()`: 1 standing, 0 prone) differs from the target's elevation; the short-building cover, added to the line's `LosEffects` before this is read, drops `thruBldg` (so a standing target on a ground floor gets the partial-cover table) | ComputeTerrainMods.java:283-293; ComputeToHit.java:497-498, 635, 705; Mek.java:2350-2405 | `firing.inside_hit_table`, `_volley_hit_location` (one d6) |
| Absorption: a hit on a unit inside a building (`isInBuilding` at its own elevation: ground floor or basement, not the roof) loses `ceil(phase CF / 10)` per cluster to the building, not when the line runs through it (`toHit.thruBldg`, taken before the short-building cover) and not when the unit sticks out (standing, base below `Hex.ceiling()`, top at or above it: a mek in a one-storey building); the building's CF falls at once (`damageBuilding`), its collapse waits for the phase end. Until B4 the sim absorbed on every unit on a building hex, the roof included, from the current CF, in `apply_damage` | WeaponHandler.java:1155-1161, 1617-1628, 1684-1713; IBuilding.java:325-327; TWGameManager.java:27940-28045 | `firing.building_absorbs`, `damage_building_at`, `resolve_volley` (absorption out of `apply_damage`) |
| A shot that misses a unit inside a building from one hex damages the building (TW p. 171): its hits counted as on a hit -- a missile salvo's cluster roll and the AMS assigned to it are made | WeaponHandler.java:531-554, 860-864, 1236-1257; MissileWeaponHandler.java:880-920 | `firing.miss_hits_building` |
| A hit on partial cover damages the building that gives it: the target's own hex (short building), else the line's damageable cover (`coverLocPrimary`: the last hex in line order that gave the target -- or the attacker -- cover and holds a building) | WeaponHandler.java:1444-1535; LosEffects.java:1484-1525, 218-227 | `firing.cover_building_hex`, `Volley.cover_hex` |
| `applyBuildingDamage` at the end of the firing phase (before its piloting rolls), of the physical phase and in the end phase: a hex at CF 0 collapses on whoever is in it, a changed hex takes its CF as phase CF and is checked under its load (B2's code); the sim's firing phase still collapses a hex at CF 0 at once (B5) | TWPhaseEndManager.java:155-158, 182-186; TWPhasePreparationManager.java:212 | `Game._apply_building_damage` called by `_resolve_firing`, `_resolve_physical`, `_resolve_end_phase` |
| Princess's physical choice when the target is inside a building: her attacks are scored against a `BuildingTarget` on its hex from anywhere (inside the same building too) -- each possible punch / kick an automatic hit (`oddsAbove(AUTOMATIC_SUCCESS)` = 100 %), the score with the *unit's* armor (`punchThroughMod`) and fall, no fall of her own; both punches need the right arm against the unit (`odds_a`); pushes impossible. Eligibility against the building: punches -- arms flipped, arm, shoulder, fired, prone, arms (base + 1) between the building's base and top (`BLDG_ELEV - 1`), arc; kicks -- legs, hips, the attacker's base between the building's base and top, forward arc | PhysicalCalculator.java:418-602; BuildingTarget.java:124-133; PunchAttackAction.java:137-296; KickAttackAction.java:155-296; PushAttackAction.java:118-128 | `melee.building_attack_options`, `can_kick_building`, `can_punch_building`, `building_target_levels`; `select_best_physical` |
| Her attack on the building resolved: the attack's 2d6 rolled whatever the number (a single punch rolls twice: `roll` and `rollRight`), automatic hit, the building takes the damage (CF only, no hit on the unit, no piloting roll), its collapse at the phase end on the unit inside | TWGameManager.java:28480-28600, 11741-11757, 12021-12037 | `melee.resolve_building_attack`; `Game._resolve_physical` |
| The RL unit's target gate on a board with buildings: the standing table **or** the line of sight as the units stand (Java's fire proxy plans against the enemy on the real line; the standing table does not know two units inside one building see each other). Not the real line alone: an enemy the table sees and the real line does not stays a target, and its plan then finds no line. With one enemy the two gates are equivalent (the only enemy is the target either way, and the plan fires nothing without the real line); with several they can pick different targets (correction 2026-12-01, B4 review; buildings-on-batch). On boards without buildings the table gate stays (BACKLOG row) | PrincessFireProxy.java:107-133 | `Game._find_closest_enemy_with_los` |
| Princess's physical guess: the woods count of her line of sight reads each unit's own elevation on a building hex (and the line through the building when both are inside) | FireControl.java:473-575 | `princess_physical.los_woods_count`, `_abs_height` |

`melee.attacks_the_building_unported` and the round log's `physical_unported` are gone: **the gate's
`bldg_attack_opp_unported` count is 0 by construction** (the counter stays in `outcome_parity` / the gate).

**Read and left as Java has it, not ported (unreachable):** the absorption of a physical hit on a unit inside (Java:
`damage -= toBldg; damageBuilding(bldg, damage)`, the building takes the *rest*, TWGameManager.java:12057-12066): Princess
never attacks a unit inside (she attacks the building), the RL unit has no melee. Infantry rules of the same code
(`infProtected`, `getInfDmgFromInside`). The same-hex rules (range modifiers, "always attack each other", TW p. 175): two
meks never share a building hex level in the sim.

## Validation (Java's records, no JVM in the tests)

- **Java state corpus `4df46c5cb8`** (scratch comparator `b4/s/firecmp.py` on all 157 Downtown games and the other
  sets: units at Java's volley elevation, the board with Java's building state *before* the volley -- the observation
  holding the report shows the firing phase's collapses already): 3,319 Downtown fire states, 703 of them with a unit
  inside, in a basement or on a roof. On `c71fb9b` **64 of those differ** (109 weapon entries: 101 line of sight, 8
  to-hit; 49 fire plans); on `buildings-b4` **0**. Left, street to street (4 states, the same on both trees): a divided
  line's cover taken from either side (BACKLOG row 'Divided lines: woods and cover chosen together', pre-existing), a
  weapon Java's record calls `can_fire false` and an UrbanMech in water (`F-breach` / `F-underwater` classes). The
  line (blocked, woods, building levels, cover) of `los.java_los` against Java's descriptors: every one of 9,513
  BattleForce 2 / Downtown fire states equal (237 left out: underwater combat; the old functions differ in 1, the
  divided-line cover above).
- **Corpus slices** (checked in, re-pinned by hand): `ce1c938d5f` -- `F-roof` 27 -> **0**, `M-inside` fire part 51 ->
  22 (-41, +12: 4 states whose record lacks what is needed -- a "standing inside" unit on a hex Java's re-collection
  shows as rubble (no building state in this slice) and one volley elevation of a unit that moved before the next
  observation; every such state is exact in the `4df46c5cb8` corpus, which carries both), `F-plan-follows` 71 -> 48;
  the comparator now places each unit at Java's volley elevation (`fire_units(..., elev)`). Breach slice
  (`4df46c5cb8`): `F-roof` 2 -> **0**, `M-inside` 4 -> **0**, `F-plan-follows` 13 -> 9; no state worse.
- **New Java collection** (`tools/validation/building_fire_states.py`, fixture `tests/data/building_fire_states.json.gz`,
  `tests/test_buildings_fire.py`): **7 dual-bot hold duels** on Downtown with one or both units seated inside a
  building on the server's copy (`inject_state place_on_server`, CF / basement set): prone, standing, in a basement,
  standing in a one-storey building (sticking out), both inside the same building adjacent / prone / two apart.
  Replayed phase by phase on Java's dice (`fire_exchange`, new `buildings` mode: Java's building state at the phase
  start, every building hex's CF compared after the phase; a phase with a collapse left out, B5): **20 phases, 94
  hits, 65 building events (absorption, misses into the building, leg hits on a building's cover), 2,394 hex CFs --
  all exact.** **8 real-Princess games** with her beside the RL unit inside (the `rl.debug.melee` dump): **21
  `getBestPhysicalAttack0` calls (16 with the target inside) -- legality of each punch / kick against the building,
  the attack she picks and its score exact**; the building's CF falls by her kick's damage (Java's building event)
  in every kick round.
- **Seeded errors** (`TestSeededErrors`, each fails the duels): no absorption; absorption inside the same building;
  absorption when sticking out; no short-building cover; no building damage on a miss; no hits from above; no
  building levels; no same-building +1. The pre-B4 heights (surface + 1) pass the duels (one hex apart nothing is in
  between) and fail the slice (22 -> 90 residual entries on its Downtown fire states).

Measured here: everything in this section.

## Game hash, gate, speed

**Game hash** (`game_hash.py check`, both references as committed -- sim `dba7421` --, compiled and pure Python,
`MEGAMEK_CHECK_ELEVATION=stale`, `--jobs 6`, tree `e8a951b`): default **16 of 296** differ, long **7 of 64**, the same
games with the same digests in both forms; **BattleForce 2 and every open-board cell IDENTICAL**. Against B3's digests
(`c71fb9b` = `d8b224d`'s): default -- new digests in `locust_downtown` 1002, 1004, 1005, `preta_downtown` 1001, 1002,
`hbk_downtown` 1000, `jenner_downtown_sprint` 1000, 1001, 1004, newly differing `jenner_downtown` 1000 and `hbk_downtown`
1004; unchanged `jenner_downtown` 1002, `preta_downtown` 1003, 1007, `treb_downtown` 1004, `jenner_downtown_sprint` 1002.
Long -- new digests in `hbk_downtown_long` 1001, `locust_downtown_long` 1000, 1001, 1002, 1004, 1005, newly differing
`locust_downtown_long` 1007. Not attributed round by round (the B4 rules touch every firing phase with a unit on a
building hex: roof units no longer absorb, units inside are seen from their own height, Princess attacks the building).

**Gate** (`outcome_parity.py gate --workers 5`, compiled, 61 cells, 25,000 games, tree `e8a951b`, records `b4/s/gate_out`):
exit 1, **5 BRANCH** (B3's `d8b224d` gate: 6 BRANCH); no MOVED, CRASH or REFUSED; **every BattleForce 2 and Woodland
group identical to the decimal**. Downtown, gap = sim - Java, B3 -> B4:

| Group | B3 (`d8b224d`) | B4 | |
|---|---|---|---|
| `dual__locust_v_locust__citydowntown` | BRANCH: DRAW **+6.5\***, CAP **+7.2\***, WIN -2.8, LOSS -3.8 | **ok**: DRAW +0.8, CAP +1.1, WIN -1.2, LOSS +0.5 | the Locust overshoot B2 / B3 left is gone, every quantity toward Java |
| `princess__locust_v_locust__citydowntown` | BRANCH: DRAW **+3.2\***, CAP **+4.3\***, WIN -3.0, LOSS -0.2 | BRANCH (B -> A against the accepted table, nothing flagged): DRAW -2.0, CAP -1.2, WIN -0.5, LOSS +2.6 | flags gone; DRAW / CAP / WIN toward Java, LOSS 2.4 away |
| `princess__preta_v_preta__citydowntown` | BRANCH B -> A: WIN +2.2, LOSS -6.8, DRAW +4.7, CAP +5.2 | same verdict: WIN -0.3, LOSS -3.8, DRAW +4.2, CAP +4.7 | toward Java on every quantity (LOSS by 3.0): Princess attacks the building of the RL Preta inside again (860 per 1000 games in B3's count) |
| `dual__urbanmech_v_urbanmech__citydowntown` | ok: DRAW +5.5, CAP +6.0, LOSS -4.3 | ok: DRAW +1.4, CAP +1.4, LOSS -1.4 | toward Java |
| `princess__urbanmech_v_urbanmech__citydowntown` | ok: LOSS +2.3, DRAW -2.3 | ok: LOSS +4.0, DRAW -4.0 | 1.7 away, not flagged |
| `dual__preta_v_preta__citydowntown` | BRANCH B -> A: WIN +7.0, LOSS -5.7, DRAW -1.3 | same: WIN +6.5, LOSS -4.3, DRAW -2.2 | within 1.4 |
| `dual__trebuchet_v_trebuchet__citydowntown` | BRANCH B -> A: DRAW -6.5, CAP -7.2 | same: DRAW -5.5, CAP -5.8 | toward Java by 1.0 / 1.4 |
| `dual__hunchback_v_hunchback__citydowntown` | BRANCH B -> A | same, within 0.2 | |
| `princess__jenner`, `princess__trebuchet`, `princess__hunchback`, `dual__jenner` | ok | ok, within 1.2 | |

The B2 / B3 line "Princess's physical attacks at the building of the RL unit inside it (not ported)" is gone (0 by
construction). The scope's Locust Downtown residual (B3 addendum F6, BACKLOG 'Locust Downtown excess caps') is no longer
flagged in either arm. The "B -> A" verdicts are against the accepted table, not re-recorded.

**Speed** (`game_hash.py time`, the six Downtown cells of the default reference, compiled, 3 jobs per tree, both trees
at once): ms per step `c71fb9b` -> `e8a951b`: Locust 10.16 -> 8.47, Jenner 9.02 -> 10.06, Preta 5.89 -> 6.19, Trebuchet
4.77 -> 5.22, Hunchback 4.13 -> 3.75, UrbanMech 4.80 -> 4.84; step-weighted 6.20 -> 6.08. Not a clean A/B (the games
differ after the first changed firing phase; 8 games per cell) but no regression above that noise: the new line work
runs only with both units inside (`effects_inside`, cached) and on cover hits; the extra `applyBuildingDamage` scans
return at once on boards without buildings.

## Suites

Unit suite at `-n 6` (compiled pathfinder, tree `e8a951b` + the docs): **2,385 passed, 3 failed** -- the known
`test_passive_starts::TestMeasurement::test_data_file_reproduces_the_tool` and
`test_game_hash.py::test_games_match_the_reference[compiled|python-jenner_downtown_sprint]` (Downtown; references are
re-recorded at B8). New: `tests/test_buildings_fire.py` (26 tests). Rewritten to the B4 rules: `test_water_cover.py`
`TestRoofUnchanged` -> `TestRoofHeights`; `test_buildings_inside.py` `TestPhysicalIntoBuilding` (the building attack
replaces the flag); `test_sim_env.py` `TestBuildingDamageAbsorption` and `test_building_psr.py` `TestMeleeBuildingAbsorption`
(both pinned the old absorption on a unit on a roof; the first loop of the old suite never ended under B4 -- it waited for
`apply_damage` to collapse the hex -- and was replaced); `test_unit_elevation.py` (the height convention). Corpus slices
re-pinned (`java_corpus.py pin`, totals lowered by hand). Validation suite (JVM) not run; the Java runs were the
collection above.

## Conclusion

Fire with a unit inside a building, in its basement or on its roof, and Princess's attack on the building of a unit
inside it, are Java's on every compared Java record: every such fire state of the `4df46c5cb8` corpus (line of sight,
to-hit, cover, fire plan), 20 firing phases replayed on Java's dice with every building hex's CF, and 21 of her physical
choices. In the gate the Locust Downtown overshoot left by B2 / B3 is gone in both arms and the Preta and UrbanMech groups
move toward Java. Left for the buildings work: the firing phase's CF-0 collapse at the phase end (B5, one flag now),
the roof residue (B6), Princess's lists from inside (B7).

## Next steps (BACKLOG rows, proposed)

1. **B5: the firing phase's CF-0 collapse at the phase end** -- `firing.damage_building_at` with `collapse=False`; the
   phase-end call is in place.
2. **A single punch rolls two 2d6 in Java** (`preTreatPhysicalAttack`: `roll` and `rollRight`); the sim's punch at a unit
   rolls once. All boards; read in the source.
3. **The RL fire's target gate on boards without buildings** reads the standing table, not the line as the units stand.
4. **princess-los-state x buildings** (merge item): `current_rel_height` reads `los.los_height`, which B4 moved to the
   roof; it must read the observation's elevation, and `LosTable.los_at` the both-inside line. **Done on
   `buildings-on-batch` (2026-12-01)**: `current_rel_height` = the observation's `elevation` + height, and
   `los_as_they_stand` takes `LosTable.effects_inside` (Java's `thruBldg` line) when both tops are inside a building
   (`tests/test_princess_los_state.py::TestInsideBuildings`).
5. **`reach.py` / `reply.py` planes for units in buildings** (observation, U2 / U3).
6. Existing row 'Divided lines: woods and cover chosen together': `los.java_los` has Java's rule (the cover of the side
   picked); one Downtown corpus state shows it. Using it for the standing table changes every board's table.

## Addendum: integration onto batch-1201 (branch `buildings-on-batch`, 2026-12-01)

`buildings-b4` (889dc27) merged into `batch-1201` (381d7bc, sim 39f3d84), so B5 onward builds on what the box will run.
Semantic resolutions: the building attack rides batch-1201's declare-then-resolve physical phase (its dice rolled with
every declared attack's, damage at resolution; every opponent's choice now sees the phase's starting CF, Java's order);
the running-with-damage fall inside a building falls from Java's in-place height; speed-c's compiled jump loop is not
used for a jump with an occupant inside a building or from inside (Python loop). Princess's line of sight
(`princess.current_rel_height`) reads the unit's own elevation, and both tops inside a building take Java's `thruBldg`
line (`los_as_they_stand` -> `LosTable.effects_inside`; `test_princess_los_state.py::TestInsideBuildings`).

- **Game hash** against batch-1201's references (sim 39f3d84), compiled and pure Python, identical in both forms: default
  **14 of 296** differ, long **7 of 64**, all Downtown (`locust_downtown` 1002, 1004, 1005; `preta_downtown` 1001, 1003,
  1007; `hbk_downtown` 1000, 1004; `jenner_downtown` 1003; `treb_downtown` 1004; `jenner_downtown_sprint` 1000, 1001,
  1003, 1004; long: `hbk_downtown_long` 1001, `locust_downtown_long` 1000, 1001, 1002, 1004, 1005, 1007); every other
  cell IDENTICAL. Not re-recorded (B8, at a deploy).
- **Gate** (compiled, `--workers 6`) against batch-1201's accepted table: the 21 non-Downtown groups identical to the
  decimal; 12 Downtown groups change, 5 BRANCH, the same five as B4's own gate, all B -> A (flags gone):
  `dual__hunchback` (DRAW / CAP +6.8 toward Java), `dual__preta` (WIN -9.0, DRAW / CAP +14.3 toward; LOSS -5.3 away),
  `dual__trebuchet` (LOSS -5.3, DRAW +7.7, CAP +9.3 toward), `princess__locust` (DRAW / LOSS no longer flagged),
  `princess__preta` (LOSS -12.3, DRAW / CAP +12.7 toward). Cause: the buildings line B2–B4 (units inside buildings,
  fire and Princess's attack with buildings), as in B4's gate above.
- **Pins moved by the merge, each with its cause** (no silent re-pin): the Java corpus record re-pinned (every state
  equal to one side's record; mechanism totals the sum of both sides' changes); `test_legal_list_fixes`
  `LIST_FILTER_COUNTS` the sum of both; `test_princess_los_state` 375 paths change class (units on roofs, all exact);
  `test_rl_list_legality` Downtown legal 1448 -> 1447 (one judged move carried on another path, B2's level-aware
  stacking with the enemy seated on its roof). Water-hazard, long-range and herding pins on Downtown unchanged.
- **Suites** (tree `ae01a79`): unit suite at -n 6: the expected `test_passive_starts` failure and the Downtown
  `jenner_downtown_sprint` game-hash cases only (until B8), after two fixes in `ae01a79` (the `rl_list_legality` pin
  above; `TestGcTuning`'s fixture, which fails on batch-1201 too when `test_melee_variants::test_cli` runs earlier in
  its process). Validation suite (`-m validation -n0`, megamek main `2514e5fd00`): 233 passed, as batch-1201.
  Compiled pathfinder: exhaustive equivalence 68 passed, `test_pathfind_ext` / `_moves` passed, coverage 238 / 240
  lines (the two error-only lines), branch outcomes as batch-1201's classes.

## Addendum: merge onto master and the RL physical API (branch `buildings-merge`, 2026-12-06)

`buildings-on-batch` (d840337) merged onto master (b91f8c5, then c2e1b6e: docs only) with its history, branch
`buildings-merge`. Master had moved 74 commits past the branch point `381d7bc`; the code conflicts were two hunks of
`sim/game_combat.py` and one of `sim/melee.py`, plus prose in `CLAUDE.md`, `docs/sim-status.md`,
`docs/experiments/README.md` and a comment in `tests/test_resources.py`.

**Resolutions.** `game_combat._resolve_physical`: master's RL physical API (Princess's choices and the RL unit's
declaration as `(attacker, target, attack)` triples, declared in physical-turn order before any resolves) with the
branch's building path per attack (`declare_building_attack` / `resolve_building_attack_decl` when the attack carries
`building`) and `_apply_building_damage()` after the attacks. `melee.py`: master's `attack_parts` /
`physical_option_facts` and the branch's `building_attack_options`, both. Prose: both sides' text.

**The RL physical API next to a unit inside a building (fixed on the merge).** `rl_physical_phase` built the RL
unit's options from `physical_options`, which leave out a target inside a building (PhysicalAttackAction.java:
140-151), while its rule choice came from `select_best_physical`, which since B4 returns Princess's attack on the
building for such a target (PhysicalCalculator.java:418-424): `next(...)` raised `StopIteration` whenever the RL turn
was looked at (`rl_physical: princess`, a hook, a declaration) next to an opponent inside a building. Fixed as Java's
rules have it:

- options: the unit itself only from inside the same building (unchanged, `physical_options`); its building, Java's
  `BuildingTarget` on its hex, from any adjacent hex (`melee.rl_building_options`): left / right punch, both punches
  (Java's `BOTH`: each arm's to-hit against the target, TWGameManager.java:28558-28564, resolved left then right,
  :28654-28661; listed when both arms reach the building), left / right kick; each an automatic hit
  (PunchAttackAction.java:290-296, KickAttackAction.java:289-295), `building: True`, key
  `(target, type, limb, "building")`; `expected_damage` = Princess's score, None for the both-punches attack she scores
  only with the right arm against the unit (PhysicalCalculator.java:484-496);
- facts (`building_option_facts`): each part's damage, the hex and its CF, no hit on the unit, no piloting roll
  (TWGameManager.java:11721-11743, 12037-12053);
- rule choice: Princess's for the RL unit (her building attacks are all among the options); declaration and
  resolution through B4's building path, the collapse at the phase end;
- a hit on a unit inside the same building (now reachable: the RL unit may attack it, Princess never does) loses the
  building's absorption ceil(phase CF / 10) -- a punch's absorbed part to the building, a kick's remainder (Java's
  code), a miss's whole damage to the building, a hit absorbed whole damages nothing (TWGameManager.java:11702-11713,
  11757-11784; 12023-12034, 12066-12093). B4 had left this "read, not ported (unreachable)".

Tests (`tests/test_rl_physical.py`, no JVM): options and rule choice = Princess's unit's in the mirrored state on 400
random building states (street / same building / another building, five units, heights 1-3), a seeded control
without the building options (the merge's error), the building facts against resolution (CF, both units untouched,
dice drawn), the phase-end collapse (CF 10 vs 70), the absorption on forced hits and misses with a street control,
`rl_physical: princess` = the mirrored Princess phase on the same dice, a clone inside the phase. **No Java record**:
the RL client never declares a physical attack and Princess never attacks a unit inside, so the RL side's building
rules rest on the source and on Princess's validated building attack (BACKLOG rows 'Java ground truth for the RL
unit's physical attacks at buildings', 'RL physical: attacks on building hexes with no opponent inside').
`melee_variants.py`'s option keys tell building attacks apart. `obs_los_gap.py` (on master after the branch point)
used the removed `legacy_los_height`: it now reads the rule's height from `firing.unit_top`.

**Behaviour relative to master.** With `rl_physical: none` (every default config) the RL fix changes no game; the
merge's changes are B2-B4's, Downtown only:

- **Game hash** against master's references (sim `8a03089`), compiled and pure Python, identical digests in both
  forms: default **14 of 296** differ -- the branch's own list (`locust_downtown` 1002, 1004, 1005; `preta_downtown`
  1001, 1003, 1007; `hbk_downtown` 1000, 1004; `jenner_downtown` 1003; `treb_downtown` 1004;
  `jenner_downtown_sprint` 1000, 1001, 1003, 1004); long **8 of 64**: the branch's seven (`hbk_downtown_long` 1001,
  `locust_downtown_long` 1000, 1001, 1002, 1004, 1005, 1007) and `urbie_downtown_long` 1001, new because master
  re-recorded the UrbanMech Downtown cells on 2026-12-06 for the (0,16) start-hex cut: first difference in round 8,
  the RL AC/10 hit on the Princess UrbanMech standing on the roof of (1,3) (CF 40, height 5) deals 10 instead of 6 --
  B4's absorption only for a unit *inside* (a unit on a roof is not, Java `Compute.isInBuilding`), where the old rule
  absorbed ceil(CF / 10) = 4 for any unit on a building hex. Every BattleForce 2 and open-board cell IDENTICAL.
- **`passive_opponent_starts.json`**: `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool`
  differs on Downtown (Jenner south (11,16): 142 / 180 / 123 vs stored 133 / 180 / 125), the measurement of the sim
  B2-B4 changed; the zone file is re-measured after review with the other re-records (it may change Downtown's cut
  hexes: report it then).
- **Gate** (`outcome_parity.py gate --workers 4`, compiled, tree `5bd9eee`) against master's accepted table: 61 cells,
  25,000 games; every BattleForce 2 / Woodland group unchanged to the decimal (move +0.0); 5 BRANCH, all Downtown and
  the same five as B4's own gate and the batch integration, all B -> A (flags gone): `dual__hunchback` (DRAW / CAP
  +6.8 toward Java), `dual__preta` (WIN -9.0, DRAW +14.3, CAP +14.2 toward; LOSS -5.3 away, gap -4.0 unflagged),
  `dual__trebuchet` (LOSS -5.3, DRAW +7.7, CAP +9.3 toward), `princess__locust` (DRAW / LOSS no longer flagged, moves
  under 5), `princess__preta` (LOSS -12.3, DRAW +12.7, CAP +12.7 toward). Cause: the buildings line B2-B4. No MOVED
  group, none NEW. The other Downtown groups move under 5 points (unflagged before and after).
- **Suites** (tree `5bd9eee`, megamek main `2514e5fd00`, classes current): unit suite (-n 5) 2,635 passed, failing
  only the expected `jenner_downtown_sprint` game-hash cases (both forms) and `test_passive_starts` (above);
  exhaustive equivalence 68 passed, `test_pathfind_ext` / `_moves` passed (compiled build of this tree, fingerprint
  `7d841d312bca5a5c`; master's `82d9db2d1d6c7169`); integration 17 passed; validation 28 files, all passed (one skip:
  `test_val_physical_exchange`'s blown-off-limb case, no such limb in the session's games), run file by file with
  `-n0` -- the one-process run at `--trace-workers 4` was killed by the kernel's OOM killer on this 27 GB workstation
  (11 GB pytest process with other agents' loads), not a test failure.

- **Speed** (`game_hash.py time`, the same seeded games on both trees, compiled pathfinder, 16 games per cell, `--jobs
  1`, two runs each, a loaded workstation): `treb_woodland` 6.16 / 6.22 ms per step on master vs 5.92 / 5.89 on the
  merge, the same 143 steps; `hbk_downtown` 4.00 / 3.76 vs 4.48 / 4.77 (220 -> 244 steps, games changed by B2-B4);
  `locust_downtown` 8.87 / 8.14 vs 8.27 / 9.51 (237 -> 296 steps). Open boards unchanged; Downtown about 0-20 % slower
  per step, inside the noise for the Locust. (`bench_sim.py` draws its actions from unseeded `np.random`, so its game
  sets differ run to run even on one tree: not used for the comparison.)

**Re-records after review** (on the integrated tree, from a clean commit, both pathfinder forms first checked
identical as above): `tests/data/game_hashes.json` (the 14 default games) and `tests/data/game_hashes_long.json`
(the 8 long games), the parity accepted table (the 5 BRANCH groups and the Downtown moves), and
`megamek_gym/sim/passive_opponent_starts.json` (Downtown). **Deploy**: the merge changes `movement.py` and
`board.py`, so a compiled pathfinder on the box is stale: rebuild it (`tools/build_pathfind.py`) at deploy.

## Addendum: review fixes (branch `buildings-merge`, 2026-12-06)

The independent review of the merge found four rule gaps for two units inside one building and a few stale lines.
Each was checked against megamek main `2514e5fd00` and fixed:

- **F1, "target in a building hex" +1 on a physical attack.** `PhysicalAttackAction.setCommonModifiers` passes
  `inSameBuilding` to `Compute.getTargetTerrainModifier` (PhysicalAttackAction.java:171, 205; Compute.java:3135-3138),
  so punch and kick both take +1 when attacker and target are inside the same building. `melee._common_modifiers` had
  no such term (Hunchback against Hunchback in one building: punch 5 / kick 3 in the sim, 6 / 4 in Java). It also
  enters Princess's both-punches score from inside the same building (`odds_a`, PhysicalCalculator.java:485-486). The
  skid's accidental charge has its own `isInSameBuilding` term on the skidding unit (ChargeAttackAction.java:173, 292);
  that term is not ported, so the charge's to-hit is unchanged.
- **F2, the elevation term of `Compute.effectiveDistance`.** When both units are inside the same building,
  Compute.java:2068-2073 adds the difference of their elevations to the distance. It is now
  `firing.effective_distance`, and these read it: the physical range check (PhysicalAttackAction.java:98:
  `_adjacent_and_able`), Princess's target loop (PhysicalCalculator.java:287-290: `select_best_physical` returns None,
  so she does not attack a unit a floor away, not even its building), weapon range (ComputeToHit.java:499 and
  `getRangeMods` Compute.java:1484, in `compute_to_hit`: range bracket, minimum range, prone-target modifier), and the
  damage at range of a resolved shot (`nRange`, WeaponHandler.java:1872: `Volley.dist`). The miss rule that damages the
  building keeps the plain hex distance (WeaponHandler.java:862-864). The RL unit can still target the building's hex,
  because a `BuildingTarget` is not an entity and its distance is the hex distance. Its options carry no score of
  Princess's in that case. The fire plan's damage term and her aimed-shot threshold stay on the hex distance; this was
  not traced (BACKLOG 'Physical attacks inside buildings: open cases' (c)).
- **F3, absorption at CF 0 before the phase end.** `elevation.in_building_at` treated a hex at CF 0 as having no
  building. Java's `Compute.isInBuilding` reads the `BLDG_ELEV` terrain (Compute.java:6328-6346), and that terrain goes
  only when `applyBuildingDamage` collapses the hex at the end of the phase (TWGameManager.java:27826-27856). The sim
  now checks the building's presence (`_bldg_group`) instead. Example: both arms on a unit inside the same building on a
  CF 4 hex, the left misses and brings the hex to CF 0, the right hits. The unit now takes 4 (the building still absorbs
  ceil(4 / 10) = 1, TWGameManager.java:11757-11772); before the fix it took 5. Weapon fire still collapses a hex as soon
  as it reaches CF 0 (scope step B5), so it never has this mid-phase state. A skid into a building and a basement
  collapse check for the collapse at once.
- **F4, no building attack after a sprint.** A unit that sprinted gets no physical turn at all
  (`Entity.isEligibleForPhysical`, Entity.java:10943-10946). `can_punch_building` / `can_kick_building` now check for it.
- **F7.** Stale lines about `legacy_los_height` (sim `CLAUDE.md`, the `firing.unit_top` docstring). The
  `docs/sim-status.md` lines already speak of it as removed.

**Java's records** (the review's main criticism was that the new tests pinned the sim against itself).
`building_fire_states.py collect-same` adds the cheapest collection that needs no megamek change. It plays
real-Princess games on Downtown with her weaponless unit inside the hardened building (14, 7)-(14, 9) next to the
holding RL unit, with the `rl.debug.melee` dump on. Princess stayed put in every game. The fixture is
`tests/data/building_same_attack_states.json.gz`: 9 games, 25 dump records and 1 hold duel. Its test is
`tests/test_buildings_same.py`. What the records pin:

- **Same level.** Both units on the ground floor (Hunchback, Preta) or both in basements. The records pin the inside
  flags, `eff_dist` 1, the legality of every punch and kick at the building, and her choice and score bit for bit. From
  the basements her kick at the building is impossible, so she takes both punches at 12.861875. That score carries
  `odds_a` with the +1. Without the +1 the sim scored 13.99125, and that mismatch is the F1 failure.
- **A floor apart.** The RL unit is on the floor above her or in the basement below. Java writes no dump record and
  makes no attack or building event in 20 states. Before the fix the sim's Princess kicked the building in every one
  of those states (F2).
- **Weapon fire two floors apart.** A hold duel of `SAME_BUILDING_FIRE_FIXTURES`. Java's small laser (Hunchback, two
  floors up next door) is at TN 12, long range at effective distance 3; the sim had 8 before the fix. It replays clean
  on Java's dice. The replay compares only the hits' to-hit numbers, and this laser always missed, so the test also
  compares the (weapon, to-hit) multiset of every Java attack. While checking that, the B4 duel `same_building_apart`
  turned out to log only its hits: the heat after the phase shows every weapon fired (BACKLOG 'Fire-exchange replay: a
  missed shot's to-hit number is never compared').

Seeded controls: without the +1, the 10 basement records fail. Without the elevation term, the 20 floor-apart states
fail and so do the laser's to-hit numbers. On the branch before the fix, the three Java-pinned tests fail.

**Still from the source, no Java record:** the RL unit's own declaration of an attack on a unit inside the same
building and how it resolves (the punch / kick absorption asymmetry, a miss's damage to the building). The bridge
cannot declare an RL physical attack. That needs an RL physical-declaration action in `RLBotClient`, which the learned
melee step's bridge part needs anyway (BACKLOG 'Java ground truth for the RL unit's physical attacks at buildings',
updated).

**Corrected test.** `test_rl_physical.py::test_building_options_and_rule_choice_are_princess_in_the_mirrored_state`
drew different floors in its "same building" states and asserted Princess's scores and the unit attacks there. That
was not Java's behaviour. It now asserts the effective distance, no attack on the unit, no score and no rule choice
for units a floor apart (92 of the 400 states), with the building's hex still offered. `test_buildings_fire.py`'s 1 v 2
building control followed the old CF-0 rule; it now keeps the building until the collapse.

**New BACKLOG rows** (notes, not fixes): the physical dice convention split between `declare_building_attack` and
`declare_physical_attack` (F5); open cases inside buildings (F6: distance 0 against a roof, `plain_expected_damage`
without absorption, the fire plan's distance); the `dual__preta_v_preta__citydowntown` LOSS gap on 150 Java games;
`obs_los_gap.py` reading `LosTable.los_at` for two units inside one building; the fire-exchange replay's unchecked
misses. The missing inside-versus-roof observation feature is the existing U2 row.

**Gates on the fixed tree** (`942e7da`, megamek main `2514e5fd00`):

- **Unit suite** (-n 4): 2,657 passed. The only failures are the expected ones: `test_game_hash` `jenner_downtown_sprint`
  in both forms, and `test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool` (Downtown, as
  before).
- **Game hash** in both pathfinder forms, with identical digests between the forms: the same 14 of 296 default and
  8 of 64 long games differ from master's references, with the same digests as the branch before the fixes. None of the
  fixes fires in the hash games, so the re-record list is unchanged.
- **Validation** (JVM, file by file, `-n0`): `test_val_physical_exchange` 28 passed, `test_val_decision_state` 7,
  `test_val_bridge_fields` 13, `test_val_downtown` 4, `test_val_melee_elevation` 3, `test_val_fire_exchange` 37,
  `test_val_fire_plan` 27.
- **Parity gate** on the 12 Downtown groups plus `princess__hunchback_v_hunchback__woodland` and
  `dual__preta_v_preta__battleforce2` (31 cells, 12,200 games). Every group is identical to the branch's previous gate
  except `dual__trebuchet_v_trebuchet__citydowntown`, which moved by about one game in 600 (WIN +2.3 -> +2.2, DRAW
  -5.5 -> -5.3, CAP -6.0 -> -5.8). The same 5 BRANCH groups remain (B -> A, cause: the buildings line B2-B4). No MOVED
  or NEW group, and the two controls are unchanged.

## Addendum: re-records on the integrated tree (branch `rerecord-1207`, 2026-12-06)

The re-records listed under 'Merge onto master' ("Re-records after review"), done once on a clean worktree of the
reviewed integration master `0fea999` (`buildings-merge` with `fix-batch-1206`, `obs-los-rule`,
`sprint-validation`), compiled pathfinder built for it (fingerprint `f57cc0dd3a1bc2bc`), megamek `58f1e61fa3`:

1. **`passive_opponent_starts.json`** (commit `362cc66`): Downtown re-measured with the 2026-11-29 design; every cut
   list unchanged (no deployment zone changes), 221 Downtown counts moved, nothing off Downtown
   ([entry](2026-11-25-passive-opponent-starts.md), addendum 2026-12-06).
2. **Game-hash references** (commit `ffc765f`, recorded on `362cc66`, compiled = pure Python, 296 + 64 games): 42
   default and 14 long games changed, exactly the integration's list with the same digests: this line's 10 Downtown
   games (`locust_downtown` 1002 / 1004 / 1005, `preta_downtown` 1001 / 1003 / 1007, `hbk_downtown` 1000 / 1004,
   `jenner_downtown` 1003, `treb_downtown` 1004) and 8 long ones (`hbk_downtown_long` 1001, `urbie_downtown_long`
   1001, `locust_downtown_long` 1000 / 1001 / 1002 / 1004 / 1005 / 1007); the two sprint cells (`locust_bf2_sprint`,
   `jenner_downtown_sprint`, 16 games: the sprint review fixes, and this line in the Downtown one); and 16 + 6 games of
   other cells whose only difference is the round log's new `mp_sprint` value. No game changed by the zone file
   (its cut lists did not change). `test_game_hash.py`: reference pin `362cc66`; the long cells' median-steps floor
   15 → 14 (`locust_downtown_long` 1005 40 → 18 steps and 1007 30 → 10 under this line move the median of the 64 games
   from 15 to 14).
3. **Parity accepted table** (`outcome_parity.py gate --workers 6`, tree `ffc765f`, 25,000 games in 290 s; table
   identical to the integration's gate): every BattleForce 2 / Woodland group move +0.0; 5 BRANCH groups, all
   Downtown, all B → A, cause this line (B2–B4): `dual__hunchback` (DRAW / CAP +6.8 toward Java),
   `dual__preta` (WIN −9.0, DRAW +14.3, CAP +14.2 toward; LOSS −5.3 away, gap −4.0 unflagged, on 150 Java games:
   BACKLOG row on this group's LOSS gap), `dual__trebuchet` (LOSS −5.3, DRAW +7.8, CAP +9.5 toward),
   `princess__locust` (DRAW / LOSS no longer flagged, moves < 5), `princess__preta` (LOSS −12.3, DRAW +12.7, CAP
   +12.7 toward); the other seven Downtown groups move < 5 points. Recorded with `--record --causes` from the kept
   sim records; every group is now A (no known gap left, so the table stores no cause: the causes are the ones
   above). The gate exits 0 on the new table ("no group moved").
