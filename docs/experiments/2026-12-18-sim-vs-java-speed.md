# Sim against Java: steps per second today and in March, and lines of code (T-1110)

> **Bottom line** — *Sim vs Java speed and code size, for the README* · kind `infra` · verdict `measured`
> **Q:** How much faster is a sim env step than a Java-bridge step today and against the March 2026 bridge, and how many lines does each side have?
> **A:** One env: sim 154 steps/s, bridge 1.8 (85x), March bridge 0.84 (184x). A Java step is ~0.5 s then and now; the bridge's gains were in game reset (5.1 s to 0.6 s). Sim 27,200 Python lines, MegaMek 987,000 Java.

Date: 2026-12-18 · Status: concluded
Git: megamek-gym `12441ee1` → branch `t1110-readme-facts` (adds `tools/bench/sim_vs_java.py`; no sim / trainer change), megamek `6463b6e96d` (today's bridge, classes as built in `../megamek`); the March bridge is megamek `2b2d604039` (2026-03-14), built in a scratch worktree

## Hypothesis

Measurement, no hypothesis to test. Expected from the carried figures: sim ~130 steps/s against ~2 for one Java
env (`megamek_gym/sim/CLAUDE.md`, 2026-11-28, measured under load), so roughly 65x.

## Setup

- Machine: the workstation, 8 cores / 16 threads, 27 GB, **otherwise idle** (no other jobs or JVMs; load
  under 1.5 before each run). Python 3.10, compiled pathfinder built in the worktree (every sim run reports
  `pathfind: compiled`), Java 21 for today's bridge.
- Config: `configs/default.yaml` for both backends (Trebuchet TBT-5S mirror on 16x17 Woodland, fixed starts
  (8, 1) / (8, 16), Princess fire control for both sides, 40-round cap, `force_gc: true`), only `backend` changed;
  second matchup Preta C-PRT-O Invictus against Hunchback HBK-4G on the same board.
- Policy: random legal action, a uniformly random legal destination then a uniformly random legal facing there.
  No network forward pass, no PPO update.
- A **step** is one RL movement decision: `env.step()` plays the rest of the round (Princess's move, both
  sides' fire, physical attacks, heat, end checks) and returns the next observation and reward. Steps per
  second = steps / wall time, and the wall time includes the resets between games; the JVM start and the sim's
  one-time tables are not in it (the first reset is timed apart).
- Several envs: `--parallel K` runs K independent single-env processes at once and adds up their steps: for
  Java, K JVMs (at most 4 here, the assignment's budget). Not a training run's `AsyncVectorEnv`, which also
  waits for the policy.
- Command (worktree, cwd and `PYTHONPATH` at it):
  `python tools/bench/sim_vs_java.py --backend {sim,java} [--megamek-dir ../megamek] --seconds S [--parallel K] [--set rl_unit=...]`;
  120 s per sim arm, 300 s per Java arm (240 s for the second matchup).
- **The March bridge.** megamek `2b2d604039` (2026-03-14, the bridge the first PPO runs of 2026-03-17 used,
  before any of the speed-ups below) in a scratch worktree, compiled with its own Gradle 9.3 (offline), a
  stub `mm-data` build and today's `megamek/data` symlinked in. Driven the way megamek-gym's launcher of the time
  drove it (`java_process.py` at `d45364bb` / `85953c8c`): one game per JVM, each launched through
  `./gradlew :megamek:runRLGameRunner -PrlArgs=...` (warm Gradle daemon), random index over the legal-move list,
  `maxSaves` 100 (that era's default), Princess firing for the RL unit, start zones N / S, game timeout 2 min
  (there was no round cap yet). Script: `scratchpad/t1110/scripts/orig_bridge_bench.py` (not in the repo).
  Differences from the original setting: the JVM the Gradle toolchain picked was Java 17; today's data files
  (the old unit loader logs parse errors for some other units' MTF files; the Trebuchets load and play).

## Results

### Steps per second

| Arm | Envs | Steps | Games | Wall | Steps/s | Per env | Step mean / median | Reset mean |
|---|---|---|---|---|---|---|---|---|
| sim, Treb mirror | 1 | 18,521 | 1,851 | 120 s | **154.3** | 154.3 | 5.94 / 5.35 ms | 5.0 ms |
| sim, Treb mirror | 4 | 67,686 | 6,827 | 120 s | **564.0** | 141.0 | 6.49 / 5.65 ms | 5.6 ms |
| sim, Treb mirror | 8 | 120,996 | 12,245 | 120 s | **1,008.2** | 126.0 | 7.27 / 6.19 ms | 6.2 ms |
| Java today, Treb mirror | 1 | 543 | 57 | 300 s | **1.81** | 1.81 | 491 / 469 ms | 595 ms |
| Java today, Treb mirror | 4 JVMs | 2,150 | 213 | 301 s | **7.15** | 1.79 | 498 / 476 ms | 610 ms |
| sim, Preta v Hunchback | 1 | 18,087 | 1,335 | 120 s | **150.7** | 150.7 | 6.17 / 5.24 ms | 5.7 ms |
| Java today, Preta v Hunchback | 1 | 440 | 29 | 241 s | **1.83** | 1.83 | 501 / 478 ms | 690 ms |
| sim, training recipe `scoreboard_retrain/treb_woodland.yaml` | 1 | 11,015 | 1,065 | 90 s | **122.4** | 122.4 | 7.52 / 6.03 ms | 6.3 ms |

Ratios: one env 154.3 / 1.81 = **85x** (Preta v Hunchback 82x); four envs 564 / 7.15 = **79x**; per step
alone 491 / 5.94 = 83x; per reset 595 / 5.0 = 119x. Java step percentiles (one env): p10 313 ms, p50 469,
p90 693; sim p10 2.3 ms, p50 5.3, p90 9.8. Java throughput scales linearly with JVMs (1.79 per JVM at
four), so the bridge is not CPU-bound at four; where its half second goes was not profiled. The recipe row
has the enemy reachable-set channels and expected-damage reward the Java env does not build, so it has no
Java counterpart. Eight JVMs were not measured (the assignment's budget is four). The first Java reset
(JVM start, classpath cached) took 3.1–4.6 s.

### The March 2026 bridge

15 games (`results/orig0314_gradle.json`): 774 steps, step mean **527 ms** (median 472); launch to first
observation **5.06 s** mean (median 5.06: Gradle task graph, re-jar, JVM start, game setup), every game. 11
games finished normally (93 steps, 110.8 s: **0.84 steps/s**); 3 ran into the 2-minute timeout after 168–273
steps (one RL unit that never died nor won); 1 never reached an RL decision and timed out at 124 s (a hang of
the kind the 2026-03-18 fixes addressed). All 15 together: 774 steps in 607.5 s, 1.27 steps/s, flattered by
the three long games over which the launch is spread. Against today: 0.84 → 1.81 steps/s on games of similar
length (8.5 against 9.5 steps), so the bridge's speed-ups roughly doubled it, which is what
`docs/java-bridge.md` recorded in March ("roughly doubling training SPS"); the sim is 154 / 0.84 = **184x** the
March bridge.

The per-step time did not move (527 against 491 ms, both ~470 median). The speed-ups were nearly all in getting
from one game to the next. From the commit history:

| Date | Change | Repo / commit | Recorded effect |
|---|---|---|---|
| 2026-03-18 | Direct JVM launch with a cached classpath instead of `./gradlew` per game | megamek-gym `d7f5defb` | none recorded |
| 2026-03-19 | Persistent JVM reset: one JVM plays game after game | megamek-gym `7b11a6d2`, megamek `38d8427b6f` | reset ~3.3 s cold → ~0.5 s (`docs/java-bridge.md`) |
| 2026-03-19 | Teardown sleep 500 → 100 ms, autosave and dataset logging off | megamek `b065877f2a` | estimates only (`docs/rl-performance-opportunities.md` in megamek) |
| 2026-03-21 | `System.gc()` between games made optional (`forceGC`), teardown sleep 200 → 50 ms | megamek `31d644b122`, megamek-gym `d00cf4eb` | persistent reset ~500 → ~320 ms |
| 2026-03-21 | Entity cache, polling 50 → 5 ms, headless client without tilesets, no client-side reports | megamek `50cdf94d81`, `4c68c24663`, `bae01d54b0` | none recorded |
| 2026-03-22/23 | Princess path ranking: LOS cache, LOS lookup table, damage-at-range cache, ECM skip | megamek `a7b798b643`, `5dafa5a05c`, `e2066e9222` | none recorded |
| 2026-03-24 | Path cache (BFS replay), then removed: memory cost over latency saving | megamek `5567ad55e2`, `ad946f7f19` | — |

Recorded rates before this entry: "~64 steps/sec (3x over Java bridge)" (megamek-gym `2177f7c2`, 2026-03-26,
the first sim) and "153 steps/sec (vs ~20 SPS with Java bridge — 7.5x)" (`megamek_gym/sim/CLAUDE.md` until
2026-11-28); the ~20 SPS has no recorded conditions (probably a multi-JVM training rate) and 2026-11-28 called
it a comparison of unlike figures. A per-game `[rl-perf]` sample in megamek's bridge `CLAUDE.md` (2026-03-21):
9 move turns, 7.07 s per game with 1.82 s setup. No pre-speed-up steps-per-second figure was recorded, hence the
re-measurement. The default config's `force_gc: true` still pays the `System.gc()` today (reset 595 ms).

### Lines of code

Counted with a script of our own (`cloc` is not installed): blank = whitespace only; comment = Python lines
that hold only comments or lie inside a docstring (first string statement of a module / class / function),
Java / C lines inside `/* */` or after `//` with no code; code = the rest. Trees as of megamek-gym `12441ee1`,
megamek `6463b6e96d`.

| Tree | Files | Lines | Code | Comment | Blank |
|---|---|---|---|---|---|
| Sim, `megamek_gym/sim/*.py` | 35 | 27,211 | 15,767 | 8,543 | 2,901 |
| Sim's compiled pathfinder, `megamek_gym/sim/_pathfind.c` | 1 | 2,459 | 2,115 | 232 | 112 |
| Rest of the package, `megamek_gym/` without `sim/` | 15 | 8,914 | 6,007 | 1,703 | 1,204 |
| Tests, `tests/**/*.py` | 279 | 105,549 | 73,356 | 17,988 | 14,205 |
| All Python (package, tests, tools, root scripts) | 447 | 189,022 | 130,256 | 34,399 | 24,367 |
| (a) MegaMek main module, `megamek/src/**/*.java` | 3,885 | 987,442 | 606,326 | 285,284 | 95,832 |
| MegaMek unit tests, `megamek/unittests/**/*.java` | 971 | 225,532 | 148,783 | 45,713 | 31,036 |
| (b) The 94 files the sim cites (below) | 94 | 165,560 | 111,800 | 37,968 | 15,792 |
| Princess's package alone, `client/bot/princess/` | 136 | 53,426 | 30,371 | 18,255 | 4,800 |
| (c) Our RL bridge, `client/bot/rl/` | 20 | 8,748 | 5,574 | 2,449 | 725 |

(b) is every `*.java` file named in `megamek_gym/sim/*.py`, `_pathfind.c`, `megamek_gym/sim/CLAUDE.md` or
`docs/sim-status.md`, less the bridge's own files and `Math.java`: whole files, so an upper bound on what the
sim mirrors (it counts all of `TWGameManager`, 33,258 lines, and `Entity`, 19,681, and some files are cited as
*not* ported, such as `ChargeAttackAction`). The files: AbstractPathFinder, AeroPathUtil, ArtilleryReach,
BVCalculator, BackwardStep, BasementType, BasicPathRanker, BipedMek, Board, BoardClusterTracker,
BoardEdgePathFinder, BoardUtilities, BotClient, Building, BuildingCollapseHandler, BuildingTarget,
BuildingTerrain, BulldozerMovePath, CLAMS, CachedEntityState, ChargeAttackAction, ClubAttackAction, Compute,
ComputeTerrainMods, ComputeToHit, ComputeToHitIsImpossible, ConvexBoardArea, Coords, Crew, CriticalSlot,
DamageProfile, DeploymentProcessor, DestructionAwareDestinationPathfinder, Entity, EntityState,
FacingDiffCalculator, FireControl, FormationGeometry, GetUpStep, HeatMap, HeatResolver, Hex, HexLine,
HexPropertiesMap, IArmorState, IBuilding, ILocationExposureStatus, ISAMS, IdealHex, KickAttackAction,
LongestPathFinder, LosEffects, MPCalculationSetting, Mek, MekWithArms, MiscType, MissileWeaponHandler,
MoraleUtil, Mounted, MovePath, MovePathHandler, MovePathLegalityFilter, MovePathTerrainCost, MoveStep,
PartialCover, PathDecorator, PathEnumerator, PathRanker, PhysicalAttackAction, PhysicalCalculator,
PhysicalHitTable, PhysicalInfo, PhysicalOption, PostureResolver, Princess, PrincessFireProxy,
PunchAttackAction, PushAttackAction, RangeType, RankedPath, SharedUtility, ShortestPathFinder,
TWDamageManager, TWGameManager, TWPhaseEndManager, TWPhasePreparationManager, TWRulesHeat, TargetRoll,
Terrain, TurnStep, Weapon, WeaponAttackAction, WeaponFireInfo, WeaponHandler.

Tests: 5,606 collected (`pytest --collect-only`, parametrized cases counted one by one): 4,972 unit, 26
integration, 364 validation, 45 stochastic, 198 exhaustive, 1 jdk.

## Conclusion

The sim steps about 85 times as fast as today's bridge for one env and about 80 times at four, on two
matchups; about 180 times the bridge as it was first trained against in March. The bridge's own speed-ups
doubled its rate but left a Java step at about half a second: they removed the per-game launch, not per-step
work. The carried "roughly 100 times" in the README was high; "about 23,000 lines" was low (27,200 today).

## Next steps

- None needed for the README. If the numbers are to be refreshed later, the counting rule above and
  `tools/bench/sim_vs_java.py` reproduce them; the line counter is not in the repo.
