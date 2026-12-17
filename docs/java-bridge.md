# Java Bridge Reference

## Fork base, Java version, rules system

- **Fork base.** `../megamek` `main` is upstream MegaMek `1ead294a6b` (2026-12-14, `v0.51.02.1-29`) merged with the RL bridge (merge `e7224f4aee`, cut over 2026-12-15; [2026-12-16](experiments/2026-12-16-upstream-sync.md)). `git diff upstream/main...main` in that repo is the fork's whole delta; the next upstream update is another merge. The fork as it was before (upstream `486ca1a853`, Java 17) is branch `main-pre-upstream-1215`, in `../megamek` and in `../mm-data`.
- **Java 21 is required** to build and to run the fork. `JavaProcess` starts `java` from PATH, so that must be 21 (workstation: `/usr/lib/jvm/java-21-openjdk-amd64`; 17 is still installed beside it and only runs the fallback branch).
- **Data.** Units and boards come from the sibling `../mm-data` checkout (`main` = `43d5045934`, time-matched to the megamek head). `cd ../megamek && ./gradlew :megamek:stageDataFiles` syncs it into the gitignored `megamek/data`; run it again after moving mm-data. `megamek/rl_classpath.txt` is rewritten with `--init-script <megamek-gym>/scripts/write_classpath.init.gradle :megamek:writeRLClasspath`.
- **Total Warfare is pinned.** Upstream's `rules_system` game option defaults to Core Rules. `RLGameRunner` sets it to Total Warfare, installs the TW rules manager, and checks both at server set-up and at every game start: each `rl_java_<port>.log` has `[rl-rules] ... Total Warfare (rulesManager=TWRulesManager, ...)` lines, and a JVM that finds anything else halts with exit code 3. No other game option default changed upstream; the 25 new options are left at their defaults.
- **Stored Java records predate the cut-over.** The fixtures under `tests/data/`, the parity reference and the Java corpus were collected from the old fork and are compared without a JVM, so they still describe the old rules until re-collected (`docs/TODO.md` T-208).

## Communication Protocol

Newline-delimited JSON over TCP (default port 9999):

- **Java -> Python** (observation): `{"type": "observation", "round": N, "phase": "MOVEMENT", "board": {...}, "units": [...], "legal_moves": [...], "reward": 0.0, "terminated": false, "truncated": false, "prev_round_enemy_x": X, "prev_round_enemy_y": Y, "prev_round_enemy_facing": F, "firing_report": {...}}` -- `prev_round_enemy_*` fields contain the enemy's position/facing after the previous round's movement phase (captured at the start of firing), used by Python reward functions. Values are -1 when unavailable (e.g., round 1). `firing_report` contains per-weapon fireability and to-hit TNs for both entities at the previous round's firing phase start (post-movement, pre-firing). Absent in the first observation. Contains: `round` (the round of that firing phase; a terminal observation's report may be its own round's or the round before's, so read this field rather than infer it), `rl_entity`/`opp_entity` (position, facing, delta_distance, mp_used, moved, heat) and `rl_weapons`/`opp_weapons` (per-weapon: weapon_name, weapon_index, location, destroyed, can_fire, to_hit_value, to_hit_desc, impossible).
- **Python -> Java** (action): `{"type": "action", "move_index": N}`
- **Python -> Java** (inject_state): `{"type": "inject_state", "entities": [{"id": 0, "heat": 15, "prone": true, "armor": {"CT": 5, "LA": 0}, "internal": {"LA": 2}, "weapons_destroyed": [0, 2], "crit_state": {"gyro_hits": 2, "right_leg": {"hip_hits": 1}}}]}` -- Test-only mechanism for setting unit damage/heat/prone/crit state at game start. Sent as the response to the first observation (before the first action). Java parses the spec, defers application until each entity's `continueMovementFor()` fires (ensuring server state sync doesn't override), then re-enumerates legal moves and re-sends the updated observation. Only specified fields are applied; omitted fields keep defaults. Location names use BipedMek abbreviations: `HD`, `CT`, `RT`, `LT`, `RA`, `LA`, `RL`, `LL`. Entity IDs come from the observation's `units[i].id`. The `entities` list can target both RL and opponent units. The `crit_state` object supports `gyro_hits` (int) and per-leg actuator damage via `right_leg`/`left_leg` objects with `hip_hits`, `upper_leg_hits`, `lower_leg_hits`, `foot_hits` (all int). Crit slot damage is re-applied before every observation build because it doesn't survive `sendUpdateEntity` server round-trips (the serialized entity broadcast replaces client entities). Used by `dual_collector.py` and `collector.py` for deterministic test state setup. `crew_hits` (int) and `crew_unconscious` (bool) set the pilot's hits and consciousness on the **server's** copy of the entity, any owner (megamek branch `pilot-bridge`: `RLBotClient.setServerCrewInjector`, installed by `RLGameRunner`; knocked-out-this-round cleared, so the end phase rolls to wake up) and on the client's copy; a client-side edit would never reach the server, which resolves every pilot roll. `crit_state_on_server: true` next to a `crit_state` marks its slots destroyed on the **server's** copy too (`RLBotClient.setServerCritInjector`, megamek `pilot-bridge`), any owner: damage from an earlier phase as the server knows it, so its broadcasts carry the slots and nothing depends on the client-side re-application (without the flag the server never sees injected crit slots: its piloting rolls and Princess's view of her own unit stay pristine). Inject such damage once, before position probes: a damaged inject makes the client send an entity update whose echo can replace the client's copy mid-probe (`collect_position_probes(extra_state=...)`).
- **Building state, unit elevation and hull breach (megamek branch `rl-building-fields`, 2026-11-29; not on megamek `main` yet)**: `board.buildings` (per building hex: `cf`, `phase_cf`, `armor`, `height`, `type`, `basement`, `basement_depth`, `basement_collapsed`, `id`, `bridge`; read from the server's board, `board.buildings_source`), `board.rubble`; `units[].in_building` / `rel_height`; `units[].armor[].exposure` (-1 breached, 0 normal, 2 wet) / `breached`, `weapons[].breached`, `ammo[].breached`, `crit_state.crit_slots[][].breached`, `crit_state.heat_sinks_breached` / `jump_jets_breached`; the firing report's entities carry `elevation`, `in_building`, `rel_height`, `exposure`, `heat_sinks_breached`, `jump_jets_breached` and its weapons `breached`; `roll_log.breaches` (the breach roll and every breached location) and `roll_log.building_events` (`basement_roll`, `damage`, `skid_charge`, `wall`, `basement_collapse`, `basement_fall`, `collapse`, `collapse_damage`). `inject_state` test hooks: an entity's `elevation` (above the hex surface: 0 on a building hex = inside; with `x` / `y` a client-only position probe, alone a state sent to the server), `place_on_server: true` (the spec's `x` / `y`, `facing`, `elevation`, `prone` on the server's copy, any owner) and a top-level `buildings` list (`{"x", "y", "cf", "basement", "basement_collapsed"}` on the server's board, broadcast; a hex without a building is refused in `inject_rejected`). Readers: `tests/sim_validation/corpus.py`, `reconstruct.apply_breach`; tests `tests/test_val_bridge_fields.py`; `docs/experiments/2026-11-29-bridge-fields-and-breach.md`.
- Terminal observations have empty board/units/legal_moves with `terminated: true` and `game_outcome: "WIN"|"LOSS"|"DRAW"`

## Persistent JVM (Reset Without Restart)

By default, the JVM stays alive between games. When `reset()` is called after a completed game, Python sends `{"type": "reset"}` over the existing socket instead of killing and restarting the JVM. Java tears down the current game (server, clients) and starts a fresh one using the same TCP connection.

**Protocol flow (after terminal observation):**
1. Java sends terminal obs (`terminated: true`), then waits for reset message
2. Python sends `{"type": "reset"}\n`
3. Java creates new Server, clients, game -- sends first observation
4. If Python disconnects (EOF) instead of sending reset, Java exits gracefully

**Fallback:** If the persistent reset fails (socket error, Java crash), Python automatically falls back to a full cold restart (kill JVM, start new one, reconnect). This makes the feature backward-compatible with older Java versions that don't support the game loop.

**Performance:** Reset drops from ~3.3s (cold JVM restart) to ~0.5s (persistent), roughly doubling training SPS.

**What is kept and what is new per game (since 2026-11-25):** the JVM, the server, the RL client(s) and the agent socket are kept; the **Princess opponent is a new object every game** (`RLGameRunner.replacePrincess()`: the old client disconnects in the lounge, a new `RLPrincess` connects), and the RL side's Princess fire-control proxy is rebuilt per game (`FiringStrategy.reset()`). Units are added one at a time, so the RL unit is always entity id 1 and the opponent's units 2, 3, ….

Before that fix one Princess object played every game of a JVM that ended in VICTORY, which upstream MegaMek never does (a bot client dies on VICTORY). What she remembered was keyed by entity ids that restart at 1 each game, and it changed her play in later games (`docs/experiments/2026-11-25-princess-reused-jvm.md`):

- **No physical attacks.** `HonorUtil.brokenEnemies` kept the id of every enemy unit she had seen crippled, and `PhysicalCalculator.getBestPhysical` tests the *attacker's* id against that set. Entity ids were assigned by a race between the two clients' add-unit packets; once her own unit carried an id a crippled RL unit had had (ids swapped in one game), she made no kick or punch for the rest of that Princess object's life (until a truncated game or a cold restart replaced it). No exception was involved.
- **A pristine enemy treated as broken.** The RL unit's usual id entered the set the first time it was crippled, so in the next game her fire control and path ranker ignored the RL unit until it attacked her; that marked the RL player dishonored, also for good, after which she never again held fire on a crippled enemy.

Affected: any Java measurement of Princess over more than one game per JVM before megamek `98da86c89a` (Java-backend training / evaluation through `MegaMekEnv.reset()`, `outcome_parity.py` without `--java-fresh-jvm`). Not affected: the pytest validation and stochastic fixtures (`collector.py`, `dual_collector.py`, `fire_plan.py` start one JVM per game) and dual-bot games (no Princess mover).

**Rule for new harness code:** anything that lives across the reset and remembers a game (ids, positions, damage, per-unit flags) must be rebuilt or cleared in `runSingleGame`'s per-game path. Compare a reused JVM against `--java-fresh-jvm` when in doubt.

## Known Pitfalls

### Java edits are not compiled automatically

`JavaProcess` launches the JVM directly (`java -cp ...`) using a classpath cached in `../megamek/megamek/rl_classpath.txt` that points at `build/classes/java/main`. It never runs Gradle's compile step, so after editing anything under `../megamek/src/megamek/client/bot/rl/` you must recompile by hand or every integration/validation test silently runs the stale classes:

```bash
cd ../megamek && ./gradlew :megamek:compileJava -q
```

A validation mismatch of the form `<field> missing from Java obs (Java bridge may need updating)` right after a Java edit is the usual symptom.

### JVM shutdown race (terminal observation lost)

When a game ends, Java sends a terminal observation (`"terminated": true`) then exits. If `System.exit(0)` fires before the OS finishes transmitting the TCP data, the terminal observation is lost and Python's `readline()` hangs forever. With `AsyncVectorEnv`, this blocks all envs (they step in lockstep). Fixed on the Java side with `SO_LINGER` + a 200ms shutdown delay -- see the Java-side `CLAUDE.md` for details.

**Symptom**: training hangs after a game completes; one env's `readline()` never returns; Java logs show the terminal observation was "sent" but the JVM exited in the same millisecond.

### Java crash recovery during training

When the JVM crashes mid-game (e.g., NPE in Princess AI), `env.py` detects the broken connection within `step_timeout_seconds` (default 30s) and returns a synthetic terminal observation (`phase: "CRASH"`, `info["java_crash"] = 1`) instead of raising an exception. This allows `AsyncVectorEnv` to auto-reset the crashed env without blocking other envs. Crash counts are logged to TensorBoard (`charts/java_crashes`) and printed in training summaries as `C:{count}`.

**Config**: `step_timeout_seconds` in `MegaMekConfig` (default 30). The longer 360s timeout is still used during `reset()` for initial connection.

### Forced withdrawal is off for Princess (harness default)

Upstream's Princess follows the Forced Withdrawal rule: a crippled unit holds its fire, walks to the nearest edge and leaves (a WIN for the other side), and she holds fire against a crippled enemy until it attacks her (the honor rule). The sim models none of it, so since 2026-11-25 `RLGameRunner` plays her with it off: runner arg 26 `forcedWithdrawal` (default `false`), `JavaProcess(forced_withdrawal=...)`, `MegaMekConfig.forced_withdrawal`, `collect_game_trace(forced_withdrawal=...)`, `outcome_parity.py --java-forced-withdrawal`. Passing `true` restores upstream's behaviour; the honor rule comes and goes with the same switch (`Princess.checkForBrokenEnemies` returns at once without it). A Java record or number taken before 2026-11-25 had it on. Tests: `tests/test_val_ammo.py::TestPrincessDryBin`, `tests/test_princess_reset.py`.

### No early termination on leg loss (removed 2026-11-25)

Until 2026-11-25 `env.py` ended an episode as soon as a unit was prone with a destroyed leg (a LOSS for the RL unit, a WIN for the enemy), forfeiting the Java game. Java plays on with a legged unit, and the sim no longer ends the game there either (`docs/experiments/2026-11-25-leg-rule-removal.md`), so the Java backend plays such games out too. `info["early_termination"]` is still reported (always 0) and `charts/early_terminations` stays in the trainer's logs, so older TensorBoard runs keep reading the same tag.

### Gymnasium info dict and AsyncVectorEnv

Gymnasium's `AsyncVectorEnv._add_info()` merges info dicts from all envs into a single vectorized dict. It **cannot handle nested dicts or lists** (like `rl_unit`, `enemy_unit`, `legal_moves`) -- it recurses into them and crashes when the structure differs between terminal and non-terminal steps. The `_build_info()` method in `env.py` only returns vector-safe types: scalars, numpy arrays, and `n_legal_moves` (an int count). If you need to add new info fields, keep them flat (no nested dicts/lists).

### Unconscious pilot (prone + immobile with full MP)

When a Mech's pilot takes a hit (head hit, failed roll to avoid fall damage, ammo explosion, ejection, life-support heat, suffocation) it rolls for consciousness; on failure `crew.isUnconscious()` is true and `entity.isImmobile()` with it, although the Mech keeps its full walk/run MP. An immobile Mech gets only 1 legal move (stand still), cannot fire or make physical attacks, is hit at -4 and fails every piloting roll without dice. The pilot rolls to wake up in each end phase after the one it was knocked out in. Rules, sources and the sim port: `docs/experiments/2026-11-26-pilot-damage.md`.

**Why auto-wake exists.** It is deliberate: the user may train models whose mechs, being run by an AI, play without the pilot mechanics (knock-outs). Off by default since 2026-12-17 (user decision 2026-12-16, follow Java; T-361); the option and its smoke test stay.

**Auto-wake changes the game of a prone unit (T-361).** The `auto_wake_pilot` config option (default `false` since 2026-12-17, `true` before: every Java set and parity reference collected earlier has it on; RLGameRunner arg `autoWakePilot`, Java default `false`) makes `RLBotClient.continueMovementFor` clear the unconscious flag on the RL entity **in the RL client's copy of the game** before move enumeration (RLBotClient.java:715). The server's entity is untouched: it keeps the pilot out and its next entity update puts the client's flag back. So with auto-wake the bridge still asks the agent every round, with the legal moves and an observation of a conscious pilot. A standing unit's path compiles to nothing on the server (`isMovementPossible` rejects every step of an immobile unit; RL firing reports show `immobile` with `MOVE_NONE`). A **prone** unit's list holds the get-up paths, and upstream MegaMek lets an immobile unit's GET_UP compile (`isInPlaceAction`, MoveStep.java:3164-3170), the server playing steps up to the first illegal one (MovePathHandler.java:2502): a chosen get-up is played at target IMPOSSIBLE ("Pilot unconscious") with +1 heat, a 2d6 drawn, a fall with its damage and the pilot's automatic hit. The sim models consciousness and offers the stay alone, as Java does with the option off; it has no auto-wake mode. `tests/test_val_get_up_immobile.py::test_autowake_get_up` pins both settings (off: the sim's list exactly; on: the conscious pilot's list). Read the pilot's real state from the server's side: `units[].crew_unconscious` and the firing report's `crew_unconscious` (both from the server's entity, megamek branch `pilot-bridge`), or the firing report's `immobile` (shutdown *or* unconscious). `force_unconscious_on_turn` is client-side too: it knocks out the client's copy only, and the server never sees it. The opponent (Princess) is unaffected by both.

**Pilot rolls in the roll log** (megamek branch `pilot-bridge`): `roll_log.crew_rolls` (`entity_id`, `kind` = `consciousness` / `fall_avoid` / `wake_up` / `eject`, `hit`, `target`, `roll`, `passed`) has one record per 2d6 of the crew rules in the server's order, plus a record with `roll` -1 where the rules decide without dice (a fall-avoid roll of an unconscious pilot, a hit on a crew that is already out or a destroyed unit, the hits after the one that knocked the pilot out, a wake-up of a pilot knocked out this round); `roll_log.crew_damage` (`entity_id`, `hits`, `total`, `source` = `head` / `fall` / `explosion` / `eject` / `heat` / `suffocation` / `other`, `applied`: false when the crew was already dead, ejected or doomed) has one record per `TWGameManager.damageCrew` call. Every roll-log record of every kind carries `seq`, one JVM-wide sequence, so the order across the lists (a PSR, its fall's hit location, the pilot's rolls) is read rather than inferred; `heat_checks[].automatic` names an outcome without dice (`startup_below_14`, `startup_pilot_ko`, `shutdown_heat_30`, `shutdown_pilot_ko`). `tests/sim_validation/crew_rolls.py` turns them into the sim's dice.

**Seeded Princess games are not reproducible.** `rng_seed` reaches the JVM (`MegaMekEnv` passed it to `JavaProcess` only from 2026-11-26; before that every single-bot Princess fixture with a seed ran unseeded), but with the same classes and seed the real Princess's first movement choice can still differ between two runs, and the dice diverge from there. Dual-bot games with scripted moves are reproducible byte for byte.

**What a knocked-out RL unit looks like (auto-wake off, the default)**: `n_legal_moves=1` (the stay) for as many consecutive rounds as the pilot stays out, entity position unchanged; the bridge still asks every round, the game is neither stuck nor truncated early. Java log shows `enumerateLegalMoves: entity=... is IMMOBILE (prone=true shutdown=false crew_unconscious=true)`.

### Mid-game reset sends action instead of reset

`_reset_persistent()` sends `{"type": "reset"}` over the socket, but if the game is still in progress (not terminated/truncated), Java is waiting for an action, not a reset. Java's `ActionTranslator` can't parse the reset message (no `move_index` field), falls back to stand-still, and the game continues. Python reads the next observation thinking it's a new game. **This only affects scripts that call `env.reset()` before the game ends.** Training is unaffected because `AsyncVectorEnv` only resets after terminated/truncated.

### LOS-table short-circuit in Princess's ranking (accepted harness behaviour)

Princess's `BasicPathRanker.getCachedLos` returns a blocked line wherever the harness's `LosLookupTable` (a standing mek on each hex's floor, no water rules, the terrain at build time) has none, and otherwise computes `LosEffects.calculateLOS` on the units as they stand; upstream Princess always computes it. The two differ only where the table is blocked and the units see: a unit on a roof, both units inside a building, a table stale after a building collapse, and a dry unit drawn at a depth-2 water end hex. Measured with a scripted RL policy: 0.52 % of her Downtown move decisions, none on BattleForce 2 or Woodland; where a line differs, her move changes in 14 % of those decisions. Accepted as harness behaviour; the sim reproduces it (`princess.los_as_they_stand`), so it is a distance from upstream Princess, not a sim-vs-Java gap. A policy that perches on roofs would meet it more often. See `docs/experiments/2026-12-07-los-table-shortcircuit.md`.

### Move enumeration: walk/run dedup and safety filters

`enumerateLegalMoves()` in `RLBotClient.java` uses `getAllComputedPathsUnordered()` from `LongestPathFinder` and deduplicates to at most **two paths per (hex, facing)**: a walk-speed path (mpUsed <= walkMP) and a run-speed path (mpUsed > walkMP). Within each category, the path that moved through the **most hexes** is kept (maximizes TMM defensive modifier), with ties broken by lowest fall risk (highest PSR success probability). Run paths are only included if they provide more hexes moved than the walk path to the same destination.

Additionally, paths are filtered out if they would:
- **Collapse a building** (unit weight + 10-ton margin exceeds building CF) -- ported from Princess `PathRanker.willBuildingCollapse()`
- **Exceed fall tolerance** (cumulative PSR success probability < 0.3, i.e. >70% chance of falling) -- ported from Princess `PathRanker.getMovePathSuccessProbability()` using `SharedUtility.getPSRList()`

The walk vs run distinction matters strategically: walking has no attack penalty but lower defensive modifier; running gives +1 TMM but +1 to-hit penalty on own attacks. The `mp_used/20` per-move feature already captures this distinction, so no Python-side observation changes were needed.

### tools/debug/diagnose_reset.py

Use `tools/debug/diagnose_reset.py` to reproduce multi-env issues in isolation:
- **Test 1**: Single-process game + reset (no multiprocessing)
- **Test 2**: Same as test 1 but inside a child process
- **Test 3**: Two envs with `AsyncVectorEnv`, continues stepping through multiple auto-resets (reproduces the train_ppo.py pattern)

```bash
poetry run python tools/debug/diagnose_reset.py --megamek-dir ../megamek --test 3
```

## Debugging Java Errors

Each Java subprocess writes its stderr to a log file at `{megamek_dir}/rl_java_{port}.log`. With the default port (9999) and 4 training envs, the logs are:

```
../megamek/rl_java_9999.log   # env 0
../megamek/rl_java_10000.log  # env 1
../megamek/rl_java_10001.log  # env 2
../megamek/rl_java_10002.log  # env 3
```

The MegaMek game server inside each JVM binds port 0 (an ephemeral port the OS picks, megamek `pilot-bridge` since 2026-11-26; a random port in `[MIN_PORT_FOR_QUICK_GAME, MAX_PORT)` before, which could collide with another JVM: `BindException`). A game that fails on the Java side makes the persistent runner send a CRASH observation (`phase: "CRASH"`, terminated, no units); the validation collectors raise `JavaCollectionError` with the JVM log on it (`collector.check_crash_observation` / `raise_if_crash`) instead of recording it as a one-step game.

When you see `ConnectionError: Java process closed the connection`, the Java-side error (stack trace, OOM, etc.) will be in these log files. Check the log for the port mentioned in the error. The logging is set up in `megamek_gym/java_process.py`.
