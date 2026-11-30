# megamek-gym

Gymnasium-compatible reinforcement learning environment for MegaMek (BattleTech tabletop simulator). This is the Python side of a Java/Python bridge for training RL agents in 1v1 mech combat.

## Project Goal

**Long-term: a generalized BattleTech policy** — an agent that plays the tabletop rules well against *any* opponent (other bots, copies of itself in self-play, eventually humans), across units, boards and, over time, more of the decision space (movement first, then firing, melee, self-play, multi-unit, generalization, fog of war).

**Short-term: beat Princess at 1v1 movement in the sim.** MegaMek's built-in Princess AI is the only opponent available today, so it is the training opponent, the benchmark and the validation oracle. Beating it is the stepping stone, not the goal. **Sequencing (decided 2026-11-10):** saturate
vs-Princess performance first — generalizable observation features, then firing control and
the other Future Goals — before introducing other opponents (scripted bots, self-play). **Order
(decided 2026-11-28; "Future Goals" below):** firing control → melee + sprint → self-play →
1 vs N opponents → agent-controlled lance → one generalist model across units / boards → fog of
war; charge / DFA, jump-as-action, path choice and optional equipment are deferred. The same
ordering applies to boards (decided 2026-11-20): close the remaining win margin with single-board
specialists, firing control included, before multi-board / generalist training; `board_pool` stays
opt-in and no pooled BASELINES column is run until then. The
design rule below constrains *what the agent sees* while Princess is the only opponent, so that
the policy carries over when others arrive.

**Design rule that follows:** the agent may only be given information and training signal that would exist against any opponent — the board, the units, the rules (e.g. where the enemy *can* move), and what actually happened in play. Anything that encodes *this particular opponent's* decision procedure is a diagnostic, not a feature: it improves results against Princess that will not carry over to a different opponent, and it is unavailable in self-play. Concretely, `princess_reply_channels` (the per-destination oracle of Princess's deterministic reply) stays **off by default** and is used for ceiling measurements and privileged-information experiments only; the generalizable versions of the same idea (enemy reachable set, a learned opponent-prediction head) are the ones to make default. When choosing between two experiments, prefer the one whose gain survives swapping the opponent. See `docs/experiments/2026-11-09-reply-woodland.md` for the measurement that motivated this rule and `docs/experiments/BACKLOG.md` for the generalizable follow-ups.

## Quick Start

```bash
poetry install
poetry run pytest --megamek-dir ../megamek   # unit tests only (fast)
```

Always use `poetry run python` instead of bare `python`.

**IMPORTANT: The sim backend (`megamek_gym/sim/`) is the training backend; the Java side is a validation oracle.** The sim is several times faster than the Java bridge and requires no JVM. Implement all training-facing features (rewards, observations, config options, action dimensions) sim-first in `megamek_gym/sim/env.py` + `megamek_gym/sim/game.py`; the Java Gymnasium env (`megamek_gym/env.py`) no longer needs to keep feature parity. Grow the Java side (`../megamek/src/megamek/client/bot/rl/`) only where cross-validation requires it — collectors, roll logs, probes, and the rules behavior the sim must be validated against. Never implement a feature only in the Java backend — if it doesn't work in the sim, it doesn't work for training.

**CNN-based architecture out-performs the prior architectures, and is the primary path forward.**

## Testing

All tests are unified under pytest with markers. **Run after any non-trivial code change.**

**Java edits need a manual recompile** (`cd ../megamek && ./gradlew :megamek:compileJava -q`): the launcher runs cached classes directly and never compiles. See `docs/java-bridge.md`.

**Important: `--megamek-dir ../megamek` is always available.** The sibling `../megamek` repo is checked out and ready. Pass `--megamek-dir ../megamek` to pytest and it will launch JVMs as needed for integration and validation tests. There is no barrier to running any test suite — just use the commands below.

**How to run tests:** All test suites complete within the 2-minute tool timeout. Run them directly — do NOT use `run_in_background`:

```bash
# Unit tests (default, ~90s)
poetry run pytest -v

# Integration tests (~25s) — requires JVM
poetry run pytest -m integration --megamek-dir ../megamek -v

# Validation tests (~60s) — requires JVM
poetry run pytest -m validation --megamek-dir ../megamek -v
```

**Parallelization:** `-n auto` is the default (set in `pyproject.toml` `addopts`). Unit tests run across xdist workers. Integration and validation tests are excluded from the default run and self-parallelize via ThreadPoolExecutor when explicitly requested with `-m` (xdist is auto-disabled for both).

```bash
# Useful options
poetry run pytest -m integration --megamek-dir ../megamek -v --port 9999
poetry run pytest -m validation --megamek-dir ../megamek -v --random-actions
poetry run pytest -m validation --megamek-dir ../megamek -v --trace-workers 11
poetry run pytest -m validation --megamek-dir ../megamek -v --rng-seed 42  # deterministic Java RNG

# Stochastic tests (combat RNG — damage, crits, heat, PSR)
poetry run pytest -m stochastic --megamek-dir ../megamek -v              # single run
poetry run pytest -m stochastic --megamek-dir ../megamek -v --rng-seed 42  # reproducible run
# Parallel sweep: 5 seeds at a time, each on isolated port range (~90s for 10 seeds).
# Sessions run side by side need --port values at least 200 apart (conftest.PORT_SPAN:
# a session's JVMs listen on --port + 0..199; xdist workers use the same stride)
seq 1 10 | xargs -P5 -I{} bash -c 'poetry run pytest -m stochastic --megamek-dir ../megamek -v --rng-seed {} --port $((9999 + {} * 200))'
# Sequential fallback (stops on first failure — useful for debugging):
for i in $(seq 1 10); do poetry run pytest -m stochastic --megamek-dir ../megamek -v --rng-seed $i || break; done
```

**Typical timing** (16-core machine):
| Suite | Time |
|-------|------|
| Unit (default) | ~90s |
| Integration (`-m integration`) | ~25s |
| Validation (`-m validation`) | ~60s |
| Stochastic (`-m stochastic`) | ~90s (10-seed parallel sweep) |

**Markers:**
- *(no marker)* — unit tests: config, observation, reward, heat MP. Parallelized via xdist.
- `integration` — smoke tests: basic episode, truncation, termination, persistent reset, cross-validation, auto-wake, fixed deployment, board consistency, pilot stats, hierarchical actions, feature distributions. Self-parallelized via ThreadPoolExecutor (11 JVMs concurrently).
- `validation` — **deterministic** sim cross-validation against Java MegaMek. Scripted waypoints, no combat RNG — results are identical across runs. Used for exact cross-validation of sim logic. Self-parallelized via ThreadPoolExecutor. See `megamek_gym/sim/CLAUDE.md` for full validation details and current status.
- `stochastic` — **non-deterministic** cross-validation with combat RNG (damage, crits, heat shutdown, PSR/falls, firing). Results vary between runs. A given `--rng-seed` reproduces the dice stream (Java `SeededRandom`) and so a dual-bot game, but **not a game against the real Princess**: she breaks path-ranking ties on identity hash codes (`RankedPath.compareTo` / `hashCode`, RankedPath.java:107, 124-131), which change from JVM to JVM, so her moves and every die after them differ run to run. The single-bot Princess fixtures with coverage floors therefore play seeded games on a fixed sequence until the floor is met, bounded, failing with each seed's shortfall (`tests/sim_validation/coverage.py`). Run parallel sweeps with different seeds to find rare bugs. Each sweep run uses its own `--port` range for isolation — see sweep commands above.

The standalone scripts `tools/validation/smoke_test_all.py` and `tools/validation/validate_sim.py` are kept for manual debugging but the pytest wrappers (`tests/test_smoke.py`, `tests/test_val_*.py`) are the canonical way to run these tests.

## Architecture

The environment launches a Java subprocess (MegaMek game engine) via Gradle and communicates over a JSON/TCP socket:

```
Python (Gymnasium Env)  ←— JSON/TCP on port 9999 —→  Java (RLBotClient in MegaMek)
        │                                                       │
        ├── Receives observation JSON                           ├── Enumerates legal moves
        ├── Flattens to fixed-size float vector                    ├── Builds JSON observation
        ├── Computes reward (Python-side)                       ├── Sends obs to Python
        └── Sends action index                                  └── Translates index → MovePath
```

- **Observation spaces**: 121 base features + spatial board encoding. The **spatial/CNN** mode is the default and recommended architecture (31-channel board encoding + MultiDiscrete[n_hexes, 6] action space; 34 channels with `jump_mode="action"`). Channels include elevation, woods, rough, water, bridge, building height, road, unit positions/facings, per-destination features, rubble, and fall risk. Jump channels (31-33) encode jump reachability, MP cost, and heat cost. `princess_reply_channels: true` (sim, 1v1) appends 4 channels with the enemy's predicted position at the firing phase per destination (Princess's deterministic reply; `megamek_gym/sim/reply.py`) — an opponent-specific oracle, off by default per the Project Goal design rule; use for ceiling measurements only. `enemy_reach_channels: true` (sim, 1v1) appends 5 channels with where the enemy *can* be at the firing phase (its legal destinations; `megamek_gym/sim/reach.py`) and per-destination min / max range, LOS fraction and min range with LOS — the generalizable replacement, a rules fact valid against any opponent. `aux_enemy_coef: N` (sim, 1v1) adds no channel but an auxiliary head (`agent.EnemyHexHead`) that predicts the enemy's firing-phase hex from the chosen destination, supervised on what the opponent actually did (`info["aux_target"]`) — a learned, opponent-agnostic opponent model that shapes the shared encoder; rejected as a default in `docs/experiments/2026-11-10-aux-enemy-head.md` (learns the reply, policy unchanged). `predicted_reply_channels: <checkpoint>` (sim, 1v1, needs `enemy_reach_channels`) appends 4 channels with the reply oracle's planes computed at the enemy hex a frozen `EnemyHexHead` checkpoint predicts per destination (`megamek_gym/sim/pred_reply.py`) — the oracle's *consequence* features from a learned, opponent-agnostic source. Recovers 54% of the oracle's gain on Preta vs Hunchback (50.0 vs reach-on 42.7 vs oracle 56.1 greedy, every seed; `docs/experiments/2026-11-11-predicted-reply-channels.md`) — the default candidate for the reach + predicted-reply recipe, opt-in because the flag is a checkpoint path that must be retrained per opponent / pairing. `predicted_reply_mode: expect | conf` carries the predictor's uncertainty into the block instead of asserting its argmax hex (the planes' expectation over its top-k hexes, or a fifth confidence plane) — rejected as a default in `docs/experiments/2026-11-11-pred-reply-distribution.md` (50.4 / 49.4 vs argmax 50.0; ablation switches). `princess_reply_ghost` (oracle hex, guessed facing / movement), `predicted_reply_oracle_hex` (a perfect predictor under the predicted-reply block) and `predicted_reply_correct_prob` (the perfect predictor on a fraction of decisions: a dose of predictor accuracy) are eval-only diagnostics that split the remaining gap to the oracle: the hex is worth ≥ +3.0 to the frozen predicted-reply policies, the facing guess costs the oracle policies ≤ 2.1 (`docs/experiments/2026-11-20-oracle-ghost-facing.md`); predictor accuracy is worth ~1.1 win points per 10 accuracy points, linearly, and a predictor fine-tuned to 0.81 does not move the frozen policies (49.4 vs 50.0), so the predictor line is closed (`docs/experiments/2026-11-20-predictor-accuracy.md`). Since `054ebdd` (2026-11-25, fire control = Java's) the expected-damage planes of both reply blocks (`princess_reply_channels`, `predicted_reply_channels`; `sim/reply.py::expected_damage`) are different numbers for the same state, so checkpoints trained with either block before that commit see shifted inputs as well as shifted dynamics, and both layouts step slower because the plan search runs per candidate hex (`docs/experiments/2026-11-25-fire-plan-parity.md` section G; BACKLOG). Likewise since the herding port (2026-11-26, branch `princess-herding`) `reply.predict_replies` — the `princess_reply_channels` block, its `princess_reply_ghost` variant and the `predicted_reply_oracle_hex` / `predicted_reply_correct_prob` diagnostics — ranks Princess's replies with her herding anchor (`Game.princess_anchor`) and without the Snub-Nose PPC in her quick damage estimate, so checkpoints trained with those blocks before it see shifted inputs too (`docs/experiments/2026-11-26-princess-herding.md`). The unmoved-enemy estimate port (2026-11-28, branch `princess-unmoved`) shifts them again: Princess's AMS term (2 within one hex, `princess._sum_weapon_damage`) is shared with the moved-enemy estimate, so through `reply.py`'s ranking (`select_move`, reply.py:208) it changes `princess_reply_channels`, `princess_reply_ghost`, `predicted_reply_oracle_hex` and `predicted_reply_correct_prob` for Preta pairings at range ≤ 1; and her facing term now uses Java's `Coords.direction` (fdlibm atan, `firing.java_atan`) and front-armor bias, which changes her ranks on every pairing — checkpoints trained with those blocks before it see shifted inputs (`docs/experiments/2026-11-28-princess-unmoved-estimate.md`). The `MoveToContact` port (2026-11-28 / 29, branch `princess-mtc`) shifts them once more: `reply.predict_replies` now picks her reply from the list she ranks last (`princess_longrange.ranked_list`: her long-range list when no unit path has expected damage or none is valid, with Java's collapse rule in the validation), so the `princess_reply_channels` block, `princess_reply_ghost`, `predicted_reply_oracle_hex` and `predicted_reply_correct_prob` change wherever she switches, and the oracle steps slower there (`docs/experiments/2026-11-28-princess-move-to-contact.md`). Legacy flat and hierarchical MLP modes are deprecated but still functional. See `docs/observations-and-rewards.md` for feature breakdowns. **Caveat (2026-11-25):** every Preta vs Hunchback figure in this paragraph was measured while the sim gave the Preta half its heat capacity (one PPC per round); the same frozen policies score reach 73.3 / predicted reply 82.0 / oracle 86.5 on the corrected sim, order and gaps kept; retrained on sim `632bfc5`, reach 80.1 and oracle 90.2 (+10.1, seeds separated; predicted reply not retrained yet) (`docs/experiments/2026-11-24-preta-double-heat-sinks.md`).
- **Jump movement**: Controlled by `jump_mode` config. `"heuristic"` (default): backend auto-picks ground movement, uses jump only for hexes unreachable by walk/run — no architecture changes. `"action"`: adds a mode dimension to the action space (`MultiDiscrete[n_hexes, 2, 6]`), 3 extra observation channels, and a `mode_head` in the agent — full agent control over walk vs jump.
- **Reward**: Composable Python-side reward functions (DamageDelta, LocationDestruction, RangeAdvantage, Cover, PronePenalty, TimeCost, WinLoss). Selectable via `reward_mode` config; `time_cost`, `shaping_anneal_start`, `draw_penalty`, `win_loss_scale`, `potential_shaping` and `cover_requires_los` (default on in the sim since 2026-11-17: cover is paid only while an enemy has line of sight to the RL unit) are ablation switches (see `megamek_gym/sim/CLAUDE.md` for the table). See `docs/observations-and-rewards.md` for component details.

Newline-delimited JSON over TCP (default port 9999). See `docs/java-bridge.md` for protocol details, persistent JVM reset, and known pitfalls.

## Dependencies on `../megamek` Repo

This project requires a sibling checkout of the [megamek](https://github.com/MegaMek/megamek) repo with RL bridge files added. When the Java implementation is relevant to the issue (e.g., debugging protocol errors, changing observations/actions/rewards), read the corresponding Java-side code in `../megamek/src/megamek/client/bot/rl/`. Start with `../megamek/src/megamek/client/bot/rl/CLAUDE.md` for Java-side architecture and known limitations.

The Java side lives at:

**`megamek/src/megamek/client/bot/rl/`** inside the `megamek` Gradle module — from this repo: `../megamek/megamek/src/megamek/client/bot/rl/`

| File | Purpose |
|------|---------|
| `RLGameRunner.java` | Headless game lifecycle manager; entry point launched by Gradle |
| `RLBotClient.java` | Bot client that opens a `ServerSocket` bridge to the Python agent |
| `ObservationBuilder.java` | Serializes full game state (board, units, legal moves) to JSON. Emits each unit's base Battle Value (`bv`), registered by `RLGameRunner.addUnit()` via `registerBaseBV()` while the entity is pristine. Weapon damage for cluster weapons (SRM/LRM) is serialized as effective damage (rackSize × per-missile damage: SRM=2, LRM=1) rather than the raw `getDamage()` sentinel (-2). |
| `RollLog.java` | Static collector for dice roll outcomes during weapon/PSR/heat resolution. Enabled per-game by RLGameRunner; read+cleared by ObservationBuilder each observation. Used for deterministic cross-validation. |
| `NoFiringStrategy.java` | No-fire strategy: sends empty attack vector during firing phase (used for dual-bot validation tests) |
| `ActionTranslator.java` | Parses `{"type": "action", "move_index": N}` and returns the corresponding `MovePath` |
| `RewardCalculator.java` | Tracks armor/internal damage between steps; computes per-step and episode rewards |
| `LosLookupTable.java` | Precomputed LOS for all hex pairs; built once per JVM, cached in `RLBotClient` |
| `SeededRandom.java` | Deterministic `MMRandom` subclass wrapping `java.util.Random(seed)`. Installed via `Compute.setRNG()` when `rngSeed` arg is set. |
| `CLAUDE.md` | Architecture docs and known limitations for the Java side |
| `smoke_test_agent.py` | Minimal Python script that connects to the bridge and sends random actions |
| `verbose_smoke_test.py` | Dumps full JSON observations for debugging |

**Gradle task** in `megamek/build.gradle` (~line 596):
```
./gradlew :megamek:runRLGameRunner -PrlArgs="unit1|unit2|board|port|timeout|maxSaves|paranoidSave|rlStartPos|oppStartPos|rlDeployment|firingStrategy|maxGameRounds|perfLog|opponentType|forceGC|memLog|autoWakePilot|forceUnconsciousOnTurn|rlFixedX|rlFixedY|oppFixedX|oppFixedY|enableGameReports|validateCaches|scriptedRolls|rngSeed|forcedWithdrawal"
```
Launches `RLGameRunner.main()` with pipe-delimited arguments. All args are optional and positional. Key options: `unit2` (opponent) accepts comma-delimited names for multiple opponents (e.g., `"Jenner JR7-D,Locust LCT-1V"`); `oppFixedX`/`oppFixedY` accept comma-delimited coordinates (e.g., `"5,10"`/`"3,12"`); `firingStrategy` accepts `"princess"` (default), `"naive"`, or `"none"` (no firing); `opponentType` accepts `"princess"` (default) or `"rl"` (second RLBotClient sharing the same socket, for dual-bot validation); `rngSeed` accepts a long integer for deterministic RNG (-1 = disabled, ignored if `scriptedRolls` is set); `forcedWithdrawal` (`true` / `false`, default **false**; `MegaMekConfig.forced_withdrawal`) switches Princess's Forced Withdrawal rule, and her honor rule with it, back on. See `megamek/src/megamek/client/bot/rl/CLAUDE.md` for the full arg reference table.

**Documentation**: `docs/rl-python-side.md` in the megamek repo contains the original task spec for this Python environment.

## Project Structure

```
megamek_gym/
├── __init__.py          # Gymnasium env registration (MegaMekGym/MegaMek-v0)
├── argutil.py           # argparse helpers: strtobool (distutils' was removed in Python 3.12)
├── agent.py             # Agent/HierarchicalAgent/SpatialHierarchicalAgent nn.Modules, EnemyHexHead auxiliary enemy-position head (aux_enemy_coef) + its masked loss, checkpoint loading
├── config.py            # MegaMekConfig dataclass with YAML save/load
├── env.py               # MegaMekEnv — full Gymnasium.Env implementation
├── java_process.py      # JavaProcess — subprocess wrapper for Gradle launcher; MEGAMEK_RL_DEBUG=heat,physk,melee,paths turns on the bridge's cross-validation dumps (-Drl.debug.<name>, megamek RLDebug, off by default)
├── observation.py       # Flattens variable JSON observations → fixed float array
├── oracle.py            # Search oracle library: Game cloning rollouts, candidate scoring, regret, situation breakdowns
├── checkpoints.py       # Checkpoint retention: MEGAMEK_KEEP_CHECKPOINTS prunes step_*.pt to newest + milestones (latest.pt untouched)
├── bc.py                # Behavior cloning from the oracle: obs-carrying datasets (_obs.npz), replay verifier, label rules (best_cand / confirmed-regret), candidate-renormalised CE loss + metrics
├── pytest_plugin.py     # pytest11 entry point: registers --megamek-dir, --port CLI options; resolves --megamek-dir once per session (megamek_dir_for: cwd, this checkout, main checkout) and names a fallback tree in the report header
├── resources.py         # Per-lane torch thread sizing (MEGAMEK_TORCH_THREADS; queue derives it from --parallel) and the PPO update chunk size (MEGAMEK_UPDATE_CHUNK; default 64 on CPU); `tune_gc`: a sim process's cyclic GC after its first game (gc.freeze + young threshold 10,000; training env workers and eval.py; MEGAMEK_GC_TUNING=0 off)
├── reward.py            # RewardFunction base class + DamageDelta, ExpectedDamage, LocationDestruction, WinLoss, Composite
├── run_records.py       # Per-run experiment records (runs/<run>/run.json): git capture, status, eval records
└── telemetry.py         # SystemTelemetry: per-update CPU/RAM/GPU sampling → TensorBoard sys/ metrics + pressure warnings

configs/
├── default.yaml         # Default: Trebuchet mirror, sim backend, CNN architecture
├── asymmetric.yaml      # COM-2D (RL) vs Flea FLE-15 — Java backend only (units not in sim)
├── quick_test.yaml      # Fast smoke test settings (Java backend, CNN)
├── sanity_check_cnn.yaml # CNN spatial agent with sim backend
├── desert_mountain.yaml  # Desert Mountain 2 map (rough terrain, high elevation)
└── docker_smoke.yaml     # Tiny sim run for smoke-testing the Docker inbox daemon

docs/
├── sim-status.md        # Sim feature-status tracker (single source of truth for sim rules coverage)
├── observations-and-rewards.md  # Observation channels and reward component breakdowns
├── training.md          # Training commands, hyperparameters, evaluation, queue, experiment tracking
├── java-bridge.md       # TCP protocol, persistent JVM reset, known pitfalls
├── benchmarking.md      # Performance/memory benchmarking commands
├── demo-figures.md      # README replay GIFs and learning curves: what a panel shows, regenerating them from a demo run (make_progression.py), the renderer (game_gif.py), seed-choice rule
├── remote-compute.md    # Remote CPU box plan: workload profile, cost estimate, Docker usage (Dockerfile + compose.yaml at repo root), operating model
├── hybrid-compute-plan.md  # Plan (not implemented): workstation as an opportunistic worker that claims entries from the box's active queue while idle
├── self-play-plan.md    # Implementation plan for self-play training
├── rl-python-side.md    # Original task spec for the Python environment
└── experiments/         # Curated experiment log (checked in — durable record; runs/ is gitignored)
    ├── README.md        # Index table of experiments
    ├── BASELINES.md     # Standing scoreboard: greedy win % per unit × board mirror pairing under the current recipe; later recipes add a column (regenerate with tools/analysis/survey_table.py)
    ├── SUMMARY.md       # One-page narrative of the experiment log (linked from the top-level README)
    └── TEMPLATE.md      # Per-experiment template: hypothesis, runs, results, conclusion

README.md                # GitHub landing page: overview, results, quick start (figures in docs/img/, regenerate with docs/img/make_figures.py)
Dockerfile, compose.yaml # CPU-only training image + inbox-daemon service for the rented box (docs/remote-compute.md "Docker usage")
tools/                   # Supporting scripts, run from the repo root as `poetry run python tools/<group>/<script>.py`: analysis/ (probes, diagnostics), bench/ (perf, memory), debug/ (one-off investigations), validation/ (smoke tests, sim-vs-Java), viewer/ (hex map, game replay HTML)
tools/validation/smoke_test_all.py        # Consolidated smoke test — run after any RL bridge changes
tools/validation/smoke_test.py            # Quick single-episode integration test with live Java process
tools/validation/smoke_test_truncation.py # Tests max_game_rounds truncation (RL bot stands still)
tools/bench/perf_test.py             # Multi-env startup timing and diagnostics
tools/bench/mem_benchmark.py         # Measure memory usage across N parallel environments
tools/bench/mem_growth.py            # Track JVM memory growth over many games (single JVM)
train_ppo.py             # CleanRL-style PPO training script (update runs each minibatch in cache-sized chunks with accumulated gradients; docs/training.md "Update chunk")
train_queue.py           # Training queue runner: configs/queue YAMLs, parallel lanes, --detach (background), --inbox daemon, eval/oracle entries incl. dependents (`evals:` / `after:`) that launch when their run succeeds
tune_envs.py             # Calibrate num_envs for max throughput (short real training runs per candidate)
tune_lanes.py            # Calibrate lane count x torch threads per lane for max aggregate throughput on one machine (K real lanes via train_queue.py per grid arm)
sync_runs.py             # Pull results (run.json, events, latest.pt, evals/, oracle/*.json, queue state) from a remote box's runs/ via rsync; stamps runs/.sync_last.json, serializes on runs/.sync.lock
box_watch.py             # Event watcher over the synced runs/ tree (no ssh): one line per run finish/crash, stall + recovery, eval/oracle record, lane start, inbox move, RAID alert, stale sync; `ok` heartbeat; --until-event / --until-idle exits; baseline survives restarts (runs/.box_watch_state.json)
box_status.py            # Remote box report: sync pull + host health (RAID, reboot, fail2ban, RAM/load/disk, container) + inbox/daemon log tail + experiments.py status; --brief adds "since last check" change detection and the next lane to finish (the monitoring-tick command)
tb_summary.py            # TensorBoard run analyzer (text summaries, diagnostics, comparison)
experiments.py           # Experiment tracking CLI: list/show/compare/md/note/tag + status/stop/wait over runs/*/run.json
eval.py                  # Evaluation script for trained checkpoints (persists results to runs/<run>/evals/)
tools/clean_saves.py           # Delete training artifacts (saves, run dirs, logs, heap dumps)
tools/analysis/analyze_full_moves.py    # Compare current (longest-only) vs full (Pareto frontier) legal moves
tools/analysis/analyze_move_distributions.py  # Multi-game legal move distribution analysis with matplotlib charts
tools/viewer/visualize_hex_map.py     # Interactive hex map viewer: board terrain, reachable hexes, unit positions
tools/viewer/game_viewer.py           # Combined hex map + transcript viewer (side-by-side HTML)
tools/viewer/training_inspector.py    # Training inspector: seeded sim games of a checkpoint (checkpoint x seed; `--mode sample` = the trainer's rollout call, `greedy` = eval) as one self-contained HTML page (page source: tools/viewer/training_inspector_page.html.tmpl): per decision the env's observation bit-exact (every board channel as a map, the base feature vector by name), the action masks, the destination distribution / unmasked logits / facing distribution per hex, value, log-prob, entropy, reward components, return / TD error / GAE advantage (trainer's formula, checkpoint's gamma / lambda), round events; the displayed distributions are checked against `get_action_and_value`'s log-prob and value while recording (exits on a mismatch). Sim + CNN checkpoints only
tools/viewer/game_gif.py              # README replay animation: seeded sim games as side-by-side GIF panels (units as facing darts with trails, volleys as beams, hit-point bars, range readout, per-side cover row (the terrain's to-hit penalty on shots at each side, single-game panels), result banner, running won / lost / drew count over several seeds); `scan` lists outcome per seed per checkpoint, `render` plays `label|sublabel|checkpoint-or-random[|seeds]` panels; light / dark themes
docs/img/make_progression.py          # README training-progression figures from a demo run per matchup (`--matchup treb_mirror | preta_hb`; configs/demo/*_progression.yaml: scoreboard recipe, checkpoint every 4 updates): `eval` = greedy win % of a checkpoint ladder + random moves → docs/img/progression_<matchup>.json (checked in), `draw` = learning curve (progression_<matchup>_curve_*.png), four-stage replay GIF (progression_<matchup>_*.gif) and trained-agent GIF (trained_<matchup>_*.gif), light + dark; one looping game per stage: the replay seed = the first seed on which every stage's game ends in that stage's most common outcome over its evaluated games at a usual length for it (middle half of the 150-seed pool) (recorded in the JSON; `games` > 1 in `MATCHUPS` plays a window of consecutive seeds whose wins per stage match the win rates instead); the GIFs can be redrawn only while the run's checkpoints exist locally
tools/bench/bench_sim.py             # Profile sim latency (per-phase breakdown) and memory usage; measures the tree it lives in (puts its repo root first on sys.path, so a worktree's copy is not shadowed by the editable install)
tools/validation/validate_sim.py          # Cross-validate Python sim against Java MegaMek (tiered tests)
tools/analysis/diagnose_features.py     # Test if critic features can predict returns (sklearn R² diagnostic)
search_oracle.py         # Greedy 1-ply search oracle: rollout-scored candidates vs the agent's action, per-decision regret (persists to runs/<run>/oracle/; --save-obs adds a BC dataset)
oracle_replay.py         # Regenerate observations for recorded oracle games by deterministic replay (verified against the record) → oracle_<ts>_obs.npz
train_bc.py              # Behavior-clone the oracle's hex choice into the dest head (fine-tune / head-only / fresh; use --label-rule confirmed); checkpoints load in eval.py + search_oracle.py
tools/analysis/opponent_displacement.py # Size an `opponent_move_epsilon` probe before running it: plays games with every Princess move perturbed and reports hex displacement / range change vs her deterministic reply
tools/analysis/survey_table.py          # Rebuild the mirror-survey tables (docs/experiments/BASELINES.md) from runs/*/run.json + own-board evals/ (skips --config evals); marks cells whose evals ran on changed (†), mixed (‡) or unrecorded pooled-list (§) opponent zones
tools/analysis/transfer_table.py        # Cross-board transfer tables: per unit, trained-on × evaluated-on greedy win % from the survey runs' --config eval records (docs/experiments/2026-11-14-cross-board-transfer.md)
tools/analysis/mirror_draw_diagnosis.py # Replay N greedy games from a checkpoint and classify how they end (never met / stalled / decided: weapon damage, kick / punch damage and hit points lost per side, distance, LOS-less rounds, building rounds); seeds match game_viewer.py --seed; also counts games in which the opponent was crippled by Java's rule before the end (Java's Princess would have withdrawn)
tools/analysis/engage_value.py         # What engaging a parked opponent is worth: scripted go-round arms (walk[:R] / hybrid / latch) vs a checkpoint on the same seeds and opponent start hexes (Downtown cul-de-sac presets), W / L / D, paired differences, returns under the training reward and break-even `time_cost` / `draw_penalty`, per-arm standoff reading (games reaching a standoff, street distance at it → nearest reached) (docs/experiments/2026-11-24-engage-value.md)
tools/analysis/enemy_head_ceiling.py   # Offline accuracy ceiling of the predicted-reply predictor: collect the pred policies' own decisions (obs, destination, facing, enemy's actual hex), fit EnemyHexHead variants supervised (frozen / fine-tune / scratch / +facing), held-out top-1 by game
tools/analysis/privileged_critic_probe.py # Offline precheck for a privileged critic: collect the pred policies' decisions with the Princess-reply planes for the same states, fit fresh critics with / without them (+ own-reward control), held-out R² of the return by game (rejected the row without training, docs/experiments/2026-11-24-privileged-critic-probe.md)
tools/analysis/heat_capacity_effect.py # Replay a checkpoint's seeded greedy games under the pre-2026-11-24 rules (1 heat per sink, autocannon ammo never spent) and the current ones: W / L / D, weapons per firing round, damage per round per arm (`trained` / `ammo` / `heat` / `fixed`); sized the Preta double-heat-sink fix (docs/experiments/2026-11-24-preta-double-heat-sinks.md)
tools/validation/game_hash.py           # Game-log hash gate for sim speed-ups: seeded whole games (random legal actions; `--long`: the long-game cells, a scripted engage-and-survive driver) folded into one digest each (steps, observations, masks, every enumerated move list, round_log); `record` / `check tests/data/game_hashes.json` (296 games, 37 cells; ~1 min at --jobs 12) and `check tests/data/game_hashes_long.json` (64 long games, 8 cells) / `time` (ms per step and in the pathfinders); both references re-recorded on `batch-final` sim `7830c0d` (2026-11-29: the sim-fix batch — skid rule, unmoved-enemy estimate, water cover, deep-water jump, lazy LOS table, RL legal-list fixes, Princess MoveToContact; the digest also folds `candidate_end_states` since then; were merged master `aca1cfc`, before that sim 632bfc5), compiled and pure-Python forms identical; never re-record a reference on a changed sim to pass a speed-up — only after an intended behaviour change, from a clean commit, once both pathfinder forms record identical digests; a speed-up is accepted only on IDENTICAL in both pathfinder forms (docs/experiments/2026-11-26-fast-pathfinding.md)
tools/build_pathfind.py                 # Build the optional compiled pathfinder megamek_gym/sim/_pathfind.c (top-level module _megamek_pathfind, in place or --build-lib DIR; CC / CFLAGS honoured; always compiles, then exits 1 unless the new module carries the sources' fingerprint); movement uses it only when built from the sources beside it (fingerprint of _pathfind.c + movement.py + board.py, megamek_gym/sim/pathfind_source.py: any edit to them makes a build stale), else the Python body with a once-per-process-tree warning when a build was expected (MEGAMEK_PURE_PYTHON_PATHFIND=1 forces Python, MEGAMEK_EXPECT_COMPILED_PATHFIND=1 warns on a missing build and makes train_ppo.py / eval.py exit at start unless the compiled form runs); run.json `pathfind` / eval records say which form ran (`experiments.py show`, `(py)` after a running run's SPS in `status`)
tools/validation/outcome_parity.py      # Top-down sim-vs-Java instrument: whole games on both backends under one scripted policy (vs Princess, and both sides scripted), compared by outcome, ending class, length and a per-game panel; no sim-side switches left (--sim-leg-end, --sim-order and --sim-fire are gone: the sim does all three natively since 2026-11-25); Java records kept per seed, so a sim-only rerun after a rule change takes seconds per cell; the RL side's scripted policy is `--policy engage` (hold a standoff range, default) or `--policy park:X,Y` (go to a hex and stand, the parking cells); `gate` / `reference build`: the whole-game parity gate (tools/validation/parity_gate.py) (docs/experiments/2026-11-25-outcome-parity.md)
tools/validation/parity_gate.py         # Whole-game parity gate (validation-gap audit plan item 3), as `outcome_parity.py gate`: this tree's sim plays every stored Java cell of tools/validation/parity_reference.json (fixed seeds per cell; 25,000 games, 18 min at --workers 6 on a loaded workstation; `--only REGEX` for a subset, `--out` keeps the sim records, `--sim-records` re-reads them), start pairs pooled per group (arm, units, board, policy), WIN / LOSS / DRAW / CAP (round cap) gap sim − Java read against docs/experiments/parity_accepted.json: ok / KNOWN (an accepted gap, printed with its cause every run) / MOVED (a gap moved ≥ 5 points, toward / away from Java) / BRANCH (a quantity became flagged or stopped being flagged) / NEW / UNATTRIBUTED, exit 1 on any but ok / KNOWN; `--record --causes` writes the table (after review, on the integrated tree); ammunition panel rows left out (Java counts bins in destroyed locations). `outcome_parity.py reference build` rebuilds parity_reference.json (checked in: Java counts, panel sufficient statistics, seeds, per-file sha256 / megamek commit) from the stored records under runs/outcome_parity/ named in tools/validation/parity_sources.json (sets verified against meta.json / provenance.json: settings, forced withdrawal off, megamek commit, every record's policy seed; one Java game per policy seed; the excluded sets with their reason)
tools/validation/java_corpus.py         # Java state corpus (audit plan item 2): `collect` dual-bot Java games with weapon fire keeping every observation (legal moves with paths, pre-filter verdicts, firing reports) under runs/java_corpus/<megamek hash>/games/, `ingest` stored record sets, `compare` every two-sided comparator of tests/sim_validation/corpus.py on every state, `report` (composition, residual classes, mechanisms), `slice` the checked-in fixture, `pin` its per-state record; never re-pin to pass: a mechanism total in tests/test_java_corpus.py is lowered by hand in the commit that fixes the rule (docs/experiments/2026-11-29-java-state-corpus.md) Since 2026-11-29 (megamek branch `rl-building-fields`, not on megamek `main`): `collect --cells ac10|skid|topup --boards ... --raw DIR`, `probe --kind allhex|inside` (Downtown: every hex, and every building hex from inside), `breach` (hull-breach audit of the four `F-breach` classes from Java's breach flags) and `buildings` (building-state audit: rubble against "inside", collapses, basement rolls); sets land under runs/java_corpus/<megamek commit>/ with commit and branch in each game's meta (docs/experiments/2026-11-29-bridge-fields-and-breach.md); `slice-breach` / `breach-episodes` build the hull-breach fixtures (every breached fire / unit state; every replayable fall and water entry of the raw observations: tests/test_java_corpus_breach.py, tests/test_breach_replay.py)
tools/validation/legal_list_states.py   # Fixture of the RL legal-list fixes of 2026-11-29, cut from the Java state corpus: every corpus decision of the state classes fixed (prone unit with jump MP + executed jumps, prone with a destroyed gyro, prone start through water, unit on a deck / roof, bridge in reach on BattleForce 2) with the part of Java's record their tests compare; `build` writes tests/data/legal_list_states.json.gz
tools/validation/test_delta.py          # Reviewer's test delta between two git refs (read-only, `git show` + AST, no checkout; base = merge base unless --exact): test IDs removed / added / renamed-looking, shadowed tests, changed / removed asserts per function tagged (`==` -> `>=`, now a floor, numbers, `%` added, denominator changed, clauses added), literal `range(...)` seeds, changed pinned UPPER_CASE constants, floors and `%` in new tests; plain text by file, exit 0 always (validation-gap audit plan item 1b)
tools/analysis/leg_loss_followup.py    # From outcome_parity.py Java records: after a unit loses a leg (or both), rounds to the end of the game, how it ends, share of rounds it takes damage, distance (docs/experiments/2026-11-25-leg-rule.md)
tools/analysis/physical_split.py       # Physical-phase split of an outcome-parity Princess cell, sim vs Java: Java records with the per-observation capture (`obs_cap`) against sim games of the same cell (same scripted policy and seeds), split by ending, adjacency (onsets, who closed / broke it), Princess's kicks / punches (to-hit, hit rate, damage, location), piloting rolls after kicks, non-physical damage per round (docs/experiments/2026-11-26-preta-cell-split.md)
tools/analysis/princess_start_hexes.py  # Measure which start hexes the sim's Princess never fights from (stationary opposing unit on every hex of the opposite strip, 40 rounds, share of games without line of sight) per board, unit and strip; default cut = share ≥ ½ with a 0.3 margin on its strip and parking where Java's Princess parks; `build --write` regenerates megamek_gym/sim/passive_opponent_starts.json, the opponent start hexes MegaMekSimEnv cuts out by default (`exclude_passive_opponent_starts`; docs/experiments/2026-11-25-passive-opponent-starts.md)
tools/analysis/fire_variants.py        # Firing headroom without training: the RL unit's plan replaced by a scripted variant (no / cooler / hotter heat penalty, heat-neutral cap, hold ammo, none) or a per-decision rollout search over them, via a tool-level patch of `Game._fire_plan`; paired seeded greedy games of a frozen checkpoint, share of firing phases in which each variant's plan differs (docs/experiments/2026-11-25-firing-headroom.md)
tools/validation/skid_states.py         # Java moves that run and turn on pavement with Java's dice: dual-bot games on the paved boards (scripted policy preferring moves with a roll, no weapon fire), `collect` then `build --write` → tests/data/skid_states.json.gz, the fixture of tests/test_skid.py
tools/validation/princess_physical_states.py # Real-Princess decisions with Java's per-path physical terms of her path score (own kick, enemy kick, flank kick, both kick to-hit numbers) with the bridge's `rl.debug.physk` dump (megamek `RLDebug`, off by default; the tool turns it on via `MEGAMEK_RL_DEBUG`); writes tests/data/princess_physical_states.json.gz, the fixture of tests/test_princess_physical.py
tools/validation/princess_path_states.py # Real-Princess move decisions with her candidate paths (the list handed to her ranker, the ranked set with ranks) from the bridge's `rl.debug.paths` dump (megamek `RLDebug`, off by default; the tool turns it on via `MEGAMEK_RL_DEBUG`), any board, `--rl-start` / `--opp-start` / `--max-rounds` for fixed start hexes; `--compact` builds tests/data/princess_path_states.json.gz, the fixture of tests/test_princess_candidates.py (packed path records, sorted and delta-coded; `load_fixture`); with megamek branch `rl-mtc-dump` also her long-range paths (`lr`: search inputs and both paths, each ranking pass, the list she built), `--compact --no-heatmap` builds tests/data/princess_longrange_states.json.gz (keeps the logged anchor and her logged armor total), the fixture of tests/test_princess_longrange.py
tools/analysis/princess_reply_probe.py  # Precheck for the Princess-reply channels: replays oracle records, lets Princess reply to every scored candidate, reports within-decision R² gain of reply features over current features

tests/
├── conftest.py               # Shared fixtures: megamek_dir, base_port, java_trace
├── test_config.py            # Config parsing, validation, and YAML roundtrip tests
├── test_cross_validation.py  # Python-vs-Java cross-validation (hex distance, firing arcs)
├── test_observation.py       # Observation flattening correctness tests
├── test_reward_core.py       # DamageDelta, WinLoss, LocationDestruction, Composite reward tests
├── test_reward_hex_geometry.py  # Hex distance, bearing, firing arc tests
├── test_reward_range.py      # Range quality and RangeAdvantageReward tests
├── test_reward_cover.py      # Cover value and CoverReward tests
├── test_reward_prone.py      # Prone status and PronePenaltyReward tests
├── test_reward_expected_damage.py  # Hit probability and ExpectedDamageReward tests
├── test_ammo_rules.py        # Sim rules pinned by test_val_ammo.py: ammo conservation thresholds, prone no-twist, Unit.is_crippled, dry weapons in Princess's estimate, empty-bin crit slot; a crippled Princess keeps closing (no forced withdrawal, as the Java harness default)
├── test_oracle.py            # Game.clone isolation, greedy/top-k helpers, encode_game, rollouts, search_oracle CLI
├── test_bc.py                # Oracle obs datasets (--save-obs), replay verifier, aggregation/splits/labels, candidate CE loss, train_bc CLI
├── test_reply.py             # Princess-reply channels: config validation, channel layout, reply hex vs the live Princess move, encode_game parity, checkpoint load
├── test_reach.py             # Enemy reachable-set channels: config validation, channel layout, mask vs the enemy's live destinations, brute-force values, encode_game parity, checkpoint load
├── test_pred_reply.py        # Predicted-reply channels (predicted_reply_channels): config validation, layout, predictor checkpoint checks, block vs oracle geometry / perfect predictor / moves-second, info accuracy fields, encode_game parity, batched head, valid-only aux path, trainer helper, checkpoint load; `predicted_reply_mode` expect / conf blocks vs the argmax path
├── test_aux_head.py          # Auxiliary enemy-position head (aux_enemy_coef): config validation, env aux_target vs the live game, trainer final_info overlay, head shapes/masking/gradients, fused-vs-concat equivalence, masked loss, checkpoint round trip
├── test_enemy_head_ceiling.py  # tools/analysis/enemy_head_ceiling.py: collect on random-weight checkpoints, by-game split, frozen probe == env predictor, mini fit CLI
├── test_privileged_critic_probe.py  # tools/analysis/privileged_critic_probe.py: collect on a random-weight checkpoint, reply planes == the oracle env's block, return targets, by-game split, mini fit CLI
├── test_heat_capacity.py     # Heat capacity vs sink count: every template's sink count and type against its MTF, dissipation, destroyed double sink, water bonus, the Preta's Princess heat budget
├── test_fire_variants.py      # tools/analysis/fire_variants.py: variant plans = best_firing_plan with one input changed, patches restored, princess arm = the unpatched game, search over princess alone = princess, seeded repeat, CLI
├── test_heat_capacity_effect.py  # tools/analysis/heat_capacity_effect.py: legacy heat / ammo patches apply and restore, the four arms on a random-weight checkpoint, CLI
├── test_board_pool.py        # board_pool (multi-board training): config validation, per-env board assignment in train_ppo.make_env, shared obs shape, board_tag
├── test_deploy_connectivity.py  # Deployment zones drop hexes a unit can never leave (Downtown sealed pocket): reachable_closure, per-unit zones, open boards unchanged; cover_requires_los in the sim
├── test_passive_starts.py    # Passive opponent start hexes (sim/deploy.py, passive_opponent_starts.json): data vs the default rule, per-strip filter, keyed by the opponent's unit, swapped sides / E-W axis, missing data = no filter, legacy configs off, zone records + survey_table markers, the file reproduces the tool on two hexes, the tool's game and CLI
├── test_opponent_epsilon.py  # opponent_move_epsilon / top_k: config validation, rank_moves vs select_move, randomized opponent picks (top-k > 0 among her validated candidates, top-k 0 over her whole legal-move list), env passthrough
├── test_training_inspector.py # tools/viewer/training_inspector.py: recorded observations / masks / rewards = a replay of the recorded actions on a fresh env (bit-exact), displayed distributions = get_action_and_value (log-prob, entropy, value), GAE = the trainer's loop, feature / channel names on the encoded indices, jump_mode="action" mode stage, mismatch aborts, CLI page embeds the record
├── test_training_inspector_ui.py # The inspector page in a real browser (Playwright dev dependency + its Chromium, `poetry run playwright install chromium`; skipped when either is missing): step keys / buttons / slider / timeline click, hex hover and pin, every overlay, channel gallery, game selector, mode stage and aux-head overlay, light + dark, no page errors, on-screen numbers = the record
├── test_game_gif.py          # tools/viewer/game_gif.py: record follows the round log, seeded replay identical, per-frame state (positions, hit points, volleys only after both moves, held end), stills in both themes, GIF series, scan / render CLI with the record cache
├── test_mirror_draw_diagnosis.py  # tools/analysis/mirror_draw_diagnosis.py: per-game classification on a random-agent checkpoint, summary shape, CLI + JSON output
├── test_engage_value.py      # tools/analysis/engage_value.py: street-distance map, scripted walker legality, standoff driver (hybrid / latch), pinned opponent start, return terms + break-even vs the env's time_cost, paired arms, CLI
├── test_transfer_table.py    # tools/analysis/transfer_table.py + survey_table.py own-board filter on synthetic run dirs / eval records
├── test_opponent_displacement.py  # tools/analysis/opponent_displacement.py: perturbation stats on a random-policy game, patches restored, seeded repeat, CLI
├── test_hull_breach.py       # Hull breach from Java source (no JVM): exposure per hex / prone state / bridge deck, no-dice breach without armor, the 10+ roll after damage before the critical roll (weapon, kick, ammunition explosion: what the stored Java games cannot pin), every consequence (weapons, bins, sinks, jets, AMS, leg = every actuator out, engine slots, arm with torso, center torso, head, crippled, BV, unit record), critical hits on breached slots, walking into water with a bare leg and the end-of-movement rolls, fall height on entering a hex, a skid's end, clone / reset, seeded water games
├── test_run_damage_roll.py   # The piloting roll for running with a damaged hip or gyro when the move is played (`MovementPhaseMixin._resolve_run_damage_psr`; Java MovePathHandler.java:516-520), rule tests from source without a JVM: run vs walk vs jump, gyro / hip targets, sprint +2, the roll after the get-up roll and after a leg flooded on the way, the fall in place (the move stays a run), dry after running ashore, `runs_with_damage` = the condition of `movement.run_damage_probability`; on Java's dice: test_breach_replay.py::TestRunningWithDamage (77 stored Java moves, branch hull-breach-run-damage)
├── test_breach_replay.py     # Hull breach on Java's dice (no JVM): 1,375 episodes of 460 Java games (tests/data/breach_episodes.json.gz, megamek rl-building-fields 4df46c5cb8; `java_corpus.py breach-episodes`) replayed in roll-log order through the sim's fall / exposure / damage code (tests/sim_validation/breach_replay.py): every breach roll, breach, hit location, critical and pilot roll in Java's order, the unit against Java's next observation; fall heights from the board (`PsrMixin.moving_fall`); eight seeded-error controls; `TestMoveReplay`: 1,408 of the fixture's 1,446 episodes a second time through `Game._execute_move` / `_resolve_movement_end` (the unit's move taken from Java's legal-move list by its later records: 682 jumps, 469 walks, 219 failed get-ups, 38 falls on a first step into water): fall height of a step and of a jump's water landing, a jump's dry locations (one Java record), the phase-end rolls, the move's type; differences of the sim's fall on a step and of a failed get-up's type set aside by name and counted
├── test_java_corpus_breach.py # Hull-breach consequences against stored Java states (no JVM): all 942 fire states with a breached attacker + 644 breached unit states (tests/data/java_corpus_breach_states.json.gz, `java_corpus.py slice-breach`), per state and per mechanism (`F-breach` 1,125 without the rule → 6), controls both ways, native state = the groundwork's `apply_breach`
├── test_unit_templates.py    # Sim template facts fixed 2026-11-25 (no JVM): Trebuchet leg sinks, UrbanMech head sink slot, Preta CASE not hittable, stand-up heat
├── test_pilot_damage.py      # Pilot damage (no JVM): consciousness rolls per hit, death at 6, head hits after their criticals, the fall's avoid roll, ammo explosion hits + ejection roll, life-support heat, suffocation, wake-up order, an unconscious mek's effects (stand still, no fire / kick, −4, PSRs fail), reactor-shutdown PSR, Java's assembled end-of-phase piloting roll (every pending trigger's value; automatic triggers / bases), crew abandonment after a kill, the 19+ ammo roll with dry bins, game end, clone, env asks with one move, observation vector unchanged
├── test_aimed_shots.py       # Princess's aimed shots at an immobile mek (no JVM): location rule, aimable weapons, to-hit unchanged, the 6-8 hit-location dice (two aimed shots, laser + SRM, rear), no aim at a target with partial cover (terrain or depth-1 water), the RL unit never aims
├── test_coverage_requirements.py  # tests/sim_validation/coverage.py: the Princess fixtures' coverage requirements and the bounded seed loop
├── test_leg_loss.py         # A unit with destroyed legs plays on (no JVM): walk / run / jump MP on one leg and none, destroyed-leg +5 / automatic failure in the piloting rolls (from the phase after the loss), legal moves prone / standing on one leg, one stand-up attempt a round, no kick, a legless game played out
├── test_skid.py              # Pavement skid rule (no JVM): 416 Java moves with a skid check (tests/data/skid_states.json.gz) — checks / target numbers Java's, the move replayed through `Game._execute_move` on Java's dice (fall, skid, damage, off the board; building / breach cases pinned as not Java's); rule tests (modifier table, pavement, just-stood exemption, only a run rolls, off-board removal ends the game, `skid` movement type modifiers and heat)
├── test_val_skid.py          # @validation: skid checks in the path success probability on Java's own paths (`path_steps` of its legal moves), every hex and facing of City (Downtown) and BattleForce 2; no Java end state missing; the count of sim moves whose path is not Java's is printed, not asserted (Java's lists vary a little by run)
├── test_get_up_roll.py       # Get-up roll with retries, Java fall rules (direction / table side / rounding / 5-point groups), Princess tries to stand at 10, CASE ammo explosion, location destruction, spent crit slots (no JVM)
├── test_phase_snapshots.py   # Per-phase unit state snapshots in sim round_log
├── test_run_records.py       # run.json record IO, git capture, status inference, eval records
├── test_experiments_cli.py   # experiments.py subcommands (list/show/compare/md/note/tag/backfill/status/stop/wait)
├── test_telemetry.py         # SystemTelemetry sampling, process-tree tracking, warnings, TB logging
├── test_train_queue.py       # Queue runner: parallel lanes, index-set resume, port validation, logs, config inputs, --detach, --inbox, eval/oracle job kinds, per-lane thread cap
├── test_java_process.py      # JavaProcess without a JVM: MEGAMEK_RL_DEBUG → -Drl.debug.<name> switches (off by default, unknown names refused); `oppFixedX` / `oppFixedY` launcher arguments (no fixed coordinates = -1)
├── test_resources.py         # Per-lane torch thread sizing (MEGAMEK_TORCH_THREADS) and update chunk size (MEGAMEK_UPDATE_CHUNK); GC tuning (`tune_gc`: freeze + threshold, the off switch, cycles still collected, the env wrapper tunes once after the first episode)
├── test_update_chunk.py      # Chunked PPO update (train_ppo.ppo_minibatch_backward): gradient and logged stats independent of chunk size and equal to the mean-loss formulation; clip_vloss, auxiliary head, flat agent
├── test_tune_lanes.py        # tune_lanes.py: grid parsing, derived config, per-lane SPS aggregation, mini end-to-end grid
├── test_checkpoints.py       # Checkpoint retention rule (MEGAMEK_KEEP_CHECKPOINTS)
├── test_sync_runs.py         # sync_runs.py rsync filters + real local pull
├── test_box_status.py        # box_status.py probe parsing and health flags
├── test_box_watch.py         # box_watch.py snapshots/diff event lines, stall once + recovered, sync staleness, idle/failure exits, saved baseline
├── test_observation_order.py # Observation order (no JVM): the moves-second observation is the enemy's finished move (state, legal moves, per-move LOS), round log, `round_end` / reward view (a step is paid for its own round), game ended by the opponents' opening move (step / reset / env reward), `Game.clone`, two opponents, reach / reply blocks
├── test_val_decision_state.py # @validation: decision-time state vs Java: dual-bot games replayed move for move through `Game.reset` / `step` (each unit as the RL side), every observation's units / order / legal moves exact; Java asks after every opponent has moved (real Princess, one and two opponents)
├── test_outcome_parity.py    # tools/validation/outcome_parity.py: scripted policy (order-independent), ending taxonomy (no leg ending), sim runner (the observation is never stale; a legged unit plays on), comparison flags, CLI, the `park:X,Y` policy (= the scratch wrapper that made the Java parking records, move for move); @integration: a live Java lane per arm through the persistent reset
├── test_parity_gate.py       # tools/validation/parity_gate.py: reference build on synthetic stored sets (counts, provenance, first set wins a seed, refusals: forced withdrawal, megamek commit, board, policy, a record of another policy seed; the parking wrapper's meta), group statistics (equal pair weights, flag rule, CAP), every verdict, recording with causes, a miniature gate end to end (NEW → record → ok → MOVED); the checked-in reference and accepted table consistent (every group, every known gap with a cause, recorded on this reference)
├── test_physical_split.py     # tools/analysis/physical_split.py: the instrumented sim game is the outcome-parity game (same outcome and rounds), summary shape
├── test_princess_physical.py # Princess's physical terms of the path score (sim/princess_physical.py) against Java's per path on real-Princess decisions (tests/data/princess_physical_states.json.gz): both kick to-hit numbers and the own-kick / enemy-kick / flank-kick values exact; the line-of-sight woods inputs; the RL unit's end positions vs Java's potential locations; wiring into score_move_parts
├── test_princess_candidates.py # Princess's candidate paths (sim/princess_paths.py) against her real lists on 727 Java decisions (tests/data/princess_path_states.json.gz): enumerated and ranked sets exact on Woodland / Desert Mountain 2 (exception sets with cause), BattleForce 2 / Downtown pinned by decision and cause (bridge hex, skid roll, light buildings), paths onto the RL unit's hex in kept lists pinned (ranked 3, chosen 1), max weapon range = Java's on every decision, MoveToContact counted, her pick first under the sim's keys; rule tests without the fixture (one path per node, backward pass at walk MP, Java's queue order, prone turns, validRange, fall tolerance 0.75, success probability cached by end state, paths kept / found again after the RL move, game wiring)
├── test_princess_unmoved.py  # Princess's unmoved-enemy estimate (sim/princess_area.py: Java's ConvexBoardArea of the RL unit's potential end hexes, closest range, arc test on the area; range 0 counts every weapon, the AMS within one hex) against Java's per path on the stored real-Princess decisions: expected damage and rank exact (the facing term on Java's `Coords.direction` / fdlibm atan and front-armor bias), her pick first, filter counts pinned; deep-water decisions exact with the jump rule applied; geometry, atan-bit, facing, armor-bias and AMS-ammo rule tests
├── test_princess_herding.py  # Princess's herding anchor (sim/princess_heatmap.py, princess_morale.py, battle_value.py) against Java's per decision on real-Princess decisions (tests/data/princess_herding_states.json.gz, rl.debug.paths heat-map / morale dump): map updates, weights and current BV, morale checks, ratings, anchors, herding per ranked path, whole-game chains; choice where the per-path ranks are Java's (exact); rule tests without a JVM: BV of a mount a critical hit destroyed before its limb was blown off, BV and weight keep their jump MP submerged (Java's BV_CALCULATION / STANDARD ignore submerged jets), HashMap treeify reach, no morale dice for a scripted opponent
├── test_princess_longrange.py # Princess's long-range paths and MoveToContact switch (sim/princess_longrange.py) against 1,199 real-Princess decisions with the long-range dump of megamek branch `rl-mtc-dump` (tests/data/princess_longrange_states.json.gz; not on megamek main): destination set order, closest destination, ground and jump `DestructionAwareDestinationPathfinder` paths (steps, MP, leveling / additional cost) exact on all four boards; list order, clipped path, similar unit paths exact, decorations exact on Woodland / Desert Mountain 2 and counted by cause on BattleForce 2 / Downtown; behaviour and ranked set end to end where her unit paths are Java's; rank, expected damage and her pick on the long-range list with Java's logged anchor (bit for bit, exceptions pinned with cause); the decisions with the RL unit inside a building compared as a class; the trigger on Java's record of each ranking pass; skips pinned by reason; rule tests without the fixture (leveling cost, clipping, decorations, `ranked_list` branches, numbered copies for the tie stand-in, game wiring: no dice, nothing carried by `clone`)
├── test_princess_reset.py    # @integration: Princess after a persistent reset plays like a new one (fixed entity ids; shoots a pristine unit in the game after one in which she saw a crippled one); fails on megamek before `98da86c89a`
├── test_smoke.py             # @integration: pytest wrappers for tools/validation/smoke_test_all.py (11 tests)
├── test_val_board.py         # @validation: board/terrain cross-validation
├── test_val_bf2.py           # @validation: BattleForce 2 legal moves at every hex (Trebuchet, Jenner, Locust; Java destinations covered) + `TestUltraRough`: the ultra-rough hex (10,11), every hex within two of it, end states and least MP exact
├── test_val_unit_state.py    # @validation: unit template (every sim unit: BV, MP, armor, weapons incl. heat / slots, ammo, tonnage, hittable crit-slot tables, leg heat sinks) and initial state
├── test_val_template_gaps.py # @validation: Java traces behind the 2026-11-25 rule fixes (stand-up heat, leg sinks in depth-1 water, no water cooling on a bridge deck, ammo explosion: dry-bin crit, damage, ejection from the terminal observation; Princess's heat budget after moving)
├── test_val_leg_loss.py      # @validation: destroyed legs (inject_state destroy_locations = Java's Entity.destroyLocation): MP and legal moves of prone / standing legged units, getting-up rolls replayed on Java's dice, the 20+ damage roll on one leg, fire plans of prone legged units, the real Princess rolling to stand at 10
├── test_val_get_up.py        # @validation: "getting up" piloting roll: Java's dice replayed through the sim's move execution, every fall and the final state exact
├── test_val_crit_state.py    # @validation: critical-slot state of a damaged unit step by step against Java (hittable slots, engine hits, sinks, jump MP), CASE unit does not eject (crit and cook-off), location loss
├── test_val_los.py           # @validation: line of sight
├── test_lazy_los.py          # LOS table after a collapse (no JVM): LazyLosTable = an eager LosTable on the same terrain on every pair and field (one / two collapses, clones before / after), effects cache per generation, pristine shared table untouched
├── test_val_legal_moves.py   # @validation: legal move enumeration
├── test_val_features.py      # @validation: observation/move feature vectors
├── test_val_combat.py        # @validation: distance, to-hit, firing
├── test_val_damage.py        # @validation: damage and critical hits
├── test_val_heat.py          # @validation: heat, shutdown, ammo explosion
├── test_val_psr_falls.py     # @validation: PSR/fall mechanics
├── test_val_downtown.py      # @validation: downtown/building board (legal moves, firing, diagnostics)
├── test_val_fire_plan.py     # @validation: Princess's fire control per firing phase (target, torso twist, arm flip, weapon set, firing order) vs `firing.best_firing_plan`, all six units, hot (fixtures in tests/sim_validation/fire_plan.py; needs -n0 when run alone); per-weapon to-hit numbers incl. the uphill-woods and board-edge hex pairs
├── test_game_hash.py         # tools/validation/game_hash.py: reference digests cover the cells (random and long-game), a subset replays IDENTICAL in both pathfinder forms, deterministic, hooks removed, the gate notices changed tie-breaks in the Python body (Java read-back order, walk / run output tie, the inlined Java PriorityQueue sifts: perturbed movement.py copies replayed in a subprocess, with an unperturbed control) and in the compiled form (perturbed _pathfind.c copies: Java sift order, output tie)
├── test_pytest_plugin.py     # megamek_gym/pytest_plugin.py: --megamek-dir resolved once per session (cwd, this checkout, main checkout), report header names a fallback tree, the megamek_dir fixture is that resolution
├── test_java_corpus.py       # Stored Java states against the sim in both directions, no JVM (tests/data/java_corpus_states.json.gz: 2,367 states of megamek ce1c938d5f — damaged / prone / in water / on roofs, bridge decks, inside buildings): RL legal-move list (mask, mode, variants, success probability, path), MP + crippled flag, per-weapon line of sight / fireability / to-hit / cover, fire plan; every state exact against tests/data/java_corpus_expected.json, every residual class in one mechanism with its slice total and cause status pinned by hand; one seeded-error control per comparator and direction
├── test_bridge_fields.py     # Corpus readers of the bridge's building / hull-breach fields without a JVM: `reconstruct.apply_breach`, breach attribution in `compare_units`, slim format (`bld`, `jj_br`), `building_state` / `collapsed_hexes`, the `on-rubble` tag and `M-rubble`, inside-probe positions
├── test_val_bridge_fields.py # @validation (megamek branch `rl-building-fields`; fails on megamek `main`, which lacks the fields): `board.buildings` against the board file, a unit placed inside a building / in a basement reports the elevation asked for (`elevation`, `in_building`, `rel_height`), `place_on_server` holds over rounds and in the firing report, a set CF / basement is reported and a street hex refused, a hull breach from a prone stay in depth-1 water without armor on one arm (per location, weapon, roll-log `breaches`, firing report, `heat_sinks_breached`)
├── test_legal_list_fixes.py  # RL legal-move list against Java on the state classes fixed 2026-11-29 (tests/data/legal_list_states.json.gz, no JVM), both directions with controls: `TestProneJump` (GET_UP + jump of a prone unit: 312 states, 12 executed moves on Java's dice, jump heat), `TestGyroProne` (destroyed gyro, prone: the stay; the 1-MP get-up), `TestProneWaterRoll` (no water-entry roll in a prone start's success probability; the roll made at execution), `TestStructureMass` (collapse filter with the mass on the roof / deck, on the one path kept per end state as Java: 433 decisions, residual pinned with cause), `TestBridgeEntry` (no run onto the bridge off the pavement: 510 decisions; a bridge the pavement stand-in was not checked on is refused)
├── test_suite_integrity.py   # No test function / test class defined twice in one scope of any tests/**/*.py (the later shadows the earlier: the 4b836e3 deleted-header defect); AST scan via tools/validation/test_delta.py, self-tests on a synthetic module and the real 4b836e3 file (skipped without the commit)
├── test_test_delta.py        # tools/validation/test_delta.py on a temp git repo: removed / renamed / shadowed tests, loosened assert, denominator, `%`, seed range, call-argument pin, changed pins, floors in new tests, read-only and exit 0
├── test_pathfind_ext.py      # Compiled pathfinder (_pathfind.c, built by conftest into a temp dir; skipped only without a C compiler / Python headers; MEGAMEK_TEST_PATHFIND_DIR=<dir> tests a given build, e.g. ASAN) = the Python body of movement._facing_bfs_deque on random searches (both queues, backward, prone get-up, blocked hexes, weight limits, start facings, free turns), at the bridge / depth-2 water and on synthetic depth-3+ water; too-long-path fallback; inputs it does not take (off-board start, facings outside 0..5, non-int args, odd tables, monkeypatched mirrors and constants such as _MAX_CONSEC_TURNS, a Board subclass overriding on_bridge_deck) run the Python body; a one-shot start_facings generator read once; direct bad calls raise; the source fingerprint (a drifted movement.py in a copied tree is not run by the old build, the review's reproduction); pure-Python switch, wrong-ABI / expected-build warnings once per process tree; MEGAMEK_EXPECT_COMPILED_PATHFIND makes train_ppo.py (run.json crashed) / eval.py exit; build_pathfind.py rebuilds after an edit to movement.py / board.py only and fails on a stale module; the test build cache (per-user 0700 dir, atomic rename, keyed by CC / CFLAGS)
├── test_simultaneous_fire.py # Weapon fire is simultaneous (no JVM): mutual kill is a draw, roles symmetric on one dice stream, attacks fixed at declaration (to-hit, ammunition), resolution order = firing turns, one AMS engagement per phase / in arc / assigned before damage
├── test_val_fire_exchange.py # @validation: weapon-fire resolution of whole firing phases on Java's dice (18 hold duels; `TestPilotingRolls`: the end-of-phase piloting rolls up to the dice, the sim's own triggers and base roll vs Java's assembled records (the roll loop itself stubbed), 7 duels for it; simultaneity, AMS, through-armor criticals, SRM per missile, blown-off limbs, leg hits on cover, hit tables, destroyed head; `TestCriticalTransfer`: critical hits moving inward from a location with no slot left, 3 of the duels) + `TestHitTableBoundary` (7 duels: attack exactly between two hit tables, woods / hill / board edge / open); weapon fire only, not kicks, punches or falls (needs -n0 when run alone)
├── test_damage_resolution.py # Weapon-damage rules of 2026-11-25 without a JVM: through-armor critical roll, missile groups, blown-off limb, partial-cover leg hits, critical hits moving inward (`critical_transfer_location`), hit-table arcs and boundary sides (Java's tables on the boundary fixtures' hex pairs), divided lines along the board edge, target height on a boundary line
├── test_fire_control.py      # Fire-control port without a JVM: to-hit rules found with it (minimum range, heat modifier, cluster table, Java's odds table / hex direction), arm flip, plans under heat, firing order, twist rule
├── test_val_ammo.py          # @stochastic / @validation: ammo bins running low and dry in UrbanMech duels (counter, fireability, Princess's fire / hold choice, crippled status, prone no-twist, arm-flip coverage, no low-profile modifier) + the real Princess with a dry bin: withdrawing with forced withdrawal switched on, closing and attacking under the harness default (off); `Unit.is_crippled()` vs Java on the damaged fixtures and on a Preta left with only its AMS
├── test_water_jump.py        # No jump from water deeper than 1 (movement.jump_mp_with_terrain, no JVM): the rule (depth 2 none, depth 1 torso jets, bridge deck full, altitude from the bottom), Princess's candidate paths on 23 real-Princess Downtown decisions from (7,8) / (7,7) (tests/data/princess_water_jump_states.json.gz) both ways
├── test_val_water_jump.py    # @validation: the RL list's jumps vs Java both ways on every ground / water / deck probe (Downtown + BattleForce 2 Jenner all-hex probes, UrbanMech in and beside water); Java's depth-2 jump paths all refused on their first hex; mp_jump kept
├── test_val_deployment.py    # @validation: RL-chosen deployment (rl_deployment=True) on a hill hex: options and the deployed unit sit on the hex surface
└── sim_validation/           # Sim-vs-Java cross-validation suite
    ├── collector.py          # Run Java game, collect per-step observation traces
    ├── dual_collector.py     # Dual-bot collector: both units RL-controlled with scripted waypoints; `movement_mode` "walk" picks walk-speed ground moves only, "run" / "jump" prefer that class
    ├── reconstruct.py        # Build sim.Unit from Java observation dict + per-phase snapshot helpers
    ├── test_board.py         # Board terrain/elevation comparison
    ├── test_unit_template.py # Unit armor, weapons, MP comparison
    ├── test_los.py           # LOS comparison
    ├── test_legal_moves.py   # Legal move set comparison + format_mismatch_diagnostic()
    ├── test_to_hit.py        # To-hit modifier tables + distance cross-validation
    ├── test_firing.py        # Weapon fireability + to-hit TN cross-validation
    ├── test_princess_behavior.py  # Princess movement selection comparison
    ├── test_damage.py        # Damage consistency via armor deltas
    ├── test_crits.py         # Crit state consistency (monotonicity, side effects, MP)
    ├── test_crit_state.py    # Step-by-step crit-state validator: Java's crits applied through critical_pool, pools / engine hits / sinks / jump MP compared after every observation
    ├── test_heat.py          # Heat consistency
    ├── test_psr_falls.py     # PSR/fall mechanics (prone transitions, triggers, stand-up, gyro/hip)
    ├── test_ammo.py          # Per firing phase: bin counters, fireability / TN, Java fired vs sim selected; crippled flag vs Unit.is_crippled
    ├── fire_exchange.py      # Firing-phase replay: hold-duel fixtures (`FIRE_EXCHANGE_FIXTURES`, `BOUNDARY_FIXTURES`), Java's dice routed into `Game._resolve_firing()`; to-hit numbers, hit tables, locations, crit slots and final unit state compared
    ├── decision_state.py     # Decision-time validator: replays a Java dual-bot game through the sim's round loop (Java's initiative order and moves) and compares every observation the sim hands out with Java's
    ├── corpus.py             # Java state corpus: slim observation format, state classes from Java's record, two-sided comparators (`compare_moves` / `compare_units` / `compare_fire` / `compare_plan`: exact, counted skips), residual classes and `MECHANISMS`, fixture format (`LazyLosTable`: line of sight per pair on demand); reads the bridge's building / hull-breach fields when a record has them (`bld`, `breaches`, `bev`, `building_state`, `collapsed_hexes`, the `on-rubble` state class, a `breach` attribution beside the comparators' unchanged results)
    ├── breach_replay.py      # Hull breach on Java's dice: episodes (one unit's falls / water entries / end-of-movement rolls between two observations) extracted from raw corpus games, replayed through `PsrMixin._apply_fall` / `breach.set_locations_exposure` / `_resolve_pending_psrs` with every sim roll and breach matched to Java's next roll-log record (`seq` order), unit compared with Java's next observation; `own_move` (the unit's move from Java's legal-move list, identified by its next observation and the round's firing report) and `replay_move` (that move through `Game._execute_move` on the same dice, one turn at a time)
    ├── coverage.py           # Coverage requirements of the single-bot Princess fixtures (her runs are not reproducible even seeded) + collect_until_covered (seeded games on a fixed sequence until the floor is met)
    ├── roof_paths.py         # Java destinations the RL list loses on a roof that will not carry a step of the unit, classed by verified cause (path identity among paths with the same MP and hexes moved: the sim's begins with a turn in the start hex / comes back through it, Java's does not); pins of test_val_downtown.py (`ROOF_PATH_IDENTITY`) and test_val_skid.py (`DOWNTOWN_ROOF_JAVA_ONLY`)
    └── test_roll_log.py      # Roll log validation (weapon attack roll consistency)
```

## Configuration

Game parameters are managed via `MegaMekConfig` (a dataclass in `megamek_gym/config.py`). Configs can be saved/loaded as YAML for experiment reproducibility.

**Defaults**: `backend="sim"`, `action_space_type="hierarchical"`, `use_cnn=True`, `jump_mode="heuristic"`. Flat and hierarchical MLP modes are deprecated and emit `DeprecationWarning`.

```python
from megamek_gym import MegaMekConfig

# Defaults (sim backend + CNN architecture)
cfg = MegaMekConfig()

# Custom
cfg = MegaMekConfig(rl_unit="Locust LCT-1V", rl_port=10000)

# Save/load YAML
cfg.save("configs/my_experiment.yaml")
cfg = MegaMekConfig.load("configs/my_experiment.yaml")

# Use with gymnasium (Java backend)
env = gymnasium.make("MegaMekGym/MegaMek-v0", config=cfg)

# Legacy flat mode (deprecated — emits DeprecationWarning)
cfg = MegaMekConfig(action_space_type="flat", use_cnn=False, backend="java")
```

Board dimensions are auto-derived from the board name (e.g., `"16x17"` in `"Map Set 6/16x17 BattleForce 2"`). For boards without parseable dimensions, set `board_width` and `board_height` explicitly.

The `tools/validation/smoke_test.py` accepts `--config path/to/config.yaml` with optional `--megamek-dir` and `--port` overrides.

**Sim backend units**: The canonical list is `SUPPORTED_UNITS` in `megamek_gym/sim/unit.py` (derived from `UNIT_TEMPLATES`): Trebuchet TBT-5S, Preta C-PRT-O Invictus, Hunchback HBK-4G, Locust LCT-1V, Jenner JR7-D, and UrbanMech UM-R60. Config validation warns if a sim-backend unit is not in the list. Component type constants (`SUPPORTED_WEAPON_TYPES`, `SUPPORTED_AMMO_TYPES`, `SUPPORTED_EQUIPMENT_TYPES`, `SUPPORTED_QUIRKS`) are also derived from templates — the sim has weapon-specific code paths, so unlisted types will silently malfunction. A template's `heat_sinks` is a count; set `heat_sink_capacity: 2` for double heat sinks (the Preta), and check a new unit against its MTF with `tests/test_heat_capacity.py` and against Java with `tests/test_val_unit_state.py::TestHeatSinkCapacity`. See `megamek_gym/sim/CLAUDE.md` for the full supported unit, board, and config reference.

**Matchup balance (Battle Value)**: every sim template carries MegaMek's base BV (`UnitTemplate.bv`, map in `UNIT_BV`; table in `docs/sim-status.md`). `MegaMekConfig.bv_summary()` returns `(rl_bv, opponent_total_bv, ratio)`, and config validation warns when the ratio exceeds `max_bv_ratio` (default 1.5, `0` disables) so a config doesn't accidentally set up a trivially winnable or hopeless fight. Raise `max_bv_ratio` in the YAML when a lopsided matchup is intentional. Java cross-validates the constants via the per-unit `bv` observation field (`tests/test_val_unit_state.py`).

**Multi-board training (`board_pool`)**: `board_pool: [boards]` (sim, training only) makes env *i* of the vector env play `board_pool[i % len]` for the whole run (`MegaMekConfig.board_for_env`, applied in `train_ppo.make_env`), so one policy trains on several boards in equal step shares; all pool boards must share `board`'s dimensions (one observation shape), and `board` stays what `eval.py` uses without `--config`. Per-board training curves land under `boards/<name>/` in TensorBoard. Opt-in. First result (`docs/experiments/2026-11-14-multi-board-training.md`): at 3M steps over the four 16×17 boards one policy recovers 42–49 % of the gap between the best single-board checkpoint and the per-board specialists (Trebuchet 68.5 / 68.7 vs 73.6, Locust 70.6 / 71.7 vs 80.5); at 6M the Locust matches its 3M specialists (79.8) and scores 82.8 on held-out Grasslands. Replicated on a second seed 2026-11-20 (`docs/experiments/2026-11-18-pool-vs-budget.md`): the 3M → 6M gain is steps (6M Locust specialists gain +7 / +11), and against 6M specialists the pool costs 1–4 points per open board; Downtown is the cell that varies by seed and that `cover_requires_los` does not fix at 3M.

**Opponent start hexes (`exclude_passive_opponent_starts`, default true since 2026-11-25)**: with `randomize_start`, the opponent's deployment zone leaves out, per strip, the start hexes from which the sim's Princess never comes to the fight *and* parks where Java's Princess was seen to — today only the Downtown south cul-de-sac starts (Hunchback 6, Trebuchet 6, Preta 3, Jenner 2, Locust 2; re-measured with the Princess tie-break port, 2026-11-25: Trebuchet +(9,15), Preta −(12,15); re-measured on sim `2222747` with 10–20 tie streams per stationary hex, same lists, the Preta and UrbanMech south margins within 2 SE of the 0.3 rule; re-measured again on master `632bfc5` (Java's candidate paths and pilot damage merged), same design, all lists unchanged, so the file keeps the `2222747` shares; none for the UrbanMech, none on any other board or strip). Measured, not hand-picked: `tools/analysis/princess_start_hexes.py` → `megamek_gym/sim/passive_opponent_starts.json` (`measured` shares per board / unit / strip / hex, `excluded` by the rule: share ≥ ½, a 0.3 margin to the rest of the strip, Java parking); keyed by the opponent's unit, mirror-measured; a board or unit that was not measured gets no exclusion. A checkpoint config saved before the key existed loads with it off (`MegaMekConfig.from_saved`), so old runs evaluate on their own zones; eval records and `run.json` carry `deploy_zones` (flag, sizes, cut hexes, hash) and `survey_table.py` marks cells on changed or mixed zones (`docs/experiments/2026-11-25-passive-opponent-starts.md`, addendum).

**Fixed deployment coordinates**: Set `rl_fixed_coords: [x, y]` and/or `opponent_fixed_coords: [x, y]` in YAML config (or as tuples in Python) to pin a unit to an exact hex every game. Uses MegaMek's `Board.START_ANY` zone with a 1-hex rectangle. When not set (default `null`), the heuristic picks a hex within the configured zone as before.

## Training

CleanRL-style PPO with action masking. See `docs/training.md` for commands, hyperparameters, evaluation, and training queue.

Quick reference:
```bash
poetry run python train_ppo.py --megamek-dir ../megamek
poetry run python eval.py --checkpoint path/to/checkpoint.pt --num-episodes 10
```

**Launching and monitoring (Claude-operable):** launch training detached through the queue runner, never as a bare foreground `train_ppo.py` (its stdout would be lost): `poetry run python train_queue.py <configs and/or queue YAMLs> --parallel K --detach` prints the queue dir, pid and log and returns. Check progress with `poetry run python experiments.py status` (live queues/lanes, per-run update N/M, %, ETA, SPS, rolling win%, heartbeat age with a `STALLED?` flag, finished-recently list); block on completion with `experiments.py wait [targets] --timeout S` (run it in a background shell to be notified; exit 0 ok / 1 failed / 2 timeout); abort with `experiments.py stop <run|queue_dir|inbox> [--drain|--force]`. `train_queue.py --inbox --parallel K --detach` runs a daemon that processes every YAML dropped into `runs/queue_inbox/` in filename order. Queue entries may be `kind: eval` / `kind: oracle` on a `checkpoint:` as well as training configs, and a training entry's `evals: {seeds: [1, 2]}` (or an eval/oracle entry's `after: <run>`) chains its evals so they launch into a free lane the moment the run succeeds — put an experiment's runs and evals in one queue file, longest runs first (`docs/training.md` "Job kinds"). On the remote box (`docs/remote-compute.md` "The box": `ssh box` for routine work, `ssh box-admin` for system changes) the same daemon runs in Docker; `sync_runs.py pull box:megamek-gym/runs` brings results home (a workstation systemd user timer, `megamek-sync.timer`, runs it every 5 minutes), `poetry run python box_watch.py` turns the synced tree into an event stream (one line per finish, crash, stall, eval, inbox move; silent otherwise; `--until-event` / `--until-idle` for a background shell) to arm the Monitor tool on, and `poetry run python box_status.py --brief` is the host-health tick: pull, RAID/reboot/RAM/disk/container flags, lanes, inbox, next finish. Follow the runbook in `docs/remote-compute.md` ("Runbook: an experiment on the box") to dispatch, monitor (the watcher re-armed every 30 minutes plus a `/loop 4h` health tick) and close out an experiment there. The trainer writes a progress heartbeat to `runs/<run>/run.json` after every update, so all of this works from the records alone. Details: `docs/training.md` "Launching and monitoring runs (detached)".

**Experiment tracking**: every run writes `runs/<run>/run.json` (status, git hashes, final metrics); `eval.py` persists results to `runs/<run>/evals/`. Query with `poetry run python experiments.py` (`list` / `show` / `compare --last 5` / `md`). Conclusions from experiments belong in the curated log `docs/experiments/` — see `docs/training.md` for the workflow.

## Java Bridge

See `docs/java-bridge.md` for communication protocol, persistent JVM reset, known pitfalls (JVM shutdown race, crash recovery, no early termination on leg loss, AsyncVectorEnv info dict, unconscious pilot, mid-game reset, move enumeration), and Java error debugging.

## Development Notes

- **V1 scope**: movement phase only, 1v1, single mek per side, BattleForce 2 map
- **Fire mechanics disabled**: `tacops_start_fire` and `woods_burn_down` are set to false in `RLGameRunner.initializeServer()`. This prevents accidental fire ignition and woods burning down. Empirically negligible: fire only triggers on weapon *misses* in wooded hexes, gated by a 2d6≤3 accident roll (8.3%) then a TN 9 ignition roll (27.8%), yielding ~0.014 expected ignitions per round with Trebuchet-class loadouts (~1 fire per 70 rounds). Safe to leave disabled.
- **Reward shaping** is done in Python (not Java) so you can iterate without recompiling
- Parallel training uses per-environment port offsets: `port = rl_port + env_index`
- The opponent is MegaMek's built-in Princess AI. In the sim she ranks her own candidate paths (Java's `PathEnumerator` + `validatePaths`, `megamek_gym/sim/princess_paths.py`, since 2026-11-26), not the RL legal-move list; exact on boards without water, bridges or buildings, she herds to her friendly heat map's hot spot (Java's `HeatMap` anchor weighted by her current Battle Value and morale check, `princess_heatmap.py` / `battle_value.py` / `princess_morale.py`, merged 2026-11-27); her unmoved-enemy damage estimate is ported (2026-11-28) and so is her `MoveToContact` switch with its long-range paths (`princess_longrange.py`, branch `princess-mtc`, 2026-11-28: when no ranked path has expected damage, or none is valid, she ranks her clipped long-range paths, their variants and the unit paths near them; exact on boards without buildings, the leveling target — she shoots a building in her way — not ported) (`docs/sim-status.md` "Princess AI Fidelity")
- **Hull breach** (sim, 2026-11-29, branch `hull-breach`): a mek's location under water (legs standing in depth 1; everything when prone or in depth 2+) floods when it has no armor left, or on a 10+ after damage; its weapons, ammunition, sinks and jets are out for the rest of the game, a center-torso or head breach destroys the unit. Java's rule (`megamek_gym/sim/breach.py`), pinned on Java's dice and states; seeded BattleForce 2 / Downtown games changed with it, open boards did not (`docs/sim-status.md` "Hull breach", `docs/experiments/2026-11-29-hull-breach.md`). No new observation feature: a flooded weapon reads as destroyed.
- **Forced withdrawal is off on both backends** (user decision 2026-11-25): upstream's Princess leaves the board (a WIN for the RL side) once her unit is crippled — TW crippling damage, or no viable weapon left, such as an UrbanMech with a dry AC/10 — and holds her fire against a crippled enemy until it attacks her (honor). The sim's Princess fights to the death, and the Java harness now plays her the same way: `RLGameRunner` arg `forcedWithdrawal` / `MegaMekConfig.forced_withdrawal` default `false`; `true` restores upstream's rule and the honor rule with it (`tests/test_val_ammo.py::TestPrincessDryBin`, `tests/test_princess_reset.py`). `Unit.is_crippled()` reports the status and nothing acts on it. Java records collected before 2026-11-25 (outcome-parity `reading-clean` / `reading-cold` Princess cells) had it on. Row in `docs/sim-status.md`; decision history in `docs/experiments/2026-11-24-empty-bin-crossval.md`.
- **Sim-rule branch checklist (whole-game parity gate)**: a branch that changes sim rules or Princess runs `poetry run python tools/validation/outcome_parity.py gate --workers 4` (sim only, no JVM) before review, and its entry names every MOVED / BRANCH group of the output with a cause or a BACKLOG row; the reviewer checks that list against the gate's output. KNOWN groups (accepted gaps) print with their cause on every run. The accepted table (`docs/experiments/parity_accepted.json`) is re-recorded only after review, on the integrated tree, with `--record --causes`, never to make a branch pass; new Java cells go in through `parity_sources.json` + `reference build`.
- **Sim status tracking**: `docs/sim-status.md` is the single source of truth for sim-harness feature status. When you implement, simplify, descope, or plan a sim feature — or add/extend its validation coverage — update the relevant row in `docs/sim-status.md` in the same commit. Do not add feature-status inventories to CLAUDE.md files; link to the tracker instead. The Validation column references test files, not match percentages.

## Benchmarking & Diagnostics

Scripts for performance testing, memory benchmarking, sim profiling, feature predictiveness, memory growth tracking, and move distribution analysis. See `docs/benchmarking.md` for all commands and usage.

## Future Goals

In priority order (user decision 2026-11-28). Before item 1: the sim-fidelity batch in progress (skid rule, Princess's unmoved-enemy estimate, water cover, `MoveToContact`, deep-water jump fix) and one full scoreboard retrain after it. Sim rules-coverage subsets of these goals are tracked with per-feature status in `docs/sim-status.md`:

1. **Firing control** — The agent currently only controls movement; firing is handled automatically by Princess's fire control (or `naive`/`none` strategies). Weapon selection, target choice and torso twist as agent actions; `firing_mode="agent_target"` (agent picks the target) is the first step. The largest part of the 1v1 decision space the agent does not control. Its original motivating case (Preta vs Hunchback drawing ~50 %) was a sim heat error (`docs/experiments/2026-11-24-preta-double-heat-sinks.md`); the BACKLOG row "Re-derive the motivation for firing control" holds the current evidence (`docs/experiments/2026-11-25-firing-headroom.md`, `2026-11-28-heat-tolerance-all-units.md`).

2. **Melee for the RL agent** — kick / punch as an action when adjacent. Princess already kicks and punches in the sim's physical phase (Java-exact); the agent cannot. Charge / DFA are not part of this item (deferred, below).

3. **Sprinting in training** — the mechanics are in the sim (`allow_sprint`, off by default: 2× walk MP, +3 heat, no firing); enable it for the agent and evaluate. Goes with or right after melee.

4. **Self-play (1v1)** — the first opponent other than Princess: the agent trains against copies of itself (shared policy, perspective-flipped observations; `docs/self-play-plan.md`), in or alongside Princess games. Comes after 1–3, so the policy that meets itself controls movement, fire, melee and sprint.

5. **Multiple opponents (1 vs N)** — the agent's one mech against several Princess units. Mostly in place: `num_opponents` / comma-separated `opponent_unit`, and the sim's Princess already coordinates several units (move order, friends centre; `docs/sim-status.md` "Multi-unit coordination"). The work is observation / reward / eval support for N enemies and the reply / reach blocks beyond 1v1.

6. **Multiple allies (agent-controlled lance)** — the agent controls every unit on its side (N vs N). Needs an action-space redesign (per-unit turns in initiative order or a joint action) and a multi-unit observation. Princess-run teammates under one agent mech is not the plan (the agent would never learn coordination).

   **Scope of 5–6 (user, 2026-11-28):** very few fixed lineups, specialists per lineup. The point of these two items is to prove out the architecture changes multi-unit play needs (observation, action space, reward, training loop), not to cover lineups; breadth across lineups belongs to Generalization (7).

7. **Generalization** — one model that plays any supported unit on any board (and, after 5–6, any lineup) instead of one specialist per pairing. Needs a unit-agnostic unit encoding (weapons, armor, MP, heat as features rather than learned identity), variable board sizes, and unit / board / start sampling during training. Subsumes the former "starting location variety" goal: `randomize_start` and `board_pool` (per-env board assignment, opt-in) are the first pieces; the 2026-11-14 cross-board transfer eval (own-board 69.6 vs 47.3 off-board) and the 2026-11-18 pool-vs-budget replication are the evidence so far. Specialists stay the recipe until here (user decisions 2026-11-20, 2026-11-28): no pooled BASELINES column before this item.

8. **Fog of war (double-blind)** — enemy units hidden without line of sight / sensors, as MegaMek's double-blind option. Last: it matters most against humans and needs memory (last-seen positions or a recurrent policy). Until then, design new observation features so that an unseen enemy can be represented later (e.g. an enemy block that can be absent or stale) rather than assuming the enemy is always visible.

**Deferred (no position yet; revisit with evidence):**

- **Charge / DFA** — relevant to few mechs; unimplemented in the sim (Princess does not use them there either).
- **Jump as an agent decision by default** — `jump_mode="action"` exists; matters only for jump-capable units (today the Jenner). `"heuristic"` stays the default.
- **Path choice** (several paths per (hex, facing) as a third action dimension) — probably little impact today: the pathfinder already picks the longest path per destination, which is usually the best for TMM. Revisit if a diagnostic shows a path-dependent loss (fall risk, terrain).
- **Optional equipment and rules** (MASC, TSM, ECM, C3, targeting computers, other optional mech equipment) — add with the units that carry them; most naturally alongside Generalization (7), when the unit roster grows.
