# megamek-gym

Gymnasium-compatible reinforcement learning environment for MegaMek (BattleTech tabletop simulator). This is the Python side of a Java/Python bridge for training RL agents in 1v1 mech combat.

## Project Goal

**Long-term: a generalized BattleTech policy** — an agent that plays the tabletop rules well against *any* opponent (other bots, copies of itself in self-play, eventually humans), across units, boards and, over time, more of the decision space (movement first, then melee, firing, self-play, multi-unit, generalization, fog of war).

**Short-term: beat Princess at 1v1 movement in the sim.** MegaMek's built-in Princess AI is the only opponent available today, so it is the training opponent, the benchmark and the validation oracle. Beating it is the stepping stone, not the goal. **Sequencing (decided 2026-11-10):** saturate
vs-Princess performance first — generalizable observation features, then melee, firing control and
the other Future Goals — before introducing other opponents (scripted bots, self-play). **Order
(decided 2026-11-28, melee moved ahead of firing control 2026-12-01, `docs/experiments/2026-12-01-fire-and-melee-scope.md`; "Future Goals" below):**
melee (with sprint) → firing control → self-play →
1 vs N opponents → agent-controlled lance → one generalist model across units / boards → fog of
war; charge / DFA, jump-as-action, path choice and optional equipment are deferred. The same
ordering applies to boards (decided 2026-11-20): close the remaining win margin with single-board
specialists, melee and firing control included, before multi-board / generalist training; `board_pool` stays
opt-in and no pooled BASELINES column is run until then. The
design rule below constrains *what the agent sees* while Princess is the only opponent, so that
the policy carries over when others arrive.

**Design rule that follows:** the agent may only be given information and training signal that would exist against any opponent — the board, the units, the rules (e.g. where the enemy *can* move), and what actually happened in play. Anything that encodes *this particular opponent's* decision procedure is a diagnostic, not a feature: it improves results against Princess that will not carry over to a different opponent, and it is unavailable in self-play. Concretely, `princess_reply_channels` (the per-destination oracle of Princess's deterministic reply) stays **off by default** and is used for ceiling measurements and privileged-information experiments only; the generalizable versions of the same idea (enemy reachable set, a learned opponent-prediction head) are the ones to make default. When choosing between two experiments, prefer the one whose gain survives swapping the opponent. See `docs/experiments/2026-11-09-reply-woodland.md` for the measurement that motivated this rule and `docs/experiments/DIRECTIONS.md` for the generalizable follow-ups.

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

**Lint and secret scan (since 2026-12-14):** `poetry run ruff check .` — lint only, bug-finding rules (`[tool.ruff]` in `pyproject.toml`: pyflakes, syntax errors, bugbear, pylint errors; no formatter, since a reformat would churn every branch and the pathfinder's source fingerprint). Keep it clean; an edit to `movement.py` / `board.py` / `inside.py`, even an import, needs `tools/build_pathfind.py` again. `gitleaks git .` (~2 s, every commit; `.gitleaks.toml`: the default rules plus public IPv4 addresses and provider host names, the box-details rule) before pushing. Both run in the CI workflow's `lint` job; there is no pre-commit hook.

**Java edits need a manual recompile** (`cd ../megamek && ./gradlew :megamek:compileJava -q`): the launcher runs cached classes directly and never compiles. **Java 21 is required** to build and run (`java` on PATH must be 21). See `docs/java-bridge.md`.

**Important: `--megamek-dir ../megamek` is always available.** The sibling `../megamek` repo is checked out and ready. Pass `--megamek-dir ../megamek` to pytest and it will launch JVMs as needed for integration and validation tests. There is no barrier to running any test suite — just use the commands below.

**How to run tests:** Run them directly — do NOT use `run_in_background`. The JVM suites fit the 2-minute tool timeout; the unit suite does not (~6 min, table below): give it `timeout` 600000:

```bash
# Unit tests (default, ~6 min)
poetry run pytest -v

# Integration tests (~1.5 min) — requires JVM
poetry run pytest -m integration --megamek-dir ../megamek -v

# Validation tests (~10 min, peak ~7 GB) — requires JVM
poetry run pytest -m validation --megamek-dir ../megamek -v
```

**Parallelization:** `-n 6` is the default (set in `pyproject.toml` `addopts`; a 9 GB job cap, measured peak 7.0 GB on 2026-12-16). Unit tests run across xdist workers. Integration and validation tests are excluded from the default run and self-parallelize via ThreadPoolExecutor when explicitly requested with `-m` (xdist is auto-disabled for both).

```bash
# Useful options
poetry run pytest -m integration --megamek-dir ../megamek -v --port 9999
poetry run pytest -m validation --megamek-dir ../megamek -v --random-actions
poetry run pytest -m validation --megamek-dir ../megamek -v --trace-workers 2   # JVMs at once (default 4)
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

**Shared workstation (since 2026-12-15):** test sessions, `train_queue.py` lanes (one job per lane), `eval.py` and the heavy tools make themselves *jobs* (`megamek_gym/workstation.py`): each waits for room in the machine's memory budget (RAM − 6 GB; at most 600 s, then exit 75 naming the holders), then runs in its own memory-capped systemd scope, so an overrun kills only that job. `poetry run python ws.py status` shows jobs, JVM slots (12 machine-wide) and port blocks; `ws.py stop <label>` stops your own (label = `MEGAMEK_WS_LABEL`); never `pkill -f` / `killall` / `pgrep -f | kill`. JVM suites lease their ports: pass no `--port`. A job killed by its cap says so: rerun with `MEGAMEK_WS_MEM=12G` or fewer workers. Off in CI and containers, and with `MEGAMEK_WS=off`. Details: `docs/training.md` "Workstation jobs".

**Typical timing** (workstation: 8 cores / 16 threads):
| Suite | Time |
|-------|------|
| Unit (default) | ~6–10 min: 4,397 tests, 503–595 s at the default `-n 6` (2026-12-16, other agents' suites running); 347 s at `-n auto` (8 workers) with a warm LOS table cache, load 6.6 |
| Integration (`-m integration`) | ~1.5 min: 26 tests at 4 JVMs (2026-12-16: 87 s) |
| Validation (`-m validation`) | ~12 min: 356 tests at 4 JVMs, 713 s (2026-12-16; 274 tests: peak 7.0 GB RSS) |
| Stochastic (`-m stochastic`) | ~90s (10-seed parallel sweep) |

**Markers:**
- *(no marker)* — unit tests: config, observation, reward, heat MP. Parallelized via xdist.
- `integration` — smoke tests: basic episode, truncation, termination, persistent reset, cross-validation, auto-wake, fixed deployment, board consistency, pilot stats, hierarchical actions, feature distributions. Self-parallelized via ThreadPoolExecutor (`--trace-workers` JVMs at once, default 4).
- `validation` — **deterministic** sim cross-validation against Java MegaMek. Scripted waypoints, no combat RNG — results are identical across runs. Used for exact cross-validation of sim logic. Self-parallelized via ThreadPoolExecutor (`--trace-workers`, default 4; every JVM pool fixture sizes itself through `pytest_plugin.jvm_pool_workers`, which refuses to run on an xdist worker). See `megamek_gym/sim/CLAUDE.md` for full validation details and current status.
- `stochastic` — **non-deterministic** cross-validation with combat RNG (damage, crits, heat shutdown, PSR/falls, firing). Results vary between runs. A given `--rng-seed` reproduces the dice stream (Java `SeededRandom`) and so a dual-bot game, but **not a game against the real Princess**: she breaks path-ranking ties on identity hash codes (`RankedPath.compareTo` / `hashCode`, RankedPath.java:107, 124-131), which change from JVM to JVM, so her moves and every die after them differ run to run. The single-bot Princess fixtures with coverage floors therefore play seeded games on a fixed sequence until the floor is met, bounded, failing with each seed's shortfall (`tests/sim_validation/coverage.py`). Run parallel sweeps with different seeds to find rare bugs. Each sweep run uses its own `--port` range for isolation — see sweep commands above.
- `exhaustive` — long exhaustive checks, no JVM (`tests/test_pathfind_exhaustive.py`, ~3 min at `-n 4`; `tests/test_crit_slot_stream.py`'s all-games test, ~7.5 min, one test): excluded from the default run, `-m exhaustive -n 4` to run; xdist stays on.
- `jdk` — live comparisons against a standalone `java` program, no MegaMek (`tests/test_hashmap_order.py`, ~20 s): excluded from the default run, `-m jdk` to run.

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

- **Observation**: 187 base features (`observation.OBS_SIZE`) + a 31-channel board encoding; action `MultiDiscrete[n_hexes, 6]` (34 channels and a mode dimension with `jump_mode="action"`). Channel and feature breakdowns: `docs/observations-and-rewards.md`. Optional blocks (sim, 1v1, all off by default; their measured results, and the list of sim / Princess ports after which checkpoints trained with a reply block see shifted inputs, are in that doc under "Optional observation blocks"):
  - `enemy_reach_channels` (+5): where the enemy *can* be at the firing phase and per-destination range / LOS. A rules fact, valid against any opponent; part of the scoreboard recipe.
  - `known_reply_channels` (+4, +1 with `known_reply_flag`; needs reach): the reply planes at the enemy's actual hex on decisions where it is known, nothing (`known_reply_fill: zero`) or the enemy staying (`stay`) elsewhere. No predictor. `zero` fill: never below reach in 7 cells, gains in 4 (mean +5.6, 1.3x a reach run's time); off by default, adopting it is the user's decision (`docs/STATE.md`).
  - `predicted_reply_channels: <checkpoint>` (+4; needs reach): the same planes at the hex a frozen `EnemyHexHead` predicts. Gains in 5 of 9 measured cells, never below reach; needs a predictor per pairing. `predicted_reply_mode: expect | conf` rejected as a default.
  - `princess_reply_channels` (+4): Princess's deterministic reply per destination. An opponent-specific oracle: ceiling measurements only (design rule above).
  - `unit_state_channels` (+15) / `dest_move_channels` (+3): unit facts the rest leaves out (dry weapons, pilot hits, immobile; the enemy's move when it moved first) as constant planes, and per destination the best TMM over its facings' moves with that move's attacker modifier / fall risk. Rules facts; off by default: at 1M unit state +1.7 W − L pooled (+7.8 UrbanMech only, inconclusive; 3M check D-038 in `docs/experiments/DIRECTIONS.md`), destination planes −1.0 (rejected).
  - `aux_enemy_coef`: an auxiliary enemy-hex head (`agent.EnemyHexHead`); rejected as a default.
  - Eval-only diagnostics: `princess_reply_ghost`, `predicted_reply_oracle_hex`, `predicted_reply_correct_prob`, `predicted_reply_ablate`, `princess_reply_ablate`.
- **`obs_los_rule`** (sim, default off): every LOS / cover value of the observation from `firing.unit_los` on the units as the move leaves them (prone, in water, in buildings) instead of the standing-height table (`megamek_gym/sim/obs_los.py`). Same shape, different values: switching it on needs a retrain. Cover is the rule's single +1 (depth-1 water and short buildings included). On divided lines the observation takes Java's side (`obs_divided_java`, default on, legacy off); depth-1 water leg cover is its own plane (`water_cover_channel`, off): `docs/observations-and-rewards.md`.
- **Jump movement**: Controlled by `jump_mode` config. `"heuristic"` (default): backend auto-picks ground movement, uses jump only for hexes unreachable by walk/run — no architecture changes. `"action"`: adds a mode dimension to the action space (`MultiDiscrete[n_hexes, 2, 6]`), 3 extra observation channels, and a `mode_head` in the agent — full agent control over walk vs jump.
- **RL physical attacks** (sim): `rl_physical: none | princess` (default `none`; `princess` makes the RL unit declare Princess's own kick / punch choice: a baseline arm only, never the recipe). The pieces a learned step can reuse are `Game.rl_physical_phase` (options with their rules facts), `Game.rl_physical_policy` (a caller's hook) and `Game.resolve_physical_phase`. No env decision step, action or head yet: open design in `docs/melee-step-design.md`; details in `megamek_gym/sim/CLAUDE.md` and `docs/sim-status.md` "Physical Attacks".
- **Reward**: composable Python-side reward functions (DamageDelta, ExpectedDamage, LocationDestruction, RangeAdvantage, Cover, PronePenalty, TimeCost, NoContactCost, WinLoss), selected by `reward_mode`. Ablation switches: `time_cost`, `shaping_anneal_start`, `draw_penalty`, `win_loss_scale`, `potential_shaping`, `cover_requires_los` (default on in the sim), `no_contact_cost` / `no_contact_def` / `no_contact_anneal` (sim, default off; `docs/no-contact-cost-design.md`), with `no_contact_grace` + its input plane `contact_counter_channel` and the cost's own fade `no_contact_fade_start` / `_end` (sim, default off; D-030). The sim's game-ending step is paid by the same rule as every other step (its firing report and line of sight reach the reward; `docs/experiments/2026-12-08-terminal-step-reward.md`). Component details: `docs/observations-and-rewards.md`; switch table: `megamek_gym/sim/CLAUDE.md`.

Newline-delimited JSON over TCP (default port 9999). See `docs/java-bridge.md` for protocol details, persistent JVM reset, and known pitfalls.

## Dependencies on `../megamek` Repo

This project requires a sibling checkout of the [megamek](https://github.com/MegaMek/megamek) repo with RL bridge files added. Since 2026-12-15 our fork's `main` is upstream `1ead294a6b` (`v0.51.02.1-29`) merged with the RL bridge, with **Total Warfare pinned** by the harness (upstream defaults to Core Rules) and its data staged from the sibling `../mm-data` (`43d5045934`); the old fork is branch `main-pre-upstream-1215` in both repos. The sim still mirrors the old Java in places: the open ports and the stored Java sets to re-collect are `docs/TODO.md` T-208 (`docs/java-bridge.md` "Fork base"). When the Java implementation is relevant to the issue (e.g., debugging protocol errors, changing observations/actions/rewards), read the corresponding Java-side code in `../megamek/src/megamek/client/bot/rl/`. Start with `../megamek/src/megamek/client/bot/rl/CLAUDE.md` for Java-side architecture and known limitations.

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
./gradlew :megamek:runRLGameRunner -PrlArgs="unit1|unit2|board|port|timeout|maxSaves|paranoidSave|rlStartPos|oppStartPos|rlDeployment|firingStrategy|maxGameRounds|perfLog|opponentType|forceGC|memLog|autoWakePilot|forceUnconsciousOnTurn|rlFixedX|rlFixedY|oppFixedX|oppFixedY|enableGameReports|validateCaches|scriptedRolls|rngSeed|forcedWithdrawal|tacopsSprint"
```
Launches `RLGameRunner.main()` with pipe-delimited arguments. All args are optional and positional. Key options: `unit2` (opponent) accepts comma-delimited names for multiple opponents (e.g., `"Jenner JR7-D,Locust LCT-1V"`); `oppFixedX`/`oppFixedY` accept comma-delimited coordinates (e.g., `"5,10"`/`"3,12"`); `firingStrategy` accepts `"princess"` (default), `"naive"`, or `"none"` (no firing); `opponentType` accepts `"princess"` (default) or `"rl"` (second RLBotClient sharing the same socket, for dual-bot validation); `rngSeed` accepts a long integer for deterministic RNG (-1 = disabled, ignored if `scriptedRolls` is set); `forcedWithdrawal` (`true` / `false`, default **false**; `MegaMekConfig.forced_withdrawal`) switches Princess's Forced Withdrawal rule, and her honor rule with it, back on; `tacopsSprint` (`true` / `false`, default false; megamek branch `rl-sprint`, `JavaProcess(tacops_sprint=...)`) switches the TacOps sprinting option on, with the RL list's sprint tier (`movement_type` per legal move). See `megamek/src/megamek/client/bot/rl/CLAUDE.md` for the full arg reference table.

**Documentation**: `docs/rl-python-side.md` in the megamek repo contains the original task spec for this Python environment.

## Project Structure

Per-file listings live next to the files: **`tests/README.md`** (what every test file covers) and **`tools/README.md`** (every root script and `tools/` script). Add a line there, not here, when you add a test or a script.

```
megamek_gym/
├── __init__.py          # Gymnasium env registration (MegaMekGym/MegaMek-v0)
├── agent.py             # SpatialHierarchicalAgent (the CNN agent), EnemyHexHead auxiliary head, checkpoint loading
├── config.py            # MegaMekConfig dataclass with YAML save/load
├── env.py               # MegaMekEnv: the Java-backend Gymnasium env
├── java_process.py      # JavaProcess: Gradle launcher wrapper; MEGAMEK_RL_DEBUG turns on the bridge's debug dumps
├── observation.py       # Flattens JSON observations to the fixed float array
├── reward.py            # RewardFunction base class and the reward components
├── oracle.py            # Search oracle library (Game cloning rollouts, candidate scoring, regret)
├── run_records.py       # Per-run records (runs/<run>/run.json): git capture, status, eval records, heartbeat
├── checkpoints.py       # Checkpoint retention (MEGAMEK_KEEP_CHECKPOINTS)
├── resources.py         # Torch thread sizing, PPO update chunk size, GC tuning
├── workstation.py       # Workstation jobs: memory-capped scopes, admission queue, JVM slots, port blocks (`ws.py`)
├── telemetry.py         # CPU / RAM / GPU sampling to TensorBoard
├── pytest_plugin.py     # --megamek-dir / --port pytest options
├── argutil.py           # argparse helpers
└── sim/                 # The Python simulator: the training backend (see megamek_gym/sim/CLAUDE.md)

configs/                 # default.yaml (Trebuchet mirror, sim, CNN), quick_test.yaml, queue_*.yaml, mirror_survey/, demo/
tests/                   # pytest suites (tests/README.md); sim_validation/ = the sim-vs-Java suite
tools/                   # analysis/, bench/, debug/, validation/, viewer/ (tools/README.md)

train_ppo.py             # CleanRL-style PPO training script
train_queue.py           # Queue runner: parallel lanes, --detach, --inbox daemon, chained evals
eval.py                  # Evaluate a checkpoint (results to runs/<run>/evals/)
experiments.py           # Experiment tracking CLI: list / show / compare / md + status / stop / wait
search_oracle.py         # Greedy 1-ply search oracle
sync_runs.py, box_watch.py, box_status.py   # Remote box: pull results, event watcher, health report
tune_envs.py, tune_lanes.py, tb_summary.py  # Throughput calibration, TensorBoard summaries
ws.py                    # Workstation jobs: run under a memory cap / status / stop <label>
Dockerfile, compose.yaml # CPU-only training image and inbox daemon for the rented box
.github/workflows/ci.yml # CI: unit suite, lint, secret scan

docs/
├── STATE.md             # Read first: box, held branches, prepared work, what waits on the user (overwritten)
├── TODO.md              # Engineering to-dos (T-nnn), one line each
├── DECISIONS.md         # User decisions, one dated line each
├── sim-status.md        # Sim rules coverage vs Java: the status matrix
├── observations-and-rewards.md  # Observation channels, optional blocks, reward components
├── training.md          # Training commands, hyperparameters, evaluation, queue, experiment workflow
├── java-bridge.md       # TCP protocol, persistent JVM reset, known pitfalls
├── remote-compute.md    # The rented box: Docker usage, runbook
├── benchmarking.md, demo-figures.md
├── workstation-resource-plan.md  # Memory / JVM / port coordination between agents: measurements, phases (phases 0-1 done, `ws.py`)
├── melee-step-design.md, no-contact-cost-design.md, self-play-plan.md, hybrid-compute-plan.md   # Designs and plans
└── experiments/         # Curated experiment log (runs/ is gitignored)
    ├── README.md        # Index, generated from the entries' Bottom line blocks
    ├── SUMMARY.md       # What the log adds up to: claims by theme, tried and rejected (bounded)
    ├── DIRECTIONS.md    # Open experiment directions (D-nnn): Ready / Candidate / Parked
    ├── BASELINES.md     # Standing scoreboard (tools/analysis/survey_table.py)
    ├── TEMPLATE.md      # Entry template
    └── BACKLOG-archive.md  # Frozen text of the former backlog's open rows (B-n anchors)
```

## Configuration

Game parameters are managed via `MegaMekConfig` (a dataclass in `megamek_gym/config.py`). Configs can be saved/loaded as YAML for experiment reproducibility.

**Defaults**: `backend="sim"`, `action_space_type="hierarchical"` (the spatial CNN path, the only training mode), `jump_mode="heuristic"`. The flat and hierarchical-MLP agents were removed on 2026-12-06 (`docs/architecture-trim-assessment.md` batches 0–3): `use_cnn`, `max_destinations` and `cnn_embed_dim` are retired keys (`config.RETIRED_KEYS`) — old YAMLs and checkpoint configs naming them load, one with `use_cnn: false` (an MLP checkpoint) is refused with an error naming the removal. `action_space_type="flat"` remains a Java-env-only observation / `Discrete` action mode for the validation collector and the smoke tests.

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

# Java env flat mode (validation collector / smoke tests only; no agent trains on it)
cfg = MegaMekConfig(action_space_type="flat", backend="java")
```

Board dimensions are auto-derived from the board name (e.g., `"16x17"` in `"Map Set 6/16x17 BattleForce 2"`). For boards without parseable dimensions, set `board_width` and `board_height` explicitly.

The `tools/validation/smoke_test.py` accepts `--config path/to/config.yaml` with optional `--megamek-dir` and `--port` overrides.

**Sim backend units**: The canonical list is `SUPPORTED_UNITS` in `megamek_gym/sim/unit.py` (derived from `UNIT_TEMPLATES`): Trebuchet TBT-5S, Preta C-PRT-O Invictus, Hunchback HBK-4G, Locust LCT-1V, Jenner JR7-D, and UrbanMech UM-R60. Config validation warns if a sim-backend unit is not in the list. Component type constants (`SUPPORTED_WEAPON_TYPES`, `SUPPORTED_AMMO_TYPES`, `SUPPORTED_EQUIPMENT_TYPES`, `SUPPORTED_QUIRKS`) are also derived from templates — the sim has weapon-specific code paths, so unlisted types will silently malfunction. A template's `heat_sinks` is a count; set `heat_sink_capacity: 2` for double heat sinks (the Preta), and check a new unit against its MTF with `tests/test_heat_capacity.py` and against Java with `tests/test_val_unit_state.py::TestHeatSinkCapacity`. See `megamek_gym/sim/CLAUDE.md` for the full supported unit, board, and config reference.

**Matchup balance (Battle Value)**: every sim template carries MegaMek's base BV (`UnitTemplate.bv`, map in `UNIT_BV`; table in `docs/sim-status.md`). `MegaMekConfig.bv_summary()` returns `(rl_bv, opponent_total_bv, ratio)`, and config validation warns when the ratio exceeds `max_bv_ratio` (default 1.5, `0` disables) so a config doesn't accidentally set up a trivially winnable or hopeless fight. Raise `max_bv_ratio` in the YAML when a lopsided matchup is intentional. Java cross-validates the constants via the per-unit `bv` observation field (`tests/test_val_unit_state.py`).

**Multi-board training (`board_pool`)**: `board_pool: [boards]` (sim, training only, opt-in) makes env *i* play `board_pool[i % len]` for the whole run (`MegaMekConfig.board_for_env`); all pool boards must share `board`'s dimensions, and `board` stays what `eval.py` uses without `--config`. Results and the per-board cost against specialists: `docs/training.md` "Multi-board training".

**Opponent start hexes (`exclude_passive_opponent_starts`, default true)**: with `randomize_start`, the opponent's deployment zone leaves out the City (Downtown) start hexes from which Java's Princess is shown to park (user decision 2026-12-16: at least 3 Java games, two thirds of them 40 rounds without contact). On the south strip default configs use: Hunchback 6, Trebuchet 5, UrbanMech 7, Preta 3; the north / west / east strips have their own lists (`swap_start_sides`, `deploy_axis: ew`); none for the Jenner, Locust or other boards. Measured, not hand-picked: `tools/analysis/princess_start_hexes.py` (the sim picks the starts, Java decides) writes `megamek_gym/sim/passive_opponent_starts.json` with each hex's Java counts. A checkpoint config saved before the key existed loads with it off; eval records and `run.json` carry `deploy_zones`, and `survey_table.py` marks cells on changed zones. Hex lists, the rule and the re-measurement history: `megamek_gym/sim/CLAUDE.md` "Opponent start hexes".

**Fixed deployment coordinates**: Set `rl_fixed_coords: [x, y]` and/or `opponent_fixed_coords: [x, y]` in YAML config (or as tuples in Python) to pin a unit to an exact hex every game. Uses MegaMek's `Board.START_ANY` zone with a 1-hex rectangle. When not set (default `null`), the heuristic picks a hex within the configured zone as before.

## Training

CleanRL-style PPO with action masking. See `docs/training.md` for commands, hyperparameters, evaluation, and training queue.

Quick reference:
```bash
poetry run python train_ppo.py --megamek-dir ../megamek
poetry run python eval.py --checkpoint path/to/checkpoint.pt --num-episodes 10
```

**Launching and monitoring (Claude-operable):** launch training detached through the queue runner, never as a bare foreground `train_ppo.py` (its stdout would be lost): `poetry run python train_queue.py <configs and/or queue YAMLs> --parallel K --detach` prints the queue dir, pid and log and returns. Check progress with `poetry run python experiments.py status` (live queues/lanes, per-run update N/M, %, ETA, SPS, rolling win%, heartbeat age with a `STALLED?` flag, finished-recently list); block on completion with `experiments.py wait [targets] --timeout S` (run it in a background shell to be notified; exit 0 ok / 1 failed / 2 timeout); abort with `experiments.py stop <run|queue_dir|inbox> [--drain|--force]`. `train_queue.py --inbox --parallel K --detach` runs a daemon that processes every YAML dropped into `runs/queue_inbox/` in filename order. Queue entries may be `kind: eval` / `kind: oracle` on a `checkpoint:` as well as training configs, and a training entry's `evals: {seeds: [1, 2]}` (or an eval/oracle entry's `after: <run>`) chains its evals so they launch into a free lane the moment the run succeeds; a training entry's `after: <run>` + `checkpoint_field: <config key>` chains it on another run's checkpoint the same way — put an experiment's runs and evals in one queue file, longest runs first (`docs/training.md` "Job kinds"). On the remote box (`docs/remote-compute.md` "The box": `ssh box` for routine work, `ssh box-admin` for system changes) the same daemon runs in Docker; `sync_runs.py pull box:megamek-gym/runs` brings results home (a workstation systemd user timer, `megamek-sync.timer`, runs it every 5 minutes), `poetry run python box_watch.py` turns the synced tree into an event stream (one line per finish, crash, stall, eval, inbox move; silent otherwise; `--until-event` / `--until-idle` for a background shell) to arm the Monitor tool on, and `poetry run python box_status.py --brief` is the host-health tick: pull, RAID/reboot/RAM/disk/container flags, lanes, inbox, next finish. Follow the runbook in `docs/remote-compute.md` ("Runbook: an experiment on the box") to dispatch, monitor (the watcher re-armed every 30 minutes plus a `/loop 4h` health tick) and close out an experiment there. The trainer writes a progress heartbeat to `runs/<run>/run.json` after every update, so all of this works from the records alone. Details: `docs/training.md` "Launching and monitoring runs (detached)".

**Experiment tracking**: every run writes `runs/<run>/run.json` (status, git hashes, final metrics); `eval.py` persists results to `runs/<run>/evals/`. Query with `poetry run python experiments.py` (`list` / `show` / `compare --last 5` / `md`). Conclusions from experiments belong in the curated log `docs/experiments/` — see `docs/training.md` for the workflow.

## Java Bridge

See `docs/java-bridge.md` for communication protocol, persistent JVM reset, known pitfalls (JVM shutdown race, crash recovery, no early termination on leg loss, AsyncVectorEnv info dict, unconscious pilot, mid-game reset, move enumeration), and Java error debugging.

## Development Notes

- **V1 scope**: movement phase only, 1v1, single mek per side, BattleForce 2 map
- **Fire mechanics disabled**: `tacops_start_fire` and `woods_burn_down` are set to false in `RLGameRunner.initializeServer()`. This prevents accidental fire ignition and woods burning down. Empirically negligible: fire only triggers on weapon *misses* in wooded hexes, gated by a 2d6≤3 accident roll (8.3%) then a TN 9 ignition roll (27.8%), yielding ~0.014 expected ignitions per round with Trebuchet-class loadouts (~1 fire per 70 rounds). Safe to leave disabled.
- **Reward shaping** is done in Python (not Java) so you can iterate without recompiling
- Parallel training uses per-environment port offsets: `port = rl_port + env_index`
- **The opponent is MegaMek's built-in Princess AI.** In the sim she ranks her own candidate paths (a port of Java's `PathEnumerator` + `validatePaths`, `megamek_gym/sim/princess_paths.py`), herds to her heat map's anchor, and has Java's unmoved-enemy estimate, `MoveToContact` long-range paths, water hazard and sprinting (under `allow_sprint`). Exact against stored Java decisions on boards without water, bridges or buildings; what is not ported (rubble hazard term, leveling target) is in `docs/sim-status.md` "Princess AI Fidelity".
- **Hull breach** (sim): a mek's location under water floods when it has no armor left, or on a 10+ after damage; its weapons, ammunition, sinks and jets are out for the game, a center-torso or head breach destroys the unit (`megamek_gym/sim/breach.py`; `docs/sim-status.md` "Hull breach"). No new observation feature: a flooded weapon reads as destroyed.
- **Forced withdrawal is off on both backends** (user decision): Princess fights to the death in the sim and, by default, in the Java harness (`RLGameRunner` arg `forcedWithdrawal` / `MegaMekConfig.forced_withdrawal`, default `false`; `true` restores upstream's withdrawal and honor rules). `Unit.is_crippled()` reports the status and nothing acts on it. Java records collected before 2026-11-25 had it on.
- **Sim-rule branch checklist (whole-game parity gate)**: a branch that changes sim rules or Princess runs `poetry run python tools/validation/outcome_parity.py gate --workers 4` (sim only, no JVM) and `tools/validation/game_hash.py check` on both `tests/data/game_hashes*.json` (the unit test replays a subset) and `tools/validation/behaviour_diff.py --base master --expect <the classes it means to change>` before review (its UNEXPECTED lines go in the entry with a cause), and its entry names every MOVED / BRANCH group of the output with a cause or a `docs/TODO.md` line; the reviewer checks that list against the gate's output. KNOWN groups (accepted gaps) print with their cause on every run. The accepted table (`docs/experiments/parity_accepted.json`) is re-recorded only after review, on the integrated tree, with `--record --causes`, never to make a branch pass; new Java cells go in through `parity_sources.json` + `reference build`.
- **Work tracking (since 2026-12-14; replaces the former experiments backlog file)**: each fact has one home. `docs/STATE.md` = where things stand now (overwritten). `docs/TODO.md` = engineering work, one line per item (`T-nnn`): sim / Princess / validation gaps, bridge, trainer, tooling. `docs/experiments/DIRECTIONS.md` = experiment directions (`D-nnn`), at most three lines each, the *Ready* tier is what gets picked next. `docs/DECISIONS.md` = user decisions. Results live in the experiment entry (`docs/experiments/YYYY-MM-DD-*.md`); its three-line **Bottom line** block (title / kind / verdict, question, answer ≤ 220 characters) is the only summary written by hand, the index table in `docs/experiments/README.md` is generated from the blocks (`tools/analysis/experiment_index.py build`), and `SUMMARY.md` holds what the log adds up to as claims by theme plus a "Tried and rejected" table: a new result edits the claim it changes, nothing is appended (300 lines / 30 KB). Rules: a finished to-do or a run direction is **deleted** from its list in the same commit (the entry, git and `sim-status.md` are the record); a new item is one line with a link to its detail, never a prose row; a review finding or a discrepancy found on the way is a `T-` line; a follow-up experiment is a `D-` line that names its cheapest next step; code comments cite the ID. Size budgets are enforced by `tests/test_tracking_docs.py`.
- **This file is loaded into every session: keep it lean.** It states how things are now (≤ 48 KB, enforced by `tests/test_tracking_docs.py`). A result or a dated history line goes into its experiment entry and `SUMMARY.md`; a flag's details into `docs/observations-and-rewards.md`, `docs/training.md` or `megamek_gym/sim/CLAUDE.md`; a new test or script gets its line in `tests/README.md` / `tools/README.md`. Here: at most one or two lines per flag or rule, with a pointer.
- **Sim status tracking**: `docs/sim-status.md` is the single source of truth for sim-harness feature status: a status matrix in the present tense. When you implement, simplify, descope or plan a sim feature, or add validation coverage, update its row in the same commit: Status, the test files in Validation, and a Notes cell of at most 350 characters (what the sim does, how it differs from Java, open gaps as `TODO.md T-nnn`, one link to the entry). No dates, history or counts there; do not add feature-status inventories to CLAUDE.md files.

## Benchmarking & Diagnostics

Scripts for performance testing, memory benchmarking, sim profiling, memory growth tracking, and move distribution analysis. See `docs/benchmarking.md` for all commands and usage.

## Future Goals

In priority order (user decision 2026-11-28; melee moved ahead of firing control by user decision 2026-12-01, `docs/experiments/2026-12-01-fire-and-melee-scope.md`). Before item 1: the sim-fidelity batch in progress (skid rule, Princess's unmoved-enemy estimate, water cover, `MoveToContact`, deep-water jump fix) and one full scoreboard retrain after it. Sim rules-coverage subsets of these goals are tracked with per-feature status in `docs/sim-status.md`:

1. **Melee for the RL agent** — kick / punch as the agent's own learned decision, a separate decision step after movement (the choice to melee) when an attack is legal; automatic melee on Princess's physical rule is only an optional comparison arm (user decision 2026-12-01, `docs/experiments/2026-12-01-fire-and-melee-scope.md`). Princess already kicks and punches in the sim's physical phase (Java-exact); the agent cannot. Charge / DFA are not part of this item (deferred, below).

2. **Firing control** — The agent currently only controls movement; firing is handled automatically by Princess's fire control (or `naive`/`none` strategies). Weapon selection, target choice and torso twist as agent actions; `firing_mode="agent_target"` (agent picks the target) is the first step. The largest part of the 1v1 decision space the agent does not control. Its original motivating case (Preta vs Hunchback drawing ~50 %) was a sim heat error (`docs/experiments/2026-11-24-preta-double-heat-sinks.md`); the current evidence is in (`docs/experiments/2026-11-25-firing-headroom.md`, `2026-11-28-heat-tolerance-all-units.md`).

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
