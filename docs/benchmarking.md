# Benchmarking & Diagnostics Reference

## Performance Testing

Use `tools/bench/perf_test.py` to diagnose timeout issues when running multiple parallel environments:

```bash
# Baseline: single env, no contention
poetry run python tools/bench/perf_test.py --megamek-dir ../megamek --num-envs 1 --mode sequential

# Reproduce parallel startup (mimics AsyncVectorEnv)
poetry run python tools/bench/perf_test.py --megamek-dir ../megamek --num-envs 4 --mode parallel

# Test staggered startup to reduce contention
poetry run python tools/bench/perf_test.py --megamek-dir ../megamek --num-envs 4 --mode staggered --stagger-delay 10
```

Reports per-env timing breakdown (Java start, socket connect, first observation) and diagnoses bottlenecks. Connection timeout is configurable via `connection_retries` and `connection_retry_delay` in config.

## Sim against Java

Use `tools/bench/sim_vs_java.py` to measure environment steps per second of the sim against the Java bridge on one config (default `configs/default.yaml`), random legal actions (a random legal destination, then a random legal facing there):

```bash
poetry run python tools/bench/sim_vs_java.py --backend sim --seconds 120
poetry run python tools/bench/sim_vs_java.py --backend java --megamek-dir ../megamek --seconds 300
poetry run python tools/bench/sim_vs_java.py --backend sim --parallel 8 --seconds 120      # K independent envs
poetry run python tools/bench/sim_vs_java.py --backend java --megamek-dir ../megamek --parallel 4 --set "rl_unit=Preta C-PRT-O Invictus"
```

A step is one RL movement decision (the rest of the round is played inside `env.step()`); steps per second include the resets between games and no policy forward. `--parallel K` runs K single-env processes (K JVMs) and adds up their steps; it is not a training run's vector env. JVMs lease their ports from the workstation scheduler; the tool runs as a workstation job.

Measured 2026-12-18 on the idle workstation (8 cores / 16 threads), default config (Trebuchet mirror, Woodland), compiled pathfinder, megamek `6463b6e96d` ([entry](experiments/2026-12-18-sim-vs-java-speed.md)):

| Backend | Envs | Steps/s | Step mean | Reset mean |
|---|---|---|---|---|
| sim | 1 | 154.3 | 5.9 ms | 5.0 ms |
| sim | 4 | 564.0 | 6.5 ms | 5.6 ms |
| sim | 8 | 1,008.2 | 7.3 ms | 6.2 ms |
| Java | 1 | 1.81 | 491 ms | 595 ms |
| Java | 4 JVMs | 7.15 | 498 ms | 610 ms |
| Java, March 2026 bridge (megamek `2b2d604039`, a Gradle launch per game) | 1 | 0.84 | 527 ms | 5.06 s (launch to first observation) |

Sim / Java: 85x at one env, 79x at four (Preta against Hunchback: 150.7 against 1.83, 82x).

## Memory Benchmarking

Use `tools/bench/mem_benchmark.py` to measure actual memory consumption across different numbers of parallel environments:

```bash
# Test 1, 2, 4, and 8 envs (default)
poetry run python tools/bench/mem_benchmark.py --megamek-dir ../megamek --env-counts 1,2,4,8

# Quick test with fewer episodes and shorter games
poetry run python tools/bench/mem_benchmark.py --megamek-dir ../megamek --env-counts 1,2 --episodes-per-env 2 --max-game-rounds 5
```

For each env count, starts N environments, runs a few episodes to stabilize memory, then measures per-JVM RSS (actual resident memory from `/proc`), JVM heap usage (from `[rl-mem]` log lines), and Python process RSS. Reports a summary table.

The `mem_log` config field (default 0) controls Java-side memory logging verbosity: 0=off, 1=basic heap+delta, 2=pool breakdown, 3=class histogram. The benchmark enables level 1 automatically.

## Sim Profiling

Use `tools/bench/bench_sim.py` to profile the pure-Python simulator's per-phase latency and memory usage:

```bash
# Default: 20 games, full report with tracemalloc
poetry run python tools/bench/bench_sim.py

# Quick test with verbose per-game output
poetry run python tools/bench/bench_sim.py --num-games 5 --verbose

# Scaling benchmark (1/2/4/8 in-process envs)
poetry run python tools/bench/bench_sim.py --scaling --env-counts 1,2,4,8

# Another recipe config, or the no-config MegaMekSimEnv() (CNN observation without optional blocks)
poetry run python tools/bench/bench_sim.py --config configs/scoreboard_retrain/hbk_downtown.yaml
poetry run python tools/bench/bench_sim.py --config ""
```

Profiles the env training builds: by default the Trebuchet Woodland scoreboard recipe (`configs/scoreboard_retrain/treb_woodland.yaml`: spatial CNN observation, enemy reachable-set channels, expected-damage reward; until 2026-12-06 it profiled the removed hierarchical-MLP observation). Monkey-patches sim internals with timing wrappers (zero sim code changes) to break down per-step latency into phases: move enumeration (RL + opponent), Princess AI, firing, heat, observation flattening (the spatial encoder, with the reach block as a sub-row), and reward computation. Also reports RSS memory at checkpoints, key object sizes, and tracemalloc top allocations.

## Memory Growth Tracking

Use `tools/bench/mem_growth.py` to track how JVM memory grows over many games within a single JVM:

```bash
# Track memory over 30 games
poetry run python tools/bench/mem_growth.py --megamek-dir ../megamek

# Quick test
poetry run python tools/bench/mem_growth.py --megamek-dir ../megamek --num-games 5 --verbose
```

Runs a single JVM through N games via persistent reset, capturing per-game RSS (from `/proc`) and JVM heap usage (from `[rl-mem]` log lines). Reports a time-series table and summary of memory growth.

## Move Distribution Analysis

Use `tools/analysis/analyze_move_distributions.py` to measure legal move set sizes, reachable hex coverage, walk/run overlap, and facing coverage across multiple games:

```bash
# Default: 10 games, saves move_distributions.png
poetry run python tools/analysis/analyze_move_distributions.py --megamek-dir ../megamek

# More games for robust statistics
poetry run python tools/analysis/analyze_move_distributions.py --megamek-dir ../megamek --games 20 --output moves.png

# Different unit (adjust --walk-mp to match unit's walk MP)
poetry run python tools/analysis/analyze_move_distributions.py --megamek-dir ../megamek --walk-mp 8 --config configs/scoreboard_retrain/locust_desert.yaml
```

Generates an 8-panel PNG visualization (move count histograms, box plots by round, reachable hex % over time, hex category stacked bars, facing coverage scatter, walk vs run scatter, summary stats) plus detailed text statistics to stdout. Separates mobile steps (>10 moves) from immobile steps (prone/fallen) for cleaner analysis.

## Search Oracle (per-decision regret)

Use `search_oracle.py` to ask whether a plateaued checkpoint is at a dice/map ceiling or leaving wins on the table. At every RL movement decision of a sim eval game it clones the `Game`, scores candidate actions (policy top-k hexes, the other legal facings at the agent's hex, random legal moves) by the win fraction of M independently-seeded rollouts — the trained policy acting greedily, Princess opposing — and records the agent's value, the best candidate's value, and their difference (regret). Best-of-k selection is optimistic, so the best candidate and the agent's action are re-scored with fresh rollouts and regret is reported from the re-scored values.

```bash
# Dry run: tiny search, one game, nothing saved
poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \
    --num-games 1 --k 2 --n-random 1 --rollouts 2 --max-rollout-rounds 3 --no-save --verbose

# Regret along the agent's own trajectory (where is the policy wrong?)
poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \
    --num-games 100 --k 8 --n-random 4 --rollouts 32 --drive agent --workers 12

# Oracle win rate: the live game plays the oracle's best candidate (empirical upper bound)
poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \
    --num-games 100 --k 8 --n-random 4 --rollouts 32 --drive oracle --workers 12
```

Reports the live win rate, mean/median regret, the fraction of decisions with regret > 0.1, and regret broken down by round, range band, approach (closes/holds/opens), facing relative to the enemy, initiative, whether the best candidate differs by hex or only by facing, and own HP. Results persist to `runs/<run>/oracle/oracle_<ts>.json` (summary) and `oracle_<ts>_decisions.jsonl` (one line per decision with every candidate's counts and situation features) unless `--no-save`; `--out DIR` writes under `DIR/oracle/` instead.

`tools/analysis/princess_reply_probe.py <oracle_<ts>.json> --workers 12` replays a record, applies every scored candidate on a clone, lets Princess reply, and reports how much within-decision candidate-value variance the post-reply state explains beyond the current per-destination features (the precheck behind `princess_reply_channels`; ~1–2 min per 100 games).

Reading it: near-zero regret everywhere ⇒ ceiling; regret concentrated in a bucket ⇒ a specific learnable failure. Both the live agent and the rollouts act greedily, so compare the live win rate against `eval.py --deterministic` on the same checkpoint, not the stochastic training-time rate. Per-decision values have SE ≈ sqrt(p(1−p)/M) ≈ 0.09 at M=32 — interpret aggregates over ≥ ~1000 decisions, not single decisions. Draws and depth-capped rollouts score 0 (value = win fraction); all four counts are stored so other scorings can be recomputed from the JSONL.

Measured cost at the defaults (desert mirror, 17 candidates, M=32): ~13.5 s per decision and ~170 s per game single-core — early-round decisions cost ~30 s, late ones a few seconds because rollouts end as soon as the game is decided. Cost knobs: candidates ≈ `--k` + `--n-random` + up to 5 facing alternatives (`--no-facing-alts` drops them); rollouts per decision ≈ candidates × `--rollouts` (+ 2 × `--rescore-rollouts` for `--rescore`; defaults to `--rollouts`, raise it to sharpen the rescored best − agent label without paying for the k-way screen). `--max-rollout-rounds` caps rollout depth. Rollouts are batched in lockstep with one policy forward per round (`--forward-chunk`); `--workers N` distributes games across processes (each loads the agent on CPU with one thread). The oracle needs `backend: sim` and `use_cnn: true`; it never touches the live game's RNG.

