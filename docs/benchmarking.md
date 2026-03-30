# Benchmarking & Diagnostics Reference

## Performance Testing

Use `perf_test.py` to diagnose timeout issues when running multiple parallel environments:

```bash
# Baseline: single env, no contention
poetry run python perf_test.py --megamek-dir ../megamek --num-envs 1 --mode sequential

# Reproduce parallel startup (mimics AsyncVectorEnv)
poetry run python perf_test.py --megamek-dir ../megamek --num-envs 4 --mode parallel

# Test staggered startup to reduce contention
poetry run python perf_test.py --megamek-dir ../megamek --num-envs 4 --mode staggered --stagger-delay 10
```

Reports per-env timing breakdown (Java start, socket connect, first observation) and diagnoses bottlenecks. Connection timeout is configurable via `connection_retries` and `connection_retry_delay` in config.

## Memory Benchmarking

Use `mem_benchmark.py` to measure actual memory consumption across different numbers of parallel environments:

```bash
# Test 1, 2, 4, and 8 envs (default)
poetry run python mem_benchmark.py --megamek-dir ../megamek --env-counts 1,2,4,8

# Quick test with fewer episodes and shorter games
poetry run python mem_benchmark.py --megamek-dir ../megamek --env-counts 1,2 --episodes-per-env 2 --max-game-rounds 5
```

For each env count, starts N environments, runs a few episodes to stabilize memory, then measures per-JVM RSS (actual resident memory from `/proc`), JVM heap usage (from `[rl-mem]` log lines), and Python process RSS. Reports a summary table.

The `mem_log` config field (default 0) controls Java-side memory logging verbosity: 0=off, 1=basic heap+delta, 2=pool breakdown, 3=class histogram. The benchmark enables level 1 automatically.

## Sim Profiling

Use `bench_sim.py` to profile the pure-Python simulator's per-phase latency and memory usage:

```bash
# Default: 20 games, full report with tracemalloc
poetry run python bench_sim.py

# Quick test with verbose per-game output
poetry run python bench_sim.py --num-games 5 --verbose

# Scaling benchmark (1/2/4/8 in-process envs)
poetry run python bench_sim.py --scaling --env-counts 1,2,4,8
```

Monkey-patches sim internals with timing wrappers (zero sim code changes) to break down per-step latency into phases: move enumeration (RL + opponent), Princess AI, firing, heat, observation flattening, and reward computation. Also reports RSS memory at checkpoints, key object sizes, and tracemalloc top allocations.

## Feature Predictiveness Diagnostic

Use `diagnose_features.py` to test whether the critic's 121 base state features contain enough signal to predict GAE returns. Collects rollout data, fits sklearn models (LinearRegression + RandomForest), and reports R^2 scores with feature importance rankings.

```bash
# Random policy baseline (sim backend, fast)
poetry run python diagnose_features.py --config configs/sanity_check_sim.yaml --num-steps 4096 --num-envs 30

# With a trained checkpoint
poetry run python diagnose_features.py --config configs/sanity_check_sim.yaml --checkpoint runs/.../latest.pt --num-steps 4096 --num-envs 30

# Re-analyze saved data (no envs needed)
poetry run python diagnose_features.py --load feature_data.npz
```

Saves collected data to `feature_data.npz` for reuse. Interpretation guide: RF CV R^2 < 30% means features are the bottleneck; 30-60% means both features and capacity matter; 60%+ means the neural net needs more capacity or training. Use `--num-envs 30` with the sim backend for fast collection (~120k samples in under a minute).

## Memory Growth Tracking

Use `mem_growth.py` to track how JVM memory grows over many games within a single JVM:

```bash
# Track memory over 30 games
poetry run python mem_growth.py --megamek-dir ../megamek

# Quick test
poetry run python mem_growth.py --megamek-dir ../megamek --num-games 5 --verbose
```

Runs a single JVM through N games via persistent reset, capturing per-game RSS (from `/proc`) and JVM heap usage (from `[rl-mem]` log lines). Reports a time-series table and summary of memory growth.

## Move Distribution Analysis

Use `analyze_move_distributions.py` to measure legal move set sizes, reachable hex coverage, walk/run overlap, and facing coverage across multiple games:

```bash
# Default: 10 games, saves move_distributions.png
poetry run python analyze_move_distributions.py --megamek-dir ../megamek

# More games for robust statistics
poetry run python analyze_move_distributions.py --megamek-dir ../megamek --games 20 --output moves.png

# Different unit (adjust --walk-mp to match unit's walk MP)
poetry run python analyze_move_distributions.py --megamek-dir ../megamek --walk-mp 8 --config configs/locust.yaml
```

Generates an 8-panel PNG visualization (move count histograms, box plots by round, reachable hex % over time, hex category stacked bars, facing coverage scatter, walk vs run scatter, summary stats) plus detailed text statistics to stdout. Separates mobile steps (>10 moves) from immobile steps (prone/fallen) for cleaner analysis.
