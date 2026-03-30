# Training & Evaluation Reference

## Training

CleanRL-style PPO with action masking. Uses `AsyncVectorEnv` for parallel environments (each env spawns its own JVM).

```bash
# Basic training run
poetry run python train_ppo.py --megamek-dir ../megamek

# Fewer envs, shorter run (smoke test)
poetry run python train_ppo.py --megamek-dir ../megamek --num-envs 1 --total-timesteps 500 --num-steps 64

# Resume from checkpoint
poetry run python train_ppo.py --megamek-dir ../megamek --resume runs/megamek-ppo__1__*/checkpoints/latest.pt

# View metrics
tensorboard --logdir runs/

# Analyze a run (compact text summary for LLM or terminal)
poetry run python tb_summary.py runs/sanity-check__1__*

# Compare multiple runs
poetry run python tb_summary.py runs/run_a runs/run_b

# Quick health check
poetry run python tb_summary.py runs/latest_run --diagnostics-only

# Last 20% of training only
poetry run python tb_summary.py runs/latest_run --tail 20
```

## Evaluation

```bash
poetry run python eval.py --checkpoint runs/megamek-ppo__1__*/checkpoints/latest.pt --num-episodes 10
poetry run python eval.py --checkpoint path/to/checkpoint.pt --deterministic  # greedy policy

# Random baseline (uniform over legal moves)
poetry run python eval.py --random --num-episodes 10
```

## Run Directory Structure

```
runs/{exp_name}__{seed}__{timestamp}/
├── events.out.tfevents.*           # TensorBoard logs
└── checkpoints/
    ├── step_NNNNN.pt               # Periodic checkpoints
    └── latest.pt                   # Most recent checkpoint
```

## Key Hyperparameters

- `--ent-coef` (default 0.01) -- entropy bonus; increase if agent converges to a bad policy too quickly
- `--num-envs` (default 4) -- more envs = more data per update, but more JVM processes
- `--num-steps` (default 128) -- rollout length; longer = better advantage estimates but more memory
- `--learning-rate` (default 3e-4) -- with `--anneal-lr` enabled by default

## Recommended Fast-Training Args

```bash
poetry run python train_ppo.py --megamek-dir ../megamek --config configs/default.yaml \
  --num-envs 8 --num-steps 256 --stagger-delay 3
```
- `--config configs/default.yaml` -- uses `firing_strategy: naive` (faster Princess AI) and `max_rotating_round_saves: 0` (no disk I/O from saves)
- `--num-envs 8` -- amortizes reset blocking (when one env resets, 7 others already contributed recent steps)
- `--num-steps 256` -- longer rollouts = fewer rollouts = less reset overhead per update
- `--stagger-delay 3` -- faster startup (default 10s is conservative)

**Timing instrumentation:** Each update prints `rollout=Xs train=Ys episodes=N` to identify bottlenecks. Also logged to TensorBoard under `timing/rollout_seconds`, `timing/train_seconds`, `timing/episodes_per_rollout`.

**Dependencies:** `torch`, `tensorboard` (added to pyproject.toml alongside gymnasium/numpy/pyyaml)

## Training Queue

Queue multiple training runs to execute sequentially (e.g., overnight hyperparameter sweeps). Each run is a subprocess with full process isolation -- crashes in one run don't affect the queue.

```bash
# Run a queue
poetry run python train_queue.py sweep.yaml

# Preview commands without running
poetry run python train_queue.py sweep.yaml --dry-run

# Resume an interrupted queue
poetry run python train_queue.py --resume runs/queue__*/queue_state.yaml
```

**Queue YAML format** -- each run references a complete config file (the config is the source of truth):
```yaml
runs:
  - name: "lr-high"              # optional display label
    config: configs/lr_high.yaml
  - name: "lr-low"
    config: configs/lr_low.yaml
  - config: configs/ent_sweep.yaml   # name defaults to config stem
```

**Error recovery:** If a run fails (nonzero exit), the queue logs the failure and continues to the next run. A summary table at the end shows which succeeded/failed.

**Interrupt handling:** First Ctrl+C lets the current run finish gracefully, then stops the queue. Second Ctrl+C force-quits.

**State persistence:** Progress is saved to `runs/queue__{timestamp}/queue_state.yaml` after each run. Use `--resume` to pick up where an interrupted queue left off.
