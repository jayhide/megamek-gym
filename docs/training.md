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

## Launching and monitoring runs (detached)

The workflow for starting training without holding a terminal, checking on it, and stopping it. Everything goes through `train_queue.py` (one run is a one-entry queue), and every state lives on disk (`run.json`, `queue_state.yaml`), so any shell — or Claude from the Bash tool — can see it.

```bash
# Launch in the background: configs and/or queue YAMLs, mixed freely
poetry run python train_queue.py configs/a.yaml configs/b.yaml --parallel 2 --detach
poetry run python train_queue.py configs/queue_x.yaml --parallel 2 --detach
#   -> prints the queue dir (runs/queue__<ts>/), pid, log (queue.log) and the status/wait/stop commands;
#      exits non-zero with the log tail if the queue dies within 3 s (bad config, missing file)

# What is running now
poetry run python experiments.py status            # machine load, live queues + lanes, running runs
poetry run python experiments.py status --json     # same, machine-readable
#   per running run: update N/M, %, ETA, SPS, games, rolling win%, heartbeat age (STALLED? when the
#   heartbeat is older than max(10 min, 3x the run's own update interval)), lane log path
#   plus runs that finished in the last 6 h (--recent H)

# Block until finished (for a background shell / notify-on-finish)
poetry run python experiments.py wait                          # everything currently running
poetry run python experiments.py wait runs/queue__<ts>         # one queue
poetry run python experiments.py wait <run> --timeout 7200 --report 600   # progress line every 10 min
#   exit 0 = all completed/succeeded, 1 = something aborted/crashed/failed, 2 = timeout

# Stop
poetry run python experiments.py stop <run>                    # SIGINT -> envs closed, run.json 'aborted'
poetry run python experiments.py stop runs/queue__<ts>         # abort in-flight lanes gracefully (2x SIGINT)
poetry run python experiments.py stop runs/queue__<ts> --drain # let in-flight runs finish, launch nothing new
poetry run python experiments.py stop <target> --force         # SIGKILL / force-kill lanes
```

**How it works.** `train_ppo.py` writes a heartbeat into `runs/<run>/run.json` after *every* PPO update (`progress.update/num_updates/pct/eta_seconds/sps/update_seconds/last_update_at` and the live game tallies), not only at checkpoints, so `status` needs no log parsing. The queue runner records its own pid, host and the in-flight lanes (name, pid, log file) in `queue_state.yaml`, sets `status: finished` on exit, and passes each lane's log path to the trainer (`MEGAMEK_QUEUE_LOG` → `run.json` `queue.log_file`). `--detach` re-executes the runner in its own session with stdout/stderr in `runs/queue__<ts>/queue.log`; per-lane logs are always written when detached (`logs/NN_<name>.log`). A detached queue survives the launching shell; stopping it is `experiments.py stop`, not Ctrl+C.

**Inbox daemon** (the "queue that never drains" from [remote-compute.md](remote-compute.md)):

```bash
poetry run python train_queue.py --inbox --parallel 4 --detach      # runs/queue_inbox by default
cp configs/queue_next.yaml runs/queue_inbox/20-next.yaml            # enqueue (filename order = priority)
cp configs/one_run.yaml   runs/queue_inbox/10-urgent.yaml           # a plain config works too
rm runs/queue_inbox/20-next.yaml                                    # cancel before it starts
poetry run python experiments.py status                             # shows daemon, pending files, current queue
poetry run python experiments.py stop inbox --drain                 # exit after the current queue
poetry run python experiments.py stop inbox                         # abort the current queue and exit
```

Each inbox file becomes its own `runs/queue__<ts>/` (with `inbox_source.yaml` and `queue_state.yaml`), then moves to `<inbox>/done/` or `<inbox>/failed/` prefixed with the queue dir name; files that do not parse go to `failed/` with a timestamp. `<inbox>/daemon.yaml` holds the daemon's pid, the current job and the processed list; `daemon.log` its output. `--inbox-once` processes what is there and exits (for cron-style use). A file sits in `<inbox>/active/` while its queue runs; if the daemon or the host dies mid-queue (a reboot, a container restart), the next daemon start finds it there, locates its `runs/queue__*/queue_state.yaml`, and resumes it before taking new files: finished runs stay finished, a run that was in flight continues from its `checkpoints/latest.pt` via `train_ppo.py --resume`, never-started runs launch from scratch. An `active/` file with no queue dir goes to `failed/` as `orphaned`. Eval and oracle entries (`kind: eval` / `kind: oracle`) are supported, including evals that chain onto a training entry of the same file (`evals:` / `after:`), see "Job kinds". The daemon runs one inbox file at a time, so a sweep and its evals belong in the same file; a file dropped later waits for the current one to drain.

For the remote box the same commands apply over SSH; the end-to-end procedure (dispatch, event-driven monitoring with `box_watch.py` plus `box_status.py --brief` health ticks, closing out) is the runbook in [remote-compute.md](remote-compute.md#runbook-an-experiment-on-the-box).

## Behavior cloning from the search oracle

The search oracle (`search_oracle.py`, `docs/benchmarking.md`) labels each decision of a live game with rollout-scored candidate hexes. `train_bc.py` clones the oracle's chosen hex into the spatial agent's destination head — the diagnostic that splits "PPO cannot learn it" from "the observation cannot express it" ([2026-09-05-behavior-clone-oracle.md](experiments/2026-09-05-behavior-clone-oracle.md)), and the direct route to the measured headroom.

**Datasets** (`megamek_gym/bc.py`): `runs/<run>/oracle/oracle_<ts>_obs.npz`, row *i* = line *i* of the sibling `_decisions.jsonl`. Each row holds the flat observation (8619 floats on 16×17 boards), `dest_mask`/`facing_mask`, every candidate's hex/facing/source/initial and rescored win fractions, `best_cand`/`agent_cand`/`played_cand`, and the live game seed. Produce them live with `search_oracle.py --save-obs` (use `--no-facing-alts`: facing contributed nothing in the oracle experiments, and it halves the candidates) or after the fact with `oracle_replay.py`, which replays each recorded game from its seed and fails loudly if any decision or outcome diverges from the record:

```bash
poetry run python oracle_replay.py runs/<run>/oracle/oracle_<ts>.json --workers 10
poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \
    --num-games 200 --drive agent --save-obs --no-facing-alts \
    --rollouts 32 --rescore-rollouts 128 --workers 12 --seed 3
```

Use a fresh `--seed` per data run: the live game seed is derived from the master seed and the game index, so two runs with the same master seed replay the same game starts.

Collect BC data with `--drive agent`, not `--drive oracle`: the oracle's corrections live on the agent's own trajectory (phase 2b measured ~0.9 genuine improvements per agent-drive game vs ~0.16 per oracle-drive game). `--rescore-rollouts N` sizes the fresh rescoring of best + agent independently of the k-way screen; at 128 the rescored best − agent difference has SE ≈ 0.055, so the confirmed-label threshold of 0.1 is ~2 SE instead of ~1 at 32. It adds 2 × (N − 32) rollouts per decision (~+50% at the defaults).

**Training**:

```bash
CK=runs/<run>/checkpoints/latest.pt
DATA='runs/<run>/oracle/oracle_*_obs.npz'
poetry run python train_bc.py --checkpoint $CK --data $DATA --exp-name bc-ft                     # fine-tune encoder + dest head
poetry run python train_bc.py --checkpoint $CK --data $DATA --train head --lr 1e-3 --exp-name bc-head   # dest head only (encoder frozen)
poetry run python train_bc.py --checkpoint $CK --data $DATA --init fresh --lr 3e-4 --exp-name bc-fresh  # same architecture from scratch
poetry run python eval.py --checkpoint runs/bc-ft__1__*/checkpoints/latest.pt --deterministic --num-episodes 1000 --seed 1   # >= 1000 episodes: SE ~1.4 points
```

- **Loss**: cross-entropy of the policy's hex distribution *renormalised over the candidate hexes* toward the oracle's best candidate (`--loss-mask candidates`, default). Hexes the oracle never scored get zero gradient — they are unknown, not known-worse. `--loss-mask legal` (plain masked CE over all legal hexes) is the ablation.
- **Label**: `--label-rule best_cand` (default) is the candidate oracle-drive actually played: the argmax of the *initial* rollout values, ties → earlier candidate. Only ~15% of those labels survive rescoring (the rest are the best-of-k winner's curse plus index-rule ties), so `--label-rule confirmed` keeps the oracle's hex only where rescored best − rescored agent ≥ `--label-threshold` (default 0.1, about one rollout SE) and labels the agent's own hex everywhere else; rows without rescored values are never confirmed. On the desert-9201 data the confirmed share and its estimated precision (1 − count below −t / count above t) are 15% / 0.44 at 0.1, 6% / 0.63 at 0.2 and 2% / 0.94 at 0.3, so the threshold trades label volume for label purity. Do not use the rescored values as an argmax label: only the best and agent candidates are rescored, so a "rescored where present" rule demotes the best below still-optimistic runners-up on ~65% of decisions (`--label-rule mixed` exists to measure that). `train_bc.py` prints a label audit (override / confirmed counts per split) and stores it in the checkpoint's `bc.label_audit`.
- **Parameters**: `--train dest` (encoder + dest head, default) or `--train head` (the 33-parameter 1×1 conv only). Facing/mode/target heads and the critic stay frozen; `--train-facing` (default on for `--init fresh`, whose random facing head would otherwise be incoherent) adds a facing CE at the target hex. The critic is left stale on purpose — greedy eval never reads it; resume PPO from the clone if it needs re-fitting.
- **Split**: by game (`--holdout-frac`, `--split-seed`), keyed on the live game seed so a game recorded in two oracle runs never straddles the split. `--max-train-games N` subsamples the training games for a learning curve.
- **Metrics** (`bc/` in TensorBoard, `bc_val_*` in `run.json`): `ce`; `top1_cand` (argmax over candidates equals the label); `top1_legal` (argmax over all legal hexes equals the label — what greedy eval plays); `agree_agent` (argmax equals the original agent's hex; 1.0 at epoch 0 for a fine-tune); `regret_proxy` (best initial value − initial value at the clone's argmax hex). Labels are noisy (values are quantised to 1/32 and about half the decisions tie at the maximum), so agreement is a training diagnostic only — judge clones on greedy eval win rate against the source checkpoint's baseline and oracle-drive numbers.
- **Outputs**: `runs/<exp>__<seed>__<ts>/` with `config.yaml`, `run.json`, TensorBoard events and `checkpoints/latest.pt` (best epoch by held-out CE, `--patience` early stopping) in the `train_ppo.py` layout plus a `bc` provenance block, so `eval.py`, `search_oracle.py` (expert iteration: `--checkpoint <clone> --drive agent --save-obs`) and `experiments.py` all accept it.

## Run Directory Structure

**Checkpoint retention:** `train_ppo.py` writes `checkpoints/step_<global_step>.pt` every `save_interval` updates plus `checkpoints/latest.pt`, and a final one at the last update when it is not a boundary (since 2026-11-09; runs finished before that were last saved at the previous boundary, e.g. update 600 of 616). With `MEGAMEK_KEEP_CHECKPOINTS=N` in the environment (unset/0 = keep all, the workstation default; `compose.yaml` sets 5 for the box) it prunes after every save to the newest step file plus milestones spread over the run — files whose step is a multiple of a power-of-two stride, between N/2 and N of them (`megamek_gym/checkpoints.py`). `latest.pt` is never pruned. The resolved value is recorded under `resources.keep_checkpoints` in `run.json`.

**Pulling results from a remote box:** `poetry run python sync_runs.py pull box:megamek-gym/runs` rsyncs only what the local tooling reads (`run.json`, `config.yaml`, TensorBoard events, `checkpoints/latest.pt`, `evals/`, `oracle/*.json`, queue dirs and the inbox daemon state) into the local `runs/`, never deleting anything local; `--only 'exp__*'` restricts to named runs, `--all-checkpoints` also pulls `step_*.pt`, `--dry-run` lists. After a pull, `experiments.py`, `tb_summary.py` and `eval.py --checkpoint .../latest.pt` work on the local copy unchanged (`infer_status` uses heartbeat age, not pid liveness, for records from another host).

```
runs/{exp_name}__{seed}__{timestamp}/
├── run.json                        # Experiment record (status, git, metrics — see Experiment Tracking)
├── config.yaml                     # Fully-resolved config snapshot
├── events.out.tfevents.*           # TensorBoard logs
├── evals/
│   └── eval_{timestamp}.json       # Persisted eval.py results
└── checkpoints/
    ├── step_NNNNN.pt               # Periodic checkpoints
    └── latest.pt                   # Most recent checkpoint
```

## Experiment Tracking

Every training run writes `runs/<run>/run.json` — a machine-readable record created at launch and updated atomically at each checkpoint (which doubles as a liveness heartbeat). It captures the setup (fully-resolved config pointer, CLI overrides, command line, git commit+dirty state of **both** this repo and `../megamek`), progress (global step, last checkpoint), results (games, win rate, rolling win %, SPS, duration), and lifecycle status:

- `running` → `completed` (finished), `aborted` (Ctrl+C/SIGTERM), or `crashed` (exception; traceback tail stored in `error`)
- A hard kill (`kill -9`, OOM, power loss) leaves the record `running`; `experiments.py` displays it as `crashed?` when the recorded process is dead, and `list --fix-status` persists that inference.

`eval.py --seed N` seeds the env's episode stream (deployment, initiative, dice) as well as torch/numpy, so `--deterministic` evals with the same seed replay identical episodes and two checkpoints can be compared on the same games (added 2026-10-22; records before that date were unseeded — the sim env's RNGs came from OS entropy — so any two of them are independent draws with SE ≈ 2.5 points at 300 episodes). Pairing helps less than it sounds: trajectories diverge at the first decision and outcomes agree on only ~60% of episodes, so budget ≥ 1,000 episodes per checkpoint (SE ≈ 1.4) to resolve differences under ~5 points. `eval.py` appends its results to `runs/<run>/evals/eval_<timestamp>.json` (resolved from the checkpoint path; `--label "text"` tags the record, `--no-save` skips persistence).

**`experiments.py`** is the query CLI — instant, reads only the JSON records (use `tb_summary.py` for time-series analysis):

```bash
poetry run python experiments.py                        # list all runs (newest first)
poetry run python experiments.py list --exp cnn-1v2 --status completed --sort win_rate
poetry run python experiments.py show <run>             # full record + key config + evals
poetry run python experiments.py compare --last 5       # shared setup + config diff + results, latest 5 runs
poetry run python experiments.py compare 'cnn-1v2*' --tb   # add tb_summary's TensorBoard comparison
poetry run python experiments.py md --last 3 --eval     # paste-ready markdown table for the experiment log
poetry run python experiments.py note <run> "diverged after 2M steps"
poetry run python experiments.py tag <run> +good --rm stale
poetry run python experiments.py status                 # live queues/lanes/runs with pct, ETA, stall flag
poetry run python experiments.py stop <run|queue_dir|inbox> [--drain|--force]
poetry run python experiments.py wait [targets...] [--timeout S] [--report S]
```

Run names/globs/prefixes all resolve (`cnn-1v2-firing`, `'cnn-1v2*'`, a full `runs/...` path).

**Backfill** (one-time, already run): `experiments.py backfill` generates records for pre-tracking run dirs from `config.yaml` + `checkpoints/latest.pt` + `queue_state.yaml` (marked `"backfilled": true`; no git info available). Idempotent — it skips dirs that already have `run.json` unless `--force`.

### Curated experiment log — `docs/experiments/`

`runs/` is gitignored, so the checked-in log under `docs/experiments/` is the *durable* record of what was tried and learned. Workflow:

1. Copy `docs/experiments/TEMPLATE.md` to `docs/experiments/YYYY-MM-DD-<slug>.md` and fill in the **Hypothesis** before launching.
2. Run the training (or queue).
3. Generate the results table with `poetry run python experiments.py md 'runs/<glob>' --eval` and paste it into the **Runs** section.
   Run `eval.py --deterministic` on each final checkpoint first so the table carries a greedy column: the training `rolling_win_pct` is measured under the sampled policy, so arms that end at different entropies (e.g. the gamma sweep, 1.8 vs 3.1 nats) are not comparable on it — greedy eval is the fair comparison whenever entropy trajectories diverge.
4. Write **Results**, **Conclusion**, and **Next steps**; add a row to the index in `docs/experiments/README.md` and update the idea's row in `docs/experiments/BACKLOG.md` (proposed → confirmed/rejected).

## Key Hyperparameters

- `--ent-coef` (default 0.01) -- entropy bonus; increase if agent converges to a bad policy too quickly
- `--num-envs` (default 4) -- more envs = more data per update, but more JVM processes
- `--num-steps` (default 128) -- rollout length; longer = better advantage estimates but more memory
- `--learning-rate` (default 3e-4) -- with `--anneal-lr` enabled by default
- `aux_enemy_coef` (config only, default 0) -- weight of the auxiliary enemy-position loss (`agent.EnemyHexHead`, sim + CNN + 1v1): the encoder is also trained to predict which hex the enemy occupies at the firing phase given the chosen destination, from what actually happened. Watch `losses/aux_loss` against `losses/aux_uniform_nll` and `debug/grad_norm_aux` against the policy/value norms (a large coefficient eats the 0.5 grad clip like `vf_coef: 1.0` did). See `docs/observations-and-rewards.md`.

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

**Reward decomposition:** The sim env reports per-component episodic return sums in `info["reward_components"]` (weighted, keyed by reward class name; they sum to the episodic return). At each episode end the trainer logs them to TensorBoard under `reward/<Component>` plus `reward/shaping_total` (return minus the WinLoss term) and `reward/win_loss_share` (rolling 50-episode `|WinLoss| / Σ|component|`, i.e. how much of the return magnitude is the terminal outcome vs. shaping). View with `tb_summary.py <run> -g reward`. Use this to check that the training objective is actually dominated by win/loss before reading a win-rate plateau as a ceiling. With `shaping_anneal_start < 1`, the trainer also logs `charts/shaping_scale` (the multiplier currently applied to every non-WinLoss weight) and the `reward/` components reflect the scaled weights — see [observations-and-rewards.md](observations-and-rewards.md#shaping-anneal-shaping_anneal_start-config).

**System telemetry:** Each update logs resource usage to TensorBoard under `sys/`: process-tree CPU (`sys/tree_cpu_cores` — main process + env workers + JVMs), tree RSS, system-wide CPU %, available RAM, swap, and VRAM used/reserved. Use these to tune `num_envs`: raise it while `sys/tree_cpu_cores` is well below `sys/cpu_cores_total` and RAM headroom remains. Warnings print when available RAM drops below 10%, swap grows >100 MB, or VRAM exceeds 90% — reduce `num_envs` when they fire. `sys/gpu_util_pct` additionally requires `nvidia-ml-py` (optional). Implemented in `megamek_gym/telemetry.py`.

## Throughput Calibration

`tune_envs.py` finds the best `num_envs` for this machine by running short **real** `train_ppo.py` sessions at each candidate count and measuring steady-state SPS (first update discarded as warmup; `tools/bench/bench_sim.py`'s random-action SPS overestimates real training by 3-4×, so don't tune from it):

```bash
# Default candidates derived from core count, config's num_steps
poetry run python tune_envs.py --config configs/default.yaml

# Faster sweep: shorter rollouts (same per-step cost), explicit candidates
poetry run python tune_envs.py --config configs/default.yaml --env-counts 8,12,16,20 --updates 3 --num-steps 128
```

Prints a table (SPS, CPU cores used, RSS, RAM headroom per candidate), saves a JSON report to `runs/calibration/`, and recommends the smallest candidate within `--tolerance` (default 5%) of the best SPS — candidates that triggered resource warnings (low RAM/swap/VRAM, via the `sys/` telemetry) are excluded. Calibration run dirs are deleted afterward (`--keep-runs` to inspect them). The tool never modifies configs; apply the recommendation by setting `num_envs` in your config YAML. Note that `num_envs` also changes the PPO batch size (`num_envs × num_steps`), so a throughput-motivated change is still a hyperparameter change. Re-run after hardware changes or major sim perf changes.

`tune_lanes.py` sizes the *machine* rather than one lane: how many concurrent `train_queue.py` lanes, each with how many torch threads, give the highest **aggregate** SPS. Each arm of a `LANESxTHREADS` grid runs K identical short real training runs through `train_queue.py --parallel K` (so the thread cap, launch stagger and logs are exactly production's), sums the lanes' steady-state SPS from their logs, and samples system CPU meanwhile. Arms run back to back, so use an otherwise idle machine. The derived thread cap is `auto`:

```bash
poetry run python tune_lanes.py --config configs/default.yaml --grid 2x4,2x8,3x2,3xauto
# On the box, inside the container, while the inbox daemon is idle:
docker compose run --rm -d queue python tune_lanes.py --config configs/reply_desert_on_s1.yaml --grid 4x4,4x2,6x2,6x4,8x2,8x4
```

Prints a table (aggregate SPS, per-lane SPS range, cores and RSS per lane, system CPU %) and writes `runs/calibration/lanes_<ts>.json` (updated after every arm, so a sweep can be read while it runs). Apply the result as `--parallel K` (`LANES` in the box's `.env`) and, when the best thread count differs from the derived cap, `MEGAMEK_TORCH_THREADS=T` in the environment the queue runner starts with (compose.yaml or the shell). Each lane's `run.json` records the thread count it ran with; the tool fails an arm whose lanes did not get the requested cap. Note that the lanes of an arm finish within seconds of each other, so per-lane SPS is measured under full contention except for the last update or two.

**Thread caps:** `train_ppo.py` sets `OMP_NUM_THREADS=1` (and MKL/OpenBLAS/numexpr equivalents) before importing numpy/torch; forked env workers inherit the cap, preventing `num_envs × n_cores` BLAS thread oversubscription during rollouts. The main process gets 2 torch intra-op threads on GPU and half the logical CPUs for solo CPU-only training. `train_queue.py` divides that CPU budget among its lanes by setting `MEGAMEK_TORCH_THREADS` per lane (16 CPUs / 2 lanes -> 4; 32 / 4 -> 4; 96 / 8 -> 6; `megamek_gym/resources.py`), unless the variable is already set in the environment (compose.yaml, shell), in which case that value is used as-is, on GPU too. The resolved value is recorded under `resources` in `run.json`. Measured 2026-10-24 (two concurrent CPU-only 38-env lanes, 16 threads): 463/501 SPS per lane at 4 threads vs 360/368 at 8. Pre-set the BLAS env vars yourself to override the worker caps. `eval.py` (one env, batch-1 forwards) caps BLAS / OpenMP the same way and runs torch on **one** thread (`resources.eval_torch_threads`, override `MEGAMEK_EVAL_THREADS`; it ignores `MEGAMEK_TORCH_THREADS`, the training lanes' update budget). Before 2026-11-26 it ran torch's default pool (one thread per physical core), whose threads spin between forwards: four eval lanes at 16 threads each on the 16-thread workstation took 97 s for what one thread does in 4 s, with identical episodes, and eight such lanes put the box at load ~126 on 32 threads (`docs/experiments/2026-11-26-training-efficiency.md`).

**Garbage collector:** a sim process (each training env worker, `eval.py`) tunes CPython's cyclic GC once its first game is over (`resources.tune_gc`): `gc.freeze()` moves the ~175,000 long-lived container objects (line-of-sight table, board tables) to the permanent generation, and the young-generation threshold goes from 700 to 10,000 allocations. The sim makes thousands of short-lived tuples and dicts per step and no reference cycles, so the collector found nothing and cost 9–19 % of a step's CPU (2.4 of 15.5 ms on Locust Grasslands in full collections alone). Measured 2026-11-29 on the workstation, same seeded games, arms interleaved, ms per step: Locust Grasslands 13.1 → 10.7, Locust Woodland 14.7 → 12.2, Jenner Desert 11.8 → 10.1, Jenner Woodland 14.6 → 12.9, Trebuchet Woodland 6.3 → 5.8, UrbanMech Desert 2.42 → 2.38; resident memory over 20,000 steps +3.0 MB (Locust; +2.5 MB untuned), flat after the first 6,000. No result changes (reference counting frees everything as before; game hashes identical with it on). `MEGAMEK_GC_TUNING=0` switches it off; `run.json` records `resources.gc_tuning` (`docs/experiments/2026-11-29-compiled-selection-and-jumps.md`).

**Update chunk:** the PPO update runs each minibatch through the network `update_chunk` samples at a time and accumulates the gradients before the single optimizer step (`train_ppo.ppo_minibatch_backward`). Every loss term is a per-sample sum divided by the whole minibatch size, so the gradient is that of the minibatch-mean loss whatever the chunk size (`tests/test_update_chunk.py` asserts it against the unchunked formulation, auxiliary head included); only the memory in use changes. A whole 1216-sample minibatch keeps ~250 MB of activations live, which makes the CPU update memory-bandwidth-bound: it stops scaling beyond ~4 threads and slows 5–6× when several lanes update at once (the box logged 25–34 s updates against 5.3 s solo). Default 64 on CPU, whole minibatch on GPU; `MEGAMEK_UPDATE_CHUNK=N` overrides (`0` = whole minibatch; `megamek_gym/resources.py`), and the value in effect is printed in the run banner and recorded under `resources` in `run.json`. Measured 2026-11-24 on the workstation, CPU, 2 threads, 38 envs, Trebuchet Woodland: update 5.3 s → 3.1 s (auxiliary-head recipe 6.7 s → 3.9 s). Float summation order differs from the unchunked update, so a run does not reproduce a pre-chunking run seed for seed.

**Dependencies:** `torch`, `tensorboard` (added to pyproject.toml alongside gymnasium/numpy/pyyaml)

## Training Queue

Queue multiple training runs (e.g., overnight hyperparameter sweeps). Each run is a subprocess with full process isolation -- crashes in one run don't affect the queue.

```bash
# Run a queue (sequential)
poetry run python train_queue.py sweep.yaml

# Parallel lanes: up to 2 runs execute concurrently
poetry run python train_queue.py sweep.yaml --parallel 2

# Plain training configs (one run each) and queue files can be mixed
poetry run python train_queue.py configs/a.yaml configs/b.yaml sweep.yaml --parallel 2

# Background + monitoring: see "Launching and monitoring runs (detached)" above
poetry run python train_queue.py sweep.yaml --parallel 2 --detach

# Preview commands without running
poetry run python train_queue.py sweep.yaml --dry-run

# Resume an interrupted queue
poetry run python train_queue.py --resume runs/queue__*/queue_state.yaml
```

The resolved run list is always written to `runs/queue__<ts>/queue.yaml` (that copy is what `--resume` reads), so a queue assembled from loose configs resumes like any other.

**Parallel lanes (`--parallel K`):** keeps up to K training subprocesses alive, launching the next queued run whenever a lane frees up. One training run only occupies a fraction of the machine (see Throughput Calibration above), so 2-3 lanes scale *sweep* throughput near-linearly — individual runs don't get faster. `--parallel` is a machine-specific knob and deliberately CLI-only (not a config or queue-YAML field); the chosen K is stored in `queue_state.yaml` and reused on `--resume` unless `--parallel` is passed again. With K>1 each run's output is redirected to `runs/queue__*/logs/{index}_{name}.log` (recorded as `log_file` in the state entry) and the queue console shows lifecycle lines plus a per-lane progress heartbeat every 30s (`--status-interval N` to change, `0` to disable) — the latest `[update N/M | % | ETA] SPS=X` line tailed from each lane's log. For full detail on a lane, `tail -f` its log (the queue prints the exact command at launch). Watch the `sys/` telemetry (RAM especially) when choosing K. Java-backend configs in a parallel queue must have pairwise disjoint port ranges `[rl_port, rl_port + num_envs)` — the queue validates this at launch and refuses overlaps rather than injecting port overrides (config YAML stays the source of truth); sim-backend configs need nothing.

**Queue YAML format** -- each run references a complete config file (the config is the source of truth):
```yaml
runs:
  - name: "lr-high"              # optional display label
    config: configs/lr_high.yaml
    evals: {seeds: [1, 2]}       # optional: eval.py on the finished run, one entry per seed
  - name: "lr-low"
    config: configs/lr_low.yaml
  - config: configs/ent_sweep.yaml   # name defaults to config stem
```

Put the longest runs first. Lanes launch in list order, so with runs of unequal length a longest-first queue keeps every lane busy to the end, while a short-first one leaves lanes idle during the last long run (the 2026-11-08 reply queue listed its 3 h off arms before its 5–6 h on arms and ran its last two hours on two of four lanes).

**Job kinds (`kind:`)** -- entries default to `kind: train`. `kind: eval` and `kind: oracle` run `eval.py` / `search_oracle.py` on a `checkpoint:` instead, so evaluations and oracle probes queue like training runs (and fill lanes on the remote box). `args:` is a mapping of flag -> value (`num_episodes: 200` -> `--num-episodes 200`; `true` -> bare flag, `false`/`null` -> omitted; underscores become dashes), `extra_args:` is a list passed through verbatim, `config:` is optional. Eval entries default to `--num-episodes 1000 --deterministic` (the project's paired-comparison standard; override by setting the keys). Results land where the scripts always put them: `runs/<run>/evals/` and `runs/<run>/oracle/` of the checkpoint's run; the queue entry records `kind`, `checkpoint` and that run dir. Failed eval/oracle entries are retried from scratch on `--resume` (no checkpoint resume). Names default to `eval-<run>` / `oracle-<run>`.
```yaml
runs:
  - kind: eval
    checkpoint: runs/exp__1__20261101_120000/checkpoints/latest.pt
    args: {seed: 1, label: "post-training"}            # + the defaults above
  - kind: oracle
    checkpoint: runs/exp__1__20261101_120000/checkpoints/latest.pt
    args: {workers: 8, num_games: 40, rescore_rollouts: 128}
    extra_args: ["--save-obs"]
```

**Dependent entries (`evals:` / `after:`)** -- the evals and probes of a run that is *in the same queue* do not need a checkpoint path, because none exists yet. A training entry can carry `evals:`, either a mapping `{seeds: [1, 2], <flag>: <value>, ...}` (one eval per seed, the other keys shared) or a list of flag mappings (one eval each); it expands into `kind: eval` entries named `eval-<run>-s<seed>` placed *right after the parent*. Equivalently, any `kind: eval` / `kind: oracle` entry may say `after: <training entry name>` instead of `checkpoint:` (named `eval-<parent>[-s<seed>]` by default). A dependent launches as soon as its parent entry succeeds, into whatever lane is free, with `checkpoint:` resolved to the parent's `checkpoints/latest.pt` -- and because it sits right behind its parent in the list it takes precedence over training entries further down, so a finished run's evals never wait behind the rest of the sweep. If the parent fails, has no run record, or leaves no `latest.pt`, the dependents are recorded as `failed` with a `skipped: <reason>` and are retried together with the parent on `--resume`. `after:` must name exactly one training entry of the same queue; `evals:` on a non-training entry is rejected, and so is `after:` on a training entry without `checkpoint_field:` (below). Resolved commands are visible with `--dry-run` (`--checkpoint <parent>/checkpoints/latest.pt` until the parent has run).
```yaml
runs:
  - name: reply-desert-on-s1
    config: configs/reply_desert_on_s1.yaml
    evals: {seeds: [1, 2], label: "princess-reply on arm, final"}   # eval-reply-desert-on-s1-s1, -s2
  - kind: oracle
    after: reply-desert-on-s1                                       # oracle-reply-desert-on-s1
    args: {workers: 8, num_games: 40}
```

**Chained training entries (`after:` + `checkpoint_field:`)** -- a training entry can wait for another training entry of the same queue and read its checkpoint through a config key: `after: <training entry name>` together with `checkpoint_field: <MegaMekConfig field>` (both or neither; the field must exist in `MegaMekConfig`), e.g. a predicted-reply run on the predictor run's checkpoint (`predicted_reply_channels`). The entry is not ready until the parent succeeds (the scheduler launches the first *ready* entry, so the rest of the queue goes ahead meanwhile). At launch the runner copies the parent's `checkpoints/latest.pt` to `<queue_dir>/checkpoints/<NN>_<parent>.pt` (temp file + rename, so the copy is whole or absent; `<NN>` is the child's index, one copy per child) -- an immutable copy, because `latest.pt` changes if the parent is ever resumed -- then writes `<queue_dir>/configs/<NN>_<name>.yaml`, a copy of the entry's config with that key set to the checkpoint copy (and `<key>_sha256` set to the copy's sha256 when `MegaMekConfig` has that field: `predicted_reply_channels_sha256`, which the predictor checks at every load -- training envs and every later eval -- and refuses a mismatch), with a header comment naming the source config, the parent's `latest.pt` and the sha256, and runs `train_ppo.py --config` on it; the run dir's `config.yaml` then names the copy. The config YAML stays the source of truth (no CLI override): the source config's value for the key is replaced, so give it a placeholder; the copy is the record of what ran. Provenance: the queue state entry carries `after`, `checkpoint_field`, `launch_config`, `parent_run_dir`, `parent_checkpoint` (the copy), `parent_checkpoint_source` (the parent's `latest.pt`) and `parent_checkpoint_sha256`, paths relative to the repo root (also after a `--resume` with an absolute state path), and the run's `run.json` the same under `queue.after` (`experiments.py show` prints it). `sync_runs.py` pulls `queue__*/configs/*.yaml` and `queue__*/checkpoints/*.pt`, so the records resolve on the workstation. A failed parent skips the child and the child's own dependents exactly as for eval dependents (`skipped: parent <name> failed`, retried with the parent on `--resume`). A retried child (resumed from its own `latest.pt`, or from scratch) gets a new config copy `<NN>_<name>_a<N>.yaml` -- the earlier attempt's copy is left as it was -- and reuses the earlier attempt's checkpoint copy when it is still intact (its sha256 matches), so it keeps the predictor it started with; otherwise it copies the parent again to `<NN>_<parent>_a<N>.pt`. If the runner died while the parent's trainer was still running (a live pid on this host, not relaunched), the child and the parent's eval dependents wait for that trainer to exit and read the outcome from its `run.json` (`completed` = success). Chains may be several levels deep; a cycle is rejected. `--dry-run` prints, under the child's command, `after <parent>: trains from a copy of <config> with <field>: a copy of <parent>/checkpoints/latest.pt`.
```yaml
runs:
  - name: pr-auxc05                                   # the predictor run
    config: configs/pred_reply_pr1201/auxc05.yaml
  - name: pr-pred-s1                                  # waits for it, reads its latest.pt
    config: configs/pred_reply_pr1201/pred_s1.yaml
    after: pr-auxc05
    checkpoint_field: predicted_reply_channels
    evals: {seeds: [1, 2]}
```

**Error recovery:** If a run fails (nonzero exit), the queue logs the failure and continues to the next run. A summary table at the end shows which succeeded/failed.

**Interrupt handling (three-stage):** Training subprocesses run in their own sessions, so Ctrl+C reaches only the queue. First Ctrl+C drains: no new runs launch, in-flight runs continue to completion. Second Ctrl+C aborts in-flight runs gracefully (SIGINT — `train_ppo.py` finalizes `run.json` as `aborted`). Third Ctrl+C force-kills them.

**State persistence & resume:** `runs/queue__{timestamp}/queue_state.yaml` is written at launch (runner `pid`, `hostname`, `parallel`, `status: running`), after every lane change (`lanes`: in-flight name/pid/log, `completed`: finished entries) and on exit (`status: finished`, `ended_at`); `experiments.py status/stop/wait` read it. `--resume` picks up where an interrupted queue left off — index-based (out-of-order completions from parallel lanes resume correctly): successful entries are never rerun, never-started entries launch fresh, and failed/aborted entries are retried. A retried run whose run dir has a `checkpoints/latest.pt` (written periodically and on graceful abort) is relaunched with `train_ppo.py --resume` so training continues from that checkpoint in the original run dir (the state entry records `resumed_from`); one without a checkpoint restarts from scratch. The retried outcome replaces the old failed entry in `queue_state.yaml`. `--dry-run` on a resume labels each entry DONE / RESUME / RETRY / PENDING.
