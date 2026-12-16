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

## Workstation jobs

Several agents share the workstation, so every heavy command runs as a *job* (`megamek_gym/workstation.py`; plan and measurements: `docs/workstation-resource-plan.md`). A job waits until the memory caps of the running jobs plus its own fit the budget (RAM − 6 GB), then runs in its own systemd user scope with that cap, no swap and whole-group kill: a job that outgrows its cap is killed alone, and says so.

Nothing needs to be typed for the usual entry points. They make themselves jobs: any `pytest` session (cap by `-n`: 9 GB at the default `-n 6`, measured peak 7.0 GB; a JVM suite 8 GB), `eval.py` (2 GB on the sim, 4 GB on the Java backend), `search_oracle.py`, `outcome_parity.py`, `game_hash.py`, `java_corpus.py`, `path_legality.py` and the rollout tools in `tools/analysis/` (by their worker count). `train_queue.py` is not a job itself: each training lane is one (8 GB, `MEGAMEK_WS_MEM` per training lane; eval / oracle lanes size themselves), admitted when it starts and out of the budget when it ends, so `--detach` returns at once and an idle inbox daemon holds nothing; one lane's overrun kills that lane only. Processes started inside a job belong to it and never become jobs of their own, also when started with the `MEGAMEK_*` variables removed (the scope, not the environment, decides: `workstation.inside_job`). `--help`, `--version`, `--dry-run` and `report` / `status` / `list` / `show` subcommands are never jobs.

```bash
export MEGAMEK_WS_LABEL=t235                      # who you are: a task id, once per shell
poetry run python ws.py status                    # jobs (memory now / peak / cap, JVMs, ports), queue, JVM slots, bypasses
poetry run python ws.py stop t235                 # stop the jobs with this label, nothing else
poetry run python ws.py run --mem 6G -- ./my_search.sh     # anything else heavy (an ad-hoc script)
MEGAMEK_WS_MEM=12G poetry run pytest -m validation --megamek-dir ../megamek   # a larger cap for one run
```

- **Waiting.** A job that does not fit says at once, then every 30 s, why it waits, who holds the budget and who else waits. It starts when it fits beside the running jobs, unless an older waiting job fits too (that one goes first) or an older one with the default bound has waited 3 minutes (that one holds the room until it starts or gives up, at most 10 minutes): small jobs pass a large one that cannot start, but not for ever. A training lane (4 h bound) never holds the room: it starts when room is free. After `MEGAMEK_WS_ADMIT_WAIT` seconds (default 600; `ws.py run --wait`) it gives up: nothing ran, exit 75, the message names the holders. A training queue's lanes wait up to 4 h; a lane that gives up fails its run, which `--resume` retries.
- **Killed for memory.** The message names the cap and the peak; rerun with fewer workers or a larger `MEGAMEK_WS_MEM`. Only that job died.
- **JVMs.** At most 12 run on the machine at once (`JavaProcess.start()` and `path_legality.py run` take a slot; the 13th waits and says who holds them). After `MEGAMEK_WS_JVM_WAIT` (15 min) a JVM starts without a slot, with a warning banner; `ws.py status` lists every JVM without a slot.
- **Ports.** A JVM suite without `--port` leases a free block of 200 ports for the session; a block stays busy while any JVM of a killed run is still alive, so a rerun never collides with a leftover. Do not pass `--port` unless a test needs a specific one.
- **Signals.** The job runs in its own process group, the terminal's foreground when started from one: Ctrl-C (and a signal to the wrapper or its group) reaches the command once; Ctrl-Z stops it and the wrapper together.
- **Stopping.** `ws.py stop <label>`, or `kill` with PIDs you started. Never `pkill -f` / `killall`, nor `pgrep -f … | xargs kill` / `kill $(pgrep -f …)`: they match other agents' processes. `tools/hooks/deny_unscoped_kill.py` is a Claude Code `PreToolUse` hook that refuses them (its docstring has the settings entry). It reads the line as the shell does (quotes, comments, `$(…)`, wrappers such as `sudo -u root` / `watch`, `bash -c` strings, here-documents) and blocks a line it cannot parse if a kill word is anywhere in it; it does not see a kill inside another interpreter's string (`python -c 'os.system(…)'`) or on another machine (`ssh`).
- **Switches.** `MEGAMEK_WS=off` turns all of it off for a command; it is off by itself in CI and in a container. Where systemd user scopes do not work, jobs run unconfined after a bounded wait for free memory, with a warning; where systemd refuses one job's scope, that job runs unconfined with a warning, still counted against the budget. `MEGAMEK_WS_BUDGET_GB`, `MEGAMEK_WS_ADMIT_WAIT`, `MEGAMEK_WS_MIN_AVAIL` (MemAvailable floor, 3 GB; the tests set 0), `MEGAMEK_WS_JVM_SLOTS` and `MEGAMEK_WS_JVM_WAIT` tune the limits.
- **In a worktree** run the worktree's own `ws.py` (or the main checkout's: the registry is machine-wide either way).

## Behavior cloning from the search oracle (removed)

The behaviour-cloning tooling (`train_bc.py`, `megamek_gym/bc.py`, `oracle_replay.py`, `search_oracle.py --save-obs`) was removed on 2026-12-06 (user decision, `docs/architecture-trim-assessment.md` batch 8): BC was rejected in [2026-09-05-behavior-clone-oracle.md](experiments/2026-09-05-behavior-clone-oracle.md), whose commands need a commit before the removal. The search oracle itself (`search_oracle.py`, `megamek_gym/oracle.py`) stays; BC checkpoints under `runs/bc-*` still load in `eval.py` and `search_oracle.py`.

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

**Scalar summary (since 2026-12-07):** the per-update heartbeat also writes `scalar_summary` — `{"window": 20, "scalars": {tag: {"mean", "last", "n", "last_update"}}}`, the mean of the last 20 logged values of each per-update scalar close-outs quote (`run_records.SUMMARY_SCALARS`: `losses/aux_acc`, `losses/aux_loss`, `losses/aux_uniform_nll`, `charts/aux_valid_frac`, `charts/pred_reply_acc` when the run has those heads, and entropy, approx KL, clipfrac, explained variance, value / policy loss, reward / value / return means) — so a finished run's "final `aux_acc` (last 20 updates)" is read from `run.json` (`experiments.py show` prints it) instead of the TensorBoard event files (~190 MB per long run, minutes per run through `EventAccumulator`). Non-finite values are skipped; `n` < 20 means fewer values (a short run, or a resumed one: the window restarts with each session). Read-only bookkeeping: weights and logged scalars are bit-identical with and without it. Runs before that date have no `scalar_summary`.

**Loss scalars per update (since commit `5893bcd`, 2026-12-09):** `losses/policy_loss`, `losses/value_loss`, `losses/entropy` and `losses/approx_kl` (and the `pg= vf= ent= kl=` fields of the console line) are the means over every minibatch of the update, as `losses/clipfrac` and the `debug/grad_norm_*` scalars already were; before that commit they were the last minibatch's values, so curves (and `scalar_summary` means) of these four across that commit are not comparable. Logging only: the `target_kl` early stop still reads the last minibatch's `approx_kl` (CleanRL's rule). `debug/grad_norm_policy` is the norm over every parameter outside the critic and the auxiliary head, so it includes the shared encoder's gradient from the value and auxiliary losses, not the policy loss's alone (`train_ppo.py`, the `policy_grads` split).

`eval.py --seed N` seeds the env (deployment, initiative, dice) as well as torch/numpy, so `--deterministic` evals with the same seed replay identical episodes and two checkpoints can be compared on the same games (added 2026-10-22). **Seeding scheme (`--seeding`, recorded as the eval record's `seeding`; T-198):** `episode-streams`, the default since 2026-12-15, gives episode *k* its own env seed `(N − 1) × 1,000,000 + k` (and reseeds torch / numpy / `random` with it), from which the env derives independent dice, deployment and pred-correct streams (`MegaMekSimEnv.seed_streams`, training's scheme), so one game that plays out differently — the box image and the workstation resolve a greedy near-tie apart at episode 338 of 1,000 (`docs/experiments/2026-12-14-treb-desert-nc-spread.md`) — changes that game only. Not `env.reset(seed=k)`: that seeds the dice and the deployment stream with the same seed, so the start hex and the round-1 initiative dice read the same Mersenne Twister words (T-237); the first per-episode scheme (6f672b8, recorded as `episode`, no record outside tests) did that, and so do the analysis tools' seeded games (`loss_anatomy.py` / `weapon_loss.py`), which are therefore not the eval's games; `stream` (every record before 2026-12-15, and a record without the field) seeds the first reset only and continues that stream, so a changed game shifts every later one. The policy runs on the CPU unless `--cuda` is given (default off since 2026-12-15; the record's `device` names it): the 2026-12-14 workstation record that left the box's at episode 338 had run on CUDA, where two destination near-ties resolved the other way (CPU logit gaps 4e-4 at episode 296, 2.3e-5 at the last decision of episode 337, which moved the stream); on the CPU the workstation reproduces the box record through episode 340 (also with 8 torch threads, AVX2 kernels or another PYTHONHASHSEED). Both draw starts and dice independently of each other (training's distribution), apart from the first game of a `stream` eval (seeded with `reset(seed)`, T-237), but not the same games: `survey_table.py` and `transfer_table.py` mark a cell whose evals are all `episode-streams` °, mixed (or of the coupled scheme) ¶; `pred_ablate.py same --run-evals` matches stored evals on the scheme; `experiments.py show` labels each eval `/ep`, `/ep-coupled` or `/stream` and `compare` / `md --eval` print a note when the latest evals compared mix the schemes. Records before 2026-10-22 were unseeded (the sim env's RNGs came from OS entropy), so any two of them are independent draws with SE ≈ 2.5 points at 300 episodes. Pairing helps less than it sounds: trajectories diverge at the first decision and outcomes agree on only ~60% of episodes, so budget ≥ 1,000 episodes per checkpoint (SE ≈ 1.4) to resolve differences under ~5 points. Training is seeded the same way since 2026-12-06 (branch `fix-batch-1206`): the config's `seed` seeds torch / numpy / `random` in the trainer and every RNG each sim env worker owns — the game's dice (which also key Princess's tie-break order and the `opponent_move_epsilon` picks), the deployment / side-swap stream and the `predicted_reply_correct_prob` stream — from `train_ppo.env_stream_seed(seed, env index, first update)` (`MegaMekSimEnv.seed_streams`), so two runs of one config on one tree train identical weights (`tests/test_train_seeding.py`). Runs before that date drew their env streams from OS entropy: their games cannot be replayed, and a rerun of their config is a new sample, not a reproduction. A resumed run seeds its envs from the first update it plays, so it does not replay the fresh run's games, and its trainer RNGs the same way (`train_ppo.trainer_seed(seed, first update)`: the config seed itself for a fresh run, a hash of seed and first update on a resume), so its policy samples and minibatch order are new draws rather than the first segment's again (until 2026-12-06 the trainer reseeded with the config seed on every resume); it is a deterministic function of the checkpoint and config, but not the same as an uninterrupted run (no RNG state is checkpointed). The Java backend is not covered (its dice come from the JVM, `rng_seed`). `eval.py` appends its results to `runs/<run>/evals/eval_<timestamp>.json` (resolved from the checkpoint path; `--label "text"` tags the record, `--no-save` skips persistence, `--out FILE` writes the record to FILE instead). `--predictor PATH` (diagnostic) plays a predicted-reply checkpoint with another `EnemyHexHead` checkpoint in place of its own predictor; the record carries `predictor_override` (the predictor that ran, its sha256, the one it replaced) and tables of a run's own evals leave it out (docs/experiments/2026-12-07-pred-share.md).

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

1. Copy `docs/experiments/TEMPLATE.md` to `docs/experiments/YYYY-MM-DD-<slug>.md` and fill in the Bottom line's title, kind and question and the **Hypothesis** before launching.
2. Run the training (or queue).
3. Generate the results table with `poetry run python experiments.py md 'runs/<glob>' --eval` and paste it into the **Runs** section.
   Run `eval.py --deterministic` on each final checkpoint first so the table carries a greedy column: the training `rolling_win_pct` is measured under the sampled policy, so arms that end at different entropies (e.g. the gamma sweep, 1.8 vs 3.1 nats) are not comparable on it — greedy eval is the fair comparison whenever entropy trajectories diverge.
4. Write **Results**, **Conclusion**, and **Next steps**; write the answer line of the entry's **Bottom line** block (≤ 220 characters: what was found, the key number, the decision) and its verdict, then regenerate the index with `poetry run python tools/analysis/experiment_index.py build` (the table in `docs/experiments/README.md` is generated from the blocks, never edited by hand); **delete** the direction's line in `docs/experiments/DIRECTIONS.md` (the entry is now the record) and add follow-ups as new one-line directions there, each naming its cheapest next step; engineering follow-ups (bugs, validation gaps, tooling) go to `docs/TODO.md` as one line each; if the result changes what we believe, **edit the claim it changes** in `SUMMARY.md` in place (a rejected idea gets one row in its "Tried and rejected" table; nothing is appended; the file has a 300-line budget); update `docs/STATE.md` if the box, a held branch or an open user decision changed.

## Key Hyperparameters

- `--ent-coef` (default 0.01) -- entropy bonus; increase if agent converges to a bad policy too quickly
- `ent_coef_end` / `ent_anneal_start` (config only, default `null` / 0.0 = constant `ent_coef`) -- linear entropy-coefficient anneal from `ent_coef` to `ent_coef_end`, starting at that fraction of training (`train_ppo.ent_coef_at`; logged as `charts/ent_coef`). Opt-in experiment arm: [entry](experiments/2026-12-15-ent-coef-anneal.md).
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

**Line-of-sight table cache:** a sim process builds a board's pristine LOS table once (16x17: 2–5 s, 32x17 Grasslands: 25–45 s) and keeps it by board content, in memory and on disk (`megamek_gym/sim/los.py` `cached_table_arrays`, since 2026-12-15): the next process, env worker or lane on the same board and sim source reads it in milliseconds (Woodland env first reset 4.9 s → 0.01 s). `MEGAMEK_LOS_CACHE_DIR` sets the directory (default `$XDG_CACHE_HOME/megamek-gym/los`, else `~/.cache/megamek-gym/los`; in the box container `HOME=/tmp`, so `/tmp/.cache/megamek-gym/los`, shared by its lanes and lost with the container); `off` disables it; the test suite defaults it to `$TMPDIR/megamek-gym-los-test-<uid>` (`tests/conftest.py`). Boards under 144 hexes (12x12, ~1 s to build) are kept in memory only. Workers starting together on one board wait on a lock for the first one's build, for 300 s at most (then a worker builds for itself without writing); a read-only or missing directory only means building as before. The key covers the source of `los.py`, `board.py` and `elevation.py`, so an edit there rebuilds; a source version's directory is removed when another version creates its own and the old one was neither written nor read (a process's first read refreshes it) for a week. Values are bit-identical to the build (`tests/test_los_cache.py`); game hashes unchanged.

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
    extra_args: ["--no-facing-alts"]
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

## Multi-board training

**Multi-board training (`board_pool`)**: `board_pool: [boards]` (sim, training only) makes env *i* of the vector env play `board_pool[i % len]` for the whole run (`MegaMekConfig.board_for_env`, applied in `train_ppo.make_env`), so one policy trains on several boards in equal step shares; all pool boards must share `board`'s dimensions (one observation shape), and `board` stays what `eval.py` uses without `--config`. Per-board training curves land under `boards/<name>/` in TensorBoard. Opt-in. First result (`docs/experiments/2026-11-14-multi-board-training.md`): at 3M steps over the four 16×17 boards one policy recovers 42–49 % of the gap between the best single-board checkpoint and the per-board specialists (Trebuchet 68.5 / 68.7 vs 73.6, Locust 70.6 / 71.7 vs 80.5); at 6M the Locust matches its 3M specialists (79.8) and scores 82.8 on held-out Grasslands. Replicated on a second seed 2026-11-20 (`docs/experiments/2026-11-18-pool-vs-budget.md`): the 3M → 6M gain is steps (6M Locust specialists gain +7 / +11), and against 6M specialists the pool costs 1–4 points per open board; Downtown is the cell that varies by seed and that `cover_requires_los` does not fix at 3M.
