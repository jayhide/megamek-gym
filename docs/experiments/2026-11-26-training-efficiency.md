# Training efficiency before the scoreboard retrain

> **Bottom line** — *Training efficiency before the scoreboard retrain* · kind `infra` · verdict `measured`
> **Q:** Where does a training lane's time go, are the box's lanes sized right, and which speed-ups are free?
> **A:** Eval lanes ran a 16-thread torch pool each; capping it saved about 4 h of the retrain with identical episodes. Fast units spend 91-95 % in the sim; no exact cache worth over 1 %; lane calibration prepared.

Date: 2026-11-26 · Status: concluded
Git: megamek-gym master `c5334f2` (measurements in clean worktrees at `56d3c70`, `b4a9467` = the
box, and `c5334f2`); no Java.

## Question

Training wall time is the programme's bottleneck. Before the 42-run, ~36 h scoreboard retrain
(`configs/queue_scoreboard_retrain.yaml`) starts on the box: where does a lane's wall time go at the
retrain's configs, are the box's lanes (training and eval) sized right, and which speed-ups can be
taken before the retrain without changing what is learned?

## What I expect (written before measuring)

- **Eval lanes are oversubscribed by torch threads.** `eval.py` never calls
  `torch.set_num_threads` and does not cap OpenMP, so each eval process runs torch's default
  intra-op pool (one thread per physical core: 16 on the box) for a batch-1 forward. With 8 eval
  lanes that is ~128 runnable threads on 32 — the box's load of ~126. Prediction: capping eval at
  1 torch thread makes an 8-lane eval pass 2–4× faster in episodes/s.
- **The PPO update is a large share of a training lane's wall time.** The box's lane logs
  (`rollout=Xs train=Ys`) give the update 35 % (Locust) to 80 % (UrbanMech, Hunchback) of each
  rollout+update cycle at 8 lanes × 2 torch threads, and the update on the 32×17 Grasslands board
  takes twice the 16×17 boards'. Prediction: the env step dominates CPU-seconds for Locust /
  Jenner, the update for the slow-moving units; the lane / thread optimum found on 2026-11-24/25
  (8 × 2) is still near-optimal, ±10 %.
- **The env step**: for the fast units most time is in move enumeration, Princess's path search
  and the enemy-reach channels. Recomputation shared between the observation's reach block and
  Princess is plausible but needs a provably identical cache.

## Decision rule

A change is worth acting on **before** the retrain if it is (a) config / thread / lane only, or
code whose game logs hash identically over seeded games before and after, and (b) measured to
save ≥ 10 % of the retrain's wall (≥ ~3.5 h) or ≥ 30 % of an eval pass. Anything that changes the
observation, reward, game outcomes, PPO hyperparameters (`num_envs` is one: it sets the batch) or
the recipe is listed as an option for the user with its expected gain, not adopted.

## Setup

Workstation, 16 threads, Python 3.10 venv (the box runs 3.12, ~1.35× faster on the sim; ratios,
not absolute times, are carried over). Another agent shared the workstation; the load at each
timing is recorded next to it, and A/B timings are paired / interleaved.

## Results

### 1. Eval lanes: torch's default thread pool (the box's load of 126)

Live on the box (read-only, 2026-11-27 01:48 UTC, `30-scoreboard-pass.yaml`, 8 eval lanes): load
126.8 on 32 threads, 100 % user CPU. Every `eval.py` process has 47 threads, of which 6–16 are
runnable at any instant (sum ≈ 120). `MEGAMEK_TORCH_THREADS=2` is in each process's environment, but
`eval.py` never read it, never called `torch.set_num_threads` and never capped OpenMP (unlike
`train_ppo.py` and `search_oracle.py`), so torch ran its default pool: 16 intra-op threads (one per
physical core) for a batch-1 forward between sim steps. Those threads spin between forwards, and a
forward on an oversubscribed machine waits for all 16 to be scheduled.

The box's own eval records show it: **127–165 ms per env step for every pairing** (from the pass's
44 completed evals, duration ÷ (1000 × avg length)): Trebuchet Woodland 144 ms, Hunchback-class
~130 ms, Locust Grasslands 165 ms — against 3–37 ms of sim per step on the workstation. The
per-step cost is a floor set by the forward, not the sim. (The retrain entry's "box factor 6.5,
box evals have run 6.5–14× workstation speed" is this.)

Workstation, batch-1 forward of the Hunchback BF2 checkpoint, load ~11 from another agent: 0.58 ms
at 1 thread, 0.54 at 2, 0.47 at 4, 0.72 at 8, **60.5 ms at 16**.

Workstation, real `eval.py`, 4 concurrent lanes × 60 greedy episodes (Hunchback BF2 mirror reach
checkpoint, seeds 1–4), branch `efficiency` with the thread count forced by `MEGAMEK_EVAL_THREADS`:

| Torch threads per eval | Oversubscription | Wall (incl. ~6 s start-up) | Load during |
|---|---|---|---|
| 1 | — | 10.3 s / 10.0 s (two runs) | 5 |
| 8 (old default on the workstation) | 2× | 47.5 s | 20 |
| 16 (box shape: 4× oversubscribed) | 4× | 103.0 s | 53 |

**Net of start-up, one thread is ~10× faster than the old default and ~24× faster than the box
shape**, and the 240 episodes are **identical line for line** at 1, 8 and 16 threads (W / L / D,
return, length per episode), so the fix changes no eval result.

Fix (branch `efficiency`, `97b7d4c`): `eval.py` caps BLAS / OpenMP at 1 before importing torch
and runs torch on `resources.eval_torch_threads()` = 1 (override `MEGAMEK_EVAL_THREADS`; it ignores
`MEGAMEK_TORCH_THREADS`, the training lanes' update budget). Unit tests in `tests/test_resources.py`.

What it is worth:
- **The running pass**: ~36 evals left at ~45 min each on 8 lanes ≈ 3.5 h; with the fix ≈ 0.5 h.
  It cannot be deployed while the queue is active (the box refuses the push), so only a drain →
  deploy → re-dispatch of the remainder would collect it (director's call).
- **The retrain**: its 84 evals (2 per run × 1000 episodes) were estimated at 42 lane-h with the box
  factor 6.5; at the sim's own speed (box factor ~1–1.5) they are ~7–10 lane-h: **~32–35 lane-h
  saved ≈ 4–4.5 h of the ~36 h wall**, plus every eval that runs beside training lanes stops
  stealing ~15 spinning threads from them (not measured; a few % on training while evals overlap).
- Training lanes do not have the problem: `train_ppo.py` sets its main process's threads (2 at 8
  lanes) and its env workers inherit `OMP_NUM_THREADS=1`; workers do not run torch.

### 2. Where a training lane's time goes

Env step, per decision, trained checkpoint of the same pairing driving one env (sampled actions,
30 games, `--seed 1`, retrain configs), workstation Python 3.10, 6 jobs in parallel, load 6–14,
`master` and `56d3c70` interleaved (ms per step, reset included):

| Pairing (board) | sim `56d3c70` | sim master `c5334f2` | Δ | box sim `1d3cb02` ÷ master, paired batch |
|---|---|---|---|---|
| Locust (Grasslands 32×17) | 29.8 | 31.9 | +7 % | 0.90 |
| Locust (BF2) | 30.6 | 35.6 | +17 % | 0.95 |
| Jenner (Grasslands) | 25.4 | 28.1 | +11 % | 1.01 |
| Jenner (Desert) | 18.7 | 20.5 | +10 % | 0.96 |
| Trebuchet (Woodland) | 8.6 | 9.4 | +9 % | 1.07 |
| Preta (Desert) | 9.0 | 9.6 | +7 % | 0.94 |
| Hunchback (BF2) | 3.2 | 4.0 | +26 % | 1.07 |
| UrbanMech (BF2) | 2.4 | 2.8 | +16 % | 0.93 |

The box's sim was timed in a separate batch against master (8 jobs, load ~9; master read 5–45 %
slower in that batch than in the `56d3c70` one, so only the ratio is quoted): box and master are
within −10 / +7 % of each other. The rule
ports since `56d3c70` cost **+7–26 % per step**; the retrain is a fixed 3M steps, so longer games
(Locust: 595 vs 328 steps in the same 30 games, the leg rule) do not add time.

CPU per training sample (solo, uncontended): sim as above; PPO update of the 4,864-sample batch at
2 threads (chunk 64) 4.2 s on 16×17 boards, 5.9 s on Grasslands (real `train_ppo.py`, batch kept at
4,864 = 4 envs × 1,216 steps) = 1.7 / 2.4 ms of CPU per sample; rollout forward of 38 observations
at 2 threads 2.8 / 7.4 ms = 0.15 / 0.39 ms per sample; logging, telemetry, checkpoints < 1 %
(`cProfile` of the trainer's main process: outside `step_wait`, the forward and the update there is
nothing above 1 %).

| Pairing | CPU / sample | sim | PPO update | rollout forward |
|---|---|---|---|---|
| Locust Grasslands | 34.7 ms | 92 % | 7 % | 1 % |
| Locust BF2 | 37.5 ms | 95 % | 5 % | 0.4 % |
| Jenner Grasslands | 30.8 ms | 91 % | 8 % | 1 % |
| Jenner Desert | 22.5 ms | 92 % | 8 % | 1 % |
| Trebuchet Woodland | 11.2 ms | 83 % | 15 % | 1 % |
| Preta Desert | 11.5 ms | 84 % | 15 % | 1 % |
| Hunchback BF2 | 5.9 ms | 68 % | 29 % | 3 % |
| UrbanMech BF2 | 4.7 ms | 60 % | 37 % | 3 % |

On the box the update's wall share is far larger than its CPU share (lane logs: `train=` is 35 %
of a Locust lane's cycle and 60–80 % of a Hunchback / UrbanMech lane's at 8 lanes × 2 threads, 8–22 s
against 3–6 s solo): the 2 update threads compete with ~300 env workers for 32 threads, and the
lane's own 38 workers idle meanwhile. The box is CPU-saturated (85–95 % in the 2026-11-24/25
calibration), so that idle time is filled by other lanes and costs the aggregate little; it
lengthens single runs. Vector-env overhead (pipes, `info` merging, the lockstep wait for the
slowest of the envs) is wait, not CPU, in the same way.

Inside the sim step (cProfile, 20 games per pairing on master; shares of profiled step time,
which overweights call-heavy Python):

| Pairing | RL legal moves | RL moves for Princess's estimate | enemy reach enumeration | Princess's candidate paths | Princess's ranking | observation encode (rest) | fire plans + resolution | reward | reset |
|---|---|---|---|---|---|---|---|---|---|
| Locust BF2 | 13 % | 7 % | 9 % | 33 % | 18 % | 10 % | 2 % | 0.1 % | 5 % |
| Locust Grasslands | 14 % | 7 % | 8 % | 26 % | 19 % | 17 % | 1 % | 0.1 % | 4 % |
| Jenner Grasslands | 12 % | 7 % | 7 % | 14 % | 26 % | 21 % | 3 % | 0.2 % | 7 % |
| Jenner Desert | 10 % | 6 % | 6 % | 19 % | 30 % | 17 % | 3 % | 0.2 % | 7 % |
| Preta Desert | 11 % | 7 % | 8 % | 23 % | 25 % | 14 % | 3 % | 0.3 % | 5 % |
| Trebuchet Woodland | 10 % | 6 % | 5 % | 16 % | 27 % | 19 % | 7 % | 0.3 % | 11 % |
| Hunchback BF2 | 11 % | 6 % | 4 % | 10 % | 20 % | 24 % | 11 % | 0.6 % | 11 % |
| UrbanMech BF2 | 7 % | 3 % | 3 % | 9 % | 25 % | 25 % | 9 % | 0.8 % | 4 % |

Pathfinding (the four movement columns) is 34–62 % of the step for the fast units and Princess's
path ranking another 18–30 %; one function, `movement._facing_bfs_deque`, holds ~30 % of the Locust
step in its own body. The expected-damage reward term and the fire-plan search are small (≤ 11 %).
No exact duplicate worth caching was found: the three enumerations per round run on different
states (the RL unit before and after the enemy's move, so with different blocked hexes; the enemy
for the reach block without blocking; Princess's own Java search), and `RoundPaths` already reuses
her paths within a round. The one provably identical saving found is the LOS table, built once
per worker process (5–7 s on 16×17 boards, 34–41 s on 32×17 ones): ~1,400 CPU-s per Grasslands run
start, ~7 CPU-h over the retrain ≈ 0.2 h of box wall — below the bar.

### 3. Training lanes

The last calibration (`docs/remote-compute.md`, 2026-11-24/25, box, Trebuchet Woodland reach, sim
of that day, 3.10 → 3.12): 8 × 2 1,495 SPS aggregate, 10 × 2 1,517 (+1.5 %), 8 × 4 and 6 × 4 lower.
The sim step has since grown 7–26 % while the update is unchanged, which moves weight from the
update to the sim, i.e. away from what more torch threads would buy; Locust / Jenner — the cells
that set the retrain's wall — are 91–95 % sim. Expected: 8 × 2 stays within a few % of the optimum
for them; only the Hunchback / UrbanMech cells (30–37 % update) could prefer more threads, and
they are short runs. Not measured on the box (it is busy); the calibration below settles it.

### 4. Speed-ups available before the retrain, ranked

| # | Change | Gain | Evidence | Risk to results | Status |
|---|---|---|---|---|---|
| 1 | `eval.py` on 1 torch thread (+ OpenMP / BLAS 1) | eval 10–24× per lane; retrain −32–35 lane-h ≈ **−4–4.5 h wall**; running pass −3 h if redeployed | measured (§1), box per-step floor 127–165 ms | none: 240 episodes identical at 1 / 8 / 16 threads | **implemented**, branch `efficiency` `97b7d4c`, needs merge + deploy |
| 1b | Same effect without code: `OMP_NUM_THREADS: "1"` in `compose.yaml`'s environment (`train_ppo.py` sets its own count explicitly; workers already have 1) | as 1 for eval | follows from §1 (not run on the box) | none | option; needs a container recreate between queues; #1 is the robust form |
| 2 | Lanes × threads (calibration §6) | expected 0–5 % aggregate | 2026-11-24/25 calibration, §3 | none (machine knob) | prepared, not dispatched |
| 3 | Share the LOS table across env workers (build before the fork, or an on-disk cache keyed by board + `los.py` hash) | ~0.2 h over the retrain | measured build times §2 | none if keyed right | not implemented (below the bar) |
| 4 | Renice env workers below the trainer's update threads | ≤ the box's idle CPU (5–15 %) on aggregate; shorter single runs | estimated from lane logs §2 | none (scheduling only; lockstep results do not depend on it) | not implemented; would need a calibration arm |

Options that change what is learned, for the user (not adopted):
- **`num_envs` / `num_steps` / `update_epochs`** set the batch and the update's cost. Fewer update
  epochs or a larger minibatch would cut the update share (5–8 % of a Locust / Jenner run's CPU,
  30–37 % of a Hunchback / UrbanMech run's); a recipe change.
- **`enemy_reach_channels`** costs the reach enumeration (6–9 % of the step) plus part of the
  observation encode; it is the default recipe.

### 5. Longer-term options (sized, not implemented)

- **Faster pathfinding (numba / compiled / tighter Python), provably identical.** The four
  movement columns are 34–62 % of the step for Locust / Jenner / Preta, and `_facing_bfs_deque`
  holds ~30 % of the Locust step in its own body. A compiled port of the deque search (and of
  `_java_pq_*`) at 5–10× on those functions would make the Locust / Jenner step ~1.4–1.8× faster
  (Amdahl on the 35–60 %), i.e. ~3–4 h off a 10 h Locust run. Cost: a week, and the Java-port
  details (priority-queue order, Pareto deques) must survive — the game-log hash over seeded games
  plus the legal-move validation suite is the acceptance test.
- **Vectorise Princess's ranking** (`score_move_parts` is called ~585 times per decision; 18–30 %
  of the step). Numpy over candidates for the range / arc / damage terms: ~2× on that part,
  ~10–15 % of the step. Cost: days; exact equality of float tie-breaks is the risk.
- **Asynchronous rollouts (EnvPool / Sample-Factory style)** instead of lockstep
  `AsyncVectorEnv`: no aggregate gain on the saturated box (other lanes fill the idle time), a
  single-run speed-up of ~1.3–2× (fewer lanes, each faster). Changes the data a PPO batch holds
  unless done as "same batch, decoupled stepping"; worth it only for fast single-run turnaround.
- **GPU inference / batching**: the rollout forward is ~1 % of CPU; no gain on this workload.
- **Shared-memory observations**: already the gymnasium default for the observation; `info`
  dicts are small; no measurable gain.
- **Fewer / cheaper evals**: with #1 an eval costs about its sim time (~1000 games × 10–25 steps
  × 3–35 ms ≈ 1–15 min per eval); halving episodes would save ≤ 1 h over the retrain.
- **Hybrid workstation worker** (`docs/hybrid-compute-plan.md`): ~+25–35 % throughput while
  entries are waiting (about half a box at 12–16 idle hours a day); a few days of plumbing and
  operator attention. The largest pure-capacity lever after the code ones.

### 6. Box calibration to run between the pass and the retrain (prepared, not dispatched)

Question: is 8 lanes × 2 torch threads still the aggregate optimum for the retrain's workloads?
Locust Grasslands (a wall-setting cell, 92 % sim) and Hunchback BF2 (the most update-heavy
retrain cell), the retrain's own configs (38 envs, 128 steps), 8 updates per lane of which 2 are
warm-up. Run it only with the box idle and the retrain still held:

```bash
ssh box
cd megamek-gym
docker compose run --rm -d queue sh -c '
  python tune_lanes.py --config configs/scoreboard_retrain/locust_grass.yaml \
      --grid 8x2,8x1,10x2,6x2 --updates 8 --warmup 2 \
      --out runs/calibration/lanes_retrain_locust.json &&
  python tune_lanes.py --config configs/scoreboard_retrain/hbk_bf2.yaml \
      --grid 8x2,8x4,8x1 --updates 8 --warmup 2 \
      --out runs/calibration/lanes_retrain_hbk.json'
# progress: the two JSON reports update after every arm; they sync home with the rest of runs/
```

Duration: Locust arms ~10 min each (2.5 min start-up: 38 envs × 3 s stagger + the 32×17 LOS
build; 8 updates × ~56 s), Hunchback arms ~4 min each: **~55 min** in all. Decision rule: change
`LANES` / `LANE_TORCH_THREADS` in the box's `.env` (then `docker compose up -d` between queues)
only if an arm beats 8 × 2 by ≥ 5 % on the Locust aggregate without losing > 5 % on the Hunchback
one; otherwise keep 8 × 2.

## Conclusion

Confirmed for the eval lanes, rejected for "big free wins in training":
- The box's eval lanes run ~10× slower than they should: `eval.py` used torch's default
  16-thread pool for batch-1 forwards. Fixed on branch `efficiency` (`97b7d4c`) with identical
  episodes; worth ~4–4.5 h of the retrain's ~36 h and ~3 h of the running pass. It meets the
  decision rule.
- Training lanes are sized right as far as can be told without the box: 91–95 % of a Locust /
  Jenner run's CPU is the sim step, there is no provably identical cache worth > 1 %, and the
  lane / thread setting has at most a few % left (calibration §6 to confirm).
- The rule ports since `56d3c70` cost 7–26 % per step; the box's sim and master are within ±10 %.
- The training-time lever is the sim's pathfinding and Princess's ranking (§5), not configuration.

## Next steps

- Merge `efficiency` and deploy it before the retrain (eval only; no sim / training change).
- Box calibration §6 between the pass and the retrain (~55 min).
- BACKLOG: compiled / optimised pathfinding with a game-log hash gate (§5).
