# Training efficiency before the scoreboard retrain

Date: 2026-11-26 · Status: in-progress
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

(pending)
