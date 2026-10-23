# Princess-reply per-destination channels: encode the first step of the search

Date: 2026-10-22 · Status: **prepared, not launched** (precheck passed; queue ready)
Git: megamek-gym `9f40831` + this commit (`princess_reply_channels`), megamek `—` (no Java changes)

## Hypothesis

The search oracle's ~6-point headroom on the desert mirror
([2026-09-03-search-oracle.md](2026-09-03-search-oracle.md), re-measured at
78.8 oracle-drive vs 72.5 source in
[2026-09-05-behavior-clone-oracle.md](2026-09-05-behavior-clone-oracle.md))
is a search-time effect that behavior cloning did not transfer. The oracle's
first rollout step is Princess's deterministic reply to the candidate hex.
On rounds where the RL unit moves first (half of all rounds) the current
per-destination channels describe each hex against the enemy's *current*
position, which she then leaves. Encoding her predicted reply per
destination — the enemy's position at the firing phase, given the agent
ends on that hex — should let the policy choose hexes by what the exchange
will actually look like.

Expected effect: a few points of greedy win rate on the desert mirror and
vs Hunchback. Null result: on-arms within the training-seed spread of the
off-arms at ≥ 1,000 seeded eval episodes per checkpoint.

## Precheck (2026-10-22): does the reply carry information the observation lacks?

`princess_reply_probe.py` replays the two agent-drive oracle records
(source 9201: 1,042 decisions / 15,291 scored candidates; phase-3 clone:
2,130 / 25,528) and, for every scored candidate, applies the move on a
clone and lets Princess reply. Three nested feature sets explain each
candidate's rollout value within its decision (OLS on within-decision
deviations):

| record | subset | n | current (dist, LOS to enemy's current hex) | + exchange at dest, no reply | + reply (dist, LOS, expected damage both ways) | reply gain | noise ceiling R² |
|---|---|---|---|---|---|---|---|
| source 9201 | RL moves first | 7,304 | 0.003 | 0.013 | 0.088 | **+0.075** | 0.67 |
| source 9201 | RL moves second | 7,987 | 0.001 | 0.011 | 0.011 | +0.000 | 0.58 |
| clone (phase 3) | RL moves first | 12,724 | 0.007 | 0.025 | 0.118 | **+0.093** | 0.50 |
| clone (phase 3) | RL moves second | 12,804 | 0.000 | 0.016 | 0.016 | +0.000 | 0.45 |

The control holds: the richer exchange features *without* the reply add
~0.01; the reply itself adds 0.08–0.09 on moves-first rounds and exactly
zero on moves-second rounds (where there is no reply). Against the
rollout-noise ceiling (32 rollouts, SE ≈ 0.08 per value) the reply
explains 13–24% of the explainable within-decision variance, the current
channels ~1%. Distance + LOS of the reply alone recover about half of the
gain (0.037 / 0.067); the expected-damage terms the other half.

Best-vs-agent pairs on confirmed overrides do not show a consistent
*direction* (Δ post-reply distance +1.1 on one record, −0.7 on the other),
so this is a feature for the network to use, not a shaping term.

Cost: Princess's reply is ~2 ms per destination hex (0.9 ms enumeration,
0.9 ms scoring), ~35 reachable hexes per step.

## Feature

`princess_reply_channels: true` (sim + CNN + 1v1; `megamek_gym/sim/reply.py`)
adds 4 channels after the jump block (31–34 with `jump_mode: heuristic`):

| ch | content (nonzero at reachable hexes) |
|---|---|
| base+0 | enemy distance at firing time / 20 |
| base+1 | LOS to the enemy at firing time |
| base+2 | expected damage enemy → RL this firing phase / 20 (heat-constrained weapon set × P(hit) × damage, TMM from the move) |
| base+3 | expected damage RL → enemy / 20 (RL facing toward the enemy) |

When the RL unit moves first, "enemy at firing time" is Princess's
`select_move` reply to the RL unit standing on that hex (the same call the
game makes after the RL move); when it moves second she has already moved
and it is her current hex, so the channels degrade gracefully to a better
version of channels 16/18. Approximations: her legal moves are enumerated
once and filtered per destination instead of re-run with the destination
blocked, the RL facing is assumed toward the enemy, and her PSR falls are
ignored. Measured against the live game (`tests/test_reply.py`): reply
*hex* matched on 45/45 desert and 50/50 Woodland moves-first rounds;
facing matched on 48/50 on Woodland.

Throughput (38 envs, desert mirror): rollout 17.5 s per update with the
feature vs 4.6 s without — ~3.2 h per 3M-step run vs ~1.1 h.

## Setup

Arms are the 2026-09-02 vf_coef-0.25 baseline configs with
`princess_reply_channels: true`, seeds 9201–9203:

| arm | configs | baseline |
|---|---|---|
| desert mirror, reply on | `configs/reply_desert_on_s{1,2,3}.yaml` (`cnn-desert-reply`) | `cnn-desert-vf025__9201/9202` (existing) + `reply_desert_off_s3` (new 9203) |
| desert vs Hunchback, reply on | `configs/reply_hb_on_s{1,2,3}.yaml` (`cnn-hb-reply`) | `cnn-hb-vf025__9201/9202` (existing) + `reply_hb_off_s3` (new 9203) |

Queue: `configs/queue_princess_reply.yaml` (seed-major; off arms early so
the baseline is complete before the last reply seeds finish).

```bash
poetry run python train_queue.py configs/queue_princess_reply.yaml --parallel 2
```

Evaluation: `eval.py --deterministic --cuda false --num-episodes 1000` on
seeds 1 and 2 for every final checkpoint (both arms), pooled per run.
Judge on the mean over 3 training seeds per arm. Baseline evals already
done at this budget (2,000 episodes each):

| run | seed 1 | seed 2 | pooled |
|---|---|---|---|
| `cnn-desert-vf025__9201` | 73.3 | 71.6 | 72.5 |
| `cnn-desert-vf025__9202` | 79.2 | 75.1 | 77.2 |
| `cnn-hb-vf025__9201` | 53.0 | 52.4 | 52.7 |
| `cnn-hb-vf025__9202` | 53.7 | 52.2 | 53.0 |

Note the desert training-seed spread: 72.5 vs 77.2 between two baseline
seeds. With 3 seeds per arm the standard error of the arm-mean difference
is ~2 points on desert, so effects under ~4–5 points will not resolve
there; vs Hunchback the seeds agree within 0.3.

Secondary reads: draw rate, episode length, and `search_oracle.py --drive
agent` regret on a reply-on checkpoint (does the diffuse hex-choice regret
shrink?). Fast diagnostic of whether the network *uses* the channels:
zero them at eval time and watch the win rate.

## Runs

_(fill in from `experiments.py list` when the queue finishes)_

## Results

_pending_

## Conclusion

_pending_

## Next steps

- If positive: make it the default for 1v1 sim training; profile
  `princess.score_move` (the 0.9 ms per hex is a Python loop over ~270 of
  her moves) to win back the ~4× env slowdown.
- If flat: the oracle's headroom is not about the reply either; remaining
  movement-side levers are exhausted on these matchups and firing control
  is next.
