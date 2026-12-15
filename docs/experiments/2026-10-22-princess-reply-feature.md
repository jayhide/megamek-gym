# Princess-reply per-destination channels: encode the first step of the search

> **Bottom line** — *Princess-reply per-destination channels* · kind `experiment` · verdict `confirmed`
> **Q:** Does encoding Princess's deterministic reply per candidate hex close the search oracle's headroom that behaviour cloning could not?
> **A:** Yes, large: desert mirror +13.4 (87.5 vs 74.1), vs Hunchback +8.2; every on-seed beats every off-seed. The oracle gap was an encoding gap. Later ruled opponent-specific and kept off by default.

Date: 2026-10-22 → 2026-11-08 · Status: **done — confirmed** (desert mirror +13.4, vs Hunchback +8.2 greedy win points over 3 seeds; first experiment run end-to-end on the remote box)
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

`tools/analysis/princess_reply_probe.py` replays the two agent-drive oracle records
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

Launched 2026-11-07 on the remote box (`docs/remote-compute.md`): the queue
file was dropped into the inbox as `20-princess-reply.yaml` and runs as
`runs/queue__20261108_062052` (box clock, UTC) at 4 lanes — the first real
queue on the box (remote-compute step 6). Seed-major order, so the first
wave is `reply-desert-on-s1`, `reply-hb-on-s1`, `reply-desert-off-s3`,
`reply-hb-off-s3`. Throughput after 10 min at 4 concurrent lanes: reply-on
arms ~100–125 SPS (ETA 6.5–8 h each), off arms ~210–225 SPS (ETA ~3.7 h);
the whole 8-run queue should take roughly 16–18 h wall. Evals (`kind: eval`,
seeds 1 and 2, 1,000 deterministic episodes each) are queued per finished
checkpoint as runs complete.

Progress log (box clock, UTC):

- 2026-11-08 09:31 / 09:38: the two off arms finished (`cnn-desert-vf025__9203`,
  3h10, training win 58.1%; `cnn-hb-vf025__9203`, 3h17, training win 37.1%).
  Their four evals (seeds 1 and 2, 1,000 deterministic episodes each) were
  dropped into the box inbox as `30-reply-evals-off-s3.yaml`; the daemon runs
  one inbox file at a time, so they start once the training queue drains. Lanes
  5 and 6 (`reply-desert-on-s2`, `reply-hb-on-s2`) started at 09:31 / 09:38.
  Early read: the s1 desert reply arm's rolling-50 win rate was 80–88% from the
  halfway mark on; the s3 desert off arm sat at 62–66% over the same stretch.
- 2026-11-08 11:33 / 11:53: the seed-1 reply arms finished (`cnn-desert-reply__9201`,
  5h13, training win 73.0%; `cnn-hb-reply__9201`, 5h32, training win 42.9%) —
  about 1.65× the off arms' wall time at 4 concurrent lanes. Their four evals
  were queued as `31-reply-evals-on-s1.yaml`. Lanes 7 and 8 (`reply-desert-on-s3`,
  `reply-hb-on-s3`) started at 11:33 / 11:53; the s2 arms were at ~42%.
- 2026-11-08 14:43 / 15:19: the seed-2 reply arms finished (`cnn-desert-reply__9202`,
  5h12, training win 72.8%; `cnn-hb-reply__9202`, 5h41, training win 43.1%).
  Evals queued as `32-reply-evals-on-s2.yaml`. Only the two s3 reply arms remain
  (60% / 65%, ETA ~2.5 h / ~2 h); the three eval files run after them.
- 2026-11-08 17:03 / 17:28: the seed-3 reply arms finished (`cnn-hb-reply__9203`,
  5h10, training win 42.6%; `cnn-desert-reply__9203`, 5h55, training win 65.5%).
  Training queue `queue__20261108_062052` finished 17:28 with 8/8 success, 11h08
  wall for 8 runs on 4 lanes (plan estimate was 16–18 h). Evals queued as
  `33-reply-evals-on-s3.yaml`; the daemon started `30-reply-evals-off-s3.yaml`
  (4 evals in parallel) at 17:28 — off-arm evals run ~1,000 episodes in ~6 min.
- 2026-11-08 17:28 → 18:06: all 16 evals ran through the four inbox files
  (`queue__20261108_172821` … `_175748`), 16/16 success, ~9 min per reply-arm
  eval at 4 concurrent lanes (CPU, no GPU on the box).

All eight runs: 616 updates / 2,918,400 steps, `latest.pt` at update 600,
megamek-gym `deb62f5`, image `megamek-gym:dev`, 4 lanes on the box.

| run | arm | seed | wall | train win% (sampled, final) | greedy eval, pooled 2,000 |
|---|---|---|---|---|---|
| `cnn-desert-vf025__9203__20261108_062059` | desert off | 9203 | 3h10 | 58.1 | 72.7 |
| `cnn-hb-vf025__9203__20261108_062101` | hb off | 9203 | 3h17 | 37.1 | 53.4 |
| `cnn-desert-reply__9201__20261108_062053` | desert on | 9201 | 5h13 | 73.0 | 90.7 |
| `cnn-hb-reply__9201__20261108_062055` | hb on | 9201 | 5h32 | 42.9 | 58.9 |
| `cnn-desert-reply__9202__20261108_093117` | desert on | 9202 | 5h12 | 72.8 | 90.3 |
| `cnn-hb-reply__9202__20261108_093820` | hb on | 9202 | 5h41 | 43.1 | 61.0 |
| `cnn-desert-reply__9203__20261108_113336` | desert on | 9203 | 5h55 | 65.5 | 81.6 |
| `cnn-hb-reply__9203__20261108_115313` | hb on | 9203 | 5h10 | 42.6 | 63.7 |

Reply-on runs cost 1.65× the off runs' wall time at 4 concurrent lanes (the
box was thread-bound at load ~40 on 32 threads, so the single-run 3–4× env
slowdown is partly hidden). Eval records: `runs/<run>/evals/eval_20261108_*.json`.

## Results

Greedy win rate (`eval.py --deterministic`, seeds 1 and 2, 1,000 episodes
each, pooled per run), three training seeds per arm:

| matchup | arm | 9201 | 9202 | 9203 | mean ± sd | Δ on − off |
|---|---|---|---|---|---|---|
| desert mirror | off | 72.5 | 77.2 | 72.7 | 74.1 ± 2.6 | |
| desert mirror | on | 90.7 | 90.3 | 81.6 | 87.5 ± 5.2 | **+13.4** (SE 3.4) |
| vs Hunchback | off | 52.7 | 53.0 | 53.4 | 53.0 ± 0.4 | |
| vs Hunchback | on | 58.9 | 61.0 | 63.7 | 61.2 ± 2.4 | **+8.2** (SE 1.4) |

The pre-registered null (on-arms within the off-arms' training-seed spread)
is rejected on both matchups: the worst reply-on seed beats the best off seed
by 4.4 points on desert and 5.5 vs Hunchback, and the arm-mean differences
are 4 and 6 standard errors. The effect is larger than the "few points"
expected. On desert, two of three reply-on seeds (90.7, 90.3) reach the
1-ply oracle's own drive win rate (84–87% in
[2026-09-03-search-oracle.md](2026-09-03-search-oracle.md), 100-game
measurements), i.e. the policy with the reply encoded does at least as well
as searching one step at eval time.

Secondary reads (both seeds pooled, per arm):

| matchup | arm | draw % | episode length | mean return |
|---|---|---|---|---|
| desert | off | 1.3 | 10.7 | 3.1 |
| desert | on | 2.5 | 14.3 | 5.5 |
| vs Hunchback | off | 2.3 | 11.6 | 4.1 |
| vs Hunchback | on | 8.8 | 14.2 | 4.9 |

The reply-on policies play longer games (+3–4 rounds) at a higher return, and
vs Hunchback convert some losses into draws (draws 2.3% → 8.8%, losses 44.1%
→ 30.0%, wins 53.0% → 61.2%). That is consistent with the mechanism: with her
reply visible the agent chooses hexes where the coming exchange is poor for
her, which prolongs the fight rather than ending it; against the AC/20 that
sometimes means not closing at all. Training-seed spread is wider on the
on-arms (sd 5.2 / 2.4 vs 2.6 / 0.4): seed 9203 on desert (81.6) is the one
reply-on run clearly below its siblings, and it also ended with the lowest
sampled training win rate (65.5 vs ~73), so it is a training-seed outcome,
not an eval artifact (both eval seeds agree within 1.3).

Not run yet from the plan's secondary reads: the zeroed-channels ablation at
eval time, and `search_oracle.py --drive agent` on a reply-on checkpoint (does
the oracle still find headroom once the reply is encoded?).

## Conclusion

Confirmed. Encoding Princess's deterministic reply per destination — the
first step of the search oracle's rollout — is worth +13 greedy points on
the desert mirror and +8 vs Hunchback at 3M steps, the largest single
movement-side gain measured on these matchups (vf_coef: +2; obs-norm,
gamma, shaping, BC: 0). The behavior-clone result
([2026-09-05](2026-09-05-behavior-clone-oracle.md)) was an encoding gap
after all, just not one the clone could close from labels: the network needs
the reply as an input, not as a target. Cost is ~1.65× wall at 4 lanes on the
box (3–4× env step cost single-lane). Operationally, this was the first
experiment run end-to-end on the remote box: 8 runs + 16 evals in ~12 h
wall, unattended, with results synced home by the timer. The review of
that loop (evals queued by hand per finished run, hourly wake-ups, short
arms listed first so two lanes idled for the last two hours) became the
dependent queue entries, `box_status.py --brief` and the runbook in
[remote-compute.md](../remote-compute.md#runbook-an-experiment-on-the-box).

## Next steps

- Make `princess_reply_channels: true` the default for 1v1 sim training
  configs (default.yaml, the desert / Woodland / Hunchback configs); the
  on-arm checkpoints become the new reference baselines (desert 87.5,
  vs Hunchback 61.2 greedy).
- Profile `princess.score_move` (the 0.9 ms per hex is a Python loop over
  ~270 of her moves) to win back the env slowdown, now that the feature pays.
- Secondary reads: zero the 4 channels at eval time on a reply-on checkpoint
  (does the network depend on them, or did they only shape training?);
  re-run the oracle regret probe on a reply-on checkpoint to see how much
  search-time headroom remains.
- Re-examine the Preta vs Hunchback draw dance with the reply channels on:
  the vs-Hunchback draw-rate rise here says the feature changes *how* the
  agent closes, which is the open question on that matchup.
