# Randomized-opponent robustness probe for the Princess-reply channels

Date: 2026-11-10 · Status: in-progress
Git: megamek-gym `28396ad`, megamek `840699c` (no Java changes)

## Hypothesis

The Woodland reply experiment ([2026-11-09](2026-11-09-reply-woodland.md))
shows a large Preta-vs-Hunchback gain from the per-destination Princess-reply
channels. Those channels are an oracle of *Princess's* deterministic reply, so
the gain has two possible sources:

- **Oracle reading.** The policy learned "trust the reply hex": stand where
  the predicted enemy position is 10–13 hexes away. Against any opponent that
  does not move exactly like Princess the channel is wrong and the policy
  degrades toward (or below) the reply-off policy. The gain does not
  transfer; it is a measurement of the information gap only.
- **Range control made learnable.** The oracle lowered the variance of the
  "commit vs dance" credit assignment early in training, and the policy ended
  up with a genuinely better movement rule (kite outside 9, inside 13) that
  it executes from the board state. Then the channel is a crutch that can be
  removed or replaced by a learned prediction, and the policy should degrade
  no faster than the off policy when the opponent is perturbed.

Prediction if oracle reading: at `epsilon = 0.5` the on-policies lose most of
their 12-point win advantage and their draw share climbs back toward 50%;
the off policy is roughly flat (the perturbed Princess is slightly weaker, so
its numbers may even improve). Prediction if range control: both degrade by
a similar amount and the on-policies stay well ahead.

## Setup

- Perturbation: `opponent_move_epsilon` / `opponent_move_top_k`
  (`megamek_gym/config.py`, sim only, eval-only here). With probability
  epsilon per opponent move Princess picks uniformly among her 5 best-scored
  moves (`princess.rank_moves`) instead of the best. Top-5 keeps the opponent
  sensible (a uniform pick over all legal moves would make her trivially
  weak, confounding the comparison); the draw comes from the game RNG, so
  seeded evals stay reproducible. The reply channels keep predicting the
  deterministic reply, so with epsilon > 0 they are wrong whenever the random
  pick fires.
- Arms (`configs/queue_reply_robustness.yaml`, `configs/probe_*.yaml` = the
  training configs plus the two fields): Preta reply-on seeds 9501–9503 and
  the fresh off control 9501 at epsilon 0.25 and 0.5; Woodland mirror reply-on
  9401 and off 9401 at epsilon 0.25. 1,000 deterministic greedy episodes,
  seed 1 — the same seed as the epsilon = 0 evals they are compared with.
- Read-out: per checkpoint, the change in greedy win % and draw % from the
  epsilon = 0 eval; the comparison is on-policy degradation vs off-policy
  degradation at the same epsilon. Report W/L/D and average rounds.
- Cost: ~8 Preta evals at ~1 h per lane plus 2 mirror evals at ~15 min; on
  8 lanes about 2 h wall.

## Runs

Launch plan (runs when the 2026-11-09 Woodland queue has drained — the box
refuses `git push box master` while an inbox file is active, and the probe
needs the new config fields): `git push box master`, restart the daemon
(`docker compose up -d --force-recreate queue`, [remote-compute.md](../remote-compute.md)),
then copy `configs/queue_reply_robustness.yaml` to the inbox as
`50-reply-robustness.yaml`. Close out with
`experiments.py md 'cnn-preta-hb-*__*2026110*' 'cnn-mir-woodland-*__*2026110*' --eval`
and the per-checkpoint deltas from the epsilon = 0 evals in the 2026-11-09
entry.

Launched 2026-11-10 04:46 UTC: `git push box master` (bdbab8b → 28396ad), daemon
restarted, inbox file `50-reply-robustness.yaml` active within a minute. Pre-check: a
3-episode local run of `probe_preta_on_e25.yaml` on the 9501 reply checkpoint ran
clean (record deleted so it does not pollute the run's evals).

Progress log (box clock, UTC):

- 04:46 — file active, 10 evals queued on 8 lanes; expect ~2 h.

## Results

## Conclusion

## Next steps
