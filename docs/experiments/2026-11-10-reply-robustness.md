# Randomized-opponent robustness probe for the Princess-reply channels

> **Bottom line** — *Randomized-opponent robustness of reply-on checkpoints* · kind `diagnostic` · verdict `mixed`
> **Q:** Is the reply channels' +15.8 Preta gain oracle reading that collapses when the reply is wrong, or learned range control that survives?
> **A:** Nothing degrades when Princess picks among her top 5 moves (54.4 to 53.0), so strong-form oracle reading is rejected; but those picks move her only about one hex, so it tests noise, not a new opponent.

Date: 2026-11-10 · Status: concluded
Git: megamek-gym `28396ad`, megamek `840699c` (no Java changes)

**Note (2026-11-25) — Preta numbers superseded, not re-measured:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. The Preta checkpoints probed here play a different game on the corrected sim (wins 73–87 %, draws 10–24 %); the probe was not repeated there. Mirror numbers are unaffected. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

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
- 05:51–06:14 — all 10 probe evals SUCCESS (Preta off 1 h 05, Preta on 1 h 25, mirror
  15–22 min); file moved to done/. No flags at any tick. Box idle from 06:14.
- 06:50 (workstation) — perturbation-strength check (`tools/analysis/opponent_displacement.py`, checked in afterwards from the ad-hoc script), 12 greedy games of the 9501 reply
  checkpoint with `opponent_move_epsilon: 1.0`, top-5 (386 perturbed Hunchback moves):
  the pick lands on the deterministic reply hex 26% of the time, 1 hex away at the
  median (mean 1.15; ≥ 2 hexes 28%, ≥ 3 hexes 10%); Princess's top-5 cover only 3.3
  distinct hexes on average. Range to the Preta changes by ≥ 1 hex in 49% of perturbed
  moves and by ≥ 2 in 6.7%. So at epsilon 0.5 the reply channel is off by about one hex
  on a quarter of the Hunchback's moves and by two or more on ~3%.

## Results

Greedy win % / loss % / draw % and average rounds, 1,000 deterministic
episodes, eval seed 1 at every epsilon (the epsilon = 0 column is the seed-1
eval from [2026-11-09](2026-11-09-reply-woodland.md)). Princess picks
uniformly among her 5 best-scored moves with probability epsilon per move.
SE of a single 1,000-episode win rate ≈ 1.6 points.

| checkpoint | eps 0 | eps 0.25 | eps 0.5 | Δ win at 0.25 / 0.5 |
|---|---|---|---|---|
| Preta reply 9501 | 55.2 / 8.7 / 36.1 (32.6) | 52.7 / 7.0 / 40.3 (32.8) | 52.6 / 7.9 / 39.5 (33.0) | −2.5 / −2.6 |
| Preta reply 9502 | 54.4 / 6.9 / 38.7 (32.8) | 52.8 / 9.1 / 38.1 (33.0) | 52.6 / 8.5 / 38.9 (32.6) | −1.6 / −1.8 |
| Preta reply 9503 | 53.6 / 9.3 / 37.1 (32.5) | 54.2 / 7.6 / 38.2 (32.7) | 53.8 / 8.4 / 37.8 (32.9) | +0.6 / +0.2 |
| **Preta reply, mean** | **54.4** | **53.2** | **53.0** | **−1.2 / −1.4** |
| Preta off 9501 | 39.5 / 9.9 / 50.6 (34.3) | 37.6 / 10.7 / 51.7 (34.2) | 40.4 / 8.4 / 51.2 (34.2) | −1.9 / +0.9 |
| on − off (Preta) | 14.9 | 15.6 | 12.6 | |
| mirror reply 9401 | 80.8 / 18.2 / 1.0 (7.9) | 81.7 / 17.1 / 1.2 (8.1) | — | +0.9 |
| mirror off 9401 | 75.7 / 23.7 / 0.6 (8.1) | 76.4 / 23.2 / 0.4 (8.3) | — | +0.7 |

**Nothing degrades.** The three reply-on Preta policies lose 1.2 points at
epsilon 0.25 and 1.4 at 0.5 (within one SE of each eval, and two of the
three per-seed deltas are inside noise), their draw share rises by one to two
points, and their advantage over the off policy stays at 13–16 points. The
off policy and both mirror checkpoints move by less than one SE in either
direction; the perturbed Princess is not measurably weaker.

**But the perturbation is weak.** The displacement check (progress log,
06:50) shows why a top-5 pick is gentle: Princess's five best-scored moves
are mostly the same two or three hexes with different facings, so the random
pick typically moves her one hex and changes the range to the Preta by one
hex half the time and by two or more only 7% of the time. At epsilon 0.5
that is a one-hex error in the reply channel on about a quarter of the
Hunchback's moves and a two-plus-hex error on ~3%. On a matchup whose
decision is "outside 9, inside 13", a one-hex error rarely crosses a range
bracket, so this probe tests robustness to *noise in the oracle*, not to
*a different opponent*.

## Conclusion

The oracle-reading prediction in its strong form is rejected: a policy that
had learned "stand where the predicted hex is 10–13 away" and nothing else
would lose ground as soon as the prediction is wrong a quarter of the time,
and these policies do not (−1.2 at epsilon 0.25 with the draw share almost
unchanged). The reply-on Preta policies are robust to hex-level noise in the
reply, which says the movement rule they execute tolerates a hex or two of
error in where the Hunchback ends up — consistent with range control that
the channel taught and the board state can carry.

What the probe does not settle is the question as posed, because top-5
randomization barely changes what Princess does. A policy could still be
reading the oracle at the level of *which bracket* the enemy lands in and be
unaffected by one-hex jitter inside that bracket; against an opponent that
closes aggressively, or retreats, the channel would be wrong by five hexes,
and nothing here measures that. Two readings survive: (a) the gain is
largely learned range control, in which case the generalizable replacements
(reachable set, auxiliary head) should recover most of the 15 points; (b)
the gain is bracket-level oracle reading, and the replacements will recover
less. The probe moves the prior toward (a) but not far.

Methodological note for the next probe: `opponent_move_top_k: 5` was chosen
to keep Princess sensible, and it kept her too sensible. A displacement
check like the one at 06:50 should be run *before* choosing epsilon / top-k,
and the perturbation should be sized by its effect on range-to-enemy, not by
epsilon alone.

## Next steps

1. **Stronger perturbation, same checkpoints** (cheap, ~1 h on the box):
   `opponent_move_top_k: 0` (uniform over all legal moves) at epsilon 0.25,
   and/or top-k 5 at epsilon 1.0. Size it by the displacement check first (`poetry run python
   tools/analysis/opponent_displacement.py --config configs/probe_preta_on_e50.yaml --checkpoint
   runs/<run>/checkpoints/latest.pt --top-k 0`):
   aim for a range-to-enemy change of ≥ 2 hexes on ≥ 25% of opponent moves.
   The off policy's numbers under the same perturbation calibrate how much
   the weaker opponent inflates everything.
2. **A genuinely different opponent** (scripted closer / kiter in the sim) would
   make the reply wrong by design rather than by noise and is the real test —
   **deferred by decision 2026-11-10**: saturate vs-Princess performance first
   (generalizable observation features, then firing control, the other items in
   `CLAUDE.md` "Future Goals") before adding other opponents. The generalization
   rule still governs what goes into the observation in the meantime.
3. Proceed with the generalizable replacements regardless — enemy
   reachable-set channels first (BACKLOG), judged against 40.2 (off) and
   54.8 (oracle) on Preta vs Hunchback. If they recover most of the gap, the
   question this probe asked is answered the useful way.
