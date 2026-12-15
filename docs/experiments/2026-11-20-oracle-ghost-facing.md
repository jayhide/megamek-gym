# Oracle hex with ghosted facing / movement, eval-only (Preta vs Hunchback, Woodland)

> **Bottom line** — *Oracle hex with ghosted facing and movement* · kind `diagnostic` · verdict `inconclusive`
> **Q:** Is the predicted-reply channels' 6.1-point gap to the reply oracle the mispredicted enemy hex or the guessed enemy facing and movement?
> **A:** Mostly the hex: the true hex adds +3.0 (lower bound) to frozen predicted-reply policies, guessed facing costs oracle policies at most 2.1. Inconclusive by both pre-registered bars; no training.

Date: 2026-11-20 · Status: concluded 2026-11-20 — **the hex is the larger part: true hex under a frozen predicted-reply policy +3.0 (≥ half the 6.1 gap), ghosted facing under a frozen oracle policy −2.1 (at most a third); inconclusive by the letter of both bars, no training arm**
Git: megamek-gym `6a483b2`, megamek `840699c` (no Java changes)

**Note (2026-11-25) — numbers superseded, not re-measured:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. The gap this entry splits (6.1 between the predicted-reply and oracle policies) is 4.5 on the corrected sim with the same frozen policies, at 82.0 and 86.5 % wins; the ghost arms were not replayed. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

The predicted-reply channels sit at 50.0 ± 1.2 greedy against a reach + oracle-reply ceiling of
56.1 ± 1.2 ([2026-11-11](2026-11-11-predicted-reply-channels.md)), and hedging the predicted hex
bought nothing ([distribution entry](2026-11-11-pred-reply-distribution.md)). That entry left two
readings of the remaining 6.1 points:

- **hex** — the predictor names the wrong enemy hex on ~30 % of chosen destinations, in a way
  only a better predictor fixes;
- **facing / movement** — the oracle takes the enemy's facing and movement state from Princess's
  path, the predicted-reply block guesses both (facing toward the candidate, cheapest move to the
  hex), and both feed the two exchange planes.

The backlog row proposed a training arm (oracle hex, ghosted facing / movement, 3 seeds, ~11 h).
Two cheaper checks came first.

**Precheck (local, no training).** 30 greedy games of `cnn-preta-hb-reachreply__9501`, both
blocks computed side by side on every RL-moves-first decision (490 decisions, 30,897 candidate
hexes; distance and LOS planes are identical by construction):

| | Enemy facing same | `exp_to_rl` differs | mean abs diff (damage) | ≥ 2 damage | zero ↔ non-zero | `exp_to_opp` differs |
|---|---|---|---|---|---|---|
| all candidates with LOS | 56.8 % | 8.7 % | 0.34 (oracle mean 7.93) | 6.6 % | 0.4 % | 0.4 % |
| chosen destination | 53.0 % | 11.4 % | 0.26 (oracle mean 0.76) | 4.2 % | 3.6 % | 0.4 % |

The ghost's facing is wrong almost half the time, but torso twist hides it: the damage-to-me plane
moves on ~1 candidate in 11, always upward (the ghost faces the candidate, so it can always
shoot), and the damage-to-enemy plane essentially never. Against that the predictor's hex is wrong
on ~30 % of chosen destinations. One thing in the table argues the other way: the oracle policy
chooses hexes where the Hunchback's expected damage is 0.76 against 7.93 over all candidates — it
is reading exactly the plane the ghost perturbs, and on 3.6 % of its decisions (about one per
game) the ghost turns a "she cannot shoot me here" hex into one where she can.

**Prediction: the hex reading.** The facing / movement guess costs the oracle-trained policy
≤ 2 points, and the predicted-reply policy gains most of the gap when its hex is corrected. A
training arm whose predicted result is "no change" is not an experiment, so the row is run as two
eval-only arms on the existing checkpoints, and training is queued only if they disagree with
the prediction:

- **ghost** — the three ceiling checkpoints (`cnn-preta-hb-reachreply__950{1,2,3}`, 56.1) read
  `princess_reply_ghost` planes: Princess's hex, the ghost's facing / movement. The policy was
  trained on exact planes, so any drop is an *upper bound* on what a policy trained on the ghosted
  planes would lose (it could re-adapt; it could not do worse than ignore the difference).
- **oraclehex** — the three predicted-reply checkpoints (`cnn-preta-hb-pred__950{1,2,3}`, 50.0)
  get `predicted_reply_oracle_hex`: the block a perfect predictor would produce (Princess's hex,
  the same ghost rule they trained with). The policy trained with a 70 %-accurate block, so any
  gain is a *lower bound* on what a policy trained with a better predictor would gain.

Decision rule, on 2 × 1,000 deterministic greedy episodes per checkpoint (eval seeds 1 and 2, the
same episode streams as the 2026-11-11 records, so each eval is paired with its baseline):

1. **ghost ≥ 54.5 with every checkpoint ≥ 53.0** → the facing / movement guess is not where the
   ceiling's margin is; facing reading rejected, no training arm, no facing head.
   **ghost ≤ 52.0** → the oracle-trained policy depends on the exact exchange planes; that is
   either information or train / eval mismatch, and the 3-seed training arm (reach + reply +
   ghost) is then the experiment that separates them. In between: report as inconclusive and
   queue the training arm only if oraclehex is also short.
2. **oraclehex ≥ 53.0 (half the gap) with every checkpoint above its own baseline** → the hex
   is the margin and the existing policies can already use a better one: next is predictor
   accuracy (self-consistent / joint predictor row). **oraclehex ≤ 51.0** with ghost high → the
   predicted-reply policies have learned to discount the block, so a better predictor only pays
   after retraining; the self-consistent predictor experiment must retrain the policy, not swap
   the predictor under a frozen one.
3. **Controls.** `reachreply__9501` and `pred__9501` at eval seed 1 with no `--config` must
   reproduce their 2026-11-11 records (55.0 and 50.5) on the current code; a difference means the
   code drifted and the paired comparison is against the re-run, not the old record.

Both flags are opponent-specific diagnostics (they read Princess's reply) and never training
defaults; what they decide is the order of the opponent-agnostic predictor follow-ups.

## Setup

- Code: `princess_reply_ghost` (`megamek_gym/sim/reply.py`, `predict_replies(..., ghost=True)`)
  and `predicted_reply_oracle_hex` (`megamek_gym/sim/env.py`); tests in
  `tests/test_reply.py::TestGhostVariant` and `tests/test_pred_reply.py::TestOracleHex` (the
  ghost block equals the predicted-reply derivation at Princess's hex; the oracle-hex block equals
  `compute_pred_replies` under a perfect predictor).
- Configs: `configs/oracle_ghost/reachreply_ghost_eval.yaml` (the reachreply config +
  `princess_reply_ghost: true`), `configs/oracle_ghost/pred_oraclehex_eval.yaml` (the pred config
  + `predicted_reply_oracle_hex: true`); both set `cover_requires_los: false`, the reward the
  checkpoints trained with (affects the reported return only).
- Queue: `configs/queue_oracle_ghost.yaml` — 14 `kind: eval` entries (6 ghost, 6 oraclehex, 2
  controls), 1,000 deterministic episodes each. No training.
- Baselines: ceiling `cnn-preta-hb-reachreply__950{1,2,3}` 56.1 ± 1.2 (55.0 / 54.7 · 55.7 / 57.9 ·
  56.8 / 56.3); argmax `cnn-preta-hb-pred__950{1,2,3}` 50.0 ± 1.2 (50.5 / 48.8 · 51.5 / 50.9 ·
  50.3 / 48.3); reach on 42.7 ± 1.4.
- Local smoke: 40 episodes of each arm on the seed-9501 checkpoints ran clean (24 / 3 / 13 and
  22 / 3 / 15).

## Runs

Launched 2026-11-20 06:40 UTC on the box as inbox file `98-oracle-ghost.yaml`
(queue `queue__20261120_064031`, 8 lanes, 14 evals; the six ghost evals and the first two
oraclehex evals started at once).

- 08:00–08:02 UTC — `eval:` the six ghost evals and the two oraclehex evals of seed 9501 recorded
  (1 h 20 each, eight evals sharing the box).
- 09:01–09:02 UTC — `eval:` the remaining four oraclehex evals and the two controls recorded (1 h 00
  each); `inbox: 98-oracle-ghost.yaml -> done/`, 14 / 14 entries ok, queue wall 2 h 22. No host flags.

## Results

Greedy evaluation, `latest.pt`, `eval.py --deterministic --num-episodes 1000`, eval seeds 1 and 2
per checkpoint (six evals per arm); baselines are the 2026-11-11 records on the same episode streams.

| Arm | Win % (mean ± sd) | Per checkpoint 9501 · 9502 · 9503 (seed 1 / seed 2) | Draw % | Loss % | Rounds |
|---|---|---|---|---|---|
| reach + oracle reply (ceiling, 2026-11-11) | 56.1 ± 1.2 | 55.0 / 54.7 · 55.7 / 57.9 · 56.8 / 56.3 | 37.0 | 7.0 | 32.6 |
| **ghost** (same checkpoints, oracle hex, ghosted facing / movement) | **54.0 ± 1.8** | 52.3 / 51.7 · 53.9 / 54.6 · 54.8 / 56.7 | 38.0 | 7.9 | 32.5 |
| reach + predicted reply (argmax, 2026-11-11) | 50.0 ± 1.2 | 50.5 / 48.8 · 51.5 / 50.9 · 50.3 / 48.3 | 41.5 | 8.4 | 33.1 |
| **oraclehex** (same checkpoints, Princess's hex for the predictor's) | **53.0 ± 2.2** | 53.7 / 56.6 · 51.2 / 53.6 · 50.4 / 52.2 | 39.5 | 7.6 | 33.0 |

Per-checkpoint differences (mean of the two eval seeds): ghost −3.0 / −2.5 / −0.8; oraclehex
+5.5 / +1.2 / +2.0.

**Controls.** `reachreply__9501` and `pred__9501` at eval seed 1 without `--config` reproduce their
2026-11-11 records exactly on the current code (55.0, 73 losses, 377 draws → 55.0; 50.5 → 50.5), so
the comparisons above are paired against valid baselines.

**1. ghost — inconclusive by the rule (between 52.0 and 54.5).** 54.0 against 56.1: −2.1, about
2.3 SE of a 6,000-vs-6,000-game difference, with five of six evals below their paired baseline and
checkpoint 9501 (52.0) under the 53.0 per-checkpoint bar. The facing / movement guess is not free
to a policy trained on the exact planes, and the loss shows up as both more losses (7.0 → 7.9) and
more draws (37.0 → 38.0). It is an upper bound: a policy trained on the ghosted planes can only
re-adapt.

**2. oraclehex — at the bar, not over it.** 52.95 against 50.0: +3.0 (about 3.3 SE), every
checkpoint above its own baseline, five of six evals above their paired record; the mean is 0.05
under the pre-registered 53.0. Handing the frozen predicted-reply policies the right hex moves
them half-way to the ceiling with no retraining, and their W/L/D moves the oracle's way (draws
41.5 → 39.5, losses 8.4 → 7.6). It is a lower bound: these policies were trained with a block
that is wrong 30 % of the time. The gain is uneven (seed 9501 +5.5, the others +1.2 and +2.0),
i.e. how much a policy trusts the block varies by training seed.

**3. The two bounds fit together.** Of the 6.1 points between 50.0 and 56.1, the hex accounts for
at least 3.0 and the facing / movement guess for at most 2.1; the ≥ 1.0 left over is what
retraining on the better block would have to supply. The prediction (ghost costs ≤ 2, the hex is
most of the gap) holds in direction and roughly in size, but neither pre-registered bar is cleanly
met, so the verdict by the rule is inconclusive on both arms.

## Conclusion

**The remaining gap to the reply oracle is mostly the mispredicted hex, with a smaller part in the
guessed facing / movement state: the true hex is worth at least +3.0 to the existing
predicted-reply policies (50.0 → 53.0, no retraining), and the facing / movement guess costs the
oracle-trained policies at most 2.1 (56.1 → 54.0).** By the letter of the decision rule both arms
are inconclusive (ghost between its thresholds, oraclehex 0.05 under its bar), and the rule's
consequence for that case is followed: the oraclehex arm is not short, so the 3-seed training arm
is not queued. It could only tighten an upper bound that is already a third of the gap.

What this rules out: the distribution entry's alternative reading that "the oracle's remaining
edge is not in the hex at all". It also rules out the worry that the predicted-reply policies had
learned to ignore their block — they respond to a better hex immediately. What it does not settle
is how much hex accuracy is actually available: the predictor is at 0.70–0.71 online, and nothing
measured so far says whether 0.80 is reachable or what it would be worth.

Cost: 14 evals, 2 h 22 on the box, no training — against ~11 h of lanes for the training arm the
row proposed.

## Next steps

1. **How much is predictor accuracy worth, and how much is available?** Two checks, no policy
   training: (a) an eval-only dose-response on the `pred` checkpoints — replace the predictor's
   hex by Princess's with probability p on the decisions where it is wrong (effective accuracy
   0.70 → 0.80 → 0.90; the endpoints 50.0 and 53.0 are measured here) to see whether the gain is
   linear in accuracy or concentrated in a few decisions; (b) offline, the accuracy ceiling of
   `EnemyHexHead` on the pred policies' own states (more data, longer supervised fit, facing of
   the RL unit as input) — if it stalls at ~0.72 the predictor line is finished at 50.
2. **Self-consistent / joint predictor** (existing row) only if (1) shows ≥ 5 points of accuracy
   are available and worth ≥ 1.5 win points; it must retrain the policy (the leftover ≥ 1.0 above
   is adaptation), not swap predictors under a frozen one.
3. **Facing head — deprioritised.** At most 2.1 points, and only reachable after the hex is right.
4. **Privileged critic**, then **firing control**, unchanged from the backlog order.
