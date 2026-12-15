# Distribution-carrying predicted-reply planes on Preta vs Hunchback (Woodland)

> **Bottom line** — *Distribution-carrying predicted-reply planes* · kind `experiment` · verdict `rejected`
> **Q:** Is the gap from the argmax predicted-reply arm (50.0) to the oracle (56.1) the decisions where the block asserts a wrong hex?
> **A:** No: carrying the predictor's uncertainty scored 50.4 (expectation over top hexes) and 49.4 (confidence plane) vs 50.0 for argmax, same win/loss/draw. Hedging a wrong hex buys nothing.

Date: 2026-11-11 → 11-12 · Status: done — **rejected: neither form of the predictor's uncertainty beats the argmax planes (expect 50.4 ± 2.3, conf 49.4 ± 1.4 vs argmax 50.0 ± 1.2)**
Git: megamek-gym `d5d7ce2`, megamek `840699c` (no Java changes)

**Note (2026-11-25) — numbers superseded, not re-measured:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. The argmax predicted-reply and oracle arms this is measured against replay at 82.0 and 86.5 % on the corrected sim (50.0 and 56.1 here); the `expect` / `conf` checkpoints were not replayed. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

The predicted-reply channels ([2026-11-11](2026-11-11-predicted-reply-channels.md))
recover 54 % of the reply oracle's gain on Preta vs Hunchback: 50.0 ± 1.2 greedy
vs reach-on 42.7 ± 1.4 vs the reach + oracle ceiling 56.1 ± 1.2. The entry's
reading of the remaining 46 %: the frozen predictor names the right enemy hex on
~70 % of chosen destinations (`charts/pred_reply_acc` 0.70–0.71, against 0.74 at
its source, so state drift is not the limit), and on the other ~30 % the four
planes are *confidently wrong* — the block asserts one hex's distance / LOS /
expected exchange as if it were certain, which the robustness probe
([2026-11-10](2026-11-10-reply-robustness.md)) showed an oracle reader pays for.

This experiment carries the predictor's uncertainty into the block instead of
discarding it, two ways (`predicted_reply_mode`, `megamek_gym/sim/pred_reply.py`;
the argmax behaviour is unchanged as the default):

- **`expect`** — the expectation of the four planes over the predictor's
  masked softmax, restricted to its `predicted_reply_top_k: 5` most likely
  hexes (weights below 1 % dropped, renormalised). A wrong top-1 guess is
  hedged by the planes at the other likely hexes: the distance plane becomes
  the expected distance, the LOS plane the probability of LOS, the exchange
  planes the expected exchange under the predictor's belief. Same 40-channel
  layout as the argmax arm. Measured on the frozen predictor under the trained
  pred policy (20 greedy games, 19.6k candidate hexes): top-1 carries 0.66 of
  the mass on average (0.73 at chosen destinations), top-3 0.91, top-5 0.965;
  the 1 % floor keeps ~4.8 hexes per candidate on average, so the ghost /
  exchange work is ~4× the argmax arm's (measured ~1.45× the argmax env step
  under a random policy; fewer hexes survive the floor as the policy sharpens).
- **`conf`** — the argmax planes plus a fifth plane with the top-1 probability
  (1.0 on moves-second rounds, where the hex is known), so the policy can
  discount an uncertain prediction itself. 41 channels; the predictor's cost
  is unchanged.

Both arms use the same frozen predictor as the argmax arm
(`cnn-preta-hb-auxc05__9503`), the same reach-on recipe and seeds, so the
only difference from the argmax arm is what the block carries of the
predictor's distribution. The online-accuracy diagnostic (`pred_reply_acc`)
still tracks the argmax hex in every mode.

Expectations, judged on 2,000 seeded greedy episodes per checkpoint
(`eval.py --deterministic`, seeds 1 and 2, `latest.pt` = update 616), against
the argmax arm (50.0 ± 1.2, per-eval range 48.3–51.5) and the ceiling (56.1 ± 1.2):

1. **`expect` vs argmax.** Pre-registered bar: **mean ≥ 52.0 over the six evals
   (at least a third of the remaining 6.1-point gap to the ceiling) with every
   eval above the argmax arm's mean (50.0)** → hedged planes become the
   recommended form of the recipe. A null (≤ 51.0) says the loss on the 30 %
   is not hedgeable by averaging — the planes at the wrong hexes are not
   informative enough, or the policy already discounts them — and the next
   lever is predictor accuracy (self-consistent / joint training, facing and
   movement state in the prediction). In between: inconclusive, repeat with
   more seeds only if the W/L/D signature moves.
2. **`conf` vs argmax.** Same bar. It is the cheaper of the two and tests
   whether a scalar confidence is enough for the policy to do the hedging
   itself; if `expect` meets the bar and `conf` does not, the derivation
   (planes at the alternative hexes) is what matters, not the uncertainty as
   such.
3. **`charts/pred_reply_acc`** should sit at 0.70–0.71 in both arms (same
   predictor, similar state distribution); a visible departure means the
   policy under the new block visits different states, which is itself a
   result to note.
4. **W/L/D signature.** The oracle converts draws (48.5 → 37.0 reach → ceiling);
   the argmax arm sits halfway (41.5). A hedged block that works should move
   draws further toward 37 with losses flat (8.5 → 7.0).
5. **Cost.** `expect` ~1.45× the argmax step (≈ 10 h for 3M steps at 6 lanes),
   `conf` ≈ the argmax arm (≈ 7 h).

## Setup

- Configs: `configs/predexp_preta_s{1,2,3}.yaml` (`predicted_reply_mode: expect`,
  `predicted_reply_top_k: 5`) and `configs/predconf_preta_s{1,2,3}.yaml`
  (`predicted_reply_mode: conf`): the 2026-11-11 pred configs
  (`enemy_reach_channels: true`, `predicted_reply_channels:
  runs/cnn-preta-hb-auxc05__9503__20261110_182605/checkpoints/latest.pt`,
  `aux_enemy_coef: 0`, seeds 9501–9503, 616 updates of 38 envs × 128 steps,
  `gamma 0.9`, `vf_coef 0.25`, `ent_coef 0.05`, expected-damage reward,
  40-round cap) plus the one mode flag.
- Queue: `configs/queue_pred_dist.yaml`, run on the box through the inbox
  (8 lanes: 6 training runs + 2 lanes for the chained evals; `expect` runs
  listed first). Each run carries two dependent evals
  (`eval.py --deterministic --num-episodes 1000`, seeds 1 and 2).
- Baselines (no new controls): argmax = `cnn-preta-hb-pred__950{1,2,3}`
  (50.0 ± 1.2); ceiling = `cnn-preta-hb-reachreply__950{1,2,3}` (56.1 ± 1.2);
  reach on = `cnn-preta-hb-reach__950{1,2,3}` (42.7 ± 1.4).
- Tests: `tests/test_pred_reply.py::TestModes` (the `expect` block equals the
  weighted mixture of the argmax path's per-hex planes over the predictor's
  top-k with the 1 % floor, and the argmax block at top-k 1 / on moves-second
  rounds; the `conf` block is the argmax block plus the top-1 softmax
  probability, 1.0 when the hex is known; both keep the argmax hex as the
  diagnostic; `encode_game` parity; a 41-channel policy loads from its
  checkpoint config) plus config validation and layout. Smoke: 4-env local
  runs of both modes through `train_queue.py` (see Runs).

## Runs

Launched 2026-11-11 18:04 UTC on the box as inbox file `80-pred-dist.yaml` (8 lanes):
the three `expect` runs started at once (`cnn-preta-hb-predexp__950{1,2,3}`, 18:04:30–36 UTC),
the three `conf` runs behind them; two lanes free for the chained evals. Expected ~10 h for the
`expect` arm (~1.45× the argmax arm's 7 h 00 at 6 lanes), ~7 h for the `conf` arm, plus ~1 h of evals.
Local smoke beforehand: 4-env runs of both modes through `train_queue.py` (4 updates each,
`charts/pred_reply_acc` 0.41–0.56 under a near-random policy, as the argmax arm's smoke).

Progress log (box clock, UTC):

- 18:04–18:05 — all six lanes started within 16 s (`predexp` 18:04:30–36, `predconf` 18:04:39–46).
- 18:35 — all 6 lanes at 6.7–7.0 % (update 41–43/616), no flags (RAM 25/125 GB, load 49/32). SPS:
  `expect` 109 on all three seeds, `conf` 112–115 — against 115–117 for the argmax arm at the same
  point, so the `expect` block costs only ~5 % more per step as deployed (the 1 % floor drops most
  alternative hexes once the predictor is confident; the 1.45× local estimate was under a random
  policy), not the 1.45× planned. Both arms ETA ~7 h (≈ 01:10–01:30 UTC). `charts/pred_reply_acc`
  0.47–0.49 at the first update → 0.60–0.65 at update ~42 on every seed, the argmax arm's curve
  (0.46–0.47 → 0.62–0.64 at update ~48): the same predictor sees the same states so far. Entropy
  3.1–3.3, EV 0.35–0.39 (argmax arm at this point: 2.9–3.1, 0.42–0.44 — within the usual spread).
- 21:36 — `expect` at 47.4–47.6 % (update 292–293), `conf` at 49.2–49.5 % (update 303–305); no flags
  (RAM 26/125 GB, load 47/32). ETA `conf` ~01:12 UTC, `expect` ~01:30 UTC. `charts/pred_reply_acc`
  (last 10 updates) 0.64–0.67 on all six seeds; entropy 2.3–2.6, EV 0.51–0.54, rolling training win
  rate 25–26 % on every seed — the two arms are indistinguishable from each other and from the argmax
  arm's trajectory so far (the stochastic training policy hid the greedy gap there too).
- 01:09–01:11 — `finished:` all three `conf` runs completed (7 h 04 – 7 h 06, SPS 116–117; cumulative
  training win rate 31.9–32.3 % — the argmax arm's 31.9–32.4 %); four of their six chained greedy
  evals started at once, the other two wait for a lane. `expect` runs at 95 % (ETA ~01:30 UTC).
- 01:31–01:35 — `finished:` all three `expect` runs completed (7 h 27 – 7 h 31, SPS 110–111: 1.07× the
  argmax arm's wall, not the 1.45× planned; cumulative training win rate 32.1–32.9 %). Final
  `pred_reply_acc` (last 20 updates) 0.69–0.71 in both arms — the argmax arm's 0.70–0.71, as expected
  (3). All twelve chained greedy evals are queued; eight lanes run them (~2 h each with the box full,
  as on 2026-11-11), the last four start as lanes free.

| Run | Seed | Updates | Games | Train win % | Wall | SPS | Final pred_reply_acc | Final entropy | Final EV |
|---|---|---|---|---|---|---|---|---|---|
| cnn-preta-hb-predexp__9501 | 9501 | 616 | 90,986 | 32.9 | 7 h 30 | 110 | 0.71 | 1.81 | 0.60 |
| cnn-preta-hb-predexp__9502 | 9502 | 616 | 90,951 | 32.4 | 7 h 28 | 111 | 0.70 | 1.83 | 0.57 |
| cnn-preta-hb-predexp__9503 | 9503 | 616 | 90,876 | 32.1 | 7 h 31 | 110 | 0.69 | 1.89 | 0.58 |
| cnn-preta-hb-predconf__9501 | 9501 | 616 | 91,056 | 32.3 | 7 h 04 | 117 | 0.69 | 1.93 | 0.58 |
| cnn-preta-hb-predconf__9502 | 9502 | 616 | 90,995 | 31.9 | 7 h 07 | 116 | 0.71 | 1.98 | 0.57 |
| cnn-preta-hb-predconf__9503 | 9503 | 616 | 91,438 | 32.2 | 7 h 07 | 117 | 0.70 | 1.92 | 0.58 |

Train win % is the cumulative training win rate (stochastic policy); accuracy / entropy / EV are
means over the last 20 updates. SPS at 6 training lanes of 8 on the box; the argmax arm ran 118–119
SPS (7 h 00) under the same load, the reach-on runs 159–160.
- 03:40–03:48 — `eval:` five of the six `conf` evals recorded (1,000 greedy games each, 2 h 30 – 2 h 35
  with eight evals sharing the box): 9501 49.6 / 48.0 %, 9502 47.7 %, 9503 51.6 / 49.3 % — mean 49.2 ± 1.6,
  inside the argmax arm's 48.3–51.5 band and below its 50.0 mean; the `conf` arm is a null against the
  bar (≥ 52.0, every eval above 50.0). W/L/D 49.2 / 9.0 / 41.7 and 33.1 rounds: the argmax arm's
  signature (50.0 / 8.5 / 41.5, 33.1). The sixth `conf` eval and the six `expect` evals are running
  (the `expect` evals were at episode ~730 at 03:37).
- 04:13–04:15 — `eval:` the first three `expect` evals recorded (2 h 39 each): 9501 51.7 / 51.2 %,
  9502 52.9 % — mean 51.9, every one above the argmax arm's mean (50.0) and above four of its six
  evals; losses 7.0–7.8 % against the argmax arm's 8.5 % (draws 39.5–41.3 %, 33.0 rounds). On the bar's
  edge (≥ 52.0); the remaining three `expect` evals (at episode ~150 at 04:07) decide it, ~05:15 UTC.
- 04:59–05:01 — `eval:` the last four evals recorded (1 h 13 – 1 h 21 with four lanes): `expect` 9502
  seed 2 46.3 %, 9503 49.1 / 51.0 %; `conf` 9502 seed 2 50.0 %. Both arms complete: `expect` 50.4 ± 2.3,
  `conf` 49.4 ± 1.4. Queue wall 10 h 57 (18:04 → 05:01 UTC). No host flags at any tick.

## Results

Greedy evaluation, `latest.pt` (update 616), `eval.py --deterministic --num-episodes 1000`,
seeds 1 and 2 per run (six evals per arm; the baseline arms re-counted from the same kind of records):

| Arm | Channels | Win % (mean ± sd) | Per run (seed 1 / seed 2) | Draw % | Loss % | Rounds | Δ vs argmax |
|---|---|---|---|---|---|---|---|
| reach on (2026-11-10) | 36 | 42.7 ± 1.4 | 42.2 / 44.5 · 40.7 / 42.0 · 43.9 / 42.8 | 48.5 | 8.8 | 33.7 | −7.3 |
| **argmax** (2026-11-11, reach + predicted reply) | 40 | **50.0 ± 1.2** | 50.5 / 48.8 · 51.5 / 50.9 · 50.3 / 48.3 | 41.5 | 8.4 | 33.1 | 0 |
| **expect** (planes' expectation over top-5) | 40 | **50.4 ± 2.3** | 51.7 / 51.2 · 52.9 / 46.3 · 49.1 / 51.0 | 41.9 | 7.8 | 33.2 | +0.4 |
| **conf** (argmax planes + top-1 probability) | 41 | **49.4 ± 1.4** | 49.6 / 48.0 · 47.7 / 50.0 · 51.6 / 49.3 | 41.9 | 8.8 | 33.2 | −0.6 |
| reach + oracle reply (ceiling, 2026-11-11) | 40 | 56.1 ± 1.2 | 55.0 / 54.7 · 55.7 / 57.9 · 56.8 / 56.3 | 37.0 | 7.0 | 32.6 | +6.1 |

**1. `expect` vs argmax — null.** 50.4 ± 2.3 vs 50.0 ± 1.2: +0.4, well inside one SE of the
difference (~1.0). The bar (mean ≥ 52.0, every eval above 50.0) fails on both counts: two of the six
evals are below 50.0 (46.3, 49.1). The arm's spread is the widest of the five (sd 2.3): the 9502
checkpoint scores 52.9 on eval seed 1 and 46.3 on seed 2, a 6.6-point gap between two 1,000-game
greedy evals of the same policy where every other checkpoint in the table sits within 2.6 — that
checkpoint's greedy play is unusually sensitive to the deployment / dice stream, not a property of
the arm (its sibling seeds are 51.2–51.7 and 49.1–51.0). Losses are the only margin that moves
(7.8 % vs 8.4 %, ~6 games per 1,000, ~1.3 SE): if the hedged planes do anything, it is to avoid a few
exchanges the asserted planes walk into, and it is too small to count.

**2. `conf` vs argmax — null.** 49.4 ± 1.4 vs 50.0 ± 1.2: −0.6, with the argmax arm's W/L/D to the
decimal (draws 41.9 vs 41.5, losses 8.8 vs 8.4). A scalar confidence next to the asserted planes
changes nothing: the policy either cannot use it to discount the planes or has nothing to gain by
doing so.

**3. `charts/pred_reply_acc`** ends at 0.69–0.71 in both arms, the argmax arm's 0.70–0.71 — the same
predictor sees the same state distribution; the arms differ only in what the block carries.

**4. W/L/D signature.** Draws 41.5 / 41.9 / 41.9 and rounds 33.1 / 33.2 / 33.2 across argmax /
expect / conf: all three sit at the same point between reach-on (48.5) and the ceiling (37.0). Carrying
the distribution did not move the policy toward the oracle's draw conversion at all.

**Cost.** `expect` ran 110–111 SPS against 118–119 for argmax (7 h 30 vs 7 h 00): ~1.07× per step as
deployed, far below the 1.45× measured under a random policy, because the 1 % floor drops most of the
alternative hexes once the predictor is confident on the trained policy's states (top-1 mass 0.73 at
chosen destinations). `conf` ran at the argmax arm's cost (116–117 SPS).

## Conclusion

**Carrying the predictor's uncertainty into the predicted-reply block does not recover any of the
remaining gap to the oracle: the planes' expectation over the top-5 hexes scores 50.4 ± 2.3 and the
argmax planes plus a confidence plane 49.4 ± 1.4, against 50.0 ± 1.2 for the argmax planes and
56.1 ± 1.2 for the oracle on the same layout.** Both pre-registered bars fail; `predicted_reply_mode`
stays available as an ablation switch and `argmax` remains the recipe's form.

This rejects the previous entry's reading of its own 46 % shortfall — that the planes are
"confidently wrong" on the ~30 % of decisions where the predicted hex is wrong and that hedging them
would help. Two forms of hedging, one that replaces the asserted planes by their expectation and one
that lets the policy do the discounting, both land on the argmax arm's number with the argmax arm's
W/L/D signature. So the loss on the mispredicted decisions is not of the kind an expectation fixes:
either the predictor's alternatives are no better than its top guess on exactly those decisions (its
errors are concentrated where the enemy's choice is genuinely close and the planes at the runner-up
hexes say the same thing), or the oracle's remaining edge is not in the hex at all. The second reading
has a concrete candidate: the oracle takes the enemy's *facing and movement state* from Princess's
actual path, while the predicted-reply block guesses both (facing toward the candidate, cheapest
move), and both feed the two exchange planes directly through the to-hit and arc computations. That
guess is shared by every predicted-reply form and is the one part of the derivation this experiment
did not touch.

The same conclusion sets the order of the follow-ups. Before investing in predictor accuracy (a
self-consistent or jointly trained head, the previous entry's next step), measure how much of the
ceiling survives the ghost guess: an oracle arm whose planes are computed at Princess's actual hex but
with the ghosted facing / movement state. If that arm drops from 56.1 toward 50, the gap is the
facing / movement guess and the predictor should predict those too (or the block should carry an
expectation over facings); if it stays at 56.1, the gap is the 30 % of wrong hexes after all, in a way
only a better predictor fixes.

## Next steps

1. **Oracle hex, ghosted facing / movement.** A `princess_reply_channels` variant that takes the hex
   from Princess's reply but the facing and movement state from the predicted-reply block's ghost
   rule. Same recipe; isolates how much of the +6.1 ceiling margin is the hex and how much the
   exchange planes' facing / movement input. Cheap (the oracle path exists), decides between the
   two readings above.
2. **Self-consistent / joint predictor** (previous entry's step 2), only if (1) says the hex is what
   matters; then also predict the enemy's facing (a second head over 6 classes) so the ghost's
   facing comes from the data too.
3. **`predicted_reply_mode` stays `argmax`**; `expect` and `conf` are ablation switches.
4. **Privileged critic**, then **firing control** (the backlog order) — both from the reach +
   predicted-reply recipe at 50.0.
