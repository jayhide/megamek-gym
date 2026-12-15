# Multi-board training (board pool, per-env assignment)

> **Bottom line** — *Multi-board training (board pool)* · kind `experiment` · verdict `inconclusive`
> **Q:** Does one policy trained over the four 16x17 boards recover the specialists' numbers and generalize to a held-out board?
> **A:** At 3M it recovers 42 to 49 % of the gap to specialists, just short of the bar; at 6M the Locust matches specialists (79.8) and scores 82.8 on unseen Grasslands. Downtown is not learned (Hunchback 8.4).

Date: 2026-11-14 · Status: concluded (2026-11-15)
Git: megamek-gym `2ce0b48` (+ this entry's commit), megamek `984a23338e`

**Note (2026-11-25) — Preta rider measured on the old sim:** the Preta had half its heat capacity (one PPC per round). The Preta / Downtown cell barely moves when the first seed is replayed on the corrected sim (15.6 → 17.2 %, draws 79 → 76 %), so the rider's reading is not reopened; the number is superseded. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

The cross-board transfer eval ([2026-11-14](2026-11-14-cross-board-transfer.md)) showed the reach-on
recipe learns the board it trains on: own-board mean 69.6 vs 47.3 off-board, and the best single
survey checkpoint per unit is 9–17 points below the per-board specialists on the same boards. The
architecture is not the limit (board size transfers for free), the training distribution is.

**Claim:** training one policy over a pool of boards closes most of that gap at the *same* total
step budget — the boards share most of what has to be learned (range, facing, cover, the opponent),
so 3M steps split over four boards should cost a few points per board against a specialist that had
3M on one, not the 9–17 a single-board policy loses.

**Predicted outcome** (3M steps, pool of the four 16×17 boards): in-pool mean about 5–6 below the
specialists for the Trebuchet (≈ 68 vs 73.6) and about 8 below for the Locust (≈ 72 vs 80.5), with
Downtown the weakest cell for both; Grasslands (held out, never trained on) at 70–75, above every
single-board transfer into it. The 6M arm adds 2–3 points in-pool. The Hunchback is the unit I am
least sure of (Downtown and Desert are standoff boards for it; it may learn to wait everywhere).

**Decision rule** (greedy win %, 2 × 1000 deterministic episodes per board, written before any run).
Per unit, let S = the specialists' mean over the four pool boards, B = the best single survey
checkpoint's mean over the same four boards, and M = the multi-board policy's mean over them:

| Unit | S (specialists) | B (best single: source) | Gap S − B | Confirm if M ≥ | Grasslands: specialist / best transfer from a pool board |
|---|---|---|---|---|---|
| Trebuchet TBT-5S | 73.6 | 64.2 (Desert Mtn 2) | 9.4 | 68.9 | 82.2 / 69.0 |
| Locust LCT-1V | 80.5 | 63.4 (Desert Mtn 2) | 17.1 | 72.0 | 81.5 / 70.1 |
| Hunchback HBK-4G | 65.7 | 53.1 (BattleForce 2) | 12.6 | 59.4 | 73.5 / 62.3 |

- **Confirmed**: M recovers at least half the gap (the "Confirm if" column) for the Trebuchet *and*
  the Locust, on both 3M seeds of each. Then `board_pool` is proposed as the recipe for the next
  BASELINES column (the default change itself is the user's decision).
- **Rejected**: M ≤ B + 2 for either unit on both seeds — one policy over four boards is no better
  than the best specialist used everywhere; the next step is capacity / budget, not the distribution.
- **Inconclusive**: in between, or the two seeds of a unit split. The 6M arm then says whether it is
  budget (6M ≥ the bar ⇒ rerun the recipe at a per-board-matched budget) or not.
- **Held-out board** (reported separately, does not gate the verdict): Grasslands ≥ the best
  single-board transfer into it means the pool generalizes beyond itself; below the *worst* flat-board
  transfer (Trebuchet 62.6, Locust 67.1) would mean the pool policy memorizes four boards.
- Seeds are reported individually; per-board cells too, since a mean can hide one collapsed board
  (Downtown).

## Setup

- **Code** (this commit): `board_pool: [boards]` in `MegaMekConfig` — env *i* of the training vector
  env plays `board_pool[i % len]` for the whole run (`board_for_env`, applied in
  `train_ppo.make_env`; the env sees a plain single-board config). All pool boards must share
  `board`'s dimensions, because the envs share one observation shape; that is why Grasslands 32×17
  is outside the pool and serves as the held-out board. Per-env rather than per-episode sampling is
  the minimal form: no change inside `Game`, and each rollout is an equal *step* share of the boards
  (38 envs → 10 / 10 / 9 / 9). Per-board training curves: `boards/<name>/rolling_win_pct`,
  `rolling_draw_pct`. Tests: `tests/test_board_pool.py`; local smoke (8 envs, 8k steps) trained on
  all four boards and its checkpoint evaluated on Grasslands.
- **Configs**: `configs/multiboard/` — each a copy of `configs/mirror_survey/<unit>_woodland.yaml`
  with `board_pool` = Woodland, Desert Mountain 2, BattleForce 2, City (Downtown), a new `exp_name`
  and, where noted, seed / `total_timesteps`. Nothing else changes (reach on, 38 envs, N/S zones,
  40 rounds).
- **Baselines** (by name): the 2026-11-12 survey runs `cnn-mir-<unit>-<board>-reach__9401__*`
  (own-board cells in [BASELINES.md](BASELINES.md), off-board cells in the transfer entry).

| Arm | Runs | Steps | What it decides |
|---|---|---|---|
| pool4, 3M — **decisive** | Trebuchet × seeds 9401, 9402; Locust × seeds 9401, 9402 | 3M (~6 h) | the verdict above: is a generalist nearly free at a matched budget? |
| pool4, 3M, third unit | Hunchback × seed 9401 | 3M | whether the result holds for the worst-transferring slow brawler (single seed: indicative only) |
| pool4, 6M — budget arm | Trebuchet, Locust × seed 9401 | 6M (~12 h) | separates "needs more steps" from "does not work" if the 3M arm is inconclusive; otherwise the size of the budget effect |
| rider: Preta / Downtown seed 9402 | `configs/multiboard/preta_downtown_s9402.yaml` (survey config, seed only) | 3M | BACKLOG row: is the 9.6 % (85 % draws) Downtown cell a collapsed seed? ≥ 27.8 (the Woodland policy's score there) ⇒ yes, the scoreboard cell changes; ≤ 15 with ≥ 70 % draws ⇒ the standoff is where training lands on this pairing |

- **Evals**: every multi-board checkpoint on all five survey boards with the target board's survey
  config (`eval.py --config configs/mirror_survey/<unit>_<board>.yaml`, 2 × 1000 deterministic
  episodes, seeds 1 and 2), chained with `after:` — 70 evals; the Preta run gets the standard two.
- **Queue**: `configs/queue_multiboard.yaml`, 8 training runs + 72 evals, 6M runs first. Eight lanes
  are full for ~6 h, then two lanes train while the 3M runs' evals drain; ~12–13 h end to end.

## Runs

<!-- dated progress lines from the watcher; table at close-out -->

- 2026-11-15 07:02 UTC — approved as written and dispatched as inbox file `95-multiboard.yaml`,
  queue `runs/queue__20261115_070239` (8 lanes): the two 6M runs, the five 3M multi-board runs and
  the Preta / Downtown rider all started together.
- 2026-11-15 12:29 UTC — `cnn-mb-hbk-pool4__9401` finished (5h26, 152 SPS, train win 57.4 %, rolling 70.0 %); its ten evals started.
- 2026-11-15 13:06 UTC — rider `cnn-mir-preta-downtown-reach__9402` finished (6h03, 137 SPS, train win 13.2 %, rolling 22.0 %).
- 2026-11-15 13:54–13:56 UTC — `cnn-mb-treb-pool4__9401` (6h51, 121 SPS, train win 59.6 %, rolling 72.0 %) and `cnn-mb-treb-pool4__9402` (6h53, 120 SPS, train win 60.3 %, rolling 72.0 %) finished.
- 2026-11-15 17:02–17:08 UTC — `cnn-mb-locust-pool4__9401` (10h11, 81 SPS, train win 55.3 %, rolling 66.0 %) and `cnn-mb-locust-pool4__9402` (10h12, 81 SPS, train win 55.5 %, rolling 76.0 %) finished.
- 2026-11-15 19:35 UTC — `cnn-mb-treb-pool4-6m__9401` finished (12h32, 132 SPS, train win 63.6 %, rolling 76.0 %).
- 2026-11-15 23:00 UTC — `cnn-mb-locust-pool4-6m__9401` finished (15h57, 104 SPS, train win 64.6 %, rolling 68.0 %); last training run of the queue.
- 2026-11-15 23:30 UTC — inbox file moved to `done/`: all 80 entries succeeded (8 training runs,
  72 evals).

| Run | Steps | Train h | SPS | Train win % | Rolling % |
|---|---|---|---|---|---|
| `cnn-mb-treb-pool4__9401__20261115_070245` | 3M | 6.9 | 121 | 59.6 | 72.0 |
| `cnn-mb-treb-pool4__9402__20261115_070247` | 3M | 6.9 | 120 | 60.3 | 72.0 |
| `cnn-mb-locust-pool4__9401__20261115_070251` | 3M | 10.2 | 81 | 55.3 | 66.0 |
| `cnn-mb-locust-pool4__9402__20261115_070256` | 3M | 10.2 | 81 | 55.5 | 76.0 |
| `cnn-mb-hbk-pool4__9401__20261115_070259` | 3M | 5.4 | 152 | 57.4 | 70.0 |
| `cnn-mb-treb-pool4-6m__9401__20261115_070240` | 6M | 12.5 | 132 | 63.6 | 76.0 |
| `cnn-mb-locust-pool4-6m__9401__20261115_070243` | 6M | 16.0 | 104 | 64.6 | 68.0 |
| `cnn-mir-preta-downtown-reach__9402__20261115_070301` (rider) | 3M | 6.0 | 137 | 13.2 | 22.0 |

The Locust runs took 10 h, not the ~6 h budgeted in Setup: Locust games are short and step-cheap
per game but slow per step in the survey too (55–80 SPS there). The queue ran 16.5 h end to end.

## Results

Cells are greedy win % (draw share, mean rounds), 2 × 1000 deterministic episodes (eval seeds 1 and
2) on the target board's survey config. "Pool mean" is over the four trained boards; "gap
recovered" is (M − B) / (S − B) from the decision-rule table. Specialist rows are the survey's
per-board checkpoints (five different policies); every other row is one policy.

#### Trebuchet TBT-5S

| Policy | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Pool mean | Gap recovered | Grasslands (held out) |
|---|---|---|---|---|---|---|---|
| Specialists (S) | 82.7 | 77.2 | 88.3 | 46.3 (35 % d) | 73.6 | — | 82.2 |
| Best single: Desert (B) | 70.9 | 77.2 | 61.5 | 47.2 | 64.2 | — | 65.6 (best transfer 69.0) |
| pool4 3M, seed 9401 | 78.2 (1 % d, 8 r) | 72.8 (1 % d, 10 r) | 82.6 (1 % d, 9 r) | 40.5 (34 % d, 19 r) | **68.5** | 46 % | 69.5 |
| pool4 3M, seed 9402 | 79.0 (0 % d, 8 r) | 71.5 (1 % d, 10 r) | 83.5 (0 % d, 8 r) | 40.9 (35 % d, 19 r) | **68.7** | 48 % | 69.1 |
| pool4 6M, seed 9401 | 81.0 (1 % d, 8 r) | 74.0 (2 % d, 10 r) | 86.0 (1 % d, 9 r) | 42.4 (34 % d, 19 r) | **70.9** | 71 % | 73.4 |

#### Locust LCT-1V

| Policy | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Pool mean | Gap recovered | Grasslands (held out) |
|---|---|---|---|---|---|---|---|
| Specialists (S) | 87.3 | 79.9 | 78.5 | 76.4 (13 % d) | 80.5 | — | 81.5 |
| Best single: Desert (B) | 78.6 | 79.9 | 74.5 | 20.7 | 63.4 | — | 70.1 (the best transfer) |
| pool4 3M, seed 9401 | 78.4 (0 % d, 11 r) | 76.9 (0 % d, 11 r) | 77.7 (0 % d, 11 r) | 49.6 (21 % d, 16 r) | **70.6** | 42 % | 69.6 |
| pool4 3M, seed 9402 | 79.0 (0 % d, 11 r) | 77.5 (0 % d, 11 r) | 78.2 (0 % d, 11 r) | 52.2 (20 % d, 16 r) | **71.7** | 49 % | 70.0 |
| pool4 6M, seed 9401 | 85.2 (1 % d, 10 r) | 86.4 (1 % d, 10 r) | 85.6 (0 % d, 10 r) | 62.0 (13 % d, 14 r) | **79.8** | 96 % | 82.8 |

#### Hunchback HBK-4G (one seed)

| Policy | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Pool mean | Gap recovered | Grasslands (held out) |
|---|---|---|---|---|---|---|---|
| Specialists (S) | 75.5 | 75.5 (10 % d) | 80.6 | 31.2 (48 % d) | 65.7 | — | 73.5 |
| Best single: BattleForce 2 (B) | 65.7 | 39.5 | 80.6 | 26.7 | 53.1 | — | 60.6 (best transfer 62.3) |
| pool4 3M, seed 9401 | 71.8 (1 % d, 8 r) | 57.0 (25 % d, 18 r) | 76.5 (1 % d, 8 r) | 8.4 (85 % d, 35 r) | **53.4** | 2 % | 63.5 |

#### Rider: Preta / Downtown, second training seed

| Run | Greedy win % (per eval seed) | Draws | Rounds |
|---|---|---|---|
| seed 9401 (survey) | 9.6 (10.6 / 8.5) | 85 % | 37 |
| seed 9402 | 23.8 (23.0 / 24.5) | 63 % | 34 |
| Woodland policy on Downtown (transfer) | 27.8 | 26 % | 25 |

**Against the decision rule**

- **3M arm (decisive): inconclusive.** All four seeds sit between "rejected" (B + 2: Trebuchet 66.2,
  Locust 65.4) and the confirm bar, just under it: Trebuchet 68.5 / 68.7 vs 68.9, Locust 70.6 / 71.7
  vs 72.0 — 42–49 % of the gap, where the rule asked for half. The seeds of each unit agree to within
  1.1 points, so this is where the 3M recipe lands, not noise around the bar. The prediction
  (≈ 68 and ≈ 72) was right in size; the bar was set where the prediction was.
- **6M arm: above the bar for both units, so by the rule the shortfall is budget.** Trebuchet 70.9
  (71 % of the gap), Locust 79.8 (96 %; 0.7 below the specialists' mean). One training seed each —
  the 3M seeds' agreement makes a 9-point seed fluke for the Locust unlikely, but the 6M number is
  a single run and is reported as that.
- **Held-out Grasslands.** At 3M the pool policies equal the best single-board transfer and no more
  (69–70 vs 69.0 / 70.1). At 6M they pass it: Trebuchet 73.4 (specialist 82.2), and the Locust 82.8
  on a board it never saw — above the Grasslands specialist's 81.5.

**Other observations**

- **The Locust's 6M policy beats two 3M specialists on their own boards** (Desert 86.4 vs 79.9,
  BattleForce 2 85.6 vs 78.5) and is within 2 of the third (Woodland 85.2 vs 87.3). So part of the
  3M → 6M gain is not "the pool needs more steps" but "the Locust recipe is not converged at 3M":
  the specialists are a 3M bar, and no 6M specialist exists to say how much of the +9 is the pool.
  The Trebuchet's smaller gain (+2.3) is consistent with a recipe that is closer to converged at 3M.
- **Downtown is the cell the pool does not learn.** Every pool policy is furthest from its specialist
  there: Trebuchet 40–42 vs 46.3 (same 34 % draws), Locust 50–62 vs 76.4, and the Hunchback
  collapses to 8.4 with 85 % draws against the specialist's 31.2 — the never-met standoff of the
  2026-11-13 diagnosis, now learned as the policy's Downtown behaviour while it plays the open
  boards normally (72 / 77 on Woodland / BattleForce 2). Without Downtown the 3M pool policies are
  3–6 below the specialists on the three open boards (Trebuchet 77.9 / 78.0 vs 82.7; Locust 77.7 /
  78.2 vs 81.9).
- **Hunchback: at the best-single level (53.4 vs 53.1), i.e. "rejected" for this unit on one
  seed**, but the mean hides the structure: Downtown (−23) and Desert (57.0 with 25 % draws vs 75.5)
  carry the whole loss; the two boards with vertical structure are where a slow brawler learns to
  wait when its steps are shared.
- **Preta / Downtown** lands between the two thresholds set for it (≥ 27.8 "collapsed seed",
  ≤ 15 "standoff is where training lands"): 23.8 with 63 % draws. The cell is seed-sensitive (9.6 vs
  23.8) and both seeds are mostly draws; the scoreboard number is better read as "10–24, draw-bound"
  than as either value.

## Conclusion

Multi-board training works, and at a matched 3M budget it is not free: one policy over four boards
recovers just under half of the gap between the best single-board policy and the per-board
specialists (inconclusive by the pre-registered bar, on four agreeing seeds), and on a held-out
board it is no better than the best single-board transfer. With twice the steps it clears the bar
for both units — the Trebuchet at 71 % of the gap, the Locust level with its specialists on the pool
and above the specialist on a board it never saw — so the 3M shortfall is a budget effect, with the
caveats that the 6M arm is one seed per unit and that the Locust's specialists are themselves
visibly unconverged at 3M. What the pool does **not** fix is Downtown: it is the weakest cell of
every pool policy and the Hunchback's pool policy stops fighting there altogether. That is the
standoff the Downtown entries already attributed to firing control / melee, not a multi-board
problem, but sharing steps makes it worse for slow units.

For the Project Goal this is the first policy that is close to board-general for a unit (Locust 6M:
62–86 on five boards, mean 80.4, vs the best single survey checkpoint's 64.8). Whether `board_pool`
at 6M becomes the recipe for the next BASELINES column is the user's decision; the evidence for it
is one seed per unit at 6M.

## Next steps

1. **Replicate the 6M result and separate pool from budget** (new BACKLOG row). Question: is the
   6M number a seed, and is the +9 for the Locust the pool or just more steps? Cheapest decisive
   arms: a second 6M pool seed for the Trebuchet and the Locust (9402), plus two 6M *specialists*
   for the Locust (Desert and BattleForce 2, the cells the pool policy beat). If the 6M specialists
   also gain ~7, the pool costs what it did at 3M and the comparison should be made at a matched
   per-board budget; if they do not, the pool itself is helping (shared experience across boards).
2. **Why training lands on waiting on Downtown** (BACKLOG row rewritten; see the follow-up below —
   the units are not blocked in and a scripted walk-forward bot out-scores the trained Hunchback, so
   the standoff is a learned policy, cause not yet established).
3. **`board_pool` as the next BASELINES column** (user decision): all six units at the chosen budget
   over the four 16×17 boards, evaluated on five. Wait for step 1 so the budget is chosen on two
   seeds.
4. Grasslands in the pool (padding, or per-episode sampling) is *not* urgent: the held-out board is
   already at specialist level for the Locust at 6M, so mixed sizes buy little until more boards
   exist.


## Follow-up 2026-11-15: are the Downtown units blocked in?

Asked after close-out: is the standoff pathing, units physically unable to reach each other, or a
choice? Two ad-hoc checks on the sim (no training; scripts not checked in), Hunchback mirror on
Downtown with the survey config, env seeds 1000+:

- **Reachability.** 133 of Downtown's 272 hexes are buildings, and the Hunchback's legal moves never
  end in one (the closure of its legal destinations over any number of turns is 136 hexes, the
  streets plus 3). The streets are one connected component: the closure from every RL start hex is
  the same 136 hexes and contains 19 of the 22 opponent start hexes, and the opponent's closure
  contains every RL start hex. **Nobody is walled in.**
- **Options vs choice in the pool Hunchback's games** (60 greedy games: 4 W / 3 L / 53 D, 51 draws
  with no damage). In those 51 games the agent has ~13 legal destination hexes per decision, could
  close from 7.5 to 5.9 hexes on an average turn, and stays in its hex on 82 % of decisions (91 %
  after round 10); a destination with line of sight to the enemy exists on only 4 % of decisions.
  Princess is static between 93 % of the agent's decisions. Both sides park out of sight.
- **Counterfactual: a scripted unit that always moves to the legal destination nearest the enemy by
  street distance** (200 games each, Princess opponent):

| Pairing | Scripted walk-forward W / L / D | First damage (round) | Trained specialist (greedy) | Pool policy (greedy) |
|---|---|---|---|---|
| Hunchback / Downtown | 44.5 / 40.5 / 15.0 | 2.8 | 31.2 (48 % d) | 8.4 (85 % d) |
| Trebuchet / Downtown | 46.0 / 52.0 / 2.0 | 2.6 | 46.3 (35 % d) | 40.5–42.4 (34 % d) |
| Hunchback / Woodland (control) | 42.0 / 57.0 / 1.0 | 2.0 | 75.5 | 71.8 |

Contact is reachable in under three rounds with the existing one-path-per-hex move enumeration, so
this is **not pathing and not a blocked board**. Forcing contact is roughly a coin flip against
Princess, which on Downtown is *better* than the trained Hunchback policies (44.5 vs 31.2 / 8.4)
and equal to the trained Trebuchet with the draws gone. The standoff is therefore a learned policy
that is worse than a trivial script, i.e. a training failure on this board rather than a limit of
movement-only play. **Not established:** why training lands there (candidates: early in training
contact mostly loses and a draw costs −0.5 against −1, and once the policy hides there is no signal
out of line of sight; or the half-board of building hexes the unit cannot enter) and whether
building demolition by weapons fire exists in the sim. The earlier attribution of the Downtown draws
to "firing control + melee" (2026-11-14 horizon entry) is not supported by this check.
