# Woodland mirror baseline + Preta vs Hunchback range-management testbed

> **Bottom line** — *Woodland mirror baseline and Preta vs Hunchback testbed* · kind `experiment` · verdict `measured`
> **Q:** What is a clean 3-seed Woodland mirror baseline, and is Preta vs Hunchback a sharper testbed for the oracle and cloning line?
> **A:** Woodland mirror reference 78.8 % greedy. The Preta learns a 34-round dance drawing about 50 % because shaping out-earns a win: a testbed for the reward objective, not for cloning.

Date: 2026-10-07 · Status: concluded
Git: megamek-gym `4b063cb` (configs added in the concluding commit), megamek `840699c` (no Java changes)

**Note (2026-11-25) — Preta numbers superseded, Preta conclusion in doubt:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. The ~50 % draw plateau found here is that rule error: the later checkpoints of this pairing, replayed on the corrected sim without retraining, draw 24 % (reach), 14 % (predicted reply) and 10 % (oracle reply) and win 73 / 82 / 87 %. The Woodland mirror (Trebuchet) half of this entry is unaffected. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

Two things in one overnight queue:

1. **Woodland mirror baseline.** Every September experiment ran on Desert
   Mountain 2 (Trebuchet mirror) or Woodland vs-Hunchback; the only Woodland
   *mirror* runs on the current recipe were the shaping-battery control arms
   (`reward_mode: actual`). A clean 3-seed Woodland mirror on the current
   defaults (expected reward, `vf_coef` 0.25, `gamma` 0.9, no obs
   normalization, `randomize_start`) is needed as the guard matchup for the
   static-channel ablation and as the reference for anything else on
   Woodland. No hypothesis beyond "lands near the September controls (end
   sampled ~65)".

2. **Preta vs Hunchback as a sharper decision testbed.** Every weapon on the
   Trebuchet, Hunchback, Jenner and Locust sits on the 3/6/9 bracket (plus
   1/2/3 small lasers / MGs), so hex choice in the existing setups is nearly
   flat: the [search oracle](2026-09-03-search-oracle.md) finds ~1.5 pts of
   P(win) per decision, diffuse, with nothing in any situational bucket. The
   Preta C-PRT-O Invictus (6/9 MP, Snub-Nose PPC 9/13/15, Light PPC 6/12/18
   with minimum range 3, BV 1067) against the Hunchback HBK-4G (4/6 MP, AC/20
   3/6/9, BV 1041) has a real range-management decision — hold 7–13 and kite,
   or let the AC/20 close — and a speed gap that makes positioning decisive.
   Expectation: a balanced matchup (BV ratio 1.02) whose movement decisions
   differ by many points of win probability, i.e. a better testbed for the
   behavior-cloning / expert-iteration line than desert or vs-Hunchback.

## Setup

- Configs: `configs/mirror_woodland_s{1,2,3}.yaml` (seeds 9401–9403),
  `configs/preta_hb_woodland_s{1,2,3}.yaml` (seeds 9501–9503), queue
  `configs/queue_mirror_woodland.yaml` (`--parallel 2`).
- Baseline recipe: identical to the gamma-0.9 / vf-0.25 desert controls
  (3M steps, 38 envs, lr 1e-3, ent 0.05, `max_game_rounds` 40, expected
  reward, Woodland, RL zone 2 vs Princess zone 6, random hex in zone, no side
  swap). The Preta configs differ from the mirror configs only in `rl_unit`,
  `opponent_unit`, `exp_name` and `seed`.
- Greedy eval: `eval.py --deterministic --num-episodes 200 --seed 1` on each
  final checkpoint (same 200 game starts for every run).
- Behaviour traces: 18 greedy games of `cnn-preta-hb-woodland__9501`
  replayed in the sim with per-round distance, LOS, HP, movement type and
  firing from `Game.round_log` (ad-hoc script, not checked in).

## Runs

Queue wall time 05:56 on two lanes. Mirror runs ~2:03 each, Preta runs ~1:52.

| Run | Seed | Steps | Games | Win% | Roll50 | Eval Win% | Eval Return | Config delta | Notes |
|---|---|---|---|---|---|---|---|---|---|
| cnn-mir-woodland__9401 | 9401 | 2.9M | 350,432 | 66.6% | 72.0% | 81.0% | 4.1939 | exp_name=cnn-mir-woodland; opponent_unit=['Trebuchet TBT-5S']; rl_unit=Trebuchet TBT-5S; seed=9401 |  |
| cnn-mir-woodland__9402 | 9402 | 2.9M | 350,848 | 67.4% | 80.0% | 78.0% | 4.1212 | exp_name=cnn-mir-woodland; opponent_unit=['Trebuchet TBT-5S']; rl_unit=Trebuchet TBT-5S; seed=9402 |  |
| cnn-mir-woodland__9403 | 9403 | 2.9M | 351,003 | 64.6% | 76.0% | 77.5% | 4.0911 | exp_name=cnn-mir-woodland; opponent_unit=['Trebuchet TBT-5S']; rl_unit=Trebuchet TBT-5S; seed=9403 |  |
| cnn-preta-hb-woodland__9501 | 9501 | 2.9M | 89,744 | 25.3% | 34.0% | 42.5% | 6.1714 | exp_name=cnn-preta-hb-woodland; opponent_unit=['Hunchback HBK-4G']; rl_unit=Preta C-PRT-O Invictus; seed=9501 |  |
| cnn-preta-hb-woodland__9502 | 9502 | 2.9M | 90,073 | 24.4% | 30.0% | 42.0% | 6.0794 | exp_name=cnn-preta-hb-woodland; opponent_unit=['Hunchback HBK-4G']; rl_unit=Preta C-PRT-O Invictus; seed=9502 |  |
| cnn-preta-hb-woodland__9503 | 9503 | 2.9M | 89,219 | 24.0% | 30.0% | 38.5% | 5.6601 | exp_name=cnn-preta-hb-woodland; opponent_unit=['Hunchback HBK-4G']; rl_unit=Preta C-PRT-O Invictus; seed=9503 |  |

Greedy W/L/D and game length (200 games, `--seed 1`):

| Run | W / L / D | Avg rounds | Training draws |
|---|---|---|---|
| mirror 9401 | 162 / 38 / 0 | 8.1 | 0.6% |
| mirror 9402 | 156 / 43 / 1 | 8.1 | 0.6% |
| mirror 9403 | 155 / 44 / 1 | 8.1 | 0.7% |
| preta 9501 | 85 / 18 / 97 | 34.6 | 54% |
| preta 9502 | 84 / 14 / 102 | 34.7 | 53% |
| preta 9503 | 77 / 21 / 102 | 34.1 | 55% |

Eval records: `runs/<run>/evals/eval_20261008_*.json`.

## Results

**Woodland mirror baseline: 78.8 ± 1.9 greedy (77.5 / 78.0 / 81.0), sampled
end 64.6–67.4, no draws.** Seed spread is ~3 pts on both measures; games
average 8 rounds. This sits with the September `actual`-mode Woodland
controls (64.9 end sampled) and is the reference for Woodland from here on.
The March "84–88% cumulative" figure in the queue comment predates
`randomize_start` and the recipe changes and is not comparable.

**Preta vs Hunchback: the agent learned not to lose, not to win.** All three
seeds converge on the same policy: sampled win 24–25%, draws 53–55%, greedy
38.5–42.5% with ~50% draws and 34-round games (a quarter as many games per
3M steps as the mirror). Draw share rose from 48% to 58% in the first fifth
of training and stayed there while wins climbed 12% → 33% at the expense of
losses (40% → 14%). What the policy does (18 traced greedy games, seed 9501):

- **Not long-range kiting.** 82% of rounds are spent at 4–9 hexes — inside
  the AC/20's bracket — and under 1% beyond 12. The Snub PPC's short bracket
  ends at 9 and the 3-MP speed gap lets the Preta slide out of reach every
  round, so it dances on the edge of that bracket rather than standing off
  at 13–18 where only the Light PPC reaches.
- **Safe but slow.** It runs in 75% of rounds, fires in 79%, deals 3.2
  damage per round and takes 0.8. It ends games at 83–100% of its own HP
  with the Hunchback at 68–77%. Shooting on the run (+2) at a running
  target (TMM) in woods keeps its hit rate low, and 40 rounds are not enough
  to grind through 50 tons of Hunchback.
- **Wins are legging and crits.** Every traced win ended with the Hunchback
  prone with a leg destroyed (the sim's immobilised-unit loss condition) or
  with engine/gyro hits — never with its torso stripped. Legging is the
  one thing the Preta's 10-point hits do fast.
- **The objective pays for exactly this.** Per-episode return decomposition
  (`tb_summary.py -g reward`, last fifth): ExpectedDamage 3.37 + Cover 1.41 +
  LocationDestruction 0.25 − Prone 0.24 = 4.79 shaping vs WinLoss −0.07;
  `win_loss_share` 0.11. A 40-round draw returns +6 to +9 against a −0.5
  draw term, so a draw out-earns a quick win. This is the per-step
  "holding" incentive the [gamma sweep](2026-09-04-gamma-sweep.md) saw drift
  desert 0.99 into 21-round games, now fully realised by a unit that can
  actually hold.

**As an oracle / BC testbed.** The matchup does produce a genuine tactical
trade-off (stand and shoot vs run) and a large policy-level gap (half the
games are draws against a P(win)-maximiser's interest), which is what was
wanted. But it is the wrong testbed for the behavior-cloning question as
posed, for two reasons:

1. *Cost.* 35 decisions per game instead of 10 and rollouts that run to the
   40-round cap. A 4-game agent-drive oracle probe (`--workers 4`, default
   k 8 / 4 random / 32 rollouts) had not finished a single game after
   ~20 minutes, versus ~35 s per decision on desert; a 100-game run would be
   a day, not an hour.
2. *Confound.* The headroom the oracle would find here is an **objective
   gap** (shaping-optimal vs P(win)-optimal), not the optimizer-vs-encoding
   question the BC experiment exists to separate. Cloning a P(win) oracle on
   this setup would measure how far the shaping objective is from P(win),
   which the return decomposition already shows.

## Conclusion

1. Woodland mirror baseline on the current defaults: **greedy 78.8 ± 1.9,
   sampled end ~66, zero draws.** Use `cnn-mir-woodland__940{1,2,3}` as the
   Woodland reference (static-channel ablation guard, future recipe checks).
2. Preta vs Hunchback is balanced and tactically rich, but under the current
   per-step shaping its optimum is a 40-round draw, and the agent finds it
   on every seed. It is not a replacement testbed for the BC experiment
   (keep that on desert 9201 with the label fixes). It **is** the cleanest
   demonstration so far that per-step shaping buys draws when the unit can
   disengage, and turns the backlog's shaping-anneal idea from "risk of
   stall-for-draw" into the thing to fix.
   **Update 2026-10-20:** refuted — removing, out-weighing or annealing
   the per-step payment leaves the policy unchanged; see
   [2026-10-20-preta-objective.md](2026-10-20-preta-objective.md).

## Next steps

- **Objective experiment on Preta vs Hunchback** (backlog row added): arms
  that remove the length incentive — shaping anneal to zero over the last
  half, a per-round time cost, and/or `draw_penalty` 1.0 — judged on greedy
  win rate *and* draw share against the 42 / 9 / 49 baseline. The stall
  attractor that killed the shaping-battery arms vs the Trebuchet-Hunchback
  is the behaviour to remove here, so the risk profile is inverted.
- Shorter cap (`max_game_rounds` 20–25) as a cheap companion arm: forces
  the convert-or-draw decision earlier and makes the oracle affordable on
  this matchup (~2× desert cost instead of ~8×).
- Oracle on Preta only after the objective is fixed, with the cap lowered,
  and with `--max-rollout-rounds` set below the cap.
- BC phase 2 stays on desert (`2026-09-05-behavior-clone-oracle.md`).
