# Learned-melee ceiling: rollout search over the RL unit's physical options

> **Bottom line** — *Learned-melee ceiling: rollout search over physical options* · kind `diagnostic` · verdict `rejected`
> **Q:** With movers frozen, is choosing among the RL unit's physical options per state by rollout search worth more than Princess's rule or never attacking?
> **A:** No: search vs the rule -1.1 W-L pooled, no cell above threshold; the rule itself +3.5 over never attacking. A learned melee step's case rests on co-training or self-play, not per-state headroom.

Date: 2026-12-02 · Status: concluded 2026-12-03 — **rejected: the per-state search does not beat the automatic rule (search − `rlphys` −1.1 ± 0.5 pooled, no cell above T; it departs from the rule in a quarter of decisions, almost always to not attacking, on margins inside its own noise); the rule itself beats never attacking by +3.5 ± 0.8 (UrbanMech +6 to +7.5)**
Git: megamek-gym branch `melee-ceiling` off master `c27adfb` (sim = `39f3d84`'s, no diff under
`megamek_gym/sim/`); clean worktree, compiled pathfinder built from its sources; no Java, no training

## Question

The user decided (2026-12-01) that melee comes before firing control, as a *learned* choice in a
separate decision step after movement. Before that step is built (~2 weeks with trainer and
tooling): when the RL unit has a legal physical attack, is choosing among its options per state
(none / left or right punch / both punches / left or right kick) worth measurably more than the
fixed rule (Princess's `select_best_physical` applied to the RL side, the `rlphys` arm of
[2026-12-01-fire-and-melee-scope.md](2026-12-01-fire-and-melee-scope.md)), and than never
attacking (`base`, the sim today)?

## Hypothesis and prediction

The rule is Princess's expected-damage score, not a value of the game: it kicks whenever the
score is positive, never weighs that a miss is the kicker's piloting roll in a game it is
winning, and it skips the Preta's kick for punches. A per-state choice with lookahead should beat
it where the RL unit has many chances (Jenner, UrbanMech, Locust on Woodland / Grasslands) and
rarely elsewhere. Early timing games (10 per cell, not counted) show "none" scored above the kick
in about a third of decisions, by small margins.

Predicted: `search` − `rlphys` **+1 to +3 win points pooled** over the seven cells, largest on the
Locust cells (the rule gained 0 there although it is kicked most), no single cell above its
threshold; `search` − `base` +2 to +5 pooled. I.e. a small, real headroom over the rule.

## Instrument

`tools/analysis/melee_variants.py`, extended with a `search` arm (this branch; tests in
`tests/test_melee_variants.py`). The phase patch of the scope entry is unchanged for the other
arms. Under `search`, at every physical phase in which the RL unit is standing, active, and has at
least one option (`rl_options`: `melee.physical_options` — the left / right punch, both punches,
left / right kick its rules allow on the state after the fire resolved — minus options with a
part that cannot hit), the tool:

- clones the live game inside the phase (`Game.clone`, fresh dice), once per option and rollout
  seed; the clone's phase declares the option under test with Princess's attacks in initiative
  order and resolves them; `finish_round` plays the rest of `Game.step` (heat, end check, end
  phase, next initiative, up to the RL unit's next turn) — pinned to the live `step` on the same
  dice (state, dice stream, legal moves and Princess's heat map identical);
- plays each rollout to the end with the frozen mover's greedy moves and the automatic rule on
  both sides (`rlphys`), capped at 40 rounds (scored 0); value = mean wins − losses over 48
  rollouts on common seeds (`derive_seed(1, game seed, decision, r)`); options with the same
  kind, to-hit number and damage (both kicks of an undamaged unit) share one rollout set;
- takes the best option; Princess's own choice for the RL unit (the `rlphys` attack, or none
  when her score is ≤ 0) unless another option scores strictly higher. The live game's dice are
  never touched (checked per decision), so `rlphys` and `search` games are identical up to the
  first decision where the search picks differently.

What it measures: a per-state choice that knows the sim exactly (Princess is deterministic given
the state) and plays the rest with the automatic rule — the information a learned physical step
would have (the state after the fire), plus lookahead a policy does not have, minus the noise of
48 rollouts (a noisy pick loses some of the true per-state optimum). It is not a bound on a
*co-trained* mover (the mover stays frozen and was trained without melee).

## Setup

- Checkpoints (frozen movers): the open-board retrain `cnn-mir-<unit>-<board>-sb1129__9401`,
  trained on sim `e8a793b` (Locust and Preta Grasslands runs record `edb8196`; no diff under
  `megamek_gym/sim/` between the two). The `sb1202` retrain on sim `39f3d84` was still running
  (one cell of these finished), so one set for every cell. They are measured on sim `39f3d84`,
  one sim step newer than they trained on; the `base` arm is re-measured here, not carried over.
- Cells (7): Jenner Woodland, Jenner Grasslands E/W, UrbanMech Woodland, UrbanMech Grasslands
  E/W, Locust Woodland, Locust Grasslands N/S (the Grasslands axis with more RL chances in the
  scope entry), Preta Woodland (the only unit whose rule prefers punches; it skips the kick in
  three quarters of its chances).
- Arms: `base` (RL never attacks), `rlphys` (Princess's rule for the RL unit), `search`.
- 400 games per cell and arm, env seeds 1000–1399, paired by seed; each cell's games split over
  processes by seed range (at most 8 processes).

## Decision rule (committed before the run)

Primary quantity: ΔW = paired win difference `search` − `rlphys` (points), SE from the paired
per-game differences.

- Per cell: T = max(3.0, 2 × SE). Pooled over the seven cells (2,800 paired games, equal cell
  weights): T_pool = max(2.0, 2 × SE_pool).
- **Confirmed** (a learned per-state choice is worth building beyond the rule): pooled ΔW ≥
  T_pool, or ΔW ≥ T in at least two cells.
- **Rejected** (the automatic rule captures what the per-state choice gets; the learned physical
  action is not justified by headroom over the rule now): pooled ΔW + 2 × SE_pool < 2.0 and no
  cell ≥ T.
- **Inconclusive** otherwise (say which cells carry it).

Secondary (reported, no verdict hangs on them): `search` − `base` and `rlphys` − `base`
(pooled and per cell), W − L differences, the share of decisions where the search departs from
the rule and in which direction (none instead of a kick, a kick instead of none, punch vs kick),
decisions per game.

What each outcome would change: confirmed → the physical step is worth building for its own sake,
first on the cells that carry the gain; rejected → automatic RL melee (`rl_physical: princess`,
the BACKLOG row) is the substance of melee under a frozen or co-trained mover, and the learned
step's case rests on co-training / self-play rather than per-state choice; inconclusive → name
the cells and the cheapest power increase.

## Runs

One pass, 2026-12-03 03:13–04:28 UTC, workstation, 8 processes (28 chunks of 100 games: 7 cells ×
seeds 1000–1099 / 1100–1199 / 1200–1299 / 1300–1399, arms `base,rlphys,search`, 48 rollouts,
40-round cap, search seed 1), branch `melee-ceiling` at `c8c78b2` (worktree, compiled
pathfinder, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`). Every chunk exit 0. 8,400 live games. Records
(not checked in): the session scratchpad `melee-ceiling/out/<cell>_<seed base>.json` (per game:
outcome, rounds, physical counts, every search decision with its options, values, default and
pick). All numbers below are measured in this pass; none carried over.

## Results

### Per cell (400 paired games; ΔW in win points ± paired SE)

| Cell | `base` W / L / D | `rlphys` W / L / D | `search` W / L / D | **`search` − `rlphys` ΔW** | ΔW−L | T | `search` − `base` | `rlphys` − `base` | decisions / game | search departs from the rule | of which: none instead of the rule's attack |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Jenner Woodland | 76.2 / 21.5 / 2.2 | 78.8 / 19.0 / 2.2 | 78.8 / 19.0 / 2.2 | +0.0 ± 1.5 | +0.0 ± 2.9 | 3.0 | +2.5 ± 1.5 | +2.5 ± 2.0 | 1.06 | 148 / 426 | 148 |
| Jenner Grasslands E/W | 66.5 / 32.0 / 1.5 | 70.2 / 28.0 / 1.8 | 68.8 / 29.2 / 2.0 | −1.5 ± 1.3 | −2.8 ± 2.6 | 3.0 | +2.2 ± 2.3 | +3.8 ± 2.5 | 1.25 | 90 / 498 | 89 |
| UrbanMech Woodland | 70.8 / 23.2 / 6.0 | 78.2 / 17.5 / 4.2 | 78.2 / 17.5 / 4.2 | +0.0 ± 1.0 | +0.0 ± 1.9 | 3.0 | +7.5 ± 1.6 | +7.5 ± 1.9 | 0.89 | 74 / 356 | 71 |
| UrbanMech Grasslands E/W | 74.2 / 16.5 / 9.2 | 80.2 / 14.5 / 5.2 | 77.5 / 14.5 / 8.0 | −2.8 ± 1.1 | −2.8 ± 1.6 | 3.0 | +3.2 ± 1.5 | +6.0 ± 1.6 | 1.01 | 96 / 404 | 78 |
| Locust Woodland | 75.0 / 24.2 / 0.8 | 76.0 / 23.8 / 0.2 | 73.2 / 26.5 / 0.2 | −2.8 ± 1.5 | −5.5 ± 3.0 | 3.0 | −1.8 ± 1.7 | +1.0 ± 2.1 | 1.14 | 151 / 456 | 150 |
| Locust Grasslands N/S | 79.2 / 19.5 / 1.2 | 80.5 / 18.0 / 1.5 | 80.5 / 18.5 / 1.0 | +0.0 ± 1.4 | −0.5 ± 2.7 | 3.0 | +1.2 ± 1.8 | +1.2 ± 2.1 | 1.66 | 200 / 663 | 199 |
| Preta Woodland | 78.8 / 18.0 / 3.2 | 81.0 / 15.8 / 3.2 | 80.2 / 16.8 / 3.0 | −0.8 ± 1.3 | −1.8 ± 2.6 | 3.0 | +1.5 ± 1.4 | +2.2 ± 1.7 | 0.73 | 133 / 292 | 116 |

### Pooled (seven cells, equal weights, 2,800 paired games)

| Difference | ΔW | ΔW−L |
|---|---|---|
| **`search` − `rlphys`** | **−1.11 ± 0.50** (T_pool = 2.0; upper bound ΔW + 2 SE = −0.12) | −1.89 ± 0.95 |
| `search` − `base` | +2.36 ± 0.65 | |
| `rlphys` − `base` | +3.46 ± 0.76 | |

No cell has ΔW ≥ T. **Decision rule: rejected** (pooled ΔW + 2 SE = −0.12 < 2.0, no cell ≥ T).

### What the decisions look like

- **The choice is nearly binary in practice.** Of 3,095 search decisions, 2,361 offered none / left
  kick / right kick (the two kicks always alike: one rollout set), most of the rest none / one
  punch (UrbanMech: its right-arm punch, 183; Preta: its left punch, 219). Both punches together
  were legal in 19 decisions, all six options in 8.
- **The search departs from the rule in 892 of 3,095 decisions (29 %), 851 of them to not
  attacking**, 1 to attacking where the rule would not, 40 between attacks (UrbanMech 21: kick vs
  punch; Preta 16). Every option scored the same in 539 decisions (the game decided either way).
- **The departures sit inside the search's own noise:** the winning margin over the rule's option
  is ≤ 3 rollout outcomes of 48 (0.0625 in W − L) in 43 % of departures and ≤ 0.125 in 70 %
  (median 0.08). A 48-rollout W − L mean has SE ≈ 0.1 per option; common seeds reduce the
  difference's SE but do not remove it once the dice streams split at the first attack roll.
- **The changed games:** of the games whose outcome differs between `rlphys` and `search`, the
  search wins 81 games the rule did not and fails to win 112 the rule won (Locust Woodland 13 vs
  24; UrbanMech Grasslands E/W turns 11 wins into draws: not kicking prolongs games).

### Reading

- The prediction was wrong in sign: the per-state search is not +1 to +3 above the rule but
  −1.1 ± 0.5 below it. With the frozen movers, kicking whenever Princess's score says so is at
  least as good as anything a 48-rollout lookahead can identify per state; the states where "do
  not kick" looks better are mostly noise, and following the noise costs about a point.
- What this does **not** rule out: a true per-state gain smaller than the search's resolution (a
  per-decision value difference of a few hundredths of W − L, i.e. well under 1 win point over
  ~1 decision per game) — a learned head would face the same weak signal, from far fewer and
  noisier samples than 48 common-seed rollouts per state. Nor a gain for a **co-trained** mover
  (one that learns to face and close for the kick, the `nophys` asymmetry of the scope entry:
  Princess attacks in about half the adjacent rounds, the frozen RL unit can in a third).
- The automatic rule itself is worth +3.5 ± 0.8 pooled over never attacking on these seven cells
  (UrbanMech +7.5 / +6.0, Jenner +2.5 / +3.8, Preta +2.2, Locust +1.0 / +1.2), on sim `39f3d84` —
  consistent with the scope entry's `rlphys` on sim `4365e0f` (Jenner +3.5, UrbanMech +4.0 pooled
  over four boards, Locust 0).

## Conclusion

Rejected by the committed rule. The headroom of a per-state physical choice over the automatic
rule, under the current movers, is not measurable (−1.1 ± 0.5; no cell above +3): the decision is
almost always "kick or not", and the rule's "kick when Princess's score is positive" is as good
as a rollout search can tell. The physical decision step is therefore not justified by
per-state choice headroom now; melee's measured value is the automatic attack (+3.5 pooled, up to
+7.5) and, unmeasured, what a mover co-trained with melee does with adjacency and facing. For the
design walkthrough: a learned physical step would start from a near-optimal rule, so its case
rests on (a) co-training — the mover learning to set kicks up, which the automatic rule already
enables without a new action — and (b) self-play / other opponents, where Princess's score is not
the reference.

## Next steps

1. **Automatic RL melee co-trained** (existing BACKLOG row "Automatic RL melee
   (`rl_physical: princess`)"): now the substance of the melee goal. The sim switch (~1 day,
   tests, game-hash gate off-state) then a co-trained arm on the cells where the rule gains most
   (UrbanMech Woodland / Grasslands E/W, Jenner Grasslands E/W; two seeds, 3M, box). Predicted
   above the frozen `rlphys` (+3.5 pooled here) because the mover learns to face and close.
2. **(Low priority) Noise-controlled search** (proposed row): only if the user wants the per-state
   headroom bounded tighter before deciding the step — re-run only the departing decisions with
   192 rollouts and deviate only beyond 2 paired SE. Predicted ≈ 0 (a confirmation); workstation,
   ~2 h.
