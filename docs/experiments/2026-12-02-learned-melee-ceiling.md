# Learned-melee ceiling: rollout search over the RL unit's physical options

Date: 2026-12-02 · Status: in-progress (entry and decision rule committed before the run)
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

(filled in after the run)

## Results

## Conclusion

## Next steps
