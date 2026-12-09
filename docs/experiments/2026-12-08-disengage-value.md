# Disengagement value on the Desert controls (eval-only)

Date: 2026-12-08 · Status: in-progress (design committed before any reading)
Git: megamek-gym branch `disengage-value` (worktree), sim = last commit under `megamek_gym/`: `cb63d91`. No JVM, no
training, no change to env / sim / agent / trainer code.

## Question

The [no-contact pre-reading](2026-12-08-no-contact-prereading.md) found the Jenner / Trebuchet Desert Mountain 2
controls' `time_cost 0.2` tax (Δ(W − L) −9.1 / −5.7, [scope close-out](2026-12-06-desert-standoff-scope.md)) in half as
many short disengagements after first contact (re-contacts 1.19 → 0.56 / 0.77 → 0.45 per game). Games with a
disengagement go better, but that is an association. **Is the short disengagement worth W − L causally on the frozen
3M baseline `sb1202` checkpoints, and how much?** If it is worth about the tax, a per-round no-contact cost (B1) is
predicted to keep the tax and the grace form (B2) matters ([design note](../no-contact-cost-design.md) question 2).

## Intervention

`tools/analysis/disengage_value.py` (new, tool-level). On each greedy game of a frozen checkpoint:

- **Trigger**: first contact has happened (some finished round with line of sight either way as the firing phase reads
  it, the pre-reading's A1r) and the policy's greedy destination hex is *out of sight*: no legal move to it has
  `has_los` (the observation's own line of sight from the destination to the enemy's current hex).
- **`stay`** (treatment): at every trigger, the policy's greedy action among the in-sight hexes (the disengagement
  removed). No in-sight hex → the policy's own action.
- **`swapm`** (primary control): at every trigger, the greedy action among the *other* out-of-sight hexes whose logit is
  not above the best in-sight hex's: a disengagement kept, the policy pushed at least as far down its own preference
  list as `stay` pushes it.
- **`swap`** (secondary control): the greedy action among the other out-of-sight hexes (the smallest push that keeps a
  disengagement; its substitute is nearer the argmax than `stay`'s, so `swap − stay` is expected to overstate the
  value if the cost of a push grows with its size).
- **`stay1` / `swapm1` / `swap1`**: the same at the game's first trigger only: one deviation each, at the same state in
  every arm (exactly matched trigger).
- **`policy`**: the checkpoint, greedy, never intervenes.

Why a control: forcing a frozen policy off its argmax costs something by itself (it reaches states it was not trained
on). `policy − stay` mixes that cost with the value of disengaging. `swapm` is pushed off the argmax at the same trigger
decisions (the same first trigger state), by a substitute at least as unpreferred, but keeps the disengagement; so
**V = (W − L)(swapm) − (W − L)(stay)** is the value of disengaging net of the push, and `policy − swapm` the push's own
cost. Residual difference between the arms after the first trigger: the trajectories diverge, so later triggers differ;
reported as forced decisions per game per arm (gate g3 below).

Every arm's game equals the policy's until its first forced decision, and the `policy` arm equals the plain greedy game
(`tests/test_disengage_value.py`); the `policy` arm is also checked against the stored `sb1202` `loss_anatomy.py` records
(outcome, rounds and per-round record per env seed: the reproduction gate).

## Runs

Checkpoints (frozen, `latest.pt`): `cnn-mir-jenner-desert-sb1202__9401__20261203_174436`, `__9402__20261203_181453`,
`cnn-mir-treb-desert-sb1202__9401__20261204_021650`, `__9402__20261204_023409`. Each: arms `policy stay swap swapm stay1
swap1 swapm1`, env seeds 1–1,000, greedy, the checkpoint's own config (cap 40). 28,000 games, 6 workers, est. < 1 h.
Records: `runs/analysis/disengage_value_1208/`.

## Readings

Per cell, pooled over the two checkpoint seeds (2,000 paired games; also per seed): W / L / D and W − L per arm; paired
Δ(W − L) ± SE for `stay − policy`, `swapm − policy`, `swap − policy`, `swapm − stay` (V), `swap − stay`, and the
single-deviation contrasts; the pre-reading's phase split per arm (P / O / I rounds, re-contacts per game, A1r); forced
decisions per game, triggers left unforced, the policy's probability of its greedy hex and of the substitute, the
substitute's logit rank.

## Decision rule (committed before any reading)

Per control, τ = the `tc02` tax (Jenner 9.1, Trebuchet 5.7 W − L points); V and its paired SE pooled over seeds.

Validity gates, read first:
- **g1** `stay` cuts the out-of-sight-after-contact rounds per game (O) by ≥ 50 % vs `policy` (else the intervention
  does not remove the disengagement: **inconclusive, intervention too weak**).
- **g2** `swapm` keeps ≥ 50 % of `policy`'s O (else it is no disengagement-keeping control: read `swap − stay` in its
  place and say so).
- **g3** forced decisions per game in `swapm` within ×½…×2 of `stay`'s (else the pushes are not matched in number:
  the single-deviation contrast `swapm1 − stay1` becomes the primary reading and its sign must agree with V's for any
  verdict other than inconclusive).

Branches:
- **lever (causal)**: V ≥ τ / 2 and V > 2 SE. Implication: the disengagement is worth at least half the tax; a B1
  no-contact cost, which charges those rounds, is predicted to keep the tax; the grace (B2) matters.
- **not the lever**: V + 2 SE < τ / 2. Implication: removing the disengagements cannot account for most of the tax; the
  pre-reading's association is mostly selection (games that go well allow a disengagement), and a B1 cost's charge on
  the controls is not where the tax is decided.
- **inconclusive** otherwise. Pre-registered once: extend to env seeds 1–2,000 (the same arms) and apply the rule again;
  the second reading is final.

Reported beside the rule: the naive contrast `policy − stay` (what a restriction without a control would claim) and
the push cost `policy − swapm`.

## Predictions (committed before any reading)

- g1 passes on both cells (80 %): the predicted-sight mask leaves only disengagements caused by the enemy's own move.
- The push costs W − L by itself: `policy − swapm` > 0 on both cells (70 %).
- Jenner: **not the lever** (45 %), lever (30 %), inconclusive (25 %). Trebuchet: **lever** (40 %), not the lever (35 %),
  inconclusive (25 %) — the Trebuchet's re-contact is worth more (+8 vs +3 HP of expected exchange each).
- The naive `policy − stay` overstates V on both cells (65 %).

## Results

(not yet read)
