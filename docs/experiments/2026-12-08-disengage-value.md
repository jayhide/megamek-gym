# Disengagement value on the Desert controls (eval-only)

> **Bottom line** — *Disengagement value on the Desert controls* · kind `diagnostic` · verdict `mixed`
> **Q:** Is the short disengagement after first contact causally worth W-L to the frozen Jenner / Trebuchet Desert policies?
> **A:** Jenner: not the lever (value net of the push -6.5 W-L vs half the 9.1 tax). Trebuchet: inconclusive, the restriction too weak. Forced deviations cost 3-6 points each; does not decide between grace designs.

Date: 2026-12-08 · Status: **concluded — Jenner: not the lever (V = −6.5 ± 2.8 vs τ/2 = 4.6); Trebuchet: inconclusive,
intervention too weak (g1: out-of-sight rounds cut 28 %, not 50 %).** On both cells being pushed off the argmax costs
W − L by itself and the naive restriction contrast overstates the value of disengaging. Design committed `8951e30`
before any reading.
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

## Results (2026-12-08)

Records and printed summaries: `runs/analysis/disengage_value_1208/` (`*_s1000.json.gz` / `.txt` per checkpoint,
`pooled_{jenner,treb}.txt`, `scripts/gate.py`), run on the worktree at `8951e30` with the main checkout's venv
interpreter, compiled pathfinder built from the worktree's sources, 6 workers, ~25 min for 28,000 games. **Every number
below is measured here**; τ (the `tc02` tax) and the pre-reading's figures are carried over [C].

**Reproduction gate:** the `policy` arm equals the stored `sb1202` `loss_anatomy.py` records on all 4 × 1,000 env seeds
(outcome, rounds, every per-round record): 0 differing games.

### Per arm, pooled over seeds 9401 / 9402 (2,000 games per arm)

O = rounds out of sight after first contact, recon = re-contacts per game (the pre-reading's A1r split); forced = forced
decisions per game; unf = triggers with no substitute in the arm's set; p_sub / rank = the unmasked policy's
probability of the substitute hex and its logit rank (0 = argmax).

| Cell | Arm | W / L / D | W − L | O | recon | forced | unf | p_sub | rank |
|---|---|---|---|---|---|---|---|---|---|
| Jenner | `policy` | 1294 / 677 / 29 | +30.9 | 1.68 | 1.19 | – | – | – | – |
| | `stay` | 1081 / 887 / 32 | +9.7 | 0.45 | 0.28 | 3.30 | 0.01 | 0.05 | 8.8 |
| | `swapm` | 1017 / 953 / 30 | +3.2 | 1.11 | 0.84 | 3.33 | 0.05 | 0.03 | 11.4 |
| | `swap` | 1222 / 747 / 31 | +23.8 | 1.44 | 1.05 | 3.81 | 0.02 | 0.14 | 1.5 |
| | `stay1` | 1231 / 732 / 37 | +24.9 | 1.46 | 1.01 | 0.87 | 0.00 | 0.05 | 9.4 |
| | `swapm1` | 1230 / 734 / 36 | +24.8 | 1.63 | 1.15 | 0.86 | 0.01 | 0.03 | 11.4 |
| | `swap1` | 1261 / 708 / 31 | +27.6 | 1.54 | 1.15 | 0.87 | 0.00 | 0.15 | 1.5 |
| Trebuchet | `policy` | 1517 / 341 / 142 | +58.8 | 1.82 | 0.77 | – | – | – | – |
| | `stay` | 1422 / 421 / 157 | +50.0 | 1.31 | 0.29 | 1.35 | 0.74 | 0.16 | 2.3 |
| | `swapm` | 1410 / 456 / 134 | +47.7 | 2.33 | 0.86 | 1.71 | 0.67 | 0.02 | 6.1 |
| | `swap` | 1426 / 408 / 166 | +50.9 | 3.07 | 0.89 | 2.32 | 0.57 | 0.10 | 2.2 |
| | `stay1` | 1448 / 400 / 152 | +52.4 | 1.71 | 0.52 | 0.51 | 0.02 | 0.16 | 2.9 |
| | `swapm1` | 1480 / 363 / 157 | +55.9 | 2.15 | 0.86 | 0.51 | 0.03 | 0.01 | 6.7 |
| | `swap1` | 1474 / 364 / 162 | +55.5 | 2.15 | 0.86 | 0.52 | 0.02 | 0.04 | 4.6 |

Games with a trigger: Jenner 87 %, Trebuchet 52 %. On the Trebuchet 35 % of `stay`'s triggers have no in-sight hex
in reach (unf 0.74 of 2.09).

### Paired Δ(W − L), pooled [9401 / 9402]

| Contrast | Jenner | Trebuchet |
|---|---|---|
| naive `stay − policy` | −21.2 ± 2.8 [−23.7 / −18.6] | −8.8 ± 1.6 [−11.1 / −6.4] |
| push cost `swapm − policy` | −27.7 ± 2.7 [−31.4 / −23.9] | −11.1 ± 1.7 [−13.6 / −8.6] |
| `swap − policy` | −7.1 ± 2.7 | −7.9 ± 1.6 |
| **V = `swapm − stay`** | **−6.5 ± 2.8** [−7.7 / −5.3] | **−2.4 ± 1.9** [−2.5 / −2.2] |
| `swap − stay` | +14.1 ± 2.8 [+16.2 / +11.9] | +0.9 ± 1.8 [+1.5 / +0.2] |
| `stay1 − policy` | −5.9 ± 2.7 | −6.4 ± 1.6 |
| `swapm1 − policy` | −6.1 ± 2.6 | −3.0 ± 1.5 |
| `swap1 − policy` | −3.2 ± 2.7 | −3.3 ± 1.5 |
| `swapm1 − stay1` | −0.2 ± 2.7 [−0.6 / +0.3] | **+3.5 ± 1.7** [+1.5 / +5.4] |
| `swap1 − stay1` | +2.7 ± 2.7 [+0.3 / +5.1] | +3.1 ± 1.7 [+1.9 / +4.3] |

### Decision rule

- **Jenner**: g1 passes (O 1.68 → 0.45, −73 %), g2 passes (`swapm` keeps 66 % of O), g3 passes (forced 3.33 vs 3.30).
  V = −6.5 ± 2.8; V + 2 SE = −0.9 < τ / 2 = 4.55 → **not the lever**.
- **Trebuchet**: **g1 fails** (O 1.82 → 1.31, −28 %; re-contacts fall 62 %, but a third of the triggers have no in-sight
  hex and the enemy's own move still breaks sight) → **inconclusive, intervention too weak**. No seed extension: more
  seeds do not repair g1. Beside it: V = −2.4 ± 1.9; the single-deviation contrast `swapm1 − stay1` = +3.5 ± 1.7 (both
  seeds positive).

### Readings beside the rule

- **The push is the cost.** A single forced deviation from the argmax costs 3–6 W − L points whatever its class
  (Jenner: `stay1` −5.9, `swapm1` −6.1, `swap1` −3.2), and the full restriction's cost tracks how far down the
  policy's preference list the substitute lies, not whether it keeps sight: on the Jenner `swap` (rank 1.5) −7.1,
  `stay` (rank 8.8) −21.2, `swapm` (rank 11.4) −27.7. The naive `policy − stay` contrast (21.2 / 8.8) is mostly that
  push.
- **The controls bracket V on the Jenner widely.** `swapm` turned out to push further than `stay` (rank 11.4 vs 8.8,
  p 0.03 vs 0.05: "at least as far" by construction), which biases V down; `swap` pushes less (rank 1.5), which biases
  it up (+14.1). The single-deviation pair, the best-matched reading, puts one removed disengagement at −0.2 ± 2.7
  (`swapm1`) / +2.7 ± 2.7 (`swap1`): small, and the rule's branch stands on the primary as committed.
- **Trebuchet**: where the stay substitute is the *nearer* push (rank 2.9 vs 6.7) it still costs more (`stay1` −6.4 vs
  `swapm1` −3.0): one disengagement there looks worth ~3 W − L points, a reading biased *against* finding value. With
  ~0.5 triggered games per game and `tc02` cutting re-contacts by 0.32 per game, that is of the order of 1–2 points of
  the 5.7 tax [I], not all of it.
- **How much, against the tax**: on the frozen Jenner policy, disengaging is not worth half of the 9.1 tax (the
  single-deviation upper bounds are 5.2 / 8.1 points for removing the first disengagement in 87 % of games, while `tc02`
  removed 0.63 per game). The pre-reading's association (games with a disengagement go better) is mostly selection.

### Predictions scored

- g1 passes on both (80 %): **wrong** (Trebuchet fails).
- `policy − swapm` > 0 on both (70 %): right (27.7 / 11.1).
- Jenner not the lever (45 %): right. Trebuchet lever (40 %): **wrong** (inconclusive; the single-deviation reading
  leans toward a small value).
- Naive `policy − stay` overstates V on both (65 %): right (21.2 vs −6.5; 8.8 vs −2.4).

## Conclusion

On the frozen 3M Jenner Desert policy, the short disengagement after contact is **not** the lever behind the `tc02`
tax: removing it, net of the cost of pushing the policy off its argmax, does not cost W − L (V = −6.5 ± 2.8; single
deviation −0.2 / +2.7 ± 2.7). On the Trebuchet the restriction was too weak to read by the rule; the single-deviation
contrast suggests a small value (+3.5 ± 1.7 per first disengagement). A frozen-policy probe bounds what *this* policy's
disengagements are worth; it does not say what a policy trained under a no-contact cost would learn instead.

**For the design note's questions:** (2) the pre-reading's inference that a B1 cost "keeps the tax" because it prices the
disengagements loses its causal support on the Jenner: the disengagements it would charge are worth little there, so
the grace (B2) is not required on this evidence; on the Trebuchet a small value (~1–2 of 5.7 points [I]) is possible.
The deciding test stays the `nc02` arm with the controls (design note §2); nothing here argues for adding a B2 arm
before it. (4) dose: no change. Other questions: nothing measured.

## Next steps

- Trebuchet with a stronger restriction (destinations out of sight of *any* hex the enemy can reach, the reach block's
  LOS planes), the same controls: decides the Trebuchet branch. Eval-only, workstation, < 1 h.
- A rank-matched control (the out-of-sight hex whose logit rank equals the stay substitute's) to narrow the Jenner
  bracket (−6.5 … +14.1). Eval-only, < 1 h; only worth it if the `nc02` controls lose ≥ 5 W − L.
