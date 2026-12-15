# Trebuchet Desert under the no-contact cost: is the rushed approach the lever of the tax?

> **Bottom line** — *Trebuchet nc01 tax: approach swap* · kind `diagnostic` · verdict `in-progress`
> **Q:** Does holding the frozen nc01 Trebuchet's approach to the control (sbrep) policy recover its no-contact-cost tax on Desert Mountain 2?
> **A:** Running.

Date: 2026-12-14 · Status: in-progress
Git: megamek-gym games played at the deploy **`753d2ef`** (clean detached worktree, compiled pathfinder
`f57cc0dd3a1bc2bc` = the box's), the tree the checkpoints trained on; the tool (`tools/analysis/approach_swap.py`, a
`policy` hook in `loss_anatomy.run`) copied into it. megamek unused (no JVM).

## Question

Direction D-004 (from [B-403](BACKLOG-archive.md#b-403)). Under `no_contact_cost` 0.1 the Trebuchet Desert control
meets Princess earlier (first sight round 3.15 → 1.77, rounds before first contact 2.30 → 0.77, opening expected
exchange +2.74 → +0.80 HP per game; [no-contact cost](2026-12-09-no-contact-cost.md)) and loses about 3.5 W − L
(pooled over 5,000 games per checkpoint, 95 % CI [−5.7, −1.3]; [reading spread](2026-12-14-treb-desert-nc-spread.md)).
**Is the rushed approach the mechanism of that tax?** If it is, a grace period that leaves the first k no-contact
rounds uncharged (D-013, B2 of the [design note](../no-contact-cost-design.md)) attacks the right thing; if it is not,
D-013 is predicted "no change" on the Trebuchet and its build is not justified by this cell.

## Design

**Held to pace = the control policy plays the approach.** Not a scripted `hold`: the frozen `sbrep` checkpoint (same
recipe without the cost) decides every RL move of the approach, the frozen `nc01` checkpoint every move after it. The
approach policy decides round *r* while no earlier round ended its movement with line of sight either way (A1r, the
contact of the cost entry's phase reading) and *r* ≤ k; it therefore also makes the move that produces first contact.
This is what a grace period of k rounds would at most give back on the approach (the policy is not charged there, so
at best it plays as the uncharged control does), with nothing else of `nc01` changed. Checked before the run: with
the same checkpoint on both sides the tool reproduces the stored `sbrep` 9401 games bit for bit (200 / 200, env seeds
1–200), and its `first_contact` / `approach_rounds` fields match the stored round series on every game.

**Arms** (each on two checkpoint pairs, `sbrep` 9401 → `nc01` 9401 and 9402 → 9402, env seeds **1–5,000** per pair,
greedy, the main checkpoint's config: cap 40, Desert Mountain 2, deploy-zone hash `ba2eda63870c`; the two configs
differ only in `no_contact_cost` and `exp_name`):

| Arm | Approach (rounds ≤ k before contact) | Then | Role |
|---|---|---|---|
| `nc01` | — | `nc01` | taxed policy |
| `sbrep` | — | `sbrep` | control |
| `H1`, `H2`, **`H3`**, `Hinf` | `sbrep`, k = 1 / 2 / 3 / until contact | `nc01` | approach held; **`H3` decides** |
| `R3`, `Rinf` | `nc01`, k = 3 / until contact | `sbrep` | reverse: the rushed approach given to the control |

`nc01` / `sbrep` env seeds 1–3,000 are carried from the stored records (`runs/analysis/no_contact_cost_1209/rec/`,
`treb_nc_spread_1214/rec/`, same tree and workstation); 3,001–5,000 played here. 5,000 games per pair: the spread
entry measured a per-checkpoint W − L SE of ~1.1 points on an arm-vs-arm Δ at 5,000 games (unpaired); the arms here
are paired on env seeds (same starts, same dice until the policies diverge), so the Δ SE is at most that, against an
effect to resolve of the size of the tax itself (~3.5).

**Statistic.** Per game +1 win / −1 loss / 0 draw; W − L in points; an arm's value = mean of its two pairs. Δ is
paired per env seed within a pair, the two pairs averaged; SE from the per-seed paired differences; 95 % CI = ±1.96 SE.
T = `sbrep` − `nc01` (the tax on these games), G_k = `H`k − `nc01` (recovery).

## Prediction (committed before the swap games)

The cost entry's bucket reading puts the whole loss in the opening (+2.74 → +0.80 HP) with `nc01`'s in-sight
continuation slightly better (+19.66 → +21.59), so: `H3` recovers most of the tax, G_3 ≈ +2.5 (≈ 0.7 T); `Hinf`
≈ `H3` within 1 point (the `sbrep` approach is ≤ 3 rounds in most games: rounds before contact 2.30); `R3` − `sbrep`
≈ −2.5. Branch probabilities: A 55 %, B 20 %, C 15 %, D 10 %, E (no tax on these games) < 5 %. `Hinf`'s first contact
round ≈ `sbrep`'s (within 0.1, manipulation check): 90 %.

## Decision rule (committed before the swap games)

0. **E — no tax to explain.** If T's 95 % CI contains 0 on env seeds 1–5,000, the question is moot on these games:
   reported as such, D-013's Trebuchet premise rests on the pooled −3.5 alone.

Otherwise, on **G_3** (95 % CI):

- **A. The approach is the lever** — CI lower bound > 0 and G_3 ≥ 0.5 T. D-013 attacks the right mechanism on the
  Trebuchet: its premise stands; grace length below.
- **B. Partial lever** — CI lower bound > 0 and G_3 < 0.5 T. The approach carries part of the tax; D-013 can at
  most recover ~G_3 on the Trebuchet; its line is edited to say so.
- **C. Not the lever** — CI upper bound < 0.5 T (and not A / B). The tax is in the continuation, not the approach;
  D-013 is predicted "no change" on the Trebuchet, and its line is edited (a grace period then has to be justified by
  the standoff cells alone, or dropped).
- **D. Unresolved** — anything else (CI contains 0 and reaches 0.5 T).

**Grace length** (under A or B): the smallest k ∈ {1, 2, 3} with G_k ≥ G_inf − 1.0 is the length the data supports;
if none, the approach the tax lives in is longer than 3 rounds, and D-013's k = 3 is too short (G_inf − G_3 reported).

**Beside the rule** (reported, not decisive): `R3` / `Rinf` − `sbrep` (the same lever read from the other side:
under A it should be ≈ −G), per-pair values, first-contact round and opening / continuing expected exchange per arm
(the manipulation check: `Hinf` ≈ `sbrep`'s approach).

## Results

## Conclusion

## Next steps
