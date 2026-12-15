# Trebuchet Desert under the no-contact cost: is the rushed approach the lever of the tax?

> **Bottom line** — *Trebuchet nc01 tax: approach swap* · kind `diagnostic` · verdict `rejected`
> **Q:** Does holding the frozen nc01 Trebuchet's approach to the control (sbrep) policy recover its no-contact-cost tax on Desert Mountain 2?
> **A:** No: sbrep's approach on frozen nc01 restores the pace (first sight r 3.22) but W-L falls -2.0 [-3.8, -0.1] vs a tax of 5.5; the rushed approach costs sbrep the whole tax. Mismatch, not a lever: D-013 premise unsupported.

Date: 2026-12-14 · Status: concluded (rule branch C: not the lever)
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

Run 2026-12-14 19:55–20:09 PST on the workstation, worktree at `753d2ef`, compiled pathfinder `f57cc0dd3a1bc2bc`, 8
processes, one torch thread each: 68 jobs of 1,000 games (60 swap arms, 8 base blocks env 3,001–5,000), all exit 0,
13.5 min wall. Records, job script, `score.py` → `score.txt` / `scores.json` in `runs/analysis/treb_approach_swap_1214/`
(gitignored). `nc01` / `sbrep` env seeds 1–3,000 carried [C] (paths above); everything else measured here.

### Per arm (env seeds 1–5,000, two pairs, 10,000 games per arm)

| Arm | W − L (± SE) | per pair 9401 / 9402 | first sight round / distance | rounds before contact P | expected exchange per game, HP: opening / re-contact / continuing |
|---|---|---|---|---|---|
| `nc01` | +52.2 ± 0.8 | +53.3 / +51.2 | 1.78 / 6.8 | 0.78 | +0.77 / +3.36 / +21.55 |
| `sbrep` | +57.7 ± 0.8 | +59.9 / +55.6 | 3.22 / 5.1 | 2.35 | +2.78 / +5.45 / +19.58 |
| `H1` | +49.8 ± 0.8 | +49.7 / +49.9 | 2.18 / 5.9 | 1.18 | +1.27 / +3.23 / +20.18 |
| `H2` | +50.5 ± 0.8 | +50.5 / +50.5 | 2.57 / 5.3 | 1.57 | +2.04 / +3.13 / +19.56 |
| **`H3`** | **+50.3 ± 0.8** | +50.6 / +50.0 | 2.83 / 5.2 | 1.83 | +2.55 / +3.19 / +19.25 |
| `Hinf` | +51.1 ± 0.8 | +51.6 / +50.6 | 3.22 / 5.1 | 2.35 | +2.78 / +3.17 / +19.21 |
| `R3` | +51.5 ± 0.8 | +55.3 / +47.7 | 1.79 / 6.8 | 0.79 | +0.76 / +5.75 / +18.62 |
| `Rinf` | +51.5 ± 0.8 | +55.3 / +47.6 | 1.78 / 6.8 | 0.78 | +0.77 / +5.74 / +18.61 |

Approach rounds decided by `sbrep` per game: `H1` 1.00, `H2` 1.84, `H3` 2.38, `Hinf` 3.35 (handed over in 99–100 %);
`R3` / `Rinf` hand over after 1.75 / 1.78 `nc01` rounds (its approach is ≤ 3 rounds in almost every game, so the two
reverse arms are nearly the same games).

**Manipulation check passed:** `Hinf` reproduces `sbrep`'s approach exactly on every count read (first sight 3.22 /
5.1, P 2.35, opening exchange +2.78), and `R3` / `Rinf` reproduce `nc01`'s (1.78 / 6.8, +0.77).

### Paired Δ(W − L) (95 % CI)

| Δ | value | per pair |
|---|---|---|
| T = `sbrep` − `nc01` | **+5.5 [+3.5, +7.5]** | +6.6 / +4.4 |
| G_1 = `H1` − `nc01` | −2.4 [−4.1, −0.7] | −3.5 / −1.3 |
| G_2 = `H2` − `nc01` | −1.7 [−3.6, +0.2] | −2.7 / −0.7 |
| **G_3 = `H3` − `nc01`** | **−2.0 [−3.8, −0.1]** | −2.7 / −1.2 |
| G_inf = `Hinf` − `nc01` | −1.1 [−3.0, +0.7] | −1.7 / −0.6 |
| `Hinf` − `H3` | +0.8 [−0.3, +1.9] | +1.0 / +0.7 |
| `R3` − `sbrep` | **−6.3 [−8.1, −4.5]** | −4.6 / −7.9 |
| `R3` − `nc01` | −0.8 [−2.6, +1.1] | +2.0 / −3.5 |

T on these games (+5.5) is larger than the pooled reading of the spread entry (3.5 over 5,000 games per checkpoint
including the two eval blocks): the env 1–1,000 block in both is the one where `sbrep` read high; within that entry's
noise.

### Decision rule: which branch fired

- **E** does not fire: T's CI [+3.5, +7.5] excludes 0.
- **C — not the lever.** G_3 = −2.0, CI [−3.8, −0.1]: the lower bound is below 0 (not A / B) and the upper bound is below
  0.5 T = 2.75. Holding the approach to the control's pace does not recover any of the tax; it costs `nc01` a further
  ~2 points. No k recovers anything (G_1 … G_inf all ≤ −1.1), so no grace length is supported.

### Beside the rule: the reverse arm

Giving `sbrep` the rushed `nc01` approach (`R3`) costs it **−6.3**, the whole tax and a little more: `R3` reads like
`nc01` (−0.8 [−2.6, +1.1]). Read with the forward arms, the approach is not a separable lever: each policy's play
after first contact is fitted to its own approach. `sbrep`'s continuation needs its slow approach (from `nc01`'s
first-contact states it loses 6), and `nc01`'s continuation does worse from `sbrep`'s states (re-contact exchange +3.2
whichever approach it is handed, against `sbrep`'s +5.5; continuing +19.2 after the slow approach against +21.6 after
its own). The tax is a property of the whole `nc01` policy, not of its first rounds: swapping the rounds the cost
charges most leaves it where it was. Per pair the reverse is uneven (−4.6 / −7.9 against `sbrep`), the forward arms
are negative on both pairs at every k.

### Predictions scored

- G_3 ≈ +2.5 (≈ 0.7 T): **wrong**, −2.0. `Hinf` ≈ `H3` within 1: right (+0.8). `R3` − `sbrep` ≈ −2.5: wrong in size
  (−6.3), right in sign.
- Branch A 55 % / B 20 % / **C 15 %** (fired) / D 10 % / E < 5 %.
- `Hinf`'s first contact round within 0.1 of `sbrep`'s (90 %): right (3.22 / 3.22).

## Conclusion

**Rejected: the rushed approach is not a lever that can be handed back.** With the control policy's approach
substituted into the frozen `nc01` Trebuchet, the approach is restored exactly (first sight round 3.22, opening exchange
+2.78 HP, all as `sbrep`) and the tax is not recovered (G_3 −2.0 [−3.8, −0.1] against T +5.5); the reverse substitution
gives the control the whole tax. The 2026-12-09 bucket reading (loss in the opening, continuation slightly better) was
read as "the loss is the rushed approach"; it is instead a policy whose approach and continuation fit together, both
different from the control's. For D-013 this removes the measured mechanism behind its Trebuchet prediction: a grace
period would leave the approach uncharged, but restoring the approach alone does not restore the result. Whether a
policy *trained* under a grace period re-learns the control's whole play on this cell is a training question the frozen
swap cannot answer (eval-only cannot test joint retraining); by the rule D-013's Trebuchet prediction is "no change",
so the grace period has to be justified by the standoff cells (where a grace keeps 78–80 % of the charge,
[pre-reading](2026-12-08-no-contact-prereading.md)) or by a cheaper Trebuchet-only check, not by this cell's tax.

## Next steps

1. **D-013 (grace period)**: premise edited; its Trebuchet guard is now an open prediction ("no change" by this rule),
   not the reason for the build. If built, the Trebuchet run is the decisive arm, not a control.
2. Nothing else proposed: the swap is the cheapest eval-only reading of the approach and it is decided.
