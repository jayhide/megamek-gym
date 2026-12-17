# ExpectedDamage reward with each weapon's expected damage on a hit (D-025)

> **Bottom line** — *ExpectedDamage reward: static vs expected weapon damage* · kind `diagnostic` · verdict `measured`
> **Q:** How far does the expected-damage reward term move if each weapon's full-rack / short-range damage becomes its expected damage on a hit?
> **A:** A per-unit rescale, not a reorder: term x0.79 Trebuchet, x0.93 Jenner, >=0.995 Preta and controls; candidate argmax moves on <=1.9 % of decisions. Rule: user decision (unit factors differ).

Date: 2026-12-16 · Status: concluded 2026-12-16
Git: megamek-gym `8afd64c` (sim; design committed `e70ddc8` before any number was read; branch `d025-weapon-damage`, measured from a clean worktree), megamek not used (no JVM)

## Background

`reward_mode: expected` (every scoreboard config) pays each step
`(E[damage RL -> enemy] - E[damage enemy -> RL] - enemy expected melee) / 20`
(`reward.ExpectedDamageReward`). Per weapon in each side's fire plan it adds `P(hit) x damage`, where
`damage` is the observation's static field (`Unit.to_obs_dict`, the same field Java's
`ObservationBuilder` writes):

- a cluster weapon counts its **whole rack**: SRM 6 = 12, SRM 4 = 8 (missiles x 2), as if every
  missile hit;
- a variable-damage weapon counts its **short-range** damage: the Snub-Nose PPC = 10 at every range.

What actually lands on a hit, by the sim's own rules (checked, not assumed):

- cluster weapons: `firing.resolve_volley` rolls 2d6 on the cluster table (`unit.cluster_hits`,
  Java `Compute.missilesHit`); the only modifier the sim applies is the target's AMS (-4 on one
  missile attack per phase, `firing.assign_ams`). The table's expectation over 2d6 is 4.00 missiles
  of an SRM 6 (8.00 damage, 0.667 of the rack) and 2.64 of an SRM 4 (5.28, 0.660);
- the Snub-Nose PPC: `unit.weapon_damage_at_range` at `volley.dist` (`firing.effective_distance`):
  10 up to 9 hexes, 8 at 10-13, 5 at 14-15, matching Java `ISSnubNosePPC.getDamage` (10 / 8 / 5 at
  short 9 / medium 13 / long 15).

Units affected: Trebuchet TBT-5S (2 x SRM 6, 3 x Medium Laser), Jenner JR7-D (SRM 4, 4 x Medium
Laser), Preta (Snub-Nose PPC, Light PPC; it also carries the AMS). Hunchback, Locust and UrbanMech carry
neither (controls). The AMS only reduces SRMs fired *at the Preta*; no trained pairing puts an SRM
carrier against the Preta, so the AMS case is not exercised here (noted, not measured).

## Hypothesis

A-priori factors (all weapons in a plan, same hit chance): Trebuchet 31 / 39 = 0.795 of the static
side total; Jenner 25.3 / 28 = 0.903; Preta 1.0 within 9 hexes, (8 + 5) / 15 = 0.867 at 10-13 and
(5 + 5) / 15 = 0.667 at 14-15 (Light PPC in range), where its hit chance is low. The SRMs and Medium
Lasers share range brackets (3 / 6 / 9), so for the Trebuchet and Jenner the correction is close to a
**per-unit rescale** of both sides' terms; in a mirror the difference rescales by the same factor.
Prediction: the term shrinks by ~20 % (Trebuchet) / ~10 % (Jenner), ~0 % (Preta, most fire within 9
hexes), 0 (controls); the ordering of candidate moves by the term barely changes (argmax unchanged on
>= 95 % of decisions) except possibly on the Preta at long range; in the asymmetric Preta / Hunchback
pairings the change is one-sided (only the Preta's side moves) and small.

## Design

Measurement only: no training, no change to reward code, defaults or the sim. Script
`tools/analysis/expected_damage_probe.py`: plays seeded greedy games of stored checkpoints on the
current sim (the checkpoint's own config, `MegaMekConfig.from_saved`) and, wrapping
`Game._build_firing_report` in the script only, annotates every weapon entry of each firing report
with its static damage (the observation's field) and its expected damage on a hit at the volley's
effective distance. The reward's own `ExpectedDamageReward.compute` is recomputed beside it as a check
(the script's static term must equal it on every step).

- **Per-step / per-episode size**: 100 games per cell (env seeds 1..100), every RL step: static term,
  corrected term, by side (RL -> enemy, enemy -> RL, in damage points) and by range band of the
  firing-phase distance (1-3, 4-6, 7-9, 10-13, 14+).
- **Ordering**: in the first 20 games, at every decision, up to 16 candidates (the policy's top 8
  hexes with their greedy facing + 8 random legal moves; `oracle.OracleWorker.make_candidates`,
  facing alternatives off), each played on a `Game.clone` with one shared seed per decision; the term
  of the resulting step under both definitions. Per decision: Kendall tau between the two orders,
  whether the argmax changes, and the share of candidate pairs whose order flips (pairs whose static
  terms differ by > 0.01).

Cells (checkpoint, Princess it was trained against):

| Cell | Checkpoint | Trained on |
|---|---|---|
| Trebuchet mirror, Woodland | `cnn-mir-treb-woodland-sb1202__9401` | `609ff52` (old Princess) |
| Trebuchet mirror, Desert Mtn 2 | `cnn-mir-treb-desert-sb1202__9401` | `609ff52` (old) |
| Jenner mirror, Woodland | `cnn-mir-jenner-woodland-sb1202__9401` | `609ff52` (old) |
| Preta mirror, Desert Mtn 2 | `cnn-mir-preta-desert-sb1202__9401` | `609ff52` (old) |
| Preta mirror, Woodland | `cnn-mir-preta-woodland-const-ea1216__9401` | `ede0a2a` (new Princess, after `66c6f3b`) |
| Preta vs Hunchback, Woodland | `cnn-preta-hb-reach-pr1201__9501` | `381d7bc` (old) |
| Hunchback vs Preta, Woodland | `cnn-hb-preta-reach-sb1202__9501` | `609ff52` (old) |
| Hunchback mirror, Woodland (control) | `cnn-mir-hbk-woodland-const-ea1216__9401` | `ede0a2a` (new) |

All games are played against the current master's Princess; a checkpoint trained against the old one
plays a little off its training distribution, which only changes which states are visited, not the
per-state comparison.

## Decision rule (fixed before any number is read)

Per cell, with Δ = corrected - static term per step and c the least-squares factor of the corrected
on the static term (through the origin):

1. **Ordering material** if, on decisions with at least two candidates whose static terms differ, the
   argmax changes on more than 5 % of them, or more than 5 % of the qualifying candidate pairs flip.
2. **Rescale only** if not (1) and the residual mean |corrected - c x static| is at most 10 % of mean
   |static|.

Verdict: **small, close the direction** if no cell is ordering-material and every cell is a rescale
only (the effect is then a per-unit change of the normalizer: report the factors). **User decision**
if any cell is ordering-material, or the residual exceeds 10 % in any cell, or the factors differ
across units by more than 0.15 (one-sided by unit), or a range band's mean Δ points the other way to
the cell's (one-sided by range).

## Runs

All measured on 2026-12-16 from the worktree at `8afd64c` (compiled pathfinder, fingerprint `d7c9b24c`), as
workstation jobs (`ws.py run --label d025`, two at a time, ~2-3 min per cell). Records:
`runs/analysis/d025/<cell>.jsonl` (per game: every step's terms by side and weapon kind, the candidate
terms of the ordering games), `<cell>.log`, `summary.json` (`expected_damage_probe.py summarize`). 100
games per cell, env seeds 1-100, greedy; ordering in games 1-20. The script's static term equalled
`ExpectedDamageReward.compute` on every step (it raises otherwise). The Desert cells failed once on the
board lookup (no `--megamek-dir`; option added) and were rerun; no other failure.

## Results

Term = the reward component as paid (damage / 20). Δ = expected-damage term - static term. c = least-squares
factor through the origin, resid = mean |expected - c x static| / mean |static|. Ordering: decisions with
static terms of the candidates more than 0.01 apart ("qual."); argmax changed = the static argmax is no longer
an argmax of the expected term; flips = share of candidate pairs (static gap > 0.01) whose order reverses.

| Cell | steps | mean \|static\| | mean Δ | mean \|Δ\| | c | resid | episode sum static -> expected | qual. decisions | argmax changed | flips | Kendall τ p10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Trebuchet mirror, Woodland | 1,020 | 0.435 | -0.082 | 0.090 | 0.793 | 1.9 % | 4.09 -> 3.25 | 186 | 1 (0.5 %) | 0.75 % | 0.94 |
| Trebuchet mirror, Desert | 1,212 | 0.268 | -0.050 | 0.056 | 0.794 | 2.3 % | 2.95 -> 2.34 | 216 | 4 (1.9 %) | 1.00 % | 0.96 |
| Jenner mirror, Woodland | 968 | 0.227 | -0.004 | 0.023 | 0.933 | **10.7 %** | 1.58 -> 1.55 | 200 | 3 (1.5 %) | 0.78 % | 0.92 |
| Preta mirror, Woodland (new Princess) | 1,529 | 0.262 | -0.000 | 0.000 | 0.999 | 0.2 % | 3.07 -> 3.06 | 316 | 2 (0.6 %) | 0.02 % | 1.00 |
| Preta mirror, Desert | 2,159 | 0.093 | -0.000 | 0.000 | 0.999 | 0.4 % | 1.25 -> 1.25 | 354 | 2 (0.6 %) | 0.14 % | 1.00 |
| Preta vs Hunchback, Woodland | 1,882 | 0.281 | -0.002 | 0.002 | 0.995 | 1.1 % | 5.05 -> 5.01 | 415 | 3 (0.7 %) | 0.17 % | 1.00 |
| Hunchback vs Preta, Woodland | 1,008 | 0.388 | +0.003 | 0.003 | 0.998 | 0.9 % | 3.07 -> 3.11 | 205 | 0 | 0.06 % | 1.00 |
| Hunchback mirror, Woodland (control) | 1,004 | 0.391 | 0.000 | 0.000 | 1.000 | 0.0 % | 3.58 -> 3.58 | 167 | 0 | 0.00 % | 1.00 |

By side, damage points per firing step (P(hit)-weighted, static -> expected):

| Cell | RL -> enemy | enemy -> RL |
|---|---|---|
| Trebuchet Woodland | 12.36 -> 9.87 (0.799) | 4.22 -> 3.37 (0.799) |
| Trebuchet Desert | 9.49 -> 7.57 (0.798) | 4.58 -> 3.66 (0.799) |
| Jenner Woodland | 6.64 -> 6.33 (0.953) | 2.89 -> 2.65 (0.917) |
| Preta Woodland | 7.43 -> 7.42 | 2.90 -> 2.89 |
| Preta Desert | 4.47 -> 4.46 | 3.30 -> 3.29 |
| Preta vs Hunchback | 6.55 -> 6.51 | 1.18 -> 1.18 |
| Hunchback vs Preta | 9.55 -> 9.55 | 2.85 -> 2.79 |
| Hunchback mirror | 11.54 -> 11.54 | 4.37 -> 4.37 |

- **Trebuchet: a clean 0.80 rescale of both sides.** Its SRM 6s make up ~60 % of each side's static expectation
  (Woodland: cluster 7.46 of 12.36 RL, 2.54 of 4.22 enemy) and share the Medium Lasers' range brackets, so the
  whole term scales by the cluster factor 0.667 on that share; the residual is 2 %. Every range band moves the same
  way (Woodland Δ term -0.10 / -0.14 / -0.06 at 1-3 / 4-6 / 7-9 hexes, 0 beyond 9 where nothing fires).
- **Jenner: small, but not a pure rescale.** Its SRM 4 is 14 % of its own side's static expectation and 24 % of
  the enemy's (the RL unit's fire plan leaves the SRM out more often), so the two sides shrink by different
  factors (0.953 / 0.917) and the residual is 10.7 % of a small term (mean |Δ| 0.023 per step, 0.17 per
  episode).
- **Preta: only beyond 9 hexes, where little fires.** The Snub-Nose PPC's 8 / 5 applies at 10-13 / 14+ hexes:
  83 of 1,529 Woodland steps and 167 of 2,159 Desert steps, with Δ term -0.006 and -0.000 there. In the
  asymmetric pairings the change is one-sided, as expected: only the Preta's side moves (Preta vs Hunchback 10-13
  hexes: -0.50 points of the RL's own damage, Δ term -0.025 on 135 steps; Hunchback vs Preta: +0.013 there).
- **Range: no band points the other way** to its cell's mean Δ.
- **Ordering:** at most 1.9 % of decisions (Trebuchet Desert, 4 of 216) have a different best candidate by the
  term, at most 1.0 % of candidate pairs reverse, Kendall τ median 1.00 in every cell.
- **AMS not exercised**: no trained pairing fires SRMs at the Preta; there the expected term would also take the
  AMS's -4 on one missile attack.

## Conclusion

The correction is a **per-unit rescale of the term, not a reordering**: x0.79 for the Trebuchet, x0.93 (with a
10.7 % non-rescale residual on a small term) for the Jenner, x0.995-1.0 for the Preta and the controls; the term's
preferred move changes on at most 1.9 % of decisions. The hypothesis held (predicted ~0.80 / ~0.90 / ~1.0, argmax
unchanged on >= 95 %).

Decision rule: no cell is ordering-material, but the **user-decision branch fires** on two of its clauses: the
factors differ across units by 0.21 (> 0.15: Trebuchet 0.79 against 1.0 on the Preta / Hunchback cells) and the
Jenner's residual is 10.7 % (> 10 %). Both read as size, not direction: each specialist trains on its own
pairing, so a per-unit factor acts as a change of that unit's normalizer (Trebuchet 20 -> ~25), i.e. a ~20 %
lighter damage term against win / loss, cover and location destruction for the Trebuchet only. The reward-shaping
entry found that shifting weight toward win / loss hurts monotonically
([2026-09-02](2026-09-02-reward-shaping.md)), so the uncorrected rescale is not known to be harmless.

For the user: (a) **keep the reward as it is** (the static field is what Java's observation carries; the term's
preferred moves barely change), or (b) **adopt the expected damage with the next retrain** as a correctness
change of the reward, which by these numbers is mostly a Trebuchet reweighting; a training arm on the Trebuchet
mirror would be the only way to see whether that reweighting matters. Recommendation: (a) for now; if (b), fold
it into the batched retrain rather than giving it its own arm, since the ordering-level change (<= 2 % of
decisions) is below what a 2-seed arm can resolve.

## Next steps

- None queued. If the user picks (b): one switch (`expected_damage_on_hit` or similar) in `reward.py`, sim-first,
  and the AMS case (the target's AMS on one cluster attack) worked out with it.
