# ExpectedDamage reward with each weapon's expected damage on a hit (D-025)

> **Bottom line** — *ExpectedDamage reward: static vs expected weapon damage* · kind `diagnostic` · verdict `in-progress`
> **Q:** How far does the expected-damage reward term move if each weapon's full-rack / short-range damage becomes its expected damage on a hit?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
Git: megamek-gym `8afd64c` (branch `d025-weapon-damage`, measured from a clean worktree), megamek not used (no JVM)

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

## Results

## Conclusion

## Next steps
