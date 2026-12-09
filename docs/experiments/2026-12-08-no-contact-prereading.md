# No-contact cost pre-reading: what each contact definition would charge, and where the controls' `time_cost` tax came from

Date: 2026-12-08 · Status: **design committed before any reading** (results below once read).
Git: megamek-gym worktree of branch `no-contact-prereading` at `3d5e090` (sim = last commit under `megamek_gym/`:
`cb63d91`). Stored records only: no games, no training, no JVM, no change to code, configs or defaults.

## Question

The no-contact cost ([design note](../no-contact-cost-design.md), the "Pre-reading, no training") is the user's open
design. Before the user picks its contact definition (question 1), start rule (2) and dose (4): on the stored greedy games
of the 3M baseline `sb1202` and the `time_cost 0.2` arm `tc02` on the five Desert Mountain 2 mirror cells (UrbanMech,
Hunchback, Preta; controls Jenner, Trebuchet), (a) how many rounds per game would a no-contact cost charge under each
candidate contact definition, and (b) where did the controls' W − L loss under the flat cost come from — the approach
before first contact, rounds out of sight after contact, or in-sight play? If the controls' games have few no-contact
rounds and their loss came from in-sight play, a no-contact cost should spare them; if the loss came from the approach
or from out-of-sight rounds after contact, it would keep the tax.

## Records

`loss_anatomy.py run --arm base` records, env seeds 1–1,000, greedy, cap 40, seeds 9401 / 9402 per cell:
`sb1202` from `runs/analysis/loss_anatomy_1204/rec/` (gzip), `tc02` from `runs/analysis/desert_standoff_1208/rec/`
(plain JSON). The scope close-out showed this tree's games equal to the stored `sb1202` records (reproduction gate) [C].
20 records, 20,000 games.

Per round of a game (`round_series`, `exp`): positions and line of sight as the units stand to fire (`sees`,
`firing.unit_los` each way), usable weapons after the round (`ok`), shots / hits / damage dealt per side, physical damage,
and each side's fire-control plan expected damage (`exp`). The reward's view of a round is the state at its end
(`_reward_view`); positions do not change after movement, so the post-movement reading is the round-end one.

## Readings (design)

**Contact definitions per round** (B1: every no-contact round is charged; the round that ends a decided game is never
charged — design-note question 5's lean):

- **A1t** — the observation's own `has_los_current` as built today: the standing `LosTable` from the RL unit's hex to the
  enemy's (`Game._los_from_rl`), recomputed from `pos`.
- **A1r** — line of sight either way at the firing rule's heights (`any(sees)`): what `obs_los_rule` would give and the
  standoff measure s's predicate.
- **A2** — A1r and distance ≤ the longest long range among either side's usable weapons (`ok`, template ranges).
- **A3'** — either side's fire-control plan has expected damage > 0 (`exp`). Stand-in for A3 "a shot was possible": a
  plan with positive expected damage needs a weapon in range and arc at TN ≤ 12; it leaves out a shot fire control holds
  (heat), so A3' ⊆ A3 ⊆ A2 (up to arc). Read as A3's lower bound, A2 its upper bound; no replay unless the two bounds
  disagree enough to change an answer (≥ 1 round per game on a control).
- **A4** — a shot was taken or a physical attack made by either side (shots > 0 or physical damage > 0).

Also, for A1r, the start rules **B2** (charged only from the 3rd consecutive no-contact round) and **B3** (only after
first contact).

**R1. Charged rounds.** Per cell × arm × seed: mean charged rounds per game for each definition, share of all rounds,
and the mean by outcome (W / L / D). For `tc02`'s games: f = charged rounds / all rounds = the share of `tc02`'s
per-round charge a no-contact cost at the same c levies on the same games.

**R2. Phase split of the controls' games** (A1r): per game the rounds before first contact (P, approach), rounds out of
sight after first contact (O), and in-sight rounds (I), `sb1202` vs `tc02`. The **net expected exchange** per round =
the RL plan's expected damage − Princess's (`exp`, HP), summed per game into three buckets:
**opening** (the first in-sight round: where the approach lands the meeting), **re-contact** (the first in-sight round
after an O spell: where a disengagement lands the next meeting), **continuing** (every other in-sight round: in-sight
play). Δ = `tc02` − `sb1202` per bucket, per seed and pooled. Check: the same split on actual damage dealt − received
(weapons + physical, `round_series`); descriptive extras: distance and RL heat in in-sight rounds, first-contact round
and distance.

## Decision rule (committed before any reading)

**Q-a (does a no-contact cost spare the controls?)**, on A1r, per control, pooled over seeds:
- **spared** if on the `sb1202` games the charged rounds per game n₀ ≤ 2 and on `tc02`'s games f ≤ 0.2: a no-contact
  cost at c charges the controls' play ≤ ⅕ of what `tc02` charged;
- **not spared** if n₀ ≥ 4 or f ≥ 0.4;
- **partial** otherwise.
A2 / A3' / A4 are reported beside it; a definition that moves a control across a branch is named.

**Q-b (where the controls' tax came from)**, per control, pooled over seeds, on the expected exchange:
- if Δ(net expected exchange per game) has the sign of Δ(W − L) (negative), the bucket holding ≥ 50 % of the negative Δ
  names the source: **approach** (opening), **out-of-sight after contact** (re-contact), **in-sight play**
  (continuing); no bucket ≥ 50 % → **mixed**, naming the two largest;
- if it does not have the sign of Δ(W − L), **not explained by the exchange** (read the actual-damage check and the
  extras, and say so).
Implication drawn per branch: *in-sight play* → a no-contact cost does not charge where the tax came from (it should
go, carried as inference); *approach* or *out-of-sight after contact* → a no-contact cost charges those rounds, so the
tax may stay.

## Predictions (committed before any reading)

- Controls' `sb1202` games: n₀ (A1r) ≤ 3 rounds per game on both (65 %); f on `tc02` ≤ 0.25 (60 %).
- Q-a: Trebuchet **spared** (60 %), Jenner **spared** or **partial** (65 %).
- Q-b: **in-sight play** on at least one control (55 %); approach on the other or mixed.
- Standoff cells (UrbanMech / Hunchback `sb1202`): A1r charges ≥ 30 % of rounds in draws, ≤ 15 % in wins (70 %); A2 =
  A1r within 0.2 rounds per game on the Preta (its Light PPC reaches 18 hexes; 90 %).
