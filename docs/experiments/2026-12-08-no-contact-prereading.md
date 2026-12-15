# No-contact cost pre-reading: what each contact definition would charge, and where the controls' `time_cost` tax came from

> **Bottom line** — *No-contact cost pre-reading* · kind `diagnostic` · verdict `measured`
> **Q:** On stored Desert games, how many rounds would a no-contact cost charge, and where did the controls' time_cost tax come from?
> **A:** From short out-of-sight disengagements after contact (Jenner / Trebuchet make half as many under time_cost); a per-round cost would still charge them, but a 3-round grace would spare them and keep ~80 % of the charge.

Date: 2026-12-08 · Status: **concluded — the controls' tax is mostly priced by a no-contact cost too.** Design
committed (`f54a500`) before any reading. Q-a: Jenner **partial** (by 0.06 round), Trebuchet **not spared** (a C1 cost
charges their baseline play 2.1 / 4.2 rounds per game). Q-b: on both controls the source is **out of sight after
contact**: under `time_cost 0.2` the policies make about half as many short disengagements (1–2 rounds out of sight, then
a re-engagement worth +3 / +8 HP of expected exchange each), and in-sight play itself is not worse. A per-round
no-contact cost charges exactly those rounds; a grace of k = 3 (B2) would not (spells average 1.2–1.6 rounds) and still
charges 78–80 % of the standoff cells' baseline charge. Definitions A1–A4 differ by ≤ 0.7 rounds per game.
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

## Results (2026-12-08)

Scripts and outputs: `runs/analysis/no_contact_prereading_1208/` (`scripts/prereading.py` per-game table →
`prereading.json`, `scripts/report.py` → `report.txt`, `scripts/extra.py` → `extra.txt`), run with the main
checkout's venv interpreter on the worktree at `f54a500`, one process, ~3 min. **Every number below is measured here**
from the stored records; the records themselves are carried [C] (the scope close-out's reproduction gate). Check: W / L /
W − L of all 20 records equal the [scope close-out](2026-12-06-desert-standoff-scope.md#per-run-env-seeds-11000-greedy-cap-40--of-games)
table to the decimal.

### R1. Charged rounds per game (B1; kill round never charged), pooled over 2 × 1,000 games

Share of all rounds in brackets. A3 lies between A2 (upper bound) and A3' (lower bound): they differ by ≤ 0.3 rounds per
game on every cell, so no replay was needed.

| Cell | Arm | rounds | A1t | A1r | A2 | A3' | A4 | A1r + B2 (k = 3) | A1r + B3 |
|---|---|---|---|---|---|---|---|---|---|
| UrbanMech | `sb1202` | 21.0 | 13.9 (.66) | 14.2 (.68) | 14.8 (.70) | 14.9 (.71) | 14.9 (.71) | 11.4 (.54) | 4.5 (.21) |
| | `tc02` | 12.9 | 2.9 (.23) | 3.3 (.26) | 4.0 (.31) | 4.3 (.33) | 4.2 (.33) | 1.3 (.10) | 1.6 (.12) |
| Hunchback | `sb1202` | 18.3 | 13.4 (.73) | 14.0 (.77) | 14.2 (.78) | 14.2 (.78) | 14.2 (.78) | 10.9 (.60) | 4.9 (.27) |
| | `tc02` | 8.4 | 2.2 (.27) | 2.8 (.34) | 3.1 (.37) | 3.1 (.37) | 3.1 (.37) | 1.0 (.11) | 1.5 (.18) |
| Preta | `sb1202` | 20.3 | 8.8 (.43) | 8.9 (.44) | 8.9 (.44) | 9.0 (.44) | 9.0 (.44) | 5.9 (.29) | 7.6 (.37) |
| | `tc02` | 18.1 | 7.2 (.40) | 7.3 (.40) | 7.3 (.40) | 7.3 (.41) | 7.3 (.41) | 5.3 (.29) | 6.3 (.35) |
| Jenner (control) | `sb1202` | 13.0 | 1.9 (.15) | **2.1 (.16)** | 2.1 (.16) | 2.3 (.18) | 2.3 (.18) | 0.25 (.02) | 1.7 (.13) |
| | `tc02` | 10.5 | 1.0 (.09) | **1.1 (.11)** | 1.1 (.11) | 1.3 (.13) | 1.3 (.12) | 0.16 (.01) | 0.8 (.08) |
| Trebuchet (control) | `sb1202` | 9.0 | 3.9 (.43) | **4.2 (.46)** | 4.3 (.47) | 4.3 (.47) | 4.3 (.47) | 1.8 (.20) | 1.8 (.20) |
| | `tc02` | 7.6 | 2.3 (.30) | **2.5 (.33)** | 2.7 (.35) | 2.7 (.36) | 2.7 (.36) | 0.9 (.12) | 1.5 (.19) |

Per seed (A1r): the two seeds within 0.7 rounds of each other everywhere except Preta `tc02` (8.5 / 6.1).

By outcome (A1r charged / rounds, `sb1202`): UrbanMech W 4.0 / 11.9, L 3.6 / 11.8, **D 34.0 / 38.4**; Hunchback W 4.9 /
10.4, L 4.7 / 9.9, **D 36.2 / 37.7**; Preta W 3.1 / 15.8, D 30.2 / 38.8; Jenner W 2.2 / 13.1, L 1.5 / 12.4; Trebuchet W
3.3 / 8.3, L 3.5 / 8.3, D 15.1 / 18.9. The standoff cells' charge sits in the draws (89 / 96 % of their rounds), but
their wins also carry 4–5 charged rounds (the approach on a large board).

- **The definitions barely differ.** A1t (today's `has_los_current`, standing table, RL → enemy) charges 0.1–0.6 rounds
  per game *less* than A1r (rule heights, either way; the s measure's predicate); A1t ≠ A1r on 0.02–0.70 rounds per game
  (Hunchback most: prone units, as in the [obs-los gap](2026-12-06-obs-los-gap-and-cap80-column.md) reading). A2's
  range check adds ≤ 0.7 rounds (UrbanMech `tc02`: in sight beyond the range of what is left — a lost AC/10 leaves the
  Small Laser's 3 hexes); on the Preta A2 = A1r exactly (Light PPC 18 hexes covers the board). A3' / A4 add ≤ 0.3 more.
- **The kill step matters at this size.** 99 % of the Jenner's and 93 % of the Trebuchet's `sb1202` games end decided; a
  cost that charged the killing step (the terminal observation reads no line of sight) would add ~1 round per game,
  half again the Jenner's whole baseline charge (2.1).

### R2. Phase split of the games (A1r) and the exchange by bucket

Rounds per game: P = before first contact, O = out of sight after first contact, I = in sight; spells = re-contacts per
game (an O spell ended by sight) and their mean length.

| Cell | Arm | P | O | I | games with O | re-contacts / game | spell length | first contact (round, distance) |
|---|---|---|---|---|---|---|---|---|
| Jenner | `sb1202` | 0.40 | 1.68 | 10.93 | 65 % | 1.19 | 1.30 | 1.4, 4.9 |
| | `tc02` | 0.30 | 0.82 | 9.32 | 41 % | 0.56 | 1.23 | 1.3, 4.9 |
| Trebuchet | `sb1202` | 2.35 | 1.82 | 4.86 | 53 % | 0.77 | 1.62 | 3.0, 5.2 |
| | `tc02` | 1.02 | 1.49 | 5.05 | 36 % | 0.45 | 1.55 | 2.0, 6.3 |
| UrbanMech | `sb1202` | 9.75 | 4.47 | 6.75 | 63 % | 0.89 | 1.79 | 2.8, 9.9 |
| | `tc02` | 1.76 | 1.57 | 9.60 | 38 % | 0.51 | 1.78 | 2.8, 10.0 |
| Hunchback | `sb1202` | 9.12 | 4.94 | 4.24 | 57 % | 1.01 | 2.99 | 3.0, 6.9 |
| | `tc02` | 1.34 | 1.50 | 5.53 | 36 % | 0.46 | 2.09 | 2.3, 7.1 |

Net expected exchange per game (RL plan's expected damage − Princess's, HP; `exp`) by bucket, Δ = `tc02` − `sb1202`,
pooled [9401 / 9402]; actual damage (weapons + physical) as the check:

| Control | Δ(W − L) | opening | re-contact | continuing | total | actual: opening / re-contact / continuing |
|---|---|---|---|---|---|---|
| Jenner | −9.1 | −0.34 [−0.14 / −0.54] | **−1.62** [−1.42 / −1.82] | −0.75 [−1.72 / +0.22] | −2.72 | −0.40 / −2.01 / −1.94 |
| Trebuchet | −5.6 | −1.43 [−1.16 / −1.70] | **−2.73** [−2.26 / −3.20] | +1.55 [+1.40 / +1.70] | −2.60 | −2.36 / −4.38 / +2.92 |

Per event the exchange did not get worse: a re-contact is worth +3.04 → +3.58 (Jenner) and +7.93 → +7.40 (Trebuchet)
expected HP, a continuing in-sight round +1.42 → +1.50 and +6.09 → +5.68. What fell is the **number** of re-contacts
(1.19 → 0.56, 0.77 → 0.45 per game). The control games with an out-of-sight spell after contact go better than those
without, under both arms (Jenner `sb1202` W − L +40.7 with vs +12.3 without; Trebuchet +63.8 vs +53.1) — an
association, not shown causal here. The Trebuchet also meets earlier and farther out under `tc02` (round 3.0 → 2.0,
distance 5.2 → 6.3), with a worse opening (−1.43): a second, smaller source.

### Decision rule

- **Q-a** (A1r, pooled): Jenner n₀ 2.06, f 0.11 → **partial** (n₀ above 2 by 0.06; under A1t n₀ 1.91 → *spared*: the
  only definition that moves a control across a branch). Trebuchet n₀ 4.16 → **not spared** (A1t 3.92 → *partial*);
  f 0.33.
- **Q-b**: Δ(net expected exchange) is negative on both controls, the sign of Δ(W − L). Share of the negative Δ:
  Jenner re-contact **60 %** (opening 12 %, continuing 28 %; per seed 9401 continuing 52 %, 9402 re-contact 73 %; the
  actual-damage check splits re-contact 46 % / continuing 45 %, *mixed*), Trebuchet re-contact **66 %** (opening 34 %;
  continuing positive; the actual check the same) → **out of sight after contact** on both, with the approach second
  on the Trebuchet and in-sight play second on the Jenner.
- Implication per the rule: a no-contact cost charges the rounds the tax came from, **so the tax may stay**. Inference
  [I], not measured: the marginal price of a one-round disengagement is c under both forms (under `time_cost` through the
  round it adds to the game, under a no-contact cost directly), so the lever that cost the controls is priced alike.

### Predictions scored

- n₀ ≤ 3 on both controls (65 %): Jenner right (2.06), Trebuchet **wrong** (4.16). f ≤ 0.25 (60 %): Jenner right (0.11),
  Trebuchet **wrong** (0.33).
- Q-a Trebuchet spared (60 %): **wrong** (not spared); Jenner spared or partial (65 %): right (partial).
- Q-b in-sight play on at least one control (55 %): **wrong** (out of sight after contact on both).
- Standoff cells' A1r share ≥ 30 % in draws and ≤ 15 % in wins (70 %): draws right (89 / 96 %), wins **wrong** (33 / 47 %:
  the approach).
- Preta A2 = A1r within 0.2 rounds (90 %): right (identical).

### What the reading implies for the design note's open questions

1. **Contact definition**: the choice moves the charge by ≤ 0.7 rounds per game on any cell; A2's beyond-range guard
   matters only on a unit that has lost its long gun (UrbanMech). A1 as observed today (A1t) vs at rule heights (A1r)
   differs by 0.1–0.6 rounds. The definition is not where the controls' outcome is decided.
2. **Start rule**: B1 charges the controls' short disengagements (spells of 1.2–1.6 rounds). B2 with k = 3 charges
   0.25 / 1.8 rounds per game on the control baselines (−88 % / −57 % vs B1) and still 11.4 / 10.9 of the UrbanMech /
   Hunchback baselines' 14.2 / 14.0 (78–80 %): the only start rule here that separates the two — at the price the note
   names (a contact-counter feature, OBS_SIZE change). B3 is worse on both counts (charges the disengagements, misses the
   never-met stands: 4.5 / 4.9 of 14).
3. **Form**: nothing new; the [I] marginal-price argument says a C1 cost under B1 prices a disengagement as `time_cost`
   does.
4. **Dose**: under B1 at the same c the controls' baseline games carry ⅙ (Jenner) and ½ (Trebuchet) of `tc02`'s total
   charge, but the same price per disengagement round.
5. **Kill step**: never charging it matters: ~1 round per decided game, half again the Jenner's whole charge.
6. **Exemptions**: Preta charge 8.9 / 7.3 rounds per game, almost all in draws (30 per draw): it reaches the Preta's stand,
   as the [Preta stand](2026-12-08-preta-desert-stand.md) reading predicted.
7–8. Nothing measured here.
