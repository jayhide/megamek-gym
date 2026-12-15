# Preta Desert: the standoff a stall price does not reach

> **Bottom line** — *Preta Desert stand* · kind `diagnostic` · verdict `measured`
> **Q:** What are the Preta Desert standoff games, and why does time_cost not remove them?
> **A:** A disarmed retreat: the Preta lost its Snub-Nose PPC in 96-100 % of standoffs and broke contact itself. A stall cost would push a disarmed Preta into a losing fight; at 6M the cost brings more arm losses (13 to 27 %).

Date: 2026-12-08 · Status: **concluded 2026-12-08 — a disarmed stand the policy walks into**: in 95–100 % of the Preta's
standoff games the RL unit has lost its Snub-Nose PPC (right arm) when contact breaks, Princess's is intact in ~99 %, and
the RL unit's own move breaks contact (92–97 %), at 1–3 hexes; a no-contact cost reaches the decision, but it would
price a Light-PPC Preta back into a fight against an armed one. The cost raises s at 6M by both more arm losses and
more standing from them (rule 3 "both"). Design committed (`c61286f`) before any reading.
Git: megamek-gym branch `preta-desert-stand` off master `02ffa7a`. No games: every reading is of stored
`loss_anatomy.py run` records (sim `39f3d84`-identical games, see the [Desert standoff](2026-12-06-desert-standoff-scope.md)
close-out's gate). megamek: not used. Workstation, one process, main checkout's venv interpreter.

## Question

BACKLOG row "Preta Desert: the standoff a stall price does not reach" (proposed by the
[Desert standoff](2026-12-06-desert-standoff-scope.md) close-out). In the Preta C-PRT-O mirror on Desert Mountain 2,
`time_cost` 0.2 / 0.1 leaves the standoff share s (round-cap draws with line of sight in ≤ 20 % of the last 10 rounds,
P + E) at 13–21 % [C], where the same cost takes the UrbanMech and Hunchback stand to ≤ 2 %; at 6M it *raises* s from
`b6m`'s 8.4 to 18.9 and takes back the budget's Δ(W − L) +18.5 (−16.5) [C]. Never-in-sight is ≈ 0 in every Preta run [C]:
these units meet. What do the standoff games look like round by round — who breaks contact, where, when, in what damage
state — and why does the cost not remove them? A no-contact cost is about to be designed for the standoff cells; whether
it can reach the Preta's stand decides whether the Preta goes into its experiment.

Carried context (Preta vs Hunchback, Woodland, [cap draws](2026-12-03-preta-hb-cap-draws.md),
[arm loss](2026-12-03-preta-arm-loss-and-cap.md)): the Preta's main gun is the Snub-Nose PPC in its right arm (weapon 0;
10 / 8 / 5 damage to 9 / 13 / 15 hexes); its other weapon is the head's Light PPC (5, minimum range 3). There the cap
draws were a *disarmed* standoff: four in five after the Preta lost the right arm. Here both sides are Pretas.

## Records

`runs/analysis/desert_standoff_1208/rec/cnn-mir-preta-desert-{tc02,tc01,tc02x6m,b6m,dl99}*-{9401,9402}.json.gz` and
`runs/analysis/loss_anatomy_1204/rec/cnn-mir-preta-desert-sb1202_{9401,9402}.json.gz` (`sb1202` baseline): 12
checkpoints × env seeds 1–1,000, greedy, cap 40, `--arm base`. Per game per round (`round_series`): positions and
line of sight both ways as the firing phase reads them, shots / hits / damage dealt each way, the usable weapons
(`ok`) of each side, heat, prone; per game the damage events and who moved first each round (`rounds_fire`).
For comparison the UrbanMech / Hunchback records of the same arms.

## Readings (committed before any is computed)

Standoff game = `loss_anatomy.cap_class` P or E (the close-out's s). Break round t = the last round in sight before
the cap window ends out of sight (the round after it is the first of the final out-of-sight run).

- **R1. Anatomy at the break.** Per arm: share of standoff games by (RL Snub-Nose usable / lost) × (Princess's
  Snub-Nose usable / lost) at round t; armor + structure lost each side by round t (from the damage events), who is
  ahead; round t and distance at t; the RL unit's and Princess's hexes over the last 10 rounds (most common).
- **R2. Who breaks contact.** At the final break (t in sight → t+1 out of sight), counterfactual line of sight on the
  board's standing-height table (`sim.los.LosTable`, the same geometry `firing_los` reads for standing units):
  *RL breaks* = Princess's new hex is still visible from the RL unit's old hex but not from its new one (the RL move
  alone breaks it); *Princess breaks* = the reverse; *both* = either move alone breaks it; *joint* = only the two
  moves together break it. Who moved first in round t+1. Agreement of the table with the record's `sees` at t / t+1
  reported (prone / water states differ); disagreeing breaks are counted apart.
- **R3. Why the cost does not reach it — composition vs conduct.** Per arm, per game the state class at round 15
  (RL Snub-Nose lost by then or not) and the standoff rate within each class. The `tc02x6m` − `b6m` and `tc02` −
  `sb1202` differences in s decomposed into a *composition* part (Σ Δshare × baseline rate) and a *conduct* part
  (Σ arm share × Δrate). Also matched seeds: of the arm's standoff seeds, the baseline's outcome on the same seed.

## Decision rule

1. **Who stands.** If the RL unit's move alone breaks contact (*RL breaks*) in ≥ 60 % of the standoff games of every
   arm → "the policy walks out": the out-of-sight rounds are the policy's choice, so a no-contact cost prices exactly
   the decision that makes the stand. If *Princess breaks* ≥ 60 % on every arm → "Princess walks out": a no-contact
   cost can only push the RL unit to chase. Otherwise "mixed", reported per arm.
2. **Disarmed.** If the RL unit's Snub-Nose is lost at round t in ≥ 60 % of the standoff games (pooled over the arms,
   and on ≥ 4 of 6 arms) → "disarmed stand": the RL unit leaves (or stays out of) a fight it no longer carries the
   gun for; a stall price reaches it only as a choice between paying and that fight, so the Preta needs the fight
   (firing control / melee) more than a price. If it is lost in ≤ 30 % → "armed stand".
   In between → "partly disarmed".
3. **Why the cost does not reach it.** If the composition part is ≥ 2/3 of the `tc02x6m` − `b6m` difference in s →
   "the cost raises it by putting more games into the disarmed state" (haste: more exchanges, more arm losses);
   if the conduct part is ≥ 2/3 → "same states, the cost makes the policy stand more from them"; else both.

The answer to the BACKLOG question = rule 1 × rule 2: a no-contact cost "can reach" the stand only if rule 1 says
"the policy walks out"; whether it would reach it *usefully* depends on rule 2 (disarmed: the price forces a losing
fight).

## Predictions (committed)

- Rule 1: "the policy walks out" 45 %, mixed 40 %, Princess 15 %.
- Rule 2: "disarmed" (either the RL Snub-Nose lost) 50 %, partly 35 %, armed 15 %.
- Rule 3: composition ≥ 2/3 40 %, conduct ≥ 2/3 35 %, both 25 %.

## Results

All numbers measured here from the stored records (12 checkpoints × 1,000 games; reading scripts
`runs/analysis/desert_standoff_1208/scripts/read{,2,3}.py` (gitignored; `read.py` imports from the worktree path it ran in), ~30 s, one process), except those marked [C] (carried
from the close-out). Standoff games per arm (two seeds pooled): `sb1202` 393, `tc02` 341, `tc01` 358, `b6m` 168,
`tc02x6m` 378, `dl99` 370 (= the close-out's s × 2,000 games; per-seed P / E splits are the close-out's).

### R1. Anatomy at the break (standoff games, both seeds pooled)

| Arm | RL Snub-Nose lost at t | Princess's lost at t | both armed | lost armor + structure by t, RL / Princess | t median (seeds) | distance at t ≤ 3 |
|---|---|---|---|---|---|---|
| `sb1202` | **97.9** | 0.3 | 1.8 | 57.4 / 57.4 | 13 / 10 | 80 % |
| `tc02` | **97.9** | 0.0 | 2.1 | 57.0 / 56.8 | 9 / 8 | 87 % |
| `tc01` | **97.0** | 1.4 | 2.2 | 59.3 / 59.7 | 10 / 9 | 91 % |
| `b6m` | **96.4** | 3.6 | 2.4 | 58.8 / 71.1 | 34 / 36 | 93 % |
| `tc02x6m` | **99.5** | 0.3 | 0.5 | 56.1 / 58.1 | 8 / 7 | 95 % |
| `dl99` | **96.7** | 1.1 | 3.0 | 57.3 / 56.7 | 10 / 12 | 67 % |

- The Preta's Desert stand is a **one-sided disarmed stand**: the RL unit has lost its main gun (weapon 0, the right
  arm's Snub-Nose PPC; the loss round shows a right-arm hit or the right arm lost in ~83 % of the losses, the rest a
  critical hit on the weapon or a side-torso loss), keeps the head's Light PPC (any weapon usable 96–100 %), and is
  *not* behind on damage (equal armor + structure lost, except `b6m` where Princess has lost more). Princess's own
  Snub-Nose is intact in 96–100 %.
- Contact breaks early (median round 7–13; `b6m` the exception at 34–36, after a median of 6 contact episodes against 1–3
  elsewhere) and at close range (distance ≤ 3 at the last in-sight round in 67–95 %).
- Where: over rounds 31–40 Princess stands at (5,3) / (6,4) (61–92 % of the unit-rounds, `dl99` and `b6m` 79–83 % at
  (5,3)); the RL unit on the north rows y 0–3 ((5,0), (6,1), (6,2), (8,2), (8,3), (9,2) the most common, spread over
  more hexes than hers).

### R2. Who breaks contact (final break, the table agreeing with the record's line of sight at t and t+1)

| Arm | breaks read (agree) | RL alone | Princess alone | either alone | only both | RL move suffices |
|---|---|---|---|---|---|---|
| `sb1202` | 372 (95 %) | **90.1** | 1.6 | 2.2 | 6.2 | 92.2 |
| `tc02` | 338 (99 %) | **83.1** | 3.8 | 9.2 | 3.8 | 92.3 |
| `tc01` | 353 (99 %) | **88.4** | 3.7 | 5.4 | 2.5 | 93.8 |
| `b6m` | 152 (90 %) | **93.4** | 2.6 | 3.9 | 0.0 | 97.4 |
| `tc02x6m` | 377 (100 %) | **73.2** | 3.4 | 23.3 | 0.0 | 96.6 |
| `dl99` | 368 (99 %) | **82.6** | 2.4 | 13.9 | 1.1 | 96.5 |

Per seed RL-alone ranges 59 (`tc02x6m` 9401, where "either alone" is 39) to 94 %. The RL unit moves in the round
after the break in 90–100 % of the breaks, Princess in 21–60 %; the RL unit moves first in that round in 39–63 %
(no initiative pattern). The 31 breaks with both units armed split RL 52 / either 26 / Princess 23 %.

### R3. Composition vs conduct (class = RL Snub-Nose lost by round 15; all 2,000 games per arm)

| Arm | share disarmed by r15 | s given disarmed | s given armed | disarmed class W / L / D |
|---|---|---|---|---|
| `sb1202` | 23.8 | 74.2 | 2.6 | 8.0 / 15.3 / 76.7 |
| `tc02` | 23.1 | 71.3 | 0.7 | 12.7 / 13.6 / 73.7 |
| `tc01` | 22.7 | 72.5 | 1.9 | 11.2 / 14.1 / 74.7 |
| `b6m` | **13.2** | **45.3** | 2.8 | 14.3 / 14.0 / 71.7 |
| `tc02x6m` | 27.1 | 69.0 | 0.3 | 14.6 / 14.8 / 70.7 |
| `dl99` | 18.3 | 78.4 | 5.1 | 6.0 / 11.2 / 82.8 |

- `tc02x6m` − `b6m`: Δs **+10.5 = composition +5.9 + conduct +4.6** (56 / 44 %). `tc02` − `sb1202`: −2.6 = −0.5 − 2.1.
  `b6m` − `sb1202`: −11.2 = −7.5 − 3.7 (the budget's gain is two thirds fewer disarmings).
- Matched env seeds: of `tc02x6m`'s 378 standoff games, `b6m` won 283, lost 44, drew 19 and stood in 32 on the same
  seeds (the arms' play diverges early, so these are different games, not the same game ending differently).

### Beside the rule: what the stand avoids (not committed beforehand)

Princess's fire-plan expectation against the RL unit's own, per in-sight round, in reward units ((RL − Princess) / 20,
the expected-damage term's scale): with the Snub-Nose **+0.16 to +0.22**, without it **−0.02 to −0.09** (`b6m` +0.04).
So after the arm the fight in sight costs a few hundredths a round on the shaping term; its decided outcomes in the
disarmed class are about even (W 6–15 / L 11–15 of 100). A flat `time_cost` is charged in sight as out of it, so it
separates the stand from that fight only through game length; reading (not measured): from a disarmed state the fight
does not end the game soon enough to be worth it, so the policy pays the cost either way and keeps the draw.

## Decision rule: which branches fired

1. **"The policy walks out"**: the RL unit's move alone breaks contact in 73–93 % of the standoff games of every arm
   (pooled per arm; the rule's ≥ 60 % holds on every arm, on 11 of 12 seeds, `tc02x6m` 9401 59 %), its own move
   suffices in 92–97 %; Princess alone ≤ 4 %.
2. **"Disarmed stand"**: the RL unit's Snub-Nose is lost at the break in 96–100 % of the standoff games, on 6 of 6 arms.
3. **"Both"**: composition 56 %, conduct 44 % of the `tc02x6m` − `b6m` difference; neither reaches 2/3.

Predictions: rule 1 "walks out" (45 %) right; rule 2 "disarmed" (50 %) right, and far stronger than predicted (almost
no armed stand); rule 3 "both" (25 %) right.

## Conclusion

**The Preta Desert stand is a disarmed retreat, and the RL unit takes it.** After losing the right-arm Snub-Nose PPC
(in about a quarter of the games by round 15, a seventh at 6M), an even-on-armor Preta with only the head's Light PPC
steps out of sight, usually from 1–3 hexes, and waits north of the ridge while Princess, still armed, holds (5,3) /
(6,4). With the gun intact the policy almost never stands (s 0.3–5 % of armed games). So the answer to the BACKLOG
question is: a no-contact cost **can reach** this stand — the out-of-sight rounds follow the policy's own move — but what
it would price is a choice between waiting and a Light-PPC Preta fighting an armed one (expected-damage term negative
per round in sight, decided games about even). Expect it to turn the Preta's standoff draws into decided games about
evenly (the UrbanMech / Hunchback `tc02` pattern [C]), not into net wins.

**Why the flat cost does not move it, and why at 6M it undoes the budget.** The flat cost is paid in sight too, so it
does not make the disarmed fight more attractive than the wait (reading above). At 6M, `b6m`'s gain is mostly that the
Preta loses the arm less often (23.8 → 13.2 % by round 15) and stands less from it (74 → 45 %); with the cost
(`tc02x6m`) the arm goes as often as at 3M (27.1 %) and the stand rate after it returns to 69 %: both parts of the gain
are lost, about equally (rule 3 "both"). The budget's lever on this cell is exposure (keeping the arm), the movement
behaviour the [Woodland arm-loss entry](2026-12-03-preta-arm-loss-and-cap.md) found [C]; the cost's haste works against
it.

## Next steps

1. **No-contact cost experiment: include the Preta as the disarmed-stand cell**, predicted to trade (draws → W and L
   about evenly), read with the same rule; not as a cell the price is expected to "solve well".
2. **Preta Desert arm exposure at 6M vs 3M** (proposed BACKLOG row): `weapon_loss.py`-style reading of how the RL
   Preta loses the right arm in `b6m` vs `sb1202` / `tc02x6m` (to-hit, range, hexes moved), from new seeded games
   (the stored records do not keep per-shot data). Decides whether the 6M gain is the Woodland exposure mechanism.
3. Fire control / melee: a disarmed Preta keeps the Light PPC, a left-arm punch and its left-arm retractable blade
   (a club, not ported in the sim's melee: `docs/sim-status.md` "Princess kick / punch"); whether a learned melee step
   could make the disarmed fight pay is a question for the melee step, not here.
