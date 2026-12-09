# Preta Desert: the standoff a stall price does not reach

Date: 2026-12-08 · Status: in progress (design committed before any quoted reading)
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

(pending)
