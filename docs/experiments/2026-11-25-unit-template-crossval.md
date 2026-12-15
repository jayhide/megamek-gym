# Every sim unit template against Java; leg / head heat sinks; stand-up heat

> **Bottom line** — *Every sim unit template against Java* · kind `validation` · verdict `confirmed`
> **Q:** Beyond three known gaps, does every sim unit template agree with Java on everything a pristine-unit comparison can see?
> **A:** Templates clean after three small fixes, each within replay noise. Two rule errors found outside them: an ammo explosion did not end the unit (fixed) and no piloting roll to stand up (fixed later).

Date: 2026-11-25 · Status: concluded 2026-11-25
Git: megamek-gym `e1be5e9` → `01542f5`, megamek `2d7238c7be` → `17b785f961`

> **Correction, 2026-11-25 (later the same day, [get-up roll entry](2026-11-25-get-up-roll.md)):** the
> ammo-explosion rule below is right for five units and wrong for the Preta. A unit with CASE does
> not auto-eject (`Game.addEntity`), so the Preta loses its left torso and plays on; `01542f5` removed
> it. Fixed in `1226469`. The trace argument in section 3 ("a 20-point explosion cannot destroy it")
> was also wrong for the pinned seed-4 game, where the explosion did destroy the center torso; the
> ejection is now asserted directly from the terminal observation. The replay column `01542f5` is
> kept as measured.

## Hypothesis

Two targeted Java comparisons on 2026-11-24 each found an outcome-changing sim rule error
([preta double heat sinks](2026-11-24-preta-double-heat-sinks.md),
[empty-bin cross-validation](2026-11-24-empty-bin-crossval.md)); both noted that
`validate_unit_template` runs on the Trebuchet only. Question: does every sim unit template agree
with Java on everything the bridge reports for a pristine unit, and are the three gaps named in the
BACKLOG row real (Trebuchet leg heat sinks, the UrbanMech's head heat sink, 1 heat per stand-up
attempt)?

Written before any Java unit dict was collected for the five non-Trebuchet units.

Predictions:

1. **Existing comparison (BV, walk / run / jump MP, per-location armor / internal, weapon count,
   damage, ranges) on all six units: 0–1 mismatches.** These are the fields people look at, and
   five of the six units have trained to plausible win rates.
2. **Fields the validator does not compare today but the bridge reports (tonnage, weapon heat,
   ammo bins and shots, critical-slot tables, heat sinks per location, pilot skills): at least one
   mismatch beyond the named gaps.** The two errors found yesterday were both of this class.
3. **The three named gaps are real**: Java cools a Trebuchet standing in depth-1 water by 4 more
   than the sim; the UrbanMech's head has a heat-sink critical slot the sim lacks; Java adds 1 heat
   per stand-up attempt.
4. **Effect on recorded results: small** (≤ 2 win points on any replayed checkpoint) for the named
   gaps: depth-1 water is rare on the training boards, a head slot changes one crit roll in
   hundreds, and standing up is rare for a unit that is still fighting.

Decision rule:

- Every mismatch is confirmed against a Java trace (the unit dict or a scripted game), then the sim
  changes to match Java; assertions exact. The validator is extended to every unit and to every
  pristine-unit field the bridge reports, so the next wrong template fails a test.
- Each rule change is sized by replaying existing checkpoints of the affected unit: 200 greedy
  games, same seeds, clean worktrees at the commit before and after. A cell moves by more than its
  binomial noise (about ±7 points at n = 200, 95 %) → the recorded cell is flagged superseded;
  otherwise the record stands.
- Anything found and not fixed is listed with the units it affects.

## Setup

- Workstation only; JVM tests on ports 17000+. No training.
- Java bridge (megamek `17b785f961`): each unit now reports `weight`, per-weapon `heat` and `slots`,
  per-bin `explosion_damage` and `crit_state.crit_slots` — every non-empty critical slot of every
  location with its name and `CriticalSlot.isHittable()`. `validate_unit_template` compares all of
  it, plus pilot skills, the AMS, ammo bins and leg-mounted sinks, for all six units
  (`tests/test_val_unit_state.py::TestEveryUnitTemplate`; a second test puts the three old template
  values back and checks that each fails the comparison).
- Java traces (dual-bot, both units holding position, state injected): pristine unit dicts of all
  six units; two prone Trebuchets at heat 19; a Trebuchet in depth-1 water and a Locust on the
  BattleForce 2 bridge deck; Hunchback duels with an exposed left torso and one AC/20 round.
  Fixtures `standup_heat_trace`, `water_heat_trace`, `ammo_explosion_trace` (pinned seed);
  tests `tests/test_val_template_gaps.py`.
- Sizing: 200 greedy games, `eval.py --deterministic --seed 1 --no-save`, eight existing
  checkpoints, from clean worktrees at `0186364` (before), `0ae05f4` (templates + heat) and
  `01542f5` (+ ammo explosion). Same seed, not paired game by game (a rule change shifts the
  dice stream), so each cell carries about ±7 points of noise.

## Runs

No training runs. Replay logs were not persisted (`--no-save`); the table below is the record.

## Results

### 1. The template comparison on every unit

| Field class | Units compared | Mismatches |
|---|---|---|
| BV, walk / run / jump MP, armor / internals, weapon count, damage, ranges (the old comparison) | 6 | 0 (the Preta's "weapon count 2 vs 3" was the validator: Java lists the AMS as a weapon) |
| Tonnage, gunnery / piloting, weapon heat, weapon slots, AMS presence / location | 6 | 0 |
| Ammo bins: weapon fed, location, shots, explosion damage | 6 | 0 |
| Hittable critical slots, all 8 locations | 6 | **2**: UrbanMech head heat sink missing (named gap); the Preta's CASE counted as a hittable slot (new) |
| Leg-mounted heat sinks | 6 | **1**: Trebuchet 0 vs 4 (named gap) |

Prediction 1 held (0). Prediction 2 held narrowly: one new template error, and a small one — Java
never lands a crit on CASE (`hittable = false`), the sim gave it one of five left-torso slots, so
every other Preta left-torso slot (two engine, AMS, AMS ammo) was hit 4/5 as often as in Java.
**The templates are otherwise clean**: nothing a pristine-unit comparison can see is still wrong.

### 2. The three named gaps (prediction 3: all real)

| Gap | Java trace | Sim before | Fixed |
|---|---|---|---|
| Trebuchet leg sinks | standing in depth-1 water, heat 28 → 6 (sinks 18 + 4) | 28 → 10 | `leg_heat_sinks=4` |
| UrbanMech head sink | head table: life support ×2, sensors ×2, cockpit, heat sink | no heat sink slot | `heat_sink_slots[HD] = 1` |
| Stand-up heat | prone Trebuchet at heat 19 stands in place on one get-up roll: 19 → 3 (= +1 walk +1 stand-up −18) | 19 → 2 | `Unit.standup_attempts`, +1 each |

`-m stochastic --rng-seed 7 -k jenner_heat_generation`, which failed by exactly 1, passes: the
heat validator now counts the roll log's "getting up" rolls.

### 3. Found on the way, outside the templates

| Finding | Java | Sim before | Status |
|---|---|---|---|
| Water cooling on a bridge deck | Locust at heat 19 on the BattleForce 2 bridge (2,6), elevation 0: → 9, no water bonus (`Mek.sinksUnderwater`: elevation ≥ 0). Its neighbour in the depth-1 hex (2,5): → 5 | cooled the unit on the deck as if it stood in the water (→ 5) | **fixed** (`0ae05f4`) |
| **Ammo explosion from a critical hit** | the unit leaves the game: the pilot auto-ejects on any ammo explosion (`TWDamageManager`: `ammoExplosion && mek.isAutoEject()`; auto-eject is on by default, conditional ejection off). Trace (`ammo_explosion_trace`): a Hunchback with one AC/20 round in an armorless left torso, facing 13 points of laser damage a round, takes a crit on its dry bin in round 1 and plays on; in round 4, with a pristine center torso, head and legs, the game ends in the attacker's favor. Three of eight such games ended in a round where neither 13 damage nor a 20-point explosion's damage could destroy the unit; none continued after a loaded bin was hit | the explosion destroyed the location only (the unit only for a center-torso / head bin): a side-torso bin never killed | **fixed** (`01542f5`) |
| **"Getting up" piloting roll** | a prone unit that stands rolls piloting; a failure is another fall and it stays prone (seen: a Trebuchet fails, stays down, stands next round) | **no roll: a prone unit that spends MP always stands** | **not fixed** (below) |
| Water partial cover on a bridge deck | source only (not traced): the +1 applies to a unit standing *in* depth-1 water | `compute_to_hit` adds +1 for a target on the bridge hex too | not fixed; one hex, (2,6) on BattleForce 2 |
| Destroyed leg sinks | `sinksUnderwater` skips destroyed sinks | the depth-1 bonus keeps counting them | not fixed; negligible |

The ammo-explosion rule is the outcome-changing one. The final state of a game is not in any
observation (the terminal observation carries no units and no roll log), so the trace test asserts
what is visible: the dry-bin crit that does not end the game, the outcome, and the state one round
earlier that rules out every other way to lose the unit. The Java source is unambiguous, and the
heat-phase cook-off in the sim already removed the unit.

### 4. Size of each change on existing checkpoints

Greedy win % (wins / losses / draws of 200; mean game length in rounds).

| Checkpoint | before `0186364` | templates + heat `0ae05f4` | + ammo explosion `01542f5` |
|---|---|---|---|
| `cnn-mir-hbk-woodland-reach__9401` | 74.0 (148/52/0; 8.5) | 75.0 (150/48/2; 8.3) | 75.0 (150/46/4; 7.5) |
| `cnn-mir-treb-woodland-reach__9401` | 85.5 (171/28/1; 8.1) | 81.5 (163/35/2; 8.2) | 87.5 (175/25/0; 6.1) |
| `cnn-mir-treb-bf2-reach__9401` | 88.5 (177/23/0; 8.6) | 89.5 (179/18/3; 8.8) | 88.5 (177/22/1; 7.1) |
| `cnn-mir-jenner-woodland-reach__9401` (`…052226`) | 74.5 (149/47/4; 10.8) | 76.5 (153/44/3; 10.4) | 73.5 (147/51/2; 9.3) |
| `cnn-mir-locust-woodland-reach__9401` (`…052210`) | 91.5 (183/17/0; 9.8) | 91.0 (182/18/0; 9.8) | 91.0 (182/18/0; 9.8) |
| `cnn-mir-urbie-woodland-ammo__9401` | 49.0 (98/41/61; 23.3) | 50.0 (100/40/60; 22.9) | 53.5 (107/44/49; 19.3) |
| `cnn-mir-preta-woodland-reach__9401` | 75.0 (150/44/6; 17.3) | 77.5 (155/42/3; 16.1) | 74.0 (148/50/2; 16.0) |
| `cnn-preta-hb-reach__9501` (Preta vs Hunchback) | 74.0 (148/2/50; 30.0) | 78.5 (157/4/39; 28.5) | 76.0 (152/11/37; 27.4) |

- **No cell moves by more than the ±7 noise**, so by the decision rule no recorded cell is flagged
  superseded. Prediction 4 held for the named gaps (the `0ae05f4` column).
- The ammo-explosion rule changes how games end rather than who wins a mirror (it hits both sides
  alike): games are 1–2 rounds shorter for the Trebuchet (8.1 → 6.1, 8.8 → 7.1), Jenner and
  Hunchback, 3.6 shorter for the UrbanMech with draws 60 → 49 of 200. The Locust is unchanged (its
  bin is in the center torso, fatal before and after).
- In the one asymmetric pairing the direction is against the RL side: Preta vs Hunchback losses
  2 → 4 → 11 of 200 (the Preta carries AMS ammo in its left torso), draws 50 → 37.

### 5. The gap that is not fixed: no "getting up" roll

Counted on the `01542f5` replays (stand-ups from prone at the start of a move, 200 games each):

| Checkpoint | RL unit: stand-ups (games) | Opponent: stand-ups (games) | Piloting TN of those rolls |
|---|---|---|---|
| Hunchback mirror, Woodland | 89 (68) | 128 (90) | 5: 189, 6: 9, 7: 17, 8–9: 2 |
| Trebuchet mirror, Woodland | 42 (38) | 132 (96) | 5: 129, 6: 27, 7: 13, 8: 5 |
| UrbanMech mirror, Woodland | 22 (18) | 8 (8) | 5: 15, 6: 10, 7: 4, 8: 1 |
| Jenner mirror, Woodland | 47 (40) | 66 (58) | 5: 42, 6: 26, 7: 42, 8: 3 |
| Locust mirror, Woodland | 38 (34) | 59 (47) | 5: 67, 6: 22, 7: 6, 8: 2 |
| Preta vs Hunchback (reach 9501) | 47 (44) | 26 (25) | 5: 3, 6: 58, 7: 11, 8: 1 |

In Java each of these is a 2d6 roll against the TN (5: fails 6 in 36; 7: 15 in 36); a failure is a
second fall (damage, still prone that round unless MP remains for another try, 1 more heat per
try). In the sim all of them succeed. A third to a half of Hunchback and Trebuchet mirror games
contain at least one such roll per side, a fifth to a quarter of the other pairings' (the Preta's small cockpit makes its base TN 6). Not implemented here: the faithful version needs the
fall, the retry with remaining MP (Java gives the unit another movement turn) and a prone
cross-validation fixture, which did not fit the time box.

## Conclusion

1. **Templates**: with the comparison widened to everything the bridge can report for a pristine
   unit and run on all six units, three template values were wrong (two known, one new, all
   small) and are fixed; the rest agree exactly. The cheap, mechanical class of error is closed
   and guarded by a test.
2. **The three named gaps are real** and fixed, each against a Java trace; their effect on existing
   checkpoints is inside the noise, as predicted.
3. **The larger finds were rules, not templates**: an ammo explosion removes the unit in Java
   (fixed), and Java rolls piloting to stand up (not fixed). Neither is visible to a pristine-unit
   comparison; both were found by reading the trace of a scripted situation.
4. **Recorded cells**: none flagged superseded by the ±7 rule. The retrains should run on
   `01542f5` or later; whether to wait for the get-up roll is the director's call (see the
   BACKLOG row).

## Next steps

1. **"Getting up" piloting roll** (all six units; a third to a half of Hunchback / Trebuchet games).
   Java trace of a failed and a passed attempt with MP left over, then `_execute_move`; size it by
   the same replays. Workstation, 2–3 h.
2. **Terminal observation without units / roll log**: the last round of every Java game is
   invisible to cross-validation (the reason the explosion test argues from the round before).
   Add both to the VICTORY observation; then assert the ejection directly.
3. **Bridge-deck water partial cover**: one firing-telemetry trace with a target on (2,6) of
   BattleForce 2, then one condition in `compute_to_hit`.
4. A scripted-situation sweep for the remaining "Implemented" rows of `docs/sim-status.md` whose
   validation column is a patrol trace (falls, physical attacks on prone units, shutdown): the two
   rules above sat under rows marked Implemented.
