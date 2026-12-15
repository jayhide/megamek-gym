# The "getting up" piloting roll, the last round of a Java game, and five review findings

> **Bottom line** — *The getting-up piloting roll and the last round of a Java game* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim roll piloting when a prone unit stands, as Java does, and what else did the Java traces and a review find?
> **A:** Get-up roll ported, exact on Java's dice; ejection, CASE, engine-slot and Princess heat-budget errors fixed. Replays moved cells within about 8 points (UrbanMech +10); leg-loss game end left for later.

Date: 2026-11-25 · Status: concluded 2026-11-25
Git: megamek-gym `a61cbcb` → `c8b120e` → `367da2a` (sim, after the third review), megamek `17b785f961` → `adf8f69edb`

## Hypothesis

[The template cross-validation](2026-11-25-unit-template-crossval.md) found that the sim rolls
nothing when a prone unit stands, where Java rolls piloting and a failure is another fall; and that
the terminal observation of a Java game carries no units and no roll log, so the ammo-explosion
rule fixed in `01542f5` was argued from the round before rather than observed. The retrains are
held for the first. Two parts:

**A. Get-up roll.** Java traces first (failed and passed attempts, with and without MP left), then
the sim: the roll, the fall and everything Java does with it (damage, facing, pilot roll, heat per
attempt, the extra movement turn), for the RL unit and the sim's Princess; whether Java's Princess
weighs the failure chance; what a prone unit's legal moves are after a failed attempt.

**B. Terminal observation.** Add the final unit states and the last roll log to the VICTORY
observation; assert the ejection directly; explain the stripped-torso Hunchback duels that ended in
round 1.

Written before any get-up trace beyond the two rolls seen yesterday.

Predictions:

1. Java: a failed attempt costs the 2 MP and 1 heat, is a fall in place (damage tonnage / 10 round
   up in one 5-point group, new facing, pilot-damage roll), and the unit gets another movement turn
   while MP remains, in which it can try again. Princess ignores the failure chance in her path
   ranking (source: `getMovePathSuccessProbability` skips the roll) unless the roll is 10+.
2. Replays (eight checkpoints, 200 greedy games, as yesterday): no mirror cell moves more than
   the ±7 noise; games get longer by under a round. The asymmetric cell (Preta vs Hunchback, the
   Preta at TN 6 against the Hunchback's 5) moves against the Preta by 0–5 points.
3. B confirms the ejection: the terminal observation of `ammo_explosion_trace` shows a unit removed
   with its center torso intact, after a crit on the loaded bin. The round-1 ends of the first
   stripped-torso duels are the same event.

Decision rule:

- Every Java behavior the sim reproduces is asserted exactly against a trace; what the sim
  simplifies (the policy does not get a second decision inside a round) is stated in
  `docs/sim-status.md`.
- Replays as yesterday: a cell that moves more than ±7 is flagged superseded.
- If B contradicts `01542f5`, that rule is corrected (or reverted) before anything else and the
  report says so first.

**Added while running (director, from the independent review of `0ae05f4` / `01542f5`):** the
ammo-explosion rule of `01542f5` is wrong for the Preta (CASE: no ejection); a lost side torso must
add its engine slots as engine hits; a crit must mark one slot, not the whole item; the explosion
test must assert the ejection directly; and whether Princess's heat budget should count stand-up
heat. Each was verified against Java here before the sim changed.

## Setup

- Workstation only, JVMs on ports 17000+, no training.
- Java bridge (megamek `adf8f69edb`): the terminal observation carries `final_units` (every unit
  that took part, removed ones included, with `removal_condition`, `crew_ejected`, `crew_dead`) and
  the last `roll_log`; every unit reports `auto_eject` and `has_case`.
- Java traces (dual-bot, state injected, pinned seeds; all are fixtures): `get_up_trace`,
  `ammo_explosion_trace`, `ammo_ejection_trace`, `preta_case_trace`, `trebuchet_torso_trace`,
  `jenner_torso_trace`, `preta_cookoff_trace`, `hunchback_cookoff_trace`,
  `jenner_fire_after_move_trace`. 41 further exploratory games (mine and the reviewer's) were run
  through the crit-state validator.
- Replays: as in the previous entry (200 greedy games, seed 1, `--no-save`, clean worktrees), the
  same eight checkpoints plus the predicted-reply and oracle-reply arms of Preta vs Hunchback
  (seed 9501), at `0186364` (before any of today's rule changes), `01542f5` and `c8b120e` (final).

## Results

### A. The "getting up" roll (commit `1319558`)

What Java does (traces; prediction 1 held in every part):

| | Java | Sim before | Sim now |
|---|---|---|---|
| The roll | piloting vs base roll + terrain; TN 5 for a healthy Trebuchet | none: always stands | `Game.piloting_target` (skill, small cockpit, +3 gyro hit, +2 hip, +1 other leg actuator) + terrain |
| Cost of an attempt | 2 MP, 1 heat, pass or fail | 2 MP, heat since `0ae05f4` | same |
| A failure | a fall in place: direction d6 → new facing (facing + d6 − 1) and hit table (front / right / rear / left), 5 damage for 50 t in one location, pilot-damage roll (1 hit seen); the unit is prone again | — | the same fall, without the pilot roll (the sim has no pilot hits) |
| After a failure | another movement turn while MP used < run MP: 95 legal moves after one failed attempt (252 fresh), 31 after two, all but one of them standing; a Trebuchet (run 8) gets up to four attempts | — | the unit keeps trying while it has the MP; once up it takes the chosen facing (if it meant to stay) or walks toward the chosen destination with the MP left. More than walk MP spent is a run |
| Princess | does not weigh the roll in her ranking (`getMovePathSuccessProbability` skips it); treats herself as immobile when the roll is 10+ (`isImmobilized`, source) | — | same |

Validation: Java's own dice for both units of `get_up_trace` (fail, fail, pass; and pass) replayed
through `_execute_move` give the same fall facings, hit-table sides, locations, per-location armor,
MP used and final facing, and the hex / facing the sim ends on is a move Java offered on that turn
(`tests/test_val_get_up.py`).

Fall rules corrected with it, for every fall in the sim: the direction die and its hit table (the
sim drew a uniform facing and always used the front table, so no fall ever landed on rear armor),
damage round(tonnage / 10) half up (Preta 5, Jenner 4; the sim floored: 4, 3), 5-point groups.

**Not reproduced:** the second decision. In Java the policy (or Princess) chooses again after a
failed attempt; in the sim the continuation is fixed. Legal-move enumeration for that second turn
is still not in the sim (the row "Partial-move second turn" in `docs/sim-status.md`).

### B. Terminal observation; the ejection; the round-1 ends

`final_units` settles what the previous entry inferred:

| Game | What ended it (terminal observation) |
|---|---|
| `ammo_ejection_trace` (Hunchback, one AC/20 round, seed 2) | crit on the loaded bin; center torso at 16 armor / 3 internal, head intact, 2 engine hits; `crew_ejected`, not dead; unit removed (salvageable). **The ejection alone takes the unit out.** |
| `ammo_explosion_trace` (same, seed 4: the game the previous entry pinned) | both lasers hit the left torso first, then the bin: all 20 points go inward to a center torso of 16. Removed as devastated, crew ejected. The previous entry's argument ("20 points cannot destroy it") was wrong for this game — the reviewer's finding 4 — though its conclusion was right. |
| First stripped-torso duels (both left torsos bare, full bins), round-1 ends on seeds 1, 2, 3 | seed 1: an AC/20 to the head (crew dead). Seeds 2 and 3: ammo explosions (100 points, devastated). |
| Preta, AMS bin (seeds 3, 4, 5 here; 4 of 12 in the review) | left torso and arm gone, center torso untouched, engine hits 0 → 2, **the Preta plays on**; `auto_eject` false |

**`01542f5` was right for five units and wrong for the Preta** (prediction 3 held for the Hunchback
and missed the CASE exception). Corrected in `1226469`.

### C. Review findings (commits `1226469`, `c8b120e`)

| # | Finding | Java (verified here) | Sim now |
|---|---|---|---|
| 1 | CASE unit must not eject | `Game.addEntity` turns auto-eject off for a unit with CASE; bridge: Preta `auto_eject` false, the other five true. Crit path and heat cook-off path both leave the Preta in the game with its left torso gone | `UnitTemplate.auto_eject` (in the all-unit template comparison); crit and cook-off both go through one rule; cook-off explodes the most destructive bin instead of all |
| 2 | Side torso lost → its engine slots are engine hits | Preta 0 → 2 in every game that lost the torso; a third hit ends it. Also seen: a lost location takes its heat sinks (Trebuchet leg: capacity 18 → 16) and jump jets (Jenner right torso: jump 5 → 3). Only the Preta has side-torso engine slots (crit tables) | `_destroy_location` does all three; depth-1 water cooling counts working leg sinks only |
| 3 | A crit marks one slot | other slots of a destroyed multi-slot weapon / blade / double sink stay hittable; a later crit on one is spent | `Unit.spent_slots`, per-location engine slot hits |
| 4 | Explosion test passes without ejection | see B | two tests on `final_units`, one per mechanism |
| 5 | Heat budget vs stand-up heat | **the other way round**: `calcHeatTolerance` = capacity − `getHeat()` + 5, and `getHeat()` holds nothing of this round. Trace: a cold Jenner (capacity 10) fires all 15 heat after a jump and after a walk | pending walk / run / jump / engine-crit heat removed from the budget (it had been subtracted since the budget was written) |

Finding 3 is validated the strong way: Java's crits are applied to a sim unit through
`critical_pool` and after every observation the hittable slots of every surviving location, the
engine hits, destroyed sinks, heat capacity and jump MP must equal Java's
(`tests/sim_validation/test_crit_state.py`). Zero mismatches over the six fixture traces and the
41 exploratory games, which include repeat hits on spent slots, torso and leg loss, and the Preta's
engine going 0 → 2 → 3.

### D. Found and not changed

1. **A unit prone with a destroyed leg is out of the game in the sim (`Game._is_unit_dead`), and one
   with both legs gone is destroyed. Java has neither rule.** In a dual-bot trace a Trebuchet loses
   a leg in round 2, the other in round 3, and plays to round 11. Share of games the rule ends, on
   the final sim (200 greedy games; RL unit out / opponent out):

   | Checkpoint | RL out by the rule | Opponent out by the rule | Games |
   |---|---|---|---|
   | Hunchback mirror | 17 | 24 | 200 |
   | Trebuchet mirror | 10 | 25 | 200 |
   | Jenner mirror | 39 | 48 | 200 |
   | Preta mirror | 13 | 27 | 198 decided |
   | UrbanMech mirror | 25 | 29 | 156 decided |
   | Preta vs Hunchback (reach) | 2 | 28 | 165 decided |

   For the opponent the rule stands in for Princess's forced withdrawal (a legless unit is
   crippled and she walks it off); for the RL unit it is a loss Java does not hand out. Left alone
   because it is a game-end rule that belongs with the forced-withdrawal decision.
2. **Piloting-roll target numbers are never compared with Java's.** `_roll_psr` (20+ damage, kicks,
   crit-triggered rolls) adds +1 per gyro hit and nothing for leg actuators or a destroyed leg;
   Java's base roll adds +3, +1 each and +5 (source). Not traced: `inject_state` gyro hits do not
   change Java's TN (the injection marks slots destroyed, the roll counts slots hit).
3. **No pilot damage** in the sim (falls, head hits, ammo explosions).
4. Stochastic seed 1: `test_downtown_damaged_firing` fails ("no rounds with firing_report"), the
   same at `0186364` before any of this (baselined).

### E. Replays

Greedy win % (wins / losses / draws of 200; mean rounds).

| Checkpoint | before `0186364` | `01542f5` | final `c8b120e` |
|---|---|---|---|
| Hunchback mirror, Woodland | 74.0 (148/52/0; 8.5) | 75.0 (150/46/4; 7.5) | 75.0 (150/48/2; 7.4) |
| Trebuchet mirror, Woodland | 85.5 (171/28/1; 8.1) | 87.5 (175/25/0; 6.1) | 87.0 (174/23/3; 6.5) |
| Trebuchet mirror, BattleForce 2 | 88.5 (177/23/0; 8.6) | 88.5 (177/22/1; 7.1) | 87.0 (174/25/1; 7.5) |
| Jenner mirror, Woodland | 74.5 (149/47/4; 10.8) | 73.5 (147/51/2; 9.3) | **66.5** (133/66/1; 10.2) |
| Locust mirror, Woodland | 91.5 (183/17/0; 9.8) | 91.0 (182/18/0; 9.8) | **83.5** (167/33/0; 9.9) |
| UrbanMech mirror, Woodland (`-ammo`) | 49.0 (98/41/61; 23.3) | 53.5 (107/44/49; 19.3) | **59.0** (118/38/44; 18.7) |
| Preta mirror, Woodland | 75.0 (150/44/6; 17.3) | 74.0 (148/50/2; 16.0) | 78.5 (157/41/2; 15.2) |
| Preta vs Hunchback, reach 9501 | 74.0 (148/2/50; 30.0) | 76.0 (152/11/37; 27.4) | 76.5 (153/12/35; 26.0) |
| Preta vs Hunchback, predicted reply 9501 | 84.5 (169/9/22; 26.0) | 82.0 (164/10/26; 24.5) | 83.0 (166/18/16; 23.6) |
| Preta vs Hunchback, oracle reply 9501 | 84.0 (168/13/19; 25.0) | 86.0 (172/8/20; 23.2) | 85.5 (171/8/21; 22.1) |

- **Three cells move more than ±7 against the before column and are flagged superseded**: Jenner
  Woodland −8.0, Locust Woodland −8.0, UrbanMech Woodland (finite ammo) +10.0. Prediction 2 ("no
  mirror cell moves more than ±7") was wrong for the two light units. These are frozen policies on
  a changed sim (the fast units' TN-7 get-up rolls, rear-armor falls, and for the Jenner a fifth
  weapon every round), not a measurement of what a retrained policy scores.
- The Preta-vs-Hunchback arms keep their order on seed 9501 (76.5 < 83.0 < 85.5); the reach arm's
  losses stay at the `01542f5` level (12 of 200) although the Preta no longer ejects — the Preta
  that loses its left torso now carries 2 engine hits.
- Get-up attempts on the final sim: a quarter to a third of a damaged unit's stand-ups include at
  least one fall (Hunchback mirror: 28 of 87 for the RL unit, 31 of 129 for the opponent).

### F. Third review (of `1319558` / `1226469` / `c8b120e`), same day

The review confirmed the heat budget, get-up mechanics, fall tables, CASE, location loss and
per-slot crits against Java, and found the following. Fixed in the order given, one commit each:

| # | Finding | Evidence | Commit |
|---|---|---|---|
| 1 | "Princess stays down at 10+" is not Java: `isImmobilized` only orders her moves (`Princess.java:2176`) and gates ejection while falling back (`:2624`); she tries to stand at any target number | source only (state injection cannot make a Princess-owned unit prone) | `2c5ce88` |
| 2 | Regression of `1319558`: a prone unit with a destroyed gyro, whose only legal moves are turns in place, rolled a get-up for each (and fell on TN 11) | source (`MoveStep.java:2219-2249`); sim test | `5890107` |
| 3 | Fall damage is halved in water | **Java trace**: Jenners and Trebuchets failing to stand in depth-1 water take 2 per fall; `water_fall_trace` replays exactly | `367da2a` |
| 4 | A hip hit hides the same leg's other actuator hits in the piloting target | source only (`BipedMek.java:324-335`) | `15c5e59` |
| 5 | Heat phase: shutdown is rolled before the ammo explosion and a surviving Preta keeps the result; the exploding bin is the one with the highest one-shot damage, ties to most total | source only (`HeatResolver.java:658` / `:797`, `TWGameManager.java:24322-24336`); the automatic shutdown at heat 30+ fixed with it is in the cook-off traces | `3de4675` |

Corrections to this entry from the same review:

- **The Jenner's −8 in section E is mostly the heat budget (`c8b120e`) alone**, not the get-up
  rolls and rear-armor falls named there: in the reviewer's harness the Jenner mirror goes
  143 / 57 / 0 → 120 / 75 / 5 across that single commit. With the budget no longer counting
  movement heat the sim Jenner fires all five weapons and runs hot (RL rounds at heat ≥ 10: 3 →
  184 of ~1750; shutdowns 0 → 5, cook-offs 0 → 3 in 200 games), where Java's fire control would
  fall back to an arms-flipped plan (`FireControl.java:2362-2371`). The budget is right; the plan
  selection around it is not a port of Java's. **No Jenner training on this sim** until that is
  closed (BACKLOG).
- Not listed in section C: since `1226469` each of the six center-torso engine slots is hittable
  once (`firing.py`, `engine_slot_hits`); before, all six stayed in the pool until the third hit.
- The crit-state validator checks the bookkeeping of Java's crits, not the sim's own choice or
  number of crits; the cook-off and location-loss validation classes assert Java-side facts.

## Conclusion

1. **A (confirmed):** the get-up roll is in the sim, exact against Java on Java's own dice, for the
   RL unit and Princess; the one thing not reproduced is the policy's second decision after a
   failed attempt.
2. **B (confirmed, with a correction):** an ammo explosion removes a unit by ejection alone — seen
   directly — unless the unit has CASE. `01542f5` removed the Preta too; fixed.
3. **C:** all five review findings acted on; four as stated, the fifth reversed by the trace.
4. **Recorded cells:** Jenner, Locust and UrbanMech (finite-ammo) Woodland mirrors are flagged
   superseded on frozen policies; all ten replayed cells should be retrained on `c8b120e` or later.
5. **Still different from Java in ways that decide games:** the leg-loss game end (D1, a fifth to
   two fifths of games), piloting-roll target numbers of damaged units (D2), pilot damage (D3),
   forced withdrawal.

## Next steps

1. Decide the leg-loss rule together with forced withdrawal (D1). Cheapest arm: eval-only replays
   with the rule off for the RL unit only.
2. Piloting-roll TNs against Java (D2): fix the `inject_state` gyro / actuator hook, one damaged-unit
   trace, exact TN comparison per trigger.
3. Size pilot damage from Java traces (D3).
4. The second movement decision after a failed get-up (legal moves with MP already spent), if the
   Java-side RL bridge is ever used for more than validation.
