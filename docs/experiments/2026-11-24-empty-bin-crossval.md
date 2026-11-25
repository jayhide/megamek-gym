# Emptied ammo bin: sim vs Java cross-validation

Date: 2026-11-24 · Status: in-progress
Git: megamek-gym `1031758`, megamek `06515dd384`

## Hypothesis

Commit `e7f94fe` made the sim spend autocannon / machine-gun ammo (it only spent missiles
before). The fix is unit-tested, but no validation game empties a bin, and eight UrbanMech runs
that replace BASELINES cells are training on it
([urbie finite ammo](2026-11-24-urbie-finite-ammo.md)).

Question: when an AC/10 bin runs dry, does the sim do what Java MegaMek does — in the counter and
the weapon's fireability, and in everything downstream of an empty bin?

Five checks, each with the prediction written from reading the Java source before any game was
compared (two exploratory Java games were played first to learn what the bridge reports; neither
emptied a bin):

| # | Check | Java (source reading) | Predicted sim vs Java |
|---|---|---|---|
| 1 | Counter and fireability: one round per AC/10 shot, no shot after the last | `AmmoWeaponHandler.useAmmo`; to-hit is impossible with 0 usable shots | **match** |
| 2 | Princess's firing choice as the bin drains | `Princess.calcAmmoConservation`: a to-hit probability floor that rises as shots run out (at aggression 5: no TN-12 shot with ≤ 3 rounds left, no TN-11 shot with 1 left) | **mismatch, rare**: the sim fires at any legal TN |
| 3 | Unit state with the bin empty | `Mek.isCrippled()` → `hasViableWeapons()`: an UrbanMech left with a Small Laser (3 damage, range 3) is *crippled*; `DEFAULT_BEHAVIOR` has forced withdrawal on, so Princess stops attacking unless fired on and walks to the nearest edge | **mismatch, outcome-changing**: the sim has no forced withdrawal, its Princess fights on with the laser and kicks |
| 4 | Critical hit on the empty bin's slot | the slot stays hittable (`CriticalSlot.isHittable` ignores the shot count) and absorbs a crit without exploding | **mismatch, small**: the sim drops empty bins from the crit pool |
| 5 | Heat, ammo cook-off with nothing left to explode | no AC/10 heat once it stops firing; the UrbanMech cannot reach heat 19 | **match** (not separately instrumented beyond the heat validators) |

**Decision rule** (exact comparisons, no tolerances; Java is ground truth):

- Check 1 fails → urgent: the retrained UrbanMech column is not trustworthy; fix the sim first.
- Check 1 passes and check 3 is confirmed in a Java game (Princess with an empty AC/10 stops
  closing / attacking, or leaves the board) → the counter fix is right but the UrbanMech games
  that reach an empty bin still end differently in Java; report as urgent with the share of games
  affected, and leave the scope decision (model forced withdrawal in the sim, or record it as a
  known simplification) to the user.
- Checks 2 and 4: port to the sim in this entry when the Java rule is small and exact; otherwise
  a BACKLOG row each with its size.

## Setup

- Workstation only, Java bridge + sim; no training, no box.
- UrbanMech UM-R60 mirror (the only sim unit an empty bin cripples: Hunchback, Locust, Jenner and
  Trebuchet keep ≥ 5 damage of energy weapons).
- Instruments: per-step `units[].ammo[].shots_remaining` and `firing_report` from the bridge
  (`roll_log.weapon_attacks` only records hits, so shots are counted from the bin);
  `reconstruct_unit` + the sim's `has_ammo_for` / `select_weapons_under_heat` on the same state;
  the real Princess's moves after her bin is empty.

## Runs

## Results

## Conclusion

## Next steps
