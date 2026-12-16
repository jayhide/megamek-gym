# To-hit numbers below 2 and the sinks of a blown-off limb (T-431, T-430)

> **Bottom line** — *To-hit numbers below 2 and a blown-off limb's sinks* · kind `sim-port` · verdict `ported`
> **Q:** Does Java clamp a to-hit number below 2, and does a blown-off limb's heat sink still dissipate in Java and in the sim?
> **A:** No floor in Java (0, -2 reported, any roll hits): the sim's max(2, tn) is gone, only reports change (339 of 10,440 shots). Blown-off sinks: the sim already had Java's rule, the crit-state replay did not.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `fix-t431-t430` off `repin-seeds-t280` `0ec8ea3`; megamek: the `port-firectl` build (upstream `1ead294a6b` + bridge + `rl-firectl-dump`), read only, no new dump field

## Hypothesis

Two sim-vs-Java differences from the [seed re-pins](2026-12-16-seed-repins.md):

- **T-431**: Java reports a to-hit number of 0 or -2 (a running attacker next to a prone immobile
  mek), the sim's `compute_to_hit` returns `max(2, tn)`. Expected: Java has no floor and the
  number only reads differently; whether a 2 still hits decides if anything else moves.
- **T-430**: a blown-off limb's sinks still dissipate in Java (`trebuchet_torso_trace` seed 10,
  round 5: Java 4 destroyed / capacity 14, the replay 6 / 12). Expected: a sim port.

## Java's rules (source of `megamek` upstream `1ead294a6b` + bridge)

### T-431: to-hit below 2

- `TargetRoll.getValue()` returns the sum of the modifiers, no floor (TargetRoll.java:103-105).
  `ComputeToHit` has no clamp; its automatic successes are other cases (buildings, swarm, VGL,
  ComputeToHit.java:540, 1111-1154). A to-hit of 0 or -2 is a number like any other.
- Weapon attacks: the dice are rolled in the handler's constructor whatever the number; the report
  takes the "roll to hit" branch with the raw number (WeaponHandler.java:1012-1025), and
  `bMissed = roll < toHit` (WeaponHandler.java:1036). So a 2 hits anything below 3. Margin of
  success uses `Math.max(2, toHit)` (WeaponHandler.java:933, only for TacOps direct blows, off).
  Glancing blows (`roll == toHit`, :2605) need a TacOps option the harness leaves off.
- Physical attacks: the same, `rollValue < toHit` misses (punch TWGameManager.java:12574, MoS with
  `Math.max(2, ...)` :12511). The sim's melee to-hit never had a floor.
- Princess: hit odds are `Compute.oddsAbove(n)`, 100 for `n <= 2` (Compute.java:426-428), in
  `WeaponFireInfo` (:1112) and `PhysicalInfo` (:299). Her aimed-shot tests add a modifier to the
  raw number (`Princess.java:2749`, 2798, 2900, 3099): against the sim's limit of 12 (+ 1) a raw 0 and
  a clamped 2 decide alike.
- The bridge's records (`roll_log.weapon_attacks[].to_hit_tn`, the firing report's
  `to_hit_value`) carry the raw number.

### T-430: a blown-off limb's sinks

- `Entity.destroyLocation(loc, blownOff=true)` marks the slots and mounts *missing*, not hit
  (Entity.java:13931-13962). The dependent arm of a destroyed side torso is blown off the same way
  (:13972-13973).
- `Mek.getHeatCapacity` skips a sink that is destroyed, breached or switched off, not a missing one
  (Mek.java:2386). `damagedHeatSinks` counts destroyed mounts only (Mek.java:2334-2343). The bridge
  writes them as `heat_capacity` and `heat_sinks_destroyed` (ObservationBuilder.java:815-817).
- The sim already had this rule (`Unit.blown_off_sinks`, `firing._destroy_location`, since
  `61ae8e3`). The difference was in the replay of `tests/sim_validation/test_crit_state.py`: it
  skipped Java's `<LOC>_blown_off` record and then lost the leg as destroyed by damage, sinks and
  all.

## Changes

- `firing.compute_to_hit` returns the sum unclamped. Every reader of the number checked:
  `to_hit_probability` / `reward.hit_probability` (certain at 2 or below), the `tn <= 12` limits,
  the aim test, AMS (`roll < tn`), resolution (`roll < tn`). Only the reported number moves:
  `hits[].tn`, the firing report's `to_hit_value`, the round log.
- The replay blows off a limb at Java's `<LOC>_blown_off` record, as the sim's critical 12 does.
- The validation harnesses compared Java's number with `max(2, ...)` to suit the old floor:
  `fire_exchange.py` (three places), `fire_plan.py`, `corpus.py` (two), `water_cover.py` (two),
  `test_buildings_same.py`. Now exact.
- Tests: `test_pilot_damage.py::TestUnconsciousMek::test_number_below_two_is_kept_and_a_two_hits`
  (sim only: -6 for prone adjacent + immobile, a roll of 2 hits at TN 0); new live fixture
  `trebuchet_blown_off_trace` (the `trebuchet_torso` duel at seed 10, port offset 66) and
  `test_val_crit_state.py::TestCritStateStepByStep::test_blown_off_limb_keeps_its_sinks`.

## Results (measured)

| Test | Before | After |
|---|---|---|
| `test_val_pilot.py::TestUnconsciousRlUnit` (live, real Princess) | fail: sim 2, Java 0 / -2 | pass |
| `test_pilot_damage.py` below-two test (new) | fail: `[0, ...] == [2, ...]` | pass |
| `test_blown_off_limb_keeps_its_sinks` (new, live) | fail: 12 mismatches, `heat_sinks_destroyed` sim 6 / Java 4 | pass |
| `test_val_fire_exchange.py` `[exchange_preta_case]`, `TestHitTableBoundary[boundary_hill_right, boundary_edge_right]` | pass on the base | failed on the sim fix alone (harness clamp on Java's side), pass after the harness edit |

How often (seeded game-hash games, `tests/data/game_hashes.json`, 40 cells × 8 games, the branch's
sim, `compute_to_hit` wrapped): 83 of 320 games declare a shot below 2; 339 of 10,440 declared
shots (3.2 %); of 494,692 calls 1,808 return below 2 (0: 1,285, 1: 330, -1: 158, -2: 35).

Game hashes (`game_hash.py check`, count only): base `0ec8ea3` 196 of 320 differ from the
reference, the branch 228. The 32 more differ in the round log only: with the round log left out of
the digest, all 320 games are identical between base and branch (observations, masks, actions,
outcomes and the reward digest). No observation or reward value changes.

Gates (measured on the branch):
- Live `test_val_pilot.py`, `test_val_crit_state.py`, `test_val_unit_state.py`,
  `test_val_fire_exchange.py`, `test_val_fire_plan.py`, `test_val_water_cover.py`: failing only
  the base's known ones: declared shots 349 for a floor of 407 (T-434), the two crit transfers and
  the PSR coverage (T-435), `fire_plan_urbanmech` 6 to-hit numbers for 10 (T-437),
  `TestCrewRollRecords[get_up_trace]` (T-432) and `[melee_trace]` (real Princess, T-282 / T-373).
- Unit suite `-n 6`: 27 failed, 3,812 passed: the 26 `test_game_hash.py` digests and
  `test_heat_capacity[Preta]` (T-291), as on the base. `ruff check .` clean.

## Conclusion

T-431 is a reporting difference only: Java keeps the sum, and both sides hit on any roll below 3,
so no game, observation or reward moves. T-430 was a replay bug: the sim's rule was Java's.

## Next steps

None from this entry.
