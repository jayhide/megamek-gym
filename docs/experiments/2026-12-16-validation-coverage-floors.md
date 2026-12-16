# Validation coverage the new Java's dice no longer reach (T-432, T-434, T-435, T-437)

> **Bottom line** — *Live coverage floors restored by injection and new seeds* · kind `validation` · verdict `measured`
> **Q:** Can the live floors the new Java's dice miss (crit transfers, base gyro, head fall, declared shots, UrbanMech to-hit) be met again with the same assertions?
> **A:** Yes but one: 3 injected duels, 1 injected get-up game, 1 seed. The gyro floor was renamed Java text. Still failing: a cap behind the 407 floor (unchecked 49 > 32, T-531). Found: T-530.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `val-coverage-floors` off `fix-t431-t430` `3bcbfba`; megamek branch `rl-crit-slot-inject` off `rl-firectl-dump` (`5640256f95`), commit `4942d4e24f`: `inject_state` `crit_state.slots`

## Hypothesis

The [seed re-pins](2026-12-16-seed-repins.md) left five floors that no seed met in 160-400 games.
Expected: damage from an earlier phase can be injected instead of waited for (`inject_state`
`crit_state` with `crit_state_on_server`), and the to-hit floor only needs a seed scan.

## Setup

- Seed scans of dual-bot games (reproducible per seed), 4 JVMs, each candidate checked with the
  tests' own assertions on the pickled trace. Then the touched files were run live.
- Java: a new `crit_state` key `slots` (`{"LT": [0, 1]}`): those slots and their mounts are hit and
  destroyed, as `Entity.applyDamage` leaves a slot taken in an earlier phase. Nothing else happens.
  With `crit_state_on_server` the server's rules see them (`Entity.canTransferCriticalSlots`).
- Rules: same assertions, exact comparison, no floor lowered.

## Results

| Test | Before | Method | After |
|---|---|---|---|
| `TestCriticalTransfer::test_hits_move_to_the_center_torso` | fail: 1 transfer (seed 1) | injection: `exchange_crit_transfer_locust_slots`, the Hunchback's LT slots destroyed, a Locust with machine guns only, seed 8 of 1-24 | pass: 3 transfers in rounds 4, 7, 10 |
| `TestCriticalTransfer::test_no_transfer_in_the_phase_the_slots_were_hit` | fail: no transfer | injection: `exchange_crit_transfer_jenner_slot`, one LT slot destroyed, seed 15 of 1-32 (the only one) | pass: round 2 roll 11 loses a hit, roll 9 lost, round 5 transfer |
| `TestPilotingRolls::test_coverage` | fail | injection: `psr_ct3_trebuchet_gyro`, gyro + right upper leg + left foot actuator, seed 2 of 1-16 | pass |
| `TestFireExchange::test_every_declared_shot_is_compared` | fail: 349 of 407 | the three new duels | 442 of 407, misses 151 of 139; fails on the next line: T-531 |
| `test_val_pilot::TestCrewRollRecords` head floor | fail: `get_up_trace` has no head fall | injection: `get_up_head_trace`, both Trebuchets with a gyro hit (+3 to stand), seed 7 of 1-24 | pass |
| `test_val_fire_plan::TestToHitNumbers[fire_plan_urbanmech]` | fail: 6 of 10 | seed scan: 7 → 3 (1-24) | pass: 17 compared |

### Why the gyro floor failed (measured)

It was not the dice. Upstream `dc6418ad45` changed the description of the base modifier from
`Gyro damaged` to `gyro <hits> damaged` (`Mek.java:4175-4187`, `PilotingRoll.Gyro.*`). The floor's
key could not be met on the new Java. The test now reads `base: gyro 1 damaged`. The next assertion
of the same test (two non-hip leg actuators destroyed in an earlier phase in the base) was hidden
behind it and also failed: none of the 22 pinned duels has it on the new Java. The new duel injects
both. Leg actuator texts did not change.

### Floors moved, not lowered

- `get_up_trace` keeps its seed and the floors it meets; its `("damage", "head")` entry moved to
  `get_up_head_trace`, which carries all three of the old entries. `test_val_get_up` pins
  `get_up_trace`'s own game, so its setup stays.
- `exchange_crit_transfer_locust` and `_jenner` stay as replay coverage. The two
  `TestCriticalTransfer` tests read the injected duels, with the new games' values in the same form.
- `declared_misses >= 139` was also short (107) behind the declared-shot floor; the new duels bring
  it to 151. The line after it, the cap `declared_unchecked <= 32`, reads 49 on the base and with
  the new duels (they add none): shots of a game-ending round's unit without a firing report, in
  11 duels, 8 of them over in round 1. More fixtures cannot lower it: T-531, the test still fails there.

### Found on the way

- **T-530** (UrbanMech scan, seeds 18 and 19, not pinned): the sim's to-hit is one above Java's
  against a target that jumped. Java lists `target jumped` +1 and no target-movement modifier. In
  seed 19 the sim's 13 fires nothing where Java's 12 fires the Small Laser.
- A scan harness that validates fire-exchange traces in threads gets false differences:
  `validate_fire_exchange_trace` patches module state. Validate one at a time.

## Conclusion

Every floor is met again by a game that reaches its event by construction (injection) or by a found
seed; the declared-shot test still fails on its unchecked cap (T-531), which fixtures cannot fix. All assertions are exact and unchanged in form. The gyro floor needed a text fix, the only
assertion edit.

## Next steps

1. Merge megamek `rl-crit-slot-inject` into the fork's bridge (the two `_slot(s)` duels need it).
2. T-530; T-531 (the user's call on the cap).
