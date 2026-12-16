# Princess's building starts on Downtown: the replay seats her inside, Java searches from the roof (T-520)

> **Bottom line** — *Princess building starts: replay seating, not a search rule (T-520)* · kind `validation` · verdict `measured`
> **Q:** Why are 140 kept Java paths from building starts (and 98 jump paths) not sim candidates on Downtown, and is a Java search rule missing (T-520)?
> **A:** No: Java searches from the roof, as the sim does; the set stores her after-move elevation. Re-seated test-side: candidate gap 253 -> 15 paths, success probability MATCHES, her pick 21 -> 18.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t520-building-start` (from `port-t454-psr` `6cceb37`), megamek `39282d3e55` (read);
traces on the T-454 trace build (megamek branch `rl-t454-search-trace`)

## Diagnosis (measured before the prediction)

- **Java searches from the roof.** For the 5 stored building-start decisions, the MP of each kept Java path recomputed
  with Java's step rules from three seatings of her unit (inside at floor 0; inside over a rolled basement; on the
  roof) fits only the roof: Locust s3 r8 210 / 210 paths, Jenner s8 r9 164 / 164, UrbanMech s5 r15 22 / 22, s6 r31
  22 / 22, Locust s4 r9 194 / 223 (the RL unit adjacent inside a building: T-521). The inside seatings fit almost none.
- **New `[rl-search]` traces agree.** Six new Downtown decisions whose stored elevation is 0 on a 2-level building
  after her own run or jump onto it (Locust s1 r9 / r11 / r15, s2 r9 / r11; UrbanMech s3 r15): seated on the roof, the
  sim's pure-Python search pops what Java pops, pop for pop (1001 / 1001, 1169 / 1169, 1077 / 1077, 1079 / 1079,
  778 / 778, 16 / 16). Java's step log reads `inputElev=2` for every step off the start hex (`[rl-bldg-entry]`,
  MoveStep.java `calcElevation` call), and the floor rule (MoveStep.java:3920-3932, elevation 0) never applies.
- **The stored elevation is the wrong moment.** The set's unit records are the RL client's observation of the round
  with her hex, facing and prone state replaced by her own state line (`princess_path_states.attach_states`). When the
  RL unit moves after her (`rl_moved` false), that observation is taken after her move: its elevation is her end
  hex's (0 on a ground hex while she starts on a roof; a roof's height while she starts on the ground). 28 Downtown
  decisions and 5 water ones carry such a stale elevation. Seated at 0 on a building hex, the replay sends her unit to
  the sim's inside-a-building move list (`princess_paths._inside_paths`), not to the search: hence the gap.
- **No search rule is missing.** A port of Java's inside steps to the building-step table (`java_bsteps`, Python and
  C) changed nothing: Princess's inside units never reach it. Reverted. The one genuine inside start seen (a unit
  deployed into (13,15), the deploy-time collector only) sits over a rolled basement that the set does not record.

## Prediction (written before the pins are changed)

Seat her where her start hex puts her (`elevation.hex_elevation`) when the stored elevation is the after-move one
(`rl_moved` false), in the terrain module's replays (unit paths and long-range list). No sim code changes.
Caveat: one uncounted scratch run of the change was taken before this commit (pin failures seen, not tallied
against the prediction); the counts below are from the trace and MP analysis above.

- Downtown FILTER "Java path not a sim candidate": 253 -> 15 (the 140 building-start paths and the 98 jump paths
  of the same decisions go; left: 13 building entries, T-521 / T-522, and 2 no-building paths).
- Downtown success probability / fall modifier, unmoved: 1 (T-520) -> MATCHES.
- Her pick: 21 -> at most 21; the ranked set and the other terms move by a few decisions, as previously uncompared
  paths and one previously uncompared decision (Locust s4 r9) enter the comparison.
- Water: the long-range tables lose their "her elevation" skips (2), nothing else.

## Results

`tests/test_princess_rank_terms_terrain.py`, Downtown, before -> after (`_seat`; no sim code changed):

| Pin | Before | After | Owners |
|---|---|---|---|
| Java kept path not a sim candidate (FILTER) | 253 paths, 1 decision with none | **15**, 0 | T-521 (7), T-522 (6), 2 no-building paths |
| decisions compared | 722 | 723 (Locust s4 r9 enters) | |
| successProbability / fallMod, unmoved | 1 (T-520) | **MATCHES** | |
| her pick (CHOICE) | 21 | **18** | T-038, T-213, T-451, T-453, T-480, T-521 |
| ranked set same / both / Java extra / sim extra | 666 / 27 / 11 / 18 | 666 / 24 / 13 / 20 | (unowned pin, as before) |
| utility, unmoved | 74 | 75 | +Locust s4 r9 (T-521) |
| braveryMod / damageExpectedTotal / damageExpectedPath, unmoved | 73 / 70 / 32 | 74 / 71 / 33 | +s4 r9 (T-521) |
| rlEnemyPhys / myAttackFiring, unmoved | 38 / 18 | 40 / 19 | newly compared jump paths of Jenner s8 r9, UrbanMech s6 r31 (`d:ends differ`, T-451) |
| positionQuality, unmoved | 21 | 22 | Locust s3 r8 staying on the roof (T-038) |

Every rise is a decision or path that entered the comparison, none a path that was compared before. The 98 jump paths
of the same decisions (T-054 in the T-454 breakdown) went with the 140. The long-range tables re-pinned the same way
(water and Downtown: "her elevation" skips 2 -> 0 and 5 -> 2, one decision more compared on each, its residues on the
existing owners). Prediction: met on FILTER and success probability; her pick 18 within "at most 21"; the term rises
were predicted as "a few decisions", not counted.

The caveat above: the scratch run had shown the FILTER count of 15 before the prediction was written.

**C and Python.** `tests/test_pathfind_exhaustive.py::test_building_steps_every_start` (new, `-m exhaustive`): every
Downtown start hex (ground, building, water) and BattleForce 2's bridge / water starts x 6 facings x the supported
units' MP pairs x forward / backward, `java_bsteps` on, results and accepted paths identical, the compiled form
answering every call. **RL list.** No file the RL unit's moves read changed (`movement.py`, `board.py`, `_pathfind.c`
untouched; `princess_paths.py` docstring only), so `enumerate_moves` and the game hashes are unchanged by
construction.

## Conclusion

T-520 was not a missing Java rule: Princess's search from a roof is already Java's, pop for pop. The stored set gives
her after-move elevation whenever the RL unit moves second; the replay now seats her on her start hex's surface. The
recorder should store her own elevation (T-562). A genuine inside start (deployment into a building, with a rolled
basement) is T-563.

## Next steps

1. T-562: log her elevation in `[rl-paths-state]`, re-collect, drop `_seat`.
2. T-521 (now 4 decisions) and T-522: one `[rl-search]` trace each; the traces of this entry's tooling apply as is.
3. T-560 / T-561 before a hilly city board or an RL-list audit on Downtown.
