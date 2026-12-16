# Princess's building starts on Downtown: the replay seats her inside, Java searches from the roof (T-520)

> **Bottom line** — *Princess building starts: replay seating, not a search rule (T-520)* · kind `validation` · verdict `in-progress`
> **Q:** Why are 140 kept Java paths from building starts (and 98 jump paths) not sim candidates on Downtown, and is a Java search rule missing (T-520)?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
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

## Conclusion

## Next steps
