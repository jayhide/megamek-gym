# Princess's paths over BattleForce 2's bridge and her collapse rule (T-601, T-338)

> **Bottom line** — *Princess on BattleForce 2's bridge: run rule, collapse mass, climb* · kind `sim-port` · verdict `ported`
> **Q:** Why are Princess's enumerated / ranked paths at BattleForce 2's bridge off Java's (T-601), and does the same cause explain T-624's sprint-set gaps?
> **A:** Not adjustPathsForBridges: her runs onto the deck off its exits are illegal in Java, and she is counted once in the collapse mass. BF2 enumeration 128 → 138 / 138, ranked 122 → 125 / 125; T-624, T-410, T-481, T-642 gone.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t601-bridges` (from master `fec49ef`), megamek `main` `6463b6e96d` (read only)

## Diagnosis

T-601 named `PathEnumerator.adjustPathsForBridges` (PathEnumerator.java:410-411, body :626-660; `worryAboutBridges`
:769-782) as the missing rule. It is real, and ported (`princess_paths._mark_bridge_climbs`): for a path whose
coordinate set (`MovePath.getCoordsSet`, a `HashSet<Coords>`, MovePath.java:319-338) holds a bridge hex whose current
CF carries her weight, Java rebuilds the path as `CLIMB_MODE_ON` + its steps + `CLIMB_MODE_OFF`. Her climb mode is on
already (GUIPreferences default, `ClimbingHelper.getDefaultClimbMode`), so no step's legality changes; the raw logs
show the markers on the Jenner / Locust / UrbanMech paths over (2,6) and none on the 50 t units'. What it changes is a
step on her start hex: her water hazard and collapse check read that hex. It moves no candidate set.

The enumeration residues have another cause: `MoveStep.isMovementPossible`'s "can't run into water" (MoveStep.java:
4233-4247). The deck hex (2,6) is `water:1` with a bridge; a run or sprint step into it that is not her first step,
not on her start hex and not a pavement step (entering along the bridge's exits) is illegal, and so is every step
after it (:3189-3195). `PathEnumerator`'s legality filter (:414-421) then drops the pathfinder node whose longest path
that is. The RL list had this rule (`movement._runs_onto_bridge_off_pavement`); her unit paths
(`princess_paths._longest_paths`) and her long-range search and decorations (`princess_longrange`) did not.

The two ranked-set residues of the Locust standing on the bridge (seed 0 rounds 5 / 6) were the collapse rule:
the sim counted her twice on her start hex (20 + 10 + 20 > CF 40). Upstream `784453a636` (issue #9574, an ancestor
of the fixture's Java) passes the mover to `getMassOfAllInBuilding(..., entity)` (PathRanker.java:904, 940-942;
BotClient.java:1165-1182), which leaves her out: that is T-338's unported collapse half, and the same double count
was T-642's Downtown roof residues. The RL list's rule stays as it is: `RLBotClient` (RLBotClient.java:1981, 1993)
still calls the overload without the entity, so it counts the mover.

## Changes (every behaviour change)

1. `princess_paths._longest_paths`: a node whose longest path runs onto a bridge deck over water off its exits past
   walk MP (not her first step) is dropped, both in the full and the `ends_only` form. Moves Princess's unit paths and
   the RL unit's potential end positions (`Game._princess_context`), boards with an intact bridge over water only.
2. `princess_longrange`: the same rule in her long-range search (`_Search.child`: the step and every later one
   illegal) and in her decorations (`decorate`: `_bridge_run_cut`). Boards with such a bridge only.
3. `princess_paths.will_building_collapse`: her weight + 10 plus every *other* unit; no second count of her on her
   start hex. Moves every board with a bridge or building she stands on (BattleForce 2, Downtown); not the RL list.
4. `princess_paths._mark_bridge_climbs` (with `_java_coords_set_order`): a non-jump path whose first bridge hex in
   Java's set order carries her weight gets `climb_start`, so her start hex enters her hazard and collapse check.
   Boards with a bridge only.

## Results

Residues before → after, per test set (rules on):

| Set | Before | After |
|-----|--------|-------|
| Candidates, BF2 enumeration equal | 128 / 138 | **138 / 138** |
| Candidates, BF2 ranked set equal | 122 / 125 | **125 / 125** |
| Candidates, Downtown ranked set equal | 181 / 197 | 186 / 197 (T-009 / T-643 left) |
| Candidates, her pick first (BF2 / Downtown) | 85 / 117 | 87 / 119 |
| Long range end to end, BF2 `unit paths` (Jenner / Preta / Trebuchet / Locust / UrbanMech) | 44 / 10 / 3 / 2 / 1 | 2 / 1 / 0 / 1 / 0 |
| Long range, BF2 decorations differing | 1 (Preta s4 r4) | 0 |
| Long range, known residues (`LIVE_KNOWN`) | 34 | 21 (T-009, T-451, T-604, T-522, T-680) |
| Hazard `RANK_OFF` / `FAULTS` | 45 / 51 | 40 / 16 |
| Rank terms, BF2 open set `TERM_KNOWN` (T-410) | 1 decision | 0 |
| Rank terms, water: unmoved end sets off | 42 / 365 | 1 / 365 (T-451) |
| Rank terms, water: ranked set same / sim extra / Java extra / both | 811 / 36 / 4 / 5 | 849 / 0 / 3 / 4 (T-681) |
| Rank terms, water: her pick off | 4 | 2 (T-453, T-681) |
| Rank terms, Downtown: ranked set same / Java extra | 697 / 12 | 711 / 0 |
| Rank terms, Downtown: her pick off | 16 | 13 |
| Sprint set, BF2 `decision unit paths` (c1_bf_park / c1_bf_eng / gyro_bf) | 2 / 17 / 2 | **0 / 0 / 0** |
| Unmoved estimate, stored paths not sim candidates (four boards) | 223 | 203 |

T-624 (the sprint set's BattleForce 2 unit paths) had this cause: every one is Java's now; what is left on those
cells is T-572's. T-410 (the unmoved RL unit's end positions at the bridge), T-481 (the Locust's two rolls off the
deck) and T-642 (her paths from a Downtown roof) are gone too. One readiness residue (deep Locust s2 r16, T-623)
compares 59 end states instead of 13, none exact either way. One long-range rank residue became comparable and is
off (Downtown Locust s2 r30, a building that fell, T-009).

Controls (`tests/test_princess_bridges.py`), each rule switched off against the stored decisions, bring back exactly:

- bridge-run rule: the 10 former T-601 enumerations, UrbanMech s2 r12's ranked set, the 10 former T-410 end sets,
  4 hazard rank residues (north Locust s3 r9, pond Locust s1 r2, pondarm / pondrt Locust s2 r4);
- long-range bridge run: Preta s4 r4's decoration;
- collapse counting her twice: BF2 Locust s0 r5 / r6 and Downtown Locust s0 r12, s2 r15 / r19 / r24 / r26 ranked sets;
- no climb marks: north Locust s2 r15's hazard (the former T-620 entry), nothing in the candidate sets.

## Game hashes and the parity gate

Game hashes (`game_hash.py check`, master `fec49ef` IDENTICAL): 60 / 320 and 21 / 88 games move, all on BattleForce 2
(every BF2 cell) and Downtown (locust_downtown 2, urbie_downtown 1, urbie_downtown_rlphys 1; long: locust 6, urbie 1,
rlphys 1). Downtown moves by change 3 only (it has no bridge). Woodland, Desert and the other boards are unchanged.
References re-recorded on this branch (compiled = pure Python).

Outcome parity gate (`outcome_parity.py gate --workers 4`, 25,000 sim games): the same 12 groups flagged on master
`fec49ef` and on this branch (6 BRANCH, 6 MOVED; Woodland's three among them on master too), each with the same
status, so no group moves relative to master. Values shift only in Princess cells with a building or the bridge:
Downtown Locust (win gap -4.5 → -4.0, draw +5.8 → +2.8), UrbanMech (-9.0 → -7.8), Preta / Trebuchet / Hunchback
by 0.1-0.4, BattleForce 2 Locust (+1.5 → +1.8, ok). The accepted table is not re-recorded here.

## Conclusion

T-601's own rule (the climb rebuild) is ported but was not the enumeration's cause: Java's run-into-water rule at the
bridge deck was, plus the collapse mass upstream fixed in `784453a636`. BattleForce 2's candidate lists are Java's on
every stored decision.

## Next steps

- T-338 (rewritten): the Jenner's ranked jumps into (6,2) and 12 Downtown ranked sets.
- T-680: Downtown Trebuchet s2 r17 / r26 long-range lists (formerly filed under T-338).
- T-681: the 7 BattleForce 2 water ranked sets left in the rank-term set.
