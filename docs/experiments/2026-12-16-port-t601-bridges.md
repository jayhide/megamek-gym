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
deck) and T-642 (her paths from a Downtown roof) are gone too. One readiness residue (deep Locust s2 r16: Downtown,
her unit on a roof, not the bridge) compares 59 end states instead of 13, none exact on the branch; the integration
below traces it. One long-range rank residue became comparable and was off (Downtown Locust s2 r30, a building that
fell); exact after the integration's building hazard.

Controls (`tests/test_princess_bridges.py`), each rule switched off against the stored decisions, bring back exactly:

- bridge-run rule: the 10 former T-601 enumerations, UrbanMech s2 r12's ranked set, the 10 former T-410 end sets,
  4 hazard rank residues (north Locust s3 r9, pond Locust s1 r2, pondarm / pondrt Locust s2 r4);
- long-range bridge run: Preta s4 r4's decoration;
- collapse counting her twice: BF2 Locust s0 r5 / r6 and Downtown Locust s0 r12, s2 r15 / r19 / r24 / r26 ranked sets;
- no climb marks: north Locust s2 r15's hazard (the former T-620 entry), nothing in the candidate sets. The marker
  puts a `CLIMB_MODE_ON` step on her start hex of every unit path over a bridge that carries her, so T-620's open
  question (her start hex's water, counted by the sim, on a long-range path's `CLIMB_MODE_ON`) now reaches unit
  paths too; north Locust s2 r15 is the one stored decision that pins it (T-620's line says so).

## Game hashes and the parity gate

Game hashes, as first written here, overstated the moved games: `game_hash` folds `repr(move dict)` (game_hash.py:253),
so change 4's new `climb_start` key alone changes a digest without changing the game. Counted on the merged tree
(`integ-1217a`, sim `b849aff`, below) against master `14e5c70`'s references: 62 / 320 and 21 / 88 games differ,
BattleForce 2 56 and 13, Downtown 6 and 8; with the key stripped from unit-path records before folding (long-range
paths keep theirs, as before), 50 / 320 and 19 / 88, BattleForce 2 44 (of 80) and 11, `urbie_bf2` unmoved. Of those
the building hazard (integration) moves 2 (`locust_downtown`), the branch's rules the rest; Downtown moves by change
3, it has no bridge. Woodland, Desert and the other boards are unchanged. References re-recorded on the merged tree,
compiled = pure Python.

Outcome parity gate (`outcome_parity.py gate --workers 4`, 25,000 sim games): the same 12 groups flagged on master
`fec49ef` and on this branch (6 BRANCH, 6 MOVED; Woodland's three among them on master too), each with the same
status, so no group moves relative to master. Values shift only in Princess cells with a building or the bridge:
Downtown Locust (win gap -4.5 → -4.0, draw +5.8 → +2.8), UrbanMech (-9.0 → -7.8), Preta / Trebuchet / Hunchback
by 0.1-0.4, BattleForce 2 Locust (+1.5 → +1.8, ok). The accepted table is not re-recorded here.

## Integration (`integ-1217a`, 2026-12-17)

Merged onto master `9f0a436` (P4 rules: T-213 / T-660 / T-661; master's T-670 replaces T-213 in the Downtown pins).
Review follow-ups:

- **deep Locust s2 r16 traced, and her building hazard ported.** Java's stored hazard (`checkPathForHazards`) of
  every one of the 59 paths is exactly Java - sim of its rank: the sim had no building term. `calcBuildingHazard`
  (BasicPathRanker.java:2948-2973) adds, per building hex a non-jump path steps in (her start hex when a step is
  there), the building's current CF / 10 × (1 - oddsAbove(piloting) / 100), on a roof as well as inside; a jump landing
  adds none. Ported in `princess_hazard` (`building_hazard`, `TestBuildingTerm`); on Java's own steps it gives
  Java's stored hazard on all 79 hazard-set paths with a building step (`test_the_building_term`). What is left is the fixture: Java's
  CF at (6,2) was 36, the board file's 40 (the readiness / hazard sets store no `bstate`, T-682); with 36 imposed all
  59 end states are rank-exact, without the term none (`TestDeepLocust`). The 46 paths the collapse change admitted
  start on her roof at (5,2), not on the bridge deck. Moves (each pin re-recorded): Downtown rank terms
  `damageExpectedPath` 40 / 33 → 2 / 2 decisions (moved / unmoved; left: T-453, T-570), `damageExpectedTotal`
  41 / 49 → 5 / 18, `braveryMod` 50 / 52 → 13 / 21, `positionQuality` 8 / 17 → 0 / 11 (T-451), `utility` 50 / 56 →
  13 / 23, her pick 13 → 3 (T-451, T-521, T-541); long-range terms `damageExpectedPath` 3 → 0, total / bravery
  4 → 1 (Jenner s3 r8, T-456); long-range ranks 156 → 159 of 167 exact (Locust s2 r30 and s3 r9 / r10); candidates'
  pick first on Downtown 119 → 124; sprint `c1_dt_eng` one rank more exact; readiness 7,382 → 7,386 end states
  exact. T-038 keeps the rubble term (`calcRubbleHazard`, :3645-3675).
- **Readiness control** (`test_princess_bridges.test_readiness_control`): with the collapse rule counting her twice,
  deep Locust s2 r16 compares 19 end states (0 exact) instead of 59 (4); nothing else moves.
- **Game hashes**: corrected above (the `climb_start` key in the digest).
- **Other seeded pin moved**: `test_passive_starts` re-measures two Downtown Jenner start hexes under the data
  file's old rules; with the building hazard (12, 16) plays 102 games of one count, not 101, so the test switches the
  term off with the file's other pre-merge rules (the file is re-measured on `recollect-p6`).
- **T-620 on unit paths**: under change 4 above; T-620's line says so.
- **Behaviour changes not listed before**: her ranking on BattleForce 2 and Downtown moves, and with it the RL unit's
  potential end positions her unmoved estimate reads; so `princess_reply_channels` and its diagnostics
  (`reply.predict_replies`) change there, which `docs/observations-and-rewards.md` now lists among the ports after
  which reply-block checkpoints see shifted inputs. The predicted- and known-reply planes of a given state do not
  move (`pred_reply` ranks no Princess path); the games leading to them do.
- Nits: `_bridge_run_refused` cites MoveStep.java:3189-3195 (the cascade), `will_building_collapse` PathRanker.java:
  885-950 (:904 / :942), `princess_longrange`'s bridge-run comment the entry; `megamek_gym/sim/CLAUDE.md` no longer
  calls her lists exact on boards without buildings (BattleForce 2: T-681's 7 ranked sets).

Parity gate on the merged tree (`outcome_parity.py gate --workers 4`, `581f10b`, 61 cells, 25,000 sim games, 674 s):
the same 12 groups as master's run (`integ-1216d`, sim `14e5c70`), each with the same verdict:

- BRANCH (6): Princess City (Downtown) Locust, Preta, Trebuchet, UrbanMech; Princess Woodland Preta, UrbanMech.
- MOVED (6): dual Jenner BattleForce 2; Princess Downtown Hunchback; Princess Jenner BattleForce 2 `park3-13`; Princess
  Jenner Woodland `park6-5`; Princess Trebuchet Woodland; Princess UrbanMech BattleForce 2.

Cause of all 12: TODO.md T-581 (the accepted table's cells are old-Java references while the sim carries the Princess
ports; 2026-12-16-recollect-p4-fire-melee-sets "Parity gate"); the accepted table is not re-recorded here. What the
merge moves, win gap against master's run: Downtown Locust -4.6 → -3.8 (draw +5.8 → +3.8), Downtown UrbanMech -9.0 →
-8.7, Downtown Jenner -3.3 → -4.2 (`ok`), BattleForce 2 Locust +1.3 → +1.7 (`ok`); every other cell within 0.2.

## Conclusion

T-601's own rule (the climb rebuild) is ported but was not the enumeration's cause: Java's run-into-water rule at the
bridge deck was, plus the collapse mass upstream fixed in `784453a636`. BattleForce 2's candidate lists are Java's on
every stored decision.

## Next steps

- T-338 (rewritten): the Jenner's ranked jumps into (6,2) and 12 Downtown ranked sets.
- T-680: Downtown Trebuchet s2 r17 / r26 long-range lists (formerly filed under T-338).
- T-681: the 7 BattleForce 2 water ranked sets left in the rank-term set.
- T-682: store `bstate` in the readiness / hazard sets (deep Locust s2 r16's CF at (6,2)).
