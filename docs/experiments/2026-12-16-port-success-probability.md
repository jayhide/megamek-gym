# Princess's success probability away from water: Java's search pushes illegal roof climbs (T-454, T-471)

> **Bottom line** — *Princess success probability off water: illegal roof climbs (T-454)* · kind `sim-port` · verdict `ported`
> **Q:** Why does Princess's path success probability differ from Java's on Downtown (T-454) and the BattleForce 2 roads (T-471)?
> **A:** Java's search queues illegal roof climbs (dead ends) that reorder routes and skids; ported: Downtown success probability off on 3 / 1 decisions (was 77 / 168), utility 62 / 74 (108 / 211).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t454-psr` (from `princess-integ` `0db0080`), megamek `39282d3e55` (read); trace build on
megamek branch `rl-t454-search-trace` (from `rl-rank-term-dump` `3954a1b63b`)

## Diagnosis (measured before the hypothesis)

- **The rule is right, the route is not.** Java's own steps for each of its paths, scored with the sim's rule (skids,
  forgiven water entry) and cached in Java's `paths_in` order, give Java's `successProbability` on 67,794 of 67,866
  Downtown ranked paths (72 off, 12 moved / 9 unmoved decisions). The sim's paths give 88 / 202 decisions off. Java's
  order with the sim's values: 89 / 202. So the cache order is not it; the route kept per (hex, facing, type) is:
  9,372 of ~110k non-jump `paths_in` paths match a sim candidate by key but by another hex route, and the run paths
  among them take other skid rolls (`Entity.checkSkid`, Entity.java:9483-9558).
- **Where the routes part.** A search trace (new `[rl-search]` log: every pop of `AbstractPathFinder.run`, its
  relax / reject and neighbour count) for the Jenner from (8,16) facing 0, round 1: Java and the sim part at pop 0 --
  Java pushes 3 neighbours, the sim 2. The third is `F` into (8,15), a heavy building 10 levels high, popped as
  `MOVE_ILLEGAL` at 11 MP with no neighbours. Java's step puts a Mek with climb mode on onto the roof
  (`Entity.calcElevation`, Entity.java:2926-2932), compiles it illegal (MoveStep.java:2999-3035, climb over 2 levels),
  costs it 1 + 10 MP, but `isMovementPossible` reads the building's floor as the destination altitude for a unit at
  elevation 0 with climb mode (MoveStep.java:3920-3932), so `MovePathLegalityFilter` passes it into the queue.
  `PathEnumerator` drops it only after the search (`isMoveLegal`). The sim's cost table refuses any climb over 2 levels,
  so these entries never enter its heap, the heap's shape differs, and ties on (MP, hexes) resolve to other routes.
- The same floor rule allows a backward step onto a low roof from the ground (MoveStep.java:3975-3988: same floor
  altitude) and no step from a roof more than 2 levels above its floor (the drop to the next floor is over 2).
- **T-471** (BF2 open set, 6 decisions): 5 are the open module's replay, not the sim -- `test_princess_rank_terms._paired`
  seeds its probability cache from the sim's raw candidates where the game (and the terrain module) refill it from the
  validated paths (`ranked + cands`); with the refill only Preta seed 3 round 14 (moved) stays off, and Java's steps in
  Java's order reproduce Java there: the same route class.

## Hypothesis

The Java-order search (`movement._facing_bfs_deque(java_search=True)`) for a Princess unit that starts on plain ground
takes building steps by Java's floor rule (`movement._building_step_table`): climbs of more than 2 levels are pushed
at 1 + Δ MP, take their node, push nothing and are never output; backward steps onto low roofs from the ground are
possible; nothing steps from a roof over 2 levels. A prototype of this rule made the Jenner and Locust round-1 traces
identical pop for pop (875 / 1,200 pops) and, measured once on Downtown with the prototype (before this entry), took
`successProbability` / `fallMod` from 77 / 168 to 3 / 1 decisions.

**Counted prediction** for the port (compiled and pure-Python forms identical):

- Downtown `successProbability` and `fallMod` ≤ 3 moved / ≤ 1 unmoved decisions (pins 77 / 168), every residue owned;
  `Java path not a sim candidate` falls from 329; the ranked set's `same` rises from 453 of 722.
- Water and BF2 open sets (BattleForce 2: no building hex) and the sprint set (Woodland): no pin moves, since the rule
  acts only on building hexes. T-471's 5 replay decisions close only with the replay's refill (the `fix-rank-review`
  agent's helper); the sixth stays a route difference whose cause is not this one.
- RL list: unchanged (it does not pass `java_bsteps`); seeded sim games change only where a Princess unit's candidate
  set or route changes on a board with buildings over 2 levels.

Decision rule: ported when the Downtown pins fall to the prediction or below, no other pin rises, and the compiled and
pure forms agree; any residue gets an owner (existing line or a new T- line from T-520).

## Setup

Python: `megamek_gym/sim/movement.py` (`_building_step_table`, `_building_step`, the `java_bsteps` branch of
`_facing_bfs_deque`), `megamek_gym/sim/_pathfind.c` (the same), `megamek_gym/sim/princess_paths.py`
(`_ground_start`, the illegal paths dropped). Measured: `tests/test_princess_rank_terms_terrain.py` (Downtown, water,
sprint), `tests/test_princess_rank_terms.py` (BF2 open). Java dumps: `tools/validation/princess_rank_terms.py` on
megamek `rl-rank-term-dump`; trace: `rl-t454-search-trace` with `RL_DEBUG_SEARCH=<rounds>`.

## Results

All measured on `port-t454-psr` (compiled pathfinder; the pure-Python form gives the same searches: 800 random
Downtown / BattleForce 2 searches with the building steps identical, `test_building_steps_match_the_python_body`).

Search traces: Java's and the sim's forward pass pop for pop, Downtown round 1: Jenner from (8,16) facing 0 875 / 875
pops identical, Locust 1,200 / 1,200 (before: the Jenner parts at pop 0).

Downtown set (`test_princess_rank_terms_terrain`), decisions off, moved / unmoved, before → after:

| term | before | after | owner after |
|---|---|---|---|
| successProbability, fallMod | 77 / 168 | **3 / 1** | T-521 / T-520 |
| braveryMod | 80 / 123 | 62 / 73 | T-038, T-213, T-451, T-453 + the 4 above |
| utility | 108 / 211 | 62 / 74 | as above + T-480 |
| myAttackFiring, rlEnemyFire, rlEnemyPhys (unmoved) | 19, 13, 42 | 18, 10, 38 | T-451 |
| damageExpectedTotal (unmoved) | 71 | 70 | T-038, T-213, T-451, T-453 |
| positionQuality / positionHoldMod (moved) | 13 / 3 | 9 / 2 | T-038, T-213 |
| her pick differs (`CHOICE`) | 40 | 21 | as utility |
| kept Java paths not a sim candidate (`FILTER`) | 329 | 253 | below |
| ranked set same / both / Java extra / sim extra | 453 / 156 / 95 / 18 | 666 / 27 / 11 / 18 | T-338 (collapse), T-520-T-522 |
| flank kick off Java's (unmoved, `FACING5`) | 42 | 38 | T-451 |

Unchanged (as predicted): the water and BF2 open sets (BattleForce 2 has no building hex), the sprint set
(Woodland), every long-range-list pin of the terrain module.

The 4 residual decisions are all the Locust: one starting in a building (s3 r8, T-520: the rule needs a ground start),
three running beside the RL unit standing inside a 2-level building (s0 r2, s4 r6, s5 r6: routes off Java's, cause not
read, T-521).

**T-471** (BF2 open set, 6 decisions): unchanged by the port. 5 are the open module's replay (cache seeded from the raw
candidates); the sixth (Preta s3 r14) is a route with more skid rolls than Java's on a board without buildings, so
another route cause. Left to T-471 (rescoped); the replay fix is in `tests/test_princess_rank_terms.py`'s helper,
another branch's file.

**Candidate gaps after the port** (Downtown, 253 kept Java paths not a sim candidate, by cause, decisions in brackets):
jump 98 (3; T-054), her unit starts in a building 140 (5; T-520), a building entered 13 (7: 7 paths in the two T-521
decisions, 6 one-hex walks into a 2-level building, T-522), no building 2 (2; a backward walk and a stand-up walk,
below T-522's bar: not filed). No kept path of this set enters a building her weight would collapse
(`willBuildingCollapse`, T-338): the collapse gap shows only on the old-Java UrbanMech set (38 decisions,
`test_princess_candidates`).

**Old-Java stored sets** (the pre-merge Java searched the same way): every one replays closer to Java. Re-pinned:
`test_princess_candidates` Downtown enumerations not Java's 39 → 38; `test_princess_los_state` exact paths 21,267 /
12,926 → 21,454 / 12,965 (controls +3 each); `test_princess_hazard` Downtown decisions with every rank exact 129 → 153.
Not re-pinned (another agent's pins, long-range / sprint): `test_princess_longrange` `DECISIONS` Downtown
(Hunchback ok 44 → 54, Jenner 4 → 5, Locust 2 ok for 2 `set: unit paths ranked`, Preta ok 18 → 96, Trebuchet ok
102 → 116 with `set: unit paths ranked` 3 → 11) and `test_ranks_and_pick_of_the_long_range_list` (Trebuchet s4 r8
now reaches the rank check and differs); `test_princess_sprint` cells `c1_dt_eng` (rank exact 18 → 26) and
`c1_dt_park` (41 → 59). The passive-starts data (`passive_opponent_starts.json`) was measured by the sim before the
port: replayed under the new `pre_merge` switch `bsteps` (off by default), with a control that hex (11,16) moves
from 142 / 123 to 143 / 124 games without it.

Timing, the Downtown set's replay (722 decisions): `princess._order_keys` 0.61 s before and after (731 calls);
`candidate_paths` 1.34 → 1.44 s (2,205 calls); the search 0.23 → 0.27 s (3,742 calls).

## Behaviour changes

- Princess's candidate paths on any board with a building hex, from a ground start: other routes per node (skid
  rolls, hence her success probability and ranking), and backward steps onto low roofs from the ground. City (Downtown) is the only
  supported board with a building hex. `game_hash.py check`: 320 of 320 games differ from the stored digests (as on
  the base, after the upstream merge; not re-recorded); compiled and pure-Python identical. Against the water port's
  own digests, 55 games moved, all on Downtown cells (hbk 7, jenner 8, jenner sprint 8, locust 8, preta 8, treb 8,
  urbie 4, urbie rlphys 4).
- Unit suite (`-n 6`): 4,253 passed, 57 failed = the base's 48 + 9: the 8 long-range / sprint old-Java pins above
  (held) and `test_tracking_docs` (fixed). No seeded sim test newly red.
- Not changed: the RL unit's legal-move list (it never passes `java_bsteps`), the game's movement rules, every other
  Princess search (long-range, jumps). No game rule changed: the RL list and `movement.py`'s rules for executing a
  move are untouched; the change is in the search order Princess's enumerator emulates.

## Conclusion

Confirmed and ported: the prediction held exactly (3 / 1). The success-probability gap off water was never the
probability rule: it was the route her search keeps per node, which follows from Java's queue holding illegal roof
climbs. Decision rule met: no other pin rose, compiled and pure forms agree, every residue has an owner.

## Next steps

1. T-520: a building start (the largest remaining Downtown candidate gap, 140 paths): done, a replay seating, not a
   search rule ([building-start replay seating](2026-12-16-building-start-replay-seating.md)).
2. T-521 / T-522: one `[rl-search]` trace each.
3. Re-pin the long-range / sprint old-Java counts above when `port-small-terrain` lands.
