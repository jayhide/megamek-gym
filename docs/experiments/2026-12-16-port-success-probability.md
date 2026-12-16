# Princess's success probability away from water: Java's search pushes illegal roof climbs (T-454, T-471)

> **Bottom line** — *Princess success probability off water: illegal roof climbs (T-454)* · kind `sim-port` · verdict `in-progress`
> **Q:** Why does Princess's path success probability differ from Java's on Downtown (T-454) and the BattleForce 2 roads (T-471)?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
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

Pending.

## Conclusion

Pending.

## Next steps

Pending.
