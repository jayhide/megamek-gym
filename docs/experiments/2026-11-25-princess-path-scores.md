# Princess's path score, sim vs Java, term by term on the same state

> **Bottom line** — *Princess's path score, sim vs Java, term by term* · kind `diagnostic` · verdict `decided`
> **Q:** Which terms of the sim's path score differ from Java's, which flip her choice, and what is each worth in whole games?
> **A:** Choice flips come mostly from the unmoved-enemy estimate but it moves whole games at most 2 points, so no pre-retrain fix; the enemy-kick rule moves 2.5 toward Java; herding needs Java's heat map.

Date: 2026-11-25 · Status: concluded 2026-11-25 — **no path-score term is a pre-retrain fix: the unmoved-enemy damage estimate (Java's arc test on the convex hull of the enemy's movable area, damage at closest range 0) flips her choice most (18.7 / 10.9 pp leave-one-out) but moves whole games < 2 points; the enemy-kick rule moved Trebuchet / Locust 2.5 points toward Java (now in master via `7d161bc`); herding needs Java's heat map, the own-hex stand-in is wrong**
Git: megamek-gym `2d9854d` (clean worktree; `megamek_gym/` identical to `33eb912`, i.e. **before** the
physical-terms port `7d161bc`) for the decision analysis and the first whole-game arms; `8360144`
(clean worktree, after `7d161bc`, before the hexes-moved fix `eb5714a`) for the master arms;
megamek `81194c0c13` (main checkout, not rebuilt)

## Question

On real-Princess decisions rebuilt from Java games, Java's chosen path scores 5–10 below the sim's
best on the sim's own scoring in 26–42 % of decisions (`2026-11-25-princess-heat-decomposed.md`,
`2026-11-25-princess-tie-break.md`), and after the tie-break port the sim's Princess still runs
where Java's walks or jumps. Against the pooled Java reference (`2026-11-25-java-reference-cells.md`)
the scripted RL side wins +10 to +14 points more often in the sim in four of six Woodland mirrors:
the sim's Princess is the easier opponent. Which terms of the path score (`BasicPathRanker.rankPath`
against `princess.score_move_parts`) differ on the same state and path, how often, by how much, and
which difference changes her choice most often? Not a fix.

## Instrument

- **Decisions**: the Java collection that grows the Trebuchet / Jenner / Locust / UrbanMech reference
  cells (below) also records, per game, Princess's decision states
  (`princess_tie_states.extract_decisions` on the RL client's observations) and every key=value of
  her `[rl-princess-debug]` line (chosen path: `fallMod`, `successProb`, `myFiring`, `myPhysical`,
  `damageExpTotal`, `braveryMod`, `aggressionMod`, `herdingMod` with its anchor `friendsX/Y`,
  `facingMod`, `movementMod`, `utility`, `closestRange`, …) and her `[rl-princess-top]` lines (first
  five paths of her ordered set, partial terms) from that game's slice of the JVM log.
- **Sim side**: on each state the sim enumerates her moves as the game does (RL unit blocking; the RL
  unit's reachable hexes when it has not moved; herding `None` as `Game._select_opponent_move`
  passes in 1v1), and a scratch transcription of `score_move_parts` returns each term (asserted
  equal to `score_move_parts` on every move). Java's move is matched by hex, facing, mode and hexes
  moved (fallback: hex and facing).
- **Per term**: share of decisions where Java's and the sim's value on Java's path differ (> 0.015),
  mean difference.
- **Flip share per term**: replace the sim's term by Java's rule on every move, where Java's value
  can be rebuilt for any path from the logged inputs or the Java source (herding with Java's logged
  anchor; damage at range 0; enemy kick; …); count the decisions where that changes whether Java's
  move is in the sim's best-rank tie (net = gained − lost, share of all decisions). A term whose Java
  value exists only on the chosen path is reported by its difference alone.
- **Whole games**: for the top one or two terms by net flip share, a scratch patch in a worktree;
  `tools/validation/outcome_parity.py` sim-only, `princess` arm, six Woodland mirrors, 600 games per
  cell, same seeds as an unpatched arm of the same worktree, against the pooled Java reference.

Development: the instrument was written on 27 decisions of a 4-game smoke collection (Jenner)
before this rule was fixed; they are not part of the sample.

## Decision rule (fixed before the decision sample is read)

A term is a **pre-retrain fix** when both hold:

1. its net flip share is ≥ 5 % of decisions pooled over the four units (or ≥ 8 % in one unit), and
2. its scratch patch moves the RL win share toward the pooled Java reference by ≥ 3 win points
   (paired difference against the unpatched arm, |z| ≥ 2) in at least two of the four cells the sim
   over-reads (Trebuchet, Preta, Jenner, Locust), without moving Hunchback or UrbanMech away from
   Java by more than 3.

Net flip share 2–5 %, or a whole-game size of 1.5–3 points: **listed**, to go with the next batch of
Princess fixes, not blocking the retrain. Below both: no. A term with a large flip share whose patch
moves whole games < 1.5 points is reported as a choice difference that does not matter for wins.
The own-kick credit (`myPhysical`) is another agent's port in flight: its differences are counted
and reported, not patched or sized here.

## Java reference cells (second task)

Protocol R of the java-reference entry: main `../megamek` `81194c0c13`, reused JVMs through the
persistent reset, forced withdrawal off, tool at `2d9854d` (Java path byte-identical to `4a57ede`),
3 lanes, ports 30000–30279, seeds 150–849 in 100-seed blocks, units interleaved; 700 games per
cell on top of the 300 stored + fresh ones → 1,000 per cell. Results go to that entry's addendum.

## Runs

All measured here, 2026-11-25 19:52–22:00, workstation. Scratch: session scratchpad `pscore/`
(`javagrow/run_block_cap.py`, `run_grow.sh`, records `javagrow/data/{R,dec}__<unit>.*`; analysis
`ana/decomp.py`, `cf.py`, `classify.py`, `cfsum.py`, `show.py`; whole games `sims/`, patch worktrees
`patch/` at `2d9854d`, `patch2/` at `8360144`, switch `PSCORE_PATCH`).

- **Decision sample**: 10,263 Princess decisions from the first 1,400 games of the Java collection
  (Trebuchet 1,731, Jenner 1,798, Locust 2,947, UrbanMech 3,787), 10,149 with her debug line and Java's
  move enumerated by the sim (9,967 by hex, facing, mode and hexes moved). The transcription equals
  `score_move_parts` on every one of the ~1.5 M moves scored (asserted).
- **Whole games** (`outcome_parity.py run --backends sim --arms princess`, Woodland mirrors): at
  `2d9854d` 600 games per cell per arm (baseline = the stored `tiebreak-after` cells, identical seed
  for seed — checked on Locust) and 2,000 per cell for the four over-read cells (own baseline); at
  master `8360144` (after the physical-terms port `7d161bc`) 2,000 per cell, six cells, own baseline.

## Results

### Which terms differ on Java's chosen path (10,149 decisions)

| term (sim `princess.py` @ `2d9854d`) | differs on Java's path | Java source | what differs |
|---|---|---|---|
| damage taken, enemy unmoved, closest range 0 (`_sum_weapon_damage`, `:114`) | 29.1 % | `FireControl.getMaxDamageAtRange` `:2760`, `RangeType.java:137–153` | sim counts no weapon at range 0, Java every weapon (range 0 is not `RANGE_OUT`) |
| enemy kick, enemy moved, adjacent (`:338`) | 23.5 % | `BasicPathRanker.java:547`, `:428–447`; `KickAttackAction` `:254` | sim adds kick × 0.833 from any adjacent hex; Java only in the enemy's forward arc, 0 at P ≤ 0.5, else damage × P |
| herding (`game_movement.py:597` passes `None`; `princess.py:405`) | 48.3 % (anchor = her own hex 45.7 %, hot spot elsewhere 12.9 %, none 41.3 %) | `PathRanker.java:119` → `Princess.getFriendlyHotSpot` (`HeatMap.getHotSpot`), `BasicPathRanker.java:983` | sim has no herding in 1v1; Java herds to the friendly heat map's hot spot (none in round 1 and in half of round 2, then mostly her current hex) |
| own fire, enemy unmoved, closest range 0 | 10.6 % | as row 1 | as row 1 |
| enemy fire, enemy moved | 6.3 % | `calculateDamagePotential` | not traced (LOS / range at the margin) |
| closest range to the unmoved enemy (`_closest_reachable_range`, `:351`) | 4.3 % (Java 0, sim 1: mostly her own hex) | `BasicPathRanker.java:149–155`, `ConvexBoardArea.getClosestCoordsTo` | sim: exact reachable hexes; Java: their convex hex hull (matches Java's logged range in 248 / 253 checked) |
| own kick (`myPhysical`, `:326`) | 4.7 % | `calculateMyKickDamagePotential` | the other agent's topic (ported meanwhile in `7d161bc`) |
| arc test, enemy unmoved (`:362`) | 1.2 % on Java's path | `BasicPathRanker.java:157–160, 273` (`HexLine.judgeArea` on the hull) | sim: every reachable hex in the forward cone; Java: the hull on the inner side of both bounding lines |
| flank kick, enemy unmoved | < 1 % | `BasicPathRanker.java:208–225, 286` | sim omits `ceil(w/5) × 0.25` |
| facing, distance, fall | 0.7 / 0.3 / 0.1 % | — | rare |

Java's logged utility is exactly `−fallMod + braveryMod − aggressionMod − herdingMod − facingMod`
in every decision (`movementMod`, crowding and self-preservation 0). Java's move is outside the
sim's best-rank tie in 22.2 % of decisions (gap quartiles 2.5 / 3.5 / 7.2).

### Which difference flips her choice

Counterfactual on every move (`cf.py`), Java's rule rebuilt from the state and her log: `arc`
(hull `judgeArea`), `r0` (range 0 counts weapons), `hull` (closest range on the hull), `flank`,
`ekick` (forward arc, P gate, damage × P on the sim's kick to-hit), `herd` (Java's logged anchor).
With all six, Java's chosen path scores exactly her logged utility in 90 % of decisions and her
move is in the sim's tie in **90.6 %** (base 77.8 %); the expected pick equals her move 44.5 % (base
24.6 %); modes stand / walk / run / jump 2.1 / 11.2 / 59.8 / 26.8 against Java 2.0 / 12.9 / 60.7 / 24.4
(base 0.8 / 6.7 / 63.2 / 29.2).

**Deviation from the pre-registered measure:** one term at a time gives the wrong sign for the two
largest (arc alone +1.0, r0 alone −4.4 net), because they interact — Java credits fire at range 0
only when the arc test on the hull holds, and r0 under the sim's permissive arc inflates fire. The
ranking below is therefore leave-one-out (drop the term from the full correction), not single-term;
the single-term numbers are in the table for the record.

| term | single (net flip, pp) | leave-one-out drop in Java-in-tie (pp) | per unit (T / J / L / U) |
|---|---|---|---|
| **arc** (unmoved arc test on the hull) | +1.0 | **−18.7** | −40.0 / −27.2 / −20.2 / −3.7 |
| **r0** (range-0 damage) | −4.4 | **−10.9** | −23.6 / −10.5 / −0.9 / −12.9 |
| flank kick | −0.1 | −3.2 | −4.5 / −5.1 / +0.1 / −4.1 |
| herding (Java's anchor) | −5.6 | −2.5 | −3.4 / −6.5 / 0 / −2.1 |
| ekick (enemy kick rule) | −3.2 | −0.4 | −3.8 / −0.6 / +4.6 / −2.6 |
| hull (closest range) | +4.9 | 0.0 | 0 / −0.1 / 0 / 0 |
| herding, own hex from round 2 (a port without the heat map) | −25.8 | (with the rest: 69.8 vs 90.6) | — |

Reproductions (Woodland, scripted policy seed = game seed, `pscore/ana/show.py`):

- *arc + r0*, Trebuchet seed 152 round 2 (RL moves second; Princess at (8,11) f1, RL at (8,8) f3):
  Java walks to (8,9) f0, logged `myFiring 0`, `damageExpTotal 9.25` at `closestRange 0`, utility
  −13.75; the sim scores the same path −2.50 (fire 0, taken 0 at range 0) and ties it with 20+ moves;
  with r0 alone, staying at (8,11) f0 rises to −4.12 because the sim's cone test credits her fire
  (Java's hull test does not: −14.25 with both).
- *ekick*, Trebuchet seed 151 round 2 (RL moved to (9,7) f3): Java's (8,8) f1 carries `damageExpTotal`
  18.56 = fire 11.34 + kick 10 × 0.722, her chosen (8,7) f1 (outside the RL unit's kick arc) 11.34; the
  sim adds 5.83 to both.

### Whole games

Paired RL win-share difference (arm − unpatched, same seeds), points (z); Java = pooled reference.

| arm | commit | Trebuchet | Preta | Jenner | Locust | Hunchback | UrbanMech |
|---|---|---|---|---|---|---|---|
| arc + r0 + hull, 2,000 | `2d9854d` | −1.5 (−1.2) | +1.8 (+1.6) | +1.9 (+1.7) | −0.5 (−0.5) | — | — |
| ekick, 2,000 | `2d9854d` | **−2.5 (−3.3)** | +0.4 | +0.4 | **−2.5 (−2.2)** | — | — |
| arc + r0 + hull, 600 | `2d9854d` | −3.3 (−1.6) | +2.7 | −0.2 | +1.0 | +0.8 | +1.8 |
| ekick, 600 | `2d9854d` | −4.0 (−2.8) | +0.3 | −1.7 | −3.2 | +0.3 | +0.8 |
| herding at own hex from round 2, 600 | `2d9854d` | −4.3 | **+5.8 (+2.2)** | +0.7 | **+6.7 (+2.8)** | +0.2 | +2.3 |
| all five, 600 | `2d9854d` | −2.0 | +2.3 | +1.5 | +0.7 | +0.8 | +2.5 |
| unpatched master, 2,000 | `8360144` | 40.1 (gap +1.8) | 25.5 (+6.5) | 25.2 (+3.2) | 19.4 (+7.4) | 31.4 (−3.3) | 25.4 (−2.7) |
| arc + r0 + hull, 2,000 | `8360144` | +0.2 | −1.4 (−1.3) | −0.2 | +0.5 | +0.2 | +1.2 |

(Toward Java = negative in the first four cells.) Java reference: pooled cells with this
collection, 1,000–1,300 games each (`2026-11-25-java-reference-cells.md`, addendum): Trebuchet 38.3,
Preta 19.0, Jenner 22.0, Locust 12.0, Hunchback 34.6, UrbanMech 28.1.

## Conclusion

1. **Ranking** (choice flips, leave-one-out): the unmoved-enemy damage estimate — Java's arc test on
   the convex hull of the enemy's movable area (18.7 pp) and damage counted at closest range 0
   (10.9 pp) — dominates; then flank kick (3.2), herding anchor (2.5), enemy kick (0.4 pooled,
   3.8 Trebuchet), closest range on the hull (0). All six together put Java's move in the sim's tie
   in 90.6 % of decisions (from 77.8 %) and bring her walk / jump shares to Java's.
2. **Decision rule:** no term is a pre-retrain fix. arc + r0 (+ hull) passes the flip criterion by a
   wide margin but moves whole games < 2 points in every cell, away from Java in Preta / Jenner, on
   both commits: *a choice difference that does not matter for wins*. The enemy-kick rule moved
   Trebuchet and Locust 2.5 points toward Java (z −3.3 / −2.2), under the 3-point bar — *listed* — and
   is already in master (`7d161bc`, the other agent's physical-terms port, with own kick and flank
   kick). Herding cannot be sized faithfully without Java's friendly heat map; the own-hex stand-in
   moves her choice away from Java (net −25.8 pp) and makes Preta / Locust easier (+5.8 / +6.7):
   it must not be ported as "self-herding" (the docstring's claim).
3. **What the gap is not:** at master `8360144` the scripted RL side's over-read is +1.8 / +6.5 / +3.2 /
   +7.4 (Trebuchet / Preta / Jenner / Locust, against 1,000–1,300 Java games each) — the physical-terms
   port closed most of it; the path-score terms measured here add nothing to that on whole games.
   Prediction (implicit in the assignment: these terms are why she is easy): wrong.

## Next steps

- Port the unmoved-enemy estimate (hull, arc test, range 0, flank) anyway when Princess's path score
  is next touched — it is what makes her *modes* Java's (walk 6.7 → 11.2, Java 12.9) — but not as a
  blocker; size it with the other changes of that batch.
- Herding: port `HeatMap` (friendly activity map, decay −200, trim 0.6, `getHotSpot(position, true)`)
  only if a whole-game arm with Java's logged anchor replayed into the sim can show a size; until then
  keep `None` (closer to Java's choices than the own-hex anchor).
- The remaining Preta / Locust over-read (+6.5 / +7.4 at master) is outside the path score: next
  candidates are fire control under Princess's own heat and the 10 % of decisions where even the full
  correction leaves her move out of the tie (own physical terms now ported — remeasure at master).
