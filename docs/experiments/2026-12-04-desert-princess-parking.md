# Desert Mountain 2: why Princess parks out of sight

> **Bottom line** — *Desert Mountain 2: why Princess parks out of sight* · kind `diagnostic` · verdict `measured`
> **Q:** In the slow units' Desert draws, is Princess parking behind the ridge due to terrain, pathfinding, or her choice, and does Java's Princess do the same?
> **A:** Her choice, Java's too: her score reads only the end state, so staying beats every first step of the route; Java parks in 32 / 32 games and the sim matches 1,246 / 1,246 Java decisions.

Date: 2026-12-04 · Status: **concluded 2026-12-04** — not a pathfinding failure and not impassable: she reaches sight in 2–3 turns round the ridge and plans that route, but her path score reads only the end state (straight-line distance, facing, herding), so staying on (4,3) outranks every first step of the route; **Java's Princess does the same** (32 / 32 Java games parked, the sim picks Java's move on 1,246 / 1,246 Java decisions); Downtown is the same mechanism. Design committed (`54e64cf`) before any quoted number.
Git: megamek-gym: this entry committed before any quoted measurement; sim measurements from a clean worktree at
`f39217e` (last sim commit `48b8cbe`: the `rl-physical-api` merge, default `rl_physical: none` leaves games identical to
the checkpoints' sim `39f3d84` by hash, [2026-12-04-scoreboard-cap80.md](2026-12-04-scoreboard-cap80.md)), compiled
pathfinder built for it (fingerprint `82d9db2d1d6c7169`), main checkout's venv interpreter. megamek: Java measurements
from a pinned worktree of branch **`rl-mtc-dump` at `4496dba65f`** (not on megamek `main`: it adds the long-range /
`MoveToContact` dump lines of `rl.debug.paths`; its base `ce1c938d5f` differs from `main` `2514e5fd00` by bridge
records only, no Princess behaviour), `megamek/data` symlinked. Workstation, ≤ 6 processes, JVM ports 26000–27999. No
training, no rule change.

## Question

User, 2026-12-04: on Desert Mountain 2 about 2,000 greedy scoreboard games never end even at 160 rounds; in two thirds
Princess is parked out of sight of the RL unit, and 857 never had line of sight at all (cap-80 entry, carried over).
*Why does Princess not come to the fight — impassable terrain, or something else? (A similar thing was seen on
Downtown.)* Establish the mechanism on states, not a label:

1. **Reachability.** Where does she park, where is the RL unit; is there a legal path for her unit (its MP, the
   elevation changes) from her parking hex to a hex with line of sight to the RL unit within weapon range, and in how
   many turns?
2. **Her decision.** At those decisions: which list she ranks (unit paths, `Engaged` / long-range list,
   `MoveToContact`), what her candidates are, how staying ranks against approaching and which terms of her path score
   decide it; does she rank anything that moves her toward the enemy at all?
3. **Java.** Does Java's Princess do the same in the same states? Compared on the same states, not inferred.
4. **Downtown.** Same mechanism as the urban case (BACKLOG rows 'Sim's UrbanMech Princess never leaves the Downtown
   south-west pocket; Java's does', 'Princess stalls short of line of sight against a unit that does not come')?
5. **The policy's part.** Where the RL unit stands, whether it hides; by unit.

Scope: the largest class first — UrbanMech and Hunchback Desert, class **P** (Princess parked out of sight). 4–5 as far
as that reading carries. Not in scope: fixing anything, training arms, recipe / start-zone changes.

## Design (cheapest first)

**A. Where (records, carried over).** The cap-80 run-1 records (`runs/analysis/cap80_1204/rec/run1_cnn-mir-*-desert-*`):
for every game still drawn at 160 in class P over rounds 151–160, Princess's and the RL unit's hex at round 160, the
round from which she stays on it, whether the game ever had line of sight.

**B. Reachability (sim rules, minutes).** From each dominant (parking hex, RL hex) pair: breadth-first search over
(hex, facing) states, each turn's moves = the sim's legal move list of her unit (`movement.enumerate_moves`, the RL
unit blocking, walk / run, every start facing), until an end hex with line of sight to the RL unit's hex (either
direction, the sim's `LosTable`) within her longest weapon range (UrbanMech AC/10 15, Hunchback AC/20 9). Reported:
turns needed (∞ = impassable).

**C. Her decision procedure (sim, policy-free).** The RL unit stands on its north-edge hex (outcome-parity's
`park:X,Y` policy: go to the hex, stand, face the enemy), Princess starts from every hex of her south strip, 40 rounds,
seeded; every Princess decision logged: her hex, whether the RL unit had moved (initiative: `evaluateMovedEnemy` vs
`evaluateUnmovedEnemy`), her behaviour (`Engaged` / `MoveToContact`), the list she ranks, her long-range path(s) with
their pruned (one-turn) path, decorations and similar unit paths, the top-ranked paths with the terms of her score
(bravery, aggression = 2.5 × hex distance, herding, facing = 50 × facing difference, fall). Reading: at the parking
hex, what ranks first and the score difference between it and the best path that leaves toward the enemy.

**D. Java on the same states (JVM, last, fewest states).** megamek worktree above, `rl.debug.paths` on
(`MEGAMEK_RL_DEBUG=paths`), the scripted RL unit parked on the same north hex, Princess pinned to the same south start
hexes, 40 rounds, forced withdrawal off, one fresh JVM per game:
- **D1 whole games**: per unit, 8 start hexes × 2 games; per game: Princess's hex per round, first line of sight,
  where she ends, how long she has stood there. Same starts in the sim (C) for the side-by-side.
- **D2 decisions**: every Java decision at the parking hex replayed in the sim on Java's stored state (the
  `tests/test_princess_longrange.py` machinery: Java's state, Java's logged herding anchor) — same behaviour, same
  list, Java's pick first under the sim's order?

## Decision rule (pre-registered)

- **Q1**: *impassable* if no (hex, facing) sequence reaches a line-of-sight hex in 10 turns; else *reachable in N
  turns*.
- **Q2**: the mechanism is named by the term(s) whose difference between the first-ranked staying path and the
  best-ranked path that makes progress along her long-range path exceeds the rest of the score difference.
- **Q3 (verdict)**: let *p_sim* / *p_java* = share of D1 games in which Princess ends the 40 rounds on a hex without
  line of sight to the RL unit, having stood there ≥ 10 rounds. **Java parks too** if *p_java* ≥ ½ *p_sim*;
  **sim only** (fidelity error, outranks every experiment on these cells) if *p_java* ≤ ¼ *p_sim*; between →
  *mixed*, reported with the per-start split. D2 corroborates: sim pick = Java pick on ≥ 90 % of Java's parked
  decisions → the port reproduces her there; any disagreement is reported as a reproducible state.
- **Harness**: Java seeded games against the real Princess are not reproducible run to run (identity-hash tie-breaks);
  one fresh JVM per game; if Java looks odd, the harness is suspected first (the reused-JVM Princess precedent).

## Predictions (written before any quoted measurement)

1. Not impassable: the ridge is walkable round on both flanks; reachable in 1–3 turns (75 %).
2. She ranks staying first because the aggression term reads straight-line hex distance: every path round the ridge
   first increases it, and the long-range path's first turn does not beat staying (70 %).
3. Java parks too (*p_java* ≥ ½ *p_sim*) (65 %): the long-range list and its ranking were ported and pinned on Java
   decisions on this board.
4. Downtown south-west pocket: a different trigger (one Java game says Java walks out there), Desert is not the same
   case (50 %).
5. Policy: the slow units stand on a north-edge hex out of her sight and wait; not unit-specific beyond speed (60 %).

## Runs

Workstation, 2026-12-04, after the design commit `54e64cf`. Sim: clean worktree at `f39217e` (`megamek_gym/` identical
to `54e64cf`; last sim commit `48b8cbe`), compiled pathfinder `82d9db2d1d6c7169`. Java: megamek worktree `4496dba65f`
(branch `rl-mtc-dump`), compiled there, `MEGAMEK_RL_DEBUG=paths`, ports 26000–26150, one fresh JVM per game, forced
withdrawal off, Princess firing (`firing_strategy princess`), the RL unit under outcome-parity's `park:X,Y` policy on
both backends. Every number below is **measured here** unless marked carried over.

- **A**: cap-80 run-1 records (carried over: the games), tabulated here.
- **B**: reachability BFS, ground moves only (jumps left out; with them the counts are the same or lower).
- **C**: sim, RL unit parked on (4,0) / (3,0) / (2,0) / (1,0) / (0,2), Princess from all 32 south-strip hexes, one
  tie stream each (seed 1000 + k), 40 rounds; every Princess decision logged with her score terms.
- **D1**: Java, RL unit parked on (4,0), Princess pinned to 8 south starts per unit × 2 games = 32 games (18–26 s
  each, 0 failed, 0 decisions without an observation).
- **D2**: the 1,248 Java decisions of D1 replayed in the sim on Java's stored state with Java's logged herding anchor
  (`tests/test_princess_longrange.py`'s `_decide`; 2 skipped by its own rule, "enumerator thread").
- **Downtown (Q4)**: Java 6 games (RL parked on (8,0); UrbanMech from (1,15) and (0,16), Hunchback from (10,15), 2
  each), their 207 decisions replayed as D2; sim 20 games per start (tie streams 1000–1019).

Records (gitignored, workstation): `runs/analysis/desert_parking_1204/` — scripts (`reach_ground.py` B, `stand.py` C,
`lrdump.py` her long-range list at a state, `javacol.py` D1, `d1.py` / `d2.py` the comparisons, `dt_sim.py` /
`dt_terms.py` Downtown), `C/*.json.gz` (sim games with every decision), `J1/*.json.gz` and `J_dt/*.json.gz` (Java
games: per-round positions, Princess's decisions joined with states, her ranked paths and long-range dump),
`d2.json` / `d2_dt.json` (per Java decision: Java's pick, the sim's first-ranked set).

## Results

### A. Where she parks (cap-80 records, games still drawn at 160 in class P)

| Cell | P games | Princess's hex | RL unit's hex | parked since (median round) | never in sight |
|---|---|---|---|---|---|
| UrbanMech 9401 | 286 | (4,3) 251, (5,3) 12 | (3,0) 130, (4,0) 117 | 16 | 217 |
| UrbanMech 9402 | 265 | (4,3) 232, (5,3) 15 | (4,0) 230 | 42 | 196 |
| Hunchback 9401 | 159 | (4,3) 97, (3,7) 27 | (4,0) 48, (0,2) 44, (1,1) 16 | 143 | 91 |
| Hunchback 9402 | 197 | (4,3) 137, (4,7) 44 | (2,0) 59, (2,1) 43, (1,0) 37, (4,0) 28 | 137 | 180 |

(4,3) is a level-1 bowl directly south of the level-6 / level-4 ridge (3,2)–(4,2) / (3,1)–(4,1); (4,0) is level 1
north of it, three hexes away, no line of sight. The UrbanMech agent stands (its last 10 rounds in one hex: 20 of 286
and 245 of 265 games); the Hunchback agent keeps moving (29 / 159, 12 / 197).

### Q1. Reachable, not taken

Not impassable. From (4,3), ground moves only (the sim's legal move list, every start facing, RL unit blocking), to a
hex with line of sight to the RL unit's hex (all in weapon range):

| Princess | RL unit on | turns (running) | turns (walking) | first hexes with sight |
|---|---|---|---|---|
| UrbanMech (2 / 3 MP) | (4,0), (3,0), (2,0) | **3** | 4 | (0,1), (0,2), (1,1): round the west flank |
| Hunchback (4 / 6 MP) | (4,0), (3,0), (2,0), (2,1) | **2** | 2 | (0,0)–(3,0) along the north edge, via the west flank |

Princess's own long-range path to the RL unit exists in every logged decision (Java's dump and the sim's): ground path
of 11 hexes (UrbanMech) / 8 hexes (Hunchback) round the west of the ridge, and a jump path for the UrbanMech.

### Q2. Her decision at the parking hex: a local minimum of straight-line distance

Sim, RL unit parked on (4,0), Princess at (4,3): UrbanMech 983 decisions, she stays on (4,3) in 983; Hunchback 458,
stays in 457. Two regimes, by initiative:

- **The RL unit has not moved yet** (489 / 221 decisions): `evaluateUnmovedEnemy` credits damage without a line-of-sight
  test, so some path "has expected damage", she stays `Engaged` and ranks her unit paths. Every path off (4,3) is
  farther from the RL unit in straight-line hexes (4,3 is 3 hexes from (4,0); every hex she can reach in a turn is 3–5),
  so the aggression term (2.5 per hex) ranks staying first: UrbanMech −5.875 (stay) vs −9.375 (3,3) / −9.75 (5,3).
- **The RL unit has moved** (494 / 236): no path sees it, no expected damage, she switches to **`MoveToContact`** and
  ranks the long-range list — but with the **same score**, which reads only the end state. The list holds the pruned
  (one-turn) cut of her long-range path, its decorations and her unit paths near it, staying on (4,3) among them:

| Unit (sim, `lrdump.py`: RL unit standing on (4,0), Princess from (4,16) / (7,16), her first `MoveToContact` decision on (4,3): round 9 / 5) | path | rank | aggression | herding | facing |
|---|---|---|---|---|---|
| UrbanMech | **stay on (4,3)**, turn in place (first) | −9.5 | 7.5 (3 hexes) | 2 | 0 |
| UrbanMech | pruned long path: **RRR, three turns in place to face south** (3 MP of 3) | −109.5 | 7.5 | 2 | **100** |
| UrbanMech | pruned jump path → (6,4) | −64.5 | 12.5 | 2 | 50 |
| UrbanMech | best other hex, (4,4) | −11.0 | 10 | 1 | 0 |
| Hunchback | **ends on (4,3)** (out and back, first) | −7.5 | 7.5 | 0 | 0 |
| Hunchback | pruned long path → (2,4) facing 5 | −14.5 | 12.5 (5 hexes) | 2 | 0 |
| Hunchback | (0,5), the farthest west decoration | −21.5 | 17.5 | 4 | 0 |

So she ranks paths that move her along the route round the ridge, every turn — they lose. The first turn of any
route round the ridge ends **farther** from the enemy in straight-line hexes (and, for the UrbanMech, facing away:
turning round in the bowl costs all three of its MP and 100 points of facing term). Nothing in her score rewards
progress along a path; `MoveToContact` changes the candidates, not the ranking. Once she has stood on (4,3), her herding
anchor (her friendly heat map's hot spot = her own recent hexes) is (4,3) itself and adds 1–4 points against every
move off it. By the rule: the deciding term is **aggression (straight-line hex distance)**, with the **facing** term
decisive against the UrbanMech's pruned long path and **herding** adding to both.

### Q3. Java's Princess does the same — on the same states

**D1 whole games** (RL unit parked on (4,0); parked = ends the 40 rounds out of sight on a hex she stood on ≥ 10
rounds; first line of sight in the whole game in brackets):

| Unit | sim (1 game per start) | Java (2 games per start) | Java ends where the sim ends |
|---|---|---|---|
| UrbanMech, 8 starts | **16 / 16** parked (counting each start twice), all at (4,3), never in sight | **16 / 16** parked, all at (4,3), never in sight; parked from round 8–11 | 16 / 16 |
| Hunchback, 8 starts | 12 / 16 parked ((4,3) ×6 starts; (2,15) and (5,16) end at (4,7) moving between it and a neighbour: stood 2) | **16 / 16** parked, (4,3) 8, (4,7) 8, never in sight | 12 / 16 |

*p_java* (1.00 / 1.00) ≥ ½ *p_sim* (1.00 / 0.75): **Java parks too.**

**D2 decisions**: all **1,246** compared Java decisions (UrbanMech 624, Hunchback 622; 1,049 of them at the parking
hexes (4,3) / (4,7)): the sim's unit paths are Java's on every one, the sim's behaviour (`Engaged` / `MoveToContact`)
is Java's on every one, and Java's pick is first under the sim's order on every one (0 disagreements). Java's own
logged ranks give the same picture, e.g. UrbanMech round 26 at (4,3) (`J1/UrbanMech_rl4-0_opp7-15_s1`): staying −7.5
(first of 142), Java's pruned long path `RRR` (turn in place to facing 4) **−57.5** (75th), its jump path −64.5; the
best path off the hex, (3,3), −11.0. Hunchback round 22 (`J1/Hunchback_rl4-0_opp8-16_s1`): staying −7.5, pruned long
path to (0,3) facing 5 **−66.5** (34th of 55: aggression 12.5, herding 4, facing 50).

**Verdict: real opponent behaviour, reproduced exactly by the sim's port.** Not a fidelity error.

### Q4. Downtown: the same mechanism; the "sim-only" pocket no longer is

Java, RL unit parked on (8,0), 2 games each; sim 20 games each:

| Princess's start | Java | sim (current) |
|---|---|---|
| UrbanMech (1,15) (the BACKLOG row's case) | walks out both games, (3,16) → (6,15) / (7,14) → … up the east street, game decided in round 18 / 14 | walks out **20 / 20**, in sight in all |
| UrbanMech (0,16) | steps to (1,15) and stays 38 rounds, both games, `MoveToContact` throughout | steps to (1,15), stays, **20 / 20** never in sight |
| Hunchback (10,15) (cul-de-sac) | (10,12) / (10,13) / (9,12) for 39 rounds, both games | same hexes, **20 / 20** never in sight |

The 207 Java decisions replayed in the sim: Java's pick first in the sim's order on all 207 (the unit-path sets differ
on 129 — Downtown's buildings, known exceptions of the candidate-path port — but not the pick). The mechanism is the
same score: from (1,15) at round 1 her heat map is empty (no herding anchor), and the first step east (3,16) ties
staying on the aggression term (both 19 hexes from (8,0), −47.5) and wins the tie on hexes moved; arriving on (1,15)
from (0,16) puts the anchor on (1,15), herding costs the step east 2 points (−49.5 vs −47.5), and she never moves
again. **Same family as Desert** (end-state-only score; straight-line distance, then herding, decide); the Desert
case does not even need the herding lock. The BACKLOG row "Sim's UrbanMech Princess never leaves the Downtown
south-west pocket; Java's does" no longer reproduces on this sim (its Java game was from (1,15), its sim share from the
2026-11-25 sim, before Java's candidate paths, herding and `MoveToContact` were ported).

### Q5. The policy's part (partial)

The parking is conditional on where the RL unit stands. Sim, Princess from all 32 south starts against a parked RL unit
(games never in sight / 32):

| RL unit on | UrbanMech Princess | Hunchback Princess |
|---|---|---|
| (4,0) | **32** ((4,3) 31) | **30** ((4,3) 13, (4,7) 11) |
| (3,0) | **32** ((3,3) 18, (4,3) 14) | 29 |
| (2,0) | 13 | 10 |
| (1,0) | — | 4 |
| (0,2) | — | **0** |

The UrbanMech agent stands on exactly the two hexes ((4,0), (3,0)) from which a parked unit makes her park from every
start, and stays there (245 of 265 P games of 9402 static in their last 10 rounds): it has learned the standoff hex.
The Hunchback agent's P games are spread over (4,0), (0,2), (2,0), (1,0), (2,1) and it keeps moving; from (0,2)
standing still it would be found in every game, so its P games are not a pure stand (how it keeps her parked while
moving is not established here). The faster units are class E (the agent evades a searching Princess), not P
(cap-80 entry, carried over).

### Predictions

| Prediction | Measured | |
|---|---|---|
| 1. Reachable in 1–3 turns | 3 turns running (UrbanMech), 2 (Hunchback) | confirmed |
| 2. Aggression (straight-line distance); long path's first turn does not beat staying | aggression, plus facing (UrbanMech's pruned path is three turns in place, −100) and herding | confirmed |
| 3. Java parks too | 32 / 32 Java games; 1,246 / 1,246 decisions | confirmed |
| 4. Downtown pocket a different trigger | same score family; the pocket difference itself no longer reproduces | wrong |
| 5. Slow units stand out of her sight and wait | UrbanMech yes, on the exact hexes that make her park; Hunchback keeps moving | half |

## Conclusion

**Princess is not failing to pathfind, and the terrain is not impassable.** From her parking hex (4,3) she can reach
line of sight to the agent in 2 (Hunchback) or 3 (UrbanMech) turns round the west of the ridge, and she computes that
route every turn (her `MoveToContact` long-range path). She does not take it because her path ranker scores only where
a path *ends*: its aggression term is straight-line hex distance to the enemy, and (4,3) is the closest hex to an agent
on (4,0) / (3,0) on her side of the ridge — every first step round the ridge ends farther away (for the UrbanMech, in
the bowl, the first turn is spent turning round, which the facing term also punishes), and once she has stood there
her herding anchor sits on the same hex. **Java's Princess does exactly the same on the same states** (32 of 32 games
parked; the sim's port picks Java's move on all 1,246 Java decisions), so this is real opponent behaviour, not a sim
error. The Downtown cases are the same mechanism; the one Downtown sim-vs-Java difference on record (south-west
pocket) no longer reproduces on the current sim.

What it means for the scoreboard: the Desert P draws of the slow units are **the agent exploiting a Princess blind
spot** — the UrbanMech policy stands on precisely the hexes that make her park from every start, and takes the draw.
Under the Project Goal's design rule that is a Princess-specific behaviour: it would not hold against an opponent that
plans by path distance (or itself in self-play). Nothing here is a sim fix; what to do about it is a scoreboard /
recipe question (below).

## Next steps

Proposed as BACKLOG rows (not started):

- **Desert ridge stand: what engaging is worth** (existing row; now the first question): Princess's parking is real, so
  whether going round to a parked Princess wins more than it loses decides if the draw is a learned local optimum or the
  agent's best response against her. Prediction unchanged from the row.
- **Scoreboard reading of opponent-exploit draws (user decision)**: the UrbanMech / Hunchback Desert draws are a
  deterministic Princess blind spot the agent finds; options — leave the cells as they are (W − L is the comparable
  number), report the draw share as "Princess parked" in BASELINES, or change the incentive (draw penalty / time cost,
  a recipe change). Recommendation: no recipe change; read Desert cells by W and W − L and label the draw share.
- **Downtown (0,16) start: a Java-confirmed parking start** (start zones): the south-west corner (0,16) parks at (1,15)
  in Java (2 / 2) and the sim (20 / 20); `JAVA_PARKING` in `tools/analysis/princess_start_hexes.py` has only the
  cul-de-sac. Adding (1,15) changes what the default rule may cut on Downtown (UrbanMech south strip): a zone change,
  the user's / director's call; prediction: the UrbanMech south strip's (0,16) passes the threshold but the 0.3 margin
  decides.
- The BACKLOG rows "Sim's UrbanMech Princess never leaves the Downtown south-west pocket; Java's does" (no longer
  reproduces) and "Princess stalls short of line of sight against a unit that does not come" (answered for Desert and
  Downtown: Java does the same; BattleForce 2 unchecked) updated with this entry.
