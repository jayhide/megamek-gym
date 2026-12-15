# Princess's water hazard

> **Bottom line** — *Princess's water hazard* · kind `sim-port` · verdict `ported`
> **Q:** Does an exact port of Java's water-hazard term change Princess's picks, and leave the BattleForce 2 Princess cells where they are?
> **A:** Exact on 67,622 stored paths; 11 of 25,000 parity-gate games differ, no verdict change. Readiness clause failed as written: 21 of 97 BattleForce 2 decisions still off Java's rank through older score terms.

Date: 2026-11-30 · Status: **concluded: port exact, gate rules 1-3 hold, no verdict changes; the readiness clause
fails as written on its rank half (21 BattleForce 2 decisions, another term of her score, older than the port)**
(rule, first measurement and the decision rule written before any gate run; results below)
Git: megamek-gym branch `princess-water-hazard` from `hull-breach` `85976c2`; Java read from megamek
`rl-building-fields` `0f4d8ec25c` (source unchanged from `main` `ce1c938d5f` in the files read), dump on megamek
branch `rl-hazard-dump` `af5702608a` (logging only, inside `rl.debug.paths`).

BACKLOG row "Princess's water hazard (`BasicPathRanker.calcWaterHazard`)", added by the
[hull-breach port](2026-11-29-hull-breach.md): since that port the sim's Princess floods a leg without armor when she
wades into water, and Java's Princess scores such a path with a hazard the sim does not have. BattleForce 2 (the
board with a pond) is held out of the retrain until its Princess plays as Java's.

## Question

How often does the missing hazard term change the sim Princess's ranking and pick on the boards we play, and does an
exact port of it leave the whole-game parity of the BattleForce 2 Princess cells where it is?

## The rule (Java source, `megamek/src/megamek/client/bot/princess/BasicPathRanker.java`)

`rankPath` starts the damage she expects to take on a path with the path's own cost and adds the enemy's estimates
to it (`:851-854`, `:939`); the sum is subtracted in the bravery term:

```
expectedDamageTaken  = calculateMovePathPSRDamage(movingUnit, pathCopy)      // :851
expectedDamageTaken += checkPathForHazards(pathCopy, movingUnit, game)       // :852
expectedDamageTaken += MinefieldUtil.checkPathForMinefieldHazards(pathCopy)  // :853
```

| Part | Java | On the sim's boards and rules |
|---|---|---|
| `calculateMovePathPSRDamage` | `PathRanker.java:437-456`: damage of the two *leaping* rolls only; those rolls exist only with the option `TAC_OPS_LEAPING` (`SharedUtility.java:283-285`) | 0: the option is off (default; `RLGameRunner` does not set it) |
| Minefields | `MinefieldUtil.java:55-66` | 0: no minefields |
| `checkPathForHazards` | `:1394-1445`: a jumping path → the landing hex with the path's last step (`:1410-1421`); any other path → every step whose hex is not the hex of the step before (`:1423-1442`), i.e. each hex entered **and the start hex when the path has a step there** (a turn, `GET_UP`, the `CLIMB_MODE_ON` of a long-range path), read with the *first* step in the hex; the empty path: 0 | ported (water term) |
| `checkHexForHazards` | `:1447-1516`: one term per terrain of the hex that is in `Terrains.HAZARDS` (`Terrains.java:213-226`: fire, magma, ice, water, building, bridge, black ice, snow, swamp, mud, tundra, hazardous liquid, ultra sublevel; pavement only with black ice, `:229`, `:1519-1526`, and black ice needs the option or an ice storm, `:753-757`). **Rubble is not in the set**: `calcRubbleHazard` is never reached | see the next table |

Which hazard terrains exist on the boards (terrain census of the `.board` files, and `Board` accessors):

| Board | Hazard terrains | Terms that can be non-zero for a biped mek |
|---|---|---|
| Woodland, Desert Mountain 2, Grasslands C BattleMat (32x17) | none (woods, rough, desert only) | **none: the term is 0 for every path** |
| BattleForce 2 | water: 31 hexes of depth 1; one bridge at (2,6) (`bridge_elev` 0, over depth-1 water); roads (pavement: no black ice) | water. Bridge: 0 — on the deck `calcWaterHazard` returns 0 (`:1649-1655`) and `calcBridgeHazard` needs the deck above the unit (`:1561-1566`), and a unit in a hex with a standing bridge is on its deck (the sim's rule, `Board.on_bridge_deck`; `test_val_bf2.py`) |
| City (Downtown) | water: (7,7) depth 1, (7,8) depth 2; 133 building hexes; roads | water, and **building** (`calcBuildingHazard`, `:1531-1555`: `current CF / 10 × P(fail the piloting roll)` per non-jump step in a building hex) — the building term is its own scope step (B6 of the buildings scope) and is **not ported here** |

`calcWaterHazard` (`:1619-1733`) for a biped mek that is not industrial / amphibious:

1. depth 0 → 0 (`:1621-1625`). A bridge in the hex with the step at deck elevation → 0 (`:1648-1657`).
2. Submerged locations (`:1684-1704`): **every** location when the depth is 2 or more or the step is prone
   (`MoveStep.isProne`: the unit's state for the first step, cleared by `GET_UP`, `MoveStep.java:895`, `:935`,
   `:2695-2697`); otherwise the two legs.
3. For each submerged location with `getArmor(loc) > 0` → nothing (`:1710-1713`). `getArmor(loc)` is the **front**
   armor (`Entity.java:3944-3946`), and `ARMOR_DESTROYED` (−3) for a destroyed or blown-off location
   (`Entity.java:7419-7422`, `Mek.java:1770-1776`): so a location with no front armor left *and a destroyed one*
   count, whatever their rear armor or structure, breached already or not.
4. Such a location that is the head, the center torso **or the right torso** → the hex's term is **1000**
   (`UNIT_DESTRUCTION_FACTOR`, returned at once, `:1717-1725`); any other adds **50** (`:1729`). The right torso
   is what the source does, not what its comment says: the test is `Mek.LOC_HEAD == loc || Mek.LOC_CENTER_TORSO ==
   loc || ProtoMek.LOC_HEAD == loc || ProtoMek.LOC_TORSO == loc` with no check of the unit's kind, and
   `ProtoMek.LOC_TORSO` is 2 (`ProtoMek.java:102`) = `Mek.LOC_RIGHT_TORSO` (`Mek.java:112`). A bare left torso
   adds 50, a bare right torso makes the hex 1000. Ported as it is and pinned on Java's values (below).

So: 50 per leg without armor per water hex of depth 1 a standing path steps in; 50 per location without armor (1000
with the head, center torso or right torso among them) per hex of depth 2+ or per prone step in water. Not what the
BACKLOG row said in two points: a destroyed location scores too (not only one "that would breach"), and the right
torso is deadly.

Also read, not ported, outside the 1v1 harness: Princess's deployment uses the same function
(`Princess.java:839`, `:914`); the harness deploys her on a fixed hex.

## First measurement (before the port was pinned; sim `85976c2` + the term)

**Stored real-Princess decisions.** The three fixtures with water boards (`princess_path_states`,
`princess_longrange_states`, `princess_water_jump_states`: 220 BattleForce 2 and 598 Downtown decisions):

| | BattleForce 2 | Downtown |
|---|---|---|
| decisions with a location without armor (stored units) | 139 of 220 (legs or prone: 22) | 150 of 598 |
| long-range fixture, through the sim's decision (`test_princess_longrange._decide`): a ranked path with a hazard | **0** of 113 with a bare location | 20 of 117 |
| ... Java's stored ranks (first 20) or Java's pick first: changed by the term | — | 0 of 20 (no stored path has a hazard: they rank below the first 20) |

The stored fixtures hold only the first 20 ranked paths, so they neither confirm nor contradict the term: a new
collection with Java's hazard per path is needed for the pin (below).

**Whole games** (the gate's sim games of the Princess arm, same seeds; per Princess decision the pick with the term
against the set tied for best without it):

| Group | games | games with a hazard on a ranked path | **games with a changed pick** | decisions | ... with a hazard on a ranked path | ... pick changed |
|---|---|---|---|---|---|---|
| BattleForce 2, six mirrors | 3,600 | 408 | **2** (Locust 1, Trebuchet 1) | 37,414 | 1,749 | 22 (21 in the one Trebuchet game) |
| BattleForce 2, park cell (Jenner) | 400 | 113 | **0** | 3,004 | 260 | 0 |
| Downtown, six mirrors | 5,400 | 726 | **9** (Locust 8, Preta 1) | 82,013 | 2,013 | 54 |
| Woodland, six mirrors + park cell | 5,200 | 0 | **0** | 54,502 | 0 (no water: no context is built) | 0 |

The term is on a ranked path in one game in nine on BattleForce 2 and changes her pick in 2 of 4,000 games (0.05 %):
a path through water with a bare leg is rarely the best path without the term either. Both BattleForce 2 games are
the same case: her unit lies in the pond and cannot or does not stand (Locust seed 58 of the corner pair, round 5,
at (2,4) with a bare left arm; Trebuchet seed 191 of the centre pair, from round 20 on, at (5,2) with four bare
locations), and the turn towards the enemy it made lying down is a prone step in water, which the term scores (50
per bare location, 1000 with the right torso), so she lies still instead. On Downtown eight of the nine games are
that case in the depth-2 hex (7,8), and one is a standing Locust with a bare right torso at (7,11) that no longer
goes into (7,8). It is not "never", so the term is ported; the whole-game effect predicted from this is below the
gate's resolution.

(Measured with the term as ported, `m3` of the scratch directory: the sim's own games with the term, each pick
compared with the set tied for best without it. A first run before the right-torso reading of point 4 was in the
term gave the same games on BattleForce 2 and 63 instead of 54 changed decisions on Downtown, in the same nine
games.)

## Decision rule for the whole-game reading (pre-registered)

`tools/validation/outcome_parity.py gate --workers 4` on this branch (compiled pathfinder), sim records kept
(`--out`), read against the hull-breach gate records of `641dae5` (scratch `breach-fix/gateA2.json`, records
`gateA2_out`) and the accepted table.

1. **Boards without water** (Woodland groups, both arms): every sim record identical to `gateA2`'s, game for game
   (the term is 0 on every path there). Anything else is a bug in this branch.
2. **Both-scripted arm, every board**: identical game for game (no Princess ranks a path). Anything else is a bug.
3. **BattleForce 2, Princess arm** (six mirror groups the retrain depends on): *ready* iff none has a flagged
   quantity (|z| ≥ 2.58 and |gap| ≥ 3), as in the hull-breach entry. Predicted from the first measurement: at most a
   handful of games differ from `gateA2` per group and no gap moves by 1 point. A gap that moves ≥ 5 points (a
   `MOVED` against `gateA2`) contradicts the measurement and is investigated before anything is read from it.
4. **Park cell and Downtown, Princess arm**: predicted the same (0 and 9 of 5,400 games with a changed pick); every
   group keeps its `gateA2` verdict class. Any `MOVED` / `BRANCH` against the accepted table is listed with its
   cause; the ones `gateA2` already had are the hull-breach port's and are named as such.

**BattleForce 2 is ready for retraining with this port** iff rule 3 holds *and* the Java pin is exact on BattleForce 2:
Java's hazard reproduced on every stored ranked path, and Java's rank on every stored path of the decisions whose
ranked set the sim reproduces.

Game hash, predicted: every Woodland / Desert Mountain 2 / Grasslands cell IDENTICAL to the hull-breach branch in
both pathfinder forms; BattleForce 2 / Downtown cells may move (few games).

## The port

`megamek_gym/sim/princess_hazard.py` (`hazard_context`, `path_hazard`, `hex_hazard`), added to the damage she expects
to take in `princess.score_move_parts` (`hazard + enemy estimate`, the order of Java's sum) and computed once per
path in `princess._order_keys`, whose score cache now also keys on the hazard (two paths to one end state can differ
in it). No context is built — and nothing else runs — when her unit has no location without front armor or the board
has no water, so every board without water is untouched. Every consumer of her ranking gets the term:
`Game._opponent_moves` / `_select_opponent_move`, the `opponent_move_epsilon` top-k pool, and
`reply.predict_replies`.

## The pin (Java: megamek `rl-hazard-dump` `af5702608a` = `rl-building-fields` `0f4d8ec25c` + the dump)

**Dump.** `rl.debug.paths` gets one more line per decision, `[rl-paths-hazard]`: `damageExpectedPath` of every
ranked path (`BasicPathRanker.java:854`: the sum of the three parts above, before the enemies' estimates), and the
armor per location, the elevation and the prone state of the entity object the ranked paths hold. That object is
not always the game's current one: in 97 of 4,878 collected decisions an entity update had replaced it since the
paths were found (the first form of the dump logged the current object's armor and disagreed with the ranker in
exactly those decisions, most of them the round a location was destroyed by `inject_state`).

**Collection** (`tools/validation/princess_hazard_states.py`, 534 Java games against the real Princess, forced
withdrawal off, the scripted engage policy on the RL side): BattleForce 2 from the two gate start pairs, from a start
in the pond (4,13) and beside the bridge (2,7); Downtown from starts in and beside its water hexes (7,7) / (7,8).
The bridge refuses armor for a unit the RL client does not own, so a bare location of hers comes from play, or from
`destroy_locations` (a destroyed leg, arm, right or left torso: nine scenarios). 4,878 decisions, 581 with a water
hazard on a ranked path. The fixture (`tests/data/princess_hazard_states.json.gz`, 608 kB) keeps 412: up to 8 of
those per scenario and unit, spread over the state classes seen, and one per cell with a bare location and no
hazard.

| Comparison | Fixture (asserted, `tests/test_princess_hazard.py`) | Whole collection (measured once) |
|---|---|---|
| **Java's hazard on Java's own steps** (a walk over each stored step list written in the test, `hex_hazard` per hex; paths with a step in a building hex set aside: 36 / 251, each above the water term in Java) | 67,622 paths, 7,161 with a hazard: **0 differences** | 436,798 paths of the 2,702 decisions with a bare location, 12,303 with a hazard: **0 differences** |
| **`path_hazard` in the sim's own decision** (`ranked_list` as `Game._opponent_moves` calls it — her unit paths or her long-range list — on the stored units; per end state Java ranked) | 320 decisions with a water hazard, 270 compared: 47,591 end states, 5,168 with a hazard: **0 differences** | 581 decisions, 437 compared: 62,486 end states, 6,953 with a hazard: **0 differences** |
| **Rank of those end states**, bit for bit; else is another term off (the sim's score without the hazard is not Java's rank + hazard either)? | with a hazard: BattleForce 2 **2,129 of 2,244 exact**, Downtown 1,457 of 2,924; the rest another term; **0 the term's fault** | BattleForce 2 3,304 of 3,421, Downtown 1,918 of 3,532; **0 the term's fault** |

Cases the stored paths hold (paths, fixture): a depth-1 hex entered 294, a depth-2 hex entered 30; jump landings in
depth 1 / 2: 1,921 / 450; the start hex counted for a turn (2,214 standing, 218 lying down), a `GET_UP` (960, scored
standing) and a long-range path's `CLIMB_MODE_ON` (510 standing, 607 prone); the start hex **not** counted when the
first step leaves it (857) and for the empty path (201); a bridge deck stepped on with a bare leg (48: nothing for
the hex); destroyed locations (4,786); every location submerged at 50 each (3,420, the left torso among them in
1,074); **1000 by the right torso alone** (39 walked or prone steps, 144 jumps into the depth-2 hex), by the center
torso (2 + 42), by both (6). From source only: a bare head.

Controls (each must be reported, and is): the right torso not deadly; the left torso deadly too; the center torso
not deadly; depth 2 submerging the legs only; a standing mek's arms in the water; a prone step scored standing; the
start hex always / never counted; a bridge hex taken for water; a jump scored like a walk; a destroyed location
left out; an armored leg taken for bare; bare legs taken for armored; on the sim side the start hex left out, a
jump counting its start hex, the term 0, the term + 50, and the term left out of the score (then every one of the
3,586 rank-exact end states with a hazard is reported).

**What the comparison also showed** (older than this port, not fixed here; BACKLOG rows):

* *Another term of her score* differs on some path in 38 of 118 compared BattleForce 2 decisions (714 of 20,325 end
  states without a hazard; in 7 of the 118 Java's pick is not first under the sim's order) and in 81 of 152 on
  Downtown (building term, the depth-2 hex). The older Princess fixtures store the first 20 ranked paths; this one
  stores all of them, on states with her unit or the enemy in or at the water.
* *Her behaviour* is not Java's in 26 of 147 BattleForce 2 decisions of the fixture (86 of 302 in the collection):
  every one with her unit lying in the pond (the sim Engaged where Java is in MoveToContact, and the reverse) —
  her fire estimate for a unit lying in water, which reads the standing-height line-of-sight table (BACKLOG
  "Observation / reward line of sight on true heights").

These states are selected (start hexes in the pond, destroyed legs); how often whole games reach them is what the
gate measures.

## Results (measured on `03bc64e`, compiled pathfinder unless said; base = `hull-breach` `85976c2`, sim `641dae5`)

Everything below was measured on this branch, not carried over, except the `gateA2` base column: the hull-breach
Part A gate records of `641dae5` (scratch `breach-fix/gateA2.json`, records `gateA2_out`), read here, not rerun.

### Game hash (8 games per cell, both pathfinder forms, both trees)

| Comparison | random (37 cells, 296 games) | long (8 cells, 64 games) |
|---|---|---|
| branch compiled vs branch pure Python | IDENTICAL | IDENTICAL |
| base compiled vs base pure Python | IDENTICAL | IDENTICAL |
| base vs branch, compiled | **IDENTICAL, every cell** | **IDENTICAL, every cell** |
| base vs branch, pure Python | **IDENTICAL, every cell** | **IDENTICAL, every cell** |

As predicted for Woodland / Desert Mountain 2 / Grasslands; on BattleForce 2 and Downtown the random and scripted
hash games never reach a Princess decision with a bare location and a water path. The port therefore adds no cell to
the re-record the hull-breach port needs: against the checked-in references (`7830c0d`) the branch differs in the
same cells as `85976c2` — random: `locust_bf2` 3, `locust_downtown` 2, `jenner_bf2` 2, `jenner_downtown` 1,
`preta_bf2` 3, `preta_downtown` 2, `treb_bf2` 3, `treb_downtown` 2, `hbk_bf2` 1, `hbk_downtown` 1, `urbie_bf2` 2,
`urbie_downtown` 2, `jenner_bf2_jumpaction` 4, `locust_bf2_sprint` 3, `jenner_downtown_sprint` 1, `locust_bf2_1v2` 1,
`jenner_bf2_reply` 2 (17 cells); long: `locust_bf2_long` 1, `jenner_bf2_jumpaction_long` 6, `hbk_downtown_long` 1,
`locust_downtown_long` 4 (4 cells). All of them the hull-breach port's (BACKLOG "P4 after the hull-breach review").

### Whole-game gate (`outcome_parity.py gate --workers 4`, 61 cells, 25,000 sim games, 378 s; exit 1 on the 9 BRANCH groups below)

Game for game against `gateA2_out` (same seeds, every record compared): **11 of 25,000 games differ**, all in the
Princess arm on the two water boards, as many as the first measurement found (2 + 9 + 0; the two BattleForce 2
games are its Locust seed 58 and Trebuchet seed 191). (Corrected after review: the first write-up and the commit
message of `01153ac` said 12; the table below sums to 11, 2 + 9.)

| Cell | games | differ | seed: outcome base → branch (rounds) |
|---|---|---|---|
| Locust, BattleForce 2, corner pair (0,0)/(7,16) | 300 | 1 | 58: LOSS → LOSS (8 → 13) |
| Trebuchet, BattleForce 2, centre pair (8,1)/(8,16) | 300 | 1 | 191: WIN → DRAW (23 → 41, the round cap) |
| Locust, Downtown, (11,1)/(10,15) | 600 | 3 | 171: LOSS → WIN (33 → 19); 181, 363: DRAW → DRAW (41) |
| Locust, Downtown, (13,0)/(5,15) | 600 | 2 | 107: WIN → DRAW (32 → 41); 192: LOSS → LOSS (14 → 30) |
| Locust, Downtown, (4,1)/(3,16) | 600 | 1 | 487: DRAW → DRAW (41) |
| Locust, Downtown, (8,1)/(8,16) | 600 | 2 | 25: WIN → DRAW (16 → 41); 213: WIN → LOSS (20 → 27) |
| Preta, Downtown, (13,0)/(5,15) | 300 | 1 | 105: WIN → LOSS (26 → 17) |
| every other cell (both-scripted arm on every board, every Woodland cell, the two park cells, the other BattleForce 2 / Downtown Princess cells) | 23,500 | **0** | — |

Groups (gap = sim − Java, points; * flagged; verdict against the accepted table), only the ones that changed at all:

| Group | WIN | LOSS | DRAW | CAP | verdict A2 → branch |
|---|---|---|---|---|---|
| Princess, Trebuchet, BattleForce 2 | +5.7 → +5.5 | −5.8 → −5.8 | +0.2 → +0.3 | +0.5 → +0.7 | ok → ok |
| Princess, Locust, Downtown | −2.1 → −2.2 | +4.9* → +4.9* | −2.8 → −2.7 | −2.0 → −1.9 | BRANCH → BRANCH |
| Princess, Preta, Downtown | +1.5 → +1.3 | +8.5* → +8.7* | −10.0* → −10.0* | −9.3* → −9.3* | BRANCH → BRANCH |

Every other group: every gap and verdict identical to `gateA2`. The Locust BattleForce 2 group is unchanged (its one
game keeps its outcome).

**Decision rule, as pre-registered:**

1. Boards without water: every Woodland record identical game for game (both arms, park cell included). **Holds.**
2. Both-scripted arm, every board: identical game for game. **Holds.**
3. BattleForce 2, Princess arm, six mirrors: none flagged (Hunchback, Jenner, Locust, Preta, Trebuchet, UrbanMech all
   `ok`, the largest gap |5.8|, unflagged as on the base); 1 game differs in Locust, 1 in Trebuchet, none in the
   other four; largest gap move 0.2 points. **Holds**, as predicted (no `MOVED` against `gateA2`).
4. Park cell (0 games differ) and Downtown (9 games, Locust 8, Preta 1 — the first measurement's count): every group
   keeps its `gateA2` verdict class. **Holds.** The 9 `BRANCH` groups against the accepted table are the same 9 as on
   `gateA2` with the same flags, and the hull-breach entry names them (both scripted: Hunchback / Locust / UrbanMech
   Downtown, UrbanMech BattleForce 2; Princess: Hunchback / Locust / Preta / Trebuchet Downtown, Jenner park cell
   BattleForce 2): the hull-breach port's and master's drift since `55be2c4`, none this port's. The two Downtown
   groups whose numbers moved moved by ≤ 0.2 points.

**Readiness clause** (*rule 3 and* the Java pin exact on BattleForce 2):

* *Java's hazard on every stored ranked path*: **holds** (67,622 paths of the fixture, 436,798 of the collection,
  0 differences; the sim's own `path_hazard` on every compared end state, 0 differences).
* *Java's rank on every stored path of the decisions whose ranked set the sim reproduces*: **does not hold as
  written.** Of the 118 compared BattleForce 2 decisions with a water hazard, the sim's ranked set (end states with
  their multiplicity) is Java's in 97; in **21** of those 97 some rank is not Java's (76 every rank exact; of the 21
  differing sets, 3 with every common rank exact). In every such path the cause is another term of her score — the
  sim's score without the hazard is not Java's rank + hazard either — and in none the hazard (`_compare_decisions`:
  0 faults; scratch `closeout/rankset.py` for the per-decision split). Those terms are older than this port (they
  are in her score on `85976c2` with or without the term) and became visible because this fixture is the first to
  store every ranked path, on states selected for her unit or the enemy at the pond. 26 further BattleForce 2
  decisions are not compared at all: her behaviour is not Java's (unit lying in the pond).

So by the rule as written **BattleForce 2 is not released by this entry**: the port itself is exact and moves no
group (the readiness the hull-breach entry declared is untouched), but the pre-registered clause also asked for
Java's rank on the reproduced decisions, and the new fixture shows that the sim's Princess on pond states is not
rank-exact for reasons this port does not touch. BACKLOG "Princess's ranks below the first 20 on water boards"
(classing the differing terms, ~half a day, no games) is what decides whether that residue is a retrain blocker; the
whole-game reading above (every BattleForce 2 group `ok`, 1 game in 600 per group affected by the term at all)
suggests it is not large in play.

### Test delta (`tools/validation/test_delta.py 85976c2 03bc64e`)

One file, added: `tests/test_princess_hazard.py` (19 tests). No existing test removed, renamed, shadowed or changed;
no pin of another test moved. The 5 floors it flags are the controls' own (`> 0` differences under a seeded error:
`test_control_armor` ×3, `test_control_rule`) and one coverage floor in a rule test (`any(w >= 2 ...)`: a hex entered
twice exists among the stored paths); the counts themselves are pinned with `==`.

### The reply block

`reply.predict_replies` ranks her replies through `princess._order_keys` / `select_move`, which carry the term, so the
`princess_reply_channels` block, `princess_reply_ghost`, `predicted_reply_oracle_hex` and
`predicted_reply_correct_prob` change on **BattleForce 2 and City (Downtown)** only, and there only in decisions
where her unit has a location without front armor (or a destroyed one) and a candidate path steps in water. On
Woodland, Desert Mountain 2 and Grasslands no context is built and the block is unchanged; the
`jenner_bf2_reply` hash cell is IDENTICAL base → branch on its 8 games (none reaches such a state).

## Follow-up: the BattleForce 2 rank differences classed (2026-11-30, sim `01153ac` = `03bc64e`)

BACKLOG row "Princess's ranks below the first 20 on water boards": which score terms make the ranks of the 21
reproduced-but-not-rank-exact BattleForce 2 decisions differ, does any change her pick, how many whole games each
moves, and what is not Java's in the 26 decisions not compared. No JVM, no rule changed: every cause below was tested
by a counterfactual patch in scratch (`rankres/`), never committed.

**What the fixture stores per ranked path** (dump of megamek `rl-hazard-dump` `af5702608a`): the rank, Java's expected
damage (`RankedPath.getExpectedDamage` = her firing + physical estimate), `damageExpectedPath` (the hazard) and, in
the raw collection only, `herdingMod` (`[rl-paths-herd]`), plus the steps. **Not stored**: the success probability /
fall term, the enemy's damage estimate (fire, kick, flank kick), aggression and facing, and the enemy's potential
locations. So per path the stored components split a difference into "her expected damage", "herding", "hazard"
and a remainder; the remainder was then attributed by (a) which single sim term, substituted, gives Java's rank to
1e-6 (`rankres/an6.py`), and (b) a counterfactual fix that makes Java's rank bit for bit. Herding and the hazard are
Java's on every path; her expected damage differs only where her line of sight or her kick differs (below).

**Classes over the 21 decisions** (619 Java ranked-path entries whose rank the sim does not hold; a decision can be in
several classes):

| Class | Java entries | decisions | rank 1 / Java's pick outside the sim's tied top | root cause (Java vs sim) |
|---|---|---|---|---|
| A. **Test harness, not the sim**: the RL unit is rebuilt with its full jump MP (5) where Java's observation says 2-4 (jets lost to criticals; the observation has no jet state and `_units` matches her unit's jets only) | 411 | 7 (all Jenner, RL unit unmoved) | 1 (`corner` Jenner seed 1 round 6) | `tests/test_princess_longrange.py:138-139` (her jets matched, the RL unit's not). Its jump ends feed the flank-kick term (sim 1.75 where Java 0) and the unmoved-enemy area (her own fire 0 where Java credits it). With `TL._match_jets(rl, mp_jump)` every one of these paths is Java's; in a whole game the sim reads its own jet state, so no game is affected |
| B. **Prone start: water-entry roll in her paths' success probability** (her unit lying in or beside the pond; Java 1.0, the sim 0.833 / 0.916) | 45 (36 unit paths, 9 long-range; +16 with C) | 3 (+1 with C) | 2 (+1 with C) | Java `Entity.checkWaterMove` needs `canFall()`, false while prone (Entity.java:8598-8617, Mek.java:1365-1367), for the whole path list — the rule the RL list got on 2026-11-29 (`movement._NO_WATER_ROLL`, movement.py:225-236, 2324-2328). Her candidate paths still pass `unit.base_piloting_target()` (`princess_paths.py:74`), and her long-range paths too (`princess_longrange._water_psr`, :670-683) |
| C. **Line of sight in her moved-enemy estimates** (her fire and the enemy's, one unit prone or in water; Java 0, the sim a line) | 55 (+16 with B) | 3 (+1) | 0 (+1 with B) | Java `getCachedLos` (BasicPathRanker.java:350-375; used :389-398, :464-472): the standing table **and** `LosEffects.calculateLOS` with each entity's *current* height and elevation at the given hexes (LosEffects.java:563-631: `attacker.getHeight() + attacker.getElevation() + level`, `target.relHeight() + level`) — so a prone / submerged unit is scored at its current state on every path, also those that stand up. The sim reads the standing table only (`princess.py:339`, `:353`) |
| R1. Line of sight, enemy prone on land (`bridge` Trebuchet seed 4 round 9) | 43 | 1 | 0 (a differing path is tied at the top; Java's pick is in it) | Java 0, sim a line; the class-C stand-in does **not** reproduce it — not found |
| R2. **Success probability on the paved road by the bridge** (skid rolls of running and turning; NW corner (0..1, 3..9)): the sim's path to an end state takes another route than Java's (46 of the 59 standing paths) or the end-state cache holds another path's number (`princess_paths.py:337-355`) | 24 | 6 | 1 (`north` Locust seed 4 round 10) | With Java's own steps the sim's `skid_probability` gives Java's number on every path checked: the skid rule is right, the **path kept per node** on paved hexes is not Java's. Not traced further (LongestPathFinder tie order on pavement) |
| R3. Enemy unmoved: its potential locations (`pond` Locust seed 4 round 16: flank kick sim 1.75 / Java 0) and its area (`corner` Jenner seed 2 round 16: her own fire sim 0 / Java 3.5) | 13 + 6 | 1 + 1 | 0 | Java's set not stored. In the Locust decision the RL unit stands where it stood at the previous decision: consistent with Java's position-keyed cache (`Precognition`, the `KNOWN_CACHED` mechanism of `test_princess_physical.py`), not shown; the Jenner one not traced |
| R4. Long-range jump into water, UrbanMech (`corner` seed 7 round 14): sim 1.0, Java 0.916 | 6 | 1 | 0 | not traced |

(Pure floating-point summation-order differences: none; a first cut that compared re-summed scores saw 32 and was
wrong.) **Counterfactual check** (`rankres/final.py`, `cf.py`, `lrtest.py`; same-set / rank-exact counts over the 118
compared decisions):

| Variant | compared | same ranked set | … every rank exact | Java's pick outside the tied top |
|---|---|---|---|---|
| branch as is | 118 | 97 | 76 | 9 (5 among the 21) |
| harness fixed (A) | 118 | 97 | 82 | 8 |
| + B (unit paths) | 118 | 100 | 83 | 6 |
| + C | 131 | 109 | 92 | 11 |
| + B + C | 131 | 112 | 97 | 8 |
| + B (long-range too) + C | 131 | 112 | **100** | — (`pondlt` Trebuchet: exact, pick Java's) |

**Her pick.** Among the 21, Java's pick is outside the sim's set tied for best in 5: one is the harness (A), three are
B / B+C (each fixed by the counterfactual), one is R2 (`north` Locust). In the other 16 no differing path is tied at
the top but in `bridge` Trebuchet (R1), where Java's pick is still in the tied set. So the paths her reply prediction
(`reply.predict_replies` → `select_move`) and her tie-break read differ in 6 of the 21: 4 by B / C, 1 by R2, 1 by the
harness.

**Whole games** (`rankres/size_games.py`: every seed of the 13 BattleForce 2 Princess gate cells, 4,000 games,
replayed with the patch and compared record for record with the stored gate records of this sim; unpatched, all 4,000
reproduce exactly):

| Patch | games that differ | outcome changes | largest group shift (points) |
|---|---|---|---|
| B (unit paths only) | 32 (Jenner park 15, Trebuchet 10, Locust 6, Jenner 1) | 11 | Jenner park WIN −0.75 |
| C | 63 (Locust 23, Jenner park 12, Jenner 8, Preta 8, Hunchback 5, Trebuchet 4, UrbanMech 3) | 16 | Jenner WIN +0.33, Locust WIN +0.33 |
| B + C | 93 (2.3 %) | 25 (0.6 %) | ≤ 0.5 per group (Hunchback, Jenner, Locust, Trebuchet and the park cell each toward Java's side of its gap; Preta +0.17 away) |

Every BattleForce 2 group stays far from a flag (gaps ≤ |5.8| before, moves ≤ 0.75). The harness class moves no game.
R1-R4 have no counterfactual and are unsized; their decisions are 9 of the 118, with one pick (R2).

**The 26 decisions not compared** ("behaviour is not Java's"): 23 with her unit lying in the pond, 3 with her
standing on land and the enemy prone. With C, 13 of them become Java's behaviour (all three enemy-prone ones) and
compare with every rank exact or nearly; the other 13 all have her unit prone in the pond, 10 of them in the `pondleg`
scenario (a leg destroyed by `inject_state`), and are `MoveToContact` in the sim against Java's `NoPathToDestination`
(10), or the reverse (2), or `Engaged` (1): her long-range destination search for a legged unit lying in water. Its
record is not in this dump (`rl-hazard-dump` has no long-range lines), so the cause is not classed. How often games
reach the state: her unit lies in water in 90 of 40,418 Princess decisions, in 13 of the 4,000 gate games (Locust 8,
Trebuchet 2, Preta, UrbanMech, park cell 1 each); with a destroyed leg as well, fewer.

**Reading.** The rank residue on BattleForce 2 is three sim causes with a known Java source (B, C) plus a harness
artefact (A), and a small unexplained remainder (R1-R4). B and C together move 0.6 % of BattleForce 2 outcomes, under
1 point in every group, mostly toward Java; neither is a reason to hold the retrain. Proposed fixes: BACKLOG rows
"Princess's prone-start water roll", "Princess's line of sight at the units' current state" and "Hazard / long-range
fixture harness: the RL unit's jump jets".

## Review fixes and the first two follow-ups (2026-11-30, branch `princess-water-hazard` after `78fa3ab`)

One commit each.

* **F1, the arm of a destroyed side torso** (`357dc4e`). Java blows the dependent arm off with its side torso
  (`Entity.destroyLocation`, Entity.java:12558-12560; `Mek.getDependentLocation`, Mek.java:2483-2489) and
  `Mek.getArmor` reads `ARMOR_DESTROYED` for a blown-off location (Mek.java:1771-1776), so the arm is a bare location
  of the hazard. The sim marks the arm destroyed and blown off (`firing.py` 1767-1774) but keeps its armor and
  structure, so `bare_locations` missed it: a side torso lost with the arm still armored scored 50 too little per
  hex that submerges every location (depth 2, a prone step). Fixed in the narrowest place: `bare_locations` also
  reads the observation's `blown_off` list (the sim's; a Java observation reports −3). The observation's armor
  fields are not changed here — that changes the agent's observation, the reward and two other Princess terms
  (BACKLOG "Dependent arm's armor after a side-torso loss: every reader"). Rule test: a Trebuchet's left torso
  destroyed through `apply_damage` → `bare_locations` = {LT, LA}, depth 2 = 100, and the control without the list
  (50, the arm missed).
* **F2** (`427f9be`): the gate moved 11 games, not 12 (above).
* **F3, a water hex left and entered again** (`eb14930`): Java skips a step only when its hex is the hex of the step
  before it (BasicPathRanker.java:1423-1442), so a re-entered hex counts twice. Rule test on a hand-made path (into
  the pond, out, in again: 100 with a bare leg). The mutation "a re-entered hex counted once" fails that test and
  only that one: the Java fixture does not catch it (Java's own stored paths are walked by the test's own reader,
  not by `path_hazard`, and none of the sim's own paths compared against Java's re-enters a water hex that scores).
* **Class A, the fixture harness** (this commit). `test_princess_longrange._units` matched her unit's jump jets to
  Java's and rebuilt the RL unit with full jets; now both (`_match_jets(rl, d["rl"])`, the observation's `mp_jump`
  = Java's `getJumpMP()`, which does not deduct submerged jets). Hazard fixture, `SIM_DECISIONS`: BattleForce 2
  80 → **86** decisions with every rank exact; end states exact 2,129 → 2,233 of 2,244 with a hazard, 19,611 →
  19,918 of 20,325 without; of the 97 decisions whose ranked set is Java's, **82** rank-exact (was 76: the
  counterfactual's number); Downtown 71 decisions unchanged, 1,457 → 1,458 and 19,958 → 20,109 end states exact.
  Hazard and fault lists still empty. `test_princess_longrange`: every pin unchanged; 48 of its 1,199 decisions
  have an RL unit with lost jets, 2 skipped, 44 with her own unit paths not Java's for another reason (no rank
  comparison) and 2 with the RL unit moved (its potential locations not read). The herding and unmoved-estimate
  fixtures matched both units already. Test-only: no game changes.

* **Class B, her prone start's water-entry roll** (this commit). Java's path success probability asks
  `Entity.checkWaterMove(step, …)` per step, which needs `canFall()` (Entity.java:8598-8617; false while the unit
  lies prone, `Mek.canFall`, Mek.java:1365-1367), and her ranker reads the unmoved entity, so a prone start has no
  water-entry roll on any path of her list, also after its `GET_UP`. Ported as the RL list's rule of 2026-11-29
  (`movement._NO_WATER_ROLL`): one helper, `princess_paths.water_roll_piloting(unit)`, read by her unit paths
  (`_longest_paths`, the search's piloting base; the skid checks keep her piloting) and her long-range paths
  (`princess_longrange._water_psr`); a jump's landing keeps its roll (the two-argument `checkWaterMove`, as in the RL
  list). `movement.py` / `board.py` / `_pathfind.c` untouched (the compiled pathfinder takes the base as an
  argument; it already gets −10 from the RL list). Pin (`TestProneStartWaterRoll`): with the roll put back (the
  seeded error) exactly 6 BattleForce 2 decisions of the fixture read differently, all with her unit lying in the
  pond, and every one moves toward Java with the rule — `pond` Hunchback 7/2 and `pondlt` Trebuchet 1/2 become
  rank-exact with Java's pick in the sim's tied top; `pondarm` Trebuchet 0/3 gets Java's pick into the tied top;
  `pondarm` Jenner 2/8, `pondarm` Preta 2/8 and `pondlt` Preta 0/7 get Java's ranked set (still off by her line of
  sight, class C). The follow-up's counterfactual expected 3 + 1 decisions: the three ranked sets, and the two
  exact plus one pick — as found. `SIM_DECISIONS`: BattleForce 2 86 → 88 decisions rank-exact; same ranked set
  97 → 100, of which rank-exact 82 → 84; Downtown unchanged (no prone start in water among its compared
  decisions). Rule test: a prone Trebuchet beside the pond, every unit path into water at 1.0 and a long-range
  `UF` path at 1.0; standing, every one below 1.0. Mutation (the helper returns her piloting): 4 tests fail.
  `test_princess_candidates` / `_longrange` / `_unmoved` / `_herding` / `_physical` / `_tie_break`,
  `test_water_jump`, `test_legal_list_fixes`: 250 passed, no pin moves.

### Decision rule for the whole-game reading of the review fixes (pre-registered, before any gate / hash run)

Sim changes since `78fa3ab` that can move a game: F1 (the arm of a destroyed side torso scores in the hazard; only on
the water boards, only once a side torso is gone) and class B (no water-entry roll for her prone start; only where
her prone unit has a path into water). Class A and F2 / F3 change no game. Measured on this branch's head, compiled
pathfinder, against this branch's own records of `78fa3ab` (sim = `03bc64e`): gate records `hazard/gate_out`,
game-hash records `hazard/hash8/wt_{c,p}{,_long}.json`.

1. **Woodland (both arms) and the both-scripted arm on every board**: every gate record identical game for game.
   Anything else is a bug in this branch.
2. **BattleForce 2, Princess arm**: predicted 25-60 changed games of 4,000 (the follow-up's B patch on unit paths
   alone moved 32, Jenner park 15, Trebuchet 10, Locust 6, Jenner 1; the long-range part and F1 add a few), ≤ 15
   outcome changes, every group's gaps within 1 point of `gate_out`'s, no new flag in the six mirror groups (|z| ≥
   2.58 and |gap| ≥ 3). A gap move ≥ 2 points or any new flag contradicts the follow-up's sizing and is investigated
   before anything is read from it.
3. **Downtown and the park cell, Princess arm**: every group keeps its `gate_out` verdict class; changed games are
   counted (not predicted beyond "few": B was not sized on Downtown, and her unit lying in the depth-2 hex (7,8) is
   the hazard's own case there).
4. **Every changed game is attributed** to F1 or B by replaying it with the other change reverted (scratch patch);
   a changed game neither explains is a bug.
5. **Game hash**, both pathfinder forms: compiled = pure Python on every cell; Woodland / Desert Mountain 2 /
   Grasslands cells IDENTICAL to the committed references and to `hash8` (a difference there is a headline and a
   bug: no water); BattleForce 2 / Downtown cells may differ from `hash8` in a few games (named with cause); against
   the committed references the cells that differ are `hash8`'s 17 + 4 (the hull-breach port's) and no other.

BattleForce 2's readiness reading of the follow-up ("not a retrain blocker") stands iff rule 2 holds.

### Results of the review fixes (measured on `dc910b4` = sim of this branch's head; compiled pathfinder unless said)

**Unit suite** (`-n 4`): 2,186 passed, 5 failed — the same 5 as on `03bc64e` (four `test_game_hash` reference cells
and `test_passive_starts::test_data_file_reproduces_the_tool`: the hull-breach port's, awaiting the re-record after
review); +4 = the tests added here.

**Game hash** (8 games per cell, `game_hash.py record`, both forms; scratch `hazard-fix/hash`):

| Comparison | random (37 cells) | long (8 cells) |
|---|---|---|
| compiled vs pure Python | IDENTICAL | IDENTICAL |
| `78fa3ab` (`hash8/wt_*`) vs head, each form | 5 cells, 1 game each: `jenner_bf2` 1004, `preta_bf2` 1002, `preta_downtown` 1001, `treb_downtown` 1003, `jenner_bf2_reply` 1004 | 3 cells: `locust_bf2_long` 1006, `jenner_bf2_jumpaction_long` 1001 / 1003 / 1007, `locust_downtown_long` 1004 |
| committed references vs head, each form | the same 17 cells as `78fa3ab` and no other (per-cell counts `preta_bf2` 3 → 4, `preta_downtown` 2 → 3, `treb_downtown` 2 → 3) | the same 4 cells (`jenner_bf2_jumpaction_long` 6 → 7) |

Every Woodland / Desert Mountain 2 / Grasslands cell IDENTICAL to both. Each of the 10 changed games replayed with
class B reverted (scratch patch, one process pool per variant) gives its `78fa3ab` digest; with F1 reverted, the new
one: **all 10 are class B, none F1**. `jenner_bf2_reply` 1004 is the reply block moving with her picks (below).

**Gate** (`outcome_parity.py gate --workers 4`, 61 cells, 25,000 games, 391 s, exit 1 on the same 9 BRANCH groups;
records `hazard-fix/gate_out`) against `hazard/gate_out` game for game:

| Arm, board | games | differ | outcome differs |
|---|---|---|---|
| both scripted, every board | 10,400 | 0 | 0 |
| Princess, Woodland (incl. its cells of the park layout) | 5,200 | 0 | 0 |
| Princess, BattleForce 2 | 4,000 | **41** | 15 |
| Princess, Downtown | 5,400 | **7** | 2 |

Cells: BattleForce 2 Trebuchet corner pair 17 (7 outcomes) / centre 1 (1), park cell (Jenner) 15 (3), Locust centre
4 (2) / corner 2 (1), Jenner centre 1 (1), Preta centre 1 (0); Downtown Locust (13,0)/(5,15) 3 (1) / (8,1)/(8,16) 2
(0), Trebuchet (13,0)/(5,15) 2 (1). **Attribution** (`hazard-fix/attr.py`: each changed game replayed with F1
reverted, with B reverted, and as is): all 48 are class B (B reverted → the old record, F1 reverted → the new one,
as is → the new one); **F1 changes no gate game**. Against the follow-up's sizing of B on unit paths alone (32
BattleForce 2 games: park 15, Trebuchet 10, Locust 6, Jenner 1): park 15, Locust 6, Jenner 1 the same; Trebuchet
18 and Preta 1 — the long-range half of the rule, which that patch did not have.

Groups whose numbers moved (gap = sim − Java; * flagged; verdict against the accepted table, unchanged in class):

| Group | WIN | LOSS | DRAW | CAP | verdict |
|---|---|---|---|---|---|
| Princess, Trebuchet, BattleForce 2 | +5.5 → +4.5 | −5.8 → −4.8 | +0.3 → +0.3 | +0.7 → +0.7 | ok → ok |
| Princess, Locust, BattleForce 2 | −3.8 → −3.7 | +4.3 → +4.5 | −0.5 → −0.8 | −0.8 → −1.2 | ok → ok |
| Princess, Jenner, BattleForce 2 | −3.7 → −3.5 | +3.7 → +3.5 | 0 → 0 | +0.3 → +0.3 | ok → ok |
| Princess, Jenner park cell, BattleForce 2 | +2.5 → +1.75 | −3.0 → −2.5 | +0.5 → +0.75 | −1.5 → −1.5 | BRANCH → BRANCH |
| Princess, Locust, Downtown | −2.2 → −2.2 | +4.9* → +4.9* | −2.7 → −2.75 | −1.9 → −1.9 | BRANCH → BRANCH |
| Princess, Trebuchet, Downtown | +3.8 → +4.0 | −1.8 → −2.0 | −2.0 → −2.0 | −2.5 → −2.5 | BRANCH → BRANCH |

Every other group: every gap identical. The 9 BRANCH groups are the same 9 with the same flags as on `78fa3ab` (the
hull-breach port's and master's drift, named in the hull-breach entry); every MOVED / BRANCH message the gate prints
for the three changed BRANCH groups is the same comparison against the accepted table as before; the class B games
move the park cell by ≤ 0.75 points (toward Java) and the Downtown groups by ≤ 0.2.

**Decision rule:**

1. Woodland and both-scripted identical game for game: **holds** (0 of 5,200 Woodland Princess games and 0 of 10,400 both-scripted games differ).
2. BattleForce 2 Princess: 41 changed games (predicted 25-60), 15 outcomes (predicted ≤ 15: at the bound), largest
   gap move 1.0 point (Trebuchet; predicted within 1), no new flag in the six mirror groups (all `ok`, largest gap
   now |4.8|, Trebuchet LOSS): **holds**, at the edge of the outcome and gap bounds. Trebuchet and Jenner move toward
   Java, Locust by ≤ 0.33 away on three of its four quantities.
3. Downtown and the park cell keep their verdict classes: **holds** (7 Downtown games, 2 outcomes).
4. Every changed game attributed: **holds** — 48 of 48 class B, F1 none.
5. Hash: compiled = Python; open-board cells IDENTICAL; only BattleForce 2 / Downtown cells moved (10 games, all B);
   against the references the same 17 + 4 cells: **holds**.

So the follow-up's reading stands: BattleForce 2's Princess moves mostly toward Java with B, no group near a flag; B is not
a retrain blocker and is now in the sim. F1 is exact and moves no measured game (a side torso lost with its arm
armored, on a water path, did not occur in these games).

**`princess_reply_channels` and the other reply blocks**: `reply.predict_replies` ranks her paths through
`princess_paths` and the hazard, so the `princess_reply_channels` block, `princess_reply_ghost`,
`predicted_reply_oracle_hex` and `predicted_reply_correct_prob` change on BattleForce 2 and City (Downtown) wherever
her unit is prone with a path into water (B: her success probability) or has lost a side torso with an armored arm
and a path through water (F1); on Woodland, Desert Mountain 2 and Grasslands nothing changes (no water). Seen in
the hash: `jenner_bf2_reply` game 1004.

**Test delta** (`tools/validation/test_delta.py 78fa3ab HEAD`, `hazard-fix/test_delta.txt`): no test removed, renamed
or shadowed. Added in `test_princess_hazard.py`: `TestRules::test_the_arm_of_a_destroyed_side_torso_is_bare` (F1;
its one flagged floor, `u.armor[LA][0] > 0 and [2] > 0`, states the precondition — the arm still holds armor — not a
loosened pin), `TestRules::test_a_water_hex_left_and_entered_again_counts_twice` (F3),
`TestProneStartWaterRoll::test_javas_ranks_on_the_stored_decisions` and `::test_rule` (B), new pin
`PRONE_WATER_DECISIONS` (exact readings per decision, with and without the rule). Changed pin `SIM_DECISIONS`:
BattleForce 2 "decisions with every rank exact" 80 → 86 (A) → 88 (B), "end states with a hazard" 2,244 → 2,246 and
"… rank exact" 2,129 → 2,233 → 2,239, "end states without a hazard" 20,325 → 20,337 and "… rank exact" 19,611 →
19,918 → 19,993 (B: three ranked sets become Java's, so 14 more end states are compared); Downtown "… with a hazard:
rank exact" 1,457 → 1,458, "… without a hazard: rank exact" 19,958 → 20,109 (A). Every count rose; none is a
tolerance. Changed helper: `test_princess_longrange._units` (+ `_match_jets(rl, d["rl"])`, A), asserts unchanged.
