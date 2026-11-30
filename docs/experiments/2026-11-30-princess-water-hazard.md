# Princess's water hazard

Date: 2026-11-30 · Status: **in progress** (rule, first measurement and the decision rule for the whole-game reading
written before any gate run)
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
| Downtown, six mirrors | 5,400 | 726 | **9** (Locust 8, Preta 1) | 82,020 | 2,037 | 63 |

The term is on a ranked path in one game in nine on BattleForce 2 and changes her pick in 2 of 4,000 games (0.05 %):
a path through water with a bare leg is rarely the best path without the term either. Both BattleForce 2 games are
the same case: her unit lies in the pond and cannot or does not stand (Locust seed 58 of the corner pair, round 5,
at (2,4) with a bare left arm; Trebuchet seed 191 of the centre pair, rounds 20-40, at (5,2) with four bare
locations), and the turn towards the enemy it made lying down is a prone step in water, which the term scores (50
per bare location, 1000 with the right torso), so she lies still instead. It is not "never", so the term is ported;
the whole-game effect predicted from this is below the gate's resolution.

(The table was measured before the right-torso reading of point 4 was in the term; the two BattleForce 2 cells with
a changed pick were measured again with it: same counts.)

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
