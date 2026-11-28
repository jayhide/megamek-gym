# Partial cover and line of sight in water (and to prone meks), against Java

Date: 2026-11-28 · Status: in-progress (stage 1 design committed before collecting)
Git: megamek-gym `62c2d34` (measured sim), megamek `ce1c938d5f` (read-only)

BACKLOG rows: "Partial cover from water: Java's exact condition", "LOS and partial cover at depth-1
water", and — same code path, the unit heights that enter Java's `LosEffects` — "Line of sight to
and from a prone mek" and "Sim rules: water partial cover for a target on a bridge deck".

## Question

When does a mek in water get partial cover in Java — the +1 to-hit **and** the hit-location effect
(leg hits strike the cover) — as a function of water depth, standing / prone, a bridge deck above the
water, and where the attacker stands; do terrain cover and water cover stack; and when is the line
of sight to or from a prone mek (in depth-1 water or on dry ground) blocked?

The evidence on file reads two ways: today's AC/10 entry (`2026-11-28-urbanmech-ac10-fire-rate.md`
§4) found Java adds **no** +1 against a target standing in depth-1 water shot from dry ground (255 of
255 pairs) but does with the attacker in water too (37 of 44), while `2026-11-28-stationary-jenner.md`
read `ComputeTerrainMods` as granting a Jenner parked in BattleForce 2's water the cover.

## Source reading (the hypothesis)

The two readings are both right, about different things. Java keeps the to-hit modifier and the hit
table apart:

1. **The +1 is line-of-sight cover only.** `LosEffects.losModifiers` adds "target has partial cover"
   when `targetCover != COVER_NONE` (`LosEffects.java:933-947`), and it is called once, before the
   terrain block (`ComputeToHit.java:460/489`, appended at `ComputeTerrainMods.java:127`). The only
   `targetCover` it can see is the one the line sets: an intervening hex **adjacent to the target**
   whose top equals the target's absolute height, with the attacker no higher than the target and a
   standing target (`LosEffects.java:1486-1497`: `totalEl == targetAbsHeight && attackAbsHeight <=
   targetAbsHeight && targetHeight > 0`).
2. **The water bit is the hit table only.** `ComputeTerrainMods.java:167-180` ORs `COVER_HORIZONTAL`
   into the cover *after* the modifiers were taken, when the target is a mek in a water hex of depth
   exactly 1 (2 for a superheavy), `targEl == 0` (`targEl = relHeight()` = elevation + height,
   `ComputeToHit.java:339`) and `height() > 0`; `:183-205` then sets `HIT_PARTIAL_COVER` (legs strike
   the cover) and the cover state. So: standing in depth 1 → partial-cover hit table, never a +1 of its
   own. Prone in depth 1 (`height()` 0, `Mek.java:1373`), standing in depth 2 (relHeight −1), on a
   bridge deck (elevation = deck, relHeight ≥ 1) → no water cover.
3. **Absolute heights are the unit's, not the hex's + 1.** `LosEffects.calculateLOS`
   (`LosEffects.java:568, 640-652`): attacker = hex level + elevation + `getHeight()`, target = hex
   level + `relHeight()`. A standing mek in depth-1 water is at the surface (level + 0), a prone mek
   one level lower than a standing one, a mek on a bridge deck at level + deck + 1. The sim's
   `LosTable` uses hex level + 1 for every unit. This is the prone-LOS row and the reason for (a)'s
   37 of 44: two meks in the same pond are both at the surface, so a water (or ground) hex at that
   level next to the target is cover (rule 1); from the bank the attacker is one higher and it is not.
4. **Submerged units have no line to or from land.** A target whose top is below the surface
   (prone in depth 1, standing in depth ≥ 2) is "underwater"; an attacker on land against it, or the
   reverse, is blocked (`LosEffects.java:676-683, 787-793`). Between a submerged unit and one in or
   under water the line is drawn on hex floors without woods (`:1271, 1360-1366, 983-985`).
5. **Stacking**: one cover flag; the +1 is added once whatever sets it. The sim adds +1 for line cover
   and +1 for water separately (`firing.compute_to_hit`).

Sim today (`firing.py:150-158, 792-800`; `los.py` heights at `:495, 637`): +1 for line cover computed
with standing heights, +1 more for any depth ≥ 1 when not prone (also on a bridge deck, also in depth
2), the hit-table cover for the same set, and every line drawn between standing heights.

**Prediction**: every Java record agrees with rules 1–5; on the sim at `62c2d34` the differences
are exactly (a) +1 too many against a standing target in depth-1 water shot from the bank, (b) lines
the sim has to / from prone units in depth-1 water, (c) to-hit / LOS differences to and from prone
units on dry ground where woods or a hill sit next to them, (d) a normal hit table where the sim
uses the partial-cover one on the bridge deck, and +1 / no LOS for depth 2.

## Design

**M1 — carried Java records, new analysis (no JVM).** The 320 UrbanMech dual games of the AC/10
entry (BattleForce 2 160, Woodland 160; Java `ce1c938d5f`, records kept in the session scratchpad):
every weapon of both units in every firing phase, Java's `firing_report` to-hit value and description
against `firing.compute_to_hit` / `LosTable.has_los` on the reconstructed state, split by the water /
prone state of each side (dry standing, dry prone, depth-1 standing, depth-1 prone, bridge deck).
Pins rules 1, 3, 4 and 5 for depth 1 and prone units on both boards.

**M2 — new Java hold duels (dual-bot, Princess fire control, pinned seeds, roll log)** through the
exchange replay (`tests/sim_validation/fire_exchange.py`), which compares every to-hit number and
the hit table of every hit (`partial_cover` vs `normal`) with Java's dice: BattleForce 2 —
target standing in depth-1 water from the bank; both in the same water; a unit on the bridge deck
(2,6) over depth-1 water; a target prone in depth-1 water (from the bank: no line; from the water);
Downtown — a unit standing in the depth-2 hex (7,8) against one on land and one in the depth-1 hex
(7,7). Pins rule 2 (hit table) and rule 4 (depth 2) where M1 has no data. At most 4 JVMs, ports
22000-23999.

**Decision rule.** A rule is *pinned* when every Java record of its cell agrees with the source
reading above; any disagreeing record is explained from the Java source (with file:line) before code
changes — the reading, not the data, gets revised. Stage 2 (branch `water-cover`) ports the pinned
rules into `firing.py` / `los.py` and is accepted when M1's per-weapon comparison and every M2 duel
replay with **zero** differences in to-hit numbers, lines of sight and hit tables. Then the
BattleForce 2 parking cell (`runs/outcome_parity/parking-e79768e/`, sim +15.4 win points over Java)
is re-read sim-only: an upper bound on what the rule moves there; no prediction of the size beyond
"toward Java" (the target in water loses its +1 but keeps the leg cover).

Not in scope: hull breach, underwater weapon ranges ("Weapon cannot fire underwater", "Target
underwater, but not weapon" — Java `Compute.java:1446-1467`), roofs and building cover.

## Results

(pending)

## Conclusion

(pending)
