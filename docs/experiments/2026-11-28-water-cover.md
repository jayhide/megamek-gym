# Partial cover and line of sight in water (and to prone meks), against Java

> **Bottom line** — *Partial cover and line of sight in water and to prone meks* · kind `sim-port` · verdict `ported`
> **Q:** When does a mek in water get partial cover, and when is the line to or from a prone or submerged mek blocked?
> **A:** Water covers the legs but never adds +1; the +1 is line cover at the units' own heights; no cover on a deck; no line from submerged to land. Port matches Java on 8,136 comparisons bar 14; a parking-cell gap 15.4 to 5.8.

Date: 2026-11-28 · Status: concluded 2026-11-28 — **source reading confirmed on every Java record; fix on branch `water-cover` (`13845c2`), not merged.**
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

Every Java record agrees with rules 1–5 (decision rule: pinned). Two things the prediction did not
say: Java's **fixed deployment on a bridge hex puts the mek in the water beneath the deck**
(elevation −1; the sim cannot represent it), so the bridge was measured with a mek that walks onto
the deck; and the residual on Woodland (below) is not about water.

### M1 — carried Java records (320 UrbanMech dual games, measured anew on sim `62c2d34` and on the branch)

Per weapon per firing phase, Java's report against the sim on the reconstructed state:

| | BattleForce 2 | Woodland |
|---|---|---|
| to-hit numbers compared (both can fire) | 3,723 | 4,413 |
| ... with a prone / in-water / bridge-deck unit | 989 | 249 |
| differ, sim `62c2d34` | **393** (all off-surface) | 6 (1 off-surface) |
| differ, branch | **0** | 5 (none off-surface) |
| Java "LOS blocked", the sim has a line: `62c2d34` / branch | 153 / **0** | 5 / **0** |
| the sim has no line, Java fires | 0 / 0 | 0 / 0 |
| Java "Target underwater, but not weapon" / "Weapon cannot fire underwater", the sim fires | 9 / 9 (not in scope) | 0 |

On `62c2d34` the 393 were: target standing in depth-1 water shot from the bank, +1 in 341 of 341
(Java's cover count: 0); both in water, +1 too many in 13 of 71 (adjacent, no cover hex: Java's
58 others have line cover); a target on the bridge deck or shooting from it, +1 in 29; prone
attackers / targets on dry ground, 7 (−1: the line seen from a standing height). The 153 lines:
93 / 37 to and from a prone mek in depth-1 water, the rest to and from prone meks on dry ground
next to a rise (rule 3). The 5 Woodland residuals are lines that run between hexes with woods on
one side and a cover hex on the other: Java takes one side with its woods **and** cover
(`LosEffects.java:1187-1193`), the sim the worse woods and cover from either side — same on both
sims, a separate rule (proposed row).

### M2 — new Java hold duels (seed 1, `ce1c938d5f`, Locust / Jenner)

| duel | Java | sim `62c2d34` | branch |
|---|---|---|---|
| in depth-1 water, shot from the bank (BF2 (3,13) ← (7,13)) | no +1; 4 of 4 hits on the water mek on the partial-cover table | +1 on every shot | exact |
| both in one pond ((1,14) ↔ (4,14)) | +1 and partial-cover table both ways (20 hits) | exact (water +1 coincides) | exact |
| bridge deck from the bank / from the water | no +1, normal table (31 hits on the deck unit); the pond mek gets the table from the deck shooter | +1 and leg cover on the deck | exact |
| prone in depth-1 water / standing in depth 2 (Downtown (7,8)) vs land | no line either way | lines | exact |
| underwater combat (prone in water vs in water; depth 2 vs depth 1) | to-hit numbers as the sim's port; weapons out for underwater rules | — | to-hit / LOS exact, the weapon rules not ported |

### BattleForce 2 parking cell, sim-only re-read (Jenner parks on (3,13), Princess arm, 1,000 games, same seeds)

| | W / L / D | gap to Java (200 games, 61.0 / 35.0 / 4.0) |
|---|---|---|
| master `5b59cae` (control, = the `e79768e` reading exactly) | 76.4 ± 1.3 / 22.0 / 1.6 | +15.4 (z +4.5) |
| branch `water-cover` `13845c2` | **66.8 ± 1.5** / 25.9 / 7.3 | **+5.8 (z +1.6)** |

The rule moves the cell 9.6 points toward Java, about 60 % of its gap (measured; Java carried
over from the stationary-Jenner entry). Rounds at the hex 4.63 → 5.63 a game, draws up to 7.3
(Java 4.0), Princess's range at the hex 2.45 → 2.28 (Java 3.01): her closing nearer than Java's
(that entry's finding) is untouched.

## Conclusion

The two earlier readings were both right: in Java the water a mek stands in **covers its legs but
adds no +1**; the +1 comes only from the line, which is drawn at the units' own heights — so meks in
one pond cover each other, and the bank does not. A mek on the bridge deck has neither, and a
submerged mek has no line to land at all. The branch makes weapon fire match Java on all 3,723 +
4,413 recorded comparisons except 5 divided-line cases (separate rule) and the 9 underwater-weapon
cases (out of scope).

Behaviour changes on the branch: every to-hit against or from a unit in water, prone, or on the
bridge deck (both sides' fire control, the firing report, `reply.expected_damage` → the reply /
predicted-reply planes); Princess's movement estimates, the observation's `has_los` /
partial-cover features and the precomputed table are unchanged (standing heights).
`tests/data/game_hashes*.json` need re-recording (36 of 296 reference games and the
`locust_bf2_long` cell differ, including non-water boards through prone lines).

## Next steps

Proposed rows (BACKLOG): divided-line woods + cover chosen together; underwater weapon rules
(`Compute.java:1446-1467`, `COVER_UPPER`); a mek on a building roof drawn at roof height; a
fixed deployment on a bridge hex (Java: beneath the deck).

