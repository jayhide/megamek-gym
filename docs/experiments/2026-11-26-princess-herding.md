# Princess's herding anchor: Java's friendly heat map

Date: 2026-11-26 · Status: concluded 2026-11-26 — **partly: ported exactly (the heat map, the BV that weighs it and the morale check that decides that BV), and it is the Preta's overshoot (hexes moved gap 0.43 → 0.08, 81 %; with the damage-estimate fix the Preta cell 14.8 → 18.4 vs Java 19.0) but not the Jenner's run share (75.7 → 74.8 vs 61.2, 6 %).** Not merged (review pending).
Git: megamek-gym branch `princess-herding` `6718ce3` (port `4684f16`, Preta damage estimate `227662c`, docs `6718ce3`; base `be8a82b`), megamek `04ee0bed90` + `2af35b0971` (the heat-map / morale dump, main checkout)

## Question

With Java's own candidate paths in the sim (`2026-11-26-princess-candidate-paths.md`, merged
`8a7b629`) the sim's Princess still moves more than Java's: Preta 4.49 hexes per round vs 4.06,
Jenner run share 75.7 % vs 61.2 %, and the Preta Woodland mirror reads 14.8 % RL wins vs Java 19.0.
On decisions with identical ranked sets and a moved enemy, a herding term to the single hex that best
explains Java's per-path ranks closed the hexes-moved gap to the second decimal for five units
(that entry, section D). That anchor was fitted, not read. Java's anchor is
`Princess.getFriendlyHotSpot(position)` (`PathRanker.java:119`), the friendly heat map's nearest
top-rated hot spot; with none, the allies' centre (none in 1 v 1). The sim passes no anchor.

Does porting Java's heat map exactly close the remaining movement gap, and how much of the Preta
cell?

## The Java rule (read before porting; megamek `f7057d5b41`)

- `PathRanker.rankPaths` (`PathRanker.java:119-122`): `allyCenter = owner.getFriendlyHotSpot(
  movePaths.get(0).getEntity().getPosition())`, else `calculateAlliesCenter` (`calcAllyCenter`,
  `:580-583`: `friends.size() <= 1` → null; the friends list is hers, herself included, so null in
  1 v 1). `BasicPathRanker.calculateHerdingMod` (`:622-633`): `distance(anchor, final hex) ×
  herdMentality` (1.0 at index 5), 0 without anchor; subtracted from the utility (`:1029`).
- `Princess.getFriendlyHotSpot(Coords)` (`Princess.java:4163`) → `HeatMap.getHotSpot(position,
  true)`: null if the activity map is empty or all weights are 0; else every position of weight > 0
  rated by `getHotSpotRating` (size 1: its weight; else `floor(Σ w × (L − d) / L)` over every entry,
  L the largest distance from the rated position to an entry — a `DoubleStream.sum`), the positions
  at the top rating kept in the map's iteration order, then a loop that takes the first with
  `distance < shortestRange` and sets `shortestRange = direction(...)` (not the distance).
- Map state (`initFriendlyHeatMap`, `Princess.java:4186`): movement weight 5, trim threshold 0.6,
  activity decay −200, friendly (no visibility test).
  - Her move (`calculateMoveTurn`, `Princess.java:2226`, ground units): `updateTrackers(MovePath)`:
    nothing for an empty path; else `teamActivity[last step hex] += max(BV − 100 × max(any-type
    jump MP, walk MP), 1)` (`getTeamWeightAdjustment`, BV `getBvCalculator().retrieveBV()`, else the
    initial BV) and her last known position = that hex.
  - End phase (`BotClient.changePhase(END_REPORT)` → `endOfTurnProcessing` → `updateFriendlyHeatMap`,
    `Princess.java:4214`): units of her team not hers (none in 1 v 1); last known positions refreshed
    to the units' actual hexes; `ageMaps`: positions not a tracked unit's last known one halve
    (floor), the others lose 200 (floor 0); if ≥ 60 % of the entries are ≤ 0 they are all removed;
    more than 100 entries: the lowest go.
  - A new Princess every game (`RLGameRunner.replacePrincess`, persistent reset): the map starts
    empty each game.

## Hypothesis and prediction

The anchor is mostly her own hex (the hex she ended her last move on, alive while its weight
survives the −200 a round; the Locust's weight is 1 and dies at once: `BV 432 − 100 × 8`), so the
term charges her one point per hex moved away from it and Java's next key (most hexes moved) no
longer decides her rank ties toward the far end. Predicted:

- Same state, moved enemy, identical ranked sets (the candidate entry's section-D decisions): her
  pick in the sim's pick set rises to 97–100 % with the read anchor as with the fitted one, and the
  hexes-moved gap closes there; unmoved-enemy decisions close by a part (that entry: Preta nearly all,
  the others a third).
- Whole games (`outcome_parity.py`, 1,000 sim games per Woodland mirror): the Preta hexes-moved gap
  (0.43) closes by 50–80 %; the Jenner run-share gap (14.5 pp) by 30–60 % (its anchor is found in
  fewer decisions); the Preta cell moves toward Java by 2–4 points; no cell further than 5 points.

## Decision rule (committed before the port is measured)

Pins first: the heat map's state, the anchor and the herding term per ranked path equal Java's on
every compared real-Princess decision (exact; any exception named by cause). If the pins hold:

- **confirmed** (herding is the main cause of the remaining movement overshoot) if the Preta
  hexes-moved gap closes by ≥ 50 % and the Jenner run-share gap by ≥ 30 %, no cell beyond 5 points;
- **partly** if one of the two does, or both by 20 % to the bar;
- **not the cause** if the Preta hexes gap closes by < 20 % — then the fitted anchor of the candidate
  entry stood in for something else (unmoved-enemy estimate, `MoveToContact`), said so;
- a cell that moves away from Java beyond 5 points is reported as such, not tuned.

Step speed `tools/bench/bench_sim.py` before / after; more than 20 % slower is a finding.

## Setup

- Java dump (logging only, `rl.debug.paths`, off by default): `[rl-heatmap]` per decision (anchor,
  ratings, activity map in iteration order, last known positions), `[rl-paths-herd]` (herding term per
  ranked path, ranked order), `[rl-heatmap-move]` (her move: path length, last step hex, the weight
  and its inputs, map before / after), `[rl-heatmap-aged]` (end phase: before / after).
- Re-collection with `tools/validation/princess_path_states.py` (fixture and raw files).
- Port on branch `princess-herding`; measurements from its worktree at named commits.

## What the port found that the prediction did not have

- **The weight is a Battle Value with a timing rule.** `getTeamWeightAdjustment` reads
  `retrieveBV()`, the last *computed* BV of her client's entity object. That object is new every
  round, and the only computation is `MoraleUtil.calcBvRatioMod` in `Princess.initMovement`'s
  morale check (MoraleUtil.java:190-210), which skips a unit that is broken. So: an unbroken unit's
  move is weighed with her current BV at the movement phase's start; a broken one's with -1, i.e.
  the initial BV. Broken units are common (308 of 2,008 compared moves): once damaged and behind on
  BV she fails the check, her BV leaves the ratio, the ratio term goes to +4 and she stays broken.
  The morale check itself (2d6 on the dice, `Compute.d6`) acts on nothing else: `isUnitBroken` has
  no caller. Measured before porting it: with the sim's current BV for every move the whole-game
  chain reproduces Java's anchor in 90.5 % of decisions, with Java's logged weights in 99.75 %.
  Ported: `battle_value.current_bv` (Java `MekBVCalculator` for the six units, incl. that a mount
  of a blown-off limb is *missing*, not destroyed, and keeps its BV) and `princess_morale`
  (`checkMorale`: damage level, float BV ratio, target, roll on `Game.rng`).
- **Java's `HashMap` order decides ties of the hot spot** and the summation order of its rating;
  the rating's `DoubleStream.sum` is JDK 17.0.21's compensated sum with the fixed final step
  (`sum − compensation`, checked bit for bit on 20,000 random sums against `java`); the hot-spot
  loop's bound is a *direction* (`HeatMap.getHotSpot`), kept.
- **The Preta damage-estimate offset** is one rule: `FireControl.getMaxDamageAtRange` adds
  `getDamage()` only when it is positive and the Snub-Nose PPC's is `DAMAGE_VARIABLE` (−3)
  (FireControl.java:2810-2822, ISSnubNosePPC.java:63); the sim added its range damage. A one-line
  fix, separate commit `227662c`.

## Runs

All on the workstation, 2026-11-26, scratch in the session scratchpad `herd/`.

- Collections (scripted RL side of `outcome_parity.py` vs the real Princess, Woodland 30 games per
  unit × 6, Desert Mountain 2 12 × 3, a new JVM per game): first with the dump of `04ee0bed90`
  (2,408 decisions; found the BV / morale rule), then with `2af35b0971` (2,212 decisions:
  `herd2_woodland.json.gz`, `herd2_desert.json.gz`; the fixture
  `tests/data/princess_herding_states.json.gz`, all of them, slim: 630 kB).
- Dump check: two seeded dual-bot traces byte-identical with the switch off, at both megamek
  commits.
- Same state: `samestate.py` on the non-slim compact of the Woodland collection (sim `4684f16`:
  before the damage-estimate fix).
- Whole games: `outcome_parity.py run --backends sim --arms princess --sim-games 1000`, six
  Woodland mirrors, seeds 0–999, from clean worktrees at `be8a82b` (reproduces the candidate
  entry's merged reading exactly), `4684f16` (herding; Preta, Jenner) and `227662c` (both);
  Princess's movement per unit-round with `cand/modes.py`, same policy and seeds, 1,000 games.

## Results

### A. The pins (2,212 decisions; `tests/test_princess_herding.py`)

| what | compared | exact |
|---|---|---|
| move update (map before + her move = map after, iteration order) | 2,163 | all |
| end phase (refresh, halve / −200, trim) | 2,233 (657 with a trim) | all |
| logged maps rebuilt at a capacity (16, or 32 once > 12 entries) | 6,631 | all |
| weight: BV (Java's −1 exactly when she was broken before the check), walk / jump MP | 2,000 + 48 two-reading | all |
| morale check: damage level, both BV sums, ratio term, target; break / rally and kept BV on Java's roll | 1,963 (515 rolled, 361 broken) + 98 | all |
| hot-spot ratings and anchor | 2,212 (own hex 1,116, none 739, elsewhere 357) | all |
| herding term per stored ranked path | 43,056 | all |
| the map the sim builds through a game from its own weights | 157 games, 1,530 decisions | all |
| her pick first under the sim's order where every stored per-path rank is Java's | 436 | all |

Exception classes, each by its cause, not compared: her unit changed between the morale check and
the stored observation (she moved first and fell; 40 decisions), a jump jet hit on either unit (the
reconstruction has none; 49 + 36), MoveToContact's climb-mode-only path of 0 MP (Java's one step,
not empty; 5), her walk MP changed between ranking and move line (1). A Preta whose left arm has
internal damage is compared under both readings of its blade (the observation does not carry the
blade's state: critical hit, blown off — *missing*, still counted — or destroyed), Java's must be
one of them (48 weight, 98 morale decisions). Games with a gap or an excepted decision are not
chained (25 + 34).

Choice: per-path ranks of the stored first 20 are Java's in 468 moved-enemy Woodland decisions with
the anchor, 162 without it (none in which only the anchorless ranks match); the Preta's 35 since the
estimate fix (434 / 159 before it). The 333 still different hold her other open terms.

### B. Same state (moved enemy, identical ranked sets, Woodland; sim `4684f16`)

| unit, enemy | n | anchor (own hex) | hexes: Java / no anchor / anchor | Java's pick in the sim's pick set: no anchor / anchor |
|---|---|---|---|---|
| Hunchback moved | 116 | 90.5 % (84.8) | 2.58 / 2.90 / **2.58** | 75.0 → 100.0 |
| Jenner moved | 89 | 48.3 % (46.5) | 5.36 / 5.61 / **5.37** | 83.1 → 98.9 |
| Locust moved | 129 | 0 % | 6.64 / 6.61 / 6.61 | 99.2 → 99.2 |
| Preta moved | 176 | 92.0 % (74.7) | 4.22 / 4.54 / **4.21** | 76.7 → 98.3 |
| Trebuchet moved | 83 | 85.5 % (85.9) | 3.81 / 4.14 / **3.81** | 74.7 → 97.6 |
| UrbanMech moved | 223 | 90.6 % (77.2) | 1.63 / 1.85 / **1.64** | 81.2 → 98.7 |
| Hunchback unmoved | 101 | 83.2 % | 1.85 / 3.01 / 2.34 | 30.7 → 39.6 |
| Jenner unmoved | 86 | 58.1 % | 4.27 / 5.15 / 5.01 | 30.2 → 38.4 |
| Preta unmoved | 108 | 85.2 % | 4.18 / 4.81 / 4.12 | 50.0 → 70.4 |
| Trebuchet unmoved | 58 | 70.7 % | 3.12 / 4.19 / 3.69 | 39.7 → 46.6 |
| UrbanMech unmoved | 198 | 89.9 % | 1.35 / 1.73 / 1.26 | 62.6 → 70.2 |

The candidate entry's fitted anchor (section D there) is what Java's map gives: the moved-enemy
hexes gap closes to the second decimal, the pick lands in the sim's pick set in 97.6–100 %. The
Locust never has an anchor (weight `432 − 800` floors at 1 and dies in the first end phase).

### C. Whole games (1,000 sim games per cell, Woodland)

| cell | Java (n) | before `be8a82b` W / D / L | gap | herding `4684f16` | herding + estimate `227662c` W / D / L | gap (z) |
|---|---|---|---|---|---|---|
| Trebuchet | 38.3 (1,000) | 36.8 / 4.2 / 59.0 | −1.5 | (= after) | 39.3 / 4.1 / 56.6 | +1.0 (+0.5) |
| Hunchback | 34.6 (1,300) | 32.7 / 3.7 / 63.6 | −1.9 | (= after) | 32.6 / 4.9 / 62.5 | −2.0 (−1.0) |
| Preta | 19.0 (1,300) | 14.8 / 1.0 / 84.2 | −4.2 | 17.2 / 0.7 / 82.1 | **18.4 / 1.3 / 80.3** | **−0.6 (−0.4)** |
| Jenner | 22.0 (1,000) | 21.1 / 1.0 / 77.9 | −0.9 | 22.6 / 1.4 / 76.0 | 22.6 / 1.4 / 76.0 | +0.6 (+0.3) |
| Locust | 12.0 (1,000) | 11.7 / 2.0 / 86.3 | −0.3 | (= after) | 10.6 / 1.5 / 87.9 | −1.4 (−1.0) |
| UrbanMech | 28.1 (1,000) | 25.2 / 16.9 / 57.9 | −2.9 | (= after) | 25.7 / 16.4 / 57.9 | −2.4 (−1.2) |

(Only the Preta carries a variable-damage weapon, so the estimate fix changes only Preta games;
the non-Preta cells of `4684f16` and `227662c` are the same games.) Every cell within 2.4 points
of Java (z ≤ 1.2); the Preta, the one cell outside 4 points, is now −0.6. The before / after
differences are not paired (same seeds, different games).

Princess's movement per unit-round (± SE clustered by game):

| | Java | before | herding | + estimate |
|---|---|---|---|---|
| Preta hexes moved | **4.06** | 4.49 ± 0.03 | 4.14 ± 0.02 | **4.15 ± 0.03** |
| Preta run / walk / stand % | | 91.9 / 7.4 / 0.7 | 92.5 / 6.8 / 0.6 | 91.9 / 7.2 / 0.9 |
| Preta MP used | | 8.37 | 8.35 | 8.29 |
| Jenner run % | **61.2** | 75.7 ± 1.1 | **74.8 ± 1.1** | (same) |
| Jenner walk / jump / stand % | 13.5 / 15.5 / 9.8 | 7.5 / 12.6 / 4.3 | 9.8 / 10.9 / 4.6 | |
| Jenner MP used | 6.97 | 8.02 | 7.91 | |
| Jenner hexes moved | 3.99 | 4.67 ± 0.06 | 4.40 ± 0.06 | |
| Trebuchet hexes moved / run % | | 3.39 / 81.6 | 3.03 / 78.4 | |
| Hunchback hexes moved / run % / stand % | | 2.52 / 75.4 / 4.5 | 2.00 / 61.3 / 10.8 | |
| UrbanMech hexes moved / jump % | | 1.72 / 68.0 | 1.38 / 55.7 | |

(Java columns quoted from the candidate entry; no Java whole-game movement figures exist for the
Trebuchet, Hunchback or UrbanMech.)

**Decision rule:** pins exact (A). Preta hexes-moved gap 0.43 → 0.08 (closes 81 %, bar 50 %); Jenner
run-share gap 14.5 → 13.6 pp (closes 6 %, bar 30 %; its hexes moved close 0.68 → 0.41, 40 %). One of
the two: **partly**. No cell beyond 5 points; none moved away from Java beyond it.

### D. Step speed

`tools/bench/bench_sim.py --num-games 300` (default config), twice each, alternating, machine
shared (load ≈ 6): 105.4 / 109.6 steps/s before, 100.8 / 109.6 after (−2 % in the mean, inside the
spread); "Princess select" 1.78 → 1.79 ms a step. The map's work is a few dict operations a move and
a BV computation per unit and round.

### E. Pins and seeds moved; suites

- New: `tests/test_princess_herding.py` (22 tests), fixture `tests/data/princess_herding_states.json.gz`.
- `tests/test_outcome_parity.py::test_a_legged_princess_plays_on`: seed 131 → 120 (round 10 of 14):
  herding changed the games.
- `tools/validation/princess_path_states.py`: parses the dump; `--compact --slim`.
- Nothing else moved. Suites on the branch (`6718ce3`), once each: unit 1,570 passed; integration
  17 passed; validation 151 passed, 1 failed —
  `test_val_combat.py::TestAimedShots::test_aimed_shots_accepted_only_at_an_immobile_target`
  ("no aimed shot in the trace": 13 hit-location records, none aimed). It reads a single-bot
  real-Princess Java trace only (no sim; the dump code is off in validation), and such traces differ
  run to run; not reproduced, not re-run. Logs: scratchpad `herd/suite_{unit,integration,validation}.log`.
- **Master moved under the branch**: pilot damage merged (`58e891a`) after `be8a82b`. A trial merge
  (not committed) has two textual conflicts (`firing.py` blow-off line: keep both;
  `test_outcome_parity.py` legged-Princess seed) and, on the merged tree, 3 unit failures: the
  legged-Princess seed and `test_pred_reply.py::TestCorrectProb::test_endpoints_and_dose` (seeded
  game counts move with Princess's moves), and `test_collectors.py::test_trace_ports_unique_and_within_span`
  (ports 40120–40122 shared by the pilot-damage and ultra-rough traces: master's, not this branch's).
  With pilot damage the morale check reads `Unit.pilot_hits` (wired, unpinned on the merged tree),
  and every whole-game number above is pre-merge: re-read after the merge.

## Conclusion

Java's herding anchor is her friendly heat map's hot spot, weighted by a Battle Value whose value
depends on her morale; with all three ported exactly the sim's Princess stops over-moving in the
Preta mirror (hexes 4.15 vs 4.06) and, with the Snub-Nose PPC out of her damage estimate, the Preta
cell is Java's (18.4 vs 19.0). The Jenner's run share does not move: what makes her run is not
herding (her anchor exists in half her decisions, and the hexes she covers fall 40 % of the way
while the mode does not). The Jenner's remaining gap sits in the unmoved-enemy decisions (section
B: Java's pick in the sim's set in 38 % even with the anchor), i.e. the unmoved-enemy estimate and
`MoveToContact`.

## Not checked

- Java whole-game movement figures for the Trebuchet, Hunchback and UrbanMech (their hexes moved
  fell by 0.3–0.5; Hunchback stand share 4.5 → 10.8 %): whether they now undershoot is unmeasured.
- Boards with water / bridges / buildings, 1 v N (team-mates' tracking, `updateFriendlyHeatMap`'s
  other units), BASELINES, any checkpoint.
- Crew hits in the morale check's damage level (0 in the sim until pilot damage lands; the pilot-
  damage branch's `Unit.pilot_hits` is read where it exists).
- A Preta's blade state is not in Java's observation (both readings accepted).

## Next steps

1. **Unmoved-enemy estimate + `MoveToContact`** (BACKLOG row): now the Jenner's run-share gap and
   the unmoved-enemy choice gap (section B) — the largest Princess term left.
2. Java whole-game movement reference for the Trebuchet / Hunchback / UrbanMech (re-collect the
   movement panel, ~1 h of Java): the herding port cut their hexes moved by 0.3–0.5.
3. Wire `Unit.pilot_hits` into the morale damage level when pilot damage merges (`princess_morale
   ._crew_hits` reads it already).
