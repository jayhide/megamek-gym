# Princess's herding anchor: Java's friendly heat map

> **Bottom line** — *Princess's herding anchor: Java's friendly heat map, ported* · kind `sim-port` · verdict `ported`
> **Q:** Does porting Java's herding anchor exactly close the sim Princess's remaining movement overshoot and the Preta cell?
> **A:** Partly: pinned exactly on 2,212 decisions; Preta hexes moved 4.49 to 4.14 (Java 4.06) but Jenner run share barely moves (75.7 to 74.8, Java 61.2). With a damage-estimate fix the Preta cell matches Java (18.4 vs 19.0).

Date: 2026-11-26 · Status: concluded 2026-11-26 (review fixes: addendum) — **partly: ported exactly (the heat map, the BV that weighs it and the morale check that decides that BV), and it is the Preta's overshoot (hexes moved gap 0.43 → 0.08, 81 %; with the damage-estimate fix the Preta cell 14.8 → 18.4 vs Java 19.0) but not the Jenner's run share (75.7 → 74.8 vs 61.2, 6 %).** Merged to master `aca1cfc` (2026-11-27; second review: F3 withdrawn and reverted, see the merge section).
Git: megamek-gym branch `princess-herding` `6718ce3` (port `4684f16`, Preta damage estimate `227662c`, docs `6718ce3`; review fixes `f3f4f8d`; F3 revert `7c3bb1c`; base `be8a82b`; merged `aca1cfc`, game-hash references `08f1eeb`), megamek `04ee0bed90` + `2af35b0971` (the heat-map / morale dump, main checkout)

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
- Crew hits from the sim's own pilot damage in the morale check (the branch predates the pilot-damage
  merge; `Unit.pilot_hits` is read where it exists). *Corrected in the review:* the rule itself is
  pinned — the fixture's units carry Java's crew hits (425 decisions with pilot hits > 0, 336 of
  them compared morale checks, 12 whose damage level the crew hits decide), and the first version of
  this bullet said unpinned.
- A Preta's blade state is not in Java's observation (both readings accepted; the sim's rule is
  pinned without a JVM since the review).
- Passive opponent start hexes (`passive_opponent_starts.json`) were measured on a Princess without
  herding; not re-measured here (BACKLOG: once, after all pending Princess ports are merged).

## Next steps

1. **Unmoved-enemy estimate + `MoveToContact`** (BACKLOG row): now the Jenner's run-share gap and
   the unmoved-enemy choice gap (section B) — the largest Princess term left.
2. Java whole-game movement reference for the Trebuchet / Hunchback / UrbanMech (re-collect the
   movement panel, ~1 h of Java): the herding port cut their hexes moved by 0.3–0.5.
3. Wire `Unit.pilot_hits` into the morale damage level when pilot damage merges (`princess_morale
   ._crew_hits` reads it already).

## Addendum: independent review and fixes (2026-11-26)

An independent review of `6718ce3` found four issues and two test / entry problems; all fixed on
the branch in `f3f4f8d` (F3 withdrawn and reverted 2026-11-27 after a second review: see its row) (docs in the next commit) (each checked first against the megamek source of the main checkout, `ce1c938d5f`; line numbers are its). Numbers measured
on the branch after the fix unless marked.

### What the diff does that the entry did not list

- **The reply oracle shifts.** `reply.predict_replies` — the `princess_reply_channels` block, its
  `princess_reply_ghost` variant and the `predicted_reply_oracle_hex` / `predicted_reply_correct_prob`
  diagnostics — ranks Princess's replies with her herding anchor (`Game.princess_anchor`) and with
  the Preta estimate fix, so checkpoints trained with those blocks before this branch see shifted
  inputs as well as shifted dynamics (caveat in `CLAUDE.md`, next to the `054ebdd` one). The
  learned `predicted_reply_channels` block does not call her ranker (only its inputs move with
  the games).
- **A new dice draw.** The morale check rolls 2d6 on `Game.rng` whenever 2 < target < 12. Pristine,
  that is from round 1 in six pairings (target 2 − 1 + 2: BV ratio ≤ 0.5): Princess Locust vs
  Trebuchet (432 / 984 = 0.44), Preta (0.40), Hunchback (0.41), Jenner (0.49), Princess UrbanMech vs
  Preta (0.47), Hunchback (0.48); elsewhere once damage moves the target. Every later die of those
  seeded games shifts.
- **The Preta estimate fix applies to both sides.** `_sum_weapon_damage` is her estimate of her own
  damage and of the enemy's, so an RL Preta's Snub-Nose PPC drops out of her threat estimate too.
- **Passive start hexes** (`passive_opponent_starts.json`) were measured on a Princess without
  herding; they are re-measured once, after all pending Princess ports are merged (user decision
  2026-11-26, BACKLOG herding row).

### Findings and fixes

| # | finding | Java | fix | pinned by |
|---|---|---|---|---|
| F1 | BV counted a mount of a blown-off limb that a critical hit had destroyed earlier (`_destroy_location` overwrote the crit state for the whole location). Preta blade crit, then left torso destroyed: 884 either way, Java 871; UrbanMech AC/10 crit, then right arm blown off: 360 either way, Java 347 | `Entity.applyDamage` turns hit into destroyed (Entity.java:7394-7400), `destroyLocation(loc, true)` only sets missing (:12519-12553); BV skips `isDestroyed()` (`processOffensiveEquipment` BVCalculator.java:977, `assembleAmmo` :1202, `countsAsDefensiveEquipment` :505) | `Unit.weapon_mount_destroyed` / `equipment_mount_destroyed` = Java's `isDestroyed()`: set by a critical hit and by a location destroyed by damage, not by a blow-off; BV reads only them; in `Game.clone` (deepcopy) and the per-phase snapshots (`weapons[i].mount_destroyed`, `equipment_mount_destroyed`, `blown_off`); `reconstruct_unit` maps Java's weapon `destroyed` to it | `TestRules::test_bv_blown_off_after_a_critical` (both cases, Java arithmetic: 8.625 × 1.50 × 0.95 and 15 × 0.88), `test_mount_state_reaches_clone_and_snapshot`; fixture pins unchanged |
| F2 | `JavaCoordsMap` has no treeified buckets (capacity ≥ 64, ninth key in a bucket) | `HashMap.putVal` → `treeifyBin` (resize below 64, else `TreeNode.treeify`, `moveRootToFront`) | not ported (a red-black `TreeNode` port, insert / delete / split, for a state no game reached): detected — `JavaCoordsMap.treeified`, round-log key `princess_heatmap_treeified`, never an exception; named gap in `docs/sim-status.md`, BACKLOG row | `test_treeify_reachable_only_on_wide_boards` (only Grasslands, 32 columns, can put nine hexes in one bucket of 64), `test_treeify_is_counted`, `test_treeified_map_is_reported` |
| F3 | ~~BV jump MP and the move weight's jump MP had no submerged-jets rule~~ **Withdrawn (reverted 2026-11-27): not a finding.** Downtown's (7, 8) is depth-2 water, but neither Java reader deducts submerged jets | `Mek.getJumpMP` applies the rule only when `!mpCalculationSetting.ignoreSubmergedJumpJets()` (Mek.java:1100); the Builder default is `ignoreSubmergedJumpJets = true` (MPCalculationSetting.java:138), cleared only by `deductSubmergedJumpJets()` (:227-230) for `DEDUCT_SUBMERGED_JJ` (:93, read by `Entity.getJumpMPWithTerrain`, Entity.java:3621-3623, i.e. movement: `MoveStep.getAvailableJumpMP`, MoveStep.java:3739-3741). BV reads `getJumpMP(BV_CALCULATION)` (BVCalculator.java:320-322; `BV_CALCULATION` = MPCalculationSetting.java:112-123, no `deductSubmergedJumpJets`); the heat map's weight reads `getAnyTypeMaxJumpMP` (HeatMap.java:604) → `getJumpMP()` = `STANDARD` (Entity.java:3582-3595, MPCalculationSetting.java:55) | The fix agent's `battle_value.jump_mp_in_water` / `current_bv(u, board)` / the move weight's use of it are removed (helper deleted): BV and weight read `Unit.jump_mp` again, as before the review | `test_submerged_jets_leave_bv_and_weight_alone` (Jenner 875 and UrbanMech 504 on (7, 8), (7, 7) and dry ground; weight with jump 5; the only depth-2 hex of the supported boards). Java's 875 / 504 there are the second review's figures, carried over (no Java observation reports current BV); they equal the pristine BVs pinned by `test_val_unit_state.py`. The real Java gap at that hex is movement (no legal jump from depth 2), BACKLOG row, not started |
| F4 | Morale check and heat map also ran for a scripted opponent (`opponent_move_source = "legal"`: outcome_parity's dual arm, the decision-state replay), where Java's dual-bot game has no Princess and rolls no morale dice | — (no Princess) | `Game.princess_controls_opponents`; check, move record and end phase run only for `"princess"` | `test_scripted_opponent_rolls_no_morale` (Princess game rolls from round 1, scripted none, map empty) |
| T1 | `test_choice_with_the_anchor` compared ranks within 1e-6 | Java logs full-precision doubles | exact `==` (and the two floor comparisons): every rank-exact decision matches bit for bit, counts unchanged | the test |
| T2 | jump-jet-damaged decisions skipped (49 + 36) | — | `_match_jets`: the reconstruction's jets matched to Java's `mp_jump` (which torso does not change the BV); all comparisons hold on them. That exposed two test bugs, fixed: the morale test read the dump's first BV record although it can hold earlier rounds' (now the record of the decision's round), and the chain test now excludes, as the weight test does, the game whose walk MP changed between ranking and move line | counts: weights 2,000 → 2,072; morale checks 1,963 → 2,046 (556 rolled, 395 broken); chains 157 → 178 games (1,758 decisions); choice rank-exact 468 → 473, Java's pick first 436 → 441 |

`fell` (40) stays excepted: the stored observation is after her move and Java's state at the morale
check is not in the fixture.

### Whole games on the branch, before / after the fix (measured)

Seeded sim games, random RL policy, 30 rounds, hash of every phase snapshot's unit state plus the
dice state at the end (`herding-fix/games.py` in the session scratchpad):

- vs Princess, Woodland, six mirrors + Trebuchet–Locust + Hunchback–UrbanMech, 150 seeds each: **0 of
  1,200 games change**; Downtown, six mirrors + Trebuchet–Jenner + Hunchback–UrbanMech, 100 seeds
  each: **0 of 800** (F1 and F3 states are rare; F3 needs a jumper in (7, 8) at a movement start).
- scripted opponent (`"legal"`), Woodland, same pairings: **685 of 1,200 change** (F4: no morale
  dice), 607 of them in unit state.
- F2 on Grasslands (four mirrors, 50 seeds, 60 rounds): largest map 19 entries, capacity ≤ 32,
  never treeified.

No pin of the unit suite moved on the branch (the dual-arm outcome_parity tests pin no trajectory).
Suites on the branch after the fix, once each, `-n 3` / `--trace-workers 4`: unit 1,577 passed
(`test_princess_herding.py` 29); validation (`--port 16000`) 152 passed (the aimed-shot trace test
that failed once before passed); integration not re-run.

### Merge note (for whoever merges; not merged here)

Master moved under the branch (pilot damage `58e891a`, and the scoreboard / efficiency commits).
Order: branch `fast-pathfinding` merges first; then this branch.

- Textual conflicts: `megamek_gym/sim/firing.py` (keep both `blown_off_this_phase.add` and
  `blown_off_locs.add`); `tests/test_outcome_parity.py` (legged-Princess seed: take the one measured on
  the merged tree, below); `docs/sim-status.md` (keep both sides' rows);
  `docs/experiments/2026-11-26-princess-herding.md` and `docs/experiments/BACKLOG.md` (this branch
  carries master's `e32cb2a` versions plus the review's changes: take the branch's side, then
  re-apply any later master edits to them).
- Trajectory re-pins on the merged tree (seeded games change with Princess's moves):
  `test_outcome_parity.py::TestSim::test_a_legged_princess_plays_on` (seed), `test_pred_reply.py::
  TestEnvBlock::test_info_fields` (needs another seed range), `TestCorrectProb::
  test_endpoints_and_dose` (valid count). Measured on a trial merge of `f3f4f8d` into master `6540d2b`
  (not committed; session scratchpad `herding-fix/mt/`): unit suite 1,689 passed, 3 failed, exactly
  these three, and with the re-pins below all pass: legged Princess **seed 291** (leg lost in round
  3 of 7; the review measured the same before F1 / F4, so the fixes do not move it);
  `test_info_fields` seed window `range(50, 60)` → **`range(112, 122)`** (no enemy-immobile round
  in 50–79 any more; seed 112 has one; 58 valid decisions); `test_endpoints_and_dose` seeds
  `range(41, 47)` → **`range(41, 48)`** (17 valid at 41–46, under its floor of 20). The herding
  tests pass on the merged tree (pilot damage in).
- `fast-pathfinding`'s `tests/data/game_hashes.json` must be re-recorded from the merged tree, after
  checking that its compiled and pure-Python paths agree there.
- With pilot damage the morale check reads the sim's own `Unit.pilot_hits`; re-run
  `test_princess_herding.py` and the whole-game reading (section C) after the merge.
- Passive start hexes: re-measured once, after all pending Princess ports are merged (not after this
  one alone; user decision 2026-11-26).

## Merged (2026-11-27)

User decision 2026-11-27: merge what is implemented; anything needing further implementation is on
hold in BACKLOG. Final master: merge `aca1cfc` (branch head `7c3bb1c`), game-hash references
`08f1eeb`, docs in the commit after it.

**Second review, F3 reverted (`7c3bb1c`).** Java does not deduct submerged jump jets from either
reader the fix had changed. `Mek.getJumpMP` applies the submerged rule only when
`!mpCalculationSetting.ignoreSubmergedJumpJets()` (Mek.java:1100); the settings Builder defaults
`ignoreSubmergedJumpJets = true` (MPCalculationSetting.java:138) and only `deductSubmergedJumpJets()`
(:227-230) clears it, for `DEDUCT_SUBMERGED_JJ` (:93). The BV reads
`getJumpMP(BV_CALCULATION)` (BVCalculator.java:320-322; `BV_CALCULATION`, MPCalculationSetting.java:112-123,
does not call it), the heat-map weight `getAnyTypeMaxJumpMP()` (HeatMap.java:604) → `getJumpMP()` =
`STANDARD` (Entity.java:3582-3595, MPCalculationSetting.java:55). `DEDUCT_SUBMERGED_JJ` is read by
`getJumpMPWithTerrain` (Entity.java:3621-3623), i.e. movement (`MoveStep.getAvailableJumpMP`,
MoveStep.java:3739-3741). `battle_value.jump_mp_in_water` and `current_bv`'s board argument are
removed; the morale check and the move weight read `Unit.jump_mp` again (the branch's state before
F3). `test_submerged_jets_leave_bv_and_weight_alone` pins Jenner 875 / UrbanMech 504 on Downtown
(7, 8): the second reviewer's Java figures, carried over (no Java observation reports current BV;
they equal the pristine BVs that `test_val_unit_state.py` pins against Java). The real Java
difference at that hex is movement (no legal jump from depth 2; BACKLOG row, on hold).

**Conflicts.** `megamek_gym/sim/firing.py`: both `blown_off_this_phase.add` (pilot damage: the hip
+2 of a blown-off leg) and `blown_off_locs.add` (BV's missing mounts) kept. `tests/test_outcome_parity.py`:
re-pinned (below). `docs/sim-status.md`: the branch's `rankPath` and herding rows, master's
candidate-path row (it carries the pilot-damage merge's Preta BattleForce 2 reading).
`BACKLOG.md`: the branch's herding-block rows, master's pilot-state and compiled-pathfinding rows.
This entry: the branch's side (master had not touched it since `e32cb2a`).

**Re-pins (measured on the merged tree; each a new trajectory, no tolerance).**
- `test_outcome_parity.py::TestSim::test_a_legged_princess_plays_on`: seed 214 → **291** (her leg
  lost in round 3 of 7; the end `ammo`). A scan of seeds 120-290 on the merged tree finds no game in
  which her unit loses a leg before the last round; seed 214 (master's pin, round 23 of 27) no longer
  does. The review's trial merge measured the same seed.
- `test_pred_reply.py::TestEnvBlock::test_info_fields`: `range(50, 60)` → **`range(112, 122)`**.
  Window 50-59 now has no round with the enemy immobile at the RL decision (the test failed on
  `n_immobile >= 1`, 0); 112-121 has one (seed 112) and 58 valid decisions. (Windows are
  stream-dependent: 60-69 would have two, 64 and 69; the review's "none in 50-79" holds for
  windows 50 and 70, not 60.)
- `test_pred_reply.py::TestCorrectProb::test_endpoints_and_dose`: `range(41, 47)` →
  **`range(41, 48)`** (41-46 hold 17 valid decisions, under the floor of 20).

**Game-hash gate.** The extension rebuilt (`tools/build_pathfind.py`, exit 0; the merge does not
touch `movement.py` / `board.py`). On the clean merge commit both forms record identical digests:
compiled vs `MEGAMEK_PURE_PYTHON_PATHFIND=1`, 296 / 296 default games and 64 / 64 long games equal.
Against the `632bfc5` references every digest changes (296 / 296, 64 / 64) because the per-phase
snapshots in `round_log` gained `blown_off`, `weapons[i].mount_destroyed` and
`equipment_mount_destroyed`; with those keys stripped, 244 / 296 and 58 / 64 games still differ in
play (Princess's anchor, the morale dice, the Preta estimate) and 52 / 6 are identical, observation
bytes included. References re-recorded from `aca1cfc` (`08f1eeb`, 8 games per cell as before;
`check` IDENTICAL in both files afterwards).

**Suites on merged master** (workstation shared with another project's tests, load 4-15):
unit 1,764 passed in 2 min 0 s; integration 17 passed in 55 s; validation 180 passed in 6 min 37 s (`--port 14000`). All on `08f1eeb` plus these docs.

**What the merge changes, incidental effects included.**
- Princess's moves: the herding anchor from her friendly heat map, the BV / morale check that weighs
  it, variable-damage weapons out of her quick estimate (both sides' estimate: an RL Preta's
  Snub-Nose PPC drops out of her threat estimate too).
- Dice: the morale check rolls 2d6 on `Game.rng` when 2 < target < 12, so later dice of seeded
  games shift (six pairings from round 1).
- Reply oracle: `princess_reply_channels` (and `princess_reply_ghost`, `predicted_reply_oracle_hex`,
  `predicted_reply_correct_prob`) rank her replies with the anchor: shifted inputs for checkpoints
  trained with those blocks.
- Round log: per-phase unit snapshots gain `blown_off`, `weapons[i].mount_destroyed`,
  `equipment_mount_destroyed`; a round with a treeified heat-map bucket gains
  `princess_heatmap_treeified` (Grasslands only, never seen).
- State: `Unit.weapon_mount_destroyed` / `equipment_mount_destroyed` / `blown_off_locs`;
  `Game.princess_heatmap` / `princess_broken` / `princess_round_bv` (reset per game, copied by
  `clone`); `Game.princess_controls_opponents` (no morale / heat map for `opponent_move_source =
  "legal"`).
- Observation planes and base features: unchanged (no new channel or feature; on identical states
  the observation bytes are identical, the 52 + 6 games above).
- Speed: not re-measured on the merged tree; on the branch `bench_sim.py` 105.4 / 109.6 → 100.8 /
  109.6 steps/s (section D, carried over).

Not done here (BACKLOG, on hold by the user's 2026-11-27 decision): the deep-water jump fix in
movement and Princess's candidates, the unmoved-enemy estimate + `MoveToContact`, the morale
crew-hits whole-game re-check, the passive start-zone re-measure, the box deployment, any eval or
retrain.
