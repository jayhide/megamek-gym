# Princess's herding anchor: Java's friendly heat map

Date: 2026-11-26 · Status: in progress
Git: megamek-gym branch `princess-herding` (base `be8a82b`), megamek `04ee0bed90` (the heat-map dump)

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

## Runs

## Results

## Conclusion

## Next steps
