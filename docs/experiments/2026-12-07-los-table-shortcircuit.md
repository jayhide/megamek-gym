# How often the Java harness's LOS-table short-circuit changes Princess's moves

> **Bottom line** — *Java harness LOS-table short-circuit* · kind `validation` · verdict `measured`
> **Q:** How often does the Java harness's cached LOS-table short-circuit change Princess's moves vs upstream MegaMek?
> **A:** Rarely: 0.52 % of her move decisions on Downtown (roofs, buildings, water, stale table), none on BattleForce 2 or Woodland. Accepted and documented.

Date: 2026-12-07 · Status: **concluded 2026-12-07: decision rule branch 1 (accept and document); the short-circuit changes 0.52 % of Princess's Downtown move decisions, none on BattleForce 2 or Woodland; when a line differs it decides her move in 14 % of those decisions**
Git: megamek-gym branch `los-shortcircuit` from master `3b13a2c`; megamek branch `rl-los-shortcircuit-probe` from
`main` `f31740309d` (logging-only probe, off by default)

BACKLOG row "Java harness: the LOS table's BLOCKED short-circuit makes Princess blind from roofs / decks where a
standing mek on the floor is blind". Measurement only: nothing about the harness, the sim or any fixture changes.

## Question

`BasicPathRanker.getCachedLos` (BasicPathRanker.java:354-370) returns a blocked sentinel wherever the harness's
`LosLookupTable` (a standing mek on each hex's floor, no water rules, the terrain at build time) has no line, and
otherwise `LosEffects.calculateLOS` on the units as they stand. Upstream Princess has no table: she always computes
`calculateLOS`. The two can differ only where the table is blocked and the units see (where the table is clear both
compute the same thing). How often does that happen in her move decisions on Downtown and BattleForce 2, how often does
it change her expected damage / ranks / chosen move, and in which unit states (the validator-fix report names: a unit
above floor + 1 — roof, bridge deck —, both units inside a building, a stale table after a collapse)?

The sim reproduces the harness on purpose (`princess.los_as_they_stand`), so this sizes how far the validation oracle
(and the sim with it) is from upstream Princess, not a sim-vs-Java gap.

## Method

**Java probe** (megamek `rl-los-shortcircuit-probe`, `-Drl.debug.losprobe=true`, `MEGAMEK_RL_DEBUG=losprobe`):

- every distinct LOS computation of a ranking pass (each miss of her per-pass LOS cache): table value; if blocked,
  `calculateLOS` on the units as well; a table-blocked line the units see is a *differing line*, logged with both
  units' state at the two hexes (id, hex, whether the unit stands there now, elevation, height, prone, hex level /
  depth / building height / bridge height / basement, `Compute.isInBuilding`) and whether a table drawn on the current
  board (`LosLookupTable.standingMekLos`) would be clear (stale table);
- after the pass's own ranking, a **counterfactual ranking** of the same validated paths with `getCachedLos` computing
  every line (no table), on its own LOS cache; the pass's other per-pass caches (path success probabilities,
  artillery, damage at range) are copied before and restored after. Logged: paths whose expected damage / rank change,
  whether any path has expected damage (her MoveToContact switch), the end states at the top (rank, hexes moved) with
  and without the short-circuit. Logging only: with the switch off none of this runs; with it on her own ranking, LOS
  cache and choice are computed before the probe and not read back.

A decision (one unit, one round; MoveToContact's second pass grouped with the first) **changes** when the top end-state
set without the short-circuit is disjoint from hers, or when the first pass has no expected damage with the table and
some without (she would not have switched to MoveToContact: `mtc`); **tie** when the sets overlap but differ.

**Controls** (`los_shortcircuit_probe.py control`, the three seated scenarios of `tests/test_validate_caches_los.py`):
Princess on the roof of Downtown (5,11) must give differing lines; a prone unit (Woodland) none (lying down only lowers
a unit).

**Games** (`los_shortcircuit_probe.py run`): Java games against the real Princess, the RL side on `outcome_parity.py`'s
scripted `engage` policy (standoff 1 / 4 / 7, ε = 0.2 random reachable hex), mirror pairings of all six sim units,
forced withdrawal off, 40-round cap, Princess fire control. Start pairs drawn from the sim env's deployment zones
(passive opponent starts cut, strips swapped at random), one persistent JVM per start pair.

| board | units | start pairs per unit | games per pair | games |
|---|---|---|---|---|
| City (Downtown) | 6 | 8 | 5 | 240 |
| BattleForce 2 | 6 | 8 | 5 | 240 |
| Woodland (control: no roofs / decks) | 6 | 3 | 3 | 54 |

Limitation stated before running: the RL side is a scripted policy, not a trained agent; whether it ever stands on a
roof or deck is part of what is measured, and a trained agent's state distribution can differ (Princess's own roof /
deck states are hers either way).

## Hypothesis and decision rule (written before the runs)

Prediction: Woodland 0 differing lines (no structure above a floor). Downtown and BattleForce 2: differing lines in
< 1 % of distinct LOS computations, all with a unit on a roof or deck (including Princess's path entity carrying its
current roof / deck elevation to other end hexes, which upstream does too), none from both-inside or stale tables
outside a collapse; her chosen move changes in 0.5–3 % of her decisions on Downtown, < 1 % on BattleForce 2.

Decision (per board, share *c* of her move decisions whose choice changes, `changed` + `mtc`, Wilson 95 % interval):

1. **Accept and document** as harness behaviour if on both boards *c*'s upper bound is < 2 % and differing lines occur
   only in the expected classes (raised unit, both inside, stale).
2. **Recommend the fall-through** (later assignment: compute `calculateLOS` when either unit is above floor + 1, Java and
   sim together, fixtures re-collected) if on either board *c*'s lower bound is ≥ 1 %, or if *c* is ≥ 20 % of the
   decisions in which a line differs (the short-circuit decides her move whenever it bites, so any policy that uses
   roofs / decks — a trained Jenner — would meet it).
3. Otherwise **inconclusive at this game count**: state the band and recommend by fix cost.
4. Any differing line outside the expected classes, or on Woodland, is a finding of its own (proposed BACKLOG row).

## Results

All numbers measured here (megamek `rl-los-shortcircuit-probe` `908f281015`, megamek-gym `los-shortcircuit`
`6980191` + the report's later edits; records `runs/analysis/los_shortcircuit_1207/{downtown,bf2,woodland}.jsonl`,
`report.txt`, `control.txt`). 534 games, none failed.

**Controls.** Princess seated on the Downtown roof of (5,11) (elevation 4), RL at (4,3): 20 differing lines, all class
`raised:roof`, 5 of 7 decisions change (MoveToContact flips: with the table she sees no damage from anywhere and
switches; without it she would not). Prone units (Woodland, either side): 0 differing lines, as required. Princess
seated on BattleForce 2's only bridge-deck hex (2,6) with the RL unit at four hexes: 0 differing lines (the deck is
at the surface of depth-1 water, one level above the table's mek; no line on that board turns on that level).

**Per board** (Wilson 95 % intervals; "decision" = one Princess move decision):

| board | games | decisions | distinct LOS computations | table blocked | blocked but the units see | decisions with a differing line | exp. damage / rank differs | **choice changes** (of which MTC flip) | changed / differing decisions |
|---|---|---|---|---|---|---|---|---|---|
| City (Downtown) | 240 | 3,817 | 69,485 | 55,187 | 1,758 (2.53 %) | 3.88 % [3.31, 4.54] | 3.69 % / 3.82 % | **0.52 % [0.34, 0.81]** (19) | 20 / 148 (13.5 %) |
| BattleForce 2 | 240 | 2,391 | 91,620 | 12,013 | 0 | 0 [0, 0.16] | 0 / 0 | **0 [0, 0.16]** | – |
| Woodland | 54 | 498 | 22,924 | 4,663 | 0 | 0 [0, 0.77] | 0 / 0 | **0 [0, 0.77]** | – |

Downtown per unit (choice changes; decisions with a differing line): Locust 1.72 % [0.91, 3.24]; 9.96 %, UrbanMech
0.93 % [0.49, 1.75]; 3.71 %, Jenner 0.24 %; 12.0 %, Preta 0.11 %; 0.66 %, Hunchback 0; 0.62 %, Trebuchet 0; 0. The
units that step onto roofs (Locust, UrbanMech, Jenner) carry it. 60 of 240 Downtown games have a differing line, 13 a
changed decision.

**Classes of the 1,758 Downtown differing lines** (per distinct computation; the unit "raised" is above the table's
mek on the floor at the hex evaluated):

| class | lines | what it is |
|---|---|---|
| roof (either unit on a roof hex at the roof's height) | 832 (+ 273 mixed with the next two) | the BACKLOG row's case |
| carried (Princess's path entity at its current roof elevation drawn at a street end hex) | 178 | upstream draws it the same way (`path.getEntity()` keeps its current elevation at every end hex) |
| carried-water (Princess standing on dry ground, drawn at a depth-2 end hex: on the surface, the table on the floor) | 122 (+ 25 with a roof) | **not named by the validator report**: no roof or deck; Downtown's pond. Formally "above floor + 1 at that hex" |
| both inside a building (one or both also raised: 202) | 89 | the report's second case (line through the building, `thruBldg`) |
| stale table (the current board's table would be clear: a building collapsed in the game) | 62 | the report's third case, the "not rebuilt after a collapse" row |
| deck | 0 | BattleForce 2's deck never matters (see controls) |

By unit: the RL unit raised in 738 lines, Princess in 394 + 6, both in 469; none raised in 151 (both-inside 89,
stale 62). The 20 changed decisions: roof 9, roof + carried / both-inside mixes 9, both-inside alone 1, stale 1.

**Not measured:** an outcome reading. Changing her moves needs a behaviour switch (beyond this assignment's
logging-only instrument), and with 13 of 240 Downtown games touched and her identity-hash tie-breaks, a W / L / D
difference would be below what any affordable game count resolves.

## Conclusion

Prediction: Woodland 0 (held), BattleForce 2 < 1 % (held: 0), Downtown 0.5–3 % (held: 0.52 %), all lines in the named
classes (held with one sub-class the report did not name: a dry unit drawn at a water end hex).

Decision rule: **branch 1 — accept and document as harness behaviour.** On both boards the upper bound of the changed
share is < 2 % (Downtown 0.81 %, BattleForce 2 0.16 %), and the conditional share (13.5 %, upper ≈ 20 %) is below the
20 % of branch 2. The short-circuit is a Downtown-only effect; on BattleForce 2 and the open boards the harness is
upstream Princess's line of sight in every computation measured.

Caveats: the RL side was a scripted policy. Where a line differs, her move changes in 1 decision of 7; a trained
policy that perches on roofs (the Locust here) would meet it more often. The seated roof control shows it can decide a
whole sequence of her moves (5 of 7). If a Downtown result ever turns on roof play, that is the evidence to revisit.

## Next steps

Proposed BACKLOG rows (none started):

1. Document the short-circuit as accepted harness behaviour (`LosLookupTable` / `getCachedLos` javadoc,
   `docs/java-bridge.md` pitfall, `docs/sim-status.md` Princess row): Downtown only, 0.5 % of her move decisions under
   the scripted policy.
2. Exposure of trained Downtown checkpoints to the classes above (sim, record-only: share of Princess's decisions with
   a raised unit in the trained agents' own games; the sim reproduces the harness, so no JVM): decides whether the
   scripted-policy share understates the training distribution. Cheap (eval-sized).
3. If the fall-through is ever made: the condition must cover a dry unit evaluated at a water end hex
   (carried-water) and both-inside, not only roofs / decks.
