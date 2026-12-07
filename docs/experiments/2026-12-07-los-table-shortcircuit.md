# How often the Java harness's LOS-table short-circuit changes Princess's moves

Date: 2026-12-07 · Status: in-progress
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

(pending)
