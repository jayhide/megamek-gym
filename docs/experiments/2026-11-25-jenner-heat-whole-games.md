# Jenner heat per round, sim vs Java, whole games

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `db2516f` (sim as of `9b3b5e3`, clean worktree), megamek `d395ccd52c` (own
worktree, compiled there)

## Question and decision already taken

The fire-plan port (`2026-11-25-fire-plan-parity.md`) made the sim's fire control choose Java's
plan in 437 of 437 compared Jenner firing phases, yet the frozen Jenner mirror policy still ends
8 % of its rounds at heat ≥ 10 (135 of 1,643) against 3 before `c8b120e`. The claim that this is
how Java's Jenner plays rests on phase-level parity plus a 58-round Java sample. The BACKLOG row
"Sim fire control: Jenner over-fires since `c8b120e`" keeps the Jenner out of training until
that is settled.

**User decision (2026-11-25):** this whole-game comparison runs before any Jenner retrain, and the
Jenner is released for training if it matches.

Question: over whole games under one scripted movement policy, does the sim's Jenner run as hot
as Java's — heat per round, rounds above the fire-control tolerance, shutdowns, ammunition
cook-offs?

## Setup

- Instrument: `tools/validation/outcome_parity.py` (as committed at `db2516f`), Jenner mirror,
  Woodland, fixed starts (8,1) / (8,16), 40 rounds, scripted policy (stand-off 1 / 4 / 7 drawn
  per game, ε = 0.2), both sides' weapon fire chosen by Princess's fire control on both backends.
- Arms:
  - `dual` (primary): both Jenners follow the scripted policy; no Princess movement, no melee.
    What differs between the backends is only rules and fire control. Both sides pooled.
  - `princess` (secondary): the RL side scripted, the opponent Princess (forced withdrawal off on
    both backends, the harness default since `d395ccd52c`). RL side only; Princess's stand-off
    range is known to differ (BACKLOG "Princess's stand-off range, sim vs Java").
- Java: 400 games per arm, fresh collection from a megamek worktree at `d395ccd52c` (includes
  `98da86c89a`, a new Princess per game on the persistent reset), 4 lanes, ports 14000+. No
  stored Java record is reused.
- Sim: 2,000 games per arm (seeds 0–1999) from a megamek-gym worktree at `db2516f`.
- Heat readout (scratch script over the tool's records; no change to the tool): the per-round
  trace's heat at each round start (= heat at the end of the previous round's heat phase), all
  rows but the final state. Shutdowns from the trace's shutdown flag (events = rounds entering
  shutdown, plus unit-rounds spent shut down). Cook-offs: Java from the roll log's
  `heat_checks[].ammo_exploded` per entity, the sim from a wrapper around
  `game_combat.check_overheat` in the scratch runner (behaviour unchanged).

Metrics, per unit-round start: (M1) mean heat; (M2) share at heat ≥ 6, i.e. the previous round
ended above Princess's no-penalty budget (end heat 5; utility −5 per point over capacity − heat
+ 5); (M3) share ≥ 10; (M4) share ≥ 14 (shutdown checks start); (M5) shutdown events and (M6)
heat cook-offs per 100 unit-games. Standard errors clustered by game.

## Prediction

Match. Fire plans equal Java's phase for phase and the heat rules (dissipation, movement heat,
stand-up heat, shutdown / cook-off TNs) are validated against Java, so the residual should be
noise: dual arm M3 within ±2 points, M1 within ±0.3. Level guess: 5–12 % of round starts at
heat ≥ 10, shutdowns a few per 100 unit-games, cook-offs under 1 per 100. Princess arm: a gap of
at most a couple of points from the stand-off difference.

## Decision rule (committed before any result)

Margins: M1 ±0.5 heat; M2 and M3 ±3 points; M4 ±1.5 points; M5 and M6 ±1.5 per 100 unit-games.

- **Match → release the Jenner for training.** In the dual arm every metric's gap is within its
  margin or not significant (|z| < 2), and the same holds for the princess arm's RL side — or the
  princess arm fails only through the opponent's stand-off: then M1–M3 compared within firing-
  range bins (0–2, 3–5, 6+; bins with ≥ 200 Java unit-rounds) are within margin, and the release
  stands with that attribution written down.
- **Mismatch → keep the Jenner held.** Any metric in either arm outside its margin with |z| ≥ 3
  (and, for the princess arm, not explained by the range bins). Report the smallest reproduction
  available (seed, round, the plan each backend fired, heat before and after) and a proposed
  BACKLOG row; no sim change here.
- **Inconclusive** otherwise (a gap outside its margin at 2 ≤ |z| < 3): collect 400 more Java
  games for that arm once and re-apply the rule; if still inconclusive, report as such.

## Results

## Conclusion
