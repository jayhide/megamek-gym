# Jenner heat per round, sim vs Java, whole games

> **Bottom line** — *Jenner heat per round, sim vs Java, whole games* · kind `validation` · verdict `mixed`
> **Q:** Does the sim's Jenner run as hot as Java's over whole games under one scripted policy, to release it for training?
> **A:** Both-scripted games match (heat 10+ in 5.3 vs 5.4 % of rounds), so Jenner heat rules and fire control are Java's; against Princess the sim's Jenner runs hotter, pointing at Princess. Jenner stays held, release open.

Date: 2026-11-25 · Status: concluded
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

Measured here, all of it (no stored Java record reused): Java 400 games per arm at megamek
`d395ccd52c` (own worktree, 4 lanes, ports 14000–14103, 0 errors, 0 retries; no lane or run-order
effect: the princess arm's RL share at heat ≥ 6 is 32–38 % per lane and 34–37 % per quarter of the
run); sim 2,000 games per arm at megamek-gym `db2516f` (sim `9b3b5e3`), 0 errors. Records and
scripts: session scratchpad `jheat/` (`run_heat.py`, `analyze.py`, `{sim,java}_{dual,princess}.jsonl`).
± is one game-clustered standard error.

### Dual arm (both Jenners scripted, both sides pooled): match on every metric

| metric | sim | Java | gap | z |
|---|---|---|---|---|
| M1 mean round-start heat | 3.20 ± 0.03 | 3.13 ± 0.08 | +0.07 | +0.8 |
| M2 share ≥ 6 (%) | 29.8 ± 0.3 | 29.2 ± 0.7 | +0.6 | +0.8 |
| M3 share ≥ 10 (%) | 5.34 ± 0.21 | 5.44 ± 0.48 | −0.10 | −0.2 |
| M4 share ≥ 14 (%) | 1.23 ± 0.10 | 1.26 ± 0.25 | −0.03 | −0.1 |
| M5 shutdowns / 100 unit-games | 3.15 ± 0.33 | 4.38 ± 0.93 | −1.2 | −1.2 |
| M6 cook-offs / 100 unit-games | 0.70 ± 0.13 | 0.88 ± 0.37 | −0.2 | −0.4 |

52,656 sim / 12,010 Java unit-rounds. Histogram (sim / Java, % of unit-rounds): 0: 44.2 / 45.7;
1–5: 26.0 / 25.1; 6–9: 24.5 / 23.7; 10–13: 4.1 / 4.2; 14–18: 0.9 / 1.0; ≥ 19: 0.3 / 0.3. By the
previous round's firing range, share ≥ 10: 0–2 hexes 11.1 / 11.3, 3–5 6.9 / 5.2, 6+ 2.6 / 3.7.

### Princess arm, RL side (scripted Jenner against Princess): mismatch

| metric | sim | Java | gap | z |
|---|---|---|---|---|
| M1 mean round-start heat | 4.35 ± 0.05 | 3.67 ± 0.12 | +0.68 | +5.1 |
| M2 share ≥ 6 (%) | 45.1 ± 0.6 | 35.8 ± 1.3 | **+9.4** | +6.7 |
| M3 share ≥ 10 (%) | 8.53 ± 0.39 | 5.32 ± 0.67 | **+3.2** | +4.1 |
| M4 share ≥ 14 (%) | 1.32 ± 0.17 | 1.71 ± 0.35 | −0.4 | −1.0 |
| M5 shutdowns / 100 unit-games | 1.45 ± 0.29 | 4.50 ± 1.10 | −3.1 | −2.7 |
| M6 cook-offs / 100 unit-games | 0.20 ± 0.10 | 0.00 | +0.2 | +2.0 |

11,708 sim / 3,160 Java unit-rounds. Not explained by range: by the previous round's firing range,
share ≥ 6 is 75.3 / 55.4 (0–2 hexes), 48.4 / 34.8 (3–5), 15.4 / 13.6 (6+); share ≥ 10 10.9 / 7.7,
18.2 / 5.6, 1.9 / 2.8 (Java bins 1,487 / 626 / 647 unit-rounds). Round 2 (after the opening run)
agrees, 76 / 73 % at ≥ 6; from round 3 on the sim's RL Jenner is 6–18 points hotter in every
round and at every stand-off (1: 57 / 47, 4: 46 / 36, 7: 38 / 28).

Information only, the Princess side of the same games runs the other way: Java's Princess Jenner
is the hotter one (share ≥ 10 4.7 sim / 9.9 Java, shutdowns 1.0 / 7.5 and heat cook-offs 0.25 /
3.25 per 100 games).

### Not heat, listed and not chased

- Game length: dual 13.2 sim / 15.0 Java rounds (outcomes 48.5 / 46.9 / 4.7 against 49.0 / 46.2 /
  4.8); princess arm 5.9 / 7.9 rounds, RL wins 20.7 / 24.2.
- The tool's final-state row: heat 12.4 (sim) against 4.7 (Java) in the dual arm. The sim's final
  state is taken before the last round's heat phase, Java's after it (a snapshot-timing
  difference of the instrument; the rows used above exclude it).

## Conclusion

**Mismatch branch of the rule: the Jenner stays held.** The dual arm — the comparison where only
rules and fire control differ — matches on all six metrics with gaps of a tenth of the margins:
the sim's Jenner heat rules and fire control produce Java's heat profile over whole games,
including Java's 5 % of round starts at heat ≥ 10, so the frozen policy's 8 % is not an
over-firing artifact. The princess arm does not match: the scripted Jenner runs 9 points more
often above the fire-control tolerance in the sim than in Java, at every range bin, which the
pre-registered rule counts as a mismatch. The prediction ("match; the princess arm at most a
couple of points off") was wrong for the princess arm.

What the readings say about the cause (not verified): the RL side's own movement policy and fire
control are identical in both arms, and the dual arm clears both, so the princess-arm gap comes
from what Princess does to the game — her positions, facing and state give the scripted Jenner
more shots worth their heat in the sim — and the opposite gap on Princess's own heat (Java's
Princess hotter, 7× the shutdowns) says the sim's Princess is not Java's Princess in how she moves
or fires. The sim's Princess fire control was validated against the bridge's fire proxy, not
against the real Princess (fire-plan-parity entry). Neither is a Jenner rule; both affect every
unit's training against Princess.

No same-state reproduction exists: the games diverge from the first dice roll, and the records
hold heat per round, not the plan fired or the movement mode. The smallest reading is the
princess arm, rounds 3+, previous-round range 3–5 hexes: share ≥ 10 18.2 % (sim, 2,143
unit-rounds) against 5.6 % (Java, 626).

## Next steps

1. **Princess-arm heat gap, decomposed** (BACKLOG row): log, per round and per side, the chosen
   move's mode / MP and the fired plan's heat (`firing_report.fire_plan` in Java, the round log in
   the sim) in the same scratch runner, both arms; splits the RL gap into movement heat and weapon
   heat, and the Princess-side gap into the real Princess's fire control against the port.
   Workstation, ~30 min (400 Java games at 4 lanes).
2. Open decision for the user: release the Jenner on the dual-arm match (the question the hold was
   about), or keep it held until row 1 says the princess-arm gap is Princess's, not the Jenner's.
