# Preta cell below Java after the melee port: where the extra Princess wins come from

Date: 2026-11-26 · Status: in-progress
Git: megamek-gym `245f6a2` (sim = `2222747`, unchanged under `megamek_gym/sim/` since `8d6ba97`), megamek `041b16ef6c` (main checkout, not edited)

## Question

BACKLOG "Preta cell below Java after the melee port": on the Woodland Preta mirror the scripted
RL side (`tools/validation/outcome_parity.py`) wins 13.1 % of 1,000 sim games (`2222747`) against
19.0 % of the pooled 1,300 Java games (gap −5.9, z −3.9); the shift came whole with the port of
Princess's physical-attack choice (`1c02ef0` 20.1 → `458d5a2` 13.1, same seeds). Before the port
the cell matched Java while a known-wrong melee rule (the small cockpit's +1 on physical to-hit)
was in place, so either two errors cancelled then, or the port has a Preta-specific error. Which,
and does the scoreboard retrain wait for it?

## Read before measuring

- **The RL side never makes a physical attack on either backend.** Sim:
  `Game._resolve_physical` iterates the opponents only (`megamek_gym/sim/game_combat.py:342-382`,
  "the RL bot does not make melee attacks"); Java: `RLBotClient.calculatePhysicalTurn` returns
  `null` (`megamek/src/megamek/client/bot/rl/RLBotClient.java:1069-1071`). Both sides' weapon fire
  is Princess's fire control. So a different chooser of the RL side's physical attacks is ruled
  out before any data.
- **The choice is pinned on 177 Preta decisions** (`tests/test_princess_melee.py`, 627 in all):
  legality, to-hit, table, damage, choice and score of Princess's Preta, exact. Not pinned there:
  the resolution (damage applied, location rolled, the piloting rolls after a kick), and the
  states she is in (how often adjacent).
- Preta (45 t): kick 9 (`floor(45 / 5)`), punch 5 (`ceil(45 / 10)`) with lower arm and hand —
  the left arm; the right arm has neither (punch +2 to-hit, damage halved, +1 for no hand).
  Small cockpit (+1 on piloting rolls), CASE, 11 double sinks, AMS.

## Data

- **Java**: the 300 Preta games with per-observation capture (physical-rate entry: megamek
  `81194c0c13`, reused JVMs, seeds 0–149 twice; session scratchpad `physx/java{,2}/preta__java.jsonl`):
  per physical phase every attack (type and limb, to-hit number, roll, hit, location, damage), the
  piloting rolls (unit, trigger, passed), the firing-phase positions of both units, and per round
  both units' hit points. The other 1,000 games of the pooled reference carry only per-round
  traces (positions at the RL unit's turn, hit points), so they give game length, ending, hit points
  but not attacks; they are used for those.
- **Sim**: 1,000 games, seeds 0–999, same cell, from a clean worktree at `2222747`, recorded with the
  same fields by `tools/analysis/physical_split.py` (no change to the game: it reads `round_log` and
  wraps the piloting-roll call to log it); the same at `1c02ef0` (before the melee port) to show
  what the port moved.

## Hypothesis and prediction

The melee entry's reading: per-attack numbers equal, the excess is adjacency. Prediction: no
per-attack difference; Princess's Preta is adjacent more rounds per game because she keeps the RL
unit adjacent (or re-closes) more often, not because the onset differs; size of the win gap
reproduced by the physical-damage excess. Confidence 55 %; 30 % a resolution difference in the
piloting rolls around kicks (the small cockpit's +1 on those rolls, or a missing / extra modifier);
15 % something else.

## Decision rule (fixed before reading the split)

Per-attack comparisons use attacks of Princess's Preta in both data sets, z with SEs clustered by
game; per-game quantities use Welch z.

- **(a) Rule error**: a quantity the rules fix given the state differs beyond sampling (|z| ≥ 3) —
  damage per hit by attack type and limb, the hit-location distribution per table (χ² p < 0.001),
  the pass rate of the piloting roll after a hit kick ("was kicked") or a missed one (|z| ≥ 3), or the
  to-hit number distribution *within a matched state class* (both standing, neither moved / moved)
  — and the source of the difference is found in the Java code. Described with Java and sim lines,
  not fixed here.
- **(b) Movement / path-score residual**: no (a) difference, and the excess Princess-win share is
  carried by adjacent rounds per game (|z| ≥ 3 on rounds adjacent per game or adjacency onsets per
  game), with the onset / persistence split showing Princess's move as the side that differs (the
  RL side's policy is the same code on both). Named BACKLOG row, size shown.
- **(c) Not resolved**: anything else (a difference at 2 ≤ |z| < 3 that would carry the gap, or a
  difference with no source found), with the arm that would resolve it.

## Results

(pending)
