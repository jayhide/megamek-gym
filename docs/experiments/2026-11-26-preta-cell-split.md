# Preta cell below Java after the melee port: where the extra Princess wins come from

> **Bottom line** — *Preta cell below Java after the melee port: the split* · kind `diagnostic` · verdict `measured`
> **Q:** Where do the sim Princess's extra 6 win points in the Woodland Preta mirror come from, and is the melee port wrong?
> **A:** No physical-attack rule error: Princess's Preta takes 14 % less damage a round because she moves 4.56 hexes a round vs Java's 4.06, a candidate-path and path-score gap. Retrain not held.

Date: 2026-11-26 · Status: concluded 2026-11-26 — **(b): no Preta-specific physical-phase rule error; Princess's Preta takes 14 % less damage per round in the sim (z −6.9) because she moves 4.56 hexes per round vs Java's 4.06 (z +10, the candidate-set / path-score gap); the melee port removed the cockpit error that had cancelled it. Also found: the sim has no pilot damage / consciousness (mixed sign). Retrain now, cell flagged**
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

## Runs

- Sim: `physical_split.py sim --unit preta --games 1000`, clean worktrees at `2222747` (after) and
  `1c02ef0` (before the melee port), 3–5 workers; RL win 13.1 / 20.1 %, the final reading's numbers
  exactly (the instrument does not perturb the game: `tests/test_physical_split.py`). Session
  scratchpad `ps/sim_after2.jsonl`, `ps/sim_before.jsonl` (not in `runs/`).
- Java: no new collection. Rich records = the 300 per-observation games (their RL win share 22.0 %,
  a high draw of the pooled 19.0); game-level quantities on all 1,300 pooled games (session
  scratchpad `physx/java{,2}`, `javaref/data/{R,B,F}__preta.jsonl`,
  `runs/outcome_parity/leg-rule-nowithdraw/`).

## Results

### A. Game level, 1,300 Java vs 1,000 sim games (mean ± SE)

| quantity | Java (1,300) | sim `2222747` | z | sim `1c02ef0` (before port) |
|---|---|---|---|---|
| RL win % | 19.0 ± 1.1 | 13.1 ± 1.1 | −3.9 | 20.1 ± 1.3 |
| rounds | 13.34 ± 0.19 | 13.79 ± 0.20 | +1.6 | 14.70 ± 0.21 |
| damage taken, RL unit | 132.4 ± 1.3 | 132.7 ± 1.2 | +0.2 | 128.6 ± 1.3 |
| **damage taken, Princess's Preta** | **65.4 ± 1.0** | **58.3 ± 1.0** | **−4.9** | 65.4 ± 1.1 |
| **… per round** | **5.46 ± 0.08** | **4.69 ± 0.08** | **−6.9** | 4.92 ± 0.08 |
| RL falls / prone rounds | 1.30 / 2.37 | 1.40 / 2.81 | +2.7 / +5.2 | 1.33 / 2.68 |
| Princess falls | 0.28 | 0.32 | +1.8 | 0.43 |
| pilot hits RL / Princess | 2.60 / 0.86 | 0 / 0 (not modelled) | — | 0 / 0 |
| Princess destroyed by: CT / engine / head / pilot | 8.1 / 6.7 / 2.5 / 2.0 % | 5.4 / 6.1 / 1.4+0.5 cockpit / — | | 8.1 / 8.4 / 3.0+1.2 / — |
| RL destroyed by pilot death | 3.3 % | — | | — |

The RL unit takes Java's damage; Princess's Preta takes 11 % less per game and 14 % less per round.

### B. Physical phase and adjacency, 300 rich Java vs 1,000 sim games

| quantity | Java (300) | sim `2222747` | z | sim `1c02ef0` |
|---|---|---|---|---|
| rounds adjacent (range 1 at firing) per game | 6.89 ± 0.17 | 7.71 ± 0.10 | +4.1 | 8.08 |
| adjacency onsets per game | 2.57 ± 0.08 | 2.63 ± 0.05 | +0.6 | 2.83 |
| … Princess's move alone closes / RL's alone / both / neither alone | 0.90 / 0.17 / 0.00 / 1.49 | 0.93 / 0.13 / 0.01 / 1.56 | +0.3 / −1.3 / +2.1 / +0.9 | 1.03 / 0.13 / 0.02 / 1.66 |
| spells broken per game (by the RL's move / Princess's / both) | 1.75 (1.42 / 0.02 / 0.30) | 1.75 (1.52 / 0.01 / 0.23) | 0.1 | 1.98 |
| limb attacks per adjacent round | 0.875 ± 0.009 | 0.881 ± 0.005 | +0.7 | 0.840 |
| physical damage per adjacent round | 5.77 ± 0.11 | 5.70 ± 0.06 | −0.6 | 4.76 (−8.4) |
| physical damage to RL per game | 39.7 ± 1.3 | 43.9 ± 0.6 | +2.9 | 38.4 |
| left kick: per game / hit / mean TN / damage per hit | 5.61 / 0.761 / 5.08 / 9 | 6.39 / 0.751 / 5.50 / 9 (applied 8.91) | hit −0.8 | right kick 6.62 / 0.643 / 6.37 |
| left punch: per game / hit / mean TN / damage | 0.38 / 0.60 / 7.12 / 5 | 0.39 / 0.56 / 7.32 / 5 | hit −0.7 | 0.15 / 0.45 / 8.02 |
| "was kicked" roll fail rate (RL) | 0.276 ± 0.016 | 0.303 ± 0.008 | +1.5 | 0.301 |
| missed-kick roll fail rate (Princess) | 0.248 ± 0.021 | 0.285 ± 0.011 | +1.6 | 0.281 |
| RL non-physical damage per round at range ≤ 1 / > 1 | 9.85 / 3.63 | 8.58 / 3.78 | −4.6 / +0.8 | 8.19 / 3.68 |
| Princess damage per round at range ≤ 1 / > 1 | 5.59 / 4.50 | 4.80 / 3.56 | −3.8 / −3.9 | 5.16 / 3.63 |
| Princess standing, conscious: damage per round ≤ 1 / > 1 | 5.40 / 4.22 | 4.75 / 3.48 | | |
| **Princess's hexes moved per round (her TMM input)** | **4.06 ± 0.04** | **4.56 ± 0.02** | **+10.3** | |
| … TMM 0 / +1 / +2 / +3 share | 15 / 44 / 39 / 3 % | 8 / 35 / 51 / 6 % (mean +0.26) | | |
| RL unit's hexes moved | 3.45 | 3.34 | | |

Damage per hit in Java's roll log is the nominal 9 / 5 on every hit; the sim's result carries the
damage applied (lower when the location runs out: 108 of 4,805 kick hits), not a rule difference.

### C. Per-attack checks the two sides can both show

- **To-hit**: within each target class the distributions agree; the only class Java has and the
  sim lacks is the *immobile* target — the RL unit with an unconscious pilot (firing report
  `immobile` without shutdown: 130 of 3,761 firing states, 119 kicks, every one a hit at TN ≤ 0).
  The sim never applies pilot damage, so never a consciousness roll (Section D).
- **Hit table**: kicks at a target prone at the firing phase: leg share 0.215 (Java) vs 0.225 (sim),
  the full-body table both. Kicks at a standing target: leg share **0.785 vs 0.883** (z ≈ 6.8); the
  non-leg hits are near-uniform over CT / LT / RT / LA / RA / HD in both (Java HD 28 of 206), i.e. the
  punch table of a kick at a standing target one level down — the table rule is pinned exactly
  (97 such kicks in `test_princess_melee.py`); Java's Princess is a level above the RL unit
  about twice as often when she kicks (21 % vs 12 % of standing-target kick hits): her choice of
  hex, not the table.
- **Damage**: kick 9, punch 5 (left arm), right arm 2 (no lower arm, halved twice): equal.
- **Piloting rolls after a kick**: fail rates within 1.6 σ (Java's records carry trigger and
  pass, not the target number).
- **Who chooses the RL side's physical attacks**: nobody on either backend (Read before
  measuring).

### D. A rule the sim does not have: pilot damage and consciousness

The sim never gives a pilot hit (no `pilot_hits` on `Unit`; head hits and falls deal none), so
there is no consciousness roll and no pilot death. Java's records show the rule at work (per-side `pilot_hits`, and
`immobile` without a shutdown in the firing report = an unconscious crew, `Entity.isImmobile`,
Entity.java:2091-2093; crew damage from head hits and falls, consciousness rolls, death at 6
hits — the Java source lines were not traced in this entry): in the Preta
mirror the RL unit takes 2.6 pilot hits per game and Princess's 0.86; the RL unit is unconscious
(immobile, −4 to every attack at it, Princess's aimed shots) at 3.5 % of firing phases and
Princess's at 1.9 % (she then neither moves nor attacks); 3.3 % of Java games end with the RL
pilot dead (a loss) and 2.0 % with Princess's (a win). Not Preta-specific as a rule, but the Preta
mirror has the most falls and head exposure (Light PPC in a 9-armor head). Net direction on the
RL win share: mixed (−3.3 losses and −2.0 wins removed in the sim, unconsciousness both ways);
it does not carry a 6-point gap of one sign, and the "standing, conscious" rows of Section B keep
the per-round deficit without it. Not listed in `docs/sim-status.md` — new BACKLOG row.

## Verdict (decision rule)

**(b), with the mechanism the rule did not spell out.** No rule-fixed per-attack quantity differs
(damage, tables given the state, piloting-roll pass rates, to-hit within class); the one to-hit
class Java has more of is the unconscious target, a missing rule (D) of mixed sign, not this gap.
Adjacent rounds per game differ (z +4.1), but onsets do not (who closes is the same); the extra
adjacency is longer spells (the RL unit prone longer: 2.81 vs 2.37 rounds, z +5.2). What carries
the win gap is the damage Princess's Preta takes: 14 % less per round (z −6.9 on 1,300 Java games),
with her standing and conscious as well, and her hexes moved per round are 4.56 vs Java's 4.06
(z +10; the RL unit's are Java's) — +0.26 mean TMM, which by the 2d6 table alone cuts the RL unit's
hit probability 5–12 % (base to-hit 5–8). That is the run / hexes-moved overshoot the Jenner showed
(`2026-11-25-princess-tie-break.md`: 4.82 vs 3.99), i.e. BACKLOG **"Princess's candidate paths: one
per Java node, not the RL move set"** (with the path-score rows behind it).

**The uncomfortable part, answered:** two errors cancelled before the port. At `1c02ef0` the
small-cockpit +1 cut Princess's physical damage per adjacent round to 4.76 (Java 5.77); the RL
unit lived longer (14.7 rounds vs 13.3) and took less (128.6 vs 132.4), and the extra rounds made
up for the low per-round damage to Princess (4.92 vs 5.46), so her damage per game matched (65.4).
The port fixed the first error exactly (5.70, per-attack numbers Java's); the second — Princess's
movement — is what is left. The port has no Preta-specific error that these records can show.

## Not checked

- The piloting-roll *target numbers* (Java's records keep pass / fail only) and the getting-up
  roll in the movement phase (the sim instrument logs only physical-phase rolls); the RL unit's
  longer prone time (2.81 vs 2.37 rounds) is not attributed — BACKLOG "Piloting-roll targets per
  trigger" is the candidate.
- The size of the TMM effect is arithmetic on the hit table, not a counterfactual run.
- Why Java's Princess kicks from a level above more often (her hex choice: part of the same path rows).
- No new Java collection: the per-attack split rests on the 300 rich games.

## Conclusion

The Preta cell's −5.9 is the known Princess movement gap (her paths are longer than Java's, so the
RL unit hits her less), exposed by a correct melee port that removed an error which had been hiding
it. No sim-vs-Java rule error in the physical phase specific to the Preta. Separately, the sim has
no pilot damage / consciousness at all (a missing rule, mixed sign, a few points of endings in this
cell). Recommendation: retrain now with the Preta cell flagged as "Princess's movement residual";
do not wait — the fix is the candidate-set port, a half-day-plus item whose effect on the other
cells is unknown.
