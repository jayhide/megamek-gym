# Both-scripted residual without a skid: UrbanMech BattleForce 2 / Downtown, Preta BattleForce 2

> **Bottom line** — *Both-scripted residual without a skid (UrbanMech, Preta BattleForce 2)* · kind `validation` · verdict `mixed`
> **Q:** Do the both-scripted gaps in cells without a skid hold at 600 Java games a cell, and where do they come from?
> **A:** UrbanMech holds (BattleForce 2 draws +8.5, Downtown +6.6), Preta BattleForce 2 dissolves; no terrain concentration. Lead: the sim fires the UrbanMech AC/10 a fifth to a third more often close in and runs dry.

Date: 2026-11-28 · Status: concluded 2026-11-28 — **one of three holds, and not as a water / bridge / building rule.** Java 600 games a cell: UrbanMech BattleForce 2 **holds** (DRAW +8.5, z +3.7; the 450 new games alone +6.9, z +2.7), UrbanMech Downtown is a **residual** (DRAW +6.6 / stall +6.1, z +2.9), Preta BattleForce 2 **dissolves** (WIN −1.4, z −0.6). Woodland control (fresh Java 400) agrees within 1 point, so by the rule the UrbanMech gap is the board's; but the hex-type split puts no falls or damage on water, bridge or building hexes, and the visible mechanism — the sim fires its AC/10 in 0.78–0.83 of armed rounds at ≤ 6 hexes against Java's 0.64–0.66, runs dry sooner and draws more with both bins empty — is on Woodland too, where it washes out. Candidate: the UrbanMech's AC/10 fire decision (fire control or what feeds it), not a board rule
Git: entry on master; measured on sim `8d67aeb` (clean worktree in the session scratchpad; `megamek_gym/` and `tools/` identical to master `a83f4b8`); megamek `ce1c938d5f` (main checkout, read-only)

## Question

BACKLOG "Both-scripted residual without a skid (UrbanMech, Preta BattleForce 2)" (proposed in the
[skid cells](2026-11-28-skid-cells.md) close-out). That entry's `dual` arm (both sides scripted, the
rules engine without Princess; sim 2,000 / Java 150 games a cell) read three gaps in cells where Java
rolls (almost) no skid:

| cell | lead share sim / Java (gap, z) | Java pavement rolls / game, pushes |
|---|---|---|
| UrbanMech BattleForce 2 | DRAW 42.5 / 29.3 (+13.2, +3.2); stall +12.8 (+3.2) | 0.1, 0 % |
| UrbanMech Downtown | stall 30.4 / 20.0 (+10.4, +2.7); DRAW +8.9 (+2.1) | 1.0, 0 % |
| Preta BattleForce 2 | WIN 50.4 / 64.0 (−13.6, −3.2); LOSS +11.9 (+2.8) | 1.7, 1.3 % |

Do these hold with four times the Java games, and if one does, where in the game does it come from?

Context: on Woodland the same arm, at an older sim, read the win share within 3.5 points for every unit
([outcome parity](2026-11-25-outcome-parity.md) §3), but the UrbanMech there kept a residual of the same
direction (LOSS −7.9, z −3.1; cap draws 50.6 against 42.8, with the tool's switches, sim `367da2a`). So a
UrbanMech gap that holds is not yet a water / bridge / building rule: the Woodland control below decides
that.

## Instrument and counts

`tools/validation/outcome_parity.py` (unchanged), `dual` arm, 40-round cap, the scripted sides holding
1 / 4 / 7 hexes per game at ε 0.2, the skid-cells start pairs (BattleForce 2: (8,1) / (8,16) and
(0,0) / (7,16); Downtown: (8,1) / (8,16) and (13,0) / (5,15)). Definitions as in the skid-cells entry
(**stall** = `DRAW:round_cap` and firing-phase distance ≤ 3 in some round).

- **Sim**: the stored 1,000 games per pair (2,000 a cell, seeds 0–999, sim `8d67aeb`), *carried over*.
- **Java top-up**: the stored 75 games per pair (seeds 0–74, 8 reused-JVM lanes) are copied (unchanged)
  into a scratch directory and topped up to 300 per pair, seeds 75–299 (`--seed0 0 --java-games 300`; the
  tool skips seeds already present): 225 new games per pair, **600 Java games a cell**, 1,350 new games in
  all. 5 lanes, reused JVMs (no Princess in this arm, so the reused-JVM fault of the outcome-parity entry
  does not apply), ports 12000+.
- Power at Java 600 / sim 2,000: SE 1.6 (share near 15 %) to 2.3 points (near 50 %); a 5-point gap is
  |z| ≈ 2.2–3.1.

**Woodland control** (only for a unit with a cell that holds): the same unit's Woodland `dual` cell at
the tool's default pair (8,1) / (8,16), Java 400 games (seeds 0–399) collected fresh at `ce1c938d5f`, sim
2,000 at `8d67aeb` (3 workers). The stored `reading-clean` Woodland Java records (megamek `adf8f69edb`,
400 games) are read beside it as a Java-build check, not in the rule.

## Decision rule (fixed before any game is collected)

Per cell, pooled over its two pairs, sim (2,000) against Java (600), on the four shares WIN, LOSS, DRAW,
stall:

- **Holds (H)**: some share differs by ≥ 5 points with |z| ≥ 3, **and** the 450 new Java games alone
  (seeds 75–299, which played no part in selecting the cell) give a gap of the same sign with |z| ≥ 2
  against the same sim. → split (below).
- **Dissolves (D)**: no share differs by ≥ 3 points with |z| ≥ 2.58. → the cell's part of the row closes.
- **Residual (R)**: anything else. Reported with its numbers, no split; a proposed row only if a share is
  ≥ 5 points off.

**Harness check first**: Java seeds 0–74 (stored) against 75–299 (new), per pair and share. Any |z| ≥ 3
between them stops the reading: the harness is suspected (lanes, reused JVMs, ports) before the sim.

**Woodland control** for a unit with an H cell: the same share, same sign, ≥ 5 points with |z| ≥ 2.58 on
Woodland → the gap is not a water / bridge / building rule (unit-level: weapons, ammo, heat, crits,
piloting); Woodland within that → the board's features, and the split is by hex type.

**Split** for an H cell (sim against Java, both pairs): ending classes (`outcome_parity.end_label`),
per start pair, game length and round of the end, met share and first-contact round, falls and piloting
triggers by kind (water, bridge, building, damage, getting up), prone rounds, damage per contact round,
and the terrain (water / bridge / building / road / open) of the hexes where units stand when they fall
or take damage. The split names a candidate rule and stops there; nothing is ported.

## Prediction

The row's: the UrbanMech gap holds (55 %), Preta BattleForce 2 regresses under 5 points (60 %). Mine:
these three were picked as the largest of 48 share comparisons, so each regresses toward zero; the
UrbanMech BattleForce 2 DRAW / stall gap holds (H, about +7 to +9 points, 55 %), UrbanMech Downtown
reads (R) (50 %), Preta BattleForce 2 reads (D) or (R) under 5 points (60 %). If a UrbanMech cell holds,
the Woodland control shows the same sign (55 %): the cause is a UrbanMech rule (its AC/10 ammo running
dry and the cap draws that follow), not the board.

## Runs

Workstation, 2026-11-28 11:23–12:37 (local). Clean worktree at `8d67aeb` in the session scratchpad
(`residual/wt`; imported `megamek_gym` checked to be the worktree's; `megamek_gym/` and `tools/` equal to
`a83f4b8`, so also to the skid-cells sim). Java at megamek `ce1c938d5f`, main checkout, `git status`
clean, oldest compiled class newer than the newest source file, not edited or recompiled. Records in the
session scratchpad (`residual/rec`, `residual/rep`; not in the repo): the skid-cells files for these cells
copied unchanged (checksums equal), the stored originals in `runs/outcome_parity/skid-cells-8d67aeb/`
untouched.

- Java top-up: 6 × 225 games (seeds 75–299 per pair), 5 reused-JVM lanes, ports 12000–12004, 0 errors;
  one batch of 5 simultaneous `bridge closed` retries in the last Downtown pair (all five lanes in the same
  minute, replayed; another agent's JVMs on ports 16000+ were starting at the time), none elsewhere.
- Woodland control: Java 400 (seeds 0–399, same lanes, 0 errors), sim 2,000 (3 workers, compiled
  pathfinder built from the worktree's sources, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`).
- Harness diagnostic (added after the check fired, below): Preta BattleForce 2 seeds 0–74 re-collected on
  both pairs into a separate directory (150 games).
- Sim: carried over (skid-cells records, sim `8d67aeb`), except the Woodland control.
- Scratch scripts: `read.py` (rule), `harness.py`, `control_read.py`, `split.py` (endings, panel, hex
  kinds), `kill.py`, `phase.py`, `shots.py`, `ammo.py`.

## Results

Measured here unless marked *carried over*. Sim 2,000 games a cell (*carried over*), Java 600 (150
*carried over* + 450 new). Gap = sim − Java, ± one SE, z = `outcome_parity._prop_z`.

### 1. The three cells

| cell | WIN | LOSS | DRAW | stall | new 450 alone (lead share) | branch |
|---|---|---|---|---|---|---|
| UrbanMech BattleForce 2 | 27.5 / 32.3 (−4.9 ± 2.2, −2.3) | 30.0 / 33.7 (−3.6, −1.7) | 42.5 / 34.0 (**+8.5 ± 2.2, +3.7**) | 32.8 / 25.5 (+7.3 ± 2.1, +3.4) | DRAW +6.9 (z +2.7) | **H** |
| UrbanMech Downtown | 28.0 / 30.2 (−2.2, −1.0) | 26.4 / 30.8 (−4.4, −2.1) | 45.6 / 39.0 (+6.6 ± 2.3, +2.9) | 30.4 / 24.3 (+6.1 ± 2.0, +2.9) | stall +4.7 (z +2.0) | R |
| Preta BattleForce 2 | 50.4 / 51.8 (−1.4 ± 2.3, −0.6) | 46.6 / 45.8 (+0.7, +0.3) | 3.0 / 2.3 (+0.7, +0.9) | 1.5 / 1.3 (+0.1, +0.2) | WIN +2.7 (z +1.0) | **D** |

All three shrank from the first reading (+13.2 → +8.5, +10.4 → +6.1, −13.6 → −1.4), as expected of the
three largest of 48 comparisons. The UrbanMech BattleForce 2 gap has the same sign on both pairs (sim DRAW
44.6 / 40.4 against Java 36.7 / 31.3).

**Harness check fired once.** Preta BattleForce 2, pair (0,0) / (7,16), Java seeds 0–74 against 75–299:
LOSS 30.7 against 50.7 (z −3.0; WIN 66.7 / 47.6, z +2.9). Every other pair and share |z| ≤ 2.1. Followed
up before reading the cell: the re-collection of seeds 0–74 on this harness reads WIN 60.0 / 56.0 on the
two pairs (stored 66.7 / 61.3, z +0.8 / +0.7 between them), and the sim on the same seeds reads 53.3 / 58.7
against 47.6 / 49.8 on 75–299. The seeds 0–74 favour the RL side on both backends (the scripted standoff
and ε draws come from the seed) and the stored sample sat at the top of that: a seed subset plus a
selected fluctuation, not the lanes or the reused JVMs. The cell's reading stands (D).

### 2. Woodland control (UrbanMech, the H cell's unit)

| Java | n | WIN | LOSS | DRAW | stall |
|---|---|---|---|---|---|
| `ce1c938d5f`, fresh (the rule) | 400 | 27.6 / 27.8 (−0.2, −0.1) | 25.8 / 25.8 (+0.1, +0.0) | 46.6 / 46.5 (+0.1, +0.0) | 36.2 / 37.0 (−0.8, −0.3) |
| `adf8f69edb`, `reading-clean` (*carried over*, check only) | 400 | +2.4 (+1.0) | −5.7 (−2.4) | +3.4 (+1.2) | +2.9 (+1.1) |

The sim agrees with Java on Woodland; the two Java builds agree with each other (|z| ≤ 1.8). By the rule:
**the gap is BattleForce 2's**, and the split goes by hex type.

### 3. Split of UrbanMech BattleForce 2 (sim 2,000 / Java 600)

**Endings.** The draw excess is the round cap (41.8 / 33.3, +8.4, z +3.7). On the other side, Java has
more centre-torso kills (sim / Java 27.1 / 32.5 % of games, WIN + LOSS) and **four times the engine kills**
(1.9 / 8.2 %, z −4.8 / −5.7 per side), the sim more ammunition-explosion kills (22.4 / 18.5). Engine hits per 100 points
of damage taken are equal (0.47 / 0.49) up to the last round, so the engine kills are decided in the
killing round.

**Hex type: no concentration.** Falls per game by the hex the unit lands in: water 0.35 / 0.42, clear
0.35 / 0.40, road 0.02 / 0.04, bridge 0 / 0 — all within z 2.2. Damage taken per game: clear 57.2 / 69.3
(z −8.3), water 6.8 / 9.8 (−5.0), road 4.9 / 6.1, bridge 0.2 / 0.8; per unit-round on the hex type the sim
is 25–35 % lower everywhere (clear 1.56 / 2.12, water 1.20 / 1.86), so no terrain carries it. Java rolls
4.3 depth-1 water entries a game, and falls per game are close (RL 0.40 / 0.43, opponent 0.37 / 0.47).

**Where it is: the AC/10's ammunition.** The UrbanMech carries one AC/10 with 10 shots and a small laser.

| | sim | Java | z |
|---|---|---|---|
| AC/10 shots per armed unit-round, firing distance ≤ 3 / 4–6 / 7–10 / 11+ | 0.83 / 0.78 / 0.60 / 0.52 | 0.64 / 0.65 / 0.54 / 0.54 | |
| a bin ran dry before the end | 62.4 % | 52.5 % | +4.3 |
| capped with both bins empty | 37.4 % | 22.5 % | +6.8 |
| decided while both still had ammunition | 37.6 % | 46.7 % | |
| decided after a bin ran dry | 20.6 % | 20.0 % | |
| damage per unit-round while the enemy is armed (≤ 1 / 2–3 / 4–6 hexes) | 5.66 / 4.34 / 3.31 | 5.46 / 3.69 / 3.00 | |
| rounds, contact rounds (distance ≤ 9) | 24.8, 22.5 | 22.4, 19.3 | +3.6, +5.1 |

The sim's units fire the AC/10 in a fifth to a third more of their armed rounds at six hexes or less,
spend the bin by about the same round (median 12 / 13) in games that last longer, and the fight runs on
with small lasers until the cap: the 9-point deficit of games decided while armed is the draw excess.

**The same pattern is on Woodland**, where the outcomes agree (fresh Java 400): shots 0.83 / 0.74 / 0.72
against 0.66 / 0.64 / 0.63 at ≤ 3 / 4–6 / 7–10 hexes, capped with both bins empty 41.2 / 32.2 % (z +3.3),
decided while armed 33.1 / 39.8 % — but decided after a bin ran dry 20.9 / 14.8 %, which offsets it there
and not on BattleForce 2 (20.6 / 20.0). Downtown (R) shows no fire-rate gap (0.57 / 0.19 / 0.11 against
0.54 / 0.25 / 0.12; its AC/10 rarely runs dry: never in 48 % of games on both).

Measurement notes. Shots are read from the per-round ammunition count (drops of 1–5 between trace rows),
the same on both backends. `weapons_destroyed` at the end is 0.46 / 0.21 a unit-game (z +15.9) but is not
comparable: the sim sets a weapon destroyed when its location is lost (`firing.py:1605`), Java's
observation sends `Mounted.isDestroyed()` (ObservationBuilder.java:605), which is not `isMissing()` /
`isInoperable()` (Mounted.java:638-719); whether Java sets it for every mount of a lost location was not
checked, so the field was left out of the reading.

## Conclusion

1. **Preta BattleForce 2 dissolves** (WIN −1.4, z −0.6 at Java 600): the first reading was the seed subset
   0–74 plus a selected fluctuation; the harness check that fired on it is explained by the same seeds
   reading high on a fresh re-collection and in the sim.
2. **UrbanMech Downtown is a residual** (DRAW +6.6 / stall +6.1, z +2.9): under the |z| 3 line, a 6-point
   draw excess, no skid (0 pushes), no AC/10 fire-rate gap. Not split, per the rule.
3. **UrbanMech BattleForce 2 holds** (DRAW +8.5, z +3.7, replicated by the new games alone at z +2.7) and
   Woodland agrees, so it reads as the board's by the rule; but the split finds no water / bridge /
   building concentration of falls or damage. **Candidate rule: the scripted UrbanMech's AC/10 fire
   decision** — the sim fires it in 0.78–0.83 of armed rounds at ≤ 6 hexes against Java's 0.64–0.66 on both
   boards (fire control, `firing.best_firing_plan`, or an input to it: line of sight, arc, the conservation
   thresholds), which empties the bins before a kill and leaves both units with small lasers to the cap.
   On Woodland the sim's more frequent decisions after a dry bin offset it; why those differ by board is
   the open part and the only board-dependent piece found. Not ported, per the assignment.
4. Prediction against result: the row's (UrbanMech holds 55 %, Preta under 5 points 60 %) and mine (BF2 H,
   Downtown R, Preta D or R) were right on the branches; my Woodland prediction (same sign there) was
   wrong on the outcome — the outcome gap is not on Woodland — but right that the visible cause is a
   UrbanMech one, not the board.
5. No change to any scoreboard flag: the UrbanMech BattleForce 2 cell reads (A) against Princess (skid
   cells §1); the residual is in the both-scripted diagnostic arm, where the scripted side's fire plan is
   the sim's Princess fire control.

## Next steps

Added to BACKLOG as `proposed (2026-11-28)`:

1. **UrbanMech AC/10 fire rate, sim vs Java** (the H cell's lead): per firing phase on Java states from
   UrbanMech `dual` games (BattleForce 2 and Woodland), Java's `firing_report` fire plan against
   `best_firing_plan` on the same state — which rounds Java holds the AC/10 that the sim fires (distance,
   to-hit, line of sight, arc, ammunition left). Workstation, existing `test_val_fire_plan` machinery,
   under an hour.
2. **Weapons-destroyed measure in outcome parity**: check what Java's observation sends for the mounts of a
   lost location and count them alike on both backends (or drop the field from panels) — tooling, minutes.
