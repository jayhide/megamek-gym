# Which scoreboard cells does the missing skid rule touch?

> **Bottom line** — *Which scoreboard cells does the missing skid rule touch?* · kind `validation` · verdict `measured`
> **Q:** Which BattleForce 2 and Downtown mirror cells does the unported pavement skid rule move, by scripted whole-game parity?
> **A:** Downtown yes, BattleForce 2 no: Trebuchet, Hunchback and Preta Downtown off Java by 11-14 loss points, Jenner and UrbanMech Downtown and all six BattleForce 2 cells in parity. Scoreboard cells flagged accordingly.

Date: 2026-11-28 · Status: concluded 2026-11-28 — **Downtown carries the skid gap, BattleForce 2 does not.** Against Princess (sim 2,000 / Java 300 games a cell) Trebuchet, Hunchback and Preta Downtown read (B) (LOSS −13.8 / −12.4 / +10.9), Jenner and UrbanMech Downtown (A); all six BattleForce 2 cells (A). Java pushes a unit off the board after a pavement skid in 19.7 / 2.7 / 27.3 / 15.3 / 0.0 % of those Downtown games, 0–4.7 % on BattleForce 2. Flags: "sim gap: no skid rule" Trebuchet, Preta (and Locust) Downtown; "sim gap" Hunchback Downtown; "skid caveat" Jenner Downtown; none elsewhere
Git: entry on master; measured on sim `8d67aeb` (clean worktree; `megamek_gym/` identical to `a210803`, the Locust Downtown reading's sim); megamek `ce1c938d5f` (main checkout, compiled classes newer than every source file, not edited)

## Question

BACKLOG "Which BASELINES cells the skid gap touches" (proposed in `8d67aeb`). The
[Locust Downtown parity reading](2026-11-28-locust-downtown-parity.md) found Java's pavement skid
(`Entity.checkSkid`, unported) pushing a unit off the board in 30.5 % of Locust Downtown games against
Princess and the sim 14 LOSS points away. For the mirror cells on the two boards with paved roads —
City (Downtown) for the Trebuchet, Hunchback, Preta, Jenner and UrbanMech, BattleForce 2 for all six —
how far apart are sim and Java whole-game outcomes under the same scripted policy, and in what share of
Java games does a skid decide or shape the game?

## Instrument and cells

`tools/validation/outcome_parity.py` (unchanged), 40-round cap, forced withdrawal off on both, the
scripted RL side holding 1 / 4 / 7 hexes per game at ε 0.2.

- **`princess` arm** (decision): RL side scripted, opponent Princess (sim port / Java).
- **`dual` arm** (diagnostic only, not in the rule): both sides scripted — the rules engine without
  Princess.

Start pairs, two per board, the same for every unit of a board (all inside every unit's training zones,
passive opponent starts excluded, checked against `MegaMekSimEnv` zones at `8d67aeb`):

- Downtown: (8,1) / (8,16) and (13,0) / (5,15) — the Locust reading's first two pairs, so its stored
  records on these pairs are a like-for-like 12th row (*carried over*, re-read here).
- BattleForce 2: (8,1) / (8,16) (the tool default) and (0,0) / (7,16) (first draw of
  `random.Random(20261129)` from the common zones).

Counts per cell: `princess` Java 150 games per pair (300 a cell, seeds 0–149), sim 1,000 per pair
(2,000, seeds 0–999); `dual` Java 75 per pair (150, seeds 0–74), sim 1,000 per pair. Java 8 lanes,
reused JVMs, ports 18000+. Sim 8 workers, compiled pathfinder built from the worktree's sources.

Power: Java 300 / sim 2,000, SE of a gap 2.4 (share near 20 %) to 3.1 points (near 50 %). A gap must
be about 6.5–8 points to reach |z| 2.58; **a cell reading (A) here means "no gap of about 7 points or
more", not "within 5"**. This is the first reading; a cell that lands near the line can be topped up
from the stored records.

## Definitions (fixed before any game is read)

As in the Locust reading: **met** = firing-phase distance ≤ 3 in some round; **met-and-stalled draw** =
`DRAW:round_cap` and met. From the Java records (the sim has no skid roll):

- **pushed off** (per side): the unit's end is `destroyed_other` (Java `removal_condition` ≠ 0, which
  `end_label` misreads as `ammo`) in a game with at least one "running & turning on pavement" piloting
  roll; reported with the share whose last recorded hex is on the board edge, as a check.
- **skid share** of a cell: games with either unit pushed off, % of games.
- **pavement rolls per game** and share of games with at least one; falls per game and prone share of
  rounds per side, sim vs Java.

## Hypothesis and prediction

The row's prediction: the faster units, which run more, are flagged on both boards; the slow units'
Downtown cells within 5 points. Mine, per cell (branch of the rule below / Java skid share):

- Downtown: Jenner (B) / 15–30 %; Trebuchet and Preta (C or B) / 5–15 %; Hunchback (A) / under 5 %;
  UrbanMech (A) / about 0 (3 MP run: a short skid).
- BattleForce 2 (17 paved hexes, not on the direct line between the default starts): every cell (A)
  with a skid share under 5 %, except the Locust and Jenner, (A or C) with 2–8 %.

## Decision rule (fixed before any game is played)

Per cell, `princess` arm, pooled over its two pairs, sim against Java, the Locust reading's rule:

- **(A) Agrees**: WIN, LOSS, DRAW and met-and-stalled shares each within 5 points, none flagged
  (≥ 3 points and |z| ≥ 2.58).
- **(B) Gap**: any of the four differs by ≥ 5 points with |z| ≥ 2.58.
- **(C) Small residual**: flagged (3–5 points, |z| ≥ 2.58), no (B).

BASELINES flag per cell:

- **"sim gap: no skid rule"** — (B) and a Java skid share ≥ 5 %.
- **"sim gap"** (cause not the push-off) — (B) with a skid share under 5 %: a proposed BACKLOG row
  with the panel's lead.
- **"skid caveat"** — (C), or (A) with a skid share ≥ 5 % (Java ends the games differently even if
  the shares happen to agree).
- **no flag** — (A) and a skid share under 5 %.

Urgency of the port per unit: the number of (B) cells and the skid share. The `dual` arm and the
panel (falls, prone rounds, pavement rolls) are reported for the split, not decided on.

## Runs

Workstation, 2026-11-28 07:22–09:05 (local), from the clean worktree
`/home/jhyde/projects/megamek-gym-wt-skidcells` at `8d67aeb` (compiled pathfinder built from its sources
into the session scratchpad, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`, no warning), Java at megamek
`ce1c938d5f` (main checkout, not edited; no source file newer than the compiled classes). Records:
`runs/outcome_parity/skid-cells-8d67aeb/<downtown|bf2>/rl<x>-<y>_opp<x>-<y>/` (gitignored), one
directory per board and start pair, `meta.json` with the commands, Java and sim of both arms in each.

- `princess`: Java 11 cells × 2 pairs × 150 games (3,300; 8 lanes, ports 18000+, 0 errors), sim
  11 × 2 × 1,000 (22,000, 0 errors).
- `dual`: Java 11 × 2 × 75 (1,650, 0 errors), sim 11 × 2 × 1,000.
- One bridge retry over the whole run, replayed. Java ~2–4 min per 150 games.
- The 12th row (Locust Downtown) re-reads the stored records of the Locust entry on the same two start
  pairs (sim `a210803`, whose `megamek_gym/` equals `8d67aeb`'s; Java 300 per pair): *carried over*.
- Analysis scripts (session scratchpad, not in the repo): `skid_cells.py` (the pre-registered shares,
  branch, flag and the skid panel), `skid_panel.py` (per-cell split).

## Results

All figures measured here unless marked *carried over*. Shares in %, gap = sim − Java, ± one SE
(binomial, both samples), z the pooled two-proportion z of `outcome_parity._prop_z`.

### 1. First reading, `princess` arm (the decision; sim 2,000 / Java 300 games a cell)

| cell | WIN sim / Java (gap ± SE, z) | LOSS | DRAW | met-and-stalled | branch | Java pushed off: any (RL / opp) | pavement rolls / game (games with one) | RL falls / game sim / Java | flag |
|---|---|---|---|---|---|---|---|---|---|
| Downtown Trebuchet | 33.9 / 22.3 (+11.6 ± 2.6, +4.0) | 51.2 / 65.0 (−13.8 ± 3.0, −4.5) | 14.9 / 12.7 (+2.2 ± 2.1, +1.0) | 10.3 / 6.0 (+4.3 ± 1.5, +2.4) | **B** | 19.7 (17.3 / 2.3) | 7.8 (100 %) | 0.67 / 1.17 | **sim gap: no skid rule** |
| Downtown Hunchback | 34.1 / 24.7 (+9.4 ± 2.7, +3.2) | 52.9 / 65.3 (−12.4 ± 3.0, −4.0) | 13.0 / 10.0 (+2.9 ± 1.9, +1.4) | 10.0 / 6.3 (+3.6 ± 1.6, +2.0) | **B** | 2.7 (2.7 / 0.0) | 4.3 (99 %) | 0.74 / 1.04 | **sim gap** |
| Downtown Preta | 11.1 / 10.7 (+0.4 ± 1.9, +0.2) | 72.9 / 62.0 (+10.9 ± 3.0, +3.9) | 16.0 / 27.3 (−11.3 ± 2.7, −4.8) | 15.5 / 15.3 (+0.2 ± 2.2, +0.1) | **B** | 27.3 (20.3 / 7.0) | 9.4 (100 %) | 1.20 / 1.73 | **sim gap: no skid rule** |
| Downtown Jenner | 22.4 / 22.3 (+0.0 ± 2.6, +0.0) | 72.7 / 73.7 (−1.0 ± 2.7, −0.4) | 5.0 / 4.0 (+1.0 ± 1.2, +0.7) | 3.4 / 3.7 (−0.3 ± 1.2, −0.2) | A | 15.3 (14.7 / 0.7) | 5.8 (99 %) | 0.93 / 1.35 | **skid caveat** |
| Downtown UrbanMech | 29.7 / 32.7 (−3.0 ± 2.9, −1.0) | 46.4 / 43.0 (+3.4 ± 3.1, +1.1) | 23.9 / 24.3 (−0.4 ± 2.7, −0.2) | 19.6 / 20.3 (−0.7 ± 2.5, −0.3) | A | 0.0 | 0.1 (11 %) | 0.47 / 0.48 | none |
| BattleForce 2 Trebuchet | 47.2 / 43.0 (+4.2 ± 3.1, +1.4) | 49.5 / 53.3 (−3.8 ± 3.1, −1.2) | 3.2 / 3.7 (−0.5 ± 1.2, −0.4) | 0.2 / 0.3 (−0.1 ± 0.4, −0.3) | A | 0.0 | 0.6 (41 %) | 0.52 / 0.60 | none |
| BattleForce 2 Hunchback | 42.1 / 44.3 (−2.2 ± 3.1, −0.7) | 54.8 / 52.3 (+2.5 ± 3.1, +0.8) | 3.0 / 3.3 (−0.3 ± 1.1, −0.3) | 0.9 / 0.7 (+0.2 ± 0.5, +0.3) | A | 0.0 | 0.4 (29 %) | 0.71 / 0.78 | none |
| BattleForce 2 Preta | 35.4 / 30.3 (+5.0 ± 2.9, +1.7) | 63.1 / 68.7 (−5.5 ± 2.9, −1.9) | 1.5 / 1.0 (+0.5 ± 0.6, +0.7) | 0.2 / 0.3 (−0.1 ± 0.4, −0.3) | A | 1.0 (1.0 / 0.0) | 1.0 (42 %) | 0.75 / 0.86 | none |
| BattleForce 2 Jenner | 26.2 / 28.7 (−2.4 ± 2.8, −0.9) | 71.4 / 67.3 (+4.0 ± 2.9, +1.4) | 2.4 / 4.0 (−1.6 ± 1.2, −1.6) | 0.4 / 2.0 (−1.6 ± 0.8, −3.1) | A | 1.0 (0.7 / 0.3) | 0.4 (31 %) | 0.93 / 0.91 | none |
| BattleForce 2 Locust | 13.3 / 15.0 (−1.7 ± 2.2, −0.8) | 85.6 / 81.7 (+3.9 ± 2.4, +1.8) | 1.1 / 3.3 (−2.2 ± 1.1, −3.1) | 0.9 / 3.3 (−2.5 ± 1.1, −3.7) | A | 4.7 (4.7 / 0.0) | 1.8 (66 %) | 1.12 / 1.17 | none |
| BattleForce 2 UrbanMech | 29.1 / 27.0 (+2.1 ± 2.8, +0.8) | 57.6 / 63.0 (−5.4 ± 3.0, −1.8) | 13.3 / 10.0 (+3.3 ± 1.9, +1.6) | 12.3 / 9.0 (+3.3 ± 1.8, +1.6) | A | 0.0 | 0.0 (2 %) | 0.57 / 0.66 | none |
| Downtown Locust *(carried over records, same two pairs; Java 600)* | 11.8 / 18.2 (−6.4 ± 1.7, −4.0) | 83.5 / 70.3 (+13.2 ± 2.0, +7.1) | 4.7 / 11.5 (−6.8 ± 1.4, −6.0) | 4.4 / 9.8 (−5.4 ± 1.3, −5.1) | B | 34.8 (28.8 / 6.8) | 11.9 (100 %) | 1.18 / 1.40 | sim gap: no skid rule (as flagged) |

Checks: every Java `destroyed_other` in these records is in a game with pavement rolls (none
without), the sim never removes a unit, and the last recorded hex is on the board edge in 35–100 % of the
pushes (Trebuchet 7.0 of 19.7, Preta 13.7 of 27.3, Jenner 8.0 of 15.3, Hunchback 2.7 of 2.7) (a skid moves several hexes after the last trace row), as in the Locust reading.

**Downtown carries the gap, BattleForce 2 does not.** Four of six Downtown cells read (B) (Trebuchet,
Hunchback, Preta and the carried-over Locust), the Jenner reads (A) with Java pushing it off the board
in 15 % of games, the UrbanMech (A) with no skid (it rolls pavement in 11 % of games, 0.1 a game: a 3 MP
run). Every BattleForce 2 cell reads (A); pushes there are 0–4.7 % (Locust highest), pavement rolls
0.0–1.8 a game. Two BattleForce 2 stall shares sit at |z| > 3 but under 3 points (Jenner −1.6, Locust
−2.5: Java stalls a little more), below the rule's flag.

Prediction against result: BattleForce 2 as predicted (all A; Locust 4.7 % and Jenner 1.0 % pushes in
the predicted 2–8 % for the Locust, under it for the Jenner). Downtown was wrong in three cells: the
Jenner, predicted (B), reads (A) although its push share (15.3 %) is where predicted; the Trebuchet and
Preta are (B) with push shares 20–27 %, above the predicted 5–15 %; the Hunchback, predicted (A), is (B)
with few pushes. Speed is not the order: the Preta (5 / 8 MP) is pushed more than the Jenner (7 / 11),
the Trebuchet (5 / 8) as much.

### 2. The Hunchback: a (B) without the push-off

Hunchback Downtown, sim / Java (from `skid_panel.py`):

| | sim | Java |
|---|---|---|
| W / L / D without the 8 pushed games | 34.1 / 53.0 / 12.9 | 25.3 / 64.4 / 10.3 (n 292) |
| RL falls / game, prone share of rounds | 0.74, 0.13 | 1.04, 0.22 |
| Princess falls / game | 0.43 | 0.29 |
| firing-phase distance in round 1 | 10.5 | 13.0 |
| mean firing range | 4.39 | 5.76 |
| Princess's hit points lost per contact round (RL's) | 10.4 (13.4) | 8.9 (13.2) |

The scripted Hunchback falls 0.3 times a game more in Java (pavement rolls 4.3 a game, in 99 % of
games) and is prone 9 points more of the time; Princess takes less damage per contact round, and the
fight starts later. With both sides scripted the cell agrees (A, below), so the residual is not the
rules engine without Princess but either her play or the skid falls of the RL side under her fire.
Both point at the skid roll: in Java's Princess path score it enters her success probability
(`SharedUtility.getPSRList` → `Entity.checkSkid`, SharedUtility.java:312; tolerance 0.75), and the
falls are the roll's execution (MovePathHandler.java:2547-2613). The same opening pattern holds for
every Downtown cell read: round-1 range sim / Java Trebuchet 7.4 / 12.8, Preta 6.1 / 12.5, Jenner
4.5 / 7.9 (Princess's round-1 displacement 4.0 / 2.3, 5.9 / 2.8, 5.6 / 4.7): Java's Princess comes
in more slowly on Downtown.

### 3. Both sides scripted (`dual` arm, diagnostic; sim 2,000 / Java 150 a cell)

| cell | WIN gap (z) | LOSS gap (z) | DRAW gap (z) | stall gap (z) | branch | Java pushed off (RL / opp) | pavement rolls / game | RL falls sim / Java |
|---|---|---|---|---|---|---|---|---|
| Downtown Trebuchet | +4.3 (+1.1) | −4.8 (−1.2) | +0.5 (+0.1) | +1.7 (+0.5) | A | 19.3 (14.7 / 5.3) | 14.3 | 0.44 / 1.08 |
| Downtown Hunchback | +3.9 (+1.0) | −0.9 (−0.2) | −3.0 (−0.8) | +2.3 (+0.7) | A | 5.3 (3.3 / 2.0) | 12.8 | 0.56 / 0.98 |
| Downtown Preta | +5.5 (+1.5) | −22.9 (−5.9) | +17.4 (+4.2) | +22.0 (+5.5) | B | 41.3 (29.3 / 12.0) | 13.7 | 0.14 / 1.46 |
| Downtown Jenner | −10.2 (−2.5) | −10.4 (−2.6) | +20.6 (+5.3) | +12.2 (+3.4) | B | 28.7 (16.7 / 12.0) | 14.0 | 0.50 / 1.34 |
| Downtown UrbanMech | −5.3 (−1.4) | −3.6 (−1.0) | +8.9 (+2.1) | +10.4 (+2.7) | B | 0.0 | 1.0 | 0.25 / 0.26 |
| BattleForce 2 Trebuchet | −0.3 (−0.1) | −0.1 (−0.0) | +0.3 (+0.2) | +0.5 (+0.5) | A | 0.0 | 1.1 | 0.50 / 0.55 |
| BattleForce 2 Hunchback | −5.9 (−1.4) | +3.2 (+0.8) | +2.7 (+1.1) | +2.9 (+1.4) | A | 0.0 | 0.8 | 0.71 / 0.77 |
| BattleForce 2 Preta | −13.6 (−3.2) | +11.9 (+2.8) | +1.7 (+1.2) | +0.8 (+0.8) | B | 1.3 (0.7 / 0.7) | 1.7 | 0.31 / 0.45 |
| BattleForce 2 Jenner | +7.8 (+1.8) | −8.1 (−1.9) | +0.3 (+0.2) | −0.3 (−0.3) | A | 0.0 | 0.9 | 0.58 / 0.67 |
| BattleForce 2 Locust | +2.8 (+0.7) | −12.3 (−3.0) | +9.5 (+2.8) | +7.5 (+2.5) | B | 13.3 (6.0 / 7.3) | 4.2 | 0.38 / 0.76 |
| BattleForce 2 UrbanMech | −7.9 (−2.1) | −5.3 (−1.4) | +13.2 (+3.2) | +12.8 (+3.2) | B | 0.0 | 0.1 | 0.40 / 0.43 |
| Downtown Locust *(carried over)* | −13.9 (−5.2) | −18.7 (−6.7) | +32.6 (+10.5) | +29.4 (+9.7) | B | 42.0 (23.7 / 18.3) | 13.7 | 0.22 / 1.03 |

The scripted side runs and turns on the road far more than against Princess (12.8–14.3 pavement rolls a
game on Downtown), so the push shares are higher. Where pushes are large (Preta, Jenner, Locust
Downtown; Locust BattleForce 2) the sim draws 10–33 points more: Java's skid ends the game. Two cells
read (B) with **no skid at all**: the UrbanMech on BattleForce 2 (DRAW +13.2, z +3.2; 0.1 pavement rolls a
game) and on Downtown (stall +10.4, z +2.7), and the Preta on BattleForce 2 (WIN −13.6, z −3.2; 1.3 %
pushes). These are 150 Java games each and not in the decision; on Woodland the same arm read within
3.5 points for every unit (*carried over*, [outcome parity](2026-11-25-outcome-parity.md) §3), so they are
the boards' water / bridge / building rules or noise at this n (proposed row below).

## Conclusion

1. **Downtown is where the skid gap lives.** Trebuchet, Preta and Locust Downtown read (B) with Java
   pushing a unit off the board in 20–35 % of games against Princess; flagged **"sim gap: no skid rule"**.
   The Hunchback reads (B) with 2.7 % pushes but its Java units fall and are prone more and Princess opens
   more slowly — flagged **"sim gap"**, lead the skid roll in her path score and the RL side's skid falls.
   The Jenner's shares agree (A) although Java pushes it off in 15 % of games: **"skid caveat"**. The
   UrbanMech is unaffected (no flag).
2. **BattleForce 2 is not touched at this resolution:** every cell (A), pushes 0–4.7 %, no flag. A
   reading of (A) here bounds gaps at about 7 points, not 5.
3. **Urgency of the port:** five of six Downtown cells (all but the UrbanMech); within them the Preta
   (27 %) and Locust (35 %) first, then the Trebuchet (20 %) and the Jenner (15 %). Not speed-ordered:
   the Preta is pushed more often than the Jenner.
4. **Not separable yet:** how much of each Downtown gap is Princess's play rather than the rule's
   execution; Java's Princess opens 1–6 hexes further back in round 1 on every Downtown cell read.
5. **Found on the way (diagnostic arm, small n):** both-scripted gaps without any skid on the UrbanMech
   (BattleForce 2 DRAW +13, Downtown stall +10) and the Preta on BattleForce 2 (WIN −14).

## Next steps

Added to BACKLOG as `proposed (2026-11-28)`:

1. **Skid rule** (existing row, now sized per cell): the port's payoff is five Downtown cells.
   Held (implementation, user decision 2026-11-27).
2. **Re-read the Downtown cells after the skid port** (extends the Locust row to all six): sim-only
   reruns of both arms against the stored Java records in `runs/outcome_parity/skid-cells-8d67aeb/`
   (minutes). Decides whether the Hunchback's (B) closes with the rule (its lead) and gives Princess's
   own Downtown residual per unit.
3. **Both-scripted residual without a skid on BattleForce 2 / Downtown (UrbanMech, Preta)**: top up the
   `dual` arm for UrbanMech (both boards) and Preta BattleForce 2 to 600 Java games (~15 min of Java,
   stored records reused); if the gap holds at |z| ≥ 3, split it by ending class and hex type (water,
   bridge, building) to name the rule.
