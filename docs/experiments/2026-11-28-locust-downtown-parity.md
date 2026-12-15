# Locust Downtown: does the sim's Princess play the cell the way Java's does?

> **Bottom line** — *Locust Downtown: does the sim's Princess play it as Java's?* · kind `validation` · verdict `measured`
> **Q:** Does the sim's Princess play the Locust Downtown mirror the way Java's does, by scripted whole-game parity?
> **A:** No, a rules gap first: Java's unported pavement skid pushes a unit off the board in 30-48 % of games; sim losses +14.2 vs Princess, both-scripted draws +32.6. The cell is a sim gap, not a reference.

Date: 2026-11-28 · Status: concluded 2026-11-28 — **(B) gap, and it is the rules engine first: Java's skid rule (running and turning on pavement, unported) ends 30.5 % of the Princess-arm games and 47.5 % of the both-scripted games with a Locust pushed off the board, and leaves Java units prone 2–15× as often. Against Princess the sim reads LOSS +14.2, DRAW −9.3, met-and-stalled draws −6.7 (4.2 vs 10.9: fewer stalls in the sim, not more); both sides scripted, DRAW +32.6. The cell is a sim-fidelity gap, not a usable reference; Princess's own share cannot be separated until the skid rule is in**
Git: megamek-gym entry on master; measured on sim `a210803` (clean worktree, post-herding); megamek `ce1c938d5f` (main checkout, compiled classes newer than every source file, not edited)

## Question

BACKLOG "Locust Downtown stall: is it the sim's Princess?". The retrained Locust Downtown cell
(sim `632bfc5`, [scoreboard retrain](2026-11-25-scoreboard-retrain.md)) scores 25.3 % greedy with
69 % draws (old column 76.4); replays show the units meet, then neither finishes. Princess's
Downtown play for fast units has no Java fixture. On the Locust LCT-1V mirror on Downtown, do whole
games on the sim (post-herding master `a210803`) end the way Java's do under the same scripted
policy, in particular the share of games where the units meet and then stall to a draw?

Context carried over (not measured here): on the Woodland Locust mirror the same instrument reads
sim 10.6 / 1.5 / 87.9 W / D / L against Java 12.0 % wins (1,000 games), gap −1.4, z −1.0
([herding entry](2026-11-26-princess-herding.md) C).

## Instrument and cell

`tools/validation/outcome_parity.py`, `princess` arm (scripted RL side holding 1 / 4 / 7 hexes per
game, ε 0.2; the opponent is the sim's Princess port / Java's Princess; forced withdrawal off on
both; 40-round cap), board `Map Set 6/16x17 City (Downtown)`, Locust vs Locust. No tool change.

The trained cell deploys at random in the north (RL) / south (opponent) strips, the south strip
without the passive starts (11,16) (13,16). The tool takes one start pair per cell, so the cell is
played at four start pairs, each a separate `--out` directory: the tool's default (8,1) / (8,16)
and three pairs drawn from the training zones (`random.Random(20261128)`): (13,0) / (5,15),
(4,1) / (3,16), (11,1) / (10,15). Pooled over the four pairs (equal weight) for the decision;
per pair for heterogeneity only.

- Java: 300 games per pair (1,200), seeds 0–299, reused JVMs (the persistent reset, the protocol
  since megamek `98da86c89a`), 8 lanes, ports 16000+.
- Sim: 1,000 games per pair (4,000), seeds 0–999, 8 workers, compiled pathfinder.

Power: for a share near 20 %, SE of the pooled gap ≈ sqrt(0.16/1200 + 0.16/4000) = 1.3 points;
a 5-point gap is |z| ≈ 3.8.

## Definitions (fixed before any game is read)

From each record's per-round firing-phase distance (`fire_range`) and per-round trace (positions
and hit points at the RL unit's turn, the same moment on both backends since the observation-order
fix):

- **met**: firing-phase distance ≤ 3 in some round (machine-gun range).
- **met-and-stalled draw**: `DRAW:round_cap` and met. **Never-met draw**: `DRAW:round_cap`, not met.
- **contact round**: firing-phase distance ≤ 9 (the medium laser's long range).
- Split panel (per game, Welch z): contact rounds per game; share of rounds with line of sight at
  the RL unit's turn (sim `compute_los` on the trace positions, both backends); hit points lost per
  contact round by each side; the opponent's displacement per round (hex distance between
  consecutive trace positions; the RL side's as the control: same policy); mean firing range.

## Hypothesis and prediction

The row's prediction: the sim is within 5 win points of Java (60 %). The scripted policy does not
dance, so both backends should give few met-and-stalled draws; if there is a gap, the sim's
Princess Locust is harder to pin down (more draws, more opponent displacement per round, less
damage per contact round to her) — 25 %; 15 % a gap the other way or carried by something else.

## Decision rule (fixed before any game is played)

Pooled over the four start pairs, sim against Java:

- **(A) Agrees** — the cell is a usable reference as far as Princess's play goes: WIN, LOSS, DRAW and
  met-and-stalled-draw shares each within 5 points, and none flagged under the parity rule
  (≥ 3 points and |z| ≥ 2.58).
- **(B) Gap** — any of the four shares differs by ≥ 5 points with |z| ≥ 2.58: a sim-fidelity gap.
  Split it with the panel above (which side's quantities differ at |z| ≥ 3), log a proposed
  BACKLOG row with the Java file:line the split points at and its size in games.
- **(C) Small residual** — flagged (3–5 points, |z| ≥ 2.58) but no 5-point gap: reported, the cell
  carries a caveat, the split is shown but no row is required.

What each branch changes: (A) the 25.3 % is a policy / recipe property of the cell (time cost,
the dance), not a sim error, and the cell can stand in BASELINES; (B) the cell is marked as a sim
gap in BASELINES and the fix row is sized before any recipe experiment uses it; (C) between.

## Runs

Workstation, 2026-11-28 06:30–07:17 (local), from the clean worktree `/home/jhyde/projects/megamek-gym-wt-locustdt`
at `a210803` (compiled pathfinder built from its sources into a temp dir; `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`,
no warning), Java at megamek `ce1c938d5f` (main checkout; no source file newer than the compiled
classes). Records: `runs/outcome_parity/locust-downtown-a210803/rl<x>-<y>_opp<x>-<y>/` (gitignored), one
directory per start pair, `meta.json` with the command.

- `princess` arm: Java 4 × 300 games (8 lanes, reused JVMs, 4 bridge retries replayed, 0 errors),
  ~7 min a pair; sim 4 × 1,000 (0 errors), ~25 s a pair.
- **Deviation (added after reading the `princess` arm, not part of the pre-registered rule):** the
  `dual` arm (both sides scripted, no Princess) on the same four pairs, Java 4 × 150 (0 errors), sim
  4 × 1,000, as the split between the rules engine and Princess. Reason: the first reading showed a
  rule the sim lacks deciding a third of Java's games.
- Analysis scripts (session scratchpad, not in the repo): the pre-registered shares and panel, plus
  the exploratory split (removal endings, building hexes, opening round).

## Results

All figures below measured here unless marked *carried over*.

### 1. Pre-registered reading (`princess` arm, pooled over the four pairs; sim 4,000 / Java 1,200)

| share | sim | Java | gap | z |
|---|---|---|---|---|
| WIN | 12.2 | 17.1 | −4.9 | −4.3 |
| LOSS | 83.4 | 69.2 | **+14.2** | +10.8 |
| DRAW | 4.3 | 13.7 | **−9.3** | −11.5 |
| met-and-stalled draw | 4.2 | 10.9 | **−6.7** | −8.8 |
| never-met draw | 0.0 | 1.6 | −1.6 | −8.0 |
| met (distance ≤ 3 in some round) | 100.0 | 76.2 | +23.8 | +31.7 |

Every start pair has the same signs: LOSS +12.6 to +16.2 (z +4.7 to +6.2), DRAW −6.6 to −12.6,
met-and-stalled −5.4 to −9.7, WIN −1.6 to −6.8. **Branch (B)**: LOSS, DRAW and the met-and-stalled
share each differ by ≥ 5 points with |z| ≥ 2.58.

The prediction was wrong twice: the sim is not within 5 points (LOSS +14.2), and where the
scoreboard cell has too many draws, this cell has too *few* in the sim: scripted play against the
sim's Princess stalls less often than against Java's.

### 2. What Java has and the sim does not: units pushed off the board after a skid

Java ends a unit's game as "destroyed_other" (removed, not destroyed: `removal_condition` ≠ 0) in
**366 of 1,200 games for the RL Locust (30.5 %) and 69 (5.8 %) for Princess's**; the sim never does.
Every one of those games had piloting rolls for "running & turning on pavement" (Java rolled 13,177
of them in 1,200 games, 11 a game, in 1,198 games), and the unit's last recorded hex is on the board
edge in 239 / 366 and 54 / 69 (the rest were recorded a hex or more before the edge: a skid moves
several hexes). 132 of the RL removals come in round 1. The mechanism in Java: a failed skid roll
moves the unit `round((distance − 1) / 2)` hexes along its previous facing (MovePathHandler.java:2547-2613)
and `TWGameManager.processSkid` removes it as `REMOVE_PUSHED` (0x0110) when the next hex is off the
board (TWGameManager.java:4183-4190, `BASE_PUSH_OFF_BOARD`). The skid roll itself is `Entity.checkSkid`
(Entity.java:8468) and is read by every path's success probability (`SharedUtility.getPSRList`,
SharedUtility.java:312), so Java's RL legal list (fall tolerance 0.3) and Princess's path choice
(0.75) both see it. The sim has no skid roll anywhere (`docs/sim-status.md` "Skidding"; BACKLOG
"Skid rule", proposed 2026-11-26, unsized until now). Downtown has 90 paved hexes (*carried over* from that row).

`outcome_parity.py`'s `end_label` reads a Java `destroyed_other` as `ammo` (a mapping kept for old
records), so the tool's own report shows these games as `LOSS:ammo` 45.1 % against 23.8 % and
`WIN:ammo` 10.8 % against 4.6 %. The ending-class table of the tool is wrong for this board until the
label is fixed (proposed row below).

What skidding does short of removal, per game or per round, sim / Java:

| | sim | Java |
|---|---|---|
| RL falls / Princess falls per game | 1.17 / 0.24 | 1.40 / 0.49 |
| share of rounds the RL / Princess unit is prone | 0.16 / 0.04 | 0.39 / 0.14 |
| share of rounds the RL unit is on a building hex | 0.20 | 0.43 |

Without the games ended by a removal (a selected subset: the RL unit that skids off is the one that
ran and turned on the road) Java reads 19.1 / 61.2 / 19.6 W / L / D (n 774), still 7 points of wins
and 15 of draws over the sim.

### 3. Both sides scripted (`dual` arm; sim 4,000 / Java 600): the rules engine alone

| share | sim | Java | gap | z |
|---|---|---|---|---|
| WIN | 22.6 | 38.2 | −15.5 | −8.2 |
| LOSS | 25.6 | 42.7 | −17.1 | −8.7 |
| DRAW | 51.8 | 19.2 | **+32.6** | +14.9 |
| met-and-stalled draw | 43.7 | 13.3 | +30.4 | +14.2 |

Java removes the RL Locust in 26.0 % and the scripted opponent in 21.5 % of these games (47.5 % in
all; 7,715 pavement rolls, 12.9 a game); units are prone in 36 / 30 % of rounds against 2 / 2 % in
the sim, fall 0.96 / 1.01 times a game against 0.23 / 0.17, and Java games last 15.2 rounds against
30.8. Without Princess in the game, the sim's Downtown is a different game: the scripted pair runs
freely along the road and half the games go to the cap.

Context *carried over*: on Woodland, a board without roads, the same arm read within 3.5 points for
every unit once the then-known errors were switched off ([outcome parity](2026-11-25-outcome-parity.md) §3),
and the Woodland Locust `princess` cell is within 1.4 points on post-herding sims
([herding](2026-11-26-princess-herding.md) C).

### 4. Contact, once the units meet (`princess` arm, per game, Welch z)

| | sim | Java | z |
|---|---|---|---|
| firing-phase distance, round 1 (share ≤ 3) | 4.29 (43 %) | 9.68 (0 %) | — |
| Princess's hexes from her start after one round (RL's) | 5.65 (6.23) | 3.58 (5.86) | — |
| first round at distance ≤ 3 | 1.93 | 4.47 | −18.3 |
| mean firing range | 2.59 | 4.70 | −29.1 |
| line of sight at the RL unit's turn | 0.74 | 0.36 | +44.8 |
| RL hit points lost per contact round (≤ 9 hexes) | 4.84 | 2.67 | +25.7 |
| Princess's hit points lost per contact round | 1.97 | 1.62 | +6.0 |
| Princess's displacement per round (RL's, same policy) | 2.64 (3.06) | 2.30 (2.77) | +6.5 |

Who closes: the RL side's opening is the same on both (≈ 6 hexes in round 1); **Princess's is not**:
she comes 5.65 hexes in the sim and 3.58 in Java, so the sim meets in round 1 in 43 % of games and
Java never does. Once in contact the sim fights at 2.6 hexes with line of sight three rounds in four,
Java at 4.7 with line of sight one round in three, and the RL unit loses hit points 1.8× as fast in
the sim. These are consistent with Java's Princess reading the skid roll in her path success
probability (run-and-turn paths on the road scored down at 0.75; *carried over*: the 9 BattleForce 2 fixture
decisions of the candidate-path entry) and with prone, skidded units in Java, but this reading cannot
separate Princess's play from the rule: both arms carry the skid gap, and in the `dual` arm it flips
the draw sign. No to-hit numbers were collected (the records do not carry them); the cheapest
reading that would name Princess's share is the same pair of arms after the skid port.

## Conclusion

1. **(B): the Locust Downtown cell is a sim-fidelity gap, not a usable reference.** Scripted play
   against Princess: sim LOSS +14.2, DRAW −9.3, met-and-stalled draws −6.7 points against Java,
   consistent over four start pairs.
2. **The dominant missing rule is the skid roll on pavement**, already a BACKLOG row, now sized:
   on this cell it ends 30.5 % of Java games against Princess (5.8 % more for her) and 47.5 % of the
   both-scripted games by a push off the board, and roughly doubles prone rounds. It is a rule for
   the RL unit as much as for Princess, and it is in Java's legal-move success probability as well.
3. **Not answered, and not answerable before the port:** whether the sim's Princess plays Downtown
   like Java's. The signs point that way (she closes 2 hexes further in round 1, fights 2 hexes
   closer, and the scripted side takes damage 1.8× as fast), but the rule gap is in every one of those
   numbers.
4. **For the trained cell (25.3 %, 69 % draws):** the scripted reading does not support "the sim's
   Princess is harder to finish": scripted play against her stalls *less* than against Java's. The
   trained stall is a property of a Downtown with no skid rule (both scripted Locusts in the sim draw
   52 % of games), so the cell is read as a sim gap until the rule is in.
5. Also exposed: the tool's ending labels misread Java's `REMOVE_PUSHED` as an ammo explosion, so
   every outcome-parity ending table on a board with paved roads (BattleForce 2, Downtown) is wrong
   in that class. The readings quoted so far were on Woodland, which has no road.

## Next steps

Added to BACKLOG as `proposed (2026-11-28)`:

1. **Skid rule port** (existing row "Skid rule", now sized here): success probability in the RL
   list and Princess's paths, execution (skid distance, fall, push off the board, buildings catching
   the unit). Then rerun this cell sim-only against the stored Java records (minutes): the
   `dual` arm says whether the rules engine closes, `princess` minus `dual` says what is Princess's.
   Held under the 2026-11-27 user decision (implementation).
2. **Which other cells the skid gap touches**: the same two arms, Java only needed once per cell, on
   BattleForce 2 (17 paved hexes) and Downtown for the other five units (about 7 min of Java per
   300 games; 10 cells ≈ 1.5 h workstation). Sizes the flag BASELINES should carry per cell.
3. **outcome_parity ending label for a push off the board**: keep Java's `removal_condition` in the
   record and label 0x0110 `pushed` instead of folding `destroyed_other` into `ammo`. Small tool fix.
