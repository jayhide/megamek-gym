# Downtown stall draws after the skid port: what the units do

> **Bottom line** — *Downtown stall draws after the skid port* · kind `diagnostic` · verdict `confirmed`
> **Q:** After the skid port, which mechanism makes the sim's Trebuchet and Preta Downtown games stall more than Java's?
> **A:** Princess parked in one dead-end pocket carries the whole draw gap (+32 of +29, +17 of +13 points); Java's Princess leaves it through her move-to-contact mode, then unported. Skids and buildings carry 3 points or less.

Date: 2026-11-28 · Status: concluded 2026-11-28 — **the stall is Princess parked in the (9,12) pocket, and Java's Princess leaves it through `MoveToContact` (not ported).** Pocket stalls carry the whole DRAW gap (Trebuchet +32.2 of +29.1, Preta +16.7 of +13.4 points); in Java she is in `MoveToContact` in 47 / 64 % of her decisions there and then stays 0.51 / 0.38 of the time, 0.84 / 1.00 when engaged; the sim's (no `MoveToContact`) stays 0.97 / 0.98. Skids, the building rule and the game-end phase do not carry the draws (each ≤ 3 points)
Git: entry on master; sim measured on branch `skid-rule` at `0923da4` (clean detached worktree); megamek `ce1c938d5f` (main checkout, read-only)

## Question

The [skid rule](2026-11-28-skid-rule.md) port (branch `skid-rule`) leaves Trebuchet and Preta City (Downtown),
scripted RL side vs Princess, with sim − Java DRAW gaps of +29.1 / +13.4 points (met-and-stalled +23.9 /
+16.4), where they were level without the port. Which mechanism makes the sim's games stall? Candidates
named in the assignment, none measured: (1) Java drives a skidding unit into a building, the sim stops it
before; (2) the sim ends the game in the movement phase, Java in the end phase; (3) the sim's Princess takes
different paths on Downtown; (4) the scripted policy around a prone / in-building unit; (5) something else.

## What was seen before this entry (exploratory, stored records only)

A first pass over the stored records (Java `runs/outcome_parity/skid-cells-8d67aeb/downtown/`, the port's sim
re-read in the session scratchpad `skid/reread/downtown/`, the pre-port sim records beside the Java ones)
showed the sim's stalled draws concentrated on one hex: Princess parked at (9,12), a clear dead-end pocket
walled by hardened buildings (exits (10,12), (10,13)), out of line of sight of the RL unit. This entry fixes
the design that sizes that lead and the other candidates before the numbers that will be quoted are
computed.

## Design

All on the two stored start pairs ((8,1) / (8,16) and (13,0) / (5,15)), Trebuchet and Preta, `princess` arm.

- **M1, stored records (no new games)**: classify every game. *Pocket stall* = a cap draw (met or not) in
  which Princess stays on one hex of the pocket {(9,12), (10,12), (10,13)} for ≥ 10 consecutive trace rows.
  Per source (Java / sim pre-port / sim port): share of games, share of Princess's rounds at (9,12) followed
  by a stay, round of first arrival. The DRAW gap is split into pocket-stall and other draws.
- **M2, sim-only instrumented re-run** of the port (branch worktree, same scripted policy and seeds 0–999 per
  pair as the re-read, a wrapper around `Game._select_opponent_move`, no code change): per Princess decision,
  her hex, the hex she picks, and whether any of her candidate paths has expected damage > 0. Java's
  Princess re-ranks her long-range paths (`MoveToContact`, not ported: `docs/sim-status.md`) when none has;
  the sim ranks the same zero-damage list. The games must reproduce the stored records (outcome per seed).
- **M3, the named candidates from the stored records**: (1) the share of Java's prone RL rounds spent on a
  building hex, in stalled draws and overall; (2) Java games in which both units are gone; (4) the RL side's
  prone rounds and falls in the sim's stalled draws against Java's.
- A Java collection only if M1–M3 leave the attribution open.

## Decision rule (fixed before M1–M3 are computed)

- A candidate **attributes** the stall when the games it explains account for ≥ 2/3 of the DRAW gap of both
  cells (sim share of those games − Java share ≥ ⅔ × gap).
- The Princess-path lead (3/5) is read as "MoveToContact" only if ≥ 80 % of her sim decisions while parked
  at the pocket have no candidate with expected damage (Java's trigger), else as "the sim's ranking itself".
- Whatever is not covered by an attributed candidate is reported as unexplained, in points.

Prediction: the pocket stall carries ≥ 2/3 of both gaps; (1) and (2) carry under 3 points each; Princess is
parked with no damaging candidate in ≥ 80 % of the pocket decisions (MoveToContact branch).

## Results

Run 2026-11-28 on a clean detached worktree of `skid-rule` at `0923da4` (sim code of `58d95e8`), compiled
pathfinder built from its sources into the session scratchpad. Scratch scripts (not in the repo):
session scratchpad `stall/` (`m1.py`, `m2.py`, `m3.py`, `leave.py`, `m4.py`). All figures measured here;
the Java and sim-port game records are the stored ones (carried over, re-read here). Shares in % of games
(sim 2,000, Java 300 a cell, both pairs pooled).

### M1: pocket stalls carry the DRAW gap

| cell | class | Java | sim pre-port | sim port | port − Java |
|---|---|---|---|---|---|
| Trebuchet | pocket stall, met | 0.3 | 0.6 | 24.6 | +24.3 |
| | pocket stall, never met | 1.0 | 0.0 | 8.9 | +7.9 |
| | other cap draw | 8.7 | 10.5 | 5.7 | −3.0 |
| | mutual kill | 2.7 | 3.9 | 2.5 | −0.1 |
| | **DRAW** | 12.7 | 14.9 | 41.8 | **+29.1** |
| Preta | pocket stall, met | 6.3 | 0.8 | 23.1 | +16.7 |
| | pocket stall, never met | 8.0 | 0.0 | 8.0 | +0.0 |
| | other cap draw | 12.3 | 15.1 | 9.5 | −2.8 |
| | mutual kill | 0.7 | 0.1 | 0.2 | −0.5 |
| | **DRAW** | 27.3 | 16.0 | 40.7 | **+13.4** |

Pocket stalls: +32.2 of the Trebuchet's +29.1 and +16.7 of the Preta's +13.4; outside them the sim has
*fewer* draws than Java (−3.1 / −3.3). Almost all on the (8,1) / (8,16) pair: there Princess reaches (9,12)
in 88 / 90 % of the sim's games (first arrival round 2–3 in 81 / 86 %) against 10 / 71 % of Java's, and once
there stays the next round with P 0.97 / 0.98 (sim; 26,301 / 24,232 rounds) against 0.78 / 0.82 (Java;
166 / 1,255). Same RL hex, both upright, no line of sight (state at the RL unit's turn): RL at (6,10) Java
stays 0.50 / 0.65, sim 0.97 / 0.98; RL at (7,11) Java — / 0.45, sim 0.96 / 0.97; RL at (2,11) both park
(Java 0.94 / 0.99, sim 0.99 / 1.00). The difference is her decision, not the RL unit's state.

The skid port caused it indirectly: with the skid roll in her success probability her opening changed
(Trebuchet: round 1 to (12,14) in 47 % of games, Java 53 %, as Java's; Preta: (13,13), Java (11,14)), and
from there the sim's ranking goes to (9,12). Before the port her opening differed (seed 0 Trebuchet: (7,10))
and she parked on (4,4) / (9,3) instead (119 + 36 / 201 + 44 of the pre-port stalled games): the same parking, on hexes from which more games still met and decided, so the pre-port
cells looked level (met-and-stalled +4.3 / +0.2).

### M2: her decisions in the pocket (sim)

4,000 sim games (two cells × two pairs × seeds 0–999) re-run with a wrapper on
`Game._select_opponent_move`; outcome and length per seed equal the stored records in 4,000 / 4,000.
At (9,12), (8,1) / (8,16) pair: Trebuchet 26,714 decisions, 51.0 % with no candidate of expected damage
> 0 (all with the RL unit moved; P(stay) 0.99), the rest with the RL unit unmoved (the sim's unmoved-enemy
estimate has no line-of-sight test, so it scores damage; P(stay) 0.95); Preta 24,443, 49.4 % (0.99) / rest
(0.98). The pre-registered threshold (≥ 80 % zero-damage → "MoveToContact" reading) is **not** met; by the
rule as written the reading would be "the sim's ranking itself". The Java collection below decides it
instead: the threshold assumed the sim's zero-damage share would equal Java's trigger, and it does not need
to — Java's trigger share in the pocket is 47–64 %, close to the sim's 49–51 %.

### Java collection: her behaviour in the pocket

`tools/validation/princess_path_states.py` (unchanged; the bridge's `rl.debug.paths` dump), the scripted
policy against the real Princess, City (Downtown), (8,1) / (8,16), 40 games per unit, seeds 0–39, 4 lanes,
ports 28000+, 0 errors; megamek `ce1c938d5f`. 592 Trebuchet / 1,046 Preta decisions; `MoveToContact` in 26 /
39 % of all of them (sim-status had 3–16 % per unit off Downtown). Princess visits (9,12) in 11 / 21 of 40
games.

| unit | at (9,12): behaviour | decisions | P(stay) |
|---|---|---|---|
| Trebuchet | Engaged | 49 | 0.84 |
| | MoveToContact | 43 | 0.51 |
| Preta | Engaged | 50 | 1.00 |
| | MoveToContact | 88 | 0.38 |

Java's `MoveToContact` decisions in the pocket are mostly the ones with no ranked path of expected damage
and the RL unit moved (Trebuchet 32 of 43, Preta 66 of 88) — the class the sim ranks as usual and stays in
(0.99). Engaged, Java stays as the sim does. Arrival: Java's moves *into* (9,12) in rounds 2–3 are Engaged
(Trebuchet 3 of 32 engaged round-2 decisions, Preta 8 of 21; `MoveToContact` in rounds 2–3: 29 / 37
decisions, 2 into the pocket), so part of the Trebuchet's higher arrival rate (sim 50 % at (9,12) after round
2, Java 0 % in the stored games) is in her engaged ranking, not `MoveToContact`; not split further.

### M3: the other candidates

- **(1) Units inside buildings.** Java's RL unit is on a building hex in 64 / 82 % of its prone rounds
  (cap draws: 90 / 93 %), and a unit is on a building hex in 20.0 / 45.3 % of Java's games (sim 1.1 / 3.8 %,
  roofs). That is the "falls more, prone less" signature of the skid entry; it is real but it is not the
  stall: the non-pocket cap draws are 3 points *below* Java's in both cells, so the building rule can carry
  at most ~3 points of DRAW (it may move WIN / LOSS more; not measured).
- **(2) Game end in the end phase.** Games with both units gone: Java 2.7 / 0.7 %, sim 2.5 / 0.2 % → ≤ 0.5
  points.
- **(4) The scripted policy.** Same RL hex and state, Java's Princess leaves and the sim's stays (M1); the
  RL unit's prone rounds in sim stall games are 1.8 / 3.4 a game (Java 11.2 / 15.7, building). Not the cause.
- **Scratch arm (not a port, label: scratch)**: in decisions with no damaging candidate, Princess takes
  her candidate nearest the RL unit (`m4.py`, 4,000 games). DRAW gap +29.1 → +20.9 (Trebuchet), +13.4 → +9.5
  (Preta). A weak proxy by construction: from the pocket her candidates reach only (10,12) / (10,13) and
  (9,12) is often the hex nearest the RL unit behind the building; Java's `MoveToContact` plans a
  long-range path around the block. It shows the direction, not the size.

## Conclusion

Against the decision rule: the pocket stall **attributes** the gap in both cells (≥ ⅔: 111 % / 125 %).
The `MoveToContact` branch's sim threshold was not met (49–51 % vs ≥ 80 %, my prediction wrong); the Java
collection shows the mechanism directly: in the pocket Java's Princess is in `MoveToContact` in about half of
her decisions and leaves from there, and stays like the sim's when engaged. Candidates (1), (2), (4) carry
≤ 3, ≤ 0.5 and 0 points of DRAW. Unexplained: the arrival-rate difference of the Trebuchet's (8,1) / (8,16)
games (engaged ranking from (12,14); not split), and how much of the WIN / LOSS gaps (−7.5 / −21.6,
−7.3 / −6.1) the building rule carries.

**What it changes:** the cheap fixes (end-phase game end, prone / stand-up, the policy) are not it. The
carrier is the existing BACKLOG row "Princess's `MoveToContact` switch and long-range paths" (with the
unmoved-enemy estimate, its trigger) — not a one-line fix. Until it is ported, Trebuchet and Preta Downtown
read as "sim gap: Princess `MoveToContact`" rather than "no skid rule".
