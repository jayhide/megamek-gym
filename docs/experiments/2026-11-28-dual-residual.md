# Both-scripted residual without a skid: UrbanMech BattleForce 2 / Downtown, Preta BattleForce 2

Date: 2026-11-28 · Status: running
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

## Results

## Conclusion

## Next steps
