# Princess-arm heat gap, decomposed: movement vs weapon heat, sim vs Java

> **Bottom line** — *Princess-arm heat gap, decomposed* · kind `diagnostic` · verdict `measured`
> **Q:** What does the sim's Princess do differently from Java's, splitting each side's heat gap into movement and weapon heat?
> **A:** Movement, through her tie-break: equal weapon heat, but she stands 22 vs 10 % and jumps 1.5 vs 15.5 %; the sim took the first of about 20 tied moves where Java takes the most hexes moved. Led to the tie-break port.

Date: 2026-11-25 · Status: concluded
Git: megamek-gym `ebeb31a` (clean worktree), megamek `d395ccd52c` + scratch heat-phase logging
(own worktree, branch `scratch/pheat`, uncommitted to megamek master)

## Question

The Jenner whole-game comparison (`2026-11-25-jenner-heat-whole-games.md`) matched sim and Java
heat bin for bin with both Jenners scripted (dual arm), but not against the real Princess
(princess arm): the scripted RL Jenner starts 45.1 % of rounds at heat ≥ 6 in the sim against
35.8 % in Java, while Princess's own Jenner is the hotter one in Java (heat ≥ 10 9.9 / 4.7 %,
shutdowns 7.5 / 1.0 per 100 games). What does the sim's Princess do differently from Java's
real Princess, per round — how she moves (mode, MP, hexes, range and facing at the end) and what
she fires (weapons, heat) — and is the difference a rule the sim ports wrongly, a setting of the
real Princess the port lacks, or the Java harness?

Deliverable: the decomposition (movement heat vs weapon heat, per side, per backend), the first
same-state disagreement if one can be constructed, its Java source reference, and a size. No fix.

## Setup

- Instrument: the Jenner entry's scratch runner, extended (session scratchpad `pheat/`):
  `tools/validation/outcome_parity.py` from a clean megamek-gym worktree at `ebeb31a`, Jenner
  mirror, Woodland, fixed starts (8,1) / (8,16), 40 rounds, scripted RL policy (stand-off 1 / 4 / 7
  per game, ε = 0.2), the opponent Princess (forced withdrawal off on both backends), both sides'
  fire chosen by Princess's fire control.
- New per-round records, both sides:
  - Java: a scratch hook at the top of `HeatResolver.resolveHeat()` logs per entity the heat
    before the phase, `heatBuildup` (movement + weapon heat accumulated this round), the heat of
    the weapons with `isUsedThisRound()`, their count, `entity.moved`, `mpUsed`,
    `delta_distance`, hex, facing and torso facing, written into the roll log
    (`heat_breakdown`). Movement heat = buildup − weapon heat.
  - Sim: the round log's `post_movement` snapshot (movement type, MP used, hexes moved, hex,
    facing) and each side's firing result (`heat_generated`, weapons fired), plus heat before
    the heat phase.
- Java 400 games (4 lanes, ports 20000+), sim 2,000 games (seeds 0–1999). Both measured fresh.

Metrics per unit-round played through its heat phase (rounds ending in a kill excluded on both
backends): mean movement heat M, mean weapon heat W, G = M + W; shares of the movement modes
(stand / walk / run / jump), mean hexes moved, mean weapons fired; range at firing. Standard
errors clustered by game.

## Hypothesis and prediction

The dual arm matched, so the RL side's own rules and fire control are right; what Princess does
decides the RL gap. Guess: Java's Princess jumps more (the Jenner jumps 5; jump heat 5 against
run heat 2, +1 TMM against the RL side), which would make her hotter in Java through movement
heat, and a harder target, so the RL side's fire control fires less in Java (weapon heat).

Predicted:
- RL side: the sim−Java gap in G is mostly weapon heat (|ΔW| ≥ 2 |ΔM|), sim higher.
- Princess side: Java's G is higher; the larger part is movement heat, with Java's jump share at
  least 10 points above the sim's.

## Decision rule (committed before any result)

Per side, a component (M or W) **carries** that side's gap when its sim−Java difference has the
sign of ΔG, |z| ≥ 3 and makes up ≥ 50 % of ΔG.

- **Movement carries the Princess side** → compare her mode / MP / hex distributions by range bin
  and look for the first state where the sim's path ranker and the real Princess pick different
  modes (Java's `[rl-princess-debug]` line and the trace against `princess.score_move` on the same
  state); cite the Java source of the difference.
- **Weapon heat carries the Princess side** → recompute the port's fire plan
  (`firing.best_firing_plan`) on Java's firing-phase states from the real Princess's turns and
  compare with what she fired; a disagreement on the same state is a fire-control difference
  between the real Princess and the port (or the fire proxy it was validated against); cite it.
- **Weapon heat carries the RL side** with no RL-side rule difference (the dual arm matched) → the
  RL gap is attributed to what Princess presents (range, her movement / TMM, facing); report the
  conditional reading (RL weapon heat by range bin and by Princess's movement mode).
- **Neither component carries a side** (both below 50 %, or |z| < 3) → report the split as is,
  inconclusive for that side; no further arm.

Stop at the first reading that splits both sides and names the largest cause with a reproduction
or a source reference. Second-order causes are listed, not chased.

## Results

All measured here; nothing carried over from the Jenner entry's records. Java: 400 games at
megamek `d395ccd52c` + the scratch hook (4 lanes, ports 20000–20003, 0 errors, 1 retry); sim:
2,000 games at megamek-gym `ebeb31a`, 0 errors. Same-state check: 60 more Java games (ports
20100+), 290 Princess decisions. ± is one game-clustered standard error. Scratch: session
scratchpad `pheat/` (`run_pheat.py`, `analyze_pheat.py`, `same_state.py`,
`same_state_summary.py`, records `{sim,java}_princess.jsonl`, `tb/`, `same_state.jsonl`).
The Java records reproduce the Jenner entry's readings (RL start heat ≥ 6: 34.5 % here vs 35.8 %
there; sim 42.1 vs 45.1 after the sim changes since `db2516f`).

### Decomposition, per unit-round (game's last round excluded)

| | RL sim | RL Java | gap (z) | Princess sim | Princess Java | gap (z) |
|---|---|---|---|---|---|---|
| G = M + W | 8.65 | 8.27 | +0.38 (+1.6) | 8.53 | 8.44 | +0.08 (+0.3) |
| M movement heat | 2.12 | 1.83 | **+0.29 (+5.8)** | 1.48 | 2.09 | **−0.62 (−7.5)** |
| W weapon heat | 6.53 | 6.44 | +0.09 (+0.5) | 7.05 | 6.35 | +0.70 (+3.0) |
| stand / walk / run / jump (%) | 18 / 18 / 42 / 22 | 20 / 22 / 42 / 16 | jump +5.5 (+5.7) | **22** / 19 / 58 / **1.5** | **10** / 14 / 61 / **15.5** | stand +12.2 (+5.6), jump −14.0 (−14.5) |
| hexes moved | 3.68 | 3.68 | 0.00 | 3.33 | 3.99 | −0.65 (−4.4) |
| start heat ≥ 6 / ≥ 10 (%) | 42.1 / 8.4 | 34.5 / 3.4 | +7.7 / +4.9 | 38.4 / 5.4 | 42.3 / 8.3 | −4.0 / −2.9 |

Range at firing 2.91 sim / 3.32 Java (−0.40, z −3.0). Dissipation is the same on both backends
(next-round heat − (heat + G) = −10 in 92–95 % of hot rounds, −5 with an engine hit).

- **Princess side:** her heat generated per round is the same (ΔG +0.08), but its make-up is not:
  the sim's Princess stands still in 22 % of rounds against 10 % and almost never jumps (1.5 %
  against 15.5 %), so she makes 0.62 less movement heat and 0.70 more weapon heat (a standing
  shooter hits more often). Java's hotter tail (≥ 10, shutdowns) comes from the lumpier movement
  heat (jump 5).
- **RL side:** the gap is movement heat (76 % of ΔG): the scripted Jenner jumps more in the sim
  (22 vs 16 %; round 1 alone 13.2 % vs 0.8 %, where a jump plus an alpha strike starts round 2
  at heat 10: 13.7 % of sim games vs 0.3 %). Weapon heat matches (6.53 / 6.44). Its own rules
  and policy are identical on both backends (the dual arm matched), so the extra jumps come
  from where Princess stands. Games with a round-1 RL jump are a third of the ≥ 10 gap (+4.9 →
  +3.4 without them); the ≥ 6 gap is outside them.

### The first same-state disagreement: Princess's tie-break between equally ranked paths

On 290 Princess decisions rebuilt from Java games, the sim's path ranker scores a median of
**20 moves exactly equal to its best** (more than one tied move in 93 % of decisions, more than
one tied hex in 86 %), and Java's actual (hex, facing) is in that tied set 74 % of the time.
Which tied move each side takes differs:

- Java: `PathRanker.rankPaths` collects the ranked paths in `new TreeSet<>(Collections.reverseOrder())`
  (`PathRanker.java:124`), `getBestPath` takes `first()` (`:286`), and `RankedPath.compareTo`
  (`RankedPath.java:88–108`) orders equal ranks by **hexes moved, then expected damage, then
  `hashCode()`** — among equals, the path that moves most hexes, and otherwise an arbitrary one.
- Sim: `princess.select_move` keeps the first move with a strictly greater score
  (`megamek_gym/sim/princess.py:405–431`), i.e. the first tied move in enumeration order — the
  stand-still move is index 0.

Where the sim stood (32 decisions) Java ran in 28 and its move was tied with the stand in 23;
of Java's 37 jumps, 28 were in the sim's tied set, and the sim took a run (20), walk (9) or
stand (1) instead. In round 1 the sim's Princess runs to the same hex in 100 % of games, Java's
walks 26 / runs 49 / jumps 25 %.

**Reproduction / size** (sim, scratch patch in the runner only: equal scores → most
`hexes_moved`, then enumeration order; 2,000 games, `tb/`): Princess stands 8.7 % (Java 9.8),
her movement-heat gap −0.62 → −0.12 (z −1.4), weapon-heat gap +0.70 → +0.32 (z +1.4), start heat
≥ 10 5.4 → 7.3 % (Java 8.3), ≥ 14 1.3 → 2.2 % (Java 2.1). Her jump share rises only to 5.2 %
(Java 15.5) and runs overshoot (80 vs 61 %): the hash-random last key and the 26 % of
decisions where Java's choice is outside the sim's tied set are not reproduced. The RL side is
unchanged by the patch (M gap +0.25, start ≥ 10 8.2 vs 3.4 %).

### Not chased (second-order)

- 26 % of Java's choices are outside the sim's tied set, with a sim score 5–10 below the sim's
  best (quartiles 5 / 6 / 10): the two rankers score the same path differently. One visible
  term: Java's friendly heat-map hot spot as herding anchor (`PathRanker.rankPaths` →
  `Princess.getFriendlyHotSpot`, `HeatMap.getHotSpot`; herding non-zero in 37 % of Java's
  decisions), where the sim passes `friends_coords=None` in 1v1 (`game_movement`). It does not
  account for the out-of-tie cases alone (42 of 76 have no herding). Round 1's logged Java
  utility (13.04) against the sim's score of the same path (7.21) points at the bravery term
  (Java `myPhysical=7.00` at range 1).
- Java's last tie key is `hashCode()`: Java's Princess is not deterministic among equals, the
  sim's is. This is likely the source of the RL side's round-1 jump gap (the sim's Princess
  always ends round 1 on the same hex).
- The RL side's remaining movement gap after the tie-break patch (+0.25).

## Conclusion

**Decision rule:** RL side — movement heat carries the gap (+0.29 of +0.38, z +5.8; the rule's
RL branch was written for weapon heat, which does not carry: +0.09, z +0.5). Princess side —
**neither component carries ΔG** in the rule's sense, because her mean heat generated is the same
on both backends (+0.08): movement heat (−0.62, z −7.5) and weapon heat (+0.70, z +3.0) offset.
The rule's mean-based test did not anticipate a gap in the distribution (Java's tail) with equal
means; the same-state check then found the cause directly. The prediction was right on the
mechanism's direction (Java's Princess jumps far more, her heat is movement heat) and wrong on
the RL side (its gap is movement heat, not weapon heat).

**Largest cause: Princess's tie-break among equally ranked paths** — a rule of the real Princess
the sim does not port (not a harness setting, not a heat rule). The sim's ranker ties ~20 moves
per decision and takes the first in enumeration order (often standing still); Java takes the one
that moves most hexes, then an arbitrary one. Patching the tie-break closes Princess's own heat
gap and her stand share; the jump share and the RL side's gap need the arbitrary last key and
the out-of-tie scoring differences.

Consequence beyond heat: against the sim's Princess the RL unit faces a target that stands
still in 22 % of rounds (TMM 0) where Java's stands in 10 %, in every unit's training. The
tie-break and the tie sizes are unit-independent; no other unit was measured.
