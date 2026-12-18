# T-887 / T-084: 400 more Java games for the three unresolved dual groups; Desert Mountain 2 cells for the gate

> **Bottom line** — *Dual-group Java top-up and Desert Mountain 2 parity cells* · kind `validation` · verdict `pending`
> **Q:** Are the three dual groups 5-6 points off at z 2.2-2.5 (T-887) real gaps or Java's sample, and does the sim play the scoreboard board's mirrors as Java does?
> **A:** Pending.

Date: 2026-12-17 · Status: running
Git: megamek-gym `t887-java-games` (from master `b3944710`); megamek `6463b6e96d` (read-only, no compile)

## Why

The [parity gate on the auto-wake-off reference](2026-12-17-parity-nowake-gate.md) left three dual-arm groups
unresolved at 5,000 sim games a start pair: dual Trebuchet Downtown (LOSS +5.4, z 2.2; all in (13,0)), dual UrbanMech
Woodland (DRAW -6.3, z -2.4), dual Locust BattleForce 2 (WIN +6.3, z 2.5). Each gap's SE is Java's alone (200-400
games). T-084: the gate has no cell on Desert Mountain 2, the board the scoreboard trains on.

## What is collected, and why it is comparable

- `tools/validation/parity_recollect.py` (the driver of both stored references) with one change: a plan cell may name
  `seed_base`, so a top-up set plays policy seeds past the stored ones (`cell_seeds`). `JavaLane`, the scripted
  policy and the record format are unchanged since the stored set's driver `021c382` (`git diff 021c382 HEAD` of
  `outcome_parity.py` touches the sim side only: the dual arm's snapshot point and T-012's destroyed-unit view).
- Same megamek `6463b6e96d` (the driver refuses another HEAD: `--expect-megamek`), the bridge's autoWakePilot off,
  forced withdrawal off, Total Warfare checked per game in the JVM log (`jvm_check`), same cells (board, start pairs,
  round cap 40, epsilon 0.2, engage policy) copied from `parity_reference.json`. Java dice are unseeded in this harness,
  so new policy seeds give new games, as the stored seeds did.
- T-887 set `runs/outcome_parity/javaref-6463b6e96d-nowake-t887/`: dual Trebuchet Downtown and dual Locust BF2 seeds
  200-399 a start pair (2 x 200), dual UrbanMech Woodland seeds 400-799: 1,200 games, equal weights per pair kept.
- T-084 set `runs/outcome_parity/javaref-6463b6e96d-nowake-desert/`: the six mirrors against Princess on
  `Map Set 3/16x17 Desert Mountain 2` from (8,1) / (8,16), 400 games a cell (the gate's 1-start group count), first
  200 a cell for all six, then the rest; stop at about 5 h of total wall time.
- Both enter the reference through `parity_sources.json` + `reference build` only; `parity_accepted.json` is not
  re-recorded here.

## Decision rule (written before any new game was read)

**T-887**, per group: the gap of the pooled Java sample (stored + new, 400 a pair / 800 for UrbanMech) against fresh
5,000-a-pair sim samples on this tree (seeds 100,000-104,999, `big_sample.py`), start pairs pooled with equal weights.
- **Real**: |z| >= 2.58 and |gap| >= 3 (the gate's rule); localised by start pair, ending class, round and side, one T-
  line with the cheapest next step; no sim change.
- **Noise**: |z| < 2.0 or |gap| < 3.
- **Unresolved**: in between, reported with its bound.

**T-084**, per new group: the gate's rule at its own sim count (800 games a cell); any quantity at |z| >= 2 is replayed
at 5,000 sim games and judged as above. Panel rows: flags at |z| >= 3.29 read as in the nowake entry.

## Predictions

1. If the stored gaps were Java's sample, the added games centre on the sim and the pooled gap halves: z about 1.1-1.6.
   If real, the gap holds and z rises to about 3.2-3.5. Prior: T-802 turned out a count artefact (no part-cause), and
   the Princess arm sits at chance; so **at most one real**, most likely none: dual UrbanMech Woodland and dual Locust
   BF2 resolve as noise; dual Trebuchet Downtown (13,0) the likeliest to stay (unresolved or real), its skid-off share
   moving toward Java's Princess-arm 14 %.
2. Desert Mountain 2: Princess's ranking is exact there on stored decisions, no water / bridge / buildings: all six
   groups unflagged, at most one quantity at |z| >= 2.

## Results: T-887 (measured)

**Collection** (`javaref-6463b6e96d-nowake-t887/`, 21:05-21:55, 4 JVMs, 1,437 games/h): 1,200 / 1,200 games, 0 failed,
0 JVM-check bad. Checks (read-only, before use): every cell exactly its planned seeds (200-399, UrbanMech 400-799), every
record `backend` java, `java_auto_wake_pilot` false, `tw_game_start` 1 and `princess_joined` 0 (dual), no error record,
`reported_outcome` = `outcome` in all 1,200; capped games all in round 40; every `meta.json` run megamek `6463b6e96d`,
driver `caf2131`, auto-wake and forced withdrawal off.

**Sim samples** (5,000 games a start pair, seeds 100,000-104,999, `big_sample.py`): run on `caf2131` (= master
`b3944710`) and again on master `b2672a52` after T-079's RL fire gate merged mid-run: **all 25,000 games identical** on
the two trees (same seeds, same records), so every number below holds for current master. Dirs
`runs/outcome_parity/t887-sim-caf2131/`, `t887-sim-b2672a5/`.

**Per group** (reference built from the sources with the top-up, Desert left out; start pairs pooled with equal
weights; Java now 400 a pair, 800 for UrbanMech; SE is Java's almost alone):

| group | stored reading (200-400 Java) | Java pooled | verdict |
|---|---|---|---|
| dual Trebuchet Downtown | LOSS +5.9 (z 2.41), WIN -4.6 | WIN -1.9 (z -1.1), LOSS +1.2 (z 0.6), DRAW +0.7 | **noise** |
| dual UrbanMech Woodland | DRAW -6.1 (z -2.35), LOSS +5.0 | LOSS **+5.3 (SE 1.6, z 3.20)**, DRAW -4.7 (z -2.49), CAP -4.8 (z -2.52), WIN -0.5 | **real** (2.58-3.5 band) |
| dual Locust BF2 | WIN +6.3 (z 2.51), LOSS -5.6 | WIN **+7.3 (SE 1.8, z 4.05)**, LOSS **-6.3 (z -3.44)**, DRAW -1.0 | **real** (beyond the family-wise 3.5) |

Per start pair, WIN / LOSS / DRAW, sim (5,000) / Java stored seeds / Java new seeds:

| cell | WIN | LOSS | DRAW |
|---|---|---|---|
| dual Trebuchet Downtown (8,1) | 35.8 / 35.0 / 34.5 | 37.8 / 34.5 / 42.0 | 26.3 / 30.5 / 23.5 |
| dual Trebuchet Downtown (13,0) | 30.9 / 41.0 / 30.5 | 46.5 / 38.0 / 49.5 | 22.6 / 21.0 / 20.0 |
| dual UrbanMech Woodland (8,1) | 27.8 / 26.8 / 30.0 | 29.3 / 24.2 / 23.8 | 42.9 / 49.0 / 46.2 |
| dual Locust BF2 (8,1) | 44.2 / 38.5 / 39.0 | 45.2 / 46.5 / 49.0 | 10.7 / 15.0 / 12.0 |
| dual Locust BF2 (0,0) | 48.9 / 42.0 / 37.5 | 40.2 / 50.0 / 50.5 | 10.9 / 8.0 / 12.0 |

The two real ones replicate on the new seeds alone (UrbanMech LOSS +5.5, z 2.5 on 400 new games; Locust WIN +8.3,
z about 3.4 on 2 x 200), the Trebuchet one does not: its (13,0) cell's new 200 games sit on the sim (WIN 30.5 vs 30.9),
so the stored 41.0 was Java's sample. Its RL round-1/2 skid-off share at (13,0): sim 14.3 %, Java dual 9.2 % of 400
(8.0 stored, 10.5 new), Java Princess arm 15.0 % of 200 (same start and first-move policy): the two Java arms differ
at z about 2.1, the sim sits on the Princess arm's; not followed.

**Localisation of the two real gaps** (`analysis/cells.py`, `sides.py`, `trajectory.py`; the records hold per-round hp,
heat, position of both sides):

- *Dual UrbanMech Woodland*: the RL side only. Its hp lost by round r among games still running: slightly less than Java
  to round 11 (round 3: 2.9 vs 3.8, z -3.0), then more from round 15 (+2.2, z 2.3) to round 20-30 (+4.6 to +5.3, z 4.3-4.8);
  RL dmg taken 46.8 vs 43.5 (z 3.3), RL lost by centre torso 16.2 vs 11.2 % (rounds 10-19: 9.4 vs 5.4 %). The opponent
  side agrees throughout (dmg 45.0 vs 44.3, z 0.6; hp lost within 1 point every round). Falls, prone rounds, pilot hits,
  initiative (opponent moved first in 50.1 vs 49.7 % of rounds) alike.
- *Dual Locust BF2*: the RL side again, other sign, mostly (0,0): its hp lost is lower from round 3 (2.2 vs 2.8, z -3.0)
  to round 30 (29.8 vs 35.3), first hit later (round 5.25 vs 4.65, z 3.8), RL dmg taken 33.1 vs 37.8 (z -4.3), lost by
  centre torso 15.5 vs 22.5 %; the opponent takes a little more late (+2 to +4 from round 20). (8,1): same direction,
  smaller (RL dmg -2.9, z -2.5).
- **Which side, sim only** (`swap2.py`, 5,000 games each with the start hexes swapped; the scripted opponent takes the
  RL unit's start; run on both trees: Locust identical, UrbanMech 3 of 5,000 games differ, every share below the same): the difference follows the **RL code path**, not the start hex. UrbanMech Woodland: RL north 29.7 %
  out / scripted south 28.3; swapped, RL south 32.3 / scripted north 26.6 (the scripted north unit matches Java's north
  unit: 26.6 vs 24.4 out, CT 11.7 vs 11.2, dmg 43.1 vs 43.5): the RL path loses 3.5 points more than the scripted path
  on either start (about 5 SE). Locust BF2 (0,0): RL corner 40.7 / scripted south 49.4; swapped, RL south 42.2 /
  scripted corner 47.2: the RL path loses about 7 points *less*. In a mirror where both sides follow the same scripted
  policy with the same fire control, a side term of that size is an asymmetry between the sim's RL path and its scripted
  dual opponent (`outcome_parity._play_sim_game` dual block: `_select_opponent_move`, `opponent_move_source "legal"`,
  `opponent_aims False`, physicals off), or Java's two RL clients are not symmetric either (not measurable from these
  records: Java has no swapped cell). Not the move list (both `enumerate_moves`, `game.py:721`, `game_movement.py:2414`),
  not the fire plan (both `_fire_plan`, the RL gated by `_rl_can_see`), not T-079 (no game changes).
  The dual-arm cells of the gate show no general RL-side damage excess (mean z of RL dmg taken +0.01 over 27 cells), so
  the term is matchup-dependent, sign included. New T-1000 (UrbanMech), T-1001 (Locust).
- On the way, every cell of both arms: **the sim's destroyed RL unit ends with heat > 0 far more often than Java's**
  (sim 24-87 % of the RL's destructions, Java 2-59 %; e.g. Princess Preta BF2 (0,0) 77.2 vs 8.7 %), while the opponent
  side has no direction (sim above Java in 33 of 59 cells; the RL side in all 59). Outcome-neutral (a panel row, `heat max`), and the RL-side only, as the two gaps above. New
  T-1002.

**Ejected pilots (T-960) in the parity collector.** A destroyed mek whose pilot ejects leaves `Pilot Unnamed` at
(-1, -1) in the unit list; `JavaLane.play` takes it as the opponent for the round row of the next decision (hp 0,
heat 0, ammo 0) and plays on, and scores the game from the terminal observation's `final_units`, where the mek is
present with its removal condition: so such a game is scored as Java scores it (`end` `ammo`: an ammunition explosion's
auto-eject, WIN; `reported_outcome` = `outcome` in all). Effect on the record: one extra round row with the pilot and the
`rounds` count of Java's extra round. Counted (`analysis/eject_scan.py`: a (-1, -1) unit in a round row before the
final one): **10 of the 13,200 stored games**, all Princess arm, all the opponent's mek, all WIN (Trebuchet BF2 (0,0) s139,
UrbanMech BF2 (0,0) s102, Hunchback BF2 (8,1) s61, Jenner BF2 (8,1) s16, Trebuchet Downtown (13,0) s84 and (8,1) s45, Locust
Downtown (8,1) s19, Jenner Woodland s172, Jenner Woodland park6-5 s363 and s387); **0 of the 1,200 top-up games**.

Results: T-084 (Desert Mountain 2) pending.
