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

## Results

Pending.
