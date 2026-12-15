# Princess's candidate paths: Java's own enumeration, not the RL move list

> **Bottom line** — *Princess's candidate paths: Java's own enumeration, ported* · kind `sim-port` · verdict `ported`
> **Q:** How much of Princess's run and hexes-moved overshoot comes from her candidate set, and can it be ported exactly?
> **A:** Little of it: 6 % of the Preta hexes gap, 40 % of the Jenner run-share gap. Ported, her lists equal Java's on open boards (579 of 584 decisions); Jenner run share 80.2 to 75.7 % (Java 61.2).

Date: 2026-11-26 · Status: concluded 2026-11-26 — **ported and pinned on open boards; not the cause of the overshoot.** Her candidate set (enumeration + `validatePaths`) explains 5–10 % of the same-state hexes-moved gap and 40 % of the Jenner's run share; whole games move by a quarter of the Jenner run-share gap and a sixth of the Preta hexes gap. With identical candidates the rest is her score: the herding anchor closes the moved-enemy gap entirely, the unmoved-enemy estimate and `MoveToContact` (not ported) hold the rest.
Git: megamek-gym branch `princess-candidates` `72bbcb2` (base `c16c798`; whole games and timing at `e8cbd8d`, the head but for one test's seed range), review fixes `b869ead`..`a74034b`, **merged to master `8a7b629` (2026-11-26, not deployed)**; megamek `f7057d5b41` (the `rl.debug.paths` dump). Addendum at the end: the review fixes and the readings on the merged tree.

## Question

The sim's Princess ranks the paths of the RL legal-move list (`movement.enumerate_moves`: per hex
and facing a walk and a run path per pass, always the stand-still path, fall tolerance 0.3). Java's
Princess ranks the paths her own enumerator produces (`PathEnumerator.recalculateMovesForWorker`):

- forward pass at run MP, backward pass at **walk** MP, each `LongestPathFinder`
  → `getLongestComputedPaths()`: the **last** path of each node's deque (one per hex and keyed
  facing: the most hexes moved, hence usually the run path; no walk variant where a longer path
  reaches the node; the empty stand-still path only if nothing longer returns to her start node);
- a prone unit's stay-prone path and its rotations (`PronePathFinder`);
- jump paths (`ShortestPathFinder` one-to-all from `START_JUMP`, `getAnyTypeMaxJumpMP`);
- filtered by `isMoveLegal()` and stacking;

and then `PathRanker.validatePaths` before ranking, which the sim does not have at all (read from
the source while writing this entry, not measured yet): **`validRange`** (in weapon range of the
closest enemy at the start: every path that ends out of range is dropped; not in range: every path
that ends further away), building collapse, and a **fall tolerance of 0.75** (`fallShameIndex / 20
+ 0.5`), where the RL list uses 0.3. If no ranked path has expected damage she re-ranks under
`MoveToContact` (long-range paths).

How much of the measured movement gap is this? Whole games, sim `2222747` vs Java: her hexes moved
per round 4.56 vs 4.06 in the Preta mirror (z +10.3), run share 78.5 vs 61.2 % and MP used 8.17 vs
6.97 in the Jenner mirror; the Preta Woodland cell reads 13.1 % RL wins vs Java 19.0 %
(`2026-11-26-preta-cell-split.md`, final-reading addendum of `2026-11-25-princess-tie-break.md`).
`2026-11-25-princess-path-scores.md` found the unmoved-enemy estimate carries choice flips yet moves
whole games ≤ 2 points, so the candidate set is not assumed to be the whole overshoot.

## Hypothesis and prediction

The candidate set differs in both directions (the RL list has walk variants and the stand-still
path Java's Princess never holds; Java's set has paths the RL list lacks, `KNOWN_HEXES`), but the
direction of the *run overshoot* is not what a "one longest path per node" set predicts on its own:
dropping walk variants from the sim's set would raise her run share, not lower it. So the
prediction is split:

- Same-state (pre-port): Java's chosen path is absent from the sim's set in a few percent of
  decisions (the fixture had 4 + 2 of ~700); most disagreement is "present but outranked", i.e.
  scoring (unmoved-enemy estimate, herding) and — new here — the validation filter, which removes
  candidates the sim keeps.
- The sim's ranker picking from Java's ranked list closes **less than half** of the same-state
  hexes-moved and run-share gap; the larger part needs the open score rows.
- Whole games after the port: Jenner run share and Preta hexes moved move toward Java by less than
  half of the gap; no cell moves outside 5 points.

One line seen before this was written (smoke run of the dump, one Jenner game): `nIn=597
nRanked=20` in round 3 — validation can remove most of her paths. That is why `validatePaths` is in
the scope of the measurement.

## Decision rule (committed before the comparison is read)

Pre-port, on real-Princess decisions with her full candidate lists (new dump, below), same state
on both sides. Per unit, over the decisions where she stands and is engaged:

- `G` = (sim's pick from the sim's current list) − (Java's pick): mean hexes moved, run share, MP.
- `C` = (sim's ranker picking from **Java's ranked list**) − (Java's pick).
- explained share `E = 1 − C / G` (reported with G; meaningless where |G| is within its SE).

1. `E ≥ 0.5` on hexes moved for the Preta and on run share for the Jenner → the candidate set
   (enumeration + validation) is the main cause; port and expect the whole-game gap to close by
   half or more.
2. `0.2 ≤ E < 0.5` → a part; port (exactness is wanted anyway), and the score rows stay the main
   suspects for the rest.
3. `E < 0.2` → not the cause of the overshoot; port only as far as it is cheap, and say so.

Also reported whatever the branch: how often Java's chosen path is absent from the sim's set vs
present but outranked; set differences by mode, MP and hexes moved; what `validatePaths` removes;
how often she is not `Engaged`.

Post-port, whole games (`outcome_parity.py`, 1,000 sim games × six Woodland mirrors, scripted RL
side vs Princess, against the pooled Java reference of the final-reading addendum):

- **confirmed** if the Jenner run-share gap (17.3 pp) and the Preta hexes-moved gap (0.50) both
  close by ≥ half and no cell ends further than 5 points from Java;
- **partly** if one of them does, or both by 20–50 %;
- **rejected as the cause** if neither moves by 20 % — the port then stays for exactness and the
  gap goes back to the score rows.
- A cell that moves **away** from Java to beyond 5 points is reported as such, not tuned.

Step speed: `tools/bench/bench_sim.py` before / after; a slowdown of more than ~20 % of env steps/s
is a finding for the director, not traded against exactness here.

## Setup

- Java dump: `rl.debug.paths` (megamek `RLDebug.paths()`, off by default; `MEGAMEK_RL_DEBUG=paths`):
  `Princess.rlPathsDump` logs per move decision `[rl-paths-state]` (round, her state and MP,
  behaviour type, max range, fall tolerance, the enemies as she sees them), `[rl-paths-in]` (the
  list handed to the ranker) and `[rl-paths-ranked]` (the ranked set in order, rank and expected
  damage); a path record is `x,y,facing,mp,hexes,movement type,jumping,prone,legal,steps`.
- Collector: `tools/validation/princess_path_states.py` (scripted RL side of `outcome_parity.py`
  vs the real Princess, forced withdrawal off, Woodland, the default start hexes, a new JVM per
  game).
- Sim code on branch `princess-candidates` (worktree), measurements from it at named commits.

## Runs

All on the workstation, 2026-11-26. Scratch (session scratchpad `cand/`, not in `runs/`).

- Pre-port collection: 240 Java games (40 per unit, Woodland mirrors, megamek `be722c034f` + the
  dump), 2,412 real-Princess decisions with her full lists → `cand/pre.json.gz`; compared with the
  sim at `c16c798` (`cand/analyze.py`).
- Fixture collection (the dump with her MP used; the RL unit's round-start hex stored): 285 Java
  games — Woodland 30 per unit × 6, BattleForce 2 15 × 2 (Trebuchet, Jenner), City (Downtown) 15 × 2
  (Hunchback, UrbanMech), Desert Mountain 2 12 × 3 (Trebuchet, Jenner, Locust) — 2,870 decisions
  (`cand/full.json.gz`, `cand/desert.json.gz`); 727 of them are the checked-in fixture
  `tests/data/princess_path_states.json.gz` (8 / 6 / 3 / 3 games per unit by board).
- Whole games: `outcome_parity.py run --backends sim --arms princess --sim-games 1000`, seeds 0–999,
  six Woodland mirrors, from clean worktrees at `c16c798` (before) and `e8cbd8d` (after); Princess's
  movement per unit-round from the same policy and seeds (`cand/modes.py`, 1,000 games per cell).
- Dump check: two seeded dual-bot traces (Trebuchet walk + Princess fire control, Jenner run) byte-
  identical with and without the dump code, switch off.

## Results

### A. Before the port: the sim's list against hers, same state (2,412 decisions)

Standing, `Engaged` decisions with equal walk / run MP. "Sim ranker on Java's ranked list" lets the
sim's unchanged ranker choose among exactly the paths Java ranked (expected value of a uniform pick
among its best keys).

| unit (n) | paths: sim list / Java ranked | Java has, sim lacks / sim has, Java lacks (per decision) | Java's pick absent from the sim's list | hexes moved: Java / sim list / sim ranker on Java's list | **E** hexes | run share: Java / sim / on Java's list | **E** run |
|---|---|---|---|---|---|---|---|
| Hunchback (247) | 109 / 94 | 0.4 / 16.2 | 0.4 % | 2.35 / 2.99 / 2.96 | 0.05 | 61.1 / 85.9 / 84.7 | 0.05 |
| Jenner (227) | 913 / 708 | 3.5 / 208 | 0.0 % | 4.68 / 5.22 / 5.17 | 0.10 | 69.2 / 79.8 / 75.6 | **0.40** |
| Locust (395) | 713 / 498 | 3.2 / 218 | 0.8 % | 6.19 / 6.22 / 6.21 | (G 0.03) | 92.2 / 93.1 / 92.4 | (G 0.01) |
| Preta (368) | 400 / 328 | 5.4 / 77.7 | 2.4 % | 4.26 / 4.76 / 4.73 | **0.06** | 96.7 / 97.4 / 97.9 | (G 0.01) |
| Trebuchet (174) | 305 / 239 | 2.2 / 67.8 | 1.1 % | 3.67 / 4.17 / 4.13 | 0.07 | 91.4 / 93.9 / 95.3 | — |
| UrbanMech (475) | 109 / 101 | 0.0 / 7.5 | 0.0 % | 1.62 / 1.92 / 1.89 | 0.09 | 17.5 / 16.5 / 16.0 | — |

- Her pick is almost always in the sim's list (absent 0–2.4 %): the disagreement is "present but
  outranked". Java's pick is in the sim's best-rank tie in 51–72 % of these decisions on the sim's
  list and 53–73 % on her own (Locust 90 → 94 %).
- The sim's list is the larger one by 7–218 paths (walk variants, the stand-still path, and what
  validation removes); Java holds 0–5 paths per decision that the RL list lacks.
- **Decision rule: branch 3 for the Preta's hexes moved (E 0.06 < 0.2), branch 2 for the Jenner's
  run share (E 0.40).** The same-state hexes gap is the size of the whole-game one (Preta +0.50) and
  the candidate set explains a twentieth of it. The Jenner's 0.40 is validation, not enumeration
  (Java's enumerated list alone: E −0.04): damaged units stop running (section B).
- She is not `Engaged` in a sizeable share of decisions: `MoveToContact` Hunchback 18 / 335, Jenner
  15 / 280, Locust 69 / 499, Preta **77 / 469**, Trebuchet 28 / 258, UrbanMech 15 / 571.

### B. What Java does (found while porting; each pinned)

1. **Enumeration**: forward pass at run MP, backward at walk MP, the last path of each node's deque;
   jumps; a prone unit's stay and turns lying down. Which of two comparator-equal candidates leaves
   `java.util.PriorityQueue` first decides the last path: with first-in first-out the sets were equal
   in 75–90 % of decisions, with Java's heap order in all.
2. **`validatePaths`**: the weapon-range rule; fall tolerance 0.75 on a success probability that
   (a) includes the roll for running with a damaged gyro / hip and the landing roll, so a unit with
   one gyro hit ranks no run and no jump path, (b) is **cached by end hex, facing and prone /
   jumping / other**, so a walk path gets the probability of an earlier-listed run path to the same
   end and is dropped with it, (c) has no running roll for a unit that starts prone (`canFall`).
   With no valid path she ranks them all (a legless jumper lands on 16.7 %).
3. **Kept lists**: Java finds every unit's paths when the movement phase begins and finds hers again
   after the RL move only if its new hex is one of her potential end hexes (facings 0–4 read). In
   141 of 1,024 moved-enemy decisions of the first collection her list was the one found around the
   hex the RL unit had left.
4. **Not reproducible**: the path enumerator is a thread of its own. In 25 of 2,467 decisions her
   list did not replay from her hex (found from an earlier state of hers), and in 3 it was found
   again where rule 3 says kept. Left out of the pins by a stated test (replay), not ported.
5. **The sim does not roll for running with a damaged gyro / hip at all** (neither the RL list's
   success probability nor the move's execution). Princess's lists now carry the probability; the
   rule itself is a BACKLOG row.

### C. The pins (fixture: 727 decisions, megamek `f7057d5b41`)

| | Woodland | Desert Mountain 2 | BattleForce 2 | City (Downtown) |
|---|---|---|---|---|
| decisions / compared | 385 / 376 | 219 / 208 | 43 / 39 | 80 / 80 |
| candidate set = Java's legal list | **376 / 376** | **203 / 208** | 20 / 39 (30 / 39 after the ultra-rough fix, addendum) | 41 / 80 |
| ranked set = Java's (her enumerator's list ranked) | **335 / 335** | **198 / 203** | 18 / 35 (26 / 35 after) | 78 / 78 |
| her pick first under the sim's keys, rankers agreeing on the tie | 172 / 172 | 91 / 91 | 9 / 9 | 12 / 12 |

Not compared (24): 11 second movement turns of a round (her MP partly spent), 6 lists from an
earlier state (item B4), 7 with a jump jet hit (`JUMP_JETS_HIT`: the sim's unit has no such
damage). Exception set on the open boards: `SIM_ONLY_JUMPS`, five Desert Mountain decisions in which
the sim holds jump paths Java does not and nothing else differs (the RL list's jump enumeration
offers every facing of every hex in range; Java's `ShortestPathFinder` keeps one path per hex and
facing and misses some where height closes the straight lines). Three decisions hold a Java path
onto the RL unit's hex (kept list, facing 5): the sim leaves it out. (Addendum: Java ranked it in all
three and chose it in one.) On the full collections the
Woodland count is 1,509 / 1,512 (the three: item B4's found-again cases) and Desert Mountain 360 /
367 (the jump class).

`tests/test_princess_tie_break.py` (the older fixture: no path lists, no behaviour type, no
round-start hex) now ranks her candidates too: 500 cases with Java's move at the sim's best rank
(483 on the RL list). **`KNOWN_ABOVE` (2) and `KNOWN_HEXES` (4) do not shrink there**: four of the
six are decisions in which she moved first one to three hexes from the RL unit with her whole first
five at one rank — the picture of `MoveToContact` — and two are moved-enemy decisions whose kept list
that fixture cannot rebuild. On the fixture that stores both, the same check has no exception in 284
decisions and every Java path's hexes moved is the sim's.

The reply oracle (`sim/reply.py`) ranks the live game's lists: her hex **and facing** in 241 of 241
and 237 of 237 compared rounds (Desert Mountain 2 / BattleForce 2, seeds 0–59; re-measured in the
addendum: 237 / 241, a filter fixed; this compares the oracle with the sim's own Princess, not with Java; before: ~1.5 % hex
misses, facing ≥ 90 %). BACKLOG "Reply predictor drops destinations reached only through the RL
hex" is done by this.

### D. Same state after the port: what is left is the score

Decisions with identical ranked sets (Woodland, standing, `Engaged`; full collection). "+ anchor":
the sim's score with a herding term to the single hex that best explains Java's per-path ranks in
that decision (fitted per decision from her ranks — a reading of what the term would do, not a
port). "Java's ranks": her ranks under the sim's remaining keys.

| unit, enemy | n | anchor found (her own hex) | hexes: Java / sim / + anchor / Java's ranks | Java's pick in the sim's pick set: sim / + anchor |
|---|---|---|---|---|
| Hunchback moved | 80 | 84 % (90 %) | 2.39 / 2.67 / **2.39** / 2.39 | 75 → 99 % |
| Jenner moved | 69 | 42 % (72 %) | 5.29 / 5.48 / **5.29** / 5.29 | 86 → 100 % |
| Preta moved | 182 | 92 % (77 %) | 4.26 / 4.65 / **4.26** / 4.26 | 69 → 97 % |
| Trebuchet moved | 83 | 88 % (79 %) | 3.83 / 4.20 / **3.83** / 3.83 | 76 → 100 % |
| UrbanMech moved | 178 | 88 % (80 %) | 1.66 / 1.96 / **1.66** / 1.66 | 77 → 99 % |
| Locust moved | 149 | 0 % | 6.64 / 6.64 / 6.64 / 6.64 | 100 % |
| Hunchback unmoved | 77 | 78 % | 2.05 / 3.12 / 2.69 / 2.05 | 38 → 43 % |
| Jenner unmoved | 68 | 35 % | 4.74 / 5.66 / 5.46 / 4.74 | 37 → 49 % |
| Preta unmoved | 124 | 80 % | 4.56 / 5.06 / 4.59 / 4.56 | 59 → 75 % |
| Trebuchet unmoved | 55 | 65 % | 3.27 / 4.22 / 3.96 / 3.27 | 45 → 49 % |
| UrbanMech unmoved | 191 | 89 % | 1.44 / 1.84 / 1.31 / 1.44 | 61 → 69 % |

- **Enemy moved: herding is the whole remaining hexes-moved gap** (five units, to the second
  decimal) and nearly the whole choice gap. Java's herding distance breaks the sim's rank ties toward
  hexes near her anchor; without it the sim's next key (most hexes moved) sends her further.
  `2026-11-25-princess-path-scores.md` sized herding at 2.5 points of choice flips on the RL list
  with other gaps open, and found the own-hex stand-in worse than none: the anchor is her own hex
  in 72–90 % of the decisions that have one, not in all, and none early in a game.
- **Enemy unmoved**: the anchor closes a part (Preta nearly all); the rest is the unmoved-enemy
  estimate, as that entry found — and it is also what sends her to `MoveToContact` (67 of the first
  collection's 77 Preta cases at a mean distance of 1.7 hexes with the RL unit yet to move: Java's
  arc test gives every path zero damage, the sim saw damage in 47 of them). There Java's pick moves
  3.37 hexes against the sim's 4.34 on the engaged list.
- New, Preta only: the sim's damage estimate is higher than Java's by a constant (15.30 vs 11.94 at
  short range, 6.30 vs 2.10 at long; her rank −2.1 on every path with line of sight). The earlier
  term-by-term comparison had no Preta decisions.

### E. Whole games (1,000 sim games per cell, scripted RL side vs Princess, Woodland)

RL win share; Java = the pooled reference of the tie-break entry's final-reading addendum; z with
both binomial SEs. `c16c798` reproduces that addendum's sim column (`2222747`) to the decimal.

| cell | Java (n) | before `c16c798` W / D / L | gap (z) | after `e8cbd8d` W / D / L | gap (z) |
|---|---|---|---|---|---|
| Trebuchet | 38.3 (1,000) | 36.6 / 3.8 / 59.6 | −1.7 (−0.8) | 36.8 / 4.2 / 59.0 | −1.5 (−0.7) |
| Hunchback | 34.6 (1,300) | 32.0 / 3.4 / 64.6 | −2.6 (−1.3) | 32.7 / 3.7 / 63.6 | −1.9 (−1.0) |
| Preta | 19.0 (1,300) | 13.1 / 1.2 / 85.7 | −5.9 (−3.9) | 14.8 / 1.0 / 84.2 | **−4.2 (−2.7)** |
| Jenner | 22.0 (1,000) | 20.1 / 1.1 / 78.8 | −1.9 (−1.0) | 21.1 / 1.0 / 77.9 | −0.9 (−0.5) |
| Locust | 12.0 (1,000) | 10.7 / 1.8 / 87.5 | −1.3 (−0.9) | 11.7 / 2.0 / 86.3 | −0.3 (−0.2) |
| UrbanMech | 28.1 (1,000) | 25.7 / 15.7 / 58.6 | −2.4 (−1.2) | 25.2 / 16.9 / 57.9 | −2.9 (−1.5) |

Five cells move toward Java by 0.2–1.7 points, the UrbanMech 0.5 away; all six are within 5 points
(the Preta for the first time since the melee port). The before / after differences are within one
SE of a 1,000-game cell each (same seeds, not paired games): a direction, not a measured size.

Princess's movement per unit-round (± SE clustered by game):

| | Jenner: Java (400) | before | after | Preta: Java | before | after | Trebuchet before / after | Hunchback before / after |
|---|---|---|---|---|---|---|---|---|
| stand % | 9.8 | 3.7 | 4.3 | | 0.8 | 0.7 | 1.8 / 4.1 | 4.8 / 4.5 |
| walk % | 13.5 | 3.8 | 7.5 | | 4.4 | 7.4 | 7.8 / 14.4 | 17.9 / 20.1 |
| run % | **61.2** | 80.2 ± 0.9 | **75.7 ± 1.1** | | 94.8 | 91.9 | 90.5 / 81.6 | 77.3 / 75.4 |
| jump % | 15.5 | 12.4 | 12.6 | | 0 | 0 | | |
| MP used | 6.97 | 8.27 | 8.02 | | 8.47 | 8.37 | 7.00 / 6.56 | 4.56 / 4.55 |
| hexes moved | 3.99 | 4.78 ± 0.06 | 4.67 ± 0.06 | **4.06** | 4.57 ± 0.03 | **4.49 ± 0.03** | 3.59 / 3.39 | 2.54 / 2.52 |

(Java columns: the figures quoted in the tie-break addendum and `2026-11-26-preta-cell-split.md`;
not re-collected. The Jenner "before" here is 1,000 games of the outcome-parity policy, 80.2 % run
against that addendum's 78.5 % from the heat entry's 2,000-game runner.)

**Decision rule, whole games:** the Jenner run-share gap closes by 4.5 of 19.0 points (24 %), the
Preta hexes-moved gap by 0.08 of 0.51 (16 %). Neither reaches half; one is just inside the 20–50 %
band, the other under it. Read as **rejected as the cause of the overshoot, with a small real
part** — what the same-state measurement predicted (E 0.40 of the Jenner's run share on engaged
decisions, 0.06 of the Preta's hexes). No cell ends beyond 5 points.

### F. Step speed

`tools/bench/bench_sim.py --num-games 300` (default config, env level, twice each, alternating):
125.2 / 128.3 steps/s before, 125.2 / 125.8 after (−1 %, inside the run-to-run spread; the reply
oracle is slower, addendum; "Princess
select" 1.97 → 1.52 ms a step, the candidate search more). `Game.step` alone, seeded random RL
moves, Woodland mirrors, CPU time, median of three alternating runs:

| | Trebuchet | Hunchback | Preta | Jenner | Locust | UrbanMech |
|---|---|---|---|---|---|---|
| steps/s before → after | 183.1 → 170.1 | 405.5 → 388.9 | 139.3 → 127.2 | 72.3 → 69.3 | 57.0 → 49.6 | 598.6 → 586.8 |
| change | −7 % | −4 % | −9 % | −4 % | **−13 %** | −2 % |

The cost is the search in Java's queue order (a Python heap instead of `heapq`) and a second search
in rounds the RL unit ends inside her reach; ranking fewer paths pays part of it back. Under the
20 % bar of the rule; the Locust is the cell to watch. (A first measurement of this ran the wrong
tree: scripts outside the worktree import the editable install. Redone with `PYTHONPATH`.)

### Pins and seeds moved

- `tests/test_reply.py`: `test_reply_hex_matches_live_princess` → `test_reply_matches_live_princess`
  (facing now exact, not ≥ 90 %; a round in which Princess fell standing up is not compared);
  `test_known_hex_miss` (Desert Mountain seed 25, BattleForce 2 seed 22: pinned misses of the old
  approximation) → `test_former_hex_misses_are_gone` on the former miss seeds.
- `tests/test_princess_tie_break.py`: ranks her candidates; `test_fixture_size` 483 → 500;
  `test_keys_have_bite` pins 137 wrong first-in-order picks (its "stood still" half is gone: the
  stand-still path is seldom a candidate); `TestOneLeg`: 15 paths, 8 tied, stood 148 of 200 (was 4
  tied, 151); the two `KNOWN_*` sets unchanged, their comments say what is known.
- `tests/test_outcome_parity.py::test_a_legged_unit_plays_on`: seeds 0–59 → 60–119 (an existence
  check; in the changed games of seeds 0–59 every leg loss falls in a game's last round).
- Nothing else moved in the unit, integration or validation suites.

Suites on the branch (`72bbcb2`; unit at `e8cbd8d`, whose one failure is the seed range above): unit
1,537 passed + that one; integration 17 passed; validation 150 passed, 1 failed —
`test_val_decision_state.py::test_java_asks_after_the_opponent_has_moved`, a coverage floor on a
real-Princess Java trace (RL unit asked first in ≥ 1 round and second in ≥ 1): the RL unit moved
second in all 8 rounds of that collection. The assertion reads Java observations only. Five more
collections of the same fixture at its pinned seed 1 gave the RL unit the first move in 3, 4, 4, 6
(of 6) and 4 rounds: the initiative order of a real-Princess game is not fixed by the seed, so the
floor fails by chance on either side. Not this branch's; not re-run.

## Conclusion

Princess's candidate set was a real difference and is now Java's on open boards — every path, per
decision, on 584 fixture decisions but five with extra jumps — and it was not what makes her run
further in the sim. With the same paths in hand the sim's ranker still picks 0.4–0.6 hexes more
than Java's. On decisions where she has seen the RL unit move, a herding term to Java's anchor
removes that difference completely; where she has not, the unmoved-enemy estimate and the
`MoveToContact` switch it triggers hold the rest. Whole games moved a little toward Java in five
cells (Preta −5.9 → −4.2).

Not done, and said so in `docs/sim-status.md`: `MoveToContact` (3–16 % of her decisions), boards
with water, bridges or buildings (same code, lists not Java's everywhere), Java's jump
representatives, her friendly heat map.

## Not checked

- BattleForce 2 / Downtown whole games, any trained checkpoint, the passive start zones, BASELINES.
- 1 v N: a team-mate's move can also make Java find a unit's paths again; not modelled, not measured.
- The Java movement columns were quoted, not re-collected on megamek `f7057d5b41`.
- Whether the three found-again decisions and the 1 % stale lists matter in whole games (they
  cannot be ported; their rate is the bound).
- The anchor of section D is fitted to Java's ranks per decision; the heat map itself was not read.

## Next steps

1. **Herding anchor (Java's friendly heat map)** — now the largest sized term: the whole
   moved-enemy hexes gap. Port `HeatMap` / `getFriendlyHotSpot`; pin per path on the stored ranks
   (the collected files hold every ranked path's rank; the fixture the first 20).
2. **Unmoved-enemy estimate + `MoveToContact`** together: the estimate decides when she switches,
   and the switch needs her long-range path list (`DestructionAwareDestinationPathfinder`,
   `PathDecorator`, `getSimilarUnitPaths`).
3. Preta damage estimate (constant offset, section D).
4. Running with a damaged gyro / hip: the roll itself, both sides.
5. Water / bridge / building boards: Java's collapse rule and bridge paths, the ultra-rough hex.
6. Jump destinations as Java's `ShortestPathFinder` keeps them (RL list and Princess).

## Addendum (2026-11-26): review fixes, merge, readings on the merged tree

An independent review found the port sound (no RL-side change: `enumerate_moves` byte-identical on
2,908 lists; closer to Java than master on all four fixture boards) with fixes. Done on the branch
(`b869ead` … `a74034b`), merged `--no-ff` as `8a7b629`. Not deployed (the box retrains on `1d3cb02`).

**A. Ultra-rough terrain (`b869ead`; a rule error that was on master too, RL list included).** Java
`Terrain.movementCost` (Terrain.java:556-564): rough costs a mek 1 MP extra at level 1, 2 at level 2;
the sim charged 1 for both. BattleForce 2 (10,11) (`rough:2`) is the one such hex on the five boards.
The level has no other reader for a mek (`Terrain.applyPilotingModifier` has no rough case; Mek.java's
level reads are for tracked / wheeled units; `ServerHelper` / `MovePathHandler` read presence only).
Every levelled terrain on the boards was listed: woods 1/2, water 1/2 (kept as depth), building types
1–4 and elevations (kept), bridge type 2 (dropped; Java reads it only for the rubble type of a
collapse, Board.java:1493), road 1 only (paved): nothing else flattened. The level is
`HexData.rough_level`; the terrain enum and the observation's rough channel stay binary (Java's
observation string is "Rough" for both, `Hex.toString`), so no observation change. Java pin:
`test_val_bf2.py::TestUltraRough`, new probes of the Trebuchet, Locust and Jenner on every hex within
two of (10,11), facings 0 and 3 — legal end states and least MP exact, 38 / 38 each (4, 1 and 2
before the fix; the all-hex probes accept sim-only destinations, which is how the cheaper hex
passed). The board check cannot compare the level: the observation does not carry it.

**B. Paths onto the RL unit's hex.** Java ranked such a kept-list path in all 3 fixture decisions that
hold one and chose it in 1 (Woodland Trebuchet seed 4 round 4); the server then ends the move at the
last step before the occupied hex (the end step is `MOVE_ILLEGAL` by the stacking violation;
`processMovement` breaks at MovePathHandler.java:1512 before the position update; movement type and
MP are the earlier steps'). Porting needs the step list with turns (the sim's paths hold hexes) and a
trace of a chosen case: more than the two-hour bar. Pinned exactly (`ON_ENEMY_HEX`,
`ON_ENEMY_HEX_CHOSEN`); BACKLOG row "Princess's enemy-hex paths (kept lists)" (there was no such row
before).

**C. `opponent_move_epsilon` (`89b5538`).** With top-k 0 the uniform pick draws from the opponent's
whole RL-bridge legal-move list again (as before the port); top-k > 0 among her validated
candidates. Same RNG stream as before: seeded games hash-identical to `b869ead` at epsilon 0 and at
epsilon 0.3 / top-k 3 (100 games × Trebuchet and Jenner), different at top-k 0 by design. Scripting
tools set `game.opponent_move_source = "legal"` (a shallow `Game.clone` had kept the bound method of
the original game).

**D. Pins (`db407ee`).** `max_weapon_range` equals Java's in all 703 compared decisions (asserted, no
longer fed in). BattleForce 2 after A: candidate sets 30 / 39, all 9 others at the bridge hex (2,6)
(Java jumps onto it, the sim walks over it; one also lacks Java's walk path to the water hex (2,5)
beside it); ranked sets 26 / 35 — the bridge and the **skid roll** (Java's success probability holds
it for running and turning on the paved road, so the Jenner's run paths there fall under 0.75; the
sim has no skid rule). Downtown: Java's 39 extra-candidate decisions are paths onto CF-15 light
buildings the UrbanMech would collapse, pinned by hex. MoveToContact: Java's pick is among the sim's
ranked paths in 41 of 52 such decisions; the RL list held it in 47. Tie fixture: 698 decisions have
Java's move, the 12 without named. A legged Princess plays on (seed 131).

**E. Corrections to this entry.** The collapse rule is the RL list's rule too (`RLBotClient` ports
`PathRanker.willBuildingCollapse`; the sim's version lacks the mass-in-building term and the start-hex
turn check, both lists). Not ported, now listed in sim-status: skid, collapse mass, cache seeding
order (Java seeds from the paths that reach the fall check), bridge paths, the all-invalid fallback
(Java: long-range paths; the sim: all candidates), MoveToContact, enemy-hex paths. The reply check's
boards were Desert Mountain 2 and BattleForce 2 as written (the test's `WOODLAND` constant pointed at
BattleForce 2; renamed); its filter missed rounds in which the RL unit fell standing up (one
BattleForce 2 "miss"); re-measured on seeds 0–59: 237 / 237 and 241 / 241. It checks the oracle
against the sim's own Princess, not Java.

**Step speed, the reply oracle.** `predict_replies` CPU per call, 20 seeded games per unit (random RL
side), median of two runs, `c16c798` → branch: Trebuchet 78 → 79 ms, Jenner 285 → 290 ms, Locust
356 → 577 ms (means +14 %, +9 %, +74 %; p90 Locust 730 → 1,470 ms): one pathfinder run per RL
destination inside her reach. The game states differ between the trees (her moves changed), so this
is a distribution, not a paired measurement. Only configs with `princess_reply_channels` or the
predicted-reply block pay it; the env-level −1 % and `Game.step` −2 to −13 % above stand. F (one
`RoundPaths` shared between the oracle and her move) was skipped: it saves at most two pathfinder runs
per step against a 80–600 ms oracle call.

**Suites.** Branch `a74034b`: unit 1,548 passed; integration 17 passed; validation 152 passed (both
real-Princess coverage floors passed this time). Merged `8a7b629`: unit 1,548 passed.

**Whole games on the merged tree** (`outcome_parity.py`, 1,000 sim games per cell, seeds 0–999,
scripted RL side vs Princess). Woodland, against the pooled Java reference of section E:

| cell | Java | merged W / D / L | gap |
|---|---|---|---|
| Trebuchet | 38.3 | 36.8 / 4.2 / 59.0 | −1.5 |
| Hunchback | 34.6 | 32.7 / 3.7 / 63.6 | −1.9 |
| Preta | 19.0 | 14.8 / 1.0 / 84.2 | −4.2 |
| Jenner | 22.0 | 21.1 / 1.0 / 77.9 | −0.9 |
| Locust | 12.0 | 11.7 / 2.0 / 86.3 | −0.3 |
| UrbanMech | 28.1 | 25.2 / 16.9 / 57.9 | −2.9 |

Byte-identical to the `e8cbd8d` reading (every game file equal): the fixes do not touch Woodland at
epsilon 0. BattleForce 2 (default start hexes), branch head `72bbcb2` (no ultra-rough fix) → merged:

| cell | before W / D / L | after W / D / L | games changed (outcome) |
|---|---|---|---|
| Trebuchet | 38.1 / 4.3 / 57.6 | 38.7 / 4.4 / 56.9 | 97 (38) |
| Jenner | 23.2 / 1.1 / 75.7 | 22.9 / 1.0 / 76.1 | 60 (16) |

Inside the noise of a 1,000-game cell; no Java reference on this board. The passive start zones and
BASELINES were measured with the old Princess (BACKLOG row); not re-measured here.
