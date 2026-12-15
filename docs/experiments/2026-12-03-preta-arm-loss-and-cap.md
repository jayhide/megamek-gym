# Preta vs Hunchback: how the Preta loses its right arm, and what the 40-round cap costs

> **Bottom line** — *Preta arm loss and round-cap sensitivity* · kind `diagnostic` · verdict `measured`
> **Q:** How does the Preta lose its Snub-Nose arm vs Hunchback, how do reach / pred / oracle differ there, and how much of the draws is the round cap?
> **A:** One AC/20 hit on the arm (77-83 % of losses), dice on the exposure; info arms are hit less, not shot at less. Mostly the cap: 61-73 % of cap draws decided by round 80, 9 in 10 as wins (reach 83.9 to 88.3 %).

Date: 2026-12-03 → 12-04 · Status: **concluded 2026-12-04** — A: **the arm is one AC/20 hit, dice on the measured exposure; the arms differ in the to-hit number of the AC/20 shots they take** (60–80 % of the gap: longer range and more hexes moved), not in how often they are shot at; B: **mostly the cap**: 61 / 71 / 73 % of the cap-40 draws are decided by round 80, 92 / 92 / 89 % of those as wins, the same with the round feature held at 1.0 ("Conclusion"). Entry, tool and rule committed (`f3ee3f9`) before any quoted game.
Git: megamek-gym: entry and tool committed before any quoted game; games played in a clean worktree at
that commit (sim = last commit under `megamek_gym/`: `39f3d84`, the `pr1201` runs' own sim). megamek
unchanged (no JVM). Eval-only, workstation, 6 processes; no training.

## Question

Follow-ups of [the cap-draw entry](2026-12-03-preta-hb-cap-draws.md) (BACKLOG rows "How does the Preta lose its
right arm?" and "Preta vs Hunchback draws: round-cap sensitivity"). In the forward pairing (Preta C-PRT-O vs
Hunchback HBK-4G, Woodland, 40-round cap, reach recipe) the Preta loses its right arm, and with it the Snub-Nose
PPC, in 12.1 / 9.5 / 7.1 % of greedy games (reach / pred / oracle `pr1201`; carried over), and about half of those
games end at the cap.

- **A.** How does it lose the arm: which attack, in what situation (range, who moved first, cover, the Preta's
  facing and the hit table, the weapon), and what distinguishes the three arms' policies in those rounds?
- **B.** How much of the cap-draw share is the 40-round cap itself: the same seeds and checkpoints played
  longer, and how the extra rounds end.

The scoreboard review needs to know whether this pairing's remaining gap is an exposure / positioning
behaviour, a consequence of the round cap, or something a later decision type (melee, firing control) would
address. The previous entry's reading ("exposure early in the fight", "part of the draw share is the cap") was
a guess; nothing here assumes it.

Facts from the rules (not measurements): the Preta's right arm has 13 armor + 7 internal structure = 20 points,
exactly one AC/20 hit. The hit table is chosen from the target's **leg facing** (Java `Entity.sideTable(src,
usePrior)` passes `facing`, Entity.java:12073-12075; the sim's `firing.determine_hit_side` reads `target.facing`),
so a torso twist does not change which table the Hunchback rolls on; the side presented is the Preta's end
facing, a movement choice.

## Design

Checkpoints (`latest.pt`, the same files as the cap-draw entry, sha256 prefixes there): reach
`cnn-preta-hb-reach-pr1201__{9501,9502,9503}`, pred `cnn-preta-hb-pred-pr1201__{9501,9502,9503}`, oracle
`cnn-preta-hb-reachreply-pr1201__{9501,9502,9503}`. Env seeds 1–1000 each (the same games as the cap-draw entry).

Instrument: `tools/analysis/weapon_loss.py` (new, `tests/test_weapon_loss.py`). Tool-level hooks that only record
(every `apply_damage` call on the Preta, every volley, the state as each firing phase starts); the per-round
series is `mirror_draw_diagnosis.round_series`, so the games can be compared to the stored records.

**Run 1 (A and B)**: every checkpoint, seeds 1–1000, played to **160 rounds** with `--round-feature train`: the
observation's round feature stays `round / 40` (the checkpoint's own cap). Up to round 40 the observation is
bit-identical to the checkpoint's own games, so every game that ended by round 40 is the same game and every cap
draw continues from the same state. Past round 40 the feature exceeds 1.0 (41/40 … 4.0), a value the policy never
saw in training.

**Run 2 (bound on the round feature)**: the run-1 cap-40 draw seeds of every checkpoint again to 160 rounds with
`--round-feature clamp`: the feature held at 1.0 (its last training value) past round 40. Identical to run 1 up
to round 40.

**Gate before any reading**: every run-1 game equals the stored `runs/analysis/cap_draws_1203/` game of the
same checkpoint and seed over rounds 1–40 (round series: distance, line of sight, shots / hits / damage, heat,
positions, usable weapons) and, for games that ended by round 40, in outcome and length. A mismatch stops the
reading.

Reading B at any cap C ≤ 160 from the same games: a game longer than C, or a draw at C, is a cap draw at C
(`weapon_loss.outcome_at`).

### Measures (A, rounds 1–40, the Snub-Nose loss = weapon destroyed, its location destroyed or breached)

- **A1 cause**: per arm, losses by source (weapon fire by weapon / physical / fall / other) and mechanism (`arm`:
  damage to the right arm destroys it; `transfer`; `critical`: the weapon's slots hit, arm intact; `other`).
- **A2 situation of the taking attack**: round, range, to-hit number, table side, partial cover, the arm's armor /
  structure before; against **all AC/20 shots at the Preta while the Snub-Nose was intact** (the at-risk shots).
  Early-round situation (rounds 1–15, Snub-Nose intact): distance, line of sight, share of rounds inside AC/20 range
  (≤ 9) seen by a Hunchback with AC/20 ammunition, Preta hexes moved / movement type, who moved first, tables and
  cover when shot at.
- **A3 decomposition** of losses to AC/20 fire per game: `L = S × h × q × k` — S = AC/20 shots at the Preta per game
  while the Snub-Nose is intact, h = their hit rate, q = share of hits on the right arm, k = losses per right-arm AC/20
  hit (exact by construction). Between reach and each information arm, the share of `log(L_reach / L_arm)` each
  factor carries.
- **A4 dice check**: expected AC/20 losses from the at-risk shots, Σ P(hit | to-hit number) × P(right arm | table) ×
  k, against the observed count, per arm.

### Measures (B)

Per arm (pooled over its three seeds, each seed also reported): of the cap-40 draws, W / L / still drawn at caps
60, 80, 120, 160 under `train`, and at 80 / 160 under `clamp`; split by Snub-Nose lost / kept; the whole-arm
W / L / D at cap 80 (the 1,000 games re-read at 80).

## Predictions (before any quoted game)

A smoke run of the tool (reach 9501, 5 seeds, main checkout, not quoted) showed two Snub-Nose losses before these
were written: an AC/20 hit at range 6, to-hit 10, right table; and one at range 9, to-hit 12, front table, both on a
pristine arm.

- **A1**: ≥ 2/3 of the losses are a single AC/20 hit on the right arm (`arm` mechanism) (80 %).
- **A2**: the taking shots are mostly long shots: more than half at to-hit ≥ 10 (55 %); their table-side mix differs
  from the at-risk shots' by less than 15 points on the right table (55 %).
- **A3**: S (exposure count) carries ≥ 50 % of `log(L_reach / L_oracle)` (55 %); q (side presented) carries < 25 %
  (60 %).
- **A4**: observed within ±20 % of expected in every arm (70 %).
- **B**: of the reach cap-40 draws, ≥ 50 % are decided by round 80 under `train` (55 %), wins ≥ 2/3 of the decided
  (65 %); ≥ 75 % decided by 160 (55 %); `train` and `clamp` within 10 points on decided-by-80 (60 %).

## Decision rule

Pooled over the three `pr1201` seeds per arm; each seed reported.

**A.**
1. **Cause**: AC/20 single-hit `arm` losses ≥ 2/3 of losses → **"the arm is one AC/20 hit"**; otherwise the mix is
   named by its largest classes.
2. **What distinguishes the arms** (reach vs oracle; reach vs pred reported the same way): the factor of A3 with the
   largest share of the log ratio, if that share is ≥ 50 %:
   - S → **exposure**: how often the Preta stands where the Hunchback fires its AC/20 at it while it still has
     ammunition (movement / positioning);
   - h → **to-hit of those shots**: range bracket, the Preta's movement modifier, cover (movement, finer grain);
   - q → **side presented**: the Preta's end facing (movement; not torso twist, see the rules note);
   - k → **prior damage** (the arm already damaged when hit);
   - no factor ≥ 50 % → **mixed**, the shares reported.
3. **Dice check**: A4 observed / expected within 0.8–1.25 in every arm → the losses are dice on the measured exposure
   (nothing beyond the shots' to-hit number and table explains them); outside → named.
4. **Which decision type it points at**: S / h / q → movement (the agent's current decision); a loss share from
   physical attacks ≥ 1/3 → melee; neither → said so. Firing control is implicated only if the taking shots depend on
   the Preta's own fire (heat, twist), which the rules note rules out for the table; any such reading is a new
   measurement, not this entry's.

**B.** Under `train`, of the arm's cap-40 draws:
- decided (W + L) by round 80 ≥ 60 % → **mostly the cap**; with W ≥ 2/3 of the decided → the cap costs wins;
- ≤ 30 % → **not the cap**: a standoff the policy holds past the cap;
- between → **partial**, the numbers reported.
- Round-feature bound: if `train` and `clamp` differ by ≤ 10 points on decided-by-80, the verdict stands for both;
  otherwise it is reported as the range between them and named **bounded by the round feature**.

Every prediction scored.

## Runs

Workstation, 2026-12-03/04, no JVM, 6 processes, one torch thread each, compiled pathfinder built for the worktree
(`tools/build_pathfind.py --build-lib`, fingerprint `82d9db2d1d6c7169`; `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`), clean
worktree at `f3ee3f9` (sim `39f3d84`), main checkout's venv interpreter. Every number below is **measured here** unless
marked carried over.

- **Run 1**: 9 checkpoints × seeds 1–1000, cap 160, `--round-feature train`. Wall: pred ~10 min, reach ~20 min,
  oracle ~75 min per checkpoint.
- **Gate: passed.** All 9,000 games equal the stored `runs/analysis/cap_draws_1203/` games over rounds 1–40 (13 fields
  of the round series) and, where they ended by round 40, in outcome and length: 0 mismatches.
- **Run 2**: the run-1 cap-40 draw seeds of each checkpoint (reach 77 / 83 / 74, pred 51 / 53 / 49, oracle 32 / 40 /
  36) to 160 rounds with `--round-feature clamp`; every game equal to its run-1 game over rounds 1–40.
- Records (gitignored, workstation): `runs/analysis/arm_loss_1204/` — `run1_<arm>_<seed>.json.gz`,
  `run2_<arm>_<seed>.json.gz` (`weapon_loss.py run --out`), `rep_run1.json` (`weapon_loss.py report`), `hsplit.json`,
  the scratch scripts (`gate.py`, `decomp.py`, `hsplit.py`, `losses.py`, `bcap.py`, their outputs `*.txt`), `run1.sh`,
  `run2.sh`, `jobs.txt`. Regenerate the report:
  `poetry run python tools/analysis/weapon_loss.py report reach:9501=runs/analysis/arm_loss_1204/run1_reach_9501.json.gz … --out x.json`.

## Results

### Per run (1,000 games each, env seeds 1–1000)

The cap-40 columns are the cap-draw entry's games (identical, gate above). "Lost" = Snub-Nose lost by round 40. S, h,
q, k: the A3 factors (AC/20 shots at the Preta per game while the Snub-Nose was intact, their hit rate, share of hits on
the right arm, Snub-Nose losses to the AC/20 per right-arm hit — above 1 because an AC/20 hit that destroys the right
torso takes the arm with it).

| Arm | Seed | lost | S | h | q | k | W / L / D cap 40 | cap 80 | cap 160 |
|---|---|---|---|---|---|---|---|---|---|
| reach | 9501 | 122 | 6.99 | 0.093 | 0.150 | 1.12 | 83.1 / 8.7 / 8.2 | 87.3 / 8.9 / 3.8 | 89.3 / 8.9 / 1.8 |
| reach | 9502 | 123 | 7.08 | 0.086 | 0.155 | 1.21 | 83.9 / 7.8 / 8.3 | 88.4 / 8.6 / 3.0 | 90.4 / 8.6 / 1.0 |
| reach | 9503 | 119 | 7.03 | 0.092 | 0.138 | 1.18 | 84.6 / 7.9 / 7.5 | 89.1 / 8.1 / 2.8 | 91.0 / 8.1 / 0.9 |
| pred | 9501 | 96 | 6.75 | 0.076 | 0.146 | 1.17 | 88.6 / 6.3 / 5.1 | 92.0 / 6.6 / 1.4 | 93.2 / 6.6 / 0.2 |
| pred | 9502 | 90 | 6.90 | 0.073 | 0.139 | 1.19 | 88.4 / 6.3 / 5.3 | 91.7 / 6.6 / 1.7 | 93.1 / 6.7 / 0.2 |
| pred | 9503 | 99 | 6.80 | 0.076 | 0.146 | 1.20 | 88.6 / 6.5 / 4.9 | 91.8 / 6.8 / 1.4 | 93.1 / 6.9 / 0.0 |
| oracle | 9501 | 62 | 6.39 | 0.066 | 0.126 | 1.08 | 91.2 / 5.6 / 3.2 | 93.2 / 6.0 / 0.8 | 94.0 / 6.0 / 0.0 |
| oracle | 9502 | 77 | 6.48 | 0.067 | 0.144 | 1.13 | 90.6 / 5.4 / 4.0 | 93.1 / 5.7 / 1.2 | 94.1 / 5.7 / 0.2 |
| oracle | 9503 | 75 | 6.57 | 0.066 | 0.142 | 1.13 | 91.7 / 4.6 / 3.7 | 94.2 / 4.8 / 1.0 | 95.1 / 4.8 / 0.1 |

Arm totals (3,000 games): Snub-Nose lost by round 40 in 364 / 285 / 214 games (12.1 / 9.5 / 7.1 %, as carried over).
Every pred and oracle seed's h is below every reach seed's (0.073–0.076 and 0.066–0.067 against 0.086–0.093); S
overlaps between reach and pred.

### A. How the Snub-Nose is lost

**A1 cause** (losses by round 40):

| Arm | losses | AC/20, arm destroyed | of which on a pristine arm (13 / 7) | AC/20, right torso destroyed (`transfer`) | lasers | physical | falls |
|---|---|---|---|---|---|---|---|
| reach | 364 | 281 (77 %) | 238 (65 %) | 48 | 31 | 3 | 4 |
| pred | 285 | 220 (77 %) | 202 (71 %) | 41 | 20 | 3 | 1 |
| oracle | 214 | 177 (83 %) | 156 (73 %) | 20 | 9 | 4 | 4 |

AC/20 hits take 90 / 92 / 92 % of the arms; kicks and punches 1–2 %; a critical hit on the weapon with the arm intact
4 / 6 / 2 games. Median loss round 9 / 9 / 8.5; 56 / 56 / 67 % by round 10.

**A2 situation of the taking shot** (AC/20 losses) against the at-risk AC/20 shots (all AC/20 shots at the Preta while
the Snub-Nose was intact, rounds ≤ 40):

| Arm | to-hit ≥ 10 | range ≤ 6 | taking shots' table F / R / L / Rear (all fire losses) | at-risk shots' table F / R / L / Rear | at-risk mean to-hit |
|---|---|---|---|---|---|
| reach | 74 % | 82 % | 55 / 25 / 6 / 14 % | 67 / 19 / 8 / 6 % | 11.01 |
| pred | 79 % | 74 % | 55 / 23 / 7 / 15 % | 70 / 16 / 8 / 6 % | 11.32 |
| oracle | 80 % | 74 % | 60 / 23 / 5 / 12 % | 74 / 12 / 9 / 5 % | 11.44 |

At the loss round (all causes): the Preta had moved first 61 / 60 / 64 % (at-risk shots: 55 / 55 / 54 %), was prone 12 /
15 / 13 % (at-risk shots: 0.5 / 0.5 / 0.3 %; losses to a to-hit-2 shot: 24 / 19 / 15, losses at range 1: 31 / 28 / 24),
had stood still 16 / 13 / 14 % (at-risk 9 / 6 / 8 %). Partial cover at the taking shot 49 / 45 / 32 games.

Early rounds 1–15 with the Snub-Nose intact (all games): mean distance 6.50 / 6.44 / 6.48; inside 9 hexes and seen by a
Hunchback with AC/20 ammunition 89 / 91 / 91 % of rounds; the Hunchback fires its AC/20 in 49 / 47 / 46 % of rounds (a
Princess fire-control choice); Preta hexes moved 3.70 / 4.04 / 3.81.

**A3 decomposition** (pooled; share of `log(L_reach / L_arm)`, L = AC/20 losses per game 0.110 / 0.087 / 0.066):

| reach vs | S | h | q | k |
|---|---|---|---|---|
| pred (log ratio 0.232) | 13 % (7.03 vs 6.82) | **80 %** (0.090 vs 0.075) | 12 % | −6 % |
| oracle (log ratio 0.513) | 16 % (7.03 vs 6.48) | **60 %** (0.090 vs 0.066) | 14 % | 10 % |

**Not pre-registered — what h is made of** (`hsplit.py`): the at-risk AC/20 shots by range bracket (AC/20 3 / 6 / 9):

| Arm | ≤ 3: share, hit rate | 4–6: share, hit rate, Preta TMM, cover | 7–9: share, hit rate, Preta TMM, cover | mean Preta TMM | h at reach's per-bracket rates and this arm's range mix |
|---|---|---|---|---|---|
| reach | 2.8 %, 0.32 | 65.7 %, 0.096, 1.13, 21 % | 31.5 %, 0.058, 0.67, 15 % | 0.99 | 0.090 |
| pred | 2.9 %, 0.36 | 54.2 %, 0.082, 1.39, 23 % | 42.9 %, 0.047, 0.94, 11 % | 1.21 | 0.086 |
| oracle | 1.8 %, 0.39 | 51.7 %, 0.073, 1.35, 28 % | 46.5 %, 0.046, 0.88, 12 % | 1.14 | 0.082 |

The range mix accounts for 27 % (pred) / 33 % (oracle) of the hit-rate gap; the rest is inside each bracket, where the
information arms' Preta has moved more hexes when the AC/20 fires at it (TMM +0.26 / +0.22 at 4–6 hexes, +0.27 / +0.21
at 7–9); cover does not move with the arm (higher at 4–6, lower at 7–9).

**A4 dice check**: right-arm AC/20 hits observed / expected from the at-risk shots' to-hit numbers and tables (Σ P(hit)
× P(right arm | table)): reach 281 / 293.9 = **0.96**, pred 220 / 213.2 = **1.03**, oracle 177 / 174.7 = **1.01** (the
rule's "× k" multiplies both sides by the same k).

### B. Past the cap

Cap-40 draws followed to later caps (pooled; per seed in `bcap.txt`):

| Arm | cap draws | decided by 60 | **by 80** (W / L) | by 120 | by 160 (W / L / still drawn) | `clamp` by 80 / 160 | median end round of the decided |
|---|---|---|---|---|---|---|---|
| reach | 234 | 35.5 % | **61.5 %** (132 / 12) | 85.5 % | 86.8 % (191 / 12 / 31) | 60.7 % / 86.3 % | 67 |
| pred | 153 | 38.6 % | **70.6 %** (99 / 9) | 96.1 % | 97.4 % (138 / 11 / 4) | 71.2 % / 98.0 % | 65 |
| oracle | 108 | 39.8 % | **73.1 %** (70 / 9) | 98.1 % | 98.1 % (97 / 9 / 2) | 72.2 % / 99.1 % | 63.5 |

Per seed, decided by 80 (`train`): reach 57 / 64 / 64 %, pred 73 / 68 / 71 %, oracle 75 / 70 / 75 %.

By the Snub-Nose: reach cap draws with it lost (184) are 97.3 % decided by 160 (170 W / 9 L); with it kept (50: the
no-contact class of the cap-draw entry) only 48 % (21 W / 3 L), and **26 of reach's 31 draws left at 160 kept the
Snub-Nose** — no-contact games that no cap ends. Pred / oracle kept-arm cap draws: 8 / 2.

Behaviour past round 40 (reach cap draws, `train`; `clamp` within 0.02 everywhere): rounds 31–40 / 41–60 / 61–80:
distance 5.95 / 5.76 / 5.74, Preta damage a round 1.57 / 1.66 / 1.48, Hunchback 0.36 / 0.32 / 0.19, line of sight 0.82 /
0.79 / 0.70. No break at round 40 under either feature.

Whole arms at cap 80 (3,000 games): reach 88.3 / 8.5 / 3.2, pred 91.8 / 6.7 / 1.5, oracle 93.5 / 5.5 / 1.0 (cap 40:
83.9 / 8.1 / 8.0, 88.5 / 6.4 / 5.1, 91.2 / 5.2 / 3.6).

### Rule

**A.**
1. AC/20 hits destroying the arm: 77 / 77 / 83 % ≥ 2/3 → **"the arm is one AC/20 hit"**. On the strict reading (pristine
   arm) 65 / 71 / 73 %: reach is 2 points under 2/3; the remaining AC/20 `arm` losses are a second hit on an arm the
   lasers had scratched (8 / 7 or 3 / 7 left), and 13–17 % more come through the right torso.
2. h carries **80 %** (pred) and **60 %** (oracle) of the log ratio → **to-hit of those shots**: the information arms
   are shot at by the AC/20 about as often (S: 13–16 %) but at longer range and after moving further (the not
   pre-registered split: a third range mix, two thirds movement modifier within the bracket). The side presented
   (q, 12–14 %) is not it.
3. Dice check 0.96 / 1.03 / 1.01, inside 0.8–1.25 → **dice on the measured exposure**: given the AC/20 shots' to-hit
   numbers and tables, nothing else predicts which games lose the arm.
4. h is a movement fact (range kept and hexes moved while the AC/20 still has ammunition) → **movement**, the agent's
   current decision. Physical attacks take 1–2 % of the arms (< 1/3) → not melee. Firing control: not implicated (the
   table follows the leg facing; nothing in the taking shots depends on the Preta's own fire in this measurement).

**B.** Decided by round 80: reach **61.5 %** ≥ 60 %, wins 92 % of the decided → **mostly the cap, and the cap costs
wins**; pred 70.6 % and oracle 73.1 % the same branch. `train` vs `clamp`: 0.8 / 0.6 / 0.9 points → the verdict stands
for both. Reach is near the threshold (61.5 %, seed 9501 at 57 %); by 120 rounds 85.5 %.

### Predictions

| Prediction | Measured | |
|---|---|---|
| A1: ≥ 2/3 of losses one AC/20 hit on the right arm | 77 / 77 / 83 % (`arm`); pristine arm 65 / 71 / 73 % | confirmed (reach misses on the strict reading) |
| A2: > half of taking shots at to-hit ≥ 10 | 74 / 79 / 80 % | confirmed |
| A2: right-table share of taking shots within 15 points of the at-risk shots' | 25 vs 19, 23 vs 16, 23 vs 12 | confirmed (oracle 11 points) |
| A3: S carries ≥ 50 % of reach → oracle | 16 % | **missed**: h carries it |
| A3: q carries < 25 % | 14 % | confirmed |
| A4: observed within ±20 % of expected, every arm | 0.96 / 1.03 / 1.01 | confirmed |
| B: ≥ 50 % of reach cap draws decided by 80 | 61.5 % | confirmed |
| B: wins ≥ 2/3 of the decided | 92 % | confirmed |
| B: ≥ 75 % decided by 160 | 86.8 % | confirmed |
| B: `train` vs `clamp` within 10 points by 80 | 0.8 | confirmed |
| (carried over, the cap-draw entry's guess) most losses AC/20 at range ≤ 6 in rounds 3–10 | 45 / 39 / 46 % | not most |

## Conclusion

**A. The Preta's right arm (20 points) goes to one AC/20 hit**, in 77–83 % of the losses (90–92 % to the AC/20 in
all), at a median round 9, mostly on long-odds shots (to-hit ≥ 10 in three of four, range 4–6 in most). Given the shots
the Preta takes, the losses are what the dice give (observed / expected 0.96–1.03): nothing in the situation beyond the
to-hit number and the table singles out the lost games. **What the information arms do differently is not getting shot
at less often but harder to hit**: the AC/20 fires at them 6.5–6.8 times a game against 7.0 (the Hunchback fires it in
about half the rounds the Preta is in range in every arm), and hits 6.6–7.5 % of the time against 9.0 %; a third of
that from standing further away (7–9 hexes: 43–47 % of the shots against 32 %), two thirds from having moved more hexes
when it fires. The side presented and prior damage matter little. This is a movement behaviour the agent already
controls (where to stand and how far to move in the rounds while the Hunchback still has AC/20 ammunition); torso twist
does not change the table (Java `Entity.sideTable` reads the leg facing), and kicks and punches take 1–2 % of the arms,
so neither firing control nor melee addresses it.

**B. Most of the forward pairing's cap-draw share is the 40-round cap.** Of the cap-40 draws, 61 / 71 / 73 % (reach /
pred / oracle) are decided by round 80, nine in ten as wins, and 87 / 97 / 98 % by round 160; holding the round feature
at its training maximum changes this by under a point, and play past round 40 continues at the same distance and damage
rates. At cap 80 reach scores 88.3 % (draws 8.0 → 3.2 %) and the reach → oracle win gap shrinks from 7.3 to 5.2 points:
about 30 % of that gap, as measured at cap 40, is games the reach policy would win later. What no cap ends is reach's
kept-arm no-contact class (26 of the 31 games still drawn at 160), which the information arms nearly lack (pred 8,
oracle 2 cap-40 draws with the arm kept).

For the scoreboard review: on this pairing the remaining gap is (a) a movement / exposure behaviour in the early rounds
(how far away and how fast the Preta moves while the AC/20 is loaded), the part the reply information improves, plus (b)
a measurement artifact of the 40-round cap worth 4.4 win points for reach (3.3 / 2.3 for pred / oracle), plus (c) a
small no-contact class in the reach arm. None of it is a melee or firing-control decision in this measurement.

Caveat: the cap reading is greedy play of checkpoints trained at cap 40; a policy trained at cap 80 could play the
early game differently (the reward's draw penalty and the round feature both change), so "cap 80" here is the same
policies given more time, not a recipe change.

## Next steps

Proposed as BACKLOG rows (not started):

- **Round cap of the scoreboard**: decide whether BASELINES reports a cap-80 reading beside cap 40 (eval-only, the
  `--round-feature train` mechanism of `weapon_loss.py`), or whether the recipe's cap should change (a training arm: the
  draw penalty and round feature change with it). Open decision for the user; data here for one pairing only.
- **Reach no-contact class**: the 50 reach cap draws with the Snub-Nose kept (26 still drawn at 160 rounds), against 8 /
  2 in the information arms: what the Preta and the Hunchback do (start hexes, where each parks). Viewer replays of the
  seeds in `run1_reach_*`; eval-only, ~1 h.
