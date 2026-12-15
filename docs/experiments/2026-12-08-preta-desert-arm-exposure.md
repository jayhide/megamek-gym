# Preta Desert: how the RL Preta loses its Snub-Nose at 3M, 6M and 6M + cost

> **Bottom line** — *Preta Desert arm exposure (6M vs 3M vs cost)* · kind `diagnostic` · verdict `measured`
> **Q:** How does the RL Preta lose its Snub-Nose PPC on Desert Mountain 2, and which exposure factor explains the 6M policy's lower loss rate?
> **A:** Two Snub-Nose hits from Princess at range 1-3 (77-81 %). 6M is shot at as often but shows its left side more and is hit a second time less (0.40 vs 0.47): mixed factors. 6M plus cost parks adjacent and is hit more.

Date: 2026-12-08 · Status: **concluded 2026-12-08 — not one factor**: the arm is Princess's Snub-Nose (77–81 % of the
losses); 6M loses it less because fewer games take a right-arm hit at all (it presents its left side: 27–47 % of the
volleys against 9–15 %, and is a little harder to hit) and a first hit is less often followed by the second that takes
the arm (0.36–0.44 against 0.47–0.48); not shot at less. The cost arm parks adjacent and still (64 % of rounds), facing
Princess, and is hit more and followed up faster. Rule: budget mixed over rounds 1–40 / k over 1–15 (window-dependent),
cost k. Design committed (`b0e1de5`) before any quoted game.
Git: megamek-gym branch `preta-arm-exposure` off master `0dd86a0`; games played in a clean worktree at that commit
(sim = master's: differs from the checkpoints' deploy `3a162de` only in Princess's sprint, off in these configs, and
opt-in observation switches). Compiled pathfinder built into a scratch dir, fingerprint `f57cc0dd3a1bc2bc` (= the box's).
megamek: not used (no JVM). Workstation, ≤ 4 processes, one torch thread each, main checkout's venv interpreter.

## Question

BACKLOG row "Preta Desert arm exposure: 6M vs 3M vs cost" (proposed by the [Preta Desert stand](2026-12-08-preta-desert-stand.md)).
In the Preta C-PRT-O mirror on Desert Mountain 2 the standoff follows the RL unit losing its right-arm Snub-Nose PPC; by
round 15 `sb1202` (3M) has lost it in 23.8 % of games, `b6m` (6M) in 13.2 %, `tc02x6m` (6M + `time_cost` 0.2) in 27.1 % [C].
How is it lost, and which factor of the exposure decomposition — shots taken, hit rate, location share, losses per hit —
carries the 6M policy's lower rate and the cost arm's return to the 3M rate? 6M gave this cell +18.5 W − L [C]; whether
the gain is "learned to protect the arm" (a movement behaviour, as in [Woodland](2026-12-03-preta-arm-loss-and-cap.md):
harder to hit, not shot at less) says whether it should carry to other cells, an input to the user's open budget decision.

Facts (rules, not measurements): the Preta's right arm is 13 armor + 7 structure = 20 points; Princess's Preta fires a
Snub-Nose PPC (10 / 8 / 5 damage to 9 / 13 / 15 hexes, no range modifier inside 9) and a head Light PPC (5 damage, ranges
6 / 12 / 18, minimum range 3), and kicks / punches at range 1. Unlike the Hunchback's AC/20 in Woodland, no single hit
takes the arm: at ≤ 9 hexes two Snub-Nose hits do, at 10–13 three. So k (losses per right-arm hit) carries prior damage
and range-dependent damage here, not ~1.

## Design

Checkpoints (`latest.pt`): `cnn-mir-preta-desert-sb1202__{9401,9402}` (3M baseline), `cnn-mir-preta-desert-b6m__{9401,9402}`
(6M), `cnn-mir-preta-desert-tc02x6m-ds1206__{9401,9402}` (6M + `time_cost` 0.2; box queue `runs/queue__20261207_171857`).
Env seeds 1–1,000 each, greedy, cap 40: `tools/analysis/weapon_loss.py run --num-games 1000 --seed-base 1` (default
weapon = the RL unit's first, the Snub-Nose). Six runs, 6,000 games.

**Gate before any reading**: every game equals the stored `loss_anatomy.py run` record of the same checkpoint and seed
(`runs/analysis/desert_standoff_1208/rec/` for `b6m` / `tc02x6m`, `runs/analysis/loss_anatomy_1204/rec/` for `sb1202`) in
outcome, rounds, start hexes and the whole round series (`runs/analysis/preta_arm_1208/scripts/gate.py`, gitignored). A mismatch stops the reading. A 30-game
smoke of the gate on `b6m` 9401 (0 mismatches; 4 Snub-Nose losses seen, nothing else read) was run before this design was
written.

### Measures (window: rounds 1–40, the Snub-Nose loss = weapon destroyed, its location destroyed or breached)

- **M1 cause**: losses by source (Princess's Snub-Nose / Light PPC / physical / fall / other) and mechanism (`arm`,
  `transfer`, `critical`, `other`); loss round; the arm's armor / structure before the taking hit.
- **M2 decomposition**: L = Snub-Nose losses to Princess's weapon fire per game = S × h × q × k, over the at-risk shots
  (every shot of Princess's weapons at the RL unit in rounds while its Snub-Nose is intact): S = at-risk shots per game,
  h = hit rate, q = share of hits on the right arm, k = losses per right-arm hit. For each comparison, the share of
  log(L_a / L_b) each factor carries: **budget** = `sb1202` vs `b6m`, **cost** = `tc02x6m` vs `b6m`. Pooled per arm over its
  two seeds; also per seed pair (2 × 2 pairs per comparison). Also per weapon (Snub-Nose, Light PPC) and in a rounds 1–15
  window (the stand entry's class window).
- **M3 what each factor is made of** (descriptive, not in the rule): S = intact rounds per game × at-risk shots per intact
  round, and the RL unit's own shots at Princess per game while intact (if both sides' shots fall together, it is
  disengagement, not protection); h by the to-hit number's parts on the at-risk shots: the RL unit's movement modifier (from
  hexes moved / jump), partial cover, Princess's own movement modifier, range / minimum range, the rest (heat, prone,
  other); k by the damage of the hits on the arm (range bracket of the Snub-Nose) and the arm's state before the taking hit.
- **M4 dice check**: right-arm hits observed / expected (Σ P(hit | to-hit) × P(right arm | table) over the at-risk shots),
  per arm.

## Predictions (committed)

- M1: Princess's Snub-Nose takes ≥ 2/3 of the losses (70 %); the modal mechanism is `arm` after a prior hit (60 %).
- M2 budget: h carries ≥ 50 % (40 %), S ≥ 50 % (35 %), mixed / q / k (25 %). (The BACKLOG row's guess: `b6m` takes as
  many shots at higher to-hit numbers, 55 %.)
- M2 cost: S carries ≥ 50 % (45 %), h ≥ 50 % (35 %), else (20 %).
- M4: observed / expected within 0.8–1.25 on every arm (75 %).

## Decision rule

1. **Cause**: Princess's Snub-Nose ≥ 2/3 of the losses → "the arm is Princess's Snub-Nose"; else the largest classes named.
2. **Budget**, pooled: the factor with ≥ 50 % of log(L_sb1202 / L_b6m) names the mechanism: S → **"shot at less"**
   (exposure count), h → **"harder to hit"** (the Woodland mechanism), q → **"side presented"**, k → **"damage per hit /
   prior damage"**; no factor ≥ 50 % → **mixed**, shares reported. The named factor must point the same way (L_b6m lower
   through that factor) on ≥ 3 of the 4 seed pairs, else **seed-split**.
3. **Cost**: the same on log(L_tc02x6m / L_b6m).
4. **Window**: if the factor the rule names in rounds 1–15 differs from rounds 1–40, the verdict is reported as
   **window-dependent** with both.
5. **Dice**: M4 within 0.8–1.25 on every arm → losses are dice on the measured exposure; outside → named.
6. **Reading for the budget decision**: budget = "harder to hit" (or "side presented") → "learned to protect the arm by
   movement", the Woodland mechanism; it is a behaviour about the opponent's main gun that can carry to other cells where
   losing a main-gun limb decides games. "Shot at less" → split by M3: if the RL unit's own shots fall about as much
   (within ±1/3 of the S ratio) → **disengagement**, not protection; else **protection by exposure count**.

## Runs

Workstation, 2026-12-08, worktree `/tmp/claude-1000/s/545906844331/scratchpad/preta-arm/wt` at `b0e1de5` (= master
`0dd86a0` + this entry; tree under `megamek_gym/` = master's), compiled pathfinder `f57cc0dd3a1bc2bc`,
`MEGAMEK_EXPECT_COMPILED_PATHFIND=1`, 4 processes, one torch thread each, main checkout's venv interpreter. No JVM.

- 6 × `weapon_loss.py run --num-games 1000 --seed-base 1` (cap 40, `train`): all exit 0, 5.2 min wall.
- **Gate: passed.** All 6,000 games equal the stored `loss_anatomy.py` records (`desert_standoff_1208/rec/` for `b6m` /
  `tc02x6m`, made on `cdd8675`; `loss_anatomy_1204/rec/` for `sb1202`) in outcome, rounds, start hexes and round series:
  0 mismatches. So master's tree plays the games the close-out and the stand entry read, which that close-out's gate tied
  to the checkpoints' sim. The stand entry's "lost by round 15" shares come out again: 23.8 / 13.3 / 27.1 (there 23.8 /
  13.2 / 27.1, read from the round series' usable-weapon field).
- Records and scripts (gitignored): `runs/analysis/preta_arm_1208/` — `run_<arm>_<seed>.json.gz`, `scripts/gate.py`,
  `scripts/read.py` (M1–M4; `read.txt`, `read.json`), `scripts/ksplit.py` and `scripts/perseed.py` (the k split and per-seed
  readings, not pre-registered; `ksplit.txt`, `perseed.txt`), `jobs.txt`.

Every number below is measured here unless marked [C] (carried over from the entries named).

## Results

### M1 cause (rounds 1–40, two seeds pooled, 2,000 games per arm)

| Arm | lost by r40 / by r15 | Princess's Snub-Nose | Light PPC | falls | physical | mechanism arm / transfer / critical | arm before the taking hit 3/7 · 0/5 · 8/7 · 13/7 | taking shot at range 1 / 3 / 4–5 | median round |
|---|---|---|---|---|---|---|---|---|---|
| `sb1202` | 27.0 / 23.8 % | **414 (77 %)** | 108 | 16 | 1 | 352 / 99 / 88 | 314 · 115 · 55 · 51 | 246 / 196 / 66 | 10 |
| `b6m` | 19.2 / 13.3 % | **302 (79 %)** | 69 | 11 | 1 | 253 / 69 / 61 | 216 · 84 · 47 · 34 | 198 / 72 / 87 | 12 |
| `tc02x6m` | 28.2 / 27.1 % | **460 (81 %)** | 96 | 9 | 0 | 389 / 102 / 74 | 340 · 110 · 50 · 65 | 534 / 11 / 6 | 9 |

The usual loss is the second Snub-Nose hit on the right arm (3 armor / 7 structure left after one 10-point hit), at range
1–3. Physical attacks take almost none of the arms. The 6M policy's advantage shrinks after round 15 (r40: 0.71 of
`sb1202`'s rate; r15: 0.56).

### M2 decomposition (L = losses to Princess's weapon fire per game; at-risk = her Snub-Nose + Light PPC shots while the RL Snub-Nose is intact)

| Arm (pooled) | L r40 | S | h | q | k | intact rounds × shots / round | RL's own shots / game | obs / exp RA hits (M4) |
|---|---|---|---|---|---|---|---|---|
| `sb1202` | 0.261 | 17.55 | 0.424 | 0.139 | 0.253 | 13.8 × 1.27 | 20.3 | 1.005 |
| `b6m` | 0.186 | 17.28 | 0.395 | 0.124 | 0.219 | 15.6 × 1.11 | 21.7 | 1.044 |
| `tc02x6m` | 0.278 | 16.20 | 0.461 | 0.138 | 0.269 | 11.3 × 1.44 | 18.4 | 1.027 |

Per seed (r40): L `sb1202` 0.272 / 0.250, `b6m` 0.211 / 0.160, `tc02x6m` 0.279 / 0.277; h 0.428 / 0.419, 0.399 / 0.392,
0.463 / 0.460; q 0.138 / 0.139, 0.134 / 0.115, 0.140 / 0.136; k 0.263 / 0.244, 0.234 / 0.202, 0.266 / 0.272.

Share of the log ratio per factor:

| Comparison | window | log ratio | S | h | q | k | seed pairs (4) |
|---|---|---|---|---|---|---|---|
| budget `sb1202` / `b6m` | r1–40 | 0.341 | 5 % | 20 % | 32 % | **43 %** | k 26–49 %, q 13–43 %, h 15–30 %; no factor ≥ 50 % on any pair |
| budget | r1–15 | 0.573 | 12 % | 13 % | 23 % | **53 %** | k 47–57 % (≥ 50 % on 3 / 4), positive on 4 / 4 |
| cost `tc02x6m` / `b6m` | r1–40 | 0.405 | −16 % | 38 % | 27 % | **51 %** | k 47–55 %, positive on 4 / 4; h 29–53 % |
| cost | r1–15 | 0.720 | 9 % | 21 % | 16 % | **54 %** | k 53–57 %, positive on 4 / 4 |

**M3, h** (mean to-hit number of the at-risk shots below 13, and its parts beyond gunnery 4):

| Arm | to-hit | RL movement modifier | Princess's movement | range / min. range | cover | heat | prone | rest |
|---|---|---|---|---|---|---|---|---|
| `sb1202` | 8.08 | 1.05 | 1.90 | 1.06 | 0.07 | 0.02 | −0.03 | 0.00 |
| `b6m` | 8.27 | **1.23** | 1.91 | 1.07 | 0.07 | 0.02 | −0.02 | 0.01 |
| `tc02x6m` | 7.78 | **0.29** | 1.93 | 1.46 | 0.09 | 0.02 | −0.03 | 0.01 |

The to-hit difference is the RL unit's own movement modifier (budget +0.18; cost −0.94, partly offset by +0.39 of the Light
PPC's minimum-range penalty at range 1). The parts add up to the logged to-hit number (rest ≤ 0.01).

**M3, k** (pre-registered: damage of the arm hits and the arm's state before the taking hit): neither moves. Share of
10-point hits on the arm 61 / 60 / 65 % (the rest 5-point Light PPC hits; two 8-point Snub-Nose hits from beyond 9 hexes, both
`sb1202`), arm state before the taking hit 3/7 in 58 / 56 / 60 %. **Not pre-registered — what k is made of**
(`ksplit.py`, `perseed.py`): the chance of losing the arm given the number of arm hits is the same in every arm (two hits:
0.63 / 0.61 / 0.67; three: 0.98 / 0.99 / 0.96), so k measures how often arm hits come in pairs in the same game:

| Arm, seed | games with ≥ 1 RA hit (intact) | P(≥ 2 \| ≥ 1) | median rounds 1st → 2nd hit | at-risk volleys on the left / front table | RL stood still / adjacent (intact rounds) |
|---|---|---|---|---|---|
| `sb1202` 9401 / 9402 | 0.660 / 0.653 | 0.480 / 0.467 | 3 | 14.8 / 69.0 · 9.3 / 82.0 % | 9 / 38 · 11 / 39 % |
| `b6m` 9401 / 9402 | 0.591 / 0.561 | 0.435 / 0.355 | 4 | 26.6 / 66.4 · 46.7 / 46.5 % | 10 / 30 · 22 / 41 % |
| `tc02x6m` 9401 / 9402 | 0.660 / 0.648 | 0.495 / 0.474 | 2 | 1.4 / 94.4 · 14.5 / 82.4 % | 64 / 70 · 64 / 73 % |

After a single arm hit the game goes on to a win more often under `b6m` (587 of 673 such games against 509 of 654 for
`sb1202`) and the left table's share rises further (35 → 40 % before / after the first hit; `sb1202` 11 → 15 %).

### Decision rule: which branches fired

1. **"The arm is Princess's Snub-Nose"**: 77 / 79 / 81 % ≥ 2/3.
2. **Budget, rounds 1–40: mixed** (k 43, q 32, h 20, S 5 %; no factor ≥ 50 % on any seed pair).
3. **Cost: k** (51 % over rounds 1–40, 54 % over 1–15; same direction on 4 / 4 seed pairs). Its pre-registered name,
   "damage per hit / prior damage", is wrong on M3: damage per hit and the arm's prior state do not move; k is the
   follow-up hit (P(≥ 2 | ≥ 1), sooner: median 2 rounds against 4).
4. **Window-dependent** for the budget: mixed over rounds 1–40, k (53 %) over 1–15 (≥ 50 % on 3 of 4 seed pairs, the
   fourth 47 %).
5. **Dice**: observed / expected arm hits 1.005 / 1.044 / 1.027, inside 0.8–1.25: the losses are dice on the measured
   shots' to-hit numbers and tables.
6. **Budget reading**: neither "harder to hit" (h 13–20 %) nor "shot at less" (S 5–12 %); the RL unit's own shots rise
   (20.3 → 21.7 a game), so not disengagement. The parts that carry it are both movement: the side presented (q) and the
   follow-up (k), the latter itself made of side presented and game end.

Predictions: M1 Snub-Nose ≥ 2/3 (70 %) right, modal mechanism `arm` after a prior hit (60 %) right. M2 budget: mixed /
q / k (25 %) right; h (40 %) and the BACKLOG row's "as many shots at higher to-hit numbers" (55 %) wrong in their
emphasis: as many shots, a slightly higher to-hit number, but the side presented and the follow-up matter more. M2 cost:
S (45 %) wrong — the cost arm takes *fewer* at-risk shots (they stop when the arm goes); "else" (20 %) right. M4 (75 %)
right.

## Conclusion

**On Desert Mountain 2 the RL Preta's Snub-Nose goes to two Snub-Nose hits from Princess's Preta at range 1–3** (77–81 %
of the losses to her Snub-Nose, the rest mostly her Light PPC; kicks and punches almost never), and the dice give it at
the rate the measured shots predict. **The 6M policy loses it less often without being shot at less**: it takes as many of
her shots (17.3 a game against 17.6) and fires more of its own, but it turns its left side to her (left-table volleys
27–47 % against 9–15 %), moves a little more (movement modifier +0.18), so fewer games take an arm hit at all (0.58 against
0.66), and a first arm hit is less often followed by the second (0.40 against 0.47), partly because those games end in a
win first. This is not the Woodland mechanism (there the information arms were harder to hit, h 60–80 % [C]); it is a
movement behaviour of the same kind — where to stand and which side to show — but carried by facing, and its size differs
between the two 6M seeds (left table 27 vs 47 %, L 0.21 vs 0.16). **The 6M + cost policy takes it back by parking**: it
stands adjacent and still in about two thirds of the rounds while its gun is intact (the 3M / 6M policies 9–22 % still),
facing Princess, so her shots hit more often (movement modifier 0.29 against 1.23), and a second arm hit follows within
about two rounds. Its haste is a slugging posture, not more exchanges.

For the budget decision: the 6M gain in this cell is partly "learned to protect the arm" — by facing and follow-up, not by
range — so it is a behaviour that can carry to other cells where a main gun sits in one side's limb or torso (it is about
the RL unit's own layout and the opponent's arc, both rules facts), but the evidence is one cell and two seeds that differ
by a factor 1.8 in the facing share; what carries is a hypothesis, not shown here.

## Next steps

Proposed as BACKLOG rows (not started):

1. **Preta Desert facing: deliberate or geometry?** Whether `b6m`'s left-side presentation is a choice (end facing relative
   to the bearing to Princess, conditioned on arm damage and on the hex) or follows from where it stands (the ridge's
   approach angles). Offline from these records (`rounds_fire` has facing, positions), ~30 min, workstation.
2. **Does the 6M facing behaviour exist in other one-armed-gun cells?** The same `weapon_loss.py` reading on `b6m` vs
   `sb1202` of a cell whose main gun sits in one limb (Hunchback's AC/20 in the right torso, where 6M checkpoints exist),
   eval-only, < 1 h. Tests the "carries" hypothesis above.
3. **The cost arm's adjacent parking and melee**: `tc02x6m` spends 70 % of its intact rounds adjacent to Princess — the
   range where kicks and punches are available; a learned melee step would act in exactly these rounds. Input for the
   melee step design (`docs/melee-step-design.md`), no run.
