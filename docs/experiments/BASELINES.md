# Baselines: the recipe in every fair fight

The standing scoreboard: what the current training recipe achieves against Princess, unit by unit
and board by board, measured the same way every time. When the recipe changes (firing control,
starting-location variety, self-play, a new observation feature), rerun the same pairings and add
a column — the point of this page is that the numbers never get lost in a dated entry.

Measurement protocol (fixed; the numbers are only comparable if it stays fixed):

- **Mirror match** (`rl_unit == opponent_unit`), 1v1, sim backend, Princess opponent, 40-round cap,
  N/S deployment zones (`deploy_axis: ns`; the E/W variant below is a separate measurement) with
  `randomize_start: true`, seed 9401, 3M steps (38 envs × 128 steps × 616
  updates). Config per pairing: `configs/mirror_survey/<unit>_<board>.yaml`; queue
  `configs/queue_mirror_survey.yaml`. From the `632bfc5` column on: `cover_requires_los: true` and the
  default opponent start zones (`exclude_passive_opponent_starts`), configs
  `configs/scoreboard_retrain/`; every column names the sim commit it was trained and measured on.
- **Greedy win %** = mean of two `eval.py --deterministic --num-episodes 1000` runs (eval seeds 1
  and 2) on the run's final checkpoint; draw and loss shares over the 2,000 games. One training seed
  per pairing, so the per-cell noise is the ~2-point seed spread measured on the Woodland Trebuchet
  (81.2 ± 1.9 over three seeds) plus ~1 point of eval noise.
- Regenerate the tables from the records with `poetry run python tools/analysis/survey_table.py`
  (reads `runs/cnn-mir-<unit>-<board>-reach__9401__*/`; the checkpoints live on the box and are
  synced home by `sync_runs.py`). Since 2026-12-06 every cell also gives **W − L** (wins minus losses, points
  of the eval games), and on Desert Mountain 2 the share of the draws in which **Princess is parked** out of sight
  (class P at the cap, measured on the run's own checkpoint: `--parked <weapon_loss.py run records>`; "parked not
  measured" without one); `--seed 9401,9402` adds a table pooled over the seeds (user decision 2026-12-06,
  [entry](2026-12-06-parked-draws-and-sw-corner.md)).

**Opponent start zones changed 2026-11-25** (`exclude_passive_opponent_starts`, default true; corrected the same day to per-strip lists): the opponent no longer deploys on the Downtown south cul-de-sac starts from which the sim's Princess never comes to the fight. Every cell on this page below the `632bfc5` section was trained and measured on the old zones (that section trains and evaluates on the new ones). The start distribution changed then for five Downtown cells (opponent zone 19–22 hexes → Hunchback 13, Trebuchet 14, Preta 15, Jenner 20, Locust 17); the UrbanMech Downtown cell and every other cell deployed as before, seed for seed. Today's default (south) zones, after the lists were re-measured on 2026-12-06 and with Java's Princess on 2026-12-16 ([entry](2026-12-16-recollect-p6-passive-starts.md)): Hunchback 13, Trebuchet 14, Preta 16, UrbanMech 15, Jenner 22 and Locust 19 (nothing cut); every other board as before. A checkpoint's own config (no key) evaluates with the switch off; `survey_table.py` marks cells evaluated on changed (†), mixed (‡) or the first, pooled lists (§, evals between `44d9392` and the fix) ([entry](2026-11-25-passive-opponent-starts.md), addendum).

How board-specific these numbers are: each checkpoint evaluated on the other four boards loses 22
points on average (own-board mean 69.6 vs off-board 47.3; Downtown and Desert nearly disjoint from
the flat boards) — [2026-11-14-cross-board-transfer.md](2026-11-14-cross-board-transfer.md), tables
from `tools/analysis/transfer_table.py`. A multi-board recipe gets its own column here.

## Reach-on recipe + `cover_requires_los`, sim `39f3d84` (2026-12-04, `docs/experiments/2026-12-02-open-board-retrain-1202.md`)

**The scoreboard on the deployed sim: every open-board and BattleForce 2 cell on one sim.** Recipe = the `632bfc5`
column's, unchanged (`configs/open_board_retrain_1202/`, `exp_name: cnn-mir-<unit>-<board>-sb1202`). Box queue
`runs/queue__20261202_180125` (153 / 153 entries ok), run commits `f4e75bf` (eight first-fill runs) and `609ff52`
(the rest and every eval), both `megamek_gym/` = sim `39f3d84` (`git diff 381d7bc..609ff52 -- megamek_gym/
train_ppo.py eval.py train_queue.py` empty), `dirty: false`, compiled. Seeds 9401 and 9402 per cell; the cell value is
the **two-seed mean**. BattleForce 2 from the `sb1130` section below (same sim, deploy head `381d7bc`); Downtown
not retrained: its `632bfc5` cells (section further below, an older sim) remain the latest record, "held".

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Open-board mean | BattleForce 2 (`sb1130`) |
|---|---|---|---|---|---|---|
| Locust LCT-1V | **76.6** (−0.4) | 52.3 / 69.6‡ | **80.7** (+1.4) | **79.3** (−1.9) | 74.4 | 77.0 |
| Jenner JR7-D | **77.3** (+2.9) | **62.3** (+0.4) | **66.5** (−0.9) | **64.3** (−0.4) | 67.6 | 72.4\* |
| Preta C-PRT-O Invictus | **81.0** (−1.7) | **64.0** (−1.4) | **81.0** (+0.2) | **81.1** (−0.1) | 76.8 | 88.3 |
| Trebuchet TBT-5S | **86.7** (+0.1) | **75.6** (+0.8) | **80.9** (−1.1) | **84.7** (+2.6) | 82.0 | 87.8 |
| Hunchback HBK-4G | **78.4** (+0.3) | **56.6** (−1.8) | **78.8** (+0.9) | **80.3** (+1.9) | 73.5 | 81.0 |
| UrbanMech UM-R60 | **77.5** (+1.8) | **54.1** (+3.4) | **70.2** (−1.2) | **74.1** (+1.5) | 69.0 | 79.2 |
| Mean | 79.6 | 62.3 | 76.3 | 77.3 | **73.9** | 80.9 |

Two-seed means; Δ against the `7830c0d` (`sb1129`) cell in brackets. **Every cell holds** (|Δ| < T = 4.0, from 46
seed pairs of both retrains: s = 1.51) **except ‡ Locust Desert: seed-sensitive in both retrains** (|9401 − 9402| >
10; four runs 56.1 / 39.7 / 52.3 / 69.6, the low runs drawing 36–52 %, an evasion mode of the agent): both seeds shown,
**no single value; do not compare against it**. Open-board mean 73.9 counts its two-seed mean (61.0); without it 74.4
over 23 cells (74.1 on `7830c0d`). \* BattleForce 2 Jenner *changed* against `632bfc5` (see its section). No open-board
cell under 50 %. Draw shares ≥ 5 points away from `sb1129`: Locust Desert (the seed swap) and Hunchback Desert (22.9
→ 28.0 %). **Desert Mountain 2 draws of the slow units** (UrbanMech 33 %, Hunchback 28 %) are a mutual stand at one
ridge: Princess parks at (4,3) south of the level-6 ridge (3,2)–(4,2) from round ~11–30 to the cap, the agent stays
at the north edge, no line of sight, mostly never met (replays in the entry). Whether Java's Princess parks there too
is unchecked. *(2026-12-04: checked. Java's Princess parks there too: 32 / 32 Java games, and the sim picks
Java's move on 1,246 / 1,246 Java decisions ([parking](2026-12-04-desert-princess-parking.md)).)* *(2026-12-06, user
decision: the tables below label each Desert cell's draws by their measured Princess-parked share — UrbanMech 75 %,
Hunchback 57 %, Preta 48 % — and give W − L beside every win %; no change to the recipe, the incentives or the round
cap. Read the Desert cells by W and W − L. The parked standoff is not a success: a real solution is being scoped
([entry](2026-12-06-parked-draws-and-sw-corner.md)).)*

### Asymmetric pairings (Woodland, seeds 9501–9503)

| Pairing | 9501 | 9502 | 9503 | Mean | W / L / D % | `sb1129` | Δ |
|---|---|---|---|---|---|---|---|
| Preta vs Hunchback (`cnn-preta-hb-reach-pr1201`, same recipe) | 82.65 | 80.80 | 83.00 | **82.15** | 82.2 / 9.3 / 8.6 | 82.42 | −0.3 |
| Hunchback vs Preta, reverse (`cnn-hb-preta-reach-sb1202`) | 97.15 | 97.25 | 96.15 | **96.85** | 96.8 / 2.7 / 0.5 | 96.87 | −0.0 |

Preta vs Hunchback with opponent information on the same sim: predicted reply 88.8, the Princess-reply oracle 91.2
(`docs/experiments/2026-12-01-pred-reply-arm.md`).

Tables below regenerated 2026-12-06 with `poetry run python tools/analysis/survey_table.py --suffix sb1202 --seed 9401,9402 --boards woodland,desert,grass,grassew --parked runs/analysis/cap80_1204/rec --cap80 runs/analysis/cap80_1204/rec` (user decision 2026-12-06: W − L beside the win %, the Desert Mountain 2 draws labelled by their measured "Princess parked" share; [entry](2026-12-06-parked-draws-and-sw-corner.md)). Win %, draws and rounds are the tables' of 2026-12-04 unchanged (one row mean: UrbanMech 9402 69.0 → 68.9, the tool's rounding of 68.95). **Cap-80 reading** (added 2026-12-06, eval-only; the recipe, the training / eval round cap and the win % column are unchanged): the table after the notes gives every cell's change from a 40- to an 80-round cap on the same per-seed games (ΔW / Δ(W−L)), and a cell of the main tables carries "cap 80: …" only where that moves it by ≥ 2 points (a cell's seed-to-seed sd ≈ 1.5) — UrbanMech Grasslands N/S and E/W, Preta Woodland and Grasslands E/W pooled, Locust Desert per seed; the Preta cells' net change is ≈ 0 (the extra decided games split between wins and losses). Measured for all 48 `sb1202` checkpoints and the 12 BattleForce 2 `sb1130` ones (table in that section); not measured: Preta vs Hunchback (`pr1201`; a played-on reading of its draws is in [2026-12-03-preta-arm-loss-and-cap.md](2026-12-03-preta-arm-loss-and-cap.md)), Downtown ([entry](2026-12-06-obs-los-gap-and-cap80-column.md)).

Seeds 9401 + 9402 (evals pooled):

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Mean |
|---|---|---|---|---|---|
| Locust LCT-1V | **76.6** (0 % d, 13 r; W−L +53.6) | **52.3 / 69.6** (seed-split: per-seed tables) | **80.7** (1 % d, 16 r; W−L +62.1) | **79.3** (1 % d, 17 r; W−L +59.4) | 74.4 |
| Jenner JR7-D | **77.3** (2 % d, 9 r; W−L +56.8) | **62.3** (2 % d, 24 % parked, 13 r; W−L +26.6) | **66.5** (2 % d, 13 r; W−L +34.6) | **64.3** (2 % d, 13 r; W−L +30.5) | 67.6 |
| Preta C-PRT-O Invictus | **81.0** (4 % d, 21 r; W−L +66.4; cap 80: W +2.2, W−L -0.1) | **64.0** (21 % d, 48 % parked, 20 r; W−L +48.8) | **81.0** (3 % d, 20 r; W−L +65.5) | **81.1** (4 % d, 20 r; W−L +66.1; cap 80: W +2.1, W−L +0.6) | 76.8 |
| Trebuchet TBT-5S | **86.7** (2 % d, 7 r; W−L +75.1) | **75.6** (6 % d, 18 % parked, 9 r; W−L +57.1) | **81.0** (3 % d, 7 r; W−L +64.6) | **84.7** (2 % d, 9 r; W−L +71.8) | 82.0 |
| Hunchback HBK-4G | **78.4** (2 % d, 7 r; W−L +59.2) | **56.6** (28 % d, 57 % parked, 18 r; W−L +41.3) | **78.8** (2 % d, 9 r; W−L +59.6) | **80.3** (1 % d, 11 r; W−L +62.1) | 73.5 |
| UrbanMech UM-R60 | **77.5** (5 % d, 13 r; W−L +60.2) | **54.1** (33 % d, 75 % parked, 21 r; W−L +41.5) | **70.2** (11 % d, 17 r; W−L +51.6; cap 80: W +4.7, W−L +2.0) | **74.1** (10 % d, 18 r; W−L +58.0; cap 80: W +3.2, W−L +1.1) | 69.0 |
| Mean | 79.6 | 62.3 | 76.3 | 77.3 | 73.9 |

Seed 9401:

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Mean |
|---|---|---|---|---|---|
| Locust LCT-1V | **77.5** (0 % d, 13 r; W−L +55.5) | **52.3** (36 % d, 9 % parked, 30 r; W−L +40.4; cap 80: W +15.1, W−L +12.2) | **79.7** (1 % d, 16 r; W−L +60.3) | **80.1** (1 % d, 17 r; W−L +60.9) | 72.4 |
| Jenner JR7-D | **77.3** (2 % d, 9 r; W−L +57.2) | **60.3** (2 % d, 24 % parked, 13 r; W−L +22.6) | **67.8** (2 % d, 13 r; W−L +37.2) | **62.3** (2 % d, 12 r; W−L +26.6) | 66.9 |
| Preta C-PRT-O Invictus | **80.7** (5 % d, 21 r; W−L +66.2; cap 80: W +2.2, W−L -0.7) | **63.9** (21 % d, 49 % parked, 20 r; W−L +48.6) | **81.2** (3 % d, 20 r; W−L +65.5) | **80.1** (4 % d, 20 r; W−L +63.9) | 76.5 |
| Trebuchet TBT-5S | **87.0** (2 % d, 7 r; W−L +75.8) | **75.6** (6 % d, 17 % parked, 9 r; W−L +57.5) | **81.8** (3 % d, 7 r; W−L +66.3) | **84.6** (2 % d, 10 r; W−L +71.7) | 82.2 |
| Hunchback HBK-4G | **78.3** (2 % d, 7 r; W−L +58.9) | **58.3** (27 % d, 59 % parked, 18 r; W−L +43.7) | **78.3** (2 % d, 9 r; W−L +58.7) | **79.8** (2 % d, 11 r; W−L +61.4) | 73.7 |
| UrbanMech UM-R60 | **78.0** (5 % d, 13 r; W−L +61.4) | **54.1** (33 % d, 76 % parked, 21 r; W−L +41.6) | **70.8** (11 % d, 17 r; W−L +52.9; cap 80: W +5.0, W−L +2.5) | **73.1** (10 % d, 20 r; W−L +56.6; cap 80: W +3.8, W−L +1.7) | 69.0 |
| Mean | 79.8 | 60.8 | 76.6 | 76.7 | 73.5 |

Seed 9402:

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Mean |
|---|---|---|---|---|---|
| Locust LCT-1V | **75.7** (0 % d, 13 r; W−L +51.8) | **69.6** (6 % d, 19 % parked, 22 r; W−L +45.1; cap 80: W +2.7, W−L +2.0) | **81.6** (1 % d, 17 r; W−L +64.0) | **78.6** (1 % d, 16 r; W−L +58.0) | 76.4 |
| Jenner JR7-D | **77.3** (2 % d, 9 r; W−L +56.4) | **64.3** (2 % d, 25 % parked, 13 r; W−L +30.7) | **65.2** (2 % d, 13 r; W−L +32.0) | **66.3** (2 % d, 15 r; W−L +34.4) | 68.3 |
| Preta C-PRT-O Invictus | **81.2** (4 % d, 21 r; W−L +66.5; cap 80: W +2.2, W−L +0.5) | **64.1** (21 % d, 47 % parked, 20 r; W−L +49.0) | **80.8** (4 % d, 19 r; W−L +65.6) | **82.2** (4 % d, 21 r; W−L +68.3; cap 80: W +2.6, W−L +1.1) | 77.1 |
| Trebuchet TBT-5S | **86.4** (2 % d, 7 r; W−L +74.5) | **75.5** (6 % d, 19 % parked, 9 r; W−L +56.6) | **80.0** (3 % d, 8 r; W−L +62.9) | **84.8** (2 % d, 9 r; W−L +72.0) | 81.7 |
| Hunchback HBK-4G | **78.5** (3 % d, 7 r; W−L +59.5) | **55.0** (29 % d, 55 % parked, 17 r; W−L +38.9) | **79.2** (2 % d, 9 r; W−L +60.5) | **80.8** (1 % d, 12 r; W−L +62.8) | 73.4 |
| UrbanMech UM-R60 | **76.9** (5 % d, 13 r; W−L +59.0) | **54.0** (33 % d, 74 % parked, 21 r; W−L +41.3) | **69.7** (11 % d, 17 r; W−L +50.4; cap 80: W +4.4, W−L +1.5) | **75.2** (9 % d, 17 r; W−L +59.4; cap 80: W +2.7, W−L +0.5) | 68.9 |
| Mean | 79.3 | 63.8 | 76.1 | 78.0 | 74.3 |

Zones: † every eval on changed opponent zones (exclude_passive_opponent_starts cut hexes); ‡ evals on different zones mixed in the cell; § zones not recorded (eval made with the first, pooled lists, 44d9392 until the per-strip fix). No marker: the pre-filter zones.

W−L: wins minus losses, points of the eval games. Desert Mtn 2 draws: "N % parked" = share of the run's draws in which Princess is parked out of sight (class P at the cap: over rounds 31–40 line of sight in ≤ 20 % of the rounds and her unit ending ≥ 80 % of them on the hex it began on; the cap-80 entry's classes, docs/experiments/2026-12-04-scoreboard-cap80.md), measured on the run's own checkpoint in per-seed greedy games (`weapon_loss.py run`, env seeds 1–1000, not the eval records' games) and pooled over the cell's seeds; "parked not measured": no such record for the run. Java's Princess parks on the same states (docs/experiments/2026-12-04-desert-princess-parking.md).

| Cap 80 − cap 40 (ΔW / Δ(W−L), points; draws at 80) | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W |
|---|---|---|---|---|
| Locust LCT-1V | +0.1 / +0.1 (1 % d) | **+15.1 / +12.2 (18 % d)** · **+2.7 / +2.0 (2 % d)** (per seed) | +0.4 / +0.2 (0 % d) | +0.5 / +0.1 (0 % d) |
| Jenner JR7-D | +0.1 / +0.1 (2 % d) | +0.2 / +0.1 (1 % d) | +0.1 / +0.1 (1 % d) | +0.1 / -0.1 (1 % d) |
| Preta C-PRT-O Invictus | **+2.2 / -0.1 (0 % d)** | +1.1 / +0.6 (20 % d) | +1.7 / +0.2 (0 % d) | **+2.1 / +0.6 (0 % d)** |
| Trebuchet TBT-5S | +0.1 / +0.1 (2 % d) | +0.1 / +0.0 (7 % d) | +0.1 / +0.0 (3 % d) | +0.0 / +0.0 (3 % d) |
| Hunchback HBK-4G | +0.1 / +0.1 (2 % d) | +1.3 / +0.8 (28 % d) | +0.1 / +0.1 (2 % d) | +0.0 / +0.0 (1 % d) |
| UrbanMech UM-R60 | +0.9 / -0.2 (3 % d) | +0.6 / +0.4 (34 % d) | **+4.7 / +2.0 (5 % d)** | **+3.2 / +1.1 (4 % d)** |

Cap 80 (eval-only reading, not the recipe): the same checkpoints' per-seed greedy games (`weapon_loss.py run`, env seeds 1–1000, played on to round 160 with the round feature at its training scale, `--round-feature train`; not the eval records' games) read at a 40- and an 80-round cap: ΔW = win points gained, Δ(W−L) = net change, pooled over the cell's seeds (docs/experiments/2026-12-04-scoreboard-cap80.md). In the main tables only where |ΔW| or |Δ(W−L)| ≥ 2 points ("cap 80: …"); every cell in the cap-80 table; "not measured": no such record for a run of the cell.

### Per pairing (`sb1202`)

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | W−L | Rounds | Zones |
|---|---|---|---|---|---|---|---|---|---|
| Locust / Woodland | `cnn-mir-locust-woodland-sb1202__9401__20261203_031059` | 6.5 | 128 | 46.2 | 77.4 / 77.6 | 1550 / 441 / 9 | +55.5 | 12.6 | old / old |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-sb1202__9401__20261203_183039` | 4.1 | 202 | 12.6 | 52.0 / 52.6 | 1046 / 238 / 716, 9 % parked | +40.4 | 30.4 | old / old |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-sb1202__9401__20261202_180132` | 9.7 | 85 | 50.6 | 79.0 / 80.4 | 1594 / 388 / 18 | +60.3 | 16.3 | old / old |
| Locust / Grasslands 32×17 E/W | `cnn-mir-locust-grassew-sb1202__9401__20261202_180126` | 9.7 | 86 | 48.0 | 81.0 / 79.2 | 1602 / 384 / 14 | +60.9 | 16.6 | old / old |
| Jenner / Woodland | `cnn-mir-jenner-woodland-sb1202__9401__20261203_102719` | 5.1 | 164 | 62.1 | 78.4 / 76.3 | 1547 / 403 / 50 | +57.2 | 8.6 | old / old |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-sb1202__9401__20261203_174436` | 4.3 | 193 | 44.9 | 58.9 / 61.7 | 1206 / 755 / 39, 24 % parked | +22.6 | 13.2 | old / old |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-sb1202__9401__20261203_020359` | 8.3 | 100 | 49.9 | 67.4 / 68.1 | 1355 / 610 / 35 | +37.2 | 13.2 | old / old |
| Jenner / Grasslands 32×17 E/W | `cnn-mir-jenner-grassew-sb1202__9401__20261202_180135` | 8.9 | 93 | 48.4 | 63.3 / 61.4 | 1247 / 714 / 39 | +26.6 | 12.2 | old / old |
| Preta / Woodland | `cnn-mir-preta-woodland-sb1202__9401__20261203_221249` | 3.9 | 211 | 61.7 | 80.0 / 81.3 | 1613 / 288 / 99 | +66.2 | 21.0 | old / old |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-sb1202__9401__20261203_222351` | 3.7 | 226 | 49.2 | 62.3 / 65.6 | 1279 / 307 / 414, 49 % parked | +48.6 | 20.4 | old / old |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-sb1202__9401__20261203_035732` | 6.9 | 120 | 61.5 | 82.1 / 80.3 | 1624 / 315 / 61 | +65.5 | 19.7 | old / old |
| Preta / Grasslands 32×17 E/W | `cnn-mir-preta-grassew-sb1202__9401__20261202_180144` | 7.8 | 106 | 61.9 | 79.4 / 80.8 | 1602 / 324 / 74 | +63.9 | 20.4 | old / old |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-sb1202__9401__20261204_011357` | 3.7 | 224 | 78.5 | 87.4 / 86.6 | 1740 / 225 / 35 | +75.8 | 6.7 | old / old |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-sb1202__9401__20261204_021650` | 3.6 | 233 | 64.9 | 74.2 / 76.9 | 1511 / 360 / 129, 17 % parked | +57.5 | 9.1 | old / old |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-sb1202__9401__20261203_034615` | 7.1 | 116 | 71.2 | 82.9 / 80.8 | 1637 / 311 / 52 | +66.3 | 7.3 | old / old |
| Trebuchet / Grasslands 32×17 E/W | `cnn-mir-treb-grassew-sb1202__9401__20261203_095522` | 7.6 | 109 | 76.1 | 85.4 / 83.8 | 1692 / 258 / 50 | +71.7 | 9.6 | old / old |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-sb1202__9401__20261204_024053` | 3.2 | 263 | 71.6 | 79.1 / 77.6 | 1567 / 389 / 44 | +58.9 | 7.2 | old / old |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-sb1202__9401__20261204_023455` | 3.3 | 255 | 52.4 | 58.5 / 58.1 | 1166 / 292 / 542, 59 % parked | +43.7 | 18.0 | old / old |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-sb1202__9401__20261203_110723` | 6.0 | 139 | 68.6 | 76.3 / 80.3 | 1566 / 392 / 42 | +58.7 | 9.0 | old / old |
| Hunchback / Grasslands 32×17 E/W | `cnn-mir-hbk-grassew-sb1202__9401__20261203_110357` | 7.3 | 114 | 72.9 | 79.6 / 80.1 | 1597 / 369 / 34 | +61.4 | 10.9 | old / old |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-sb1202__9401__20261204_045908` | 2.3 | 354 | 65.8 | 77.6 / 78.5 | 1561 / 334 / 105 | +61.4 | 12.9 | old / old |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-sb1202__9401__20261204_055236` | 2.2 | 370 | 39.6 | 53.8 / 54.5 | 1083 / 251 / 666, 76 % parked | +41.6 | 20.6 | old / old |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-sb1202__9401__20261203_153737` | 6.6 | 125 | 51.1 | 72.6 / 68.9 | 1415 / 357 / 228 | +52.9 | 17.1 | old / old |
| UrbanMech / Grasslands 32×17 E/W | `cnn-mir-urbie-grassew-sb1202__9401__20261203_171117` | 7.0 | 119 | 58.2 | 71.5 / 74.7 | 1462 / 329 / 209 | +56.6 | 19.6 | old / old |
| Locust / Woodland | `cnn-mir-locust-woodland-sb1202__9402__20261203_033235` | 6.7 | 124 | 46.4 | 73.5 / 77.9 | 1514 / 478 / 8 | +51.8 | 13.1 | old / old |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-sb1202__9402__20261203_190247` | 4.0 | 207 | 19.5 | 69.3 / 69.9 | 1392 / 489 / 119, 19 % parked | +45.1 | 21.7 | old / old |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-sb1202__9402__20261202_180135` | 9.2 | 90 | 49.1 | 81.3 / 81.9 | 1632 / 352 / 16 | +64.0 | 16.6 | old / old |
| Locust / Grasslands 32×17 E/W | `cnn-mir-locust-grassew-sb1202__9402__20261202_180129` | 9.5 | 87 | 48.0 | 78.9 / 78.2 | 1571 / 412 / 17 | +58.0 | 16.5 | old / old |
| Jenner / Woodland | `cnn-mir-jenner-woodland-sb1202__9402__20261203_102740` | 5.1 | 164 | 61.3 | 78.3 / 76.3 | 1546 / 418 / 36 | +56.4 | 8.7 | old / old |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-sb1202__9402__20261203_181453` | 4.5 | 184 | 45.7 | 66.7 / 62.0 | 1287 / 673 / 40, 25 % parked | +30.7 | 12.7 | old / old |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-sb1202__9402__20261203_020638` | 8.0 | 103 | 49.7 | 65.5 / 64.8 | 1303 / 663 / 34 | +32.0 | 13.4 | old / old |
| Jenner / Grasslands 32×17 E/W | `cnn-mir-jenner-grassew-sb1202__9402__20261202_180141` | 9.2 | 90 | 47.6 | 64.0 / 68.6 | 1326 / 639 / 35 | +34.4 | 14.6 | old / old |
| Preta / Woodland | `cnn-mir-preta-woodland-sb1202__9402__20261203_222311` | 4.1 | 204 | 61.5 | 81.4 / 81.1 | 1625 / 295 / 80 | +66.5 | 21.0 | old / old |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-sb1202__9402__20261203_225123` | 3.6 | 228 | 49.0 | 64.1 / 64.1 | 1282 / 301 / 417, 47 % parked | +49.0 | 20.2 | old / old |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-sb1202__9402__20261203_040532` | 6.9 | 120 | 61.5 | 82.3 / 79.4 | 1617 / 305 / 78 | +65.6 | 19.5 | old / old |
| Preta / Grasslands 32×17 E/W | `cnn-mir-preta-grassew-sb1202__9402__20261202_180146` | 7.8 | 106 | 61.8 | 82.1 / 82.3 | 1644 / 278 / 78 | +68.3 | 20.5 | old / old |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-sb1202__9402__20261204_021419` | 3.6 | 232 | 78.9 | 85.3 / 87.5 | 1728 / 238 / 34 | +74.5 | 6.5 | old / old |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-sb1202__9402__20261204_023409` | 3.3 | 253 | 66.2 | 74.6 / 76.5 | 1511 / 378 / 111, 19 % parked | +56.6 | 8.8 | old / old |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-sb1202__9402__20261203_035659` | 7.4 | 112 | 70.9 | 79.3 / 80.8 | 1601 / 344 / 55 | +62.9 | 7.7 | old / old |
| Trebuchet / Grasslands 32×17 E/W | `cnn-mir-treb-grassew-sb1202__9402__20261203_102535` | 7.2 | 116 | 78.0 | 85.2 / 84.5 | 1697 / 257 / 46 | +72.0 | 9.4 | old / old |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-sb1202__9402__20261204_035707` | 3.0 | 276 | 71.1 | 78.2 / 78.7 | 1569 / 380 / 51 | +59.5 | 7.3 | old / old |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-sb1202__9402__20261204_023603` | 3.1 | 267 | 52.4 | 53.6 / 56.4 | 1100 / 323 / 577, 55 % parked | +38.9 | 17.3 | old / old |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-sb1202__9402__20261203_112550` | 6.7 | 123 | 66.6 | 78.6 / 79.9 | 1585 / 375 / 40 | +60.5 | 8.8 | old / old |
| Hunchback / Grasslands 32×17 E/W | `cnn-mir-hbk-grassew-sb1202__9402__20261203_110528` | 7.8 | 106 | 72.9 | 78.8 / 82.7 | 1615 / 360 / 25 | +62.8 | 11.6 | old / old |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-sb1202__9402__20261204_054733` | 2.1 | 396 | 60.8 | 76.5 / 77.3 | 1538 / 357 / 105 | +59.0 | 12.9 | old / old |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-sb1202__9402__20261204_055255` | 2.2 | 376 | 40.4 | 53.5 / 54.6 | 1081 / 255 / 664, 74 % parked | +41.3 | 20.8 | old / old |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-sb1202__9402__20261203_153758` | 6.6 | 125 | 50.7 | 70.5 / 68.8 | 1393 / 386 / 221 | +50.4 | 17.1 | old / old |
| UrbanMech / Grasslands 32×17 E/W | `cnn-mir-urbie-grassew-sb1202__9402__20261203_174034` | 7.4 | 113 | 58.0 | 74.6 / 75.8 | 1504 / 317 / 179 | +59.4 | 17.3 | old / old |

## BattleForce 2, reach-on recipe + `cover_requires_los`, sim `39f3d84` (2026-12-02, `docs/experiments/2026-11-30-bf2-retrain.md`)

**The BattleForce 2 column on the deployed sim.** Recipe = the `632bfc5` column's, unchanged (configs
`configs/bf2_retrain/<unit>_bf2[_s9402].yaml`, `exp_name: cnn-mir-<unit>-bf2-sb1130`). Trained on the box from
`configs/queue_bf2_retrain.yaml` (`runs/queue__20261201_181713`, 36 / 36 entries ok) on deploy head megamek-gym
`381d7bc` (`batch-1201`, sim `39f3d84`: the water rules, the run-damage roll, Princess's line of sight at current
heights, the physical-attack fixes and the RL-list legality fix; every run and eval record at that commit, `dirty:
false`, compiled pathfinder). Seeds 9401 and 9402 per cell; the cell value is the **two-seed mean**. Same sim as the
predicted-reply arm (Preta vs Hunchback reach 82.15, below) and as the open-board retrain prepared on it
(`2026-12-02-open-board-retrain-1202.md`): the open-board cells of the section above.

| Unit | 9401 | 9402 | **Two-seed mean** | W / L / D % | Rounds | `632bfc5` | Δ |
|---|---|---|---|---|---|---|---|
| Locust LCT-1V | 75.8 | 78.2 | **77.0** | 77.0 / 21.5 / 1.5 | 17.8 | 76.2 | +0.8 |
| Jenner JR7-D | 73.0 | 71.8 | **72.4**\* | 72.4 / 25.8 / 1.8 | 13.5 | 90.6 | −18.2 |
| Preta C-PRT-O Invictus | 88.4 | 88.2 | **88.3** | 88.3 / 10.3 / 1.3 | 15.0 | 86.8 | +1.5 |
| Trebuchet TBT-5S | 86.2 | 89.5 | **87.8** | 87.8 / 10.6 / 1.6 | 8.4 | 90.5 | −2.7 |
| Hunchback HBK-4G | 79.3 | 82.7 | **81.0** | 81.0 / 17.0 / 2.0 | 9.1 | 81.7 | −0.7 |
| UrbanMech UM-R60 | 79.8 | 78.5 | **79.2** | 79.2 / 17.9 / 3.0 | 12.6 | 78.2 | +1.0 |
| Mean | 80.4 | 81.5 | **80.9** | | | 84.0 | −3.1 |

\* **Changed** (|Δ| ≥ T + 3, T = 8 from the open-board seed pairs; 5 from this file's own pairs, same classes):
the only BattleForce 2 cell that moved. The `632bfc5` cell had been flagged as likely overstated (a parked Jenner
on the depth-1 water hex (3,13) against a sim Princess that closed nearer than Java's); which of the sim changes
carries the −18 was **measured by replay (2026-12-02)**. The old checkpoint, unchanged, drops 88.0 → 66.0 on sim
`39f3d84` (200 games). The water-cover port (no +1 to hit a mek standing in water, Java's rule) accounts for 12 of
those points and Princess's herding anchor for 8; together they overlap to 14.5. The cell is a correction toward
Java: the gate's scripted parking cell on (3,13) is now 62.5 vs Java 61.0 ([entry](2026-11-30-bf2-retrain.md),
"Jenner replays"). The other five hold within ±2.7.

Per pairing (`tools/analysis/survey_table.py --prefix cnn-mir --suffix sb1130 --seed 9401|9402 --boards bf2`):

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds | Zones |
|---|---|---|---|---|---|---|---|---|
| Locust / BattleForce 2 | `cnn-mir-locust-bf2-sb1130__9401__20261201_181714` | 6.7 | 123 | 46.9 | 75.5 / 76.0 | 1515 / 463 / 22 | 17.1 | old / old |
| Jenner / BattleForce 2 | `cnn-mir-jenner-bf2-sb1130__9401__20261201_181719` | 6.1 | 135 | 48.7 | 72.7 / 73.3 | 1460 / 500 / 40 | 13.9 | old / old |
| Preta / BattleForce 2 | `cnn-mir-preta-bf2-sb1130__9401__20261201_181731` | 5.2 | 161 | 75.4 | 89.1 / 87.7 | 1768 / 206 / 26 | 15.0 | old / old |
| Trebuchet / BattleForce 2 | `cnn-mir-treb-bf2-sb1130__9401__20261201_181725` | 5.1 | 161 | 76.5 | 85.2 / 87.1 | 1723 / 239 / 38 | 8.0 | old / old |
| Hunchback / BattleForce 2 | `cnn-mir-hbk-bf2-sb1130__9401__20261201_232532` | 2.9 | 285 | 70.7 | 79.4 / 79.2 | 1586 / 384 / 30 | 8.7 | old / old |
| UrbanMech / BattleForce 2 | `cnn-mir-urbie-bf2-sb1130__9401__20261201_233401` | 2.8 | 295 | 66.8 | 80.8 / 78.7 | 1595 / 358 / 47 | 12.4 | old / old |
| Locust / BattleForce 2 | `cnn-mir-locust-bf2-sb1130__9402__20261201_181716` | 6.7 | 123 | 44.8 | 78.1 / 78.4 | 1565 / 398 / 37 | 18.4 | old / old |
| Jenner / BattleForce 2 | `cnn-mir-jenner-bf2-sb1130__9402__20261201_181724` | 6.3 | 132 | 49.0 | 71.8 / 71.7 | 1435 / 533 / 32 | 13.0 | old / old |
| Preta / BattleForce 2 | `cnn-mir-preta-bf2-sb1130__9402__20261201_181732` | 5.0 | 166 | 75.6 | 88.2 / 88.2 | 1764 / 209 / 27 | 14.9 | old / old |
| Trebuchet / BattleForce 2 | `cnn-mir-treb-bf2-sb1130__9402__20261201_181726` | 5.3 | 156 | 78.3 | 89.7 / 89.2 | 1789 / 184 / 27 | 8.8 | old / old |
| Hunchback / BattleForce 2 | `cnn-mir-hbk-bf2-sb1130__9402__20261201_233233` | 3.0 | 280 | 72.3 | 83.1 / 82.2 | 1653 / 297 / 50 | 9.4 | old / old |
| UrbanMech / BattleForce 2 | `cnn-mir-urbie-bf2-sb1130__9402__20261201_234118` | 2.8 | 299 | 65.1 | 79.3 / 77.8 | 1571 / 357 / 72 | 12.7 | old / old |

Cap-80 reading (`survey_table.py --suffix sb1130 --seed 9401,9402 --boards bf2 --cap80 runs/analysis/cap80_1204/rec`; eval-only, the note of the `sb1202` section; no cell moves by ≥ 2 points):

| Cap 80 − cap 40 (ΔW / Δ(W−L), points; draws at 80) | BattleForce 2 |
|---|---|
| Locust LCT-1V | +0.8 / +0.3 (0 % d) |
| Jenner JR7-D | +0.1 / -0.1 (2 % d) |
| Preta C-PRT-O Invictus | +0.3 / -0.1 (1 % d) |
| Trebuchet TBT-5S | +0.1 / +0.0 (2 % d) |
| Hunchback HBK-4G | +0.5 / +0.1 (2 % d) |
| UrbanMech UM-R60 | +0.9 / +0.6 (1 % d) |

## Reach-on recipe + `cover_requires_los`, sim `7830c0d`, open boards (2026-12-02, `docs/experiments/2026-11-29-open-board-retrain.md`)

**Superseded (2026-12-04)** by the `39f3d84` section at the top (same recipe, same cells, retrained on the deployed sim; every cell held but Locust Desert, seed-sensitive in both). **A record of sim `7830c0d`, not of the deployed sim.** The 2026-12-01 deploy (sim `39f3d84`: run-damage roll,
Princess's line of sight at current heights, physical-attack fixes) changes open-board games; the retrain on it is
prepared (`docs/experiments/2026-12-02-open-board-retrain-1202.md`, `*-sb1202`). Compare a new recipe with this
section only on `7830c0d`.

Recipe = the `632bfc5` column's, unchanged (`configs/open_board_retrain/`, `exp_name: cnn-mir-<unit>-<board>-sb1129`).
Box, three queue files (`runs/queue__20261129_233618`, `__20261130_183005`, `__20261201_041001`, 162 / 162 entries
ok); run commits `edb8196` (sim `7830c0d`), `e8a793b` (+ GC tuning, output-identical) and, for six seed-9402 runs,
`4365e0f` (sim `dba7421`: water rules only, every open-board game-hash cell IDENTICAL to `7830c0d`); `dirty: false`,
compiled. Seeds 9401 and 9402 in every cell; the cell value is the **two-seed mean**; T = 8 (24 seed pairs, RMS
4.10; 5 without the Locust Desert pair). BattleForce 2 and Downtown: not trained on this sim (BattleForce 2: section
above, sim `39f3d84`; Downtown: the `632bfc5` cells remain the latest record).

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Mean |
|---|---|---|---|---|---|
| Locust LCT-1V | **77.0** (+2.9) | **47.9**‡\* (−24.0) | **79.3** (+1.6) | **81.2** (+6.5) | 71.3 |
| Jenner JR7-D | **74.4** (−0.8) | **62.0** (+3.9) | **67.3** (+6.0) | **64.8** (+1.8) | 67.1 |
| Preta C-PRT-O Invictus | **82.7** (+5.5) | **65.4** (+0.5) | **80.8** (+4.4) | **81.3** (+3.2) | 77.6 |
| Trebuchet TBT-5S | **86.6** (+5.6) | **74.8** (+2.2) | **82.0** (+6.1) | **82.1** (−0.4) | 81.4 |
| Hunchback HBK-4G | **78.1** (−2.5) | **58.5** (−2.7) | **77.9** (+1.9) | **78.4** (+0.4) | 73.2 |
| UrbanMech UM-R60 | **75.7** (−4.3) | **50.7**\* (−13.7) | **71.4** (−3.1) | **72.6** (−4.7) | 67.6 |
| Mean | 79.1 | 59.9 | 76.5 | 76.7 | **73.0** |

Two-seed means, Δ against the `632bfc5` cell in brackets (its open-board mean 73.2). Every cell *holds* (|Δ| < 8)
except: \* **changed** (|Δ| ≥ 11), **replays pending** (`mirror_draw_diagnosis.py`, not run at close-out);
‡ seed-sensitive (9401 56.1, 9402 39.7: 52 % draws; also the only open-board cell under the 50 % guard). Desert
draws rose in every cell (Locust 7 → 40 %, UrbanMech 24 → 35 %, Hunchback 20 → 23 %).

Seed 9401:

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Mean |
|---|---|---|---|---|---|
| Locust LCT-1V | **76.0** (1 % d, 13 r) | **56.0** (27 % d, 28 r) | **79.2** (2 % d, 18 r) | **81.5** (1 % d, 18 r) | 73.2 |
| Jenner JR7-D | **75.4** (2 % d, 9 r) | **61.6** (1 % d, 13 r) | **67.6** (2 % d, 14 r) | **65.0** (2 % d, 14 r) | 67.4 |
| Preta C-PRT-O Invictus | **82.8** (4 % d, 21 r) | **63.6** (20 % d, 20 r) | **81.5** (4 % d, 20 r) | **81.2** (5 % d, 21 r) | 77.3 |
| Trebuchet TBT-5S | **85.0** (2 % d, 7 r) | **75.8** (6 % d, 9 r) | **82.3** (3 % d, 8 r) | **84.7** (3 % d, 10 r) | 81.9 |
| Hunchback HBK-4G | **77.8** (2 % d, 7 r) | **56.5** (25 % d, 16 r) | **79.2** (2 % d, 9 r) | **78.4** (2 % d, 11 r) | 73.0 |
| UrbanMech UM-R60 | **74.3** (7 % d, 14 r) | **48.2** (38 % d, 22 r) | **69.8** (11 % d, 17 r) | **71.4** (9 % d, 18 r) | 65.9 |
| Mean | 78.6 | 60.3 | 76.6 | 77.0 | 73.1 |

Seed 9402:

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Mean |
|---|---|---|---|---|---|
| Locust LCT-1V | **77.9** (1 % d, 18 r) | **39.7** (52 % d, 34 r) | **79.2** (2 % d, 18 r) | **80.9** (2 % d, 18 r) | 69.4 |
| Jenner JR7-D | **73.3** (2 % d, 9 r) | **62.3** (2 % d, 13 r) | **67.0** (2 % d, 13 r) | **64.5** (2 % d, 15 r) | 66.8 |
| Preta C-PRT-O Invictus | **82.5** (4 % d, 21 r) | **67.2** (19 % d, 20 r) | **80.2** (4 % d, 20 r) | **81.3** (4 % d, 21 r) | 77.8 |
| Trebuchet TBT-5S | **88.2** (2 % d, 7 r) | **73.8** (6 % d, 9 r) | **81.7** (2 % d, 8 r) | **79.5** (3 % d, 8 r) | 80.8 |
| Hunchback HBK-4G | **78.5** (3 % d, 7 r) | **60.3** (21 % d, 15 r) | **76.6** (2 % d, 8 r) | **78.4** (2 % d, 11 r) | 73.5 |
| UrbanMech UM-R60 | **77.0** (3 % d, 13 r) | **53.2** (32 % d, 20 r) | **73.0** (9 % d, 16 r) | **73.8** (11 % d, 20 r) | 69.2 |
| Mean | 79.6 | 59.4 | 76.3 | 76.4 | 72.9 |

### Asymmetric pairings (Woodland, seeds 9501–9503)

| Pairing | 9501 | 9502 | 9503 | Mean | W / L / D % | Rounds |
|---|---|---|---|---|---|---|
| Preta vs Hunchback (`cnn-preta-hb-reach-sb1129`) | 82.15 | 81.65 | 83.45 | **82.4** | 82.4 / 8.8 / 8.8 | 21.3 |
| Hunchback vs Preta, reverse (`cnn-hb-preta-reach-sb1129`) | 96.80 | 96.95 | 96.85 | **96.9** | 96.9 / 2.8 / 0.4 | 6.3 |

Preta vs Hunchback on the deployed sim `39f3d84` (`cnn-preta-hb-reach-pr1201`, the predicted-reply arm's reach
arm, same recipe): 82.65 / 80.80 / 83.00, **82.15** (W / L / D 82.2 / 9.3 / 8.6); predicted reply 88.8, the
Princess-reply oracle 91.2 (`docs/experiments/2026-12-01-pred-reply-arm.md`).

### Per pairing

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds | Zones |
|---|---|---|---|---|---|---|---|---|
| Locust / Woodland | `cnn-mir-locust-woodland-sb1129__9401__20261129_233624` | 8.4 | 99 | 44.9 | 77.0 / 75.1 | 1521 / 455 / 24 | 12.7 | old / old |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-sb1129__9401__20261129_233635` | 6.3 | 131 | 15.5 | 55.2 / 56.9 | 1121 / 330 / 549 | 28.0 | old / old |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-sb1129__9401__20261129_233619` | 10.0 | 83 | 44.6 | 80.0 / 78.5 | 1585 / 369 / 46 | 18.1 | old / old |
| Locust / Grasslands 32×17 E/W | `cnn-mir-locust-grassew-sb1129__9401__20261129_233622` | 10.4 | 79 | 48.2 | 81.3 / 81.7 | 1630 / 346 / 24 | 18.1 | old / old |
| Jenner / Woodland | `cnn-mir-jenner-woodland-sb1129__9401__20261130_183010` | 5.8 | 144 | 62.6 | 74.9 / 75.9 | 1508 / 453 / 39 | 9.2 | old / old |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-sb1129__9401__20261130_183015` | 5.4 | 155 | 43.7 | 60.5 / 62.7 | 1232 / 740 / 28 | 12.9 | old / old |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-sb1129__9401__20261130_183009` | 7.7 | 108 | 48.4 | 67.1 / 68.1 | 1352 / 618 / 30 | 13.7 | old / old |
| Jenner / Grasslands 32×17 E/W | `cnn-mir-jenner-grassew-sb1129__9401__20261130_183006` | 8.3 | 100 | 48.0 | 66.0 / 64.0 | 1300 / 665 / 35 | 14.2 | old / old |
| Preta / Woodland | `cnn-mir-preta-woodland-sb1129__9401__20261130_090255` | 3.8 | 219 | 60.9 | 82.5 / 83.2 | 1657 / 263 / 80 | 20.7 | old / old |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-sb1129__9401__20261130_110352` | 3.3 | 254 | 49.8 | 63.5 / 63.8 | 1273 / 320 / 407 | 20.4 | old / old |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-sb1129__9401__20261129_233628` | 8.0 | 103 | 61.3 | 80.8 / 82.2 | 1630 / 289 / 81 | 20.1 | old / old |
| Preta / Grasslands 32×17 E/W | `cnn-mir-preta-grassew-sb1129__9401__20261129_233638` | 8.4 | 99 | 60.8 | 81.6 / 80.9 | 1625 / 280 / 95 | 20.9 | old / old |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-sb1129__9401__20261130_115024` | 3.4 | 243 | 78.8 | 84.9 / 85.0 | 1699 / 267 / 34 | 6.8 | old / old |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-sb1129__9401__20261130_130031` | 3.3 | 255 | 65.3 | 77.4 / 74.1 | 1515 / 366 / 119 | 9.2 | old / old |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-sb1129__9401__20261129_233630` | 7.4 | 112 | 71.3 | 81.9 / 82.8 | 1647 / 298 / 55 | 8.1 | old / old |
| Trebuchet / Grasslands 32×17 E/W | `cnn-mir-treb-grassew-sb1129__9401__20261130_081139` | 7.0 | 118 | 78.7 | 84.7 / 84.7 | 1694 / 253 / 53 | 9.5 | old / old |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-sb1129__9401__20261130_151938` | 2.7 | 312 | 71.5 | 77.6 / 77.9 | 1555 / 400 / 45 | 7.3 | old / old |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-sb1129__9401__20261130_142616` | 2.9 | 291 | 51.9 | 55.8 / 57.3 | 1131 / 371 / 498 | 16.2 | old / old |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-sb1129__9401__20261130_095630` | 6.3 | 132 | 68.7 | 78.1 / 80.4 | 1585 / 371 / 44 | 8.8 | old / old |
| Hunchback / Grasslands 32×17 E/W | `cnn-mir-hbk-grassew-sb1129__9401__20261130_101500` | 6.9 | 120 | 72.7 | 78.3 / 78.5 | 1568 / 388 / 44 | 10.8 | old / old |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-sb1129__9401__20261130_151941` | 2.5 | 328 | 60.1 | 74.9 / 73.8 | 1487 / 374 / 139 | 14.2 | old / old |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-sb1129__9401__20261130_161806` | 2.2 | 384 | 40.2 | 49.4 / 47.1 | 965 / 275 / 760 | 21.6 | old / old |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-sb1129__9401__20261130_102040` | 6.5 | 128 | 47.9 | 70.0 / 69.5 | 1395 / 378 / 227 | 17.0 | old / old |
| UrbanMech / Grasslands 32×17 E/W | `cnn-mir-urbie-grassew-sb1129__9401__20261130_113611` | 6.2 | 135 | 55.1 | 72.6 / 70.3 | 1429 / 384 / 187 | 17.6 | old / old |
| Locust / Woodland | `cnn-mir-locust-woodland-sb1129__9402__20261201_041016` | 7.4 | 113 | 39.5 | 77.1 / 78.7 | 1558 / 414 / 28 | 17.8 | old / old |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-sb1129__9402__20261201_095644` | 4.3 | 194 | 9.2 | 40.2 / 39.1 | 793 / 171 / 1036 | 33.8 | old / old |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-sb1129__9402__20261201_041010` | 9.7 | 86 | 42.4 | 76.7 / 81.8 | 1585 / 365 / 50 | 18.4 | old / old |
| Locust / Grasslands 32×17 E/W | `cnn-mir-locust-grassew-sb1129__9402__20261201_041005` | 9.5 | 88 | 48.4 | 80.7 / 81.1 | 1618 / 339 / 43 | 18.1 | old / old |
| Jenner / Woodland | `cnn-mir-jenner-woodland-sb1129__9402__20261201_041018` | 6.6 | 126 | 62.3 | 72.9 / 73.8 | 1467 / 494 / 39 | 9.2 | old / old |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-sb1129__9402__20261201_041020` | 5.6 | 149 | 44.6 | 62.4 / 62.3 | 1247 / 716 / 37 | 12.9 | old / old |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-sb1129__9402__20261201_041006` | 8.5 | 97 | 48.4 | 65.8 / 68.3 | 1341 / 621 / 38 | 13.3 | old / old |
| Jenner / Grasslands 32×17 E/W | `cnn-mir-jenner-grassew-sb1129__9402__20261201_041002` | 8.8 | 94 | 47.9 | 62.8 / 66.2 | 1290 / 666 / 44 | 14.7 | old / old |
| Preta / Woodland | `cnn-mir-preta-woodland-sb1129__9402__20261130_183024` | 5.0 | 166 | 61.1 | 82.3 / 82.8 | 1651 / 259 / 90 | 20.9 | old / old |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-sb1129__9402__20261130_183026` | 4.4 | 188 | 50.8 | 66.9 / 67.5 | 1344 / 281 / 375 | 20.2 | old / old |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-sb1129__9402__20261130_183017` | 6.2 | 133 | 60.3 | 79.5 / 80.8 | 1603 / 310 / 87 | 20.2 | old / old |
| Preta / Grasslands 32×17 E/W | `cnn-mir-preta-grassew-sb1129__9402__20261201_041011` | 8.0 | 104 | 61.8 | 81.4 / 81.2 | 1626 / 287 / 87 | 20.6 | old / old |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-sb1129__9402__20261130_230333` | 3.7 | 224 | 79.1 | 87.4 / 88.9 | 1763 / 206 / 31 | 6.7 | old / old |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-sb1129__9402__20261130_234304` | 3.4 | 242 | 65.4 | 74.5 / 73.2 | 1477 / 406 / 117 | 8.9 | old / old |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-sb1129__9402__20261130_183018` | 7.3 | 114 | 70.9 | 80.3 / 83.0 | 1633 / 321 / 46 | 7.8 | old / old |
| Trebuchet / Grasslands 32×17 E/W | `cnn-mir-treb-grassew-sb1129__9402__20261201_105340` | 6.0 | 138 | 72.4 | 80.7 / 78.3 | 1590 / 358 / 52 | 7.5 | old / old |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-sb1129__9402__20261201_002445` | 3.1 | 265 | 71.4 | 79.4 / 77.5 | 1569 / 376 / 55 | 7.3 | old / old |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-sb1129__9402__20261201_000239` | 3.0 | 274 | 52.3 | 61.3 / 59.4 | 1207 / 375 / 418 | 15.3 | old / old |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-sb1129__9402__20261201_115506` | 5.1 | 161 | 66.0 | 76.7 / 76.4 | 1531 / 431 / 38 | 8.4 | old / old |
| Hunchback / Grasslands 32×17 E/W | `cnn-mir-hbk-grassew-sb1129__9402__20261201_122155` | 5.0 | 165 | 72.1 | 77.8 / 79.1 | 1569 / 396 / 35 | 10.9 | old / old |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-sb1129__9402__20261201_005551` | 2.7 | 305 | 60.6 | 75.5 / 78.5 | 1540 / 400 / 60 | 13.3 | old / old |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-sb1129__9402__20261201_015138` | 2.3 | 365 | 45.6 | 56.1 / 50.2 | 1063 / 297 / 640 | 20.4 | old / old |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-sb1129__9402__20261201_125741` | 4.5 | 183 | 52.4 | 72.5 / 73.6 | 1461 / 351 / 188 | 16.1 | old / old |
| UrbanMech / Grasslands 32×17 E/W | `cnn-mir-urbie-grassew-sb1129__9402__20261201_131757` | 4.8 | 173 | 55.4 | 73.8 / 73.8 | 1476 / 309 / 215 | 19.9 | old / old |

## Reach-on recipe + `cover_requires_los`, sim `632bfc5` (2026-11-28, `docs/experiments/2026-11-25-scoreboard-retrain.md`)

**Superseded (2026-12-02)** for Woodland, Desert Mountain 2, Grasslands N/S and E/W and Preta vs Hunchback by the
`7830c0d` section above, and for BattleForce 2 by the `39f3d84` section; its Downtown cells remain the latest record
(of an older sim).

**A record of sim `632bfc5`, not of current master.** Master has moved on to `a210803`: the compiled
pathfinder (games bit-identical to `632bfc5`) and the **Princess herding merge `aca1cfc`**, which
changes Princess's play in most games. An eval-only pass of these 42 checkpoints on the newer sim
is planned (BACKLOG "Batched close-out of the Princess-fidelity ports", on hold, user decision
2026-11-27). Until it runs, compare a new recipe with this column only on `632bfc5`.

Recipe: the survey configs with `cover_requires_los: true` (`configs/scoreboard_retrain/<unit>_<board>.yaml`,
`exp_name: cnn-mir-<unit>-<board>-sb1125`); everything else at the defaults: `enemy_reach_channels:
true`, `time_cost` 0, no reply channels, no `board_pool`, `exclude_passive_opponent_starts` on.
Trained on the box from queue `configs/queue_scoreboard_retrain.yaml` (`runs/queue__20261127_042724`,
134 / 134 entries ok), deploy head megamek-gym `66b3f73` (`git diff 632bfc5..66b3f73 -- megamek_gym/`
empty; every run and eval record at that commit, `dirty: false`). Seed 9401; Downtown Trebuchet /
Hunchback / Preta also 9402. Protocol otherwise as above. Tables: `tools/analysis/survey_table.py
--prefix cnn-mir --suffix sb1125 --seed 9401`, with one cell edited by the entry's rule (\*).
The Preta column is flagged **"Princess movement residual"**: the herding anchor that closes her
overshoot on the Preta is not in this sim.

| Unit \ Board | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Mean |
|---|---|---|---|---|---|---|
| Locust LCT-1V | **74.1** (1 % d, 14 r) | **71.8** (7 % d, 23 r) | **76.2** (3 % d, 20 r) | **25.3**† (69 % d, 36 r) | **77.7** (3 % d, 19 r) | 65.0 |
| Jenner JR7-D | **75.2** (2 % d, 9 r) | **58.0** (2 % d, 14 r) | **90.6** (1 % d, 8 r) | **90.4**† (2 % d, 7 r) | **61.4** (1 % d, 13 r) | 75.1 |
| Preta C-PRT-O Invictus | **77.2** (6 % d, 22 r) | **65.0** (18 % d, 24 r) | **86.8** (1 % d, 15 r) | **62.8**† (19 % d, 27 r) | **76.4** (5 % d, 21 r) | 73.6 |
| Trebuchet TBT-5S | **80.9** (3 % d, 6 r) | **72.7** (4 % d, 10 r) | **90.5** (1 % d, 9 r) | **81.3**† (4 % d, 12 r) | **76.0** (2 % d, 9 r) | 80.3 |
| Hunchback HBK-4G | **80.6** (1 % d, 7 r) | **61.2** (20 % d, 16 r) | **81.7** (2 % d, 9 r) | **50.5**†\* (27 % d, 22 r) | **76.0** (2 % d, 9 r) | 70.0 |
| UrbanMech UM-R60 | **80.0** (2 % d, 12 r) | **64.3** (24 % d, 19 r) | **78.2** (1 % d, 12 r) | **32.8** (47 % d, 27 r) | **74.5** (7 % d, 16 r) | 66.0 |
| Mean | 78.0 | 65.5 | 84.0 | 57.2 | 73.7 | 71.7 |

\* Hunchback Downtown is seed-sensitive (|9401 − 9402| > 10, the entry's rule): two-seed mean shown
(9401: 38.4, 43 % draws; 9402: 62.5, 11 % draws). The tool prints 38.4 and a Downtown mean of 55.2.
Downtown seed pairs: Trebuchet 81.3 / 79.1, Preta 62.8 / 65.7 (9401 stands).

Δ against the 2026-11-13 column (below; superseded): five-board mean 71.7 vs 69.6.

| Unit | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands | Mean |
|---|---|---|---|---|---|---|
| Locust | −13.2 | −8.1 | −2.3 | −51.1 | −3.8 | −15.7 |
| Jenner | +0.6 | −12.1 | +17.3 | +15.4 | −9.7 | +2.3 |
| Preta (old cell: half heat capacity) | +10.1 | −8.1 | +13.6 | +53.2 | +14.8 | +16.7 |
| Trebuchet | −1.8 | −4.5 | +2.2 | +35.0 | −6.2 | +5.0 |
| Hunchback | +5.1 | −14.3 | +1.1 | +19.3 | +2.5 | +2.7 |
| UrbanMech (old cell: no ammo use, +1 to-hit) | +5.5 | +9.9 | +1.2 | −8.6 | −1.7 | +1.3 |

Downtown Δ mixes the sim, the recipe flag and the zones (the old cells predate both the 2026-11-16
deployment fix and the passive-start cut). **Locust Downtown (25.3, 69 % draws)** is a met-and-dancing
stall, not a never-met standoff (replays in the entry). Princess's Downtown play for fast units has no
Java fixture, so read this cell with care. **Flagged "sim gap: no skid rule" (2026-11-28):** whole games under a scripted policy put the sim 14 LOSS / 9 DRAW points away from Java on this cell, and Java's pavement skid (not in the sim) pushes a unit off the board in 30–48 % of its games ([entry](2026-11-28-locust-downtown-parity.md)). **Per-cell skid flags (2026-11-28, [entry](2026-11-28-skid-cells.md)):** the same instrument on every BattleForce 2 and Downtown mirror (sim `8d67aeb` 2,000 / Java 300 games a cell, two start pairs) — **"sim gap: no skid rule"** Trebuchet, Preta and Locust Downtown (sim vs Java LOSS −13.8 / +10.9 / +13.2 points; Java pushes a unit off the board in 20 / 27 / 35 % of games); **"sim gap"** Hunchback Downtown (LOSS −12.4, pushes 2.7 %: Java's units fall more and Princess opens later, lead the skid roll; re-read after the port); **"skid caveat"** Jenner Downtown (shares agree, Java pushes it off in 15 % of games); **no flag** UrbanMech Downtown and all six BattleForce 2 cells (within the rule, pushes 0–4.7 %; at this sample a gap under about 7 points is not excluded). Read the four flagged Downtown cells as records of a sim without the skid rule.

† trained and evaluated on the default (cut) opponent zones; in the per-pairing tables "old" means the cell's zone has no cut hex (the same zone as before the filter), `cutN-<hash>` names the cut list.

### Per pairing

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds | Zones |
|---|---|---|---|---|---|---|---|---|
| Locust / Woodland | `cnn-mir-locust-woodland-sb1125__9401__20261127_131756` | 10.7 | 77 | 37.7 | 74.8 / 73.4 | 1482 / 493 / 25 | 13.6 | old / old |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-sb1125__9401__20261127_152529` | 8.4 | 99 | 20.2 | 70.9 / 72.8 | 1437 / 420 / 143 | 23.3 | old / old |
| Locust / BattleForce 2 | `cnn-mir-locust-bf2-sb1125__9401__20261127_133808` | 10.2 | 81 | 41.5 | 75.5 / 77.0 | 1525 / 419 / 56 | 19.8 | old / old |
| Locust / Downtown | `cnn-mir-locust-downtown-sb1125__9401__20261127_165246` | 7.5 | 111 | 5.1 | 25.7 / 24.9 | 506 / 111 / 1383 | 35.5 | cut2-358580ac9c9b / cut2-358580ac9c9b |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-sb1125__9401__20261127_131712` | 12.7 | 65 | 41.9 | 78.4 / 77.0 | 1554 / 394 / 52 | 18.9 | old / old |
| Jenner / Woodland | `cnn-mir-jenner-woodland-sb1125__9401__20261127_042727` | 8.9 | 93 | 61.5 | 75.9 / 74.4 | 1503 / 457 / 40 | 9.1 | old / old |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-sb1125__9401__20261127_042729` | 8.6 | 96 | 39.5 | 60.6 / 55.5 | 1161 / 792 / 47 | 14.0 | old / old |
| Jenner / BattleForce 2 | `cnn-mir-jenner-bf2-sb1125__9401__20261127_042735` | 8.6 | 96 | 81.3 | 90.9 / 90.2 | 1811 / 171 / 18 | 8.5 | old / old |
| Jenner / Downtown | `cnn-mir-jenner-downtown-sb1125__9401__20261127_042738` | 8.0 | 103 | 86.9 | 89.8 / 91.1 | 1809 / 158 / 33 | 7.2 | cut2-4e79edac6e4c / cut2-4e79edac6e4c |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-sb1125__9401__20261127_042725` | 11.8 | 70 | 44.0 | 60.2 / 62.5 | 1227 / 750 / 23 | 12.9 | old / old |
| Preta / Woodland | `cnn-mir-preta-woodland-sb1125__9401__20261128_003747` | 5.8 | 142 | 55.7 | 77.7 / 76.8 | 1545 / 345 / 110 | 22.4 | old / old |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-sb1125__9401__20261128_023931` | 4.5 | 185 | 46.2 | 66.2 / 63.7 | 1299 / 344 / 357 | 23.9 | old / old |
| Preta / BattleForce 2 | `cnn-mir-preta-bf2-sb1125__9401__20261128_022601` | 5.3 | 158 | 74.2 | 86.9 / 86.8 | 1737 / 242 / 21 | 14.9 | old / old |
| Preta / Downtown | `cnn-mir-preta-downtown-sb1125__9401__20261128_072121` | 3.5 | 239 | 33.2 | 62.7 / 62.8 | 1255 / 368 / 377 | 26.9 | cut3-5769d50dbac7 / cut3-5769d50dbac7 |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-sb1125__9401__20261127_163621` | 8.8 | 94 | 56.3 | 76.7 / 76.1 | 1528 / 378 / 94 | 21.2 | old / old |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-sb1125__9401__20261128_064024` | 4.2 | 196 | 73.6 | 80.3 / 81.6 | 1619 / 330 / 51 | 6.2 | old / old |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-sb1125__9401__20261128_075049` | 3.4 | 242 | 59.1 | 71.9 / 73.4 | 1453 / 473 / 74 | 9.8 | old / old |
| Trebuchet / BattleForce 2 | `cnn-mir-treb-bf2-sb1125__9401__20261128_064115` | 4.2 | 196 | 81.3 | 90.4 / 90.5 | 1809 / 178 / 13 | 8.9 | old / old |
| Trebuchet / Downtown | `cnn-mir-treb-downtown-sb1125__9401__20261128_080933` | 3.5 | 240 | 67.3 | 81.7 / 81.0 | 1627 / 297 / 76 | 12.1 | cut6-7ba1904a11f3 / cut6-7ba1904a11f3 |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-sb1125__9401__20261127_174959` | 8.5 | 98 | 64.7 | 75.0 / 76.9 | 1519 / 440 / 41 | 9.1 | old / old |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-sb1125__9401__20261128_105821` | 2.7 | 305 | 73.1 | 80.1 / 81.1 | 1612 / 360 / 28 | 7.1 | old / old |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-sb1125__9401__20261128_105934` | 2.8 | 299 | 58.0 | 61.1 / 61.2 | 1223 / 374 / 403 | 16.1 | old / old |
| Hunchback / BattleForce 2 | `cnn-mir-hbk-bf2-sb1125__9401__20261128_105915` | 2.9 | 284 | 74.1 | 81.6 / 81.7 | 1633 / 331 / 36 | 8.8 | old / old |
| Hunchback / Downtown | `cnn-mir-hbk-downtown-sb1125__9401__20261127_111458` | 4.1 | 204 | 9.3 | 37.5 / 39.3 | 768 / 378 / 854 | 26.8 | cut6-7ba1904a11f3 / cut6-7ba1904a11f3 |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-sb1125__9401__20261128_004052` | 5.8 | 143 | 65.4 | 75.4 / 76.6 | 1520 / 445 / 35 | 8.6 | old / old |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-sb1125__9401__20261128_114114` | 2.5 | 337 | 57.0 | 80.4 / 79.6 | 1600 / 363 / 37 | 11.6 | old / old |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-sb1125__9401__20261128_112444` | 2.4 | 343 | 50.7 | 64.8 / 63.9 | 1287 / 233 / 480 | 19.3 | old / old |
| UrbanMech / BattleForce 2 | `cnn-mir-urbie-bf2-sb1125__9401__20261128_112358` | 2.6 | 321 | 66.9 | 77.0 / 79.4 | 1564 / 408 / 28 | 12.2 | old / old |
| UrbanMech / Downtown | `cnn-mir-urbie-downtown-sb1125__9401__20261128_113430` | 2.5 | 337 | 23.7 | 33.9 / 31.7 | 656 / 406 / 938 | 27.1 | old / old |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-sb1125__9401__20261128_063852` | 4.8 | 171 | 52.6 | 74.2 / 74.8 | 1490 / 377 / 133 | 15.7 | old / old |


### Grasslands E/W

| Unit \ Board | Grasslands 32×17 E/W | Mean |
|---|---|---|
| Locust LCT-1V | **74.8** (2 % d, 19 r) | 74.8 |
| Jenner JR7-D | **63.0** (2 % d, 13 r) | 63.0 |
| Preta C-PRT-O Invictus | **78.1** (5 % d, 22 r) | 78.1 |
| Trebuchet TBT-5S | **82.5** (2 % d, 9 r) | 82.5 |
| Hunchback HBK-4G | **78.0** (2 % d, 11 r) | 78.0 |
| UrbanMech UM-R60 | **77.3** (5 % d, 16 r) | 77.3 |
| Mean | 75.6 | 75.6 |

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds | Zones |
|---|---|---|---|---|---|---|---|---|
| Locust / Grasslands 32×17 E/W | `cnn-mir-locust-grassew-sb1125__9401__20261127_165044` | 11.8 | 70 | 36.0 | 75.3 / 74.2 | 1495 / 458 / 47 | 19.2 | old / old |
| Jenner / Grasslands 32×17 E/W | `cnn-mir-jenner-grassew-sb1125__9401__20261127_042736` | 12.2 | 68 | 46.2 | 63.2 / 62.8 | 1260 / 697 / 43 | 12.6 | old / old |
| Preta / Grasslands 32×17 E/W | `cnn-mir-preta-grassew-sb1125__9401__20261128_001517` | 7.6 | 109 | 57.1 | 77.5 / 78.7 | 1562 / 331 / 107 | 21.6 | old / old |
| Trebuchet / Grasslands 32×17 E/W | `cnn-mir-treb-grassew-sb1125__9401__20261128_002250` | 6.2 | 134 | 71.5 | 81.0 / 83.9 | 1649 / 312 / 39 | 9.3 | old / old |
| Hunchback / Grasslands 32×17 E/W | `cnn-mir-hbk-grassew-sb1125__9401__20261128_014402` | 5.8 | 142 | 69.8 | 77.1 / 78.9 | 1560 / 406 / 34 | 11.0 | old / old |
| UrbanMech / Grasslands 32×17 E/W | `cnn-mir-urbie-grassew-sb1125__9401__20261128_051832` | 4.4 | 190 | 58.8 | 78.5 / 76.1 | 1546 / 363 / 91 | 15.9 | old / old |


### Preta vs Hunchback (reach arm, seeds 9501–9503)

| Seed | Run | Greedy per eval seed | W / L / D % | Rounds |
|---|---|---|---|---|
| 9501 | `cnn-preta-hb-reach-sb1125__9501__20261127_042739` | 77.9 / 80.9 | 79.4 / 10.8 / 9.8 | 21.8 |
| 9502 | `cnn-preta-hb-reach-sb1125__9502__20261127_111429` | 81.9 / 79.9 | 80.9 / 9.2 / 9.9 | 22.7 |
| 9503 | `cnn-preta-hb-reach-sb1125__9503__20261127_042742` | 79.1 / 80.7 | 79.9 / 10.6 / 9.5 | 21.8 |
| mean | | | **80.1 / 10.2 / 9.7** | |

## Reach-on recipe, 2026-11-13 (`docs/experiments/2026-11-12-mirror-survey.md`)

**Superseded 2026-11-28** by the `632bfc5` section above. These are frozen policies on older sims, and the [frozen-drop attribution](2026-11-25-frozen-drop-attribution.md) and [scoreboard pass](2026-11-25-scoreboard-pass.md) show they lose 10–55 points on the corrected sim. Kept as the record of `cc0c0bd`.

Recipe: `configs/reach_mirwood_on_s1.yaml` — CNN spatial agent, `enemy_reach_channels: true`,
`jump_mode: heuristic`, expected-damage reward, `gamma 0.9`, `vf_coef 0.25`, `ent_coef 0.05`.
Git `cc0c0bd` (megamek-gym) / `840699c` (megamek). Cells are greedy win % (draw share, mean rounds).

**UrbanMech cells are superseded (2026-11-24):** they were trained and measured while the sim never spent autocannon ammo; replayed with the 10-round AC/10 bin the same policies score 49.5 / 69.5 / 30.0 on Woodland / BattleForce 2 / Downtown (200 games each). Retrain pending ([entry](2026-11-24-urbanmech-downtown-draws.md)). The Hunchback's Downtown cell is unaffected; its other cells were not rechecked. **Second caveat (2026-11-24, [cross-validation](2026-11-24-empty-bin-crossval.md)):** every UrbanMech number here, and the finite-ammo retrain of 2026-11-25, comes from a sim that added +1 to hit an UrbanMech (not a MegaMek rule) and had no ammo conservation; Java's Princess also withdraws once her AC/10 is dry, which the sim does not model for any unit. The cells are replaced only by a retrain on the corrected sim. The finite-ammo retrain finished on the uncorrected sim (open boards 32.0 / 65.0 / 47.7 / 55.0, Desert 42.6, Downtown 30.9; [entry](2026-11-24-urbie-finite-ammo.md)) and is deliberately not entered here.

**Every cell on this page measured before `270ee95` (2026-11-24), all units:** the sim then fired shots at to-hit 13 or worse, which MegaMek's Princess fire control never takes (and which cannot hit). With that corrected the existing Trebuchet and Hunchback Woodland policies move 83.0 → 85.0 and 72.0 → 74.0 on 200 greedy games each (reviewer's measurement, 22 and 46 games changing outcome; [cross-validation entry](2026-11-24-empty-bin-crossval.md)): about +2, within noise, on the two cells measured. The cells are left as measured.

**Preta cells are superseded (2026-11-25):** they were trained and measured while the sim gave the Preta 11 heat capacity instead of 22 (double heat sinks), which made it fire one PPC per round. The same policies replayed on the corrected sim (500 games each, not retrained) score 74.6 / 68.0 / 79.0 / 17.2 / 72.2 on Woodland / Desert Mtn 2 / BattleForce 2 / Downtown / Grasslands, with draws at 2 / 21 / 1 / 76 / 2 %. Every other table on this page that has a Preta row carries the same caveat. Retrain prepared, not dispatched ([entry](2026-11-24-preta-double-heat-sinks.md)). In the same replays the Hunchback's Desert Mtn 2 cell falls about 10 points under the current ammo rules (74.7 → 64.7, 300 games); its Woodland, BattleForce 2 and Grasslands cells do not move.

| Unit \ Board | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Mean |
|---|---|---|---|---|---|---|
| Locust LCT-1V | **87.3** (1 % d, 10 r) | **79.9** (0 % d, 11 r) | **78.5** (0 % d, 10 r) | **76.4** (13 % d, 14 r) | **81.5** (1 % d, 11 r) | 80.7 |
| Jenner JR7-D | **74.6** (1 % d, 10 r) | **70.1** (1 % d, 10 r) | **73.3** (1 % d, 10 r) | **75.0** (2 % d, 11 r) | **71.1** (1 % d, 10 r) | 72.8 |
| Preta C-PRT-O Invictus | **67.1** (6 % d, 22 r) | **73.1** (20 % d, 29 r) | **73.2** (2 % d, 19 r) | **9.6** (85 % d, 37 r) | **61.6** (8 % d, 24 r) | 56.9 |
| Trebuchet TBT-5S | **82.7** (0 % d, 8 r) | **77.2** (2 % d, 10 r) | **88.3** (1 % d, 9 r) | **46.3** (35 % d, 20 r) | **82.2** (0 % d, 8 r) | 75.3 |
| Hunchback HBK-4G | **75.5** (1 % d, 8 r) | **75.5** (10 % d, 14 r) | **80.6** (1 % d, 8 r) | **31.2** (48 % d, 24 r) | **73.5** (2 % d, 9 r) | 67.3 |
| UrbanMech UM-R60 | **74.5** (2 % d, 14 r) | **54.4** (37 % d, 24 r) | **77.0** (1 % d, 13 r) | **41.4** (42 % d, 26 r) | **76.2** (1 % d, 14 r) | 64.7 |
| Mean | 76.9 | 71.7 | 78.5 | 46.6 | 74.4 | 69.6 |

### Per pairing

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds |
|---|---|---|---|---|---|---|---|
| Locust / Woodland | `cnn-mir-locust-woodland-reach__9401__20261112_052210` | 15.1 | 55 | 66.1 | 87.1 / 87.5 | 1746 / 243 / 11 | 10.2 |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-reach__9401__20261112_052212` | 13.1 | 63 | 60.0 | 79.2 / 80.6 | 1598 / 397 / 5 | 11.4 |
| Locust / BattleForce 2 | `cnn-mir-locust-bf2-reach__9401__20261112_052216` | 14.3 | 58 | 61.2 | 78.4 / 78.5 | 1569 / 423 / 8 | 10.4 |
| Locust / Downtown | `cnn-mir-locust-downtown-reach__9401__20261112_052219` | 10.3 | 80 | 59.5 | 76.5 / 76.3 | 1528 / 206 / 266 | 13.8 |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-reach__9401__20261112_052207` | 18.8 | 44 | 59.1 | 81.0 / 82.1 | 1631 / 354 / 15 | 10.7 |
| Jenner / Woodland | `cnn-mir-jenner-woodland-reach__9401__20261112_052226` | 14.8 | 56 | 51.9 | 74.4 / 74.7 | 1491 / 484 / 25 | 10.4 |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-reach__9401__20261112_052229` | 13.6 | 61 | 51.9 | 70.7 / 69.5 | 1402 / 580 / 18 | 9.7 |
| Jenner / BattleForce 2 | `cnn-mir-jenner-bf2-reach__9401__20261112_154043` | 12.2 | 68 | 55.1 | 72.3 / 74.3 | 1466 / 508 / 26 | 10.4 |
| Jenner / Downtown | `cnn-mir-jenner-downtown-reach__9401__20261112_182722` | 8.7 | 96 | 57.6 | 74.0 / 76.0 | 1500 / 459 / 41 | 11.4 |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-reach__9401__20261112_052223` | 19.1 | 43 | 53.1 | 72.5 / 69.7 | 1422 / 551 / 27 | 10.4 |
| Preta / Woodland | `cnn-mir-preta-woodland-reach__9401__20261112_193934` | 8.2 | 101 | 43.2 | 67.1 / 67.1 | 1342 / 536 / 122 | 22.1 |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-reach__9401__20261112_201306` | 6.2 | 134 | 52.6 | 73.5 / 72.7 | 1462 / 147 / 391 | 28.9 |
| Preta / BattleForce 2 | `cnn-mir-preta-bf2-reach__9401__20261112_202548` | 7.0 | 118 | 50.3 | 74.1 / 72.3 | 1464 / 487 / 49 | 19.4 |
| Preta / Downtown | `cnn-mir-preta-downtown-reach__9401__20261113_000944` | 5.7 | 145 | 5.7 | 10.6 / 8.5 | 191 / 114 / 1695 | 37.0 |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-reach__9401__20261112_185624` | 11.6 | 71 | 41.9 | 62.0 / 61.3 | 1233 / 607 / 160 | 24.5 |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-reach__9401__20261113_030247` | 6.5 | 127 | 70.6 | 83.6 / 81.7 | 1653 / 338 / 9 | 7.8 |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-reach__9401__20261113_034748` | 5.6 | 147 | 61.0 | 78.6 / 75.7 | 1543 / 423 / 34 | 10.4 |
| Trebuchet / BattleForce 2 | `cnn-mir-treb-bf2-reach__9401__20261113_041549` | 6.0 | 138 | 77.1 | 87.7 / 88.9 | 1766 / 221 / 13 | 8.8 |
| Trebuchet / Downtown | `cnn-mir-treb-downtown-reach__9401__20261113_041810` | 4.9 | 170 | 35.1 | 47.2 / 45.4 | 926 / 365 / 709 | 19.6 |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-reach__9401__20261113_002955` | 9.9 | 83 | 70.5 | 81.7 / 82.7 | 1644 / 350 / 6 | 8.1 |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-reach__9401__20261113_062550` | 4.7 | 178 | 64.3 | 75.1 / 75.9 | 1510 / 471 / 19 | 8.4 |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-reach__9401__20261113_063457` | 4.4 | 190 | 61.6 | 74.9 / 76.1 | 1510 / 289 / 201 | 14.3 |
| Hunchback / BattleForce 2 | `cnn-mir-hbk-bf2-reach__9401__20261113_092458` | 4.7 | 178 | 71.9 | 81.5 / 79.7 | 1612 / 370 / 18 | 8.4 |
| Hunchback / Downtown | `cnn-mir-hbk-downtown-reach__9401__20261113_094223` | 4.1 | 201 | 19.9 | 32.1 / 30.3 | 624 / 426 / 950 | 24.3 |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-reach__9401__20261113_043135` | 8.3 | 99 | 65.6 | 74.8 / 72.3 | 1471 / 493 / 36 | 9.3 |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-reach__9401__20261113_102430` | 4.2 | 198 | 61.1 | 73.3 / 75.7 | 1490 / 476 / 34 | 14.5 |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-reach__9401__20261113_102646` | 4.0 | 207 | 46.6 | 55.1 / 53.7 | 1088 / 176 / 736 | 24.2 |
| UrbanMech / BattleForce 2 | `cnn-mir-urbie-bf2-reach__9401__20261113_110030` | 4.0 | 207 | 65.0 | 77.7 / 76.2 | 1539 / 447 / 14 | 13.2 |
| UrbanMech / Downtown | `cnn-mir-urbie-downtown-reach__9401__20261113_110925` | 3.8 | 219 | 23.2 | 41.1 / 41.7 | 828 / 323 / 849 | 25.7 |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-reach__9401__20261113_094346` | 6.5 | 128 | 62.8 | 77.4 / 75.1 | 1525 / 455 / 20 | 14.2 |

### Grasslands E/W deployment — the horizon test (2026-11-14)

Same recipe, seed and board as the Grasslands column with `deploy_axis: ew` (zones on the board's
32-hex axis; opening distance 27–30 hexes vs 13–15 under N/S). Configs
`configs/mirror_survey_ew/<unit>_grass_ew.yaml`, queue `configs/queue_mirror_survey_grass_ew.yaml`.
Kept out of the five-board means above (one board, a deployment variant); it answers one question —
does the recipe reach contact across a 32-hex opening? — and the answer is yes for every unit.

| Unit | Grasslands N/S | Grasslands E/W | Δ |
|---|---|---|---|
| Locust LCT-1V | **81.5** (1 % d, 11 r) | **78.0** (0 % d, 12 r) | −3.5 |
| Jenner JR7-D | **71.1** (1 % d, 10 r) | **72.5** (1 % d, 11 r) | +1.4 |
| Preta C-PRT-O Invictus | **61.6** (8 % d, 24 r) | **65.3** (4 % d, 21 r) | +3.7 |
| Trebuchet TBT-5S | **82.2** (0 % d, 8 r) | **85.3** (1 % d, 9 r) | +3.1 |
| Hunchback HBK-4G | **73.5** (2 % d, 9 r) | **82.5** (1 % d, 11 r) | +9.0 |
| UrbanMech UM-R60 | **76.2** (1 % d, 14 r) | **79.5** (1 % d, 17 r) | +3.3 |
| Mean | 74.4 | 77.2 | +2.8 |

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds |
|---|---|---|---|---|---|---|---|
| Locust / Grasslands 32×17 E/W | `cnn-mir-locust-grassew-reach__9401__20261113_204208` | 10.9 | 76 | 59.2 | 78.0 / 78.1 | 1561 / 432 / 7 | 11.9 |
| Jenner / Grasslands 32×17 E/W | `cnn-mir-jenner-grassew-reach__9401__20261113_204210` | 11.1 | 74 | 53.5 | 73.9 / 71.1 | 1450 / 530 / 20 | 11.2 |
| Preta / Grasslands 32×17 E/W | `cnn-mir-preta-grassew-reach__9401__20261113_204213` | 9.0 | 92 | 44.0 | 65.6 / 65.0 | 1306 / 619 / 75 | 21.4 |
| Trebuchet / Grasslands 32×17 E/W | `cnn-mir-treb-grassew-reach__9401__20261113_204216` | 8.6 | 96 | 72.1 | 85.6 / 85.1 | 1707 / 281 / 12 | 9.0 |
| Hunchback / Grasslands 32×17 E/W | `cnn-mir-hbk-grassew-reach__9401__20261113_204220` | 7.6 | 110 | 74.8 | 82.0 / 83.1 | 1651 / 330 / 19 | 11.0 |
| UrbanMech / Grasslands 32×17 E/W | `cnn-mir-urbie-grassew-reach__9401__20261113_204222` | 7.3 | 113 | 69.7 | 79.0 / 79.9 | 1589 / 399 / 12 | 17.1 |

### How to read it

- **Open boards** (Woodland, Desert, BattleForce 2, Grasslands): 70–88 % for every unit but the
  Preta, ≤2 % draws almost everywhere. Losses are 10–25 % in nearly every cell.
- **Downtown cells predate the 2026-11-16 deployment fix**: 3 of the opponent's 22 start hexes were sealed pockets for the Hunchback, Trebuchet, Preta and Locust (13.5 % forced draws), and the draws are a reward artifact rather than a limit of the pairing ([2026-11-16-downtown-draw-cause.md](2026-11-16-downtown-draw-cause.md)). On the fixed deployment the same checkpoints score 35.5 (Hunchback, 39.6 % draws) and 52.6 (Trebuchet, 26.5 %); retrained with `cover_requires_los: true` they score 40.8 (36.3 % draws) and 74.0 (1.1 %). `cover_requires_los` is the config default from 2026-11-17, so every cell of this table was trained under the previous recipe (flag off); only the two Downtown cells above have been re-measured. Re-measure before comparing a new recipe on this column.
- **Downtown** is the stalemate board for everything slower than a light: the draws are games in
  which the two units never find line of sight (see the diagnosis in the survey entry).
- **The Preta** is the slow-attrition unit: two PPCs on 11 heat sinks, ~4 damage per round against
  ~14 for the Trebuchet, so its games run 19–29 rounds and a share of them reach the cap.
  *(2026-11-25: this was the sim, not the unit. Its 11 sinks are double; with the 22 capacity
  MegaMek gives it the same policies deal 5.7–8 damage per round on the flat boards and finish in
  14–19 rounds. See the note above the table.)*
- **Horizon is not the constraint.** With the zones on Grasslands' long axis (27–30-hex opening)
  every unit still closes and finishes, draws stay ≤1 % (Preta 4 %), and the mean rises 2.8 points.
  What stalls Downtown is line of sight, not the 40-round cap or `gamma 0.9`.

## Multi-board recipe, first measurements (2026-11-15)

Not a full column yet: `board_pool` over the four 16×17 boards (per-env assignment, Grasslands held
out), same protocol otherwise, three units — [2026-11-14-multi-board-training.md](2026-11-14-multi-board-training.md).
Each row is **one** policy evaluated on all five boards; compare with the unit's row of specialists
above.

| Unit, budget (training seed) | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 (held out) | Mean of 5 | Specialists' mean of 5 |
|---|---|---|---|---|---|---|---|
| Trebuchet, 3M (9401) | 78.2 | 72.8 | 82.6 | 40.5 | 69.5 | 68.7 | 75.3 |
| Trebuchet, 3M (9402) | 79.0 | 71.5 | 83.5 | 40.9 | 69.1 | 68.8 | 75.3 |
| Trebuchet, 6M (9401) | 81.0 | 74.0 | 86.0 | 42.4 | 73.4 | 71.4 | 75.3 |
| Locust, 3M (9401) | 78.4 | 76.9 | 77.7 | 49.6 | 69.6 | 70.4 | 80.7 |
| Locust, 3M (9402) | 79.0 | 77.5 | 78.2 | 52.2 | 70.0 | 71.4 | 80.7 |
| Locust, 6M (9401) | 85.2 | 86.4 | 85.6 | 62.0 | 82.8 | 80.4 | 80.7 |
| Hunchback, 3M (9401) | 71.8 | 57.0 | 76.5 | 8.4 | 63.5 | 55.4 | 67.3 |

Preta / Downtown with a second training seed (9402): 23.8 (63 % draws) against the table's 9.6
(85 %) — that cell is seed-sensitive and draw-bound; read it as 10–24.

### Pool vs budget (2026-11-20)

From [2026-11-18-pool-vs-budget.md](2026-11-18-pool-vs-budget.md). **Downtown cells in this block
are on the connected deployment** (19 opponent start hexes), unlike the rows above.

| Unit, budget (training seed), cover flag | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown (draws) | Grasslands 32×17 (held out) |
|---|---|---|---|---|---|
| Trebuchet, 6M (9401), off | 81.0 | 74.0 | 86.0 | 48.9 (26.3 %) | 73.4 |
| Trebuchet, 6M (9402), off | 80.4 | 75.2 | 86.8 | 69.2 (1.3 %) | 69.8 |
| Locust, 6M (9401), off | 85.2 | 86.4 | 85.6 | 68.8 (0.8 %) | 82.8 |
| Locust, 6M (9402), off | 87.8 | 85.3 | 87.1 | 74.0 (1.1 %) | 81.8 |
| Trebuchet, 3M (9401), on | 78.2 | 71.4 | 82.7 | 45.4 (25.9 %) | 70.8 |
| Trebuchet, 3M (9402), on | 75.8 | 69.8 | 82.8 | 54.1 (17.3 %) | 72.2 |
| Hunchback, 3M (9401), on | 72.2 | 55.9 | 77.3 | 7.8 (86.0 %) | 61.5 |

6M Locust specialists (seed 9401, flag off): Desert Mtn 2 87.1 (3M: 79.9), BattleForce 2 89.2
(3M: 78.5) — the 3M Locust cells of the main table are not converged.

Downtown specialists re-measured on the connected deployment (greedy win %, draws):

| Unit | Old checkpoint (flag off) | Retrained with `cover_requires_los: true` |
|---|---|---|
| Trebuchet | 52.6 (26.5 %) | 74.0 (1.1 %) |
| Hunchback | 35.5 (39.6 %) | 40.8 (36.3 %) |
| Preta | 11.4 (81.9 %); seed 9402: 28.2 (57.6 %) | 66.2 (13.7 %) |
| UrbanMech | 41.4 (42 %; zone unchanged by the fix) | 44.0 (41.6 %) |
| Locust | 86.0 (0.7 %) | not retrained |
| Jenner | 75.0 (2 %; zone unchanged) | not retrained |

## Adding a column

1. Train the same 30 pairings with the new recipe (copy `configs/mirror_survey/` with the changed
   fields and a new `exp_name` stem; keep seed 9401 so the comparison is paired on deployment /
   dice streams).
2. Chain the two evals in the queue file as `configs/queue_mirror_survey.yaml` does.
3. `tools/analysis/survey_table.py --prefix <new stem> --suffix <new suffix>` prints the new tables;
   paste them here under a dated heading with the git hashes, and link the experiment entry. Pass
   `--boards woodland,desert,bf2,downtown,grass` so the five-board means stay comparable, and
   `--boards grassew` for the E/W block if the variant was rerun too.
