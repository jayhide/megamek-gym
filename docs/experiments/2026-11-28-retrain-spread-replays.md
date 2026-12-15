# Retrain spread replays: the Jenner column split and Locust Woodland −13.2

> **Bottom line** — *Why did the retrain's Jenner column split and Locust Woodland fall?* · kind `diagnostic` · verdict `measured`
> **Q:** Are the retrain's Jenner split and Locust Woodland drop caused by training or by the sim, as greedy replays show?
> **A:** The sim, not the retrain: old policies frozen on the new sim score 29-44 %, below the retrained cells; not heat. The Jenner split is a learned style, stand and shoot on some boards, run and gun on others.

Date: 2026-11-28 · Status: **concluded 2026-11-28** — the drops are in the sim, not the retrain (every frozen old checkpoint is 15–51 points under its retrained cell on the same sim); not heat; the Jenner split is a learned style (stand and shoot on BattleForce 2 / Woodland / Downtown, run and gun on Desert / Grasslands) that replays cannot show is available on the falling boards
Git: entry written at megamek-gym `a83f4b8`; games played from a clean worktree at `66b3f73`
(the retrain's deploy head; sim `632bfc5`, `git diff 632bfc5..66b3f73 -- megamek_gym/` empty).
No JVM, no training.

BACKLOG rows: "Jenner column spread: replays" and "Locust Woodland −13.2 and the Jenner Desert /
Grasslands drops on the retrain". Source cells: [scoreboard retrain](2026-11-25-scoreboard-retrain.md),
`BASELINES.md` section for sim `632bfc5`.

## Question

On the retrain (one training seed per cell), the Jenner mirror rose on BattleForce 2 / Downtown
(90.6 / 90.4, +17 / +15, 7–8-round games) and fell on Desert Mountain 2 / Grasslands (58.0 / 61.4,
−12 / −10), and Locust Woodland fell 13.2 (74.1). Is there a unit-level rule effect (heat: the
Jenner over-fire row, [firing headroom](2026-11-25-firing-headroom.md)), a board effect (range on
the open boards) or a learned pathology visible in how the games are played — or nothing a
replay can tell from a training-seed outcome? Downtown carries an unported skid rule
([skid cells](2026-11-28-skid-cells.md)); the Jenner Downtown cell is read with that flag.

## Hypothesis and prediction

The drops against the 2026-11-13 column are mostly the sim (fire control = Java's, pilot damage,
Princess's candidate paths between the two columns), not the retrain: the old checkpoints of the
same cells, frozen on `632bfc5`, score at or below the retrained ones (as all four staleness cells
did, +18 to +46). The Jenner's heat profile is a unit fact and the same on every board, so it does
not explain a board split. **Predicted outcome: no unit-level or learned signature separates the
falling cells from the rising ones; the split is board × sim; a second training seed is low value.**

## Design

Greedy replays, `tools/analysis/mirror_draw_diagnosis.py`'s per-game classification
(`analyze_game`) plus a scratch per-game profile (end-of-round heat, shutdowns, weapons and heat
per firing round, firing distance after movement, movement type, falls / prone rounds per side,
kill cause per side), own config of each checkpoint, **500 games, env seeds 1000–1499**, 4
processes, one torch thread each.

| Arm | Checkpoints (`latest.pt`) |
|---|---|
| R (retrained, sim `632bfc5`) | `cnn-mir-jenner-{woodland,desert,bf2,downtown,grass}-sb1125__9401`, `cnn-mir-locust-woodland-sb1125__9401`; control cell that did not drop: `cnn-mir-locust-bf2-sb1125__9401` (−2.3) |
| F (old column's checkpoints, frozen, replayed on `632bfc5`) | `cnn-mir-jenner-{woodland,desert,bf2,grass}-reach__9401`, `cnn-mir-locust-woodland-reach__9401` (Downtown left out: its old zones differ) |

## Decision rule (per falling cell: Jenner Desert, Jenner Grasslands, Locust Woodland)

0. Sanity: R's replay win share within ±5 of the cell's 2 × 1000 eval, else the replay is not the
   cell and nothing below is read.
1. **Learned shortfall**: F − R ≥ +6 win points on the same 500 seeds → the retrain converged
   below a policy that exists on this sim → a second training seed is worth box time for the cell.
   F ≤ R + 2 → the drop against the old column is in the sim, not the training (the cell is harder
   under `632bfc5` rules); the drop alone does not justify a second seed. In between: inconclusive.
2. **Unit-level / mechanism signature** (R of the falling cell vs R of the Jenner's rising cells,
   BattleForce 2 and Woodland; for the Locust, vs Locust BattleForce 2): any of
   - heat: share of RL end-of-round heat ≥ 10 higher by ≥ 0.10, or RL shutdown rounds per game
     ≥ 2× and ≥ 0.3 higher;
   - range: mean RL firing distance ≥ 1 hex longer;
   - kill cause: one cause's share of the RL unit's losses differs by ≥ 15 points;
   - falls: RL prone rounds per game ≥ 2× and ≥ 1 higher;
   names the mechanism and becomes a proposed rule / behaviour row instead of a seed.
3. Neither 1 nor 2 → **nothing a replay distinguishes from a seed outcome**; a second training
   seed is the only remaining arm, priority set by how much the cell matters.

The rising Jenner cells (BattleForce 2 / Downtown, ~90 %, 7–8 rounds) are described with the same
profile (how the quick wins happen), not scored against a rule.

## Runs

- 2026-11-28: 12 checkpoints × 500 greedy games (env seeds 1000–1499), 4 processes, ~25 min wall,
  from the worktree at `66b3f73` (import path checked inside the script: the worktree's
  `megamek_gym`). Scratch script: `replay_profile.py` (calls `mirror_draw_diagnosis.analyze_game`
  per game, adds the profile). Outputs in the experimenter's scratchpad, not kept.
- Post hoc, outside the rule: the Jenner BattleForce 2 checkpoint on Desert Mountain 2 (500 games,
  same seeds), to see whether its style carries to the falling board.

## Results

### Win share: replay against eval, retrained against frozen (500 games each, same seeds)

| Cell | Eval R (2 × 1000) | Replay R (W / L / D) | Replay F, frozen old checkpoint | F − R | Old column (old sim) |
|---|---|---|---|---|---|
| Jenner Woodland | 75.2 | 74.4 (372 / 120 / 8) | 42.2 (211 / 279 / 10) | −32.2 | 74.6 |
| Jenner Desert Mtn 2 | 58.0 | 58.6 (293 / 197 / 10) | 43.8 (219 / 273 / 8) | −14.8 | 70.1 |
| Jenner BattleForce 2 | 90.6 | 89.8 (449 / 46 / 5) | 38.4 (192 / 299 / 9) | −51.4 | 73.3 |
| Jenner Downtown† | 90.4 | 90.6 (453 / 37 / 10) | — | — | 75.0 |
| Jenner Grasslands | 61.4 | 58.8 (294 / 199 / 7) | 40.6 (203 / 280 / 17) | −18.2 | 71.1 |
| Locust Woodland | 74.1 | 72.0 (360 / 136 / 4) | 29.2 (146 / 339 / 15) | −42.8 | 87.3 |
| Locust BattleForce 2 (control) | 76.2 | 77.2 (386 / 99 / 15) | — | — | 78.5 |

Sanity (rule 0) holds in every cell (largest gap Jenner Grasslands −2.6). **Rule 1: F ≤ R + 2 in
every falling cell, by 15–43 points** → the drop against the old column is in the sim: the same
old policies win 38–44 % (Jenner, on every board alike) and 29 % (Locust Woodland) on `632bfc5`,
and the retrain recovers +15 to +51 of it. The cells are not below a policy that exists on this
sim; the old column's numbers are not reachable references.

### Profiles (retrained, mean per game; L = the RL unit's losses)

| Cell | rounds | RL heat ≥ 10 (share of rounds) | RL shutdown rounds | weapons / firing round | RL to-hit | RL hit rate | RL dmg / firing round | Opp dmg / firing round | RL firing distance | RL stationary | RL run | RL prone rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jenner BF2 | 8.6 | 0.09 (L 0.21) | 0.01 | 3.35 | 7.3 | 0.55 | 9.0 | 3.3 | 2.49 | 0.67 | 0.23 | 0.38 |
| Jenner Woodland | 8.8 | 0.15 (L 0.23) | 0.06 | 3.30 | 7.4 | 0.52 | 8.5 | 3.9 | 1.69 | 0.52 | 0.16 | 0.61 |
| Jenner Downtown† | 7.1 | 0.05 | 0.00 | 4.18 | 6.5 | 0.64 | 12.7 | 3.2 | 1.42 | 0.71 | 0.16 | 0.16 |
| **Jenner Desert** | 13.8 | 0.08 (L 0.15) | 0.03 | 3.02 | 8.7 | 0.35 | 5.3 | 4.2 | 3.06 | 0.07 | 0.48 | 0.85 |
| **Jenner Grasslands** | 13.0 | 0.10 (L 0.15) | 0.05 | 2.97 | 8.5 | 0.38 | 5.7 | 3.9 | 2.54 | 0.25 | 0.38 | 1.11 |
| Jenner frozen, 4 boards | 11.8–12.7 | 0.10–0.11 | 0.03–0.06 | 2.9–3.0 | 8.7–9.0 | 0.31–0.36 | 4.6–5.4 | 5.0–5.5 | 2.6–2.9 | 0.10–0.15 | 0.44–0.45 | 1.5–1.7 |
| **Locust Woodland** | 13.7 | 0.02 | 0.03 | 2.47 | 7.9 | 0.45 | 3.7 | 2.0 | 1.92 | 0.27 | 0.56 | 1.10 |
| Locust BF2 | 19.7 | 0.01 | 0.04 | 2.36 | 9.0 | 0.31 | 2.4 | 1.2 | 2.20 | 0.05 | 0.59 | 1.01 |
| Locust Woodland frozen | 16.4 | 0.03 | 0.03 | 2.22 | 9.0 | 0.31 | 2.3 | 2.5 | 2.15 | 0.14 | 0.47 | 2.72 |

"Stationary": share of rounds the unit ended on the hex it started on. Firing distance: hex
distance after movement in rounds the RL unit fired. Kill causes are not tabulated: the profile's
first classifier read "crew ejected" before the destroyed location, and the harness's abandon rule
sets it on every center-torso / engine kill, so it reads "ejected" for most kills. The one
cause it separates, crew killed (head / pilot damage), is 7 % / 20 % / 9 % / 16 % of the Jenner's
losses on BF2 / Woodland / Desert / Grasslands and 17 % / 21 % of the Locust's (Woodland / BF2):
inside the 15-point bound.

**Rule 2, Jenner (Desert / Grasslands vs BF2 / Woodland):**
- *heat*: no. Heat ≥ 10 at round end is 0.08 / 0.10 against 0.09 / 0.15; shutdowns ≤ 0.06 rounds a
  game everywhere. The falling cells run *cooler*, not hotter. Heat does not split the column.
- *range*: fires only for Desert against Woodland (+1.37 hex); Desert vs BF2 +0.57, Grasslands vs
  BF2 +0.05 / vs Woodland +0.85. Grasslands is no longer-range than BattleForce 2.
- *kill cause* (crew-killed share): no. *falls*: no (prone rounds 0.85 / 1.11 against 0.38 / 0.61,
  ≥ 2× against BF2 but < 1 round higher).

**Rule 2, Locust Woodland vs Locust BF2:** nothing fires. The Woodland policy shoots better (to-hit
7.9 against 9.0) and closes faster (13.7 rounds against 19.7); its losses are not a different kind.

### What the replays do show (post hoc, not a rule branch)

The Jenner column splits by **playing style**, and the style is learned, not a board rule:

- On BattleForce 2, Woodland and Downtown the retrained Jenner **stands and shoots**: it ends 52–71 %
  of rounds on its start hex (run 16–23 %), so its own movement modifier falls and its to-hit drops
  to 6.5–7.4 (hit rate 0.52–0.64, 8.5–12.7 damage a firing round) while it takes 3.2–3.9 a
  Princess firing round. Games end in 7–9 rounds.
- On Desert and Grasslands it **runs and guns** like every frozen old policy on every board
  (stationary 7 / 25 %, run 48 / 38 %, to-hit 8.5–8.7, 5.3–5.7 damage a firing round) and wins
  58–59 %; it takes about as much per Princess firing round (4.2 / 3.9) as the stand-and-shoot cells,
  less than the frozen policies (5.0–5.5).
- Within a cell, standing still does not pay where the policy did not learn it: Desert games with
  ≥ 1/3 stationary rounds win 27 % (26 games), Grasslands 49 % (141) against 60 / 63 % for the rest.
  That is confounded (a damaged or prone unit stands still), so it neither shows nor rules out that
  the style is available on those boards.
- The BattleForce 2 checkpoint played on Desert (post hoc, 500 games) wins **25.6 %** (128 / 346 / 26)
  and does not stand there (stationary 0.11, run 0.52, to-hit 9.9): the style does not carry as a
  policy, which says nothing about whether a Desert-trained seed could find it (cross-board
  transfer is poor in general, [2026-11-14](2026-11-14-cross-board-transfer.md)).
- Princess stands more against the stand-and-shoot Jenner (opponent stationary 0.15–0.21 against
  0.09–0.14). Why a stationary Jenner takes *less* fire per Princess firing round than a running one
  is not read here (cover from woods / terrain, or Princess's positioning at `632bfc5`, which has
  no herding anchor); a viewer look at a few BattleForce 2 games would say which.

Rule 3 does not fire for the Jenner in the strict sense (a style signature exists), but no
pre-registered mechanism (heat, range, falls, kill cause) explains the split, and a replay cannot say
whether stand-and-shoot is reachable on Desert / Grasslands. That is a training-seed question.

## Conclusion

**The prediction holds in its main claim and misses in one.** The drops against the 2026-11-13
column are the sim, not the retrain: the frozen old checkpoints win 38–44 % (Jenner) and 29 %
(Locust Woodland) on `632bfc5`, 15–51 points under the retrained cells, so the old column's
70–87 % are not reachable references and "Locust Woodland −13.2 / Jenner Desert −12.1 /
Grasslands −9.7" is not a regression to chase. **Heat is ruled out** as the Jenner split's cause
(the falling cells run cooler; shutdowns ≈ 0 everywhere), and so is range on Grasslands. The miss:
a learned signature does separate the Jenner cells — the rising cells learned to stand and shoot
(to-hit −1.3 to −2.2, damage a firing round ×1.6–2.4), the falling cells kept the old run-and-gun
style. Whether that style exists on Desert / Grasslands is not something replays can decide.

**What it changes.** No rule or behaviour row comes out of these replays. A second training seed is
*not* justified by the drops (they are the sim's), but it is the one arm that asks the question
the replays leave: does a Desert / Grasslands seed find stand-and-shoot (→ the column's 58–61 is a
seed outcome) or not (→ a board fact). Low priority: these cells are on sim `632bfc5`, which master
has left (herding), and the batched eval-only pass on the post-herding sim comes first. Locust
Woodland: nothing beyond the sim attribution; no seed proposed for it.

## Next steps

1. *(proposed, low)* Jenner Desert / Grasslands second training seed (9402), on the sim the next
   column uses, after the batched post-herding pass: two runs, ~6 h each on the box. Read: win %,
   and the stationary share / to-hit profile from this entry's replay. Decides seed outcome vs
   board fact for the Jenner split.
2. *(proposed, cheap)* Viewer look at a few Jenner BattleForce 2 games (`game_viewer.py --seed`,
   seeds from this replay): why a stationary Jenner takes less fire a Princess firing round than a
   running one (cover, or Princess positioning without herding). If it is Princess positioning, the
   post-herding pass will move these cells and that pass is the reading.
