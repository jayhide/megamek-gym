# Desert standoff vs the reply blocks: standoff share of the pred and oracle checkpoints (Preta, Hunchback Desert)

> **Bottom line** — *Desert standoff vs the reply blocks* · kind `diagnostic` · verdict `measured`
> **Q:** By the standoff-share measure, what do the predicted-reply and oracle checkpoints do to the Preta and Hunchback Desert standoff vs reach?
> **A:** Pred solves Preta (standoff 19.6 to 4.4 %, W-L +23.4) and nearly Hunchback (26.9 to 5.2 %, +12.0); the oracle solves both. The removed draws become wins; UrbanMech pred does not.

Date: 2026-12-07 · Status: **concluded 2026-12-07** (design committed `425b7e3` before any game was played)
Git: megamek-gym worktree at `7f0ab81` (branch `standoff-pred`; no code change), main checkout's venv interpreter,
compiled pathfinder built into a scratch dir from this tree, ≤ 6 processes, one torch thread each. megamek: not used
(no JVM). Eval-only; no training.

## Question

BACKLOG row "Desert standoff vs the predicted-reply block" (from [oracle-gap round two](2026-12-06-oracle-gap-round-two.md)
"Next steps" 1). On Preta and Hunchback Desert Mountain 2 the predicted-reply (pred) block and the Princess-reply
oracle gained +13–21 win points over the reach recipe with far fewer draws (eval draws Preta 20.8 → 9.2 / 9.3 %,
Hunchback 28.0 → 8.5 / 5.9 %). By the project's "no stalling" success measure
([Desert standoff scope](2026-12-06-desert-standoff-scope.md), `tools/analysis/standoff_score.py`) and its per-cell rule,
what do the pred and oracle checkpoints do to the standoff share s, against the reach checkpoints of the same cell and
seed? Also the comparison point for the file-98 reward / budget arms, so the measurement settings are theirs.

Design rule: the oracle reads Princess's own reply; it is a ceiling reading, never a candidate. The pred block is the
generalizable form (a learned predictor, retrained per pairing).

## Setup

- Checkpoints (`latest.pt`, synced; all at update 616):
  - reach: `cnn-mir-{preta,hbk}-desert-sb1202__940{1,2}__*`
  - pred: `cnn-mir-{preta,hbk}-desert-pred-og1206__940{1,2}__*`, predictors = queue-dir copies
    `runs/queue__20261206_150842/checkpoints/{41,44}_og6-preta-desert-auxc05.pt` (sha256 `b40e9632…`),
    `{47,50}_og6-hbk-desert-auxc05.pt` (`28eb5b34…`); present and sha256-matching their configs (checked before
    planning; the env's load check applies).
  - oracle: `cnn-mir-{preta,hbk}-desert-reachreply-og1206__940{1,2}__*` (`princess_reply_channels: true`).
- Measurement (the scope entry's, as prescribed for the file-98 arms): `tools/analysis/loss_anatomy.py run --arm base
  --num-games 1000 --seed-base 1` per checkpoint (env seeds 1–1,000, greedy, cap 40, own config), then
  `standoff_score.py score` and `compare --base <reach 9401, 9402> --arm <arm 9401, 9402>` per cell (defaults: s ≤ 5 on
  every seed, Δ(W − L) ≥ −2.5 solved, ≥ +5 solved well; trades; partial = mean s ≤ half the baseline's; no effect).
- All 12 checkpoints measured on this tree, reach included. Sim: the checkpoints' own sims differ from today's
  master only by the buildings merge (B2–B4) and the sprint review fixes; the game-hash references re-recorded on
  `rerecord-1207` `362cc66` changed Downtown games and the sprint cells only, every other cell's games identical (the
  `mp_sprint` round-log field changes digests, not games). Desert Mountain 2 has no buildings, sprint is off. Check
  here: the reach records are compared game for game with the carried `runs/analysis/loss_anatomy_1204/rec/` records
  of the same checkpoints (scope R1's [C] rows); equal outcomes and rounds on all 1,000 seeds is the gate. If they
  differ, the reading still stands (every arm on one tree) but the difference is reported.

## Hypothesis and decision rule (committed before any game)

The reply blocks shorten the Desert games by letting the policy find stand-free play; most of the removed draws are
standoff (P + E) draws.

Predicted (≈ 55 %): s falls by more than half on both cells for both arms (Preta reach ≈ 20 → pred / oracle 6–9;
Hunchback ≈ 27 → pred 5–9, oracle 3–6), with Δ(W − L) ≥ +5. Verdicts: pred **partial** on both cells (not every seed
≤ 5); oracle **partial** on Preta and **solved well** on Hunchback.

Reading per cell and arm, by `compare`'s verdict:

- **solved / solved well** for pred: opponent information (generalizable form) removes the stand on that cell by the
  project's measure; the file-98 stall-price arms then have a non-reward comparator that already meets the bar.
- **partial**: the pred block halves the stand but does not remove it; a stall price is still needed for "solved";
  the file-98 arms are read against both reach (rule baseline) and pred (this reading).
- **no effect / trades**: the win gain is not a standoff fix.
- Oracle verdicts are ceiling readings only (design rule), reported beside pred, never as a candidate.

Also reported per checkpoint: W, L, D, W − L, s (P / E split), never-in-sight share, mean rounds.

## Runs

Workstation, 2026-12-07 09:31–09:58 PST, worktree at `425b7e3` (= `7f0ab81` + this entry; sim unchanged), compiled
pathfinder (fingerprint `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`), 6 processes, one torch thread each.
12 × `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1`, all exit 0. Wall per record: reach 151–161 s,
pred Hunchback 157–161 s / Preta 496–504 s, oracle Hunchback 260–273 s / Preta 1,500–1,628 s. Records (gitignored):
`/tmp/claude-1000/s/145658309720/scratchpad/sopred/rec/<run>_<seed>.json.gz`, compare outputs `cmp_<unit>_<arm>.json`
beside them (scratch; copy to `runs/analysis/` if they are needed later).

**Gate (reach validity on this tree): passed.** The four reach records equal the carried
`runs/analysis/loss_anatomy_1204/rec/` records of the same checkpoints on every field those records hold, all 1,000
games each (outcome, rounds, round series, events, …); the only differences are the five fields today's tool adds
(`arm`, `xm`, `phys`, `phys_turns`, `reward`). So the reach rows below are measured here and equal scope R1's [C] rows.

## Results

Env seeds 1–1,000, greedy, cap 40; % of games. s = standoff share (P + E cap draws), never = games never in sight;
rounds = mean game length. All measured here.

| Cell | Arm | Seed | W | L | D | W − L | **s** (P / E) | never | rounds |
|---|---|---|---|---|---|---|---|---|---|
| Preta Desert | reach `sb1202` | 9401 | 58.5 | 18.8 | 22.7 | +39.7 | **20.6** (11.1 / 9.5) | 0.7 | 20.7 |
| | | 9402 | 62.8 | 16.8 | 20.4 | +46.0 | **18.7** (9.5 / 9.2) | 0.0 | 20.0 |
| | pred `og1206` | 9401 | 76.4 | 13.3 | 10.3 | +63.1 | **4.1** (1.1 / 3.0) | 0.0 | 19.9 |
| | | 9402 | 80.2 | 10.9 | 8.9 | +69.3 | **4.8** (3.0 / 1.8) | 0.0 | 19.9 |
| | oracle `og1206` | 9401 | 81.2 | 9.6 | 9.2 | +71.6 | **4.7** (0.8 / 3.9) | 0.0 | 19.7 |
| | | 9402 | 80.1 | 10.6 | 9.3 | +69.5 | **3.5** (0.7 / 2.8) | 0.0 | 20.2 |
| Hunchback Desert | reach `sb1202` | 9401 | 57.1 | 13.7 | 29.2 | +43.4 | **27.2** (17.2 / 10.0) | 14.6 | 18.9 |
| | | 9402 | 55.4 | 15.3 | 29.3 | +40.1 | **26.7** (16.2 / 10.5) | 23.1 | 17.7 |
| | pred `og1206` | 9401 | 72.5 | 19.5 | 8.0 | +53.0 | **5.2** (3.7 / 1.5) | 0.0 | 11.5 |
| | | 9402 | 73.4 | 18.8 | 7.8 | +54.6 | **5.2** (3.2 / 2.0) | 0.3 | 11.7 |
| | oracle `og1206` | 9401 | 76.4 | 17.4 | 6.2 | +59.0 | **3.9** (1.7 / 2.2) | 0.0 | 11.9 |
| | | 9402 | 76.8 | 16.9 | 6.3 | +59.9 | **3.8** (1.4 / 2.4) | 0.0 | 11.5 |

`standoff_score.py compare` (two-seed means, against reach of the same cell):

| Cell | Arm | s reach → arm | ΔW | Δ(W − L) | Verdict |
|---|---|---|---|---|---|
| Preta Desert | pred | 19.6 → 4.4 (seeds 4.1, 4.8) | +17.7 | **+23.4** | **solved well** |
| Preta Desert | oracle (ceiling) | 19.6 → 4.1 (4.7, 3.5) | +20.0 | +27.7 | solved well |
| Hunchback Desert | pred | 26.9 → 5.2 (5.2, 5.2) | +16.7 | **+12.0** | **partial** (s 52 games over the 5.0 % line on each seed: 2 games each) |
| Hunchback Desert | oracle (ceiling) | 26.9 → 3.8 (3.9, 3.8) | +20.3 | +17.7 | solved well |

Readings beside the verdicts:

- **The stand is removed, not traded.** s falls by 78–86 % in every arm × cell, and W − L rises by +12 to +28: the
  removed draws went mostly to wins (Preta losses fall too, 17.8 → 12.1 / 10.1; Hunchback losses rise 14.5 → 19.2 / 17.2 for pred / oracle while
  wins rise +16.7 / +20.3). This is the pattern the scope entry calls "solved well", unlike every earlier exit
  (Hunchback `b6m`, UrbanMech pred / oracle `og1202`: s down, W − L +0.3 to +2.3).
- **Hunchback games never reach a no-contact standoff any more**: never-in-sight 14.6 / 23.1 % → 0.0–0.3 %, and games
  shorten 18.3 → 11.6 rounds (eval records: 17.7 → 11.5). Preta game length is unchanged (≈ 20 rounds): its removed draws
  were after an exchange (never ≈ 0 already).
- **The Hunchback pred "partial" is a knife-edge**: 52 standoff games per seed against a 50-game line, both seeds,
  with Δ(W − L) +12. By the committed rule it is partial; the oracle on the same cell is 38–39 games.
- Prediction: right on the direction and size of the s drop and the W − L gain; wrong on Preta (pred and oracle both
  solved well, predicted partial), right on Hunchback (pred partial, oracle solved well).

## Conclusion

By the project's "no stalling" measure, opponent information removes the Desert standoff on both cells, and the
generalizable form does nearly as much as the oracle: **pred is "solved well" on Preta Desert (s 19.6 → 4.4, Δ(W − L)
+23.4) and "partial" on Hunchback Desert by 2 games per seed (s 26.9 → 5.2 on both seeds, Δ(W − L) +12.0)**; the
oracle ceiling is "solved well" on both. Every arm trades the stand for wins, not losses. These are the first
movement-only checkpoints that meet (or all but meet) the s ≤ 5 % bar on a standoff cell.

For the file-98 arms (`tc01` / `tc02` / `dl99` / budget, same measurement): Preta and Hunchback Desert now have a
non-reward comparator: a stall price that solves these cells must also be read against pred's W − L (+63–69 Preta,
+53–55 Hunchback), not only against reach's. Whether the predicted-reply block's per-pairing predictor and train cost
are worth it remains the user's default decision; this reading adds that on Preta / Hunchback Desert the block's gain
is mostly the standoff removed. UrbanMech Desert (round one, pred s 29.2 / 15.0) did not show this; it is the one
standoff cell where the block does not solve it.

## Next steps

- **UrbanMech Desert pred vs Preta / Hunchback**: why does the pred block remove the stand here and not on the
  UrbanMech (round one, s 29.2 / 15.0, Δ(W − L) +2.3)? Cheapest: the same measure is already in hand for all three
  cells; read the standoff-state class (never took the stand vs took it and left) per cell from these records and the
  carried UrbanMech ones (`loss_anatomy` round series: first round in sight, position at round 10) — offline, minutes.
  BACKLOG proposed.
- **File-98 close-out comparator**: when file 98 is read, add these four pred rows to its comparison table (no new
  games). Noted in the BACKLOG row, no new row.
