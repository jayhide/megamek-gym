# Desert standoff vs the reply blocks: standoff share of the pred and oracle checkpoints (Preta, Hunchback Desert)

Date: 2026-12-07 · Status: in-progress (design committed before any game was played)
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

## Results

## Conclusion

## Next steps
