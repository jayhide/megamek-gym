# Frozen-policy drop between the box sim and master: per-commit attribution

Date: 2026-11-25 · Status: in-progress
Git: measured at megamek-gym first-parent commits `56d3c70` (box checkout; sim = `367da2a`) …
`9b3b5e3` (sim of master `9bb8f5a`), clean worktrees; written at `87ff19f`

## Question

Frozen checkpoints lose far more between the box sim (`367da2a`) and master `9bb8f5a` than the
individual rule-change entries predicted (scoreboard-pass entry, "numbers from preparation":
Hunchback Downtown `time_cost 0.2` seed 9401 76.4 → 38.5 wins, Hunchback Downtown reach 35.5 → 22.5,
Trebuchet Woodland 83.6 → 71.5, Locust Grasslands 82.1 → 69.0, Preta cells barely moved). Which
commit(s) take the wins away, by how much each, and is each a rule now matching Java that old
policies are not trained for, or a sim error that favours Princess?

## Hypothesis and prediction (written while the first sweep ran; before any per-commit number was read)

- The sum is the observation-order change (`f6983d3`, −4 to −14 on Woodland mirrors in its own
  entry) plus fire control (`054ebdd`, −8 Trebuchet) plus the damage-resolution branch; the
  Hunchback Downtown time-cost checkpoint's −38 is mostly `f6983d3`: its go-round is a fixed
  sequence of moves fitted to an enemy seen on its pre-move hex in moves-second rounds.
- Classification prediction: correct-rule-stale-policy for every step (each commit carries a Java
  pin), at 60 % confidence.

## Design and decision rule

- Paired greedy evals: `eval.py --deterministic --seed 1 --num-episodes 200 --no-save`, the first
  200 episodes of the recorded seed-1 stream, the checkpoint's own config (old start zones except
  at `44d9392`, which loaded old configs with the new default), at each first-parent commit that
  touches `megamek_gym/` in the range: `56d3c70 054ebdd 2d11cf6 7b2f8c1 63d7ed5 (merge of 8525c46)
  e187786 9681c36 f6983d3 61f3197 (merge of 13f19df) 44d9392 59421cf 6b98963 9b3b5e3`.
- A step is **attributed** when it moves a checkpoint by ≥ 7 win points (two paired SEs at 200
  games, roughly); the largest step is then characterised with per-game diagnostics on both sides
  of it.
- A step is **suspicious** when either (a) the commit's own Java pin does not cover the mechanism
  that moves the games, or (b) a sim-only `outcome_parity.py` run against the stored Java records
  moves *away* from Java on the affected unit, or (c) the per-game reading shows something no
  Java rule would produce (e.g. a unit acting on information it should not have). Otherwise it is
  correct-rule-stale-policy.

## Results

(filled in below)
