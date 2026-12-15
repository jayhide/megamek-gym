# Entropy-coefficient anneal: does lowering `ent_coef` over the run help the greedy policy?

> **Bottom line** — *Entropy-coefficient anneal (D-015)* · kind `experiment` · verdict `prepared`
> **Q:** Does lowering `ent_coef` over training (0.05 → 0.005) beat a constant-0.05 control trained in the same file on greedy eval?
> **A:** Prepared, not dispatched: 18 runs + 36 chained evals (3 cells × constant / linear / late anneal × 2 seeds), ~81 lane-h, ~12.4 h wall on 8 lanes; decision rule committed before any run.

Date: 2026-12-15 · Status: **running** (dispatched 2026-12-15 16:49 UTC on master `45d7dae`, `runs/queue__20261215_164918`; queue file `configs/queue_ent_anneal_1215.yaml`, inbox name
`99zc-ent-anneal.yaml`; not dispatched: the box runs the known-reply breadth queue)
Git: megamek-gym `d4ba66f` (the keys, tests, configs) + this commit (entry, queue file). megamek unchanged (no Java).
Deploy = master at dispatch time, which carries the former `retrain-batch` (terminal-step reward, destroyed-location
armor): **compare only arms of this file**, never the `sb1202` scoreboard cells.

## Question

Direction D-015 ([B-176](BACKLOG-archive.md#b-176)). The recipe trains at a constant `ent_coef` 0.05. Scoreboard runs
end with a lot of entropy left: over the last 20 updates of the `sb1202` runs, Jenner Woodland 2.1 / 2.2 nats, Jenner
Desert 4.1 / 4.0, Trebuchet Desert 1.8 / 1.6 (first updates 4.3–5.2), and the entropy term (`ent_coef × ent`
≈ 0.1–0.2) dwarfs the policy loss (|pg_loss| ≈ 0.0003–0.01). PPO is on-policy: the rollouts, and so the critic's
targets and the advantages, are those of the noisy sampled policy, not of the greedy policy that is evaluated and
would be deployed. The gamma sweep measured how far apart the two are (sampled 34 vs greedy 44 % at 3.1 nats;
[gamma sweep](2026-09-04-gamma-sweep.md)) but nobody has trained with the noise taken out late. **Does annealing the
coefficient improve the greedy policy, against a constant-coefficient control on the same sim, cells and seeds?**

What a result changes: a clear gain makes the anneal a recipe candidate brought to the user (a recipe change is the
user's decision); no gain adds a row to `SUMMARY.md` "Tried and rejected". Opponent-agnostic: an optimizer setting,
nothing about Princess (CLAUDE.md design rule).

**Why training, not a cheaper form:** the mechanism is what the critic and the policy learn from lower-entropy
rollouts; a frozen checkpoint played greedy is already the eval, and no replay or eval-only arm changes the training
distribution. The predicted result is not "no change" on every cell (below), so the arm is an experiment.

**Already answered?** No. `SUMMARY.md` has no entropy result; "Tried and rejected" has none. The search-oracle entry
lists a late entropy anneal as an untested lever with a weak expectation (the policy mis-ranks confidently among a few
hexes rather than spreading over many: [search oracle](2026-09-03-search-oracle.md)); the August `cnn-low-ent`
configs (`configs/cnn_low_ent*.yaml`, constant 0.01) predate the CNN recipe and the experiment log, and have no entry.

## The keys (opt-in, default = today's training)

- `ent_coef_end` (default `null`): with a value, the entropy coefficient decays linearly from `ent_coef` to it.
  `null` = the constant `ent_coef`, as every earlier run.
- `ent_anneal_start` (default `0.0`, in [0, 1)): with `ent_coef_end`, the fraction of training at which the decay
  starts (`ent_coef` until then). Without `ent_coef_end` a non-zero value is refused.
- `train_ppo.ent_coef_at(cfg, update, num_updates)` computes it per update, with progress measured as the
  learning-rate anneal does, `(update − 1) / num_updates`, so the last update runs one step short of the end value
  (0.005 + 0.045 / 616 for `lin`). Each update passes it to `ppo_minibatch_backward(..., ent_coef=...)`; logged as
  `charts/ent_coef` only when annealing. Unset, `ent_coef_at` returns `cfg.ent_coef` itself and the loss line is the
  same expression as before.
- Behaviour changes with the keys unset: none in the gradient or logged scalars (evidence below). Incidental: every
  saved `config.yaml` / checkpoint config now carries `ent_coef_end: null` and `ent_anneal_start: 0.0` (older code
  reading such a config would see two unknown keys); `ppo_minibatch_backward` has a new keyword argument (default
  `None` = `cfg.ent_coef`). Set: the banner prints `Ent: 0.05 -> 0.005 from 0%`.
- Tests: `tests/test_ent_coef_anneal.py` (schedule values, validation, YAML round trip, a pre-key config loads
  constant, the minibatch gradient with `None` equals the one with `cfg.ent_coef` bit for bit and differs with
  another value, the queue's configs differ from their control only in the keys; after review: a 4-update
  `train_ppo.py` run, fresh and resumed from its update-2 checkpoint, hands every minibatch `ent_coef_at`'s value;
  the gradient is linear in the coefficient with the entropy bonus's sign; each `const` config equals its
  `sb1202` source but `exp_name`, and the queue's paths and seeds match). The two keys are in the run echo
  (`run_records.IMPORTANT_CONFIG_KEYS`).

**Bit-identity evidence (2026-12-15).** The same seeded short run (Jenner Desert `sb1202` config shrunk to 2 envs ×
32 steps × 4 updates, seed 11, CPU, `MEGAMEK_TORCH_THREADS=1`) trained in clean worktrees at `e9b54f0` (before the
keys) and `d4ba66f`: model sha256 `54320fd9d7ecf3d9…`, Adam state `c7545c1021c62120…` and all 35 non-timing
TensorBoard scalars identical across `e9b54f0` (twice), `d4ba66f` with the keys absent, and `d4ba66f` with
`ent_coef_end: null` + `ent_anneal_start: 0.0` written out. With `ent_coef_end: 0.005` the model differs
(`7f5e83e0…`) and `charts/ent_coef` reads 0.05, 0.03875, 0.0275, 0.01625.

**Smoke (workstation, `runs/queue__20261215_010519`, 2 lanes, 4/4 succeeded):** `lin` and `late` Jenner Desert
configs shrunk to 4 envs × 32 steps × 8 updates with a 10-episode chained eval each. `charts/ent_coef`: `lin` 0.05,
0.0444, 0.0388, 0.0331, 0.0275, 0.0219, 0.0163, 0.0106; `late` 0.05 × 5, 0.0388, 0.0275, 0.0163 (as the keys say);
saved configs carry the keys; both evals wrote their records.

## Cells, arms, seeds

Cells are chosen where the evidence says something is left to gain and the entropy is high, and with few draws so a
change reads as wins and losses rather than as standoff draws (Desert Mountain 2's parked-Princess cells, Hunchback /
UrbanMech / Preta / Locust Desert, are left out for that reason; Locust Desert is also seed-bifurcating):

| Cell | `sb1202` greedy (two seeds) | Draws | Final entropy | Why |
|---|---|---|---|---|
| Jenner Desert Mountain 2 | 62.3 (W−L +26.6) | 2 % | 4.1 / 4.0 | lowest-W−L cell with few draws; the most entropy left of the three |
| Jenner Woodland | 77.3 (W−L +56.8) | 2 % | 2.1 / 2.2 | the Jenner is the weakest open-board unit (67.6); a second board for the same unit |
| Trebuchet Desert Mountain 2 | 75.6 (W−L +57.1) | 6 % | 1.8 / 1.6 | the cell where the search oracle measured +20 headroom ([search oracle](2026-09-03-search-oracle.md), older sim); a second unit |

Arms (one config key apart; configs `configs/ent_anneal_1215/<cell>_<arm>_s<1|2>.yaml` = the cell's `sb1202` config,
`configs/open_board_retrain_1202/<cell>[_s9402].yaml`, with `exp_name cnn-mir-<cell>-<arm>-ea1215`):

- `const`: unchanged, `ent_coef` 0.05 throughout: the same-file control.
- `lin`: `ent_coef_end: 0.005`, linear from the first update (D-015 as written).
- `late`: `ent_coef_end: 0.005`, `ent_anneal_start: 0.5`: the first half at 0.05, then linear. The open design choice
  is the schedule's shape: an anneal from the start may cut exploration before the policy has found the fight;
  holding 0.05 for the first half keeps today's early training and only removes the noise late. Run as a parallel arm
  rather than decided (user preference for cheap config choices).

Seeds 9401 and 9402 per cell and arm (the scoreboard seeds; seeded trainer, so each arm's run of a seed shares its
first update's rollout with the control's). 3M steps each (38 envs × 128 steps × 616 updates). Evals: 2 × 1000
deterministic greedy episodes per run, eval seeds 1 and 2, the run's own config, chained in the queue file.

## Hypothesis and decision rule (committed before any run)

**Prediction.** Small. `lin` pooled +1 win point, `late` +1.5, both in the inconclusive band; if a cell moves it is
Jenner Desert (+3), the one that ends at 4 nats with sampled 58 vs greedy 62 % in training. Final entropy (last 20
updates) of both anneal arms at least 0.5 nats below the control on every cell (control ~2.2 / ~4.1 / ~1.7 on Jenner
Woodland / Jenner Desert / Trebuchet Desert), Jenner Desert under 3. A risk: the anneal could
cost exploration on Jenner Desert (`lin`) and turn wins into draws on the Desert cells.

**Metric.** Per run, greedy win % = mean of the two 1000-game evals; W − L the same way. Per cell, an arm's Δ = mean
over the two seeds of (arm − `const`, same seed). One arm at a time against `const`, in this order:

1. **Validity, per cell and arm.** The entropy comparison is same-seed: the anneal run's final entropy (mean of its
   last 20 updates) against the `const` run of the same seed and cell. A cell is valid for an arm when the anneal
   run's is at least 0.5 nats below the control's on both seeds. A cell failing validity is reported (per seed, with its Δ) but
   leaves the pool.
2. **Pool.** The pool is the arm's valid cells only: pooled Δ = mean of the valid cells' Δ, over their seed pairs
   (two per cell). Fewer than 2 valid cells: the arm's verdict is **inconclusive**, whatever the numbers.
3. **Harm check, every cell.** No cell's Δwin ≤ −2, valid or not.

- **Confirmed** (recipe candidate, brought to the user): pooled Δwin ≥ +2.5 **and** pooled Δ(W − L) ≥ +4 **and**
  every valid seed pair but at most one positive (Δwin > 0) **and** the harm check holds.
- **Rejected:** pooled Δwin ≤ +1.0 (negative included; ≤ −2.5 is recorded as harmful). If both arms are rejected,
  one row in `SUMMARY.md` "Tried and rejected".
- **Inconclusive:** anything between, or fewer than 2 valid cells. No recipe change; a follow-up direction only if
  one cell gains ≥ +4 on both seeds (then that cell alone with three more seeds).
- If both arms are confirmed, the one with the larger pooled Δ(W − L) is the candidate; within 2 points, `lin`
  (one key).
- Two arms are each compared with the same control and no multiple-comparison correction is applied: with two
  shots at the +2.5 bar, a confirmation is a candidate for the user, not a settled result.

Noise: one run's greedy win has a seed spread of ~2 points (Woodland Trebuchet 81.2 ± 1.9; BASELINES: `s` 1.51 over
46 retrain seed pairs), so a seed-pair difference has an sd of ~2.7 and the mean of six ~1.1: +2.5 is about 2.3
standard errors, +1.0 under one. Reported per seed and per cell, never only pooled; draw shares beside each cell (an
anneal arm whose draws rise ≥ 5 points on a cell is named).

## Cost

Per-run wall times of the same cells in the `sb1202` queue (8 lanes busy): Jenner Woodland 5.1 h, Jenner Desert
4.4 h, Trebuchet Desert 3.4 h; evals ~6 min each. 18 runs ≈ 78 training lane-h + ~3.6 eval lane-h ≈ 81 lane-h;
longest-first list scheduling on 8 lanes ≈ **12.4 h** wall, 14.2 h if master's sim is 15 % slower than `39f3d84`
(the retrain-batch changes have not been timed on the box).

## Dispatch (not done here)

After the known-reply breadth queue drains: `git push box master` (master ≥ this commit; it carries `retrain-batch`
too) and `docker compose restart queue`, then the runbook's atomic drop of `configs/queue_ent_anneal_1215.yaml` as
`99zc-ent-anneal.yaml`. Check before: `poetry run python train_queue.py configs/queue_ent_anneal_1215.yaml --parallel
8 --dry-run` (54 commands). The container's start command rebuilds the compiled pathfinder for the deployed sources
(`compose.yaml`), so the restart covers it.

## Runs

Not dispatched.

## Results

## Conclusion

## Next steps
