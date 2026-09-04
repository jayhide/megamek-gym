# Experiment Log

Curated record of training experiments: what was tried, what happened, and what to do next. One file per experiment (an experiment usually spans several runs). `runs/` is gitignored, so this log is the durable record — see the workflow in [docs/training.md](../training.md#curated-experiment-log--docsexperiments).

Proposed ideas and their status live in [BACKLOG.md](BACKLOG.md).

To start a new entry: copy [TEMPLATE.md](TEMPLATE.md) to `YYYY-MM-DD-<slug>.md`, fill in the hypothesis before launching, and add a row here when concluded.

## Index

Newest first.

| Date | Experiment | Question | Outcome | File |
|---|---|---|---|---|
| 2026-09-04 | gamma sweep | Is `gamma: 0.9` hiding the outcome-level headroom the oracle found? Sweep 0.9 / 0.95 / 0.99 on vs-Hunchback and desert mirror, 3 seeds. | Rejected: greedy win flat within noise on both setups (hb 46.3/44.7/44.4, desert 73.6/72.4/72.1) with a slight downward drift; sampled rolling win shows monotone harm on hb (45.9→34.0) but that is entropy (1.8→3.1), not policy quality. Costs: critic can't fit the longer horizon (EV 0.48→0.35), and desert 0.99 drifts into a 21-round lingering style (draws 1→11%) that trades losses for draws. Keep 0.9; compare arms on greedy eval when entropy diverges. | [2026-09-04-gamma-sweep.md](2026-09-04-gamma-sweep.md) |
| 2026-09-03 | Search oracle (ceiling vs optimizer) | Is the desert plateau (~67% greedy) a dice/map ceiling or an optimization gap? 1-ply greedy-rollout oracle, per-decision rescored regret, agent-drive vs oracle-drive. | Not a ceiling: oracle-drive wins 87% vs 67% baseline (100 games each; summed per-game regret predicts ≥ +10). Per-decision regret is tiny (0.015 excl. one game) and diffuse — hex choice among similar hexes, zero from facing, no situational bucket — plus one narrow defect (deterministic no-LOS stalemate on hill (7,2), ~1 pt). Next: behavior-clone / expert-iterate on the oracle. | [2026-09-03-search-oracle.md](2026-09-03-search-oracle.md) |
| 2026-09-03 | Reward shaping battery | Does dense shaping drown the win/loss objective (win_loss_scale sweep + potential-based shaping A/B)? | Rejected: shaping is ~7/8 of return magnitude (share 0.125) but is load-bearing — raising win/loss scale hurts monotonically (mirror 64.9→49.8, vs-HB 30.1→4.8; agent stalls for draws), and potential shaping ties on mirror but collapses vs-HB (11.9) for the same reason. Defaults unchanged; plateau question returns to ceiling-vs-optimizer (search oracle next). | [2026-09-02-reward-shaping.md](2026-09-02-reward-shaping.md) |
| 2026-09-02 | vf_coef sweep | Does the value gradient interfere with the policy via the shared encoder? | Confirmed, small: ~+2 end win on vs-Hunchback at vf_coef 0.25/0.05 (neutral on desert), mechanism verified in grad norms (value grad alone trips the 0.5 clip at vf 1.0). Critic EV unchanged even at 0.05 → separate critic deprioritized. Adopt 0.25 as default. | [2026-09-02-vf-coef.md](2026-09-02-vf-coef.md) |
| 2026-09-01 | Desert elevation follow-up | Was the desert wrapper-on outlier seed noise, elevation scaling, or channel suppression? | Outlier (+17.6) was a rare policy bifurcation — didn't replicate (fresh on-seeds: 68.0±0.3 vs off 65.2±0.4). Wrapper keeps a small real +2.8 on desert; `board_max` elevation scaling rejected (63.4). Defaults unchanged; static-channel ablation proposed. | [2026-09-01-desert-elevation-followup.md](2026-09-01-desert-elevation-followup.md) |
| 2026-09-01 | Critic head probe | Is the critic's global-average-pool the cause of the explained-variance plateau? | Rejected: all head designs within ~2 R² points offline; plateau is transition noise (next-state lifts R² 0.43→0.56). Next lever: separate critic / lower vf_coef. | [2026-09-01-critic-head-probe.md](2026-09-01-critic-head-probe.md) |
| 2026-08-31 | Remove obs normalization | Does dropping NormalizeObservation (fixed scaling only) help? | No net win-rate effect (2 ties, +8.6, −17.6 across 4 matched pairs); kept removed for train/eval consistency + stationarity. Desert outlier → seed replication pending. | [2026-08-31-remove-obs-normalization.md](2026-08-31-remove-obs-normalization.md) |
