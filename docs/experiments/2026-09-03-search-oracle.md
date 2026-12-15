# Search oracle: ceiling vs. optimization gap on desert

> **Bottom line** — *Search oracle: ceiling vs optimizer* · kind `diagnostic` · verdict `measured`
> **Q:** Is the desert plateau (about 67 % greedy) a dice and map ceiling or an optimization gap?
> **A:** Not a ceiling: a 1-ply rollout oracle wins 87 % vs 67 % (vs Hunchback 70 vs 50). Per-decision regret is tiny and diffuse over similar hexes, so cloning the oracle was tried next.

Date: 2026-09-03 · Status: concluded
Git: megamek-gym `bd69051`, megamek `840699c457`

## Hypothesis

Win rates on desert plateau at ~65–68% (stochastic eval) and the reward-shaping
battery ruled out objective mismatch. Two explanations remain: a ceiling
imposed by dice and map, or an optimization gap the policy could close. A
1-ply search oracle distinguishes them: at each RL decision, clone the sim
game, score candidate actions by the win fraction of M rollouts (trained policy
greedy, Princess opposing, independent dice per rollout), and measure regret =
value(best candidate) − value(agent's action), re-scored with fresh rollouts
to remove the best-of-k selection bias.

Pre-registered decision rule (rescored regret, aggregated over ≥ 1000
decisions):

- **Ceiling**: mean regret < 0.03 and no situation bucket (round, range band,
  approach, facing, initiative, HP) with n ≥ 100 above 0.06. The oracle-drive
  live win rate then sits within ~5 points of the greedy baseline.
- **Learnable failure**: mean regret > 0.08, or any bucket with n ≥ 100 above
  0.15. Oracle-drive win rate ≥ baseline + 10 points confirms the headroom
  independently of the regret estimate.
- In between: report as inconclusive; raise M / games before concluding.

Secondary reads: `by_best_differs_by` says whether regret is about *where*
to go (hex) or *how to stand* (facing); `agent_rank_hist` says how often the
agent's action is the oracle's top choice; `best_source_hist` says whether
the oracle's improvements come from the policy's own top-k (a ranking error)
or from random candidates (a blind spot).

Caveats going in: regret is a lower bound on true max regret (1-ply, greedy
rollouts, finite candidates); a systematic later blunder caps every branch
equally and hides headroom at earlier decisions — that is what the
behavior-cloning follow-up in the backlog is for. Value = win fraction, so a
stall-for-draw policy scores 0; check the draw counts before interpreting.

## Setup

- Checkpoint: `runs/cnn-desert-vf025__9201__20260902_013523/checkpoints/latest.pt`
  (default composition, `normalize_obs: false`, `vf_coef: 0.25`)
- Baseline: `poetry run python eval.py --checkpoint <ckpt> --num-episodes 100 --deterministic --seed 1 --label "oracle baseline"`
  — greedy eval win rate, the comparable number for the oracle's live win rate.
- Oracle: `--k 8 --n-random 4 --rollouts 32` with facing alternatives and
  rescoring (defaults), `--max-rollout-rounds 40`, 100 games, `--seed 1`.
- Two runs: `--drive agent` (regret along the agent's trajectory) and
  `--drive oracle` (oracle win rate).
- Expected cost: ~17 candidates × 32 + 64 rescore ≈ 600 rollouts per decision,
  ~35–55 s single-core; ~13 core-minutes per game; ~2 h per drive mode on 12
  workers. Measured on one full-default game (seed 1, 12 decisions, single core): 13.5 s/decision on average (27–31 s for round 1–2 decisions, <5 s from round 9 on as rollouts terminate early), 167 s per game → 100 games ≈ 25 min per drive mode on 12 workers.

Commands:

```bash
poetry run python search_oracle.py --checkpoint runs/cnn-desert-vf025__9201__20260902_013523/checkpoints/latest.pt \
  --num-games 100 --k 8 --n-random 4 --rollouts 32 --drive agent  --workers 12 --seed 1 --label "desert k8 M32 agent-drive"
poetry run python search_oracle.py --checkpoint runs/cnn-desert-vf025__9201__20260902_013523/checkpoints/latest.pt \
  --num-games 100 --k 8 --n-random 4 --rollouts 32 --drive oracle --workers 12 --seed 1 --label "desert k8 M32 oracle-drive"
```

## Runs

Checkpoint `cnn-desert-vf025__9201__20260902_013523/checkpoints/latest.pt` (2.9M steps), 100 games each, seed 1, k=8 + 4 random + facing alternatives (~17 candidates), M=32, rescored.

| Run | Live W/L/D | Live win | Decisions | Mean regret (rescored) | Median | Un-rescored | s/decision | Record |
|---|---|---|---|---|---|---|---|---|
| `eval.py --deterministic` baseline | 67/—/— | **67.0%** | — | — | — | — | — | `evals/eval_20260903_203343.json` |
| `--drive agent` | 67/31/2 | **67.0%** | 1042 | +0.040 | 0.000 | +0.114 | 32.6 | `oracle/oracle_20260903_213430.json` |
| `--drive oracle` | 87/12/1 | **87.0%** | 1075 | +0.010 | 0.000 | +0.089 | 34.2 | `oracle/oracle_20260903_224436.json` |

## Results

**Sanity.** Agent-drive live win rate equals the greedy baseline exactly (67.0%), so the search does not perturb the live game. Rescoring removed most of the apparent gap: best-of-17 selection on M=32 estimates inflates regret from 0.04 to 0.11 (agent-drive) and 0.01 to 0.09 (oracle-drive). The `agent_rank_hist` / `best_source_hist` / "mean value agent vs best" lines are computed on the un-rescored values and carry no evidence.

**Agent-drive regret is dominated by one game.** Game 99 is a deterministic stalemate: from round 14 the agent stands on the hill at (7,2) (elevation 3), 2 hexes from the enemy with no LOS; neither unit moves for 27 rounds and the game truncates as a draw. At each of those 24 decisions the oracle finds that stepping down to (9,1) (distance 4) wins 32/32 rollouts while staying draws 32/32 — regret exactly 1.0. Excluding game 99: mean regret 0.0145 (SE ≈ 0.004), median 0, no situational bucket above 0.03. The summary's "late game / holds / facing 2" pattern is entirely that game. The same hill recurs: game 52 (the other draw) sat on it at rounds 12–15, game 84 (loss in 6 rounds) ended there. Greedy evaluation exposes this loop; a sampling policy breaks it by chance (training-time draws ≈ 1.6%).

**Oracle-drive shows 20 points of headroom.** 87% vs 67% (difference SE ≈ 6 points). Per-decision regret is small but there are ~10 decisions per game: the summed rescored regret along the oracle trajectory is 0.104 per game (SE 0.034), which by the performance-difference lemma predicts ≈ 77% — the observed 87% is ~1.7 SE above that, so the true headroom is somewhere in 10–20 points. Facing contributes nothing (`best_differs_by = facing` regret −0.007 in both runs); all gain is hex choice.

**The policy is confidently mis-ranking, not indifferent.** Using the policy's own destination logits stored with each top-k candidate: at decisions with rescored regret 0.1–0.5 the agent's hex holds ~50% of the top-k probability mass while the oracle's hex holds ~9% and sits at rank 3 (median) in the policy's ranking; at zero-regret decisions the oracle's hex is the agent's (rank 0). So the better hex is inside the top-k — the encoding surfaces it — but the network has learned a wrong, confident ordering among hexes it already considers. That is a learning-signal (variance) problem, not entropy flattening a near-tie, and not a hex the CNN cannot see.

**The headroom is diffuse.** In oracle-drive, the 90 decisions with rescored regret > 0.15 are spread over 57 games and all round buckets (34 in rounds 1–3), 81/90 differ by hex not facing, and the oracle's hex usually shares the agent's approach category (opens→opens 26, closes→closes 18), LOS status (81/90 same), and elevation (51/90 both at 0). No bucket — round, range band, approach, facing, initiative, HP — carries it. The policy is choosing the wrong hex among similar-looking hexes, not the wrong kind of hex. Round-1 values are fine (agent 0.713 vs best 0.736, rescored).

## Replication (2026-09-04): vs-Hunchback and a second desert seed

Same oracle settings (k=8 + 4 random + facing alternatives, M=32, rescored, seed 1, 100 games per drive mode, 12 workers). Baselines are greedy `eval.py --deterministic` runs (200 episodes).

| Setup | Checkpoint | Greedy baseline | Agent-drive live | Oracle-drive live | Headroom | Summed regret / game (oracle-drive) | Records |
|---|---|---|---|---|---|---|---|
| Desert mirror (original) | `cnn-desert-vf025__9201` | 67.0 (100 ep) | 67/31/2 = 67.0 | 87/12/1 = **87.0** | **+20** | 0.104 (SE 0.034) | `oracle_20260903_2134*`, `oracle_20260903_2244*` |
| Woodland vs-Hunchback | `cnn-hb-vf025__9201` | 52.0 (`evals/eval_20260904_112004`) | 50/48/2 = 50.0 | 70/29/1 = **70.0** | **+20** | 0.126 (SE 0.033) | `oracle/oracle_20260904_172717.json`, `oracle/oracle_20260904_184731.json` |
| Desert mirror, 2nd training seed | `cnn-desert-vf025__9202` | 74.5 (`evals/eval_20260904_202203`; an independent 200-ep eval at seed 2 also gave 74.5) | — | 84/15/1 = **84.0** | **+9.5** | 0.051 (SE 0.030) | `oracle/oracle_20260904_202137.json` |

Vs-Hunchback agent-drive: 1113 decisions, mean rescored regret 0.011, median 0, summed 0.120/game (SE 0.039), 40 s/decision (longer games: 11.2 rounds vs 10.4 on desert).

**The optimization gap generalises.** Vs-Hunchback reproduces the desert result almost exactly: +20 points (50 → 70, difference SE ≈ 7), and the summed per-game regret (0.12) again predicts roughly half of it — the same "compounding beyond 1-ply" pattern as desert. The stronger desert seed (74.5 greedy) has less room but lands at essentially the same oracle-drive ceiling (84 vs 87, within noise), which suggests that ~85% is what policy + 1-ply search reaches on desert regardless of which policy of this recipe you start from; the seed-to-seed greedy spread (67 vs 74.5) is variation in how much of that the policy itself captured.

**Same structure everywhere.** In every run the gap is hex choice, not facing (`best_differs_by = facing` regret −0.004 to −0.010), and no situational bucket concentrates it: the largest vs-Hunchback bucket is `adjacent` at +0.03 (n=50) and rounds 11+ at +0.017. Where the oracle's hex is in the policy's top-k (about 45% of decisions), it sits at median rank 3 with 5–7% of the top-k softmax mass against 58–73% on the agent's hex — the same confident mis-ranking as desert, and the policy is *more* confident vs-Hunchback (73% on its own hex) than on desert (51%). Random candidates supply the best move at 11–14% of decisions in all runs, so the top-k pruning is not hiding most of the headroom. On vs-Hunchback 320/325 high-regret overrides are at the agent's elevation and 266/325 share its LOS status (Woodland is flat; the difference is woods/range geometry rather than height).

**No new narrow defect.** The desert hill (7,2) stalemate does not recur on the second desert seed (no standing-still decisions after round 25). Vs-Hunchback has a few long games (rounds 33–41, 2 draws in agent-drive) but these are low-HP standoffs where the oracle agrees standing still is best (agent value ≈ best value ≈ 0), i.e. lost positions being dragged to a draw, not a learnable loop.

## Conclusion

**Not a ceiling.** The desert plateau (~67% greedy, 65–68% stochastic) leaves at least ~10 and probably ~20 points on the table for this policy class — replicated 2026-09-04 on vs-Hunchback (+20, 50 → 70) and a second desert seed (+9.5, 74.5 → 84; same ~85% oracle-drive ceiling), reachable with 1-ply search over the policy's own top-k plus a few random moves. Per the pre-registered rule the oracle-drive criterion (≥ baseline + 10) fires; the per-decision mean-regret thresholds (0.03 / 0.08) were mis-calibrated — they ignore that ~10 decisions per game compound, so 0.015/decision is already ~15 points/game. Use per-game summed regret in future.

Two distinct findings: (1) a narrow, fully learnable defect — the deterministic no-LOS stalemate on hill (7,2), worth ~1 point (one draw → win) and only visible under greedy play; (2) a diffuse fine-positioning gap worth 10–20 points that no situational feature isolates, mostly among same-elevation, same-LOS hexes in the open.

**Can the PPO recipe close it?** Probably only partially. The hexes differ by 2–5 pts of P(win); PPO sees one noisy return per state (dice, initiative, opponent; critic EV ≈ 0.4) and never revisits a state, whereas the oracle resolves the same difference with 32 paired rollouts from an identical state. Prior recipe experiments moved a few points at most (normalization: none; vf_coef: ~+2; shaping variants: neutral or harmful), and the oracle's preferred hex matches the agent's on every axis the shaping terms encode (range band, LOS, elevation, approach), so no existing term distinguishes them. Untested cheap levers: `gamma` (0.9 discounts a round-10 win to 0.35 at round 1 — tilts toward near-term shaping), late entropy anneal (weak expectation given the confident mis-ranking). A new per-destination feature/shaping term that encodes Princess's deterministic reply to each candidate hex would distil the rollouts' first step, at a sim-throughput cost to benchmark first.

## Next steps

- **Behavior-clone the oracle** — tooling landed 2026-09-05, see [2026-09-05-behavior-clone-oracle.md](2026-09-05-behavior-clone-oracle.md). Original note: from the agent's own observations: the two decisions JSONLs (2117 decisions, every candidate's rescored/initial counts) are the seed dataset; an oracle-drive run at 500+ games gives enough for a clone. Clone matches oracle ⇒ PPO optimization gap; clone falls short ⇒ the encoding cannot distinguish the hexes the oracle prefers.
- **Expert iteration** is the direct use: since the diffuse gain is hex ranking among similar hexes, train the dest head toward the oracle's rescored values (or its argmax) on oracle-labelled states rather than waiting for PPO to find them.
- **Stalemate breaker**: detect N consecutive rounds with no movement and no LOS on both sides during eval, or add a small per-round cost — cheap, ~1 point, and removes a greedy-eval artifact.
- ~~Re-run the oracle at a second seed / on the vs-Hunchback matchup before generalising the 20-point figure.~~ Done 2026-09-04 (see Replication): +20 on vs-Hunchback, +9.5 on the second desert seed.
- ~~**Gamma sweep**~~ Rejected 2026-09-04 ([2026-09-04-gamma-sweep.md](2026-09-04-gamma-sweep.md)).
- **Princess-reply feature**: per-destination channel or shaping term computed from the sim's deterministic Princess response to each candidate hex (range/LOS/expected exchange after her move). Benchmark the per-step cost (one Princess evaluation per reachable hex) before building.
