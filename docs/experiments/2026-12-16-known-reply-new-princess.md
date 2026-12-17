# Known reply on the new Princess: does its record hold on cells it has not seen?

> **Bottom line** — *Known reply on the new Princess (D-028)* · kind `experiment` · verdict `mixed`
> **Q:** Is the known-reply block (zero fill) still never below a reach-only control, on three unmeasured cells and one anchor, against the post-`66c6f3b` Princess?
> **A:** Holds-smaller: no cell hurts, none gains. G +4.0 Locust, +2.6 Preta, +2.1 Treb (T-780 planes), +1.1 Hbk Desert (was +12: reach now 67.3); mean +2.5 win points at 1.2-1.45x a reach run's box time.

Date: 2026-12-16 · Status: concluded 2026-12-17 (box, master `f75a1c2`, `runs/queue__20261216_210309`)
Git: megamek-gym = master at dispatch (≥ `4cdafd3`), recorded per run in `run.json`; no code change (configs, a queue
file, a config test and this entry); megamek unchanged (no Java).

## Question

Direction D-028, following [breadth](2026-12-09-known-reply-breadth.md) and [known reply](2026-12-08-known-reply.md).
`known_reply_channels: true` + `known_reply_fill: zero` (`kzero`) was never below a same-file reach control in seven
cells and gained in four (mean +5.6 win points, 1.31x a reach run's box time). Whether it becomes the default reply
block is the user's open decision (T-260, STATE "Waiting on the user" 1). All of that evidence is from the Princess
before the upstream port batch (`66c6f3b`: defensive posture, hold credit, new long-range targets, fewer kicks and
sprints), which changed every seeded game. **Does kzero keep its record, never below reach and gains where the old
Princess gave them, against the new Princess, on cells it has not been measured on?**

What a result changes: the evidence under T-260. *Holds* → the recommendation (kzero as the reply block of the batch
retrain) stands, now on eleven cells and both Princesses; *breaks* → it is withdrawn until the cell that hurts is
diagnosed. This entry changes no default, config or BASELINES column.

Design rule (CLAUDE.md "Project Goal"): the block's hex is a rules fact (the enemy's hex once it has moved or cannot
move); its two expected-damage planes come from the sim's port of Princess's fire control, which also fires the agent
today: opponent-agnostic only until firing is the agent's (breadth caveat, unchanged).

**Why training, not a cheaper form:** the question is what a policy trained with the block does against this opponent;
the frozen kb1209 checkpoints played against the new Princess would measure staleness, not the block. Not predicted
"no change" (below). **Already answered?** No: no reply-block run since `66c6f3b` (D-029 trains reach only).

## Cells

Not measured before with any known-reply arm, low enough draws to read as wins and losses, no Downtown (its passive
start list is stale against the new Princess, T-400), and one anchor from the old record:

| Cell | Why | `sb1202` greedy, old Princess (context only) |
|---|---|---|
| **Locust LCT-1V Woodland** | A unit no reply block has trained on; the fastest unit, most plan calls per decision (block costliest); loss-driven (draws 0.4 %). D-029 trains the same reach configs on the new Princess (reproduction guard, below) | 76.6 (77.4 / 77.6 s1, 73.5 / 77.9 s2) |
| **Preta C-PRT-O Invictus Woodland** | Old pred gain +2.4 (og1206), small: tests "costs nothing where little is to gain" on a second Woodland unit | 81.0 |
| **Trebuchet TBT-5S Desert Mtn 2** | A unit no known-reply arm has trained on; old pred gain +3.2, oracle +5.0 (og1206); a Desert cell decided by losses (6 % draws), not the standoff | 75.6 |
| **Hunchback HBK-4G Desert Mtn 2** (anchor) | The old record's largest gain (+12.0, kr1208: reach 58.7, kzero 70.7, draws decided): re-measured to see whether the gain's size survives the new Princess's posture / hold credit. The cheapest of the four old gain cells | 58.7 / 70.7 (kr1208 reach / kzero) |

Left out: Jenner Woodland (old pred +2.2; kzero ~10.4 h per run on the new Princess, 33 lane-h for a second Jenner
cell); Jenner Desert as the anchor (28 lane-h against Hunchback Desert's 17); Locust Desert (seed-sensitive in both
scoreboards, 52 / 70); Grasslands cells (7–10 h reach runs; Hunchback Grasslands already read flat); BattleForce 2
(`sb1130` is an older deploy, and the board's buildings are where master's latest Princess changes landed).

## Arms

Per cell, seeds 9401 / 9402, the recipe's 3M steps / cap 40, constant `ent_coef` 0.05 (the recipe as it stands; the
anneal is D-029's open question). Every config = the cell's `sb1202` config
(`configs/open_board_retrain_1202/<cell>[_s9402].yaml`) with `exp_name cnn-mir-<cell>-<arm>-kn1216` and, for kzero, the
two keys (`configs/known_reply_np_1216/`; pinned by `tests/test_known_reply.py::test_new_princess_queue_configs`).

| Arm | Keys added | Role |
|---|---|---|
| **reach** | — | same-file control |
| **kzero** | `known_reply_channels: true`, `known_reply_fill: zero` | the candidate |

4 cells × 2 arms × 2 seeds = **16 runs + 32 chained evals** (2 × 1,000 deterministic greedy games, eval seeds 1 / 2,
own config), one queue file `configs/queue_known_reply_np_1216.yaml`, longest first.

**Reproduction guard (free).** The reach configs of Locust and Preta Woodland equal D-029's `const` configs but for
`exp_name` (which no stream reads), and master's changes since D-029's deploy `ede0a2a` touch Princess only on building
hexes (roof steps, T-640 / T-641: game hashes re-recorded for Downtown and Jenner BattleForce 2 cells only; trainer
unchanged). So reach Locust / Preta Woodland should reproduce `cnn-mir-{locust,preta}-woodland-const-ea1216` exactly
(training totals and eval records): a direct check that the dispatch head trains as `ede0a2a` did. Reported, not a gate.

## Cost (measured on master `4cdafd3`)

Workstation, 2026-12-16, clean worktree at `4cdafd3`, compiled pathfinder (fingerprint `d7c9b24c4bdd4180`),
`tools/bench/pred_step_profile.py`, 30 greedy games (seeds 1–30), one torch thread, 3 processes at a time, **the machine
loaded by another agent's 8-worker job (load average ~11 of 16 threads)**, so absolute ms are high; the ratios are the
reading. Reach configs with a reach checkpoint of the cell (D-029 `const` where it exists); kzero configs with a stand-in
policy of the same width (the old pred checkpoint of the cell, og1206; Locust: the Jenner Desert kzero checkpoint;
anchor / calibration cells: their own kb1209 checkpoints). "Block" = the kzero planes' own time (fire-control plan,
to-hit, planes, ghosts).

| Cell | reach env ms | kzero env ms | block ms | plan calls / decision | reach box h | kzero box h (est.) |
|---|---|---|---|---|---|---|
| Locust Woodland | 27.47 | 40.00 (random policy 25.70 → 39.66) | 15.9 | 80.6 | 6.7 (D-029, new Princess) | 9.4 |
| Preta Woodland | 11.43 | 25.46 | 10.4 | 55.0 | 5.4 (D-029, new Princess) | 7.2 |
| Trebuchet Desert | 8.80 | 12.96 | 4.9 | 12.3 | 4.3 (3.4 × 1.25) | 5.1 |
| Hunchback Desert | — | — | — | — | 4.0 (3.2 × 1.25) | 4.4 (kr1208 ratio 1.10) |
| *Jenner Desert (calibration)* | 20.04 | 39.34 | 19.0 | 47.8 | 4.33 (kb1209) | 7.62 (kb1209, measured) |
| *Hunchback Woodland (calibration)* | 6.34 | 9.41 | 3.4 | 13.7 | 3.76 (kb1209) | 4.15 (kb1209, measured) |
| *Jenner Woodland (not run)* | 27.30 | 50.37 | 23.8 | 55.2 | 6.3 (5.05 × 1.25) | 10.4 |

Estimate: kzero h = reach h + 0.17 h per block ms (Jenner Desert's kb1209 calibration, the higher of the two: Hunchback
Woodland gives 0.115). Reach factor 1.25x `sb1202` where D-029 has no new-Princess run (D-029 measured 1.02x Locust,
1.35x Preta, ~0.95x Hunchback Woodland).

**The block's cost relative to reach is unchanged by T-590.** T-590 sped up `reply.predict_replies` (the
`princess_reply_channels` oracle); the kzero block never calls it (oracle calls 0.0 per decision in every kzero
profile): its cost is Princess's fire-control plan per candidate destination. Against the breadth's quiet-machine
reading on `c410f7e`, kzero / reach env time is 1.96x vs 2.04x on Jenner Desert and 1.48x vs 1.67x on Hunchback Woodland:
the sim (Princess) part grew, the block did not.

**Total ~93 training lane-h + ~4 eval lane-h.** Schedule (first ready entry in file order; evals ahead of training):
Locust kzero ×2, Preta kzero ×2, Locust reach ×2, Preta reach ×2 fill the 8 lanes; Trebuchet kzero ×2 start at ~5.4 h,
Hunchback Desert kzero ×2 at ~6.7 h, Trebuchet reach ×2 at ~7.2 h, Hunchback Desert reach ×2 at ~9.4 h: **~13.5 h
wall** (lower bound 93 / 8 = 11.6 h; ~15.5 h if every run is 15 % longer).

## Hypothesis and predictions (committed before any run)

The block's planes summarise weapon ranges, arcs and to-hit per destination where the enemy's hex is known; that
helps a loss-driven cell whichever Princess plays, so the record (never below reach) should hold. The new Princess's
defensive posture and hold credit change how standoffs arise, which is where the old record's largest gains came from
(Preta / Hunchback Desert: draws decided), so the anchor's gain may shrink.

G = kzero − reach (win %, two-seed mean of 2,000-game per-run means); Δ(W − L) likewise.

| Quantity | Prediction | Confidence |
|---|---|---|
| G, Locust Woodland | central +3; "gains" | 30 % |
| G, Preta Woodland | within ± 3 (central +2) | 70 % |
| G, Trebuchet Desert | central +3; "gains" | 30 % |
| G, Hunchback Desert (anchor) | central +8; "gains" | 60 % |
| any cell "hurts" | yes | 15 % |
| reach Locust / Preta Woodland = D-029 `const` exactly (totals and eval records), both seeds | yes | 85 % |
| branch | holds-intact 50 %, holds-smaller 35 %, breaks 15 % | — |
| each run within ± 25 % of the cost table | yes | 60 % |

Resolution: a difference of two two-seed means has SE ≈ 1.7 win points (breadth), W − L about twice that.

## Decision rule

Per run: both eval seeds pooled (2,000 games), greedy W / L / D. Per cell and arm: mean of the two training seeds.

0. **Validity.** Every run completed (616 updates, 2,996,224 steps), the dispatch head recorded in `run.json` with the
   compiled pathfinder; deploy-zone hash in every eval. A cell whose two reach seeds are > 10 points apart is
   **seed-sensitive**: its G is reported, not read. The reproduction guard is reported; a failure there is named
   (another training function than `ede0a2a`) but does not void the same-file comparisons.
1. **Per cell** (the breadth's rule, unchanged):
   - **gains** — G ≥ 5 **and** Δ(W − L) ≥ 5 **and** both kzero seeds above both reach seeds;
   - **hurts** — G ≤ −3 **or** Δ(W − L) ≤ −5;
   - **flat** — anything else ("small +" when G ≥ 2 with seeds separated).
2. **Overall**, over the four read cells:
   - **breaks** — any cell hurts: the record does not hold on the new Princess; the recommendation under T-260 is
     withdrawn until the cell is diagnosed (W / L / D split, `loss_anatomy.py` on both arms' checkpoints).
   - **holds-intact** — no cell hurts and the anchor gains: the record and the size of the Desert gain both survive the
     new Princess; recommendation under T-260 unchanged (kzero as the batch retrain's reply block, reach kept as the
     column it is compared to).
   - **holds-smaller** — no cell hurts, the anchor does not gain: safe as a default on the new Princess, but the old
     record's size (+5.6 mean, driven by the Desert stands) is not carried over; the recommendation stands with the
     new size stated, and the cost / gain trade goes to the user as such.
3. **Always reported:** per run W / L / D and W − L; G and Δ(W − L) per cell; the mean G over the three new cells and
   over all four; the anchor against kr1208 (reach 58.7 / kzero 70.7, old Princess) and the Woodland reach arms against
   D-029; draw shares where they move ≥ 5 points; box hours per arm against the table; every prediction scored.

## Runs

- 2026-12-16 21:01 UTC: master `f75a1c2` (= `4cdafd3` + this entry's configs) deployed after D-029 drained (daemon
  restarted, compiled pathfinder rebuilt, fingerprint `d7c9b24c4bdd4180`, the one timed on the workstation); smoke
  `docker-smoke__950136670__20261216_210203` completed on `f75a1c2`, `pathfind.form: compiled`.
- 2026-12-16 21:03 UTC: dispatched as `99ze-known-reply-np.yaml`, queue `runs/queue__20261216_210309`; 8 lanes (Locust /
  Preta Woodland, both arms, both seeds), every `run.json` on `f75a1c2` (clean), compiled. At update 6–10: Locust kzero
  85–86 SPS, ETA ~9.6 h (table 9.4); Locust reach 107–111, ~7.5 h (6.7); Preta kzero 111, ~7.4 h (7.2); Preta reach
  132–140, ~6.0 h (5.4). Projected drain ≈ 11:00–11:30 UTC 2026-12-17 (~14 h wall).

**Interruption.** The box went down for a disk replacement during the first eight runs (Locust and Preta Woodland, both arms, both seeds) and was back at 01:57 UTC on 2026-12-17. The daemon resumed all eight from `latest.pt`; both arms of each cell were interrupted alike. A resumed run is not bit-identical to an uninterrupted one.

**Input error found during the runs (2026-12-16, before any Trebuchet result).** The reply block's expected-damage planes count one missile of a cluster rack (T-780): the Trebuchet's two SRM 6 count 2 points each on a hit instead of about 8. Only the Trebuchet Desert cell is touched; the Locust, Preta and Hunchback mirrors have no cluster weapon. Both Trebuchet kzero runs trained on the understated planes. The decision rule is unchanged; a Trebuchet reading is a reading of the block with that error, and is said to be so.

## Results

Read on the workstation 2026-12-17 from the synced records (`runs/*-kn1216__*`): per-run figures from the eval
records' episodes (each record's summary checked against its episodes), not from `read.py` [M,
`runs/analysis/known_reply_np_1216/closeout.py` → `closeout.txt`]. `read.py` gives the same verdicts but rounds each
seed to 0.1 before averaging (G off by ≤ 0.07) and has no "small +" label.

**Validity (step 0): every run valid.** 16 / 16 `completed`, 616 updates, 2,996,224 steps, `f75a1c2` clean, compiled
pathfinder `d7c9b24c4bdd4180`, 0 crashes; every run has two greedy evals (seeds 1 and 2, 1,000 episodes each, on the
final checkpoint, deploy-zone hash `ba2eda63870c`, commit `f75a1c2`). No cell is seed-sensitive (reach seed gaps
0.5–2.6 points).

**Interruption (disk swap).** The eight Woodland runs (Locust and Preta, both arms, both seeds) and only those have two
sessions: aborted 01:50:29–01:50:30 UTC, resumed 01:57:11–01:57:27 from `latest.pt` (`run.json` `resume`), at
update 300 / 300 (Locust kzero), 375 / 400 (Locust reach), 400 / 400 (Preta kzero), 500 / 475 (Preta reach), i.e. the
last 25-update checkpoint, so up to 25 updates were trained twice. Same moment for all eight, both arms of each cell
hit alike, but not at the same point of training (the faster reach arm was further along). Trebuchet and Hunchback
Desert ran after it, one session each.

**Reproduction guard: holds up to the interruption, not after it.** Reach Locust / Preta Woodland against D-029's
`const` runs (`ede0a2a`, same config but `exp_name`): `losses/value_loss` is identical at every update up to the
resume step (1,824,000 / 1,945,600 Locust, 2,432,000 / 2,310,400 Preta) and differs from the first update after it
[M, `repro_guard.py` → `repro_guard.txt`]. The dispatch head trains as `ede0a2a` did; a resumed run reseeds its envs and
trainer from the first update it plays (no RNG state is checkpointed, `docs/training.md` "Evaluation"), so totals and evals differ: greedy win %, kn1216 reach
vs D-029 const, Locust 75.3 / 73.5 vs 75.6 / 74.8, Preta 83.9 / 86.5 vs 85.0 / 86.5.

### Per run (2,000 greedy games: eval seeds 1 + 2)

| Cell | Arm | Seed | W | L | D | W − L | s1 W / L / D | s2 W / L / D | box h |
|---|---|---|---|---|---|---|---|---|---|
| Locust Woodland | reach | 9401 | 75.30 | 23.25 | 1.45 | +52.05 | 75.8 / 23.1 / 1.1 | 74.8 / 23.4 / 1.8 | 7.61 |
| | reach | 9402 | 73.50 | 25.00 | 1.50 | +48.50 | 74.3 / 24.2 / 1.5 | 72.7 / 25.8 / 1.5 | 7.30 |
| | kzero | 9401 | 77.10 | 22.35 | 0.55 | +54.75 | 76.2 / 23.3 / 0.5 | 78.0 / 21.4 / 0.6 | 9.13 |
| | kzero | 9402 | 79.75 | 19.65 | 0.60 | +60.10 | 79.5 / 20.0 / 0.5 | 80.0 / 19.3 / 0.7 | 9.08 |
| Preta Woodland | reach | 9401 | 83.90 | 13.90 | 2.20 | +70.00 | 83.2 / 14.2 / 2.6 | 84.6 / 13.6 / 1.8 | 5.88 |
| | reach | 9402 | 86.50 | 10.85 | 2.65 | +75.65 | 86.7 / 10.5 / 2.8 | 86.3 / 11.2 / 2.5 | 6.07 |
| | kzero | 9401 | 87.85 | 9.95 | 2.20 | +77.90 | 87.1 / 10.5 / 2.4 | 88.6 / 9.4 / 2.0 | 7.20 |
| | kzero | 9402 | 87.80 | 10.20 | 2.00 | +77.60 | 87.9 / 9.7 / 2.4 | 87.7 / 10.7 / 1.6 | 7.03 |
| Trebuchet Desert | reach | 9401 | 82.40 | 12.80 | 4.80 | +69.60 | 81.6 / 12.9 / 5.5 | 83.2 / 12.7 / 4.1 | 3.76 |
| | reach | 9402 | 81.95 | 12.95 | 5.10 | +69.00 | 81.6 / 12.6 / 5.8 | 82.3 / 13.3 / 4.4 | 3.65 |
| | kzero † | 9401 | 85.05 | 11.25 | 3.70 | +73.80 | 86.0 / 10.4 / 3.6 | 84.1 / 12.1 / 3.8 | 5.13 |
| | kzero † | 9402 | 83.55 | 11.75 | 4.70 | +71.80 | 83.8 / 11.8 / 4.4 | 83.3 / 11.7 / 5.0 | 4.96 |
| Hunchback Desert | reach | 9401 | 67.00 | 26.60 | 6.40 | +40.40 | 68.3 / 26.2 / 5.5 | 65.7 / 27.0 / 7.3 | 2.80 |
| | reach | 9402 | 67.65 | 26.05 | 6.30 | +41.60 | 67.6 / 26.6 / 5.8 | 67.7 / 25.5 / 6.8 | 2.73 |
| | kzero | 9401 | 69.55 | 21.60 | 8.85 | +47.95 | 67.5 / 23.2 / 9.3 | 71.6 / 20.0 / 8.4 | 4.00 |
| | kzero | 9402 | 67.40 | 21.05 | 11.55 | +46.35 | 68.1 / 21.1 / 10.8 | 66.7 / 21.0 / 12.3 | 4.00 |

Box h = the sum of the run's sessions (`run.json`), the interrupted runs' redone updates included. † Trained with
reply planes that priced each SRM 6 as one missile (T-780, fixed in `958c4c0`): a reading of the block with that
error. The Locust (medium laser, two machine guns), Preta (Snub-Nose PPC, Light PPC) and Hunchback (AC/20, two medium
lasers, small laser) templates have no cluster weapon (`UnitTemplate.weapons[*].is_cluster` all false; the Trebuchet's
two SRM 6 and the Jenner's SRM 4 are the only ones) [M]. Every kzero run also predates T-781 (a prone unit's get-up
ghost: stand-up heat and run type), which touches all four cells' planes on get-up decisions only.

### Per cell (two-seed means; step 1)

| Cell | reach | kzero | G | Δ(W − L) | ΔL | ΔD | seeds separated | rule |
|---|---|---|---|---|---|---|---|---|
| Locust Woodland | 74.40 | 78.42 | **+4.02** | +7.15 | −3.12 | −0.90 | yes | flat (small +) |
| Preta Woodland | 85.20 | 87.82 | **+2.62** | +4.92 | −2.30 | −0.32 | yes | flat (small +) |
| Trebuchet Desert † | 82.18 | 84.30 | **+2.12** | +3.50 | −1.38 | −0.75 | yes | flat (small +) |
| Hunchback Desert (anchor) | 67.33 | 68.47 | **+1.15** | +6.15 | −5.00 | +3.85 | no | flat |

Mean G: +2.92 over the three new cells, +2.48 over all four (old record: +5.6 over seven cells). No cell meets the
gains bar (G ≥ 5); none hurts. No draw share moves by 5 points; the largest is Hunchback Desert, +3.85.

**Anchor against kr1208 (old Princess):** reach 58.7 → 67.3, kzero 70.7 → 68.5. The old +12.0 is +1.2: the reach
control alone now reaches the old kzero level, so most of the anchor's gain went to the new Princess, not away from the
block. **Woodland reach against D-029 `const`:** above (reproduction guard).

**Hunchback Desert: kzero trades losses for draws, and the draws are stand-offs.** The decision rule's figures turn
on wins (G +1.15) while the arms differ by −5.0 losses and +3.85 draws. The D-030 reading (`loss_anatomy.py run --arm
base --num-games 1000 --seed-base 1`, greedy, cap 40, env seeds 1–1,000, then `standoff_score.py score`; s = round-cap
draws with line of sight in ≤ 20 % of the last 10 rounds, P / E = Princess still / moving) on the final checkpoints,
workstation, detached worktree at the deploy `f75a1c2`, compiled pathfinder `d7c9b24c4bdd4180` [M,
`runs/analysis/known_reply_np_1216/hiding/`]:

| Run | W | L | D | W − L | s (P / E) | never in sight |
|---|---|---|---|---|---|---|
| Hunchback Desert reach 9401 | 66.9 | 25.3 | 7.8 | +41.6 | 4.1 (0.3 / 3.8) | 0.2 |
| Hunchback Desert reach 9402 | 67.0 | 25.6 | 7.4 | +41.4 | 3.7 (0.8 / 2.9) | 0.2 |
| Hunchback Desert kzero 9401 | 69.5 | 21.1 | 9.4 | +48.4 | 6.5 (1.1 / 5.4) | 0.0 |
| Hunchback Desert kzero 9402 | 65.9 | 21.7 | 12.4 | +44.2 | 9.0 (0.9 / 8.1) | 2.8 |
| Trebuchet Desert reach 9401 | 83.3 | 12.3 | 4.4 | +71.0 | 1.4 (1.3 / 0.1) | 0.0 |
| Trebuchet Desert reach 9402 | 82.6 | 12.7 | 4.7 | +69.9 | 1.2 (1.2 / 0.0) | 0.0 |
| Trebuchet Desert kzero † 9401 | 85.8 | 10.2 | 4.0 | +75.6 | 1.7 (1.4 / 0.3) | 0.0 |
| Trebuchet Desert kzero † 9402 | 84.0 | 12.8 | 3.2 | +71.2 | 1.4 (1.2 / 0.2) | 0.0 |

On the Hunchback the kzero arm's extra draws are stand-offs (s 3.9 → 7.8 two-seed mean, D 7.6 → 10.9), mostly E (Princess moving, out of sight); the reach arm stands in under 5 % of games, against 27 % on the old Princess
(`sb1202`, 12-09 entry). The block lets the Hunchback break off fights it would lose, and some of those end at the cap
out of sight. The Trebuchet does not stand in either arm (s ≤ 1.7). The env-seed games agree with the eval records
(Hunchback G +0.8, Δ(W − L) +4.8; Trebuchet +2.0 / +3.0).

### Cost (step 3)

| Cell | reach box h (table / run mean) | kzero box h (table / run mean) | kzero / reach |
|---|---|---|---|
| Locust Woodland | 6.7 / 7.45 (+11 %) | 9.4 / 9.10 (−3 %) | 1.22 |
| Preta Woodland | 5.4 / 5.98 (+11 %) | 7.2 / 7.12 (−1 %) | 1.19 |
| Trebuchet Desert | 4.3 / 3.70 (−14 %) | 5.1 / 5.05 (−1 %) | 1.36 |
| Hunchback Desert | 4.0 / 2.77 (−31 %) | 4.4 / 4.00 (−9 %) | 1.45 |

All 16 runs 90.3 lane-h (table 93). The kzero runs landed on the table; the reach arms ran ±11–31 % off it, the Desert
ones fast (the 1.25 factor for the new Princess was too high there), so the block's relative cost on the two Desert
cells is 1.36–1.45x, above the estimates (1.19 / 1.10). Mean over the four cells 1.31x, the breadth's figure.

### Predictions scored

| Quantity | Prediction | Outcome |
|---|---|---|
| G Locust Woodland | central +3, "gains" 30 % | +4.02, flat (small +): central close, not "gains" (Δ(W − L) and separation met, G < 5) |
| G Preta Woodland | within ± 3 (central +2), 70 % | +2.62: right |
| G Trebuchet Desert | central +3, "gains" 30 % | +2.12, flat (small +): not "gains" |
| G Hunchback Desert | central +8, "gains" 60 % | +1.15, flat: **wrong** |
| any cell hurts | yes 15 % | no: right side of the call |
| reach Woodland = D-029 `const` exactly | yes 85 % | **no** as stated (the interruption made it untestable past the resume); identical up to the resume step on all four runs |
| branch | holds-intact 50 / holds-smaller 35 / breaks 15 % | **holds-smaller** |
| each run within ± 25 % of the cost table | yes 60 % | **no**: the two Hunchback Desert reach runs −30 / −32 %; the other 14 within |

## Conclusion

**Branch fired: holds-smaller** (step 2: no cell hurts, the anchor does not gain). The record "never below reach"
holds on the new Princess on four more cells, three of them new (eleven readings over both Princesses, ten distinct cells), with every
kzero seed above every reach seed on the three new cells; but no cell reaches the gains bar, and the anchor's +12.0
became +1.2 because the reach control rose 8.6 points against the new Princess. By the rule the recommendation stands
with its new size stated, and the trade goes to the user as such: **+2.5 win points mean (+2.9 on the new cells, range
+1.1 to +4.0; Δ(W − L) +3.5 to +7.2, from fewer losses), at 1.19–1.45x a reach run's box time (mean 1.31x).** The
Trebuchet's figure is with the T-780 understated planes. On Hunchback Desert the block turns losses into draws (L −5.0, D +3.9), and the
added draws are stand-offs out of sight (s 3.9 → 7.8): worth watching in D-030, which
trains with the block.

## Next steps

- The T-780 fix is untested in training: any later kzero run on a cluster-rack cell (Trebuchet, Jenner) reads it
  beside a reach run of the same file; no separate direction.
- The Hunchback's kzero stand-offs (s 7.8 vs 3.9) are read again by D-030 on its 1M `ctl` arm (kzero) against the
  charged arms; no separate direction.
