# Known reply on the new Princess: does its record hold on cells it has not seen?

> **Bottom line** — *Known reply on the new Princess (D-028)* · kind `experiment` · verdict `in-progress`
> **Q:** Is the known-reply block (zero fill) still never below a reach-only control, on three unmeasured cells and one anchor, against the post-`66c6f3b` Princess?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress (box, master `f75a1c2`, `runs/queue__20261216_210309`)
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

## Conclusion

## Next steps
