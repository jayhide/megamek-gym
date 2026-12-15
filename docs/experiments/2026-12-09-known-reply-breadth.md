# Known-reply breadth: does the predictor-free reply block hold across cells?

> **Bottom line** — *Known-reply breadth* · kind `scope` · verdict `prepared`
> **Q:** Does the predictor-free reply block (zero fill) keep the predicted-reply profile, gains where it gained and never below reach, beyond the two Desert cells?
> **A:** Prepared, not dispatched: 20 runs plus 40 chained evals on five more cells against a same-file reach rerun, about 103 lane-hours and 14 h wall; decision rule committed before any run.

Date: 2026-12-09 · Status: **running** (dispatched 2026-12-15 02:35 UTC as inbox `99zb-known-reply-breadth.yaml`,
`runs/queue__20261215_023544`; the box runs on a degraded mirror and may be taken down for a disk swap, see Runs)
Git: prepared on megamek-gym master (`c410f7e` + this commit): configs, queue file, a queue test and this entry; no code
change. megamek unchanged (no Java). Deploy = master at dispatch time (not branch `retrain-batch`).

## Question

BACKLOG row "Known-reply breadth (kzero vs reach, seeded trainer)", proposed in [known reply](2026-12-08-known-reply.md).
On Preta and Hunchback Desert, a policy trained with `known_reply_channels` + `known_reply_fill: zero` (`kzero`: the
predicted-reply block's four exchange planes at the enemy's actual hex on decisions where it is known, all zero
otherwise; no predictor) won 78.4 / 70.7 % against reach 67.8 / 58.7 and pred 76.2 / 69.3 on one deploy and the seeded
trainer (R = 1.26 / 1.14 of the like-for-like pred gain). Those are the two cells with the largest pred gains, both
Desert standoff cells whose gain is draws decided. **Does `kzero` keep the pred column's profile — gains where pred
gained, never worse than reach — on cells that differ from those two in board, unit and in where the gain came from?**

What a result changes: the user's open decision whether a reply block becomes the default (and whether the next full
scoreboard retrain carries it), with `kzero` in place of `predicted_reply_channels` as the candidate. This entry
changes no default, recipe or BASELINES column.

Design rule (CLAUDE.md "Project Goal"): the block's enemy hex is a rules fact (where it is after it moved, or that it
cannot move); its two expected-damage planes come from `firing.best_firing_plan`, the sim's port of Princess's fire
control, which also fires both units today — a proxy to replace once firing control is the agent's or the opponent is
not Princess (caveat in [known reply](2026-12-08-known-reply.md), "What the planes read"). Nothing here changes that
caveat; it bounds what a default can claim beyond Princess.

**Why training, not a cheaper form:** the question is what a policy *trained* with the block does; the frozen readings
(pred share, pred ablate, oracle ablate) measured dependence, not value, and the known-reply entry showed training beat
their bound by 5–7 points. The predicted result is not "no change" (below).

## Cells

Chosen for information, not convenience. The pred column's measured cells (rounds [one](2026-12-02-oracle-gap-probe.md)
and [two](2026-12-06-oracle-gap-round-two.md), [pr1201](2026-12-01-pred-reply-arm.md)) split into: Desert gap cells
whose gain is standoff draws decided (Preta / Hunchback Desert: the two cells kzero already reproduced), a gap cell whose
gain is fewer losses (Jenner Desert), a gap cell off Desert (Preta vs Hunchback Woodland), cells with a small or no gain
(Trebuchet Desert +3.2, Preta / Jenner Woodland +2.4 / +2.2, Hunchback Woodland 0.0) and the standoff cell the block did
not solve (UrbanMech Desert). No reply block has been trained on Grasslands.

| Cell | Why it is in | Old columns (reach / pred / oracle win %, older deploys) |
|---|---|---|
| **Jenner, Desert Mtn 2** | Pred gained most where the gain is **losses**, not draws (L 35.7 → 23.8, W − L +26.6 → +48.7); the jumper, whose pending decisions are least informative (largest reach set). The cell that most tests "the known half is enough" outside the standoff | 62.33 / 72.40 / 74.20 (og1202) |
| **Preta vs Hunchback, Woodland** (asymmetric, seeds 9501 / 9502) | The one pred **gain off Desert** (+6.7, oracle gap 9.0); the pairing the pred line started on. Tests the board axis with a gain to reproduce | 82.15 / 88.83 / 91.15 (pr1201, 3 seeds) |
| **Hunchback, Woodland** | The **no-gap control**: oracle +0.7, pred 0.0. Tests "never worse than reach" where there is nothing to gain; same unit as Hunchback Desert (gain) and Grasslands (below) | 78.40 / 78.40 / 79.08 (og1202) |
| **UrbanMech, Desert Mtn 2** | The **standoff cell** pred did not solve (round one: pred seeds 55.8 / 65.0, one seed left the ridge stand; oracle's gap is decided games, W − L unchanged). Tests whether the known block removes the stand where pred did not | 54.10 / 60.40 / 58.68 (og1202) |
| **Hunchback, Grasslands 32×17** | **A board no reply block has been trained on**: the open, larger board (half the open-board scoreboard is Grasslands N/S or E/W); loss-driven (L 19 %, D 2 %, 9 rounds). With Hunchback Desert and Woodland, one unit on three boards | 78.8 / — / — (sb1202) |
| Preta Desert, Hunchback Desert | **Carried from file 99 (`kr1208`), not re-run**: reach-kr 67.80 / 58.70, kzero 78.43 / 70.70 (below, "Reuse") | — |

Left out, with the reason:

- **Trebuchet Desert** (pred +3.2, oracle +4.975): a fourth Desert cell with a small gain; adds 15 lane-h for the least
  new information. First to add if a later file has room.
- **Jenner / Preta Woodland** (pred +2.2 / +2.4): small gains, and the costliest known-block cells per run (Jenner
  Woodland kzero ~9 h; 28.5 lane-h for the cell). Hunchback Woodland covers "Woodland, little to gain" at half the cost.
- **Locust** (Desert seed-sensitive: `sb1202` 52 / 70; Woodland 6.6 h reach and the most plan calls per decision measured,
  82 per decision), **Downtown** (no scoreboard retrain on this sim; buildings), **BattleForce 2** (`sb1130`, an older
  deploy; reach would be re-run anyway — a later breadth file).
- **Oracle arm on this deploy** (BACKLOG row "Oracle column on the seeded trainer"): left out. The Preta Desert oracle
  run alone took 17.5 h on the box (og1206), beyond this file's wall budget; the Hunchback Desert pair alone (2 × ~7 h)
  would size half the question at ~14 lane-h and push the wall past 15 h. It sizes kzero's remaining distance to the
  oracle, not whether kzero is safe as a default, so it stays a separate row (its own file, or a gap-filler when a
  future file leaves lanes idle).
- **A pred arm**: needs a ~6 h predictor per cell (none exists for Grasslands) and is not what the default question
  asks (known-reply already matched it like for like). The old pred / oracle columns are reported beside each cell as
  cross-deploy references only; they do not enter the rule.

## Arms

Per cell, seeds 9401 / 9402 (Preta vs Hunchback: 9501 / 9502), the recipe's 3M steps / cap 40. Every config = the
cell's `sb1202` config (`configs/open_board_retrain_1202/<cell>[_s9402].yaml`; Preta vs Hunchback: the `pr1201` reach
config `configs/pred_reply_pr1201/reach_s{1,2}.yaml`) with `exp_name` changed and, for kzero, two keys added
(`configs/known_reply_breadth_1209/`; pinned by `tests/test_known_reply.py::test_breadth_queue_configs`, which also
loads every config with warnings as errors and checks it equals its base as `MegaMekConfig` but for those fields).

| Arm | exp_name | Keys added | Role |
|---|---|---|---|
| **reach-kb** | `<cell prefix>-reach-kb1209` | — | same-file comparator (same deploy, seeded trainer; `sb1202` / `pr1201` predate the seeding fix) |
| **kzero** | `<cell prefix>-kzero-kb1209` | `known_reply_channels: true`, `known_reply_fill: zero` | the candidate (the known-reply entry's preferred fill) |

`<cell prefix>`: `cnn-mir-jenner-desert`, `cnn-preta-hb`, `cnn-mir-hbk-woodland`, `cnn-mir-urbie-desert`,
`cnn-mir-hbk-grass`. 5 cells × 2 arms × 2 seeds = **20 training runs + 40 chained evals** (2 × 1,000 deterministic
greedy games, eval seeds 1 / 2, own config — the `sb1202` / `kr1208` protocol).

**Jenner Desert reach-kb doubles as a reproduction guard.** File 99z trains `cnn-mir-jenner-desert-sbrep-nc1209`
(seeds 9401 / 9402) from the same configs but `exp_name` on deploy `753d2ef` (`diff` of the two config pairs: the
`exp_name` line only; the env and trainer streams do not read `exp_name`). Training is a deterministic function of the
config seed (`tests/test_train_seeding.py`), so on an unchanged training function reach-kb Jenner reproduces sbrep's
totals and eval records exactly — a direct check that the dispatch head trains as `753d2ef` did. (If the director
prefers the lane-hours, these two entries can be dropped once 99z's sbrep runs have succeeded and sbrep read as the
reach arm: −8.8 lane-h, ~−0.5 h wall; the guard is then lost.)

### Reuse of the kr1208 cells (Preta / Hunchback Desert)

Their configs follow the same construction (`sb1202` + the same two keys), and they trained on deploy `cdd8675`.
Verified before writing this entry (workstation, 2026-12-09):

1. **Sim and reward**: `game_hash.py check` on a clean worktree at `c410f7e` (pure-Python pathfinder): `game_hashes.json`
   296 games / 37 cells and `game_hashes_long.json` 64 games / 8 cells **IDENTICAL** (game and reward digests; reference
   sim `cb63d91` = `cdd8675`'s).
2. **Trainer**: `git diff cdd8675 c410f7e` touches `train_ppo.py`, `megamek_gym/{config,reward,resources,run_records}.py`,
   `megamek_gym/sim/env.py` (`no_contact_cost`, default off; trainer hygiene: loss scalars as update means, a
   one-sample-minibatch refusal, the `agent_target` mask). A short `train_ppo.py` run of
   `configs/known_reply_1208/hbk_desert_kzero_s1.yaml` (3 envs × 64 steps × 3 updates, CPU, one torch thread, separate
   run dirs) in clean worktrees at `cdd8675` and at `c410f7e`: **final weights bit-identical**; every logged scalar
   identical except the four `losses/*` (the hygiene change logs per-update means instead of the last minibatch's:
   logging only).

**At dispatch:** if `git diff c410f7e <deploy head> -- megamek_gym train_ppo.py` is non-empty, repeat both checks on the
head. If either fails (e.g. `terminal-obs-reward`, `a0435df`, merged by then: it changes every run's last-step reward),
dispatch the file unchanged and read Preta / Hunchback Desert as a pair from another training function (each still
like for like inside `kr1208`), named as such in the results. The reach-kb Jenner guard above is the box-side check.

## Cost

**Measured step cost** (workstation, 2026-12-09, master `c410f7e`, compiled pathfinder; `tools/bench/pred_step_profile.py`,
30 games, seeds 1–30, one torch thread, 4 processes at a time): env ms per decision under greedy play — reach config
with the cell's `sb1202` (`pr1201`) reach checkpoint; kzero config with the cell's pred checkpoint as a stand-in policy
(same block width; no kzero checkpoint exists yet for these cells). Calibration on the two kr1208 cells, where trained
kzero checkpoints exist: Preta Desert reach 4.89 / kzero 10.44 ms (pred stand-in 9.91), box run 3.21 → 5.22 h, i.e.
**0.36 h per ms**; Hunchback Desert 4.22 / 5.58 ms (stand-in 4.97), 3.05 → 3.36 h, 0.23 h per ms. Estimate: kzero h =
the cell's `sb1202` (`pr1201`) reach h + 0.36 × Δms (the higher factor). Hunchback Grasslands has no pred checkpoint:
its Δms is the random-policy reading (9.28 → 12.87 ms), which on Hunchback Woodland / Desert overstated the greedy one
(5.26 vs 2.67, 2.06 vs 1.36), so an upper value. Records: `/tmp` scratch, not kept (the numbers are here).

| Cell | reach ms | kzero ms (stand-in) | plan calls / decision | reach h (box, measured) | kzero h (est.) | cell lane-h |
|---|---|---|---|---|---|---|
| Jenner Desert | 12.12 | 24.71 | 45.8 | 4.41 (4.30 / 4.52) | 8.9 | 26.7 |
| Hunchback Grasslands | 10.44 (random 9.28) | random 12.87 | 14.0 (random) | 6.35 (5.97 / 6.72) | 7.65 | 28.0 |
| Preta vs Hunchback Woodland | 6.37 | 13.96 | 52.6 | 4.82 (4.73–4.90) | 7.55 | 24.7 |
| Hunchback Woodland | 3.96 | 6.63 | 12.8 | 3.09 (3.16 / 3.01) | 4.05 | 14.3 |
| UrbanMech Desert | 4.79 | 5.55 | 3.4 | 2.23 (2.25 / 2.21) | 2.50 | 9.5 |

**Total ~103 training lane-h + ~3.5 eval lane-h** (40 evals; the kr1208 evals took 1–10 min). Lane schedule (the
runner's rule, first ready entry in file order, chained evals ahead of training): **~14.3 h wall on 8 lanes; ~16.4 h
with every run 15 % longer; ~13 h with the 0.23 h/ms factor.** The tail is the UrbanMech pair starting at ~11 h; the
lower bound is 103 / 8 = 12.9 h. Without the Grasslands cell: 75 lane-h, ~10.5 h — the cut if the director needs a
shorter file (it removes the one board no reply block has seen, so not my preference).

Queue order (longest first): Jenner Desert kzero, Hunchback Grasslands kzero, Preta vs Hunchback kzero, Hunchback
Grasslands reach, Preta vs Hunchback reach, Jenner Desert reach, Hunchback Woodland kzero / reach, UrbanMech Desert
kzero / reach; seeds s1 then s2 within each pair.

## Hypothesis and predictions (committed before any run)

The known-reply entry found that kzero reproduces pred where pred's gain was the Desert stand decided. Where pred's gain
came from fewer losses in contact (Jenner Desert) or off Desert (Preta vs Hunchback Woodland), the predicted half could
matter more: oracle ablate measured a pending-half dependence of 4.7 / 9.3 points in the oracle policies, and a
jumper's pending decisions are where a reply is least guessable. Against that, the exchange planes on the known half
summarise weapon ranges / arcs / to-hit per destination, which should help any loss-driven cell. Where there is
nothing to gain (Hunchback Woodland) the block should cost nothing, as pred did.

G = kzero − reach-kb (win %, two-seed mean of 2,000-game per-run means); Δ(W − L) likewise.

| Quantity | Prediction | Confidence |
|---|---|---|
| G, Jenner Desert | ≥ 5 with seeds separated; central +7 | 60 % |
| G, Preta vs Hunchback Woodland | ≥ 5 with seeds separated; central +4 | 45 % |
| G, Hunchback Woodland | within ± 3 | 80 % |
| G, UrbanMech Desert | "gains" by the rule (incl. Δ(W − L) ≥ 5) | 35 %; central G +3, Δ(W − L) +2 |
| G, Hunchback Grasslands | central +2; "gains" 25 %, "hurts" 10 % | — |
| any cell "hurts" | yes | 15 % |
| reach-kb within ± 4 of `sb1202` / `pr1201` per cell | yes, each cell | 70 % |
| reach-kb Jenner Desert = sbrep (99z) exactly (totals and eval records) | yes | 85 % |
| step-2 branch | broad 35 %, Desert-only 25 %, narrow 25 %, hurts 15 % | — |
| cost: each run within ± 25 % of the table | yes | 60 % |

Resolution: a run's seed SD ≈ 1.7 win points, a two-seed mean SE ≈ 1.2, a difference of two such means ≈ 1.7
(round one); W − L about twice that.

## Decision rule

Per run: both eval seeds pooled (2,000 games), greedy W / L / D. Per cell and arm: mean of the two training seeds.

0. **Validity.** Every run completed (616 updates, 2,996,224 steps); the game-hash gate on the deploy head IDENTICAL on
   both references (both digests); deploy-zone hash recorded in every eval. A cell whose two reach-kb seeds are > 10
   points apart is **seed-sensitive**: its G is reported, not read. The kr1208 carry-over per "Reuse" (failure there
   changes how the two Desert cells are labelled, not whether they are read).
1. **Per cell** (the five new cells; Preta / Hunchback Desert keep their kr1208 reading: both "gains" by this rule —
   G +10.6 / +12.0, Δ(W − L) +12.3 / +10.1, seeds separated):
   - **gains** — G ≥ 5 **and** Δ(W − L) ≥ 5 **and** both kzero seeds above both reach-kb seeds;
   - **hurts** — G ≤ −3 **or** Δ(W − L) ≤ −5;
   - **flat** — anything else (reported as "small +" when G ≥ 2 with seeds separated).
2. **Overall** (the default question):
   - **hurts** — any cell hurts: kzero is not default-ready as is; the cell(s) named, with the follow-up a replay
     diagnosis of what the block does there (W / L / D split, `loss_anatomy.py`).
   - **broad** — no cell hurts, and kzero gains in **both** Jenner Desert and Preta vs Hunchback Woodland: the
     predictor-free block keeps the pred column's profile beyond the Desert stand. Experimenter recommendation to the
     user: kzero as the reply block of the next full scoreboard retrain (a new column; reach kept).
   - **Desert-only** — no hurt, gains in Jenner Desert but not Preta vs Hunchback Woodland: the gain is the board's;
     recommendation as for broad (it costs nothing where it does not gain), with Woodland's flat reading stated.
   - **narrow** — no hurt, gains in neither (or in Preta vs Hunchback only): the known half reproduces the Desert-stand
     gains but not the loss-driven ones. Recommendation: still safe as a default, but not a replacement for the pred
     column's loss-driven gains; follow-up = a like-for-like pred arm on Jenner Desert (old predictor `og1202`) to see
     whether the predicted half carries what kzero misses there.
3. **Always reported:** per run W / L / D and W − L; reach-kb against `sb1202` / `pr1201` per cell (the seeded-trainer
   shift); G against the cell's old pred gain P (cross-deploy, descriptive only); the reach-kb Jenner guard against
   sbrep; draw shares and the UrbanMech standoff share where the draws move ≥ 5 points (from the eval records; a
   `standoff_score.py` reading only if the cell's draws decide the branch); box hours per arm against the table; every
   prediction scored.

## Runs

Not dispatched. **Dispatch (for the director), after `99z-no-contact-cost.yaml` has drained:**

1. Deploy master (`git push box master`; container restart per the runbook if code changed since `753d2ef`). Check:
   the head contains `known_reply_channels` (any master since `cdd8675`); `git diff c410f7e <head> -- megamek_gym
   train_ppo.py` empty, else repeat the two "Reuse" checks on the head and record the outcome here; game-hash gate in
   the image IDENTICAL on both references in both pathfinder forms.
2. `scp configs/queue_known_reply_breadth_1209.yaml box:megamek-gym/runs/queue_inbox/.99zb-known-reply-breadth.yaml`
   then `ssh box 'cd megamek-gym/runs/queue_inbox && mv .99zb-known-reply-breadth.yaml 99zb-known-reply-breadth.yaml'`.
3. Confirm 8 lanes with `box_watch.py --until-event`: first fill `kb-jenner-desert-kzero-s1/-s2`,
   `kb-hbk-grass-kzero-s1/-s2`, `kb-preta-hb-kzero-s1/-s2`, `kb-hbk-grass-reach-s1/-s2`. Record launch time and queue
   dir here.

Smoke (workstation, 2026-12-09, clean worktree at `c410f7e`, its own `runs/`): scratch copies of
`jenner_desert_kzero_s1`, `preta_hb_kzero_s2`, `hbk_grass_kzero_s1`, `hbk_grass_reach_s2` (2 envs × 64 steps × 2
updates) as one queue through `train_queue.py --parallel 1`, each with a chained 2-episode eval: **8 / 8 succeeded**.
`train_queue.py configs/queue_known_reply_breadth_1209.yaml --parallel 8 --dry-run`: 60 commands (20 training, 40
evals), each eval chained behind its run.

**Pre-dispatch checks (workstation, 2026-12-14, master `fe65e50`; clean worktrees).** `git diff c410f7e fe65e50 --
megamek_gym train_ppo.py` is non-empty (the ruff lint pass `058ade3`: unused imports / locals, f-strings without
fields, `noqa` comments; no behaviour change read), so both "Reuse" checks were repeated: (1) `game_hash.py check`,
compiled pathfinder (rebuilt, fingerprint `e1e5c75e49eaee4c`) and `MEGAMEK_PURE_PYTHON_PATHFIND=1`: `game_hashes.json`
296 games / 37 cells and `game_hashes_long.json` 64 games / 8 cells **IDENTICAL** in both forms (reference sim
`cb63d91`). (2) The same short `hbk_desert_kzero_s1` run (3 envs × 64 steps × 3 updates, CPU, one torch thread, pure
pathfinder) at `cdd8675`, `c410f7e` and `fe65e50`: final weights and optimizer state **bit-identical**, game totals equal
(55 games, 15 / 37 / 3); scalars identical but wall-clock ones and, against `cdd8675` only, the four `losses/*` (as
before). `tests/test_known_reply.py`: 38 passed. **The kr1208 cells stay reusable as one training function.** Left for
the deploy: the gate in the box image, and the reach-kb Jenner guard.

**Dispatch (2026-12-15 02:35 UTC):** master `ea68310` (docs only past `fe65e50`) pushed to the box, daemon restarted;
`game_hash.py check` inside the box image (pure-Python pathfinder, the image has no compiled one): both references
**IDENTICAL**. Queue `runs/queue__20261215_023544`, 8 lanes. The box has run on one disk of its mirror since 2026-12-13
(user decision: dispatch anyway); a provider disk swap will take it down mid-queue. Then: the daemon resumes the file
left in `active/` on restart; interrupted runs restart from their beginning and are the same training function (seeded).

## Results

## Conclusion

## Next steps
