# Open-board scoreboard retrain on the batch-final sim

> **Bottom line** — *Open-board scoreboard retrain on the batch-final sim* · kind `experiment` · verdict `superseded`
> **Q:** What does the default recipe score on the open boards for the six mirrors and Preta vs Hunchback after the late-November fix batch?
> **A:** Open-board mean 73.0 (was 73.2); Woodland and Grasslands hold, Desert Mountain 2 fell 65.5 to 59.9 with more draws; Preta vs Hunchback 82.4. Superseded by the 2026-12-02 retrain on a later sim.

Date: 2026-11-29 · Status: **concluded 2026-12-02 — a record of sim `7830c0d`** (open-board column held on
average, 73.0 vs 73.2; Desert Mountain 2 fell, two cells *changed*; reverse pairing 96.9 %; "Results"). Superseded by
the retrain on sim `39f3d84` ([2026-12-02-open-board-retrain-1202.md](2026-12-02-open-board-retrain-1202.md), done
2026-12-04: every cell held there but Locust Desert, seed-sensitive again; the Desert draw replays of the row this
entry proposed ran on those checkpoints)
Git: prepared at megamek-gym master (the commit that adds this entry), configs validated on a scratch
copy of branch `batch-final` `38fc3b7`;
**retrain commit: sim `7830c0d`** (last commit under `megamek_gym/`; master `9de3438` = `batch-final`, game-hash references re-recorded on it) ← the sim the runs train on (the `batch-final` merge as deployed);
**deploy head: `edb8196`** (dispatched 2026-11-29 23:36 UTC, queue file 1, 8 lanes; the first eight runs started on it). **`eaf8021` pushed mid-queue the same evening**: GC tuning of the env workers and eval (`MEGAMEK_GC_TUNING`, output-identical by game hash in both pathfinder forms, no fingerprinted file) — runs and evals that START after the push carry it and step 8–18 % faster on the workstation's measurement; outcomes are comparable, SPS / wall time between the first eight runs and later ones are not; **Jenner file deploy head: `e8a793b`** (sim diff to `7830c0d`: the GC tuning only; "Runs").
`git diff RETRAIN_COMMIT..<deploy head> -- megamek_gym/` must be empty, and every counted record
carries `git.megamek_gym.commit` = the deploy head (`dirty: false`) and `pathfind` = compiled.

## Question

What does the current default recipe score on the open boards (Woodland, Desert Mountain 2,
Grasslands 32×17 N/S and E/W) on the sim after the 2026-11-28/29 fix batch, for all six mirror
units, Preta vs Hunchback, and the reverse pairing (the RL agent on the Hunchback against Princess's
Preta)? The answer is a new BASELINES section tied to one sim commit, the reference for the
experiment arms that come next (firing control first, user roadmap 2026-11-28), and it says which
cells of the `632bfc5` column the batch actually moved. User decision 2026-11-29: "first do a full
retrain so we can update our latest performance numbers, then run experiment arms"; BattleForce 2 and
Downtown are **held** (units inside buildings / paved-board work comes first).

## What changed in the sim since `632bfc5`

Three merges on master and the fix batch on `batch-final`. Master: the compiled pathfinder
(`93bc1e6`, games bit-identical); **Princess's herding anchor** (`aca1cfc`; Java's friendly heat map,
current BV, morale check: [2026-11-26-princess-herding.md](2026-11-26-princess-herding.md); the
Preta's overshoot, Woodland scripted Preta cell 14.8 → 18.4 vs Java 19.0); the launcher fix `6c1d052`.
`batch-final` (`docs/experiments/README.md` rows dated 2026-11-28/29 on that branch): the **skid rule**
(`2026-11-28-skid-rule.md`), **no jump from water deeper than 1** (`a2fe340`), **water cover and
true-height line of sight** (`2026-11-28-water-cover.md`), **Princess's unmoved-enemy estimate and
facing term** (`2026-11-28-princess-unmoved-estimate.md`: rank-exact on 805 of 805 decisions; Woodland
parking-Jenner gap −21.8 → −6.2) with the AMS term in her damage estimate, **`MoveToContact` and her
long-range paths, the collapse rule in her validation** (`2026-11-28-princess-move-to-contact.md`:
exact on 501 of 501 decisions on the boards without buildings), **RL legal-move list fixes from the
Java state corpus** (`2026-11-29-java-state-corpus.md`; prone with jump jets → get up + jump, prone with
a destroyed gyro, bridge entry, roof / deck mass), the lazy LOS table and output-identical speed-ups.
**What of it reaches the open boards**: none of the three boards has water, pavement, buildings or a
bridge (their `.board` files hold no such terrain), so the skid rule, deep-water jumps, water cover,
the collapse rules and the bridge / roof list fixes do not apply there. What applies: herding, the
unmoved-enemy estimate, facing term and AMS term (every decision in which Princess moves first),
`MoveToContact` (when none of her paths can do damage, e.g. far apart or out of sight), the prone list
fixes (Jenner get-up + jump; destroyed gyro), the jump-heat observation plane of a prone jump
(`observation.py`, `hexes_moved` instead of MP), and speed. Whole-game parity on Woodland (gate
`parity_accepted.json`, `batch-integration` `55be2c4`): all six Princess mirror cells (A); the scripted
policy's win share against the sim's Princess moved from the `632bfc5` reading (pilot-damage entry,
third addendum) Trebuchet 40.6 → 42.1, Preta 15.5 → 17.5, Hunchback 31.8 → 32.6, Locust 12.4 → 11.9,
Jenner 22.7 → 25.3, UrbanMech 26.3 → 29.0 (different Java reference sets; read as direction only):
for a fixed policy the sim's Princess got 0–3 points easier on Woodland, not harder.

**Configs: nothing to re-mean.** `megamek_gym/config.py`, `sim/env.py`, `sim/deploy.py` and
`sim/passive_opponent_starts.json` are identical between `632bfc5`, master and `batch-final` (`git
diff`); no key was added and no default changed. The open boards have no cut start hex on any strip,
so every cell deploys as in the `632bfc5` column (zone hash of the reverse config: `ba2eda63870c`,
32 / 32 hexes, nothing excluded). `train_ppo.py` / `eval.py` gained only the `pathfind` record field and
`MEGAMEK_EXPECT_COMPILED_PATHFIND` exit (the box's container sets it, `287d128`).

## Design

- **Recipe = current defaults, unchanged from the `632bfc5` column.** Configs
  `configs/open_board_retrain/<unit>_<board>.yaml` are `configs/scoreboard_retrain/<unit>_<board>.yaml`
  with one change, `exp_name: cnn-mir-<unit>-<board>-sb1129` (suffix **`sb1129`**, was `sb1125`).
  CNN spatial, `enemy_reach_channels: true`, `cover_requires_los: true`, expected-damage reward,
  `gamma 0.9`, `vf_coef 0.25`, `ent_coef 0.05`, 38 envs × 128 × 616 = 3M steps, `randomize_start`,
  N/S zones (E/W for `grassew`), `time_cost` 0, no reply channels, no `board_pool`,
  `exclude_passive_opponent_starts` on. Checked: all 40 configs load on the `batch-final` tree with
  those values and no warning.
- **Cells.** Six units × {Woodland, Desert Mountain 2, Grasslands N/S, Grasslands E/W} = 24 runs, seed
  9401. Preta vs Hunchback reach × 3 (`preta_hb_reach_s{1,2,3}.yaml`, seeds 9501–9503,
  `cnn-preta-hb-reach-sb1129`). **Reverse pairing** × 3 (`hb_preta_reach_s{1,2,3}.yaml`, seeds
  9501–9503, `cnn-hb-preta-reach-sb1129`): the Preta-vs-Hunchback configs with `rl_unit` and
  `opponent_unit` swapped and nothing else — same reach recipe, Woodland, the RL unit on the north
  strip and Princess on the south (`rl_starting_pos 2`, `opponent_starting_pos 6`, `randomize_start`,
  no fixed coordinates, `swap_start_sides` false), as in every scoreboard cell, so the only difference
  from the forward pairing is who drives which unit. BV 1041 vs 1067, ratio 1.025 (`bv_summary()`;
  the ratio is max / min, so the same both ways): under `max_bv_ratio` 1.5, left at the default.
  Not here: BattleForce 2, Downtown (held), the staleness evals of frozen checkpoints (not repeated).
- **Seed-spread filler** (in file 2, between `# >>> SEED-SPREAD FILLER` / `# <<< SEED-SPREAD FILLER`):
  seed 9402 of ten non-fast cells — Woodland and Desert for the Preta, Trebuchet, Hunchback and
  UrbanMech, Grasslands N/S for the Preta and Trebuchet (`*_s9402.yaml`, same `exp_name`). Why: the
  four Jenner runs alone hold 4 of 8 lanes for ~12 h; the filler uses the other four and gives the
  decision rule a measured seed spread on this sim (the only open-board one is the Woodland
  Trebuchet's 81.2 ± 1.9 over three seeds, 2026-11). `survey_table.py --seed 9401` ignores them.
  Deletable with one `sed` (header of the file) if the director wants the lanes for something else.
- **Eval protocol (unchanged):** 2 × `eval.py --deterministic --num-episodes 1000`, eval seeds 1 and 2,
  the run's own config, chained (`evals: {seeds: [1, 2]}`); labels
  `open-board retrain 2026-11 | <unit> <board> | seed <s>` (`preta-hb reach`, `hb-preta reach (reverse)`).
- **Two queue files.**
  - `configs/queue_open_board_retrain.yaml` — **26 training entries + 52 evals = 78 commands**: every
    non-Jenner cell, longest first by the `sb1125` durations. First fill: Locust Grasslands N/S, E/W,
    Woodland, Preta Grasslands N/S, Trebuchet Grasslands N/S, Locust Desert, Preta Grasslands E/W,
    Preta vs Hunchback s1; then the other five asymmetric runs (6.3–6.5 h) start at 6.7–9.0 h, the
    rest by length, UrbanMech Woodland / Desert last.
  - `configs/queue_open_board_retrain_jenner.yaml` — the **4 Jenner cells** (Grasslands E/W, N/S,
    Woodland, Desert) **+ the 10-run filler = 14 training entries + 28 evals = 42 commands** (12
    without the filler).
  - Generator: a scratch script (`<scratchpad>/gen/gen_open_board.py` with `sim_sched.py`, a
    lane scheduler with chained evals first; not checked in, the files are the record).

## Time estimate

From the `sb1125` runs' `run.json` (created → ended, box, 8 lanes busy, **pure-Python pathfinder**):
Locust 8.4–12.7 h, Jenner 8.6–12.2, Preta 4.5–8.8, Trebuchet 3.4–8.5, Hunchback 2.7–5.8, UrbanMech
2.4–4.9, Preta vs Hunchback 6.3–6.5 (the reverse taken as the same); evals ~0.1 lane-h each (9.4
lane-h for 92). Scheduler simulation:

| File | Runs | Training lane-h | Wall, sb1125 durations | idle lane-h in the tail | Wall at ×0.8 / ×0.7 |
|---|---|---|---|---|---|
| 1 (main) | 26 | 163 | **~22 h** | 8.6 | 17.8 / 15.7 h |
| 2 (Jenner + filler) | 14 | 87 | **~12.3 h** (Jenner Grasslands E/W) | 91 % lane use | 11.6 h (Jenner ×0.8) |
| 2 without filler | 4 | 42 | ~12.3 h | 43 % lane use | |

The compiled pathfinder (fast-pathfinding entry: 1.1–1.9× per env step on the box's cells, Locust
the most) should land file 1 at ~16–20 h; the new Princess code (`MoveToContact` lists, unmoved-enemy
area) costs a little per step (13.9 → 14.5 ms measured for the unmoved port, within spread). Total
~28–34 h wall for both files.

## Hypothesis and predictions

The recipe is unchanged; the sim's Princess moved toward Java's on every decision class that the
open boards reach, and for a fixed policy she got 0–3 points easier on Woodland (above). So the
column should mostly hold, with movement where the batch changed what the old policies relied on.
Against the `632bfc5` column (BASELINES section "sim `632bfc5`"), seed 9401:

| Cell | `632bfc5` | Prediction | Confidence |
|---|---|---|---|
| Locust, Trebuchet, Hunchback, UrbanMech on Woodland, Grasslands N/S, E/W (12 cells) | 74.1–82.5 | each within ±5 (holds) | 70 % per cell (expect ≤ 2 of 12 outside) |
| Jenner Woodland | 75.2 | **+3 to +12** (stand-and-shoot style on a parked hex; the parking re-read moved a fixed parked policy +15.6 on this board) | 50 % |
| Jenner Desert, Grasslands N/S, E/W | 58.0 / 61.4 / 63.0 | within ±8, sign unknown (run-and-gun style; facing term and `MoveToContact` change how she approaches) | 50 % |
| Preta Woodland, Grasslands N/S, E/W | 77.2 / 76.4 / 78.1 | 0 to +6 (herding closes her overshoot; AMS term) | 45 % |
| Desert Preta / Hunchback / UrbanMech (draws 18 / 20 / 24 %) | 65.0 / 61.2 / 64.3 | **draws down ≥ 5 points each, wins +3 to +12**: `MoveToContact` is the long-range pathing the BACKLOG row "Princess stalls short of line of sight" said the sim lacked on Desert | 40 % |
| Desert Locust, Trebuchet (draws 7 / 4 %) | 71.8 / 72.7 | within ±5 | 65 % |
| 24-cell open mean | 73.2 | 73.5–77 (+0.3 to +4) | 55 % |
| Preta vs Hunchback, three-seed mean | 80.1 (draws 9.7 %) | 79–85, draws 5–10 % | 55 % |
| Hunchback vs Preta (reverse), three-seed mean | — | **50–72 wins (point 62), draws 5–15 %** | 40 % |

**Which cells fall?** None by more than the noise band (65 %). If one does, the candidates are the
Jenner's run-and-gun cells (Desert / Grasslands: `MoveToContact` and the facing term change exactly
the approach those policies exploit) and the Locust cells (the only unit whose scripted Woodland cell
moved toward a *stronger* Princess, −0.5, itself noise). A fall of ≥ 8 anywhere else would mean the
batch removed something the old policies used that no measurement so far has shown; it gets replays
(rule below).

**The reverse cell, what it is for.** (1) A second asymmetric anchor on this sim for the next arms,
from the side where the agent drives the shorter-ranged brawler (AC/20, 4/6 MP) against a
long-ranged jumper whose Princess play was the worst-matched before herding (Preta overshoot) and now
matches Java. (2) It splits the forward pairing's 80 into what the units give and what the policy
gives: forward − reverse is the Preta's advantage under RL control against Princess; both well above
50 says the recipe beats Princess from either seat. Surprising: **≥ 80** (the brawler seat as easy as
the PPC seat: the asymmetry is not the units, it is Princess's play of the Hunchback); **≤ 40** (the
agent cannot close on a Princess that out-ranges it with movement alone — a motivating cell for the
roadmap's melee + sprint and firing control); **draws ≥ 20 %** (a range standoff the reach recipe
cannot break; the forward pairing's history had one at 50 % under the old objective).

## Decision rule

A record counts only if its run completed 616 updates on `RETRAIN_COMMIT` (`git.megamek_gym.commit` in
`run.json` and every eval record = the deploy head, `dirty: false`, `pathfind` compiled). A crashed run
is resumed on the same commit (the inbox does that), never replaced by a run on another commit. **The
Jenner file** counts on a later deploy head only if `git diff <deploy head>..<Jenner deploy head> --
megamek_gym/` is output-identical by the game-hash gate (`tools/validation/game_hash.py check` of both
references IDENTICAL in both pathfinder forms); both heads are named in the BASELINES section. Same for
the filler (its seed-spread reading assumes identical games).

- **Noise band T.** s = RMS over the filler's ten (9401 − 9402) greedy-win differences, divided by √2
  (one run's seed SD). T = max(5, 2√2·s), rounded to the point. Without the filler (or before it
  lands) T = 5 (2√2 × the Woodland Trebuchet's 1.9 = 5.4). A filler pair with |9401 − 9402| > 10 is
  marked seed-sensitive and reported as the two-seed mean, as the last retrain did for Downtown.
- **Per cell (Δ = new − `632bfc5`, seed 9401):** |Δ| < T → **holds**; T ≤ |Δ| < T + 3 → **moved**
  (one seed; the two-seed mean where a filler pair exists decides instead); |Δ| ≥ T + 3 → **changed**.
  Every *changed* cell and every *moved* fall gets `tools/analysis/mirror_draw_diagnosis.py` (200 greedy
  games, own config, clean worktree at the deploy head) before it enters, and the entry says what the
  replays showed. Pathology guard as before: an open-board cell below 50 % for any unit but the
  UrbanMech is replayed before it enters.
- **Asymmetric pairings (three-seed means):** |Δ| ≤ 3 against 80.1 → the Preta-vs-Hunchback anchor holds;
  > 3 → changed, and the BACKLOG row "Preta vs Hunchback predicted-reply arm after the sim-fix retrain"
  re-anchors on the new mean (its reach reference is this arm). The reverse cell has no old value; it
  is scored against its prediction band, and a seed spread > 10 between its three seeds is reported.
- **Desert draw prediction:** confirmed per cell if the draw share falls ≥ 5 points; if it falls in all
  three, the BACKLOG row "Princess stalls short of line of sight" is answered for Desert (Princess's
  long-range pathing), pending a Java check of the stall pairs.
- Each prediction above scored confirmed / missed per cell in Results.

## Close-out (for whoever closes it)

1. Record check as last time: `queue_state.yaml` of both queue dirs all `success`; 40 runs (30 counted
   + 10 filler) 616 / 616 updates, commits as above, `dirty: false`; 80 eval records.
2. Tables: `poetry run python tools/analysis/survey_table.py --prefix cnn-mir --suffix sb1129 --seed 9401
   --boards woodland,desert,grass` and `--boards grassew`; seed 9402 with `--seed 9402`; the two
   asymmetric pairings read from the eval JSON `summary` blocks (`cnn-preta-hb-reach-sb1129__950*`,
   `cnn-hb-preta-reach-sb1129__950*`).
3. **BASELINES.md**: a new section above the `632bfc5` one, "Reach-on recipe + `cover_requires_los`, sim
   `RETRAIN_COMMIT`, open boards (2026-12-xx, this entry)", with the four-cell table (Woodland,
   Desert Mountain 2, Grasslands N/S, Grasslands E/W) per unit, Δ to `632bfc5` with the rule's
   holds / moved / changed mark per cell, the per-pairing table, the filler's seed pairs and T,
   Preta vs Hunchback and the new Hunchback vs Preta line. **BattleForce 2 and Downtown columns read
   "held"** (not retrained on this sim; the latest records are the `632bfc5` cells, which do not carry
   over). No five-board mean; an open-board mean beside the same cells' `632bfc5` mean. The `632bfc5`
   section gains one line: superseded for Woodland, Desert Mountain 2, Grasslands N/S and E/W and Preta
   vs Hunchback by the new section; its BattleForce 2 and Downtown cells remain the latest record (of
   an older sim).
4. README index row and BACKLOG row updated in the same commit; SUMMARY.md if the column moved.

## Runs

Three queue files on the box, all entries `success`; every run 616 / 616 updates, `dirty: false`, `pathfind`
compiled; 54 runs, 108 eval records (2 per run, own config).

| File (inbox name) | Queue dir | Started → finished (UTC) | Entries | Run commits (`git.megamek_gym.commit`) |
|---|---|---|---|---|
| 1, main (`50-open-board-retrain.yaml`) | `runs/queue__20261129_233618` | 11-29 23:36 → 11-30 18:30 | 78 / 78 | first eight runs `edb8196`; the 18 started after the mid-queue push `e8a793b` |
| 2, Jenner + filler (`55-…`, filler kept) | `runs/queue__20261130_183005` | 11-30 18:30 → 12-01 04:10 | 42 / 42 | `e8a793b` |
| seed-2 (`60-open-board-seed2.yaml`) | `runs/queue__20261201_041001` | 12-01 04:10 → 18:09 | 42 / 42 | 8 runs `e8a793b`; the 6 started after the BattleForce 2 release push `4365e0f` |

**Commit check.** `edb8196` = sim `7830c0d`. `e8a793b`: `git diff 7830c0d..e8a793b -- megamek_gym/` is
`megamek_gym/resources.py` only (the GC tuning of `eaf8021`, output-identical by game hash in both pathfinder
forms); the Jenner file therefore ran on deploy head `e8a793b` (fills "Jenner file deploy head" above), and every
eval record of file 1 is at `e8a793b`. `4365e0f` (sim `dba7421`: hull breach, Princess's water hazard and prone-start
water roll) carries six seed-2 runs and their evals — Hunchback Grasslands N/S + E/W, UrbanMech Grasslands N/S + E/W,
Trebuchet Grasslands E/W, Locust Desert; those rules reach only water, and the [BattleForce 2 entry](2026-11-30-bf2-retrain.md)
records every Woodland / Desert Mountain 2 / Grasslands game-hash cell IDENTICAL on that tree, so they count as games
of sim `7830c0d`. Train hours are not comparable across the three commits (GC tuning).

## Results

Computed here from the eval records (`survey_table.py --prefix cnn-mir --suffix sb1129 --seed 9401|9402 --boards
woodland,desert,grass,grassew` for the tables; the means, Δ and T by a scratch script over the same `summary`
blocks). Per cell: greedy win % of seed 9401 / seed 9402 (each the mean of eval seeds 1 and 2), the two-seed mean,
Δ = two-seed mean − the `632bfc5` cell (seed 9401, `sb1125`), and the rule's class.

**Noise band.** All 24 cells have a 9401 / 9402 pair (filler + seed-2 file), so T comes from 24 differences: RMS
4.10, s = 2.90, **T = max(5, 2√2 · 2.90) = 8.2 → 8**. One pair dominates it: Locust Desert, +16.4. Without it the
other 23 give RMS 2.42 and T = 5; read with T = 5, five cells would be *moved* up (Locust Grasslands E/W, Jenner
Grasslands N/S, Trebuchet Woodland and Grasslands N/S, Preta Woodland, +5.5 to +6.5), none down that is not already
*changed*. The rule as written (all 24 pairs) is applied below.

| Unit | Woodland | Desert Mtn 2 | Grasslands N/S | Grasslands E/W |
|---|---|---|---|---|
| Locust | 76.1 / 77.9 → **77.0** (+2.9, holds) | 56.1 / 39.7 → **47.9**‡ (−24.0, **changed**) | 79.3 / 79.3 → **79.3** (+1.6, holds) | 81.5 / 80.9 → **81.2** (+6.5, holds) |
| Jenner | 75.4 / 73.4 → **74.4** (−0.8, holds) | 61.6 / 62.4 → **62.0** (+3.9, holds) | 67.6 / 67.1 → **67.3** (+6.0, holds) | 65.0 / 64.5 → **64.8** (+1.8, holds) |
| Preta | 82.9 / 82.6 → **82.7** (+5.5, holds) | 63.7 / 67.2 → **65.4** (+0.5, holds) | 81.5 / 80.2 → **80.8** (+4.4, holds) | 81.3 / 81.3 → **81.3** (+3.2, holds) |
| Trebuchet | 85.0 / 88.2 → **86.6** (+5.6, holds) | 75.8 / 73.9 → **74.8** (+2.2, holds) | 82.4 / 81.7 → **82.0** (+6.1, holds) | 84.7 / 79.5 → **82.1** (−0.4, holds) |
| Hunchback | 77.8 / 78.5 → **78.1** (−2.5, holds) | 56.6 / 60.4 → **58.5** (−2.7, holds) | 79.3 / 76.6 → **77.9** (+1.9, holds) | 78.4 / 78.5 → **78.4** (+0.4, holds) |
| UrbanMech | 74.4 / 77.0 → **75.7** (−4.3, holds) | 48.3 / 53.2 → **50.7** (−13.7, **changed**) | 69.8 / 73.1 → **71.4** (−3.1, holds) | 71.5 / 73.8 → **72.6** (−4.7, holds) |

‡ seed-sensitive (|9401 − 9402| > 10): two-seed mean shown.

Board means (two-seed) against `632bfc5`: Woodland 79.1 / 78.0, **Desert 59.9 / 65.5**, Grasslands N/S 76.5 / 73.7,
E/W 76.7 / 75.6; 24-cell open mean **73.0** (9401 alone 73.1, 9402 72.9) against **73.2** — flat. Draws (two-seed
mean, % of games) rose on Desert in every cell: Locust 7.2 → 39.6, UrbanMech 24.0 → 35.0, Hunchback 20.1 → 22.9,
Preta 17.9 → 19.6, Trebuchet 3.7 → 5.9; elsewhere within ±1 except the UrbanMech (Woodland 1.9 → 5.0, Grasslands
6.7 → 10.4, E/W 4.5 → 10.1).

**Asymmetric pairings (three seeds, Woodland, eval seeds 1 / 2 averaged):**

| Pairing | 9501 | 9502 | 9503 | Mean | W / L / D % | Rounds |
|---|---|---|---|---|---|---|
| Preta vs Hunchback (`cnn-preta-hb-reach-sb1129`) | 82.15 | 81.65 | 83.45 | **82.42** | 82.4 / 8.8 / 8.8 | 21.3 |
| Hunchback vs Preta, reverse (`cnn-hb-preta-reach-sb1129`) | 96.80 | 96.95 | 96.85 | **96.87** | 96.9 / 2.8 / 0.4 | 6.3 |

Preta vs Hunchback: Δ +2.35 against 80.07 (≤ 3) → **the anchor holds**; it was re-measured on sim `39f3d84` in the
[predicted-reply arm](2026-12-01-pred-reply-arm.md) (82.15, Δ −0.3).

**Locust Desert Mountain 2, seed 9402 — outlier.** Greedy 39.7 (eval seeds 40.2 / 39.1; W / L / D 39.7 / 8.6 / 51.8,
33.8 rounds) against 56.1 for seed 9401 (55.2 / 56.9; 56.1 / 16.5 / 27.4, 28.0 rounds), and the training tail agrees:
`charts/rolling_win_pct` averaged over the last 10 % of steps **22.8** against **37.5** (computed here from the
TensorBoard events; the director's reading 22.9 / 37.8 is the same quantity on a slightly different window); the
cumulative training win rate 9.2 / 15.5 %. Both seeds are far below the `632bfc5` cell (71.85, 7 % draws), so the
cell fell on this sim and seed 9402 fell further: a draw-dominated policy (half its games reach the 40-round cap).
It is the only pair beyond 10 points and the only open-board cell below 50 % for a unit other than the UrbanMech.
Seed 9402 is one of the six runs on `4365e0f`; that tree's Desert Mountain 2 game-hash cells are IDENTICAL to
`7830c0d`, so the commit is not a candidate cause; a training-seed outcome on a cell that fell for both seeds is.

**Pathology guard / replays.** The rule asks for `mirror_draw_diagnosis.py` replays of every *changed* cell
(Locust Desert, UrbanMech Desert) and of the Locust Desert cell for the 50 % guard before they enter. **Not run in
this close-out** (docs and records only): both cells enter the BASELINES section flagged "replays pending". They
are superseded by the [retrain on sim `39f3d84`](2026-12-02-open-board-retrain-1202.md) anyway; if Desert falls
again there, the replays run on those checkpoints (BACKLOG row added).

**Predictions** (seed 9401 against `632bfc5`, as written):

| Cell | Prediction | Measured (9401; two-seed mean) | |
|---|---|---|---|
| 12 cells: Locust / Trebuchet / Hunchback / UrbanMech on Woodland, Grasslands N/S, E/W | each within ±5 (≤ 2 of 12 outside) | 4 outside: Locust E/W +6.8, Trebuchet N/S +6.4, UrbanMech Woodland −5.7, E/W −5.9 (two-seed: 3 outside, Locust E/W, Trebuchet N/S and Woodland, all up) | missed |
| Jenner Woodland | +3 to +12 | +0.3 (−0.8) | missed |
| Jenner Desert / Grasslands N/S / E/W | within ±8 | +3.6 / +6.3 / +2.0 | confirmed |
| Preta Woodland / Grasslands N/S / E/W | 0 to +6 | +5.6 / +5.1 / +3.2 | confirmed |
| Desert Preta / Hunchback / UrbanMech | draws −5 or more each, wins +3 to +12 | draws +2.5 / +4.8 / +14.0, wins −1.3 / −4.6 / −16.1 | **missed, all three, opposite sign** |
| Desert Locust / Trebuchet | within ±5 | −15.8 / +3.1 | missed / confirmed |
| 24-cell open mean | 73.5–77 | 73.1 (two-seed 73.0) vs 73.2 | missed (flat) |
| Preta vs Hunchback | 79–85, draws 5–10 % | 82.4, 8.8 % | confirmed |
| Hunchback vs Preta | 50–72, draws 5–15 % | **96.9**, 0.4 % | **missed: the "surprising ≥ 80" branch** |

## Conclusion

A record of sim `7830c0d`, superseded before it is used: the 2026-12-01 deploy (sim `39f3d84`: run-damage roll,
Princess's line of sight at the units' current heights, physical-attack fixes) changes open-board games, so a
retrain on that sim is prepared ([entry](2026-12-02-open-board-retrain-1202.md), branch `open-board-retrain-1202`,
`*-sb1202`). What this one says:

- **The open-board column held on average** (73.0 vs 73.2) with every Woodland and Grasslands cell within T. The
  small rises (Trebuchet, Preta, Locust E/W, Jenner N/S, +4 to +6.5) and the UrbanMech's small falls (−3 to −5) are
  inside the noise band this sim's 24 seed pairs measure.
- **Desert Mountain 2 fell** (−5.6 on the board mean): two *changed* cells (Locust −24.0, seed-sensitive; UrbanMech
  −13.7), and draws rose in all six cells. The `MoveToContact` prediction (her long-range pathing would cut the Desert
  standoffs) failed in all three cells it named, with the opposite sign. The BACKLOG row "Princess stalls short of
  line of sight" is **not** answered for Desert; replays of the Desert cells decide whether the extra draws are
  Princess (stalling out of sight) or the policies (a learned standoff).
- **The reverse pairing is lopsided**: the RL Hunchback beats Princess's Preta 96.9 % (all three seeds within 0.15)
  in 6.3-round games, against 82.4 % for the RL Preta against Princess's Hunchback. Per the entry's reading of
  "≥ 80": the asymmetry is not the units, it is Princess's play — here of the Preta, which the agent beats faster
  and more surely than her Hunchback (the six-round games suggest she brings the Preta into AC/20 range; not
  replayed). The rare cap draws (0.4 %) were traced on the workstation (seed 97, 2026-12-01): a policy lock-in, not a
  sim error (BACKLOG). As an arm anchor the cell has no headroom to read.
- The seed-2 replication did what it was for: T = 8 on this sim (5 without the Locust Desert pair).

## Next steps

- Retrain on sim `39f3d84` (prepared: [2026-12-02-open-board-retrain-1202.md](2026-12-02-open-board-retrain-1202.md)).
- Desert Mountain 2 draw rise: `mirror_draw_diagnosis.py` replays of the Desert cells (proposed BACKLOG row), on the
  `sb1202` checkpoints if the fall repeats there, else on these.

## Dispatch (for the director)

1. **Preconditions.** `batch-final` reviewed and merged into the branch that is deployed, **with this
   commit in it** (the queue files name `configs/open_board_retrain/*.yaml`, which must exist in the
   box checkout); nobody's uncommitted sim edit. `poetry run python box_status.py --brief`: no FLAGS
   (RAID, reboot required, RAM, disk, container), `active` empty, inbox empty or holding only files you
   mean to run first, lanes idle (the wave-B oracle arm drained).
2. **Fill the fields above** (retrain commit = the sim commit of the deployed tree; deploy head = the
   commit you push), Status → running, BACKLOG row → `running`; commit (docs only) *before* the push so
   the deploy head carries them.
3. **Deploy**: `git push box master` (refused while a queue is active), then
   `ssh box 'cd megamek-gym && docker compose restart queue'`. The container builds the compiled
   pathfinder into `/tmp/pathfind` at start and refuses lanes on the Python body (`287d128`): check the
   daemon log tail in `box_status.py --brief` for the build line and no refusal. The box checkout must
   have no untracked file (records would say `dirty: true`).
4. **Dry runs** on the workstation at the deploy head: `poetry run python train_queue.py
   configs/queue_open_board_retrain.yaml --parallel 8 --dry-run` → `78 runs`;
   `... configs/queue_open_board_retrain_jenner.yaml ...` → `42 runs` (12 without the filler). Nothing
   created.
5. **Drop file 1**:
   `scp configs/queue_open_board_retrain.yaml box:megamek-gym/runs/queue_inbox/.50-open-board-retrain.yaml`
   then `ssh box 'cd megamek-gym/runs/queue_inbox && mv .50-open-board-retrain.yaml 50-open-board-retrain.yaml'`.
6. **Drop file 2** as `55-open-board-retrain-jenner.yaml` the same way (dotted copy, then `mv`).
   - No Jenner speed-up planned before file 1 drains (~16–22 h): drop it right away; the daemon starts it
     the moment file 1 drains, no idle gap between the files.
   - A speed-up to deploy between the files: drop it anyway, and when the speed-up is ready (merged,
     game-hash IDENTICAL) and file 1 is still running, `ssh box 'rm megamek-gym/runs/queue_inbox/55-open-board-retrain-jenner.yaml'`
     while it is still pending; on the `inbox: 50-open-board-retrain.yaml -> done/` event push + restart,
     fill "Jenner file deploy head", and drop file 2 again. The gap costs only the deploy minutes.
   - Without the filler: `sed '/^# >>> SEED-SPREAD FILLER/,/^# <<< SEED-SPREAD FILLER/d'
     configs/queue_open_board_retrain_jenner.yaml > <scratch>/55-open-board-retrain-jenner.yaml` and drop
     that; say so under Runs.
7. **Confirm 8 lanes**: `poetry run python box_watch.py --until-event` returns on
   `inbox: 50-open-board-retrain.yaml -> active/`; re-arm until the eight `lane: … train started` lines
   (`ob-locust-grass`, `ob-locust-grassew`, `ob-locust-woodland`, `ob-preta-grass`, `ob-treb-grass`,
   `ob-locust-desert`, `ob-preta-grassew`, `ob-preta-hb-reach-s1`) have appeared, or
   `poetry run python experiments.py status` lists eight running lanes with no `(py)` after their SPS
   (compiled pathfinder). Spot-check one `runs/cnn-mir-locust-grass-sb1129__9401__*/run.json` after the
   next sync: `git.megamek_gym.commit` = deploy head, `dirty: false`, `pathfind` compiled. Write the queue
   dir and time under Runs, then monitor per the runbook (single-wake `box_watch.py --until-event`).

## Seed-2 file, prepared

**What.** `configs/queue_open_board_seed2.yaml`: seed 9402 of the 14 open-board mirror cells that the
two files above leave with one seed — all four Locust and all four Jenner cells, Grasslands E/W for the
Preta and Trebuchet, Grasslands N/S and E/W for the Hunchback and UrbanMech. Configs
`configs/open_board_retrain/<unit>_<board>_s9402.yaml` = the seed-9401 config with `seed: 9402` and
nothing else (same `exp_name` `*-sb1129`, same recipe, same chained evals: 2 × 1,000 deterministic
games, eval seeds 1 and 2, labels `… | seed 9402`). **14 training entries + 28 evals = 42 commands**
(`train_queue.py … --dry-run` → `42 runs`; all 14 configs load with no warning). With the Jenner file's
filler, every one of the 24 open-board mirror cells then has a 9401 / 9402 pair.

**Replication, not a new experiment.** No question of its own and no prediction: it widens the
decision rule's seed measurement from 10 pairs to all 24. Once it lands, **T** is computed from the
RMS of all 24 (9401 − 9402) differences instead of the filler's ten; every cell is classified on its
**two-seed mean** (the rule's "moved" clause already uses the mean where a pair exists, so with
24 pairs it applies everywhere), and a pair with |9401 − 9402| > 10 is marked seed-sensitive as above.
The BASELINES section lists both seeds per cell. Until it lands, the rule runs as written (T from the
filler, seed 9401 per cell); a close-out that does not wait for it says so.

**Order and time.** Longest first by estimated `sb1129` duration: the running seed-9401 runs'
projections (sync of 2026-11-30 04:43 UTC: Locust Grasslands N/S 9.8 h, E/W 10.3, Woodland 8.4, Desert
6.3, Preta E/W 8.4 — × 0.75–0.88 of `sb1125`, Preta E/W × 1.10) and `sb1125` × 0.85 (Jenner) / × 0.88
(others) elsewhere. First 8 lanes: Jenner Grasslands E/W, Locust Grasslands E/W, Jenner Grasslands N/S,
Locust Grasslands N/S, Preta Grasslands E/W, Locust Woodland, Jenner Woodland, Jenner Desert; then Locust
Desert, Trebuchet E/W, Hunchback N/S, E/W, UrbanMech N/S, E/W as lanes free (7.5–10.3 h). Scheduler
simulation: ~105 lane-h, **~14.4 h wall** (lower bound 13.1 h; ~13 h if the GC tuning gives 10 %).

**Inbox file `60-open-board-seed2.yaml`** (behind `50-` and `55-`, dotted copy then `mv`, as in
Dispatch step 5). **Dispatch only if the box would otherwise idle after the Jenner file, or on the
user's word**; any real experiment the user picks goes ahead of it (drop it with a lower number, or
remove `60-` while pending). Needs no code change: `git diff eaf8021..` of `megamek_gym/`, `train_ppo.py`,
`eval.py`, `train_queue.py` is empty at the preparing commit, so its records train on the retrain's sim
(`7830c0d` + the output-identical GC tuning). **But the configs must be in the box checkout**: the box
is at `5e153e9`, which lacks the 14 `_s9402` configs, so a `git push box master` of a docs / configs-only
head is needed first (refused while `active/` is non-empty — at the latest, push in the gap before
the file starts; never `scp` the configs in, untracked files make records `dirty: true`). The counted
records then carry that head as `git.megamek_gym.commit`; the commit check reads `git diff 7830c0d..<record
commit> -- megamek_gym/` = the GC tuning only. Generator: a shell loop + `<scratchpad>/sched.py` (lane
scheduler, chained evals first); not checked in.
