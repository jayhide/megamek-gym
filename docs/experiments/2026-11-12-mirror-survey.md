# Mirror-matchup survey: six units × five boards on the reach-on recipe

> **Bottom line** — *Mirror-matchup survey: 6 units x 5 boards* · kind `experiment` · verdict `measured`
> **Q:** What does the current recipe achieve against Princess in every mirror fight the sim supports?
> **A:** Open boards: 70 to 88 % greedy wins for every unit but the Preta (62 to 73); Locust best. Downtown stalls everything slower than a light mech (Preta 10 to Trebuchet 46, many cap draws). Horizon is not the limit.

Date: 2026-11-12 → 2026-11-14 · Status: done (incl. the Grasslands E/W follow-up)
Git: megamek-gym `cc0c0bd` at launch (runner fix 8d65b49 and eval board-size fix de629d7 deployed before the
Grasslands evals), megamek `840699c` (no Java changes)

**Note (2026-11-25) — Preta row superseded, "every unit but the Preta" in doubt:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek), so both Pretas fired one PPC per round. The same checkpoints replayed on the corrected sim, not retrained, score 74.6 / 68.0 / 79.0 / 17.2 / 72.2 on Woodland / Desert / BattleForce 2 / Downtown / Grasslands (67.1 / 73.1 / 73.2 / 9.6 / 61.6 here) with about 2 % draws on the three flat boards: the slow-attrition reading of the Preta was the sim. Downtown is unchanged. In the same replays the Hunchback's Desert cell falls about 10 points under the current ammunition rules; the other units' cells were not replayed. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

A survey, not a test of one idea. Every published mirror number so far is the Trebuchet: Woodland
78.8 ± 1.9 off / 81.2 ± 1.9 reach-on ([2026-10-07](2026-10-07-woodland-baseline-preta-testbed.md),
[2026-11-10](2026-11-10-enemy-reach-channels.md)) and the desert line (~67–74 greedy across the
September sweeps, reach off). The other five sim units and three of the five supported boards have
never been trained on with the current recipe. The question is simply **what the current recipe
achieves against Princess in a fair fight, unit by unit and board by board** — the table the
project's "beat Princess" short-term goal is measured against, and the baseline any later
multi-unit / multi-board work (starting-location variety, firing control, self-play) will be
compared to.

What to look for, written before launch:

1. **Replication.** `mir-treb-woodland` is byte-identical in config to
   `cnn-mir-woodland-reach__9401` (seed 9401, 78.6 / 81.0 greedy on eval seeds 1 / 2). The two
   trainers run on different thread counts, so the match is statistical, not bitwise: expect the same
   number within the ~2-point seed spread. A larger gap would mean the recipe is less reproducible
   than the three-seed experiments assume.
2. **Unit profile.** The Trebuchet mirror is won at ~80 % because the recipe learns range control
   with a 3× ML / 2× SRM-6 loadout against a greedy opponent. The expectation is that the units
   Princess plays worst — the ones whose value is in staying out of her preferred bracket — win most:
   the Preta (PPCs, 6/9) and the fast lights (Locust 8/12, Jenner 7/11/5) should be high; the
   UrbanMech (2/3/2, AC/10) and Hunchback (4/6, AC/20) lowest, since neither side can control range
   and the fight is closer to a coin flip on dice. A mirror that ends near 50 % with a high draw
   share says the recipe found nothing to exploit in that matchup; a mirror near 50 % with few draws
   says it is dice.
3. **Board profile.** Downtown (buildings, LOS blocking, PSR on entry) and BattleForce 2 (water,
   bridges that collapse under 50 t) should be the two that separate the units most; Grasslands
   (32×17, twice the hexes) tests whether the recipe's horizon (40 rounds, `gamma 0.9`) still
   reaches contact for the slow units — a high truncation share for the UrbanMech there is the
   expected failure mode and is informative rather than a bug.
4. **Cost.** The fast units' move sets cost ~3.5× the Trebuchet's per step (Locust 20.8 ms vs 6.0 ms
   on Woodland under random play, 105 vs 50 legal destinations), so their runs are expected at
   ~15 h against ~5–6 h; Grasslands doubles the observation (19,771 vs 9,979 floats) on top. The
   queue is ordered longest first.

No pre-registered bar: the deliverable is the 6 × 5 table of greedy win / draw / loss rates and
average rounds, plus the replication check in (1).

## Setup

- Configs: `configs/mirror_survey/<unit>_<board>.yaml`, 30 files generated from
  `configs/reach_mirwood_on_s1.yaml` with only `rl_unit` / `opponent_unit`, `board` and `exp_name`
  changed (seed 9401 throughout): 38 envs × 128 steps, 616 updates (3M steps), `gamma 0.9`,
  `vf_coef 0.25`, `ent_coef 0.05`, expected-damage reward, 40-round cap, N/S deployment zones with
  `randomize_start`, `enemy_reach_channels: true`, `jump_mode: heuristic` (the Jenner and UrbanMech
  jump when a hex is unreachable on the ground). Units: Trebuchet TBT-5S, Preta C-PRT-O Invictus,
  Hunchback HBK-4G, Locust LCT-1V, Jenner JR7-D, UrbanMech UM-R60. Boards: Woodland, Desert
  Mountain 2, BattleForce 2, City (Downtown), Grasslands C BattleMat (32×17).
- Queue: `configs/queue_mirror_survey.yaml`, run on the box through the inbox (8 lanes), Locust and
  Jenner runs first, Grasslands first within each unit; each run carries two dependent evals
  (`eval.py --deterministic --num-episodes 1000`, seeds 1 and 2). Expected ~1.5 days of box time
  (10 fast-unit runs at ~15 h, 20 at ~5–6 h, plus evals).
- Reference: `cnn-mir-woodland-reach__940{1,2,3}` (81.2 ± 1.9; seed 9401 = 78.6 / 81.0).
- Smoke: every pairing played two random episodes locally (all 30 construct, reset, step and
  terminate; the Downtown Hunchback / UrbanMech random games run to the 40-round cap, as expected
  for slow units that never meet under random play).

## Runs

Launched 2026-11-12 05:16 UTC on the box as inbox file `90-mirror-survey.yaml` (queue
`runs/queue__20261112_051640`, 8 lanes): the Locust and Jenner runs fill the first eight lanes
(Grasslands first), the remaining 22 runs and the chained evals follow as lanes free.

Progress log (box clock, UTC):

- 05:16 — host flag `reboot required` appeared with the first lane (a staged kernel / libc security
  update; unattended upgrades never reboot). Rebooted at once (the user ran the two commands: the
  lanes were ~4 min in, nothing checkpointed).
- 05:22 — box back, flag cleared; the daemon container had to be started by hand (`docker compose
  up -d`: an explicitly stopped container does not restart after a reboot) and resumed
  `90-mirror-survey.yaml` from `active/`, relaunching the eight Locust / Jenner lanes from scratch
  (05:22:16–20 UTC). Net cost of the reboot: ~6 min.
  The eight killed first attempts (`__20261112_0516xx` / `_0517xx` run dirs) keep `status: running`
  in their records — they died with the container before writing a final status — so they show as
  extra lanes in `experiments.py status` and each draws one `stalled:` line from the watcher; the
  queue state lists them as FAILED and retried. Ignore those eight; the live runs are the `_0522xx` dirs.
- 15:40 — `finished:` the first run, `cnn-mir-locust-downtown-reach` (10 h 18, SPS 80; cumulative
  training win rate 59.5 %, rolling 76 %). Its two chained evals **failed at once**: the queue runner
  resolved the finished lane's run dir by queue index and picked the dead pre-reboot dir
  (`_051652`, no checkpoint) over the retry (`_052219`) — a runner bug exposed by the reboot
  (`train_queue.find_run_dir_by_record` returned the first record claiming the slot). Fixed in code
  (newest record wins; dependents read the latest outcome for their parent) with a regression test,
  but the running daemon has the old code and `git push box` is refused while a queue is active, so
  the same failure will hit the other seven relaunched runs' evals (14 more). Recovery: a second inbox
  file, `91-mirror-survey-evals.yaml`, with the 16 evals as explicit-checkpoint `kind: eval` entries
  on the `_0522xx` run dirs; the daemon runs it as soon as the survey file drains. The 22 runs that
  never started before the reboot are unaffected.
- 18:27 — `finished:` `cnn-mir-locust-desert-reach` (13 h 05, SPS 63; training win 60.0 %, rolling
  82 %); its chained evals failed as predicted (recovered by `91-mirror-survey-evals.yaml`).
  `mir-jenner-downtown` took the lane.
- 18:56 — `finished:` `cnn-mir-jenner-desert-reach` (13 h 33, SPS 61; training win 51.9 %, rolling
  64 %); chained evals failed as predicted (recovery file). `mir-preta-grass` took the lane.
- 19:39 — `finished:` `cnn-mir-locust-bf2-reach` (14 h 17, SPS 58; training win 61.2 %, rolling
  72 %); chained evals failed as predicted (recovery file). `mir-preta-woodland` took the lane.
- 20:12 — `finished:` `cnn-mir-jenner-woodland-reach` (14 h 50, SPS 56; training win 51.9 %, rolling
  58 %); chained evals failed as predicted (recovery file). `mir-preta-desert` took the lane.
- 20:25 — `finished:` `cnn-mir-locust-woodland-reach` (15 h 03, SPS 55; training win 66.1 %, rolling
  80 %); chained evals failed as predicted (recovery file). `mir-preta-bf2` took the lane. Six of the
  eight relaunched runs done; the two Grasslands runs remain (ETA ~01:30 UTC).
- 00:09 — `finished:` `cnn-mir-locust-grass-reach` (18 h 47, SPS 44; training win 59.1 %, rolling
  82 %); chained evals failed as predicted (recovery file). `mir-preta-downtown` took the lane.
- 00:33 — `finished:` `cnn-mir-jenner-grass-reach` (19 h 07, SPS 43; training win 53.1 %, rolling
  62 %); chained evals failed as predicted (recovery file). All eight relaunched runs are done (the
  16 stale-dir eval failures are the complete set the recovery file covers); from here every chained
  eval resolves normally. `mir-treb-grass` took the lane.
- 02:25 — `finished:` `cnn-mir-preta-desert-reach` (6 h 12, SPS 134; training win 52.6 %, rolling
  64 %) — the first run with working chained evals: `eval-mir-preta-desert-s1` started at once.
- 02:44 — `eval:` the first survey eval recorded (`preta-desert`, eval seed 1, 18 min with eight lanes busy): greedy win 73.5 %, W/L/D 735/67/198, 29.0 rounds.
- 03:02 — `eval:` `preta-desert` seed 2: 72.7 % (W/L/D 727/80/193); pairing complete at 73.1 % over 2,000 games. `mir-treb-woodland` (the seed-9401 replication) took the lane.
- 03:08 — `finished:` `cnn-mir-jenner-downtown-reach` (8 h 40, SPS 96; training win 57.6 %, rolling 82 %); its chained evals started.
- 03:19 — `eval:` `jenner-downtown` seed 1: 74.0 % (W/L/D 740/239/21, 11.5 rounds).
- 03:26 — `finished:` `cnn-mir-preta-bf2-reach` (7 h 01, SPS 118; training win 50.3 %, rolling 66 %); its chained evals started.
- 03:32 — `eval:` `jenner-downtown` seed 2: 76.0 % (W/L/D 760/220/20); pairing complete at 75.0 %.
- 03:47 — `eval:` `preta-bf2` seed 1: 74.1 % (W/L/D 741/240/19, 19.3 rounds).
- 03:49 — `finished:` `cnn-mir-preta-woodland-reach` (8 h 10, SPS 101; training win 43.2 %, rolling 58 %); its chained evals started. `mir-treb-desert` took a lane.
- 03:52 — `eval:` `preta-bf2` seed 2: 72.3 % (W/L/D 723/247/30); pairing complete at 73.2 %.
- 03:56 — `finished:` `cnn-mir-jenner-bf2-reach` (12 h 13, SPS 68; training win 55.1 %, rolling 60 %); its chained evals started. All ten fast-unit runs are done.
- 04:14 — `eval:` `jenner-bf2` seed 1: 72.3 % (W/L/D 723/263/14, 10.5 rounds).
- 04:15 — `eval:` `preta-woodland` seed 1: 67.1 % (W/L/D 671/272/57, 22.2 rounds). `mir-treb-bf2` took a lane.
- 04:18 — `eval:` `preta-woodland` seed 2: 67.1 % (W/L/D 671/264/65); pairing complete at 67.1 %. `mir-treb-downtown` took a lane.
- 04:31 — `eval:` `jenner-bf2` seed 2: 74.3 % (W/L/D 743/245/12); pairing complete at 73.3 %. `mir-hbk-grass` took a lane (all Preta runs launched; Hunchbacks begin).
- 05:53 — `finished:` `cnn-mir-preta-downtown-reach` (5 h 43, SPS 145; training win 5.7 %, rolling
  10 %; 82,224 training games were 81 % draws, 13 % losses) — the Preta mirror on Downtown barely
  resolves inside the 40-round cap during training; the greedy eval decides whether that is the
  stochastic policy or the pairing. Its chained evals started. Health tick 05:59 UTC: RAID ok, RAM
  26/125 GB, disk 2 %, container up 25 h; **new flag: reboot required** (another kernel update) —
  drain the queue first, so it joins the deploy step at close-out.
- 06:09 — `eval:` `preta-downtown` seed 1: greedy win 10.6 % (W/L/D 106/62/832, 36.6 rounds) — the
  draws survive the greedy policy, so the Preta mirror on Downtown is a stalemate pairing under the
  40-round cap, not a stochastic-policy artefact. Seed 2 started.
- 06:25 — `eval:` `preta-downtown` seed 2: 8.5 % (W/L/D 85/52/863, 37.5 rounds); pairing complete at
  9.6 % win / 84.8 % draw over 2,000 games. `mir-hbk-woodland` took the lane.
- 06:33 — `finished:` `cnn-mir-preta-grass-reach` (11 h 36, SPS 71; training win 41.9 %, rolling
  50 %). **Its seed-1 eval crashed in 54 s** with a tensor-shape error (`544` vs `272` destination
  logits vs mask) — a real bug, not the checkpoint-path one: `eval.py` built the agent with the
  default 16x17 board, and Grasslands (32x17) is the first non-16x17 board any eval has run on. The
  conv heads are board-size agnostic, so the weights loaded silently. Fixed locally:
  `load_spatial_agent` now defaults to the checkpoint config's board (`checkpoint_board_dims`) and
  `eval.py` passes the env's resolved dims explicitly; regression test runs `eval.py` on a 32x17
  checkpoint (`tests/test_oracle.py`). Not deployable mid-queue, so **every Grasslands eval in
  files 90 and 91 will fail** (12 evals: six pairings × two seeds); they get a third recovery
  file after the deploy at close-out. Seed 2 of `preta-grass` is running into the same crash.
- 06:40 — `preta-grass` seed 2 failed as expected (same shape error). `mir-hbk-desert` took the lane.
- 09:11 — `finished:` `cnn-mir-treb-downtown-reach` (4 h 53, SPS 170; training win 35.1 %, rolling
  46 %; 141,655 training games were 36 % draws, 29 % losses). Its chained evals started.
- 09:18 — `eval:` `treb-downtown` seed 1: greedy win 47.2 % (W/L/D 472/168/360, 19.8 rounds; 6 min with seven lanes busy). Seed 2 started.
- 09:24 — `eval:` `treb-downtown` seed 2: 45.4 % (W/L/D 454/197/349); pairing complete at 46.3 %.
- 09:26 — `finished:` `cnn-mir-treb-desert-reach` (5 h 38, SPS 147; training win 61.0 %, rolling 68 %;
  294,408 training games, 1 % draws). Its chained evals started. `mir-hbk-bf2` took the freed lane.
- 09:31 — `eval:` `treb-desert` seed 1: greedy win 78.6 % (W/L/D 786/194/20, 10.4 rounds; 4 min). Seed 2 started.
- 09:37 — `eval:` `treb-desert` seed 2: 75.7 % (W/L/D 757/229/14); pairing complete at 77.2 %.
- 09:38 — `finished:` `cnn-mir-treb-woodland-reach` — the seed-9401 replication of the reach-on recipe
  (6 h 32, SPS 127; training win 70.6 %, rolling 82 %; 352,449 training games, 1 % draws).
  Both chained evals started at once (two lanes free).
- 09:42 — `eval:` `treb-woodland` (replication) seeds 1 / 2: 83.6 % / 81.7 % (W/L/D 836/158/6 and
  817/180/3, 7.8 rounds); pairing complete at **82.7 %** vs the reference seed-9401 run's 78.6 / 81.0
  (79.8) and the three-seed mean 81.2 ± 1.9 — the recipe reproduces (same box, same seed, a different
  lane mix; the 3-point gap is within the seed spread). `mir-hbk-downtown` and `mir-urbie-grass` took
  the two freed lanes (the UrbanMech on 32x17 Grasslands estimates ~28 h — the survey's longest run).
  Health tick 09:47 UTC: RAID ok, RAM 29/125 GB, load 45, disk 2 %, container up 28 h; reboot flag
  still pending; 8 lanes busy, inbox: file 90 active, file 91 pending.
- 10:13 — `finished:` `cnn-mir-treb-bf2-reach` (6 h 00, SPS 138; training win 77.1 %, rolling 86 %;
  324,780 training games, 1 % draws). Its chained evals wait for a lane.
- 16:06 — the watcher delivered six hours of events in one batch (the workstation's sync timer had
  stalled; the records are intact, so the batch below is read from `run.json` / `evals/`). In that
  window 11 runs finished and 18 evals ran:
  - `eval:` `treb-bf2` 87.7 / 88.9 → **88.3 %** (9.0 rounds) — the survey's best pairing so far.
  - `finished:` `treb-grass` (9 h 55, SPS 83; training win 70.5 %); both Grasslands evals failed
    (shape bug, as predicted).
  - `finished:` `hbk-woodland` (4 h 39; 64.3 %) → greedy 75.1 / 75.9 = **75.5 %**, 8.4 rounds.
  - `finished:` `hbk-desert` (4 h 21; 61.6 %, 14 % draws) → 74.9 / 76.1 = **75.5 %**, 14 rounds, ~10 % draws.
  - `finished:` `hbk-grass` (8 h 21, SPS 99; 65.6 %); both Grasslands evals failed (shape bug).
  - `finished:` `hbk-downtown` (4 h 07; 19.9 %, 59 % draws) → 32.1 / 30.3 = **31.2 %**, 47 % draws,
    24 rounds — Downtown stalemates again, less severe than the Preta's.
  - `finished:` `hbk-bf2` (4 h 39; 71.9 %) → 81.5 / 79.7 = **80.6 %**, 8.4 rounds.
  - `finished:` `urbie-desert` (4 h 01, SPS 207; 46.6 %, 37 % draws) → 55.1 / 53.7 = **54.4 %**,
    37 % draws, 24 rounds.
  - `finished:` `urbie-woodland` (4 h 11; 61.1 %) → 73.3 / 75.7 = **74.5 %**, 14.5 rounds.
  - `finished:` `urbie-downtown` (3 h 47; 23.2 %, 55 % draws) → 41.1 / 41.7 = **41.4 %**, 42 % draws.
  - `finished:` `urbie-bf2` (4 h 00; 65.0 %) → 77.7 / 76.2 = **77.0 %**, 13 rounds.
  - Health tick 16:07 UTC: RAID ok, RAM 5/125 GB, load 7, disk 2 %, container up 35 h; reboot flag
    pending. One lane left: `urbie-grass` at 97 % (ETA ~10 min); 29 of 30 runs complete.
  - Wrote `configs/queue_mirror_survey_grass_evals.yaml` (the 12 Grasslands evals with explicit
    checkpoints) to drop as file 92 once the fixed image is deployed.
- 16:14 — `finished:` `cnn-mir-urbie-grass-reach` (6 h 30, SPS 128; training win 62.8 %) — **all 30
  training runs complete**; its two Grasslands evals failed (shape bug). File 90 drained and landed in
  `failed/` as predicted (the 16 pre-fix chained evals + the 10 Grasslands evals). The daemon picked up
  file 91 at once: eight recovery evals running (`jenner-desert`, `jenner-woodland`, `locust-bf2`,
  `locust-desert`, seeds 1 / 2); `jenner-grass` seeds 1 / 2 failed (shape bug, expected).
- 16:37 — `eval:` `jenner-desert` seeds 1 / 2: 70.7 / 69.5 % (W/L/D 707/283/10 and 695/297/8, 9.5 rounds;
  21 min each with eight lanes busy); pairing complete at **70.1 %**. `locust-downtown` seeds 1 / 2 took the lanes.
- 16:43 — `eval:` three pairings complete (27 min per eval, eight lanes busy):
  - `jenner-woodland` 74.4 / 74.7 → **74.6 %** (W/L/D 744/247/9 and 747/237/16, 10.4 rounds).
  - `locust-bf2` 78.4 / 78.5 → **78.5 %** (W/L/D 784/213/3 and 785/210/5, 10.6 rounds).
  - `locust-desert` 79.2 / 80.6 → **79.9 %** (W/L/D 792/204/4 and 806/193/1, 11.2 rounds).
  `locust-grass` seeds 1 / 2 failed (shape bug, expected). `locust-woodland` seeds 1 / 2 took lanes.
- 16:50 — `eval:` the last two non-Grasslands pairings complete:
  - `locust-downtown` 76.5 / 76.3 → **76.4 %** (W/L/D 765/101/134 and 763/105/132, 14.0 rounds).
  - `locust-woodland` 87.1 / 87.5 → **87.3 %** (W/L/D 871/124/5 and 875/119/6, 10.1 rounds).
  File 91 drained to `failed/` (its four Grasslands evals). **Queue idle**: 24 of 30 pairings have
  both evals; the six Grasslands pairings wait for the deploy + file 92.
- 16:54 — **Deployed** (`git push box master` cc0c0bd..67940c3: the runner's newest-record fix 8d65b49
  and the eval board-size fix de629d7; `docker compose restart queue`) and dropped
  `92-mirror-survey-grass-evals.yaml` (12 Grasslands evals). All eight lanes took evals at once; the
  first (`locust-grass` seed 1) is past the step that crashed before — 32 episodes in its first minute,
  no traceback. The reboot flag stays for after the evals (the box is otherwise idle then).
- 17:11 — `eval:` the first Grasslands pairing: `treb-grass` 81.7 / 82.7 → **82.2 %** (W/L/D
  817/180/3 and 827/170/3, 8.2 rounds; 17 min each on the 32x17 board). The board-size fix holds.
  `hbk-grass` seeds 1 / 2 took the lanes.
- 17:28 — `eval:` three more Grasslands pairings complete:
  - `locust-grass` 81.0 / 82.1 → **81.5 %** (W/L/D 810/183/7 and 821/171/8, 10.8 rounds; 32 min).
  - `jenner-grass` 72.5 / 69.7 → **71.1 %** (W/L/D 725/266/9 and 697/285/18, 10.4 rounds; 31 min).
  - `hbk-grass` 74.8 / 72.3 → **73.5 %** (W/L/D 748/231/21 and 723/262/15, 9.3 rounds; 16 min).
  `urbie-grass` seeds 1 / 2 took lanes; `preta-grass` seeds 1 / 2 still running.
- 17:38 — `eval:` the last two pairings: `preta-grass` 62.0 / 61.3 → **61.6 %** (W/L/D 620/292/88 and
  613/315/72, 24.5 rounds; 43 min each) and `urbie-grass` 77.4 / 75.1 → **76.2 %** (774/217/9 and
  751/238/11, 14 rounds). File 92 landed in `done/`. **Survey complete**: 30 runs, 60 evals, 36 h 22 min of
  box time end to end (05:16 UTC Nov 12 → 17:38 UTC Nov 13), box idle; the reboot flag is left for the user.

## Results

Greedy win % (mean of two 1,000-episode seeded evals per checkpoint; draw share and mean rounds over the
2,000 games in brackets). Losses are the remainder.

| Unit \ Board | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Mean |
|---|---|---|---|---|---|---|
| Locust LCT-1V | **87.3** (1 % d, 10 r) | **79.9** (0 % d, 11 r) | **78.5** (0 % d, 10 r) | **76.4** (13 % d, 14 r) | **81.5** (1 % d, 11 r) | 80.7 |
| Jenner JR7-D | **74.6** (1 % d, 10 r) | **70.1** (1 % d, 10 r) | **73.3** (1 % d, 10 r) | **75.0** (2 % d, 11 r) | **71.1** (1 % d, 10 r) | 72.8 |
| Preta C-PRT-O Invictus | **67.1** (6 % d, 22 r) | **73.1** (20 % d, 29 r) | **73.2** (2 % d, 19 r) | **9.6** (85 % d, 37 r) | **61.6** (8 % d, 24 r) | 56.9 |
| Trebuchet TBT-5S | **82.7** (0 % d, 8 r) | **77.2** (2 % d, 10 r) | **88.3** (1 % d, 9 r) | **46.3** (35 % d, 20 r) | **82.2** (0 % d, 8 r) | 75.3 |
| Hunchback HBK-4G | **75.5** (1 % d, 8 r) | **75.5** (10 % d, 14 r) | **80.6** (1 % d, 8 r) | **31.2** (48 % d, 24 r) | **73.5** (2 % d, 9 r) | 67.3 |
| UrbanMech UM-R60 | **74.5** (2 % d, 14 r) | **54.4** (37 % d, 24 r) | **77.0** (1 % d, 13 r) | **41.4** (42 % d, 26 r) | **76.2** (1 % d, 14 r) | 64.7 |
| Mean | 76.9 | 71.7 | 78.5 | 46.6 | 74.4 | 69.6 |
Per pairing (train hours and SPS are from the box's eight-lane runs; the Locust / Jenner runs shared
the box with seven other fast-unit lanes for their first ten hours, so their SPS is a lower bound):

| Pairing | Run | Train h | SPS | Train win % | Greedy s1 / s2 | W / L / D (2,000) | Rounds |
|---|---|---|---|---|---|---|---|
| Locust / Woodland | `cnn-mir-locust-woodland-reach` | 15.1 | 55 | 66.1 | 87.1 / 87.5 | 1746 / 243 / 11 | 10.2 |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-reach` | 13.1 | 63 | 60.0 | 79.2 / 80.6 | 1598 / 397 / 5 | 11.4 |
| Locust / BattleForce 2 | `cnn-mir-locust-bf2-reach` | 14.3 | 58 | 61.2 | 78.4 / 78.5 | 1569 / 423 / 8 | 10.4 |
| Locust / Downtown | `cnn-mir-locust-downtown-reach` | 10.3 | 80 | 59.5 | 76.5 / 76.3 | 1528 / 206 / 266 | 13.8 |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-reach` | 18.8 | 44 | 59.1 | 81.0 / 82.1 | 1631 / 354 / 15 | 10.7 |
| Jenner / Woodland | `cnn-mir-jenner-woodland-reach` | 14.8 | 56 | 51.9 | 74.4 / 74.7 | 1491 / 484 / 25 | 10.4 |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-reach` | 13.6 | 61 | 51.9 | 70.7 / 69.5 | 1402 / 580 / 18 | 9.7 |
| Jenner / BattleForce 2 | `cnn-mir-jenner-bf2-reach` | 12.2 | 68 | 55.1 | 72.3 / 74.3 | 1466 / 508 / 26 | 10.4 |
| Jenner / Downtown | `cnn-mir-jenner-downtown-reach` | 8.7 | 96 | 57.6 | 74.0 / 76.0 | 1500 / 459 / 41 | 11.4 |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-reach` | 19.1 | 43 | 53.1 | 72.5 / 69.7 | 1422 / 551 / 27 | 10.4 |
| Preta / Woodland | `cnn-mir-preta-woodland-reach` | 8.2 | 101 | 43.2 | 67.1 / 67.1 | 1342 / 536 / 122 | 22.1 |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-reach` | 6.2 | 134 | 52.6 | 73.5 / 72.7 | 1462 / 147 / 391 | 28.9 |
| Preta / BattleForce 2 | `cnn-mir-preta-bf2-reach` | 7.0 | 118 | 50.3 | 74.1 / 72.3 | 1464 / 487 / 49 | 19.4 |
| Preta / Downtown | `cnn-mir-preta-downtown-reach` | 5.7 | 145 | 5.7 | 10.6 / 8.5 | 191 / 114 / 1695 | 37.0 |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-reach` | 11.6 | 71 | 41.9 | 62.0 / 61.3 | 1233 / 607 / 160 | 24.5 |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-reach` | 6.5 | 127 | 70.6 | 83.6 / 81.7 | 1653 / 338 / 9 | 7.8 |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-reach` | 5.6 | 147 | 61.0 | 78.6 / 75.7 | 1543 / 423 / 34 | 10.4 |
| Trebuchet / BattleForce 2 | `cnn-mir-treb-bf2-reach` | 6.0 | 138 | 77.1 | 87.7 / 88.9 | 1766 / 221 / 13 | 8.8 |
| Trebuchet / Downtown | `cnn-mir-treb-downtown-reach` | 4.9 | 170 | 35.1 | 47.2 / 45.4 | 926 / 365 / 709 | 19.6 |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-reach` | 9.9 | 83 | 70.5 | 81.7 / 82.7 | 1644 / 350 / 6 | 8.1 |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-reach` | 4.7 | 178 | 64.3 | 75.1 / 75.9 | 1510 / 471 / 19 | 8.4 |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-reach` | 4.4 | 190 | 61.6 | 74.9 / 76.1 | 1510 / 289 / 201 | 14.3 |
| Hunchback / BattleForce 2 | `cnn-mir-hbk-bf2-reach` | 4.7 | 178 | 71.9 | 81.5 / 79.7 | 1612 / 370 / 18 | 8.4 |
| Hunchback / Downtown | `cnn-mir-hbk-downtown-reach` | 4.1 | 201 | 19.9 | 32.1 / 30.3 | 624 / 426 / 950 | 24.3 |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-reach` | 8.3 | 99 | 65.6 | 74.8 / 72.3 | 1471 / 493 / 36 | 9.3 |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-reach` | 4.2 | 198 | 61.1 | 73.3 / 75.7 | 1490 / 476 / 34 | 14.5 |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-reach` | 4.0 | 207 | 46.6 | 55.1 / 53.7 | 1088 / 176 / 736 | 24.2 |
| UrbanMech / BattleForce 2 | `cnn-mir-urbie-bf2-reach` | 4.0 | 207 | 65.0 | 77.7 / 76.2 | 1539 / 447 / 14 | 13.2 |
| UrbanMech / Downtown | `cnn-mir-urbie-downtown-reach` | 3.8 | 219 | 23.2 | 41.1 / 41.7 | 828 / 323 / 849 | 25.7 |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-reach` | 6.5 | 128 | 62.8 | 77.4 / 75.1 | 1525 / 455 / 20 | 14.2 |

**Replication.** `mir-treb-woodland` reproduced `cnn-mir-woodland-reach__9401`: 83.6 / 81.7 (82.7)
against the reference's 78.6 / 81.0 (79.8), a 2.9-point gap on different thread counts, inside the
three-seed spread of that recipe (81.2 ± 1.9). The recipe is as reproducible as the three-seed
experiments assume.

**The two off-diagonal structures in the table are draws, not losses.** Every cell below 70 % has a
draw share above 30 % except the Preta on Woodland / Grasslands (6–8 % draws, 22–25 rounds, 27–30 %
losses). Loss rates are 10–25 % almost everywhere — the policy loses roughly one game in five to
Princess whatever the unit or board; where the win rate collapses it is because games reach the
40-round cap.

## Conclusion

Answering the four pre-registered questions:

1. **Replication holds** (82.7 vs 79.8, within the seed spread).
2. **Unit profile — the expectation was half right.** The Locust is the best unit for the recipe
   (80.7 % mean, 87.3 on Woodland, ≤1 % draws off Downtown), but the Jenner is only middling
   (72.8 %) and the Preta, predicted to be high, is the *worst* (56.9 % mean; 61.6–73.2 off
   Downtown with 6–20 % draws and 19–29-round games, against 8–14 rounds for every other unit).
   The two slow brawlers predicted lowest are not: Hunchback 73.5–80.6 and UrbanMech 74.5–77.0 on
   the three open boards, with ≤2 % draws — the recipe finds a positional exploit against Princess
   in those mirrors too, and they are not dice (losses 18–24 %, not 40 %). The Preta is the
   outlier because its mirror is a standoff: two PPCs with a 3-hex minimum range and a heat
   budget, so both sides sit at range and the per-round damage rate is low — the same per-round
   damage problem the asymmetric Preta vs Hunchback line has had since
   [2026-10-20](2026-10-20-preta-objective.md) (~50 % draws under every objective). That problem is
   the unit's, not its opponent's.
3. **Board profile — Downtown separates, BattleForce 2 does not, Grasslands is not a horizon test.**
   Downtown is the one board that sorts the units: the two lights still win (Locust 76.4, Jenner
   75.0; the Locust's 13 % draws are the only sign of trouble) and everything slower stalls —
   Trebuchet 46.3 (35 % draws), UrbanMech 41.4 (42 %), Hunchback 31.2 (48 %), Preta 9.6 (85 %),
   at 20–37 rounds. Buildings block LOS and cost PSRs on entry, and neither the agent nor Princess
   closes to a fight. BattleForce 2 (water, bridges) is the *easiest* board for every unit but the
   Locust (78.5–88.3, ≤1 % draws) — the water lanes channel the fight rather than separate the
   units. Desert Mountain 2 is the second-worst board for the slow units (UrbanMech 54.4 with 37 %
   draws; Hunchback 10 %, Preta 20 % draws) — elevation and rough terrain that a 2/3 or 4/6 unit
   cannot cross in time. Grasslands 32×17 did *not* test the recipe's horizon as intended: the
   deployment zones are N / S, the board's long axis is E / W, so the opening distance is the same
   17 rows as every 16×17 board; every unit scored within 2 points of its Woodland number with
   ≤2 % draws (UrbanMech 76.2, 14 rounds). The cost was real (Grasslands runs took 1.5–2× their
   Woodland twins) but the question is unanswered — an E / W deployment variant would answer it.
   *Answered 2026-11-14 in the follow-up below: the horizon is not binding.*
4. **Cost matched the estimate**: Locust / Jenner runs 8.7–19.1 h (fast-unit move sets, and the
   first eight shared the box), the rest 3.8–11.6 h; Grasslands 1.5–2× the 16×17 boards; 36 h 22 min
   wall end to end for 30 runs + 60 evals, including two recovery files.

What the table is for: the per-pairing baseline against which starting-location variety, firing
control, melee and self-play are measured, with one checkpoint per pairing on the box.

**Operational findings** (both fixed, both deployed):

- `train_queue.find_run_dir_by_record` resolved a finished lane's run dir to the *first* record
  claiming the queue slot, so after a retry (the reboot relaunch) the chained evals pointed at the
  dead dir. Newest record wins now; regression test in `tests/test_train_queue.py`.
- `eval.py` built the spatial agent on the default 16×17 board whatever the checkpoint trained on;
  the conv heads are board-size agnostic, so a 32×17 checkpoint loaded silently and crashed on the
  destination mask at the first step. Every Grasslands eval was the first eval ever run on a
  non-16×17 board. `load_spatial_agent` now defaults to the checkpoint config's board
  (`checkpoint_board_dims`); regression test in `tests/test_oracle.py`.
- The workstation's sync timer stalled for six hours (10:17–16:06 UTC Nov 13) and the watcher
  delivered the backlog in one batch; the box and its records were unaffected. The close-out table
  is built from `run.json` / `evals/` rather than the event lines for that reason.

## Next steps

1. **Downtown draws are the largest headroom in the table** (35–85 % draws for four of six units).
   First a diagnosis, not a fix: replay a sample of the drawn Downtown games from the Trebuchet and
   Hunchback checkpoints and classify them as *never met* (no damage exchanged) vs *met and stalled*
   (damage exchanged, then both sides hid). The former points at the 40-round cap / deployment
   distance on a building board; the latter at firing control and melee (Future Goals 4 / 5) —
   adjacent fights between buildings are exactly where the movement-only agent has nothing left to
   decide. A `max_game_rounds: 60` Trebuchet Downtown run (~5 h) is the cheap check on the former.
2. **Cross-board transfer eval of the 30 checkpoints** (each unit's five checkpoints on all five
   boards: 150 evals, ~3 h on eight lanes, no training): how much of a pairing's number is board
   specific, i.e. how far the current recipe is from the multi-board policy the Project Goal wants.
3. **Grasslands with E / W deployment** (one config change) to run the horizon test this survey
   meant to run. *Done 2026-11-14 (follow-up below): every unit still reaches contact; mean +2.8.*
4. The Preta line stays the motivating case for firing control (per-round damage rate), now with
   mirror evidence on five boards rather than one asymmetric matchup.

## Follow-up 2026-11-13: why the draws, and why the Preta

Two questions from the close-out — are the Downtown draws mechs stuck in buildings, and what makes
the Preta lag — answered by replaying games from the survey checkpoints with
`tools/analysis/mirror_draw_diagnosis.py` (200 greedy games per checkpoint, one env seed per game so
any game can be rendered with `tools/viewer/game_viewer.py --seed <n>`; the viewer now seeds the
sim env, which it did not before — the same bug `eval.py` had).

| Pairing | W / L / D (200) | Draws: never met / one-sided / stalled | Draw games: mean dist, rounds with no fire | Decided games: rounds, dmg dealt | Dmg dealt per round (all) | In a building (rounds) |
|---|---|---|---|---|---|---|
| treb-downtown | 101 / 33 / 66 | 63 / 0 / 3 | 8.2 hexes, 40 / 40 | 8.3, 99 | 3.6 | 0 % |
| hbk-downtown | 63 / 36 / 101 | 97 / 0 / 4 | 7.4 hexes, 39 / 40 | 10.3, 85 | 1.8 | 0 % |
| urbie-downtown | 88 / 25 / 87 | 69 / 1 / 17 | 7.6 hexes, 38 / 40 | 15.3, 54 | 1.3 | 1 % |
| preta-downtown | 23 / 21 / 156 | 67 / 15 / 74 | 6.1 hexes, 36 / 40 | 20.0, 70 | 0.9 | 0 % |
| locust-downtown | 149 / 23 / 28 | 27 / 0 / 1 | 8.1 hexes, 39 / 40 | 10.1, 43 | 2.6 | 20 % |
| jenner-downtown | 150 / 46 / 4 | 0 / 0 / 4 | 4.5 hexes, 25 / 40 | 11.2, 53 | 4.5 | 2 % |
| urbie-desert | 113 / 16 / 71 | 43 / 2 / 26 | 4.7 hexes, 38 / 40 | 14.8, 55 | 1.7 | 0 % |
| hbk-desert | 155 / 25 / 20 | 11 / 3 / 6 | 7.2 hexes, 37 / 40 | 11.8, 100 | 6.4 | 0 % |
| treb-desert | 151 / 47 / 2 | 0 / 0 / 2 | 8.9 hexes, 36 / 40 | 10.2, 108 | 10.2 | 0 % |
| preta-desert | 146 / 15 / 39 | 0 / 0 / 39 | 3.0 hexes, 27 / 40 | 26.6, 109 | 3.6 | 0 % |
| preta-woodland | 143 / 45 / 12 | 0 / 0 / 12 | 2.6 hexes, 2 / 40 | 20.9, 96 | 4.4 | 0 % |
| preta-grass | 112 / 70 / 18 | 0 / 0 / 18 | 3.1 hexes, 3 / 40 | 24.2, 99 | 3.9 | 0 % |
| preta-bf2 | 152 / 45 / 3 | 0 / 0 / 3 | 4.1 hexes, 1 / 40 | 18.7, 104 | 5.5 | 0 % |
| treb-woodland | 166 / 34 / 0 | 0 / 0 / 0 | — | 7.7, 108 | 13.9 | 0 % |

**Downtown draws are "never met", not "stuck".** Neither unit spends a round in a building hex
(the Locust is the exception at 20 % — it uses the roofs); the drawn games are 40 rounds at 7–8
hexes apart with no shot fired in 38–40 of them. The buildings block line of sight, both the agent
and Princess hold position out of each other's sight, and nobody closes. The lights win because
they can cross the open ground in one move (Jenner: jump) and get a shot before the reply; the
Trebuchet / Hunchback / UrbanMech cannot, and the agent has learned that walking into the open
against a hidden opponent is worse than waiting. The 15 % of Downtown draws that are "stalled"
(both sides took damage, then hid) are the Preta's and the UrbanMech's. Viewer games:
`runs/viewer/treb-downtown_seed1003_draw-never-met.html`, `hbk-downtown_seed1002_draw-never-met.html`,
`preta-downtown_seed1000_draw.html`; `jenner-downtown_seed1000_win.html` for the contrast.

**Desert draws for the slow units are the same shape** (UrbanMech: 43 of 71 draws never met, 38 of
40 rounds without a shot at ~5 hexes — the ridges play the role of the buildings;
`urbie-desert_seed1001_draw-never-met.html`).

**The Preta is slow attrition, not a standoff.** On the open boards its draws are all "stalled":
2–3 hexes apart, firing almost every round, ~100 damage dealt *and* taken over 40 rounds with both
units still standing. The unit has two weapons (Snub-Nose PPC 10 heat, Light PPC 5 heat, min range
3) on 11 heat sinks, so Princess's heat-limited fire control gets ~4 damage per round out of it
against ~14 for the Trebuchet's 3 ML + 2 SRM-6 (`Dmg dealt per round` above); a kill takes ~20
rounds and a share of games runs out of clock. The agent also fights it at 2–3 hexes, inside the
Light PPC's minimum range, because the Snub-Nose does 10 at short range — the movement policy is
doing what it can with the damage model it is given. Both facts point at firing control (which
weapons, and whether to run hot) as the lever, not at movement. Viewer games:
`preta-woodland_seed1000_win.html` (a 34-round win), `preta-woodland_seed1050_draw-stalled.html`;
`treb-woodland_seed1001_win.html` (4 rounds) for the contrast.

**Grasslands E/W.** The horizon test the survey meant to run is one config field
(`deploy_axis: ew`, already supported): `configs/mirror_survey_ew/<unit>_grass_ew.yaml` and
`configs/queue_mirror_survey_grass_ew.yaml` (six runs with chained evals). Random-play smoke:
opening distance 27–30 hexes (vs 13–15 under N/S) and UrbanMech games still reach contact.
Dispatched 2026-11-13 20:42 UTC as inbox file `93-mirror-survey-grass-ew.yaml` (queue
`runs/queue__20261113_204207`, six lanes; the Locust / Jenner runs ~19 h, the rest 6–12 h, by the N/S
timings). Results go in the Grasslands E/W column of [BASELINES.md](BASELINES.md).
- 20:52 — the watcher flagged all six lanes `stalled: heartbeat 10m old`: a startup artefact, not a
  stall. 235 processes (6 × 38 env workers + trainers) came up at once on the 32-thread box, so the first
  update took ~10 min; by 20:52 every lane was at update 1–2 with 40–70 s per update, i.e. 70–120 SPS
  (the record's `sps` of 8–16 divides by elapsed time including startup). The box had been rebooted by
  the user at 17:52 UTC (between the survey's last eval and this dispatch), so the reboot flag is dealt
  with; the daemon container came back on its own.
- 2026-11-14 04:04 UTC — `mir-urbie-grassew` finished (7h20, training win 69.7%, rolling 70.0%); its
  two evals started. Health tick: RAID ok, no reboot flag, container up 10 h, RAM 23/125 GB, load 66 on 32
  threads (five trainers + two evals), disk 2%. Remaining lanes: Hunchback 98% (minutes), Trebuchet 84%
  and Preta 80% (~1.5–2 h), Locust 60% and Jenner 59% (~5 h).
- 04:16 — `mir-hbk-grassew` finished (7h33, training win 74.8%, rolling 88.0%); evals pending a free
  lane behind the two UrbanMech evals.
- 04:16 — UrbanMech E/W evals: 79.0% / 79.9% greedy (seeds 1/2; 5 and 7 draws of 1000, mean length
  17 rounds) vs 77.4% / 75.1% under N/S. The 27–30-hex opening does not hurt the slowest unit; it
  still finds and finishes the fight. Hunchback evals started.
- 04:28 — Hunchback E/W evals: 82.0% / 83.1% greedy (10 and 9 draws, mean length 11 rounds) vs
  74.8% / 72.3% under N/S — about +9 points with the longer approach. Two of six pairings in; both
  at or above their N/S scores.
- 05:22 — `mir-treb-grassew` finished (8h36, training win 72.1%, rolling 82.0%); evals started.
- 05:29 — Trebuchet E/W evals: 85.6% / 85.1% greedy (7 and 5 draws, mean length 9 rounds) vs
  81.7% / 82.7% under N/S — about +3 points. Three of six in, all above N/S.
- 05:46 — `mir-preta-grassew` finished (8h58, training win 44.0%, rolling 56.0%); evals started.
  Locust and Jenner still training.
- 05:52 — Preta E/W evals: 65.6% / 65.0% greedy (40 and 35 draws, mean length 21 rounds) vs 62.0% /
  61.3% under N/S (88 and 72 draws) — about +4 points and half the draws. Four of six in, all above N/S.
- 07:41 — `mir-locust-grassew` finished (10h56, training win 59.2%, rolling 70.0%); evals started.
  Jenner is the last lane training.
- 07:56 — the watcher flagged `mir-jenner-grassew` stalled (update 610/616) — a stale sync, not a trainer
  stall: the box stopped answering between 07:46 and 07:54 UTC (no ICMP, no TCP on the ssh port, both
  ssh aliases time out; the workstation's internet is fine), so no pull has landed since 07:46. The
  Jenner run was ~6 min from finishing and the two Locust evals were running. If the host rebooted the
  container resumes `active/` from `latest.pt`; waiting for the sync to recover.
- 10:29 — box back after a hardware reset from the Robot console (the user found it reported *shut off*,
  traffic graph at zero from ~07:50). The previous boot's journal simply stops at 07:51:12 UTC on
  routine firewall-block lines: no panic, MCE, thermal or shutdown entry, i.e. an abrupt power loss
  at the hardware level, not a software failure. Second unplanned outage event on the box (the first
  was the planned reboot). If it recurs, open a Hetzner hardware ticket. Timeline: the Locust evals
  finished 07:48; `mir-jenner-grassew` finished 07:50:39 (11h08, training win 53.5%), 30 s before the
  power loss; its two evals had just launched and died with the box. On restart the daemon marked them
  FAILED and relaunched both into fresh lanes (10:29) — nothing to re-queue by hand.
- 10:29 — Locust E/W evals: 78.0% / 78.1% greedy (5 and 2 draws, mean length 12 rounds) vs 81.0% /
  82.1% under N/S — the first pairing *below* N/S, by ~3.5 points. Five of six in.
- Watcher nit: on the sync resuming, `box_watch.py` printed `stalled: … heartbeat 53h old` for eight
  *finished* survey runs (and `recovered:` for them when the sync went stale). Finished runs should be
  exempt from the stall rule. Cause: eight orphan records from the survey's first dispatch (05:16 on
  Nov 12, stopped before its first update and relaunched at 05:22) still say `running` with no
  heartbeat, so they sit permanently in the watcher's stalled set; a stale→current sync cycle cleared
  and re-raised the flag. Fix: `box_watch.py` now freezes each run's stall flag while the copy is
  stale instead of clearing it (test added), and the orphan records were marked `aborted` on the box.

The results table now also lives in [BASELINES.md](BASELINES.md), the standing scoreboard that
later recipes add columns to.

## Follow-up 2026-11-14: Grasslands E/W — the horizon test

The question item 3 of the Conclusion left open: does `gamma 0.9` with a 40-round cap reach contact
for a 2/3 unit across the 32-hex axis? Same recipe, seed and board as the Grasslands column, one
config field changed (`deploy_axis: ew`, zones on the long axis; opening distance 27–30 hexes vs
13–15 under N/S). Configs `configs/mirror_survey_ew/<unit>_grass_ew.yaml`, queue
`configs/queue_mirror_survey_grass_ew.yaml`; six runs + 12 evals, 2026-11-13 20:42 → 2026-11-14
10:36 UTC (13 h 54 wall, including a 2 h 38 outage — the box lost power, see the log above).

| Unit | N/S greedy (draws, rounds) | E/W greedy (draws, rounds) | Δ |
|---|---|---|---|
| Locust LCT-1V | 81.5 (1 %, 10.7) | 78.0 (0 %, 11.9) | −3.5 |
| Jenner JR7-D | 71.1 (1 %, 10.4) | 72.5 (1 %, 11.2) | +1.4 |
| Preta C-PRT-O Invictus | 61.6 (8 %, 24.5) | 65.3 (4 %, 21.4) | +3.7 |
| Trebuchet TBT-5S | 82.2 (0 %, 8.1) | 85.3 (1 %, 9.0) | +3.1 |
| Hunchback HBK-4G | 73.5 (2 %, 9.3) | 82.5 (1 %, 11.0) | +9.0 |
| UrbanMech UM-R60 | 76.2 (1 %, 14.2) | 79.5 (1 %, 17.1) | +3.3 |
| Mean | 74.4 | 77.2 | +2.8 |

Greedy = mean of two 1000-episode evals (seeds 1 / 2) as everywhere else; per-seed numbers and the
run ids are in the E/W block of [BASELINES.md](BASELINES.md).

**Answer: the horizon is not binding.** Doubling the opening distance adds one to three rounds to
the average game (the UrbanMech, 2/3 MP, now takes 17 rounds instead of 14) and nothing to the draw
share — ≤1 % for five units, and the Preta's draws *halve* (8 → 4 %). Five of six units score higher
than under N/S, the Hunchback by 9 points; the Locust's −3.5 is the only drop and sits at the edge of
the ~3-point seed-plus-eval noise band. So the 40-round cap and `gamma 0.9` do reach contact across
32 hexes for every unit in the pool, and the Downtown stalls are what the diagnosis above said they
are — line of sight, not horizon. Why the longer approach *helps* the slow units is a hypothesis,
not a result: both sides close at once, so contact is still only ~5 rounds away for 2/3 units, and
the extra approach rounds let the agent choose the geometry of the first exchange (which the reach
channels describe per destination) instead of inheriting it from the deployment draw. A deployment-
distance sweep on one pairing would test that; it is not queued.

Cost: 7.3–11.1 h per run with six lanes sharing the box (74–113 SPS), i.e. the Grasslands runs are
no longer the 1.5–2× outliers they were in the survey, where the first eight runs shared eight lanes.

Operational: the box lost power at 07:51 UTC (hardware; the Robot console showed it *shut off*; the
user hardware-reset it; details in the log). The daemon came back on its own, marked the two evals
killed mid-flight failed and relaunched them — the recovery path worked without a hand-written file.
`box_watch.py` now freezes stall flags while the synced copy is stale (commit 2f3f998).
