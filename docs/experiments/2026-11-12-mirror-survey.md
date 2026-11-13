# Mirror-matchup survey: six units × five boards on the reach-on recipe

Date: 2026-11-12 · Status: in-progress
Git: megamek-gym `cc0c0bd`, megamek `840699c` (no Java changes)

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

## Results

## Conclusion

## Next steps
