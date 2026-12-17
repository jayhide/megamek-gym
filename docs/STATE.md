# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-16.

## Box

- Running D-028 since 2026-12-16 21:03 UTC on master `f75a1c2` (deployed 21:01, compiled pathfinder, smoke ok): `99ze-known-reply-np.yaml`, `runs/queue__20261216_210309`, known reply (kzero) vs reach on Locust / Preta Woodland, Trebuchet Desert and the Hunchback Desert anchor × 2 seeds against the new Princess, 16 runs + 32 chained evals, 8 lanes. First SPS: Locust kzero 85, Preta reach 140; ETA ≈ 11:00–11:30 UTC 2026-12-17. Close-out: apply the decision rule in the [entry](experiments/2026-12-16-known-reply-new-princess.md). The director session of 2026-12-16 watches it; if that session is gone, check `box_status.py --brief` by hand.
- **RAID degraded since 2026-12-13:** `nvme0n1` no longer answers its controller (`smartctl` identify fails); `md1` / `md2` run on `nvme1n1` alone. Needs a Hetzner disk replacement (downtime, covers the pending reboot), then partition copy, re-add and bootloader. The user chose to train meanwhile (2026-12-14); the swap interrupts the queue, which the daemon resumes from `active/`. `runs/BOX_ALERT.txt` stays until the mirror is whole.

## Prepared, not dispatched

- Nothing for the box. Next box file: D-030 as a screen of short parallel runs (no-contact cost variants on the new recipe, Desert mirrors; user, 2026-12-16: short and parallel before long runs), the winner confirmed at 3M, after D-028 closes.
- D-009 (powered firing search) is paused at a partial reading: the workstation ran out of memory (27 GB) and Claude Code stopped its jobs and the box watcher. Hunchback resolved (search − base −2.4 ± 0.9), Jenner 60 of 200 games. Resume only on the user's word; its dispatch script was lost in the 2026-12-16 reboot and must be rebuilt; [entry](experiments/2026-12-15-powered-firing-search.md).

## Programme (user, 2026-12-15)

- All effort on upstream MegaMek until the sim matches the new Java (megamek `main` = `6463b6e96d`: upstream `1ead294a6b` + bridge; nothing pushed). Done: cut-over, rules ports, Princess port batch ([integration](experiments/2026-12-16-upstream-port-integration.md)), stored sets P1, P2, P4, bridge port. Left, in order: passive starts (T-400), corpora / skid / water sets and the last old-rule switches (T-208 / T-350), parity reference and accepted table (T-581), then one retrain (timing is the user's).
- Agents: at most one Fable agent at a time, or up to three when all are Opus; complex work is split into Opus-sized pieces with the validating tests written first (user, 2026-12-15).

## State of master

- `integ-1217a` merged 2026-12-16 (bridge runs T-601, collapse mass T-338, Princess's building hazard): unit suite 4,399 passed, validation 361 passed, parity gate 12 groups, all against old-Java cells (T-581).
- Checkpoints trained before `66c6f3b` face a different Princess. The box runs `f75a1c2`, without the P4 rules and the bridge port; deploy between queues only.

## In flight and held branches

- `recollect-p6`: passive starts. Downtown being re-measured on the merged sim, then every start Java's Princess parks from is listed, no margin (user, 2026-12-16); borderline starts get more Java games first.
- `recollect-p3`: corpora, breach, building, skid, water and physical sets from the new Java; in progress, needs a review if sim code changes.
- `recollect-parity`: 13,200 new-Java games for the parity reference, running since 2026-12-16 15:10 PST, about 7 h left at 16:50 (`runs/outcome_parity/javaref-6463b6e96d/progress.log`; resume with its `start.sh`). Then T-581.
- The 2026-12-16 reboot wiped `/tmp`: older worktrees are gone (git lists them as prunable), and D-009's `dispatch.sh` with them.

## Retrain recipe, decided 2026-12-16

- `ent_coef_end: 0.005`; known reply zero fill if D-028 agrees; one-sided LOS / cover (T-023); depth-1 water leg cover input (T-683).

## Waiting on the user

2. No-contact cost: the design note's 8 questions ([note](no-contact-cost-design.md); recommendations per question in the [entry](experiments/2026-12-09-no-contact-cost.md)). The Trebuchet tax at 0.1 re-reads as −3.5 W − L pooled [−5.7, −1.3], not −8.8 ([re-read](experiments/2026-12-14-treb-desert-nc-spread.md)).
3. Box disk replacement (the user is writing the Hetzner request for `nvme0n1`), with the reboot. Before the swap check, on the admin account: `nvme1n1` SMART; that its EFI partition holds a bootloader (the mounted `/boot/efi` is on the dead disk); and that a missing `/boot/efi` does not stop the boot.
4. Expected-melee charge on a firing-phase kill. Recommend: keep, i.e. no change (the user's argument, 2026-12-16: an expected reward charges what was likely before the dice; dropping it lets the fire's dice back in). No training run ever compared the two.
5. `target_kl` reads the last minibatch (recommend: keep).
6. The 6M training budget: the user prefers discouraging hiding to longer training (2026-12-16); stays 3M, D-030 tests the no-contact cost on the new recipe.
7. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
9. Static weapon damage in the expected-damage reward (measured, D-025): switching mostly rescales the term per unit (Trebuchet x0.79, Jenner x0.93, others ~1) and changes the preferred move on at most 2 % of decisions ([entry](experiments/2026-12-16-expected-weapon-damage.md)). Recommend: keep.
8. Roadmap after melee; Downtown retrain timing.
12. Enemy falls in the reward before learned melee trains (D-027): a kicked fall costs 10.5 W − L points, about 0 beyond the next three rounds' damage ([entry](experiments/2026-12-15-knockdown-value.md)). Recommend: no new term; at most an opt-in symmetric key as an arm.
13. `auto_wake_pilot` against the new Java (T-361): Java offers a prone knocked-out RL unit a conscious pilot's moves (a get-up that cannot succeed: +1 heat, fall, pilot hit), the sim offers the stay; 53 of 2,122 random-policy decisions. Recommend: auto-wake off by default.
10. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
