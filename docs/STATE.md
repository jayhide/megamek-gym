# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-15.

## Box

- Running `99zc-ent-anneal.yaml` (`runs/queue__20261215_164918`, D-015: constant / linear / late entropy anneal on Jenner Desert, Jenner Woodland, Trebuchet Desert, 2 seeds; 18 runs + 36 evals, ~81 lane-h, 12-14 h, dispatched 2026-12-15 16:49 UTC; [entry](experiments/2026-12-15-ent-coef-anneal.md)) on master `45d7dae`. Close-out per the entry when the inbox line `-> done/` appears. No watcher is running (stopped by Claude Code for memory; restart only on the user's word): check `box_status.py --brief` by hand. The breadth queue `99zb` drained 2026-12-15 and is closed out (branch "broad", [entry](experiments/2026-12-09-known-reply-breadth.md)).
- **RAID degraded since 2026-12-13:** `nvme0n1` no longer answers its controller (`smartctl` identify fails); `md1` / `md2` run on `nvme1n1` alone. Needs a Hetzner disk replacement (downtime, covers the pending reboot), then partition copy, re-add and bootloader. The user chose to train meanwhile (2026-12-14); the swap interrupts the queue, which the daemon resumes from `active/`. `runs/BOX_ALERT.txt` stays until the mirror is whole.

## Prepared, not dispatched

- Nothing for the box. Next box candidate is not chosen: after D-015, pick from DIRECTIONS.md *Ready*.

- D-009 (powered firing search) is paused at a partial reading: the workstation ran out of memory (27 GB) and Claude Code stopped its jobs and the box watcher. Hunchback resolved (search − base −2.4 ± 0.9), Jenner 60 of 200 games. Resume (about 1 h, 6 processes) only on the user's word: `./dispatch.sh resume.txt` in the session scratchpad's `d009/`; [entry](experiments/2026-12-15-powered-firing-search.md). The box watcher is not running either: check `box_status.py --brief` by hand.

## Held branches

- `t011-ammo-explosion` (ammunition explosion damage, reviewed: no rule mismatch; review fixes and hash re-record in progress), `t234-rubble-collapse`, `t232-princess-residues` (in progress). All change seeded games: merge together, re-record the game-hash references once on the integrated tree, deploy only between queues. T-011 shifts returns on explosion endings (the reward sees the transferred damage).

## Waiting on the user

1. Known reply (zero fill) as the default reply block (T-240): never below reach in 7 cells, gains in 4, mean +5.6 win points at 1.31x a reach run ([breadth](experiments/2026-12-09-known-reply-breadth.md)). Recommend: yes, as a kzero column in the next full retrain.
2. No-contact cost: the design note's 8 questions ([note](no-contact-cost-design.md); recommendations per question in the [entry](experiments/2026-12-09-no-contact-cost.md)). The Trebuchet tax at 0.1 re-reads as −3.5 W − L pooled [−5.7, −1.3], not −8.8 ([re-read](experiments/2026-12-14-treb-desert-nc-spread.md)).
3. Box disk replacement (Hetzner request for `nvme0n1`; check `nvme1n1` SMART first), with the reboot.
4. Expected-melee charge on a firing-phase kill (recommend: drop).
5. `target_kl` reads the last minibatch (recommend: keep).
6. The 6M training budget.
7. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
8. Roadmap after melee; Downtown retrain timing.
12. Enemy falls in the reward before learned melee trains (D-027): a kicked fall costs 10.5 W − L points, about 0 beyond the next three rounds' damage ([entry](experiments/2026-12-15-knockdown-value.md)). Recommend: no new term; at most an opt-in symmetric key as an arm.
11. Rebase of the megamek fork onto upstream (T-208): 3,593 commits behind, upstream now defaults to Core Rules, 14 changes matter under Total Warfare ([survey](experiments/2026-12-15-upstream-megamek-survey.md)). Recommend: yes, as its own project after melee, with `RULES_TW` pinned.
9. Depth-1 water leg cover in `obs_los_rule`; Jenner `cool` heat rule; `ExpectedDamageReward` static weapon damage (D-025).
10. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
