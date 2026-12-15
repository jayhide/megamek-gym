# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-15.

## Box

- Running `99zc-ent-anneal.yaml` (`runs/queue__20261215_164918`, D-015: constant / linear / late entropy anneal on Jenner Desert, Jenner Woodland, Trebuchet Desert, 2 seeds; 18 runs + 36 evals, ~81 lane-h, 12-14 h, dispatched 2026-12-15 16:49 UTC; [entry](experiments/2026-12-15-ent-coef-anneal.md)) on master `45d7dae`. Close-out per the entry when the inbox line `-> done/` appears. No watcher is running (stopped by Claude Code for memory; restart only on the user's word): check `box_status.py --brief` by hand. The breadth queue `99zb` drained 2026-12-15 and is closed out (branch "broad", [entry](experiments/2026-12-09-known-reply-breadth.md)).
- **RAID degraded since 2026-12-13:** `nvme0n1` no longer answers its controller (`smartctl` identify fails); `md1` / `md2` run on `nvme1n1` alone. Needs a Hetzner disk replacement (downtime, covers the pending reboot), then partition copy, re-add and bootloader. The user chose to train meanwhile (2026-12-14); the swap interrupts the queue, which the daemon resumes from `active/`. `runs/BOX_ALERT.txt` stays until the mirror is whole.

## Prepared, not dispatched

- Nothing for the box. Next box candidate is not chosen: after D-015, pick from DIRECTIONS.md *Ready*.

- D-009 (powered firing search) is paused at a partial reading: the workstation ran out of memory (27 GB) and Claude Code stopped its jobs and the box watcher. Hunchback resolved (search − base −2.4 ± 0.9), Jenner 60 of 200 games. Resume (about 1 h, 6 processes) only on the user's word: `./dispatch.sh resume.txt` in the session scratchpad's `d009/`; [entry](experiments/2026-12-15-powered-firing-search.md). The box watcher is not running either: check `box_status.py --brief` by hand.

## Programme (user, 2026-12-15)

- Finish and merge the code changes in flight (`sim-integ-1215b`, `t235-los-table-cache`), then put all effort on upstream MegaMek: bring `../megamek` (and `mm-data`) up to date with Total Warfare pinned (T-208), review what upstream changed, port it to the sim (T-209 to T-214 and whatever validation against the new Java shows). No new experiment directions until that is done; the box finishes D-015.

## Held branches

- `t234-rubble-collapse` (`957af68`, weak-building paths in the RL search): Java's rule is right but the sim's tie path at weak buildings drops end states live Java offers on Downtown (5 JVM validation failures); held until T-245 (tie order), then re-merge. `sim-integ-1215b` (T-011 ammunition explosions, T-232 / T-233 Princess) merged 2026-12-15 as `fbfddb3`, full JVM validation green on Java 17; not deployed (box busy). T-011 shifts returns on explosion endings.
- `ws-phase0` (resource plan phase 0, in progress); phase 1 approved, starts when phase 0 lands ([plan](workstation-resource-plan.md)).
- **Paused 2026-12-15 (usage cap): every agent stopped. At most one Fable agent at a time from now on (user).** Resume order: (1) cut-over verification, (2) the two ports, (3) resource plan phase 1.
- Java cut-over verified 2026-12-15 from the main checkouts (`../megamek` `39282d3e55` = upstream `1ead294a6b` + bridge + T-288, Java 21, build up to date; `../mm-data` `43d5045934`; fallbacks `main-pre-upstream-1215`): integration 26/26, validation 226/274 with 48 failures, the [sync entry](experiments/2026-12-16-upstream-sync.md)'s set except `TestCrewRollRecords[melee_trace]` and one `TestCritStateStepByStep` case now passing and the two new seed-pinned `TestAmmoExplosion` tests failing (T-280). Owed: STATE / T-208 / T-287 rewrite. Merge reviewed sound; audits: [rules](experiments/2026-12-16-upstream-rules-audit.md) (17 changes), [Princess](experiments/2026-12-16-upstream-princess-audit.md) (18). Not pushed.
- Stopped mid-work, uncommitted files in their worktrees (`scratchpad/port-cover/wt` 23 files, `port-melee/wt` 7 + 2 commits, `ws1/wt` 28): `port-cover-water` (T-210, T-211), `port-melee-getup` (T-209, T-300, T-301), `ws-phase1` (resource plan phase 1, approved). A resumed or fresh agent re-reads the uncommitted diff first. After them: Princess ports in the audit's order, T-280 re-pins, stored Java sets re-collected, one integration + hash re-record, one retrain.
- `t235-los-table-cache` (`0fb8b32`): LOS table cache (unit suite 542 s -> 357 s cold), reviewed, review fixes committed, fix agent's gate report pending; merge after master takes the integration (docs conflicts only expected).

## Waiting on the user

1. Known reply (zero fill) as the default reply block (T-260): never below reach in 7 cells, gains in 4, mean +5.6 win points at 1.31x a reach run ([breadth](experiments/2026-12-09-known-reply-breadth.md)). Recommend: yes, as a kzero column in the next full retrain.
2. No-contact cost: the design note's 8 questions ([note](no-contact-cost-design.md); recommendations per question in the [entry](experiments/2026-12-09-no-contact-cost.md)). The Trebuchet tax at 0.1 re-reads as −3.5 W − L pooled [−5.7, −1.3], not −8.8 ([re-read](experiments/2026-12-14-treb-desert-nc-spread.md)).
3. Box disk replacement (Hetzner request for `nvme0n1`; check `nvme1n1` SMART first), with the reboot.
4. Expected-melee charge on a firing-phase kill (recommend: drop).
5. `target_kl` reads the last minibatch (recommend: keep).
6. The 6M training budget.
7. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
8. Roadmap after melee; Downtown retrain timing.
12. Enemy falls in the reward before learned melee trains (D-027): a kicked fall costs 10.5 W − L points, about 0 beyond the next three rounds' damage ([entry](experiments/2026-12-15-knockdown-value.md)). Recommend: no new term; at most an opt-in symmetric key as an arm.
9. Depth-1 water leg cover in `obs_los_rule`; Jenner `cool` heat rule; `ExpectedDamageReward` static weapon damage (D-025).
10. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
