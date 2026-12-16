# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-16.

## Box

- Running D-028 since 2026-12-16 21:03 UTC on master `f75a1c2` (deployed 21:01, compiled pathfinder, smoke ok): `99ze-known-reply-np.yaml`, `runs/queue__20261216_210309`, known reply (kzero) vs reach on Locust / Preta Woodland, Trebuchet Desert and the Hunchback Desert anchor × 2 seeds against the new Princess, 16 runs + 32 chained evals, 8 lanes. First SPS: Locust kzero 85, Preta reach 140; ETA ≈ 11:00–11:30 UTC 2026-12-17. Close-out: apply the decision rule in the [entry](experiments/2026-12-16-known-reply-new-princess.md). No watcher is running: check `box_status.py --brief` by hand.
- **RAID degraded since 2026-12-13:** `nvme0n1` no longer answers its controller (`smartctl` identify fails); `md1` / `md2` run on `nvme1n1` alone. Needs a Hetzner disk replacement (downtime, covers the pending reboot), then partition copy, re-add and bootloader. The user chose to train meanwhile (2026-12-14); the swap interrupts the queue, which the daemon resumes from `active/`. `runs/BOX_ALERT.txt` stays until the mirror is whole.

## Prepared, not dispatched

- Nothing for the box. DIRECTIONS.md *Ready* is empty; the next box file is not chosen.

- D-009 (powered firing search) is paused at a partial reading: the workstation ran out of memory (27 GB) and Claude Code stopped its jobs and the box watcher. Hunchback resolved (search − base −2.4 ± 0.9), Jenner 60 of 200 games. Resume (about 1 h, 6 processes) only on the user's word: `./dispatch.sh resume.txt` in the session scratchpad's `d009/`; [entry](experiments/2026-12-15-powered-firing-search.md). The box watcher is not running either: check `box_status.py --brief` by hand.

## Programme (user, 2026-12-15)

- All effort on upstream MegaMek until the sim matches the new Java. Done: Java cut over (megamek `main` = `6463b6e96d`: upstream `1ead294a6b` + bridge with rank-term / fire-control dumps, slot injection, both terminal reports; nothing pushed), rules ports, and the Princess port batch ([integration](experiments/2026-12-16-upstream-port-integration.md)). Left, in order: re-collect the old-Java stored sets and drop the test-side old-rule switches (T-208 / T-350), re-record the parity accepted table (T-581), re-measure passive starts before any Downtown training (T-400), then one retrain (timing is the user's).
- Agents: at most one Fable agent at a time, or up to three when all are Opus; complex work is split into Opus-sized pieces with the validating tests written first (user, 2026-12-15).

## State of master (merged 2026-12-16)

- Master `66c6f3b`: the port batch. Princess against stored new-Java decisions: her pick differs on 0 of 849 open-board, 4 of 856 water, 2 of 551 sprint, 19 of 723 Downtown decisions. Unit suite 4,377 passed (it then needed `MEGAMEK_WS_MEM=14G`; branch `ws-suite-fixes` brings its peak to 7.0 GB, inside the default 9 GB cap); exhaustive 76; integration 26; validation 355 of 356 before the T-583 test fix. Game hashes re-recorded (`REFERENCE_SIM = "9fabf33"`).
- Every seeded game changed: checkpoints trained before `66c6f3b` face a different Princess (defensive posture, hold credit, new long-range targets, fewer kicks and sprints; games against a random policy about 25 % longer).
- Open sim gaps found on the way: bridge collapse damage and load sum (T-540), Downtown building entries (T-521, T-522, T-541, T-570 to T-572), parity gate 12 groups against old-Java cells (T-581).
- Deployed: the box runs master `ede0a2a` (2026-12-16), without the reply-oracle speed-up merged after it; deploy between queues only.

## Held branches

- None. Leftover merged worktrees and branches are listed under item 10 below.

## Waiting on the user


1. Known reply (zero fill) as the default reply block (T-260): never below reach in 7 cells, gains in 4, mean +5.6 win points at 1.31x a reach run ([breadth](experiments/2026-12-09-known-reply-breadth.md)). Recommend: yes, as a kzero column in the next full retrain. Re-measuring on the new Princess now (D-028, box).
2. No-contact cost: the design note's 8 questions ([note](no-contact-cost-design.md); recommendations per question in the [entry](experiments/2026-12-09-no-contact-cost.md)). The Trebuchet tax at 0.1 re-reads as −3.5 W − L pooled [−5.7, −1.3], not −8.8 ([re-read](experiments/2026-12-14-treb-desert-nc-spread.md)).
3. Box disk replacement (Hetzner request for `nvme0n1`; check `nvme1n1` SMART first), with the reboot.
4. Expected-melee charge on a firing-phase kill (recommend: drop).
5. `target_kl` reads the last minibatch (recommend: keep).
6. The 6M training budget.
7. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
8. Roadmap after melee; Downtown retrain timing.
12. Enemy falls in the reward before learned melee trains (D-027): a kicked fall costs 10.5 W − L points, about 0 beyond the next three rounds' damage ([entry](experiments/2026-12-15-knockdown-value.md)). Recommend: no new term; at most an opt-in symmetric key as an arm.
9. Depth-1 water leg cover in `obs_los_rule`; Jenner `cool` heat rule; `ExpectedDamageReward` static weapon damage (D-025).
13. `auto_wake_pilot` against the new Java (T-361): Java offers a prone knocked-out RL unit a conscious pilot's moves (a get-up that cannot succeed: +1 heat, fall, pilot hit), the sim offers the stay; 53 of 2,122 random-policy decisions. Recommend: auto-wake off by default.
10. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
14. Observation LOS / cover on divided lines (T-023): fire now follows Java (one side's woods and cover together); the observation and Cover reward keep the old rule. Following Java changes 46 of 73,712 Woodland pairs, 102 of 295,392 Grasslands, 4 BattleForce 2, 3 Downtown ([entry](experiments/2026-12-16-jumped-target-tohit.md)). Recommend: yes, at the batch retrain.
15. Linear entropy anneal (`ent_coef_end: 0.005`) in the recipe: holds on the new Princess (D-029: +2.8 win / +5.7 W − L over 4 valid pairs, Locust +5.3, Preta / Hunchback Woodland ≈ 0, never harmful; size follows the control's final entropy), after +3.1 / +6.2 on 3 cells of the old Princess ([entry](experiments/2026-12-16-ent-anneal-new-princess.md)). Recommend: adopt at the batch retrain, no constant twin.
