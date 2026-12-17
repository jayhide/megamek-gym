# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-16.

## Box

- Running D-028 since 2026-12-16 21:03 UTC on master `f75a1c2` (deployed 21:01, compiled pathfinder, smoke ok): `99ze-known-reply-np.yaml`, `runs/queue__20261216_210309`, known reply (kzero) vs reach on Locust / Preta Woodland, Trebuchet Desert and the Hunchback Desert anchor × 2 seeds against the new Princess, 16 runs + 32 chained evals, 8 lanes. First SPS: Locust kzero 85, Preta reach 140; ETA ≈ 11:00–11:30 UTC 2026-12-17. Close-out: apply the decision rule in the [entry](experiments/2026-12-16-known-reply-new-princess.md). The director session of 2026-12-16 watches it; if that session is gone, check `box_status.py --brief` by hand.
- **RAID whole** since 2026-12-17 04:41 UTC (the failed `nvme0n1` was replaced; `nvme1n1` SMART is clean). `runs/BOX_ALERT.txt` on the box is stale and can be deleted by the user.

## Prepared, not dispatched

- **D-030 hiding screen, next on the box** (merged, reviewed): `configs/queue_hiding_screen_1217.yaml`, 32 runs at 1M + 64 evals, ~7.5 h. When D-028 drains: apply its rule; if it says "breaks", `tools/analysis/hiding_screen_configs.py --reply reach` and commit; then `git push box master`, restart the daemon, compiled pathfinder, smoke, inbox as `99zf-hiding-screen.yaml` ([entry](experiments/2026-12-17-hiding-screen.md)). The split discount ([design](split-discount-design.md)) is a fallback: on stored games it pushes about 40 % as hard as the 0.1 charge.
- D-009 (powered firing search) is paused at a partial reading: the workstation ran out of memory (27 GB) and Claude Code stopped its jobs and the box watcher. Hunchback resolved (search − base −2.4 ± 0.9), Jenner 60 of 200 games. Resume only on the user's word; its dispatch script was lost in the 2026-12-16 reboot and must be rebuilt; [entry](experiments/2026-12-15-powered-firing-search.md).

## Programme (user, 2026-12-15)

- All effort on upstream MegaMek until the sim matches the new Java (megamek `main` = `6463b6e96d`: upstream `1ead294a6b` + bridge; nothing pushed). Done: cut-over, rules ports, Princess port batch ([integration](experiments/2026-12-16-upstream-port-integration.md)), stored sets P1, P2, P4, bridge port. Left, in order: passive starts (T-400), corpora / skid / water sets and the last old-rule switches (T-208 / T-350), parity reference and accepted table (T-581), then one retrain (timing is the user's).
- Agents: at most one Fable agent at a time, or up to three when all are Opus; complex work is split into Opus-sized pieces with the validating tests written first (user, 2026-12-15).

## State of master

- `integ-1217a` merged 2026-12-16 (bridge runs T-601, collapse mass T-338, Princess's building hazard): unit suite 4,399 passed, validation 361 passed, parity gate 12 groups, all against old-Java cells (T-581).
- Checkpoints trained before `66c6f3b` face a different Princess. The box runs `f75a1c2`, without the P4 rules and the bridge port; deploy between queues only.

## In flight and held branches

- `recollect-p6` merged 2026-12-16: 21 Downtown starts on the default strip are left out (was 12), where Java's Princess parks in two thirds of at least 3 games. Nine more Java games settle three corner starts (T-750).
- `recollect-p3` merged 2026-12-16 (12 of 13 sets from the new Java, tests and data only). Its residues merged too: T-703 and T-705 closed (one sim rule: the fall of a failed skid on a bridge deck), T-702 open, next a Java probe once the parity collection ends. `test-gaps-1` (`aab569b`, in review): crit slots and to-hit checked against stored Java, TMM at 18+ hexes fixed. `t098-self-consistency` in progress. T-720 merged (diagnosis): four Downtown move-list errors, mostly the Locust on roofs; the fix T-741 + T-740 is in progress on `t741-step-search`.
- `recollect-parity`: 13,200 new-Java games for the parity reference, running since 2026-12-16 15:10 PST, about 7 h left at 16:50 (`runs/outcome_parity/javaref-6463b6e96d/progress.log`; resume with its `start.sh`). Then T-581.
- The 2026-12-16 reboot wiped `/tmp`: older worktrees are gone (git lists them as prunable), and D-009's `dispatch.sh` with them.

## Retrain recipe, decided 2026-12-16

- `ent_coef_end: 0.005`; known reply zero fill if D-028 agrees; one-sided LOS / cover (T-023); depth-1 water leg cover input (T-683).

## Waiting on the user

Training questions are not listed here: one that could matter is run as an A/B on a few matchups, the rest keep today's behaviour (user, 2026-12-16). Closed that way: kill-step melee charge, `target_kl`, static weapon damage ([entry](experiments/2026-12-16-expected-weapon-damage.md)), 6M budget; to A/B: no-contact cost (D-030), enemy falls (D-027).

7. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
15. T-012, a kill in the movement phase: the sim ends the game at once, Java plays the round out and can end in a draw. 5,027 of 25,000 scripted gate games end there (half pushed off the board); how many outcomes would change is not known. Recommend: follow Java, with the pre-retrain batch.
13. `auto_wake_pilot` against the new Java (T-361): Java offers a prone knocked-out RL unit a conscious pilot's moves (a get-up that cannot succeed: +1 heat, fall, pilot hit), the sim offers the stay; 53 of 2,122 random-policy decisions. Recommend: auto-wake off by default.
10. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
