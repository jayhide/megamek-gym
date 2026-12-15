# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-14.

## Box

- Running `99zb-known-reply-breadth.yaml` (`runs/queue__20261215_023544`, 20 runs + 40 evals, ~14 h, dispatched 2026-12-15 02:35 UTC; [entry](experiments/2026-12-09-known-reply-breadth.md)) on master `ea68310`. Close-out per the entry when the inbox line `-> done/` arrives. Never deploy `retrain-batch` content under it.
- **RAID degraded since 2026-12-13:** `nvme0n1` no longer answers its controller (`smartctl` identify fails); `md1` / `md2` run on `nvme1n1` alone. Needs a Hetzner disk replacement (downtime, covers the pending reboot), then partition copy, re-add and bootloader. The user chose to train meanwhile (2026-12-14); the swap interrupts the queue, which the daemon resumes from `active/`. `runs/BOX_ALERT.txt` stays until the mirror is whole.

## Prepared, not dispatched

- Nothing yet. User, 2026-12-14: no full scoreboard retrain; the next box file is a focused one-area experiment. D-004 (2026-12-14) removed the grace period's premise (the Trebuchet tax is not in the approach), so D-013 is not built. The D-006 screen picked no cell for 6M (every cell with a draw share of 20 % or more already has a 6M run). The one candidate that needs no code in the locked files: D-008 oracle column (if the breadth result is positive). Anything needing a config key waits for the learned-melee worktree to be committed.

## Held branches

- `retrain-batch` (head `2a873f1`; not on master, not on the box): every change to the training reward or seeded games, to land with the next full scoreboard retrain together with `obs_los_rule: true`. Reviewed, gates green on the branch. To land: merge master into it, re-run the gates, merge, deploy once, eval-only pass, retrain. It carries its own backlog rows, to be folded into TODO.md when it lands.
- `t001-arm-armor` (`e6771aa`, off `retrain-batch`; worktree in the session scratchpad): T-001, arm of a destroyed side torso reads as blown off. Changes 157 of 320 gate games; hash references not re-recorded. Reviewed 2026-12-14: rule matches Java, merge after the hash references are re-recorded. T-201 (destroyed torso / blown-off head armor, comparator mask removed) is on the same branch as `060da98` (305 gate games change, parity gate: no group moved), in review; then, one re-record on the integrated tree, merge into `retrain-batch`, delete T-001 / T-201 from TODO.md.
- Worktree `megamek-gym-learned-melee` (the user's uncommitted learned-melee work) overlaps `retrain-batch` in `sim/game_combat.py`. Agents stay out of `game_combat.py`, `sim/env.py`, `config.py` and `agent.py` until it is committed.

## Waiting on the user

1. Known reply (zero fill) as the default candidate (after the breadth result).
2. No-contact cost: the design note's 8 questions ([note](no-contact-cost-design.md); recommendations per question in the [entry](experiments/2026-12-09-no-contact-cost.md)). The Trebuchet tax at 0.1 re-reads as −3.5 W − L pooled [−5.7, −1.3], not −8.8 ([re-read](experiments/2026-12-14-treb-desert-nc-spread.md)).
3. Box disk replacement (Hetzner request for `nvme0n1`; check `nvme1n1` SMART first), with the reboot.
4. Expected-melee charge on a firing-phase kill (recommend: drop).
5. Terminal-reward fix timing (recommend: with the retrain).
6. `target_kl` reads the last minibatch (recommend: keep).
7. The 6M training budget.
8. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
9. Roadmap after melee; Downtown retrain timing.
10. Depth-1 water leg cover in `obs_los_rule`; Jenner `cool` heat rule; `ExpectedDamageReward` static weapon damage.
11. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
