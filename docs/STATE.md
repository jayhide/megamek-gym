# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-14.

## Box

- Idle at master `753d2ef`. Last queue (`queue__20261209_155635`, no-contact cost) drained and closed out 2026-12-10.
- **RAID degraded since 2026-12-13:** `nvme0n1` no longer answers its controller (`smartctl` identify fails); `md1` / `md2` run on `nvme1n1` alone. Needs a Hetzner disk replacement (downtime, covers the pending reboot), then partition copy, re-add and bootloader. No queue is dispatched until the swap is done; `runs/BOX_ALERT.txt` stays until then.

## Prepared, not dispatched

- `configs/queue_known_reply_breadth_1209.yaml` → inbox name `99zb-known-reply-breadth.yaml` (20 runs + 40 evals, ~14 h; [entry](experiments/2026-12-09-known-reply-breadth.md)). Reuse checks repeated on master `fe65e50` (2026-12-14): game-hash gate IDENTICAL in both pathfinder forms, trainer bit-identical; kr1208 cells reusable. A deploy head with code past `fe65e50` needs them again. Never deploy `retrain-batch` content with it.

## Held branches

- `retrain-batch` (head `2a873f1`; not on master, not on the box): every change to the training reward or seeded games, to land with the next full scoreboard retrain together with `obs_los_rule: true`. Reviewed, gates green on the branch. To land: merge master into it, re-run the gates, merge, deploy once, eval-only pass, retrain. It carries its own backlog rows, to be folded into TODO.md when it lands.
- Worktree `megamek-gym-learned-melee` (the user's uncommitted learned-melee work) overlaps `retrain-batch` in `sim/game_combat.py`. Agents stay out of `game_combat.py`, `sim/env.py`, `config.py` and `agent.py` until it is committed.

## Waiting on the user

1. Known reply (zero fill) as the default candidate, and dispatch of the breadth file.
2. No-contact cost: the design note's 8 questions ([note](no-contact-cost-design.md); recommendations per question in the [entry](experiments/2026-12-09-no-contact-cost.md)).
3. Box disk replacement (Hetzner request for `nvme0n1`; check `nvme1n1` SMART first), with the reboot.
4. Expected-melee charge on a firing-phase kill (recommend: drop).
5. Terminal-reward fix timing (recommend: with the retrain).
6. `target_kl` reads the last minibatch (recommend: keep).
7. The 6M training budget.
8. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
9. Roadmap after melee; Downtown retrain timing.
10. Depth-1 water leg cover in `obs_los_rule`; Jenner `cool` heat rule; `ExpectedDamageReward` static weapon damage.
11. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
