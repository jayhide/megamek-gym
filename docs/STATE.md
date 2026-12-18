# Current state

The handoff note: read this first. It says where things stand **now** and is overwritten, never appended to (keep it under ~40 lines; history is in git). To-dos are in [TODO.md](TODO.md), experiment directions in [experiments/DIRECTIONS.md](experiments/DIRECTIONS.md), past user decisions in [DECISIONS.md](DECISIONS.md).

Last updated: 2026-12-17.

## Box

- Running the D-030 confirmation since 2026-12-17 17:27 UTC on `1b7f6a9` (compiled pathfinder `01c7b9d41b523feb`, reference games IDENTICAL in the image): `99zg-hiding-confirm-nc-grace.yaml`, `runs/queue__20261217_172747`, 24 runs at 3M + 48 evals, about 17-20 h (Fri 2026-12-18 about 02:30-05:30 PST). The 1M screen (32 runs, `b08f455`) chose the constant charge `nc`; `grace` missed by one game and runs as a declared secondary arm. Reading: the [entry](experiments/2026-12-17-hiding-screen.md) "Confirmation file"; the screen is closed and merged. Also report `cap_class` S-fight / S-idle for UrbanMech and Hunchback (entry, "UrbanMech in-sight draws"); readings at `1b7f6a9`.
- **RAID whole** since 2026-12-17 04:41 UTC (the failed `nvme0n1` was replaced; `nvme1n1` SMART is clean). `runs/BOX_ALERT.txt` on the box is stale and can be deleted by the user.

## Prepared, not dispatched

- D-010 / D-011 (missing unit state as observation planes), merged 2026-12-17 (reviewed): `99zh-unit-state.yaml`, 32 runs at 1M, about 63 lane-h, 8 h wall; next box file after the confirmation. If `nc` or `grace` joins the recipe, first run `tools/analysis/unit_state_configs.py --no-contact nc|grace` and commit; needs a deploy. [entry](experiments/2026-12-17-unit-state-block.md)
- Otherwise nothing. D-028 (known reply, new Princess) closed 2026-12-17: holds-smaller, mean +2.5 wins at 1.31x box time, no cell hurts or gains. The split discount ([design](split-discount-design.md)) is a fallback to D-030: on stored games it pushes about 40 % as hard as the 0.1 charge.
- D-009 (powered firing search) is paused at a partial reading: the workstation ran out of memory (27 GB) and Claude Code stopped its jobs and the box watcher. Hunchback resolved (search − base −2.4 ± 0.9), Jenner 60 of 200 games. Resume only on the user's word; its dispatch script was lost in the 2026-12-16 reboot and must be rebuilt; [entry](experiments/2026-12-15-powered-firing-search.md).

## Programme (user, 2026-12-15)

- All effort on upstream MegaMek until the sim matches the new Java (megamek `main` = `6463b6e96d`: upstream `1ead294a6b` + bridge; nothing pushed). Done: cut-over, rules ports, Princess port batch ([integration](experiments/2026-12-16-upstream-port-integration.md)), stored sets P1, P2, P4, bridge port. Left, in order: passive starts (T-400), corpora / skid / water sets and the last old-rule switches (T-208 / T-350), parity reference and accepted table (T-581), then one retrain (timing is the user's).
- Agents: at most one Fable agent at a time, or up to four when all are Opus; complex work is split into Opus-sized pieces with the validating tests written first (user, 2026-12-15).

## State of master

- `integ-1217a` merged 2026-12-16 (bridge runs, collapse mass T-338, Princess's building hazard): unit suite 4,399 passed, validation 361 passed, parity gate 12 groups, all against old-Java cells. After the 2026-12-17 merges (`parity-nowake`, Downtown lists `t760`, prone arm fire `t934`, observation cover `t023`, roof stand-up `t950`, fire gate / Princess's line `t079`, validator audits, `t083-closeout`): unit suite 4,910 passed on `b2672a52`, both game-hash references at sim `9413558e`. Trained checkpoints win as often in Java as in the sim (T-083 closed). `t887-java-games` merged: parity reference 67 cells / 17,200 Java games with the six Desert Mountain 2 mirrors (unflagged); accepted table re-recorded on it, one known gap (dual Locust BF2, T-1001; dual UrbanMech Woodland: cause found, docs/experiments/2026-12-17-dual-rl-path-term.md). To run before the retrain: validation, integration and stochastic suites on master.
- Checkpoints trained before `66c6f3b` face a different Princess. The box runs `ff46b4e`; deploy between queues only.

## In flight and held branches

- `recollect-p6` merged 2026-12-16: 21 Downtown starts on the default strip are left out (was 12), where Java's Princess parks in two thirds of at least 3 games. Nine more Java games settle three corner starts (T-750).
- `recollect-p3` merged 2026-12-16 (12 of 13 sets from the new Java, tests and data only). Its residues merged too: T-703 and T-705 closed (one sim rule: the fall of a failed skid on a bridge deck), T-702 open, next a Java probe once the parity collection ends. `test-gaps-1` merged: crit slots and to-hit checked against stored Java, TMM at 18+ hexes fixed. `t098-self-consistency` merged; `t780-reply-damage` merged (reply planes price the whole rack), on the box since D-030. `parity-nowake` merged 2026-12-17 (reviewed; holds `recollect-parity` and `t361-auto-wake-off`): the gate now reads 13,200 games of megamek `6463b6e96d` without auto-wake, 0 of 33 groups flagged, accepted table recorded; `auto_wake_pilot` is off by default. T-720 merged (diagnosis): four Downtown move-list errors, mostly the Locust on roofs; the fix (`t741-step-search`) merged 2026-12-17, on the box: exact on 542 live probes; Downtown checkpoints see different legal moves; its speed cost was won back by the compiled step search (`t772-compiled-search`, merged 2026-12-17; Downtown +24 % Locust, +15 % Trebuchet over the Python form; needs the pathfinder rebuilt). `t012-round-end` merged 2026-12-17, on the box: a round with a movement-phase kill is played out to END. `t880-deploy-facings` merged too (start facings and the deployment roll as Java; every seeded game changes; Hunchback Downtown LOSS 65.8 -> 55.1, Java 52-53). `behaviour_diff.py` merged: run it on every sim-rule branch before review. T-083 pilot merged: a D-028 Trebuchet Desert checkpoint wins 82.0 % of 100 games in Java, 83.8 % of 1,000 in the sim; the full measurement (~1,700 Java games a cell, six open-board cells) can run now. Waiting for JVMs (the collection holds them): T-750, T-084, T-702, T-771.
- The 2026-12-16 reboot wiped `/tmp`: older worktrees are gone (git lists them as prunable), and D-009's `dispatch.sh` with them.

## Retrain recipe, decided 2026-12-16

- `ent_coef_end: 0.005`; known reply zero fill (D-028 agrees only in part, T-260: back to the user with the D-030 result; lean keep); one-sided LOS / cover (T-023); depth-1 water leg cover input (T-683).

## Waiting on the user

Training questions are not listed here: one that could matter is run as an A/B on a few matchups, the rest keep today's behaviour (user, 2026-12-16). Closed that way: kill-step melee charge, `target_kl`, static weapon damage ([entry](experiments/2026-12-16-expected-weapon-damage.md)), 6M budget; to A/B: no-contact cost (D-030), enemy falls (D-027).

7. The decisions listed with their evidence under "Needs a user decision" in [TODO.md](TODO.md) (T-141 to T-149): RL expected-melee reward term, sprint selection in the action, a prone unit's choice to stay down, RL physical attacks in the Java bridge, and others. Also the firing-plan format.
10. Leftover worktrees / branches (`integ/usertry`, `roof-exposure`, `outcome-parity-measure`, `salvage/*`) and stray `runs/calibrate*` dirs: none deleted.
