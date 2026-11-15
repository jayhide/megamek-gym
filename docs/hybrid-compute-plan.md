# Hybrid compute plan: the workstation as an opportunistic worker

Plan (2026-11-14, not implemented) for using the workstation's CPU while it is idle, on top of the box running 24/7. The box stays the owner of every queue; the workstation takes entries from the box's active queue when it is free and gives them back when it is not. If the workstation never shows up, nothing changes from today.

## Expected gain

The box is CPU-saturated at 8 lanes, so the comparison is aggregate steps per second, not lane count: `tune_lanes.py` on the box measured 1,113 SPS at 4 lanes and 1,258 at 8 on the same config (`runs/calibration/lanes_20261109_080934.json`). Doubling the lanes bought 13 %.

| | Cores | Aggregate SPS | Availability |
|---|---|---|---|
| Box (7950X3D) | 16c/32t | ~1,260 measured (reach-off config, 8 lanes) | 24/7 |
| Workstation (9800X3D) | 8c/16t | ~650–700 estimated: half the cores, ~7 % faster each | idle hours only |

So the workstation running flat out is worth about **half a box**, and at 12–16 idle hours a day roughly **+25–35 % throughput while an experiment has entries waiting**, before pause and restart losses. The workstation figure is an estimate from core counts; no local `tune_lanes.py` run exists on a current config, and that 15-minute calibration is the first thing to do (it also settles the lane count: lanes measured 7.4 GB RSS on the box, so three may fit in 28 GB).

It adds nothing when the box has free lanes, so it does not replace keeping the box's inbox fed.

## Design

### Unit of work

A **family**: one training entry plus its dependents (`evals:` / `after:` entries), because dependents need the parent's `checkpoints/latest.pt` on the same machine. Standalone `kind: eval` / `kind: oracle` entries on a `checkpoint:` are families of one and can be taken too when the checkpoint exists locally (`latest.pt` is synced).

### Claims

Every entry that starts anywhere is claimed first, by the same primitive on both sides:

- A claim is a directory `runs/queue__<ts>/claims/<index>/` on the box holding `owner.yaml` (host, time, pid). It is prepared under a temporary name and renamed into place, so it appears atomically and complete; the rename fails if the claim exists.
- The daemon claims an entry immediately before launching it. The worker claims over `ssh box`. Whoever renames first owns the entry; the loser moves on.
- The worker takes from the **tail** of the pending list (the daemon takes from the head), and only when unclaimed pending families outnumber the box's free lanes, so the two rarely contend.
- A claim on a training entry covers its dependents.

### Daemon side (`train_queue.py`)

- A claimed-elsewhere entry leaves `pending` and enters a new `external` set, recorded in `queue_state.yaml` with the owner host. The queue is not finished while `external` is non-empty.
- Each tick the daemon resolves external entries:
  - **`claims/<index>/result.yaml` present** → record the outcome (status, host, the workstation's run dir name, final stats) for the entry and each dependent, exactly as `record_result` does for a local lane.
  - **claim directory gone** (worker released it) → the family returns to `pending`.
  - **`claims/<index>/heartbeat` older than the lease (30 min)** → the daemon removes the claim and returns the family to `pending`. Covers a workstation that crashed, lost network or shut WSL down.
- `dependency_status` treats a dependent whose parent is external as external, instead of today's `fail: parent is not run by this queue`.
- `--resume` and the inbox daemon's restart path rebuild `external` from the claims directory.

### Worker side (new `local_worker.py`)

One long-lived process, started by a systemd user unit next to `megamek-sync.timer`.

1. **Gate.** Do nothing unless the workstation is available (below).
2. **Find work.** One ssh call reads the active queue's `queue.yaml`, `queue_state.yaml` and `claims/`. Skip entries whose config references a path that does not exist locally (for example a `predicted_reply_channels` checkpoint), and entries marked `local: false` in the queue file.
3. **Claim** a family, then start a heartbeat (touch `claims/<index>/heartbeat` every 5 min, running or paused). Before each heartbeat, confirm the claim is still ours; if the daemon took it back, kill the local run and mark its `run.json` aborted.
4. **Run it** as a one-family local queue through the existing `train_queue.py`, so lanes, logs, `run.json`, chained evals and `experiments.py status` work unchanged. The run's `run.json` gains `claimed_from: {queue_dir, index}` so close-out tooling can tie it to the box's experiment.
5. **Report.** On completion write `result.yaml` into the claim (temporary name, then rename). Run dirs stay on the workstation: local `runs/` is already the aggregate copy, and `sync_runs.py` never deletes or overwrites local-only directories.

### Code version

The worker never runs the working tree. It keeps a git worktree at a sibling path (so `../megamek` still resolves for board data), checked out at the commit the box reports as its `HEAD`, with `runs` symlinked to the main `runs/`. The commit must already exist in the local repo — the worker never fetches code from the box — otherwise it takes no work. In-progress edits and uncommitted configs therefore never leak into a run, and both machines run the same code.

Local lanes run with the GPU hidden (`CUDA_VISIBLE_DEVICES=""`), so arms of one experiment are trained on the same device type. The cost is ~0.5 s per update (`docs/remote-compute.md` workload profile) and it leaves the GPU free.

### Availability gate

Available means all of:

- no keyboard or mouse input for 15 min (`GetLastInputInfo` through `powershell.exe`; measured at 0.6 s per call from WSL);
- Windows does not report a full-screen or presentation state (`SHQueryUserNotificationState`), and GPU utilisation is under ~15 % (`nvidia-smi`) — controller-only gaming and video do not count as input;
- no hold file (`runs/.worker_hold`). `local_worker.py hold [--for 3h]` / `release` set and clear it; `--force-on` ignores idleness for a planned absence.

### Yielding

Polled every 5 s while lanes are running:

1. **Input seen → `SIGSTOP` the lanes.** CPU is released at once and nothing is lost.
2. **Idle again within 2 min → `SIGCONT`.** A bumped mouse costs nothing.
3. **Still in use after 2 min → stop the local queue**, which frees the ~14 GB per lane. `train_ppo.py` handles `SIGINT` / `SIGTERM` by shutting its envs down without saving, so up to one checkpoint interval (25 updates, ~4 min) is redone when `train_queue.py --resume` continues the run at the next idle window. The claim and its heartbeat stay alive meanwhile.
4. **Paused for more than 2 h, or the box has a free lane and nothing else pending → release the claim.** In the first version the box then redoes the family from scratch; the handoff below removes that waste.

## Implementation steps

1. **Checks before any code** (each can change the design):
   - the gate probes run correctly from a systemd user service, not only from an interactive shell;
   - WSL stays up with no terminal open (the sync timer has the same dependency), and whether `.wslconfig` needs a memory-reclaim setting so freed lane memory returns to Windows;
   - a script launched with cwd in the pinned worktree imports the worktree's `megamek_gym`, not the editable install of the main checkout;
   - a local `tune_lanes.py` run on a current config: aggregate SPS (the gain estimate above) and how many CPU-only lanes fit in 28 GB.
2. **Claims in `train_queue.py`**: claim-on-launch, `external` set, result / release / lease handling, dependents of external parents, resume. Unit tests in `tests/test_train_queue.py` with a second process playing the worker.
3. **Visibility**: `experiments.py status` and `box_status.py` show external entries with their owner; `box_watch.py` emits `claimed`, `released`, `lease expired` and external-finish lines; `sync_runs.py` pulls `claims/**`.
4. **`local_worker.py`**: gate, find / claim / run / report, yield ladder, hold commands, pinned worktree. The "remote" is an rsync-style location that may be a local directory, as in `tests/test_sync_runs.py`, so the whole loop is tested without ssh.
5. **End-to-end rehearsal on the workstation only**: a throwaway inbox daemon with one lane as the stand-in box and the worker stealing from it, using `configs/docker_smoke.yaml`-sized runs. Exercise: contended claim, pause and resume, release, lease expiry with the worker killed, daemon restart with external entries outstanding.
6. **Deploy**: `git push box master` with the box drained, restart the daemon, install `megamek-worker.service`. First real use on an experiment with more than eight training entries.
7. **Docs**: runbook section in `docs/remote-compute.md`, `docs/training.md`, `CLAUDE.md`.

Later, if the first version earns its keep:

- **Checkpoint handoff on release**: rsync the paused run dir to the box and release with a `resume_from`, so the box continues instead of restarting.
- **Save on signal in `train_ppo.py`**: write `latest.pt` at the next update boundary on `SIGTERM`, making step 3 of the yield ladder lossless.

## Risks

| Risk | Handling |
|---|---|
| Two machines run the same entry after a lease expiry | Worker checks ownership before every heartbeat and aborts its copy; the aborted `run.json` keeps it out of result tables. |
| The box queue waits on a workstation that is in use | Lease expiry (dead worker) and the 2 h / free-lane release rule (busy worker) bound the wait. |
| Entries from the box are executed on the workstation | A new trust direction: today everything pulled from the box is treated as data. Entries are re-validated with `_normalize_runs`, configs must exist in the pinned local worktree, and the code is local git objects only. Run `/security-review` on the worker before deploying. |
| Local-only run dirs have no second copy | The box is no longer a mirror of them. Accepted for now; an rsync push of finished families is the fix if it matters. |
| Training starts while a film is playing | Full-screen and GPU checks, plus the hold file. |

## What decides whether it stays

After two experiments, compare lane-hours contributed by the workstation with the box's. Under ~5 % of the total, or more than one manual intervention per experiment, means the mechanism costs more than it returns and should be removed.
