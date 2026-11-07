# Remote Compute for Experiments

Investigation (2026-10-23) into renting servers to run more experiments at once. Summary: the training workload is CPU-bound in the Python sim and the GPU does ~4% of the work, so the right rental is a many-core **CPU** box, not a GPU instance. Everything (sim rollouts *and* the PPO update) runs on the rented machine; only checkpoints and TensorBoard logs come back. The environment is packaged with Docker (see below), the box runs continuously, and Claude dispatches and monitors the jobs (see "Operating model"). Individual runs will not get faster on rented hardware — cloud cores are slower per thread than the local 9800X3D — the gain is 3–4× more concurrent runs.

## Measured workload profile

From the Preta objective queue (`runs/queue__20261020_234423`, 12 runs, `--parallel 2`) and a CPU-only `tune_envs.py` calibration on the idle machine (`runs/calibration/calibration_20261023_101127.json`):

| Measurement | Value |
|---|---|
| Local machine | Ryzen 7 9800X3D (8c/16t), 27 GB RAM, RTX 5070 Ti |
| Per lane at 38 envs, 2 lanes running | ~460 SPS → ~1.8 h per 3M-step run |
| Per update: rollout vs train (GPU) | 10 s vs 0.4 s |
| Train step on CPU (GPU hidden) | 0.9 s (≈5% of the update) |
| Solo lane, CPU-only | 685 SPS, 9.2 threads busy, 13.4 GB RSS |
| Threads busy per lane with 2 lanes | ~5.8 each; system at 73% of 8 physical cores |
| Local capacity if the queue ran 24/7 | ~26 runs/day |
| Princess-reply runs (`princess_reply_channels: true`) | 3–5 h each (env step ~5× slower), same scaling |

**Sizing rule:** one lane ≈ 8–10 fast threads + ~14 GB RAM. Lanes per box = min(threads / 10, RAM / 14 GB).

**Per-thread speed:** PassMark single-thread — EPYC 9454P ≈ 72% of a Ryzen 9 7950X3D; the 9800X3D is ~7% above the 7950X3D. An AWS/GCP vCPU is one SMT thread of a Genoa core, so expect roughly half the per-thread speed of the local box. Expect 2–2.5 h per 3M run on rented hardware.

Why not split sim (remote) and training (local)? PPO serializes rollout and update, so a split adds a network round-trip per batch, keeps the local machine busy anyway, and requires a distributed-RL architecture — for a 5% saving on the update step. A GPU only becomes relevant if the network grows substantially (deeper CNN, transformer over hexes) or the sim gets cheap enough that rollouts stop dominating.

## What is required

Mostly plumbing; the sim needs no JVM and `train_queue.py` is already machine-agnostic.

1. **Provisioning**: Ubuntu, Python 3.10–3.12, Poetry, clone of `megamek-gym`. Install the CPU-only torch wheel (skips ~2.5 GB of CUDA libraries); the `torch>=2.0` pin allows it but needs an extra Poetry source or a post-install pip step. Packaged as a Docker image — see the Docker section below.
2. **Board data**: only Woodland is embedded in `megamek_gym/sim/board.py`. Desert Mountain 2, BattleForce 2, Downtown and Grasslands are read from `../megamek/megamek/data/boards/` (121 MB). rsync or sparse-checkout just that directory into the `megamek_dir` path the configs expect; the full 26 GB megamek checkout and Gradle are not needed. Validation/integration tests (JVM) stay local.
3. **One small code change**: on CPU `train_ppo.py` sets torch intra-op threads to `cpu_count // 2`. On a 96-thread box with 7 lanes that oversubscribes; cap it (~4) via config or env var. Everything else already works: `cuda: true` falls back to CPU, `run_records.git_info` returns `None` without a megamek git repo, `--parallel K` is the lane knob.
4. **Sync + monitoring**: configs and queue YAMLs via git; results back with rsync (a finished run is ~227 MB with 25 checkpoints — prune to `latest.pt` + events if bandwidth matters). TensorBoard over an SSH tunnel; queue in tmux or a systemd unit. A ~50-line wrapper (rsync up → launch queue → rsync down) covers it.
5. **Spot resilience** (AWS/GCP spot only): checkpoints land every 25 updates (~4 min of training) and `train_queue.py --resume` resumes from them; only a boot script that re-runs `--resume` is missing. Hetzner dedicated has no interruptions, so this work is avoided there.
6. **Eval / oracle**: `eval.py` is single-env sequential (~3–5 min per 1,000 episodes) — fine remotely as-is. `search_oracle.py --workers N` is embarrassingly parallel and benefits most from a high core count.

## Cost estimate

Prices excl. VAT, checked against the providers' own product pages on 2026-10-23. Hetzner raised dedicated prices on 2026-06-15; its matrix page still shows "from" prices for a limited tier (AX162-1-LTD €317.30, AX102 equivalent ~€159) that is offered only "as long as supply lasts" and was not orderable — the product pages show the standard tier, which is what the table uses. Hetzner dedicated servers now also bill hourly, but the one-time setup fee still applies. Per-run cost assumes 24/7 utilization; at a 50% duty cycle roughly double it.

| Option | Cores / RAM | Lanes | Price | Runs/day (24/7) | Cost per 3M run (24/7) |
|---|---|---|---|---|---|
| Local 9800X3D (reference) | 8c/16t, 27 GB | 2 | owned | ~26 | 0 |
| Hetzner AX102 (Ryzen 9 7950X3D) | 16c/32t, 128 GB | 4 | €259/mo or €0.415/h, + €129 setup | ~50 | ~€0.20 |
| Hetzner AX162 (EPYC 9454P) | 48c/96t, 128 GB | 7–8 | €614/mo or €0.984/h, + €304 setup | ~75 | ~€0.29 |
| OVHcloud SCALE-A4 (EPYC 9454) | 48c/96t, 128 GB | 7–8 | ~€650/mo (Aug 2026 price list) | ~75 | ~€0.30 |
| Hetzner CCX63 cloud (dedicated vCPU) | 48 vCPU, 192 GB | 5 | €854/mo or €1.37/h | ~50 | ~€0.60 |
| AWS c7a.16xlarge spot | 64 vCPU, 128 GB | 6 | ~$1.0–1.1/h (~$750/mo), no setup | ~60 | ~$0.40 |
| AWS c7a.16xlarge on-demand | 64 vCPU, 128 GB | 6 | $3.28/h ($2,400/mo) | ~60 | ~$1.30 |
| GCP c3d-standard-60 spot | 60 vCPU, 240 GB | 6 | ~$0.58/h (July 2026 snapshot), no setup | ~60 | ~$0.25 |

Per lane-hour the cheapest are the Hetzner AX102 (~€0.10), GCP c3d spot (~$0.10) and the AX162 (~€0.13); AWS spot is ~$0.18. The difference is commitment: the Hetzner setup fees (€129 / €304) make a short rental expensive, while spot is pay-as-you-go with interruptions. Break-even for Hetzner dedicated against spot is roughly a full month of 24/7 use, which is the planned operating model (see below); for bursty overnight-sweep usage spot would be cheaper (a 12-run sweep, ~5 h on 6 lanes, is about $5 on AWS spot or ~$3 on GCP spot).

### What a Hetzner AX162 is

A bare-metal dedicated server rented month-to-month from Hetzner (datacenters in Germany/Finland): a whole physical machine, not a VM. One AMD EPYC 9454P (48 cores / 96 threads, 2.75–3.8 GHz), 128 GB ECC DDR5 (up to 512 GB), 2× 1.92 TB NVMe, 1 Gbit unmetered. €614/month (or €0.984/h) plus a €304 one-time setup fee at the standard tier. Root SSH on a blank Ubuntu/Debian; nothing is managed (no snapshots, no autoscaling) — results must rsync home regularly. The AX102 is the smaller sibling: a desktop Ryzen 9 7950X3D (16c/32t), 128 GB, €259/mo + €129 setup — four lanes instead of eight, each run slightly faster than on the EPYC.

## Docker (decided 2026-10-23)

Package the remote environment as a Docker image. For a single dedicated box this is a mild win rather than a necessity; it pays for itself at the second machine, the first spot instance, or the first time a run has to be reproduced months later.

**Learning goal:** this is also the user's first hands-on use of Docker. The setup is done *with* the user, not for them — Claude explains each piece (Dockerfile layers, images vs containers, volumes/bind mounts, compose, entrypoints) and the user writes and runs the commands and files, with Claude reviewing. This overrides the usual "Claude writes all plumbing" convention for the Docker work specifically.

Design:

- **Image**: `python:3.10-slim` + Poetry + the CPU-only torch wheel + the project's lockfile. Dependencies only — the repo is bind-mounted so `git pull` on the host suffices and no rebuild is needed per code change. Tag images with the git commit for provenance (run records already capture both repos' commits).
- **Mounts**: the repo checkout, `../megamek/megamek/data/boards` (121 MB, at the path `megamek_dir` expects) and `runs/` as bind mounts on the host, so checkpoints survive the container and rsync-home finds them.
- **Running**: one long-lived container (`docker compose up -d`, restart policy `unless-stopped`) whose entrypoint is the inbox queue daemon from the operating-model section, resuming any interrupted queue state on start. Jobs are added by dropping queue YAMLs into the bind-mounted inbox, not by starting containers.
- **Checks on first run**: no CPU quota on the container; confirm `AsyncVectorEnv` forked workers behave (it uses pipes, so the default 64 MB `/dev/shm` is probably fine, but verify); thread cap from work item 3 is set inside the container.
- **Validate locally first**: Docker is already installed on the workstation. Build the image here and run the sim unit tests and a short `tune_envs.py` calibration inside it before it touches a rented server.

## Operating model (decided 2026-10-23): continuous utilization, Claude-dispatched

The rented box is not the workstation, so the pattern changes from bursty overnight sweeps to keeping it as busy as possible. Claude dispatches training/eval/oracle jobs to it and monitors them; the user decides *what* experiments to run (hypothesis, arms, seeds, in the usual `docs/experiments/` entry), Claude handles launching, watching, pulling results and reporting. The local "set up but don't launch" rule still applies to the workstation; it does not apply to the rented box.

At 24/7 utilization the per-lane-hour comparison decides, and setup fees amortize:

| Option | Lanes | Per 3M run | Runs/day | Monthly (excl. VAT) | Per lane-hour |
|---|---|---|---|---|---|
| 1× Hetzner AX102 | 4 | ~1.9 h | ~50 | €259 (+€129 once) | ~€0.09 |
| 2× Hetzner AX102 | 8 | ~1.9 h | ~100 | €518 (+€258 once) | ~€0.09 |
| 1× Hetzner AX162 | 7–8 | ~2.3 h | ~75 | €614 (+€304 once) | ~€0.11 |
| GCP c3d-standard-60 spot | 6 | ~2.4 h | ~60 | ~$425 if never interrupted | ~$0.10 |
| AWS c7a.16xlarge spot | 6 | ~2.4 h | ~60 | ~$750 | ~$0.17 |

**Recommendation: one Hetzner AX102 to start** (€259/mo, 4 lanes, roughly 2× the workstation's capacity on its own and 3× once the workstation stops being used for sweeps). Its 7950X3D cores are ~93% of the 9800X3D per thread, so runs finish in ~1.9 h instead of ~2.3 h on the EPYC. Scale by adding a second AX102 rather than moving to an AX162: two AX102s give more lanes, faster runs and a lower bill (€518 vs €614), and the queue runner simply runs one queue per box. Spot is only competitive if it is never interrupted and prices stay at the July snapshot; at 24/7 it is no cheaper than Hetzner and adds operational work. Hetzner dedicated bills hourly, so a box can be returned without a notice period if it stops being useful.

### What Claude-dispatched operation requires

Beyond the Docker image and the sync wrapper above:

1. **SSH from the workstation to the box** (key in `~/.ssh`, host alias in `~/.ssh/config`) so Claude can run `ssh box '…'` from the Bash tool. Everything below is driven through that.
2. **A server-side job queue that never drains**: `train_queue.py` runs one YAML and exits. Add an inbox mode (or a thin daemon around it) that watches a `queue_inbox/` directory, runs each queue file with K lanes, moves it to `queue_done/`, and keeps going — so Claude can append jobs without restarting anything. Needs: priority ordering, cancel, and eval/oracle job types (`eval.py --deterministic` at ≥1,000 seeded episodes per checkpoint and `search_oracle.py --workers` are currently launched by hand).
3. **Lane sizing**: `--parallel 4` on an AX102 (16c/32t, 128 GB; 4 × 14 GB RSS). Thread cap from work item 3 is required here, otherwise each lane's main process sets 16 torch threads.
4. **Results flow back**: a periodic `rsync` of `runs/` (`run.json`, `evals/`, TensorBoard events, `checkpoints/latest.pt`) to the workstation, so `experiments.py`, `tb_summary.py` and the experiment log work unchanged on the local copy. **Checkpoint pruning is mandatory**: a run is ~227 MB with 25 periodic checkpoints and 100 runs/day would be 22 GB/day; keep `latest.pt` plus a handful of milestones on the box and sync only `latest.pt`.
5. **Monitoring**: the queue's 30 s per-lane heartbeat lines (`[update N/M | % | ETA] SPS=X`) in `runs/queue__*/logs/`, `sys/` telemetry in TensorBoard (RAM is the binding constraint at 4 lanes), `experiments.py list` on the synced records, and a `--fix-status` pass to mark lanes whose process died. Claude polls these over SSH on a schedule (the `/loop` skill or a scheduled routine) and reports: finished runs with greedy eval numbers, crashed runs with the traceback tail from `run.json`, idle lanes.
6. **Keeping it full**: the experiment backlog (`docs/experiments/BACKLOG.md`) becomes the source of queued work. When lanes go idle, Claude proposes the next arms from the backlog and queues them once the user approves the experiment entry — approval is per experiment, not per launch.
7. **Git discipline**: the box runs whatever commit is checked out. Record it (run records already do) and pull on the box only between queue files, never under a running lane.

## Implementation steps

In order; each step is testable on the workstation before the box exists, and nothing is rented until step 5.

1. **Docker image, locally** — **done 2026-10-24**, see "Docker usage" below. (guided walkthrough — the user writes it, Claude explains and reviews). Dockerfile from `python:3.10-slim` with Poetry and the CPU-only torch wheel; compose file with bind mounts for the repo, `../megamek/megamek/data/boards` and `runs/`. Done when the sim unit tests pass inside the container and a short `tune_envs.py` calibration inside it reports SPS comparable to the 685 SPS CPU-only baseline.
2. **Thread cap** — **done 2026-10-24** (`MEGAMEK_TORCH_THREADS`, derived per lane by `train_queue.py` from `--parallel`; `megamek_gym/resources.py`). Measured in the container, two concurrent 38-env lanes on the 16-thread workstation: **463/501 SPS per lane at 4 threads vs 360/368 at the old default of 8** (~+30%), so the cap matters on the workstation too, not only on the box. Original item: a config/env-var cap on the main process's torch intra-op threads for CPU training (work item 3). Unit test + a two-lane local calibration to confirm no regression.
3. **Inbox queue daemon** — **done 2026-10-24**: `train_queue.py --inbox` (filename order = priority; delete a file to cancel; `experiments.py stop` aborts in flight); resume of queues left in `active/` after a daemon/host restart added 2026-11-07 (security review A5), `kind: eval` / `kind: oracle` queue entries (`docs/training.md` "Job kinds"). Original item: `train_queue.py` inbox mode (or a wrapper) that watches `queue_inbox/`, runs each queue YAML with `--parallel K`, moves it to `queue_done/`, resumes interrupted state on start; eval and oracle job types; cancel. Becomes the container entrypoint. Tested locally with a two-run queue of tiny configs.
4. **Checkpoint pruning + sync-back** — **done 2026-10-24**: `MEGAMEK_KEEP_CHECKPOINTS` (set to 5 in `compose.yaml`; `megamek_gym/checkpoints.py`) and `sync_runs.py pull box:megamek-gym/runs` (`docs/training.md` "Run Directory Structure"). Original item: keep `latest.pt` plus milestones on the box; `rsync` script pulling `run.json`, `evals/`, events and `latest.pt` into the workstation's `runs/`. Confirm `experiments.py` and `tb_summary.py` read the synced copy unchanged.
5. **Rent one Hetzner AX102**, install Docker, add the SSH alias, start the container with `restart: unless-stopped`, bind-mount the inbox. Smoke test: one short queue end to end — drop YAML, watch heartbeat over SSH, sync results home. **In progress 2026-11-07**: box rented and hardened, SSH aliases, repo, boards and `.env` in place, independent security review done and its findings applied (see "The box" below); Docker install, image build, `up -d` and the smoke job are next (user's walkthrough).
6. **First real queue** at `--parallel 4`; watch `sys/` RAM telemetry for the first hour to confirm the 4-lane sizing (~14 GB per lane of 128 GB).
7. **Monitoring routine**: scheduled polling over SSH (heartbeats, `experiments.py list --fix-status`, telemetry warnings) with a reporting format for finished / crashed / idle. Then move the experiment backlog onto the box and keep the inbox non-empty.
8. **Scale** by adding a second AX102 when the inbox is consistently backed up; one daemon per box.

To make *single* runs faster the lever is code, not hardware: with lockstep `AsyncVectorEnv`, 38 env processes idle during every policy forward, which is why a lane keeps only ~9 threads busy. An async batching loop in the style of EnvPool / Sample Factory would raise per-lane SPS on any machine.

## The box (as of 2026-11-07)

One Hetzner AX102 (Ryzen 9 7950X3D, 16c/32t, 125 GB RAM, 2× NVMe in RAID1, Ubuntu 24.04) is rented and hardened. Its address, hostname, account names, key filenames and its defensive configuration live only in the gitignored `docs/private/box.md` and the workstation's `~/.ssh/config`; this section covers only what the tooling and the operating model depend on.

Two SSH aliases on the workstation, both using a key dedicated to the box (not the GitHub key):

| Alias | Role | Purpose |
|---|---|---|
| `box` | working user (the uid the container runs as) | everything routine: the repo, the inbox, `docker compose`, `git push box master`, rsync source. No sudo. |
| `box-admin` | admin user | system changes only, passwordless sudo. |

### Hardening

Done per Hetzner's "Securing the server" checklist plus an independent security review on 2026-11-07; the configuration itself is recorded only in `docs/private/box.md`. Three things the tooling depends on:

- Unattended security upgrades are on and never reboot on their own (see "Reboots" below).
- RAID events from the box arrive as `runs/BOX_ALERT.txt`; `sync_runs.py` pulls that file and `experiments.py status` prints it.
- Run records store the box hostname; set `BOX_HOSTNAME` in `.env` so the container reports the same.

### Layout under the working user's home

| Path | Contents |
|---|---|
| `megamek-gym/` | git clone of the repo (`master`), `.env` = `UID`, `GID`, `LANES=4`, `BOX_HOSTNAME`; `runs/queue_inbox/` created |
| `megamek/megamek/data/boards/` | rsync of the workstation's `../megamek/megamek/data/boards` (121 MB), so `megamek_dir: ../megamek` in configs resolves unchanged |

### Deploying code

GitHub `origin/master` was far behind the workstation when the box was set up, so the workstation pushes straight to the box: the local repo has a git remote `box` (`box:megamek-gym`) and `git push box master` updates the box's checkout in place. The box refuses the push while `runs/queue_inbox/active/` is non-empty (operating-model item 7: never deploy under a running lane), so drain first with `experiments.py stop <queue> --drain`. `ssh box 'cd megamek-gym && git pull'` is the alternative once GitHub is current.

### Container security posture (compose.yaml)

The container is a packaging tool, not a sandbox: it runs as the host user that also owns the repo and talks to Docker. What limits a misbehaving or compromised lane:

- `network_mode: none` — the sim backend opens no sockets and dependencies are baked, so the running container has no network at all.
- Code mounted read-only (`.:/app:ro`, including `.git/`); only `runs/` is writable. `PYTHONDONTWRITEBYTECODE=1` keeps `__pycache__` out of the read-only tree.
- `mem_limit` (default 110 GB of 125, override `MEM_LIMIT` in `.env`), `pids_limit: 8192`, `oom_score_adj: 500` — seatbelts so a runaway `num_envs` kills a lane rather than the host. No CPU quota by design.
- Base image pinned by digest in the `Dockerfile`; `MEGAMEK_IMAGE` is recorded in each `run.json` (`image`).
- Inbox YAML is parsed with `yaml.safe_load` and subprocesses take argv lists; writing to the inbox already requires the working-user login, so a queue file grants no new privilege.
- Checkpoints pulled from the box are loaded on the workstation with `weights_only=True` everywhere (`megamek_gym/checkpoints.py`), so a `.pt` from the box is data, not code.

### Results flow home automatically

A systemd **user** timer on the workstation (`~/.config/systemd/user/megamek-sync.timer`, every 30 min while WSL is up, `Persistent=true`) runs `sync_runs.py pull box:megamek-gym/runs`. `sync_runs.py` never deletes locally. The workstation copy is the backup of `runs/`: RAID1 is not a backup and Hetzner has no snapshots, so periodic `step_*.pt` milestones only exist on the box (`--all-checkpoints` pulls them for a finished run that matters).

### Reboots

Unattended upgrades never reboot. When `/var/run/reboot-required` appears (the polling routine should check it): `experiments.py stop <queue> --drain`, wait for the lanes, `ssh box-admin sudo reboot`; the container comes back via `restart: unless-stopped` and the inbox daemon resumes any queue left in `active/` (see step 3).

### Remaining for step 5

Docker walkthrough, user-driven, run as `box-admin` for the install (the working user has no sudo): install Docker Engine + buildx + compose plugins from Docker's apt repo, add the working user to the `docker` group, then as `box`: `docker compose build`, unit tests in the container, `docker compose up -d`, submit `configs/docker_smoke.yaml` to the inbox, confirm the smoke run's `run.json` arrives on the workstation via the timer. First-run checks: the firewall is still active after dockerd adds its iptables chains; no new listening sockets; `docker compose run --rm queue python -c "import urllib.request;urllib.request.urlopen('https://pypi.org',timeout=5)"` fails (no network).

## Docker usage

Files: `Dockerfile` (python:3.10-slim + git + Poetry, dependencies installed from the lockfile via `poetry export` with torch swapped for the CPU-only wheel, editable install of `megamek_gym` for its entry points), `.dockerignore`, `compose.yaml` (one service, `queue`), and a machine-specific, gitignored `.env`.

Design points (each was a failure first):

- **Code is bind-mounted, dependencies are baked.** `compose.yaml` mounts the repo at `/app` over the copy the build made, and the editable install points at `/app`, so `git pull` on the host is a deploy; rebuild only when `poetry.lock` changes. Boards mount read-only at `/megamek/megamek/data/boards` so the configs' `megamek_dir: ../megamek` resolves unchanged.
- **Run as the host user, not root.** `user: "${UID}:${GID}"` from `.env`. Otherwise everything written to `runs/` is root-owned and git refuses the checkout ("dubious ownership"), which silently drops the commit hash from run records.
- **The uid has no passwd entry**, so the environment supplies what libraries would otherwise look up: `HOME=/tmp`, `USER`/`LOGNAME` (torch's inductor cache calls `getpass.getuser()` and crashes without them), `PYTHONUNBUFFERED=1` so `docker compose logs` is live.
- **Inside the container there is no `poetry run`**: dependencies are in the system Python, so commands are `python train_ppo.py ...`.

```bash
echo "UID=$(id -u)" > .env; echo "GID=$(id -g)" >> .env   # once per machine
docker compose build                                       # after lockfile changes
docker compose run --rm queue pytest -q --megamek-dir ../megamek   # unit tests in the container
docker compose run --rm queue python tune_envs.py --config <cfg> --env-counts 38 --updates 3 --warmup 1 --num-steps 64 --cuda False
docker compose up -d        # start the inbox daemon (restart: unless-stopped); LANES in .env sets --parallel
cp configs/docker_smoke.yaml runs/queue_inbox/   # submit a job
docker compose logs -f      # daemon output; experiments.py status works on the host unchanged
docker compose down         # stop and remove the container
poetry run python sync_runs.py pull box:megamek-gym/runs   # from the workstation: pull results (sync_runs.py --help)
```

`compose.yaml` also sets `MEGAMEK_KEEP_CHECKPOINTS=5`, so a run on the box keeps `latest.pt` plus ~5 milestone checkpoints (~55 MB) instead of 25 (~225 MB); `sync_runs.py` pulls only `latest.pt` by default.

Measured 2026-10-24 inside the container (same calibration as the CPU-only host baseline): 649 SPS vs 685 on the host, **peak RSS 7.3 GB per lane vs 13.4 GB** — the CPU-only torch build does not map the CUDA libraries. On a 128 GB box RAM therefore stops being the binding constraint; threads decide the lane count.

## Sources

- [Hetzner AX matrix](https://www.hetzner.com/dedicated-rootserver/matrix-ax/)
- [Hetzner AX162 product page](https://www.hetzner.com/dedicated-rootserver/ax162/), [AX102 product page](https://www.hetzner.com/dedicated-rootserver/ax102/)
- [Hetzner price adjustment 15 June 2026 (standard vs limited tier)](https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/)
- [Hetzner CCX plans](https://www.hetzner.com/cloud/general-purpose/)
- [OVHcloud dedicated server price change H2 2026](https://blog.ovhcloud.com/en/posts/dedicated-servers-pricing-update-h2-2026/)
- [Hetzner 2026 price increases](https://webhosting.today/2026/06/18/hetzners-price-increases-reached-209-the-30-headline-applied-to-a-different-tier/)
- [c7a.16xlarge pricing (Vantage)](https://instances.vantage.sh/aws/ec2/c7a.16xlarge), [(Holori)](https://calculator.holori.com/aws/ec2/c7a.16xlarge)
- [c3d-standard-60 pricing](https://calculator.holori.com/gcp/vm/c3d-standard-60/us-central1)
- [EPYC 9454P vs 7950X3D single-thread](https://www.cpubenchmark.net/compare/5596vs5234/AMD-EPYC-9454P-vs-AMD-Ryzen-9-7950X3D)
- [9800X3D single-thread score](https://tomshardware.com/tech-industry/semiconductors/first-oass-mark-listing-shows-ryzen-7-9850x3d-edging-past-9800x3d)
