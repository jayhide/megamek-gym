# Workstation resource plan: memory and process coordination between agents

Plan (2026-12-15) for keeping several Claude Code agents on one workstation from exhausting its memory, killing each other's processes and colliding on ports. **Status: phases 0 and 1 are implemented** (`megamek_gym/workstation.py`, `ws.py`, `megamek_gym/pytest_plugin.py`, `JavaProcess.start()`; how to use it: `docs/training.md` "Workstation jobs"; what differs from this plan: "As built" at the end). Phase 2 and the hook's installation are open. The text below is the plan as approved. Measurements were taken on the workstation on 2026-12-15 while two other agents were working; each figure says whether it was measured here or carried over.

## What happened

| # | Incident | Root cause |
|---|---|---|
| 1 | Out of memory; the box watcher and an hour-long search were killed | No machine-wide limit; the kill lands on whichever process the kernel or Claude Code picks, not on the cause |
| 2 | 32, then 48 JVMs from one `pytest -m validation` | `megamek_gym/pytest_plugin.py` sets `numprocesses = 0` but xdist stays on, so every xdist worker starts its own `--trace-workers` pool (fix on branch `t011-ammo-explosion`, not on master) |
| 3 | Unscoped `pkill -KILL -f "java -Drl"` | No way to say "my JVMs" |
| 4 | Ports held by a killed run broke a rerun; port ranges handed out by hand | No port registry; a leftover JVM still listens |
| 5 | Agents and the director cannot see current load; budgets in briefs are static | No shared view |

The kernel log shows it is worse than the list: **27 kernel OOM kills in 48 h, in three episodes** (`journalctl -k`): 2026-12-14 19:24 and 2026-12-15 04:35 with **88 JVMs holding 24.6 GB** (8 xdist workers × the default `--trace-workers 11`), and 10:23 today, while this note was being measured, with 48 JVMs (16.5 GB) plus xdist workers of 2–4.6 GB each. Victims included an unrelated long-lived Python service (pid 594, 1.4 GB in swap). Incident 2 is therefore the cause of every recorded exhaustion, not one of five.

## Measurements

**Machine** (measured): 28.7 GB RAM visible (`.wslconfig` holds only `memory=28GB`), 7 GB swap (the WSL default), `vm.swappiness` 60, 16 logical / 8 physical CPUs. During the 10:23 episode: MemAvailable 0.4 GB, swap 100 % full, load 45, memory pressure `full avg60` 5 %.

**Per process** (PSS unless noted; RSS is within a few MB for all of these, nothing is shared):

| Process | Memory | Source |
|---|---|---|
| JVM from `megamek_gym/java_process.py` (`-Xmx512m`, ~45 threads) | 0.26–0.47 GB live, mean 0.28–0.34 GB | measured on 24 running JVMs of another agent; kernel OOM dumps (48 and 88 JVMs) |
| Python process of a JVM validation session (holds all collected traces) | 4.4–5.9 GB RSS and still growing, + up to 1.2 GB swapped | measured on the 10:23 run's processes; `docs/TODO.md` T-129 says ~8 GB |
| Unit-suite xdist worker | 0.95–1.3 GB at 62 % of the suite; 1.35 GB per worker with the subprocesses it starts | measured: `-n 3`, 9 min, group peak 4.05 GB |
| `eval.py` (small test checkpoint, 1 torch thread) | 0.47 GB (0.66 GB RSS) | measured (suite subprocesses) |
| Trainer in the suite: main / env worker | 0.3 / 0.33 GB | measured (tiny test configs) |
| Real training lane (8 envs) | 7.3 GB peak RSS CPU-only torch, 13.4 GB with the CUDA build | carried over, `docs/remote-compute.md` |
| Sim rollout worker without torch (`outcome_parity.py gate`) | 0.03–0.05 GB | measured, 2 workers |

So: the unit suite at today's `-n auto` (8 workers: xdist counts physical cores) needs about 11 GB; one validation session with 4 JVMs about 8–10 GB; sim-only rollouts are nearly free; a rollout tool that loads a checkpoint costs about 0.5–0.7 GB per worker.

**Limits that exist now** (measured):
- None. Every agent shell sits in the root cgroup (`0::/`); no per-process or per-user memory limit; `systemd-oomd` is not running.
- cgroup v2 is mounted and the user systemd instance runs. `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0 <cmd>` **works from an agent shell**: a 600 MB allocation in a 200 MB scope was killed by the cgroup OOM killer and nothing outside the scope was touched. `memory.oom.group` is writable by the user, so the whole job dies together. `systemctl --user set-property --runtime <slice> MemoryMax=…` works, so a group of scopes can share one cap.
- **The cpu controller is not delegated** to the user instance (`memory pids` only): `CPUQuota=` is accepted and does nothing. CPU limits need one system drop-in (user decision below).

**Claude Code's low-memory behaviour** (documentation read by a helper agent; not tested here):
- Documented: Claude Code stops running background tasks "when the operating system reports critical memory pressure, provided the session has been idle for at least 30 minutes and no turn or subagent is running"; the debug log says why. `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` turns it off.
- Documented: `CLAUDE_CODE_TOOL_MEMORY_LIMIT` (Linux / WSL) puts Bash and Monitor commands in a memory cgroup; on overrun "the kernel kills a command, and nothing in its result names the cap". Neither variable is set here (installed version 2.1.347).
- Unknown: the pressure signal and threshold, which tasks are chosen and in what order, what the model is told, whether the cap is per command or per session.
- Unknown: which of the two killers took the box watcher and the search. The documented reaper needs an idle session, which does not obviously fit a search an agent was running; the kernel killed small Python processes in the same minutes. Both stop mattering once the machine no longer reaches the limit.

## Heavy entry points today

| Entry point | Parallelism set by | Bounded? |
|---|---|---|
| Unit suite | `addopts = "-n auto"` in `pyproject.toml` → 8 workers; workers start trainer / eval subprocesses (torch threads pinned to 1 by `tests/conftest.py`) | ~11 GB, fixed |
| `-m validation` / `-m stochastic` | `--trace-workers` (default **11**) JVMs in a `ThreadPoolExecutor` in `tests/conftest.py`, **times the xdist worker count** on master | No: 88 JVMs by default |
| `-m integration` | `min(len(SMOKE_TASKS), 11)` in `tests/test_smoke.py`; no option | 11 JVMs, ×8 under the same defect |
| `tests/test_val_sprint.py`, `tests/test_validate_caches_los.py` | pool sized by the number of cells / names, on top of the trace pool | Adds to the session's JVMs |
| JVM tools in `tools/validation/` (about a dozen scripts) | each its own `--lanes` / `--jobs` / `--workers`, defaults 1–12 (`outcome_parity.py run`: 12 lanes plus `--sim-workers` = CPUs − 2) | Per tool only |
| Sim tools in `tools/analysis/`, `search_oracle.py`, `megamek_gym/oracle.py` | each its own `--workers`, defaults 1–12 | Per tool only |
| `train_queue.py` | `--parallel` lanes × `num_envs` (default 8) env processes + `megamek_gym/resources.py` torch threads (`cpu // 2 // lanes`) | Threads sized; memory not (7–13 GB per lane) |
| `tune_lanes.py`, `tune_envs.py` | sweep lane / env counts upward by design | No |
| Ad-hoc scripts in an agent's scratchpad | whatever the agent wrote | No, and no code of ours runs |

There are about 45 pool construction sites and no shared helper. Nothing knows about any other process: two agents each within "at most 6 processes" can still add up to more than the machine. The multipliers are xdist × trace workers (the defect), lanes × envs, and agents × everything.

## Options

| Option | Prevents | Does not prevent | Failure modes | Size | Enforced by |
|---|---|---|---|---|---|
| **(d) Fix defaults at the source**: merge the xdist fix and make the trace fixtures refuse to run on an xdist worker; `--trace-workers` default 4, the smoke pool on the same option; unit suite `-n 6` | 2 entirely; with it, every recorded OOM | Two agents each running a legitimate suite (2 × 10 GB + a lane); 3, 4, 5 | None new; unit suite ~25 % slower | Hours | The code path itself |
| **(b) A cgroup scope per job** with `MemoryMax`, `MemorySwapMax=0`, group kill, inside one slice with a total cap | 1 (an overrun kills the offender, never the watcher, Claude Code or another job); 3 (stop the scope = "kill mine", JVMs included: a cgroup survives `start_new_session`) | Nothing by itself about *whether* a job should start; no CPU limit without the drop-in | Cap set too low kills a good job (mitigate: defaults from the table above, the wrapper reports "killed by its 8G cap, peak …"); needs user systemd (absent in CI / Docker: no-op) | ~150 lines | Self-wrapping entry points; a hook for the rest |
| **(a) Lease broker**: weighted job slots | 1, 5; queues instead of failing | An agent that does not ask | A hand-rolled lease file goes stale after `kill -9`; deadlock when a job holds some slots and waits for more | 200+ lines plus stale-lease handling | Only where the code asks |
| **(c) Admission by measurement**: wait while MemAvailable is below the declared need | The second job starting into a full machine | Jobs that grow after admission (a validation session grows for minutes); two jobs admitted in the same second | Races; waits forever behind a leak | ~50 lines | Only where the code asks |
| **(e) Raise the ceiling** (`.wslconfig` memory / swap) | Nothing: 88 JVMs fill any size, and the swap that exists made the episodes slower, not safer | — | Takes memory from Windows | One line, the user's | — |
| **(f) Ports and scoped kill** in the same registry | 3, 4 | — | A port block stays leased while a leftover JVM lives (intended) | ~80 lines | `JavaProcess.start()`, the `--port` default |

(a), (b) and (c) are one mechanism if **systemd is the registry**: a job's lease *is* its live scope, its weight *is* its `MemoryMax`, and admission is "sum of the caps of the live scopes + mine ≤ budget", taken under one `flock`. A scope disappears when its last process exits, however it died, so there are no stale leases and no heartbeat. Because the caps sum to no more than the slice cap, a job that outgrows its declaration is killed by its own cap before it can cost anyone else memory. Measurement (c) stays as a second condition only (MemAvailable above a reserve), for memory used outside the system.

## Recommendation

**(d) + the combined (a/b/c) job scope + (f), enforced inside the entry points, in three phases.** Not (e).

### Phase 0: today, hours

**Done 2026-12-15** (branch `ws-phase0`): xdist off for the JVM suites (`7d25703`); every JVM pool fixture sized by `pytest_plugin.jvm_pool_workers`, which raises on an xdist worker (unit-tested in a real `-n 2` session); `--trace-workers` default 4 (`java_process.DEFAULT_JVM_POOL`), also the smoke pool, the two per-module pools and the JVM tools' `--lanes` / `--jobs` that defaulted above 4; T-129: traces spilled to disk, per-trace fixtures module-scoped (validation session at 4 JVMs: peak RSS 14.8 GB → 7.0 GB, the rest a short spike in one module's tests; wall 9:56 idle).

1. Merge the xdist fix from `t011-ammo-explosion` by itself, ahead of that branch.
2. Belt and braces: the session trace fixtures in `tests/conftest.py` and `tests/test_smoke.py` raise when they find themselves on an xdist worker ("JVM suites do not run under xdist"), so the next xdist change cannot bring the multiplication back silently. A unit test starts a `-m validation` collection with `-n 2` and asserts no worker exists.
3. `--trace-workers` default 11 → 4; the smoke pool and the two per-module pools take the same option.
4. Do T-129 (free each module's traces): the 5–8 GB session process is the largest single item after the JVMs.

This alone would have prevented all three OOM episodes. It does nothing for 3–5 or for two honest suites at once.

### Phase 1: one day — the job system

A new module `megamek_gym.workstation` (pure standard library; `ws` below is `poetry run python -m megamek_gym.workstation`):

- `ws run [--mem 8G] [--label t235] -- <command>`: waits for admission (prints its place in the queue and who holds the budget), then execs the command in a scope `megamek-<label>-<pid>.scope` inside `megamek.slice` with `MemoryMax`, `MemorySwapMax=0` and group kill. If the job dies on its cap, the wrapper says so with the peak and the flag to raise. A request larger than the whole budget fails at once instead of waiting.
- **Self-wrapping, so nobody has to remember the wrapper**: one call, `workstation.ensure_job(kind)`, at the top of the pytest plugin's startup, `train_queue.py`, `eval.py`, `search_oracle.py` and the tools' `main()`. Outside a job it re-execs the process through `ws run` with the default cap of its kind (unit suite 9 GB, JVM suite 10 GB, a lane 14 GB, eval 2 GB, rollout tool 1 GB + 0.7 GB per worker); inside a job (`MEGAMEK_WS_JOB` set, or the process in a job's scope: `inside_job`, so a test's subprocess started with the `MEGAMEK_*` variables stripped does not queue behind its own suite) it does nothing, so nested subprocesses are not wrapped twice. Without a user systemd (CI, the box's container) or with `MEGAMEK_WS=off` it is a no-op.
- **JVM slots** in `JavaProcess.start()`: one `flock` on a slot file under `/run/user/1000/megamek-ws/jvm/` per JVM, 12 slots machine-wide (about 5 GB), held for the JVM's life; a 13th JVM waits and logs who holds the slots. This is the one place every JVM passes through, including the tools and ad-hoc scripts, so "88 JVMs" becomes "12 running, the rest queued" whatever the caller got wrong.
- **Ports**: `--port` defaults to automatic: the session takes a `flock` on a block file (200 ports, `conftest.PORT_SPAN`) and passes the open descriptor to its JVMs. The kernel drops the lock when the last holder exits, so a block is busy exactly as long as something of that run is alive: a rerun after a kill gets a fresh block instead of colliding (incident 4), and nobody hands out ranges in briefs.
- `ws status`: the director's one command. Per job: label, command, age, memory now / peak / cap, processes, JVMs, port block; then totals against the budget, MemAvailable, swap, load, waiting jobs, and any JVM or large Python process *outside* a job (a bypass, named with its pid and parent).
- `ws stop <job|label>`: stops that scope and nothing else. It replaces every `pkill`.

Budget: slice cap 22 GB of 28 (6 GB left for Claude Code sessions, the sync timer, the watcher, other services), no swap for jobs. One constant, overridable with `MEGAMEK_WS_BUDGET_GB`.

What a brief says instead of "at most 6 processes, check `free -g`, ports from 62000": *"Label your jobs `--label <task id>` (or export `MEGAMEK_WS_LABEL`). Heavy commands queue by themselves; if one waits, `ws status` shows why. Stop your own work with `ws stop <label>`; never `pkill` / `killall`. No `--port`."* The skills' resource table loses its JVM-port row and its lane budget.

Tests: unit tests on the argv builder and on admission against a fake registry; slot and port tests with real subprocesses (holder killed with `-9` → the slot is free, a child still holding the descriptor → the block is not); an opt-in test that runs an allocator in a 200 MB scope and checks that only it dies (done by hand for this note). Acceptance rehearsal: replay incident 2's command on a tree without the phase 0 fix and observe 12 JVMs and a queue; start two unit suites and observe the second wait.

### Phase 2: after a week of use

- A shared `--workers` helper for the pool sites, so a tool sizes its pool from its job's cap instead of a private default (convert when a tool is touched, not all at once).
- **The box watcher as a systemd user service** next to `megamek-sync.timer`, writing its event lines to a file; the director's background shell only tails that file. Nothing Claude Code stops can then take the watcher down, and a stopped tail loses nothing.
- The user decisions below (hook, CPU delegation), if taken.

### Which incident each piece prevents

| | 1 collateral kill | 2 JVM multiplication | 3 unscoped kill | 4 ports | 5 visibility |
|---|---|---|---|---|---|
| Phase 0 | removes the known cause | yes | – | – | – |
| Job scopes + admission | yes | caps the damage | `ws stop` | – | `ws status` |
| JVM slots | – | yes, for any caller | – | – | counted in status |
| Port blocks | – | – | – | yes | shown in status |
| Hook (user decision) | closes the bypass | – | blocks `pkill -f` | – | – |

### What it does not cover

- **An ad-hoc script that starts its own process pool** runs no code of ours: it is outside every scope unless the agent uses `ws run` or a hook requires it. `ws status` lists it as a bypass, which is detection, not prevention.
- **CPU.** Load can still exceed the thread count until the cpu controller is delegated. Memory is what kills; load only slows.
- **A cap that is too small** kills a legitimate job. The defaults above come from one day's measurements and will need a correction or two.
- Waiting is not free: an agent blocked in the queue spends wall-clock, and a Bash call can hit its tool timeout while queued. The wrapper prints its position every 30 s so that the agent can decide to do something else.

## The user's decisions

Nothing here was changed. Each line has the recommendation.

1. **Budget: 22 GB for jobs, 6 GB reserved, jobs get no swap.** Recommended as the start; one constant to move.
2. **Unit suite default `-n 6` instead of `-n auto`** (about 8 GB instead of 11, about a quarter slower). Recommended: two agents can then run the suite at once inside the budget.
3. **A `PreToolUse` hook on Bash in the project's Claude Code settings** (documented to run in subagents too, and to receive the agent id): deny `pkill -f` / `killall` with a message naming `ws stop`, and deny a known-heavy command that is not under `ws` once phase 1 has run for a few days. Recommended, as deny-with-message rather than silent rewriting; it is the only thing that reaches ad-hoc scripts. I have not created it.
4. **`CLAUDE_CODE_TOOL_MEMORY_LIMIT`** as a backstop under everything. Worth one trial session before relying on it: whether the cap is per command or per session is not documented, and its kill names no cause. Recommended: try after phase 1, not instead of it.
5. **Leave the memory-pressure reaper on.** Turning it off removes a safety net and is not needed once the watcher is a service.
6. **Delegate the cpu controller to the user instance** (one drop-in under `/etc/systemd/system/user@.service.d/`, needs sudo). Recommended when convenient: jobs then get a CPU weight and the slice a quota that leaves two threads for the desktop.
7. **`.wslconfig`: no change.** More memory or swap would not have prevented any episode.
8. **Phase 0 today, before any further JVM suite run from master.** Until the fix is merged, a `-m validation` / `-m integration` / `-m stochastic` run from master multiplies its JVM pool by eight; the instruction for the briefs meanwhile is "run JVM suites only from a tree that has the fix".

## As built (phase 1, 2026-12-15)

Differences from the plan above, and the choices it left open:

- **A job has a supervisor.** The entry point re-executes itself as `ws.py run` (a small process outside the scope) which starts the command in the scope and waits. This is what lets a job killed by its cap say so ("KILLED for memory: cap …"), from the scope's counters or, for a job that died at once, the kernel log.
- **Liveness** is "processes in the job's scope, or its supervisor still running"; each job also leaves a small record (label, kind, cap, command) in `/run/user/<uid>/megamek-ws/jobs/` for `ws.py status`. Nothing needs a heartbeat.
- **Budget** is RAM − 6 GB (22 GB here), so the same code is sensible on another machine; `MEGAMEK_WS_BUDGET_GB` overrides admission only (the slice's own cap never goes below the machine default, so one shell cannot shrink it under running jobs).
- **Default caps**: unit suite 0.6 GB + 1.4 GB per xdist worker (9 GB at `-n 6`; the suite's measured peak 7.0 GB on 2026-12-16, after the test conftest began releasing each test module's cached decision sets when a worker leaves the module: 11.3 GB before, every worker having kept every set it had touched, `test_princess_rank_terms_terrain.py` alone 1.3 GB; so two unit suites still fit side by side, 18 GB of the 21.4 GB budget), JVM suite 8 GB, training 8 GB per lane, eval 2 GB (4 GB on the Java backend: the JVM beside the policy; the backend read from `--config` or the checkpoint's run directory), tools 1 GB + 0.7 GB per worker (JVM tools sized by their JVM count). A request above the whole budget is clamped, not refused (it then starts only on an empty machine). `--help`, `--version`, `--dry-run` and `report` / `status` / `list` / `show` subcommands are never jobs.
- **Admission rule** (after the review, replacing first come, first served, under which a head request that could only start on an empty machine held up everything behind it): a request starts when its cap fits beside the live jobs' caps, unless an older waiting request also fits now (it goes first, at its next poll) or an older one has waited `RESERVE_AFTER` (180 s): from then on nothing younger starts until that one starts or gives up, so the jobs that end make room for it instead of being refilled. **Only a request with the interactive bound reserves** (second review): a ticket whose own wait bound exceeds `ADMIT_WAIT` (600 s; a training lane's is `LANE_ADMIT_WAIT`, 4 h) never reserves, it takes room when room is free and otherwise waits; and a reservation lapses once its holder has waited longer than `ADMIT_WAIT`, so none outlives ~600 s (a third 8 GB lane on the 21.4 GB budget used to hold the room for hours, and every pytest session behind it gave up with exit 75). Without runtime estimates nothing finer is safe (a request that cannot start now cannot share the room with a younger one either). Bounds: a large interactive request waits at most 180 s plus the time the running jobs take to end; a small one at most 600 s behind a reservation; a lane as long as the room stays full.
- **Bounded wait**: a waiting job says at once, then every 30 s, why it waits, who holds the budget and who else waits; after `MEGAMEK_WS_ADMIT_WAIT` (600 s; `ws.py run --wait`) it gives up with exit 75 and that message, having run nothing. Failing, not proceeding: proceeding over the budget is the overload the system exists to prevent, and the slice's cap would then have the kernel kill some job, possibly another agent's; a failed admission costs only the waiting caller, who is told why and can retry. 600 s is the Bash tool's maximum timeout: an agent's call either starts, or fails with the reason, inside it.
- **Training queues: one job per lane, the runner none** (after the review: the runner used to be one job of `--parallel` × 8 GB read from argv, so a `--resume` that took K lanes from `queue_state.yaml` got one lane's cap, one lane's overrun killed every lane and the daemon through `memory.oom.group`, a detached inbox daemon held its whole cap for its life, idle or not, and `--detach` waited for admission before returning). Each training lane runs through `ws.py run` with one lane's cap, admitted when it starts and out of the budget when it ends; eval / oracle entries size themselves (`MEGAMEK_WS_MEM` in the queue's environment sizes its training lanes only; it is removed from an eval / oracle lane's environment, so an eval is never capped as a training lane; a non-numeric `MEGAMEK_WS_ADMIT_WAIT` falls back to the default with a warning). So `--detach` returns at once, an idle daemon holds nothing, the cap is right whatever the lane count, and an overrun kills that lane alone (honest accounting, and per-lane scopes cost nothing extra). Lanes wait for admission up to `LANE_ADMIT_WAIT` (4 h: nobody waits at a terminal); a lane that gives up fails its run with exit 75, which `--resume` retries. A restarted runner recognises a wrapped lane's trainer (its supervisor's child) and a lane whose supervisor is still alive, waiting for admission or running its job (pid and start time, `queue_state.yaml` `pid_start`), so `--resume` never launches a second trainer for it; the third Ctrl-C kills the lane's job, not only its supervisor.
- **Signals**: at a terminal (the supervisor in its foreground) the job runs in its own process group, made the terminal's foreground (as a shell does), and the supervisor forwards what reaches it to that group. Without a terminal (a queue lane, a harness's shell) the job stays in the supervisor's group (second review: with a group of its own, a SIGKILL of the supervisor's group, which a tool timeout sends, left the job's processes in the scope and its cap charged), and the supervisor forwards to the command alone. No systemd property ties a scope to a process outside it (`BindsTo=` / `PartOf=` bind units, and the supervisor is in none of its own), so the shared group is the tie; a SIGKILL of the supervisor's pid alone still leaves the job to its PDEATHSIG (a SIGTERM to the command; its own children survive). Ctrl-C at a terminal and a signal to the supervisor's pid each reach the command once; `train_queue.py` signals a wrapped lane's supervisor alone for that reason (a signal to a non-terminal supervisor's group reaches the command directly and forwarded); Ctrl-Z stops the job and the supervisor together, so `fg` works; without a terminal a stopped job (`kill -STOP`) does not stop the supervisor, which keeps waiting for it.
- **A refused scope**: when `systemd-run` cannot start a job's scope (the shim in the scope never marked the job started, so the command never ran), the supervisor runs the command itself, unconfined, with a warning banner, still counted against the budget.
- **Ports**: only JVM suites lease a block (20000–32599, 200 each); `--port` given by hand is used as given. Every JVM additionally locks its own port, which is what keeps a block busy after a killed run.
- **JVM slots**: `JavaProcess.start()` and `path_legality.py run` (the one direct `java` launch) take one. A JVM that has waited 15 minutes starts without a slot, with a warning banner, so two multi-JVM jobs cannot block each other forever; `ws.py status` lists every JVM of the user that holds no slot.
- **Without systemd user scopes** (and not CI / a container, where everything is off): the job waits, bounded, for free memory and runs unconfined with a warning.
- **The hook** is written (`tools/hooks/deny_unscoped_kill.py`: denies `killall` and `pkill -f`, and `pgrep -f` feeding `kill`; `kill <pid>`, `pkill -P <pid>` and `pkill` / `pgrep` by exact name pass) but not installed: installing it is a settings change. It reads the line as the shell does and, where it cannot parse or beyond its caps (32 KB, six nested `$(…)` / `bash -c` levels: adversarial input stays in milliseconds), blocks a kill word anywhere in it. It fails open, deliberately: on an internal error (any exception, input that is not its JSON, unknown arguments) it allows the call with exit 0 and a note on stderr, never exit 1 or 2, so a bug in it cannot block every Bash call. Known limits: a kill inside another interpreter's string (`python -c 'os.system("pkill -f x")'`), a kill on another machine (`ssh`).
- **Not wrapped yet** (phase 2): `tune_lanes.py`, `tune_envs.py`, `train_ppo.py` run by hand, the remaining tools with their own pools, and ad-hoc scripts (use `ws.py run -- <command>`).
- **Marker expressions**: one function (`pytest_plugin.selected_suites`) evaluates `-m` with pytest's own parser and decides which opt-in suites run, for the job kind, the port lease, xdist and the collection filter alike: `not integration`, `not (integration or validation)` are unit runs; `stochastic and not slow`, `validation or integration` JVM suites; `exhaustive` keeps xdist.
- **Tests** never depend on the machine's free memory: `MEGAMEK_WS_MIN_AVAIL=0` in their registry fixture (the 3 GB floor has its own test).
- **Verified** (2026-12-15, measured): `tests/test_workstation.py` runs the real mechanisms at small scale (real scopes with 100–600 MB caps, six processes admitted at once against a 3 GB budget, two `JavaProcess.start()` calls on one slot, real pytest sessions wrapping themselves per kind); `-m integration` (26 passed, 82 s, explicit `--port 18000`) ran as one 8 GB `jvm-suite` job with its JVM slot and port locks in `ws.py status`, all released after; the unit suite at `-n 6` ran as a job in 553 s at load ~12 (another agent's suites running), the registry unchanged after it. After the review fixes (2026-12-15): the unit suite at `-n 6` ran as one 9 GB job in 420 s (3,773 passed, the known `test_heat_capacity[Preta]` failure); `-m integration` without `--port` leased block 26000–26199 and held up to 4 JVM slots in `ws.py status`, both released after; 26 passed on the second run, 25 on the first (`test_validate_caches_los::…[her_prone]` failed once and passed in five reruns). Not rehearsed: incident 2's 88-JVM command, two unit suites at once.
