"""Manage the MegaMek Java subprocess."""

from __future__ import annotations

import ctypes
import logging
import os
import signal
import subprocess
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

#: Default number of JVMs one test session or validation tool runs at once
#: (pytest ``--trace-workers``, the tools' ``--lanes`` / ``--jobs``): about
#: 0.3 GB each, docs/workstation-resource-plan.md. A caller wanting more says so.
DEFAULT_JVM_POOL = 4


def _set_pdeathsig():
    """Ask the kernel to send SIGTERM to this process when its parent dies.

    Prevents orphaned JVMs when training is interrupted with Ctrl-C:
    AsyncVectorEnv workers may die from SIGINT before they can call
    JavaProcess.stop(), leaving JVMs running. With PR_SET_PDEATHSIG,
    the kernel automatically sends SIGTERM when the parent exits.
    """
    PR_SET_PDEATHSIG = 1
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


# JVM options matching rlJvmOptions in megamek/build.gradle
_JVM_OPTIONS = [
    "-Drl.debug.moves=true",
    "-Xmx512m",
    "--add-opens", "java.base/java.util=ALL-UNNAMED",
    "--add-opens", "java.base/java.util.concurrent=ALL-UNNAMED",
    "-Dlog4j2.configurationFile=mmconf/log4j2-rl.xml",
    "-XX:+ExitOnOutOfMemoryError",
    "-XX:+HeapDumpOnOutOfMemoryError",
    "-XX:HeapDumpPath=rl_heapdump.hprof",
    "-XX:+UnlockDiagnosticVMOptions",
    "-XX:GCLockerRetryAllocationCount=100",
    "-Xlog:gc*:file=rl_gc.log:time,level,tags",
]


# Cross-validation dumps of the RL bridge (megamek ``RLDebug``), each off by
# default: MEGAMEK_RL_DEBUG=heat,physk,melee,paths turns on -Drl.debug.<name>=true.
# ``losprobe`` (megamek branch ``rl-los-shortcircuit-probe``, not on megamek
# ``main``): the LOS-table short-circuit probe of Princess's path ranking
# (``tools/validation/los_shortcircuit_probe.py``).
# ``moves`` is a known name too, but always on (``_JVM_OPTIONS``, as Gradle's
# rlJvmOptions): naming it is accepted and adds nothing.
RL_DEBUG_FLAGS = ("heat", "physk", "melee", "paths", "losprobe")
RL_DEBUG_ALWAYS_ON = ("moves",)


def rl_debug_options(value: str | None = None) -> list[str]:
    """JVM options for the dumps named in *value* (default: the
    ``MEGAMEK_RL_DEBUG`` environment variable, comma-separated); an
    always-on name (``RL_DEBUG_ALWAYS_ON``) adds no option, an unknown name
    raises ValueError."""
    if value is None:
        value = os.environ.get("MEGAMEK_RL_DEBUG", "")
    names = [n.strip() for n in value.split(",") if n.strip()]
    unknown = sorted(set(names) - set(RL_DEBUG_FLAGS) - set(RL_DEBUG_ALWAYS_ON))
    if unknown:
        raise ValueError(f"MEGAMEK_RL_DEBUG: unknown dump(s) {unknown}; known: "
                         f"{RL_DEBUG_FLAGS + RL_DEBUG_ALWAYS_ON}")
    return [f"-Drl.debug.{n}=true" for n in RL_DEBUG_FLAGS if n in names]


def opponent_fixed_coord_args(coords) -> tuple[str, str]:
    """The ``oppFixedX`` / ``oppFixedY`` launcher arguments for a config's
    ``opponent_fixed_coords``: ``None``, one ``(x, y)`` pair, or a list with one
    entry per opponent, each a pair or ``None`` (``MegaMekConfig`` normalises to
    that list, ``[None]`` when nothing is fixed). An opponent without fixed
    coordinates is sent as -1 (Java: use the zone heuristic)."""
    if coords is None:
        return "-1", "-1"
    if not isinstance(coords, list):
        coords = [coords]
    xs = [-1 if c is None else c[0] for c in coords]
    ys = [-1 if c is None else c[1] for c in coords]
    return ",".join(map(str, xs)), ",".join(map(str, ys))


class JavaProcess:
    """Wraps a MegaMek RLGameRunner subprocess."""

    _cached_classpath: str | None = None

    def __init__(
        self,
        megamek_dir: str,
        rl_unit: str,
        opponent_unit: str | list[str],
        board: str,
        port: int,
        timeout_minutes: int,
        max_rotating_round_saves: int = 100,
        paranoid_autosave: bool = False,
        rl_starting_pos: int = 2,
        opponent_starting_pos: int = 6,
        rl_deployment: bool = False,
        firing_strategy: str = "princess",
        max_game_rounds: int = 0,
        perf_log: bool = False,
        opponent_type: str = "princess",
        force_gc: bool = False,
        mem_log: int = 0,
        auto_wake_pilot: bool = False,
        force_unconscious_on_turn: int = 0,
        rl_fixed_coords: tuple[int, int] | None = None,
        opponent_fixed_coords: tuple[int, int] | list[tuple[int, int]] | None = None,
        enable_game_reports: bool = False,
        validate_caches: bool = False,
        scripted_rolls_path: str = "",
        rng_seed: int = -1,
        forced_withdrawal: bool = False,
        tacops_sprint: bool = False,
    ):
        self.megamek_dir = Path(megamek_dir).resolve()
        self.rl_unit = rl_unit
        self.opponent_unit = opponent_unit
        self.board = board
        self.port = port
        self.timeout_minutes = timeout_minutes
        self.max_rotating_round_saves = max_rotating_round_saves
        self.paranoid_autosave = paranoid_autosave
        self.rl_starting_pos = rl_starting_pos
        self.opponent_starting_pos = opponent_starting_pos
        self.rl_deployment = rl_deployment
        self.firing_strategy = firing_strategy
        self.max_game_rounds = max_game_rounds
        self.perf_log = perf_log
        self.opponent_type = opponent_type
        self.force_gc = force_gc
        self.mem_log = mem_log
        self.auto_wake_pilot = auto_wake_pilot
        self.force_unconscious_on_turn = force_unconscious_on_turn
        self.rl_fixed_coords = rl_fixed_coords
        self.opponent_fixed_coords = opponent_fixed_coords
        self.enable_game_reports = enable_game_reports
        self.validate_caches = validate_caches
        self.scripted_rolls_path = scripted_rolls_path
        self.rng_seed = rng_seed
        # Princess opponent follows MegaMek's Forced Withdrawal rule (upstream default
        # on). Off here by default: the sim's Princess never withdraws.
        self.forced_withdrawal = forced_withdrawal
        # TacOps sprinting game option (tacops_sprint; megamek branch rl-sprint: the RL list's
        # sprint tier). Off by default, as upstream; a megamek without the argument ignores it.
        self.tacops_sprint = tacops_sprint
        self._process: subprocess.Popen | None = None
        self._stderr_file = None

    @classmethod
    def _resolve_classpath(cls, megamek_dir: Path) -> str:
        """Resolve the runtime classpath via Gradle (cached after first call).

        Uses an on-disk cache file (rl_classpath.txt) so that worker processes
        spawned by AsyncVectorEnv can skip Gradle entirely if the main process
        already resolved it via warmup_classpath().
        """
        if cls._cached_classpath is not None:
            return cls._cached_classpath

        cp_file = megamek_dir / "megamek" / "rl_classpath.txt"

        # If the file already exists (e.g. main process ran warmup_classpath),
        # use it directly without invoking Gradle.
        if cp_file.exists():
            classpath = cp_file.read_text().strip()
            if classpath:
                cls._cached_classpath = classpath
                logger.info("Classpath loaded from cache (%d entries)", classpath.count(":") + 1)
                return classpath

        init_script = Path(__file__).parent.parent / "scripts" / "write_classpath.init.gradle"

        logger.info("Resolving classpath via Gradle (one-time)...")
        result = subprocess.run(
            [
                "./gradlew",
                "--no-daemon",
                "--init-script", str(init_script),
                ":megamek:writeRLClasspath",
                "-q",
            ],
            cwd=megamek_dir,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Gradle classpath resolution failed (exit {result.returncode}):\n"
                f"{result.stderr[-2000:]}"
            )

        classpath = cp_file.read_text().strip()
        if not classpath:
            raise RuntimeError(f"Classpath file is empty: {cp_file}")

        cls._cached_classpath = classpath
        logger.info("Classpath resolved (%d entries)", classpath.count(":") + 1)
        return classpath

    @classmethod
    def warmup_classpath(cls, megamek_dir: str | Path) -> str:
        """Resolve and cache the classpath in the main process.

        Call this before spawning AsyncVectorEnv workers to avoid
        concurrent Gradle invocations (which race on sentry-cli).
        Returns the classpath string for passing to workers.
        """
        return cls._resolve_classpath(Path(megamek_dir).resolve())

    def start(self) -> None:
        classpath = self._resolve_classpath(self.megamek_dir)

        # Format opponent unit(s) as comma-delimited for Java
        if isinstance(self.opponent_unit, list):
            opp_unit_arg = ",".join(self.opponent_unit)
        else:
            opp_unit_arg = self.opponent_unit

        # Format opponent fixed coords as comma-delimited for Java
        opp_fx_arg, opp_fy_arg = opponent_fixed_coord_args(self.opponent_fixed_coords)

        args = [
            self.rl_unit,
            opp_unit_arg,
            self.board,
            str(self.port),
            str(self.timeout_minutes),
            str(self.max_rotating_round_saves),
            str(self.paranoid_autosave).lower(),
            str(self.rl_starting_pos),
            str(self.opponent_starting_pos),
            str(self.rl_deployment).lower(),
            self.firing_strategy,
            str(self.max_game_rounds),
            str(self.perf_log).lower(),
            self.opponent_type,
            str(self.force_gc).lower(),
            str(self.mem_log),
            str(self.auto_wake_pilot).lower(),
            str(self.force_unconscious_on_turn),
            str(self.rl_fixed_coords[0] if self.rl_fixed_coords else -1),
            str(self.rl_fixed_coords[1] if self.rl_fixed_coords else -1),
            opp_fx_arg,
            opp_fy_arg,
            str(self.enable_game_reports).lower(),
            str(self.validate_caches).lower(),
            self.scripted_rolls_path,
            str(self.rng_seed),
            str(self.forced_withdrawal).lower(),
            str(self.tacops_sprint).lower(),
        ]
        cmd = [
            "java",
            *_JVM_OPTIONS,
            *rl_debug_options(),
            "-cp", classpath,
            "megamek.client.bot.rl.RLGameRunner",
            *args,
        ]
        log_path = self.megamek_dir / f"rl_java_{self.port}.log"
        if log_path.exists():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            old_path = log_path.with_name(f"rl_java_{self.port}_{ts}.log")
            log_path.rename(old_path)
            logger.info("Preserved old Java log as %s", old_path.name)
        logger.info("Starting JVM directly on port %d (log: %s)", self.port, log_path)
        self._stderr_file = open(log_path, "w")
        # Each JVM gets its own CWD to avoid shared filesystem contention
        # (savegames dir, config writes, etc.)
        base_cwd = self.megamek_dir / "megamek"
        jvm_cwd = base_cwd / f"run_{self.port}"
        jvm_cwd.mkdir(exist_ok=True)
        # Symlink required subdirectories so relative paths resolve
        for subdir in ("mmconf", "data", "docs"):
            link = jvm_cwd / subdir
            target = base_cwd / subdir
            if not link.exists() and target.exists():
                link.symlink_to(target)
        # Workstation coordination (megamek_gym/workstation.py): one of the
        # machine's JVM slots (waits while all are taken) and this port's lock,
        # both inherited by the JVM, so the kernel frees them when it exits,
        # however it died. No-ops with MEGAMEK_WS=off, in CI and in a container.
        from megamek_gym import workstation
        held = tuple(fd for fd in (workstation.acquire_jvm_slot(self.port),
                                   workstation.lock_port(self.port)) if fd is not None)
        try:
            self._process = subprocess.Popen(
                cmd,
                cwd=jvm_cwd,
                stdout=self._stderr_file,  # JVM thread dumps (SIGQUIT) go to stdout
                stderr=subprocess.STDOUT,   # Merge stderr (Log4j2) into same file
                start_new_session=True,
                preexec_fn=_set_pdeathsig,
                pass_fds=held,
            )
        finally:
            for fd in held:
                os.close(fd)

    def stop(self) -> None:
        if self._process is None:
            return
        try:
            exit_code = self._process.poll()
            logger.debug("[stop:%d] poll() = %s", self.port, exit_code)
            if exit_code is not None:
                logger.debug("[stop:%d] already exited", self.port)
            else:
                try:
                    pgid = os.getpgid(self._process.pid)
                except OSError:
                    pgid = None
                logger.debug("[stop:%d] pgid=%s, pid=%s", self.port, pgid, self._process.pid)
                # Send SIGQUIT first to get a JVM thread dump (written to stderr/log)
                try:
                    os.kill(self._process.pid, signal.SIGQUIT)
                    logger.debug("[stop:%d] SIGQUIT sent (thread dump requested)", self.port)
                    # Give JVM a moment to write the thread dump
                    try:
                        self._process.wait(timeout=2)
                        logger.debug("[stop:%d] exited after SIGQUIT", self.port)
                        return  # JVM exited on its own
                    except subprocess.TimeoutExpired:
                        pass  # Expected — SIGQUIT doesn't kill the JVM
                except (ProcessLookupError, OSError):
                    logger.debug("[stop:%d] SIGQUIT: process already gone", self.port)
                if pgid is not None:
                    try:
                        os.killpg(pgid, signal.SIGTERM)
                        logger.debug("[stop:%d] SIGTERM sent to pgid %s", self.port, pgid)
                    except ProcessLookupError:
                        logger.debug("[stop:%d] SIGTERM: process group already gone", self.port)
                try:
                    self._process.wait(timeout=5)
                    logger.debug("[stop:%d] exited after SIGTERM", self.port)
                except subprocess.TimeoutExpired:
                    logger.info("[stop:%d] SIGTERM timeout, sending SIGKILL", self.port)
                    if pgid is not None:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        self._process.kill()
                    logger.debug("[stop:%d] final wait() START", self.port)
                    self._process.wait()
                    logger.debug("[stop:%d] final wait() DONE", self.port)
        except Exception as e:
            logger.warning("Error stopping Java process on port %d: %s", self.port, e)
        finally:
            self._process = None
            if self._stderr_file is not None:
                self._stderr_file.close()
                self._stderr_file = None
            logger.debug("[stop:%d] COMPLETE", self.port)

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None
