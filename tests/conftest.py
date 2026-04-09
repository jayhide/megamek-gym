"""Shared pytest fixtures for megamek-gym tests.

CLI options (--megamek-dir, --port, etc.) are registered via the
pytest11 entry point in megamek_gym/pytest_plugin.py.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pytest

logger = logging.getLogger(__name__)

MOUNTAIN_BOARD = "Map Set 3/16x17 Desert Mountain 2"
DOWNTOWN_BOARD = "Map Set 6/16x17 City (Downtown)"


def load_board_for_trace(trace, megamek_dir):
    """Load the Board object matching a trace's config."""
    from pathlib import Path
    import re
    from megamek_gym.sim.board import Board

    board_name = trace.config.board
    board_path = Path(megamek_dir) / "megamek" / "data" / "boards" / (board_name + ".board")
    if board_path.exists():
        return Board.from_file(board_path)
    # Fallback to embedded
    short = board_name.rsplit("/", 1)[-1] if "/" in board_name else board_name
    m = re.match(r"\d+x\d+\s+(.+)", short)
    if m:
        short = m.group(1)
    return Board.from_embedded(short)


# ---------------------------------------------------------------------------
# Trace task builder
# ---------------------------------------------------------------------------

def _build_trace_tasks(megamek_dir, base_port, max_rounds, random_actions):
    """Build dict of name -> callable for all trace collections."""
    from tests.sim_validation.collector import collect_game_trace, random_action_fn
    from tests.sim_validation.dual_collector import (
        collect_dual_game_trace,
        FIRING_WAYPOINTS_A, FIRING_WAYPOINTS_B,
    )

    tasks = {}

    # 1. java_trace (single-bot, via MegaMekEnv)
    action_fn = random_action_fn if random_actions else None
    tasks["java_trace"] = lambda: collect_game_trace(
        megamek_dir=megamek_dir,
        port=base_port,
        max_rounds=max_rounds,
        action_fn=action_fn,
    )

    # 2. walk_patrol_trace
    tasks["walk_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 1,
        max_rounds=15, movement_mode="walk",
    )

    # 3. run_patrol_trace
    tasks["run_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 2,
        max_rounds=15, movement_mode="run",
    )

    # 4. prone_patrol_trace
    tasks["prone_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 3,
        max_rounds=15, movement_mode="walk",
        initial_state={"entities": [{"owner": 0, "prone": True}]},
    )

    # 5. firing_patrol_trace
    tasks["firing_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 4,
        max_rounds=15, movement_mode="walk",
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
    )

    # 6. damaged_patrol_trace
    tasks["damaged_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 5,
        max_rounds=20, movement_mode="walk",
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [
            {"owner": 0,
             "armor": {"RT": 0, "LT": 0, "RA": 0, "LA": 0, "RL": 0, "LL": 0},
             "internal": {"RT": 1, "LT": 1, "RA": 1, "LA": 1, "RL": 1, "LL": 1}},
            {"owner": 1,
             "armor": {"RT": 0, "LT": 0, "RA": 0, "LA": 0, "RL": 0, "LL": 0},
             "internal": {"RT": 1, "LT": 1, "RA": 1, "LA": 1, "RL": 1, "LL": 1}},
        ]},
    )

    # 7. heated_patrol_trace
    tasks["heated_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 6,
        max_rounds=15, movement_mode="walk",
        firing_strategy="naive",
        initial_state={"entities": [{"owner": 0, "heat": 15}]},
    )

    # 8. weapons_damaged_patrol_trace
    tasks["weapons_damaged_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 7,
        max_rounds=15, movement_mode="walk",
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [{"owner": 0, "weapons_destroyed": [0, 2]}]},
    )

    # 9. gyro_destroyed_trace
    tasks["gyro_destroyed_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 8,
        max_rounds=20, movement_mode="walk",
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [
            {"owner": 0,
             "crit_state": {"gyro_hits": 2},
             "armor": {"RT": 2, "LT": 2, "RA": 0, "LA": 0, "RL": 3, "LL": 3}},
            {"owner": 1,
             "crit_state": {"gyro_hits": 2},
             "armor": {"RT": 2, "LT": 2, "RA": 0, "LA": 0, "RL": 3, "LL": 3}},
        ]},
    )

    # 10. hip_damaged_trace
    tasks["hip_damaged_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 9,
        max_rounds=15, movement_mode="walk",
        initial_state={"entities": [
            {"owner": 0,
             "crit_state": {"right_leg": {"hip_hits": 1}}},
        ]},
    )

    # 11. shutdown_patrol_trace
    tasks["shutdown_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 10,
        max_rounds=15, movement_mode="walk",
        firing_strategy="none",
        initial_state={"entities": [
            {"owner": 0, "heat": 35},
        ]},
    )

    # --- Mountain map (Desert Mountain 2) traces ---

    # 12. mountain_walk_patrol_trace
    tasks["mountain_walk_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 11,
        max_rounds=15, movement_mode="walk",
        board=MOUNTAIN_BOARD,
    )

    # 13. mountain_run_patrol_trace
    tasks["mountain_run_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 12,
        max_rounds=15, movement_mode="run",
        board=MOUNTAIN_BOARD,
    )

    # 14. mountain_damaged_patrol_trace
    tasks["mountain_damaged_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 13,
        max_rounds=20, movement_mode="walk",
        board=MOUNTAIN_BOARD,
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [
            {"owner": 0,
             "armor": {"RT": 0, "LT": 0, "RA": 0, "LA": 0, "RL": 0, "LL": 0},
             "internal": {"RT": 1, "LT": 1, "RA": 1, "LA": 1, "RL": 1, "LL": 1}},
            {"owner": 1,
             "armor": {"RT": 0, "LT": 0, "RA": 0, "LA": 0, "RL": 0, "LL": 0},
             "internal": {"RT": 1, "LT": 1, "RA": 1, "LA": 1, "RL": 1, "LL": 1}},
        ]},
    )

    # --- Jump-capable mech (Jenner JR7-D) traces ---

    # 15. jr7d_walk_patrol_trace
    tasks["jr7d_walk_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 14,
        max_rounds=15, movement_mode="walk",
        rl_unit="Jenner JR7-D",
        opponent_unit="Trebuchet TBT-5S",
    )

    # 16. jr7d_heated_trace — dual-bot Jenner with injected heat + naive firing
    tasks["jr7d_heated_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 16,
        max_rounds=15, movement_mode="walk",
        rl_unit="Jenner JR7-D",
        opponent_unit="Jenner JR7-D",
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [{"owner": 0, "heat": 15}]},
    )

    # 17. jr7d_jump_patrol_trace — Jenner jumps every turn
    tasks["jr7d_jump_patrol_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 17,
        max_rounds=15, movement_mode="jump",
        rl_unit="Jenner JR7-D",
        opponent_unit="Trebuchet TBT-5S",
        firing_strategy="none",
    )

    # --- Downtown (City) board traces ---

    # Downtown deploy coords: (14,1) is a building hex, so use clear hexes.
    # North: (13,1), South: (1,15) — both clear terrain on Downtown board.
    DT_NORTH = (13, 1)
    DT_SOUTH = (1, 15)

    # 18. downtown_walk_trace — Trebuchet on downtown (50t > CF=40, can't enter buildings)
    tasks["downtown_walk_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 18,
        max_rounds=15, movement_mode="walk",
        board=DOWNTOWN_BOARD,
        rl_fixed_coords=DT_NORTH,
        opponent_fixed_coords=DT_SOUTH,
    )

    # 19. downtown_damaged_trace — Trebuchet with reduced armor + naive firing on downtown
    tasks["downtown_damaged_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 19,
        max_rounds=20, movement_mode="walk",
        board=DOWNTOWN_BOARD,
        rl_fixed_coords=DT_NORTH,
        opponent_fixed_coords=DT_SOUTH,
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [
            {"owner": 0,
             "armor": {"RT": 0, "LT": 0, "RA": 0, "LA": 0, "RL": 0, "LL": 0},
             "internal": {"RT": 1, "LT": 1, "RA": 1, "LA": 1, "RL": 1, "LL": 1}},
            {"owner": 1,
             "armor": {"RT": 0, "LT": 0, "RA": 0, "LA": 0, "RL": 0, "LL": 0},
             "internal": {"RT": 1, "LT": 1, "RA": 1, "LA": 1, "RL": 1, "LL": 1}},
        ]},
    )

    # 20. downtown_building_trace — Jenner (35t < CF=40) can enter buildings, with jumps
    tasks["downtown_building_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 20,
        max_rounds=15, movement_mode="jump",
        board=DOWNTOWN_BOARD,
        rl_fixed_coords=DT_NORTH,
        opponent_fixed_coords=DT_SOUTH,
        rl_unit="Jenner JR7-D",
        opponent_unit="Jenner JR7-D",
        firing_strategy="none",
    )

    return tasks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _worker_base_port(config):
    """Compute a per-xdist-worker base port to avoid port collisions.

    Each worker gets a stride of 100 ports from the user-specified --port.
    Worker gw0 -> base_port, gw1 -> base_port + 100, etc.
    Without xdist (worker_id == "master"), returns base_port unchanged.
    """
    base = config.getoption("--port")
    worker_id = getattr(config, "workerinput", {}).get("workerid", "master")
    if worker_id == "master":
        return base
    worker_num = int(worker_id.replace("gw", ""))
    return base + worker_num * 100


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def megamek_dir(request):
    return request.config.getoption("--megamek-dir")


@pytest.fixture(scope="session")
def base_port(request):
    return _worker_base_port(request.config)


@pytest.fixture(scope="session")
def _all_traces(request):
    """Collect all game traces in parallel.

    Launches up to --trace-workers JVM processes concurrently.
    Each trace uses a unique port so there are no conflicts.
    """
    from megamek_gym.java_process import JavaProcess

    megamek_dir = request.config.getoption("--megamek-dir")
    base_port = _worker_base_port(request.config)
    max_rounds = request.config.getoption("--max-rounds")
    random_actions = request.config.getoption("--random-actions")
    workers = request.config.getoption("--trace-workers")

    # Pre-warm classpath to avoid concurrent Gradle invocations
    t_cp = time.monotonic()
    JavaProcess.warmup_classpath(megamek_dir)
    cp_secs = time.monotonic() - t_cp

    tasks = _build_trace_tasks(megamek_dir, base_port, max_rounds, random_actions)
    timings = {}  # name -> seconds

    def _timed(name, fn):
        t0 = time.monotonic()
        result = fn()
        timings[name] = time.monotonic() - t0
        return result

    t_total = time.monotonic()

    if workers <= 1:
        # Sequential fallback
        results = {}
        for name, fn in tasks.items():
            logger.info("Collecting trace: %s", name)
            try:
                results[name] = _timed(name, fn)
            except Exception as e:
                logger.error("Trace %s failed: %s", name, e)
                results[name] = e
    else:
        logger.info("Collecting %d traces with %d parallel workers", len(tasks), workers)
        results = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_to_name = {
                pool.submit(_timed, name, fn): name
                for name, fn in tasks.items()
            }
            for future in as_completed(future_to_name):
                name = future_to_name[future]
                try:
                    results[name] = future.result()
                    logger.info("Trace %s completed", name)
                except Exception as e:
                    logger.error("Trace %s failed: %s", name, e)
                    results[name] = e

    wall_secs = time.monotonic() - t_total

    # Print timing summary
    print(f"\n{'='*60}")
    print(f"Trace collection summary ({workers} worker(s))")
    print(f"{'='*60}")
    print(f"  Classpath warmup: {cp_secs:.1f}s")
    for name in tasks:
        t = timings.get(name)
        status = f"{t:.1f}s" if t is not None else "FAILED"
        print(f"  {name}: {status}")
    seq_total = sum(timings.values())
    print(f"  {'─'*40}")
    print(f"  Sequential total: {seq_total:.1f}s")
    print(f"  Wall time:        {wall_secs:.1f}s")
    if seq_total > 0:
        print(f"  Speedup:          {seq_total / wall_secs:.1f}x")
    print(f"{'='*60}\n")

    return results


def _get_trace(_all_traces, name):
    """Extract a trace from the master dict, re-raising stored exceptions."""
    result = _all_traces[name]
    if isinstance(result, Exception):
        raise result
    return result


@pytest.fixture(scope="session")
def java_trace(_all_traces):
    return _get_trace(_all_traces, "java_trace")


@pytest.fixture(scope="session")
def walk_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "walk_patrol_trace")


@pytest.fixture(scope="session")
def run_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "run_patrol_trace")


@pytest.fixture(scope="session")
def prone_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "prone_patrol_trace")


@pytest.fixture(scope="session")
def firing_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "firing_patrol_trace")


@pytest.fixture(scope="session")
def damaged_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "damaged_patrol_trace")


@pytest.fixture(scope="session")
def heated_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "heated_patrol_trace")


@pytest.fixture(scope="session")
def weapons_damaged_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "weapons_damaged_patrol_trace")


@pytest.fixture(scope="session")
def gyro_destroyed_trace(_all_traces):
    return _get_trace(_all_traces, "gyro_destroyed_trace")


@pytest.fixture(scope="session")
def hip_damaged_trace(_all_traces):
    return _get_trace(_all_traces, "hip_damaged_trace")


@pytest.fixture(scope="session")
def shutdown_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "shutdown_patrol_trace")


@pytest.fixture(scope="session")
def mountain_walk_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "mountain_walk_patrol_trace")


@pytest.fixture(scope="session")
def mountain_run_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "mountain_run_patrol_trace")


@pytest.fixture(scope="session")
def mountain_damaged_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "mountain_damaged_patrol_trace")


@pytest.fixture(scope="session")
def jr7d_walk_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "jr7d_walk_patrol_trace")


@pytest.fixture(scope="session")
def jr7d_heated_trace(_all_traces):
    return _get_trace(_all_traces, "jr7d_heated_trace")


@pytest.fixture(scope="session")
def jr7d_jump_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "jr7d_jump_patrol_trace")


@pytest.fixture(scope="session")
def downtown_walk_trace(_all_traces):
    return _get_trace(_all_traces, "downtown_walk_trace")


@pytest.fixture(scope="session")
def downtown_damaged_trace(_all_traces):
    return _get_trace(_all_traces, "downtown_damaged_trace")


@pytest.fixture(scope="session")
def downtown_building_trace(_all_traces):
    return _get_trace(_all_traces, "downtown_building_trace")
