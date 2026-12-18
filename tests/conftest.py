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


def _default_los_cache_dir() -> None:
    """The test session's line-of-sight table cache (``los.cached_table_arrays``)
    goes to a per-user directory under the system temp dir unless
    ``MEGAMEK_LOS_CACHE_DIR`` is set: shared by the xdist workers and kept
    between runs (the 16x17 and larger boards stay warm), but never in the
    user's ``~/.cache``, which the suite would otherwise fill with one table
    set per source fingerprint (every edit to ``los.py`` / ``board.py`` /
    ``elevation.py``); older fingerprints there are pruned after a week."""
    import os
    import tempfile
    os.environ.setdefault(
        "MEGAMEK_LOS_CACHE_DIR",
        os.path.join(tempfile.gettempdir(), f"megamek-gym-los-test-{os.getuid()}"))


def pytest_configure(config):
    """Every process: the test LOS cache directory (``_default_los_cache_dir``).
    On an xdist worker: one torch thread, in this process and in the trainer /
    eval subprocesses the tests start. With -n auto every worker is a process
    already; torch's default pool (one thread per physical core) in each of
    them, and a trainer subprocess taking half the logical CPUs
    (``resources.torch_threads``), oversubscribed the machine: the 12 s
    ``test_final_checkpoint_written_off_save_boundary`` took 148 s in the suite
    (measured 2026-12-15). Tests that need another value pass it explicitly or
    ``monkeypatch.delenv`` it (``test_train_queue.py``)."""
    _default_los_cache_dir()
    if not hasattr(config, "workerinput"):
        return
    import os
    os.environ.setdefault("MEGAMEK_TORCH_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


_TESTS_DIR = __import__("os").path.dirname(__import__("os").path.abspath(__file__))


def _release_test_caches(keep=None) -> int:
    """Clear the ``functools.lru_cache`` functions of every imported test
    module (a module under ``tests/``, under either of its import names) but
    *keep*, then return the memory to the system. Returns the entries cleared.

    Test modules cache their stored Java decision sets and what they replay
    from them for the module's life (``_fixture``, ``_paired``, ...); on an
    xdist worker that life was the session's, so each worker kept every set
    it had touched: ``test_princess_rank_terms_terrain.py`` alone holds
    1.3 GB, and the default ``-n 6`` suite peaked at 11.3 GB in a 9 GB cap
    (T-592, measured 2026-12-16)."""
    import gc
    import os
    import sys
    cleared = 0
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None) or ""
        if mod is keep or not f or os.path.dirname(os.path.abspath(f)) != _TESTS_DIR:
            continue
        for obj in list(vars(mod).values()):
            if getattr(obj, "__module__", None) == mod.__name__ and hasattr(obj, "cache_clear") \
                    and hasattr(obj, "cache_info"):
                n = obj.cache_info().currsize
                if n:
                    obj.cache_clear()
                    cleared += n
    if cleared:
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass
    return cleared


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    """When a worker leaves a test module (the next test is in another one, or
    there is none), the test modules' caches are released
    (`_release_test_caches`). xdist hands each worker a module's tests in one
    contiguous run, so a module's sets are loaded once per worker as before."""
    mod = getattr(item, "module", None)
    nxt = getattr(nextitem, "module", None) if nextitem is not None else None
    if mod is not None and nxt is not mod:
        _release_test_caches(keep=nxt)


def pytest_report_header(config):
    """Which form of the movement search the session runs. A stale compiled
    pathfinder (``movement.py`` / ``board.py`` edited without
    ``tools/build_pathfind.py``) falls back to the Python body, and the unit
    suite then runs slower; this line says so up front (shown without ``-q``)."""
    try:
        from megamek_gym.run_records import pathfind_info
        info = pathfind_info()
    except Exception as exc:  # noqa: BLE001 -- a header never fails the session
        return f"pathfinder: unknown ({exc!r})"
    if info.get("form") == "compiled":
        return f"pathfinder: compiled ({info.get('fingerprint')})"
    return (f"pathfinder: {info.get('form')} -- {info.get('reason')}: every sim test runs the "
            "Python body, slower (a stale build: `poetry run python tools/build_pathfind.py`)")

MOUNTAIN_BOARD = "Map Set 3/16x17 Desert Mountain 2"
BF2_BOARD = "Map Set 6/16x17 BattleForce 2"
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

def _make_move_validation_callback(board, rl_template, opponent_template, results_out):
    """Build an on_observation callback that validates sim moves via Java.

    Args:
        board: Board object for sim move enumeration.
        rl_template: RL unit template name.
        opponent_template: Opponent unit template name.
        results_out: Mutable list to append MoveValidationStep results to.
    """
    from megamek_gym.sim.movement import enumerate_moves
    from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit
    from tests.sim_validation.test_legal_moves import _match_template, send_validate_moves

    def on_obs(sock, reader, obs, step_idx):
        if obs.get("terminated") or obs.get("truncated"):
            return
        legal_moves = obs.get("legal_moves")
        if not legal_moves:
            return

        active_id = obs.get("active_entity_id", -1)
        for u in obs.get("units", []):
            if u.get("id") == active_id:
                owner = u.get("owner", -1)
                break
        else:
            return

        java_unit = extract_unit_state(obs, owner)
        if java_unit is None:
            return
        if java_unit.get("mp_used", 0) > 0:
            return

        active_template = _match_template(java_unit, rl_template, opponent_template)
        sim_unit = reconstruct_unit(java_unit, active_template)

        sim_enemy = None
        for u in obs.get("units", []):
            if u.get("owner") != owner and u.get("crit_state") is not None:
                enemy_template = _match_template(u, rl_template, opponent_template)
                sim_enemy = reconstruct_unit(u, enemy_template)
                break

        sim_moves = enumerate_moves(sim_unit, board, enemy=sim_enemy)
        if not sim_moves:
            return

        xyf_set = {(m["dest_x"], m["dest_y"], m["facing"]) for m in sim_moves}
        xyf_list = sorted(xyf_set)

        results = send_validate_moves(sock, reader, xyf_list)

        from tests.sim_validation.dual_collector import MoveValidationStep
        illegal = []
        for (x, y, f), r in zip(xyf_list, results):
            if not r.get("legal", False):
                illegal.append(
                    f"({x},{y},f={f}) reachable={r.get('reachable')} "
                    f"mp={r.get('mp_used')} type={r.get('move_type')}"
                )
        results_out.append(MoveValidationStep(
            step_idx=step_idx, total_moves=len(xyf_list), illegal=illegal,
        ))

    return on_obs


def _collect_with_validation(sim_board, rl_template, opponent_template, **kwargs):
    """Wrapper around collect_dual_game_trace that adds inline move validation."""
    from tests.sim_validation.dual_collector import collect_dual_game_trace

    validation_results = []
    callback = _make_move_validation_callback(
        sim_board, rl_template, opponent_template, validation_results,
    )
    trace = collect_dual_game_trace(on_observation=callback, **kwargs)
    trace.move_validation = validation_results
    return trace


def _build_trace_tasks(megamek_dir, base_port, max_rounds, random_actions, rng_seed=-1):
    """Build dict of name -> callable for all trace collections."""
    from functools import partial
    from tests.sim_validation.collector import collect_game_trace, random_action_fn
    from tests.sim_validation.dual_collector import (
        collect_dual_game_trace as _collect_dual,
        collect_position_probes as _collect_probes,
        FIRING_WAYPOINTS_A, FIRING_WAYPOINTS_B,
    )
    # Bind rng_seed so every trace call gets it without repeating the kwarg
    collect_dual_game_trace = partial(_collect_dual, rng_seed=rng_seed)
    # Single-bot games against the real Princess whose tests assert coverage
    # floors (an order, an attack kind, a roll seen at least once): unseeded,
    # a floor fails by chance (one_v_two_trace, 2026-11-26: six rounds, the RL
    # unit lost every initiative roll). Pinned unless --rng-seed is given, as
    # preta_heated_trace; seed 1 covers every floor.
    PINNED_SEED = 1

    # Java's Princess is not reproducible even seeded (tests/sim_validation/
    # coverage.py: identity hashes break her path-ranking ties), so a pinned
    # seed does not make a coverage floor hold. A covered fixture plays seeded
    # games on a fixed sequence (from --rng-seed, else its default first seed)
    # until the trace meets its requirement (coverage.REQUIREMENTS), at most
    # COVERAGE_TRIES games, and fails with every seed's shortfall otherwise.
    COVERAGE_TRIES = 6

    def _covered(name, collect_seeded, first_seed=PINNED_SEED, use_cli_seed=True):
        from tests.sim_validation.coverage import collect_until_covered
        start = rng_seed if (rng_seed >= 0 and use_cli_seed) else first_seed
        seeds = range(start, start + COVERAGE_TRIES)
        def run():
            return collect_until_covered(name, collect_seeded, seeds)
        run.collect_seeded = collect_seeded     # the game itself (test_collectors reads its port)
        return run

    # --- Board loading for inline move validation ---
    from pathlib import Path
    from megamek_gym.sim.board import BOARD, Board

    def _load_board(board_name):
        board_path = Path(megamek_dir) / "megamek" / "data" / "boards" / (board_name + ".board")
        if board_path.exists():
            return Board.from_file(board_path)
        return BOARD  # fallback to embedded Woodland

    woodland_board = BOARD
    mountain_board = _load_board(MOUNTAIN_BOARD)
    bf2_board = _load_board(BF2_BOARD)
    downtown_board = _load_board(DOWNTOWN_BOARD)

    # Helper: collect a dual trace with inline move validation
    TBT = "Trebuchet TBT-5S"
    JR7D = "Jenner JR7-D"

    def _validated(sim_board, rl_t, opp_t, **kw):
        return _collect_with_validation(sim_board, rl_t, opp_t, rng_seed=rng_seed, **kw)

    tasks = {}

    # 1. java_trace (single-bot, via MegaMekEnv — no move validation callback)
    action_fn = random_action_fn if random_actions else None
    tasks["java_trace"] = _covered("java_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir,
        port=base_port,
        max_rounds=max_rounds,
        action_fn=action_fn,
        rng_seed=seed,
    ))

    # 2. walk_patrol_trace
    tasks["walk_patrol_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 1,
        max_rounds=15, movement_mode="walk",
    )

    # 3. run_patrol_trace
    tasks["run_patrol_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 2,
        max_rounds=15, movement_mode="run",
    )

    # 4. prone_patrol_trace
    tasks["prone_patrol_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 3,
        max_rounds=15, movement_mode="walk",
        initial_state={"entities": [{"owner": 0, "prone": True}]},
    )

    # 5. firing_patrol_trace
    tasks["firing_patrol_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 4,
        max_rounds=15, movement_mode="walk",
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
    )

    # 6. damaged_patrol_trace
    tasks["damaged_patrol_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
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

    # 7. heated_patrol_trace — seeded until a hit lands before the last
    # observation (coverage.heated_patrol): an ammo explosion can end the game in
    # the first exchange, with every hit in the terminal VICTORY observation.
    tasks["heated_patrol_trace"] = _covered("heated_patrol_trace", lambda seed: _collect_with_validation(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 6,
        max_rounds=15, movement_mode="walk",
        firing_strategy="naive",
        initial_state={"entities": [{"owner": 0, "heat": 15}]},
        rng_seed=seed,
    ))

    # 8. weapons_damaged_patrol_trace
    tasks["weapons_damaged_patrol_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 7,
        max_rounds=15, movement_mode="walk",
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [{"owner": 0, "weapons_destroyed": [0, 2]}]},
    )

    # 9. gyro_destroyed_trace
    tasks["gyro_destroyed_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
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
    tasks["hip_damaged_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 9,
        max_rounds=15, movement_mode="walk",
        initial_state={"entities": [
            {"owner": 0,
             "crit_state": {"right_leg": {"hip_hits": 1}}},
        ]},
    )

    # 11. shutdown_patrol_trace
    tasks["shutdown_patrol_trace"] = lambda: _validated(
        woodland_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 10,
        max_rounds=15, movement_mode="walk",
        firing_strategy="none",
        initial_state={"entities": [
            {"owner": 0, "heat": 35},
        ]},
    )

    # --- Mountain map (Desert Mountain 2) traces ---

    # 12. mountain_walk_patrol_trace
    tasks["mountain_walk_patrol_trace"] = lambda: _validated(
        mountain_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 11,
        max_rounds=15, movement_mode="walk",
        board=MOUNTAIN_BOARD,
    )

    # 13. mountain_run_patrol_trace
    tasks["mountain_run_patrol_trace"] = lambda: _validated(
        mountain_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 12,
        max_rounds=15, movement_mode="run",
        board=MOUNTAIN_BOARD,
    )

    # 14. mountain_damaged_patrol_trace
    tasks["mountain_damaged_patrol_trace"] = lambda: _validated(
        mountain_board, TBT, TBT,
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
    tasks["jr7d_walk_patrol_trace"] = lambda: _validated(
        woodland_board, JR7D, TBT,
        megamek_dir=megamek_dir, port=base_port + 14,
        max_rounds=15, movement_mode="walk",
        rl_unit=JR7D,
        opponent_unit=TBT,
    )

    # 16. jr7d_heated_trace — dual-bot Jenner with injected heat + naive firing
    tasks["jr7d_heated_trace"] = lambda: _validated(
        woodland_board, JR7D, JR7D,
        megamek_dir=megamek_dir, port=base_port + 16,
        max_rounds=15, movement_mode="walk",
        rl_unit=JR7D,
        opponent_unit=JR7D,
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        initial_state={"entities": [{"owner": 0, "heat": 15}]},
    )

    # 16b. preta_heated_trace — dual-bot Preta (11 double heat sinks) with
    # injected heat + naive firing: both PPCs + movement make more heat per
    # round than the sink *count*, so the trace separates capacity 22 from 11.
    # Pinned RNG seed (unless --rng-seed is given) so the firing rounds repeat.
    PRETA = "Preta C-PRT-O Invictus"
    tasks["preta_heated_trace"] = lambda: _collect_with_validation(
        woodland_board, PRETA, PRETA,
        megamek_dir=megamek_dir, port=base_port + 31,
        max_rounds=12, movement_mode="walk",
        rl_unit=PRETA,
        opponent_unit=PRETA,
        waypoints_a=FIRING_WAYPOINTS_A,
        waypoints_b=FIRING_WAYPOINTS_B,
        firing_strategy="naive",
        rng_seed=rng_seed if rng_seed >= 0 else 1,
        initial_state={"entities": [{"owner": 0, "heat": 15}]},
    )

    # 16c. heat_sink_units — the pristine Java unit dict of every sim unit
    # (three two-round dual games, two units each, no firing) for the heat-sink count /
    # capacity comparison. Returns {unit name: Java unit dict}.
    def _heat_sink_units():
        from megamek_gym.sim.unit import UNIT_TEMPLATES
        names = sorted(UNIT_TEMPLATES)
        units = {}
        for i in range(0, len(names), 2):
            a, b = names[i], names[min(i + 1, len(names) - 1)]
            trace = collect_dual_game_trace(
                megamek_dir=megamek_dir, port=base_port + 46 + i // 2,
                max_rounds=2, movement_mode="walk",
                rl_unit=a, opponent_unit=b, firing_strategy="none",
            )
            first = next(st.raw_obs for st in trace.steps if st.raw_obs.get("units"))
            for u in first["units"]:
                units[f"{u.get('chassis')} {u.get('model')}"] = u
        return units

    tasks["heat_sink_units"] = _heat_sink_units

    # 17. jr7d_jump_patrol_trace — Jenner jumps every turn
    tasks["jr7d_jump_patrol_trace"] = lambda: _validated(
        woodland_board, JR7D, TBT,
        megamek_dir=megamek_dir, port=base_port + 17,
        max_rounds=15, movement_mode="jump",
        rl_unit=JR7D,
        opponent_unit=TBT,
        firing_strategy="none",
    )

    # --- BattleForce 2 board traces ---

    # 21. bf2_walk_trace — Trebuchet walking on BattleForce 2 (water, bridges)
    tasks["bf2_walk_trace"] = lambda: _validated(
        bf2_board, TBT, TBT,
        megamek_dir=megamek_dir, port=base_port + 21,
        max_rounds=15, movement_mode="walk",
        board=BF2_BOARD,
    )

    # --- Downtown (City) board position probes ---

    # Downtown deploy coords: (14,1) is a building hex, so use clear hexes.
    # North: (13,1), South: (1,15) — both clear terrain on Downtown board.
    DT_NORTH = (13, 1)
    DT_SOUTH = (1, 15)

    downtown_positions = _all_board_positions(downtown_board)

    # 18. downtown_trebuchet_probes — all hexes, Trebuchet (50t, can't enter buildings)
    tasks["downtown_trebuchet_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 18,
        rl_unit=TBT, opponent_unit=TBT,
        board=DOWNTOWN_BOARD,
        rl_fixed_coords=DT_NORTH,
        opponent_fixed_coords=DT_SOUTH,
        positions=downtown_positions,
        rng_seed=rng_seed,
    )

    # 19. downtown_damaged_trace — Trebuchet with reduced armor + naive firing on downtown
    tasks["downtown_damaged_trace"] = lambda: _validated(
        downtown_board, TBT, TBT,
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

    # 20. downtown_jenner_probes — all hexes, Jenner (35t, can enter short buildings)
    tasks["downtown_jenner_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 20,
        rl_unit=JR7D, opponent_unit=JR7D,
        board=DOWNTOWN_BOARD,
        rl_fixed_coords=DT_NORTH,
        opponent_fixed_coords=DT_SOUTH,
        positions=downtown_positions,
        rng_seed=rng_seed,
    )

    # --- Programmatic position probes (all hexes on board) ---

    LCT = "Locust LCT-1V"

    # Deploy coords per board (all verified clear terrain at elev=0)
    BF2_NORTH = (0, 0)
    BF2_SOUTH = (15, 16)
    MTN_NORTH = (0, 0)
    MTN_SOUTH = (15, 16)
    WL_NORTH = (14, 1)
    WL_SOUTH = (1, 15)

    bf2_positions = _all_board_positions(bf2_board)
    mountain_positions = _all_board_positions(mountain_board)
    woodland_positions = _all_board_positions(woodland_board)

    # 22. bf2_trebuchet_probes — Trebuchet (50t) on BattleForce 2 (bridge blocked)
    tasks["bf2_trebuchet_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 22,
        rl_unit=TBT, opponent_unit=TBT,
        board=BF2_BOARD,
        rl_fixed_coords=BF2_NORTH,
        opponent_fixed_coords=BF2_SOUTH,
        positions=bf2_positions,
        rng_seed=rng_seed,
    )

    # 23. bf2_jenner_probes — Jenner (35t, jump) on BattleForce 2 (bridge allowed)
    tasks["bf2_jenner_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 23,
        rl_unit=JR7D, opponent_unit=JR7D,
        board=BF2_BOARD,
        rl_fixed_coords=BF2_NORTH,
        opponent_fixed_coords=BF2_SOUTH,
        positions=bf2_positions,
        rng_seed=rng_seed,
    )

    # 24. bf2_locust_probes — Locust (20t, walk 8/run 12) on BattleForce 2 (bridge allowed)
    tasks["bf2_locust_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 24,
        rl_unit=LCT, opponent_unit=LCT,
        board=BF2_BOARD,
        rl_fixed_coords=BF2_NORTH,
        opponent_fixed_coords=BF2_SOUTH,
        positions=bf2_positions,
        rng_seed=rng_seed,
    )

    # 123-125. ultra_rough_* — legal moves of three units probed on every hex
    # within two of BattleForce 2 (10,11), the board's one ultra-rough hex
    # (rough:2, 2 MP extra: Terrain.java:556-564), facings 0 and 3
    # (tests/test_val_bf2.py::TestUltraRough). Pinned seed (no dice are rolled).
    from tests.sim_validation.dual_collector import ULTRA_ROUGH_HEX, ULTRA_ROUGH_UNITS
    ur_positions = [
        {"x": x, "y": y, "facing": f, "desc": f"({x},{y},f={f})"}
        for x in range(bf2_board.width) for y in range(bf2_board.height)
        if bf2_board.hex_distance(x, y, *ULTRA_ROUGH_HEX) <= 2 for f in (0, 3)
    ]
    for k, (name, unit) in enumerate(ULTRA_ROUGH_UNITS.items()):
        tasks[name] = partial(
            _collect_probes, megamek_dir=megamek_dir, port=base_port + 123 + k,
            rl_unit=unit, opponent_unit=unit, board=BF2_BOARD,
            rl_fixed_coords=BF2_NORTH, opponent_fixed_coords=BF2_SOUTH,
            positions=ur_positions, rng_seed=rng_seed if rng_seed >= 0 else 1)

    # 24b. Damaged / small-cockpit units beside BattleForce 2's water: the RL
    # list's fall tolerance (0.3) on Java's base piloting roll. The crit_state
    # goes to the server's copy too (crit_state_on_server), as damage from an
    # earlier phase. Positions: dry hexes within 2 of depth-1+ water.
    bf2_wet_positions = [
        {"x": x, "y": y, "facing": 3, "desc": f"({x},{y})"}
        for y in range(bf2_board.height) for x in range(bf2_board.width)
        if not bf2_board.water_depth(x, y) and not bf2_board.has_bridge(x, y)
        and any(bf2_board.water_depth(wx, wy) and not bf2_board.has_bridge(wx, wy)
                and bf2_board.hex_distance(x, y, wx, wy) <= 2
                for wy in range(bf2_board.height) for wx in range(bf2_board.width))
    ]
    for off, name, unit, crit in (
            (140, "bf2_gyro_probes", TBT, {"gyro_hits": 1}),
            (141, "bf2_hip_probes", TBT, {"right_leg": {"hip_hits": 1}}),
            (142, "bf2_preta_probes", "Preta C-PRT-O Invictus", None)):
        tasks[name] = partial(
            _collect_probes, megamek_dir=megamek_dir, port=base_port + off,
            rl_unit=unit, opponent_unit=unit, board=BF2_BOARD,
            rl_fixed_coords=BF2_NORTH, opponent_fixed_coords=BF2_SOUTH,
            positions=bf2_wet_positions, rng_seed=rng_seed,
            extra_state=({"crit_state": crit, "crit_state_on_server": True} if crit else None))

    # 143-144. urbie_water_* — the UrbanMech (jump 2) in and beside water: no
    # jump from depth 2 (tests/test_val_water_jump.py; the Jenner's are the
    # downtown / bf2 Jenner probes). Downtown: every hex within one of its
    # depth-2 (7,8) and depth-1 (7,7), all six facings; BattleForce 2: every
    # water hex (the bridge deck included) and every hex beside one. Pinned
    # seed (no dice are rolled).
    def _near_water(board, hexes=None, reach=1):
        wet = hexes or [(x, y) for x in range(board.width) for y in range(board.height)
                        if board.water_depth(x, y) or board.has_bridge(x, y)]
        return [(x, y) for y in range(board.height) for x in range(board.width)
                if any(board.hex_distance(x, y, wx, wy) <= reach for wx, wy in wet)]
    for off, name, board_name, board, coords, hexes, facings in (
            (143, "urbie_water_downtown_probes", DOWNTOWN_BOARD, downtown_board,
             (DT_NORTH, DT_SOUTH), [(7, 8), (7, 7)], range(6)),
            (144, "urbie_water_bf2_probes", BF2_BOARD, bf2_board,
             (BF2_NORTH, BF2_SOUTH), None, (3,))):
        tasks[name] = partial(
            _collect_probes, megamek_dir=megamek_dir, port=base_port + off,
            rl_unit="UrbanMech UM-R60", opponent_unit="UrbanMech UM-R60", board=board_name,
            rl_fixed_coords=coords[0], opponent_fixed_coords=coords[1],
            positions=[{"x": x, "y": y, "facing": f, "desc": f"({x},{y},f={f})"}
                       for x, y in _near_water(board, hexes) for f in facings],
            rng_seed=rng_seed if rng_seed >= 0 else 1)

    # 25. mountain_trebuchet_probes — Trebuchet on Desert Mountain 2 (cliffs, rough)
    tasks["mountain_trebuchet_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 25,
        rl_unit=TBT, opponent_unit=TBT,
        board=MOUNTAIN_BOARD,
        rl_fixed_coords=MTN_NORTH,
        opponent_fixed_coords=MTN_SOUTH,
        positions=mountain_positions,
        rng_seed=rng_seed,
    )

    # 26. mountain_jenner_probes — Jenner on Desert Mountain 2 (jump over cliffs)
    tasks["mountain_jenner_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 26,
        rl_unit=JR7D, opponent_unit=JR7D,
        board=MOUNTAIN_BOARD,
        rl_fixed_coords=MTN_NORTH,
        opponent_fixed_coords=MTN_SOUTH,
        positions=mountain_positions,
        rng_seed=rng_seed,
    )

    # 27. woodland_trebuchet_probes — Trebuchet on Woodland (woods, mild elevation)
    tasks["woodland_trebuchet_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 27,
        rl_unit=TBT, opponent_unit=TBT,
        board="Map Set 6/16x17 Woodland",
        rl_fixed_coords=WL_NORTH,
        opponent_fixed_coords=WL_SOUTH,
        positions=woodland_positions,
        rng_seed=rng_seed,
    )

    # 28. woodland_jenner_probes — Jenner on Woodland (jump ignores terrain cost)
    tasks["woodland_jenner_probes"] = lambda: _collect_probes(
        megamek_dir=megamek_dir, port=base_port + 28,
        rl_unit=JR7D, opponent_unit=JR7D,
        board="Map Set 6/16x17 Woodland",
        rl_fixed_coords=WL_NORTH,
        opponent_fixed_coords=WL_SOUTH,
        positions=woodland_positions,
        rng_seed=rng_seed,
    )

    # 30. roll_log_trace — single-bot vs Princess with naive RL firing.
    # Princess reliably closes to weapon range (unlike scripted dual-bot
    # waypoint patrols, which can end quietly at some seeds), so weapon
    # attacks and hit-location rolls occur across seeds. All the RL unit's
    # body armor is zeroed (head kept): every Princess body hit deals
    # internal damage and rolls a crit determination, while full internals
    # keep locations alive. Princess keeps full armor — a crippled Princess
    # triggers Forced Withdrawal and flees the board, ending the game in
    # ~3 rounds.
    tasks["roll_log_trace"] = _covered("roll_log_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir,
        port=base_port + 30,
        max_rounds=20,
        rl_unit=TBT,
        opponent_unit=TBT,
        firing_strategy="naive",
        initial_state={"entities": [
            {"owner": 0, "armor": {"CT": 0, "RT": 0, "LT": 0,
                                   "RA": 0, "LA": 0, "RL": 0, "LL": 0}},
        ]},
        rng_seed=seed,
    ))

    # 29. melee_trace — single-bot vs Princess, adjacent start, Princess weapons
    # destroyed so kicking/punching is her only offense. RL stands still and
    # doesn't fire. Produces physical attacks, kick-table hit locations, and
    # missed-kick PSRs for roll-log validation.
    tasks["melee_trace"] = _covered("melee_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir,
        port=base_port + 29,
        max_rounds=20,
        rl_unit=TBT,
        opponent_unit=TBT,
        rl_fixed_coords=(8, 8),
        opponent_fixed_coords=(8, 9),
        firing_strategy="none",
        initial_state={"entities": [
            {"owner": 1, "weapons_destroyed": [0, 1, 2, 3, 4]},
        ]},
        rng_seed=seed,
    ))

    # --- Ammo bins running low / dry (UrbanMech UM-R60: one AC/10 bin) ---
    #
    # Bins are set with inject_state "ammo" (shots per bin, Entity.getAmmo() order)
    # so a bin empties in the first rounds instead of after ten firing phases. The
    # three duels are dual-bot games in which both units hold their hex
    # (make_hold_action) and fire with Princess's fire control
    # (firing_strategy="princess"), the firing code training games use.
    from tests.sim_validation.dual_collector import make_hold_action
    URBIE = "UrbanMech UM-R60"

    # 32. ammo_empty_trace — 4 hexes apart in the open. Owner 1 has one round: it
    # fires it in round 1 and its AC/10 is dry (and the unit crippled) from round 2
    # on; owner 0 has three and runs dry two rounds later.
    tasks["ammo_empty_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 32,
        max_rounds=7, rl_unit=URBIE, opponent_unit=URBIE,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 12),
        firing_strategy="princess", action_fn=make_hold_action(),
        initial_state={"entities": [{"owner": 0, "ammo": [3]}, {"owner": 1, "ammo": [1]}]},
        rng_seed=rng_seed,
    )

    # 33. ammo_conserve_trace — 11 hexes apart through woods: to-hit 11 for owner 0
    # and 12 for owner 1 once both stand still (12 / 13 in round 1 for a unit that
    # turned). Owner 0 has two rounds, owner 1 four: Princess's ammo conservation
    # lets each fire once and then hold the rest (no TN-11 shot with 1 round left,
    # no TN-12 shot with 3 or fewer).
    tasks["ammo_conserve_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 33,
        max_rounds=6, rl_unit=URBIE, opponent_unit=URBIE,
        rl_fixed_coords=(3, 2), opponent_fixed_coords=(8, 12),
        firing_strategy="princess", action_fn=make_hold_action(),
        initial_state={"entities": [{"owner": 0, "ammo": [2]}, {"owner": 1, "ammo": [4]}]},
        rng_seed=rng_seed,
    )

    # 34. urbie_arc_trace — firing arcs of the all-arm-mounted UrbanMech. Owner 0
    # lies prone facing 2 with the enemy outside its arm arcs unless it could torso
    # twist (a prone mek cannot); owner 1 stands facing 0 with the enemy in the
    # rear-left wedge no +-1 torso twist covers, reachable only by flipping the arms.
    # Seeded until both have three firing phases (coverage.urbie_arcs): an exploded
    # AC/10 bin can end the duel in round 1.
    tasks["urbie_arc_trace"] = _covered("urbie_arc_trace", lambda seed: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 34,
        max_rounds=5, rl_unit=URBIE, opponent_unit=URBIE,
        rl_fixed_coords=(7, 7), opponent_fixed_coords=(9, 5),
        firing_strategy="princess",
        action_fn=make_hold_action(facings={0: 2, 1: 0}, stay_prone=(0,)),
        initial_state={"entities": [{"owner": 0, "prone": True}]},
        rng_seed=seed,
    ))

    # 35. princess_dry_bin_trace — single-bot vs the real Princess, whose AC/10 bin
    # is emptied at the start. The RL unit stands still and does not fire, so there
    # are no combat rolls: what Princess does with a dry bin is the whole game.
    # Forced withdrawal is switched ON here (upstream Princess's default; the harness
    # default is off since 2026-11-25): this fixture pins the real withdrawal.
    tasks["princess_dry_bin_trace"] = _covered("princess_dry_bin_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 35,
        max_rounds=12, rl_unit=URBIE, opponent_unit=URBIE,
        rl_fixed_coords=(8, 6), opponent_fixed_coords=(8, 12),
        firing_strategy="none",
        initial_state={"entities": [{"owner": 1, "ammo": [0]}]},
        rng_seed=seed,
        forced_withdrawal=True,
    ))

    # 36. princess_dry_bin_fights_trace — the same game under the harness default
    # (forced withdrawal off): the crippled Princess closes and attacks, as the
    # sim's does.
    tasks["princess_dry_bin_fights_trace"] = _covered("princess_dry_bin_fights_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 36,
        max_rounds=12, rl_unit=URBIE, opponent_unit=URBIE,
        rl_fixed_coords=(8, 6), opponent_fixed_coords=(8, 12),
        firing_strategy="none",
        initial_state={"entities": [{"owner": 1, "ammo": [0]}]},
        rng_seed=seed,
    ))

    # 183. princess_spot_trace — single-bot vs the real Princess (a Locust; T-340):
    # the RL Trebuchet holds and does not fire, so she closes across the woods and
    # fires or spots every phase. Her attack vector is in roll_log.fire_actions
    # (megamek rl-firectl-dump; without it the first seed is kept and the tests skip).
    tasks["princess_spot_trace"] = _covered("princess_spot_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 183,
        max_rounds=10, rl_unit=TBT, opponent_unit="Locust LCT-1V",
        firing_strategy="none", rng_seed=seed,
    ))

    # 44. preta_weapons_gone_trace — dual-bot Preta mirror, nobody fires. Owner 0
    # loses both PPCs (Java weapon indices 0 and 2; index 1 is the Anti-Missile
    # System, which stays): crippled in Java, since the AMS alone is 2 damage at
    # range 1. Pins Unit.is_crippled() for the one unit whose Java weapon list holds
    # a weapon the sim template keeps as equipment.
    tasks["preta_weapons_gone_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 44,
        max_rounds=3, rl_unit="Preta C-PRT-O Invictus", opponent_unit="Preta C-PRT-O Invictus",
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 12),
        firing_strategy="none", action_fn=make_hold_action(),
        initial_state={"entities": [{"owner": 0, "weapons_destroyed": [0, 2]}]},
        rng_seed=rng_seed,
    )

    # --- 2026-11-25 template / heat / ammo-explosion gaps
    # (docs/experiments/2026-11-25-unit-template-crossval.md) ---
    LCT = "Locust LCT-1V"
    HBK = "Hunchback HBK-4G"

    # 36. standup_heat_trace — two prone Trebuchets at heat 19 (walk MP 5 - 3 = 2,
    # just enough to stand) that stand up in place in round 1.
    tasks["standup_heat_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 40,
        max_rounds=3, rl_unit=TBT, opponent_unit=TBT,
        firing_strategy="none", action_fn=make_hold_action(), rng_seed=1,
        initial_state={"entities": [{"owner": 0, "prone": True, "heat": 19},
                                    {"owner": 1, "prone": True, "heat": 19}]},
    )

    # 37. water_heat_trace — BattleForce 2: a Trebuchet (two sinks per leg) at
    # heat 28 standing in the depth-1 water hex (2,5), a Locust (same) at heat 19
    # on the bridge deck over the depth-1 hex (2,6). Nobody moves or fires.
    tasks["water_heat_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 41,
        max_rounds=3, rl_unit=TBT, opponent_unit=LCT, board=BF2_BOARD,
        firing_strategy="none", action_fn=make_hold_action(),
        initial_state={"entities": [{"owner": 0, "heat": 28, "x": 2, "y": 5},
                                    {"owner": 1, "heat": 19, "x": 2, "y": 6}]},
    )

    # 38. ammo_explosion_trace — Hunchbacks 3 hexes apart, holding. Owner 0 has
    # lost its AC/20 (2 medium lasers + 1 small laser: 13 damage a round at
    # most); owner 1 has no weapons, no left-torso armor and its two AC/20 bins
    # at 1 and 0 rounds, so an explosion is 20 damage: enough for the left torso
    # (12), never for the unit (8 left over against a center torso of 16).
    # Pinned seed: a crit lands on the dry bin and the game goes on; a later crit
    # sets off the loaded bin. Seed 13 (round 3 / round 4) since 2026-12-16 (was 4,
    # whose game has no crit on the dry bin on the new Java's dice; seed-repins entry).
    tasks["ammo_explosion_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 42,
        max_rounds=15, rl_unit=HBK, opponent_unit=HBK,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 11),
        firing_strategy="naive", action_fn=make_hold_action(), rng_seed=13,
        initial_state={"entities": [
            {"owner": 0, "weapons_destroyed": [2]},
            {"owner": 1, "armor": {"LT": 0}, "weapons_destroyed": [0, 1, 2, 3],
             "ammo": [1, 0]},
        ]},
    )

    # 49. get_up_trace — two prone Trebuchets that stand up in place (pinned
    # seed: owner 0 falls twice and is up on its third attempt of round 1, owner 1
    # is up on its first). docs/experiments/2026-11-25-get-up-roll.md. Seed 54
    # since 2026-12-16 (was 3; seeds 1-200 on the new Java: 54 and 192 play the
    # two falls with a pilot hit, from a failed fall-avoid roll; none has seed
    # 3's fall on the head, TestCrewRollRecords's ("damage", "head") floor: T-432).
    tasks["get_up_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 49,
        max_rounds=3, rl_unit=TBT, opponent_unit=TBT,
        firing_strategy="none", action_fn=make_hold_action(), rng_seed=54,
        initial_state={"entities": [{"owner": 0, "prone": True},
                                    {"owner": 1, "prone": True}]},
    )

    # 196. get_up_head_trace — get_up_trace with a gyro hit from an earlier
    # phase on both Trebuchets (inject_state crit_state gyro_hits 1 on the
    # server's copy: +3 to stand), so they fall again and again; a fall lands on
    # the head (TestCrewRollRecords's ("damage", "head") floor, T-432: no seed of
    # 1-200 plays get_up_trace's own head fall on the new Java). Seed 7 (of
    # 1-24: 7, 12, 15, 17 fall on the head; 7 also meets get_up_trace's floors).
    tasks["get_up_head_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 196,
        max_rounds=3, rl_unit=TBT, opponent_unit=TBT,
        firing_strategy="none", action_fn=make_hold_action(), rng_seed=7,
        initial_state={"entities": [
            {"owner": o, "prone": True, "crit_state": {"gyro_hits": 1},
             "crit_state_on_server": True} for o in (0, 1)]},
    )

    # 50. ammo_ejection_trace — ammo_explosion_trace at another pinned seed: the
    # loaded bin explodes while the left torso still has structure, so the
    # center torso survives the 20 points and the unit is lost to the ejection
    # alone. Seed 132 since 2026-12-16 (was 2; seeds 1-160 on the new Java: none
    # repeats seed 2's center torso exactly, 132 is the first that leaves it 3
    # structure with two engine hits; seed-repins entry).
    tasks["ammo_ejection_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 50,
        max_rounds=15, rl_unit=HBK, opponent_unit=HBK,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 11),
        firing_strategy="naive", action_fn=make_hold_action(), rng_seed=132,
        initial_state={"entities": [
            {"owner": 0, "weapons_destroyed": [2]},
            {"owner": 1, "armor": {"LT": 0}, "weapons_destroyed": [0, 1, 2, 3],
             "ammo": [1, 0]},
        ]},
    )

    # 51-55. Duels behind the 2026-11-25 critical-hit / location-loss rules
    # (docs/experiments/2026-11-25-get-up-roll.md). A Hunchback without its AC/20
    # (owner 0) shoots a disarmed victim (owner 1) that holds still; pinned seeds.
    def _victim_duel(port, victim, seed, victim_state, rounds=15, firing="naive",
                     attacker_state=None):
        return collect_dual_game_trace(
            megamek_dir=megamek_dir, port=port, max_rounds=rounds,
            rl_unit=HBK, opponent_unit=victim,
            rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 11),
            firing_strategy=firing, action_fn=make_hold_action(), rng_seed=seed,
            initial_state={"entities": [
                dict(owner=0, **(attacker_state or {"weapons_destroyed": [2]})),
                dict(owner=1, **victim_state)]},
        )

    PRETA_NAME = "Preta C-PRT-O Invictus"
    # Preta with an armorless left torso: crits on the AMS and its ammo bin (CASE:
    # no ejection), the torso and arm go, 2 engine hits, a third ends it.
    # Seed 2 since 2026-12-16 (was 4: on the new Java's dice its torso is lost
    # before the bin is hit; seed-repins entry).
    tasks["preta_case_trace"] = lambda: _victim_duel(
        base_port + 51, PRETA_NAME, 2,
        {"armor": {"LT": 0}, "weapons_destroyed": [0, 2]})
    # Trebuchet whose side torsos have 1 internal left and dry bins: heat-sink and
    # SRM crits (a second hit on the SRM), both torsos and arms lost with their sinks.
    # Seed 1 since 2026-12-16 (was 2: no repeat hit on the new Java's dice; seed-repins entry).
    tasks["trebuchet_torso_trace"] = lambda: _victim_duel(
        base_port + 52, TBT, 1,
        {"armor": {"LT": 0, "RT": 0}, "internal": {"LT": 1, "RT": 1},
         "weapons_destroyed": [0, 1, 2, 3, 4], "ammo": [0, 0]})
    # The same duel at seed 10: in round 5 a critical 12 blows off the right leg
    # (its two sinks missing, still dissipating) and the right torso is destroyed
    # (two sinks lost): Java 4 destroyed / capacity 14 (tohit-floor-and-missing-sinks entry).
    tasks["trebuchet_blown_off_trace"] = lambda: _victim_duel(
        base_port + 66, TBT, 10,
        {"armor": {"LT": 0, "RT": 0}, "internal": {"LT": 1, "RT": 1},
         "weapons_destroyed": [0, 1, 2, 3, 4], "ammo": [0, 0]})
    # Jenner, same setup: the right torso takes two jump jets with it.
    # Seed 5 since 2026-12-16 (was 2: no repeat hit, jets lost before the torso
    # on the new Java's dice; seed-repins entry).
    tasks["jenner_torso_trace"] = lambda: _victim_duel(
        base_port + 53, JR7D, 5,
        {"armor": {"LT": 0, "RT": 0}, "internal": {"LT": 1, "RT": 1},
         "weapons_destroyed": [0, 1, 2, 3, 4], "ammo": [0]})
    # Heat cook-off: nobody fires; the victim starts hot enough to roll for an
    # ammo explosion at heat 33 (explodes on 7-, which the pinned seed rolls).
    tasks["preta_cookoff_trace"] = lambda: _victim_duel(
        base_port + 54, PRETA_NAME, 1, {"heat": 55}, rounds=3, firing="none",
        attacker_state={"heat": 0})
    tasks["hunchback_cookoff_trace"] = lambda: _victim_duel(
        base_port + 55, HBK, 1, {"heat": 46}, rounds=3, firing="none",
        attacker_state={"heat": 0})

    # 56. jenner_fire_after_move_trace — Princess's fire control after moving:
    # two cold Jenners (capacity 10, 15 heat of weapons) 3 hexes apart; owner 1
    # jumps to a hex 2-3 away facing the enemy, owner 0 turns in place (a walk).
    def _jump_or_hold():
        from megamek_gym.sim.princess import _hex_direction
        hold = make_hold_action()

        def action(obs, owner, legal_moves):
            if owner != 1:
                return hold(obs, owner, legal_moves)
            me = next(u for u in obs["units"] if u["owner"] == 1)
            enemy = next(u for u in obs["units"] if u["owner"] == 0)
            best = None
            for m in legal_moves:
                if (not m.get("jumping") or not m.get("has_los", True)
                        or m.get("java_dist_to_enemy") not in (2, 3)
                        or (m["dest_x"], m["dest_y"]) == (me["x"], me["y"])
                        or m["facing"] != _hex_direction(
                            m["dest_x"], m["dest_y"], enemy["x"], enemy["y"])):
                    continue
                key = (m["mp_used"], m["index"])
                if best is None or key < best[0]:
                    best = (key, m)
            return best[1]["index"] if best else hold(obs, owner, legal_moves)
        return action

    tasks["jenner_fire_after_move_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 56, max_rounds=3,
        rl_unit=JR7D, opponent_unit=JR7D,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 11),
        firing_strategy="princess", action_fn=_jump_or_hold(), rng_seed=1,
    )

    # 57. water_fall_trace — get_up_trace in depth-1 water: two prone Jenners on
    # the BattleForce 2 water hexes (2,5) and (2,4); pinned seed: owner 0 falls
    # twice trying to stand (2 damage each: fall damage is halved in water).
    # Seed 54 since 2026-12-16 (was 1; seeds 1-200 on the new Java: 54 and 192
    # fall twice; seed-repins entry).
    tasks["water_fall_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 57,
        max_rounds=4, rl_unit=JR7D, opponent_unit=JR7D, board=BF2_BOARD,
        firing_strategy="none", action_fn=make_hold_action(), rng_seed=54,
        initial_state={"entities": [{"owner": 0, "prone": True, "x": 2, "y": 5},
                                    {"owner": 1, "prone": True, "x": 2, "y": 4}]},
    )

    # 138. water_entry_trace — a Hunchback (owner 0) walks into depth-1 water
    # on BattleForce 2 and out again, round after round: the water-entry
    # piloting roll (Entity.checkWaterMove: base - 1 at depth 1;
    # tests/test_val_pilot.py::TestWaterEntryTarget). Pinned seed.
    from tests.sim_validation.dual_collector import make_wade_action
    tasks["water_entry_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 138,
        max_rounds=6, rl_unit="Hunchback HBK-4G", opponent_unit="Hunchback HBK-4G", board=BF2_BOARD,
        rl_fixed_coords=(3, 15), opponent_fixed_coords=(12, 2),
        firing_strategy="none", action_fn=make_wade_action(bf2_board), rng_seed=1,
    )

    # 139. hot_kill_trace — a Hunchback (owner 0) at heat 27 kills a glass
    # Hunchback without weapons in round 1's firing phase; Java plays the round
    # out (victory is checked in the END phase, TWPhaseEndManager END): the
    # survivor's heat phase, shutdown roll included, is in the terminal
    # observation (tests/test_val_pilot.py::TestGameEndPhase). Pinned seed: the
    # shutdown roll fails (2 < 4). Heat 27 and seed 12 since the merged Java's
    # kill valuation (T-339): one medium laser does the kill, heat 17 at the
    # heat phase (heat 20 left it under 14, no heat check).
    _GLASS = {"armor": {k: 0 for k in ("HD", "CT", "LT", "RT", "LA", "RA", "LL", "RL")},
              "internal": {"CT": 3, "LT": 2, "RT": 2}}
    tasks["hot_kill_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 139,
        max_rounds=3, rl_unit="Hunchback HBK-4G", opponent_unit="Hunchback HBK-4G",
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 11),
        firing_strategy="princess", action_fn=make_hold_action(), rng_seed=12,
        initial_state={"entities": [{"owner": 0, "heat": 27},
                                    dict(owner=1, weapons_destroyed=[0, 1, 2, 3], **_GLASS)]},
    )

    # 58-65. fire_plan_* — Princess's fire control, phase by phase (see
    # tests/sim_validation/fire_plan.py): seeded random walks at 1-9 hexes with
    # line of sight, both units held at a heat level by re-injection every round.
    # Seeds are pinned unless --rng-seed is given, then derived from it.
    from tests.sim_validation.fire_plan import FIRE_PLAN_FIXTURES, collect_fire_plan_trace
    for k, (name, spec) in enumerate(FIRE_PLAN_FIXTURES.items()):
        seed = spec["seed"] if rng_seed == -1 else rng_seed * 100 + k
        tasks[name] = partial(
            collect_fire_plan_trace, megamek_dir, base_port + spec.get("port", 58 + k),
            spec["rl"], spec["opp"], seed, spec["facing"], spec["heat"],
            spec["damage"], spec.get("rounds", 8), spec.get("ammo"))

    # 70-79, 83-87, 131-137, 192-195. exchange_* — hold duels whose firing phases are replayed through
    # the sim on Java's dice (tests/sim_validation/fire_exchange.py). Pinned
    # seeds; --rng-seed plays other games.
    from tests.sim_validation.fire_exchange import (
        FIRE_EXCHANGE_FIXTURES, collect_fire_exchange_trace,
    )
    for k, (name, spec) in enumerate(FIRE_EXCHANGE_FIXTURES.items()):
        seed = spec["seed"] if rng_seed == -1 else rng_seed * 100 + k
        tasks[name] = partial(
            collect_fire_exchange_trace, megamek_dir, base_port + spec.get("port", 70 + k),
            spec["rl"], spec["opp"], seed, spec["dist"], spec["rounds"], spec["state"],
            spec.get("facings"))

    # 160-167. water_* / deck_* — hold duels in and next to water, prone in it,
    # on the bridge deck (tests/test_val_water_cover.py). Seed 1.
    from tests.sim_validation.fire_exchange import WATER_FIXTURES, collect_water_trace
    for k, name in enumerate(WATER_FIXTURES):
        tasks[name] = partial(collect_water_trace, megamek_dir, base_port + 160 + k, name)

    # 90-96. boundary_* — a Locust firing at a Hunchback that turns through the
    # four facings that put the attacker exactly between two hit tables
    # (tests/test_val_fire_exchange.py::TestHitTableBoundary). Pinned seed.
    from tests.sim_validation.fire_exchange import (
        BOUNDARY_FIXTURES, BOUNDARY_SEEDS, collect_boundary_trace,
    )
    for k, (name, (attacker, target)) in enumerate(BOUNDARY_FIXTURES.items()):
        tasks[name] = partial(collect_boundary_trace, megamek_dir, base_port + 90 + k,
                              attacker, target, seed=BOUNDARY_SEEDS.get(name, 1))

    # 150-157. physical_* — the real Princess, every weapon destroyed, kicks and
    # punches an RL unit that stands still with thin armor; its physical phases
    # and falls are replayed through the sim on Java's dice
    # (tests/sim_validation/physical_exchange.py, tests/test_val_physical_exchange.py).
    # Single-bot: seeded games on a fixed sequence until the fixture's floor is met.
    from tests.sim_validation.coverage import collect_until_covered
    from tests.sim_validation.physical_exchange import (
        PHYSICAL_FIXTURES, PHYSICAL_TRIES, collect_physical_trace, physical_port,
        physical_requirement,
    )
    for name in PHYSICAL_FIXTURES:
        seeded = partial(collect_physical_trace, megamek_dir, base_port + physical_port(name), name)

        def _physical(name=name, seeded=seeded):
            start = rng_seed if rng_seed >= 0 else PINNED_SEED
            tries = PHYSICAL_TRIES.get(name, COVERAGE_TRIES)
            return collect_until_covered(name, seeded, range(start, start + tries),
                                         physical_requirement(name))
        _physical.collect_seeded = seeded
        tasks[name] = _physical

    # 80-82. uphill_woods_* — Trebuchets holding on hex pairs whose line runs
    # between hexes, through woods, to a higher target (Woodland): the to-hit
    # numbers of both directions (tests/test_val_fire_plan.py::TestToHitNumbers).
    from tests.sim_validation.fire_plan import UPHILL_WOODS_PAIRS
    for k, (name, (low, high)) in enumerate(UPHILL_WOODS_PAIRS.items()):
        tasks[name] = partial(
            collect_dual_game_trace, megamek_dir=megamek_dir, port=base_port + 80 + k,
            max_rounds=3, rl_unit=TBT, opponent_unit=TBT,
            rl_fixed_coords=low, opponent_fixed_coords=high,
            firing_strategy="princess", action_fn=make_hold_action(), rng_seed=1)

    # 97-98. edge_line_* — Trebuchets holding on hex pairs whose line runs along
    # the board edge (Desert Mountain 2): partial cover and line of sight
    # (tests/test_val_fire_plan.py::TestToHitNumbers).
    from tests.sim_validation.fire_plan import EDGE_LINE_BOARD, EDGE_LINE_PAIRS
    for k, (name, (a, b)) in enumerate(EDGE_LINE_PAIRS.items()):
        tasks[name] = partial(
            collect_dual_game_trace, megamek_dir=megamek_dir, port=base_port + 97 + k,
            max_rounds=3, rl_unit=TBT, opponent_unit=TBT, board=EDGE_LINE_BOARD,
            rl_fixed_coords=a, opponent_fixed_coords=b,
            firing_strategy="princess", action_fn=make_hold_action(), rng_seed=1)

    # 105. one_v_two_trace — single-bot Hunchback holding still against two
    # Princess Locusts: when the RL unit is asked to move in a round it won
    # initiative, both opponents have already moved
    # (tests/test_val_decision_state.py).
    tasks["one_v_two_trace"] = _covered("one_v_two_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 105, max_rounds=12,
        rl_unit="Hunchback HBK-4G",
        opponent_unit=["Locust LCT-1V", "Locust LCT-1V"],
        opponent_fixed_coords=[(1, 15), (5, 15)],
        rng_seed=seed,
    ))

    # 106-108. Destroyed legs (docs/experiments/2026-11-25-leg-rule-removal.md;
    # tests/test_val_leg_loss.py). inject_state "destroy_locations" runs Java's
    # Entity.destroyLocation on the server's copy. Pinned seeds.
    # legged_prone_trace: Hunchbacks 3 hexes apart, both prone, owner 0 without
    # its right leg, owner 1 without either; Princess's fire control. Owner 0
    # stands (TN 10) and takes 20+ damage on one leg (TN 11). Seed 4 since
    # 2026-12-16 (was 1: on the new Java's dice owner 0 never rolls for 20+
    # damage standing; its round-4 explosion took the crew past 6 hits, fixed in
    # docs/experiments/2026-12-18-validation-fixes.md; seed-repins entry).
    tasks["legged_prone_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 106, max_rounds=8,
        rl_unit=HBK, opponent_unit=HBK,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 11),
        firing_strategy="princess", action_fn=make_hold_action(), rng_seed=4,
        initial_state={"entities": [
            {"owner": 0, "prone": True, "destroy_locations": ["RL"]},
            {"owner": 1, "prone": True, "destroy_locations": ["RL", "LL"]}]},
    )
    # legged_standing_trace: Jenners standing on one leg each (owner 0 left,
    # owner 1 right), nobody fires. Both fall at the end of round 1's movement
    # ("leg destroyed", automatic); owner 0 stands in round 2 and stays up on
    # one leg, owner 1 fails every round.
    tasks["legged_standing_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 107, max_rounds=6,
        rl_unit=JR7D, opponent_unit=JR7D,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 12),
        firing_strategy="none", action_fn=make_hold_action(), rng_seed=1,
        initial_state={"entities": [{"owner": 0, "destroy_locations": ["LL"]},
                                    {"owner": 1, "destroy_locations": ["RL"]}]},
    )
    # princess_legged_trace: the real Princess's Hunchback, prone without its
    # left leg from the RL unit's first turn on; the RL Hunchback stands still
    # and does not fire. Single-bot: the dice differ run to run.
    tasks["princess_legged_trace"] = _covered("princess_legged_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 108, max_rounds=6,
        rl_unit=HBK, opponent_unit=HBK,
        rl_fixed_coords=(8, 4), opponent_fixed_coords=(8, 12),
        firing_strategy="none", rng_seed=seed,
        initial_state={"entities": [{"owner": 1, "prone": True, "destroy_locations": ["LL"]}]},
    ))

    # 109. aimed_shot_trace (tests/test_val_combat.py::TestAimedShots): the RL
    # Trebuchet starts at heat 90 with empty bins (no ammo to cook off), shuts
    # down in round 1's heat phase and stays down for rounds (no startup at 30+),
    # and Princess, four hexes off, aims at it
    # (Princess.java:1086-1093) -- hit-location records with roll -1 while its
    # firing-report state says immobile. Single-bot: the dice differ run to run.
    tasks["aimed_shot_trace"] = _covered("aimed_shot_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 109, max_rounds=6,
        rl_unit=TBT, opponent_unit=TBT,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 12),
        firing_strategy="none", rng_seed=seed,
        initial_state={"entities": [{"owner": 0, "heat": 90, "ammo": [0, 0]}]},
    ))

    # 110-112. Physical attacks across a level difference and on a prone target
    # (tests/test_val_melee_elevation.py). The real Princess in a Preta (its
    # left arm has a hand and no weapon, so it can always punch with it) starts
    # next to an RL Hunchback that stands still and does not fire. Woodland
    # (5, 4) is a level-3 hilltop whose six neighbours are all level 2; (8, 8)
    # is level ground. The prone Hunchbacks have no legs (they cannot stand).
    # Single-bot: the dice differ run to run.
    PRETA_NAME_M = "Preta C-PRT-O Invictus"

    def _melee_elevation_game(seed, **kw):
        return collect_game_trace(
            megamek_dir=megamek_dir, max_rounds=8, rl_unit=HBK, opponent_unit=PRETA_NAME_M,
            firing_strategy="none", rng_seed=seed, **kw)

    for k, (name, rl_xy, opp_xy, rl_spec) in enumerate((
        ("melee_prone_hill_trace", (5, 4), (5, 5),
         {"owner": 0, "prone": True, "destroy_locations": ["RL", "LL"]}),
        ("melee_prone_flat_trace", (8, 8), (8, 9),
         {"owner": 0, "prone": True, "destroy_locations": ["RL", "LL"]}),
        ("melee_standing_hill_trace", (5, 4), (5, 5), None),
    )):
        tasks[name] = _covered(name, partial(
            _melee_elevation_game, port=base_port + 110 + k,
            rl_fixed_coords=rl_xy, opponent_fixed_coords=opp_xy,
            initial_state={"entities": [rl_spec]} if rl_spec else None))

    # 120-121. Pilot damage (tests/test_val_pilot.py,
    # docs/experiments/2026-11-26-pilot-damage.md). Need the bridge's
    # inject_state "crew_hits" / "crew_unconscious" (server-side, any owner) and
    # roll_log.crew_rolls / crew_damage (megamek branch pilot-bridge).
    # pilot_ko_rl_trace: the RL Trebuchet's pilot unconscious with 2 hits next to
    # the real Princess; the RL side neither moves nor fires. Princess keeps her
    # weapons, so she shoots (aimed shots at the immobile unit) and kicks. On the
    # new Java (2026-12-16) seed 1 meets the floors; its to-hit numbers below 2
    # (Java's, unclamped) are the sim's since the tohit-floor-and-missing-sinks entry.
    tasks["pilot_ko_rl_trace"] = _covered("pilot_ko_rl_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 120, max_rounds=6,
        rl_unit=TBT, opponent_unit=TBT,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 9),
        firing_strategy="none",
        rng_seed=seed,
        initial_state={"entities": [
            {"owner": 0, "crew_hits": 2, "crew_unconscious": True},
        ]},
    ))
    # pilot_ko_princess_trace: the real Princess's Trebuchet out with 3 hits
    # (wake-up target 7) four hexes from the RL unit, which fires with Princess's
    # fire control. Seeds from 21 whatever --rng-seed: the RL unit must move
    # first in round 1 (coverage.pilot_ko_princess), so she is out before her
    # first move (with 1 hit she woke in the first end phase). From 8 until
    # 2026-12-16; on the new Java seeds 21, 22, 24, 26 of 21-26 move the RL unit
    # first, 8 and 10-13 do not (seed-repins entry).
    tasks["pilot_ko_princess_trace"] = _covered("pilot_ko_princess_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 121, max_rounds=4,
        rl_unit=TBT, opponent_unit=TBT,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 12),
        firing_strategy="princess",
        rng_seed=seed,
        initial_state={"entities": [
            {"owner": 1, "crew_hits": 3, "crew_unconscious": True},
        ]},
    ), first_seed=21, use_cli_seed=False)

    # 130. aim_cover_water_trace (tests/test_val_pilot.py::TestAimDecisions):
    # the RL Trebuchet's pilot out (4 hits: wake-up at 10) standing in depth-1
    # water on BattleForce 2, which is partial cover from every side; the real
    # Princess shoots at the immobile unit and must not aim
    # (Princess.checkForEnhancedTargeting: no enhanced targeting at a target
    # with cover). Single-bot: the dice differ run to run.
    tasks["aim_cover_water_trace"] = _covered("aim_cover_water_trace", lambda seed: collect_game_trace(
        megamek_dir=megamek_dir, port=base_port + 130, max_rounds=6,
        rl_unit=TBT, opponent_unit=TBT, board=BF2_BOARD,
        rl_fixed_coords=(4, 13), opponent_fixed_coords=(8, 12),
        firing_strategy="none", rng_seed=seed,
        initial_state={"entities": [
            {"owner": 0, "crew_hits": 4, "crew_unconscious": True},
        ]},
    ))

    # 122. dry_hot_trace — a prone Hunchback (owner 0, 13 sinks) at heat 50 with
    # both AC/20 bins empty, both sides holding and not firing (dual-bot): its
    # heat phases at 37 and 24 make the 19+ ammo-explosion roll with no bin
    # that can explode (HeatResolver.java:814-854), shutdown without a PSR
    # (prone). tests/test_val_template_gaps.py::TestHeatAmmoRollWithoutBins.
    tasks["dry_hot_trace"] = lambda: collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + 122,
        max_rounds=4, rl_unit=HBK, opponent_unit=HBK,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 14),
        firing_strategy="none", action_fn=make_hold_action(stay_prone=(0,)),
        initial_state={"entities": [{"owner": 0, "prone": True, "heat": 50,
                                     "ammo": [0, 0]}]},
    )

    return tasks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_board_positions(board, facing=3):
    """Generate probe positions for every hex on the board."""
    return [
        {"x": x, "y": y, "facing": facing, "desc": f"({x},{y})"}
        for y in range(board.height)
        for x in range(board.width)
    ]


def validate_position_probes(probes, board, rl_template, opponent_template,
                             terrain_filter=None):
    """Validate legal moves at probed positions against Java.

    Args:
        probes: PositionProbeResult from collect_position_probes().
        board: Board object for sim move enumeration.
        rl_template: RL unit template name (e.g. "Trebuchet TBT-5S").
        opponent_template: Opponent unit template name.
        terrain_filter: Optional callable(probe, board) -> bool. If provided,
            only probes where terrain_filter returns True are validated.

    Returns:
        (validated, failures, diagnostics) tuple.
    """
    from tests.sim_validation.test_legal_moves import (
        validate_legal_moves, format_mismatch_diagnostic,
    )

    rl_owner = probes.rl_owner_id
    failures = []
    diagnostics = []
    validated = 0

    for probe in probes.probes:
        if terrain_filter is not None and not terrain_filter(probe, board):
            continue

        obs = probe.raw_obs
        if obs.get("terminated") or obs.get("truncated"):
            continue
        if not obs.get("legal_moves"):
            continue

        result = validate_legal_moves(
            obs, rl_owner, step_idx=0,
            board=board,
            rl_template=rl_template,
            opponent_template=opponent_template,
        )
        if result.skipped_partial_move:
            continue
        validated += 1

        if not result.tier2_passed:
            failures.append(
                f"({probe.x},{probe.y},f={probe.facing}) [{probe.desc}]: "
                f"{len(result.java_only_hexes)} missing destinations"
            )
            diag = format_mismatch_diagnostic(result, obs, board)
            if diag and len(diagnostics) < 3:
                diagnostics.append(diag)

    return validated, failures, diagnostics


# Every JVM a session starts listens on --port + an offset below PORT_SPAN
# (trace fixtures: _build_trace_tasks, up to +167 today; test modules: +40..+61;
# smoke tests: +0..+10). Two sessions, or two xdist workers, must therefore be
# at least PORT_SPAN apart (tests/test_collectors.py checks the fixtures).
PORT_SPAN = 200


def _worker_base_port(config):
    """Compute a per-xdist-worker base port to avoid port collisions.

    Each worker gets a stride of ``PORT_SPAN`` ports from the user-specified
    --port: worker gw0 -> base_port, gw1 -> base_port + PORT_SPAN, etc.
    Without xdist (worker_id == "master"), returns base_port unchanged.
    """
    base = config.getoption("--port")
    worker_id = getattr(config, "workerinput", {}).get("workerid", "master")
    if worker_id == "master":
        return base
    worker_num = int(worker_id.replace("gw", ""))
    return base + worker_num * PORT_SPAN


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def megamek_dir(request):
    """``--megamek-dir`` resolved once per session
    (``megamek_gym.pytest_plugin.megamek_dir_for``; the report header names the
    tree when it is not under the working directory)."""
    from megamek_gym.pytest_plugin import megamek_dir_for
    return megamek_dir_for(request.config)


@pytest.fixture(scope="session")
def megamek_boards_dir(megamek_dir):
    """The megamek repo's board files. Without them a test using this skips
    as a whole with the path it looked in (never runs on a subset of the
    boards)."""
    from pathlib import Path
    d = Path(megamek_dir) / "megamek" / "data" / "boards"
    if not d.is_dir():
        pytest.skip(f"board files not found under --megamek-dir ({megamek_dir}): "
                    f"pass --megamek-dir pointing at the megamek checkout")
    return d


# ---------------------------------------------------------------------------
# The compiled pathfinder (megamek_gym/sim/_pathfind.c), built for the tests
# ---------------------------------------------------------------------------

def pathfind_build_unavailable():
    """Why the compiled pathfinder cannot be built here, or None."""
    import os
    import shlex
    import shutil
    import sysconfig
    from pathlib import Path
    cc = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    exe = shlex.split(cc)[0] if cc.strip() else "cc"
    if shutil.which(exe) is None:
        return f"no C compiler ({exe!r} not on PATH)"
    inc = sysconfig.get_paths().get("include")
    if not inc or not (Path(inc) / "Python.h").is_file():
        return f"no Python headers (Python.h not in {inc})"
    return None


def _private_cache_dir():
    """A per-user directory for the test builds (under the system temp dir, mode
    0700, owned by this user, not a symlink); fails rather than build into a
    directory someone else could write to."""
    import os
    import stat
    import tempfile
    from pathlib import Path
    d = Path(tempfile.gettempdir()) / f"megamek-pathfind-test-{os.getuid()}"
    try:
        d.mkdir(mode=0o700)
    except FileExistsError:
        pass
    st = os.lstat(d)
    if (not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid()
            or st.st_mode & 0o077):
        raise RuntimeError(f"{d} is not a private directory of this user (owner uid "
                           f"{st.st_uid}, mode {oct(st.st_mode & 0o777)}): remove it")
    return d


def pathfind_cache_key(fp, source=None, tag=""):
    """Cache key of a test build: source fingerprint, the bytes of a perturbed
    *source*, Python ABI and interpreter, compiler settings, *tag*."""
    import hashlib
    import os
    import sys
    import sysconfig
    from pathlib import Path
    src_bytes = Path(source).read_bytes() if source is not None else b""
    flags = "|".join(f"{k}={os.environ.get(k, '')}"
                     for k in ("CC", "CFLAGS", "LDFLAGS", "CPPFLAGS", "LDSHARED"))
    return hashlib.sha256(f"{fp}|{sysconfig.get_config_var('EXT_SUFFIX')}|{sys.executable}"
                          f"|{flags}|{tag}|".encode() + src_bytes).hexdigest()[:20]


def build_pathfind_cached(source=None, tag=""):
    """Build the compiled pathfinder (this tree's, or a copy at *source*) into a
    per-user private cache directory keyed by the source fingerprint, the
    Python ABI, the compiler settings (CC / CFLAGS / LDFLAGS / CPPFLAGS) and
    *tag*; reused while those match (a lock serialises xdist workers). The
    build goes to a temporary directory and the module is renamed into place,
    so an interrupted build never leaves a partial file. Never writes into the
    source tree or site-packages. Returns the loaded module (top-level name
    ``_megamek_pathfind``)."""
    import fcntl
    import importlib.machinery
    import importlib.util
    import os
    import sys
    import sysconfig
    import tempfile
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        import build_pathfind
    finally:
        sys.path.pop(0)
    fp = build_pathfind.fingerprint(root / "megamek_gym" / "sim")
    key = pathfind_cache_key(fp, source, tag)
    cache = _private_cache_dir()
    name = "_megamek_pathfind" + sysconfig.get_config_var("EXT_SUFFIX")
    final = cache / key / name
    with open(cache / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not final.is_file():
            final.parent.mkdir(mode=0o700, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache, prefix=f"{key}.tmp-") as tmp:
                built = build_pathfind.build(
                    tmp, source=source, quiet=True,
                    source_hash=None if source is None else f"{fp}-{tag}")
                os.replace(built, final)          # same file system: atomic
    loader = importlib.machinery.ExtensionFileLoader("_megamek_pathfind", str(final))
    spec = importlib.util.spec_from_file_location("_megamek_pathfind", final, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def pathfind_module():
    """This tree's compiled pathfinder, built for the session (skips, with the
    reason, only when there is no C compiler or no Python headers).
    MEGAMEK_TEST_PATHFIND_DIR=<dir> uses the build in that directory instead
    (e.g. a sanitizer build: ``CFLAGS=-fsanitize=address,undefined
    tools/build_pathfind.py --build-lib <dir>``)."""
    import importlib.machinery
    import importlib.util
    import os
    from pathlib import Path
    given = os.environ.get("MEGAMEK_TEST_PATHFIND_DIR")
    if given:
        so = sorted(Path(given).glob("_megamek_pathfind*.so"))
        assert so, f"no _megamek_pathfind*.so in MEGAMEK_TEST_PATHFIND_DIR={given}"
        loader = importlib.machinery.ExtensionFileLoader("_megamek_pathfind", str(so[0]))
        spec = importlib.util.spec_from_file_location("_megamek_pathfind", so[0], loader=loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    why = pathfind_build_unavailable()
    if why:
        pytest.skip(f"compiled pathfinder not testable: {why}")
    return build_pathfind_cached()


@pytest.fixture(scope="session")
def pathfind_builder():
    """``build_pathfind_cached`` (perturbed copies of _pathfind.c for the gate's
    sensitivity tests); skips like ``pathfind_module``."""
    why = pathfind_build_unavailable()
    if why:
        pytest.skip(f"compiled pathfinder not testable: {why}")
    return build_pathfind_cached


@pytest.fixture
def compiled_pathfind(pathfind_module, monkeypatch):
    """``movement`` running the session's compiled pathfinder."""
    import megamek_gym.sim.movement as mv
    from megamek_gym.sim.pathfind_source import source_fingerprint
    assert pathfind_module.SOURCE_HASH == source_fingerprint()
    monkeypatch.setattr(mv, "_pathfind", pathfind_module)
    return pathfind_module


@pytest.fixture(scope="session")
def base_port(request):
    return _worker_base_port(request.config)


class _SpilledTrace:
    """A collected trace pickled to the session's spill directory (T-129): the
    raw observations of ~200 traces held at once took the validation session's
    process to 8-12 GB. Loaded by ``_get_trace``, so each trace is in memory
    only while a module-scoped fixture holds it."""

    def __init__(self, path):
        self.path = path

    def load(self):
        import pickle
        with open(self.path, "rb") as f:
            return pickle.load(f)


def _spill(spill_dir, name, value):
    """*value* pickled under *spill_dir* as a ``_SpilledTrace``, or *value*
    itself when it does not pickle."""
    import pickle
    path = spill_dir / f"{name}.pkl"
    try:
        with open(path, "wb") as f:
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:  # noqa: BLE001 - kept in memory instead
        logger.warning("Trace %s kept in memory (does not pickle: %s)", name, e)
        path.unlink(missing_ok=True)
        return value
    return _SpilledTrace(path)


@pytest.fixture(scope="session")
def _all_traces(request):
    """Collect all game traces in parallel.

    Launches up to --trace-workers JVM processes concurrently.
    Each trace uses a unique port so there are no conflicts. Each finished
    trace is pickled to a directory under pytest's basetemp (removed at the end
    of the session; a killed session's is pruned by pytest with its old
    basetemps) and dropped from memory; the per-trace fixtures load it per module.
    """
    import shutil

    from megamek_gym.java_process import JavaProcess

    from megamek_gym.pytest_plugin import megamek_dir_for
    megamek_dir = megamek_dir_for(request.config)
    base_port = _worker_base_port(request.config)
    max_rounds = request.config.getoption("--max-rounds")
    random_actions = request.config.getoption("--random-actions")
    from megamek_gym.pytest_plugin import jvm_pool_workers
    workers = jvm_pool_workers(request.config)   # refuses to run on an xdist worker
    rng_seed = request.config.getoption("--rng-seed")

    # Pre-warm classpath to avoid concurrent Gradle invocations
    t_cp = time.monotonic()
    JavaProcess.warmup_classpath(megamek_dir)
    cp_secs = time.monotonic() - t_cp

    tasks = _build_trace_tasks(megamek_dir, base_port, max_rounds, random_actions, rng_seed=rng_seed)

    # Only collect traces needed by selected tests (respects -k filtering)
    needed = set()
    for item in request.session.items:
        needed.update(set(item.fixturenames) & tasks.keys())
        if "fire_plan_traces" in item.fixturenames:
            needed.update(k for k in tasks if k.startswith("fire_plan_"))
        if "fire_exchange_traces" in item.fixturenames:
            from tests.sim_validation.fire_exchange import FIRE_EXCHANGE_FIXTURES
            needed.update(k for k in tasks if k in FIRE_EXCHANGE_FIXTURES)
        if "edge_line_traces" in item.fixturenames:
            needed.update(k for k in tasks if k.startswith("edge_line_"))
        if "water_traces" in item.fixturenames:
            from tests.sim_validation.fire_exchange import WATER_FIXTURES
            needed.update(k for k in tasks if k in WATER_FIXTURES)
        if "boundary_traces" in item.fixturenames:
            needed.update(k for k in tasks if k.startswith("boundary_"))
        if "physical_traces" in item.fixturenames:
            from tests.sim_validation.physical_exchange import PHYSICAL_FIXTURES
            needed.update(k for k in tasks if k in PHYSICAL_FIXTURES)
        if "ultra_rough_probes" in item.fixturenames:
            needed.update(k for k in tasks if k.startswith("ultra_rough_"))
        if "uphill_woods_traces" in item.fixturenames:
            needed.update(k for k in tasks if k.startswith("uphill_woods_"))
    tasks = {k: v for k, v in tasks.items() if k in needed}

    if not tasks:
        yield {}
        return

    spill_dir = request.getfixturevalue("tmp_path_factory").mktemp("traces")
    timings = {}  # name -> seconds

    def _timed(name, fn):
        t0 = time.monotonic()
        result = fn()
        timings[name] = time.monotonic() - t0
        return _spill(spill_dir, name, result)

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

    try:
        yield results
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)


def _get_trace(_all_traces, name):
    """Extract a trace from the master dict (loading a spilled one from disk),
    re-raising stored exceptions."""
    result = _all_traces[name]
    if isinstance(result, Exception):
        raise result
    if isinstance(result, _SpilledTrace):
        return result.load()
    return result


@pytest.fixture(scope="module")
def java_trace(_all_traces):
    return _get_trace(_all_traces, "java_trace")


@pytest.fixture(scope="module")
def one_v_two_trace(_all_traces):
    return _get_trace(_all_traces, "one_v_two_trace")


@pytest.fixture(scope="module")
def walk_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "walk_patrol_trace")


@pytest.fixture(scope="module")
def run_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "run_patrol_trace")


@pytest.fixture(scope="module")
def prone_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "prone_patrol_trace")


@pytest.fixture(scope="module")
def firing_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "firing_patrol_trace")


@pytest.fixture(scope="module")
def damaged_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "damaged_patrol_trace")


@pytest.fixture(scope="module")
def heated_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "heated_patrol_trace")


@pytest.fixture(scope="module")
def weapons_damaged_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "weapons_damaged_patrol_trace")


@pytest.fixture(scope="module")
def gyro_destroyed_trace(_all_traces):
    return _get_trace(_all_traces, "gyro_destroyed_trace")


@pytest.fixture(scope="module")
def hip_damaged_trace(_all_traces):
    return _get_trace(_all_traces, "hip_damaged_trace")


@pytest.fixture(scope="module")
def shutdown_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "shutdown_patrol_trace")


@pytest.fixture(scope="module")
def mountain_walk_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "mountain_walk_patrol_trace")


@pytest.fixture(scope="module")
def mountain_run_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "mountain_run_patrol_trace")


@pytest.fixture(scope="module")
def mountain_damaged_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "mountain_damaged_patrol_trace")


@pytest.fixture(scope="module")
def jr7d_walk_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "jr7d_walk_patrol_trace")


@pytest.fixture(scope="module")
def jr7d_heated_trace(_all_traces):
    return _get_trace(_all_traces, "jr7d_heated_trace")


@pytest.fixture(scope="module")
def preta_heated_trace(_all_traces):
    return _get_trace(_all_traces, "preta_heated_trace")


@pytest.fixture(scope="module")
def heat_sink_units(_all_traces):
    return _get_trace(_all_traces, "heat_sink_units")


@pytest.fixture(scope="module")
def jr7d_jump_patrol_trace(_all_traces):
    return _get_trace(_all_traces, "jr7d_jump_patrol_trace")


@pytest.fixture(scope="module")
def bf2_walk_trace(_all_traces):
    return _get_trace(_all_traces, "bf2_walk_trace")


@pytest.fixture(scope="module")
def downtown_trebuchet_probes(_all_traces):
    return _get_trace(_all_traces, "downtown_trebuchet_probes")


@pytest.fixture(scope="module")
def downtown_damaged_trace(_all_traces):
    return _get_trace(_all_traces, "downtown_damaged_trace")


@pytest.fixture(scope="module")
def downtown_jenner_probes(_all_traces):
    return _get_trace(_all_traces, "downtown_jenner_probes")


@pytest.fixture(scope="module")
def bf2_trebuchet_probes(_all_traces):
    return _get_trace(_all_traces, "bf2_trebuchet_probes")


@pytest.fixture(scope="module")
def bf2_gyro_probes(_all_traces):
    return _get_trace(_all_traces, "bf2_gyro_probes")


@pytest.fixture(scope="module")
def bf2_hip_probes(_all_traces):
    return _get_trace(_all_traces, "bf2_hip_probes")


@pytest.fixture(scope="module")
def bf2_preta_probes(_all_traces):
    return _get_trace(_all_traces, "bf2_preta_probes")


@pytest.fixture(scope="module")
def bf2_jenner_probes(_all_traces):
    return _get_trace(_all_traces, "bf2_jenner_probes")


@pytest.fixture(scope="module")
def urbie_water_downtown_probes(_all_traces):
    return _get_trace(_all_traces, "urbie_water_downtown_probes")


@pytest.fixture(scope="module")
def urbie_water_bf2_probes(_all_traces):
    return _get_trace(_all_traces, "urbie_water_bf2_probes")


@pytest.fixture(scope="module")
def bf2_locust_probes(_all_traces):
    return _get_trace(_all_traces, "bf2_locust_probes")


@pytest.fixture(scope="module")
def mountain_trebuchet_probes(_all_traces):
    return _get_trace(_all_traces, "mountain_trebuchet_probes")


@pytest.fixture(scope="module")
def mountain_jenner_probes(_all_traces):
    return _get_trace(_all_traces, "mountain_jenner_probes")


@pytest.fixture(scope="module")
def woodland_trebuchet_probes(_all_traces):
    return _get_trace(_all_traces, "woodland_trebuchet_probes")


@pytest.fixture(scope="module")
def woodland_jenner_probes(_all_traces):
    return _get_trace(_all_traces, "woodland_jenner_probes")


@pytest.fixture(scope="module")
def melee_trace(_all_traces):
    return _get_trace(_all_traces, "melee_trace")


@pytest.fixture(scope="module")
def roll_log_trace(_all_traces):
    return _get_trace(_all_traces, "roll_log_trace")


@pytest.fixture(scope="module")
def ammo_empty_trace(_all_traces):
    return _get_trace(_all_traces, "ammo_empty_trace")


@pytest.fixture(scope="module")
def ammo_conserve_trace(_all_traces):
    return _get_trace(_all_traces, "ammo_conserve_trace")


@pytest.fixture(scope="module")
def urbie_arc_trace(_all_traces):
    return _get_trace(_all_traces, "urbie_arc_trace")


@pytest.fixture(scope="module")
def princess_dry_bin_trace(_all_traces):
    return _get_trace(_all_traces, "princess_dry_bin_trace")


@pytest.fixture(scope="module")
def princess_dry_bin_fights_trace(_all_traces):
    return _get_trace(_all_traces, "princess_dry_bin_fights_trace")


@pytest.fixture(scope="module")
def princess_spot_trace(_all_traces):
    return _get_trace(_all_traces, "princess_spot_trace")


@pytest.fixture(scope="module")
def preta_weapons_gone_trace(_all_traces):
    return _get_trace(_all_traces, "preta_weapons_gone_trace")


@pytest.fixture(scope="module")
def standup_heat_trace(_all_traces):
    return _get_trace(_all_traces, "standup_heat_trace")


@pytest.fixture(scope="module")
def water_heat_trace(_all_traces):
    return _get_trace(_all_traces, "water_heat_trace")


@pytest.fixture(scope="module")
def ammo_explosion_trace(_all_traces):
    return _get_trace(_all_traces, "ammo_explosion_trace")


@pytest.fixture(scope="module")
def get_up_trace(_all_traces):
    return _get_trace(_all_traces, "get_up_trace")


@pytest.fixture(scope="module")
def get_up_head_trace(_all_traces):
    return _get_trace(_all_traces, "get_up_head_trace")


@pytest.fixture(scope="module")
def ammo_ejection_trace(_all_traces):
    return _get_trace(_all_traces, "ammo_ejection_trace")


@pytest.fixture(scope="module")
def preta_case_trace(_all_traces):
    return _get_trace(_all_traces, "preta_case_trace")


@pytest.fixture(scope="module")
def trebuchet_torso_trace(_all_traces):
    return _get_trace(_all_traces, "trebuchet_torso_trace")


@pytest.fixture(scope="module")
def trebuchet_blown_off_trace(_all_traces):
    return _get_trace(_all_traces, "trebuchet_blown_off_trace")


@pytest.fixture(scope="module")
def jenner_torso_trace(_all_traces):
    return _get_trace(_all_traces, "jenner_torso_trace")


@pytest.fixture(scope="module")
def preta_cookoff_trace(_all_traces):
    return _get_trace(_all_traces, "preta_cookoff_trace")


@pytest.fixture(scope="module")
def hunchback_cookoff_trace(_all_traces):
    return _get_trace(_all_traces, "hunchback_cookoff_trace")


@pytest.fixture(scope="module")
def jenner_fire_after_move_trace(_all_traces):
    return _get_trace(_all_traces, "jenner_fire_after_move_trace")


@pytest.fixture(scope="module")
def water_fall_trace(_all_traces):
    return _get_trace(_all_traces, "water_fall_trace")


@pytest.fixture(scope="module")
def legged_prone_trace(_all_traces):
    return _get_trace(_all_traces, "legged_prone_trace")


@pytest.fixture(scope="module")
def legged_standing_trace(_all_traces):
    return _get_trace(_all_traces, "legged_standing_trace")


@pytest.fixture(scope="module")
def princess_legged_trace(_all_traces):
    return _get_trace(_all_traces, "princess_legged_trace")


@pytest.fixture(scope="module")
def aimed_shot_trace(_all_traces):
    return _get_trace(_all_traces, "aimed_shot_trace")


@pytest.fixture(scope="module")
def hot_kill_trace(_all_traces):
    return _get_trace(_all_traces, "hot_kill_trace")


@pytest.fixture(scope="module")
def water_entry_trace(_all_traces):
    return _get_trace(_all_traces, "water_entry_trace")


@pytest.fixture(scope="module")
def aim_cover_water_trace(_all_traces):
    return _get_trace(_all_traces, "aim_cover_water_trace")


@pytest.fixture(scope="module")
def pilot_ko_rl_trace(_all_traces):
    return _get_trace(_all_traces, "pilot_ko_rl_trace")


@pytest.fixture(scope="module")
def pilot_ko_princess_trace(_all_traces):
    return _get_trace(_all_traces, "pilot_ko_princess_trace")


@pytest.fixture(scope="module")
def dry_hot_trace(_all_traces):
    return _get_trace(_all_traces, "dry_hot_trace")


@pytest.fixture(scope="module")
def melee_prone_hill_trace(_all_traces):
    return _get_trace(_all_traces, "melee_prone_hill_trace")


@pytest.fixture(scope="module")
def melee_prone_flat_trace(_all_traces):
    return _get_trace(_all_traces, "melee_prone_flat_trace")


@pytest.fixture(scope="module")
def melee_standing_hill_trace(_all_traces):
    return _get_trace(_all_traces, "melee_standing_hill_trace")


@pytest.fixture(scope="module")
def ultra_rough_probes(_all_traces):
    """unit -> position probes around BattleForce 2's ultra-rough hex."""
    from tests.sim_validation.dual_collector import ULTRA_ROUGH_UNITS
    return {unit: _get_trace(_all_traces, name) for name, unit in ULTRA_ROUGH_UNITS.items()}


@pytest.fixture(scope="module")
def fire_plan_traces(_all_traces):
    """name -> trace for every fire-plan fixture (tests/sim_validation/fire_plan.py)."""
    from tests.sim_validation.fire_plan import FIRE_PLAN_FIXTURES
    return {name: _get_trace(_all_traces, name) for name in FIRE_PLAN_FIXTURES}


@pytest.fixture(scope="module")
def fire_exchange_traces(_all_traces):
    """name -> trace for every exchange fixture (tests/sim_validation/fire_exchange.py)."""
    from tests.sim_validation.fire_exchange import FIRE_EXCHANGE_FIXTURES
    return {name: _get_trace(_all_traces, name) for name in FIRE_EXCHANGE_FIXTURES}


@pytest.fixture(scope="module")
def edge_line_traces(_all_traces):
    """name -> trace for the board-edge hex pairs (tests/sim_validation/fire_plan.py)."""
    from tests.sim_validation.fire_plan import EDGE_LINE_PAIRS
    return {name: _get_trace(_all_traces, name) for name in EDGE_LINE_PAIRS}


@pytest.fixture(scope="module")
def water_traces(_all_traces):
    """name -> trace for every water / prone / bridge-deck duel (tests/sim_validation/fire_exchange.py)."""
    from tests.sim_validation.fire_exchange import WATER_FIXTURES
    return {name: _get_trace(_all_traces, name) for name in WATER_FIXTURES}


@pytest.fixture(scope="module")
def boundary_traces(_all_traces):
    """name -> trace for every hit-table boundary duel (tests/sim_validation/fire_exchange.py)."""
    from tests.sim_validation.fire_exchange import BOUNDARY_FIXTURES
    return {name: _get_trace(_all_traces, name) for name in BOUNDARY_FIXTURES}


@pytest.fixture(scope="module")
def physical_traces(_all_traces):
    """name -> trace for every physical-attack fixture (tests/sim_validation/physical_exchange.py)."""
    from tests.sim_validation.physical_exchange import PHYSICAL_FIXTURES
    return {name: _get_trace(_all_traces, name) for name in PHYSICAL_FIXTURES}


@pytest.fixture(scope="module")
def uphill_woods_traces(_all_traces):
    """name -> trace for the uphill-woods hex pairs (tests/sim_validation/fire_plan.py)."""
    from tests.sim_validation.fire_plan import UPHILL_WOODS_PAIRS
    return {name: _get_trace(_all_traces, name) for name in UPHILL_WOODS_PAIRS}


# ---------------------------------------------------------------------------
# Tools that write runs/ relative to the working directory
# ---------------------------------------------------------------------------

def _calibration_entries(runs_dir):
    """Names under *runs_dir* a calibration tool (tune_envs.py / tune_lanes.py)
    could create: top-level calibrate* run dirs and everything under
    runs/calibration/ (queue__* dirs are left out: a real queue started while
    the tests run would make the check flaky, and tune_lanes.py names its
    queue dirs under its own work dir)."""
    from pathlib import Path
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return set()
    names = {p.name for p in runs_dir.iterdir()
             if p.name.startswith("calibrat")}
    cal = runs_dir / "calibration"
    if cal.is_dir():
        names |= {f"calibration/{p.name}" for p in cal.iterdir()}
    return names


@pytest.fixture
def isolated_runs(tmp_path, monkeypatch):
    """Run a tool that writes ``runs/`` relative to the working directory under
    *tmp_path*, and fail if it left anything in the repo's own ``runs/``
    (through a worktree's ``runs`` symlink that is the main checkout's, where
    ``box_watch.py`` reads stray run dirs as stalled runs). Yields tmp_path's
    ``runs`` directory."""
    from pathlib import Path
    repo_runs = Path(__file__).resolve().parents[1] / "runs"
    before = _calibration_entries(repo_runs)
    monkeypatch.chdir(tmp_path)
    yield tmp_path / "runs"
    added = _calibration_entries(repo_runs) - before
    assert not added, f"test wrote into the repo's runs/: {sorted(added)}"
