#!/usr/bin/env python3
"""Consolidated smoke test for the MegaMek RL training bridge.

Covers all critical integration paths between Python (megamek-gym) and Java (megamek).
Auto-starts Java via the Gymnasium env — no manual two-terminal setup needed.

The eleven checks of ``TESTS`` (basic episode, truncation, termination, persistent
reset, cross-validation, auto-wake pilot, fixed deployment, board consistency,
pilot stats, feature distributions, spatial action space) are the one
implementation of the smoke tests: ``tests/test_smoke.py`` (the canonical way to
run them, ``pytest -m integration``) calls these functions and asserts on their
result. Each returns ``(passed, detail)``; ``passed`` is ``None`` when the check
had too little data to judge (a skip in pytest, SKIP here).

Usage:
    poetry run python tools/validation/smoke_test_all.py [--megamek-dir ../megamek] [--port 9999] [--verbose]

Runs in ~2-3 minutes. Exit code 0 if all tests pass, 1 if any fail.
"""

import argparse
import re
import signal
import sys
import time
import traceback
from pathlib import Path

import gymnasium  # noqa: F401
import numpy as np

# Run from a worktree, import this tree: the shared virtualenv's editable
# install points at the main checkout (tests/test_scripts_help.py).
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import megamek_gym  # noqa: F401 — registers MegaMekGym/MegaMek-v0
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (
    compute_obs_size, compute_obs_size_spatial,
    format_observation,
    MOVE_FEATURES, MOVE_FEATURE_NAMES, OBS_SIZE,
)
from tests.test_cross_validation import validate_observation


# ---------------------------------------------------------------------------
# Timeout mechanism
# ---------------------------------------------------------------------------

class TestTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise TestTimeout("Test timed out (120s)")


signal.signal(signal.SIGALRM, _alarm_handler)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def base_config(megamek_dir, port, **overrides):
    """Load default.yaml and apply per-test overrides.

    Enables cache validation by default so smoke tests verify Princess's
    precomputed caches: damage at range against a fresh computation, the LOS
    table against what it promises (megamek ``LosLookupTable.validate``:
    standing meks on hex floors; a prone, submerged or raised unit is outside
    it and not checked).
    """
    config = MegaMekConfig.load(str(DEFAULT_CONFIG_PATH))
    config.megamek_dir = megamek_dir
    config.rl_port = port
    config.validate_caches = True
    for k, v in overrides.items():
        if not hasattr(config, k):  # setattr would add a field the env never reads
            raise AttributeError(f"MegaMekConfig has no field {k!r}")
        setattr(config, k, v)
    return config


def read_peak_memory(megamek_dir, port):
    """Read peak JVM memory from rl_java_{port}.log [rl-mem] lines."""
    log_path = Path(megamek_dir) / f"rl_java_{port}.log"
    if not log_path.exists():
        return None
    peak_used = 0
    max_heap = 0
    for line in log_path.read_text().splitlines():
        m = re.search(r"\[rl-mem\].*used=(\d+)MB.*max=(\d+)MB", line)
        if m:
            used = int(m.group(1))
            heap = int(m.group(2))
            peak_used = max(peak_used, used)
            max_heap = max(max_heap, heap)
    if peak_used > 0:
        return peak_used, max_heap
    return None


class JavaCrash(RuntimeError):
    """The Java env ended a game as a crash (``info["java_crash"]``)."""


def java_exception_lines(megamek_dir, port, n=3):
    """The last *n* ``Exception in thread`` lines of ``rl_java_{port}.log``."""
    log_path = Path(megamek_dir) / f"rl_java_{port}.log"
    try:
        lines = [ln for ln in log_path.read_text(errors="replace").splitlines()
                 if ln.startswith("Exception in thread")]
    except OSError:
        return []
    return lines[-n:]


def step_checked(env, action):
    """``env.step`` that raises ``JavaCrash`` when the step is a crash.

    The Java env answers a crash or a step timeout (``_handle_crash``) with a
    terminal step, ``terminated=True, truncated=False``, and ``info["java_crash"]``;
    a check reading only the two flags would see a game that ended (or pass,
    if it does not read them). The message names the Java exception from the
    port's log when there is one (e.g. a ``validate_caches`` AssertionError in
    Princess's turn thread, after which she never moves and the step times out).
    """
    obs, reward, terminated, truncated, info = env.step(action)
    if info.get("java_crash"):
        inner = env.unwrapped
        port = getattr(inner, "_port", inner.config.rl_port)
        exc = java_exception_lines(inner.config.megamek_dir, port)
        raise JavaCrash(
            f"Java crashed or timed out mid-game (round {info.get('round', '?')}, "
            f"port {port}); Java log: "
            + (" | ".join(exc) if exc else "no 'Exception in thread' line"))
    return obs, reward, terminated, truncated, info


def _random_action(info, hierarchical=False):
    """Pick a random valid action from the info dict."""
    if hierarchical:
        mask = info["action_mask"]
        dest_mask = mask["dest_mask"]
        facing_mask = mask["facing_mask"]
        valid_dests = np.where(dest_mask)[0]
        dest = np.random.choice(valid_dests) if len(valid_dests) > 0 else 0
        valid_facings = np.where(facing_mask[dest])[0]
        facing = np.random.choice(valid_facings) if len(valid_facings) > 0 else 0
        return np.array([dest, facing])
    else:
        n_legal = info.get("n_legal_moves", 0)
        return np.random.randint(0, max(n_legal, 1))


def _stand_still_action(env, info):
    """Return action to stand still at current hex with current facing.

    Works with CNN/hierarchical action spaces (returns np.array([hex_idx, facing])).
    """
    inner = env.unwrapped
    raw = inner._last_raw_obs
    if raw:
        for u in raw.get("units", []):
            if u.get("owner") == inner._rl_owner_id:
                x, y, f = u["x"], u["y"], u["facing"]
                bw = inner.config.resolved_board_width
                hex_idx = y * bw + x
                return np.array([hex_idx, f])
    return np.array([0, 0])


def run_episode(env, max_steps=500, action_fn=None, verbose=False):
    """Run one episode. Returns (steps, terminated, truncated, final_info, obs_shape)."""
    obs, info = env.reset()
    obs_shape = obs.shape
    n_legal = info.get("n_legal_moves", 0)
    hierarchical = env.unwrapped._hierarchical

    if verbose:
        print(f"    Reset complete. Obs shape: {obs_shape}, legal moves: {n_legal}")
        inner = env.unwrapped
        if inner._last_raw_obs:
            print(format_observation(inner._last_raw_obs, inner._rl_owner_id, hierarchical=hierarchical))

    step = 0
    while True:
        if action_fn is not None:
            action = action_fn(info)
        else:
            action = _random_action(info, hierarchical)

        obs, reward, terminated, truncated, info = step_checked(env, action)
        step += 1

        if verbose:
            print(
                f"    Step {step:3d} r={info.get('round', '?'):>2} "
                f"{info.get('phase', '?'):<14s} "
                f"reward={reward:+.3f} moves={info.get('n_legal_moves', 0):>4d}"
            )

        if terminated or truncated:
            if verbose:
                inner = env.unwrapped
                if inner._last_raw_obs:
                    print(format_observation(inner._last_raw_obs, inner._rl_owner_id, hierarchical=hierarchical))
            return step, terminated, truncated, info, obs_shape

        if step >= max_steps:
            raise RuntimeError(f"Episode did not end after {max_steps} steps")


def play_out(env, info, max_steps=500):
    """Random legal actions until the episode ends; returns (steps, terminated,
    truncated). Gives up after *max_steps* steps with ``terminated`` and
    ``truncated`` both False (the callers fail on that)."""
    hierarchical = env.unwrapped._hierarchical
    steps = 0
    terminated = truncated = False
    while steps < max_steps:
        action = _random_action(info, hierarchical)
        _, _, terminated, truncated, info = step_checked(env, action)
        steps += 1
        if terminated or truncated:
            break
    return steps, terminated, truncated


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_basic_episode(megamek_dir, port, verbose):
    """Basic episode: reset, random moves, game ends, obs shape correct."""
    config = base_config(megamek_dir, port,
                         max_game_rounds=50, perf_log=True)

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        steps, terminated, truncated, info, obs_shape = run_episode(
            env, verbose=verbose
        )

        bw = config.resolved_board_width
        bh = config.resolved_board_height
        if config.action_space_type == "hierarchical":
            expected_size = compute_obs_size_spatial(bw, bh)
        else:
            expected_size = compute_obs_size(bw, bh, config.max_legal_moves)
        if obs_shape != (expected_size,):
            return False, f"obs shape {obs_shape} != expected ({expected_size},)"

        if not (terminated or truncated):
            return False, "Episode did not terminate or truncate"

        detail = (
            f"{steps} steps, terminated={terminated}, truncated={truncated}, "
            f"obs_shape={obs_shape}"
        )
        return True, detail
    finally:
        env.close()


def test_truncation(megamek_dir, port, verbose):
    """Truncation: low round limit -> truncated=True, terminated=False."""
    config = base_config(megamek_dir, port,
                         max_game_rounds=3, perf_log=True)

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        steps, terminated, truncated, info, _ = run_episode(
            env, action_fn=lambda info: _stand_still_action(env, info),
            verbose=verbose,
        )

        if not truncated:
            return False, f"Expected truncated=True, got truncated={truncated}"
        if terminated:
            return False, (
                f"Expected terminated=False, got terminated={terminated} "
                "(unit destroyed before round limit — try increasing max_game_rounds)"
            )

        detail = (
            f"{steps} steps, truncated={truncated}, "
            f"round={info.get('round', '?')}"
        )
        return True, detail
    finally:
        env.close()


def test_termination(megamek_dir, port, verbose):
    """Termination: natural game end -> terminated=True, truncated=False.

    Locust stands still at fixed range from Trebuchet (Princess).
    Princess fires each round; Locust dies within a few rounds.
    """
    config = base_config(megamek_dir, port,
                         rl_unit="Locust LCT-1V",
                         opponent_unit="Trebuchet TBT-5S",
                         max_game_rounds=0,
                         rl_fixed_coords=(8, 8),
                         opponent_fixed_coords=(8, 10),
                         perf_log=True)

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        steps, terminated, truncated, info, _ = run_episode(
            env, max_steps=500,
            action_fn=lambda info: _stand_still_action(env, info),
            verbose=verbose,
        )

        if not terminated:
            return False, f"Expected terminated=True, got terminated={terminated}"
        if truncated:
            return False, f"Expected truncated=False, got truncated={truncated}"

        outcome = info.get("game_outcome", "?")
        detail = (
            f"{steps} steps, terminated={terminated}, "
            f"game_outcome={outcome}"
        )
        return True, detail
    finally:
        env.close()


def test_cross_validation(megamek_dir, port, verbose):
    """Cross-validation: compare Python tactical features against Java."""
    config = base_config(megamek_dir, port,
                         max_game_rounds=50, perf_log=True)

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        obs, info = env.reset()
        inner = env.unwrapped
        all_mismatches = []
        total_moves_checked = 0
        step = 0

        while True:
            raw_obs = inner._last_raw_obs
            if raw_obs and raw_obs.get("legal_moves"):
                mismatches = validate_observation(raw_obs, inner._rl_owner_id)
                total_moves_checked += len(raw_obs["legal_moves"])
                if mismatches:
                    all_mismatches.extend(mismatches)
                    if verbose:
                        for m in mismatches:
                            print(f"    MISMATCH: {m}")

            action = _random_action(info, inner._hierarchical)
            obs, reward, terminated, truncated, info = step_checked(env, action)
            step += 1

            if terminated or truncated:
                break
            if step >= 500:
                raise RuntimeError("Episode did not end after 500 steps")

        if all_mismatches:
            return False, (
                f"{len(all_mismatches)} mismatches in {total_moves_checked} moves "
                f"({step} steps). First: {all_mismatches[0]}"
            )

        return True, (
            f"{step} steps, {total_moves_checked} moves checked, "
            f"0 mismatches"
        )
    finally:
        env.close()


def test_persistent_reset(megamek_dir, port, verbose):
    """Persistent reset: 3 episodes on same JVM without cold restart.

    ``firing_strategy="none"`` (as the pytest copy since 2026-04-01, 01ea2b1):
    the RL unit holds its fire (the bridge's ``NoFiringStrategy``; Princess
    still fires), so the RL side cannot end a game inside the 3-round limit by
    a kill or its own heat / ammunition; a game that ends early
    (``terminated``) is combat, not a reset failure.
    """
    config = base_config(megamek_dir, port,
                         max_game_rounds=3, perf_log=True,
                         firing_strategy="none")

    num_episodes = 3
    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        episode_results = []
        for ep in range(num_episodes):
            steps, terminated, truncated, info, _ = run_episode(
                env,
                action_fn=lambda info: _stand_still_action(env, info),
                verbose=verbose,
            )
            label = "cold start" if ep == 0 else "persistent reset"
            if verbose:
                print(f"    Episode {ep+1}: {steps} steps, truncated={truncated} ({label})")
            episode_results.append((steps, terminated, truncated))

        for i, (steps, terminated, truncated) in enumerate(episode_results):
            if not truncated:
                return False, f"Episode {i+1}: expected truncated=True, got {truncated}"
            if terminated:
                return False, f"Episode {i+1}: expected terminated=False, got {terminated}"

        summaries = [f"ep{i+1}={s} steps" for i, (s, _, _) in enumerate(episode_results)]
        return True, f"{num_episodes} episodes completed ({', '.join(summaries)})"
    finally:
        env.close()


def test_auto_wake_pilot(megamek_dir, port, verbose):
    """Auto-wake pilot: force unconscious on turn 1, verify auto-wake restores movement."""
    config = base_config(megamek_dir, port,
                         max_game_rounds=50,
                         auto_wake_pilot=True,
                         force_unconscious_on_turn=1)

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        obs, info = env.reset()
        saw_auto_wake = False
        step = 0

        while True:
            n_legal = info.get("n_legal_moves", 0)
            auto_wake_count = info.get("auto_wake_count", 0)

            if auto_wake_count > 0 and not saw_auto_wake:
                saw_auto_wake = True
                if verbose:
                    print(f"    Step {step}: auto-wake fired (count={auto_wake_count}), "
                          f"n_legal_moves={n_legal}")
                # After auto-wake, the unit should have full movement (> 1 legal move)
                if n_legal <= 1:
                    return False, (
                        f"Step {step}: auto-wake fired but n_legal_moves={n_legal} "
                        "(expected > 1 after waking pilot)"
                    )

            action = _random_action(info, env.unwrapped._hierarchical)
            obs, reward, terminated, truncated, info = step_checked(env, action)
            step += 1

            if verbose and step <= 5:
                print(
                    f"    Step {step:3d} r={info.get('round', '?'):>2} "
                    f"reward={reward:+.3f} moves={info.get('n_legal_moves', 0):>4d} "
                    f"auto_wake={info.get('auto_wake_count', 0)}"
                )

            if terminated or truncated:
                break
            if step >= 500:
                return False, "Episode did not end after 500 steps"

        if not saw_auto_wake:
            return False, (
                "force_unconscious_on_turn=1 but auto_wake_count never > 0 "
                "(auto-wake did not fire)"
            )

        return True, (
            f"{step} steps, auto-wake verified "
            f"(pilot forced unconscious on turn 1, woken with full movement)"
        )
    finally:
        env.close()


def test_fixed_deployment(megamek_dir, port, verbose):
    """Fixed deployment: units deploy at exact coords, consistent across episodes."""
    config = base_config(megamek_dir, port,
                         max_game_rounds=3,
                         rl_fixed_coords=(8, 2),
                         opponent_fixed_coords=(8, 14))

    board_w = config.resolved_board_width
    board_h = config.resolved_board_height

    num_episodes = 2
    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        initial_obs_list = []
        for ep in range(num_episodes):
            obs, info = env.reset()
            initial_obs_list.append(obs.copy())
            n_legal = info.get("n_legal_moves", 0)
            if verbose:
                print(f"    Episode {ep+1}: reset ok, n_legal_moves={n_legal}")

            # Play out the episode
            steps, terminated, truncated = play_out(env, info)
            if not (terminated or truncated):
                return False, f"Episode {ep+1} did not end after {steps} steps"

            if verbose:
                print(f"    Episode {ep+1}: {steps} steps, "
                      f"terminated={terminated}, truncated={truncated}")

        # Verify RL unit position from the observation. The RL unit's features
        # open the observation (``flatten_observation_spatial``: base features,
        # then the board channels); its first two are x/W, y/H and should match
        # the fixed coords in both episodes.
        rl_state_start = 0
        for ep in range(num_episodes):
            rl_x_norm = initial_obs_list[ep][rl_state_start]
            rl_y_norm = initial_obs_list[ep][rl_state_start + 1]
            actual_x = round(rl_x_norm * board_w)
            actual_y = round(rl_y_norm * board_h)
            if verbose:
                print(f"    Episode {ep+1}: RL unit at ({actual_x}, {actual_y}) "
                      f"(expected (8, 2))")
            if (actual_x, actual_y) != (8, 2):
                return False, (
                    f"Episode {ep+1}: RL unit at ({actual_x}, {actual_y}), "
                    f"expected (8, 2)"
                )

        return True, (
            f"{num_episodes} episodes, RL unit deployed at (8, 2) in both"
        )
    finally:
        env.close()


def test_board_consistency(megamek_dir, port, verbose):
    """Board consistency: board loaded from file is identical across resets.

    Catches the bug where a path format mismatch in scanForBoards caused the
    server to discard the configured board name as "unavailable" and silently
    fall back to a randomly-generated board every game.
    """
    config = base_config(megamek_dir, port,
                         max_game_rounds=3,
                         rl_fixed_coords=(8, 2),
                         opponent_fixed_coords=(8, 14))

    num_episodes = 3
    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        boards = []         # list of {(x,y): elevation} dicts
        legal_counts = []   # n_legal_moves at first step

        for ep in range(num_episodes):
            obs, info = env.reset()
            raw_obs = env.unwrapped._last_raw_obs
            n_legal = info.get("n_legal_moves", 0)
            legal_counts.append(n_legal)

            # Extract board elevations
            board_hexes = raw_obs.get("board", {}).get("hexes", [])
            elev_map = {(h["x"], h["y"]): h.get("elevation", 0) for h in board_hexes}
            boards.append(elev_map)

            if verbose:
                print(f"    Episode {ep+1}: n_legal={n_legal}, "
                      f"board hexes={len(elev_map)}, "
                      f"elev range=[{min(elev_map.values())}, {max(elev_map.values())}]")

            # Play out to completion
            steps, terminated, truncated = play_out(env, info)
            if not (terminated or truncated):
                return False, f"Episode {ep+1} did not end after {steps} steps"

        # --- Check 1: all boards are identical across resets ---
        for ep in range(1, num_episodes):
            if boards[ep] != boards[0]:
                diffs = []
                for coord in boards[0]:
                    if boards[ep].get(coord) != boards[0][coord]:
                        diffs.append(
                            f"({coord[0]},{coord[1]}): "
                            f"ep1={boards[0][coord]} vs ep{ep+1}={boards[ep].get(coord)}"
                        )
                return False, (
                    f"Board changed between episode 1 and {ep+1}! "
                    f"{len(diffs)} hex(es) differ. First: {diffs[0]}"
                )

        # --- Check 2: board has expected size ---
        expected_hexes = config.resolved_board_width * config.resolved_board_height
        if len(boards[0]) != expected_hexes:
            return False, (
                f"Board has {len(boards[0])} hexes, expected {expected_hexes}"
            )

        # --- Check 3: board matches known properties of the configured board ---
        # The configured board should have the RL start hex (8,2) at a
        # reasonable elevation.  A randomly-generated board would likely differ.
        # We check that (8,2) is NOT deep water or extreme elevation.
        rl_elev = boards[0].get((8, 2), None)
        if rl_elev is None:
            return False, "RL start hex (8,2) not found on board"
        if abs(rl_elev) > 2:
            return False, (
                f"RL start hex (8,2) has elevation {rl_elev} — "
                f"expected near 0 for configured map (board may be randomly generated)"
            )

        # --- Check 4: RL unit has reasonable legal moves (not stuck) ---
        for ep, n in enumerate(legal_counts):
            if n < 50:
                return False, (
                    f"Episode {ep+1}: only {n} legal moves at start "
                    f"(expected 100+ on correct board — board may be wrong)"
                )

        detail = (
            f"{num_episodes} episodes, board identical across resets, "
            f"{len(boards[0])} hexes, legal moves: "
            + "/".join(str(n) for n in legal_counts)
        )
        return True, detail
    finally:
        env.close()


def test_pilot_stats(megamek_dir, port, verbose):
    """Pilot stats: both units in mirror matchup have identical gunnery/piloting."""
    config = base_config(megamek_dir, port,
                         max_game_rounds=3)

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        obs, info = env.reset()
        raw_obs = env.unwrapped._last_raw_obs
        units = raw_obs.get("units", [])

        if len(units) != 2:
            return False, f"Expected 2 units, got {len(units)}"

        for i, unit in enumerate(units):
            if "gunnery" not in unit or "piloting" not in unit:
                return False, (
                    f"Unit {i} ({unit.get('chassis', '?')} {unit.get('model', '?')}) "
                    f"missing gunnery/piloting fields (keys: {list(unit.keys())})"
                )

        u0, u1 = units[0], units[1]
        g0, g1 = u0["gunnery"], u1["gunnery"]
        p0, p1 = u0["piloting"], u1["piloting"]

        if verbose:
            print(f"    Unit 0: {u0['chassis']} {u0['model']} — gunnery={g0}, piloting={p0}")
            print(f"    Unit 1: {u1['chassis']} {u1['model']} — gunnery={g1}, piloting={p1}")

        if g0 != g1:
            return False, f"Gunnery mismatch: unit 0 has {g0}, unit 1 has {g1}"
        if p0 != p1:
            return False, f"Piloting mismatch: unit 0 has {p0}, unit 1 has {p1}"

        # Play out the episode so the JVM exits cleanly
        steps, terminated, truncated = play_out(env, info)
        if not (terminated or truncated):
            return False, f"Episode did not end after {steps} steps"

        return True, f"Both units: gunnery={g0}, piloting={p0}"
    finally:
        env.close()


def test_spatial_action_space(megamek_dir, port, verbose):
    """Spatial action space: reset + random steps with per-hex dest/facing masks."""
    config = base_config(megamek_dir, port,
                         action_space_type="hierarchical",
                         max_game_rounds=10)

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    try:
        obs, info = env.reset()

        # Check obs shape
        bw = config.resolved_board_width
        bh = config.resolved_board_height
        expected_size = compute_obs_size_spatial(bw, bh)
        if obs.shape != (expected_size,):
            return False, f"obs shape {obs.shape} != expected ({expected_size},)"

        # Check action_mask structure
        mask = info["action_mask"]
        if not isinstance(mask, dict):
            return False, f"Expected action_mask dict, got {type(mask).__name__}"
        if "dest_mask" not in mask or "facing_mask" not in mask:
            return False, f"Missing mask keys: {list(mask.keys())}"
        if mask["dest_mask"].shape != (bw * bh,):
            return False, f"dest_mask shape {mask['dest_mask'].shape} != ({bw * bh},)"
        if mask["facing_mask"].shape != (bw * bh, 6):
            return False, f"facing_mask shape {mask['facing_mask'].shape} != ({bw * bh}, 6)"

        n_valid_dests = int(mask["dest_mask"].sum())
        if n_valid_dests == 0:
            return False, "No valid destinations after reset"

        # Run a few random steps
        steps_taken = 0
        while True:
            action = _random_action(info, hierarchical=True)
            obs, reward, terminated, truncated, info = step_checked(env, action)
            steps_taken += 1

            if verbose and steps_taken <= 5:
                n_dests = int(info["action_mask"]["dest_mask"].sum()) if not (terminated or truncated) else 0
                print(f"    Step {steps_taken}: action={action}, reward={reward:+.3f}, "
                      f"dests={n_dests}")

            if terminated or truncated:
                break
            if steps_taken >= 200:
                break

        outcome = info.get("game_outcome", 0)
        return True, (
            f"{steps_taken} steps, {n_valid_dests} initial dests, "
            f"game_outcome={outcome}"
        )
    finally:
        env.close()


def flat_move_matrix(obs: np.ndarray, n: int) -> np.ndarray:
    """The first *n* rows of a flat observation's per-move block, (n, MOVE_FEATURES).

    The block follows the base features (``OBS_SIZE``: units, global, tactical;
    ``observation.flatten_observation``); a flat observation has no board grid.
    """
    return obs[OBS_SIZE: OBS_SIZE + n * MOVE_FEATURES].reshape(n, MOVE_FEATURES)


# Per-move features the Java bridge does not emit: ``flatten_observation`` reads
# them from legal-move fields only the sim produces (``sim/game.py``,
# ``sim/obs_los.py``), so on the Java env (the only place this flat-mode check
# runs) they are 0 on every row. The sim is the training backend and the Java
# env no longer keeps feature parity (CLAUDE.md), so the fields are not added
# to the bridge. The check holds these features to exactly 0 instead of to the
# within-step variance rule: it fails the day the bridge starts emitting them.
JAVA_UNEMITTED_MOVE_FEATURES = {
    "defensive_partial_cover": (
        "legal-move field `defensive_partial_cover_per_enemy` is sim-only "
        "(not in ObservationBuilder / RLBotClient)"
    ),
    "offensive_partial_cover": (
        "legal-move field `offensive_partial_cover_per_enemy` is sim-only "
        "(not in ObservationBuilder / RLBotClient)"
    ),
}
_UNEMITTED_IDX = {
    MOVE_FEATURE_NAMES.index(name): name for name in JAVA_UNEMITTED_MOVE_FEATURES
}


def tally_move_matrix(move_matrix: np.ndarray, constant_count: list,
                      nonzero_unemitted: dict) -> None:
    """Count, per feature, whether *move_matrix*'s column is constant, and the
    rows on which a feature of ``JAVA_UNEMITTED_MOVE_FEATURES`` is not 0."""
    for f in range(MOVE_FEATURES):
        col = move_matrix[:, f]
        if np.all(col == col[0]):
            constant_count[f] += 1
        if f in _UNEMITTED_IDX:
            nz = int(np.count_nonzero(col))
            if nz:
                name = _UNEMITTED_IDX[f]
                nonzero_unemitted[name] = nonzero_unemitted.get(name, 0) + nz


def feature_distribution_failures(constant_count: list, total_steps: int,
                                  nonzero_unemitted: dict) -> list:
    """Failure messages of the feature-distribution check: a feature constant
    within every multi-move step (dead weight), unless the bridge does not emit
    it; a feature the bridge does not emit that is not 0 on every row."""
    failures = []
    dead = [
        MOVE_FEATURE_NAMES[f] for f in range(MOVE_FEATURES)
        if constant_count[f] == total_steps and f not in _UNEMITTED_IDX
    ]
    if dead:
        failures.append(
            f"Dead weight features (100% constant within-step): {', '.join(dead)}")
    if nonzero_unemitted:
        failures.append(
            "Features listed as not emitted by the Java bridge are non-zero "
            "(update JAVA_UNEMITTED_MOVE_FEATURES): "
            + ", ".join(f"{k} on {v} rows" for k, v in sorted(nonzero_unemitted.items())))
    return failures


def test_feature_distributions(megamek_dir, port, verbose):
    """Feature distributions: per-move features must vary between legal moves."""
    # Flat-only check (the per-move block exists only in the Java env's flat
    # mode); default.yaml is hierarchical, so ask for flat as the pytest wrapper does.
    config = base_config(megamek_dir, port, max_game_rounds=50,
                         action_space_type="flat")
    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)

    max_moves = config.max_legal_moves

    constant_count = [0] * MOVE_FEATURES
    nonzero_unemitted: dict = {}
    total_multi_move_steps = 0

    try:
        for ep in range(2):
            obs, info = env.reset()
            # Collect from reset obs (cap at max_legal_moves — obs is zero-padded beyond that)
            n = min(info.get("n_legal_moves", 0), max_moves)
            if n >= 2:
                move_matrix = flat_move_matrix(obs, n)
                tally_move_matrix(move_matrix, constant_count, nonzero_unemitted)
                total_multi_move_steps += 1

            step = 0
            while True:
                n_legal = info.get("n_legal_moves", 0)
                action = np.random.randint(0, max(n_legal, 1))
                obs, reward, terminated, truncated, info = step_checked(env, action)
                step += 1

                if terminated or truncated:
                    break

                n = min(info.get("n_legal_moves", 0), max_moves)
                if n >= 2:
                    move_matrix = flat_move_matrix(obs, n)
                    tally_move_matrix(move_matrix, constant_count, nonzero_unemitted)
                    total_multi_move_steps += 1

                if step >= 500:
                    break
    finally:
        env.close()

    if total_multi_move_steps < 5:
        return None, f"Insufficient data ({total_multi_move_steps} multi-move steps)"

    # Report
    print(f"    Per-Move Feature Distributions ({total_multi_move_steps} multi-move steps):")
    print(f"    {'Feature':<22s} {'Constant%':>9s}  Status")
    for f in range(MOVE_FEATURES):
        pct = constant_count[f] / total_multi_move_steps * 100
        name = MOVE_FEATURE_NAMES[f]
        if name in JAVA_UNEMITTED_MOVE_FEATURES:
            status = ("NOT EMITTED, 0" if name not in nonzero_unemitted
                      else f"NOT EMITTED, NON-ZERO on {nonzero_unemitted[name]} rows")
        elif pct == 100.0:
            status = "DEAD WEIGHT"
        elif pct > 80.0:
            status = "LOW VARIANCE"
        else:
            status = "OK"
        print(f"    {name:<22s} {pct:8.1f}%  {status}")

    failures = feature_distribution_failures(
        constant_count, total_multi_move_steps, nonzero_unemitted)
    if failures:
        return False, "; ".join(failures)
    n_checked = MOVE_FEATURES - len(JAVA_UNEMITTED_MOVE_FEATURES)
    return True, (
        f"{n_checked} per-move features show within-step variance; "
        f"{len(JAVA_UNEMITTED_MOVE_FEATURES)} not emitted by the bridge are 0 on every row"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TESTS = [
    ("Basic Episode", test_basic_episode, 0),
    ("Truncation", test_truncation, 1),
    ("Termination", test_termination, 2),
    ("Persistent Reset", test_persistent_reset, 3),
    ("Cross-Validation", test_cross_validation, 4),
    ("Auto-Wake Pilot", test_auto_wake_pilot, 5),
    ("Fixed Deployment", test_fixed_deployment, 6),
    ("Board Consistency", test_board_consistency, 7),
    ("Pilot Stats", test_pilot_stats, 8),
    ("Feature Distributions", test_feature_distributions, 9),
    ("Spatial Action Space", test_spatial_action_space, 10),
]


def main():
    parser = argparse.ArgumentParser(
        description="Consolidated MegaMek RL smoke test"
    )
    parser.add_argument("--megamek-dir", type=str, default="../megamek")
    parser.add_argument("--port", type=int, default=9999,
                        help="Base port (each test offsets by 0-3)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-step details")
    args = parser.parse_args()

    print("=" * 60)
    print("MegaMek RL Bridge — Consolidated Smoke Test")
    print("=" * 60)
    print(f"  megamek-dir: {args.megamek_dir}")
    print(f"  base port:   {args.port}")
    print()

    results = []
    t_total = time.monotonic()

    for i, (name, test_fn, port_offset) in enumerate(TESTS, 1):
        port = args.port + port_offset
        print(f"[{i}/{len(TESTS)}] {name} (port {port}) ...")

        t0 = time.monotonic()
        signal.alarm(120)
        try:
            passed, detail = test_fn(args.megamek_dir, port, args.verbose)
        except TestTimeout:
            passed, detail = False, "Timed out after 120s"
        except Exception:
            passed, detail = False, traceback.format_exc().strip().split("\n")[-1]
        finally:
            signal.alarm(0)

        elapsed = time.monotonic() - t0
        status = "SKIP" if passed is None else "PASS" if passed else "FAIL"
        mem = read_peak_memory(args.megamek_dir, port)
        mem_str = f" | JVM peak {mem[0]}MB/{mem[1]}MB" if mem else ""
        print(f"  [{status}] {detail} ({elapsed:.1f}s{mem_str})")
        print()
        results.append((name, status))

    elapsed_total = time.monotonic() - t_total
    num_passed = sum(1 for _, st in results if st == "PASS")
    num_skipped = sum(1 for _, st in results if st == "SKIP")
    print("=" * 60)
    skipped = f", {num_skipped} skipped" if num_skipped else ""
    print(f"Results: {num_passed}/{len(results)} passed{skipped} ({elapsed_total:.1f}s)")
    for name, st in results:
        print(f"  {st}: {name}")
    print("=" * 60)

    sys.exit(0 if num_passed + num_skipped == len(results) else 1)


if __name__ == "__main__":
    main()
