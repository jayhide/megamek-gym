"""Run a Java game via MegaMekEnv, collect per-step observation traces."""

from __future__ import annotations

import copy
import json
import logging
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import gymnasium

from megamek_gym.config import MegaMekConfig

logger = logging.getLogger(__name__)


class JavaCollectionError(RuntimeError):
    """A Java trace could not be collected: the JVM went away (crash, kill,
    port taken) before the game ended. Raised instead of returning a short or
    empty trace, so a validation test fails on the cause, not on a count."""


def java_log_path(megamek_dir: str | Path, port: int) -> Path:
    """The JVM log ``JavaProcess`` writes for *port*."""
    return Path(megamek_dir) / f"rl_java_{port}.log"


def check_port_free(megamek_dir: str | Path, port: int) -> None:
    """Raise ``JavaCollectionError`` when something already listens on *port*:
    the new JVM could not bind it, and the collector would connect to whatever
    holds it (another session's JVM) and record that game."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("localhost", port))
        except OSError as e:
            raise JavaCollectionError(
                f"Java trace on port {port}: the port is already in use ({e}); "
                f"another JVM or session holds it (log {java_log_path(megamek_dir, port)})") from e


def collection_error(megamek_dir: str | Path, port: int, what: str,
                     n_steps: int | None = None, tail: int = 15) -> JavaCollectionError:
    """A ``JavaCollectionError`` naming the port, the steps collected so far,
    the JVM log and its last lines."""
    log = java_log_path(megamek_dir, port)
    try:
        lines = log.read_text(errors="replace").splitlines()[-tail:]
        log_tail = "\n  ".join(lines) if lines else "(empty)"
    except OSError:
        log_tail = "(log not found)"
    steps = "" if n_steps is None else f" after {n_steps} recorded steps"
    return JavaCollectionError(
        f"Java trace on port {port}: {what}{steps}. JVM log {log}:\n  {log_tail}")


class CrashObservation(ConnectionError):
    """The bridge sent its CRASH observation (``raise_if_crash``). A
    ``ConnectionError``, so the socket collectors' handlers turn it into a
    ``JavaCollectionError`` with the JVM log like a dropped connection."""


def raise_if_crash(obs: dict) -> dict:
    """Return *obs*, or raise ``CrashObservation`` when it is the bridge's CRASH
    observation (see ``check_crash_observation``)."""
    if obs.get("phase") == "CRASH":
        raise CrashObservation("the bridge sent a CRASH observation (the game failed "
                               "on the Java side)")
    return obs


def check_crash_observation(obs: dict, megamek_dir: str | Path, port: int,
                            n_steps: int | None = None) -> None:
    """Raise ``JavaCollectionError`` (with the JVM log) when *obs* is the bridge's
    CRASH observation: ``RLGameRunner`` sends one (``phase: "CRASH"``, terminated,
    no units) when a game fails on the Java side, e.g. the game server could not
    bind its port. It ends the game like a terminal observation, so a collector
    that took it as one recorded a "trace" with no game in it."""
    if obs.get("phase") == "CRASH":
        raise collection_error(megamek_dir, port,
                               "the bridge sent a CRASH observation (the game failed "
                               "on the Java side)", n_steps)


@dataclass
class StepTrace:
    """One step of a Java game."""
    step_idx: int
    raw_obs: dict  # Full Java observation (deep-copied)
    action_taken: int  # Flat move index sent to Java


@dataclass
class GameTrace:
    """Complete trace of a Java game."""
    steps: list[StepTrace] = field(default_factory=list)
    rl_owner_id: int = 0
    config: MegaMekConfig | None = None


def _inject_state_via_env(inner_env, raw_obs: dict, state_spec: dict) -> dict:
    """Send inject_state through the MegaMekEnv's socket and read the updated obs.

    Args:
        inner_env: The unwrapped MegaMekEnv instance (has _sock, _reader).
        raw_obs: Current raw observation (used to resolve entity IDs).
        state_spec: State injection spec with "entities" list (owner-based).

    Returns:
        Updated raw observation dict reflecting the injected state.
    """
    # Resolve owner -> entity ID from observation
    owner_to_id = {}
    for unit in raw_obs.get("units", []):
        owner_to_id[unit["owner"]] = unit["id"]

    entities = []
    for spec in state_spec.get("entities", []):
        owner = spec.get("owner")
        if owner is None:
            continue
        entity_id = owner_to_id.get(owner)
        if entity_id is None:
            logger.warning("inject_state: no entity for owner %d", owner)
            continue
        entry = {k: v for k, v in spec.items() if k != "owner"}
        entry["id"] = entity_id
        entities.append(entry)

    msg = {"type": "inject_state", "entities": entities}
    # building state (megamek 4df46c5cb8 and later): CF / basement of hexes
    if state_spec.get("buildings"):
        msg["buildings"] = state_spec["buildings"]
    logger.info("Sending inject_state via env: %d entities", len(entities))
    payload = json.dumps(msg) + "\n"
    inner_env._sock.sendall(payload.encode("utf-8"))

    # Read the updated observation (Java re-enumerates and re-sends)
    line = inner_env._reader.readline()
    if not line:
        raise ConnectionError("Java bridge closed the connection after inject_state")
    updated_obs = json.loads(line)
    # The bridge refuses keys it cannot apply to a unit the real Princess owns
    # (megamek RLBotClient.OWNER_ONLY_KEYS: prone, armor, internal, crit_state,
    # position); until 2026-11-26 it dropped them silently.
    if updated_obs.get("inject_rejected"):
        raise ValueError(f"inject_state refused by the bridge: {updated_obs['inject_rejected']} "
                         f"(spec {entities})")

    # Update the env's cached raw obs so step() stays consistent
    inner_env._last_raw_obs = updated_obs
    logger.info("inject_state applied, updated observation received")
    return updated_obs


_SPRINT_RESET_LOCK = threading.Lock()


def collect_game_trace(
    megamek_dir: str,
    port: int = 9999,
    max_rounds: int = 10,
    action_fn: Callable[[dict, list], int] | None = None,
    rl_unit: str = "Trebuchet TBT-5S",
    opponent_unit: str | list[str] = "Trebuchet TBT-5S",
    board: str = "Map Set 6/16x17 Woodland",
    rl_fixed_coords: tuple[int, int] = (14, 1),
    opponent_fixed_coords: tuple[int, int] | list[tuple[int, int]] = (1, 15),
    num_opponents: int = 1,
    firing_strategy: str = "naive",
    initial_state: dict | None = None,
    scripted_rolls_path: str = "",
    rng_seed: int = -1,
    forced_withdrawal: bool = False,
    tacops_sprint: bool = False,
    step_state: dict | None = None,
    auto_wake_pilot: bool = False,
) -> GameTrace:
    """Play a Java game and return all raw observations.

    Args:
        megamek_dir: Path to MegaMek checkout.
        port: TCP port for the Java bridge.
        max_rounds: Max game rounds before truncation.
        action_fn: Callable(raw_obs, legal_moves) -> move_index.
                   Defaults to always action 0 (stand still).
        rl_unit: RL player's mech.
        opponent_unit: Opponent mech(s). String or list of strings.
        rl_fixed_coords: Fixed starting hex for RL unit.
        opponent_fixed_coords: Fixed starting hex(es) for opponent(s).
        num_opponents: Number of opponents (auto-derived from opponent_unit if list).
        firing_strategy: "naive" or "princess".
        initial_state: Optional state injection spec. Dict with "entities" list,
            each containing "owner" (int) and optional "heat", "prone", "armor",
            "internal" fields. Entity IDs are resolved from the first observation.
        scripted_rolls_path: Path to JSON file with predetermined rolls for
            deterministic RNG. Empty string (default) uses normal RNG.
        forced_withdrawal: Princess follows MegaMek's Forced Withdrawal rule
            (harness default off, as the sim; upstream Princess default on).
        tacops_sprint: the TacOps sprinting game option (megamek branch
            ``rl-sprint``): a ``JavaProcess`` argument only, passed to the
            env's JVM for this game (the Java Gymnasium env has no sprint
            setting).
        step_state: an inject_state spec (as *initial_state*) sent again before
            every RL move after the first observation; the trace keeps each
            observation as Java sent it, before the injection (a unit's heat
            after the heat phase, say), and the move is chosen on the updated
            one.
        auto_wake_pilot: the bridge's ``autoWakePilot`` (RLBotClient.java:715:
            the RL client wakes its copy of a knocked-out pilot and is offered
            a conscious pilot's moves). Off by default since 2026-12-17, as
            ``MegaMekConfig`` (T-361); on only to pin that mode.

    Returns:
        GameTrace with all step observations.
    """
    # Auto-derive num_opponents from opponent_unit if it's a list
    if isinstance(opponent_unit, list):
        num_opponents = len(opponent_unit)

    config = MegaMekConfig(
        megamek_dir=megamek_dir,
        rl_port=port,
        rl_unit=rl_unit,
        opponent_unit=opponent_unit,
        num_opponents=num_opponents,
        board=board,
        max_game_rounds=max_rounds,
        rl_fixed_coords=rl_fixed_coords,
        opponent_fixed_coords=opponent_fixed_coords,
        firing_strategy=firing_strategy,
        max_rotating_round_saves=0,
        auto_wake_pilot=auto_wake_pilot,
        backend="java",
        action_space_type="flat",
        scripted_rolls_path=scripted_rolls_path,
        rng_seed=rng_seed,
        forced_withdrawal=forced_withdrawal,
    )

    check_port_free(megamek_dir, port)
    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)
    inner = env.unwrapped
    trace = GameTrace(config=config)
    if tacops_sprint:
        import megamek_gym.env as env_module
        from megamek_gym.java_process import JavaProcess

        class _SprintJava(JavaProcess):
            def __init__(self, *a, **kw):
                super().__init__(*a, tacops_sprint=True, **kw)
        # the env builds its JavaProcess on reset (the module's name): swapped
        # for this reset only, one sprint reset at a time across threads
        _SPRINT_RESET_LOCK.acquire()
        inner_java_cls = env_module.JavaProcess
        env_module.JavaProcess = _SprintJava

    try:
        try:
            _obs, _info = env.reset()
        except Exception as e:
            raise collection_error(megamek_dir, port, f"reset failed ({e})", 0) from e
        finally:
            if tacops_sprint:
                env_module.JavaProcess = inner_java_cls
                _SPRINT_RESET_LOCK.release()
        raw = inner._last_raw_obs
        check_crash_observation(raw, megamek_dir, port, 0)
        trace.rl_owner_id = inner._rl_owner_id

        # Inject initial state if requested (send via env's socket, read updated obs)
        if initial_state is not None:
            try:
                raw = _inject_state_via_env(inner, raw, initial_state)
            except (ConnectionError, OSError, json.JSONDecodeError) as e:
                raise collection_error(megamek_dir, port, str(e), 0) from e
            check_crash_observation(raw, megamek_dir, port, 0)

        step_idx = 0
        trace.steps.append(StepTrace(
            step_idx=step_idx,
            raw_obs=copy.deepcopy(raw),
            action_taken=-1,  # No action for initial obs
        ))

        while True:
            if raw.get("terminated") or raw.get("truncated"):
                break
            if step_state is not None and step_idx > 0:
                try:
                    raw = _inject_state_via_env(inner, raw, step_state)
                except (ConnectionError, OSError, json.JSONDecodeError) as e:
                    raise collection_error(megamek_dir, port, str(e), len(trace.steps)) from e
                check_crash_observation(raw, megamek_dir, port, len(trace.steps))
            legal_moves = raw.get("legal_moves", [])

            if action_fn is not None:
                action = action_fn(raw, legal_moves)
            else:
                action = 0  # Stand still

            action = max(0, min(action, len(legal_moves) - 1)) if legal_moves else 0

            # Step through the Java env (flat action space)
            try:
                _obs, _reward, terminated, truncated, _info = env.step(action)
            except (ConnectionError, OSError, json.JSONDecodeError) as e:
                # a partial line from a JVM killed mid-write, or a dropped socket
                raise collection_error(megamek_dir, port, f"step failed ({e})",
                                       len(trace.steps)) from e
            if _info.get("java_crash"):
                # MegaMekEnv turns a lost JVM into a terminal step with an
                # empty observation; for a trace that is an error, not an end
                raise collection_error(megamek_dir, port, "the JVM was lost mid-game "
                                       "(MegaMekEnv reported java_crash)", len(trace.steps))
            raw = inner._last_raw_obs
            check_crash_observation(raw, megamek_dir, port, len(trace.steps))
            step_idx += 1

            trace.steps.append(StepTrace(
                step_idx=step_idx,
                raw_obs=copy.deepcopy(raw),
                action_taken=action,
            ))

            if terminated or truncated:
                break

    finally:
        env.close()

    return trace


def random_action_fn(raw_obs: dict, legal_moves: list) -> int:
    """Pick a random legal move."""
    if not legal_moves:
        return 0
    return random.randint(0, len(legal_moves) - 1)
