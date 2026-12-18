"""Dual-bot game trace collector for scripted movement validation.

Runs a Java game with both units controlled via the RL bridge (opponentType=rl),
following scripted waypoint paths. Bypasses MegaMekEnv since it assumes single-bot
control.
"""

from __future__ import annotations

import copy
import json
import logging
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BufferedReader

from megamek_gym.config import MegaMekConfig
from megamek_gym.java_process import JavaProcess
from megamek_gym.reward import hex_distance
from tests.sim_validation.collector import (
    check_port_free, collection_error, raise_if_crash,
)

logger = logging.getLogger(__name__)


@dataclass
class DualStepTrace:
    """One step of a dual-bot game."""
    step_idx: int
    raw_obs: dict
    action_taken: int
    active_entity_id: int


@dataclass
class MoveValidationStep:
    """Inline validation result for one movement step."""
    step_idx: int
    total_moves: int
    illegal: list[str] = field(default_factory=list)  # detail strings for illegal moves


@dataclass
class DualGameTrace:
    """Complete trace of a dual-bot game."""
    steps: list[DualStepTrace] = field(default_factory=list)
    entity_owners: dict[int, int] = field(default_factory=dict)  # entity_id -> owner
    config: MegaMekConfig | None = None
    move_validation: list[MoveValidationStep] = field(default_factory=list)

    @property
    def rl_owner_id(self) -> int:
        """Identify RL player's owner from starting position."""
        if not self.steps or not self.config or not self.config.rl_fixed_coords:
            return -1
        rl_x, rl_y = self.config.rl_fixed_coords
        first_obs = self.steps[0].raw_obs
        for unit in first_obs.get("units", []):
            if unit["x"] == rl_x and unit["y"] == rl_y:
                return unit["owner"]
        return min(self.entity_owners.values()) if self.entity_owners else -1


class WaypointController:
    """Selects moves that steer a unit toward a sequence of waypoints."""

    def __init__(self, waypoints: list[tuple[int, int]], prefer_run: bool = False,
                 prefer_jump: bool = False):
        self.waypoints = waypoints
        self.target_idx = 0
        self.prefer_run = prefer_run
        self.prefer_jump = prefer_jump

    def select_move(self, legal_moves: list[dict], walk_mp: int) -> int:
        """Pick the legal move index closest to the current waypoint target.

        The movement mode restricts which moves are eligible:

        - walk (default): only walk-speed ground moves (``mp_used <= walk_mp``,
          not a jump).  Standing still is a walk move, so one always exists.
        - ``prefer_run``: run-speed ground moves (``mp_used > walk_mp``).
        - ``prefer_jump``: jump moves.

        If no move of the mode's speed class is legal (e.g. a run patrol
        that cannot run this turn), the closest move of any class is used.
        Advances to the next waypoint when within 1 hex.
        """
        if not legal_moves:
            return 0

        target_x, target_y = self.waypoints[self.target_idx]

        best_idx = 0
        best_dist = float("inf")
        best_is_preferred = False

        for i, move in enumerate(legal_moves):
            dist = hex_distance(move["dest_x"], move["dest_y"], target_x, target_y)
            is_jump = move.get("jumping", False) or move.get("is_jump", False)
            is_run = move["mp_used"] > walk_mp and not is_jump
            if self.prefer_jump:
                is_preferred = is_jump
            elif self.prefer_run:
                is_preferred = is_run
            else:
                is_preferred = not is_run and not is_jump

            # Prefer moves of the right speed class, then closest to target
            if is_preferred and not best_is_preferred:
                best_idx = i
                best_dist = dist
                best_is_preferred = True
            elif is_preferred == best_is_preferred and dist < best_dist:
                best_idx = i
                best_dist = dist
                best_is_preferred = is_preferred

        # Advance waypoint if close enough
        dest = legal_moves[best_idx]
        dist_after = hex_distance(dest["dest_x"], dest["dest_y"], target_x, target_y)
        if dist_after <= 1:
            self.target_idx = (self.target_idx + 1) % len(self.waypoints)

        return best_idx


# Waypoint paths on the 16x17 Woodland board (diagonal traversal through
# varied terrain and elevation). Spaced ~5 hexes apart so each leg takes
# 1-2 turns at walk speed.
WALK_WAYPOINTS_A = [(14, 1), (10, 5), (6, 9), (2, 13), (6, 9), (10, 5)]
WALK_WAYPOINTS_B = [(1, 15), (5, 11), (9, 7), (13, 3), (9, 7), (5, 11)]

# Same paths work for running — with run_mp=8 units just cover more ground per turn
RUN_WAYPOINTS_A = WALK_WAYPOINTS_A
RUN_WAYPOINTS_B = WALK_WAYPOINTS_B

# Firing validation waypoints: converge to positions with light woods between
# them at (6,8), ensuring partial cover triggers. Units orbit at distance ~3
# across the woods line, with excursions to different ranges for diversity.
# All waypoint hexes are clear terrain at elevation 0.
FIRING_WAYPOINTS_A = [(10, 5), (8, 8), (10, 8), (8, 8), (10, 10), (8, 8)]
FIRING_WAYPOINTS_B = [(5, 11), (5, 8), (3, 8), (5, 8), (3, 10), (5, 8)]

# Downtown (City) board waypoints for Jenner JR7-D (jump_mp=5).
# All clear/road hexes. Routes cross through Heavy building clusters
# (cf=90, bldg_elev=4-10) on both flanks of the central hardened block.
# Path A goes south via the east side; Path B goes north via the west side.
DOWNTOWN_JUMP_WAYPOINTS_A = [
    (13, 1),   # start (north clear)
    (10, 4),   # near NE heavy buildings (9,1-2), (10,2-3)
    (8, 6),    # gap between medium buildings and hardened block
    (6, 10),   # west of hardened block
    (4, 11),   # adjacent to SW heavy cluster (5,11-13)
    (1, 15),   # south end
]
DOWNTOWN_JUMP_WAYPOINTS_B = [
    (1, 15),   # start (south clear)
    (3, 8),    # through west medium building area
    (6, 6),    # between medium and hardened buildings
    (9, 3),    # near NE heavy buildings
    (13, 1),   # north end
]


def make_hold_action(facings: dict[int, int] | None = None,
                     stay_prone: tuple[int, ...] = ()) -> Callable[[dict, int, list], int]:
    """Build an ``action_fn`` for ``collect_dual_game_trace``: both units stay in their hex.

    Each unit turns in place to its target facing when it is not already there and
    otherwise stands still (move 0, no MP), so the firing geometry is fixed and both
    fire as non-moving attackers at a non-moving target.

    Args:
        facings: owner -> absolute facing (0-5) to hold. Owners not listed face the
            (single) enemy.
        stay_prone: owners that never spend MP while prone (move 0 keeps a prone
            unit down), for prone-firing geometry.
    """
    facings = facings or {}

    def action(obs: dict, owner: int, legal_moves: list[dict]) -> int:
        me = next((u for u in obs.get("units", []) if u.get("owner") == owner), None)
        enemy = next((u for u in obs.get("units", []) if u.get("owner") != owner), None)
        if me is None or enemy is None or not legal_moves:
            return 0
        if owner in facings:
            want = facings[owner]
        else:
            from megamek_gym.sim.princess import _hex_direction
            want = _hex_direction(me["x"], me["y"], enemy["x"], enemy["y"])
        end_prone = bool(me.get("prone")) and owner in stay_prone
        if me["facing"] == want and bool(me.get("prone")) == end_prone:
            return 0
        turns = [(m["mp_used"], i) for i, m in enumerate(legal_moves)
                 if (m["dest_x"], m["dest_y"]) == (me["x"], me["y"]) and m["facing"] == want
                 and not m.get("jumping", False) and bool(m.get("prone", False)) == end_prone]
        return min(turns)[1] if turns else 0

    return action


hold_and_face_enemy = make_hold_action()


def make_wade_action(board, wader: int = 0) -> Callable[[dict, int, list], int]:
    """Build an ``action_fn``: owner *wader* walks into depth-1 water whenever
    it stands outside it (the cheapest such legal move) and out of it to the
    nearest dry hex when it stands in it (a water-entry roll every other round,
    Entity.checkWaterMove); the other unit holds."""
    hold = make_hold_action()

    def action(obs: dict, owner: int, legal_moves: list[dict]) -> int:
        me = next((u for u in obs.get("units", []) if u.get("owner") == owner), None)
        if owner != wader or me is None or me.get("prone") or not legal_moves:
            return hold(obs, owner, legal_moves)
        in_water = board.water_depth(me["x"], me["y"]) >= 1
        picks = sorted(
            (board.hex_distance(me["x"], me["y"], m["dest_x"], m["dest_y"]), m["mp_used"], i)
            for i, m in enumerate(legal_moves)
            if not m.get("jumping") and (m["dest_x"], m["dest_y"]) != (me["x"], me["y"])
            and not board.on_bridge_deck(m["dest_x"], m["dest_y"])
            and ((board.water_depth(m["dest_x"], m["dest_y"]) == 1) != in_water))
        return picks[0][2] if picks else hold(obs, owner, legal_moves)

    return action


def _find_walk_mp(obs: dict, entity_id: int) -> int:
    """Extract the entity's current walk MP (``mp_walk``) from the observation."""
    for unit in obs.get("units", []):
        if unit.get("id") == entity_id:
            return unit["mp_walk"]
    raise KeyError(f"entity {entity_id} not in observation units")


def _find_entity_owner(obs: dict, entity_id: int) -> int:
    """Find the owner of a given entity."""
    for unit in obs.get("units", []):
        if unit.get("id") == entity_id:
            return unit.get("owner", -1)
    return -1


def _resolve_entity_ids(obs: dict, state_spec: dict) -> dict:
    """Build inject_state message with entity IDs resolved from observation.

    The state_spec uses "owner" to identify entities. This function maps
    owner IDs to entity IDs from the observation's units list.

    Args:
        obs: The first observation from Java (contains units with id/owner).
        state_spec: State injection spec with "entities" list, each having
            "owner" and optional state fields.

    Returns:
        inject_state message dict with entity IDs filled in.
    """
    # Build owner -> entity_id mapping
    owner_to_id = {}
    for unit in obs.get("units", []):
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
        # Copy spec and replace owner with resolved id
        entry = {k: v for k, v in spec.items() if k != "owner"}
        entry["id"] = entity_id
        entities.append(entry)

    msg = {"type": "inject_state", "entities": entities}
    # Building state (megamek branch rl-building-fields): a top-level list of
    # {"x", "y", "cf" / "basement" / "basement_collapsed"}, applied to the
    # server's board and broadcast
    if state_spec.get("buildings"):
        msg["buildings"] = state_spec["buildings"]
    return msg


def _send_inject_state(
    sock: socket.socket,
    reader,
    obs: dict,
    state_spec: dict,
) -> dict:
    """Send inject_state message and read the updated observation.

    Args:
        sock: Connected socket to Java bridge.
        reader: Line-buffered reader on the socket.
        obs: Current observation (used to resolve entity IDs).
        state_spec: State injection spec (owner-based).

    Returns:
        Updated observation dict reflecting the injected state.
    """
    msg = _resolve_entity_ids(obs, state_spec)
    logger.info("Sending inject_state: %d entities", len(msg.get("entities", [])))
    payload = json.dumps(msg) + "\n"
    sock.sendall(payload.encode("utf-8"))

    # Read the updated observation (Java re-enumerates and re-sends)
    line = reader.readline()
    if not line:
        raise ConnectionError("Java bridge closed the connection after inject_state")
    updated_obs = raise_if_crash(json.loads(line))
    logger.info("Received updated observation after inject_state")
    return updated_obs


def collect_dual_game_trace(
    megamek_dir: str,
    port: int = 9999,
    max_rounds: int = 15,
    movement_mode: str = "walk",
    rl_unit: str = "Trebuchet TBT-5S",
    opponent_unit: str = "Trebuchet TBT-5S",
    board: str = "Map Set 6/16x17 Woodland",
    rl_fixed_coords: tuple[int, int] = (14, 1),
    opponent_fixed_coords: tuple[int, int] = (1, 15),
    initial_state: dict | None = None,
    waypoints_a: list[tuple[int, int]] | None = None,
    waypoints_b: list[tuple[int, int]] | None = None,
    firing_strategy: str = "none",
    rng_seed: int = -1,
    on_observation: Callable[[socket.socket, BufferedReader, dict, int], None] | None = None,
    action_fn: Callable[[dict, int, list], int] | None = None,
    state_fn: Callable[[dict, int], dict | None] | None = None,
    tacops_sprint: bool = False,
    auto_wake_pilot: bool = False,
) -> DualGameTrace:
    """Play a dual-bot Java game with scripted waypoint movement.

    Both units are RL-controlled (opponentType=rl). Returns traces for
    all movement steps.

    Args:
        megamek_dir: Path to MegaMek checkout.
        port: TCP port for the Java bridge.
        max_rounds: Max game rounds before truncation.
        movement_mode: "walk" (walk-speed ground moves only), "run" or "jump"
            (run / jump moves when one is legal) — see WaypointController.select_move.
        rl_unit: RL player's mech.
        opponent_unit: Opponent mech.
        board: Board name.
        rl_fixed_coords: Fixed starting hex for RL unit.
        opponent_fixed_coords: Fixed starting hex for opponent.
        initial_state: Optional state injection spec. Dict with "entities" list,
            each containing "owner" (int) and optional "heat", "prone", "armor",
            "internal" fields. Entity IDs are resolved from the first observation.
            Example: {"entities": [{"owner": 0, "prone": True, "heat": 10}]}
        waypoints_a: Custom waypoints for first player (default: diagonal patrol).
        waypoints_b: Custom waypoints for second player (default: diagonal patrol).
        firing_strategy: Firing strategy for both bots ("none", "naive", "princess").
        on_observation: Optional callback invoked after receiving each observation
            and before sending the action. Receives (sock, reader, obs, step_idx).
            Can send additional protocol messages (e.g. validate_moves) inline.
        action_fn: Optional callable(obs, owner, legal_moves) -> move index that
            replaces the waypoint controllers for both units (e.g.
            ``hold_and_face_enemy`` for a stationary firing duel).
        state_fn: Optional callable(obs, owner) -> state fields (no "owner" key) or
            None, called on every movement observation after the first injection:
            the fields are injected into the active unit before it moves (e.g. to
            hold a unit at a heat level round after round), and the recorded
            observation is the one Java sends back after the injection.
    """
    prefer_run = movement_mode == "run"
    prefer_jump = movement_mode == "jump"

    config = MegaMekConfig(
        megamek_dir=megamek_dir,
        rl_port=port,
        rl_unit=rl_unit,
        opponent_unit=opponent_unit,
        board=board,
        max_game_rounds=max_rounds,
        rl_fixed_coords=rl_fixed_coords,
        opponent_fixed_coords=opponent_fixed_coords,
        firing_strategy=firing_strategy,
        opponent_type="rl",
        max_rotating_round_saves=0,
        auto_wake_pilot=auto_wake_pilot,   # off by default since 2026-12-17 (T-361)
    )

    # Extract scalar values from config (multi-opponent normalization wraps
    # these in lists, but JavaProcess expects scalar str/tuple)
    opp_unit = config.opponent_unit[0] if isinstance(config.opponent_unit, list) else config.opponent_unit
    opp_coords = config.opponent_fixed_coords[0] if isinstance(config.opponent_fixed_coords, list) else config.opponent_fixed_coords

    # Start Java process
    java = JavaProcess(
        megamek_dir=config.megamek_dir,
        rl_unit=config.rl_unit,
        opponent_unit=opp_unit,
        board=config.board,
        port=config.rl_port,
        timeout_minutes=config.java_timeout_minutes,
        max_rotating_round_saves=config.max_rotating_round_saves,
        firing_strategy=config.firing_strategy,
        max_game_rounds=config.max_game_rounds,
        rl_fixed_coords=config.rl_fixed_coords,
        opponent_fixed_coords=opp_coords,
        opponent_type=config.opponent_type,
        auto_wake_pilot=config.auto_wake_pilot,
        rng_seed=rng_seed,
        tacops_sprint=tacops_sprint,
    )
    check_port_free(megamek_dir, port)
    java.start()

    trace = DualGameTrace(config=config)

    # Connect to the bridge socket
    sock = None
    try:
        # Wait for Java to start listening
        for attempt in range(60):
            try:
                sock = socket.create_connection(("localhost", port), timeout=5)
                break
            except (ConnectionRefusedError, OSError):
                time.sleep(1)
        else:
            raise ConnectionError(f"Could not connect to Java bridge on port {port}")

        sock.settimeout(60)
        reader = sock.makefile("r", encoding="utf-8")

        # Waypoint controllers — keyed by owner ID once we learn them
        controllers: dict[int, WaypointController] = {}
        # We'll assign controllers by order of first appearance:
        # first entity seen gets waypoints A, second gets waypoints B
        wp_a = waypoints_a if waypoints_a is not None else (
            RUN_WAYPOINTS_A if prefer_run else WALK_WAYPOINTS_A)
        wp_b = waypoints_b if waypoints_b is not None else (
            RUN_WAYPOINTS_B if prefer_run else WALK_WAYPOINTS_B)
        owners_seen: list[int] = []

        state_injected = False
        step_idx = 0

        while True:
            line = reader.readline()
            if not line:
                # A dual-bot game always ends with a terminal observation;
                # a closed socket before it is a lost JVM, never a result
                raise ConnectionError("Java bridge closed the connection before "
                                      "the terminal observation")

            obs = raise_if_crash(json.loads(line))

            # Terminal observation
            if obs.get("terminated") or obs.get("truncated"):
                trace.steps.append(DualStepTrace(
                    step_idx=step_idx,
                    raw_obs=copy.deepcopy(obs),
                    action_taken=-1,
                    active_entity_id=obs.get("active_entity_id", -1),
                ))
                break

            # Inject initial state on first non-terminal observation.
            # Track whether we just injected so we can skip the observation
            # callback on this step — sending validate_moves immediately
            # after inject_state desynchronizes the Java bridge protocol
            # (Java reads validate_moves as the inject_state loop's exit
            # message and tries to parse it as an action).
            just_injected = False
            if initial_state and not state_injected:
                obs = _send_inject_state(
                    sock, reader, obs, initial_state,
                )
                state_injected = True
                just_injected = True

            active_id = obs.get("active_entity_id", -1)
            owner = _find_entity_owner(obs, active_id)
            if state_fn is not None and owner >= 0:
                fields = state_fn(obs, owner)
                if fields:
                    obs = _send_inject_state(
                        sock, reader, obs, {"entities": [dict(fields, owner=owner)]})
                    just_injected = True
            legal_moves = obs.get("legal_moves", [])

            # Record entity owners
            if active_id >= 0 and active_id not in trace.entity_owners:
                trace.entity_owners[active_id] = owner

            # Assign controller on first appearance
            if owner >= 0 and owner not in owners_seen:
                owners_seen.append(owner)
                if len(owners_seen) == 1:
                    controllers[owner] = WaypointController(wp_a, prefer_run, prefer_jump)
                else:
                    controllers[owner] = WaypointController(wp_b, prefer_run, prefer_jump)

            # Select action
            if action_fn is not None:
                action = action_fn(obs, owner, legal_moves) if legal_moves else 0
            elif legal_moves and owner in controllers:
                walk_mp = _find_walk_mp(obs, active_id)
                action = controllers[owner].select_move(legal_moves, walk_mp)
            else:
                action = 0

            # Invoke observation callback (e.g. for inline move validation).
            # Skip on the inject_state step to avoid protocol desync.
            if on_observation is not None and not just_injected:
                on_observation(sock, reader, obs, step_idx)

            # Record trace
            trace.steps.append(DualStepTrace(
                step_idx=step_idx,
                raw_obs=copy.deepcopy(obs),
                action_taken=action,
                active_entity_id=active_id,
            ))

            # Send action
            action_msg = json.dumps({"type": "action", "move_index": action}) + "\n"
            sock.sendall(action_msg.encode("utf-8"))

            step_idx += 1

    except (ConnectionError, OSError, json.JSONDecodeError) as e:
        raise collection_error(megamek_dir, port, f"{type(e).__name__}: {e}",
                               len(trace.steps)) from e
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        java.stop()

    logger.info(
        "Dual-bot trace: %d steps, %d entities, mode=%s",
        len(trace.steps), len(trace.entity_owners), movement_mode,
    )
    return trace


@dataclass
class PositionProbe:
    """Legal move observation at a specific board position."""
    x: int
    y: int
    facing: int
    raw_obs: dict  # Full Java observation with legal_moves
    desc: str = ""  # Human-readable description


@dataclass
class PositionProbeResult:
    """Collection of position probes from a single Java game."""
    probes: list[PositionProbe] = field(default_factory=list)
    entity_owners: dict[int, int] = field(default_factory=dict)
    config: MegaMekConfig | None = None
    rl_entity_id: int = -1

    @property
    def rl_owner_id(self) -> int:
        """RL player's owner from config deploy position."""
        return self.entity_owners.get(self.rl_entity_id, -1)


# BattleForce 2's one ultra-rough hex (rough:2 at 1112) and the units probed
# around it (tests/test_val_bf2.py::TestUltraRough).
ULTRA_ROUGH_HEX = (10, 11)
ULTRA_ROUGH_UNITS = {
    "ultra_rough_trebuchet": "Trebuchet TBT-5S",
    "ultra_rough_locust": "Locust LCT-1V",
    "ultra_rough_jenner": "Jenner JR7-D",
}


def collect_position_probes(
    megamek_dir: str,
    port: int = 9999,
    rl_unit: str = "Trebuchet TBT-5S",
    opponent_unit: str = "Trebuchet TBT-5S",
    board: str = "Map Set 6/16x17 Woodland",
    rl_fixed_coords: tuple[int, int] = (14, 1),
    opponent_fixed_coords: tuple[int, int] = (1, 15),
    positions: list[dict] | None = None,
    rng_seed: int = -1,
    extra_state: dict | None = None,
    retries: int = 3,
    tacops_sprint: bool = False,
) -> PositionProbeResult:
    """Probe legal moves at specific board positions via inject_state.

    Starts ONE Java game, then teleports the RL unit to each position
    via inject_state with x/y/facing fields. Reads the updated observation
    (with re-enumerated legal moves) at each position. No game advancement,
    no PSR risk.

    Args:
        megamek_dir: Path to MegaMek checkout.
        port: TCP port for the Java bridge.
        rl_unit: RL player's mech type.
        opponent_unit: Opponent mech type.
        board: Board name.
        rl_fixed_coords: Initial deploy hex for RL unit.
        opponent_fixed_coords: Initial deploy hex for opponent.
        positions: List of dicts with "x", "y", "facing", optional "desc".
        rng_seed: Java RNG seed (-1 = random).
        extra_state: inject_state fields sent once before the positions (e.g.
            ``{"crit_state": {...}, "crit_state_on_server": True}``: a probe
            unit damaged in an earlier phase, the server's copy included).

    A position may carry more than a hex (megamek branch ``rl-building-fields``):
    ``elevation`` (above the hex surface; 0 on a building hex = inside, the
    default without it is the roof), ``prone`` and ``place_on_server`` (the
    placement goes to the server's copy; needed with ``prone``, which the
    bridge otherwise sends with an entity update whose echo can replace the
    client's copy mid-probe), and ``buildings`` (a list of building-hex specs
    sent with the placement: ``cf``, ``basement``, ``basement_collapsed``).
    A probe whose re-sent observation does not show the unit where it was put
    is sent again, up to *retries* times, then raised.

    Returns:
        PositionProbeResult with one probe per position.
    """
    if not positions:
        return PositionProbeResult()

    config = MegaMekConfig(
        megamek_dir=megamek_dir,
        rl_port=port,
        rl_unit=rl_unit,
        opponent_unit=opponent_unit,
        board=board,
        max_game_rounds=40,
        rl_fixed_coords=rl_fixed_coords,
        opponent_fixed_coords=opponent_fixed_coords,
        firing_strategy="none",
        opponent_type="rl",
        max_rotating_round_saves=0,
        auto_wake_pilot=False,   # a pristine unit on every hex: no pilot state (T-361)
    )

    opp_unit = config.opponent_unit[0] if isinstance(config.opponent_unit, list) else config.opponent_unit
    opp_coords = config.opponent_fixed_coords[0] if isinstance(config.opponent_fixed_coords, list) else config.opponent_fixed_coords

    java = JavaProcess(
        megamek_dir=config.megamek_dir,
        rl_unit=config.rl_unit,
        opponent_unit=opp_unit,
        board=config.board,
        port=config.rl_port,
        timeout_minutes=config.java_timeout_minutes,
        max_rotating_round_saves=config.max_rotating_round_saves,
        firing_strategy=config.firing_strategy,
        max_game_rounds=config.max_game_rounds,
        rl_fixed_coords=config.rl_fixed_coords,
        opponent_fixed_coords=opp_coords,
        opponent_type=config.opponent_type,
        auto_wake_pilot=config.auto_wake_pilot,
        rng_seed=rng_seed,
        tacops_sprint=tacops_sprint,
    )
    check_port_free(megamek_dir, port)
    java.start()

    result = PositionProbeResult(config=config)
    sock = None

    try:
        # Connect to the bridge socket
        for attempt in range(60):
            try:
                sock = socket.create_connection(("localhost", port), timeout=5)
                break
            except (ConnectionRefusedError, OSError):
                time.sleep(1)
        else:
            raise ConnectionError(f"Could not connect to Java bridge on port {port}")

        sock.settimeout(60)
        reader = sock.makefile("r", encoding="utf-8")

        # Read first observation to get entity IDs
        line = reader.readline()
        if not line:
            raise ConnectionError("No initial observation from Java bridge")
        obs = raise_if_crash(json.loads(line))

        if obs.get("terminated") or obs.get("truncated"):
            raise RuntimeError("Game terminated before probing could start")

        # Identify entities
        active_id = obs.get("active_entity_id", -1)
        for unit in obs.get("units", []):
            result.entity_owners[unit["id"]] = unit["owner"]
            if unit["x"] == rl_fixed_coords[0] and unit["y"] == rl_fixed_coords[1]:
                result.rl_entity_id = unit["id"]

        if active_id < 0:
            raise RuntimeError("No active entity in initial observation")

        # The inject_state handler only applies to the ACTIVE entity (the one
        # whose continueMovementFor() is running). In a mirror match both units
        # have the same template, so we probe whichever entity is active.
        # Store its ID so the test can look up the correct owner.
        probe_entity_id = active_id
        result.rl_entity_id = probe_entity_id  # for rl_owner_id property

        # Hexes occupied by OTHER (stationary) units. Teleporting the probe
        # unit onto one would create an illegal stacked state (two units in
        # one hex) that is unreachable in real play: Java still emits its
        # null stand-still move there, while the sim's stacking check drops
        # all moves ending in an enemy-occupied hex. Skip those positions.
        occupied = {
            (unit["x"], unit["y"])
            for unit in obs.get("units", [])
            if unit["id"] != probe_entity_id
        }

        # A damaged probe unit (extra_state): the damage is injected alone,
        # before the positions, and its re-sent observations read, so that the
        # server's entity update carrying it has reached this client before the
        # first position is enumerated (the bridge's client copy is replaced by
        # every update). The positions are then sent alone: an inject with
        # damage makes the client send an entity update, whose echo can replace
        # the copy mid-probe (the observation's units then show the previous
        # position); with ``crit_state_on_server`` the server's copy holds the
        # slots, so every later update carries them.
        if extra_state:
            for _ in range(2):
                sock.sendall((json.dumps({"type": "inject_state", "entities": [
                    {**extra_state, "id": probe_entity_id}]}) + "\n").encode("utf-8"))
                line = reader.readline()
                if not line:
                    raise ConnectionError("Java bridge closed the connection after "
                                          "the probe unit's damage injection")
                raise_if_crash(json.loads(line))
                time.sleep(0.5)

        # Probe each position via inject_state
        for pos in positions:
            if (pos["x"], pos["y"]) in occupied:
                logger.info(
                    "Skipping probe at occupied hex (%d,%d)", pos["x"], pos["y"],
                )
                continue
            entity_spec = {"id": probe_entity_id, "x": pos["x"], "y": pos["y"],
                           "facing": pos["facing"]}
            for key in ("elevation", "prone", "place_on_server"):
                if key in pos:
                    entity_spec[key] = pos[key]
            inject_msg = {"type": "inject_state", "entities": [entity_spec]}
            if pos.get("buildings"):
                inject_msg["buildings"] = pos["buildings"]
            payload = json.dumps(inject_msg) + "\n"
            for attempt in range(retries + 1):
                sock.sendall(payload.encode("utf-8"))
                line = reader.readline()
                if not line:
                    raise ConnectionError(f"Java bridge closed the connection after "
                                          f"inject_state for position {pos}")
                probe_obs = raise_if_crash(json.loads(line))
                if probe_obs.get("inject_rejected"):
                    raise ValueError(f"inject_state refused by the bridge at {pos}: "
                                     f"{probe_obs['inject_rejected']}")
                if not any(k in pos for k in ("elevation", "prone", "place_on_server")):
                    break       # a plain position probe: as before, no read-back
                pu = next((u for u in probe_obs.get("units", [])
                           if u["id"] == probe_entity_id), {})
                want = {"x": pos["x"], "y": pos["y"], "facing": pos["facing"]}
                want.update({k: pos[k] for k in ("elevation", "prone") if k in pos})
                if all(pu.get(k) == v for k, v in want.items()):
                    break
                if attempt == retries:
                    raise RuntimeError(f"probe at {pos}: the observation shows "
                                       f"{ {k: pu.get(k) for k in want} }")
                time.sleep(0.2)

            result.probes.append(PositionProbe(
                x=pos["x"],
                y=pos["y"],
                facing=pos["facing"],
                raw_obs=copy.deepcopy(probe_obs),
                desc=pos.get("desc", ""),
            ))

        # Send a normal action to let Java proceed, then forfeit cleanly
        if obs.get("legal_moves"):
            action_msg = json.dumps({"type": "action", "move_index": 0}) + "\n"
            sock.sendall(action_msg.encode("utf-8"))
            # Read next obs and forfeit
            line = reader.readline()
            if line:
                forfeit_msg = json.dumps({"type": "forfeit"}) + "\n"
                sock.sendall(forfeit_msg.encode("utf-8"))
                reader.readline()  # read terminal response

    except (ConnectionError, OSError, json.JSONDecodeError) as e:
        raise collection_error(megamek_dir, port, f"{type(e).__name__}: {e}",
                               len(result.probes)) from e
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        java.stop()

    logger.info(
        "Position probes: %d/%d probed for %s on %s",
        len(result.probes), len(positions), rl_unit, board,
    )
    return result
