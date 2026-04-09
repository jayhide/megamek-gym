"""Tier 1: Legal move set comparison — highest priority validator.

Compares the set of legal moves enumerated by the Python sim's BFS
against the Java MegaMek LongestPathFinder output.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.sim.board import BOARD, Board, Terrain
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import UNIT_TEMPLATES
from tests.sim_validation.reconstruct import reconstruct_unit, extract_unit_state

# Building type names for diagnostic output
_BLDG_TYPE_NAMES = {1: "Light", 2: "Medium", 3: "Heavy", 4: "Hardened"}


def _match_template(java_unit: dict, *candidates: str) -> str:
    """Match a Java unit dict to a template name by chassis/model.

    Checks the unit's chassis and model fields against the candidate template
    names.  Falls back to the first candidate if no match is found.
    """
    chassis = java_unit.get("chassis", "")
    model = java_unit.get("model", "")
    full_name = f"{chassis} {model}".strip()

    for name in candidates:
        tmpl = UNIT_TEMPLATES.get(name)
        if tmpl is None:
            continue
        if tmpl.name == full_name or name == full_name:
            return name
        # Partial match: chassis matches
        if chassis and tmpl.chassis == chassis:
            return name

    return candidates[0] if candidates else "Trebuchet TBT-5S"


@dataclass
class LegalMoveResult:
    """Results of comparing legal moves for one observation."""
    step_idx: int = 0
    unit_pos: tuple[int, int, int] = (0, 0, 0)  # x, y, facing
    unit_prone: bool = False
    java_move_count: int = 0
    sim_move_count: int = 0

    # Level 1: reachable hex set {(x, y)}
    java_only_hexes: set[tuple[int, int]] = field(default_factory=set)
    sim_only_hexes: set[tuple[int, int]] = field(default_factory=set)
    shared_hexes: int = 0

    # Level 2: (x, y, facing) tuples
    java_only_moves: set[tuple[int, int, int]] = field(default_factory=set)
    sim_only_moves: set[tuple[int, int, int]] = field(default_factory=set)
    shared_moves: int = 0

    # Level 3: walk/run classification mismatches at shared (x, y, facing)
    walk_run_mismatches: list[str] = field(default_factory=list)

    # Level 4: mp_used disagreements at shared (x, y, facing)
    mp_mismatches: list[str] = field(default_factory=list)

    # Step skipped because entity already partially moved this round
    skipped_partial_move: bool = False

    # Diagnostic data (populated for prone steps with extras)
    _sim_moves: list[dict] = field(default_factory=list, repr=False)
    _walk_mp: int = 0

    @property
    def hex_match_rate(self) -> float:
        total = self.shared_hexes + len(self.java_only_hexes) + len(self.sim_only_hexes)
        return self.shared_hexes / total if total > 0 else 1.0

    @property
    def move_match_rate(self) -> float:
        total = self.shared_moves + len(self.java_only_moves) + len(self.sim_only_moves)
        return self.shared_moves / total if total > 0 else 1.0

    @property
    def passed(self) -> bool:
        return (not self.java_only_hexes and not self.sim_only_hexes
                and not self.java_only_moves and not self.sim_only_moves)


@dataclass
class LegalMoveSummary:
    """Aggregate results across all steps."""
    per_step: list[LegalMoveResult] = field(default_factory=list)
    total_java_moves: int = 0
    total_sim_moves: int = 0
    total_shared_hexes: int = 0
    total_java_only_hexes: int = 0
    total_sim_only_hexes: int = 0
    total_shared_moves: int = 0
    total_java_only_moves: int = 0
    total_sim_only_moves: int = 0
    skipped_partial_moves: int = 0

    @property
    def hex_match_rate(self) -> float:
        total = self.total_shared_hexes + self.total_java_only_hexes + self.total_sim_only_hexes
        return self.total_shared_hexes / total if total > 0 else 1.0

    @property
    def move_match_rate(self) -> float:
        total = self.total_shared_moves + self.total_java_only_moves + self.total_sim_only_moves
        return self.total_shared_moves / total if total > 0 else 1.0

    @property
    def passed(self) -> bool:
        return self.total_java_only_hexes == 0 and self.total_sim_only_hexes == 0


def diagnose_prone_extras(result: LegalMoveResult, sim_moves: list[dict],
                          walk_mp: int) -> str:
    """Return detailed diagnostic string for sim-only moves on a prone step."""
    if not result.unit_prone or not result.sim_only_hexes:
        return ""

    sx, sy, sf = result.unit_pos
    lines = [
        f"  Prone step {result.step_idx} at ({sx},{sy},f={sf}) "
        f"walk_mp={walk_mp}: {len(result.sim_only_hexes)} sim-only hexes"
    ]

    # Collect all sim moves that land on sim-only hexes
    extras = []
    for m in sim_moves:
        if (m["dest_x"], m["dest_y"]) in result.sim_only_hexes:
            dx, dy = m["dest_x"] - sx, m["dest_y"] - sy
            dist = abs(dx) + abs(dy)  # rough manhattan; hex distance is close enough for diagnostics
            is_run = m["mp_used"] > walk_mp
            extras.append((m, dist, is_run))

    # Sort by distance then mp
    extras.sort(key=lambda e: (e[1], e[0]["mp_used"]))

    n_run = sum(1 for _, _, r in extras if r)
    n_walk = len(extras) - n_run
    mp_values = sorted(set(e[0]["mp_used"] for e in extras))

    for m, dist, is_run in extras:
        tag = "RUN" if is_run else "WALK"
        lines.append(
            f"    ({m['dest_x']},{m['dest_y']},f={m['facing']}) "
            f"mp={m['mp_used']} hm={m['hexes_moved']} "
            f"psr={m.get('success_probability', 1.0):.2f} {tag} dist~{dist}"
        )

    lines.append(f"  Summary: {n_walk} walk + {n_run} run extras, mp_values={mp_values}")
    return "\n".join(lines)


def _hex_context(board: Board, x: int, y: int) -> str:
    """One-line terrain context for a hex."""
    t = board.terrain(x, y)
    terrain_name = t.name if isinstance(t, Terrain) else Terrain(t).name
    parts = [f"elev={board.elevation(x, y)}", f"terrain={terrain_name}"]
    if board.has_building(x, y):
        btype = _BLDG_TYPE_NAMES.get(board.building_type(x, y), str(board.building_type(x, y)))
        parts.append(f"bldg={btype}")
        parts.append(f"cf={board.building_cf(x, y)}")
        parts.append(f"bldg_elev={board.building_elev(x, y)}")
    depth = board.water_depth(x, y)
    if depth > 0:
        parts.append(f"depth={depth}")
    if board.has_bridge(x, y):
        parts.append(f"bridge_cf={board.bridge_cf(x, y)}")
    return " ".join(parts)


def _filter_reason_str(pre_filter_entry: dict) -> str:
    """Format the Java filter reason from a pre_filter_legal_moves entry."""
    status = pre_filter_entry.get("filter_status", "")
    if not status:
        return "no filter info"
    if status == "illegal":
        reason = pre_filter_entry.get("illegal_reason", "")
        return f"illegal ({reason})" if reason else "illegal (unknown)"
    if status == "building_collapse":
        return "building_collapse"
    if status == "psr":
        prob = pre_filter_entry.get("psr_probability", -1.0)
        return f"psr ({prob:.3f} < 0.3)"
    if status == "legal":
        return "legal"
    return status


def format_mismatch_diagnostic(
    result: LegalMoveResult,
    java_obs: dict,
    board: Board,
) -> str:
    """Build a rich diagnostic string explaining why legal moves disagree.

    For sim-only hexes: looks up the hex in Java's pre_filter_legal_moves to
    show which filter rejected it and why.
    For java-only hexes: shows terrain context to help identify what the sim's
    pathfinder missed.

    Returns empty string if no mismatches.
    """
    if result.passed:
        return ""

    sx, sy, sf = result.unit_pos
    lines = [
        f"=== Step {result.step_idx} at ({sx},{sy},f={sf}) walk_mp={result._walk_mp} ===",
        f"  java={result.java_move_count} moves, sim={result.sim_move_count} moves",
    ]

    # Build pre-filter index: (x, y) -> list of pre-filter move dicts
    pre_filter = java_obs.get("pre_filter_legal_moves", [])
    pf_by_hex: dict[tuple[int, int], list[dict]] = {}
    for pf in pre_filter:
        key = (pf.get("dest_x", -1), pf.get("dest_y", -1))
        pf_by_hex.setdefault(key, []).append(pf)

    # Build sim move index for sim-only hex details
    sim_by_hex: dict[tuple[int, int], list[dict]] = {}
    for m in result._sim_moves:
        key = (m["dest_x"], m["dest_y"])
        sim_by_hex.setdefault(key, []).append(m)

    # Build java move index for java-only hex details
    java_moves = java_obs.get("legal_moves", [])
    java_by_hex: dict[tuple[int, int], list[dict]] = {}
    for m in java_moves:
        key = (m["dest_x"], m["dest_y"])
        java_by_hex.setdefault(key, []).append(m)

    MAX_PER_SECTION = 10

    # --- Sim-only hexes (sim allows, Java rejects) ---
    if result.sim_only_hexes:
        lines.append(f"\n  SIM-ONLY hexes ({len(result.sim_only_hexes)}) "
                     f"-- sim allows, Java rejects:")
        sorted_hexes = sorted(result.sim_only_hexes)
        for hx, hy in sorted_hexes[:MAX_PER_SECTION]:
            ctx = _hex_context(board, hx, hy)

            # Check pre-filter data for Java's reason
            pf_entries = pf_by_hex.get((hx, hy), [])
            if pf_entries:
                # Pick most informative: prefer non-empty illegal_reason,
                # else lowest psr_probability
                best = pf_entries[0]
                for e in pf_entries:
                    if e.get("illegal_reason", ""):
                        best = e
                        break
                    if e.get("psr_probability", -1) > best.get("psr_probability", -1):
                        best = e
                java_filter = _filter_reason_str(best)
                java_detail = (f"mp={best.get('mp_used', '?')} "
                               f"jump={best.get('jumping', '?')}")
            else:
                java_filter = "not in Java pre-filter (unreachable by Java BFS)"
                java_detail = ""

            # Sim move details
            sim_entries = sim_by_hex.get((hx, hy), [])
            if sim_entries:
                sm = sim_entries[0]
                sim_detail = (f"mp={sm['mp_used']} "
                              f"jump={sm.get('is_jump', False)}")
            else:
                sim_detail = ""

            parts = [f"    ({hx},{hy}) {ctx}"]
            parts.append(f"| Java: {java_filter}")
            if java_detail:
                parts.append(java_detail)
            if sim_detail:
                parts.append(f"| sim: {sim_detail}")
            lines.append(" ".join(parts))

        if len(result.sim_only_hexes) > MAX_PER_SECTION:
            lines.append(f"    ...and {len(result.sim_only_hexes) - MAX_PER_SECTION} more")

    # --- Java-only hexes (Java allows, sim rejects) ---
    if result.java_only_hexes:
        lines.append(f"\n  JAVA-ONLY hexes ({len(result.java_only_hexes)}) "
                     f"-- Java allows, sim rejects:")
        sorted_hexes = sorted(result.java_only_hexes)
        for hx, hy in sorted_hexes[:MAX_PER_SECTION]:
            ctx = _hex_context(board, hx, hy)

            # Java move details
            jm_entries = java_by_hex.get((hx, hy), [])
            if jm_entries:
                jm = jm_entries[0]
                java_detail = (f"mp={jm.get('mp_used', '?')} "
                               f"f={jm.get('facing', '?')} "
                               f"jump={jm.get('jumping', False)}")
            else:
                java_detail = ""

            parts = [f"    ({hx},{hy}) {ctx}"]
            if java_detail:
                parts.append(f"| java: {java_detail}")
            lines.append(" ".join(parts))

        if len(result.java_only_hexes) > MAX_PER_SECTION:
            lines.append(f"    ...and {len(result.java_only_hexes) - MAX_PER_SECTION} more")

    return "\n".join(lines)


def validate_legal_moves(java_obs: dict, rl_owner_id: int,
                         step_idx: int = 0,
                         algorithm: str = "deque",
                         board: Board | None = None,
                         rl_template: str = "Trebuchet TBT-5S",
                         opponent_template: str = "Trebuchet TBT-5S",
                         ) -> LegalMoveResult:
    """Compare Python-enumerated moves against Java legal_moves for one step."""
    if board is None:
        board = BOARD

    result = LegalMoveResult(step_idx=step_idx)

    # Extract Java moves
    java_moves = java_obs.get("legal_moves", [])
    result.java_move_count = len(java_moves)

    if not java_moves:
        return result

    # Get RL unit state from Java obs
    java_unit = extract_unit_state(java_obs, rl_owner_id)
    if java_unit is None:
        return result

    result.unit_pos = (java_unit["x"], java_unit["y"], java_unit["facing"])
    result.unit_prone = java_unit.get("prone", False)

    # Skip steps where the entity has already partially moved this round
    # (e.g., fell after standing up, got a second turn with mpUsed > 0).
    # The Python sim models one movement per round, so this state is unreachable.
    entity_mp_used = java_unit.get("mp_used", 0)
    if entity_mp_used > 0:
        result.skipped_partial_move = True
        return result

    # Determine template for each unit by matching chassis name
    active_template = _match_template(java_unit, rl_template, opponent_template)

    # Reconstruct sim unit
    sim_unit = reconstruct_unit(java_unit, active_template)

    # Reconstruct enemy unit for stacking violation check
    sim_enemy = None
    for u in java_obs.get("units", []):
        if u.get("owner") != rl_owner_id:
            enemy_template = _match_template(u, rl_template, opponent_template)
            sim_enemy = reconstruct_unit(u, enemy_template)
            break

    sim_moves = enumerate_moves(sim_unit, board, enemy=sim_enemy, algorithm=algorithm)
    result.sim_move_count = len(sim_moves)
    result._sim_moves = sim_moves
    result._walk_mp = sim_unit.walk_mp

    # --- Level 1: reachable hex set ---
    java_hexes = {(m["dest_x"], m["dest_y"]) for m in java_moves}
    sim_hexes = {(m["dest_x"], m["dest_y"]) for m in sim_moves}

    result.java_only_hexes = java_hexes - sim_hexes
    result.sim_only_hexes = sim_hexes - java_hexes
    result.shared_hexes = len(java_hexes & sim_hexes)

    # --- Level 2: (x, y, facing) tuples ---
    java_xyf = {(m["dest_x"], m["dest_y"], m["facing"]) for m in java_moves}
    sim_xyf = {(m["dest_x"], m["dest_y"], m["facing"]) for m in sim_moves}

    result.java_only_moves = java_xyf - sim_xyf
    result.sim_only_moves = sim_xyf - java_xyf
    result.shared_moves = len(java_xyf & sim_xyf)

    # --- Level 3: walk/run classification ---
    walk_mp = sim_unit.walk_mp

    # Build lookup: (x, y, facing) -> mp_used for Java
    java_mp = {}
    for m in java_moves:
        key = (m["dest_x"], m["dest_y"], m["facing"])
        mp = m["mp_used"]
        java_mp.setdefault(key, []).append(mp)

    # Build lookup for sim
    sim_mp = {}
    for m in sim_moves:
        key = (m["dest_x"], m["dest_y"], m["facing"])
        mp = m["mp_used"]
        sim_mp.setdefault(key, []).append(mp)

    # Compare at shared moves
    for key in java_xyf & sim_xyf:
        j_mps = sorted(java_mp.get(key, []))
        s_mps = sorted(sim_mp.get(key, []))

        # Walk/run classification
        j_has_walk = any(mp <= walk_mp for mp in j_mps)
        j_has_run = any(mp > walk_mp for mp in j_mps)
        s_has_walk = any(mp <= walk_mp for mp in s_mps)
        s_has_run = any(mp > walk_mp for mp in s_mps)

        if j_has_walk != s_has_walk or j_has_run != s_has_run:
            x, y, f = key
            result.walk_run_mismatches.append(
                f"({x},{y},f={f}): java walk={j_has_walk}/run={j_has_run} "
                f"sim walk={s_has_walk}/run={s_has_run}"
            )

        # --- Level 4: mp_used comparison ---
        if j_mps != s_mps:
            x, y, f = key
            result.mp_mismatches.append(
                f"({x},{y},f={f}): java_mp={j_mps} sim_mp={s_mps}"
            )

    return result


def validate_legal_moves_trace(trace_steps: list, rl_owner_id: int,
                               algorithm: str = "deque",
                               board: Board | None = None) -> LegalMoveSummary:
    """Validate legal moves across all non-terminal steps in a game trace."""
    summary = LegalMoveSummary()

    for step in trace_steps:
        raw_obs = step.raw_obs
        if raw_obs.get("terminated") or raw_obs.get("truncated"):
            continue
        if not raw_obs.get("legal_moves"):
            continue

        result = validate_legal_moves(raw_obs, rl_owner_id, step.step_idx,
                                     algorithm=algorithm, board=board)
        if result.skipped_partial_move:
            summary.skipped_partial_moves += 1
            continue

        summary.per_step.append(result)

        summary.total_java_moves += result.java_move_count
        summary.total_sim_moves += result.sim_move_count
        summary.total_shared_hexes += result.shared_hexes
        summary.total_java_only_hexes += len(result.java_only_hexes)
        summary.total_sim_only_hexes += len(result.sim_only_hexes)
        summary.total_shared_moves += result.shared_moves
        summary.total_java_only_moves += len(result.java_only_moves)
        summary.total_sim_only_moves += len(result.sim_only_moves)

    return summary
