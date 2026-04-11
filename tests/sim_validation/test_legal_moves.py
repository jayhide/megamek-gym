"""Tier 1: Legal move set comparison — highest priority validator.

Compares the set of legal moves enumerated by the Python sim's BFS
against the Java MegaMek LongestPathFinder output.
"""

from __future__ import annotations

import json
import re
import socket
from dataclasses import dataclass, field
from io import BufferedReader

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

    # Directional MP comparisons (Tier 3)
    sim_less_optimal_paths: list[str] = field(default_factory=list)
    sim_more_optimal_paths: list[str] = field(default_factory=list)

    # PSR probability mismatches at shared (x, y, facing) — Tier 3
    psr_mismatches: list[str] = field(default_factory=list)

    # Step skipped because entity already partially moved this round
    skipped_partial_move: bool = False

    # Diagnostic data (populated for prone steps with extras)
    _sim_moves: list[dict] = field(default_factory=list, repr=False)
    _java_moves: list[dict] = field(default_factory=list, repr=False)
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
        """Legacy strict match: all levels must agree exactly."""
        return (not self.java_only_hexes and not self.sim_only_hexes
                and not self.java_only_moves and not self.sim_only_moves)

    @property
    def tier2_passed(self) -> bool:
        """Tier 2: sim covers all Java destinations (hexes and facings)."""
        return len(self.java_only_hexes) == 0 and len(self.java_only_moves) == 0

    @property
    def tier3_passed(self) -> bool:
        """Tier 3: sim paths are not less optimal than Java's."""
        return (not self.sim_less_optimal_paths
                and not self.walk_run_mismatches
                and not self.psr_mismatches)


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


def _format_java_path(path_steps: list[dict], walk_mp: int | None = None,
                      board: Board | None = None) -> str:
    """Format Java path_steps into a compact diagnostic string.

    When *board* is provided, annotates intermediate steps with terrain context
    (building CF, non-CLEAR terrain) so the reader can spot pathfinding blocks
    without cross-referencing the board data manually.
    """
    if not path_steps:
        return "(no path)"
    parts = []
    for s in path_steps:
        x, y = s['x'], s['y']
        terrain_tag = ""
        if board is not None:
            t = board.terrain(x, y)
            tname = t.name if isinstance(t, Terrain) else Terrain(t).name
            if board.has_building(x, y):
                terrain_tag = f",{tname}/cf={board.building_cf(x, y)}"
            elif tname != "CLEAR":
                terrain_tag = f",{tname}"
        parts.append(f"({x},{y},e={s.get('elevation', '?')}{terrain_tag})+{s['mp_cost']}mp")
    total = path_steps[-1].get("mp_cumulative", "?") if path_steps else 0
    mode = ""
    if walk_mp is not None and isinstance(total, int):
        mode = " run" if total > walk_mp else " walk"
    return " -> ".join(parts) + f" [total={total}{mode}]"


def _format_sim_path(move: dict, board: Board, start_x: int, start_y: int,
                     walk_mp: int | None = None) -> str:
    """Format a sim move's path with per-step costs and terrain context."""
    path = move.get("path", ())
    if not path:
        return "(no path)"
    costs = board.compute_path_costs(path, start_x, start_y)
    parts = []
    for (hx, hy), c in zip(path, costs):
        t = board.terrain(hx, hy)
        tname = t.name if isinstance(t, Terrain) else Terrain(t).name
        bldg = ""
        if board.has_building(hx, hy):
            bldg = f"/bldg_cf={board.building_cf(hx, hy)}"
        parts.append(f"({hx},{hy},{tname}{bldg})+{c}mp")
    mp = move.get('mp_used', '?')
    mode = ""
    if walk_mp is not None and isinstance(mp, int):
        mode = " run" if mp > walk_mp else " walk"
    return " -> ".join(parts) + f" [total={mp}{mode}]"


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

    walk_mp = result._walk_mp

    # Build pre-filter index: (x, y) -> list of pre-filter move dicts
    pre_filter = java_obs.get("pre_filter_legal_moves", [])
    pf_by_hex: dict[tuple[int, int], list[dict]] = {}
    pf_by_xyf: dict[tuple[int, int, int], list[dict]] = {}
    for pf in pre_filter:
        key = (pf.get("dest_x", -1), pf.get("dest_y", -1))
        pf_by_hex.setdefault(key, []).append(pf)
        xyf_key = (pf.get("dest_x", -1), pf.get("dest_y", -1), pf.get("facing", -1))
        pf_by_xyf.setdefault(xyf_key, []).append(pf)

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

            # Sim move details + path
            sim_entries = sim_by_hex.get((hx, hy), [])
            if sim_entries:
                sm = sim_entries[0]
                sim_detail = (f"mp={sm['mp_used']} "
                              f"jump={sm.get('is_jump', False)}")
                sim_path_str = _format_sim_path(sm, board, sx, sy, walk_mp)
            else:
                sim_detail = ""
                sim_path_str = ""

            parts = [f"    ({hx},{hy}) {ctx}"]
            parts.append(f"| Java: {java_filter}")
            if java_detail:
                parts.append(java_detail)
            if sim_detail:
                parts.append(f"| sim: {sim_detail}")
            lines.append(" ".join(parts))
            # Show Java's pre-filter path if available
            if pf_entries and pf_entries[0].get("path_steps"):
                lines.append(f"      java path: {_format_java_path(pf_entries[0]['path_steps'], walk_mp, board)}")
            if sim_path_str:
                lines.append(f"      sim path:  {sim_path_str}")

        if len(result.sim_only_hexes) > MAX_PER_SECTION:
            lines.append(f"    ...and {len(result.sim_only_hexes) - MAX_PER_SECTION} more")

    # --- Java-only hexes (Java allows, sim rejects) ---
    if result.java_only_hexes:
        lines.append(f"\n  JAVA-ONLY hexes ({len(result.java_only_hexes)}) "
                     f"-- Java allows, sim rejects:")
        sorted_hexes = sorted(result.java_only_hexes)
        for hx, hy in sorted_hexes[:MAX_PER_SECTION]:
            ctx = _hex_context(board, hx, hy)

            # Java move details + path
            jm_entries = java_by_hex.get((hx, hy), [])
            if jm_entries:
                jm = jm_entries[0]
                java_detail = (f"mp={jm.get('mp_used', '?')} "
                               f"f={jm.get('facing', '?')} "
                               f"jump={jm.get('jumping', False)}")
                java_path_str = _format_java_path(jm.get("path_steps", []), walk_mp, board)
            else:
                java_detail = ""
                java_path_str = ""

            parts = [f"    ({hx},{hy}) {ctx}"]
            if java_detail:
                parts.append(f"| java: {java_detail}")
            lines.append(" ".join(parts))
            if java_path_str:
                lines.append(f"      java path: {java_path_str}")

        if len(result.java_only_hexes) > MAX_PER_SECTION:
            lines.append(f"    ...and {len(result.java_only_hexes) - MAX_PER_SECTION} more")

    # --- Facing mismatches at shared hexes ---
    # Build (x,y,facing)-keyed indexes for path lookup
    sim_xyf_moves: dict[tuple[int, int, int], list[dict]] = {}
    for m in result._sim_moves:
        key = (m["dest_x"], m["dest_y"], m["facing"])
        sim_xyf_moves.setdefault(key, []).append(m)

    java_xyf_moves: dict[tuple[int, int, int], list[dict]] = {}
    for m in result._java_moves:
        key = (m["dest_x"], m["dest_y"], m["facing"])
        java_xyf_moves.setdefault(key, []).append(m)

    shared_hexes = (
        {(m["dest_x"], m["dest_y"]) for m in result._java_moves}
        & {(m["dest_x"], m["dest_y"]) for m in result._sim_moves}
    )

    # Sim-only facings: sim has (x,y,f) at a hex both reach, but Java doesn't
    sim_only_facing = sorted(
        xyf for xyf in result.sim_only_moves if (xyf[0], xyf[1]) in shared_hexes
    )
    if sim_only_facing:
        lines.append(f"\n  SIM-ONLY facings ({len(sim_only_facing)}) "
                     f"-- shared hex, but facing only in sim:")
        for x, y, f in sim_only_facing[:MAX_PER_SECTION]:
            ctx = _hex_context(board, x, y)
            sm_list = sim_xyf_moves.get((x, y, f), [])
            sm = sm_list[0] if sm_list else {}
            mp_val = sm.get('mp_used', '?') if sm else '?'
            mode = ""
            if isinstance(mp_val, int):
                mode = " run" if mp_val > walk_mp else " walk"
            sim_detail = f"mp={mp_val}{mode}" if sm else ""

            # Java facings at this hex with their MP costs
            java_facing_details = []
            for jf in sorted({xyf[2] for xyf in java_xyf_moves
                              if xyf[0] == x and xyf[1] == y}):
                jm_list = java_xyf_moves.get((x, y, jf), [])
                jmps = sorted({m.get('mp_used', '?') for m in jm_list})
                java_facing_details.append(f"{jf}(mp={jmps})")

            # Check pre-filter for this specific (x,y,f) — why did Java reject?
            pf_entries = pf_by_xyf.get((x, y, f), [])
            pf_detail = ""
            if pf_entries:
                best = pf_entries[0]
                for e in pf_entries:
                    if e.get("illegal_reason", ""):
                        best = e
                        break
                pf_detail = f"pre-filter: {_filter_reason_str(best)}"

            parts = [f"    ({x},{y},f={f}) {ctx}"]
            if sim_detail:
                parts.append(f"| sim: {sim_detail}")
            parts.append(f"| java facings at hex: [{', '.join(java_facing_details)}]")
            lines.append(" ".join(parts))
            if pf_detail:
                lines.append(f"      {pf_detail}")
                # Show Java's pre-filter path (same as sim-only hex section)
                if pf_entries and best.get("path_steps"):
                    lines.append(f"      java pf path: {_format_java_path(best['path_steps'], walk_mp, board)}")
            if sm:
                bfs_pass = sm.get("bfs_pass", "?")
                lines.append(
                    f"      sim path ({bfs_pass}):  {_format_sim_path(sm, board, sx, sy, walk_mp)}")
        if len(sim_only_facing) > MAX_PER_SECTION:
            lines.append(f"    ...and {len(sim_only_facing) - MAX_PER_SECTION} more")

    # Java-only facings: Java has (x,y,f) at a hex both reach, but sim doesn't
    java_only_facing = sorted(
        xyf for xyf in result.java_only_moves if (xyf[0], xyf[1]) in shared_hexes
    )
    if java_only_facing:
        lines.append(f"\n  JAVA-ONLY facings ({len(java_only_facing)}) "
                     f"-- shared hex, but facing only in Java:")
        for x, y, f in java_only_facing[:MAX_PER_SECTION]:
            ctx = _hex_context(board, x, y)
            jm_list = java_xyf_moves.get((x, y, f), [])
            jm = jm_list[0] if jm_list else {}
            mp_val = jm.get('mp_used', '?') if jm else '?'
            mode = ""
            if isinstance(mp_val, int):
                mode = " run" if mp_val > walk_mp else " walk"
            java_detail = f"mp={mp_val}{mode}" if jm else ""
            sim_facings = sorted({
                xyf[2] for xyf in sim_xyf_moves if xyf[0] == x and xyf[1] == y
            })
            parts = [f"    ({x},{y},f={f}) {ctx}"]
            if java_detail:
                parts.append(f"| java: {java_detail}")
            parts.append(f"| sim facings at hex: {sim_facings}")
            lines.append(" ".join(parts))
            ps = jm.get("path_steps", []) if jm else []
            if ps:
                lines.append(f"      java path: {_format_java_path(ps, walk_mp, board)}")
        if len(java_only_facing) > MAX_PER_SECTION:
            lines.append(f"    ...and {len(java_only_facing) - MAX_PER_SECTION} more")

    # --- MP mismatches at shared hexes (side-by-side path comparison) ---
    if result.mp_mismatches:
        lines.append(f"\n  MP MISMATCHES ({len(result.mp_mismatches)}) "
                     f"-- both reach hex but disagree on cost:")

        for mismatch_str in result.mp_mismatches[:MAX_PER_SECTION]:
            lines.append(f"    {mismatch_str}")

            # Parse (x,y,f=N) from the mismatch string to look up paths
            m = re.match(r"\((\d+),(\d+),f=(\d+)\)", mismatch_str)
            if m:
                key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                # Show ALL Java paths (not just the first)
                jm_list = java_xyf_moves.get(key, [])
                for i, jm in enumerate(jm_list):
                    ps = jm.get("path_steps", [])
                    if ps:
                        label = f"java path[{i}]:" if len(jm_list) > 1 else "java path:"
                        lines.append(f"      {label} {_format_java_path(ps, walk_mp, board)}")
                # Show ALL sim paths (not just the first)
                sm_list = sim_xyf_moves.get(key, [])
                for i, sm in enumerate(sm_list):
                    label = f"sim path[{i}]:" if len(sm_list) > 1 else "sim path:"
                    lines.append(
                        f"      {label}  {_format_sim_path(sm, board, sx, sy, walk_mp)}")

        if len(result.mp_mismatches) > MAX_PER_SECTION:
            lines.append(f"    ...and {len(result.mp_mismatches) - MAX_PER_SECTION} more")

    return "\n".join(lines)


def validate_legal_moves(java_obs: dict, rl_owner_id: int,
                         step_idx: int = 0,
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
    result._java_moves = java_moves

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
        if u.get("owner") != rl_owner_id and u.get("crit_state") is not None:
            enemy_template = _match_template(u, rl_template, opponent_template)
            sim_enemy = reconstruct_unit(u, enemy_template)
            break

    sim_moves = enumerate_moves(sim_unit, board, enemy=sim_enemy)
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

    # Build lookup: (x, y, facing) -> mp_used and success_probability for Java
    java_mp = {}
    java_psr = {}
    for m in java_moves:
        key = (m["dest_x"], m["dest_y"], m["facing"])
        java_mp.setdefault(key, []).append(m["mp_used"])
        java_psr.setdefault(key, []).append(m.get("success_probability", 1.0))

    # Build lookup for sim
    sim_mp = {}
    sim_psr = {}
    for m in sim_moves:
        key = (m["dest_x"], m["dest_y"], m["facing"])
        sim_mp.setdefault(key, []).append(m["mp_used"])
        sim_psr.setdefault(key, []).append(m.get("success_probability", 1.0))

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
            mismatch_str = f"({x},{y},f={f}): java_mp={j_mps} sim_mp={s_mps}"
            result.mp_mismatches.append(mismatch_str)
            j_min = min(j_mps)
            s_min = min(s_mps)
            if s_min > j_min:
                result.sim_less_optimal_paths.append(mismatch_str)
            elif s_min < j_min:
                result.sim_more_optimal_paths.append(mismatch_str)

        # --- Level 5: PSR probability comparison ---
        # Compare best (max) success_probability per destination.
        # Java uses hardcoded odds table (~0.002 rounding vs Python's exact
        # fractions), so allow 0.01 tolerance.
        j_best_psr = max(java_psr.get(key, [1.0]))
        s_best_psr = max(sim_psr.get(key, [1.0]))
        if abs(j_best_psr - s_best_psr) > 0.01:
            x, y, f = key
            result.psr_mismatches.append(
                f"({x},{y},f={f}): java_psr={j_best_psr:.4f} "
                f"sim_psr={s_best_psr:.4f}"
            )

    return result


def validate_legal_moves_trace(trace_steps: list, rl_owner_id: int,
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


def send_validate_moves(
    sock: socket.socket,
    reader: BufferedReader,
    moves: list[tuple[int, int, int]],
) -> list[dict]:
    """Send validate_moves to Java and return per-move legality results.

    Args:
        sock: Connected socket to Java bridge.
        reader: Line-buffered reader wrapping the socket.
        moves: List of (x, y, facing) tuples to validate.

    Returns:
        List of result dicts with keys: x, y, facing, reachable, legal,
        mp_used, hexes_moved, move_type.
    """
    move_list = [{"x": x, "y": y, "facing": f} for x, y, f in moves]
    msg = json.dumps({"type": "validate_moves", "moves": move_list})
    sock.sendall((msg + "\n").encode("utf-8"))
    response_line = reader.readline()
    if not response_line:
        raise ConnectionError("Java closed connection during validate_moves")
    result = json.loads(response_line)
    return result.get("results", [])
