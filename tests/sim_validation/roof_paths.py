"""Java destinations the RL list loses on a roof that will not carry a step
of the unit, by cause (``tests/test_val_downtown.py``, ``tests/test_val_skid.py``).

Java's RL list keeps one walk and one run path per end state
(``RLBotClient.addWalkAndRunPaths``, RLBotClient.java:1643-1674) and then
filters it (``willBuildingCollapse``, :1705-1737): on a roof that does not
carry twice the unit's weight + 10, a path with a step in the start hex -- a
turn before the first hex step, or a hex step back onto it -- is dropped,
with its end state. The sim applies the same filter to the one path it keeps
(``movement._rl_will_building_collapse``), and among paths with the same MP
and hexes moved the one it keeps is not always Java's (docs/sim-status.md
"Skidding"), so the verdicts differ at some end states, both ways. The
sim-only side is counted on the Java state corpus
(``tests/test_legal_list_fixes.py`` ``STRUCTURE_LEFT``); these validation
tests see the Java-only side, and pin it per probe with the cause verified
on each end state:

``turn``
    every Java path to the end state begins with a hex step (no step in the
    start hex), and the sim's path of the same (MP, hexes moved), listed
    without the filter, begins with a turn in the start hex and is dropped
    for that step alone;
``return``
    as above, but the sim's path begins straight and comes back through the
    start hex (the mover's own mass counts there again), dropped for that
    step alone;
``unverified: ...``
    anything else (pinned separately; none expected).
"""
from __future__ import annotations

from collections import Counter

from megamek_gym.sim import movement
from megamek_gym.sim.movement import enumerate_moves
from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit

HEX_STEPS = ("FORWARDS", "BACKWARDS")


def _without_collapse_filter(me, board, enemy):
    real = movement._rl_will_building_collapse
    movement._rl_will_building_collapse = lambda *a, **k: False
    try:
        return enumerate_moves(me, board, enemy=enemy)
    finally:
        movement._rl_will_building_collapse = real


def _cause(me, board, others, java_moves, unfiltered, end) -> str:
    """The cause class of one Java-only ground end state (x, y, facing)."""
    mass = me.template.tonnage + 10
    start = (me.x, me.y)

    def collapses(h, own):
        cf = board._bldg_cf[h[0]][h[1]] or board._bridge_cf[h[0]][h[1]]
        return cf > 0 and mass + others.get(h, 0) + (me.template.tonnage if own else 0) > cf

    if me.prone:
        return "unverified: prone start"
    if not collapses(start, True):
        return "unverified: the start hex carries a step of the unit"
    row = list(board.neighbor_table[me.x][me.y])
    causes = set()
    for jm in java_moves:
        if jm.get("jumping") or jm.get("is_jump"):
            return "unverified: a Java jump"
        steps = jm.get("path_steps") or []
        if not steps or steps[0]["step_type"] not in HEX_STEPS:
            return "unverified: Java's path begins with a step in the start hex"
        if start in [(s["x"], s["y"]) for s in steps if s["step_type"] in HEX_STEPS]:
            return "unverified: Java's path comes back through the start hex"
        same = [m for m in unfiltered if not m.get("is_jump")
                and (m["dest_x"], m["dest_y"], m["facing"]) == end
                and (m["mp_used"], m["hexes_moved"]) == (jm["mp_used"], jm["hexes_moved"])]
        if not same:
            return "unverified: no sim path of Java's (MP, hexes moved) before the filter"
        for m in same:
            path = [tuple(h) for h in m["path"]]
            if not path or any(collapses(h, False) for h in path if h != start):
                return "unverified: the sim's path is dropped at another hex"
            d = row.index(path[0])
            need = (d + 3) % 6 if m.get("backward_mask", 0) & 1 else d
            if need != me.facing:
                causes.add("turn")
            elif start in path:
                causes.add("return")
            else:
                return "unverified: the sim's path of that variant passes the filter"
    return "turn" if "turn" in causes else "return"


def other_unit_hex(probes) -> tuple[int, int]:
    """The hex of the other unit, the same in every probe of a collection.
    Which side the probed unit is seated on differs from run to run (the
    Downtown fixtures: the other unit at (1, 15) or at (13, 1)), and Java's
    lists with it, so the pins are kept per hex."""
    owner = probes.rl_owner_id
    hexes = {(u["x"], u["y"]) for probe in probes.probes
             for u in probe.raw_obs.get("units", []) if u["owner"] != owner}
    assert len(hexes) == 1, hexes
    return next(iter(hexes))


def java_only_by_cause(probes, board, unit: str, by_mode: bool) -> dict:
    """``{(probe x, y, facing): {cause: count}}`` over the probes with a Java
    end state the sim's list lacks. *by_mode* False: end states are (hex,
    facing) over all moves (tier 2 of ``validate_legal_moves``); True: (hex,
    facing, jump?) (``test_val_skid.check_probes``)."""
    owner = probes.rl_owner_id
    out: dict = {}
    for probe in probes.probes:
        obs = probe.raw_obs
        if obs.get("terminated") or obs.get("truncated") or not obs.get("legal_moves"):
            continue
        ju = extract_unit_state(obs, owner)
        if ju is None or ju.get("mp_used", 0) > 0:
            continue
        me = reconstruct_unit(ju, unit)
        enemies = [reconstruct_unit(u, unit) for u in obs["units"] if u["owner"] != owner]
        enemy = enemies[0] if enemies else None

        def key(m):
            jump = bool(m.get("is_jump") or m.get("jumping"))
            return (m["dest_x"], m["dest_y"], m["facing"]) + ((jump,) if by_mode else ())
        sim = {key(m) for m in enumerate_moves(me, board, enemy=enemy)}
        java: dict = {}
        for jm in obs["legal_moves"]:
            java.setdefault(key(jm), []).append(jm)
        missing = sorted(k for k in java if k not in sim)
        if not missing:
            continue
        others: dict = {}
        for e in enemies:
            others[(e.x, e.y)] = others.get((e.x, e.y), 0) + e.template.tonnage
        unfiltered = _without_collapse_filter(me, board, enemy)
        causes = Counter(_cause(me, board, others, java[k], unfiltered, k[:3]) for k in missing)
        out[(probe.x, probe.y, probe.facing)] = dict(causes)
    return out
