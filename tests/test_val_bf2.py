"""BattleForce 2 board position-probe cross-validation tests.

Validates legal moves at every hex on the BattleForce 2 board for
multiple mech types. Key terrain: water (depth 1), bridge (CF=40),
elevation ridge (0-3), rough, light/heavy woods.

Probes every hex programmatically — no hand-picked positions.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek -k bf2
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestBF2TrebuchetPositions:
    """Legal move validation at all BF2 hexes with Trebuchet (50t).

    The Trebuchet cannot cross the bridge (50t > CF=40). Tests water
    entry costs, elevation transitions, and bridge blocking.
    """

    def test_all_positions(self, bf2_trebuchet_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = bf2_trebuchet_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Trebuchet TBT-5S", "Trebuchet TBT-5S",
        )

        print(f"\nBF2 Trebuchet: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


@pytest.mark.validation
class TestBF2JennerPositions:
    """Legal move validation at all BF2 hexes with Jenner (35t, jump 5).

    The Jenner can cross the bridge (35t <= CF=40) and jump over water
    and elevation barriers.
    """

    def test_all_positions(self, bf2_jenner_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = bf2_jenner_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Jenner JR7-D", "Jenner JR7-D",
        )

        print(f"\nBF2 Jenner: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


@pytest.mark.validation
class TestBF2LocustPositions:
    """Legal move validation at all BF2 hexes with Locust (20t, walk 8/run 12).

    The Locust can cross the bridge (20t <= CF=40) and has the highest
    MP of any supported mech, testing maximum move radius through water.
    """

    def test_all_positions(self, bf2_locust_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = bf2_locust_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Locust LCT-1V", "Locust LCT-1V",
        )

        print(f"\nBF2 Locust: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


def _min_mp_by_end(moves) -> dict:
    """(x, y, facing, jumping) -> least MP of the legal moves ending there."""
    out: dict = {}
    for m in moves:
        k = (m["dest_x"], m["dest_y"], m["facing"], bool(m.get("is_jump") or m.get("jumping")))
        out[k] = min(out.get(k, 99), m["mp_used"])
    return out


@pytest.mark.validation
class TestUltraRough:
    """BattleForce 2 (10,11) is ``rough:2`` (ultra-rough): 2 MP extra to enter
    (Java ``Terrain.movementCost``, Terrain.java:556-564), not rough's 1. On
    every hex within two of it, facings 0 and 3, three units: the sim's legal
    end states and the least MP to each equal Java's exactly. (The all-hex
    probes above accept sim-only destinations, so 1 MP too little there
    passed; before the fix 4, 1 and 2 of these 38 probes per unit matched.)"""

    def test_exact_end_states_and_mp(self, ultra_rough_probes, megamek_dir):
        from megamek_gym.sim.board import Board
        from megamek_gym.sim.movement import enumerate_moves
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit

        n = {}
        for unit, probes in ultra_rough_probes.items():
            board = load_board_for_trace(probes, megamek_dir)
            assert isinstance(board, Board) and board._rough_level[10][11] == 2
            owner = probes.rl_owner_id
            bad = []
            for pr in probes.probes:
                obs = pr.raw_obs
                su = reconstruct_unit(extract_unit_state(obs, owner), unit)
                enemies = [reconstruct_unit(u, unit) for u in obs["units"] if u["owner"] != owner]
                sim = enumerate_moves(su, board, enemy=enemies[0] if enemies else None)
                java, mine = _min_mp_by_end(obs["legal_moves"]), _min_mp_by_end(sim)
                if java != mine:
                    diff = sorted((k, java.get(k), mine.get(k))
                                  for k in set(java) | set(mine) if java.get(k) != mine.get(k))
                    bad.append((pr.desc, len(diff), diff[:3]))
            n[unit] = len(probes.probes)
            assert not bad, (unit, bad[:5])
        assert n == {"Trebuchet TBT-5S": 38, "Locust LCT-1V": 38, "Jenner JR7-D": 38}, n


@pytest.mark.validation
class TestBF2FallToleranceOnTheBase:
    """The RL list's fall tolerance (RLBotClient.getMovePathSuccessProbability
    < 0.3) next to BattleForce 2's water, for units whose base piloting roll is
    not the bare skill: a gyro hit and a hip hit from an earlier phase (the
    crit_state injected on the server's copy as well, crit_state_on_server), and
    a pristine Preta (small cockpit +1). Java's water roll is
    ``Entity.checkWaterMove`` = getBasePilotingRoll + the depth modifier
    (SharedUtility.java:341), the running-with-damage roll is appended for a
    run (:599-601), and the probability is ``Compute.oddsAbove`` / 100 per
    roll. The sim's pathfinder used the bare skill and exact fractions, and
    its RL list had no running roll, until the pilot-damage merge.

    Exact, per probe: no Java destination is missing (tier 2); per path
    variant (end hex, facing, MP used, hexes moved), every success probability
    Java gives is one the sim gives for that variant; no variant the sim keeps
    is one Java's 0.3 filter dropped (``pre_filter_legal_moves``). Neither list
    carries the path's hexes, and the sim holds a superset of Java's paths, so
    only variants that cannot touch a paved road are compared: Java rolls for
    running and turning on pavement (``Entity.checkSkid``) and the sim has no
    skid rule (docs/sim-status.md "Skidding"; a Java variant with the same MP
    and hexes can take the road where the sim's takes the field). A variant is
    compared when the start hex is not road and no road hex lies on any route
    of its hex count from the start to the end."""

    # Since the skid rule (2026-11-28): with a gyro hit the base roll is 8, so
    # one skid check (7 or more: 0.583) times the running-with-damage roll
    # (0.416) is under 0.3 and a run path with a check is dropped, one without
    # is kept. Java's run path to these end states has no check; the sim's
    # node of the end state (or of a hex on Java's path before it) holds
    # another path with the same MP and hexes, read first in the sim's queue
    # order, in both of its searches (the default and the Java-order one), and
    # that path has a check, so the sim's list lacks them (verified per end
    # state below: Java's path has no check, and the first node on it that
    # neither search accepts it at holds a path with Java's MP and hexes
    # there; for 3 of the 8, (3,4,3) -> (6,5,4) and (6,4,3) -> (4,6,1) /
    # (4,6,3), Java's path ends in turns in place, and in at least one search
    # that node is the end hex at a turned facing, Java's hexes accepted).
    # The sim makes up no other path for them: Java's list drops a path under
    # the tolerance and has no fallback (a turned-path fallback was tried and
    # removed on review, 2026-11-28). Pinned by probe and end state (hex,
    # facing); every other probe holds every Java end state, and every probe
    # every Java hex. docs/TODO.md T-109: the path
    # a legal move carries. (probe (x, y, facing) -> Java-only end states)
    GYRO_SKID_PATH_GAP = {
        (5, 3, 3): {(3, 6, 2), (3, 6, 3)},
        (3, 4, 3): {(6, 5, 4)},
        (6, 4, 3): {(4, 6, 1), (4, 6, 3), (5, 6, 2)},
        (0, 5, 3): {(1, 7, 4)},
        (1, 6, 3): {(0, 5, 5)},
    }

    def test_gyro_hit(self, bf2_gyro_probes, megamek_dir):
        self._check(bf2_gyro_probes, megamek_dir, "bf2_gyro_probes", "Trebuchet TBT-5S",
                    {"gyro_hits": 1}, java_only_expected=self.GYRO_SKID_PATH_GAP)

    def test_hip_hit(self, bf2_hip_probes, megamek_dir):
        self._check(bf2_hip_probes, megamek_dir, "bf2_hip_probes", "Trebuchet TBT-5S",
                    {"right_leg": {"hip_hits": 1}})

    def test_preta(self, bf2_preta_probes, megamek_dir):
        self._check(bf2_preta_probes, megamek_dir, "bf2_preta_probes",
                    "Preta C-PRT-O Invictus", None)

    @staticmethod
    def _gap_cause(board, probe, obs, owner, unit, res, gap):
        """The cause of each pinned Java-only end state, on Java's own move:
        a run whose path has no skid check, and at the first node of that path
        (hex, facing: each hex on entry, then the end hex at each facing of
        Java's turns in place after its last hex step, the end state included)
        that neither of the sim's searches accepted Java's path at, the node
        holds a path with Java's MP and hexes to that point (the tie its queue
        order decided). ``path_steps`` lists hex steps only; the turns after
        the last one are Java's MP left over (1 each) to its final facing."""
        from megamek_gym.sim.movement import _facing_bfs_deque, skid_checks
        from megamek_gym.sim.unit import UNIT_TEMPLATES
        from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit
        from tests.test_val_skid import HEX_STEPS, java_path

        where = f"({probe.x},{probe.y},f={probe.facing})"
        me = reconstruct_unit(extract_unit_state(obs, owner), unit)
        enemy = [reconstruct_unit(u, unit) for u in obs["units"] if u["owner"] != owner]
        searches = []
        for java_search in (False, True):
            accepted = {}
            _facing_bfs_deque(board, me.x, me.y, me.facing, me.walk_mp, me.run_mp,
                              me.base_piloting_target(), backward=False,
                              blocked_hex=(enemy[0].x, enemy[0].y) if enemy else None,
                              unit_tonnage=me.template.tonnage + 10,
                              java_search=java_search, accepted_out=accepted)
            searches.append(accepted)
        out, seen = [], set()
        nb = board.neighbor_table
        for jm in res._java_moves:
            end = (jm["dest_x"], jm["dest_y"], jm["facing"])
            if end not in gap:
                continue
            seen.add(end)
            path, bmask = java_path(jm)
            if jm["mp_used"] <= UNIT_TEMPLATES[unit].walk_mp or bmask:
                out.append(f"{where} -> {end}: Java's move is not a forward run")
                continue
            if skid_checks(board, probe.x, probe.y, probe.facing, path, bmask):
                out.append(f"{where} -> {end}: Java's path {path} has a skid check")
            # Java's nodes in order: (node, MP, hexes, prefix of its path)
            nodes, px, py = [], probe.x, probe.y
            steps = [st for st in jm["path_steps"] if st["step_type"] in HEX_STEPS]
            for k, st in enumerate(steps):
                f = nb[px][py].index((st["x"], st["y"]))
                nodes.append(((st["x"], st["y"], f), st["mp_cumulative"], k + 1, path[:k + 1]))
                px, py = st["x"], st["y"]
            turns = jm["mp_used"] - steps[-1]["mp_cumulative"]
            cw = (end[2] - f) % 6
            if turns == cw:
                sign = 1
            elif turns == 6 - cw:
                sign = -1
            else:
                out.append(f"{where} -> {end}: {turns} MP after the last hex step "
                           f"is not a turn in place from facing {f}")
                continue
            for i in range(1, turns + 1):
                nodes.append(((px, py, (f + sign * i) % 6), steps[-1]["mp_cumulative"] + i,
                              len(path), path))
            for name, accepted in zip(("default", "java-order"), searches):
                for node, mp, hexes, prefix in nodes:
                    held = accepted.get(node, [])
                    if any(e[6] == prefix and e[3] == mp for e in held):
                        continue
                    if not any((e[3], e[4], e[7]) == (mp, hexes, 0) for e in held):
                        out.append(f"{where} -> {end}: {name} search, node {node}: no path "
                                   f"with Java's MP {mp} / hexes {hexes}, "
                                   f"held {[(e[3], e[4]) for e in held]}")
                    break
                else:
                    out.append(f"{where} -> {end}: the {name} search accepts Java's path")
        if seen != gap:
            out.append(f"{where}: pinned end states without a Java move {sorted(gap - seen)}")
        return out

    @staticmethod
    def _check(probes, megamek_dir, fixture, unit, crit, java_only_expected=None):
        from collections import defaultdict

        from megamek_gym.sim.board import Terrain
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.reconstruct import extract_unit_state
        from tests.sim_validation.test_legal_moves import validate_legal_moves

        board = load_board_for_trace(probes, megamek_dir)
        roads = [(x, y) for x in range(board.width) for y in range(board.height)
                 if board.terrain(x, y) == Terrain.ROAD]
        owner = probes.rl_owner_id
        validated = compared = rolled = filtered_seen = 0
        failures = []
        for probe in probes.probes:
            obs = probe.raw_obs
            if obs.get("terminated") or not obs.get("legal_moves"):
                continue
            me = extract_unit_state(obs, owner)
            assert (me["x"], me["y"]) == (probe.x, probe.y), (me["x"], me["y"], probe)
            cs = me.get("crit_state") or {}
            if crit and "gyro_hits" in crit:
                assert cs.get("gyro_hits") == 1, cs
            if crit and "right_leg" in crit:
                assert (cs.get("right_leg") or {}).get("hip_hits") == 1, cs
            res = validate_legal_moves(obs, owner, step_idx=0, board=board,
                                       rl_template=unit, opponent_template=unit)
            if res.skipped_partial_move:
                continue
            validated += 1
            where = f"({probe.x},{probe.y},f={probe.facing})"
            if res.java_only_hexes:
                failures.append(f"{where}: Java-only hexes {sorted(res.java_only_hexes)[:6]}")
            expected_gap = (java_only_expected or {}).get((probe.x, probe.y, probe.facing), set())
            java_only = {tuple(m)[:3] for m in res.java_only_moves}
            if java_only != expected_gap:
                failures.append(f"{where}: Java-only {sorted(java_only)[:6]}, "
                                f"pinned {sorted(expected_gap)}")
            if expected_gap:
                failures += TestBF2FallToleranceOnTheBase._gap_cause(
                    board, probe, obs, owner, unit, res, expected_gap)
            if board.terrain(probe.x, probe.y) == Terrain.ROAD:
                continue

            def off_road(m):
                n = len(m["path"])
                return all(board.hex_distance(probe.x, probe.y, *r)
                           + board.hex_distance(*r, m["dest_x"], m["dest_y"]) > n for r in roads)

            java, sim = defaultdict(set), defaultdict(set)
            for m in res._java_moves:
                java[(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"],
                      m["hexes_moved"])].add(m.get("success_probability", 1.0))
            for m in res._sim_moves:
                if not m.get("is_jump") and off_road(m):
                    sim[(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"],
                         m["hexes_moved"])].add(m["success_probability"])
            for k in java.keys() & sim.keys():
                compared += 1
                rolled += min(java[k]) < 1.0
                if not java[k] <= sim[k]:
                    failures.append(f"{where} -> {k}: success probability sim {sorted(sim[k])} "
                                    f"java {sorted(java[k])}")
            dropped = set()
            for p in obs.get("pre_filter_legal_moves", []):
                if p.get("filter_status") == "psr":
                    dropped.add((p["dest_x"], p["dest_y"], p["facing"], p["mp_used"],
                                 p["hexes_moved"]))
            dropped -= java.keys()
            filtered_seen += len(dropped)
            kept = dropped & sim.keys()
            if kept:
                failures.append(f"{where}: the sim keeps {sorted(kept)[:6]}, Java's 0.3 drops them")
        print(f"\n{fixture}: {validated} probes, {compared} variants compared "
              f"({rolled} with a roll), {filtered_seen} variants dropped by Java's 0.3")
        assert validated >= 20 and rolled > 0
        assert not failures, f"{len(failures)} differences:\n" + "\n".join(failures[:15])
