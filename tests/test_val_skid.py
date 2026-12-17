"""The pavement skid rule against Java (docs/sim-status.md "Skidding").

Java rolls piloting when a mek runs and turns on pavement
(``Entity.checkSkid``, Entity.java:8468-8530) and counts the roll in every
path's success probability (``SharedUtility.getPSRList``,
SharedUtility.java:312-315). Java's legal-move list carries each move's hex
steps (``path_steps``) and its success probability, so the rule is pinned on
Java's own paths, whatever path the sim's search would have taken:
``TestSkidSuccessProbability``, from every hex and facing of the two boards
with paved roads. The execution side (roll, fall, skid, damage, leaving the
board) is pinned on Java's dice in tests/test_skid.py (stored Java games).
"""

from collections import Counter

import pytest

from megamek_gym.sim.movement import (
    _PSR_PROBS, enumerate_moves, skid_checks, skid_probability, water_psr_modifier,
)
from megamek_gym.sim.unit import UNIT_TEMPLATES

HEX_STEPS = ("FORWARDS", "BACKWARDS")


def _key(m):
    return (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
            bool(m.get("is_jump") or m.get("jumping")))


def java_path(move):
    """(hexes entered, backward mask) of a Java legal move's ``path_steps``."""
    steps = [s for s in move.get("path_steps", []) if s["step_type"] in HEX_STEPS]
    return (tuple((s["x"], s["y"]) for s in steps),
            sum(1 << i for i, s in enumerate(steps) if s["step_type"] == "BACKWARDS"))


def check_probes(probes, megamek_dir, unit):
    """Per probe (a pristine *unit* on a hex with a facing) and Java legal
    ground move:

    - **the rule**: the success probability the sim's rules give Java's own
      path (water-entry rolls, and for a run the skid checks) is exactly
      Java's;
    - **the list**: every Java end state (hex, facing) is in the sim's list
      (tier 2), and where the sim's move of the same variant (end, MP, hexes)
      carries Java's path its success probability is Java's.

    Returns (counts, failures). ``diff_path``: variants whose sim path is not
    Java's (the sim's search order, not the rule)."""
    from tests.conftest import load_board_for_trace
    from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit

    board = load_board_for_trace(probes, megamek_dir)
    owner = probes.rl_owner_id
    walk_mp = UNIT_TEMPLATES[unit].walk_mp
    n = Counter()
    failures = []
    for probe in probes.probes:
        obs = probe.raw_obs
        if obs.get("terminated") or not obs.get("legal_moves"):
            continue
        me = reconstruct_unit(extract_unit_state(obs, owner), unit)
        enemies = [reconstruct_unit(u, unit) for u in obs["units"] if u["owner"] != owner]
        base = me.base_piloting_target()
        where = f"({me.x},{me.y},f={me.facing})"
        n["probes"] += 1
        sim = {}
        sim_moves = enumerate_moves(me, board, enemy=enemies[0] if enemies else None)
        for m in sim_moves:
            sim.setdefault(_key(m), []).append(m)
        ends = {k[:3] + k[5:] for k in sim}
        for jm in obs["legal_moves"]:
            k = _key(jm)
            if k[:3] + k[5:] not in ends:
                failures.append(f"{where}: Java-only end state {k}")
            if jm.get("jumping"):
                continue
            n["java_moves"] += 1
            path, bmask = java_path(jm)
            p = 1.0
            for x, y in path:
                depth = board._depth[x][y]
                if depth > 0 and not board.on_bridge_deck(x, y):
                    p *= _PSR_PROBS.get(base + water_psr_modifier(depth), 0.0)
            if jm["mp_used"] > walk_mp:
                checks = skid_checks(board, me.x, me.y, me.facing, path, bmask, me.prone)
                n["java_skid_moves"] += bool(checks)
                n["java_skid_checks"] += len(checks)
                p *= skid_probability(board, me.x, me.y, me.facing, path, bmask, base,
                                      me.prone)
            java_p = jm.get("success_probability", 1.0)
            if p != java_p:
                failures.append(f"{where} -> {k} via {path}: the rule gives {p}, Java {java_p}")
            if k in sim:
                n["common"] += 1
                same = [m for m in sim[k] if tuple(m["path"]) == path]
                if not same:
                    n["diff_path"] += 1
                elif any(m["success_probability"] != java_p for m in same):
                    failures.append(f"{where} -> {k}: same path, sim "
                                    f"{[m['success_probability'] for m in same]}, Java {java_p}")
    return dict(n), failures


@pytest.mark.validation
class TestSkidSuccessProbability:
    """City (Downtown) (90 paved-road hexes) and BattleForce 2 (17 and the
    bridge), every hex and facing. Exact: the rule on each of Java's paths,
    no Java end state missing from the sim's list (roofs included), Java's probability where
    the sim's move carries Java's path. Reported, not asserted: ``diff_path``,
    the variants whose sim path is not Java's (1-10 %: the search's queue
    order, docs/TODO.md T-054 / T-035). Java's lists differ a little from run to run (the other
    unit's hex), so the counts are floors, not pins; measured 2026-11-28:
    542,353 Java moves over the five fixtures, 74,460 with a skid check."""

    @staticmethod
    def _check(probes, megamek_dir, unit, min_skid_moves):
        n, failures = check_probes(probes, megamek_dir, unit)
        print(f"\n{unit} / {probes.config.board}: {n}")
        assert not failures, f"{len(failures)} differences:\n" + "\n".join(failures[:20])
        assert n["probes"] >= 250 and n["java_skid_moves"] >= min_skid_moves, n
        assert n["common"] >= 0.99 * n["java_moves"], n

    def test_downtown_trebuchet(self, downtown_trebuchet_probes, megamek_dir):
        self._check(downtown_trebuchet_probes, megamek_dir, "Trebuchet TBT-5S", 9000)

    def test_downtown_jenner(self, downtown_jenner_probes, megamek_dir):
        self._check(downtown_jenner_probes, megamek_dir, "Jenner JR7-D", 20000)

    def test_bf2_trebuchet(self, bf2_trebuchet_probes, megamek_dir):
        self._check(bf2_trebuchet_probes, megamek_dir, "Trebuchet TBT-5S", 3000)

    def test_bf2_jenner(self, bf2_jenner_probes, megamek_dir):
        self._check(bf2_jenner_probes, megamek_dir, "Jenner JR7-D", 10000)

    def test_bf2_locust(self, bf2_locust_probes, megamek_dir):
        self._check(bf2_locust_probes, megamek_dir, "Locust LCT-1V", 15000)
