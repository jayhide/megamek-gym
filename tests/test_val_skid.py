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


def check_probes(probes, megamek_dir, unit, java_only=None):
    """Per probe (a pristine *unit* on a hex with a facing) and Java legal
    ground move:

    - **the rule**: the success probability the sim's rules give Java's own
      path (water-entry rolls, and for a run the skid checks) is exactly
      Java's;
    - **the list**: every Java end state (hex, facing) is in the sim's list
      (tier 2), and where the sim's move of the same variant (end, MP, hexes)
      carries Java's path its success probability is Java's.

    Returns (counts, failures). ``diff_path``: variants whose sim path is not
    Java's (the sim's search order, not the rule). *java_only*: a dict that,
    when given, takes the Java end states missing from the sim's list,
    ``{probe (x, y, facing): {(x, y, facing, jump?)}}``, instead of the
    failure list (the caller compares them with a pin)."""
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
                if java_only is not None:
                    java_only.setdefault((probe.x, probe.y, probe.facing), set()).add(k[:3] + k[5:])
                else:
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


#: City (Downtown): Java end states (hex, facing, jump?) missing from the
#: sim's list, per roof probe (x, y, facing) and verified cause -- path
#: identity among paths with the same MP and hexes moved under Java's collapse
#: filter (``tests/sim_validation/roof_paths.py``; ``tests/test_val_downtown.py``
#: ``ROOF_PATH_IDENTITY`` counts the same residual by (hex, facing) over ground
#: moves and jumps together, so a ground end state the Jenner can also jump to
#: is counted here only). Exact, keyed by the other unit's hex (the harness
#: seats the probed unit on either side from run to run). Trebuchet: 21 in 8
#: probes / 21 in 9; Jenner: 65 in 9 / 68 in 9.
DOWNTOWN_ROOF_JAVA_ONLY = {
    "Trebuchet TBT-5S": {
        (1, 15): {
            (2, 1, 3): {"turn": 4},
            (3, 0, 3): {"turn": 4},
            (3, 11, 3): {"turn": 1},
            (4, 12, 3): {"return": 1},
            (5, 11, 3): {"turn": 1},
            (6, 11, 3): {"turn": 7},
            (11, 15, 3): {"turn": 1},
            (13, 3, 3): {"turn": 2},
        },
        (13, 1): {
            (0, 15, 3): {"turn": 1},
            (2, 1, 3): {"turn": 4},
            (3, 0, 3): {"turn": 4},
            (3, 11, 3): {"turn": 1},
            (4, 12, 3): {"return": 1},
            (5, 11, 3): {"turn": 1},
            (6, 11, 3): {"turn": 7},
            (11, 15, 3): {"turn": 1},
            (13, 3, 3): {"turn": 1},
        },
    },
    "Jenner JR7-D": {
        (1, 15): {
            (0, 1, 3): {"turn": 2},
            (0, 11, 3): {"turn": 1},
            (2, 1, 3): {"turn": 5},
            (3, 0, 3): {"turn": 3},
            (3, 11, 3): {"turn": 3},
            (4, 8, 3): {"turn": 13},
            (6, 11, 3): {"turn": 29},
            (12, 4, 3): {"turn": 1},
            (13, 3, 3): {"turn": 8},
        },
        (13, 1): {
            (0, 1, 3): {"turn": 2},
            (0, 11, 3): {"turn": 1},
            (2, 1, 3): {"turn": 5},
            (3, 0, 3): {"turn": 3},
            (3, 11, 3): {"turn": 3},
            (4, 8, 3): {"turn": 13},
            (6, 11, 3): {"turn": 29},
            (12, 4, 3): {"turn": 6},
            (13, 3, 3): {"turn": 6},
        },
    },
}


@pytest.mark.validation
class TestSkidSuccessProbability:
    """City (Downtown) (90 paved-road hexes) and BattleForce 2 (17 and the
    bridge), every hex and facing. Exact: the rule on each of Java's paths,
    no Java end state missing from the sim's list (on Downtown but for the
    pinned roof probes, ``DOWNTOWN_ROOF_JAVA_ONLY``), Java's probability where
    the sim's move carries Java's path. Reported, not asserted: ``diff_path``,
    the variants whose sim path is not Java's (1-10 %: the search's queue
    order, docs/TODO.md T-054 / T-035). Java's lists differ a little from run to run (the other
    unit's hex), so the counts are floors, not pins; measured 2026-11-28:
    542,353 Java moves over the five fixtures, 74,460 with a skid check."""

    @staticmethod
    def _check(probes, megamek_dir, unit, min_skid_moves, roof_pin=None):
        java_only = None if roof_pin is None else {}
        n, failures = check_probes(probes, megamek_dir, unit, java_only)
        print(f"\n{unit} / {probes.config.board}: {n}")
        assert not failures, f"{len(failures)} differences:\n" + "\n".join(failures[:20])
        assert n["probes"] >= 250 and n["java_skid_moves"] >= min_skid_moves, n
        assert n["common"] >= 0.99 * n["java_moves"], n
        if roof_pin is not None:
            from tests.conftest import load_board_for_trace
            from tests.sim_validation.roof_paths import java_only_by_cause, other_unit_hex
            board = load_board_for_trace(probes, megamek_dir)
            roof_pin = roof_pin[other_unit_hex(probes)]
            got = java_only_by_cause(probes, board, unit, by_mode=True)
            assert got == roof_pin
            # ... and they are every Java end state check_probes found missing
            assert {k: len(v) for k, v in java_only.items()} == {
                k: sum(v.values()) for k, v in roof_pin.items()}

    def test_downtown_trebuchet(self, downtown_trebuchet_probes, megamek_dir):
        self._check(downtown_trebuchet_probes, megamek_dir, "Trebuchet TBT-5S", 9000,
                    DOWNTOWN_ROOF_JAVA_ONLY["Trebuchet TBT-5S"])

    def test_downtown_jenner(self, downtown_jenner_probes, megamek_dir):
        self._check(downtown_jenner_probes, megamek_dir, "Jenner JR7-D", 20000,
                    DOWNTOWN_ROOF_JAVA_ONLY["Jenner JR7-D"])

    def test_bf2_trebuchet(self, bf2_trebuchet_probes, megamek_dir):
        self._check(bf2_trebuchet_probes, megamek_dir, "Trebuchet TBT-5S", 3000)

    def test_bf2_jenner(self, bf2_jenner_probes, megamek_dir):
        self._check(bf2_jenner_probes, megamek_dir, "Jenner JR7-D", 10000)

    def test_bf2_locust(self, bf2_locust_probes, megamek_dir):
        self._check(bf2_locust_probes, megamek_dir, "Locust LCT-1V", 15000)
