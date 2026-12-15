"""No jump from water deeper than 1: the RL legal-move list against Java.

Java moves a mek with ``Entity.getJumpMPWithTerrain()`` =
``getJumpMP(DEDUCT_SUBMERGED_JJ)`` (Entity.java:3621-3623): below the hex
surface in water deeper than 1 it is 0, in depth 1 only the torso jets count
(Mek.java:1100-1106). ``MoveStep`` makes a step a jump only while
``getMpUsed() <= getAvailableJumpMP`` (MoveStep.java:1923-1933, :3739-3741),
so the bridge's jump paths from depth 2 are all illegal
("mp-classification-failed mpUsed=1" on the first hex), and caps the jump's
altitude at the mek's elevation (-depth in water) + hex level + that MP
(:3524-3532). The sim: ``movement.jump_mp_with_terrain``.

Compared both ways on every probe whose unit stands on the ground or in water
(not on a building roof: the sim offers jumps from roofs Java does not, a
separate discrepancy, former backlog row "Jumps from a building roof"): the sim's jump
(hex, facing) set equals Java's. Jenner: the Downtown / BattleForce 2
all-hex probes; UrbanMech: the hexes in and beside water.
"""
from __future__ import annotations

import re
from collections import Counter

import pytest

# the innermost illegal reason of a jump path refused on its first hex
_FIRST_HEX = re.compile(r"^(mp-classification-failed|run-prohibited\(water)"
                        r"(?: mpUsed=1$|\(\d+,\d+\)\) mpUsed=1 .*$)")

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
BF2 = "Map Set 6/16x17 BattleForce 2"


def _compare(probes, board, unit: str):
    """(per-class probe counts, mismatches) of the jump sets; classes: deep
    (depth 2+), shallow (depth 1), deck (bridge), ground, roof (not compared)."""
    from megamek_gym.sim.movement import enumerate_moves
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    from tests.sim_validation.reconstruct import reconstruct_unit

    n, bad = Counter(), []
    for p in probes.probes:
        o = p.raw_obs
        assert not o.get("terminated") and o.get("legal_moves"), p.desc
        me = next(u for u in o["units"] if u["owner"] == probes.rl_owner_id)
        en = next(u for u in o["units"] if u["owner"] != probes.rl_owner_id)
        assert (me["x"], me["y"], me["mp_used"]) == (p.x, p.y, 0), p.desc
        depth = board.water_depth(p.x, p.y)
        if board.has_bridge(p.x, p.y):
            cls = "deck"
        elif me["elevation"] > 0:
            n["roof"] += 1
            continue
        else:
            cls = "deep" if depth >= 2 else "shallow" if depth == 1 else "ground"
        # the unit stands on the bottom (Java's elevation -depth), on the deck at 0
        assert me["elevation"] == (0 if cls == "deck" else -depth), p.desc
        # the observation's jump MP is getJumpMP() (STANDARD): kept in water
        assert me["mp_jump"] == UNIT_TEMPLATES[unit].jump_mp, p.desc
        su = reconstruct_unit(me, unit)
        assert su.to_obs_dict()["mp_jump"] == me["mp_jump"], p.desc
        sim = enumerate_moves(su, board, enemy=reconstruct_unit(en, unit))
        java_j = {(m["dest_x"], m["dest_y"], m["facing"]) for m in o["legal_moves"] if m["jumping"]}
        sim_j = {(m["dest_x"], m["dest_y"], m["facing"]) for m in sim if m.get("is_jump")}
        n[cls] += 1
        if cls == "deep":
            # Java's path finder builds the jumps and MoveStep refuses each one
            # on its first hex (mpUsed=1 > 0 jump MP: the step is no jump, so
            # it is unclassified or a run into water), or it goes nowhere
            pre = [m for m in o["pre_filter_legal_moves"] if m["jumping"]]
            inner = Counter(_FIRST_HEX.sub(r"\1", m["illegal_reason"].rsplit(":", 1)[-1].rstrip(")"))
                            for m in pre if m["filter_status"] == "illegal")
            assert pre and sum(inner.values()) == len(pre), p.desc
            assert set(inner) <= {"mp-classification-failed", "run-prohibited(water",
                                  "jump-zero-distance"}, (p.desc, inner)
            assert not java_j
        else:
            assert java_j, p.desc        # a control: Java jumps from here
        if java_j != sim_j:
            bad.append((p.desc, cls, sorted(java_j - sim_j)[:3], sorted(sim_j - java_j)[:3],
                        len(java_j - sim_j), len(sim_j - java_j)))
    return n, bad


def _board(megamek_dir, name):
    from pathlib import Path

    from megamek_gym.sim.board import Board
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / (name + ".board"))


@pytest.mark.validation
class TestWaterJumps:
    def test_downtown_jenner(self, downtown_jenner_probes, megamek_dir):
        n, bad = _compare(downtown_jenner_probes, _board(megamek_dir, DOWNTOWN), "Jenner JR7-D")
        assert not bad, bad
        assert n == {"deep": 1, "shallow": 1, "ground": 136, "roof": 133}

    def test_bf2_jenner(self, bf2_jenner_probes, megamek_dir):
        n, bad = _compare(bf2_jenner_probes, _board(megamek_dir, BF2), "Jenner JR7-D")
        assert not bad, bad
        assert n == {"shallow": 30, "deck": 1, "ground": 240}

    def test_downtown_urbanmech(self, urbie_water_downtown_probes, megamek_dir):
        n, bad = _compare(urbie_water_downtown_probes, _board(megamek_dir, DOWNTOWN),
                          "UrbanMech UM-R60")
        assert not bad, bad
        assert n == {"deep": 6, "shallow": 6, "ground": 48}

    def test_bf2_urbanmech(self, urbie_water_bf2_probes, megamek_dir):
        n, bad = _compare(urbie_water_bf2_probes, _board(megamek_dir, BF2), "UrbanMech UM-R60")
        assert not bad, bad
        assert n == {"shallow": 30, "deck": 1, "ground": 47}
