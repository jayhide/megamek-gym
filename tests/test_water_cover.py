"""Line of sight and partial cover between meks off the hex surface (no JVM).

Java (``LosEffects.calculateLOS`` / ``calculateLos``, ``ComputeTerrainMods``):

* the line is drawn between the units' own heights: hex level + elevation +
  height, a prone mek one level lower, a mek in water at the bottom, one on a
  bridge deck on the deck (``los.los_height``);
* a submerged mek (prone in depth 1, standing in depth 2+) has no line to or
  from one on land;
* the +1 "target has partial cover" comes from the line only; the water a mek
  stands in (depth exactly 1, standing, not on a bridge deck) makes leg hits
  strike the cover and adds no modifier.

``TestAgainstJava`` replays 929 hex pairs of 320 recorded Java games
(``tests/data/water_los_states.json.gz``, ``tools/validation/water_los_states.py``):
Java's line, terrain modifier and cover for every pair in which either unit is
prone, in water or on the bridge deck, exact. See
``docs/experiments/2026-11-28-water-cover.md``.
"""
from __future__ import annotations

import gzip
import json
import warnings
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim import firing
from megamek_gym.sim.los import (IN_WATER, LAND, UNDERWATER, LosTable, los_height,
                                 water_status)
from megamek_gym.sim.princess import _hex_direction
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

FIXTURE = Path(__file__).parent / "data" / "water_los_states.json.gz"
BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"


@lru_cache(maxsize=None)
def _board(name: str):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        board = MegaMekSimEnv._load_board(MegaMekConfig(board=name, backend="sim",
                                                        megamek_dir="../megamek"))
    return board, LosTable(board)


def _unit(x: int, y: int, prone: bool = False, eid: int = 1, facing: int = 0) -> Unit:
    u = Unit(UNIT_TEMPLATES["Locust LCT-1V"], entity_id=eid, owner=eid - 1)
    u.x, u.y, u.facing, u.prone = x, y, facing, prone
    return u


class TestHeights:
    def test_heights(self):
        board, _ = _board(BF2)
        assert los_height(board, 8, 8, False) == 1           # dry, level 0
        assert los_height(board, 8, 8, True) == 0
        assert los_height(board, 3, 13, False) == 0          # depth-1 water
        assert los_height(board, 3, 13, True) == -1
        assert los_height(board, 2, 6, False) == 1           # bridge deck (elev 0)
        assert los_height(board, 9, 8, False) == 4           # level 3
        dt, _ = _board(DOWNTOWN)
        assert los_height(dt, 7, 8, False) == -1             # depth 2

    def test_water_status(self):
        board, _ = _board(BF2)
        assert water_status(board, 3, 13, 0) == IN_WATER
        assert water_status(board, 3, 13, -1) == UNDERWATER
        assert water_status(board, 2, 6, 1) == LAND          # on the deck
        assert water_status(board, 8, 8, 0) == LAND          # prone on dry ground


class TestCoverRules:
    def test_water_cover_only_standing_in_depth_one(self):
        board, _ = _board(BF2)
        assert firing.water_partial_cover(_unit(3, 13), board)
        assert not firing.water_partial_cover(_unit(3, 13, prone=True), board)
        assert not firing.water_partial_cover(_unit(2, 6), board)       # bridge deck
        assert not firing.water_partial_cover(_unit(8, 8), board)
        dt, _ = _board(DOWNTOWN)
        assert not firing.water_partial_cover(_unit(7, 8), dt)           # depth 2

    def test_water_adds_no_modifier_but_covers_the_legs(self):
        """Target standing in depth-1 water, attacker on the bank: Java's
        ``water_from_bank`` duel (test_val_water_cover.py): no +1, legs on cover."""
        board, los = _board(BF2)
        att, tgt = _unit(7, 13, eid=1, facing=_hex_direction(7, 13, 3, 13)), _unit(3, 13, eid=2)
        laser = next(w for w in att.template.weapons if w.name == "Medium Laser")
        assert firing.unit_los(att, tgt, board, los) == (True, 1, False)
        assert firing.compute_to_hit(att, tgt, laser, board, los) == 4 + 2 + 1
        assert firing.target_has_partial_cover(att, tgt, board, los)

    def test_same_pond_gets_line_cover_once(self):
        """Both in the same water: the water hex next to the target is as high
        as its top -- line cover, +1 once (Java ``same_pond`` duel)."""
        board, los = _board(BF2)
        att, tgt = _unit(4, 14, eid=1, facing=_hex_direction(4, 14, 1, 14)), _unit(1, 14, eid=2)
        laser = next(w for w in att.template.weapons if w.name == "Medium Laser")
        assert firing.unit_los(att, tgt, board, los) == (True, 0, True)
        assert firing.compute_to_hit(att, tgt, laser, board, los) == 4 + 1

    def test_submerged_has_no_line_to_land(self):
        board, los = _board(BF2)
        bank, prone = _unit(7, 14, eid=1), _unit(4, 14, prone=True, eid=2)
        assert not firing.unit_los(bank, prone, board, los)[0]
        assert not firing.unit_los(prone, bank, board, los)[0]
        dt, dlos = _board(DOWNTOWN)
        street, deep = _unit(7, 11, eid=1), _unit(7, 8, eid=2)
        assert not firing.unit_los(street, deep, dt, dlos)[0]
        assert not firing.unit_los(deep, street, dt, dlos)[0]

    def test_standing_on_the_surface_uses_the_table(self):
        board, los = _board(BF2)
        a, t = _unit(8, 8, eid=1), _unit(12, 4, eid=2)
        cached = len(los._state_cache)
        assert firing.unit_los(a, t, board, los) == (
            los.has_los(8, 8, 12, 4), los.terrain_modifier(8, 8, 12, 4),
            los.has_partial_cover(8, 8, 12, 4))
        assert len(los._state_cache) == cached


class TestRoofUnchanged:
    """A mek on a building hex (Java: on the roof) is out of scope of this port:
    the sim draws it as master did, standing on the hex surface whether it
    stands or lies prone, so its line, terrain modifier and cover are master's
    table values (cover only for a standing target, master's
    ``not target.prone and has_partial_cover``), and no water cover."""

    def test_roof_hex_as_master(self):
        board, los = _board(DOWNTOWN)
        roofs = [(x, y) for x in range(board.width) for y in range(board.height)
                 if board.has_building(x, y)]
        ground = [(x, y) for x in range(board.width) for y in range(board.height)
                  if not board.has_building(x, y) and not board.water_depth(x, y)
                  and not board.on_bridge_deck(x, y)][::3]
        assert len(roofs) > 100 and len(ground) > 30
        seen_cover = seen_mod = seen_los = 0
        out = []
        for rx, ry in roofs:
            assert los_height(board, rx, ry, False) == board.elevation(rx, ry) + 1
            assert los_height(board, rx, ry, True) == board.elevation(rx, ry) + 1
            for gx, gy in ground:
                for (ax, ay), (tx, ty), roof_is_target in (((gx, gy), (rx, ry), True),
                                                           ((rx, ry), (gx, gy), False)):
                    for prone in (False, True):
                        a = _unit(ax, ay, prone=prone and not roof_is_target, eid=1)
                        t = _unit(tx, ty, prone=prone and roof_is_target, eid=2)
                        want = (los.has_los(ax, ay, tx, ty), los.terrain_modifier(ax, ay, tx, ty),
                                not t.prone and los.has_partial_cover(ax, ay, tx, ty))
                        got = firing.unit_los(a, t, board, los)
                        if got != want:
                            out.append(f"{(ax, ay, a.prone)} -> {(tx, ty, t.prone)}: {got} != {want}")
                        seen_los += want[0]
                        seen_mod += want[1] > 0
                        seen_cover += want[2]
                        if roof_is_target and not t.prone:
                            assert not firing.water_partial_cover(t, board)
        assert not out, f"{len(out)} pairs differ from master:\n" + "\n".join(out[:20])
        assert seen_los and seen_mod and seen_cover, (seen_los, seen_mod, seen_cover)


@lru_cache(maxsize=1)
def _fixture():
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)["records"]


class TestAgainstJava:
    def test_fixture_covers_the_cases(self):
        recs = _fixture()
        assert len(recs) >= 900
        board, _ = _board(BF2)

        def kind(x, y, prone):
            return ("w" if board.water_depth(x, y) else "d") + ("P" if prone else "")
        bf2 = [r for r in recs if r["board"] == BF2]
        kinds = {(kind(*r["attacker"]), kind(*r["target"]), r["los"], r["cover"]) for r in bf2}
        # standing in water from the bank (no cover), in the same water (cover),
        # prone in water from the bank (no line), prone on dry ground
        assert ("d", "w", True, False) in kinds
        assert ("w", "w", True, True) in kinds
        assert ("d", "wP", False, False) in kinds
        assert ("wP", "d", False, False) in kinds
        assert any(k[1] == "dP" and not k[2] for k in kinds)
        assert any(r["board"] != BF2 for r in recs)                    # Woodland prone

    def test_every_pair_as_in_java(self):
        out = []
        for r in _fixture():
            board, los = _board(r["board"])
            (ax, ay, ap), (tx, ty, tp) = r["attacker"], r["target"]
            got = los.effects(ax, ay, los_height(board, ax, ay, ap),
                              tx, ty, los_height(board, tx, ty, tp), not tp)
            want = (r["los"], r["mod"], r["cover"]) if r["los"] else (False,)
            if (got if r["los"] else got[:1]) != want:
                out.append(f"{r}: sim {got}")
        assert not out, f"{len(out)} of {len(_fixture())} pairs differ:\n" + "\n".join(out[:20])
