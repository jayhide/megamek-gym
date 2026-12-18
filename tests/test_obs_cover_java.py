"""The observation's divided-line line of sight / cover (T-023) and its water
leg-cover plane (T-683) against stored Java records (no JVM).

Fixture ``tests/data/obs_cover_states.json.gz`` (``tools/validation/obs_cover_states.py``
over the raw games of the Java state corpus, megamek ``6463b6e96d``, sets
``ac10``, ``topup``, ``skid``, ``water``; all five boards):

* ``move_los``: Java's per-move ``has_los`` (its ``LosLookupTable``, Java's
  divided-line side choice) on every divided line between dry hexes the games
  reached. The observation's view (``los.JavaSideLos``, ``obs_divided_java``)
  must give Java's value on every one; the legacy table (either side's cover)
  is wrong on exactly the pairs listed in ``LEGACY_MOVE_LOS``.
* ``fire``: Java's to-hit verdict on divided lines between two meks standing on
  the surface of dry hexes: line of sight and "target has partial cover" --
  what the observation's line / cover channels claim for such a pair. The view
  gives Java's; the legacy table differs on ``LEGACY_FIRE``.
* ``hits``: every weapon hit Java rolled with its hit table. A target standing
  on the bottom of depth-1 water (``firing.water_partial_cover``, the
  plane's predicate: Java ``PartialCover.isInPartialWater``) is hit on the
  partial-cover table from every attacker -- a higher one too -- and every
  partial-cover hit on a target not in such water is the line's cover or a
  short building's: the plane is exactly the water's half of Java's leg cover.
"""
from __future__ import annotations

import gzip
import json
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from megamek_gym.sim import firing
from megamek_gym.sim.board import SUPPORTED_BOARDS
from megamek_gym.sim.los import JavaSideLos, LazyLosTable, LosTable, _degree
from megamek_gym.sim.obs_los import ghost

FIXTURE = Path(__file__).parent / "data" / "obs_cover_states.json.gz"
# every supported board: the fixture must cover each, and the view's shortcut (Java's side
# read only on divided pairs whose table cover is set) is proven per board
# (TestViewConsistency), so a board added to SUPPORTED_BOARDS is checked too
BOARDS = tuple(SUPPORTED_BOARDS)
WOOD, GRASS = "Map Set 6/16x17 Woodland", "Grasslands BattleMats/32x17 Grasslands C BattleMat"

# (board, dest, enemy) where Java's per-move has_los is True and the legacy
# table's False (T-079's class: Woodland (8,7) / (14,7) and (2,15) / (4,12) among them)
LEGACY_MOVE_LOS = {(GRASS, (10, 10), (8, 13)), (WOOD, (1, 16), (4, 12)), (WOOD, (10, 5), (4, 5)),
                   (WOOD, (2, 15), (4, 12)), (WOOD, (5, 7), (15, 7)), (WOOD, (8, 7), (14, 7))}


@lru_cache(maxsize=1)
def _fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def _board(name: str):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        board = MegaMekSimEnv._load_board(MegaMekConfig(board=name, backend="sim",
                                                        megamek_dir="../megamek"))
    table = LosTable(board)
    return board, table, JavaSideLos.of(table)


def test_fixture_is_the_new_java_on_every_board():
    fx = _fixture()
    assert fx["meta"]["megamek"] == ["6463b6e96d"]
    assert len(fx["move_los"]) >= 19000 and len(fx["fire"]) >= 1300 and len(fx["hits"]) >= 5000
    for kind in ("move_los", "fire"):
        assert {r["board"] for r in fx[kind]} == set(BOARDS), kind


class TestDividedLine:
    def test_move_los_as_in_java(self):
        """Java's per-move has_los on every divided dry pair the games reached:
        the view gives it; the legacy table misses exactly LEGACY_MOVE_LOS."""
        wrong, legacy = [], set()
        for r in _fixture()["move_los"]:
            board, table, view = _board(r["board"])
            (dx, dy), (ex, ey) = r["dest"], r["enemy"]
            assert _degree(dx, dy, ex, ey) % 60 == 30
            if view.has_los(dx, dy, ex, ey) != r["los"]:
                wrong.append(r)
            if table.has_los(dx, dy, ex, ey) != r["los"]:
                legacy.add((r["board"], (dx, dy), (ex, ey)))
        assert not wrong, f"{len(wrong)} pairs differ from Java: {wrong[:10]}"
        assert legacy == LEGACY_MOVE_LOS

    def test_fire_line_and_cover_as_in_java(self):
        """Java's line and the line's "target has partial cover" between two
        meks standing on dry surface hexes, divided lines: the view's
        (has_los, has_partial_cover) -- cover compared where Java has a line."""
        wrong, legacy = [], []
        for r in _fixture()["fire"]:
            board, table, view = _board(r["board"])
            (ax, ay), (tx, ty) = r["attacker"], r["target"]
            for t, out in ((view, wrong), (table, legacy)):
                got = (t.has_los(ax, ay, tx, ty), t.has_partial_cover(ax, ay, tx, ty))
                if got[0] != r["los"] or (r["los"] and got[1] != r["cover"]):
                    out.append((r, got))
        assert not wrong, f"{len(wrong)} pairs differ from Java: {wrong[:10]}"
        assert [(r["board"], r["attacker"], r["target"], got) for r, got in legacy] == [
            (GRASS, [14, 0], [12, 3], (True, True)), (WOOD, [0, 5], [6, 5], (True, True))]
        assert sum(r["cover"] for r in _fixture()["fire"]) >= 20      # the view keeps Java's cover too


class TestWaterLegCover:
    def test_rel_height_is_the_predicate(self):
        """Java's ``isInPartialWater`` (standing, depth exactly 1, ``relHeight``
        0) on every recorded target state equals ``firing.water_partial_cover``
        of the unit at that hex and elevation."""
        for r in _fixture()["hits"]:
            board, _, _ = _board(r["board"])
            tx, ty, tp, te, trel = r["target"]
            java = (not tp) and board.water_depth(tx, ty) == 1 and trel == 0
            assert firing.water_partial_cover(ghost(tx, ty, tp, te), board) == java, r

    def test_hit_table_as_in_java(self):
        """Every weapon hit on a mek in partial water is on Java's partial-cover
        table whoever fires (a higher attacker too); every other
        partial-cover hit is the line's cover or a short building's."""
        c = Counter()
        for r in _fixture()["hits"]:
            if r["kind"] != "weapon":
                continue
            board, table, _ = _board(r["board"])
            ax, ay, ap, ae = r["attacker"]
            tx, ty, tp, te, _ = r["target"]
            a, t = ghost(ax, ay, ap, ae), ghost(tx, ty, tp, te)
            water = firing.water_partial_cover(t, board)
            pc = r["table"] == "partial_cover"
            assert r["table"] in ("normal", "partial_cover"), r
            if water:
                assert pc, r
                c["water"] += r["n"]
                a_top, t_top = firing.unit_top(a, board)[0], firing.unit_top(t, board)[0]
                c["water, attacker higher"] += r["n"] * (a_top > t_top)
                c["water, attacker submerged"] += r["n"] * (a_top < board.elevation(ax, ay))
            elif pc:
                line = (not tp) and firing.unit_fire_los(a, t, board, table)[2]
                short = board.has_any_building and firing.short_building_cover(t, board)
                assert line or short, r
                c["line or short building"] += r["n"]
            else:
                c["normal"] += r["n"]
        assert c["water"] >= 400 and c["water, attacker higher"] >= 250, c
        assert c["water, attacker submerged"] >= 10 and c["line or short building"] >= 400, c


class TestViewConsistency:
    @pytest.mark.parametrize("name", BOARDS)
    def test_every_pair(self, name):
        """The view is Java's side (``fire_effects`` at the surface heights) on
        every divided pair and the table on every other pair; it differs
        from the table only on divided pairs whose table cover is set."""
        board, table, view = _board(name)
        W, H = board.width, board.height
        seen = Counter()
        for y1 in range(H):
            for x1 in range(W):
                e1 = board.elevation(x1, y1) + 1
                for y2 in range(H):
                    for x2 in range(W):
                        got = view.pair(x1, y1, x2, y2)
                        old = (table.has_los(x1, y1, x2, y2), table.has_partial_cover(x1, y1, x2, y2))
                        if (x1, y1) == (x2, y2) or _degree(x1, y1, x2, y2) % 60 != 30:
                            assert got == old
                            continue
                        fl = table.fire_effects(x1, y1, e1, 1, x2, y2, board.elevation(x2, y2) + 1, 1)
                        assert got == (fl[0], fl[2]), (x1, y1, x2, y2)
                        if got != old:
                            assert old[1]
                            seen["los"] += got[0] != old[0]
                            seen["cover"] += got[1] != old[1]
        assert seen["cover"] > 0

    def test_los_block_eager_and_lazy(self):
        """``JavaSideLos.los_block`` equals ``has_los`` pair by pair, on the
        eager table (its flipped pairs) and on a ``LazyLosTable`` (the
        block's divided pairs), over rows holding every Woodland flip."""
        board, table, view = _board(WOOD)
        W, n = board.width, board.width * board.height
        ends = set()
        for b, dest, enemy in LEGACY_MOVE_LOS:
            if b == WOOD:
                ends |= {dest[1] * W + dest[0], enemy[1] * W + enemy[0]}
        rows = np.array(sorted(ends | {0, 37, 120}), dtype=np.int64)
        cols = np.arange(n, dtype=np.int64)
        lazy = JavaSideLos(LazyLosTable(board))
        flips = 0
        for v in (view, lazy):
            L = v.los_block(rows, cols)
            T = v.table.los_block(rows, cols)
            for a, i in enumerate(rows.tolist()):
                for b, j in enumerate(cols.tolist()):
                    assert L[a, b] == v.has_los(i % W, i // W, j % W, j // W), (i, j)
            flips += int((L != T).sum())
        eager = view._eager_flips()
        assert len(eager) == 5 and all(i in ends for i, _ in eager)   # Woodland's five flipped pairs
        assert flips == 2 * len(eager)                                # read in both tables
