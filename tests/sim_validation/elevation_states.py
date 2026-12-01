"""``Unit.elevation`` against Java's ``Entity.getElevation()`` by state class.

Scope step B1 (unit elevation as state, behaviour unchanged) seats every sim
unit where its hex implies. This module measures how often that equals Java's
elevation when a sim unit is reconstructed from a Java state of the corpus
(``runs/java_corpus/4df46c5cb8``: records with ``elevation`` / ``in_building``
per unit and in the firing report), per **state class** read from Java's own
record -- the baseline the buildings steps (B2 ...) drive to 100 %.

The classes (``state_class``), from the board file, Java's elevation, Java's
``in_building`` flag and the building hexes Java's record shows collapsed:

    ground, water1, water2+, bridge-deck, under-bridge, roof, inside,
    basement, rubble

The fixture (``tests/data/java_elevation_states.json.gz``, built by
``tools/validation/unit_elevation_baseline.py --write``) keeps every distinct
(board, source, hex, Java elevation, in-building flag, collapsed flag) of the
corpus with its count; ``tests/test_unit_elevation.py`` pins the table.
"""
from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

from megamek_gym.sim.board import Board
from megamek_gym.sim.elevation import unit_elevation
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "java_elevation_states.json.gz"
CLASSES = ("ground", "water1", "water2+", "bridge-deck", "under-bridge", "roof", "inside",
           "basement", "rubble")
SOURCES = ("unit", "fire")      # a unit of an observation / an entity of a firing report


def state_class(board: Board, x: int, y: int, elevation: int, in_building,
                collapsed: bool) -> str:
    """Where Java's record puts a unit. *collapsed*: its hex is a building hex
    of the board file that Java shows as rubble. On a standing building hex
    Java's own ``in_building`` (``Compute.isInBuilding``) separates the roof
    from the inside; a record without the flag is read from the elevation."""
    if collapsed:
        return "rubble"
    if board.has_bridge(x, y):
        return "bridge-deck" if elevation >= board.bridge_elev(x, y) else "under-bridge"
    if board.has_building(x, y):
        if in_building is None:
            in_building = elevation < board.building_elev(x, y)
        if not in_building:
            return "roof"
        return "basement" if elevation < 0 else "inside"
    depth = board.water_depth(x, y)
    if depth:
        return "water1" if depth == 1 else "water2+"
    return "ground"


_PROBE = {}


def sim_elevation(board: Board, x: int, y: int) -> int:
    """``Unit.elevation`` (through the accessor) of a sim unit put in hex
    (x, y) the way ``reconstruct.reconstruct_unit`` puts it there: position
    assigned, the board file's terrain."""
    u = _PROBE.get("u")
    if u is None:
        u = _PROBE["u"] = Unit(next(iter(UNIT_TEMPLATES.values())), 0, 0)
    u.x, u.y = x, y
    return unit_elevation(u, board)


def game_rows(game: dict, check_rebuild: bool = False) -> Counter:
    """Counter of (source, x, y, Java elevation, in_building, collapsed) over a
    slim corpus game. ``check_rebuild``: also reconstruct every unit in full
    (``corpus.rebuild_unit``) and assert its elevation is Java's (the
    reconstruction seats Java's elevation since buildings step B2)."""
    from tests.sim_validation import corpus as C
    board = C.board_for(game["meta"]["board"])
    rows: Counter = Counter()

    def add(source: str, u: dict, collapsed: set, full: dict | None) -> None:
        if "elevation" not in u or not board.in_bounds(u["x"], u["y"]):
            return
        x, y = u["x"], u["y"]
        rows[(source, x, y, u["elevation"], u.get("in_building"), (x, y) in collapsed)] += 1
        if check_rebuild and full is not None:
            unit = C.rebuild_unit(dict(full, x=x, y=y))
            assert unit_elevation(unit, board) == u["elevation"]

    for o in game["obs"]:
        collapsed = C.collapsed_hexes(o, board)
        for u in o.get("units") or []:
            if u.get("deployed", True) and not u.get("destroyed") and not u.get("retreated"):
                add("unit", u, collapsed, u if u.get("crit_state") is not None else None)
        fr = o.get("fr") or {}
        for key in ("rl_entity", "opp_entity"):
            if key in fr:
                add("fire", fr[key], collapsed, None)
    return rows


def table(rows) -> dict:
    """{source: {class: [states, equal]}} and the differences as
    {(source, class, Java elevation, sim elevation): states} from fixture rows
    ``[board, source, x, y, elevation, in_building, collapsed, n]``."""
    from tests.sim_validation import corpus as C
    out = {s: {c: [0, 0] for c in CLASSES} for s in SOURCES}
    diff: Counter = Counter()
    for board_name, source, x, y, e, inb, collapsed, n in rows:
        board = C.board_for(board_name)
        cls = state_class(board, x, y, e, inb, bool(collapsed))
        sim = sim_elevation(board, x, y)
        out[source][cls][0] += n
        if sim == e:
            out[source][cls][1] += n
        else:
            diff[(source, cls, e, sim)] += n
    return {"table": out, "diff": diff}


def load_fixture(path: Path = FIXTURE) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)
