"""The RL unit's fire gate and Princess's standing line on a divided line, against Java (no JVM).

``tests/data/fire_gate_flip_pair.json``: two dual-bot Java games (megamek 6463b6e96d,
``opponentType rl``, ``firingStrategy princess``: both clients fire through
``PrincessFireProxy``), Woodland, the units fixed at (8,7) and (14,7) and standing still for
two rounds, Locust and Trebuchet mirrors. The pair is a flip pair of the standing table: a
divided line (bearing 90) whose table cover makes Java take the other side
(``LosEffects.losDivided``, LosEffects.java:1290-1466): from (8,7) Java sees (14,7), the
table's either side does not; from (14,7) neither sees (8,7).

Java's proxy targets only an enemy it can see (``FireControl.getBestFiringPlan``,
FireControl.java:3341-3348 -> ``getTargetableEnemyEntities`` :3274-3299:
``LosEffects.calculateLOS(game, shooter, entity).canSee()``). Checked here per firing
report: the sim's gate (``Game._rl_can_see`` / ``_find_closest_enemy_with_los``) and fire
plan (``firing.best_firing_plan``) are Java's; per stay move, the observation's line
(``Game.obs_los_table``) and Princess's standing table (``princess.java_table_los``) are
Java's ``LosLookupTable`` entry. Entry: docs/experiments/2026-12-17-fire-gate-divided-line.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from megamek_gym.sim import firing, princess
from megamek_gym.sim.board import Board
from megamek_gym.sim.game import Game
from megamek_gym.sim.los import JavaSideLos
from tests.sim_validation.fire_plan import java_plan, sim_plan

FIXTURE = Path(__file__).parent / "data" / "fire_gate_flip_pair.json"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _reports():
    return [(g["unit"], k, fr) for g in _fixture()["games"] for k, fr in enumerate(g["firing_reports"])]


def _game(unit: str, fr: dict) -> Game:
    """The report's state: the shooter as the game's RL unit, standing still where Java has it."""
    me, en = fr["rl_entity"], fr["opp_entity"]
    g = Game(rl_unit_name=unit, opponent_unit_names=unit, rl_start=(me["x"], me["y"]),
             opp_starts=((en["x"], en["y"]),), board=Board.from_embedded("Woodland"))
    g.reset(seed=1)
    for u, e in ((g.rl_unit, me), (g.opp_unit, en)):
        u.x, u.y, u.facing, u.prone = e["x"], e["y"], e["facing"], e["prone"]
        u.movement_type, u.moved_hexes, u.mp_used, u.heat = "none", 0, 0, e["heat"]
    return g


def _java_sees(fr: dict) -> bool | None:
    descs = [w["to_hit_desc"] for w in fr["rl_weapons"] if w.get("can_fire")]
    if any(d.startswith("LOS blocked") for d in descs):
        return False
    if any(d[:1].isdigit() for d in descs):
        return True
    return None


def test_fixture_covers_both_directions():
    reps = _reports()
    assert len(reps) == 6 and {(fr["rl_entity"]["x"], _java_sees(fr)) for _u, _k, fr in reps} == {
        (8, True), (14, False)}


@pytest.mark.parametrize("unit,k,fr", _reports(), ids=lambda v: str(v) if not isinstance(v, dict) else "")
def test_gate_and_plan_are_javas(unit, k, fr):
    g = _game(unit, fr)
    rl, opp = g.rl_unit, g.opp_unit
    sees = _java_sees(fr)
    fires = bool(fr["fire_plan"]["weapons"])
    assert sees is not None
    # the gate is Java's canSee; the table's either side never sees on this pair
    assert g._rl_can_see(opp) is sees
    assert (g._find_closest_enemy_with_los() is opp) is sees
    assert not g.los_table.has_los(rl.x, rl.y, opp.x, opp.y)
    # what fire draws, and the plan Java's proxy sent (target, twist, flip, weapons; order)
    assert bool(firing.unit_fire_los(rl, opp, g.board, g.los_table)[0]) is sees
    jp = java_plan(fr)
    assert sim_plan(rl, opp, g.board, g.los_table) == jp
    assert fires is sees


def test_standing_lines_are_javas_table():
    """Java's per-move ``has_los`` of the stay moves (its ``LosLookupTable``) toward the other
    unit's hex: the observation's view and Princess's standing table."""
    b = Board.from_embedded("Woodland")
    g = Game(rl_unit_name="Locust LCT-1V", opponent_unit_names="Locust LCT-1V", rl_start=(8, 7),
             opp_starts=((14, 7),), board=b)
    t = g.los_table
    other = {(8, 7): (14, 7), (14, 7): (8, 7)}
    seen = 0
    for game in _fixture()["games"]:
        for rec in game["stay_has_los"]:
            (x, y), want = tuple(rec["hex"]), rec["has_los"]
            ox, oy = other[(x, y)]
            assert JavaSideLos.of(t).has_los(x, y, ox, oy) is want
            assert princess.java_table_los(t, b, x, y, ox, oy) is want
            assert princess.los_as_they_stand(t, b, x, y, 1, ox, oy, 1) is want
            seen += 1
    assert seen == 4


# ------------------------------------------------------------------ units off their hex surface

#: ``tests/data/fire_gate_off_surface.json``: three dual-bot Java hold games (megamek 6463b6e96d,
#: units placed on the server, both clients firing through ``PrincessFireProxy``):
#: ``roof`` (Downtown: a Locust on the roof of (1,7), height 3, one in the street at (4,6): the
#: standing table has no line either way, Java's line from and to the roof has one),
#: ``prone_divided`` (Woodland: a prone Locust at (2,15), one standing at (4,12), a divided line:
#: Java's side at the prone unit's height sees, either side's does not) and ``prone_blocked``
#: (Woodland: a prone Locust at (1,5), one standing at (4,7): the table sees both ways, Java's
#: line at the prone height neither way)
OFF_SURFACE = Path(__file__).parent / "data" / "fire_gate_off_surface.json"
#: per case, (shooter hex) -> Java's canSee, as the firing reports read
OFF_SURFACE_SEES = {"roof": {(1, 7): True, (4, 6): True},
                    "prone_divided": {(2, 15): True, (4, 12): False},
                    "prone_blocked": {(1, 5): False, (4, 7): False}}


def _off_surface() -> dict:
    return json.loads(OFF_SURFACE.read_text())


def _off_reports():
    return [(g["case"], g["unit"], g["board"], k, fr) for g in _off_surface()["games"]
            for k, fr in enumerate(g["firing_reports"])]


def _placed_game(unit: str, board: str, fr: dict) -> Game:
    """The report's state on *board*: the shooter as the RL unit, each unit at Java's hex,
    elevation (a roof) and posture, standing still."""
    from tests.sim_validation.corpus import board_for
    me, en = fr["rl_entity"], fr["opp_entity"]
    g = Game(rl_unit_name=unit, opponent_unit_names=unit, rl_start=(me["x"], me["y"]),
             opp_starts=((en["x"], en["y"]),), board=board_for(board))
    g.reset(seed=1)
    for u, e in ((g.rl_unit, me), (g.opp_unit, en)):
        u.place(e["x"], e["y"], e["elevation"])
        u.facing, u.prone = e["facing"], e["prone"]
        u.movement_type, u.moved_hexes, u.mp_used, u.heat = "none", 0, 0, e["heat"]
    return g


def test_off_surface_fixture_covers_its_cases():
    seen: dict = {}
    for case, _u, _b, _k, fr in _off_reports():
        seen.setdefault(case, {})[(fr["rl_entity"]["x"], fr["rl_entity"]["y"])] = _java_sees(fr)
    assert seen == OFF_SURFACE_SEES
    elev = {(g["case"], fr["rl_entity"]["x"]): fr["rl_entity"]["elevation"]
            for g in _off_surface()["games"] for fr in g["firing_reports"]}
    assert elev[("roof", 1)] == 3          # on the roof, as placed


@pytest.mark.parametrize("case,unit,board,k,fr", _off_reports(),
                         ids=lambda v: str(v) if isinstance(v, (str, int)) and "/" not in str(v) else "")
def test_off_surface_gate_and_plan_are_javas(case, unit, board, k, fr):
    """The RL fire gate at the units' own heights (a roof, prone) is Java's ``canSee``, and so
    is the fire plan. Off the hex surface the standing line (the table, Java's side) is not:
    the roof sees where it has no line, the prone pair is blocked where it has one -- a gate
    drawn at standing heights fails here."""
    g = _placed_game(unit, board, fr)
    rl, opp = g.rl_unit, g.opp_unit
    sees = _java_sees(fr)
    assert g._rl_can_see(opp) is sees
    assert (g._find_closest_enemy_with_los() is opp) is sees
    assert bool(firing.unit_fire_los(rl, opp, g.board, g.los_table)[0]) is sees
    # the plan (twist, flip, weapons; order); the target by role (the shooter is the sim's RL unit)
    (s_head, s_order), (j_head, j_order) = sim_plan(rl, opp, g.board, g.los_table), java_plan(fr)
    assert (s_head[1:], s_order) == (j_head[1:], j_order)
    assert j_head[0] == (fr["opp_entity"]["entity_id"] if sees else None)
    assert bool(fr["fire_plan"]["weapons"]) is sees
    standing = JavaSideLos.of(g.los_table).has_los(rl.x, rl.y, opp.x, opp.y)
    if case != "prone_divided":
        assert standing is not sees, "the record no longer tells the heights from the standing line"


@pytest.mark.parametrize("case,unit,board,k,fr", _off_reports(),
                         ids=lambda v: str(v) if isinstance(v, (str, int)) and "/" not in str(v) else "")
def test_princess_line_off_surface_is_javas(case, unit, board, k, fr):
    """Princess's moved-enemy line (``princess.los_as_they_stand``: Java's ``getCachedLos``,
    BasicPathRanker.java:623-638 -- the RL harness's ``LosLookupTable`` as a gate, then
    ``LosEffects.calculateLOS`` at both units' current heights) on the same records: where the
    table has the line, hers is the ``calculateLOS`` the fire proxy's ``canSee`` reads, so it
    equals Java's fire record -- on ``prone_divided`` from the prone unit on a divided line,
    Java's side at its height (``LosTable.fire_effects``), which either side's does not see.
    Where the table has none (the roof both ways, the standing unit toward the prone one) she
    is blocked whatever the units see (the harness's short-circuit, LosLookupTable.java class 1
    on the roof)."""
    g = _placed_game(unit, board, fr)
    rl, opp, b, t = g.rl_unit, g.opp_unit, g.board, g.los_table
    (aa, ah), (ta, th) = firing.unit_top(rl, b), firing.unit_top(opp, b)
    mine = princess.los_as_they_stand(t, b, rl.x, rl.y, aa - b.elevation(rl.x, rl.y),
                                      opp.x, opp.y, ta - b.elevation(opp.x, opp.y), ah, th)
    table = princess.java_table_los(t, b, rl.x, rl.y, opp.x, opp.y)
    stay = {tuple(r["hex"]): r["has_los"] for gm in _off_surface()["games"] if gm["case"] == case
            for r in gm["stay_has_los"]}
    assert table is stay[(rl.x, rl.y)]            # Java's table entry (its stay move's has_los)
    assert mine is (table and _java_sees(fr))
    if case == "prone_divided" and rl.prone:
        # the record that pins the divided branch: either side's line at the prone height has none
        assert not t.los_at(rl.x, rl.y, aa, opp.x, opp.y, ta) and mine


# ------------------------------------------------------------------ Princess's floor table on water

#: ``tests/data/water_divided_floor_los.json``: Java's per-move ``has_los`` (its ``LosLookupTable``:
#: standing meks on hex floors) on every divided line with a water hex at either end that the
#: raw Java corpus (megamek 6463b6e96d, 864 games) holds before a building event: distinct
#: (board, destination, enemy hex)
WATER_DIVIDED = Path(__file__).parent / "data" / "water_divided_floor_los.json"


def test_floor_table_on_stored_divided_water_pairs():
    """``princess.java_table_los`` on a divided water pair (``los.java_los`` at the floor
    heights) equals Java's entry on every stored pair. On these boards Java's side and either
    side agree at floor heights (``compute_los`` gives the same on every pair), so the stored
    pairs cannot tell the two apart: ``test_floor_table_takes_javas_side`` does."""
    from megamek_gym.sim.los import LosTable, compute_los
    from tests.sim_validation.corpus import board_for
    pairs = json.loads(WATER_DIVIDED.read_text())["pairs"]
    counts: dict = {}
    tables: dict = {}
    for name, dx, dy, ex, ey, want in pairs:
        b = board_for(name)
        t = tables.get(name) or tables.setdefault(name, LosTable(b))
        assert princess.java_table_los(t, b, dx, dy, ex, ey) is want, (name, dx, dy, ex, ey)
        fa = b.elevation(dx, dy) - b.water_depth(dx, dy) + 1
        ft = b.elevation(ex, ey) - b.water_depth(ex, ey) + 1
        assert compute_los(b, dx, dy, ex, ey, fa, ft, False) is want
        short = name.split("/")[-1]
        counts[short] = counts.get(short, 0) + 1
    assert counts == {"16x17 BattleForce 2": 1002, "16x17 City (Downtown)": 44}


def test_floor_table_takes_javas_side():
    """Where the sides differ at floor heights the floor table takes Java's: Woodland with
    (14,7) turned into depth-1 water one level up (its floor where its surface was) draws the
    stored flip pair's line, which Java sees from (8,7) and not back
    (``tests/data/fire_gate_flip_pair.json``: the table's entry has no water rules, so the water
    changes nothing but the floor). Either side's line (``compute_los``) sees neither way."""
    from megamek_gym.sim.board import HexData, Terrain
    from megamek_gym.sim.los import LosTable, compute_los
    dry = Board.from_embedded("Woodland")
    hexes = dict(dry._hexes)
    hd = hexes[(14, 7)]
    assert hd.terrain == Terrain.CLEAR and not hd.depth
    hexes[(14, 7)] = HexData(hd.elevation + 1, Terrain.WATER, depth=1)
    b = Board(dry.width, dry.height, hexes)
    t = LosTable(b)
    assert princess.java_table_los(t, b, 8, 7, 14, 7) is True
    assert princess.java_table_los(t, b, 14, 7, 8, 7) is False
    assert not compute_los(b, 8, 7, 14, 7, b.elevation(8, 7) + 1, b.elevation(14, 7), False)
