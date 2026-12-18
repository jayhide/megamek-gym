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
