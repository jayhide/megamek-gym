"""The RL list's sprint tier against a live JVM with TacOps sprinting on
(megamek branch ``rl-sprint``: runner arg ``tacopsSprint``, the bridge's sprint
tier and the ``movement_type`` / ``mp_sprint`` fields; fails on megamek
``main``, which lacks them).

Position probes (``collect_position_probes`` with ``tacops_sprint=True``) on
the open boards, where the sim's sprint tier is exact: per probe, Java's
sprint moves (``movement_type`` ``MOVE_SPRINT``) and the sim's
(``enumerate_moves(..., allow_sprint=True)``, ``is_sprint``) are the same
(end hex, facing, MP, hexes, success probability); the sim's walk / run moves
with sprinting on are those with it off; Java's ``mp_sprint`` is the sim's
``sprint_mp``; every Java move is a sprint exactly when its MP exceed run MP.

Cells: Trebuchet on Woodland (standing, two facings), Preta on Woodland lying
prone (get up and sprint: the get-up roll +2), Hunchback on Desert Mountain 2
at heat 10 (heat lowers walk, run and sprint MP together). The paved boards
(BattleForce 2, City (Downtown)) are not exact: docs/sim-status.md "Sprint".
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from megamek_gym.sim.board import Board
from megamek_gym.sim.movement import enumerate_moves
from tests.sim_validation.dual_collector import collect_position_probes
from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit

pytestmark = pytest.mark.validation

WOODLAND = "Map Set 6/16x17 Woodland"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
#: name -> (unit, board, facings, position step, per-position fields, state sent once)
CELLS = {
    "wl_treb": ("Trebuchet TBT-5S", WOODLAND, (0, 3), 7, {}, None),
    "wl_preta_prone": ("Preta C-PRT-O Invictus", WOODLAND, (0,), 9,
                       {"prone": True, "place_on_server": True}, None),
    "dm_hbk_heat": ("Hunchback HBK-4G", DESERT, (0,), 9, {}, {"heat": 10}),
}
# Port offsets inside the session's span no other trace uses (conftest: up to 167,
# test_val_bridge_fields.py: 181-185)
PORT_OFFSET = 187
RL_START, OPP_START = (7, 0), (8, 16)


def _board(megamek_dir, name):
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{name}.board")


def _collect(megamek_dir, port, cell):
    unit, board_name, facings, step, extra, state = CELLS[cell]
    board = _board(megamek_dir, board_name)
    positions = [{"x": x, "y": y, "facing": f, "desc": f"({x},{y},f={f})", **extra}
                 for y in range(board.height) for x in range(board.width)
                 if (x + y * board.width) % step == 0 and (x, y) not in (RL_START, OPP_START)
                 for f in facings]
    return collect_position_probes(
        megamek_dir, port=port, rl_unit=unit, opponent_unit=unit, board=board_name,
        rl_fixed_coords=RL_START, opponent_fixed_coords=OPP_START, positions=positions,
        rng_seed=1, extra_state=state, tacops_sprint=True)


@pytest.fixture(scope="module")
def sprint_probes(request, megamek_dir, base_port):
    from megamek_gym.pytest_plugin import jvm_pool_workers
    with ThreadPoolExecutor(jvm_pool_workers(request.config, len(CELLS))) as ex:
        futures = {c: ex.submit(_collect, megamek_dir, base_port + PORT_OFFSET + 2 * k, c)
                   for k, c in enumerate(CELLS)}
        return {c: f.result() for c, f in futures.items()}


def _key(m):
    return (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
            round(m["success_probability"], 9))


@pytest.mark.parametrize("cell", list(CELLS))
def test_sprint_tier(sprint_probes, megamek_dir, cell):
    res = sprint_probes[cell]
    unit_name, board_name = CELLS[cell][:2]
    board = _board(megamek_dir, board_name)
    owner = res.entity_owners[res.rl_entity_id]
    assert res.probes
    bad = []
    sprints = 0
    for probe in res.probes:
        obs = probe.raw_obs
        ju = extract_unit_state(obs, owner)
        me = reconstruct_unit(ju, unit_name)
        enemy = next(reconstruct_unit(u, unit_name) for u in obs["units"] if u["owner"] != owner)
        assert ju["mp_sprint"] == me.sprint_mp, probe.desc
        if CELLS[cell][4].get("prone"):
            assert ju["prone"], probe.desc
        run_mp = ju["mp_run"]
        java_sprint = set()
        for m in obs["legal_moves"]:
            if m["jumping"]:
                continue
            assert (m["movement_type"] == "MOVE_SPRINT") == (m["mp_used"] > run_mp), (
                probe.desc, m["movement_type"], m["mp_used"])
            if m["movement_type"] == "MOVE_SPRINT":
                java_sprint.add(_key(m))
        on = enumerate_moves(me, board, enemy, allow_sprint=True)
        sim_sprint = {_key(m) for m in on if m.get("is_sprint")}
        if sim_sprint != java_sprint:
            bad.append((probe.desc, sorted(sim_sprint - java_sprint)[:3],
                        sorted(java_sprint - sim_sprint)[:3]))
        off = {_key(m) for m in enumerate_moves(me, board, enemy, allow_sprint=False)}
        assert {_key(m) for m in on if not m.get("is_sprint")} == off, probe.desc
        sprints += len(java_sprint)
    assert not bad, bad[:5]
    assert sprints > 0
