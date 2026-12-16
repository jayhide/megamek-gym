"""The basement roll against the merged Java (T-211).

``Building.rollBasement`` (Building.java:318-340) rolls 2d6 the first time a
hex's basement is asked for and maps it with ``basementTypeForRoll``
(:352-362): 2 two deep (feet), 3 one deep (feet), 4 or 10 one deep, 9 one deep
for infantry only (upstream ``814b2e357f``; the pre-merge Java had no basement
on a 9), 11 one deep (head), 12 two deep (head), else none. The bridge logs
each roll (``roll_log.building_events`` kind ``basement_roll``: the 2d6, the
type's ordinal and name).

A Locust deployed on the Downtown building hex (1, 6) (height 2, medium) makes
Java roll its basement at deployment; the seeds below are chosen so that the
rolls cover 9 and every other class of the table. Each of Java's rolls goes
through the sim's ``_roll_basement`` (``game_movement``) on dice that sum to
it: the sim's type must be Java's, by name and ordinal.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.validation

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
HEX = (1, 6)
# seed -> Java's roll on the merged Java (2026-12-15): 20 -> 9, 13 -> 2, 3 -> 3,
# 22 -> 10, 4 -> 11, 5 -> none
SEEDS = (20, 13, 3, 22, 4, 5)
PORT_OFFSET = 153          # base_port + 153 .. 158


def _stay(obs, owner, legal):
    me = next(u for u in obs["units"] if u["owner"] == owner)
    for i, m in enumerate(legal):
        if (m["dest_x"], m["dest_y"]) == (me["x"], me["y"]) and m["mp_used"] == 0:
            return i
    return 0


def _collect(megamek_dir, port, seed):
    from tests.sim_validation.dual_collector import collect_dual_game_trace
    tr = collect_dual_game_trace(
        megamek_dir, port=port, max_rounds=1, rl_unit="Locust LCT-1V",
        opponent_unit="Locust LCT-1V", board=DOWNTOWN, rl_fixed_coords=HEX,
        opponent_fixed_coords=(8, 16), firing_strategy="none", rng_seed=seed,
        action_fn=_stay)
    return [e for s in tr.steps for e in ((s.raw_obs.get("roll_log") or {})
                                          .get("building_events") or [])
            if e.get("kind") == "basement_roll"]


@pytest.fixture(scope="module")
def basement_rolls(request, megamek_dir, base_port):
    workers = max(1, request.config.getoption("--trace-workers"))
    with ThreadPoolExecutor(min(workers, len(SEEDS))) as ex:
        futures = {seed: ex.submit(_collect, megamek_dir, base_port + PORT_OFFSET + k, seed)
                   for k, seed in enumerate(SEEDS)}
        return {seed: f.result() for seed, f in futures.items()}


def _sim_basement(roll: int) -> tuple[str, int]:
    """The sim's basement type for a 2d6 of *roll* on a fresh Downtown board
    (a snapshot: the cached board ``corpus.board_for`` returns is shared)."""
    from megamek_gym.sim.board import BASEMENT_NAMES, BASEMENT_UNKNOWN
    from megamek_gym.sim.game_movement import MovementPhaseMixin
    from megamek_gym.sim.replay_rng import ReplayRng
    from tests.sim_validation import corpus as C
    board = C.board_for(DOWNTOWN).snapshot()
    x, y = HEX
    board._bldg_basement[x][y] = BASEMENT_UNKNOWN
    a = min(6, roll - 1)
    out = MovementPhaseMixin._roll_basement(SimpleNamespace(board=board, rng=ReplayRng([a, roll - a])),
                                            x, y)
    assert out["roll"] == roll
    kind = board._bldg_basement[x][y]
    assert out["basement"] == BASEMENT_NAMES[kind]
    return BASEMENT_NAMES[kind], kind


#: The pre-merge table (no basement on a 9): the seeded control.
def _pre_merge_name(roll: int) -> str:
    return {2: "TWO_DEEP_FEET", 3: "ONE_DEEP_FEET", 4: "ONE_DEEP_NORMAL", 10: "ONE_DEEP_NORMAL",
            11: "ONE_DEEP_HEAD", 12: "TWO_DEEP_HEAD"}.get(roll, "NONE")


class TestBasementRoll:
    def test_one_roll_per_game_on_the_hex(self, basement_rolls):
        for seed, ev in basement_rolls.items():
            assert len(ev) == 1 and (ev[0]["x"], ev[0]["y"]) == HEX, (seed, ev)

    def test_the_sim_table_is_javas(self, basement_rolls):
        bad = []
        for seed, ev in basement_rolls.items():
            e = ev[0]
            name, kind = _sim_basement(e["value"])
            if (name, kind) != (e["detail"], e["value2"]):
                bad.append((seed, e["value"], e["detail"], e["value2"], name, kind))
        assert not bad, bad

    def test_coverage(self, basement_rolls):
        rolls = {ev[0]["value"] for ev in basement_rolls.values()}
        assert 9 in rolls, rolls
        names = {ev[0]["detail"] for ev in basement_rolls.values()}
        assert names >= {"ONE_DEEP_NORMAL_INFANTRY_ONLY", "TWO_DEEP_FEET", "ONE_DEEP_FEET",
                         "ONE_DEEP_NORMAL", "ONE_DEEP_HEAD", "NONE"}, names

    def test_seeded_error_pre_merge_table(self, basement_rolls):
        """The pre-merge table disagrees with the merged Java on the 9 only."""
        off = sorted(ev[0]["value"] for ev in basement_rolls.values()
                     if _pre_merge_name(ev[0]["value"]) != ev[0]["detail"])
        assert off == [9], off


class TestSharedBoard:
    def test_sim_basement_leaves_the_shared_board_alone(self):
        """``_sim_basement`` rolls on a copy: the cached Downtown board
        (``corpus.board_for``, shared by every test in the process) keeps the
        hex's basement as it was, for every class of the table."""
        from tests.sim_validation import corpus as C
        shared = C.board_for(DOWNTOWN)
        x, y = HEX
        before = [col[:] for col in shared._bldg_basement]
        for roll in range(2, 13):
            _sim_basement(roll)
            assert shared._bldg_basement == before, (roll, shared._bldg_basement[x][y])
