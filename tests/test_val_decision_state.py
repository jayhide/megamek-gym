"""What the RL side is shown when it is asked to move, against Java
(docs/experiments/2026-11-25-observation-order.md).

Java asks a bot for its move on its own movement turn.  In a round the unit
moves second, the observation therefore shows the enemy after its move.  The
sim's round loop (``Game._open_round``) must hand out the same state: Java
dual-bot games are replayed move for move through ``Game.reset`` / ``step``
and every decision-time observation is compared exactly
(``tests/sim_validation/decision_state.py``).
"""

import pytest

from tests.conftest import load_board_for_trace
from tests.sim_validation.decision_state import SEEN_LOS_PAIRS, java_rounds, replay_decisions

pytestmark = pytest.mark.validation

def _check_replay(name, trace, megamek_dir):
    """Each unit of the game in turn as the sim's RL unit: at every decision
    the round, ``rl_moves_first``, both units' hex / facing / prone / heat /
    MP / MP used, the previous round's post-movement enemy state and the
    legal-move set are Java's; as second mover that means the enemy's finished
    move of this round."""
    board = load_board_for_trace(trace, megamek_dir)
    second = moved = java_los = 0
    known = set()
    _LONGER.setdefault(name, [0, 0])
    for owner in sorted({u["owner"] for u in trace.steps[0].raw_obs["units"]}):
        res = replay_decisions(trace, board, rl_owner=owner)
        assert not res.errors, f"{name} owner {owner}: {res.summary()}\n" + "\n".join(res.errors[:20])
        assert res.decisions == len(java_rounds(trace)), res.summary()
        second += res.second
        moved += res.second_enemy_moved
        java_los += res.java_los_compared
        known |= res.known_los_pairs
        _LONGER[name][0] += res.path_longer
        _LONGER[name][1] += res.tmm_longer
        assert res.hexes_compared >= res.moves_compared, res.summary()
    # every round one of the two roles decides second (coverage floor: the
    # enemy had actually left its hex in at least four of those decisions)
    assert second == len(java_rounds(trace)) and moved >= 4, (second, moved)
    assert java_los > 0
    new = known - SEEN_LOS_PAIRS
    if new:
        print(f"{name}: divided-line LOS pairs accepted that were not seen before: {sorted(map(sorted, (p[1] for p in new)))}")
    return known


# (trace name) -> [enemy paths longer than the displacement, ... with another
# target movement modifier], filled by _check_replay
_LONGER: dict[str, list[int]] = {}


# One test per trace: the trace collector reads the fixture names of the
# selected tests, so the fixtures are named in the signatures.
def test_decision_state_walk(walk_patrol_trace, megamek_dir):
    _check_replay("walk_patrol_trace", walk_patrol_trace, megamek_dir)


def test_decision_state_run(run_patrol_trace, megamek_dir):
    _check_replay("run_patrol_trace", run_patrol_trace, megamek_dir)


def test_decision_state_jump(jr7d_jump_patrol_trace, megamek_dir):
    _check_replay("jr7d_jump_patrol_trace", jr7d_jump_patrol_trace, megamek_dir)


def test_decision_state_mountain(mountain_run_patrol_trace, megamek_dir):
    _check_replay("mountain_run_patrol_trace", mountain_run_patrol_trace, megamek_dir)


def test_moving_target_modifier_is_javas(walk_patrol_trace, run_patrol_trace,
                                         jr7d_jump_patrol_trace, mountain_run_patrol_trace,
                                         megamek_dir):
    """A moving enemy whose path is longer than its displacement: the sim's
    ``delta_distance`` (``Unit.moved_hexes``, which ``firing.compute_to_hit``
    and ``melee`` read for the target movement modifier) is Java's path count,
    exactly, in decisions where the displacement would give another modifier
    (former backlog row "Hexes moved: path length, not displacement"; the sim used the
    displacement before 2026-11-25)."""
    for name, trace in (("walk_patrol_trace", walk_patrol_trace),
                        ("run_patrol_trace", run_patrol_trace),
                        ("jr7d_jump_patrol_trace", jr7d_jump_patrol_trace),
                        ("mountain_run_patrol_trace", mountain_run_patrol_trace)):
        if name not in _LONGER:
            _check_replay(name, trace, megamek_dir)
    longer = sum(v[0] for v in _LONGER.values())
    tmm = sum(v[1] for v in _LONGER.values())
    assert tmm >= 1 and longer >= tmm, _LONGER


def _first_obs_per_round(trace):
    out = {}
    for st in trace.steps:
        o = st.raw_obs
        if o.get("units") and o.get("legal_moves") and o["round"] not in out:
            out[o["round"]] = o
    return out


def _check_asked_after_opponents(trace, n_enemies):
    """The Java fact the sim's order rests on, against the real Princess, one
    and two opponents: when the RL unit is asked in a round it moves second,
    every opponent stands where it will be at the firing phase (the next
    observation's post-movement record) and shows this round's move
    (``mp_used``); when it moves first, no opponent has moved."""
    obs = _first_obs_per_round(trace)
    rl_id = next(iter(obs.values()))["active_entity_id"]
    second = moved = first = 0
    for rnd, o in obs.items():
        enemies = {u["id"]: u for u in o["units"] if u["id"] != rl_id and not u["destroyed"]}
        assert len(enemies) <= n_enemies
        nxt = obs.get(rnd + 1)
        fired_from = None
        if nxt is not None:
            fired_from = dict(zip(nxt["prev_round_enemy_id"],
                                  zip(nxt["prev_round_enemy_x"], nxt["prev_round_enemy_y"],
                                      nxt["prev_round_enemy_facing"])))
        if o["rl_moves_first"]:
            first += 1
            for e in enemies.values():
                assert e["mp_used"] == 0 and e["delta_distance"] == 0, (rnd, e["id"])
            continue
        second += 1
        moved += any(e["mp_used"] > 0 for e in enemies.values())
        if fired_from is not None:
            for eid, e in enemies.items():
                if eid in fired_from:
                    assert (e["x"], e["y"], e["facing"]) == fired_from[eid], (rnd, eid)
    assert second >= 1 and moved >= 1 and first >= 1, (first, second, moved)


def test_java_asks_after_the_opponent_has_moved(java_trace):
    _check_asked_after_opponents(java_trace, 1)


def test_java_asks_after_both_opponents_have_moved(one_v_two_trace):
    _check_asked_after_opponents(one_v_two_trace, 2)
