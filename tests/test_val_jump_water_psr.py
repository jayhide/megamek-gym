"""A jump into water against the merged Java (T-211).

``Entity.checkWaterMove`` (Entity.java:9672-9678, upstream ``4407c2de2e``):
a step that lands a jump in water rolls the base piloting target + 0 at every
depth ("jumping into depth N water"); walking in keeps -1 / 0 / +1 ("entering
Depth N Water", :9680-9692). The pre-merge Java used the walking table for
both. Two consumers are compared:

* the odds: the bridge's ``success_probability`` of every legal jump that
  lands in water (``SharedUtility.getPSRList``, SharedUtility.java:641)
  against the sim's ``enumerate_moves`` for the same (hex, facing);
* the move: the roll Java makes when the Jenner lands (``roll_log.psrs``)
  against ``Unit.base_piloting_target`` + ``jump_water_psr_modifier``.

Depth 1 (BattleForce 2; Downtown (7, 7)) is where the rules differ (-1
before, 0 now); depth 2 (Downtown (7, 8)) is 0 under both and is the control. No supported board has
water deeper than 2, so depth 3 is pinned only by the unit tests
(tests/test_jump_landing_psr.py).
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import pytest

pytestmark = pytest.mark.validation

BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
# name: (board, the Jenner's hex, the water hex it jumps into, the enemy's hex)
CASES = {
    "depth1": (BF2, (4, 10), (3, 12), (12, 2)),
    "depth2": (DOWNTOWN, (7, 5), (7, 8), (14, 16)),
}
PORT_OFFSET = 159          # base_port + 159 .. 160
_JUMP = re.compile(r"jumping into depth (\d+) water")


def _collect(megamek_dir, port, name):
    from tests.sim_validation.dual_collector import collect_dual_game_trace
    board, start, water, enemy = CASES[name]
    seen = []

    def act(obs, owner, legal):
        seen.append((obs, owner))
        me = next(u for u in obs["units"] if u["owner"] == owner)
        if owner == 0 and (me["x"], me["y"]) == start:
            for i, m in enumerate(legal):
                if m["jumping"] and (m["dest_x"], m["dest_y"]) == water:
                    return i
        for i, m in enumerate(legal):
            if (m["dest_x"], m["dest_y"]) == (me["x"], me["y"]) and m["mp_used"] == 0:
                return i
        return 0

    tr = collect_dual_game_trace(
        megamek_dir, port=port, max_rounds=2, rl_unit="Jenner JR7-D",
        opponent_unit="Jenner JR7-D", board=board, rl_fixed_coords=start,
        opponent_fixed_coords=enemy, firing_strategy="none", rng_seed=1, action_fn=act)
    return tr, seen


@pytest.fixture(scope="module")
def jump_traces(request, megamek_dir, base_port):
    workers = max(1, request.config.getoption("--trace-workers"))
    with ThreadPoolExecutor(min(workers, len(CASES))) as ex:
        futures = {n: ex.submit(_collect, megamek_dir, base_port + PORT_OFFSET + k, n)
                   for k, n in enumerate(CASES)}
        return {n: f.result() for n, f in futures.items()}


def _odds(name, trace) -> tuple[int, list]:
    """(water jumps compared, mismatches) of the RL Jenner's first decision."""
    from megamek_gym.sim.movement import enumerate_moves
    from tests.sim_validation import corpus as C
    from tests.sim_validation.reconstruct import reconstruct_unit
    board, start, _water, _enemy = CASES[name]
    b = C.board_for(board)
    _tr, seen = trace
    obs = next(o for o, owner in seen if owner == 0)
    me = next(u for u in obs["units"] if u["owner"] == 0)
    en = next(u for u in obs["units"] if u["owner"] != 0)
    assert (me["x"], me["y"]) == start
    sim = {(m["dest_x"], m["dest_y"], m["facing"]): m["success_probability"]
           for m in enumerate_moves(reconstruct_unit(me, "Jenner JR7-D"), b,
                                    enemy=reconstruct_unit(en, "Jenner JR7-D"))
           if m.get("is_jump")}
    java: dict = {}
    for m in obs["legal_moves"]:
        if not m["jumping"] or b.water_depth(m["dest_x"], m["dest_y"]) == 0:
            continue
        if b.has_bridge(m["dest_x"], m["dest_y"]):
            continue        # the deck: no water roll on the RL list (TestClimbOffDeckLanding)
        k = (m["dest_x"], m["dest_y"], m["facing"])
        java[k] = max(java.get(k, 0.0), round(m["success_probability"], 12))
    # the best per (hex, facing), to 12 digits (tests/sim_validation/corpus.py's
    # reading of Java's doubles); the sim keeps one path per (hex, facing)
    bad = [(k, b.water_depth(*k[:2]), p, sim.get(k)) for k, p in sorted(java.items())
           if k not in sim or round(sim[k], 12) != p]
    n = len(java)
    return n, bad


def _rolls(trace) -> list:
    """(depth, Java's target, the sim's target) of every jump-into-water roll."""
    from megamek_gym.sim import movement
    from tests.sim_validation.reconstruct import reconstruct_unit
    tr, seen = trace
    prev, out = {}, []
    for o, _owner in seen + [(s.raw_obs, None) for s in tr.steps]:
        for p in (o.get("roll_log") or {}).get("psrs", []):
            m = _JUMP.fullmatch(p["trigger"])
            if m and p["entity_id"] in prev:
                u = reconstruct_unit(prev[p["entity_id"]], "Jenner JR7-D")
                d = int(m.group(1))
                out.append((d, p["target_number"],
                            u.base_piloting_target() + movement.jump_water_psr_modifier(d)))
        prev.update({u["id"]: u for u in o.get("units", []) if "id" in u})
    return out


class TestJumpIntoWater:
    @pytest.mark.parametrize("name", list(CASES))
    def test_odds(self, jump_traces, name):
        n, bad = _odds(name, jump_traces[name])
        assert n >= 1 and not bad, (n, bad[:5])

    @pytest.mark.parametrize("name", list(CASES))
    def test_the_landing_roll(self, jump_traces, name):
        rolls = _rolls(jump_traces[name])
        depth = 1 if name == "depth1" else 2
        assert [r for r in rolls if r[0] == depth], rolls
        assert all(j == s for _d, j, s in rolls), rolls

    def test_seeded_error_walking_table(self, jump_traces, monkeypatch):
        """The pre-merge rule (the walking table for a jump) disagrees with the
        merged Java in depth 1, both in the odds and in the roll."""
        from megamek_gym.sim import game_movement, movement, princess_paths
        for mod in (movement, game_movement, princess_paths):
            monkeypatch.setattr(mod, "jump_water_psr_modifier", movement.water_psr_modifier)
        _n, bad = _odds("depth1", jump_traces["depth1"])
        assert bad and {d for _k, d, _j, _s in bad} == {1}
        assert any(j != s for _d, j, s in _rolls(jump_traces["depth1"]))
        # Downtown: its depth-1 hex (7, 7) differs, depth 2 (0 under both) does not
        _n, bad = _odds("depth2", jump_traces["depth2"])
        assert bad and {d for _k, d, _j, _s in bad} == {1}
        assert all(j == s for _d, j, s in _rolls(jump_traces["depth2"]))
