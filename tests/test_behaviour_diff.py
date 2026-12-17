"""``tools/validation/behaviour_diff.py`` (T-097): a seeded change in each function
family is reported in that family, in the state class it was seeded in, and nowhere
else; ``--expect`` covers what it names and nothing more.

The base and head here are one tree evaluated twice in this process (the tool runs
each side in its own worker process; ``test_cli_no_op`` runs that path on a small
grid): once as it is, once with one sim function patched. Each patch changes
behaviour only in states of one class (a gyro hit, a prone opponent, water, ...),
so the report must name that class and leave the plain open-ground state unchanged.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "behaviour_diff", ROOT / "tools" / "validation" / "behaviour_diff.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

MEGAMEK = ROOT.parent / "megamek"
#: The posed states the seeded changes need, of the BattleForce 2 cell (Jenner
#: against the Preta): plain, and one of each class a patch below aims at.
NAMES = ("open0", "gyro1", "heat26", "shutdown", "opp-prone", "opp-water", "melee",
         "melee-rl-prone", "water10")


@pytest.fixture(scope="module")
def grid():
    size = bd.Size(False)
    b = bd._load_board("bf2", MEGAMEK)
    states = [s for s in bd.posed_states("bf2", "jenner", "preta", b, size)
              if s["id"].rsplit("/", 1)[1] in NAMES]
    for i, st in enumerate(states):
        st["seed"] = i
        st["fire_moves"] = ["none", "none"]
        st["reply"] = True
    assert {s["id"].rsplit("/", 1)[1] for s in states} == set(NAMES)
    classes = {s["id"]: bd.state_classes(s, b) for s in states}
    w = bd.Worker(str(MEGAMEK), size)
    base = {s["id"]: w.evaluate(s, bd.FAMILIES, False) for s in states}
    return states, classes, w, base


def _diff(grid, families, clauses=()):
    states, classes, w, base = grid
    head = {s["id"]: w.evaluate(s, families, False) for s in states}
    return bd.compare(states, base, head, classes, families, bd.parse_expect(list(clauses)))


def _changed(rep, fam) -> set[str]:
    return {c["state"].rsplit("/", 1)[1] for c in rep["families"][fam]["changed_states"]}


def test_no_change_is_reported_as_none(grid):
    rep = _diff(grid, bd.FAMILIES)
    for fam in bd.FAMILIES:
        assert rep["families"][fam]["changed"] == 0, fam
        assert rep["families"][fam]["errors"] == {"base": 0, "head": 0}, fam
    assert rep["unexpected"] == [] and rep["unrepresentable"] == []


def test_moves(grid, monkeypatch):
    """Halve every offered move's success probability for a unit with a gyro hit."""
    import megamek_gym.sim.game as game
    orig = game.enumerate_moves

    def patched(unit, *a, **kw):
        moves = orig(unit, *a, **kw)
        if unit.gyro_hits:
            for m in moves:
                m["success_probability"] = m["success_probability"] / 2
        return moves
    monkeypatch.setattr(game, "enumerate_moves", patched)
    rep = _diff(grid, ["moves"])
    assert _changed(rep, "moves") == {"gyro1"}
    assert set(rep["families"]["moves"]["aspects"]) == {"field:success_probability"}
    assert rep["families"]["moves"]["classes"]["damage"]["rl-gyro1"]["changed"] == 1


def test_obs_reply_channel(grid, monkeypatch):
    """The reply block's expected damage to an RL unit at 20 heat or more, +1: only
    that reply plane changes, only in the hot state (the shape of 958c4c0, whose
    change reached the reply planes alone)."""
    import megamek_gym.sim.reply as reply
    orig = reply.expected_damage

    def patched(attacker, target, board, los_table):
        return orig(attacker, target, board, los_table) + (1.0 if target.heat >= 20 else 0.0)
    monkeypatch.setattr(reply, "expected_damage", patched)
    rep = _diff(grid, ["obs"], ["obs:aspect=reply_*,heat=15+"])
    assert _changed(rep, "obs") == {"heat26"}
    assert set(rep["families"]["obs"]["aspects"]) == {"reply_dmg_to_rl"}
    assert rep["unexpected"] == []
    rep = _diff(grid, ["obs"], ["obs:aspect=reach*"])
    assert {u["aspect"] for u in rep["unexpected"]} == {"reply_dmg_to_rl"}


def test_reward(grid, monkeypatch):
    """The cover term +1 for an RL unit at 15 heat or more after the step."""
    from megamek_gym import reward
    orig = reward.CoverReward.compute

    def patched(self, prev, curr, terminated, board=None):
        r = orig(self, prev, curr, terminated, board=board)
        rl = next(u for u in curr["units"] if u["owner"] == 0)
        return r + (1.0 if rl["heat"] >= 15 else 0.0)
    monkeypatch.setattr(reward.CoverReward, "compute", patched)
    rep = _diff(grid, ["reward", "step"])
    assert "heat26" in _changed(rep, "reward") and "open0" not in _changed(rep, "reward")
    assert set(rep["families"]["reward"]["aspects"]) == {"CoverReward"}
    assert rep["families"]["step"]["changed"] == 0


def test_princess(grid, monkeypatch):
    """A prone Princess takes the last path of her list."""
    import megamek_gym.sim.game_movement as gm
    orig = gm.select_move

    def patched(moves, opp_obs, *a, **kw):
        i = orig(moves, opp_obs, *a, **kw)
        return len(moves) - 1 if opp_obs.get("prone") else i
    monkeypatch.setattr(gm, "select_move", patched)
    rep = _diff(grid, ["princess"])
    assert _changed(rep, "princess") == {"opp-prone"}
    assert set(rep["families"]["princess"]["aspects"]) == {"choice"}
    assert rep["families"]["princess"]["classes"]["posture"]["opp-prone"]["changed"] == 1


def test_fire(grid, monkeypatch):
    """+1 to hit a target standing in water: the to-hit numbers against it change."""
    from megamek_gym.sim import firing
    orig = firing.compute_to_hit

    def patched(attacker, target, weapon, board, los_table, *a, **kw):
        tn = orig(attacker, target, weapon, board, los_table, *a, **kw)
        wet = board.water_depth(target.x, target.y) and not board.on_bridge_deck(target.x, target.y)
        return tn + 1 if tn is not None and wet else tn
    monkeypatch.setattr(firing, "compute_to_hit", patched)
    rep = _diff(grid, ["fire"])
    ch = _changed(rep, "fire")
    assert "opp-water" in ch and "water10" in ch and "open0" not in ch
    cls = rep["families"]["fire"]["classes"]["water"]
    assert cls["dry"]["changed"] == 0
    assert {u["aspect"] for u in rep["unexpected"]} >= {"to_hit:rl->opp", "to_hit:opp->rl"}


def test_physical(grid, monkeypatch):
    """Princess never kicks a prone unit."""
    from megamek_gym.sim import melee
    orig = melee.select_best_physical

    def patched(attacker, target, *a, **kw):
        return None if target.prone else orig(attacker, target, *a, **kw)
    monkeypatch.setattr(melee, "select_best_physical", patched)
    rep = _diff(grid, ["physical"])
    assert _changed(rep, "physical") == {"melee-rl-prone"}
    assert set(rep["families"]["physical"]["aspects"]) == {"opp_choice"}


def test_psr(grid, monkeypatch):
    """One more point of heat after a fall of a unit with a gyro hit: seen under the
    dice that always fail, in the gyro state only."""
    from megamek_gym.sim.game import Game
    orig = Game._apply_fall

    def patched(self, unit, *a, **kw):
        out = orig(self, unit, *a, **kw)
        if unit.gyro_hits:
            unit.heat += 1
        return out
    monkeypatch.setattr(Game, "_apply_fall", patched)
    rep = _diff(grid, ["psr"])
    assert _changed(rep, "psr") == {"gyro1"}
    assert set(rep["families"]["psr"]["aspects"]) == {"fail:unit_after"}


def test_step(grid, monkeypatch):
    """A shut-down RL unit sheds one heat point less in the heat phase."""
    from megamek_gym.sim.game import Game
    orig = Game._resolve_heat

    def patched(self):
        was = self.rl_unit.shutdown
        out = orig(self)
        if was:
            self.rl_unit.heat += 1
        return out
    monkeypatch.setattr(Game, "_resolve_heat", patched)
    rep = _diff(grid, ["step"], ["step:damage=rl-shutdown"])
    assert _changed(rep, "step") == {"shutdown"}
    assert rep["unexpected"] == []


def test_expect_clauses():
    cls = {d: ["x"] for d in bd.DIMS}
    cls["board"], cls["terrain"] = ["bf2"], ["bridge", "opp-open"]
    c = bd.parse_expect(["psr,step:board=bf2,terrain=bridge", "obs:"])
    assert bd.expected(c, "psr", "fail:record", "s", cls)
    assert not bd.expected(c, "fire", "plan:rl->opp", "s", cls)
    assert bd.expected(c, "obs", "anything", "s", cls)
    cls["terrain"] = ["open"]
    assert not bd.expected(c, "step", "units_after", "s", cls)
    with pytest.raises(SystemExit):
        bd.parse_expect(["nofamily:board=bf2"])
    with pytest.raises(SystemExit):
        bd.parse_expect(["obs:colour=red"])


def test_canon_is_stable():
    class Obj:
        def __init__(self):
            self.a = {3, 1}
            self.b = (0.1 + 0.2,)
    assert bd.canon(Obj()) == {"__type__": "Obj", "a": [1, 3], "b": [0.3]}
    assert bd.digest(bd.canon({"b": 1, "a": [1.0000000001]})) == bd.digest({"a": [1.0], "b": 1})
    assert "0x" not in bd.canon(object())


def test_unrepresentable_is_reported(grid):
    """A state the tree cannot build (a unit it does not have) is listed, not skipped."""
    states, classes, w, base = grid
    st = json.loads(json.dumps(states[0]))
    st["units"][1]["model"] = "NOPE-1"
    st["id"] += "-bad"
    got = w.evaluate(st, ["moves"], False)
    assert "unrepresentable" in got and "NOPE-1" in got["unrepresentable"]
    rep = bd.compare([st], {st["id"]: got}, {st["id"]: got}, {st["id"]: classes[states[0]["id"]]},
                     ["moves"], [])
    assert rep["unrepresentable"][0]["state"] == st["id"]
    assert rep["families"]["moves"]["compared"] == 0


def test_cli_no_op(tmp_path):
    """The whole path (git archive of HEAD, two worker processes per side, the
    report): HEAD's sim against itself on one cell, two families: nothing changes,
    exit 0. Skipped when the working tree's sim differs from HEAD's."""
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--",
                            "megamek_gym", "tests/sim_validation",
                            ":(exclude)*.swp"],     # an editor's swap file is no sim change
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        pytest.skip("uncommitted sim changes: HEAD is not the working tree")
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "validation" / "behaviour_diff.py"),
                        "--base", "HEAD", "--boards", "woodland", "--units", "locust",
                        "--families", "moves,fire", "--jobs", "2", "--json", str(out),
                        "--megamek-dir", str(MEGAMEK)],
                       capture_output=True, text=True, timeout=600,
                       env={**__import__("os").environ, "MEGAMEK_WS": "off"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rep = json.loads(out.read_text())
    assert rep["pathfinder"] in ("compiled", "python")
    assert rep["families"]["moves"]["compared"] == len(rep["states"]) > 20
    assert rep["unexpected"] == [] and rep["unrepresentable"] == []
