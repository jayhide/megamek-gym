"""tools/analysis/pocket_opening.py: scripted openings into the open, then the checkpoint's policy."""
from __future__ import annotations

import dataclasses
import gzip
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.unit import UNIT_TEMPLATES

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/analysis"))
spec = importlib.util.spec_from_file_location("pocket_opening", ROOT / "tools/analysis/pocket_opening.py")
po = importlib.util.module_from_spec(spec)
sys.modules["pocket_opening"] = po  # spawned workers resolve the module by name
spec.loader.exec_module(po)

import loss_anatomy  # noqa: E402  (tools/analysis, on the path above)

DESERT = "Map Set 3/16x17 Desert Mountain 2"
SEEDS = list(range(1, 41))  # 10 of them start in the pocket
ARMS = ["policy", "go:2,4", "hold:0,5", "go:3,4"]


def _cfg(**kw):
    base = dict(backend="sim", randomize_start=True, max_game_rounds=10, rl_unit="UrbanMech UM-R60",
                opponent_unit=["UrbanMech UM-R60"], board=DESERT, reward_mode="expected", gamma=0.9)
    base.update(kw)
    return MegaMekConfig(**base)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = _cfg()
    torch.manual_seed(3)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


@pytest.fixture(scope="module")
def played(ckpt):
    return po.run(str(ckpt), ARMS, SEEDS)


@pytest.fixture(scope="module")
def table():
    env = MegaMekSimEnv(config=_cfg())
    env.reset(seed=1)
    t = po.route_table(env)
    env.close()
    return t


def test_parse_arms_and_seeds():
    assert po.parse_arm("policy") == po.Arm("policy", "policy", None)
    assert po.parse_arm("go:2,4") == po.Arm("go:2,4", "go", (2, 4))
    assert po.parse_arm("hold:0,5").target == (0, 5)
    assert po.parse_arm("open:2,4@fire") == po.Arm("open:2,4@fire", "open", (2, 4), "fire")
    assert po.parse_arm("open:0,5@6") == po.Arm("open:0,5@6", "open", (0, 5), 6)
    assert po.parse_arm("stay:3,4") == po.Arm("stay:3,4", "stay", (3, 4), None)
    for bad in ("walk:2,4", "policy:1,1", "go", "hold:", "open:2,4", "open:2,4@0", "open:2,4@x",
                "stay:2,4@6", "go:2,4@6", "open:2@6"):
        with pytest.raises(ValueError):
            po.parse_arm(bad)
    assert po.parse_seeds("1-3,7") == [1, 2, 3, 7] and po.parse_seeds("5") == [5]


def test_route_table_is_a_round_metric(table):
    d = table.rounds_to((2, 4))
    assert all(d[(2, 4, f)] == 0 for f in range(6))
    for s, k in d.items():  # every state k rounds out has a move to a state k - 1 out: the count is a path
        if k:
            assert min(d.get(t, po.FAR) for t in table.successors(s)) == k - 1
    # the UrbanMech from the pocket (rounds on the empty board, the urbie-standoff entry's feas.py numbers)
    best = lambda h: min(d.get((h[0], h[1], f), po.FAR) for f in range(6))  # noqa: E731
    assert best((0, 1)) == 2 and best((0, 0)) == 3 and d[(4, 0, 3)] == 4
    hbk = po.RouteTable(UNIT_TEMPLATES["Hunchback HBK-4G"], table.board).rounds_to((2, 4))
    assert hbk[(0, 1, 3)] == 1 and min(hbk[(4, 0, f)] for f in range(6)) == 2


def test_route_action_is_legal_and_fastest(ckpt, table):
    env = MegaMekSimEnv(config=_cfg())
    for seed in SEEDS[:12]:
        env.reset(seed=seed)
        for goal in ((2, 4), (0, 5), (3, 4)):
            a = po.route_action(env, table, goal)
            x, y, f = int(a[0]) % env.board_width, int(a[0]) // env.board_width, int(a[1])
            assert (x, y, f) in env._hex_move_lookup
            d = table.rounds_to(goal)
            assert d.get((x, y, f), po.FAR) == min(d.get(k[:3], po.FAR) for k in env._hex_move_lookup)
    env.close()


def _game(g):
    return {k: v for k, v in g.items() if k not in ("arm", "script_steps", "handback_round", "handback_reason",
                                                  "goal_round")}


def test_noop_script_reproduces_the_policy_game(ckpt, monkeypatch):
    """With a script that plays the policy's own greedy move, every opening arm's game is the
    policy's game (record for record): the driver changes nothing but who chooses."""
    monkeypatch.setattr(po.Driver, "script", lambda self: po.select_action_greedy(
        self.agent, self._obs, self._mask, torch.device("cpu")))
    orig_act = po.Driver.act

    def act(self, obs, info):
        self._obs, self._mask = obs, info["action_mask"]
        return orig_act(self, obs, info)

    monkeypatch.setattr(po.Driver, "act", act)
    _, games = po.run(str(ckpt), ARMS, SEEDS)
    base = {g["seed"]: g for g in games if g["arm"] == "policy"}
    assert len(base) >= 5
    scripted = 0
    for g in games:
        assert _game(g) == _game(base[g["seed"]])
        scripted += g["script_steps"]
    assert scripted > 0  # the no-op script did play decisions


def test_policy_arm_is_the_loss_anatomy_game(ckpt, played):
    """Same seeding as the stored loss_anatomy.py records (the gate of the entry)."""
    _, games = played
    pol = [g for g in games if g["arm"] == "policy"][:4]
    _, ref = loss_anatomy.run(str(ckpt), [g["seed"] for g in pol])
    for g, r in zip(pol, ref):
        assert (g["seed"], g["outcome"], g["rounds"], g["round_series"], g["starts"]) == (
            r["seed"], r["outcome"], r["rounds"], r["round_series"], r["starts"])


def test_arms_keep_pocket_seeds_and_hand_back(ckpt, played):
    cfg, games = played
    by = {a: [g for g in games if g["arm"] == a] for a in ARMS}
    seeds = [g["seed"] for g in by["policy"]]
    assert seeds and all([g["seed"] for g in by[a]] == seeds for a in ARMS)
    assert all(tuple(g["starts"][0]) in po.POCKET for g in games)
    env = MegaMekSimEnv(config=_cfg())
    kept = [s for s in SEEDS if (env.reset(seed=s), tuple(env._game.deploy_hexes[0]))[1] in po.POCKET]
    env.close()
    assert kept == seeds
    assert all(g["script_steps"] == 0 and g["handback_reason"] is None for g in by["policy"])
    for a in ARMS[1:]:
        arm = po.parse_arm(a)
        cap = po.GO_CAP if arm.kind == "go" else po.HOLD_CAP
        for g in by[a]:
            rs = {r["r"]: r for r in g["round_series"]}
            if g["handback_reason"] is None:  # the game ended while scripted
                assert g["script_steps"] == g["rounds"] <= cap
                continue
            assert g["handback_reason"] in ({"goal", "sight", "cap"} if arm.kind == "go" else {"sight", "cap"})
            # one decision a round: the script played every round before the hand-back
            assert g["script_steps"] == g["handback_round"] - 1
            if g["handback_reason"] == "goal":
                assert tuple(rs[g["handback_round"] - 1]["pos"][0]) == arm.target
            if g["handback_reason"] == "cap":
                assert g["handback_round"] == cap + 1
            if arm.kind == "hold" and g["goal_round"] is not None:
                # once on the target the hold script stays there until the hand-back
                for r in range(g["goal_round"], g["handback_round"]):
                    assert tuple(rs[r]["pos"][0]) == arm.target
    # the scripted games differ from the policy's somewhere (the script is not the policy)
    assert any(_game(g) != _game(b) for a in ARMS[1:] for g, b in zip(by[a], by["policy"]))
    s = po.summarize(games, ARMS, [0.9, 1.0])
    assert s["arms"]["go:2,4"]["vs_baseline"]["pairs"] == len(seeds)
    assert "vs policy" in po.format_summary(s)


def test_seeded_and_workers_change_nothing(ckpt, played):
    _, games = played
    _, again = po.run(str(ckpt), ARMS, SEEDS, workers=2)
    assert again == games


def test_cli_writes_gz(ckpt, tmp_path, capsys):
    out = tmp_path / "rec.json.gz"
    assert po.main(["--checkpoint", str(ckpt), "--arms", "policy", "hold:2,4", "--seeds", "1-12",
                    "--out", str(out)]) == 0
    assert "games per arm" in capsys.readouterr().out
    rec = json.loads(gzip.decompress(out.read_bytes()))
    assert rec["arms"] == ["policy", "hold:2,4"] and rec["games"]
    assert rec["rl_starts"] == [list(h) for h in po.POCKET]


OPEN_ARMS = ["policy", "open:2,4@fire", "open:0,5@3", "stay:2,4"]


def _entry(y, rl_shots=0, opp_shots=0, snapshots=True):
    units = [{"x": 2, "y": y}, {"x": 5, "y": 9}]
    e = {"rl_firing": {"hits": [{"hit": False}] * rl_shots}, "opp_firings": [{"hits": [{"hit": True}] * opp_shots}]}
    if snapshots:
        e["phase_snapshots"] = {"post_movement": units}
    else:
        e["unit_states"] = units
    return e


def test_fired_in_open():
    assert po.fired_in_open(_entry(4, rl_shots=1))
    assert po.fired_in_open(_entry(6, opp_shots=2))
    assert po.fired_in_open(_entry(5, rl_shots=1, snapshots=False))
    assert not po.fired_in_open(_entry(4))  # no fire
    assert not po.fired_in_open(_entry(3, rl_shots=2, opp_shots=1))  # fire, but the RL unit not in the open
    assert not po.fired_in_open({"rl_firing": None, "opp_firings": []})


@pytest.fixture(scope="module")
def played_open(ckpt):
    return po.run(str(ckpt), OPEN_ARMS, SEEDS)


def test_open_and_stay_arms_hand_back_by_their_rule(played_open):
    _, games = played_open
    by = {a: [g for g in games if g["arm"] == a] for a in OPEN_ARMS}
    seeds = [g["seed"] for g in by["policy"]]
    assert seeds and all([g["seed"] for g in by[a]] == seeds for a in OPEN_ARMS)
    reasons = Counter()
    for a in OPEN_ARMS[1:]:
        arm = po.parse_arm(a)
        for g in by[a]:
            rs = {r["r"]: r for r in g["round_series"]}
            reasons[(a, g["handback_reason"])] += 1
            fired = [r for r in sorted(rs) if (r_ := rs[r])["pos"][0][1] >= po.OPEN_Y and any(r_["shots"])]
            if g["handback_reason"] is None:  # scripted to the end
                assert g["script_steps"] == g["rounds"]
                if arm.kind == "open" and arm.until == "fire":
                    # never fired in the open before the last decision, and the cap not passed
                    assert all(r >= g["rounds"] for r in fired) and g["rounds"] <= po.HOLD_CAP
                elif arm.kind == "open":
                    assert g["rounds"] <= arm.until
                continue
            assert arm.kind == "open"  # stay never hands back
            assert g["script_steps"] == g["handback_round"] - 1
            if arm.until == "fire":
                assert g["handback_reason"] in ("fire", "cap")
                if g["handback_reason"] == "fire":  # the round before the hand-back is the first fire in the open
                    assert fired and fired[0] == g["handback_round"] - 1
                else:
                    assert g["handback_round"] == po.HOLD_CAP + 1 and not fired
            else:
                assert g["handback_reason"] == "round" and g["handback_round"] == arm.until + 1
            if g["goal_round"] is not None:  # on the target the script stays there until the hand-back
                end = g["handback_round"] or g["rounds"] + 1
                for r in range(g["goal_round"], end):
                    if r in rs:
                        assert tuple(rs[r]["pos"][0]) == arm.target
    for a in OPEN_ARMS[1:]:  # the script plays to the end in stay; open hands back by its rule
        assert sum(g["script_steps"] for g in by[a]) > 0
    assert reasons[("open:0,5@3", "round")] > 0 and reasons[("open:2,4@fire", "fire")] > 0
    assert reasons[("stay:2,4", None)] == len(seeds)
    s = po.summarize(games, OPEN_ARMS, [0.9])
    assert s["arms"]["stay:2,4"]["handback"] == {"None": len(seeds)}
    w, l = s["arms"]["stay:2,4"]["wins"], s["arms"]["stay:2,4"]["losses"]
    assert s["arms"]["stay:2,4"]["fight_win_share"] == (100 * w / (w + l) if w + l else None)
    assert "open:2,4@fire" in po.format_summary(s)
