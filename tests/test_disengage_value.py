"""tools/analysis/disengage_value.py: a frozen policy with its out-of-sight destinations taken away
after first contact, and the controls that push it off its argmax the same way."""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, load_spatial_agent, select_action_greedy
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/analysis"))
spec = importlib.util.spec_from_file_location("disengage_value", ROOT / "tools/analysis/disengage_value.py")
dv = importlib.util.module_from_spec(spec)
sys.modules["disengage_value"] = dv  # spawned workers resolve the module by name
spec.loader.exec_module(dv)

DESERT = "Map Set 3/16x17 Desert Mountain 2"
SEEDS = list(range(1, 13))
ARMS = list(dv.ARMS)
CPU = torch.device("cpu")


def _cfg():
    return MegaMekConfig(backend="sim", randomize_start=True, max_game_rounds=12, rl_unit="Jenner JR7-D",
                         opponent_unit=["Jenner JR7-D"], board=DESERT, reward_mode="expected", gamma=0.9)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = _cfg()
    torch.manual_seed(5)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


@pytest.fixture(scope="module")
def played(ckpt):
    _, games = dv.run(str(ckpt), ARMS, SEEDS)
    return games


def _by(games, arm):
    return {g["seed"]: g for g in games if g["arm"] == arm}


def _plain_game(ckpt, seed):
    """The checkpoint's greedy game without the tool: actions and the per-round record."""
    cfg = dv.load_config(str(ckpt), None)
    env = MegaMekSimEnv(config=cfg)
    agent, _, _ = load_spatial_agent(str(ckpt), board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=CPU)
    obs, info = env.reset(seed=seed)
    actions, done = [], False
    while not done:
        a = select_action_greedy(agent, obs, info["action_mask"], CPU)
        actions.append([int(v) for v in a])
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    rs = dv.round_series(env._game)
    env.close()
    return actions, rs


def test_policy_arm_is_the_plain_greedy_game(ckpt, played):
    pol = _by(played, "policy")
    for seed in SEEDS[:4]:
        actions, rs = _plain_game(ckpt, seed)
        assert pol[seed]["actions"] == actions
        assert pol[seed]["round_series"] == rs
        assert pol[seed]["triggers"] == 0 and pol[seed]["subs"] == []


def test_arms_follow_the_policy_until_their_first_intervention(played):
    pol = _by(played, "policy")
    forced_any = 0
    for arm in ARMS[1:]:
        for seed, g in _by(played, arm).items():
            p = pol[seed]
            if not g["subs"]:
                # no forced decision: the policy's game, record for record
                assert g["actions"] == p["actions"] and g["outcome"] == p["outcome"]
                assert g["round_series"] == p["round_series"]
                continue
            forced_any += 1
            k = g["subs"][0]["step"] - 1
            assert g["actions"][:k] == p["actions"][:k]
            assert g["actions"][k] != p["actions"][k]
            assert g["subs"][0]["g_hex"] == p["actions"][k][0]  # the trigger saw the policy's own choice
    assert forced_any > 0  # the fixture exercises the intervention


def test_all_stay_and_swap_arms_share_their_first_trigger(played):
    """The first trigger is a fact of the policy's game: every intervening arm meets it at the same
    decision with the same greedy hex (they differ only in the substitute)."""
    first = {}
    for arm in ARMS[1:]:
        for seed, g in _by(played, arm).items():
            if g["first_trigger_round"] is None:
                continue
            first.setdefault(seed, set()).add(g["first_trigger_round"])
    assert first and all(len(v) == 1 for v in first.values())


def test_substitutes_are_in_their_class(ckpt, played):
    """Replay each forced game on a fresh env; at every forced decision the substitute hex is in
    sight (stay) / out of sight and not the policy's (swap) / out of sight below the best in-sight
    hex's logit (swapm), recomputed from the observation's legal moves."""
    cfg = dv.load_config(str(ckpt), None)
    env = MegaMekSimEnv(config=cfg)
    agent, _, _ = load_spatial_agent(str(ckpt), board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=CPU)
    w = env.board_width
    checked = {k: 0 for k in ("stay", "swap", "swapm")}
    for g in played:
        if not g["subs"]:
            continue
        kind = g["arm"].rstrip("1")
        subs = {s["step"]: s for s in g["subs"]}
        obs, info = env.reset(seed=g["seed"])
        for i, a in enumerate(g["actions"], start=1):
            if i in subs:
                s = subs[i]
                moves = env._last_raw_obs["legal_moves"]
                sight = {}
                for key, idx in env._hex_move_lookup.items():
                    h = key[1] * w + key[0]
                    sight[h] = sight.get(h, False) or bool(moves[idx].get("has_los"))
                assert a[0] == s["s_hex"] and not sight[s["g_hex"]]
                greedy = select_action_greedy(agent, obs, info["action_mask"], CPU)
                assert int(greedy[0]) == s["g_hex"]
                if kind == "stay":
                    assert sight[a[0]]
                else:
                    assert not sight[a[0]] and a[0] != s["g_hex"]
                if kind == "swapm":
                    logits = dv.dest_logits(agent, obs)
                    top = max(float(logits[h]) for h, v in sight.items() if v)
                    assert float(logits[a[0]]) <= top
                checked[kind] += 1
            obs, _, term, trunc, info = env.step(np.array(a))
        assert len(g["actions"]) == i
    env.close()
    assert all(checked.values()), checked


def test_once_arms_force_at_most_once(played):
    for arm in ("stay1", "swap1", "swapm1"):
        for g in _by(played, arm).values():
            assert g["triggers"] <= 1 and g["forced"] <= 1


def test_seeded_and_worker_split(ckpt, played):
    _, again = dv.run(str(ckpt), ["policy", "stay", "swapm"], SEEDS[:6], workers=2)
    ref = {(g["arm"], g["seed"]): g for g in played}
    for g in again:
        r = ref[(g["arm"], g["seed"])]
        assert g["actions"] == r["actions"] and g["outcome"] == r["outcome"] and g["subs"] == r["subs"]


def test_seeded_error_controls(ckpt, played, monkeypatch):
    """The trigger reads the sight test: every hex in sight -> no trigger, the stay arm is the
    policy's game; every hex out of sight -> triggers but no in-sight substitute (unforced), the
    stay arm is again the policy's game, while the unpatched stay arm differs on some seed."""
    pol = _by(played, "policy")
    assert any(_by(played, "stay")[s]["actions"] != pol[s]["actions"] for s in SEEDS)
    for every, trig in ((True, False), (False, True)):
        monkeypatch.setattr(dv, "hex_sight", lambda env, v=every: {h: v for h in range(env.board_width * 17)})
        _, games = dv.run(str(ckpt), ["stay"], SEEDS)
        assert all(g["actions"] == pol[g["seed"]]["actions"] and g["forced"] == 0 for g in games)
        assert any(g["triggers"] for g in games) == trig


def test_summary_and_cli(ckpt, played, tmp_path, capsys):
    games = [dict(g, _rec=0) for g in played]
    s = dv.summarize(games, ARMS)
    assert s["arms"]["policy"]["forced"] == 0
    v = s["paired"]["swapm - stay"]
    assert v["pairs"] == len(SEEDS)
    sc = {a: {g["seed"]: dv.score(g) for g in played if g["arm"] == a} for a in ARMS}
    assert v["diff"] == pytest.approx(100 * np.mean([sc["swapm"][k] - sc["stay"][k] for k in SEEDS]))
    ph = dv.phases({"round_series": [{"r": 1, "sees": [False, False]}, {"r": 2, "sees": [True, False]},
                                     {"r": 3, "sees": [False, False]}, {"r": 4, "sees": [False, True]}]})
    assert ph == {"P": 1, "O": 1, "I": 2, "recontacts": 1}
    out = tmp_path / "rec.json.gz"
    assert dv.main(["run", "--checkpoint", str(ckpt), "--arms", "policy", "stay1", "--seeds", "1-2",
                    "--out", str(out)]) == 0
    assert dv.main(["report", str(out), str(out)]) == 0
    text = capsys.readouterr().out
    assert "stay1 - policy" in text and "2 records" in text
