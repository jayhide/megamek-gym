"""No-contact cost (``no_contact_cost``, ``reward.NoContactCostReward``; docs/no-contact-cost-design.md).

The term on constructed reward views (in sight / out of sight / beyond range / usable weapons /
destroyed enemies / 1 vs N / game-ending steps), the composite (component only when on, name,
anneal exemption), config validation and legacy default, seeded sim games whose summed term equals
an independent recomputation from the round log (line of sight from the game's LOS table on the
round's end-of-round snapshot; every game's ending step uncharged: kills, round cap, the
opponents' opening move), seeded-error controls, the TensorBoard key of a short ``train_ppo.py`` run
and ``eval.py`` on its checkpoint.
"""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.reward import (CompositeReward, NoContactCostReward, TimeCostReward,
                                WinLossReward, build_composite_reward, hex_distance)

ROOT = Path(__file__).resolve().parents[1]
DESERT = "Map Set 3/16x17 Desert Mountain 2"
WOODLAND = "Map Set 6/16x17 Woodland"


# ---------------------------------------------------------------- constructed views

def _weapon(long_range, destroyed=False, out_of_ammo=False):
    return {"name": "w", "long_range": long_range, "destroyed": destroyed,
            "out_of_ammo": out_of_ammo}


def _unit(uid, owner, x, y, weapons=(), destroyed=False):
    return {"id": uid, "owner": owner, "x": x, "y": y, "destroyed": destroyed,
            "weapons": list(weapons)}


def _view(units, per_enemy, terminated=False, truncated=False):
    return {"units": units, "has_los_current": any(per_enemy),
            "has_los_current_per_enemy": list(per_enemy),
            "terminated": terminated, "truncated": truncated}


def _fn(definition="los"):
    fn = NoContactCostReward(definition=definition)
    fn.set_rl_owner(0)
    return fn


RL = _unit(1, 0, 5, 5, [_weapon(9)])
FAR = _unit(2, 1, 5, 16, [_weapon(6)])     # 11 hexes
NEAR = _unit(2, 1, 5, 10, [_weapon(6)])    # 5 hexes


class TestConstructed:
    def test_in_sight_free_out_of_sight_charged(self):
        fn = _fn()
        assert fn.compute({}, _view([RL, NEAR], [True]), False) == 0.0
        assert fn.compute({}, _view([RL, NEAR], [False]), False) == -1.0

    def test_los_ignores_range(self):
        """A1: in sight beyond every weapon's range is contact."""
        assert _fn("los").compute({}, _view([RL, FAR], [True]), False) == 0.0

    def test_los_range(self):
        assert hex_distance(5, 5, 5, 16) == 11 and hex_distance(5, 5, 5, 10) == 5
        fn = _fn("los_range")
        assert fn.compute({}, _view([RL, FAR], [True]), False) == -1.0     # 11 > max(9, 6)
        assert fn.compute({}, _view([RL, NEAR], [True]), False) == 0.0
        assert fn.compute({}, _view([RL, NEAR], [False]), False) == -1.0
        # the enemy's range counts too: RL reaches 3, the enemy 12
        rl3 = _unit(1, 0, 5, 5, [_weapon(3)])
        far12 = _unit(2, 1, 5, 16, [_weapon(12)])
        assert fn.compute({}, _view([rl3, far12], [True]), False) == 0.0
        # exactly at range is contact
        at9 = _unit(2, 1, 5, 14, [_weapon(1)])
        assert hex_distance(5, 5, 5, 14) == 9
        assert fn.compute({}, _view([RL, at9], [True]), False) == 0.0

    def test_los_range_usable_weapons_only(self):
        fn = _fn("los_range")
        enemy = _unit(2, 1, 5, 12, [_weapon(3)])  # 7 hexes
        for dead in (_weapon(9, destroyed=True), _weapon(9, out_of_ammo=True)):
            rl = _unit(1, 0, 5, 5, [dead, _weapon(3)])
            assert fn.compute({}, _view([rl, enemy], [True]), False) == -1.0
        rl = _unit(1, 0, 5, 5, [_weapon(9, out_of_ammo=True), _weapon(7)])
        assert fn.compute({}, _view([rl, enemy], [True]), False) == 0.0
        # two disarmed units are never in contact
        bare = _unit(1, 0, 5, 11, [_weapon(9, destroyed=True)])
        enemy0 = _unit(2, 1, 5, 12, [])
        assert fn.compute({}, _view([bare, enemy0], [True]), False) == -1.0

    def test_one_vs_n(self):
        """Contact with any live enemy, per enemy in unit order."""
        e1 = _unit(2, 1, 5, 16, [_weapon(3)])    # far
        e2 = _unit(3, 1, 5, 9, [_weapon(3)])     # 4 hexes
        for d in ("los", "los_range"):
            fn = _fn(d)
            assert fn.compute({}, _view([RL, e1, e2], [False, True]), False) == 0.0
            assert fn.compute({}, _view([RL, e1, e2], [False, False]), False) == -1.0
        fn = _fn("los_range")
        # only the far one in sight: beyond range
        assert fn.compute({}, _view([RL, e1, e2], [True, False]), False) == -1.0
        # a destroyed enemy is never contact (even if a stale flag said seen)
        dead = _unit(3, 1, 5, 9, [_weapon(3)], destroyed=True)
        assert fn.compute({}, _view([RL, e1, dead], [False, True]), False) == -1.0

    @pytest.mark.parametrize("definition", ["los", "los_range"])
    def test_game_ending_step_never_charged(self, definition):
        fn = _fn(definition)
        for kw in ({"terminated": True}, {"truncated": True}):
            # the terminal observation on master reads no line of sight
            assert fn.compute({}, _view([RL, NEAR], [False], **kw), kw.get("terminated", False)) == 0.0
            assert fn.compute({}, _view([RL, NEAR], [True], **kw), kw.get("terminated", False)) == 0.0
        # the env passes `terminated` as an argument; truncation is read from the view
        assert fn.compute({}, _view([RL, NEAR], [False]), True) == 0.0

    def test_bad_definition(self):
        with pytest.raises(ValueError, match="no_contact_def"):
            NoContactCostReward(definition="shots")


# ---------------------------------------------------------------- composite and config

class TestComposite:
    def test_off_adds_nothing(self):
        for mode in ("actual", "expected"):
            names = build_composite_reward(MegaMekConfig(reward_mode=mode)).component_names
            assert "NoContactCostReward" not in names

    def test_on_component_and_weight(self):
        cfg = MegaMekConfig(reward_mode="expected", no_contact_cost=0.2, time_cost=0.1)
        comp = build_composite_reward(cfg)
        assert comp.component_names[-3:] == ["TimeCostReward", "NoContactCostReward", "WinLossReward"]
        fn, w = comp.components[-2]
        assert isinstance(fn, NoContactCostReward) and w == 0.2 and fn.definition == "los"
        assert not fn.annealed
        cfg = MegaMekConfig(no_contact_cost=0.3, no_contact_def="los_range", no_contact_anneal=True)
        fn, w = build_composite_reward(cfg).components[-2]
        assert (fn.definition, fn.annealed, w) == ("los_range", True, 0.3)

    @pytest.mark.parametrize("anneal", [False, True])
    def test_anneal_exemption(self, anneal):
        """shaping_scale decays the term only under no_contact_anneal; the other shaping terms
        (time_cost) decay as before."""
        comp = build_composite_reward(MegaMekConfig(no_contact_cost=0.2, time_cost=0.1,
                                                    no_contact_anneal=anneal))
        comp.set_rl_owner(0)
        comp.set_shaping_scale(0.25)
        comp.compute({}, _view([RL, NEAR], [False]), False)
        d = {n: weighted for n, _, weighted in comp.last_details}
        assert d["TimeCostReward"] == pytest.approx(-0.1 * 0.25)
        assert d["NoContactCostReward"] == pytest.approx(-0.2 * (0.25 if anneal else 1.0))
        assert comp._is_terminal[-1] is True  # WinLoss stays exempt

    def test_episode_totals_and_reset(self):
        comp = CompositeReward([(NoContactCostReward(), 0.5), (WinLossReward(), 1.0)])
        comp.set_rl_owner(0)
        comp.compute({}, _view([RL, NEAR], [False]), False)
        comp.compute({}, _view([RL, NEAR], [True]), False)
        comp.compute({}, _view([RL, NEAR], [False]), False)
        assert comp.episode_totals["NoContactCostReward"] == pytest.approx(-1.0)
        comp.reset()
        assert comp.episode_totals["NoContactCostReward"] == 0.0
        assert comp.components[0][0]._rl_owner == -1

    def test_time_cost_unchanged(self):
        assert TimeCostReward().compute({}, {}, False) == -1.0


class TestConfig:
    def test_defaults_and_legacy(self):
        cfg = MegaMekConfig()
        assert (cfg.no_contact_cost, cfg.no_contact_def, cfg.no_contact_anneal) == (0.0, "los", False)
        assert LEGACY_DEFAULTS["no_contact_cost"] == 0.0
        saved = dataclasses.asdict(MegaMekConfig(no_contact_cost=0.2))
        for k in ("no_contact_cost", "no_contact_def", "no_contact_anneal"):
            saved.pop(k)
        old = MegaMekConfig.from_saved(saved)
        assert (old.no_contact_cost, old.no_contact_def, old.no_contact_anneal) == (0.0, "los", False)
        assert "NoContactCostReward" not in build_composite_reward(old).component_names

    @pytest.mark.parametrize("kw, match", [
        ({"no_contact_cost": -0.1}, "no_contact_cost"),
        ({"no_contact_def": "range"}, "no_contact_def"),
        ({"no_contact_cost": 0.2, "backend": "java", "action_space_type": "hierarchical"}, "sim only"),
    ])
    def test_validation(self, kw, match):
        with pytest.raises(ValueError, match=match):
            MegaMekConfig(**kw)

    def test_java_backend_off_is_fine(self):
        MegaMekConfig(backend="java", no_contact_cost=0.0)

    def test_yaml_roundtrip(self, tmp_path):
        cfg = MegaMekConfig(no_contact_cost=0.2, no_contact_def="los_range", no_contact_anneal=True)
        cfg.save(str(tmp_path / "c.yaml"))
        back = MegaMekConfig.load(str(tmp_path / "c.yaml"))
        assert (back.no_contact_cost, back.no_contact_def, back.no_contact_anneal) == (0.2, "los_range", True)


# ---------------------------------------------------------------- seeded games

def _usable(u):
    r = [w["long_range"] for w in u["weapons"] if not w["destroyed"] and not w["out_of_ammo"]]
    return max(r) if r else 0


def _expected_charge(game, entry, definition):
    """Independent recomputation for one played round: from its end-of-round snapshot
    (``post_heat``) and the game's LOS table, never through ``has_los_current``."""
    snap = entry["phase_snapshots"]["post_heat"]
    rl, opps = snap[0], snap[1:]
    contact = False
    for o in opps:
        if o["destroyed"] or o["x"] < 0:
            continue
        if not game.los_table.has_los(rl["x"], rl["y"], o["x"], o["y"]):
            continue
        if definition == "los" or game.board.hex_distance(rl["x"], rl["y"], o["x"], o["y"]) \
                <= max(_usable(rl), _usable(o)):
            contact = True
    return 0.0 if contact else -1.0


def _play(cfg, seed):
    """One random-action game; per step (charged term, recomputed term, terminal kind)."""
    import numpy as np
    from megamek_gym.sim.env import MegaMekSimEnv
    env = MegaMekSimEnv(config=cfg)
    _, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    game = env._game
    rows = []
    while True:
        masks = env.action_masks()
        dest = rng.choice(np.flatnonzero(masks["dest_mask"]))
        fac = rng.choice(np.flatnonzero(masks["facing_mask"][dest]))
        played = game.round
        first = game.rl_moves_first
        _, _, term, trunc, info = env.step(np.array([dest, fac]))
        got = dict((n, w) for n, _, w in env.reward_fn.last_details)["NoContactCostReward"]
        if term or trunc:
            kind = "cap" if trunc else (
                "opening" if game.round_log[-1]["rl_movement"] is None else "kill")
            rows.append((got, 0.0, kind, first))
            break
        (entry,) = [e for e in game.round_log if e["round"] == played and e["rl_movement"] is not None]
        exp = cfg.no_contact_cost * _expected_charge(game, entry, cfg.no_contact_def)
        assert entry["rl_moves_first"] == first
        rows.append((got, exp, None, first))
    env.close()
    return rows, info


@pytest.mark.parametrize("definition", ["los", "los_range"])
def test_seeded_games_match_recomputation(definition):
    """Random-action games on Desert Mountain 2 (1v1, cap 12 to see cap endings) and Woodland
    (1 vs 2): every step's weighted term = c × the recomputation; the summed term = the episode
    total in info; every game's last step uncharged; kill and cap endings both seen; moves-first
    and moves-second decisions both occur and both have charged steps (the round's end view is
    the live state on the first, the ``round_end`` from before the opponents' opening move on the
    second)."""
    kinds = set()
    charged = 0
    decisions = {True: 0, False: 0}
    charged_by_order = {True: 0, False: 0}
    # Desert seeds 1-11 since the 2026-12-16 upstream-port integration (until then 1-8):
    # seed 11 is the first whose game reaches the round cap
    cells = [
        (MegaMekConfig(board=DESERT, rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D",
                       randomize_start=True, max_game_rounds=12, reward_mode="expected",
                       no_contact_cost=0.2, no_contact_def=definition), range(1, 12)),
        (MegaMekConfig(board=WOODLAND, rl_unit="Hunchback HBK-4G",
                       opponent_unit=["Locust LCT-1V", "Locust LCT-1V"], num_opponents=2,
                       max_game_rounds=25, no_contact_cost=0.3, no_contact_def=definition,
                       max_bv_ratio=0), range(1, 5)),
    ]
    for cfg, seeds in cells:
        for seed in seeds:
            rows, info = _play(cfg, seed)
            for got, exp, kind, first in rows:
                assert got == pytest.approx(exp), (cfg.board, seed, rows)
                charged += got != 0
                decisions[first] += 1
                charged_by_order[first] += got != 0
                if kind:
                    kinds.add(kind)
            assert rows[-1][0] == 0.0
            assert info["reward_components"]["NoContactCostReward"] == pytest.approx(
                sum(r[0] for r in rows))
    assert {"cap", "kill"} <= kinds, kinds
    assert charged > 0
    assert decisions[True] > 0 and decisions[False] > 0, decisions
    assert charged_by_order[True] > 0 and charged_by_order[False] > 0, charged_by_order


def test_obs_los_rule_reward_view():
    """Under ``obs_los_rule`` the reward view's line of sight comes from the rule
    (``Game._los_from_rl`` -> ``obs_los.los_current``), and the term follows it: per non-terminal
    step the charge = c x (no ``firing.unit_los`` line to any live enemy) on the units as they
    stood at the end of the played round -- taken by the test itself, just before the opponents'
    opening move of the next round, else on the live units after the step. BattleForce 2 (water)
    with random actions; steps on which the rule and the standing table differ occur and are
    charged by the rule."""
    import numpy as np
    from megamek_gym.sim import firing
    from megamek_gym.sim.env import MegaMekSimEnv
    cfg = MegaMekConfig(board="Map Set 6/16x17 BattleForce 2", rl_unit="Jenner JR7-D",
                        opponent_unit="Jenner JR7-D", randomize_start=True, max_game_rounds=20,
                        obs_los_rule=True, no_contact_cost=0.2)

    def contact(game):
        rl = game.rl_unit
        live = [o for o in game.opp_units if not o.destroyed and o.deployed]
        rule = any(firing.unit_los(rl, o, game.board, game.los_table)[0] for o in live)
        table = any(game.los_table.has_los(rl.x, rl.y, o.x, o.y) for o in live)
        return rule, table

    steps = differ = 0
    orders = set()
    for seed in range(1, 13):
        env = MegaMekSimEnv(config=cfg)
        env.reset(seed=seed)
        game = env._game
        assert game.obs_los_rule
        rng = np.random.default_rng(seed)
        captured = []
        orig = game._move_all_opponents

        def opening(rl_has_moved, _orig=orig, _g=game, _cap=captured):
            if not rl_has_moved:
                _cap.append(contact(_g))
            return _orig(rl_has_moved=rl_has_moved)
        game._move_all_opponents = opening
        while True:
            masks = env.action_masks()
            dest = rng.choice(np.flatnonzero(masks["dest_mask"]))
            fac = rng.choice(np.flatnonzero(masks["facing_mask"][dest]))
            captured.clear()
            _, _, term, trunc, _ = env.step(np.array([dest, fac]))
            got = dict((n, w) for n, _, w in env.reward_fn.last_details)["NoContactCostReward"]
            if term or trunc:
                assert got == 0.0
                break
            if game.rl_moves_first:
                assert not captured
                rule, table = contact(game)
            else:
                (rule, table), = captured
            assert got == pytest.approx(0.0 if rule else -0.2), (seed, game.round)
            steps += 1
            differ += rule != table
            orders.add(game.rl_moves_first)
        env.close()
    assert steps > 0 and orders == {True, False}
    assert differ > 0, "no step on which the rule and the standing table differ"


def test_opening_move_ending_uncharged():
    """A game the opponents' opening move ends (a fall after the RL step): the step that closed
    the round before is the game's last and is not charged, though its round ended out of sight.
    Constructed by patching the opening move to destroy the RL unit."""
    import numpy as np
    from megamek_gym.sim.env import MegaMekSimEnv
    cfg = MegaMekConfig(board=DESERT, rl_unit="UrbanMech UM-R60", opponent_unit="UrbanMech UM-R60",
                        randomize_start=True, no_contact_cost=0.2)
    for seed in range(1, 40):
        env = MegaMekSimEnv(config=cfg)
        env.reset(seed=seed)
        game = env._game
        # every step: the opponents' opening move of the next round (if they move first)
        # destroys the RL unit
        while True:
            masks = env.action_masks()
            dest = int(np.flatnonzero(masks["dest_mask"])[0])
            fac = int(np.flatnonzero(masks["facing_mask"][dest])[0])
            orig = game._move_all_opponents

            def killing(rl_has_moved, _orig=orig, _g=game):
                out = _orig(rl_has_moved=rl_has_moved)
                if not rl_has_moved:
                    _g.rl_unit.destroyed = True
                return out
            game._move_all_opponents = killing
            _, _, term, trunc, info = env.step(np.array([dest, fac]))
            game._move_all_opponents = orig
            if term:
                if game.round_log[-1]["rl_movement"] is None:
                    got = dict((n, w) for n, _, w in env.reward_fn.last_details)["NoContactCostReward"]
                    assert got == 0.0
                    env.close()
                    return
                break
        env.close()
    pytest.fail("no game ended by the opponents' opening move")


class TestSeededErrorControls:
    def test_charging_terminal_steps_is_caught(self, monkeypatch):
        """A term that charged the game's last step differs from the recomputation's zero there.
        (On master the naive form -- the terminal view's line of sight -- charges every last step,
        since the terminal observation reads False; with the terminal-step fix it charges those
        that ended out of sight: the control charges the step outright so it holds on both.)"""
        orig = NoContactCostReward.compute

        def charges_terminal(self, prev, curr, terminated, board=None):
            if terminated or curr.get("truncated", False):
                return -1.0
            return orig(self, prev, curr, terminated, board)
        monkeypatch.setattr(NoContactCostReward, "compute", charges_terminal)
        cfg = MegaMekConfig(board=DESERT, rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D",
                            randomize_start=True, max_game_rounds=12, no_contact_cost=0.2)
        rows, _ = _play(cfg, 1)
        assert rows[-1][0] == pytest.approx(-0.2) and rows[-1][1] == 0.0

    def test_wrong_round_view_is_caught(self, monkeypatch):
        """Reading the raw observation (the next round's state after the opponents' opening move)
        instead of the end-of-round view differs from the recomputation in some step."""
        from megamek_gym.sim.env import MegaMekSimEnv
        monkeypatch.setattr(MegaMekSimEnv, "_reward_view", staticmethod(lambda obs: obs))
        cfg = MegaMekConfig(board=DESERT, rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D",
                            randomize_start=True, max_game_rounds=12, no_contact_cost=0.2)
        diffs = 0
        for seed in range(1, 13):
            rows, _ = _play(cfg, seed)
            diffs += sum(abs(g - e) > 1e-9 for g, e, _, _ in rows)
        assert diffs > 0

    def test_range_rule_is_caught(self):
        """A recomputation under the other definition differs on some step (the two definitions
        are told apart by the games)."""
        cfg = MegaMekConfig(board=DESERT, rl_unit="UrbanMech UM-R60", opponent_unit="UrbanMech UM-R60",
                            randomize_start=True, max_game_rounds=30, no_contact_cost=0.2,
                            no_contact_def="los_range")
        diffs = 0
        for seed in range(1, 25):
            rows, _ = _play(cfg, seed)
            cfg_los = dataclasses.replace(cfg, no_contact_def="los")
            rows_los, _ = _play(cfg_los, seed)
            # same games (the term never feeds back into play); charges differ where in sight
            # beyond range
            n = min(len(rows), len(rows_los))
            diffs += sum(abs(rows[i][0] - rows_los[i][0]) > 1e-9 for i in range(n))
            if diffs:
                break
        assert diffs > 0


def test_off_leaves_rewards_unchanged():
    """no_contact_cost 0: the same game gives the same reward per step as a config without the
    key's arm; the component is absent."""
    import numpy as np
    from megamek_gym.sim.env import MegaMekSimEnv
    base = MegaMekConfig(board=DESERT, rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D",
                         randomize_start=True, max_game_rounds=10, reward_mode="expected")
    off = dataclasses.replace(base, no_contact_cost=0.0, no_contact_def="los_range",
                              no_contact_anneal=True)
    out = []
    for cfg in (base, off):
        env = MegaMekSimEnv(config=cfg)
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        rs = []
        while True:
            m = env.action_masks()
            d = rng.choice(np.flatnonzero(m["dest_mask"]))
            f = rng.choice(np.flatnonzero(m["facing_mask"][d]))
            _, r, t, tr, info = env.step(np.array([d, f]))
            rs.append(r)
            if t or tr:
                break
        assert "NoContactCostReward" not in info["reward_components"]
        out.append(rs)
        env.close()
    assert out[0] == out[1]


# ---------------------------------------------------------------- trainer + eval

def test_train_and_eval(tmp_path):
    """A short real train_ppo.py run with the cost on: run completes, the saved config keeps the
    keys, TensorBoard has reward/NoContactCostReward; eval.py runs on its checkpoint."""
    cfg = {"backend": "sim", "megamek_dir": str(ROOT.parent / "megamek"),
           "rl_unit": "UrbanMech UM-R60", "opponent_unit": "UrbanMech UM-R60",
           "board": DESERT, "randomize_start": True, "enemy_reach_channels": True,
           "reward_mode": "expected", "no_contact_cost": 0.2,
           "exp_name": "no-contact-test", "cuda": False, "seed": 3, "hidden_size": 64,
           "num_envs": 2, "num_steps": 24, "num_minibatches": 2, "update_epochs": 1,
           "max_game_rounds": 6, "total_timesteps": 2 * 24 * 2, "save_interval": 100}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--config", "cfg.yaml"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (run,) = list((tmp_path / "runs").glob("no-contact-test__*"))
    assert json.loads((run / "run.json").read_text())["status"] == "completed"
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert (saved["no_contact_cost"], saved["no_contact_def"], saved["no_contact_anneal"]) == \
        (0.2, "los", False)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tags = set()
    for ev in run.rglob("events.out.tfevents.*"):
        acc = EventAccumulator(str(ev))
        acc.Reload()
        tags |= set(acc.Tags().get("scalars", []))
    assert "reward/NoContactCostReward" in tags, sorted(tags)
    ckpt = run / "checkpoints" / "latest.pt"
    proc = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt),
                           "--num-episodes", "2", "--deterministic", "--cuda", "false", "--seed", "1",
                           "--megamek-dir", cfg["megamek_dir"]],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (rec_path,) = list((run / "evals").glob("eval_*.json"))
    assert json.loads(rec_path.read_text())["summary"]["episodes"] == 2


# ---------------------------------------------------------------- the prepared queue

def test_queue_configs():
    """configs/queue_no_contact_cost_1209.yaml: every nc arm config = the sb1202 config of its cell
    and seed (configs/open_board_retrain_1202) plus exp_name and the arm's three keys; the
    reproduction config = the stored ds-urbie-tc02 config but for exp_name; the same-file sb1202
    reruns (sbrep) = the sb1202 config of their cell and seed but for exp_name; every entry chains
    evals on seeds 1, 2; entries are longest-first by cell."""
    q = yaml.safe_load((ROOT / "configs" / "queue_no_contact_cost_1209.yaml").read_text())
    arm_keys = {"nc02": {"no_contact_cost": 0.2, "no_contact_def": "los", "no_contact_anneal": False},
                "nc01": {"no_contact_cost": 0.1, "no_contact_def": "los", "no_contact_anneal": False}}
    seen = set()
    for r in q["runs"]:
        assert r["evals"]["seeds"] == [1, 2]
        path = ROOT / r["config"]
        parts = path.stem.split("_")
        cell, arm = parts[0], parts[2]
        s9402 = path.stem.endswith("_s9402")
        y = yaml.safe_load(path.read_text())
        if arm == "tc02rep":
            base = yaml.safe_load((ROOT / "configs/desert_standoff_1206/urbie_desert_tc02.yaml").read_text())
            want = {}
        elif arm == "sbrep":
            base = yaml.safe_load((ROOT / "configs" / "open_board_retrain_1202" /
                                   f"{cell}_desert{'_s9402' if s9402 else ''}.yaml").read_text())
            want = {}
        else:
            base = yaml.safe_load((ROOT / "configs" / "open_board_retrain_1202" /
                                   f"{cell}_desert{'_s9402' if s9402 else ''}.yaml").read_text())
            want = arm_keys[arm]
        delta = {k: v for k, v in y.items() if base.get(k, "<absent>") != v}
        assert delta.pop("exp_name") == f"cnn-mir-{cell}-desert-{arm}-nc1209"
        assert delta == want, (path, delta)
        assert set(base) <= set(y)
        cfg = MegaMekConfig.load(str(path))
        assert cfg.board == DESERT and cfg.total_timesteps == 3_000_000
        seen.add((cell, arm, s9402))
    assert len(seen) == len(q["runs"]) == 23
    for cell in ("urbie", "hbk", "preta", "jenner", "treb"):
        assert {(cell, "nc02", False), (cell, "nc02", True)} <= seen
    for cell in ("urbie", "hbk", "jenner", "treb"):
        assert {(cell, "nc01", False), (cell, "nc01", True)} <= seen
    assert ("urbie", "tc02rep", False) in seen
    for cell in ("jenner", "treb"):
        assert {(cell, "sbrep", False), (cell, "sbrep", True)} <= seen
