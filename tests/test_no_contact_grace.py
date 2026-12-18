"""No-contact cost variants of D-030 (docs/experiments/2026-12-17-hiding-screen.md): the grace period
(``no_contact_grace``) with its contact-counter input (``contact_counter_channel``), and the cost's
own fade schedule (``no_contact_fade_start`` / ``no_contact_fade_end``).

Covers: config (defaults off, ``LEGACY_DEFAULTS``, validation, YAML round trip); the layout (one
plane after every other block, agent sized for it, every other block where it was); the term on
constructed reward views (grace k: rounds 1..k of a no-contact spell free, k + 1 on charged;
game-ending steps never charged; grace 0 = the constant cost); the fade schedule and the
composite's per-component scale; seeded sim games where every step's charge and every
observation's counter plane equal an independent recomputation from the round log (line of sight
from the game's LOS table on each round's end-of-round snapshot), moves-first and moves-second
decisions both seen; seeded-error controls (charging from round k, a counter that does not reset
on contact); off = the same observations and rewards; a short ``train_ppo.py`` run with every key
on (TensorBoard ``charts/no_contact_scale``) and ``eval.py`` on its checkpoint.
"""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, CONTACT_COUNTER_CAP, OBS_SIZE, REACH_CHANNELS,
                                     board_channels_for_jump_mode, compute_obs_size_spatial,
                                     contact_channel_base, pred_reply_channel_base)
from megamek_gym.reward import (CompositeReward, NoContactCostReward, TimeCostReward, WinLossReward,
                                no_contact_fade_scale, round_in_contact)

ROOT = Path(__file__).resolve().parents[1]
DESERT = "Map Set 3/16x17 Desert Mountain 2"
HW = 16 * 17


# ---------------------------------------------------------------- config

class TestConfig:
    def test_defaults_and_legacy(self):
        cfg = MegaMekConfig()
        assert cfg.no_contact_grace == 0
        assert cfg.contact_counter_channel is False
        assert (cfg.no_contact_fade_start, cfg.no_contact_fade_end) == (1.0, 1.0)
        assert LEGACY_DEFAULTS["no_contact_grace"] == 0
        assert LEGACY_DEFAULTS["contact_counter_channel"] is False
        assert LEGACY_DEFAULTS["no_contact_fade_start"] == 1.0
        assert LEGACY_DEFAULTS["no_contact_fade_end"] == 1.0
        # a checkpoint config saved before the keys existed loads with them off
        saved = dataclasses.asdict(MegaMekConfig())
        for k in ("no_contact_grace", "contact_counter_channel", "no_contact_fade_start",
                  "no_contact_fade_end"):
            saved.pop(k)
        loaded = MegaMekConfig.from_saved(saved)
        assert (loaded.no_contact_grace, loaded.contact_counter_channel,
                loaded.no_contact_fade_start, loaded.no_contact_fade_end) == (0, False, 1.0, 1.0)

    @pytest.mark.parametrize("kw,match", [
        (dict(no_contact_grace=-1, no_contact_cost=0.1, contact_counter_channel=True), "no_contact_grace"),
        (dict(no_contact_grace=2), "no_contact_grace"),                              # no cost
        (dict(no_contact_grace=2, no_contact_cost=0.1), "contact_counter_channel"),  # not Markov
        (dict(contact_counter_channel=True, backend="java"), "sim"),
        (dict(no_contact_fade_start=0.2, no_contact_fade_end=0.6), "no_contact_cost"),
        (dict(no_contact_cost=0.1, no_contact_fade_start=0.6, no_contact_fade_end=0.6), "fade"),
        (dict(no_contact_cost=0.1, no_contact_fade_start=0.6, no_contact_fade_end=0.2), "fade"),
        (dict(no_contact_cost=0.1, no_contact_fade_start=-0.1, no_contact_fade_end=0.5), "fade"),
        (dict(no_contact_cost=0.1, no_contact_fade_start=0.2, no_contact_fade_end=1.2), "fade"),
        (dict(no_contact_cost=0.1, no_contact_fade_end=0.5), "fade"),                # end without start
        (dict(no_contact_cost=0.1, no_contact_anneal=True, no_contact_fade_start=0.2,
              no_contact_fade_end=0.6), "no_contact_anneal"),
    ])
    def test_validation(self, kw, match):
        with pytest.raises(ValueError, match=match):
            MegaMekConfig(**kw)

    def test_valid_combinations(self):
        MegaMekConfig(contact_counter_channel=True)                     # an input without the cost
        MegaMekConfig(no_contact_cost=0.1, no_contact_grace=2, contact_counter_channel=True)
        MegaMekConfig(no_contact_cost=0.1, no_contact_fade_start=0.0, no_contact_fade_end=1.0)
        MegaMekConfig(no_contact_cost=0.1, no_contact_fade_start=0.2, no_contact_fade_end=0.6,
                      no_contact_grace=2, contact_counter_channel=True)

    def test_yaml_roundtrip(self, tmp_path):
        cfg = MegaMekConfig(no_contact_cost=0.1, no_contact_grace=2, contact_counter_channel=True,
                            no_contact_fade_start=0.2, no_contact_fade_end=0.6)
        cfg.save(str(tmp_path / "c.yaml"))
        back = MegaMekConfig.load(str(tmp_path / "c.yaml"))
        assert (back.no_contact_grace, back.contact_counter_channel, back.no_contact_fade_start,
                back.no_contact_fade_end) == (2, True, 0.2, 0.6)


# ---------------------------------------------------------------- layout

class TestLayout:
    def test_channel_counts(self):
        assert board_channels_for_jump_mode("heuristic") == BOARD_CHANNELS
        assert board_channels_for_jump_mode("heuristic", contact_counter=True) == BOARD_CHANNELS + 1
        # after the known-reply block (kzero), which stays where it was
        n_k = board_channels_for_jump_mode("heuristic", False, True, True)
        assert board_channels_for_jump_mode("heuristic", False, True, True, contact_counter=True) == n_k + 1
        assert contact_channel_base("heuristic", False, True, True) == n_k
        assert pred_reply_channel_base("heuristic", False, True) == BOARD_CHANNELS + REACH_CHANNELS
        assert compute_obs_size_spatial(16, 17, enemy_reach=True, predicted_reply=True,
                                        contact_counter=True) == OBS_SIZE + (n_k + 1) * HW

    def test_agent_sized(self):
        from megamek_gym.agent import spatial_agent_kwargs
        base = dataclasses.asdict(MegaMekConfig(enemy_reach_channels=True, known_reply_channels=True))
        on = dict(base, contact_counter_channel=True)
        assert spatial_agent_kwargs(on)["cnn_channels"] == spatial_agent_kwargs(base)["cnn_channels"] + 1
        assert spatial_agent_kwargs({})["cnn_channels"] == BOARD_CHANNELS   # pre-key checkpoint

    def test_env_space_and_prefix(self):
        """The plane is the last one; everything before it is the observation without the key."""
        from megamek_gym.sim.env import MegaMekSimEnv
        base = MegaMekConfig(board=DESERT, rl_unit="Hunchback HBK-4G", opponent_unit="Hunchback HBK-4G",
                             randomize_start=True, enemy_reach_channels=True, known_reply_channels=True)
        on = dataclasses.replace(base, contact_counter_channel=True)
        e0, e1 = MegaMekSimEnv(config=base), MegaMekSimEnv(config=on)
        assert e1.observation_space.shape[0] == e0.observation_space.shape[0] + HW
        o0, _ = e0.reset(seed=5)
        o1, _ = e1.reset(seed=5)
        assert np.array_equal(o0, o1[:-HW])
        assert not o1[-HW:].any()            # no round played: counter 0


# ---------------------------------------------------------------- the term

def _view(contact, n=None, terminated=False, truncated=False):
    v = {"units": [{"id": 1, "owner": 0, "x": 1, "y": 1, "weapons": []},
                   {"id": 2, "owner": 1, "x": 1, "y": 9, "weapons": []}],
         "has_los_current": contact, "has_los_current_per_enemy": [contact],
         "terminated": terminated, "truncated": truncated}
    if n is not None:
        v["no_contact_rounds"] = n
    return v


class TestTerm:
    def test_grace_charges_from_round_k_plus_1(self):
        fn = NoContactCostReward(grace=2)
        fn.set_rl_owner(0)
        assert [fn.compute({}, _view(False, n), False) for n in (1, 2, 3, 4)] == [0.0, 0.0, -1.0, -1.0]
        assert fn.compute({}, _view(True, 0), False) == 0.0

    def test_grace_zero_is_constant_cost(self):
        fn = NoContactCostReward(grace=0)
        fn.set_rl_owner(0)
        # with or without a counter in the view: the B1 term
        assert fn.compute({}, _view(False), False) == -1.0
        assert fn.compute({}, _view(False, 1), False) == -1.0
        assert fn.compute({}, _view(True), False) == 0.0

    def test_game_ending_step_never_charged(self):
        fn = NoContactCostReward(grace=1)
        fn.set_rl_owner(0)
        assert fn.compute({}, _view(False, 9), True) == 0.0
        assert fn.compute({}, _view(False, 9, truncated=True), False) == 0.0

    def test_grace_needs_counter(self):
        fn = NoContactCostReward(grace=2)
        fn.set_rl_owner(0)
        with pytest.raises(KeyError, match="no_contact_rounds"):
            fn.compute({}, _view(False), False)

    def test_bad_grace(self):
        with pytest.raises(ValueError):
            NoContactCostReward(grace=-1)

    def test_round_in_contact_matches_term(self):
        fn = NoContactCostReward(definition="los")
        fn.set_rl_owner(0)
        for c in (True, False):
            assert round_in_contact(_view(c), 0, "los") is c
            assert fn.in_contact(_view(c)) is c


class TestFade:
    def test_schedule(self):
        f = no_contact_fade_scale
        assert f(0.0, 0.2, 0.6) == 1.0 and f(0.2, 0.2, 0.6) == 1.0
        assert f(0.4, 0.2, 0.6) == pytest.approx(0.5)
        assert f(0.6, 0.2, 0.6) == 0.0 and f(0.9, 0.2, 0.6) == 0.0
        assert f(0.5, 1.0, 1.0) == 1.0          # off

    def test_component_scale(self):
        """The composite's per-component scale multiplies only the named component's weight, on
        top of the shaping scale for an annealed component and alone for an exempt one."""
        comp = CompositeReward([(NoContactCostReward(), 0.2), (TimeCostReward(), 0.1),
                                (WinLossReward(), 1.0)])
        comp.set_rl_owner(0)
        view = _view(False)
        comp.compute({}, view, False)
        full = dict((n, w) for n, _, w in comp.last_details)
        comp.set_component_scale("NoContactCostReward", 0.25)
        comp.compute({}, view, False)
        part = dict((n, w) for n, _, w in comp.last_details)
        assert full["NoContactCostReward"] == pytest.approx(-0.2)
        assert part["NoContactCostReward"] == pytest.approx(-0.05)
        assert {k: v for k, v in part.items() if k != "NoContactCostReward"} == \
            {k: v for k, v in full.items() if k != "NoContactCostReward"}
        comp.set_shaping_scale(0.5)         # exempt (not annealed): the shaping scale does not reach it
        comp.compute({}, view, False)
        half = dict((n, w) for n, _, w in comp.last_details)
        assert half["NoContactCostReward"] == pytest.approx(-0.05)
        assert half["TimeCostReward"] == pytest.approx(-0.05)
        # the scale also reaches a component the shaping anneal decays (both multiply)
        comp.set_component_scale("TimeCostReward", 0.5)
        comp.compute({}, view, False)
        assert dict((n, w) for n, _, w in comp.last_details)["TimeCostReward"] == pytest.approx(-0.025)
        with pytest.raises(KeyError):
            comp.set_component_scale("NoSuchReward", 0.5)

    def test_default_scale_is_one(self):
        comp = CompositeReward([(WinLossReward(), 1.0)])
        assert comp.component_scale == {}


# ---------------------------------------------------------------- seeded games

def _contact(game, entry):
    """Independent: did the played round end in contact (A1, the standing LOS table on the
    round's end-of-round snapshot), never through ``has_los_current``."""
    snap = entry["phase_snapshots"]["post_heat"]
    rl = snap[0]
    return any(not o["destroyed"] and o["x"] >= 0
               and game.los_table.has_los(rl["x"], rl["y"], o["x"], o["y"]) for o in snap[1:])


def _play(cfg, seed, *, policy="random"):
    """One game; per step (charged term, recomputed term, plane value seen before the step,
    recomputed counter before the step, rl moved first)."""
    from megamek_gym.sim.env import MegaMekSimEnv
    env = MegaMekSimEnv(config=cfg)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    game = env._game
    n = 0
    rows = []
    while True:
        plane = obs[-HW:]
        assert np.all(plane == plane[0]), "counter plane not constant over the board"
        masks = env.action_masks()
        dests = np.flatnonzero(masks["dest_mask"])
        dest = rng.choice(dests) if policy == "random" else dests[0]
        fac = rng.choice(np.flatnonzero(masks["facing_mask"][dest]))
        played, first = game.round, game.rl_moves_first
        before = n
        obs, _, term, trunc, info = env.step(np.array([dest, fac]))
        got = dict((k, w) for k, _, w in env.reward_fn.last_details)["NoContactCostReward"]
        if term or trunc:
            rows.append((got, 0.0, float(plane[0]), before, first))
            break
        (entry,) = [e for e in game.round_log if e["round"] == played and e["rl_movement"] is not None]
        n = 0 if _contact(game, entry) else n + 1
        exp = -cfg.no_contact_cost if n > cfg.no_contact_grace else 0.0
        rows.append((got, exp, float(plane[0]), before, first))
    env.close()
    return rows, info


def _cfg(**kw):
    base = dict(board=DESERT, rl_unit="UrbanMech UM-R60", opponent_unit="UrbanMech UM-R60",
                randomize_start=True, max_game_rounds=20, reward_mode="expected",
                enemy_reach_channels=True, known_reply_channels=True,
                no_contact_cost=0.2, no_contact_grace=2, contact_counter_channel=True)
    base.update(kw)
    return MegaMekConfig(**base)


def test_seeded_games_match_recomputation():
    """UrbanMech Desert Mountain 2 mirrors (the hiding cell), random and stand-still policies:
    every step's weighted term = the recomputation (charged iff the spell has passed k rounds),
    every observation's plane = min(counter, cap) / cap of the rounds played so far, every game's
    last step uncharged; free spell rounds, charged rounds, counters past the cap and both move
    orders seen."""
    free = charged = past_cap = 0
    orders = {True: 0, False: 0}
    for policy, seeds in (("random", range(1, 9)), ("stay", range(1, 5))):
        for seed in seeds:
            rows, info = _play(_cfg(), seed, policy=policy)
            for got, exp, plane, before, first in rows:
                assert got == pytest.approx(exp), (policy, seed, rows)
                assert plane == pytest.approx(min(before, CONTACT_COUNTER_CAP) / CONTACT_COUNTER_CAP)
                charged += got != 0
                free += 1 <= before + 1 <= 2 and got == 0 and exp == 0
                past_cap += before > CONTACT_COUNTER_CAP
                orders[first] += 1
            assert rows[-1][0] == 0.0
            assert info["reward_components"]["NoContactCostReward"] == pytest.approx(sum(r[0] for r in rows))
    assert charged > 0 and free > 0 and past_cap > 0, (charged, free, past_cap)
    assert orders[True] > 0 and orders[False] > 0


class TestSeededErrorControls:
    def test_charging_from_round_k_is_caught(self, monkeypatch):
        orig = NoContactCostReward.compute

        def early(self, prev, curr, terminated, board=None):
            if self.grace and not (terminated or curr.get("truncated", False)):
                return -1.0 if curr["no_contact_rounds"] >= self.grace else 0.0
            return orig(self, prev, curr, terminated, board)
        monkeypatch.setattr(NoContactCostReward, "compute", early)
        diffs = sum(abs(g - e) > 1e-9 for s in range(1, 5) for g, e, *_ in _play(_cfg(), s, policy="stay")[0])
        assert diffs > 0

    def test_counter_without_reset_is_caught(self, monkeypatch):
        import megamek_gym.sim.env as env_mod
        monkeypatch.setattr(env_mod, "round_in_contact", lambda *a, **k: False)
        diffs = sum(abs(g - e) > 1e-9 for s in range(1, 9) for g, e, *_ in _play(_cfg(), s)[0])
        assert diffs > 0


def _rollout(cfg, seed):
    from megamek_gym.sim.env import MegaMekSimEnv
    env = MegaMekSimEnv(config=cfg)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    out = [obs]
    rs = []
    while True:
        m = env.action_masks()
        d = rng.choice(np.flatnonzero(m["dest_mask"]))
        f = rng.choice(np.flatnonzero(m["facing_mask"][d]))
        obs, r, t, tr, info = env.step(np.array([d, f]))
        out.append(obs)
        rs.append(r)
        if t or tr:
            break
    env.close()
    return out, rs, info


def test_off_values_change_nothing():
    """Every new key at its off value: the same observations and rewards per step as a config
    without them (the counter is not tracked, no plane, no component scale)."""
    base = MegaMekConfig(board=DESERT, rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D",
                         randomize_start=True, max_game_rounds=10, reward_mode="expected",
                         no_contact_cost=0.2)
    off = dataclasses.replace(base, no_contact_grace=0, contact_counter_channel=False,
                              no_contact_fade_start=1.0, no_contact_fade_end=1.0)
    for seed in (2, 3):
        a, ra, _ = _rollout(base, seed)
        b, rb, _ = _rollout(off, seed)
        assert ra == rb
        assert all(np.array_equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)


def test_counter_plane_leaves_play_and_constant_cost_unchanged():
    """The plane alone (grace 0): the same games and rewards as the constant cost without it; the
    observations differ only by the appended plane."""
    base = _cfg(no_contact_grace=0, contact_counter_channel=False)
    on = dataclasses.replace(base, contact_counter_channel=True)
    for seed in (1, 4):
        a, ra, _ = _rollout(base, seed)
        b, rb, _ = _rollout(on, seed)
        assert ra == rb and len(a) == len(b)
        assert all(np.array_equal(x, y[:-HW]) for x, y in zip(a, b))


# ---------------------------------------------------------------- trainer + eval

def test_train_and_eval(tmp_path):
    """A short real train_ppo.py run with grace, counter plane and fade on: the run completes, the
    saved config keeps the keys, TensorBoard has charts/no_contact_scale 1, 1, 0, 0 and the workers pay
    it: an episode's reward/NoContactCostReward is non-zero in some episode played wholly at scale 1
    and exactly 0 in every episode played wholly at scale 0 (with the trainer's set_no_contact_scale
    call removed those episodes pay -0.6 here: checked 2026-12-17); eval.py runs on its checkpoint."""
    cfg = {"backend": "sim", "megamek_dir": str(ROOT.parent / "megamek"),
           "rl_unit": "UrbanMech UM-R60", "opponent_unit": "UrbanMech UM-R60",
           "board": DESERT, "randomize_start": True, "enemy_reach_channels": True,
           "known_reply_channels": True, "reward_mode": "expected",
           "no_contact_cost": 0.2, "no_contact_grace": 2, "contact_counter_channel": True,
           "no_contact_fade_start": 0.25, "no_contact_fade_end": 0.5,
           "exp_name": "no-contact-grace-test", "cuda": False, "seed": 3, "hidden_size": 64,
           "num_envs": 2, "num_steps": 24, "num_minibatches": 2, "update_epochs": 1,
           "max_game_rounds": 6, "total_timesteps": 4 * 24 * 2, "save_interval": 100}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--config", "cfg.yaml"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (run,) = list((tmp_path / "runs").glob("no-contact-grace-test__*"))
    assert json.loads((run / "run.json").read_text())["status"] == "completed"
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert (saved["no_contact_grace"], saved["contact_counter_channel"], saved["no_contact_fade_start"],
            saved["no_contact_fade_end"]) == (2, True, 0.25, 0.5)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    (ev,) = list(run.rglob("events.out.tfevents.*"))
    acc = EventAccumulator(str(ev), size_guidance={"scalars": 0})
    acc.Reload()
    scale = [s.value for s in acc.Scalars("charts/no_contact_scale")]
    # 4 updates, progress 0, .25, .5, .75: 1, 1, 0, 0
    assert scale == pytest.approx([1.0, 1.0, 0.0, 0.0])
    # One entry per finished episode, logged in the same order at the step it ended; global_step is
    # ((update - 1) * num_steps + step + 1) * num_envs, so an episode of L decisions ending at g
    # began at g - (L - 1) * num_envs.
    paid = acc.Scalars("reward/NoContactCostReward")
    lengths = acc.Scalars("charts/episodic_length")
    assert len(paid) == len(lengths) and [p.step for p in paid] == [x.step for x in lengths]
    n, e = cfg["num_steps"], cfg["num_envs"]
    first_zero = (2 * n + 1) * e      # first decision of update 3 (scale 0)
    last_full = 2 * n * e             # last decision of update 2 (scale 1)
    full = [p.value for p, x in zip(paid, lengths) if p.step <= last_full]
    zero = [p.value for p, x in zip(paid, lengths) if p.step - (x.value - 1) * e >= first_zero]
    assert any(v < 0 for v in full), full
    assert zero and all(v == 0.0 for v in zero), zero
    ckpt = run / "checkpoints" / "latest.pt"
    proc = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt),
                           "--num-episodes", "2", "--deterministic", "--cuda", "false", "--seed", "1",
                           "--megamek-dir", cfg["megamek_dir"]],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (rec_path,) = list((run / "evals").glob("eval_*.json"))
    assert json.loads(rec_path.read_text())["summary"]["episodes"] == 2


# ---------------------------------------------------------------- the prepared queue (D-030)

def test_hiding_screen_queue_configs():
    """configs/queue_hiding_screen_1217.yaml: the files are what tools/analysis/hiding_screen_configs.py writes
    for the reply block named in the queue's header; every config loads without a warning and differs from
    its cell's sb1202 config only by exp_name, the screen length, the entropy anneal, the reply block and its
    arm's keys (written out here, not taken from the tool); 4 cells x 4 arms x 2 seeds once, longest cells
    first, evals chained on seeds 1, 2."""
    import re
    import warnings
    text = (ROOT / "configs" / "queue_hiding_screen_1217.yaml").read_text()
    reply = re.search(r"--reply (\w+)", text).group(1)
    assert reply in ("kzero", "reach")
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "analysis" / "hiding_screen_configs.py"),
                           "--check", "--reply", reply], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    recipe = {"ent_coef_end": 0.005, "total_timesteps": 1_000_000}
    reply_keys = {"kzero": {"known_reply_channels": True, "known_reply_fill": "zero"}, "reach": {}}[reply]
    arm_keys = {"ctl": {}, "nc": {"no_contact_cost": 0.1},
                "grace": {"no_contact_cost": 0.1, "no_contact_grace": 2, "contact_counter_channel": True},
                "fade": {"no_contact_cost": 0.1, "no_contact_fade_start": 0.2, "no_contact_fade_end": 0.5}}
    q = yaml.safe_load(text)
    seen = []
    for r in q["runs"]:
        path = ROOT / r["config"]
        assert path.parent.name == "hiding_screen_1217"
        stem = path.stem.replace("_s9402", "")
        cell, arm = stem.split("_")
        s9402 = path.stem.endswith("_s9402")
        base_path = ROOT / "configs" / "open_board_retrain_1202" / f"{cell}_desert{'_s9402' if s9402 else ''}.yaml"
        y = yaml.safe_load(path.read_text())
        base = yaml.safe_load(base_path.read_text())
        delta = {k: v for k, v in y.items() if base.get(k, "<absent>") != v}
        assert delta.pop("exp_name") == f"cnn-mir-{cell}-desert-{arm}-{reply}-hs1217"
        assert delta == {**recipe, **reply_keys, **arm_keys[arm]}, (path, delta)
        assert not set(base) - set(y)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = MegaMekConfig.load(path)
        assert cfg.board == DESERT and cfg.max_game_rounds == 40 and cfg.enemy_reach_channels
        assert cfg.gamma == 0.9 and cfg.ent_coef == 0.05 and cfg.time_cost == 0 and cfg.draw_penalty == 0.5
        assert cfg.shaping_anneal_start == 1.0 and not cfg.no_contact_anneal and cfg.no_contact_def == "los"
        assert cfg.seed == (9402 if s9402 else 9401)
        assert r["evals"]["seeds"] == [1, 2] and "after" not in r
        seen.append((cell, arm, s9402))
    assert len(seen) == len(set(seen)) == 32
    assert [c for c, _, _ in seen] == [c for c in ("locust", "treb", "hbk", "urbie") for _ in range(8)]


def test_hiding_next_queue_configs():
    """configs/queue_hiding_next_1217_{s3m,grace,fade,nc,nc_grace}.yaml (the files the D-030 rule can lead to, prepared
    before its results): the files are what tools/analysis/hiding_next_configs.py writes; every config is the
    screen's config of its cell and arm with only the length (3M), the training seed (9405 / 9406) and the run
    name changed, and loads without a warning; each file holds the runs its branch names (written out here),
    longest cells first, evals chained on seeds 1, 2, run names unique and none of the screen's."""
    import re
    import warnings
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "analysis" / "hiding_next_configs.py"), "--check"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    screen = yaml.safe_load((ROOT / "configs" / "queue_hiding_screen_1217.yaml").read_text())
    screen_names = {r["name"] for r in screen["runs"]}
    order = ("locust", "treb", "hbk", "urbie")
    want = {
        "s3m": {(c, a) for c in ("hbk", "urbie") for a in ("ctl", "nc", "grace", "fade")},
        "grace": {(c, a) for c in order for a in ("ctl", "grace")} | {("treb", "nc")},
        "fade": {(c, a) for c in order for a in ("ctl", "fade")} | {("treb", "nc")},
        "nc": {(c, a) for c in order for a in ("ctl", "nc")},
        "nc_grace": {(c, a) for c in order for a in ("ctl", "nc", "grace")},
    }
    names = set()
    for branch, pairs in want.items():
        text = (ROOT / "configs" / f"queue_hiding_next_1217_{branch}.yaml").read_text()
        assert re.search(r"Inbox name 99zg-hiding-", text)
        q = yaml.safe_load(text)
        seen = []
        for r in q["runs"]:
            path = ROOT / r["config"]
            assert path.parent.name == "hiding_next_1217"
            cell, arm, s = path.stem.split("_")
            seed = int(s[1:])
            y = yaml.safe_load(path.read_text())
            scr = yaml.safe_load((ROOT / "configs" / "hiding_screen_1217" / f"{cell}_{arm}.yaml").read_text())
            assert list(y) == list(scr)
            delta = {k: v for k, v in y.items() if scr[k] != v}
            assert delta == {"total_timesteps": 3_000_000, "seed": seed,
                             "exp_name": scr["exp_name"].replace("-hs1217", "-hs3m")}, (path, delta)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                cfg = MegaMekConfig.load(path)
            assert cfg.board == DESERT and cfg.total_timesteps == 3_000_000 and cfg.seed in (9405, 9406)
            assert r["evals"]["seeds"] == [1, 2] and "after" not in r
            assert r["name"] not in screen_names
            names.add((r["name"], r["config"]))
            seen.append((cell, arm, seed))
        assert len(seen) == len(set(seen)) == 2 * len(pairs)
        assert {(c, a) for c, a, _ in seen} == pairs
        cells = [c for c, _, _ in seen]
        assert cells == sorted(cells, key=order.index)
    assert len({n for n, _ in names}) == len(names) == 32  # one name per config across the files


def test_hiding_tiebreak_queue_configs():
    """configs/queue_hiding_tiebreak_1218.yaml (D-035, the nc / grace tie-break on UrbanMech Desert): the files are
    what tools/analysis/hiding_tiebreak_configs.py writes; every config is the D-030 3M config of its arm
    (configs/hiding_next_1217/urbie_<arm>_s9405.yaml) with only the seed and the run-name tag changed, and loads
    without a warning; ctl x 2, nc x 3, grace x 3 on seeds no earlier Desert run used, evals chained on seeds 1, 2,
    run names unique and none of the D-030 files'."""
    import warnings
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "analysis" / "hiding_tiebreak_configs.py"), "--check"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    taken = set()
    for f in (ROOT / "configs").glob("queue_hiding_*_1217*.yaml"):
        taken |= {r["name"] for r in yaml.safe_load(f.read_text())["runs"]}
    q = yaml.safe_load((ROOT / "configs" / "queue_hiding_tiebreak_1218.yaml").read_text())
    seen = []
    for r in q["runs"]:
        path = ROOT / r["config"]
        assert path.parent.name == "hiding_tiebreak_1218"
        cell, arm, s = path.stem.split("_")
        seed = int(s[1:])
        assert cell == "urbie" and seed in (9407, 9408, 9409)
        y = yaml.safe_load(path.read_text())
        ref = yaml.safe_load((ROOT / "configs" / "hiding_next_1217" / f"urbie_{arm}_s9405.yaml").read_text())
        assert list(y) == list(ref)
        delta = {k: v for k, v in y.items() if ref[k] != v}
        assert delta == {"seed": seed, "exp_name": ref["exp_name"].replace("-hs3m", "-tb1218")}, (path, delta)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = MegaMekConfig.load(path)
        assert cfg.board == DESERT and cfg.total_timesteps == 3_000_000 and cfg.rl_unit == "UrbanMech UM-R60"
        assert cfg.obs_divided_java  # the current default: this file is compared with its own control only
        assert r["evals"]["seeds"] == [1, 2] and "after" not in r
        assert r["name"] not in taken
        seen.append((arm, seed))
    assert len(seen) == len(set(seen)) == 8
    assert sorted(seen) == sorted([("ctl", 9407), ("ctl", 9408)] + [(a, s) for a in ("nc", "grace")
                                                                     for s in (9407, 9408, 9409)])
