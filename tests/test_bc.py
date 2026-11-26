"""Tests for behavior cloning from the search oracle: obs-carrying datasets,
replay verification, aggregation/splits/labels, the candidate-renormalised
loss, and the train_bc.py CLI.  Sim backend only, no JVM.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from megamek_gym import bc
from megamek_gym.agent import SpatialHierarchicalAgent, load_spatial_agent, select_action_greedy
from megamek_gym.config import MegaMekConfig
from megamek_gym.oracle import OracleConfig, derive_seed, run_oracle
from megamek_gym.sim.env import MegaMekSimEnv


@pytest.fixture(scope="module")
def sim_cfg():
    return MegaMekConfig(backend="sim", max_game_rounds=6, use_cnn=True)


@pytest.fixture(scope="module")
def random_agent(sim_cfg):
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(
        board_h=sim_cfg.resolved_board_height, board_w=sim_cfg.resolved_board_width)
    agent.eval()
    return agent


@pytest.fixture(scope="module")
def tmp_checkpoint(tmp_path_factory, sim_cfg, random_agent):
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": random_agent.state_dict(),
                "config": dataclasses.asdict(sim_cfg),
                "global_step": 0}, path)
    return path


TINY = dict(k=2, n_random=1, rollouts=1, max_rollout_rounds=1, facing_alts=False, rescore=False)


@pytest.fixture(scope="module")
def live_run(tmp_checkpoint, tmp_path_factory):
    """A two-game oracle run with --save-obs; returns the output dir."""
    import search_oracle
    out = tmp_path_factory.mktemp("live")
    rc = search_oracle.main([
        "--checkpoint", str(tmp_checkpoint), "--num-games", "2", "--k", "2",
        "--n-random", "1", "--rollouts", "1", "--max-rollout-rounds", "1",
        "--no-facing-alts", "--no-rescore", "--save-obs", "--out", str(out), "--seed", "5"])
    assert rc == 0
    return out / "oracle"


def _files(oracle_dir):
    files = sorted(oracle_dir.iterdir())
    by_suffix = {}
    for f in files:
        if f.name.endswith("_obs.npz"):
            by_suffix["npz"] = f
        elif f.name.endswith(".jsonl"):
            by_suffix["jsonl"] = f
        elif f.name.endswith(".json"):
            by_suffix["json"] = f
    return by_suffix


# ---------------------------------------------------------------------------
# Obs rows from the oracle (library + CLI)
# ---------------------------------------------------------------------------

class TestSaveObs:
    def test_rows_align_with_decisions(self, sim_cfg, tmp_checkpoint):
        cfg = OracleConfig(seed=3, save_obs=True, **TINY)
        _, games = run_oracle(sim_cfg, tmp_checkpoint, cfg, num_games=1, workers=1)
        g = games[0]
        assert len(g["obs_rows"]) == len(g["decisions"]) >= 1
        env = MegaMekSimEnv(config=sim_cfg)
        try:
            for row, d in zip(g["obs_rows"], g["decisions"]):
                assert row["obs"].dtype == np.float32
                assert row["obs"].shape == env.observation_space.shape
                assert row["dest_mask"].shape == (env.board_width * env.board_height,)
                assert row["facing_mask"].shape == (env.board_width * env.board_height, 6)
                assert "mode_mask" not in row
                for c in d["candidates"]:
                    assert row["dest_mask"][c["hex"]]
                    assert row["facing_mask"][c["hex"], c["facing"]]
        finally:
            env.close()

    def test_no_rows_without_flag(self, sim_cfg, tmp_checkpoint):
        cfg = OracleConfig(seed=3, **TINY)
        _, games = run_oracle(sim_cfg, tmp_checkpoint, cfg, num_games=1, workers=1)
        assert "obs_rows" not in games[0]

    def test_cli_writes_npz(self, live_run):
        files = _files(live_run)
        assert set(files) == {"json", "jsonl", "npz"}
        rec = json.loads(files["json"].read_text())
        assert all("obs_rows" not in g for g in rec["games"])
        lines = files["jsonl"].read_text().splitlines()
        ds = bc.load_obs_dataset(files["npz"])
        assert ds.n == len(lines) == rec["summary"]["decisions"]
        assert ds.meta[0]["producer"] == "live"
        assert ds.meta[0]["drive"] == "agent"
        assert ds.meta[0]["matchup"]["rl_unit"] == "Trebuchet TBT-5S"
        assert ds.n_games() == 2
        assert bc.obs_path_for(files["jsonl"]) == files["npz"] == bc.obs_path_for(files["json"])
        # Candidate arrays reproduce the jsonl
        for i, line in enumerate(lines):
            d = json.loads(line)
            assert ds.n_cands[i] == len(d["candidates"])
            for j, c in enumerate(d["candidates"]):
                assert ds.cand_hex[i, j] == c["hex"] and ds.cand_facing[i, j] == c["facing"]
                assert ds.cand_value[i, j] == pytest.approx(c["value"])
            assert ds.best_cand[i] == d["best_cand"] and ds.agent_cand[i] == 0
            assert ds.game[i] == d["game"] and ds.decision[i] == d["decision"]
            assert int(ds.game_seed[i]) == rec["games"][d["game"]]["seed"]

    def test_save_obs_requires_save(self, tmp_checkpoint):
        import search_oracle
        with pytest.raises(SystemExit):
            search_oracle.parse_args(["--checkpoint", str(tmp_checkpoint), "--save-obs", "--no-save"])


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

class TestReplay:
    def test_replay_equals_live(self, live_run, tmp_path):
        import oracle_replay
        files = _files(live_run)
        live = bc.load_obs_dataset(files["npz"])
        # Refuses to overwrite without --force
        assert oracle_replay.main([str(files["json"])]) == 1
        assert oracle_replay.main([str(files["json"]), "--force"]) == 0
        replayed = bc.load_obs_dataset(files["npz"])
        assert replayed.meta[0]["producer"] == "replay"
        assert "replay_git" in replayed.meta[0]
        for key in ("obs", "dest_mask", "facing_mask", "cand_hex", "cand_facing", "cand_value",
                    "best_cand", "game", "decision", "game_seed", "outcome"):
            a, b = getattr(live, key), getattr(replayed, key)
            # cand_value pads decisions with fewer candidates with NaN (bc.py)
            nan_ok = np.issubdtype(np.asarray(a).dtype, np.floating)
            assert np.array_equal(a, b, equal_nan=nan_ok), key

    def test_replay_pool_matches_serial(self, live_run, sim_cfg):
        files = _files(live_run)
        _, _, serial = bc.replay_record(files["json"], sim_cfg, workers=1)
        _, _, pooled = bc.replay_record(files["json"], sim_cfg, workers=2)
        assert len(serial) == len(pooled)
        for a, b in zip(serial, pooled):
            assert np.array_equal(a["obs"], b["obs"])

    @pytest.mark.parametrize("field", ["state.rl_x", "n_legal_moves", "round", "outcome"])
    def test_replay_detects_mismatch(self, live_run, sim_cfg, tmp_path, field):
        files = _files(live_run)
        record = json.loads(files["json"].read_text())
        lines = [json.loads(l) for l in files["jsonl"].read_text().splitlines()]
        if field == "state.rl_x":
            lines[0]["state"]["rl_x"] += 1
        elif field == "outcome":
            g = record["games"][0]
            g["outcome"] = "LOSS" if g["outcome"] != "LOSS" else "WIN"
        else:
            lines[0][field] += 1
        json_path = tmp_path / "oracle_x.json"
        json_path.write_text(json.dumps(record))
        (tmp_path / "oracle_x_decisions.jsonl").write_text(
            "\n".join(json.dumps(l) for l in lines) + "\n")
        with pytest.raises(bc.ReplayMismatch) as ei:
            bc.replay_record(json_path, sim_cfg, workers=1)
        assert ei.value.game == 0
        assert (field.split(".")[0] if field != "outcome" else "outcome") in str(ei.value)
        import oracle_replay
        assert oracle_replay.main([str(json_path), "--checkpoint", record["checkpoint"]["path"]]) == 1
        assert not bc.obs_path_for(json_path).exists()


# ---------------------------------------------------------------------------
# Dataset aggregation, splits, labels
# ---------------------------------------------------------------------------

def _synthetic(tmp_path, name, n_games, decisions_per_game, cmax, n_hexes=12, seed_offset=0,
               obs_size=20):
    """Write a small synthetic _obs.npz with hand-built candidates."""
    rng = np.random.default_rng(seed_offset)
    decisions, games, rows = [], [], []
    for g in range(n_games):
        games.append({"game": g, "seed": 1000 + seed_offset + g, "outcome": "WIN", "rounds": 3})
        for k in range(decisions_per_game):
            n_c = int(rng.integers(2, cmax + 1))
            hexes = rng.choice(n_hexes, size=n_c, replace=False)
            cands = []
            for j, h in enumerate(hexes):
                cands.append({"hex": int(h), "x": int(h) % 4, "y": int(h) // 4, "mode": None,
                              "facing": int(rng.integers(0, 6)), "target": None, "move_idx": j,
                              "source": "agent" if j == 0 else "topk", "rank": j,
                              "dest_logit": 0.0, "wins": int(rng.integers(0, 5)), "draws": 0,
                              "losses": 0, "capped": 0, "n": 4, "value": 0.0, "rescored": None,
                              "situation": {}})
                cands[-1]["value"] = cands[-1]["wins"] / 4
            best = max(range(n_c), key=lambda i: (cands[i]["value"], -i))
            decisions.append({"game": g, "decision": k, "round": k + 1, "rl_moves_first": True,
                              "n_legal_moves": 30, "n_legal_hexes": n_hexes, "state": {},
                              "candidates": cands, "agent_cand": 0, "best_cand": best,
                              "played_cand": 0})
            dest = np.zeros(n_hexes, dtype=bool)
            dest[hexes] = True
            dest[rng.choice(n_hexes, size=2)] = True
            facing = np.zeros((n_hexes, 6), dtype=bool)
            facing[:, :] = True
            rows.append({"obs": rng.standard_normal(obs_size).astype(np.float32),
                         "dest_mask": dest, "facing_mask": facing})
    meta = {"producer": "test", "jump_mode": "heuristic", "firing_mode": "heuristic"}
    return bc.write_obs_dataset(tmp_path / f"{name}_obs.npz", rows, decisions, games, meta)


class TestDataset:
    def test_aggregate_pads_and_tracks_source(self, tmp_path):
        a = _synthetic(tmp_path, "a", n_games=3, decisions_per_game=2, cmax=3)
        b = _synthetic(tmp_path, "b", n_games=2, decisions_per_game=2, cmax=5, seed_offset=10)
        ds = bc.load_datasets([str(tmp_path / "*_obs.npz")])
        assert ds.n == 10 and ds.cmax == 5 and len(ds.meta) == 2
        assert ds.source_idx.tolist() == [0] * 6 + [1] * 4
        assert (ds.cand_hex[:6, 3:] == -1).all() and np.isnan(ds.cand_value[:6, 3:]).all()
        assert ds.n_games() == 5
        assert bc.expand_paths([str(a), str(b), str(a)]) == [a, b]
        with pytest.raises(FileNotFoundError):
            bc.load_datasets([str(tmp_path / "nope_*.npz")])

    def test_pre_decision_time_datasets_refused(self, tmp_path, monkeypatch):
        """Datasets written before f6983d3 (schema 1) observed the enemy before its
        move in moves-second rounds; train_bc must not mix them in."""
        monkeypatch.setattr(bc, "SCHEMA_VERSION", 1)
        path = _synthetic(tmp_path, "old", 1, 1, 3)
        monkeypatch.undo()
        assert bc.SCHEMA_VERSION == 2
        with pytest.raises(ValueError, match="f6983d3"):
            bc.load_obs_dataset(path)

    def test_incompatible_datasets_rejected(self, tmp_path):
        _synthetic(tmp_path, "a", 1, 1, 3)
        _synthetic(tmp_path, "b", 1, 1, 3, obs_size=21)
        with pytest.raises(ValueError, match="incompatible"):
            bc.load_datasets([str(tmp_path / "*_obs.npz")])

    def test_holdout_by_game(self, tmp_path):
        _synthetic(tmp_path, "big", n_games=400, decisions_per_game=3, cmax=3)
        ds = bc.load_datasets([str(tmp_path / "big_obs.npz")])
        held = ds.holdout_mask(0.2, split_seed=0)
        # Whole games on one side
        for s in np.unique(ds.game_seed):
            vals = np.unique(held[ds.game_seed == s])
            assert vals.size == 1
        frac = np.unique(ds.game_seed[held]).size / ds.n_games()
        assert 0.14 < frac < 0.26
        assert np.array_equal(held, ds.holdout_mask(0.2, split_seed=0))
        assert not np.array_equal(held, ds.holdout_mask(0.2, split_seed=1))
        assert not ds.holdout_mask(0.0).any()
        # Subsampling is deterministic and game-granular
        sub = ds.subsample_games(~held, 50, seed=3)
        assert np.unique(ds.game_seed[sub]).size == 50 and (sub & held).sum() == 0
        assert np.array_equal(sub, ds.subsample_games(~held, 50, seed=3))
        assert np.array_equal(~held, ds.subsample_games(~held, None))

    def test_same_game_seed_across_files_same_side(self, tmp_path):
        _synthetic(tmp_path, "a", n_games=50, decisions_per_game=1, cmax=3, seed_offset=0)
        _synthetic(tmp_path, "b", n_games=50, decisions_per_game=1, cmax=3, seed_offset=0)
        ds = bc.load_datasets([str(tmp_path / "*_obs.npz")])
        assert ds.n_games() == 50  # seeds coincide
        held = ds.holdout_mask(0.3)
        assert np.array_equal(held[:50], held[50:])

    def test_labels_and_hex_views(self, tmp_path):
        ds = bc.load_obs_dataset(_synthetic(tmp_path, "a", 2, 2, 4))
        # Hand-build a mixed != best_cand case: rescore the best down, runner-up stays optimistic
        ds.cand_value[0, :3] = [0.5, 0.75, 0.75]
        ds.cand_final_value[0, :3] = [0.5, 0.5, 0.75]  # best (idx 1) rescored to 0.5
        ds.n_cands[0] = 3
        ds.best_cand[0] = 1  # ties at 0.75 → earlier index
        ds.cand_hex[0, :3] = [3, 7, 9]
        ds.cand_hex[0, 3:] = -1
        ds.cand_value[0, 3:] = np.nan
        ds.cand_final_value[0, 3:] = np.nan
        idx, hexes = ds.labels("best_cand")
        assert idx[0] == 1 and hexes[0] == 7
        idx_m, hexes_m = ds.labels("mixed")
        assert idx_m[0] == 2 and hexes_m[0] == 9
        with pytest.raises(ValueError):
            ds.labels("nope")
        # Confirmed rule: row 0's best (0.5 rescored) does not beat the agent (0.5) → agent's hex
        ds.cand_rescored[0, :3] = True
        rr = ds.rescored_regret()
        assert rr[0] == pytest.approx(0.0)
        idx_c, hexes_c = ds.labels("confirmed", 0.1)
        assert idx_c[0] == 0 and hexes_c[0] == 3 and not ds.confirmed_mask(0.1)[0]
        # Rescore the best up: confirmed at 0.1, not at 0.3
        ds.cand_final_value[0, 1] = 0.75
        assert ds.rescored_regret()[0] == pytest.approx(0.25)
        assert ds.confirmed_mask(0.1)[0] and not ds.confirmed_mask(0.3)[0]
        assert ds.labels("confirmed", 0.1)[0][0] == 1 and ds.labels("confirmed", 0.3)[0][0] == 0
        # Without rescored values a row is never confirmed (regret NaN), even with a big initial gap
        ds.cand_rescored[0, 1] = False
        assert np.isnan(ds.rescored_regret()[0]) and not ds.confirmed_mask(0.0)[0]
        assert ds.labels("confirmed", 0.0)[0][0] == 0
        # Rows where best == agent have zero regret and label the agent under every rule
        same = ds.best_cand == ds.agent_cand
        if same.any():
            assert (ds.rescored_regret()[same] == 0).all()
            assert (ds.labels("confirmed", 0.0)[0][same] == ds.agent_cand[same]).all()
        m = ds.cand_hex_mask()
        assert m.shape == (ds.n, ds.n_hexes)
        assert m[0, [3, 7, 9]].all() and m[0].sum() == 3
        hv = ds.hex_value()
        assert hv[0, 7] == 0.75 and hv[0, 3] == 0.5 and np.isnan(hv[0, 0])
        assert ds.best_value()[0] == 0.75 and ds.agent_hex()[0] == 3
        sub = ds.subset(np.array([True] + [False] * (ds.n - 1)))
        assert sub.n == 1 and sub.cand_hex[0, 1] == 7 and len(sub.meta) == 1


# ---------------------------------------------------------------------------
# Loss and metrics
# ---------------------------------------------------------------------------

class TestLoss:
    def test_candidate_ce_hand_computed(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 0.5]], requires_grad=True)
        cand = torch.tensor([[True, False, True, False]])  # hexes 0 and 2 scored
        target = torch.tensor([0])
        loss = bc.candidate_ce(logits, cand, target)
        expected = -math.log(math.exp(1.0) / (math.exp(1.0) + math.exp(3.0)))
        assert loss.item() == pytest.approx(expected, rel=1e-6)
        loss.sum().backward()
        g = logits.grad[0]
        assert g[1].item() == 0.0 and g[3].item() == 0.0  # unlabelled hexes: zero gradient
        assert g[0].item() == pytest.approx(math.exp(1.0) / (math.exp(1.0) + math.exp(3.0)) - 1, rel=1e-5)
        assert g[2].item() == pytest.approx(math.exp(3.0) / (math.exp(1.0) + math.exp(3.0)), rel=1e-5)
        probs = bc.masked_log_softmax(logits.detach(), cand).exp()[0]
        assert probs[1].item() == 0.0 and probs[3].item() == 0.0
        # Legal-mask variant equals plain masked cross-entropy
        legal = torch.tensor([[True, True, True, False]])
        plain = torch.nn.functional.cross_entropy(logits.detach().masked_fill(~legal, -1e8), target)
        assert bc.candidate_ce(logits.detach(), legal, target).item() == pytest.approx(plain.item(), rel=1e-6)
        with pytest.raises(ValueError):
            bc.candidate_ce(logits.detach(), torch.zeros(1, 4, dtype=torch.bool), target)

    def test_bc_metrics(self):
        logits = torch.tensor([[0.0, 5.0, 1.0, 9.0],   # legal argmax = 3 (unlabelled), cand argmax = 1
                               [4.0, 1.0, 0.0, 0.0]])  # argmax = 0 everywhere
        dest = torch.tensor([[True, True, True, True], [True, True, False, False]])
        cand = torch.tensor([[True, True, False, False], [True, True, False, False]])
        target = torch.tensor([1, 0])
        agent_hex = torch.tensor([0, 0])
        hv = torch.tensor([[0.5, 0.75, float("nan"), float("nan")],
                           [0.25, 0.5, float("nan"), float("nan")]])
        best = torch.tensor([0.75, 0.5])
        m = bc.bc_metrics(logits, dest, cand, target, agent_hex, hv, best)
        assert m["top1_cand"] == 1.0
        assert m["top1_legal"] == 0.5
        assert m["agree_agent"] == 0.5
        assert m["noncand_frac"] == 0.5
        assert m["regret_proxy"] == pytest.approx(0.25)  # row 2 only: 0.5 - 0.25

    def test_select_trainable(self, random_agent):
        import copy
        agent = copy.deepcopy(random_agent)
        params = bc.select_trainable(agent, "head", train_facing=False)
        assert len(params) == 2 and sum(p.numel() for p in params) == 33
        assert not any(p.requires_grad for p in agent.spatial_encoder.parameters())
        assert not any(p.requires_grad for p in agent.critic.parameters())
        params = bc.select_trainable(agent, "dest", train_facing=True)
        names = {n for n, p in agent.named_parameters() if p.requires_grad}
        assert all(n.startswith(("spatial_encoder", "dest_head", "facing_head")) for n in names)
        assert any(n.startswith("facing_head") for n in names)
        assert not any(p.requires_grad for p in agent.critic.parameters())
        with pytest.raises(ValueError):
            bc.select_trainable(agent, "all", False)

    def test_fit_reduces_loss_and_leaves_frozen_params(self, random_agent, sim_cfg):
        import copy
        agent = copy.deepcopy(random_agent)
        n, n_hexes = 64, agent.n_hexes
        torch.manual_seed(1)
        obs = torch.randn(n, 187 + agent.board_channel_size)
        # Learnable rule: the target is the candidate hex with the largest value of channel 0
        board = obs[:, 187:].view(n, agent.cnn_channels, agent.board_h, agent.board_w)
        ch0 = board[:, 0].reshape(n, n_hexes)
        cand = torch.zeros(n, n_hexes, dtype=torch.bool)
        target = torch.zeros(n, dtype=torch.long)
        for i in range(n):
            hexes = torch.randperm(n_hexes)[:6]
            cand[i, hexes] = True
            target[i] = hexes[ch0[i, hexes].argmax()]
        params = bc.select_trainable(agent, "dest", train_facing=False)
        frozen_before = {n_: p.detach().clone() for n_, p in agent.named_parameters() if not p.requires_grad}
        opt = torch.optim.Adam(params, lr=1e-2)

        def ce_and_top1():
            logits, _, _ = bc.dest_logits(agent, obs)
            loss = bc.candidate_ce(logits, cand, target).mean()
            top1 = (logits.masked_fill(~cand, -1e8).argmax(-1) == target).float().mean()
            return loss, top1

        loss0, top0 = ce_and_top1()
        for _ in range(30):
            loss, _ = ce_and_top1()
            opt.zero_grad()
            loss.backward()
            opt.step()
        loss1, top1 = ce_and_top1()
        assert loss1.item() < loss0.item() * 0.7
        assert top1.item() > top0.item()
        for n_, p in agent.named_parameters():
            if n_ in frozen_before:
                assert torch.equal(p.detach(), frozen_before[n_]), n_

    def test_facing_ce_shapes(self, random_agent, sim_cfg):
        n = 4
        obs = torch.randn(n, 187 + random_agent.board_channel_size)
        logits, feats, base = bc.dest_logits(random_agent, obs)
        target_hex = torch.tensor([0, 5, 10, 271])
        fm = torch.ones(n, random_agent.n_hexes, 6, dtype=torch.bool)
        fm[0, 0, :3] = False
        loss = bc.facing_ce(random_agent, feats, base, target_hex, fm, torch.tensor([4, 0, 1, 5]))
        assert loss.shape == (n,) and torch.isfinite(loss).all()
        fm[1, 5, :] = False  # no legal facing at the target hex: refuse rather than mask everything
        with pytest.raises(ValueError):
            bc.facing_ce(random_agent, feats, base, target_hex, fm, torch.tensor([4, 0, 1, 5]))


# ---------------------------------------------------------------------------
# train_bc.py CLI
# ---------------------------------------------------------------------------

class TestTrainBC:
    def test_cli_smoke_finetune(self, live_run, tmp_checkpoint, tmp_path, sim_cfg):
        import search_oracle
        import train_bc
        npz = _files(live_run)["npz"]
        rc = train_bc.main([
            "--checkpoint", str(tmp_checkpoint), "--data", str(npz), "--epochs", "2",
            "--device", "cpu", "--holdout-frac", "0.5", "--batch-size", "4",
            "--out", str(tmp_path), "--exp-name", "bc-test", "--label", "smoke"])
        assert rc == 0
        run_dirs = list(tmp_path.glob("bc-test__1__*"))
        assert len(run_dirs) == 1
        run_dir = run_dirs[0]
        ckpt = run_dir / "checkpoints" / "latest.pt"
        assert ckpt.exists() and (run_dir / "config.yaml").exists()
        record = json.loads((run_dir / "run.json").read_text())
        assert record["status"] == "completed"
        assert record["exp_name"] == "bc-test"
        for key in ("bc_val_ce", "bc_val_top1_cand", "bc_val_top1_legal", "bc_best_epoch",
                    "bc_n_train", "bc_n_val"):
            assert key in record["metrics"]
        assert record["metrics"]["bc_n_train"] + record["metrics"]["bc_n_val"] == bc.load_obs_dataset(npz).n

        # Loads through the standard loader (weights_only default) and plays legally
        agent, saved, _ = load_spatial_agent(ckpt, device=torch.device("cpu"))
        assert saved["bc"]["init"] == "checkpoint" and saved["bc"]["train_facing"] is False
        assert saved["bc"]["label"] == "smoke" and saved["run_name"] == run_dir.name
        assert saved["config"]["exp_name"] == "bc-test"
        # Fine-tune at epoch 0 agrees with the source agent on every training row
        assert saved["bc"]["epoch0_val"]["agree_agent"] == pytest.approx(1.0)
        # Frozen heads unchanged from the source
        src = torch.load(tmp_checkpoint, map_location="cpu")["model"]
        for k, v in saved["model"].items():
            if k.startswith(("facing_head", "critic")):
                assert torch.equal(v, src[k]), k
        env = MegaMekSimEnv(config=sim_cfg)
        try:
            obs, info = env.reset(seed=1)
            a = select_action_greedy(agent, obs, info["action_mask"], torch.device("cpu"))
            assert info["action_mask"]["dest_mask"][a[0]]
        finally:
            env.close()
        # The oracle accepts the BC checkpoint (expert-iteration loop)
        rc = search_oracle.main([
            "--checkpoint", str(ckpt), "--num-games", "1", "--k", "1", "--n-random", "0",
            "--rollouts", "1", "--max-rollout-rounds", "1", "--no-facing-alts", "--no-rescore",
            "--no-save"])
        assert rc == 0

    def test_cli_fresh_trains_facing(self, live_run, tmp_checkpoint, tmp_path):
        import train_bc
        npz = _files(live_run)["npz"]
        rc = train_bc.main([
            "--checkpoint", str(tmp_checkpoint), "--data", str(npz), "--epochs", "1",
            "--init", "fresh", "--device", "cpu", "--holdout-frac", "0.0", "--batch-size", "8",
            "--out", str(tmp_path), "--exp-name", "bc-fresh", "--seed", "2"])
        assert rc == 0
        ckpt = next(tmp_path.glob("bc-fresh__2__*/checkpoints/latest.pt"))
        saved = torch.load(ckpt, map_location="cpu")
        assert saved["bc"]["train_facing"] is True and saved["global_step"] == 0
        src = torch.load(tmp_checkpoint, map_location="cpu")["model"]
        assert not torch.equal(saved["model"]["facing_head.0.weight"], src["facing_head.0.weight"])
        assert not torch.equal(saved["model"]["dest_head.weight"], src["dest_head.weight"])
        assert saved["bc"]["n_val"] == 0

    def test_cli_head_only_and_mixed_labels(self, live_run, tmp_checkpoint, tmp_path):
        import train_bc
        npz = _files(live_run)["npz"]
        rc = train_bc.main([
            "--checkpoint", str(tmp_checkpoint), "--data", str(npz), "--epochs", "1",
            "--train", "head", "--label-rule", "mixed", "--loss-mask", "legal",
            "--device", "cpu", "--holdout-frac", "0.5", "--out", str(tmp_path),
            "--exp-name", "bc-head", "--max-train-games", "1"])
        assert rc == 0
        ckpt = next(tmp_path.glob("bc-head__1__*/checkpoints/latest.pt"))
        saved = torch.load(ckpt, map_location="cpu")
        src = torch.load(tmp_checkpoint, map_location="cpu")["model"]
        assert saved["bc"]["train_games"] == 1
        assert saved["bc"]["label_rule"] == "mixed" and saved["bc"]["loss_mask"] == "legal"
        for k, v in saved["model"].items():
            if k.startswith("spatial_encoder"):
                assert torch.equal(v, src[k]), k

    def test_cli_confirmed_labels(self, live_run, tmp_checkpoint, tmp_path):
        import train_bc
        npz = _files(live_run)["npz"]
        ds = bc.load_obs_dataset(npz)
        rc = train_bc.main([
            "--checkpoint", str(tmp_checkpoint), "--data", str(npz), "--epochs", "1",
            "--label-rule", "confirmed", "--label-threshold", "0.2", "--device", "cpu",
            "--holdout-frac", "0.0", "--out", str(tmp_path), "--exp-name", "bc-conf"])
        assert rc == 0
        ckpt = next(tmp_path.glob("bc-conf__1__*/checkpoints/latest.pt"))
        saved = torch.load(ckpt, map_location="cpu")
        assert saved["bc"]["label_rule"] == "confirmed" and saved["bc"]["label_threshold"] == 0.2
        audit = saved["bc"]["label_audit"]
        assert audit["threshold"] == 0.2 and audit["confirmed_val"] == 0 and audit["override_val"] == 0
        assert audit["confirmed_train"] == int(ds.confirmed_mask(0.2).sum())
        assert audit["override_train"] == audit["confirmed_train"]  # confirmed rule overrides only when confirmed
        assert audit["confirmed_train"] <= int((ds.best_cand != ds.agent_cand).sum())
