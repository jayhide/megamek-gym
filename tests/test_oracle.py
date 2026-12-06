"""Tests for the search oracle: Game.clone, greedy/top-k agent helpers,
side-effect-free env encoding, rollouts, and the end-to-end diagnostic.

All tests run on the sim backend without a JVM.
"""

from __future__ import annotations

import dataclasses
import json
import random

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, select_action_greedy
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import board_channels_for_jump_mode
from megamek_gym.oracle import (
    Candidate, OracleConfig, OracleWorker, derive_seed, range_band, run_oracle, summarize,
)
from megamek_gym.sim.env import EncodedState, MegaMekSimEnv, decode_spatial_action


@pytest.fixture(scope="module")
def sim_cfg():
    return MegaMekConfig(backend="sim", max_game_rounds=6)


@pytest.fixture(scope="module")
def env(sim_cfg):
    e = MegaMekSimEnv(config=sim_cfg)
    yield e
    e.close()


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


def _unit_states(game):
    return [game.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in game.opp_units]


def _step_random(game, rng):
    """Step a game with a uniformly random legal move."""
    n = len(game._cached_rl_moves)
    return game.step(rng.randrange(n) if n else 0)


# ---------------------------------------------------------------------------
# Game.clone
# ---------------------------------------------------------------------------

class TestGameClone:
    def test_clone_isolation(self, env):
        env.reset(seed=11)
        game = env._game
        before_units = _unit_states(game)
        before_terr = [col[:] for col in game.board._terr]
        before_elev = [col[:] for col in game.board._elev]
        before_round = game.round
        before_rng = game.rng.getstate()
        before_log_len = len(game.round_log)
        before_moves = game._cached_rl_moves

        clone = game.clone(seed=5)
        assert clone._cached_rl_moves is not game._cached_rl_moves
        assert clone._cached_rl_moves == game._cached_rl_moves

        rng = random.Random(0)
        for _ in range(3):
            obs = _step_random(clone, rng)
            if obs.get("terminated") or obs.get("truncated"):
                break

        assert clone.round > before_round or clone.terminated
        assert _unit_states(game) == before_units
        assert game.board._terr == before_terr
        assert game.board._elev == before_elev
        assert game.round == before_round
        assert game.rng.getstate() == before_rng
        assert len(game.round_log) == before_log_len
        assert game._cached_rl_moves is before_moves

    def test_clone_shares_immutables(self, env):
        env.reset(seed=12)
        game = env._game
        clone = game.clone(seed=1)
        assert clone.los_table is game.los_table
        assert clone.rl_unit.template is game.rl_unit.template
        assert all(c.template is o.template for c, o in zip(clone.opp_units, game.opp_units))
        assert clone._pristine_board is game._pristine_board
        assert clone.board is not game.board
        assert clone.board.neighbor_table is game.board.neighbor_table
        assert clone.board_hexes is game.board_hexes
        assert clone.rl_unit is not game.rl_unit
        assert clone.rng is not game.rng

    def test_pristine_los_table_shared_across_games(self, sim_cfg, env):
        env.reset(seed=15)
        other = MegaMekSimEnv(config=sim_cfg)
        try:
            other.reset(seed=16)
            assert other._game.los_table is env._game.los_table
        finally:
            other.close()

    def test_clone_preserves_terrain_generation(self, env):
        env.reset(seed=13)
        game = env._game
        table = game.los_table  # ensure built
        game.board._terrain_generation = 3
        table._terrain_generation = 3
        try:
            clone = game.clone(seed=1)
            assert clone.board._terrain_generation == 3
            assert clone.los_table is table
        finally:
            game.board._terrain_generation = 0
            table._terrain_generation = 0

    def test_clone_rng_reproducible(self, env):
        env.reset(seed=14)
        game = env._game
        a = game.clone(seed=99)
        b = game.clone(seed=99)
        rng_a, rng_b = random.Random(3), random.Random(3)
        for _ in range(6):
            oa = _step_random(a, rng_a)
            ob = _step_random(b, rng_b)
            assert _unit_states(a) == _unit_states(b)
            if oa.get("terminated") or oa.get("truncated"):
                break
        assert a.game_outcome == b.game_outcome
        assert a.rng.getstate() == b.rng.getstate()
        # A different seed diverges in RNG state even if the board does not
        c = game.clone(seed=100)
        assert c.rng.getstate() != a.rng.getstate()


# ---------------------------------------------------------------------------
# Greedy / top-k helpers
# ---------------------------------------------------------------------------

def _legacy_greedy(agent, obs_t, dm_t, fm_t, tm_t=None):
    """Verbatim copy of the pre-refactor eval.py greedy path (batch 1, no mode head)."""
    base, board = agent._split_obs(obs_t)
    hex_features = agent.spatial_encoder(board)
    dest_logits = agent.dest_head(hex_features).view(-1, agent.n_hexes)
    dest_logits = dest_logits.masked_fill(~dm_t, -1e8)
    dest = dest_logits.argmax(dim=1)
    hex_y = dest // agent.board_w
    hex_x = dest % agent.board_w
    selected_hex_feats = hex_features[0, :, hex_y, hex_x].view(1, -1)
    facing_input = torch.cat([selected_hex_feats, base], dim=-1)
    facing_logits = agent.facing_head(facing_input)
    batch_fm = fm_t[torch.arange(1), dest]
    facing_logits = facing_logits.masked_fill(~batch_fm, -1e8)
    facing = facing_logits.argmax(dim=1)
    result = [dest.item(), facing.item()]
    if agent.agent_firing and tm_t is not None:
        facing_onehot = torch.nn.functional.one_hot(facing, num_classes=6).float()
        target_input = torch.cat([selected_hex_feats, base, facing_onehot], dim=-1)
        target_logits = agent.target_head(target_input)
        batch_tm = tm_t[torch.arange(1), dest]
        target_logits = target_logits.masked_fill(~batch_tm, -1e8)
        result.append(target_logits.argmax(dim=1).item())
    return np.array(result)


def _tensors(obs, masks):
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    dm = torch.tensor(masks["dest_mask"]).unsqueeze(0)
    fm = torch.tensor(masks["facing_mask"]).unsqueeze(0)
    mm = torch.tensor(masks["mode_mask"]).unsqueeze(0) if "mode_mask" in masks else None
    return obs_t, dm, fm, mm


class TestGreedyHelpers:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_greedy_matches_legacy(self, env, random_agent, seed):
        obs, info = env.reset(seed=seed)
        obs_t, dm, fm, _ = _tensors(obs, info["action_mask"])
        with torch.no_grad():
            legacy = _legacy_greedy(random_agent, obs_t, dm, fm)
            new = random_agent.greedy_action(obs_t, dm, fm)[0].numpy()
        assert np.array_equal(legacy, new)
        wrapped = select_action_greedy(random_agent, obs, info["action_mask"], torch.device("cpu"))
        assert np.array_equal(legacy, wrapped)

    def test_top_k_properties(self, env, random_agent):
        obs, info = env.reset(seed=4)
        masks = info["action_mask"]
        obs_t, dm, fm, _ = _tensors(obs, masks)
        n_legal = int(masks["dest_mask"].sum())
        k = n_legal + 3
        actions, logits, valid = random_agent.top_k_actions(obs_t, dm, fm, k)
        assert actions.shape == (1, k, 2)
        assert valid[0, :n_legal].all() and not valid[0, n_legal:].any()
        hexes = actions[0, :n_legal, 0].tolist()
        assert len(set(hexes)) == n_legal
        for h, f in actions[0, :n_legal].tolist():
            assert masks["dest_mask"][h]
            assert masks["facing_mask"][h, f]
        assert torch.all(logits[0, :-1] >= logits[0, 1:])
        greedy = random_agent.greedy_action(obs_t, dm, fm)[0]
        assert torch.equal(greedy, actions[0, 0])

    def test_batched_equals_single(self, env, random_agent):
        obs_a, info_a = env.reset(seed=5)
        obs_b, info_b = env.reset(seed=6)
        ta = _tensors(obs_a, info_a["action_mask"])
        tb = _tensors(obs_b, info_b["action_mask"])
        batched = random_agent.greedy_action(
            torch.cat([ta[0], tb[0]]), torch.cat([ta[1], tb[1]]), torch.cat([ta[2], tb[2]]))
        single_a = random_agent.greedy_action(ta[0], ta[1], ta[2])[0]
        single_b = random_agent.greedy_action(tb[0], tb[1], tb[2])[0]
        assert torch.equal(batched[0], single_a)
        assert torch.equal(batched[1], single_b)

    def test_jump_mode_action(self):
        cfg = MegaMekConfig(backend="sim", rl_unit="Jenner JR7-D",
                            opponent_unit="Trebuchet TBT-5S",
                            rl_fixed_coords=(8, 1), opponent_fixed_coords=(8, 15),
                            jump_mode="action", max_game_rounds=6)
        e = MegaMekSimEnv(config=cfg)
        try:
            torch.manual_seed(1)
            agent = SpatialHierarchicalAgent(
                board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width,
                cnn_channels=board_channels_for_jump_mode("action"),
                jump_mode="action")
            agent.eval()
            obs, info = e.reset(seed=7)
            masks = info["action_mask"]
            obs_t, dm, fm, mm = _tensors(obs, masks)
            actions, _, valid = agent.top_k_actions(obs_t, dm, fm, 6, mode_mask=mm)
            assert actions.shape == (1, 6, 3)
            for h, mode, f in actions[0][valid[0]].tolist():
                assert masks["mode_mask"][h, mode]
                assert masks["facing_mask"][h, mode, f]
            greedy = select_action_greedy(agent, obs, masks, torch.device("cpu"))
            assert greedy.shape == (3,)
            move_idx, fire = e.move_index_for(e._hex_move_lookup, greedy)
            assert move_idx == e._resolve_action(int(greedy[0]), int(greedy[2]), mode_idx=int(greedy[1]))
            assert fire is None
        finally:
            e.close()


# ---------------------------------------------------------------------------
# Side-effect-free env encoding
# ---------------------------------------------------------------------------

class TestEnvEncode:
    def test_encode_matches_live(self, env):
        obs, info = env.reset(seed=21)
        lookup_before = env._hex_move_lookup
        enc = env.encode_game(env._game, env._last_raw_obs)
        assert np.array_equal(enc.obs, obs)
        for key, m in info["action_mask"].items():
            assert np.array_equal(enc.masks[key], m), key
        assert enc.lookup == lookup_before
        assert env._hex_move_lookup is lookup_before

    def test_encode_clone_after_step(self, env):
        obs, info = env.reset(seed=22)
        clone = env._game.clone(seed=3)
        obs_dict = clone.step(0)
        live_lookup = env._hex_move_lookup
        enc = env.encode_game(clone, obs_dict)
        assert env._hex_move_lookup is live_lookup  # untouched
        assert enc.obs.shape == obs.shape
        assert enc.masks["dest_mask"].sum() > 0
        assert set(enc.lookup.values()) <= set(range(len(obs_dict["legal_moves"])))

    def test_move_index_for_matches_resolve(self, env):
        obs, info = env.reset(seed=23)
        rng = np.random.default_rng(0)
        dest = np.where(info["action_mask"]["dest_mask"])[0]
        for _ in range(20):
            h = int(rng.choice(dest))
            f = int(rng.integers(0, 6))  # may be illegal → exercises fallback
            move_idx, fire = env.move_index_for(env._hex_move_lookup, np.array([h, f]))
            assert move_idx == env._resolve_action(h, f)
            assert fire is None

    def test_decode_round_trip(self):
        assert decode_spatial_action(np.array([5, 2]), "heuristic", False) == (5, None, 2, None)
        assert decode_spatial_action(np.array([5, 1, 2]), "action", False) == (5, 1, 2, None)
        assert decode_spatial_action(np.array([5, 2, 1]), "heuristic", True) == (5, None, 2, 1)
        assert decode_spatial_action(np.array([5, 1, 2, 0]), "action", True) == (5, 1, 2, 0)


# ---------------------------------------------------------------------------
# Rollouts and candidate generation
# ---------------------------------------------------------------------------

def _live_enc(env, obs, info):
    return EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)


@pytest.fixture(scope="module")
def worker(sim_cfg, tmp_checkpoint):
    cfg = OracleConfig(k=3, n_random=2, rollouts=2, max_rollout_rounds=3, seed=7)
    return OracleWorker.create(sim_cfg, tmp_checkpoint, cfg)


class TestRollouts:
    def test_derive_seed_is_stable_and_distinct(self):
        assert derive_seed(1, 0, 0, 0, 0, 0) == derive_seed(1, 0, 0, 0, 0, 0)
        seeds = {derive_seed(1, g, d, c, r, ph) for g in range(2) for d in range(2)
                 for c in range(2) for r in range(2) for ph in range(2)}
        assert len(seeds) == 32
        assert derive_seed(1, "live", 0) != derive_seed(2, "live", 0)

    def test_candidates_dedupe_and_range(self, worker):
        env = worker.env
        obs, info = env.reset(seed=31)
        enc = _live_enc(env, obs, info)
        cands = worker.make_candidates(env._game, enc, random.Random(0))
        assert cands[0].source == "agent"
        keys = [c.key for c in cands]
        assert len(keys) == len(set(keys))
        n_moves = len(env._game._cached_rl_moves)
        for c in cands:
            assert 0 <= c.move_idx < n_moves
            assert info["action_mask"]["dest_mask"][c.hex]
            assert info["action_mask"]["facing_mask"][c.hex, c.facing]
            assert c.situation["range_band"] in ("adjacent", "short", "medium", "long", "far")
        sources = [c.source for c in cands]
        assert sources.count("agent") == 1
        assert sources.count("topk") == 2
        assert sources.count("random") <= 2
        for c in cands:
            if c.source == "facing_alt":
                assert c.hex == cands[0].hex and c.facing != cands[0].facing
        # The agent candidate equals the greedy action
        greedy = select_action_greedy(worker.agent, obs, info["action_mask"], torch.device("cpu"))
        assert (cands[0].hex, cands[0].facing) == (int(greedy[0]), int(greedy[1]))

    def test_rollouts_reproducible_and_isolated(self, worker):
        env = worker.env
        obs, info = env.reset(seed=32)
        game = env._game
        enc = _live_enc(env, obs, info)
        cands = worker.make_candidates(game, enc, random.Random(0))[:2]
        seeds = [[derive_seed(7, 0, 0, ci, r, 0) for r in range(3)] for ci in range(2)]
        before = (game.rng.getstate(), _unit_states(game), game.round)
        s1 = worker.run_rollouts(game, cands, seeds)
        s2 = worker.run_rollouts(game, cands, seeds)
        assert [s.to_dict() for s in s1] == [s.to_dict() for s in s2]
        assert all(s.n == 3 for s in s1)
        assert (game.rng.getstate(), _unit_states(game), game.round) == before

    def test_rollout_depth_cap(self, worker):
        w = OracleWorker(worker.env, worker.agent, worker.mm_cfg,
                         OracleConfig(k=2, n_random=0, rollouts=2, max_rollout_rounds=1))
        obs, info = w.env.reset(seed=33)
        enc = _live_enc(w.env, obs, info)
        cands = w.make_candidates(w.env._game, enc, random.Random(0))
        scores = w.run_rollouts(w.env._game, cands, [[1, 2]] * len(cands))
        # Round 1 of a Trebuchet mirror never ends the game: every rollout is capped.
        assert all(s.capped == 2 and s.value == 0.0 for s in scores)

    def test_score_decision_record(self, worker):
        env = worker.env
        obs, info = env.reset(seed=34)
        enc = _live_enc(env, obs, info)
        rec = worker.score_decision(env._game, enc, game_idx=0, decision_idx=0)
        d = rec.to_dict()
        assert rec.agent_cand == 0 and rec.played_cand == 0
        assert rec.agent.rescored is not None and rec.best.rescored is not None
        assert d["regret"] == round(d["best_value_rescored"] - d["agent_value_rescored"], 4)
        assert d["best_differs_by"] in ("none", "facing", "hex")
        assert d["agent_rank"] >= 0
        for c in d["candidates"]:
            assert c["wins"] + c["draws"] + c["losses"] + c["capped"] == c["n"] == 2
        assert set(d["state"]) >= {"rl_x", "rl_y", "dist_to_enemy", "own_hp_frac", "enemy_hp_frac"}

    def test_rescore_rollouts_sizes_only_the_rescored_pair(self, worker):
        """--rescore-rollouts sharpens the label (best + agent) without touching the k-way screen."""
        env = worker.env
        obs, info = env.reset(seed=35)
        enc = _live_enc(env, obs, info)
        cfg = OracleConfig(k=3, n_random=2, rollouts=2, rescore_rollouts=5,
                           max_rollout_rounds=3, seed=7)
        assert cfg.n_rescore == 5 and worker.cfg.n_rescore == 2
        w = OracleWorker(env, worker.agent, worker.mm_cfg, cfg)
        rec = w.score_decision(env._game, enc, game_idx=0, decision_idx=0)
        d = rec.to_dict()
        for c in d["candidates"]:
            assert c["n"] == 2
            if c["rescored"] is not None:
                assert c["rescored"]["n"] == 5
        assert rec.agent.rescored.n == rec.best.rescored.n == 5
        assert d["regret"] == round(d["best_value_rescored"] - d["agent_value_rescored"], 4)
        # Initial scores are identical to the default-rescore worker (same seeds, same screen)
        base = worker.score_decision(env._game, enc, game_idx=0, decision_idx=0).to_dict()
        assert [c["value"] for c in base["candidates"]] == [c["value"] for c in d["candidates"]]
        assert base["best_cand"] == d["best_cand"]

    def test_rescore_rollouts_validation(self):
        assert OracleConfig(rollouts=32).n_rescore == 32
        assert OracleConfig(rollouts=32, rescore_rollouts=128).n_rescore == 128
        with pytest.raises(ValueError, match="rescore_rollouts"):
            OracleConfig(rescore_rollouts=0)

    def test_range_band_bins(self):
        assert [range_band(x) for x in (1, 2, 3, 4, 6, 7, 9, 10, 25)] == [
            "adjacent", "short", "short", "medium", "medium", "long", "long", "far", "far"]


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_run_oracle_single_game(self, sim_cfg, tmp_checkpoint):
        cfg = OracleConfig(k=2, n_random=1, rollouts=2, max_rollout_rounds=2,
                           facing_alts=False, seed=3)
        summary, games = run_oracle(sim_cfg, tmp_checkpoint, cfg, num_games=1, workers=1)
        assert summary["games"] == 1 and games[0]["outcome"] in ("WIN", "LOSS", "DRAW")
        assert summary["decisions"] == len(games[0]["decisions"]) >= 1
        for key in ("mean_regret", "median_regret", "by_round_bucket", "by_range_band",
                    "by_best_differs_by", "agent_rank_hist", "seconds_per_decision"):
            assert key in summary
        d = games[0]["decisions"][0]
        for key in ("game", "decision", "round", "state", "candidates", "agent_cand",
                    "best_cand", "regret", "regret_initial", "best_differs_by", "played_cand"):
            assert key in d
        assert len(d["candidates"]) <= 3  # agent/top-2 + 1 random, deduped
        # Re-summarizing the same games is idempotent
        assert summarize(games) == summary

    def test_oracle_drive_plays_best(self, worker):
        cfg = OracleConfig(k=2, n_random=0, rollouts=1, max_rollout_rounds=1,
                           facing_alts=False, rescore=False, drive="oracle", seed=4)
        w = OracleWorker(worker.env, worker.agent, worker.mm_cfg, cfg)
        rec = w.play_game(0)
        for d in rec["decisions"]:
            assert d["played_cand"] == d["best_cand"]
            assert d["candidates"][0]["rescored"] is None

    def test_cli_smoke(self, tmp_checkpoint, capsys):
        import search_oracle
        rc = search_oracle.main([
            "--checkpoint", str(tmp_checkpoint), "--num-games", "1", "--k", "2",
            "--n-random", "0", "--rollouts", "1", "--max-rollout-rounds", "1",
            "--no-facing-alts", "--no-rescore", "--no-save", "--seed", "5"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "Search oracle summary" in out and "Mean regret" in out

    def test_eval_py_is_seeded(self, tmp_checkpoint):
        """eval.py --seed must seed the sim env's episode stream, not just torch/numpy."""
        import subprocess, sys
        def run(seed):
            out = subprocess.run(
                [sys.executable, "eval.py", "--checkpoint", str(tmp_checkpoint), "--num-episodes", "4",
                 "--deterministic", "--cuda", "false", "--no-save", "--seed", str(seed)],
                capture_output=True, text=True, check=True).stdout
            return [l for l in out.splitlines() if l.startswith("Episode ")]
        a, b = run(11), run(11)
        assert len(a) == 4 and a == b
        # a different seed changes the episode stream (returns/lengths differ somewhere)
        assert run(12) != a

    def test_eval_py_uses_the_checkpoint_board(self, tmp_path):
        """A checkpoint trained on a 32x17 board must evaluate on that board: the
        conv heads load into a 16x17 agent without complaint and then disagree
        with the env's destination mask at the first step (mirror survey,
        Grasslands evals, 2026-11-13)."""
        import subprocess, sys
        from megamek_gym.agent import checkpoint_board_dims, load_spatial_agent
        cfg = MegaMekConfig(backend="sim", max_game_rounds=2,
                            board="Grasslands BattleMats/32x17 Grasslands C BattleMat")
        torch.manual_seed(0)
        agent = SpatialHierarchicalAgent(board_h=17, board_w=32)
        path = tmp_path / "latest.pt"
        torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg),
                    "global_step": 0}, path)
        assert checkpoint_board_dims(dataclasses.asdict(cfg)) == (17, 32)
        assert checkpoint_board_dims({}) == (17, 16)
        assert checkpoint_board_dims({"board": "custom", "board_width": 20, "board_height": 9}) == (9, 20)
        loaded, _, _ = load_spatial_agent(path, device=torch.device("cpu"))
        assert (loaded.board_h, loaded.board_w) == (17, 32)
        out = subprocess.run(
            [sys.executable, "eval.py", "--checkpoint", str(path), "--num-episodes", "1",
             "--deterministic", "--cuda", "false", "--no-save", "--seed", "3"],
            capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-2000:]
        assert sum(l.startswith("Episode ") for l in out.stdout.splitlines()) == 1

    def test_cli_saves_records(self, tmp_checkpoint, tmp_path):
        import search_oracle
        rc = search_oracle.main([
            "--checkpoint", str(tmp_checkpoint), "--num-games", "1", "--k", "1",
            "--n-random", "0", "--rollouts", "1",
            "--no-facing-alts", "--rescore-rollouts", "2", "--max-rollout-rounds", "1",
            "--out", str(tmp_path), "--label", "t"])
        assert rc == 0
        files = sorted((tmp_path / "oracle").iterdir())
        assert [f.suffix for f in files] == [".json", ".jsonl"]
        rec = json.loads(files[0].read_text())
        assert rec["args"]["label"] == "t" and rec["summary"]["games"] == 1
        assert rec["args"]["rollouts"] == 1 and rec["args"]["rescore_rollouts"] == 2
        assert all(set(g) == {"game", "seed", "outcome", "rounds"} for g in rec["games"])
        lines = files[1].read_text().splitlines()
        assert len(lines) == rec["summary"]["decisions"]

    def test_record_readers_replay_the_saved_game(self, sim_cfg, tmp_checkpoint, tmp_path):
        """read_oracle_record / group_decisions / candidate_action (moved from the removed
        megamek_gym/bc.py; tools/analysis/princess_reply_probe.py reads records with them):
        the stored game, replayed from its seed with the played candidates' actions, is the
        recorded game (rounds, outcome); a missing or short decision file is refused."""
        import search_oracle
        from megamek_gym.oracle import candidate_action, group_decisions, read_oracle_record
        rc = search_oracle.main([
            "--checkpoint", str(tmp_checkpoint), "--num-games", "2", "--k", "1",
            "--n-random", "1", "--rollouts", "1", "--no-facing-alts", "--no-rescore",
            "--max-rollout-rounds", "1", "--out", str(tmp_path), "--seed", "6"])
        assert rc == 0
        json_path = next((tmp_path / "oracle").glob("oracle_*.json"))
        record, decisions = read_oracle_record(json_path)
        by_game = group_decisions(decisions)
        assert sorted(by_game) == [g["game"] for g in record["games"]] == [0, 1]
        env = MegaMekSimEnv(config=sim_cfg)
        try:
            for game in record["games"]:
                ds = by_game[game["game"]]
                assert [d["decision"] for d in ds] == list(range(len(ds)))
                obs, info = env.reset(seed=int(game["seed"]))
                for d in ds:
                    assert d["round"] == env._game.round
                    played = d["candidates"][d["played_cand"]]
                    obs, _, term, trunc, info = env.step(candidate_action(played))
                assert term or trunc
                outcome = {1: "WIN", -1: "LOSS", 0: "DRAW"}[info.get("game_outcome", 0)]
                assert outcome == game["outcome"]
                assert int(info["game_rounds"]) == game["rounds"]
        finally:
            env.close()
        jsonl = json_path.with_name(json_path.stem + "_decisions.jsonl")
        jsonl.write_text("\n".join(jsonl.read_text().splitlines()[:-1]) + "\n")
        with pytest.raises(ValueError, match="summary says"):
            read_oracle_record(json_path)
        jsonl.unlink()
        with pytest.raises(FileNotFoundError):
            read_oracle_record(json_path)
