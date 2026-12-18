import os

# One BLAS / OpenMP thread before numpy and torch load (they read these at
# import time); torch's own pool is set from resources.eval_torch_threads()
# below. Pre-set values in the environment are respected.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from megamek_gym.argutil import strtobool
import random
import warnings

import numpy as np
import torch
import gymnasium as gym

from megamek_gym.agent import load_config_from_checkpoint, load_spatial_agent, select_action_greedy, OUTCOME_MAP
from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import hex_bearing
from megamek_gym import resources, run_records


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO agent in MegaMek")

    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--random", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
                        help="Use random policy (uniform over legal moves) as baseline")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--deterministic", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True)
    parser.add_argument("--megamek-dir", type=str, default="../megamek")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=1,
                        help="Seeds torch/numpy and the env (deployment, initiative, dice); "
                             "same seed + --deterministic = identical episodes, so checkpoints can be compared paired")
    parser.add_argument("--seeding", choices=SEEDING_SCHEMES, default=EPISODE_STREAMS,
                        help="episode-streams (default): every episode gets its own env seed, "
                             "(seed - 1) * %d + k for episode k, from which the env derives independent "
                             "dice / deployment / pred-correct streams (MegaMekSimEnv.seed_streams, training's "
                             "scheme), so one changed game does not shift the games after it (T-198); stream: "
                             "the first reset seeded, later episodes continue that stream (every record before "
                             "2026-12-15). The record names the scheme (run_records.eval_seeding)"
                             % EPISODE_SEED_STRIDE)
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
                        help="Run the policy on CUDA when available (default off since 2026-12-15: batch-1 "
                             "forwards gain nothing there, and a greedy near-tie resolved on the GPU changed a "
                             "workstation eval against the CPU-only box image's record, T-198; the record "
                             "names the device)")
    parser.add_argument("--verbose", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True)
    parser.add_argument("--override-facing", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
                        help="Override agent facing to always point toward enemy (test facing quality)")
    parser.add_argument("--label", type=str, default=None,
                        help="Free-text label stored in the persisted eval record")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not persist the eval record to the run's evals/ directory")
    parser.add_argument("--predictor", type=str, default=None,
                        help="Diagnostic: play a predicted-reply checkpoint with this EnemyHexHead "
                             "checkpoint in place of the predictor its config names (path checked by "
                             "sha256 as found; the record says which predictor ran and which it "
                             "replaced, and tables of a run's own evals leave such a record out)")
    parser.add_argument("--out", type=str, default=None,
                        help="Write the eval record to this file instead of the run's evals/ directory")

    args = parser.parse_args()
    if not args.random and args.checkpoint is None:
        parser.error("Either --checkpoint or --random is required")
    if args.random and args.checkpoint is not None:
        parser.error("Cannot use both --checkpoint and --random")
    if args.predictor and args.random:
        parser.error("--predictor needs a --checkpoint")
    if args.out and args.no_save:
        parser.error("Cannot use both --out and --no-save")
    if args.seeding == EPISODE_STREAMS:
        if args.seed < 1:
            parser.error(f"--seeding {EPISODE_STREAMS} needs --seed >= 1 (env seeds (seed - 1) * stride + k)")
        if args.num_episodes > EPISODE_SEED_STRIDE:
            parser.error(f"--seeding {EPISODE_STREAMS}: at most {EPISODE_SEED_STRIDE} episodes per eval seed")
    return args


# Eval seeding schemes (T-198, docs/training.md "Evaluation"). ``stream``: the
# first reset is seeded with --seed and every later episode continues the env's
# RNG streams, so the games after a changed one (another torch build resolving a
# near-tie differently) all change too. ``episode-streams``: episode k gets its
# own env seed, ``episode_env_seed(seed, k)`` (seed 1: 1, 2, ...; seed 2 starts
# at 1,000,001, so two eval seeds never share a game), and the env derives its
# dice, deployment and pred-correct streams from it independently
# (``MegaMekSimEnv.seed_streams``, the trainer's scheme). Not ``reset(seed=k)``:
# that seeds the dice and the deployment stream with the same seed, so the start
# hexes and the round-1 initiative dice are the same Mersenne Twister words
# (T-237). The first per-episode scheme (6f672b8, recorded as ``episode``) did
# that; ``run_records.eval_seeding`` still names it, eval.py no longer plays it.
EPISODE_STREAMS = run_records.EVAL_SEEDING_EPISODE_STREAMS
SEEDING_SCHEMES = (EPISODE_STREAMS, "stream")
EPISODE_SEED_STRIDE = 1_000_000


def episode_env_seed(seed: int, k: int, scheme: str) -> int | None:
    """The env seed of episode *k* (1-based) of an eval with --seed *seed*:
    ``(seed - 1) * EPISODE_SEED_STRIDE + k`` under ``episode-streams``; under
    ``stream`` *seed* for the first episode and None (continue the stream) after it."""
    if scheme == EPISODE_STREAMS:
        return (seed - 1) * EPISODE_SEED_STRIDE + k
    if scheme == "stream":
        return seed if k == 1 else None
    raise ValueError(f"unknown seeding scheme {scheme!r}")


def reset_episode(env, seed: int, k: int, scheme: str):
    """Reset *env* for episode *k* of an eval with --seed *seed* under *scheme*
    and return ``env.reset``'s ``(obs, info)``. ``episode-streams`` also reseeds
    torch / numpy / ``random`` with the env seed, so a sampled
    (non-deterministic) episode does not depend on the episodes before it."""
    env_seed = episode_env_seed(seed, k, scheme)
    if scheme == EPISODE_STREAMS:
        random.seed(env_seed)
        np.random.seed(env_seed)
        torch.manual_seed(env_seed)
        env.seed_streams(env_seed)
        return env.reset()
    return env.reset(seed=env_seed)


def override_predictor(cfg: MegaMekConfig, path: str) -> dict:
    """Point *cfg*'s ``predicted_reply_channels`` at the predictor *path* (with its
    sha256, so the env checks the file it opens) and return the record of the
    swap: the predictor that runs and the one it replaces."""
    from megamek_gym.sim.pred_reply import file_sha256, resolve_predictor_path
    if not cfg.predicted_reply_channels:
        raise SystemExit("--predictor: the checkpoint's config has no predicted_reply_channels "
                         "(not a predicted-reply policy)")
    own_path, own_base = resolve_predictor_path(cfg.predicted_reply_channels)
    own_sha = cfg.predicted_reply_channels_sha256 or (file_sha256(own_path) if own_base else None)
    found, base = resolve_predictor_path(path)
    if base is None:
        raise SystemExit(f"--predictor: {path} not found")
    found = os.path.abspath(found)
    sha = file_sha256(found)
    cfg.predicted_reply_channels = found
    cfg.predicted_reply_channels_sha256 = sha
    return {"path": found, "sha256": sha,
            "replaces": {"path": own_path, "sha256": own_sha},
            "same_as_own": sha == own_sha}


# Config keys that change what the policy observes (values, not only the layout): an eval's
# --config that differs from the checkpoint's own saved config on one feeds the policy inputs
# it was not trained on (a YAML gets the current defaults, a checkpoint LEGACY_DEFAULTS).
OBS_KEYS = ("obs_divided_java", "obs_los_rule", "water_cover_channel", "enemy_reach_channels",
            "known_reply_channels", "known_reply_fill", "known_reply_flag", "princess_reply_channels",
            "predicted_reply_channels", "predicted_reply_mode", "contact_counter_channel",
            "unit_state_channels", "dest_move_channels", "jump_mode")


def observation_mismatch(cfg: MegaMekConfig, ckpt_config: dict) -> list[str]:
    """``OBS_KEYS`` on which *cfg* (an eval's --config) differs from the checkpoint's saved
    config (``from_saved``: a key saved before it existed reads its legacy value)."""
    saved = MegaMekConfig.from_saved(ckpt_config)
    return [f"{k}: --config {getattr(cfg, k)!r}, checkpoint {getattr(saved, k)!r}"
            for k in OBS_KEYS if getattr(cfg, k) != getattr(saved, k)]


def _facing_toward_enemy(dest_x, dest_y, enemy_x, enemy_y, facing_mask_for_dest):
    """Pick the legal facing closest to pointing at the enemy."""
    bearing = hex_bearing(dest_x, dest_y, enemy_x, enemy_y)
    ideal = round(bearing / 60.0) % 6
    if facing_mask_for_dest[ideal]:
        return ideal
    # Find closest legal facing by angular distance
    best, best_dist = ideal, 999
    for f in range(6):
        if facing_mask_for_dest[f]:
            dist = min(abs(f - ideal), 6 - abs(f - ideal))
            if dist < best_dist:
                best, best_dist = f, dist
    return best


def override_facing_toward_enemy(action, action_mask, jump_mode: str, board_width: int,
                                 enemy_xy: tuple[int, int]) -> np.ndarray:
    """*action* with its facing replaced by the legal facing closest to the
    enemy (``--override-facing``), for every action layout: [hex, (mode if
    jump_mode="action"), facing, (target if firing_mode="agent_target")].  The
    facing mask is the chosen destination's, and in jump-action mode the
    chosen mode's; every other slot is kept."""
    action = np.array(action).copy()
    dest_idx = int(action[0])
    facing_mask = action_mask["facing_mask"][dest_idx]
    facing_slot = 1
    if jump_mode == "action":
        facing_mask = facing_mask[int(action[1])]
        facing_slot = 2
    dest_x, dest_y = dest_idx % board_width, dest_idx // board_width
    action[facing_slot] = _facing_toward_enemy(dest_x, dest_y, enemy_xy[0], enemy_xy[1], facing_mask)
    return action


def _select_twostage(agent, obs, action_mask, device, deterministic, is_random):
    """Select a spatial action ([hex, (mode), facing, (target)]).

    Returns a numpy array in the env's action layout (the random policy too).
    """
    dest_mask = action_mask["dest_mask"]
    facing_mask = action_mask["facing_mask"]

    if is_random:
        valid_dests = np.where(dest_mask)[0]
        dest = np.random.choice(valid_dests) if len(valid_dests) > 0 else 0
        action = [dest]
        dest_facings = facing_mask[dest]
        mode_mask = action_mask.get("mode_mask")
        if mode_mask is not None:   # jump_mode="action": [hex, mode, facing, ...]
            valid_modes = np.where(mode_mask[dest])[0]
            mode = np.random.choice(valid_modes) if len(valid_modes) > 0 else 0
            action.append(mode)
            dest_facings = dest_facings[mode]
        valid_facings = np.where(dest_facings)[0]
        facing = np.random.choice(valid_facings) if len(valid_facings) > 0 else 0
        action.append(facing)
        target_mask = action_mask.get("target_mask")
        if target_mask is not None:   # firing_mode="agent_target": [..., target]
            valid_targets = np.where(target_mask[dest])[0]
            action.append(np.random.choice(valid_targets) if len(valid_targets) > 0 else 0)
        return np.array(action)

    if deterministic:
        return select_action_greedy(agent, obs, action_mask, device)

    target_mask = action_mask.get("target_mask")
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
    dm_t = torch.tensor(dest_mask, dtype=torch.bool).unsqueeze(0).to(device)
    fm_t = torch.tensor(facing_mask, dtype=torch.bool).unsqueeze(0).to(device)
    tm_t = torch.tensor(target_mask, dtype=torch.bool).unsqueeze(0).to(device) if target_mask is not None else None
    mode_mask = action_mask.get("mode_mask")
    mm_t = torch.tensor(mode_mask, dtype=torch.bool).unsqueeze(0).to(device) if mode_mask is not None else None

    with torch.no_grad():
        action, _, _, _ = agent.get_action_and_value(
            obs_t, dm_t, fm_t, target_mask=tm_t, mode_mask=mm_t)
        return action[0].cpu().numpy()


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("eval", cap=workstation.eval_cap)
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # batch-1 forwards between sim steps: one thread (megamek_gym/resources.py)
    torch.set_num_threads(resources.eval_torch_threads())

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # Create environment
    if args.config:
        cfg = MegaMekConfig.load(args.config)
        if args.checkpoint and not args.random:
            diff = observation_mismatch(cfg, load_config_from_checkpoint(args.checkpoint))
            if diff:
                warnings.warn("--config observes differently from the checkpoint's own config "
                              "(the policy sees inputs it was not trained on): " + "; ".join(diff))
    elif args.checkpoint and not args.random:
        # Reconstruct config from checkpoint so env matches the trained agent
        ckpt_config = load_config_from_checkpoint(args.checkpoint)
        cfg = MegaMekConfig.from_saved(ckpt_config)
    else:
        cfg = MegaMekConfig()
    cfg.megamek_dir = args.megamek_dir
    cfg.rl_port = args.port
    cfg.env_index = 0
    if cfg.action_space_type != "hierarchical":
        raise SystemExit("action_space_type 'flat' is a Java-env-only mode (the validation "
                         "collector's); the flat agent was removed on 2026-12-06")
    if (getattr(cfg, "predicted_reply_ablate", "none") != "none" and args.checkpoint
            and not args.out and not args.no_save):
        raise SystemExit("predicted_reply_ablate is an eval-only diagnostic: pass --out FILE (or "
                         "--no-save) so the ablated result is not stored in the run's evals/ beside "
                         "the checkpoint's own (docs/experiments/2026-12-07-pred-ablate.md)")
    if (getattr(cfg, "princess_reply_ablate", "none") != "none" and args.checkpoint
            and not args.out and not args.no_save):
        raise SystemExit("princess_reply_ablate is an eval-only diagnostic: pass --out FILE (or "
                         "--no-save) so the ablated result is not stored in the run's evals/ beside "
                         "the checkpoint's own (docs/experiments/2026-12-09-oracle-ablate.md)")
    predictor_override = override_predictor(cfg, args.predictor) if args.predictor else None
    if predictor_override:
        print(f"  ** PREDICTOR SWAPPED: {predictor_override['path']} "
              f"(sha256 {predictor_override['sha256'][:12]}, replaces "
              f"{predictor_override['replaces']['path']}; same file: "
              f"{predictor_override['same_as_own']}) **")

    if cfg.backend == "sim":
        from megamek_gym.sim import movement
        from megamek_gym.sim.env import MegaMekSimEnv
        # exits when MEGAMEK_EXPECT_COMPILED_PATHFIND is set and the Python body runs
        movement.require_compiled_if_expected()
        env = MegaMekSimEnv(config=cfg)
    else:
        if args.seeding == EPISODE_STREAMS:
            raise SystemExit(f"--seeding {EPISODE_STREAMS} seeds the sim env's streams; the Java backend "
                             "takes --seeding stream")
        env = gym.make("MegaMekGym/MegaMek-v0", config=cfg)

    obs_size = env.observation_space.shape[0]

    if args.random:
        agent = None
        print("Random baseline (uniform over legal moves)")
        print(f"  num_episodes={args.num_episodes}")
    else:
        agent, checkpoint, device = load_spatial_agent(
            args.checkpoint, board_h=cfg.resolved_board_height,
            board_w=cfg.resolved_board_width, device=device)
        print(f"Loaded checkpoint: {args.checkpoint}")
        print(f"  global_step={checkpoint.get('global_step', '?')}, update={checkpoint.get('update', '?')}")
        print(f"  obs_size={obs_size}")
        print(f"  deterministic={args.deterministic}, num_episodes={args.num_episodes}")
    if args.override_facing:
        print("  ** OVERRIDE: facing always toward enemy **")
    print()

    # Run evaluation episodes
    returns = []
    lengths = []
    results = []
    pred_hits = pred_valid = 0  # predicted-reply channels: predictor hex vs the enemy's actual hex

    for ep in range(1, args.num_episodes + 1):
        # The episode sequence (deployment, initiative, dice) is a deterministic
        # function of --seed and --seeding (reset_episode). Under ``stream``
        # later resets continue the first one's stream: the deployment draws
        # share one stream (_deploy_rng), so on a pairing whose opponent zone
        # changed (exclude_passive_opponent_starts) every episode after the
        # first starts differently, the RL unit's hex included.
        obs, info = reset_episode(env, args.seed, ep, args.seeding)
        done = False
        episode_return = 0.0
        episode_length = 0

        while not done:
            action = _select_twostage(
                agent, obs, info["action_mask"], device,
                args.deterministic, args.random,
            )

            # Override facing to point toward enemy
            if args.override_facing:
                opp = env._game.opp_unit
                action = override_facing_toward_enemy(action, info["action_mask"], cfg.jump_mode,
                                                      env._game.board.width, (opp.x, opp.y))

            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            episode_length += 1
            pred_hits += int(info.get("pred_reply_hit", 0))
            pred_valid += int(info.get("pred_reply_valid", 0))
            done = terminated or truncated

            if args.verbose:
                print(f"  step {episode_length}: action={action}, reward={reward:.4f}")

        result = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
        returns.append(episode_return)
        lengths.append(episode_length)
        results.append(result)

        print(f"Episode {ep:3d}: return={episode_return:7.2f}, length={episode_length:4d}, result={result}")
        if ep == 1 and cfg.backend == "sim":
            # the sim's long-lived tables exist now: tune the cyclic GC
            # (megamek_gym/resources.py ``tune_gc``; MEGAMEK_GC_TUNING=0: off)
            resources.tune_gc()

    env.close()

    # Summary
    wins = results.count("WIN")
    losses = results.count("LOSS")
    draws = results.count("DRAW")
    n = len(returns)

    print()
    print(f"=== Evaluation Summary ({n} episodes) ===")
    print(f"Win rate:       {100 * wins / n:.1f}% ({wins}W / {losses}L / {draws}D)")
    print(f"Avg return:     {np.mean(returns):.2f} +/- {np.std(returns):.2f}")
    print(f"Avg length:     {np.mean(lengths):.1f} +/- {np.std(lengths):.1f}")
    if pred_valid:
        print(f"Pred-reply acc: {pred_hits / pred_valid:.3f} ({pred_valid} moves-first decisions)")

    # Persist eval record next to the run that produced the checkpoint
    if args.checkpoint and not args.no_save:
        run_dir = (None if args.out else
                   run_records.find_run_dir_for_checkpoint(args.checkpoint, checkpoint))
        if run_dir is None and not args.out:
            print("\nNOTE: eval result not persisted (checkpoint not inside a run directory)")
        else:
            record = {
                "schema_version": run_records.SCHEMA_VERSION,
                "created_at": run_records.now_iso(),
                "checkpoint": {
                    "path": str(args.checkpoint),
                    "global_step": checkpoint.get("global_step"),
                    "update": checkpoint.get("update"),
                },
                "args": {
                    "num_episodes": args.num_episodes,
                    "deterministic": args.deterministic,
                    "seed": args.seed,
                    "seeding": args.seeding,
                    "override_facing": args.override_facing,
                    "config": args.config,
                    "label": args.label,
                    "predictor": args.predictor,
                },
                # eval.py --predictor: the predictor that ran and the one it replaced
                "predictor_override": predictor_override,
                # eval-only predicted_reply_ablate (docs/experiments/2026-12-07-pred-ablate.md);
                # the key is present only when the switch is on
                **({"pred_reply_ablation": {
                    "decisions": cfg.predicted_reply_ablate,
                    "kind": cfg.predicted_reply_ablate_kind,
                    "planes": (list(cfg.predicted_reply_ablate_planes)
                               if cfg.predicted_reply_ablate_planes is not None else [0, 1, 2, 3]),
                } } if getattr(cfg, "predicted_reply_ablate", "none") != "none" else {}),
                # eval-only princess_reply_ablate (docs/experiments/2026-12-09-oracle-ablate.md)
                **({"princess_reply_ablation": {
                    "decisions": cfg.princess_reply_ablate,
                    "kind": cfg.princess_reply_ablate_kind,
                    "planes": (list(cfg.princess_reply_ablate_planes)
                               if cfg.princess_reply_ablate_planes is not None else [0, 1, 2, 3]),
                } } if getattr(cfg, "princess_reply_ablate", "none") != "none" else {}),
                # episode-streams / stream (records without the key: stream; run_records.eval_seeding)
                "seeding": args.seeding,
                # where the policy ran: a greedy near-tie can resolve differently on
                # CUDA and CPU and change a game (T-198)
                "device": str(device),
                "git": run_records.collect_git(args.megamek_dir),
                # the compiled pathfinder or the Python body (same games)
                "pathfind": (run_records.pathfind_info() if cfg.backend == "sim" else None),
                # flag, strip sizes, cut hexes and hash of the deployment zones
                # (old-zone and new-zone numbers must not be mixed)
                "deploy_zones": (env.deploy_zone_summary()
                                 if hasattr(env, "deploy_zone_summary") else None),
                "episodes": [
                    {"return": round(float(r), 4), "length": int(l), "result": res}
                    for r, l, res in zip(returns, lengths, results)
                ],
                "summary": {
                    "episodes": n,
                    "wins": wins,
                    "losses": losses,
                    "draws": draws,
                    "win_rate": round(100 * wins / n, 1),
                    "avg_return": round(float(np.mean(returns)), 4),
                    "std_return": round(float(np.std(returns)), 4),
                    "avg_length": round(float(np.mean(lengths)), 1),
                    "std_length": round(float(np.std(lengths)), 1),
                    **({"pred_reply_acc": round(pred_hits / pred_valid, 4),
                        "pred_reply_valid": pred_valid} if pred_valid else {}),
                },
            }
            if args.out:
                path = os.path.abspath(args.out)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                run_records.atomic_write_json(path, record)
            else:
                path = run_records.append_eval_record(run_dir, record)
            print(f"\nEval record saved: {path}")
