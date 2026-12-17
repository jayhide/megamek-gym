import os

# Cap BLAS/OpenMP pools before numpy/torch load them (they read these at
# import time). AsyncVectorEnv workers are forked from this process and
# inherit the caps, preventing num_envs x n_cores thread oversubscription
# during rollouts. Pre-set values in the environment are respected.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from collections import deque
import dataclasses
import hashlib
from megamek_gym.argutil import strtobool
import logging
from pathlib import Path
import signal
import sys
import time
import re
import traceback
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

from megamek_gym.agent import SpatialHierarchicalAgent, aux_enemy_loss, spatial_agent_kwargs
from megamek_gym.checkpoints import load_checkpoint
from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import no_contact_fade_scale, shaping_anneal_scale
from megamek_gym import checkpoints, resources, run_records
# Re-exported: the trainer refuses the layout at launch, train_queue.py at load.
from megamek_gym.resources import minibatch_layout_error  # noqa: F401
from megamek_gym.telemetry import SystemTelemetry


def fmt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def board_tag(board: str) -> str:
    """TensorBoard-safe short name of a board ("Map Set 6/16x17 City (Downtown)" -> "City_Downtown")."""
    name = re.sub(r"^\d+x\d+\s+", "", board.rsplit("/", 1)[-1])
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def env_stream_seed(seed: int, env_index: int, first_update: int) -> int:
    """Seed of training env *env_index*'s random streams (``MegaMekSimEnv.seed_streams``):
    a hash of the config seed, the env index and the run's first update.

    Hashed rather than ``seed + env_index`` so replicate runs on adjacent seeds
    share no env stream; the first update makes a resumed run play new games
    rather than replay the fresh run's from its start."""
    digest = hashlib.blake2b(repr((int(seed), "train-env", int(env_index), int(first_update))).encode(),
                             digest_size=8).digest()
    return int.from_bytes(digest, "big")


def trainer_seed(seed: int, first_update: int) -> int:
    """Seed of the trainer's own RNGs (torch / numpy / ``random``: policy
    sampling, minibatch order): the config seed itself for a fresh run (first
    update 1), else a hash of it and the first update, so a resumed run draws
    new samples rather than replay the fresh run's first segment (as its env
    streams, ``env_stream_seed``).  Below 2**31 (``np.random.seed``)."""
    if int(first_update) <= 1:
        return int(seed)
    digest = hashlib.blake2b(repr((int(seed), "trainer", int(first_update))).encode(),
                             digest_size=4).digest()
    return int.from_bytes(digest, "big") >> 1


def make_env(env_index, cfg, stream_seed=None):
    """Thunk building training env *env_index*; *stream_seed* (sim backend)
    seeds every RNG the env owns (``env_stream_seed``), None leaves them
    unseeded."""
    # Resolve megamek_dir to absolute path before entering the subprocess,
    # since AsyncVectorEnv may change the working directory.
    megamek_dir = str(os.path.abspath(cfg.megamek_dir))
    stagger_delay = cfg.stagger_delay
    backend = cfg.backend
    def thunk():
        if backend == "sim":
            from megamek_gym.sim.env import MegaMekSimEnv
            # board_pool: each env keeps one board of the pool for the whole run; the
            # env itself sees an ordinary single-board config.
            env_cfg = dataclasses.replace(cfg, env_index=env_index,
                                          board=cfg.board_for_env(env_index), board_pool=None)
            env = MegaMekSimEnv(config=env_cfg)
            if stream_seed is not None:
                env.seed_streams(stream_seed)
            # the worker's cyclic GC, tuned once its first game is over
            # (megamek_gym/resources.py ``tune_gc``; MEGAMEK_GC_TUNING=0: off)
            env = resources.gc_tune_after_first_episode(env)
        else:
            delay = env_index * stagger_delay
            if delay > 0:
                time.sleep(delay)
            env_cfg = dataclasses.replace(cfg, env_index=env_index, megamek_dir=megamek_dir)
            env = gym.make("MegaMekGym/MegaMek-v0", config=env_cfg)
        # No NormalizeObservation wrapper by default: observation.py applies
        # fixed constant scaling to every feature, so running per-element
        # whitening only added nonstationarity and spatially-varying distortion
        # of the CNN channels. normalize_obs=True re-adds it for ablations only
        # (such checkpoints are not resumable — obs_rms is not saved).
        if cfg.normalize_obs:
            env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    return thunk


def step_fields_from_info(info: dict, num_envs: int, value_key: str, valid_key: str,
                          fill: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """(value, valid) arrays of a per-step env info pair for the step just
    taken, from a vector env's info dict.  Under SameStep autoreset a finished
    env's own step info sits in ``final_info`` while the top-level keys hold
    its reset info, so the finished envs are overlaid from there.  Envs
    without the fields (Java backend) yield ``fill`` / invalid."""
    value = np.full(num_envs, fill, dtype=np.int64)
    valid = np.zeros(num_envs, dtype=bool)

    def _take(src, present):
        if value_key not in src:
            return
        t = np.asarray(src[value_key]); v = np.asarray(src[valid_key])
        sel = present & np.asarray(src.get("_" + value_key, np.ones(num_envs, dtype=bool)), dtype=bool)
        value[sel] = t[sel]
        valid[sel] = v[sel].astype(bool)

    _take(info, np.ones(num_envs, dtype=bool))
    if "final_info" in info and "_final_info" in info:
        _take(info["final_info"], np.asarray(info["_final_info"], dtype=bool))
    return value, valid


def aux_targets_from_info(info: dict, num_envs: int) -> tuple[np.ndarray, np.ndarray]:
    """(aux_target, aux_valid) for the step just taken (see ``step_fields_from_info``)."""
    return step_fields_from_info(info, num_envs, "aux_target", "aux_valid")


def pred_hits_from_info(info: dict, num_envs: int) -> tuple[np.ndarray, np.ndarray]:
    """(pred_reply_hit, pred_reply_valid) for the step just taken — the
    predicted-reply channels' online accuracy sample (see
    ``megamek_gym/sim/pred_reply.py``)."""
    return step_fields_from_info(info, num_envs, "pred_reply_hit", "pred_reply_valid", fill=0)


def ent_coef_at(cfg, update: int, num_updates: int) -> float:
    """The entropy coefficient of update *update* (1-based) of *num_updates*.

    ``cfg.ent_coef`` itself when ``cfg.ent_coef_end`` is None (the constant
    coefficient of every run before D-015). Otherwise ``ent_coef`` until
    progress ``ent_anneal_start``, then linear to ``ent_coef_end``, progress
    measured as the learning-rate anneal does, ``(update - 1) / num_updates``
    (so the last update is one step short of ``ent_coef_end``).
    """
    if cfg.ent_coef_end is None:
        return cfg.ent_coef
    scale = shaping_anneal_scale((update - 1) / num_updates, cfg.ent_anneal_start)
    return cfg.ent_coef_end + (cfg.ent_coef - cfg.ent_coef_end) * scale


def ppo_minibatch_backward(agent, cfg, batch, mb_inds, chunk, *,
                           aux_enemy=False, agent_firing=False, jump_action=False,
                           ent_coef=None):
    """Accumulate one PPO minibatch's loss gradient into the agent's ``.grad``.

    The minibatch goes through the network ``chunk`` samples at a time
    (``chunk <= 0``: all at once). Every loss term is a per-sample sum divided
    by the size of the whole minibatch, and each chunk's ``backward()`` adds
    into ``.grad``, so the accumulated gradient is the gradient of the
    minibatch-mean loss whatever the chunk size; only the memory in use
    differs (megamek_gym/resources.py ``update_chunk``). The caller zeroes the
    gradients before and clips / steps the optimizer after.

    ``batch`` maps names to the flattened rollout tensors: ``obs``,
    ``logprobs``, ``advantages``, ``returns``, ``values``, ``actions``, and
    ``dest_masks`` / ``facing_masks`` (+ ``target_masks``, ``mode_masks``),
    plus ``aux_target`` / ``aux_valid`` with ``aux_enemy``.

    Returns a dict of minibatch means (detached 0-d tensors): ``pg_loss``,
    ``v_loss``, ``entropy_loss``, ``approx_kl``, ``clipfrac``; and ``aux``:
    ``None``, or ``{"loss", "acc", "uniform_nll", "n"}`` when the auxiliary
    head had at least one valid sample.

    ``ent_coef``: the entropy coefficient of this update (``ent_coef_at``);
    None = ``cfg.ent_coef``.
    """
    if ent_coef is None:
        ent_coef = cfg.ent_coef
    n_mb = len(mb_inds)
    if chunk <= 0:
        chunk = n_mb
    # Advantage normalisation is over the whole minibatch, so it happens
    # before any chunk is cut (it needs no forward pass).
    mb_adv_all = batch["advantages"][mb_inds]
    mb_adv_all = (mb_adv_all - mb_adv_all.mean()) / (mb_adv_all.std() + 1e-8)

    n_aux = 0
    if aux_enemy:
        # The auxiliary loss is a mean over the samples that have a target
        # inside the enemy's reachable set. That count is needed before the
        # first chunk; it depends only on stored data, not on the weights.
        with torch.no_grad():
            tgt = batch["aux_target"][mb_inds].clamp(min=0)
            in_mask = agent.enemy_mask(batch["obs"][mb_inds]).gather(1, tgt[:, None]).squeeze(1)
            n_aux = int((batch["aux_valid"][mb_inds].bool() & in_mask).sum())

    pg_sum = v_sum = ent_sum = kl_sum = clip_sum = 0.0
    aux_sum = acc_sum = uniform_num = uniform_den = 0.0
    aux_seen = 0

    for cs in range(0, n_mb, chunk):
        idx = mb_inds[cs:(cs + chunk)]
        mb_advantages = mb_adv_all[cs:(cs + chunk)]
        aux_c, n_c = None, 0

        if aux_enemy:
            _, newlogprob, entropy, newvalue, aux_logits = agent.get_action_and_value(
                batch["obs"][idx], batch["dest_masks"][idx], batch["facing_masks"][idx],
                batch["actions"][idx],
                target_mask=batch["target_masks"][idx] if agent_firing else None,
                mode_mask=batch["mode_masks"][idx] if jump_action else None,
                return_aux=True, aux_valid=batch["aux_valid"][idx])
            aux_c, acc_c, n_c = aux_enemy_loss(
                aux_logits, batch["aux_target"][idx], batch["aux_valid"][idx])
            n_c = int(n_c)
            with torch.no_grad():
                aux_sum = aux_sum + aux_c * n_c
                acc_sum = acc_sum + acc_c * n_c
                aux_seen += n_c
                # NLL of a uniform guess over the masked set: the
                # "knows nothing" reference for aux_loss.
                n_mask = (aux_logits > -1e7).sum(1).clamp(min=1).float()
                v = batch["aux_valid"][idx]
                uniform_num = uniform_num + (torch.log(n_mask) * v).sum()
                uniform_den = uniform_den + v.sum()
        else:
            _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                batch["obs"][idx], batch["dest_masks"][idx], batch["facing_masks"][idx],
                batch["actions"][idx],
                target_mask=batch["target_masks"][idx] if agent_firing else None,
                mode_mask=batch["mode_masks"][idx] if jump_action else None)
        logratio = newlogprob - batch["logprobs"][idx]
        ratio = logratio.exp()

        with torch.no_grad():
            kl_sum = kl_sum + ((ratio - 1) - logratio).sum()
            clip_sum = clip_sum + ((ratio - 1.0).abs() > cfg.clip_coef).float().sum()

        # Policy Loss
        pg_loss1 = -mb_advantages * ratio
        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
        pg_c = torch.max(pg_loss1, pg_loss2).sum()

        # Value Loss
        newvalue = newvalue.view(-1)
        if cfg.clip_vloss:
            v_loss_unclipped = (newvalue - batch["returns"][idx]) ** 2
            v_clipped = batch["values"][idx] + torch.clamp(
                newvalue - batch["values"][idx],
                -cfg.clip_coef,
                cfg.clip_coef,
            )
            v_loss_clipped = (v_clipped - batch["returns"][idx]) ** 2
            v_c = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).sum()
        else:
            v_c = 0.5 * ((newvalue - batch["returns"][idx]) ** 2).sum()

        # Entropy Bonus
        ent_c = entropy.sum()

        # Combined Loss: sums over the chunk, divided by the whole minibatch
        loss = (pg_c - ent_coef * ent_c + cfg.vf_coef * v_c) / n_mb
        if n_c > 0:
            # Auxiliary enemy-position prediction: shapes the shared encoder;
            # the head itself is unused when acting. aux_c is this chunk's
            # mean over its n_c valid samples; n_c / n_aux turns it into the
            # chunk's share of the minibatch mean.
            loss = loss + cfg.aux_enemy_coef * aux_c * (n_c / n_aux)
        loss.backward()

        pg_sum = pg_sum + pg_c.detach()
        v_sum = v_sum + v_c.detach()
        ent_sum = ent_sum + ent_c.detach()

    if aux_seen != n_aux:
        raise RuntimeError(f"auxiliary head: {aux_seen} valid samples in the chunks, "
                           f"{n_aux} counted up front")
    aux_stats = None
    if n_aux > 0:
        aux_stats = {"loss": float(aux_sum) / n_aux, "acc": float(acc_sum) / n_aux,
                     "uniform_nll": float(uniform_num) / max(float(uniform_den), 1), "n": n_aux}
    return {"pg_loss": pg_sum / n_mb, "v_loss": v_sum / n_mb, "entropy_loss": ent_sum / n_mb,
            "approx_kl": kl_sum / n_mb, "clipfrac": clip_sum / n_mb, "aux": aux_stats}


# Mapping from CLI arg names to config field names.
# Only entries where the names differ need to be listed;
# matching names are handled automatically.
_CLI_TO_CONFIG_RENAMES = {
    "port_base": "rl_port",
    "megamek_dir": "megamek_dir",
}

# CLI args that are session-specific and NOT backed by config.
_SESSION_ONLY = {"config", "resume"}


def parse_args():
    parser = argparse.ArgumentParser(description="PPO training for MegaMek")

    # Session-only args (never saved to config)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)

    # All config-backed args: default=None so we detect CLI overrides
    parser.add_argument("--backend", type=str, default=None, choices=["java", "sim"])
    parser.add_argument("--megamek-dir", type=str, default=None)
    parser.add_argument("--port-base", type=int, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=None, nargs="?", const=True)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--stagger-delay", type=float, default=None,
                        help="Seconds between each env startup (0 to disable)")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--num-minibatches", type=int, default=None)
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=None, nargs="?", const=True)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--clip-coef", type=float, default=None)
    parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=None, nargs="?", const=True)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--vf-coef", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)

    args = parser.parse_args()

    # Collect CLI overrides (non-None, non-session values) for re-application
    cli_overrides = {}
    for cli_key, cli_val in vars(args).items():
        if cli_key in _SESSION_ONLY or cli_val is None:
            continue
        config_key = _CLI_TO_CONFIG_RENAMES.get(cli_key, cli_key)
        cli_overrides[config_key] = cli_val

    # Load base config
    cfg = MegaMekConfig.load(args.config) if args.config else MegaMekConfig()

    # Apply CLI overrides
    for config_key, cli_val in cli_overrides.items():
        if hasattr(cfg, config_key):
            setattr(cfg, config_key, cli_val)

    return cfg, args, cli_overrides


_shutting_down = False

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg, args, cli_overrides = parse_args()

    # Load checkpoint early if resuming (needed for config and run_name)
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, map_location="cpu")
        # Legacy checkpoints were trained with a NormalizeObservation wrapper
        # (per-element running whitening) that has since been removed. Resuming
        # one would feed the network a different observation distribution than
        # it was trained on, so refuse rather than silently corrupt the run.
        if "obs_rms" in checkpoint:
            raise SystemExit(
                "Checkpoint was trained with the removed NormalizeObservation "
                "wrapper (contains obs_rms); resuming it against raw observations "
                "would mismatch the trained input distribution. Start a fresh run."
            )
        # Use checkpoint config as base if no --config was explicitly provided
        if not args.config:
            # Filter out keys not in MegaMekConfig (e.g. critic_obs_size)
            cfg = MegaMekConfig.from_saved(checkpoint["config"])
            # Re-apply CLI overrides on top of checkpoint config
            for config_key, cli_val in cli_overrides.items():
                if hasattr(cfg, config_key):
                    setattr(cfg, config_key, cli_val)

    if cfg.action_space_type != "hierarchical":
        raise SystemExit("action_space_type 'flat' is a Java-env-only mode (the validation "
                         "collector's); the flat agent was removed on 2026-12-06")
    if getattr(cfg, "predicted_reply_ablate", "none") != "none":
        raise SystemExit("predicted_reply_ablate is an eval-only diagnostic (docs/experiments/"
                         "2026-12-07-pred-ablate.md): a policy must not train on an ablated block")
    if getattr(cfg, "princess_reply_ablate", "none") != "none":
        raise SystemExit("princess_reply_ablate is an eval-only diagnostic (docs/experiments/"
                         "2026-12-09-oracle-ablate.md): a policy must not train on an ablated block")

    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = batch_size // cfg.num_minibatches
    layout_error = minibatch_layout_error(batch_size, cfg.num_minibatches)
    if layout_error:
        raise SystemExit(layout_error)

    if cfg.seed is None:
        cfg.seed = int(np.random.default_rng().integers(0, 2**31))
    # The first update this session plays: a resumed run seeds the trainer and
    # its env streams from it, so it does not replay the fresh run's draws.
    first_update = checkpoint["update"] + 1 if checkpoint is not None else 1
    seed_this_session = trainer_seed(cfg.seed, first_update)
    random.seed(seed_this_session)
    np.random.seed(seed_this_session)
    torch.manual_seed(seed_this_session)
    torch.backends.cudnn.deterministic = cfg.cuda

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.cuda else "cpu")

    # Env vars above cap this process at 1 intra-op thread; give the main
    # process more (workers keep the 1-thread cap from the env vars). Solo
    # CPU training gets half the cores; train_queue.py divides that among
    # its lanes via MEGAMEK_TORCH_THREADS (megamek_gym/resources.py).
    torch_threads = resources.torch_threads(device.type)
    torch.set_num_threads(torch_threads)
    # Samples per forward/backward pass inside a PPO minibatch (0 = the whole
    # minibatch); a machine knob like the thread cap (megamek_gym/resources.py).
    update_chunk = resources.update_chunk(device.type)
    keep_checkpoints = checkpoints.keep_checkpoints()  # 0 = keep all (megamek_gym/checkpoints.py)

    # Reuse original run directory when resuming
    if checkpoint is not None:
        run_name = checkpoint.get("run_name", Path(args.resume).parent.parent.name)
    else:
        run_name = run_records.create_run_dir(f"{cfg.exp_name}__{cfg.seed}")

    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(
        [f"|{key}|{value}|" for key, value in dataclasses.asdict(cfg).items()]
    ))

    # Save resolved config for reproducibility
    os.makedirs(f"runs/{run_name}", exist_ok=True)
    cfg.save(f"runs/{run_name}/config.yaml")

    resume_info = None
    if checkpoint is not None:
        resume_info = {
            "from_checkpoint": args.resume,
            "from_run": checkpoint.get("run_name"),
            "at_global_step": checkpoint.get("global_step"),
        }
    run_records.create_record(
        f"runs/{run_name}", cfg,
        argv=sys.argv,
        cli_overrides=cli_overrides,
        git=run_records.collect_git(cfg.megamek_dir),
        resume_info=resume_info,
        queue_info=run_records.queue_info_from_env(),
    )
    run_records.update_record(
        f"runs/{run_name}",
        resources={"device": device.type, "torch_threads": torch_threads,
                   "update_chunk": update_chunk,
                   "gc_tuning": cfg.backend == "sim" and resources.gc_tuning_enabled(),
                   "cpu_count": os.cpu_count(), "keep_checkpoints": keep_checkpoints},
    )
    if cfg.backend == "sim":
        # which deployment zones the run trains on (exclude_passive_opponent_starts
        # changed them on some pairings, 2026-11-25), per board
        from megamek_gym.sim.env import MegaMekSimEnv
        run_records.update_record(f"runs/{run_name}",
                                  deploy_zones=MegaMekSimEnv.zone_summary_for_config(cfg),
                                  pathfind=run_records.pathfind_info())
        # MEGAMEK_EXPECT_COMPILED_PATHFIND=1 (the box): the Python body here is a
        # crashed run, not a slow one with a warning in its log
        from megamek_gym.sim import movement
        try:
            movement.require_compiled_if_expected()
        except SystemExit as exc:
            run_records.finalize_record(f"runs/{run_name}", "crashed", error=str(exc))
            raise

    # Resolve classpath once in the main process before spawning workers.
    # Workers read from the cached file, avoiding concurrent Gradle races.
    if cfg.backend != "sim":
        from megamek_gym.java_process import JavaProcess
        JavaProcess.warmup_classpath(cfg.megamek_dir)

    # Every RNG of the env workers comes from the config seed (game dice,
    # deployment / side swap, opponent_move_epsilon picks; Princess has no
    # random key of her own), so a run is a deterministic function of its config.
    envs = gym.vector.AsyncVectorEnv(
      [make_env(i, cfg, env_stream_seed(cfg.seed, i, first_update)) for i in range(cfg.num_envs)],
      autoreset_mode="SameStep",
    )

    # Signal handler to ensure cleanup on Ctrl+C / external kill
    def _shutdown_handler(signum, frame):
        global _shutting_down
        if _shutting_down:
            return  # Avoid re-entrancy
        _shutting_down = True
        print(f"\nCaught signal {signum}, shutting down envs...")
        run_records.finalize_record(f"runs/{run_name}", "aborted")
        envs.close()
        writer.close()
        sys.exit(1)

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    try:  # try/finally to guarantee envs.close() on any exception

        agent_firing = cfg.firing_mode == "agent_target"
        obs_size = envs.single_observation_space.shape[0]

        aux_enemy = cfg.aux_enemy_coef > 0
        pred_reply = bool(cfg.predicted_reply_channels)
        bw = cfg.resolved_board_width
        bh = cfg.resolved_board_height
        agent_kwargs = spatial_agent_kwargs(dataclasses.asdict(cfg))
        cnn_ch = agent_kwargs["cnn_channels"]
        agent = SpatialHierarchicalAgent(board_h=bh, board_w=bw, **agent_kwargs).to(device)
        optimizer = optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)

        if checkpoint is not None:
            agent.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            # Move optimizer state to correct device
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
            global_step = checkpoint["global_step"]
            start_update = checkpoint["update"] + 1
            total_games = checkpoint.get("total_games", 0)
            total_wins = checkpoint.get("total_wins", 0)
            total_losses = checkpoint.get("total_losses", 0)
            total_draws = checkpoint.get("total_draws", 0)
            total_crashes = checkpoint.get("total_crashes", 0)
            total_early_terms = checkpoint.get("total_early_terms", 0)
            print(f"Resumed from {args.resume} at update {start_update}, global_step {global_step}")
            print(f"  Restored stats: {total_games} games (W:{total_wins} L:{total_losses} D:{total_draws} C:{total_crashes} E:{total_early_terms})")
        else:
            start_update = 1

        # Initialize Rollout
        obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs) + envs.single_observation_space.shape).to(device)
        logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs)).to(device)
        rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs)).to(device)
        dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs)).to(device)
        values_buf = torch.zeros((cfg.num_steps, cfg.num_envs)).to(device)

        from megamek_gym.observation import MAX_OPPONENTS
        n_fire_targets = MAX_OPPONENTS + 1
        jump_action = cfg.jump_mode == "action"
        n_action_dims = 2  # dest + facing
        if jump_action:
            n_action_dims += 1  # mode
        if agent_firing:
            n_action_dims += 1  # target
        actions_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_action_dims), dtype=torch.long).to(device)
        n_dest_slots = bh * bw
        dest_masks_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_dest_slots), dtype=torch.bool).to(device)
        if jump_action:
            mode_masks_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_dest_slots, 2), dtype=torch.bool).to(device)
            facing_masks_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_dest_slots, 2, 6), dtype=torch.bool).to(device)
        else:
            facing_masks_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_dest_slots, 6), dtype=torch.bool).to(device)
        if agent_firing:
            target_masks_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_dest_slots, n_fire_targets), dtype=torch.bool).to(device)
        if aux_enemy:
            # Enemy hex at the firing phase of each step (supervised target
            # of the auxiliary head) and whether the step has one.
            aux_target_buf = torch.full((cfg.num_steps, cfg.num_envs), -1, dtype=torch.long).to(device)
            aux_valid_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.bool).to(device)

        # Start
        start_time = time.time()
        resume_step_offset = checkpoint["global_step"] if checkpoint is not None else 0
        if checkpoint is None:
            global_step = 0

        next_obs, info = envs.reset()

        next_obs = torch.Tensor(next_obs).to(device)
        next_done = torch.zeros(cfg.num_envs).to(device)
        next_dest_mask = torch.tensor(np.array(info["action_mask"]["dest_mask"])).to(device)
        next_facing_mask = torch.tensor(np.array(info["action_mask"]["facing_mask"])).to(device)
        if jump_action:
            next_mode_mask = torch.tensor(np.array(info["action_mask"]["mode_mask"])).to(device)
        if agent_firing:
            next_target_mask = torch.tensor(np.array(info["action_mask"]["target_mask"])).to(device)
        num_updates = cfg.total_timesteps // batch_size

        # Instantiated after reset so worker processes (and JVMs) exist and
        # their CPU counters get primed for the first update's sample.
        telemetry = SystemTelemetry(device)

        print(f"\n{'='*60}")
        print(f"  PPO Training — {cfg.exp_name}")
        print(f"  Backend: {cfg.backend} | Device: {device} | Envs: {cfg.num_envs} | Stagger: {cfg.stagger_delay}s")
        n_params = sum(p.numel() for p in agent.parameters())
        action_dims_desc = [str(n_dest_slots)]
        if jump_action:
            action_dims_desc.append("2")
        action_dims_desc.append("6")
        if agent_firing:
            action_dims_desc.append(str(n_fire_targets))
        action_desc = f"MultiDiscrete([{', '.join(action_dims_desc)}])"
        print(f"  Obs: {obs_size} (CNN: {cnn_ch}ch) | Action: {action_desc} | Hidden: {cfg.hidden_size} | Params: {n_params:,}")
        print(f"  Timesteps: {cfg.total_timesteps:,} | Updates: {num_updates}")
        print(f"  Batch: {batch_size} | Minibatch: {minibatch_size}"
              f" | Update chunk: {update_chunk if update_chunk > 0 else 'whole minibatch'}")
        ent_desc = (f"{cfg.ent_coef}" if cfg.ent_coef_end is None else
                    f"{cfg.ent_coef} -> {cfg.ent_coef_end} from {cfg.ent_anneal_start:.0%}")
        print(f"  LR: {cfg.learning_rate} | Ent: {ent_desc} | Gamma: {cfg.gamma}")
        print(f"  Config: runs/{run_name}/config.yaml")
        if cfg.backend == "sim":
            print("  Backend: Python sim (no JVM)")
        else:
            print("  Java logs:")
            for i in range(cfg.num_envs):
                port = cfg.rl_port + i
                print(f"    env {i}: {cfg.megamek_dir}/rl_java_{port}.log")
        print(f"{'='*60}\n")

        recent_returns = []
        recent_wins, recent_losses, recent_draws, recent_rounds = [], [], [], []
        rolling_outcomes = deque(maxlen=50)  # 1=win, 0=loss/draw for rolling win%
        board_outcomes: dict[str, deque] = {}  # board_pool only: per-board rolling outcomes (1/0/-1)
        # Per-component episodic return sums (from info["reward_components"]) for
        # the rolling win-loss share metric: |WinLoss| / sum(|component|).
        rolling_components = deque(maxlen=50)
        if checkpoint is not None and "rolling_outcomes" in checkpoint:
            rolling_outcomes.extend(checkpoint["rolling_outcomes"])
        recent_lengths = []
        if checkpoint is None:
            total_games, total_wins, total_losses, total_draws, total_crashes, total_early_terms = 0, 0, 0, 0, 0, 0
        rollout_n_legal = []
        rollout_n_dest = []
        # Final-window means of the per-update scalars close-outs read, kept in
        # run.json (`scalar_summary`) by the heartbeat; read-only copies of the
        # values logged to TensorBoard.
        scalar_window = run_records.ScalarWindow()

        def log_update_scalar(tag, value):
            writer.add_scalar(tag, value, global_step)
            scalar_window.add(tag, value, update)

        def write_checkpoint(update, global_step, sps):
            """Save step_<global_step>.pt + latest.pt, prune, and record progress in run.json."""
            os.makedirs(f"runs/{run_name}/checkpoints", exist_ok=True)
            cfg_dict = dataclasses.asdict(cfg)
            save_checkpoint = {
                "model": agent.state_dict(),
                "optimizer": optimizer.state_dict(),
                "global_step": global_step,
                "update": update,
                "config": cfg_dict,
                "run_name": run_name,
                "total_games": total_games,
                "total_wins": total_wins,
                "total_losses": total_losses,
                "total_draws": total_draws,
                "total_crashes": total_crashes,
                "total_early_terms": total_early_terms,
                "rolling_outcomes": list(rolling_outcomes),
            }
            torch.save(save_checkpoint, f"runs/{run_name}/checkpoints/step_{global_step}.pt")
            torch.save(save_checkpoint, f"runs/{run_name}/checkpoints/latest.pt")
            checkpoints.prune_checkpoints(f"runs/{run_name}/checkpoints", keep_checkpoints)
            run_records.update_record(
                f"runs/{run_name}",
                progress={
                    "global_step": global_step,
                    "update": update,
                    "total_timesteps": cfg.total_timesteps,
                    "last_checkpoint": f"checkpoints/step_{global_step}.pt",
                    "last_checkpoint_at": run_records.now_iso(),
                },
                metrics={
                    **run_records.metrics_from_checkpoint(save_checkpoint),
                    "sps": sps,
                    "elapsed_seconds": round(time.time() - start_time, 1),
                },
            )
            return save_checkpoint

        for update in range(start_update, num_updates + 1):

            if cfg.anneal_lr:
                frac = 1.0 - (update - 1) / num_updates
                optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

            if cfg.shaping_anneal_start < 1.0:
                # Linear decay of every non-WinLoss reward weight to 0 at the
                # end of training; the envs' CompositeReward applies it.
                shaping_scale = shaping_anneal_scale((update - 1) / num_updates,
                                                     cfg.shaping_anneal_start)
                envs.call("set_shaping_scale", shaping_scale)
                writer.add_scalar("charts/shaping_scale", shaping_scale, global_step)

            if cfg.no_contact_fade_start < 1.0:
                # The no-contact cost's own fade (D-030): its weight alone,
                # 1 -> 0 between no_contact_fade_start and _end
                nc_scale = no_contact_fade_scale((update - 1) / num_updates,
                                                 cfg.no_contact_fade_start, cfg.no_contact_fade_end)
                envs.call("set_no_contact_scale", nc_scale)
                writer.add_scalar("charts/no_contact_scale", nc_scale, global_step)

            ent_coef = ent_coef_at(cfg, update, num_updates)
            if cfg.ent_coef_end is not None:
                writer.add_scalar("charts/ent_coef", ent_coef, global_step)

            t_rollout_start = time.time()
            episodes_this_rollout = 0

            pred_hits = pred_valid = 0

            for step in range(0, cfg.num_steps):
                if step % 16 == 0:
                    print(f"  rollout {update}: step {step}/{cfg.num_steps}", flush=True)
                global_step += cfg.num_envs
                obs_buf[step] = next_obs
                dones_buf[step] = next_done

                dest_masks_buf[step] = next_dest_mask
                facing_masks_buf[step] = next_facing_mask
                if jump_action:
                    mode_masks_buf[step] = next_mode_mask
                if agent_firing:
                    target_masks_buf[step] = next_target_mask

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(
                        next_obs, next_dest_mask, next_facing_mask,
                        target_mask=next_target_mask if agent_firing else None,
                        mode_mask=next_mode_mask if jump_action else None)
                    values_buf[step] = value.flatten()

                actions_buf[step] = action
                logprobs_buf[step] = logprob

                next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
                done = np.logical_or(terminated, truncated)
                rewards_buf[step] = torch.tensor(reward).to(device)
                next_obs = torch.Tensor(next_obs).to(device)
                next_done = torch.Tensor(done).to(device)
                next_dest_mask = torch.tensor(np.array(info["action_mask"]["dest_mask"])).to(device)
                next_facing_mask = torch.tensor(np.array(info["action_mask"]["facing_mask"])).to(device)
                if jump_action:
                    next_mode_mask = torch.tensor(np.array(info["action_mask"]["mode_mask"])).to(device)
                if agent_firing:
                    next_target_mask = torch.tensor(np.array(info["action_mask"]["target_mask"])).to(device)
                if aux_enemy:
                    aux_t, aux_v = aux_targets_from_info(info, cfg.num_envs)
                    aux_target_buf[step] = torch.as_tensor(aux_t).to(device)
                    aux_valid_buf[step] = torch.as_tensor(aux_v).to(device)
                if pred_reply:
                    p_hit, p_valid = pred_hits_from_info(info, cfg.num_envs)
                    pred_hits += int((p_hit.astype(bool) & p_valid).sum())
                    pred_valid += int(p_valid.sum())
                rollout_n_legal.extend(info["n_legal_moves"])
                rollout_n_dest.extend(info["n_destinations"])

                # Log episode completions (SameStep autoreset mode)
                if "final_info" in info and "_final_info" in info:
                    final_info = info["final_info"]
                    final_mask = info["_final_info"]
                    for i in range(cfg.num_envs):
                        if not final_mask[i]:
                            continue
                        # Extract per-env episode stats
                        ep_data = final_info.get("episode", {})
                        ep_return = float(ep_data.get("r", [0])[i]) if "r" in ep_data else 0.0
                        ep_len = int(ep_data.get("l", [0])[i]) if "l" in ep_data else 0
                        outcome = int(final_info.get("game_outcome", np.zeros(cfg.num_envs))[i])
                        rounds = int(final_info.get("game_rounds", np.zeros(cfg.num_envs))[i])

                        recent_returns.append(ep_return)
                        recent_lengths.append(ep_len)
                        recent_rounds.append(rounds)

                        crashed = int(final_info.get("java_crash", np.zeros(cfg.num_envs))[i]) == 1
                        early_termed = int(final_info.get("early_termination", np.zeros(cfg.num_envs))[i]) == 1

                        episodes_this_rollout += 1
                        total_games += 1
                        if early_termed:
                            total_early_terms += 1
                        if crashed:
                            total_crashes += 1
                            outcome_str = "CRASH"
                        elif outcome == 1:
                            total_wins += 1
                            recent_wins.append(1)
                            outcome_str = "WIN"
                        elif outcome == -1:
                            total_losses += 1
                            recent_losses.append(1)
                            outcome_str = "LOSS"
                        else:
                            total_draws += 1
                            recent_draws.append(1)
                            outcome_str = "DRAW"

                        print(f"  episode done: return={ep_return:.2f}, len={ep_len}, rounds={rounds}, outcome={outcome_str}")
                        writer.add_scalar("charts/episodic_return", ep_return, global_step)
                        writer.add_scalar("charts/episodic_length", ep_len, global_step)
                        # Reward decomposition: per-component episodic sums (sim backend)
                        comp = final_info.get("reward_components")
                        if isinstance(comp, dict) and comp:
                            # Skip the "_<name>" presence masks the vector env adds
                            ep_comp = {k: float(v[i]) for k, v in comp.items()
                                       if not k.startswith("_")}
                            for k, v in ep_comp.items():
                                writer.add_scalar(f"reward/{k}", v, global_step)
                            win_loss = ep_comp.get("WinLossReward", 0.0)
                            writer.add_scalar("reward/shaping_total",
                                              sum(ep_comp.values()) - win_loss, global_step)
                            rolling_components.append(ep_comp)
                            abs_total = sum(sum(abs(v) for v in c.values()) for c in rolling_components)
                            if abs_total > 0:
                                abs_wl = sum(abs(c.get("WinLossReward", 0.0)) for c in rolling_components)
                                writer.add_scalar("reward/win_loss_share", abs_wl / abs_total, global_step)
                        writer.add_scalar("charts/game_outcome", outcome, global_step)
                        writer.add_scalar("charts/game_rounds", rounds, global_step)
                        if not crashed:
                            rolling_outcomes.append(1 if outcome == 1 else 0)
                            if cfg.board_pool:
                                tag = board_tag(cfg.board_for_env(i))
                                per_board = board_outcomes.setdefault(tag, deque(maxlen=100))
                                per_board.append(outcome)
                                if len(per_board) >= 10:
                                    n = len(per_board)
                                    writer.add_scalar(f"boards/{tag}/rolling_win_pct",
                                                      sum(o == 1 for o in per_board) / n * 100, global_step)
                                    writer.add_scalar(f"boards/{tag}/rolling_draw_pct",
                                                      sum(o == 0 for o in per_board) / n * 100, global_step)
                        if len(rolling_outcomes) >= 10:
                            writer.add_scalar("charts/rolling_win_pct",
                                              sum(rolling_outcomes) / len(rolling_outcomes) * 100,
                                              global_step)
                        if total_games > 0:
                            writer.add_scalar("charts/win_rate", total_wins / total_games, global_step)
                        if crashed:
                            writer.add_scalar("charts/java_crashes", total_crashes, global_step)
                        if early_termed:
                            writer.add_scalar("charts/early_terminations", total_early_terms, global_step)

            t_rollout_end = time.time()

            # GAE
            with torch.no_grad():
                next_value = agent.get_value(next_obs).reshape(1, -1)
                advantages = torch.zeros_like(rewards_buf).to(device)
                lastgaelam = 0
                for t in reversed(range(cfg.num_steps)):
                    if t == cfg.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buf[t + 1]
                        nextvalues = values_buf[t + 1]
                    delta = rewards_buf[t] + cfg.gamma * nextvalues * nextnonterminal - values_buf[t]
                    advantages[t] = lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values_buf

            b_obs = obs_buf.reshape((-1,) + envs.single_observation_space.shape)
            b_logprobs = logprobs_buf.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)

            b_actions = actions_buf.reshape(-1, n_action_dims)
            b_dest_masks = dest_masks_buf.reshape(-1, n_dest_slots)
            if jump_action:
                b_mode_masks = mode_masks_buf.reshape(-1, n_dest_slots, 2)
                b_facing_masks = facing_masks_buf.reshape(-1, n_dest_slots, 2, 6)
            else:
                b_facing_masks = facing_masks_buf.reshape(-1, n_dest_slots, 6)
            if agent_firing:
                b_target_masks = target_masks_buf.reshape(-1, n_dest_slots, n_fire_targets)
            if aux_enemy:
                b_aux_target = aux_target_buf.reshape(-1)
                b_aux_valid = aux_valid_buf.reshape(-1)

            # Training
            b_inds = np.arange(batch_size)
            clipfracs = []
            grad_norms = []
            policy_grad_norms = []
            value_grad_norms = []
            aux_grad_norms = []
            aux_losses, aux_accs, aux_uniform = [], [], []
            # Per-minibatch loss statistics of this update (every epoch); the
            # losses/* scalars log their means, as clipfrac and the gradient
            # norms. The target_kl stop below still reads the last minibatch's
            # approx_kl (CleanRL's rule).
            pg_losses, v_losses, entropy_losses, approx_kls = [], [], [], []
            batch = {"obs": b_obs, "logprobs": b_logprobs, "advantages": b_advantages,
                     "returns": b_returns, "values": b_values, "actions": b_actions}
            batch.update(dest_masks=b_dest_masks, facing_masks=b_facing_masks)
            if jump_action:
                batch["mode_masks"] = b_mode_masks
            if agent_firing:
                batch["target_masks"] = b_target_masks
            if aux_enemy:
                batch.update(aux_target=b_aux_target, aux_valid=b_aux_valid)
            for epoch in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    end = start + minibatch_size
                    mb_inds = b_inds[start:end]
                    optimizer.zero_grad()
                    stats = ppo_minibatch_backward(
                        agent, cfg, batch, mb_inds, update_chunk,
                        aux_enemy=aux_enemy, agent_firing=agent_firing,
                        jump_action=jump_action, ent_coef=ent_coef)
                    pg_loss, v_loss, entropy_loss = stats["pg_loss"], stats["v_loss"], stats["entropy_loss"]
                    approx_kl = stats["approx_kl"]
                    clipfracs += [stats["clipfrac"].item()]
                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())
                    entropy_losses.append(entropy_loss.item())
                    approx_kls.append(approx_kl.item())
                    if stats["aux"]:
                        aux_losses.append(stats["aux"]["loss"])
                        aux_accs.append(stats["aux"]["acc"])
                        aux_uniform.append(stats["aux"]["uniform_nll"])

                    # Per-network gradient norms (before clipping)
                    policy_grads = [p.grad for n, p in agent.named_parameters()
                                    if p.grad is not None and not n.startswith(("critic", "aux_head"))]
                    value_grads = [p.grad for n, p in agent.named_parameters() if p.grad is not None and n.startswith("critic")]
                    aux_grads = [p.grad for n, p in agent.named_parameters() if p.grad is not None and n.startswith("aux_head")]
                    policy_grad_norms.append(torch.norm(torch.stack([torch.norm(g) for g in policy_grads])).item())
                    value_grad_norms.append(torch.norm(torch.stack([torch.norm(g) for g in value_grads])).item())
                    if aux_grads:
                        aux_grad_norms.append(torch.norm(torch.stack([torch.norm(g) for g in aux_grads])).item())

                    grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    grad_norms.append(grad_norm.item())
                    optimizer.step()

                if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                    break

            t_train_end = time.time()

            y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

            rollout_s = t_rollout_end - t_rollout_start
            train_s = t_train_end - t_rollout_end

            log_update_scalar("charts/reward_mean", rewards_buf.mean().item())
            writer.add_scalar("charts/reward_std", rewards_buf.std().item(), global_step)
            log_update_scalar("charts/value_mean", values_buf.mean().item())
            writer.add_scalar("charts/value_std", values_buf.std().item(), global_step)
            log_update_scalar("charts/return_mean", b_returns.mean().item())
            writer.add_scalar("charts/return_std", b_returns.std().item(), global_step)
            writer.add_scalar("timing/rollout_seconds", rollout_s, global_step)
            writer.add_scalar("timing/train_seconds", train_s, global_step)
            writer.add_scalar("timing/episodes_per_rollout", episodes_this_rollout, global_step)
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            session_steps = global_step - resume_step_offset
            writer.add_scalar("charts/SPS", int(session_steps / (time.time() - start_time)), global_step)
            log_update_scalar("losses/value_loss", np.mean(v_losses))
            log_update_scalar("losses/policy_loss", np.mean(pg_losses))
            log_update_scalar("losses/entropy", np.mean(entropy_losses))
            log_update_scalar("losses/approx_kl", np.mean(approx_kls))
            log_update_scalar("losses/clipfrac", np.mean(clipfracs))
            log_update_scalar("losses/explained_variance", explained_var)
            mean_grad_norm = np.mean(grad_norms)
            writer.add_scalar("debug/grad_norm_total", mean_grad_norm, global_step)
            writer.add_scalar("debug/grad_norm_policy", np.mean(policy_grad_norms), global_step)
            writer.add_scalar("debug/grad_norm_value", np.mean(value_grad_norms), global_step)
            if pred_reply and pred_valid:
                log_update_scalar("charts/pred_reply_acc", pred_hits / pred_valid)
            if aux_enemy:
                log_update_scalar("charts/aux_valid_frac", aux_valid_buf.float().mean().item())
                if aux_losses:
                    log_update_scalar("losses/aux_loss", np.mean(aux_losses))
                    log_update_scalar("losses/aux_acc", np.mean(aux_accs))
                    log_update_scalar("losses/aux_uniform_nll", np.mean(aux_uniform))
                if aux_grad_norms:
                    writer.add_scalar("debug/grad_norm_aux", np.mean(aux_grad_norms), global_step)

            for sys_warning in telemetry.log(writer, global_step):
                print(f"  WARNING: {sys_warning}")

            legal_mean = int(np.mean(rollout_n_legal)) if rollout_n_legal else 0
            legal_max = int(np.max(rollout_n_legal)) if rollout_n_legal else 0
            if rollout_n_legal:
                writer.add_scalar("charts/n_legal_moves_mean", np.mean(rollout_n_legal), global_step)
                writer.add_scalar("charts/n_legal_moves_max", np.max(rollout_n_legal), global_step)
                writer.add_scalar("charts/n_legal_moves_min", np.min(rollout_n_legal), global_step)
            dest_mean = int(np.mean(rollout_n_dest)) if rollout_n_dest else 0
            dest_max = int(np.max(rollout_n_dest)) if rollout_n_dest else 0
            if rollout_n_dest:
                writer.add_scalar("charts/n_destinations_mean", np.mean(rollout_n_dest), global_step)
                writer.add_scalar("charts/n_destinations_max", np.max(rollout_n_dest), global_step)
                writer.add_scalar("charts/n_destinations_min", np.min(rollout_n_dest), global_step)
            rollout_n_legal.clear()
            rollout_n_dest.clear()

            elapsed = time.time() - start_time
            sps = int(session_steps / elapsed)
            updates_done = update - start_update + 1
            eta_seconds = elapsed / updates_done * (num_updates - update)
            pct = 100.0 * update / num_updates
            # Heartbeat: live progress + tallies into run.json every update so
            # `experiments.py status` can report pct / ETA / stalls without
            # parsing logs. Checkpoint metadata is added at save time below.
            run_records.update_record(
                f"runs/{run_name}",
                progress=run_records.live_progress(
                    global_step=global_step, update=update, num_updates=num_updates,
                    start_update=start_update, elapsed=elapsed, sps=sps,
                    update_seconds=rollout_s + train_s),
                metrics={
                    "total_games": total_games,
                    "total_wins": total_wins,
                    "total_losses": total_losses,
                    "total_draws": total_draws,
                    "total_crashes": total_crashes,
                    "total_early_terms": total_early_terms,
                    "win_rate": round(total_wins / total_games * 100, 1) if total_games else None,
                    "rolling_win_pct": (round(sum(rolling_outcomes) / len(rolling_outcomes) * 100, 1)
                                        if len(rolling_outcomes) >= 10 else None),
                    "sps": sps,
                    "elapsed_seconds": round(elapsed, 1),
                },
                scalar_summary=scalar_window.summary(),
            )
            print(
                f"[update {update}/{num_updates} | {pct:.1f}% | ETA {fmt_time(eta_seconds)}]"
                f" SPS={sps}"
                f" | pg={np.mean(pg_losses):.4f} vf={np.mean(v_losses):.4f} ent={np.mean(entropy_losses):.3f}"
                f" | kl={np.mean(approx_kls):.4f} clip={np.mean(clipfracs):.3f} gn={mean_grad_norm:.3f}"
                f" | ev={explained_var:.4f}"
                f"{f' | aux={np.mean(aux_losses):.3f} acc={np.mean(aux_accs):.3f}' if aux_losses else ''}"
                f" | legal={legal_mean}/{legal_max}"
                f" dest={dest_mean}/{dest_max}"
                f" | rollout={rollout_s:.1f}s train={train_s:.1f}s episodes={episodes_this_rollout}"
            )

            # Checkpointing
            if update % cfg.save_interval == 0:
                save_checkpoint = write_checkpoint(update, global_step, sps)
                summary_start = max(start_update, update - cfg.save_interval + 1)
                n_recent = len(recent_returns)
                n_recent_w = len(recent_wins)
                n_recent_l = len(recent_losses)
                n_recent_d = len(recent_draws)
                recent_wr = n_recent_w / n_recent * 100 if n_recent > 0 else 0
                cum_wr = total_wins / total_games * 100 if total_games > 0 else 0

                print(f"\n--- Summary (updates {summary_start}-{update}) ---")
                if recent_returns:
                    print(f"  Episodes: {n_recent} (W:{n_recent_w} L:{n_recent_l} D:{n_recent_d} C:{total_crashes} E:{total_early_terms} — {recent_wr:.1f}% win rate)")
                    print(f"  Mean return: {np.mean(recent_returns):.2f} | Mean length: {np.mean(recent_lengths):.0f} | Mean rounds: {np.mean(recent_rounds):.1f}")
                else:
                    print("  Episodes: 0")
                print(f"  Cumulative: {total_games} games (W:{total_wins} L:{total_losses} D:{total_draws} C:{total_crashes} E:{total_early_terms} — {cum_wr:.1f}%)")
                print(f"  Explained variance:  {explained_var:.4f}")
                print(f"  Learning rate:       {optimizer.param_groups[0]['lr']:.2e}")
                print(f"  Elapsed:             {fmt_time(elapsed)}")
                print()
                recent_returns.clear()
                recent_wins.clear()
                recent_losses.clear()
                recent_draws.clear()
                recent_rounds.clear()
                recent_lengths.clear()

        if num_updates >= start_update and num_updates % cfg.save_interval != 0:
            # The loop only saves on save_interval boundaries; make sure latest.pt
            # is the final policy, not the last boundary (e.g. update 600 of 616).
            write_checkpoint(num_updates, global_step, sps)

        elapsed = time.time() - start_time
        session_steps = global_step - resume_step_offset
        sps = int(session_steps / elapsed) if elapsed > 0 else 0
        final_wr = total_wins / total_games * 100 if total_games > 0 else 0
        print(f"\nTraining complete. {global_step:,} steps in {fmt_time(elapsed)}. Final SPS: {sps}.")
        print(f"Total games: {total_games} (W:{total_wins} L:{total_losses} D:{total_draws} C:{total_crashes} E:{total_early_terms} — {final_wr:.1f}% win rate)")
        print(f"\n{'='*60}")
        print(f"  Run directory:  runs/{run_name}")
        print(f"  Latest checkpoint: runs/{run_name}/checkpoints/latest.pt")
        print("\n  Resume training:")
        print(f"    poetry run python train_ppo.py --resume runs/{run_name}/checkpoints/latest.pt")
        print("\n  Evaluate:")
        print(f"    poetry run python eval.py --checkpoint runs/{run_name}/checkpoints/latest.pt --num-episodes 10")
        print("\n  TensorBoard:")
        print(f"    poetry run tensorboard --logdir runs/{run_name} --samples_per_plugin=scalars=99999")
        print(f"{'='*60}")

        run_records.finalize_record(f"runs/{run_name}", "completed", metrics={
            "total_games": total_games,
            "total_wins": total_wins,
            "total_losses": total_losses,
            "total_draws": total_draws,
            "total_crashes": total_crashes,
            "total_early_terms": total_early_terms,
            "win_rate": round(final_wr, 1) if total_games > 0 else None,
            "rolling_win_pct": (round(sum(rolling_outcomes) / len(rolling_outcomes) * 100, 1)
                                if len(rolling_outcomes) >= 10 else None),
            "sps": sps,
            "elapsed_seconds": round(elapsed, 1),
        })

    except Exception:
        run_records.finalize_record(f"runs/{run_name}", "crashed",
                                    error=traceback.format_exc()[-2000:])
        raise
    finally:
        writer.close()
        envs.close()
