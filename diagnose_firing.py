"""Diagnose agent firing behavior by running games and collecting statistics.

Compares agent_target firing vs heuristic firing to understand why
agent-controlled firing underperforms.
"""

import argparse
from collections import Counter

import numpy as np
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, OUTCOME_MAP, BOARD_HEIGHT, BOARD_WIDTH, BOARD_CHANNELS
from megamek_gym.checkpoints import load_checkpoint
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv


def load_firing_agent(checkpoint_path, device):
    """Load a SpatialHierarchicalAgent from checkpoint, handling agent_firing."""
    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})
    hidden_size = cfg.get("hidden_size", 512)
    hidden_channels = cfg.get("hidden_channels", 32)
    agent_firing = cfg.get("firing_mode") == "agent_target"

    agent = SpatialHierarchicalAgent(
        board_h=BOARD_HEIGHT, board_w=BOARD_WIDTH,
        hidden_channels=hidden_channels, hidden_size=hidden_size,
        agent_firing=agent_firing,
    ).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()
    return agent, cfg


def select_deterministic(agent, obs, action_mask, device):
    """Deterministic action selection, returns action array + debug info."""
    dest_mask = action_mask["dest_mask"]
    facing_mask = action_mask["facing_mask"]
    target_mask = action_mask.get("target_mask")

    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
    dm_t = torch.tensor(dest_mask, dtype=torch.bool).unsqueeze(0).to(device)
    fm_t = torch.tensor(facing_mask, dtype=torch.bool).unsqueeze(0).to(device)
    tm_t = torch.tensor(target_mask, dtype=torch.bool).unsqueeze(0).to(device) if target_mask is not None else None

    with torch.no_grad():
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
        debug = {"target": None, "target_probs": None, "valid_targets": None}

        if agent.agent_firing and tm_t is not None:
            facing_onehot = torch.nn.functional.one_hot(
                facing, num_classes=6
            ).float()
            target_input = torch.cat(
                [selected_hex_feats, base, facing_onehot], dim=-1
            )
            target_logits = agent.target_head(target_input)
            batch_tm = tm_t[torch.arange(1), dest]
            target_logits_masked = target_logits.masked_fill(~batch_tm, -1e8)
            target = target_logits_masked.argmax(dim=1)
            result.append(target.item())

            # Debug: softmax probs over valid targets
            probs = torch.softmax(target_logits_masked, dim=-1)[0]
            debug["target"] = target.item()
            debug["target_probs"] = probs.cpu().numpy()
            debug["valid_targets"] = batch_tm[0].cpu().numpy()

    return np.array(result), debug


def run_games(checkpoint_path, num_games=30, override_heuristic=False):
    """Run games and collect per-round firing statistics."""
    device = torch.device("cpu")
    agent, cfg_dict = load_firing_agent(checkpoint_path, device)

    # Filter config to valid MegaMekConfig fields, converting None lists
    filtered = {}
    for k, v in cfg_dict.items():
        if not hasattr(MegaMekConfig, k):
            continue
        # opponent_fixed_coords=[None, None] → None
        if k == "opponent_fixed_coords" and isinstance(v, list) and all(x is None for x in v):
            v = None
        filtered[k] = v
    cfg = MegaMekConfig(**filtered)
    if override_heuristic:
        cfg.firing_mode = "heuristic"

    env = MegaMekSimEnv(config=cfg)

    stats = {
        "outcomes": Counter(),
        "target_choices": Counter(),
        "rounds_no_fire": 0,
        "rounds_total": 0,
        "rounds_with_los_to_both": 0,
        "target_when_both_valid": Counter(),  # When both opponents are valid, which does it pick?
        "rl_heat_at_fire": [],  # RL heat when making firing decisions
        "no_fire_but_had_targets": 0,  # Agent chose no_fire when valid targets existed
        "games_by_steps": [],
        "heat_shutdowns": 0,
        "heat_at_shutdown": [],
        "total_rl_damage_dealt": 0,
        "total_rl_damage_taken": 0,
        "rounds_rl_fired_all_weapons": 0,
        "rl_heat_per_round": [],
    }

    for game_idx in range(num_games):
        obs, info = env.reset(seed=game_idx * 7 + 42)
        game = env.unwrapped._game
        episode_return = 0
        prev_heat = 0

        for step in range(200):
            action, debug = select_deterministic(agent, obs, info["action_mask"], device)

            # Record firing stats before step
            if debug["target"] is not None:
                target = debug["target"]
                valid = debug["valid_targets"]
                stats["target_choices"][target] += 1
                stats["rounds_total"] += 1
                stats["rl_heat_at_fire"].append(game.rl_unit.heat)

                # How many opponents are valid targets?
                n_valid_fire = sum(1 for i in range(1, len(valid)) if valid[i])

                if n_valid_fire >= 2:
                    stats["rounds_with_los_to_both"] += 1
                    stats["target_when_both_valid"][target] += 1

                if target == 0:
                    stats["rounds_no_fire"] += 1
                    if n_valid_fire > 0:
                        stats["no_fire_but_had_targets"] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward

            # Track heat after step
            stats["rl_heat_per_round"].append(game.rl_unit.heat)

            if terminated or truncated:
                break

        outcome_code = info.get("game_outcome", 0)
        outcome = OUTCOME_MAP.get(outcome_code, "UNKNOWN")
        stats["outcomes"][outcome] += 1
        stats["games_by_steps"].append(step + 1)

        # Check final state
        if game.rl_unit.shutdown:
            stats["heat_shutdowns"] += 1
            stats["heat_at_shutdown"].append(game.rl_unit.heat)

        # Collect round_log firing data
        for rnd in game.round_log:
            rl_fire = rnd.get("rl_firing", {})
            if rl_fire:
                stats["total_rl_damage_dealt"] += rl_fire.get("total_damage", 0)
            for opp_fire in rnd.get("opp_firings", []):
                if opp_fire:
                    stats["total_rl_damage_taken"] += opp_fire.get("total_damage", 0)

        print(f"  Game {game_idx+1}: {outcome} in {step+1} steps, "
              f"return={episode_return:.2f}, "
              f"final_heat={game.rl_unit.heat}")

    env.close()
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-games", type=int, default=30)
    parser.add_argument("--heuristic", action="store_true",
                        help="Override to heuristic firing (for comparison)")
    args = parser.parse_args()

    mode = "heuristic" if args.heuristic else "agent"
    print(f"\n{'='*60}")
    print(f"Running {args.num_games} games with {mode} firing")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"{'='*60}\n")

    stats = run_games(args.checkpoint, args.num_games, args.heuristic)

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    total_games = sum(stats['outcomes'].values())
    print(f"Outcomes: {dict(stats['outcomes'])}")
    win_rate = stats['outcomes'].get('WIN', 0) / max(1, total_games)
    print(f"Win rate: {win_rate:.1%}")
    avg_steps = np.mean(stats['games_by_steps']) if stats['games_by_steps'] else 0
    print(f"Average game length: {avg_steps:.1f} steps")

    if stats['rounds_total'] > 0:
        print(f"\n--- Target Selection ({stats['rounds_total']} rounds) ---")
        for target, count in sorted(stats['target_choices'].items()):
            label = "NO_FIRE" if target == 0 else f"Opponent {target}"
            print(f"  {label}: {count} ({count/stats['rounds_total']:.1%})")
        print(f"No-fire rate: {stats['rounds_no_fire']}/{stats['rounds_total']} "
              f"({stats['rounds_no_fire']/stats['rounds_total']:.1%})")
        if stats['no_fire_but_had_targets'] > 0:
            print(f"  !! Agent chose NO_FIRE when valid targets existed: "
                  f"{stats['no_fire_but_had_targets']} times")

        print(f"\n--- When Both Opponents Valid ({stats['rounds_with_los_to_both']} rounds) ---")
        for target, count in sorted(stats['target_when_both_valid'].items()):
            label = "NO_FIRE" if target == 0 else f"Opponent {target}"
            print(f"  {label}: {count} ({count/stats['rounds_with_los_to_both']:.1%})" if stats['rounds_with_los_to_both'] > 0 else "")

    print(f"\n--- Heat ---")
    if stats['rl_heat_per_round']:
        heat_arr = np.array(stats['rl_heat_per_round'])
        print(f"Average RL heat: {heat_arr.mean():.1f}")
        print(f"Max RL heat: {heat_arr.max()}")
        print(f"Heat > 14 (shutdown risk): {(heat_arr >= 14).sum()} rounds ({(heat_arr >= 14).mean():.1%})")
        print(f"Heat > 19 (ammo explosion risk): {(heat_arr >= 19).sum()} rounds ({(heat_arr >= 19).mean():.1%})")
    print(f"Heat shutdowns: {stats['heat_shutdowns']}")

    print(f"\n--- Damage ---")
    print(f"Total RL damage dealt: {stats['total_rl_damage_dealt']}")
    print(f"Total RL damage taken: {stats['total_rl_damage_taken']}")
    per_game_dealt = stats['total_rl_damage_dealt'] / max(1, total_games)
    per_game_taken = stats['total_rl_damage_taken'] / max(1, total_games)
    print(f"Per game: dealt={per_game_dealt:.0f}, taken={per_game_taken:.0f}")


if __name__ == "__main__":
    main()
