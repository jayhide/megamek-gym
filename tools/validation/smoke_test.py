#!/usr/bin/env python3
"""Smoke test: run random episodes through the MegaMekEnv.

Usage:
    python tools/validation/smoke_test.py [--episodes N] [--megamek-dir PATH] [--config PATH]
"""

import argparse
import time

import gymnasium  # noqa: F401 — triggers env registration
import numpy as np

import sys
from pathlib import Path
# Run from a worktree, import this tree: the shared virtualenv's editable
# install points at the main checkout (tests/test_scripts_help.py).
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import megamek_gym  # noqa: F401 — registers MegaMekGym/MegaMek-v0
from megamek_gym.config import MegaMekConfig


def _unit_summary(unit: dict | None, label: str) -> str:
    if unit is None:
        return f"{label}: --"
    x, y = unit.get("x", -1), unit.get("y", -1)
    facing = unit.get("facing", 0)
    heat = unit.get("heat", 0)
    destroyed = unit.get("destroyed", False)

    armor_locs = unit.get("armor", [])
    armor_cur = sum(
        loc.get("armor", 0) + loc.get("rear_armor", 0) for loc in armor_locs
    )
    armor_max = sum(
        loc.get("armor_max", 0) + loc.get("rear_armor_max", 0) for loc in armor_locs
    )
    internal_cur = sum(max(0, loc.get("internal", 0)) for loc in armor_locs)
    internal_max = sum(loc.get("internal_max", 0) for loc in armor_locs)

    status = "DEAD" if destroyed else "ok"
    return (
        f"{label}: ({x:2d},{y:2d}) f={facing} "
        f"arm={armor_cur}/{armor_max} int={internal_cur}/{internal_max} "
        f"heat={heat} [{status}]"
    )


def main():
    parser = argparse.ArgumentParser(description="MegaMek-Gym smoke test")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--megamek-dir", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    if args.config:
        config = MegaMekConfig.load(args.config)
    else:
        config = MegaMekConfig()

    # Apply CLI overrides
    if args.megamek_dir is not None:
        config.megamek_dir = args.megamek_dir
    if args.port is not None:
        config.rl_port = args.port

    print("Configuration:")
    print(f"  RL unit:       {config.rl_unit}")
    print(f"  Opponent unit: {config.opponent_unit}")
    print(f"  Board:         {config.board} ({config.resolved_board_width}x{config.resolved_board_height})")
    print(f"  Port:          {config.rl_port}")
    print(f"  Timeout:       {config.java_timeout_minutes} min")
    print(f"  Max moves:     {config.max_legal_moves}")
    print(f"  RL start pos:  {config.rl_starting_pos}")
    print(f"  Opp start pos: {config.opponent_starting_pos}")
    print(f"  RL deployment: {config.rl_deployment}")
    print(f"  Firing:        {config.firing_strategy}")
    if args.config:
        print(f"  (loaded from {args.config})")

    env = gymnasium.make("MegaMekGym/MegaMek-v0", config=config)

    for ep in range(args.episodes):
        print(f"\n{'='*70}")
        print(f"Episode {ep + 1}/{args.episodes}")
        print(f"{'='*70}")

        obs, info = env.reset()
        n_legal = info.get("n_legal_moves", 0)
        print(f"Reset complete. Obs shape: {obs.shape}, "
              f"Legal moves: {n_legal}")

        step = 0
        total_reward = 0.0
        t0 = time.time()

        while True:
            n_legal = info.get("n_legal_moves", 0)
            if n_legal > 0:
                action = np.random.randint(0, n_legal)
            else:
                action = 0

            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            total_reward += reward

            print(
                f"  Step {step:3d} r={info.get('round', '?'):>2} "
                f"{info.get('phase', '?'):<14s} "
                f"reward={reward:+.3f} total={total_reward:+.3f} "
                f"moves={info.get('n_legal_moves', 0): >4d}"
            )

            if terminated or truncated:
                elapsed = time.time() - t0
                print(f"\nEpisode finished in {step} steps, {elapsed:.1f}s")
                print(f"Total reward: {total_reward:+.4f}")
                break

    env.close()
    print("\nSmoke test complete.")


if __name__ == "__main__":
    main()
