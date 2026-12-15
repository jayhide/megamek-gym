"""Approach swap: one checkpoint plays the approach, another the rest of the game.

Eval-only. Greedy seeded games of ``loss_anatomy.py run`` (same seeding and record format, so
every reader of those records reads these), with the RL unit's decisions split between two frozen
policies: the ``--approach`` checkpoint decides round *r* while no round before *r* has ended its
movement with line of sight either way (``mirror_draw_diagnosis.firing_los``: the A1r contact of
docs/experiments/2026-12-09-no-contact-cost.md) and *r* <= ``--k`` (``inf``: until first contact);
from then on the ``--checkpoint`` (main) policy decides every round. The approach policy therefore
also makes the move that produces first contact. The env and config are the main checkpoint's.

Each game record gets ``policy``: ``k``, ``approach_rounds`` (the rounds the approach policy
decided), ``first_contact`` (the first round with line of sight at fire time, ``None`` if never),
``handover`` (the first round the main policy decided, ``None`` if it never did).

Usage:
    poetry run python tools/analysis/approach_swap.py --checkpoint runs/<main>/checkpoints/latest.pt \\
        --approach runs/<approach>/checkpoints/latest.pt --k 3 --num-games 1000 --seed-base 1 --out rec.json.gz
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import loss_anatomy  # noqa: E402
import weapon_loss  # noqa: E402
from mirror_draw_diagnosis import firing_los  # noqa: E402

from megamek_gym.agent import load_spatial_agent, select_action_greedy  # noqa: E402


class Swap:
    """Chooser for ``loss_anatomy.run(policy=...)``: ``approach`` until first contact or round ``k``."""

    def __init__(self, main, approach, k: int | None, device):
        self.main, self.approach, self.k, self.device = main, approach, k, device
        self.logged = 0
        self.first_contact: int | None = None
        self.approach_rounds: list[int] = []
        self.handover: int | None = None

    def _update_contact(self, game) -> None:
        while self.logged < len(game.round_log):
            e = game.round_log[self.logged]
            self.logged += 1
            snap = (e.get("phase_snapshots") or {}).get("post_movement") or e.get("unit_states") or []
            if self.first_contact is None and len(snap) >= 2 and snap[0]["x"] >= 0 and snap[1]["x"] >= 0 \
                    and any(firing_los(game.board, game.los_table, e)):
                self.first_contact = e["round"]

    def __call__(self, game, obs, info):
        self._update_contact(game)
        r = game.round
        if self.first_contact is None and (self.k is None or r <= self.k):
            agent = self.approach
            self.approach_rounds.append(r)
        else:
            agent = self.main
            if self.handover is None:
                self.handover = r
        return select_action_greedy(agent, obs, info["action_mask"], self.device)

    def record(self, game) -> dict:
        self._update_contact(game)
        return {"k": self.k, "approach_rounds": self.approach_rounds, "first_contact": self.first_contact,
                "handover": self.handover}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="main policy (after the approach); its config runs the env")
    ap.add_argument("--approach", required=True, help="approach policy checkpoint")
    ap.add_argument("--k", required=True, help="last round the approach policy may decide, or 'inf'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--num-games", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--seed-list", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    k = None if args.k == "inf" else int(args.k)
    if k is not None and k < 1:
        ap.error("--k must be >= 1 or 'inf' (k = 0 is the main policy alone: loss_anatomy.py run)")
    loaded = {}

    def policy(agent, device):
        if "a" not in loaded:
            cfg = loss_anatomy.MegaMekConfig.from_saved(loss_anatomy.load_config_from_checkpoint(args.checkpoint))
            loaded["a"], _, _ = load_spatial_agent(args.approach, board_h=cfg.resolved_board_height,
                                                   board_w=cfg.resolved_board_width, device=device)
        return Swap(agent, loaded["a"], k, device)

    seeds = weapon_loss._seeds(args)
    cfg, games = loss_anatomy.run(args.checkpoint, seeds, args.config, "base", policy=policy)
    weapon_loss.write_json(args.out, {"checkpoint": args.checkpoint, "approach": args.approach, "k": args.k,
                                      "cap": cfg.max_game_rounds, "rl_unit": cfg.rl_unit, "board": cfg.board,
                                      "arm": "base", "games": games})
    n_app = [len(g["policy"]["approach_rounds"]) for g in games]
    print(f"{len(games)} games: {dict(Counter(g['outcome'] for g in games))}; approach rounds per game "
          f"{sum(n_app) / max(1, len(n_app)):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
