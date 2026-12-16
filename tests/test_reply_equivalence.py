"""``predict_replies`` output pinned on seeded random-play streams (T-590).

Every ``Reply`` field of every destination, on every decision of a few
seeded games per cell (four boards, with and without ``allow_sprint``, a
jumper, the ghost variant), hashed per cell and compared with
``tests/data/reply_digests.json``, recorded on the code before the reply
oracle's long-range search was shared between destinations. A moved digest
means the oracle's output changed: a speed-up must leave it alone.

Re-record (only for an intended change of the oracle's output):
``python tests/test_reply_equivalence.py --record``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.reply import predict_replies

DIGESTS = Path(__file__).parent / "data" / "reply_digests.json"

DESERT = "Map Set 3/16x17 Desert Mountain 2"
WOODLAND = "Map Set 6/16x17 Woodland"
BATTLEFORCE = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"

# name -> (board, rl unit, opponent, allow_sprint, ghost, seeds)
CELLS = {
    "desert": (DESERT, "Preta C-PRT-O Invictus", "Hunchback HBK-4G", False, False, range(1, 11)),
    "desert-sprint": (DESERT, "Preta C-PRT-O Invictus", "Hunchback HBK-4G", True, False, range(1, 11)),
    "woodland": (WOODLAND, "Trebuchet TBT-5S", "Trebuchet TBT-5S", False, False, range(1, 11)),
    "woodland-sprint": (WOODLAND, "Trebuchet TBT-5S", "Trebuchet TBT-5S", True, False, range(1, 11)),
    "battleforce": (BATTLEFORCE, "Preta C-PRT-O Invictus", "Hunchback HBK-4G", False, False, range(41, 51)),
    "battleforce-sprint": (BATTLEFORCE, "Preta C-PRT-O Invictus", "Hunchback HBK-4G", True, False,
                           range(41, 51)),
    "downtown": (DOWNTOWN, "Hunchback HBK-4G", "Hunchback HBK-4G", False, False, range(1, 11)),
    "downtown-sprint": (DOWNTOWN, "Hunchback HBK-4G", "Hunchback HBK-4G", True, False, range(1, 11)),
    "jenner-desert": (DESERT, "Hunchback HBK-4G", "Jenner JR7-D", False, False, range(1, 11)),
    "ghost-battleforce": (BATTLEFORCE, "Preta C-PRT-O Invictus", "Hunchback HBK-4G", False, True,
                          range(51, 59)),
}
ROUNDS = 12


def cell_digest(name: str) -> tuple[str, int, int]:
    """(digest, decisions, decisions with Princess's reply predicted)."""
    board, rl_unit, opp, sprint, ghost, seeds = CELLS[name]
    cfg = MegaMekConfig(backend="sim", board=board, randomize_start=True, max_game_rounds=ROUNDS,
                        rl_unit=rl_unit, opponent_unit=[opp], allow_sprint=sprint,
                        max_bv_ratio=0)
    cfg.megamek_dir = "../megamek"
    env = MegaMekSimEnv(config=cfg)
    h = hashlib.sha256()
    n = predicted = 0
    try:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            env.reset(seed=seed)
            done = False
            while not done:
                g = env._game
                rep = predict_replies(g, g._cached_rl_moves, ghost=ghost)
                n += 1
                predicted += any(r.predicted for r in rep.values())
                rows = [(k, dataclasses.astuple(r)) for k, r in sorted(rep.items())]
                h.update(repr((seed, g.round,
                               rows)).encode())
                m = env.action_masks()
                idx = rng.choice(np.flatnonzero(m["dest_mask"]))
                _, _, te, tr, _ = env.step(np.array([idx, 0]))
                done = te or tr
    finally:
        env.close()
    return h.hexdigest(), n, predicted


@pytest.mark.parametrize("name", sorted(CELLS))
def test_reply_digest(name):
    want = json.loads(DIGESTS.read_text())[name]
    digest, n, predicted = cell_digest(name)
    assert (n, predicted) == (want["decisions"], want["predicted"])
    assert digest == want["digest"], f"{name}: predict_replies output moved"


# name -> (board, unit, seed, allow_sprint): her start states for the memo check
MEMO_CELLS = {
    "desert": (DESERT, "Hunchback HBK-4G", 3, False),
    "woodland-sprint": (WOODLAND, "Trebuchet TBT-5S", 4, True),
    "battleforce": (BATTLEFORCE, "Hunchback HBK-4G", 41, False),
    "downtown": (DOWNTOWN, "Hunchback HBK-4G", 2, False),
    "downtown-sprint": (DOWNTOWN, "Hunchback HBK-4G", 5, True),
    "jenner-desert": (DESERT, "Jenner JR7-D", 6, False),
}


@pytest.mark.parametrize("name", sorted(MEMO_CELLS))
def test_find_path_memo_matches_search_per_enemy_hex(name):
    """``find_path`` with a memo (the reply oracle's ``RoundPaths``) returns
    the plain search's path for the enemy on every hex of the board: to the
    far edge, to her hot spots and to an enemy ring, ground and jump."""
    from megamek_gym.sim import princess_longrange as lr
    from megamek_gym.sim.princess import _sum_weapon_damage
    from megamek_gym.sim.princess_physical import obs_with_elevation
    board_name, unit, seed, sprint = MEMO_CELLS[name]
    cfg = MegaMekConfig(backend="sim", board=board_name, randomize_start=True, max_game_rounds=5,
                        rl_unit=unit, opponent_unit=[unit], allow_sprint=sprint, max_bv_ratio=0)
    cfg.megamek_dir = "../megamek"
    env = MegaMekSimEnv(config=cfg)
    try:
        env.reset(seed=seed)
        g = env._game
        opp, board = g.opp_unit, g.board
        dmg = _sum_weapon_damage(obs_with_elevation(opp, board), 1)
        dest_sets = [lr.contact_destinations(opp, board, (), dmg),
                     lr.contact_destinations(opp, board, tuple(g.princess_hot_spots() or ()), dmg),
                     lr.destinations([(g.rl_unit.x, g.rl_unit.y)])]
        hexes = [(x, y) for x in range(board.width) for y in range(board.height)
                 if (x, y) != (opp.x, opp.y)]
        derived = 0
        for dests in dest_sets:
            for jump in (False, True):
                memo: dict = {}
                for e in hexes:
                    want = lr.find_path(opp, board, dests, e, dmg, jump=jump, sprint=sprint)
                    got = lr.find_path(opp, board, dests, e, dmg, jump=jump, sprint=sprint, memo=memo)
                    assert got == want, (dests[:3], jump, e)
                    derived += want is not None and e in want.path
        assert derived > 0      # the enemy on the path's own hexes was checked
    finally:
        env.close()


if __name__ == "__main__":
    if "--record" not in sys.argv:
        sys.exit("usage: test_reply_equivalence.py --record")
    out = {}
    for name in sorted(CELLS):
        d, n, p = cell_digest(name)
        out[name] = {"digest": d, "decisions": n, "predicted": p}
        print(name, n, p, d[:16], flush=True)
    DIGESTS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
