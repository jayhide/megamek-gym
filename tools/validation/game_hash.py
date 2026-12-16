"""Game-log hash gate: do seeded whole games stay bit-identical?

A refactor or speed-up of sim internals (the pathfinders above all: their queue
order, Pareto deques and tie-breaks are behaviour) is accepted only if every
seeded game it plays is the same game, bit for bit. This tool plays seeded
whole games of the sim env under a seeded policy over the legal (hex, facing)
actions -- random for the default cells, a scripted engage-and-survive driver
for the long-game cells (``LONG_CELLS``) -- and folds two digests per game
(since 2026-12-08; before, one digest folded both). The **game digest**
(``hash``):

- every step: the action, terminated / truncated, the flattened observation's
  bytes, the action masks;
- every call of the sim's move enumerations as the game makes it: the RL
  unit's and the enemy's legal moves (``movement.enumerate_moves``, as bound in
  ``game_movement``, ``reach``, ``reply``, ``pred_reply``), Princess's
  candidate paths (``RoundPaths.after_enemy_move``, also the reply oracle's)
  and the list she ranks last with her behaviour
  (``princess_longrange.ranked_list``: her validated unit paths or her
  long-range list, since 2026-11-28): each returned move list in full (order,
  paths, MP, success probability). ``game_movement``'s own
  ``candidate_paths`` / ``validate_paths`` calls are folded too, but the game
  makes them only with no enemy on the board; and the unmoved RL unit's
  potential end states as her enumerator finds them
  (``princess_paths.candidate_end_states`` as bound in ``game_movement``,
  sorted; until 2026-11-29 that call was a full ``candidate_paths`` list of
  which the game read only the end states). **Not folded since
  2026-11-28:** her validated unit list in a decision in which she then ranks
  her long-range list (``MoveToContact``, or none valid) -- it is an
  intermediate of ``ranked_list``, of which the gate sees the result; her
  candidate list of that decision is folded (``after_enemy_move``);
- the finished game's ``round_log`` and outcome.

The **reward digest** (``reward_hash``): every step's reward, in order. The
policies read only the observation and masks, so a change to the reward alone
(a reward-only fix) leaves the game digest and changes the reward digest; a
change to the games changes the game digest.

The hooks only read what the wrapped functions return. ``record`` writes both
digests of a cell set to a JSON file (``"format": 2``); ``check`` replays the
same games and says, per reference, one of:

- ``IDENTICAL`` -- both digests of every game equal (exit 0): the only result
  that passes a speed-up or refactor;
- ``games IDENTICAL, rewards differ (n games)`` -- every game digest equal,
  some reward digests not: exit 3, unless ``--accept-reward-change`` (exit 0,
  the same line with "accepted"), for a reviewed reward-only change before its
  reward digests are re-recorded;
- ``n games differ`` (one ``DIFF`` line per game) -- exit 1, whatever the
  rewards do.

A reference in the pre-split format (no ``format``) is refused (exit 2): its
one digest folded the reward. ``record-rewards REFERENCE`` replays the
reference's games and rewrites only their reward digests (``rewards_git`` /
``rewards_sim`` name the tree), and refuses (exit 1, file untouched) if any
game digest differs: the command for a reviewed reward-only change. ``time`` plays the same games
without hooks and reports ms per env step and the time inside the
pathfinders (``movement._facing_bfs_deque``, ``movement._enumerate_jump_moves``
and their callers), for speed comparisons between two trees.

Measures the tree it lives in (its repo root goes first on ``sys.path``).

References: ``tests/data/game_hashes.json`` / ``game_hashes_long.json``, 8 games
per cell; recorded whole on retrain-batch 36f76aa (2026-12-09, sim 4af8c53:
crit-rules, master 753d2ef and the critical-timing review follow-ups; both forms
identical); before that on retrain-batch a0ffd42 (sim 468b47e:
terminal-obs-reward + melee-parity, the RL-physical cells added; both forms
identical); before that in the two-digest format first recorded on game-hash-split (the tool
change on master cdd8675's sim, where the one-digest check was IDENTICAL on both
references); before that on rerecord-1207 362cc66 / princess-sprint-fix 6c3334d,
on batch-1201 sim 39f3d84 (2026-12-01: the next sim batch --
run-damage roll, Princess's line of sight at current heights, physical-attack
fixes, skid into a unit, RL-list water / deck legality, re-measured Downtown
zones; every board); before that on bf2-release sim dba7421 (2026-11-30: hull breach,
Princess's water hazard and prone-start water roll; BattleForce 2 / Downtown cells
only); before that on batch-final sim 7830c0d (2026-11-29, the merged sim-fix
batch), on merged master aca1cfc (2026-11-27, Princess's herding
anchor; first recorded on 632bfc5), where both pathfinder forms (compiled and
``MEGAMEK_PURE_PYTHON_PATHFIND=1``) record identical digests. Re-record only
after an intended behaviour change, from a clean commit, once both forms agree;
never to make a speed-up pass.

Usage
-----
    python tools/validation/game_hash.py record --games 8 --out tests/data/game_hashes.json --jobs 12
    python tools/validation/game_hash.py check tests/data/game_hashes.json --jobs 12
    python tools/validation/game_hash.py record --long --games 8 --out tests/data/game_hashes_long.json --jobs 12
    python tools/validation/game_hash.py check tests/data/game_hashes_long.json --jobs 12
    python tools/validation/game_hash.py check tests/data/game_hashes.json --jobs 12 --accept-reward-change
    python tools/validation/game_hash.py record-rewards tests/data/game_hashes.json --jobs 12
    python tools/validation/game_hash.py time --cells locust_grass jenner_desert --games 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

UNITS = ("locust", "jenner", "preta", "treb", "hbk", "urbie")
BOARDS = ("bf2", "desert", "downtown", "grass", "woodland")
#: The scoreboard retrain mirrors (``configs/scoreboard_retrain``) plus cells
#: that reach code paths the mirrors use rarely or never: the east-west deploy,
#: jump as an action, sprint, two opponents, the Princess-reply oracle (her
#: paths re-found per RL destination, ``RoundPaths``).
EXTRA_CELLS = {
    "locust_grassew": ("locust_grassew", {}),
    "jenner_bf2_jumpaction": ("jenner_bf2", {"jump_mode": "action"}),
    "locust_bf2_sprint": ("locust_bf2", {"allow_sprint": True}),
    "jenner_downtown_sprint": ("jenner_downtown", {"allow_sprint": True}),
    "locust_bf2_1v2": ("locust_bf2", {"num_opponents": 2,
                                      "opponent_unit": ["Locust LCT-1V", "Locust LCT-1V"],
                                      "opponent_starting_pos": [6, 6],
                                      "opponent_fixed_coords": [None, None],
                                      "enemy_reach_channels": False,
                                      "max_bv_ratio": 0}),
    "preta_woodland_reply": ("preta_woodland", {"princess_reply_channels": True,
                                                "enemy_reach_channels": False}),
    "jenner_bf2_reply": ("jenner_bf2", {"princess_reply_channels": True,
                                        "enemy_reach_channels": False}),
    # the RL unit's kicks / punches (``rl_physical``, since 2026-12-09): the
    # rule's choice (``princess``), and a seeded random legal declaration per
    # phase (``RANDOM_PHYSICAL_CELLS``: a ``Game.rl_physical_policy`` hook).
    # Since 2026-12-16 (T-580) the Hunchback and random Preta cells start at
    # fixed hexes 7-4 apart mid-board: on the upstream-port Princess the random
    # starts of seeds 1000-1007 bring too few adjacent rounds for
    # test_rl_physical_cells_play_rl_attacks' floors (2 / 0 declared / hit,
    # no off-rule declaration); these starts give 4 / 3 and 7 / 4 / 3.
    "hbk_woodland_rlphys": ("hbk_woodland", {"rl_physical": "princess",
                                             "randomize_start": False,
                                             "rl_fixed_coords": [8, 4],
                                             "opponent_fixed_coords": [[9, 11]]}),
    "urbie_downtown_rlphys": ("urbie_downtown", {"rl_physical": "princess"}),
    "preta_desert_rlphys_random": ("preta_desert", {"randomize_start": False,
                                                    "rl_fixed_coords": [8, 6],
                                                    "opponent_fixed_coords": [[8, 10]]}),
}
DEFAULT_CELLS = tuple(f"{u}_{b}" for u in UNITS for b in BOARDS) + tuple(EXTRA_CELLS)
#: Long fights (the random policy's games are short: median 6-22 steps). The
#: engage driver (``choose_engage``) keeps the RL unit at a range band from the
#: nearest enemy, facing it, so both sides keep firing until one falls or the
#: round limit: heat-reduced MP, destroyed legs, prone units getting up,
#: Downtown late in the game. A long band (7-11 hexes) gives the longest
#: fights; the Hunchback closes in (its AC/20). cell -> (base config,
#: overrides, range band). Reference: tests/data/game_hashes_long.json.
LONG_CELLS = {
    "locust_bf2_long": ("locust_bf2", {}, (7, 11)),
    "jenner_desert_long": ("jenner_desert", {}, (7, 11)),
    "jenner_bf2_jumpaction_long": ("jenner_bf2", {"jump_mode": "action"}, (7, 11)),
    "preta_grass_long": ("preta_grass", {}, (7, 11)),
    "treb_woodland_long": ("treb_woodland", {}, (7, 11)),
    "hbk_downtown_long": ("hbk_downtown", {}, (2, 5)),
    "urbie_downtown_long": ("urbie_downtown", {}, (7, 11)),
    "locust_downtown_long": ("locust_downtown", {}, (7, 11)),
    # close fights with the RL unit's kicks / punches (see EXTRA_CELLS)
    "hbk_woodland_rlphys_long": ("hbk_woodland", {"rl_physical": "princess"}, (1, 1)),
    "urbie_downtown_rlphys_long": ("urbie_downtown", {"rl_physical": "princess"}, (1, 1)),
    "preta_grass_rlphys_random_long": ("preta_grass", {}, (1, 2)),
}
#: Cells whose RL unit declares a seeded random physical attack each phase it
#: has an option: uniformly among the options of ``Game.rl_physical_phase`` and
#: no attack (``random_physical_policy``; its own stream, seeded per game).
RANDOM_PHYSICAL_CELLS = frozenset({"preta_desert_rlphys_random",
                                   "preta_grass_rlphys_random_long"})
CONFIG_DIR = ROOT / "configs" / "scoreboard_retrain"
DEFAULT_MEGAMEK = ROOT.parent / "megamek"


def make_env(cell: str, megamek_dir: Path):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    base, overrides = EXTRA_CELLS.get(cell) or LONG_CELLS.get(cell, (cell, {}))[:2]
    import yaml
    data = yaml.safe_load((CONFIG_DIR / f"{base}.yaml").read_text())
    data.update(overrides, megamek_dir=str(megamek_dir))
    env = MegaMekSimEnv(MegaMekConfig.from_dict(data))
    if cell in RANDOM_PHYSICAL_CELLS:
        rng = random.Random(0)
        env._gh_physical_rng = rng      # reseeded per game by play_game
        env._game.rl_physical_policy = random_physical_policy(rng)
    return env


def random_physical_policy(rng: random.Random):
    """A ``Game.rl_physical_policy`` hook: one of the phase's options or no
    attack, uniformly, from *rng*."""
    def policy(game, phase):
        choices = [None, *phase.options]
        return choices[rng.randrange(len(choices))]
    return policy


def choose_action(rng: random.Random, masks: dict, jump_action: bool):
    hexes = np.flatnonzero(masks["dest_mask"])
    h = int(hexes[rng.randrange(len(hexes))])
    if jump_action:
        modes = np.flatnonzero(masks["mode_mask"][h])
        m = int(modes[rng.randrange(len(modes))])
        facings = np.flatnonzero(masks["facing_mask"][h, m])
        return [h, m, int(facings[rng.randrange(len(facings))])]
    facings = np.flatnonzero(masks["facing_mask"][h])
    return [h, int(facings[rng.randrange(len(facings))])]


def choose_engage(rng: random.Random, masks: dict, jump_action: bool, env, band):
    """The long-game driver: a legal hex inside the range band to the nearest
    living enemy (else the closest to it), a facing toward the enemy (else the
    nearest legal one); a uniformly random action one time in eight. Seeded and
    read from the game state only, so a game replays exactly."""
    if rng.random() < 0.125:
        return choose_action(rng, masks, jump_action)
    g = env._game
    bd = g.board
    me = g.rl_unit
    enemies = [u for u in g.opp_units if u.is_alive()]
    if not enemies:
        return choose_action(rng, masks, jump_action)
    en = min(enemies, key=lambda u: (bd.hex_distance(me.x, me.y, u.x, u.y), u.entity_id))
    lo, hi = band
    w = bd.width
    hexes = [int(h) for h in np.flatnonzero(masks["dest_mask"])]

    def miss(h):
        d = bd.hex_distance(h % w, h // w, en.x, en.y)
        return 0 if lo <= d <= hi else min(abs(d - lo), abs(d - hi))
    best = min(miss(h) for h in hexes)
    cands = [h for h in hexes if miss(h) == best]
    h = cands[rng.randrange(len(cands))]
    x, y = h % w, h // w
    want = round(bd.hex_bearing(x, y, en.x, en.y) / 60.0) % 6 if (x, y) != (en.x, en.y) else 0

    def pick_facing(allowed):
        fs = [int(f) for f in np.flatnonzero(allowed)]
        return min(fs, key=lambda f: (min((f - want) % 6, (want - f) % 6), f))
    if jump_action:
        modes = [int(m) for m in np.flatnonzero(masks["mode_mask"][h])]
        m = modes[rng.randrange(len(modes))]
        return [h, m, pick_facing(masks["facing_mask"][h, m])]
    return [h, pick_facing(masks["facing_mask"][h])]


class _Digest:
    def __init__(self):
        self.h = hashlib.blake2b(digest_size=16)
        self.calls = 0

    def add(self, tag: str, obj) -> None:
        self.h.update(tag.encode())
        if isinstance(obj, np.ndarray):
            self.h.update(str(obj.dtype).encode() + repr(obj.shape).encode())
            self.h.update(np.ascontiguousarray(obj).tobytes())
        else:
            self.h.update(repr(obj).encode())


_HOOKED: list = []   # (module, name, original)


def install_hooks(digest_ref: list) -> None:
    """Wrap the move enumerations where the sim binds them; each wrapper folds
    the returned list into ``digest_ref[0]`` (when set) and returns it as is."""
    import megamek_gym.sim.game_movement as gm
    import megamek_gym.sim.pred_reply as pr
    import megamek_gym.sim.princess_paths as pp
    import megamek_gym.sim.reach as rc
    import megamek_gym.sim.reply as rp

    def wrap(tag, fn):
        def wrapped(*a, **kw):
            out = fn(*a, **kw)
            d = digest_ref[0]
            if d is not None:
                d.calls += 1
                d.add(tag, out)
            return out
        wrapped.__wrapped__ = fn
        return wrapped

    def wrap_ranked(tag, fn):
        # princess_longrange.ranked_list returns a Choice: the list she ranks
        # last (her valid unit paths or her long-range list) and her behaviour
        def wrapped(*a, **kw):
            out = fn(*a, **kw)
            d = digest_ref[0]
            if d is not None:
                d.calls += 1
                d.add(tag, (out.behavior, out.paths))
            return out
        wrapped.__wrapped__ = fn
        return wrapped

    # gm.candidate_paths / gm.validate_paths: the no-enemy branch of
    # Game._opponent_moves only (with an enemy: after_enemy_move and
    # ranked_list below)
    targets = [(gm, "enumerate_moves"), (gm, "candidate_paths"), (gm, "validate_paths"),
               (rc, "enumerate_moves"), (rp, "enumerate_moves"), (pr, "enumerate_moves")]
    for mod, name in targets:
        orig = getattr(mod, name)
        _HOOKED.append((mod, name, orig))
        setattr(mod, name, wrap(f"{mod.__name__.rsplit('.', 1)[-1]}.{name}", orig))
    for mod in (gm, rp):
        orig = mod.ranked_list
        _HOOKED.append((mod, "ranked_list", orig))
        mod.ranked_list = wrap_ranked(f"{mod.__name__.rsplit('.', 1)[-1]}.ranked_list", orig)
    # the unmoved RL unit's end states (Game._princess_context): a set, folded sorted
    orig_ces = gm.candidate_end_states
    _HOOKED.append((gm, "candidate_end_states", orig_ces))

    def ces(*a, **kw):
        out = orig_ces(*a, **kw)
        d = digest_ref[0]
        if d is not None:
            d.calls += 1
            d.add("game_movement.candidate_end_states", sorted(out))
        return out
    ces.__wrapped__ = orig_ces
    gm.candidate_end_states = ces
    orig_aem = pp.RoundPaths.after_enemy_move
    _HOOKED.append((pp.RoundPaths, "after_enemy_move", orig_aem))

    def aem(self, xy, occupant=None):
        out = orig_aem(self, xy, occupant)
        d = digest_ref[0]
        if d is not None:
            d.calls += 1
            d.add("RoundPaths.after_enemy_move", (xy, out))
        return out
    pp.RoundPaths.after_enemy_move = aem


def remove_hooks() -> None:
    while _HOOKED:
        mod, name, orig = _HOOKED.pop()
        setattr(mod, name, orig)


def play_game(env, seed: int, digest: _Digest | None, jump_action: bool, band=None,
              reward_digest: _Digest | None = None):
    """One seeded game; returns the number of env steps. *band*: the engage
    driver's range band (long-game cells), None: the random policy. The
    rewards go to *reward_digest*, everything else to *digest*."""
    rng = random.Random(seed * 7919 + 17)
    phys_rng = getattr(env, "_gh_physical_rng", None)
    if phys_rng is not None:
        phys_rng.seed(seed * 7919 + 29)
    obs, info = env.reset(seed=seed)
    if digest is not None:
        digest.add("reset", obs)
    steps = 0
    while True:
        masks = info["action_mask"]
        if band is None:
            action = choose_action(rng, masks, jump_action)
        else:
            action = choose_engage(rng, masks, jump_action, env, band)
        obs, reward, term, trunc, info = env.step(action)
        steps += 1
        if digest is not None:
            digest.add("step", (action, bool(term), bool(trunc)))
            digest.add("obs", obs)
            for k in sorted(info["action_mask"]):
                digest.add(k, info["action_mask"][k])
        if reward_digest is not None:
            reward_digest.add("reward", float(reward))
        if term or trunc:
            break
    if digest is not None:
        g = env._game
        digest.add("round_log", g.round_log)
        digest.add("outcome", (info["game_outcome"], info["game_rounds"]))
    return steps


def _cell_seeds(games: int, first_seed: int) -> list[int]:
    return [first_seed + i for i in range(games)]


def hash_cell(args) -> tuple[str, list[dict]]:
    cell, seeds, megamek_dir = args
    ref: list = [None]
    install_hooks(ref)
    try:
        env = make_env(cell, Path(megamek_dir))
        jump_action = env._jump_mode == "action"
        band = LONG_CELLS[cell][2] if cell in LONG_CELLS else None
        out = []
        for s in seeds:
            d = _Digest()
            rd = _Digest()
            ref[0] = d
            steps = play_game(env, s, d, jump_action, band, reward_digest=rd)
            ref[0] = None
            out.append({"seed": s, "steps": steps, "enum_calls": d.calls,
                        "hash": d.h.hexdigest(), "reward_hash": rd.h.hexdigest()})
        return cell, out
    finally:
        remove_hooks()


def time_cell(args) -> tuple[str, dict]:
    cell, seeds, megamek_dir = args
    import megamek_gym.sim.movement as mv
    import megamek_gym.sim.princess_paths as pp
    acc = {"bfs": 0.0, "jump": 0.0}
    depth = [0]

    def timed(key, fn):
        def wrapped(*a, **kw):
            if depth[0]:
                return fn(*a, **kw)
            depth[0] += 1
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                acc[key] += time.perf_counter() - t0
                depth[0] -= 1
        return wrapped

    patches = []
    for mod in (mv, pp):
        for name, key in (("_facing_bfs_deque", "bfs"), ("_enumerate_jump_moves", "jump")):
            if hasattr(mod, name):
                orig = getattr(mod, name)
                patches.append((mod, name, orig))
                setattr(mod, name, timed(key, orig))
    try:
        env = make_env(cell, Path(megamek_dir))
        jump_action = env._jump_mode == "action"
        band = LONG_CELLS[cell][2] if cell in LONG_CELLS else None
        play_game(env, seeds[0], None, jump_action, band)   # warm-up (LOS table etc.)
        acc["bfs"] = acc["jump"] = 0.0
        steps = 0
        t0 = time.perf_counter()
        for s in seeds:
            steps += play_game(env, s, None, jump_action, band)
        wall = time.perf_counter() - t0
        return cell, {"steps": steps, "ms_per_step": 1e3 * wall / steps,
                      "bfs_ms_per_step": 1e3 * acc["bfs"] / steps,
                      "jump_ms_per_step": 1e3 * acc["jump"] / steps}
    finally:
        for mod, name, orig in patches:
            setattr(mod, name, orig)


def _run(fn, cells, seeds, megamek_dir, jobs):
    tasks = [(c, seeds, str(megamek_dir)) for c in cells]
    if jobs <= 1:
        return dict(map(fn, tasks))
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return dict(ex.map(fn, tasks))


def git_head(path: str | None = None) -> str:
    """Short hash of HEAD, or of the last commit that touched *path*; a ``+``
    suffix when *path* (or the tree) has uncommitted changes."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args],
                              capture_output=True, text=True, check=True).stdout.strip()
    try:
        spec = [path] if path else []
        h = git("log", "-1", "--format=%h", "HEAD", "--", *spec) if path else \
            git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain", "--", *(spec or ["megamek_gym"]))
        return h + ("+" if dirty else "")
    except Exception:
        return "unknown"


#: The reference file format with a game and a reward digest per game.
FORMAT = 2


def compare(reference: dict, got: dict) -> list[str]:
    """Lines naming every game whose game digest differs (empty: the games are
    identical; the rewards: ``compare_rewards``)."""
    bad = []
    for cell, ref_games in reference["cells"].items():
        new_games = got.get(cell)
        if new_games is None:
            bad.append(f"{cell}: not played")
            continue
        for r, n in zip(ref_games, new_games):
            if r["hash"] != n["hash"]:
                bad.append(f"{cell} seed {r['seed']}: {r['hash']} != {n['hash']} "
                           f"(steps {r['steps']} -> {n['steps']}, "
                           f"enumerations {r['enum_calls']} -> {n['enum_calls']})")
    return bad


def compare_rewards(reference: dict, got: dict) -> list[str]:
    """Lines naming every game whose game digest is the reference's and whose
    reward digest is not (a game that differs is ``compare``'s)."""
    bad = []
    for cell, ref_games in reference["cells"].items():
        for r, n in zip(ref_games, got.get(cell, [])):
            if r["hash"] == n["hash"] and r["reward_hash"] != n["reward_hash"]:
                bad.append(f"{cell} seed {r['seed']}: reward {r['reward_hash']} != "
                           f"{n['reward_hash']} (steps {r['steps']})")
    return bad


def _load_reference(path: str, cells, games):
    """The reference restricted to *cells* / the first *games* games; None
    (with a message) for a reference in the pre-split format."""
    reference = json.loads(Path(path).read_text())
    if reference.get("format") != FORMAT:
        print(f"{path}: reference in the pre-split format (one digest with the "
              f"rewards folded in); re-record it with this tool")
        return None, None
    cells = cells or list(reference["cells"])
    reference["cells"] = {c: reference["cells"][c] for c in cells}
    seeds = [g["seed"] for g in next(iter(reference["cells"].values()))]
    if games is not None:
        seeds = seeds[:games]
        reference["cells"] = {c: g[:games] for c, g in reference["cells"].items()}
    return reference, seeds


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("record", "check", "record-rewards", "time"):
        s = sub.add_parser(name)
        s.add_argument("--cells", nargs="+", default=None)
        s.add_argument("--games", type=int, default=None)
        s.add_argument("--first-seed", type=int, default=1000)
        s.add_argument("--jobs", type=int, default=1)
        s.add_argument("--megamek-dir", default=str(DEFAULT_MEGAMEK))
        if name in ("record", "time"):
            s.add_argument("--long", action="store_true",
                           help="the long-game cells (LONG_CELLS) instead of DEFAULT_CELLS")
        if name == "record":
            s.add_argument("--out", required=True)
        if name in ("check", "record-rewards"):
            s.add_argument("reference")
        if name == "check":
            s.add_argument("--accept-reward-change", action="store_true",
                           help="exit 0 when every game is identical and only reward "
                                "digests differ (a reviewed reward-only change)")
        if name == "time":
            s.add_argument("--json", default=None)
    a = p.parse_args(argv)

    if a.cmd in ("check", "record-rewards"):
        if a.cmd == "record-rewards" and (a.cells or a.games is not None):
            print("record-rewards rewrites the whole reference: no --cells / --games")
            return 2
        reference, seeds = _load_reference(a.reference, a.cells, a.games)
        if reference is None:
            return 2
        cells = list(reference["cells"])
        t0 = time.time()
        got = _run(hash_cell, cells, seeds, a.megamek_dir, a.jobs)
        bad = compare(reference, got)
        bad_rewards = compare_rewards(reference, got)
        n = sum(len(v) for v in reference["cells"].values())
        import megamek_gym.sim.movement as mv
        print(f"{n} games in {len(cells)} cells, {time.time() - t0:.0f} s, "
              f"reference sim {reference.get('sim', '?')} (rewards "
              f"{reference.get('rewards_sim', reference.get('sim', '?'))}), tree {git_head()} "
              f"(sim {git_head('megamek_gym')}), pathfinder: {mv.pathfind_status()['form']}")
        for line in bad:
            print("DIFF", line)
        if a.cmd == "record-rewards":
            if bad:
                print(f"{len(bad)} games differ: reward digests not re-recorded")
                return 1
            full = json.loads(Path(a.reference).read_text())
            for c in cells:
                for r, g in zip(full["cells"][c], got[c]):
                    r["reward_hash"] = g["reward_hash"]
            full["rewards_git"] = git_head()
            full["rewards_sim"] = git_head("megamek_gym")
            Path(a.reference).write_text(json.dumps(full, indent=1) + "\n")
            print(f"games IDENTICAL; reward digests re-recorded "
                  f"({len(bad_rewards)} of {n} changed) -> {a.reference}")
            return 0
        if bad:
            print(f"{len(bad)} games differ")
            return 1
        if bad_rewards:
            for line in bad_rewards:
                print("REWARD", line)
            if a.accept_reward_change:
                print(f"games IDENTICAL, rewards differ ({len(bad_rewards)} games): "
                      f"accepted (--accept-reward-change)")
                return 0
            print(f"games IDENTICAL, rewards differ ({len(bad_rewards)} games)")
            return 3
        print("IDENTICAL")
        return 0

    cells = a.cells or list(LONG_CELLS if a.long else DEFAULT_CELLS)
    seeds = _cell_seeds(a.games or (4 if a.cmd == "record" else 10), a.first_seed)
    if a.cmd == "record":
        t0 = time.time()
        got = _run(hash_cell, cells, seeds, a.megamek_dir, a.jobs)
        out = {"format": FORMAT, "git": git_head(), "sim": git_head("megamek_gym"),
               "python": sys.version.split()[0], "cells": {c: got[c] for c in cells}}
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        n = sum(len(v) for v in got.values())
        steps = sum(g["steps"] for v in got.values() for g in v)
        print(f"recorded {n} games ({steps} steps) in {len(cells)} cells, "
              f"{time.time() - t0:.0f} s -> {a.out}")
        return 0

    got = _run(time_cell, cells, seeds, a.megamek_dir, a.jobs)
    print(f"{'cell':28s} {'steps':>6s} {'ms/step':>8s} {'bfs ms':>7s} {'jump ms':>7s}")
    for c in cells:
        r = got[c]
        print(f"{c:28s} {r['steps']:6d} {r['ms_per_step']:8.2f} "
              f"{r['bfs_ms_per_step']:7.2f} {r['jump_ms_per_step']:7.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps({"git": git_head(), "cells": got}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=1, base_gb=1, per_worker_gb=0.3)
    sys.exit(main())
