"""How the RL unit loses a weapon, and how its games end past the round cap.

Two eval-only instruments on greedy sim games of a checkpoint (one env seed per game, the
seeding of ``mirror_draw_diagnosis.py``, so a seed is the same game in both tools):

``run``: plays the games with tool-level hooks that only record (no dice drawn, no state
changed) and writes one JSON record per game:

* per round, as the firing phase starts: distance, line of sight each way (``firing.unit_los``
  on the units as they stand), each unit's facing, movement type, hexes moved and prone state,
  who moved first, the usable weapons of each side (not destroyed / breached, ammunition left),
  armor and internal structure of the watched weapon's location;
* per volley at the RL unit and by it: hit table side, partial cover, range, torso twist, arm
  flip, every shot (weapon, to-hit number, hit, location, damage);
* the event that took the watched weapon (``--weapon``, default the RL unit's first weapon):
  every ``apply_damage`` call on the RL unit is wrapped (weapon fire, kicks / punches, falls,
  skids) and the call after which the weapon is lost (destroyed, its location destroyed or
  breached; running dry does not count) is recorded with its source, attacker weapon, to-hit
  number, table side, cover, range, location hit, the location's armor / structure before and
  the mechanism (``arm``: its location destroyed by damage to it; ``transfer``: destroyed with
  the location it hangs on; ``critical``: the weapon's slots hit, location intact; ``other``);
  a loss outside any call (a hull breach) is recorded as ``other`` at the round it showed;
* ``round_series`` (``mirror_draw_diagnosis.round_series``), outcome, rounds.

``--cap N`` plays the games to N rounds instead of the checkpoint's own cap. The observation's
round feature is ``round / max_game_rounds``; ``--round-feature`` decides what the policy sees:

* ``train`` (default): ``round / <the checkpoint's own cap>`` — the observation is bit-identical
  to the checkpoint's own games up to its cap, so every game that ended by then is the same game
  and the longer games continue from the same state; past the cap the feature exceeds 1.0, a
  value the policy never saw in training;
* ``clamp``: ``min(round, own cap) / own cap`` — identical to ``train`` up to the cap, then held
  at 1.0 (the last value seen in training): the bound on how much the out-of-range feature moves
  the reading;
* ``native``: ``round / N`` (the env's own reading of the new cap; changes the feature from
  round 1, so the games are not the checkpoint's own games).

``report``: reads the ``run`` records of several checkpoints (``ARM:SEED=path``) and prints the
weapon-loss tables (cause, mechanism, situation of the taking shot, exposure decomposition per
arm) and, for records played past the cap, what the cap draws became at later caps.
``--opp-weapon`` names the opponent weapon(s) whose shots count as exposure: one name (default
``AC/20``) or a comma-separated list (``"Snub-Nose PPC,Light PPC"``). The "early" block's keys
take their label and range from those weapons (``d_le_<R>_seen_<label>``: within the weapons'
longest long range R, in the opponent's sight, one of them usable; ``<label>_shot_rounds``); the
label is the first word of each name, lower-cased, joined with ``+`` (``AC/20`` -> ``ac``). Which
opponent weapons are usable is read by name from the record's ``opp_weapons`` (written by ``run``
since 2026-12-08); a record without it takes the opponent's weapon list from its checkpoint's
config, and if that cannot be read, the opponent's first weapon (the behaviour before, with a
warning).

Usage:
    poetry run python tools/analysis/weapon_loss.py run --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 1000 --seed-base 1 [--seed-list seeds.txt] [--cap 160] [--round-feature train] \\
        [--weapon "Snub-Nose PPC"] --out rec.json.gz
    poetry run python tools/analysis/weapon_loss.py report reach:9501=rec.json.gz ... [--own-cap 40] \\
        [--caps 40,60,80,120,160] [--out report.json]
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import megamek_gym.sim.env as sim_env  # noqa: E402
import megamek_gym.sim.firing as firing  # noqa: E402
import megamek_gym.sim.game_combat as game_combat  # noqa: E402
import megamek_gym.sim.game_movement as game_movement  # noqa: E402
import megamek_gym.sim.game_psr as game_psr  # noqa: E402
import megamek_gym.sim.melee as melee  # noqa: E402
from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402
from megamek_gym.sim.unit import Location  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mirror_draw_diagnosis import round_series  # noqa: E402

ROUND_FEATURES = ("train", "clamp", "native")
# Where a limb's damage goes once it is destroyed (and what takes the limb with it)
_PARENT = {Location.RA: Location.RT, Location.LA: Location.LT}


# ---------------------------------------------------------------------------
# Round feature
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def round_feature(mode: str, own_cap: int):
    """Patch the sim env's spatial flatten so the round feature is read against ``own_cap``
    (``train`` / ``clamp``); ``native`` leaves it alone. Restored on exit."""
    if mode not in ROUND_FEATURES:
        raise ValueError(f"round feature {mode!r}: one of {ROUND_FEATURES}")
    orig = sim_env.flatten_observation_spatial
    if mode == "native":
        yield
        return

    def patched(obs_dict, *args, **kwargs):
        rnd = obs_dict.get("round", 0)
        kwargs["max_game_rounds"] = own_cap if mode == "train" else max(own_cap, rnd)
        return orig(obs_dict, *args, **kwargs)

    sim_env.flatten_observation_spatial = patched
    try:
        yield
    finally:
        sim_env.flatten_observation_spatial = orig


# ---------------------------------------------------------------------------
# Recording hooks
# ---------------------------------------------------------------------------

def weapon_lost(unit, idx: int) -> bool:
    """Destroyed, its location destroyed or breached (running dry does not count)."""
    w = unit.template.weapons[idx]
    return bool(unit.weapon_destroyed[idx] or unit.loc_destroyed[w.location] or unit.weapon_breached(idx))


def _loc_hp(unit, loc: Location) -> list[int]:
    a = unit.armor[loc]
    return [int(a[0]), int(a[2])]


def _usable(unit) -> list[int]:
    return [i for i in range(len(unit.template.weapons))
            if not weapon_lost(unit, i) and unit.has_ammo_for(i)]


class Recorder:
    """Per-game recording state, filled by the hooks of ``hooks()``."""

    def __init__(self, weapon_idx: int):
        self.widx = weapon_idx
        self.game: Game | None = None
        self.rounds: dict[int, dict] = {}
        self.loss: dict | None = None
        self.ctx: dict | None = None      # the volley / phase an apply_damage call belongs to
        self.calls: list[dict] = []       # apply_damage calls on the RL unit inside the current volley

    def start(self, game: Game) -> None:
        self.game, self.rounds, self.loss, self.ctx, self.calls = game, {}, None, None, []

    # -- round context, as the firing phase starts ------------------------
    def firing_starts(self, game: Game) -> None:
        if game is not self.game:
            return
        rl, opp = game.rl_unit, game.opp_units[0]
        wloc = rl.template.weapons[self.widx].location
        rec = {"r": game.round, "rl_first": bool(game.rl_moves_first)}
        if rl.x >= 0 and opp.x >= 0:
            rec["d"] = game.board.hex_distance(rl.x, rl.y, opp.x, opp.y)
            rec["sees"] = [bool(firing.unit_los(rl, opp, game.board, game.los_table)[0]),
                           bool(firing.unit_los(opp, rl, game.board, game.los_table)[0])]
        for side, u in (("rl", rl), ("opp", opp)):
            rec[side] = {"facing": u.facing, "move": u.movement_type, "hexes": u.moved_hexes,
                         "prone": bool(u.prone), "ok": _usable(u), "destroyed": bool(u.destroyed)}
        rec["rl"]["wloc_hp"] = _loc_hp(rl, wloc)
        if wloc in _PARENT:
            rec["rl"]["parent_hp"] = _loc_hp(rl, _PARENT[wloc])
        rec["rl"]["weapon_ok"] = not weapon_lost(rl, self.widx)
        rec["volleys"] = {}
        self.rounds[game.round] = rec

    # -- volleys ----------------------------------------------------------
    def volley(self, volley, result_fn):
        g = self.game
        if g is None or (volley.attacker is not g.rl_unit and volley.target is not g.rl_unit):
            return result_fn()
        side = "rl" if volley.attacker is g.rl_unit else "opp"
        self.ctx = {"src": "fire", "side": side}
        self.calls = []
        res = result_fn()
        shots = []
        calls = iter(self.calls)
        for h in res.get("hits") or []:
            s = [h["weapon"], h.get("tn"), bool(h.get("hit")), h.get("location"), h.get("damage", 0)]
            shots.append(s)
            # one apply_damage call per landed direct-fire hit that did not strike cover
            if volley.target is g.rl_unit and h.get("hit") and not h.get("cover") and "missiles" not in h:
                c = next(calls, None)
                if c is not None and c.get("lost_here"):
                    self.loss.update({"weapon": h["weapon"], "tn": h.get("tn"), "table": volley.side,
                                      "cover": bool(volley.cover), "dist": volley.dist})
        rec = self.rounds.get(g.round)
        if rec is not None:
            rec["volleys"][side] = {"side": volley.side, "cover": bool(volley.cover), "dist": volley.dist,
                                    "twist": volley.twist, "flip": bool(volley.flip_arms), "shots": shots}
        self.ctx, self.calls = None, []
        return res

    # -- damage calls -----------------------------------------------------
    def damage(self, label: str, target, loc, dmg, call):
        g = self.game
        if g is None or target is not g.rl_unit:
            return call()
        u = target
        wloc = u.template.weapons[self.widx].location
        before = weapon_lost(u, self.widx)
        hp_before = _loc_hp(u, loc)
        wloc_before = _loc_hp(u, wloc)
        out = call()
        c = {"label": label, "loc": loc.name, "dmg": dmg}
        if not before and weapon_lost(u, self.widx) and self.loss is None:
            if u.loc_destroyed[wloc] and loc == wloc:
                mech = "arm"
            elif u.loc_destroyed[wloc]:
                mech = "transfer"
            elif u.weapon_destroyed[self.widx]:
                mech = "critical"
            else:
                mech = "other"
            src = label if self.ctx is not None or label != "fire" else "fire-other"
            self.loss = {"round": g.round, "src": src, "loc": loc.name, "dmg": dmg, "mech": mech,
                         "loc_hp_before": hp_before, "wloc_hp_before": wloc_before,
                         "d": (g.board.hex_distance(u.x, u.y, g.opp_units[0].x, g.opp_units[0].y)
                               if u.x >= 0 and g.opp_units[0].x >= 0 else None)}
            c["lost_here"] = True
        if label == "fire" and self.ctx is not None:
            self.calls.append(c)
        return out

    def after_step(self) -> None:
        """A loss no damage call explains (hull breach): recorded where it showed."""
        g = self.game
        if g is not None and self.loss is None and weapon_lost(g.rl_unit, self.widx):
            self.loss = {"round": g.round_log[-1]["round"] if g.round_log else g.round,
                         "src": "other", "mech": "other"}


@contextlib.contextmanager
def hooks(rec: Recorder):
    """Install the recording hooks; restore every patched name on exit."""
    saved = []

    def patch(obj, name, new):
        # the object's own attribute, or None when it is inherited (a mixin's method on Game):
        # restoring an inherited one by setattr would pin it on the class and hide later patches
        # of the mixin (tests/test_rl_physical.py after this tool's tests in one worker)
        saved.append((obj, name, vars(obj).get(name), name in vars(obj)))
        setattr(obj, name, new)

    def damage_hook(module, label):
        orig = module.apply_damage

        def wrapped(target, loc, damage, *a, **k):
            return rec.damage(label, target, loc, damage, lambda: orig(target, loc, damage, *a, **k))
        patch(module, "apply_damage", wrapped)

    damage_hook(firing, "fire")
    damage_hook(melee, "physical")
    damage_hook(game_psr, "fall")
    damage_hook(game_movement, "move")

    orig_volley = game_combat.resolve_volley
    patch(game_combat, "resolve_volley",
          lambda v, board, rng=None: rec.volley(v, lambda: orig_volley(v, board, rng)))

    orig_fire = Game._resolve_firing

    def resolve_firing(self):
        rec.firing_starts(self)
        return orig_fire(self)
    patch(Game, "_resolve_firing", resolve_firing)
    try:
        yield
    finally:
        for obj, name, val, own in reversed(saved):
            if own:
                setattr(obj, name, val)
            else:
                delattr(obj, name)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def run(checkpoint: str, seeds: list[int], cap: int | None = None, feature: str = "train",
        weapon: str | None = None, config_path: str | None = None) -> tuple[MegaMekConfig, int, str | None, list[dict]]:
    cfg = (MegaMekConfig.load(config_path) if config_path
           else MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint)))
    own_cap = cfg.max_game_rounds
    if cap is not None:
        cfg.max_game_rounds = cap
    cfg.env_index = 0
    env = sim_env.MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(checkpoint, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    names = None
    wloc = None
    games = []
    with round_feature(feature, own_cap):
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            game = env._game
            if names is None:
                names = [w.name for w in game.rl_unit.template.weapons]
            widx = names.index(weapon) if weapon else 0
            wloc = Location(game.rl_unit.template.weapons[widx].location).name
            rec = Recorder(widx)
            rec.start(game)
            done = False
            with hooks(rec):
                while not done:
                    action = select_action_greedy(agent, obs, info["action_mask"], device)
                    obs, _, term, trunc, info = env.step(action)
                    done = term or trunc
                    rec.after_step()
            outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
            games.append({"seed": seed, "outcome": outcome, "rounds": len(game.round_log),
                          "weapon": names[widx], "loss": rec.loss,
                          "rounds_fire": [rec.rounds[r] for r in sorted(rec.rounds)],
                          "round_series": round_series(game),
                          "starts": [list(h) for h in game.deploy_hexes[:2]]})
    env.close()
    return cfg, own_cap, wloc, games


def opponent_weapon_names(cfg: MegaMekConfig) -> list[str]:
    """The first opponent's weapon names, in template order (the indices of ``ok``)."""
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    opp = cfg.opponent_unit[0] if isinstance(cfg.opponent_unit, list) else cfg.opponent_unit
    return [w.name for w in UNIT_TEMPLATES[opp].weapons]


def _seeds(args) -> list[int]:
    if args.seed_list:
        return [int(s) for s in Path(args.seed_list).read_text().split()]
    return list(range(args.seed_base, args.seed_base + args.num_games))


def write_json(path: str, data) -> None:
    raw = json.dumps(data).encode()
    Path(path).write_bytes(gzip.compress(raw) if path.endswith(".gz") else raw)


def read_json(path: str):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def outcome_at(g: dict, cap: int) -> str:
    """The outcome the same game has under a cap of ``cap`` rounds (``CAP``: a draw at the cap)."""
    if g["rounds"] > cap:
        return "CAP"
    if g["outcome"] == "DRAW" and g["rounds"] >= cap:
        return "CAP"
    return g["outcome"]


def p_hit(tn) -> float:
    """P(2d6 >= tn)."""
    if tn is None:
        return 0.0
    return sum(1 for a in range(1, 7) for b in range(1, 7) if a + b >= tn) / 36


def p_location(side: str, loc_name: str) -> float:
    """Share of the 2d6 location roll on ``side``'s table that hits ``loc_name``."""
    from megamek_gym.sim import unit as U
    table = {"front": U.HIT_TABLE_FRONT, "left": U.HIT_TABLE_LEFT, "right": U.HIT_TABLE_RIGHT,
             "rear": U.HIT_TABLE_REAR}[side]
    w = {r: (6 - abs(r - 7)) / 36 for r in range(2, 13)}
    return sum(w[r] for r, loc in table.items() if loc.name == loc_name)


def _names(opp_weapon) -> tuple[str, ...]:
    """``"AC/20"``, ``"A,B"`` or a sequence of names -> a tuple of names."""
    if isinstance(opp_weapon, str):
        return tuple(n.strip() for n in opp_weapon.split(",") if n.strip())
    return tuple(opp_weapon)


def weapon_label(names) -> str:
    """Key label of a weapon list: each name's first word, lower-cased, joined by ``+``
    (``AC/20`` -> ``ac``, ``Snub-Nose PPC,Light PPC`` -> ``snub-nose+light``)."""
    return "+".join(dict.fromkeys(re.split(r"[/ ]", n)[0].lower() for n in _names(names)))


def weapon_reach(names) -> int:
    """Longest long range of the named weapons (each read from the first sim template that
    carries it: a weapon type has one range bracket)."""
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    ranges = []
    for n in _names(names):
        w = next((w for t in UNIT_TEMPLATES.values() for w in t.weapons if w.name == n), None)
        if w is None:
            raise ValueError(f"opponent weapon {n!r}: no sim template carries it")
        ranges.append(w.long_range)
    return max(ranges)


def opp_weapon_indices(data: dict, names) -> list[int]:
    """Indices (in the opponent's ``ok`` lists) of the named weapons: from the record's
    ``opp_weapons``, else from its checkpoint's config, else ``[0]`` (the behaviour before)."""
    names = _names(names)
    opp = data.get("opp_weapons")
    if opp is None and data.get("checkpoint"):
        try:
            opp = opponent_weapon_names(MegaMekConfig.from_saved(load_config_from_checkpoint(data["checkpoint"])))
        except Exception as e:  # noqa: BLE001 - a record whose checkpoint is gone
            print(f"weapon_loss: opponent weapons of {data.get('checkpoint')} not readable ({e})",
                  file=sys.stderr)
            opp = None
    if opp is None:
        print("weapon_loss: record without the opponent's weapon list; taking its first weapon as "
              f"{', '.join(names)}", file=sys.stderr)
        return [0]
    idx = [i for i, n in enumerate(opp) if n in names]
    if not idx:
        raise ValueError(f"opponent weapons {opp} carry none of {names}")
    return idx


def exposure(g: dict, opp_weapon, own_cap: int) -> dict:
    """Shots of ``opp_weapon`` (a name, a comma-separated list or a sequence of names) at the RL
    unit while its watched weapon was intact, rounds 1..own_cap (for a lost weapon, up to and
    including the round it was lost)."""
    names = _names(opp_weapon)
    shots = hits = loc_hits = 0
    expected = 0.0
    tns, sides = [], Counter()
    for r in g["rounds_fire"]:
        if r["r"] > own_cap or not r["rl"]["weapon_ok"]:
            break
        v = r["volleys"].get("opp")
        if not v:
            continue
        for s in v["shots"]:
            if s[0] not in names:
                continue
            shots += 1
            tns.append(s[1])
            sides[v["side"]] += 1
            expected += p_hit(s[1]) * p_location(v["side"], g.get("_wloc"))
            if s[2]:
                hits += 1
                if s[3] == g.get("_wloc"):
                    loc_hits += 1
    return {"shots": shots, "hits": hits, "loc_hits": loc_hits, "tns": tns, "sides": sides,
            "expected_loc_hits": expected}


def report(specs: list[str], own_cap: int, caps: list[int], opp_weapon, early: int) -> dict:
    names = _names(opp_weapon)
    wlabel = weapon_label(names)
    by_arm: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for spec in specs:
        label, path = spec.split("=", 1)
        arm, seed = label.split(":", 1)
        data = read_json(path)
        by_arm[arm].append((seed, data["games"], data))
    out: dict = {"arms": {}}
    for arm, runs in by_arm.items():
        A: dict = {"runs": {}}
        all_games = []
        for seed, games, data in runs:
            wloc_name = data.get("weapon_location")
            for g in games:
                g["_wloc"] = wloc_name
            all_games += games
            n = len(games)
            lost = [g for g in games if g["loss"] and g["loss"]["round"] <= own_cap]
            idx = opp_weapon_indices(data, names)
            for g in games:
                g["_opp_idx"] = idx
            exs = [exposure(g, names, own_cap) for g in games]
            Ks = sum(1 for g in lost if g["loss"]["src"] == "fire" and g["loss"].get("weapon") in names)
            Ss, Hs, Qs = (sum(e[k] for e in exs) for k in ("shots", "hits", "loc_hits"))
            A["runs"][seed] = {"games": n, "lost": len(lost),
                               "decomp": {"shots_per_game": Ss / n, "hit_rate": Hs / Ss if Ss else None,
                                          "loc_share": Qs / Hs if Hs else None,
                                          "loss_per_loc_hit": Ks / Qs if Qs else None, "losses": Ks},
                               "outcomes_at": {c: dict(Counter(outcome_at(g, c) for g in games)) for c in caps}}
        n = len(all_games)
        lost = [g for g in all_games if g["loss"] and g["loss"]["round"] <= own_cap]
        A["games"], A["lost"] = n, len(lost)
        A["loss_src"] = dict(Counter(f'{g["loss"]["src"]}:{g["loss"].get("weapon") or "-"}' for g in lost))
        A["loss_mech"] = dict(Counter(g["loss"]["mech"] for g in lost))
        A["loss_round_median"] = st.median([g["loss"]["round"] for g in lost]) if lost else None
        A["loss_round_hist"] = dict(sorted(Counter(min(g["loss"]["round"], 21) for g in lost).items()))
        fire_losses = [g["loss"] for g in lost if g["loss"]["src"] == "fire" and g["loss"].get("tn") is not None]
        A["loss_table"] = dict(Counter(l["table"] for l in fire_losses))
        A["loss_dist"] = dict(sorted(Counter(l["dist"] for l in fire_losses).items()))
        A["loss_tn"] = dict(sorted(Counter(l["tn"] for l in fire_losses).items()))
        A["loss_cover"] = sum(l["cover"] for l in fire_losses)
        A["loss_round_by_src"] = {k: st.median([g["loss"]["round"] for g in lost if g["loss"]["src"] == k])
                                  for k in dict.fromkeys(g["loss"]["src"] for g in lost)}  # first-seen order
        A["loss_wloc_hp_before"] = dict(Counter(f'{l["wloc_hp_before"][0]}/{l["wloc_hp_before"][1]}'
                                                for l in fire_losses).most_common(6))
        # Exposure decomposition over every game: losses by the opponent weapon
        # = games x shots-per-game x hit rate x share of hits on the location x losses per location hit
        ex = [exposure(g, names, own_cap) for g in all_games]
        S = sum(e["shots"] for e in ex)
        H = sum(e["hits"] for e in ex)
        Q = sum(e["loc_hits"] for e in ex)
        K = sum(1 for g in lost if g["loss"]["src"] == "fire" and g["loss"].get("weapon") in names)
        sides = Counter()
        for e in ex:
            sides.update(e["sides"])
        tns = [t for e in ex for t in e["tns"]]
        A["decomp"] = {"expected_loc_hits": sum(e["expected_loc_hits"] for e in ex),
                       "shots_per_game": S / n, "hit_rate": H / S if S else None,
                       "loc_share": Q / H if H else None, "loss_per_loc_hit": K / Q if Q else None,
                       "losses_by_weapon_per_game": K / n, "shots": S, "hits": H, "loc_hits": Q, "losses": K,
                       "tn_mean": float(np.mean(tns)) if tns else None,
                       "sides": {k: v / S for k, v in sides.items()} if S else {}}
        # The situation in the early rounds (1..early) of every game while the weapon is intact
        rows = []
        for g in all_games:
            for r in g["rounds_fire"]:
                if r["r"] > early or not r["rl"]["weapon_ok"] or "d" not in r:
                    continue
                v = r["volleys"].get("opp") or {}
                rows.append({"d": r["d"], "opp_sees": r["sees"][1], "rl_hexes": r["rl"]["hexes"],
                             "rl_move": r["rl"]["move"], "rl_first": r["rl_first"],
                             "usable": any(i in r["opp"]["ok"] for i in g["_opp_idx"]),
                             "side": v.get("side"), "cover": v.get("cover"),
                             "shot": any(s[0] in names for s in v.get("shots", []))})
        if rows:
            m = len(rows)
            reach = weapon_reach(names)
            A["early"] = {
                "rounds": m,
                "d_mean": float(np.mean([x["d"] for x in rows])),
                f"d_le_{reach}_seen_{wlabel}": sum(x["d"] <= reach and x["opp_sees"] and x["usable"] for x in rows) / m,
                "d_hist": {k: v / m for k, v in sorted(Counter(min(x["d"], 12) for x in rows).items())},
                "opp_sees": sum(x["opp_sees"] for x in rows) / m,
                f"{wlabel}_shot_rounds": sum(x["shot"] for x in rows) / m,
                "rl_hexes_mean": float(np.mean([x["rl_hexes"] for x in rows])),
                "rl_move": {k: v / m for k, v in Counter(x["rl_move"] for x in rows).items()},
                "rl_first": sum(x["rl_first"] for x in rows) / m,
                "side_when_shot": dict(Counter(x["side"] for x in rows if x["side"])),
                "cover_when_shot": sum(bool(x["cover"]) for x in rows if x["side"]),
            }
        # Cap draws at own_cap, followed to the later caps
        cd = [g for g in all_games if outcome_at(g, own_cap) == "CAP"]
        A["cap_draws"] = len(cd)
        A["cap_draws_at"] = {c: dict(Counter(outcome_at(g, c) for g in cd)) for c in caps}
        A["cap_draws_lost_weapon"] = sum(bool(g["loss"] and g["loss"]["round"] <= own_cap) for g in cd)
        A["cap_draws_at_by_weapon"] = {
            k: {c: dict(Counter(outcome_at(g, c) for g in cd if bool(g["loss"] and g["loss"]["round"] <= own_cap) == (k == "lost")))
                for c in caps} for k in ("lost", "kept")}
        out["arms"][arm] = A
    return out


def _fmt(d) -> str:
    return json.dumps(d, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--config", default=None)
    r.add_argument("--num-games", type=int, default=100)
    r.add_argument("--seed-base", type=int, default=1)
    r.add_argument("--seed-list", default=None, help="whitespace-separated env seeds (overrides the range)")
    r.add_argument("--cap", type=int, default=None, help="round cap to play to (default: the checkpoint's)")
    r.add_argument("--round-feature", choices=ROUND_FEATURES, default="train")
    r.add_argument("--weapon", default=None, help="RL weapon to watch (default: its first)")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("specs", nargs="+")
    p.add_argument("--own-cap", type=int, default=40)
    p.add_argument("--caps", default="40,60,80,120,160")
    p.add_argument("--opp-weapon", default="AC/20",
                   help="opponent weapon(s) whose shots count as exposure: a name or a comma-separated list")
    p.add_argument("--early", type=int, default=15)
    p.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cfg, own_cap, wloc, games = run(args.checkpoint, _seeds(args), args.cap, args.round_feature,
                                        args.weapon, args.config)
        wname = games[0]["weapon"] if games else args.weapon
        write_json(args.out, {"checkpoint": args.checkpoint, "own_cap": own_cap, "cap": cfg.max_game_rounds,
                              "round_feature": args.round_feature, "weapon": wname, "weapon_location": wloc,
                              "opp_weapons": opponent_weapon_names(cfg), "games": games})
        c = Counter(g["outcome"] if g["rounds"] < cfg.max_game_rounds or g["outcome"] != "DRAW" else "CAP"
                    for g in games)
        print(f"{len(games)} games, cap {cfg.max_game_rounds} ({args.round_feature}): {dict(c)}; "
              f"{wname} lost in {sum(bool(g['loss']) for g in games)}")
        return 0
    rep = report(args.specs, args.own_cap, [int(c) for c in args.caps.split(",")], args.opp_weapon, args.early)
    for arm, A in rep["arms"].items():
        print(f"== {arm}")
        for k, v in A.items():
            print(f"  {k}: {_fmt(v)}")
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
