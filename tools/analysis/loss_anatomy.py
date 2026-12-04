"""Anatomy of the losses (and wins) of a checkpoint's greedy games: how each unit is destroyed,
what disabled it first, and the expected exchange in the rounds before.

Eval-only and record-only, on the seeding of ``mirror_draw_diagnosis.py`` / ``weapon_loss.py``
(one env seed per game: a seed is the same game in all three tools, up to the cap).

``run`` plays greedy games with hooks that only read state (no dice drawn, no state changed) and
writes one JSON record per game:

* everything ``weapon_loss.run`` records (``rounds_fire``: per round as the firing phase starts
  distance, line of sight, facings, movement, who moved first, usable weapons; per volley hit
  table side, partial cover, range, every shot; ``round_series``);
* ``exp``: per round the fire-control plan's expected damage of each side against the other
  (``Game._fire_plan``, the plan the phase resolves: [RL → opp, opp → RL]); ``None`` when a side
  had no plan that round;
* ``events``: every damage call on either unit (weapon fire, kick / punch, fall, movement:
  ``apply_damage`` of ``firing`` / ``melee`` / ``game_psr`` / ``game_movement``) and every phase
  method of the round loop, each reduced to what changed on the unit: location destroyed, engine /
  gyro hits, actuator / hip hits, pilot hits, unconscious, prone, an ammunition bin that exploded,
  shutdown, destroyed. A call that changed only armor / structure is kept as damage only;
* ``end``: per side, the innermost call or phase in which the unit became destroyed, with its
  ``cause``: ``ammo_explosion`` (a bin's slot hit with shots left: Java's auto-eject or the
  location lost), ``head`` (head destroyed or cockpit hit), ``ct`` (center torso destroyed),
  ``engine`` (third engine hit; ``via`` ``critical`` or ``side_torso`` when a side torso took its
  engine slots), ``pilot`` (pilot killed by hits: head hits, falls, explosions, heat), ``off_board``
  (pushed / skidded off the board), ``breach`` (hull breach), ``other``; ``label`` = the damage
  source (``fire`` / ``physical`` / ``fall`` / ``move``) or the phase (``phase:<name>``).

``report`` reads ``run`` records (``LABEL=path`` ...) and prints per label the loss / win anatomy
(``--json`` for the table rows).

Usage:
    poetry run python tools/analysis/loss_anatomy.py run --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 1000 --seed-base 1 --out rec.json.gz
    poetry run python tools/analysis/loss_anatomy.py report cell:9401=rec.json.gz ... [--json out.json]
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import megamek_gym.sim.env as sim_env  # noqa: E402
import megamek_gym.sim.firing as firing  # noqa: E402
import megamek_gym.sim.game_movement as game_movement  # noqa: E402
import megamek_gym.sim.game_psr as game_psr  # noqa: E402
import megamek_gym.sim.melee as melee  # noqa: E402
from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402
from megamek_gym.sim.unit import Location  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weapon_loss  # noqa: E402
from mirror_draw_diagnosis import round_series  # noqa: E402

# Round-loop methods whose effect on the units is recorded as a phase event
PHASES = ("_move_all_opponents", "_execute_move", "_resolve_movement_end", "_resolve_firing",
          "_resolve_physical", "_resolve_heat", "_resolve_end_phase")
SIDES = ("rl", "opp")


def state(u) -> dict:
    """What the recorder compares before / after a call (read-only)."""
    return {
        "destroyed": bool(u.destroyed),
        "loc_destroyed": [bool(x) for x in u.loc_destroyed],
        "hp": [int(sum(a)) for a in u.armor],
        "engine": int(u.engine_hits),
        "gyro": int(u.gyro_hits),
        "pilot": int(u.pilot_hits),
        "unconscious": bool(u.unconscious),
        "crew_dead": bool(u.crew_dead or u.crew_killed),
        "ejected": bool(u.crew_ejected),
        "cockpit": int(getattr(u, "cockpit_hits", 0)),
        "prone": bool(u.prone),
        "shutdown": bool(u.shutdown),
        "hip": [bool(x) for x in u.hip_hits],
        "leg_act": [int(x) for x in u.leg_actuator_hits],
        "ammo_hit": [bool(x) for x in u.ammo_slot_hit],
        "ammo": [int(x) for x in u.ammo_remaining],
        "off_board": bool(getattr(u, "pushed_off_board", False)),
        "breaches": len(getattr(u, "breach_log", []) or []),
        "weapons_lost": sum(weapon_loss.weapon_lost(u, i) for i in range(len(u.template.weapons))),
    }


def diff(b: dict, a: dict) -> dict:
    """What changed between two ``state`` dicts (empty: nothing)."""
    d: dict = {}
    dmg = sum(b["hp"]) - sum(a["hp"])
    if dmg:
        d["dmg"] = dmg
    locs = [Location(i).name for i in range(len(a["loc_destroyed"]))
            if a["loc_destroyed"][i] and not b["loc_destroyed"][i]]
    if locs:
        d["loc_lost"] = locs
    for k in ("engine", "gyro", "pilot", "cockpit", "breaches", "weapons_lost"):
        if a[k] != b[k]:
            d[k] = a[k] - b[k]
    for k in ("unconscious", "prone", "shutdown", "destroyed", "crew_dead", "ejected", "off_board"):
        if a[k] != b[k]:
            d[k] = a[k]
    if a["hip"] != b["hip"] or a["leg_act"] != b["leg_act"]:
        d["leg_crit"] = True
    boom = [i for i in range(len(a["ammo_hit"]))
            if a["ammo_hit"][i] and not b["ammo_hit"][i] and b["ammo"][i] > 0]
    if boom:
        d["ammo_boom"] = boom
    return d


def cause(d: dict, b: dict, a: dict) -> tuple[str, str | None]:
    """Cause of a destruction from the change ``d`` it came with (priority order)."""
    if d.get("off_board"):
        return "off_board", None
    if d.get("ammo_boom"):
        return "ammo_explosion", None
    lost = set(d.get("loc_lost", ()))
    if "HD" in lost or d.get("cockpit"):
        return "head", None
    if "CT" in lost:
        return "ct", None
    if a["engine"] >= 3 and b["engine"] < 3:
        return "engine", ("side_torso" if lost & {"RT", "LT"} else "critical")
    if a["crew_dead"] and not b["crew_dead"]:
        return "pilot", None
    if d.get("breaches"):
        return "breach", None
    return "other", None


class Anatomy:
    """Per-game recording state of the anatomy hooks."""

    def __init__(self):
        self.game: Game | None = None
        self.events: list[dict] = []
        self.end: dict = {}
        self.exp: dict[int, list] = {}
        self.phase: str | None = None

    def start(self, game: Game) -> None:
        self.game, self.events, self.end, self.exp, self.phase = game, [], {}, {}, None

    def side(self, u) -> str | None:
        g = self.game
        if g is None:
            return None
        if u is g.rl_unit:
            return "rl"
        if g.opp_units and u is g.opp_units[0]:
            return "opp"
        return None

    def _units(self):
        g = self.game
        return (("rl", g.rl_unit), ("opp", g.opp_units[0]))

    def wrap_damage(self, label: str, target, loc, dmg, call):
        s = self.side(target)
        if s is None:
            return call()
        b = state(target)
        out = call()
        a = state(target)
        self._record(s, label, b, a, loc=loc.name if hasattr(loc, "name") else str(loc), hit=int(dmg))
        return out

    def wrap_phase(self, name: str, call):
        g = self.game
        if g is None or not g.opp_units:
            return call()
        prev = self.phase
        self.phase = name
        before = {s: state(u) for s, u in self._units()}
        try:
            return call()
        finally:
            for s, u in self._units():
                self._record(s, "phase:" + name, before[s], state(u), phase_level=True)
            self.phase = prev

    def _record(self, side: str, label: str, b: dict, a: dict, loc: str | None = None,
                hit: int | None = None, phase_level: bool = False) -> None:
        d = diff(b, a)
        if not d:
            return
        g = self.game
        ev = {"r": g.round, "side": side, "label": label, "phase": self.phase, **d}
        if loc is not None:
            ev["loc"], ev["hit"] = loc, hit
        if not phase_level:
            self.events.append(ev)
        elif any(k not in ("dmg", "weapons_lost") for k in d):
            # a phase-level change is kept for what its calls did not record (crew, heat, falls'
            # pilot rolls, shutdown); damage is in the call events
            self.events.append(ev)
        if d.get("destroyed") and side not in self.end:
            c, via = cause(d, b, a)
            self.end[side] = {"r": g.round, "label": label, "phase": self.phase, "cause": c, "via": via,
                              "loc": loc, "change": d}

    def fire_plan(self, attacker, plan) -> None:
        s = self.side(attacker)
        if s is None:
            return
        rec = self.exp.setdefault(self.game.round, [None, None])
        rec[SIDES.index(s)] = round(float(plan.expected_damage), 3)


@contextlib.contextmanager
def hooks(rec: Anatomy):
    """Install the anatomy hooks (on top of whatever is installed); restore on exit."""
    saved = []

    def patch(obj, name, new):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, new)

    def damage_hook(module, label):
        orig = module.apply_damage

        def wrapped(target, loc, damage, *a, **k):
            return rec.wrap_damage(label, target, loc, damage, lambda: orig(target, loc, damage, *a, **k))
        patch(module, "apply_damage", wrapped)

    damage_hook(firing, "fire")
    damage_hook(melee, "physical")
    damage_hook(game_psr, "fall")
    damage_hook(game_movement, "move")

    def phase_hook(name):
        orig = getattr(Game, name)

        def wrapped(self, *a, **k):
            if self is not rec.game:
                return orig(self, *a, **k)
            return rec.wrap_phase(name, lambda: orig(self, *a, **k))
        patch(Game, name, wrapped)

    for name in PHASES:
        phase_hook(name)

    orig_plan = Game._fire_plan

    def fire_plan(self, attacker, target):
        plan = orig_plan(self, attacker, target)
        if self is rec.game:
            rec.fire_plan(attacker, plan)
        return plan
    patch(Game, "_fire_plan", fire_plan)
    try:
        yield
    finally:
        for obj, name, val in reversed(saved):
            setattr(obj, name, val)


def run(checkpoint: str, seeds: list[int], config_path: str | None = None) -> tuple[MegaMekConfig, list[dict]]:
    cfg = (MegaMekConfig.load(config_path) if config_path
           else MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint)))
    cfg.env_index = 0
    env = sim_env.MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(checkpoint, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    games = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        game = env._game
        wrec = weapon_loss.Recorder(0)
        wrec.start(game)
        arec = Anatomy()
        arec.start(game)
        done = False
        with weapon_loss.hooks(wrec), hooks(arec):
            while not done:
                action = select_action_greedy(agent, obs, info["action_mask"], device)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
        outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
        hp0 = [int(sum(sum(v) for v in u.template.armor.values())) for u in (game.rl_unit, game.opp_units[0])]
        games.append({"seed": seed, "outcome": outcome, "rounds": len(game.round_log), "hp0": hp0,
                      "end": arec.end, "events": arec.events,
                      "exp": [[r, *arec.exp[r]] for r in sorted(arec.exp)],
                      "rounds_fire": [wrec.rounds[r] for r in sorted(wrec.rounds)],
                      "round_series": round_series(game),
                      "starts": [list(h) for h in game.deploy_hexes[:2]]})
    env.close()
    return cfg, games


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--config", default=None)
    r.add_argument("--num-games", type=int, default=100)
    r.add_argument("--seed-base", type=int, default=1)
    r.add_argument("--seed-list", default=None)
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    seeds = weapon_loss._seeds(args)
    cfg, games = run(args.checkpoint, seeds, args.config)
    weapon_loss.write_json(args.out, {"checkpoint": args.checkpoint, "cap": cfg.max_game_rounds,
                                      "rl_unit": cfg.rl_unit, "board": cfg.board, "games": games})
    from collections import Counter
    print(f"{len(games)} games: {dict(Counter(g['outcome'] for g in games))}; RL end causes "
          f"{dict(Counter(g['end'].get('rl', {}).get('cause') for g in games if g['outcome'] == 'LOSS'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
