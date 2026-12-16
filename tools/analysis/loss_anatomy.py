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
* ``events``: every outermost damage call on either unit (a call nested in one on the same unit, an
  ammunition explosion inside the hit that set it off, is part of it; weapon fire, kick / punch, fall, movement:
  ``apply_damage`` of ``firing`` / ``melee`` / ``game_psr`` / ``game_movement``) and every phase
  method of the round loop, each reduced to what changed on the unit: location destroyed, engine /
  gyro hits, actuator / hip hits, pilot hits, unconscious, prone, an ammunition bin that exploded,
  shutdown, destroyed. A call that changed only armor / structure is kept as damage only;
* ``end``: per side, the outermost call or phase in which the unit became destroyed, with its
  ``cause``: ``ammo_explosion`` (a bin's slot hit with shots left: Java's auto-eject or the
  location lost), ``head`` (head destroyed or cockpit hit), ``ct`` (center torso destroyed),
  ``engine`` (third engine hit; ``via`` ``critical`` or ``side_torso`` when a side torso took its
  engine slots), ``pilot`` (pilot killed by hits: head hits, falls, explosions, heat), ``off_board``
  (pushed / skidded off the board), ``breach`` (hull breach), ``other``; ``label`` = the damage
  source (``fire`` / ``physical`` / ``fall`` / ``move``) or the phase (``phase:<name>``).

``report`` reads ``run`` records (``LABEL=path`` ...) and prints per label the loss / win anatomy
(``--json`` for the table rows).

``run --arm`` plays the games under one physical-phase arm (the fixed melee baseline arms of
docs/experiments/2026-12-04-melee-baseline-arms.md): ``base`` (the RL unit never attacks physically:
the sim's default), ``rlphys`` (the RL unit declares Princess's own physical choice for it, the
phase's ``rule_choice`` = ``rl_physical: princess``), ``nophys`` (nobody attacks physically:
``Game.princess_physical`` off). In every arm a record-only ``rl_physical_policy`` hook lists the
RL unit's physical turns (``phys_turns``: round, options, the rule's choice and its P(hit) x damage,
declared or not) and a record-only wrap of ``Game._build_firing_report`` the expected-damage
reward's melee inputs per round (``xm``: Princess's ``opp_melee_expected`` that the reward charges,
and the same quantity for the RL unit -- the term the reward does not have); ``phys`` counts the
physical attacks / hits / damage per side and the adjacent rounds. ``compare`` reads such records
(``GROUP:ARM:SEED=path``) and prints per group each arm against ``base`` on the same env seeds.

Usage:
    poetry run python tools/analysis/loss_anatomy.py run --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 1000 --seed-base 1 --out rec.json.gz [--arm base|rlphys|nophys]
    poetry run python tools/analysis/loss_anatomy.py report cell:9401=rec.json.gz ... [--json out.json]
    poetry run python tools/analysis/loss_anatomy.py compare cell:base:9401=a.json.gz cell:rlphys:9401=b.json.gz ...
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np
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
from megamek_gym.sim.game_combat import _arms_that_will_fire  # noqa: E402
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
        self.phys_turns: list[list] = []
        self.xm: list[list] = []
        self.in_mirror = False
        self._in_damage: set[str] = set()     # sides inside a recorded damage call

    def start(self, game: Game) -> None:
        self.game, self.events, self.end, self.exp, self.phase = game, [], {}, {}, None
        self.phys_turns, self.xm, self.in_mirror = [], [], False
        self._in_damage = set()

    def physical_hook(self, arm: str):
        """The live game's ``rl_physical_policy`` for ``arm``: records the RL unit's physical
        turn (round, options, the rule's choice, its P(hit) x damage, declared); declares the
        rule's choice under ``rlphys`` (= ``rl_physical: princess``), nothing otherwise."""
        def hook(game, phase):
            rule = phase.rule_choice
            declare = rule if arm == "rlphys" else None
            if game is self.game:
                self.phys_turns.append([
                    game.round, len(phase.options),
                    None if rule is None else rule["attack_type"],
                    0.0 if rule is None else round(float(rule["plain_expected_damage"]), 4),
                    declare is not None])
            return declare
        return hook

    def firing_report(self, game, report: dict) -> None:
        """The expected-damage reward's melee inputs this round: Princess's ``opp_melee_expected``
        (charged to the RL side) and the same quantity for the RL unit (``select_best_physical``
        on the arms its report will fire and its plan's torso, as ``_build_firing_report`` does for
        her units; 0 when it is destroyed, prone or shut down). Draws no dice."""
        if game is not self.game:
            return
        opp_x = float(sum(report.get("opp_melee_expected") or []))
        rl, rl_x = game.rl_unit, 0.0
        if not (rl.destroyed or rl.prone or rl.shutdown):
            self.in_mirror = True
            try:
                for opp in game.opp_units:
                    if opp.destroyed:
                        continue
                    sf, flipped = game._torso_after_firing(rl, opp)
                    a = melee.select_best_physical(
                        rl, opp, game.rng, arms_fired=_arms_that_will_fire(report.get("rl_weapons") or []),
                        board=game.board, secondary_facing=sf, arms_flipped=flipped)
                    if a is not None:
                        rl_x = max(rl_x, float(a["plain_expected_damage"]))
            finally:
                self.in_mirror = False
        self.xm.append([game.round, round(opp_x, 4), round(rl_x, 4)])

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
        if s is None or s in self._in_damage:
            # a call nested in one already recording the unit (an ammunition explosion's
            # ``apply_damage`` inside the hit that set it off): the outer call's change holds it
            return call()
        b = state(target)
        self._in_damage.add(s)
        try:
            out = call()
        finally:
            self._in_damage.discard(s)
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
        if s is None or self.in_mirror:
            return
        rec = self.exp.setdefault(self.game.round, [None, None])
        rec[SIDES.index(s)] = round(float(plan.expected_damage), 3)


@contextlib.contextmanager
def hooks(rec: Anatomy):
    """Install the anatomy hooks (on top of whatever is installed); restore on exit."""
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

    orig_report = Game._build_firing_report

    def build_firing_report(self, *a, **k):
        report = orig_report(self, *a, **k)
        rec.firing_report(self, report)
        return report
    patch(Game, "_build_firing_report", build_firing_report)
    try:
        yield
    finally:
        for obj, name, val, own in reversed(saved):
            if own:
                setattr(obj, name, val)
            else:
                delattr(obj, name)


ARMS = ("base", "rlphys", "nophys")


def physical_counts(game) -> dict:
    """Physical attacks / kicks / hits / damage per side [RL, opponents] from the round log, and
    the rounds whose physical phase began with both sides alive and adjacent."""
    rl_id = game.rl_unit.entity_id
    out = {k: [0, 0] for k in ("attacks", "kicks", "hits", "dmg")}
    out["adj_rounds"] = 0
    for e in game.round_log:
        snaps = e.get("phase_snapshots") or {}
        if "post_physical" in snaps:
            pre = snaps["post_firing"]
            rl, opps = pre[0], pre[1:]
            if not rl["destroyed"] and any(not o["destroyed"] for o in opps):
                out["adj_rounds"] += int(any(
                    not o["destroyed"] and game.board.hex_distance(rl["x"], rl["y"], o["x"], o["y"]) == 1
                    for o in opps))
        for r in e.get("physical_results") or []:
            i = 0 if r["attacker"] == rl_id else 1
            out["attacks"][i] += 1
            out["kicks"][i] += r["attack_type"] == "kick"
            hit = r.get("hit") if "hit" in r else any(p.get("hit") for p in r.get("punches", []))
            out["hits"][i] += int(bool(hit))
            out["dmg"][i] += int(r.get("damage", 0) or 0)
    return out


def run(checkpoint: str, seeds: list[int], config_path: str | None = None,
        arm: str = "base", policy=None) -> tuple[MegaMekConfig, list[dict]]:
    """``policy`` (optional): a factory ``policy(agent, device) -> chooser`` whose ``chooser(game, obs,
    info)`` returns the action and whose optional ``chooser.record(game)`` adds a dict under
    ``"policy"`` to the game's record (``approach_swap.py``); default the checkpoint's greedy action."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (expected one of {ARMS})")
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
        choose = policy(agent, device) if policy else None
        game = env._game
        wrec = weapon_loss.Recorder(0)
        wrec.start(game)
        arec = Anatomy()
        arec.start(game)
        game.princess_physical = arm != "nophys"
        game.rl_physical_policy = arec.physical_hook(arm)
        done = False
        try:
            with weapon_loss.hooks(wrec), hooks(arec):
                while not done:
                    action = (choose(game, obs, info) if choose
                              else select_action_greedy(agent, obs, info["action_mask"], device))
                    obs, _, term, trunc, info = env.step(action)
                    done = term or trunc
        finally:
            game.rl_physical_policy = None
            game.princess_physical = True
        outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
        hp0 = [int(sum(sum(v) for v in u.template.armor.values())) for u in (game.rl_unit, game.opp_units[0])]
        games.append({"seed": seed, "outcome": outcome, "rounds": len(game.round_log), "hp0": hp0,
                      "end": arec.end, "events": arec.events,
                      "exp": [[r, *arec.exp[r]] for r in sorted(arec.exp)],
                      "rounds_fire": [wrec.rounds[r] for r in sorted(wrec.rounds)],
                      "round_series": round_series(game),
                      "starts": [list(h) for h in game.deploy_hexes[:2]],
                      "arm": arm, "phys_turns": arec.phys_turns, "xm": arec.xm,
                      "phys": physical_counts(game),
                      "reward": {k: round(float(v), 4) for k, v in (info.get("reward_components") or {}).items()},
                      **({"policy": choose.record(game)} if hasattr(choose, "record") else {})})
    env.close()
    return cfg, games


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

RHO_FAV, RHO_EVEN = 1.2, 0.8
EARLY_CONTACT = 3
LAST_ROUNDS = 3
M_PHYS_SHARE = 0.30
CAUSES = ("ct", "ammo_explosion", "head", "engine", "pilot", "off_board", "breach", "other")
LEVERS = ("M", "unfav", "D", "N")
FALL_PHASES = {"_resolve_physical": "physical", "_resolve_firing": "fire", "_resolve_heat": "heat",
               "_resolve_end_phase": "end", "_execute_move": "move", "_move_all_opponents": "move",
               "_resolve_movement_end": "move"}


def rho_early(g: dict, k: int = EARLY_CONTACT) -> float | None:
    """Σ E(RL → opp) / Σ E(opp → RL) over the first ``k`` contact rounds (either expectation > 0);
    ``None`` without a contact round; ``inf`` when the opponent expected nothing."""
    rows = [(a or 0.0, b or 0.0) for _, a, b in g["exp"] if (a or 0.0) + (b or 0.0) > 0][:k]
    if not rows:
        return None
    dealt, recv = sum(a for a, _ in rows), sum(b for _, b in rows)
    return float("inf") if recv == 0 else dealt / recv


def rho_window(g: dict, which: str = "late", k: int = EARLY_CONTACT) -> float | None:
    """Like ``rho_early`` over the last ``k`` contact rounds (``late``) or every contact round
    (``all``). Descriptive only: a unit that has lost weapons expects less (endogenous)."""
    rows = [(a or 0.0, b or 0.0) for _, a, b in g["exp"] if (a or 0.0) + (b or 0.0) > 0]
    rows = rows[-k:] if which == "late" else rows
    if not rows:
        return None
    dealt, recv = sum(a for a, _ in rows), sum(b for _, b in rows)
    return float("inf") if recv == 0 else dealt / recv


def hp_left(g: dict, side: str, before_round: int | None = None) -> float:
    """Share of ``side``'s pristine armor + structure left, from the damage calls (before round
    ``before_round``, or over the game)."""
    lost = sum(e.get("dmg", 0) for e in g["events"] if e["side"] == side and not e["label"].startswith("phase:")
               and (before_round is None or e["r"] < before_round))
    return max(0.0, 1 - lost / g["hp0"][side_index(side)])


def rho_class(rho: float | None) -> str:
    if rho is None:
        return "N"
    return "fav" if rho >= RHO_FAV else ("even" if rho >= RHO_EVEN else "unfav")


def side_index(side: str) -> int:
    return SIDES.index(side)


def received(g: dict, side: str) -> tuple[int, int]:
    """(weapon + physical damage received, physical damage received) by ``side`` (round_series)."""
    i = side_index(side)
    tot = sum(r["dmg"][i] + r["phys"][i] for r in [_swap(r) for r in g["round_series"]])
    phys = sum(r["phys"][i] for r in [_swap(r) for r in g["round_series"]])
    return tot, phys


def _swap(r: dict) -> dict:
    """round_series ``dmg`` / ``phys`` are *dealt* [by RL, by opp]; as received [RL, opp]."""
    return {"dmg": [r["dmg"][1], r["dmg"][0]], "phys": [r["phys"][1], r["phys"][0]]}


def falls(g: dict, side: str) -> list[tuple[int, str]]:
    """(round, phase class) of every fall of ``side`` (prone set by a phase of the round loop)."""
    return [(e["r"], FALL_PHASES.get(e["phase"] or "", "other")) for e in g["events"]
            if e["side"] == side and e["label"].startswith("phase:") and e.get("prone") is True]


def melee_involved(g: dict, side: str) -> dict:
    """The pre-registered M test for the destroyed ``side``: the other side's kicks / punches dealt
    damage and (a) the destroying call is physical, (b) a fall in a physical phase within the last
    ``LAST_ROUNDS`` rounds before the end, or (c) physical share of damage received ≥ 30 %."""
    tot, phys = received(g, side)
    end = g["end"].get(side) or {}
    r_end = end.get("r", g["rounds"])
    a = end.get("label") == "physical"
    b = any(ph == "physical" and r_end - LAST_ROUNDS < r <= r_end for r, ph in falls(g, side))
    c = tot > 0 and phys / tot >= M_PHYS_SHARE
    return {"present": phys > 0, "M": phys > 0 and (a or b or c), "a": a, "b": b, "c": c}


def lever(g: dict, side: str = "rl") -> str:
    """Lever class of a destroyed ``side``'s game: M, else by the early exchange from its view."""
    if melee_involved(g, side)["M"]:
        return "M"
    rho = rho_early(g)
    if side == "opp" and rho is not None:
        rho = 0.0 if rho == float("inf") else (float("inf") if rho == 0 else 1.0 / rho)
    c = rho_class(rho)
    return {"fav": "D", "even": "D"}.get(c, c)


def moved_second_share(g: dict, contact_only: bool = False) -> float | None:
    """Share of rounds in which the RL unit moved second: every round from the first contact round
    on (initiative is rolled each round whatever the state: exogenous), or only the contact rounds
    (``contact_only``: descriptive; whether a round has contact depends on who moved last)."""
    contact = sorted(r for r, a, b in g["exp"] if (a or 0) + (b or 0) > 0)
    if not contact:
        return None
    rows = [not f["rl_first"] for f in g["rounds_fire"]
            if (f["r"] in set(contact) if contact_only else f["r"] >= contact[0])]
    return sum(rows) / len(rows) if rows else None


def last_state(g: dict, side: str, end_r: int) -> dict:
    """Firing-phase state of the last ``LAST_ROUNDS`` rounds up to ``end_r`` from ``side``'s view."""
    me, other = ("rl", "opp") if side == "rl" else ("opp", "rl")
    rows = [f for f in g["rounds_fire"] if end_r - LAST_ROUNDS < f["r"] <= end_r and "d" in f]
    series = {r["r"]: r for r in g["round_series"]}
    out = {"n": len(rows), "d": [], "seen": 0, "sees": 0, "second": 0, "prone": 0, "cover_on_me": 0,
           "cover_on_other": 0, "shots_on_other": 0, "shots_on_me": 0, "side_on_me": Counter(), "heat": []}
    i = side_index(side)
    for f in rows:
        out["d"].append(f["d"])
        out["seen"] += bool(f["sees"][1 - i])
        out["sees"] += bool(f["sees"][i])
        out["second"] += (not f["rl_first"]) if side == "rl" else bool(f["rl_first"])
        out["prone"] += bool(f[me]["prone"])
        v_on_me = f["volleys"].get(other)
        v_on_other = f["volleys"].get(me)
        if v_on_me and v_on_me["shots"]:
            out["shots_on_me"] += 1
            out["cover_on_me"] += bool(v_on_me["cover"])
            out["side_on_me"][v_on_me["side"]] += 1
        if v_on_other and v_on_other["shots"]:
            out["shots_on_other"] += 1
            out["cover_on_other"] += bool(v_on_other["cover"])
        if f["r"] in series and series[f["r"]]["heat"][i] is not None:
            out["heat"].append(series[f["r"]]["heat"][i])
    return out


def summarize(games: list[dict]) -> dict:
    """The anatomy tables of one set of games (one cell or a pool)."""
    n = len(games)
    W = [g for g in games if g["outcome"] == "WIN"]
    L = [g for g in games if g["outcome"] == "LOSS"]
    out: dict = {"games": n, "W": len(W), "L": len(L), "D": n - len(W) - len(L)}

    def causes(gs, side):
        c = Counter((g["end"].get(side) or {}).get("cause", "none") for g in gs)
        return {k: c[k] / len(gs) for k in c} if gs else {}

    def sources(gs, side):
        c = Counter((g["end"].get(side) or {}).get("label", "none") for g in gs)
        return {k: c[k] / len(gs) for k in c} if gs else {}
    out["loss_cause"], out["win_cause"] = causes(L, "rl"), causes(W, "opp")
    out["loss_source"], out["win_source"] = sources(L, "rl"), sources(W, "opp")
    out["engine_via"] = dict(Counter((g["end"].get("rl") or {}).get("via") for g in L
                                     if (g["end"].get("rl") or {}).get("cause") == "engine"))
    lv_l = Counter(lever(g, "rl") for g in L)
    lv_w = Counter(lever(g, "opp") for g in W)
    out["loss_lever"] = {k: lv_l[k] / len(L) for k in LEVERS} if L else {}
    out["win_lever_opp"] = {k: lv_w[k] / len(W) for k in LEVERS} if W else {}
    out["loss_lever_cause"] = {k: v / len(L) for k, v in Counter(
        f'{lever(g, "rl")}:{(g["end"].get("rl") or {}).get("cause", "none")}' for g in L).items()} if L else {}
    out["loss_cause_source"] = {k: v / len(L) for k, v in Counter(
        f'{(g["end"].get("rl") or {}).get("cause", "none")}:{(g["end"].get("rl") or {}).get("label", "none")}'
        for g in L).items()} if L else {}
    out["win_cause_source"] = {k: v / len(W) for k, v in Counter(
        f'{(g["end"].get("opp") or {}).get("cause", "none")}:{(g["end"].get("opp") or {}).get("label", "none")}'
        for g in W).items()} if W else {}
    mi = [melee_involved(g, "rl") for g in L]
    out["melee_present"] = sum(m["present"] for m in mi) / len(L) if L else None
    out["melee_M_parts"] = {k: sum(m[k] for m in mi) / len(L) for k in ("a", "b", "c")} if L else {}

    def chain(gs, side):
        if not gs:
            return {}
        fl = [falls(g, side) for g in gs]
        endr = [(g["end"].get(side) or {}).get("r", g["rounds"]) for g in gs]
        prone_end = []
        for g, er in zip(gs, endr):
            f = [x for x in g["rounds_fire"] if x["r"] == er]
            prone_end.append(bool(f and f[0]["rl" if side == "rl" else "opp"]["prone"]))
        fall_cls = Counter(ph for f in fl for _, ph in f)
        crit = Counter()
        for g in gs:
            ev = [e for e in g["events"] if e["side"] == side and not e["label"].startswith("phase:")]
            crit["gyro"] += any(e.get("gyro") for e in ev)
            crit["leg_lost"] += any(set(e.get("loc_lost", ())) & {"RL", "LL"} for e in ev)
            crit["leg_crit"] += any(e.get("leg_crit") for e in ev)
            crit["engine_hit"] += any(e.get("engine") for e in ev)
            crit["pilot_hit"] += any(e.get("pilot") for e in g["events"] if e["side"] == side)
            crit["unconscious"] += any(e.get("unconscious") is True for e in g["events"] if e["side"] == side)
        return {"any_fall": sum(bool(f) for f in fl) / len(gs),
                "falls_per_game": sum(len(f) for f in fl) / len(gs),
                "fall_phase": {k: v / max(sum(fall_cls.values()), 1) for k, v in fall_cls.items()},
                "prone_at_end": sum(prone_end) / len(gs),
                **{k: v / len(gs) for k, v in crit.items()}}
    out["loss_chain"], out["win_chain_opp"] = chain(L, "rl"), chain(W, "opp")
    out["loss_end_round_median"] = st.median([(g["end"].get("rl") or {}).get("r", g["rounds"]) for g in L]) if L else None

    def states(gs, side):
        rows = [last_state(g, side, (g["end"].get(side) or {}).get("r", g["rounds"])) for g in gs]
        m = sum(r["n"] for r in rows)
        if not m:
            return {}
        shots = sum(r["shots_on_me"] for r in rows)
        sides = Counter()
        for r in rows:
            sides.update(r["side_on_me"])
        ds = [d for r in rows for d in r["d"]]
        hs = [h for r in rows for h in r["heat"]]
        return {"rounds": m, "d_mean": float(np.mean(ds)), "d_le1": sum(d <= 1 for d in ds) / m,
                "seen": sum(r["seen"] for r in rows) / m, "sees": sum(r["sees"] for r in rows) / m,
                "moved_second": sum(r["second"] for r in rows) / m, "prone": sum(r["prone"] for r in rows) / m,
                "cover_on_me": sum(r["cover_on_me"] for r in rows) / shots if shots else None,
                "cover_on_other": (sum(r["cover_on_other"] for r in rows) / so
                                   if (so := sum(r["shots_on_other"] for r in rows)) else None),
                "side_on_me": {k: v / shots for k, v in sides.items()} if shots else {},
                "heat_mean": float(np.mean(hs)) if hs else None}
    out["state_loss_rl"] = states(L, "rl")
    out["state_win_opp"] = states(W, "opp")
    out["state_win_rl"] = states(W, "rl")

    # dice vs position
    dec = W + L
    cls = Counter()
    for g in dec:
        cls[(rho_class(rho_early(g)), g["outcome"])] += 1
    out["rho_classes"] = {c: {"games": cls[(c, "WIN")] + cls[(c, "LOSS")],
                              "loss_rate": (cls[(c, "LOSS")] / (cls[(c, "WIN")] + cls[(c, "LOSS")])
                                            if cls[(c, "WIN")] + cls[(c, "LOSS")] else None),
                              "share_of_losses": cls[(c, "LOSS")] / len(L) if L else None}
                          for c in ("fav", "even", "unfav", "N")}
    rh = [rho_early(g) for g in dec]
    out["rho_median"] = {"W": st.median([r for r, g in zip(rh, dec) if r is not None and g["outcome"] == "WIN"] or [0]),
                         "L": st.median([r for r, g in zip(rh, dec) if r is not None and g["outcome"] == "LOSS"] or [0])}
    for which in ("late", "all"):
        vals = [(rho_window(g, which), g["outcome"]) for g in dec]
        out[f"rho_{which}_median"] = {o[0]: st.median([v for v, oo in vals if oo == o and v is not None] or [0])
                                      for o in ("WIN", "LOSS")}
    def hp_stats(gs, dead):
        alive = "opp" if dead == "rl" else "rl"
        if not gs:
            return {}
        pre = [hp_left(g, dead, (g["end"].get(dead) or {}).get("r", g["rounds"])) for g in gs]
        oth = [hp_left(g, alive) for g in gs]
        return {"dead_hp_left_before_last_round_median": st.median(pre),
                "dead_hp_left_ge_half": sum(x >= 0.5 for x in pre) / len(gs),
                "survivor_hp_left_median": st.median(oth),
                "survivor_hp_left_lt_half": sum(x < 0.5 for x in oth) / len(gs)}
    out["hp_loss_rl"], out["hp_win_opp"] = hp_stats(L, "rl"), hp_stats(W, "opp")
    ms = [(moved_second_share(g), g["outcome"]) for g in dec]
    ms = [(m, o) for m, o in ms if m is not None]
    out["moved_second"] = {"W": float(np.mean([m for m, o in ms if o == "WIN"])) if W else None,
                           "L": float(np.mean([m for m, o in ms if o == "LOSS"])) if L else None}
    mc = [(moved_second_share(g, True), g["outcome"]) for g in dec]
    mc = [(m, o) for m, o in mc if m is not None]
    out["moved_second_contact"] = {"W": float(np.mean([m for m, o in mc if o == "WIN"])) if W else None,
                                   "L": float(np.mean([m for m, o in mc if o == "LOSS"])) if L else None}
    if ms:
        qs = np.quantile([m for m, _ in ms], [1 / 3, 2 / 3])
        terc = {}
        for name, lo, hi in (("low", -1, qs[0]), ("mid", qs[0], qs[1]), ("high", qs[1], 2)):
            sel = [o for m, o in ms if (lo < m <= hi if name != "low" else m <= hi)]
            terc[name] = {"games": len(sel), "loss_rate": sel.count("LOSS") / len(sel) if sel else None}
        out["moved_second_tercile"] = terc
    return out


def paired(a: list[dict], b: list[dict]) -> dict:
    """Two checkpoints of one cell on the same env seeds: concordant losses vs independence, and the
    early exchange of the loser vs the winner in discordant pairs."""
    ib = {g["seed"]: g for g in b}
    pairs = [(g, ib[g["seed"]]) for g in a if g["seed"] in ib]
    n = len(pairs)
    la_, lb = (sum(x["outcome"] == "LOSS" for x, _ in pairs) / n, sum(y["outcome"] == "LOSS" for _, y in pairs) / n)
    both = sum(x["outcome"] == "LOSS" and y["outcome"] == "LOSS" for x, y in pairs) / n
    disc = [(x, y) if x["outcome"] == "LOSS" else (y, x) for x, y in pairs
            if {x["outcome"], y["outcome"]} == {"WIN", "LOSS"}]
    lr = [rho_early(lo) for lo, _ in disc]
    wr = [rho_early(wi) for _, wi in disc]
    ok = [(x, y) for x, y in zip(lr, wr) if x is not None and y is not None]
    return {"seeds": n, "both_lose": both, "independent": la_ * lb,
            "discordant": len(disc),
            "loser_rho_lower": sum(x < y for x, y in ok) / len(ok) if ok else None,
            "loser_rho_median": st.median([x for x, _ in ok]) if ok else None,
            "winner_rho_median": st.median([y for _, y in ok]) if ok else None}


# ---------------------------------------------------------------------------
# compare (the fixed melee arms on the same env seeds)
# ---------------------------------------------------------------------------

# The expected-damage reward's divisor and weight (reward.build_reward_fn, reward_mode "expected":
# ExpectedDamageReward(normalizer=20.0) at weight 1.0); pinned by tests/test_loss_anatomy.py
EXPECTED_NORMALIZER = 20.0
EXPECTED_WEIGHT = 1.0
CAP_WINDOW = 10


def cap_class(g: dict, cap: int = 40) -> str | None:
    """Class of a game drawn at the round cap over its last ``CAP_WINDOW`` rounds (the cap-80
    entry's classes, docs/experiments/2026-12-04-scoreboard-cap80.md): ``P`` / ``E`` (line of sight
    in ≤ 20 % of the rounds; Princess still ≥ 80 % / less), ``S-fight`` / ``S-idle`` (in sight; any
    weapon or physical damage / none). ``None`` for a game decided or drawn before the cap."""
    if g["outcome"] != "DRAW" or g["rounds"] < cap:
        return None
    rs = g["round_series"]
    w = [r for r in rs if cap - CAP_WINDOW < r["r"] <= cap]
    if not w:
        return None
    prev = {r["r"]: r for r in rs}
    los = sum(1 for r in w if any(r["sees"])) / len(w)
    still = [prev.get(r["r"] - 1) is not None and prev[r["r"] - 1]["pos"][1] == r["pos"][1] for r in w]
    if los <= 0.2:
        return "P" if sum(still) / len(still) >= 0.8 else "E"
    return "S-fight" if sum(sum(r["dmg"]) + sum(r["phys"]) for r in w) > 0 else "S-idle"


def game_class(g: dict) -> str:
    """WIN, LOSS:<lever>, DRAW:<cap class> (``DRAW:early`` = drawn before the cap)."""
    if g["outcome"] == "LOSS":
        return "LOSS:" + lever(g, "rl")
    if g["outcome"] == "WIN":
        return "WIN"
    return "DRAW:" + (cap_class(g) or "early")


def melee_reward_terms(g: dict) -> dict:
    """Per episode, in reward units (÷ ``EXPECTED_NORMALIZER`` × ``EXPECTED_WEIGHT``): ``charged``
    = Σ Princess's ``opp_melee_expected`` (in the reward today), ``missing`` = Σ the same quantity
    for the RL unit at the same moment (not in the reward), ``declared`` = Σ P(hit) x damage of the
    attacks the RL unit declared in its physical turns, ``rule`` = the same for the rule's choice
    whether declared or not (its opportunities)."""
    k = EXPECTED_WEIGHT / EXPECTED_NORMALIZER
    return {"charged": k * sum(x[1] for x in g.get("xm", [])),
            "missing": k * sum(x[2] for x in g.get("xm", [])),
            "declared": k * sum(t[3] for t in g.get("phys_turns", []) if t[4]),
            "rule": k * sum(t[3] for t in g.get("phys_turns", []) if t[2] is not None)}


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def arm_summary(games: list[dict]) -> dict:
    n = len(games)
    cls = Counter(game_class(g) for g in games)
    fl = {s: [falls(g, s) for g in games] for s in SIDES}
    terms = [melee_reward_terms(g) for g in games]
    out = {"games": n,
           "W": 100 * sum(g["outcome"] == "WIN" for g in games) / n,
           "L": 100 * sum(g["outcome"] == "LOSS" for g in games) / n,
           "D": 100 * sum(g["outcome"] == "DRAW" for g in games) / n,
           "classes": {k: 100 * v / n for k, v in sorted(cls.items())},
           "falls_per_game": {s: sum(len(f) for f in fl[s]) / n for s in SIDES},
           "phys_falls_per_game": {s: sum(ph == "physical" for f in fl[s] for _, ph in f) / n for s in SIDES},
           "reward": {k: _mean([t[k] for t in terms]) for k in ("charged", "missing", "declared", "rule")},
           "expected_term": _mean([(g.get("reward") or {}).get("ExpectedDamageReward", 0.0) for g in games]),
           "rounds": _mean([g["rounds"] for g in games])}
    ph = [g.get("phys") for g in games if g.get("phys")]
    if ph:
        out["phys_per_game"] = {k: [sum(p[k][i] for p in ph) / len(ph) for i in (0, 1)]
                                for k in ("attacks", "kicks", "hits", "dmg")}
        out["adj_rounds_per_game"] = sum(p["adj_rounds"] for p in ph) / len(ph)
    lost = [g for g in games if g["outcome"] == "LOSS"]
    out["rl_turns_with_rule_choice_per_game"] = sum(
        sum(t[2] is not None for t in g.get("phys_turns", [])) for g in games) / n
    out["loss_lever_counts"] = dict(Counter(lever(g, "rl") for g in lost))
    return out


def paired_arm(base: list[dict], arm: list[dict]) -> dict:
    """``arm`` against ``base`` on the same env seeds (start hexes and dice stream until the
    games differ): paired differences in percentage points with their standard error, and where
    the base's classes go (``moves``: base class -> arm class counts)."""
    ia = {g["seed"]: g for g in arm}
    pairs = [(b, ia[b["seed"]]) for b in base if b["seed"] in ia]
    n = len(pairs)

    def ind(g, what):
        if what == "W":
            return g["outcome"] == "WIN"
        if what == "L":
            return g["outcome"] == "LOSS"
        if what == "WmL":
            return (g["outcome"] == "WIN") - (g["outcome"] == "LOSS")
        if what == "L_M":
            return g["outcome"] == "LOSS" and lever(g, "rl") == "M"
        if what == "L_nonM":
            return g["outcome"] == "LOSS" and lever(g, "rl") != "M"
        if what == "S_idle":
            return cap_class(g) == "S-idle"
        if what == "cap_draw":
            return cap_class(g) is not None
        raise ValueError(what)
    out = {"pairs": n, "same_outcome_and_length": sum(
        (b["outcome"], b["rounds"]) == (a["outcome"], a["rounds"]) for b, a in pairs)}
    for what in ("W", "L", "WmL", "L_M", "L_nonM", "S_idle", "cap_draw"):
        d = np.array([float(ind(a, what)) - float(ind(b, what)) for b, a in pairs])
        out["d_" + what] = 100 * float(d.mean())
        out["se_" + what] = 100 * float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    out["moves"] = {}
    for b, a in pairs:
        out["moves"].setdefault(game_class(b), Counter())[game_class(a)] += 1
    out["moves"] = {k: dict(v) for k, v in out["moves"].items()}
    return out


def compare(specs: list[str], json_out: str | None = None) -> int:
    groups: dict[str, dict[str, list[tuple[str, list[dict]]]]] = {}
    for spec in specs:
        label, path = spec.split("=", 1)
        group, arm, seed = label.split(":")
        groups.setdefault(group, {}).setdefault(arm, []).append((seed, read_json(path)["games"]))
    out = {}
    for group, arms in groups.items():
        rec: dict = {"arms": {}, "per_seed": {}, "vs_base": {}, "vs_base_per_seed": {}}
        pooled = {arm: [g for _, gs in runs for g in gs] for arm, runs in arms.items()}
        for arm, gs in pooled.items():
            rec["arms"][arm] = arm_summary(gs)
            rec["per_seed"][arm] = {s: {k: arm_summary(gs_)[k] for k in ("W", "L", "D")} for s, gs_ in arms[arm]}
        if "base" in arms:
            bseed = dict(arms["base"])
            for arm, runs in arms.items():
                if arm == "base":
                    continue
                # pair within a checkpoint (seed label), then pool the pairs
                pb = [dict(x, seed=(s, x["seed"])) for s, _ in runs if s in bseed for x in bseed[s]]
                pa = [dict(x, seed=(s, x["seed"])) for s, gs in runs if s in bseed for x in gs]
                rec["vs_base"][arm] = paired_arm(pb, pa)
                rec["vs_base_per_seed"][arm] = {s: {k: v for k, v in paired_arm(bseed[s], gs).items()
                                                    if k != "moves"} for s, gs in runs if s in bseed}
        out[group] = rec
        print(f"== {group}")
        for arm, a in rec["arms"].items():
            print(f"  {arm}: W {a['W']:.1f} L {a['L']:.1f} D {a['D']:.1f} levers {a['loss_lever_counts']} "
                  f"falls {a['falls_per_game']} reward {json.dumps(a['reward'])}")
        for arm, p in rec["vs_base"].items():
            print(f"  {arm} - base: " + " ".join(f"{k[2:]} {p[k]:+.1f}±{p['se_' + k[2:]]:.1f}"
                                                 for k in p if k.startswith("d_")))
    if json_out:
        Path(json_out).write_text(json.dumps(out, indent=1, default=str))
    return 0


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
    r.add_argument("--arm", default="base", choices=ARMS)
    p = sub.add_parser("report")
    p.add_argument("specs", nargs="+", help="GROUP:SEED=path (seeds of one GROUP are pooled and paired)")
    p.add_argument("--json", default=None)
    c = sub.add_parser("compare")
    c.add_argument("specs", nargs="+", help="GROUP:ARM:SEED=path (each arm paired with base on SEED's games)")
    c.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "report":
        return report(args.specs, args.json)
    if args.cmd == "compare":
        return compare(args.specs, args.json)
    seeds = weapon_loss._seeds(args)
    cfg, games = run(args.checkpoint, seeds, args.config, args.arm)
    weapon_loss.write_json(args.out, {"checkpoint": args.checkpoint, "cap": cfg.max_game_rounds,
                                      "rl_unit": cfg.rl_unit, "board": cfg.board, "arm": args.arm,
                                      "games": games})
    print(f"{len(games)} games: {dict(Counter(g['outcome'] for g in games))}; RL end causes "
          f"{dict(Counter(g['end'].get('rl', {}).get('cause') for g in games if g['outcome'] == 'LOSS'))}")
    return 0


def read_json(path: str):
    """A ``run`` record, gzipped or not (sniffed: the name may not say)."""
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def report(specs: list[str], json_out: str | None = None) -> int:
    groups: dict[str, list[tuple[str, list[dict]]]] = {}
    for spec in specs:
        label, path = spec.split("=", 1)
        group, _, seed = label.partition(":")
        groups.setdefault(group, []).append((seed, read_json(path)["games"]))
    out = {}
    for group, runs in groups.items():
        pooled = [g for _, gs in runs for g in gs]
        rec = {"pooled": summarize(pooled), "per_seed": {s: summarize(gs) for s, gs in runs}}
        if len(runs) == 2:
            rec["paired"] = paired(runs[0][1], runs[1][1])
        out[group] = rec
        P = rec["pooled"]
        print(f"== {group}: {P['games']} games W {P['W']} L {P['L']} D {P['D']}")
        for k in ("loss_cause", "win_cause", "loss_source", "loss_lever", "win_lever_opp", "melee_present",
                  "loss_chain", "win_chain_opp", "state_loss_rl", "state_win_opp", "rho_classes",
                  "moved_second", "moved_second_contact", "moved_second_tercile", "hp_loss_rl", "hp_win_opp",
                  "rho_late_median", "rho_all_median", "loss_cause_source", "loss_lever_cause"):
            print(f"  {k}: {json.dumps(P.get(k), default=str)}")
        if "paired" in rec:
            print(f"  paired: {json.dumps(rec['paired'])}")
    if json_out:
        Path(json_out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
