"""Real-Princess physical-attack choices with their inputs, stored for the sim's test.

Java's Princess picks her kick / punch in ``PhysicalCalculator.getBestPhysicalAttack``
(called from ``getBestPhysical`` for every enemy within one hex). Its inputs and
result are not in any stock log line, so this tool turns on the bridge's
``rl.debug.melee`` dump (megamek ``RLDebug``, main since 2026-11-25; the tool sets
``MEGAMEK_RL_DEBUG=melee`` for its JVMs): ``PhysicalCalculator.rlMeleeDump``;
logging only, the choice is unchanged, and off by default. Per call the hook logs one
``[rl-melee] {json}`` line with

- ``from`` / ``to``: both units as the observation serializes them (``unit``) at the
  physical phase (after weapon fire), plus secondary facing, hex level, height,
  movement type, immobile, arms flipped, walk / any-type jump MP, the base piloting
  roll, and per arm / leg the actuators (working, present) and whether a weapon
  fired from the arm;
- ``punch_l`` / ``punch_r`` / ``kick_l`` / ``kick_r`` / ``push``: Java's to-hit
  data of each attack (value, hit table, side table, description);
- the damage of each attack (``getDamageFor``) and the threat arc;
- ``best`` / ``best_dmg``: the ``PhysicalOption`` type and expected damage Princess
  returned (``None`` when no attack scores above 0).

Games: the scripted RL policy of ``outcome_parity.py`` against the real Princess
(forced withdrawal off), Woodland mirrors. Java's declared attacks of the round
(roll log ``physical_attacks``) are stored next to each choice. Output:
``tests/data/princess_melee_states.json.gz``, the fixture of
``tests/test_princess_melee.py``.

``--variant NAME`` plays the games with Princess's unit in an injected state
(``VARIANTS``: weaponless, with a hip hit and maybe the left arm gone, so
that she takes the attacks the merged Java's choice does not pick in plain
games: both punches, a right punch); its decisions carry
``variant`` and are kept apart from the plain games' (their seeds overlap).

usage:
  poetry run python tools/validation/princess_melee_states.py --megamek-dir D \\
      --unit "Jenner JR7-D" --games 20 --out tests/data/princess_melee_states.json.gz \\
      [--port P --lanes 3 --append] [--variant NAME]

``--port``: the first JVM port, 10 per lane (default: a block leased from the
workstation's registry, else 36000).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import outcome_parity as op  # noqa: E402
import princess_tie_states as pts  # noqa: E402
from tests.sim_validation.reconstruct import physical_phase_attacks  # noqa: E402

_LINE = re.compile(r"\[rl-melee\] (\{.*\})\s*$")
_UNIT_DROP = ("legal_moves", "crit_slots", "weapons", "ammo")


def parse_log(log_path: Path) -> list[dict]:
    """Every ``[rl-melee]`` record in a hooked Java log, in order."""
    out = []
    for line in open(log_path, errors="replace"):
        m = _LINE.search(line)
        if m:
            out.append(json.loads(m.group(1)))
    return out


def _slim(d: dict) -> dict:
    """Drop the bulky parts of a unit dict the test does not read (keeps
    weapons' destroyed flags out: no physical rule reads them)."""
    u = dict(d["unit"])
    cs = u.get("crit_state")
    if cs:
        u["crit_state"] = {k: v for k, v in cs.items() if k != "crit_slots"}
    for k in _UNIT_DROP:
        u.pop(k, None)
    return {**d, "unit": u}


def _declared(trace) -> dict[int, list[dict]]:
    """Java's physical attacks per round, from the roll log (the observation of
    round R carries round R - 1's rolls)."""
    out: dict[int, list[dict]] = {}
    for s in trace.steps:
        o = s.raw_obs
        log = o.get("roll_log") or {}
        # physical-phase attacks: a skid's records (SKID_KINDS) left out
        pas = physical_phase_attacks(log)
        if pas and o.get("round") is not None:
            out.setdefault(o["round"] - 1, []).extend(pas)
    return out


def _game_rows(trace, log: Path, unit: str, seed: int) -> list[dict]:
    recs = parse_log(log)
    declared = _declared(trace)
    rows = []
    for r in recs:
        r["from"] = _slim(r["from"])
        r["to"] = _slim(r["to"])
        rows.append({"unit": unit, "seed": seed, **r,
                     "declared": [pa for pa in declared.get(r["round"], [])
                                  if pa["attacker_id"] == r["from"]["unit"]["id"]]})
    return rows


# name -> Princess's unit's inject_state (owner 1; "weapons_destroyed": "all"
# = every weapon of Java's list): weaponless, so no arm fires before her
# physical attack; the leg / arm state goes to the server's copy
# (``crit_state_on_server``, ``destroy_locations``)
VARIANTS = {
    # a hip hit: no kick at all (KickAttackAction: any leg's hip), both punches
    "hip": {"weapons_destroyed": "all", "crit_state_on_server": True,
            "crit_state": {"right_leg": {"hip_hits": 1}}},
    # a hip hit and the left arm gone: the right punch alone
    "hip_no_left_arm": {"weapons_destroyed": "all", "crit_state_on_server": True,
                        "crit_state": {"right_leg": {"hip_hits": 1}},
                        "destroy_locations": ["LA"]},
}


def _variant_state(unit: str, name: str) -> dict:
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    spec = dict(VARIANTS[name])
    if spec.get("weapons_destroyed") == "all":
        tmpl = UNIT_TEMPLATES[unit]
        spec["weapons_destroyed"] = list(range(len(tmpl.weapons) + tmpl.has_ams))
    return {"entities": [dict(owner=1, **spec)]}


def _collect(megamek_dir: str, unit: str, seed: int, port: int, variant: str | None):
    """One game: ``princess_tie_states._collect``'s, with Princess's unit in
    the *variant*'s injected state."""
    if variant is None:
        return pts._collect(megamek_dir, unit, seed, port)
    from tests.sim_validation.collector import collect_game_trace
    st = op.PolicyState(seed * 2 + 1, None, op.EPSILON)

    def action_fn(obs, moves):
        units = obs.get("units", [])
        act = obs.get("active_entity_id", -1)
        me = next((u for u in units if u["id"] == act), None)
        en = next((u for u in units if u["id"] != act), None)
        if me is None or not moves:
            return 0
        return op.policy_move(me, en, moves, st)

    return collect_game_trace(megamek_dir, port=port, max_rounds=op.DEFAULT_MAX_ROUNDS,
                              action_fn=action_fn, rl_unit=unit, opponent_unit=unit,
                              board=op.DEFAULT_BOARD,
                              rl_fixed_coords=tuple(op.DEFAULT_RL_START),
                              opponent_fixed_coords=tuple(op.DEFAULT_OPP_START),
                              firing_strategy="princess", forced_withdrawal=False,
                              initial_state=_variant_state(unit, variant))


def _lane(args, i: int, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for attempt in range(3):
            port = args.port + i * 10 + attempt
            try:
                tr = _collect(args.megamek_dir, args.unit, s, port, args.variant)
            except Exception as e:  # noqa: BLE001 - a JVM hiccup: retry on the next port
                print(f"seed {s} port {port}: {type(e).__name__}: {e}", flush=True)
                continue
            log = Path(args.megamek_dir) / f"rl_java_{port}.log"
            if log.exists():
                rows = _game_rows(tr, log, args.unit, s)
                if args.variant:
                    for r in rows:
                        r["variant"] = args.variant
                out.extend(rows)
            break
    return out


def _enable_dump() -> None:
    """Turn on the bridge's ``rl.debug.melee`` dump for the JVMs this tool starts."""
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    if "melee" not in names:
        os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + ["melee"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--megamek-dir", required=True)
    ap.add_argument("--unit", default="Jenner JR7-D")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default=None,
                    help="Princess's unit in an injected state (VARIANTS)")
    args = ap.parse_args(argv)
    _enable_dump()
    if args.port is None:
        from megamek_gym import workstation
        args.port = workstation.lease_port_blocks() or 36000
    seeds = list(range(args.seed0, args.seed0 + args.games))
    with ThreadPoolExecutor(args.lanes) as ex:
        parts = list(ex.map(lambda i: _lane(args, i, seeds[i::args.lanes]), range(args.lanes)))
    rows = sorted((r for p in parts for r in p),
                  key=lambda r: (r.get("variant") or "", r["unit"], r["seed"], r["round"]))
    out = Path(args.out)
    old, meta_units, meta_variants = [], {}, {}
    if args.append and out.exists():
        data = json.loads(gzip.decompress(out.read_bytes()))
        old, meta_units = data["decisions"], data["meta"].get("units", {})
        meta_variants = data["meta"].get("variants", {})
    if args.variant:
        v = meta_variants.setdefault(args.variant, {"state": VARIANTS[args.variant], "units": {}})
        v["units"][args.unit] = v["units"].get(args.unit, 0) + args.games
    else:
        meta_units[args.unit] = meta_units.get(args.unit, 0) + args.games
    meta = {"source": "tools/validation/princess_melee_states.py", "board": op.DEFAULT_BOARD,
            "rl_start": list(op.DEFAULT_RL_START), "opp_start": list(op.DEFAULT_OPP_START),
            "megamek_git": op._git_head(Path(args.megamek_dir)), "units": meta_units}
    if meta_variants:
        meta["variants"] = meta_variants
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "decisions": old + rows}
    out.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(f"{len(rows)} decisions from {args.games} games -> {out} ({len(old + rows)} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
