"""Java's facts behind the observation's divided-line line of sight / cover
(T-023) and its depth-1 water leg-cover plane (T-683), from recorded Java
games; the fixture of tests/test_obs_cover_java.py.

Input: the raw games of the Java state corpus
(``runs/java_corpus/<megamek>/raw/<set>/*.json.gz``, ``java_corpus.py collect
--raw``: observations with ``legal_moves``, ``firing_report`` and
``roll_log``; board and megamek commit from each game's ``meta``).

Three record lists, each deduplicated (every repeat must agree):

* ``move_los``: Java's per-move ``has_los`` (``ObservationBuilder``: its
  ``LosLookupTable``, a standing mek on each hex's floor, ``LosEffects``
  with Java's divided-line side choice) from each legal move's destination to
  the enemy's hex, for **divided lines** (bearing an odd multiple of 30
  degrees) with **neither end in water** (where Java's floor and the sim's
  surface table agree on the heights): ``{board, dest, enemy, los}``;
* ``fire``: Java's to-hit verdict (``water_los_states.verdict``: line of
  sight, woods modifier, the line's "target has partial cover") of every
  weapon in each firing report, both directions, on **divided lines between
  two meks standing on the surface of dry hexes without buildings**
  (elevation 0, not prone): ``{board, attacker, target, los, mod, cover}``;
* ``hits``: every hit location Java rolled (``roll_log.hit_locations``) on a
  unit of the firing report, with the hit table Java used (``normal``,
  ``partial_cover``, ``kick``, ``punch``) and the attack that rolled it (the
  weapon attack of the largest ``seq`` before the hit's, no PSR between them:
  a fall's damage also rolls on the normal table; the physical attack of the
  smallest ``seq`` after a kick / punch table hit, which Java logs after it):
  ``{board, kind, attacker: [x, y, prone, elevation], target: [x, y, prone,
  elevation, rel_height], table}``. Weapon hits read both units as the
  firing report has them (the phase's state: Java resolves every weapon on
  it); physical hits only where the next observation still shows the
  target as the report does.

usage: python tools/validation/obs_cover_states.py OUT.json.gz IN [IN2 ...]
   e.g. ... tests/data/obs_cover_states.json.gz runs/java_corpus/6463b6e96d/raw/*/*.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from water_los_states import verdict  # noqa: E402

from megamek_gym.sim.los import _degree  # noqa: E402


def _divided(ax: int, ay: int, tx: int, ty: int) -> bool:
    return (ax, ay) != (tx, ty) and _degree(ax, ay, tx, ty) % 60 == 30


def _put(store: dict, key: tuple, rec: dict, fields: tuple[str, ...]) -> None:
    old = store.get(key)
    if old is not None:
        if tuple(old[f] for f in fields) != tuple(rec[f] for f in fields):
            raise ValueError(f"{key}: Java gives {old} and {rec}")
        old["n"] += 1
        return
    rec["n"] = 1
    store[key] = rec


def _state(e: dict) -> list:
    return [e["x"], e["y"], bool(e["prone"]), int(e.get("elevation", 0))]


def collect(paths: list[str]) -> dict:
    import outcome_parity as op
    boards: dict = {}
    move_los: dict = {}
    fire: dict = {}
    hits: dict = {}
    megamek: set = set()
    collect.kinds = set()
    for path in paths:
        with gzip.open(path, "rt") as f:
            g = json.load(f)
        name = g["meta"]["board"]
        megamek.add(g["meta"].get("megamek"))
        if name not in boards:
            boards[name] = op._sim_board(name)
        board = boards[name]
        obs = g["obs"]
        touched = False     # a building took damage: the terrain may have changed (collapse)
        for i, o in enumerate(obs):
            units = o.get("units") or []
            # -- move_los: the active unit's legal moves against its enemy
            moves = o.get("legal_moves") or []
            active = next((u for u in units if u["id"] == o.get("active_entity_id")), None)
            enemies = [u for u in units if active is not None and u["owner"] != active["owner"]
                       and not u.get("destroyed") and u.get("deployed", True)]
            if moves and len(enemies) == 1:
                ex, ey = enemies[0]["x"], enemies[0]["y"]
                if ex >= 0 and not board.water_depth(ex, ey):
                    for m in moves:
                        if "has_los" not in m:
                            continue
                        dx, dy = m["dest_x"], m["dest_y"]
                        if board.water_depth(dx, dy) or not _divided(dx, dy, ex, ey):
                            continue
                        _put(move_los, (name, dx, dy, ex, ey),
                             {"board": name, "dest": [dx, dy], "enemy": [ex, ey],
                              "los": bool(m["has_los"])}, ("los",))
            rl = o.get("roll_log") or {}
            kinds = {e.get("kind") for e in rl.get("building_events", [])}
            if kinds:       # this observation's rolls came before its report's lines too
                touched = True
                collect.kinds |= kinds
            fr = o.get("firing_report")
            if not fr or "rl_entity" not in fr:
                continue
            ents = {fr["rl_entity"]["entity_id"]: fr["rl_entity"]}
            for e in fr.get("opp_entities") or [fr["opp_entity"]]:
                ents[e["entity_id"]] = e
            # -- fire: both directions, standing on dry surface hexes
            pairs = [(fr["rl_entity"], fr["opp_entity"], fr.get("rl_weapons") or [])]
            for k, e in enumerate(fr.get("opp_entities") or [fr["opp_entity"]]):
                ws = fr.get("opp_weapons") or []
                pairs.append((e, fr["rl_entity"], ws[k] if k < len(ws) else []))
            for a, t, weapons in pairs:
                ok = not touched
                for e in (a, t):
                    x, y = e["x"], e["y"]
                    if (e["prone"] or e.get("elevation", 0) != 0 or e.get("in_building")
                            or board.water_depth(x, y) or board.has_building(x, y)
                            or board.has_bridge(x, y)):
                        ok = False
                if not ok or not _divided(a["x"], a["y"], t["x"], t["y"]):
                    continue
                seen = None
                for w in weapons:
                    if not w.get("can_fire"):
                        continue
                    v = verdict(w.get("to_hit_desc", ""))
                    if v is None:
                        continue
                    if seen is not None and v != seen:
                        raise ValueError(f"{path} round {fr.get('round')}: weapons disagree {seen} {v}")
                    seen = v
                if seen is not None:
                    _put(fire, (name, a["x"], a["y"], t["x"], t["y"]),
                         {"board": name, "attacker": [a["x"], a["y"]], "target": [t["x"], t["y"]],
                          "los": seen[0], "mod": seen[1], "cover": seen[2]}, ("los", "mod", "cover"))
            # -- hits: the hit table of every hit on a unit of the report
            weapon = sorted(rl.get("weapon_attacks", []), key=lambda a: a.get("seq", -1))
            physical = sorted(rl.get("physical_attacks", []), key=lambda a: a.get("seq", -1))
            falls = [p["seq"] for p in rl.get("psrs", [])]
            nxt = obs[i + 1] if i + 1 < len(obs) else None
            for h in rl.get("hit_locations", []):
                s = h["seq"]
                if h["table"] in ("kick", "punch"):
                    # a physical attack is logged after its hit location roll
                    kind = "physical"
                    att = next((a for a in physical if a.get("seq", -1) > s), None)
                else:
                    # a weapon's hits follow its to-hit roll; a fall's damage
                    # (after a failed PSR) rolls on the normal table too
                    kind = "weapon"
                    att = next((a for a in reversed(weapon) if a.get("seq", -1) < s), None)
                    if att is not None and any(att["seq"] < f < s for f in falls):
                        continue
                if att is None:
                    continue
                tid, aid = h["entity_id"], att.get("attacker_id")
                if att.get("target_id") != tid or tid not in ents or aid not in ents:
                    continue
                t = ents[tid]
                if kind == "physical":
                    later = {u["id"]: u for u in (nxt or {}).get("units") or []}.get(tid)
                    if later is None or (later["x"], later["y"], bool(later["prone"]),
                                         later.get("elevation", 0)) != tuple(_state(t)):
                        continue
                tgt = _state(t) + [int(t.get("rel_height", 0))]
                rec = {"board": name, "kind": kind, "attacker": _state(ents[aid]), "target": tgt,
                       "table": h["table"]}
                _put(hits, (name, kind, *rec["attacker"], *tgt, h["table"]), rec, ("table",))
    order = (lambda r: (r["board"], json.dumps(r, sort_keys=True)))
    return {"megamek": sorted(m for m in megamek if m),
            "move_los": sorted(move_los.values(), key=order),
            "fire": sorted(fire.values(), key=order),
            "hits": sorted(hits.values(), key=order)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", help="the fixture to write (.json.gz)")
    ap.add_argument("inputs", nargs="+", help="raw Java state-corpus games (*.json.gz)")
    a = ap.parse_args(argv)
    out, paths = a.out, a.inputs
    res = collect(paths)

    def _src(p: str) -> str:
        parts = Path(p).resolve().parent.parts
        return "/".join(parts[parts.index("runs"):]) if "runs" in parts else str(Path(p).parent)
    meta = {"source": sorted({_src(p) for p in paths}), "megamek": res.pop("megamek"),
            "note": "tools/validation/obs_cover_states.py"}
    with gzip.open(out, "wt") as f:
        json.dump({"meta": meta, **res}, f, separators=(",", ":"))
    print("building event kinds seen:", sorted(map(str, collect.kinds)))
    print(f"{len(res['move_los'])} move pairs, {len(res['fire'])} fire pairs, "
          f"{len(res['hits'])} hit states -> {out}")


if __name__ == "__main__":
    main()
