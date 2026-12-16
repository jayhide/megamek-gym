"""Real-Princess move decisions with her candidate paths, from Java games.

Plays Java games (scripted RL policy of ``outcome_parity.py`` against the real
Princess, forced withdrawal off) with the bridge's ``rl.debug.paths`` dump on
(megamek ``RLDebug``, off by default; this tool sets ``MEGAMEK_RL_DEBUG`` for
the JVMs it starts): per move decision ``Princess.rlPathsDump`` logs

* ``[rl-paths-state]``  round, her hex / facing / prone, walk / run / jump MP,
  behaviour type, maximum weapon range, fall tolerance, the enemies as she sees
  them (hex, facing, done, prone, movement type, MP used, hexes moved,
  immobile), the path she takes;
* ``[rl-paths-in]``     the list handed to the path ranker (the path
  enumerator's unit paths while she is engaged);
* ``[rl-paths-ranked]`` the ranked set in its order (the paths that passed
  ``PathRanker.validatePaths``), with rank and expected damage.

* the friendly heat map and morale (megamek ``2af35b0971``): ``[rl-paths-herd]``
  (herding term per ranked path), ``[rl-heatmap]`` (anchor, ratings, activity
  map in ``HashMap`` order), ``[rl-heatmap-move]`` / ``-moved`` (her move:
  weight and inputs, map before / after), ``[rl-heatmap-age]`` / ``-aged``
  (end phase), ``[rl-heatmap-bv]`` and ``MoraleUtil``'s log block (the
  round's morale check) — ``HEATMAP_KEYS``; ``--compact --slim`` writes the
  herding fixture ``tests/data/princess_herding_states.json.gz``
  (``tests/test_princess_herding.py``).

* with the TacOps sprinting option on (``--tacops-sprint``; megamek branch
  ``rl-princess-sprint-dump`` = main + ``rl-mtc-dump`` + ``rl-hazard-dump``):
  the same lines, her sprint paths as ``MOVE_SPRINT``. ``--policy`` (the RL
  side's scripted policy, ``engage`` or ``park:X,Y``), ``--opp-state JSON``
  (inject_state fields of her unit: ``weapons_destroyed`` — indices in Java's
  weapon order —, ``destroy_locations``), ``--cell NAME``, ``--keep-logs DIR``
  (each game's Java log and raw observations). ``--compact RAW...
  --no-heatmap`` builds ``tests/data/princess_sprint_states.json.gz`` and
  ``--sprint-kicks RAW:LOGDIR...`` (logs kept under
  ``MEGAMEK_RL_DEBUG=paths,physk``) ``tests/data/princess_sprint_kicks.json.gz``,
  the fixtures of ``tests/test_princess_sprint.py``.

A path record is ``x,y,facing,mpUsed,hexesMoved,movementType,jumping,
finalProne,legal,steps`` (steps: F forward, B backward, L / R turn, U get up,
J start jump).

* her long-range paths (megamek branch ``rl-mtc-dump``; not on
  megamek main: the lines are absent from a collection made there and the
  decision then has no ``lr`` key): ``[rl-lr-calc]`` per
  ``PathEnumerator.updateLongRangePaths`` (her state, behaviour, the
  destination set in its iteration order, the closest destination, the ground
  and the jump ``BulldozerMovePath``: path record | destination | leveling
  cost | additional cost | final elevation | hexes to level; her elevation,
  the building / bridge hexes whose CF is no longer the board file's, the
  rubble hexes),
  ``[rl-mtc-list]`` per non-engaged ``getMovePathsAndSetNecessaryTargets``
  call (the long-range paths sorted, the leveling target, each line-of-sight
  test, per path the pruned path, its decorations and the similar unit
  paths, and what was returned), ``[rl-rank-pass]`` per ``rankPaths`` pass
  (list size, valid paths, any expected damage, damage at range 1, behaviour
  before the switch) and ``[rl-rank-novalid]`` (``validatePaths`` fell back
  to the long-range list) — ``parse_long_range_line``; stored per decision
  under ``lr`` (``LONG_RANGE_KEYS``).

Each decision is stored with the units of the RL client's observation of the
same round (her unit put back on the hex / facing / prone state of the dump
when she moved first, the RL unit on the hex she saw it on), so the sim can
enumerate her candidates for the same state. The observation is from before
the RL unit's move: with ``rl.debug.physk`` on (``enable_dump``) the RL unit
also carries ``eweap``, its weapons' readiness as she saw them
(``[rl-phys-state]``), which ``impose_readiness`` applies to the rebuilt unit
(a fall or water entry in its own move; T-206). Output: the fixture of
``tests/test_princess_candidates.py``.

usage:
  python tools/validation/princess_path_states.py --megamek-dir D \\
      --units "Jenner JR7-D" "Preta C-PRT-O Invictus" --games 10 \\
      --out tests/data/princess_path_states.json.gz [--lanes 6 --append]
      [--board B --rl-start X Y --opp-start X Y --max-rounds N]

``--opp-start`` pins Princess's start hex (e.g. Downtown's depth-2 (7, 8) for
``tests/data/princess_water_jump_states.json.gz``, ``tests/test_water_jump.py``).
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

_STATE = re.compile(
    r"\[rl-paths-state\] round=(\d+) id=(\d+) me=\((-?\d+),(-?\d+)\) f=(\d+) prone=(\w+) wmp=(-?\d+) "
    r"rmp=(-?\d+) jmp=(-?\d+) anyjmp=(-?\d+) heat=(-?\d+) mpused=(-?\d+) behavior=(\w+) maxRange=(-?\d+) "
    r"fallTol=(\S+) nIn=(\d+) nRanked=(\d+) enemies=(\S*) best=(\S+)")
PATH_FIELDS = ("x", "y", "facing", "mp", "hexes", "type", "jump", "prone", "legal", "steps")


def parse_path(rec: str, ranked: bool = False) -> list:
    """One path record as a list (``PATH_FIELDS``; + rank, expected damage)."""
    p = rec.split(",")
    out = [int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), p[5], int(p[6]), int(p[7]),
           int(p[8]), p[9]]
    if ranked:
        out += [float(p[10]), float(p[11])]
    return out


def parse_log(log_path: Path) -> list[dict]:
    """Princess's move decisions in a Java log, in order."""
    out, cur = [], None
    pending: dict = {}
    morale = None
    for line in open(log_path, errors="replace"):
        if morale is not None:
            if line.startswith("\t"):
                _morale_line(morale, line.strip())
                continue
            morale = None
        if "Starting morale checks for" in line:
            morale = pending["morale"] = {"units": []}
            continue
        mb = _BV_LINE.search(line)
        if mb:
            pending.setdefault("hm_bv", []).append(
                {"round": int(mb.group(1)), "id": int(mb.group(2)), "bv": int(mb.group(3)),
                 "armor": int(mb.group(4)), "internal": int(mb.group(5)),
                 "broken": mb.group(6) == "true"})
            continue
        i = line.find("[rl-phys-state] ")
        if i >= 0:
            # rl.debug.physk (``BasicPathRanker.rlPhysDump``), logged just
            # before her decision's [rl-paths-state] line
            pending["phys"] = parse_phys_state(line[i:])
            continue
        lr = parse_long_range_line(line)
        if lr is not None:
            pending.setdefault("lr", {k: [] for k in LONG_RANGE_KEYS})[lr[0]].append(lr[1])
            continue
        m = _STATE.search(line)
        if m:
            g = m.groups()
            enemies = []
            for e in filter(None, g[17].split(";")):
                f = e.split(",")
                enemies.append({"id": int(f[0]), "x": int(f[1]), "y": int(f[2]), "facing": int(f[3]),
                                "done": bool(int(f[4])), "prone": bool(int(f[5])), "moved": f[6],
                                "mp_used": int(f[7]), "delta_distance": int(f[8]),
                                "immobile": bool(int(f[9]))})
            cur = {"round": int(g[0]), "id": int(g[1]), "x": int(g[2]), "y": int(g[3]),
                   "facing": int(g[4]), "prone": g[5] == "true", "wmp": int(g[6]), "rmp": int(g[7]),
                   "jmp": int(g[8]), "anyjmp": int(g[9]), "heat": int(g[10]), "mp_used": int(g[11]),
                   "behavior": g[12], "max_range": int(g[13]), "fall_tol": float(g[14]),
                   "enemies": enemies, "best": parse_path(g[18]), "paths_in": None, "ranked": None,
                   **pending}
            pending = {}
            out.append(cur)
            continue
        if cur is None:
            continue
        i = line.find("[rl-paths-in] ")
        if i >= 0:
            cur["paths_in"] = [parse_path(r) for r in line[i + 14:].strip().split(";") if r]
            continue
        i = line.find("[rl-paths-ranked] ")
        if i >= 0:
            cur["ranked"] = [parse_path(r, True) for r in line[i + 18:].strip().split(";") if r]
            continue
        i = line.find("[rl-paths-herd] ")
        if i >= 0:
            cur["herd"] = [float(v) for v in line[i + 16:].strip().split(";") if v]
            continue
        hm = parse_heatmap_line(line)
        if hm is not None:
            kind, rec = hm
            if kind in ("age", "aged"):
                cur.setdefault("hm_" + kind, []).append(rec)
            else:
                cur["hm" if kind == "state" else "hm_" + kind] = rec
    return [d for d in out if d["paths_in"] is not None and d["ranked"] is not None]


_KV = re.compile(r"(\w+)=(\S+)")
PHYS_KEYS = ("round", "mrange", "erange", "mrange0", "erange0")


def parse_phys_state(line: str) -> dict:
    """The fields of a ``[rl-phys-state]`` line (rl.debug.physk) kept with a
    decision: the round, her and the enemy's maximum weapon range (cached:
    ``mrange`` / ``erange``; live: ``...0``) and the per-weapon flags of her
    unit (``mweap``) and the enemy's (``eweap``) in Java's weapon order, each
    ``R`` ready / ``D`` destroyed / ``U`` used this round / ``F`` fired or
    ``-``, as her ranker saw the units (``BasicPathRanker.rlWeapons``)."""
    kv = dict(_KV.findall(line))
    out = {k: int(kv[k]) for k in PHYS_KEYS if k in kv}
    out.update(eweap=kv.get("eweap"), mweap=kv.get("mweap"))
    return out


def impose_readiness(unit, unit_obs: dict) -> list[int]:
    """Java's weapon readiness as Princess saw the unit (``eweap`` of the RL
    unit's record, set by ``attach_states`` from the physk dump) on a unit
    rebuilt from its observation: a weapon that is not ready
    (``Mounted.isReady``) and not used this round is out for her estimates --
    destroyed (``D``), or breached / missing (a fall or water entry in the
    unit's own move, after the observation the record is built from; T-206).
    The sim's out weapon (as ``test_princess_physical._weapons``): destroyed
    (``weapon_destroyed`` and the mount, which the unit's record and
    ``reward.weapon_unusable`` read); the AMS (a weapon in Java's list,
    equipment in the sim's) out for ``D``. Weapons are matched as
    ``reconstruct_unit`` matches them (the n-th of a name and location). A
    record without ``eweap`` is left alone. Returns the template weapon
    indices turned out (not out before)."""
    flags = [f for f in (unit_obs.get("eweap") or "").split(",") if f]
    if not flags or flags == ["none"]:
        return []
    java = unit_obs.get("weapons", [])
    if len(flags) != len(java):
        raise ValueError(f"{len(flags)} readiness flags for {len(java)} weapons")
    slots: dict[tuple, list[int]] = {}
    for i, w in enumerate(unit.template.weapons):
        slots.setdefault((w.name, int(w.location)), []).append(i)
    taken: dict[tuple, int] = {}
    out = []
    for f, jw in zip(flags, java):
        key = (jw.get("name"), jw.get("location"))
        k = taken.get(key, 0)
        taken[key] = k + 1
        if f[0] == "R" or "U" in f or "F" in f:
            continue
        if jw.get("name") == "Anti-Missile System":
            if "D" in f and not unit.ams_destroyed:
                unit.ams_destroyed = True
                unit.equipment_mount_destroyed[
                    next(j for j, e in enumerate(unit.template.equipment) if e.name == "AMS")] = True
            continue
        i = slots[key][k]
        if not unit.weapon_mount_destroyed[i]:
            out.append(i)
        unit.weapon_destroyed[i] = unit.weapon_mount_destroyed[i] = True
    return out


# her long-range paths (megamek branch rl-mtc-dump): the dump lines of one
# decision, each kind in log order
LONG_RANGE_KEYS = ("calc", "lists", "passes", "novalid")
_LR = re.compile(r"\[rl-(lr-calc|mtc-list|rank-pass|rank-novalid)\] round=(\d+) id=(\d+) (.*)$")


def parse_bulldozer(rec: str):
    """A ``BulldozerMovePath`` record: None for ``-``, else the path record
    plus ``dest`` (the destination the search steered to), ``leveling`` /
    ``additional`` cost, ``elevation`` (final) and ``to_level`` hexes."""
    if rec == "-":
        return None
    path, dest, lev, add, elev, level = rec.split("|")
    return {"path": parse_path(path), "dest": None if dest == "-" else [int(v) for v in dest.split(",")],
            "leveling": int(lev), "additional": int(add), "elevation": int(elev),
            "to_level": [[int(v) for v in c.split(",")] for c in level.split("/") if c]}


def parse_long_range_line(line: str):
    """``(kind, record)`` of a long-range path dump line (kinds:
    ``LONG_RANGE_KEYS``), or None."""
    m = _LR.search(line)
    if not m:
        return None
    kind, rnd, uid, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).rstrip("\n")
    rec: dict = {"round": rnd, "id": uid}
    if kind == "rank-novalid":
        rec["n_in"] = int(rest.split("=")[1])
        return "novalid", rec
    if kind == "rank-pass":
        f = dict(kv.split("=", 1) for kv in rest.split())
        rec.update(n_in=int(f["nIn"]), n_valid=int(f["nValid"]), damage=f["damage"] == "true",
                   max_damage_1=float(f["maxDamage1"]), behavior=f["behavior"])
        return "passes", rec
    if kind == "lr-calc":
        if rest.startswith("skip"):
            f = dict(kv.split("=", 1) for kv in rest.split()[1:])
            rec.update(skip=True, walk=int(f["walk"]), selectable=f["selectable"] == "true")
            return "calc", rec
        g = re.match(r"me=\((-?\d+),(-?\d+)\) f=(\d+) prone=(\w+) behavior=(\w+) dests=(\S*) "
                     r"closest=(\S+) ground=(\S+) jump=(\S+) elev=(-?\d+) cf=(\S*) rubble=(\S*)", rest)
        rec.update(x=int(g.group(1)), y=int(g.group(2)), facing=int(g.group(3)),
                   prone=g.group(4) == "true", behavior=g.group(5),
                   dests=[[int(v) for v in c.split(",")] for c in g.group(6).split(";") if c],
                   closest=None if g.group(7) == "-" else [int(v) for v in g.group(7).split(",")],
                   ground=parse_bulldozer(g.group(8)), jump=parse_bulldozer(g.group(9)),
                   # her elevation; the board as she sees it: [x, y, current CF] of
                   # building / bridge hexes off the board file's CF, rubble hexes
                   elevation=int(g.group(10)), cf=_triples(g.group(11)), rubble=_triples(g.group(12)))
        return "calc", rec
    # mtc-list: tokens in the order the method appended them
    rec.update(sorted=[], level=None, los=[], pruned=[], result=None)
    for tok in rest.split(" "):
        key, _, val = tok.partition("=")
        if key == "force":
            rec["force"] = val == "true"
        elif key == "sorted":
            rec["sorted"] = [parse_bulldozer(r) for r in val.split(";") if r]
        elif key == "level":
            rec["level"] = [int(v) for v in val.split(",")]
        elif key == "los":
            path, sees = val.split("|")
            rec["los"].append({"pruned": parse_path(path), "sees": sees == "true"})
        elif key == "pruned":
            rec["pruned"].append({"pruned": parse_path(val), "deco": [], "similar": []})
        elif key in ("deco", "similar"):
            rec["pruned"][-1][key] = [parse_path(r) for r in val.split(";") if r]
        elif key == "result":
            rec["result"] = val
    return "lists", rec


_BV_LINE = re.compile(r"\[rl-heatmap-bv\] round=(\d+) id=(\d+) obj=-?\d+ bv=(-?\d+) armor=(-?\d+) "
                      r"internal=(-?\d+) broken=(\w+)")


def _morale_line(rec: dict, s: str) -> None:
    """One line of ``MoraleUtil.checkMorale``'s log block (a ``Unit`` line
    opens a unit record)."""
    m = re.match(r"BV Ratio = (-?\d+) / (-?\d+) = \S+ \(([+-]?\d+)\)", s)
    if m:
        rec.update(friendly_bv=int(m.group(1)), enemy_bv=int(m.group(2)), bv_mod=int(m.group(3)))
        return
    if s.startswith("Unit "):
        rec["units"].append({"name": s[5:]})
        return
    if not rec["units"]:
        return
    u = rec["units"][-1]
    for pat, key, conv in ((r"Needs to rally: (\w+)", "rally", lambda v: v == "true"),
                           (r"Base Target Number = (-?\d+)", "base", int),
                           (r"Damage Level (\d+)", "damage_level", int),
                           (r"Final Target Number = (-?\d+)", "target", int),
                           (r"Rolled (\d+)", "roll", int)):
        m = re.match(pat, s)
        if m:
            u[key] = conv(m.group(1))
    if s.startswith("Crippled and forced"):
        u["forced"] = True


_HM = re.compile(r"\[rl-heatmap(|-move|-moved|-age|-aged)\] round=(\d+) (.*)$")


def _triples(s: str) -> list[list[int]]:
    return [[int(v) for v in t.split(",")] for t in s.split(";") if t]


def _activity(s: str) -> dict:
    """``activity=x,y,w;... last=id,x,y;...`` of a heat-map dump line."""
    m = re.search(r"activity=(\S*) last=(\S*)", s)
    return {"activity": _triples(m.group(1)), "last": _triples(m.group(2))}


def parse_heatmap_line(line: str):
    """``(kind, record)`` of a friendly heat-map dump line (megamek
    ``rl.debug.paths``), or None. Kinds: ``state`` (``[rl-heatmap]``, at her
    decision: anchor, ratings, map), ``move`` (her move: path length, last
    step hex, the weight and its inputs, map before), ``moved`` (map after),
    ``age`` (end phase, before: units' hexes and trackable flags), ``aged``
    (after). Maps are in Java's iteration order."""
    m = _HM.search(line)
    if not m:
        return None
    kind = {"": "state", "-move": "move", "-moved": "moved", "-age": "age", "-aged": "aged"}[m.group(1)]
    rnd, rest = int(m.group(2)), m.group(3)
    rec = {"round": rnd, **_activity(rest)}
    if kind == "state":
        a = re.search(r"anchor=(\S+) ratings=(\S*)", rest)
        rec["anchor"] = None if a.group(1) == "-" else [int(v) for v in a.group(1).split(",")]
        rec["ratings"] = _triples(a.group(2))
    elif kind == "move":
        f = dict(kv.split("=", 1) for kv in rest.split(" before:")[0].split())
        rec.update(len=int(f["len"]), last_step=None if f["last"] == "-" else
                   [int(v) for v in f["last"].split(",")],
                   **{k: int(f[k]) for k in ("weight", "bv", "initbv", "walk", "anyjmp", "armor",
                                             "internal") if k in f})
    elif kind == "age":
        u = re.search(r"tracked=(\d+) units=(\S*)", rest)
        rec["tracked"] = int(u.group(1))
        rec["units"] = _triples(u.group(2))
    return kind, rec


def _collect(megamek_dir: str, unit: str, seed: int, port: int, board: str = op.DEFAULT_BOARD,
             rl_start=op.DEFAULT_RL_START, opp_start=op.DEFAULT_OPP_START,
             max_rounds: int = op.DEFAULT_MAX_ROUNDS, tacops_sprint: bool = False,
             policy: str | None = None, opp_unit: str | None = None,
             opp_state: dict | None = None):
    from tests.sim_validation.collector import collect_game_trace
    st = op.PolicyState(seed * 2 + 1, None, op.EPSILON, park=op.parse_policy(policy))

    def action_fn(obs, moves):
        units = obs.get("units", [])
        act = obs.get("active_entity_id", -1)
        me = next((u for u in units if u["id"] == act), None)
        en = next((u for u in units if u["id"] != act), None)
        if me is None or not moves:
            return 0
        return op.policy_move(me, en, moves, st)

    return collect_game_trace(megamek_dir, port=port, max_rounds=max_rounds,
                              action_fn=action_fn, rl_unit=unit, opponent_unit=opp_unit or unit,
                              board=board,
                              rl_fixed_coords=tuple(rl_start),
                              opponent_fixed_coords=tuple(opp_start),
                              firing_strategy="princess", forced_withdrawal=False,
                              tacops_sprint=tacops_sprint,
                              initial_state=({"entities": [dict(opp_state, owner=1)]}
                                             if opp_state else None))


def _slim(u: dict) -> dict:
    return {k: v for k, v in u.items() if k != "legal_moves"}


def attach_states(trace, decisions: list[dict]) -> tuple[list[dict], int]:
    """Decisions joined with the units of the RL client's observation of the
    same round; returns (rows, decisions without such an observation)."""
    rl_owner = trace.rl_owner_id
    by_round: dict[int, dict] = {}
    for s in trace.steps:
        o = s.raw_obs
        if o.get("units") and o.get("round") is not None and not o.get("terminated"):
            by_round.setdefault(o["round"], o)
    rows, missed = [], 0
    seen_round: dict[int, int] = {}
    for d in decisions:
        k = seen_round.get(d["round"], 0)
        seen_round[d["round"]] = k + 1
        o = by_round.get(d["round"])
        if o is None:
            missed += 1
            continue
        rl_u = next((u for u in o["units"] if u["owner"] == rl_owner), None)
        opp_u = next((u for u in o["units"] if u["id"] == d["id"]), None)
        en = next((e for e in d["enemies"] if rl_u and e["id"] == rl_u["id"]), None)
        if rl_u is None or opp_u is None or en is None:
            missed += 1
            continue
        opp_d = dict(_slim(opp_u), x=d["x"], y=d["y"], facing=d["facing"], prone=d["prone"],
                     heat=d["heat"], mp_used=d["mp_used"])
        rl_d = dict(_slim(rl_u), x=en["x"], y=en["y"], facing=en["facing"], prone=en["prone"],
                    mp_used=en["mp_used"], delta_distance=en["delta_distance"], moved=en["moved"])
        phys = d.get("phys")
        if phys and phys.get("round") == d["round"] and phys.get("eweap"):
            # the RL unit's weapons as she saw them (rl.debug.physk): the
            # observation is from before its move, a fall or water entry in
            # that move is not in it (T-206); impose_readiness applies them
            rl_d["eweap"] = phys["eweap"]
        rows.append({"round": d["round"], "k": k, "rl_moved": en["done"],
                     "rl_immobile": en["immobile"],
                     # the RL unit's hex when the round began (the observation is
                     # its own movement turn's: before its move)
                     "rl_was": [rl_u["x"], rl_u["y"]],
                     "java": {f: d[f] for f in ("wmp", "rmp", "jmp", "anyjmp", "behavior",
                                                "max_range", "fall_tol", "best")},
                     "opp": opp_d, "rl": rl_d, "paths_in": d["paths_in"], "ranked": d["ranked"],
                     **{k: d[k] for k in HEATMAP_KEYS + ("lr",) if k in d}})
    return rows, missed


def _lane(args, unit: str, i: int, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for attempt in range(3):
            port = args.port + i * 10 + attempt
            try:
                tr = _collect(args.megamek_dir, unit, s, port, args.board,
                              args.rl_start, args.opp_start, args.max_rounds,
                              tacops_sprint=args.tacops_sprint, policy=args.policy,
                              opp_unit=args.opp_unit,
                              opp_state=json.loads(args.opp_state) if args.opp_state else None)
            except Exception as e:  # noqa: BLE001 - a JVM hiccup: retry on the next port
                print(f"{unit} seed {s} port {port}: {type(e).__name__}: {e}", flush=True)
                continue
            log = Path(args.megamek_dir) / f"rl_java_{port}.log"
            rows, missed = attach_states(tr, parse_log(log))
            for r in rows:
                r.update(seed=s, unit=unit, board=args.board)
                if args.tacops_sprint:
                    r["sprint"] = True
                if args.opp_unit:
                    r["opp_unit"] = args.opp_unit
                if args.cell:
                    r["cell"] = args.cell
            if args.keep_logs:
                import shutil
                d = Path(args.keep_logs)
                d.mkdir(parents=True, exist_ok=True)
                tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{args.board.split('/')[-1]}_{unit}_{s}")
                shutil.copy(log, d / f"{tag}.log")
                (d / f"{tag}.trace.json.gz").write_bytes(gzip.compress(json.dumps(
                    {"rl_owner": tr.rl_owner_id, "obs": [st_.raw_obs for st_ in tr.steps]},
                    separators=(",", ":")).encode()))
            print(f"{unit} seed {s}: {len(rows)} decisions ({missed} without an observation)",
                  flush=True)
            out.extend(rows)
            break
    return out


# ---------------------------------------------------------------------------
# The checked-in fixture: compact records
# ---------------------------------------------------------------------------

# the friendly heat-map dump per decision (parse_heatmap_line; herd: the
# herding term per ranked path, ranked order)
HEATMAP_KEYS = ("herd", "hm", "hm_move", "hm_moved", "hm_age", "hm_aged", "morale", "hm_bv")
# (MOVE_SPRINT: index 4, added 2026-12-07 for the TacOps sprint collections; a
# fixture packed before it holds none: the option was off)
MOVE_TYPES = ("MOVE_NONE", "MOVE_WALK", "MOVE_RUN", "MOVE_JUMP", "MOVE_SPRINT")
TOP_RANKED = 20


def pack_path(p: list) -> int:
    """A path record's identity as one integer: x, y (5 bits each), facing (3),
    MP (5), hexes moved (5), movement type (3: index in ``MOVE_TYPES``, 7 for
    any other), jumping, final prone, legal (1 each)."""
    t = MOVE_TYPES.index(p[5]) if p[5] in MOVE_TYPES else 7
    return (p[0] | p[1] << 5 | p[2] << 10 | p[3] << 13 | p[4] << 18 | t << 23
            | p[6] << 26 | p[7] << 27 | p[8] << 28)


def unpack_path(v: int) -> dict:
    t = v >> 23 & 7
    return {"x": v & 31, "y": v >> 5 & 31, "facing": v >> 10 & 7, "mp": v >> 13 & 31,
            "hexes": v >> 18 & 31, "type": MOVE_TYPES[t] if t < len(MOVE_TYPES) else "OTHER",
            "jump": bool(v >> 26 & 1), "prone": bool(v >> 27 & 1), "legal": bool(v >> 28 & 1)}


def replays(p: list, x: int, y: int, facing: int, board) -> bool:
    """Do the path's steps, walked from (x, y, facing), end where the record
    says? False: the list was computed from another state of the unit."""
    steps = p[9]
    i = 0
    while i < len(steps):
        c = steps[i]
        if c == "<":
            i = steps.index(">", i) + 1
            continue
        i += 1
        if c == "L":
            facing = (facing + 5) % 6
        elif c == "R":
            facing = (facing + 1) % 6
        elif c in "FB":
            x, y = board.neighbor_table[x][y][facing if c == "F" else (facing + 3) % 6]
            if x < 0:
                return False
    return (x, y, facing) == (p[0], p[1], p[2])


def sim_path_key(move: dict, unit, unit_obs: dict) -> int:
    """``pack_path`` of a sim move of ``princess_paths.candidate_paths`` for
    *unit* (legal by construction), comparable with Java's packed records."""
    from megamek_gym.sim.princess_physical import path_movement_type
    t = ("none", "walk", "run", "jump", "sprint").index(
        path_movement_type(move, unit.walk_mp, unit_obs))
    return (move["dest_x"] | move["dest_y"] << 5 | move["facing"] << 10 | move["mp_used"] << 13
            | move["hexes_moved"] << 18 | t << 23 | bool(move.get("is_jump")) << 26
            | bool(move.get("prone")) << 27 | 1 << 28)


def compact(rows: list[dict], megamek_dir: str | None, games_per_cell: int | None,
            board_games: dict[str, int] | None = None, slim: bool = False,
            heatmap: bool = True) -> list[dict]:
    """Fixture records: per decision the units, Java's path list as packed
    integers (``pack_path``; sorted and delta-coded: the list's order is kept
    only in the collected file), which of them she ranked (``valid``: indices
    into the sorted list, delta-coded), ranked paths that are not in the list
    (``other``: the ranker fell back to another list), the first
    ``TOP_RANKED`` ranked paths with rank and expected damage, and ``stale``:
    a path of the list does not replay from her state (the list is from an
    earlier state: Java's path enumerator had not caught up), and the
    friendly heat-map / morale dump (``HEATMAP_KEYS``; ``herd`` for the first
    ``TOP_RANKED`` ranked paths). *slim*: without the path list (``paths``,
    ``valid``, ``other``) — the herding fixture; *heatmap* false: without the
    heat-map / morale dump but for the logged anchor (``anchor``) and her
    logged armor total (``armor_logged``) — the
    long-range fixture, which adds the
    long-range dump (``lr``: ``compact_long_range``). Read back with
    ``load_fixture``."""
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    boards: dict[str, object] = {}
    out = []
    for r in rows:
        b = r.get("board", op.DEFAULT_BOARD)
        cap = next((n for k, n in (board_games or {}).items() if k in b), games_per_cell)
        if cap is not None and r["seed"] >= cap:
            continue
        if b not in boards:
            kw = {"megamek_dir": megamek_dir} if megamek_dir else {}
            boards[b] = MegaMekSimEnv._load_board(MegaMekConfig(board=b, backend="sim", **kw))
        o = r["opp"]
        stale = not all(replays(p, o["x"], o["y"], o["facing"], boards[b])
                        for p in r["paths_in"] + r["ranked"])
        packed = [pack_path(p) for p in r["paths_in"]]
        # ranked paths as indices into the list (same record and steps); a
        # ranked path that is not in it: the ranker fell back to another list
        pool: dict[tuple, list[int]] = {}
        for i, p in enumerate(r["paths_in"]):
            pool.setdefault(tuple(p), []).append(i)
        valid, other = [], []
        for p in r["ranked"]:
            idx = pool.get(tuple(p[:10]))
            if idx:
                valid.append(idx.pop(0))
            else:
                other.append(pack_path(p))
        order = sorted(range(len(packed)), key=lambda i: packed[i])
        pos = {old: new for new, old in enumerate(order)}
        packed = _delta([packed[i] for i in order])
        valid = _delta(sorted(pos[i] for i in valid))
        rec = {k: r[k] for k in ("unit", "seed", "round", "k", "rl_moved", "rl_immobile", "rl_was")}
        for k in ("sprint", "opp_unit", "cell"):
            if k in r:
                rec[k] = r[k]
        for side in ("opp", "rl"):
            u = dict(r[side])
            if "crit_state" in u:       # the slot tables are not read by reconstruct_unit
                u["crit_state"] = {k: v for k, v in u["crit_state"].items() if k != "crit_slots"}
            rec[side] = u
        rec["board"] = b
        rec["java"] = dict(r["java"], best=pack_path(r["java"]["best"]), best_record=r["java"]["best"])
        rec.update(stale=stale, paths=packed, valid=valid, other=other,
                   top=[[pack_path(p), p[10], p[11]] for p in r["ranked"][:TOP_RANKED]])
        for k in HEATMAP_KEYS if heatmap else ():
            if k in r:
                rec[k] = _herd(r)[:TOP_RANKED] if k == "herd" else r[k]
        if (not heatmap or "lr" in r) and "hm" in r:
            # the herding anchor Java logged at her decision (the map behind
            # it is the herding fixture's subject), for the ranks
            rec["anchor"] = r["hm"]["anchor"]
        if (not heatmap or "lr" in r) and r.get("hm_bv"):
            # her armor total as logged for her Battle Value at this round's
            # decision: the stored units are the round's observation, which
            # can postdate the decision (a failed get-up's fall damage)
            logged = [h["armor"] for h in r["hm_bv"]
                      if h["round"] == r["round"] and h["id"] == o.get("id", 2)]
            if logged:
                rec["armor_logged"] = logged[-1]
        if "lr" in r:
            rec["lr"] = compact_long_range(r)
        if r.get("posture") is not None:
            # her combat posture's inputs as her resolver read them
            # (``[rl-rank-posture]``, princess_rank_terms collections;
            # tests/test_princess_rank_terms.py ``replay_postures``)
            rec["posture"] = r["posture"]
        if r.get("bstate") is not None:
            # the building / bridge CF Java's board held at the decision where
            # it changed since the start (princess_rank_terms collections)
            rec["bstate"] = r["bstate"]
        if slim:
            for k in ("paths", "valid", "other"):
                del rec[k]
        out.append(rec)
    return out


def _herd(r: dict) -> list[float]:
    """The herding term per ranked path. Upstream renamed the score
    ``herdingMod`` to ``mutualSupportMod`` (BasicPathRanker.java:2177-2190),
    so the ``[rl-paths-herd]`` dump logs NaN for every path; a collection
    with the rank-term dump (``princess_rank_terms.py``: ``fields`` /
    ``terms`` per ranked path) has it under its new name."""
    herd = r["herd"]
    if all(h != h for h in herd) and "mutualSupportMod" in (r.get("fields") or ()):
        i = r["fields"].index("mutualSupportMod")
        return [t[i] for t in r["terms"]]
    return herd


def compact_long_range(r: dict) -> dict:
    """The long-range dump of a decision for the fixture: ``calc``, the last
    ``updateLongRangePaths`` record of the decision's round that searched
    (None: none logged in this round — her lists are an earlier state's);
    ``passes`` (``[list size, valid, any damage, behaviour, damage at range
    1]`` per ``rankPaths`` pass), ``novalid`` (times ``validatePaths`` fell back to
    the long-range list), and ``list``, the last
    ``getMovePathsAndSetNecessaryTargets`` record: per long-range path the
    clipped path's record and its decorations / similar unit paths as packed
    path integers (``pack_path``, sorted, delta-coded)."""
    lr = r["lr"]
    calc = next((c for c in reversed(lr["calc"])
                 if not c.get("skip") and c["round"] == r["round"]), None)
    out = {"calc": calc,
           "passes": [[p["n_in"], p["n_valid"], p["damage"], p["behavior"], p["max_damage_1"]]
                      for p in lr["passes"]],
           "novalid": len(lr["novalid"]), "list": None}
    if lr["lists"]:
        li = lr["lists"][-1]
        out["list"] = {"result": li["result"], "level": li["level"], "force": li.get("force"),
                       "los": [[*x["pruned"][:3], x["sees"]] for x in li["los"]],
                       "sorted": li["sorted"],
                       "groups": [{"pruned": g["pruned"],
                                   "deco": _delta(sorted(pack_path(p) for p in g["deco"])),
                                   "similar": _delta(sorted(pack_path(p) for p in g["similar"]))}
                                  for g in li["pruned"]]}
    return out


def sprint_kicks(pairs: list[str], megamek_dir: str | None) -> dict:
    """The sprint-kick fixture (tests/test_princess_sprint.py) from collections
    made with ``--tacops-sprint --keep-logs`` under ``MEGAMEK_RL_DEBUG=paths,physk``:
    per decision against a moved enemy (``rl.debug.physk``'s ``[rl-phys-state]``)
    every ``MOVE_SPRINT`` path that ends within one hex of the enemy, with Java's
    own-kick and enemy-kick to-hit numbers and values (``[rl-phys-path]``), in
    ``princess_physical_states.PATH_FIELDS``. *pairs*: ``RAW:LOGDIR`` (the
    collected file names the board and the cell)."""
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    from tools.validation import princess_physical_states as phs
    decisions = []
    for pair in pairs:
        raw_path, log_dir = pair.split(":", 1)
        raw = json.loads(gzip.decompress(Path(raw_path).read_bytes()))
        board = raw["decisions"][0]["board"]
        cell = Path(raw_path).name.split(".")[0]
        kw = {"megamek_dir": megamek_dir} if megamek_dir else {}
        b = MegaMekSimEnv._load_board(MegaMekConfig(board=board, backend="sim", **kw))
        for log in sorted(Path(log_dir).glob("*.log")):
            for d in phs.parse_log(log):
                st = d["state"]
                if not st["moved"]:
                    continue
                ex, ey = st["en"]
                rows = sorted({tuple(p) for p in d["paths"]
                               if p[4] == "MOVE_SPRINT" and b.hex_distance(p[0], p[1], ex, ey) <= 1})
                if rows:
                    decisions.append({"cell": cell, "board": board, "game": log.stem,
                                      "state": st, "paths": [list(p) for p in rows]})
    return {"meta": {"source": "tools/validation/princess_path_states.py --sprint-kicks",
                     "path_fields": list(phs.PATH_FIELDS)},
            "decisions": decisions}


def _delta(xs: list[int]) -> list[int]:
    out, prev = [], 0
    for x in xs:
        out.append(x - prev)
        prev = x
    return out


def _undelta(xs: list[int]) -> list[int]:
    out, cur = [], 0
    for x in xs:
        cur += x
        out.append(cur)
    return out


def load_fixture(path: Path) -> tuple[dict, list[dict]]:
    """``(meta, decisions)`` of a compact fixture, each decision with
    ``paths`` (packed path integers, sorted) and ``valid`` (indices into it)
    decoded."""
    data = json.loads(gzip.decompress(Path(path).read_bytes()))
    for d in data["decisions"]:
        if "paths" in d:
            d["paths"] = _undelta(d["paths"])
            d["valid"] = _undelta(d["valid"])
        li = (d.get("lr") or {}).get("list")
        if li:
            for g in li["groups"]:
                g["deco"] = _undelta(g["deco"])
                g["similar"] = _undelta(g["similar"])
    return data["meta"], data["decisions"]


def enable_dump() -> None:
    """Turn on the bridge's ``rl.debug.paths`` dump for the JVMs this tool
    starts, and ``rl.debug.physk`` (``[rl-phys-state]``: the units' weapon
    readiness as her ranker saw them, ``attach_states``; logging only)."""
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    os.environ["MEGAMEK_RL_DEBUG"] = ",".join(
        names + [n for n in ("paths", "physk") if n not in names])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--megamek-dir")
    ap.add_argument("--compact", metavar="RAW", nargs="+",
                    help="build the compact fixture --out from collected files (no games); "
                         "RAW@N adds N to the file's seeds")
    ap.add_argument("--sprint-kicks", metavar="RAW:LOGDIR", nargs="+",
                    help="build the sprint-kick fixture --out from collections kept with "
                         "--keep-logs (no games)")
    ap.add_argument("--games-per-cell", type=int, default=None,
                    help="with --compact: keep seeds below this number")
    ap.add_argument("--megamek-git", default=None,
                    help="with --compact: the megamek commit that holds the dump the files were "
                         "collected with (when it was committed after the collection)")
    ap.add_argument("--board-games", action="append", default=[], metavar="BOARD=N",
                    help="with --compact: seeds kept for boards whose name contains BOARD")
    ap.add_argument("--slim", action="store_true",
                    help="with --compact: leave out the path lists (the herding fixture)")
    ap.add_argument("--no-heatmap", action="store_true",
                    help="with --compact: leave out the heat-map / morale dump but for the anchor (the long-range "
                         "fixture, tests/data/princess_longrange_states.json.gz)")
    ap.add_argument("--units", nargs="+", default=["Jenner JR7-D"])
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=None,
                    help="first port (default: a block leased from the workstation's registry, else 52000)")
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--board", default=op.DEFAULT_BOARD)
    ap.add_argument("--rl-start", type=int, nargs=2, default=list(op.DEFAULT_RL_START),
                    metavar=("X", "Y"), help="the RL unit's fixed start hex")
    ap.add_argument("--opp-start", type=int, nargs=2, default=list(op.DEFAULT_OPP_START),
                    metavar=("X", "Y"), help="Princess's fixed start hex")
    ap.add_argument("--max-rounds", type=int, default=op.DEFAULT_MAX_ROUNDS)
    ap.add_argument("--tacops-sprint", action="store_true",
                    help="play with the TacOps sprinting option on (rows carry sprint: true)")
    ap.add_argument("--policy", default=None,
                    help="the RL side's scripted policy: engage (default) or park:X,Y")
    ap.add_argument("--opp-unit", default=None, help="Princess's unit (default: the RL unit's)")
    ap.add_argument("--opp-state", default=None, metavar="JSON",
                    help="inject_state fields of Princess's unit at the start, e.g. "
                         '\'{"weapons_destroyed": [0]}\' or \'{"destroy_locations": ["LL"], "prone": true}\'')
    ap.add_argument("--cell", default=None, help="a name for this collection's rows (cell)")
    ap.add_argument("--keep-logs", default=None, metavar="DIR",
                    help="keep each game's Java log and raw observations in DIR")
    args = ap.parse_args(argv)
    if args.sprint_kicks:
        data = sprint_kicks(args.sprint_kicks, args.megamek_dir)
        Path(args.out).write_bytes(gzip.compress(
            json.dumps(data, separators=(",", ":")).encode(), mtime=0))
        print(f"{len(data['decisions'])} decisions, "
              f"{sum(len(d['paths']) for d in data['decisions'])} sprint paths -> {args.out}")
        return 0
    if args.compact:
        rows, meta = [], {}
        for f in args.compact:
            # FILE@N: the file's seeds shifted by N (two collections of the
            # same seeds, kept apart as games)
            f, _, shift = f.partition("@")
            raw = json.loads(gzip.decompress(Path(f).read_bytes()))
            for r in raw["decisions"] if shift else ():
                r["seed"] += int(shift)
            if raw["meta"].get("tacops_sprint"):
                # sprint collections: several cells of one unit and seed range
                for r in raw["decisions"]:
                    r.setdefault("cell", Path(f).name.split(".")[0])
            rows += raw["decisions"]
            meta = raw["meta"]
        caps = {k: int(v) for k, v in (a.split("=") for a in args.board_games)}
        recs = compact(rows, args.megamek_dir, args.games_per_cell, caps, slim=args.slim,
                       heatmap=not args.no_heatmap)
        recs.sort(key=lambda r: (r["board"], r["unit"], r["seed"], r["round"], r["k"]))
        meta = dict(meta, move_types=list(MOVE_TYPES), top_ranked=TOP_RANKED,
                    compact_of=[Path(f).name if "@" not in f else
                                f"{Path(f.partition('@')[0]).name}@{f.partition('@')[2]}"
                                for f in args.compact])
        if args.megamek_git:
            meta["megamek_git"] = args.megamek_git
        Path(args.out).write_bytes(gzip.compress(
            json.dumps({"meta": meta, "decisions": recs}, separators=(",", ":")).encode(), mtime=0))
        print(f"{len(recs)} of {len(rows)} decisions -> {args.out} "
              f"({Path(args.out).stat().st_size / 1e3:.0f} kB)")
        return 0
    if not args.megamek_dir:
        ap.error("--megamek-dir is required to collect")
    enable_dump()
    if args.port is None:
        from megamek_gym import workstation
        args.port = workstation.lease_port_blocks() or 52000
    seeds = list(range(args.seed0, args.seed0 + args.games))
    with ThreadPoolExecutor(args.lanes) as ex:
        # one unit at a time, its seeds over the lanes (ports are per lane)
        rows = []
        for u in args.units:
            parts = list(ex.map(lambda i: _lane(args, u, i, seeds[i::args.lanes]),
                                range(args.lanes)))
            rows += [r for p in parts for r in p]
    rows.sort(key=lambda r: (r["board"], r["unit"], r["seed"], r["round"], r["k"]))
    out = Path(args.out)
    old = []
    if args.append and out.exists():
        old = json.loads(gzip.decompress(out.read_bytes()))["decisions"]
    meta = {"source": "tools/validation/princess_path_states.py",
            "rl_start": list(args.rl_start), "opp_start": list(args.opp_start),
            "max_rounds": args.max_rounds, "tacops_sprint": args.tacops_sprint,
            "policy": args.policy or op.ENGAGE,
            "opp_state": args.opp_state,
            "megamek_git": op._git_head(Path(args.megamek_dir)), "path_fields": list(PATH_FIELDS)}
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "decisions": old + rows}
    out.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(f"{len(rows)} decisions from {args.games} games x {len(args.units)} units -> {out} "
          f"({len(old + rows)} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
