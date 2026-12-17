"""Java state corpus: stored Java observations and two-sided comparators (no JVM).

A corpus *game* is ``{"meta": {...}, "obs": [...]}``: Java's observations cut
down to what the comparators read (``slim_obs``), legal moves and Java's
pre-filter verdicts packed column-wise.  From a game come *states*:

* a **move state** — one observation with a legal-move list: the units as Java
  shows them to the unit asked to move, and Java's RL legal-move list;
* a **fire state** — one firing report plus the units of the last observation
  of the round it reports on (armor, critical hits and ammunition before the
  volley; position, movement, heat and prone state come from the report).

Comparators (one contract: exact, both directions, every skip counted):

* ``compare_moves``   the RL legal-move list (``movement.enumerate_moves``);
* ``compare_units``   walk / run / jump MP and the crippled flag;
* ``compare_fire``    per weapon: line of sight, fireability, to-hit, cover;
* ``compare_plan``    the fire plan (``firing.best_firing_plan``).

Each returns a plain dict so results can be pooled and pickled; nothing here
asserts.  ``tests/test_java_corpus.py`` pins the results on the checked-in
slice, ``tools/validation/java_corpus.py`` runs them over the whole corpus.

State classes (``unit_tags``) are read from Java's record and the board only,
never from the sim's answer.
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path

from megamek_gym.sim import firing, heat
from megamek_gym.sim.board import Board, Terrain
from megamek_gym.sim.los import (
    LosTable, _degree, compute_los, compute_partial_cover, compute_terrain_modifier, los_effects,
)
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import UNIT_TEMPLATES
from tests.sim_validation.fire_plan import _apply_fire_state, java_plan, sim_plan
from tests.sim_validation.reconstruct import (
    apply_breach, breached_locations, has_breach_fields, reconstruct_unit,
)

REPO = Path(__file__).resolve().parents[2]


def main_checkout(repo: Path = REPO) -> Path:
    """The main checkout of *repo*'s git repository (the repository itself
    outside a worktree): where ``runs/`` lives when a tool runs from a worktree."""
    import subprocess
    try:
        common = subprocess.run(["git", "-C", str(repo), "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        common = ""
    return Path(common).parent if common else repo

# ---------------------------------------------------------------------------
# Slim observation format
# ---------------------------------------------------------------------------

_OBS_KEYS = ("round", "phase", "active_entity_id", "rl_moves_first", "terminated", "truncated")
_REASON_MAX = 120


def slim_unit(u: dict) -> dict:
    """A Java unit dict without the per-slot critical tables; the jump-jet
    slots that are no longer hittable are kept as ``jj_out`` {location: n}
    (``Unit.jump_jets_remaining`` is rebuilt from it)."""
    out = {k: v for k, v in u.items() if k != "crit_state"}
    cs = u.get("crit_state")
    if cs is not None:
        cs2 = {k: v for k, v in cs.items() if k != "crit_slots"}
        jj: dict[str, int] = {}
        jj_br: dict[str, int] = {}
        breach_fields = False
        for loc, slots in (cs.get("crit_slots") or {}).items():
            n = sum(1 for s in slots if s.get("name") == "Jump Jet" and not s.get("hittable", True))
            if n:
                jj[loc] = n
            breach_fields = breach_fields or any("breached" in s for s in slots)
            # hull breach (megamek rl-building-fields): jets breached and not destroyed
            n = sum(1 for s in slots if s.get("name") == "Jump Jet" and s.get("breached")
                    and s.get("hittable", True))
            if n:
                jj_br[loc] = n
        out["crit_state"] = cs2
        out["jj_out"] = jj
        if breach_fields:
            out["jj_br"] = jj_br
    out["weapons"] = [dict({"name": w.get("name"), "location": w.get("location"),
                            "destroyed": w.get("destroyed", False)},
                           **({"breached": w["breached"]} if "breached" in w else {}))
                      for w in u.get("weapons", [])]
    return out


_CF_RE = re.compile(r"bldg_cf\((\d+)")
_BRIDGE_CF_RE = re.compile(r"bridge_cf\((\d+)")


def slim_buildings(board: dict) -> dict | None:
    """Java's building state of one observation (``board.buildings`` /
    ``board.rubble``, megamek branch ``rl-building-fields``), cut to what
    differs from the board file: ``n`` = building hexes standing (bridges
    included), ``d`` = [x, y, cf, phase_cf, basement, basement_collapsed] of
    every hex whose current or phase CF is not the hex's ``bldg_cf`` /
    ``bridge_cf`` terrain value (the board file's), whose basement is rolled
    or collapsed; ``r`` = [x, y, level] of the rubble hexes; ``src`` = whose
    board Java read ("server").  None for a record without the fields."""
    if "buildings" not in board:
        return None
    file_cf = {}
    for h in board.get("hexes", []):
        m = _CF_RE.search(h.get("terrain", "")) or _BRIDGE_CF_RE.search(h.get("terrain", ""))
        if m:
            file_cf[(h["x"], h["y"])] = int(m.group(1))
    d = []
    for b in board["buildings"]:
        cf0 = file_cf.get((b["x"], b["y"]))
        if (b["cf"] != cf0 or b["phase_cf"] != cf0 or b["basement"] != "UNKNOWN"
                or b["basement_collapsed"]):
            d.append([b["x"], b["y"], b["cf"], b["phase_cf"], b["basement"],
                      int(b["basement_collapsed"])])
    return {"n": len(board["buildings"]), "d": d,
            "r": [[r["x"], r["y"], r["level"]] for r in board.get("rubble", [])],
            "src": board.get("buildings_source", "")}


def pack_moves(moves: list[dict]) -> dict:
    """Java's RL legal moves, column-wise.  ``path`` is the flat hex sequence
    of the path's steps, ``bm`` the bit mask of its BACKWARDS steps; a step
    type other than FORWARDS / BACKWARDS is kept by name in ``st``."""
    cols = {k: [] for k in ("x", "y", "f", "j", "mp", "hm", "p", "pr", "los", "path", "bm")}
    odd: dict[str, list] = {}
    for i, m in enumerate(moves):
        cols["x"].append(m["dest_x"])
        cols["y"].append(m["dest_y"])
        cols["f"].append(m["facing"])
        cols["j"].append(int(bool(m.get("jumping"))))
        cols["mp"].append(m["mp_used"])
        cols["hm"].append(m["hexes_moved"])
        cols["p"].append(m.get("success_probability", 1.0))
        cols["pr"].append(int(bool(m.get("prone"))))
        cols["los"].append(int(bool(m.get("has_los"))))
        flat, bm = [], 0
        for k, s in enumerate(m.get("path_steps", [])):
            flat += [s["x"], s["y"]]
            t = s.get("step_type")
            if t == "BACKWARDS":
                bm |= 1 << k
            elif t != "FORWARDS":
                odd.setdefault(str(i), []).append([k, t])
        cols["path"].append(flat)
        cols["bm"].append(bm)
    if odd:
        cols["st"] = odd
    return cols


def pack_pre(pre: list[dict]) -> dict:
    """Java's pre-filter list (every enumerated end state with its verdict:
    ``legal``, ``building_collapse``, ``illegal`` + reason, ...)."""
    cols = {k: [] for k in ("x", "y", "f", "j", "mp", "hm", "s", "psr")}
    table: list[str] = []
    index: dict[str, int] = {}
    for m in pre:
        cols["x"].append(m["dest_x"])
        cols["y"].append(m["dest_y"])
        cols["f"].append(m["facing"])
        cols["j"].append(int(bool(m.get("jumping"))))
        cols["mp"].append(m["mp_used"])
        cols["hm"].append(m["hexes_moved"])
        cols["psr"].append(m.get("psr_probability", 1.0))
        s = m.get("filter_status", "")
        r = (m.get("illegal_reason") or "")[:_REASON_MAX]
        key = s if not r else f"{s}: {r}"
        if key not in index:
            index[key] = len(table)
            table.append(key)
        cols["s"].append(index[key])
    cols["verdicts"] = table
    return cols


def slim_obs(obs: dict) -> dict:
    out = {k: obs[k] for k in _OBS_KEYS if k in obs}
    if "units" in obs:
        out["units"] = [slim_unit(u) for u in obs["units"]]
    fr = obs.get("firing_report")
    if fr:
        out["fr"] = {k: v for k, v in fr.items() if k not in ("opp_entities", "opp_weapons")}
    if obs.get("legal_moves"):
        out["moves"] = pack_moves(obs["legal_moves"])
    if obs.get("pre_filter_legal_moves"):
        out["pre"] = pack_pre(obs["pre_filter_legal_moves"])
    psrs = (obs.get("roll_log") or {}).get("psrs")
    if psrs:
        out["psrs"] = psrs
    # megamek rl-building-fields: building state, hull-breach and building records
    bld = slim_buildings(obs.get("board") or {})
    if bld is not None:
        out["bld"] = bld
    for key, short in (("breaches", "breaches"), ("building_events", "bev")):
        recs = (obs.get("roll_log") or {}).get(key)
        if recs:
            out[short] = recs
    return out


def write_game(path: Path, meta: dict, obs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", compresslevel=6) as f:
        json.dump({"meta": meta, "obs": obs}, f, separators=(",", ":"))
    tmp.replace(path)


def read_game(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Boards
# ---------------------------------------------------------------------------

_BOARDS: dict[str, Board] = {}
_LOS: dict[str, LosTable] = {}


def megamek_dir() -> Path:
    for cand in (REPO / "megamek", REPO.parent / "megamek"):
        if (cand / "megamek" / "data" / "boards").is_dir():
            return cand
    raise FileNotFoundError("no megamek checkout beside the repository")


def board_for(name: str) -> Board:
    if name not in _BOARDS:
        if name.endswith("Woodland"):
            _BOARDS[name] = Board.from_embedded("Woodland")
        else:
            _BOARDS[name] = Board.from_file(
                megamek_dir() / "megamek" / "data" / "boards" / (name + ".board"))
    return _BOARDS[name]


class LazyLosTable(LosTable):
    """``LosTable`` filled pair by pair on first use, with the functions the
    full table is built from (``los.compute_los`` / ``compute_terrain_modifier``
    / ``compute_partial_cover``): the same values, without the all-pairs build
    (a minute for the 32x17 board), for comparators that read a few hundred
    pairs."""

    def __init__(self, board: Board) -> None:    # no super().__init__: no all-pairs build
        self.board = board
        self._terrain_generation = board._terrain_generation
        self._w, self._h = board.width, board.height
        self._state_cache = {}
        self._pairs: dict[tuple, tuple[bool, int, bool]] = {}

    def _pair(self, x1, y1, x2, y2):
        key = (x1, y1, x2, y2)
        hit = self._pairs.get(key)
        if hit is None:
            b = self.board
            hit = self._pairs[key] = (compute_los(b, x1, y1, x2, y2),
                                      compute_terrain_modifier(b, x1, y1, x2, y2),
                                      compute_partial_cover(b, x1, y1, x2, y2))
        return hit

    def has_los(self, x1, y1, x2, y2):
        return self._pair(x1, y1, x2, y2)[0]

    def terrain_modifier(self, x1, y1, x2, y2):
        return self._pair(x1, y1, x2, y2)[1]

    def has_partial_cover(self, x1, y1, x2, y2):
        return self._pair(x1, y1, x2, y2)[2]

    def effects(self, x1, y1, src_abs, x2, y2, tgt_abs, target_standing=True):
        board = self.board
        if (target_standing and src_abs == board.elevation(x1, y1) + 1
                and tgt_abs == board.elevation(x2, y2) + 1):
            return self._pair(x1, y1, x2, y2)
        key = (x1, y1, src_abs, x2, y2, tgt_abs, target_standing)
        hit = self._state_cache.get(key)
        if hit is None:
            hit = self._state_cache[key] = los_effects(board, x1, y1, src_abs, x2, y2, tgt_abs,
                                                       target_standing)
        return hit


def los_for(name: str) -> LosTable:
    if name not in _LOS:
        _LOS[name] = LazyLosTable(board_for(name))
    return _LOS[name]


# ---------------------------------------------------------------------------
# States and state classes
# ---------------------------------------------------------------------------

def unit_name(u: dict) -> str:
    return f"{u['chassis']} {u['model']}".strip()


def rebuild_unit(u: dict, walk_override: bool = True, breach: bool = False, breach_bins: bool = True,
                 exposure: bool = True):
    """The sim unit of a (slim) Java unit dict.  ``walk_override=False``
    leaves the walk MP to the sim's own rule (``compare_units``).  The unit
    carries Java's hull-breach state the way the sim's rule keeps it
    (``reconstruct.apply_exposure``) unless ``exposure=False``.
    ``breach=True`` (with ``exposure=False``) puts the breach state on it by
    the groundwork's reference emulation instead (``reconstruct.apply_breach``;
    applied after the destroyed jump jets)."""
    unit = reconstruct_unit(u, unit_name(u), exposure=exposure and not breach)
    if not walk_override:
        unit._mp_walk_override = None
    for loc, n in (u.get("jj_out") or {}).items():
        from megamek_gym.sim.unit import LOC_NAMES, Location
        key = Location(LOC_NAMES.index(loc))
        if key in unit.jump_jets_remaining:
            unit.jump_jets_remaining[key] = max(0, unit.jump_jets_remaining[key] - n)
    if breach:
        apply_breach(unit, u, bins=breach_bins)
    return unit


def building_state(obs: dict, board: Board) -> dict | None:
    """Java's building state at a (slim) observation as {(x, y): {"cf",
    "phase_cf", "basement", "collapsed"}} for the hexes that differ from the
    board file, plus ``"rubble"``: {(x, y): level}; None for a record without
    the fields.  A building hex of the board file that is rubble now has
    collapsed (it is no building hex in Java any more)."""
    bld = obs.get("bld")
    if bld is None:
        return None
    out = {(x, y): {"cf": cf, "phase_cf": pcf, "basement": bas, "collapsed": bool(col)}
           for x, y, cf, pcf, bas, col in bld["d"]}
    out["rubble"] = {(x, y): lvl for x, y, lvl in bld["r"]}
    return out


def board_with_buildings(obs: dict, board: Board) -> Board:
    """The board as Java's record has it (``bld``, megamek branch
    ``rl-building-fields``): on a snapshot of the file's board, the building
    hexes that are rubble in Java collapsed, then each differing building
    hex's current / phase CF, basement type and basement collapse
    (``building_states.apply_state``), a bridge's CF. *board* itself for a
    record without the fields or with nothing that differs (T-016)."""
    bld = obs.get("bld")
    if not bld or not (bld["d"] or bld["r"]):
        return board
    from megamek_gym.sim.board import BASEMENT_NAMES
    b = board.snapshot()
    for x, y, _level in bld["r"]:
        if b.has_building(x, y):
            b.collapse_building(x, y)
    for x, y, cf, pcf, bas, col in bld["d"]:
        if b.has_bridge(x, y):
            b._bridge_cf[x][y] = cf
            if cf <= 0:
                b.collapse_bridge(x, y)
            continue
        if not b.has_building(x, y):
            continue
        b._bldg_cf[x][y] = cf
        b._bldg_phase_cf[x][y] = pcf
        b._bldg_basement[x][y] = BASEMENT_NAMES.index(bas)
        b._bldg_basement_collapsed[x][y] = bool(col)
    return b


def collapsed_hexes(obs: dict, board: Board) -> set:
    """Building hexes of the board file that Java's record shows as rubble."""
    st = building_state(obs, board)
    if st is None:
        return set()
    return {h for h in st["rubble"] if board.has_building(*h)}


def terrain_tag(board: Board, x: int, y: int) -> str:
    if not board.in_bounds(x, y):
        return "off-board"
    if board.has_bridge(x, y):
        return "bridge"
    if board.has_building(x, y):
        return "building"
    d = board.water_depth(x, y)
    if d:
        return "water1" if d == 1 else "water2+"
    if board.has_pavement(x, y):
        return "pavement"
    t = board.terrain(x, y)
    if t in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
        return "woods"
    if t == Terrain.ROUGH:
        return "rough"
    return "open"


def level_tag(u: dict, board: Board, collapsed=()) -> str:
    """Where Java's ``elevation`` (above the hex surface) puts a unit on a
    building or bridge hex: ``on-roof`` / ``on-deck`` (where the sim, which
    keeps no unit elevation, takes every unit on such a hex to be), or
    ``in-building`` / ``in-basement`` / ``under-bridge``; '' elsewhere and
    when Java's record has no elevation.  *collapsed*: the building hexes of
    the board file that Java's record shows as rubble (``collapsed_hexes``):
    a unit there is ``on-rubble``, whatever the board file says."""
    if "elevation" not in u or not board.in_bounds(u["x"], u["y"]):
        return ""
    e, x, y = u["elevation"], u["x"], u["y"]
    if (x, y) in collapsed:
        return "on-rubble"
    if board.has_bridge(x, y):
        return "on-deck" if e == board.bridge_elev(x, y) else "under-bridge"
    if board.has_building(x, y):
        if e == board.building_elev(x, y):
            return "on-roof"
        return "in-basement" if e < 0 else ("in-building" if e == 0 else "in-building-upper")
    if e != -board.water_depth(x, y):
        return "elev%+d" % e
    return ""


def damage_tags(u: dict) -> list[str]:
    """Movement-relevant damage of a Java unit dict."""
    tags = []
    cs = u.get("crit_state") or {}
    if cs.get("gyro_hits"):
        tags.append("gyro%d" % min(2, cs["gyro_hits"]))
    legs = [cs.get("right_leg", {}), cs.get("left_leg", {})]
    if any(l.get("hip_hits") for l in legs):
        tags.append("hip")
    if any(l.get("upper_leg_hits") or l.get("lower_leg_hits") or l.get("foot_hits") for l in legs):
        tags.append("leg-actuator")
    gone = sum(1 for a in u.get("armor", []) if a.get("location") in ("RL", "LL")
               and a.get("internal", 1) <= 0)
    if gone:
        tags.append("leg-gone%d" % gone)
    if cs.get("engine_hits"):
        tags.append("engine")
    if u.get("heat", 0) >= 5:
        tags.append("heat5+")
    if u.get("crew_unconscious"):
        tags.append("pilot-out")
    if u.get("shutdown"):
        tags.append("shutdown")
    if u.get("jj_out"):
        tags.append("jj-out")
    return tags


def unit_tags(u: dict, board: Board, collapsed=()) -> tuple[str, ...]:
    """State class of a unit: posture, terrain, Java's elevation above the
    hex surface, damage.  The terrain is the board file's; *collapsed* (see
    ``level_tag``) marks a unit on a building hex that is rubble in Java."""
    tags = ["prone" if u.get("prone") else "standing", terrain_tag(board, u["x"], u["y"])]
    lvl = level_tag(u, board, collapsed)
    if lvl:
        tags.append(lvl)
    tags += damage_tags(u)
    return tuple(tags)


def active_unit(obs: dict) -> dict | None:
    aid = obs.get("active_entity_id", -1)
    return next((u for u in obs.get("units", []) if u.get("id") == aid
                 and u.get("crit_state") is not None), None)


def move_states(game: dict):
    """(index, observation) of every observation with a legal-move list."""
    for i, o in enumerate(game["obs"]):
        if o.get("moves") and not o.get("terminated") and not o.get("truncated"):
            yield i, o


def fire_states(game: dict):
    """(index, units before the volley, firing report): one per owner and
    round, the units from the last observation of the round reported on."""
    last_of_round: dict[int, dict] = {}
    for o in game["obs"]:
        if o.get("units") and not o.get("terminated") and not o.get("truncated"):
            last_of_round[o.get("round", -1)] = o
    seen = set()
    for i, o in enumerate(game["obs"]):
        fr = o.get("fr")
        if not fr or "rl_entity" not in fr or "opp_entity" not in fr:
            continue
        key = (fr.get("round"), fr["rl_entity"]["owner"])
        pre = last_of_round.get(fr.get("round"))
        if key in seen or pre is None:
            continue
        seen.add(key)
        yield i, pre["units"], fr


#: the last plain description of a get-up roll on rubble: Java logs a roll
#: under ``roll.getLastPlainDesc()`` (TWGameManager.java:9293), and
#: ``Entity.checkGetUp`` appends the hex's terrain modifiers after "getting up"
#: (Entity.java:9142-9143, Terrain.java:372)
_GET_UP_TERRAIN = ("Rubble", "Ultra Rubble")


def standup_attempts(game: dict, rnd: int, entity_id: int) -> int:
    """Java's get-up rolls of a unit in the movement phase of round *rnd*,
    counted from the roll log (``psrs``), independently of its heat: every
    roll the unit made between an observation of round *rnd* and the next
    one (the corpus games are dual-bot, so every move has its own
    observation) under the trigger "getting up", or under a terrain
    modifier's description ("Rubble") while the unit was prone at that
    observation. Each attempt adds 1 to ``Entity.heatBuildup``
    (MovePathHandler.java:3123-3134; ``heat.movement_heat``). Not counted: an
    attempt Java passes without a roll (``AUTOMATIC_SUCCESS``,
    TWGameManager.java:9273-9275), which only a quad mek with four working
    legs gets (Entity.java:9119-9125, QuadMek.java:318-320); the sim's
    units are bipeds."""
    obs = game["obs"]
    n = 0
    for j in range(1, len(obs)):
        prev = obs[j - 1]
        if prev.get("round") != rnd:
            continue
        for p in obs[j].get("psrs", ()):
            if p.get("entity_id") != entity_id:
                continue
            t = p.get("trigger")
            if t == "getting up":
                n += 1
            elif t in _GET_UP_TERRAIN:
                u = next((u for u in prev.get("units", ()) if u.get("id") == entity_id), None)
                n += bool(u and u.get("prone"))
    return n


def fire_standups(game: dict, fr: dict) -> list[int]:
    """[attacker, target] stand-up attempts in the round a report is on."""
    return [standup_attempts(game, fr.get("round"), fr[e]["entity_id"])
            for e in ("rl_entity", "opp_entity")]


# ---------------------------------------------------------------------------
# Comparator: legal moves
# ---------------------------------------------------------------------------

def java_variants(moves: dict) -> list[tuple]:
    return list(zip(moves["x"], moves["y"], moves["f"], map(bool, moves["j"]),
                    moves["mp"], moves["hm"]))


def sim_variant(m: dict) -> tuple:
    return (m["dest_x"], m["dest_y"], m["facing"], bool(m.get("is_jump")),
            m["mp_used"], m["hexes_moved"])


def _verdicts(pre: dict | None) -> tuple[dict, dict]:
    """{variant: verdict} and {end state: set of verdicts} of Java's
    pre-filter list."""
    by_var: dict[tuple, str] = {}
    by_end: dict[tuple, set] = {}
    if pre:
        t = pre["verdicts"]
        for x, y, f, j, mp, hm, s in zip(pre["x"], pre["y"], pre["f"], pre["j"],
                                         pre["mp"], pre["hm"], pre["s"]):
            by_var[(x, y, f, bool(j), mp, hm)] = t[s]
            by_end.setdefault((x, y, f, bool(j)), set()).add(t[s])
    return by_var, by_end


def _short_verdict(v: str) -> str:
    """A verdict without its numbers and coordinates (class label)."""
    import re
    if v.startswith("illegal: cascade"):
        return "illegal: cascade"
    v = re.sub(r"\(Coords.*", "", v)
    v = re.sub(r"water\(\d+,\d+\)", "water", v)
    v = re.sub(r" mpUsed=.*", "", v)
    return v or "illegal: (no reason)"


def compare_moves(obs: dict, board: Board, enumerate_fn=None) -> dict:
    """Java's RL legal-move list of one observation against the sim's.

    Variants are (hex, facing, jump, MP, hexes moved); end states (hex,
    facing, jump).  On shared variants the success probability and the path
    (hexes, backward steps) are compared.  Returns ``{"skip": reason}`` or the
    counts and difference lists (both directions)."""
    ju = active_unit(obs)
    if ju is None:
        return {"skip": "no active unit"}
    if ju.get("mp_used", 0) > 0:
        return {"skip": "partial move (mp_used > 0)"}
    if unit_name(ju) not in UNIT_TEMPLATES:
        return {"skip": "unit not in the sim"}
    me = rebuild_unit(ju)
    enemies = [rebuild_unit(u) for u in obs["units"]
               if u.get("id") != ju["id"] and u.get("crit_state") is not None
               and unit_name(u) in UNIT_TEMPLATES]
    # the buildings as Java's record has them, where it carries them (T-016)
    board0, board = board, board_with_buildings(obs, board)
    sim = (enumerate_fn or enumerate_moves)(me, board, enemies or None)
    jm = obs["moves"]
    jv = java_variants(jm)
    sv = [sim_variant(m) for m in sim]
    jset, sset = set(jv), set(sv)
    jend, send = {v[:4] for v in jv}, {v[:4] for v in sv}
    jxyf, sxyf = {v[:3] for v in jv}, {v[:3] for v in sv}
    by_var, by_end = _verdicts(obs.get("pre"))

    sim_only = sorted(sset - jset)
    java_only = sorted(jset - sset)
    sgroup_paths = {sv_: tuple(tuple(h) for h in m.get("path", ())) for m, sv_ in zip(sim, sv)}
    verdict = Counter()
    sim_only_v = []
    for v in sim_only:
        if v in by_var:
            lab = "variant " + _short_verdict(by_var[v])
        elif v[:4] in jend:
            lab = "another variant of a Java end state"
        elif v[:4] in by_end:
            lab = "end state " + " | ".join(sorted({_short_verdict(x) for x in by_end[v[:4]]}))
        else:
            lab = "not enumerated by Java"
        verdict[lab] += 1
        sim_only_v.append((v, lab, sgroup_paths.get(v, ())))

    # shared variants: success probability and path.  A variant can come with
    # several paths on either side, so both are compared as sets per variant.
    jgroup: dict[tuple, list] = {}
    for i, v in enumerate(jv):
        flat = jm["path"][i]
        jgroup.setdefault(v, []).append(
            (round(jm["p"][i], 12), tuple(zip(flat[0::2], flat[1::2])), jm["bm"][i]))
    sgroup: dict[tuple, list] = {}
    for m, v in zip(sim, sv):
        sgroup.setdefault(v, []).append(
            (round(m.get("success_probability", 1.0), 12),
             tuple(tuple(h) for h in m.get("path", ())), m.get("backward_mask", 0)))
    prob_diff, path_diff, back_diff = [], [], []
    n_path = 0
    for v in sorted(jset & sset):
        jg, sg = sorted(set(jgroup[v])), sorted(set(sgroup[v]))
        if jg == sg:
            n_path += not v[3]
            continue
        jp, sp = sorted({g[0] for g in jg}), sorted({g[0] for g in sg})
        if v[3]:            # a jump has no ground path: the probability only
            if jp != sp:
                prob_diff.append((v, sg, jg))
            continue
        n_path += 1
        if {g[1] for g in jg} != {g[1] for g in sg}:
            path_diff.append((v, sg, jg))       # another path (its probability may differ too)
        elif jp != sp:
            prob_diff.append((v, sg, jg))       # the same path, another success probability
        else:
            back_diff.append((v, sg, jg))       # the same hexes, other steps backward
    java_only_v = [(v, jgroup[v][0][1]) for v in java_only]
    # (a variant at an end state both sides offer is M-variant's: no tag)
    causes = building_causes(obs, board0, board, me, enemies, sim, sv,
                             [t for t in sim_only_v if t[0][:4] not in jend],
                             [(v, jgroup[v][0][1], jgroup[v][0][2]) for v in java_only
                              if v[:4] not in send], by_end)
    return {
        "n_java": len(jset), "n_sim": len(sset), "n_shared": len(jset & sset),
        "n_java_end": len(jend), "n_sim_end": len(send),
        "java_dup": len(jv) - len(jset), "sim_dup": len(sv) - len(sset),
        "sim_only": sim_only_v,
        "java_only": java_only_v,
        # the checked cause of a move around a building ({(side, variant): tag},
        # ``building_causes``)
        "cause": causes,
        # the action mask: (hex, facing) reachable in any mode
        "n_java_xyf": len(jxyf), "n_sim_xyf": len(sxyf),
        "sim_only_xyf": sorted(sxyf - jxyf), "java_only_xyf": sorted(jxyf - sxyf),
        "sim_only_end": sorted(send - jend), "java_only_end": sorted(jend - send),
        "sim_only_verdict": dict(verdict),
        "start": (ju["x"], ju["y"], ju["facing"]), "mp": (me.walk_mp, me.run_mp, me.jump_mp),
        "prob_diff": prob_diff, "n_path": n_path, "path_diff": path_diff, "back_diff": back_diff,
    }


# ---------------------------------------------------------------------------
# Checked causes of the moves around buildings (2026-12-16-t720-building-moves)
# ---------------------------------------------------------------------------
# Each tag is a check on the move that predicts exactly that it differs
# (docs/experiments/2026-12-16-t720-building-moves.md); a move no check
# explains keeps no tag and stays in its mechanism's unverified catch-all.
CAUSE_FLOOR = "floor rule"
CAUSE_WEAK = "weak building in Java's search"
CAUSE_RUBBLE = "rubble roll"
CAUSE_ROOF_JUMP = "jump start at the group roof"


def _step_direction(board: Board, a, b) -> int:
    for d in range(6):
        if tuple(board.neighbor_table[a[0]][a[1]][d]) == (b[0], b[1]):
            return d
    raise ValueError(f"{a} and {b} are not adjacent")


def floor_refused(board: Board, start: tuple, path, bmask: int, final_facing: int) -> bool:
    """A ground path of a mek starting at elevation 0 (on the street) that
    Java's compile refuses or makes illegal: each hex step judged at the
    elevation Java compiles it to (``inside.step``: the destination altitude
    of a building hex is its floor while the entity's own elevation is 0 in
    climb mode, MoveStep.java:3932-3935; up / down at most 2, :4120-4135; a
    backward step keeps the altitude, :3976-3991; a climb onto a building of
    more than 2 levels, ``compileIllegal``), each turn where the facing must
    change by ``inside.turn_possible_at`` (a turn keeps the step's
    ``isThisStepBackwards``)."""
    from megamek_gym.sim import inside
    x, y, f = start
    e, bprev = 0, False
    for i, h in enumerate(path):
        bwd = bool(bmask >> i & 1)
        d = _step_direction(board, (x, y), h)
        need = (d + 3) % 6 if bwd else d
        if need != f and not inside.turn_possible_at(board, x, y, e, 0, bprev):
            return True
        s = inside.step(board, x, y, e, h[0], h[1], 0, bwd, 1, ())
        if s is None or s[3]:
            return True
        x, y, f, e, bprev = h[0], h[1], need, s[0], bwd
    return final_facing != f and not inside.turn_possible_at(board, x, y, e, 0, bprev)


def backward_onto_roof(board: Board, start: tuple, path, bmask: int) -> bool:
    """A ground path of a mek starting at elevation 0 with a backward step
    the floor rule keeps level (Java legal, MoveStep.java:3932-3935,
    3976-3991) across a change of roof height, which the sim's default
    search refuses (its cost tables put the mek on every roof)."""
    from megamek_gym.sim import inside

    def roof(a, b):
        return board._elev[a][b] + (board._bldg_elev[a][b] if board._bldg_cf[a][b] > 0 else 0)
    x, y = start[:2]
    e = 0
    for i, h in enumerate(path):
        bwd = bool(bmask >> i & 1)
        s = inside.step(board, x, y, e, h[0], h[1], 0, bwd, 1, ())
        if s is None:
            return False
        if bwd and roof(x, y) != roof(h[0], h[1]):
            return True
        x, y, e = h[0], h[1], s[0]
    return False


def building_causes(obs: dict, board0: Board, board: Board, me, enemies, sim, sv, sim_only_v,
                    java_only_v, by_end: dict) -> dict:
    """``{("S" | "J", variant): tag}`` for the sim-only / Java-only moves
    around buildings whose cause a check confirms
    (docs/experiments/2026-12-16-t720-building-moves.md):

    * ``CAUSE_RUBBLE``: a standing unit's ground path enters a hex that is
      rubble in Java's record; Java's success probability has the rubble
      roll (``Entity.checkRubbleMove``, Entity.java:9563-9592, read by
      SharedUtility.java:319), the sim's none (T-009);
    * ``CAUSE_FLOOR``: a unit at elevation 0 whose sim path Java's floor
      rule refuses (``floor_refused``), or a Java path with a backward step
      onto a roof (``backward_onto_roof``) (T-008);
    * ``CAUSE_WEAK``: Java dropped the end state as a building collapse, the
      sim's path at it crosses no building the collapse filter refuses, and
      every path Java's own search keeps there (``inside.rl_moves``: no
      building refused while searching, RLBotClient.java:1862-1869, the
      collapse filter after it, :1776) crosses one: the sim's search refuses
      weak buildings (``unit_tonnage``) and keeps a path around (T-234);
    * ``CAUSE_ROOF_JUMP``: a jump from a roof that the jump search does not
      reach from Java's start altitude, the entity's own elevation
      (MovePath.java:569-582, MoveStep.java:641-645), where the sim starts
      it at the building group's highest roof (``_bldg_roof``) (T-740).
    """
    out: dict = {}
    if not board0.has_any_building:
        return out
    from megamek_gym.sim import movement
    from megamek_gym.sim.elevation import unit_elevation
    own = unit_elevation(me, board)
    start = (me.x, me.y, me.facing)
    smove = dict(zip(sv, sim))
    rubble = {(x, y) for x, y, _lv in (obs.get("bld") or {}).get("r", ())}
    others: dict = {}
    for e in enemies:
        if not e.destroyed and e.deployed:
            others[(e.x, e.y)] = others.get((e.x, e.y), 0) + e.template.tonnage
    java_ends = None
    roof_jumps = None
    for v, lab, path in sim_only_v:
        if v[3]:
            if not (board.has_building(me.x, me.y) and own == board.building_elev(me.x, me.y)):
                continue
            if roof_jumps is None:
                enemy_xy = (enemies[0].x, enemies[0].y) if len(enemies) == 1 else None
                roof_jumps = {sim_variant(m) for m in movement._enumerate_jump_moves(
                    me, board, enemy_xy=enemy_xy, start_alt=board._elev[me.x][me.y] + own)}
            if v not in roof_jumps:
                out[("S", v)] = CAUSE_ROOF_JUMP
            continue
        if _where(board0, v, path) != "building":
            continue
        if not me.prone and any(tuple(h) in rubble for h in path):
            out[("S", v)] = CAUSE_RUBBLE
        elif own == 0 and floor_refused(board, start, path, smove[v].get("backward_mask", 0), v[2]):
            out[("S", v)] = CAUSE_FLOOR
        elif own == 0 and "building_collapse" in by_end.get(v[:4], ()):
            if movement._rl_will_building_collapse(smove[v], me, board, others):
                continue
            if java_ends is None:
                from megamek_gym.sim import inside
                java_ends = {}
                for m in inside.rl_moves(me, board, enemies):
                    java_ends.setdefault((m["dest_x"], m["dest_y"], m["facing"]), []).append(
                        movement._rl_will_building_collapse(m, me, board, others))
            kept = java_ends.get(v[:3], [])
            if kept and all(kept):
                out[("S", v)] = CAUSE_WEAK
    for v, path, bm in java_only_v:
        if v[3] or own != 0 or _where(board0, v, path) != "building":
            continue
        if backward_onto_roof(board, start, path, bm):
            out[("J", v)] = CAUSE_FLOOR
    return out


# ---------------------------------------------------------------------------
# Comparator: MP and crippled flag
# ---------------------------------------------------------------------------

def compare_units(obs: dict, wet: dict | None = None, breach_bins: bool = True) -> dict:
    """Walk / run / jump MP by the sim's own rules and ``is_crippled`` against
    Java's unit fields, for every unit of the observation still in the game.

    A difference carries what the record says about the unit: ``doomed`` (a
    location at Java's ARMOR_DOOMED, -2: lost in the current phase, which
    Java's MP does not count until the phase ends and this reconstruction
    cannot tell from a destroyed one), ``jj`` (a jump-jet slot no longer
    hittable) and the unit's water history (*wet*: {owner: tags})."""
    out = {"n": 0, "diff": []}
    for u in obs.get("units", []):
        if u.get("crit_state") is None or unit_name(u) not in UNIT_TEMPLATES:
            out.setdefault("skipped", Counter())["no crit state / not in the sim"] += 1
            continue
        if u.get("destroyed"):
            out.setdefault("skipped", Counter())["destroyed"] += 1
            continue
        s = rebuild_unit(u, walk_override=False)
        out["n"] += 1
        # Hull breach (records of megamek rl-building-fields): the same values
        # with Java's breach state on the unit (``reconstruct.apply_breach``),
        # one ``breach`` entry per field (unit, field, breached locations, sim
        # value with the breach state, Java's value, differs without it).
        locs = tuple(breached_locations(u)) if has_breach_fields(u) else None
        sb = rebuild_unit(u, walk_override=False, breach=True, breach_bins=breach_bins) if locs else None
        # ... and the unit without any breach state (the sim before the rule):
        # what the ``breach`` entries call "differs without it"
        s0 = rebuild_unit(u, walk_override=False, exposure=False) if locs else s
        for field, sim_v, sim_0 in (("mp_walk", s.walk_mp, s0.walk_mp), ("mp_run", s.run_mp, s0.run_mp),
                                    ("mp_jump", s.jump_mp, s0.jump_mp),
                                    ("crippled", s.is_crippled(), s0.is_crippled())):
            differs = field in u and u[field] != sim_v
            if differs:
                doomed = any(a.get("internal") == -2 for a in u.get("armor", []))
                out["diff"].append((u["id"], field, sim_v, u[field],
                                    ("doomed" if doomed else "") + (" jj" if u.get("jj_out") else ""),
                                    tuple((wet or {}).get(u["owner"], ()))))
            differs = field in u and u[field] != sim_0
            if locs is not None and field in u and (differs or locs):
                with_breach = sim_0 if sb is None else getattr(sb, {
                    "mp_walk": "walk_mp", "mp_run": "run_mp", "mp_jump": "jump_mp"}.get(field, ""), None)
                if sb is not None and field == "crippled":
                    with_breach = sb.is_crippled()
                out.setdefault("breach", []).append(
                    (u["id"], field, locs, with_breach, u[field], differs))
    return out


# ---------------------------------------------------------------------------
# Comparator: fire (line of sight, fireability, to-hit, cover) and fire plan
# ---------------------------------------------------------------------------

def fire_units(pre_units: list[dict], fr: dict, standup, elev=None):
    """(attacker, target) sim units at the firing phase of a report, or None.
    *standup*: [attacker, target] stand-up attempts of the round, from Java's
    get-up rolls (``fire_standups``; a fixture state's ``su``).
    *elev*: Java's elevations of the two at the volley (``fire_elevations``,
    which the caller reads with the observation holding the report); None
    reads them off *pre_units*."""
    owner, enemy = fr["rl_entity"]["owner"], fr["opp_entity"]["owner"]
    pm = next((u for u in pre_units if u.get("owner") == owner and u.get("crit_state") is not None), None)
    pe = next((u for u in pre_units if u.get("owner") == enemy and u.get("crit_state") is not None), None)
    if pm is None or pe is None:
        return None
    if unit_name(pm) not in UNIT_TEMPLATES or unit_name(pe) not in UNIT_TEMPLATES:
        return None
    me, en = rebuild_unit(pm), rebuild_unit(pe)
    if elev is None:
        elev = fire_elevations(fr, pre_units)
    for unit, ent, e, su in ((me, fr["rl_entity"], elev[0], standup[0]),
                             (en, fr["opp_entity"], elev[1], standup[1])):
        _apply_fire_state(unit, ent)
        if e is not None:
            # Java's elevation at the volley (the report's own, else the
            # observation's on the same hex): a unit inside a building, on a
            # roof, in a basement (buildings step B4: line of sight from it);
            # without one the unit reads its hex's (``unit_elevation``: the roof)
            unit.place(unit.x, unit.y, e)
        # two things reconstruct.set_firing_state leaves out: the sim's own
        # movement type of a unit that skidded (firing.compute_to_hit: +3 as
        # attacker, +2 as target), and the pilot's consciousness at the volley
        if ent.get("moved") == "MOVE_SKID":
            unit.movement_type = "skid"
        if "crew_unconscious" in ent:
            unit.unconscious = bool(ent["crew_unconscious"])
        # the stand-up attempts of the round (1 heat each, MovePathHandler.java:
        # 3133), counted from Java's get-up rolls (``standup_attempts``), not
        # from its heat: FireControl.calcHeatTolerance reads heatBuildup
        # (heat.movement_heat; T-703), and compare_plan compares the sim's
        # movement heat with the report's value
        unit.standup_attempts = su
        # the usable rounds per bin at the volley (megamek rl-firectl-dump), as
        # fire_plan.validate_fire_plan_trace takes them: the observation before
        # the volley can hold a bin whose location is lost since (doomed then,
        # destroyed at the volley: its rounds are gone, the weapon it feeds is
        # crippled in FireControl.getMaxDamageAtRange; T-703)
        shots = ent.get("ammo_shots")
        if shots is not None:
            if len(shots) != len(unit.ammo_remaining):
                raise ValueError(f"round {fr.get('round')} entity {ent.get('entity_id')}: "
                                 f"{len(shots)} Java bins, {len(unit.ammo_remaining)} sim bins")
            unit.ammo_remaining[:] = list(shots)
    return me, en


def sim_can_fire(unit) -> bool:
    """The sim's unit-level fire gate (``firing.best_firing_plan`` /
    ``declare_fire``): shut down, pilot out, both sensor slots hit, sprinted."""
    return not (unit.destroyed or unit.shutdown or not unit.crew_active
                or unit.sensor_hits >= 2 or unit.movement_type == "sprint")


def _java_reason(desc: str) -> str:
    """Java's impossible-shot description as a class label."""
    import re
    d = desc.strip()
    d = re.sub(r"[-+]?\d+", "N", d)
    return d[:80]


def compare_fire(pre_units: list[dict], fr: dict, board: Board, los_table: LosTable, standup,
                 to_hit_fn=None, los_fn=None, elev=None) -> dict:
    """One firing report against the sim, weapon by weapon.

    Java's entry per weapon is the best shot over the torso twists and arm
    flips the unit can make (``RLBotClient`` weapon telemetry): ``can_fire``
    false (destroyed / jammed / out of ammunition), ``impossible`` with the
    reason in ``to_hit_desc``, or a to-hit number with its description.
    Directions: ``sim_only`` = the sim fires a weapon Java rules out;
    ``java_only`` = Java gives a number, the sim rules the weapon out;
    ``los`` = "LOS blocked" on one side only; ``to_hit`` / ``cover`` = values
    differ where both fire."""
    units = fire_units(pre_units, fr, standup, elev)
    if units is None:
        return {"skip": "unit missing or not in the sim"}
    me, en = units
    to_hit = to_hit_fn or firing.compute_to_hit
    sim_los, _, sim_cover = (los_fn or firing.unit_fire_los)(me, en, board, los_table)
    java = [w for w in fr.get("rl_weapons", []) if w["weapon_name"] != "Anti-Missile System"]
    order = me.template.weapon_fire_order
    if len(java) != len(order):
        return {"skip": "weapon list length differs"}
    gate = sim_can_fire(me)
    out = {"n_weapons": 0, "n_to_hit": 0, "n_java_out": 0, "n_no_los": 0, "java_cover": 0,
           "sim_only": [], "java_only": [], "los": [], "to_hit": [], "cover": [],
           "sim_los": bool(sim_los)}
    for jw, wi in zip(java, order):
        w = me.template.weapons[wi]
        out["n_weapons"] += 1
        can = bool(jw.get("can_fire"))
        desc = jw.get("to_hit_desc", "") if can else "cannot fire"
        tn = to_hit(me, en, w, board, los_table)
        sim_fires = (gate and tn is not None and not me.weapon_destroyed[wi]
                     and not me.loc_destroyed[w.location] and not me.weapon_breached(wi)
                     and me.has_ammo_for(wi))
        if desc.startswith("LOS blocked"):
            out["n_no_los"] += 1
            if sim_los:
                out["los"].append((w.name, "sim has a line", desc[:60]))
            continue
        if not can or jw.get("impossible"):
            out["n_java_out"] += 1
            if sim_fires:
                out["sim_only"].append((w.name, _java_reason(desc), tn))
            if "breached" in jw and (jw["breached"] or (sim_fires and not can)):
                # hull breach (megamek rl-building-fields): Java's flag on the
                # mount at the volley, and whether the sim fires the weapon
                # (third field: the sim would fire it but for the breach of its mount)
                but_for = (gate and tn is not None and not me.weapon_destroyed[wi]
                           and not me.loc_destroyed[w.location] and me.has_ammo_for(wi))
                out.setdefault("breach", []).append((w.name, bool(jw["breached"]), bool(but_for)))
            continue
        # Java gives a number
        if not sim_los:
            out["los"].append((w.name, "sim has no line", desc[:60]))
            continue
        if not sim_fires:
            out["java_only"].append((w.name, jw["to_hit_value"], desc[:100]))
            continue
        out["n_to_hit"] += 1
        # the line's cover; the water's own +1 "(water)" (the depth-1 water the
        # target stands in when the line gives none, ComputeTerrainMods.java:
        # 256-295; the merged Java's, T-210) is compared on its own
        java_water = _WATER_COVER in desc
        java_cover = "target has partial cover" in desc.replace(_WATER_COVER, "")
        out["java_cover"] += java_cover or java_water
        if tn != jw["to_hit_value"]:
            out["to_hit"].append((w.name, tn, jw["to_hit_value"], desc))
        if java_cover != bool(sim_cover):
            out["cover"].append((w.name, bool(sim_cover), java_cover, desc))
        sim_water = not sim_cover and firing.water_cover_plus(me, en, w, board)
        if java_water != sim_water:
            out["cover"].append((w.name + " (water)", sim_water, java_water, desc))
    return out


_WATER_COVER = "target has partial cover (water)"


def compare_plan(pre_units: list[dict], fr: dict, board: Board, los_table: LosTable, standup,
                 elev=None) -> dict:
    """``firing.best_firing_plan`` against Java's ``fire_plan`` (target,
    twist, arm flip, weapon set; then the firing order), plus the fire-control
    inputs the report carries (heat capacity, can twist / flip, the heat
    built up in the movement phase)."""
    jp = java_plan(fr)
    if jp is None:
        return {"skip": "no fire plan in the report"}
    units = fire_units(pre_units, fr, standup, elev)
    if units is None:
        return {"skip": "unit missing or not in the sim"}
    me, en = units
    out = {"plan": None, "order": None, "inputs": []}
    for key, jv, sv in (("heat_capacity", fr["rl_entity"].get("heat_capacity"), me.heat_capacity),
                        ("can_flip_arms", fr["rl_entity"].get("can_flip_arms"), firing.can_flip_arms(me)),
                        ("can_twist", fr["rl_entity"].get("can_twist"), firing.max_torso_twist(me) > 0),
                        ("heat_buildup", fr["rl_entity"].get("heat_buildup"), heat.movement_heat(me))):
        if jv is not None and jv != sv:
            out["inputs"].append((key, sv, jv))
            if key == "heat_capacity" and "heat_sinks_breached" in fr["rl_entity"]:
                # hull breach: the sim's capacity without the sinks Java shows
                # as breached at the volley
                nb = fr["rl_entity"]["heat_sinks_breached"]
                # (the rebuilt unit already leaves out the breached sinks it knows of)
                out["breach"] = (nb, sv - (nb - me.heat_sinks_breached) * me.template.heat_sink_capacity, jv)
    sp, sorder = sim_plan(me, en, board, los_table)
    if sp != jp[0]:
        out["plan"] = (sp, jp[0])
    elif sorder != jp[1]:
        out["order"] = (sorder, jp[1])
    return out


# ---------------------------------------------------------------------------
# Every comparator on every state of a game
# ---------------------------------------------------------------------------

def _fire_tags(pre_units: list[dict], ent: dict, board: Board, elev=None, collapsed=()) -> tuple[str, ...]:
    pu = next((u for u in pre_units if u.get("owner") == ent["owner"]), None) or {}
    u = dict(pu, x=ent["x"], y=ent["y"], prone=ent.get("prone", False),
             shutdown=ent.get("shutdown", False), crew_unconscious=ent.get("crew_unconscious", False),
             heat=ent.get("heat", 0))
    u.pop("elevation", None)        # the pre-volley observation's, not the firing hex's
    if elev is not None:
        u["elevation"] = elev
    return unit_tags(u, board, collapsed)


def fire_elevations(fr: dict, *unit_lists) -> list:
    """Java's elevation of the attacker and the target at the volley: the
    firing report carries none, so it is read from the first of *unit_lists*
    (the observation holding the report, then the one before the volley) that
    shows the unit on the report's hex; None when neither does."""
    out = []
    for ent in (fr["rl_entity"], fr["opp_entity"]):
        e = None
        if "elevation" in ent:      # megamek rl-building-fields: the report's own
            out.append(ent["elevation"])
            continue
        for units in unit_lists:
            u = next((u for u in units or [] if u.get("owner") == ent["owner"]), None)
            if u is not None and (u["x"], u["y"]) == (ent["x"], ent["y"]) and "elevation" in u:
                e = u["elevation"]
                break
        out.append(e)
    return out


def move_record(o: dict, board: Board, i: int = -1) -> dict:
    ju = active_unit(o)
    return {"kind": "move", "i": i, "round": o.get("round"),
            "unit": unit_name(ju) if ju else None,
            "tags": unit_tags(ju, board, collapsed_hexes(o, board)) if ju else (),
            "res": compare_moves(o, board)}


def fire_record(pre: list[dict], fr: dict, board: Board, los: LosTable, standup, wet=(), i: int = -1,
                kinds=("fire", "plan"), elev=(None, None), collapsed=()) -> dict:
    a, t = fr["rl_entity"], fr["opp_entity"]
    rec = {"kind": "fire", "i": i, "round": fr.get("round"),
           "unit": next((unit_name(u) for u in pre if u.get("owner") == a["owner"]), None),
           "tags": _fire_tags(pre, a, board, elev[0], collapsed),
           "ttags": _fire_tags(pre, t, board, elev[1], collapsed),
           "dist": board.hex_distance(a["x"], a["y"], t["x"], t["y"]),
           # the line runs along hex boundaries (bearing an odd multiple of 30 degrees)
           "divided": _degree(a["x"], a["y"], t["x"], t["y"]) % 60 == 30,
           "wet": tuple(wet)}
    if "fire" in kinds:
        rec["res"] = compare_fire(pre, fr, board, los, standup, elev=list(elev))
    if "plan" in kinds:
        rec["plan"] = compare_plan(pre, fr, board, los, standup, elev=list(elev))
    return rec


def water_history(game: dict, board: Board) -> list[dict]:
    """Per observation, {owner: water history so far}: "submerged" = was prone
    in water or in depth 2+ (every location under water: Java's hull-breach
    rule can have fired), "waded" = stood in depth 1.  A unit on a bridge
    deck is not in the water."""
    wet_at: list[dict] = []
    wet: dict[int, set] = {}
    for o in game["obs"]:
        for u in o.get("units", []):
            if not board.in_bounds(u["x"], u["y"]):
                continue
            if board.has_bridge(u["x"], u["y"]) and u.get("elevation", 0) >= 0:
                continue
            d = board.water_depth(u["x"], u["y"])
            if d:
                wet.setdefault(u["owner"], set()).add(
                    "submerged" if (u.get("prone") or d >= 2) else "waded")
        wet_at.append({k: tuple(sorted(v)) for k, v in wet.items()})
    return wet_at


def compare_game(game: dict, kinds=("move", "unit", "fire", "plan")) -> list[dict]:
    """One record per state: ``kind`` (move / unit / fire), where it is
    (``i`` = observation index), the state class and the comparator result."""
    name = game["meta"]["board"]
    board = board_for(name)
    out = []
    wet_at = water_history(game, board)
    if "move" in kinds or "unit" in kinds:
        for i, o in enumerate(game["obs"]):
            if o.get("terminated") or o.get("truncated") or not o.get("units"):
                continue
            if "unit" in kinds:
                out.append({"kind": "unit", "i": i, "round": o.get("round"),
                            "res": compare_units(o, wet_at[i])})
            if "move" in kinds and o.get("moves"):
                out.append(move_record(o, board, i))
    if "fire" in kinds or "plan" in kinds:
        los = los_for(name)
        for i, pre, fr in fire_states(game):
            out.append(fire_record(pre, fr, board, los, fire_standups(game, fr),
                                   wet_at[i].get(fr["rl_entity"]["owner"], ()),
                                   i, kinds, fire_elevations(fr, game["obs"][i].get("units"), pre),
                                   collapsed_hexes(game["obs"][i], board)))
    return out


# ---------------------------------------------------------------------------
# Residual classes
# ---------------------------------------------------------------------------
# A difference is put in a class by what Java's record and the board say
# about it (state class, Java's pre-filter verdict, the terrain at the end
# and along the path), never by a guess at the cause; the causes, checked or
# not, are in docs/experiments/2026-11-29-java-state-corpus.md.

_SPECIAL = ("pilot-out", "shutdown", "gyro2", "on-rubble", "on-roof", "in-building", "in-building-upper",
            "in-basement", "under-bridge", "on-deck")
_DRY = {"open", "pavement", "woods", "rough"}


def _state_special(tags: tuple) -> str:
    for t in _SPECIAL:
        if t in tags:
            return t
    return ""


def _mode(v: tuple, mp: tuple) -> str:
    return "jump" if v[3] else ("walk" if v[4] <= mp[0] else "run")


def _where(board: Board, v: tuple, path) -> str:
    """Terrain class of a move: the special terrain at its end or on its path."""
    seen = {terrain_tag(board, *h) for h in path} | {terrain_tag(board, v[0], v[1])}
    for t in ("bridge", "building", "water2+", "water1"):
        if t in seen:
            return t
    return "dry"


def move_classes(rec: dict, board: Board) -> Counter:
    """Residual classes of one move-state record: Counter of
    (direction, level, class) -> count.

    level: ``mask`` = a (hex, facing) only one side offers; ``mode`` = the
    (hex, facing) is on both sides, the jump / ground mode on one;
    ``variant`` = the end state is on both sides with other (MP, hexes
    moved); ``prob`` / ``path`` = a shared variant's value."""
    res, tags = rec["res"], rec["tags"]
    out: Counter = Counter()
    if "skip" in res:
        return out
    special = _state_special(tags)
    start_terrain = tags[1]
    posture = tags[0]
    so_xyf, jo_xyf = set(res["sim_only_xyf"]), set(res["java_only_xyf"])
    so_end, jo_end = set(res["sim_only_end"]), set(res["java_only_end"])
    cause = res.get("cause", {})
    for v, lab, path in res["sim_only"]:
        level = "mask" if v[:3] in so_xyf else ("mode" if v[:4] in so_end else "variant")
        tag = f" [{cause[('S', v)]}]" if ("S", v) in cause else ""
        if special == "on-roof" and v[3]:
            cls = "state on-roof, jump" + tag  # jumps off a roof: their own mechanism
        elif special:
            cls = f"state {special}"
        elif level == "variant":
            cls = "other (MP, hexes) at a shared end state"
        else:
            where = _where(board, v, path)
            start = start_terrain if start_terrain not in _DRY else "dry"
            verdict = lab.replace("variant ", "").replace("end state ", "")
            cls = f"{posture} on {start}, {_mode(v, res['mp'])} via/to {where}; Java: {verdict}" + tag
        out[("sim-only", level, cls)] += 1
    for v, path in res["java_only"]:
        level = "mask" if v[:3] in jo_xyf else ("mode" if v[:4] in jo_end else "variant")
        if special == "on-roof" and v[3]:
            cls = "state on-roof, jump"
        elif special:
            cls = f"state {special}"
        elif posture == "prone" and v[3]:
            cls = "prone unit jumps (GET_UP + jump)"
        elif level == "variant":
            cls = "other (MP, hexes) at a shared end state"
        else:
            where = _where(board, v, path)
            start = start_terrain if start_terrain not in _DRY else "dry"
            cls = f"{posture} on {start}, {_mode(v, res['mp'])} via/to {where}"
            if ("J", v) in cause:
                cls += f" [{cause[('J', v)]}]"
        out[("java-only", level, cls)] += 1
    paved = any(map(any, board._paved))
    for v, sg, jg in list(res["prob_diff"]) + list(res["path_diff"]):
        sp, jp = sorted({g[0] for g in sg}), sorted({g[0] for g in jg})
        same_path = {g[1] for g in sg} == {g[1] for g in jg}
        if sp == jp:
            out[("value", "path", "another path, same success probability")] += 1
            continue
        kind = "same path" if same_path else "another path"
        direction = "sim higher" if min(sp) > min(jp) else ("sim lower" if min(sp) < min(jp) else "sets differ")
        st = f"state {special}" if special else ("paved board" if paved else "unpaved board")
        out[("value", "prob", f"{kind}, success probability {direction} ({posture} start, {st})")] += 1
    for _ in res["back_diff"]:
        out[("value", "path", "same hexes, other backward steps")] += 1
    return out


def fire_classes(rec: dict) -> Counter:
    """Residual classes of one fire-state record: (direction, level, class)."""
    out: Counter = Counter()
    res = rec.get("res") or {}
    if "skip" not in res and res:
        a, t = " ".join(rec["tags"][:2]), " ".join(rec["ttags"][:2])
        asp, tsp = _state_special(rec["tags"]), _state_special(rec["ttags"])
        if not asp and rec["tags"][1] == "building":
            asp = "level unknown"
        if not tsp and rec["ttags"][1] == "building":
            tsp = "level unknown"
        where = (f"A {a}{' ' + asp if asp else ''} -> T {t}{' ' + tsp if tsp else ''}"
                 + (" (divided line)" if rec.get("divided") else ""))
        for _w, reason, _tn in res["sim_only"]:
            wet = ",".join(rec.get("wet", ())) or "never in water"
            if reason == "cannot fire":
                out[("sim-only", "fireability", f"Java can_fire false, cause not in the record (attacker {wet})")] += 1
            else:
                out[("sim-only", "fireability", f"Java: {reason}")] += 1
        for _w, _tn, _desc in res["java_only"]:
            out[("java-only", "fireability", where)] += 1
        for _w, side, _desc in res["los"]:
            out[("sim-only" if side == "sim has a line" else "java-only", "los", where)] += 1
        for _w, s, j, desc in res["to_hit"]:
            out[("value", "to-hit", f"sim {s - j:+d}: {where}")] += 1
        for _w, s, j, desc in res["cover"]:
            out[("value", "cover", f"sim {s} java {j}: {where}")] += 1
    plan = rec.get("plan") or {}
    if "skip" not in plan and plan:
        for key, s, j in plan["inputs"]:
            out[("value", "fire-control input", f"{key}: sim {'higher' if s > j else 'lower'} "
                 f"(attacker {','.join(rec.get('wet', ())) or 'never in water'})")] += 1
        if plan["plan"]:
            # what else differs in the same state (a plan follows its inputs)
            also = sorted({k[1] for k in out if k[1] in ("fireability", "los", "to-hit", "cover",
                                                         "fire-control input")})
            asp, tsp = _state_special(rec["tags"]), _state_special(rec["ttags"])
            ctx = (" with " + " + ".join(also) + " difference") if also else (
                f" and nothing else (A {' '.join(rec['tags'][:2])}{' ' + asp if asp else ''} -> "
                f"T {' '.join(rec['ttags'][:2])}{' ' + tsp if tsp else ''}; attacker "
                f"{','.join(rec.get('wet', ())) or 'never in water'})")
            out[("value", "fire plan", "plan differs" + ctx)] += 1
        elif plan["order"]:
            out[("value", "fire plan", "firing order differs")] += 1
    return out


def unit_classes(rec: dict) -> Counter:
    out: Counter = Counter()
    for _id, field, s, j, flags, wet in rec["res"]["diff"]:
        if field == "crippled":
            # a side torso lost this phase is doomed in Java: isLocationBad
            # false, Mek.isCrippled does not count it yet (U-doomed)
            cls = (f"crippled: sim {s} java {j}" + (" (doomed)" if "doomed" in flags else "")
                   + f" (unit {','.join(wet) or 'never in water'})")
        else:
            cls = (f"{field}: sim {'higher' if s > j else 'lower'}" + (f" ({flags.strip()})" if flags else "")
                   + f" (unit {','.join(wet) or 'never in water'})")
        out[("value", "unit", cls)] += 1
    return out


def classes(rec: dict, board: Board) -> Counter:
    if rec["kind"] == "move":
        return move_classes(rec, board)
    if rec["kind"] == "fire":
        return fire_classes(rec)
    return unit_classes(rec)


# ---------------------------------------------------------------------------
# Checked-in slice (tests/data/java_corpus_states.json.gz)
# ---------------------------------------------------------------------------

FIXTURE = REPO / "tests" / "data" / "java_corpus_states.json.gz"

_UNIT_KEYS = ("id", "owner", "chassis", "model", "x", "y", "facing", "elevation", "mp_walk", "mp_run",
              "mp_jump", "heat", "mp_used", "delta_distance", "prone", "shutdown", "destroyed",
              "crippled", "crew_unconscious", "armor", "weapons", "ammo", "crit_state", "jj_out",
              "jj_br")

BREACH_FIXTURE = REPO / "tests" / "data" / "java_corpus_breach_states.json.gz"
# move states whose comparison Java's building state changes (T-016;
# java_corpus.py slice-buildings, tests/test_java_corpus_buildings.py)
BUILDING_FIXTURE = REPO / "tests" / "data" / "java_corpus_building_states.json.gz"


def fixture_unit(u: dict) -> dict:
    out = {k: u[k] for k in _UNIT_KEYS if k in u}
    # exposure / breached: the hull-breach fields (megamek rl-building-fields)
    out["armor"] = [{k: a[k] for k in ("location", "armor", "rear_armor", "internal", "internal_max",
                                       "exposure", "breached")
                     if k in a} for a in u.get("armor", [])]
    out["ammo"] = [{k: a[k] for k in ("shots_remaining", "destroyed", "breached") if k in a}
                   for a in u.get("ammo", [])]
    return out


def fixture_pre(pre: dict | None, moves: dict) -> dict | None:
    """The pre-filter list cut to what labels a sim-only move: the entries
    that are not legal (Java's verdicts on what it enumerated and dropped)."""
    if not pre:
        return None
    keep = [k for k, s in enumerate(pre["s"]) if pre["verdicts"][s] != "legal"]
    out = {c: [pre[c][k] for k in keep] for c in ("x", "y", "f", "j", "mp", "hm", "s")}
    out["verdicts"] = pre["verdicts"]
    return out


def fixture_state(kind: str, game_rel: str, game: dict, i: int, wet=()) -> dict:
    """One state of a corpus game as the fixture stores it."""
    o = game["obs"][i]
    st = {"k": kind, "g": game_rel, "i": i, "board": game["meta"]["board"]}
    if kind == "move":
        st["active"] = o["active_entity_id"]
        st["units"] = [fixture_unit(u) for u in o["units"]]
        st["moves"] = {k: v for k, v in o["moves"].items() if k != "los"}
        st["pre"] = fixture_pre(o.get("pre"), o["moves"])
        if o.get("bld"):
            st["bld"] = o["bld"]        # Java's building state (board_with_buildings)
    elif kind == "fire":
        fr = o["fr"]
        pre = next(p for j, p, f in fire_states(game) if j == i)
        st["units"] = [fixture_unit(u) for u in pre]
        st["fr"] = fr
        st["wet"] = list(wet)
        st["elev"] = fire_elevations(fr, o.get("units"), pre)
        st["su"] = fire_standups(game, fr)     # stand-up attempts (fire_units)
    else:
        st["units"] = [fixture_unit(u) for u in o["units"]]
        st["wet"] = {str(k): list(v) for k, v in dict(wet).items()}
    return st


def state_record(st: dict) -> dict:
    """The comparator record of a fixture state (as ``compare_game`` builds
    them from a corpus game)."""
    board = board_for(st["board"])
    if st["k"] == "move":
        o = {"units": st["units"], "active_entity_id": st["active"], "moves": st["moves"],
             "pre": st.get("pre"), "bld": st.get("bld")}
        rec = move_record(o, board, st["i"])
    elif st["k"] == "fire":
        rec = fire_record(st["units"], st["fr"], board, los_for(st["board"]), st["su"], st.get("wet", ()),
                          st["i"], elev=st.get("elev", (None, None)))
    else:
        rec = {"kind": "unit", "i": st["i"],
               "res": compare_units({"units": st["units"]},
                                    {int(k): tuple(v) for k, v in st.get("wet", {}).items()})}
    rec["game"], rec["board"] = st["g"], st["board"]
    return rec


def load_fixture(path: Path = FIXTURE) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# What is pinned per fixture state (tests/data/java_corpus_expected.json)
# ---------------------------------------------------------------------------

def state_id(st: dict) -> str:
    return f"{st['k']}:{st['g']}:{st['i']}" + (
        f":{st['fr']['rl_entity']['owner']}" if st["k"] == "fire" else "")


def class_key(kind: str, key: tuple) -> str:
    return " | ".join((kind,) + key)


def summarize_state(st: dict) -> dict:
    """The comparator's counts (compared, skipped) and residual classes of a
    fixture state."""
    rec = state_record(st)
    res = rec.get("res") or {}
    out: dict = {}
    if "skip" in res:
        out["skip"] = res["skip"]
        return out
    if rec["kind"] == "move":
        out["n"] = [res["n_java"], res["n_sim"], res["n_shared"], res["n_java_xyf"], res["n_sim_xyf"]]
    elif rec["kind"] == "fire":
        out["n"] = [res["n_weapons"], res["n_to_hit"], res["n_java_out"], res["n_no_los"]]
        if "skip" in (rec.get("plan") or {}):
            out["plan_skip"] = rec["plan"]["skip"]
    else:
        out["n"] = [res["n"]]
    cl = classes(rec, board_for(st["board"]))
    if cl:
        out["residual"] = {class_key(rec["kind"], k): n for k, n in sorted(cl.items())}
    return out


def expected_totals(states: dict) -> dict:
    t: Counter = Counter()
    for sid, rec in states.items():
        kind = sid.split(":", 1)[0]
        t[kind + " states"] += 1
        if "n" not in rec:
            continue
        if kind == "move":
            for name, v in zip(("java variants", "sim variants", "shared variants", "java (hex, facing)",
                                "sim (hex, facing)"), rec["n"]):
                t["move " + name] += v
        elif kind == "fire":
            for name, v in zip(("weapons", "to-hit compared", "java rules out", "java no LOS"), rec["n"]):
                t["fire " + name] += v
        else:
            t["unit units"] += rec["n"][0]
    return dict(t)


# ---------------------------------------------------------------------------
# Mechanisms: every residual class belongs to exactly one (first match)
# ---------------------------------------------------------------------------
# (id, name, alternatives): a class key ("kind | direction | level | class")
# belongs to the first mechanism one of whose alternatives -- a tuple of
# substrings -- is contained in it whole.  Causes and their status are in the
# entry and in tests/test_java_corpus.py (PINNED).
MECHANISMS: list[tuple[str, str, tuple]] = [
    ("M-pilot-out", "pilot unconscious: Java lists moves for the auto-woken client copy",
     (("move |", "state pilot-out"),)),
    ("M-shutdown", "shut-down unit", (("move |", "state shutdown"),)),
    ("M-gyro2", "gyro destroyed, prone: the sim offers a turn lying down",
     (("move |", "state gyro2"),)),
    ("M-deck", "unit on a bridge deck: steps off the deck into water, the path a move carries "
               "(own mass in Java's collapse filter: ported 2026-11-29)",
     (("move |", "state on-deck"),)),
    ("M-roof-jump-alt", "jump off a roof: the sim starts it at the building group's highest roof, "
                        "Java at the entity's own elevation (MovePath.java:569-582; T-740)",
     (("move |", "state on-roof, jump [jump start at the group roof]"),)),
    ("M-roof-jump", "jumps off a roof that Java rules out or does not enumerate",
     (("move |", "state on-roof, jump"),)),
    ("M-roof", "unit on a roof: the path a move carries decides Java's collapse filter "
               "(own mass: ported 2026-11-29)",
     (("move |", "state on-roof"),)),
    ("M-rubble", "unit on a building hex that has collapsed to rubble in Java (records with building "
                 "state only; the rubble roll, T-009)",
     (("move |", "state on-rubble"), ("fire |", " on-rubble"))),
    ("M-inside", "unit inside a building or basement, on a record without Java's building state",
     (("move |", "state in-b"), ("fire |", " in-b"), ("fire |", "level unknown"))),
    ("F-roof", "fire to or from a roof", (("fire |", " on-roof"),)),
    ("M-under-bridge", "unit in the water under a bridge (the sim takes it to be on the deck)",
     (("move |", "state under-bridge"), ("fire |", "under-bridge"))),
    ("M-prone-jump", "prone unit with jump jets: Java offers getting up and jumping",
     (("move | java-only", "prone unit jumps"),)),
    ("M-variant", "another (MP, hexes moved) at an end state both sides offer",
     (("move |", "other (MP, hexes) at a shared end state"),)),
    ("M-jump-path", "jump: Java keeps one path per landing hex, the sim any geodesic",
     (("move | sim-only", " jump via/to"),)),
    ("M-bridge-entry", "bridge hex entered from a side without a bridge exit",
     (("move | sim-only", "via/to bridge"),)),
    ("M-building-rubble", "path through a hex that is rubble in Java: Java's success probability "
                          "has the rubble roll (Entity.java:9563-9592; T-009)",
     (("move |", "via/to building", "[rubble roll]"),)),
    ("M-building-floor", "unit on the street: Java's floor rule for a building hex "
                         "(MoveStep.java:3932-3935, 3976-3991, 4120-4135; T-008)",
     (("move |", "via/to building", "[floor rule]"),)),
    ("M-building-weak", "Java's search keeps a path through a weak building that its collapse "
                        "filter drops; the sim's search goes around (RLBotClient.java:1776, 1862-1869; T-234)",
     (("move |", "via/to building", "[weak building in Java's search]"),)),
    ("M-building", "building hexes entered from outside (Downtown), cause unchecked",
     (("move |", "via/to building"),)),
    ("M-enemy-hex", "jump onto the enemy's hex (enemy at the bottom of depth-2 water)",
     (("move | java-only", "jump via/to water2+"),)),
    ("M-superset", "end states Java's one path per node loses (run-prohibited, collapse, fall tolerance)",
     (("move | sim-only",),)),
    ("M-java-only", "Java-only, other", (("move | java-only",),)),
    ("M-prone-water-roll", "prone start: Java's success probability has no water-entry roll",
     (("move | value | prob", "same path", "prone start"),)),
    ("M-prob", "success probability of a shared variant (the path it carries)",
     (("move | value | prob",),)),
    ("M-path", "path of a shared variant, same success probability",
     (("move | value | path",),)),
    ("F-breach", "hull breach (suspected: Java rules a weapon / sink / unit out, cause not in the record)",
     (("fire | sim-only | fireability", "Java can_fire false", "submerged"),
      ("fire | value | fire-control input", "heat_capacity: sim higher", "submerged"),
      ("unit | value | unit", "crippled: sim False java True", "submerged"),
      ("unit | value | unit", "mp_jump: sim higher", "submerged"))),
    ("F-underwater", "underwater weapon rules (not ported)",
     (("fire | sim-only | fireability", "underwater"), ("fire | sim-only | fireability", "Underwater"))),
    ("F-prone-water-arc", "target prone in water: Java 'not in arc'",
     (("fire | sim-only | fireability", "Target not in arc"),)),
    ("F-divided", "line along hex boundaries (divided line): cover / modifier / line of sight",
     (("fire |", "(divided line)"),)),
    ("F-plan-follows", "fire plan differs where an input or fireability differs",
     (("fire | value | fire plan", "plan differs with"),)),
    ("F-plan", "fire plan differs, nothing else does",
     (("fire | value | fire plan",),)),
    ("F-other", "fire, other", (("fire |",),)),
    ("U-doomed", "MP / crippled flag with a location lost in the current phase (Java counts it "
     "after the phase)",
     (("unit |", "(doomed"),)),
    ("U-crippled-upstream", "old-Java record: an engine hit with a destroyed gyro is crippling "
     "upstream (Mek.java:6975, T-301 ported; re-collect with T-208)",
     # the breach slice's two Jenner states; java_corpus_expected.json's one
     # "never in water" case predates the port and stays U-other
     (("unit | value | unit", "crippled: sim True java False (unit submerged)"),)),
    ("U-other", "unit MP / flag, other", (("unit |",),)),
]


def mechanism_of(key: str) -> str | None:
    for mid, _name, alts in MECHANISMS:
        if any(all(n in key for n in alt) for alt in alts):
            return mid
    return None
