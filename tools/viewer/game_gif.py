"""Animated game replays for the README: one sim game per panel, side by side, as a GIF.

A presentation view, not the debugging viewer (`game_viewer.py`): no legal-move overlays or
transcript. Each panel shows the board, both units as facing darts with a fading trail, every
volley as a yellow tracer running from the shooter to its target (a burst on the target =
at least one weapon hit, a thin tracer and no burst = all missed) with the round's damage as a
number, a hit-point bar per side, the range, the cover each side has (single-game panels) and the result as a banner. Panels run round for round in
step; a game that has ended holds its banner until the longest one finishes.

    # Seeds on which each stage's game looks like the stage (outcome, rounds per seed)
    poetry run python tools/viewer/game_gif.py scan --config CFG --seeds 1-30 \
        --checkpoint random --checkpoint runs/<run>/checkpoints/step_97280.pt

    # Play the panels and render
    poetry run python tools/viewer/game_gif.py render --config CFG --seeds 1-6 --out docs/img/x.gif \
        --panel "Untrained|random moves|random" \
        --panel "3M steps|wins 80 %|runs/<run>/checkpoints/latest.pt"

`--checkpoint random` / a panel source of `random` plays uniformly random legal moves; a
checkpoint plays greedily. Games are seeded as `game_viewer.py --seed` and `eval.py` seed them.
With several seeds every panel plays them one after another, each game starting on the same
frame in all panels, with a running won / lost / drew count. A panel may carry its own seeds as
a fourth field. `--theme dark` renders for a dark page.
"""
import argparse
import contextlib
import io
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visualize_hex_map import facing_angle, hex_to_pixel, hex_vertices  # noqa: E402

# ---------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------

# Side colors: categorical slots 1 and 2 (blue / orange), a pair that stays apart under
# color-vision deficiency and against the green / tan board. Per theme.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", track="#e4e4e4",
                  agent="#257de0", opp="#f47230", ring="#ffffff", banner="#191919",
                  banner_ink="#ffffff", good="#1a7f37"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", track="#30363d",
                 agent="#338ced", opp="#e76624", ring="#ffffff", banner="#efefef",
                 banner_ink="#191919", good="#3fb950"),
}

# Ground by elevation level (one hue, darker = higher); woods are drawn on top.
GROUND = ["#efe9d3", "#e0d4ad", "#cfbd8a", "#bba36b", "#a68b52"]
GROUND_LOW = "#f6f2e4"
TERRAIN = {
    "Heavy Woods": "#4c8a52",
    "Light Woods": "#a5cb92",
    "Water": "#8fbfe0",
    "Rough": "#c8b79b",
    "Building": "#8f8f8f",
    "Rubble": "#b3a999",
    "Pavement": "#d2d2d2",
    "Road": "#d2d2d2",
}
HEX_EDGE = "#00000022"   # hairline between hexes
FIRE = "#ffe14a"         # weapon fire: tracers and hit bursts, neither side's color

MOVE_FRAMES = 3      # frames a unit takes to slide to its destination
FIRE_FRAMES = 3      # frames the volleys stay up
FRAMES_PER_ROUND = 2 * MOVE_FRAMES + FIRE_FRAMES
GAME_HOLD = 10       # frames a finished game holds its banner before the next one starts
HOLD_FRAMES = 24     # extra frames on the last game before the loop restarts
TRAIL = 3            # past moves kept as a trail
DART = 1.3           # unit marker size in hex radii


def _shade(color, factor):
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(int(max(0, min(255, c * factor))) for c in (r, g, b)))


def hex_color(terrain, elevation):
    for key, col in TERRAIN.items():
        if key in terrain:
            return _shade(col, 1.0 - 0.07 * max(0, elevation))
    if elevation < 0:
        return GROUND_LOW
    return GROUND[min(elevation, len(GROUND) - 1)]


# ---------------------------------------------------------------------------
# Playing a game -> a compact record
# ---------------------------------------------------------------------------

def _stand_in(state):
    """A unit snapshot (``to_obs_dict``) as the object ``firing.unit_los`` reads: hex and
    prone. Its elevation is the hex's (``elevation.unit_elevation`` without a stored value),
    which is where every sim unit stands (scope step B1)."""
    from types import SimpleNamespace
    return SimpleNamespace(x=state["x"], y=state["y"], prone=bool(state.get("prone")))


def _cover(board, los_table, agent, opp):
    """What the terrain adds to the to-hit number of a shot at each side, [at the agent, at the
    opponent], with the units as they stand when the round's weapons fire (`agent` / `opp`:
    their post-movement snapshots): woods on the line of fire and in the target's hex (light
    +1, heavy +2 each) plus 1 for the partial cover the line gives. The firing phase's own
    reading (`firing.unit_los`: the line between the units' current heights, so a prone unit,
    one in water or on a bridge deck is seen as it lies). An entry is None when that shot has
    no line of sight, the whole value None when neither has."""
    from megamek_gym.sim import firing
    a, o = _stand_in(agent), _stand_in(opp)
    out = []
    for src, dst in ((o, a), (a, o)):
        has_los, mod, line_cover = firing.unit_los(src, dst, board, los_table)
        out.append(mod + int(line_cover) if has_los else None)
    return None if out == [None, None] else out


def _hp(unit_state):
    cur = tot = 0
    for loc in unit_state["armor"]:
        cur += loc["armor"] + loc["internal"] + loc.get("rear_armor", 0)
        tot += loc["armor_max"] + loc["internal_max"] + loc.get("rear_armor_max", 0)
    return cur / tot if tot else 0.0


def _fire(rec):
    if not rec:
        return {"fired": False, "hit": False, "damage": 0}
    shots = rec.get("hits") or []
    return {"fired": bool(shots), "hit": any(s.get("hit") for s in shots),
            "damage": int(rec.get("total_damage", 0))}


def record_from_game(game, outcome):
    """Compact, JSON-able replay of a finished 1v1 sim game (from its round_log)."""
    from megamek_gym.reward import hex_bearing

    log = game.round_log
    rounds = []
    start = None
    for entry in log:
        moves = [entry["rl_movement"], (entry["opp_movements"] or [None])[0]]
        states = entry["unit_states"]
        if start is None:
            pos = [tuple(m["from_pos"]) if m else (s["x"], s["y"]) for m, s in zip(moves, states)]
            at = list(pos)
            start = [
                {"x": pos[i][0], "y": pos[i][1],
                 "facing": round(hex_bearing(*pos[i], *pos[1 - i]) / 60) % 6}
                for i in range(2)
            ]
        at = [tuple(m["to_pos"]) if m else a for m, a in zip(moves, at)]
        # the units as they stand when the weapons fire (no snapshot: the game ended in the
        # movement phase, nothing fires; the end-of-round states stand in)
        fire_at = (entry.get("phase_snapshots") or {}).get("post_movement") or states
        rounds.append({
            "round": entry["round"],
            "cover": _cover(game.board, game.los_table, fire_at[0], fire_at[1]),
            "rl_first": bool(entry["rl_moves_first"]),
            "moves": [
                None if m is None else
                {"to": list(m["to_pos"]), "facing": m["facing"], "fell": bool(m.get("fell"))}
                for m in moves
            ],
            "fire": [_fire(entry["rl_firing"]), _fire((entry["opp_firings"] or [None])[0])],
            "hp": [_hp(s) for s in states],
            "destroyed": [bool(s.get("destroyed") or s.get("crew_dead")) for s in states],
            "prone": [bool(s.get("prone")) for s in states],
        })
    return {
        "outcome": outcome,
        "width": game.board.width,
        "height": game.board.height,
        "hexes": [[h["x"], h["y"], h.get("elevation", 0), h.get("terrain", "")]
                  for h in game.board_hexes],
        "names": [game.rl_unit.template.chassis, game.opp_units[0].template.chassis],
        "start": start or [],
        "rounds": rounds,
    }


class Player:
    """Plays seeded sim games for one source: a checkpoint (greedy) or `random`."""

    def __init__(self, source, config_path=None):
        from megamek_gym.agent import load_config_from_checkpoint, load_spatial_agent
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.env import MegaMekSimEnv

        self.source = source
        self.agent = self.device = None
        if source == "random":
            if not config_path:
                raise SystemExit("a `random` panel needs --config")
            cfg = MegaMekConfig.load(config_path)
        else:
            cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(source))
        cfg.backend = "sim"
        self.env = MegaMekSimEnv(config=cfg)
        if source != "random":
            self.agent, _, self.device = load_spatial_agent(
                source, board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)

    def play(self, seed):
        from game_viewer import play_game

        random.seed(seed)
        np.random.seed(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, outcome, _ = play_game(self.env, self.agent, self.device, True, 200,
                                         hierarchical=True, seed=seed)
        return record_from_game(self.env.unwrapped._game, outcome)


# ---------------------------------------------------------------------------
# Timeline: record -> per-frame state
# ---------------------------------------------------------------------------

def _lerp_angle(a, b, t):
    d = (b - a + 180) % 360 - 180
    return a + d * t


def frame_state(rec, frame):
    """State of one game at a global frame index (holds the last frame after the end)."""
    rounds = rec["rounds"]
    n_frames = len(rounds) * FRAMES_PER_ROUND
    done = frame >= n_frames
    if done:
        frame = n_frames - 1
    ri, f = divmod(frame, FRAMES_PER_ROUND)
    rnd = rounds[ri]
    prev = rounds[ri - 1] if ri else None

    # Positions / facings at the start of the round, and the trail behind each unit
    units = []
    for i in range(2):
        path = [(rec["start"][i]["x"], rec["start"][i]["y"])]
        facing = rec["start"][i]["facing"]
        for r in rounds[:ri]:
            if r["moves"][i]:
                path.append(tuple(r["moves"][i]["to"]))
                facing = r["moves"][i]["facing"]
        units.append({"path": path, "pos": hex_to_pixel(*path[-1]),
                      "angle": facing_angle(facing),
                      "hp": prev["hp"][i] if prev else 1.0,
                      "destroyed": prev["destroyed"][i] if prev else False,
                      "prone": prev["prone"][i] if prev else False})

    order = [0, 1] if rnd["rl_first"] else [1, 0]
    for slot, i in enumerate(order):
        mv = rnd["moves"][i]
        if not mv:
            continue
        t = (f - slot * MOVE_FRAMES + 1) / MOVE_FRAMES
        if t <= 0:
            continue
        t = min(1.0, t)
        u = units[i]
        x0, y0 = u["pos"]
        x1, y1 = hex_to_pixel(*mv["to"])
        ease = t * t * (3 - 2 * t)
        u["pos"] = (x0 + (x1 - x0) * ease, y0 + (y1 - y0) * ease)
        u["angle"] = _lerp_angle(u["angle"], facing_angle(mv["facing"]), ease)
        u["path"] = u["path"] + [u["pos"] if t < 1 else tuple(mv["to"])]
        u["moving"] = t < 1
        if t >= 1 and mv["fell"]:
            u["prone"] = True

    firing = f >= 2 * MOVE_FRAMES
    shown = rnd if firing else prev          # cover is read where the units stand to fire
    cover = shown.get("cover", "?") if shown else "?"
    beams = []
    if firing:
        for i in range(2):
            fr = rnd["fire"][i]
            if fr["fired"]:
                beams.append({"side": i, "hit": fr["hit"], "damage": fr["damage"]})
            units[i]["hp"] = rnd["hp"][i]
            units[i]["prone"] = rnd["prone"][i]
            units[i]["destroyed"] = rnd["destroyed"][i]
            # Damage shown on a unit: everything it lost this round (weapons, kicks, falls)
            before = prev["hp"][i] if prev else 1.0
            units[i]["lost"] = before - rnd["hp"][i]
    for u in units:
        if u["destroyed"]:
            u["hp"] = 0.0
    # Hexes between the units (a unit still sliding counts from the hex it left)
    from megamek_gym.reward import hex_distance
    hexes = [next(p for p in reversed(u["path"]) if isinstance(p[0], int)) for u in units]
    return {"round": rnd["round"], "units": units, "beams": beams, "done": done,
            "range": hex_distance(*hexes[0], *hexes[1]),
            "cover": cover,
            "fire_t": (f - 2 * MOVE_FRAMES) / max(1, FIRE_FRAMES - 1) if firing else None}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _dart(cx, cy, angle_deg, size):
    """A pointed marker whose tip shows the facing."""
    pts = [(0, 1.0), (140, 0.82), (180, 0.38), (220, 0.82)]
    a0 = math.radians(angle_deg)
    return [(cx + size * r * math.cos(a0 + math.radians(a)),
             cy + size * r * math.sin(a0 + math.radians(a))) for a, r in pts]


OUTCOME_TEXT = {"WIN": "AGENT WINS", "LOSS": "AGENT DESTROYED", "DRAW": "DRAW"}


def _burst(cx, cy, r, points=8):
    """Star polygon around (cx, cy): the hit marker under a unit."""
    out = []
    for k in range(2 * points):
        rr = r if k % 2 == 0 else 0.55 * r
        ang = math.pi * k / points + math.pi / 16
        out.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return out


class Panel:
    def __init__(self, fig, head_ax, map_ax, recs, label, sublabel, theme):
        self.recs, self.th = recs, theme
        rec = recs[0]
        self.head, self.ax = head_ax, map_ax
        self.dynamic = []
        th = theme

        # --- board (drawn once) ---
        verts, colors = [], []
        for x, y, elev, terrain in rec["hexes"]:
            cx, cy = hex_to_pixel(x, y)
            verts.append(hex_vertices(cx, cy, 1.0))
            colors.append(hex_color(terrain, elev))
        map_ax.add_collection(PolyCollection(verts, facecolors=colors, edgecolors=HEX_EDGE,
                                             linewidths=0.6, zorder=1))
        bw, bh = rec["width"], rec["height"]
        xs = [hex_to_pixel(x, 0)[0] for x in (0, bw - 1)]
        ys = [hex_to_pixel(x, y)[1] for x in (0, 1) for y in (0, bh - 1)]
        map_ax.set_xlim(min(xs) - 1.15, max(xs) + 1.15)
        map_ax.set_ylim(min(ys) - 1.05, max(ys) + 1.05)
        map_ax.set_aspect("equal")
        map_ax.axis("off")

        # --- header (labels drawn once, bars per frame) ---
        head_ax.set_xlim(0, 1)
        head_ax.set_ylim(0, 1)
        head_ax.axis("off")
        head_ax.text(0, 0.99, label, fontsize=11.5, fontweight="bold", color=th["ink"],
                     va="top", ha="left")
        if sublabel:
            head_ax.text(0, 0.76, sublabel, fontsize=8.5, color=th["ink2"], va="top", ha="left")
        for row, (name, key) in enumerate((("Agent", "agent"), ("Princess", "opp"))):
            y = self.BAR_Y - self.BAR_DY * row
            head_ax.add_patch(Rectangle((0, y - 0.065), 0.05, 0.13, facecolor=th[key],
                                        edgecolor="none"))
            head_ax.text(0.075, y, name, fontsize=8, color=th["ink"], va="center", ha="left")
            head_ax.add_patch(Rectangle((0.36, y - 0.065), 0.47, 0.13, facecolor=th["track"],
                                        edgecolor="none"))

    BAR_Y, BAR_DY, TALLY_Y = 0.47, 0.19, 0.07

    def _add(self, artist):
        self.dynamic.append(artist)
        return artist

    def draw(self, game, frame):
        """Draw frame `frame` of game number `game` of this panel's series."""
        for a in self.dynamic:
            a.remove()
        self.dynamic = []
        th, ax, head = self.th, self.ax, self.head
        self.rec = self.recs[game]
        st = frame_state(self.rec, frame)
        side_color = [th["agent"], th["opp"]]
        stroke = [pe.withStroke(linewidth=2.2, foreground="#ffffff")]

        # header: round counter and hit-point bars
        where = f"Round {st['round']}"
        if len(self.recs) > 1:
            where = f"Game {game + 1} of {len(self.recs)}"
        self._add(head.text(1.0, 0.97, where, fontsize=8.5, color=th["ink2"],
                            va="top", ha="right"))
        if len(self.recs) > 1:
            played = self.recs[:game + 1] if st["done"] else self.recs[:game]
            tally = "  \u00b7  ".join(
                f"{word} {sum(r['outcome'] == key for r in played)}"
                for word, key in (("Won", "WIN"), ("Lost", "LOSS"), ("Drew", "DRAW")))
            self._add(head.text(0, self.TALLY_Y, tally, fontsize=9, fontweight="bold",
                                color=th["ink"], va="center", ha="left"))
        alive = not any(u["destroyed"] for u in st["units"])
        if alive:
            self._add(head.text(1.0, 0.76, f"Range {st['range']}", fontsize=8.5,
                                color=th["ink2"], va="top", ha="right"))
        # cover row (single-game panels; a series has its tally there): the to-hit penalty the
        # terrain puts on shots at each side, the better-covered side in green
        if len(self.recs) == 1 and alive and st["cover"] != "?":
            self._add(head.text(0, self.TALLY_Y, "Cover", fontsize=8, color=th["ink"],
                                va="center", ha="left"))
            if st["cover"] is None:
                self._add(head.text(0.36, self.TALLY_Y, "no line of sight", fontsize=8,
                                    color=th["ink2"], va="center", ha="left"))
            else:
                for i, (x, name) in enumerate(((0.36, "Agent"), (0.66, "Princess"))):
                    c, other = st["cover"][i], st["cover"][1 - i]
                    ahead = c is not None and other is not None and c > other
                    self._add(head.text(x, self.TALLY_Y,
                                        f"{name} " + ("no LOS" if c is None else f"+{c}"),
                                        fontsize=8, fontweight="bold" if ahead else "normal",
                                        color=th["good"] if ahead else th["ink2"],
                                        va="center", ha="left"))
        for i, u in enumerate(st["units"]):
            y = self.BAR_Y - self.BAR_DY * i
            if u["hp"] > 0:
                self._add(head.add_patch(Rectangle((0.36, y - 0.065), 0.47 * u["hp"], 0.13,
                                                   facecolor=side_color[i], edgecolor="none")))
            if u["destroyed"]:
                self._add(head.text(0.375, y, "destroyed", fontsize=7.5, color=th["ink2"],
                                    va="center", ha="left"))
            self._add(head.text(1.0, y, f"{round(100 * u['hp'])}%", fontsize=8,
                                color=th["ink"], va="center", ha="right"))

        # trails
        for i, u in enumerate(st["units"]):
            pts = [p if isinstance(p[0], float) else hex_to_pixel(*p) for p in u["path"]]
            pts = pts[-(TRAIL + 1):]
            n = len(pts) - 1
            for k in range(n):
                alpha = 0.15 + 0.6 * (k + 1) / n
                self._add(ax.plot([pts[k][0], pts[k + 1][0]], [pts[k][1], pts[k + 1][1]],
                                  color=side_color[i], linewidth=2.0, alpha=alpha,
                                  solid_capstyle="round", zorder=5)[0])

        # volleys: a tracer running from the shooter to its target over the firing frames (hot
        # yellow core, cased in the shooter's color, so it cannot be read as a path line), a
        # faint sight line under it, and a burst on the target when at least one weapon hit
        ft = st["fire_t"] or 0.0
        for b in st["beams"]:
            src, dst = st["units"][b["side"]], st["units"][1 - b["side"]]
            (x0, y0), (x1, y1) = src["pos"], dst["pos"]
            d = math.hypot(x1 - x0, y1 - y0) or 1.0
            ox, oy = -(y1 - y0) / d * 0.3, (x1 - x0) / d * 0.3   # two volleys side by side
            x0, y0, x1, y1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
            col = side_color[b["side"]]
            self._add(ax.plot([x0, x1], [y0, y1], color=FIRE, linewidth=0.9, alpha=0.55,
                              linestyle=(0, (1, 2.2)), zorder=7)[0])
            a, z = 0.6 * ft, 0.6 * ft + 0.4                       # the tracer's stretch of the line
            xs, ys = [x0 + (x1 - x0) * a, x0 + (x1 - x0) * z], [y0 + (y1 - y0) * a, y0 + (y1 - y0) * z]
            wide = 1.0 if b["hit"] else 0.55
            self._add(ax.plot(xs, ys, color=col, linewidth=4.6 * wide, zorder=8,
                              solid_capstyle="round")[0])
            self._add(ax.plot(xs, ys, color=FIRE, linewidth=2.2 * wide, zorder=9,
                              solid_capstyle="round")[0])
            if b["hit"] and ft >= 0.5:
                bx, by = dst["pos"]
                self._add(ax.add_patch(Polygon(_burst(bx, by, 1.5), closed=True, facecolor=FIRE,
                                               edgecolor=col, linewidth=1.4, zorder=9,
                                               joinstyle="round")))

        # units
        for i, u in enumerate(st["units"]):
            cx, cy = u["pos"]
            if u["destroyed"]:
                self._add(ax.add_patch(Polygon(_dart(cx, cy, u["angle"], DART), closed=True,
                                               facecolor="#8a8a8a", edgecolor=th["ring"],
                                               linewidth=1.6, zorder=10, joinstyle="round")))
                s = 0.6
                for dx in (-1, 1):
                    self._add(ax.plot([cx - s, cx + s], [cy - s * dx, cy + s * dx],
                                      color="#191919", linewidth=2.4, zorder=12,
                                      solid_capstyle="round", path_effects=stroke)[0])
                continue
            self._add(ax.add_patch(Polygon(_dart(cx, cy, u["angle"], DART), closed=True,
                                           facecolor=side_color[i], edgecolor=th["ring"],
                                           linewidth=1.6, zorder=10, joinstyle="round",
                                           alpha=0.55 if u["prone"] else 1.0)))
            if u["prone"]:
                self._add(ax.text(cx, cy - 1.45, "down", fontsize=6.5, color="#191919",
                                  ha="center", va="top", zorder=13, path_effects=stroke))

        # damage numbers (the round's total loss of each unit, in hit points)
        if st["fire_t"] is not None:
            for i, u in enumerate(st["units"]):
                lost = u.get("lost", 0.0)
                if lost > 0.004:
                    cx, cy = u["pos"]
                    ox, oy = st["units"][1 - i]["pos"]
                    side = 1 if cx >= ox else -1          # away from the other unit
                    lo, hi = ax.get_xlim()
                    if not lo + 3.2 < cx + side * 3.2 < hi - 0.2:   # no room: other side
                        side = -side
                    # Close together: one label above its unit, the other below
                    near = math.hypot(cx - ox, cy - oy) < 4.5
                    dy = 0.6 if not near else (1.0 if (cy, i) > (oy, 1 - i) else -1.0)
                    rise = 0.5 * st["fire_t"] * (1 if dy > 0 else -1)
                    ylo, yhi = sorted(ax.get_ylim())
                    ty = min(max(cy + dy + rise, ylo + 0.9), yhi - 0.9)   # keep it on the board
                    self._add(ax.text(cx + side * 1.3, ty,
                                      f"−{max(1, round(100 * lost))}%", fontsize=9,
                                      fontweight="bold", color="#191919",
                                      ha="left" if side > 0 else "right", va="center", zorder=14, path_effects=stroke))

        # result
        if st["done"]:
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            # In the half of the board the units are not in
            mean_y = sum(u["pos"][1] for u in st["units"]) / 2
            mid = (y0 + y1) / 2
            cy = mid - (y1 - y0) * 0.22 if mean_y > mid else mid + (y1 - y0) * 0.22
            cx, w, h = (x0 + x1) / 2, (x1 - x0) * 0.84, 4.4
            self._add(ax.add_patch(FancyBboxPatch(
                (cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.7",
                facecolor=th["banner"], edgecolor="none", alpha=0.92, zorder=20)))
            self._add(ax.text(cx, cy + 0.55, OUTCOME_TEXT.get(self.rec["outcome"],
                                                              self.rec["outcome"]),
                              fontsize=11.5, fontweight="bold", color=th["banner_ink"],
                              ha="center", va="center", zorder=21))
            n = len(self.rec["rounds"])
            if self.rec["outcome"] != "DRAW":
                sub = f"round {n}"
            elif all(u["destroyed"] for u in st["units"]):
                sub = f"both destroyed, round {n}"
            else:
                sub = f"time limit, {n} rounds"
            self._add(ax.text(cx, cy - 1.05, sub, fontsize=8.5, color=th["banner_ink"],
                              ha="center", va="center", zorder=21))


def render(records, labels, sublabels, out, theme="light", width_px=900, fps=9,
           max_rounds=None, still=None):
    """Render the panels side by side into `out` (.gif / .mp4), or one frame to a PNG."""
    th = THEMES[theme]
    """`records`: per panel, the list of games it plays one after another (same count)."""
    if max_rounds:
        records = [[dict(r, rounds=r["rounds"][:max_rounds],
                         outcome=r["outcome"] if len(r["rounds"]) <= max_rounds else "\u2026")
                    for r in recs] for recs in records]
    n = len(records)
    dpi = 100
    bw, bh = records[0][0]["width"], records[0][0]["height"]
    map_aspect = (bh * math.sqrt(3) + 2.9) / (bw * 1.5 + 2.8)
    panel_w = width_px / dpi / n
    head_h = 1.22
    fig_h = panel_w * 0.94 * map_aspect + head_h + 0.18
    fig = plt.figure(figsize=(width_px / dpi, fig_h), dpi=dpi, facecolor=th["surface"])
    panels = []
    for i, recs in enumerate(records):
        left = (i + 0.03) / n
        w = 0.94 / n
        head = fig.add_axes([left + 0.012 / n, 1 - head_h / fig_h, w - 0.024 / n,
                             (head_h - 0.1) / fig_h])
        mp = fig.add_axes([left, 0.005, w, 1 - (head_h + 0.12) / fig_h])
        panels.append(Panel(fig, head, mp, recs, labels[i], sublabels[i], th))

    # Every panel starts game g on the same frame: a slot lasts as long as its longest game.
    n_games = len(records[0])
    slots = [max(len(recs[g]["rounds"]) for recs in records) * FRAMES_PER_ROUND + GAME_HOLD
             for g in range(n_games)]
    slots[-1] += HOLD_FRAMES
    total = sum(slots)

    def grab(frame):
        game = 0
        while frame >= slots[game]:
            frame -= slots[game]
            game += 1
        for p in panels:
            p.draw(game, frame)
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3]

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if still is not None:
        from PIL import Image
        Image.fromarray(grab(total - 1 if still < 0 else still)).save(out)
        plt.close(fig)
        return out

    first = grab(0)
    h, w = first.shape[:2]
    if out.suffix == ".gif":
        codec = ["-filter_complex",
                 "split[a][b];[a]palettegen=stats_mode=diff:max_colors=96[p];"
                 "[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0"]
    else:
        codec = ["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *codec, str(out)],
        stdin=subprocess.PIPE)
    proc.stdin.write(first.tobytes())
    for frame in range(1, total):
        proc.stdin.write(grab(frame).tobytes())
    del first
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _seed_list(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def cmd_scan(args):
    seeds = _seed_list(args.seeds)
    rows = {}
    for src in args.checkpoint:
        player = Player(src, args.config)
        rows[src] = [player.play(s) for s in seeds]
    names = [Path(s).stem if s != "random" else s for s in args.checkpoint]
    print("seed  " + "  ".join(f"{n:>14}" for n in names))
    for k, s in enumerate(seeds):
        cells = [f"{r[k]['outcome']:>5} {len(r[k]['rounds']):>2}r" for r in rows.values()]
        print(f"{s:>4}  " + "  ".join(f"{c:>14}" for c in cells))
    for n, recs in zip(names, rows.values()):
        tally = {o: sum(r["outcome"] == o for r in recs) for o in ("WIN", "LOSS", "DRAW")}
        print(f"{n}: {tally}")


def cmd_render(args):
    records, labels, subs = [], [], []
    for spec in args.panel:
        parts = spec.split("|")
        if len(parts) < 3:
            raise SystemExit(f"--panel wants 'label|sublabel|source[|seed]', got {spec!r}")
        label, sub, src = parts[:3]
        seeds = _seed_list(parts[3] if len(parts) > 3 else args.seeds)
        player, recs = None, []
        for seed in seeds:
            cache = (Path(args.records) / f"{Path(src).stem}__seed{seed}.json"
                     if args.records else None)
            if cache and cache.exists() and not args.replay:
                rec = json.loads(cache.read_text())
            else:
                player = player or Player(src, args.config)
                rec = player.play(seed)
                if cache:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps(rec))
            recs.append(rec)
        print(f"{label}: " + ", ".join(f"{r['outcome']} {len(r['rounds'])}r" for r in recs)
              + f" (seeds {seeds})")
        records.append(recs)
        labels.append(label)
        subs.append(sub)
    out = render(records, labels, subs, args.out, theme=args.theme, width_px=args.width,
                 fps=args.fps, max_rounds=args.max_rounds, still=args.still)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    sc = sub.add_parser("scan", help="outcome and length per seed, per checkpoint")
    sc.add_argument("--checkpoint", action="append", required=True)
    sc.add_argument("--config", help="YAML config (needed for `random`)")
    sc.add_argument("--seeds", default="1-20")
    sc.set_defaults(fn=cmd_scan)

    rd = sub.add_parser("render", help="play the panels and write the animation")
    rd.add_argument("--panel", action="append", required=True,
                    help="'label|sublabel|checkpoint-or-random[|seeds]', one per panel")
    rd.add_argument("--config", help="YAML config (needed for `random`)")
    rd.add_argument("--seeds", default="1",
                    help="games each panel plays one after another, e.g. 1-6 or 3,8,11")
    rd.add_argument("--out", required=True)
    rd.add_argument("--theme", choices=sorted(THEMES), default="light")
    rd.add_argument("--width", type=int, default=900, help="output width in pixels")
    rd.add_argument("--fps", type=int, default=9)
    rd.add_argument("--max-rounds", type=int, default=None, help="cut every game here")
    rd.add_argument("--still", type=int, default=None,
                    help="write this one frame as a PNG instead (-1 = the last)")
    rd.add_argument("--records", help="directory caching the played games as JSON")
    rd.add_argument("--replay", action="store_true", help="ignore cached records")
    rd.set_defaults(fn=cmd_render)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
