"""Princess's physical-attack terms of the path score against Java's, per path.

Java's ``BasicPathRanker`` scores her best physical attack
(``calculateMyPhysicalDamagePotential``: right kick, both punches or a club, at
expected damage), the enemy's physical threat against her
(``calculateEnemyPhysicalThreat``: the same attacks priced with crits, pilot
hits and kill odds) and, when the enemy has not moved, the enemy flanking and
kicking her (``canFlankAndKick``); the sim's port is
``megamek_gym/sim/princess_physical.py`` (T-213, upstream 9ce93f8d46). The
fixture (``tests/data/princess_physical_states.json.gz``, written by
``tools/validation/princess_physical_states.py`` on a megamek build with the
``rl.debug.physk`` dump, megamek ``RLDebug``) holds, per real-Princess decision
from Java games, both units' state as she saw it, both units' dicts of the
round's observation, and Java's value of each term for every ranked path
within one hex of the enemy, with both right kicks' guessed to-hit numbers
(unmoved enemy: every end hex / facing with its flank flag, and the enemy's
potential end positions). The sim's terms must equal Java's exactly on every
path the sim can represent.

Not representable, counted and skipped: paths ending in the enemy's hex (Java ranks
some; the sim's moves never end there) and paths on which a prone Princess turns
without standing (Java's ``PronePathFinder``; the sim enumerates no prone turns).
"""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from megamek_gym.sim import princess, princess_physical as pp
from megamek_gym.sim.los import _mek_elevation
from megamek_gym.sim.movement import enumerate_moves

FIXTURE = Path(__file__).parent / "data" / "princess_physical_states.json.gz"
_IMPOSSIBLE = 2 ** 31 - 10          # Java TargetRoll.IMPOSSIBLE / AUTOMATIC_FAIL are above
_JAVA_MT = {"MOVE_NONE": "none", "MOVE_WALK": "walk", "MOVE_RUN": "run", "MOVE_JUMP": "jump"}


@lru_cache(maxsize=1)
def _data():
    return json.loads(gzip.decompress(FIXTURE.read_bytes()))


@lru_cache(maxsize=4)
def _board(name: str):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    return MegaMekSimEnv._load_board(MegaMekConfig(board=name, backend="sim"))


def _legs(systems: dict, hip: bool) -> dict:
    """Java's right-leg actuators and hip flag as the sim's crit_state (a hip
    critical on a leg that is not destroyed: the right one unless it is)."""
    rl = {"destroyed": systems["bad"], "hip_hits": 0, "upper_leg_hits": 1 - systems["upper"],
          "lower_leg_hits": 1 - systems["lower"], "foot_hits": 1 - systems["foot"]}
    ll = {"destroyed": False, "hip_hits": 0}
    if hip:
        (ll if systems["bad"] else rl)["hip_hits"] = 1
    return {"right_leg": rl, "left_leg": ll}


def _weapons(flags: str) -> list[dict]:
    """Java's per-weapon flags (``R`` ready, ``D`` destroyed, ``U`` used this
    round, ``F`` one-shot fired) as observation weapon dicts: a weapon that is
    not ready is the sim's destroyed one (a weapon in a lost location is
    ``missing`` in Java, not ready and not flagged destroyed)."""
    if flags == "none":
        return []
    return [{"destroyed": f[0] != "R"} for f in flags.split(",") if f]


def _round_view(obs: dict, unit: str) -> dict:
    """What the physical terms read of a unit beyond the logged state, from
    its dict of the round's observation (``princess_physical_states``'s
    ``rl`` / ``opp``): armor and structure by location, the arms' actuators,
    the clubs, the locations lost (an arm lost with its side torso blown
    off, ``reconstruct.arms_lost_with_torso``)."""
    from tests.sim_validation.reconstruct import arms_lost_with_torso, reconstruct_unit
    u = reconstruct_unit(obs, unit)
    arms_lost_with_torso(u, obs)
    v = pp.princess_view(u)
    return {k: v[k] for k in ("armor", "arms", "clubs", "loc_bad", "chassis", "model")}


def obs_pair(st: dict, d: dict | None = None) -> tuple[dict, dict]:
    """Princess's and the enemy's observation dicts from Java's logged state
    (their elevations as Java logged them: ``Entity.getElevation()``, which
    the physical guess reads); with the decision *d* of a collection that
    keeps the round's observation (``opp`` / ``rl``), what the merged terms
    read besides (``_round_view``)."""
    me = {"weapons": _weapons(st["mweap"]), "x": st["me"][0], "y": st["me"][1],
          "facing": st["f"], "prone": st["prone"], "shutdown": st["immobile"],
          "tonnage": st["w"], "piloting": st["pil"], "mp_walk": st["wmp"], "mp_run": st["rmp"],
          "crit_state": _legs(st["mrl"], st["hip"]), "elevation": st["elev"]}
    en = {"weapons": _weapons(st["eweap"]), "x": st["en"][0], "y": st["en"][1],
          "facing": st["ef"], "secondary_facing": st["esf"], "prone": st["eprone"],
          "shutdown": st["eimmobile"], "tonnage": st["ew"], "piloting": st["epil"],
          "mp_walk": st["ewmp"], "mp_run": st["ermp"], "crit_state": _legs(st["erl"], st["ehip"]),
          "elevation": st["eelev"],
          "moved": st["emoved"], "delta_distance": st["edd"]}
    if d is not None and "opp" in d:
        me.update(_round_view(d["opp"], d["unit"]))
        en.update(_round_view(d["rl"], d["unit"]))
    return me, en


def _move(r: dict) -> dict:
    return {"dest_x": r["x"], "dest_y": r["y"], "facing": r["f"], "mp_used": r["mp"],
            "hexes_moved": r["hm"], "is_jump": r["jump"]}


def _tn(v: int):
    return None if v > _IMPOSSIBLE else v


# moved_cases: the decisions compared, and what is left out by reason
# (decisions; "enemy hex" / "prone turn": paths), pinned by test_coverage
MOVED_COMPARED = 334
MOVED_SKIPPED = {"a location lost since the last round": 66,
                 "the enemy stood up or fell after its observation": 33,
                 "club in an arm lost without its torso": 10,
                 "prone turn": 25}


@lru_cache(maxsize=1)
def moved_cases():
    """([(decision, me, enemy, context, [(path row, sim move)])], skipped Counter)."""
    data = _data()
    board = _board(data["meta"]["board"])
    fields = data["meta"]["path_fields"]
    out, skipped = [], Counter()
    for d in data["decisions"]:
        st = d["state"]
        if not st["moved"]:
            continue
        if "opp" in d and _older_observation(d):
            skipped["the enemy stood up or fell after its observation"] += 1
            continue
        if _club_arm_lost(d):
            skipped["club in an arm lost without its torso"] += 1
            continue
        if "opp" in d and (d["lost_since"] is None or any(d["lost_since"])) and _any_lost(d):
            # lost in the last round's damage phases: Java's isLocationBad
            # waits for the next applyDamage (Entity.java:8349-8370) when the
            # loss was in its last one, which the dicts do not tell (T-420)
            skipped["a location lost since the last round"] += 1
            continue
        me, en = obs_pair(st, d)
        ctx = pp.physical_context(me, en, board, True)
        rows = []
        for p in d["paths"]:
            r = dict(zip(fields, p))
            if (r["x"], r["y"]) == tuple(st["en"]):
                skipped["enemy hex"] += 1
                continue
            if r["prone"] and r["mp"] > 0:
                assert st["prone"] and r["hm"] == 0 and not r["jump"]
                skipped["prone turn"] += 1
                continue
            rows.append((r, _move(r)))
        out.append((d, me, en, ctx, rows))
    return out, skipped


def _older_observation(d: dict) -> bool:
    """The round's dicts come from the RL unit's movement-turn observation,
    before its move; an enemy that stood up or fell on its way (prone then,
    not at her decision, or the reverse) may have taken fall damage after it
    (TODO.md T-420). Not compared."""
    return d["state"]["moved"] and d["rl"]["prone"] != d["state"]["eprone"]


def _any_lost(d: dict) -> bool:
    return any(a["internal"] == -3 for obs in (d["opp"], d["rl"]) for a in obs["armor"])


def _club_arm_lost(d: dict) -> bool:
    """A unit's club (the Preta's retractable blade, left arm) sits in an arm
    lost while its side torso stands: Java's club guess adds the arm's
    actuator modifiers when the arm was destroyed by damage (slots hit) and
    none when a critical blew it off (slots missing, ``Entity.destroyLocation``,
    Entity.java:13897-13960); the observation reads -3 for both (TODO.md
    T-420). Not compared."""
    from megamek_gym.sim.unit import LOC_NAMES, UNIT_TEMPLATES
    if "opp" not in d:
        return False
    club_arms = {LOC_NAMES[int(e.location)] for e in UNIT_TEMPLATES[d["unit"]].equipment
                 if e.name in pp._CLUBS}             # a mirror: one template
    for obs in (d["opp"], d["rl"]):
        gone = {a["location"] for a in obs["armor"] if a["internal"] == -3}
        if any(arm in gone and {"RA": "RT", "LA": "LT"}[arm] not in gone for arm in club_arms):
            return True
    return False


def _rebuild_unmoved(d: dict):
    """The RL unit (its observation of the round, at the logged hex) and
    Princess's unit (a blocker at her hex) of an unmoved-enemy decision."""
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
    from tests.sim_validation.reconstruct import reconstruct_unit
    st = d["state"]
    rl = reconstruct_unit(d["rl"], d["unit"])
    rl.x, rl.y, rl.facing = st["en"][0], st["en"][1], st["ef"]
    lost = rl.jump_mp - d["rl"].get("mp_jump", rl.jump_mp)
    for loc in list(rl.jump_jets_remaining):       # jets lost to criticals
        k = min(lost, rl.jump_jets_remaining[loc])
        rl.jump_jets_remaining[loc] -= k
        lost -= k
    assert rl.jump_mp == d["rl"].get("mp_jump", rl.jump_mp)
    assert (rl.walk_mp, rl.run_mp) == (st["ewmp"], st["ermp"])
    opp = Unit(template=UNIT_TEMPLATES[d["unit"]], entity_id=99, owner=1)
    opp.x, opp.y, opp.facing = st["me"][0], st["me"][1], st["f"]
    return rl, opp


class TestFixture:
    def test_coverage(self):
        """The fixture holds the cases the port has to get right."""
        cases, skipped = moved_cases()
        board = _board(_data()["meta"]["board"])
        units = Counter(d["unit"] for d, *_ in cases)
        assert set(units) == {"Jenner JR7-D", "Hunchback HBK-4G", "Preta C-PRT-O Invictus",
                              "Locust LCT-1V", "Trebuchet TBT-5S", "UrbanMech UM-R60"}
        n = Counter()
        for d, me, en, ctx, rows in cases:
            st = d["state"]
            for r, m in rows:
                n["paths"] += 1
                adjacent_standing = not r["prone"] and board.hex_distance(
                    r["x"], r["y"], *st["en"]) == 1
                if adjacent_standing and _tn(r["my_tn"]) is None and board.elevation(
                        r["x"], r["y"]) == board.elevation(*st["en"]):
                    n["target in side / rear hex"] += 1
                if st["eprone"]:
                    n["prone target"] += 1
                if board.elevation(r["x"], r["y"]) != board.elevation(*st["en"]):
                    n["other level"] += 1
                if st["prone"]:
                    n["Princess prone"] += 1
                if r["my"] > 0 and r["my"] != pp.expected_damage(_tn(r["my_tn"]), ctx.my_kick_dmg):
                    n["own punches / club best"] += 1
                if r["their"] > 0:
                    n["enemy threat credited"] += 1
                if r["their"] > 0 and _tn(r["their_tn"]) is None:
                    n["enemy threat without its kick"] += 1
                if r["their"] > max(ctx.their_kick_dmg, 2 * ctx.their_punch_dmg):
                    n["enemy threat above its damage (crits, pilot, kill)"] += 1
                if pp.board_woods_level(board, *st["en"]) and sum(st["losMe"]):
                    n["wooded target + woods on the line"] += 1
        assert n["paths"] >= 5000
        for k in ("target in side / rear hex", "prone target", "other level", "Princess prone",
                  "own punches / club best", "enemy threat credited",
                  "enemy threat without its kick",
                  "enemy threat above its damage (crits, pilot, kill)",
                  "wooded target + woods on the line"):
            assert n[k] >= 20, (k, n)
        # what the replay leaves out, by reason, exactly: a decision (of the
        # 443 moved-enemy ones; 334 compared) or, for the last two, a path
        assert len(cases) == MOVED_COMPARED
        assert dict(skipped) == MOVED_SKIPPED

    def test_java_ranker_uses_the_logged_own_physical(self):
        """Java's ranked path carries ``myAttackPhysical`` = her best physical
        attack (1v1: the maximum over one enemy)."""
        cases, _ = moved_cases()
        for d, me, en, ctx, rows in cases:
            for r, _m in rows:
                assert r["phys"] == r["my"]


class TestInputs:
    def test_weapon_readiness(self):
        """In the movement phase no weapon is used / fired, and Princess's
        cached maximum weapon range is the fresh one: under 1 exactly when no
        weapon is ready (a ``BipedMek`` gets no physical-attack floor,
        ``Entity.getMaxWeaponRange``)."""
        n = Counter()
        for d in _data()["decisions"]:
            st = d["state"]
            for flags, cached, fresh in ((st["mweap"], st["mrange"], st["mrange0"]),
                                         (st["eweap"], st["erange"], st["erange0"])):
                ws = [f for f in flags.split(",") if f] if flags != "none" else []
                assert all(f[2:] == "--" and not (f[0] == "R" and f[1] == "D") for f in ws), flags
                if cached != fresh:
                    # Java's cached range lags a location lost in the last
                    # round (TODO.md T-422); the physical terms read the fresh
                    # one (``_in_weapon_range``), and such decisions are not
                    # compared (``moved_cases``)
                    assert d["lost_since"] is None or any(d["lost_since"]), d
                    n["cached range stale"] += 1
                assert (fresh >= 1) == any(f[0] == "R" for f in ws)
                n["no ready weapon"] += not any(f[0] == "R" for f in ws)
        assert n["no ready weapon"] >= 1
        assert n["cached range stale"] == 3

    def test_ams_is_a_ready_weapon(self):
        """``Entity.getMaxWeaponRange`` loops every ``WeaponMounted``, the AMS
        among them (long range 1): a Preta whose PPCs are gone but whose AMS
        works is in range of a kick; with the AMS gone too (or its location),
        it is not."""
        from megamek_gym.sim.unit import Location, UNIT_TEMPLATES, Unit
        u = Unit(template=UNIT_TEMPLATES["Preta C-PRT-O Invictus"], entity_id=1, owner=0)
        u.x, u.y = 5, 5
        u.weapon_destroyed = [True] * len(u.weapon_destroyed)
        u.weapon_mount_destroyed = [True] * len(u.weapon_destroyed)   # Java isDestroyed
        assert pp._in_weapon_range(u.to_obs_dict())
        u.ams_destroyed = True
        assert not pp._in_weapon_range(u.to_obs_dict())
        u.ams_destroyed = False
        u.loc_destroyed[Location.LT] = True
        assert not pp._in_weapon_range(u.to_obs_dict())
        # a unit without an AMS: only its weapons count
        t = Unit(template=UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=2, owner=0)
        assert t.to_obs_dict()["ams_ready"] is None
        assert pp._in_weapon_range(t.to_obs_dict())
        # Java's observation lists the AMS among the weapons
        java = {"weapons": [{"name": "Snub-Nose PPC", "destroyed": True},
                            {"name": "Anti-Missile System", "destroyed": False}]}
        assert pp._in_weapon_range(java)

    def test_elevations_and_line_of_sight_woods(self):
        """The guess's inputs that come from the board: the units' elevation
        above their hexes and the woods on the line between their current
        hexes (``LosEffects.calculateLOS`` light + heavy + ultra), both ways."""
        data = _data()
        board = _board(data["meta"]["board"])
        bad = []
        for d in data["decisions"]:
            st = d["state"]
            assert _mek_elevation(board, *st["me"]) == st["elev"]
            assert _mek_elevation(board, *st["en"]) == st["eelev"]
            lm = pp.los_woods_count(board, *st["me"], st["prone"], *st["en"], st["eprone"])
            lt = pp.los_woods_count(board, *st["en"], st["eprone"], *st["me"], st["prone"])
            if (lm, lt) != (sum(st["losMe"]), sum(st["losThem"])):
                bad.append((d["unit"], d["seed"], d["round"], lm, lt, st["losMe"], st["losThem"]))
        assert not bad, bad[:5]

    def test_path_movement_type_and_final_prone(self):
        cases, _ = moved_cases()
        for d, me, en, ctx, rows in cases:
            for r, m in rows:
                assert pp.path_movement_type(m, me["mp_walk"], me) == _JAVA_MT[r["mt"]], r
                assert pp.path_final_prone(m, me) == r["prone"], r


class TestAgainstJava:
    def test_own_physical_per_path(self):
        """Her right kick's guessed to-hit number and her best physical
        attack (``calculateMyPhysicalDamagePotential``: kick, both punches,
        club; T-213), exact per path."""
        cases, _ = moved_cases()
        board = _board(_data()["meta"]["board"])
        bad = []
        for d, me, en, ctx, rows in cases:
            for r, m in rows:
                tn = pp.my_kick_tn(m, me, ctx, board)
                v = pp.my_physical_damage(m, me, ctx, board)
                if tn != _tn(r["my_tn"]) or v != r["my"]:
                    bad.append((d["unit"], d["seed"], d["round"], r, tn, v))
        assert not bad, bad[:5]

    def test_enemy_threat_per_path(self):
        """The enemy's right kick's guessed to-hit number and its physical
        threat (``calculateEnemyPhysicalThreat``: kick, both punches, club,
        each priced with crits, pilot hits and kill odds; T-213), exact per
        path."""
        cases, _ = moved_cases()
        board = _board(_data()["meta"]["board"])
        bad = []
        for d, me, en, ctx, rows in cases:
            for r, m in rows:
                tn = pp.their_kick_tn(m, me, ctx, board)
                v = pp.their_physical_threat(m, me, ctx, board)
                if tn != _tn(r["their_tn"]) or v != r["their"]:
                    bad.append((d["unit"], d["seed"], d["round"], r, tn, v))
        assert not bad, bad[:5]

    def test_the_kick_only_rule_differs(self):
        """The pre-merge Java's kick-only, gated terms (``pre_merge``'s
        ``physical`` rule) are not these values: the collection pins the
        merged rule."""
        from tests.sim_validation import pre_merge as pm
        cases, _ = moved_cases()
        board = _board(_data()["meta"]["board"])
        n = Counter()
        for d, me, en, ctx, rows in cases:
            old = pm.OldPhysicalContext(ctx, ctx.tgt_elev + (0 if en["prone"] else 1),
                                        0 if me["prone"] else 1)
            for r, m in rows:
                n["my"] += pm.old_my_kick_damage(m, me, old, board) != r["my"]
                n["their"] += pm.old_their_kick_damage(m, me, old, board) != r["their"]
        # paths whose kick-only value differs from Java's merged term
        assert n == {"my": 2270, "their": 5091}, n

    def test_flank_kick_per_end_position(self):
        """Unmoved enemy: the flank-kick term of every end hex / facing Java
        ranked, from Java's own set of the enemy's potential end positions."""
        data = _data()
        n = 0
        for d in data["decisions"]:
            st = d["state"]
            if st["moved"]:
                continue
            me, en = obs_pair(st)
            ends = {tuple(e) for e in d["enemy_ends"]}
            ctx = pp.physical_context(me, en, _board(data["meta"]["board"]), False, ends)
            dmg = math.ceil(st["ew"] / 5) * 0.25
            for x, y, f, flag in d["ends"]:
                n += 1
                mv = {"dest_x": x, "dest_y": y, "facing": f}
                assert pp.flank_kick_damage(mv, ctx) == flag * dmg, (d["unit"], d["seed"],
                                                                     d["round"], (x, y, f))
        assert n >= 10000

    # Decisions in which the sets differ (unit, seed, round): a cached set.
    # Java recalculates the enemy's paths only when the enemy's own hex /
    # facing changed (Precognition.ensureUpToDate marks a unit dirty by its
    # last known position), so the set can hold the hex Princess stood on when
    # it was computed and miss the one she stands on now, or be the set of an
    # earlier position of the enemy (a race with the game's entity updates).
    # Not reproduced. (Until 2026-11-28 the game fed the RL unit's legal end
    # positions, movement.enumerate_moves, which also missed prone turns and
    # held an end position more in three further decisions.)
    # (The collection on megamek rl-rank-term-dump 3954a1b63b, T-213: seven
    # decisions, each Java set of another enemy hex / facing.)
    KNOWN_CACHED = {("Hunchback HBK-4G", 13, 2), ("Locust LCT-1V", 17, 32),
                    ("Locust LCT-1V", 18, 9), ("Trebuchet TBT-5S", 2, 17),
                    ("Trebuchet TBT-5S", 4, 3), ("Trebuchet TBT-5S", 9, 12),
                    ("UrbanMech UM-R60", 11, 7)}

    def test_enemy_potential_end_positions(self):
        """The game feeds the flank term (and the unmoved-enemy area,
        ``tests/test_princess_unmoved.py``) the RL unit's paths as Princess's
        enumerator finds them (``Game._princess_context``:
        ``princess_paths.candidate_paths``, her unit blocking): they are Java's
        potential locations (``PathEnumerator.getUnitPotentialLocations``)
        exactly, prone turns included, except where Java's set is cached."""
        from megamek_gym.sim.princess_paths import candidate_paths
        data = _data()
        board = _board(data["meta"]["board"])
        stale, n = set(), 0
        for d in data["decisions"]:
            st = d["state"]
            if st["moved"]:
                continue
            rl, opp = _rebuild_unmoved(d)
            sim = {(m["dest_x"], m["dest_y"], m["facing"]) for m in candidate_paths(rl, board, [opp])}
            java = {tuple(e) for e in d["enemy_ends"]}
            if sim != java:
                stale.add((d["unit"], d["seed"], d["round"]))
                continue
            n += 1
        assert stale == self.KNOWN_CACHED
        assert n == 233


# ---------------------------------------------------------------------------
# Wiring into the path score (no fixture)
# ---------------------------------------------------------------------------

def _duel(unit="Hunchback HBK-4G"):
    from megamek_gym.sim.game import Game
    g = Game(rl_unit_name=unit, opponent_unit_names=unit)
    g.reset(seed=0)
    return g


def _open_pair(g):
    """Two clear, level, adjacent hexes on the board."""
    from megamek_gym.sim.board import Terrain
    b = g.board
    for x in range(2, b.width - 2):
        for y in range(2, b.height - 2):
            for d in range(6):
                nx, ny = b.neighbor_table[x][y][d]
                if nx < 0:
                    continue
                if all(b.terrain(*h) == Terrain.CLEAR and b.elevation(*h) == b.elevation(x, y)
                       and _mek_elevation(b, *h) == 0 for h in ((x, y), (nx, ny))):
                    return (x, y), (nx, ny), d
    raise AssertionError("no open pair")


class TestScoreWiring:
    def test_own_kick_needs_the_target_in_the_forward_arc(self):
        g = _duel()
        (ax, ay), (tx, ty), d = _open_pair(g)
        opp, rl = g.opp_unit, g.rl_unit
        opp.x, opp.y, opp.facing = ax, ay, 0
        rl.x, rl.y, rl.facing = tx, ty, (d + 3) % 6
        u, e = opp.to_obs_dict(), rl.to_obs_dict()
        args = (u, e, g.board, g.board_hexes, g.los_table, True, None, set())
        facing_it = {"dest_x": ax, "dest_y": ay, "facing": d, "mp_used": 1, "hexes_moved": 0}
        rear = dict(facing_it, facing=(d + 3) % 6)
        _, dmg_front = princess.score_move_parts(facing_it, *args)
        _, dmg_rear = princess.score_move_parts(rear, *args)
        # Java: TN = piloting 5 - 2 - 4 (dummy immobile target) + 1 (walked) = 0
        assert dmg_front - dmg_rear == math.floor(opp.template.tonnage / 5)

    def test_enemy_threat_needs_her_in_the_enemy_arcs(self):
        """The enemy's threat (T-213): its kick (TN 5 - 2 + 0 enemy stood + 0
        TMM = 3) or both punches (TN 5 each), priced with crits, pilot hits
        and kill odds, so at least the kick's expected damage; nothing once it
        turns its back on her (no arm or forward arc)."""
        g = _duel()
        (ax, ay), (tx, ty), d = _open_pair(g)
        opp, rl = g.opp_unit, g.rl_unit
        opp.x, opp.y, opp.facing = ax, ay, d
        move = {"dest_x": ax, "dest_y": ay, "facing": d, "mp_used": 0, "hexes_moved": 0}
        out = []
        for rf in ((d + 3) % 6, d):         # the enemy faces her / turns its back
            rl.x, rl.y, rl.facing = tx, ty, rf
            ctx = pp.physical_context(pp.princess_view(opp), pp.princess_view(rl), g.board, True)
            assert pp.their_kick_tn(move, opp.to_obs_dict(), ctx, g.board) == (3 if rf != d else None)
            out.append(pp.their_physical_threat(move, pp.princess_view(opp), ctx, g.board))
        # Facing her, by hand from the Java rule: calculateEnemyPhysicalThreat
        # (BasicPathRanker.java:704-721) takes the best of the kick and the two
        # punches together; each is physicalThreatValue (:731-742): expected
        # damage + criticals x 30 + pilot hits x 100 + kill odds x 1000, from
        # PhysicalInfo.initDamage (PhysicalInfo.java:189-357). Level, both
        # standing: punches on the punch table, the kick on the kick table,
        # from the front (direction 0). A punch: TN 5 (piloting 5), P = 83.3 / 100
        # (Compute.oddsAbove, Compute.java:438-439), damage ceil(50 / 10) = 5,
        # criticals 0.028 x 0.611 x P (PhysicalInfo.java:306-307,
        # ProbabilityCalculator.java:201-202; no location of the pristine
        # Hunchback has armor below 5), pilot hits 1/6 x P (the head's share
        # of the front punch table, ProbabilityCalculator.java:54;
        # PhysicalInfo.java:317-318), no kill. The kick (TN 3, P = 0.972,
        # damage 10 on legs with 20 armor, no head on the kick table) is
        # 10.22, below the punches' 36.95.
        p = 83.3 / 100
        punch = p * 5 + (0.028 * 0.611 * p) * 30.0 + ((1 / 6) * p) * 100.0 + 0.0 * 1000
        assert out[0] == punch + punch
        assert out[1] == 0.0

    def test_game_passes_the_enemy_end_positions(self, monkeypatch):
        """Moving first, Princess scores the flank kick against the RL unit's
        potential end positions: its paths as her enumerator finds them."""
        g = _duel()
        seen = {}
        orig = princess._order_keys

        def spy(*a, **k):
            seen["ends"] = a[9]
            return orig(*a, **k)
        monkeypatch.setattr(princess, "_order_keys", spy)
        moves = enumerate_moves(g.opp_unit, g.board, [g.rl_unit])
        g._select_opponent_move(g.opp_unit, moves, rl_has_moved=False)
        from megamek_gym.sim.princess_paths import candidate_paths
        rl_moves = candidate_paths(g.rl_unit, g.board, list(g.opp_units))
        assert seen["ends"] == {(m["dest_x"], m["dest_y"], m["facing"]) for m in rl_moves}
        g._select_opponent_move(g.opp_unit, moves, rl_has_moved=True)
        assert seen["ends"] is None

    def test_shut_down_enemy_is_scored_as_moved(self, monkeypatch):
        """Java ``evaluateAsMoved``: an immobile enemy is evaluated as moved
        even before its turn (its hex, the kick terms; no flank term)."""
        g = _duel()
        seen = {}
        orig = princess._order_keys

        def spy(*a, **k):
            seen["moved"], seen["ends"] = a[6], a[9]
            return orig(*a, **k)
        monkeypatch.setattr(princess, "_order_keys", spy)
        moves = enumerate_moves(g.opp_unit, g.board, [g.rl_unit])
        g.rl_unit.shutdown = True
        g._select_opponent_move(g.opp_unit, moves, rl_has_moved=False)
        assert seen == {"moved": True, "ends": None}


class TestImmobileEnemy:
    """Java's movement-phase estimate against an immobile (shut-down or
    knocked-out) enemy. The harness's RLPrincess uses the quick damage estimate
    (RLPrincess.useQuickDamageEstimate = true): max damage at range x 0.42, no
    to-hit at all, so FireControl's immobile -4 (guessToHitModifierHelperForAnyAttack)
    never enters her fire estimate. It enters the kick guesses only: her own
    kick's target is the dummy EntityState(Targetable), immobile whatever the
    enemy is (already -4); the enemy's kick against her has her path state as
    target and no check of the kicker's consciousness (guessToHitModifierPhysical:
    only prone / hip / elevation / arc), so a knocked-out enemy that stands
    still keeps its kick threat. Her score of every path is therefore the same
    with the enemy conscious or not, once it is evaluated as moved."""

    def test_score_ignores_the_enemy_being_out(self):
        g = _duel()
        (ax, ay), (tx, ty), d = _open_pair(g)
        opp, rl = g.opp_unit, g.rl_unit
        opp.x, opp.y, opp.facing = ax, ay, 0
        rl.x, rl.y, rl.facing = tx, ty, (d + 3) % 6
        rl.movement_type = "none"
        u = opp.to_obs_dict()
        awake = rl.to_obs_dict()
        rl.unconscious = True
        out = rl.to_obs_dict()
        assert out.get("crew_unconscious") and not awake.get("crew_unconscious")
        for f in range(6):
            move = {"dest_x": ax, "dest_y": ay, "facing": f, "mp_used": 1, "hexes_moved": 0}
            a = princess.score_move_parts(move, u, awake, g.board, g.board_hexes, g.los_table,
                                          True, None, set())
            b = princess.score_move_parts(move, u, out, g.board, g.board_hexes, g.los_table,
                                          True, None, set())
            assert a == b
