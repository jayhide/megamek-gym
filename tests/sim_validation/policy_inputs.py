"""A trained policy's input from a Java observation (T-083, checkpoint parity).

To play a checkpoint against the real Java Princess, the network must see what
the sim would have shown it in the same position: the sim's own observation
code (base features, board channels, the optional reach / known-reply blocks),
fed with the state Java reports. This module

* rebuilds a sim ``Game`` from one Java observation of the RL unit's movement
  turn (``rebuild_game``: ``reconstruct.reconstruct_unit`` per unit, plus the
  round, the turn order and the units' movement of the round so far),
* encodes it with the checkpoint's env (``encode``: ``MegaMekSimEnv.encode_game``,
  the code the env itself runs),
* exports a live sim decision in Java's observation format
  (``export_java_obs``: only the fields Java's ``ObservationBuilder`` writes,
  with Java's sentinels), so that the round trip live sim -> Java format ->
  rebuilt sim can be checked against the live input (``compare_inputs``),
* maps a chosen sim move onto Java's legal-move list (``java_lookup``,
  ``match_move``) with the env's own (hex, facing) rule.

What Java's observation does not carry and the rebuild therefore cannot know is
listed in ``NOT_IN_JAVA_OBS``; the round-trip test
(``tests/test_policy_inputs.py``) pins that none of it reaches the input of the
checkpoints measured (reach and known-reply blocks, heuristic jumps, no contact
counter). Entry: ``docs/experiments/2026-12-17-checkpoint-parity.md``.
"""
from __future__ import annotations

import numpy as np

from megamek_gym.observation import (
    BOARD_CHANNELS, GLOBAL_FEATURES, MAX_ARMOR_LOCATIONS, MAX_OPPONENTS, MAX_WEAPONS,
    DEST_MOVE_CHANNELS, OBS_SIZE, TACTICAL_FEATURES, UNIT_FEATURES, UNIT_STATE_CHANNELS,
    contact_channel_base, dest_move_channel_base, identify_rl_owner, pred_reply_block_channels,
    pred_reply_channel_base, reach_channel_base, reply_channel_base, unit_state_channel_base,
    water_cover_channel_base,
)
from megamek_gym.sim.env import build_hex_move_lookup
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.reconstruct import (
    _JAVA_MOVED_TO_PYTHON, java_armor, reconstruct_unit, seat_as_live,
)

#: The sim's movement type -> Java's ``Entity.moved`` name
_PY_TO_JAVA_MOVED = {v: k for k, v in _JAVA_MOVED_TO_PYTHON.items()}

#: State the sim keeps that Java's observation of a movement turn does not
#: carry (or carries in a form the rebuild does not read), each with what it
#: feeds. None of it is read by the observation code of a checkpoint without
#: the contact-counter plane, the predicted-reply block or Princess's reply
#: oracle; the round-trip test is the proof for the configs it covers.
NOT_IN_JAVA_OBS = {
    "no_contact_rounds": "env state (contact_counter_channel plane, no_contact_grace); "
                         "Java's harness has no such counter",
    "princess_heatmap / enemy heat map / posture / broken set / morale BV":
        "Princess's per-game memory: her move choice and the princess_reply_channels oracle only",
    "rng": "dice: never an input",
    "spent_slots (per-slot critical state)": "Java's crit_slots carries it; read only for engine "
                                             "slots (future critical rolls, not an input)",
    "jump-jet hits": "Java's crit_slots table (Jump Jet slots not hittable), as the corpus reads "
                     "it (corpus.slim_unit); breached jets (water) are not read",
    "standup_attempts": "Java's observation has no field; read from its roll log (a unit's "
                        "'getting up' rolls after this round's initiative record, "
                        "``standup_attempts_this_round``): the fire plan's heat of a unit that "
                        "stood up this round (known-reply planes)",
    "fell": "Java's observation has no field; read from its roll log (a failed roll with a fall "
            "after this round's initiative, ``fell_this_round``): no torso twist in the fire plan",
    "pending PSRs / damage_this_phase / crew_log": "within-turn state or history; not an input",
    "blown_off / equipment_mount_destroyed / crew_dead / ams_ready": "sim-only record fields "
                                                                    "(battle value, weapon usability)",
    "round_log / firing report / last initiative": "history: the reward only",
}


# ---------------------------------------------------------------------------
# Live sim decision -> Java observation format
# ---------------------------------------------------------------------------

def _java_internal(unit, loc: Location) -> int:
    """Java's ``getInternal``: ARMOR_DOOMED (-2) for a location lost in the
    current phase, ARMOR_DESTROYED (-3) for one lost earlier, else the value."""
    if unit.loc_destroyed[loc]:
        return -2 if loc in unit.locs_lost_this_phase else -3
    return unit.armor[loc][2]


def java_unit(unit, board) -> dict:
    """A sim unit as Java's ``ObservationBuilder.writeUnit`` writes it, the
    fields ``reconstruct_unit`` and the observation read (the remaining Java
    fields -- in_building, rel_height, gunnery, weapon ranges, ammo type, the
    full critical-slot table -- are left out; nothing reads them here)."""
    from megamek_gym.sim.elevation import unit_elevation
    d = unit.to_obs_dict()
    out = {k: d[k] for k in ("id", "owner", "chassis", "model", "bv", "x", "y", "facing",
                             "mp_walk", "mp_run", "mp_sprint", "mp_jump", "heat", "mp_used",
                             "delta_distance", "prone", "destroyed", "deployed", "retreated",
                             "piloting", "shutdown")}
    out["weight"] = unit.template.tonnage
    out["elevation"] = unit_elevation(unit, board) if unit.deployed else 0
    out["moved"] = _PY_TO_JAVA_MOVED.get(unit.movement_type, "MOVE_NONE")
    out["crippled"] = bool(unit.is_crippled())
    out["crew_unconscious"] = bool(unit.unconscious)
    exposed = any(unit.loc_status)
    armor = []
    for loc in Location:
        front, rear, _ = java_armor(unit, loc) if not unit.loc_destroyed[loc] else (-3, -3, 0)
        a = {"location": LOC_NAMES[loc], "armor": front,
             "armor_max": unit.template.armor[loc][0],
             "internal": _java_internal(unit, loc),
             "internal_max": unit.template.armor[loc][2],
             "exposure": unit.loc_status[loc], "breached": unit.loc_status[loc] < 0}
        if unit.template.armor[loc][1] > 0:
            a["rear_armor"] = rear
            a["rear_armor_max"] = unit.template.armor[loc][1]
        armor.append(a)
    out["armor"] = armor
    weapons = []
    for w in d["weapons"]:
        jw = {k: w[k] for k in ("name", "location", "destroyed", "damage", "min_range",
                                "short_range", "medium_range", "long_range")
              if k in w}
        jw["breached"] = bool(w.get("breached", False)) if exposed else False
        for k in ("damage_short", "damage_medium", "damage_long"):
            if k in w:
                jw[k] = w[k]
        weapons.append(jw)
    if unit.template.has_ams:
        # Java lists the AMS among the weapons (Mounted.isDestroyed: the mount)
        weapons.append({"name": "Anti-Missile System", "location": int(unit.template.ams_location),
                        "destroyed": bool(unit.ams_destroyed), "breached": False})
    out["weapons"] = weapons
    out["ammo"] = [{"location": int(a.location), "shots_remaining": int(unit.ammo_remaining[i]),
                    "destroyed": bool(unit.ammo_slot_hit[i]), "breached": bool(unit.bin_breached(i))}
                   for i, a in enumerate(unit.template.ammo)]
    cs = dict(d["crit_state"])
    cs["right_leg"] = {k: v for k, v in cs["right_leg"].items() if k != "destroyed"}
    cs["left_leg"] = {k: v for k, v in cs["left_leg"].items() if k != "destroyed"}
    for side, i in (("right_arm", 0), ("left_arm", 1)):
        cs[side] = {"shoulder_hits": int(unit.shoulder_destroyed[i]),
                    "upper_arm_hits": int(unit.upper_arm_destroyed[i]),
                    "lower_arm_hits": int(unit.lower_arm_destroyed[i])}
    cs["life_support_hits"] = unit.life_support_hits
    cs["heat_sinks_destroyed"] = unit.heat_sinks_destroyed
    cs["heat_sinks_total"] = unit.template.heat_sinks
    # crit_slots: the engine and jump-jet slots no longer hittable, the parts
    # of Java's table the rebuild reads (``Unit.engine_slot_hits``,
    # ``Unit.jump_jets_remaining``; a jet lost with its location is a slot
    # Java marks destroyed too)
    slots: dict[str, list] = {}
    for loc, n in unit.engine_slot_hits.items():
        slots.setdefault(LOC_NAMES[loc], []).extend(
            [{"type": "system", "name": "Engine", "hittable": False}] * n)
    for loc, n in unit.template.jump_jet_locations.items():
        lost = n - unit.jump_jets_remaining.get(loc, 0)
        slots.setdefault(LOC_NAMES[loc], []).extend(
            [{"type": "equipment", "name": "Jump Jet", "hittable": False}] * lost)
    slots = {k: v for k, v in slots.items() if v}
    cs["crit_slots"] = slots
    out["crit_state"] = cs
    return out


def java_move(m: dict, index: int) -> dict:
    """A sim legal move as Java's ``writeLegalMoves`` writes it."""
    if m.get("is_jump"):
        mt = "MOVE_JUMP"
    elif m.get("is_sprint"):
        mt = "MOVE_SPRINT"
    elif not m.get("path") and m.get("mp_used", 0) == 0:
        mt = "MOVE_NONE"
    else:
        mt = m.get("movement_type_java") or ("MOVE_RUN" if m.get("is_run") else "MOVE_WALK")
    return {"index": index, "dest_x": m["dest_x"], "dest_y": m["dest_y"], "facing": m["facing"],
            "mp_used": m["mp_used"], "jumping": bool(m.get("is_jump", False)),
            "prone": bool(m.get("prone", False)), "movement_type": mt,
            "hexes_moved": m.get("hexes_moved", 0),
            "success_probability": m.get("success_probability", 1.0)}


def export_java_obs(game, obs_dict: dict) -> dict:
    """The live sim decision *obs_dict* of *game* in Java's observation format:
    what ``ObservationBuilder.buildObservation`` sends the RL bot at its
    movement turn. Sim-only fields (``has_los_current``, per-move line of sight
    and cover, the sim's unit record extras) are not in it. The roll log is
    reduced to what ``standup_attempts_this_round`` and ``fell_this_round``
    read: this round's initiative record and, after it, one "getting up"
    record per get-up attempt a unit made this round
    (``Unit.standup_attempts``) and one failed roll with a fall for a unit
    that fell (``Unit.fell``)."""
    units = [game.rl_unit, *game.opp_units]
    psrs = [{"entity_id": u.entity_id, "trigger": "getting up", "seq": 1, "passed": True,
             "fall_facing": -1} for u in units for _ in range(u.standup_attempts)]
    psrs += [{"entity_id": u.entity_id, "trigger": "fall", "seq": 1, "passed": False,
              "fall_facing": 0} for u in units if u.fell]
    crits = [{"entity_id": u.entity_id, "seq": 1, "crits_applied": [f"{LOC_NAMES[loc]}_blown_off"]}
             for u in units for loc in sorted(u.blown_off_this_phase)]
    return {"roll_log": {"initiative": {"seq": 0, "rolls": []}, "psrs": psrs, "crits": crits},
        "type": "observation", "round": obs_dict["round"], "phase": "MOVEMENT",
        "active_entity_id": game.rl_unit.entity_id,
        "units": [java_unit(u, game.board) for u in units],
        "rl_moves_first": bool(obs_dict["rl_moves_first"]),
        "legal_moves": [java_move(m, i) for i, m in enumerate(obs_dict["legal_moves"])],
        "prev_round_enemy_x": list(obs_dict["prev_round_enemy_x"]),
        "prev_round_enemy_y": list(obs_dict["prev_round_enemy_y"]),
        "prev_round_enemy_facing": list(obs_dict["prev_round_enemy_facing"]),
        "prev_round_enemy_id": list(obs_dict["prev_round_enemy_id"]),
        "terminated": False, "truncated": False,
    }


# ---------------------------------------------------------------------------
# Java observation -> sim Game
# ---------------------------------------------------------------------------

def unit_name(u: dict) -> str:
    return f"{u['chassis']} {u['model']}".strip()


def rebuild_unit(u: dict, board, jobs: dict | None = None):
    """The sim unit of a Java unit record at a movement turn: ``reconstruct_unit``
    plus the round's movement so far (a unit that has moved: its MP used,
    hexes moved and movement type, which its target modifier and the
    known-reply planes read), seated as the live game seats a unit in its hex.

    The weapons of a destroyed location (internal ARMOR_DESTROYED) are out
    (``weapon_destroyed``), as in the sim's own state; Java's record shows
    such a mount not destroyed when its limb was blown off, which the sim
    keeps as ``blown_off_locs`` (``tests/test_princess_longrange._units``)."""
    unit = reconstruct_unit(u, unit_name(u))
    # jump jets no longer hittable (Java's critical-slot table; corpus.slim_unit)
    for name, slots in ((u.get("crit_state") or {}).get("crit_slots") or {}).items():
        n = sum(1 for sl in slots if sl.get("name") == "Jump Jet" and not sl.get("hittable", True))
        loc = Location(LOC_NAMES.index(name)) if name in LOC_NAMES else None
        if n and loc in unit.jump_jets_remaining:
            unit.jump_jets_remaining[loc] = max(0, unit.jump_jets_remaining[loc] - n)
    gone = {Location(LOC_NAMES.index(a["location"])) for a in u["armor"]
            if a["location"] in LOC_NAMES and a["internal"] == -3}
    for i, w in enumerate(unit.template.weapons):
        if w.location in gone:
            unit.weapon_destroyed[i] = True
            if not unit.weapon_mount_destroyed[i]:
                unit.blown_off_locs.add(w.location)
    # a location lost in this movement phase (Java's ARMOR_DOOMED, a fall in
    # the unit's own move this round): its weapons are out at once in the sim
    # (``firing._destroy_location``); a blown-off limb's are missing (the
    # roll log's ``<LOC>_blown_off`` critical record, or the arm of a side
    # torso lost), a destroyed one's hit this phase
    doomed = [loc for loc in Location if loc in unit.locs_lost_this_phase]
    blown = set(blown_off_this_round(jobs, unit.entity_id)) if jobs is not None else set()
    for loc in doomed:
        if loc in (Location.RT, Location.LT):
            arm = Location.RA if loc == Location.RT else Location.LA
            if arm in doomed:
                blown.add(arm)
    for loc in doomed:
        if loc in blown:
            unit.blown_off_locs.add(loc)
            unit.blown_off_this_phase.add(loc)
        for i, w in enumerate(unit.template.weapons):
            if w.location == loc:
                unit.weapon_destroyed[i] = True
                if loc not in blown:
                    if not unit.weapon_mount_destroyed[i]:
                        unit.weapons_hit_this_phase.add(i)
                    unit.weapon_mount_destroyed[i] = True
        if loc in unit.jump_jets_remaining:
            unit.jump_jets_remaining[loc] = 0
    # jets hit this phase (a critical hit, or their location destroyed by
    # damage, in the unit's own move this round) are operable until the phase
    # ends (``Unit.jets_hit_this_phase``) while their slots already read hit:
    # Java's ``mp_jump`` (``Mounted.isOperable``) says how many. Which
    # location's jets is not in the record; the count is what is read
    short = u.get("mp_jump", unit.jump_mp) - unit.jump_mp
    order = doomed + [loc for loc in unit.template.jump_jet_locations if loc not in doomed]
    for loc in order:
        if short <= 0:
            break
        if loc in blown:
            continue
        lost = (unit.template.jump_jet_locations.get(loc, 0) - unit.jump_jets_remaining.get(loc, 0)
                - unit.jets_hit_this_phase.get(loc, 0))
        n = min(short, lost)
        if n > 0:
            unit.jets_hit_this_phase[loc] = unit.jets_hit_this_phase.get(loc, 0) + n
            short -= n
    unit.mp_used = u.get("mp_used", 0)
    unit.moved_hexes = u.get("delta_distance", 0)
    unit.movement_type = _JAVA_MOVED_TO_PYTHON.get(u.get("moved", "MOVE_NONE"), "none")
    unit.moved_this_phase = unit.movement_type != "none" or unit.mp_used > 0
    if unit.deployed and not unit.destroyed:
        seat_as_live(unit, board)
    return unit


def standup_attempts_this_round(jobs: dict, entity_id: int) -> int:
    """A unit's get-up attempts in this round's movement phase so far, from the
    observation's roll log: its "getting up" piloting rolls recorded after
    this round's initiative (records carry one JVM-wide ``seq``). Each adds 1
    heat (``Unit.standup_attempts``, Java ``heatBuildup``), which the fire
    plan reads. An observation without a roll log counts none."""
    log = jobs.get("roll_log") or {}
    ini = (log.get("initiative") or {}).get("seq")
    if ini is None:
        return 0
    return sum(1 for p in log.get("psrs", ()) if p.get("entity_id") == entity_id
               and p.get("trigger") == "getting up" and p.get("seq", -1) > ini)


def blown_off_this_round(jobs: dict, entity_id: int) -> list[Location]:
    """The unit's limbs blown off by a critical hit this round (the roll log's
    ``crits`` records with a ``<LOC>_blown_off`` entry after this round's
    initiative)."""
    log = jobs.get("roll_log") or {}
    ini = (log.get("initiative") or {}).get("seq")
    if ini is None:
        return []
    out = []
    for c in log.get("crits", ()):
        if c.get("entity_id") != entity_id or c.get("seq", -1) <= ini:
            continue
        for a in c.get("crits_applied", ()):
            if isinstance(a, str) and a.endswith("_blown_off") and a[:-10] in LOC_NAMES:
                out.append(Location(LOC_NAMES.index(a[:-10])))
    return out


def fell_this_round(jobs: dict, entity_id: int) -> bool:
    """Whether a unit fell in this round's movement phase so far: a failed
    piloting roll of it with a fall (``fall_facing`` >= 0) recorded after this
    round's initiative. The sim's ``Unit.fell`` (no torso twist for the rest of
    the round, ``firing.best_firing_plan``), read by the fire plan."""
    log = jobs.get("roll_log") or {}
    ini = (log.get("initiative") or {}).get("seq")
    if ini is None:
        return False
    return any(p.get("entity_id") == entity_id and p.get("seq", -1) > ini
               and not p.get("passed", True) and p.get("fall_facing", -1) >= 0
               for p in log.get("psrs", ()))


#: What the rebuild of a turn with no enemy left (``with_destroyed_enemies``)
#: cannot take from Java's message: the dead unit's state from the RL unit's
#: last observation of it on. The sim keeps the unit in the enemy slot,
#: flagged ``destroyed``, as it was when it died, and encodes it; Java's client
#: has removed it (MovePathHandler.java:2095-2099), and the message keeps only
#: its hex after the last round's movement (``prev_round_enemy_*``) and its
#: records in the roll log (piloting rolls with the facing of a fall, hit
#: locations, critical slots, pilot rolls: no hex, no damage amounts). Item ->
#: (why, the input segments it feeds, ``fnmatch`` patterns of
#: ``input_segments`` names); ``tests/test_round_end.py::TestDeadEnemyInput``
#: pins which of them differ on Java's 85 records, and that nothing else does.
#: The tactical block and the best-range plane read the dead unit because the
#: observation falls back to the first enemy when none is alive
#: (``observation._closest_alive_enemy``).
DEAD_ENEMY_NOT_IN_JAVA_OBS = {
    "hex": ("its hex after its fatal move or a skid (the message has last round's hex)",
            ("enemy1.x", "enemy1.y", "enemy1.cover", "enemy1.elevation", "tac.*",
             "board.best_rl_range_quality")),
    "facing": ("its facing after its fatal move when the roll log has no fall of it",
               ("enemy1.facing*", "tac.*", "board.best_rl_range_quality")),
    "prone": ("down or up when the roll log does not say (no fall, no get-up record)",
              ("enemy1.prone",)),
    "damage": ("armor, structure, critical slots lost since the last observation of it "
               "(its fatal move; last round's fire and heat when the RL unit moved before "
               "them): the roll log has locations, not amounts",
               ("enemy1.armor*", "enemy1.weapon*", "enemy1.engine_hits", "enemy1.gyro_hits",
                "enemy1.sensor_hits", "enemy1.mp_*", "tac.*")),
    "heat": ("its heat after last round's heat phase when the RL unit's last observation "
             "came before it", ("enemy1.heat",)),
}


def pristine_record(name: str, eid: int, owner: int, x: int, y: int, facing: int,
                    board) -> dict:
    """Java's record of an undamaged unit *name* at (x, y) with *facing*: the
    enemy at its deployment hex, for a turn whose enemy was destroyed before
    the RL unit ever saw it (its first observation, round 1)."""
    from megamek_gym.sim.elevation import place
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
    unit = Unit(template=UNIT_TEMPLATES[name], entity_id=eid, owner=owner)
    place(unit, board, x, y)
    unit.facing = facing
    return java_unit(unit, board)


def fall_posture(jobs: dict, entity_id: int) -> tuple[bool, int | None] | None:
    """(prone, facing) of a unit after its piloting records in the
    observation's roll log, in ``seq`` order: a failed roll with a fall
    (``fall_facing`` >= 0) leaves it down facing ``fall_facing``, a passed
    "getting up" stands it up (facing not in the record: None). None when the
    log has no such record of the unit."""
    out = None
    psrs = sorted((p for p in (jobs.get("roll_log") or {}).get("psrs", ())
                   if p.get("entity_id") == entity_id), key=lambda p: p.get("seq", -1))
    for p in psrs:
        if not p.get("passed", True) and p.get("fall_facing", -1) >= 0:
            out = (True, p["fall_facing"])
        elif p.get("passed") and p.get("trigger") == "getting up":
            out = (False, None)
    return out


def with_destroyed_enemies(jobs: dict, last_seen: dict[int, dict]) -> dict:
    """Java's observation *jobs* of an RL movement turn completed with the
    enemies it no longer shows, as the sim's decision shows them (T-012): an
    enemy destroyed in its move earlier in the round is gone from Java's
    message (the client removed it), while the sim keeps it in its slot,
    flagged ``destroyed``, and encodes it (unit block, the tactical block when
    no enemy is alive). Each enemy of *last_seen* (entity id -> its record in
    the RL unit's last observation that showed it, or ``pristine_record`` at
    its deployment) that *jobs* lacks is added, flagged ``destroyed``, at its
    hex and facing after last round's movement when ``prev_round_enemy_*``
    names it (newer than the last record when the RL unit moved first last
    round), and down with the facing of its last fall when the message's roll
    log has one (``fall_posture``). What stays unknown:
    ``DEAD_ENEMY_NOT_IN_JAVA_OBS``."""
    present = {u["id"] for u in jobs["units"]}
    prev = {i: (x, y, f) for i, x, y, f in zip(
        jobs.get("prev_round_enemy_id") or [], jobs.get("prev_round_enemy_x") or [],
        jobs.get("prev_round_enemy_y") or [], jobs.get("prev_round_enemy_facing") or [])}
    units = list(jobs["units"])
    for eid in sorted(last_seen):
        if eid in present:
            continue
        u = dict(last_seen[eid], destroyed=True)
        if eid in prev and prev[eid][0] >= 0:
            u["x"], u["y"], u["facing"] = prev[eid]
        posture = fall_posture(jobs, eid)
        if posture is not None:
            u["prone"], f = posture
            if f is not None:
                u["facing"] = f
        units.append(u)
    return dict(jobs, units=units)


def rebuild_game(jobs: dict, board, *, max_rounds: int, allow_sprint: bool = False,
                 obs_los_rule: bool = False, obs_divided_java: bool = False):
    """A sim ``Game`` at the RL unit's movement turn of the Java observation
    *jobs*, on (a snapshot of) the pristine sim *board*: the units rebuilt
    (``rebuild_unit``), the round, the turn order, Princess's post-movement
    hexes of the last round. Its ``_build_observation`` gives the sim's
    observation and legal moves of that position. Princess's per-game memory
    (heat maps, posture) is empty: the reach / known-reply inputs do not read
    it (``NOT_IN_JAVA_OBS``)."""
    from megamek_gym.sim.game import Game
    units = jobs["units"]
    rl_d = next(u for u in units if u["id"] == jobs["active_entity_id"])
    opp_ds = [u for u in units if u["owner"] != rl_d["owner"]]
    game = Game(rl_unit_name=unit_name(rl_d), opponent_unit_names=[unit_name(o) for o in opp_ds],
                board=board, max_rounds=max_rounds, allow_sprint=allow_sprint)
    game.rl_unit = rebuild_unit(rl_d, game.board, jobs)
    game.opp_units = [rebuild_unit(o, game.board, jobs) for o in opp_ds]
    for u in (game.rl_unit, *game.opp_units):
        u.standup_attempts = standup_attempts_this_round(jobs, u.entity_id)
        u.fell = fell_this_round(jobs, u.entity_id)
    game.obs_los_rule = obs_los_rule
    game.obs_divided_java = obs_divided_java
    game.round = jobs["round"]
    game.rl_moves_first = bool(jobs["rl_moves_first"])
    n = len(game.opp_units)
    for key in ("x", "y", "facing"):
        vals = list(jobs.get(f"prev_round_enemy_{key}") or [-1] * n)
        setattr(game, f"prev_round_enemy_{key}", (vals + [-1] * n)[:n])
    return game


def rebuilt_observation(jobs: dict, board, cfg):
    """``(game, obs_dict)``: the rebuilt game of *jobs* and the sim observation
    of it (``Game._build_observation``: the sim's legal moves, line of sight
    and cover for the rebuilt position)."""
    game = rebuild_game(jobs, board, max_rounds=cfg.max_game_rounds,
                        allow_sprint=cfg.allow_sprint, obs_los_rule=cfg.obs_los_rule,
                        obs_divided_java=cfg.obs_divided_java)
    return game, game._build_observation()


def encode(env, game, obs_dict: dict):
    """The network input of *game*'s decision *obs_dict* under *env*'s config
    (``MegaMekSimEnv.encode_game``), with the env's RL owner set from the
    observation. Returns ``EncodedState(obs, masks, lookup)``."""
    env._rl_owner = identify_rl_owner(obs_dict, obs_dict["active_entity_id"])
    return env.encode_game(game, obs_dict)


# ---------------------------------------------------------------------------
# Names of the network input
# ---------------------------------------------------------------------------

_UNIT_NAMES = (["x", "y"] + [f"facing{i}" for i in range(6)] + ["mp_walk", "mp_run", "mp_jump",
               "heat", "prone", "destroyed", "deployed", "retreated"]
               + [f"armor{loc}.{k}" for loc in range(MAX_ARMOR_LOCATIONS)
                  for k in ("armor", "internal", "rear", "gone")]
               + [f"weapon{i}.unusable" for i in range(MAX_WEAPONS)]
               + ["cover", "elevation", "engine_hits", "gyro_hits", "sensor_hits"])
assert len(_UNIT_NAMES) == UNIT_FEATURES

BOARD_CHANNEL_NAMES = [
    "elevation", "woods", "rough", "water", "bridge", "building", "road",
    "rl_location", "rl_facing", "enemy1_location", "enemy1_facing", "enemy2_location",
    "enemy2_facing", "dest_reachable", "dest_mp_used", "dest_terrain_cover",
    *[f"enemy{e}_{k}" for e in (1, 2) for k in ("distance", "elev_adv", "los", "range_quality",
                                                 "def_cover", "off_cover")],
    "best_rl_range_quality", "rubble", "fall_risk",
]
assert len(BOARD_CHANNEL_NAMES) == BOARD_CHANNELS
REACH_NAMES = ["reach.enemy_hexes", "reach.min_range", "reach.max_range", "reach.los_fraction",
               "reach.min_range_los"]
REPLY_PLANE_NAMES = ["dist", "los", "dmg_to_rl", "dmg_to_enemy"]
UNIT_STATE_NAMES = ([f"unit_state.{u}.{k}" for u in ["rl"] + [f"enemy{e + 1}" for e in range(MAX_OPPONENTS)]
                     for k in ("dry_share", "pilot_hits", "immobile")]
                    + [f"unit_state.enemy{e + 1}.{k}" for e in range(MAX_OPPONENTS)
                       for k in ("moved", "tmm", "attacker_mod")])
assert len(UNIT_STATE_NAMES) == UNIT_STATE_CHANNELS
DEST_MOVE_NAMES = ["dest_move.tmm", "dest_move.attacker_mod", "dest_move.fall_risk"]
assert len(DEST_MOVE_NAMES) == DEST_MOVE_CHANNELS


def input_segments(cfg, board_w: int, board_h: int) -> list[tuple[str, int, int]]:
    """``(name, start, end)`` for every named part of the flat input of *cfg*:
    each base feature, then each board channel (H*W values)."""
    segs = []
    i = 0
    for u in ["rl"] + [f"enemy{k + 1}" for k in range(MAX_OPPONENTS)]:
        for n in _UNIT_NAMES:
            segs.append((f"{u}.{n}", i, i + 1))
            i += 1
    for n in ["rl_moves_first"][:GLOBAL_FEATURES]:
        segs.append((n, i, i + 1))
        i += 1
    for n in ("tac.hex_distance", "tac.rl_range_quality", "tac.enemy_range_quality",
              "tac.has_los", "tac.relative_elevation", "tac.round")[:TACTICAL_FEATURES]:
        segs.append((n, i, i + 1))
        i += 1
    assert i == OBS_SIZE
    hw = board_w * board_h
    jm = cfg.jump_mode
    names = {k: f"board.{n}" for k, n in enumerate(BOARD_CHANNEL_NAMES)}
    if jm == "action":
        for k, n in enumerate(("jump_reachable", "jump_mp", "jump_fall")):
            names[BOARD_CHANNELS + k] = f"board.{n}"
    reply = bool(cfg.princess_reply_channels)
    if reply:
        b = reply_channel_base(jm)
        for k, n in enumerate(REPLY_PLANE_NAMES):
            names[b + k] = f"princess_reply.{n}"
    reach = bool(cfg.enemy_reach_channels)
    if reach:
        b = reach_channel_base(jm, reply)
        for k, n in enumerate(REACH_NAMES):
            names[b + k] = n
    pred = bool(cfg.predicted_reply_channels) or bool(getattr(cfg, "known_reply_channels", False))
    if pred:
        b = pred_reply_channel_base(jm, reply, reach)
        conf = cfg.predicted_reply_mode == "conf" and bool(cfg.predicted_reply_channels)
        n_ch = pred_reply_block_channels(conf)
        flag = bool(getattr(cfg, "known_reply_flag", False)) and not cfg.predicted_reply_channels
        kind = "known_reply" if not cfg.predicted_reply_channels else "pred_reply"
        plane = REPLY_PLANE_NAMES + (["conf"] if conf else []) + (["flag"] if flag else [])
        for k in range(max(n_ch, len(plane))):
            names[b + k] = f"{kind}.{plane[k] if k < len(plane) else k}"
    conf = (cfg.predicted_reply_mode == "conf" and bool(cfg.predicted_reply_channels)) or (
        bool(getattr(cfg, "known_reply_channels", False)) and bool(getattr(cfg, "known_reply_flag", False)))
    contact = bool(getattr(cfg, "contact_counter_channel", False))
    if contact:
        names[contact_channel_base(jm, reply, reach, pred, conf)] = "contact_counter"
    unit_state = bool(getattr(cfg, "unit_state_channels", False))
    if unit_state:
        b = unit_state_channel_base(jm, reply, reach, pred, conf, contact)
        for k, n in enumerate(UNIT_STATE_NAMES):
            names[b + k] = n
    dest_move = bool(getattr(cfg, "dest_move_channels", False))
    if dest_move:
        b = dest_move_channel_base(jm, reply, reach, pred, conf, contact, unit_state)
        for k, n in enumerate(DEST_MOVE_NAMES):
            names[b + k] = n
    if getattr(cfg, "water_cover_channel", False):
        names[water_cover_channel_base(jm, reply, reach, pred, conf, contact, unit_state,
                                       dest_move)] = "water_cover"
    for k in sorted(names):
        segs.append((names[k], OBS_SIZE + k * hw, OBS_SIZE + (k + 1) * hw))
    return segs


def compare_inputs(a: np.ndarray, b: np.ndarray, segs) -> dict[str, int]:
    """``{segment name: number of differing values}`` for the segments of the
    two inputs that differ (empty: identical, bit for bit)."""
    if a.shape != b.shape:
        return {"<shape>": -1}
    diff = a != b
    return {name: int(diff[s:e].sum()) for name, s, e in segs if diff[s:e].any()}


def compare_masks(ma: dict, mb: dict) -> list[str]:
    """The mask names that differ."""
    return [k for k in sorted(set(ma) | set(mb))
            if k not in ma or k not in mb or not np.array_equal(ma[k], mb[k])]


# ---------------------------------------------------------------------------
# A chosen sim move on Java's legal-move list
# ---------------------------------------------------------------------------

def as_sim_moves(java_moves: list[dict]) -> list[dict]:
    """Java's legal moves with the sim's key names (``is_jump``, ``is_sprint``),
    for ``build_hex_move_lookup``."""
    return [dict(m, is_jump=bool(m.get("jumping")),
                 is_sprint=m.get("movement_type") == "MOVE_SPRINT") for m in java_moves]


def java_lookup(jobs: dict, jump_mode: str) -> dict[tuple, int]:
    """The env's (hex, facing[, mode]) -> move rule applied to Java's own list
    (walk before run, ground before a jump unless much safer), with Java's
    walk MP: the Java move a spatial action selects."""
    me = next(u for u in jobs["units"] if u["id"] == jobs["active_entity_id"])
    return build_hex_move_lookup(as_sim_moves(jobs["legal_moves"]), me["mp_walk"], jump_mode)


def end_state(m: dict, unit=None) -> tuple:
    """What a move leaves behind, comparable between the sim's and Java's
    records: hex, facing, prone at the end, jump, MP used, hexes moved. A
    Java record's ``prone`` is ``MovePath.getFinalProne``; a sim move's
    ``prone`` marks a turn lying down, so for a sim move of a prone *unit*
    the end posture is read from the game's rule (``move_stays_down``; a
    prone unit's stay leaves it down)."""
    if "jumping" in m or unit is None:
        prone = bool(m.get("prone", False))
    else:
        from megamek_gym.sim.game_movement import move_stays_down
        prone = bool(unit.prone and (m["mp_used"] == 0 or move_stays_down(unit, m)))
    return (m["dest_x"], m["dest_y"], m["facing"], prone,
            bool(m.get("is_jump", m.get("jumping", False))), int(m["mp_used"]),
            int(m.get("hexes_moved", 0)))


def match_move(key: tuple, sim_move: dict, jlookup: dict, java_moves: list[dict],
               unit=None) -> tuple[int, str]:
    """``(Java move index, status)`` for the sim move *sim_move* chosen under
    the spatial key *key*. Status: ``exact`` (the same key on Java's list, the
    same end state), ``end_state`` (the same key, another end state: MP or
    hexes moved differ), ``fallback`` (the key is not on Java's list: the
    env's own fallback, another facing at the hex, else move 0)."""
    j = jlookup.get(key)
    if j is not None:
        same = end_state(java_moves[j]) == end_state(sim_move, unit)
        return j, "exact" if same else "end_state"
    for f in range(6):
        k2 = (key[0], key[1], f) + tuple(key[3:])
        if k2 in jlookup:
            return jlookup[k2], "fallback"
    return 0, "fallback"


# ---------------------------------------------------------------------------
# A Java observation against its rebuilt sim observation
# ---------------------------------------------------------------------------

def unit_features(unit: dict, board_hexes: list, board_w: int, board_h: int,
                  elev_scale: float = 10.0) -> np.ndarray:
    """The UNIT_FEATURES block ``flatten_observation_spatial`` writes for one
    unit record (Java's or the sim's)."""
    from megamek_gym.observation import _build_elev_map, _encode_unit
    buf = np.zeros(UNIT_FEATURES, dtype=np.float32)
    _encode_unit(buf, 0, unit, board_w, board_h, board_hexes=board_hexes,
                 elev_map=_build_elev_map(board_hexes), elev_scale=elev_scale)
    return buf


def java_side_check(jobs: dict, game, obs_dict: dict, enc, jump_mode: str,
                    elev_scale: float = 10.0) -> dict:
    """What can be compared between a Java observation *jobs* and the sim
    observation of its rebuild (*game*, *obs_dict*, encoded *enc*) without a
    sim counterpart of the game: the action mask from Java's legal list
    under the env's (hex, facing) rule against the sim's, the end state and
    the piloting success probability of every key both lists hold (the
    move channels read them: ``dest_mp_used``, ``fall_risk``), and each
    unit's walk / run / jump MP as Java reports them against the rebuilt
    unit's. (The unit feature block itself is not compared with one encoded
    from Java's record: Java's record carries its sentinels -- ARMOR_DESTROYED
    -3 for overflowed armor -- and its own weapon order, which the sim's record
    never shows; the network reads the rebuilt unit's record.)
    Returns counts and the differing names (empty lists: agreement)."""
    from megamek_gym.sim.env import spatial_action_masks
    W, H = game.board.width, game.board.height
    jl = java_lookup(jobs, jump_mode)
    jmoves = jobs["legal_moves"]
    smoves = obs_dict["legal_moves"]
    jmask = spatial_action_masks(jl, W, H, jump_mode)
    both = set(jl) & set(enc.lookup)
    end = sorted(k for k in both
                 if end_state(jmoves[jl[k]]) != end_state(smoves[enc.lookup[k]], game.rl_unit))
    prob = sorted(k for k in both
                  if abs(float(jmoves[jl[k]].get("success_probability", 1.0))
                         - float(smoves[enc.lookup[k]].get("success_probability", 1.0))) > 1e-9)
    # the units' MP as Java reports them against the rebuilt units' (the unit
    # block reads mp_walk / mp_run / mp_jump; the rebuild takes Java's walk MP)
    mp = []
    sim_units = {u["id"]: u for u in obs_dict["units"]}
    for ju in jobs["units"]:
        su = sim_units.get(ju["id"])
        who = "rl" if ju["id"] == jobs["active_entity_id"] else "enemy"
        mp += [f"{who}.{k}" for k in ("mp_walk", "mp_run", "mp_jump")
               if su is not None and k in ju and ju[k] != su[k]]
    return {"keys": len(jl), "java_only": sorted(set(jl) - set(enc.lookup)),
            "sim_only": sorted(set(enc.lookup) - set(jl)),
            "mask": compare_masks(jmask, enc.masks), "end_state": end, "success_prob": prob,
            "mp": mp}


def unit_from_corpus(u: dict) -> dict:
    """A unit record of the state corpus (``corpus.slim_unit``) with its
    jump-jet slots back as ``crit_slots`` entries."""
    u = dict(u)
    cs = dict(u.get("crit_state") or {})
    cs["crit_slots"] = {loc: [{"type": "equipment", "name": "Jump Jet", "hittable": False}] * n
                        for loc, n in (u.get("jj_out") or {}).items()}
    u["crit_state"] = cs
    return u


def jobs_from_corpus(o: dict) -> dict:
    """A Java observation of the state corpus (``corpus.slim_obs``: units
    without the critical-slot table, moves packed) in the form the functions
    here read: the jump-jet slots back as ``crit_slots`` entries, the legal
    moves unpacked. The corpus keeps no initiative record, so stand-up and
    fall flags of the round are not read from it."""
    units = [unit_from_corpus(u) for u in o["units"]]
    m = o["moves"]
    moves = [{"index": i, "dest_x": m["x"][i], "dest_y": m["y"][i], "facing": m["f"][i],
              "jumping": bool(m["j"][i]), "mp_used": m["mp"][i], "hexes_moved": m["hm"][i],
              "success_probability": m["p"][i], "prone": bool(m["pr"][i])}
             for i in range(len(m["x"]))]
    return {"round": o.get("round", 1), "active_entity_id": o.get("active_entity_id", o.get("active")),
            "rl_moves_first": bool(o.get("rl_moves_first", False)), "units": units,
            "legal_moves": moves}
