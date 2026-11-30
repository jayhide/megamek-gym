"""Corpus readers of the bridge's building and hull-breach fields, without a
JVM (megamek branch ``rl-building-fields``;
docs/experiments/2026-11-29-bridge-fields-and-breach.md).  The fields against
a live Java game: ``tests/test_val_bridge_fields.py``."""
from __future__ import annotations

import copy

import pytest

from megamek_gym.sim.unit import LOC_NAMES, UNIT_TEMPLATES, Location
from tests.sim_validation import corpus as C
from tests.sim_validation.reconstruct import (
    apply_breach, breached_locations, has_breach_fields, reconstruct_unit,
)

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
JENNER = "Jenner JR7-D"


def _java_unit(name=JENNER, **kw):
    t = UNIT_TEMPLATES[name]
    chassis, model = name.rsplit(" ", 1)
    u = {"id": 1, "owner": 0, "chassis": chassis, "model": model, "x": 3, "y": 3, "facing": 0,
         "elevation": 0, "heat": 0, "prone": False, "shutdown": False, "destroyed": False,
         "mp_walk": t.walk_mp, "mp_run": t.run_mp, "mp_jump": t.jump_mp, "crippled": False,
         "armor": [{"location": LOC_NAMES[int(loc)], "armor": a[0], "rear_armor": a[1], "internal": a[2],
                    "internal_max": a[2], "exposure": 0, "breached": False}
                   for loc, a in sorted(t.armor.items())],
         "weapons": [{"name": w.name, "location": int(w.location), "destroyed": False, "breached": False}
                     for w in t.weapons],
         "ammo": [{"shots_remaining": a.shots, "destroyed": False} for a in t.ammo],
         "crit_state": {"engine_hits": 0, "gyro_hits": 0, "heat_sinks_destroyed": 0,
                        "heat_sinks_breached": 0, "jump_jets_breached": 0,
                        "heat_capacity": t.heat_sinks * t.heat_sink_capacity},
         "jj_out": {}, "jj_br": {}}
    u.update(kw)
    return u


def _breach(u, *locs, sinks=0):
    u = copy.deepcopy(u)
    t = UNIT_TEMPLATES[C.unit_name(u)]
    for a in u["armor"]:
        if a["location"] in locs:
            a.update(exposure=-1, breached=True)
    idx = {LOC_NAMES.index(l) for l in locs}
    for w in u["weapons"]:
        w["breached"] = w["location"] in idx
    u["jj_br"] = {LOC_NAMES[int(loc)]: n for loc, n in t.jump_jet_locations.items() if int(loc) in idx}
    u["crit_state"]["heat_sinks_breached"] = sinks
    u["crit_state"]["jump_jets_breached"] = sum(u["jj_br"].values())
    return u


def test_breach_fields_read_from_a_java_unit():
    u = _java_unit()
    assert has_breach_fields(u) and breached_locations(u) == []
    old = copy.deepcopy(u)
    for a in old["armor"]:
        del a["breached"], a["exposure"]
    assert not has_breach_fields(old) and breached_locations(old) == []
    assert breached_locations(_breach(u, "LT", "LA")) == ["LT", "LA"]


def test_apply_breach_rules_out_weapons_sinks_and_jets():
    t = UNIT_TEMPLATES[JENNER]
    jet_locs = [LOC_NAMES[int(loc)] for loc, n in t.jump_jet_locations.items() if n]
    loc = jet_locs[0]
    u = _breach(_java_unit(), loc, sinks=1)
    # the reference emulation starts from the unit without any breach state
    # (``exposure=False``: since the hull-breach port, 2026-11-29,
    # ``reconstruct_unit`` puts Java's breach state on the unit itself)
    unit = reconstruct_unit(u, JENNER, exposure=False)
    base_jump, base_cap = unit.jump_mp, unit.heat_capacity
    assert apply_breach(unit, u) == [loc]
    li = LOC_NAMES.index(loc)
    assert [bool(d) for d in unit.weapon_destroyed] == [int(w.location) == li for w in t.weapons]
    assert unit.jump_mp == base_jump - t.jump_jet_locations[Location(li)]
    assert unit.heat_capacity == base_cap - t.heat_sink_capacity
    # nothing breached: nothing changed
    plain = reconstruct_unit(_java_unit(), JENNER, exposure=False)
    assert apply_breach(plain, _java_unit()) == []
    assert (plain.jump_mp, plain.heat_capacity, any(plain.weapon_destroyed)) == (base_jump, base_cap, False)
    # the sim's own breach state on the rebuilt unit gives what the emulation gives
    native = reconstruct_unit(u, JENNER)
    assert native.loc_breached(li) and not any(native.weapon_destroyed)
    assert [native.weapon_breached(i) for i in range(len(t.weapons))] == [bool(d) for d in unit.weapon_destroyed]
    assert (native.jump_mp, native.heat_capacity) == (unit.jump_mp, unit.heat_capacity)


def test_compare_units_attributes_a_jump_difference_to_the_breach():
    t = UNIT_TEMPLATES[JENNER]
    loc = next(LOC_NAMES[int(loc)] for loc, n in t.jump_jet_locations.items() if n)
    lost = t.jump_jet_locations[Location(LOC_NAMES.index(loc))]
    u = _breach(_java_unit(), loc)
    u["mp_jump"] = t.jump_mp - lost                  # Java: the breached jets give no MP
    res = C.compare_units({"units": [u]}, {0: ("submerged",)})
    # Until the hull-breach port (2026-11-29) the sim's jump MP was the full
    # count here and this was a difference ("mp_jump", 5, 3, submerged); the
    # sim's rule now leaves out the breached jets, as Java does. The breach
    # attribution still says what the unit gives without any breach state.
    assert res["diff"] == []
    s0 = C.rebuild_unit(u, walk_override=False, exposure=False)
    assert s0.jump_mp == t.jump_mp
    by_field = {b[1]: b for b in res["breach"]}
    assert by_field["mp_jump"][2:] == ((loc,), t.jump_mp - lost, t.jump_mp - lost, True)
    # the same difference on a unit Java shows no breach on: not attributed
    v = _java_unit(mp_jump=t.jump_mp - lost)
    res = C.compare_units({"units": [v]})
    assert res["diff"] and [b[2:] for b in res["breach"]] == [((), t.jump_mp, t.jump_mp - lost, True)]
    # a record without the fields: the comparator is what it was
    old = copy.deepcopy(v)
    for a in old["armor"]:
        del a["breached"], a["exposure"]
    res = C.compare_units({"units": [old]})
    assert res["diff"] and "breach" not in res


def test_slim_unit_keeps_the_breach_fields():
    raw = _java_unit()
    del raw["jj_out"], raw["jj_br"]
    raw["crit_state"]["crit_slots"] = {
        "LT": [{"index": 0, "name": "Jump Jet", "hittable": True, "breached": True},
               {"index": 1, "name": "Jump Jet", "hittable": False, "breached": True},
               {"index": 2, "name": "Heat Sink", "hittable": True, "breached": True}],
        "RT": [{"index": 0, "name": "Jump Jet", "hittable": True, "breached": False}]}
    raw["weapons"][0]["breached"] = True
    s = C.slim_unit(raw)
    assert s["jj_br"] == {"LT": 1} and s["jj_out"] == {"LT": 1}
    assert s["weapons"][0]["breached"] is True and s["weapons"][1]["breached"] is False
    assert "crit_slots" not in s["crit_state"] and s["crit_state"]["heat_sinks_breached"] == 0
    assert all("exposure" in a for a in s["armor"])
    # an old record: no breach keys appear
    for slots in raw["crit_state"]["crit_slots"].values():
        for sl in slots:
            del sl["breached"]
    for w in raw["weapons"]:
        del w["breached"]
    s = C.slim_unit(raw)
    assert "jj_br" not in s and all("breached" not in w for w in s["weapons"])


def _board_obs(buildings, rubble=(), hexes=()):
    return {"round": 1, "board": {"width": 16, "height": 17, "hexes": list(hexes), "buildings": list(buildings),
                                  "rubble": list(rubble), "buildings_source": "server"}}


def _b(x, y, cf, phase=None, basement="UNKNOWN", collapsed=False):
    return {"x": x, "y": y, "cf": cf, "phase_cf": cf if phase is None else phase, "armor": 0, "height": 2,
            "type": 1, "bldg_class": 0, "basement": basement, "basement_depth": 0,
            "basement_collapsed": collapsed, "id": 0, "bridge": False}


def test_slim_buildings_keeps_what_differs_from_the_board_file():
    hexes = [{"x": 0, "y": 0, "elevation": 0, "terrain": "Level: 0  Features: building(1, 0); bldg_cf(15, 0); "},
             {"x": 0, "y": 1, "elevation": 0, "terrain": "Level: 0  Features: building(1, 0); bldg_cf(15, 0); "},
             {"x": 2, "y": 6, "elevation": 0, "terrain": "Level: 0  Features: bridge(1, 9); bridge_cf(40, 0); "},
             {"x": 5, "y": 5, "elevation": 0, "terrain": "Level: 0  Features: rubble(1, 0); "}]
    o = _board_obs([_b(0, 0, 15), _b(0, 1, 9, phase=15), _b(2, 6, 40), _b(3, 3, 15, basement="NONE")],
                   rubble=[{"x": 5, "y": 5, "level": 1}], hexes=hexes)
    slim = C.slim_obs(o)
    assert slim["bld"] == {"n": 4, "d": [[0, 1, 9, 15, "UNKNOWN", 0], [3, 3, 15, 15, "NONE", 0]],
                           "r": [[5, 5, 1]], "src": "server"}
    assert "bld" not in C.slim_obs({"round": 1, "board": {"width": 0, "height": 0}})


def test_building_state_and_the_rubble_tag():
    board = C.board_for(DOWNTOWN)
    bx, by = next((x, y) for x in range(board.width) for y in range(board.height)
                  if board.has_building(x, y))
    sx, sy = next((x, y) for x in range(board.width) for y in range(board.height)
                  if C.terrain_tag(board, x, y) == "pavement")
    obs = {"bld": {"n": 132, "d": [[bx, by + 0, 7, 7, "NONE", 0]], "r": [[bx, by, 1], [sx, sy, 1]], "src": "server"}}
    st = C.building_state(obs, board)
    assert st[(bx, by)] == {"cf": 7, "phase_cf": 7, "basement": "NONE", "collapsed": False}
    assert C.collapsed_hexes(obs, board) == {(bx, by)}      # rubble on a street hex is no collapse
    assert C.building_state({}, board) is None and C.collapsed_hexes({}, board) == set()
    u = {"x": bx, "y": by, "elevation": 0, "prone": False}
    assert C.level_tag(u, board) == "in-building"            # the board file's reading
    assert C.level_tag(u, board, {(bx, by)}) == "on-rubble"
    assert C.unit_tags(u, board, {(bx, by)})[:3] == ("standing", "building", "on-rubble")
    assert C.mechanism_of("move | sim-only | mask | state on-rubble") == "M-rubble"
    assert C.mechanism_of("move | sim-only | mask | state in-building") == "M-inside"


def test_fire_elevations_prefer_the_report():
    fr = {"rl_entity": {"owner": 0, "x": 1, "y": 1, "elevation": 0},
          "opp_entity": {"owner": 1, "x": 2, "y": 2}}
    units = [{"owner": 0, "x": 1, "y": 1, "elevation": 3}, {"owner": 1, "x": 2, "y": 2, "elevation": 2}]
    assert C.fire_elevations(fr, units) == [0, 2]


def test_inside_probe_positions_cover_every_building_hex():
    import sys
    sys.path.insert(0, str(C.REPO / "tools" / "validation"))
    import java_corpus as J
    board = C.board_for(DOWNTOWN)
    pos = J.inside_positions(board)
    n_hex = sum(board.has_building(x, y) for x in range(board.width) for y in range(board.height))
    assert len(pos) == n_hex * len(J.INSIDE_VARIANTS)
    assert {p["desc"] for p in pos} == {v[0] for v in J.INSIDE_VARIANTS}
    # standing placements first; every prone one goes to the server's copy
    first_prone = next(k for k, p in enumerate(pos) if p.get("prone"))
    assert all(p.get("prone") and p.get("place_on_server") for p in pos[first_prone:])
    assert not any("place_on_server" in p for p in pos[:first_prone])
    # the previous hex's basement is taken back with the next placement
    for a, b in zip(pos, pos[1:]):
        if (a["x"], a["y"]) != (b["x"], b["y"]):
            assert {"x": a["x"], "y": a["y"], "basement": "UNKNOWN", "basement_collapsed": False} in b["buildings"]
    assert J.ac10_cells()[0]["max_rounds"] == 40 and len(J.skid_jobs({"downtown"})) == 25


def test_breached_ammunition_bin_feeds_nothing():
    """A weapon outside the breached locations whose only bin is inside one is
    no viable weapon (the nine crippled differences of the 2026-11-29
    collection: a Jenner's SRM 4); ``bins=False`` is the pre-registered
    emulation, which leaves the bin."""
    u = _java_unit()
    assert u["ammo"], "the Jenner carries SRM ammunition"
    u["ammo"][0]["breached"] = True
    u["armor"][LOC_NAMES.index("RT")].update(exposure=-1, breached=True)
    unit = reconstruct_unit(u, JENNER)
    before = list(unit.ammo_remaining)
    apply_breach(unit, u, bins=False)
    assert unit.ammo_remaining == before
    apply_breach(unit, u)
    assert unit.ammo_remaining[0] == 0 and unit.ammo_remaining[1:] == before[1:]
