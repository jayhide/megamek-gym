"""The bridge's building and hull-breach fields and test hooks against a live
JVM (megamek branch ``rl-building-fields``;
docs/experiments/2026-11-29-bridge-fields-and-breach.md).

Instruments only: nothing here compares the sim's rules. Pinned on Java's own
observations:

* ``board.buildings`` reports every building hex with its current CF, read
  from the server's board; a CF, a basement type and a basement collapse set
  through ``inject_state`` ``"buildings"`` are reported; a hex without a
  building is refused;
* a unit placed inside a building at a given elevation reports that elevation
  (``elevation``, ``in_building``, ``rel_height``): as a position probe, in a
  basement, and seated on the server's copy (``place_on_server``), where it
  stays over the following rounds and in the firing report;
* a hull breach produced by a scripted prone stay in depth-1 water after armor
  loss is reported: per location (``armor[].exposure`` / ``breached``), per
  weapon, in the roll log (``breaches``), in the firing report, and in the
  counts ``heat_capacity`` leaves out; ``reconstruct.apply_breach`` puts the
  same state on a sim unit.
"""
from __future__ import annotations

import pytest

from megamek_gym.sim.unit import LOC_NAMES
from tests.sim_validation import corpus as C
from tests.sim_validation.dual_collector import (
    collect_dual_game_trace, collect_position_probes, make_hold_action,
)
from tests.sim_validation.reconstruct import apply_breach, breached_locations, reconstruct_unit

pytestmark = pytest.mark.validation

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
BF2 = "Map Set 6/16x17 BattleForce 2"
LOCUST = "Locust LCT-1V"
TBT = "Trebuchet TBT-5S"
# Port offsets inside the session's span that no conftest trace uses (max 160)
PORT_PROBE, PORT_PLACE, PORT_BREACH = 181, 183, 185


def _board():
    return C.board_for(DOWNTOWN)


def _building_hexes(board, n=4):
    """A few building hexes of different heights away from the start hexes."""
    seen, out = set(), []
    for x in range(board.width):
        for y in range(2, board.height - 2):
            if board.has_building(x, y) and board.building_elev(x, y) not in seen:
                seen.add(board.building_elev(x, y))
                out.append((x, y))
    return out[:n]


def _street_hex(board):
    return next((x, y) for x in range(board.width) for y in range(3, board.height - 3)
                if C.terrain_tag(board, x, y) == "pavement")


def _unit(obs, uid):
    return next(u for u in obs["units"] if u["id"] == uid)


def _bldg(obs, x, y):
    return next((b for b in obs["board"]["buildings"] if (b["x"], b["y"]) == (x, y)), None)


# ---------------------------------------------------------------------------
# Position probes: a unit inside, a set CF, a basement
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def inside_probes(megamek_dir, base_port):
    board = _board()
    hexes = _building_hexes(board)
    positions = []
    for x, y in hexes:
        positions.append({"x": x, "y": y, "facing": 0, "desc": "roof"})
        positions.append({"x": x, "y": y, "facing": 0, "elevation": 0, "desc": "inside",
                          "buildings": [{"x": x, "y": y, "cf": 17, "basement": "NONE"}]})
        positions.append({"x": x, "y": y, "facing": 0, "elevation": -1, "desc": "basement",
                          "buildings": [{"x": x, "y": y, "basement": "ONE_DEEP_NORMAL",
                                         "basement_collapsed": True}]})
    sx, sy = _street_hex(board)
    positions.append({"x": sx, "y": sy, "facing": 0, "desc": "street"})
    # last: these lay the unit down, on the server's copy and the client's
    for x, y in hexes:
        positions.append({"x": x, "y": y, "facing": 0, "elevation": 0, "prone": True,
                          "place_on_server": True, "desc": "inside prone (server)",
                          "buildings": [{"x": x, "y": y, "basement": "UNKNOWN",
                                         "basement_collapsed": False}]})
    res = collect_position_probes(megamek_dir=megamek_dir, port=base_port + PORT_PROBE,
                                  rl_unit=LOCUST, opponent_unit=LOCUST, board=DOWNTOWN,
                                  rl_fixed_coords=(8, 1), opponent_fixed_coords=(8, 16),
                                  positions=positions)
    return board, hexes, res


def test_buildings_listed_with_board_file_cf(inside_probes):
    board, _hexes, res = inside_probes
    street = next(p for p in res.probes if p.desc == "street").raw_obs
    assert street["board"]["buildings_source"] == "server"
    listed = {(b["x"], b["y"]): b for b in street["board"]["buildings"]}
    file_hexes = {(x, y) for x in range(board.width) for y in range(board.height)
                  if board.has_building(x, y)}
    assert set(listed) == file_hexes and len(file_hexes) == 133
    assert all(b["height"] == board.building_elev(x, y) for (x, y), b in listed.items())
    assert street["board"]["rubble"] == []
    # a pristine hex: the board file's CF, basement not rolled
    probed = {(p.x, p.y) for p in res.probes}
    pristine = [b for h, b in listed.items() if h not in probed]
    assert all(b["cf"] == b["phase_cf"] == board.building_cf(b["x"], b["y"]) for b in pristine)
    assert all(b["basement"] == "UNKNOWN" and not b["basement_collapsed"] for b in pristine)


def test_unit_on_roof_by_default(inside_probes):
    board, hexes, res = inside_probes
    for p in (p for p in res.probes if p.desc == "roof"):
        u = _unit(p.raw_obs, res.rl_entity_id)
        assert (u["x"], u["y"]) == (p.x, p.y)
        assert u["elevation"] == board.building_elev(p.x, p.y) and not u["in_building"]
        assert u["rel_height"] == u["elevation"] + 1


def test_unit_inside_reports_the_elevation_asked_for(inside_probes):
    _board_, hexes, res = inside_probes
    inside = [p for p in res.probes if p.desc == "inside"]
    assert len(inside) == len(hexes)
    for p in inside:
        u = _unit(p.raw_obs, res.rl_entity_id)
        assert (u["x"], u["y"], u["elevation"]) == (p.x, p.y, 0)
        assert u["in_building"] and u["rel_height"] == 1 and not u["prone"]
        assert p.raw_obs["legal_moves"]          # Java enumerates for the unit inside


def test_set_cf_and_basement_are_reported(inside_probes):
    _board_, _hexes, res = inside_probes
    for p in (p for p in res.probes if p.desc == "inside"):
        b = _bldg(p.raw_obs, p.x, p.y)
        assert (b["cf"], b["phase_cf"]) == (17, 17)
        assert (b["basement"], b["basement_depth"], b["basement_collapsed"]) == ("NONE", 0, False)
        terrain = next(h["terrain"] for h in p.raw_obs["board"]["hexes"] if (h["x"], h["y"]) == (p.x, p.y))
        assert "bldg_basement_type(1," in terrain       # BasementType.NONE as rollBasement writes it
        # the slim corpus form keeps exactly the hexes that differ from the board file
        st = C.building_state(C.slim_obs(p.raw_obs), _board())
        assert st[(p.x, p.y)] == {"cf": 17, "phase_cf": 17, "basement": "NONE", "collapsed": False}


def test_unit_in_a_basement(inside_probes):
    _board_, _hexes, res = inside_probes
    for p in (p for p in res.probes if p.desc == "basement"):
        u = _unit(p.raw_obs, res.rl_entity_id)
        b = _bldg(p.raw_obs, p.x, p.y)
        assert u["elevation"] == -1 and u["in_building"] and u["rel_height"] == 0
        assert (b["basement"], b["basement_depth"], b["basement_collapsed"]) == ("ONE_DEEP_NORMAL", 1, True)
        assert b["cf"] == 17                        # the CF set by the probe before stays


def test_server_placement_and_basement_reset(inside_probes):
    _board_, _hexes, res = inside_probes
    for p in (p for p in res.probes if p.desc == "inside prone (server)"):
        u = _unit(p.raw_obs, res.rl_entity_id)
        b = _bldg(p.raw_obs, p.x, p.y)
        assert (u["x"], u["y"], u["elevation"], u["prone"]) == (p.x, p.y, 0, True)
        assert u["in_building"] and u["rel_height"] == 0
        assert (b["basement"], b["basement_collapsed"]) == ("UNKNOWN", False)
        terrain = next(h["terrain"] for h in p.raw_obs["board"]["hexes"] if (h["x"], h["y"]) == (p.x, p.y))
        assert "bldg_basement_type" not in terrain


def test_building_spec_on_a_street_hex_is_refused(megamek_dir, base_port):
    board = _board()
    sx, sy = _street_hex(board)
    with pytest.raises(ValueError, match=f"building:{sx},{sy}"):
        collect_position_probes(megamek_dir=megamek_dir, port=base_port + PORT_PROBE,
                                rl_unit=LOCUST, opponent_unit=LOCUST, board=DOWNTOWN,
                                rl_fixed_coords=(8, 1), opponent_fixed_coords=(8, 16),
                                positions=[{"x": sx, "y": sy, "facing": 0, "elevation": 0,
                                            "buildings": [{"x": sx, "y": sy, "cf": 5}]}])


# ---------------------------------------------------------------------------
# A unit seated inside on the server's copy plays on there
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def seated_trace(megamek_dir, base_port):
    """Owner 0's Trebuchet lies inside a hardened building hex (server-side
    placement, basement rolled NONE, CF set to 77); both units hold and fire."""
    board = _board()
    hx, hy = next((x, y) for x in range(board.width) for y in range(3, board.height - 3)
                  if board.has_building(x, y) and board.building_cf(x, y) >= 120)
    trace = collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + PORT_PLACE, max_rounds=5,
        rl_unit=TBT, opponent_unit=TBT, board=DOWNTOWN,
        rl_fixed_coords=(8, 1), opponent_fixed_coords=(8, 16),
        firing_strategy="princess", rng_seed=5,
        initial_state={"entities": [{"owner": 0, "x": hx, "y": hy, "facing": 3, "elevation": 0,
                                     "prone": True, "place_on_server": True}],
                       "buildings": [{"x": hx, "y": hy, "cf": 77, "basement": "NONE"}]},
        action_fn=make_hold_action(stay_prone=(0,)))
    return (hx, hy), trace


def test_seated_unit_stays_inside_on_the_server(seated_trace):
    (hx, hy), trace = seated_trace
    obs = [s.raw_obs for s in trace.steps if s.raw_obs.get("units")]
    assert len(obs) >= 4
    for o in obs:
        u = next(u for u in o["units"] if u["owner"] == 0)
        assert (u["x"], u["y"], u["elevation"], u["in_building"], u["prone"]) == (hx, hy, 0, True, True)
        b = _bldg(o, hx, hy)
        assert b["basement"] == "NONE" and b["cf"] <= 77
    assert max(o["round"] for o in obs) >= 3


def test_firing_report_carries_the_elevation(seated_trace):
    (hx, hy), trace = seated_trace
    reports = [s.raw_obs["firing_report"] for s in trace.steps if s.raw_obs.get("firing_report")]
    assert reports
    for fr in reports:
        ents = [fr["rl_entity"], fr["opp_entity"]]
        inside = next(e for e in ents if (e["x"], e["y"]) == (hx, hy))
        outside = next(e for e in ents if (e["x"], e["y"]) != (hx, hy))
        assert (inside["elevation"], inside["in_building"], inside["rel_height"]) == (0, True, 0)
        assert (outside["elevation"], outside["in_building"]) == (0, False)
        assert len(inside["exposure"]) == 8 and "heat_sinks_breached" in inside
        assert all("breached" in w for w in fr["rl_weapons"])


# ---------------------------------------------------------------------------
# Hull breach: prone in depth-1 water with a location without armor
# ---------------------------------------------------------------------------

BREACH_HEX = (1, 9)        # BattleForce 2, depth-1 water


@pytest.fixture(scope="module")
def breach_trace(megamek_dir, base_port):
    """Owner 0's Trebuchet starts standing in depth-1 water, is laid down with
    its left arm's armor gone (inject_state, the owner's own entity update)
    and stays: Java's exposure update after its (empty) move breaches the arm."""
    board = C.board_for(BF2)
    assert board.water_depth(*BREACH_HEX) == 1 and not board.has_bridge(*BREACH_HEX)
    return collect_dual_game_trace(
        megamek_dir=megamek_dir, port=base_port + PORT_BREACH, max_rounds=5,
        rl_unit=TBT, opponent_unit=TBT, board=BF2,
        rl_fixed_coords=BREACH_HEX, opponent_fixed_coords=(8, 16),
        firing_strategy="princess", rng_seed=5,
        initial_state={"entities": [{"owner": 0, "prone": True, "armor": {"LA": 0}}]},
        action_fn=make_hold_action(stay_prone=(0,)))


def _wet_unit(o):
    return next(u for u in o["units"] if u["owner"] == 0)


def test_breach_is_reported_per_location_and_weapon(breach_trace):
    obs = [s.raw_obs for s in breach_trace.steps if s.raw_obs.get("units")]
    first = _wet_unit(obs[0])
    # deployed standing in depth 1: the legs are wet, nothing is breached
    assert {a["location"]: a["exposure"] for a in first["armor"]} == {
        "HD": 0, "CT": 0, "RT": 0, "LT": 0, "RA": 0, "LA": 0, "RL": 2, "LL": 2}
    after = [o for o in obs if breached_locations(_wet_unit(o))]
    assert after, "no breach in the record"
    u = _wet_unit(after[0])
    by_loc = {a["location"]: a for a in u["armor"]}
    assert breached_locations(u) == ["LA"]
    assert by_loc["LA"]["exposure"] == -1 and by_loc["LA"]["armor"] == 0
    # prone in depth 1: every other location is under water (wet), none breached
    assert all(a["exposure"] == 2 and not a["breached"] for loc, a in by_loc.items() if loc != "LA")
    la = LOC_NAMES.index("LA")
    assert [w["breached"] for w in u["weapons"]] == [w["location"] == la for w in u["weapons"]]
    assert any(w["breached"] for w in u["weapons"]) and not any(w["destroyed"] for w in u["weapons"])
    assert all(s["breached"] == (loc == "LA")
               for loc, slots in u["crit_state"]["crit_slots"].items() for s in slots)
    # every observation from then on shows it (a breach is permanent)
    k = obs.index(after[0])
    assert all(breached_locations(_wet_unit(o)) == ["LA"] for o in obs[k:])
    assert not any(breached_locations(next(x for x in o["units"] if x["owner"] != 0)) for o in obs)


def test_breach_record_in_the_roll_log(breach_trace):
    recs = [b for s in breach_trace.steps for b in (s.raw_obs.get("roll_log") or {}).get("breaches", [])]
    uid = _wet_unit(next(s.raw_obs for s in breach_trace.steps if s.raw_obs.get("units")))["id"]
    mine = [b for b in recs if b["entity_id"] == uid and b["kind"] == "breach"]
    assert [(b["location"], b["cause"], b["roll"], b["target"], b["breached"], b["exposure"]) for b in mine] == [
        ("LA", "exposure", -1, -1, True, 2)]
    # the slim corpus form keeps the record
    slim = [C.slim_obs(s.raw_obs) for s in breach_trace.steps]
    assert sum(len(o.get("breaches", [])) for o in slim) == len(recs)


def test_breach_in_the_firing_report_and_the_counts(breach_trace):
    la = LOC_NAMES.index("LA")
    reports = [s.raw_obs["firing_report"] for s in breach_trace.steps
               if s.raw_obs.get("firing_report") and s.raw_obs["firing_report"]["rl_entity"]["owner"] == 0]
    breached = [fr for fr in reports if -1 in fr["rl_entity"]["exposure"]]
    assert breached, "no firing report after the breach"
    for fr in breached:
        assert fr["rl_entity"]["exposure"][la] == -1
        for w in fr["rl_weapons"]:
            assert w["breached"] == (w["location"] == la)
            if w["breached"]:
                assert not w["can_fire"] and not w["destroyed"]
    # sinks: heat_capacity leaves out what the record counts as breached
    for s in breach_trace.steps:
        for u in s.raw_obs.get("units", []):
            cs = u["crit_state"]
            assert cs["heat_capacity"] == (cs["heat_sinks_total"] - cs["heat_sinks_destroyed"]
                                           - cs["heat_sinks_breached"])


def test_apply_breach_reconstruction(breach_trace):
    o = next(s.raw_obs for s in breach_trace.steps
             if s.raw_obs.get("units") and breached_locations(_wet_unit(s.raw_obs)))
    u = _wet_unit(o)
    plain = reconstruct_unit(u, TBT)
    assert not any(plain.weapon_destroyed)
    unit = reconstruct_unit(u, TBT)
    assert apply_breach(unit, u) == ["LA"]
    la = LOC_NAMES.index("LA")
    assert [bool(d) for d in unit.weapon_destroyed] == [int(w.location) == la for w in unit.template.weapons]
    assert unit.heat_capacity == u["crit_state"]["heat_capacity"]
    assert unit.jump_mp == u["mp_jump"]
    # the comparator's attribution on the same observation: no field differs
    # with the breach state on the unit
    res = C.compare_units(C.slim_obs(o))
    mine = [b for b in res.get("breach", []) if b[0] == u["id"]]
    assert mine and all(with_breach == java for _id, _f, _locs, with_breach, java, _d in mine)
