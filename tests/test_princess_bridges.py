"""Princess's paths over BattleForce 2's bridge and her collapse rule
(docs/experiments/2026-12-16-port-t601-bridges.md, the former to-do T-601).

Three rules, each switched off here against the stored new-Java decisions,
bring back exactly the residues it removed, no more, no fewer:

* the bridge-run rule (``princess_paths._longest_paths``, the long-range
  search's ``_bridge_run_refused`` / ``_bridge_run_cut``): a run step onto a
  bridge deck over water off the bridge's exits, not her first step, is
  illegal with every step after it ("can't run into water", MoveStep.java:
  4233-4247), so ``PathEnumerator``'s legality filter (PathEnumerator.java:
  414-421) drops the node;
* the collapse rule counting her once (``princess_paths
  .will_building_collapse``; ``getMassOfAllInBuilding(..., entity)``,
  PathRanker.java:940-942, megamek 784453a636): the former rule counted her
  again on her start hex;
* the climb marker (``princess_paths._mark_bridge_climbs``,
  ``PathEnumerator.adjustPathsForBridges``, PathEnumerator.java:626-660): a
  path over a bridge that holds her weight starts with ``CLIMB_MODE_ON``,
  which puts her start hex's water in her hazard.

The baseline pins (rules on) live with each fixture's own test:
``test_princess_candidates.py``, ``test_princess_hazard.py``,
``test_princess_longrange.py``.
"""
from __future__ import annotations

import pytest

from megamek_gym.sim import princess_longrange as lr
from megamek_gym.sim import princess_paths as pp
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

BATTLEFORCE = "Map Set 6/16x17 BattleForce 2"

_real_collapse = pp.will_building_collapse


def _collapse_counting_her_twice(m, unit, board, others=None, enemy_xy=None):
    """The former rule: her weight + 10, and herself again on her start hex
    when the path has a step there."""
    if _real_collapse(m, unit, board, others, enemy_xy):
        return True
    if m.get("is_jump") or not pp._starts_with_a_step_on_the_start_hex(m, unit, board):
        return False
    sx, sy = unit.x, unit.y
    cf = board._bldg_cf[sx][sy] or board._bridge_cf[sx][sy]
    return cf > 0 and 2 * unit.template.tonnage + 10 + (others or {}).get((sx, sy), 0) > cf


def _switch_off(monkeypatch, rule: str) -> None:
    if rule == "bridge run":
        monkeypatch.setattr(pp, "_runs_onto_bridge_off_pavement", lambda *a: False)
    elif rule == "long-range bridge run":
        monkeypatch.setattr(lr, "_bridge_run_refused", lambda *a: False)
        monkeypatch.setattr(lr, "_bridge_run_cut", lambda unit, board, steps, *a: len(steps))
    elif rule == "collapse counts her twice":
        monkeypatch.setattr(pp, "will_building_collapse", _collapse_counting_her_twice)
    elif rule == "no climb marks":
        monkeypatch.setattr(pp, "_mark_bridge_climbs", lambda *a: None)
    else:
        raise ValueError(rule)


# ---------------------------------------------------------------------------
# Controls on the stored decisions
# ---------------------------------------------------------------------------

def _candidate_flips() -> tuple[set, set]:
    """Decisions of ``test_princess_candidates``'s BattleForce 2 / Downtown
    comparison whose enumeration, and whose ranked set, is no longer what it
    is with every rule on (``_classified``, cached: built before the switch,
    ``test_candidate_paths_control``)."""
    import tests.test_princess_candidates as tc
    enum, ranked = set(), set()
    for r in tc._classified():
        d = r["d"]
        if r["skip"] or d["board"] in tc.OPEN_BOARDS:
            continue
        opp, rl, cands, rk = tc._sim_lists(d)
        if (tc._keys(cands, opp) == r["legal"]) != r["enum_equal"]:
            enum.add(r["id"])
        if (not d["other"] and d["java"]["behavior"] != "MoveToContact"
                and (tc._keys(rk, opp) == r["jranked"]) != r["ranked_equal"]):
            ranked.add(r["id"])
    return enum, ranked


_BF2_BRIDGE_RUNS = {("BattleForce", "Jenner", 0, 4, 0), ("BattleForce", "Jenner", 1, 4, 0),
                    ("BattleForce", "Jenner", 1, 5, 0), ("BattleForce", "Jenner", 2, 3, 0),
                    ("BattleForce", "Jenner", 2, 9, 0), ("BattleForce", "Jenner", 2, 16, 0),
                    ("BattleForce", "Locust", 2, 5, 0), ("BattleForce", "Preta", 0, 5, 0),
                    ("BattleForce", "Preta", 0, 6, 0), ("BattleForce", "UrbanMech", 2, 12, 0)}
# her enumeration and ranked set off Java's with the rule switched off
CANDIDATE_FLIPS = {
    # the sim's runs onto (2,6) and over it (the former T-601 pins); the
    # UrbanMech's ranked set with them
    "bridge run": (_BF2_BRIDGE_RUNS, {("BattleForce", "UrbanMech", 2, 12, 0)}),
    # the Locust standing on the bridge (20 t + 10 + 20 > CF 40) and her paths
    # from a Downtown roof (the former T-642 pins)
    "collapse counts her twice": (set(), {("BattleForce", "Locust", 0, 5, 0), ("BattleForce", "Locust", 0, 6, 0),
                                          ("Downtown", "Locust", 0, 12, 0)}
                                  | {("Downtown", "Locust", 2, r, 0) for r in (15, 19, 24, 26)}),
    # the marker changes no candidate set (her climb mode is on already)
    "no climb marks": (set(), set()),
}


@pytest.mark.parametrize("rule", list(CANDIDATE_FLIPS))
def test_candidate_paths_control(monkeypatch, rule):
    import tests.test_princess_candidates as tc
    tc._classified()            # the baseline, every rule on (an lru cache)
    _switch_off(monkeypatch, rule)
    assert _candidate_flips() == CANDIDATE_FLIPS[rule]


# the hazard fixture's decisions that leave RANK_OFF / HAZARD_DIFFERS's
# baseline with the rule switched off
HAZARD_FLIPS = {
    "no climb marks": ({("north", "Locust", 2, 15, 0)}, {("north", "Locust", 2, 15, 0)}),
    "bridge run": (set(), {("north", "Locust", 3, 9, 0), ("pond", "Locust", 1, 2, 0),
                           ("pondarm", "Locust", 2, 4, 0), ("pondrt", "Locust", 2, 4, 0)}),
    "collapse counts her twice": (set(), set()),
}


@pytest.mark.parametrize("rule", list(HAZARD_FLIPS))
def test_hazard_control(monkeypatch, rule):
    import tests.test_princess_hazard as th
    _switch_off(monkeypatch, rule)
    _n, hazard_diff, _faults, off = th._compare_decisions()
    assert set(hazard_diff) ^ set(th.HAZARD_DIFFERS) == HAZARD_FLIPS[rule][0]
    assert set(off) ^ set(th.RANK_OFF) == HAZARD_FLIPS[rule][1]


def test_readiness_control(monkeypatch):
    """The readiness fixture's range-0 / stale decisions: with the collapse
    rule counting her twice, deep Locust s2 r16 (Downtown, her unit on a
    roof) loses the 40 end states on the roof that the rule refused (59 ->
    19 compared) and the 4 rank-exact among them; nothing else moves."""
    import tests.test_princess_readiness as tr
    assert tr._range_zero_ranks()[0] == tr.RESIDUES
    _switch_off(monkeypatch, "collapse counts her twice")
    got = tr._range_zero_ranks()[0]
    assert {k: v for k, v in got.items() if tr.RESIDUES.get(k) != v} == {("deep", "Locust", 2, 16, 0): (19, 0)}
    assert set(got) == set(tr.RESIDUES)


def test_long_range_bridge_run_control(monkeypatch):
    """Her long-range decorations on BattleForce 2: exact with the rule
    (``test_princess_longrange.LIVE_DECO_TERRAIN`` holds none there); without
    it the Preta's list of seed 4 round 4 decorates runs onto the deck that
    Java's lacks."""
    import tests.test_princess_longrange as tl

    def deco_differs():
        out = set()
        for unit in ("Jenner", "Locust", "Preta", "Trebuchet", "UrbanMech"):
            for rec in tl._live_cell("BattleForce", unit):
                li = rec["d"]["lr"]["list"]
                if rec["skip"] or rec["d"]["lr"]["calc"] is None or li is None or li["result"] != "long":
                    continue
                if not tl._live_compare_list(rec)["deco"]:
                    out.add(rec["id"])
        return out

    assert deco_differs() == set()
    _switch_off(monkeypatch, "long-range bridge run")
    assert deco_differs() == {("BattleForce", "Preta", 4, 4, 0)}


def _bf2_enemy_ends_off() -> tuple[int, set]:
    """``princess_rank_terms_bf2``'s unmoved decisions: how many, and those
    whose potential end positions of the RL unit (``Game._princess_context``,
    the RL unit's own candidate paths) are not Java's."""
    import tests.test_princess_rank_terms as rt
    n, off = 0, set()
    for d, sub, _paths in rt._paired("bf2")[0]:
        if sub != "unmoved":
            continue
        n += 1
        _why, (opp, rl, g, _c, _r) = rt._replay(d)
        if rt._context(d, opp, rl, g)[3] != d["enemy_ends"]:
            off.add(rt._ident(d))
    return n, off


@pytest.mark.parametrize("rule", [None, "bridge run"])
def test_unmoved_enemy_end_positions_bf2(monkeypatch, rule):
    """The RL unit's potential end positions on BattleForce 2 are Java's on
    all 100 unmoved decisions; without the bridge-run rule the ten of the
    former T-410 differ (end states at the bridge and beside it)."""
    import tests.test_princess_rank_terms as rt
    rt._paired("bf2")           # the replay, every rule on (an lru cache)
    if rule:
        _switch_off(monkeypatch, rule)
    want = set() if rule is None else (
        {("BattleForce", "Jenner", 1, 4, 0), ("BattleForce", "Jenner", 2, 4, 0),
         ("BattleForce", "Preta", 1, 7, 0), ("BattleForce", "Preta", 2, 15, 0)}
        | {("BattleForce", "Locust", s, r, 0) for s, r in ((0, 2), (1, 4), (2, 5), (2, 9), (2, 12), (2, 16))})
    assert _bf2_enemy_ends_off() == (100, want)


# ---------------------------------------------------------------------------
# The rules, without the fixtures
# ---------------------------------------------------------------------------

class TestCoordsSetOrder:
    """``HashSet<Coords>`` iteration order (``MovePath.getCoordsSet``)."""

    def test_buckets_by_hash(self):
        # hash 961 + 31 x + y: (1, 0) -> 992, bucket 0; (0, 1) -> 962, bucket 2
        assert pp._java_coords_set_order([(0, 1), (1, 0)]) == [(1, 0), (0, 1)]

    def test_a_bucket_keeps_insertion_order(self):
        # (2, 6) -> 1029 and (1, 5) -> 997: both bucket 5 of 16
        assert pp._java_coords_set_order([(2, 6), (1, 5)]) == [(2, 6), (1, 5)]
        assert pp._java_coords_set_order([(1, 5), (2, 6)]) == [(1, 5), (2, 6)]

    def test_duplicates_once(self):
        # (3, 3) -> 1057, bucket 1; (0, 1) bucket 2
        assert pp._java_coords_set_order([(0, 1), (3, 3), (0, 1)]) == [(3, 3), (0, 1)]

    def test_the_table_doubles_past_three_quarters(self):
        # (0, 16) -> 977 and (0, 0) -> 961: bucket 1 of 16, buckets 17 / 1 of 32
        fill = [(5, y) for y in range(10)]
        twelve = pp._java_coords_set_order([(0, 16), (0, 0)] + fill)
        thirteen = pp._java_coords_set_order([(0, 16), (0, 0)] + fill + [(5, 10)])
        assert twelve.index((0, 16)) < twelve.index((0, 0))
        assert thirteen.index((0, 0)) < thirteen.index((0, 16))


def _board():
    from tests.test_princess_candidates import _game
    return _game("Locust LCT-1V", BATTLEFORCE).board


def _unit(name: str, x: int, y: int, facing: int) -> Unit:
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=2, owner=1)
    u.x, u.y, u.facing = x, y, facing
    return u


class TestBridgeClimbs:
    """``_mark_bridge_climbs`` on BattleForce 2 (the bridge (2,6), CF 40)."""

    @pytest.mark.parametrize("name", ["Locust LCT-1V", "Jenner JR7-D"])
    def test_paths_over_the_bridge_are_rebuilt(self, name):
        b = _board()
        u = _unit(name, 2, 8, 0)
        moves = pp.candidate_paths(u, b, None)
        over = [m for m in moves if not m.get("is_jump") and (2, 6) in map(tuple, m.get("path", ()))]
        assert over
        assert all(m.get("climb_start") for m in over)
        # a path that stays off the bridge is not rebuilt
        assert not any(m.get("climb_start") for m in moves
                       if not m.get("is_jump") and (2, 6) not in map(tuple, m.get("path", ())))

    def test_not_when_the_bridge_cannot_carry_her(self):
        """A bridge whose CF is below her weight leaves the path as it is
        (the same paths, marked for a 50 t unit on the 40 CF bridge)."""
        b = _board()
        moves = pp.candidate_paths(_unit("Locust LCT-1V", 2, 8, 0), b, None)
        for m in moves:
            m.pop("climb_start", None)
        pp._mark_bridge_climbs(moves, _unit("Hunchback HBK-4G", 2, 8, 0), b)
        assert not any(m.get("climb_start") for m in moves)
        pp._mark_bridge_climbs(moves, _unit("Locust LCT-1V", 2, 8, 0), b)
        assert any(m.get("climb_start") for m in moves)

    def test_standing_on_the_deck_only_a_step_there_counts(self):
        """Her start hex is in the coordinate set only when a step is made
        there (a turn first): a straight walk off the deck is not rebuilt."""
        b = _board()
        u = _unit("Locust LCT-1V", 2, 6, 0)
        moves = [m for m in pp.candidate_paths(u, b, None)
                 if not m.get("is_jump") and m.get("path")
                 and (2, 6) not in map(tuple, m["path"])]
        assert any(m.get("climb_start") for m in moves)
        for m in moves:
            assert bool(m.get("climb_start")) == pp._starts_with_a_step_on_the_start_hex(
                {k: v for k, v in m.items() if k != "climb_start"}, u, b)
