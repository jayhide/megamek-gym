"""Princess's estimate of an enemy that has not moved yet, against the real Princess.

Java's ``BasicPathRanker.evaluateUnmovedEnemy`` (BasicPathRanker.java:233-290)
takes both weapon estimates at the range from her end hex to the closest point
of the convex area of the enemy's potential end hexes (``ConvexBoardArea``,
built from ``PathEnumerator.getUnitPotentialLocations``), counts every weapon
at range 0 (``RangeType.rangeBracket``), the AMS within one hex, and credits
her own fire only when that whole area lies between two hex lines through the
hex behind her end hex (``isInMyLoS`` / ``HexLine.judgeArea``). The sim's port:
``megamek_gym/sim/princess_area.py`` + the unmoved branch of
``princess.score_move_parts``, fed by ``Game._princess_context`` with the RL
unit's paths as Princess's enumerator finds them
(``princess_paths.candidate_paths``).

``TestAgainstJava`` pins it on stored real-Princess decisions in which the RL
unit had not moved:

* (``tests/test_princess_physical.py::test_enemy_potential_end_positions``:
  the area's input, the RL unit's potential end positions, is Java's set);
* ``tests/data/princess_herding_states.json.gz`` (``rl.debug.paths``, Woodland
  six mirrors + Desert Mountain 2): the first 20 ranked paths with Java's rank
  and expected damage (her own fire estimate), and the heat map that gives the
  herding anchor -- every stored path's expected damage and rank exact (the
  facing term on Java's ``Coords.direction`` and front-armor bias since
  2026-11-28), and her pick first under the sim's order;
* ``tests/data/princess_path_states.json.gz`` (``rl.debug.paths``, four boards
  incl. BattleForce 2 and City (Downtown)): every stored path's expected
  damage, exact (since the no-jump-from-depth-2-water rule,
  ``movement.jump_mp_with_terrain``, also for the RL unit in Downtown's
  depth-2 water hex (7, 8)).

``TestRules`` needs no fixture.
"""
from __future__ import annotations

import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402

from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess  # noqa: E402
from megamek_gym.sim.princess_area import (  # noqa: E402
    ConvexBoardArea, HexLine, closest_range, in_my_los, java_distance, translated,
)
from megamek_gym.sim import princess_paths as pp  # noqa: E402
from megamek_gym.sim.princess_paths import candidate_paths  # noqa: E402

# The stored unmoved decisions of the herding fixture (see
# test_ranks_on_the_herding_fixture): every stored path's expected damage and
# rank exact. Until the facing term was ported (2026-11-28) 143 of them were off
# by a multiple of 50 (the facing term: the board's rounded bearing instead of
# Java's Coords.direction, rear armor in the side bias); a test-side port of
# Java's direction made 137 exact, the other six were the last bit of Math.atan
# (fdlibm, firing.java_atan; verified on OpenJDK 17)
# 821 since 2026-11-29: the 16 decisions of a unit that has lost jump jets are
# scored too (jets matched to Java's jump MP before her paths are found,
# _sim_lists; 805 before, those 16 dropped as "MP not Java's")
HERDING_UNMOVED = {"exact": 821}
# What _herding_cases keeps of the fixture's 2,212 decisions: the 1,066 with
# the RL unit unmoved and mobile, less those it cannot score, by reason -- not
# Engaged (this test ranks her validated unit paths; her long-range list:
# tests/test_princess_longrange.py), her unit already moved this turn, a stale
# list, test_princess_herding._skip (fell); none for a missing heat map, none
# for her MP (jets matched first), and no decision is dropped for a stored
# ranked path missing from the sim's validated candidates
HERDING_FILTER = {"kept": 821, "RL moved or immobile": 1146, "not Engaged": 211,
                  "her unit already moved": 5, "stale list": 16,
                  "fell (stored state is after her move)": 13}
# Java's pick first under the sim's order (rank, hexes moved, expected
# damage) in every kept decision; in 56 of them the best rank's tie is longer
# than the 20 stored paths, and Java's pick still has the sim's best key. With
# the facing term off (until 2026-11-28): 566 pick first, 54 ties, 42 with a
# sim path above Java's stored ranks (the facing term, all of them)
CHOICE = {"pick first": 821, "of them: tie longer than the stored paths": 56}
# Under each merged rule alone (the old-record controls): the decisions whose
# stored ranks stop being Java's (the rank term the switch owns), and the
# rest; no pick that is not first
_TIE = "of them: tie longer than the stored paths"
CHOICE_MERGED = {
    "closing": ({"a stored rank not Java's": 797, "pick first": 24, _TIE: 2}, 0),
    "unmoved": ({"a stored rank not Java's": 717, "sim path above Java's stored ranks": 15,
                 "pick first": 89, _TIE: 18}, 0),
    "hot_spot": ({"a stored rank not Java's": 6, "pick first": 815, _TIE: 56}, 0),
    "hold": ({"a stored rank not Java's": 48, "sim path above Java's stored ranks": 2,
              "pick first": 771, _TIE: 55}, 0),
}
# Expected damage of every stored path, path fixture, unmoved decisions
# What test_expected_damage_on_four_boards compares of the path fixture's 727
# decisions: 379 unmoved decisions (7,313 stored paths; 376 / 7,253 until
# 2026-11-29, when the 3 Desert Mountain 2 decisions of a unit that has lost
# jump jets were dropped as "MP not Java's": jets are matched first now,
# _sim_lists); dropped: the RL unit moved or immobile, her unit already moved
# / a stale list, and in 35 MoveToContact decisions the 197 stored long-range
# paths that are not among her unit paths (this test scores the unit-path
# list; her long-range list: tests/test_princess_longrange.py; one decision
# keeps none)
FOUR_BOARD_FILTER = {"stored paths compared": 7313, "RL moved or immobile": 336,
                     "her unit moved / stale list": 11,
                     "stored MoveToContact paths not sim candidates": 197,
                     "no stored path a sim candidate": 1}
# Downtown 47: 25 + the 22 decisions with the RL UrbanMech in the depth-2
# (7, 8), a class of their own ("Downtown depth-2 water", exact only with its
# jump MP removed by hand) until the no-jump-from-depth-2-water rule merged
# test_scoring_memos_change_nothing: decisions and ranked paths compared
SCORING_MEMO_SAMPLE = {"unmoved": 33, "moved": 26, "paths": 17739}
EXPECTED_DAMAGE = {"Woodland": 188, "Desert": 121, "BattleForce": 23, "Downtown": 47}


def _herding():
    import tests.test_princess_herding as th
    return th


def _cands():
    import tests.test_princess_candidates as tc
    return tc


def _as_in_the_sim(d: dict, opp, rl) -> None:
    """The stored units as the live sim holds them: jump jets lost as Java's
    jump MP says (the reconstruction carries no jet damage), and the weapons
    of a destroyed location destroyed (``firing.py``: every weapon of a
    location that is destroyed; Java's observation marks a blown-off limb's
    weapons missing, not destroyed, and ``Mounted.isCrippled`` counts both).
    The same inference as ``test_princess_longrange._units``: only a location
    destroyed before this phase (internal structure -3, ARMOR_DESTROYED) is
    gone; a doomed one (-2, lost this phase) keeps its weapons ready until
    ``applyDamage``, as the sim holds a mount hit this phase."""
    from megamek_gym.sim.unit import Location
    th = _herding()
    th._match_jets(rl, d["rl"])
    th._match_jets(opp, d["opp"])
    for u, obs in ((opp, d["opp"]), (rl, d["rl"])):
        gone = {Location[a["location"]] for a in obs["armor"] if a["internal"] == -3}
        for i, w in enumerate(u.template.weapons):
            if w.location in gone:
                u.weapon_destroyed[i] = True
                if not u.weapon_mount_destroyed[i]:
                    # not isDestroyed in a destroyed location: missing, the
                    # limb blown off (reward.weapon_unusable reads blown_off)
                    u.blown_off_locs.add(w.location)


def _choice_cases(cases) -> tuple[dict, list]:
    """``TestAgainstJava.test_choice``'s comparison on *cases*: the counts,
    and the decisions whose every stored rank is Java's but whose Java pick
    is not first under the sim's order."""
    n, bad = Counter(), []
    for d, _opp, _rl, _ranked, packed, keys in cases:
        kk = dict(zip(packed, keys))
        if not all(kk[v][0] == rank for v, rank, _ in d["top"]):
            n["a stored rank not Java's"] += 1
            continue
        floor = d["top"][-1][1]
        stored = {t[0] for t in d["top"]}
        if any(k[0] > floor and v not in stored for v, k in zip(packed, keys)):
            n["sim path above Java's stored ranks"] += 1
            continue
        if len(d["top"]) == ps.TOP_RANKED and floor == d["top"][0][1]:
            n["of them: tie longer than the stored paths"] += 1
        if kk[d["java"]["best"]] != max(keys):
            bad.append(_herding()._ident(d))
            continue
        n["pick first"] += 1
    return dict(n), bad


def _sim_lists(d: dict, seat: bool = False):
    """``tests.test_princess_candidates._sim_lists`` with the stored units'
    jump jets matched to Java's jump MP first (``_match_jets``: the
    reconstruction carries no jet damage), so a decision of a unit that has
    lost jets is scored on Java's MP instead of being dropped. *seat*: the
    units at the elevation the live game holds them at (``tc._units``)."""
    th, tc = _herding(), _cands()
    g = tc._game(d["unit"], d["board"])
    opp, rl = tc._units(d, g.board if seat else None)
    th._match_jets(rl, d["rl"])
    th._match_jets(opp, d["opp"])
    was = tuple(d["rl_was"]) if d["rl_moved"] else None
    cands = pp.candidate_paths(opp, g.board, [rl], enemy_was=was)
    ranked = pp.validate_paths(cands, opp, g.board, (rl.x, rl.y),
                               others={(rl.x, rl.y): rl.template.tonnage}) or cands
    return opp, rl, cands, ranked


def _enemy_ends(rl, opp, board) -> set[tuple[int, int, int]]:
    """``Game._princess_context``: the RL unit's potential end positions."""
    return {(m["dest_x"], m["dest_y"], m["facing"]) for m in candidate_paths(rl, board, [opp])}


def _keys(d, opp, rl, ranked, g, anchor, ends):
    obs = princess_view(opp)
    keys = princess._order_keys(ranked, obs, princess_view(rl), g.board, g.board_hexes,
                                g.los_table, False, anchor, {(x, y) for x, y, _ in ends}, ends)
    return [ps.sim_path_key(m, opp, obs) for m in ranked], keys


@lru_cache(maxsize=1)
def _herding_filtered():
    """Unmoved-enemy decisions of the herding fixture the sim can score: Engaged,
    her unit at the start of its move, a logged heat map, her MP Java's (jump
    jets matched first, ``_sim_lists``), every
    stored ranked path among the sim's validated candidates; and the count of
    what is dropped, by reason (``HERDING_FILTER``)."""
    th, tc = _herding(), _cands()
    out, drop = [], Counter()
    for d in th._fixture()["decisions"]:
        if d["rl_moved"] or d["rl_immobile"]:
            drop["RL moved or immobile"] += 1
            continue
        if d["java"]["behavior"] != "Engaged":
            drop["not Engaged"] += 1
            continue
        if d["opp"]["mp_used"] > 0:
            drop["her unit already moved"] += 1
            continue
        if d["stale"]:
            drop["stale list"] += 1
            continue
        if not d.get("hm"):
            drop["no heat map"] += 1
            continue
        if th._skip(d):
            drop["fell (stored state is after her move)"] += 1
            continue
        opp, rl, _cands_, ranked = _sim_lists(d)
        if tc._mp(opp) != tc._java_mp(d):
            drop["MP not Java's"] += 1
            continue
        _as_in_the_sim(d, opp, rl)
        obs = princess_view(opp)
        if not all(t[0] in {ps.sim_path_key(m, opp, obs) for m in ranked} for t in d["top"]):
            drop["stored path not a sim candidate"] += 1
            continue
        g = tc._game(d["unit"], d["board"])
        anchor = th._map(d["hm"]).hot_spot((opp.x, opp.y))
        packed, keys = _keys(d, opp, rl, ranked, g, anchor, _enemy_ends(rl, opp, g.board))
        out.append((d, opp, rl, ranked, packed, keys))
    drop["kept"] = len(out)
    return out, drop


def _herding_cases():
    return _herding_filtered()[0]


@pytest.fixture
def _pre_merge_closing(monkeypatch):
    """Pre-merge Java records (T-208): Princess ranked them without the
    closing incentive and its square-up facing (T-214) and the unmoved-enemy
    discounts (T-332;
    ``tests/sim_validation/pre_merge.py``, T-350) until re-collected; the
    merged rule's difference: ``test_the_merged_closing_rule_differs``."""
    from tests.sim_validation.pre_merge import pre_merge_hot_spot, pre_merge_rules
    pre_merge_rules(monkeypatch, cover=False, jump_water=False, unmoved=True)
    pre_merge_hot_spot(monkeypatch)     # the direction bound (2026-12-16-port-small-terrain-terms)


@pytest.mark.usefixtures("_pre_merge_closing")
class TestAgainstJava:
    def test_the_merged_hot_spot_rule_differs(self, monkeypatch):
        """Under the merged Java's hot spot (the distance bound) the
        pre-merge records' anchors move: the ``hot_spot`` switch is
        load-bearing."""
        from tests.sim_validation.pre_merge import merged_hot_spot
        merged_hot_spot(monkeypatch)
        n, bad = _choice_cases(_herding_filtered.__wrapped__()[0])
        assert (n, len(bad)) == CHOICE_MERGED["hot_spot"]

    def test_ranks_on_the_herding_fixture(self):
        """Every stored ranked path of an unmoved-enemy decision: the sim's
        expected damage (her fire estimate: arc test on the area, range to its
        closest point, range 0 counting every weapon) and rank are Java's bit
        for bit (the facing term included: Java's ``Coords.direction`` and
        front-armor bias)."""
        th = _herding()
        n, units = Counter(), Counter()
        for d, opp, rl, ranked, packed, keys in _herding_cases():
            kk = dict(zip(packed, keys))
            for v, rank, dmg in d["top"]:
                assert kk[v][2] == dmg, (th._ident(d), v, kk[v], rank, dmg)
                assert kk[v][0] == rank, (th._ident(d), v, kk[v], rank, dmg)
            n["exact"] += 1
            units[th._ident(d)[:2]] += 1
        assert n == HERDING_UNMOVED
        assert len(units) == 9          # six Woodland mirrors, three Desert Mountain 2 units

    def test_herding_filter(self):
        """What the decision filter of the tests above drops, by reason."""
        assert _herding_filtered()[1] == HERDING_FILTER

    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        n, bad = _choice_cases(_herding_filtered.__wrapped__()[0])
        assert (n, len(bad)) == CHOICE_MERGED["closing"]

    def test_the_merged_unmoved_rule_differs(self, monkeypatch):
        """Under the merged Java's unmoved-enemy discounts (T-332)
        the pre-merge records no longer replay as pinned: the ``unmoved``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_unmoved
        merged_unmoved(monkeypatch)
        n, bad = _choice_cases(_herding_filtered.__wrapped__()[0])
        assert (n, len(bad)) == CHOICE_MERGED["unmoved"]

    def test_the_merged_hold_rule_differs(self, monkeypatch):
        """Under the merged Java's position-hold credit (T-331: a zero-hex
        path in contact earns its exchange) the pre-merge records no longer
        replay as pinned: the ``hold`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_hold
        merged_hold(monkeypatch)
        n, bad = _choice_cases(_herding_filtered.__wrapped__()[0])
        assert (n, len(bad)) == CHOICE_MERGED["hold"]

    def test_choice(self, cases=None):
        """Where every stored rank is Java's, Java's pick is first under the
        sim's order (up to a full tie: identity hash in that Java)."""
        n, bad = _choice_cases(_herding_cases() if cases is None else cases)
        assert bad == []
        assert n == CHOICE

    def test_scoring_memos_change_nothing(self, monkeypatch):
        """``_order_keys``' per-decision memos (armor bias, weapon damage by
        range, the area's range and line-of-fire by hex, one score per
        distinct end state) against ``score_move_parts`` without them
        (``cache=None``, area and physical context built per call): every
        ranked path of every 12th decision of the path fixture, the RL unit
        moved and unmoved, four boards -- the same floats. Under the merged
        rank (the closing incentive's memos included, T-214; the unmoved
        discounts' per-board cover labels, T-332)."""
        from tests.sim_validation.pre_merge import merged_closing, merged_unmoved
        merged_closing(monkeypatch)
        merged_unmoved(monkeypatch)
        tc = _cands()
        _meta, decs = tc._fixture()
        n = Counter()
        for d in decs[::12]:
            if d["opp"]["mp_used"] > 0 or d["stale"]:
                continue
            opp, rl, _cands_, ranked = _sim_lists(d)
            _as_in_the_sim(d, opp, rl)
            g = tc._game(d["unit"], d["board"])
            moved = bool(d["rl_moved"] or d["rl_immobile"])
            ends = None if moved else _enemy_ends(rl, opp, g.board)
            hexes = set() if moved else {(x, y) for x, y, _ in ends}
            uo, eo = princess_view(opp), princess_view(rl)
            for anchor in (None, (opp.x, opp.y)):
                keys = princess._order_keys(ranked, uo, eo, g.board, g.board_hexes, g.los_table,
                                            moved, anchor, hexes, ends)
                assert len(keys) == len(ranked)
                for m, k in zip(ranked, keys):
                    assert princess.score_move_parts(
                        m, uo, eo, g.board, g.board_hexes, g.los_table, moved, anchor,
                        hexes, ends) == (k[0], k[2]), (tc._ident(d), m["dest_x"], m["dest_y"])
            n["moved" if moved else "unmoved"] += 1
            n["paths"] += len(ranked)
        assert n == SCORING_MEMO_SAMPLE, n

    def test_expected_damage_on_four_boards(self):
        """Her own fire estimate on every stored ranked path of the path
        fixture's unmoved decisions (no herding input), BattleForce 2 and
        City (Downtown) included. On Downtown the RL UrbanMech stands in the
        depth-2 water hex (7, 8) in 22 decisions: Java gives a submerged mek
        no jump MP for movement, so its area is that hex alone; the sim does
        the same (``movement.jump_mp_with_terrain``), so those decisions are
        exact with the unit as it stands."""
        tc = _cands()
        _meta, decs = tc._fixture()
        n, drop = Counter(), Counter()
        for d in decs:
            if d["rl_moved"] or d["rl_immobile"]:
                drop["RL moved or immobile"] += 1
                continue
            if d["opp"]["mp_used"] > 0 or d["stale"]:
                drop["her unit moved / stale list"] += 1
                continue
            opp, rl, _cands_, ranked = _sim_lists(d)
            if tc._mp(opp) != tc._java_mp(d):
                drop["MP not Java's"] += 1
                continue
            _as_in_the_sim(d, opp, rl)
            g = tc._game(d["unit"], d["board"])
            obs = princess_view(opp)
            packed = {ps.sim_path_key(m, opp, obs) for m in ranked}
            top = [t for t in d["top"] if t[0] in packed]
            if len(top) < len(d["top"]):
                # MoveToContact's long-range paths (not unit paths): every
                # such decision is one
                assert d["java"]["behavior"] == "MoveToContact", tc._ident(d)
                drop["stored MoveToContact paths not sim candidates"] += len(d["top"]) - len(top)
            drop["stored paths compared"] += len(top)
            if not top:
                drop["no stored path a sim candidate"] += 1
                continue

            def exact() -> bool:
                p, keys = _keys(d, opp, rl, ranked, g, None, _enemy_ends(rl, opp, g.board))
                kk = dict(zip(p, keys))
                return all(kk[v][2] == dmg for v, _r, dmg in top)

            board = tc._SHORT[d["board"]]
            assert exact(), tc._ident(d)
            n[board] += 1
        assert n == EXPECTED_DAMAGE
        assert drop == FOUR_BOARD_FILTER, drop


class TestRules:
    def test_distance_and_translation_are_the_boards(self):
        """``java_distance`` / ``translated`` equal the board's tables on the
        board (they also take the off-board points the area works with)."""
        from megamek_gym.sim.board import BOARD as b
        for x1 in range(b.width):
            for y1 in range(b.height):
                for d in range(6):
                    nx, ny = b.neighbor_table[x1][y1][d]
                    if nx >= 0:
                        assert translated(x1, y1, d) == (nx, ny)
                for x2 in range(b.width):
                    for y2 in range(b.height):
                        assert java_distance(x1, y1, x2, y2) == b.hex_distance(x1, y1, x2, y2)

    def test_java_integer_division(self):
        """Intercepts truncate toward zero (Java ``/``), also for x < 0."""
        assert HexLine(-1, 4, 1).intercept == 4        # (-1 + 1) / 2 = 0
        assert HexLine(-3, 4, 1).intercept == 3        # (-3 + 1) / 2 = -1
        assert HexLine(-3, 4, 2).intercept == 5        # 4 - (-3 / 2) = 4 - (-1)
        assert translated(-1, 0, 1) == (0, 0)          # an odd column, as Coords.yInDir

    def test_area_contains_its_points(self):
        pts = [(3, 4), (6, 2), (8, 7), (5, 9), (2, 8)]
        a = ConvexBoardArea(pts)
        for x, y in pts:
            assert a.contains(x, y)
            assert a.closest_coords_to(x, y) == (x, y) and closest_range(a, x, y) == 0
        assert not a.contains(14, 2) and closest_range(a, 14, 2) > 0

    def test_no_area(self):
        """No potential position: Java's closest point is the hex itself
        (range 0) and ``judgeArea`` returns 0 (no fire credited)."""
        a = ConvexBoardArea()
        assert closest_range(a, 5, 5) == 0
        assert not any(in_my_los(a, 5, 5, f, True) for f in range(6))

    def test_single_hex_in_front(self):
        """One enemy hex two hexes ahead: in her arc at her facing and the
        two beside it (twisting), not with her back to it; without a torso
        twist (prone) the bounds narrow to one hexside each way."""
        a = ConvexBoardArea([(5, 3)])
        assert [in_my_los(a, 5, 5, f, True) for f in range(6)] == [True, True, False, False, False, True]
        assert in_my_los(a, 5, 5, 0, False)
        assert not any(in_my_los(a, 5, 5, f, False) for f in (2, 3, 4))

    def test_range_zero_counts_every_weapon(self):
        """Inside the area (range 0) every weapon counts (``RangeType``:
        RANGE_OUT only beyond long range); the AMS within one hex."""
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        u = Unit(template=UNIT_TEMPLATES["Hunchback HBK-4G"], entity_id=1, owner=0)
        obs = princess_view(u)
        assert princess._sum_weapon_damage(obs, 0) == princess._sum_weapon_damage(obs, 1) == 33
        p = Unit(template=UNIT_TEMPLATES["Preta C-PRT-O Invictus"], entity_id=2, owner=0)
        o = princess_view(p)
        base = princess._sum_weapon_damage(o, 2)
        assert princess._sum_weapon_damage(o, 0) == princess._sum_weapon_damage(o, 1) == base + 2
        p.ammo_remaining = [0 if ab.weapon_name == "AMS" else s
                            for ab, s in zip(p.template.ammo, p.ammo_remaining)]
        assert princess._sum_weapon_damage(princess_view(p), 1) == base
        p.ams_destroyed = True
        assert princess._sum_weapon_damage(princess_view(p), 1) == base

    def test_ams_ammo_is_usable_shots(self):
        """The AMS counts only with usable AMS ammunition (Java
        ``getTotalAmmoOfType``: 0 for a destroyed bin or one in a destroyed
        location), through the sim's own damage paths: a critical hit on the
        bin, and the bin's location (the Preta's left torso) destroyed by
        damage."""
        import random
        from megamek_gym.sim import firing
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit
        pre = UNIT_TEMPLATES["Preta C-PRT-O Invictus"]
        bin_i = next(i for i, ab in enumerate(pre.ammo) if ab.weapon_name == "AMS")
        assert pre.ammo[bin_i].location == Location.LT
        p = Unit(template=pre, entity_id=2, owner=0)
        base = princess._sum_weapon_damage(princess_view(p), 2)
        assert p.has_ams_ammo() and princess._sum_weapon_damage(princess_view(p), 1) == base + 2
        firing._apply_critical_choice(p, Location.LT, "ammo", bin_i, random.Random(0))
        assert p.ammo_slot_hit[bin_i] and not p.has_ams_ammo()
        assert princess_view(p)["ams_ammo"] is False
        q = Unit(template=pre, entity_id=3, owner=0)
        firing.apply_damage(q, Location.LT, 200, rng=random.Random(0))
        assert q.loc_destroyed[Location.LT] and not q.has_ams_ammo()
        assert princess._sum_weapon_damage(princess_view(q), 1) == princess._sum_weapon_damage(
            princess_view(q), 2)
        r = Unit(template=pre, entity_id=4, owner=0)      # the rule alone: full bin, flags set
        r.loc_destroyed[Location.LT] = True
        assert not r.has_ams_ammo()
        r.loc_destroyed[Location.LT] = False
        r.ammo_slot_hit[bin_i] = True
        assert not r.has_ams_ammo()

    def test_java_atan_is_fdlibm(self):
        """``firing.java_atan`` returns Java's ``Math.atan`` bit for bit
        (values printed by OpenJDK 17: ``Double.doubleToRawLongBits``); the
        first is the hex-direction quotient two columns, three rows apart,
        where the platform's atan is one ulp higher."""
        import struct
        from megamek_gym.sim.firing import java_atan
        f = lambda b: struct.unpack("<d", struct.pack("<q", b))[0]      # noqa: E731
        g = lambda v: struct.unpack("<q", struct.pack("<d", v))[0]      # noqa: E731
        for x, want in [(4603375528459645723, 4602891378046628708),
                        (4619997827386238592, 4609146699604088506),
                        (-4737960267857702192, -4737960267857702192),
                        (4645864324959675512, 4609741986472389935)]:
            assert g(java_atan(f(x))) == want

    def test_facing_direction_is_javas(self):
        """The facing term reads Java's ``Coords.direction`` (Math.round half
        up on fdlibm's atan): due west is 5 (the board's rounded bearing: 4),
        two columns right and three rows up is 0 (OpenJDK 17 on megamek
        ``ce1c938d5f``; the platform's atan: 1)."""
        from megamek_gym.sim.firing import java_hex_direction
        assert java_hex_direction(8, 10, 6, 10) == 5
        assert princess._hex_direction(8, 10, 6, 10) == 4
        for a in [(5, 6, 7, 3), (6, 7, 8, 4), (6, 5, 8, 2), (8, 11, 10, 8), (5, 12, 7, 9)]:
            assert java_hex_direction(*a) == 0
        assert princess._facing_diff(8, 10, 5, 6, 10) == 0
        assert princess._facing_diff(8, 10, 3, 6, 10) == 1

    def test_java_direction_hash(self):
        """``firing.java_hex_direction`` on every ordered pair of distinct
        hexes of a 32 x 34 board against Java's ``Coords.direction`` (OpenJDK
        17, megamek ``ce1c938d5f``), as one hash: ``h = h * 31 + direction``
        in Java ``long`` arithmetic from 0, loops x1, y1, x2, y2."""
        from megamek_gym.sim.firing import java_hex_direction
        h = 0
        for x1 in range(32):
            for y1 in range(34):
                for x2 in range(32):
                    for y2 in range(34):
                        if (x1, y1) != (x2, y2):
                            h = (h * 31 + java_hex_direction(x1, y1, x2, y2)) & 0xFFFFFFFFFFFFFFFF
        assert (h - (1 << 64) if h >= 1 << 63 else h) == -3304920309987269860

    def test_armor_bias_front_only_destroyed_minus_three(self):
        """``getBiasTowardsFacing`` sums ``getArmor(loc)``: the front armor,
        -3 (``ARMOR_DESTROYED``) for a destroyed or blown-off location."""
        def obs(*locs):
            return {"armor": [{"location": n, "armor": a, "rear_armor": r, "internal": i}
                              for n, a, r, i in locs]}
        assert princess._armor_bias(obs(("LT", 5, 0, 5), ("RT", 4, 9, 5))) == 1
        assert princess._armor_bias(obs(("LA", 0, 0, 0), ("RA", 0, 0, 3))) == -1
        assert princess._armor_bias(obs(("LA", 2, 0, 3), ("RA", 2, 0, 1))) == 0


class TestGameWiring:
    def test_context_is_the_enumerators_set(self):
        """``Game._princess_context`` for an unmoved RL unit: its potential
        end positions are its paths as her enumerator finds them."""
        from megamek_gym.sim.game import Game
        g = Game(rl_unit_name="Jenner JR7-D", opponent_unit_names="Jenner JR7-D")
        g.reset(seed=3)
        opp = g.opp_units[0]
        ctx = g._princess_context(opp, rl_has_moved=False)
        ends = _enemy_ends(g.rl_unit, opp, g.board)
        assert ctx["enemy_reachable_ends"] == ends
        assert ctx["enemy_reachable_hexes"] == {(x, y) for x, y, _ in ends}
        assert ctx["enemy_has_moved"] is False

    @pytest.mark.parametrize("unit,kw", [
        ("Jenner JR7-D", {}), ("Trebuchet TBT-5S", {}), ("UrbanMech UM-R60", {}),
        ("Jenner JR7-D", {"prone": True}), ("Locust LCT-1V", {"prone": True}),
        ("Trebuchet TBT-5S", {"gyro_hits": 2}),
        ("Jenner JR7-D", {"prone": True, "gyro_hits": 2}),
        ("Hunchback HBK-4G", {"gyro_hits": 1}),
    ])
    def test_end_states_are_candidate_paths_ends(self, unit, kw):
        """``candidate_end_states`` (what ``_princess_context`` reads) is the
        end-state set of ``candidate_paths``: standing, prone, with a damaged
        and a destroyed gyro, the other unit near (blocking / stacking) and
        far, on every start facing of a few hexes (default board: BattleForce
        2 -- pavement, water, a bridge)."""
        from megamek_gym.sim.game import Game
        from megamek_gym.sim.princess_paths import candidate_end_states
        g = Game(rl_unit_name=unit, opponent_unit_names=unit)
        g.reset(seed=5)
        rl, opp = g.rl_unit, g.opp_units[0]
        for k, v in kw.items():
            setattr(rl, k, v)
        n = 0
        for (x, y) in [(2, 2), (7, 8), (10, 11), (8, 5), (13, 14), (5, 12)]:
            for f in range(6):
                rl.x, rl.y, rl.facing = x, y, f
                for ox, oy in [(x + 1, y), (x + 2, y + 1), (0, 16)]:
                    if (ox, oy) == (x, y) or not (0 <= ox < g.board.width and 0 <= oy < g.board.height):
                        continue
                    opp.x, opp.y = ox, oy
                    want = _enemy_ends(rl, opp, g.board)
                    assert candidate_end_states(rl, g.board, [opp]) == want, (x, y, f, ox, oy)
                    assert candidate_end_states(rl, g.board, opp) == want
                    n += 1
        assert n == 6 * 6 * 3
        rl.shutdown = True
        if rl.immobile:
            assert candidate_end_states(rl, g.board, [opp]) == _enemy_ends(rl, opp, g.board)

    @pytest.mark.parametrize("seed", [0, 1])
    def test_select_is_rank_moves_first(self, seed):
        """The prebuilt area (``_order_keys``) and the one ``score_move_parts``
        builds from the hexes give the same keys."""
        from megamek_gym.sim.game import Game
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S")
        g.reset(seed=seed)
        opp = g.opp_units[0]
        ctx = g._princess_context(opp, rl_has_moved=False)
        moves = g._opponent_moves(opp, False)
        uo, eo = princess_view(opp), princess_view(g.rl_unit)
        keys = princess._order_keys(moves, uo, eo, g.board, g.board_hexes, g.los_table, False,
                                    ctx["friends_coords"], ctx["enemy_reachable_hexes"],
                                    ctx["enemy_reachable_ends"])
        for m, k in zip(moves[:40], keys):
            assert princess.score_move_parts(
                m, uo, eo, g.board, g.board_hexes, g.los_table, False, ctx["friends_coords"],
                ctx["enemy_reachable_hexes"], ctx["enemy_reachable_ends"]) == (k[0], k[2])
