"""Princess's position-hold credit (``megamek_gym/sim/princess_hold.py``,
T-331), no JVM.

Java's values on the stored decisions are pinned by
``tests/test_princess_rank_terms.py`` (``positionHoldMod``,
``positionQuality``, ``rlHeatSinkBoost``, ``rlHeatSinkHex``): there the
heat-sink boost is 1 on every stored path (no heat-limited unit stood still in
water within contact range). The boost's ``DamageProfile`` arithmetic is pinned
here on hand cases restated from Java's source (DamageProfile.java,
BasicPathRanker.java:2447-2476; a live comparison is TODO.md T-470).
"""
from __future__ import annotations

import pytest

from megamek_gym.sim import princess_hold as H
from megamek_gym.sim.princess import odds_above
from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

HBK, JENNER, TREB = "Hunchback HBK-4G", "Jenner JR7-D", "Trebuchet TBT-5S"


class _Board:
    """The two board reads of the boost: water depth and a bridge deck."""

    def __init__(self, water=None, bridge=()):
        self.water, self.bridge = water or {}, set(bridge)

    def water_depth(self, x, y):
        return self.water.get((x, y), 0)

    def on_bridge_deck(self, x, y):
        return (x, y) in self.bridge


def _view(name, x=5, y=5, prone=False):
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=1, owner=1)
    u.x, u.y, u.facing, u.prone = x, y, 0, prone
    return u, princess_view(u)


def _p(n):
    return odds_above(n) / 100.0


class TestProfile:
    def test_cluster_expectation(self):
        # the 4-rack row weighted by 2d6: 95 / 36
        assert H.expected_cluster_hits(4) == 95 / 36.0
        assert H.expected_cluster_hits(1) == 1.0

    def test_hunchback_heat_limited_dry(self):
        """Range 3, 13 sinks: AC/20 (7), two medium lasers (3 each) fit, the
        small laser (long bracket, 1 heat, the lowest damage per heat) not."""
        _, obs = _view(HBK)
        ac, ml = 20 * _p(4), 5 * _p(4)
        assert H.sustained_damage(obs, 3, 13) == ac + ml + ml
        assert H.sustained_damage(obs, 3, 17) == ac + ml + ml + 3 * _p(8)

    def test_order_by_damage_per_heat(self):
        """Range 1, 13 sinks: the small laser (3 per heat) first, then AC/20,
        one medium laser; the second no longer fits."""
        _, obs = _view(HBK)
        assert H.sustained_damage(obs, 1, 13) == 3 * _p(4) + 20 * _p(4) + 5 * _p(4)

    def test_beyond_reach_and_dead_weapons(self):
        u, obs = _view(HBK)
        assert H.sustained_damage(obs, 10, 13) == 0.0
        u.weapon_mount_destroyed[0] = True          # the AC/20 is out of the profile
        obs = princess_view(u)
        assert H.sustained_damage(obs, 3, 13) == 5 * _p(4) + 5 * _p(4) + 3 * _p(8)

    def test_jenner_cluster_and_heat(self):
        """Four medium lasers (3 heat) and an SRM 4 (3 heat), 10 sinks at
        range 3: the rack (2 x 95/36 x P) beats a laser per heat; two lasers
        fit after it."""
        _, obs = _view(JENNER)
        srm = 95 / 36.0 * 2 * _p(4)
        ml = 5 * _p(4)
        assert H.sustained_damage(obs, 3, 10) == srm + ml + ml


class TestBoost:
    def test_dry_hex_is_one(self):
        _, obs = _view(HBK)
        assert H.heat_sink_sustain_boost(obs, _Board(), 5, 5, 3) == 1.0

    def test_depth_one_leg_sinks(self):
        """Standing in depth 1: the four leg sinks (Mek.sinksUnderwater)."""
        _, obs = _view(HBK)
        b = _Board({(5, 5): 1})
        assert H.water_heat_capacity(obs, b) == 17
        dry = 20 * _p(4) + 5 * _p(4) + 5 * _p(4)
        assert H.heat_sink_sustain_boost(obs, b, 5, 5, 3) == (dry + 3 * _p(8)) / dry

    def test_deep_or_prone_all_sinks_capped_at_six(self):
        _, obs = _view(JENNER)
        assert H.water_heat_capacity(obs, _Board({(5, 5): 2})) == 16
        _, prone = _view(JENNER, prone=True)
        assert H.water_heat_capacity(prone, _Board({(5, 5): 1})) == 16

    def test_bridge_deck_is_dry(self):
        _, obs = _view(HBK)
        b = _Board({(5, 5): 1}, bridge={(5, 5)})
        assert H.water_heat_capacity(obs, b) == 13
        assert H.heat_sink_sustain_boost(obs, b, 5, 5, 3) == 1.0

    def test_cool_unit_is_one(self):
        _, obs = _view(TREB)                      # 17 heat of weapons, 18 sinks
        assert H.heat_sink_sustain_boost(obs, _Board({(5, 5): 2}), 5, 5, 3) == 1.0

    def test_range_floor_one(self):
        _, obs = _view(HBK)
        b = _Board({(5, 5): 1})
        assert H.heat_sink_sustain_boost(obs, b, 5, 5, 0) == H.heat_sink_sustain_boost(obs, b, 5, 5, 1)


class TestCredit:
    MOVE = {"dest_x": 5, "dest_y": 5, "hexes_moved": 0}

    def _credit(self, quality_dmg, taken=0.0, defend=False, dist=5, move=None, aggression=2.5):
        _, obs = _view(TREB)
        return H.position_hold_credit(move or self.MOVE, obs, _Board(), dist, 1.0, quality_dmg,
                                      taken, defend, aggression)

    def test_caps_by_posture(self):
        assert self._credit(10.0) == (0.4 * 10.0 + 5.0, 10.0, 1.0)
        assert self._credit(10.0, defend=True) == (0.8 * 10.0 + 5.0, 10.0, 1.0)

    def test_quality_capped_at_a_turn_of_advance(self):
        assert self._credit(100.0, defend=True)[0] == 0.8 * 37.5 + 5.0
        # the final clamp at low aggression: the margin would overtake it
        assert self._credit(100.0, defend=True, aggression=0.25)[0] == 15.0 * 0.25

    def test_no_credit_for_a_losing_exchange(self):
        assert self._credit(3.0, taken=3.0) == (0.0, 0.0, 1.0)
        assert self._credit(3.0, taken=4.0) == (0.0, -1.0, 1.0)

    def test_gates(self):
        moved = dict(self.MOVE, hexes_moved=1)
        assert self._credit(10.0, move=moved) == (0.0, 0.0, None)
        assert self._credit(10.0, dist=16) == (0.0, 0.0, None)
        assert self._credit(10.0, dist=15)[0] > 0


def test_view_carries_the_profile_inputs():
    u, obs = _view(HBK)
    assert (obs["gunnery"], obs["heat_capacity"], obs["water_bonus_1"], obs["water_bonus_deep"]) == (4, 13, 4, 6)
    assert [w["heat"] for w in obs["weapons"]] == [7, 3, 3, 1]
    _, j = _view(JENNER)
    srm = [w for w in j["weapons"] if "cluster_size" in w]
    assert [(w["cluster_size"], w["per_missile"]) for w in srm] == [(4, 2)]


@pytest.mark.parametrize("name", sorted(UNIT_TEMPLATES))
def test_every_unit_profiles(name):
    """Every sim unit's weapons resolve (no missing field) at every range."""
    _, obs = _view(name)
    for r in range(0, 25):
        assert H.sustained_damage(obs, r, obs["heat_capacity"]) >= 0.0
