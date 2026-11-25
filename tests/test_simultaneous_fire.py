"""Weapon fire is simultaneous (no JVM).

Java builds every weapon attack of the phase — to-hit number, to-hit roll,
ammunition — before it applies any damage (``TWGameManager``:
``resolveOnlyWeaponAttacks`` → ``assignAMS`` → ``handleAttacks``). The sim
resolved the RL unit's volley first and let the opponent fire with what was
left, until 2026-11-25. The Java comparison is ``tests/test_val_fire_exchange.py``;
these pin the rules on hand-built states.
See docs/experiments/2026-11-25-simultaneous-fire.md.
"""

import random

import pytest

from megamek_gym.sim import game_combat
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import (
    _apply_critical_choice,
    ams_active,
    assign_ams,
    declare_fire,
    resolve_volley,
)
from megamek_gym.sim.game import Game
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

HBK, PRETA, TBT, JR7D = ("Hunchback HBK-4G", "Preta C-PRT-O Invictus",
                         "Trebuchet TBT-5S", "Jenner JR7-D")


@pytest.fixture(scope="module")
def los():
    return LosTable(BOARD)


def _unit(name, eid, x, y, facing):
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=eid, owner=eid - 1)
    u.x, u.y, u.facing = x, y, facing
    return u


class _Sixes:
    """Every die a 6: every shot hits, every location roll is the head."""

    def randint(self, a, b):
        return b

    def choice(self, seq):
        return seq[0]


def _duel(rl=HBK, opp=HBK, rng=None, rl_first=True):
    game = Game(rl_unit_name=rl, opponent_unit_names=opp, rng=random.Random(1))
    game.reset()
    if rng is not None:
        game.rng = rng
    a, b = game.rl_unit, game.opp_units[0]
    a.x, a.y, a.facing = 8, 8, 0
    b.x, b.y, b.facing = 8, 6, 3
    for u in (a, b):
        u.prone = False
        u.movement_type, u.moved_hexes = "none", 0
    game.rl_moves_first = rl_first
    return game


class TestDestroyedUnitsStillFire:

    @pytest.mark.parametrize("rl_first", [True, False])
    def test_mutual_kill(self, rl_first):
        """Both units put every shot into the other's head: both are destroyed
        and the game is a draw, whichever volley is resolved first. (The sim
        used to resolve the RL volley and skip the dead opponent's: a win.)"""
        game = _duel(rng=_Sixes(), rl_first=rl_first)
        rl_res, opp_res = game._resolve_firing()
        assert game.rl_unit.destroyed and game.opp_units[0].destroyed
        assert all(h["hit"] for h in rl_res["hits"]) and rl_res["hits"]
        assert all(h["hit"] for h in opp_res[0]["hits"]) and opp_res[0]["hits"]
        assert game._check_game_end() and game.game_outcome == "DRAW"

    def test_roles_are_symmetric(self):
        """The same duel with the roles and the initiative swapped is the same
        fight: on one dice stream each unit ends in the state its counterpart
        ends in. Fails for any resolution that favours the RL side."""
        checked = 0
        for seed in range(60):
            g1 = _duel(rng=random.Random(seed), rl_first=True)
            g2 = _duel(rng=random.Random(seed), rl_first=False)
            # g2 is g1 seen from the other side: its RL unit stands where g1's
            # opponent stands
            a, b = g2.rl_unit, g2.opp_units[0]
            a.x, a.y, a.facing = 8, 6, 3
            b.x, b.y, b.facing = 8, 8, 0
            for g in (g1, g2):
                for u in (g.rl_unit, g.opp_units[0]):
                    for loc in Location:
                        u.armor[loc][0] = u.armor[loc][1] = 0
                        u.armor[loc][2] = min(u.armor[loc][2], 4)
                g._resolve_pending_psrs = lambda unit: []
                g._resolve_firing()
            pairs = ((g1.rl_unit, g2.opp_units[0]), (g1.opp_units[0], g2.rl_unit))
            for u1, u2 in pairs:
                assert u1.armor == u2.armor, seed
                assert u1.destroyed == u2.destroyed, seed
                assert u1.ammo_remaining == u2.ammo_remaining, seed
                assert u1.weapon_destroyed == u2.weapon_destroyed, seed
            checked += any(u.destroyed for u in (g1.rl_unit, g1.opp_units[0]))
        assert checked >= 20, "too few phases with a kill"

    def test_every_declared_attack_resolves(self):
        """Each unit's result lists every weapon of its plan, although the
        other volley destroyed it first."""
        for rl_first in (True, False):
            game = _duel(rng=_Sixes(), rl_first=rl_first)
            plans = [game._fire_plan(game.rl_unit, game.opp_units[0]),
                     game._fire_plan(game.opp_units[0], game.rl_unit)]
            game._fire_plans = {}
            rl_res, opp_res = game._resolve_firing()
            assert len(rl_res["hits"]) == len(plans[0].weapons) > 0
            assert len(opp_res[0]["hits"]) == len(plans[1].weapons) > 0
            assert rl_res["heat_generated"] > 0 and opp_res[0]["heat_generated"] > 0

    def test_resolution_order_follows_initiative(self, monkeypatch):
        """Attacks are resolved in the order of the firing turns: the side that
        lost initiative (moved first) first."""
        for rl_first in (True, False):
            game = _duel(rl_first=rl_first)
            order = []
            orig = game_combat.resolve_volley

            def spy(volley, board, rng=None, _orig=orig, _order=order):
                _order.append(volley.attacker.owner)
                return _orig(volley, board, rng)

            monkeypatch.setattr(game_combat, "resolve_volley", spy)
            game._resolve_firing()
            monkeypatch.setattr(game_combat, "resolve_volley", orig)
            assert order == ([0, 1] if rl_first else [1, 0])


class TestDeclarationFixesTheAttack:

    def test_weapon_and_location_lost_in_the_phase_still_fire(self, los):
        """A weapon hit by a critical, or on an arm shot off, earlier in the
        phase delivers the attack it declared (Java marks equipment hit in a
        phase destroyed when the phase ends)."""
        a, t = _unit(HBK, 1, 8, 8, 0), _unit(HBK, 2, 8, 6, 3)
        volley = declare_fire(a, t, BOARD, los, _Sixes())
        assert len(volley.shots) == len(a.template.weapons)
        for i in range(len(a.template.weapons)):
            a.weapon_destroyed[i] = True
        a.loc_destroyed[Location.RT] = a.loc_destroyed[Location.RA] = True
        a.sensor_hits = 2
        a.destroyed = True
        res = resolve_volley(volley, BOARD, _Sixes())
        assert [h["hit"] for h in res["hits"]] == [True] * len(a.template.weapons)
        assert res["total_damage"] > 0

    def test_to_hit_is_the_declared_one(self, los):
        """To-hit numbers are computed when the attacks are declared: sensor
        hits taken later in the phase do not raise them."""
        a, t = _unit(HBK, 1, 8, 8, 0), _unit(HBK, 2, 8, 6, 3)
        volley = declare_fire(a, t, BOARD, los, random.Random(0))
        tns = [s.tn for s in volley.shots]
        a.sensor_hits = 1
        a.shoulder_destroyed = [True, True]
        res = resolve_volley(volley, BOARD, random.Random(0))
        assert [h["tn"] for h in res["hits"]] == tns

    def test_declaration_does_no_damage(self, los):
        a, t = _unit(HBK, 1, 8, 8, 0), _unit(HBK, 2, 8, 6, 3)
        before = [list(v) for v in t.armor]
        volley = declare_fire(a, t, BOARD, los, _Sixes())
        assert t.armor == before and not t.destroyed
        assert volley.heat == sum(w.heat for w in a.template.weapons)

    def test_last_round_is_out_of_the_bin_before_the_bin_is_hit(self, los):
        """Ammunition is spent at declaration. A Hunchback firing its last
        AC/20 round has an empty bin when a critical lands on it later in the
        phase: no explosion (Java: AmmoWeaponHandler.useAmmo in the handler's
        constructor)."""
        a, t = _unit(HBK, 1, 8, 8, 0), _unit(HBK, 2, 8, 6, 3)
        a.ammo_remaining = [1, 0]
        ac = next(i for i, w in enumerate(a.template.weapons) if w.name == "AC/20")
        declare_fire(a, t, BOARD, los, _Sixes(), weapon_indices=[ac])
        assert a.ammo_remaining == [0, 0]
        _apply_critical_choice(a, a.template.ammo[0].location, "ammo", 0)
        assert not a.destroyed
        # ... while a bin that still holds its round explodes and removes the unit
        b = _unit(HBK, 3, 8, 8, 0)
        b.ammo_remaining = [1, 0]
        _apply_critical_choice(b, b.template.ammo[0].location, "ammo", 0)
        assert b.destroyed

    def test_a_dead_target_keeps_taking_hits(self, los):
        """Java applies every attack, also to a unit destroyed earlier in the
        phase: the rest of the volley is not skipped."""
        a, t = _unit(HBK, 1, 8, 8, 0), _unit(HBK, 2, 8, 6, 3)
        volley = declare_fire(a, t, BOARD, los, _Sixes())
        t.destroyed = True
        before = sum(sum(v) for v in t.armor)
        res = resolve_volley(volley, BOARD, random.Random(5))
        assert all(h["hit"] for h in res["hits"])
        assert sum(sum(v) for v in t.armor) < before


class TestAmsAssignment:
    """One anti-missile system engages one missile attack per phase (Java
    ``Entity.assignAMS``): the first of the hitting salvos with the highest
    expected damage whose attacker is in the system's arc."""

    def _salvos(self, los, attacker_at=(8, 6, 3), preta_facing=0):
        t = _unit(PRETA, 2, 8, 8, preta_facing)
        a = _unit(TBT, 1, *attacker_at)
        srms = [i for i, w in enumerate(a.template.weapons) if w.is_cluster]
        assert len(srms) == 2
        volley = declare_fire(a, t, BOARD, los, _Sixes(), weapon_indices=srms)
        assert len(volley.shots) == 2
        return a, t, volley

    def test_one_salvo_per_phase(self, los):
        a, t, volley = self._salvos(los)
        ams_before = sum(t.ammo_remaining)
        assign_ams([volley], BOARD)
        assert volley.ams_shot == 0
        res = resolve_volley(volley, BOARD, random.Random(2))
        assert [h["ams_engaged"] for h in res["hits"]] == [True, False]
        assert ams_before - sum(t.ammo_remaining) == 1
        assert res["defender_ams_heat"] == 1

    def test_only_a_salvo_that_hit(self, los):
        a, t, volley = self._salvos(los)
        volley.shots[0] = volley.shots[0]._replace(roll=2)     # first salvo misses
        assign_ams([volley], BOARD)
        assert volley.ams_shot == 1

    def test_not_outside_the_arc(self, los):
        """The Preta's AMS sits in its left torso (forward arc): a salvo from
        behind is not engaged, unless a torso twist brings the attacker in."""
        a, t, volley = self._salvos(los, attacker_at=(8, 11, 0))
        assert ams_active(t)
        assign_ams([volley], BOARD)
        assert volley.ams_shot is None
        a, t, volley = self._salvos(los, attacker_at=(10, 9, 5))
        assign_ams([volley], BOARD, twists={})
        unt = volley.ams_shot
        assign_ams([volley], BOARD, twists={t.entity_id: 1})
        assert (unt, volley.ams_shot) == (None, 0)

    def test_assigned_before_any_damage(self, los):
        """An AMS destroyed earlier in the phase still engages the salvo it was
        assigned to; one that was out of action before the phase does not."""
        a, t, volley = self._salvos(los)
        assign_ams([volley], BOARD)
        t.ams_destroyed = True
        res = resolve_volley(volley, BOARD, random.Random(2))
        assert res["hits"][0]["ams_engaged"]
        a, t, volley = self._salvos(los)
        t.ams_destroyed = True
        assign_ams([volley], BOARD)
        assert volley.ams_shot is None

    def test_one_engagement_across_attackers(self, los):
        """Two opponents' salvos at one AMS unit: one engagement in all."""
        t = _unit(PRETA, 3, 8, 8, 0)
        volleys = []
        for eid, pos in ((1, (8, 6, 3)), (2, (9, 6, 3))):
            a = _unit(JR7D, eid, *pos)
            srm = [i for i, w in enumerate(a.template.weapons) if w.is_cluster]
            volleys.append(declare_fire(a, t, BOARD, los, _Sixes(), weapon_indices=srm))
        assign_ams(volleys, BOARD)
        assert [v.ams_shot for v in volleys] == [0, None]
