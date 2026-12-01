"""Kick, punch and fall resolution against Java, on Java's dice.

Eight fixtures (``tests/sim_validation/physical_exchange.py``): the real
Princess, every weapon destroyed, kicks and punches an RL unit that stands
still with thin armor -- on level ground, one level down from a hilltop and
into a pit (kicks on the punch table, ``KickAttackAction.java:337-343``), and
at a unit down for good (the full-body table); Jenner, Hunchback, Preta and
Trebuchet attackers. Every physical phase is rebuilt in the sim and
``Game._resolve_physical()`` runs with Java's attack on the dice Java rolled:
to-hit numbers, hit or miss, damage, hit table, side and location of every
hit, the critical rolls and the slots they destroyed, the end-of-phase
piloting rolls (the kicked unit's, the missed kick's, a leg lost), the fall
(direction, side, 5-point groups, its critical rolls, the roll to avoid pilot
damage, consciousness rolls) and the state of both units in Java's next
observation must be Java's, with every recorded roll used and none invented.

Two differences from Java, each with its cause, are classified by the replay
(``PhysicalResult.known``) and pinned without a JVM as strict xfails:

* ``double_punch_order``: Java resolves both punches left arm first
  (``TWGameManager.resolvePhysicalAttack``, TWGameManager.java:28600-28607);
  the sim right arm first (``melee._resolve_double_punch``: ``for arm_idx in
  (0, 1)``, 0 = right). With both punches landing the second one meets a
  different target (a location the first destroyed, a limb blown off). Filed
  with it, since only a double punch shows it in 1v1: Java fixes every physical
  attack's to-hit number, roll and damage before resolving any
  (``preTreatPhysicalAttack``, TWGameManager.java:11423-11446); the sim
  computes the second punch's to-hit after the first one's damage (a pilot
  knocked out by it: -4).
* ``blown_off_heat_sinks``: a limb blown off by a critical roll of 12 keeps
  its heat sinks dissipating in Java (``Entity.destroyLocation(loc, true)``
  marks the mounts missing, not hit, Entity.java:12518-12527 / 12548-12549;
  ``Mek.getHeatCapacity`` skips only destroyed or breached ones, Mek.java:1576;
  the heat phase reads it, HeatResolver.java:480); the sim removes them with
  the location (``firing._destroy_location``).

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_physical_exchange.py -v
"""

from contextlib import contextmanager

import pytest

from tests.sim_validation.physical_exchange import (
    PHYSICAL_FIXTURES, fixture_board, validate_physical_trace,
)

pytestmark = pytest.mark.validation


def _replay(traces, megamek_dir):
    return {name: validate_physical_trace(trace, fixture_board(megamek_dir, name))
            for name, trace in traces.items()}


@pytest.fixture(scope="module")
def results(physical_traces, megamek_dir):
    out = _replay(physical_traces, megamek_dir)
    for name, res in out.items():
        print(f"\n{name}: {res.summary()}")
    return out


def _total(results, attr):
    return sum(getattr(r, attr) for r in results.values())


class TestPhysicalExchange:

    @pytest.mark.parametrize("name", list(PHYSICAL_FIXTURES))
    def test_phase_resolves_as_in_java(self, results, name):
        """Every replayed physical phase ends in Java's state, roll for roll
        (differences with a known cause are in ``known``, pinned below)."""
        res = results[name]
        assert res.rounds >= 1, f"no physical phase replayed ({res.skipped})"
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    def test_coverage(self, results):
        """The fixtures hold what the rules are about (floors well under what a
        game set gives: Princess's games differ run to run)."""
        tables, kinds, psr = {}, {}, {}
        for r in results.values():
            for k, v in r.tables.items():
                tables[k] = tables.get(k, 0) + v
            for k, v in r.attack_kinds.items():
                kinds[k] = kinds.get(k, 0) + v
            for k, v in r.psr_kinds.items():
                psr[k] = psr.get(k, 0) + v
        print(tables, kinds, psr)
        assert _total(results, "rounds") >= 25
        assert _total(results, "physical") >= 35
        assert _total(results, "physical_hits") >= 20
        assert _total(results, "crit_rolls") >= 20
        assert _total(results, "states_compared") >= 40
        assert _total(results, "falls") >= 2 and _total(results, "pilot_avoid") >= 2
        assert _total(results, "fall_groups") >= 2
        # kicks down one level on the punch table, kicks on the kick table and
        # at a prone target on the full-body table, punches on the punch table
        assert tables.get(("kick", "punch", "front"), 0) + tables.get(("kick", "punch", "left"), 0) \
            + tables.get(("kick", "punch", "right"), 0) + tables.get(("kick", "punch", "rear"), 0) >= 3
        assert sum(v for (a, t, _), v in tables.items() if (a, t) == ("kick", "normal")) >= 3
        assert sum(v for (a, t, _), v in tables.items() if (a, t) == ("punch", "punch")) >= 3
        assert sum(v for k, v in kinds.items() if k.startswith("kick")) >= 15
        # the kicked unit's piloting roll
        assert psr.get("kicked", 0) >= 3, psr
        # Princess's spot action seen in the reports where she declared first
        assert _total(results, "spot_checked") >= 5


def test_known_differences(results):
    """The known differences are classified, not hidden: each message carries
    its key (``PhysicalResult.known``; a round whose two punches both landed
    files what follows from the order under ``double_punch_order``). Both are
    pinned without a JVM as strict xfails (``test_melee.py::TestDoublePunchOrder``,
    ``test_damage_resolution.py::TestBlownOff::test_blown_off_leg_keeps_its_heat_sinks``);
    a fix makes those pass and empties these lists. The double punch shows in
    the level-ground Hunchback game, which punches every round."""
    for name, r in results.items():
        for key, msgs in r.known.items():
            print(name, key, len(msgs), msgs[:3])
    assert set(k for r in results.values() for k in r.known) <= {
        "double_punch_order", "blown_off_heat_sinks"}
    assert results["physical_hunchback_flat"].known.get("double_punch_order")


# ---------------------------------------------------------------------------
# Seeded errors: the replay notices a sim that is off by one rule
# ---------------------------------------------------------------------------

@contextmanager
def _patched(obj, attr, value):
    old = getattr(obj, attr)
    setattr(obj, attr, value)
    try:
        yield
    finally:
        setattr(obj, attr, old)


def _kick_damage_plus_one():
    from megamek_gym.sim import melee
    orig = melee.kick_damage
    return _patched(melee, "kick_damage", lambda *a, **kw: orig(*a, **kw) + 1)


def _kick_table_never_punch():
    """Kicks one level down back on the kick table (the rule before 2026-11-25)."""
    from megamek_gym.sim import melee
    orig = melee.physical_hit_table

    def table(attack_type, attacker, target, board=None):
        t = orig(attack_type, attacker, target, board)
        return "kick" if (attack_type, t) == ("kick", "punch") else t
    return _patched(melee, "physical_hit_table", table)


def _fall_onto_the_other_side():
    from megamek_gym.sim.game_psr import PsrMixin
    orig = PsrMixin._fall_facing_and_damage
    flip = {"front": "rear", "rear": "front", "left": "right", "right": "left"}

    def fall(self, unit, fall_height, water_depth=0):
        damage, side = orig(self, unit, fall_height, water_depth)
        return damage, flip[side]
    return _patched(PsrMixin, "_fall_facing_and_damage", fall)


def _piloting_base_plus_one():
    from megamek_gym.sim.unit import Unit
    orig = Unit.base_piloting_target
    return _patched(Unit, "base_piloting_target", lambda self: orig(self) + 1)


@pytest.mark.parametrize("seeded, expect", [
    (_kick_damage_plus_one, "damage sim"),
    (_kick_table_never_punch, "sim table kick"),
    (_fall_onto_the_other_side, "fall"),
    (_piloting_base_plus_one, "base roll sim"),
], ids=["kick_damage", "kick_table", "fall_side", "piloting_base"])
def test_seeded_error_is_caught(physical_traces, megamek_dir, seeded, expect):
    with seeded():
        out = _replay(physical_traces, megamek_dir)
    errors = [e for r in out.values() for e in r.errors]
    assert any(expect in e for e in errors), errors[:10]
