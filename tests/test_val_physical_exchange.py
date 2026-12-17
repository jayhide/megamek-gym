"""Kick, punch and fall resolution against Java, on Java's dice.

Thirteen fixtures (``tests/sim_validation/physical_exchange.py``): the real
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

Two rules this replay found are ported and compared exactly here (no
classified differences left):

* a double punch resolves left arm first (``TWGameManager.resolvePhysicalAttack``,
  TWGameManager.java:28600-28607), and every physical attack's to-hit number,
  damage and to-hit roll are fixed before any resolves
  (``resolvePhysicalAttacks`` -> ``preTreatPhysicalAttack``,
  TWGameManager.java:11423-11446): ``melee.declare_physical_attack`` /
  ``resolve_declared_attack``;
* a limb blown off by a critical roll of 12 keeps its heat sinks dissipating
  (``Entity.destroyLocation(loc, true)`` marks the mounts missing, not hit,
  Entity.java:12518-12527 / 12548-12549; ``Mek.getHeatCapacity`` skips only
  destroyed or breached ones, Mek.java:1576): ``Unit.blown_off_sinks``.

Three more since 2026-12-08 (branch ``melee-parity``):

* a single punch draws two to-hit rolls, ``pr.roll`` then ``pr.rollRight``
  (``preTreatPhysicalAttack``, TWGameManager.java:28485, 28591), and resolves a
  left punch on the first, a right one on the second (:11613): the replay
  routes Java's roll to the arm's draw and an unused roll to the other
  (fixtures ``physical_punch_left`` / ``physical_punch_right``; the order in
  the stream itself is pinned in tests/test_physical_stream.py);
* each to-hit number is the one fixed at declaration: a double punch whose left
  arm knocks the pilot out resolves its right arm on Java's number, not on one
  with the immobile target's -4 (``physical_hunchback_ko``; the replay compares
  the number each attack resolves on);
* the engine's critical heat (5 per engine hit, ``Mek.getEngineCritHeat``,
  Mek.java:1453-1465) is added in the heat phase (``HeatResolver.resolveHeat``,
  HeatResolver.java:338), after the physical attacks, so an engine hit by a kick
  or punch heats the unit the same round: every unit's heat after the heat
  phase is compared with Java's next observation (``physical_engine_heat``: a
  prone Trebuchet with only its head and center torso left, kicked by a
  Jenner).

And an engine slot stays hittable after a third engine hit (``CriticalSlot.
isHittable``; ``physical_engine_slots``: the same Trebuchet with two engine
slots and its gyro destroyed on the server's copy, so a critical roll of 10+
on the center torso hits the engine twice).

Roles swapped (``TestRoleSwapped``): the same phases with Java's Princess unit
as the sim's RL unit, her attack declared through the RL physical API
(``Game.rl_physical_phase`` / ``resolve_physical_phase``), compared the same
way: the RL side's plumbing on Java's dice.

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
        # single punches with either arm (the fixtures' coverage floors ask for a
        # hit of each), heat after the heat phase, the round of an engine hit
        assert results["physical_punch_left"].attack_kinds["punch_left"] >= 1
        assert results["physical_punch_right"].attack_kinds["punch_right"] >= 1
        assert _total(results, "heat_compared") >= 20
        assert results["physical_engine_heat"].engine_hit_rounds >= 1


def test_double_punches_compared(results):
    """The double punches are replayed like every other attack (order, to-hit
    numbers fixed at declaration, what the first punch did before the second
    landed); the level-ground Hunchback game punches every round."""
    flat = results["physical_hunchback_flat"]
    print({n: (r.double_punches, r.double_both_hit, r.blown_off_sink_limbs)
           for n, r in results.items()})
    assert flat.double_punches >= 1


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


def _double_punch_right_first():
    """The order before 2026-11-30: right arm first."""
    from megamek_gym.sim import game_combat
    orig = game_combat.resolve_declared_attack

    def resolve(decl, *a, **kw):
        if decl["attack_type"] == "double_punch":
            decl = dict(decl, parts=decl["parts"][::-1])
        return orig(decl, *a, **kw)
    return _patched(game_combat, "resolve_declared_attack", resolve)


def _one_roll_per_punch():
    """The declaration before 2026-12-08: one 2d6 per arm that punches."""
    from megamek_gym.sim import game_combat, melee
    from megamek_gym.sim.firing import d6

    def declare(attacker, target, attack, rng, board=None):
        side = melee.determine_hit_side(attacker, target, board)
        parts = melee.attack_parts(attacker, target, attack["attack_type"],
                                   attack["arm_or_leg_idx"], board)
        for p in parts:
            p["roll"] = d6(2, rng)
        return {"attacker": attacker, "target": target, "attack_type": attack["attack_type"],
                "side": side, "parts": parts}
    return _patched(game_combat, "declare_physical_attack", declare)


@contextmanager
def _to_hit_at_resolution():
    """Each attack's to-hit number computed when it resolves (after the attacks
    before it), not at declaration. Installed when an attack resolves, inside
    the replay's own hook on ``_resolve_part`` (which compares the number)."""
    from megamek_gym.sim import game_combat, melee
    kick_tn, punch_tn = melee.compute_kick_tn, melee.compute_punch_tn
    orig = game_combat.resolve_declared_attack

    def resolve(decl, rng, board=None):
        hooked = melee._resolve_part

        def resolve_part(attacker, target, part, *a, **kw):
            fn = kick_tn if part["kind"] == "kick" else punch_tn
            part["tn"] = fn(attacker, target, part["idx"], board)
            return hooked(attacker, target, part, *a, **kw)
        melee._resolve_part = resolve_part
        try:
            return orig(decl, rng, board=board)
        finally:
            melee._resolve_part = hooked
    with _patched(game_combat, "resolve_declared_attack", resolve):
        yield


@contextmanager
def _engine_heat_at_firing():
    """The rule before 2026-12-08: the engine's heat added with the weapons'
    (``apply_heat`` in the firing phase), so a physical-phase engine hit heats
    the unit a round late."""
    from megamek_gym.sim import game_combat
    orig = game_combat.apply_heat

    def apply_heat(unit, heat):
        orig(unit, heat + (0 if unit.shutdown else 5 * unit.engine_hits))
    with _patched(game_combat, "apply_heat", apply_heat), \
            _patched(game_combat, "engine_crit_heat", lambda unit: 0):
        yield


@contextmanager
def _engine_heat_after_dissipation():
    """The engine's heat added after the heat phase dissipates instead of
    before (Java adds it to ``heatBuildup``, HeatResolver.java:338, and the
    buildup to the heat at :477, before dissipating): the Trebuchet of
    ``physical_engine_heat``, at heat 7 with 10 sinks, ends a round with one
    engine hit at 5 instead of 2 (at heat 10 the two orders agree)."""
    from megamek_gym.sim import game_combat, heat
    orig = game_combat.dissipate_heat

    def dissipate(unit, *a, **kw):
        orig(unit, *a, **kw)
        unit.heat += heat.engine_crit_heat(unit)
    with _patched(game_combat, "dissipate_heat", dissipate), \
            _patched(game_combat, "engine_crit_heat", lambda unit: 0):
        yield


@contextmanager
def _engine_slots_closed_at_three():
    """The rule undone: no engine slot in the critical pool once the unit has
    three engine hits (Java keeps an unhit engine slot hittable,
    ``CriticalSlot.isHittable``). Fails ``physical_engine_slots``, whose
    coverage floor asks for an engine hit after a third."""
    from megamek_gym.sim import firing
    orig = firing.critical_pool
    with _patched(firing, "critical_pool", lambda t, loc: [
            e for e in orig(t, loc) if not (e == ("system", "engine") and t.engine_hits >= 3)]):
        yield


@pytest.mark.parametrize("seeded, expect", [
    (_kick_damage_plus_one, "damage sim"),
    (_kick_table_never_punch, "sim table kick"),
    (_fall_onto_the_other_side, "fall"),
    (_piloting_base_plus_one, "base roll sim"),
    (_double_punch_right_first, "attack order sim"),
    (_one_roll_per_punch, "not used by the sim"),
    (_to_hit_at_resolution, "resolves on to-hit"),
    (_engine_heat_at_firing, "heat after the heat phase"),
    (_engine_heat_after_dissipation, "heat after the heat phase"),
    (_engine_slots_closed_at_three, "'Engine' (engine): no such slot in the sim's pool"),
], ids=["kick_damage", "kick_table", "fall_side", "piloting_base", "double_punch_order",
        "one_roll_per_punch", "to_hit_at_resolution", "engine_heat_at_firing",
        "engine_heat_after_dissipation", "engine_slots_closed_at_three"])
def test_seeded_error_is_caught(physical_traces, megamek_dir, seeded, expect):
    with seeded():
        out = _replay(physical_traces, megamek_dir)
    errors = [e for r in out.values() for e in r.errors]
    assert any(expect in e for e in errors), errors[:10]


def test_seeded_blown_off_sinks_lost_is_caught(physical_traces, megamek_dir):
    """The rule before 2026-11-30 (a blown-off limb's sinks destroyed) shows as
    a heat-capacity difference -- when a limb with sinks was blown off in this
    session's games (about one game in ten: Princess's games differ run to
    run, so no coverage floor asks for it; the rule is pinned without a JVM in
    test_damage_resolution.py::TestBlownOff)."""
    from megamek_gym.sim import firing
    out = _replay(physical_traces, megamek_dir)
    if not sum(r.blown_off_sink_limbs for r in out.values()):
        pytest.skip("no limb with heat sinks blown off in this session's games")
    orig = firing._destroy_location

    def destroy(target, loc):
        orig(target, loc)
        target.heat_sinks_destroyed += target.blown_off_sinks.pop(loc, 0)
    with _patched(firing, "_destroy_location", destroy):
        out = _replay(physical_traces, megamek_dir)
    errors = [e for r in out.values() for e in r.errors]
    assert any("heat capacity sim" in e for e in errors), errors[:10]


def test_seeded_blow_off_is_caught(physical_traces, megamek_dir):
    """Seeded error: no limb ever blown off on a 12. Every Java
    ``<loc>_blown_off`` record's outcome is compared with Java's rule
    (``fire_exchange.java_blows_limb_off``); with the rule broken the roll
    whose limb Java blew off differs (when this session's games have one:
    Princess's games differ run to run; tests/test_physical_replay_games.py
    pins it on 211 stored games)."""
    from megamek_gym.sim import firing
    out = _replay(physical_traces, megamek_dir)
    if not sum(r.blown_off_checked for r in out.values()):
        pytest.skip("no critical roll of 12 on a limb in this session's games")
    with _patched(firing, "limb_blows_off", lambda t, loc: False):
        out = _replay(physical_traces, megamek_dir)
    errors = [e for r in out.values() for e in r.errors]
    assert any("Java's rule blows the limb off" in e for e in errors), errors[:10]


# ---------------------------------------------------------------------------
# Roles swapped: Java's Princess attack declared by the sim's RL unit
# ---------------------------------------------------------------------------

def _replay_swapped(traces, megamek_dir):
    return {name: validate_physical_trace(trace, fixture_board(megamek_dir, name), swap=True)
            for name, trace in traces.items()}


@pytest.fixture(scope="module")
def swapped(physical_traces, megamek_dir):
    out = _replay_swapped(physical_traces, megamek_dir)
    for name, res in out.items():
        print(f"\nswapped {name}: {res.summary()}; RL declarations {res.rl_declared}, "
              f"two-unit roll phases {res.psr_order_phases}")
    return out


class TestRoleSwapped:
    """The same Java phases with the roles swapped (physical_exchange module
    docstring): Java's Princess unit is the sim's RL unit, its attack the RL
    declaration through ``rl_physical_phase`` / ``resolve_physical_phase``, on
    Java's dice; both units must end in Java's next observation's state, every
    roll used, the piloting rolls in Java's order. Pins the RL side's plumbing,
    not an RL decision Java made."""

    @pytest.mark.parametrize("name", list(PHYSICAL_FIXTURES))
    def test_rl_declaration_resolves_as_in_java(self, swapped, name):
        res = swapped[name]
        assert res.rounds >= 1, f"no physical phase replayed ({res.skipped})"
        assert res.rl_declared == res.rounds
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    def test_coverage(self, swapped, results):
        """As many phases, attacks and states as the unswapped replay; kicks, a
        punch, the kicked unit's roll and a fall among them."""
        for attr in ("rounds", "physical", "physical_hits", "states_compared", "falls"):
            assert _total(swapped, attr) == _total(results, attr), attr
        kinds, psr = {}, {}
        for r in swapped.values():
            for k, v in r.attack_kinds.items():
                kinds[k] = kinds.get(k, 0) + v
            for k, v in r.psr_kinds.items():
                psr[k] = psr.get(k, 0) + v
        # no fixture phase has two units rolling (a kick forces one unit's roll):
        # the order between units is compared but not exercised
        print(kinds, psr, _total(swapped, "psr_order_phases"))
        assert sum(v for k, v in kinds.items() if k.startswith("kick")) >= 15
        assert sum(v for k, v in kinds.items() if k.startswith("punch")) >= 3
        assert psr.get("kicked", 0) >= 3 and _total(swapped, "falls") >= 2


def _rl_declares_the_other_limb():
    """The RL unit's declaration resolved with the other arm / leg."""
    from megamek_gym.sim.game_combat import CombatPhaseMixin
    orig = CombatPhaseMixin.resolve_physical_phase

    def resolve(self, phase, decl):
        if decl is not None and decl["attack_type"] in ("kick", "punch"):
            other = dict(decl, arm_or_leg_idx=1 - decl["arm_or_leg_idx"])
            keys = [(o["attack_type"], o["arm_or_leg_idx"]) for o in phase.options]
            if (other["attack_type"], other["arm_or_leg_idx"]) in keys:
                decl = other
        return orig(self, phase, decl)
    return _patched(CombatPhaseMixin, "resolve_physical_phase", resolve)


@pytest.mark.parametrize("seeded, expect", [
    (_kick_damage_plus_one, "damage sim"),
    (_rl_declares_the_other_limb, "Java did not make"),
    (_piloting_base_plus_one, "base roll sim"),
], ids=["kick_damage", "other_limb", "piloting_base"])
def test_swapped_seeded_error_is_caught(physical_traces, megamek_dir, seeded, expect):
    with seeded():
        out = _replay_swapped(physical_traces, megamek_dir)
    errors = [e for r in out.values() for e in r.errors]
    assert any(expect in e for e in errors), errors[:10]
