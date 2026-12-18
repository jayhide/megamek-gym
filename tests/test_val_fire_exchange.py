"""Weapon-fire resolution of whole firing phases against Java, on Java's dice.

The pinned dual-bot duels of ``FIRE_EXCHANGE_FIXTURES`` (both units hold their hex and fire with Princess's
fire control). Every firing phase is rebuilt in the sim and
``Game._resolve_firing()`` runs on the dice Java rolled; to-hit numbers, hit
locations, missiles per salvo, armor / structure / ammunition / lost weapons of
both units and which unit is destroyed must then equal Java's, with every
recorded roll used and none invented. See
``tests/sim_validation/fire_exchange.py`` and
``docs/experiments/2026-11-25-simultaneous-fire.md``.

What this pins (all found or fixed 2026-11-25):

* **simultaneous fire**: a unit destroyed, or stripped of weapons, by the volley
  resolved first still lands everything it declared; attacks are resolved in
  the order of the firing turns;
* one AMS engagement per phase;
* through-armor criticals are a roll, made whether or not the armor holds;
* SRMs land missile by missile;
* a limb is blown off on a critical roll of 12;
* leg hits on a unit behind partial cover strike the cover;
* the hit table follows Java's attack-direction arcs, and exactly between two
  tables the defender's side of the line (``TestHitTableBoundary``: seven more
  duels, a Locust firing at a Hunchback that turns through the four boundary
  facings; woods on one side, a hill on one side, the board edge, open ground);
* nothing transfers out of a destroyed head; a head blown off by a critical
  roll of 12 (``TestHeadBlownOff``, T-204: two duels with no head armor);
* critical hits rolled on a location whose slots were all destroyed in earlier
  phases, or that never had one, land in the next location inward
  (``TestCriticalTransfer``: two duels against a Hunchback with dry bins in
  its left torso, their slots destroyed by injection, one between Locusts,
  whose side torsos are empty);
* an ammunition explosion skips the armor, goes inward unless CASE holds it,
  and its structure damage counts toward the phase's 20 (``TestAmmoExplosion``,
  T-011: a one-round AC/20 bin, a Preta's AMS bin behind CASE; seeded errors).

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_fire_exchange.py -v
"""

from contextlib import contextmanager

import pytest

from tests.sim_validation.fire_exchange import BOUNDARY_FIXTURES, FIRE_EXCHANGE_FIXTURES

pytestmark = pytest.mark.validation

# the fixtures' ammunition explosions (pinned seeds; 7 measured 2026-12-15: glass
# Hunchback 1, thin Hunchback 3, thin Preta-Jenner 1, one-round bin 1, Preta CASE 1)
EXPLOSIONS_FLOOR = 7


@pytest.fixture(scope="module")
def results(fire_exchange_traces):
    from megamek_gym.sim.board import BOARD
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    out = {}
    for name, trace in fire_exchange_traces.items():
        out[name] = validate_fire_exchange_trace(trace, BOARD)
        print(f"\n{name}: {out[name].summary()}")
    return out


class TestFireExchange:

    @pytest.mark.parametrize("name", list(FIRE_EXCHANGE_FIXTURES))
    def test_phase_resolves_as_in_java(self, results, name):
        """Every replayed firing phase ends in Java's state, roll for roll."""
        res = results[name]
        assert res.phases >= 1, f"no firing phase replayed ({res.skipped})"
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    def test_coverage(self, results):
        """The fixtures contain what the rules are about (pinned seeds)."""
        total = lambda attr: sum(getattr(r, attr) for r in results.values())  # noqa: E731
        assert total("phases") >= 25
        assert total("units_compared") >= 35
        # Simultaneity
        assert total("mutual_kills") >= 3
        assert total("dead_unit_hits") >= 8, "no hits landed by a unit destroyed earlier in the phase"
        assert total("lost_weapon_hits") >= 8, "no hits by a weapon destroyed earlier in the phase"
        assert total("order_checked") >= 15
        # Damage resolution
        assert total("tac_rolls") >= 4
        assert total("blown_off") >= 1
        # each 12 on a limb: the sim's outcome against Java's rule
        # (fire_exchange.java_blows_limb_off; test_seeded_blow_off_is_caught)
        assert total("blown_off_checked") >= 1
        assert total("nested_rolls") >= 2
        # Java's ammunition explosions, each replayed by the sim's own
        # (firing.apply_damage(.., ammo_explosion=True)) with the rolls inside
        assert total("explosions") >= EXPLOSIONS_FLOOR, total("explosions")
        assert total("cover_leg_hits") >= 2
        assert total("ams_phases") >= 10 and total("multi_salvo_ams") >= 4
        sides = {}
        for r in results.values():
            for k, v in r.sides.items():
                sides[k] = sides.get(k, 0) + v
        assert sides.get("front", 0) >= 100 and sides.get("left", 0) >= 3, sides

    def test_every_declared_shot_is_compared(self, results):
        """T-017: the (weapon, location, to-hit number) of every declared shot,
        hits and misses, against Java's plan (``fire_exchange.java_declared``;
        ``test_phase_resolves_as_in_java`` holds them equal). None unchecked:
        the game-ending round's second report is on the terminal observation
        (``opponent_firing_report``, megamek ``rl-terminal-both-reports``; 49
        shots of 11 duels went unchecked without it,
        docs/experiments/2026-12-16-jumped-target-tohit.md)."""
        total = lambda attr: sum(getattr(r, attr) for r in results.values())  # noqa: E731
        assert total("declared_checked") >= 407
        assert total("declared_misses") >= 139
        assert total("declared_unchecked") == 0
        # a prone Trebuchet's plan uses both arms: an arm weapon declared after
        # any earlier one in the other arm is impossible when Java resolves it
        # (Compute.getProneMods -> isFiringFromArmAlready, Compute.java:2582-2586,
        # 2611-2631: every earlier declared attack counts, fired or not).
        # psr_ct3_trebuchet_gyro, entity 2's round-8 plan LA Medium Laser, RA
        # Medium Laser x2, LA SRM 6: the two right lasers and the left SRM 6
        # (3; 2 under the validator's former first-arm rule, which fired the
        # SRM 6: T-934, docs/experiments/2026-12-17-prone-arm-fire.md, Java's
        # heat 0 there); psr_bare_trebuchet_b (seed 3) has none on the new
        # Java's dice
        assert results["psr_ct3_trebuchet_gyro"].declared_impossible == 3
        # the roll log's hits of units with a report: their numbers equal the telemetry's
        assert total("telemetry_checked") >= 253


def test_seeded_blow_off_is_caught(fire_exchange_traces):
    """Seeded error: no limb ever blown off on a 12 -- every compared roll's
    outcome differs from Java's rule (the comparison of Java's
    ``<loc>_blown_off`` records; the check that should have caught the
    leg-at-zero rule of 2026-12-09)."""
    from megamek_gym.sim import firing
    from megamek_gym.sim.board import BOARD
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    orig = firing.limb_blows_off
    firing.limb_blows_off = lambda t, loc: False
    try:
        out = {n: validate_fire_exchange_trace(t, BOARD) for n, t in fire_exchange_traces.items()}
    finally:
        firing.limb_blows_off = orig
    errors = [e for r in out.values() for e in r.errors]
    assert any("Java's rule blows the limb off: True, the sim: False" in e for e in errors), \
        errors[:10]


@contextmanager
def _explosion_seeded(kind):
    """Seeded errors of the explosion's damage (T-011): ``armor`` -- the armor
    taken first (the flag dropped for a unit without CASE: on the Hunchback,
    which ejects, only the armor rule differs); ``case`` -- no CASE anywhere;
    ``count`` -- the explosion's structure damage left out of the phase's
    20."""
    from megamek_gym.sim import firing
    from megamek_gym.sim.unit import Location
    orig_damage, orig_case = firing.apply_damage, firing.has_case

    def armor_first(target, loc, damage, *a, ammo_explosion=False, **kw):
        if any(orig_case(target, x) for x in Location):
            raise AssertionError("the armor control is for a unit without CASE")
        return orig_damage(target, loc, damage, *a, **kw)

    def not_counted(target, loc, damage, *a, ammo_explosion=False, **kw):
        before = target.damage_this_phase
        out = orig_damage(target, loc, damage, *a, ammo_explosion=ammo_explosion, **kw)
        if ammo_explosion:
            target.damage_this_phase = before
        return out

    if kind == "armor":
        firing.apply_damage = armor_first
    elif kind == "case":
        firing.has_case = lambda target, loc: False
    else:
        firing.apply_damage = not_counted
    try:
        yield
    finally:
        firing.apply_damage, firing.has_case = orig_damage, orig_case


class TestAmmoExplosion:
    """An ammunition explosion's damage (Java ``damageEntity(..,
    ammoExplosion=true)``, TWGameManager.java:24358) where its rules show in
    the state: ``exchange_one_round_bin`` (20 damage, the center torso's armor
    intact after it) and ``exchange_preta_case`` (CASE, a pilot that stays,
    Java's "20+ damage" roll that needs the explosion's 6).
    ``test_phase_resolves_as_in_java`` has compared both units after every
    phase exactly; these say the explosion was replayed and each rule undone
    fails the replay (pinned seeds)."""

    def _replay(self, fire_exchange_traces, name, kind=None):
        from megamek_gym.sim.board import BOARD
        from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
        if kind is None:
            return validate_fire_exchange_trace(fire_exchange_traces[name], BOARD)
        with _explosion_seeded(kind):
            return validate_fire_exchange_trace(fire_exchange_traces[name], BOARD)

    def test_one_round_bin(self, results, fire_exchange_traces):
        res = results["exchange_one_round_bin"]
        assert (res.explosions, res.nested_rolls) == (1, 2), res.summary()
        last = fire_exchange_traces["exchange_one_round_bin"].steps[-1].raw_obs
        victim = next(u for u in last["final_units"] if u["owner"] == 1)
        ct = next(a for a in victim["armor"] if a["location"] == "CT")
        assert (ct["armor"], ct["internal"]) == (26, 3)     # Java: armor skipped
        assert victim["crew_ejected"]
        bad = self._replay(fire_exchange_traces, "exchange_one_round_bin", "armor")
        assert any("CT armor/rear/internal" in e for e in bad.errors), bad.errors[:5]

    def test_case_and_the_damage_count(self, results, fire_exchange_traces):
        res = results["exchange_preta_case"]
        assert (res.explosions, res.nested_rolls) == (1, 1), res.summary()
        assert res.psr_kinds.get("20+ damage", 0) >= 1, res.psr_kinds
        no_case = self._replay(fire_exchange_traces, "exchange_preta_case", "case")
        assert any("unit 2" in e and ("destroyed sim=True" in e or "CT armor" in e)
                   for e in no_case.errors), no_case.errors[:5]
        uncounted = self._replay(fire_exchange_traces, "exchange_preta_case", "count")
        assert any("Java rolls ['20+ damage'], the sim queues []" in e
                   for e in uncounted.errors), uncounted.errors[:5]


class TestHeadBlownOff:
    """T-204: a critical roll of 12 on the head blows it off (Java
    TWGameManager.criticalEntity, ``destroyLocation(HD, true)``): the unit is
    destroyed, its pilot dead (6 hits), the head without armor or structure.
    ``test_phase_resolves_as_in_java`` has replayed the phase on Java's dice
    and compared both units after it; this says the 12 was rolled and the
    phase compared in full (pinned seeds)."""

    @pytest.mark.parametrize("name", ["exchange_head_blown_off", "exchange_head_blown_off_b"])
    def test_head_blown_off_compared(self, results, fire_exchange_traces, name):
        res = results[name]
        assert res.heads_blown_off == 1, res.heads_blown_off
        recs = [c for s in fire_exchange_traces[name].steps
                for c in (s.raw_obs.get("roll_log") or {}).get("crits", [])
                if c["location"] == "HD" and c["roll"] == 12]
        assert [c["crits_applied"] for c in recs] == [["HD_blown_off"]]
        assert res.units_compared >= 2 and res.units_destroyed_only == 0, res.summary()

    def test_seeded_head_kept_is_caught(self, fire_exchange_traces):
        """Seeded error: the blown-off head keeps the structure the hit left
        (``_destroy_location`` skipped for it): the replay fails on the head.
        Only the first fixture shows it: in ``_b`` the hit leaves the head no
        structure (the 12 is rolled all the same), so nothing is left to keep."""
        from megamek_gym.sim import firing
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.unit import Location
        from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
        orig = firing._destroy_location
        firing._destroy_location = lambda t, loc: None if loc == Location.HD else orig(t, loc)
        try:
            out = {n: validate_fire_exchange_trace(fire_exchange_traces[n], BOARD)
                   for n in ("exchange_head_blown_off",)}
        finally:
            firing._destroy_location = orig
        for n, r in out.items():
            assert any("HD armor/rear/internal" in e for e in r.errors), (n, r.errors[:5])


class TestTrivialPlan:
    """Java's dual-bot opponent (an RL client firing through
    PrincessFireProxy, PrincessFireProxy.java:112-128) declares a plan of
    0 < expected damage < 1.0, which Princess would replace by a spot action
    (Princess.java:2051-2061). The sim spots only when Princess is the opponent
    (``game_combat._fire_plan``, ``princess_controls_opponents``);
    ``test_phase_resolves_as_in_java`` has compared the declarations, this says
    the case was there (pinned seed; docs/experiments/2026-12-18-t1001-corner-start.md)."""

    def test_opponent_fires_a_trivial_plan(self, results):
        res = results["exchange_trivial_plan_locust"]
        assert res.trivial_plans_fired.get(1, 0) >= 1, res.summary()

    def test_seeded_spot_for_every_opponent_is_caught(self, fire_exchange_traces):
        """Seeded error: the spot rule without its Princess gate (every
        non-RL unit spots instead of a trivial plan, as before T-1000's fix;
        seeded through the switch the gate reads, the only use of it in a
        firing replay besides the physical phase, which the replay leaves out):
        the replay's declarations differ from Java's."""
        from megamek_gym.sim import game_movement
        from megamek_gym.sim.board import BOARD
        from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
        prop = game_movement.MovementPhaseMixin.princess_controls_opponents
        game_movement.MovementPhaseMixin.princess_controls_opponents = property(lambda self: True)
        try:
            res = validate_fire_exchange_trace(
                fire_exchange_traces["exchange_trivial_plan_locust"], BOARD)
        finally:
            game_movement.MovementPhaseMixin.princess_controls_opponents = prop
        assert res.errors, res.summary()


class TestCriticalTransfer:
    """Java ``TWGameManager.criticalEntity`` / ``Entity.canTransferCriticalSlots``:
    once every critical slot of a location is destroyed, the hits of a roll
    made on it are applied in the location its damage transfers to. A slot hit
    in the current phase is not yet destroyed: a second roll in that phase
    stays and is lost. ``test_phase_resolves_as_in_java`` has replayed the
    three duels exactly (the validator takes every record's location from Java);
    these say that the rule was exercised (pinned seeds)."""

    def test_hits_move_to_the_center_torso(self, results):
        """The left torso's slots destroyed before round 1 (injected, T-435:
        ``exchange_crit_transfer_locust`` on its old seed's game until
        2026-12-16, validation-coverage-floors entry)."""
        res = results["exchange_crit_transfer_locust_slots"]
        moved = [(frm, to, roll, slots) for _, frm, to, roll, slots in res.crit_transfers]
        assert moved == [
            ("LT", "CT", 9, ["Engine"]),
            ("LT", "CT", 10, ["Heat Sink", "Engine"]),
            ("LT", "CT", 9, ["Engine"]),
        ]
        assert len({where for where, *_ in res.crit_transfers}) == 3     # three phases

    def test_location_that_never_had_a_slot(self, results):
        """The Locust's side torsos are empty: every roll there transfers, the
        first one included. The pinned game's transfers (seed 100 since
        2026-12-16, seed-repins entry; the values of seed 11's game until then)."""
        res = results["exchange_crit_transfer_bare_locusts"]
        assert res.crit_transfers == [
            ("round 2", "LT", "CT", 8, ["Medium Laser"]),
            ("round 3", "LT", "CT", 8, ["Medium Laser"]),
            ("round 5", "RT", "CT", 9, ["Engine"]),
            ("round 5", "LT", "CT", 11, ["Engine", "Engine"]),
        ]

    def test_no_transfer_in_the_phase_the_slots_were_hit(self, results):
        # One slot destroyed before round 1 (injected, T-435; the old seed's
        # game of ``exchange_crit_transfer_jenner`` until 2026-12-16). Round 2:
        # a roll of 11 (two hits) takes the other ammunition slot and loses the
        # second hit; a later roll of 9 on the same location finds no slot and
        # is not moved inward ...
        res = results["exchange_crit_transfer_jenner_slot"]
        assert res.crit_lost == [
            ("round 2", "LT", 11, 2, ["AC/20 Ammo"]),
            ("round 2", "LT", 9, 1, []),
        ]
        # ... a later round's roll is.
        assert res.crit_transfers == [
            ("round 5", "LT", "CT", 9, ["Standard Gyro"])]


# Java's hit table per fixture at 90 / 150 / 210 / 270 degrees off the target's
# facing (the validator has already compared the table of every hit with the
# sim's; these say which rule each fixture exercised).
_LEFT_BETTER = {90: "right", 150: "rear", 210: "left", 270: "front"}
_RIGHT_BETTER = {90: "front", 150: "right", 210: "rear", 270: "left"}
_NEITHER = {90: "front", 150: "right", 210: "left", 270: "front"}
BOUNDARY_TABLES = {
    "boundary_woods_left": _LEFT_BETTER,
    "boundary_woods_right": _RIGHT_BETTER,
    "boundary_hill_left": _LEFT_BETTER,
    "boundary_hill_right": _RIGHT_BETTER,
    "boundary_edge_right": _RIGHT_BETTER,
    "boundary_edge_left": _LEFT_BETTER,
    "boundary_open": _NEITHER,
}


@pytest.fixture(scope="module")
def boundary_results(boundary_traces):
    from megamek_gym.sim.board import BOARD
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    out = {}
    for name, trace in boundary_traces.items():
        out[name] = validate_fire_exchange_trace(trace, BOARD)
        print(f"\n{name}: {out[name].summary()} boundary {dict(sorted(out[name].boundary.items()))}")
    return out


class TestHitTableBoundary:
    """An attack arriving exactly on the line between two hit tables (90 / 150
    / 210 / 270 degrees off the target's facing, always a line of sight that
    runs between two hexes): Java's ``Entity.sideTable`` lets the defender's
    side of the divided line (``LosEffects.dividedLeftBetter``) pick the table.
    Hit table, to-hit number and partial cover of every hit against Java's, on
    Java's dice; the two ``boundary_edge_*`` lines run along the board edge,
    where one hex of each pair is off the board."""

    @pytest.mark.parametrize("name", list(BOUNDARY_FIXTURES))
    def test_table_of_every_hit_is_javas(self, boundary_results, name):
        res = boundary_results[name]
        assert res.phases >= 12, f"only {res.phases} firing phases replayed ({res.skipped})"
        assert res.declared_checked == 45, res.declared_checked      # T-017
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    @pytest.mark.parametrize("name", list(BOUNDARY_FIXTURES))
    def test_every_boundary_is_hit(self, boundary_results, name):
        """Each of the four angles has hits, all on the table Java's rule gives
        for this line (pinned seed)."""
        seen = boundary_results[name].boundary
        for fa, table in BOUNDARY_TABLES[name].items():
            at = {side: n for (a, side), n in seen.items() if a == fa}
            assert at.get(table, 0) >= 5 and set(at) == {table}, (name, fa, at)


class TestPilotingRolls:
    """End-of-phase piloting rolls up to the dice, against Java's
    ``resolvePilotingRolls`` records (the bridge logs every roll's assembled
    modifiers): the critical hits the sim applied on Java's dice queue its own
    triggers, its base roll at that moment counts only slots destroyed in
    earlier phases (Entity.getBadCriticalSlots; ``Entity.applyDamage`` turns a
    slot hit this phase into destroyed when the phase ends), and base,
    trigger values, roll targets and the number of rolls equal Java's
    (``fire_exchange._compare_phase_psrs``; any difference is an error of
    ``test_phase_resolves_as_in_java``). The roll loop itself (dice, fall,
    the roll to avoid pilot damage) is stubbed in this replay; it is replayed
    on Java's dice in test_val_get_up / test_val_leg_loss / test_val_pilot.
    This says the rule was exercised."""

    def test_coverage(self, results):
        kinds = {}
        for r in results.values():
            for k, v in r.psr_kinds.items():
                kinds[k] = kinds.get(k, 0) + v
        rolls = sum(r.psr_rolls for r in results.values())
        print(rolls, sorted(kinds.items()))
        assert rolls >= 20
        for trigger in ("gyro hit", "gyro destroyed", "hip actuator hit", "leg actuator hit",
                        "leg destroyed", "20+ damage", "two or more triggers"):
            assert kinds.get(trigger, 0) >= 1, (trigger, kinds)
        # slots destroyed in earlier phases in Java's base roll, and the sim's
        # (Java's text since upstream dc6418ad45: "gyro <hits> damaged", was
        # "Gyro damaged"; psr_ct3_trebuchet_gyro, T-435: its gyro and leg
        # actuators are injected as an earlier phase's damage)
        assert kinds.get("base: gyro 1 damaged", 0) >= 1, kinds
        assert kinds.get("base: Gyro destroyed", 0) >= 1, kinds          # automatic base
        assert sum(v for k, v in kinds.items()
                   if k.startswith("base: ") and "Leg" in k and "Hip" not in k
                   and k.endswith("Actuator destroyed")) >= 2, kinds
        # a leg blown off this phase: its missing hip slot counts at once
        assert kinds.get("base: Right Leg Hip Actuator destroyed", 0) + kinds.get(
            "base: Left Leg Hip Actuator destroyed", 0) >= 1, kinds
