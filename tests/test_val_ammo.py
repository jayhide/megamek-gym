"""Ammo bins that run low and run dry: sim vs Java cross-validation.

Four UrbanMech UM-R60 mirror games (one AC/10 bin of 10 rounds, a Small Laser as
the only other weapon). Bins are set through ``inject_state`` so they empty in
the first rounds. See ``tests/sim_validation/test_ammo.py`` for what is compared
and ``docs/experiments/2026-11-24-empty-bin-crossval.md`` for why.

Usage:
    poetry run pytest -m stochastic --megamek-dir ../megamek -k "Ammo or Arc" -v
    poetry run pytest -m validation --megamek-dir ../megamek -k DryBin -v

The three firing duels are marked ``stochastic`` because weapons are resolved
with dice; every assertion compares the sim with Java on the state Java reports,
so none of them depends on what the dice did. The Princess game has no combat
rolls at all and is ``validation``.
"""

import pytest

URBIE = "UrbanMech UM-R60"


def _validate(trace, check_selection=True):
    from tests.sim_validation.test_ammo import validate_ammo_trace, validate_crippled_trace
    result = validate_ammo_trace(trace.steps, URBIE, check_selection=check_selection)
    validate_crippled_trace(trace.steps, URBIE, result)
    print(f"\n{result.summary()}")
    return result


@pytest.mark.stochastic
class TestAmmoRunsDry:
    """Counter, fireability, Princess's firing choice and crippled status as a bin empties."""

    def test_empty_bin_matches_java(self, ammo_empty_trace):
        """One round per shot; no shot after the last; the sim agrees on every count.

        Owner 1 starts with one AC/10 round and fires it in round 1, so its weapon
        is dry for the rest of the game; owner 0 starts with three.
        """
        result = _validate(ammo_empty_trace)
        assert not result.errors, "\n".join(result.errors)

        ac = [r for r in result.rounds if r.weapon_name == "AC/10"]
        fired = [r for r in ac if r.java_fired]
        dry = [r for r in ac if r.shots_before == 0]
        assert len(fired) >= 2, "expected both units to fire their AC/10"
        assert len(dry) >= 3, "expected at least three firing phases with a dry AC/10"
        last_round = [r for r in ac if r.shots_before == 1 and r.java_fired]
        assert last_round, "no unit fired its last round"
        # The shot after the last round: Java does not fire and reports the weapon
        # unfireable; the sim's has_ammo_for agrees (compared in validate_ammo_trace).
        assert all((not r.java_fireable) and (not r.sim_fireable) and (not r.sim_selected)
                   and r.shots_after == 0 for r in dry)

    def test_dry_ac10_cripples_the_urbanmech(self, ammo_empty_trace):
        """With the AC/10 dry only a Small Laser is left (3 damage, range 3): Java's
        Entity.isCrippled() is true with armor intact, and Unit.is_crippled() agrees."""
        result = _validate(ammo_empty_trace)
        assert not result.errors, "\n".join(result.errors)
        assert result.crippled_true >= 4
        for step in ammo_empty_trace.steps:
            for u in step.raw_obs.get("units", []):
                if u.get("destroyed") or "crippled" not in u:
                    continue
                shots = sum(a["shots_remaining"] for a in u["ammo"])
                if shots == 0:
                    assert u["crippled"], f"step {step.step_idx}: dry AC/10 but not crippled"

    def test_ammo_conservation_matches_java(self, ammo_conserve_trace):
        """Princess holds her last rounds for better shots; the sim holds the same ones.

        To-hit 11 with two rounds left is fired, with one left it is not; to-hit 12
        with four rounds left is fired, with three it is not
        (Princess.calcAmmoConservation at the default aggression).
        """
        result = _validate(ammo_conserve_trace)
        assert not result.errors, "\n".join(result.errors)

        ac = [r for r in result.rounds if r.weapon_name == "AC/10"]
        held = [r for r in ac if r.java_fireable and not r.java_fired and r.shots_before > 0]
        fired = [r for r in ac if r.java_fired]
        assert fired, "nobody fired"
        assert len(held) >= 4, "expected several firing phases with a legal shot held back"
        assert any(r.java_tn == 11 and r.shots_before == 1 for r in held)
        assert any(r.java_tn == 12 and r.shots_before == 3 for r in held)
        assert all(not r.sim_selected for r in held)
        assert all(r.sim_selected for r in fired)


@pytest.mark.stochastic
class TestUrbanMechArcs:
    """What the all-arm-mounted UrbanMech can shoot at: prone without a twist, standing all round."""

    def test_prone_no_twist_and_arm_flip(self, urbie_arc_trace):
        """A prone mek cannot torso-twist (owner 0 never gets a shot); a standing one
        reaches the rear-left wedge by flipping its arms (owner 1 fires every round
        it is not out: pilot conscious, not shut down).

        The floor of three firing phases each is met by the fixture's seed sequence
        (``coverage.urbie_arcs``): the standing unit's hits can explode the prone
        one's AC/10 bin and end the game in round 1 (seed 5 does, seed 4 in round 3).
        A firing phase with the standing unit's pilot knocked out (the harness no
        longer wakes him, T-361) is no shot for a rules reason, an attacker out
        cannot attack (ComputeToHitIsImpossible.java:245): Java must report the
        AC/10 unfireable then, and the sim agrees (``validate_ammo_trace``).
        """
        result = _validate(urbie_arc_trace)
        assert not result.errors, "\n".join(result.errors)

        ac = [r for r in result.rounds if r.weapon_name == "AC/10"]
        prone_side = [r for r in ac if r.owner == 0]
        standing_side = [r for r in ac if r.owner == 1 and not r.java_attacker_out]
        standing_out = [r for r in ac if r.owner == 1 and r.java_attacker_out]
        assert len(prone_side) >= 3 and len(standing_side) >= 3
        assert all(not r.java_fireable and not r.java_fired for r in prone_side)
        assert all(r.java_fireable and r.java_fired for r in standing_side)
        assert all(not r.java_fireable and not r.java_fired and not r.sim_fireable
                   for r in standing_out)

    def test_no_low_profile_modifier(self, urbie_arc_trace, ammo_empty_trace):
        """Java adds nothing to the to-hit number for shooting at an UrbanMech: quirks
        are off in the RL game (and low_profile is not a to-hit modifier in MegaMek).

        Every modifier Java applies is itemised in the to-hit description, so the
        number must be the sum of the listed signed terms (a knocked-out target's
        "- 4 (target immobile)" included), and a shot whose only term is
        gunnery must be a 4 in both engines (the sim used to make it a 5).
        """
        from tests.sim_validation.test_ammo import listed_sum_errors
        rounds = []
        for trace in (urbie_arc_trace, ammo_empty_trace):
            result = _validate(trace)
            assert not result.errors, "\n".join(result.errors)
            rounds += [r for r in result.rounds if r.java_fireable]
        assert rounds
        # signed terms: "4 (gunnery skill) - 4 (target immobile)" is 0, not 8
        assert not listed_sum_errors(rounds), "\n".join(listed_sum_errors(rounds))
        plain = [r for r in rounds if r.java_desc == "4 (gunnery skill)"]
        assert plain, "no unmodified shot at an UrbanMech in the traces"
        assert all(r.sim_tn == 4 for r in plain)


@pytest.mark.validation
class TestPrincessDryBin:
    """The real Princess with an empty AC/10 bin: with forced withdrawal switched on
    (upstream's default, ``forced_withdrawal=True``) and under the harness default
    (off since 2026-11-25, as the sim plays)."""

    def test_crippled_status_matches_java(self, princess_dry_bin_trace):
        from tests.sim_validation.test_ammo import validate_crippled_trace
        result = validate_crippled_trace(princess_dry_bin_trace.steps, URBIE)
        print(f"\n{result.summary()}")
        assert not result.errors, "\n".join(result.errors)
        assert result.crippled_true >= 2

    def test_java_princess_withdraws(self, princess_dry_bin_trace):
        """Upstream Princess (forced withdrawal ON; not the harness default, and not
        modelled in the sim: docs/sim-status.md, "Forced withdrawal"): her UrbanMech is
        crippled once its AC/10 is dry, she stops closing, walks off the board without
        attacking, and the game ends as a WIN for the other side.
        """
        from megamek_gym.reward import hex_distance
        trace = princess_dry_bin_trace
        rl_owner = trace.rl_owner_id
        dists, rl_hp = [], []
        for step in trace.steps:
            units = {u["owner"]: u for u in step.raw_obs.get("units", [])}
            rl = units.get(rl_owner)
            opp = next((u for o, u in units.items() if o != rl_owner), None)
            if rl is not None:
                rl_hp.append(sum(a.get("armor", 0) + a.get("internal", 0) + a.get("rear_armor", 0)
                                 for a in rl["armor"]))
            if rl is None or opp is None:
                continue
            if sum(a["shots_remaining"] for a in opp["ammo"]) == 0:
                assert opp["crippled"], f"step {step.step_idx}: dry bin but not crippled"
                dists.append(hex_distance(rl["x"], rl["y"], opp["x"], opp["y"]))
        final = trace.steps[-1].raw_obs
        print(f"\nPrincess distance to the RL unit while crippled: {dists}; "
              f"rounds played: {final.get('round')}; outcome: {final.get('game_outcome')}")

        assert len(dists) >= 2
        assert dists[-1] > dists[0], f"Princess did not retreat: {dists}"
        assert all(b >= a for a, b in zip(dists[1:], dists[2:])), f"Princess closed again: {dists}"
        assert len(set(rl_hp)) == 1, f"Princess attacked while withdrawing: {rl_hp}"
        assert final.get("terminated") and not final.get("truncated")
        assert final.get("game_outcome") == "WIN"

    def test_java_princess_fights_on_by_default(self, princess_dry_bin_fights_trace):
        """The harness default (forced withdrawal off in ``RLGameRunner``): the same
        crippled UrbanMech does not withdraw. Against ``test_java_princess_withdraws``
        (switch on: her distance goes 6 -> 8 and she leaves the board, a WIN in 3
        rounds) she stays on the board until the round limit ends the game
        (truncated, not a WIN), never ends a move farther from the RL unit than she
        started, and ends closer.
        The switch also carries her honor rule; ``tests/test_princess_reset.py``
        covers that side.

        Not asserted since the new Java (T-583): a monotone approach and an attack.
        Upstream's combat posture (``PostureResolver``, AUTO) reads her own approach
        to the standing RL unit as "the enemy is closing" and turns DEFEND for a
        round, and she steps back (``[Posture] round 2: DEFEND (the enemy is closing
        2.0 hexes a round)``, then ATTACK; distances 6, 4, 6, 4, ...); three runs:
        distances end at 1 / 4 / 4, the RL unit hit for 55 / 0 / 0 points, DRAW each
        time. Before the new Java she closed monotonically and attacked.
        """
        from megamek_gym.reward import hex_distance
        trace = princess_dry_bin_fights_trace
        rl_owner = trace.rl_owner_id
        dists, rl_hp = [], []
        for step in trace.steps[:-1]:        # the last one: the round limit's, no units
            units = {u["owner"]: u for u in step.raw_obs.get("units", [])}
            rl = units.get(rl_owner)
            opp = next((u for o, u in units.items() if o != rl_owner), None)
            assert rl is not None and opp is not None, f"step {step.step_idx}: a unit left"
            rl_hp.append(sum(a.get("armor", 0) + a.get("internal", 0) + a.get("rear_armor", 0)
                             for a in rl["armor"]))
            assert opp["crippled"], f"step {step.step_idx}: dry bin but not crippled"
            dists.append(hex_distance(rl["x"], rl["y"], opp["x"], opp["y"]))
        final = trace.steps[-1].raw_obs
        print(f"\nPrincess distance to the RL unit while crippled: {dists}; RL hit points: {rl_hp}; "
              f"rounds played: {final.get('round')}; outcome: {final.get('game_outcome')}")
        assert len(dists) >= 2
        assert max(dists) <= dists[0], f"Princess withdrew: {dists}"
        assert dists[-1] < dists[0], f"Princess did not close: {dists}"
        assert final.get("game_outcome") != "WIN", "a crippled Princess left the board"
        assert final.get("truncated") and not final.get("terminated"), "the game did not reach its round limit"


@pytest.mark.validation
class TestCrippledPreta:
    def test_ams_alone_is_not_a_viable_weapon(self, preta_weapons_gone_trace):
        """Java's weapon list for the Preta includes the Anti-Missile System (2 damage,
        range 1), which the sim keeps as equipment. With both PPCs destroyed Java
        reports the unit crippled, and so does Unit.is_crippled(); the undamaged
        Preta on the other side is not."""
        from tests.sim_validation.test_ammo import validate_crippled_trace
        trace = preta_weapons_gone_trace
        result = validate_crippled_trace(trace.steps, "Preta C-PRT-O Invictus")
        print(f"\n{result.summary()}")
        assert not result.errors, "\n".join(result.errors)
        seen = {True: 0, False: 0}
        for step in trace.steps:
            for u in step.raw_obs.get("units", []):
                gone = [w["destroyed"] for w in u["weapons"] if "PPC" in w["name"]]
                ams = [w["destroyed"] for w in u["weapons"] if "Anti-Missile" in w["name"]]
                if gone and all(gone):
                    assert ams == [False] and u["crippled"]
                    seen[True] += 1
                elif gone and not any(gone):
                    assert not u["crippled"]
                    seen[False] += 1
        assert seen[True] >= 1 and seen[False] >= 1, seen


@pytest.mark.stochastic
class TestCrippledDamage:
    """The damage branches of Unit.is_crippled() (limbs / torsos with internal damage,
    lost side torso, engine / gyro / sensor hits, pilot hits, weapons shot off)
    against Java's ``crippled`` flag on the fixtures that take damage."""

    def test_crippled_matches_java_on_damaged_traces(
            self, damaged_patrol_trace, mountain_damaged_patrol_trace, downtown_damaged_trace,
            gyro_destroyed_trace, hip_damaged_trace, weapons_damaged_patrol_trace,
            roll_log_trace, melee_trace):
        from tests.sim_validation.test_ammo import validate_crippled_trace
        traces = {
            "damaged_patrol": damaged_patrol_trace,
            "mountain_damaged_patrol": mountain_damaged_patrol_trace,
            "downtown_damaged": downtown_damaged_trace,
            "gyro_destroyed": gyro_destroyed_trace,
            "hip_damaged": hip_damaged_trace,
            "weapons_damaged_patrol": weapons_damaged_patrol_trace,
            "roll_log": roll_log_trace,
            "melee": melee_trace,
        }
        errors, checks, crippled = [], 0, 0
        for name, trace in traces.items():
            result = validate_crippled_trace(trace.steps, "Trebuchet TBT-5S")
            print(f"\n{name}: {result.crippled_checks} unit-steps, {result.crippled_true} crippled, "
                  f"{len(result.errors)} mismatches")
            errors += [f"{name}: {e}" for e in result.errors]
            checks += result.crippled_checks
            crippled += result.crippled_true
        assert not errors, "\n".join(errors[:20])
        # The damaged patrols start with both side torsos at internal 1 and no armor,
        # which is crippled from the first observation after the injection.
        assert checks >= 100 and crippled >= 20, (checks, crippled)
