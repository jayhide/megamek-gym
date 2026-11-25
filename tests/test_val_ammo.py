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
        reaches the rear-left wedge by flipping its arms (owner 1 fires every round)."""
        result = _validate(urbie_arc_trace)
        assert not result.errors, "\n".join(result.errors)

        ac = [r for r in result.rounds if r.weapon_name == "AC/10"]
        prone_side = [r for r in ac if r.owner == 0]
        standing_side = [r for r in ac if r.owner == 1]
        assert len(prone_side) >= 3 and len(standing_side) >= 3
        assert all(not r.java_fireable and not r.java_fired for r in prone_side)
        assert all(r.java_fireable and r.java_fired for r in standing_side)

    def test_no_low_profile_modifier(self, urbie_arc_trace, ammo_empty_trace):
        """Java adds nothing to the to-hit number for shooting at an UrbanMech: quirks
        are off in the RL game (and low_profile is not a to-hit modifier in MegaMek)."""
        descs = []
        for trace in (urbie_arc_trace, ammo_empty_trace):
            result = _validate(trace)
            assert not result.errors, "\n".join(result.errors)
            descs += [r.java_desc for r in result.rounds if r.java_fireable]
        assert descs
        assert not any("profile" in d.lower() for d in descs), descs
        # A plain shot at a standing UrbanMech from a standing attacker is gunnery 4.
        plain = [r for r in _validate(ammo_empty_trace).rounds
                 if r.java_fireable and r.java_desc == "4 (gunnery skill)"]
        assert plain and all(r.java_tn == 4 and r.sim_tn == 4 for r in plain)


@pytest.mark.validation
class TestPrincessDryBin:
    """The real Princess with an empty AC/10 bin (forced withdrawal)."""

    def test_crippled_status_matches_java(self, princess_dry_bin_trace):
        from tests.sim_validation.test_ammo import validate_crippled_trace
        result = validate_crippled_trace(princess_dry_bin_trace.steps, URBIE)
        print(f"\n{result.summary()}")
        assert not result.errors, "\n".join(result.errors)
        assert result.crippled_true >= 2

    def test_java_princess_withdraws(self, princess_dry_bin_trace):
        """Java ground truth the sim does NOT reproduce (docs/sim-status.md, "Forced
        withdrawal"): Princess's UrbanMech is crippled once its AC/10 is dry, she
        stops closing, walks off the board without attacking, and the game ends as a
        WIN for the other side. ``test_ammo_rules.py`` carries the matching strict
        xfail for the sim's Princess.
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
