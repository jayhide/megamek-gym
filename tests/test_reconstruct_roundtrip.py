"""``reconstruct_unit`` rebuilds the unit a record came from.

``tests/sim_validation/reconstruct.py`` turns a unit record (Java's
observation, or the sim's ``Unit.to_obs_dict``, which mirrors it) into a sim
``Unit``; every Java-side comparison that reads a unit goes through it. A
field it does not read is silently the template's default on the rebuilt
unit -- found that way 2026-12-07: the per-actuator leg flags (a foot hit
missing from Princess's kick guess); this test found next the cockpit hits
(in Java's record too), and the sim record's own fields (a weapon's mount
state, blown-off limbs, destroyed equipment mounts, a dead pilot, the AMS's
``ams_ready``), now read when present. Here every unit of seeded sim games
(random legal actions, all six units, two boards: damage, criticals, blown-off
limbs, falls, dead pilots) is rebuilt from its own record and the record of
the rebuilt unit compared with the original, field by field.

Not compared, each with its reason (``NOT_REBUILT``): the fields of the
turn's movement, which the callers set from the record they hold
(``set_firing_state`` for a firing report, ``tests/test_princess_longrange
._units`` for a decision); jump MP, whose jump-jet hits neither record
carries (callers match it: ``test_princess_longrange._match_jets``); a
weapon's ``out_of_ammo``, read from Java's ``ammo`` list, which the sim's
record does not have.
"""
from __future__ import annotations

import warnings

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.unit import SUPPORTED_UNITS
from tests.sim_validation.reconstruct import reconstruct_unit

NOT_REBUILT = {
    "mp_used": "the turn's movement: set by the caller",
    "delta_distance": "the turn's movement: set by the caller",
    "movement_type": "the turn's movement: set by the caller (Java's record: moved)",
    "mp_jump": "jump-jet hits are in neither record: matched by the caller",
}
NOT_REBUILT_WEAPON = {
    "out_of_ammo": "Java's ammo list, not in the sim's record",
}


def _compare(orig: dict, got: dict) -> set[str]:
    """The fields (``weapons.<key>`` for a weapon's) that differ."""
    diff = set()
    for k in set(orig) | set(got):
        if k == "weapons":
            for wo, wg in zip(orig[k], got[k], strict=True):
                diff |= {"weapons." + f for f in set(wo) | set(wg) if wo.get(f) != wg.get(f)}
        elif orig.get(k) != got.get(k):
            diff.add(k)
    return diff


def _games(unit: str, board: str, seeds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = MegaMekSimEnv(MegaMekConfig(backend="sim", rl_unit=unit, opponent_unit=unit,
                                          board=board, max_game_rounds=30))
    for seed in seeds:
        env.action_space.seed(seed)
        env.reset(seed=seed)
        done = False
        while not done:
            _o, _r, term, trunc, _i = env.step(env.action_space.sample())
            done = term or trunc
            yield from [env._game.rl_unit, *env._game.opp_units]


@pytest.mark.parametrize("unit", sorted(SUPPORTED_UNITS))
def test_round_trip(unit):
    n = damaged = 0
    seen: set[str] = set()
    for board in ("Map Set 6/16x17 BattleForce 2", "Map Set 3/16x17 Desert Mountain 2"):
        for u in _games(unit, board, range(3)):
            rec = u.to_obs_dict()
            diff = _compare(rec, reconstruct_unit(rec, unit).to_obs_dict())
            bad = {d for d in diff
                   if d not in NOT_REBUILT and d.removeprefix("weapons.") not in NOT_REBUILT_WEAPON}
            assert not bad, (unit, board, sorted(bad))
            seen |= diff
            n += 1
            damaged += any(a["internal"] < t for a, t in zip(
                rec["armor"], [u.template.armor[i][2] for i in range(len(rec["armor"]))]))
    assert n > 50 and damaged > 0


def test_control_a_field_left_out_is_found(monkeypatch):
    """Seeded error: the rebuilt unit without its leg actuators (the
    2026-12-07 omission) differs in ``crit_state``."""
    import tests.sim_validation.reconstruct as R
    real = R.reconstruct_unit

    def without_actuators(d, *a, **kw):
        u = real(d, *a, **kw)
        u.foot_destroyed = [False, False]
        u.lower_leg_destroyed = [False, False]
        u.upper_leg_destroyed = [False, False]
        return u

    found = False
    for unit in sorted(SUPPORTED_UNITS):
        for u in _games(unit, "Map Set 6/16x17 BattleForce 2", range(3)):
            rec = u.to_obs_dict()
            if "crit_state" in _compare(rec, without_actuators(rec, unit).to_obs_dict()):
                found = True
                break
        if found:
            break
    assert found


def test_java_armor_sentinels_of_destroyed_locations_rebuild_as_zero():
    """Java's records carry IArmorState sentinels (ARMOR_DOOMED -2,
    ARMOR_DESTROYED -3, IArmorState.java:41-43). A destroyed location (structure
    a sentinel) is all zeros in the sim (``firing._destroy_location``): every
    unit of the checked-in Java corpus slice rebuilds it as zeros, marked
    destroyed, a doomed one (-2) ``locs_lost_this_phase``. A live location's
    overflowed armor (ARMOR_DESTROYED, TWDamageManager.java:3561) rebuilds as
    0 with ``Unit.armor_overshot`` set (front and rear), the only negative
    armor a live location carries."""
    from megamek_gym.sim.unit import LOC_NAMES, Location
    from tests.sim_validation.corpus import load_fixture, unit_name

    from megamek_gym.sim.unit import UNIT_TEMPLATES

    seen = {"dead -2": 0, "dead -3": 0, "live armor -3": 0, "live rear -3": 0}
    ejected = 0
    for st in load_fixture()["states"]:
        for d in st["units"]:
            if unit_name(d) not in UNIT_TEMPLATES:
                # the merged Java lists an ejected MechWarrior as its own unit
                # (chassis "Pilot", off the board): no sim unit to rebuild
                assert d["chassis"] == "Pilot" and d["x"] < 0, (st["g"], st["i"], d["chassis"])
                ejected += 1
                continue
            unit = reconstruct_unit(d, unit_name(d))
            for a in d["armor"]:
                if a["location"] not in LOC_NAMES:
                    continue
                i = LOC_NAMES.index(a["location"])
                raw = [a.get("armor", 0), a.get("rear_armor", 0), a.get("internal", 0)]
                if raw[2] <= 0:
                    assert list(unit.armor[i]) == [max(0, v) for v in raw], (st["g"], st["i"], a)
                    assert unit.loc_destroyed[i]
                    assert (Location(i) in unit.locs_lost_this_phase) == (raw[2] == -2)
                    if raw[2] < 0:
                        seen[f"dead {raw[2]}"] += 1
                else:
                    assert all(v >= 0 or v == -3 for v in raw[:2]), (st["g"], st["i"], a)
                    assert list(unit.armor[i]) == [max(0, raw[0]), max(0, raw[1]), raw[2]], \
                        (st["g"], st["i"], a)
                    assert unit.armor_overshot[i] == [raw[0] == -3, raw[1] == -3], (st["g"], st["i"], a)
                    seen["live armor -3"] += raw[0] == -3
                    seen["live rear -3"] += raw[1] == -3
    assert all(seen.values()), seen
    assert ejected == 1         # topup/grass_treb_treb_s0_1 obs 9 (megamek 6463b6e96d)
