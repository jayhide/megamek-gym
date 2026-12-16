"""Princess inside the same building as the RL unit, against Java's records
(review of the buildings merge, findings F1 / F2).

Fixture: ``tests/data/building_same_attack_states.json.gz``
(``tools/validation/building_fire_states.py collect-same`` / ``build-same``;
re-collected 2026-12-16 on the merged upstream Java, megamek ``6463b6e96d``):
9 real-Princess games on City (Downtown) of ``SAME_BUILDING_ATTACK_CASES`` --
the RL unit holding inside the hardened building of (14, 7) / (14, 8) /
(14, 9), Princess's weaponless unit inside the same building next to it --
with the bridge's ``rl.debug.melee`` dump of every ``getBestPhysicalAttack0``
call. The merged Princess climbs out of the basement onto the street after
two or three rounds of ``same_level_basement`` (her movement; the old Java's
stayed): her kicks at the building from there are compared too.

and one dual-bot hold duel with the two units a floor apart inside that
building (``SAME_BUILDING_FIRE_FIXTURES``).

What Java pins here:

* the same level (ground floor, or both in basements): Java's inside flags,
  ``eff_dist`` 1, every punch / kick at the ``BuildingTarget`` (legal and
  automatic, or impossible: her kick from a basement), the attack she picks
  and its score bit for bit. Her both-punches score from the basements carries
  the right arm's to-hit against the *unit* (``odds_a``,
  PhysicalCalculator.java:485-486) with the "target in a building hex" +1 of
  ``setCommonModifiers`` (PhysicalAttackAction.java:171, 205; Compute.java:
  3135-3138): finding F1.
* a level apart (the RL unit on the floor above her, or in the basement below
  her): ``Compute.effectiveDistance`` 2 (Compute.java:2068-2073), so she skips
  the target (PhysicalCalculator.java:287-290): no dump record, no physical
  attack, no building damage in any round: finding F2.
* weapon fire a floor apart: the same distance in the range bracket (the
  Hunchback's small laser two floors up next door at long range, TN 11;
  Compute.java:1484), and the duel replayed on Java's dice.

Not pinned by a Java record (from source): the to-hit of an RL unit's own
attack on a unit inside the same building and its resolution (absorption)
-- the bridge has no RL physical declaration (docs/TODO.md T-141).
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import pytest

from megamek_gym.sim import melee
from megamek_gym.sim.board import BASEMENT_NAMES
from megamek_gym.sim.elevation import in_building
from megamek_gym.sim.firing import effective_distance
from tests.sim_validation import corpus as C
from tests.sim_validation.building_fire import (
    DOWNTOWN, SAME_BUILDING_ATTACK_CASES, SAME_BUILDING_HEXES, FixtureTrace,
)
from tests.sim_validation.fire_plan import unit_name
from tests.sim_validation.reconstruct import reconstruct_unit
from tools.validation.building_fire_states import SAME_FIXTURE, load_fixture

IMPOSSIBLE = 2147483647
AUTOMATIC = -2147483648
_ATTACKS = {"punch_l": ("punch", 1), "punch_r": ("punch", 0),
            "kick_l": ("kick", 1), "kick_r": ("kick", 0)}
_TYPES = {("punch", 1): 1, ("punch", 0): 2, ("double_punch", -1): 3,
          ("kick", 1): 4, ("kick", 0): 5}


@lru_cache(maxsize=1)
def _data():
    return load_fixture(SAME_FIXTURE)


def _board(name: str):
    """Downtown with the case's building state: CF 150 and the basements set
    on both hexes (the ``buildings`` spec of the collection)."""
    base = C.board_for(DOWNTOWN)
    b = base.snapshot()
    b._terrain_generation = base._terrain_generation
    case = SAME_BUILDING_ATTACK_CASES[name]
    (rx, ry), (ox, oy) = SAME_BUILDING_HEXES
    for (x, y), bas in (((rx, ry), case[6]), ((ox, oy), case[5])):
        b._bldg_cf[x][y] = b._bldg_phase_cf[x][y] = 150
        b._bldg_basement[x][y] = BASEMENT_NAMES.index(bas)
    return b


def _games():
    for key, game in sorted(_data()["games"].items()):
        name, seed = key.split("/")
        yield name, int(seed), game


def _records():
    from tests.test_princess_melee import _unit
    for name, seed, game in _games():
        b = _board(name)
        for r in game["melee"]:
            yield f"{name}/{seed} round {r['round']}", r, b, _unit(r["from"]), _unit(r["to"])


def _quiet_states():
    """Every observation of the games without a dump record: (where, board,
    Princess's unit, the RL unit, the roll log)."""
    for name, seed, game in _games():
        if game["melee"]:
            continue
        b = _board(name)
        for s in FixtureTrace(game["trace"]).steps:
            units = {u["owner"]: u for u in s.raw_obs.get("units") or []}
            if set(units) != {0, 1}:
                continue
            her, rl = (reconstruct_unit(units[k], unit_name(units[k])) for k in (1, 0))
            for u in (her, rl):
                u.movement_type, u.moved_hexes = "none", 0
            yield (f"{name}/{seed} round {s.raw_obs.get('round')}", b, her, rl,
                   s.raw_obs.get("roll_log") or {})


def _record_errors() -> list[str]:
    errors = []
    for where, r, b, a, t in _records():
        for side, u in (("from", a), ("to", t)):
            if in_building(u, b) != r[side]["in_bldg"]:
                errors.append(f"{where}: {side} inside sim {in_building(u, b)}")
        if effective_distance(a, t, b) != r["eff_dist"]:
            errors.append(f"{where}: eff_dist sim {effective_distance(a, t, b)}, Java {r['eff_dist']}")
        fired = {i for i, arm in enumerate(r["from"]["arms"]) if arm["fired"]}
        kw = dict(arms_fired=fired, secondary_facing=r["from"]["sf"],
                  arms_flipped=r["from"]["flipped"])
        for key, (kind, idx) in _ATTACKS.items():
            legal = (melee.can_kick_building(a, t.x, t.y, b) if kind == "kick" else
                     melee.can_punch_building(a, t.x, t.y, idx, b, **kw))
            if legal != (r[key]["v"] == AUTOMATIC) or r[key]["v"] not in (AUTOMATIC, IMPOSSIBLE):
                errors.append(f"{where} {key}: sim legal {legal}, Java {r[key]}")
        best = melee.select_best_physical(a, t, None, board=b, **kw)
        st = None if best is None else _TYPES[(best["attack_type"], best["arm_or_leg_idx"])]
        if st != r["best"] or (best is not None and best["expected_damage"] != r["best_dmg"]):
            errors.append(f"{where}: sim {st} {best and best['expected_damage']!r}, "
                          f"Java {r['best']} {r.get('best_dmg')!r}")
    return errors


def _quiet_errors() -> list[str]:
    errors = []
    for where, b, her, rl, log in _quiet_states():
        if log.get("physical_attacks") or log.get("building_events"):
            errors.append(f"{where}: Java attacked {log.get('physical_attacks')} "
                          f"{log.get('building_events')}")
        if effective_distance(her, rl, b) != 2:
            errors.append(f"{where}: effective distance {effective_distance(her, rl, b)}")
        best = melee.select_best_physical(her, rl, None, arms_fired=set(), board=b,
                                          secondary_facing=her.facing)
        if best is not None:
            errors.append(f"{where}: sim Princess attacks {best['attack_type']} "
                          f"building={best.get('building')}, Java skips the target")
    return errors


class TestSameBuilding:
    def test_the_fixture_covers_the_cases(self):
        recs = list(_records())
        best = {r["best"] for _, r, _, _, _ in recs}
        # a kick at the building, both punches (odds_a), the kick impossible
        # from a basement
        assert {3, 4} <= best, best
        assert any(r["kick_l"]["v"] == IMPOSSIBLE for _, r, _, _, _ in recs)
        assert all(r["to"]["in_bldg"] for _, r, _, _, _ in recs)
        # Princess inside for every both-punches record; from the street
        # (she climbed out of the basement) for 5 kicks at the building
        inside = Counter((r["from"]["in_bldg"], r["best"]) for _, r, _, _, _ in recs)
        assert inside == {(True, 4): 15, (True, 3): 5, (False, 4): 5}, inside
        quiet = list(_quiet_states())
        elevs = {(her.elevation, rl.elevation) for _, _, her, rl, _ in quiet}
        assert elevs == {(0, 1), (0, -1)}, elevs        # a floor above, a basement below
        assert len(recs) == 25 and len(quiet) == 20, (len(recs), len(quiet))
        # the RL unit never moved; Princess moved only out of the basement
        # (``same_level_basement``): the quiet games' states are her physical phases
        for name, _, game in _games():
            pos = {tuple((u["owner"], u["x"], u["y"], u["elevation"])
                         for u in s["obs"].get("units") or [])
                   for s in game["trace"]["steps"]} - {()}
            assert len({p[0] for p in pos}) == 1, (name, pos)
            assert len(pos) == 1 or name == "same_level_basement", (name, pos)

    def test_princess_from_inside_the_same_building_exact(self):
        errors = _record_errors()
        assert not errors, "\n".join(errors[:20])

    def test_princess_skips_a_unit_a_floor_away(self):
        errors = _quiet_errors()
        assert not errors, "\n".join(errors[:20])

    def test_rl_unit_a_floor_away_has_no_attack_on_the_unit(self):
        """The same range check for the RL unit (PhysicalAttackAction.java:98,
        from source): no punch or kick on Princess's unit a floor away; the
        attacks on her building's hex stay (a ``BuildingTarget`` is no entity)
        and carry no score of hers."""
        for where, b, her, rl, _ in _quiet_states():
            assert melee.physical_options(rl, her, b, set(), rl.facing, False) == [], where
            opts = melee.rl_building_options(rl, her, b, set(), rl.facing, False)
            assert all(o["expected_damage"] is None for o in opts), where


class TestSeededErrors:
    """Controls: each finding's rule taken out, the Java comparison fails."""

    def test_without_the_same_building_modifier(self, monkeypatch):
        monkeypatch.setattr(melee, "in_same_building", lambda *a: False)
        errors = _record_errors()
        # every both-punches score from the basements (5 records)
        assert len(errors) == 5 and all("Java 3" in e for e in errors), errors

    def test_without_the_elevation_term(self, monkeypatch):
        monkeypatch.setattr(melee, "effective_distance",
                            lambda a, t, b: b.hex_distance(a.x, a.y, t.x, t.y))
        errors = _quiet_errors()
        # Princess kicks (or punches) the building in every quiet state
        assert len(errors) == 20 and all("sim Princess attacks" in e for e in errors), errors
        assert not _record_errors()


# ---------------------------------------------------------------------------
# Weapon fire a floor apart (hold duel of SAME_BUILDING_FIRE_FIXTURES)
# ---------------------------------------------------------------------------

def _duel_tn_errors() -> tuple[list[str], int]:
    """Every weapon attack Java made in the duel, hits and misses: the
    (weapon, to-hit number) multiset per attacker and phase against the shots
    the sim declares in the replay (``fire_exchange`` matches only the hits'
    numbers, so a miss's number would go unseen)."""
    from collections import Counter
    from tests.sim_validation import fire_exchange as FE
    seen = []
    real = FE._set_java_rolls

    def spy(volley, phase, errors, where):
        aid = volley.attacker.entity_id
        java = Counter((r["weapon_name"], r["to_hit_tn"])
                       for r in phase.attacks.get(aid, []) + phase.misses.get(aid, []))
        sim = Counter((volley.attacker.template.weapons[sh.weapon_index].name, sh.tn)
                      for sh in volley.shots)
        seen.append((where, aid, java, sim))
        return real(volley, phase, errors, where)
    FE._set_java_rolls = spy
    try:
        FE.validate_fire_exchange_trace(FixtureTrace(_data()["fire"]["same_building_floors"]),
                                        C.board_for(DOWNTOWN), buildings=True)
    finally:
        FE._set_java_rolls = real
    errors = [f"{where} unit {aid}: sim {sorted(sim.items())}, Java {sorted(java.items())}"
              for where, aid, java, sim in seen if java != sim]
    return errors, sum(sum(j.values()) for _, _, j, _ in seen)


class TestFloorDuel:
    def test_replays_on_java_dice(self):
        from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
        res = validate_fire_exchange_trace(FixtureTrace(_data()["fire"]["same_building_floors"]),
                                           C.board_for(DOWNTOWN), buildings=True)
        assert not res.errors, res.errors[:10]
        assert res.phases == 4 and res.attacks == 11, (res.phases, res.attacks)

    def test_every_to_hit_number_is_javas(self):
        """Java's small laser two floors up next door is at long range (TN 11:
        ``effectiveDistance`` 3, Compute.java:2068-2073 -> getRangeMods; the
        Trebuchet on the ground floor of the 6-storey building has no
        short-building cover under the merged rule), and the Trebuchet's
        medium lasers and SRMs two floors up at medium range; the replay
        above matches its rolls by weapon and cannot see a miss's TN."""
        errors, n = _duel_tn_errors()
        assert not errors, errors
        assert n >= 25, n

    def test_control_without_the_elevation_term(self, monkeypatch):
        from megamek_gym.sim import firing
        monkeypatch.setattr(firing, "effective_distance",
                            lambda a, t, b: b.hex_distance(a.x, a.y, t.x, t.y))
        errors, _ = _duel_tn_errors()
        small = [e for e in errors if not e.startswith("round 4")]
        assert len(small) == 3 and all("('Small Laser', 7)" in e and "('Small Laser', 11)" in e
                                       for e in small), errors
        assert errors[3:] == ["round 4 unit 1: sim [(('Medium Laser', 5), 3), (('SRM 6', 5), 2)], "
                              "Java [(('Medium Laser', 8), 3), (('SRM 6', 8), 2)]"], errors

    def test_control_caught_by_the_replay_itself(self, monkeypatch):
        """T-017: the replay's own declared-shot check (``fire_exchange.
        _compare_declared``) sees the small laser's TN on its misses: one
        difference per phase, and the Trebuchet's shots up two floors in
        round 4; nothing else."""
        from megamek_gym.sim import firing
        from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
        monkeypatch.setattr(firing, "effective_distance",
                            lambda a, t, b: b.hex_distance(a.x, a.y, t.x, t.y))
        res = validate_fire_exchange_trace(FixtureTrace(_data()["fire"]["same_building_floors"]),
                                           C.board_for(DOWNTOWN), buildings=True)
        tn = [e for e in res.errors if "^ plans" not in e]
        small = [f"round {r}: declared to-hit of unit 2: sim-only [('Small Laser', 0, 7)], "
                 f"Java-only [('Small Laser', 0, 11)]" for r in (1, 2, 3)]
        # round 2's small laser hit (an 11): its TN through the hit's own check too
        assert tn == small[:1] + ["round 2: Small Laser of unit 2: to-hit 7 in the sim, Java 11"] + small[1:] + [
            "round 4: SRM 6 of unit 1: to-hit 5 in the sim, Java 8",
            "round 4: declared to-hit of unit 1: sim-only [('Medium Laser', 4, 5), ('Medium Laser', 4, 5), "
            "('Medium Laser', 5, 5), ('SRM 6', 2, 5), ('SRM 6', 5, 5)], Java-only [('Medium Laser', 4, 8), "
            "('Medium Laser', 4, 8), ('Medium Laser', 5, 8), ('SRM 6', 2, 8), ('SRM 6', 5, 8)]"], tn


@pytest.mark.parametrize("name", sorted(SAME_BUILDING_ATTACK_CASES))
def test_every_case_was_collected(name):
    seeds = SAME_BUILDING_ATTACK_CASES[name][-1]
    assert {f"{name}/{s}" for s in seeds} <= set(_data()["games"])


# ---------------------------------------------------------------------------
# Rules from source (no Java record): the same findings on small boards
# ---------------------------------------------------------------------------

HB = "Hunchback HBK-4G"


def _pair(cells: dict, rl_pos, opp_pos):
    """test_rl_physical's flat town with building cells, the RL unit and the
    opponent at (x, y, elevation, facing)."""
    from tests.test_rl_physical import _bldg_setup, _town
    return _bldg_setup(HB, HB, _town(cells), rl_pos, opp_pos)


def _facing(board, a, b):
    return board.neighbor_table[a[0]][a[1]].index(b)


class TestRules:
    def test_target_in_a_building_hex_plus_one(self):
        """F1: a punch / kick from inside the same building takes "target in a
        building hex" +1 (PhysicalAttackAction.java:171, 205 ->
        Compute.java:3135-3138); on the street it does not; the skid's
        accidental charge keeps its own term out (not ported)."""
        cells = {(3, 3): (90, 2, 4, 63), (3, 2): (90, 2, 4, 63)}
        from tests.test_rl_physical import _town
        face = _facing(_town({}), (3, 2), (3, 3))
        inside = _pair(cells, (3, 2, 0, face), (3, 3, 0, 0))
        street = _pair({}, (3, 2, 0, face), (3, 3, 0, 0))
        for g, bonus in ((inside, 1), (street, 0)):
            a, t = g.rl_unit, g.opp_units[0]
            assert melee.compute_punch_tn(a, t, 0, g.board) == 5 + bonus
            assert melee.compute_kick_tn(a, t, 0, g.board) == 3 + bonus
            assert melee._common_modifiers(a, t, g.board, same_building=False) == 0

    def test_a_floor_apart_is_out_of_reach(self):
        """F2: inside one building the elevation difference adds to the
        distance (Compute.java:2068-2073): no attack on the unit either way,
        Princess skips the target (no building attack either), and weapon
        fire reads the range there (Compute.java:1484): a medium laser at a
        unit three floors up next door is at medium range (+2), its damage at
        range from ``Volley.dist``, while a missed shot still damages the
        target's building (the plain hex distance, WeaponHandler.java:862-864)."""
        cells = {(3, 3): (90, 5, 4, 63), (3, 2): (90, 5, 4, 63)}
        from tests.test_rl_physical import _town
        face = _facing(_town({}), (3, 2), (3, 3))
        for a_el, t_el, dist in ((0, 0, 1), (1, 0, 2), (0, 3, 4), (1, 1, 1)):
            g = _pair(cells, (3, 2, a_el, face), (3, 3, t_el, 0))
            a, t = g.rl_unit, g.opp_units[0]
            assert effective_distance(a, t, g.board) == dist
            reach = dist == 1
            assert bool(melee.physical_options(a, t, g.board, set(), a.facing)) == reach
            assert (melee.select_best_physical(t, a, None, arms_fired=set(), board=g.board,
                                               secondary_facing=t.facing) is not None) == reach
            # the building's hex stays a target for a player
            assert melee.rl_building_options(a, t, g.board, set(), a.facing)
        street = _pair({(3, 3): (90, 5, 4, 0)}, (3, 2, 0, face), (3, 3, 3, 0))
        assert effective_distance(street.rl_unit, street.opp_units[0], street.board) == 1

    def test_weapon_range_inside_one_building(self, monkeypatch):
        from megamek_gym.sim import firing
        cells = {(3, 3): (90, 5, 4, 63), (3, 2): (90, 5, 4, 63)}
        from tests.test_rl_physical import _town
        face = _facing(_town({}), (3, 2), (3, 3))
        monkeypatch.setattr(firing, "unit_los", lambda *a, **k: (True, 0, False))
        monkeypatch.setattr(firing, "unit_fire_los", lambda *a, **k: (True, 0, False))
        tns = {}
        for t_el in (1, 3):                       # above the ground floor: no short cover
            g = _pair(cells, (3, 2, 0, face), (3, 3, t_el, 0))
            a, t = g.rl_unit, g.opp_units[0]
            wi = next(i for i, w in enumerate(a.template.weapons) if w.name == "Medium Laser")
            tns[t_el] = firing.compute_to_hit(a, t, a.template.weapons[wi], g.board, None,
                                              twisted_facing=a.facing)
            assert firing.miss_hits_building(firing.Volley(a, t, 0, False,
                                                           effective_distance(a, t, g.board),
                                                           "front"), g.board)
        assert tns[3] - tns[1] == 2, tns          # range 4: medium (+2), range 2: short

    def test_absorption_keeps_the_phase_cf_at_cf_zero(self):
        """F3: both arms on a unit inside the same building on a CF 4 hex, the
        left misses (the building takes its 5: CF 0), the right hits: the hex
        keeps its building until the phase ends (Java's ``BLDG_ELEV`` terrain,
        TWGameManager.java:27826-27856), so the building still absorbs
        ceil(4 / 10) = 1 (TWGameManager.java:11757-11772): 4 on the unit."""
        import random
        from megamek_gym.sim import elevation
        cells = {(3, 3): (4, 2, 1, 63), (3, 2): (4, 2, 1, 63)}
        from tests.test_rl_physical import _town
        face = _facing(_town({}), (3, 2), (3, 3))

        def play():
            g = _pair(cells, (3, 2, 0, face), (3, 3, 0, 0))
            a, t = g.rl_unit, g.opp_units[0]
            decl = melee.declare_physical_attack(
                a, t, {"attack_type": "double_punch", "arm_or_leg_idx": -1},
                random.Random(0), board=g.board)
            decl["parts"][0]["roll"], decl["parts"][1]["roll"] = 2, 12
            res = melee.resolve_declared_attack(decl, random.Random(0), board=g.board)
            return g, res["punches"]
        g, (left, right) = play()
        assert not left["hit"] and g.board._bldg_cf[3][3] == 0 and g.board._bldg_group[3][3] >= 0
        assert right["hit"] and right["damage"] == 4 and right["building_damage"] == 1
        # control: the building gone with its CF (the branch before the fix)
        real = elevation.in_building_at

        def cf_gate(board, el, x, y):
            return board._bldg_cf[x][y] > 0 and real(board, el, x, y)
        elevation.in_building_at = cf_gate
        try:
            _, (_, right) = play()
        finally:
            elevation.in_building_at = real
        assert right["damage"] == 5 and "building_damage" not in right

    def test_no_building_attack_after_a_sprint(self):
        """F4: a unit that sprinted makes no physical attack
        (Entity.java:10943-10946), the building's hex included."""
        from tests.test_rl_physical import _town
        face = _facing(_town({}), (3, 2), (3, 3))
        g = _pair({(3, 3): (90, 2, 4, 0)}, (3, 2, 0, face), (3, 3, 0, 0))
        a, t = g.rl_unit, g.opp_units[0]
        assert melee.rl_building_options(a, t, g.board, set(), a.facing)
        a.movement_type = "sprint"
        assert not melee.can_kick_building(a, 3, 3, g.board)
        assert not any(melee.can_punch_building(a, 3, 3, arm, g.board) for arm in (0, 1))
        assert melee.rl_building_options(a, t, g.board, set(), a.facing) == []
        assert melee.select_best_physical(a, t, None, arms_fired=set(), board=g.board,
                                          secondary_facing=a.facing) is None
        ph = g.rl_physical_phase({}, [{}])
        assert ph.options == [] and ph.rule_choice is None
