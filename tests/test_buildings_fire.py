"""Weapon fire with a unit inside a building, and Princess's attack on the
building of a unit inside it (buildings step B4), against Java's records.

Fixture: ``tests/data/building_fire_states.json.gz``
(``tools/validation/building_fire_states.py``; megamek main ``2514e5fd00``, a
worktree, no change): 7 dual-bot hold duels on City (Downtown) with one or both
units seated inside a building (``tests/sim_validation/building_fire.py``),
replayed phase by phase on Java's dice (``fire_exchange``, buildings mode:
Java's building state when the phase began, every hex's CF after it), and 8
real-Princess games with her next to the RL unit inside a building and the
bridge's ``rl.debug.melee`` dump on (her choice against the ``BuildingTarget``).
Entry: docs/experiments/2026-12-01-buildings-b4.md.
"""
from __future__ import annotations

import random
from collections import Counter
from functools import lru_cache

import pytest

from megamek_gym.sim import firing, los as L, melee
from megamek_gym.sim.board import BASEMENT_NAMES, Board, HexData, Terrain
from megamek_gym.sim.elevation import in_building
from tests.sim_validation import corpus as C
from tests.sim_validation.building_fire import BUILDING_ATTACK_CASES, FixtureTrace
from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
from tests.sim_validation.pre_merge import pre_merge_rules
from tools.validation.building_fire_states import FIXTURE, load_fixture

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
IMPOSSIBLE = 2147483647


@lru_cache(maxsize=1)
def _data():
    return load_fixture(FIXTURE)


def _board():
    return C.board_for(DOWNTOWN)


# The fixture is the pre-merge Java's. Upstream (T-210, docs/experiments/
# 2026-12-16-port-cover-water.md) changed two rules these duels exercise:
# short-building cover needs the target's top at roof level
# (WeaponAttackAction.java:796-817; the ground floor of the height-5 building
# of ``inside_standing`` no longer gets it) and the hit tables inside one
# building compare the attacker's elevation, not its firing height
# (ComputeToHit.java:483, 2102-2107; two meks on one floor now get the normal
# table). These duels replay exact under the old rules (``pre_merge_rules``) until
# the fixture is re-collected from the merged Java (T-208's cut-over); the
# merged Java's rules are pinned live in tests/test_val_building_cover.py
# (``tests/sim_validation/pre_merge.py``).
OLD_JAVA_RULE_DUELS = ("inside_standing", "same_building_adjacent", "same_building_apart",
                       "same_building_prone")


def _replay(name, old_rules: bool | None = None):
    if old_rules is None:
        old_rules = name in OLD_JAVA_RULE_DUELS
    with pytest.MonkeyPatch.context() as m:
        if old_rules:
            pre_merge_rules(m, jump_water=False)
        return validate_fire_exchange_trace(FixtureTrace(_data()["fire"][name]), _board(),
                                            buildings=True)


# name -> (phases, Java hits, building events, cover hits): what each duel compares
DUELS = {
    "inside_prone": (4, 16, 16, 0),
    "inside_basement": (4, 16, 16, 0),
    "inside_standing": (2, 11, 8, 2),
    "inside_short": (2, 11, 3, 2),
    "same_building_adjacent": (4, 25, 21, 6),
    "same_building_apart": (3, 11, 1, 1),
    "same_building_prone": (1, 4, 0, 0),
}


class TestFireDuels:
    @pytest.mark.parametrize("name", sorted(DUELS))
    def test_duel_replays_exact(self, name):
        """Every firing phase on Java's dice: to-hit numbers, hit tables
        (partial cover, Java's hits from above), locations, damage after the
        building's absorption, both units' state and every building hex's CF
        after the phase -- exact; counts pinned."""
        r = _replay(name)
        assert not r.errors, "\n".join(r.errors[:12])
        assert (r.phases, r.attacks, r.building_events, r.cover_leg_hits) == DUELS[name], (
            r.phases, r.attacks, r.building_events, r.cover_leg_hits, r.skipped)

    @pytest.mark.parametrize("name", sorted(DUELS))
    def test_old_records_show_the_merged_rule(self, name):
        """Under the merged Java's rules the pre-merge records differ exactly
        in the duels that exercise the changed rules (T-210)."""
        assert bool(_replay(name, old_rules=False).errors) == (name in OLD_JAVA_RULE_DUELS)

    def test_the_duels_cover_the_rules(self):
        """What the replays exercise, read off Java's records of the
        compared phases: absorption, a miss into the building, a leg hit on a
        building's cover, the hits from above, building levels between the
        units, +1 for the same building, the short-building cover."""
        kinds, tables, descs = Counter(), Counter(), Counter()
        for name in DUELS:
            for s in FixtureTrace(_data()["fire"][name]).steps:
                o = s.raw_obs
                for e in (o.get("roll_log") or {}).get("building_events") or []:
                    kinds[e["detail"].strip()] += 1
                for h in (o.get("roll_log") or {}).get("hit_locations") or []:
                    tables[h["table"]] += 1
                fr = o.get("firing_report") or {}
                for w in fr.get("rl_weapons") or []:
                    d = w.get("to_hit_desc", "")
                    for k in ("intervening building levels", "target in a building hex",
                              "target has partial cover"):
                        descs[k] += k in d
        assert kinds["absorbs"] >= 40 and kinds["blocks the shot and takes"] >= 5, kinds
        assert tables["4"] >= 4 and tables["partial_cover"] >= 20, tables
        assert all(descs.values()) and len(descs) == 3, descs


def test_every_declared_shot_is_compared():
    """T-017: every shot the duels declare, hits and misses, has its (weapon,
    location, to-hit number) compared with Java's plan and telemetry
    (``fire_exchange.java_declared``; ``test_duel_replays_exact`` holds them
    equal); the roll-log records' numbers equal the telemetry's."""
    rs = [_replay(n) for n in DUELS]
    got = tuple(sum(getattr(r, k) for r in rs) for k in (
        "declared_checked", "declared_misses", "declared_unchecked", "telemetry_checked"))
    assert got == (112, 25, 8, 100), got


def _seeded_failures(monkeypatch, patch) -> int:
    patch(monkeypatch)
    return sum(len(_replay(n).errors) for n in DUELS)


class TestSeededErrors:
    """Each rule switched off or changed makes the replays fail."""

    def test_no_absorption(self, monkeypatch):
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(
            firing, "building_absorbs", lambda t, b, thru=-1: 0))

    def test_absorption_inside_the_same_building(self, monkeypatch):
        orig = firing.building_absorbs
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(
            firing, "building_absorbs", lambda t, b, thru=-1: orig(t, b, -1)))

    def test_absorption_when_sticking_out(self, monkeypatch):
        import math

        def absorbs(t, b, thru=-1):
            if thru >= 0 or not in_building(t, b):
                return 0
            return math.ceil(b._bldg_phase_cf[t.x][t.y] / 10.0)
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(firing, "building_absorbs", absorbs))

    def test_no_short_building_cover(self, monkeypatch):
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(
            firing, "short_building_cover", lambda t, b: False))

    def test_no_building_damage_on_a_miss(self, monkeypatch):
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(
            firing, "miss_hits_building", lambda v, b: False))

    def test_no_hits_from_above(self, monkeypatch):
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(
            firing, "inside_hit_table", lambda a, t, b, thru: "normal"))

    def test_no_building_levels(self, monkeypatch):
        orig = L.java_los

        def java_los(*a, **k):
            r = orig(*a, **k)
            r.levels = 0
            return r
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(L, "java_los", java_los))

    def test_no_same_building_modifier(self, monkeypatch):
        assert _seeded_failures(monkeypatch, lambda m: m.setattr(
            firing, "in_same_building", lambda a, t, b: False))

    def test_legacy_heights_on_the_corpus_slice(self, monkeypatch):
        """The pre-B4 convention (a unit on a building hex drawn standing on
        the hex surface) makes no difference at one hex (the duels); on the
        Java state corpus slice's Downtown fire states with a unit inside or
        on a roof it gives more residuals than the port (``F-roof`` and the
        fire part of ``M-inside`` of tests/test_java_corpus.py)."""
        states = [st for st in C.load_fixture()["states"]
                  if C.state_id(st).startswith("fire") and st["board"] == DOWNTOWN]

        def residual():
            return sum(n for st in states
                       for k, n in C.summarize_state(st).get("residual", {}).items()
                       if "building" in k)
        now = residual()
        orig = firing.unit_top

        def top(u, b):
            if b.has_building(u.x, u.y):
                return b.elevation(u.x, u.y) + 1, 1
            return orig(u, b)
        monkeypatch.setattr(firing, "unit_top", top)
        assert residual() > now + 50


# ---------------------------------------------------------------------------
# Princess's attack on the building
# ---------------------------------------------------------------------------

def _attack_records():
    from tests.test_princess_melee import _unit
    out = []
    for name, game in sorted(_data()["attack"].items()):
        rl, rs, opp, os_, cf, bas, rounds = BUILDING_ATTACK_CASES[name]
        steps = FixtureTrace(game["trace"]).steps
        for r in game["melee"]:
            b = _board().snapshot()
            b._terrain_generation = _board()._terrain_generation
            b._bldg_basement[rs[0]][rs[1]] = BASEMENT_NAMES.index(bas)
            if not r["to"]["unit"].get("in_building"):
                # Java's hex collapsed before her physical phase (the
                # observation after it shows the rubble): no building there
                after = [s.raw_obs for s in steps if s.raw_obs.get("round") == r["round"] + 1]
                rub = {(x["x"], x["y"]) for o in after[:1]
                       for x in (o.get("board") or {}).get("rubble") or []}
                if (rs[0], rs[1]) in rub:
                    b.collapse_building(rs[0], rs[1])
            out.append((name, r, b, _unit(r["from"]), _unit(r["to"]), steps))
    return out


_ATTACKS = {"punch_l": ("punch", 1), "punch_r": ("punch", 0),
            "kick_l": ("kick", 1), "kick_r": ("kick", 0)}
_TYPES = {("punch", 1): 1, ("punch", 0): 2, ("double_punch", -1): 3,
          ("kick", 1): 4, ("kick", 0): 5}


class TestPrincessBuildingAttack:
    def test_choice_and_score_exact(self):
        """Every ``getBestPhysicalAttack0`` call of the games: Java's inside
        flag, the legality of each punch and kick against the building
        (automatic hits) or the unit, the attack she picks and its score --
        exact (no tolerance)."""
        errors, inside, n = [], 0, 0
        for name, r, b, a, t, _ in _attack_records():
            n += 1
            where = f"{name} round {r['round']}"
            if in_building(t, b) != bool(r["to"]["unit"].get("in_building")):
                errors.append(f"{where}: inside sim {in_building(t, b)}")
                continue
            fired = {i for i, arm in enumerate(r["from"]["arms"]) if arm["fired"]}
            kw = dict(arms_fired=fired, secondary_facing=r["from"]["sf"],
                      arms_flipped=r["from"]["flipped"])
            if in_building(t, b):
                inside += 1
                for key, (kind, idx) in _ATTACKS.items():
                    legal = (melee.can_kick_building(a, t.x, t.y, b) if kind == "kick" else
                             melee.can_punch_building(a, t.x, t.y, idx, b, **kw))
                    if legal != (r[key]["v"] != IMPOSSIBLE):
                        errors.append(f"{where} {key}: sim legal {legal}, Java {r[key]}")
                    elif legal and r[key]["v"] != -2147483648:
                        errors.append(f"{where} {key}: Java not automatic {r[key]}")
            best = melee.select_best_physical(a, t, None, board=b, **kw)
            st = None if best is None else _TYPES[(best["attack_type"], best["arm_or_leg_idx"])]
            if st != r["best"] or (best is not None and best["expected_damage"] != r["best_dmg"]):
                errors.append(f"{where}: sim {st} {best and best['expected_damage']!r}, "
                              f"Java {r['best']} {r.get('best_dmg')!r}")
            if best is not None and bool(best.get("building")) != in_building(t, b):
                errors.append(f"{where}: building target {best.get('building')}")
        assert not errors, "\n".join(errors[:20])
        assert (n, inside) == (21, 16), (n, inside)

    def test_the_building_takes_the_kick(self):
        """Java's building events: after the round's weapon attacks, the hex
        takes the kick's damage (``damageBuilding``, CF only)."""
        seen = 0
        for name, r, b, a, t, steps in _attack_records():
            if not in_building(t, b) or r["best"] not in (4, 5):
                continue
            log = next((s.raw_obs.get("roll_log") or {} for s in steps
                        if s.raw_obs.get("round") == r["round"] + 1), {})
            # the physical phase comes after every weapon attack's building
            # damage: the hex's last damage event of the round is the kick's
            ev = [e for e in log.get("building_events") or []
                  if e["kind"] == "damage" and (e["x"], e["y"]) == (t.x, t.y)]
            leg = 1 if r["best"] == 4 else 0
            # value = CF taken (at most the CF left), value2 = CF after
            want = min(melee.kick_damage(a, leg, b), ev[-1]["value"] + ev[-1]["value2"]) if ev else None
            assert ev and ev[-1]["value"] == want, (name, r["round"], ev)
            seen += 1
        assert seen >= 10, seen


# ---------------------------------------------------------------------------
# Rules (no Java records)
# ---------------------------------------------------------------------------

def _town(bldg: dict, width=8, height=8):
    """Level-0 street board; ``bldg`` = {(x, y): (cf, height, exits)}."""
    hexes = {(x, y): HexData(0, Terrain.ROAD, paved=True) for x in range(width) for y in range(height)}
    for (x, y), (cf, h, ex) in bldg.items():
        hexes[(x, y)] = HexData(0, Terrain.BUILDING, bldg_cf=cf, bldg_elev=h, bldg_type=2,
                                bldg_exits=ex)
    return Board(width, height, hexes)


class TestLineRules:
    def test_java_los_is_los_effects_without_both_inside(self):
        """``java_los`` (the full port) gives ``los_effects``' line, modifier
        and cover for every Downtown pair and height combination where not both
        units are inside (thousands of pairs), the target hex's woods aside --
        but for the divided lines where the line's cover is the worse side's
        only (``LosEffects.losDivided`` takes the cover of the side it picks;
        the sim's table takes either side's: docs/TODO.md T-023, former backlog row)."""
        b = _board()
        rng = random.Random(4)
        hexes = [(x, y) for x in range(b.width) for y in range(b.height) if not b.water_depth(x, y)]
        n = cover_only = 0
        for _ in range(6000):
            (ax, ay), (tx, ty) = rng.sample(hexes, 2)

            def h(x, y):
                c = [(b.elevation(x, y) + 1, 1), (b.elevation(x, y), 0)]
                if b.has_building(x, y):
                    e = b.building_elev(x, y)
                    c += [(e + 1, 1), (e, 0)]
                return rng.choice(c)
            aa, ah = h(ax, ay)
            ta, th = h(tx, ty)
            if L.los_in_building(b, ax, ay, aa) and L.los_in_building(b, tx, ty, ta):
                continue
            ref = L.los_effects(b, ax, ay, aa, tx, ty, ta, th > 0)
            j = L.java_los(b, ax, ay, aa, ah, tx, ty, ta, th)
            tw = {Terrain.LIGHT_WOODS: 1, Terrain.HEAVY_WOODS: 2}.get(b.terrain(tx, ty), 0)
            n += 1
            assert j.has_los() == ref[0], (ax, ay, aa, tx, ty, ta)
            if ref[0]:
                assert j.light + 2 * j.heavy + tw == ref[1], (ax, ay, aa, tx, ty, ta)
                if j.tcover != ref[2]:
                    assert L._degree(ax, ay, tx, ty) % 60 == 30 and ref[2]
                    cover_only += 1
        assert n > 4000 and cover_only < n // 100

    def test_both_inside_one_building(self):
        """Both inside one building: the line runs through it (``thruBldg``),
        its hexes block nothing, each hex between counts one building level,
        the base levels' difference counts too; more than 2 is no line."""
        b = _town({(3, y): (90, 4, 63) for y in range(1, 7)})
        g = b._bldg_group[3][1]
        assert {b._bldg_group[3][y] for y in range(1, 7)} == {g}
        j = L.java_los(b, 3, 1, 1, 1, 3, 3, 1, 1)          # one hex between
        assert j.has_los() and j.levels == 1 and j.thru == g
        j = L.java_los(b, 3, 1, 1, 1, 3, 4, 1, 1)          # two hexes between
        assert j.has_los() and j.levels == 2 and j.thru == g
        j = L.java_los(b, 3, 1, 1, 1, 3, 5, 1, 1)          # three: no line
        assert not j.has_los() and j.levels == 3
        j = L.java_los(b, 3, 1, 0, 0, 3, 2, 1, 1)          # prone and standing: same base
        assert j.levels == 0 and j.thru == g
        j = L.java_los(b, 3, 1, 0, 0, 3, 2, 0, 0, both_inside=True)
        assert j.levels == 0
        # control: the attacker on the street -- no thruBldg, the building blocks
        j = L.java_los(b, 2, 1, 1, 1, 3, 3, 1, 1)
        assert j.thru == -1 and not j.has_los()

    def test_thru_dropped_by_another_building(self):
        """``LosEffects.add`` drops ``thruBldg`` at the first hex of the line
        that is not of the attacker's building; its hexes block from there on
        (exits 0: every hex its own building)."""
        b = _town({(3, y): (90, 4, 0) for y in range(1, 7)})
        assert b._bldg_group[3][1] != b._bldg_group[3][2]
        j = L.java_los(b, 3, 1, 1, 1, 3, 3, 1, 1)
        assert j.thru == -1 and not j.has_los() and j.levels == 0

    def test_effects_inside_cached_and_lazy_after_a_collapse(self):
        b = _town({(3, y): (90, 4, 63) for y in range(1, 7)})
        t = L.LosTable(b)
        r = t.effects_inside(3, 1, 1, 1, 3, 3, 1, 1)
        assert r == (True, 1, False, b._bldg_group[3][1])
        assert t._state_cache[("in", 3, 1, 1, 1, 3, 3, 1, 1)] == r
        b2 = b.snapshot()
        b2.collapse_building(3, 2)
        lazy = L.LazyLosTable(b2)
        r2 = lazy.effects_inside(3, 1, 1, 1, 3, 3, 1, 1)
        # the line leaves the building at the rubble hex: thruBldg dropped there,
        # the hex still counted as a level (losForCoords counts on the thruBldg
        # it is handed, LosEffects.java:1259-1268, then add() drops it)
        assert r2 == (True, 1, False, -1)
        b2.collapse_building(3, 4)      # the live board moves on; the table keeps its terrain
        assert lazy.effects_inside(3, 1, 1, 1, 3, 5, 1, 1) == L.LazyLosTable(
            _snap_collapsed(b, [(3, 2)])).effects_inside(3, 1, 1, 1, 3, 5, 1, 1)


def _snap_collapsed(board, hexes):
    b = board.snapshot()
    for h in hexes:
        b.collapse_building(*h)
    return b


class TestPhaseEndBuildingDamage:
    def test_kick_brings_the_hex_down_at_the_physical_phase_end(self):
        """Princess's kick takes the last CF of the RL unit's hex: the hex
        collapses at the end of the physical phase (``applyBuildingDamage``,
        TWPhaseEndManager.java:182-186), on the unit inside
        (``_collapse_building_hex``: damage from the phase CF, B2)."""
        from tests.test_buildings_inside import _two
        b = _town({(3, 3): (5, 2, 0)})
        g, me, you = _two(b, (6, 6), (0, 0), me="Hunchback HBK-4G", you="Hunchback HBK-4G")
        me.place(3, 3, 0)
        me.prone = True
        you.place(3, 2, 0)
        you.facing = 3
        armor = sum(sum(a) for a in me.armor)
        res = g._resolve_physical([{}])
        assert res and res[0]["building"] == (3, 3)
        assert g.board._bldg_group[3][3] == -1 and not g.board.has_building(3, 3)
        assert sum(sum(a) for a in me.armor) < armor          # the collapse damage

    def test_firing_phase_end_takes_the_phase_cf(self):
        """After the firing phase the damaged hexes take their CF as the
        phase CF (TWPhaseEndManager.java:155-158)."""
        from tests.test_buildings_inside import _two
        b = _town({(3, 3): (60, 3, 0)})
        g, me, you = _two(b, (6, 6), (0, 0), me="Trebuchet TBT-5S", you="Hunchback HBK-4G")
        me.place(3, 3, 0)
        me.prone = True
        you.place(3, 2, 0)
        you.facing = 3
        g.rng = random.Random(3)
        g._resolve_firing()
        assert g.board._bldg_cf[3][3] < 60
        assert g.board._bldg_phase_cf[3][3] == g.board._bldg_cf[3][3]

    def test_two_opponents_declare_before_either_resolves(self, monkeypatch):
        """1 v 2: the RL unit lies inside a building hex whose CF (5) is below
        the first attack's damage, both Princess units adjacent. Java declares
        every unit's attack on its own physical turn before any resolves
        (``resolvePhysicalAttacks`` -> ``preTreatPhysicalAttack``,
        TWGameManager.java:11429-11473, 28473-28594): both choose the
        building at the phase's starting CF; the 2d6 of each declared attack
        are drawn in declaration order -- one roll for the kick
        (:28484-28488), two for the single punch (``roll`` and ``rollRight``,
        :28590-28594) -- before either resolves; the damage applies at
        resolution (``damageBuilding``, CF only), the hex collapses at the
        phase end. A hex brought to CF 0 in the phase keeps its building
        until the phase end (Java's ``BLDG_ELEV`` terrain, removed by
        ``applyBuildingDamage``, TWGameManager.java:27826-27856): the second
        unit would still find the RL unit inside and pick the building even
        after the first attack's damage (review of the buildings merge, F3);
        once the hex has collapsed (the phase end) there is nothing to attack."""
        from megamek_gym.sim import game_combat
        from megamek_gym.sim.game import Game
        from tests.test_buildings_inside import _Dice

        def setup():
            g = Game(rl_unit_name="Hunchback HBK-4G",
                     opponent_unit_names=["Hunchback HBK-4G", "Hunchback HBK-4G"],
                     board=_town({(3, 3): (5, 2, 0)}), rl_start=(6, 6),
                     opp_starts=[(0, 0), (0, 7)])
            g.reset(seed=0)
            me, a, c = g.rl_unit, *g.opp_units
            me.place(3, 3, 0)
            me.prone = True
            a.place(3, 2, 0)
            a.facing = 3
            c.place(4, 3, 0)
            c.facing = 0
            return g, me, a, c

        g, me, a, c = setup()
        assert in_building(me, g.board) and melee.kick_damage(a, 1, g.board) == 10 > 5
        real, seen = game_combat.resolve_building_attack_decl, []

        def spy(decl, board):
            seen.append((decl["attacker"].entity_id, g.rng.used, board._bldg_cf[3][3]))
            return real(decl, board)
        monkeypatch.setattr(game_combat, "resolve_building_attack_decl", spy)
        g.rng = _Dice([1, 2, 3, 4, 5, 6])
        res = g._resolve_physical([{}, {}])
        assert [(r["attacker"], r["attack_type"], r["building"]) for r in res] == [
            (a.entity_id, "kick", (3, 3)), (c.entity_id, "punch", (3, 3))]
        # the dice in declaration order: the kick's 1 + 2, the punch's 3 + 4 and 5 + 6
        assert res[0]["roll"] == 3 and res[1]["roll"] == (7, 11)
        # every die drawn before the first resolves; the CF falls at resolution
        assert seen == [(a.entity_id, 6, 5), (c.entity_id, 6, 0)]
        assert [r["building_damage"] for r in res] == [10, 5]
        assert not g.board.has_building(3, 3)                 # collapsed at the phase end
        # CF 0 in the phase: the building stands until the phase end
        g, me, a, c = setup()
        g.board.damage_building(3, 3, 10, collapse=False)
        assert in_building(me, g.board)
        assert melee.select_best_physical(c, me, None, board=g.board)["building"]
        # control: collapsed (the phase end), no building, no attack
        g.board.collapse_building(3, 3)
        me.place(3, 3, 0)
        assert not in_building(me, g.board)

    def test_no_building_attack_flag_left(self):
        assert not hasattr(melee, "attacks_the_building_unported")
