"""Princess's view of the RL unit's weapons on stored real-Princess decisions (T-206), and her ranks on them.

The stored-decision fixtures rebuild the RL unit from the RL client's
observation of the round, taken at its own movement turn, *before* its move
(``princess_path_states.attach_states``). A fall or a water entry in that move
(a breach, a weapon destroyed by the fall's critical hits) is then missing from
the unit Princess ranks against. Java's ``rl.debug.physk`` dump logs the RL
unit's weapons as her ranker saw them (``[rl-phys-state]`` ``eweap``:
``Mounted.isReady`` and the destroyed / used / fired flags per weapon, in Java's
weapon order); ``attach_states`` stores the flags with the RL unit since T-206
and ``princess_path_states.impose_readiness`` applies them to the rebuilt unit
(``test_princess_longrange._units``, ``test_princess_candidates._units``,
``test_princess_herding._rl_unit``).

Fixture: ``tests/data/princess_readiness_states.json.gz``
(``tools/validation/princess_range_cache.py build``): of the 4,391 decisions of
the 408 Java games that also make the hazard fixture (megamek ``6463b6e96d``,
upstream with the RL bridge, ``MEGAMEK_RL_DEBUG=paths,physk``; the hazard
scenarios and Woodland, 2026-12-16-recollect-p2-hazard-sprint) the 12 in
which Java's readiness turns out an RL weapon that the observation calls
usable, the 146 others with a live maximum weapon range of 0 (hers or the
enemy's) and the 8 with a cached range not the live one. Each decision is
scored under the combat posture Java logged (``test_princess_hazard``).
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402
import princess_range_cache as rc  # noqa: E402

from megamek_gym.reward import weapon_unusable  # noqa: E402
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "princess_readiness_states.json.gz"


@lru_cache(maxsize=1)
def _fixture() -> dict:
    return json.loads(gzip.decompress(FIXTURE.read_bytes()))


def _ident(d: dict) -> tuple:
    return (d["scenario"], d["unit"].split()[0], d["seed"], d["round"], d["k"])


def _view_differs(d: dict) -> list:
    """The RL unit's weapons whose usability in the rebuilt unit
    (``reward.weapon_unusable``; the AMS: ``ams_ready``) is not Java's
    ``isReady`` (``eweap``) -- ammunition aside, which ``isReady`` does not
    read."""
    import tests.test_princess_hazard as th
    o = th._units(d)[1].to_obs_dict()
    flags = [f for f in rc.with_readiness(d)["rl"]["eweap"].split(",") if f]
    sims: dict[tuple, list] = {}
    for w in o["weapons"]:
        sims.setdefault((w["name"], w["location"]), []).append(w)
    seen: Counter = Counter()
    out = []
    for f, jw in zip(flags, d["rl"]["weapons"], strict=True):
        key = (jw["name"], jw["location"])
        k = seen[key]
        seen[key] += 1
        if jw["name"] == "Anti-Missile System":
            ready = bool(o.get("ams_ready"))
        else:
            ready = not weapon_unusable(sims[key][k], o)
        if ready != (f[0] == "R"):
            out.append((key, f))
    return out


def _ranks(d: dict) -> tuple[str | None, int, int]:
    """(reason not compared, end states compared, of them rank-exact): the
    sim's decision on the stored state against Java's ranks
    (``princess_range_cache._ranks``: per end state, Java's rank values among
    the sim's)."""
    import tests.test_princess_hazard as th
    skip, choice, opp, _obs, _keys_fn = th._sim_decision(d)
    if skip:
        return skip, 0, 0
    n, exact, _diffs = rc._ranks(d, choice, opp, choice.keys)
    return None, n, exact


def _readiness_ranks() -> dict:
    """The readiness class: per decision ``_ranks`` as collected (before
    T-206) and with Java's readiness (``test_readiness_class``)."""
    return {_ident(d): (_ranks(rc.as_collected(d)), _ranks(d))
            for d in _fixture()["decisions"] if d["cls"] == "readiness"}


def _exact_totals(got: dict) -> tuple:
    """End states rank-exact over a ``_readiness_ranks`` result: as
    collected, with Java's readiness."""
    return tuple(sum(v[i][2] for v in got.values()) for i in (0, 1))


def _range_zero_ranks() -> tuple[dict, Counter]:
    """The range-0 and stale-range classes (``test_range_zero_class``): the
    decisions not rank-exact, and the totals."""
    got, tot = {}, Counter()
    for d in _fixture()["decisions"]:
        if d["cls"] == "readiness":
            continue
        skip, n, exact = _ranks(d)
        if skip:
            tot[f"not compared: {skip}"] += 1
            continue
        tot["compared"] += 1
        tot["end states"] += n
        tot["end states exact"] += exact
        tot["every rank exact"] += n == exact
        if n != exact:
            got[_ident(d)] = (n, exact)
    return got, tot


# --- pins -------------------------------------------------------------------

# the old-Java set (megamek 9d1d9e9efe, 7,789 decisions of 800 games): 20
# readiness, 151 range 0
FIXTURE_CLASSES = {"readiness": 12, "range 0": 146, "stale": 8}

# The readiness class: per decision (reason not compared, end states compared,
# rank-exact) rebuilt from the observation alone (as collected, before T-206)
# and with Java's readiness. 12 compared: every rank exact 9 -> 10, end states
# exact 3,066 -> 3,104 of 3,106 (old-Java set: 18 compared, 7 -> 17,
# 2,990 -> 4,028 of 4,143). Left: pondrt Hunchback 1/8, +8.4 / +11.76 on
# every rank (T-623).
READINESS_RANKS = {
    ("bridge", "Jenner", 0, 9, 0): ((None, 1, 0), (None, 1, 1)),
    ("corner", "Locust", 2, 20, 0): ((None, 582, 582), (None, 582, 582)),
    ("corner", "Preta", 0, 11, 0): ((None, 270, 233), (None, 270, 270)),
    ("deep", "Locust", 0, 3, 0): ((None, 238, 238), (None, 238, 238)),
    ("deeplt", "UrbanMech", 3, 2, 0): ((None, 117, 117), (None, 117, 117)),
    ("north", "Jenner", 0, 2, 0): ((None, 74, 74), (None, 74, 74)),
    ("north", "Preta", 2, 10, 0): ((None, 365, 365), (None, 365, 365)),
    ("pond", "Jenner", 1, 3, 0): ((None, 763, 763), (None, 763, 763)),
    ("pondleg", "Jenner", 0, 2, 0): ((None, 9, 9), (None, 9, 9)),
    ("pondrt", "Hunchback", 1, 8, 0): ((None, 28, 0), (None, 28, 0)),
    ("pondrt", "Trebuchet", 2, 9, 0): ((None, 244, 244), (None, 244, 244)),
    ("wood", "Preta", 0, 8, 0): ((None, 433, 433), (None, 433, 433)),
}

# The range-0 and stale-range classes (no RL weapon differs; readiness
# changes nothing here): every decision not rank-exact, (end states compared,
# rank-exact), by owner (docs/TODO.md; ``princess_range_cache.py explain``).
RESIDUES = {
    # T-682: the fixture stores no building state; Java's CF at (6,2) is 36,
    # the board file's 40, and her building hazard reads it on every path
    # through (6,2) (+0.067 per entry; ``TestDeepLocust``). Her roof at (5,2)
    # (Downtown, the "deep" scenario's name only): 13 end states compared while
    # her collapse rule counted her twice, 59 since (19 with only that rule
    # off: test_princess_bridges.py); none exact before her building hazard
    # (calcBuildingHazard) was ported, the 4 paths that do not enter (6,2) since
    ("deep", "Locust", 2, 16, 0): (59, 4),
    # T-623: small terms, not traced (+2.5)
    ("pondarm", "Trebuchet", 3, 4, 0): (28, 19),
}

# old-Java set: 148 compared, 12,298 of 12,384 exact, 145 every rank exact
# (deeplt Jenner s3's six former T-621 residues are exact since Princess's
# jump list has no collapse margin, T-641: with the margin put back they
# return)
RANK_TOTALS = {"compared": 153, "end states": 7450, "end states exact": 7386,
               "every rank exact": 151, "not compared: her unit has moved": 1}


class TestDeepLocust:
    """deep Locust s2 r16 (Downtown, her unit on the roof at (5,2)): Java's
    rank of every end state differs from the replay's by her building hazard
    at (6,2) alone (``calcBuildingHazard``, BasicPathRanker.java:2948-2973:
    current CF / 10 x (1 - oddsAbove(piloting) / 100) per hex entered). The
    stored hazard (Java's ``checkPathForHazards`` per path) is that term with
    CF 36 at (6,2), the replay's board holds the board file's 40 (the fixture
    stores no building state, T-682)."""

    def _d(self):
        return next(d for d in _fixture()["decisions"] if _ident(d) == ("deep", "Locust", 2, 16, 0))

    def test_exact_at_javas_cf(self):
        d = self._d()
        assert _ranks(d) == (None, 59, 4)
        assert _ranks(dict(d, bstate={"cf": [[6, 2, 36]], "rubble": []})) == (None, 59, 59)

    def test_without_the_building_term_none_is_exact(self, monkeypatch):
        from megamek_gym.sim import princess_hazard as ph
        monkeypatch.setattr(ph, "building_hazard", lambda *a: 0.0)
        d = self._d()
        assert _ranks(dict(d, bstate={"cf": [[6, 2, 36]], "rubble": []})) == (None, 59, 0)


class TestReadiness:
    def test_fixture(self):
        data = _fixture()
        assert Counter(d["cls"] for d in data["decisions"]) == FIXTURE_CLASSES
        assert data["meta"]["megamek_git"] == ["6463b6e96d"]
        assert data["meta"]["collected"] == 4391

    def test_rebuilt_unit_is_javas_view(self):
        """With Java's readiness the rebuilt RL unit's weapons are usable
        exactly where Java's ranker saw them ready, on every stored decision;
        rebuilt from the observation alone (as before T-206) they are not in
        the decisions of the readiness class."""
        differ = set()
        for d in _fixture()["decisions"]:
            assert _view_differs(d) == [], _ident(d)
            if _view_differs(rc.as_collected(d)):
                differ.add(_ident(d))
        assert differ == {_ident(d) for d in _fixture()["decisions"] if d["cls"] == "readiness"}
        assert len(differ) == FIXTURE_CLASSES["readiness"]

    def test_impose_readiness_rule(self):
        """Not ready (``-``) or destroyed (``D``): out, the mount destroyed;
        ready, or not ready only because it was used / fired this round
        (``U`` / ``F``, not in a movement phase): left alone; the AMS out for
        ``D``; a record without flags left alone."""
        def unit():
            return Unit(template=UNIT_TEMPLATES["Preta C-PRT-O Invictus"], entity_id=1, owner=0)
        u = unit()
        java = u.to_obs_dict()["weapons"]
        names = [{"name": w["name"], "location": w["location"]} for w in java]
        # Java's list: the Preta's AMS sits between its PPCs
        ams = {"name": "Anti-Missile System", "location": 1}
        recs = names[:1] + [ams] + names[1:]
        flags = ["----"] + ["-D--"] + ["R---"] + ["-U--"] * (len(names) - 2)
        assert ps.impose_readiness(u, {"weapons": recs, "eweap": ",".join(flags) + ","}) == [0]
        assert u.weapon_mount_destroyed[0] and u.weapon_destroyed[0]
        assert not any(u.weapon_mount_destroyed[1:]) and u.ams_destroyed
        assert weapon_unusable(u.to_obs_dict()["weapons"][0], u.to_obs_dict())
        v = unit()
        assert ps.impose_readiness(v, {"weapons": recs}) == [] and not any(v.weapon_mount_destroyed)
        with pytest.raises(ValueError):
            ps.impose_readiness(v, {"weapons": recs[:-1], "eweap": ",".join(flags)})


class TestRanks:
    def test_readiness_class(self):
        """The decisions of the readiness class: Java's ranks as collected
        and with Java's readiness."""
        assert _readiness_ranks() == READINESS_RANKS

    def test_range_zero_class(self):
        """The decisions with a live maximum weapon range of 0 or a cached
        one not the live one: every decision not rank-exact is pinned with its
        cause (docs/TODO.md)."""
        got, tot = _range_zero_ranks()
        assert got == RESIDUES
        assert dict(tot) == RANK_TOTALS


# Seeded errors, independent of tests/sim_validation/pre_merge.py: one term of
# her path score replaced by a wrong variant (the term zeroed, the discount
# off); the range-0 / stale comparison then has this many decisions not
# rank-exact (2 with the true rules, ``RESIDUES``).
RULE_VARIANTS = {
    "hold credit zeroed": ([("position_hold_credit", lambda *a, **k: (0.0, 0.0, None))], 17),
    "closing incentive zeroed": ([("close_range_incentive", lambda *a, **k: (0.0, None, None))], 130),
    "physical estimates zeroed": ([("my_physical_damage_of", lambda *a, **k: 0.0),
                                   ("their_physical_threat", lambda *a, **k: 0.0)], 31),
    "unmoved-enemy discounts off": ([("attacker_movement_damage_discount", lambda *a, **k: 1.0),
                                     ("incoming_fire_terrain_discount", lambda *a, **k: 1.0)], 37),
}


class TestRuleSensitivity:
    @pytest.mark.parametrize("variant", list(RULE_VARIANTS))
    def test_a_wrong_rule_is_reported(self, monkeypatch, variant):
        """The merged-Java ranks notice each ported term of her score
        (hold credit T-331, closing incentive T-214, physical terms T-213,
        unmoved-enemy discounts T-332): with the term wrong, the pinned number
        of decisions is no longer rank-exact."""
        from megamek_gym.sim import princess
        patches, off = RULE_VARIANTS[variant]
        for attr, fn in patches:
            monkeypatch.setattr(princess, attr, fn)
        got, _tot = _range_zero_ranks()
        assert len(got) == off > len(RESIDUES)
