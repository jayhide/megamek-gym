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
(``tools/validation/princess_range_cache.py build``): of the 7,789 decisions of
the T-013 collection (800 Java games, megamek ``9d1d9e9efe``,
``MEGAMEK_RL_DEBUG=paths,physk``; 2026-11-30 entry, addendum 2026-12-14) the 20
in which Java's readiness turns out an RL weapon that the observation calls
usable, and the 151 others with a live maximum weapon range of 0 (hers or the
enemy's). The older fixtures were collected without the physk dump: their RL
units stay as the observation has them (R1, ``test_princess_hazard``).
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


@pytest.fixture(autouse=True)
def _pre_merge_java(monkeypatch):
    """The decisions are the pre-merge Java's (T-208): her jumps into water
    (the BattleForce 2 deck's climb-off landings, ``princess_paths
    ._climb_off_landings``) rolled on the walking table there; the merged
    Java's flat 0 (T-211) changes her success probabilities and ranks on
    them. Replayed under the old rule (``tests/sim_validation/pre_merge.py``)
    until re-collected; the merged rule's difference:
    ``test_the_merged_jump_rule_differs``."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    pre_merge_rules(monkeypatch, cover=False, unmoved=True)
    from tests.sim_validation.pre_merge import pre_merge_longrange
    pre_merge_longrange(monkeypatch)  # the pre-merge long-range search (2026-12-16-port-longrange-destinations)


def _ident(d: dict) -> tuple:
    return (d["scenario"], d["unit"].split()[0], d["seed"], d["round"], d["k"])


def _view_differs(d: dict) -> list:
    """The RL unit's weapons whose usability in the rebuilt unit
    (``reward.weapon_unusable``; the AMS: ``ams_ready``) is not Java's
    ``isReady`` (``eweap``) -- ammunition aside, which ``isReady`` does not
    read."""
    import tests.test_princess_longrange as tl
    o = tl._units(d)[1].to_obs_dict()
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
    """The range-0 class (``test_range_zero_class``): the decisions not
    rank-exact, and the totals."""
    got, tot = {}, Counter()
    for d in _fixture()["decisions"]:
        if d["cls"] != "range 0":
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

FIXTURE_CLASSES = {"readiness": 20, "range 0": 151}
# Under each merged rule alone (the old-record controls): the readiness
# class's end states rank-exact (as collected, with Java's readiness;
# 2,990 / 4,028 under the pre-merge rules), the range-0 class's end states
# exact and decisions with every rank exact: the rule the switch owns
READINESS_MERGED = {"jump": (2966, 3974), "closing": (72, 72), "physical": (2195, 3085),
                    "hold": (2990, 4008), "water": (2958, 3961)}
RANGE_ZERO_MERGED = {"unmoved": (11616, 122)}

# The readiness class: per decision (reason not compared, end states compared,
# rank-exact) rebuilt from the observation alone (as collected, before T-206)
# and with Java's readiness. 18 compared: every rank exact 7 -> 17, end states
# exact 2,990 -> 4,028 of 4,143. Gone: R1's class, +4.2 on every rank (the RL
# unit's last weapon out in Java, counted by the sim: its live range 0 in Java,
# 3 or 15 in the sim): bridge UrbanMech 4/6, Woodland UrbanMech 0/8, bridge
# Trebuchet 285/2; and smaller: +0.84 (a Locust's machine gun x 0.42: bridge
# 8/19, 19/3, pond 13/8, corner 16/12, Woodland 4/9; the Preta's AMS, Woodland
# 15/4), +2.52 (north Trebuchet 11/16). Left: bridge Jenner 14/11, success
# probability (the decoration order, below).
READINESS_RANKS = {
    # the decorations' HashSet<MovePath> order (identity hashes) decides which
    # path to an end state seeds the success-probability cache: not reproducible
    ("bridge", "Jenner", 14, 11, 0): ((None, 534, 419), (None, 534, 419)),
    ("bridge", "Jenner", 18, 18, 0): ((None, 303, 303), (None, 303, 303)),
    ("bridge", "Locust", 8, 19, 0): ((None, 424, 364), (None, 424, 424)),
    ("bridge", "Locust", 19, 3, 0): ((None, 512, 280), (None, 512, 512)),
    ("bridge", "Trebuchet", 139, 5, 0): ((None, 101, 101), (None, 101, 101)),
    ("bridge", "Trebuchet", 227, 6, 0): ((None, 37, 37), (None, 37, 37)),
    ("bridge", "Trebuchet", 266, 3, 0): ((None, 16, 16), (None, 16, 16)),
    ("bridge", "Trebuchet", 285, 2, 0): ((None, 245, 1), (None, 245, 245)),
    ("bridge", "UrbanMech", 4, 6, 0): ((None, 111, 6), (None, 111, 111)),
    ("corner", "Locust", 16, 12, 0): ((None, 345, 316), (None, 345, 345)),
    ("corner", "Preta", 1, 2, 0): ((None, 57, 57), (None, 57, 57)),
    ("north", "Hunchback", 2, 5, 0): ((None, 18, 18), (None, 18, 18)),
    ("north", "Trebuchet", 11, 16, 0): ((None, 77, 5), (None, 77, 77)),
    ("pond", "Locust", 12, 12, 0): ((None, 98, 98), (None, 98, 98)),
    # her second and third decision of the round (a failed movement before):
    # her unit has moved, the sim has no such decision
    ("pond", "Locust", 12, 12, 1): (("her unit has moved", 0, 0), ("her unit has moved", 0, 0)),
    ("pond", "Locust", 12, 12, 2): (("her unit has moved", 0, 0), ("her unit has moved", 0, 0)),
    ("pond", "Locust", 13, 8, 0): ((None, 504, 452), (None, 504, 504)),
    ("wood", "Locust", 4, 9, 0): ((None, 382, 200), (None, 382, 382)),
    ("wood", "Preta", 15, 4, 0): ((None, 374, 317), (None, 374, 374)),
    ("wood", "UrbanMech", 0, 8, 0): ((None, 5, 0), (None, 5, 5)),
}

# The range-0 class (no RL weapon differs; readiness changes nothing here):
# every decision not rank-exact, (end states compared, rank-exact). All on
# BattleForce 2 (reproduce with ``princess_range_cache.py explain``). Until
# 2026-12-15 also 25 decisions whose success probability was counted on one
# side only: a walk path the collapse rule drops seeded the sim's probability
# cache (Java fills it in validatePaths), and a bridge-wrapped jump onto the
# deck (2,6) rolls for the water in Java (princess_paths._climb_off_landings).
RESIDUES = {
    # T-250: the sim's forward search keeps four run paths entering the deck
    # (2,6) from (1,5) that Java's list does not hold; their skid roll seeds
    # the cache of the backward walks to the same end states (+42)
    ("north", "Locust", 17, 35, 0): (433, 429),
    # Princess's precognition thread behind the game: the RL unit's potential
    # end states (the flank-kick term of evaluateUnmovedEnemy) are those of an
    # earlier state of it -- prone in place (UrbanMech: exact with the prone
    # unit's reach), its hex before its last move (Locust: exact from (2,12)
    # facing 3). A thread race, not a rule: 9 of the 11 comparable stored
    # decisions use the fresh state (2026-11-30 entry, addendum 2026-12-15)
    ("corner", "UrbanMech", 3, 28, 0): (105, 25),
    ("corner", "Locust", 4, 25, 0): (3, 1),
}

RANK_TOTALS = {"compared": 148, "end states": 12384, "end states exact": 12298,
               "every rank exact": 145, "not compared: her unit has moved": 2,
               "not compared: stale list": 1}


class TestReadiness:
    def test_fixture(self):
        data = _fixture()
        assert Counter(d["cls"] for d in data["decisions"]) == FIXTURE_CLASSES
        assert data["meta"]["megamek_git"] == ["9d1d9e9efe"]
        assert data["meta"]["collected"] == 7789

    def test_rebuilt_unit_is_javas_view(self):
        """With Java's readiness the rebuilt RL unit's weapons are usable
        exactly where Java's ranker saw them ready, on every stored decision;
        rebuilt from the observation alone (as before T-206) they are not in
        the 20 decisions of the readiness class."""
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
    def test_the_merged_jump_rule_differs(self, monkeypatch):
        """Under the merged Java's jump-into-water rule (T-211) alone the
        readiness class no longer replays as recorded: the old-rule pin is
        load-bearing."""
        from megamek_gym.sim import game_movement, movement, princess_paths
        from tests.sim_validation.pre_merge import _own
        for mod in (movement, game_movement, princess_paths):
            monkeypatch.setattr(mod, "jump_water_psr_modifier", _own("NEW_JUMP_WATER"))
        assert _exact_totals(_readiness_ranks()) == READINESS_MERGED["jump"]

    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        assert _exact_totals(_readiness_ranks()) == READINESS_MERGED["closing"]

    def test_the_merged_unmoved_rule_differs(self, monkeypatch):
        """Under the merged Java's unmoved-enemy discounts (T-332)
        the pre-merge records no longer replay as pinned: the ``unmoved``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_unmoved
        merged_unmoved(monkeypatch)
        _got, tot = _range_zero_ranks()
        assert (tot["end states exact"], tot["every rank exact"]) == RANGE_ZERO_MERGED["unmoved"]

    def test_the_merged_physical_rule_differs(self, monkeypatch):
        """Under the merged Java's physical path terms (T-213: best of kick /
        punches / club, the priced threat, no gate) the pre-merge records no
        longer replay as pinned: the ``physical`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_physical
        merged_physical(monkeypatch)
        assert _exact_totals(_readiness_ranks()) == READINESS_MERGED["physical"]

    def test_the_merged_hold_rule_differs(self, monkeypatch):
        """Under the merged Java's position-hold credit (T-331: a zero-hex
        path in contact earns its exchange) the pre-merge records no longer
        replay as pinned: the ``hold`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_hold
        merged_hold(monkeypatch)
        assert _exact_totals(_readiness_ranks()) == READINESS_MERGED["hold"]

    def test_the_merged_water_rule_differs(self, monkeypatch):
        """Under the merged Java's water estimates (T-334 / T-351: the
        water-entry forgiveness, upstream's water hazard) the pre-merge
        records no longer replay as pinned: the ``water`` switch is
        load-bearing."""
        from tests.sim_validation.pre_merge import merged_water
        merged_water(monkeypatch)
        assert _exact_totals(_readiness_ranks()) == READINESS_MERGED["water"]

    def test_readiness_class(self):
        """The 20 decisions of the readiness class: Java's ranks as collected
        and with Java's readiness."""
        assert _readiness_ranks() == READINESS_RANKS

    def test_range_zero_class(self):
        """The 151 decisions with a live maximum weapon range of 0: every
        decision not rank-exact is pinned with its cause (docs/TODO.md)."""
        got, tot = _range_zero_ranks()
        assert got == RESIDUES
        assert dict(tot) == RANK_TOTALS
