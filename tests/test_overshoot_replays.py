"""The replays pin the armor a hit overflowed against Java's own records.

Java writes ARMOR_DESTROYED (-3) as the armor of a live location a hit
overflowed (TWDamageManager.java:3548-3561; exactly used up it writes 0,
:3492-3507), front or rear by the hit's side; the sim keeps 0 and
``Unit.armor_overshot`` (``firing.apply_damage``). The three replay
comparators -- weapon fire (``fire_exchange``), physical attacks
(``physical_exchange``) and falls / hull breaches (``breach_replay.compare_end``)
-- compare a live location exactly, Java's raw values against
``reconstruct.java_armor`` (``reconstruct.compared_armor``).

Here, on the stored fixtures (no JVM): how many compared locations carry a
live -3 (so the comparison has something to bite on), and two mutation
controls the replays must catch: the flag also set on a hit that exactly used
the armor up, and a rear hit's flag set on the front armor instead.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from contextlib import contextmanager

import pytest

from megamek_gym.sim import firing, game_movement, game_psr, melee
from megamek_gym.sim.unit import Location
from tests.sim_validation import breach_replay, fire_exchange, physical_exchange, reconstruct

# every module that holds its own name for firing.apply_damage
_DAMAGE_MODULES = (firing, melee, game_psr, game_movement)
_COMPARATORS = (fire_exchange, physical_exchange, breach_replay)


@contextmanager
def _mutated(kind: str):
    """``apply_damage`` with the flag wrong: ``exact`` also flags armor a hit
    used up exactly (Java: 0); ``rear_side`` moves a rear hit's new flag to
    the front armor."""
    orig = firing.apply_damage

    def wrapped(target, loc, damage, rear=False, *args, **kwargs):
        before = [list(a) for a in target.armor]
        flags = [list(f) for f in target.armor_overshot]
        out = orig(target, loc, damage, rear, *args, **kwargs)
        for lo in Location:
            if target.loc_destroyed[lo]:
                continue
            if kind == "exact":
                for i in (0, 1):
                    if before[lo][i] > 0 and target.armor[lo][i] == 0:
                        target.armor_overshot[lo][i] = True
            elif target.armor_overshot[lo][1] and not flags[lo][1]:
                target.armor_overshot[lo] = [True, False]
        return out

    for m in _DAMAGE_MODULES:
        assert m.apply_damage is orig, m.__name__
        m.apply_damage = wrapped
    try:
        yield
    finally:
        for m in _DAMAGE_MODULES:
            m.apply_damage = orig


@contextmanager
def _counting(counts: Counter):
    """Count the compared live locations whose Java armor reads -3."""
    orig = reconstruct.compared_armor

    def counting(unit, loc, a):
        if a["internal"] > 0:
            counts["front"] += a["armor"] == reconstruct.ARMOR_DESTROYED
            counts["rear"] += (a.get("rear_armor") or 0) == reconstruct.ARMOR_DESTROYED
        return orig(unit, loc, a)

    for m in _COMPARATORS:
        assert m.compared_armor is orig, m.__name__
        m.compared_armor = counting
    try:
        yield
    finally:
        for m in _COMPARATORS:
            m.compared_armor = orig


# --- the three fixture sets -------------------------------------------------

def _physical_games() -> dict:
    from tests.test_physical_replay_games import FIXTURE
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)["games"]


def _physical() -> dict[str, list[str]]:
    """Errors per stored physical game (Princess direction), without the
    games' pinned ones (``test_physical_replay_games.KNOWN``, T-661)."""
    from megamek_gym.sim.board import BOARD
    from tests.test_physical_replay_games import _new_errors
    out = {}
    for tag, rec in _physical_games().items():
        out[tag] = _new_errors(physical_exchange.validate_physical_trace(
            physical_exchange.trace_from_record(rec), BOARD).errors, tag)
    return out


def _fire() -> dict[str, list[str]]:
    """Errors per stored building fire duel (weapon-fire replay)."""
    from tests.test_buildings_fire import DUELS, _replay
    return {name: _replay(name).errors for name in sorted(DUELS)}


def _breach() -> dict[str, list[str]]:
    """Errors per breach episode (``replay``) and per move (``replay_move``):
    pre-merge Java records, replayed under that Java's jump-into-water rule
    (T-211; ``tests/sim_validation/pre_merge.py``, T-350)."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    with pytest.MonkeyPatch.context() as m:
        pre_merge_rules(m, cover=False)
        return _breach_records()


def _breach_records() -> dict[str, list[str]]:
    from tests.test_breach_replay import _episodes, _with_move
    from tests.sim_validation import corpus as C
    out = {}
    for k, ep in enumerate(_episodes()):
        errs, _how = breach_replay.replay(ep, C.board_for(ep["board"]))
        out[f"episode {k}"] = errs
    for k, ep in enumerate(_with_move()):
        out[f"move {k}"] = breach_replay.replay_move(ep, C.board_for(ep["board"]), [])
    return out


SETS = {"physical": _physical, "fire": _fire, "breach": _breach}

# compared live locations with Java's -3, front / rear, per set
LIVE_OVERSHOOT = {
    # physical and fire: the sets re-collected 2026-12-16 on the merged Java
    "physical": {"front": 1095, "rear": 214},
    "fire": {"front": 27, "rear": 24},
    "breach": {"front": 1550, "rear": 111},
}

# what each mutation makes fail, per set: the number of games / duels /
# episodes and moves with an error (breach: 13 + 13 and 6 + 7)
CAUGHT = {
    ("physical", "exact"): 67, ("physical", "rear_side"): 53,
    ("fire", "exact"): 7, ("fire", "rear_side"): 6,
    ("breach", "exact"): 26, ("breach", "rear_side"): 13,
}


@pytest.mark.parametrize("name", sorted(SETS))
def test_replays_compare_live_overshoot(name):
    """The replays pass, and compare Java's -3 front and rear armor."""
    counts: Counter = Counter()
    with _counting(counts):
        errors = {k: v for k, v in SETS[name]().items() if v}
    assert errors == {}
    assert dict(counts) == LIVE_OVERSHOOT[name]


@pytest.mark.parametrize("name, kind", sorted(CAUGHT))
def test_mutation_caught(name, kind):
    with _mutated(kind):
        failed = {k: v for k, v in SETS[name]().items() if v}
    assert len(failed) == CAUGHT[(name, kind)]
    for k, errs in failed.items():
        assert any("armor" in e and "-3" in e for e in errs), (k, errs[:4])
