"""Java's moves from street and roof starts on City (Downtown), replayed on
Java's dice (no JVM; docs/experiments/2026-12-17-t950-standup-roof.md, review).

Every movement decision of the stored Downtown games (megamek 6463b6e96d,
tests/data/street_move_states.json.gz, built by
tools/validation/street_move_states.py) of a unit that is not inside a
building -- on the street or on a roof, standing or prone -- whose move Java's
records single out (``test_buildings_inside.inside_move``: the end state, the
MP and distance while the round lasts, the skid checks, a failed get-up) is
played through ``Game._execute_move`` on Java's dice in the roll log's order
and compared with Java's state after it (``test_buildings_inside.check``: both
units' hex, elevation, facing, prone, armor and structure, pilot hits; the
buildings; no die left over). One get-up attempt per decision: Java's further
turn after a failed one is a decision of its own.

Until 2026-12-17 a mek that stood up and stepped onto a roof stopped there,
prone (T-950); no test replayed these moves. ``TestSeededErrors`` shows the
replay notices that rule and the run-with-damage roll.

Decisions left out, each by a cause named before the replay (counted and
pinned), never by the replay's result:

* a continued turn (the unit has spent MP: Java's further turn after a fall
  or a failed get-up; the sim plays it inside the first decision);
* weapon fire in the same log (the next observation is after the firing
  phase);
* an ammunition explosion (Java logs the critical after the explosion's dice:
  the log's order is not the dice's; as ``TestSkidIntoBuilding``);
* an "entering Rubble" roll (not ported: TODO.md T-009);
* a heat-phase roll in the log ("reactor shutdown": the next observation is
  the next round's; the replay plays the movement phase only);
* a skid into a unit (the charge's to-hit dice are not in this replay's dice
  stream; tests/test_skid_unit.py replays them).

Of the 285 prone decisions, 163 are replayed (157 identified moves, 6 skids);
of the 3,080 standing ones, 2,328 (2,169 and 159 skids); ``EXPECTED`` pins every
class. The rest: a continued turn (73 prone), weapon fire (20 / 258), several
moves of the sim's list ending in Java's state (11 / 423), the causes above
and a few decisions whose end state no move of the list (or no get-up of it)
gives.

The replays that differ from Java are ``KNOWN``, each with its to-do; the
test fails when one is fixed or a new one appears. A move that falls at its
end hex (running with damage, a jump's landing) is identified by the facing
whose turn to Java's fall facing gives the fall's hit side, and by the roll
being one the move makes (``FALL_MOVES``; until 2026-12-17 the harness took
Java's facing after the fall for the move's; the t950 entry, "Falls at the
end hex").
"""

from __future__ import annotations

from collections import Counter

import pytest

from megamek_gym.pytest_plugin import megamek_dir_for
from megamek_gym.sim import game_movement, game_psr
from tests.test_buildings_inside import _game, check, inside_move
from tools.validation.building_states import SKID_TRIGGER
from tools.validation.street_move_states import FIXTURE, load_fixture

#: replays that differ from Java: record id -> to-do
KNOWN: dict = {}

#: the replay is split into chunks so xdist can spread it
CHUNKS = 3


@pytest.fixture(scope="module")
def fixture(request):
    try:
        megamek_dir = megamek_dir_for(request.config)
    except ValueError:
        megamek_dir = None
    if not megamek_dir or not FIXTURE.exists():
        pytest.skip("needs the megamek tree (board files) and the street-move fixture")
    return megamek_dir, load_fixture()


def _skip(rec) -> str | None:
    """Why a decision is not replayed (a cause named before the replay)."""
    log = rec["roll_log"]
    if rec["before"]["mp_used"] > 0:
        return "continued turn"
    if log["weapon_attacks"]:
        return "weapon fire in the same log"
    if any(c["source"] == "explosion" for c in log["crew_damage"]):
        return "ammunition explosion"
    if any(p["trigger"] == "entering Rubble" for p in log["psrs"]):
        return "rubble roll (T-009)"
    if any(p["trigger"] == "reactor shutdown" for p in log["psrs"]):
        return "heat-phase roll in the log"
    if log["physical_attacks"]:
        return "skid into a unit (test_skid_unit)"
    return None


def classify(rec, megamek_dir) -> tuple[str, list]:
    """(class, differences) of one decision."""
    posture = "prone" if rec["before"]["prone"] else "standing"
    why = _skip(rec)
    if why:
        return f"{posture}: skipped, {why}", []
    game, me, _you = _game(megamek_dir, rec)
    move, why = inside_move(rec, game, me)
    if move is None:
        return f"{posture}: not identified, {why}", []
    if isinstance(move, list):
        # a failed skid check whose path before the failure the records leave
        # open: the candidates whose skid replays Java's
        def replays(m):
            try:
                return not check(rec, megamek_dir, move=m, single_attempt=True)[0]
            except (IndexError, ValueError, AssertionError):
                return False                # Java's dice ran out or out of step
        good = [m for m in move if replays(m)]
        if not good:
            return f"{posture}: skid", [f"no candidate of {len(move)} replays Java's skid"]
        return f"{posture}: skid{' (several paths)' if len(good) > 1 else ''}", []
    diffs, _info = check(rec, megamek_dir, move=move, single_attempt=True)
    return f"{posture}: replayed", diffs


def _run(megamek_dir, records):
    n, bad = Counter(), {}
    for r in records:
        kind, diffs = classify(r, megamek_dir)
        n[kind] += 1
        if diffs:
            bad[r["id"]] = diffs
    return n, bad


def test_fixture(fixture):
    _, fx = fixture
    assert fx["games"] == 157
    assert fx["counts"] == {
        "prone: decisions": 285, "prone: left out, skid into a building (building_states)": 3,
        "standing: decisions": 3080, "standing: left out, an ejected pilot on the board": 2,
        "standing: left out, skid into a building (building_states)": 58}
    assert len(fx["records"]) == 3302


@pytest.mark.parametrize("k", range(CHUNKS))
def test_moves_replayed_on_javas_dice(fixture, k):
    """Every identified move of chunk *k* ends in Java's state on Java's
    dice, but ``KNOWN``; the classes of the chunk's decisions are pinned
    (``EXPECTED[k]``; their sum is in the module docstring)."""
    megamek_dir, fx = fixture
    records = fx["records"][k::CHUNKS]
    n, bad = _run(megamek_dir, records)
    known = {r["id"] for r in records} & set(KNOWN)
    assert set(bad) == known, ({i: d for i, d in bad.items() if i not in known}
                               or known - set(bad))
    assert dict(n) == EXPECTED[k], dict(n)


#: the classes of the 3,302 decisions (2026-12-17, master 8dfce91c; a move that
#: falls at its end hex identified by the fall's turn, branch t954-t955: 3 more
#: replayed), chunk by chunk
EXPECTED: list = [
    {
        'prone: not identified, a failed get-up with no get-up listed': 3,
        "prone: not identified, no move of the sim's list ends in Java's state": 1,
        "prone: not identified, several moves end in Java's state": 4,
        'prone: replayed': 46,
        'prone: skid': 1,
        'prone: skipped, ammunition explosion': 1,
        'prone: skipped, continued turn': 27,
        'prone: skipped, rubble roll (T-009)': 1,
        'prone: skipped, weapon fire in the same log': 10,
        "standing: not identified, several moves end in Java's state": 135,
        'standing: replayed': 743,
        'standing: skid': 24,
        'standing: skid (several paths)': 23,
        'standing: skipped, heat-phase roll in the log': 1,
        'standing: skipped, rubble roll (T-009)': 1,
        'standing: skipped, weapon fire in the same log': 80,
    },
    {
        'prone: not identified, a failed get-up with no get-up listed': 5,
        "prone: not identified, several moves end in Java's state": 3,
        'prone: replayed': 59,
        'prone: skid (several paths)': 1,
        'prone: skipped, continued turn': 27,
        'prone: skipped, weapon fire in the same log': 6,
        "standing: not identified, several moves end in Java's state": 138,
        'standing: replayed': 701,
        'standing: skid': 31,
        'standing: skid (several paths)': 32,
        'standing: skipped, rubble roll (T-009)': 6,
        'standing: skipped, skid into a unit (test_skid_unit)': 1,
        'standing: skipped, weapon fire in the same log': 91,
    },
    {
        'prone: not identified, a failed get-up with no get-up listed': 1,
        "prone: not identified, no move of the sim's list ends in Java's state": 2,
        "prone: not identified, several moves end in Java's state": 4,
        'prone: replayed': 52,
        'prone: skid': 2,
        'prone: skid (several paths)': 2,
        'prone: skipped, ammunition explosion': 1,
        'prone: skipped, continued turn': 19,
        'prone: skipped, weapon fire in the same log': 4,
        "standing: not identified, several moves end in Java's state": 149,
        'standing: replayed': 725,
        'standing: skid': 27,
        'standing: skid (several paths)': 22,
        'standing: skipped, ammunition explosion': 2,
        'standing: skipped, rubble roll (T-009)': 1,
        'standing: skipped, weapon fire in the same log': 87,
    },
]


class TestSeededErrors:
    """The replay notices a rule changed by one step."""

    @staticmethod
    def _diffs(fixture, ids):
        megamek_dir, fx = fixture
        recs = [r for r in fx["records"] if r["id"] in ids]
        assert len(recs) == len(ids)
        return {r["id"]: classify(r, megamek_dir)[1] for r in recs}

    def test_stood_up_unit_stays_prone(self, fixture, monkeypatch):
        """T-950 (seeded error E1): a get-up that passes leaves the unit prone
        through the steps of its move (and after them)."""
        for name in ("_resolve_movement_psrs", "_inside_move_steps"):
            orig = getattr(game_movement.MovementPhaseMixin, name)

            def steps(self, unit, *a, _orig=orig, just_stood=False, **kw):
                if just_stood:
                    unit.prone = True
                return _orig(self, unit, *a, just_stood=just_stood, **kw)
            monkeypatch.setattr(game_movement.MovementPhaseMixin, name, steps)
        diffs = self._diffs(fixture, STAND_UP_MOVES)
        assert all(diffs.values()), {i: d for i, d in diffs.items() if not d}

    def test_fall_does_not_turn(self, fixture, monkeypatch):
        """A fall leaves the unit facing as it was (no turn by the fall's
        die): every fall of ``FALL_MOVES`` onto a side other than the front
        ends on another facing than Java's."""
        orig = game_psr.PsrMixin._fall_facing_and_damage

        def no_turn(self, unit, *a, **kw):
            facing = unit.facing
            out = orig(self, unit, *a, **kw)
            unit.facing = facing
            return out
        monkeypatch.setattr(game_psr.PsrMixin, "_fall_facing_and_damage", no_turn)
        turned = [i for i, side in FALL_MOVES.items() if side != "front"]
        diffs = self._diffs(fixture, turned)
        assert all(diffs.values()), {i: d for i, d in diffs.items() if not d}

    def test_no_run_damage_roll(self, fixture, monkeypatch):
        """No roll for running with a damaged hip or gyro after the steps."""
        monkeypatch.setattr(game_movement.MovementPhaseMixin, "_resolve_run_damage_psr",
                            lambda self, unit: None)
        diffs = self._diffs(fixture, RUN_DAMAGE_MOVES)
        assert all(diffs.values()), diffs


#: identified stand-up moves (get-up passed, the unit walks or runs on), among
#: them the Locust's run onto the roofs of T-950
STAND_UP_MOVES: tuple = (
    'skid/dt_hbk_0:19',
    'skid/dt_hbk_1:5',
    'skid/dt_jenner_1:6',
    'skid/dt_locust_1:5',
    'skid/dt_preta_0:8',
    'skid/dt_preta_1:10',
    'skid/dt_preta_1:6',
    'skid/dt_preta_3:10',
    'skid/dt_treb_0:12',
    'skid/dt_treb_1:11',
    'skid/dt_treb_4:8',
    'topup/downtown_hbk_hbk_s0_0:34',
    'topup/downtown_hbk_hbk_s0_6:32',
    'topup/downtown_hbk_hbk_s1_0:6',
    'topup/downtown_hbk_hbk_s1_0:7',
    'topup/downtown_hbk_hbk_s1_4:5',
    'topup/downtown_hbk_hbk_s1_6:2',
    'topup/downtown_hbk_hbk_s1_7:21',
    'topup/downtown_hbk_treb_s6_0:2',
    'topup/downtown_hbk_treb_s6_1:6',
    'topup/downtown_hbk_treb_s6_2:26',
    'topup/downtown_hbk_treb_s6_2:5',
    'topup/downtown_jenner_hbk_s3_4:12',
    'topup/downtown_jenner_hbk_s3_5:2',
    'topup/downtown_jenner_jenner_s1_2:10',
    'topup/downtown_jenner_jenner_s1_2:13',
    'topup/downtown_jenner_jenner_s1_2:16',
    'topup/downtown_jenner_jenner_s1_2:3',
    'topup/downtown_jenner_jenner_s1_2:8',
    'topup/downtown_locust_jenner_s4_1:27',
    'topup/downtown_locust_jenner_s4_1:8',
    'topup/downtown_locust_jenner_s4_3:11',
    'topup/downtown_locust_jenner_s4_5:3',
    'topup/downtown_locust_locust_s0_2:12',
    'topup/downtown_locust_locust_s1_1:2',
    'topup/downtown_locust_locust_s1_7:4',
    'topup/downtown_preta_hbk_s2_2:22',
    'topup/downtown_preta_hbk_s2_3:7',
    'topup/downtown_preta_hbk_s2_4:3',
    'topup/downtown_preta_hbk_s2_5:6',
    'topup/downtown_preta_preta_s0_0:21',
    'topup/downtown_preta_preta_s0_0:30',
    'topup/downtown_preta_preta_s0_6:8',
    'topup/downtown_preta_preta_s1_1:6',
    'topup/downtown_preta_preta_s1_1:8',
    'topup/downtown_preta_preta_s1_2:19',
    'topup/downtown_preta_preta_s1_2:27',
    'topup/downtown_preta_preta_s1_5:13',
    'topup/downtown_preta_preta_s1_5:18',
    'topup/downtown_preta_preta_s1_5:3',
    'topup/downtown_preta_preta_s1_7:13',
    'topup/downtown_preta_preta_s1_7:15',
    'topup/downtown_treb_treb_s0_0:22',
    'topup/downtown_treb_treb_s0_1:29',
    'topup/downtown_treb_treb_s0_2:37',
    'topup/downtown_treb_treb_s0_5:35',
    'topup/downtown_treb_treb_s1_2:2',
    'topup/downtown_treb_treb_s1_2:24',
    'topup/downtown_treb_treb_s1_2:31',
    'topup/downtown_treb_treb_s1_2:9',
    'topup/downtown_treb_treb_s1_4:18',
    'topup/downtown_treb_treb_s1_4:2',
    'topup/downtown_treb_treb_s1_4:6',
    'topup/downtown_treb_treb_s1_5:14',
    'topup/downtown_treb_treb_s1_5:28',
    'topup/downtown_treb_treb_s1_6:11',
    'topup/downtown_treb_treb_s1_6:37',
    'topup/downtown_urbie_locust_s7_2:8',
    'topup/downtown_urbie_locust_s7_3:2',
    'topup/downtown_urbie_locust_s7_4:12',
    'topup/downtown_urbie_urbie_s0_2:15',
    'topup/downtown_urbie_urbie_s0_2:25',
    'topup/downtown_urbie_urbie_s0_4:20',
    'topup/downtown_urbie_urbie_s0_7:12',
    'topup/downtown_urbie_urbie_s0_7:24',
    'topup/downtown_urbie_urbie_s1_1:5',
)
#: identified moves with a "running with damaged hip actuator or gyro" roll
RUN_DAMAGE_MOVES: tuple = (
    'topup/downtown_jenner_jenner_s1_6:31',
    'topup/downtown_preta_hbk_s2_2:21',
    'topup/downtown_preta_hbk_s2_2:32',
    'topup/downtown_preta_hbk_s2_2:34',
    'topup/downtown_preta_preta_s1_2:27',
    'topup/downtown_preta_preta_s1_2:33',
    'topup/downtown_treb_treb_s1_5:18',
    'topup/downtown_treb_treb_s1_5:20',
    'topup/downtown_treb_treb_s1_5:25',
)
#: identified moves that fall at their end hex (a roll after the steps: running
#: with damage, a jump's landing), with the side the fall lands on; Java's
#: facing after the move is the fall's (until 2026-12-17 the harness took it
#: for the move's)
FALL_MOVES: dict = {
    'topup/downtown_preta_hbk_s2_2:36': 'right',      # a 4-MP run, walk MP 3
    'topup/downtown_preta_preta_s1_2:35': 'right',
    'topup/downtown_treb_treb_s1_5:13': 'rear',
    'topup/downtown_treb_treb_s1_5:20': 'front',
    'topup/downtown_treb_treb_s1_5:25': 'front',
    'topup/downtown_urbie_urbie_s0_4:35': 'left',     # prone start, get-up passed
    'topup/downtown_urbie_urbie_s1_2:11': 'right',    # landing with a damaged leg
    'topup/downtown_urbie_urbie_s1_3:26': 'right',    # jumping into depth 2 water
}


def test_fall_moves(fixture):
    """The identified moves of the fixture's decisions with a fall (not a
    skid's or a get-up's; replayed, no cause to leave them out) are
    ``FALL_MOVES``, and each replays Java's state on Java's dice. (The two
    prone "Rubble" falls of a stand-up are not identified.)"""
    megamek_dir, fx = fixture
    found = {}
    for r in fx["records"]:
        eid = r["before"]["id"]
        falls = [p for p in r["roll_log"]["psrs"] if p["entity_id"] == eid and not p["passed"]
                 and p["fall_facing"] >= 0]
        if not falls or _skip(r) or falls[0]["trigger"] in (SKID_TRIGGER, "getting up"):
            continue
        kind, diffs = classify(r, megamek_dir)
        if kind.endswith("replayed"):
            assert not diffs, (r["id"], diffs)
            found[r["id"]] = next(h["side"] for h in r["roll_log"]["hit_locations"]
                                  if h["entity_id"] == eid and h["seq"] > falls[0]["seq"])
    assert found == FALL_MOVES
