"""The piloting roll for running with a damaged hip or gyro, when the move is
played (no JVM).

Java: ``MovePathHandler.java:516-520`` ("if we ran with destroyed hip or gyro,
we need a psr") -> ``Entity.checkRunningWithDamage`` (Entity.java:8171-8193)
-> ``doSkillCheckInPlace`` (TWGameManager.java:8692-8756).  Sim:
``MovementPhaseMixin._resolve_run_damage_psr``.

On Java's dice: 77 stored Java moves with the roll (41 with a gyro hit only,
34 with a hip, 45 of a unit that gets up first), replayed through
``Game._execute_move`` in ``tests/test_breach_replay.py::TestRunningWithDamage``.
This file is the rule case by case, from source; the cases the stored moves do
not hold are marked *from source only*.

Entry: docs/experiments/2026-11-29-hull-breach.md ("Part B").
"""
import pytest

from megamek_gym.sim.breach import BREACHED, WET
from megamek_gym.sim.game import Game
from megamek_gym.sim.game_movement import RUN_DAMAGE_REASON, runs_with_damage
from megamek_gym.sim.movement import enumerate_moves, run_damage_probability
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import Location
from tests.sim_validation import corpus as C
from tests.test_hull_breach import BANK, BF2, HBK, JR7D, URBIE, WATER

L = Location

pytestmark = pytest.mark.skipif(
    not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="the megamek board files are missing")

START = (8, 8)
WOODLAND = "Map Set 6/16x17 Woodland"      # no water, no pavement: nothing else rolls


def _game(unit=HBK, rl=START, opp=(12, 14), board=WOODLAND):
    game = Game(rl_unit_name=unit, opponent_unit_names=unit, rl_start=rl, opp_starts=opp,
                board=C.board_for(board))
    game.reset(seed=2)
    return game


def _dry_move(g, u, run: bool, jump: bool = False) -> dict:
    """A legal move of the unit as it is now, on dry ground off the bridge:
    a run (MP above its walk MP) or a walk of at least one hex."""
    b = g.board
    for m in enumerate_moves(u, b, enemy=g.opp_units[0]):
        path = m.get("path", ())
        if (bool(m.get("is_jump")) == jump and path and not m.get("is_sprint")
                and all(b.water_depth(x, y) == 0 and not b.has_bridge(x, y) for x, y in path)
                and (jump or (m["mp_used"] > u.walk_mp) == run)):
            return m
    raise AssertionError("no such move")


class TestTheRoll:
    def test_run_with_a_gyro_hit_fails(self):
        g = _game()
        u = g.rl_unit
        u.gyro_hits = 1
        move = _dry_move(g, u, run=True)
        ct = u.armor[L.CT][0]
        # the roll 2 (target 5 + 3), facing die 0 (front), location 7 (CT), pilot's roll 12
        g.rng = rng = ReplayRng([1, 1, 0, 3, 4, 6, 6])
        info = g._execute_move(u, [move], 0)
        assert info["fell"] and info["psr_reason"] == RUN_DAMAGE_REASON
        assert (info["psr_target"], info["psr_roll"]) == (8, 2) and info["pilot_avoid_target"] == 8
        # a fall in place where the path ended: 5 for a 50-ton mek, height 0
        assert (u.x, u.y) == (move["dest_x"], move["dest_y"]) == info["fall_hex"]
        assert u.prone and info["fall_height"] == 0 and info["fall_damage"] == 5
        assert u.armor[L.CT][0] == ct - 5
        # the move stays the run it was: MP, distance, type (heat 2, +2 on its shots)
        assert (u.mp_used, u.moved_hexes, u.movement_type) == (move["mp_used"], move["hexes_moved"], "run")
        assert info["movement_type"] == "run" and info["prone"] is True
        assert rng.remaining == 0

    def test_run_with_a_gyro_hit_passes(self):
        g = _game()
        u = g.rl_unit
        u.gyro_hits = 1
        move = _dry_move(g, u, run=True)
        g.rng = rng = ReplayRng([4, 4])            # 8 against 8
        info = g._execute_move(u, [move], 0)
        assert not info["fell"] and not u.prone and "psr_reason" not in info
        assert rng.remaining == 0 and u.movement_type == "run"

    def test_hip_target(self):
        g = _game()
        u = g.rl_unit
        u.hip_hits[1] = True
        move = _dry_move(g, u, run=True)
        g.rng = ReplayRng([3, 3, 0, 3, 4, 6, 6])   # 6 against 5 + 2
        info = g._execute_move(u, [move], 0)
        assert info["fell"] and (info["psr_target"], info["psr_roll"]) == (7, 6)

    def test_no_roll_for_a_walk_or_without_damage(self):
        g = _game()
        u = g.rl_unit
        g.rng = ReplayRng([])                       # any die asked for raises
        info = g._execute_move(u, [_dry_move(g, u, run=True)], 0)
        assert not info["fell"] and u.movement_type == "run"
        g = _game()
        u = g.rl_unit
        u.gyro_hits = 1
        g.rng = ReplayRng([])
        info = g._execute_move(u, [_dry_move(g, u, run=False)], 0)
        assert not info["fell"] and u.movement_type == "walk"

    def test_a_jump_is_not_a_run(self):
        """The landing roll of a jump with a gyro hit (checkLandingWithDamage)
        and nothing more."""
        g = _game(JR7D)
        u = g.rl_unit
        u.gyro_hits = 1
        g.rng = rng = ReplayRng([6, 6])
        info = g._execute_move(u, [_dry_move(g, u, run=False, jump=True)], 0)
        assert not info["fell"] and u.movement_type == "jump" and rng.remaining == 0

    def test_sprint_adds_two(self):
        """From source only (no sprint in the stored games):
        ``getBasePilotingRoll(MOVE_SPRINT)`` adds 2 (Entity.java:8013-8015)."""
        g = _game()
        u = g.rl_unit
        u.gyro_hits = 1
        move = dict(_dry_move(g, u, run=True), is_sprint=True)
        g.rng = ReplayRng([4, 5, 0, 3, 4, 6, 6])   # 9 against 5 + 3 + 2
        info = g._execute_move(u, [move], 0)
        assert u.movement_type == "sprint" and info["fell"] and info["psr_target"] == 10

    def test_the_opponents_moves_roll_too(self):
        """Princess's moves go through the same server code in Java."""
        g = _game()
        o = g.opp_units[0]
        o.gyro_hits = 1
        move = next(m for m in enumerate_moves(o, g.board, enemy=g.rl_unit)
                    if m["mp_used"] > o.walk_mp and not m.get("is_jump") and m.get("path")
                    and all(g.board.water_depth(x, y) == 0 and not g.board.has_bridge(x, y)
                            for x, y in m["path"]))
        g.rng = ReplayRng([1, 1, 0, 3, 4, 6, 6])
        info = g._execute_move(o, [move], 0, enemy_xy=(g.rl_unit.x, g.rl_unit.y))
        assert info["fell"] and info["psr_reason"] == RUN_DAMAGE_REASON and o.prone


class TestOrder:
    def test_a_prone_unit_gets_up_then_rolls(self):
        g = _game()
        u = g.rl_unit
        u.gyro_hits = 1
        u.prone = True
        move = next(m for m in enumerate_moves(u, g.board, enemy=g.opp_units[0])
                    if m["mp_used"] > u.walk_mp and not m.get("is_jump") and m.get("path")
                    and all(g.board.water_depth(x, y) == 0 and not g.board.has_bridge(x, y)
                            for x, y in m["path"]))
        # getting up 8 (passes at 5 + 3), then the run's roll 7 (fails)
        g.rng = rng = ReplayRng([4, 4, 3, 4, 0, 3, 4, 6, 6])
        info = g._execute_move(u, [move], 0)
        assert u.standup_attempts == 1 and info["was_prone"] and info["fell"]
        assert info["psr_reason"] == RUN_DAMAGE_REASON and info["psr_roll"] == 7
        assert u.prone and (u.x, u.y) == (move["dest_x"], move["dest_y"]) and rng.remaining == 0

    def test_up_after_a_failed_get_up_then_a_run(self):
        """The retry branch of ``_stand_up`` (*from source only*: the stored
        Java logs hold one turn each, so the replay holds the sim to it with
        ``_can_stand`` False and never reaches this branch). A prone
        Hunchback with a gyro hit fails its first get-up (2 MP: 2 against
        5 + 3), falls in place, gets up at the second attempt (4 MP) and walks
        on with the run MP left: more than its walk MP, a run (Java's further
        turn after the fall, ``continueTurnFromFall``, MovePathHandler.java:
        1084-1096, is typed by the round's MP), so the run's roll ends it
        (:516-520): ``checkRunningWithDamage`` = the base roll 5 + gyro 3 + 0
        (Entity.java:8171-8193). It fails (2) and the unit falls where it
        stopped; the get-up's fall stays in ``standup_falls``."""
        g = _game()
        u = g.rl_unit
        # facing 2 (south-east) set here since T-880: the deployment facing is
        # now the board centre's direction (5 on the centre hex), whose second
        # step costs 2 MP
        u.facing = 2
        g._build_observation()
        u.gyro_hits = 1
        u.prone = True
        # the destination two hexes straight ahead (the fall's facing die 0
        # keeps the facing); each step there costs 1 MP on clear ground
        b, f = g.board, u.facing
        ahead = b.neighbor_table[u.x][u.y][f]
        dest = b.neighbor_table[ahead[0]][ahead[1]][f]
        assert b.mp_cost_table[u.x][u.y][f] == 1 and b.water_depth(*ahead) == 0
        move = {"dest_x": dest[0], "dest_y": dest[1], "facing": f, "mp_used": 4,
                "hexes_moved": 2, "success_probability": 1.0, "path": (ahead, dest)}
        # get-up 2 (fails at 8), its fall: facing die, location 7 (CT), pilot 12;
        # get-up 12; the run's roll 2 (fails at 8), its fall: facing die,
        # location 7, the pilot's roll 12
        g.rng = rng = ReplayRng([1, 1, 0, 3, 4, 6, 6, 6, 6, 1, 1, 0, 3, 4, 6, 6])
        info = g._execute_move(u, [move], 0)
        assert u.standup_attempts == 2 and rng.remaining == 0
        assert (u.mp_used, u.moved_hexes, u.movement_type) == (6, 2, "run") and u.walk_mp == 4
        assert info["fell"] and info["psr_reason"] == RUN_DAMAGE_REASON
        assert (info["psr_target"], info["psr_roll"]) == (8, 2) and info["pilot_avoid_target"] == 8
        assert u.prone and info["fall_hex"] == (u.x, u.y) == dest
        assert [f["psr_reason"] for f in info["standup_falls"]] == ["getting up"]

    def test_up_after_a_failed_get_up_in_place_is_no_run(self):
        """Control of the case above: up at the second attempt (4 MP) in its
        own hex, the Hunchback has used its walk MP and no more: a walk, no
        roll (any further die asked for raises)."""
        g = _game()
        u = g.rl_unit
        u.gyro_hits = 1
        u.prone = True
        move = {"dest_x": u.x, "dest_y": u.y, "facing": u.facing, "mp_used": 2,
                "hexes_moved": 0, "success_probability": 1.0, "path": ()}
        g.rng = rng = ReplayRng([1, 1, 0, 3, 4, 6, 6, 6, 6])
        info = g._execute_move(u, [move], 0)
        assert u.standup_attempts == 2 and rng.remaining == 0
        assert u.mp_used == u.walk_mp == 4 and u.movement_type == "walk" and not u.prone
        assert info["psr_reason"] == "getting up"

    def test_standing_up_can_be_the_run(self):
        """A mek whose walk MP a bad hip halved to 1 gets up for 2 MP: a run
        (13 of the stored Java moves stand up in place and roll)."""
        g = _game(URBIE)
        u = g.rl_unit
        u.hip_hits[0] = True
        u.prone = True
        assert u.walk_mp < 2 <= u.run_mp
        move = {"dest_x": u.x, "dest_y": u.y, "facing": u.facing, "mp_used": 2,
                "hexes_moved": 0, "success_probability": 1.0, "path": ()}
        g.rng = rng = ReplayRng([6, 6, 6, 6])
        info = g._execute_move(u, [move], 0)
        assert u.movement_type == "run" and not u.prone and not info["fell"] and rng.remaining == 0

    def test_a_leg_flooded_on_the_way_rolls_in_the_same_move(self):
        """Water entry, the step's exposure (the bare leg floods: its hip is
        bad at once), the run's roll, and, the unit still standing, the
        actuator rolls of the end of the movement phase."""
        g = _game(rl=BANK, board=BF2)
        u = g.rl_unit
        u.armor[L.LL][0] = 0
        move = {"dest_x": WATER[0], "dest_y": WATER[1], "facing": u.facing, "mp_used": u.walk_mp + 1,
                "hexes_moved": 1, "success_probability": 0.5, "path": (WATER,), "backward_mask": 0}
        assert not runs_with_damage(u)
        # entry roll 12; run roll 9 against 5 + 2 (the flooded hip: with a bad
        # hip the leg's other actuators add nothing to the base roll)
        g.rng = rng = ReplayRng([6, 6, 5, 4])
        info = g._execute_move(u, [move], 0)
        assert u.loc_status[L.LL] == BREACHED and u.loc_status[L.RL] == WET
        assert not info["fell"] and not u.prone and u.movement_type == "run" and rng.remaining == 0
        assert len(u.pending_psrs) == 4
        g.rng = rng = ReplayRng([6, 6] * 4)
        g._resolve_movement_end(info, [None])
        assert rng.remaining == 0 and not u.prone

    def test_a_fall_of_the_run_in_water_ends_the_units_rolls(self):
        g = _game(rl=BANK, board=BF2)
        u = g.rl_unit
        u.armor[L.LL][0] = 0
        move = {"dest_x": WATER[0], "dest_y": WATER[1], "facing": u.facing, "mp_used": u.walk_mp + 1,
                "hexes_moved": 1, "success_probability": 0.5, "path": (WATER,), "backward_mask": 0}
        # entry roll 12; run roll 2 (fails); the fall in depth-1 water: facing
        # die, location 7 (CT), its breach roll 2, the pilot's roll 12
        g.rng = rng = ReplayRng([6, 6, 1, 1, 0, 3, 4, 1, 1, 6, 6])
        info = g._execute_move(u, [move], 0)
        assert info["fell"] and info["psr_reason"] == RUN_DAMAGE_REASON and info["psr_target"] == 7
        assert u.prone and info["fall_damage"] == 2 and rng.remaining == 0
        g.rng = ReplayRng([])
        g._resolve_movement_end(info, [None])       # a prone unit does not roll
        assert "end_phase_falls" not in info

    def test_dry_after_getting_up_in_water_and_running_ashore(self):
        """Every step sets the exposure (MovePathHandler.java:3014-3021): a
        mek that lay in water (everything WET), got up and ran onto land is
        dry when the run's roll fails there, so its fall rolls no breach.
        (Java record: topup/bf2_preta_hbk_s2_4, observation 20.)"""
        g = _game(rl=WATER, board=BF2)
        u = g.rl_unit
        u.gyro_hits = 1
        u.prone = True
        for loc in L:
            u.loc_status[loc] = WET
        move = {"dest_x": BANK[0], "dest_y": BANK[1], "facing": u.facing, "mp_used": u.walk_mp + 1,
                "hexes_moved": 1, "success_probability": 1.0, "path": (BANK,), "backward_mask": 0}
        # getting up 12, run roll 2, facing die, location 7, pilot's roll 12: no breach roll
        g.rng = rng = ReplayRng([6, 6, 1, 1, 0, 3, 4, 6, 6])
        info = g._execute_move(u, [move], 0)
        assert info["fell"] and (u.x, u.y) == BANK and rng.remaining == 0
        assert not u.breach_log and all(s == 0 for s in u.loc_status)


class TestTheDamage:
    def test_what_counts(self):
        g = _game()
        u = g.rl_unit
        assert not runs_with_damage(u)
        u.gyro_hits = 1
        assert runs_with_damage(u)
        u.gyro_hits_this_phase = 1                  # only "hit": not bad until applyDamage
        assert not runs_with_damage(u)
        u.gyro_hits = u.gyro_hits_this_phase = 0
        u.hip_hits[0] = True
        assert runs_with_damage(u)
        u.hip_hit_this_phase[0] = True
        assert not runs_with_damage(u)
        u.hip_hit_this_phase[0] = False
        u.loc_destroyed[L.RL] = True                # legHasHipCrit: not a destroyed leg
        assert not runs_with_damage(u)
        # an actuator other than the hip is not this roll's business
        g = _game()
        u = g.rl_unit
        u.leg_actuator_hits[0] = 2
        u.foot_destroyed[0] = u.lower_leg_destroyed[0] = True
        assert not runs_with_damage(u)

    def test_a_flooded_leg_is_a_bad_hip(self):
        from megamek_gym.sim import breach
        g = _game()
        u = g.rl_unit
        u.loc_status[L.LL] = WET
        u.armor[L.LL][0] = 0
        breach.breach_check(u, L.LL)
        assert u.loc_status[L.LL] == BREACHED and runs_with_damage(u)

    def test_same_condition_as_the_lists_probability(self):
        """At the start of a move the roll is made exactly when the legal
        lists' success probability counts it (``run_damage_probability``)."""
        for setup in (lambda u: None,
                      lambda u: setattr(u, "gyro_hits", 1),
                      lambda u: u.hip_hits.__setitem__(0, True),
                      lambda u: u.hip_hits.__setitem__(1, True),
                      lambda u: (u.hip_hits.__setitem__(0, True), setattr(u, "gyro_hits", 1)),
                      lambda u: u.leg_actuator_hits.__setitem__(0, 1)):
            g = _game()
            u = g.rl_unit
            setup(u)
            assert runs_with_damage(u) == (run_damage_probability(u, g.board) < 1.0)


class TestInsideABuilding:
    """The roll failed by a mek whose run ended inside a building (*from
    source only*: no stored Java move runs inside). ``doSkillCheckInPlace`` ->
    ``doEntityFall(entity, roll)`` (TWGameManager.java:8719-8763,
    24961-24984): below the hex's ``BLDG_ELEV`` the fall height is the unit's
    elevation + ``Hex.depth(true)`` (the rolled basement's depth), at or above
    it (the roof) elevation - ``BLDG_ELEV`` = 0; the damage round(t / 10) x
    (height + 1) (``_fall_facing_and_damage``). Sim:
    ``Game.in_place_fall_height(moving=False)`` passed as *to_floor*."""

    def _inside(self, elevation):
        from megamek_gym.sim.board import BASEMENT_ONE_DEEP_NORMAL, BASEMENT_DEPTH
        from megamek_gym.sim.elevation import in_building, unit_elevation
        from tests.test_buildings_inside import _Dice, _town, _two
        g, u, _you = _two(_town(bldg={(3, 3): (200, 3, 2)}), (6, 6), (0, 0), me=HBK)
        b = g.board
        b._bldg_basement[3][3] = BASEMENT_ONE_DEEP_NORMAL
        assert b.basement_depth(3, 3) == BASEMENT_DEPTH[BASEMENT_ONE_DEEP_NORMAL] == 1
        u.place(3, 3, elevation)
        u.prone = False
        # the end of a run: position, MP and movement type set (the caller's part)
        u.gyro_hits = 1
        u.movement_type, u.mp_used, u.moved_hexes = "run", 6, 3
        assert in_building(u, b) == (elevation < 3) and unit_elevation(u, b) == elevation
        g.rng = _Dice([1, 1])                   # the roll 2 fails; every other die 4
        return g, u

    @pytest.mark.parametrize("elevation, height", [(0, 1), (2, 3)])
    def test_fall_from_elevation_plus_basement(self, elevation, height):
        from megamek_gym.sim.elevation import unit_elevation
        g, u = self._inside(elevation)
        armor = sum(sum(a) for a in u.armor)       # front, rear, internal
        info = g._resolve_run_damage_psr(u)
        assert info["psr_reason"] == RUN_DAMAGE_REASON and info["psr_roll"] == 2
        assert info["fall_height"] == elevation + 1 == height
        assert info["fall_damage"] == round(50 / 10) * (height + 1)
        assert armor - sum(sum(a) for a in u.armor) == info["fall_damage"]
        # it lies where it was, inside at its elevation
        assert u.prone and (u.x, u.y) == (3, 3) and unit_elevation(u, g.board) == elevation

    def test_control_on_the_roof_falls_from_zero(self):
        """Control: at the roof (elevation = ``BLDG_ELEV`` 3) the fall is to
        the surface, height 0, 5 damage, the basement ignored."""
        g, u = self._inside(3)
        assert g.in_place_fall_height(u, moving=False) is None
        info = g._resolve_run_damage_psr(u)
        assert info["fall_height"] == 0 and info["fall_damage"] == 5

    def test_control_without_the_inside_height(self, monkeypatch):
        """Seeded error: the roll's fall without ``in_place_fall_height``'s
        *to_floor* (the sim's in-place 0) falls from 0 inside too, which the
        cases above refuse."""
        g, u = self._inside(2)
        monkeypatch.setattr(type(g), "in_place_fall_height", lambda self, unit, moving: None)
        info = g._resolve_run_damage_psr(u)
        assert info["fall_height"] == 0 and info["fall_damage"] == 5
