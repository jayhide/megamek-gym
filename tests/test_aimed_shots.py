"""Princess's aimed shots at an immobile mek (no JVM).

Java (megamek): Princess.java:1054-1137 (checkForEnhancedTargeting ->
getAimedShotLocation -> calculateAimedShotLocation -> setAttackAsAimedOrCalled),
Compute.allowAimedShotWith (IMMOBILE: no missiles), Compute.getImmobileMod (the
-4 only, +3 for the head, which a mek shooter never aims at), and the hit
location in Mek.innerRollHitLocationImpl: 2d6 first, 6-8 hits the aimed
location, otherwise the normal roll. The RL unit's fire (PrincessFireProxy)
never aims. Java traces: aimed_shot_trace, pilot_ko_rl_trace
(tests/sim_validation/test_roll_log.py::_aimed_shot_errors compares each aimed
record's location with ``aimed_shot_location``).
"""

from megamek_gym.sim.firing import (
    aimed_shot_location, can_aim_at_immobile, compute_to_hit, declare_fire, resolve_volley,
)
from megamek_gym.sim.game import Game
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

TBT = "Trebuchet TBT-5S"
URBIE = "UrbanMech UM-R60"


def _unit(name=TBT):
    return Unit(UNIT_TEMPLATES[name], entity_id=1, owner=0)


def _laser():
    return UNIT_TEMPLATES[TBT].weapons[0]


def test_missiles_cannot_aim():
    w = UNIT_TEMPLATES[TBT].weapons
    assert [can_aim_at_immobile(x) for x in w] == [True, True, True, False, False]


def test_location_order_and_least_armor():
    u = _unit()
    # pristine Trebuchet (no big gun in an arm): the first candidate with the
    # least front armor among RT, LT, CT, RL, LL
    loc = aimed_shot_location(u, [_laser()], rear=False)
    armors = {l: u.armor[l][0] for l in (Location.RT, Location.LT, Location.CT, Location.RL, Location.LL)}
    assert armors[loc] == min(armors.values())
    assert aimed_shot_location(u, [], rear=False) is None


def test_stripped_torso_ends_the_search():
    u = _unit()
    u.armor[Location.LT][0] = 0
    u.armor[Location.RL][0] = 0          # also 0, later in the order: the torso wins
    assert aimed_shot_location(u, [_laser()], rear=False) == Location.LT


def test_rear_armor_from_behind():
    u = _unit()
    u.armor[Location.CT][1] = 1
    assert aimed_shot_location(u, [_laser()], rear=True) == Location.CT
    assert aimed_shot_location(u, [_laser()], rear=False) != Location.CT


def test_big_gun_arm_comes_first():
    u = _unit(URBIE)                     # AC/10 in the right arm: 10 at range 5
    loc_min = min(u.armor[l][0] for l in Location if l != Location.HD)
    u.armor[Location.RA][0] = loc_min
    assert aimed_shot_location(u, [_laser()], rear=False) == Location.RA
    u.weapon_destroyed[0] = True         # the gun gone: the arm is not a candidate
    assert aimed_shot_location(u, [_laser()], rear=False) != Location.RA


def _game():
    game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, rl_start=(8, 8), opp_starts=((8, 11),))
    game.reset(seed=2)
    return game


def test_declared_only_at_an_immobile_target_and_only_for_aimable_weapons():
    game = _game()
    shooter, target = game.opp_unit, game.rl_unit
    target.facing = 3
    shooter.facing = 0
    weapons = list(range(len(shooter.template.weapons)))
    v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([3, 3] * 5),
                     weapon_indices=weapons, twist=0, aim=True)
    assert all(s.aimed_loc is None for s in v.shots)
    target.shutdown = True
    tn_laser = compute_to_hit(shooter, target, shooter.template.weapons[0], game.board, game.los_table)
    v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([3, 3] * 5),
                     weapon_indices=weapons, twist=0, aim=True)
    aimed = {shooter.template.weapons[s.weapon_index].name: s.aimed_loc for s in v.shots}
    want = aimed_shot_location(target, [_laser()], v.side == "rear")
    assert aimed["Medium Laser"] == want and aimed["SRM 6"] is None
    # aiming at the body changes no to-hit number
    assert v.shots[0].tn == tn_laser
    v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([3, 3] * 5),
                     weapon_indices=weapons, twist=0)
    assert all(s.aimed_loc is None for s in v.shots)      # the RL unit's fire never aims


def test_aimed_hit_location_dice():
    """2d6 before the location roll: 6-8 the aimed location (no further
    roll), otherwise the normal 2d6 location roll follows."""
    game = _game()
    shooter, target = game.opp_unit, game.rl_unit
    # face to face, the shot on the front table (the deployment facings are
    # Java's since T-880: the RL unit on the centre hex faces north-west)
    shooter.x, shooter.y, shooter.facing = 8, 11, 0
    target.facing = 3
    target.shutdown = True
    v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([6, 6]),
                     weapon_indices=[0], twist=0, aim=True)
    loc = v.shots[0].aimed_loc
    assert loc is not None
    rng = ReplayRng([3, 4])                                # 7: aimed location
    out = resolve_volley(v, game.board, rng)
    assert rng.remaining == 0 and out["hits"][0]["location"] == loc.name
    v2 = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([6, 6]),
                      weapon_indices=[0], twist=0, aim=True)
    rng = ReplayRng([1, 1, 3, 4])                          # 2: miss the aim; then the table roll 7
    ct_before = list(target.armor[Location.CT])
    out = resolve_volley(v2, game.board, rng)
    # front table 7 = CT; not a 2, so no through-armor critical (no dice left
    # for one), and the laser's 5 points stay in the armor
    assert rng.remaining == 0 and out["hits"][0]["location"] == "CT"
    assert target.armor[Location.CT] == [ct_before[0] - 5, ct_before[1], ct_before[2]]
    assert target.crit_locs_this_phase == set()


def _immobile_duel(shooter_xy=(8, 11), target_facing=3):
    game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, rl_start=(8, 8),
                opp_starts=(shooter_xy,))
    game.reset(seed=2)
    shooter, target = game.opp_unit, game.rl_unit
    shooter.x, shooter.y = shooter_xy
    target.facing = target_facing
    shooter.facing = 0
    target.shutdown = True
    return game, shooter, target


def test_two_aimed_shots_each_roll_their_own_aim_die():
    game, shooter, target = _immobile_duel()
    names = [w.name for w in shooter.template.weapons]
    lasers = [i for i, n in enumerate(names) if n == "Medium Laser"][:2]
    v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([6, 6, 6, 6]),
                     weapon_indices=lasers, twist=0, aim=True)
    loc = v.shots[0].aimed_loc
    assert loc is not None and [s.aimed_loc for s in v.shots] == [loc, loc]
    # first: 4 + 4 = 8 aimed; second: 6 + 6 = 12 misses the aim, table 2 + 5 = 7 (CT)
    rng = ReplayRng([4, 4, 6, 6, 2, 5])
    out = resolve_volley(v, game.board, rng)
    assert rng.remaining == 0
    assert [h["location"] for h in out["hits"]] == [loc.name, "CT"]


def test_laser_and_srm_mix_only_the_laser_aims():
    game, shooter, target = _immobile_duel()
    names = [w.name for w in shooter.template.weapons]
    mix = [names.index("Medium Laser"), names.index("SRM 6")]
    v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([6, 6, 6, 6]),
                     weapon_indices=mix, twist=0, aim=True)
    by_name = {names[s.weapon_index]: s.aimed_loc for s in v.shots}
    assert by_name["Medium Laser"] is not None and by_name["SRM 6"] is None


def test_partial_cover_target_is_not_aimed_at():
    """Princess.checkForEnhancedTargeting returns false for a target with
    partial cover (allowCoverEnhancedTargeting default false). Default board:
    a shut-down standing Trebuchet at (3,7), shooter at (0,6) (the review's
    reproduction)."""
    game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, rl_start=(3, 7), opp_starts=((0, 6),))
    game.reset(seed=2)
    shooter, target = game.opp_unit, game.rl_unit
    shooter.x, shooter.y, target.x, target.y = 0, 6, 3, 7
    target.shutdown = True
    target.prone = False
    from megamek_gym.sim.firing import target_has_partial_cover
    assert target_has_partial_cover(shooter, target, game.board, game.los_table)
    shots = 0
    for f in range(6):
        shooter.facing = f
        v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([6, 6] * 5),
                         weapon_indices=[0, 1, 2], twist=0, aim=True)
        assert v.cover and all(s.aimed_loc is None for s in v.shots)
        shots += len(v.shots)
    assert shots > 0


def test_water_cover_is_not_aimed_at():
    """Depth-1 water is partial cover (ComputeTerrainMods.java:167-180): no aim."""
    from tools.analysis.princess_start_hexes import load_board
    board, _, _ = load_board("Map Set 6/16x17 BattleForce 2")
    water = next((x, y) for x in range(16) for y in range(17)
                 if board.water_depth(x, y) == 1 and not board.on_bridge_deck(x, y))
    game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, rl_start=water,
                opp_starts=((water[0], max(0, water[1] - 3)),), board=board)
    game.reset(seed=2)
    shooter, target = game.opp_unit, game.rl_unit
    board = game.board
    target.x, target.y = water
    shooter.x, shooter.y = water[0], max(0, water[1] - 3)
    target.shutdown, target.prone = True, False
    from megamek_gym.sim.firing import target_has_partial_cover
    assert target_has_partial_cover(shooter, target, board, game.los_table)
    v = declare_fire(shooter, target, board, game.los_table, ReplayRng([6, 6] * 5),
                     weapon_indices=[0, 1, 2], twist=None, aim=True)
    assert v.shots and all(s.aimed_loc is None for s in v.shots)
    # the control: the same shots at a dry hex without cover do aim (the
    # nearest such hex to the shooter, so every shot is in range)
    dry = []
    for x in range(board.width):
        for y in range(board.height):
            d = board.hex_distance(shooter.x, shooter.y, x, y)
            if not 1 <= d <= 3 or board.water_depth(x, y) or board.has_bridge(x, y):
                continue
            target.x, target.y = x, y
            if not target_has_partial_cover(shooter, target, board, game.los_table):
                dry.append((d, x, y))
    assert dry, "no dry hex without cover within 3 of the shooter"
    _, target.x, target.y = min(dry)
    v = declare_fire(shooter, target, board, game.los_table, ReplayRng([6, 6] * 5),
                     weapon_indices=[0, 1, 2], twist=None, aim=True)
    assert v.shots and not v.cover and all(s.aimed_loc is not None for s in v.shots)


def test_rear_side_aims_at_rear_armor():
    """From behind, the aim compares rear torso armor and the hit is a rear one."""
    game, shooter, target = _immobile_duel(target_facing=0)   # the shooter behind it
    target.armor[Location.LT][1] = 0
    v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([6, 6]),
                     weapon_indices=[0], twist=0, aim=True)
    assert v.side == "rear" and v.shots[0].aimed_loc == Location.LT
    rt_internal = target.armor[Location.LT][2]
    rng = ReplayRng([3, 3, 3, 3])                          # 6: the aimed location; critical roll 6: none
    out = resolve_volley(v, game.board, rng)
    assert rng.remaining == 0 and out["hits"][0]["location"] == "LT"
    assert target.armor[Location.LT][2] < rt_internal      # no rear armor: into the structure


def test_game_aims_for_princess_only():
    game = _game()
    game.rl_unit.shutdown = True
    plans = []
    import megamek_gym.sim.game_combat as gc
    orig = gc.declare_fire

    def spy(*a, **k):
        v = orig(*a, **k)
        plans.append((a[0].entity_id, k.get("aim", False)))
        return v
    gc.declare_fire = spy
    try:
        game._resolve_firing()
    finally:
        gc.declare_fire = orig
    assert (game.opp_unit.entity_id, True) in plans
    assert all(not aim for eid, aim in plans if eid == game.rl_unit.entity_id)
