"""TacOps sprint with buildings (integration of ``sprint-validation`` and
``buildings-merge``), no JVM.

* The sprint searches (``movement._sprint_outputs`` /
  ``_prone_sprint_outputs``) take the level-aware stacking check against an
  enemy inside a building (``_search_blocked_ok``) as the run searches do:
  with an enemy on the ground floor of a height-2 building the roof above it
  is free (``Compute.isEnemyIn``), so sprints pass and end there; under a
  height-1 roof the hex is refused. Seeded-error control: the roof rule
  (``blocked_ok=None``) loses those sprints.
* A unit on a board with buildings -- inside one too -- gets its sprint
  tier from ``inside.rl_moves`` (T-048 with T-741): Java's RL list
  (``RLBotClient.addSprintPaths``, RLBotClient.java:1918-1948) searches again
  to sprint MP from wherever the unit stands and keeps per end state the best
  ``MOVE_SPRINT`` path that moves more hexes than the forward pass's walk and
  run there.
"""
from megamek_gym.sim import movement
from megamek_gym.sim.elevation import in_building
from megamek_gym.sim.movement import enumerate_moves
from tests import test_buildings_inside as _bi

_ENEMY = (3, 3)


def _setup(height, mover_xy=(3, 2), prone=False):
    g, b, me, you = _bi.TestStackingLevels()._setup(height, mover_xy=mover_xy)
    you.prone = prone
    return g, b, me, you


def _sprints(moves):
    return [m for m in moves if m.get("is_sprint")]


def _through(m):
    return _ENEMY in m["path"] or (m["dest_x"], m["dest_y"]) == _ENEMY


class TestSprintSearchAgainstAnEnemyInside:
    def test_roof_free_above_the_enemy(self):
        for mover_xy in ((3, 2), (3, 0), (1, 3)):
            for prone in (False, True):
                g, b, me, you = _setup(2, mover_xy, prone)
                sprints = _sprints(enumerate_moves(you, b, [me], allow_sprint=True))
                assert any(_through(m) for m in sprints), (mover_xy, prone)

    def test_low_roof_refused(self):
        for mover_xy in ((3, 2), (3, 0), (1, 3)):
            for prone in (False, True):
                g, b, me, you = _setup(1, mover_xy, prone)
                sprints = _sprints(enumerate_moves(you, b, [me], allow_sprint=True))
                assert sprints and not any(_through(m) for m in sprints), (mover_xy, prone)

    def test_seeded_control_roof_rule(self):
        """Without the level-aware check (the roof rule, ``blocked_ok`` None)
        the sprint tier loses the end states over the enemy's roof."""
        g, b, me, you = _setup(2)
        t = you.template.tonnage + 10
        occ = movement.stacking_occupant(me, b)
        ok = movement._search_blocked_ok(you, b, _ENEMY, occ)
        fixed = movement._sprint_outputs(you, b, you.walk_mp, you.run_mp, you.sprint_mp,
                                         _ENEMY, t, blocked_ok=ok)
        roof = movement._sprint_outputs(you, b, you.walk_mp, you.run_mp, you.sprint_mp,
                                        _ENEMY, t)
        assert ok is True
        assert set(roof) < set(fixed)
        assert any(k[:2] == _ENEMY for k in fixed) and not any(k[:2] == _ENEMY for k in roof)


def test_sprint_tier_inside_a_building():
    """Java's list has a sprint tier for a unit inside a building
    (``addSprintPaths``): past run MP, within sprint MP, each carrying its
    steps' elevations, and each one moving more hexes than every walk or run
    of the forward pass to its end state. Without sprinting, none."""
    from megamek_gym.sim import inside
    g, b, me, you = _setup(2)
    assert in_building(me, b)
    moves = enumerate_moves(me, b, [you], allow_sprint=True)
    sprints = _sprints(moves)
    assert sprints
    assert all(me.run_mp < m["mp_used"] <= me.sprint_mp and m["elevations"]
               and m["bfs_pass"] == "forward" for m in sprints)
    fwd = {}
    for m in inside.rl_moves(me, b, [you]):
        if m.get("bfs_pass") == "forward":
            k = (m["dest_x"], m["dest_y"], m["facing"])
            fwd[k] = max(fwd.get(k, -1), m["hexes_moved"])
    assert all(m["hexes_moved"] > fwd.get((m["dest_x"], m["dest_y"], m["facing"]), -1)
               for m in sprints)
    assert not _sprints(enumerate_moves(me, b, [you], allow_sprint=False))
    # the walk / run tiers are the list without sprinting
    plain = {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"])
             for m in enumerate_moves(me, b, [you])}
    assert {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"])
            for m in moves if not m.get("is_sprint")} == plain

