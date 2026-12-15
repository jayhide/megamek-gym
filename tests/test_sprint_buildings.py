"""TacOps sprint with buildings (integration of ``sprint-validation`` and
``buildings-merge``), no JVM.

* The sprint searches (``movement._sprint_outputs`` /
  ``_prone_sprint_outputs``) take the level-aware stacking check against an
  enemy inside a building (``_search_blocked_ok``) as the run searches do:
  with an enemy on the ground floor of a height-2 building the roof above it
  is free (``Compute.isEnemyIn``), so sprints pass and end there; under a
  height-1 roof the hex is refused. Seeded-error control: the roof rule
  (``blocked_ok=None``) loses those sprints.
* A unit inside a building gets no sprint tier (pinned): its moves come from
  ``inside.rl_moves``, a search to run MP. Java's RL list
  (``RLBotClient.addSprintPaths``) does offer one there (the same
  ``LongestPathFinder`` search to sprint MP from wherever the unit stands);
  docs/TODO.md T-048, "Sprint from inside a building".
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


def test_no_sprint_tier_inside_a_building():
    """Pinned, not Java: Java's list has a sprint tier for a unit inside a
    building; the sim's ``inside.rl_moves`` has none."""
    g, b, me, you = _setup(2)
    assert in_building(me, b)
    moves = enumerate_moves(me, b, [you], allow_sprint=True)
    assert moves and not _sprints(moves)
    assert max(m["mp_used"] for m in moves if not m.get("is_jump")) <= me.run_mp
