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


def _sprint_oracle(me, b, you, count_illegal=True):
    """The sprint tier by ``addSprintPaths``'s rule, from the forward pass's
    kept paths (RLBotClient.java:1918-1948): per end state the best legal
    sprint path (``inside.sprint_paths``), listed when it moves more hexes
    than the walk and the run path the forward pass kept there
    (``inside.best_paths``) -- an illegal kept path counts, since Java
    filters ``isMoveLegal`` after this comparison. *count_illegal* False:
    the comparison against the legal kept paths only (not Java's rule).
    ``{(x, y, facing, MP, hexes)}``."""
    from megamek_gym.sim import inside
    from megamek_gym.sim.movement import sprint_piloting
    out = set()
    start = (me.x, me.y, me.facing)
    piloting = me.base_piloting_target()
    for bfs_pass, acc, walk, stand, first_cost, *sprint in inside._passes(
            me, b, [you], sprint_mp=me.sprint_mp):
        if bfs_pass != "forward":
            continue
        w, r = inside.best_paths(b, acc, walk, start, piloting, stand > 0, first_cost)
        s = inside.sprint_paths(b, sprint[0], me.run_mp - stand, start,
                                sprint_piloting(piloting), stand > 0, first_cost)
        for key, sd in s.items():
            kept = [d[1] for d in (w.get(key), r.get(key))
                    if d is not None and (count_illegal or not d[5])]
            if sd[1] > max(kept, default=-1):
                out.add(key + (sd[0] + stand, sd[1]))
    return out


def _listed_sprints(me, b, you):
    from megamek_gym.sim import inside
    return {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"])
            for m in inside.rl_moves(me, b, [you], sprint_mp=me.sprint_mp) if m.get("is_sprint")}


def test_sprint_tier_inside_a_building():
    """Java's list has a sprint tier for a unit inside a building
    (``addSprintPaths``): past run MP, within sprint MP, each carrying its
    steps' elevations, exactly the sprints ``_sprint_oracle`` keeps (more
    hexes than the walk and run the forward pass kept at the end state,
    illegal kept paths included). Without sprinting, none."""
    g, b, me, you = _setup(2)
    assert in_building(me, b)
    moves = enumerate_moves(me, b, [you], allow_sprint=True)
    sprints = _sprints(moves)
    assert sprints
    assert all(me.run_mp < m["mp_used"] <= me.sprint_mp and m["elevations"]
               and m["bfs_pass"] == "forward" for m in sprints)
    assert _listed_sprints(me, b, you) == _sprint_oracle(me, b, you)
    assert {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"])
            for m in sprints} <= _sprint_oracle(me, b, you)
    assert not _sprints(enumerate_moves(me, b, [you], allow_sprint=False))
    # the walk / run tiers are the list without sprinting
    plain = {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"])
             for m in enumerate_moves(me, b, [you])}
    assert {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"])
            for m in moves if not m.get("is_sprint")} == plain


def test_sprint_tier_counts_illegal_kept_paths(monkeypatch):
    """An illegal walk or run kept at an end state still bars a sprint with
    no more hexes there (Java compares before ``isMoveLegal``). Unforced, the
    comparison does not bind: the sprint search's best path moves more hexes
    than the forward pass's kept walk and run at every end state of this
    setup, and no kept path is illegal (nor on any Downtown street start of
    a Locust or a Hunchback, measured 2026-12-17). So every kept run is given
    99 hexes and marked illegal here: the list must drop the sprints at those
    end states, as the rule with illegal paths counted does, and that rule
    must differ from the one that skips them."""
    from megamek_gym.sim import inside
    g, b, me, you = _setup(2)
    real = inside.best_paths

    def runs_long_and_illegal(*a, **k):
        w, r = real(*a, **k)
        return w, {key: d[:1] + (99,) + d[2:5] + (True,) + d[6:] for key, d in r.items()}
    monkeypatch.setattr(inside, "best_paths", runs_long_and_illegal)
    counted = _sprint_oracle(me, b, you)
    assert _listed_sprints(me, b, you) == counted
    assert counted < _sprint_oracle(me, b, you, count_illegal=False)
