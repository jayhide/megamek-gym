"""The lists the sim builds for a unit other than the RL unit, against Java's (no JVM).

Java has one legal-move list for a mek, ``RLBotClient.enumerateLegalMoves``:
on a board with buildings it is the step search from the unit's own elevation
(T-741, ``movement.enumerate_moves``' default). The sim asks for that list in
places other than the RL unit's action mask, and each stands for Java's list
of that unit:

* the enemy reach block and the known / predicted-reply blocks
  (``reach.enemy_reachable_hexes``, ``pred_reply.enemy_legal_moves``) and the
  reply ghost (``reply.predict_replies(ghost=True)``): the enemy's list, the
  hexes it can stand on at the firing phase (T-760);
* a scripted opponent (``Game._opponent_legal_moves``, ``opponent_move_source
  = "legal"``): in Java the second ``RLBotClient`` of a dual-bot game, the
  same list (T-761);
* ``movement.reachable_closure`` (deployment zones, the passive-start
  measurement): the list from every hex the unit can end on (T-762).

Each reader is run on a City (Downtown) game with ``enumerate_moves`` spied;
the search it asks for is then run, with Java's units in place (the readers
leave the RL unit's hex open, a documented shortcut of reach.py), on the stored
Java lists of Downtown:

* the 542 position probes (``tests/data/position_probe_states.json.gz``):
  Java's rows (hex, facing, MP, hexes moved, jump, success probability),
  exactly, per probe;
* the Downtown move states of the corpus slice and of the building collection
  (``tests/test_java_corpus.py``, ``tests/test_java_corpus_buildings.py``):
  the end states (hex, facing, jump), both ways, with the residual of the
  RL list pinned by state (``END_RESIDUAL``, causes there).

The control: the default search (``step_search=False``, what every reader
asked for before 2026-12-17) fails both.
"""

from __future__ import annotations

from functools import lru_cache

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import game_movement, movement, pred_reply, reach, reply
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import UNIT_TEMPLATES
from tests.sim_validation import corpus as C
from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit
from tools.validation.position_probe_states import FIXTURE as PROBE_FIXTURE
from tools.validation.position_probe_states import load, observation, variants

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"

#: Downtown move states of the corpus slice / building collection whose end
#: states differ from Java's under the step search (measured 2026-12-17,
#: megamek ``6463b6e96d``), by the mechanism ``tests/test_java_corpus.py`` /
#: ``tests/test_java_corpus_buildings.py`` pin them under:
_PILOT_OUT = {  # M-pilot-out: Java's client wakes its copy of the pilot (RLBotClient.java:549-552)
    "skid/dt_locust_0.json.gz:13", "topup/downtown_jenner_jenner_s0_6.json.gz:25",
    "topup/downtown_jenner_jenner_s0_7.json.gz:18", "topup/downtown_jenner_jenner_s0_7.json.gz:19",
    "topup/downtown_preta_hbk_s2_2.json.gz:41", "topup/downtown_preta_preta_s1_1.json.gz:28",
    "topup/downtown_treb_treb_s0_6.json.gz:6", "topup/downtown_treb_treb_s1_1.json.gz:20",
    "topup/downtown_treb_treb_s1_7.json.gz:6", "topup/downtown_urbie_urbie_s1_2.json.gz:27"}
_ENEMY_HEX = {  # M-enemy-hex: a jump onto the enemy at the bottom of depth-2 water
    "topup/downtown_urbie_locust_s7_3.json.gz:16", "topup/downtown_urbie_urbie_s1_3.json.gz:32"}
_RUBBLE = {     # M-rubble / [rubble roll]: Java rolls on entering rubble, the sim does not (T-009)
    "topup/downtown_preta_preta_s1_1.json.gz:22", "topup/downtown_treb_treb_s0_0.json.gz:24"}
_CF0 = {        # a building hex at CF 0 that still stands (T-763)
    "topup/downtown_preta_preta_s1_4.json.gz:5"}
END_RESIDUAL: dict[str, set[str]] = {
    "slice": {"move:" + s for s in _PILOT_OUT | _ENEMY_HEX | _RUBBLE},
    "building": {"move:" + s for s in _RUBBLE | _CF0},
}

pytestmark = pytest.mark.skipif(
    not C.FIXTURE.exists() or not PROBE_FIXTURE.exists()
    or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixtures or the megamek board files are missing")


# ---------------------------------------------------------------------------
# The search each reader asks for
# ---------------------------------------------------------------------------

def _downtown_game():
    cfg = MegaMekConfig(backend="sim", board=DOWNTOWN, rl_unit="Locust LCT-1V",
                        opponent_unit=["Hunchback HBK-4G"], randomize_start=True,
                        max_game_rounds=30, enemy_reach_channels=True, seed=3, max_bv_ratio=0)
    cfg.megamek_dir = "../megamek"
    env = MegaMekSimEnv(config=cfg)
    env.reset(seed=3)
    game = env._game
    game.rl_moves_first = True
    return env, game


def _closure(game):
    movement.reachable_closure(UNIT_TEMPLATES["Locust LCT-1V"], game.board,
                               (game.opp_unit.x, game.opp_unit.y))


READERS = {
    # (module whose enumerate_moves the reader calls, the call)
    "reach": (reach, lambda g: reach.enemy_reachable_hexes(g)),
    "pred_reply": (pred_reply, lambda g: pred_reply.enemy_legal_moves(g)),
    "reply_ghost": (reply, lambda g: reply.predict_replies(
        g, enumerate_moves(g.rl_unit, g.board, g.opp_unit), ghost=True)),
    "scripted_opponent": (game_movement, lambda g: g._opponent_legal_moves(g.opp_unit)),
    "reachable_closure": (movement, _closure),
}


@lru_cache(maxsize=None)
def requested_search(name: str) -> bool:
    """The ``step_search`` the reader passes to ``enumerate_moves`` (True:
    Java's step search; the argument left out means its default, True).
    Every call it makes must ask for the same."""
    module, call = READERS[name]
    seen = []
    real = enumerate_moves

    def spy(*a, **kw):
        seen.append(kw.get("step_search", True))
        return real(*a, **kw)

    env, game = _downtown_game()
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(module, "enumerate_moves", spy)
        call(game)
    finally:
        mp.undo()
        env.close()
    assert seen, f"{name} did not enumerate a list"
    assert len(set(seen)) == 1, f"{name} asks for two searches: {seen}"
    return seen[0]


# ---------------------------------------------------------------------------
# Java's lists
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _probes():
    return load(PROBE_FIXTURE)


def probe_differences(step_search: bool) -> dict:
    """{(collection, probe): (Java-only rows, sim-only rows)} over the
    Downtown position probes whose rows differ."""
    out = {}
    for name in ("downtown_trebuchet", "downtown_jenner"):
        coll = _probes()["collections"][name]
        board = C.board_for(coll["board"])
        for row in coll["probes"]:
            obs = observation(coll, row)
            me = reconstruct_unit(extract_unit_state(obs, coll["rl_owner"]), coll["unit"])
            enemy = next((reconstruct_unit(u, coll["opponent"]) for u in obs["units"]
                          if u["owner"] != coll["rl_owner"] and u.get("crit_state") is not None),
                         None)
            java = {tuple(m) for m in row["moves"]}
            sim = variants(enumerate_moves(me, board, enemy=enemy, step_search=step_search))
            if java != sim:
                out[(name, tuple(row["probe"]))] = (len(java - sim), len(sim - java))
    return out


def _states(which: str) -> list[dict]:
    path = C.FIXTURE if which == "slice" else C.BUILDING_FIXTURE
    return [st for st in C.load_fixture(path)["states"]
            if st["k"] == "move" and st["board"] == DOWNTOWN]


def end_differences(which: str, step_search: bool) -> dict:
    """{state id: (Java-only end states, sim-only end states)} over the
    Downtown move states of *which* whose end states differ."""
    board = C.board_for(DOWNTOWN)
    out = {}
    for st in _states(which):
        o = {"units": st["units"], "active_entity_id": st["active"], "moves": st["moves"],
             "pre": st.get("pre"), "bld": st.get("bld")}
        res = C.compare_moves(o, board, lambda me, b, en: enumerate_moves(
            me, b, en, step_search=step_search))
        if "skip" in res:
            continue
        if res["java_only_end"] or res["sim_only_end"]:
            out[C.state_id(st)] = (len(res["java_only_end"]), len(res["sim_only_end"]))
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(READERS))
def test_reader_asks_for_the_step_search(name):
    assert requested_search(name) is True


@pytest.mark.parametrize("name", sorted(READERS))
def test_reader_list_is_javas_on_the_probes(name):
    diff = probe_differences(requested_search(name))
    assert not diff, f"{len(diff)} of 542 probes differ: {sorted(diff.items())[:3]}"


@pytest.mark.parametrize("which", ["slice", "building"])
@pytest.mark.parametrize("name", sorted(READERS))
def test_reader_end_states_are_javas(name, which):
    got = end_differences(which, requested_search(name))
    assert set(got) == END_RESIDUAL[which], sorted(got.items())[:5]


def test_the_default_search_fails():
    """The control: what the readers asked for before (the default search
    from a street or roof start). Measured 2026-12-17."""
    probes = probe_differences(False)
    assert (len(probes), sum(j for j, _s in probes.values()),
            sum(s for _j, s in probes.values())) == (306, 4066, 6365)
    ends = {w: end_differences(w, False) for w in ("slice", "building")}
    assert {w: len(d) for w, d in ends.items()} == {"slice": 72, "building": 2}


# ---------------------------------------------------------------------------
# Princess's jumps off a roof (T-764)
# ---------------------------------------------------------------------------
# Java's jump search counts the altitude from the entity's elevation
# (MoveStep.java:3524-3541); the sim's from the building group's highest roof
# gave her jumps from a lower roof of the group that Java's search refuses.
# On the rank-term Downtown fixture (``tests/test_princess_rank_terms_terrain.py``,
# megamek 3954a1b63b) every replayed decision of a unit with jump jets is
# compared: her ranked jumps against Java's ranked set.

_JUMP = 1 << 26


def her_jump_differences() -> dict:
    """{decision: (Java-only jumps, sim-only jumps)} over the replayed
    Downtown rank-term decisions of a jumper whose ranked jumps differ, and
    the number compared."""
    import tests.test_princess_rank_terms_terrain as T
    from megamek_gym.sim.princess_physical import princess_view
    ps = T.ps
    out, n = {}, 0
    for d in T._fixture("downtown")[1]:
        if d["opp"]["mp_jump"] <= 0 or d.get("ranked_all") is None:
            continue
        why, rep = T._replay(d)
        if why:
            continue
        opp, _rl, _b, _g, _cands, ranked = rep
        obs = princess_view(opp)
        n += 1
        sim = {v for v in (ps.sim_path_key(m, opp, obs) for m in ranked) if v & _JUMP}
        java = {v for v in d["ranked_all"] if v & _JUMP}
        if sim != java:
            out[T._ident(d)] = (len(java - sim), len(sim - java))
    return out, n


def test_her_jumps_are_javas():
    diff, n = her_jump_differences()
    assert n == 213
    assert not diff, diff


def test_her_jumps_from_the_group_roof_fail(monkeypatch):
    """The seeded error: her jumps from the building group's highest roof (the
    rule before T-764). Measured 2026-12-17: five decisions, every difference
    a sim-only jump, three of them from a roof lower than its group's."""
    from megamek_gym.sim import princess_paths
    monkeypatch.setattr(princess_paths, "_own_elevation_jumps", False)
    diff, n = her_jump_differences()
    assert n == 213
    assert diff == {("Downtown", "Jenner", 8, 9, 0): (0, 30),
                    ("Downtown", "UrbanMech", 5, 14, 0): (0, 12),
                    ("Downtown", "UrbanMech", 5, 15, 0): (0, 18),
                    ("Downtown", "UrbanMech", 6, 15, 0): (0, 12),
                    ("Downtown", "UrbanMech", 6, 27, 0): (0, 12)}


# ---------------------------------------------------------------------------
# The readers' own calls (review of 2026-12-17: the tests above check the
# search each reader asks for, then run it themselves; these run Java's states
# through the readers, so the unit, the units blocking and the sprint switch
# each reader passes are checked too)
# ---------------------------------------------------------------------------

def _probe_states():
    """(collection, probe, Java's rows, the unit, the other unit) of every
    Downtown position probe, the units as Java sent them."""
    for name in ("downtown_trebuchet", "downtown_jenner"):
        coll = _probes()["collections"][name]
        board = C.board_for(coll["board"])
        for row in coll["probes"]:
            obs = observation(coll, row)
            me = reconstruct_unit(extract_unit_state(obs, coll["rl_owner"]), coll["unit"])
            other = next(reconstruct_unit(u, coll["opponent"]) for u in obs["units"]
                         if u["owner"] != coll["rl_owner"] and u.get("crit_state") is not None)
            yield name, tuple(row["probe"]), {tuple(m) for m in row["moves"]}, board, me, other


def _as_enemy(game, board, unit, other, allow_sprint=False):
    """*game* with *unit* as the enemy (the opponent the readers enumerate for)
    and *other* as the RL unit, moving first."""
    game.board = board
    game.opp_units = [unit]
    game.rl_unit = other
    game.rl_moves_first = True
    game.allow_sprint = allow_sprint
    return game


@lru_cache(maxsize=1)
def _readers_on_probes() -> dict:
    env, game = _downtown_game()
    out = {}
    try:
        for name, probe, java, board, me, other in _probe_states():
            g = _as_enemy(game, board, me, other)
            out[(name, probe)] = {
                "java": java, "enemy_hex": (other.x, other.y),
                "reach": reach.enemy_reachable_hexes(g),
                "pred_reply": {(m["dest_x"], m["dest_y"])
                               for m in pred_reply.enemy_legal_moves(g)},
                "scripted_opponent": variants(g._opponent_legal_moves(me)),
            }
    finally:
        env.close()
    return out


def test_scripted_opponent_is_javas_list_on_the_probes():
    """``Game._opponent_legal_moves`` run on each probe (the probe's unit as
    the scripted opponent, the other unit as the RL unit): Java's rows
    exactly, the RL unit's hex blocked as Java's second ``RLBotClient`` has
    it (catches a list that leaves the RL unit out)."""
    got = _readers_on_probes()
    bad = [k for k, v in got.items() if v["scripted_opponent"] != v["java"]]
    assert len(got) == 542 and not bad, bad[:5]


@pytest.mark.parametrize("name", ["reach", "pred_reply"])
def test_enemy_blocks_on_the_probes(name):
    """The enemy reach and predicted-reply readers run on each probe (the
    probe's unit as the enemy): the hexes of Java's rows plus, by the
    documented shortcut (reach.py: no hex blocked), the RL unit's own hex
    where the enemy reaches it with that hex open -- 39 of the 542 probes,
    nothing else. A reader that blocks the RL unit's hex gives Java's hexes
    everywhere and fails the count."""
    got = _readers_on_probes()
    n_open = 0
    for k, v in got.items():
        java_hexes = {(r[0], r[1]) for r in v["java"]}
        hexes = v[name]
        assert java_hexes <= hexes, k
        assert hexes - java_hexes <= {v["enemy_hex"]}, (k, hexes - java_hexes)
        n_open += v["enemy_hex"] in hexes
    assert n_open == 39


def _java_sprints():
    from tools.validation.sprint_states import FIXTURE as SPRINT_FIXTURE, load_fixture
    if not SPRINT_FIXTURE.exists():
        pytest.skip("sprint fixture missing")
    return [r for r in load_fixture()["moves"]
            if r["other"] is not None and not r["before"]["crew_unconscious"]
            and r["before"]["mp_used"] == 0]


@pytest.mark.parametrize("name", ["reach", "pred_reply"])
def test_enemy_blocks_hold_javas_sprints(name):
    """Every sprint Java played in the dual-bot sprint games
    (``tests/data/sprint_states.json.gz``, megamek ``6463b6e96d``) is in the
    reader's list of that unit, the game's ``allow_sprint`` on: the hex for
    reach, (hex, facing) among the sprints of the predicted-reply list (catches a reader that drops the sprint switch)."""
    env, game = _downtown_game()
    missing, n = [], 0
    try:
        for r in _java_sprints():
            board = C.board_for(r["board"])
            me = reconstruct_unit(r["before"], r["unit"])
            other = reconstruct_unit(r["other"], r["unit"])
            g = _as_enemy(game, board, me, other, allow_sprint=True)
            m = r["move"]
            n += 1
            if name == "reach":
                ok = (m["dest_x"], m["dest_y"]) in reach.enemy_reachable_hexes(g)
            else:
                # (hex, facing) of a sprint: the reader leaves the other
                # unit's hex open, so a path's MP can differ from Java's
                # (8 of the 382 here), its end state not
                ok = (m["dest_x"], m["dest_y"], m["facing"]) in {
                    (s["dest_x"], s["dest_y"], s["facing"])
                    for s in pred_reply.enemy_legal_moves(g) if s.get("is_sprint")}
            if not ok:
                missing.append(r["id"])
    finally:
        env.close()
    assert n == 382
    assert missing == []


def test_reply_ghost_call():
    """The reply ghost's list (``reply.predict_replies(ghost=True)``) is built
    inside the reply oracle, whose output is not the list: no Java record
    compares to it, so its call is checked by a spy on a Downtown game with
    sprint on -- the enemy's list, no unit blocking, the game's sprint switch."""
    env, game = _downtown_game()
    game.allow_sprint = True
    calls = []
    real = enumerate_moves

    def spy(*a, **kw):
        calls.append((a, kw))
        return real(*a, **kw)

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(reply, "enumerate_moves", spy)
        reply.predict_replies(game, real(game.rl_unit, game.board, game.opp_unit), ghost=True)
    finally:
        mp.undo()
        env.close()
    assert len(calls) == 1
    (unit, board, enemy), kw = calls[0][0][:3], calls[0][1]
    assert unit is game.opp_unit and board is game.board and enemy is None
    assert kw.get("allow_sprint") is True and kw.get("step_search", True) is True


# ---------------------------------------------------------------------------
# The scripted opponent's moves played along their step elevations (T-761)
# ---------------------------------------------------------------------------
# Java plays any entity's path with the server's ``MovePathHandler``, whichever
# client sent it (a dual-bot game's second ``RLBotClient`` included), so a move
# of the scripted opponent's list is played exactly as the same move of the RL
# unit: the same rolls in the same order (the backward elevation-change roll
# of a roof step, MovePathHandler.java:4749-4773, among them) and the same end.
# No Java record holds such an opponent move (TODO.md T-771), so it is pinned
# against the RL unit's play, which the T-741 replays pin. The control: the
# elevations' roof steps are played (their collapse checks), the same moves
# without them play none, so the comparison sees the elevations.

def _played(game, unit, move, enemy):
    info = game._execute_move(unit, [move], 0, (enemy.x, enemy.y))
    from megamek_gym.sim.elevation import unit_elevation
    return (game.rng.getstate(), unit_elevation(unit, game.board), repr(unit.to_obs_dict()),
            repr(info))


def test_scripted_opponent_plays_its_moves_as_the_rl_unit():
    """A prone scripted opponent standing up and stepping over the roofs (the
    moves of the dual Trebuchet Downtown games that found the 2026-12-17 stand-up bug): played as
    the RL unit plays them, on several dice streams. The comparison sees the
    elevations: their play makes Java's collapse check on every roof step
    (``Game._check_for_collapse``, MovePathHandler.java:4828-4853), the same
    moves without them make none. (Until 2026-12-17 the elevations also changed
    where these moves ended: the roof step stopped a unit that had just
    stood up; since then they end alike on these moves.)"""
    from megamek_gym.sim.elevation import hex_elevation
    env, game = _downtown_game()
    checks = []
    check = type(game)._check_for_collapse

    def spy(self, *a, **kw):
        checks.append(a[:2])
        return check(self, *a, **kw)
    try:
        type(game)._check_for_collapse = spy
        game.opponent_move_source = "legal"
        board, rl = game.board, game.rl_unit
        n = roof_checks = 0
        for x in range(board.width):
            for y in range(board.height):
                if (x, y) == (rl.x, rl.y):
                    continue
                opp = game.opp_unit
                opp.place(x, y, hex_elevation(board, x, y))
                opp.facing, opp.prone = 0, True
                for m in game._opponent_legal_moves(opp):
                    if (m.get("is_jump") or not m.get("elevations")
                            or not any(board._bldg_cf[hx][hy] > 0 for hx, hy in m["path"])):
                        continue
                    n += 1
                    bare = {k: v for k, v in m.items() if k != "elevations"}
                    for seed in range(3):
                        a = game.clone(seed)
                        checks.clear()
                        as_opp = _played(a, a.opp_unit, m, a.rl_unit)
                        opp_checks = list(checks)
                        b = game.clone(seed)
                        b.rl_unit, b.opp_units = b.opp_units[0], [b.rl_unit]
                        checks.clear()
                        assert _played(b, b.rl_unit, m, b.opp_unit) == as_opp, ((x, y), m["path"])
                        assert checks == opp_checks, ((x, y), m["path"])
                        c = game.clone(seed)
                        checks.clear()
                        _played(c, c.opp_unit, bare, c.rl_unit)
                        assert not checks
                        roof_checks += len(opp_checks)
    finally:
        type(game)._check_for_collapse = check
        env.close()
    assert n > 100, n
    assert roof_checks > n, "the elevations' roof steps were not played"


# ---------------------------------------------------------------------------
# reachable_closure over (hex, elevation) states (T-762)
# ---------------------------------------------------------------------------
# No Java record of the closure (a sim construct); its deployment zones are the
# same with or without the floors (2026-12-17-t760-step-search-readers), so
# the states it expands are checked against the rule: every move of the RL
# list is continued from where it leaves the unit -- its last step's elevation
# (Java's ``Entity.calcElevation``), the hex's for a jump. Today no move from
# a street or roof start ends off its hex's elevation on Downtown (0 of about
# 350,000 ground moves of six units, 2026-12-17 review; climb mode is the
# sim's only mode) and the closure starts on a street or roof, so continuing
# every move from its hex's elevation gives the same states: the test can see
# that error only once a start inside a building can occur.

def test_closure_continues_from_each_move_end():
    from megamek_gym.sim.elevation import hex_elevation, unit_elevation
    board = C.board_for(DOWNTOWN)
    called, ends = set(), set()
    real = enumerate_moves

    def spy(unit, *a, **kw):
        out = real(unit, *a, **kw)
        called.add((unit.x, unit.y, unit_elevation(unit, board)))
        for m in out:
            e = m.get("elevations")
            ends.add((m["dest_x"], m["dest_y"],
                      e[-1] if e and not m.get("is_jump")
                      else unit_elevation(unit, board) if (m["dest_x"], m["dest_y"]) == (unit.x, unit.y)
                      else hex_elevation(board, m["dest_x"], m["dest_y"])))
        return out

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(movement, "enumerate_moves", spy)
        movement.reachable_closure(UNIT_TEMPLATES["Locust LCT-1V"], board, (3, 10))
    finally:
        mp.undo()
    assert ends <= called
    assert len(called) > 100


# ---------------------------------------------------------------------------
# The order of her jumps from a roof lower than its group's (T-764)
# ---------------------------------------------------------------------------
# The stored Java sets keep no list order on Downtown (the rank-term and path
# fixtures store sets; the tie-order fixture is Woodland / Desert only), so the
# order is pinned against the rule: Java's jump search admits a step up to
# entity elevation + start hex level + available jump MP (MoveStep.java:
# 4295-4304, megamek 6463b6e96d; the building test MovePath.java:569-582
# likewise from the entity's elevation), so ``java_jump_order``'s node order is
# the search capped there, not at the group's highest roof.

def test_her_jump_order_from_a_lower_roof():
    from megamek_gym.sim import princess_paths as pp
    from megamek_gym.sim.elevation import hex_elevation
    from megamek_gym.sim.movement import jump_mp_with_terrain
    from megamek_gym.sim.unit import Unit
    board = C.board_for(DOWNTOWN)
    poses = [(x, y) for x in range(board.width) for y in range(board.height)
             if board._bldg_cf[x][y] > 0 and board._bldg_roof[x][y] > board._bldg_elev[x][y]]
    assert poses
    differ = 0
    for x, y in poses:
        for facing in range(6):
            u = Unit(UNIT_TEMPLATES["Jenner JR7-D"], 2, 1)
            u.place(x, y, hex_elevation(board, x, y))
            u.facing = facing
            moves = pp._jump_paths(u, board, None, None)
            avail = jump_mp_with_terrain(u, board)
            own = board._elev[x][y] + board._bldg_elev[x][y]
            group = board._elev[x][y] + board._bldg_roof[x][y]
            last = len(moves)

            def by(cap):
                order = pp._jump_node_order(board, x, y, facing, u.jump_mp, cap + avail, avail)
                return sorted(moves, key=lambda m: order.get(
                    (m["dest_x"], m["dest_y"], m["facing"]), last))
            got = pp.java_jump_order(list(moves), u, board)
            assert got == by(own), (x, y, facing)
            differ += by(group) != got
    assert differ > 0, "no pose where the group roof would order her jumps otherwise"
