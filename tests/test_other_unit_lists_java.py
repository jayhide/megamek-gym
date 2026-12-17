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
