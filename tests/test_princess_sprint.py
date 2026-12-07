"""Princess with the TacOps sprinting option on, against Java's own records.

Fixtures (megamek branch ``rl-princess-sprint-dump``: ``main`` + the
``rl.debug.paths`` long-range dump of ``rl-mtc-dump``; no JVM here):

* ``tests/data/princess_sprint_states.json.gz`` — every real-Princess move
  decision of 174 games played with ``tacopsSprint`` on
  (``tools/validation/princess_path_states.py --tacops-sprint``), in cells:
  six mirrors x four boards x (RL unit parked | RL unit engaging, itself
  sprinting), a prone Princess unit on one leg (three units), and a Locust
  without its laser closing on a parked RL unit;
* ``tests/data/princess_sprint_kicks.json.gz`` — Java's kick guesses
  (``rl.debug.physk``) on every sprint path of those games that ends next to
  a moved enemy.

What Java does with the option on (docs/experiments/2026-12-07-princess-sprint.md):
a step past run MP within sprint MP compiles as ``MOVE_SPRINT`` instead of
illegal (MoveStep.java:2165-2186), so her long-range list keeps its clipped
path and decorations up to sprint MP (Princess.java ``clipToPossible``,
PathDecorator.java:132-137), a prone unit's turns past run MP are sprints
among her unit paths, and her ranker scores a sprint path like any other
(BasicPathRanker.java:480-486: own damage as if she could fire) but for the
kick guesses (no own kick; the enemy's kick -1, FireControl.java:384-387).

Per cell every comparison of tests/test_princess_longrange.py with the
movement type added: search, list, decorations by type, behaviour and ranked
set, rank and expected damage bit for bit, her pick first. Exact on Woodland
and Desert Mountain 2 (named exceptions, none of them a sprint), counted by
status on BattleForce 2 and City (Downtown), whose unit-path gaps are known.
"""
from __future__ import annotations

import gzip
import json
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

import tests.test_princess_longrange as T
import tests.test_princess_physical as TP
from megamek_gym.sim import princess
from megamek_gym.sim import princess_longrange as lr
from megamek_gym.sim import princess_paths as pp
from megamek_gym.sim import princess_physical as ph
from tools.validation import princess_path_states as ps

FIXTURE = Path(__file__).parent / "data" / "princess_sprint_states.json.gz"
KICKS = Path(__file__).parent / "data" / "princess_sprint_kicks.json.gz"

EXACT_CELLS = ["c1_wood_park", "c1_wood_eng", "c1_des_park", "c1_des_eng",
               "prone_hb", "prone_jn", "prone_tb",
               "kick_w14", "kick_w15", "kick_d14", "kick_d15"]
COUNTED_CELLS = ["c1_bf_park", "c1_bf_eng", "c1_dt_park", "c1_dt_eng"]
CELLS = EXACT_CELLS + COUNTED_CELLS

# Decisions of the exact cells that are not reproduced, by cause. None is a
# sprint: each is the same with the option's flag off in the sim.
EXCEPTIONS = {
    # her unit paths are neither the list found around the RL unit's old hex
    # nor one found around its new hex (the RL unit had just sprinted two
    # hexes past her); cause open, proposed BACKLOG row
    ("c1_wood_eng", "Locust", 10, 6): "unit paths",
    # her Jenner standing on one leg: Java has no jump onto two hexes the sim
    # lists; cause open, proposed BACKLOG row
    ("c1_des_eng", "Jenner", 11, 6): "unit paths",
    ("c1_des_eng", "Jenner", 11, 7): "unit paths",
    # three pilot hits: the observation does not say whether her pilot is
    # awake (it was: she has paths); the reconstruction takes it for out
    ("prone_hb", "Hunchback", 24, 4): "unit paths",
    ("prone_jn", "Jenner", 24, 2): "unit paths",
}


@lru_cache(maxsize=1)
def _fixture():
    return ps.load_fixture(FIXTURE)


def _recs(cell: str, sprint: bool | None = None) -> list[dict]:
    """The cell's decisions as tests/test_princess_longrange.py's records;
    *sprint*: the option's flag the sim is run with (default: the game's)."""
    out = []
    for d in _fixture()[1]:
        if d["cell"] != cell:
            continue
        if sprint is not None:
            d = dict(d, sprint=sprint)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = T._board_for(d)
            opp, rl = T._units(d)
        rec = {"d": d, "id": (cell, d["unit"].split()[0], d["seed"], d["round"]),
               "b": b, "opp": opp, "rl": rl}
        if d["round"] == 1 and not cell.startswith("c1_"):
            # the injected state reaches her unit after her first search
            rec["skip"] = "state injected after her search"
        else:
            rec["skip"] = T._skip(d, b, opp, rl)
        rec["note"] = None if rec["skip"] else T._note(d, b, opp, rl)
        out.append(rec)
    return out


def _is_sprint(v: int) -> bool:
    return ps.unpack_path(v)["type"] == "MOVE_SPRINT"


def _typed_lists(rec: dict) -> tuple[bool, int]:
    """(her clipped paths and decorations equal Java's with the movement
    type, Java's sprint decorations) of a decision with a long-range list."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    li = d["lr"]["list"]
    _c, _dests, enemy, _dmg = T._search_inputs(rec)
    res = lr.long_range_list(opp, b, T._long_paths(rec), [], (rl.x, rl.y), None, enemy,
                             sprint=T._sprint(rec))
    obs = opp.to_obs_dict()
    same = len(res.groups) == len(li["groups"])
    n = 0
    for (_lp, pruned, deco, _sim), jg in zip(res.groups, li["groups"]):
        java = Counter(T._unpacked_typed(v) for v in jg["deco"])
        n += sum(c for k, c in java.items() if k[-1] == "MOVE_SPRINT")
        jp = jg["pruned"]
        same = (same and java == Counter(T._skey_typed(m, opp, obs) for m in deco)
                and ("OTHER" if not jp[8] else jp[5]) == T._skey_typed(pruned, opp, obs)[-1])
    return same, n


def analyse(recs: list[dict]) -> tuple[Counter, dict]:
    """Counts of every comparison over the records, and the decisions that
    differ: id -> what."""
    n, bad = Counter(), {}
    for rec in recs:
        d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
        if rec["skip"]:
            n["skip: " + rec["skip"]] += 1
            continue
        if rec["note"] == "no walk MP":
            n["no walk MP"] += 1
            continue
        n["compared"] += 1
        got = T._compare_search(rec)
        if got.pop("empty"):
            n["no destination"] += 1
        elif not all(got.values()):
            n["search differs"] += 1
            bad.setdefault(rec["id"], "search")
        li = d["lr"]["list"]
        if li is not None and li["result"] == "long":
            n["long lists"] += 1
            typed, sprints = _typed_lists(rec)
            n["java sprint decorations"] += sprints
            if not (all(T._compare_list(rec).values()) and typed):
                n["list differs"] += 1
                bad.setdefault(rec["id"], "list")
        res = T._compare_decision(rec)
        n["decision " + res] += 1
        if res != "ok":
            bad.setdefault(rec["id"], res)
        n["java picks a sprint"] += _is_sprint(d["java"]["best"])
        choice, same, obs = T._decide(rec, anchor=True)
        if not (same and choice.behavior == d["java"]["behavior"]):
            continue
        sim: dict[int, set] = {}
        for m, k in zip(choice.paths, choice.keys):
            sim.setdefault(ps.sim_path_key(m, opp, obs), set()).add((k[0], k[2]))
        java: dict[int, set] = {}
        for v, rank, dmg in d["top"]:
            java.setdefault(v, set()).add((rank, dmg))
        if not all(v in sim for v in java):
            n["rank: path missing"] += 1
        elif d.get("armor_logged") is not None and d["armor_logged"] != sum(
                max(0, a["armor"]) + max(0, a.get("rear_armor", 0)) for a in d["opp"]["armor"]):
            n["rank: stale units"] += 1
        elif any(java[v] - sim[v] for v in java):
            n["rank differs"] += 1
            bad.setdefault(rec["id"], "rank")
        else:
            n["rank exact"] += 1
            stored = [(v, dm) for v, _r, dm in d["top"] if _is_sprint(v)]
            n["sprint paths ranked exact"] += len(stored)
            n["sprint paths ranked exact, own damage"] += sum(1 for _v, dm in stored if dm > 0)
            n["sprint paths ranked exact, next to a moved enemy"] += sum(
                1 for v, _dm in stored if d["rl_moved"]
                and b.hex_distance(v & 31, v >> 5 & 31, rl.x, rl.y) <= 1)
            best = max(choice.keys)
            first = {ps.sim_path_key(m, opp, obs)
                     for m, k in zip(choice.paths, choice.keys) if k == best}
            if d["java"]["best"] in first:
                n["her pick first"] += 1
            else:
                n["her pick not first"] += 1
                bad.setdefault(rec["id"], "pick")
    return n, bad


@lru_cache(maxsize=None)
def _cell(cell: str) -> tuple[Counter, dict]:
    return analyse(_recs(cell))


# Per cell, every count of ``analyse`` (zero counts left out).
EXPECTED: dict[str, dict] = {'c1_wood_park': {'compared': 103,
                  'decision ok': 103,
                  'her pick first': 103,
                  'java picks a sprint': 17,
                  'java sprint decorations': 6388,
                  'long lists': 19,
                  'no destination': 7,
                  'no walk MP': 1,
                  'rank exact': 103,
                  'skip: partial': 4,
                  'sprint paths ranked exact': 173,
                  'sprint paths ranked exact, next to a moved enemy': 2,
                  'sprint paths ranked exact, own damage': 9},
 'c1_wood_eng': {'compared': 116,
                 'decision ok': 115,
                 'decision unit paths': 1,
                 'her pick first': 113,
                 'java picks a sprint': 16,
                 'java sprint decorations': 6462,
                 'long lists': 22,
                 'no destination': 5,
                 'rank exact': 113,
                 'rank: path missing': 2,
                 'skip: partial': 2,
                 'sprint paths ranked exact': 145,
                 'sprint paths ranked exact, own damage': 2},
 'c1_des_park': {'compared': 123,
                 'decision ok': 123,
                 'her pick first': 123,
                 'java picks a sprint': 2,
                 'java sprint decorations': 20,
                 'long lists': 17,
                 'no destination': 9,
                 'rank exact': 123,
                 'sprint paths ranked exact': 22},
 'c1_des_eng': {'compared': 117,
                'decision ok': 115,
                'decision unit paths': 2,
                'her pick first': 114,
                'java picks a sprint': 14,
                'java sprint decorations': 3528,
                'long lists': 26,
                'no destination': 5,
                'no walk MP': 1,
                'rank exact': 114,
                'rank: path missing': 1,
                'sprint paths ranked exact': 117,
                'sprint paths ranked exact, own damage': 2},
 'prone_hb': {'compared': 15,
              'decision ok': 14,
              'decision unit paths': 1,
              'her pick first': 10,
              'java picks a sprint': 1,
              'java sprint decorations': 6,
              'long lists': 6,
              'no walk MP': 1,
              'rank exact': 10,
              'rank: stale units': 4,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 22,
              'sprint paths ranked exact, own damage': 18},
 'prone_jn': {'compared': 14,
              'decision ok': 13,
              'decision unit paths': 1,
              'her pick first': 7,
              'java picks a sprint': 6,
              'java sprint decorations': 19,
              'long lists': 8,
              'no walk MP': 1,
              'rank exact': 7,
              'rank: stale units': 6,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 14,
              'sprint paths ranked exact, next to a moved enemy': 2,
              'sprint paths ranked exact, own damage': 12},
 'prone_tb': {'compared': 13,
              'decision ok': 13,
              'her pick first': 11,
              'java picks a sprint': 1,
              'java sprint decorations': 1,
              'long lists': 1,
              'no walk MP': 1,
              'rank exact': 11,
              'rank: stale units': 2,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 20,
              'sprint paths ranked exact, own damage': 14},
 'kick_w14': {'compared': 23,
              'decision ok': 23,
              'her pick first': 23,
              'rank exact': 23,
              'skip: state injected after her search': 6},
 'kick_w15': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'java picks a sprint': 13,
              'java sprint decorations': 7102,
              'long lists': 13,
              'rank exact': 24,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 117},
 'kick_d14': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'no destination': 1,
              'rank exact': 24,
              'skip: state injected after her search': 6},
 'kick_d15': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'java picks a sprint': 11,
              'java sprint decorations': 4740,
              'long lists': 11,
              'rank exact': 24,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 99},
 'c1_bf_park': {'compared': 107,
                'decision ok': 102,
                'decision set: long-range list': 3,
                'decision unit paths': 2,
                'her pick first': 105,
                'java picks a sprint': 17,
                'java sprint decorations': 6767,
                'long lists': 17,
                'no destination': 5,
                'rank exact': 105,
                'search differs': 1,
                'skip: enumerator thread': 2,
                'skip: partial': 1,
                'sprint paths ranked exact': 106,
                'sprint paths ranked exact, own damage': 8},
 'c1_bf_eng': {'compared': 108,
               'decision ok': 83,
               'decision set: long-range list': 1,
               'decision set: unit paths ranked': 1,
               'decision unit paths': 23,
               'her pick first': 83,
               'java picks a sprint': 7,
               'java sprint decorations': 644,
               'long lists': 12,
               'no destination': 7,
               'rank exact': 83,
               'rank: path missing': 1,
               'rank: stale units': 1,
               'skip: enumerator thread': 1,
               'skip: partial': 1,
               'sprint paths ranked exact': 14},
 'c1_dt_park': {'compared': 111,
                'decision ok': 37,
                'decision set: unit paths ranked': 10,
                'decision unit paths': 64,
                'her pick first': 41,
                'java picks a sprint': 1,
                'java sprint decorations': 43,
                'list differs': 1,
                'long lists': 4,
                'no destination': 4,
                'no walk MP': 1,
                'rank differs': 2,
                'rank exact': 41,
                'rank: path missing': 2,
                'rank: stale units': 2,
                'skip: enumerator thread': 1,
                'skip: partial': 6,
                'sprint paths ranked exact': 2,
                'sprint paths ranked exact, own damage': 2},
 'c1_dt_eng': {'compared': 92,
               'decision behavior': 3,
               'decision ok': 20,
               'decision set: unit paths ranked': 5,
               'decision unit paths': 64,
               'her pick first': 18,
               'java picks a sprint': 1,
               'java sprint decorations': 300,
               'list differs': 1,
               'long lists': 21,
               'no destination': 2,
               'rank differs': 5,
               'rank exact': 18,
               'rank: path missing': 2,
               'sprint paths ranked exact': 2}}


class TestAgainstJava:
    def test_fixture(self):
        meta, decs = _fixture()
        assert meta["megamek_git"] == "bc731f3993" and len(decs) == 1080
        assert all(d["sprint"] for d in decs)
        assert sorted({d["cell"] for d in decs}) == sorted(CELLS)

    @pytest.mark.parametrize("cell", CELLS)
    def test_cell(self, cell):
        """Every count of the cell; on the exact cells no decision differs
        but the named exceptions."""
        n, bad = _cell(cell)
        assert {k: v for k, v in n.items() if v} == EXPECTED[cell]
        if cell in EXACT_CELLS:
            assert bad == {k: v for k, v in EXCEPTIONS.items() if k[0] == cell}

    def test_she_sprints(self):
        """What the exact cells pin, in total: sprint decorations, sprint
        paths ranked bit for bit (with own damage: scored as if she could
        fire), decisions in which Java's pick is a sprint."""
        tot = Counter()
        for cell in EXACT_CELLS:
            tot.update(_cell(cell)[0])
        assert tot["java sprint decorations"] == TOTALS["java sprint decorations"]
        assert tot["sprint paths ranked exact"] == TOTALS["sprint paths ranked exact"]
        assert (tot["sprint paths ranked exact, own damage"]
                == TOTALS["sprint paths ranked exact, own damage"])
        assert tot["java picks a sprint"] == TOTALS["java picks a sprint"]
        assert tot["her pick not first"] == 0 and tot["rank differs"] == 0
        assert tot["search differs"] == 0 and tot["list differs"] == 0


TOTALS: dict[str, int] = {'java sprint decorations': 28266,
 'sprint paths ranked exact': 729,
 'sprint paths ranked exact, own damage': 57,
 'java picks a sprint': 81}


class TestControls:
    """Seeded errors: each comparison notices the rule it pins."""

    def test_without_the_option_the_lists_differ(self):
        """The sim run with the option off on Java's games with it on: every
        long-range list with a sprint decoration differs, and so do the
        decisions she ranks them in."""
        on, _ = _cell("c1_wood_park")
        off, bad = analyse(_recs("c1_wood_park", sprint=False))
        assert on["list differs"] == 0 and off["list differs"] == CONTROL["lists"]
        assert off["decision ok"] < on["decision ok"]
        assert Counter(bad.values())["list"] == CONTROL["lists"]

    def test_without_the_option_a_prone_unit_has_no_sprint_turn(self):
        on, _ = _cell("prone_tb")
        off, _bad = analyse(_recs("prone_tb", sprint=False))
        assert off["decision unit paths"] > on.get("decision unit paths", 0)

    def test_the_old_zero_rule_changes_her_ranks(self, monkeypatch):
        """Until 2026-12-07 the sim scored a sprint path's own damage as 0.
        With that rule back, the ranks of her sprint paths with own damage
        are not Java's."""
        real = princess.score_move_parts

        def zeroed(move, *a, **kw):
            rank, dmg = real(move, *a, **kw)[:2]
            if move.get("is_sprint") and dmg > 0:
                return (rank - 1.0, 0.0) + tuple(real(move, *a, **kw)[2:])
            return real(move, *a, **kw)

        n, _ = _cell("prone_tb")
        assert n["sprint paths ranked exact, own damage"] > 0
        monkeypatch.setattr(princess, "score_move_parts", zeroed)
        off, bad = analyse(_recs("prone_tb"))
        assert off["rank differs"] > 0 and "rank" in bad.values()


CONTROL: dict[str, int] = {"lists": 19}


# ---------------------------------------------------------------------------
# Kick guesses on sprint paths
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _kicks():
    data = json.loads(gzip.decompress(KICKS.read_bytes()))
    fields = data["meta"]["path_fields"]
    out = []
    for d in data["decisions"]:
        st = d["state"]
        board = TP._board(d["board"])
        me, en = TP.obs_pair(st)
        ctx = ph.physical_context(me, en, board, True)
        for p in d["paths"]:
            r = dict(zip(fields, p))
            m = dict(TP._move(r), is_sprint=True)
            if r["prone"]:
                m["prone"] = True
            out.append((d, r, m, me, ctx, board))
    return out


class TestSprintKicks:
    def test_coverage(self):
        rows = _kicks()
        assert len(rows) == 13
        standing = [r for _d, r, *_ in rows if not r["prone"]]
        # standing sprint paths the enemy could kick: -1, "target sprinted"
        assert sum(1 for r in standing if TP._tn(r["their_tn"]) is not None) == 8
        # sprint turns of a prone unit next to the enemy
        assert len(rows) - len(standing) == 4

    def test_own_kick_impossible_after_a_sprint(self):
        for d, r, m, me, ctx, board in _kicks():
            assert TP._tn(r["my_tn"]) is None and r["my"] == 0.0
            assert ph.my_kick_tn(m, me, ctx, board) is None
            assert ph.my_kick_damage(m, me, ctx, board) == 0.0

    def test_enemy_kick_at_a_sprint_path(self):
        """Java's to-hit number and value of the enemy's kick, exact
        (``TH_TAR_SPRINT``, FireControl.java:384-387)."""
        for d, r, m, me, ctx, board in _kicks():
            assert ph.their_kick_tn(m, me, ctx, board) == TP._tn(r["their_tn"]), (d["cell"], r)
            assert ph.their_kick_damage(m, me, ctx, board) == r["their"], (d["cell"], r)

    def test_control_the_same_path_as_a_run_is_one_harder(self):
        n = 0
        for d, r, m, me, ctx, board in _kicks():
            if r["prone"] or TP._tn(r["their_tn"]) is None:
                continue
            run = dict(m, is_sprint=False)
            assert ph.their_kick_tn(run, me, ctx, board) == r["their_tn"] + 1
            n += 1
        assert n == 8


# ---------------------------------------------------------------------------
# Rules without the fixture
# ---------------------------------------------------------------------------

def _game(allow_sprint: bool, unit="Hunchback HBK-4G", board="Map Set 6/16x17 Woodland"):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = MegaMekSimEnv(MegaMekConfig(backend="sim", rl_unit=unit, opponent_unit=unit,
                                          board=board, allow_sprint=allow_sprint,
                                          max_game_rounds=12))
    return env


class TestRules:
    def test_legal_mp(self):
        env = _game(False)
        env.reset(seed=1)
        u = env._game.opp_units[0]
        assert u.sprint_mp > u.run_mp
        assert lr.legal_mp(u, False) == u.run_mp and lr.legal_mp(u, True) == u.sprint_mp

    def test_prone_turns(self):
        """A prone unit's turns lying down: past run MP only with the option,
        and then sprints (a mek on one leg: walk 1, run 1, sprint 2)."""
        env = _game(False)
        env.reset(seed=1)
        u = env._game.opp_units[0]

        class OneLeg:
            x, y, facing, run_mp, sprint_mp = u.x, u.y, u.facing, 1, 2
        off = pp._prone_paths(OneLeg)
        on = pp._prone_paths(OneLeg, True)
        assert sorted(m["mp_used"] for m in off) == [0, 1, 1]
        assert sorted(m["mp_used"] for m in on) == [0, 1, 1, 2, 2]
        assert [bool(m.get("is_sprint")) for m in on] == [m["mp_used"] == 2 for m in on]
        assert not any(m.get("is_sprint") for m in off)

    def test_search_reaches_sprint_mp_only_with_the_option(self):
        env = _game(False)
        env.reset(seed=1)
        g = env._game
        u, b = g.opp_units[0], g.board
        ctx_off, ctx_on = lr._ListContext(u, b), lr._ListContext(u, b, True)
        assert ctx_off.top == u.run_mp and ctx_on.top == u.sprint_mp

    @pytest.mark.parametrize("allow", [False, True])
    def test_game_passes_the_option(self, allow, monkeypatch):
        """``Game.allow_sprint`` reaches her path lists (and only it)."""
        seen = []
        real = pp.RoundPaths.__init__

        def init(self, *a, **kw):
            seen.append(kw.get("sprint", False))
            real(self, *a, **kw)

        monkeypatch.setattr(pp.RoundPaths, "__init__", init)
        env = _game(allow)
        env.action_space.seed(3)
        env.reset(seed=3)
        for _ in range(3):
            env.step(env.action_space.sample())
        assert seen and set(seen) == {allow}

    def test_her_sprint_is_played_as_a_sprint(self):
        """Seeded games with the option on: she sprints, and in a round she
        sprinted she fires no weapon."""
        sprints = 0
        for seed in range(4):
            env = _game(True)
            env.action_space.seed(seed)
            env.reset(seed=seed)
            done = False
            while not done:
                _o, _r, term, trunc, _i = env.step(env.action_space.sample())
                done = term or trunc
                entry = env._game.round_log[-1]
                her = next(u for u in entry["phase_snapshots"]["post_movement"] if u["owner"] == 1)
                if her["movement_type"] == "sprint":
                    sprints += 1
                    assert all(f["heat_generated"] == 0 and f["total_damage"] == 0
                               for f in entry["opp_firings"])
        assert sprints > 0

    def test_she_does_not_sprint_without_the_option(self):
        for seed in range(2):
            env = _game(False)
            env.action_space.seed(seed)
            env.reset(seed=seed)
            done = False
            while not done:
                _o, _r, term, trunc, _i = env.step(env.action_space.sample())
                done = term or trunc
                entry = env._game.round_log[-1]
                assert all(u["movement_type"] != "sprint"
                           for u in entry["phase_snapshots"]["post_movement"])
