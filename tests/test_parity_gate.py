"""tools/validation/parity_gate.py (``outcome_parity.py reference build`` / ``gate``):
the reference builder's checks on synthetic stored records, the group statistics,
every verdict, the accepted table's recording, a miniature gate end to end, and
the checked-in reference / accepted table being consistent with each other."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))
import outcome_parity as op  # noqa: E402
import parity_gate as pg  # noqa: E402

BOARD = "Map Set 6/16x17 Woodland"


def _cell(**kw):
    c = dict(arm="princess", rl_unit="Locust LCT-1V", opp_unit="Locust LCT-1V", board=BOARD,
             rl_start=[8, 1], opp_start=[8, 16], max_rounds=40, epsilon=0.2, standoff=None,
             policy="engage")
    c.update(kw)
    return c


def _stats(win, loss, draw, cap=0):
    n = win + loss + draw
    return {"n": n, "outcome": {"WIN": win, "LOSS": loss, "DRAW": draw}, "cap": cap,
            "endings": {}, "scalars": {}, "skid_stops": 0}


# ---------------------------------------------------------------------------
# reference build
# ---------------------------------------------------------------------------

_NO_KEY = object()


def _stored_set(runs: Path, name: str, cell: dict, n: int, megamek="ce1c938d5f", extra_argv=(),
                prefix=(), auto_wake=False, rec_wake=False):
    """A stored Java set: the sim's own games of *cell* relabelled as Java
    records, with the meta.json `outcome_parity.py run` would have written.
    *auto_wake* / *rec_wake* ``_NO_KEY``: a meta run / records from before the
    setting was recorded (T-800)."""
    d = runs / "outcome_parity" / name
    d.mkdir(parents=True)
    recs = [dict(op.play_sim_game(cell, s), backend="java") for s in range(n)]
    if rec_wake is not _NO_KEY:
        recs = [dict(r, java_auto_wake_pilot=rec_wake) for r in recs]
    op.write_jsonl(d / (op.cell_key({**cell, "policy": "engage"}) + "__java.jsonl"), recs)
    argv = [*prefix, "run", "--out", str(d), "--backends", "java", "--arms", cell["arm"],
            "--units", cell["rl_unit"].split()[0], "--board", cell["board"],
            "--rl-start", *map(str, cell["rl_start"]), "--opp-start", *map(str, cell["opp_start"]),
            "--max-rounds", str(cell["max_rounds"]), *extra_argv]
    run = {"time": "2026-11-28 10:00:00", "argv": argv, "git": "abc", "megamek_git": megamek}
    if auto_wake is not _NO_KEY:
        run["auto_wake_pilot"] = auto_wake
    (d / "meta.json").write_text(json.dumps({"runs": [run]}))
    return d, recs


def _sources(tmp: Path, sets, ok=("ce1c938d5f",)):
    p = tmp / "sources.json"
    p.write_text(json.dumps({"megamek_ok": {m: "test" for m in ok}, "sets": sets, "excluded": []}))
    return p


def _set(name, cell, **kw):
    return dict(dir=name, board=cell["board"], rl_start=cell["rl_start"], opp_start=cell["opp_start"],
                arms=[cell["arm"]], units=[cell["rl_unit"].split()[0]], **kw)


class TestReferenceBuild:
    def test_builds_counts_and_provenance(self, tmp_path):
        cell = _cell(max_rounds=6)
        _, recs = _stored_set(tmp_path, "a", cell, 6)
        ref = pg.build_reference(_sources(tmp_path, [_set("a", cell, max_rounds=6)]), tmp_path)
        (cid, c), = ref["cells"].items()
        assert cid == pg.cell_id(cell) and c["group"] == op.cell_key(cell)
        assert c["java"]["n"] == 6 and c["java_seeds"] == [[0, 5]]
        assert sum(c["java"]["outcome"].values()) == 6
        assert c["java"]["cap"] == sum(r["truncated"] for r in recs)
        assert c["sources"][0]["megamek"] == "ce1c938d5f" and c["sources"][0]["used"] == 6
        assert c["sim_games"] == pg.SIM_MIN
        # the ammunition rows are not part of the gate's panel
        assert not set(pg.EXCLUDED_SCALARS) & set(c["java"]["scalars"])

    def test_first_set_wins_a_seed(self, tmp_path):
        cell = _cell(max_rounds=4)
        _stored_set(tmp_path, "a", cell, 3)
        _stored_set(tmp_path, "b", cell, 5)
        ref = pg.build_reference(_sources(tmp_path, [_set("a", cell, max_rounds=4),
                                                     _set("b", cell, max_rounds=4)]), tmp_path)
        c = ref["cells"][pg.cell_id(cell)]
        assert c["java"]["n"] == 5 and [s["used"] for s in c["sources"]] == [3, 2]

    @pytest.mark.parametrize("what, meta_kw, set_kw, msg", [
        ("forced withdrawal", dict(extra_argv=["--java-forced-withdrawal"]), {}, "forced withdrawal on"),
        ("megamek", dict(megamek="adf8f69edb"), {}, "not in megamek_ok"),
        ("board", {}, dict(board="Map Set 6/16x17 BattleForce 2"), "board"),
        ("policy", dict(prefix=["3", "13"]), {}, "policy"),
        # the bridge's autoWakePilot (T-361 / T-800): a set is off unless it says on
        ("auto-wake on", dict(auto_wake=True), {}, "auto-wake on, the set says off"),
        ("auto-wake unrecorded", dict(auto_wake=_NO_KEY), {}, "auto-wake on, the set says off"),
        ("auto-wake off, set on", {}, dict(auto_wake_pilot=True), "auto-wake off, the set says on"),
        ("records on", dict(rec_wake=True), {}, "auto-wake True"),
        ("records unrecorded", dict(rec_wake=_NO_KEY), {}, "auto-wake True"),
    ])
    def test_refuses_a_set_whose_settings_differ(self, tmp_path, what, meta_kw, set_kw, msg):
        cell = _cell(max_rounds=3)
        _stored_set(tmp_path, "a", cell, 2, **meta_kw)
        st = dict(_set("a", cell, max_rounds=3), **set_kw)
        if what == "board":     # the file name follows the board: write it where the set says
            src = tmp_path / "outcome_parity" / "a"
            (src / (op.cell_key({**cell, "board": st["board"]}) + "__java.jsonl")).write_text(
                (src / (op.cell_key(cell) + "__java.jsonl")).read_text())
        with pytest.raises(SystemExit, match=msg):
            pg.build_reference(_sources(tmp_path, [st]), tmp_path)

    def test_a_set_collected_before_t800_builds_when_it_says_auto_wake_on(self, tmp_path):
        """Every Java set before 2026-12-17 had autoWakePilot on and recorded
        nothing: read as on, accepted when the sources file says so, and the
        reference names the setting per source."""
        cell = _cell(max_rounds=3)
        _stored_set(tmp_path, "a", cell, 2, auto_wake=_NO_KEY, rec_wake=_NO_KEY)
        ref = pg.build_reference(_sources(tmp_path, [_set("a", cell, max_rounds=3, auto_wake_pilot=True)]),
                                 tmp_path)
        (c,) = ref["cells"].values()
        assert [s["auto_wake_pilot"] for s in c["sources"]] == [True]

    def test_refuses_records_of_another_policy_seed(self, tmp_path):
        cell = _cell(max_rounds=3)
        d, recs = _stored_set(tmp_path, "a", cell, 4)
        bad = [dict(r, seed=r["seed"] + 100) for r in recs]
        # a standoff drawn from another seed: the record is not this seed's game
        for r in bad:
            r["standoff_rl"] = next(s for s in op.STANDOFFS
                                    if s != op.rl_policy_state(cell, r["seed"]).standoff)
        op.write_jsonl(d / (op.cell_key(cell) + "__java.jsonl"), bad)
        with pytest.raises(SystemExit, match="not the policy seed"):
            pg.build_reference(_sources(tmp_path, [_set("a", cell, max_rounds=3)]), tmp_path)

    def test_parking_set_from_the_wrapper_meta(self, tmp_path):
        cell = _cell(max_rounds=3, rl_unit="Jenner JR7-D", opp_unit="Jenner JR7-D", policy="park:6,5")
        _stored_set(tmp_path, "p", cell, 2, prefix=["6", "5"])
        ref = pg.build_reference(_sources(tmp_path, [_set("p", cell, max_rounds=3, policy="park:6,5")]),
                                 tmp_path)
        (cid,) = ref["cells"]
        assert "__park6-5__" in cid


# ---------------------------------------------------------------------------
# statistics and verdicts
# ---------------------------------------------------------------------------

class TestGroupQuantities:
    def test_equal_samples_have_no_gap(self):
        q = pg.group_quantities([(_stats(60, 30, 10), _stats(60, 30, 10))])
        assert all(v["gap"] == 0 and not v["flagged"] for v in q.values())

    def test_pairs_weigh_equally(self):
        # pair 1: sim 50 vs java 50; pair 2: sim 70 vs java 30 (n differs per side)
        q = pg.group_quantities([(_stats(500, 500, 0), _stats(50, 50, 0)),
                                 (_stats(700, 300, 0), _stats(30, 70, 0))])
        assert q["WIN"]["sim"] == pytest.approx(60.0) and q["WIN"]["java"] == pytest.approx(40.0)
        assert q["WIN"]["gap"] == pytest.approx(20.0) and q["WIN"]["flagged"]

    def test_small_gap_is_not_flagged_however_significant(self):
        q = pg.group_quantities([(_stats(5200, 4800, 0), _stats(5000, 5000, 0))])
        assert abs(q["WIN"]["z"]) > pg.Z_FLAG and q["WIN"]["gap"] < pg.MIN_GAP
        assert not q["WIN"]["flagged"]

    def test_moves_out_of_a_building_counted(self):
        """``exits``: the moves executed without Java's exit rules (the sim
        record's ``exit_<side>_unported`` rolls), apart from the skids."""
        rec = op.play_sim_game(_cell(max_rounds=2), 0)
        a = dict(rec, rolls={**rec["rolls"], "exit_opp_unported": 2, "skid_rl_unported": 1,
                             "bldg_attack_opp_unported": 3, "skid_opp_building": 4})
        st = pg.cell_stats([a, rec], False)
        assert st["exits"] == 2 and st["skid_stops"] == 1 + 2 * rec["rolls"].get("skid_rl_unported", 0)
        assert st["bldg_attacks"] == 3
        assert pg.cell_stats([dict(rec, rolls={**rec["rolls"], "refused_opp": 2, "refused_rl": 1}),
                              rec], False)["refused_steps"] == 3 + 2 * sum(
            v for k, v in rec["rolls"].items() if k.startswith("refused_"))
        # a skid that ends against a building is ported (B2): not a stop short of Java
        assert st["skid_buildings"] == 4 + 2 * sum(v for k, v in rec["rolls"].items()
                                                   if k.startswith("skid_") and k.endswith("_building"))

    def test_skids_into_buildings_on_their_own_line(self):
        res = {"g": dict(_res(_q())["g"], skid_stops_per_1000=1.5, skid_buildings_per_1000=9.0)}
        text = pg.format_gate(res, pg.verdicts(res, None), None)
        short = [ln for ln in text.splitlines() if ln.startswith("skids where the port stops short")]
        bldg = [ln for ln in text.splitlines() if ln.startswith("skids that end against a building")]
        assert short and short[0].endswith("g 1.5") and "building" not in short[0]
        assert bldg and bldg[0].endswith("g 9")

    def test_exits_and_building_attacks_on_separate_lines(self):
        res = {"g": dict(_res(_q())["g"], exits_per_1000=2.5, bldg_attacks_per_1000=7.0)}
        text = pg.format_gate(res, pg.verdicts(res, None), None)
        exit_line = [ln for ln in text.splitlines() if ln.startswith("moves out of a building")]
        attack_line = [ln for ln in text.splitlines() if ln.startswith("Princess's physical attacks")]
        assert exit_line and exit_line[0].endswith("g 2.5")
        assert attack_line and attack_line[0].endswith("g 7")

    def test_cap_is_the_round_cap_share(self):
        q = pg.group_quantities([(_stats(0, 0, 100, cap=80), _stats(0, 0, 100, cap=20))])
        assert q["CAP"]["gap"] == pytest.approx(60.0) and q["CAP"]["flagged"]


def _res(q, errors=0):
    return {"g": {"quantities": q, "sim_errors": errors, "n_sim": 1, "n_java": 1, "pairs": 1,
                  "panel_flags": 0, "skid_stops_per_1000": 0, "cells": {}}}


def _q(win_gap=0.0, flag=()):
    return {k: {"sim": 0, "java": 0, "gap": win_gap if k == "WIN" else 0.0, "z": 0.0, "flagged": k in flag}
            for k in pg.QUANTITIES}


def _acc(q, status="A", cause=""):
    return {"groups": {"g": {"status": status, "quantities": q, "cause": cause}}}


class TestVerdicts:
    def test_ok(self):
        assert pg.verdicts(_res(_q(2.0)), _acc(_q(0.0)))["g"][0] == "ok"

    def test_known_gap_is_printed_with_its_cause(self):
        v, det = pg.verdicts(_res(_q(12.0, ["WIN"])), _acc(_q(10.0, ["WIN"]), "B", "MoveToContact"))["g"]
        assert v == "KNOWN" and det == ["MoveToContact"]

    def test_moved_and_direction(self):
        v, det = pg.verdicts(_res(_q(2.0)), _acc(_q(-4.0)))["g"]
        assert v == "MOVED" and "toward Java" in det[0]
        v, det = pg.verdicts(_res(_q(16.0, ["WIN"])), _acc(_q(10.0, ["WIN"]), "B", "c"))["g"]
        assert v == "MOVED" and "away from Java" in det[0]

    def test_branch_both_ways(self):
        v, det = pg.verdicts(_res(_q(4.0, ["WIN"])), _acc(_q(2.0)))["g"]
        assert v == "BRANCH" and det[0] == "branch A -> B"
        v, det = pg.verdicts(_res(_q(9.0)), _acc(_q(10.0, ["WIN"]), "B", "c"))["g"]
        assert v == "BRANCH" and det[0] == "branch B -> A"

    def test_new_unattributed_crash(self):
        assert pg.verdicts(_res(_q()), None)["g"][0] == "NEW"
        assert pg.verdicts(_res(_q(10.0, ["WIN"])), _acc(_q(10.0, ["WIN"]), "B", ""))["g"][0] == "UNATTRIBUTED"
        assert pg.verdicts(_res(_q(), errors=2), _acc(_q()))["g"][0] == "CRASH"

    def test_refused_steps_fail(self):
        """A move from inside stopped before a step Java compiles to
        MOVE_ILLEGAL (``refused_step``, a guard in the sim) fails the group,
        whatever its quantities; printed under REFUSED."""
        res = {"g": dict(_res(_q())["g"], refused_steps=3)}
        v, det = pg.verdicts(res, _acc(_q()))["g"]
        assert v == "REFUSED" and det[0].startswith("3 moves from inside stopped")
        text = pg.format_gate(res, pg.verdicts(res, _acc(_q())), _acc(_q()))
        assert "REFUSED (1):" in text
        assert pg.verdicts(_res(_q()), _acc(_q()))["g"][0] == "ok"

    def test_failing_set(self):
        assert set(pg.FAILING) == {"CRASH", "REFUSED", "NEW", "BRANCH", "MOVED", "UNATTRIBUTED"}


class TestRecord:
    def test_causes_given_or_carried_over_and_dropped_on_parity(self):
        res = {"a": _res(_q(10.0, ["WIN"]))["g"], "b": _res(_q(10.0, ["WIN"]))["g"], "c": _res(_q())["g"]}
        old = {"groups": {"b": {"status": "B", "cause": "old cause", "ref": "entry.md"},
                          "c": {"status": "B", "cause": "gone"}}}
        t = pg.record_accepted(res, old, {"a": {"cause": "new", "ref": "x.md"}}, "sha")
        g = t["groups"]
        assert (g["a"]["status"], g["a"]["cause"], g["a"]["ref"]) == ("B", "new", "x.md")
        assert (g["b"]["cause"], g["b"]["ref"]) == ("old cause", "entry.md")
        assert g["c"]["status"] == "A" and "cause" not in g["c"]
        assert t["recorded"]["reference_sha256"] == "sha"


# ---------------------------------------------------------------------------
# a miniature gate, end to end
# ---------------------------------------------------------------------------

class TestGateEndToEnd:
    def test_record_then_pass_then_moved(self, tmp_path, capsys):
        cell = _cell(max_rounds=4)
        _stored_set(tmp_path, "a", cell, 4)
        ref = pg.build_reference(_sources(tmp_path, [_set("a", cell, max_rounds=4)]), tmp_path)
        ref["cells"][pg.cell_id(cell)]["sim_games"] = 6
        rp, ap = tmp_path / "ref.json", tmp_path / "acc.json"
        rp.write_text(json.dumps(ref))
        base = ["gate", "--reference", str(rp), "--accepted", str(ap), "--workers", "2"]
        assert op.main(base) == 1                       # no table yet: NEW
        assert "NEW" in capsys.readouterr().out
        kept = tmp_path / "kept"
        assert op.main(base + ["--record", "--out", str(kept)]) == 0
        assert op.main(base) == 0                       # same seeds, same games
        assert "GATE: no group moved" in capsys.readouterr().out
        # a kept run re-read without playing, under the tree it was played on
        assert op.main(base + ["--sim-records", str(kept)]) == 0
        assert json.loads((kept / "tree.json").read_text())["commit"] in capsys.readouterr().out
        t = json.loads(ap.read_text())
        (g,) = t["groups"]
        t["groups"][g]["quantities"]["WIN"]["gap"] += 20
        t["groups"][g]["status"] = "A"
        for q in t["groups"][g]["quantities"].values():
            q["flagged"] = False
        ap.write_text(json.dumps(t))
        rc = op.main(base)
        out = capsys.readouterr().out
        assert rc == 1 and "MOVED" in out and "WIN gap" in out


# ---------------------------------------------------------------------------
# the checked-in files
# ---------------------------------------------------------------------------

class TestCheckedIn:
    def test_reference_is_complete(self):
        ref = json.loads(pg.REFERENCE.read_text())
        assert ref["cells"]
        for cid, c in ref["cells"].items():
            assert cid == pg.cell_id(c["cell"]) and c["group"] == pg.group_key(c["cell"])
            assert c["java"]["n"] == sum(c["java"]["outcome"].values()) > 0
            assert c["java"]["n"] == sum(b - a + 1 for a, b in c["java_seeds"])
            assert c["sim_games"] == pg.sim_games_for(c["java"]["n"])
            assert all(s["megamek"] in ref["megamek_ok"] for s in c["sources"])
            assert not set(pg.EXCLUDED_SCALARS) & set(c["java"]["scalars"])
            op.parse_policy(c["cell"]["policy"])

    def test_accepted_table_covers_the_reference_and_names_every_known_gap(self):
        ref = json.loads(pg.REFERENCE.read_text())
        acc = json.loads(pg.ACCEPTED.read_text())
        assert {c["group"] for c in ref["cells"].values()} == set(acc["groups"])
        assert acc["recorded"]["reference_sha256"] == pg._sha256(pg.REFERENCE)
        for g, e in acc["groups"].items():
            flagged = any(q["flagged"] for q in e["quantities"].values())
            assert e["status"] == ("B" if flagged else "A"), g
            if flagged:
                assert e["cause"].strip(), g
