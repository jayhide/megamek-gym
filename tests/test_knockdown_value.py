"""tools/analysis/knockdown_value.py: outcome sign, transition eligibility, stratified effect, roll odds, record-only hook."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "analysis"))

import knockdown_value as kv  # noqa: E402


def _row(r, hp_a=100, hp_b=100, prone_a=0, prone_b=0, shut_a=0, legs_a=0, pilot_a=0):
    return [r, hp_a, hp_b, 0, 0, prone_a, prone_b, shut_a, 0, 1, 1, 1, 4, 0, 0, 0, 0, legs_a, 0, pilot_a, 0, 3]


def _rec(trace, outcome="WIN", seed=0):
    return {"trace": trace, "outcome": outcome, "seed": seed,
            "sides": {"rl": {"hp_max": 100}, "opp": {"hp_max": 100}}}


def test_side_wl_flips_for_the_opponent():
    assert kv.side_wl("WIN", "rl") == 1 and kv.side_wl("WIN", "opp") == -1
    assert kv.side_wl("LOSS", "rl") == -1 and kv.side_wl("DRAW", "opp") == 0


def test_transitions_eligibility():
    tr = [_row(1), _row(2, hp_a=80, prone_a=1), _row(3, hp_a=80, prone_a=1), _row(4, hp_a=70),
          _row(5, hp_a=60, legs_a=1, prone_a=1), _row(6, hp_a=60, prone_a=1), _row(7, hp_a=0)]
    rows = [t for t in kv.transitions(_rec(tr), "c") if t["side"] == "rl"]
    # 1->2 fall (treated, 20 damage); 2->3 prone before: out; 3->4 prone before: out;
    # 4->5 leg lost: out; 5->6 prone before: out; 6->7 is the final row: out
    assert [(t["pre"]["r"], t["t"], t["dmg"]) for t in rows] == [(1, 1, 20)]
    assert rows[0]["y"] == 1
    opp = [t for t in kv.transitions(_rec(tr), "c") if t["side"] == "opp"]
    assert len(opp) == 5 and all(t["t"] == 0 and t["y"] == -1 for t in opp)


def test_shutdown_rows_are_left_out():
    tr = [_row(1), _row(2, shut_a=1, prone_a=1), _row(3), _row(4)]
    rows = [t for t in kv.transitions(_rec(tr), "c") if t["side"] == "rl"]
    assert [t["pre"]["r"] for t in rows] == []        # 1->2 shut after, 2->3 shut before; 3->4 final


def test_stratified_effect_weights_by_treated_and_drops_unmatched():
    rows = [{"k": "a", "t": 1, "y": -1}, {"k": "a", "t": 1, "y": -1}, {"k": "a", "t": 0, "y": 1},
            {"k": "b", "t": 1, "y": 1}, {"k": "b", "t": 0, "y": 0}, {"k": "b", "t": 0, "y": 1},
            {"k": "c", "t": 1, "y": 1}]
    d, n, tot = kv.stratified_effect(rows, lambda r: r["k"])
    # a: 2 x (-1 - 1) = -4; b: 1 x (1 - 0.5) = 0.5; c unmatched
    assert (n, tot) == (3, 4) and d == pytest.approx(-3.5 / 3)
    assert kv.raw_effect(rows) == pytest.approx(0.0 - 2 / 3)


def test_roll_odds():
    assert kv.p_pass(7) == pytest.approx(21 / 36)
    assert kv.p_pass(2) == 1.0 and kv.p_pass(13) == 0.0
    assert kv.p_fall(7, 2) == pytest.approx(1 - (21 / 36) ** 2)


def test_trigger_class():
    assert kv.trigger_class(["kicked"], "phase") == "kicked"
    assert kv.trigger_class(["hip actuator hit", "kicked"], "phase") == "kicked"
    assert kv.trigger_class(["missed kick"], "phase") == "missed_kick"
    assert kv.trigger_class(["23 damage"], "phase") == "damage20"
    assert kv.trigger_class(["gyro hit"], "phase") == "crit"
    assert kv.trigger_class(["reactor shutdown"], "phase") == "other"
    assert kv.trigger_class(["_resolve_movement_psrs"], "move") == "move"


def test_dice_rows_skip_automatic_falls():
    rec = _rec([_row(1), _row(2, hp_a=90, hp_b=95), _row(3, hp_a=80, hp_b=95)], outcome="LOSS")
    rec["psr"] = [{"r": 1, "side": "rl", "kind": "phase", "trig": ["kicked"], "target": 7, "n": 1,
                   "auto": False, "fell": True, "dhp": 4, "dpilot": 1},
                  {"r": 2, "side": "opp", "kind": "phase", "trig": ["leg destroyed"], "target": 99, "n": 1,
                   "auto": True, "fell": True, "dhp": 5, "dpilot": 0}]
    rows = kv.dice_rows(rec, "c")
    assert len(rows) == 1
    r = rows[0]
    assert (r["t"], r["y"], r["cls"], r["fall_dmg"], r["fall_pilot"]) == (1, -1, "kicked", 4, 1)
    assert r["p"] == pytest.approx(round(15 / 36, 4))
    # damage from the roll's round to three rounds on, capped at the final row: 20 own, 5 enemy
    assert (r["own3"], r["en3"]) == pytest.approx((0.20, 0.05))


def test_hook_is_record_only():
    """The same seed plays the same game with and without the roll hook; falls the hook sees on the RL
    side include every prone transition of the trace."""
    import outcome_parity as op
    ref = json.loads(kv.REF.read_text())
    cid = "princess__preta_v_preta__woodland__rl8-1_opp8-16"
    cell = ref["cells"][cid]["cell"]
    plain = [op.play_sim_game(cell, s) for s in range(3)]
    try:
        hooked = kv._worker((cid, cell, list(range(3))))
    finally:
        kv.uninstall_hook()
    for a, b in zip(plain, hooked):
        assert a["trace"] == b["trace"] and a["outcome"] == b["outcome"]
        tr = b["trace"]
        seen = sum(1 for k in range(1, len(tr)) if tr[k][5] and not tr[k - 1][5])
        assert sum(1 for e in b["psr"] if e["side"] == "rl" and e["fell"]) >= seen
