"""tools/validation/outcome_parity.py: the scripted policy, the ending taxonomy,
the sim runner and its switches, the comparison and its flags, the CLI (sim
side), and one live Java game per arm (integration)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))
import outcome_parity as op  # noqa: E402

CELL = dict(arm="princess", rl_unit="Trebuchet TBT-5S", opp_unit="Trebuchet TBT-5S",
            board=op.DEFAULT_BOARD, rl_start=[8, 1], opp_start=[8, 16], max_rounds=40)


def _moves(specs):
    return [dict(dest_x=x, dest_y=y, facing=f, mp_used=mp, **extra) for x, y, f, mp, extra in specs]


class TestPolicy:
    def test_holds_range_and_faces_enemy(self):
        me, enemy = dict(x=5, y=1, facing=3, prone=False), dict(x=5, y=10)
        moves = _moves([(5, 1, 3, 0, {}), (5, 3, 3, 2, {}), (5, 6, 0, 5, {}), (5, 6, 3, 5, {}),
                        (5, 6, 3, 5, {"jumping": True}), (5, 9, 3, 8, {})])
        st = op.PolicyState(0, standoff=4, epsilon=0.0)
        assert op.policy_move(me, enemy, moves, st) == 3       # range 4, facing south, on foot
        st = op.PolicyState(0, standoff=1, epsilon=0.0)
        assert op.policy_move(me, enemy, moves, st) == 5

    def test_same_move_whatever_the_enumeration_order(self):
        me, enemy = dict(x=5, y=1, facing=3, prone=False), dict(x=9, y=9)
        base = _moves([(x, y, f, x + y + f, {}) for x in range(3, 8) for y in range(1, 6)
                       for f in range(6)])
        shuffled = list(reversed(base)) + [dict(base[7], is_jump=True, mp_used=9)]
        for seed in range(20):
            a = op.policy_move(me, enemy, base, op.PolicyState(seed))
            b = op.policy_move(me, enemy, shuffled, op.PolicyState(seed))
            pick = lambda mv, i: (mv[i]["dest_x"], mv[i]["dest_y"], mv[i]["facing"], mv[i]["mp_used"])
            assert pick(base, a) == pick(shuffled, b)

    def test_epsilon_goes_to_a_random_reachable_hex(self):
        me, enemy = dict(x=5, y=1, facing=3, prone=False), dict(x=5, y=10)
        moves = _moves([(5, y, 3, y, {}) for y in range(1, 9)])
        st = op.PolicyState(3, standoff=1, epsilon=1.0)
        picks = {op.policy_move(me, enemy, moves, st) for _ in range(60)}
        assert len(picks) > 4

    def test_prone_unit_spends_mp_and_prefers_standing(self):
        me, enemy = dict(x=5, y=1, facing=3, prone=True), dict(x=5, y=2)
        moves = _moves([(5, 1, 3, 0, {"prone": True}), (5, 1, 3, 1, {"prone": True}),
                        (5, 1, 3, 2, {"prone": False})])
        assert op.policy_move(me, enemy, moves, op.PolicyState(0, standoff=1, epsilon=0.0)) == 2
        sim_like = _moves([(5, 1, 3, 0, {}), (5, 1, 3, 2, {})])
        assert op.policy_move(me, enemy, sim_like, op.PolicyState(0, standoff=1, epsilon=0.0)) == 1


def _fortress_move(hx, hy, me, enemy, legal_moves, st):
    """The scratch wrapper's policy (runs/outcome_parity/parking-e79768e/
    fortress_parity.py, which made the Java parking records), copied verbatim."""
    if not legal_moves:
        return 0
    cand = list(range(len(legal_moves)))
    if me.get("prone"):
        up = [i for i in cand if legal_moves[i].get("mp_used", 0) > 0
              and not legal_moves[i].get("prone", False)]
        if not up:
            up = [i for i in cand if legal_moves[i].get("mp_used", 0) > 0]
        if up:
            cand = up
    if enemy is None:
        return cand[0]
    ex, ey = enemy["x"], enemy["y"]
    st.rng.random(); st.rng.random()
    hexes = sorted({(legal_moves[i]["dest_x"], legal_moves[i]["dest_y"]) for i in cand})
    target = min(hexes, key=lambda h: (op.hex_distance(h[0], h[1], hx, hy),
                                       op.hex_distance(h[0], h[1], ex, ey), h))

    def key(i):
        m = legal_moves[i]
        want = (op._hex_direction(m["dest_x"], m["dest_y"], ex, ey)
                if (m["dest_x"], m["dest_y"]) != (ex, ey) else m["facing"])
        err = min((m["facing"] - want) % 6, (want - m["facing"]) % 6)
        return (err, op._is_jump(m), m.get("mp_used", 0), m["facing"])

    at = [i for i in cand if (legal_moves[i]["dest_x"], legal_moves[i]["dest_y"]) == target]
    return min(at, key=key)


class TestParkPolicy:
    def test_parse(self):
        assert op.parse_policy(None) is None and op.parse_policy("engage") is None
        assert op.parse_policy("park:3,13") == (3, 13)
        for bad in ("park:3", "park:a,b", "hold"):
            with pytest.raises(ValueError):
                op.parse_policy(bad)
        assert op.cell_key(dict(CELL, policy="park:3,13")).endswith("__woodland__park3-13")
        assert op.cell_key(dict(CELL, policy="engage")) == op.cell_key(CELL)

    def test_same_moves_as_the_wrapper_that_made_the_java_records(self):
        import random
        rng = random.Random(5)
        for trial in range(200):
            moves = _moves([(rng.randrange(16), rng.randrange(17), rng.randrange(6), rng.randrange(9),
                             {"jumping": rng.random() < 0.2, "prone": rng.random() < 0.1})
                            for _ in range(rng.randrange(1, 40))])
            me = dict(x=5, y=5, facing=0, prone=rng.random() < 0.2)
            enemy = dict(x=rng.randrange(16), y=rng.randrange(17))
            hx, hy = rng.randrange(16), rng.randrange(17)
            a, b = op.PolicyState(trial, park=(hx, hy)), op.PolicyState(trial)
            assert op.policy_move(me, enemy, moves, a) == _fortress_move(hx, hy, me, enemy, moves, b)
            assert a.rng.random() == b.rng.random()     # same draws consumed

    def test_goes_to_the_hex_and_stands(self):
        me, enemy = dict(x=5, y=1, facing=3, prone=False), dict(x=5, y=10)
        moves = _moves([(5, 1, 3, 0, {}), (3, 3, 2, 3, {}), (3, 3, 3, 3, {}), (5, 9, 3, 8, {})])
        st = op.PolicyState(0, epsilon=1.0, park=(3, 3))      # epsilon is not used
        assert all(op.policy_move(me, enemy, moves, st) == 2 for _ in range(20))

    def test_only_the_rl_side_parks(self):
        st = op.rl_policy_state(dict(CELL, policy="park:6,5"), 7)
        assert st.park == (6, 5) and st.standoff == op.PolicyState(15).standoff
        assert op.rl_policy_state(CELL, 7).park is None

    def test_run_cli_takes_the_policy(self, tmp_path):
        out = tmp_path / "op"
        assert op.main(["run", "--out", str(out), "--backends", "sim", "--arms", "princess",
                        "--units", "Jenner", "--policy", "park:6,5", "--max-rounds", "4",
                        "--sim-games", "3", "--sim-workers", "1"]) == 0
        recs = op.load_jsonl(out / "princess__jenner_v_jenner__woodland__park6-5__sim__legs-play-on.jsonl")
        assert len(recs) == 3 and not any("error" in r for r in recs)
        with pytest.raises(SystemExit):
            op.main(["run", "--out", str(out), "--backends", "sim", "--policy", "park:x"])


def _unit(**over):
    armor = [dict(location=loc, armor=5, armor_max=5, internal=5, internal_max=5)
             for loc in ("HD", "CT", "RT", "LT", "RA", "LA", "RL", "LL")]
    for loc, val in over.pop("internal", {}).items():
        next(a for a in armor if a["location"] == loc)["internal"] = val
    u = dict(x=1, y=1, facing=0, heat=0, prone=False, destroyed=False, armor=armor,
             weapons=[], ammo=[], crit_state={})
    u.update(over)
    return u


class TestEndCause:
    def test_java_classes(self):
        n = op.norm_java
        assert op.end_cause(n(_unit()), "java") == "alive"
        assert op.end_cause(n(_unit(retreated=True, removal_condition=0x100)), "java") == "retreat"
        assert op.end_cause(n(_unit(destroyed=True, internal={"CT": -2}, removal_condition=0x200,
                                    crew_ejected=True)), "java") == "ct"
        assert op.end_cause(n(_unit(destroyed=True, ejected=True, removal_condition=0x210)),
                            "java") == "ammo"
        assert op.end_cause(n(_unit(destroyed=True, removal_condition=0x400, crew_ejected=True,
                                    internal={"CT": -2})), "java") == "ammo"
        assert op.end_cause(n(_unit(destroyed=True, crew_dead=True, removal_condition=0x200)),
                            "java") == "pilot"
        assert op.end_cause(n(_unit(destroyed=True, crew_dead=True, removal_condition=0x200,
                                    crit_state={"cockpit_hits": 1})), "java") == "cockpit"
        assert op.end_cause(n(_unit(destroyed=True, internal={"HD": 0}, crew_dead=True)), "java") == "head"
        # the bridge's final-unit flag: a cockpit kill whose slot is only "hit"
        assert op.end_cause(n(_unit(destroyed=True, crew_dead=True, removal_condition=0x200,
                                    cockpit_hit=True)), "java") == "cockpit"
        assert op.end_cause(n(_unit(destroyed=True, crew_dead=True, removal_condition=0x200,
                                    cockpit_hit=False)), "java") == "pilot"
        assert op.end_cause(n(_unit(destroyed=True, crit_state={"engine_hits": 3},
                                    removal_condition=0x200)), "java") == "engine"
        # Java plays on without legs
        assert op.end_cause(n(_unit(prone=True, internal={"RL": -3, "LL": -3})), "java") == "alive"

    def test_negative_sentinels_do_not_count_as_hit_points(self):
        n = op.norm_java(_unit(internal={"RA": -3}))
        assert n["hp"] == 8 * 10 - 5

    def test_sim_plays_on_without_legs(self):
        """Since the 2026-11-25 leg-rule removal the sim has no leg ending."""
        n = op.norm_java(_unit(prone=True, internal={"RL": 0}))
        assert op.end_cause(n, "sim") == "alive"
        n = op.norm_java(_unit(prone=True, internal={"RL": 0, "LL": 0}))
        assert op.end_cause(n, "sim") == "alive"

    def test_outcome(self):
        assert op.outcome_from("alive", "ct") == "WIN"
        assert op.outcome_from("engine", "alive") == "LOSS"
        assert op.outcome_from("ct", "ct") == "DRAW"
        assert op.outcome_from("alive", "alive") == "DRAW"


class TestSim:
    def test_reproducible_and_consistent_with_the_game(self):
        a = op.play_sim_game(CELL, 5)
        b = op.play_sim_game(CELL, 5)
        assert a == b
        # the tool's outcome (from final unit states) is the sim's own
        for seed in range(12):
            r = op.play_sim_game(CELL, seed)
            assert r["outcome"] == r["reported_outcome"], r
            assert r["sides"]["rl"]["dmg_taken"] >= 0 and r["rounds"] >= 1

    def test_dual_arm_has_no_kicks_and_uses_the_policy(self, monkeypatch):
        from megamek_gym.sim import game_combat
        calls = []
        monkeypatch.setattr(game_combat, "resolve_declared_attack",
                            lambda *a, **k: calls.append(1))
        from megamek_gym.sim import game_movement
        monkeypatch.setattr(game_movement, "select_move",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("Princess moved")))
        r = op.play_sim_game(dict(CELL, arm="dual"), 3)
        assert not calls and r["standoff_opp"] in op.STANDOFFS

    def test_a_legged_unit_plays_on(self):
        """A unit that loses a leg stays in the game (no leg ending since
        2026-11-25): some game goes on for rounds after a leg is lost. Seeds
        60-119 since 2026-11-26 (Princess's own candidate paths changed the
        games: in seeds 0-59 the eleven leg losses now all fall in a game's
        last round; 63, 70, 71, 87, 94, 107 and 114 play on). In all of them
        the legged unit is the scripted RL side: ``test_a_legged_princess_plays_on``
        has her."""
        recs = [op.play_sim_game(CELL, s) for s in range(60, 120)]
        assert not any({"leg_prone", "both_legs"} & set(r["end"].values()) for r in recs)
        legged = [(r, side) for r in recs for side in ("rl", "opp")
                  if r["sides"][side]["leg_round"] is not None]
        assert any(r["rounds"] > r["sides"][side]["leg_round"] for r, side in legged)

    def test_a_legged_princess_plays_on(self):
        """Princess on one leg ranks her own candidate paths (a get-up step of
        1 MP, turns lying down) and plays on: the first game from seed 120 in
        which her unit loses a leg before the last round (seed 278, round 6
        of 8, until the roll for running with a damaged hip or gyro,
        2026-11-30: seeded games in which such a unit runs change; now seed
        120 itself, round 7 of 9; seed 257, round 7 of 9, since her closing
        incentive, T-214, 2026-12-16; seed 281, round 19 of 41, since the
        2026-12-16 upstream-port integration; seed 240, round 13 of 17,
        since T-880: Java's deployment facings and initiative roll, other
        dice). Re-pinned with her unmoved-enemy estimate
        (2026-11-28, branch
        princess-unmoved: her moves change, so the seeded games do; seed 291,
        round 3 of 7, from the merge of her herding anchor, 2026-11-27; seed
        214, round 23 of 27, after the pilot-damage merge; seed 120 on the
        herding branch alone; seed 131 before both)."""
        r = op.play_sim_game(CELL, 240)
        assert r["sides"]["opp"]["leg_round"] == 13 and r["rounds"] == 17
        assert not {"leg_prone", "both_legs"} & set(r["end"].values())

    def test_mirror_is_role_symmetric(self):
        """One policy on both sides of a mirror: neither role is favoured (the
        sim resolved the RL unit's volley first until 2026-11-25, worth 54.0 /
        40.5 to the RL role in this arm)."""
        recs = [op.play_sim_game(dict(CELL, arm="dual"), s) for s in range(300)]
        win = sum(r["outcome"] == "WIN" for r in recs)
        loss = sum(r["outcome"] == "LOSS" for r in recs)
        # 300 games: a 13-point role advantage is 3+ standard errors of the difference
        assert abs(win - loss) <= 3 * (win + loss) ** 0.5, (win, loss)

    def test_dual_arm_rows_are_the_round_start_state(self, monkeypatch):
        """Java's dual arm snapshots a round at its first observation, the
        first mover's turn, before anyone moves (``JavaLane.play``): a
        trace row of the dual arm is the state the round's movement phase
        starts in (the previous round's post-heat snapshot), for both sides.
        Until 2026-12-17 the sim's row was taken at the RL unit's turn, after
        the opponent's own move in rounds it moved first: an opponent that
        fell and then got up first thing next round was never seen prone,
        the dual arm's "opponent falls less than Java" (summed z -12.5 over
        the 27 dual cells, -0.8 on the round-start state;
        docs/experiments/2026-12-17-dual-opponent-falls.md)."""
        from megamek_gym.sim import game as G
        games = []
        orig_init = G.Game.__init__

        def spy(self, *a, **k):
            orig_init(self, *a, **k)
            games.append(self)
        monkeypatch.setattr(G.Game, "__init__", spy)
        cell = dict(CELL, arm="dual", rl_unit="Jenner JR7-D", opp_unit="Jenner JR7-D",
                    board="Map Set 6/16x17 City (Downtown)")
        compared = opp_changed = 0
        for seed in range(12):
            rec = op.play_sim_game(cell, seed)
            g = games[-1]
            start = {}
            for e in g.round_log:
                start[e["round"] + 1] = e["phase_snapshots"].get("post_heat")
            for row in rec["trace"][:-1]:
                prev = start.get(row[0])     # none for round 1: nobody has moved
                if prev is None:
                    continue
                rl, opp = (op._norm_from_dict(u) for u in prev[:2])
                got = (row[1], row[2], row[5], row[6], row[9], row[10], row[11], row[12])
                want = (rl["hp"], opp["hp"], int(rl["prone"]), int(opp["prone"]),
                        rl["x"], rl["y"], opp["x"], opp["y"])
                assert got == want, (seed, row[0], got, want)
                compared += 1
            # the opponent moved first in some round of these games and
            # changed hex: the RL unit's turn would have shown it elsewhere
            opp_changed += sum(1 for e in g.round_log if not e["rl_moves_first"])
        assert compared > 100 and opp_changed > 20
        # the Princess arm keeps Java's Princess-arm snapshot: the RL unit's turn
        # (only the RL client is asked there)

    def test_the_observation_is_never_stale(self):
        """In rounds the RL unit moves second the enemy is where the
        observation showed it (the sim asks after the opponent's move, as
        Java; until 2026-11-25 it asked before, and the enemy had left the
        observed hex in 78-89 % of those rounds)."""
        recs = [op.play_sim_game(CELL, s) for s in range(20)]
        stale = sum(r["stale_obs"][0] for r in recs)
        total = sum(r["stale_obs"][1] for r in recs)
        assert total > 20 and stale == 0


def _rec(outcome, rl="alive", opp="alive", rounds=8, truncated=False, crew_end_exact=True, **side):
    base = dict(dmg_taken=50, dmg_pre_final=40, hp_max=200, falls=0, prone_rounds=0, shutdown_rounds=0, heat_mean=2.0,
                heat_max=5, hot_rounds=0, first_dmg_round=2, leg_round=None, crippled_round=None,
                engine_hits=0, gyro_hits=0, sensor_hits=0, pilot_hits=0, legs_gone=0,
                weapons_destroyed=0, ammo_used=5, final_heat=0)
    return dict(outcome=outcome, rounds=rounds, truncated=truncated, end=dict(rl=rl, opp=opp),
                sides=dict(rl=dict(base, **side), opp=dict(base)), fire_range_mean=4.0, n_snapshots=rounds,
                stale_obs=[0, 0], crew_end_exact=crew_end_exact)


class TestCompare:
    def test_identical_samples_raise_no_flag(self):
        recs = [_rec("WIN", opp="ct")] * 50 + [_rec("LOSS", rl="ct")] * 50
        s = op.summarize_cell(recs * 5, recs)
        assert s["flags"] == []
        assert s["outcome"]["WIN"]["gap"] == 0

    def test_one_sided_ending_class_is_flagged_and_sized(self):
        sim = [_rec("WIN", opp="ct")] * 500 + [_rec("LOSS", rl="cockpit")] * 500
        java = [_rec("WIN", opp="ct")] * 100 + [_rec("LOSS", rl="ct")] * 80 + [_rec("WIN", opp="retreat")] * 20
        s = op.summarize_cell(sim, java)
        assert s["endings"]["LOSS:cockpit"]["gap"] == pytest.approx(50.0)
        assert s["endings"]["WIN:retreat"]["java"] == pytest.approx(10.0)
        assert any("cockpit" in f for f in s["flags"])
        assert s["java_only"]["retreat_endings"] == pytest.approx(10.0)
        assert s["java_no_retreat"]["n"] == 180

    def test_crew_endings_merge_against_records_without_the_cockpit_flag(self):
        """Java records collected before the bridge's ``cockpit_hit`` read a
        cockpit kill as ``pilot``: against them the two compare as one class."""
        sim = [_rec("LOSS", rl="cockpit")] * 50 + [_rec("LOSS", rl="pilot")] * 50
        old = [_rec("LOSS", rl="pilot", crew_end_exact=False)] * 100
        s = op.summarize_cell(sim, old)
        assert s["crew_endings_merged"] and s["flags"] == []
        assert s["endings"]["LOSS:pilot_or_cockpit"]["gap"] == 0
        new = [_rec("LOSS", rl="pilot")] * 100
        s = op.summarize_cell(sim, new)
        assert not s["crew_endings_merged"]
        assert s["endings"]["LOSS:cockpit"]["java"] == 0

    def test_scalar_shift_is_flagged(self):
        sim = [_rec("WIN", opp="ct", heat_mean=9.0)] * 300
        java = [_rec("WIN", opp="ct", heat_mean=h) for h in (2.0, 3.0) * 60]
        s = op.summarize_cell(sim, java)
        assert any(f.startswith("rl heat mean") for f in s["flags"])


class TestCli:
    def test_run_sim_then_report(self, tmp_path, capsys):
        out = tmp_path / "op"
        assert op.main(["run", "--out", str(out), "--backends", "sim", "--arms", "princess",
                        "--units", "Locust", "--sim-games", "30", "--sim-workers", "2"]) == 0
        simfile = out / "princess__locust_v_locust__woodland__sim__legs-play-on.jsonl"
        recs = op.load_jsonl(simfile)
        assert len(recs) == 30 and not any("error" in r for r in recs)
        # a stand-in Java file (the sim's own games) compares clean
        op.write_jsonl(out / "princess__locust_v_locust__woodland__java.jsonl", recs)
        assert op.main(["report", str(out), "--strict", "--json", str(out / "r.json")]) == 0
        text = capsys.readouterr().out
        assert "total flags: 0" in text
        assert json.loads((out / "r.json").read_text())


@pytest.mark.integration
@pytest.mark.parametrize("arm", ["princess", "dual"])
def test_java_lane_plays_and_resets(megamek_dir, base_port, arm):
    """Two games on one JVM (the second through the persistent reset)."""
    cell = dict(CELL, arm=arm, max_rounds=6)
    lane = op.JavaLane(cell, str(megamek_dir), base_port + (40 if arm == "dual" else 41))
    try:
        recs = [lane.play(s) for s in range(2)]
    finally:
        lane.close()
    for r in recs:
        assert r["backend"] == "java" and r["outcome"] in ("WIN", "LOSS", "DRAW")
        assert 1 <= r["rounds"] <= 7
        assert r["sides"]["rl"]["hp_max"] == r["sides"]["opp"]["hp_max"] == 203
        if arm == "princess":
            assert r["outcome"] == r["reported_outcome"] or r["truncated"]


class TestAmmoEndingInstrument:
    """An ammo explosion counts as the ending only while the unit is still in
    the game (Java removes a unit on its first destruction)."""

    def _hbk(self):
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        return Unit(UNIT_TEMPLATES["Hunchback HBK-4G"], entity_id=1, owner=1)

    def test_explosion_on_a_live_unit_is_the_ending(self):
        from megamek_gym.sim import firing
        from megamek_gym.sim.unit import Location
        with op.instrumented_sim():
            u = self._hbk()
            firing._apply_critical_choice(u, Location.LT, "ammo", 0)
        assert u.destroyed and u.op_ammo_exploded
        assert op.end_cause(op.norm_sim(u), "sim") == "ammo"

    def test_explosion_after_the_unit_was_destroyed_is_not(self):
        from megamek_gym.sim import firing
        from megamek_gym.sim.unit import Location
        with op.instrumented_sim():
            u = self._hbk()
            u.engine_hits = 3                       # destroyed earlier in the roll
            u.destroyed = True
            # one round (20): the left torso and 8 of the center torso's 16, so
            # the final state still reads the engine (a full bin's transfer
            # destroys the center torso as well, and reads "ct"); the other bin
            # dry, so that the explosion's own critical rolls (module dice)
            # cannot set it off
            u.ammo_remaining[0] = 1
            u.ammo_remaining[1] = 0
            firing._apply_critical_choice(u, Location.LT, "ammo", 0)
        assert not getattr(u, "op_ammo_exploded", False)
        assert op.end_cause(op.norm_sim(u), "sim") == "engine"

    def test_full_bin_after_the_engine_reads_the_center_torso(self):
        """The case the one-round test avoids: a full AC/20 bin (100) on a unit
        the engine destroyed earlier in the roll goes through the left torso
        into the center torso and destroys it, so the final state reads "ct"
        (``end_cause`` checks the center torso before the engine), still not
        "ammo". Exact dice: the ejection roll (2: none), the left torso's and
        the center torso's critical rolls (2, 2); the other bin dry."""
        from megamek_gym.sim import firing
        from megamek_gym.sim.replay_rng import ReplayRng
        from megamek_gym.sim.unit import Location
        rng = ReplayRng([1] * 6)
        with op.instrumented_sim():
            u = self._hbk()
            u.engine_hits = 3
            u.destroyed = True
            assert u.ammo_remaining[0] == 5         # full: 5 x 20
            u.ammo_remaining[1] = 0
            firing._apply_critical_choice(u, Location.LT, "ammo", 0, rng, None)
        assert rng.remaining == 0
        assert not getattr(u, "op_ammo_exploded", False)
        assert u.loc_destroyed[Location.CT] and u.loc_destroyed[Location.LT]
        assert u.armor[Location.CT] == [0, 0, 0]    # armor skipped, structure gone
        assert op.end_cause(op.norm_sim(u), "sim") == "ct"


def test_instrument_is_removed_after_the_game():
    """The ammo-ending wrapper is on the sim's crit application only while a
    game plays (left installed it hid later patches of it and wrapped every
    later game in the process: physical_split.play_sim installed it per game)."""
    from megamek_gym.sim import firing, heat
    before = (firing._apply_critical_choice, heat._apply_critical_choice)
    op.play_sim_game(CELL, 5)
    assert (firing._apply_critical_choice, heat._apply_critical_choice) == before
    with op.instrumented_sim():
        inside = firing._apply_critical_choice
        assert inside is not before[0] and heat._apply_critical_choice is inside
        with op.instrumented_sim():     # re-entrant: no second wrapper
            assert firing._apply_critical_choice is inside
        assert firing._apply_critical_choice is inside
    assert (firing._apply_critical_choice, heat._apply_critical_choice) == before


def test_dual_opponent_never_spots(monkeypatch):
    """Java's dual arm is two RLBotClients firing through PrincessFireProxy
    (PrincessFireProxy.java:112-128 returns the plan's action vector, no spot
    action); only Princess spots instead of a trivial shot (Princess.java:2050-2058).
    So neither side of the sim's dual arm may spot
    (docs/experiments/2026-12-17-dual-rl-path-term.md)."""
    from megamek_gym.sim.game import Game
    orig = Game._resolve_firing
    orig_reset = Game.reset
    spotted = []

    def wrapped(self):
        res = orig(self)
        spotted.extend(getattr(self, "_spotters", ()))
        return res

    def reset_aiming(self, *args, **kwargs):
        # the dual arm also sets opponent_aims False: put it back, so that
        # only the opponent's controller (opponent_move_source) can keep a
        # spot out, not the aiming flag
        self.opponent_aims = True
        return orig_reset(self, *args, **kwargs)
    monkeypatch.setattr(Game, "_resolve_firing", wrapped)
    monkeypatch.setattr(Game, "reset", reset_aiming)
    cell = {"arm": "dual", "rl_unit": "UrbanMech UM-R60", "opp_unit": "UrbanMech UM-R60",
            "board": "Map Set 6/16x17 Woodland", "rl_start": [8, 1], "opp_start": [8, 16],
            "max_rounds": 40, "epsilon": 0.2, "standoff": None, "policy": "engage"}
    for seed in (100000, 100001, 100002):
        op.play_sim_game(cell, seed)
    assert spotted == []


@pytest.mark.parametrize("source, attacks", [("princess", True), ("legal", False)])
def test_scripted_opponent_declares_no_physical_attack(source, attacks):
    """Java's dual-bot opponent is an RLBotClient, whose physical turn is empty
    (RLBotClient.calculatePhysicalTurn); only Princess kicks and punches. A
    scripted opponent (``opponent_move_source = "legal"``) declares none
    (docs/experiments/2026-12-17-dual-rl-path-term.md)."""
    from megamek_gym.sim.game import Game
    g = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names="Hunchback HBK-4G",
             rl_start=(8, 8), opp_starts=((8, 9),), max_rounds=40,
             board=op._sim_board("Map Set 6/16x17 BattleForce 2"))
    g.opponent_move_source = source
    g.reset(seed=1)
    rl, opp = g.rl_unit, g.opp_unit
    rl.x, rl.y, opp.x, opp.y, opp.facing = 8, 8, 8, 9, 0      # opp faces the RL unit, adjacent
    g._rl_firing_this_round = {}
    results = g._resolve_physical([{}])
    assert bool(results) is attacks
