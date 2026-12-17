"""The sim's terminal step is paid by the same reward rule as every other step.

Until 2026-12-08 ``Game._build_terminal_observation`` carried no
``firing_report`` and a hard-coded ``has_los_current: False``, so under
``reward_mode: expected`` the step that closed the game (a kill in the firing,
physical or heat phase, the round cap) paid no ``ExpectedDamageReward`` and,
with ``cover_requires_los``, no ``CoverReward``. The terminal observation now
carries the firing report of the step's own firing phase (none when a unit
was destroyed before the firing phase, and the report of an earlier round never leaks into it) and
the line of sight the game ended with in ``round_end`` (read by
``MegaMekSimEnv._reward_view`` only: the observation's own ``has_los_current``
stays False, so the observation vector is unchanged).

- constructed endings: a kill in the firing phase, a kill during movement, a
  step after the end, the round cap with line of sight;
- seeded games: every step's ``ExpectedDamageReward`` and ``CoverReward``
  against an independent recomputation from the round log (the step's round,
  its post-heat snapshot, the firing report recorded as the game built it, the
  units' templates and the LOS table), the terminal step included; a
  seeded-error control (the pre-fix terminal observation) that the check
  catches on exactly the terminal steps with something to pay;
- the terminal observation's added fields (``firing_report``, ``round_end``)
  never reach the observation vector or the masks: lockstep against the same
  observation with the two fields removed, and the terminal flat observation
  equal to the one of the observation with every line-of-sight field at its
  terminal placeholder (False). That the games themselves are master's is the
  game-hash gate's (``tools/validation/game_hash.py check``: game digests
  IDENTICAL, reward digests differ), not this file's;
- an opponent destroyed in its opening move (a fall): the RL unit is still
  asked (T-012), and the step that closed the previous round is paid for the
  line of sight that round ended with, cover included;
- games ending in the physical phase (a right-arm punch's kill, the punch's
  second roll) or the heat phase (ammunition explosions with engine heat
  added in the heat phase) under the melee-parity rules, ``rl_physical:
  princess``: every step paid by the rule;
- Princess's expected melee on a terminal step whose game ended before the
  physical phase (today: charged; an open user decision, pinned by name).
"""
from __future__ import annotations

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import cover_value, hit_probability
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game

TBT = "Trebuchet TBT-5S"
PRETA = "Preta C-PRT-O Invictus"
HBK = "Hunchback HBK-4G"
WOODLAND = "Map Set 6/16x17 Woodland"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
LOS_KEYS = ("has_los_current", "has_los_current_per_enemy")


def _cfg(unit=TBT, board=WOODLAND, rounds=40, **kw):
    return MegaMekConfig(backend="sim", rl_unit=unit, opponent_unit=[unit], board=board,
                         reward_mode="expected", cover_requires_los=True,
                         randomize_start=True, max_game_rounds=rounds, **kw)


def _pre_fix(game: Game) -> None:
    """Seeded error: the terminal observation as it was before the fix."""
    orig = game._build_terminal_observation

    def build():
        obs = orig()
        obs.pop("firing_report", None)
        obs.pop("round_end", None)
        return obs
    game._build_terminal_observation = build


def _record_reports(game: Game) -> dict:
    """Record-only: the firing report the game builds, by round."""
    reports: dict[int, dict] = {}
    orig = game._build_firing_report

    def build():
        rep = orig()
        reports[game.round] = rep
        return rep
    game._build_firing_report = build
    return reports


def _expected(report: dict, game: Game) -> float:
    """ExpectedDamageReward's raw value recomputed from the report and the units'
    templates (damage by weapon index; cluster racks at full size, as the
    observation's ``damage``)."""
    units = {u.entity_id: u for u in (game.rl_unit, *game.opp_units)}

    def side(weapons, entity):
        tmpl = units[entity["entity_id"]].template.weapons
        total = 0.0
        for fw in weapons:
            if not fw.get("can_fire") or fw.get("impossible"):
                continue
            w = tmpl[fw["weapon_index"]]
            dmg = w.damage * w.cluster_size if w.is_cluster else w.damage
            total += hit_probability(fw["to_hit_value"]) * dmg
        return total
    rl = side(report["rl_weapons"], report["rl_entity"])
    opp = sum(side(ws, e) for ws, e in zip(report["opp_weapons"], report["opp_entities"]))
    opp += sum(report.get("opp_melee_expected") or [])
    return (rl - opp) / 20.0


def _cover(entry: dict, game: Game) -> float:
    """CoverReward (weighted, requires_los) at the end of the step's round: the
    post-heat snapshot, LOS from the LOS table to a live enemy. A round that
    ended in its movement phase ended the game with the RL unit or every enemy
    destroyed: nothing to pay."""
    snap = entry["phase_snapshots"].get("post_heat")
    if snap is None:
        return 0.0
    rl, opps = snap[0], snap[1:]
    if rl["destroyed"]:
        return 0.0
    los = any(game.los_table.has_los(rl["x"], rl["y"], o["x"], o["y"])
              for o in opps if not o["destroyed"])
    return 0.05 * cover_value(game.board_hexes, rl["x"], rl["y"]) if los else 0.0


def _random_action(env, rng):
    m = env.action_masks()
    h = int(rng.choice(np.flatnonzero(m["dest_mask"])))
    f = int(rng.choice(np.flatnonzero(m["facing_mask"][h])))
    return np.array([h, f])


def _play_checked(env, seed, error=False):
    """One seeded random game; per step (terminal?, paid, recomputed) for the
    expected-damage and cover components."""
    game = env._game
    env.reset(seed=seed)
    reports = _record_reports(game)
    if error:
        _pre_fix(game)
    rng = np.random.default_rng(seed)
    rows = []
    done = False
    try:
        while not done:
            played = game.round
            _, _, term, trunc, _ = env.step(_random_action(env, rng))
            done = term or trunc
            paid = {n: w for n, _, w in env._reward_fn.last_details}
            entry = next(e for e in game.round_log if e["round"] == played)
            # a firing phase with both sides alive when it began (a unit
            # destroyed in the movement phase leaves nothing to fire at, T-012)
            snap = entry["phase_snapshots"].get("post_movement")
            fired = snap is not None and not snap[0]["destroyed"] and not all(
                o["destroyed"] for o in snap[1:])
            ed = _expected(reports[played], game) if fired else 0.0
            rows.append((done, paid["ExpectedDamageReward"], ed,
                         paid["CoverReward"], _cover(entry, game), bool(trunc)))
    finally:
        for name in ("_build_firing_report", "_build_terminal_observation"):
            game.__dict__.pop(name, None)
    return rows


class TestConstructedEndings:
    def _env_at_los(self, seed_from=0):
        """An env at a decision where the RL unit's fire this round has an
        expected value (LOS to the enemy, weapons in range)."""
        env = MegaMekSimEnv(config=_cfg(board=DESERT, unit=HBK))
        for seed in range(seed_from, seed_from + 200):
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            for _ in range(15):
                game = env._game
                if game.los_table.has_los(game.rl_unit.x, game.rl_unit.y,
                                          game.opp_unit.x, game.opp_unit.y):
                    return env, seed, rng
                _, _, term, trunc, _ = env.step(_random_action(env, rng))
                if term or trunc:
                    break
        raise AssertionError("no decision with line of sight")

    def test_kill_in_the_firing_phase_is_paid(self):
        env, _, rng = self._env_at_los()
        game = env._game
        reports = _record_reports(game)
        orig = game._resolve_firing

        def kill():
            out = orig()
            game.opp_unit.destroyed = True
            return out
        game._resolve_firing = kill
        played = game.round
        _, _, term, _, info = env.step(_random_action(env, rng))
        assert term and info["game_outcome"] == 1
        obs = env._last_raw_obs
        assert obs["firing_report"] is reports[played]
        paid = {n: (raw, w) for n, raw, w in env._reward_fn.last_details}
        assert paid["ExpectedDamageReward"][1] == pytest.approx(_expected(reports[played], game),
                                                                abs=1e-12)
        assert paid["ExpectedDamageReward"][1] != 0.0
        # every enemy destroyed: no line of sight to pay cover for
        assert obs["round_end"] == {"has_los_current": False, "has_los_current_per_enemy": [False]}
        # the observation's own field is the terminal placeholder
        assert obs["has_los_current"] is False

    def test_kill_in_movement_carries_no_report(self):
        """A round whose enemy is destroyed in its movement phase fires
        nothing (the round is played out, T-012): the previous round's report
        must not ride along (it was paid in its own step)."""
        env = MegaMekSimEnv(config=_cfg())
        game = env._game
        n = 0
        for seed in range(60):
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            _, _, term, trunc, _ = env.step(_random_action(env, rng))
            if term or trunc or game._last_firing_report is None or not game.rl_moves_first:
                continue
            orig = game._move_rl

            def move(*a, orig=orig):
                out = orig(*a)
                game.opp_unit.destroyed = True
                return out
            game._move_rl = move
            _, _, term, _, _ = env.step(_random_action(env, rng))
            del game._move_rl
            assert term
            assert "firing_report" not in env._last_raw_obs
            assert set(game.round_log[-1]["phase_snapshots"]) == {
                "post_movement", "post_firing", "post_physical", "post_heat"}
            assert game.round_log[-1]["rl_firing"] == {}
            paid = {name: w for name, _, w in env._reward_fn.last_details}
            assert paid["ExpectedDamageReward"] == 0.0 and paid["CoverReward"] == 0.0
            n += 1
            if n >= 3:
                break
        assert n >= 3

    def test_a_step_after_the_end_carries_no_report(self):
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, max_rounds=1)
        obs = game.reset(seed=3)
        obs = game.step(0)
        assert obs["truncated"] and "firing_report" in obs
        again = game.step(0)
        assert again["truncated"] and "firing_report" not in again

    def test_round_cap_pays_cover_under_line_of_sight(self):
        """Truncation at the round cap: both units stand; the reward reads the
        line of sight they ended with, and the cover of a woods hex is paid."""
        n_paid = 0
        env = MegaMekSimEnv(config=_cfg(rounds=2))
        game = env._game
        for seed in range(120):
            rows = _play_checked(env, seed)
            done, _, _, cov_paid, cov_ref, trunc = rows[-1]
            if not trunc:
                continue
            obs = env._last_raw_obs
            rl, opp = game.rl_unit, game.opp_unit
            los = game.los_table.has_los(rl.x, rl.y, opp.x, opp.y)
            assert obs["round_end"]["has_los_current"] == los
            assert obs["round_end"]["has_los_current_per_enemy"] == [los]
            assert obs["has_los_current"] is False
            assert cov_paid == pytest.approx(cov_ref, abs=1e-12)
            n_paid += cov_paid > 0
            if n_paid >= 3:
                break
        assert n_paid >= 3


CELLS = [
    pytest.param(dict(unit=TBT, board=WOODLAND, rounds=40), range(0, 14), id="treb-woodland"),
    pytest.param(dict(unit=PRETA, board=DESERT, rounds=40), range(0, 10), id="preta-desert"),
    # seeds 0-19 since the merged fire control (2026-12-16-port-fire-control):
    # seed 19 is the first whose capped ending pays cover; seeds 0-40 since the
    # 2026-12-16 upstream-port integration (seed 40 the first)
    pytest.param(dict(unit=HBK, board=WOODLAND, rounds=3), range(0, 41), id="hbk-woodland-cap3"),
]


class TestSeededGames:
    @pytest.mark.parametrize("kw,seeds", CELLS)
    def test_every_step_is_paid_by_the_rule(self, kw, seeds):
        env = MegaMekSimEnv(config=_cfg(**kw))
        n_terminal_ed = n_terminal_cover = n_steps = 0
        for seed in seeds:
            for done, ed, ed_ref, cov, cov_ref, _ in _play_checked(env, seed):
                assert ed == pytest.approx(ed_ref, abs=1e-12), (seed, done)
                assert cov == pytest.approx(cov_ref, abs=1e-12), (seed, done)
                n_steps += 1
                n_terminal_ed += done and ed_ref != 0.0
                n_terminal_cover += done and cov_ref != 0.0
        env.close()
        assert n_terminal_ed >= 3, n_terminal_ed
        if kw["rounds"] < 10:
            assert n_terminal_cover >= 1, n_terminal_cover

    @pytest.mark.parametrize("kw,seeds", CELLS)
    def test_seeded_error_control(self, kw, seeds):
        """The pre-fix terminal observation fails the check on exactly the
        terminal steps with something to pay, and nowhere else."""
        env = MegaMekSimEnv(config=_cfg(**kw))
        caught = expected = 0
        for seed in seeds:
            for done, ed, ed_ref, cov, cov_ref, _ in _play_checked(env, seed, error=True):
                wrong = ed != pytest.approx(ed_ref, abs=1e-12) or cov != pytest.approx(cov_ref, abs=1e-12)
                due = done and (ed_ref != 0.0 or cov_ref != 0.0)
                assert wrong == due, (seed, done, ed, ed_ref, cov, cov_ref)
                caught += wrong
                expected += due
                if done:
                    assert ed == 0.0 and cov == 0.0
        env.close()
        assert caught == expected >= 3



URBIE = "UrbanMech UM-R60"
JENNER = "Jenner JR7-D"

# Seeded games (Woodland, ``rl_physical: princess``) that end after the firing
# phase on the rules of branch melee-parity: a kill by a right-arm single punch
# (resolved on the punch's second 2d6, ``melee.declare_physical_attack``) and
# ammunition explosions in the heat phase of units with engine hits (the
# engine's +5 per hit added in ``_resolve_heat`` since melee-parity). Found by a
# scan of seeds 0-400 on retrain-batch (2026-12-09); a sim change that moves
# these games changes the pins, not the rule checked. The Hunchback's moved
# with the upstream melee and crippled rules (port-melee-getup): seeds 0-1000
# rescanned, 624 is the first heat ending. Rescanned (seeds 0-1000, the first
# of each kind) with Princess's closing incentive (T-214, 2026-12-16): her
# moves changed, so did every game. Rescanned again (the first of each kind)
# since the 2026-12-16 upstream-port integration: seeds 0-1000 for the
# UrbanMech and the Jenner; the Hunchback has no heat ending in 0-1000, 3330 is
# the first in 0-4000. The UrbanMech's heat ending rescanned (seeds 0-4000) on
# integ-1216d: an unconscious pilot's fall no longer rolls (fix-p4-rules), so
# seed 74's dice moved; none in 0-1000, 1295 is the first (an ammunition
# explosion of a unit with engine hits). Rescanned (the first of each kind)
# since T-880 (Java's deployment facings and initiative roll: other dice and
# starting facings), from seed 0: UrbanMech punch 148 (83 before), Hunchback
# heat 246 (3330 before), Jenner heat 33 (144 before), UrbanMech heat 557
# (1295 before). Jenner heat rescanned from seed 0 since T-934 (a prone mek's
# blocked arm weapons roll their dice; seed 33's game has one): 188.
LATE_ENDINGS = [
    pytest.param(URBIE, 148, "right_punch", id="urbie-right-punch-148"),
    pytest.param(HBK, 246, "heat", id="hbk-heat-246"),
    pytest.param(JENNER, 188, "heat", id="jenner-heat-188"),
    pytest.param(URBIE, 557, "heat", id="urbie-heat-557"),
]


class TestPhysicalAndHeatPhaseEndings:
    @pytest.mark.parametrize("unit,seed,kind", LATE_ENDINGS)
    @pytest.mark.filterwarnings("ignore:rl_physical='princess' with reward_mode='expected'")
    def test_late_ending_is_paid_by_the_rule(self, unit, seed, kind):
        """A game that ends in the physical phase (a right-arm punch's kill) or
        in the heat phase (an ammunition explosion of a unit heated by engine
        hits) is paid by the same rule on its terminal step: the step's own
        firing report (Princess's expected melee included) and cover."""
        env = MegaMekSimEnv(config=_cfg(unit=unit, board=WOODLAND, rounds=40,
                                        rl_physical="princess"))
        rows = _play_checked(env, seed)
        game = env._game
        for done, ed, ed_ref, cov, cov_ref, _ in rows:
            assert ed == pytest.approx(ed_ref, abs=1e-12), (seed, done)
            assert cov == pytest.approx(cov_ref, abs=1e-12), (seed, done)
        assert rows[-1][0]
        entry = game.round_log[-1]
        snaps = entry["phase_snapshots"]
        assert "post_firing" in snaps

        def dead(phase):
            return any(u["destroyed"] for u in snaps[phase])
        assert not dead("post_firing")
        if kind == "right_punch":
            assert dead("post_physical") and rows[-1][2] != 0.0
            assert any(p["attack_type"] == "punch" and p.get("arm_idx") == 0 and p["hit"]
                       for p in entry["physical_results"])
        else:
            assert not dead("post_physical") and dead("post_heat")
            (victim,) = [u for u in (game.rl_unit, *game.opp_units) if u.destroyed]
            assert victim.engine_hits > 0
            assert any(h["type"] == "ammo_explosion" for h in entry["heat_events"])
        env.close()


def _terminal_placeholder_flat(env, raw: dict) -> np.ndarray:
    """The flat observation of a terminal observation with every line-of-sight
    field at the terminal placeholder (False) and the reward-only fields
    removed: what the observation vector was before the fix."""
    canon = {k: v for k, v in raw.items() if k not in ("round_end", "firing_report")}
    canon["has_los_current"] = False
    canon["has_los_current_per_enemy"] = [False] * len(raw["has_los_current_per_enemy"])
    return env._flatten(canon)


class TestAddedFieldsStayOutOfTheObservation:
    @pytest.mark.parametrize("kw,seeds", CELLS)
    def test_added_fields_do_not_reach_observations_or_masks(self, kw, seeds):
        """Lockstep with the terminal observation stripped of the two added
        fields (``firing_report``, ``round_end``): same observation vectors,
        masks, round logs, endings; same reward on every non-terminal step.
        Both sides run this branch's builder, so this proves only that the
        added fields stay out of the vector; the terminal vector itself is
        pinned against the placeholder below, the games by the game-hash
        gate."""
        envs = [MegaMekSimEnv(config=_cfg(**kw)) for _ in range(2)]
        n_diff = 0
        for seed in seeds:
            outs = [e.reset(seed=seed) for e in envs]
            _pre_fix(envs[0]._game)
            rng = np.random.default_rng(seed)
            done = False
            while not done:
                assert np.array_equal(outs[0][0], outs[1][0])
                m0, m1 = (e.action_masks() for e in envs)
                assert m0.keys() == m1.keys()
                assert all(np.array_equal(m0[k], m1[k]) for k in m0)
                action = _random_action(envs[1], rng)
                outs = [e.step(action) for e in envs]
                (o0, r0, t0, u0, _), (o1, r1, t1, u1, _) = outs
                assert np.array_equal(o0, o1) and (t0, u0) == (t1, u1)
                done = t0 or u0
                if not done:
                    assert r0 == r1
                else:
                    n_diff += r0 != r1
                    raw = envs[1]._last_raw_obs
                    assert raw["has_los_current"] is False
                    assert raw["has_los_current_per_enemy"] == [False] * len(envs[1]._game.opp_units)
                    assert np.array_equal(o1, _terminal_placeholder_flat(envs[1], raw))
            assert repr(envs[0]._game.round_log) == repr(envs[1]._game.round_log)
            del envs[0]._game._build_terminal_observation
        for e in envs:
            e.close()
        assert n_diff >= 1


class TestOpeningMoveKill:
    def test_closed_round_line_of_sight_pays_cover(self):
        """The opponent dies in its opening move (a fall, constructed): the RL
        unit is still asked (T-012), and the step that closed the previous
        round, which returns that decision, is paid for the line of sight the
        closed round ended with (``round_end``, the state before the
        opponents' move), cover included; the next step ends the game (a WIN).
        The RL unit walks to covered hexes, so some closed rounds have a line
        of sight and a cover value."""
        env = MegaMekSimEnv(config=_cfg())
        game = env._game
        board_w = game.board.width
        covered = {(h["x"], h["y"]) for h in game.board_hexes
                   if cover_value(game.board_hexes, h["x"], h["y"]) > 0}
        los_before: list = []
        orig = game._move_all_opponents

        def move(rl_has_moved):
            if not rl_has_moved and game.round >= 2:
                rl, opp = game.rl_unit, game.opp_unit
                los_before.append((game.los_table.has_los(rl.x, rl.y, opp.x, opp.y),
                                   (rl.x, rl.y)))
            infos = orig(rl_has_moved)
            if not rl_has_moved and game.round >= 2:
                game.opp_unit.destroyed = True
            return infos
        game._move_all_opponents = move
        n = n_paid = 0
        for seed in range(80):
            env.reset(seed=seed)
            if env._last_raw_obs.get("terminated"):
                continue
            los_before.clear()
            rng = np.random.default_rng(seed)
            done = False
            while not done and not game.opp_unit.destroyed:
                m = env.action_masks()
                hexes = np.flatnonzero(m["dest_mask"])
                cov = [h for h in hexes if (h % board_w, h // board_w) in covered]
                h = int(rng.choice(cov or hexes))
                f = int(rng.choice(np.flatnonzero(m["facing_mask"][h])))
                _, _, term, trunc, _ = env.step(np.array([h, f]))
                done = term or trunc
            if done or not los_before:
                continue
            n += 1
            obs = env._last_raw_obs
            assert not obs["terminated"] and obs["units"][1]["destroyed"]
            assert len(los_before) == 1
            los, (x, y) = los_before[0]
            assert obs["round_end"]["has_los_current"] == los
            assert obs["round_end"]["has_los_current_per_enemy"] == [los]
            paid = {name: w for name, _, w in env._reward_fn.last_details}
            want = 0.05 * cover_value(game.board_hexes, x, y) if los else 0.0
            assert paid["CoverReward"] == pytest.approx(want, abs=1e-12)
            n_paid += want > 0
            m = env.action_masks()
            h = int(np.flatnonzero(m["dest_mask"])[0])
            _, _, term, _, info = env.step(np.array([h, int(np.flatnonzero(m["facing_mask"][h])[0])]))
            assert term and info["game_outcome"] == 1
            if n_paid >= 3:
                break
        assert n_paid >= 3, (n, n_paid)


class TestOpenDecisionMeleeOnTerminalStep:
    def test_kill_in_the_firing_phase_charges_princess_expected_melee(self):
        """OPEN USER DECISION (docs/experiments/2026-12-08-terminal-step-reward.md,
        "Open: expected melee on a terminal step"): the firing report is built
        before the fire resolves, so its ``opp_melee_expected`` holds Princess's
        expected kick / punch although the opponent dies in the firing phase and
        attacks nothing in the physical phase. Today the terminal step charges
        it (the non-terminal rule, unchanged). A decision to drop the term when
        the game ended before a physical attack changes this test."""
        env = MegaMekSimEnv(config=_cfg())
        game = env._game
        w = game.board.width
        reports = _record_reports(game)
        n = 0
        for seed in range(150):
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            done = False
            while not done:
                m = env.action_masks()
                opp = game.opp_unit
                hexes = np.flatnonzero(m["dest_mask"])
                adjacent = [h for h in hexes
                            if game.board.hex_distance(h % w, h // w, opp.x, opp.y) == 1]
                if game.rl_moves_first or not adjacent:
                    _, _, term, trunc, _ = env.step(_random_action(env, rng))
                    done = term or trunc
                    continue
                orig = game._resolve_firing

                def kill(orig=orig):
                    out = orig()
                    game.opp_unit.destroyed = True
                    return out
                game._resolve_firing = kill
                h = int(rng.choice(adjacent))
                f = int(rng.choice(np.flatnonzero(m["facing_mask"][h])))
                played = game.round
                _, _, term, _, _ = env.step(np.array([h, f]))
                del game._resolve_firing
                assert term
                done = True
                rep = reports[played]
                melee = sum(rep["opp_melee_expected"])
                if melee <= 0:
                    continue
                # no physical attack was resolved: the opponent was dead
                assert not game.round_log[-1].get("physical_results")
                paid = {name: raw for name, raw, _ in env._reward_fn.last_details}
                # charged: the paid term = the report's value with the melee in it
                assert paid["ExpectedDamageReward"] == pytest.approx(_expected(rep, game), abs=1e-12)
                without = dict(rep, opp_melee_expected=[0.0] * len(rep["opp_melee_expected"]))
                assert paid["ExpectedDamageReward"] == pytest.approx(
                    _expected(without, game) - melee / 20.0, abs=1e-12)
                n += 1
            if n >= 3:
                break
        game.__dict__.pop("_build_firing_report", None)
        assert n >= 3, n
