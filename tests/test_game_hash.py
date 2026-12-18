"""tools/validation/game_hash.py: the game-log hash gate.

The reference digests (tests/data/game_hashes.json) were recorded on the
unmodified sim at master 632bfc5, before any pathfinder optimisation, and
re-recorded on merged master aca1cfc (2026-11-27: Princess's herding anchor
changes her play) once the compiled and pure-Python forms recorded identical
digests there, and again on batch-final sim 7830c0d (2026-11-29: the merged
sim-fix batch -- skid rule, unmoved-enemy estimate, water cover, deep-water
jump, RL legal-list fixes, Princess's MoveToContact), and again on bf2-release
sim dba7421 (2026-11-30: hull breach, Princess's water hazard and prone-start
water roll; BattleForce 2 / Downtown cells only), and again on batch-1201 sim
39f3d84 (2026-12-01: the run-damage roll, Princess's line of sight at current
heights, the physical-attack fixes, skid into a unit, the RL list's water /
deck legality, the re-measured Downtown start zones; every board), both forms
identical; and on parked-draws 8a03089 (2026-12-06: zone data only, the UrbanMech
opponent's Downtown south zone loses (0,16): urbie_downtown / urbie_downtown_long
changed, every other cell identical), both forms identical; and on rerecord-1207
362cc66 (2026-12-06: master 0fea999's buildings port B2-B4 on Downtown, the sprint
review fixes in the two sprint cells, the round log's new ``mp_sprint`` field in
16 + 6 games of other cells; the re-measured Downtown zone counts, cut lists
unchanged), both forms identical. Since 2026-12-08 each game has two digests,
the game (``hash``) and its rewards (``reward_hash``): both references were
re-recorded in that format on game-hash-split (the tool change on master
cdd8675's sim, where the one-digest check was IDENTICAL on both references, both
forms; the new references identical in both forms). A
subset replays here in both forms of the search (the compiled pathfinder, built for
the session by conftest, and the Python body); the full gate is ``game_hash.py
check tests/data/game_hashes.json --jobs 12`` (~1 min). The gate must notice a
changed tie-break in either form: a different read-back order of Princess's
paths, a tie in the walk / run output going the other way (Python body: the
functions patched; compiled form: a copy of _pathfind.c with the tie-break
flipped, built for the test). (On 632bfc5 it also noticed Java's PriorityQueue
sifting equal candidates the other way: 16 of 16 games differ; that sift is now
inlined.)

``tests/data/game_hashes_long.json`` holds the long-game cells
(``game_hash.LONG_CELLS``: a scripted engage-and-survive driver), recorded first
on a clean ``git archive 632bfc5`` tree, re-recorded the same way on aca1cfc,
on 7830c0d, on dba7421, on 39f3d84, on 8a03089 (zone data), on 362cc66 and in the
two-digest format on game-hash-split (sim cb63d91). The reward digests of both
were re-recorded with ``record-rewards`` on terminal-obs-reward a43ca30 (sim
a0435df: the terminal step paid by the reward rule; games IDENTICAL).

Both references re-recorded whole (games and rewards) on branch retrain-batch
a0ffd42 (2026-12-09, sim 468b47e: terminal-obs-reward + melee-parity merged —
a single punch draws both arms' rolls, engine-critical heat in the heat phase —
and the RL-physical cells: ``rl_physical: princess`` and a seeded random
declaration hook, three default and three long cells), compiled and pure-Python
forms identical on every game and reward digest. Before it, against master's
references: 150 / 296 and 30 / 64 games differ (the melee-parity review's
classes: 117 / 28 round log only, 20 / 1 new dice stream, 13 / 1 live heat),
the rest only in the terminal fix's reward digests.

Both re-recorded whole again on retrain-batch 36f76aa (2026-12-09, sim
4af8c53: crit-rules, master 753d2ef and the review follow-ups -- a later
critical roll of the same hit on a location it took finds no slot; damage of
this phase counts in MP / hip crit / landing roll from Java's applyDamage on),
compiled and pure-Python forms identical; 157 / 320 and 44 / 88 games changed,
one reward digest (classification in the retrain-batch paragraph of the
former docs/experiments/BACKLOG.md, git history before 391551e).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))
import game_hash as gh  # noqa: E402

import megamek_gym.sim.movement as mv  # noqa: E402

REFERENCE = ROOT / "tests" / "data" / "game_hashes.json"
LONG_REFERENCE = ROOT / "tests" / "data" / "game_hashes_long.json"
_MEGAMEK: list = []


@pytest.fixture(scope="module")
def reference(megamek_dir, megamek_boards_dir):
    _MEGAMEK[:] = [megamek_dir]
    return json.loads(REFERENCE.read_text())


@pytest.fixture(scope="module")
def long_reference(megamek_dir, megamek_boards_dir):
    _MEGAMEK[:] = [megamek_dir]
    return json.loads(LONG_REFERENCE.read_text())


@pytest.fixture(params=["compiled", "python"])
def form(request, monkeypatch):
    if request.param == "compiled":
        request.getfixturevalue("compiled_pathfind")
    else:
        monkeypatch.setattr(mv, "_pathfind", None)
    return request.param


def _replay(cell, reference, n):
    seeds = [g["seed"] for g in reference["cells"][cell][:n]]
    _, got = gh.hash_cell((cell, seeds, _MEGAMEK[0]))
    return got


#: Recorded whole on branch t934-prone-arms (sim 510c0cc6, on master 26ea915):
#: a prone mek's arm weapon after an earlier declared one in the other arm is
#: impossible, rolls its 2d6 and spends its ammunition (T-934); 30 / 320
#: default and 6 / 88 long games changed, every one a game with such an attack
#: (instrumented replay; none with a shot impossible by to-hit), every other
#: game identical (docs/experiments/2026-12-17-prone-arm-fire.md).
#: Before that spliced on branch t760-step-search-all (sim fa798ed), header left alone
#: (it still names the whole record below): the twelve Downtown cells
#: re-recorded for T-760 / T-764 -- the enemy reach / reply / predicted-reply
#: lists and Princess's jumps from her own elevation -- 62 / 320 default games
#: (hbk, jenner, jenner_sprint, preta, treb, urbie, urbie_rlphys 8 each,
#: locust 6) and 31 / 88 long ones (hbk 7, locust, urbie, urbie_rlphys 8); one
#: reward digest (jenner_downtown_sprint seed 1006, 31 -> 25 steps). With the
#: readers back on the default search and ``_own_elevation_jumps`` off both
#: references are IDENTICAL; every other cell identical
#: (docs/experiments/2026-12-17-t760-step-search-readers.md).
#: Before that recorded whole on branch t880-deploy-facings, megamek_gym last changed in
#: 56c2767: Java's deployment facings and deployment initiative roll (T-880);
#: every game moves (the extra dice); with the roll on a side stream exactly
#: the 181 / 320 and 52 / 88 games whose start facings changed differ.
#: Before that recorded whole on branch t012-round-end, megamek_gym last changed in
#: 9cdb2d3 (recorded as 14f7e0f, the same sim tree before a rebase onto
#: master 2afd8ae; header fields set to 9cdb2d3, check IDENTICAL after): a
#: unit destroyed in the movement phase no longer ends the game, the round is
#: played out (T-012); 37 / 320 default and 14 / 88 long games changed, every
#: one a game the sim ended in a movement phase before (the RL unit's own
#: move 16, the movement phase's end rolls 28, between two opponents' moves
#: 7), no outcome changed, two long games one step longer; compiled and pure
#: Python identical; docs/experiments/2026-12-17-t012-round-end.md. Before:
#: spliced on branch t741-step-search (master 958c4c0 merged), header left
#: alone: the RL list on City (Downtown) from Java's step search and its moves
#: played along their step elevations (T-741) re-recorded 44 / 320 default
#: games (hbk_downtown 6, jenner_downtown 8, jenner_downtown_sprint 8,
#: locust_downtown 8, preta_downtown 7, treb_downtown 7) and 14 / 88 long ones
#: (hbk_downtown_long 5, locust_downtown_long 8, urbie_downtown_long seed
#: 1001); with ``movement._building_step_search`` off both references are
#: IDENTICAL, every other cell identical.
#: the sim both references were recorded on (games and rewards: branch
#: t780-reply-damage, f6ac5ab -- against 0591e75's references only the two
#: reply-block cells changed: jenner_bf2_reply 8 games (T-780: the SRM 4 at its
#: expected cluster hits in the expected-damage planes), preta_woodland_reply
#: seed 1006 (T-781: the ghost of the RL unit's get-up, on a decision with it
#: prone); steps, enumerations and rewards identical, the long reference
#: identical; compiled and pure Python identical; before, branch
#: recollect-p6 with master 7476de8 merged, 0591e75 -- against the references
#: below, locust_bf2_long seed 1002 alone changed: one fall from a bridge deck
#: in it (master's skid fall from a deck's height, 05075f7; with that rule off
#: the game is the old one), every other game identical; compiled and pure
#: Python identical; before, branch
#: recollect-p6, megamek_gym last changed in a239cdc -- zone data only: the
#: Downtown opponent starts Java's Princess is shown to park (P6, user decision
#: 2026-12-16): the Preta and UrbanMech opponents' south zones change, so
#: preta_downtown 3, urbie_downtown 8, urbie_downtown_rlphys 8 (19 / 320) and
#: urbie_downtown_long 8, urbie_downtown_rlphys_long 8 (16 / 88) games changed
#: against b849aff, every other cell identical; compiled and pure Python
#: identical; docs/experiments/2026-12-16-recollect-p6-passive-starts.md; before, branch
#: integ-1217a, megamek_gym last changed in b849aff -- port-t601-bridges merged:
#: Princess's runs onto a bridge deck off its exits are illegal, she is counted
#: once in her collapse mass, her paths over a bridge start with CLIMB_MODE_ON
#: (T-601, T-338), and her building hazard (calcBuildingHazard) is ported;
#: docs/experiments/2026-12-16-port-t601-bridges.md. 62 / 320 and 21 / 88
#: games changed against 14e5c70 (BattleForce 2 56 and 13, Downtown 6 and 8); the
#: digest folds repr(move dict), so the new unit-path key ``climb_start``
#: alone changes some: with it stripped, 50 / 320 and 19 / 88 (BattleForce 2
#: 44 and 11, ``urbie_bf2`` unmoved); of those the building hazard moves 2
#: (locust_downtown), the bridge and collapse rules the rest; compiled and
#: pure Python identical; before, branch
#: integ-1216d, megamek_gym last changed in 14e5c70 -- the merge of fix-p4-rules:
#: an unconscious pilot's roll to avoid a fall's pilot damage fails without a
#: roll (T-661), so the dice after it shift; a fall without a roll during a
#: unit's own move takes the pre-move base roll (T-660); Princess scores her
#: physical attacks at absolute levels (T-213); 12 / 320 and 3 / 88 games
#: changed against bda6138, each with an unconscious pilot falling, and every
#: one back to bda6138's digests with the T-661 rule alone undone (T-213 / T-660
#: move no reference game); compiled and pure Python identical; entry
#: docs/experiments/2026-12-16-recollect-p4-fire-melee-sets.md; before, branch
#: t640-roof-steps, megamek_gym last changed in bda6138 -- Princess's backward
#: pass takes no turn on a roof it backed onto and her jumps keep weak roofs,
#: T-640 / T-641, docs/experiments/2026-12-16-port-roof-steps.md; 76 / 320 and
#: 33 / 88 games changed against 9fabf33, all Downtown cells and the three
#: Jenner BattleForce 2 cells (her jumps onto the bridge), compiled and pure
#: Python identical; before, integ-1216b, megamek_gym last changed in 9fabf33 -- the upstream-port batch
#: (Princess's rank terms, long-range destinations, building steps, the
#: divided-line fire rule: docs/experiments/2026-12-16-upstream-port-integration.md);
#: 320 / 320 and 88 / 88 games changed against b71d206, compiled and pure
#: Python identical; before, sim-integ-1216, megamek_gym last changed in b71d206 -- the merge of
#: port-cover-water (depth-1 water cover, building cover, jump-into-water PSR,
#: basement roll 9) and port-melee-getup (kick / punch rules, crippled,
#: immobile get-up); 78 / 320 and 18 / 88 games changed against 2ae8c33, the
#: union of the two branches' sets, compiled and pure Python identical; before,
#: sim-integ-1215b, megamek_gym last changed in 2ae8c33 -- t011's
#: ammunition-explosion damage, t232's Princess cache order and climb-off deck
#: landings, psr_raw kept on the cached-probability copies of validate_paths /
#: unvalidated_list; t234's weak-building searches reverted there (TODO.md
#: T-234); 62 / 320 and 15 / 88 games changed against a41bc7e, BattleForce 2
#: and Downtown cells plus locust_grassew seed 1002; before, sim-integ-1215b
#: a51d051 with t234, and t011-ammo-explosion a41bc7e)
#: 6d64673b: t023-obs-cover merged (observation LOS / cover on Java's divided-line
#: side, on by default): 221 / 320 and 61 / 88 games changed against 510c0cc6, the
#: observation bytes only (no reward hash, step count or enum_calls moved); the
#: header's "+" removed by hand (the only untracked file was an editor swap file)
#: e0526dfd: t950-roof-standup merged (a stood-up mek finishes its move over roofs):
#: jenner_downtown_sprint seed 1006 and locust_downtown_long seed 1001 changed
#: 9413558e: t079-fire-gate merged (RL fire gate and Princess's line as Java): 27 / 320
#: and 6 / 88 games changed, 31 of them in the round log's rl_firing only
#: 4ecba34a: val-fix-1218 (pilot hits capped at 6 as Java) and t1000-rl-path merged:
#: 6 / 320 and 2 / 88 games changed, the eight with crew damage past six
REFERENCE_SIM = "4ecba34a"


def test_reference_covers_the_cells(reference):
    assert reference["format"] == gh.FORMAT
    assert reference["sim"] == REFERENCE_SIM and "rewards_sim" not in reference
    assert set(reference["cells"]) == set(gh.DEFAULT_CELLS)
    for games in reference["cells"].values():
        assert len(games) == 8 and all(g["steps"] > 0 and g["enum_calls"] > 0 for g in games)
        assert all(len(g["hash"]) == 32 and len(g["reward_hash"]) == 32 for g in games)


@pytest.mark.parametrize("cell", ["locust_bf2", "jenner_downtown_sprint",
                                  "jenner_bf2_jumpaction", "urbie_desert",
                                  "hbk_woodland_rlphys", "preta_desert_rlphys_random"])
def test_games_match_the_reference(reference, cell, form):
    got = _replay(cell, reference, 2)
    ref = {"cells": {cell: reference["cells"][cell][:2]}}
    assert gh.compare(ref, {cell: got}) == []
    assert gh.compare_rewards(ref, {cell: got}) == []


def test_long_reference_covers_the_long_cells(long_reference):
    assert long_reference["format"] == gh.FORMAT
    assert long_reference["sim"] == REFERENCE_SIM and "rewards_sim" not in long_reference
    assert set(long_reference["cells"]) == set(gh.LONG_CELLS)
    steps = sorted(g["steps"] for games in long_reference["cells"].values() for g in games)
    assert len(steps) == 8 * len(gh.LONG_CELLS)
    # median; the random cells': 6-22.  15 until the 362cc66 re-record: the buildings
    # port (B2-B4) ends two Locust Downtown long games early (seeds 1005: 40 -> 18 steps,
    # 1007: 30 -> 10), which moves the median of the 64 games to 14. Read on the
    # engage-band cells only: the RL-physical long cells (since 2026-12-09) are
    # close fights at band 1-1 / 1-2, short by design (median 9 of their 24 games).
    band = sorted(g["steps"] for cell, games in long_reference["cells"].items()
                  if cell not in RL_PHYSICAL_LONG_CELLS for g in games)
    assert band[len(band) // 2] >= 14
    assert steps.count(40) >= 5                  # games to the 40-round limit


@pytest.mark.parametrize("cell", ["locust_bf2_long", "hbk_downtown_long",
                                  "preta_grass_rlphys_random_long"])
def test_long_games_match_the_reference(long_reference, cell, form):
    """Every seed of the three cells (until 2026-12-16 only the first: a
    changed locust_bf2_long seed 1002 went unseen)."""
    got = _replay(cell, long_reference, 8)
    ref = {"cells": {cell: long_reference["cells"][cell]}}
    assert gh.compare(ref, {cell: got}) == []
    assert gh.compare_rewards(ref, {cell: got}) == []


RL_PHYSICAL_CELLS = ("hbk_woodland_rlphys", "urbie_downtown_rlphys",
                     "preta_desert_rlphys_random")
RL_PHYSICAL_LONG_CELLS = ("hbk_woodland_rlphys_long", "urbie_downtown_rlphys_long",
                          "preta_grass_rlphys_random_long")


def test_rl_physical_cells_are_in_the_cell_sets():
    assert set(RL_PHYSICAL_CELLS) <= set(gh.DEFAULT_CELLS)
    assert set(RL_PHYSICAL_LONG_CELLS) <= set(gh.LONG_CELLS)
    assert gh.RANDOM_PHYSICAL_CELLS == {"preta_desert_rlphys_random",
                                        "preta_grass_rlphys_random_long"}
    for cell in RL_PHYSICAL_CELLS:
        if cell not in gh.RANDOM_PHYSICAL_CELLS:
            assert gh.EXTRA_CELLS[cell][1]["rl_physical"] == "princess"
    for cell in RL_PHYSICAL_LONG_CELLS:
        if cell not in gh.RANDOM_PHYSICAL_CELLS:
            assert gh.LONG_CELLS[cell][1]["rl_physical"] == "princess"


@pytest.mark.parametrize("cell", ["hbk_woodland_rlphys_long", "preta_grass_rlphys_random_long"])
def test_rl_physical_cells_play_rl_attacks(long_reference, cell):
    """The long reference's RL-physical games (the engage driver at band 1-1 /
    1-2, close fights by design) contain the RL unit's own kicks / punches
    (declared and hit), and the random cell's hook decides them: its
    declarations are not always the rule's choice, and its games are other
    games without the hook. On the long cells since T-580: the random-policy
    default cells (hbk_woodland_rlphys, preta_desert_rlphys_random) met the
    floors only by chance, and on the upstream-port Princess no longer do."""
    env = gh.make_env(cell, Path(_MEGAMEK[0]))
    band = gh.LONG_CELLS[cell][2]
    seeds = gh._cell_seeds(8, 1000)          # the references' seeds
    assert seeds == [g["seed"] for g in long_reference["cells"][cell]]
    declared = hits = off_rule = 0
    digests = []
    for s in seeds:
        d = gh._Digest()
        gh.play_game(env, s, d, False, band)
        digests.append(d.h.hexdigest())
        rl_id = env._game.rl_unit.entity_id
        for e in env._game.round_log:
            rp = e.get("rl_physical")
            if rp and rp["declared"] is not None:
                declared += 1
                off_rule += rp["declared"] != rp["rule_choice"]
            hits += sum(1 for p in e.get("physical_results") or []
                        if p.get("attacker") == rl_id and p.get("hit"))
    assert declared >= 3 and hits >= 2, (declared, hits)
    if cell in gh.RANDOM_PHYSICAL_CELLS:
        assert off_rule >= 1
        # control: the same games without the hook (the RL unit never attacks)
        env._game.rl_physical_policy = None
        plain = []
        for s in seeds:
            d = gh._Digest()
            gh.play_game(env, s, d, False, band)
            plain.append(d.h.hexdigest())
        assert plain != digests
    env.close()


def test_t386_stand_up_walk_game_plays_through(reference):
    """``preta_desert_rlphys_random`` seed 1007 (in the references' seed set):
    on the tie-break port's trajectories its RL unit failed a get-up, stood on
    the retry and walked onto the opponent's hex, and the next decision had no
    legal action (T-386; ``tests/test_get_up_roll.py``
    ``TestRetryWalkAvoidsOpponents``). The game plays to its end."""
    env = gh.make_env("preta_desert_rlphys_random", Path(_MEGAMEK[0]))
    try:
        assert gh.play_game(env, 1007, None, False) > 0
    finally:
        env.close()


def _shift_rewards(monkeypatch, delta=0.25):
    """A reward-only change: every step's reward moved, nothing else."""
    from megamek_gym.sim.env import MegaMekSimEnv
    real = MegaMekSimEnv.step

    def step(self, action):
        obs, reward, term, trunc, info = real(self, action)
        return obs, reward + delta, term, trunc, info
    monkeypatch.setattr(MegaMekSimEnv, "step", step)


def test_a_reward_only_change_leaves_the_game_digest(reference, monkeypatch):
    _shift_rewards(monkeypatch)
    got = _replay("locust_bf2", reference, 2)
    ref = {"cells": {"locust_bf2": reference["cells"]["locust_bf2"][:2]}}
    assert gh.compare(ref, {"locust_bf2": got}) == []
    assert len(gh.compare_rewards(ref, {"locust_bf2": got})) == 2


def _mini_reference(reference, tmp_path, **edit):
    """A one-game reference file (locust_bf2, first game), fields edited."""
    ref = {k: v for k, v in reference.items() if k != "cells"}
    game = dict(reference["cells"]["locust_bf2"][0], **edit)
    ref["cells"] = {"locust_bf2": [game]}
    path = tmp_path / "ref.json"
    path.write_text(json.dumps(ref, indent=1) + "\n")
    return path


def _main(capsys, *args):
    code = gh.main([*map(str, args), "--megamek-dir", _MEGAMEK[0]])
    return code, capsys.readouterr().out.strip().splitlines()[-1]


def test_check_results_and_exit_codes(reference, tmp_path, capsys):
    good = reference["cells"]["locust_bf2"][0]
    assert _main(capsys, "check", _mini_reference(reference, tmp_path)) == (0, "IDENTICAL")
    path = _mini_reference(reference, tmp_path, reward_hash="0" * 32)
    assert _main(capsys, "check", path) == (3, "games IDENTICAL, rewards differ (1 games)")
    code, last = _main(capsys, "check", path, "--accept-reward-change")
    assert code == 0 and last.startswith("games IDENTICAL, rewards differ (1 games): accepted")
    # a game that differs fails, whatever the rewards do, flag or not
    for rh in (good["reward_hash"], "0" * 32):
        path = _mini_reference(reference, tmp_path, hash="0" * 32, reward_hash=rh)
        assert _main(capsys, "check", path) == (1, "1 games differ")
        assert _main(capsys, "check", path, "--accept-reward-change") == (1, "1 games differ")
    # the pre-split format (one digest with the rewards folded in) is refused
    path = _mini_reference(reference, tmp_path)
    old = json.loads(path.read_text())
    del old["format"]
    path.write_text(json.dumps(old))
    assert _main(capsys, "check", path)[0] == 2


def test_record_rewards_rewrites_only_reward_digests(reference, tmp_path, capsys):
    good = reference["cells"]["locust_bf2"][0]
    path = _mini_reference(reference, tmp_path, reward_hash="0" * 32)
    code, _ = _main(capsys, "record-rewards", path)
    assert code == 0
    rec = json.loads(path.read_text())
    assert rec["cells"]["locust_bf2"] == [good] and rec["sim"] == reference["sim"]
    assert "rewards_sim" in rec and "rewards_git" in rec
    # a game that differs: refused, file untouched
    path = _mini_reference(reference, tmp_path, hash="0" * 32, reward_hash="0" * 32)
    before = path.read_text()
    assert _main(capsys, "record-rewards", path)[0] == 1
    assert path.read_text() == before


def test_replay_is_deterministic_and_hooks_are_removed(reference):
    import megamek_gym.sim.game_movement as gm
    before = gm.enumerate_moves
    a = _replay("preta_desert", reference, 1)
    b = _replay("preta_desert", reference, 1)
    assert a == b
    assert gm.enumerate_moves is before


def test_gate_notices_a_java_order_tie_break(reference, monkeypatch):
    """Princess's search: the Java HashMap order in which the accepted paths are
    read back (two nodes in one bucket the other way round)."""
    import megamek_gym.sim.princess_paths as pp
    monkeypatch.setattr(mv, "_pathfind", None)      # the Python body: its tie-breaks
    real = mv._java_node_order

    def swapped(nodes):
        order = real(nodes)
        return order[1::2] + order[0::2] if len(order) > 1 else order
    monkeypatch.setattr(mv, "_java_node_order", swapped)
    monkeypatch.setattr(pp, "_java_node_order", swapped)
    got = _replay("locust_bf2", reference, 1)
    assert got[0]["hash"] != reference["cells"]["locust_bf2"][0]["hash"]


# The output tie-break controls replay locust_bf2's second reference game (seed
# 1001): on the batch-1201 sim (39f3d84) the first game (seed 1000) has no walk /
# run output tie that decides a move, the flipped tie leaves it identical; seeds
# 1001 and 1003-1007 differ under it.
_TIE_GAME = 1


def test_gate_notices_an_output_tie_break(reference, monkeypatch):
    """The RL list (equal hexes and success probability: the later path wins)."""
    monkeypatch.setattr(mv, "_pathfind", None)
    monkeypatch.setattr(mv, "_is_better_output",
                        lambda hm, psr, ehm, epsr: hm > ehm if hm != ehm else psr >= epsr)
    got = _replay("locust_bf2", reference, 2)
    assert got[_TIE_GAME]["hash"] != reference["cells"]["locust_bf2"][_TIE_GAME]["hash"]


# The Python body's inlined java.util.PriorityQueue sifts (Princess's search):
# a copy of movement.py with one flipped, replayed in a subprocess on the copy
# (the inlined loops cannot be monkeypatched; the reference forms
# _java_pq_push / _java_pq_pop are not what the search runs)
PY_PERTURBATIONS = {
    # poll (siftDown) moving equal keys past the child
    "java_poll_sift": ("                    if xk <= c[0]:\n                        break\n",
                       "                    if xk < c[0]:\n                        break\n"),
    # offer (siftUp) moving an equal key past its parent
    "java_offer_sift": ("                        if xk >= e[0]:\n                            break\n",
                        "                        if xk > e[0]:\n                            break\n"),
}

_PY_REPLAY = ("import json, sys\n"
              "sys.path.insert(0, sys.argv[1])\n"
              "import game_hash as gh\n"
              "import megamek_gym.sim.movement as mv\n"
              "assert mv._pathfind is None and mv.__file__.startswith(sys.argv[3])\n"
              "print(json.dumps(gh.hash_cell(('locust_bf2', [int(sys.argv[4])], sys.argv[2]))[1]))\n")


@pytest.mark.parametrize("name", sorted(PY_PERTURBATIONS) + ["unperturbed"])
def test_gate_notices_a_python_sift_change(reference, tmp_path, name):
    """The copy replays the reference game unperturbed (the control), and
    differs with either sift flipped."""
    import os
    import shutil
    import subprocess
    old, new = PY_PERTURBATIONS.get(name, ("", ""))
    tree = tmp_path / "tree"
    shutil.copytree(ROOT / "megamek_gym", tree / "megamek_gym",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "configs", tree / "configs")      # the cells' configs
    (tree / "tools" / "validation").mkdir(parents=True)
    shutil.copy(ROOT / "tools" / "validation" / "game_hash.py",
                tree / "tools" / "validation" / "game_hash.py")
    f = tree / "megamek_gym" / "sim" / "movement.py"
    src = f.read_text()
    if old:
        assert src.count(old) == 1
        f.write_text(src.replace(old, new))
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEGAMEK_")}
    env.update(PYTHONPATH=str(tree), MEGAMEK_PURE_PYTHON_PATHFIND="1")
    ref = reference["cells"]["locust_bf2"][0]
    out = subprocess.run([sys.executable, "-c", _PY_REPLAY, str(tree / "tools" / "validation"),
                          _MEGAMEK[0], str(tree), str(ref["seed"])],
                         capture_output=True, text=True, cwd=tree, env=env, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.splitlines()[-1])
    assert (got[0]["hash"] == ref["hash"]) == (name == "unperturbed")


# The compiled form's tie-breaks: a copy of _pathfind.c with one flipped
C_PERTURBATIONS = {
    # java.util.PriorityQueue.poll sifting equal keys the other way
    "java_sift": ("        if (item.key <= c->key) break;\n",
                  "        if (item.key < c->key) break;\n"),
    # the walk / run output: a tie goes to the later path
    "output_tie": ("if (x->hm != y->hm ? x->hm > y->hm : x->psr > y->psr)",
                   "if (x->hm != y->hm ? x->hm > y->hm : x->psr >= y->psr)"),
}


@pytest.mark.parametrize("name", sorted(C_PERTURBATIONS))
def test_gate_notices_a_compiled_tie_break(reference, pathfind_module, pathfind_builder,
                                           monkeypatch, tmp_path, name):
    old, new = C_PERTURBATIONS[name]
    src = (ROOT / "megamek_gym" / "sim" / "_pathfind.c").read_text()
    assert src.count(old) == 1
    copy = tmp_path / "_pathfind_perturbed.c"
    copy.write_text(src.replace(old, new))
    perturbed = pathfind_builder(source=copy, tag=name)
    monkeypatch.setattr(mv, "_pathfind", perturbed)
    got = _replay("locust_bf2", reference, 2)
    assert got[_TIE_GAME]["hash"] != reference["cells"]["locust_bf2"][_TIE_GAME]["hash"]
    monkeypatch.setattr(mv, "_pathfind", pathfind_module)      # the real build: identical
    got = _replay("locust_bf2", reference, 2)
    assert got == reference["cells"]["locust_bf2"][:2]


# The compiled jump enumeration and move-dict output: a copy of _pathfind.c
# with one rule changed (cell whose first reference game shows it)
C_MOVE_PERTURBATIONS = {
    # a run move one hex longer than the walk move is dropped too
    "run_dedup": ("locust_woodland",
                  "if (walk && run && item_long(run, 1) <= item_long(walk, 1)) run = NULL;",
                  "if (walk && run && item_long(run, 1) <= item_long(walk, 1) + 1) run = NULL;"),
    # the stand-still's walk result is listed a second time
    "stand_still": ("locust_woodland",
                    "node == start && item_long(walk, 0) == 0) walk = NULL;",
                    "node == start && item_long(walk, 0) < 0) walk = NULL;"),
    # a landing hex needs no neighbour in the layer before it
    "jump_layer": ("jenner_desert",
                   "if (nx >= 0 && layer[nx * H + ny] == d - 1) found = 1;",
                   "if (nx >= 0) found = 1;"),
    # the farthest landing hexes are left out
    "jump_reach": ("jenner_desert",
                   "            int d = dist[x * H + y];\n            if (d == 0 || d > reach) continue;",
                   "            int d = dist[x * H + y];\n            if (d == 0 || d >= reach) continue;"),
}


@pytest.mark.parametrize("name", sorted(C_MOVE_PERTURBATIONS))
def test_gate_notices_a_compiled_move_list_change(reference, pathfind_module, pathfind_builder,
                                                  monkeypatch, tmp_path, name):
    cell, old, new = C_MOVE_PERTURBATIONS[name]
    src = (ROOT / "megamek_gym" / "sim" / "_pathfind.c").read_text()
    assert src.count(old) == 1
    copy = tmp_path / "_pathfind_perturbed.c"
    copy.write_text(src.replace(old, new))
    perturbed = pathfind_builder(source=copy, tag=name)
    monkeypatch.setattr(mv, "_pathfind", perturbed)
    got = _replay(cell, reference, 1)
    assert got[0]["hash"] != reference["cells"][cell][0]["hash"]
    monkeypatch.setattr(mv, "_pathfind", pathfind_module)      # the real build: identical
    got = _replay(cell, reference, 1)
    assert got[0]["hash"] == reference["cells"][cell][0]["hash"]

