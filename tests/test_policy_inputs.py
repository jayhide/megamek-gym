"""A trained policy's input rebuilt from Java's observation format (T-083).

To play a checkpoint against the real Java Princess, the network's input is
built from Java's observation: the state is rebuilt as a sim ``Game``
(``tests/sim_validation/policy_inputs.py``) and the sim's own observation code
encodes it. Two checks, no JVM:

* **Round trip on sim games.** Every decision of seeded sim games is exported
  in Java's observation format (only the fields Java's ``ObservationBuilder``
  writes, with its sentinels and a roll log reduced to what the rebuild reads),
  rebuilt and encoded; the network input (every base feature and board
  channel, the reach and known-reply blocks included), the action masks and
  the (hex, facing) -> move lookup must equal the live env's, bit for bit.
  The games cover what Java's record does not carry directly and the rebuild
  reads from elsewhere (``COVERAGE``): a get-up attempt this round and a fall
  this round of the unit that moved first (roll log), a limb blown off this
  phase (roll log), jump jets lost (critical-slot table) and hit this phase
  (``mp_jump``), a location destroyed this phase (ARMOR_DOOMED), a moves-second
  decision (the known-reply planes at the enemy's hex).
* **Stored Java states.** The checked-in Java move states of the open boards
  (Woodland, Desert Mountain 2; ``java_corpus_states.json.gz``) are rebuilt and
  their action mask, the end state and piloting odds of every (hex, facing)
  both lists hold, and the units' MP compared with Java's own list
  (``policy_inputs.java_side_check``). A state that disagrees must be one the
  corpus's own legal-move comparator flags (``corpus.compare_moves``): the
  rebuild adds no difference of its own.

Entry: docs/experiments/2026-12-17-checkpoint-parity.md.
"""
from __future__ import annotations

import random
import warnings
from collections import Counter

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from tests.sim_validation import policy_inputs as P

WOODLAND = "Map Set 6/16x17 Woodland"
#: attacker movement modifier by movement type, written out (sprint: 4 = cannot fire)
ATTACKER_MOD = {"none": 0, "walk": 1, "run": 2, "jump": 3, "skid": 3, "sprint": 4}
DESERT = "Map Set 3/16x17 Desert Mountain 2"

#: (unit, board, block keys, episode seeds): the configs of the checkpoints the
#: pilot can play (reach; reach + known reply, zero fill), on the units whose
#: records carry what the rebuild must get right: the Trebuchet's SRM bins,
#: the Preta's AMS and double sinks, the Jenner's and UrbanMech's jump jets
CASES = [
    ("Trebuchet TBT-5S", DESERT, "kzero", range(1, 9)),
    ("Hunchback HBK-4G", DESERT, "kzero", range(1, 9)),
    ("Preta C-PRT-O Invictus", WOODLAND, "kzero", range(1, 7)),
    # episodes 8-15 since t079-fire-gate (Princess's line on the Woodland flip pairs
    # takes Java's side: 3-10 no longer hit a jump jet in the opponent's phase);
    # 3-10 since T-880 (Java's deployment facings and initiative roll); 1-8 before
    ("Jenner JR7-D", WOODLAND, "reach", range(8, 16)),
    ("UrbanMech UM-R60", WOODLAND, "reach", range(1, 7)),
    ("Locust LCT-1V", WOODLAND, "kzero", range(1, 5)),
]


def _config(unit: str, board: str, blocks: str) -> MegaMekConfig:
    kw = dict(rl_unit=unit, opponent_unit=unit, board=board, backend="sim",
              randomize_start=True, max_game_rounds=40, enemy_reach_channels=True)
    if blocks == "kzero":
        kw.update(known_reply_channels=True, known_reply_fill="zero")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MegaMekConfig(**kw)


def _coverage(game, od: dict) -> Counter:
    """The states of one decision the rebuild reads from outside the unit record."""
    c = Counter()
    c["moves_second"] += not od["rl_moves_first"]
    for u in game.opp_units:
        c["standup_this_round"] += u.standup_attempts > 0
        c["fell_this_round"] += bool(u.fell)
        c["blown_off_this_phase"] += bool(u.blown_off_this_phase)
        c["doomed_location"] += bool(u.locs_lost_this_phase)
        c["jets_hit_this_phase"] += bool(u.jets_hit_this_phase)
    for u in (game.rl_unit, *game.opp_units):
        c["jets_lost"] += any(v < u.template.jump_jet_locations.get(k, 0)
                              for k, v in u.jump_jets_remaining.items())
        c["location_destroyed"] += any(u.loc_destroyed)
    return c


def round_trip(cfg: MegaMekConfig, seeds, policy_seed: int = 0):
    """Play the episodes *seeds* (eval's episode-streams seeding) with a
    seeded random policy; at every decision rebuild the export and compare.
    Returns (decisions, mismatches, coverage)."""
    import eval as E
    env = MegaMekSimEnv(config=cfg)
    segs = P.input_segments(cfg, env.board_width, env.board_height)
    rng = random.Random(policy_seed)
    n, bad, cov = 0, [], Counter()
    for k in seeds:
        obs, info = E.reset_episode(env, 1, k, E.EPISODE_STREAMS)
        done = False
        while not done:
            game, od = env._game, env._last_raw_obs
            jobs = P.export_java_obs(game, od)
            g2, od2 = P.rebuilt_observation(jobs, game._pristine_board, cfg)
            enc = P.encode(env, g2, od2)
            diff = P.compare_inputs(obs, enc.obs, segs)
            masks = P.compare_masks(info["action_mask"], enc.masks)
            if diff or masks or enc.lookup != env._hex_move_lookup:
                bad.append((k, od["round"], diff, masks))
            cov += _coverage(game, od)
            n += 1
            key = rng.choice(sorted(enc.lookup))
            action = np.array([key[1] * env.board_width + key[0], key[2]])
            obs, _, te, tr, info = env.step(action)
            done = te or tr
    return n, bad, cov


#: what the round trip must have met across CASES (each at least once); the
#: rarer damage-this-phase states are injected (test_damage_this_phase)
COVERAGE = ("moves_second", "standup_this_round", "fell_this_round", "jets_hit_this_phase",
            "jets_lost", "location_destroyed")


def test_round_trip_is_exact():
    total = Counter()
    for unit, board, blocks, seeds in CASES:
        n, bad, cov = round_trip(_config(unit, board, blocks), seeds)
        assert n > 0
        assert not bad, f"{unit} {board} {blocks}: {len(bad)} of {n} decisions differ: {bad[:3]}"
        total += cov
    missing = [c for c in COVERAGE if not total[c]]
    assert not missing, f"the games no longer reach {missing}: {dict(total)}"


def _moves_second_decision(cfg, episode: int):
    """A sim env at its first decision on which the opponent has already moved."""
    import eval as E
    env = MegaMekSimEnv(config=cfg)
    obs, info = E.reset_episode(env, 1, episode, E.EPISODE_STREAMS)
    while env._last_raw_obs["rl_moves_first"]:
        key = sorted(env._hex_move_lookup)[0]
        obs, _, te, tr, info = env.step(np.array([key[1] * env.board_width + key[0], key[2]]))
        assert not (te or tr)
    return env


@pytest.mark.parametrize("unit,loss", [
    ("Jenner JR7-D", "blow_off_RA"),       # a limb blown off this phase (a fall's critical 12)
    ("Jenner JR7-D", "destroy_LT"),        # a side torso lost: its jets hit, its arm blown off
    ("UrbanMech UM-R60", "destroy_RL"),    # a leg lost: its jets, doomed structure
    ("UrbanMech UM-R60", "blow_off_RA"),   # the AC/10's arm: a missing weapon
    ("Jenner JR7-D", "jet_crit"),          # one jet hit by a critical (operable this phase)
])
def test_damage_this_phase(unit, loss):
    """The opponent, having moved first, lost something in its own move this
    round (a fall): the state Java shows as ARMOR_DOOMED, a roll-log critical
    record and a jump MP that still counts the jets hit. Injected on a live
    decision (the rule's own functions), then exported, rebuilt and compared."""
    from megamek_gym.sim import firing
    from megamek_gym.sim.unit import Location
    cfg = _config(unit, WOODLAND, "reach")
    env = _moves_second_decision(cfg, 3)
    game = env._game
    opp = game.opp_unit
    if loss.startswith("blow_off"):
        loc = Location[loss[-2:]]
        opp.loc_destroyed[loc] = True
        opp.blown_off_this_phase.add(loc)
        opp.blown_off_locs.add(loc)
        firing._destroy_location(opp, loc)
    elif loss.startswith("destroy"):
        loc = Location[loss[-2:]]
        opp.loc_destroyed[loc] = True
        firing._destroy_location(opp, loc)
    else:
        loc = next(k for k, v in opp.jump_jets_remaining.items() if v)
        opp.jump_jets_remaining[loc] -= 1
        opp.jets_hit_this_phase[loc] = 1
    opp.pending_psrs = []
    od = game._build_observation()
    live = env.encode_game(game, od)
    jobs = P.export_java_obs(game, od)
    g2, od2 = P.rebuilt_observation(jobs, game._pristine_board, cfg)
    enc = P.encode(env, g2, od2)
    segs = P.input_segments(cfg, env.board_width, env.board_height)
    assert P.compare_inputs(live.obs, enc.obs, segs) == {}
    assert P.compare_masks(live.masks, enc.masks) == []
    assert enc.lookup == live.lookup
    # the rebuilt opponent carries the state the input reads
    assert g2.opp_unit.jump_mp == opp.jump_mp
    assert g2.opp_unit.blown_off_locs == opp.blown_off_locs
    assert g2.opp_unit.weapon_destroyed == opp.weapon_destroyed


def test_input_segments_cover_the_input():
    """Every value of the flat input has exactly one name."""
    cfg = _config("Trebuchet TBT-5S", DESERT, "kzero")
    env = MegaMekSimEnv(config=cfg)
    segs = P.input_segments(cfg, env.board_width, env.board_height)
    ends = [s for _, s, _ in segs][1:] + [segs[-1][2]]
    assert segs[0][1] == 0 and all(e == s for (_, _, e), s in zip(segs, ends[:-1]))
    assert segs[-1][2] == env.observation_space.shape[0]
    assert len({n for n, _, _ in segs}) == len(segs)


def _blocks_config(unit="UrbanMech UM-R60", board=WOODLAND) -> MegaMekConfig:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MegaMekConfig(rl_unit=unit, opponent_unit=unit, board=board,
                             randomize_start=True, max_game_rounds=40, enemy_reach_channels=True,
                             known_reply_channels=True, known_reply_flag=True, contact_counter_channel=True,
                             unit_state_channels=True, dest_move_channels=True)


def _named_planes_match(env, game, od, obs, lookup, segs) -> tuple[list[str], set[str]]:
    """Each named plane of the known flag, the contact counter and the two D-010 blocks
    against its fact read from the game (written out here, not through the names):
    (differences, names seen nonzero)."""
    from megamek_gym.observation import dest_move_values, unit_state_facts
    from megamek_gym.sim.firing import target_movement_modifier, target_movement_type_modifier
    W = env.board_width
    seg = {n: obs[a:b] for n, a, b in segs}
    rl, opp = game.rl_unit, game.opp_units[0]
    recs = {u["id"]: u for u in od["units"]}
    moves_first = bool(od.get("rl_moves_first", False))
    want: dict[str, float] = {"contact_counter": min(env._no_contact_rounds, 10) / 10}
    for slot, u in (("rl", rl), ("enemy1", opp)):
        alive = not u.destroyed
        want[f"unit_state.{slot}.dry_share"] = unit_state_facts(recs[u.entity_id])[0] if alive else 0.0
        want[f"unit_state.{slot}.pilot_hits"] = min(u.pilot_hits, 6) / 6 if alive else 0.0
        want[f"unit_state.{slot}.immobile"] = float(alive and (u.shutdown or u.unconscious))
    for k in ("dry_share", "pilot_hits", "immobile", "moved", "tmm", "attacker_mod"):
        want[f"unit_state.enemy2.{k}"] = 0.0
    shown = not moves_first and not opp.destroyed
    mt, h = opp.movement_type, opp.moved_hexes
    tmm = 0 if (mt == "none" and h <= 0) else target_movement_modifier(h, mt == "jump") + target_movement_type_modifier(mt)
    want["unit_state.enemy1.moved"] = float(shown)
    want["unit_state.enemy1.tmm"] = min(tmm, 6) / 6 if shown else 0.0
    want["unit_state.enemy1.attacker_mod"] = ATTACKER_MOD[mt] / 4 if shown else 0.0
    bad, nonzero = [], set()
    for name, v in want.items():
        if not np.allclose(seg[name], v, atol=1e-6):
            bad.append(f"{name}: {seg[name].max()} != {v}")
        if v:
            nonzero.add(name)
    dests = dest_move_values(od["legal_moves"], lookup, recs[rl.entity_id])
    flag = seg["known_reply.flag"]
    # known: the enemy has no move left before the firing phase (moved already, or immobile)
    known = not moves_first or opp.shutdown or opp.unconscious
    for (x, y), vals in dests.items():
        i = y * W + x
        if flag[i] != float(known):
            bad.append(f"known_reply.flag at {(x, y)}: {flag[i]}")
        for name, v in zip(("dest_move.tmm", "dest_move.attacker_mod", "dest_move.fall_risk"), vals):
            if abs(seg[name][i] - v) > 1e-6:
                bad.append(f"{name} at {(x, y)}: {seg[name][i]} != {v}")
            if v:
                nonzero.add(name)
    if dests and known:
        nonzero.add("known_reply.flag")
    return bad, nonzero


def test_input_segments_name_the_new_planes():
    """The names ``input_segments`` gives the known flag, the contact counter and the D-010
    unit-state / destination-move planes are the planes' own: each named plane equals its
    fact read from the game, on random UrbanMech Woodland play (dry weapons, pilot hits,
    the enemy's move) and on an injected immobile enemy and immobile RL unit (a swap of
    two names is a difference once both planes have been nonzero)."""
    bad, nonzero = [], set()
    # the Jenner on BattleForce 2: destinations with a fall risk (none on Woodland's UrbanMech)
    for cfg, seeds in ((_blocks_config("Jenner JR7-D", "Map Set 6/16x17 BattleForce 2"), range(1, 3)),
                       (_blocks_config(), range(1, 7))):
        env = MegaMekSimEnv(config=cfg)
        segs = P.input_segments(cfg, env.board_width, env.board_height)
        assert segs[-1][2] == env.observation_space.shape[0]
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            rng = random.Random(seed)
            done = False
            while not done:
                b, nz = _named_planes_match(env, env._game, env._last_raw_obs, obs, env._hex_move_lookup,
                                            segs)
                bad += b
                nonzero |= nz
                key = rng.choice(sorted(env._hex_move_lookup))
                obs, _, te, tr, _ = env.step(np.array([key[1] * env.board_width + key[0], key[2]]))
                done = te or tr
    env.reset(seed=3)
    game = env._game
    for unit in (game.opp_units[0], game.rl_unit):
        unit.unconscious = True
        od = game._build_observation()
        enc = env.encode_game(game, od)
        b, nz = _named_planes_match(env, game, od, enc.obs, enc.lookup, segs)
        bad += b
        nonzero |= nz
        unit.unconscious = False
    assert not bad, bad[:6]
    need = {"contact_counter", "known_reply.flag", "dest_move.tmm", "dest_move.attacker_mod",
            "dest_move.fall_risk", "unit_state.enemy1.moved", "unit_state.enemy1.tmm",
            "unit_state.enemy1.attacker_mod", "unit_state.rl.immobile", "unit_state.enemy1.immobile",
            "unit_state.rl.dry_share", "unit_state.enemy1.dry_share",
            "unit_state.rl.pilot_hits", "unit_state.enemy1.pilot_hits"}
    assert need <= nonzero, need - nonzero


def _fixture_move_states():
    from tests.sim_validation import corpus as C
    if not C.FIXTURE.exists():
        pytest.skip("java_corpus_states fixture missing")
    states = C.load_fixture()["states"]
    return [s for s in states if s["k"] == "move" and s["board"] in (WOODLAND, DESERT)]


def test_stored_java_states():
    from tests.sim_validation import corpus as C
    try:
        boards = {b: C.board_for(b) for b in (WOODLAND, DESERT)}
    except (OSError, FileNotFoundError):
        pytest.skip("megamek board files missing")
    cfg = _config("Trebuchet TBT-5S", WOODLAND, "kzero")
    env = MegaMekSimEnv(config=cfg)
    checked = flagged = 0
    for st in _fixture_move_states():
        o = {"units": st["units"], "moves": st["moves"], "active": st["active"]}
        if len({u["owner"] for u in o["units"]}) < 2:
            continue
        me = next(u for u in o["units"] if u["id"] == o["active"])
        if me.get("mp_used", 0) > 0:
            continue            # a continued turn: the sim never asks the policy there
        jobs = P.jobs_from_corpus(o)
        game, od = P.rebuilt_observation(jobs, boards[st["board"]], cfg)
        enc = P.encode(env, game, od)
        r = P.java_side_check(jobs, game, od, enc, cfg.jump_mode)
        checked += 1
        if any(r[k] for k in ("java_only", "sim_only", "mask", "end_state", "success_prob", "mp")):
            flagged += 1
            cm = C.compare_moves({**o, "active_entity_id": o["active"]}, boards[st["board"]])
            assert cm["sim_only"] or cm["java_only"] or cm["prob_diff"], (
                f"{st['g']} obs {st['i']}: the rebuild disagrees with Java where the corpus "
                f"comparator does not: { {k: r[k] for k in ('java_only', 'sim_only', 'end_state', 'success_prob', 'mp')} }")
    print(f"stored Java states: {checked} checked, {flagged} with a legal-list difference")
    assert checked > 100, checked
