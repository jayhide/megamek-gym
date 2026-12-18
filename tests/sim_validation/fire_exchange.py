"""Weapon-fire resolution of a whole firing phase against Java, dice replayed.

Java side: dual-bot duels in which both units hold their hex and fire with
Princess's fire control (``firing_strategy="princess"``), pinned seeds. The
observation after a firing phase carries that phase's roll log: every attack
that hit (to-hit number and roll, missiles), every hit-location roll and every
critical-hit roll with the slots it destroyed.

Sim side: both units are rebuilt as they stood when the phase began, put into
a ``Game`` and ``Game._resolve_firing()`` runs on Java's own dice — to-hit
rolls by weapon, hit locations in order per target, critical rolls per target
and location, critical slots by name. What must then be equal, exactly:

* the to-hit number of every attack Java reports,
* the (weapon, location, to-hit number) of every shot each unit declared,
  hits and misses (T-017, ``java_declared``: Java's roll log records no
  ordinary miss, so Java's side is the firing report's plan and weapon
  telemetry); a phase in which every shot missed is replayed as well,
* the location of every hit and the number of missiles of every salvo,
* armor and internal structure of every location of both units, the shots
  left in every ammunition bin and the destroyed weapons,
* which unit is destroyed,
* that every recorded roll was used and no roll was made that Java did not
  make,
* the order in which the two units' attacks are resolved (the unit that moved
  first: firing turns follow initiative).

That is the simultaneity rule end to end: a unit destroyed by the volley that
resolves first, or stripped of a weapon by it, still lands everything it
declared, and its last round is already out of the bin when the bin is hit.

An ammunition explosion is replayed like any other damage: its pilot rolls,
its critical rolls (every record Java wrote inside it, in order:
``_next_crit_record``) and the unit's state after.

Not compared (and why): a unit Java reports with a fall or an ammunition
cook-off before the next observation (damage outside weapon fire) is compared
on ``destroyed`` only. Units that
moved while prone are not rebuilt in the final round (no firing report tells
whether they stood).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

from megamek_gym.sim import crew as crew_rules
from megamek_gym.sim import firing, game_combat
from megamek_gym.sim.game import Game
from megamek_gym.sim.game_psr import AUTOMATIC_PILOT_VALUE, assemble_pending_psrs
from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE
from megamek_gym.sim.los import _degree
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.fire_plan import _apply_fire_state, trace_unit_names
from tests.sim_validation.reconstruct import (SKID_KINDS, compared_armor, physical_phase_attacks,
                                              reconstruct_unit)
from tests.sim_validation.test_unit_template import _java_slot_label, _sim_slot_label

HBK, PRETA, TBT, JR7D = ("Hunchback HBK-4G", "Preta C-PRT-O Invictus",
                         "Trebuchet TBT-5S", "Jenner JR7-D")
LCT = "Locust LCT-1V"

_ALL = ("HD", "CT", "LT", "RT", "LA", "RA", "LL", "RL")
# No armor anywhere and little structure in the torsos: every hit goes
# internal, most rounds end with a unit destroyed.
GLASS = {"armor": {k: 0 for k in _ALL}, "internal": {"CT": 3, "LT": 2, "RT": 2}}
# Two points of armor everywhere: several rounds of critical hits, lost
# weapons and locations before a unit goes.
THIN = {"armor": {k: 2 for k in _ALL}}
# A Hunchback that cannot shoot back, both AC/20 bins dry, no armor on its left
# side (the critical-transfer fixtures).
BARE_SIDES = {"armor": {"LT": 0, "RT": 0}}
DRY_LEFT = {"ammo": [0, 0], "weapons_destroyed": [0, 1, 2, 3],
            "armor": {"LT": 0, "LA": 0, "LL": 0}}
# Piloting-roll fixtures (TestPilotingRolls): no armor on the legs (and the
# center torso), so critical hits land on the gyro and the leg actuators and
# the phase ends with piloting rolls; CT3 keeps 3 points on the center torso so
# the duel lasts and earlier phases' slots appear in the base roll.
BARE_LEGS_CT = {"armor": {"CT": 0, "RL": 0, "LL": 0}}
CT3 = {"armor": {"RL": 0, "LL": 0, "CT": 3}}
# No head armor (head-blown-off fixtures, T-204)
NO_HEAD_ARMOR = {"armor": {"HD": 0}}
# Ammunition explosion fixtures: a Hunchback (Java weapon indices 0-3) with a
# one-round AC/20 bin and a dry one, a Preta (0 and 2: its PPCs; the AMS kept)
# with a full AMS bin; both with a bare left torso
ONE_ROUND_BIN = {"armor": {"LT": 0}, "weapons_destroyed": [0, 1, 2, 3], "ammo": [1, 0]}
PRETA_BARE_BIN = {"armor": {"LT": 0}, "weapons_destroyed": [0, 2]}

# Slots destroyed in an earlier phase, injected on the server's copy
# (psr_ct3_trebuchet_gyro)
_EARLIER_PHASE_CRITS = {"crit_state": {"gyro_hits": 1, "right_leg": {"upper_leg_hits": 1},
                                       "left_leg": {"foot_hits": 1}},
                        "crit_state_on_server": True}

# name -> duel. ``seed`` is pinned: dual-bot games replay exactly (seeds chosen
# 2026-11-25 from 56 games, all of which replay without a difference).
FIRE_EXCHANGE_FIXTURES = {
    # Round 1, both Hunchbacks destroyed: the one hit first lands 3 attacks
    # afterwards, 2 of them with weapons the first volley destroyed.
    "exchange_glass_hunchback": dict(rl=HBK, opp=HBK, seed=1, dist=3, rounds=6,
                                     state=(GLASS, GLASS)),
    # Mutual kill with SRM salvos, a through-armor critical, a leg blown off.
    "exchange_glass_trebuchet": dict(rl=TBT, opp=TBT, seed=1, dist=3, rounds=6,
                                     state=(GLASS, GLASS)),
    # Both AC/20 bins of a Hunchback go off, one inside the other's blast.
    "exchange_thin_hunchback": dict(rl=HBK, opp=HBK, seed=2, dist=3, rounds=10,
                                    state=(THIN, THIN)),
    # Three rounds: weapons lost to critical hits still firing that phase.
    "exchange_thin_trebuchet": dict(rl=TBT, opp=TBT, seed=7, dist=3, rounds=10,
                                    state=(THIN, THIN)),
    # SRM 6 salvos into an anti-missile system, 10 rounds, partial cover
    # (leg hits on the cover), through-armor criticals.
    "exchange_preta_trebuchet": dict(rl=PRETA, opp=TBT, seed=1, dist=5, rounds=12,
                                     state=({}, {})),
    # ... and rounds in which both salvos hit: the AMS takes one.
    "exchange_preta_trebuchet_b": dict(rl=PRETA, opp=TBT, seed=3, dist=5, rounds=12,
                                       state=({}, {})),
    "exchange_thin_preta_jenner": dict(rl=PRETA, opp=JR7D, seed=2, dist=3, rounds=10,
                                       state=(THIN, THIN)),
    # A Jenner knocked down and turned: hits from its left side.
    "exchange_jenner_trebuchet": dict(rl=JR7D, opp=TBT, seed=1, dist=3, rounds=12,
                                      state=({}, {})),
    # Critical hits that move inward (Java Entity.canTransferCriticalSlots).
    # The Hunchback's left torso holds two ammunition slots and nothing else;
    # the bins are dry, so a critical hit on one destroys the slot and no more.
    # It stands with its left side to the attacker, no armor on that side.
    # Locust: on the old Java's dice both slots went in round 2 (roll 11), then
    # three rolls on the left torso in rounds 3-5 landed in the center torso.
    # On the new Java's dice (seed 1) one transfer, in round 4; the duel stays
    # as replay coverage, TestCriticalTransfer reads the ``_slots`` duels below.
    "exchange_crit_transfer_locust": dict(rl=LCT, opp=HBK, seed=1, dist=2, rounds=14,
                                          state=({}, DRY_LEFT), facings={1: 2}),
    # Jenner: on the old Java's dice, round 1, a roll of 12 on the left torso
    # (3 hits) had two slots to hit and lost the third; a later roll of 8 on it
    # *in the same phase* was lost as well (the slots are hit, not yet
    # destroyed: no transfer); round 3 a roll of 10 landed in the center
    # torso. Replay coverage now, as the Locust's above.
    "exchange_crit_transfer_jenner": dict(rl=JR7D, opp=HBK, seed=43, dist=2, rounds=12,
                                          state=({}, DRY_LEFT), facings={1: 2}),
    # A Locust has no critical slot in either side torso: every critical hit
    # rolled there is the center torso's from the first round on. Two Locusts
    # without side-torso armor: four such rolls in three rounds, two of them
    # in one phase (medium laser, medium laser, engine, engine twice). Seed 100
    # since 2026-12-16 (was 11; seeds 1-160 on the new Java, the only one with
    # four transfers in three phases; seed-repins entry).
    "exchange_crit_transfer_bare_locusts": dict(rl=LCT, opp=LCT, seed=100, dist=2, rounds=10,
                                                state=(BARE_SIDES, BARE_SIDES), port=83),
    # End-of-phase piloting rolls: the triggers the sim's firing path queues on
    # Java's dice and their assembled target (2026-11-26; seeds from the 24 of
    # 30 collected duels that compared, 6 dropped because injected crit_state
    # exists only on the RL client's copy; every one of the 24 compares without
    # a difference; the roll loop itself is stubbed, _compare_phase_psrs): the
    # base roll counts destroyed slots only (a slot hit this phase is in its
    # trigger, not in the base), a leg blown off this phase adds its missing
    # hip (+2), a second gyro hit makes the base automatic at once.
    # Round 1: RL blown off (base 5 + 2 + leg destroyed), a gyro hit with 20+.
    "psr_bare_trebuchet": dict(rl=TBT, opp=TBT, seed=1, dist=3, rounds=10,
                               state=(BARE_LEGS_CT, BARE_LEGS_CT), port=131),
    # A gyro hit and a gyro destroyed (automatic base), leg actuators.
    "psr_bare_trebuchet_b": dict(rl=TBT, opp=TBT, seed=3, dist=3, rounds=10,
                                 state=(BARE_LEGS_CT, BARE_LEGS_CT), port=132),
    # Six phases: lower leg and foot actuators destroyed earlier in the base.
    "psr_ct3_trebuchet": dict(rl=TBT, opp=TBT, seed=2, dist=6, rounds=12,
                              state=(CT3, CT3), port=133),
    # Upper leg actuators of both legs in the base, a hip hit, two triggers.
    "psr_ct3_trebuchet_b": dict(rl=TBT, opp=TBT, seed=4, dist=6, rounds=12,
                                state=(CT3, CT3), port=134),
    # A gyro hit from an earlier phase in the base (+3), and a new one.
    "psr_ct3_trebuchet_c": dict(rl=TBT, opp=TBT, seed=6, dist=6, rounds=12,
                                state=(CT3, CT3), port=135),
    "psr_ct3_trebuchet_d": dict(rl=TBT, opp=TBT, seed=8, dist=6, rounds=12,
                                state=(CT3, CT3), port=136),
    # Hunchbacks: a hip hit with leg actuators and 20+ damage in one phase.
    "psr_ct3_hunchback": dict(rl=HBK, opp=HBK, seed=2, dist=6, rounds=12,
                              state=(CT3, CT3), port=137),
    # A head blown off by a critical roll of 12 (T-204; Java
    # TWGameManager.criticalEntity, ``destroyLocation(HD, true)``): no head
    # armor, so an SRM missile on the head reaches its structure and earns a
    # critical roll. Seeds from a search of 69 duels (2026-12-15; 4 had a 12
    # on a head, the other two end in a phase the replay skips or repeat these).
    # Round 1: unit 1's head goes. Seed 28 since 2026-12-16 (was 38; seeds 1-40
    # on the new Java, the first with a 12 on a head the replay compares; seed-repins entry).
    "exchange_head_blown_off": dict(rl=TBT, opp=TBT, seed=28, dist=3, rounds=12,
                                    state=(NO_HEAD_ARMOR, NO_HEAD_ARMOR), port=84),
    # Round 1: unit 1's head goes in the phase unit 2's head takes a cockpit
    # hit. Seed 61 since 2026-12-16 (was 57, where unit 2's head went in round 2
    # with a life support hit on unit 1's; seeds 1-120 on the new Java: 28, 29,
    # 61, 102 roll a 12 on a head, 29 and 102 end destroyed-only; seed-repins entry).
    "exchange_head_blown_off_b": dict(rl=TBT, opp=TBT, seed=61, dist=3, rounds=12,
                                      state=(NO_HEAD_ARMOR, NO_HEAD_ARMOR), port=85),
    # Ammunition explosions that stop short of destroying everything inward
    # (T-011: firing.apply_damage(.., ammo_explosion=True); seeds from a search
    # of 12 and 24 duels, 2026-12-15). A Hunchback without weapons, left torso
    # bare and turned to the attacker (a Hunchback without its AC/20), one round
    # in its first AC/20 bin, the second dry: round 1, a medium laser leaves
    # the left torso 7 of 12 structure, its critical roll (10) sets off the bin
    # (20): 7 there, 13 into the center torso's structure (16 -> 3) past its 26
    # points of armor, which stay (TWDamageManager.java:3342); a critical roll
    # in each; the pilot ejects. Five of the twelve duels do not replay: the
    # critical records name both bins alike (T-243). Seed 24 since 2026-12-16
    # (was 7; on the new Java the first of seeds 1-40 with this explosion; 18 of
    # the 40 stop on T-243; seed-repins entry).
    "exchange_one_round_bin": dict(rl=HBK, opp=HBK, seed=24, dist=3, rounds=12,
                                   state=({"weapons_destroyed": [2]}, ONE_ROUND_BIN),
                                   facings={1: 2}, port=86),
    # A Preta without weapons, left torso bare and turned to the attacker (a
    # Preta), its AMS bin full (24) behind CASE: round 1, a light PPC (5)
    # leaves the left torso 6 of 11 structure, its critical roll (9) sets off
    # the bin: 6 there, CASE holds the other 18 (:1098-1107; the center torso
    # untouched), the pilot takes two hits and stays (no automatic ejection);
    # with the snub-nose PPC's 10 on the right torso the phase has 5 + 10 + the
    # explosion's 6 = 21: Java's "20+ damage" roll (:933, 1009).
    # Seed 50 since 2026-12-16 (was 2; seeds 1-160 on the new Java: 50, 56, 66,
    # 119, 125 meet the test; the round and the numbers above are seed 2's; seed-repins entry).
    "exchange_preta_case": dict(rl=PRETA, opp=PRETA, seed=50, dist=3, rounds=12,
                                state=({}, PRETA_BARE_BIN), facings={1: 2}, port=87),
    # Damage from an earlier phase injected instead of waited for (T-435; the
    # new Java's dice reach neither of the next two in seeds 1-200; the base
    # leg actuators of TestPilotingRolls in none of the 22 pinned duels):
    # ``crit_state`` slots marked destroyed on the
    # server's copy (``crit_state_on_server``; ``slots`` needs megamek branch
    # ``rl-crit-slot-inject``). Validation-coverage-floors entry, 2026-12-16.
    # The Hunchback's two left-torso ammunition slots destroyed before round
    # 1, a Locust firing machine guns only (2 points a hit, so the torso takes
    # many rolls before it goes): rolls on the left torso in rounds 4, 7 and
    # 10 land in the center torso (seeds 1-24: 4, 6, 8 have three phases).
    "exchange_crit_transfer_locust_slots": dict(
        rl=LCT, opp=HBK, seed=8, dist=2, rounds=14,
        state=({"weapons_destroyed": [0]},
               {**DRY_LEFT, "crit_state": {"slots": {"LT": [0, 1]}}, "crit_state_on_server": True}),
        facings={1: 2}, port=192),
    # One of the two slots destroyed before round 1: in round 2 a roll of 11
    # (two hits) takes the other and loses its second hit, a roll of 9 later
    # in the phase finds no slot and stays (the slot is hit, not destroyed);
    # in round 5 a roll of 9 lands in the center torso (seeds 1-32: 15 only).
    "exchange_crit_transfer_jenner_slot": dict(
        rl=JR7D, opp=HBK, seed=15, dist=2, rounds=12,
        state=({}, {**DRY_LEFT, "crit_state": {"slots": {"LT": [0]}}, "crit_state_on_server": True}),
        facings={1: 2}, port=193),
    # CT3 with a gyro hit, an upper leg actuator (right) and a foot actuator
    # (left) from an earlier phase on both units: Java's base roll carries
    # "gyro 1 damaged" (+3; upstream dc6418ad45's text, "Gyro damaged" before)
    # and the two actuators, the sim's base must equal it (seeds 1-16: 2, 5, 7,
    # 8, 9, 11, 13, 14, 16 roll with them; 2 has the longest duel, 52 declared shots).
    "psr_ct3_trebuchet_gyro": dict(
        rl=TBT, opp=TBT, seed=2, dist=6, rounds=12,
        state=({**CT3, **_EARLIER_PHASE_CRITS}, {**CT3, **_EARLIER_PHASE_CRITS}),
        port=194),
    # A plan Princess would not fire: at 3 hexes the opponent Locust (medium
    # laser and one machine gun destroyed: Java's weapon indices, machine guns
    # 0 and 1, medium laser 2) has one machine gun at long range, to-hit 8,
    # expected damage 0.83 < 1.0 (firing.MIN_USEFUL_FIRING_DAMAGE). Princess
    # spots instead (Princess.java:2051-2061); Java's dual-bot opponent is an RL
    # client firing through PrincessFireProxy, which declares it. The RL Locust
    # keeps both machine guns (1.66: a plan either side fires), so the duel
    # lasts and only owner 1's plans are trivial (seed 1: 9 phases).
    # TestTrivialPlan; docs/experiments/2026-12-18-t1001-corner-start.md.
    "exchange_trivial_plan_locust": dict(
        rl=LCT, opp=LCT, seed=1, dist=3, rounds=10,
        state=({"weapons_destroyed": [2]}, {"weapons_destroyed": [0, 2]}), port=195),
}


def collect_fire_exchange_trace(megamek_dir: str, port: int, rl: str, opp: str,
                                seed: int, dist: int, rounds: int, state: tuple,
                                facings: dict[int, int] | None = None):
    """One dual-bot hold duel for the exchange replay (see module docstring).
    ``facings``: owner -> facing held instead of facing the enemy."""
    from tests.sim_validation.dual_collector import (
        collect_dual_game_trace, make_hold_action,
    )
    ents = [dict(owner=o, **s) for o, s in enumerate(state) if s]
    return collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=rounds,
        rl_unit=rl, opponent_unit=opp,
        rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 8 + dist),
        firing_strategy="princess", action_fn=make_hold_action(facings), rng_seed=seed,
        initial_state={"entities": ents} if ents else None,
    )



# Hit-table boundaries (Java ``Entity.sideTable``): the attack comes in exactly
# 90 / 150 / 210 / 270 degrees off the target's facing, which is always a line
# that runs between two hexes, and the defender's side of that line
# (``LosEffects.dividedLeftBetter``) picks the table. name -> (attacker hex,
# target hex) on Woodland; the comment gives what is on the line and the side
# the sim calls better (1 left, 0 right, 2 neither). The target turns through
# the four facings that put the attacker on a boundary, one per round.
BOUNDARY_FIXTURES = {
    # woods on one side of the line only
    "boundary_woods_left": ((0, 9), (1, 10)),      # 1
    "boundary_woods_right": ((0, 5), (2, 5)),      # 0
    # a hex one level above the target on one side (the target's partial
    # cover: it blocks the line as sideTable draws it, to the hex floor)
    "boundary_hill_left": ((1, 7), (3, 7)),        # 1
    "boundary_hill_right": ((3, 7), (1, 7)),       # 0
    # along the board's north edge: one hex of every pair is off the board
    # (Java keeps it in the line and scores it empty), woods in the other
    "boundary_edge_right": ((8, 0), (10, 0)),      # 0
    "boundary_edge_left": ((10, 0), (8, 0)),       # 1
    # open ground both sides
    "boundary_open": ((0, 1), (2, 1)),             # 2
}
# Seed per duel, 1 unless named (2026-12-16, seed-repins entry: on the new Java seed 1 of
# boundary_open has a Locust volley short of the 45 declared shots; seed 2 has
# them all).
BOUNDARY_SEEDS = {"boundary_open": 2}
BOUNDARY_ANGLES = (90, 150, 210, 270)


def boundary_facings(attacker: tuple[int, int], target: tuple[int, int]) -> list[int]:
    """Target facings that put the attacker 90 / 150 / 210 / 270 degrees off it."""
    from megamek_gym.sim.los import _degree
    deg = _degree(*target, *attacker)
    assert deg % 60 == 30, (attacker, target, deg)
    return [((deg - fa) // 60) % 6 for fa in BOUNDARY_ANGLES]


def collect_boundary_trace(megamek_dir: str, port: int, attacker: tuple[int, int],
                           target: tuple[int, int], seed: int = 1, rounds: int = 16):
    """A Locust (owner 0: a laser and two machine guns, many small hits) holds
    and fires at a Hunchback (owner 1, every weapon mount destroyed, so the
    Locust lives) that turns in place through the boundary facings, one per
    round."""
    from tests.sim_validation.dual_collector import (
        collect_dual_game_trace, make_hold_action,
    )
    cycle = boundary_facings(attacker, target)
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    unarmed = list(range(len(UNIT_TEMPLATES[HBK].weapons)))
    holds = [make_hold_action({1: f}) for f in cycle]

    def action(obs: dict, owner: int, legal_moves: list[dict]) -> int:
        return holds[obs.get("round", 0) % len(holds)](obs, owner, legal_moves)

    return collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=rounds,
        rl_unit=LCT, opponent_unit=HBK,
        rl_fixed_coords=attacker, opponent_fixed_coords=target,
        firing_strategy="princess", action_fn=action, rng_seed=seed,
        initial_state={"entities": [{"owner": 1, "weapons_destroyed": unarmed}]},
    )


# Water, prone and bridge-deck duels (docs/experiments/2026-11-28-water-cover.md):
# name -> (board, rl unit, rl hex, opp unit, opp hex, prone owners, rounds).
# Seed 1 each. "deck_*": the Locust (owner 0) starts on the bridge's exit hex
# (3,5) and walks onto the deck (2,6) in round 1 (Java's fixed deployment on a
# bridge hex puts a mek in the water beneath it, which the sim never does).
# ``WATER_REPLAYED``: the duels the exchange replay must reproduce; the other
# two have attacks between a submerged unit and one in the water, which need
# Java's underwater weapon rules (not in the sim) -- only their to-hit numbers
# and lines of sight are compared.
_BF2 = "Map Set 6/16x17 BattleForce 2"
_DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
WATER_FIXTURES = {
    # target standing in depth-1 water, attacker on the bank: no +1, legs on cover
    "water_from_bank": (_BF2, JR7D, (3, 13), LCT, (7, 13), (), 10),
    # both in the same water: line cover both ways
    "water_same_pond": (_BF2, JR7D, (1, 14), LCT, (4, 14), (), 10),
    # a mek on the bridge deck over depth-1 water: no cover, from the bank / the water
    "deck_from_bank": (_BF2, LCT, (3, 5), JR7D, (6, 6), (), 10),
    "deck_from_pond": (_BF2, LCT, (3, 5), JR7D, (2, 9), (), 10),
    # prone in depth-1 water, the other on the bank: no line either way
    "water_prone_bank": (_BF2, LCT, (7, 14), JR7D, (4, 14), (1,), 4),
    # standing in depth-2 water (Downtown), the other on the street: no line
    "water_depth2_street": (_DOWNTOWN, LCT, (7, 8), JR7D, (7, 11), (), 4),
    # underwater combat (to-hit numbers and lines only)
    "water_prone_pond": (_BF2, LCT, (4, 14), JR7D, (2, 14), (1,), 6),
    "water_depth2_depth1": (_DOWNTOWN, LCT, (7, 8), JR7D, (7, 7), (), 6),
}
WATER_REPLAYED = ("water_from_bank", "water_same_pond", "deck_from_bank", "deck_from_pond",
                  "water_prone_bank", "water_depth2_street")
_DECK = (2, 6)


def collect_water_trace(megamek_dir: str, port: int, name: str, seed: int = 1):
    """One duel of ``WATER_FIXTURES``: both hold and fire (Princess fire control);
    prone owners stay down; in a ``deck_*`` duel owner 0 first walks onto the deck."""
    from tests.sim_validation.dual_collector import (
        collect_dual_game_trace, make_hold_action,
    )
    board, rl, rl_hex, opp, opp_hex, prone, rounds = WATER_FIXTURES[name]
    hold = make_hold_action(stay_prone=prone)

    def action(obs: dict, owner: int, legal_moves: list[dict]) -> int:
        me = next((u for u in obs.get("units", []) if u.get("owner") == owner), None)
        if name.startswith("deck_") and owner == 0 and me and (me["x"], me["y"]) != _DECK:
            to_deck = [i for i, m in enumerate(legal_moves)
                       if (m["dest_x"], m["dest_y"]) == _DECK]
            if to_deck:
                return to_deck[0]
        return hold(obs, owner, legal_moves)

    init = {"entities": [{"owner": o, "prone": True} for o in prone]} if prone else None
    return collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=rounds,
        rl_unit=rl, opponent_unit=opp, board=board,
        rl_fixed_coords=rl_hex, opponent_fixed_coords=opp_hex,
        firing_strategy="princess", action_fn=action, rng_seed=seed,
        initial_state=init,
    )


# ---------------------------------------------------------------------------
# Java's dice
# ---------------------------------------------------------------------------

class _Dice:
    """Stand-in for ``Game.rng`` that only ever returns dice queued for it."""

    def __init__(self, errors: list[str], where: str) -> None:
        self.q: deque[int] = deque()
        self.errors = errors
        self.where = where
        # Until the declarations are over the to-hit rolls are placeholders
        # (Java's are put in their place before anything is resolved).
        self.declaring = True
        # Inside a volley, outside a hit-location / critical roll: the cluster
        # roll of a salvo (Java reports the missiles that hit, not the roll;
        # ``cluster_hits`` is answered from the record).
        self.cluster_roll = False

    def push2d6(self, total: int) -> None:
        total = max(2, min(12, total))
        a = min(6, total - 1)
        self.q.extend((a, total - a))

    def randint(self, a: int, b: int) -> int:
        assert (a, b) == (1, 6), (a, b)
        if self.declaring:
            return 1
        if not self.q:
            if self.cluster_roll:
                return 3
            self.errors.append(f"{self.where}: the sim rolled a die Java has no record of")
            return 1
        return self.q.popleft()

    def choice(self, seq):
        self.errors.append(f"{self.where}: unexpected rng.choice({len(seq)} items)")
        return seq[0]

    def random(self) -> float:
        self.errors.append(f"{self.where}: unexpected rng.random()")
        return 0.0


@dataclass
class _Phase:
    """Java's records of one firing phase, as queues the replay consumes."""
    attacks: dict[int, list[dict]]                    # attacker id -> hits, in order
    hit_locs: dict[int, deque]                        # target id -> records
    crits: dict[int, list]                            # target id -> records, Java's order
    weapon_names: dict[int, set[str]]                 # entity id -> Java weapon names
    java_units: dict[int, dict]                       # entity id -> Java unit (after)
    target_id: int | None = None                      # target of the volley being resolved
    cover: bool = False                               # ... and whether it has partial cover
    crit_rec: dict | None = None                      # crit record being applied
    crit_names: deque = field(default_factory=deque)
    blown_off: set = field(default_factory=set)       # (entity id, location)
    blown_off_checked: int = 0                        # 12s on a limb, outcome compared
    # (location rolled on, location hit, roll, slots): rolls whose hits moved inward
    crit_transfers: list = field(default_factory=list)
    # (location, roll, hits, slots): rolls that stayed and ran out of slots
    crit_lost: list = field(default_factory=list)
    exploded: set = field(default_factory=set)        # entity ids with an ammo explosion
    nested_rolls: int = 0                             # Java rolls inside an explosion's damage
    # entity id -> Java's ammunition explosions not replayed yet: the
    # ``crew_damage`` record ``explodeEquipment`` writes before the explosion's
    # damage (source "explosion", applied or not; TWGameManager.java:24348-24350)
    explosions: dict = field(default_factory=dict)
    explosions_replayed: int = 0                      # ... matched by an explosion of the sim
    # entity id -> seqs of the critical records whose roll is being resolved,
    # innermost last: a roll inside an explosion takes a record written before
    # the roll that set the explosion off (``_next_crit_record``)
    crit_bounds: dict = field(default_factory=dict)
    cluster: deque = field(default_factory=deque)     # missiles per hitting salvo, current volley
    misses: dict = field(default_factory=dict)        # attacker id -> missed attack records
    # attacker id -> the sim's declared shots, (weapon, location, to-hit number):
    # compared with Java's declared plan, hits and misses (T-017, _compare_declared)
    declared: dict = field(default_factory=dict)
    # entity id -> Java's crew_damage / crew_rolls records, roll-log order (seq):
    # the pilot's dice of head hits and ammo explosions (consciousness, ejection)
    crew: dict = field(default_factory=dict)
    eject_targets: list = field(default_factory=list)  # (entity id, Java's ejection target)
    crew_unapplied: dict = field(default_factory=dict)  # entity id -> Java's no-op damageCrew records


_LIMBS = (Location.RA, Location.LA, Location.RL, Location.LL)


def java_blows_limb_off(target, loc: Location) -> bool:
    """Whether Java's critical roll of 12 on arm / leg *loc* blows the limb off,
    on the unit as it stands at the roll (TWGameManager.criticalEntity,
    TWGameManager.java:23048-23101): a leg only while it has structure left
    (``getInternal(loc) > 0``, :23064-23066; the damage loop has already
    marked off the hit's structure, TWDamageManager.java:1007), an arm always
    -- ``destroyLocation(loc, true)``, a no-op on a location already destroyed
    or blown off (``getInternal(loc) < 0``, Entity.java:12487-12489).

    A test-side statement of Java's rule, not Java's record: Java writes the
    ``<loc>_blown_off`` record for every 12 on a limb whether or not the limb
    goes, so the roll log alone cannot say which happened. The replay compares
    the sim's outcome with this function (written independently of
    ``firing.limb_blows_off``, from the Java source above). Java's own record
    of the outcome is the next observation where the limb carries a weapon
    (missing mounts are not ``isDestroyed()``, destroyed ones are after
    ``applyDamage``: ``physical_exchange._compare_state``'s mount comparison)
    or heat sinks (missing sinks keep dissipating: the heat capacity)."""
    if target.loc_destroyed[loc]:
        return False
    if loc in (Location.RL, Location.LL):
        return target.armor[loc][2] > 0
    return True


@contextmanager
def _java_dice(phase: _Phase, dice: _Dice, errors: list[str], where: str):
    """Route the sim's hit-location, critical and missile rolls to Java's records."""
    orig_loc, orig_check, orig_apply = (firing.roll_hit_location, firing._check_critical,
                                        firing._apply_critical)
    orig_resolve, orig_ams = game_combat.resolve_volley, game_combat.assign_ams
    orig_cluster = firing.cluster_hits
    orig_damage_crew, orig_auto_eject = crew_rules.damage_crew, crew_rules.auto_eject

    def _queue_consciousness(q):
        # the consciousness records that follow one damage record
        while q and q[0]["kind"] == "consciousness":
            c = q.popleft()
            if c["roll"] >= 0:
                dice.push2d6(c["roll"])

    def damage_crew(target, damage, rng=None, source=""):
        # Java's damageCrew record for this damage, then its consciousness dice
        q = phase.crew.get(target.entity_id, deque())
        if target.crew_dead or target.crew_killed or target.crew_ejected:
            # the sim adds nothing (Java: damageCrew on a dead / doomed / ejected
            # crew, an unapplied record, dropped from the queue below)
            return orig_damage_crew(target, damage, dice, source)
        if not q or q[0]["kind"] != "damage":
            errors.append(f"{where}: the sim damages the pilot of unit {target.entity_id} "
                          f"({source}, {damage}) where Java's next crew record is "
                          f"{q[0] if q else None} (Java's unapplied: "
                          f"{phase.crew_unapplied.get(target.entity_id, [])})")
        else:
            d = q.popleft()
            if d["hits"] != damage:
                errors.append(f"{where}: pilot damage of unit {target.entity_id}: sim "
                              f"{damage} ({source}), Java {d['hits']} ({d['source']})")
            _queue_consciousness(q)
        orig_damage_crew(target, damage, dice, source)
        if dice.q:
            errors.append(f"{where}: {len(dice.q)} of Java's consciousness dice for unit "
                          f"{target.entity_id} not used by the sim")
            dice.q.clear()

    def auto_eject(target, board, rng=None):
        q = phase.crew.get(target.entity_id, deque())
        if not q or q[0]["kind"] != "eject":
            errors.append(f"{where}: the sim ejects unit {target.entity_id}'s pilot where "
                          f"Java's next crew record is {q[0] if q else None}")
        else:
            e = q.popleft()
            sim_target = crew_rules.ejection_target(target, board)
            if sim_target != e["target"]:
                errors.append(f"{where}: ejection target of unit {target.entity_id}: sim "
                              f"{sim_target}, Java {e['target']}")
            dice.push2d6(e["roll"])
            phase.eject_targets.append((target.entity_id, e["target"]))
        return orig_auto_eject(target, board, dice)

    def roll_hit_location(side, rng=None):
        q = phase.hit_locs.get(phase.target_id)
        if not q:
            errors.append(f"{where}: the sim rolls a hit location on unit "
                          f"{phase.target_id} Java has no record of")
            dice.push2d6(7)
            return orig_loc(side, dice)
        rec = q.popleft()
        dice.push2d6(rec["roll"])
        dice.cluster_roll = False
        loc, is_tac = orig_loc(side, dice)
        dice.cluster_roll = True
        if rec["table"] not in ("normal", "partial_cover"):
            errors.append(f"{where}: Java hit table {rec['table']!r} in a weapon attack")
        elif (rec["table"] == "partial_cover") != phase.cover:
            errors.append(f"{where}: partial cover on unit {phase.target_id}: "
                          f"sim {phase.cover}, Java table {rec['table']}")
        if LOC_NAMES[loc] != rec["location"] or rec["side"] != side:
            errors.append(f"{where}: hit location roll {rec['roll']} on the {side} table "
                          f"gives {LOC_NAMES[loc]} in the sim, Java {rec['location']} "
                          f"({rec['side']} / {rec['table']})")
        return loc, is_tac

    def check_critical(target, loc, rng=None, board=None):
        # board: the ejection's landing hex (since the pilot-damage port).
        # A roll made inside an ammunition explosion (the explosion's own
        # damage) runs inside the roll that hit the bin: the outer
        # roll's record and its slots still to apply are kept and restored.
        outer = (phase.crit_rec, phase.crit_names)
        rec = _next_crit_record(phase, target, loc)
        if rec is None:
            errors.append(f"{where}: the sim rolls for a critical hit on unit "
                          f"{target.entity_id} {LOC_NAMES[loc]} where Java's next record is "
                          f"{[(c['location'], c['roll']) for c in phase.crits.get(target.entity_id, [])[:2]]}")
            dice.push2d6(2)
            dice.cluster_roll = False
            orig_check(target, loc, dice, board)
            dice.cluster_roll = True
            phase.crit_rec, phase.crit_names = outer
            return
        bounds = phase.crit_bounds.setdefault(target.entity_id, [])
        bounds.append(rec["seq"])
        phase.crit_rec = rec
        phase.crit_names = deque(rec["crits_applied"])
        if rec["location"] != LOC_NAMES[loc]:
            phase.crit_transfers.append((LOC_NAMES[loc], rec["location"], rec["roll"],
                                         list(rec["crits_applied"])))
        twelve = any(n.endswith("_blown_off") for n in rec["crits_applied"])
        if twelve:
            phase.blown_off.add((target.entity_id, LOC_NAMES[loc]))
        limb_roll = twelve and loc in _LIMBS
        if limb_roll:
            java_blows = java_blows_limb_off(target, loc)
            was_off = loc in target.blown_off_locs
        dice.push2d6(rec["roll"])
        dice.cluster_roll = False
        orig_check(target, loc, dice, board)
        dice.cluster_roll = True
        if limb_roll:
            # Java writes "<loc>_blown_off" for every 12 on a limb; whether the
            # limb went is its rule on the state at the roll (the sim's state:
            # the replay keeps it equal to Java's, compared after the phase),
            # stated by the test (java_blows_limb_off), not read from Java
            phase.blown_off_checked += 1
            sim_blows = loc in target.blown_off_locs and not was_off
            if sim_blows != java_blows:
                errors.append(f"{where}: critical roll 12 on unit {target.entity_id} "
                              f"{LOC_NAMES[loc]} (structure {target.armor[loc][2]}): Java's "
                              f"rule blows the limb off: {java_blows}, the sim: {sim_blows}")
        if (rec["roll"] > 7 and rec["location"] == LOC_NAMES[loc]
                and rec["num_crits"] > len(rec["crits_applied"])):
            phase.crit_lost.append((LOC_NAMES[loc], rec["roll"], rec["num_crits"],
                                    list(rec["crits_applied"])))
        if phase.crit_names and not phase.crit_names[0].endswith("_blown_off"):
            errors.append(f"{where}: Java applied {list(phase.crit_names)} on unit "
                          f"{target.entity_id} {LOC_NAMES[loc]} (roll {rec['roll']}) "
                          f"that the sim did not")
        bounds.pop()
        # Java's rolls inside the explosions this roll set off: written
        # before this roll's record, every one made by the sim by now
        inside = [(c["location"], c["roll"]) for c in phase.crits.get(target.entity_id, [])
                  if c["seq"] < rec["seq"]]
        if inside:
            errors.append(f"{where}: Java's critical rolls {inside} on unit {target.entity_id}, "
                          f"inside the explosion set off by roll {rec['roll']} on "
                          f"{rec['location']}, not made by the sim")
            del phase.crits[target.entity_id][:len(inside)]
        phase.crit_rec, phase.crit_names = outer

    def apply_critical(target, loc, rng=None, board=None):
        if not phase.crit_names:
            return          # Java ran out of slots, or stopped: the unit is gone
        name = phase.crit_names.popleft()
        if phase.crit_rec is not None and LOC_NAMES[loc] != phase.crit_rec["location"]:
            errors.append(f"{where}: critical roll {phase.crit_rec['roll']} on unit "
                          f"{target.entity_id}: the sim applies the hits in {LOC_NAMES[loc]}, "
                          f"Java in {phase.crit_rec['location']}")
        names = phase.weapon_names[target.entity_id]
        kind = ("system" if name in _SYSTEM_NAMES or name.endswith("Gyro")
                or name.endswith("Cockpit") else "equipment")
        label = _java_slot_label({"type": kind, "name": name}, names)
        pool = firing.critical_pool(target, loc)
        matches = [e for e in pool if _sim_slot_label(e, target.template) == label]
        if label == "ammo":
            q = phase.explosions.get(target.entity_id) or deque()
            bound = phase.crit_rec["seq"] if phase.crit_rec is not None else None
            if len(matches) > 1:
                ju = phase.java_units.get(target.entity_id)
                if ju is not None:
                    java_ammo = ju["ammo"]
                    matches = [e for e in matches if java_ammo[e[1]]["destroyed"]] or matches
                else:
                    # no Java state after the round (a game's last records):
                    # a loaded bin when Java has an explosion before the roll's
                    # record, a dry one otherwise
                    boom = bool(q) and (bound is None or q[0]["seq"] < bound)
                    matches = [e for e in matches
                               if (target.ammo_remaining[e[1]] > 0) == boom] or matches
            if matches and target.ammo_remaining[matches[0][1]] > 0:
                # the sim's explosion: Java's next one of the unit, written
                # before the roll that set it off (explodeEquipment's pilot
                # damage, then its damage and that damage's critical rolls)
                phase.exploded.add(target.entity_id)
                if not q or (bound is not None and q[0]["seq"] > bound):
                    errors.append(f"{where}: the sim's ammunition explosion on unit "
                                  f"{target.entity_id} {LOC_NAMES[loc]} has no Java explosion "
                                  f"before the roll's record (next: {q[0] if q else None})")
                else:
                    q.popleft()
                    phase.explosions_replayed += 1
        if not matches:
            errors.append(f"{where}: Java critical on unit {target.entity_id} "
                          f"{LOC_NAMES[loc]} {name!r} ({label}): no such slot in the sim's pool")
            return
        # the replay's dice, so that an explosion's pilot rolls are Java's
        firing._apply_critical_choice(target, loc, *matches[0], dice, board)

    def assign_ams(volleys, board, twists=None):
        # Every to-hit roll has been made: put Java's in their place.
        dice.declaring = False
        for v in volleys:
            tmpl = v.attacker.template
            phase.declared.setdefault(v.attacker.entity_id, []).extend(
                (tmpl.weapons[sh.weapon_index].name, int(tmpl.weapons[sh.weapon_index].location),
                 sh.tn) for sh in v.shots)
            _set_java_rolls(v, phase, errors, where)
        return orig_ams(volleys, board, twists)

    def cluster_hits(roll, rack_size):
        # Java's roll log carries the missiles that hit, not the cluster roll
        return phase.cluster.popleft() if phase.cluster else orig_cluster(roll, rack_size)

    orig_volley_loc = firing._volley_hit_location

    def volley_hit_location(volley, rng=None):
        if volley.table == "normal":
            return orig_volley_loc(volley, rng)
        # hits from above / below (Java's HIT_ABOVE = 4 / HIT_BELOW = 5): the
        # roll log keeps the location, not the d6 (Mek.rollHitLocation notes
        # no roll for these tables)
        q = phase.hit_locs.get(phase.target_id)
        want = "4" if volley.table == "above" else "5"
        if not q:
            errors.append(f"{where}: the sim rolls a hit location ({volley.table}) on unit "
                          f"{phase.target_id} Java has no record of")
            return orig_volley_loc(volley, dice)
        rec = q.popleft()
        if rec["table"] != want:
            errors.append(f"{where}: hit table on unit {phase.target_id}: sim {volley.table}, "
                          f"Java {rec['table']}")
        table = firing._ABOVE if volley.table == "above" else firing._BELOW
        loc = Location[rec["location"]] if rec["location"] in Location.__members__ else table[0]
        if loc not in table:
            errors.append(f"{where}: Java hit {rec['location']} on table {rec['table']}")
        return loc, False

    def resolve_volley(volley, board, rng=None):
        phase.target_id = volley.target.entity_id
        phase.cover = volley.cover
        recs = iter(phase.attacks.get(volley.attacker.entity_id, []))
        missed = list(phase.misses.get(volley.attacker.entity_id, []))
        phase.cluster = deque()
        ams_before = list(volley.target.ammo_remaining)
        bldg_miss = board.has_any_building and firing.miss_hits_building(volley, board)
        for shot in volley.shots:
            w = volley.attacker.template.weapons[shot.weapon_index]
            if shot.roll >= shot.tn:
                rec = next(recs)
                if w.is_cluster:
                    phase.cluster.append(rec["cluster_hits"])
            elif w.is_cluster and bldg_miss:
                # a miss at a unit inside a building from one hex: the salvo's
                # missiles hit the building (calcHits runs; Java's miss record
                # carries them)
                rec = next((m for m in missed if m["weapon_name"] == w.name), None)
                if rec is not None:
                    missed.remove(rec)
                    phase.cluster.append(rec["cluster_hits"])
        dice.cluster_roll = True
        res = orig_resolve(volley, board, dice)
        dice.cluster_roll = False
        res["_ams_shots"] = sum(ams_before) - sum(volley.target.ammo_remaining)
        return res

    firing._volley_hit_location = volley_hit_location
    firing.roll_hit_location, firing._check_critical = roll_hit_location, check_critical
    firing._apply_critical, firing.cluster_hits = apply_critical, cluster_hits
    game_combat.resolve_volley, game_combat.assign_ams = resolve_volley, assign_ams
    # firing calls damage_crew / auto_eject by its own names; auto_eject calls
    # crew's damage_crew for the ejection's hits
    firing.damage_crew, firing.auto_eject = damage_crew, auto_eject
    crew_rules.damage_crew = damage_crew
    try:
        yield
    finally:
        firing._volley_hit_location = orig_volley_loc
        firing.roll_hit_location, firing._check_critical = orig_loc, orig_check
        firing._apply_critical, firing.cluster_hits = orig_apply, orig_cluster
        game_combat.resolve_volley, game_combat.assign_ams = orig_resolve, orig_ams
        firing.damage_crew, firing.auto_eject = orig_damage_crew, orig_auto_eject
        crew_rules.damage_crew = orig_damage_crew


_SYSTEM_NAMES = {"Life Support", "Sensors", "Engine", "Hip", "Upper Leg", "Lower Leg",
                 "Foot", "Shoulder", "Upper Arm", "Lower Arm", "Hand"}

def explosion_records(crew_damage: list[dict]) -> dict[int, deque]:
    """Per entity, Java's ammunition explosions in seq order: the ``crew_damage``
    record of the two pilot hits ``explodeEquipment`` deals before the
    explosion's damage (``RollLog.setCrewDamageSource("explosion")``,
    TWGameManager.java:24348-24350), written whether or not the hits land (a
    dead, doomed or ejected crew: ``applied`` false, :18330-18405). An
    explosion's own critical records come after it, the record of the roll
    that hit the bin after those (``_next_crit_record``)."""
    out: dict[int, list] = {}
    for d in crew_damage:
        if d.get("source") == "explosion":
            out.setdefault(d["entity_id"], []).append(d)
    return {i: deque(sorted(v, key=lambda d: d["seq"])) for i, v in out.items()}


def _own_record(log: list, explosions, bound: float) -> int | None:
    """Index in *log* (a unit's critical records still to match, seq order) of
    the record of the roll the sim is about to make; the records before it are
    the rolls of the ammunition explosions that roll sets off, made inside it.

    Java writes a critical record once the roll's hits are applied
    (``RollLog.recordCrit``, TWGameManager.java:23320). A hit on a loaded bin
    explodes it on the spot (``explodeEquipment``): its pilot damage is
    written (*explosions*: the explosions not replayed yet), then its damage
    rolls criticals (TWDamageManager.java:928, 943, 1152), each written in
    turn, a hit on another bin nesting one level deeper, and the record of
    the roll that hit the bin comes last. Walking the records and explosions
    in seq order, an explosion opens a level and a record with an ammunition
    slot closes the innermost one; the roll's own record is the first at
    which no level is open. Records past *bound* (the record of the roll this
    one is made inside) belong to later rolls."""
    exs = [e["seq"] for e in explosions]
    depth, i = 0, 0
    for k, rec in enumerate(log):
        if rec["seq"] > bound:
            return None
        while i < len(exs) and exs[i] < rec["seq"]:
            depth += 1
            i += 1
        if depth and any("Ammo" in n for n in rec["crits_applied"]):
            depth -= 1
        if depth == 0:
            return k
    return None


def _next_crit_record(phase: _Phase, target, loc) -> dict | None:
    """Java's record for the critical roll the sim is about to make
    (``_own_record``), taken out of the unit's queue; the records of the
    explosions it sets off stay in front of the queue for the sim's rolls
    inside them, which must use them all, in order, before this roll is over
    (``_java_dice.check_critical``). None (nothing taken) when Java has no
    such record or it is for another location.

    A record carries the location the hits were applied in: the location
    rolled on, or, when that one had no slot left, the one the hits moved
    inward to (``firing.critical_transfer_location``). A roll without effect
    (7 or less) and a limb blown off are written before the transfer, under
    the location rolled on.
    """
    log = phase.crits.get(target.entity_id, [])
    if not log:
        return None
    bounds = phase.crit_bounds.get(target.entity_id)
    k = _own_record(log, phase.explosions.get(target.entity_id, ()),
                    bounds[-1] if bounds else float("inf"))
    if k is None:
        return None
    rec = log[k]
    name = LOC_NAMES[loc]
    inward = firing.critical_transfer_location(target, loc)
    if inward != loc and not (rec["location"] == name and (
            rec["roll"] <= 7 or any(n.endswith("_blown_off") for n in rec["crits_applied"]))):
        name = LOC_NAMES[inward]
    if rec["location"] != name:
        return None
    del log[k]
    phase.nested_rolls += k
    return rec


def _set_java_rolls(volley, phase: _Phase, errors: list[str], where: str) -> None:
    """Replace the to-hit rolls of a declared volley with Java's.

    Java's roll log lists the attacks that hit, in firing order. They are
    matched to the sim's declared shots in order by weapon name (and to-hit
    number, which must be equal); a declared shot without a record missed.
    """
    recs = list(phase.attacks.get(volley.attacker.entity_id, []))
    tmpl = volley.attacker.template
    shots = list(volley.shots)
    taken: dict[int, dict] = {}
    nxt = 0                     # records are in firing order: so are their shots
    for rec in recs:
        tn = rec["to_hit_tn"]          # unclamped, as Java reports it
        same_name = [i for i in range(nxt, len(shots))
                     if tmpl.weapons[shots[i].weapon_index].name == rec["weapon_name"]]
        exact = [i for i in same_name if shots[i].tn == tn]
        if not same_name:
            errors.append(f"{where}: unit {volley.attacker.entity_id}: Java hit with "
                          f"{rec['weapon_name']} (TN {tn}) has no declared shot in the sim "
                          f"(declared {[(tmpl.weapons[s.weapon_index].name, s.tn) for s in shots]})")
            continue
        i = (exact or same_name)[0]
        if not exact:
            errors.append(f"{where}: {rec['weapon_name']} of unit {volley.attacker.entity_id}: "
                          f"to-hit {shots[i].tn} in the sim, Java {rec['to_hit_tn']}")
        taken[i] = rec
        nxt = i + 1
    out = []
    for i, shot in enumerate(shots):
        rec = taken.get(i)
        if rec is not None:
            out.append(shot._replace(roll=max(rec["to_hit_roll"], shot.tn)))
        else:
            if shot.tn <= 2:
                errors.append(f"{where}: {tmpl.weapons[shot.weapon_index].name} of unit "
                              f"{volley.attacker.entity_id} cannot miss in the sim "
                              f"(TN {shot.tn}), Java records no hit")
            out.append(shot._replace(roll=min(2, shot.tn - 1)))
    volley.shots[:] = out


def java_declared(fr: dict, roll_log: dict, errors: list[str], where: str,
                  impossible: list | None = None,
                  records_checked: list | None = None) -> list | None:
    """Java's declared shots of one unit in a firing phase, hits and misses (T-017):
    (weapon, location, to-hit number) per weapon of ``fire_plan`` (the action
    vector Princess sent), or None when the report has no plan.

    The roll log cannot give them: ``WeaponHandler.handle`` returns before the
    ``RollLog.recordWeaponAttack`` hook on an ordinary miss
    (WeaponHandler.java:1101-1106, MissileWeaponHandler.java:884-886: the
    early return when ``handleSpecialMiss`` is false, i.e. unless the miss
    damages a building from one hex), so a miss leaves no record. The number
    comes from the same report's weapon telemetry (``rl_weapons``:
    ``WeaponAttackAction.toHit`` at the start of the firing turn, the best over
    the torso twists and arm flips Princess can use; a to-hit number does not
    depend on the twist, only whether the target is in arc). Every roll-log
    record of the unit, hit or building miss, must carry that same number: the
    two Java sources are compared here, so a phase in which they part is an
    error, not a silent pass.

    One rule depends on the other shots of the plan and is not in the
    telemetry (each weapon evaluated alone): a prone biped fires from one arm
    only, so an arm weapon declared after any weapon of the other arm (that
    one possible or not) is
    impossible when the server resolves it (Compute.getProneMods,
    Compute.java:2570-2586, ``isFiringFromArmAlready`` 2611-2631, over the
    actions in the order sent) and is never fired; it is left out of Java's
    shots here (``impossible`` counts them)."""
    plan = fr.get("fire_plan")
    if plan is None:
        return None
    tel = {w["weapon_index"]: w for w in fr.get("rl_weapons") or []}
    prone = bool((fr.get("rl_entity") or {}).get("prone"))
    arms = {int(Location.RA), int(Location.LA)}
    armed: set[int] = set()     # arms declared from so far, in plan order
    out = []
    for w in plan["weapons"]:
        loc = int(w["location"])
        if prone and loc in arms:
            blocked = bool(armed - {loc})
            # every earlier declared attack counts, fired or not (T-934: the
            # first arm's weapons after the other arm's are impossible too)
            armed.add(loc)
            if blocked:
                if impossible is not None:
                    impossible.append((w["weapon_name"], loc))
                continue
        t = tel.get(w["weapon_index"])
        if t is None or t.get("impossible") or t.get("to_hit_value") is None:
            errors.append(f"{where}: Java declared {w['weapon_name']} (index "
                          f"{w['weapon_index']}) of unit {plan['entity_id']} with no to-hit "
                          f"number in its telemetry ({t})")
            continue
        out.append((w["weapon_name"], int(w["location"]), t["to_hit_value"]))
    for rec in roll_log.get("weapon_attacks") or []:
        if rec["attacker_id"] != plan["entity_id"]:
            continue
        t = tel.get(rec.get("weapon_index"))
        if records_checked is not None:
            records_checked.append(rec)
        if t is None or t.get("to_hit_value") != rec["to_hit_tn"]:
            errors.append(f"{where}: Java's {'hit' if rec['hit'] else 'miss'} with "
                          f"{rec['weapon_name']} of unit {rec['attacker_id']} at TN "
                          f"{rec['to_hit_tn']}, its telemetry says "
                          f"{None if t is None else t.get('to_hit_value')}")
    return out


def _compare_declared(res, where: str, reports: dict, id_of: dict, phase,
                      roll_log: dict) -> None:
    """Every shot declared in the phase, hits and misses: the sim's
    (weapon, location, to-hit number) multiset per attacker against Java's
    (``java_declared``), exact (T-017). A unit whose firing report is missing
    is counted unchecked (the game-ending round on a Java build without the
    terminal ``opponent_firing_report``, megamek ``rl-terminal-both-reports``)."""
    from collections import Counter
    for o, eid in id_of.items():
        sim = Counter(phase.declared.get(eid, []))
        fr = reports.get(o)
        impossible: list = []
        recs: list = []
        java = None if fr is None else java_declared(fr, roll_log, res.errors, where,
                                                     impossible, recs)
        res.declared_impossible += len(impossible)
        res.telemetry_checked += len(recs)
        if java is None:
            res.declared_unchecked += sum(sim.values())
            continue
        java = Counter(java)
        res.declared_checked += sum(java.values())
        hits = len(phase.attacks.get(eid, []))
        res.declared_misses += max(0, sum(java.values()) - hits)
        if sim != java:
            res.errors.append(
                f"{where}: declared to-hit of unit {eid}: sim-only "
                f"{sorted((sim - java).elements())}, Java-only {sorted((java - sim).elements())}")


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@dataclass
class ExchangeResult:
    phases: int = 0                 # firing phases replayed
    attacks: int = 0                # Java hits replayed
    crit_rolls: int = 0
    units_compared: int = 0         # unit states compared in full
    units_destroyed_only: int = 0   # compared on ``destroyed`` only (see module docstring)
    skipped: list[str] = field(default_factory=list)
    dead_unit_hits: int = 0         # hits landed by a unit destroyed earlier in the phase
    lost_weapon_hits: int = 0       # hits by a weapon destroyed earlier in the phase
    mutual_kills: int = 0
    tac_rolls: int = 0              # critical rolls from a location roll of 2
    ams_phases: int = 0             # phases with a missile hit on an AMS unit
    multi_salvo_ams: int = 0        # ... with two or more salvos hitting it
    blown_off: int = 0
    heads_blown_off: int = 0        # of them heads (T-204): the unit's state after compared
    blown_off_checked: int = 0      # Java's 12s on a limb, sim's outcome compared
    # critical rolls whose hits moved inward: (location rolled on, location
    # hit, roll, slots Java destroyed)
    crit_transfers: list = field(default_factory=list)
    # critical rolls that stayed in their location with fewer slots than hits
    crit_lost: list = field(default_factory=list)
    order_checked: int = 0          # phases where both units hit: resolution order compared
    # declared shots compared, hits and misses (T-017): Java's shots whose
    # (weapon, location, to-hit number) was matched against the sim's, the
    # misses among them, and the sim's shots of a unit with no firing report
    declared_checked: int = 0
    declared_misses: int = 0
    declared_unchecked: int = 0
    declared_impossible: int = 0    # Java's plan weapons its server resolves as impossible (prone, other arm)
    telemetry_checked: int = 0      # roll-log records whose to-hit number equals the telemetry's
    quiet_phases: int = 0           # phases with no hit, replayed (counted apart from ``phases``)
    # owner -> phases in which that unit's plan had 0 < expected damage < 1.0
    # and Java's client declared it (owner 1: the opponent, which Princess's
    # spot rule would have kept from firing; exchange_trivial_plan_locust,
    # docs/experiments/2026-12-18-t1001-corner-start.md)
    trivial_plans_fired: dict = field(default_factory=dict)
    # movement decisions of a unit whose pilot was out: Java's server stands it
    # still whatever the script chose (seed-repins entry), replayed in place
    knocked_out_holds: int = 0
    nested_rolls: int = 0           # Java rolls inside an ammunition explosion's own damage
    explosions: int = 0             # Java's ammunition explosions replayed by the sim's
    cover_leg_hits: int = 0         # hits on a leg that struck partial cover
    sides: dict = field(default_factory=dict)   # hit table -> hits located on it
    # (degrees off the target's facing, hit table) -> hits, attacks on a boundary
    boundary: dict = field(default_factory=dict)
    pilot_rolls: int = 0            # Java pilot rolls replayed (consciousness, ejection)
    # end-of-phase piloting rolls compared with the sim's own (live) triggers:
    # (unit, Java record) per roll; trigger kinds and base terms seen
    psr_rolls: int = 0
    psr_kinds: dict = field(default_factory=dict)
    buildings_compared: int = 0     # building hexes whose CF was compared after a phase
    building_events: int = 0        # Java's building events (CF taken) in compared phases
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"{self.phases} phases (+{self.quiet_phases} without a hit), "
                f"declared shots {self.declared_checked} compared ({self.declared_misses} "
                f"misses, {self.declared_impossible} impossible, {self.declared_unchecked} "
                f"unchecked), {self.attacks} hits, {self.crit_rolls} crit rolls "
                f"({self.tac_rolls} through-armor), {self.units_compared} unit states exact, "
                f"{self.units_destroyed_only} destroyed-only, {len(self.skipped)} skipped, "
                f"pilot rolls {self.pilot_rolls}; "
                f"hits by a dead unit {self.dead_unit_hits}, by a lost weapon "
                f"{self.lost_weapon_hits}, mutual kills {self.mutual_kills}, AMS phases "
                f"{self.ams_phases} ({self.multi_salvo_ams} multi-salvo), limbs blown off "
                f"{self.blown_off} ({self.blown_off_checked} outcomes compared), critical transfers {len(self.crit_transfers)}, order checked {self.order_checked}, cover leg hits "
                f"{self.cover_leg_hits}, explosions {self.explosions} ({self.nested_rolls} "
                f"rolls inside), trivial plans fired {dict(sorted(self.trivial_plans_fired.items()))}, "
                f"tables {dict(sorted(self.sides.items()))}; "
                f"{len(self.errors)} errors")


def _movement_state(unit, move: dict, walk_mp: int) -> None:
    unit.x, unit.y, unit.facing = move["dest_x"], move["dest_y"], move["facing"]
    unit.moved_hexes = move.get("hexes_moved", 0)
    unit.mp_used = move.get("mp_used", 0)
    unit.prone = bool(move.get("prone", False))
    if move.get("jumping"):
        unit.movement_type = "jump"
    elif unit.mp_used == 0:
        unit.movement_type = "none"
    else:
        unit.movement_type = "walk" if unit.mp_used <= walk_mp else "run"


def _sync_spent_slots(unit, java_unit: dict) -> None:
    """Slots of a multi-slot item an earlier phase destroyed stay hittable in
    Java (a critical hit on one does nothing); the observation carries the
    item as destroyed and the slots as hittable, and ``reconstruct_unit`` only
    reads the former. Give the rebuilt unit the difference as spent slots
    (``Unit.spent_slots``), per location and item. The pools themselves are
    compared slot by slot in ``tests/test_val_crit_state.py``."""
    from collections import Counter
    slots = (java_unit.get("crit_state") or {}).get("crit_slots") or {}
    names = {w["name"] for w in java_unit["weapons"]}
    for loc in Location:
        if unit.loc_destroyed[loc]:
            continue
        java = Counter(_java_slot_label(sl, names) for sl in slots.get(LOC_NAMES[loc], [])
                       if sl.get("hittable"))
        sim = Counter(_sim_slot_label(e, unit.template)
                      for e in firing.critical_pool(unit, loc))
        for label, n in java.items():
            if (label.startswith(("weapon:", "equipment:")) or label == "heat_sink") \
                    and n > sim[label]:
                unit.spent_slots.setdefault(loc, []).extend([label] * (n - sim[label]))


def _java_after(obs: dict) -> dict[int, dict]:
    return {u["id"]: u for u in (obs.get("units") or obs.get("final_units") or [])}


def _psr_values(batch) -> list[int]:
    """A trigger batch as Java's modifier values: an automatic trigger is
    AUTOMATIC_FAIL followed by its pilot value."""
    out = []
    for desc, m in batch:
        out += [AUTOMATIC_FAIL, AUTOMATIC_PILOT_VALUE[desc]] if m is None else [m]
    return sorted(out)


def _compare_phase_psrs(res: ExchangeResult, where: str, units: dict, roll_log: dict) -> None:
    """The firing phase's end-of-phase piloting rolls, up to the dice: the
    triggers the sim queued itself while resolving the phase on Java's dice
    (critical hits through ``_apply_critical_choice``, 20+ damage) and its base
    roll at that moment (``Unit.base_piloting_target``: slots hit this phase
    are not destroyed yet) against Java's ``resolvePilotingRolls`` records
    (the bridge's assembled modifiers: the first ``base_modifier_count`` the
    base roll, the rest every trigger's). Equal: the base roll, the trigger
    values, the roll target of every record, and the number of records (the
    rolls go in queue order until the first failure; an automatic base or
    trigger falls without dice). The roll loop itself is not run here: the
    replay stubs ``Game._resolve_pending_psrs`` (no dice, no fall, no roll to
    avoid pilot damage; a fall's records are outside weapon fire), so the
    number of rolls is the sim's rule applied to Java's results, not the sim
    rolling them. The loop is pinned without a JVM (``test_pilot_damage.py``
    ``TestFall`` / ``TestPilotingBase``) and replayed on Java's dice in
    ``test_val_get_up.py``, ``test_val_leg_loss.py`` and ``test_val_pilot.py``."""
    for o, unit in units.items():
        java = sorted((p for p in roll_log.get("psrs", [])
                       if p["entity_id"] == unit.entity_id and p.get("base_modifier_count", -1) >= 0
                       and "reactor shutdown" not in p["trigger"]), key=lambda p: p["seq"])
        batch = list(unit.pending_psrs)
        rolls_expected = bool(batch) and not unit.prone and not unit.destroyed
        tag = f"{where} unit {unit.entity_id}"
        if not java:
            if rolls_expected:
                res.errors.append(f"{tag}: the sim queues {batch}, Java rolls nothing")
            continue
        if not rolls_expected:
            res.errors.append(f"{tag}: Java rolls {[p['trigger'] for p in java]}, the sim queues "
                              f"{batch} (prone {unit.prone}, destroyed {unit.destroyed})")
            continue
        first = java[0]
        bmc = first["base_modifier_count"]
        base_mods = [m["value"] for m in first["modifiers"][:bmc]]
        sim_base = unit.base_piloting_target()
        roll_target, avoid = assemble_pending_psrs(unit, batch)
        res.psr_rolls += len(java)
        for d, _ in batch:
            k = d if not d.endswith(" damage") else "20+ damage"
            res.psr_kinds[k] = res.psr_kinds.get(k, 0) + 1
        if len(batch) > 1:
            res.psr_kinds["two or more triggers"] = res.psr_kinds.get("two or more triggers", 0) + 1
        for m in first["modifiers"][1:bmc]:
            res.psr_kinds["base: " + m["desc"]] = res.psr_kinds.get("base: " + m["desc"], 0) + 1
        info = (f"java {[(p['trigger'], p['target_number'], p['roll'], p['modifiers'], bmc) for p in java]}, "
                f"sim base {sim_base} batch {batch}")
        if any(v in (AUTOMATIC_FAIL, IMPOSSIBLE) for v in base_mods):
            if sim_base < AUTOMATIC_FAIL or len(java) != 1 or java[0]["roll"] != -1:
                res.errors.append(f"{tag}: Java's base roll is automatic, {info}")
            continue
        if sum(base_mods) != sim_base:
            res.errors.append(f"{tag}: base roll sim {sim_base} java {sum(base_mods)}: {info}")
        java_trig = sorted(m["value"] for m in first["modifiers"][bmc:])
        if java_trig != _psr_values(batch):
            res.errors.append(f"{tag}: trigger values sim {_psr_values(batch)} java {java_trig}: {info}")
        for p in java:
            if p["target_number"] != roll_target:
                res.errors.append(f"{tag}: roll target sim {roll_target} java {p['target_number']}: {info}")
        # queue order until the first failure, one record per roll made
        n = next((i + 1 for i, p in enumerate(java) if not p["passed"]), len(java))
        want = 1 if roll_target >= AUTOMATIC_FAIL else (n if not java[n - 1]["passed"] else len(batch))
        if len(java) != want or (roll_target >= AUTOMATIC_FAIL and java[0]["roll"] != -1):
            res.errors.append(f"{tag}: {len(java)} Java records, the sim's rule makes {want}: {info}")


def _board_at(board, obs: dict):
    """*board* with Java's building state of *obs* (``board.buildings`` /
    ``board.rubble``: CF, phase CF, basement, collapsed basement, rubble),
    a snapshot; *board* itself when the observation has none."""
    if not (obs.get("board") or {}).get("buildings"):
        return board
    from tools.validation.building_states import apply_state, building_diff
    b = board.snapshot()
    b._terrain_generation = board._terrain_generation
    apply_state(b, building_diff(obs, board))
    return b


def validate_fire_exchange_trace(trace, board, buildings: bool = False) -> ExchangeResult:
    """Replay every firing phase of a hold duel through the sim (module docstring).

    *buildings* (buildings step B4, ``building_fire.py``): every phase on a
    board with Java's building state when the phase began (``_board_at``),
    the CF of every building hex compared after it; a phase in which Java
    collapses a hex is left out (the sim's firing phase collapses a hex at CF
    0 at once, Java's at the phase end: scope step B5)."""
    res = ExchangeResult()
    steps = trace.steps
    names = trace_unit_names(steps)
    by_round: dict[int, list] = {}
    for s in steps:
        by_round.setdefault(s.raw_obs.get("round", -1), []).append(s)
    terminal = next((s for s in steps if s.raw_obs.get("terminated")
                     or s.raw_obs.get("truncated")), None)

    for rnd in sorted(by_round):
        moves = [s for s in by_round[rnd] if s.raw_obs.get("units")
                 and not s.raw_obs.get("terminated") and not s.raw_obs.get("truncated")]
        if len(moves) != 2:
            continue
        where = f"round {rnd}"
        nxt = [s for s in by_round.get(rnd + 1, []) if s.raw_obs.get("units")
               and not s.raw_obs.get("terminated")]
        if nxt:
            after_obs = nxt[0].raw_obs
        elif terminal is not None and terminal.raw_obs.get("round") in (rnd, rnd + 1):
            after_obs = terminal.raw_obs
        else:
            continue
        roll_log = after_obs.get("roll_log") or {}
        if physical_phase_attacks(roll_log):
            res.skipped.append(f"{where}: physical attacks")
            continue
        if any(a.get("attack_type") in SKID_KINDS for a in roll_log.get("physical_attacks") or []):
            # a skid into a unit (megamek rl-skid-charge-log): a charge, a
            # displacement, in the movement phase, after the state read above
            res.skipped.append(f"{where}: a skid into a unit")
            continue
        if any("getting up" in p.get("trigger", "") and p.get("fall_facing", -1) != -1
               for p in roll_log.get("psrs", [])):
            # A fall in the movement phase: its hit locations and critical rolls
            # are in the same roll log, ahead of the weapon fire's.
            res.skipped.append(f"{where}: a unit fell trying to stand before the firing phase")
            continue

        if buildings and any(e["kind"].startswith("collapse")
                             for e in roll_log.get("building_events") or []):
            res.skipped.append(f"{where}: a building hex collapses (scope step B5)")
            continue

        # --- both units as the firing phase found them ---
        pre = moves[-1].raw_obs
        # the meks (an ejected pilot is a unit of its own, no crit_state: seed-repins entry,
        # exchange_one_round_bin seed 33 / psr_ct3_trebuchet_c seed 1 play on
        # after an ejection; with one mek left the round is not a duel)
        pre_units = {u["owner"]: u for u in pre["units"] if u.get("crit_state") is not None}
        if len(pre_units) != 2:
            continue
        units = {o: reconstruct_unit(u, names[o]) for o, u in pre_units.items()}
        for o, u in pre_units.items():
            _sync_spent_slots(units[o], u)
        reports = {}
        for s in nxt:
            fr = s.raw_obs.get("firing_report")
            if fr and "rl_entity" in fr:
                assert fr["round"] == rnd, (where, fr["round"])
                reports.setdefault(fr["rl_entity"]["owner"], fr)
        # The game-ending round: the terminal observation carries this round's
        # reports (``firing_report`` and, since megamek
        # ``rl-terminal-both-reports``, ``opponent_firing_report``), read only
        # for the declared shots below; the state falls back to the movement
        # state (reading them here too is T-551).
        if len(reports) == 2:
            for o, fr in reports.items():
                _apply_fire_state(units[o], fr["rl_entity"])
        else:
            if any(pre_units[o].get("prone") for o in units) or any(
                    next(u for u in s.raw_obs["units"]
                         if u["id"] == s.active_entity_id).get("prone") for s in moves):
                res.skipped.append(f"{where}: a prone unit moved and no firing report "
                                   f"tells whether it stood")
                continue
            for s in moves:
                me = next(u for u in s.raw_obs["units"] if u["id"] == s.active_entity_id)
                lm = s.raw_obs.get("legal_moves") or []
                if me.get("crew_unconscious") and not me.get("shutdown"):
                    # the pilot is out: the server does not move the unit, the
                    # scripted move is dropped (seed-repins entry: boundary_hill_right /
                    # boundary_edge_right seed 1, round 15, the Hunchback out
                    # since a head hit in round 14 kept facing 4)
                    _movement_state(units[me["owner"]],
                                    {"dest_x": me["x"], "dest_y": me["y"], "facing": me["facing"],
                                     "prone": me.get("prone", False)}, me["mp_walk"])
                    res.knocked_out_holds += 1
                elif s.action_taken < len(lm):
                    _movement_state(units[me["owner"]], lm[s.action_taken], me["mp_walk"])
        # Java's declared plans (_compare_declared): the reports above, and the
        # game-ending round's reports on the terminal observation: the sending
        # client's, and the other client's (``opponent_firing_report``, megamek
        # ``rl-terminal-both-reports``: that client sends nothing after the game
        # ends; docs/experiments/2026-12-16-jumped-target-tohit.md)
        decl_reports = dict(reports)
        if after_obs is not None and terminal is not None and after_obs is terminal.raw_obs:
            for key in ("firing_report", "opponent_firing_report"):
                fr = after_obs.get(key)
                if fr and "rl_entity" in fr and fr.get("round") == rnd:
                    decl_reports.setdefault(fr["rl_entity"]["owner"], fr)

        first_owner = next(u for u in moves[0].raw_obs["units"]
                           if u["id"] == moves[0].active_entity_id)["owner"]

        # --- Java's records of the phase ---
        java_after = _java_after(after_obs)
        attacks: dict[int, list[dict]] = {}
        misses: dict[int, list[dict]] = {}
        for w in roll_log.get("weapon_attacks", []):
            if w["hit"]:
                attacks.setdefault(w["attacker_id"], []).append(w)
            else:
                misses.setdefault(w["attacker_id"], []).append(w)
        psr_units = {p["entity_id"] for p in roll_log.get("psrs", [])
                     if p.get("fall_facing", -1) != -1}
        cooked = {h["entity_id"] for h in roll_log.get("heat_checks", [])
                  if h.get("ammo_exploded")}
        hit_locs: dict[int, deque] = {}
        for h in roll_log.get("hit_locations", []):
            hit_locs.setdefault(h["entity_id"], deque()).append(h)
        crits: dict[int, list] = {}
        for c in roll_log.get("crits", []):
            crits.setdefault(c["entity_id"], []).append(c)
        id_of = {o: u.entity_id for o, u in units.items()}
        if "crew_rolls" not in roll_log:
            res.errors.append(f"{where}: the bridge's roll_log has no crew_rolls / crew_damage "
                              "(megamek branch pilot-bridge)")
        crew_recs: dict[int, list] = {}
        crew_unapplied: dict[int, list] = {}
        for c in roll_log.get("crew_rolls", []):
            # the end phase's wake-up rolls are not weapon fire
            if c["kind"] != "wake_up":
                crew_recs.setdefault(c["entity_id"], []).append(c)
        for d in roll_log.get("crew_damage", []):
            # damageCrew on a crew already dead / doomed / ejected: no dice, no hits
            if d["applied"]:
                crew_recs.setdefault(d["entity_id"], []).append(dict(d, kind="damage"))
            else:
                crew_unapplied.setdefault(d["entity_id"], []).append(d)
        phase = _Phase(
            attacks=attacks, hit_locs=hit_locs, crits=crits,
            weapon_names={u["id"]: {w["name"] for w in u["weapons"]}
                          for u in pre["units"]},
            java_units=java_after,
            crew={i: deque(sorted(v, key=lambda c: c["seq"])) for i, v in crew_recs.items()},
            crew_unapplied=crew_unapplied, misses=misses,
            explosions=explosion_records(roll_log.get("crew_damage", [])))
        n_hits = sum(len(v) for v in attacks.values())

        # --- the sim's firing phase on those dice ---
        game = Game(rl_unit_name=names[0], opponent_unit_names=[names[1]],
                    rl_start=(units[0].x, units[0].y), opp_starts=[(units[1].x, units[1].y)],
                    board=_board_at(board, pre) if buildings else board)
        if buildings:
            # a lazy table of this phase's board (an eager one per phase is
            # seconds on Downtown; the same values)
            from megamek_gym.sim.los import LazyLosTable
            game._los_table = LazyLosTable(game.board)
        game.rl_unit, game.opp_units = units[0], [units[1]]
        game.rl_moves_first = first_owner == 0
        # dual-bot: both units are RL clients firing through PrincessFireProxy,
        # which never aims and never spots instead of a trivial plan
        # (PrincessFireProxy.java:107-133): the opponent is scripted, not
        # Princess (exchange_trivial_plan_locust pins it)
        game.opponent_aims = False
        game.opponent_move_source = "legal"
        # the opponent's plans of 0 < expected damage < 1.0 (Princess would spot
        # instead, Princess.java:2051-2061): compared like any declaration
        # below (_compare_declared), counted for the coverage tests
        trivial = {o: firing.best_firing_plan(units[o], units[1 - o], game.board, game.los_table)
                   for o in (0, 1)}
        trivial = {o: p for o, p in trivial.items()
                   if p.weapons and 0 < p.expected_damage < firing.MIN_USEFUL_FIRING_DAMAGE}
        dice = _Dice(res.errors, where)
        game.rng = dice
        # falls are not weapon fire: the roll loop is stubbed, and the queue it
        # would roll is compared below (_compare_phase_psrs)
        game._resolve_pending_psrs = lambda unit: []
        before = {o: (list(u.weapon_destroyed), u.destroyed) for o, u in units.items()}
        n_err = len(res.errors)
        with _java_dice(phase, dice, res.errors, where):
            rl_result, opp_results = game._resolve_firing()
        results = {0: rl_result, 1: opp_results[0]}
        _compare_phase_psrs(res, where, units, roll_log)
        _compare_declared(res, where, decl_reports, id_of, phase, roll_log)
        for o in trivial:
            # Java's client declared the trivial plan (its firing report's plan
            # has a weapon): a phase that pins "fires, does not spot"
            fr = decl_reports.get(o)
            if fr is not None and (fr.get("fire_plan") or {}).get("weapons"):
                res.trivial_plans_fired[o] = res.trivial_plans_fired.get(o, 0) + 1
        if not n_hits:
            # every shot missed (or none was fired): the declarations and the
            # state after the phase (ammunition spent) are compared, the hit
            # bookkeeping below has nothing to count
            res.quiet_phases += 1
        res.phases += bool(n_hits)
        res.attacks += n_hits
        res.crit_rolls += len(roll_log.get("crits", []))
        res.blown_off += len(phase.blown_off)
        res.heads_blown_off += sum(1 for _, loc in phase.blown_off if loc == "HD")
        res.blown_off_checked += phase.blown_off_checked
        res.crit_transfers += [(where, *t) for t in phase.crit_transfers]
        res.crit_lost += [(where, *t) for t in phase.crit_lost]
        res.nested_rolls += phase.nested_rolls
        res.explosions += phase.explosions_replayed
        for r in (rl_result, opp_results[0]):
            res.cover_leg_hits += sum(1 for h in r.get("hits", []) if h.get("cover"))
        for h in roll_log.get("hit_locations", []):
            res.sides[h["side"]] = res.sides.get(h["side"], 0) + 1
        for o, tgt in units.items():
            atk = units[1 - o]
            fa = (_degree(tgt.x, tgt.y, atk.x, atk.y) + (6 - tgt.facing) * 60) % 360
            if fa % 30 or tgt.entity_id in psr_units:
                continue
            for h in roll_log.get("hit_locations", []):
                if h["entity_id"] == tgt.entity_id and h["table"] in ("normal", "partial_cover"):
                    res.boundary[(fa, h["side"])] = res.boundary.get((fa, h["side"]), 0) + 1

        # --- every record used, none invented ---
        for tid, q in hit_locs.items():
            falls = tid in psr_units
            if q and not falls:
                res.errors.append(f"{where}: {len(q)} Java hit locations on unit {tid} "
                                  f"not used by the sim: {[h['location'] for h in q]}")
        for tid, q in crits.items():
            # Rolls made by a fall or after an ammunition explosion are outside
            # what the sim resolves here.
            if q and tid not in psr_units:
                res.errors.append(f"{where}: {len(q)} Java critical rolls on unit {tid} "
                                  f"not made by the sim: "
                                  f"{[(c['location'], c['roll']) for c in q]}")
        if dice.q:
            res.errors.append(f"{where}: {len(dice.q)} queued dice left over")
        for tid, q in phase.explosions.items():
            # a heat-phase explosion (cooked) or a fall's is not weapon fire
            if q and tid not in psr_units and tid not in cooked:
                res.errors.append(f"{where}: {len(q)} Java ammunition explosion(s) on unit "
                                  f"{tid} not made by the sim")
        for tid, q in phase.crew.items():
            # pilot records the weapon fire does not make: a fall's (in psr_units)
            left = [c for c in q if tid not in psr_units]
            if left:
                res.errors.append(f"{where}: Java pilot records of unit {tid} not made by "
                                  f"the sim: {left}")
        res.pilot_rolls += len(phase.eject_targets)
        res.pilot_rolls += sum(1 for v in crew_recs.values() for c in v
                               if c["kind"] == "consciousness" and c["roll"] >= 0)

        # --- missiles per salvo, AMS ---
        for o, r in results.items():
            java_salvos = [w["cluster_hits"] for w in attacks.get(id_of[o], [])
                           if w.get("cluster_hits", -1) != -1]
            sim_salvos = [h["missiles"] for h in r.get("hits", []) if "missiles" in h]
            if java_salvos != sim_salvos:
                res.errors.append(f"{where}: missiles per salvo of unit {id_of[o]}: "
                                  f"sim {sim_salvos} java {java_salvos}")
            target = units[1 - o]
            if target.template.has_ams and java_salvos:
                res.ams_phases += 1
                res.multi_salvo_ams += len(java_salvos) > 1
                engaged = sum(1 for h in r.get("hits", []) if h.get("ams_engaged"))
                ja = java_after[target.entity_id]["ammo"]
                jb = pre_units[1 - o]["ammo"]
                java_spent = sum(b["shots_remaining"] - a["shots_remaining"]
                                 for a, b, bin_ in zip(ja, jb, target.template.ammo)
                                 if bin_.weapon_name == "AMS" and not a["destroyed"])
                ams_bin_hit = (any(a["destroyed"] for a, bin_ in zip(ja, target.template.ammo)
                                   if bin_.weapon_name == "AMS")
                               or target.loc_destroyed[target.template.ams_location]
                               or any(hit for hit, bin_ in zip(target.ammo_slot_hit,
                                                               target.template.ammo)
                                      if bin_.weapon_name == "AMS"))
                if not ams_bin_hit and engaged != java_spent:
                    res.errors.append(f"{where}: AMS of unit {target.entity_id} engaged "
                                      f"{engaged} salvo(s) in the sim, Java spent {java_spent} "
                                      f"shot(s)")

        # --- simultaneity bookkeeping (what the fixtures are for) ---
        order = [o for o in ((0, 1) if game.rl_moves_first else (1, 0))]
        java_order = []
        for w in roll_log.get("weapon_attacks", []):
            o = next(o for o, i in id_of.items() if i == w["attacker_id"])
            if o not in java_order:
                java_order.append(o)
        if len(java_order) == 2:
            res.order_checked += 1
            if java_order != order:
                res.errors.append(f"{where}: Java resolves owner {java_order[0]} first, the "
                                  f"sim owner {order[0]} (first mover {first_owner})")
        second = order[1]
        second_hits = len(attacks.get(id_of[second], []))
        if units[second].destroyed and not before[second][1] and second_hits:
            res.dead_unit_hits += second_hits
        if all(u.destroyed for u in units.values()):
            res.mutual_kills += 1
        lost_now = {i for i, (was, now) in enumerate(zip(before[second][0],
                                                         units[second].weapon_destroyed))
                    if now and not was}
        fired = [h["weapon"] for h in results[second].get("hits", []) if h["hit"]]
        lost_names = [units[second].template.weapons[i].name for i in lost_now]
        res.lost_weapon_hits += sum(1 for n in fired if n in lost_names)
        res.tac_rolls += sum(1 for h in roll_log.get("hit_locations", []) if h["roll"] == 2)

        # --- the state after the phase ---
        for o, unit in units.items():
            ju = java_after.get(unit.entity_id)
            if ju is None:
                res.errors.append(f"{where}: unit {unit.entity_id} missing from Java's "
                                  f"next observation")
                continue
            tag = f"{where} unit {unit.entity_id} ({names[o]})"
            # (a unit with both legs gone is no longer an exception: since the
            # 2026-11-25 leg-rule removal the sim keeps it in the game, as Java)
            java_dead = bool(ju.get("destroyed"))
            pilot = bool(ju.get("crew_dead")) and not unit.destroyed
            fell = unit.entity_id in psr_units or unit.entity_id in cooked
            if unit.destroyed != java_dead and not pilot and not fell:
                res.errors.append(f"{tag}: destroyed sim={unit.destroyed} java={java_dead}")
            if unit.entity_id in psr_units or unit.entity_id in cooked:
                res.units_destroyed_only += 1
                continue
            res.units_compared += 1
            jarmor = {a["location"]: a for a in ju["armor"]}
            for loc in Location:
                # every location, destroyed or not, no location masked: a live
                # one exactly, the -3 of overflowed armor included; a destroyed
                # one's sentinels as the sim's 0 (reconstruct.compared_armor)
                sim_vals, java_vals = compared_armor(unit, loc, jarmor[LOC_NAMES[loc]])
                if sim_vals != java_vals:
                    res.errors.append(f"{tag}: {LOC_NAMES[loc]} armor/rear/internal "
                                      f"sim={sim_vals} java={java_vals}")
            java_unit = reconstruct_unit(ju, names[o])
            is_final = terminal is not None and after_obs is terminal.raw_obs
            jhits = (ju.get("crit_state") or {}).get("pilot_hits")
            if jhits is not None and unit.pilot_hits != jhits:
                res.errors.append(f"{tag}: pilot hits sim={unit.pilot_hits} java={jhits} "
                                  f"(sim crew log {unit.crew_log})")
            # In the final observation Java has not yet turned this phase's hits
            # into destroyed equipment (Entity.applyDamage runs at phase end):
            # bins and weapons of lost locations are compared in the other rounds.
            live = [i for i, b in enumerate(unit.template.ammo)
                    if not is_final or not (unit.loc_destroyed[b.location]
                                            or unit.ammo_slot_hit[i])]
            if ([unit.ammo_remaining[i] for i in live]
                    != [java_unit.ammo_remaining[i] for i in live]):
                res.errors.append(f"{tag}: ammunition sim={unit.ammo_remaining} "
                                  f"java={java_unit.ammo_remaining}")
            def lost(u):
                # Two weapons of one name in one location are one slot label to
                # the roll log; weapons of a lost location are gone either way.
                return sorted((w.name, int(w.location))
                              for i, w in enumerate(u.template.weapons)
                              if u.weapon_destroyed[i] and not unit.loc_destroyed[w.location])
            if not is_final and lost(unit) != lost(java_unit):
                res.errors.append(f"{tag}: destroyed weapons sim={unit.weapon_destroyed} "
                                  f"java={java_unit.weapon_destroyed}")
        if buildings:
            for b in (after_obs.get("board") or {}).get("buildings") or []:
                if b.get("bridge"):
                    continue
                x, y = b["x"], b["y"]
                res.buildings_compared += 1
                if game.board._bldg_cf[x][y] != b["cf"]:
                    res.errors.append(f"{where}: building ({x}, {y}) CF sim "
                                      f"{game.board._bldg_cf[x][y]} java {b['cf']}")
            res.building_events += len(roll_log.get("building_events") or [])
        if len(res.errors) > n_err:
            res.errors.append(f"{where}: ^ plans rl={rl_result.get('hits')} "
                              f"opp={opp_results[0].get('hits')}")
    return res
