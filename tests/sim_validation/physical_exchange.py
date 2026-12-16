"""Physical-attack and fall resolution against Java, on Java's dice.

Java side: single-bot games against the real Princess, whose weapons are all
destroyed, so kicks and punches are her only attacks. She starts next to an RL
unit that stands still (or stays down once it has fallen) and never fires
(``firing_strategy="none"``); the RL unit has thin armor, so the hits go
internal, roll critical hits, blow off limbs, and the kicked unit falls. Her
games are not reproducible from a seed (``tests/sim_validation/coverage.py``),
so a fixture plays seeded games until its coverage floor is met; the replay
needs no reproducibility, only the record of the game played.

The observation after round *r* carries round *r*'s firing report (both units
as the firing phase found them) and the roll log of everything resolved since
the previous observation, in one sequence (``seq``): Princess's movement in
*r* when she moved after the RL unit, the physical phase, its piloting rolls
and falls, and, after the next initiative record, her move in *r* + 1 when she
moves first.

Sim side: both units are rebuilt as the physical phase found them (the
previous observation's state, the firing report's position, facing, movement
and armor), put into a ``Game`` and ``Game._resolve_physical()`` runs, with
Java's attack in place of the sim's own choice (Princess's choice is ported and
validated elsewhere: ``tests/test_val_melee_elevation.py``,
``tests/test_princess_physical.py``), on Java's dice:

* the to-hit roll of every attack, given to the attack Java's record belongs
  to (kick / punch, left / right); a single punch draws both arms' rolls as
  Java does (``pr.roll`` / ``pr.rollRight``, TWGameManager.java:28485, 28591),
  so the replay gives the unused one a filler (``_UNUSED_ROLL``) -- the order
  of the draws in Java's stream is checked by ``physical_stream.py``,
* every hit-location roll (1d6 on the kick and punch tables, 2d6 on the
  full-body table), with Java's table and side,
* every critical roll and the slots it destroyed (``fire_exchange._java_dice``),
* every piloting roll of the phase's end (``resolvePilotingRolls``), the fall
  direction die (from the facing Java gives the fallen unit), the fall's hit
  locations and critical rolls, the roll to avoid pilot damage and the
  consciousness rolls.

What must then be equal, exactly: every to-hit number (the one each attack
resolves on: Java fixes it at declaration), hit or miss, damage,
hit table and side, location; every critical roll applied where Java applied
it; the triggers, base roll and target of every piloting roll and the number
of rolls; the fall (facing, side, damage groups); the pilot rolls; that every
recorded roll was used and no roll was made that Java did not make; the order
the attacks resolve in; and the state of both units in the next observation
(armor, rear armor and structure per location, engine / gyro / sensor / life
support hits, actuators, heat sinks, weapons, ammunition, pilot hits, prone,
facing, destroyed); and, after the phase, every unit's heat after the heat
phase (``Game._resolve_heat`` with Java's wake-up rolls; phases with a heat-phase
roll are not compared), so that an engine hit by a kick heats the unit that
round (HeatResolver.java:338).

Roles swapped (``swap=True``): the same phases replayed with Java's Princess
unit as the sim's RL unit and Java's RL unit as the sim's opponent (Princess's
own attack off, ``Game.princess_physical``): Java's attack is the RL unit's
declaration through the RL physical API (``Game.rl_physical_phase`` lists the
options, Java's attack must be one of them, ``Game.resolve_physical_phase``
declares and resolves it), on the same dice, with the same comparisons. It pins
the RL side's plumbing on Java's dice -- the declaration, the attribution of the
attack to the RL unit, the RL unit's to-hit numbers, damage, tables, the piloting
rolls of a kick it lands or misses and its fall -- not an RL decision Java made
(the RL client never attacks physically in Java).

The order of the end-of-phase piloting rolls between units: the sim loops the
RL unit, then the opponents (``_resolve_physical``); Java loops
``inGameTWEntities`` (TWGameManager.java:17533). Each replay records the order in
which the sim resolves the units with records and compares it with Java's record
order (``psr_order_phases`` counts the phases where two units rolled).

Not replayed (skipped and counted): rounds with weapon fire, rounds in which a
unit fell in the movement phase (its damage is in the same roll log, ahead of
the physical phase; getting-up falls are replayed in ``test_val_get_up.py``).
A unit that moves before the next observation (Princess moving first in round
*r* + 1 with a roll of her own) is compared up to its piloting rolls only.
"""

from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field

from megamek_gym.sim import game_combat, game_psr, melee
from megamek_gym.sim.game import Game
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.fire_exchange import (
    ExchangeResult, _compare_phase_psrs, _Dice, _java_after, _java_dice, _Phase, explosion_records,
    _sync_spent_slots,
)
from tests.sim_validation.fire_plan import _apply_fire_state, unit_name
from tests.sim_validation.reconstruct import compared_armor, reconstruct_unit
from tests.sim_validation.test_unit_template import _java_slot_label

HBK, PRETA, TBT, JR7D = ("Hunchback HBK-4G", "Preta C-PRT-O Invictus",
                         "Trebuchet TBT-5S", "Jenner JR7-D")
_ALL = ("HD", "CT", "LT", "RT", "LA", "RA", "LL", "RL")
# Two points of armor everywhere but the head (a punch to a bare head ends the
# game): kicks go internal at once, critical rolls, limbs blown off, the
# kicked unit falls onto damaged locations.
THIN = {"armor": {k: 2 for k in _ALL if k != "HD"}}
# Down for good (no legs) with thin armor: every kick on the full-body table
# (through-armor criticals on a 2, rear hits).
PRONE = {"prone": True, "destroy_locations": ["RL", "LL"],
         "armor": {k: 2 for k in ("CT", "LT", "RT", "LA", "RA")}}
# Down for good, nothing left but the head and a thinly armored center torso:
# every hit off the head moves inward to the center torso.
ENGINE = {"prone": True, "destroy_locations": ["RL", "LL", "LA", "RA", "LT", "RT"],
          "armor": {"CT": 2}, "heat": 7}

KO = {"armor": {k: 2 for k in ("LA", "RA", "LT", "RT")}, "crew_hits": 4}
# ENGINE without the heat, and center-torso slots of an earlier phase hit and
# destroyed on the server's copy too (``crit_state_on_server``): engine slots
# 0 and 1 (two engine hits) and the four gyro slots 3-6. The Trebuchet's
# hittable center-torso slots are then its four other engine slots, so a
# critical roll of 10+ takes a third engine hit and then a fourth: Java keeps
# an engine slot hittable until it is hit (``CriticalSlot.isHittable``), a
# third engine hit or not.
ENGINE_SLOTS = {**{k: v for k, v in ENGINE.items() if k != "heat"},
                "crit_state": {"slots": {"CT": [0, 1, 3, 4, 5, 6]}},
                "crit_state_on_server": True}

_WOODLAND = "Map Set 6/16x17 Woodland"
_DESERT = "Map Set 3/16x17 Desert Mountain 2"
# name -> (RL unit (target), Princess's unit, board, RL hex, Princess's hex,
# RL unit's injected state, rounds). Princess's weapons are all destroyed.
# Woodland (5, 4) is a level-3 hilltop whose six neighbours are all level 2;
# Desert Mountain 2 (8, 3) is a level-3 pit with five level-4 neighbours (and
# (7, 2) on its level): kicks one level down, on the punch table
# (KickAttackAction.java:337-343), wherever Princess stands next to it.
PHYSICAL_FIXTURES = {
    "physical_jenner_flat": (JR7D, JR7D, _WOODLAND, (8, 8), (8, 9), THIN, 14),
    "physical_jenner_pit": (JR7D, JR7D, _DESERT, (8, 3), (8, 4), THIN, 14),
    "physical_hunchback_flat": (HBK, HBK, _WOODLAND, (8, 8), (8, 9), THIN, 14),
    "physical_hunchback_hill": (HBK, HBK, _WOODLAND, (5, 5), (5, 4), THIN, 14),
    "physical_hunchback_pit": (HBK, HBK, _DESERT, (8, 3), (8, 4), THIN, 14),
    # a Preta's left arm has a hand and no weapon: punches
    "physical_preta_hunchback": (HBK, PRETA, _WOODLAND, (8, 8), (8, 9), THIN, 14),
    "physical_trebuchet_jenner": (JR7D, TBT, _WOODLAND, (5, 5), (5, 4), THIN, 14),
    "physical_jenner_prone": (TBT, JR7D, _WOODLAND, (8, 8), (8, 9), PRONE, 14),
    # Princess's left arm destroyed (_OPP_STATE) and the RL unit on the hilltop:
    # she cannot kick up a level, so she punches it with her right arm alone
    # (Java draws both arms' to-hit rolls for every punch and resolves a right
    # one on the second, TWGameManager.java:28556-28561, 11612)
    "physical_punch_right": (HBK, HBK, _WOODLAND, (5, 4), (5, 5), THIN, 14),
    # the same with her right arm destroyed: a left punch alone, its to-hit roll
    # the first of the two Java draws
    "physical_punch_left": (HBK, HBK, _WOODLAND, (5, 4), (5, 5), THIN, 14),
    # a Trebuchet down for good with only its head and center torso left, held
    # at heat 7 before every move (_STEP_STATE): every kick but a 12 lands on
    # the center torso, and the engine's +5 of a critical hit taken in the
    # physical phase shows in the heat phase of the same round
    # (HeatResolver.java:338). Heat 7 is 3 under its capacity (the 10 engine
    # sinks left of 18), so the heat phase's orders part: the engine's heat
    # added before dissipating (Java: heatBuildup, :338, added to the heat at
    # :477, dissipation after) gives max(0, 7 + 5 * hits - 10) = 0 / 2 / 7 for
    # 0 / 1 / 2 engine hits, dissipating first 0 / 5 / 10, none at all 0 / 0 / 0
    # (at heat 10, the capacity, the first two agree: 0 / 5 / 10)
    "physical_engine_heat": (TBT, JR7D, _WOODLAND, (8, 8), (8, 9), ENGINE, 20),
    # a pilot with four hits: a head hit knocks it out at once, so a double
    # punch's left arm can leave the right arm's target immobile (-4) -- a number
    # Java fixed at declaration (preTreatPhysicalAttack). Thin arms and side
    # torsos make Princess punch (PhysicalCalculator.punchThroughMod) rather
    # than kick; the center torso and the legs keep their armor, so the game
    # lasts until a head hit.
    "physical_hunchback_ko": (HBK, HBK, _WOODLAND, (8, 8), (8, 9), KO, 20),
    # a Trebuchet down for good with its head and center torso only, two engine
    # hits and a destroyed gyro (ENGINE_SLOTS), kicked by a Jenner: a critical
    # roll of 10+ on the center torso hits the engine twice
    "physical_engine_slots": (TBT, JR7D, _WOODLAND, (8, 8), (8, 9), ENGINE_SLOTS, 20),
}
# Princess's unit's injected state beyond her destroyed weapons, and the RL
# unit's state sent again before every RL move (collector ``step_state``)
_OPP_STATE = {"physical_punch_right": {"destroy_locations": ["LA"]},
              "physical_punch_left": {"destroy_locations": ["RA"]}}
_STEP_STATE = {"physical_engine_heat": {"heat": 7}}
# seeded games a fixture may play to meet its coverage floor, where conftest's
# COVERAGE_TRIES is too few (the left punch's knock-out: about one game in four)
PHYSICAL_TRIES = {"physical_hunchback_ko": 20, "physical_engine_slots": 20}
PHYSICAL_PORT = 150          # conftest port offsets 150 .. 157 (the first eight)
# the fixtures added after the first eight (150 + 8 = 158, 159, then 145: the
# offsets from 160 on belong to the water traces)
_EXTRA_PORTS = {"physical_punch_right": 158, "physical_engine_heat": 159,
                "physical_hunchback_ko": 145, "physical_punch_left": 146,
                "physical_engine_slots": 147}


# What ``validate_physical_trace`` reads of an observation: the fields a stored
# game keeps (``game_record``; tests/data/physical_trebuchet_jenner_games.json.gz)
RECORD_FIELDS = ("units", "final_units", "firing_report", "roll_log", "round",
                 "terminated", "truncated")


def game_record(trace) -> dict:
    """A collected game as a stored replay record: its seed and every
    observation cut to ``RECORD_FIELDS`` (the board, the legal-move lists and
    the rest are not read by the replay)."""
    return {"seed": trace.config.rng_seed,
            "obs": [{k: s.raw_obs[k] for k in RECORD_FIELDS if k in s.raw_obs}
                    for s in trace.steps]}


def trace_from_record(record: dict):
    """A stored replay record as the trace ``validate_physical_trace`` reads."""
    from types import SimpleNamespace
    return SimpleNamespace(steps=[SimpleNamespace(raw_obs=o, step_idx=i)
                                  for i, o in enumerate(record["obs"])])


def physical_port(name: str) -> int:
    """The conftest port offset of a physical fixture."""
    if name in _EXTRA_PORTS:
        return _EXTRA_PORTS[name]
    return PHYSICAL_PORT + list(PHYSICAL_FIXTURES).index(name)


def fixture_board(megamek_dir: str, name: str):
    """The sim board of a fixture."""
    from pathlib import Path
    from megamek_gym.sim.board import BOARD, Board
    board = PHYSICAL_FIXTURES[name][2]
    if board == _WOODLAND:
        return BOARD
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / (board + ".board"))


def collect_physical_trace(megamek_dir: str, port: int, name: str, seed: int):
    """One game of ``PHYSICAL_FIXTURES`` (module docstring)."""
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    from tests.sim_validation.collector import collect_game_trace
    rl, opp, board, rl_xy, opp_xy, state, rounds = PHYSICAL_FIXTURES[name]
    # every weapon of Java's list (the Preta's AMS is one there, equipment in
    # the sim template)
    tmpl = UNIT_TEMPLATES[opp]
    ents = [{"owner": 1, "weapons_destroyed": list(range(len(tmpl.weapons) + tmpl.has_ams)),
             **_OPP_STATE.get(name, {})}]
    if state:
        ents.append(dict(owner=0, **state))
    step = _STEP_STATE.get(name)
    return collect_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=rounds, rl_unit=rl, opponent_unit=opp,
        board=board, rl_fixed_coords=rl_xy, opponent_fixed_coords=opp_xy,
        firing_strategy="none", rng_seed=seed, initial_state={"entities": ents},
        step_state=None if step is None else {"entities": [dict(owner=0, **step)]})


# What each fixture is for, beyond three physical hits and a critical roll
# (the coverage floor its seeded games are played until; Princess's games are
# not reproducible, tests/sim_validation/coverage.py).
_NEEDS = {
    "physical_jenner_flat": ("kick",),
    "physical_jenner_pit": ("kick on the punch table",),
    "physical_hunchback_flat": ("punch hit",),
    "physical_hunchback_hill": ("kick",),
    "physical_hunchback_pit": ("kick on the punch table",),
    "physical_preta_hunchback": ("kick", "fall"),
    "physical_trebuchet_jenner": (),
    "physical_jenner_prone": ("hit on the full-body table",),
    "physical_punch_right": ("single right punch hit",),
    "physical_punch_left": ("single left punch hit",),
    "physical_engine_heat": ("engine hit in a physical phase",),
    "physical_hunchback_ko": ("pilot knocked out between two punches",),
    "physical_engine_slots": ("engine slot hit after a third engine hit",),
}


_ONE_HIT_ENOUGH = ("physical_engine_slots",)


def physical_requirement(name: str):
    """Coverage floor of one fixture game (``_NEEDS``)."""
    def need(trace) -> list[str]:
        logs = [s.raw_obs.get("roll_log") or {} for s in trace.steps]
        pas = [a for log in logs for a in log.get("physical_attacks", [])]
        hit_tables = {(h["table"]) for log in logs for h in log.get("hit_locations", [])}
        missing = []
        # the engine-slot game ends with the unit's engine (fourth hit) as
        # soon as the rule is reached, often on the first hit
        if sum(a["hit"] for a in pas) < 3 and name not in _ONE_HIT_ENOUGH:
            missing.append("three physical hits")
        if not any(log.get("crits") for log in logs):
            missing.append("a critical roll")
        have = {
            "kick": any(a["attack_type"].startswith("kick") for a in pas),
            "punch hit": any(a["hit"] and a["attack_type"].startswith("punch") for a in pas),
            "kick on the punch table": any(
                a["hit"] and a["attack_type"].startswith("kick") and any(
                    h["seq"] == a["seq"] - 1 and h["table"] == "punch"
                    for h in log.get("hit_locations", []))
                for log in logs for a in log.get("physical_attacks", [])),
            "hit on the full-body table": "normal" in hit_tables,
            "fall": any(p.get("fall_facing", -1) != -1 and p.get("base_modifier_count", -1) >= 0
                        for log in logs for p in log.get("psrs", [])),
            **{f"single {arm} punch hit": any(
                [a["attack_type"] for a in log.get("physical_attacks", [])] == [f"punch_{arm}"]
                and log["physical_attacks"][0]["hit"] for log in logs) for arm in ("left", "right")},
            # in a round the game goes on after (its heat phase is compared)
            "engine hit in a physical phase": any(
                any("Engine" in x for x in c.get("crits_applied", [])) and any(
                    a["seq"] < c["seq"] for a in log.get("physical_attacks", []))
                for s, log in zip(trace.steps, logs)
                if not (s.raw_obs.get("terminated") or s.raw_obs.get("truncated"))
                for c in log.get("crits", [])),
            "pilot knocked out between two punches": any(_knocked_out_between(log)
                                                         for log in logs),
            "engine slot hit after a third engine hit": _fourth_engine_hit(trace, logs),
        }
        missing += [f"a {k}" for k in _NEEDS[name] if not have[k]]
        return missing
    return need


def _fourth_engine_hit(trace, logs) -> bool:
    """An engine critical hit on a unit that has three engine hits already:
    each roll log's critical records in order, from the units' engine hits
    in the observation before it (``crit_state.engine_hits``)."""
    for prev, log in zip(trace.steps, logs[1:]):
        hits = {u["id"]: (u.get("crit_state") or {}).get("engine_hits", 0)
                for u in prev.raw_obs.get("units", [])}
        for c in log.get("crits", []):
            for name in c.get("crits_applied", []):
                if "Engine" in name:
                    if hits.get(c["entity_id"], 0) >= 3:
                        return True
                    hits[c["entity_id"]] = hits.get(c["entity_id"], 0) + 1
    return False


def _knocked_out_between(log: dict) -> bool:
    """A double punch whose left punch knocked the target's pilot out before
    the right one resolved (a failed consciousness roll between the two)."""
    pas = {a["attack_type"]: a for a in log.get("physical_attacks", [])}
    if set(pas) != {"punch_left", "punch_right"}:
        return False
    lo, hi = sorted((pas["punch_left"]["seq"], pas["punch_right"]["seq"]))
    return any(c["kind"] == "consciousness" and not c["passed"] and lo < c["seq"] < hi
               for c in log.get("crew_rolls", []))


# ---------------------------------------------------------------------------
# Java's records of one round
# ---------------------------------------------------------------------------

_KINDS = ("weapon_attacks", "hit_locations", "crits", "psrs", "physical_attacks",
          "crew_rolls", "crew_damage", "heat_checks")
# Java attack -> the sim's (kind, arm or leg index): index 0 right, 1 left
_ATTACKS = {"kick_left": ("kick", 1), "kick_right": ("kick", 0),
            "punch_left": ("punch", 1), "punch_right": ("punch", 0)}


def _split(roll_log: dict) -> tuple[dict, dict]:
    """The roll log as (this round's records, the next round's), cut at the
    initiative record."""
    init = roll_log.get("initiative")
    cut = init["seq"] if init else float("inf")
    now = {k: [r for r in roll_log.get(k, []) if r["seq"] < cut] for k in _KINDS}
    nxt = {k: [r for r in roll_log.get(k, []) if r["seq"] > cut] for k in _KINDS}
    return now, nxt


def _java_choice(attacks: list[dict]) -> dict:
    """Java's attacks of one attacker as the sim's attack dict."""
    types = sorted(a["attack_type"] for a in attacks)
    if types == ["punch_left", "punch_right"]:
        return {"attack_type": "double_punch", "arm_or_leg_idx": -1}
    assert len(types) == 1, types
    kind, idx = _ATTACKS[types[0]]
    return {"attack_type": kind, "arm_or_leg_idx": idx}


def _sim_choice_key(att: dict | None) -> tuple | None:
    if att is None:
        return None
    if att["attack_type"] == "double_punch":
        return ("double_punch",)
    return (att["attack_type"], att["arm_or_leg_idx"])


# the stand-in for the unused arm's roll of a single punch (any 2d6 value)
_UNUSED_ROLL = 7


class _PhysDice(_Dice):
    """Java's dice; also the fall-direction die (``randint(0, 5)``)."""

    def randint(self, a: int, b: int) -> int:
        if (a, b) == (1, 6):
            return super().randint(a, b)
        assert (a, b) == (0, 5), (a, b)
        if not self.q:
            self.errors.append(f"{self.where}: the sim rolls a fall direction Java has no record of")
            return 0
        v = self.q.popleft()
        if not 0 <= v <= 5:
            self.errors.append(f"{self.where}: the sim rolls a fall direction where the next "
                               f"Java die is {v}")
            return 0
        return v


@dataclass
class PhysicalResult(ExchangeResult):
    rounds: int = 0                 # physical phases replayed
    physical: int = 0               # Java physical attacks replayed
    physical_hits: int = 0
    falls: int = 0                  # falls replayed (end-of-phase piloting rolls)
    fall_groups: int = 0            # 5-point fall damage groups located
    pilot_avoid: int = 0            # rolls to avoid pilot damage after a fall
    choice_agree: int = 0           # the sim's own choice of attack = Java's
    choice_differ: list = field(default_factory=list)
    tables: Counter = field(default_factory=Counter)   # (attack, table, side) -> hits
    attack_kinds: Counter = field(default_factory=Counter)
    states_compared: int = 0
    partial_states: int = 0         # compared up to the piloting rolls only
    spot_checked: int = 0           # rounds whose report shows Princess's spot action
    double_punches: int = 0         # double punches replayed (left arm first)
    double_both_hit: int = 0        # ... with both punches landing
    blown_off_sink_limbs: int = 0   # limbs blown off with working heat sinks in them
    blown_off_checked: int = 0      # Java's 12s on a limb, sim's outcome compared
    limb_mounts_compared: int = 0   # weapons of a lost location: mount state vs Java's record
    psr_order_phases: int = 0       # phases in which two units made end-of-phase rolls
    rl_declared: int = 0            # swap: Java's attack declared by the sim's RL unit
    heat_compared: int = 0          # unit heats compared after the heat phase
    records_only: int = 0           # rounds with Java's records and no state after (a game's last)
    engine_hit_rounds: int = 0      # ... of a unit whose engine was hit in the physical phase

    def summary(self) -> str:
        return (f"{self.rounds} physical phases, {self.physical} attacks ({self.physical_hits} hits: "
                f"{dict(self.attack_kinds)}), {self.crit_rolls} crit rolls "
                f"({self.tac_rolls} through-armor), limbs blown off {self.blown_off} ({self.blown_off_checked} outcomes compared), "
                f"PSR records {self.psr_rolls}, falls {self.falls} ({self.fall_groups} groups), "
                f"pilot-avoid rolls {self.pilot_avoid}, pilot rolls {self.pilot_rolls}, "
                f"{self.states_compared} unit states exact ({self.partial_states} partial), "
                f"choice agrees {self.choice_agree} / differs {len(self.choice_differ)}, "
                f"tables {dict(sorted(self.tables.items()))}, {len(self.skipped)} skipped; "
                f"double punches {self.double_punches} ({self.double_both_hit} both landing), "
                f"limbs blown off with sinks {self.blown_off_sink_limbs}; "
                f"heats {self.heat_compared} ({self.engine_hit_rounds} after a physical-phase "
                f"engine hit); {len(self.errors)} errors")


@contextmanager
def _java_physical(phase: _Phase, res: PhysicalResult, dice: _PhysDice, game: Game,
                   java_attacks: list[dict], java_psrs: dict[int, list], where: str,
                   swap: bool = False):
    """Route the physical phase's dice to Java's records (module docstring).
    *swap*: the attack is the sim RL unit's declaration (``resolve_physical_phase``);
    the to-hit dice are routed from its declaration on, not from the choice."""
    errors = res.errors
    orig = dict(select=game_combat.select_best_physical, declare=game_combat.declare_physical_attack,
                kick_tn=melee.compute_kick_tn, punch_tn=melee.compute_punch_tn,
                loc=melee.roll_hit_location, melee_loc=melee.roll_melee_hit_location,
                fall_loc=game_psr.roll_hit_location, avoid=game_psr.pilot_avoid_fall_damage,
                part=melee._resolve_part)
    orig_psrs = game._resolve_pending_psrs
    by_key = {_ATTACKS[a["attack_type"]]: a for a in java_attacks}
    state = {"current": None, "resolving": False, "fall_unit": None, "order": [],
             "psr_order": []}

    def select(attacker, target, rng=None, **kw):
        # the sim's own choice, for the record (not compared: ported and
        # validated elsewhere); then Java's
        mine = orig["select"](attacker, target, None, **kw)
        java = _java_choice([a for a in java_attacks if a["attacker_id"] == attacker.entity_id])
        if _sim_choice_key(mine) == _sim_choice_key(java):
            res.choice_agree += 1
        else:
            res.choice_differ.append((where, _sim_choice_key(mine), _sim_choice_key(java)))
        if swap:
            # the rule choice of the RL unit's phase (no dice): the sim's own
            return mine
        state["resolving"] = True
        return java

    def declare(attacker, *a, **kw):
        # swap: the RL unit's declaration fixes its to-hit numbers and rolls
        state["resolving"] = True
        return orig["declare"](attacker, *a, **kw)

    def tn_hook(kind, fn):
        def wrapper(attacker, target, idx, board=None, *a, **kw):
            tn = fn(attacker, target, idx, board, *a, **kw)
            if not state["resolving"]:
                return tn
            rec = by_key.get((kind, idx))
            if rec is None:
                errors.append(f"{where}: the sim resolves a {kind} with "
                              f"{'left' if idx else 'right'} limb Java did not make")
                dice.push2d6(2)
                return tn
            res.physical += 1
            res.attack_kinds[rec["attack_type"]] += 1
            if tn != rec["to_hit_tn"]:
                errors.append(f"{where}: {rec['attack_type']} to-hit sim {tn}, Java {rec['to_hit_tn']}")
            dmg = (melee.kick_damage if kind == "kick" else melee.punch_damage)(attacker, idx, board)
            if rec["hit"]:
                res.physical_hits += 1
                if dmg != rec["damage"]:
                    errors.append(f"{where}: {rec['attack_type']} damage sim {dmg}, Java {rec['damage']}")
            # the to-hit roll, drawn at declaration (the sim declares every
            # attack before resolving any, as Java's preTreatPhysicalAttack);
            # a punch with one arm draws the other arm's roll too, unused, in
            # Java's order (pr.roll left, pr.rollRight right,
            # TWGameManager.java:28485, 28591): its value is not in Java's
            # records (TestDiceStream reads it from Java's dice stream)
            single_punch = kind == "punch" and ("punch", 1 - idx) not in by_key
            if single_punch and idx == 0:
                dice.push2d6(_UNUSED_ROLL)
            dice.push2d6(rec["to_hit_roll"])
            if single_punch and idx == 1:
                dice.push2d6(_UNUSED_ROLL)
            return tn
        return wrapper

    def resolve_part(attacker, target, part, *a, **kw):
        # one kick / punch resolving: its Java record from here on
        rec = by_key.get((part["kind"], part["idx"]))
        if rec is not None:
            state["current"] = rec
            state["order"].append(rec["seq"])
            # the number the attack resolves on: Java's, fixed at declaration
            # (preTreatPhysicalAttack), whatever an earlier attack of the phase did
            if part["tn"] != rec["to_hit_tn"]:
                errors.append(f"{where}: {rec['attack_type']} resolves on to-hit "
                              f"{part['tn']}, Java {rec['to_hit_tn']}")
            if rec["hit"]:
                # the attack's own critical rolls first (written after the
                # attack's record, before the next attack's first record),
                # whatever order the sim resolves the attacks in
                own = [c for c in phase.crits.get(rec["target_id"], [])
                       if rec["seq"] < c["seq"] < _next_boundary(rec)]
                rest = [c for c in phase.crits.get(rec["target_id"], []) if c not in own]
                phase.crits[rec["target_id"]] = own + rest
        return orig["part"](attacker, target, part, *a, **kw)

    def _next_boundary(rec):
        later = [a["seq"] - (1 if a["hit"] else 0) for a in java_attacks if a["seq"] > rec["seq"]]
        later += [p["seq"] for v in java_psrs.values() for p in v if p["seq"] > rec["seq"]]
        return min(later, default=float("inf"))

    def _pop_location(target_id, table, side, what, attack=None):
        q = phase.hit_locs.get(target_id)
        if attack is not None and q:
            # the attack's own location: the record just before the attack's
            # (Java writes the attack after locating it), whatever the order
            # the sim resolves the attacks in
            own = [h for h in q if h["seq"] == attack["seq"] - 1]
            if own:
                q.remove(own[0])
                q.appendleft(own[0])
        if not q:
            errors.append(f"{where}: the sim rolls a {what} hit location on unit {target_id} "
                          f"Java has no record of")
            return None
        rec = q.popleft()
        if rec["table"] != table or rec["side"] != side:
            errors.append(f"{where}: {what} hit on unit {target_id}: sim table {table} / {side}, "
                          f"Java {rec['table']} / {rec['side']} (roll {rec['roll']}, {rec['location']})")
        return rec

    def melee_loc(attack_type, side, rng=None):
        cur = state["current"]
        rec = _pop_location(cur["target_id"], attack_type, side, cur["attack_type"], cur)
        if rec is None:
            dice.q.append(1)
            return orig["melee_loc"](attack_type, side, dice)
        dice.q.append(rec["roll"])
        loc = orig["melee_loc"](attack_type, side, dice)
        _check_loc(cur, rec, loc)
        return loc

    def _check_loc(cur, rec, loc):
        res.tables[(cur["attack_type"].split("_")[0], rec["table"], rec["side"])] += 1
        if LOC_NAMES[loc] != rec["location"] or rec["location"] != cur["hit_location"]:
            errors.append(f"{where}: {cur['attack_type']} roll {rec['roll']} on the "
                          f"{rec['table']} / {rec['side']} table: sim {LOC_NAMES[loc]}, Java "
                          f"{rec['location']} (attack record {cur['hit_location']})")

    def normal_loc(side, rng=None):
        # the full-body table: a kick or punch at a prone target
        cur = state["current"]
        rec = _pop_location(cur["target_id"], "normal", side, cur["attack_type"], cur)
        dice.push2d6(rec["roll"] if rec else 7)
        dice.cluster_roll = False
        out = orig["loc"](side, dice)
        if rec:
            _check_loc(cur, rec, out[0])
        return out

    def fall_loc(side, rng=None):
        uid = state["fall_unit"]
        rec = _pop_location(uid, "normal", side, "fall")
        dice.push2d6(rec["roll"] if rec else 7)
        out = orig["fall_loc"](side, dice)
        res.fall_groups += 1
        if rec and LOC_NAMES[out[0]] != rec["location"]:
            errors.append(f"{where}: fall of unit {uid}: roll {rec['roll']} on the {side} "
                          f"table gives {LOC_NAMES[out[0]]} in the sim, Java {rec['location']}")
        return out

    def avoid(unit, avoid_target, fall_height, rng=None):
        q = phase.crew.get(unit.entity_id, deque())
        if not q or q[0]["kind"] != "fall_avoid":
            errors.append(f"{where}: the sim rolls to avoid pilot damage for unit "
                          f"{unit.entity_id}, Java's next crew record is {q[0] if q else None}")
        else:
            rec = q.popleft()
            res.pilot_avoid += 1
            if rec["roll"] >= 0:
                dice.push2d6(rec["roll"])
            out = orig["avoid"](unit, avoid_target, fall_height, dice)
            # the target the sim rolled on (an unconscious pilot's automatic
            # failure, the height of the fall included)
            if out["pilot_avoid_target"] != rec["target"]:
                errors.append(f"{where}: roll to avoid pilot damage of unit {unit.entity_id}: "
                              f"target sim {out['pilot_avoid_target']}, Java {rec['target']}")
            return out
        return orig["avoid"](unit, avoid_target, fall_height, dice)

    def resolve_psrs(unit):
        java = java_psrs.get(unit.entity_id, [])
        if java:
            state["psr_order"].append(unit.entity_id)
        tag_units = {unit.owner: unit}
        _compare_phase_psrs(res, where, tag_units, {"psrs": java})
        for p in java:
            if p["roll"] >= 0:
                dice.push2d6(p["roll"])
        falls = [p for p in java if p["fall_facing"] != -1]
        if falls:
            res.falls += 1
            dice.q.append((falls[-1]["fall_facing"] - unit.facing) % 6)
        state["fall_unit"] = unit.entity_id
        out = orig_psrs(unit)
        state["fall_unit"] = None
        if bool(out) != bool(falls):
            errors.append(f"{where}: unit {unit.entity_id} falls in the sim: {bool(out)}, "
                          f"Java: {bool(falls)}")
        if dice.q:
            errors.append(f"{where}: {len(dice.q)} of Java's dice for unit {unit.entity_id}'s "
                          f"piloting rolls and fall not used by the sim")
            dice.q.clear()
        return out

    game_combat.select_best_physical = select
    if swap:
        game_combat.declare_physical_attack = declare
    melee.compute_kick_tn = tn_hook("kick", orig["kick_tn"])
    melee.compute_punch_tn = tn_hook("punch", orig["punch_tn"])
    melee._resolve_part = resolve_part
    melee.roll_hit_location, melee.roll_melee_hit_location = normal_loc, melee_loc
    game_psr.roll_hit_location, game_psr.pilot_avoid_fall_damage = fall_loc, avoid
    game._resolve_pending_psrs = resolve_psrs
    try:
        yield state
    finally:
        game_combat.select_best_physical = orig["select"]
        game_combat.declare_physical_attack = orig["declare"]
        melee.compute_kick_tn, melee.compute_punch_tn = orig["kick_tn"], orig["punch_tn"]
        melee._resolve_part = orig["part"]
        melee.roll_hit_location, melee.roll_melee_hit_location = orig["loc"], orig["melee_loc"]
        game_psr.roll_hit_location = orig["fall_loc"]
        game_psr.pilot_avoid_fall_damage = orig["avoid"]
        del game._resolve_pending_psrs


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

_CRIT_FIELDS = ("engine_hits", "gyro_hits", "sensor_hits", "life_support_hits", "pilot_hits",
                "hip_hits", "leg_actuator_hits", "shoulder_destroyed", "upper_arm_destroyed",
                "lower_arm_destroyed")


def _compare_state(res: PhysicalResult, tag: str, unit, ju: dict, name: str, is_final: bool,
                   compare_facing: bool) -> None:
    java = reconstruct_unit(ju, name)
    jarmor = {a["location"]: a for a in ju["armor"]}
    for loc in Location:
        # every location, destroyed or not, no location masked: a live one
        # exactly, the -3 of overflowed armor included; a destroyed one's
        # sentinels as the sim's 0 (reconstruct.compared_armor)
        sim_vals, java_vals = compared_armor(unit, loc, jarmor[LOC_NAMES[loc]])
        if sim_vals != java_vals:
            res.errors.append(f"{tag}: {LOC_NAMES[loc]} armor/rear/internal sim={sim_vals} "
                              f"java={java_vals}")
    if bool(ju.get("destroyed")) != unit.destroyed:
        res.errors.append(f"{tag}: destroyed sim={unit.destroyed} java={bool(ju.get('destroyed'))}")
    if unit.destroyed:
        return
    # facing: Princess turns in her next move before the observation when she
    # moves first, so only a unit that fell here or the RL unit (it has not
    # moved yet) is compared on it
    for f in ("prone", "facing") if compare_facing else ("prone",):
        if getattr(unit, f) != getattr(java, f):
            res.errors.append(f"{tag}: {f} sim={getattr(unit, f)} java={getattr(java, f)}")
    if ju.get("crit_state"):
        for f in _CRIT_FIELDS:
            s, j = getattr(unit, f), getattr(java, f)
            if f in ("hip_hits", "leg_actuator_hits", "shoulder_destroyed",
                     "upper_arm_destroyed", "lower_arm_destroyed"):
                # a limb that is gone: its actuators are Java's destroyed
                # location, not hits (compared through the armor above)
                s = [v for v, loc in zip(s, _LIMBS[f]) if not unit.loc_destroyed[loc]]
                j = [v for v, loc in zip(j, _LIMBS[f]) if not unit.loc_destroyed[loc]]
            if s != j:
                res.errors.append(f"{tag}: {f} sim={s} java={j}")
        # heat sinks as what they dissipate (Java's count of destroyed sinks
        # leaves out the missing ones of a limb blown off, which keep
        # dissipating; the capacity is what the heat phase reads)
        jcap = ju["crit_state"].get("heat_capacity")
        if jcap is not None and unit.heat_capacity != jcap:
            res.errors.append(f"{tag}: heat capacity sim={unit.heat_capacity} java={jcap}")
    if "mp_jump" in ju and unit.jump_mp != ju["mp_jump"]:
        res.errors.append(f"{tag}: jump MP sim={unit.jump_mp} java={ju['mp_jump']}")
    if "crew_unconscious" in ju and unit.unconscious != java.unconscious:
        res.errors.append(f"{tag}: unconscious sim={unit.unconscious} java={java.unconscious}")
    if is_final:
        return
    if unit.ammo_remaining != java.ammo_remaining:
        res.errors.append(f"{tag}: ammunition sim={unit.ammo_remaining} java={java.ammo_remaining}")

    def lost(u):
        return sorted((w.name, int(w.location)) for i, w in enumerate(u.template.weapons)
                      if u.weapon_destroyed[i] and not unit.loc_destroyed[w.location])
    if lost(unit) != lost(java):
        res.errors.append(f"{tag}: destroyed weapons sim={lost(unit)} java={lost(java)}")
    # The weapons of a lost limb as Java's own record tells blown off from
    # destroyed: after ``Entity.applyDamage`` (Java's next observation) the
    # mounts of a location destroyed by damage are destroyed, those of a limb
    # blown off are missing, and ``Mounted.isDestroyed()`` -- the
    # observation's ``destroyed`` -- stays false for them unless a critical hit
    # took the weapon first (Entity.destroyLocation, Entity.java:12519-12553).
    # Independent of the replay's statement of Java's rule
    # (``fire_exchange.java_blows_limb_off``): the sim's mount state against
    # Java's record.
    gone = [(w.name, LOC_NAMES[w.location], bool(unit.weapon_mount_destroyed[i]),
             bool(java.weapon_mount_destroyed[i]))
            for i, w in enumerate(unit.template.weapons)
            if unit.loc_destroyed[w.location] or java.loc_destroyed[w.location]]
    res.limb_mounts_compared += len(gone)
    bad = [g for g in gone if g[2] != g[3]]
    if bad:
        res.errors.append(f"{tag}: mounts of a lost location (name, loc, sim destroyed, Java "
                          f"destroyed): {bad}")


_LEGS = (Location.RL, Location.LL)
_ARMS = (Location.RA, Location.LA)
_LIMBS = {"hip_hits": _LEGS, "leg_actuator_hits": _LEGS, "shoulder_destroyed": _ARMS,
          "upper_arm_destroyed": _ARMS, "lower_arm_destroyed": _ARMS}


def _phase_units(pre: dict, fr: dict, res: PhysicalResult, where: str):
    """Both units as the physical phase found them (the previous observation's
    state, the firing report's position, facing, movement and armor), with
    Princess's spot action: ``(units, names, rl, opp)``, or None (skipped)."""
    pre_units = {u["id"]: u for u in pre["units"]}
    ents = {fr["rl_entity"]["entity_id"]: fr["rl_entity"],
            fr["opp_entity"]["entity_id"]: fr["opp_entity"]}
    if set(ents) != set(pre_units):
        res.skipped.append(f"{where}: units {sorted(pre_units)} vs report {sorted(ents)}")
        return None
    names = {i: unit_name(u) for i, u in pre_units.items()}
    units = {}
    for i, u in pre_units.items():
        unit = reconstruct_unit(u, names[i])
        _sync_spent_slots(unit, u)
        _sync_sink_and_jet_slots(unit, u)
        _apply_fire_state(unit, ents[i])
        units[i] = unit
    rl = units[fr["rl_entity"]["entity_id"]]
    opp = units[fr["opp_entity"]["entity_id"]]
    # Princess's spot action (not ported to the sim's game: docs/TODO.md T-057, "Princess's
    # spot action"): with no weapon she spots every firing phase in which
    # she sees the RL unit (Princess.java:1200, FireControl.java:2578: no
    # plan, not spotting yet, line of sight; adjacent here), +1 on her
    # physical to-hit (PhysicalAttackAction.java:238). The report's flag is
    # read at the RL unit's firing turn: hers only when she declared first,
    # and then it must be set.
    unarmed = all(opp.weapon_destroyed) and (not opp.template.has_ams or opp.ams_destroyed)
    if _princess_first(pre, opp.owner):
        res.spot_checked += 1
        if unarmed and not fr["opp_entity"].get("spotting"):
            res.errors.append(f"{where}: Princess declared first, has no weapon and did "
                              f"not spot")
        opp.spotting = bool(fr["opp_entity"].get("spotting"))
    elif unarmed:
        opp.spotting = True
    else:
        res.skipped.append(f"{where}: Princess armed and declared after the report: "
                           f"spot action unknown")
        return None
    return units, names, rl, opp


def _phase_game(units: dict, names: dict, rl, opp, board, swap: bool = False) -> Game:
    """A ``Game`` holding the phase's two units (*swap*: Java's Princess unit
    as the sim's RL unit, Princess's own attack off)."""
    if swap:
        game = Game(rl_unit_name=names[opp.entity_id],
                    opponent_unit_names=[names[rl.entity_id]],
                    rl_start=(opp.x, opp.y), opp_starts=[(rl.x, rl.y)], board=board)
        game.rl_unit, game.opp_units = opp, [rl]
        game.princess_physical = False
    else:
        game = Game(rl_unit_name=names[rl.entity_id],
                    opponent_unit_names=[names[opp.entity_id]],
                    rl_start=(rl.x, rl.y), opp_starts=[(opp.x, opp.y)], board=board)
        game.rl_unit, game.opp_units = rl, [opp]
    return game


def validate_physical_trace(trace, board, swap: bool = False) -> PhysicalResult:
    """Replay every physical phase of a single-bot melee game (module docstring);
    *swap*: with the roles swapped, Java's attack declared by the sim's RL unit."""
    res = PhysicalResult()
    # (a game's last observation may carry its last round's records without
    # the units: ``records_only``, the round's dice replayed, no state compared)
    steps = [s for s in trace.steps if s.raw_obs.get("units") or s.raw_obs.get("final_units")
             or (s.raw_obs.get("roll_log") and s.raw_obs.get("firing_report"))]
    for prev, cur in zip(steps, steps[1:]):
        pre, after = prev.raw_obs, cur.raw_obs
        fr = after.get("firing_report")
        if not pre.get("units") or not fr or "opp_entity" not in fr:
            continue
        rnd = fr["round"]
        where = f"round {rnd}"
        now, nxt = _split(after.get("roll_log") or {})
        if not now["physical_attacks"]:
            continue
        if now["weapon_attacks"]:
            res.skipped.append(f"{where}: weapon fire")
            continue
        moving = [p for p in now["psrs"] if p.get("base_modifier_count", -1) < 0]
        if any(p["fall_facing"] != -1 or not p["passed"] for p in moving):
            res.skipped.append(f"{where}: a unit fell in the movement phase")
            continue
        if any(h["ammo_exploded"] for h in now["heat_checks"]):
            res.skipped.append(f"{where}: ammunition explosion in the heat phase")
            continue
        first = min(a["seq"] for a in now["physical_attacks"])
        end_psrs = [p for p in now["psrs"] if p.get("base_modifier_count", -1) >= 0]
        if any(p["seq"] < first for p in end_psrs):
            res.errors.append(f"{where}: Java piloting rolls before the physical phase: "
                              f"{[p for p in end_psrs if p['seq'] < first]}")
            continue

        # --- both units as the physical phase found them ---
        built = _phase_units(pre, fr, res, where)
        if built is None:
            continue
        units, names, rl, opp = built

        # --- Java's records of the phase ---
        hit_locs, crits, crew = {}, {}, {}
        # (a movement-phase fall would put records ahead of the phase's: those
        # rounds are skipped above, so every record here is the phase's)
        for h in sorted(now["hit_locations"], key=lambda r: r["seq"]):
            hit_locs.setdefault(h["entity_id"], deque()).append(h)
        for c in sorted(now["crits"], key=lambda r: r["seq"]):
            crits.setdefault(c["entity_id"], []).append(c)
        for c in now["crew_rolls"]:
            if c["kind"] != "wake_up":
                crew.setdefault(c["entity_id"], []).append(c)
        unapplied = {}
        for d in now["crew_damage"]:
            if d["applied"]:
                crew.setdefault(d["entity_id"], []).append(dict(d, kind="damage"))
            else:
                unapplied.setdefault(d["entity_id"], []).append(d)
        java_after = _java_after(after)
        phase = _Phase(
            attacks={}, hit_locs=hit_locs, crits=crits,
            weapon_names={u["id"]: {w["name"] for w in u["weapons"]} for u in pre["units"]},
            java_units=java_after,
            crew={i: deque(sorted(v, key=lambda c: c["seq"])) for i, v in crew.items()},
            crew_unapplied=unapplied, explosions=explosion_records(now["crew_damage"]))
        java_psrs = {}
        for p in sorted(end_psrs, key=lambda p: p["seq"]):
            java_psrs.setdefault(p["entity_id"], []).append(p)

        # --- the sim's physical phase on those dice ---
        game = _phase_game(units, names, rl, opp, board, swap)
        dice = _PhysDice(res.errors, where)
        dice.declaring = False
        game.rng = dice
        n_err = len(res.errors)
        attacks = sorted(now["physical_attacks"], key=lambda a: a["seq"])
        sinks_before = {uid: dict(u.heat_sink_slots_remaining) for uid, u in units.items()}
        engine_before = {uid: u.engine_hits for uid, u in units.items()}
        # the firing phase's heat, as Game._resolve_firing adds it (no weapon
        # fired: Princess has none, the RL side holds its fire)
        for unit in units.values():
            if not unit.destroyed:
                game_combat.apply_heat(unit, 0)
        with _java_dice(phase, dice, res.errors, where), \
                _java_physical(phase, res, dice, game, attacks, java_psrs, where, swap) as st:
            try:
                if swap:
                    _declare_as_rl(game, res, attacks, where)
                else:
                    game._resolve_physical([{}])
            except Exception as exc:    # a sim that has left Java's path: an error, not a crash
                res.errors.append(f"{where}: the replay raised {exc!r}")
        res.rounds += 1
        _replay_heat_phase(res, game, units, names, now, java_after, engine_before, where)
        java_psr_order = [uid for uid, _ in sorted(
            ((uid, min(p["seq"] for p in v)) for uid, v in java_psrs.items() if v),
            key=lambda t: t[1])]
        if len(java_psr_order) > 1:
            res.psr_order_phases += 1
        if st["psr_order"] != java_psr_order:
            res.errors.append(f"{where}: end-of-phase piloting rolls by unit: sim order "
                              f"{st['psr_order']}, Java {java_psr_order}")
        if st["order"] != [a["seq"] for a in attacks]:
            sim_order = [_seq_name(attacks, q) for q in st["order"]]
            java_order = [a["attack_type"] for a in attacks]
            res.errors.append(f"{where}: attack order sim {sim_order}, Java {java_order}")
        res.crit_rolls += len(now["crits"])
        res.tac_rolls += sum(1 for h in now["hit_locations"]
                             if h["roll"] == 2 and h["table"] == "normal")
        res.blown_off += len(phase.blown_off)
        res.blown_off_checked += phase.blown_off_checked
        res.blown_off_sink_limbs += sum(1 for uid, loc in phase.blown_off
                                        if sinks_before[uid].get(Location[loc]))
        if sorted(a["attack_type"] for a in attacks) == ["punch_left", "punch_right"]:
            res.double_punches += 1
            res.double_both_hit += all(a["hit"] for a in attacks)
        res.pilot_rolls += sum(1 for v in crew.values() for c in v
                               if c["kind"] == "consciousness" and c["roll"] >= 0)

        # --- every record used, none invented ---
        for tid, q in hit_locs.items():
            if q:
                res.errors.append(f"{where}: {len(q)} Java hit locations on unit {tid} not used "
                                  f"by the sim: {[(h['table'], h['location']) for h in q]}")
        for tid, q in crits.items():
            if q:
                res.errors.append(f"{where}: {len(q)} Java critical rolls on unit {tid} not made "
                                  f"by the sim: {[(c['location'], c['roll']) for c in q]}")
        for tid, q in phase.crew.items():
            if q:
                res.errors.append(f"{where}: Java pilot records of unit {tid} not made by the "
                                  f"sim: {list(q)}")
        for tid, q in phase.explosions.items():
            if q:
                res.errors.append(f"{where}: {len(q)} Java ammunition explosion(s) on unit "
                                  f"{tid} not made by the sim")
        res.nested_rolls += phase.nested_rolls
        res.explosions += phase.explosions_replayed
        if dice.q:
            res.errors.append(f"{where}: {len(dice.q)} queued dice left over")

        # --- the state after the phase ---
        if not (after.get("units") or after.get("final_units")):
            # no Java state after the round: its records were the comparison
            res.records_only += 1
            if len(res.errors) > n_err:
                res.errors.append(f"{where}: ^ java attacks {[(a['attack_type'], a['to_hit_tn'], a['to_hit_roll'], a['hit_location'], a['damage']) for a in attacks]}")
            continue
        fell = {p["entity_id"] for p in end_psrs if p["fall_facing"] != -1}
        is_final = bool(after.get("terminated") or after.get("truncated"))
        for uid, unit in units.items():
            ju = java_after.get(uid)
            tag = f"{where} unit {uid} ({names[uid]})"
            if ju is None:
                res.errors.append(f"{tag}: missing from Java's next observation")
                continue
            moved_on = any(r.get("entity_id") == uid for k in ("psrs", "hit_locations", "crits")
                           for r in nxt[k])
            if moved_on:
                res.partial_states += 1
                continue
            res.states_compared += 1
            _compare_state(res, tag, unit, ju, names[uid], is_final,
                           compare_facing=unit is rl or uid in fell)
        if len(res.errors) > n_err:
            res.errors.append(f"{where}: ^ java attacks {[(a['attack_type'], a['to_hit_tn'], a['to_hit_roll'], a['hit_location'], a['damage']) for a in attacks]}")
    return res


def _replay_heat_phase(res: PhysicalResult, game: Game, units: dict, names: dict, now: dict,
                       java_after: dict, engine_before: dict, where: str) -> None:
    """The round's heat phase after the replayed physical phase
    (``Game._resolve_heat``: the engine's heat, dissipation, the end phase's
    wake-up rolls on Java's dice), each surviving unit's heat against Java's
    next observation. Not compared: phases with a heat-phase roll record
    (shutdown / ammunition / startup: ``heat_checks``), skipped and counted."""
    if now["heat_checks"]:
        res.skipped.append(f"{where}: heat-phase rolls (heat not compared)")
        return
    dice = _Dice(res.errors, f"{where} heat phase")
    dice.declaring = False
    for c in sorted(now["crew_rolls"], key=lambda c: c["seq"]):
        if c["kind"] == "wake_up" and c["roll"] >= 0:
            dice.push2d6(c["roll"])
    game.rng = dice
    try:
        game._resolve_heat()
    except Exception as exc:    # a sim that has left Java's path: an error, not a crash
        res.errors.append(f"{where}: the heat phase raised {exc!r}")
        return
    if dice.q:
        res.errors.append(f"{where}: {len(dice.q)} of Java's wake-up dice not used by the sim")
    for uid, unit in units.items():
        ju = java_after.get(uid)
        if unit.destroyed or ju is None or ju.get("destroyed") or "heat" not in ju:
            continue
        res.heat_compared += 1
        if unit.engine_hits > engine_before[uid]:
            res.engine_hit_rounds += 1
        if unit.heat != ju["heat"]:
            res.errors.append(f"{where} unit {uid} ({names[uid]}): heat after the heat phase "
                              f"sim {unit.heat}, Java {ju['heat']} (engine hits "
                              f"{engine_before[uid]} -> {unit.engine_hits})")


def _declare_as_rl(game: Game, res: PhysicalResult, attacks: list[dict], where: str) -> None:
    """Swap: Java's (Princess's) attack declared as the sim RL unit's through the RL
    physical API -- it must be one of ``rl_physical_phase``'s options (target 0) --
    and the phase played (``resolve_physical_phase``), the result attributed to the
    RL unit."""
    phase = game.rl_physical_phase({}, [{}])
    java = _java_choice(attacks)
    key = (0, java["attack_type"], java["arm_or_leg_idx"])
    if phase is None or key not in [game_combat.physical_option_key(o) for o in phase.options]:
        res.errors.append(f"{where}: Java's attack {key} is not an option of the sim's RL "
                          f"unit: {None if phase is None else [game_combat.physical_option_key(o) for o in phase.options]}")
        return
    out = game.resolve_physical_phase(phase, {"target": 0, **java})
    res.rl_declared += 1
    rl_id, opp_id = game.rl_unit.entity_id, game.opp_units[0].entity_id
    if len(out) != 1 or out[0]["attacker"] != rl_id or out[0]["target"] != opp_id:
        res.errors.append(f"{where}: results {[(r['attacker'], r['target']) for r in out]}, "
                          f"want one attack by {rl_id} on {opp_id}")
    if (game._last_rl_physical or {}).get("declared") != list(key):
        res.errors.append(f"{where}: round-log declaration {game._last_rl_physical}, want {key}")


def _sync_sink_and_jet_slots(unit, java_unit: dict) -> None:
    """Heat-sink and jump-jet slots still hittable per location, from Java's
    critical-slot table (``reconstruct_unit`` takes the counts of destroyed
    sinks, not where they were: without this a location lost later would
    take its already-destroyed sinks a second time)."""
    slots = (java_unit.get("crit_state") or {}).get("crit_slots")
    if not slots:
        return
    for loc in Location:
        labels = [_java_slot_label(sl, set()) for sl in slots.get(LOC_NAMES[loc], [])
                  if sl.get("hittable")]
        if loc in unit.heat_sink_slots_remaining or "heat_sink" in labels:
            unit.heat_sink_slots_remaining[loc] = labels.count("heat_sink")
        if loc in unit.jump_jets_remaining or "jump_jet" in labels:
            unit.jump_jets_remaining[loc] = labels.count("jump_jet")


def _princess_first(pre_obs: dict, owner: int) -> bool:
    """Princess moved, and so declared her attacks, before the RL unit this
    round: her initiative roll is the lower one (the last roll of each player,
    after any tie re-rolls), from the round's initiative record."""
    init = (pre_obs.get("roll_log") or {}).get("initiative")
    if not init:
        return False
    last = {r["player_id"]: r["roll"] for r in init["rolls"]}
    return len(last) == 2 and last[owner] < last[1 - owner]


def _seq_name(attacks, seq):
    return next(a["attack_type"] for a in attacks if a["seq"] == seq)
