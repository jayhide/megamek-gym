"""TacOps sprinting against Java's games and dice (no JVM).

tests/data/sprint_states.json.gz (built by tools/validation/sprint_states.py
from dual-bot Java games with the ``tacops_sprint`` option on; re-collected
2026-12-16 on the merged upstream Java, megamek ``6463b6e96d``, entry
docs/experiments/2026-12-16-recollect-p4-fire-melee-sets.md) holds every
sprint the scripted units made and every round in which one sprinted.
``KNOWN_MOVES``: the moves the sim does not replay exactly (none). Compared here:

* ``TestSprintMoves``: each sprint replayed through ``Game._execute_move`` on
  Java's path and dice: the piloting rolls the move makes (getting up,
  running and turning on pavement) with Java's target numbers, the +2
  "Sprinting" modifier included (Entity.addConditionBonuses,
  Entity.java:8013-8015), and the unit afterwards.
  Critical rolls of a fall land on the slots Java's record names
  (``test_skid_unit._java_crits``); a sprint whose record ends before the
  sim's move does (a further turn after a fall, a critical record behind the
  dice it caused) is compared up to the end of Java's record.
* ``TestSprintMelee``: Princess's kicks and punches at the RL unit in the
  single-bot melee games, Java's to-hit numbers against the sim's (the -1
  "target sprinted", PhysicalAttackAction.java:253), and her per-path guess of
  a sprinted enemy's kick (``rl.debug.physk``).
* ``TestSprintRounds``: the round's heat buildup of a unit that sprinted (3,
  Engine.getSprintHeat; TWGameManager.java:8406-8408), no weapon or physical
  attack by it (Entity.isEligibleForFiring / isEligibleForPhysical,
  Entity.java:10778, 10944), and the to-hit number of every shot at it with
  the -1 "target sprinted" (Compute.getTargetMovementModifier,
  Compute.java:2991-2995) against the sim's ``compute_to_hit``.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.pytest_plugin import megamek_dir_for
from megamek_gym.sim import firing
from megamek_gym.sim.board import Board
from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import apply_heat
from megamek_gym.sim.movement import enumerate_moves, terrain_psr_modifier
from megamek_gym.sim.unit import LOC_NAMES, Location, Unit
from tests.sim_validation.fire_exchange import java_blows_limb_off
from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON, as_rl_list_move, reconstruct_unit
from tests.test_skid import _JavaDice, _split
from tests.test_skid_unit import _java_crits
from tools.validation.sprint_states import FIXTURE, load_fixture


@lru_cache(maxsize=None)
def _board(megamek_dir, name):
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{name}.board")


@pytest.fixture(scope="module")
def java_sprints(request):
    try:
        megamek_dir = megamek_dir_for(request.config)
    except ValueError:
        megamek_dir = None
    if not megamek_dir or not FIXTURE.exists():
        pytest.skip("needs the megamek tree (board files) and the sprint fixture")
    return megamek_dir, load_fixture()


def _dice(rec):
    """The dice of *rec*'s move in Java's order (``seq``): piloting rolls (and
    the fall's direction die after a failed one), hit locations (a 1d6 for the
    kick / punch tables of a fall into a basement), critical rolls (the slots
    they destroyed: ``_java_crits``), pilot rolls, the basement roll of a
    building hex a skid enters and the direction die of a fall into that
    basement (``building_events``; read off ``basement_fall``'s facings, 6 =
    no turn, before that fall's other dice: ``test_skid_unit._dice``)."""
    events = [(p["seq"], "psr", p) for p in rec["psrs"]]
    events += [(h["seq"], "hit", h) for h in rec["hit_locations"]]
    events += [(c["seq"], "crew", c) for c in rec["crew_rolls"]]
    events += [(c["seq"], "crit", c) for c in rec["crits"]]
    events += [(e["seq"], "bldg", e) for e in rec.get("building_events", ())]
    out = []
    last_bldg = 0
    for _seq, kind, e in sorted(events, key=lambda t: t[0]):
        if kind == "bldg":
            if e["kind"] == "basement_roll":
                out += _split(e["value"])
            elif e["kind"] == "basement_fall":
                out.insert(last_bldg, (e["value2"] - e["value"]) % 6 or 6)
            last_bldg = len(out)
            continue
        if kind == "crew" and e["roll"] < 0:
            continue                    # an automatic roll: no dice
        if kind == "hit" and e["table"] in ("kick", "punch"):
            out.append(e["roll"])       # 1d6 tables
            continue
        out += _split(e["roll"])
        if kind == "psr" and not e["passed"]:
            out.append(("fall", e["fall_facing"]))
    return out


def _nested_critical(rec) -> int | None:
    """The seq of the hit-location roll after which a critical roll's record
    comes behind dice that the critical itself caused (an ammunition
    explosion's pilot rolls: Java writes a critical's record once its hits
    are applied, so the log does not tell where its die was rolled), else
    None."""
    hits = sorted(h["seq"] for h in rec["hit_locations"])
    dice = sorted([p["seq"] for p in rec["psrs"]]
                  + [c["seq"] for c in rec["crew_rolls"] if c["roll"] >= 0])
    for c in sorted(rec["crits"], key=lambda c: c["seq"]):
        hit = max((h for h in hits if h < c["seq"]), default=None)
        if hit is not None and any(hit < q < c["seq"] for q in dice):
            return hit
    return None


def _up_to(rec, seq):
    """*rec* with Java's records after *seq* left out (the replay stops where
    the dice run out)."""
    out = dict(rec)
    for k in ("psrs", "hit_locations", "crew_rolls", "crits"):
        out[k] = [e for e in rec[k] if e["seq"] <= seq]
    return out


def _crit_record(rec):
    """*rec* in the shape ``test_skid_unit._java_crits`` reads: every critical
    roll of the move is the moving unit's. A 12 on a limb (Java's
    ``<loc>_blown_off``, written whether or not the limb goes) is no slot:
    left out here, its outcome compared by ``replay``."""
    eid = rec["before"]["id"]
    return {"before": rec["before"], "other": rec["other"],
            "roll_log": {"crits": [dict(c, entity_id=eid, crits_applied=[
                n for n in c["crits_applied"] if not n.endswith("_blown_off")])
                for c in rec["crits"]]}}


def replay(rec, megamek_dir, rng=None, errors=None):
    """Play *rec*'s sprint in the sim on Java's dice, critical hits on the
    slots Java's record names (*errors*: where they are not). Returns (unit,
    info, dice left, the sim's piloting targets in roll order); with Java's
    dice run out before the move ends (a further turn: the sim keeps trying),
    info is None and the targets are those rolled until then."""
    board = _board(megamek_dir, rec["board"])
    before, other = rec["before"], rec["other"]
    game = Game(rl_unit_name=rec["unit"], opponent_unit_names=rec["unit"], board=board,
                rl_start=(before["x"], before["y"]), opp_starts=(other["x"], other["y"]),
                allow_sprint=True)
    game.reset(seed=0)
    me = reconstruct_unit(before, rec["unit"])
    game.rl_unit = me
    game.opp_units = [reconstruct_unit(other, rec["unit"])]
    targets = []
    roll_psr = game._roll_psr

    def recording(unit, modifier=0):
        passed, target, roll = roll_psr(unit, modifier)
        targets.append(target)
        return passed, target, roll
    game._roll_psr = recording
    # the get-up roll is made in ``_stand_up``: piloting target + terrain
    piloting_target = game.piloting_target
    stand_up = game._stand_up
    standing = []

    def recording_target(unit, modifier=0):
        t = piloting_target(unit, modifier)
        if standing:
            targets.append(t + terrain_psr_modifier(board, unit.x, unit.y))
        return t

    def recording_stand_up(*a, **kw):
        standing.append(True)
        try:
            return stand_up(*a, **kw)
        finally:
            standing.pop()
    game.piloting_target = recording_target
    game._stand_up = recording_stand_up
    # (a Downtown street / roof sprint with its step elevations, as the RL
    # list carries it since T-741)
    move = dict(as_rl_list_move(rec["move"], me, board), is_sprint=True)
    game.rng = rng = _JavaDice(_dice(rec), me) if rng is None else rng
    errors = [] if errors is None else errors
    # a 12 on a limb: the sim's outcome against Java's rule
    # (``fire_exchange.java_blows_limb_off``, on the unit at the roll)
    twelves = [c["location"] for c in rec["crits"]
               for n in c["crits_applied"] if n.endswith("_blown_off")]
    blows = []
    limb_blows_off = firing.limb_blows_off

    def spy_blows(target, loc):
        got = limb_blows_off(target, loc)
        if target is me:
            blows.append((LOC_NAMES[loc], got, java_blows_limb_off(target, loc)))
        return got
    firing.limb_blows_off = spy_blows
    try:
        with _java_crits(_crit_record(rec), errors) as left:
            try:
                info = game._execute_move(me, [move], 0, (other["x"], other["y"]))
            except IndexError:
                if not isinstance(rng, _JavaDice):
                    raise
                info = None                 # Java's dice used up: the move went on in Java's next turn
    finally:
        firing.limb_blows_off = limb_blows_off
    errors += [f"Java's criticals {list(q)} not applied in the sim"
               for q in left.values() if q]
    if [b[0] for b in blows] != twelves[:len(blows)] or (info is not None and len(blows) != len(twelves)):
        errors.append(f"12s on a limb: sim {blows}, Java {twelves}")
    errors += [f"{loc}: the sim blows the limb off {got}, Java's rule {java}"
               for loc, got, java in blows if got != java]
    return me, info, getattr(rng, "remaining", 0), targets


def _state_diffs(me, after, mp=True):
    diffs = []
    if (me.x, me.y, me.facing, me.prone) != (after["x"], after["y"], after["facing"],
                                             after["prone"]):
        diffs.append(f"hex / facing / prone sim {(me.x, me.y, me.facing, me.prone)} java "
                     f"{(after['x'], after['y'], after['facing'], after['prone'])}")
    for a in after["armor"]:
        loc = next(lc for lc in Location if LOC_NAMES[lc] == a["location"])
        # Java's negative markers of a doomed / destroyed location (IArmorState) as 0
        java = tuple(max(0, v) for v in (a["armor"], a.get("rear_armor") or 0, a["internal"]))
        sim = tuple(max(0, v) for v in me.armor[loc])
        if sim != java:
            diffs.append(f"{a['location']} sim {sim} java {java}")
    if mp and (me.mp_used, me.moved_hexes) != (after["mp_used"], after["delta_distance"]):
        diffs.append(f"MP / hexes sim {(me.mp_used, me.moved_hexes)} "
                     f"java {(after['mp_used'], after['delta_distance'])}")
    if me.pilot_hits != after["crit_state"]["pilot_hits"]:
        diffs.append(f"pilot hits sim {me.pilot_hits} java {after['crit_state']['pilot_hits']}")
    return diffs


_JAVA_MOVED = _JAVA_MOVED_TO_PYTHON

# Sprints the sim does not replay as Java did, each with its owner
# (docs/TODO.md). None: Downtown:Locust:3:6 (a fall into a basement in the
# middle of a sprint's skid, no roll of its own) avoids pilot damage on Java's
# ``getBasePilotingRoll()``, which reads the pre-move ``moved`` (no +2
# "Sprinting": target 5; ``Unit.java_moved``)
KNOWN_MOVES: dict[str, str] = {}


def _not_replayed(r) -> str | None:
    """Why a sprint is left out of the replay (counted by the tests)."""
    if r["other"] is None:
        return "alone (the other unit gone)"
    if r["before"]["crew_unconscious"]:
        return "unconscious pilot (the sim gives such a unit no move)"
    if r["before"]["mp_used"] > 0:
        return "Java's further turn after a fall (the sim: one decision per round)"
    if r["further_turn"]:
        return "followed by a further turn (the sim keeps trying in the same move)"
    return None


class TestSprintMoves:
    def test_fixture(self, java_sprints):
        _, data = java_sprints
        moves = data["moves"]
        assert len(moves) == 411
        assert sum(bool(r["psrs"]) for r in moves) == 149
        assert Counter(p["trigger"] for r in moves for p in r["psrs"]) == {
            "running & turning on pavement": 152, "getting up": 45}
        assert sum(r["before"]["prone"] for r in moves) == 45
        assert {r["unit"].split()[0] for r in moves} == {
            "Locust", "Jenner", "Trebuchet", "Preta", "Hunchback", "UrbanMech"}

    def test_sprint_is_in_the_sims_list(self, java_sprints):
        """Every sprint Java played is a sprint of the sim's RL list from the
        same state (end hex, facing, MP, hexes)."""
        megamek_dir, data = java_sprints
        missing = []
        n = Counter()
        for r in data["moves"]:
            if (r["other"] is None or r["before"]["crew_unconscious"]
                    or r["before"]["mp_used"] > 0):
                n["skipped"] += 1   # no list in the sim for these states (_not_replayed)
                continue
            n["compared"] += 1
            board = _board(megamek_dir, r["board"])
            me = reconstruct_unit(r["before"], r["unit"])
            other = reconstruct_unit(r["other"], r["unit"])
            m = r["move"]
            assert me.run_mp < m["mp_used"] <= me.sprint_mp, r["id"]
            sims = {(s["dest_x"], s["dest_y"], s["facing"], s["mp_used"], s["hexes_moved"])
                    for s in enumerate_moves(me, board, other, allow_sprint=True)
                    if s.get("is_sprint")}
            if (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"]) not in sims:
                missing.append(r["id"])
        # (the old-Java set's one exception, a 9-hex Downtown path the sim's
        # one-path-per-node search never accepts -- the path-identity class of
        # the paved boards, docs/sim-status.md "Sprint" -- is not among the
        # merged Java's sprints)
        assert missing == [], missing
        assert dict(n) == {"compared": 382, "skipped": 29}, dict(n)

    def test_moves_replayed_on_javas_dice(self, java_sprints):
        """Every sprint the sim can play as Java did, on Java's path and dice:
        the piloting targets in roll order (the +2 for sprinting in each: the
        get-up, every skid check), no die left over or missing, Java's
        movement type for the heat phase (MOVE_SPRINT; MOVE_SKID after a skid;
        a failed get-up keeps its step's type), and the unit afterwards -- the
        next observation's when only the move (``move``: hex, facing, prone,
        armor / internal structure per location, MP used, hexes moved, pilot
        hits) or the move and a round's end without an attack (``round``: the
        same but MP, cleared at a new round) lie between; else the unit as
        the firing phase began (hex, facing, prone, MP, hexes)."""
        megamek_dir, data = java_sprints
        n = Counter()
        bad = []
        for r in data["moves"]:
            reason = _not_replayed(r)
            if reason:
                n["skipped: " + reason] += 1
                continue
            if _nested_critical(r) is not None:
                n["skipped: critical with its dice inside its record"] += 1
                continue
            errors = []
            me, info, dice_left, targets = replay(r, megamek_dir, errors=errors)
            java_targets = [p["target_number"] for p in r["psrs"]]
            if errors or info is None:
                bad.append((r["id"], "criticals / dice ran out", errors))
                continue
            n["with a critical roll"] += bool(r["crits"])
            if targets != java_targets:
                bad.append((r["id"], "targets", targets, java_targets))
                continue
            if dice_left:
                bad.append((r["id"], "dice left", dice_left))
                continue
            if r["heat"] is not None and me.movement_type != _JAVA_MOVED[r["heat"]["moved"]]:
                bad.append((r["id"], "movement type", me.movement_type, r["heat"]["moved"]))
                continue
            if r["after"] is not None:
                diffs = _state_diffs(me, r["after"], mp=r["after_kind"] == "move")
                kind = "exact: " + r["after_kind"]
            elif r["after_fire"] is not None:
                f = r["after_fire"]
                sim = (me.x, me.y, me.facing, me.prone, me.mp_used, me.moved_hexes)
                java = (f["x"], f["y"], f["facing"], f["prone"], f["mp_used"], f["delta_distance"])
                diffs = [] if sim == java else [("firing-phase state", sim, java)]
                kind = "exact: firing phase"
            else:
                diffs, kind = [], "exact: rolls"
            if diffs:
                bad.append((r["id"], diffs))
                continue
            n[kind] += 1
        assert sorted(b[0] for b in bad) == sorted(KNOWN_MOVES), bad[:10]
        assert all(b[1] == "criticals / dice ran out" and b[2] == [] for b in bad), bad
        assert dict(n) == {
            "exact: move": 186, "exact: round": 154, "exact: firing phase": 8,
            "exact: rolls": 20,
            "with a critical roll": 8,
            "skipped: critical with its dice inside its record": 1,
            "skipped: alone (the other unit gone)": 4,
            "skipped: unconscious pilot (the sim gives such a unit no move)": 9,
            "skipped: Java's further turn after a fall (the sim: one decision per round)": 16,
            "skipped: followed by a further turn (the sim keeps trying in the same move)": 13,
        }, dict(n)

    def test_moves_up_to_the_end_of_javas_record(self, java_sprints):
        """The sprints the full replay leaves out because Java's record of
        the move ends before the sim's move does -- a fall followed by a
        further movement turn (``further_turn``; ``mp_used`` > 0: the record
        *is* such a turn), and a critical roll whose record comes behind the
        dice it caused (an ammunition explosion's pilot rolls; Java writes a
        critical's record once its hits are applied), cut at its hit-location
        roll -- replayed on Java's dice up to the end of the record: the sim's
        piloting targets begin with Java's, in order, every recorded die is
        used, and every critical roll lands on the slots Java's record names
        (``_java_crits``). The sim then goes on (one decision per round: it
        keeps trying to stand) where Java hands back a turn."""
        megamek_dir, data = java_sprints
        n = Counter()
        bad = []
        for r in data["moves"]:
            reason = _not_replayed(r)
            nested = _nested_critical(r)
            if not (reason and "further turn" in reason) and nested is None:
                continue
            rec = _up_to(r, nested) if nested is not None else r
            errors = []
            _me, _info, dice_left, targets = replay(rec, megamek_dir, errors=errors)
            java_targets = [p["target_number"] for p in rec["psrs"]]
            if targets[:len(java_targets)] != java_targets or dice_left or errors:
                bad.append((r["id"], targets, java_targets, dice_left, errors))
                continue
            n["critical cut" if nested is not None else reason] += 1
            n["with a critical roll"] += bool(rec["crits"])
            n["piloting rolls"] += len(java_targets)
        assert not bad, bad[:10]
        assert dict(n) == {
            "followed by a further turn (the sim keeps trying in the same move)": 13,
            "Java's further turn after a fall (the sim: one decision per round)": 16,
            "critical cut": 1, "with a critical roll": 3, "piloting rolls": 35,
        }, dict(n)

    def test_targets_carry_plus_two(self, java_sprints):
        """Control: with the +2 'Sprinting' taken out of the base roll, the
        sim's first piloting target of every sprint with a roll is 2 below
        Java's (any dice: only the first target is read)."""
        import random
        megamek_dir, data = java_sprints
        rolled = [r for r in data["moves"] if r["psrs"] and not _not_replayed(r)
                  and _nested_critical(r) is None]
        orig = Unit.base_piloting_target

        def no_sprint(self):
            mt = self.movement_type
            self.movement_type = "run" if mt == "sprint" else mt
            try:
                return orig(self)
            finally:
                self.movement_type = mt
        Unit.base_piloting_target = no_sprint
        try:
            for r in rolled:
                _me, _i, _d, targets = replay(r, megamek_dir, rng=random.Random(0))
                assert targets[0] == r["psrs"][0]["target_number"] - 2, r["id"]
        finally:
            Unit.base_piloting_target = orig
        assert len(rolled) == 109

    def test_heat_of_the_move(self, java_sprints):
        """Java's heat-phase buildup of the unit that sprinted against the
        sim's ``apply_heat`` on the replayed unit: 3 for a sprint, +1 per
        attempt to stand, run heat 2 after a skid or a failed get-up of a
        1-run-MP mek. Java's breakdown is read before its engine heat is added
        (HeatResolver), so the sim's engine hits are left out; rounds in which
        the unit fired (after a skid) are counted, not compared (the dump's
        ``weapon_heat`` reads ``isUsedThisRound`` flags of earlier rounds)."""
        megamek_dir, data = java_sprints
        n = Counter()
        bad = []
        for r in data["moves"]:
            if _not_replayed(r) or r["heat"] is None:
                continue
            if r["heat"]["weapons_fired"]:
                n["fired: not compared"] += 1
                continue
            if r["id"] in KNOWN_MOVES:
                n["not replayed: " + KNOWN_MOVES[r["id"]]] += 1
                continue
            me, _i, _d, _t = replay(r, megamek_dir)
            me.heat = 0
            me.engine_hits = 0
            apply_heat(me, 0)
            if me.heat != r["heat"]["buildup"]:
                bad.append((r["id"], me.heat, r["heat"]))
            n[(r["heat"]["moved"], r["heat"]["buildup"])] += 1
        assert not bad, bad[:10]
        assert dict(n) == {
            ("MOVE_SPRINT", 3): 330, ("MOVE_SPRINT", 4): 5, ("MOVE_SKID", 2): 24,
            ("MOVE_SKID", 3): 1, "fired: not compared": 3,
        }, dict(n)


class TestSprintRounds:
    def test_no_attack_by_a_sprinted_unit(self, java_sprints):
        """Java: no weapon or physical attack by a unit whose movement was a
        sprint when the round's attacks were made (Entity.isEligibleForFiring
        / isEligibleForPhysical; ``moved`` MOVE_SPRINT in the heat phase --
        a sprint that ended in a skid is MOVE_SKID and may fire, as in the
        sim)."""
        _, data = java_sprints
        n = Counter()
        for rnd in data["rounds"]:
            sprinted = {h["entity_id"] for h in rnd["heat_breakdown"]
                        if h["moved"] == "MOVE_SPRINT"}
            n["sprinted units"] += len(sprinted)
            for wa in rnd["weapon_attacks"]:
                assert wa["attacker_id"] not in sprinted, rnd["id"]
                n["shots by others"] += 1
            for pa in rnd["physical_attacks"]:
                assert pa["attacker_id"] not in sprinted, rnd["id"]
        assert dict(n) == {"sprinted units": 51, "shots by others": 18}, dict(n)

    def test_fire_reports_match(self, java_sprints):
        """Every weapon of both units in every round with a sprint: Java's
        fireability and to-hit number (firing report, built before any shot)
        against the sim's ``compute_to_hit`` on the reconstructed units
        (``tests/sim_validation/test_firing.py``'s comparator): the sprinted
        unit as attacker (cannot fire) and as target (-1 'target sprinted').
        Left out, counted: what the per-weapon comparator does not model --
        an attacker whose pilot is unconscious (no attack at all), and a prone
        unit's second arm weapon ("Prone and firing from other arm already":
        a rule of the firing plan, not of one weapon's to-hit)."""
        from functools import lru_cache
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.test_firing import validate_firing_single_round
        megamek_dir, data = java_sprints
        los = lru_cache(maxsize=None)(lambda name: LosTable(_board(megamek_dir, name)))
        n = Counter()
        bad = []
        for rnd in data["rounds"]:
            board = _board(megamek_dir, rnd["board"])
            obs = rnd["fire_obs"]
            fr = obs["firing_report"]
            states = {"rl": fr["rl_entity"], "opp": fr["opp_entity"]}
            for cmp in validate_firing_single_round(obs, fr["rl_entity"]["owner"], board,
                                                    los(rnd["board"]), template_name=rnd["unit"]):
                if cmp.skipped:
                    n["skipped: " + cmp.skip_reason] += 1
                    continue
                for w in cmp.weapons:
                    ok = w.fireable_match and w.tn_match is not False
                    if not ok and states[cmp.entity_label]["crew_unconscious"]:
                        n["left out: unconscious attacker"] += 1
                        continue
                    if not ok and w.java_desc == "Prone and firing from other arm already.":
                        n["left out: prone, other arm"] += 1
                        continue
                    n["weapons"] += 1
                    n["at a sprinted target"] += "target sprinted" in w.java_desc
                    n["sprinted attacker"] += states[cmp.entity_label]["moved"] == "MOVE_SPRINT"
                    if not ok:
                        bad.append((rnd["id"], cmp.entity_label, w.weapon_name,
                                    w.java_can_fire, w.java_tn, w.python_can_fire,
                                    w.python_tn, w.java_desc))
        assert not bad, bad[:10]
        assert dict(n) == {
            "weapons": 933, "at a sprinted target": 123, "sprinted attacker": 443,
            "left out: unconscious attacker": 5,
            "skipped: missing unit dict in observation": 4,
        }, dict(n)

    def test_reconstruct_reads_sprint(self):
        """Control: the reconstruction maps Java's MOVE_SPRINT to the sim's
        sprint (it was mapped to run, which would hide both rules)."""
        from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON
        assert _JAVA_MOVED_TO_PYTHON["MOVE_SPRINT"] == "sprint"


# ---------------------------------------------------------------------------
# Kicks and punches at a unit that sprinted (the fixture's ``melee`` games)
# ---------------------------------------------------------------------------

_PHYSICAL = {"kick_left": ("kick", 1), "kick_right": ("kick", 0),
             "punch_left": ("punch", 1), "punch_right": ("punch", 0)}


def melee_attacks(data):
    """Princess's kicks and punches at the RL unit in the stored melee games
    (single-bot, her weapons destroyed, the RL unit never fires: no weapon
    fire, so both units stand in the physical phase as their moves left them),
    in the rounds she moved first: the RL unit's movement-turn observation
    holds her unit after her move, the RL unit's own move is its chosen legal
    move (end hex, facing, Java's movement type, hexes moved), the next
    observation's roll log the phase's attacks with Java's to-hit numbers.
    Yields (game, round, attack, Princess's unit, the RL unit, Java's movement
    type of the RL unit's move) or, for a round left out, (game, round, reason)."""
    for g in data["melee"]:
        steps = g["steps"]
        for o, nxt in zip(steps, steps[1:]):
            move = o.get("chosen_move")
            if not move:
                continue
            eid = o["active_entity_id"]
            log = nxt["roll_log"]
            attacks = [a for a in log.get("physical_attacks", [])
                       if a["target_id"] == eid and a["attack_type"] in _PHYSICAL]
            if not attacks:
                continue
            tag = f"{g['unit']} / {g['opponent']} seed {g['seed']}"
            me = next(u for u in o["units"] if u["id"] == eid)
            if me["mp_used"] > 0:
                # its ``rl_moves_first`` is false whoever moved first
                yield tag, o["round"], "Java's further turn after a fall"
                continue
            if o["rl_moves_first"]:
                yield tag, o["round"], "the RL unit moved first (her move is in no observation)"
                continue
            if me["crew_unconscious"]:
                yield tag, o["round"], "the RL unit's pilot is unconscious (the sim: no move)"
                continue
            first = min(a["seq"] for a in attacks)
            if any(p["entity_id"] == eid and p["seq"] < first and not p["passed"]
                   for p in log.get("psrs", [])):
                yield tag, o["round"], "the RL unit fell in its move"
                continue
            her = next(u for u in o["units"] if u["id"] != eid)
            rl = reconstruct_unit(me, g["unit"])
            rl.x, rl.y, rl.facing = move["dest_x"], move["dest_y"], move["facing"]
            rl.movement_type = _JAVA_MOVED[move["movement_type"]]
            rl.moved_hexes, rl.mp_used = move["hexes_moved"], move["mp_used"]
            if move["mp_used"] > 0:
                rl.prone = False
            opp = reconstruct_unit(her, g["opponent"])
            opp.movement_type = _JAVA_MOVED[her["moved"]]
            opp.moved_hexes = her["delta_distance"]
            # her spot action: with no weapon she spots in every firing phase
            # in which she sees the RL unit (+1 on her physical to-hit;
            # tests/sim_validation/physical_exchange.py), adjacent here
            opp.spotting = True
            for a in attacks:
                yield tag, o["round"], a, opp, rl, move["movement_type"]


def _physical_tn(attack, opp, rl, board):
    from megamek_gym.sim import melee
    kind, idx = _PHYSICAL[attack["attack_type"]]
    fn = melee.compute_kick_tn if kind == "kick" else melee.compute_punch_tn
    return fn(opp, rl, idx, board)


class TestSprintMelee:
    def test_physical_to_hit_at_a_sprinted_target(self, java_sprints):
        """Every kick and punch of Princess at the RL unit in the melee games:
        Java's to-hit number (roll log) against the sim's ``compute_kick_tn``
        / ``compute_punch_tn`` on both units as the physical phase found
        them, exact -- the -1 "target sprinted" of a unit that sprinted that
        round included (PhysicalAttackAction.java:253 ->
        Compute.getTargetMovementModifier, Compute.java:2991-2995;
        ``melee._common_modifiers``). Control: with the sprint read as a run
        (the -1 dropped) every attack at a sprinted target is 1 above Java's."""
        megamek_dir, data = java_sprints
        board = _board(megamek_dir, data["melee"][0]["board"])
        n = Counter()
        bad = []
        for rec in melee_attacks(data):
            if len(rec) == 3:
                n["left out: " + rec[2]] += 1
                continue
            tag, rnd, a, opp, rl, moved = rec
            tn = _physical_tn(a, opp, rl, board)
            n[(moved, a["attack_type"].split("_")[0])] += 1
            if tn != a["to_hit_tn"]:
                bad.append((tag, rnd, a["attack_type"], tn, a["to_hit_tn"], moved))
            if moved == "MOVE_SPRINT":
                rl.movement_type = "run"
                assert _physical_tn(a, opp, rl, board) == a["to_hit_tn"] + 1, (tag, rnd)
                rl.movement_type = "sprint"
        assert not bad, bad
        assert dict(n) == {
            ("MOVE_SPRINT", "kick"): 40, ("MOVE_SPRINT", "punch"): 29,
            ("MOVE_RUN", "kick"): 16, ("MOVE_RUN", "punch"): 6,
            ("MOVE_WALK", "kick"): 19, ("MOVE_WALK", "punch"): 23, ("MOVE_NONE", "kick"): 5,
            ("MOVE_NONE", "punch"): 2,
            "left out: the RL unit moved first (her move is in no observation)": 165,
            "left out: Java's further turn after a fall": 28,
            "left out: the RL unit's pilot is unconscious (the sim: no move)": 3,
            "left out: the RL unit fell in its move": 8,
        }, dict(n)

    def test_princess_guess_of_a_sprinted_enemys_kick(self, java_sprints):
        """Princess's physical terms of her ranked paths next to the RL unit
        after it moved (the ``rl.debug.physk`` dump of the melee games):
        her own kick's to-hit number and her guess of the enemy's kick at
        her (``FireControl.guessToHitModifierPhysical``), exact per path
        against ``princess_physical.my_kick_tn`` / ``their_kick_tn`` -- an
        enemy that sprinted cannot kick (Compute.getAttackerMovementModifier:
        AUTOMATIC_FAIL "attacker sprinted", Compute.java:2822-2825; the sim:
        no guess). The merged Java's Princess ranks sprint paths of her own
        next to the RL unit too (72 paths): no kick of hers, and her guess of
        the enemy's kick at her with ``TH_TAR_SPRINT`` (FireControl.java:
        384-387), exact as well."""
        from megamek_gym.sim import princess_physical as pp
        from tests.test_princess_physical import _move, _tn, obs_pair
        from tools.validation.princess_physical_states import PATH_FIELDS
        megamek_dir, data = java_sprints
        board = _board(megamek_dir, data["melee"][0]["board"])
        n = Counter()
        bad = []
        for g in data["melee"]:
            for d in g["princess"]:
                st = d["state"]
                me, en = obs_pair(st)
                ctx = pp.physical_context(me, en, board, True)
                n["decisions: enemy " + st["emoved"]] += 1
                for p in d["paths"]:
                    r = dict(zip(PATH_FIELDS, p))
                    if (r["x"], r["y"]) == tuple(st["en"]) or (r["prone"] and r["mp"] > 0):
                        n["paths left out (enemy hex / prone turn)"] += 1
                        continue
                    m = _move(r)
                    sim = (pp.my_kick_tn(m, me, ctx, board), pp.their_kick_tn(m, me, ctx, board))
                    java = (_tn(r["my_tn"]), _tn(r["their_tn"]))
                    n["paths"] += 1
                    n["paths: enemy sprinted"] += st["emoved"] == "MOVE_SPRINT"
                    n["paths: her sprint"] += r["mt"] == "MOVE_SPRINT"
                    if sim != java:
                        bad.append((g["unit"], g["seed"], st["round"], r, sim, java))
        assert not bad, bad[:5]
        assert dict(n) == {
            "decisions: enemy MOVE_SPRINT": 85, "decisions: enemy MOVE_RUN": 49,
            "decisions: enemy MOVE_WALK": 47, "decisions: enemy MOVE_NONE": 14,
            "decisions: enemy MOVE_JUMP": 1,
            "paths": 13245, "paths: enemy sprinted": 5931, "paths: her sprint": 72,
            "paths left out (enemy hex / prone turn)": 20,
        }, dict(n)
