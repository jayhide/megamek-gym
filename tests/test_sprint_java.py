"""TacOps sprinting against Java's games and dice (no JVM).

tests/data/sprint_states.json.gz (built by tools/validation/sprint_states.py
from dual-bot Java games with the ``tacops_sprint`` option on, megamek branch
``rl-sprint``) holds every sprint the scripted units made and every round in
which one sprinted. Compared here:

* ``TestSprintMoves``: each sprint replayed through ``Game._execute_move`` on
  Java's path and dice: the piloting rolls the move makes (getting up,
  running and turning on pavement) with Java's target numbers, the +2
  "Sprinting" modifier included (Entity.addConditionBonuses,
  Entity.java:8013-8015), and the unit afterwards.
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
from megamek_gym.sim.board import Board
from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import apply_heat
from megamek_gym.sim.movement import enumerate_moves, terrain_psr_modifier
from megamek_gym.sim.unit import LOC_NAMES, Location, Unit
from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON, reconstruct_unit
from tests.test_skid import _JavaDice, _dice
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


def replay(rec, megamek_dir, rng=None):
    """Play *rec*'s sprint in the sim on Java's dice. Returns (unit, info,
    dice left, the sim's piloting targets in roll order)."""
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
    move = dict(rec["move"], path=tuple(map(tuple, rec["move"]["path"])), is_sprint=True)
    game.rng = rng = _JavaDice(_dice(rec), me) if rng is None else rng
    info = game._execute_move(me, [move], 0, (other["x"], other["y"]))
    return me, info, getattr(rng, "remaining", 0), targets


def _state_diffs(me, after, mp=True):
    diffs = []
    if (me.x, me.y, me.facing, me.prone) != (after["x"], after["y"], after["facing"],
                                             after["prone"]):
        diffs.append(f"hex / facing / prone sim {(me.x, me.y, me.facing, me.prone)} java "
                     f"{(after['x'], after['y'], after['facing'], after['prone'])}")
    for a in after["armor"]:
        loc = next(lc for lc in Location if LOC_NAMES[lc] == a["location"])
        java = (a["armor"], a.get("rear_armor", 0), a["internal"])
        if tuple(me.armor[loc]) != java:
            diffs.append(f"{a['location']} sim {tuple(me.armor[loc])} java {java}")
    if mp and (me.mp_used, me.moved_hexes) != (after["mp_used"], after["delta_distance"]):
        diffs.append(f"MP / hexes sim {(me.mp_used, me.moved_hexes)} "
                     f"java {(after['mp_used'], after['delta_distance'])}")
    if me.pilot_hits != after["crit_state"]["pilot_hits"]:
        diffs.append(f"pilot hits sim {me.pilot_hits} java {after['crit_state']['pilot_hits']}")
    return diffs


_JAVA_MOVED = _JAVA_MOVED_TO_PYTHON


def _not_replayed(r) -> str | None:
    """Why a sprint is left out of the replay (counted by the tests)."""
    if r["crits"]:
        return "critical roll (critical dice not replayed here)"
    if r["other"] is None:
        return "alone (the other unit gone)"
    if r["before"]["crew_unconscious"]:
        return "unconscious pilot (the sim gives such a unit no move)"
    if r["before"]["mp_used"] > 0:
        return "Java's further turn after a fall (the sim: one decision per round)"
    if r["further_turn"]:
        return "followed by a further turn (the sim keeps trying in the same move)"
    return None


def _skid_into_building(me, r, megamek_dir) -> bool:
    """docs/sim-status.md "Skidding": a skid into a building stops in the hex
    before it in the sim; Java's unit is in the building hex next to it."""
    board = _board(megamek_dir, r["board"])
    ax, ay = r["after"]["x"], r["after"]["y"]
    return (me.movement_type == "skid" and board._bldg_cf[ax][ay] > 0
            and (ax, ay) in board.neighbor_table[me.x][me.y])


class TestSprintMoves:
    def test_fixture(self, java_sprints):
        _, data = java_sprints
        moves = data["moves"]
        assert len(moves) == 367
        assert sum(bool(r["psrs"]) for r in moves) == 135
        assert Counter(p["trigger"] for r in moves for p in r["psrs"]) == {
            "running & turning on pavement": 130, "getting up": 44}
        assert sum(r["before"]["prone"] for r in moves) == 50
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
            if not me.run_mp < m["mp_used"] <= me.sprint_mp:
                missing.append(r["id"])   # sprint MP not Java's
                continue
            sims = {(s["dest_x"], s["dest_y"], s["facing"], s["mp_used"], s["hexes_moved"])
                    for s in enumerate_moves(me, board, other, allow_sprint=True)
                    if s.get("is_sprint")}
            if (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"]) not in sims:
                missing.append(r["id"])
        # City (Downtown): the sim's search keeps another 8-hex path to the end
        # state (Java's 9-hex path, success 0.300352 in both, is never accepted
        # by the sim's one-path-per-node search): the path-identity class of the
        # paved boards (docs/sim-status.md "Sprint")
        # 2:Jenner:0:5: one-legged, its hip hit in the lost leg -- sprint MP 1
        # in the sim, 2 in Java (Mek.hasHipCrit skips a destroyed leg)
        assert missing == ["2:Jenner:0:5", "Downtown:Locust:0:10"], missing
        assert dict(n) == {"compared": 339, "skipped": 28}, dict(n)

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
            me, _info, dice_left, targets = replay(r, megamek_dir)
            java_targets = [p["target_number"] for p in r["psrs"]]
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
            if diffs and r["after"] is not None and _skid_into_building(me, r, megamek_dir):
                n["skid into a building (hex before it, not Java's)"] += 1
                continue
            if diffs:
                bad.append((r["id"], diffs))
                continue
            n[kind] += 1
        assert not bad, bad[:10]
        assert dict(n) == {
            "exact: move": 154, "exact: round": 126, "exact: firing phase": 16,
            "exact: rolls": 27, "skid into a building (hex before it, not Java's)": 2,
            "skipped: critical roll (critical dice not replayed here)": 9,
            "skipped: alone (the other unit gone)": 6,
            "skipped: unconscious pilot (the sim gives such a unit no move)": 6,
            "skipped: Java's further turn after a fall (the sim: one decision per round)": 13,
            "skipped: followed by a further turn (the sim keeps trying in the same move)": 8,
        }, dict(n)

    def test_targets_carry_plus_two(self, java_sprints):
        """Control: with the +2 'Sprinting' taken out of the base roll, the
        sim's first piloting target of every sprint with a roll is 2 below
        Java's (any dice: only the first target is read)."""
        import random
        megamek_dir, data = java_sprints
        rolled = [r for r in data["moves"] if r["psrs"] and not _not_replayed(r)]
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
        assert len(rolled) == 103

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
            me, _i, _d, _t = replay(r, megamek_dir)
            me.heat = 0
            me.engine_hits = 0
            apply_heat(me, 0)
            if me.heat != r["heat"]["buildup"]:
                bad.append((r["id"], me.heat, r["heat"]))
            n[(r["heat"]["moved"], r["heat"]["buildup"])] += 1
        assert not bad, bad[:10]
        assert dict(n) == {
            ("MOVE_SPRINT", 3): 277, ("MOVE_SPRINT", 4): 13, ("MOVE_SKID", 2): 15,
            ("MOVE_SKID", 3): 2, ("MOVE_RUN", 3): 1, "fired: not compared": 7,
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
        assert dict(n) == {"sprinted units": 55, "shots by others": 47}, dict(n)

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
            "weapons": 861, "at a sprinted target": 128, "sprinted attacker": 388,
            "left out: unconscious attacker": 7, "left out: prone, other arm": 2,
            "skipped: missing unit dict in observation": 2,
        }, dict(n)

    def test_reconstruct_reads_sprint(self):
        """Control: the reconstruction maps Java's MOVE_SPRINT to the sim's
        sprint (it was mapped to run, which would hide both rules)."""
        from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON
        assert _JAVA_MOVED_TO_PYTHON["MOVE_SPRINT"] == "sprint"
