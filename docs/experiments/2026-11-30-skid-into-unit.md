# Skid into a unit (accidental charge)

Date: 2026-11-30 · Status: **concluded: ported; exact on Java's dice on every compared move (163 of 174), the rest
left out by cause** (gate and game-hash readings below)
Git: megamek-gym branch `skid-into-unit` from master `4365e0f`; Java read from megamek `0f4d8ec25c` (main); roll-log
records on megamek branch `rl-skid-charge-log` `2514e5fd00` (logging only, from `0f4d8ec25c`).

Step P3 of the [buildings and paved boards scope](2026-11-29-buildings-and-paved-boards-scope.md) (row 10, U6). Until
this port a skid that reached another unit stopped in the hex before it with no charge (`stop = "unit"`); in Java
(`TWGameManager.processSkid`) the unit in the way either steps aside or is charged. The scope measured it in 124 of
13,834 failed skid rolls (0.8 % of games; Downtown Locust 45 of 2,000 games, BattleForce 2 Locust 16 of 600). User
decision: in scope, not needed for the current BattleForce 2 training; investigate and prepare a fix.

## Question

Does an exact port of Java's skid into a unit reproduce Java's whole move — both units' state and every die — on
Java's own dice?

## The rule (Java source, `megamek/src/megamek/server/totalWarfare/TWGameManager.java` unless named)

Per unit in the hex the skid enters (`game.getEntities(nextPos)`, :4461), not above the skidder's top or below its
base (:4468-4472):

1. **Avoid** (:4474-4519): a unit that has not moved this phase (`isDone`) rolls its base piloting roll + 0 "avoiding
   collision" on 2d6; at or above it steps aside — the skid goes on through its hex, its turn is removed and inserted
   as the next turn (:4512-4513, 4648-4654). An automatic base (unconscious, shut down) rolls no dice (:4494-4500).
2. **Charge** (:4521-4596): `ChargeAttackAction.toHit(game, true)` (ChargeAttackAction.java:87-395), then 2d6 rolled
   whatever the number (an impossible charge misses, :4531, 4542-4543). Target number: piloting skill, +0 "Charge",
   the attacker's movement from `entity.moved` — still MOVE_NONE during the skid, since the move's type is set only
   after `processSkid` returns (MovePathHandler.java:2588-2607; reset by `Entity.newRound`, Entity.java:7193-7194) —,
   the target's movement (hexes, jumped, skidded +2), target terrain (woods), spotting, piloting differential, target
   prone −2, water partial cover +1, immobile −4, "unintentional charge" +3. Impossible when the attacker's base is
   above the target's top or its top below the target's base, both read on the *target* hex's level (:151-167,
   229-232). Side `te.sideTable(src)`; table: punch against depth-1 partial cover, kick when the attacker is lower
   (a prone skidder against a standing target), else full body (:353-365).
3. **On a hit** (`resolveChargeDamage`, :15290-15594): ceil(target tons / 10) to the attacker in 5-point clusters on
   the charge's table and the attacker's side facing the target (:15371-15419), then ceil(attacker tons / 10 ×
   (delta_distance − 1)), 0 hexes counting as 1, to the target (:15470-15542); both halved with a wet attacker CT.
   `delta_distance` is the hexes before the failed step (MovePathHandler.java:2577-2579). If `isValidDisplacement`
   (Compute.java:953-1014: off the board is valid; no floor rise above 2; a unit in the way only if it can be
   displaced on) the target is displaced one hex on with a +2 "was charged" roll and the attacker into its hex with
   none (no "charging" roll for a prone attacker, :15298-15302; :15576-15584). The attacker ends in the target's hex
   in any case (:4642-4647).
4. A target that has not moved resolves its piloting rolls at once (:4589-4594); one that has keeps them for the
   end of the movement phase. The skid ends on a hit on a target still in play (:4580-4584), else it goes on.
5. After the last hex, a unit sharing the skidder's hex is displaced to `getValidDisplacement` (the skid's direction,
   then +1, −1, +2, −2, back; Compute.java:1021-1047) with no roll (`processSkidDisplacement`, :4100-4139, called
   :4857-4862).

`doEntityDisplacement` (:9174-9465): off the board = removal (:9178-9206); a drop of more than one level is a fall
(:9216-9228); exposure set (:9285); the roll queued if the unit can fall (:9306-9312); water: an immediate piloting
roll, base + depth modifier (`checkWaterMove` → `doSkillCheckInPlace`, :9341-9346, a prone unit skips it,
:8697-8699).

## The port

`game_movement._skid_into_unit` (avoid, charge, damage, displacement, at-once rolls), `_skid_displacement`
(`processSkidDisplacement`), `_displace` (`doEntityDisplacement`), `_valid_displacement` /
`_get_valid_displacement`; `melee.skid_charge_to_hit`, `charge_damage`, `roll_charge_location`;
`Unit.moved_this_phase` (Java `isDone`, set by `_execute_move`, cleared per round; immobile opponents count as moved
from the start of their side's turns); `Game._skid_avoiders` (the unit that stepped aside moves next among the
opponents still to move). The `_skid` loop now reads the units in a hex when it gets there (a unit displaced or
destroyed earlier in the skid is where it is now). Kept short of Java and flagged in the move record
(`unported`, `skid_unported`; outcome-parity `rolls["skid_<side>_unported"]`): a displacement over a drop of more
than one level (the sim's fall, as the skid's own drop), a displacement into a building hex (the unit on the roof;
Java's wall roll and collapse check belong to B2), a domino, and the turn of an RL unit that stepped aside from an
opponent's skid while opponents are still to move (1 vs N only). None of them occurs in the Java fixture.

**Java itself fails** when the charge pushes a unit that has not moved off the board: `resolvePilotingRolls` on a
unit with no hex throws a NullPointerException (:4590 → :17662-17663) inside the movement packet, and the game stalls
(seen once in the collection: BattleForce 2 Locust / Locust seed 12, port 26606). The sim removes the unit and plays on
(`TestRule::test_charge_pushes_an_unmoved_unit_off_the_board`).

## Validation (Java's dice)

The scope doc expected the roll log to carry the charge already; it does not: the avoid roll and the charge's to-hit
roll are plain `Compute.rollD6` calls with no record (only the building-charge event of a skid into a building is
logged). Branch `rl-skid-charge-log` adds them as `physical_attacks` records `skid_avoid` / `skid_charge` (target
number, 2d6, result; the charge also its hit table, side table, hex and damage).

Collection (`tools/validation/skid_unit_states.py`, 280 dual-bot games, both units scripted, no weapon fire; Downtown
Locust / Locust 80, Trebuchet / Locust 40, Locust / Hunchback 40, Jenner / Preta 30; BattleForce 2 Locust / Locust 60,
Trebuchet / Jenner 30; a policy that prefers the move most likely to skid across the other unit): 279 games played,
1 stopped on the Java exception above; **174 moves whose skid met a unit** (87 avoid rolls, 71 made; 103 charges, 34
hits). Fixture `tests/data/skid_unit_states.json.gz`.

`tests/test_skid_unit.py::TestAgainstJava` replays each move through `Game._execute_move` on Java's dice in roll-log
order (skid roll, fall, avoid, charge, hit locations, critical rolls with Java's slots, breach rolls, the target's
rolls; the end-of-phase rolls when the other unit had moved) and compares both units — hex, facing, prone, armor and
structure of every location, pilot hits, removal — and the avoid / charge records (target number, roll, result, table,
side), no die left. **163 exact, 0 different**: 68 avoids, 63 misses (7 after a failed avoid), 32 hits (every one
displaced; 3 into water with Java's water roll, 2 pushed off the board, 5 targets falling at once), 43 end-of-skid
displacements (2 off the board), 3 impossible charges. Left out, counted (11): a unit inside a building (5) and a skid
that goes on into a building (2) — the buildings port, B2; the skidder's fall on the bridge deck (2: the failed
roll's in-place fall height, Java's from the deck, the sim's 0 — older than this port, BACKLOG "Fall heights the
hull-breach port left unchecked"); the round cap (2).

`TestSeededErrors`: each control must fail on at least one move — charge target number +1: 92 moves fail; charge
damage +1: 32; every unit counted as moved (no avoid roll): 84; no displacement: 75. `TestRule`: damage, to-hit and
tables, the elevation rule, displacement validity, avoid then displacement, a moved target, a hit that stops the skid,
a target that cannot be displaced, a push off the board.

Measured here: everything in this section. Carried over: the 0.8 % frequency (scope doc).

## Game hash and gate

**Game hash** (`game_hash.py check`, both references, compiled and pure-Python pathfinder, tree `659173d`; references
recorded on sim `dba7421` = master's sim): long reference (64 games) **IDENTICAL** in both forms; default reference
(296 games) **3 games differ, the same 3 in both forms**: `locust_downtown` seed 1002 (an opponent's skid: the RL unit
steps aside, the skid goes on through), `jenner_downtown` seed 1002 and `jenner_downtown_sprint` seed 1002 (the RL
unit's skid: the charge misses, the skid goes on through). For each, master's and the branch's round logs are equal up
to the round of that skid, where master stopped it before the unit (`skid_stop` "unit") and the branch met the unit
(scratch `skidunit/attr.py`). No reference re-recorded.

**Gate** (`outcome_parity.py gate --workers 4`, compiled, 61 cells, 25,000 sim games, 1,134 s; exit 1 on one BRANCH
group). Game for game against the gate records of the `bf2-release` re-record (scratch `bf2rel/gate/out`, sim `dba7421`
= master's, not rerun): **24,734 games identical** (trace and outcome), **266 differ** (Downtown 223, BattleForce 2 43;
both-scripted arm 134, Princess arm 132; 128 with another outcome), and every one of the 266 is a game in which a
skid met a unit (on master each of them had a skid stopped at a unit). Woodland: 0. Skids that met a unit: 271
in 25,000 games; games with a part flagged not ported: 31, all Downtown (a displacement into a building hex).

| Group | Verdict | Cause |
|---|---|---|
| `princess__preta_v_preta__citydowntown` | BRANCH (B → B): LOSS no longer flagged (+8.6 → +8.3, z +2.5, under the 2.58 bar) | skid into a unit: 11 of its 600 games differ (8 + 3 across its two start pairs), each one with a skid that met a unit; DRAW / CAP stay flagged |

Every other group: same verdict; largest move 0.5 points (Princess Locust BattleForce 2 WIN +0.5 / LOSS −0.5, 16 games
differ). The KNOWN groups keep their causes; their "skid stops" share now counts only buildings and not-ported
parts.

## Conclusion

The skid into a unit is Java's on every compared move. What stays short of Java is flagged per move and does not occur
in 280 Java games: displacement falls, displacement into a building (B2), dominoes and the 1 vs N turn order.

## Next steps

Proposed BACKLOG rows (this entry): the Java exception on a charge that pushes an unmoved unit off the board
(harness: the game stalls); the not-ported displacement cases, with B2 and the fall-height row.
