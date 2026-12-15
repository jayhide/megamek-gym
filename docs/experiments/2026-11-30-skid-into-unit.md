# Skid into a unit (accidental charge)

> **Bottom line** — *Skid into a unit (accidental charge)* · kind `sim-port` · verdict `ported`
> **Q:** Does an exact port of Java's skid into a unit (avoid roll, charge, displacement) reproduce Java's moves on Java's dice?
> **A:** Ported, exact: 167 of 174 Java moves replayed exactly, 7 left out by named cause (buildings, bridge-deck fall). Only games with such a skid changed (266 of 25,000 in the parity gate).

Date: 2026-11-30 · Status: **concluded: ported; exact on Java's dice on every compared move (167 of 174), the rest
left out by cause, each of them differing from Java when compared** (gate and game-hash readings below; review fixes in
the addendum)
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
than one level (the sim's fall, as the skid's own drop), a displacement into a building hex (**a made-up placement**:
the sim puts the unit on the roof, which can be several levels up — Downtown only, the one board with buildings —
where Java puts it inside the building at its own elevation with a wall roll, a collapse check and a basement roll,
Entity.java:2410-2440, TWGameManager.java:9236-9252, 9289-9296; pinned as not Java's by
`TestDisplacementRules::test_into_a_building_is_the_roof_stand_in` until B2), a domino, and the turn of an RL unit that stepped aside from an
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
side), no die left. **167 exact, 0 different** (163 before the review; addendum): 70 avoids, 64 misses (7 after a
failed avoid), 33 hits (every one displaced; 3 into water with Java's water roll, 2 pushed off the board, 5 targets
falling at once), 44 end-of-skid displacements (2 off the board), 3 impossible charges. Left out, counted (7), each
differing from Java when compared (`test_skipped_moves_differ`): the unit in the way inside a building (4) and a skid
that goes on into a building (2) — the buildings port, B2; the skidder's fall on the bridge deck with the skidder
still on the board (1: the failed roll's in-place fall height, Java's from the deck, the sim's 0 — older than this
port, BACKLOG "Fall heights the hull-breach port left unchecked").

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
in 280 Java games: displacement falls, displacement into a building (the roof stand-in, Downtown only, B2), dominoes
and the 1 vs N turn order.

## Next steps

Proposed BACKLOG rows (this entry): the Java exception on a charge that pushes an unmoved unit off the board
(harness: the game stalls); the not-ported displacement cases, with B2 and the fall-height row.

## Addendum (2026-12-01): review fixes

Review verdict "merge after fixes"; Java read at megamek `0f4d8ec25c`.

- **F1, a destroyed or pushed-off opponent took its move (1 vs N).** `_move_all_opponents` built its turn list before
  any opponent moved. Java removes the turn of a doomed target (TWGameManager.java:4609-4614) and of a unit pushed off
  the board (:9180-9184); now an opponent destroyed or pushed off earlier in the phase is skipped. An opponent made
  immobile earlier in the phase (the pilot knocked out by a charge) keeps its turn in Java with no path (Princess
  `getMovePathsAndSetNecessaryTargets` returns none for an immobile mover; MoveStep.java:3146): the sim spends its turn
  with no move and counts it as moved from there (`moved_this_phase`, Java `isDone`), as an opponent immobile at the
  start of the phase. Tests `TestTurnsAfterASkid` (1 vs 2: the push off on the dice of the 1 vs 1 rule test, a
  destroyed unit, a unit knocked out): all three fail on the old code.
- **F3, skipped moves.** Four of the 11 moves left out replay exactly: both round-cap moves
  (`dt:Locust-Hunchback:26:22`, `dt:Trebuchet-Locust:5:23`; the round-cap skip is gone), `bf2:Locust-Locust:53:0` (a
  fall on the bridge deck, but the skid takes the skidder off the board, so the fall height never shows: the skip now
  needs the skidder on the board) and `dt:Locust-Locust:55:8` (the skidder starts inside a building and leaves it
  before the skid: the skip now needs the unit *in the way* inside one). Counts: 167 compared, 7 left out; control
  `test_skipped_moves_differ`: every move still left out differs from Java when compared.
- **F4, a displacement into deeper water.** `Mek.isLocationProhibited` (Mek.java:4317-4321), called by
  `isValidDisplacement` at the unit's own elevation (Compute.java:979-986, Entity.java:3753-3755): a mek standing in
  depth-1 water (elevation −1) may not be displaced into water deeper than 1 unless prone; `getValidDisplacement`
  tries the next direction. Ported in `_valid_displacement`. Test
  `TestDisplacementRules::test_standing_mek_in_depth_1_water_not_into_deeper` (Downtown (7, 7) → (7, 8), direction 3;
  standing: refused, (6, 8) taken; prone: allowed) fails on the old code. No Java fixture move reaches it; a fixture
  scenario from (7, 7) needs a new collection on megamek `rl-skid-charge-log` (BACKLOG row).
- **F2, displacement into a building hex** is a made-up placement (the roof, possibly several levels up, Downtown
  only), not Java's (inside, at the unit's elevation, wall / collapse / basement rolls): kept, flagged `unported`,
  pinned by `test_into_a_building_is_the_roof_stand_in` as not Java's, named in the B2 row and in
  docs/sim-status.md.
- **F5, roll-log readers.** The `skid_avoid` / `skid_charge` records of megamek `rl-skid-charge-log` sit in
  `physical_attacks`. Readers of kicks and punches now leave them out (`reconstruct.physical_phase_attacks`):
  `validate_physical_attacks_trace`, outcome-parity's Java `rolls["physical"]` (the sim counts physical-phase attacks
  only), the melee coverage requirement, `princess_melee_states.py`, `test_val_pilot.py`, `test_val_melee_elevation.py`
  (which raised on an unknown type), `test_princess_reset.py`; `fire_exchange.py` and `breach_replay.py` still leave a
  log with a skid out, under its own reason; the aimed-shot attribution in `test_roll_log.py` keeps the charge's
  record (its clusters' location rolls are its own). Tests `TestRollLogReaders` fail on the old code. The megamek
  branch is merge-ready once these readers are on master (BACKLOG).
- **F6**: no hash reference and no parity table re-recorded.
- **Readings after the fixes.** Game hash (both references, compiled and pure-Python pathfinder): long reference
  IDENTICAL in both forms; default reference the same 3 Downtown games differ, with the same digests as at `65278dc`
  (so no further game changes: the hash cells are 1 vs 1, which F1 does not reach, and none meets F4's water case).
  Unit suite at -n 6: 2,223 passed, 1 failed (the known `test_passive_starts::TestMeasurement::
  test_data_file_reproduces_the_tool`). Gate not rerun: F1 needs 1 vs N, F4 a displacement out of depth-1 water and
  F5 only reads Java records; the gate's stored Java counts were collected on megamek main, without skid records.

