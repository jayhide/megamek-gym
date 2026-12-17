# T-950: a prone mek that stands up and steps onto roofs

> **Bottom line** — *A stood-up mek is up for the rest of its move (roof steps)* · kind `sim-port` · verdict `ported`
> **Q:** Why does a Downtown stand-up move priced 1.0 end prone on the first roof, and does the RL list's price hold the rolls its moves make?
> **A:** Sim bug: the prone flag stayed on through the move, so a roof step stopped the unit, prone, no roll (Java's Locust record ends on the roof, up). Fixed. Price vs rolls now exact; 2 Java-own unpriced rolls after a get-up.

Date: 2026-12-17 · Status: concluded
Git: megamek-gym branch `t950-roof-standup` (off master `ba6e56e0`); megamek `6463b6e96d` (read only, no JVM)

## Question and rule

T-950: in the dual Trebuchet Downtown games (sim seeds 100349, 100701) a prone unit, RL unit or scripted
opponent, that stands up and then steps over roofs "falls" although the RL list prices the move at
`success_probability` 1.0. Either the price is wrong, the execution rolls something Java does not, or both are
Java's. Rule: follow Java; decide from the source, then from the stored Java records; a live fixture only if
neither decides.

## Java (source, megamek `6463b6e96d`)

- **Price.** `RLBotClient.getMovePathSuccessProbability` (RLBotClient.java:2007-2033): the product of
  `Compute.oddsAbove` over `SharedUtility.getPSRList(path)`, **skipping "getting up"** (:2015-2018). The list is
  compiled with the entity as it is, prone: `TWRulesPSR.checkRunningWithDamage` needs `entity.canFall()`
  (not prone), and the water-entry roll of a prone start is not in it either (the sim's `_NO_WATER_ROLL`).
- **Execution.** `MovePathHandler.processSteps`: the GET_UP step sets the entity **not prone** before its roll
  (`entity.setProne(false)`, MovePathHandler.java:3135, then `doSkillCheckInPlace`); a roof step makes no
  piloting roll, only the building's collapse check with the unit on it
  (`checkBuildingCollapseWhileMoving`, :4828-4853); the move ends early only on a fall
  (`!wasProne && entity.isProne()`, :5188-5194). After the steps, `checkRunningWithDamage` again (:1328),
  the entity now up.

## What the sim did

Of the four 1.0-priced "falls" in the two seeds, two were failed get-up rolls (Java's own: the price leaves the
get-up out) and two were **no fall at all**: `_execute_move_steps` cleared `unit.prone` only at the end of the
move, so `_resolve_movement_psrs`' roof step (`if unit.prone or unit.destroyed`, meant for a collapse that drops
the unit) took the unit that had just stood up for a fallen one. The move stopped on the first roof hex with the
unit still prone, no roll, no damage, a record with `fell: True` and no `psr_reason`. The same check in
`_inside_move_steps` (a start inside a building) had the same flaw. The list's odds were right.

## Stored Java records

`runs/java_corpus/6463b6e96d/raw` (every set: ac10, skid, topup, water; 159 Downtown games): 640 decisions of a
prone unit, 32 with a roof move in the list, 6 of those with a failed get-up. The chosen move is identified by the
post-move state (firing report: hex, facing, MP; 64 decisions match no move, 57 match several, none of those
ambiguous ones all roof moves): **exactly one** stored stand-up + roof move,
`topup/downtown_locust_locust_s0_2.json.gz` round 7, entity 2: prone at (0, 12) facing 4, get-up TN 5 rolled 6,
skid check TN 4 rolled 4, steps (1, 11), (2, 11), (1, 10) at elevation 2, (0, 10) at 2, priced 0.916; Java ends
at (0, 10) facing 3 on the roof, **standing**, 12 MP, a run, `delta_distance` 4. The sim before the fix: stopped
at (1, 10), prone. The position probes (`games/probe`, `games/inside`) are standing units only. No live fixture
was needed.

## Fix

`game_movement._execute_move_steps`: a successful get-up sets `unit.prone = False` at once (as Java's GET_UP
step); the end-of-move and refused-step branches key on "stood up this move" instead of the flag. Tests first:
`tests/test_standup_roof.py` (the Locust record replayed on its dice, failing before; every prone-start roof move
from every Downtown hex ends where priced, 1,884 failures before). `tests/test_other_unit_lists_java.py`: its
control "the elevations change the play" held only through this bug (with the fix the elevation and bare plays end
alike on all 980 prone and 1,614 standing roof moves, 3 seeds); the control now counts the roof steps' collapse
checks (made by the elevation play, the same for the RL unit and the opponent, none by the bare play).

## Widened: price against rolls (sim only)

Measured on the fixed tree (`f5dfcd8f`): every parity-reference cell (61: Downtown, BattleForce 2, Woodland;
dual and Princess arms), 100 seeds each (300000-300099), every executed move of the RL list (RL unit, and the
dual arm's scripted opponent). Ground moves, "failed roll" = a `_roll_psr` or building-wall roll failed; jumps by
their falls (their landing rolls bypass `_roll_psr`).

| Moves | n | expected (sum 1 - p) | observed |
|---|---|---|---|
| standing, ground, Downtown / BF2 / Woodland | 46,865 / 39,756 / 8,128 | 3,497.7 / 871.3 / 23.4 | 3,490 / 848 / 26 |
| standing, jump (falls), Downtown / BF2 / Woodland | 7,457 / 7,942 / 3,128 | 114.2 / 362.5 / 33.9 | 109 / 374 / 37 |
| standing, priced 1.0, all boards | 75,884 ground, 16,266 jumps | 0 | 0 |
| prone (get-up passed), priced 1.0, Downtown / BF2 / Woodland | 18,230 / 4,058 / 840 | 0 | 45 / 146 / 32 |

Per p-bucket the standing rows stay within |z| <= 1.7. Every prone 1.0 failure is one of two causes, both
Java's own (the list is compiled prone, the server rolls with the unit up): **running with a damaged hip or gyro**
(Downtown 44, BF2 137, Woodland 32; 3.4 % of BF2's prone 1.0 moves) and **water entry** (1, 9, 0). The
failed get-ups (Downtown 840 moves, BF2 1,200, Woodland 413 priced 1.0) are the third, by Java's design.
No other cause, and no "fell" without a roll after the fix.

**Standing test (exact, by construction)** `tests/test_move_price_rolls.py`: every ground move of the list from
every 11th hex of Downtown and BattleForce 2 (Trebuchet, Locust; standing and prone, a damaged hip on every 5th),
played with every piloting die a 1 once the unit is up: a move priced 1.0 makes no roll that can fail and ends
where priced; a move priced below 1.0 fails a roll. 26,298 moves; the two Java-own classes pinned by count. The
control: the pre-fix tree gives 44 `other: priced 1.0` on the Downtown Locust.

## Behaviour changes

<!-- filled from the gate, game_hash, behaviour_diff -->

## Next steps

- The agent reads 1.0 on prone-start moves that fall 3.4 % (BF2) of the time from Java's two unpriced rolls and
  ~1 in 3 from the get-up itself: a sim-side "true odds" input (the get-up, water and run-damage rolls priced) is a
  rules fact, not an opponent model. Candidate direction D-033.
- The standing test covers ground moves only (jump landing rolls are not intercepted): T-951.
