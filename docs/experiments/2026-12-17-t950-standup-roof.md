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

Rule: a mek whose get-up roll passes is up for the rest of its move (every board, RL unit, scripted opponent and
Princess; only a move that steps onto a roof, or starts inside a building, plays differently: before, the roof
step stopped it there, prone, with no roll; now it walks on). Consequences in play: the rest of the move's steps
(their skid / backward / wall rolls and collapse checks), the end hex, posture, MP and movement type (a run's
heat and TMM), the run-with-damage roll after the steps, and everything after.

- **Parity gate** (3 workers, tree `f5dfcd8f`; 61 cells, 27,200 games): every BattleForce 2 and Woodland cell
  moves by +0.0 (unchanged by construction). Two groups print BRANCH:
  - `princess__locust_v_locust__citydowntown`: WIN now flagged (gap +5.5, z +2.9; move +1.1 from +4.4 on
    master `ba6e56e0`). Cause: this fix. Same seeds on both trees: 84 of 1,200 games change, 34 outcomes; the
    Locust (fast, onto roofs) is the unit whose stored Java record this fix follows. The dual Locust cell
    changes 121 games, 64 outcomes, and stays ok.
  - `dual__trebuchet_v_trebuchet__citydowntown`: LOSS now flagged (gap +7.8, z +2.6; move +0.8). **Not this
    branch**: master `ba6e56e0` prints the same group with the same numbers (`--only` run on a base worktree);
    the accepted table predates the T-760 merge. Left to the director (the table is re-recorded only after review).
- **Game hashes**: `game_hashes.json` 1 of 320 games differs (`jenner_downtown_sprint` seed 1006),
  `game_hashes_long.json` 1 of 88 (`locust_downtown_long` seed 1001); both IDENTICAL on the base tree. Each is
  this rule: round 22 (Jenner) / round 13 (Locust) the RL unit stands up and steps onto a roof; the base stopped
  it there prone with no roll (the Locust four rounds running, rounds 13-16: a unit held prone on the roofs),
  the branch walks it on standing. Not re-recorded here (the references are re-recorded on the integrated tree).
- **behaviour_diff** (`--base ba6e56e0`, 1,083 states): `moves`, `obs`, `princess`, `fire`, `physical` 0
  changed; `psr` 5, `step` 4, `reward` 4 (ExpectedDamage; WinLoss and outcome in 1), all in states of class
  board `downtown`, building `rl-on-roof`, posture `rl-prone` (5 of the grid's 12 roof states: the RL unit prone
  on a roof, `roof0-prone` for Locust, Trebuchet, Preta, Hunchback, UrbanMech). The 43 UNEXPECTED lines are these
  states: the `--expect` clause given (`psr,step:board=downtown,posture=prone*`) did not match the posture value
  `rl-prone` nor name the reward family; cause of each: this rule.
- Tests re-pinned: none. Changed control: `test_other_unit_lists_java.py::test_scripted_opponent_plays_its_moves_as_the_rl_unit` (above).
- Training: Downtown checkpoints played with the bug (their prone units stuck on the first roof); no
  observation feature changes shape or meaning.

## Falls at the end hex: the replay harness (former T-954, T-955)

The street-move replay (`tests/test_street_moves_java.py`) left two records differing from Java: a breached-leg
Preta (`topup/downtown_preta_hbk_s2_2:36`) "walked" 3 MP where Java rolled running with a damaged hip and fell, and
an UrbanMech's jump landing (`topup/downtown_urbie_urbie_s1_2:11`) whose fall hit LL in the sim, LT in Java.
**Both were the harness, not the sim.** `test_buildings_inside.inside_move` identified the move by Java's facing
after the decision, but a fall at the end of the move turns the unit: new facing = facing + d6 - 1, the same die
choosing the hit side (front 0, right 1-2, rear 3, left 4-5; `TWGameManager.doEntityFall`, TWGameManager.java:
24885-24901, :25124-25128; `RollLog.fall_facing` is the new facing, :25130). The Preta fell on its right side to
facing 5, so its move ended facing 3 or 4; the facing-4 move is 4 MP, a run (walk MP 3 is Java's too: the breached
leg's hip is a hip crit, `Mek.legHasHipCrit` / `BipedMek.getWalkMP` :123-145, TW `ceil(5 / 2)`), and it replays
Java exactly; the harness had picked the facing-5 move (3 MP, a walk). The UrbanMech's fall was on the right side
to facing 2: the jump ended facing 0 or 1 (both replay exactly); the harness had fed the sim the facing-2 jump, so
the fall's direction die (read relative to the sim's facing) turned it 0, front table, roll 9 = LL.

Rule now in the harness: a move with a fall (not a skid's, not a get-up's) is matched on Java's hex, on a facing
whose turn to Java's fall facing gives the fall's hit side, and on the move making the roll (running with damage:
a ground move over walk MP; landing / jumping into water: a jump). Stored Java records with a fall at the end of
the move (`runs/java_corpus/6463b6e96d/raw`, every set and board, the moving unit's failed running-with-damage,
landing or jumping-into-water roll): **248** (103 / 39 / 106; BF2 169, Grass 27, Woodland 22, Desert 19,
Downtown 11), **200** of them on a side other than the front, where Java's facing after the move is not the move's.
In the street fixture: 8 replayed, all exact (`FALL_MOVES`, the two former to-dos and three that the old rule left
unidentified: `urbie_urbie_s0_4:35`, `preta_preta_s1_2:35`, `treb_treb_s1_5:13`); a seeded error (a fall that
does not turn the unit) fails the 6 that are not on the front. No sim change; `megamek_gym/` untouched.

## Next steps

- The agent reads 1.0 on prone-start moves that fall 3.6 % (BF2) of the time from Java's two unpriced rolls and
  23 % of them (BF2) from the get-up itself: a sim-side "true odds" input (the get-up, water and run-damage rolls priced) is a
  rules fact, not an opponent model. Candidate direction D-033.
- The standing test covers ground moves only (jump landing rolls are not intercepted): T-951.
