# A prone mek's arm weapons: Java's rule at resolution (T-934)

> **Bottom line** — *Prone arm fire: Java's declared-order rule, dice and ammo* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim fire a prone mek's arm weapons as Java resolves them (declared order, dice, ammunition, heat)?
> **A:** Now it does: an arm weapon after any earlier declared one in the other arm is impossible, still rolls 2d6 and spends ammo. 36 of 408 hash games change, each explained; gate unmoved.

Date: 2026-12-17 · Status: done
Git: megamek-gym branch `t934-prone-arms` on master `26ea915`; megamek `6463b6e96d` (read-only, not compiled)

## Question

T-934 (branch `java-only-validators`, commit `5f97553`, another agent's audit; the line is not on master): a prone
Trebuchet in `psr_ct3_trebuchet_gyro` (owner 1, round 8) declared LA ML, RA ML, RA ML, LA SRM 6; Java fired the
left laser only (heat 0), the sim the left laser and the left SRM 6 (heat 4). Reported second part: Java rolls the
2d6 and spends ammunition for a shot that turns out impossible, the sim does neither. Verify both at the source,
size them, pin them on stored Java records, follow Java in every place that uses the rule.

## Hypothesis and decision rule (written before the fix)

- Java blocks an arm weapon of a prone biped when *any* attack of the same unit listed before it is in the other
  arm, fired or not; the check runs at resolution only; an impossible attack still rolls and spends.
- Only the Trebuchet's plans interleave arms (its plan sort puts the left laser first, the right lasers next, the
  left SRM 6 after them), so only its fired set changes; every unit with weapons in both arms draws more dice; the
  Locust's right machine gun spends a round it cannot fire.
- Accepted if: the stored-record tests fail on the old sim and pass on the new; every stored replay stays exact;
  every changed game-hash game is a game in which a declared attack was impossible at resolution (the only place the
  code changed); the parity gate's moved groups (if any) are explained by this cause; no observation or legal-action
  change.

## Java at the source (megamek `6463b6e96d`)

| Question | Answer, with the lines |
|---|---|
| What blocks | `Compute.getProneMods` (Compute.java:2428-2604), biped branch: either arm bad -> every weapon impossible (`AeProneArmDestroyed`; Total Warfare: `TWRulesTarget.proneFireWithOneArm` returns the TacOps option, off); leg weapons impossible; an arm weapon impossible if `isFiringFromArmAlready(game, weaponId, attacker, otherArm)` (2582-2586); else +2. `isLocationBad`: internal structure destroyed, blown off before this phase, a breached *leg* (Entity.java:4792-4797); a breached arm does not count. Quads, tripods: other branches, none in the roster. |
| Whose attacks, which order | `isFiringFromArmAlready` (2611-2631) walks `game.getActions()` in list order, stops at this weapon's own attack, and returns true on any earlier `WeaponAttackAction` of the *same entity* whose weapon is in the other arm (or a split weapon in its torso: none in the roster). Fired or not: the list holds what was declared. |
| Declaration vs resolution | `processAttack` adds the actions to the list unchecked (TWGameManager.java:10502-10560). `resolveOnlyWeaponAttacks` (11676-11701) calls `Weapon.fire` per action in list order; it computes `toHit` on the whole list, before any handler resolves (damage comes later in `handleAttacks`). |
| Princess's plan | Her client clears its action list at the firing phase (Game.java:1055-1070) and holds only other units' attacks (broadcast by the server, TWGameManager.java:10723-10735), never her own while she plans: `FireControl` values every arm weapon. |
| What an impossible attack still does | `Weapon.fire` (Weapon.java:122-128) builds the handler first: its constructor rolls `rollGunnerySkill` = `Compute.rollD6(2)` (WeaponHandler.java:2094-2098, Crew.java:1684-1690), calls `useAmmo` (2100-2105: ammunition, `setDone` -> `setUsedThisRound`, 2186-2188), marks the target attacked; then the IMPOSSIBLE handler is dropped: no heat (`addHeat` is in `handle`, 2251), no resolution. |
| Other shots impossible at resolution | None in practice: every `toHit` is computed before any damage is applied, so a target destroyed earlier in the phase or a weapon lost in it does not make a later declared shot impossible (the sim already resolves fire simultaneously). A shot impossible for any other reason (out of arc after all, no line) would draw and spend the same way; the sim's declared plan shots never are (measured below: 0 such events in 408 game-hash games). |
| Java's firing report | `RLBotClient.buildFiringReport` runs at the RL client's own firing turn, before its attacks (RLBotClient.java:866-905): the RL unit's weapons never meet the rule there; an opponent that declared first has her attacks in the client's list, so her blocked weapons read "Prone and firing from other arm already." (seen in `tests/test_sprint_java.py`). |

## Sizing on stored Java records (measured)

megamek `6463b6e96d` corpus games (`runs/java_corpus/6463b6e96d/games`, dual-bot, both units through Princess's
fire control; firing reports deduplicated by game, round and unit):

| Unit | firing reports | with a plan | prone, plan | prone, both arms in plan | fired set differs (interleaved) |
|---|---|---|---|---|---|
| Hunchback | 2,659 | 1,478 | 23 | 4 | 0 |
| Jenner | 2,598 | 1,402 | 19 | 7 | 0 |
| Locust | 3,111 | 1,494 | 57 | 8 | 0 |
| Preta | 2,657 | 1,607 | 43 | 0 (one arm weapon) | 0 |
| Trebuchet | 2,458 | 1,223 | 38 | 15 | 14 |
| UrbanMech | 8,596 | 4,112 | 44 | 13 | 0 |
| **All** | 22,079 | 11,316 | 224 | 47 (0.42 % of plans) | 14 (0.12 %) |

In all 47 "both arms" phases the sim drew fewer dice than Java (a shift of every later die of the game); in the 8
Locust phases it also kept a machine-gun round Java spends; in the 14 Trebuchet phases it fired the left SRM 6
(+4 heat, a hit Java never makes). Checked-in sets: `java_corpus_states` 11 both-arm prone plans (3 interleaved),
`building_fire_states` 19 (13), `sprint_states` 1 (1).

## Why no stored test caught it

- `fire_exchange.java_declared` (the replays' "Java declared" list) implemented the *sim's* rule (first arm
  claims), and a declared sim shot without a Java hit record is replayed as a miss: the left SRM 6 the sim fired
  "missed" every time. Its dice are routed per attack, never as a stream, so a missing 2d6 is invisible.
- The corpus compares Java's plan (which values every weapon, as the sim's) and each weapon's to-hit alone.
- The stream replays (`physical_stream`, `crit_slot_stream`) are weaponless physical games.
- The heat validators read Java's `weapons_fired_heat`, the plan's declared heat.

## The change

| Place | Before | Now (Java's, in that place) |
|---|---|---|
| `firing.declare_fire` (the resolution of both units' fire) | the first arm that fires claims the unit; the other arm's weapons dropped, with no dice and no ammunition | `firing.prone_arm_blocked`: an arm weapon is impossible after any earlier declared one in the other arm; every declared weapon draws its 2d6 in list order and spends its ammunition, an impossible one adds no heat and no shot; both arms count as used this round (no consequence: a prone mek cannot punch) |
| the same, without an explicit plan (`weapon_indices=None`) | every fireable weapon | only the weapons with a to-hit number are declared (the default list a caller gets is a possible list; no game path uses it) |
| `_build_firing_report`, the opponent's weapons when she declared first (`rl_moves_first` false) | to-hit as alone | her blocked weapons `impossible`, to-hit 13 (Java's report shows them impossible: her attacks are in the RL client's list). The RL unit's own weapons: unchanged (Java builds its report before its own attacks) |
| `best_firing_plan`, `reply.expected_damage`, Princess's plan | every arm weapon valued | unchanged: Princess's client holds none of her own attacks while she plans |
| a shot impossible by to-hit inside a declared plan | skipped, no dice | draws 2d6 and spends ammunition (Java's handler). Never met: no such event in the 408 game-hash games or the 1,083 behaviour-diff states |

Observation and legal actions: unchanged (`obs`, `moves` families of the behaviour diff: 0 of 1,083 states). The
firing report changes only on the opponent side when she declared first; it feeds the reward (expected damage),
not the observation.

## Tests (no JVM; 15 tests, `tests/test_prone_arm_fire.py`)

On the sim before the fix 10 fail, 5 pass (the 5: the plan is unchanged for two units, the RL-first report, a
standing unit, Java-only stream placement).

- `TestJavaRecords` (stored building `attack` games, Java's own plans): heat and ammunition after the round per
  phase (the Locust failed: sim 199 machine-gun rounds, Java 198); no Java hit ever by a weapon Java's rule blocks
  (34 blocked declared shots, 10 the old rule fired; chance all miss at their numbers 3.6e-6, asserted < 1e-4).
- `TestJavaDiceStream`, new seeded duels (`tools/validation/prone_arm_games.py`, megamek `6463b6e96d`, 1 JVM, 3
  games, Trebuchet vs Jenner both prone two hexes apart on Grasslands, 20 firing phases, 89 impossible attacks):
  on Java's reproduced stream every phase's to-hit block has a place when every declared attack draws its 2d6;
  with no dice for the impossible ones, or the old rule's fired set, 10 of 20 phases have none. The sim's
  declaration of both plans on Java's stream from the one placement (11 phases) draws exactly the declared dice
  and rolls Java's numbers for every Java hit, below the number for every other shot.
- `TestRule`: the interleaved Trebuchet, Jenner left-then-right, the Locust's machine gun, the dice keep their
  place, a standing unit, an arm destroyed (no shots, dice drawn), the default declaration.
- `TestFiringReport`: the opponent declared first (marked) and second (not); `test_plan_ignores_the_rule`.

Also changed: `tests/sim_validation/fire_exchange.java_declared` (the replays' Java list) used the sim's old rule,
now Java's (minimal edit in the validators' area); `tests/test_self_consistency.py`'s "prone: second arm" class
reads `prone_arm_blocked` and the report's marks.

## Unit suite and the pins that moved

Full suite (`-n 4`, rebased tree): 4,782 passed, 19 failed. 6 fail on master `26ea915` as well (the merge of
java-only-validators: `test_scripts_help` x4 on `tools/validation/validator_audit/*.py`, `test_to_hit_java::test_case_count`
5638 vs 5461, `test_tracking_docs::test_cited_ids_exist` on `docs/STATE.md` citing T-930 / T-933): not this branch's,
left alone. The other 13 pass on master; each is a seeded game or a pin that this rule moves, and every failing
game test has a blocked prone arm attack in its game (a pytest plugin counting `prone_arm_blocked` hits):

| Test | Cause, and what was done |
|---|---|
| `test_game_hash` (2) | the references' `sim` field: 510c0cc6 |
| `test_damage_timing[96]` | seed 96's game moved (4 events: now a WIN, nothing pending); seeds 0-1500 rescanned, seed 14 (the opponent's SRM 4 pending, jets CT 1 / RT 2, a DRAW) |
| `test_terminal_reward[jenner-heat-33]` | the game moved (1 event); rescanned from 0, the first Jenner heat ending is 188 |
| `test_princess_scorer_inputs` | other games (6 events): the T-511 known gap count 0 -> 4 |
| `test_reply_equivalence[downtown, woodland]` | their games moved (1, 3 events): re-recorded, 92 -> 94 and 89 -> 92 decisions, every other cell identical |
| `test_observation_order[Locust]` | the moved game (1 event) reaches an enemy destroyed by a fall in her own move, whose observation (T-012, the round played out) has no line from any hex; the check asserted a line from the table: it now asserts the game's rule (no line to a destroyed enemy). A test gap since T-012, not a sim change |
| `test_self_consistency` (5) | the same default states (Woodland, Desert, BF2 `n` unchanged): "prone: second arm" +9 each (Java's rule blocks more), and a new known class "T-934 report: blocked prone arm" (5 / 3 / 4): the reward reads the opponent's report with her blocked weapons impossible, the reply blocks value her plan. Downtown: other games (4 fewer firing states) |


## Checklist

- **Parity gate** (`outcome_parity.py gate --workers 4`, on the tree before the last rebase, sim identical):
  `GATE: no group moved`, 61 cells, 27,200 sim games, 907 s; no MOVED / BRANCH group.
- **Game hashes** (rebased tree): 30 / 320 default and 6 / 88 long games differ. An instrumented replay
  (`declare_fire` and the report marking wrapped) finds a blocked prone arm attack in every one of the 36 and in
  none of the 372 identical games; no shot impossible by to-hit in any game; 3 default games (Trebuchet: bf2,
  desert, grass) change the fired set, the rest only dice and ammunition. Both references re-recorded whole
  (29 reward digests, 19 step counts changed with them).
- **Behaviour diff** (`--base master --expect "step,reward:posture=*prone*"`, 1,083 states): moves, obs,
  princess, fire, physical, psr unchanged; step 27 states, reward 3. UNEXPECTED: 52 changes in 9 states whose
  starting posture is standing (gyro / hip / leg-actuator poses, a play state): the unit falls in the stepped round
  and fires prone. Instrumented replay of all 1,083: the 27 changed states (step and reward) all declare a blocked
  prone arm attack, none of the 1,056 unchanged ones do.
- **Speed** (`game_hash.py time --games 4 --jobs 4`, loaded workstation, alternated twice): master 43.4 / 49.6
  ms per step, branch 55.6 / 47.5: no difference beyond the noise of the machine (the rule adds one pass over a
  prone unit's plan).

## Follow-ups

None required. Sizing note: the fired set differs only for Trebuchet plans (1.1 % of its plans in the corpus), the
dice stream in every prone phase with weapons in both arms (0.42 % of plans).
