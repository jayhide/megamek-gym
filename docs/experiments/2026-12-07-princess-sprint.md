# Princess's sprints (TacOps sprinting option on)

> **Bottom line** — *Princess's sprints (TacOps sprinting on)* · kind `sim-port` · verdict `ported`
> **Q:** What does Java's Princess do with the TacOps sprinting option on, and does the sim's Princess do the same under allow_sprint?
> **A:** Ported, exact on open boards: she sprints via her long-range list and prone turns (81 of 596 picks) and ranks a sprint as if she could fire; 729 sprint paths match bit for bit; nothing changes with the option off.

Date: 2026-12-07 · Status: concluded (port done; gates in "Gates")
Git: megamek-gym branch `princess-sprint` (off master `3a162de`), review fixes on
`princess-sprint-fix` (with master `bf07f8d` merged); megamek branch `rl-princess-sprint-dump`
(main `58f1e61fa3` + `rl-mtc-dump` + `rl-hazard-dump`, logging only; fast-forwarded into megamek
`main` = `bc731f3993` with the review fixes)

BACKLOG row: "Port Princess's sprint decorations". Blocks root Future Goal 3 (sprint in training):
until the sim's Princess handles the option as Java's, no `allow_sprint` result can be read.

## Question and what was written down before the collections

What does Java's Princess do with `tacops_sprint` on, and does the sim's do the same under
`allow_sprint`?

Reading of the source before any game (to be confirmed or refuted by Java's records):

1. Her unit paths do not sprint: `PathEnumerator` searches to run MP
   (PathEnumerator.java:289, `min(getRunMPWithoutMASC, getRunMP(NO_GRAVITY))`).
2. Her long-range list does: `PathDecorator.decorateGroundPath` (PathDecorator.java:132) decorates at
   sprint MP whatever the option; with the option on `MoveStep` compiles a step past run MP within
   sprint MP as `MOVE_SPRINT` (MoveStep.java:2165-2186, `canUseSprint` :4168) instead of
   `MOVE_ILLEGAL`, so `PathRanker.validatePaths` (:218) keeps those paths, `clipToPossible`
   (Princess.java:2992) keeps the long-range path up to sprint MP and
   `BulldozerMovePath.addStep` starts its leveling costs later.
3. Her ranker has no sprint rule: the quick estimate (`BasicPathRanker.java:480-486`) is
   `getMaxDamageAtRange × 0.42` whatever the movement type, as if she could fire after sprinting;
   the fall term reads the path's success probability (rolls at +2 for a sprint,
   `Entity.addConditionBonuses`, Entity.java:8013); the physical terms go through
   `FireControl.guessToHitModifierPhysical` (her own kick after a sprint impossible; the enemy's
   kick at her sprint path −1, `TH_TAR_SPRINT`, FireControl.java:384-387).
4. A sprinted enemy changes nothing in her quick estimate (no to-hit in it); it is −1 in her kick
   guess and in her fire control (both already pinned, `tests/test_sprint_java.py`).

Decision rule: the port is accepted on Java's own records in the pattern of
`tests/test_princess_longrange.py` — per decision of real-Princess games with the option on: the
long-range search, the clipped path, the decorations with their movement type, the ranked set and
behaviour, rank and expected damage bit for bit, her pick first — exact on Woodland / Desert
Mountain 2, counted by cause on BattleForce 2 / City (Downtown) (the unit-path gaps there are
known and out of scope). Stop and report instead if Java's Princess turns out not to sprint, or if
her sprints need machinery beyond the long-range list.

## Collections

All on megamek `rl-princess-sprint-dump` (`bc731f3993`), `tacopsSprint` on, the real Princess,
`MEGAMEK_RL_DEBUG=paths,physk`, `tools/validation/princess_path_states.py --tacops-sprint
--keep-logs` (new options: `--policy`, `--opp-unit`, `--opp-state`, `--cell`). Her dice and ties are
not reproducible, so the records are the pin, not the seeds.

| Cells | Games | What |
|---|---|---|
| `c1_{wood,des,bf,dt}_park` | 4 × 18 | six mirrors, the RL unit parked on its start hex, 8 rounds |
| `c1_{wood,des,bf,dt}_eng` | 4 × 18 | six mirrors, the RL unit on the `engage` policy (it sprints itself) |
| `prone_{hb,jn,tb}` | 3 × 6 | her Hunchback / Jenner / Trebuchet with a leg destroyed (`destroy_locations`), 4–5 hexes from a parked RL unit |
| `kick_{w14,w15,d14,d15}` | 4 × 6 | her Locust without its laser (`weapons_destroyed: [2]`) closing on a parked RL unit, Woodland and Desert Mountain 2 |
| `gyro_{wood,bf}` | 2 × 9 | review fixes: her Hunchback / Locust / Jenner with a gyro hit (`{"crit_state": {"gyro_hits": 1}, "crit_state_on_server": true}`), RL unit parked, Woodland and BattleForce 2 (the running-with-damage roll of her runs and sprints) |

192 games, 1,186 decisions → `tests/data/princess_sprint_states.json.gz` (968 kB; the gyro cells
appended, the other 1,080 decisions unchanged: recompacting `c3_kick_w14` reproduces its stored
decisions exactly) and
`tests/data/princess_sprint_kicks.json.gz` (13 sprint paths next to a moved enemy with Java's kick
guesses). A first run of the kick cells destroyed weapon 0 (a machine gun in Java's weapon order, not
the laser) and is not in the fixture.

## Results (all measured, `tests/test_princess_sprint.py`)

**What Java's Princess does.** She sprints. Java's pick is a `MOVE_SPRINT` path in 81 of the 596
compared decisions of the Woodland / Desert Mountain 2 cells (17 of 103 with the RL unit parked on
Woodland), always from her long-range list or as a prone turn. Reading 2–4 above held; reading 1
was wrong in one place:

- **Long-range list (reading 2, confirmed):** 28,266 sprint decorations in the exact cells' lists;
  the clipped long-range path runs to sprint MP.
- **Unit paths (reading 1, refuted for prone units):** a prone unit's turns lying down
  (`PronePathFinder`) past run MP are `MOVE_SPRINT` unit paths: a mek on one leg has walk 1, run 1,
  sprint 2 (`Mek.getSprintMP`, Mek.java:1050-1069), so its two-hexside turns are sprints, ranked
  with own damage and picked. Standing units' unit paths do not sprint (search to run MP).
- **Ranker (reading 3, confirmed):** 729 stored sprint paths ranked bit for bit (rank and expected
  damage), 57 of them with own damage > 0: she scores a sprint as if she could fire. The sim's
  former zero (`princess.score_move_parts`, marked NOT JAVA) is removed.
- **Kick guesses (reading 3 / 4, confirmed; the `TH_TAR_SPRINT` pin):** on the 13 sprint paths next
  to a moved enemy her own kick is impossible and the enemy's kick is Java's number exactly — 7 on
  the eight standing paths, 8 for the same path as a run (the control).

**The port against the records.**

| Cells | Compared | Decision ok | Not reproduced | Rank exact / her pick first |
|---|---|---|---|---|
| Woodland, Desert Mountain 2 (`c1_*`) | 459 | 456 | 3 (named; each the same with the flag off) | 453 / 453 (3 never rank-compared, named) |
| prone | 42 | 42 | 0 (2 rebuilt with the pilot awake, below) | 28 / 28 (14 stale-unit skips) |
| kick | 95 | 95 | 0 | 95 / 95 |
| gyro, Woodland (review fixes) | 27 | 21 | 6 (named, two classes; each the same with the flag off) | 16 / 16 |
| gyro, BattleForce 2 (counted) | 40 | 38 | 2 | 30 / 29 |
| BattleForce 2 | 215 | 185 | 30 (unit paths 25, long-range set 4, ranked set 1) | 188 / 188 |
| City (Downtown) | 203 | 57 | 146 (unit paths 128, ranked set 15, behaviour 3) | 59 / 59, 7 ranks differ |

Searches and lists differ nowhere on the exact cells; with the option's flag off in the sim all 19
long lists of `c1_wood_park` differ (control), 11 of 13 `prone_tb` decisions lose their unit paths
(control), and the old zero rule moves ranks (control).

The named exceptions on the exact cells (`tests/test_princess_sprint.py` `EXCEPTIONS`; each the
same with the sim's flag off, `TestControls.test_exceptions_are_not_sprint_behaviour`):

- `c1_wood_eng` Locust seed 10 round 6: her unit paths are neither the list found around the RL
  unit's old hex nor around its new one. BACKLOG row.
- `c1_des_eng` Jenner seed 11 rounds 6–7: her Jenner (both legs, left arm lost, standing at (5,6)
  facing 4; the one-legged prone Jenner is the RL unit beside her): the sim lists 12 jump paths onto
  (3,9) and (3,10) (level 5, every facing) that Java's unit paths lack; nothing else differs. Cause
  open, BACKLOG row. (Corrected by the review: this entry first said her Jenner stood on one leg.)
- `gyro_wood` Jenner 41/3, Locust 42/6: prone with a destroyed gyro on a destination hex; Java's
  ground long-range path is the get-up step alone, the sim finds none for a unit that cannot stand.
  BACKLOG row.
- `gyro_wood` Jenner 42/3, Locust 40/2, 41/2, 42/2: the success-probability cache by end state,
  seeded in list order; with the running-with-damage roll paths to one end state differ in
  probability, and Java's decoration order (a `HashSet`) is not reproduced: Java drops end states
  the sim keeps. Not sprint-specific. BACKLOG row.

Three decisions of the exact cells are never rank-compared (`RANK_NOT_COMPARED`): `c1_wood_eng`
Hunchback 11/3, Locust 12/1 and `c1_des_eng` Preta 12/4 — one of Java's top-ranked paths ends on the
hex the RL unit has just moved onto (the known "path onto the RL unit's hex" class of
`tests/test_princess_candidates.py`); their decisions are exact.

**Stale pilot state (review fix, test side).** Where she moved before the RL unit's observation of
the round, the stored observation's `crew_unconscious` can postdate her decision (a failed get-up,
a fall, a pilot hit). Java's list proves she was awake when she decided (an immobile unit has no
legal step, MoveStep.java:3146; her lists hold legal paths that spend MP), so the test rebuilds her
awake there (`STALE_CREW`: 11 compared decisions, 2 prone, 9 gyro). The two prone decisions this
entry first listed as exceptions "with three pilot hits, none a sprint" are of this class and are
reproduced; Java's list holds sprint turns lying down in each. With the flag as stored (control)
each of the 11 differs in its unit paths.

BattleForce 2 and Downtown are counted, not exact, as before the port (bridge, pavement, buildings:
`docs/sim-status.md` "Princess's candidate paths"); what the option adds there was not separated.

**Found on the way (fixed, test helper only):** `tests/sim_validation/reconstruct.py` did not set
the per-actuator leg flags (`upper_leg_destroyed` / `lower_leg_destroyed` / `foot_destroyed`) of a
reconstructed unit, so the enemy's kick guess missed a foot hit (+1) on one Desert decision. The
review's round-trip test (`tests/test_reconstruct_roundtrip.py`: every unit of seeded sim games
rebuilt from its own record) found next the cockpit hits (in Java's record too) and the sim
record's own fields (a weapon's mount state, blown-off limbs, destroyed equipment mounts, a dead
pilot, `ams_ready`), now read when present; not rebuilt by design: the turn's movement and jump MP
(callers set them) and `out_of_ammo` (Java's `ammo` list).

## Behaviour changes

With `allow_sprint` off: none (gates below). With `allow_sprint` on:

- the sim's Princess sprints (long-range clipped path and decorations up to sprint MP, prone turns
  past run MP), and scores a sprint path's own damage like any path's;
- removing the old zero rule (`princess.score_move_parts`) also changes how she ranks lists that
  hold the RL-bridge sprint tier, the only place the zero reached before: the opponent's RL legal
  list under `opponent_move_source = "legal"`, and the `opponent_move_epsilon` pick with top-k 0
  (the order of its pool), both under `allow_sprint` only;
- `reply.predict_replies` passes the option, so `princess_reply_channels`, `princess_reply_ghost`,
  `predicted_reply_oracle_hex` and `predicted_reply_correct_prob` change with it under
  `allow_sprint` (no checkpoint was trained with both);
- the game-hash sprint cells change (list in "Gates"); `game_hashes.json` re-recorded with the review fixes.

## Gates

All measured on the branch's tree (workstation, 2026-12-07).

- **Game hash** (`tools/validation/game_hash.py check`, references not re-recorded):
  `tests/data/game_hashes_long.json` IDENTICAL in both pathfinder forms (64 games);
  `tests/data/game_hashes.json`: 285 of 296 games identical, 11 differ, the same 11 with the same
  digests in the compiled and the pure-Python form, all in the two cells with `allow_sprint`:
  `locust_bf2_sprint` seeds 1000, 1001, 1003, 1005, 1006, 1007 and `jenner_downtown_sprint` seeds
  1001, 1002, 1003, 1004, 1005. `tests/test_game_hash.py::test_games_match_the_reference`
  therefore fails for `jenner_downtown_sprint` (both forms) until the references are re-recorded
  after review on the integrated tree.
- **Whole-game parity gate** (`outcome_parity.py gate --workers 4`, 25,000 sim games): "GATE: no
  group moved" — no MOVED, BRANCH, NEW or UNATTRIBUTED group (no parity cell plays with the
  option).
- **Unit suite**: 2,894 passed, 3 failed: the two game-hash tests above and the doc-consistency
  path check, which failed only because the new test file was not yet tracked (passes once added).
- **Validation suite** (megamek `rl-princess-sprint-dump`): no assertion failed. First run 182
  passed / 66 errors, second run 220 passed / 28 errors, every error a fixture of one Java trace
  whose JVM gave up waiting for its client ("Accept timed out", load average ~19 with 11 JVMs on
  this machine); the 28 (`tests/test_val_physical_exchange.py`) pass rerun alone at
  `--trace-workers 6`. The first run's output was not kept beyond its last 40 lines
  (`test_val_physical_exchange.py`, `test_val_water_cover.py` and earlier ones not seen); the
  second run covers every test of the suite.
- **Pins moved in existing tests**, all by the reconstruction fix above (confirmed: with the fix
  reverted the four files pass on their old pins), all toward Java: `test_princess_herding.py`
  exact choice 748 → 756; `test_princess_los_state.py` the 4 paths "off" exact (12,922 → 12,926,
  each control −4); `test_princess_hazard.py` BattleForce 2 decisions with every rank exact 116 →
  117 and one prone-water decision exact; `test_princess_tie_break.py` 613 → 614 cases.
- **Speed** (8 seeded random games per cell, pure-Python pathfinder, run beside the parity gate, so
  noisy): ms per step with `allow_sprint` on, master → branch: Hunchback Woodland 8.5 → 8.6,
  Locust Desert Mountain 2 23.7 → 23.1, Trebuchet Woodland 11.9 → 12.9; with the option off
  unchanged. She sprinted in 13 / 16 / 10 of those games' rounds on the branch, 0 on master.

**Gates of the review fixes** (branch `princess-sprint-fix` at `6c3334d`, master `bf07f8d` merged,
megamek `main` = `bc731f3993`; workstation, 2026-12-07, clean tree):

- **Unit suite** (`-n 6`): 2,932 passed, 2 failed: `test_game_hash.py::
  test_games_match_the_reference[compiled-jenner_downtown_sprint]` and `[python-...]`.
- **Validation suite** (one run, `--trace-workers 3`): 248 passed, no error.
- **Parity gate** (`--workers 4`, compiled pathfinder, 25,000 sim games): every group ok, "GATE:
  no group moved"; no MOVED / BRANCH group.
- **Game hash**: the long reference IDENTICAL in both forms; `game_hashes.json` 11 games differ,
  the same 11 as above (`locust_bf2_sprint` 1000, 1001, 1003, 1005, 1006, 1007;
  `jenner_downtown_sprint` 1001–1005), recorded identical in the compiled and the pure-Python
  form; re-recorded from `6c3334d` in its own commit (reference sim pin `6c3334d`).
- **Mutations** (scratch copy, `test_princess_sprint.py` + `test_reply.py` +
  `test_reconstruct_roundtrip.py`): every one of 14 fails at least one test — the search to run MP
  (15), the F1 water tag (1), a sprint's skid factors without +2 (2), its running-with-damage roll
  without +2 (1), `candidate_end_states` without sprint turns (3), prone decorations without them
  (1, the direct `decorate` test only: the game cannot reach it, a prone unit's long path always
  keeps its get-up), prone turns not flagged (12), long-range sprints not flagged (25), the old
  zero rule (11), an own kick after a sprint (1), the game not passing the option to her list (2)
  or to the RL unit's end states (1), `reply.py` not passing it (1), reconstruct without the leg
  actuators (6). The former "+2 on a long-range sprint path's water rolls" has no code left to
  mutate: after the F1 fix a sprint path enters no water.

## Conclusion

Java's Princess sprints with the option on, through her long-range (`MoveToContact`) list and a
prone unit's turns, and ranks sprints as if she could fire after them. The sim does the same on
every Woodland / Desert Mountain 2 record collected. The BACKLOG row "Port Princess's sprint
decorations" is done; Future Goal 3 is no longer blocked by Princess (how the agent selects a
sprint remains the user's decision).
