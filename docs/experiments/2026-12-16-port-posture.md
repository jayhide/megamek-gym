# Port of upstream Princess's combat posture (T-330)

> **Bottom line** — *Princess combat posture ported (T-330)* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim's Princess resolve upstream's combat posture from the game's history and gate her aggression term with it exactly as the new Java?
> **A:** Yes: posture, history and answer equal Java's on all 973 open + 256 BattleForce 2 stored decisions; aggression exact; utility exact on 613 of 849 (was 318); her pick agrees on 766 (was 540).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t330-posture` (from `princess-integ` `54c2565`), megamek `39282d3e55` (dump: `rl-rank-term-dump` `3954a1b63b`)

## Hypothesis

The rank-term set ([2026-12-16-princess-rank-term-set.md](2026-12-16-princess-rank-term-set.md)) found the aggression
term off only under DEFEND with her current distance ≤ 15 (Java 0 there). Ported as Java writes it, with the
resolver's state carried per game, `aggressionMod`, `combatPosture` and `rlCurDist` go exact, and the decisions whose
pending causes are T-330 alone or with ported ones (186 + 99 + 5 + 5) become utility-exact.

## Setup

Java (megamek `39282d3e55`, `megamek/src/megamek/client/bot/princess/`; read, not trusted from the audit):

| Piece | Java | Sim |
|---|---|---|
| Resolved once per round per board, lazily: the first `resolvePosture` call of the round, i.e. her first `rankPath` (`calculateAggressionMod` tests the posture first, for every path); a round she ranks nothing (shut down, pilot out, no valid path) resolves nothing; a round going backwards clears the resolvers (new game) | BasicPathRanker.java:193-198, 470-497, 1096; PathRanker.java:205-209 | `Game.princess_defends` called from `_opponent_moves`' key function when it scores a non-empty list; cached by round in `princess_posture.PostureResolver` |
| Positions read: her deployed units and the enemy's deployed units on the board, as they stand at that moment (after the RL unit's move when it moved first) | BasicPathRanker.java:486-488, 520-535; BotClient.java:725-766 | `Game._princess_positions` (alive, deployed) |
| `meanEnemyDistance`: centroid of hers; Σ distance in list order / count (double) | PostureResolver.java:218-228 | `princess_posture.mean_enemy_distance` |
| `FormationGeometry.centroid`: `Math.round((float) total / n)` per axis | FormationGeometry.java:164-176 | `princess_posture.centroid` (float32 quotient, half up) |
| `resolveAuto`: no reading → ATTACK (history untouched); record the round, drop rounds < round − 3; baseline = earliest recorded of round − 3 .. round − 1, none → ATTACK; rate = (baseline − mean) / (round − baseline) / 1; from DEFEND: DEFEND iff rate > 0.1; else DEFEND iff rate ≥ 0.5. The flee-edge mission (ATTACK) never applies (no flee order) | PostureResolver.java:67-82, 130-205 | `PostureResolver._resolve_auto` |
| Gate: DEFEND and her **current** distance to the closest enemy ≤ 15 → aggression 0 (before the path's 0 → 2) | BasicPathRanker.java:152, 1082-1105 | `score_move_parts(..., defend=)` |
| Dump: `combatPosture` = ordinal (0 / 1), `rlCurDist` = current distance, every path | BasicPathRanker.java:2369 (dump :3791) | `parts` |

Game state: `Game.princess_posture` (new each game in `__init__` / `reset`, copied by `clone`). The reply oracle
previews (`Game.princess_defends_preview`: the answer a ranking would get with the RL unit at the candidate hex,
committed nothing); the round log's opponent moves carry `princess_defend`. A scripted opponent
(`opponent_move_source = "legal"`) has no posture. Not hashed separately by `tools/validation/game_hash.py` (its
effect reaches the digest through her moves and the round log).

Validation: `tests/test_princess_rank_terms.py`. `_sim_posture` replays one sim resolver per stored game in round
order on the positions Java's resolver read (stored `own` / `enemies`); the scoring runs under the replayed posture.
`test_posture_replay` (both fixtures, every stored decision, replayed or not) asserts the sim's history, last answer
(round and posture) and centroid equal Java's after each decision. The stored set suffices: every round in a
stored history has a decision, and rounds without one are rounds she ranked nothing (pilot out / shut down), which
the replay skips as Java does; no fresh collection was needed. T-330 moved to `PORTED` (acting where Java's
posture is DEFEND and `rlCurDist` ≤ 15); BattleForce 2 pins T-330's three fields too. `tests/test_princess_posture.py`:
the resolver's rule (thresholds at equality, hysteresis, window, gaps, no enemy, new game), the centroid's rounding,
the gate, and the game wiring (below).

## Results

Per field, decisions mismatching / compared, open fixture (moved | unmoved), before → after:

| Field | moved | unmoved |
|---|---|---|
| aggressionMod | 189 → 0 / 445 | 210 → 0 / 404 |
| combatPosture | 189 → 0 / 445 | 210 → 0 / 404 |
| rlCurDist (no value before) | 445 → 0 / 445 | 404 → 0 / 404 |
| utility (pending: T-213, T-331) | 301 → 202 / 445 (2,246 of 21,820 paths) | 230 → 34 / 404 (77 of 21,802 paths) |

Posture from the replayed history: 973 of 973 open decisions (521 ATTACK, 452 DEFEND) and 256 of 256 BattleForce 2
(143 / 113) equal Java's in posture, history and last answer; 849 + 221 compared decisions scored under it.

Utility exact on 613 decisions (was 318): + 186 (T-214 + T-330 + T-332), 99 (T-214 + T-330), 5 (T-330), 5
(T-330 + T-332); the cause-set counts are unchanged with T-330 judged from Java's own values. Her pick (Java's chosen
path among the sim's best keys) open 540 → 766 of 849, BattleForce 2 153 → 194 of 221 (not pinned there);
utility-exact BattleForce 2 decisions 77 → 131. The 83 open picks left: T-213 / T-331 decisions (and T-335 ties).

### Clone and reset

`test_princess_posture.py::TestGameWiring`: a reset game has a fresh resolver (at most her round-1 reading, which the
reset's run to the first RL decision makes); every resolution in a played game is once per round and replays to the
game's state; a clone made after a DEFEND round carries an equal, independent resolver, previews the same answer for
every RL move, and plays the same opponent move on the same action; on that state a fresh resolver would answer
ATTACK for every RL move while the game's answers DEFEND for some (why the clone must carry it); the reply oracle
leaves the resolver untouched.

### What T-331 needs

The hold credit's cap reads `resolvePosture` (DEFEND 0.8 / ATTACK 0.4) for the round. `score_move_parts` already
receives it as `defend` on every path (her `_order_keys`, the reply oracle, the rank-term test), and `parts` carries
`combatPosture`; no further state. Its quality needs the bravery inputs (T-213 on moved decisions).

### Behaviour changes

- **Her rank under DEFEND in contact, every board:** once the enemy closes at ≥ 0.5 hex a round (most games:
  the RL unit approaching from its start), no aggression term while she stands within 15 hexes, so she stops
  paying 2.5 per hex of distance: she holds firing positions instead of closing, until the advance stops
  (closing ≤ 0.1 a round over the window). DEFEND on 452 of 973 stored decisions.
- **Everything that reads her moves**, as for T-214 / T-332: the training opponent, the reply oracle (now
  previewing her posture per RL destination), the search oracle's rollouts (clones carry the posture),
  `opponent_epsilon`'s `rank_moves`. Incidental: seeded trajectories change from round 2 on.
- The round log's opponent move records gain `princess_defend`.

### Old-Java records (T-350)

The stored old-Java Princess sets are single decisions without game history, scored through `princess` directly:
they replay under ATTACK (the default `defend=False`), the old Java's only rule (no posture). `tests/sim_validation/pre_merge.py` gains a `posture` switch (off unless asked; `Game.princess_defends` /
`princess_defends_preview` False; `merged_posture` restores them; `test_pre_merge` covers it). Only a game-level
replay needs it: `test_passive_starts::test_data_file_reproduces_the_tool` (the passive-start file, measured before
the rank-term ports, T-400) differs on both hexes without it and reproduces with it. No stored decision set
disagrees: none replays through a game.

### Seeded sim pins moved

Not re-pinned (one re-pin at integration). Beyond the base's 36 failures (28 `test_game_hash.py` references, 8
seeded pins), red on this branch, each green with the posture patched off (both hooks False: exactly the base's
failures remain, measured):

- seed / count pins on a changed trajectory: `test_damage_timing::test_terminal_observation_reads_damage_applied[37]`,
  `[74]` (pending hits of the seeded ending); `test_game_hash::test_rl_physical_cells_play_rl_attacks[hbk_woodland_rlphys]`
  (RL attacks declared 1 < 3); `test_outcome_parity::TestSim::test_a_legged_princess_plays_on` (seed 257 no longer
  legs her); `test_terminal_reward` `late_ending[urbie-right-punch-34]` (first ending of a kind by seed),
  `TestSeededGames::test_seeded_error_control[treb-woodland]` (a new ending where the pre-fix observation still pays
  cover 0.05: the control's assumption on these seeds).
- rule assertions reached by a new trajectory, not caused by the posture (findings, one line each):
  `test_known_reply::TestPlayed::test_random_lockstep[True-stay-*]`: the test's restated RL posture lacks the sim's
  impossible get-up (target 13 stays prone; seed 43) (T-441); `test_loss_anatomy::test_end_recorded_for_the_destroyed_side`:
  the tool counts an AC/20 ammo explosion once per nested `apply_damage` call (310 recorded vs 243 hit points)
  (T-442).
- fixed: `test_observation_order::...[Trebuchet TBT-5S]` (base seeded floor, now met).
- `test_passive_starts` (above, now under the switch) and the tracking / doc tests (fixed) were red mid-way.

### Gates

- `ruff check .`: clean. `tests/test_princess_rank_terms.py`: 121 passed (was 114 with T-330 pending; + BattleForce 2
  T-330 pins, `test_posture_replay` × 2). `tests/test_princess_posture.py`: 23 passed.
- All Princess test files + `test_pre_merge.py` + `test_opponent_epsilon.py` + `test_oracle*.py` + `test_reply.py` +
  `test_pred_reply.py` + `test_known_reply.py`: 644 passed, 5 failed (3 base seeded pins, T-441 × 2);
  `test_reply_matches_live_princess` (the oracle's reply equals her live move, now with the previewed posture) passes.
- Unit suite (`-n 6`): 3,939 passed, 48 failed before the doc / passive-starts fixes (list above); base 3,920 / 36.
- `tools/validation/game_hash.py check` (not re-recorded): `game_hashes.json` 320 of 320 games differ (base 312),
  `game_hashes_long.json` 88 of 88 (base 87); compiled and `MEGAMEK_PURE_PYTHON_PATHFIND=1` give the same DIFF lines.
- Parity gate: not run (at integration). `tests/test_tracking_docs.py`, `tests/test_doc_consistency.py`: pass.

### Speed

`princess._order_keys` over the 849 compared open decisions (228,597 ranked paths), best of 3, two runs each, base /
branch: 1.905, 1.899 s / 1.975, 1.930 s (+2-4 %: one more comparison per path, `rlCurDist` only into `parts`). A game
step (24 seeded random-policy games to round 15, the games differ between trees): base 10.7-13.6 ms, branch
12.7-14.0 ms, within the run-to-run noise; the posture is resolved once per round (one centroid, one distance per
enemy, a 4-entry dict).

## Conclusion

Ported exactly: the posture is the new Java's on every stored decision of Woodland, Desert Mountain 2 and
BattleForce 2 when replayed from the game's positions, the aggression gate is exact on every kept path, and every
decision whose pending cause was T-330 (alone or with ported causes) is utility-exact. 1 v N: the centroid is
Java's (pinned on hand cases); no stored multi-unit decision.

## Next steps

- T-331 (hold credit) and T-213 (physical terms) against the same set; then her pick should agree up to T-335.
- T-440: the 1 v N allies' centre rounds half to even (Java half up), found while porting the centroid.
- T-350: old-Java sets replay without the posture until re-collected (T-208).
