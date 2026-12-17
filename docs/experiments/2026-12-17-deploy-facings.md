# Deployment facings and order as Java's harness deploys (T-880)

> **Bottom line** — *Deployment as Java: initiative roll, centre and enemy facings (T-880)* · kind `sim-port` · verdict `ported`
> **Q:** The sim turned each unit to the other at the start; Java's harness does not. What does Java do, and does following it move games?
> **A:** Ported: a deployment initiative roll, RL unit to the board centre, Princess to it if it deployed first, else centre; exact on all 1,424 stored Java starts. 57 % of env starts change; Hunchback Downtown LOSS 65.8 -> 55.1, Java 52-53.

Date: 2026-12-17 · Status: concluded
Git: megamek-gym branch `t880-deploy-facings` (from master `ea38cbc`, T-012 merged), megamek `6463b6e96d` (read only, no JVM)

## Java's rule (source)

- **Order.** The harness game has a deployment phase of its own before round 1. `TWPhaseEndManager`
  (`SET_ARTILLERY_AUTO_HIT_HEXES` -> `INITIATIVE`, `INITIATIVE_REPORT` -> `DEPLOYMENT` when
  `shouldDeployThisRound`, `DEPLOYMENT` -> `INITIATIVE` again while the round count is below 1): the teams roll
  initiative for the deployment phase (`TWGameManager.rollInitiative`: 2d6 per team, `TurnOrdered` rerolls the
  tied teams), then again for round 1. The deployment turns follow that roll
  (`TWPhasePreparationManager` -> `determineTurnOrder(DEPLOYMENT)`, `TurnOrdered.generateTurnOrder`: sorted by
  initiative, lowest first; 1 vs N: the loser takes all its turns, then the winner, as in movement). So the
  deployment draws dice, and who deploys first is a coin flip of its own, independent of round 1's.
- **RL unit** (`RLBotClient.calculateDeployment`, harness default `rlDeployment` false -> `fallbackDeploy`): the
  first valid hex of its zone (a one-hex zone with fixed coordinates), facing
  `deployCoords.direction(new Coords(board.getWidth() / 2, board.getHeight() / 2))`: the board centre, integer
  division (16x17: (8,8); 32x17: (16,8)).
- **Princess** (`Princess.calculateDeployment` -> `getDeploymentFacing`; `followsUnitOrders()` is false for
  Princess, so no ordered facing): the first enemy in `getEnemyEntities()` that is deployed, on board and on the
  same board -> `direction` to it; none -> the centre as above. In the harness the only enemy is the RL unit, so
  Princess faces the RL unit when it deployed before her, else the centre.
- **Dual-bot mode** (`opponentType rl`): the opponent is a second `RLBotClient`, `fallbackDeploy`: the centre.
- **Direction.** `Coords.direction` = `(int) Math.round(radian / (pi / 3)) % 6`, `radian` on `Math.atan`
  (fdlibm): half up (a unit on the centre hex faces 5), and fdlibm's arctangent one ulp below the platform's at
  tan(pi/6) - 1 ulp. The sim uses its existing port, `princess_longrange.java_direction` (`firing.java_atan`).
- **Swapped start sides, east-west deployment, fixed coordinates**: only the hexes change; the rule is the same
  geometry. **Several opponents**: all face the RL unit or all the centre (order above).
- **Agent deployment** (`rlDeployment` true: the agent picks hex and facing) is not used by any config and not in
  the sim (sim-status "Agent deployment choice").

## The records (measured)

`tools/validation/deploy_facing_fixture.py` reads every stored Java game carrying the bridge's `deployment_state`
(both units' hex and facing when the first movement phase opens): 1,424 games, 148 distinct starts, committed as
`tests/data/java_deploy_facings.json`.

| Record set | Harness path | Games | Pins |
|---|---|---|---|
| `runs/java_corpus/6463b6e96d/raw/{ac10,skid,topup,water}` | dual-bot (`opponentType rl`), fixed coordinates, five boards incl. the 32x17 Grasslands | 864 | RL and opponent: centre |
| `runs/java_corpus/4df46c5cb8/raw/{ac10,skid,topup}` | dual-bot, the older fork | 460 | the same |
| `runs/outcome_parity/checkpoint-parity-1217-treb-desert/java_games` | single-bot against Princess (T-083 pilot), Desert Mountain 2 | 100 | RL: centre; Princess: RL unit or centre |

- Dual-bot: both units face the centre in **1,324 / 1,324** games (the sim's old rule: RL 862, opponent 611).
- Princess: the RL unit faces the centre in **100 / 100** (old rule 72). Princess's facing is the direction to the
  RL unit or to the centre in 100 / 100; in 68 the two coincide, of the 32 where they differ she faced the RL unit
  in 16 and the centre in 16, with no tie to round 1's initiative (faced RL: RL moved first 5 / 16; faced centre:
  7 / 16), as an independent roll predicts. The order itself is not in the records: the deployment phase's
  initiative is overwritten in the roll log by round 1's (round 1's record has `seq` 2 in a fresh JVM: one record
  before it).
- Not usable: the outcome-parity Java records (`*_java.jsonl`) keep per-round traces without facings;
  `tests/data/building_*_states` place units by injection; the corpus `games/{inside,probe}` sets have no
  `deployment_state`. The 1 vs 2 validation trace (`one_v_two_trace`) is collected live: a validation test now
  checks it (`TestInitialFacing.test_initial_facing_one_v_two`, not run here: no JVM).

## The change

- `deploy.deployment_facings(width, height, rl_hex, opp_hexes, rl_deploys_first, princess_opponents)`: the rule.
- `Game.reset`: `_roll_deployment_initiative()` first (2d6 RL side, 2d6 opponent, both rerolled on a tie, the lower
  deploys first; `deploy_initiative`, `rl_deploys_first`), then the facings, then the round-1 initiative as before.
  A scripted opponent (`opponent_move_source = "legal"`: the tools' dual-bot arm) faces the centre.
- The game viewer drew round 1's start from the old rule: now `Game.deploy_facings`.
- Tools and tests that rebuild a game from Java's observation set the facings from it (`policy_inputs`,
  `decision_state` replays Java's own observation and compares, `checkpoint_parity` records the sim's
  `deploy_facings`): unchanged. `validate_initial_facing` (validation) now deploys on Java's hexes for both orders.

Tests first (`tests/test_deploy_facings.py`, committed before the change, failing at import): every fixture row,
both modes; `Game.reset` on every BattleForce 2 / pilot start with the order forced; 1 vs 2; the rounding cases; the
dice order (deployment initiative, then round 1's, from one stream).

## What moves

**Which starts change.** Over the game-hash cells (env starts, `randomize_start`, every unit and board): 181 of 320
games start with another facing (RL unit 155, an opponent 39), 52 of 88 long games. Where the RL unit's hex lies on
the line to the enemy through the centre nothing changes (the gate's Woodland and park cells: 0 of 6,400 games).

**Isolation.** The deployment roll draws dice, so every seeded game moves. To show that nothing but the start moved,
`game_hash.py check` was run with the roll on a copy of the game's dice (main stream untouched; scratch harness, not
committed): the games that differ from the master references are exactly the games whose start facings changed
(181 / 320 and 52 / 88), the other 139 + 36 identical. The same run of the gate (25,000 games): 19,418 identical, all
in cells whose facings did not change or games that end the same way.

**Outcomes per pairing** (parity gate, 61 cells, 25,000 seeded games; paired, the roll on the side stream, against
master `ea38cbc`): 2,427 outcomes change, net WIN +2, LOSS -29, DRAW +27 of 25,000. Largest net shifts (of 600):
Hunchback Downtown LOSS -38 Princess arm / -37 dual (rl13-0: the RL unit faced 3, now 4), Trebuchet BattleForce 2
dual WIN -18 LOSS +16, Jenner BattleForce 2 WIN -14 / -11, Hunchback BattleForce 2 Princess WIN -11, Preta
BattleForce 2 Princess WIN +13; every Woodland and park cell 0. Against the stored Java games 26 of the moved
quantities come closer, 36 go farther: dual Jenner BattleForce 2 WIN gap 10.0 -> 7.7, dual Trebuchet BattleForce 2
4.7 -> 1.7; Princess Hunchback Downtown LOSS 6.0 -> 12.3 (rl13-0 64.0 -> 51.3 against Java 62.0, n 300 / 150).
With the branch's own dice the same pair reads 59.0: at 300 sim games a cell moves 4-8 points between two dice
streams of one rule, so the gate cannot size a per-cell shift; the larger sample below does for one cell. No systematic direction: Princess arm mean
|gap| WIN 2.9 -> 3.4, LOSS 4.4 -> 4.5; dual WIN 3.7 -> 3.3, DRAW 2.4 -> 1.8 (branch run against master).

**Hunchback Downtown at 5,000 games** (independent review; Princess arm, rl13-0 / opp5-15; SE about 0.7). The shift is
the rule's, not the dice's: the facing moves LOSS by about 11 points, the dice stream alone by 1. It moves the sim to
the current Java; the 6.0 -> 12.3 widening above is against the old Java reference (T-581).

| | Games | WIN | LOSS | DRAW |
|---|---|---|---|---|
| master `ea38cbc` | 5,000 | 23.5 | 65.8 | 10.7 |
| this branch | 5,000 | 27.0 | 55.1 | 17.9 |
| this rule, deployment roll on a side stream | 5,000 | 27.0 | 54.1 | 18.9 |
| Java `6463b6e96d` | 200 | 28.0 | 53.0 | 19.0 |
| Java `6463b6e96d`, auto-wake off | 200 | 31.0 | 52.0 | 17.0 |

**Deployment order in the JVM logs** (review; 25,002 games of the two `javaref-6463b6e96d` sets): two initiative rolls
before round 1's movement in every game, later games of a JVM included; who deploys first is a fair coin, independent
of round 1's order; the RL unit faces the centre in all of them. That the *loser* deploys first rests on the source
(T-884).

**Parity gate** (`outcome_parity.py gate --workers 3`, no `--record`, branch `352e14c`): 14 groups against master's
12. BRANCH (6): Princess Downtown Locust / Preta / Trebuchet / UrbanMech, Woodland Trebuchet / UrbanMech; MOVED (8):
dual Locust / Trebuchet BattleForce 2, Princess Hunchback / Locust / Trebuchet / UrbanMech BattleForce 2, Princess
Hunchback Downtown, Jenner Woodland park6-5. Cause of every group: the reference change (T-581) as on master, plus
this branch's new dice in every game and new start facings in the cells listed above. The Woodland groups are
evidence of the dice alone: their facings do not change (0 games moved on the side stream), yet Preta Woodland
leaves BRANCH and Trebuchet Woodland enters it, and park3-13 / dual Jenner BattleForce 2 leave MOVED. The accepted
table is not re-recorded here (after review, on the integrated tree).

**Behaviour diff** (`behaviour_diff.py --base ea38cbc --expect origin=play`, compiled on both sides): 1,083 states;
`moves`, `obs`, `reward`, `princess`, `fire`, `physical`, `psr` unchanged (0); `step` 1,083 changed, aspect
`log:initiative` only (the round-1 initiative rolls, one pair of 2d6 later in the stream). The 918 posed states are
UNEXPECTED against `origin=play`: the cause is the same dice, not a rule.

**Other readers of the start state.**
- Observation, reward, masks: no code change; they read the units as deployed. Facing-dependent features (arcs,
  cover, reply planes) start from Java's facing.
- Passive-opponent start hexes: the `excluded` lists rest on Java's games (Java's own facings), unchanged. The
  `measured` column is the old sim's (`test_passive_starts` reproduces it under the old deployment, exact); re-measure
  at the next zone revision (T-882).
- Seeded tests re-pinned as new trajectories (new seeds reaching the same situation, or the new exact values):
  `test_damage_timing`, `test_eval_seeding` (STREAM_PIN), `test_obs_los_rule`, `test_outcome_parity`,
  `test_policy_inputs`, `test_pred_reply`, `test_princess_herding`, `test_reply`, `test_rl_physical`,
  `test_run_damage_roll`, `test_self_consistency` (pinned counts; the table in the T-098 entry is from before),
  `test_terminal_reward`, `test_passive_starts`; tests that used the deployment facing as setup set it themselves
  (`test_aimed_shots`, `test_armor_overshoot`, `test_hull_breach`, `test_run_damage_roll`). References re-recorded:
  `game_hashes*.json` (compiled and pure-Python identical), `reply_digests.json`.
- Newly reached: a hand actuator destroyed outside a blown-off arm in `test_princess_scorer_inputs`' games; Java's
  observation has no hand field, so the replay rebuilds it working (T-883, accepted there); and a Princess killed in
  her own move while the RL unit still decides (T-012), where `predict_replies` returns no reply (`test_reply`'s
  helper skips that decision).
- Eval seeding: under the coupled `reset(seed=k)` scheme the deployment roll reads the first dice of the stream that
  also places the start hex (T-237); `episode-streams` (eval's default) decouples them.

## Next steps

- T-884: a JVM test that tells the deployment orders apart. T-885: coverage the re-pinned seeds lost.
- T-882: re-measure `passive_opponent_starts.json`'s sim column at the next zone revision.
- T-883: hand actuator in Java's observation and the replay.
- T-083: the checkpoint measurement now starts every Java game as its sim game (the hexes were already the sim's).

