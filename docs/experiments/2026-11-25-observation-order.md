# Observation order: the sim asks for the RL move after the opponent's, when the opponent moves first

> **Bottom line** — *Observation order* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim ask for the RL move when Java does, after an opponent that moves first has moved?
> **A:** Fixed: decision-time state now equals Java's on replayed dual-bot games. Frozen policies lose 4 to 14 points on four Woodland mirrors, Preta vs Hunchback gains 8; small mirror gaps remain from other causes.

Date: 2026-11-25 · Status: concluded 2026-11-25
Git: megamek-gym `9681c36` (before) → `f6983d3` (fix), megamek `98da86c89a` (traces; no Java change)
Venue: workstation (JVM ports 41000+). No training.

Backlog row: "Observation order: build the RL observation after the opponent's move when it moves
first" ([2026-11-25-outcome-parity.md](2026-11-25-outcome-parity.md), section 3 (b)). User decision
2026-11-25: fix it.

## Hypothesis

`Game.step()` ended a round by rolling the next initiative and returning the observation; when the
opponents had lost that roll, the next `step()` moved them first and applied the RL action after.
In those rounds the agent chose from an observation and a legal-move list built before the
opponent's move. Java asks the RL bot on its own turn (`RLBotClient.calculateMoveTurn`), after the
opponent has moved. Moving the opponent's move in front of the observation makes the sim's
decision-time state Java's, makes the "enemy hex is final" branch of `reach.py` / `reply.py` /
`pred_reply.py` true, and changes nothing else about a round (same dice order, same reward per
step).

## Prediction and decision rule (written before the change)

1. **Java pin.** A dual-bot Java game replayed move for move through `Game.step()`: at every RL
   decision the sim's observation carries Java's enemy hex / facing / prone / hexes moved / MP
   used, Java's `rl_moves_first` and Java's legal-move set. Predicted: exact after the change; on
   `9681c36` the enemy hex differs in the rounds the RL unit moves second.
2. **Mirror symmetry** (`outcome_parity.py run --backends sim --arms dual`, 2,000 games per unit,
   Java records `runs/outcome_parity/reading-clean/`). Predicted: without any tool switch the
   records equal those of `9681c36 --sim-order java` seed for seed (the tool patch re-decided with
   the same policy state), so all six mirrors are within 2 standard errors of WIN = LOSS and the
   Locust's −4.1 is gone. **Confirmed** if every mirror has |z| ≤ 2 natively; the seed-for-seed
   equality is reported, and any game that differs is explained.
3. **Sizing** (not a decision): frozen Woodland mirror checkpoints, 400 greedy games, seed 1,
   `9681c36` against the fix. The policies were trained on the old timing; the scripted policy
   moved −5 to +1 points under the tool switch. Predicted: within ±5 points per checkpoint, sign
   not predicted; reach / predicted-reply checkpoints may lose more because half their "enemy hex
   is final" rounds change meaning.

## Result

Commit `f6983d3`. Mirror reading and sizing from clean worktrees at `9681c36` and `f6983d3`.

### 1. What Java does (established first)

- The bridge asks on the unit's own movement turn (`RLBotClient.calculateMoveTurn` →
  `continueMovementFor`): legal moves are enumerated and the observation built then.
- As second mover the observation shows the enemy **after** its move: hex, facing, prone, and
  `mp_used` / `delta_distance` of that move (both are 0 for a unit that has not moved yet). Heat is
  unchanged by moving (it is applied in the heat phase). Per-move `has_los` / `java_dist_to_enemy`
  / weapon arcs are worked out against that hex.
- What tells the agent the enemy has moved: `rl_moves_first` (`game.getTurnIndex() == 0`), and the
  enemy's `mp_used` / `delta_distance`. The flattened observation already carries `rl_moves_first`
  as its global feature, so **no new feature is needed**; the per-unit movement fields are in the
  raw observation of both backends and in neither flattened vector.
- `prev_round_enemy_*` stays the enemy's post-movement state of the round before.
- Several opponents: `TurnOrdered.generateTurnOrder` gives the loser all its turns first when one
  side has one unit, so with the RL unit winning initiative every opponent has moved when it is
  asked (pinned on a 1 v 2 game against the real Princess).
- One Java behaviour the sim does not have: after a failed stand-up Java gives the unit a second
  movement turn in the same round; that observation has `rl_moves_first` false although no
  opponent has moved (seen in a 1 v 2 exploration game). Not ported (BACKLOG).

### 2. The change

`Game._open_round()` (called by `reset()` and at the end of `step()`): when the opponents lost
initiative they move, then the observation and legal moves are built; `step()` moves the RL unit
only. Dice are consumed in the same order as before (initiative, opponents' move, ...).

Followed through:

| consumer | what changed |
|---|---|
| legal moves, per-move LOS / cover | enumerated after the enemy's move; the "destination the enemy has since entered → stand still" replacement can no longer trigger in a normal round |
| unit dict | `mp_used`, `delta_distance` added (Java's fields; not in the flattened observation) |
| reach / reply / predicted-reply blocks | code unchanged: their moves-second branch ("the enemy's hex is final") is now true. The reply planes' expected damage in those rounds now reads the enemy's real movement state (it was the cleared pre-move state: target modifier 0) |
| rewards | computed on end-of-round states: the observation of a moves-second round carries `round_end` (units, `has_los_current` before the opponents' move) and `MegaMekSimEnv._reward_view` substitutes it. Every component is paid for the round the action was taken in, as before (`test_env_rewards_are_the_reward_function_on_round_end_states`, `test_step_reward_does_not_depend_on_who_moves_first_next_round`) |
| terminal | an opening move that ends the game (a fall) returns the terminal observation from the step that closed the previous round, with the outcome reward on that step; `reset()` can in principle return a terminal observation (not reachable with pristine units) |
| `info["aux_target"]` / `pred_reply_hit` | read from the round log: after `step()` the enemy may have moved again |
| round log | one entry per round as before; a game ended by an opening move has a last entry with `rl_movement: None`; the entry of the round just played is `[-1]` or `[-2]` |
| `Game.clone`, oracle rollouts, `encode_game` | clone carries the pending move records; a clone taken at an observation replays the live game (`TestClone`) |
| tools | `Game.deploy_hexes` for `engage_value.py` / `mirror_draw_diagnosis.py` (they read the units after `reset()`); `outcome_parity.py --sim-order` retired, its round lookup made robust; viewer unchanged (it works from the round log) |
| 1 v N | all opponents move before the observation (`test_two_opponents_have_both_moved`) |

### 3. Java pin

`tests/test_val_decision_state.py` (+ `tests/sim_validation/decision_state.py`): four Java
dual-bot games (walk, run, Jenner jump, Desert Mountain run) replayed move for move through
`Game.reset` / `step`, each unit in turn as the sim's RL unit: at every decision the round,
`rl_moves_first`, both units' hex / facing / prone / heat / MP / `mp_used`, the previous round's
post-movement enemy state and the legal-move set equal Java's (exploration traces: 28 decisions per
game, 14 as second mover, 13 with the enemy off its old hex, 3,300–8,000 legal moves per role, all
equal). On `9681c36` the same replay fails at the first moves-second round (enemy hex, a legal move
on the enemy's new hex, per-move LOS). Two more tests pin the Java fact against the real Princess,
one and two opponents. Prediction 1: **confirmed**.

Two things the validator found and does not assert against Java (both older than this change,
BACKLOG rows):

- **Hexes moved.** Java's `delta_distance` is the path length (`MoveStep.distance`), the sim's
  `Unit.moved_hexes` the displacement. 4 of 56 patrol moves differ. In the sim's own games the
  path of Princess's chosen move is longer than the displacement in 14 of 250 Trebuchet moves (6
  with a different target movement modifier) and **140 of 317 Locust moves (79 with a different
  modifier)**: the sim under-counts the modifier of a unit that does not move in a straight line.
  The validator accepts a difference only when it is exactly this.
- **One LOS pair.** Woodland (8,7) → (14,7): Java's per-move `has_los` true, the sim's table false
  (a line between hexes, heavy woods on one side).

### 4. Mirror symmetry (`--arms dual`, 2,000 games per unit, WIN / LOSS / DRAW of the RL role, z of WIN − LOSS)

| unit | Java (400) | sim `9681c36` | sim `9681c36`, `--sim-order java` | sim `f6983d3` | enemy moved after the observation, % of moves-second rounds, before → after |
|---|---|---|---|---|---|
| Hunchback | 44.5 / 38.8 / 16.8 (+1.3) | 43.0 / 45.1 / 11.9 (−1.0) | 42.0 / 41.1 / 16.8 (+0.4) | 42.0 / 41.1 / 16.8 (+0.4) | 81.0 → 0.0 |
| Jenner | 46.5 / 47.8 / 5.8 (−0.3) | 45.1 / 50.2 / 4.7 (−2.3) | 48.5 / 46.9 / 4.5 (+0.8) | 48.5 / 46.9 / 4.5 (+0.8) | 73.1 → 0.0 |
| Locust | 36.0 / 38.8 / 25.2 (−0.6) | 36.9 / 42.0 / 21.1 (−2.5) | 36.8 / 43.1 / 20.1 (−3.2) | 36.8 / 43.1 / 20.1 (−3.2) | 67.8 → 0.0 |
| Preta | 45.0 / 49.8 / 5.2 (−1.0) | 48.0 / 46.9 / 5.2 (+0.5) | 51.1 / 44.2 / 4.6 (+3.2) | 51.1 / 44.2 / 4.6 (+3.2) | 76.8 → 0.0 |
| Trebuchet | 46.5 / 45.0 / 8.5 (+0.3) | 47.6 / 46.1 / 6.3 (+0.7) | 48.5 / 44.0 / 7.5 (+2.1) | 48.5 / 44.0 / 7.5 (+2.1) | 78.4 → 0.0 |
| UrbanMech | 25.2 / 31.5 / 43.2 (−1.7) | 30.7 / 29.8 / 39.5 (+0.5) | 29.9 / 28.9 / 41.2 (+0.6) | 29.9 / 28.9 / 41.2 (+0.6) | 79.9 → 0.0 |

- **Seed for seed: confirmed.** All 12,000 native games have the outcome, length and ending class
  of the tool-patched game of the same seed. (Per-round panel values of the opponent side differ:
  the tool snapshots the units at the observation, which is now after the opponent's move, as in
  its Java lane.)
- **The rule "every mirror within 2 standard errors": rejected** — Locust −3.2, Preta +3.2,
  Trebuchet +2.1. The prediction rested on the `2d11cf6` reading, where the patched column was
  within 1.7 everywhere; the weapon-damage merge and the critical-transfer rule since then moved
  it (the patched column at `9681c36` shows the same three values), so what is left is not the
  observation order. Not investigated here (wind-down). The board and the start hexes are not
  symmetric, so WIN = LOSS is not implied; the deciding arm is the same reading with the start
  hexes swapped (BACKLOG).
- Draws are within 1.7 points of Java's in four units after the fix; the Locust is 5 below.

### 5. Sizing on frozen checkpoints (not a re-measurement)

`eval.py --deterministic --seed 1`, 400 games, standard error ≈ 2.3 (2.0 at 80 %). The policies
were trained on the old timing.

| checkpoint | `9681c36` W / L / D | `f6983d3` W / L / D | win % change |
|---|---|---|---|
| `cnn-mir-hbk-woodland-reach` | 69.2 (277 / 107 / 16) | 65.0 (260 / 124 / 16) | −4.2 |
| `cnn-mir-jenner-woodland-reach` | 56.2 (225 / 160 / 15) | 43.8 (175 / 213 / 12) | −12.5 |
| `cnn-mir-locust-woodland-reach` | 79.0 (316 / 79 / 5) | 72.8 (291 / 101 / 8) | −6.2 |
| `cnn-mir-treb-woodland-reach` | 78.8 (315 / 76 / 9) | 65.2 (261 / 109 / 30) | −13.5 |
| `cnn-preta-hb-reach-dhs` (9501) | 71.0 (284 / 58 / 58) | 79.2 (317 / 37 / 46) | +8.2 |
| `cnn-preta-hb-pred` (9501) | 80.5 (322 / 35 / 43) | 88.5 (354 / 17 / 29) | +8.0 |
| `cnn-preta-hb-reply` (9501) | 89.0 (356 / 18 / 26) | 91.0 (364 / 12 / 24) | +2.0 |

Prediction 3 (within ±5) was **wrong**: the four mirror policies lose 4–14 points, the Preta vs
Hunchback reach / predicted-reply policies gain 8 (the oracle policy 2). One seed and 400 games per cell, so single cells are ±3; the pattern is
not noise. Reading, not verified: the mirror policies' moves-second habits were fitted to an enemy
shown on its old hex (the observed range was systematically off in those rounds); the Preta, which
wins by range, profits from choosing its hex against where the Hunchback actually is. Every
BASELINES cell is stale by this much in an unknown direction until the retrain.

### What else moved (incidental, all listed)

- Every seeded game is a different game for any policy that reads the observation (the dice
  order is the same; the decisions differ). A fixed action-index script also plays differently
  (the legal-move list of a moves-second round is another list).
- Oracle / BC records made before `f6983d3` no longer replay (`bc.py`'s verifier reports the
  mismatch); the legal-move indices belong to the old lists.
- `Game.reset()` moves the opponent when it lost the first roll: `game.opp_unit.x / y` after
  `reset()` is not the deployment hex in those games (`Game.deploy_hexes` is). A tool that patches
  the opponent mover must do so before `reset()`.
- `Game.step()` returns after the next round's opponent move: same work per round, moved from the
  start of one step to the end of the one before (step time unchanged on average; `reset()` is
  slower by one opponent move in half the games). One extra unit snapshot per moves-second round.
- Raw observation: new key `round_end` (moves-second rounds), unit keys `mp_used` /
  `delta_distance`. `info` keys unchanged; `aux_target` semantics unchanged, source changed.
- `env._curr_obs` / `_prev_obs` are the reward views (they were the raw observations);
  `_last_raw_obs` is the raw one.
- `outcome_parity.py`: `--sim-order` removed, sim records are named `...__sim__leg-on.jsonl`
  (older `order-…` files still load as their own variants); the sim panel is snapshotted after the
  opponent's move in moves-second rounds, as the Java lane's.
- `engage_value.py`'s standoff detector compares the enemy hex between decisions, which now are
  taken after its move in moves-second rounds (a parked opponent reads the same).
- Tests adjusted to the new trajectories: `test_reply` clean seed range (120–125; the two pinned
  misses are unchanged), `test_aux_head`, `test_engage_value`, `test_outcome_parity`.
- `tools/analysis/princess_start_hexes.py` (another agent's, `4fdd00a`) was written against the
  old order; not touched.

## Conclusion

The sim now hands out Java's decision-time state (pinned exactly on replayed Java games), with
rewards, terminal handling, logs, clones and the reach / reply blocks consistent with it, and no
new observation feature. The observation order was not the remaining mirror asymmetry at this
commit; it is, however, worth 4–14 win points to the existing policies in either direction, so the
scoreboard needs the retrain it was already waiting for.

## Next steps

BACKLOG rows (proposed 2026-11-25), ranked:

1. **Hexes moved = path length** (target movement modifier; Locust: a quarter of Princess's moves).
2. **Mirror reading with the start hexes swapped** (is Locust −3.2 / Preta +3.2 the board or the role?).
3. **Retrain / re-baseline on the corrected sim** (already pending; this adds 4–14 points of staleness).
4. **LOS pair Woodland (8,7)–(14,7)**.
5. **Java's second movement turn after a failed stand-up** (`rl_moves_first` false with no opponent moved).

## Open decisions

- **Enemy movement this round as an observation feature.** Java's observation (and now the sim's
  raw one) carries the enemy's `delta_distance` / `mp_used`; the flattened observation does not use
  them in either backend. A moved enemy's target modifier is a rules fact valid against any
  opponent. Recommendation: do not add it now (the retrain should change one thing), consider it
  as a unit feature after the hexes-moved rule is fixed.
- **Reward timing** was kept exactly as it was (end-of-round states) rather than Java-env style
  (raw observation, enemy possibly already moved). Recommendation: keep.
