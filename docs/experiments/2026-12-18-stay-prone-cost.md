# What does the missing "stay prone" choice cost? (T-146)

> **Bottom line** — *Stay-prone cost (T-146)* · kind `diagnostic` · verdict `measured`
> **Q:** How often is a prone RL unit denied the stay on the current sim, and what would choosing it be worth?
> **A:** Denied at 98.7 % of prone decisions with a choice (18 % of games, 2 % of decisions); frozen-policy value of the stay +0.02 pp a game [-0.04, +0.09]: rule branch 2, small, a lower bound. Design is the user's.

Date: 2026-12-18 · Status: concluded 2026-12-18 (workstation, sim only, no training)
Git: megamek-gym `530e13d7` (worktree on branch `t146-stay-prone`); megamek unchanged (read only).

## Question

The action is (destination hex, facing). A prone unit's legal list holds the stay (the empty path, mp 0) and
its get-ups, and the (hex, facing) lookup lets a walk-speed get-up that ends on the stay's own (hex, facing)
replace the stay's entry, so the stay is often unselectable (earlier count, carried over from
[2026-12-06](2026-12-06-obs-los-gap-and-cap80-column.md): 50 / 69, 64 / 89, 22 / 55 prone decisions). User,
2026-12-18: measure first; the action design comes back to the user with the numbers.

## Method

`tools/analysis/stay_prone_cost.py run` on six current checkpoints (all trained on the new Princess, after
`66c6f3b`; each played with its own stored config, greedy, env seeds 1-1000):

| Cell | Checkpoint |
|---|---|
| Hunchback Woodland | `cnn-mir-hbk-woodland-ctl-kzero-us1217__9401` (1M, D-010 control) |
| Jenner Woodland | `cnn-mir-jenner-woodland-ctl-kzero-us1217__9401` (1M, D-010 control) |
| Trebuchet Desert Mountain 2 | `cnn-mir-treb-desert-ctl-kzero-us1217__9401` (1M, D-010 control) |
| Hunchback Desert Mountain 2 | `cnn-mir-hbk-desert-ctl-kzero-hs3m__9405` (3M, D-030 control) |
| UrbanMech Desert Mountain 2 | `cnn-mir-urbie-desert-ctl-kzero-hs3m__9405` (3M, D-030 control) |
| Locust Desert Mountain 2 | `cnn-mir-locust-desert-ctl-kzero-hs3m__9405` (3M, D-030 control) |

**Frequency.** At every RL decision with its unit prone: is the stay in the list, is it selectable under the
lookup, what did the policy choose (stay / get up in its hex / move away), and after the step: still prone, and
the number of get-up rolls made (the sim's retries, T-004). Decisions where the stay is the only legal move
(an unconscious pilot, a unit that cannot stand) are counted apart: no choice exists there.

**Value.** At every *denied* decision, clone the game and score by rollouts (64 per candidate and batch; the
policy greedy after the first move, Princess opposing, dice seeds shared by the candidates): the policy's move,
the stay, and the move holding the stay's key (the in-place get-up at the stay's facing) when that is not the
policy's move. Batch 1 says whether the stay beats the policy's move on win fraction; where it does, a fresh
batch 2 re-scores the two. **Rule gain** per denied decision = batch-2 difference where batch 1 preferred the
stay, else 0 (not biased upward by the selection). Per game = the sum over its denied decisions; 95 % bootstrap
interval over games. `Δ1` (batch 1, stay minus policy move, every denied decision) estimates "always stay".

**Limits.** The rollout policy never trained with the option and never saw itself stay down: the value is a
frozen-policy indication, a lower bound of what a policy trained with the stay could make of it, not a verdict
against the action (user rule). A per-game sum of per-decision gains is a first-order estimate (decisions in the
same game are not independent). Win fraction is the scoreboard's metric; W - L is reported beside it.

## Decision rule (committed before any number)

Measured quantity: rule gain in win-rate points per game, pooled over the six cells and per cell.

1. **Worth having before the batch retrain** (evidence that the option would ride the retrain usefully): pooled
   gain ≥ +0.5 pp per game with the interval's lower bound > 0, or any cell ≥ +1.0 pp with its lower bound > 0.
2. **Small on a frozen policy**: pooled interval contains 0 and its upper bound < +0.5 pp. The option is then
   not urgent by this measure; as a lower bound it does not argue against building it (after the retrain, or
   with the next action-space change).
3. **Between**: anything else; reported as such.

Design indications (reported, not a recommendation):
- *Keep the stay's entry in place of the colliding get-up* removes the in-place get-up at the stay's facing:
  its cost is read from how often the policy picks that key at prone decisions and the batch-1 value of the
  stay against it.
- *Posture dimension / separate stay action*: whether the stay-better decisions are ones where the policy gets
  up in place or ones where it walks away (a stay competes with every move, not only with its own key).

## Runs

Measured 2026-12-18 10:37-12:01 on the worktree at `2e121838` (sim = master `530e13d7`), one workstation job of
6 workers (`ws.py run --mem 8G`), 1000 games a cell, 64 rollouts per candidate and batch, rollout seed 146.
The first launch stopped at the third cell (the worktree had no `../megamek`, so the Desert Mountain 2 board did
not load); the two finished Woodland cells were kept and the other four rerun from the same command. Raw records:
`runs/analysis_records/t146/` (one JSONL per cell, `report.txt`, `report.json`).

## Results

All numbers measured here unless marked. "With a choice" leaves out decisions where the stay is the unit's only
legal move (an unconscious pilot, or a unit that cannot stand): 1,615 of the 3,256 prone decisions.

| Cell | win % | games prone | prone dec. (% of all) | with a choice | stay denied | policy picks the stay's key | get-ups still prone after | mean Δ1 win (W-L) | rule gain pp / game [95 %] |
|---|---|---|---|---|---|---|---|---|---|
| Hunchback Woodland | 81.2 | 305 | 620 (6.1) | 444 | 433 (98 %) | 66 | 122 / 442 | -3.8 (-7.9) | -0.06 [-0.27, +0.18] |
| Jenner Woodland | 85.4 | 160 | 356 (3.0) | 190 | 189 (99 %) | 32 | 71 / 190 | -7.1 (-14.6) | -0.01 [-0.11, +0.09] |
| Trebuchet Desert | 84.1 | 128 | 678 (7.1) | 142 | 142 (100 %) | 27 | 40 / 142 | -3.7 (-7.4) | +0.07 [-0.09, +0.23] |
| Hunchback Desert | 69.3 | 323 | 794 (6.7) | 434 | 431 (99 %) | 86 | 106 / 433 | -4.8 (-9.3) | +0.04 [-0.13, +0.22] |
| UrbanMech Desert | 49.9 | 71 | 298 (1.2) | 139 | 132 (95 %) | 14 | 103 / 138 | -0.8 (-1.5) | +0.03 [-0.06, +0.15] |
| Locust Desert | 78.4 | 193 | 510 (2.4) | 292 | 292 (100 %) | 15 | 182 / 292 | -2.5 (-5.2) | +0.08 [-0.07, +0.25] |
| **Pooled** | | 1,180 / 6,000 | 3,256 / 89,304 (3.6) | 1,641 | 1,619 (98.7 %) | 240 | 624 / 1,637 | | **+0.02 [-0.04, +0.09]** |

- **Frequency.** The RL unit is prone at some decision in 20 % of games (1,180 / 6,000); a stay is denied in
  18 % of games (1,103), on 1.8 % of all decisions. Where the unit has a choice the stay is denied 98.7 % of the
  time: it survives only on 22 decisions, all at walk 1 / run 2 MP, where the in-place get-up is a run. (The 2026-12-06
  counts, 50 / 69, 64 / 89, 22 / 55, carried over, were on older checkpoints and counted the stay-only decisions
  with the rest; both readings agree that the stay is unselectable whenever a choice exists.) On those 22
  selectable decisions the policy stayed 4 times.
- **What the policy does instead.** Of the 1,619 denied decisions it gets up in place on 1,195 and gets up and
  walks away on 424; on 240 (15 %) it picks exactly the stay's (hex, facing), i.e. "get up facing as I lie".
  1,637 get-up moves made 2,053 get-up rolls (the sim's automatic retries, T-004) and left the unit still
  prone after 624 (38 %; UrbanMech 75 %, Locust 62 %).
- **Value.** Always staying is worse for this frozen policy in every cell (mean Δ1 -0.8 to -7.1 win points a
  decision). Batch 1 prefers the stay on 20-38 % of denied decisions, but on fresh rollouts those preferences
  hold up only on average about zero: rule gain -0.1 to +0.5 pp a decision, +0.02 pp a game pooled
  [-0.04, +0.09]; no cell's interval excludes 0, and every cell's upper bound is under +0.3 pp a game. W - L
  tells the same story. The gains that exist sit more where the policy walked away than where it got up in
  place, except on the Locust (gain sums in `report.txt`).
- **Stay against the move holding its key** (batch 1, every decision where that get-up was not the policy's
  move): the in-place get-up at the stay's facing is slightly better than the stay in every cell (-0.5 to -6.3
  pp). So the action option 1 would remove is, on a frozen policy, worth a little more than the stay it would add.

## Conclusion

Decision rule **branch 2 (small on a frozen policy)**: pooled rule gain +0.02 pp a game, interval [-0.04, +0.09],
upper bound under +0.5; no cell reaches +1.0 with a positive lower bound. The frequency half is clear: a prone unit
with a choice is practically never allowed to stay down (98.7 %), in about one game in five. The value half is
an indication, not a verdict: a policy that was trained without ever staying, rolled out greedily after one
forced stay, gets nothing measurable from it, which bounds from below what a policy trained with the option
could make of it (it would also learn to stay several rounds, to stay when facing a get-up roll it will likely
fail, and to use the +1 to-hit beyond one hex that a prone target gets). By this measure the action-space change
is not urgent enough to hold the batch retrain for; it does not argue against building it. Which design (and
when) is the user's choice; the evidence does not single one out, except that option 1 trades the stay for an
action (get up without turning) the frozen policy picks on 15 % of these decisions and values slightly more.

## What Java and the sim offer at the same decision (read from code)

- **Java's RL list** (`../megamek/megamek/src/megamek/client/bot/rl/RLBotClient.java`): `enumerateLegalMoves`
  always adds the empty path first (:1677-1678, "for prone units this means stay prone"); every other path of a
  prone unit is searched from a base path that begins with GET_UP (`computePaths`, :1861-1865; the jump base
  GET_UP + START_JUMP, :1733-1734). So Java's *list* holds both the stay and the in-place get-up at the same
  (hex, facing), as separate indices; nothing on the Java side collapses them.
- **Rules allow more than the RL list builds:** a prone mek may turn in place while staying down
  (`MoveStep.java:2469-2483`: TURN_LEFT / TURN_RIGHT, GET_UP, CAREFUL_STAND, HULL_DOWN, GO_PRONE ... are the
  steps not illegal while prone), and Princess considers it (`PronePathFinder.java:61-64`: the prone path and
  its valid rotations). Neither the Java RL list nor the sim's (`movement._enumerate_prone_moves`,
  `megamek_gym/sim/movement.py:3214-3216`, "original facing only, matching Java's empty MovePath") offers a prone
  turn: the RL unit can stay down only at its current facing.
- **The collapse is the Python lookup, on both backends:** `megamek_gym/sim/env.py:91-104`
  (`build_hex_move_lookup`, heuristic mode) and `megamek_gym/env.py:498-550` (the Java env) key moves by
  (x, y, facing) and let a later walk-speed move replace an earlier entry ("walk replaces run/sprint"). The stay
  is listed first with mp 0; the in-place get-up at the same facing costs 2 MP (1 on a run-MP-1 mek) and is a
  walk whenever walk MP ≥ 2, so it overwrites the stay. The stay survives only when that get-up is a run (walk
  MP < 2) or absent (the unit cannot stand; then the stay is usually the only move).
- **T-004 interaction:** after a failed get-up roll Java hands the unit a further movement turn (a new decision,
  where it could stop trying); the sim instead retries while MP last and then faces / walks on
  (`game_movement._stand_up`, `megamek_gym/sim/game_movement.py:1776-1830`, `docs/sim-status.md` "Prone movement /
  stand-up"). Both lines are about the same choice, "stay down or try to get up": with a selectable stay, Java's
  second turn would be a decision whose best answer may be the stay; in the sim the retries are automatic, so a
  forced get-up costs more rolls (falls) in the sim than the single attempt a stay-capable policy would take in
  Java's second turn. Modelling T-004 needs the stay to be selectable to be meaningful; adding the stay does not
  need T-004.

## The three design options (what each touches; no recommendation)

1. **Keep the stay's entry in place of the colliding get-up** (lookup rule only: the mp-0 stay wins its own
   key). Action space, masks, agent heads unchanged; checkpoints load and run, but at a prone decision the
   (own hex, own facing) action now means "stay" where it meant "get up facing this way": trained policies see
   a changed action meaning on prone decisions only (rare: see Results). Loses "get up in place without
   turning" as an action (the unit can still get up and turn, or get up and move). Both backends' lookups
   (`sim/env.py`, `env.py`) change together; the observation's per-destination planes that read the
   lookup's move (`obs_los.move_ends_prone` under `obs_los_rule`) then show own hex prone.
2. **Posture dimension** (action `MultiDiscrete[n_hexes, (2,) 6, 2]` or similar: stand / stay down): a new mask
   (posture legal per (hex, facing): "down" only at own hex, and at other facings only if prone turns are added
   to the list on both sides), a new head (or the facing head widened), new action dims in PPO's log-prob /
   entropy; old checkpoints need a head initialised for the new dim (loadable with a shim, not bit-identical).
   Would also host prone turns (Java-legal) and hull-down later.
3. **Separate stay action** (one extra discrete action, e.g. a reserved hex index or a flag, legal only when
   prone): smallest new head (one logit), a mask entry, action-space size change; old checkpoints need the
   extra logit initialised (e.g. to a large negative to keep behaviour); covers exactly the measured gap,
   nothing else.

## Next steps

- If the stay is built: train one arm with the option on a cell where the unit is prone often (Hunchback Woodland
  or Desert: 6-7 % of decisions, a third of games) against its control, and read the policy's stay share and
  W - L; that is the measurement a frozen policy cannot give. Belongs with the action-space change, not before.
- T-004 (Java's further turn after a failed get-up) becomes a real decision only once the stay is selectable:
  size it together with the stay (624 of 1,637 get-ups here leave the unit down).
