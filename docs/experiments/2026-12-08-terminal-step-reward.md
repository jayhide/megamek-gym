# The sim's terminal step paid no expected damage (reward-only fix)

> **Bottom line** — *The sim's terminal step paid no expected damage* · kind `diagnostic` · verdict `confirmed`
> **Q:** Does the game-ending step lose ExpectedDamage / Cover reward (no firing report, no line of sight), by how much, and can a reward-only fix close it?
> **A:** Yes: 91 % of episodes affected, terminal term +0.27 per episode. Fixed reward-only (games, observations, masks unchanged); training returns not comparable across it.

Date: 2026-12-08 · Status: concluded
Git: megamek-gym branch `terminal-obs-reward` (base master `cdd8675`), megamek unchanged

## Question

BACKLOG row "Sim terminal observation drops `firing_report`": does the step that ends a sim game
lose its `ExpectedDamageReward` (and, under `cover_requires_los`, its `CoverReward`) because
`Game._build_terminal_observation` carries no `firing_report` and a hard-coded
`has_los_current: False`? How large is it, what does the Java env do, and can it be fixed without
touching observations, masks or games?

## Prediction and rule (written before the fix was measured)

- Confirmed if the terminal step of seeded games pays exactly 0 expected damage on master while the
  same step, paid by the rule of every other step, is non-zero; then fix it in the sim, reward-only.
- Reward-only means: for a fixed action sequence the observation vectors, masks, round logs and
  endings are bit-identical, and only the terminal step's reward changes.
- Predicted size: most episodes end in a kill in a firing phase, so most episodes are affected; the
  terminal expected-damage term is of the order of one step's term (≈ 0.1–0.5 reward units).

## Reading the code

- **Sim (master `cdd8675`).** `ExpectedDamageReward` reads `curr_obs["firing_report"]`; a
  non-terminal observation carries the report of the firing phase the step just played
  (`_build_observation`), the terminal one none (`_build_terminal_observation`). The terminal
  step is the one that closed the round: a kill in the firing / physical / heat phase, or the round
  cap, after a full firing phase. `CoverReward(requires_los=True)` reads `has_los_current`, which
  the terminal observation sets to False. Neither was a design choice: the terminal observation
  simply never got the fields.
- **Java env (read only).** The Java terminal observation (`ObservationBuilder.
  buildTerminalObservation`, `RLBotClient.notifyGameOver` / `notifyTimeout` →
  `unsentFiringReport()`) does carry the report of a firing phase that ran since the last
  observation, but sends `units: []`. `ExpectedDamageReward` returns 0 on a terminated observation
  without units, and on a truncated one finds no weapon damage (the lookup reads `units`), so the
  Java env pays 0 on its terminal step too, and `CoverReward` 0 (no units). Not training-facing;
  proposed as a BACKLOG row, not fixed.

## Measurement (master vs the fix, same games)

`measure.py` (scratch): eight scoreboard checkpoints of the `sb1202` column (seed 9401: Trebuchet
Woodland, Preta Desert, Hunchback Grasslands, Locust Woodland, Jenner Desert, UrbanMech Grasslands,
Preta Grasslands, Hunchback Woodland), each under its own saved config (`reward_mode: expected`,
`cover_requires_los: true`, cap 40), 50 episodes each (seeds 5000–5049), **actions sampled** from
the policy (the trainer's rollouts, not greedy), played on master and on the fix. Every one of the
400 games had the same per-step observation digest, round log and length on both trees, every
reward component other than `ExpectedDamageReward` / `CoverReward` the same episode total, and
master paid exactly 0 of both on every terminal step. Measured:

| Checkpoint (sb1202, 9401) | W / L / D | affected | Δ expected damage / episode (mean, mean abs.) | Δ cover / ep. | ED term / ep. (fixed) | return / ep. (fixed) |
|---|---|---|---|---|---|---|
| Trebuchet Woodland | 43 / 6 / 1 | 98 % | +0.926, 1.145 | +0.004 | +3.61 | +5.27 |
| Preta Desert | 35 / 6 / 9 | 70 % | +0.206, 0.265 | 0 | +1.67 | +2.67 |
| Hunchback Grasslands | 36 / 13 / 1 | 98 % | +0.565, 0.811 | +0.002 | +2.48 | +3.80 |
| Locust Woodland | 32 / 18 / 0 | 98 % | +0.058, 0.270 | +0.003 | +0.36 | +1.28 |
| Jenner Desert | 25 / 25 / 0 | 84 % | −0.194, 0.494 | 0 | −0.38 | −0.63 |
| UrbanMech Grasslands | 29 / 10 / 11 | 92 % | +0.048, 0.211 | +0.014 | +1.01 | +2.47 |
| Preta Grasslands | 40 / 9 / 1 | 96 % | +0.151, 0.385 | +0.001 | +2.81 | +4.25 |
| Hunchback Woodland | 38 / 11 / 1 | 94 % | +0.434, 0.739 | 0 | +2.51 | +3.94 |
| **All 400** | 278 / 98 / 24 | **91 %** | **+0.274, 0.540** | +0.003 | +1.76 | +2.88 |

By ending: wins +0.540 (range −0.46 … +1.95), losses −0.433 (−2.45 … +0.74), draws +0.083
(24 games, 19 at the cap: cover +0.032 there, the only place the cover term moves). 94.5 % of
episodes end on a step with a firing phase. The terminal step's expected-damage term is about
a sixth of the episode's whole expected-damage term on average (+0.27 of +1.76) and, per game, of
the order of half the ±1 win/loss term in the short close-range kills (Trebuchet / Hunchback
Woodland): the prediction's per-step size was low by about 2×; the share of episodes affected was
as predicted.

## Fix

- `Game.step` clears `_last_firing_report` on entry, so the observation a step returns carries
  that step's own report only (none for a round that ended in its movement phase, none for a step
  after the end; before the fix only the missing field kept the previous round's report from
  leaking into such a terminal observation).
- `_build_terminal_observation` adds the report when the step had a firing phase, and a
  `round_end` holding only `has_los_current` / `has_los_current_per_enemy` (the line of sight the
  game ended with; when the opponents' opening move ends the game, the line of sight the closed
  round ended with, from `_open_round`). `MegaMekSimEnv._reward_view` already merges `round_end`
  for the reward; the observation's own `has_los_current` stays False, so the observation vector
  is unchanged.
- Where cover moves: at the round cap (both units stand), and when the opponents' opening move
  ends the game (an opponent dies of its own fall): that step closed the previous round, whose
  line of sight `_open_round` puts in the terminal `round_end` (pinned by
  `tests/test_terminal_reward.py::TestOpeningMoveEnding`). Not on a destruction in the firing,
  physical or heat phase: no live enemy is left to see (or no RL unit to pay).
- Incidental changes besides the reward (found in review, none reaches the observation vector,
  the masks or the games): the terminal raw observation, and with it `env._last_raw_obs`, now
  carries `firing_report` (when the step fired) and `round_end`; the same holds for the
  observations `tools/analysis/melee_variants.py::finish_round` returns at a game end (it runs
  `Game.step`'s tail); each game end computes the line of sight once more (`_los_from_rl` in
  `_build_terminal_observation`, a table lookup per live enemy, or `obs_los.los_current` under
  `obs_los_rule`).

## Gates

- `tests/test_terminal_reward.py`: constructed endings (a kill in the firing phase pays the
  report built that step, a kill in movement carries no report, a step after the end none, the
  round cap pays cover under line of sight); every step of seeded games in three cells
  (expected damage and cover against an independent recomputation from the round log, the
  recorded report and the unit templates, terminal steps included); a seeded-error control
  (the pre-fix terminal observation fails the check on exactly the terminal steps with something
  to pay); a lockstep against the terminal observation without the two added fields (review:
  both sides run the fix's builder, so it proves only that `firing_report` / `round_end` stay out
  of the vector and masks; renamed `TestAddedFieldsStayOutOfTheObservation`, plus a direct check
  that the terminal flat observation equals the one with every line-of-sight field False —
  a mutation setting the terminal `has_los_current` to the real line of sight fails it, and the
  game-hash gate reads 24 of the 32 games of four cells as changed games under it); an opponent
  dying in its opening move pays the closed round's line of sight and cover (fails with
  `_open_round`'s override removed). That the games are master's is the split game-hash gate's
  (below).
- `tools/validation/game_hash.py check`: the one-digest format folded each step's reward, so the
  reference digests changed wherever the last step pays something: 239 / 296 games
  (`game_hashes.json`) and 49 / 64 (`game_hashes_long.json`), the same games in both pathfinder
  forms, step and enumeration counts unchanged. With the reward left out of the fold (a scratch
  wrapper) master `cdd8675` and the fix recorded identical digests on all 296 + 64 games, both
  forms. Review follow-up: the tool now keeps two digests per game, the game and its rewards
  (`check`: `IDENTICAL` / `games IDENTICAL, rewards differ (n games)`, exit 3 unless
  `--accept-reward-change` / `n games differ`, exit 1; `record-rewards` rewrites only the reward
  digests). See "Game-hash references" below for which commit recorded what.
- Unit suite before review (`-n 4`): 3,063 passed, 19 failed (the first reading said 20; the
  review observed 19), all in `tests/test_game_hash.py` (the references folded the reward).
- Unit suite after the review fixes (`086d226`, `-n 4`): 3,088 passed, 0 failed.

## Review follow-up (2026-12-09)

### Game-hash references: which commit recorded what

The branch was rearranged so the references are recorded on a sim without the fix first
(the fix commits rebased; before: `0337235` / `96baf8f`, now `a0435df` / `a43ca30`):

1. `8aebbec` (on master `cdd8675`): the tool change only (two digests per game; sim unchanged).
   On this tree, with `cdd8675`'s one-digest tool, `check` of both old references was
   **IDENTICAL** in both pathfinder forms (296 + 64 games), so the games are the old references'.
2. `ecc6504`: both references recorded on `8aebbec` in the two-digest format (`git` 8aebbec,
   `sim` cb63d91), compiled; the pure-Python records equal them on every game (both digests);
   seeds, steps and enumeration counts equal the old references'.
3. `a43ca30` (the fix on top): `check` says **games IDENTICAL, rewards differ** (239 / 296 and
   49 / 64 games, exit 3), the same games in both forms.
4. `7bbec70`: `record-rewards` on `a43ca30` rewrote the reward digests only (`rewards_git`
   a43ca30, `rewards_sim` a0435df); game digests untouched; `check` then **IDENTICAL** in both
   forms.

Re-recording after another sim change (e.g. `melee-parity`) on the integrated tree:
`game_hash.py record --games 8 --out tests/data/game_hashes.json --jobs 12` and
`record --long --games 8 --out tests/data/game_hashes_long.json --jobs 12`, compiled and with
`MEGAMEK_PURE_PYTHON_PATHFIND=1` (identical); a reviewed reward-only change instead:
`check ... --accept-reward-change` then `record-rewards tests/data/game_hashes.json` (and the long
reference).

### Open user decision: Princess's expected melee on a terminal step

The firing report is built before the fire resolves, so its `opp_melee_expected` holds
Princess's expected kick / punch (`game_combat.py` 231-248) even when a side dies in that firing
phase and no physical attack follows. On every non-terminal step that is the rule (the round's
physical phase is still to come); on the terminal step the fix now charges it too. Measured on
the same 400 games as above (a scratch script replaying them with sampled actions; the terminal
`ExpectedDamageReward` paid equals the measurement above on all 400, so the same games):

| Terminal step | n | term ≠ 0 | mean charge when ≠ 0 (max) | mean charge / episode |
|---|---|---|---|---|
| all | 400 | 95 (24 %) | 0.300 (0.500) | 0.071 |
| wins | 278 | 35 (13 %) | 0.287 | 0.036 |
| losses | 98 | 59 (60 %) | 0.307 | 0.185 |
| draws | 24 | 1 | 0.361 | 0.015 |
| a side destroyed in the firing phase (no physical attack resolved) | 340 | 76 (opponent destroyed 35, RL unit destroyed 42; one game both) | ≈ 0.30 | 0.058 over all 400 |
| both alive after the fire (ended in the physical / heat phase) | 46 | 19 | 0.274 | — |
| round cap | 19 | 0 | — | — |

(The charge is `sum(opp_melee_expected) / 20`, subtracted.) None of the 76 had a physical
attack resolved. Per checkpoint it ranges from 0 (Preta Desert) to 0.148 / episode (Hunchback
Grasslands). Options:

- **keep** (today): the terminal step charges the term as every other step does;
- **drop** the term when the game ended before the physical phase could attack (a side
  destroyed in the firing phase), i.e. on the 76 terminal steps above.

Pinned by `tests/test_terminal_reward.py::TestOpenDecisionMeleeOnTerminalStep` (charged
today); a decision to drop it changes that test.

## Conclusion

Confirmed. The sim's terminal step paid 0 expected damage in 91 % of sampled scoreboard
episodes; with the fix it is paid by the same rule as every other step. **Evals of existing
checkpoints are unaffected** in their games and W / L / D (actions depend on observations only,
and those are bit-identical); only the `return` an eval record prints moves. **Training changes**:
the killing / capping step's reward rises by +0.27 on average (|Δ| 0.54), positive for wins and
negative for losses, so a kill is worth more and being killed costs more in the expected-damage
term; TensorBoard `episodic_return`, the reward-component curves and value targets of runs after
this commit are not comparable to earlier runs on those scalars. Rides the next full scoreboard
retrain as a correctness fix; no dedicated arm (its predicted effect on win rate is unknown in
sign and would be confounded with any other recipe change).
