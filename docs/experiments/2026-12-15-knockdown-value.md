# What a knockdown is worth (D-012 sizing)

> **Bottom line** — *What a knockdown is worth in win points* · kind `diagnostic` · verdict `in-progress`
> **Q:** In stored and replayed games, how much does a unit's fall change its side's W - L, against matched rounds without a fall, beyond the fall's damage?
> **A:** Running.

Date: 2026-12-15 · Status: in-progress
Git: megamek-gym `20a1088` (sim games played on a clean worktree at that commit, compiled pathfinder built in it);
Java records as listed in `tools/validation/parity_reference.json` (megamek `d395ccd52c` / `81194c0c13` / `ce1c938d5f`, forced
withdrawal off). Tool `tools/analysis/knockdown_value.py`.

## Question and why now

[D-012](DIRECTIONS.md) / [B-195](BACKLOG-archive.md#b-195): the reward pays a kick at P(hit) x damage and gives the fall it
may cause no value of its own; the RL unit's *own* falls carry `PronePenaltyReward` (0.5, i.e. 10 hit points at the
damage term's normalizer of 20), the enemy's falls nothing. Melee for the agent is the next roadmap item and kicks cause
falls, so before anyone designs a knockdown term: how large is the effect of a fall on winning, beyond its damage? A
result near zero removes the direction; a clear effect is a measured size for the user to design against. Reward
design is the user's: this entry measures, it adds no term.

## Data

- **Java**: the 13,100 stored games behind the whole-game parity gate (`parity_reference.json`: 61 cells, Woodland,
  BattleForce 2 and City (Downtown), six mirrors, `princess` arm (scripted RL policy against Princess, who kicks and
  punches) and `dual` arm (both sides scripted, no melee)). Each record carries a per-round `trace` (state at the RL
  unit's turn: hit points, prone, shutdown, legs, pilot hits, positions).
- **Sim**: the same 61 cells replayed at `20a1088`, 1,000 seeds each, with a record-only hook on every piloting roll
  (`Game._resolve_pending_psrs`, `Game._roll_psr`): round, side, triggers, target, fell or not, the fall's own damage
  and pilot hits.

The policy is the parity tools' scripted engage policy, not a trained checkpoint: the reading is "what a fall does to a
game of this kind", the agent's own handling of being prone is not measured.

## Method (fixed before any effect was computed)

Outcome: the side's final W - L (win +1, draw 0, loss -1), reported in points (x 100).

1. **Observational (`obs`, Java and sim).** A transition is a side from one trace row to the next with the game still
   running after it; eligible when the unit stood and was not shut down before, is not shut down after and lost no leg
   in between (a leg loss or a shutdown falls by rule; there is no unfallen comparison). Treated: prone after.
   Coarsened exact matching on, *after* the round: cell, side, round band, own and enemy hit points in tenths, legs
   gone, enemy prone, pilot hits, range band and the side's damage taken in the round (0 / 1-9 / 10-19 / 20+, the
   20-damage roll). `raw` = unmatched, `pre` = the same matching on the row *before* the round (the total effect of the
   round with the fall in it), `post` = after the round, with the round's damage held equal: the fall net of the damage
   the reward already pays. **RL side only**: the opponent's snapshot is taken after its own move in rounds it moves
   first, so its stand-ups (and falls) can be missed; seen in the smoke run, its rows are printed but not used.
2. **Dice (`dice`, sim only).** Every roll a *standing* unit makes that the dice decide (automatic falls left out:
   leg destroyed, gyro destroyed, shutdown). Given the target and the number of triggers, falling is random with a known
   probability, so stratifying on (cell, side, P(fall), trigger class) and comparing falls with passes of the same roll
   gives an unconfounded total effect of the fall (`total`, its own damage and pilot hit included). `beyond` removes
   the fall's own damage, valued at the hit-point slope below. Classes: kicked, 20-damage, actuator / gyro hit, missed
   kick, in-move checks (skids, water, run damage, terrain), other.
3. **Hit-point slope**: least squares of W - L on the post-round covariates with cell x side fixed effects (controls
   only); the coefficient of own hit points as a fraction of the maximum. `frac` = Δ / slope (the fall's worth as a
   share of the unit's hit points), `hp_eq` = `frac` x hit-point maximum: what the fall is worth in hit points of
   damage, judged by its effect on winning.
4. Intervals: 95 % bootstrap over games, resampled within each cell (400 resamples).

## Hypothesis and decision rule

**Prediction (before any effect was computed).** Falls come with heavy damage, so `raw` is large and negative (-30 to
-50 points); most of it is the damage: `post` -5 to -15 points. The dice `total` -10 to -20, `beyond` -5 to -15 points,
about 5-15 hit points: the order of the existing 10-hit-point `PronePenaltyReward`. Kicked falls of the light units
larger than the heavy units'.

**Rule**, on the pooled sim dice `beyond` (the unconfounded reading; Java `post` is the check on the backend):

- **Clear effect** (D-012 stays, as a sizing for the user): `beyond`'s 95 % interval excludes 0 on the faller's
  losing side, its hit-point equivalent is at least 5 hit points (about half a medium mech's kick), and Java `post`
  has the same sign.
- **Near zero** (D-012 deleted, nothing for the user): `beyond`'s interval lies inside +-2 points of W - L, or its
  hit-point equivalent's interval inside +-3 hit points.
- Otherwise **small / inconclusive**: the size is reported; the direction is closed with the number and no design
  question.

How much survives the matching: `raw` -> `pre` -> `post` on both backends, and `post` against the dice reading (the
matching's residual bias, where the two can be compared).

## Results

## Conclusion

## Next steps
