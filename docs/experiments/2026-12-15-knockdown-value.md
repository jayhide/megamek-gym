# What a knockdown is worth (D-012 sizing)

> **Bottom line** — *What a knockdown is worth in win points* · kind `diagnostic` · verdict `measured`
> **Q:** In stored and replayed games, how much does a unit's fall change its side's W - L, against matched rounds without a fall, beyond the fall's damage?
> **A:** Clear: a dice-decided fall costs its side 19.9 W-L points [19.2, 20.6] (sim, 61k games), 18 hit points' worth beyond its damage; a kicked fall 10.5 (6 hp), about 0 beyond the next 3 rounds' damage.

Date: 2026-12-15 · Status: **concluded 2026-12-15**: the *clear effect* branch (pooled `beyond` -18.3 [-18.9, -17.5], 18 hp; Java `post` -8.6, same sign); for kicks most of it is damage the reward pays later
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

Sim: 61,000 games (61 cells x seeds 0-999) at `20a1088`, 0 crashes, 427,963 dice-decided rolls of standing units,
85,126 falls. Java: 13,100 stored games. Bootstrap: 400 resamples (Java), 200 (sim pooled rows), 150 (sim per unit /
board). Points of W - L, negative = the faller's side loses. The tool version committed differs from the one that played
the games only in `uninstall_hook` (for the test) and the report's three-round columns.

**Observational, RL side, both backends** (`raw` -> `pre` -> `post`; slope = W - L per hit point fraction):

| | falls | raw | pre | post | slope | post in hp |
|---|---|---|---|---|---|---|
| Java, all | 7,577 | -38.2 [-40.3, -36.1] | -18.8 [-20.5, -16.0] | -8.6 [-12.1, -3.7] | 1.43 | -9.6 [-13.2, -4.1] |
| Java, princess arm | 5,746 | -34.0 | -19.1 | -6.0 [-9.9, -0.7] | 1.62 | -5.9 |
| Java, dual arm | 1,831 | -26.8 | -18.0 | -24.4 [-34.7, -11.2] | 1.18 | -33.8 |
| sim, all | 38,231 | -33.5 [-34.5, -32.6] | -19.0 [-19.5, -17.6] | -10.1 [-12.3, -7.7] | 1.70 | -10.0 [-12.3, -7.7] |
| sim, princess arm | 22,701 | -32.7 | -19.7 | -8.9 [-11.4, -6.6] | 1.82 | -8.1 |
| sim, dual arm | 15,530 | -25.5 | -18.0 | -12.0 [-15.6, -7.5] | 1.61 | -12.6 |

The two backends agree on every stage (Java's dual arm is thin: 478 matched falls). Per unit (point estimates, `post`,
Java / sim): Hunchback -15 / -12, Jenner -15 / -19, Locust +2 / -6, Preta -6 / -5, Trebuchet -20 / -10, UrbanMech
-17 / -17.

**Dice (sim, both sides; falls against passes of the same roll):**

| | rolls | falls | total | beyond fall damage | in hp | beyond 3 rounds' damage |
|---|---|---|---|---|---|---|
| all | 427,963 | 85,126 | -19.9 [-20.6, -19.2] | -18.3 [-18.9, -17.5] | -18.1 [-18.8, -17.4] | -10.8 [-11.4, -10.2] |
| phase-end rolls | 109,060 | 36,075 | -15.8 [-17.2, -14.5] | -11.9 [-13.3, -10.6] | -12.6 [-14.1, -11.2] | -5.0 [-6.3, -3.8] |
| kicked | 30,266 | 7,828 | -10.5 [-13.4, -8.4] | -6.5 [-9.4, -4.4] | -6.1 [-8.7, -4.1] | -0.1 [-2.7, +2.0] |
| 20-damage roll | 45,225 | 15,125 | -17.2 | -13.2 | -17.0 | -6.9 |
| actuator / gyro hit | 14,266 | 8,934 | -21.0 | -17.2 | -15.3 | -6.8 |
| missed kick (Princess) | 17,891 | 3,294 | -14.0 | -9.7 | -8.6 | -5.4 |
| in-move checks | 318,903 | 49,051 | -22.6 | (-22.6) | (-21.2) | -14.5 |

The fall's own damage averages 2.3 % of the unit's hit points on phase-end falls (one pilot hit in about half of them);
it is not recorded for in-move falls, so their `beyond` is the total, and the pooled `beyond` overstates by about 4
points (the phase-end row is the clean one). "Beyond 3 rounds' damage" values the difference in hit points lost by each
side from the roll's round to three rounds on at the slopes (own +1.70, enemy -2.02): after a fall the faller loses
4.4 % more of its hit points and deals 1.4 % less (kicked), worth 10 points: almost all of a kicked fall's cost is
damage the reward's damage term pays when it happens.

Per unit, phase-end rolls (`beyond`, hp; kicked in brackets): Hunchback 18 (18.5, 404 falls), Jenner 9 (3), Locust 6 (3),
Preta 12 (7.5), Trebuchet 16 (15, 439 falls), UrbanMech 8 (8); intervals about +-3-4 hp on phase-end rolls, wide on
the Hunchback and Trebuchet kicks (Princess rarely kicks them over). Per board, in-move falls are the expensive ones on
BattleForce 2 and Downtown (-24.5 / -22.2 total, -15 beyond three rounds' damage: the move is cut short where it
fell), rare and cheaper on Woodland (749 falls, -15.8).

**How much survives the matching.** Of the raw -33.5 (sim) / -38.2 (Java), matching on the state before the round
keeps -19 on both backends, which is the dice estimate of the fall's total effect (RL side -18.3): what the raw
difference adds is the state falls happen in. Matching on the state *after* the round halves it again (-10.1 / -8.6),
because it also holds equal what the fall did inside its own round; it under-states the fall and is not the number to
design against. What remains unmeasured: the policy is the scripted engage policy (it is slow to stand up; a trained
agent's handling of being prone may make a fall cheaper or dearer), and the slopes are linear averages over states.

## Conclusion

The **clear effect** branch fires: the pooled dice `beyond` is -18.3 W-L points [-18.9, -17.5], about 18 hit points,
the interval far from 0, and Java's `post` has the same sign (-8.6 [-12.1, -3.7]). The prediction was right on `raw`,
`post` and the dice `total`, too low on the phase-end `beyond` (12 hp against 5-15 predicted: inside), and wrong on
the kicked falls of the light units: they are *cheaper* than the heavies' (Jenner / Locust 3 hp against Hunchback /
Trebuchet 15-19), not dearer.

For the reward design (the user's): the reward already charges the RL unit's own falls 0.5 (`PronePenaltyReward`,
10 hit points at the normalizer of 20), the same order as measured (6-18 hp by kind of fall), and charges nothing for
an enemy's fall. A kick that knocks the enemy over is worth about +10 points of W - L to the kicker, of which about 6
hit points' worth beyond the fall's own damage, and almost none beyond the damage exchange of the next three rounds,
which the damage term pays as it happens. So a knockdown term for kicks would mostly pay early what the damage term
pays later; the case for one is the credit-assignment speed of learned melee, not a missing value. The term that the
data supports most is the symmetric one already half present: the enemy's fall at the same 0.5 as the agent's own.

## Next steps

1. **User decision, before learned melee trains** (D-027): mirror `PronePenaltyReward` for the enemy's falls (a
   config key, off by default) or leave the reward as it is; this entry's sizing says the value is real (6-18 hp per
   fall) but mostly paid by the damage term within three rounds. Cheapest arm once decided: the learned-melee
   training arm with and without the key, two seeds on one light-unit cell.
2. Not proposed: a trained-agent version of the dice reading (`loss_anatomy.py run` records carry falls, not rolls);
   only worth it if the user wants the size for the agent's own play rather than the scripted policy's.
