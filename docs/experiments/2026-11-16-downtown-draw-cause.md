# Why the units stand off on Downtown: sealed starts, a stuck opponent and a farmable reward

Date: 2026-11-16 · Status: in-progress (diagnosis concluded; fix arms dispatched)
Git: megamek-gym `e21d7d7` (diagnosis), megamek `984a23338e`

Follows the BACKLOG row "Why training lands on waiting on Downtown" (multi-board entry follow-up,
2026-11-15): the standoff is a learned policy that scores worse than a scripted walk-forward bot.
This entry answers *why*, from the game set-up and the reward alone (scripted policies and replays
of existing checkpoints, 100–200 sim games each, no training), then tests the fix.

## Diagnosis

All numbers: Hunchback mirror on City (Downtown), survey config
(`configs/mirror_survey/hbk_downtown.yaml`), env seeds 1000+, unless stated.

### 1. Three of the opponent's 22 start hexes are sealed pockets

`randomize_start` deploys the RL unit on a non-building, non-water hex of rows 0–1 (18 hexes) and
the opponent on rows 15–16 (22 hexes). (0,16), (1,15) and (1,16) are enclosed by light buildings
(CF 15), and the move filter rejects any building with CF < tonnage + 10 (`_will_building_collapse`,
matching `RLBotClient` / Princess's `PathRanker.willBuildingCollapse`). The closure of legal
destinations from (1,15) is those three hexes for the Hunchback, Trebuchet, Preta and Locust; the
Jenner (jump) and the UrbanMech (30 t, may enter the CF-40 buildings) get out. The RL unit cannot
get in either, and only one street hex has line of sight to (1,15).

27 of 200 games (13.5 % = 3 / 22) start there and all 27 are draws for every checkpoint tested. The
Locust's entire Downtown draw rate (13.3 %, 266 / 2000) is this floor.

### 2. Princess does not force contact on this board

In 1v1 the herding term is zero, and without line of sight the bravery term is zero, so Princess's
move score reduces to −2.5 × hex distance to the enemy (minus facing): a greedy walk on straight-line
distance. On Downtown that ends in a dead end behind a building. Against an RL unit that never moves:

| Board | W / L / D of a stationary Hunchback (200 games) |
|---|---|
| Downtown | 35 / 82 / 83 (she stops moving after round 1.5 on average in the no-LOS games) |
| Woodland | 68 / 130 / 2 |

A scripted Hunchback that walks to (4,4) and stands there draws 198 of 200 games. So Downtown, unlike
the open boards, has positions where the opponent never arrives. The streets themselves are one
connected network of 136 hexes, and in the drawn games of the trained checkpoints a destination
closer to the enemy by street distance is available on 100 % of decisions: the units are not blocked.

### 3. The reward pays more for standing off than for fighting

Hunchback specialist (`cnn-mir-hbk-downtown-reach__9401`), 200 greedy games, return under its own
training reward (`reward_mode: expected`, `gamma 0.9`, `draw_penalty 0.5`):

| Outcome | Games | Mean return | Discounted from round 1 | Components (mean per game) |
|---|---|---|---|---|
| Win | 63 | +2.92 | +1.06 | ExpectedDamage +0.82, LocationDestruction +1.18, Cover +0.13, Prone −0.22, WinLoss +1 |
| Loss | 36 | −2.82 | −1.44 | ExpectedDamage −0.66, LocationDestruction −0.83, Cover +0.12, Prone −0.46, WinLoss −1 |
| Draw | 101 | **+1.11** | +0.33 | **Cover +1.64**, WinLoss −0.5 |

- **`CoverReward` is farmable.** It pays 0.05 × cover value every round the RL unit stands in woods,
  whether or not anything can see it: +1.64 over 40 rounds in the six-hex light-woods patch around
  (3,6)–(4,9), against a draw penalty of −0.5. Share of drawn-game rounds spent in light woods:
  Hunchback 82 %, Trebuchet 95 %, Preta 75 %, UrbanMech 70 %, Locust 98 % (100 games each).
- **`gamma 0.9` hides the draw penalty.** −0.5 at round 40 is worth −0.007 at round 1.
- **Fights are lopsided against the agent.** For a scripted walk-forward Hunchback (85 W / 83 L /
  32 D) a win returns +2.10 and a loss −3.62, the same on Woodland (+1.75 / −3.54): Princess's kicks
  count against the agent in `ExpectedDamageReward` (0.8 per game) while the agent cannot kick, and
  `PronePenaltyReward` is one-sided.
- **Break-even.** With its own numbers the specialist needs to win 68 % of its decided games (71 %
  discounted) for fighting to beat drawing; it wins 64 % (63 / 99). The pool Hunchback
  (`cnn-mb-hbk-pool4`, 88 % draws) takes the other route: it sits in the (4,4) / (5,3) block where
  Princess never arrives (59 % of its drawn rounds on clear hexes, Cover +0.29), which scores ≈ 0
  against an expected −0.18 discounted from its fights (14 W / 10 L).

Scripted policies under the training reward (200 games): walk-forward −0.74 return / −0.52
discounted; stand still −1.36 / −0.64; walk to (4,4) and sit −0.58 / **−0.05**; walk to the woods
at (3,6) and sit −0.66 / −0.65 with draws worth +1.39 each.

The 60-round result ([2026-11-14-downtown-horizon-60.md](2026-11-14-downtown-horizon-60.md)) fits:
a longer game is more cover rounds, and the Hunchback waited more (draws 48 → 63 %).

## Fixes

1. **Deployment** (bug fix, always on): `sim.movement.connected_deploy_hexes` drops start hexes
   from which a unit of the game cannot reach at least half of the other zone
   (`reachable_closure`, the closure of `enumerate_moves`). Downtown's opponent zone goes 22 → 19
   hexes for the Hunchback, Trebuchet, Preta and Locust; unchanged for the Jenner and UrbanMech and
   on every other survey board (same hexes, same order, so seeded deployments there are identical).
   Downtown numbers measured before this commit include the 13.5 % floor and use a different
   seed → start mapping.
2. **`cover_requires_los: true`** (config switch, default off so the standing recipe is unchanged):
   `CoverReward` pays only while an enemy has line of sight to the RL unit (`has_los_current`).

Not changed: Princess (her dead-end walk is the Java scoring formula), `gamma`, the draw penalty,
the kick / prone asymmetry. `time_cost` is the next lever if the standoff survives fix 2: with the
cover reward gone, sitting at (4,4) still scores −0.05 discounted against a fight that is positive
only for a policy that already wins.

## Hypothesis

With no sealed starts and no reward for unseen cover, the Hunchback and Trebuchet Downtown
specialists stop standing off: draws fall to at most half of the control's and the greedy win rate
rises by ≥ 5 points over it.

- **Control (no training):** the survey checkpoints re-evaluated under the fixed deployment. Local
  200-game preview: Hunchback 73 / 50 / 77 (36.5 % wins, 38.5 % draws; was 31.2 % / 48 %),
  Trebuchet 110 / 42 / 48 (55.0 %, 24.0 %; was 46.3 % / 35 %). The official 2 × 1000 evals are in the
  queue.
- **Confirmed** if both units meet the bar; **rejected** if the draw rate is within 5 points of
  the control's (then the standoff is the (4,4)-style hiding, not the cover reward, and `time_cost`
  / a larger draw penalty is the next arm); anything between is partial and reported per unit.
- One training seed per unit (9401, the survey's). The Preta cell is seed-sensitive (10–24), so a
  one-seed result within ±7 of the control is not read as a change.

## Setup

- Configs: `configs/downtown_fix/{hbk,treb}_downtown_coverlos.yaml` (the survey configs plus
  `cover_requires_los: true`, new `exp_name`); queue `configs/queue_downtown_fix.yaml`.
- Baseline: `cnn-mir-{hbk,treb}-downtown-reach__9401` re-evaluated on the fixed deployment.
- Key deltas: the deployment filter (code) and `cover_requires_los` (config).

## Runs

- 2026-11-16 23:38 UTC — dispatched as `96-downtown-fix.yaml` (box at `54e98cd`); six lanes started
  together: `cnn-mir-hbk-downtown-coverlos__9401__20261116_233823`,
  `cnn-mir-treb-downtown-coverlos__9401__20261116_233826` and the four control evals
  (`ctl-{hbk,treb}-s{1,2}`).
- 2026-11-16 23:59 UTC — control evals finished (survey checkpoints, fixed deployment, 2 × 1000
  greedy episodes): Hunchback 711 / 496 / 793 = **35.5 % wins, 39.6 % draws** (was 31.2 % / 48 %);
  Trebuchet 1052 / 418 / 530 = **52.6 % wins, 26.5 % draws** (was 46.3 % / 35 %). These are the
  bars: draws ≤ 19.8 % and wins ≥ 40.5 % (Hunchback), draws ≤ 13.3 % and wins ≥ 57.6 % (Trebuchet).

## Results

## Conclusion

## Next steps
