# Why the units stand off on Downtown: sealed starts, a stuck opponent and a farmable reward

> **Bottom line** — *Downtown draw cause* · kind `experiment` · verdict `mixed`
> **Q:** Why do trained units stand off on City (Downtown)?
> **A:** Sealed start pockets, a parking Princess and cover reward in unseen woods. Connected deployment plus LOS-gated cover: Trebuchet 74 % with 1 % draws (confirmed); Hunchback 41 % with 36 % draws (rejected).

Date: 2026-11-16 · Status: concluded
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
2. **`cover_requires_los: true`** (config switch; off by default during this experiment, default
   on since 2026-11-17, see Next steps):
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

- 2026-11-17 02:07 UTC — `cnn-mir-hbk-downtown-coverlos__9401__20261116_233823` completed (2h29,
  training win 25.3 %, rolling 30.0 %); evals seeds 1 / 2: 386 / 245 / 369 and 429 / 214 / 357.
- 2026-11-17 02:23 UTC — `cnn-mir-treb-downtown-coverlos__9401__20261116_233826` completed (2h45,
  training win 54.0 %, rolling 64.0 %); evals seeds 1 / 2: 732 / 256 / 12 and 748 / 243 / 9. Queue
  file moved to `done/`; box idle.

## Results

Greedy, 2 × 1000 episodes, all on the fixed deployment (19 opponent start hexes).

| Unit | Checkpoint | W / L / D | Win % | Draw % | Bar (win ≥ / draw ≤) | Verdict |
|---|---|---|---|---|---|---|
| Hunchback | survey (control) | 711 / 496 / 793 | 35.5 | 39.6 | | |
| Hunchback | `cover_requires_los` | 815 / 459 / 726 | **40.8** | **36.3** | 40.5 / 19.8 | rejected (draws −3.3, inside the 5-point band) |
| Trebuchet | survey (control) | 1052 / 418 / 530 | 52.6 | 26.5 | | |
| Trebuchet | `cover_requires_los` | 1480 / 499 / 21 | **74.0** | **1.1** | 57.6 / 13.3 | confirmed |

Before the deployment fix the survey cells were 31.2 % (48 % draws) and 46.3 % (35 % draws), so the
fix alone is worth +4.3 / +6.3 wins and −8 / −9 draws with no retraining.

**Trebuchet.** The standoff is gone: 1.1 % draws, games last 9.7 rounds (the open-board length), and
74.0 % is level with its open-board specialists (73.6 mean). In 400 replayed games it wins from
every opponent start hex, including the six where Princess parks in the cul-de-sac below
(110 W / 31 L / 1 D there, 182 / 71 / 5 elsewhere).

**Hunchback.** The woods-sitting is gone (Cover 0.00 in every outcome; drawn rounds are 51 % road,
49 % clear) but the draws are not. 400 replayed games of the new checkpoint (166 W / 74 L / 160 D):

| Opponent start | Games | W / L / D | Draw % |
|---|---|---|---|
| (9,15) (10,15) (11,16) (12,15) (12,16) (13,16) | 142 | 15 / 6 / 121 | 85 |
| the other 13 hexes | 258 | 151 / 68 / 39 | 15 |

- From those six hexes Princess's straight-line walk ends in a two-hex cul-de-sac, (9,12) / (10,12),
  walled by buildings on every side but the south: she is there at the end of 130 of the 160 draws.
  Only 6–7 street hexes have line of sight into it, all south of her.
- The agent then waits at (4,2) or (6,0) (130 of 160 draws). In drawn games an enemy has LOS on 1 %
  of rounds, Princess is static on 92 %, and a street-closer destination is available on 99 %.
- A drawn game returns −0.43 undiscounted and **+0.03 discounted** from round 1.
- Going in is a coin flip: the scripted walk-forward Hunchback scores 68 W / 71 L / 3 D from those
  six starts (116 / 137 / 5 from the others). When Princess comes to it instead, the trained agent
  wins 69 % of its decided games (151 / 219).

So with the cover reward removed the Hunchback's choice is a ≈ 50 % fight several rounds away
(worth ≈ 0 at `gamma 0.9`) against a draw worth ≈ 0, and it stays put. This is the "(4,4)-style
hiding" branch of the decision rule.

Scratch replays: 100–400 greedy sim games per checkpoint, env seeds 1000+, same harness as the
diagnosis (not checked in).

## Conclusion

Per unit, as the decision rule requires: **confirmed for the Trebuchet, rejected for the
Hunchback.**

- The sealed-pocket deployment was a bug and is fixed for every run from `54e98cd` on.
- For the Trebuchet, the Downtown stalemate was the farmable cover reward (and the sealed starts):
  with `cover_requires_los` it plays Downtown like an open board. One training seed, but the change
  (+21 wins, −25 draws against the control) is three times the seed band.
- For the Hunchback, the cover reward only decided *where* it waited. What remains is one
  opponent behaviour (Princess parking in the (9,12) cul-de-sac from 6 of 19 starts) against which
  attacking is an even fight, and a reward under which an even fight and a draw are both worth zero.
- Not separated: the two training runs differ from the survey runs in both the deployment they
  trained on and the cover flag. The Hunchback result shows the flag is not sufficient; the
  Trebuchet result does not show which of the two it needed.
- The earlier readings of this board ("line of sight", "needs firing control / melee", "horizon")
  are superseded: the standoff is start hexes, an opponent that parks, and reward arithmetic.

## Next steps

1. **`cover_requires_los` is the default (decided 2026-11-17).** `MegaMekConfig.cover_requires_los`
   now defaults to `true` in the sim (ignored on the Java backend). Every run before this date,
   including the whole BASELINES table, trained with it off; set `cover_requires_los: false` to
   reproduce them. Old checkpoints evaluate to the same win rates (only the reported return changes).
2. **Hunchback: price the draw.** `time_cost` (per-round) or `gamma` closer to 1 with the same
   draw penalty, on the Hunchback Downtown config with `cover_requires_los`. Expected ceiling: the
   85 %-draw starts become ≈ 50 % fights, i.e. about +15 wins. Size it first with a scripted policy
   (wait for Princess unless she is static for N rounds, then walk round to the south side) — no
   training needed to know what going in is worth.
3. **Re-measure the Downtown column** (Preta, UrbanMech, Locust; Jenner unaffected by the
   deployment fix) with `cover_requires_los` before any new recipe is compared on it.
4. **Is the cul-de-sac Princess's behaviour in Java too?** The sim's Princess is cross-validated on
   move selection, but not on this start set; one `validation` game from (11,16) would settle it.
