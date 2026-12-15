# Princess stops making physical attacks in a reused JVM: root cause and harness fix

> **Bottom line** — *Princess in a reused JVM* · kind `validation` · verdict `confirmed`
> **Q:** Why do Princess's physical attacks switch off for runs of games through the Java persistent reset?
> **A:** Confirmed and fixed in the harness: one Princess per JVM carried stale entity ids across games, switching off her kicks or holding her fire. Now a new Princess per game; reused and fresh JVMs agree.

Date: 2026-11-25 · Status: concluded 2026-11-25 — **confirmed: one Princess object played every game of a reused JVM and carried her memory of crippled enemies (entity ids) across; fixed in the harness (a new Princess per game, fixed unit ids). Pytest fixtures were never affected (one JVM per game)**
Git: megamek-gym `ed1f7e3` (entry), close-out in the commit after it; megamek `e860de8d54` → fix `98da86c89a`; "before" build `adf8f69edb` (`megamek-wt-parity`)

## Hypothesis

[Outcome parity](2026-11-25-outcome-parity.md) section 4(c): through the persistent reset Princess's
physical attacks switch off for runs of consecutive games in one JVM and come back on.

Reading the code before any run (`RLGameRunner.runSingleGame`, `Princess`, `HonorUtil`,
`PhysicalCalculator`):

1. The persistent reset keeps the **same `RLPrincess` object** for every game that ends in VICTORY
   (the Java `CLAUDE.md` says each game creates a fresh one; the code has not done that since the
   "lightweight reset" was introduced). Upstream never reuses a Princess: `BotClient.changePhase(VICTORY)`
   calls `die()`, which `RLPrincess` overrides away. So everything Princess remembers about a game
   survives into the next one.
2. `HonorUtil.brokenEnemies` is a set of **entity ids** that is only ever added to: every enemy
   unit Princess has seen crippled under forced withdrawal.
3. Entity ids restart at 1 in every game (`Game.reset` zeroes `lastEntityId`), and the runner sends
   the two `sendAddEntity` packets from two client sockets without waiting, so which unit is 1 and
   which is 2 is a race (usually RL = 1, Princess = 2).
4. `PhysicalCalculator.getBestPhysical` skips every target when
   `honorUtil.isEnemyBroken(entity.getId(), entity.getOwnerId(), …)` — called with the **attacker's**
   id and owner, not the target's. In a single game that id can never be in the set. Across games it
   can: the game where the ids came out swapped and the RL unit was crippled puts "2" (say) in the
   set, and from the next game on Princess's own unit is id 2 → no physical attack, silently, for
   as long as that Princess object lives. No exception is involved.
5. It comes back on when the Princess object is replaced: a game that ends at the round cap or by
   forfeit goes through `destroyAll()`, and a Python-side cold restart starts a new JVM.

Predicted, then: in a reused JVM, Princess's physical attacks in game *k* are zero exactly when her
unit's id is one an RL unit carried in an earlier game of the same Princess object in which that RL
unit was crippled. And the same stale set must also touch firing and movement: the RL unit's usual
id (1) enters the set the first time it is crippled, so in the following game Princess's fire
control and path ranker treat the pristine RL unit as "broken" (ignored) until it attacks her, at
which point the RL *player* is marked dishonored — also forever — and honor is never extended again.

## Decision rule

- Repro: games in lane order with unit ids recorded. Confirmed if the zero-kick games are exactly
  those the rule above predicts; rejected by one zero run it does not predict, or a predicted one
  that kicks.
- Fix (harness only; no upstream class is edited): a new Princess per game on the persistent path
  and unit ids assigned in a fixed order. Accepted if, with `rngSeed`, a game played as the N-th
  game of a reused JVM is identical (outcome, rounds, per-round trace, roll tallies) to the same
  seed played in a fresh JVM, for every game of the panel; and unseeded kick counts through the
  reset match fresh JVMs.

## Setup

- Scratch driver over `tools/validation/outcome_parity.py::JavaLane` (same scripted policy, Woodland,
  default starts) that also records each unit's entity id and the RL unit's crippled flag; ports 33000+.
- Before: megamek `adf8f69edb` (clean worktree build). After: megamek `98da86c89a` (main checkout).
- Preta mirror for the repro (most kicks per game, so a zero run cannot be chance); Preta and
  Trebuchet mirrors for the fresh-vs-reused panel.

## Results

### 1. Reproduction (before the fix): the zero-kick games are exactly the predicted ones

Five JVMs, 20 Preta games each through the persistent reset, in lane order:

| lane | unit ids (RL, Princess) per game | Princess's physical attacks per game |
|---|---|---|
| 0 | (1, 2) × 20 | 10 9 8 2 2 4 7 8 6 9 8 3 4 5 3 3 3 7 10 6 |
| 1 | (1, 2) × 20 | 8 7 1 4 1 5 4 7 8 8 7 6 3 9 6 2 7 6 3 8 |
| 2 | (1, 2) × 20 | 3 3 5 4 6 1 4 7 12 6 14 7 3 6 6 4 6 9 3 4 |
| 3 | **(2, 1)** in game 1 (RL unit crippled in it), (1, 2) × 19 | 8 **0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0** |
| 4 | (1, 2) × 20 | 2 7 8 3 3 1 9 5 7 2 5 4 13 6 7 3 3 9 9 5 |

99 of 100 games came up with RL = 1, Princess = 2. The one swapped game put "2" in the
broken-enemy set, and Princess's unit was id 2 in each of the 19 games that followed: 0 physical
attacks in all 19 (5.64 a game in the other 80, none of them zero). The RL side won 14 of those 19
(74 %) against 23 of the other 80 (29 %). A second case in a seeded run went the other way round
(RL = 1 crippled in games 1–3, ids swapped in game 4 so Princess's unit was 1: no kick from game 4
on). No prediction failed in 124 games.

Why the runs end: the outcome-parity lanes that came back on (`0 0 0 0 0T 8 9 12`) did so after a
game that ran to the round cap, which goes through `destroyAll()` and builds a new Princess.

### 2. The same memory also changes her firing and movement

`tests/test_princess_reset.py` (new, `integration`): game 1 shows Princess a Trebuchet with every
weapon destroyed (crippled) that never attacks, ended by forfeit (the VICTORY path); game 2 is a
pristine Trebuchet standing next to her that never attacks.

| build | game 2: Princess's weapon hits in 5 rounds, units deployed adjacent |
|---|---|
| `adf8f69edb` (one Princess per JVM) | **0**: the test fails |
| `98da86c89a` (new Princess per game) | > 0: passes |

So before the fix, the game after the first one in which the RL unit was crippled started with
Princess treating it as a withdrawing unit: no weapon fire, and her path ranker leaves it out of
the enemies she positions against, until it attacked her. That attack marked the RL player
dishonored (`HonorUtil.dishonoredEnemies`, also never cleared), which switched the honor rule off
for the rest of the JVM: from then on she no longer paused her fire when the RL unit became
crippled, as a fresh Princess does for a round. (In game 1 of the test she kicks the crippled unit
while holding her weapons: the physical-attack check is the one that looks at the attacker's id, so
honor never applied to kicks.)

Seeded panel (`rngSeed` 100 + lane, same policy seed per lane; round of first difference from the
lane's first fresh-JVM game; `=` identical to it):

| | fresh JVMs | reused JVM, games in order |
|---|---|---|
| before, lane 0 | = = = | 9 2 6 6 8 2 3 2 |
| before, lane 1 | = = 10 | 10 1 10 10 10 14 3 11 |
| before, lane 2 | = 4 4 | 4 4 4 3 3 2 2 3 |
| after, lane 0 | = 7 4 7 4 | 7 4 6 8 7 7 7 8 8 4 |
| after, lane 1 | = 10 = = 10 | 10 10 10 = = = 10 = 10 = |
| after, lane 2 | = 4 6 11 = | = 10 12 11 4 12 = 4 = 4 |
| after, lane 3 | = 5 5 5 3 | 5 5 5 5 5 5 = 5 5 5 |
| after, lane 4 | = 3 4 4 11 | 4 8 8 9 8 9 4 8 8 4 |

A seeded game against the real Princess is not reproducible from one JVM to the next (known:
`megamek_gym/sim/CLAUDE.md`, "single-bot traces differ run to run even at a fixed seed"), so the
"identical to a fresh JVM" form of the decision rule cannot be applied: fresh JVMs on one seed agree
with each other in 8 of 25 games and split into two or three variants from round 3–11. What can be
read: before the fix 11 of 24 reused-JVM games had left the fresh game by round 3 and 6 by round 2
(Princess's opening moves differ); fresh repeats never differ before round 3 (2 of 23 at round 3).
After it the reused games fall on the same variants and rounds as the fresh ones (earliest round 4;
9 of 50 identical against 3 of 20 fresh repeats).

### 3. After the fix: reused JVM against a new JVM per game

Unit ids were (1, 2) in every game played on the fixed build (700 games, both arms of the panel included). First check, 5 JVMs × 20
Preta games through the reset: 5.72 physical attacks a game, 2 isolated zero games in 100, no run.

Unseeded panel, 150 games per arm, same policy seeds, megamek `98da86c89a`
(`outcome_parity.py`'s scalars plus kick and first-damage counts; z = Welch / two-proportion):

| | Preta fresh | Preta reused | z | Trebuchet fresh | Trebuchet reused | z |
|---|---|---|---|---|---|---|
| RL WIN % | 35.3 | 30.7 | 0.86 | 41.3 | 48.7 | −1.28 |
| RL LOSS % | 62.7 | 66.7 | −0.72 | 54.7 | 47.3 | 1.27 |
| DRAW % | 2.0 | 2.7 | −0.38 | 4.0 | 4.0 | 0.00 |
| rounds | 14.17 | 15.29 | −1.26 | 8.21 | 7.90 | 0.42 |
| fire range (mean) | 2.76 | 2.75 | 0.10 | 3.44 | 3.40 | 0.26 |
| RL damage per round | 9.21 | 9.34 | −0.25 | 11.75 | 11.35 | 0.53 |
| opponent damage per round | 5.41 | 5.26 | 0.38 | 10.58 | 10.80 | −0.29 |
| first round RL damaged | 2.73 | 2.79 | −0.51 | 2.83 | 2.67 | 1.19 |
| weapon hits per round | 1.14 | 1.10 | 0.67 | 3.20 | 3.27 | −0.38 |
| **Princess's physical attacks per game** | 6.02 | 6.33 | −0.66 | 1.45 | 1.30 | 0.78 |
| games with no physical attack % | 1.3 | 2.0 | −0.45 | 28.0 | 34.0 | −1.12 |

Over the whole panel (outcomes, every ending class, 30 scalars) no line reaches |z| = 2.5 in either
unit; the largest is 1.66 (Preta, RL gyro hits). Trebuchet kicks through the reset were 0.57–0.65 a
game before the fix against 1.31 with fresh JVMs (outcome parity); they are 1.30 now. The
reconnect path in `connectPrincess()` did not fire in these 290 resets.

### 4. What went through the affected path

Affected = Princess as the opponent **and** more than one game per JVM (2nd game onward, previous
games ended in VICTORY), from megamek `77ee542e33` (2026-03-21, `RLPrincess` introduced) to
`98da86c89a`.

| Path | JVM per game? | Affected | Action |
|---|---|---|---|
| `tests/sim_validation/collector.py` (`collect_game_trace`: every single-bot fixture in `conftest.py`, incl. `melee_trace`, `roll_log_trace`, `princess_dry_bin_trace`, the stochastic suite) | one `MegaMekEnv`, one `reset()`, `close()` | **no** | validation suite rerun after the fix: 93 passed |
| `tests/sim_validation/dual_collector.py` (`collect_dual_game_trace`, `collect_position_probes`: get-up, crit-state, ammo duels, template gaps) and `fire_plan.py` (fire-plan parity, 2,676 phases) | one `JavaProcess` per trace; no Princess mover (`opponentType=rl`); the RL side's fire-control proxy was already rebuilt per game | **no** | same rerun |
| `tests/test_val_deployment.py` | one JVM, one game | **no** | same rerun |
| `tests/test_smoke.py` / `tools/validation/smoke_test_*.py` (persistent reset, truncation, …) | several games per JVM | yes, but they assert the protocol (episodes complete, resets work), not what Princess does | integration suite rerun: 16 passed |
| `tests/test_outcome_parity.py::test_java_lane_plays_and_resets` | two games per JVM | as above (outcome is WIN / LOSS / DRAW, 203 hit points) | same rerun |
| Outcome parity `reading-clean/princess__*` (400 games per cell, reused JVMs) | no | **yes** | already replaced by `reading-cold/` (new JVM per game) in that entry; its `dual` cells have no Princess and stand |
| Outcome parity `first-reading/*__java.jsonl` | no | yes | already set aside there for another reason |
| Java-backend training / evaluation through `MegaMekEnv.reset()` (`train_ppo.py`, `eval.py`, `tools/analysis/diagnose_*.py`, `tools/bench/*` with `backend: java`) | no | **yes**: in any env whose JVM had seen the ids swap, Princess did not kick until a truncated game, a crash or a cold restart; every env after its first RL-crippled game ran with honor off | none: no number in BASELINES or in a concluded entry since the sim became the training backend (2026-03-26) is a multi-game Java statistic; the March Java-backend runs predate the log |

No validation test or fixture that counts or compares kicks or punches (`test_val_combat.py`
`TestPhysicalAttackRolls` on `melee_trace`, `test_roll_log.py`) reads a game played after a reset.

### 5. The fix

megamek `98da86c89a`, `RLGameRunner` only:

- `replacePrincess()` on the persistent path: the old client `die()`s in the lounge, the runner
  waits for the server to drop its player and connects a new `RLPrincess`. Everything she remembers
  goes with her (honor sets, `attackedWhileFleeing`, heat maps, morale, path-ranker and
  fire-control caches), not only the set that caused this.
- Units are added one at a time, RL unit first: entity ids are 1 and 2, 3, … in every game.
- Found while testing it: `sendPlayerInfo()` right after connecting can lose a race with the
  client's packet thread (a `ConcurrentModificationException` inside the send, logged and not
  thrown; the connection drops and the game used to start without the opponent's unit after a 5 s
  "Timed out waiting for entities" warning). Seen once in about 270 connects. The same race has
  always existed once per JVM on the first game. `connectPrincess()` now checks the settings on the
  server's copy and reconnects, and a unit that does not reach the server fails the game (CRASH
  terminal) instead of starting it.
- Cost: the reset goes from a median 150 ms to 225 ms under five concurrent lanes. JVM thread
  count does not grow (47 at game 13 against 52–56 during the first).
- Upstream is untouched. Two things there are worth knowing but are MegaMek's behaviour, which the
  sim's Princess should copy rather than correct: `PhysicalCalculator.getBestPhysical` passes the
  attacker's id to `isEnemyBroken` (so honor never stops a kick), and `calculatePhysicalTurn`
  swallows exceptions (not involved here).

## Conclusion

1. **Confirmed.** The cause is harness state: one `RLPrincess` per JVM instead of one per game.
   `HonorUtil.brokenEnemies` holds entity ids, ids restart each game and were assigned by a race;
   her kicks went off when her own unit's id was in the set and came back when the object was
   replaced. No exception.
2. **Wider than kicks.** The same set held the RL unit's usual id after the first game it was
   crippled in, so the next game opened with Princess not shooting at it; after that the RL player
   was dishonored for good. Every multi-game Java measurement of Princess before `98da86c89a` has
   both effects in it.
3. **Fixed in the harness**, pinned by `tests/test_princess_reset.py` (fails on the old build).
4. **The validation suite never saw it**: every pytest fixture starts a JVM per game. The only
   recorded numbers that did are the outcome-parity `reading-clean` Princess cells, already
   replaced by fresh-JVM collections.
5. **Prediction check.** Right: the id-collision rule for kicks (no miss in 124 games), the firing
   side effect. Wrong: the decision rule asked for seeded games identical between a reused and a
   fresh JVM; seeded Princess games are not identical between two fresh JVMs either, so the check
   became "same variants, same divergence rounds" plus an unseeded panel.

## Next steps

- Outcome parity's `princess` arm can go back to reused JVMs (three times the games per hour); a
  `--java-fresh-jvm` spot check stays as the reference.
- Why a seeded game against Princess is not reproducible across JVMs (two or three variants from
  round 3–11): a shared `Compute` RNG drawn from client and server threads, or legal-move order.
  Would make single-bot traces replayable; BACKLOG row.
- `tools/validation/validate_sim.py` still has a `statistical` tier importing the removed
  `tests/sim_validation/test_statistical.py`.
