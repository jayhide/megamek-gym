# Princess stops making physical attacks in a reused JVM: root cause and harness fix

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `0d4aa63` (entry), megamek `e860de8d54` (main checkout), reference build `adf8f69edb` (`megamek-wt-parity`)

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
