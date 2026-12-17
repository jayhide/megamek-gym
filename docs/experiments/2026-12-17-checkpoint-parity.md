# Checkpoint parity: a trained policy against the real Java Princess

> **Bottom line** — *Checkpoint parity: a trained policy against the real Java Princess* · kind `validation` · verdict `measured`
> **Q:** Does a trained checkpoint win as often against Java's Princess as against the sim's, from the same starts with the same input code?
> **A:** Pilot, Trebuchet Desert: Java 82.0 % win (100 games) vs sim 83.8 % (1,000), z -0.45; every move matched exactly. Agrees within +-7 points; 3 points needs ~1,700 Java games a cell (~4 JVM-hours).

Date: 2026-12-17 · Status: pilot concluded; full measurement proposed (T-083)
Git: megamek-gym `d56bd59` (rule and tool, committed before the first Java game; both arms ran on it, sim tree = master `7b0141d`); megamek `6463b6e96d` (the sibling checkout's `main`, compiled classes as they stand)

## Hypothesis

Outcome parity ([2026-11-25](2026-11-25-outcome-parity.md)) compares the backends under scripted
policies; the scoreboard reports trained ones. A policy trained in the sim may lean on whatever the
sim gets wrong (a Princess decision, a fire-control choice, a legal move Java lacks), and a scripted
policy would not find those. T-083: play a checkpoint against the real Java Princess.

**Prediction:** the pilot checkpoint wins less often in Java than in the sim, by up to 5 points
(Princess's moves are exact against stored Java decisions on boards without water, bridges or
buildings; what is left is fire control, the dice of whole games and the moves the RL list has
that Java's does not), so the pilot reads as "agrees within its resolution" (about +-7 points).

## Method

**Inputs from Java's observation.** At every decision of the RL unit the policy's input is built by
the sim's own observation code: the Java observation is rebuilt as a sim `Game`
(`tests/sim_validation/policy_inputs.py`, on `reconstruct.reconstruct_unit`), `Game._build_observation`
lists the sim's legal moves and encodes every block of the checkpoint (base features, board
channels, reach, known reply), and the greedy (hex, facing) is sent as the Java move with that end
state: the env's own rule (`build_hex_move_lookup`: walk beats run, a jump only when safer) applied
to Java's list; the end state (hex, facing, prone, jump, MP used, hexes moved) is compared with the
sim move's, and a key Java lacks falls back as the env does (`resolve_spatial_move`). Every decision
logs `exact` / `end_state` (same key, other end state) / `fallback`.

What Java's observation does not carry and the rebuild reads from elsewhere
(`policy_inputs.NOT_IN_JAVA_OBS`): the opponent's get-up attempts and a fall this round (roll log:
`psrs` after the round's initiative record), a limb blown off this phase (roll log `crits`
`<LOC>_blown_off`), jump jets lost (critical-slot table) and hit this phase (`mp_jump`), a location
lost this phase (armor sentinel ARMOR_DOOMED). Not in Java's record and not read by any input of
the pilot checkpoint: the env's contact counter (`contact_counter_channel`, off), Princess's heat
maps / morale / posture (her own decision and the reply oracle only), the round log, the RNG.
Java's turn order (`rl_moves_first`), the enemy's previous-round state, ammunition per bin, pilot
state and the RL unit's MP used are in its record.

**Continued turns.** After a mid-move fall Java gives the RL unit a further movement turn
(`mp_used` > 0 at the decision; T-224); the sim never asks the policy there. The tool answers
without the policy: a unit that began the round prone and fell getting up tries again in place
(the sim retries the get-up while MP remains), any other unit stays down. Logged as `continued`.

**Arms.** One checkpoint, one pairing, a board without buildings, water or roads:
`cnn-mir-treb-desert-kzero-kn1216__9401` (Trebuchet mirror, Desert Mountain 2, reach + known reply
zero-fill, D-028 final; its eval at `f75a1c2`: 86.0 % win over 1,000 games). Sim arm: episodes
1..1,000 of eval's episode-streams seeding (`--seed 1`), the policy driven through the same
Java-format round trip (and each decision's rebuilt input compared with the live env's: it must be
bit-identical). Java arm: episodes 1..100 with the sim episode's start hexes as fixed coordinates
(Java picks the facings), one new JVM per game (a single-bot JVM's coordinates are fixed per
JVM), at most two at once, real Princess with her fire control, forced withdrawal off,
**auto-wake off**, 40 rounds. Tool: `tools/validation/checkpoint_parity.py`.

## Input check (stage 1, no JVM)

`tests/test_policy_inputs.py`:

- **Round trip on sim games**: every decision exported in Java's observation format (only the
  fields `ObservationBuilder` writes, its sentinels, a roll log reduced to what the rebuild reads),
  rebuilt and encoded: network input, masks and move lookup bit-identical to the live env's. Also
  run with the D-028 / reach checkpoints, greedy, on eval's first games: Trebuchet and Hunchback
  Desert kzero 100 games (970 / 1,217 decisions), Preta Woodland kzero 100 (1,406), Locust Woodland
  reach 100 (1,674), Jenner and UrbanMech Woodland reach 60 each (628 / 1,493): every input value,
  mask and greedy action identical. The rare this-phase damage states (a limb blown off, a side
  torso lost with its jets, a jet hit) are injected on a live decision and checked the same way.
- **Stored Java states** (`java_corpus_states.json.gz`, open boards: 288 move states): the rebuilt
  state's legal list, end states and odds against Java's own list. 35 differ, every one a state the
  corpus's own comparator (`corpus.compare_moves`) flags: the rebuild adds no difference of its own.
  On the full `6463b6e96d` top-up corpus (Desert 3,331 states, Woodland 3,495) 107 and 102 differ,
  all flagged by the comparator too: a different path to the same (hex, facing) with other MP
  (T-722), get-up-and-turn moves of a prone unit with reduced MP, sim-only jumps (Jenner).
- The Java record itself is not the network's input: Java writes ARMOR_DESTROYED (-3) where the
  sim's record has 0 and lists weapons in its own order; the rebuilt sim record is what is encoded.

## Pilot decision rule (written before the first Java game)

Java arm 100 games, sim arm 1,000, same start distribution (the Java games use sim episodes 1..100).

1. **Valid reading**: at least 95 % of policy decisions sent `exact`; no `fallback` without a named
   cause. Otherwise the Java games did not play the policy and the reading is void (the gap
   becomes a T- line and is fixed before any count).
2. **"The sim misrepresents the policy"**: the Java win share differs from the sim's by more than
   2 standard errors of the difference (two-proportion; about 7 points at 86 %), or the loss share
   does, or the mean rounds do (Welch).
3. **"Agrees within the pilot's resolution"**: all three within 2 SE. The full measurement then
   sizes a smaller gap.
4. Damage dealt / taken are reported, not decisive.

## Results

Records: `runs/outcome_parity/checkpoint-parity-1217-treb-desert/` (`sim.jsonl`, `java.jsonl`,
`java_games/<k>.json.gz` with every Java observation and per-decision check, `meta.json`,
`eval_same_tree.json`). Both arms on `d56bd59`, megamek `6463b6e96d`.

| arm | games | win | loss | draw | rounds | damage dealt | damage taken |
|---|---|---|---|---|---|---|---|
| Java | 100 | 82.0 +- 3.8 | 15.0 +- 3.6 | 3.0 +- 1.7 | 10.0 +- 0.5 | 127.3 +- 3.5 | 44.7 +- 3.6 |
| sim, all | 1,000 | 83.8 +- 1.2 | 11.2 +- 1.0 | 5.0 +- 0.7 | 10.1 +- 0.2 | 128.6 +- 1.1 | 42.4 +- 1.0 |
| sim, the Java games' starts | 100 | 86.0 +- 3.5 | 9.0 +- 2.9 | 5.0 +- 2.2 | 9.7 +- 0.6 | 129.2 +- 3.4 | 42.5 +- 3.2 |

Java - sim (all): win -1.8 (z -0.45), loss +3.8 (z +1.02), draw -2.0 (z -1.09), rounds -0.1
(z -0.15), damage dealt -1.4, taken +2.3 (z +0.62; unpooled SEs). Same outcome as the sim game
from the same start in 74 of 100 (the dice differ, and so do the facings: below).

**Decision rule: valid reading, agrees within the pilot's resolution.** 999 policy decisions,
999 sent `exact` (the sim's chosen move and Java's move for that key have the same end state),
0 `end_state`, 0 `fallback`; no mask, odds or MP difference on any decision. 6 decisions had another
(hex, facing) whose end state differs (T-881, never chosen). 1 continued turn (game 79 round 7,
Java's list held one move). Win, loss and rounds all within 2 SE. The prediction (Java lower by up
to 5) holds in sign for the win share; the pilot cannot tell -1.8 from 0.

**The sim arm is the eval.** `eval.py --deterministic --seed 1` on the same tree
(`eval_same_tree.json`, 83.8 %) gives the same outcome in all 1,000 episodes as the round-trip
driver (8 lengths differ by one: eval counts decisions, the tool rounds, in games the opponent's
opening move ended). The checkpoint's own eval at `f75a1c2` read 86.0 %; between the two trees the
reply planes changed (T-780) and the long-range target modifier; 623 of 1,000 games identical.

Deviations:
- **One game replayed after a tool error.** Game 20's first attempt raised in the tool: the
  opponent was gone from Java's observation mid-round (most likely destroyed by a fall in its own
  move; Java plays the round out and asks the RL unit, the sim ends the game there, T-012) and the
  known-reply block reads `game.opp_unit`. The game was replayed from the same start (a LOSS); the
  aborted one was most likely a win, so the Java win share is 82-83. The tool now stores a failed game's
  decisions and, since T-012 (the sim asks the RL unit there too), lets the policy answer such a turn from the
  rebuilt decision with the dead enemy added (`no_enemy`; `policy_inputs.with_destroyed_enemies`,
  [T-012 entry](2026-12-17-t012-round-end.md)).
- **Facings.** Java's harness deploys the RL unit facing the board centre and Princess facing the
  enemy if it is already deployed, else the centre; the sim turns each unit to the other. 28 of 100
  Java games started with another RL facing, 7 of the 51 where Princess's facing was seen before
  her move (T-880). The starts' hexes are the sim's in all 100.
- Java games: 9 s each (1 s of JVM start), 383 games per JVM-hour, two JVMs at once.

## What the full measurement needs

Games per cell: at a sim share near 84 % a Java game's outcome has variance 0.134; with 4,000 sim
games per cell (SE 0.6), a 3-point gap at 2 SE (50 % power) needs ~700 Java games, at 80 % power
(2.8 SE) ~1,700. Pairing by start does not help (a 26 % discordant rate is worse than an unpaired
sim arm of thousands). Cost: ~1,700 / 383 = 4.4 JVM-hours for a 10-round cell; proportional to
game length (Locust, UrbanMech, Hunchback cells run 15-25 rounds: up to ~10 JVM-hours). With 4
JVMs that is 1-3 hours a cell, no training.

Recommended cells (open boards only, where Princess and the move lists are exact; BattleForce 2
has water and a bridge, T-681, Downtown buildings): Trebuchet Desert kzero (this cell, extended),
Hunchback Desert kzero, Preta Woodland kzero (AMS, double sinks), Jenner Woodland reach (jumps: the
RL list has sim-only jumps in the corpus), Locust Woodland and UrbanMech Woodland (longest games,
the most turns for a policy to lean on a sim difference). Settle T-880 first, or have the Java arm
set the sim's facings, so that every Java game starts as its sim game does.
