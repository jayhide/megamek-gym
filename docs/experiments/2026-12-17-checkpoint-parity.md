# Checkpoint parity: a trained policy against the real Java Princess

> **Bottom line** — *Checkpoint parity: a trained policy against the real Java Princess* · kind `validation` · verdict `in-progress`
> **Q:** Does a trained checkpoint win as often against Java's Princess as against the sim's, from the same starts with the same input code?
> **A:** Running.

Date: 2026-12-17 · Status: in-progress
Git: megamek-gym branch `t083-checkpoint-parity` off `7b0141d`; megamek `6463b6e96d` (the sibling checkout's `main`, compiled classes as they stand)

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

Running.
