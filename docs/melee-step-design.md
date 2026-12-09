# Learned melee: the physical decision step (design)

Date: 2026-12-03 · Status: **Draft — open design, no decisions taken beyond those listed**
Git: megamek-gym master `f2de160` (read only; no code changed, no training, no eval). Line
references are to that commit and to megamek `main` as checked out beside it.

This document lays out how the RL agent could choose its own kicks and punches in a decision step
of its own after movement. It is ML-logic design: every open question is the user's to decide and
is written as options with trade-offs. Where the author has a view it is marked **author's lean**,
kept apart from the options, with its reason; it is not a recommendation that has been checked.
Section 9 (plumbing) is facts, not options.

## 0. Decided already (not reopened here)

- **Melee before firing control** (user, 2026-12-01; `CLAUDE.md` Future Goals 1 and 2).
- **The agent gets the choice to melee as a separate decision step after movement**, not as heads
  on the move action (user, 2026-12-01; option B / C of
  [the scope entry](experiments/2026-12-01-fire-and-melee-scope.md) section 4, not option A).
- **Charge and DFA are out of scope** (deferred in `CLAUDE.md`).
- **Princess's physical rule for the RL unit (`rl_physical: princess`, automatic melee) is a
  comparison / baseline arm only, never the recipe** (user, 2026-12-03). The reason: the project
  trains a model that plays the game; it should discover strategies from the combination of its
  options, not copy a heuristic.
- **The learned-melee ceiling probe does not argue against the learned step.**
  [2026-12-02-learned-melee-ceiling.md](experiments/2026-12-02-learned-melee-ceiling.md) measured
  a rollout search over the RL unit's physical options against the automatic rule *with frozen
  movers trained without melee*: search − rule −1.1 ± 0.5 pooled over seven cells. That bounds a
  one-step choice bolted onto a mover that never learned to use it. It says nothing about a mover
  trained together with its own melee choice (closing, facing for the kick, avoiding adjacency
  when the exchange is bad), which is what this step is for. Wherever the probe is cited below,
  that limit applies.

## 1. What exists and what the evidence says

### The round today (sim)

`Game.step(action, fire_target)` (`megamek_gym/sim/game.py:338`) plays one whole round per agent
decision: movement in initiative order (or only the RL unit when the opponents already moved in
`_open_round`, game.py:465), movement-end rolls, the firing phase (`_resolve_firing`,
`game_combat.py:238`: every plan declared on the state the phase starts with, then resolved; the
phase's pending piloting rolls resolved at its end), the physical phase (`_resolve_physical`,
game_combat.py:359), heat, the end check, the end phase, the next initiative and the next round up
to the RL unit's movement turn. The env (`MegaMekSimEnv.step`, `sim/env.py:523`) wraps exactly one
`Game.step` per `env.step`.

In `_resolve_physical` only the opponents declare: each standing, active opponent takes
`melee.select_best_physical` (melee.py:687, the port of Java `PhysicalCalculator.getBestPhysicalAttack`)
on the state after the fire; every declared attack gets its to-hit number, damage and to-hit roll
(`declare_physical_attack`, melee.py:752) before any resolves (`resolve_declared_attack`); then the
20+ damage rolls and every pending piloting roll. `select_best_physical` draws no dice.

`melee.physical_options` (melee.py:620) already enumerates what the RL unit could do: left punch,
right punch, both punches, left kick, right kick, each with its to-hit number(s), Princess's score
and `plain_expected_damage` (P(hit) × damage), legality from `can_kick` / `can_punch` (adjacent,
forward arc / arm arc of the declared torso twist, elevation window, no weapon fired from that arm
this turn — `arms_fired` is in every volley result, firing.py:1196 — no flipped arms, working
limbs). `tools/analysis/melee_variants.py` injects an RL attack through a tool-level patch of
`_resolve_physical` and, for its `search` arm, clones the game inside the phase and finishes the
round with `finish_round` (the tail of `Game.step` after the physical phase, pinned to it by
`tests/test_melee_variants.py`). That function is the closest thing in the tree to the "resume
after the physical decision" half of a split round.

### Java

`RLBotClient.calculatePhysicalTurn` returns null (RLBotClient.java:1453-1456): the RL side never
attacks physically on the Java backend either. Two Java facts matter for the turn structure:

- **Who gets a physical turn.** With `skip_ineligible_physical` on (default true,
  BasicGameOptions.java:47), a mek gets a physical turn only if it is active, did not sprint, and
  `Compute.canPhysicalTarget` holds for some enemy at distance ≤ 1 (`Entity.isEligibleForPhysical`,
  Entity.java:10876 onward). So "a physical step only when an attack is legal" is Java's own turn
  structure. Java's test is broader than the sim's five options (it includes attacks the sim does
  not port, e.g. push); a step offered on Java's rule could have no sim option but "none".
- **What the later declarer sees.** With `simultaneous_physical` off (default false,
  GameOptions.java:320; RLGameRunner does not set it), the server sends each declared attack to
  every player as it is declared (TWGameManager.java:10005-10018, `GamePhase.isSimultaneous`,
  GamePhase.java:231-236). The side that won initiative declares its physical attacks after the
  loser's, *knowing* them. Read in the source, not run; whether Princess's
  `getBestPhysicalAttack` reads other units' declarations was not checked (the sim's port does
  not, and matches Java on 180 games, `test_princess_melee.py`).

### Evidence on adjacency and options (frozen movers, eval only)

From the scope entry section 3 (frozen `sb1129__9401` movers, 500 games per cell) and the ceiling
probe's records (frozen movers, 400 games per cell, `search` arm):

| Cell | adjacent rounds / game | RL attack available on the rule / game | Princess attacks / game | `nophys` ΔW (what her melee costs) | `rlphys` ΔW | rounds / game (ceiling records) | physical decisions / game (ceiling records) | share of rounds with a physical decision |
|---|---|---|---|---|---|---|---|---|
| Locust Woodland | 5.43 | 1.23 | 3.91 | +14.8 | +0.0 | 12.4 | 1.14 | 9 % |
| Locust Grasslands N/S | 4.39 | 1.83 | 2.76 | +7.2 | +1.4 | 16.4 | 1.66 | 10 % |
| Locust Grasslands E/W | 4.48 | 1.79 | 2.54 | +4.8 | −0.4 | — | — | — |
| Jenner Woodland | 4.22 | 1.15 | 1.84 | +10.2 | +2.0 | 8.7 | 1.06 | 12 % |
| UrbanMech Woodland | 3.56 | 1.06 | 2.18 | +8.0 | +4.8 | 13.7 | 0.89 | 7 % |
| UrbanMech Grasslands E/W | 2.94 | 1.30 | 1.94 | +2.8 | +5.6 | 17.1 | 1.01 | 6 % |
| UrbanMech Grasslands N/S | 2.74 | 1.07 | 1.67 | +3.8 | +5.6 | — | — | — |
| Jenner Grasslands E/W | 2.41 | 1.41 | 1.41 | +9.2 | +4.2 | 13.1 | 1.25 | 10 % |
| Preta Woodland | 1.45 | 0.72 | 1.36 | +5.0 | +0.4 | 20.0 | 0.73 | 4 % |
| Desert Mountain 2 (all units) | 0.2–5.2 | ≤ 0.24 | ≤ 0.55 | −0.6 … +2.4 | −1.0 … +2.0 | — | — | — |
| Preta vs Hunchback (Preta side) | 0.03 | 0.00 | 0.03 | +0.0 | +0.0 | — | — | — |

"Physical decisions" in the ceiling records are physical phases in which the RL unit was standing
and active with at least one option whose to-hit number is ≤ 12 (`rl_options`); "share of rounds"
is decisions / rounds, computed for this document from the probe's stored records (session
scratchpad, not checked in). Under these movers a physical step would be **4–12 % of the agent's
decisions** on the cells where melee matters, about one per game. A mover co-trained with melee
can change both numbers in either direction.

What the evidence supports: Princess's melee costs the RL side +4.0 wins over all 24 mirror cells
(up to +14.8), through an asymmetry — she attacks in ~0.5 of adjacent rounds, the frozen RL unit
could in ~0.21–0.42 of them, because it ends adjacent without her in its forward arc. The
automatic rule gains +3.5 ± 0.8 pooled on the ceiling probe's seven cells. What it does not
measure: what a mover trained with its own melee choice does with adjacency and facing (section 0).

## 2. Turn structure in the env

### 2.1 When a physical step is exposed

| Option | What | For | Against |
|---|---|---|---|
| **T1. Only when an attack is legal** | `env.step(move)` returns a physical-step observation only when, after the fire, the RL unit has at least one physical option; otherwise it plays the round through as today | Java's own turn rule (`skip_ineligible_physical`); no decisions without a choice (no wasted samples, no extra discounting); games without adjacency are step-for-step today's games | variable decisions per round; the step's existence carries information the critic must handle (rounds with a step are adjacency rounds); the definition of "legal" must be pinned (sim options vs Java's broader eligibility) |
| **T2. Always, every round** | a physical step every round; "none" is the only option when nothing is legal | fixed two decisions per round: simplest GAE / discount / `time_cost` arithmetic; buffer positions alternate predictably | ~90 % of physical steps are forced "none": half the buffer carries no choice, rollouts are ~2× as long in decisions per game, the trainer must skip their log-probs; not Java's structure |
| **T3. Only when an attack is legal *and* the choice is not trivial** | as T1, but skip the step when every option has P(hit) = 0 (to-hit > 12) — the ceiling probe's `rl_options` filter | a sure miss is dominated by "none" (it costs a piloting roll on a kick), so nothing is lost | one more rule-derived filter between the agent and the rules (it is a rules fact, not a heuristic, but the user may prefer the agent to learn even that) |

Sub-question for T1 / T3: the step is decided after the fire resolves, so a unit that falls in the
firing phase (20+ damage, a gyro hit) or is shut down / unconscious gets no step that round, as in
Java (`isActive()`; prone units cannot kick or punch).

**Author's lean:** T1 with T3's filter. Reason: it is Java's turn rule, keeps the step count at the
4–12 % the records show, and the extra filter only removes options that cannot hit.

### 2.2 What the observation is at the physical step

The step is taken after both units moved and the firing phase resolved (its damage, criticals,
heat added, falls from its piloting rolls). Everything below is a rules fact or something that
happened in play, so all of it is allowed by the Project Goal's design rule. Options for what to
put in front of the agent:

| Option | Content | For | Against |
|---|---|---|---|
| **O1. The ordinary observation, recomputed on the post-fire state, + a phase flag + an options block** | base features (units' armor / internal / heat / prone / weapons destroyed / crits after the fire), board channels on the current hexes, plus per-option features (section 3.2) | one observation format; the encoder already reads post-fire damage and prone state the same way it reads start-of-round state | the per-destination channels (13–28, the reach / reply blocks) describe *moves*, which no longer exist: they are zero or stale at this step and the encoder has to learn to ignore them |
| **O2. O1 with the movement-only blocks zeroed** | as O1, the per-destination channels and the reach / predicted-reply blocks set to 0 at physical steps | no stale or wasted features; skips the reach enumeration and the predictor's forward pass at the physical step (cost) | the encoder's input distribution has two modes keyed on the flag |
| **O3. A small separate observation** | only what the physical choice needs: per-option features, both units' scalar state, the fire's result this round | small, fast, cannot be confused with a move observation | the env's observation space is one fixed `Box` (`env.py:392`), so a separate observation means either padding into the same vector or a dict / tuple space (vector env, buffer and every tool change); loses the board context (woods at the target hex, elevation) unless added back |

Items to decide inside any of these:
- **The fire's result this round** (damage dealt / taken per location, who fell): the unit blocks
  already carry the post-fire armor and prone state; whether to add *this round's* delta
  explicitly.
- **The opponent's physical options against the RL unit** (her kick / punch legality and to-hit
  this phase): rules facts, symmetric with the agent's own options, valid against any opponent.
- **The opponent's declared physical attack when she declared first.** In Java the initiative
  winner sees the loser's declaration before declaring (section 1). In rounds where the RL unit won
  initiative, the RL decision could see what Princess has declared; in rounds it lost, it declares
  first and she sees it (the sim's Princess ignores it either way). Options: (a) expose it when
  Java would (correct information, an asymmetry the agent can use); (b) never expose it (both
  sides decide on the same state: simpler and symmetric for self-play, but less than Java shows);
  (c) expose her *options* only (O-item above). Princess's choice is a function of the state, so
  (a) reveals what she *did*, not her procedure: it passes the design rule as "what actually
  happened in play".
- **Pending piloting rolls**: the RL unit's own 20+ damage roll from the fire is already resolved
  at the end of the firing phase in the sim (`damage_falls`, game_combat.py:355); none is pending
  at the physical step, so nothing to add.

**Author's lean:** O2 + per-option block + the opponent's options; expose her declared attack only
when Java would (a). Reason: O2 keeps one observation path and cost, the zeroed blocks remove
stale inputs, and (a) is what the Java game shows the same player.

### 2.3 Telling the two step kinds apart

| Option | How | For | Against |
|---|---|---|---|
| **K1. A phase flag feature** (one base feature, or a constant board channel) | the network reads the flag; the trainer reads the step kind from `info` / the mask | minimal; the shared encoder and critic see the kind | a single bit must switch the critic between two value scales (start of round vs mid-round) |
| **K2. Separate heads by kind** | the env says the kind; the agent routes each row to the move heads or the physical head | each head trains only on its own rows; log-probs never mix | still needs K1 (or an equivalent) for a shared critic; the agent's forward must handle a batch of mixed kinds |
| **K3. Separate observations / networks per kind** | O3 + a separate network | no interference at all | two of everything: optimizer state, checkpoints, tooling |

These are not exclusive: K1 + K2 is the usual combination (one flag the critic reads, heads routed by
kind). The step kind must also be in `info` so the trainer and tools can route without reading the
observation.

### 2.4 When no attack is legal

Under T1 / T3 there is no step: `env.step(move)` plays the round to the next move decision, as
today. Under T2 the step exists with a mask allowing only "none", and the trainer must either
store it with log-prob 0 and no gradient, or drop it before GAE (which then is T1 by another
route). One edge to settle either way: a step whose only legal choice besides "none" is an attack
that the agent would always decline still counts as a decision (T1) — whether "only none and
sure misses" is skipped is T3.

## 3. Action representation

### 3.1 The action

| Option | What | For | Against |
|---|---|---|---|
| **A1. Fixed small discrete set** | `{none, left punch, right punch, both punches, left kick, right kick}` (6), masked to the legal options | the `mode_head` precedent (`agent.py:372-383`: 2 logits from the chosen hex's features + base features); trivial masking; log-prob and entropy as for any head | the options' meaning (to-hit, damage) must be fed as inputs, or the head learns "left kick" as an identity rather than "an attack at 7+ for 4 damage"; the set is mek-specific (forward compatibility, 3.3) |
| **A2. Candidate scoring** | the env lists the legal options (plus "none") as feature rows; a shared scorer gives each a logit; softmax over the list | the head learns *what an attack is worth* from its features, not its slot; the same scorer serves N targets (rows per target × option) and, later, fire-plan candidates (rows per plan); permutation-invariant | variable-length list padded to a maximum with a mask; a new network piece (small MLP over rows + context); slightly more plumbing in buffer and tools |
| **A3. A1 with per-slot features** | 6 fixed slots, each slot's logit from a small shared MLP over that slot's features + context | A2's "value from features" with A1's fixed shape | still fixed to one target and these six options |

Note on the ceiling probe's decision records (frozen movers, not a bound on co-training): of
3,095 decisions, 2,361 offered none / left kick / right kick (identical kicks on an undamaged
unit), most others none / one punch; both punches were legal in 19, all six in 8. In practice the
choice is mostly "kick or not", sometimes "which" (UrbanMech: kick vs right-arm punch; Preta:
punches).

### 3.2 What each option looks like as input

Per option, every item a rules fact the sim already computes (melee.py):
- legal (mask), and the to-hit number → P(hit) (`to_hit_probability`; both punches: two numbers);
- damage on a hit (`kick_damage` / `punch_damage`: tonnage, actuator damage, underwater);
- hit table (kick → legs table, punch → upper-body table; a prone target → full table) and the
  attack's side (front / side / rear) — or, more compactly, nothing (the head learns from damage);
- the attacker's own risk on a miss (kick: a piloting roll — its target number from the unit's
  base piloting target and modifiers → P(fall)); the target's piloting roll on a hit (kick);
- optionally Princess's own score for the option (`expected_damage` in `physical_options`):
  **this is her decision procedure's value**, not a rules fact; under the Project Goal's design
  rule it would be a diagnostic, not a feature. Listed so it is ruled out explicitly.

Encoding options: (i) a flat block appended to the base features (6 slots × ~6 values ≈ 36
floats, zero at move steps); (ii) a candidate list (A2: K rows × F features, padded); (iii) a
board channel at the target's hex (spatial, fits 1 vs N, but the CNN must carry it to the head).

### 3.3 Forward compatibility

- **Several targets (1 vs N, Future Goal 5).** A1 / A3 need a target dimension (target × option,
  `MAX_OPPONENTS + 1` wide, as `target_head` does for fire) or a target head then an option head;
  A2 adds rows. Only adjacent enemies are targets, so N stays tiny in practice.
- **The later fire step.** Firing is declared before the physical phase and constrains it (an arm
  that fired cannot punch; the twist fixes the punch arcs; flipped arms forbid punches). A fire
  step would come *before* the physical step in the same round, so the turn machinery must support
  more than one post-move step: a step-kind field (move / fire / physical), not a boolean. A2's
  candidate scorer is the shape the scope entry proposed for fire plans (option C); sharing it is
  possible but not required.
- **Self-play (Future Goal 4).** Both sides would take a physical step; Java's sequential
  declaration (the winner sees the loser's declaration) or simultaneous declaration (both on the
  same state) is a choice for that design; the step-kind field plus a "whose decision" field is the
  shape `docs/self-play-plan.md` would build on (its stepping model already interleaves two
  players' transitions in one stream).
- **The lance (Future Goal 6).** One physical step per own unit in physical turn order — the same
  machinery with a unit index.

**Author's lean:** A3 now (six fixed slots, each scored by one small MLP over its own features
and a context vector), with the step-kind field general enough for a fire step. Reason: fixed
shape keeps the buffer and tools simple, per-slot features avoid learning slots as identities,
and moving to A2 for 1 vs N is a local change in the head.

## 4. Network

### 4.1 Where the head sits

| Option | What | For | Against |
|---|---|---|---|
| **N1. Shared encoder + new head** | `SpatialHierarchicalAgent` gains a `phys_head` (only when the step is on, like `mode_head` / `target_head`), reading pooled or gathered CNN features + base features + the options block | the movement and melee decisions share a representation of the position; the physical step's gradient shapes the encoder toward adjacency / arc features the move heads can use (credit for setting up kicks, section 6) | the physical rows are 4–12 % of the batch: their gradient is small next to the move heads' and the critic's; the encoder's two input modes (2.2) |
| **N2. Separate small network** | an MLP on base features + options block (+ phase-specific context), own parameters | no interference either way; trains fast on its few rows | learns nothing shared with movement; the move heads get no representation help from melee; two parameter groups to clip / schedule |
| **N3. Shared encoder, stop-gradient into it from the physical head** | N1 with the head on detached features | the head reads the encoder's position features without perturbing them | gives up the representation coupling N1 is for |

What the head should read, whatever the option (the geometry it needs is mostly already in the
options block): features at the RL unit's hex and at the target's hex (gathered as the facing head
gathers at the chosen hex), base features (both units' damage, heat, prone, crits), the options
block, and — if 2.2 (a) is taken — the opponent's declared attack.

### 4.2 Value function

| Option | What | For | Against |
|---|---|---|---|
| **V1. One critic for both kinds** (reads the phase flag) | today's critic (pooled CNN + base → MLP) | one value scale per state; GAE across kinds is consistent by construction | V(mid-round, after the fire) and V(start of round) are different quantities; the critic must split on one bit; the physical rows are few |
| **V2. Phase-conditioned critic** | one trunk, a value output per step kind (selected by kind) | each kind gets its own output layer; the trunk is shared | the two outputs must stay consistent through GAE (move step bootstraps from the physical step's value); more to check |
| **V3. Separate critic for the physical step** | its own small value net (with N2) | full separation | its errors enter the move step's advantage through bootstrapping with nothing tying the two scales together |

Note from the record: the critic plateau (explained variance 0.3–0.46) was measured to be
transition noise, not capacity (`docs/experiments/2026-09-01-critic-head-probe.md`). A mid-round
value after the fire has less noise left in the round, which may help V1 / V2 rather than hurt.

**Author's lean:** N1 + V1 (flag read by the critic). Reason: the point of a learned step is the
coupling with movement, which N2 / N3 give up; V1 keeps GAE consistent without a second scale.

## 5. PPO and training mechanics

### 5.1 Variable decisions per round in a vector env

The trainer steps 38 `AsyncVectorEnv` envs in lockstep (`train_ppo.py:441`, SameStep autoreset);
each rollout slot `[step, env]` holds one decision. With T1 envs are at different kinds in the
same slot. Consequences (facts): the observation must keep one shape across kinds (2.2); every
mask the trainer stacks must be present at every step for every env (`info["action_mask"]` is
read as `np.array(info["action_mask"]["dest_mask"])`, train_ppo.py:706-711): the physical mask
present (all false) at move steps and the move masks present (all false) at physical steps; the
agent's forward runs both head paths on a mixed batch and selects per row; a row's log-prob and
entropy come only from its own kind's heads (a move row with an all-false physical mask must
contribute exactly 0, not a uniform-distribution log-prob, and vice versa); the action tensor
gains one column (move rows: dummy 0 there; physical rows: dummy hex / facing).

`total_timesteps` / `global_step` count decisions. Options: (a) keep counting decisions (melee
runs see 4–12 % fewer rounds for the same budget than a `base` run on the melee cells); (b) count
rounds (budget comparable to every existing run and BASELINES column; the trainer counts move
steps only); (c) count decisions and raise the budget for the melee arm by the measured share.

### 5.2 Discounting and GAE over mixed kinds

Today `gamma` (recipe 0.9) applies per step = per round, `gae_lambda` 0.95 (train_ppo.py:833-848).
With an extra decision in adjacency rounds:

| Option | What | For | Against |
|---|---|---|---|
| **G1. Per decision** | GAE unchanged; every step discounts by gamma | no trainer change | a round with a physical step discounts the future by gamma² (0.81 at the recipe's 0.9): the value of every state that leads to adjacency drops relative to one that does not — a bias against setting up melee that grows with every adjacent round, unrelated to whether melee is good |
| **G2. Per round** | the physical step's transition discounts by 1 (or the move step's does; one of the two per round discounts by gamma); stored as a per-step discount in the buffer | the objective is the same per-round objective as today; adjacency is not penalised by bookkeeping | a per-step `gamma_t` in GAE (a few lines; the episode-boundary logic stays); `gae_lambda` also per step (λ applied twice in an adjacency round: λ per decision or per round is a second, smaller version of the same question) |
| **G3. Per decision with gamma retuned** | G1 with a higher gamma | none specific | does not remove the asymmetry between rounds with and without a step |

**Author's lean:** G2, discount on the step that closes the round, λ per decision. Reason: G1's
bias is exactly in the direction (against adjacency) that would hide whether learned melee works.

### 5.3 Entropy, masking, normalisation, buffer

- **Entropy.** Today the per-sample entropy is the sum over the sample's heads, one `ent_coef`
  (0.05). A physical row's entropy is at most log 6 ≈ 1.8 (mostly log 2 or log 3: two or three
  legal options), a move row's several times larger. Options: (a) one coefficient, summed as
  today; (b) a per-head coefficient (`phys_ent_coef`); (c) entropy normalised by log(number of
  legal options) per head. Risk either way: the physical head collapses early on a few hundred
  samples, or stays near uniform (kicking at bad odds half the time) while movement trains.
- **Advantage normalisation** is per minibatch over all rows (train_ppo.py:155). Physical rows'
  advantages have their own scale (a kick's outcome inside one round). Options: as today (mixed),
  or per kind within the minibatch.
- **Masking**: the physical mask is the legal option set (2.1); "none" is always legal when the
  step exists.
- **Buffer layout**: options (i) one buffer, extra columns (kind, physical action, physical mask,
  per-step discount) — minimal change, the minibatch shuffle mixes kinds; (ii) per-kind buffers
  with a shared GAE pass — cleaner losses, more code.
- **Minibatch composition**: with one buffer the physical rows are ~4–12 % of each minibatch at
  random; with 38 envs × 128 steps (4,864 rows per update, 4 minibatches) that is ~50–150
  physical rows per minibatch on the melee cells, ~0 on Desert Mountain 2.

### 5.4 Interaction with the auxiliary enemy head and the reply / reach blocks

Things that assume one step per round (facts, from the code):
- `aux_enemy_coef`: the env's target `_enemy_firing_hex` (env.py:587) reads the round-log entry of
  the round just played; under a split round that entry is written only when the round closes
  (after the physical step), so the move step's target must come from the post-movement snapshot
  instead, and physical rows get `aux_valid = 0`. The head reads the chosen destination
  (`action[:, 0]`), meaningless on physical rows.
- `predicted_reply_channels`: the env keeps the predictor's hex per destination of the last
  observation (`_pred_hex_by_dest`) and scores the hit on the next `step`; under a split round the
  hit must be scored on the move step, and the physical step must not overwrite the dict.
- `enemy_reach_channels` / `princess_reply_channels` / predicted reply: computed per observation
  from the RL legal-move list; at a physical step there is no list (blocks empty or zero; the
  cost of computing them there is wasted unless skipped, 2.2 O2).
- `RecordEpisodeStatistics` episode length counts decisions; `info["game_rounds"]` stays rounds.
- The trainer's per-episode logging, `charts/pred_reply_acc`, `n_legal_moves` / `n_destinations`
  statistics are per step; physical steps would add zeros unless filtered by kind.

## 6. Reward

### 6.1 Does anything change?

- **`reward_mode: actual`** (`DamageDelta`, reward.py:49): reads hit points, so physical damage
  already counts both ways. `LocationDestruction`, `PronePenalty` (a missed kick's fall, a kicked
  unit's fall) likewise read state.
- **`reward_mode: expected`** — **the current recipe** (e.g. `configs/scoreboard_retrain/
  jenner_woodland.yaml`: `reward_mode: expected`, `gamma: 0.9`): `ExpectedDamageReward`
  (reward.py:692) pays the RL unit's expected weapon damage minus the opponents' expected weapon
  damage **plus their expected melee** (`opp_melee_expected`, reward.py:762, computed in
  `_build_firing_report`, game_combat.py:170-186). There is **no RL melee term**: under the
  recipe an RL kick earns nothing dense, only through `LocationDestruction` and `WinLoss`
  (`PronePenalty` charges the RL unit's own falls; an opponent knocked down earns nothing
  directly), while a missed kick's fall is charged. Options:
  (a) add the mirror term for the RL unit's *chosen* attack (P(hit) × damage of the declared
  option, `plain_expected_damage`): dense, symmetric with the opponent's, but pays the expected
  value of an action the agent chose — any attack with P × damage > 0 looks positive unless the
  fall risk (paid only through `PronePenalty` 0.5 on an actual fall) balances it; (b) no dense
  term: melee is learned from outcomes only (sparse: about one decision per game); (c) pay the
  physical phase in actual damage even in expected mode (mixed modes); (d) add the mirror term
  for the attack the rule *would* have made — excluded: it is Princess's procedure.
  Sub-note: `opp_melee_expected` is computed on the state before the fire resolves, while her
  actual attack is chosen after it (a unit that fell in the fire does not kick); an RL mirror term
  computed at the physical step would be on the post-fire state. Recorded, not fixed.

### 6.2 How a step with no environment change is paid

Rewards are differences between consecutive "views" (`MegaMekSimEnv._reward_view`, env.py:569:
end-of-round states). With a split round, the move step's view would be the post-fire state and
the physical step's the end of the round. Options:

| Option | What | For | Against |
|---|---|---|---|
| **R1. Telescoping split** | move step paid from the previous round's end to the post-fire state; physical step from post-fire to round end; holding terms (`RangeAdvantage`, `Cover`) paid once per round, at the step that closes the round | the round's total reward is exactly today's; each step is paid for what happened after it (the physical phase's damage, falls, heat to the physical step) | every reward component must know which terms are "holding" and when the round closes; `PronePenalty` and other stateful components see an extra intermediate state (must not double-count) |
| **R2. All of the round on the move step, 0 on the physical step** | the physical step's reward is 0; its effect reaches the move step's return through the next round's reward | simplest; no reward component changes | the physical decision's own reward arrives one decision later (with G2 undiscounted, so only a variance cost); the move step's reward includes the physical outcome of a choice it did not make (only matters for its advantage through the critic) |
| **R3. All of the round on the physical step** when one exists | the move step is paid 0 in adjacency rounds | — | asymmetric: the move step's reward depends on whether a physical step follows |

Whatever is chosen: holding terms paid at both steps of an adjacency round would make adjacency
worth twice the holding reward (a bias toward ending adjacent, the opposite sign of G1's).

### 6.3 `time_cost`

`TimeCostReward` returns −1 per step (reward.py:103), documented as per round (`config.py`
comment: "per-decision (= per game round)"). Off in the recipe (0.0), on in some arms. Per
decision it would charge adjacency rounds twice (a bias against melee); per round (charged only on
the step that closes the round, or only on move steps) it keeps its meaning. **Author's lean:**
per round, on the move step. Reason: it keeps the existing meaning of the knob and is the
simplest.

**Author's lean for 6.1 / 6.2:** R1 for actual-mode components; for expected mode, decide (a) vs
(b) explicitly — the author has no lean between them: (a) is consistent with how Princess's melee
is already charged, (b) is the cleaner "learn from outcomes" position the 2026-12-03 rationale
points at.

## 7. Interaction with movement learning

How credit reaches the move decision: the move step's advantage contains γλ × the physical step's
TD error (G2: λ only), and the critic's V(physical state) carries what adjacency with the right
facing is worth once the physical head has learned to use it. A move that sets up a kick (end
adjacent, enemy in the forward arc, arms not needed for fire) gains value only after the physical
head attacks well from such states — the two heads learn together.

What could make it fail (each with what would show it):
- **Sparse states.** ~1 physical decision per game on the melee cells (4–12 % of decisions):
  over a 3M-decision run that is roughly 120k–360k physical samples on those cells, few on Desert
  Mountain 2. Enough samples overall; few *per kind of situation* (rear-arc kick, prone target,
  damaged leg). Shows as a physical head entropy that never falls, or one that collapses in the
  first updates.
- **A weak per-decision signal.** The ceiling probe found per-state value differences between
  options mostly below what 48 common-seed rollouts resolve (frozen movers). A learned head
  estimates them from single noisy returns; expect slow and noisy learning of *which* option,
  faster of *whether* (states where any attack is clearly good or bad).
- **Early random kicking teaches the mover to avoid adjacency.** An untrained physical head kicks
  about half the time; misses are piloting rolls (falls, `PronePenalty`, a prone unit kicked by
  Princess). If that makes adjacency look bad before the head learns, the mover avoids it and the
  physical step disappears from the data (a self-reinforcing collapse). Shows as falling
  adjacency per game and physical decisions per game early in training. Mitigations are options
  for the user: warm-start the mover from a trained checkpoint (the new head random); a head bias
  toward "none" at start; a short head-only phase; or accept it and measure.
- **Princess's kicks dominate adjacency.** She attacks in ~0.5 of adjacent rounds and her path
  ranker already prices the RL unit's kick (`princess_physical.py`): adjacency is a two-sided
  exchange. The mover may learn that *not* being adjacent is best (the `nophys` numbers say her
  melee is the costlier side today). That is a legitimate outcome, not a failure of the method;
  it would show as fewer adjacent rounds with no loss in win rate.
- **G1 / holding-reward biases** (5.2, 6.2) push adjacency down or up for bookkeeping reasons.
- **Facing at move time without the enemy's move** (rounds the RL unit moves first): the kick
  needs the enemy in the forward arc after *her* move. The reach block (`enemy_reach_channels`,
  recipe-on) gives where she *can* be; a "kick-possible-from-here" plane over her reachable set
  would be a rules-fact extension (not proposed here, listed as a possible later arm).

## 8. Evaluation and baselines

### 8.1 Arms that would read the result

| Arm | What | Exists? |
|---|---|---|
| `base` | the current recipe, RL unit never attacks (today's checkpoints, or retrained alongside) | yes |
| `rlphys` frozen | today's checkpoints + Princess's rule for the RL unit, eval only (`melee_variants.py --arms rlphys`) | yes (tool) |
| `rlphys` co-trained | the mover trained with the automatic rule for the RL unit | no: needs `rl_physical: princess` in the sim (not on master). With the step machinery in place this is the step answered by a fixed rule instead of the head — nearly free |
| learned step | the mover and the physical head trained together | this design |
| learned step, frozen head ablations (eval only) | the trained learned-step checkpoint with its physical decisions replaced by "never" / by the rule | free once the step exists (a policy override at the physical step) |

The ablations split the learned arm's gain into "the mover learned to use adjacency" and "the
head chose better than the rule from the same states".

### 8.2 Cells

Where adjacency is common (section 1 table): Locust Woodland (5.4 adjacent rounds / game, her
melee costs +14.8), Locust Grasslands N/S and E/W (~4.4), Jenner Woodland (4.2, +10.2), UrbanMech
Woodland (3.6), UrbanMech Grasslands N/S / E/W (~2.8, the rule's best cells +5.6), Jenner
Grasslands E/W (2.4, +9.2). Controls where melee should not matter: one Desert Mountain 2 cell and
Preta vs Hunchback (no adjacency): a change there is a side effect, not melee.

### 8.3 What "success" could mean (options, not a committed rule)

- (S1) learned > `base` by the usual per-cell threshold on the melee cells: melee as a learned
  action is worth having at all.
- (S2) learned ≥ `rlphys` co-trained: the learned choice is at least as good as the heuristic
  under the same training (needs the co-trained rule arm).
- (S3) learned > `rlphys` frozen: weaker (different movers), but needs no extra training.
- (S4) mechanism readings: RL attack available per adjacent round up from 0.21–0.42 toward
  Princess's 0.39–0.56 (the asymmetry closing); hit rate; falls per kick; adjacency per game.
- (S5) no regression on the control cells.
Which of these is the decision rule, and whether S2's extra arm is worth its box time, is open
(question 12).

## 9. Plumbing map (facts)

Effort is a rough estimate in working days for one implementer with tests, assuming the step is a
config switch that is off by default.

| Piece | What must change | Effort |
|---|---|---|
| `megamek_gym/sim/game.py`, `game_combat.py` | `Game.step` split: with the switch on, stop after the firing phase when the RL unit has a physical option, keep the round's state (move infos, firing results, phase snapshots) on the game, return a physical-step observation; a new entry (`step_physical(choice)`) declares the RL attack with the opponents' in physical turn order (initiative loser first; every choice made before any declaration's dice), resolves, then plays the rest of the round (the `finish_round` tail). `Game.clone` across the paused state (the oracle and search clone there). Opponent declarations unchanged (state-only). With the switch off the code path is today's | 3–4 |
| `megamek_gym/sim/melee.py` | none required (`physical_options` enumerates the options; the per-option fall probability on a miss may need a helper) | 0.5 |
| `megamek_gym/sim/env.py` | step kind in the obs dict and `info`; physical mask; observation block; `_reward_view` and reward split (6.2); aux target / pred-reply bookkeeping per kind (5.4); skip reach / reply computation at physical steps; `encode_game` / `move_index_for` for the physical step | 2–3 |
| `megamek_gym/observation.py` | phase flag and options block (layout: a non-board tail changes `SpatialHierarchicalAgent._split_obs`, which assumes `[base | board]`); `compute_obs_size_spatial` | 1 |
| `megamek_gym/reward.py` | holding terms once per round; `TimeCost` per round; expected-mode RL melee term if chosen; stateful components across the intermediate view | 1–2 |
| `megamek_gym/config.py` | the switch (e.g. `rl_physical: none | princess | learned`, one field serving the rule arm too), validation (CNN, sim), possible `phys_ent_coef`; no `LEGACY_DEFAULTS` entry needed if the default is off | 0.5 |
| `megamek_gym/agent.py` | `phys_head` (built only with the switch, so old checkpoints load), mixed-kind `get_action_and_value` / `greedy_action` / `top_k_actions` / `select_action_greedy`, `spatial_agent_kwargs` | 2 |
| `train_ppo.py` | kind / physical action / physical mask / per-step discount columns in the buffer; GAE with `gamma_t`; per-kind log-prob and entropy; logging per kind (physical decisions, attack rate, falls); budget accounting (5.1) | 2–3 |
| `eval.py` | step loop answers physical steps (greedy / sampled); records attack / hit / fall counts | 0.5 |
| `tools/viewer/training_inspector.py` (+ page template, UI tests) | record and show physical steps (options, mask, distribution, value), keep the bit-exact replay and log-prob checks across kinds | 1.5–2 |
| `tools/viewer/game_viewer.py`, `tools/viewer/game_gif.py` | `play_game` answers physical steps; optional kick / punch marker in the GIF (physical results already in the round log) | 0.5–1 |
| `tools/analysis/mirror_draw_diagnosis.py` | step loop; RL physical damage already read from `physical_results` by attacker id | 0.5 |
| `megamek_gym/oracle.py`, `search_oracle.py` | rollouts answer physical steps with the policy; a decision record per kind; optionally physical candidates scored by rollouts (the ceiling probe's search as an oracle mode) | 2 |
| ~~`megamek_gym/bc.py`, `oracle_replay.py`, `train_bc.py`~~ | removed 2026-12-06 (architecture-trim batch 8): nothing to carry | 0 |
| `tools/validation/game_hash.py` | with the switch off nothing may change: same observation shape, **no new `action_mask` keys** (the digest folds every mask key, game_hash.py:325-326), same round log; every existing reference must replay IDENTICAL in both pathfinder forms. With the switch on: new reference cells (random legal physical choices) recorded once the behaviour is intended | 0.5 + 0.5 |
| `tools/analysis/melee_variants.py` | can keep its patch; or move its injection onto the step (the `rlphys` and `search` arms become policies at the physical step) | 0–1 |
| `tools/validation/outcome_parity.py` / parity gate | unchanged while the switch is off (scripted policies never attack); an RL-attack parity cell needs the Java bridge | 0 now |
| Docs | `docs/sim-status.md` row "RL agent physical attacks", `docs/observations-and-rewards.md` (block, reward split), `docs/training.md` (step kinds, budget), `CLAUDE.md` | 0.5–1 |
| **Total** | | **~3–4.5 weeks** (the scope entry's "~2 weeks with tooling" did not count the inspector, oracle / BC and reward split; less ~1 day since the BC tooling was removed 2026-12-06) |

**Checkpoint compatibility.** `load_spatial_agent` loads strictly (`agent.load_state_dict`,
agent.py:789): a head built only when the switch is on leaves every existing checkpoint loadable
and evaluable unchanged. A learned-step run warm-started from an existing checkpoint needs a
non-strict load of the old weights into the new model (new head random), and its observation
layout must match (the options block changes the input size unless it reuses existing slots) —
a warm start is therefore a separate, explicit path. Existing checkpoints cannot *use* the step
(no head); evaluating them under the switch means answering their physical steps with a fixed
policy (never / rule).

**Java bridge (sim-only for now; what it would need later).** The user leans sim-only. For later
cross-validation of an RL attack and an RL-attack parity cell: `RLBotClient.calculatePhysicalTurn`
(RLBotClient.java:1453) would send a physical-phase observation over the socket (a new phase in the
protocol: legal options with to-hit numbers from `KickAttackAction.toHit` / `PunchAttackAction.toHit`),
receive the choice and return the `PhysicalOption`; the Python `MegaMekEnv` would handle a second
decision per round (today one per round); the roll log already records physical attacks
(`RollLog.recordPhysicalAttack`), so replay tests would carry over. Rough effort 2–3 days plus a
validation test (RL kick to-hit and outcome vs the sim on Java's dice) and a recompile.

**Notes found while reading (not fixed, not in scope):**
- `CLAUDE.md` says "121 base features"; `observation.OBS_SIZE` is 187 (3 × 60 unit features + 1
  global + 6 tactical). Documentation drift only.
- `opp_melee_expected` (the expected-mode reward's charge for Princess's melee) is computed on the
  state before the fire resolves; her actual attack is chosen after it (6.1).
- `_resolve_physical`'s docstring ("v1 scope") and `megamek_gym/sim/CLAUDE.md` ("RL bot does not
  melee") say the RL unit never attacks physically; true today, to be updated with the switch.

## 10. Open questions for the user

1. **When the step exists** (2.1): T1 only when an attack is legal · T2 every round · T3 legal and
   not a sure miss.
2. **What the step observes** (2.2): O1 full observation + flag + options · O2 the same with
   movement-only blocks zeroed · O3 a separate small observation.
3. **The opponent's declared attack** (2.2): show it when Java would (the initiative winner sees
   the loser's) · never · show only her options.
4. **Action shape** (3.1): A1 six fixed options · A2 candidate scoring · A3 six slots scored from
   per-option features.
5. **Per-option inputs** (3.2): which of to-hit, damage, hit table / side, own fall risk on a
   miss, target's fall risk on a hit; confirm that Princess's option score stays out.
6. **Head placement** (4.1): N1 shared encoder · N2 separate network · N3 shared, stop-gradient.
7. **Critic** (4.2): V1 one critic with a phase flag · V2 phase-conditioned outputs · V3 separate.
8. **Discount** (5.2): G1 per decision · G2 per round (per-step discount, λ per decision or per
   round) · G3 per decision with a retuned gamma.
9. **Entropy and normalisation** (5.3): one `ent_coef` · a per-head coefficient · normalised
   entropy; advantages normalised mixed or per kind.
10. **Budget** (5.1): count decisions · count rounds · decisions with a raised budget.
11. **Reward** (6): R1 telescoping split · R2 all on the move step · R3 all on the physical step;
    `time_cost` per round or per decision; under `reward_mode: expected`: a mirror RL melee term
    for the chosen attack · none (outcomes only) · actual damage for the physical phase.
12. **Evaluation** (8): which success reading decides (S1–S5); whether to train the co-trained
    `rlphys` arm (S2) as the heuristic comparison; which cells (8.2) and how many seeds.
13. **Start of training** (7): from scratch · warm-start the mover from today's checkpoint (new
    head random) · a head bias toward "none" at start · a short head-only phase. (Initialising the
    head to imitate the rule is listed only to exclude it under the 2026-12-03 rationale.)
14. **Generality now vs later** (3.3): build the step-kind field for move / fire / physical and the
    target dimension now, or only what melee needs.
15. **Java bridge** (9): sim-only until a learned action exists (the user's lean) · grow
    `calculatePhysicalTurn` alongside.
