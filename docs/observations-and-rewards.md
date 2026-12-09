# Observations & Reward Reference

## Base Features (OBS_SIZE = 187)

3x60 unit features (the RL unit, then `MAX_OPPONENTS` = 2 enemy blocks; an absent opponent's block is zeros) + 1 global + 6 tactical. (The never-enabled `INCLUDE_BOARD_ELEVATION` board-elevation block was removed on 2026-12-06; the CNN's elevation channel carries the board.)

**Per-unit features (60 each):**
- Position (2): x, y
- Facing one-hot (6)
- Walk/run/jump MP (3)
- Heat (1)
- Status flags (4): prone, destroyed, deployed, retreated
- Armor per location (32): 8 locations x 4 values
- Weapon destroyed flags (7); a weapon in a hull-breached location (flooded: `docs/sim-status.md` "Hull breach") reads as destroyed, as it cannot fire for the rest of the game
- Terrain cover at current hex (/2.0, 1)
- Elevation at current hex (/10.0, or /board-max with `elevation_scale: board_max`; 1)
- Engine hits (/3.0, 1)
- Gyro hits (/2.0, 1)
- Sensor hits (/2.0, 1)

**Global feature (1):** `rl_moves_first` (1.0 if RL moves before opponent, 0.0 if after)

**When the observation is taken (sim, since 2026-11-25):** on the RL unit's own movement turn, as in Java. With `rl_moves_first` 0 the opponents have already moved this round: the enemy unit features, the per-destination features (range, LOS, cover, arcs) and the legal moves are those of the state the RL unit moves in, and the enemy fires from the hex shown. With `rl_moves_first` 1 the enemy is still where the last round left it. (Before that date the sim built every observation before the opponent's move; checkpoints trained earlier saw the enemy's old hex in moves-second rounds.) Rewards are unaffected by the order: each step is paid on the state at the end of its own round (`MegaMekSimEnv._reward_view`), not on an enemy that has already moved for the next one.

**Tactical features (6):**
- `hex_distance_to_enemy / (W+H)`
- `rl_range_quality` from current position (arc-aware, `_norm_rq`)
- `enemy_range_quality` from current position
- `has_los` from current position
- `relative_elevation` (rl - enemy) / 10 (or / board-max elevation with `elevation_scale: board_max`)
- `round_number / max_game_rounds` (1.0 at truncation; callers without a config fall back to /50)

Tactical features default to 0.0 when the enemy is missing/undeployed.

## Flat Observation Space (Java env only)

Config: `action_space_type: flat`, `backend: java`. Kept for the Java env's validation collector (`tests/sim_validation/collector.py`) and the smoke / integration tests; there is no agent for it since the flat agent was removed on 2026-12-06 (`docs/architecture-trim-assessment.md`), and the sim refuses it.

`Box(shape=(187 + max_legal_moves * 12,), float32)` -- base features + per-move features.

**12 per-move features** (`observation.MOVE_FEATURE_NAMES`):
1. `dest_x / W`
2. `dest_y / H`
3. `facing / 5`
4. `mp_used / 20`
5. `dist_to_enemy / (W+H)`
6. `range_quality` -- RL weapon effectiveness from dest, arc-aware, normalized from [-0.5, 1.0] to [0.0, 1.0]
7. `enemy_range_quality` -- enemy weapon effectiveness at this distance, arc-aware, normalized to [0.0, 1.0]
8. `terrain_cover / 2` -- Light Woods=0.5, Heavy Woods=1.0
9. `elevation_diff / 10` -- dest elevation minus enemy elevation (divisor follows `elevation_scale`)
10. `has_los` -- 1.0 if a standing Mech at dest has LOS to enemy hex, 0.0 if blocked; precomputed once per JVM lifetime via `LosLookupTable`
11. `defensive_partial_cover` -- 1.0 if the closest enemy's shots at dest get partial cover
12. `offensive_partial_cover` -- 1.0 if the RL unit's shots from dest at the closest enemy get partial cover

Unused slots (index >= n_legal_moves) are zero-padded. Action space: `Discrete(max_legal_moves)` with action masking.

## Spatial/CNN Observation Space

Config: `action_space_type: hierarchical` (default; the only training mode). The hierarchical-MLP observation (`max_destinations` per-destination slots) was removed on 2026-12-06 with its agent; `use_cnn`, `max_destinations` and `cnn_embed_dim` are retired keys (`config.RETIRED_KEYS`): a YAML or checkpoint config naming them loads when the value is the one the current code reproduces (`use_cnn: true`; any `max_destinations` / `cnn_embed_dim`, which no CNN path read) and is refused, naming the removal, when `use_cnn: false` selected the MLP mode.

`Box(shape=(187 + C * H * W,), float32)` -- base features + a C-channel board grid (channel-major). C = 31, plus 3 jump channels with `jump_mode: action`, plus 4 Princess-reply channels with `princess_reply_channels: true`, plus 5 enemy reachable-set channels with `enemy_reach_channels: true`, plus 4 predicted-reply channels with `predicted_reply_channels: <checkpoint>` or 4 known-reply channels with `known_reply_channels: true` (one more with `predicted_reply_mode: conf` / `known_reply_flag: true`) (order: base | jump | reply | reach | pred; `observation.board_channels_for_jump_mode(jump_mode, princess_reply, enemy_reach, predicted_reply)`, `reply_channel_base()`, `reach_channel_base()` and `pred_reply_channel_base()` give the counts/offsets).

**Base channels (31):**
| Channel | Content |
|---------|---------|
| 0-6 | static terrain: elevation / 10 (or / board max with `elevation_scale: board_max`), woods cover (light 0.5 / heavy 1.0), rough, water depth / 3, bridge, building height / 15, road |
| 7-8 | self location; self facing (1.0 at hex, 0.5 at front-arc neighbours) |
| 9-12 | enemy_1 location / facing, enemy_2 location / facing |
| 13-15 | per destination: reachable mask, mp_used / 20, terrain cover / 2 |
| 16-21 | per destination vs enemy_1: distance, elevation advantage, has LOS, enemy range quality, defensive partial cover, offensive partial cover |
| 22-27 | the same six vs enemy_2 |
| 28 | per destination: best RL range quality vs the closest enemy across facings |
| 29 | rubble (collapsed buildings) |
| 30 | per destination: fall risk (1 - PSR success probability; Java's number — for a prone start it has no water-entry roll, though the roll is made when the move is executed: `docs/sim-status.md` "PSR path pre-filter") |

**Line of sight and cover at the firing rule's heights (`obs_los_rule: true`, sim only, off by default; `megamek_gym/sim/obs_los.py`).** By default every line-of-sight / cover value of the observation reads the sim's precomputed table of *standing meks on the hex surface*: the per-destination has-LOS and the two partial-cover channels (from the per-move `has_los_per_enemy` / `defensive_partial_cover_per_enemy` / `offensive_partial_cover_per_enemy`), the base feature `has_los` (`has_los_current`, also the gate of the cover reward under `cover_requires_los`), the reach block's base+3 / base+4, the reply / predicted-reply blocks' LOS plane and, under `firing_mode: agent_target`, the fire-target mask. The firing phase draws the line at the units as they stand (`firing.unit_los`: a prone mek one level lower, a mek in water at the bottom, on a bridge deck), so the two differ when a unit lies prone (0.6–2.7 % of chosen destinations per board, the cause of every measured line difference) or stands in water ([2026-12-06-obs-los-gap-and-cap80-column.md](experiments/2026-12-06-obs-los-gap-and-cap80-column.md)). With the switch on each of those values is the rule's, same channels, same shape:
- the RL unit at a destination in the state the move leaves it in, read from the game's own rules for playing the move (`obs_los.move_ends_prone`): **a prone unit stays prone on its stay** (no MP spent), **on a move the game keeps it down on without a roll** (`game_movement.move_stays_down`: a destroyed gyro) **and on a get-up that cannot succeed** (`Game.stand_up_target`, the target the get-up roll is made against — piloting plus the terrain of its hex — above 12, e.g. a destroyed leg and a gyro hit); every other move of a prone unit begins with GET_UP and is shown standing (the observation shows the move as planned — every roll that can pass passes — as it shows no fall); elevation: its own in its own hex, else where a move puts a mek there (the water's bottom, a bridge deck, a roof — the fire rule's own building convention);
- the enemy as it stands now (per-move fields, `has_los_current`); in the reach block standing at each reachable hex, as it is at its own (the no-move option); in the reply blocks at the ghost's hex in the posture the move the block assigns it leaves it in when the game plays it (Princess's chosen path — her prone turns, `"prone": True` in `princess_paths`, keep a prone unit down; the predictor's hex: its cheapest move there), by the same rule as the RL unit's — the expected-damage planes of those blocks take the same posture;
- one value per hex (channels, reach, fire mask): the hex's representative move, the one the per-destination channels read (`obs_los.hex_representatives`); only a prone unit's own hex has moves of two postures (the stay and the standing moves that end there). Both the representative and the action lookup (`build_hex_move_lookup`: a walk replaces an earlier entry of the same (hex, facing)) pick a standing move there whenever one ends at the stay's facing (checked: Hunchback, UrbanMech, Locust on Woodland), so the hex reads standing and — a pre-existing property of the action space, unchanged here — the agent cannot choose to stay down while it can get up;
- cover keeps its meaning, **"+1 to hit"**: the line's partial cover (`unit_los(...)[2]`; none for a prone target). Not represented anywhere: the depth-1 water a standing mek stands in also covers its legs (Java's hit table, no to-hit modifier; `firing.water_partial_cover`; BattleForce 2 6.2 % of destinations) — a separate bit is an open user decision.

Off, the observation is bit-identical to before (game-hash references, play-equality of the `sb1202` checkpoints). Measured with `tools/analysis/obs_los_gap.py run --obs-los-rule`: 0 values differ from the rule (see the entry's addendum, with the speed table). Meant to ride the next full scoreboard retrain as a correctness change; a checkpoint trained without it keeps loading with it off (`LEGACY_DEFAULTS`).

**Jump channels (`jump_mode: action`, 31-33):** jump-reachable mask, jump MP used / 20, jump heat cost / 20.

**Princess-reply channels (`princess_reply_channels: true`, sim + CNN + 1v1; `megamek_gym/sim/reply.py`; diagnostic, off by default — see the Project Goal in `CLAUDE.md`: this is an oracle of one specific opponent's decision procedure, so its gains do not transfer to other opponents or self-play):** the enemy's position *at the firing phase* given the RL unit ends on that hex. When the RL unit moves first this is Princess's deterministic reply to that destination (the same `select_move` the game makes after the RL move, hex-exact against the live game in `tests/test_reply.py`); when it moves second she has already moved and it is her current hex.
| Channel | Content (reachable hexes only) |
|---------|---------|
| base+0 | enemy distance at firing time / 20 |
| base+1 | LOS to the enemy at firing time |
| base+2 | expected damage enemy -> RL this firing phase / 20 |
| base+3 | expected damage RL -> enemy / 20 (RL facing toward the enemy) |

Costs ~2 ms per reachable hex on moves-first rounds (~4x env step time). Motivation and precheck: `docs/experiments/2026-10-22-princess-reply-feature.md`.

**Enemy reachable-set channels (`enemy_reach_channels: true`, sim + CNN + 1v1; `megamek_gym/sim/reach.py`; generalizable — a rules fact that holds against any opponent, so it may become a default):** where the enemy *can* be at the firing phase. When the RL unit moves first this is the destination set of the enemy's legal moves (enumerated once, no hex blocked); when it moves second, or the enemy is shut down, it is the enemy's current hex. Per candidate hex the statistics exclude the candidate hex itself (stacking).
| Channel | Content |
|---------|---------|
| base+0 | enemy reachable mask (every hex): 1.0 where the enemy can end its move |
| base+1 | per destination: min range the enemy could force / 20 |
| base+2 | per destination: max range the enemy could leave / 20 |
| base+3 | per destination: fraction of enemy-reachable hexes with LOS to this hex |
| base+4 | per destination: min range among enemy hexes with LOS / 20 (0 when none has LOS) |

**Auxiliary enemy-position head (`aux_enemy_coef` > 0, sim + CNN + 1v1; `megamek_gym/agent.py::EnemyHexHead`; opponent-agnostic):** not an observation channel but a training signal on the same encoder. The head predicts, given the destination the agent chose, which hex the enemy occupies at the firing phase: per-hex logits from the encoder features at each hex, the features at the chosen destination and the base features (a 1×1 conv plus a broadcast context projection, ~16k parameters), softmax restricted to the reach mask when the reach block is present. Supervised with cross-entropy on what actually happened — the sim env reports `aux_target` (flat hex index) and `aux_valid` (1 on rounds where the RL unit moved first and the enemy then moved) in `info` — weighted by `aux_enemy_coef` in the PPO loss. The head is unused when acting; its purpose is to push every hex's feature vector to carry the enemy's reply to standing there, which the destination head reads linearly. Trainer metrics: `losses/aux_loss`, `losses/aux_acc`, `losses/aux_uniform_nll` (log of the mask size, the know-nothing reference), `charts/aux_valid_frac`, `debug/grad_norm_aux`. Motivation: `docs/experiments/2026-11-10-aux-enemy-head.md`.

Costs one enemy `enumerate_moves` per observation on moves-first rounds plus vectorised table lookups (~0.5–1 ms, ~1.15x env step time). Motivation: the reply-channel ceiling in `docs/experiments/2026-11-09-reply-woodland.md`; experiment: `docs/experiments/2026-11-10-enemy-reach-channels.md`.

**Predicted-reply channels (`predicted_reply_channels: <checkpoint path>`, sim + CNN + 1v1, requires `enemy_reach_channels: true`; `megamek_gym/sim/pred_reply.py`; opponent-agnostic — the predictor learned from play):** the reply block's four planes (distance, LOS, expected damage both ways at the firing phase, same scaling, nonzero on reachable hexes only), but the enemy's firing-phase hex per candidate destination comes from a *learned* opponent model instead of Princess's `select_move`: a frozen `EnemyHexHead` loaded from a checkpoint trained with `aux_enemy_coef > 0` on the reach-on layout. Per observation on moves-first rounds the env runs that checkpoint's encoder once on the observation prefix (the block is last, so the prefix *is* the predictor's input layout), evaluates the head for every candidate destination in one batched pass (`SpatialHierarchicalAgent.predict_enemy_hex`), masks the candidate's own hex, takes the argmax over the enemy's reachable set, ghosts the enemy there (facing toward the candidate, movement state of its cheapest legal move to that hex) and computes the planes with the oracle's own `reply_from_ghosts`. On moves-second rounds the enemy's hex is known and the block is the oracle's moves-second block. The env reports `pred_reply_hit` / `pred_reply_valid` in `info` (valid on the same steps as `aux_target`: did the predicted hex for the chosen destination match the enemy's actual hex) and the trainer logs `charts/pred_reply_acc`, the predictor's online accuracy under the policy being trained. The checkpoint path is stored in the policy's config, so `eval.py` / `search_oracle.py` rebuild the env with it (relative to the repo root; on the box the synced `runs/<run>/checkpoints/latest.pt`). A relative path is looked up in the working directory, then this checkout, then the main checkout's root (`pred_reply.resolve_predictor_path`, since 2026-12-07), so tools run from another directory or from a git worktree without `runs/` find it; `predicted_reply_channels_sha256` is checked on the file found.

| Channel | Content (reachable hexes only) |
|---|---|
| base+0 | distance to the predicted enemy hex / 20 |
| base+1 | LOS to the predicted enemy hex (1.0 / 0.0) |
| base+2 | expected damage enemy → RL at the predicted hex / 20 (0 without LOS) |
| base+3 | expected damage RL → enemy at the predicted hex / 20 (0 without LOS) |

`predicted_reply_mode` chooses what the block carries of the predictor's distribution over enemy hexes: `argmax` (default, above); `expect`, the four planes' expectation over the predictor's `predicted_reply_top_k` (default 5) most likely hexes, masked softmax weights below 1% dropped and renormalised, so a wrong top-1 guess is hedged by the planes at the other likely hexes (distance becomes expected distance, LOS the probability of LOS; ~1.45x the argmax step cost); `conf`, the argmax planes plus a fifth channel (base+4) with the top-1 probability, 1.0 on moves-second rounds where the hex is known (41 channels on the reach-on layout; `spatial_agent_kwargs` sizes the encoder from the mode). The online-accuracy diagnostic tracks the argmax hex in every mode. Neither mode beats `argmax` on Preta vs Hunchback (`expect` 50.4 ± 2.3, `conf` 49.4 ± 1.4 vs 50.0 ± 1.2, identical W/L/D; `docs/experiments/2026-11-11-pred-reply-distribution.md`), so both are ablation switches.

Costs ~1.2 ms for the predictor plus ~2.4 ms for the ghosts / expected exchange per moves-first observation (~1.4x env step time). Motivation: the aux-head result in `docs/experiments/2026-11-10-aux-enemy-head.md` (a learned reply predictor is accurate but shaping the encoder does not help the policy; the oracle's value is the *consequence* of the reply per candidate hex); experiment: `docs/experiments/2026-11-11-predicted-reply-channels.md`.

**Known-reply channels (`known_reply_channels: true`, sim + CNN + 1v1, requires `enemy_reach_channels: true`, not with `predicted_reply_channels` / `princess_reply_channels`; `megamek_gym/sim/pred_reply.py` `compute_known_replies`; opponent-agnostic, no predictor, since 2026-12-08):** the predicted-reply block's four planes in its place (base | jump | reach | block), computed without a predictor: distance and line of sight from the rules, the two expected-damage planes from `reply.expected_damage` → `firing.best_firing_plan`, the sim's port of Princess's fire control (which also fires the RL unit's weapons today; the predicted-reply block's damage planes read the same function) — so those two planes are opponent-agnostic only while Princess's fire control fires both sides; once firing control is the agent's, or the opponent is not Princess, they encode her weapon choice (caveat in the entry below). On a *known* decision -- the enemy has no move left before the firing phase: the RL unit moves second, or the enemy is immobile / has no legal move -- the planes at the enemy's actual hex, the very entries the predicted-reply block writes there. On a *pending* decision (the enemy moves after the RL unit) `known_reply_fill` decides: `zero` (default) writes nothing (the block is all zero: "known-only"); `stay` writes the planes with the enemy ghosted at its current hex, facing, no movement (the consequence if it does not move; the `predicted_reply_ablate` `stay` block). `known_reply_flag: true` adds a fifth plane (the `conf` layout's width), 1.0 at every destination hex on known decisions and 0.0 on pending ones: the destination head is a 1x1 convolution over per-hex features and never sees the base feature `rl_moves_first`, so with the `stay` fill only a spatial input tells it whether the planes are actual or hypothetical (the reach block's min = max range on a known decision carries the same fact less directly). Honours `obs_los_rule` as the predicted-reply block does. No predictor pass and no extra enemy pathfinding (the reach block's enemy move list is reused); the cost is the ghosts / expected exchange per destination on known decisions (`zero`) or on every decision (`stay`). Motivation and arms: `docs/experiments/2026-12-08-known-reply.md` (frozen pred policies read the known half of the block, `docs/experiments/2026-12-07-pred-ablate.md`).

Per-destination channels are nonzero only at reachable hexes; walk moves are preferred over run for the same hex. Action space: `MultiDiscrete([H*W, 6])` (`[H*W, 2, 6]` with `jump_mode: action`) with spatial destination and facing masks.

## Critic Input

- **Spatial/CNN critic**: receives 32 global-average-pooled CNN features + 187 base features = 219 dims

This prevents the critic from having to learn to ignore action-space description dims while giving the spatial critic board-level spatial awareness.

## Reward Components

Computed Python-side via composable `RewardFunction` classes. Default composition: DamageDelta + LocationDestruction + 0.5x RangeAdvantage + 0.05x Cover + 0.5x PronePenalty + 1x WinLoss.

Selectable via `reward_mode` config: `"actual"` (default) uses DamageDelta, `"expected"` uses ExpectedDamage.

`CompositeReward.episode_totals` accumulates each component's weighted contribution over the episode (cleared on reset); the sim env exposes it as `info["reward_components"]` and `train_ppo.py` logs it under `reward/` — see [training.md](training.md#training).

### DamageDelta

Actual HP changes. Weights internal structure damage at 2x armor and normalizes by 20 (so a 20-damage hit = reward 1.0).

### ExpectedDamage

P(hit) x weapon_damage from firing_report, smoothing out dice variance. Hit-location agnostic, uses the 2d6 hit probability table to compute expected damage for each fireable weapon on both sides. Rewards positioning quality rather than stochastic outcomes.

### LocationDestruction

Bonus/penalty when a location is fully destroyed, weighted by tactical significance: CT/HD=1.0, torsos=0.4, legs=0.3, arms=0.2.

### RangeAdvantage

Blends absolute RL range quality with differential advantage: `absolute_weight * rl_quality + (1 - absolute_weight) * (rl_quality - enemy_quality)` (default absolute_weight=0.3). Ensures the agent is rewarded for closing to firing range even in mirror matchups where the differential cancels out.

Uses `prev_round_enemy_x/y/facing` fields from the observation (captured by Java at the start of the firing phase, after both units have moved) to evaluate positions against the correct post-movement enemy position regardless of initiative order. Without this, the reward would be wrong ~50% of the time when initiative changes between rounds.

**Range quality scoring:** short=1.0, medium=0.5, long=0.0, out-of-range/below-min=-0.5, using damage-weighted averages. Weapons outside their firing arc have their range score multiplied by 0.5 -- they still contribute for favorable distance but at reduced value since they can't fire this turn.

**Firing arcs** are twist-aware: upper-body weapons (HD, CT, RT, LT, RA, LA) check all achievable torso twist positions (+/-1 hex-side for standard mechs) and count as "in arc" if any twist brings them to bear. Leg weapons (RL, LL) use primary (leg) facing only. Arc geometry matches MegaMek's `FacingArc` system: forward arc (+/-60 deg, 120 deg cone) for torso/head/leg weapons, arm arcs extend 60 deg further on their side (180 deg cone each). The raw `in_firing_arc` function is cross-validated against Java's `ComputeArc.isInArc`; the twist-aware wrapper `in_firing_arc_with_twist` is used by `range_quality`.

### Cover

Rewards the RL unit for positioning in terrain with to-hit modifiers: Light Woods=1.0, Heavy Woods=2.0. Only RL cover is scored since the agent can't control enemy positioning. In the sim it is paid only while an enemy has line of sight to the RL unit (`has_los_current`; `cover_requires_los: true`, the default since 2026-11-17; the standing table's line, the firing rule's under `obs_los_rule`). With `cover_requires_los: false` (the recipe before that date, and always on the Java backend, whose observation has no `has_los_current`) it is paid every round, seen or not, which makes it collectable in a standoff (on City (Downtown) +1.64 per drawn game against a −0.5 draw penalty; [2026-11-16-downtown-draw-cause.md](experiments/2026-11-16-downtown-draw-cause.md)).

### PronePenalty

Applies -1.0 when the RL unit transitions from not-prone to prone. All such transitions are involuntary falls since the Java move enumeration never offers "go prone".

### WinLoss

Terminal reward for game outcome: win = `+win_loss_scale`, loss = `-win_loss_scale`, draw/truncation = `-draw_penalty * win_loss_scale` (defaults 1.0 and 0.5). Raise `win_loss_scale` in config to make the terminal outcome outvote the dense shaping terms (the draw penalty scales with it so a draw stays worth the same fraction of a loss).

### TimeCost (`time_cost` config)

Flat −1 on every step (one RL decision = one game round), weighted by `time_cost` (default 0 = component omitted, so the `reward/` log keys of existing runs are unchanged). Charges a per-round price so a long safe game no longer out-earns a short decisive one. Because it is paid every step it is a *local* incentive and is not discounted away by a short `gamma` horizon, unlike a larger terminal draw penalty. Logged as `reward/TimeCostReward`. Added for the Preta vs Hunchback length-incentive experiment (2026-10-20).

### NoContactCost (`no_contact_cost` config, sim only)

−1 on every step whose round ended **without contact** with any live enemy, weighted by `no_contact_cost` (default 0 = component omitted: reward, `reward/` keys and game-hash digests unchanged). The narrow form of `time_cost` from `docs/no-contact-cost-design.md` (options A1 / A2, B1, C1): it charges only out-of-contact rounds, so a stand out of sight costs what `time_cost` charges it while in-sight play pays nothing. Read on the reward view of the round (`MegaMekSimEnv._reward_view`: the state at its end, before the opponents' next opening move).

- `no_contact_def: los` (default, A1): contact = `has_los_current` — the observation's own line of sight from the RL unit to any live enemy (the standing LOS table, symmetric; `firing.unit_los` under `obs_los_rule`). `los_range` (A2): line of sight to an enemy within the longer of the two units' longest usable weapon range (long range of weapons neither destroyed / breached nor out of ammunition; hex distance at the round's end).
- A step that **ends the game** (kill, round cap, the opponents' opening move of the next round) is never charged, whatever the terminal observation's line of sight says (master hard-codes it False; the pending terminal-step fix puts the real one in `round_end` — the term ignores both).
- `no_contact_anneal` (default false): the term is exempt from `shaping_anneal_start` like the WinLoss term (`CompositeReward._is_terminal`); true lets the anneal decay it with the shaping weights.
- No exemptions (no usable weapon, heat), no grace period: a "charge only after k rounds out of contact" rule (design option B2) needs a contact-counter observation feature (a new `OBS_SIZE`) and is not built.
- Java backend: refused by config validation (its observation has no `has_los_current`).

Logged as `reward/NoContactCostReward` (and counted in `reward/shaping_total`).

### Shaping anneal (`shaping_anneal_start` config)

`CompositeReward.shaping_scale` multiplies every non-WinLoss weight (all shaping terms plus TimeCost; NoContactCost only under `no_contact_anneal`); the WinLoss weight is never scaled. `train_ppo.py` drives it: with `shaping_anneal_start: f` (fraction of `total_timesteps`, default 1.0 = off) the scale stays 1.0 until progress `f`, then decays linearly to 0 at the end of training, so the final updates optimise the win/loss term alone. The trainer pushes the scale into every env via `envs.call("set_shaping_scale", s)` at the start of each update and logs it as `charts/shaping_scale`. `info["reward_components"]` and the `reward/` logs carry the *scaled* contributions, so `reward/win_loss_share` rises as the anneal proceeds. The annealed objective applies to training only: `eval.py` builds the reward at scale 1.0, so eval returns stay comparable across arms (compare arms on greedy win rate, not return).

### Potential-based shaping (`potential_shaping` config)

RangeAdvantage and Cover pay per step for *holding* a good position, so a long game at favorable range earns more total reward than a fast kill. With `potential_shaping: true`, both are wrapped in `PotentialShapingReward`, which treats the component's per-step value as a potential Φ(s) and emits `γΦ(s') − Φ(s)` instead (γ = the training `gamma` from config; terminal and truncated states have Φ = 0). This rewards only *improving* position and provably leaves the optimal policy unchanged (Ng et al. 1999). Wrapped components log as `reward/PotentialRangeAdvantageReward` / `reward/PotentialCoverReward`. Damage-flow components (DamageDelta, ExpectedDamage, LocationDestruction) are never wrapped — they track real per-step damage, not a held position.
