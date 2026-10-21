# Observations & Reward Reference

## Base Features (OBS_SIZE = 121)

2x60 unit features + 1 global + 6 tactical. `INCLUDE_BOARD_ELEVATION` is `False` so the board elevation block is 0.

**Per-unit features (60 each):**
- Position (2): x, y
- Facing one-hot (6)
- Walk/run/jump MP (3)
- Heat (1)
- Status flags (4): prone, destroyed, deployed, retreated
- Armor per location (32): 8 locations x 4 values
- Weapon destroyed flags (7)
- Terrain cover at current hex (/2.0, 1)
- Elevation at current hex (/10.0, or /board-max with `elevation_scale: board_max`; 1)
- Engine hits (/3.0, 1)
- Gyro hits (/2.0, 1)
- Sensor hits (/2.0, 1)

**Global feature (1):** `rl_moves_first` (1.0 if RL moves before opponent, 0.0 if after)

**Tactical features (6):**
- `hex_distance_to_enemy / (W+H)`
- `rl_range_quality` from current position (arc-aware, `_norm_rq`)
- `enemy_range_quality` from current position
- `has_los` from current position
- `relative_elevation` (rl - enemy) / 10 (or / board-max elevation with `elevation_scale: board_max`)
- `round_number / max_game_rounds` (1.0 at truncation; callers without a config fall back to /50)

Tactical features default to 0.0 when the enemy is missing/undeployed.

## Flat Observation Space

Config: `action_space_type: flat`

`Box(shape=(121 + max_legal_moves * 10,), float32)` -- base features + per-move features.

**10 per-move features:**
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

Unused slots (index >= n_legal_moves) are zero-padded. Action space: `Discrete(max_legal_moves)` with action masking.

## Hierarchical Observation Space

Config: `action_space_type: hierarchical`

`Box(shape=(121 + max_destinations * 9 + max_destinations * 18,), float32)` -- base features + per-destination features (9 each) + per-destination facing features (6 facings x 3 features each: rl_range_quality, bearing_cosine, bearing_sine). Destinations are grouped by (hex, mp_category) with walk preferred over run. Action space: `MultiDiscrete([max_destinations, 6])` with separate destination and facing masks.

## Spatial/CNN Observation Space

Config: `use_cnn: true`

`Box(shape=(121 + 14 * H * W,), float32)` -- base features + 14-channel board grid (channel-major).

**14 channels:**
| Channel | Content |
|---------|---------|
| 0 | elevation / 3 |
| 1 | woods cover |
| 2 | self location |
| 3 | enemy location |
| 4 | self facing with arc |
| 5 | enemy facing with arc |
| 6 | reachable mask |
| 7 | mp_used / 20 |
| 8 | dist_to_enemy |
| 9 | elevation advantage |
| 10 | has_los |
| 11 | enemy range quality |
| 12 | best RL range quality |
| 13 | terrain cover |

Facing channels encode 1.0 at unit hex and 0.5 at front-arc neighbor hexes. Per-destination channels are nonzero only at reachable hexes; walk moves preferred over run for same hex. Action space: `MultiDiscrete([H*W, 6])` with spatial destination and facing masks.

## Critic Input

- **Flat/hierarchical critics**: receive the 121 base features only (not per-move/per-destination features)
- **Spatial/CNN critic**: receives 32 global-average-pooled CNN features + 121 base features = 153 dims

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

Rewards the RL unit for positioning in terrain with to-hit modifiers: Light Woods=1.0, Heavy Woods=2.0. Only RL cover is scored since the agent can't control enemy positioning.

### PronePenalty

Applies -1.0 when the RL unit transitions from not-prone to prone. All such transitions are involuntary falls since the Java move enumeration never offers "go prone".

### WinLoss

Terminal reward for game outcome: win = `+win_loss_scale`, loss = `-win_loss_scale`, draw/truncation = `-draw_penalty * win_loss_scale` (defaults 1.0 and 0.5). Raise `win_loss_scale` in config to make the terminal outcome outvote the dense shaping terms (the draw penalty scales with it so a draw stays worth the same fraction of a loss).

### TimeCost (`time_cost` config)

Flat −1 on every step (one RL decision = one game round), weighted by `time_cost` (default 0 = component omitted, so the `reward/` log keys of existing runs are unchanged). Charges a per-round price so a long safe game no longer out-earns a short decisive one. Because it is paid every step it is a *local* incentive and is not discounted away by a short `gamma` horizon, unlike a larger terminal draw penalty. Logged as `reward/TimeCostReward`. Added for the Preta vs Hunchback length-incentive experiment (2026-10-20).

### Shaping anneal (`shaping_anneal_start` config)

`CompositeReward.shaping_scale` multiplies every non-WinLoss weight (all shaping terms plus TimeCost); the WinLoss weight is never scaled. `train_ppo.py` drives it: with `shaping_anneal_start: f` (fraction of `total_timesteps`, default 1.0 = off) the scale stays 1.0 until progress `f`, then decays linearly to 0 at the end of training, so the final updates optimise the win/loss term alone. The trainer pushes the scale into every env via `envs.call("set_shaping_scale", s)` at the start of each update and logs it as `charts/shaping_scale`. `info["reward_components"]` and the `reward/` logs carry the *scaled* contributions, so `reward/win_loss_share` rises as the anneal proceeds. The annealed objective applies to training only: `eval.py` builds the reward at scale 1.0, so eval returns stay comparable across arms (compare arms on greedy win rate, not return).

### Potential-based shaping (`potential_shaping` config)

RangeAdvantage and Cover pay per step for *holding* a good position, so a long game at favorable range earns more total reward than a fast kill. With `potential_shaping: true`, both are wrapped in `PotentialShapingReward`, which treats the component's per-step value as a potential Φ(s) and emits `γΦ(s') − Φ(s)` instead (γ = the training `gamma` from config; terminal and truncated states have Φ = 0). This rewards only *improving* position and provably leaves the optimal policy unchanged (Ng et al. 1999). Wrapped components log as `reward/PotentialRangeAdvantageReward` / `reward/PotentialCoverReward`. Damage-flow components (DamageDelta, ExpectedDamage, LocationDestruction) are never wrapped — they track real per-step damage, not a held position.
