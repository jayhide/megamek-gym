# Training-architecture trim assessment (2026-12-06)

**Status 2026-12-06: batches 0, 1, 2 and 3 done** (branch `trim-mlp-flat`; user decision "we're
done with those modes. Please trim them. We don't need checkpoints trained with them to load
either."). Corrections to this assessment found while doing them: `_group_moves_by_destination`
(batch 3) is **not** MLP-only — the CNN board channels 13-28 (`_encode_board_channels`) and
`format_observation` use it, so it stays; batch 1's `hidden_channels` lookup → constant was not
done (left as is); `max_destinations` cannot be retired "at its retired value" only, because tracked
configs carry 100 and 125 — the retired-key table accepts any value for it and for `cnn_embed_dim`
(no remaining path reads either) and refuses only `use_cnn: false` (the MLP mode). The Java env's
`action_space_type: flat` stays as a Java-only mode (validation collector, smoke tests).
**Batch 8 done too** (same branch, its own commit; user decision "Yeah, remove that"): the
behaviour-cloning tooling is gone; `oracle.py` / `search_oracle.py` stay, and the three stored-record
readers `tools/analysis/princess_reply_probe.py` took from `bc.py` (`read_oracle_record`,
`group_decisions`, `candidate_action`) moved to `oracle.py`. Batches 4-7 are not done.

Read-only assessment of the options and code branches in the training architecture, to find stale
branches the project has moved past. **Nothing was changed** (at the time of writing; see the status above). Read at `HEAD` = `330b77e`. Scope:
`train_ppo.py`, `megamek_gym/agent.py`, `config.py`, `observation.py`, `reward.py`, `sim/env.py`
(+ `sim/reply.py`, `reach.py`, `pred_reply.py`), `megamek_gym/env.py` (Java), `eval.py`,
`train_bc.py` / `bc.py` / `oracle.py` / `search_oracle.py` / `oracle_replay.py`. Not the sim rules,
not validation or box tooling (named only where they depend on an option).

**Evidence sources.** Decisions: `docs/experiments/README.md`, `BACKLOG.md` (rows grepped),
`SUMMARY.md`, the entries cited. Use: the 471 local `runs/*/config.yaml` (all sim + CNN +
hierarchical; synced from the box, the oldest 2026-03-31) and the 482 YAMLs under `configs/`
(526 tracked files incl. queue files); "last used" is the newest run / config with a non-default
value (file mtime). The scoreboard (`sb1202`, 51 runs) is CNN + `enemy_reach_channels` +
`reward_mode: expected`, `jump_mode: heuristic`, no other switch. Baseline check: all 51 `sb1202`
`latest.pt` load (`load_spatial_agent` + `MegaMekConfig.from_saved` + `MegaMekSimEnv`, one greedy
step) — 51 / 51 ok today (script in "Gate plan" below).

Classes: **KEEP** (in use or on the roadmap) · **REMOVE-SAFE** (rejected, nothing loads it, no
roadmap use) · **REMOVE-WITH-COST** (rejected or deprecated, but named checkpoints / entries /
tests would stop working) · **UNCLEAR** (the missing evidence is named). Everything that touches
what the agent learns from (architecture, losses, action space, reward) is the user's call; the
class states the evidence, not a recommendation.

## 0. A cross-cutting fact every removal hits: config keys are load-bearing in YAML

`MegaMekConfig.load` is `cls(**data)` (config.py:513-516) and `tools/validation/game_hash.py:130`
is `MegaMekConfig(**data)`: an unknown key is a `TypeError`. `from_saved` (config.py:497-510), used
for every checkpoint's stored config, **silently drops** unknown keys. So removing a field:

- breaks `load` of every checked-in YAML that names it — e.g. `cnn_embed_dim` 447 configs,
  `normalize_obs` 441, `elevation_scale` 437, `firing_mode` 448, `max_destinations` 453,
  `swap_start_sides` 453, `clip_vloss` 447 (counts over tracked `configs/**`), including
  `configs/scoreboard_retrain/*.yaml`, the game-hash base configs;
- makes a checkpoint trained with a non-default value of an *observation-shaping* key evaluate
  silently on the default layout (`from_saved` drops the key, the env builds the default
  observation; it fails loudly only when the channel count changes).

Either every batch below edits the YAMLs it affects, or a shared prerequisite (batch 0 in the
proposal) teaches `load` / `from_saved` a table of retired keys with the only value they may
carry (drop when equal, refuse otherwise). That is a design choice for the user; it is listed so
the batch sizes below are read with it.

## 1. Inventory

Sizes are production lines (approximate). "Tests" = test files / functions that exercise it.

### 1.1 Agent classes and action-space types

| Option | What / where | Status evidence | Last used | Depends on it | Class |
|---|---|---|---|---|---|
| `SpatialHierarchicalAgent` (`use_cnn: true`, `action_space_type: hierarchical`) | agent.py:329-692 (~365), `spatial_agent_kwargs` 695-712, `load_spatial_agent` 771-791; sim env CNN path | Recipe; CLAUDE.md "CNN ... is the primary path forward" | every run | every checkpoint, scoreboard, README figures (`configs/demo/*`, recipe) | KEEP |
| Hierarchical MLP (`HierarchicalAgent`, `use_cnn: false`) | agent.py:52-228 (~177), `load_hierarchical_agent` 741-756; train_ppo.py:477-478, 523, 579-581; eval.py:152-154; sim/env.py MLP branches 380-392, 533-536, 630-654, 666-689, 761-776, 814-835, 855-857 (~100); observation.py `flatten_observation_hierarchical` 542-635, `_flatten_dest_features` 823-984, `compute_obs_size_hierarchical` 102-119, `_group_moves_by_destination` 266-304 (~310, shared with the Java env's hierarchical mode); Java env.py hierarchical branches (~80) | Deprecated since `f21b0a0` (2026-03-30), config.py:332-337 warns | **no local run** (471 / 471 runs `use_cnn: true`); no config sets `use_cnn: false` | **no checkpoint**. Tests: `test_observation.py` (25 functions), `test_sim_env.py` (the `env` fixture is `MegaMekSimEnv()` with no config, which builds the **MLP** observation, sim/env.py:279-292, 328), `test_pilot_damage.py` / `test_opponent_epsilon.py` (same no-config env), `test_smoke.py:327-349` (@integration, Java hierarchical), config-validation tests in `test_reach/reply/pred_reply/aux_head/board_pool/config.py`. Tools: `tools/bench/bench_sim.py` (no-config env; wraps `flatten_observation_hierarchical`, line 158 — it profiles the MLP path, not the training one), `tools/analysis/diagnose_features.py:134`, `tools/viewer/game_viewer.py:1005` | REMOVE-WITH-COST (tests / tools above; nothing trained loads it) |
| Flat (`Agent`, `action_space_type: flat`) | agent.py:16-50, `load_agent` 723-738, `select_action` 794-809 (~70); train_ppo.py flat branches 479-480, 538-540, 557-558, 583, 718-731, 870-872, 891-892, `ppo_minibatch_backward` 202-204 (~35); eval.py 155-157, 189-193 | Deprecated `f21b0a0`; the sim refuses it (config.py:279-280) | no run; no config | **The Java env's flat mode is load-bearing for validation**: `tests/sim_validation/collector.py:217-218` drives single-bot Java games through `MegaMekEnv` with `action_space_type="flat"` (action = legal-move index). That needs the *env* mode (`flatten_observation`, `_flatten_move_features`, flat masks), not the `Agent` class. `test_update_chunk.py:171` tests the flat agent's update; `tools/viewer/game_viewer.py:1010`, `tools/viewer/inspect_games.py:283` load flat checkpoints | Agent class + trainer / eval branches: REMOVE-WITH-COST (one test, two viewer branches). Java env flat mode: KEEP (validation) |
| `firing_mode: agent_target` | target head: agent.py:86-91 (MLP), 391-397 (CNN), threaded through `get_action_and_value` / `greedy_action` / `_complete_actions` / `top_k_actions`; masks: sim/env.py:139-156 (`spatial_target_mask`), 814-835 (MLP), Java env.py:701-741; train_ppo `agent_firing` buffers / kwargs; `decode_spatial_action` | CLAUDE.md Future Goal 2 calls it "the first step" of firing control. But the 2026-12-01 scope entry (`2026-12-01-fire-and-melee-scope.md` lines 23-29): "No test covers it and no run has used it", its mask tests line of sight to the enemy's *current* hex (stale when the RL unit moves first); the user chose a separate step (not a head on the move action, its "option A") for melee, and the fire format is "undecided" (BACKLOG "Phase-step turn structure") | 2 configs, 2026-08-31 (`cnn_1v2_firing.yaml`, `nonorm_1v2_firing.yaml`, 1v2); no local run | none | UNCLEAR: missing = the user's choice of the fire-control format (option A keeps it as the template, B / C supersede it) |
| `jump_mode: action` | `mode_head` agent.py:371-380, mode branches in every action method; observation JUMP_CHANNELS; sim/env.py lookups / masks; train_ppo `jump_action` buffers | Deferred in Future Goals ("`jump_mode="action"` exists ... `"heuristic"` stays the default") | no run since the 4 runs of 2026-03-31 lacked the key; 0 configs set `action` | game-hash cells `jenner_bf2_jumpaction` (+ `_long`), `tests/test_sim_env.py` jump classes, `test_training_inspector.py` mode stage | KEEP (roadmap, deferred) |
| `max_destinations` | MLP destination cap; read only in MLP branches (sim/env.py 383-391, 685, 764, 819, 857; train_ppo 478, 523, 580, 1075-1077) and the Java env's hierarchical mode | as MLP | 100 in every run (no effect under CNN) | 453 configs name it | goes with the MLP batch (then dead) |
| `moves_truncated` statistics | train_ppo.py:741-745, 985-986, 1075-1077, checkpoint fields 499-500, 633-634; always 0 under CNN (sim/env.py:853-854) | — | — | — | dead under CNN; goes with the MLP batch |

### 1.2 Observation options

| Option | What / where | Status evidence | Last used | Depends on it | Class |
|---|---|---|---|---|---|
| `enemy_reach_channels` | sim/reach.py (118), observation reach block | Recipe since the 2026-11-12 survey; scoreboard `sb1202` | 2026-12-06 | every scoreboard checkpoint; predicted reply requires it | KEEP |
| `princess_reply_channels` | sim/reply.py (252), observation reply block | Opponent-specific oracle, off by default by the design rule; diagnostic / ceiling arm | 2026-12-06 (`*-reachreply-og1206`, oracle-gap round two) | oracle-gap probe; game-hash cells `preta_woodland_reply`, `jenner_bf2_reply`; `tools/analysis/princess_reply_probe.py` | KEEP (diagnostic, active) |
| `predicted_reply_channels` (+ `_sha256`) | sim/pred_reply.py (252), observation pred block, `train_queue.py` chaining | Default candidate (`2026-12-01-pred-reply-arm.md`, `2026-12-05-pred-reply-followups.md`); adoption is an open user decision | 2026-12-06 | oracle-gap probe round two (inbox 97, prepared) | KEEP |
| `predicted_reply_mode: expect / conf`, `predicted_reply_top_k` | pred_reply.py:68-84, 157-167, the `expect` / `conf` branches of `compute_pred_replies` 192-251 (~40); observation `PRED_REPLY_CONF_CHANNELS`, `pred_reply_block_channels` 148-152, `pred_reply_conf` parameters (~15); agent.py:701-705; sim/env.py:336-338, 371, 722, 738-739; config 169-177, 368-370, 382-383 (~20); train_bc.py:110, 232; `tools/viewer/training_inspector.py:148-154` | **Rejected** 2026-11-11 (`2026-11-11-pred-reply-distribution.md`: expect 50.4, conf 49.4 vs argmax 50.0); "kept as an ablation switch" | 2026-11-11 (8 runs) | checkpoints `cnn-preta-hb-predexp__9501..9503`, `cnn-preta-hb-predconf__9501..9503`, `smoke-predexp`, `smoke-predconf` (conf: channel count changes, load fails loudly; expect: same layout, evaluates silently on argmax planes unless batch 0). Tests: `test_pred_reply.py` 8 functions (~144 lines) | REMOVE-WITH-COST (those 8 checkpoints) |
| `princess_reply_ghost` | reply.py `predict_replies(ghost=True)` 162-235 branch (~15; `ghost_at` / `_ghost` stay, the predicted block uses them); sim/env.py:333, 750; config 150-153, 347-348 | Eval-only diagnostic, concluded 2026-11-20 (`2026-11-20-oracle-ghost-facing.md`: "facing head deprioritised", "kept as eval diagnostics") | 1 eval config, 2026-11-19; no training run | `test_reply.py` 3 functions | REMOVE-SAFE (eval-only, concluded, no follow-up row); the entry chose to keep it |
| `predicted_reply_oracle_hex`, `predicted_reply_correct_prob` | sim/env.py:339-344, 489, 727-729 (~12); config 178-189, 371-381 (~25) | Eval-only diagnostics, concluded (`2026-11-20-predictor-accuracy.md`); CLAUDE.md: "the predictor line is closed" | 4 + 2 eval configs, 2026-11-19 / 20 | `test_pred_reply.py` 4 functions; no checkpoint | UNCLEAR: the oracle-gap probe (round two, prepared) reopens per-cell gaps between oracle and predicted reply; whether a hex-vs-derivation split will be wanted on a new cell (Jenner Desert, S 0.85) is not recorded |
| `aux_enemy_coef` (`EnemyHexHead`, `aux_enemy_loss`) | agent.py:255-326, aux paths in `SpatialHierarchicalAgent`; train_ppo `aux_*` (~60); sim/env.py `_enemy_firing_hex` 588-628 | Rejected *as a policy aid* (`2026-11-10-aux-enemy-head.md`), but it is how the predicted-reply predictor is trained (`aux_enemy_coef: 0.5` predictor runs) | 2026-12-06 (`*-auxc05-og1206`) | every `predicted_reply_channels` checkpoint path; `train_queue.py` chains; `tools/analysis/enemy_head_ceiling.py` | KEEP |
| `elevation_scale: board_max` | sim/env.py:318-326; Java env.py:509-523; config 207-208, 233-236 (~30) | **Rejected** 2026-09-01 (`2026-09-01-desert-elevation-followup.md`: 63.4, worse than off) | 3 runs, 2026-09-01 | checkpoints `cnn-desert-rep-elev__9101..9103` (same layout: silent `fixed` evaluation unless batch 0). Tests: `test_sim_env.py` 2 functions | REMOVE-WITH-COST (those 3 checkpoints) |
| `normalize_obs` | train_ppo.py:78-84 (wrapper), search_oracle.py:117-119, config 204-206 (~12); the `obs_rms` resume refusal train_ppo.py:340-350 | Removal **confirmed** 2026-08-31 (`2026-08-31-remove-obs-normalization.md`); switch "ablation only" | 7 runs, 2026-09-01 | checkpoints of those 7 runs evaluate exactly as today (eval never applied the wrapper). No test | REMOVE-SAFE (the `obs_rms` refusal can stay or go; it only guards resuming pre-August checkpoints) |
| `INCLUDE_BOARD_ELEVATION` | observation.py:23-27, `_board_block_size` 85-87, three dead blocks 488-493, 572-577, 686-691; `test_observation.py:109-114` | constant `False`, no switch | — | — | dead by construction (REMOVE-SAFE) |
| `cnn_embed_dim` | config.py:108 | **read nowhere** (`git grep`: config.py only) | 64 in every run | 447 configs name it (section 0) | dead by construction; REMOVE-SAFE in code, YAML cost per section 0 |
| `hidden_channels` | `spatial_agent_kwargs` reads `cfg.get("hidden_channels", 32)` (agent.py:707); not a config field | always 32 | — | — | dead knob (harmless; note only) |

### 1.3 Reward options (all are the user's call: they change what the agent learns from)

| Option | What / where | Status evidence | Last used | Depends on it | Class |
|---|---|---|---|---|---|
| `reward_mode: expected` | reward.py `ExpectedDamageReward` 692-833 | Recipe (`sb1202`, demo configs) | 2026-12-06 | every scoreboard run | KEEP |
| `reward_mode: actual` | `DamageDeltaReward`, `RangeAdvantageReward` (reward.py:49-101, 413-531) | Dataclass default (config.py:119); config validation recommends it for melee comparison arms (config.py:402-415); `RangeAdvantage` helpers (`range_quality`, `hex_distance`, arcs) are shared with observation / validation | 2026-11-26 (calibration / docker smoke = defaults) | melee arms under `rl_physical` | KEEP |
| `potential_shaping` | `PotentialShapingReward` reward.py:835-890 + `_pos` 965-968 (~60), config 124-125 | **Rejected** 2026-09-02/03 (`2026-09-02-reward-shaping.md`: mirror 64.2 vs 64.9, vs Hunchback 30.1 → 11.9); "kept as an ablation switch" | 6 runs, 2026-09-03 | no checkpoint effect (reward is not part of the agent). `test_reward_core.py` | REMOVE-SAFE |
| `win_loss_scale` | config 122-123, 220-223; reward.py:956-959 (~8) | **Rejected** 2026-09-02/03 (monotone harm at 5 / 20); "kept as an ablation switch" | 12 runs, 2026-09-03 | `test_reward_core.py` | REMOVE-SAFE |
| `shaping_anneal_start` | `shaping_anneal_scale` reward.py:1001-1010, `CompositeReward.shaping_scale` 920-934, `set_shaping_scale` sim/env.py:480-482 and Java env.py:743-746, train_ppo.py:663-669, config 133-135, 228-231 (~35) | **Rejected** 2026-10-20 (`2026-10-20-preta-objective.md`: 39 / 9 / 52 vs 41 / 9 / 50); "kept, default off" | 3 runs, 2026-10-21 | `test_reward_core.py` (19 references) | REMOVE-SAFE |
| `time_cost` | `TimeCostReward` reward.py:103-118 | Confirmed on Hunchback Downtown (`2026-11-24-hbk-time-cost.md`), "re-measure before adopting"; draw-plateau rows open; melee design 6.3 | 2026-11-25 | open BACKLOG rows | KEEP |
| `draw_penalty`, `cover_requires_los` | WinLoss / Cover | recipe values (0.5 / true) | every run | recipe | KEEP |

### 1.4 Training / environment options

| Option | Status evidence | Last used | Class |
|---|---|---|---|
| `board_pool` | Opt-in; Future Goal 7 (generalist) builds on it | 13 runs, 2026-11-18 | KEEP (roadmap) |
| `allow_sprint` | Future Goal 3; game-hash cells `*_sprint` | never trained | KEEP (roadmap) |
| `rl_physical` | Melee baseline arm (2026-12-03); melee step will extend it | 2026-12-06 | KEEP |
| `opponent_move_epsilon` / `_top_k` (sim/game_movement.py ~40 lines) | Robustness probe (`2026-11-10-reply-robustness.md`, "done, inconclusive-leaning-robust"); follow-up named "if the question needs settling" via `tools/analysis/opponent_displacement.py`; the probe kind the design rule favours | 6 configs, 2026-11-09 | KEEP (small, generalization-aligned, tool depends) |
| `swap_start_sides` | BACKLOG "Locust mirror asymmetry" (proposed 2026-11-25) names it as the method | 8 configs, 2026-11-09; no run | KEEP |
| `deploy_axis`, `randomize_start`, `exclude_passive_opponent_starts` | in use | 2026-12-06 | KEEP |
| `clip_vloss` (train_ppo.py:219-227) | standard CleanRL switch, never on | never | KEEP / user's call (loss; 9 lines; `test_update_chunk.py` covers it) |
| Java env training-facing modes (CNN observation, hierarchical MLP, reward, `train_ppo.py --backend java`) | CLAUDE.md: the Java env "no longer needs to keep feature parity"; no local run on the Java backend; it cannot build reach / reply / pred channels, so it cannot run any checkpoint since 2026-11-10 | none local | UNCLEAR: missing = whether `train_ppo.py` / `eval.py` on the Java backend must keep working. Users today: `tests/test_smoke.py` (@integration: CNN, hierarchical, flat), `configs/quick_test.yaml`, `tools/validation/smoke_test_all.py`, bench / viewer tools |
| `eval.py --override-facing` (eval.py:40-41, 162-163, 198-215) | eval-only diagnostic added 2026-03-31 (`bc2f990`); no doc, config or queue references it | — | UNCLEAR (no recorded use since; tiny) |

### 1.5 Oracle / behaviour cloning

| Piece | Status evidence | Last used | Class |
|---|---|---|---|
| `megamek_gym/oracle.py` (700), `search_oracle.py` (230) | Search oracle "confirmed (optimization gap)"; `oracle.py` is imported by active tools (`tools/analysis/melee_variants.py`, `fire_variants.py`, `engage_value.py`, `princess_reply_probe.py`) | oracle records to 2026-11-08; tools to 2026-12 | KEEP |
| `train_bc.py` (401), `megamek_gym/bc.py` (656), `oracle_replay.py` (92), `search_oracle.py --save-obs`; `tests/test_bc.py` (544) | BC **rejected** (`2026-09-05-behavior-clone-oracle.md`, phase 3 2026-10-22: "+8 retracted ... Line closed; **tooling kept for matchups with real per-decision regret**"). The melee plumbing map (`docs/melee-step-design.md` section 9) charges ~1 day to carry BC through split rounds | 2026-10-21 (`bc-desert-conf01-ft__2`) | UNCLEAR: the entry's recorded decision is to keep the tooling; missing = whether that still holds now that melee would make it carry a second decision kind |

## 2. Dead by construction (unreachable under any valid config)

- `INCLUDE_BOARD_ELEVATION = False` (observation.py:23): three encoding blocks and
  `_board_block_size` are constant; `test_observation.py:109-114` tests the dead branch.
- `cnn_embed_dim` (config.py:108): no reader.
- `hidden_channels` in `spatial_agent_kwargs` (agent.py:707): not a config field, always 32.
- train_ppo.py:463 `hierarchical = ... or cfg.use_cnn`, 468 `aux_enemy = cfg.use_cnn and ...`,
  469 `pred_reply = cfg.use_cnn and ...`: config validation already guarantees what the `use_cnn`
  terms test (config.py:324-325, 386-388, 354-356).
- The flat `Agent` branch of `train_ppo.py` / `ppo_minibatch_backward` is reachable only with
  `backend: java` (the sim refuses flat, config.py:279-280).
- `sim/env.py:_build_target_mask_hierarchical` (814-835) only with `use_cnn: false` +
  `agent_target`; `moves_truncated` (sim/env.py:855-857, train_ppo statistics) is 0 under CNN.
- `jump_mode: action` with `use_cnn: false` is accepted by validation and silently ignored by the
  trainer (`jump_action = cfg.use_cnn and ...`, train_ppo.py:516) — not dead, inconsistent.
- `load_hierarchical_agent` (agent.py:741-756) never passes `agent_firing`, so an MLP checkpoint
  with a target head cannot load — latent defect in a deprecated path.
- `critic_obs_size` is written into every checkpoint config (train_ppo.py:619) and is `None` for
  every spatial agent.

## 3. Duplicated logic

- **Base-feature encoding three times**: `flatten_observation` (464-540),
  `flatten_observation_hierarchical` (542-635), `flatten_observation_spatial` (636-750) each
  repeat the same ~45-line block (elevation map, unit encoding, global, tactical) — marked
  "shared with" in comments but copied, not shared.
- **Spatial masks twice**: `sim/env.py:spatial_action_masks` and Java `env.py:_action_masks_spatial`
  (638-668); **target masks four times** (sim spatial / MLP, Java spatial / MLP).
- **Three checkpoint loaders** (`load_agent`, `load_hierarchical_agent`, `load_spatial_agent`)
  with the same skeleton; eval.py and two viewers branch over all three.
- **Two rollout loops** in train_ppo.py (683-717 hierarchical, 718-731 flat) and two buffer /
  batch / minibatch layouts.
- **Two sim-env constructors**: config path and the "backwards-compatible kwargs" path
  (sim/env.py:279-292), which defaults to the MLP observation (`use_cnn` False when no config,
  line 328) and is what `test_sim_env.py`, `test_pilot_damage.py`, `test_opponent_epsilon.py` and
  `bench_sim.py` exercise. Every option read in `__init__` is a
  `getattr(config, ...) if config is not None else default` pair (lines 296-344).

## 4. Where the layering makes the melee step harder (observations, not designs)

Against `docs/melee-step-design.md` section 9 (a second decision kind per round):

- **Each optional head is threaded by hand.** `mode_mask` / `target_mask` are separate keyword
  arguments, separate rollout buffers (train_ppo.py:524-531), separate `batch` keys (884-890),
  separate flags in `ppo_minibatch_backward` (`agent_firing`, `jump_action`, `aux_enemy`), and
  separate keys in `masks_to_tensors`, `select_action_greedy`, `eval._select_twostage`, three
  sites in `oracle.py` (357-395) and `game_hash.py`. A physical mask / action / kind column would
  be a fifth set threaded the same way through all of them.
- **The action is a positional `MultiDiscrete` whose dimensions shift** with `jump_mode` and
  `firing_mode` (`decode_spatial_action`, sim/env.py:195-210; `n_action_dims` train_ppo.py:518-522).
  A vector env needs one action space for both step kinds; optional dims multiply the layouts the
  physical step must fit into.
- **Every layout is doubled while the MLP / flat branches exist**: each buffer, mask and loader
  change in section 9 would have a `hierarchical` / flat twin in train_ppo.py and eval.py, and a
  sim-MLP twin in `sim/env.py` (`step`, `_resolve_action`, `action_masks`, `_build_info`) unless
  the step is refused there.
- **Channel offsets are cumulative**: `board_channels_for_jump_mode` → `reply_channel_base` →
  `reach_channel_base` → `pred_reply_channel_base` (+ `conf`) (observation.py:120-168) and
  `SpatialHierarchicalAgent._split_obs` assumes `[base | board]` (agent.py:411-416); an options
  block either appends after the last optional block or adds a non-board tail (design 9 notes the
  latter changes `_split_obs`). Each removed optional block is one fewer offset case.
- **Per-step bookkeeping assumes one step per round**: `aux_target` / `aux_valid`,
  `pred_reply_hit` / `_valid` and `_pred_hex_by_dest` (sim/env.py:549-555, 588-628) — design 5.4.
  The `oracle_hex` / `correct_prob` / `expect` / `conf` variants each add a branch to that path.
- **The no-config env constructor** is a second construction path the step's plumbing would have
  to keep working (or refuse).

## 5. Ranked removal proposal (independent batches)

Ranked by (lines removed + melee-plumbing relief) against cost. Each batch is removable alone;
batch 0 is optional and, if taken, makes the config-key part of every later batch a one-line
table entry instead of YAML edits.

**Common gate** (each batch): unit suite `poetry run pytest -v`; for anything on the env step
path `poetry run python tools/validation/game_hash.py check tests/data/game_hashes.json --jobs 4`
and `... check tests/data/game_hashes_long.json --jobs 4`, each once compiled and once with
`MEGAMEK_PURE_PYTHON_PATHFIND=1` — every reference IDENTICAL (the digest folds observation,
masks, reward and round log, so it also pins the reward batches); and the `sb1202` checkpoint load
(51 / 51 today):

```python
# poetry run python ckload.py 'runs/*sb1202*/checkpoints/latest.pt'
import glob, sys, warnings, torch
warnings.simplefilter("ignore")
from megamek_gym.agent import load_spatial_agent, load_config_from_checkpoint, select_action_greedy
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
dev, ok, bad = torch.device("cpu"), 0, 0
for p in sorted(glob.glob(sys.argv[1])):
    try:
        cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(p, dev)); cfg.megamek_dir = "../megamek"
        env = MegaMekSimEnv(config=cfg); agent, _, _ = load_spatial_agent(p, device=dev)
        obs, info = env.reset(seed=1); env.step(select_action_greedy(agent, obs, info["action_mask"], dev)); ok += 1
    except Exception as e:
        bad += 1; print("FAIL", p, repr(e)[:200])
print("ok", ok, "fail", bad)
```

A stronger form for batches touching the observation: one seeded greedy `eval.py` per pairing
before / after, identical W / L / D.

| Rank | Batch | Removes | Prod lines | Test lines | Cost | Extra gate | Questions for the user |
|---|---|---|---|---|---|---|---|
| 0 (optional prerequisite) **(done 2026-12-06)** | Retired-key table in `config.py` | — (adds ~20 lines: `load` / `from_saved` drop a retired key at its retired value, refuse any other) | +20 | +30 | none | config tests | Retired-key table, or edit the YAMLs each batch touches (447 for `cnn_embed_dim` alone, incl. historical queue configs)? Should a checkpoint trained with a removed non-default value refuse to load (recommended by the facts in section 0) or load silently? |
| 1 **(done 2026-12-06)** | Dead by construction | `INCLUDE_BOARD_ELEVATION` + `_board_block_size` + 3 blocks; `cnn_embed_dim`; redundant `use_cnn and` guards; `hidden_channels` lookup → constant | ~40 | ~6 | none (no behaviour change) | game hash (observation code) | Was `cnn_embed_dim` meant to be wired into the encoder (then it is a missing feature, not dead)? |
| 2 **(done 2026-12-06)** | MLP / flat **agents** out of training (sim, trainer, eval, agent) | `Agent`, `HierarchicalAgent`, `load_agent`, `load_hierarchical_agent`, `select_action`; flat / MLP branches of train_ppo.py (incl. `moves_truncated` stats, `critic_obs_size`), eval.py; sim-env MLP branches; config validation for them; no-config sim env defaults to CNN | ~475 | ~400 deleted / rewritten (`test_observation.py` hierarchical classes stay until batch 3; `test_sim_env.py` / `test_pilot_damage.py` / `test_opponent_epsilon.py` fixtures move to a CNN config; `test_update_chunk.py` flat test; config tests) | no checkpoint (none exists); tools `diagnose_features.py`, `game_viewer.py`, `inspect_games.py` lose MLP / flat branches; `bench_sim.py` must be pointed at the spatial path (it profiles the MLP path today) | game hash both forms (cells are CNN: must stay IDENTICAL); `sb1202` load | Confirm the deprecation of 2026-03-30 is final for training. Keep `action_space_type: flat` as a Java-env-only (validation collector) mode? Keep the sim's no-config constructor (now CNN) or require a config? |
| 3 **(done 2026-12-06)** | MLP observation + Java env hierarchical mode | `flatten_observation_hierarchical`, `_flatten_dest_features`, `compute_obs_size_hierarchical`, `_group_moves_by_destination`, Java env hierarchical branches; `max_destinations` becomes dead (config key) | ~390 | ~350 (`test_observation.py` hierarchical classes; `test_smoke.py:327-349`) | `test_smoke.py` hierarchical integration test; `format_observation(hierarchical=True)` in `smoke_test_all.py` | `-m integration` and `-m validation` (JVM; validation collector must still work in flat mode) | Requires batch 2. Is the Java env's hierarchical MLP mode needed by anything outside the smoke test? |
| 4 | Reward ablation switches | `potential_shaping` (`PotentialShapingReward`), `win_loss_scale`, `shaping_anneal_start` (`shaping_anneal_scale`, `CompositeReward.shaping_scale`, both envs' `set_shaping_scale`, trainer hook) | ~110 | ~160 (`test_reward_core.py`) | no checkpoint effect; reproducing the 2026-09-02 / 10-20 arms needs an older commit; 24 / 24 / 3 configs name the keys | game hash (reward folded) | **User's call (reward).** All three were rejected but their entries chose "kept as an ablation switch". Reverse that? |
| 5 | Rejected observation ablations | `normalize_obs` (+ optionally the `obs_rms` resume refusal), `elevation_scale` (`board_max`) | ~45 | ~11 | 3 checkpoints `cnn-desert-rep-elev__9101..9103` (silent `fixed` eval without batch 0; refused with it); `normalize_obs` checkpoints unaffected | game hash; `sb1202` load | **User's call (observation).** Are the three `board_max` desert checkpoints still needed for anything? |
| 6 | Predicted-reply distribution modes | `predicted_reply_mode` `expect` / `conf`, `predicted_reply_top_k`, `PredPlanes`, `predict_dist`, `PRED_REPLY_CONF_CHANNELS` | ~80 | ~145 | 8 checkpoints `cnn-preta-hb-predexp__950{1,2,3}`, `cnn-preta-hb-predconf__950{1,2,3}`, `smoke-pred{exp,conf}__9501` stop loading (conf) / evaluate on argmax (expect) | `test_pred_reply.py`; load of a current predicted-reply checkpoint (`*-pr1201`, `*-og1206`) and its predictor; game hash has **no** predicted-reply cell, so this path is pinned by the unit tests only | **User's call (observation).** Drop the 8 rejected-arm checkpoints' loadability? |
| 7 | Concluded eval-only diagnostics | `princess_reply_ghost` (REMOVE-SAFE); `predicted_reply_oracle_hex`, `predicted_reply_correct_prob` (UNCLEAR) | ~30 + ~40 | ~180 | 1 + 6 eval configs; no checkpoint; CLAUDE.md's Princess-port paragraph would stop listing them | `test_reply.py`, `test_pred_reply.py`; game hash cells with the reply block (`*_reply`) | Will the oracle-gap probe want the hex-vs-derivation split (oracle hex under predicted-reply policies) on its new cells? If not, all three go; if yes, only the ghost. |
| 8 **(done 2026-12-06)** | Behaviour-cloning tooling | `train_bc.py`, `megamek_gym/bc.py`, `oracle_replay.py`, `search_oracle.py --save-obs` (`oracle.py` / `search_oracle.py` stay) | ~1,150 | ~545 (`test_bc.py`) | the BC entry's reproduction; its recorded decision "tooling kept for matchups with real per-decision regret" | `test_oracle.py`; one `search_oracle.py` smoke on an `sb1202` checkpoint | **User's call.** Reverse the 2026-10-22 "tooling kept" decision? Removing it saves ~1 day of the melee plumbing (design 9 row `bc.py`). |
| — | Not proposed (UNCLEAR) | `firing_mode: agent_target` (+ its target head); Java env CNN / training path; `eval.py --override-facing` | | | | | Fire-control format (A vs B / C) decides `agent_target`; whether `--backend java` training must keep working decides the Java env's CNN path. |

Totals if every proposed batch (1-8) were taken: ~2,360 production lines and ~1,800 test lines.
The largest simplification of the hot path comes from batches 2-3: one agent class, one rollout
loop, one buffer layout, one loader, one sim-env observation path, and the base-feature encoding
down from three copies to two (flat stays for the Java validation collector). Batches 6-7 remove
four branches from the predicted-reply step path that the melee step's per-kind bookkeeping
(design 5.4) would otherwise have to carry.

KEEP (not proposed): CNN agent, `enemy_reach_channels`, `princess_reply_channels` (diagnostic,
active), `predicted_reply_channels` (+ `_sha256`), `aux_enemy_coef` (trains the predictor),
`jump_mode: action`, `board_pool`, `allow_sprint`, `rl_physical`, `reward_mode` both values,
`time_cost`, `draw_penalty`, `cover_requires_los`, `opponent_move_epsilon` / `_top_k`,
`swap_start_sides`, deployment switches, `clip_vloss`, `oracle.py` / `search_oracle.py`, the Java
env's flat mode (validation collector).

Also noted, not a trim: the dataclass defaults (`reward_mode: actual`, `enemy_reach_channels:
false`, `max_destinations: 100`) are not the recipe; the recipe lives in the YAMLs.
