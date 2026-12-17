# Unit-state and destination-move blocks: does the policy play better shown the unit facts the observation leaves out?

> **Bottom line** — *Unit-state / destination-move observation blocks (D-010, D-011)* · kind `experiment` · verdict `prepared`
> **Q:** Do 15 unit-state planes (dry weapons, pilot hits, immobile, enemy move) and 3 destination planes (best TMM over facings, attack mod, fall risk) raise W − L?
> **A:** Prepared, not dispatched: 2 x 2 factorial on four mirrors x two seeds at 1M (32 runs, ~63 lane-h, ~8 h on 8 lanes), queue `configs/queue_unit_state_1217.yaml`.

Date: 2026-12-17 · Status: prepared, not dispatched (branch `d010-state-block`)
Git: megamek-gym branch `d010-state-block` off master `ff46b4e` (sim rules unchanged; with both keys off the
observation is byte-identical, below); megamek unchanged (no Java).

## Question

Directions D-010 and D-011 (merged here: one observation-layout bump). The observation leaves out unit facts the
rules make decisive: which weapons are out of ammunition, whether a unit is shut down or its pilot unconscious,
how many pilot hits it has, and, on rounds where the enemy moved first, how it moved (its target movement modifier
and whether it can still fire). Per destination it shows the cheapest move's MP and the worst move's fall risk
over every move to the hex, executed or not, and no attacker modifier. **Does the policy play better when shown these facts as board planes?**
All are rules facts that hold against any opponent; none encodes Princess's decision procedure.

Not a "no change" prediction: the UrbanMech runs dry in 44–53 % of its decisions on three boards and the network
cannot see it (below); the per-destination TMM the observation implies is wrong on 85–94 % of the Jenner and
UrbanMech hexes.

## What the network can and cannot derive (master `ff46b4e`)

The destination head is a 1 x 1 convolution over the spatial encoder (`agent.py:154`), which reads the board planes
only; the 187 base features reach the facing head (`agent.py:169`) and the critic (`agent.py:186`), never the
destination choice. So a per-unit fact in the base block cannot change *where* the agent goes, only its facing.

| Fact | Sim source | Java record | In the observation? |
|---|---|---|---|
| Weapon out of ammunition | `unit.py:1402` `out_of_ammo` (sim only) | bins (`shots_remaining`, ObservationBuilder ~751); no per-weapon flag, derivable from bins + mount order | **No.** `_encode_unit`'s weapon flags (`observation.py:399-407`) use `reward.weapon_unusable`, which ignores ammo; `reward.range_quality` (`reward.py:477-506`) counts a dry weapon as usable, so range-quality planes 19 / 25 / 28 and the tactical features treat it as armed |
| Shut down | `unit.py:1459` | `shutdown` (664-670) | **No** (status flags `observation.py:374-378`: prone, destroyed, deployed, retreated) |
| Pilot unconscious | `unit.py:1463` | `crew_unconscious` (688) | **No** |
| Pilot hits | `unit.py:1472` | `pilot_hits` (872) | **No** (system crits `observation.py:422-426` are engine / gyro / sensors) |
| Enemy's move this round (moved first) | `mp_used`, `delta_distance`, `movement_type` (`unit.py:1433-1465`) | `moved`, `mp_used`, `delta_distance` (664-667) | **No.** Only its new hex; the known-reply planes fold its TMM into expected damage on known decisions, not as a value |
| Executed move per destination (TMM, attacker mod, fall risk) | legal moves + `build_hex_move_lookup` (`sim/env.py:47`, jump threshold `env.py:34`) | legal moves: `mp_used` 953, jumping ~954, `movement_type` 958, `hexes_moved` 982, `success_probability` 986 | **Partly, and often wrong.** Ch 14 / ch 30 (`observation.py:1265-1270`) come from `_group_moves_by_destination` (`observation.py:297-317`): minimum MP and worst success probability over *every* move to the hex, jumps and runs the lookup never executes included; no attacker modifier at all |

The RL unit's own immobility needs no plane: an immobile RL unit gets a single-action decision (stay); sizing found
it at a choice decision 0 times in 34 cells.

## Sizing (offline, no training)

`tools/analysis/state_facts.py run-many`: 100 greedy games per cell of the existing checkpoints (24 `sb1202`
open-board cells, 6 `sb1130` BattleForce 2 cells, 4 `kn1216` kzero cells; env seed 9401), facts recorded per RL
choice decision. Ranges over each unit's cells (% of choice decisions unless "games"):

| Fact | UrbanMech | Hunchback | Jenner | Locust | Preta | Trebuchet |
|---|---|---|---|---|---|---|
| RL has a dry weapon | 21–53 (28–81 % of games) | 1.3–7.4 | 0.4–1.8 | 0 | 0 | 0–1.0 |
| enemy has a dry weapon | 13–30 | 2.6–8.4 | 1.6–4.5 | 0–0.3 | 0 | 0–0.1 |
| RL pilot hit | 2.4–9.8 | 2.1–15.9 | 7.5–13.2 | 9–22.5 | 10.5–15 | 5.6–10.8 |
| enemy pilot hit | 9.7–25.3 | 16.8–32.2 | 12.7–23.2 | 15.6–25.8 | 13.8–28.2 | 18.2–35.6 (61–72 % of games) |
| enemy immobile (shutdown or unconscious) | 1.1–4.2 | 0.8–2.8 | 1.1–2.5 | 1.7–3.2 | 0.4–3.9 | 1.4–3.5 |
| of which shutdown | 0–0.2 | 0–0.1 | 0–0.1 | 0.1–0.2 | 0 | 0–0.1 |
| enemy moved before RL (% of moves-second) | 23–48 | 34–51 | 89–98 | 96–97 | 90–95 | 53–76 |
| ... and jumped | 10–24 | 0 | 7–29 | 0 | 0 | 0 |
| dest: plane TMM (best over facings) ≠ TMM of the hex's min-MP | 91–94 | 49–77 | 74–86 | 70–82 | 54–89 | 53–88 |
| dest: plane TMM ≠ TMM of straight-line distance | 91–94 | 5–13 | 57–75 | 54–62 | 21–40 | 13–35 |
| dest: TMM varies across the hex's facings | 21–46 | 5–13 | 40–57 | 50–56 | 20–38 | 13–35 |
| dest: some facing's executed move is a jump | 91–94 | 0 | 20–48 | 0 | 0 | 0 |
| dest: fall risk ≠ ch 30 | 0 | 0–0.1 | 0.4–5.8 | 0.1–8.6 | 0–1.6 | 0–0.7 |

Moves-second decisions are 47–51 % everywhere (moves-first decisions carry no enemy move facts by design).

**Dropped for rarity:** a separate shutdown plane (enemy shut down at ≤ 0.2 % of decisions in every cell, RL never
at a choice decision) is merged with unconsciousness into one "immobile" plane (0.4–4.2 %: the −4 to hit and "will
not move" are the same consequence); RL move-state planes (always zero when the RL unit decides). **Kept although
rare in some cells:** dry weapons (decisive for the UrbanMech, Hunchback; zero for the Preta / Locust / Trebuchet, so
those cells are a null check), pilot hits (every unit, 10–36 % for the enemy).

## Block layout

Both keys sim only, off by default (`LEGACY_DEFAULTS` off: older checkpoints and configs load unchanged), 1vN
per unit slot. Order of planes: base (31) | jump | reply | reach | pred / known | contact | **unit state (15)** |
**destination move (3)** (`observation.unit_state_channel_base`, `dest_move_channel_base`). Every unit-state plane
is a constant on all hexes (the destination head reads per-hex features only).

`unit_state_channels` (15; `observation.unit_state_values`):

| Planes | Slot | Value |
|---|---|---|
| 0–2 | RL | dry damage share of its usable weapons, pilot hits / 6, immobile (shutdown or unconscious) |
| 3–5 | enemy 1 | the same |
| 6–8 | enemy 2 | the same |
| 9–11 | enemy 1 | moved before the RL unit this round (1), its TMM / 6 (hexes moved, jump +1, skid +2, sprint −1), its attacker modifier / 4 (walk 1, run 2, jump / skid 3, sprint 4 = cannot fire) |
| 12–14 | enemy 2 | the same |

An absent or destroyed slot is all zero; moves-first decisions leave 9–14 zero. An unseen enemy (fog of war, Future
Goal 8) could be written as a zero slot without a layout change, **but a zero slot cannot be told from a healthy enemy
with full ammunition and no pilot hits that has not moved yet**: fog of war needs a presence / staleness plane per
slot (or the location planes' own absence) to separate "unknown" from "known to be zero".

`dest_move_channels` (3; `observation.dest_move_values`): per destination hex, **the best case over the hex's
facings**, not the move a given action executes: of the moves the env's (hex, facing) lookup executes for the hex's
six facings (`build_hex_move_lookup`; with `jump_mode: action` the ground mode's) the one with the largest TMM, then
fewest MP, then lowest facing: its TMM / 6, attacker modifier / 4 (stand 0, walk 1, run 2, jump 3, sprint 4), fall
risk (1 − success probability). The facings disagree on TMM on 5–57 % of hexes (sizing; Jenner Woodland 52–55 %), and
the planes do not say which facing gives the value. Each facing's own values are the modifiers its move leaves the
unit with (`observation.planned_move_facts`; the realized-move test below), stand-up rule included: a prone unit with
1 run MP that gets up moves as a run (`game_movement._stand_movement_type`, Java `MoveStep.compileIllegal`). Zero off
the reachable set.

### Design decisions and rejected alternatives

- **Board planes, not base scalars:** a base scalar never reaches the destination head (above).
- **Damage share, not per-weapon dry flags** (7 x 3 more planes): what the fight depends on is how much of the
  unit's firepower is gone; weapon identity is already in the base block.
- **Best case per hex, not per-facing planes** (6 x): 6 x the planes; the hex's best TMM over its facings is what
  the destination head can use. The cost: on the hexes where facings disagree the chosen facing may not get that
  TMM, and nothing in the facing head's input varies by facing (`agent.py:168-170`: encoder features at the chosen
  hex, the base features and the mode), so the per-facing difference is not shown anywhere. A per-facing variant is
  follow-up D-032.
- **Largest-TMM representative, not min-MP** (what ch 14 does): min-MP hides the hex's best defensive option;
  a seeded min-MP variant is caught by the tests.
- **`range_quality` left as is** (dry weapons still count): making it ammo-aware changes a reward-shared function and
  every existing checkpoint's channels 19 / 25 / 28; the new plane adds the fact without moving anything. T-889.
- **No "seen" plane yet:** in today's fully observed game every slot is known; the plane fog of war needs (above)
  is left to that goal.
- **Reply planes untouched:** `reply.representative_moves` (facing to the enemy, ground over jump, lowest MP) is not
  the executed lookup move either (T-890); changing it would change kzero's values.

### Incidental behaviour changes

- `observation.write_contact_plane` takes an optional channel index (the contact plane is no longer last when a new
  block is on). Default unchanged.
- `tests/sim_validation/policy_inputs.py`: the contact block's base now counts `known_reply_flag`'s fifth plane
  (it counted only the predicted `conf` plane: a latent off-by-one for known-flag + contact, never exercised).
- Training inspector lists the new planes. Nothing else: master vs branch observation, mask and reward streams
  byte-identical over 5 seeded random-policy games each on 5 configs (kzero UrbanMech Woodland, kzero + contact
  Hunchback Desert, default Jenner, jump-action Jenner, Locust 1v2 BattleForce 2); `game_hash.py check` IDENTICAL on
  both reference files (320 + 88 games).

## Tests (`tests/test_unit_state_block.py`, 51; `tests/test_policy_inputs.py` +1)

Written before the encoder. Config / legacy / YAML; layout and the prefix property (blocks on = the old
observation plus planes); the fact functions on records; seeded games (UrbanMech, Jenner Woodland, Hunchback
Desert) against an independent recomputation (Total Warfare TMM table written out, each facing's executed move from
the env lookup, best case per hex) with coverage floors (moves-first and moves-second decisions; enemy jumped and executed jumps on the Jenner; RL dry, enemy dry and enemy pilot hit on the UrbanMech) and seeded-error
controls (jump bonus dropped, min-MP representative, move state leaking into moves-first, slots swapped: each
caught); stored Java records: unit facts from `java_corpus_states` (Java weapons matched by name + location, dry from
the template's bin order, since Java has no per-weapon flag), enemy move facts from the stored physical and sprint
games (`moved` read as movement type), destination planes from Java's legal list vs the sim's on 288 states (equal
wherever the corpus comparator calls the lists equal); T-083 round trip with the blocks; off values change nothing;
the blocks change neither play nor reward; speed (env rollout ≤ 1.15 x, measured 1.0–1.1 x; PPO minibatch 0.36 s
at 40 / 55 / 58 channels); a train + eval subprocess; the prepared queue for each `--no-contact` choice.

Added after review: **realized moves** (`TestRealized`): random play, for the chosen (hex, facing) the planned TMM /
attacker modifier against the unit's own after its move is executed (`Game._move_rl` wrapped; falls, skids, refused
steps and failed stand-ups excluded), Jenner and UrbanMech Woodland, Hunchback Desert and Locust Woodland with
`allow_sprint` (sprint coverage floor), and the reviewer's Jenner seed 1 prone stand-up with 1 run MP (floor on that
case). Before the fix it failed on that case (planned walk, realized run: `(9, 3, 3)`) and one more stand-up; after,
none. **Java movement types** (`test_planned_type_equals_java_movement_type`): `planned_movement_type` on Java's own
moves equals Java's `getLastStepMovementType` on every move of the stored building and round-end observations
(11,377 moves, 2,241 of a prone unit; no sprint in them: sprint is checked by the realized test). **Plane names**
(`test_policy_inputs.py::test_input_segments_name_the_new_planes`): each name `input_segments` gives the known flag,
the contact counter and the new blocks equals its fact read from the game, with each 1v1 plane nonzero at least once
(fall risk from Jenner BattleForce 2 games, immobile by injection on each side in turn). Seeded errors now caught:
sprint attacker modifier 4 -> 2, sprint TMM −1 dropped, sprint typed as run, the stand-up rule removed, five
unit-state name swaps and a destination name swap.

## Experiment (prepared, not dispatched)

**Arms** (2 x 2 factorial, every config = the cell's `sb1202` config + the D-030 recipe: `ent_coef_end: 0.005`,
`known_reply_channels` + `known_reply_fill: zero`, 1,000,000 steps; written by `tools/analysis/unit_state_configs.py`,
pinned by `test_queue_configs`):

| Arm | Keys | Planes |
|---|---|---|
| `ctl` | — | 40 |
| `us` | `unit_state_channels` | 55 |
| `dm` | `dest_move_channels` | 43 |
| `both` | both | 58 |

**Known reply:** on (zero fill), because the retrain recipe of 2026-12-16 carries it (`STATE.md`, T-260 lean keep) and
the blocks are measured on top of what they would join. The Trebuchet `ctl` has D-030's screen `ctl` config
(test-pinned), but **its D-030 runs cannot stand in for it**: the sim changed since that screen's commit `b08f455`.

**No-contact charge:** D-030's 3M confirmation (on the box) decides whether `nc` or `grace` joins the recipe.
`unit_state_configs.py --no-contact none | nc | grace` rewrites every config and the queue file with that charge in
every arm (D-030's own keys, imported from `hiding_screen_configs.ARMS`; the tag is in every run name and the queue
header; `--check` and the queue test follow the header). Committed as `none`. With `grace` every arm gets one more
plane (the contact counter, before the unit-state block). The rule below is read the same way whichever charge is in.

**Cells** (from the sizing): **UrbanMech Woodland** (dry weapons both sides, executed jump on 94 % of hexes: both blocks'
largest case), **Jenner Woodland** (plane TMM ≠ min-MP TMM 86 %, a jump executed on 48 % of hexes, enemy jumps), **Hunchback Woodland**
(dry 5–7 %, enemy pilot hits 32 %), **Trebuchet Desert** (no dry weapons, enemy pilot hits 36 % / 72 % of games:
pilot facts alone, and the null check for the dry-weapon planes). Seeds 9401 / 9402. 4 x 4 x 2 = **32 runs + 64
chained evals** (2 x 1,000 greedy games, eval seeds 1 / 2), longest cells first.

**Cost** (no charge; `nc` the same, `grace` + one plane): 62.6 lane-h, ~7.8 h wall on 8 lanes (`unit_state_configs.py --estimate`). Hours per 1M: Trebuchet Desert
1.72 (D-030 ctl kzero, measured); Woodland cells from the `sb1202` 3M hours / 3 x the new-Princess + kzero factor D-030
measured on Desert for the same unit (Hunchback 1.18, UrbanMech 1.62) or the four-unit mean (Jenner 1.58):
Jenner 2.66, Hunchback 1.22, UrbanMech 1.20; arm slowdown 5–8 %; evals 3–6 min. The Woodland rates are
extrapolated: ±25 %.

**Why 1M:** D-030 runs its screen at 1M on the same recipe; a feature the policy uses at all shows early (it is a
change of input, not of objective). If the screen is inconclusive the step is 3M on the cells that carried the effect.

## Predictions (committed before any run)

| Quantity | Prediction | Confidence |
|---|---|---|
| `us` main effect, pooled over cells (W − L) | +1 to +3 | 55 % |
| `us` effect on UrbanMech Woodland | +3 to +6 | 45 % |
| `us` effect on Trebuchet Desert | within ±2 | 65 % |
| `dm` main effect, pooled | 0 to +2 | 55 % |
| `dm` effect largest on Jenner or UrbanMech | yes | 60 % |
| interaction (`both` − `us` − `dm` + `ctl`) within ±2 | yes | 70 % |
| decision: adopt `us` / adopt `dm` / adopt both / neither | 35 / 15 / 15 / 35 % | — |
| wall time within ±20 % of 7.8 h | yes | 55 % |

## Decision rule (committed before any run)

W − L per run pooled over its two 1,000-game evals. Main effect of a key = mean of the 16 runs with it − mean of the
16 without (pooled over cells, equal weight); per-cell effect = the same over that cell's 8 runs. Expected noise:
**per-run SD ≈ 2.5 W − L** between training seeds: the reviewer's RMS difference of the 24 `sb1202` seed pairs is 3.5,
the difference of two runs, so one run's SD is 3.5 / √2 ≈ 2.5 (the 3.1 first written here was taken as a per-run SD
but is closer to a pair difference). So SE ≈ 0.9 for a main effect (2.5 · √(2/16)), ≈ 1.8 for a cell effect
(2.5 · √(2/8)). *Pre-run change after review (2026-12-17, no result exists): the SD corrected, the cell guard
re-derived from it (−4.4 -> −3.5, two cell SEs), the rule made exhaustive, step 2's wording.*

0. **Validity.** 205 updates per run, deploy commit and compiled pathfinder in every `run.json`, 1,000 episodes per
   eval. A failed run is rerun before its cell is read.

Each key is read on its own, by its main effect E and its worst cell effect C (most negative of the four):

1. **Adopt** (recommend it as a recipe default to the user): E ≥ +2.0 (≈ 2.3 SE) and C > −3.5.
2. **Mixed:** E ≥ +2.0 and C ≤ −3.5. Not adopted; the follow-up is the cell(s) with C ≤ −3.5 and the best cell x
   {ctl, key} x two seeds at 3M, read by steps 1–4 on those cells.
3. **Inconclusive:** 0 < E < +2.0. Not adopted; if one or two cells carry ≥ +4, those cells x {ctl, key} x two seeds
   at 3M (≈ 15–25 lane-h) is the follow-up; otherwise closed as no measurable effect at this budget.
4. **Reject:** E ≤ 0. The key stays opt-in, closed at this budget (1M, these cells).

Steps 1–4 cover every (E, C). Two overrides, applied after them, can only move a key from 1 to 3:

5. **Interaction.** If `both` − (`us` + `dm` − `ctl`) ≤ −3 pooled (the blocks hurt together) and both keys reached
   step 1, only the key with the larger E is adopted; the other is read as step 3.
6. **Not on `both` alone.** A key at step 1 whose single arm against `ctl` (pooled over cells) is ≤ 0 is read as
   step 3.

## Runs

Not dispatched.

## Next steps

- Dispatch `configs/queue_unit_state_1217.yaml` (inbox name `99zh-unit-state.yaml`) after merging the branch and
  deploying it to the box; first `unit_state_configs.py --no-contact <D-030's choice>` if it adds a charge.
- T-889: `reward.range_quality` counts dry weapons as usable (affects reward shaping and planes 19 / 25 / 28).
- T-890: the reply / known-reply ghosts use `reply.representative_moves`, not the move the action executes.
- T-891: ch 14 / ch 30 report the cheapest MP / worst risk over moves the lookup never executes (B-177(4)).
- D-032: per-facing destination planes (TMM / attacker modifier / fall risk of each facing's executed move, 6 x 3
  planes, or a facing-dependent input to the facing head) if `dm` is adopted or mixed: the best case per hex hides
  which facing gets it on 5–57 % of hexes. Cheapest step: one arm on Jenner Woodland x two seeds at 1M (≈ 6 lane-h).
