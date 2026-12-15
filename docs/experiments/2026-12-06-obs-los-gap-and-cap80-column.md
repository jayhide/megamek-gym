# Observation line of sight vs the rule, and a cap-80 reading beside the scoreboard

> **Bottom line** — *Observation line of sight vs the rule; cap-80 reading* · kind `diagnostic` · verdict `decided`
> **Q:** How often does the observation's standing-height line of sight differ from the firing rule, and can a cap-80 reading sit beside the scoreboard?
> **A:** LOS differs on 0.6-2.7 % of chosen destinations, all prone units; water leg cover missing on 6.2 % of BattleForce 2 destinations. Rule-height LOS rides the next retrain, no arm. Cap-80 reading added.

Date: 2026-12-06 · Status: **concluded 2026-12-06** — A: the observation's line of sight differs from the rule at the chosen destination in 0.6–2.7 % of decisions per board and 0.5–2.3 % of firing phases, almost all a **prone enemy**; rule branch "between" on four boards, "no arm" on Grasslands E/W → batch a rule-height observation into the next retrain, no dedicated arm. B: `survey_table.py --cap80`, BASELINES shows a cap-80 reading (compact table + a suffix on 4 pooled cells and Locust Desert per seed). Design committed `d935585` before any quoted game
Git: megamek-gym: this entry's design commit; games in a clean worktree at the tool commit (named in "Runs");
megamek unchanged (no JVM). Eval-only, workstation, ≤ 4 processes; no training, no change to the observation, the
reward, the recipe or the sim.

Two cheap readings in one entry.

## Part A — how often the observation's line of sight is not the rule's

### Question

BACKLOG rows "Sim observation line-of-sight features read the standing table" (2026-12-03), "Observation / reward line
of sight on true heights" (2026-11-28) and, distinct, "Observation `has_los`: Java's floor table" (2026-11-30). The
sim's observation reads `LosTable` — the table of standing meks on the hex surface: `has_los` / `has_los_per_enemy`
per legal move (CNN LOS channel), `defensive_partial_cover_per_enemy` / `offensive_partial_cover_per_enemy` per move
(CNN cover channels), `has_los_current` (base features) and the reach block's LOS planes (`reach.py`: LOS fraction over
the enemy's reachable hexes, min range with LOS; `los_block`) — while the firing phase draws the line at the units as
they stand (`firing.unit_los`: prone one level lower, in water at the bottom, on a bridge deck; partial cover =
`firing.target_has_partial_cover`, which adds the depth-1 water a standing mek stands in and drops cover from a prone
target). How often does what the agent is shown differ from what the rule computes, per board and unit, by cause, and
at the chosen destination?

Already known (carried over): the open boards (Woodland, Desert Mountain 2, Grasslands) have no water, no bridge and no
building in the sim board (checked for this entry: water / bridge / building hexes 0 / 0 / 0); BattleForce 2 has 31
water hexes and one bridge. So on the open boards only a **prone** unit can make the two differ.

### Instrument

`tools/analysis/obs_los_gap.py` (new, record-only): plays seeded greedy games of a checkpoint
(`env.reset(seed=s)`, `select_action_greedy`, own config, own cap — the games of `mirror_draw_diagnosis.py` /
`weapon_loss.py` with the same seeds) and at every RL decision compares, without touching the game:

- **per destination hex** (every hex of the legal-move list; the CNN channels are per hex): the observed table value vs
  the rule for the RL unit at that hex in the state the move leaves it in (standing at `hex_elevation`; at its own hex
  while prone: prone, the stay move) and the enemy as it stands now:
  `los` = `has_los(d, e)` vs `unit_los(self@d, enemy)[0]`; `def_cover` = `has_partial_cover(e, d)` vs
  `target_has_partial_cover(enemy, self@d)`; `off_cover` = `has_partial_cover(d, e)` vs
  `target_has_partial_cover(self@d, enemy)`. Cover differences are also counted only where the rule has a line
  (`…_los`), the ones a shot can meet;
- `los_current` (base feature): table vs `unit_los(rl, enemy)` on the current states;
- **reach block** (configs with `enemy_reach_channels`): channel 3 (LOS fraction) and channel 4 (min range with LOS)
  recomputed with the rule — RL unit at the candidate as above, the enemy at each reachable hex standing at
  `hex_elevation` (at its own hex: as it is) — per candidate hex, differ = value not equal;
- **chosen destination**: whether the hex the policy picked is one of the differing hexes (per feature);
- **at fire**: on the round log's `post_movement` snapshot (the states the weapons fire from), the table's line
  RL → enemy and enemy → RL vs `unit_los` each way: the gap at the moment the shot is computed.

Cause of a differing pair, first match: **enemy prone**, **self prone**, **water** (either unit below the surface:
`hex_elevation < 0`), **deck** (either on a bridge deck), **other**. Shares are of decisions / destination hexes /
firing phases with a live, deployed enemy.

**Checkpoints**: the 48 `cnn-mir-*-sb1202__{9401,9402}` (six units × Woodland, Desert Mountain 2, Grasslands N/S,
E/W), the 12 `cnn-mir-*-bf2-sb1130__{9401,9402}`; seeds 1–200 each (60 checkpoints, 12,000 games). The reverse cell is
left out (Woodland, the same board as the mirrors). **Gate**: on 20 games of two checkpoints, the instrumented games
equal un-instrumented ones (outcome, length, every action) — a mismatch stops the reading.

### Decision rule (per board, pooled over units and seeds; LOS features first)

- Chosen-destination `los` differs in **< 1 %** of decisions **and** at-fire LOS (either direction) differs in
  **< 1 %** of firing phases → **no arm**: the fix is a correctness change to batch into the next observation change /
  retrain (described, not implemented here).
- Either **≥ 3 %** → **worth an arm** on that board: an observation-change arm (retrain, the reach recipe with
  rule-height LOS / cover) — described in the conclusion as a proposed BACKLOG row, not run.
- Between → batch with the next retrain; no dedicated arm.
- Cover features are read the same way (chosen destination, `…_los` form) and reported separately; they can upgrade
  a board's verdict, not downgrade it.

### Predictions (before any quoted game)

1. Open boards: per-destination `los` differs on < 0.5 % of destination hexes and the chosen destination in < 0.5 % of
   decisions; every difference is a prone unit (enemy prone > self prone) — **no arm** on every open board (80 %).
2. BattleForce 2: per-destination `los` 1–5 % of hexes, cause mostly water; chosen destination 1–4 % of decisions;
   at-fire LOS 1–5 % of firing phases → **between** or **worth an arm** (60 % between).
3. BattleForce 2 `def_cover` differs at most depth-1 water destinations (water partial cover is not in the table):
   per-destination `def_cover` > `los` difference share (75 %).
4. Reach LOS fraction differs more often than `los` (the enemy's reachable set crosses water more than its one hex)
   on BattleForce 2 (60 %).
5. Units: the UrbanMech and the Locust (more falls / more water time) carry the largest open-board shares (40 %).

## Part B — a cap-80 reading beside the cap-40 scoreboard

### Question

[2026-12-04-scoreboard-cap80.md](2026-12-04-scoreboard-cap80.md) played every `sb1202` / `sb1130` checkpoint's cap-40
draws on (records `runs/analysis/cap80_1204/rec/run1_*`: seeds 1–1000 per checkpoint, cap 160, `--round-feature
train`) and its rule recommended a cap-80 reading beside cap 40. The director owns the BASELINES format and wants it
shown where informative, without changing the recipe, the training / eval round cap or the existing win % column.

### Format (decided here)

- `survey_table.py --cap80 REC_DIR` (as `--parked`), reading the same `weapon_loss.py run` records: per run, the record
  with the most games whose cap ≥ 80 and `round_feature: train`; outcome at cap 40 and at cap 80 per game
  (`weapon_loss.outcome_at`), pooled over the cell's seeds.
- **The win % column is untouched.** The cap-80 games are the per-seed games, not the eval records' (cap-40 win % of
  the two samples within 2.4 points in 30 of 31 cells, carried over), so the reading is a **paired difference on the
  same games**: Δ80 = W(80) − W(40) and Δ(W−L), in points.
- **A separate compact table** (unit × board) with every measured cell: `+ΔW / Δ(W−L)` and the cap-80 draw %, "—" for a
  cell without records ("not measured").
- **A suffix in the main table only where cap 80 moves the cell by more than noise**: `; cap 80: W +x.x, W−L +y.y` when
  |ΔW| ≥ **2.0** or |Δ(W−L)| ≥ 2.0 points. Why 2.0: a scoreboard cell's seed-to-seed sd is ~1.5 points (s = 1.51 from 46
  seed pairs, carried over) and eval noise ~1 point; a shift smaller than that does not change how a cell reads against
  its neighbours or a later column. Δ80 itself is a paired count (W can only grow), so its own sampling noise is small;
  the threshold is about relevance, not significance. A seed-split cell gets no suffix (its per-seed rows do).

### Predictions (from the cap-80 entry's numbers, carried over)

The tool reproduces the entry's Δ80 for every cell (spot-check: UrbanMech Grasslands N/S +4.7). Suffixed cells in the
pooled table: UrbanMech Grasslands N/S and E/W, Preta Woodland (+2.2) and Preta Grasslands E/W (+2.1); Locust Desert
per seed (9401 +15.1 suffixed, 9402 +2.7 suffixed); every BattleForce 2 cell unsuffixed. Measured for all 60 mirror
checkpoints (24 open-board cells + 6 BattleForce 2); not measured: Preta vs Hunchback (`pr1201`), Downtown (not
retrained).

## Runs

Part A: workstation, 2026-12-06 15:28–16:20 PST, 4 processes, one torch thread each, no JVM; clean worktree at
**`1dfcb46`** (the tool commit; sim fingerprint `82d9db2d1d6c7169`, the same `_pathfind.c` / `movement.py` /
`board.py` as the cap-80 entry's `850b5af`; `megamek_gym/sim/` changed since `39f3d84` only by the RL physical API
(default off: games identical by hash), the trimmed MLP env code and re-measured `passive_opponent_starts.json` counts
(lists unchanged)), compiled pathfinder built for it (`--build-lib`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`), the main
checkout's venv interpreter. 60 checkpoints × seeds 1–200 = 12,000 games. (A first launch failed on every non-Woodland
board: the worktree had no `../megamek` beside it for the board files; relaunched after the symlink, nothing quoted
from it.)

- **Gate: passed.** (1) Seeds 1–100 of every record equal the cap-80 entry's `run0` games (cap 40, sim `39f3d84`) in
  outcome and length: 6,000 games, **0 mismatches** — so these are the `sb1202` / `sb1130` checkpoints' own games.
  (2) Instrument off vs on, 20 games each of `cnn-mir-urbie-woodland-sb1202__9401` and
  `cnn-mir-jenner-bf2-sb1130__9401`: actions, outcome, length identical (0 mismatches).
- Records (gitignored, workstation): `runs/analysis/obs_los_1206/` — `rec/<run>.json.gz` (per decision / firing
  phase), `report.md` (`obs_los_gap.py report rec/*.json.gz`, every table below), `gate.py`, `job.sh`, `jobs.txt`.

## Results

### Part A — observation line of sight vs the rule (measured)

Shares: "hex" = of destination hexes over all decisions; "chosen" = of decisions, the chosen destination's value
differs; "fire" = of firing phases, the table's line ≠ `unit_los` on the states the weapons fire from (either
direction; the two directions never differed from each other).

| Board | games | decisions | `los` hex | `los` chosen | `los_current` | `def_cover` hex | `def_line` hex | reach frac chosen | fire | rule |
|---|---|---|---|---|---|---|---|---|---|---|
| Woodland | 2,400 | 27,505 | 1.71 % | **2.65 %** | 2.89 % | 0.48 % | 0.48 % | 4.09 % | **2.25 %** | between |
| Desert Mtn 2 | 2,400 | 42,860 | 1.15 % | 2.14 % | 2.43 % | 0.25 % | 0.25 % | 2.55 % | 1.59 % | between |
| Grasslands N/S | 2,400 | 33,284 | 1.53 % | 2.17 % | 2.22 % | 0.32 % | 0.32 % | 2.55 % | 2.00 % | between |
| Grasslands E/W | 2,400 | 35,996 | 1.04 % | 0.61 % | 0.65 % | 0.28 % | 0.28 % | 1.06 % | 0.49 % | no arm |
| BattleForce 2 | 2,400 | 30,524 | 0.60 % | 1.12 % | 1.35 % | **6.24 %** | 0.62 % | 1.35 % | 1.15 % | between |

**Causes.** Every line-of-sight difference on every board is a **prone unit**, overwhelmingly the enemy: chosen-hex
`los` differences enemy prone / self prone = Woodland 723 / 7, Desert 702 / 216, Grasslands N/S 709 / 12, E/W 178 / 42,
BattleForce 2 116 / 227; at fire 614 / 4, 540 / 142, 662 / 3, 150 / 27, 99 / 250. **Water changes no line of sight**
(0 of 1.57 M BattleForce 2 destination hexes: a mek standing in depth-1 water is one level lower, and on this board
that never cuts a line) and no deck case occurred. Water does change **cover**: BattleForce 2 `def_cover` differs on
6.24 % of hexes, 86,942 of them water (the depth-1 water a standing mek stands in protects its legs — Java's rule, no
to-hit modifier — and the table has no such cover); the line's own cover (`def_line`, the +1 to hit) differs on only
0.62 %, prone units again. Chosen destinations with a water cover difference: 308 / 30,524 (1.0 %). On the open boards
cover differs on 0.25–0.48 % of hexes (prone units).

**Cells** (pooled seeds; `report.md` "By cell"): the shares are uneven. Highest chosen-hex / at-fire: **Hunchback
Woodland 9.36 % / 7.76 %**, Trebuchet Grasslands N/S 5.89 / 5.82, Trebuchet Desert 5.52 / 2.88, Trebuchet Woodland
4.14 / 2.95, Hunchback Desert 3.99 / 2.59, UrbanMech Grasslands N/S 3.73 / 3.48, Jenner BattleForce 2 3.12 / 3.57; lowest: the Preta (≤ 1.4 / ≤ 1.3 on every board) and Grasslands E/W (≤ 0.95 / ≤ 0.88
in every cell).
Seven of 30 cells cross the 3 % line on their own; no board does.

**Rule (per board, pre-registered):** Woodland, Desert Mountain 2, Grasslands N/S, BattleForce 2 → **between** (chosen
`los` and at-fire both in 1–3 %); Grasslands E/W → **no arm** (0.61 % / 0.49 %). Cover features do not upgrade any
board (chosen `def_cover_los` ≤ 0.90 %, `off_cover_los` ≤ 0.35 %). Verdict: **batch a rule-height observation into
the next retrain; no dedicated arm.**

| Prediction | Measured | |
|---|---|---|
| 1. Open boards < 0.5 % hexes, < 0.5 % chosen, all prone; no arm | 1.0–1.7 % hexes, 0.6–2.7 % chosen; all prone (enemy ≫ self); 3 of 4 boards "between" | missed (prone enemies are 3–5× more common than assumed), cause confirmed |
| 2. BattleForce 2: hexes 1–5 % mostly water; chosen 1–4 %; fire 1–5 %; between | hexes 0.60 %, **no water** LOS difference; chosen 1.12 %, fire 1.15 %; between | branch confirmed, cause missed |
| 3. BattleForce 2 `def_cover` > `los` | 6.24 % vs 0.60 %, water | confirmed |
| 4. Reach LOS fraction more often than `los` on BattleForce 2 | candidates 0.82 % vs 0.60 %; chosen 1.35 vs 1.12 | confirmed (narrowly) |
| 5. UrbanMech / Locust largest | Hunchback and Trebuchet largest; Locust among the lowest | missed |


### Part B — the cap-80 reading (stored records, no new games)

Read from the cap-80 entry's `run1_*` records (games carried over: worktree `850b5af`, sim `39f3d84`, 63 checkpoints
× seeds 1–1000, cap 160, `--round-feature train`); the reading below is **measured** by this commit's tool
(`survey_table.py --cap80`, `b91f8c5`). It reproduces the entry's Δ80 for every cell (UrbanMech Grasslands N/S +4.7 /
W−L +2.0, Preta Woodland +2.2 / −0.1, Locust Desert 9401 +15.1). BASELINES regenerated with it: the `sb1202` pooled,
per-seed and per-pairing tables are the 2026-12-06 tables byte for byte except the suffixes and the new compact table
(checked by diff with the suffixes stripped); the BattleForce 2 section gains the compact table only.

Pooled cells with a suffix (|ΔW| or |Δ(W−L)| ≥ 2): **UrbanMech Grasslands N/S** (W +4.7, W−L +2.0), **UrbanMech
Grasslands E/W** (+3.2 / +1.1), **Preta Woodland** (+2.2 / −0.1), **Preta Grasslands E/W** (+2.1 / +0.6); Locust
Desert (seed-split) per seed: 9401 +15.1 / +12.2, 9402 +2.7 / +2.0. Per-seed tables add Preta Grasslands E/W 9402
(+2.6), Preta Woodland 9401 / 9402 (+2.2 / +2.2), UrbanMech Grasslands N/S 9401 / 9402 (+5.0 / +4.4), E/W 9401 / 9402
(+3.8 / +2.7). Every other cell moves < 2 points (max Preta Grasslands N/S +1.7, Hunchback Desert +1.3); every
BattleForce 2 cell ≤ +0.9.

Measured vs not: **measured** for all 48 `sb1202` open-board checkpoints (24 cells) and the 12 BattleForce 2 `sb1130`
ones (6 cells); the reverse cell `cnn-hb-preta-reach-sb1202` has records but no row in the tool's mirror layout
(carried over from the cap-80 entry: 7 cap draws, Δ80 +0.1); **not measured**: Preta vs Hunchback `pr1201` (a
played-on reading in [2026-12-03-preta-arm-loss-and-cap.md](2026-12-03-preta-arm-loss-and-cap.md)) and Downtown (not
retrained). No new games were needed.

Predictions: all confirmed (the four suffixed pooled cells, Locust Desert both seeds suffixed, no BattleForce 2
suffix).

## Conclusion

**A.** What the agent is shown about line of sight disagrees with what the firing phase computes at the chosen
destination in 0.6–2.7 % of decisions and in 0.5–2.3 % of firing phases per board — every time because a unit lies
prone (mostly the enemy: the table draws a standing mek), never because of water. On BattleForce 2 the larger gap is
cover, not sight: the observation does not show that a mek standing in depth-1 water has its legs covered (6 % of
destinations, 1 % of chosen ones). By the pre-registered rule this is "between" on four boards and "no arm" on one:
**a correctness fix to batch into the next observation change / retrain, not an arm of its own.** The cells are
uneven: the Hunchback on Woodland sees a wrong line at 7.8 % of its firing phases and six more cells exceed 3 %, so if a
retrain is not near, those cells are where a dedicated arm would show anything. The agent does see the enemy's prone
flag, so part of the gap is learnable already; what it cannot see is the geometry (which lines a prone mek loses).

*The change (described, not implemented):* compute the per-move `has_los` / partial-cover fields, `has_los_current`
and the reach block's LOS planes at the units' rule heights — `firing.unit_los` / `target_has_partial_cover` with the
RL unit at each destination in its end state (standing at `hex_elevation`; prone on the stay move) and the enemy as it
stands (at its reachable hexes, standing); `LosTable.effects` / `los_at` already cache the off-surface pairs, so the
cost is the prone / in-water pairs only. Same channel count; checkpoints keep loading, but every trained policy sees
shifted inputs (retrain). Optionally a separate "water leg cover" bit instead of folding it into `defensive_partial_cover`,
which today means "+1 to hit" — the user's design call. Java's floor table (BACKLOG row "Observation `has_los`: Java's
floor table") is a separate, smaller difference this count does not include.

**B.** The scoreboard now carries an eval-only cap-80 reading: a compact table of every measured cell and a suffix on
the cells it moves by ≥ 2 points (UrbanMech Grasslands N/S and E/W, Preta Woodland and Grasslands E/W pooled, Locust
Desert per seed). The win % column, the recipe and the round caps are unchanged; the 2026-12-06 tables are otherwise
byte for byte the same.

## Next steps

- Proposed BACKLOG row "Observation line of sight at rule heights (batch with the next retrain)": the change above,
  carried in the next retrain batch; if a dedicated check is wanted first, an arm on Hunchback Woodland + Trebuchet
  Grasslands N/S (the two cells ≥ 5 % at fire), 2 seeds × 3M each, predicted ≤ 2 win points (the gap touches 5–8 % of
  firing phases, and most of those are a prone enemy the policy already sees as prone). Box, ~6 h if run alone.
- Why the enemy is prone so often in the Hunchback / Trebuchet cells (falls after kicks, or after the agent's fire?):
  one `mirror_draw_diagnosis.py --rounds` reading, no new row (input to the melee step's evaluation).

## Addendum 2026-12-06 — the switch `obs_los_rule` (branch `obs-los-rule`, prepared, not dispatched)

Follow-up 1 implemented as a config switch, **default off** (`MegaMekConfig.obs_los_rule`, `LEGACY_DEFAULTS` false;
`megamek_gym/sim/obs_los.py`). With it on, every line-of-sight / cover value of the observation is the firing rule's
(`firing.unit_los`) for the units in the state the candidate leaves them in, instead of the standing table; the
observation's shape does not change.

**Fields that change under the switch:** per-move `has_los` / `has_los_per_enemy`,
`defensive_partial_cover_per_enemy`, `offensive_partial_cover_per_enemy` (CNN channels 16+2 / +4 / +5 and 22+…, the
oracle's `has_los`); `has_los_current` / `has_los_current_per_enemy` (base tactical feature, and the `round_end` copy
the reward reads: **the `cover_requires_los` gate of `CoverReward` follows**); reach planes base+3 / base+4; the LOS
plane of the Princess-reply and predicted-reply blocks; the `firing_mode: agent_target` fire-target mask.

**Posture rule** (from the rules, `obs_los.move_ends_prone`; corrected after review, see below): the RL unit is prone
after a move only when it lies prone now and the move does not get it up — the stay (no MP spent), a move the game
keeps it down on without a roll (`game_movement.move_stays_down`, the rule `_execute_move` plays: a destroyed gyro;
for Princess's units her prone turns) or a get-up that cannot succeed (`Game.stand_up_target`, the target `_stand_up`
rolls against, above 12). Every other move of a prone unit begins with GET_UP (`_apply_move_legality_filter`), a jump
too, and is shown standing: the observation shows the move as planned — every roll that can pass passes — not a failed
get-up roll (it shows no fall or skid either). Elevation: the unit's own in its own hex, else
`hex_elevation` (the water's bottom, a bridge deck; on a building hex the fire rule's own convention, the surface + 1).
The enemy: as it stands now for the per-move fields and `has_los_current`; in the reach block standing at each
reachable hex and as it is at its own; in the reply blocks in the posture the move the block assigns it leaves it in
when played (the same rule: Princess's prone turns keep her down). One value
per hex (channels, reach, fire mask) = the hex's representative move, the one the per-destination channels read.
Under the switch the reply blocks' ghosts also take the posture for their expected-damage planes (before, a prone RL
unit's ghost stayed prone at every candidate hex in both blocks — off, unchanged).

**Cover** keeps its meaning, "+1 to hit": the line's partial cover (`unit_los(...)[2]`, none for a prone target).
**Unrepresented:** the depth-1 water leg cover of a standing mek (Java's hit table, no to-hit modifier;
`firing.water_partial_cover`; BattleForce 2 6.2 % of destinations, 1.0 % chosen) — a separate bit stays the user's
decision; Java's floor table for the observation (row "Observation `has_los`: Java's floor table") is not this
change; the enemy's *own* posture change during its move (a prone enemy that will stand up is shown lying, where the
firing phase will see it standing) — the observation shows it as it is.

**Found on the way (pre-existing, unchanged):** a prone RL unit can practically never choose to stay down: the action
lookup (`env.build_hex_move_lookup`, a walk replaces an earlier entry of the same (hex, facing)) maps the stay's
(hex, facing) to a standing move ending there whenever one exists (Hunchback, UrbanMech, Locust on Woodland checked).

**Off = bit-identical:** game hash `tests/data/game_hashes.json` (296 games) and `game_hashes_long.json` (64) IDENTICAL,
compiled and pure-Python pathfinder; greedy play of `cnn-mir-hbk-woodland-sb1202__9401`,
`cnn-mir-treb-grass-sb1202__9402`, `cnn-mir-jenner-bf2-sb1130__9401`, `cnn-mir-urbie-desert-sb1202__9401` (seeds
1–25 each) equals this entry's records `runs/analysis/obs_los_1206/rec/` in every action, outcome, length and every
instrument reading (0 mismatches of 100).

**On = the rule, 0 differences** (`obs_los_gap.py run --obs-los-rule`: each value the observation holds against the
rule recomputed independently; in brackets the values where the table would not have been the rule — what the check
exercised). Ten checkpoints × seeds 1–100: Hunchback / Trebuchet Woodland, Desert, Hunchback / Trebuchet Grasslands
E/W, Trebuchet / UrbanMech Grasslands N/S, Jenner / UrbanMech BattleForce 2:

| Board | games | decisions | move LOS | move def. cover | move off. cover | LOS channel | `has_los_current` | reach LOS frac | reach min range w/ LOS |
|---|---|---|---|---|---|---|---|---|---|
| Woodland | 200 | 1,490 | 0 / 205,654 (14,418) | 0 / 205,654 (2,117) | 0 / 205,654 (5,014) | 0 / 42,643 (2,670) | 0 / 1,490 (235) | 0 / 42,643 (2,672) | 0 / 42,643 (2,291) |
| Desert Mtn 2 | 200 | 2,894 | 0 / 267,590 (14,665) | 0 / 267,590 (671) | 0 / 267,590 (37) | 0 / 41,194 (2,118) | 0 / 2,894 (159) | 0 / 41,194 (2,200) | 0 / 41,194 (1,584) |
| Grasslands (N/S + E/W) | 400 | 4,474 | 0 / 623,424 (11,472) | 0 / 623,424 (2,229) | 0 / 623,424 (9,405) | 0 / 102,232 (1,969) | 0 / 4,474 (109) | 0 / 102,232 (1,976) | 0 / 102,232 (1,612) |
| BattleForce 2 | 200 | 2,727 | 0 / 1,066,593 (2,619) | 0 / 1,066,593 (10,125) | 0 / 1,066,593 (807) | 0 / 112,026 (365) | 0 / 2,727 (75) | 0 / 112,026 (1,104) | 0 / 112,026 (329) |

(The cover channels, also checked: 0 differences everywhere.) City (Downtown) has no current checkpoint; it is
covered by `tests/test_obs_los_rule.py` (random states, a submerged enemy in its depth-2 hex).

**Review fixes (2026-12-06).** The table above was read against the posture rule restated in the tool, so a state
the rule got wrong could not show. The review found two such classes, both fixed by reading the game's own rules
instead of restating them: (1) a prone unit whose get-up cannot succeed (target above 12: a destroyed leg + a gyro
hit on base piloting 5, or terrain at the hex) still has get-up moves in the RL list, which were shown standing; played,
all end prone (144 / 144 on the reviewer's states) — now prone by `Game.stand_up_target`, the target `_stand_up`
rolls against; (2) Princess's prone turns (`princess_paths`, `"prone": True`) keep her down, but the reply block's
enemy ghost was posed standing for them (174 of 1,926 ghosts in the reviewer's probe), in its LOS and expected-damage
planes — now by `game_movement.move_stays_down`, the rule `_execute_move` plays. The tool's reading
(`obs_los_gap.py run --obs-los-rule`) now plays every move on a clone with six-dice and reads `unit_los` on the state
the game leaves (moves that do not reach their hex skipped and counted); re-run on Hunchback Woodland / Desert and
Jenner BattleForce 2, seeds 1–10: 0 differences in every feature (0 moves skipped). `tests/test_obs_los_rule.py`
`TestPlayedMoves` / `TestReplyGhostPlayed` take their truth the same way and fail on the branch before the fixes. Off
stays bit-identical (game hash both references IDENTICAL, compiled form).

**Speed** (`tools/bench/bench_sim.py`, random policy, recipe configs with the reach block, 200 games per arm, two arms
at a time, ms per env step, mean / median; `obs_los` = the per-move fields + current line, `reach` = the reach block):

| Config | step off | step on | Δ mean | `obs_los` on | reach off → on |
|---|---|---|---|---|---|
| Trebuchet Woodland | 12.10 / 8.10 | 13.79 / 9.52 | +14 % | 2.19 / 0.68 | 0.21 → 0.75 |
| Hunchback Woodland | 5.13 / 3.58 | 5.43 / 3.82 | +6 % | 0.43 / 0.24 | 0.10 → 0.29 |
| Trebuchet Desert Mtn 2 | 6.42 / 4.55 | 6.70 / 4.98 | +4 % | 0.63 / 0.31 | 0.11 → 0.35 |
| Trebuchet BattleForce 2 | 10.69 / 7.82 | 10.74 / 8.06 | +0.5 % | 1.09 / 0.53 | 0.17 → 0.64 |

Without the reach block (40 games per arm, noisier) the step changes by +0 to +8 %. Where the time goes: two
`unit_los` calls per destination hex (heights, then the table where both stand on the surface) instead of three table
reads per move, the reach block's representative grouping and `los_at` for its off-surface pairs, and — the means' tail
(Trebuchet Woodland p99) — the first `los_effects` of each (hex pair, heights) a prone or submerged unit brings up.
Those are already cached by exact heights for the process (`LosTable.effects` / `los_at`: the posture-keyed cache the
brief asked about exists; nothing simpler is left to cache exactly), so a long-lived training worker pays the cold cost
once per pair. Only Trebuchet Woodland passes ~10 %, on its mean, under a random policy.

**Plan:** rides the next full scoreboard retrain as a correctness change (director's reading: no dedicated arm); every
config of that retrain sets `obs_los_rule: true`. Nothing dispatched. **Merge note:** branch `buildings-merge`
replaces `elevation.legacy_los_height` with `firing.unit_top` and adds `move_end_elevation` (a move from inside a
building); `obs_los.los_block` (heights) and `obs_los.elevation_at` / `rl_ghost` are the two places to switch to them,
and `reply._ghost` / `pred_reply` call sites meet that branch's `reply.py` edits.
