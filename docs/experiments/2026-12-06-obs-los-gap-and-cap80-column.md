# Observation line of sight vs the rule, and a cap-80 reading beside the scoreboard

Date: 2026-12-06 · Status: in progress (design committed before any quoted game)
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

## Results

## Conclusion

## Next steps
