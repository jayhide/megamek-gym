# UrbanMech Downtown draws: replay diagnosis

> **Bottom line** — *UrbanMech Downtown draws: replay diagnosis* · kind `diagnostic` · verdict `measured`
> **Q:** Why does the one unit that can enter Downtown's buildings still draw 42 % of its games?
> **A:** Same as the Hunchback: 77 % of draws never meet, mostly from nine Princess starts where she parks; buildings play no part. Side find: autocannon ammo was never spent; fixed, cells need a retrain.

Date: 2026-11-24 · Status: concluded (2026-11-24)
Git: megamek-gym `71829bd`, megamek `06515dd384`

## Hypothesis

The UrbanMech Downtown mirror specialist draws 42 % of its greedy games, and retraining it with
`cover_requires_los` changed nothing (44.0 / 41.6 % draws vs 41.4 / 42 %,
[pool-vs-budget entry](2026-11-18-pool-vs-budget.md)), while the same flag took the Trebuchet to
1 % draws and the Preta to 14 %. So its standoff is not the farmable cover reward. The UrbanMech
is also the one sim unit that can enter Downtown's CF-40 buildings, and the slowest (2/3 MP).

Question: where do the draws come from? Three candidate mechanisms, each with a different fix:

1. **Never met, start-bound** (the Hunchback's mechanism,
   [draw-cause entry](2026-11-16-downtown-draw-cause.md)): Princess parks out of sight from a
   subset of her start hexes and the agent declines to go round.
2. **Met and stalled**: both sides take damage and the game still reaches round 40. For this
   unit that would mean the AC/10's 10 rounds run out and a Small Laser cannot finish an
   UrbanMech in the rounds left.
3. **Building play**: one unit spends the game inside a building where the other does not get
   line of sight.

**Predicted:** mechanism 1. At least two thirds of the draws are `never-met`, they concentrate on
a minority of opponent start hexes, and the RL unit spends under 10 % of drawn rounds in a
building. (Reason: open-board UrbanMech mirrors finish in ~17 rounds with ≤ 1 % draws, so ammo is
not short when the units meet, and Princess parking is already measured on this board.)

**Decision rule** (200 greedy games per checkpoint, seeds 1000–1199, `mirror_draw_diagnosis.py`):

| Observation in the draws | Verdict | What it changes |
|---|---|---|
| ≥ 2/3 `never-met` and ≥ 2/3 of those from ≤ 1/3 of opponent start hexes | mechanism 1 | Folds into the "price the draw" row: one scripted go-round sizing for Hunchback and UrbanMech, no separate UrbanMech arm |
| ≥ 1/2 `stalled` (both sides damaged) | mechanism 2 | Not a movement / reward question: the cell waits for firing control / melee; BASELINES note |
| RL or opponent in a building ≥ 30 % of drawn rounds | mechanism 3 | New row: what the building is worth (LOS / to-hit) and whether Princess can answer it |
| none of the above | mixed | Report the split; no training arm |

No training in any branch. Replays on the workstation; the box is not used.

## Setup

- Checkpoints (both seed 9401, 3M steps, UrbanMech UM-R60 mirror, Downtown):
  - `cnn-mir-urbie-downtown-coverlos__9401__20261119_163923` (`cover_requires_los: true`, current default)
  - `cnn-mir-urbie-downtown-reach__9401__20261113_110925` (old cover reward; control)
- Tool: `tools/analysis/mirror_draw_diagnosis.py --num-games 200`, each checkpoint under its own
  config, current code (connected deployment).

## Runs

No training and no box time. All on the workstation, greedy, sim, env seeds 1000–1199 (the seeds
`tools/viewer/game_viewer.py --seed` replays):

- 2026-11-24: 200 games per Downtown checkpoint with `mirror_draw_diagnosis.py`, extended for this
  entry to record both start hexes, both end hexes, line-of-sight rounds, static rounds and ammo
  left, and to group draws by the opponent's start hex.
- 2026-11-24: scratch replays counting autocannon shots per game (UrbanMech and Hunchback
  Downtown `coverlos` checkpoints, 200 games each), after the ammo counts looked wrong.
- 2026-11-24: after the ammo fix below, 200 games each of the UrbanMech Downtown (`coverlos`),
  Woodland and BattleForce 2 checkpoints.

## Results

### The draws (sim as trained)

| Checkpoint | W / L / D | never-met | stalled | one-sided |
|---|---|---|---|---|
| `coverlos` | 74 / 29 / 97 | 75 | 22 | 0 |
| `reach` (old cover reward) | 88 / 24 / 87 | 69 | 18 | 1 |

By the opponent's start hex (22 hexes; `coverlos`, the `reach` checkpoint is the same within a
few games per group):

| Opponent start | Games | W / L / D | Draw % | Where Princess ends the draws |
|---|---|---|---|---|
| (0,16) (1,15) (1,16) — the south-west pocket | 27 | 0 / 0 / 27 | 100 | (1,15) in all 27 |
| (9,15) (10,15) (11,16) (12,15) (12,16) (13,16) — the Hunchback's six | 62 | 12 / 8 / 42 | 68 | (10,12) / (9,12) in 35 |
| the other 13 hexes | 111 | 62 / 21 / 28 | 25 | — |

- **77 % of the draws are never-met** (75 of 97; 69 of 87 for `reach`), and 87 % of those come
  from the nine start hexes of the first two rows. The seven worst hexes alone (a third of the
  zone) carry 81 % / 88 % of the never-met draws.
- In never-met draws there is line of sight on 0 % of rounds, Princess is static on 97 %, the
  agent on 74 % (50 % for `reach`), and both units end 13 hexes apart. Nobody is in a building:
  0–1 % of drawn rounds for either unit. The UrbanMech's ability to enter the CF-40 buildings
  plays no part.
- **The south-west pocket is new.** It was removed from the other units' zones on 2026-11-16 as
  a sealed pocket; the UrbanMech can walk out through the buildings (its 177-hex reachable set
  is the same from (1,15) as from the north edge), so its zone kept those hexes. Princess never
  leaves: she ends at (1,15) in 27 of 27 games. Three reachable hexes have line of sight to
  (1,15): (0,16), (1,16) and (3,16), all on her side of the buildings. That is 13.5 % of all
  games drawn by deployment.
- The cul-de-sac is the Hunchback's: Princess walks to (10,12) / (9,12), which six and nine
  reachable hexes can see, and the agent waits (at (13,4) in 28 of 42 draws).
- The cover flag only moved where the agent waits ((5,7) / (4,7) / (4,9) → (13,4) / (8,0)).

By the decision rule: **mechanism 1** (≥ 2/3 never-met, ≥ 2/3 of those from ≤ 1/3 of the start
hexes, buildings < 30 %). The prediction held on all three counts.

### The stalled draws exposed a sim bug: autocannon ammo was never spent

The 22 `stalled` draws (both sides damaged, round cap reached) showed AC/10 bins still full
after 7–16 shots. `Unit.consume_ammo` / `has_ammo_for` only handled missile (`is_cluster`)
weapons, so the UrbanMech's AC/10 (10 shots), the Hunchback's AC/20 (10 shots) and the Locust's
machine guns never ran dry. Shots fired per game under the old code, 200 games each:

| Checkpoint | Games with an 11th AC shot | of the wins | of the losses | Max shots (RL / Princess) |
|---|---|---|---|---|
| UrbanMech Downtown `coverlos` | 39 (19.5 %) | 26 of 74 | 8 of 29 | 17 / 20 |
| Hunchback Downtown `coverlos` | 0 | 0 of 84 | 0 of 42 | 9 / 7 |

Fixed in this entry's commit (every weapon with an ammo bin spends a shot and stops firing when
its bins are empty; `tests/test_weapon_selection.py`; unit 1,147 passed, validation 44 passed,
stochastic seed 42 37 passed). The same checkpoints replayed with finite ammo:

| UrbanMech checkpoint | Before (source) | W / L / D after (200 games) | Win % after | Draw % after |
|---|---|---|---|---|
| Downtown `coverlos` | 74 / 29 / 97 (same seeds) | 60 / 37 / 103 | 30.0 | 51.5 |
| Woodland | 74.5 %, 2 % draws (BASELINES, 2,000 ep) | 99 / 76 / 25 | 49.5 | 12.5 |
| BattleForce 2 | 77.0 %, 1 % draws (BASELINES, 2,000 ep) | 139 / 44 / 17 | 69.5 | 8.5 |

- The never-met draws do not change (75 → 75; they fire nothing). The stalled draws grow
  (22 → 28 on Downtown, ~1 % → 8–12 % on the open boards), and now they are what the name says:
  both AC/10 bins empty in 16–18 of 17–20 open-board stalls, a Small Laser against 30 tons.
- Decided games end with 1–2 AC rounds left on each side, so a 10-round bin is binding in most
  UrbanMech games, not a tail case.
- The policies were trained with a bottomless bin and are evaluated here without retraining, so
  the drop (Woodland −25, BattleForce 2 −7.5, Downtown −7) is an upper bound on what the rule
  costs a policy that learns it. The Woodland loss rate rising from 24 % to 38 % says the
  policy's habits (firing is automatic at any range) burn the bin early.
- The Hunchback's Downtown numbers are untouched (no game reaches an 11th AC/20 shot). Its other
  cells and Trebuchet vs Hunchback were not replayed; at 3–4 AC/20 shots per decided game they
  are unlikely to move.

Caveats: the "after" Woodland / BattleForce 2 numbers are 200 games (SE ≈ 3.5) against 2,000-
episode references, not paired. The fix is covered by unit tests and leaves every existing
cross-validation green, but no validation game yet empties a bin against Java.

## Conclusion

**Mechanism 1, as predicted — and a finding the prediction did not include.**

- The UrbanMech's Downtown draws are the Hunchback's: Princess parks out of sight from nine of
  her 22 start hexes and the agent declines to go and find her. No building play, no cover
  farming, no horizon. No UrbanMech-specific training arm follows from this.
- A third of those never-met draws (27 of 75) are the south-west pocket, a deployment artefact
  the 2026-11-16 fix left in place for the one unit that can physically leave it.
- The UrbanMech scoreboard cells are measured on a sim where the AC/10 never ran out. With the
  rule in place the existing policies lose 7–25 points. Every UrbanMech number in BASELINES
  (and the UrbanMech rows of the transfer table) is flagged until retrained; the Hunchback's
  Downtown cell is unaffected.
- Ruled out: buildings as the cause; the cover reward (again); a separate UrbanMech mechanism.

## Next steps

1. **Retrain the UrbanMech column under finite ammo** (new BACKLOG row). Five mirror configs
   (Woodland, Desert, BattleForce 2, Downtown, Grasslands), seed 9401, current defaults, standard
   eval; 5 lanes × ~4–6 h. Question: what does the recipe score when the bin is finite? Predicted:
   open boards recover part of the drop (65–72, draws 5–10 %), Downtown stays draw-bound. Not
   predictable enough to skip, and it replaces invalid scoreboard cells. Needs `git push box
   master` + a container restart; take the pending box reboot first.
2. **Cross-validate an emptied bin against Java**: one scripted `validation` game in which an
   UrbanMech fires 11 times (does Java's weapon report as unfireable on the 11th; does Princess
   stop counting it). Small, before item 1's numbers are trusted to the point.
3. **The south-west pocket for Princess-as-UrbanMech**: is "can leave in principle, never does"
   a start the scoreboard should include? Options: drop hexes from which the opponent's only
   exits run through buildings, or keep them and report the cell with and without. A deployment
   decision for the user; costs 13.5 % draws on this cell either way.
4. **Price the draw** (existing row) now covers both slow units: one scripted go-round sizing on
   the six cul-de-sac starts for Hunchback and UrbanMech. For the UrbanMech do it after item 1,
   since an even AC/10 duel is worth less when the bin is finite.
5. Not proposed: an ammo-count observation feature or ammo-aware firing. That is firing control
   (Future Goal 4); this result is one more reason for it (the agent cannot hold fire).
