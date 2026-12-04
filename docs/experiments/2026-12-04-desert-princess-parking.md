# Desert Mountain 2: why Princess parks out of sight

Date: 2026-12-04 · Status: **in progress** (design committed before any quoted number)
Git: megamek-gym: this entry committed before any quoted measurement; sim measurements from a clean worktree at
`f39217e` (last sim commit `48b8cbe`: the `rl-physical-api` merge, default `rl_physical: none` leaves games identical to
the checkpoints' sim `39f3d84` by hash, [2026-12-04-scoreboard-cap80.md](2026-12-04-scoreboard-cap80.md)), compiled
pathfinder built for it (fingerprint `82d9db2d1d6c7169`), main checkout's venv interpreter. megamek: Java measurements
from a pinned worktree of branch **`rl-mtc-dump` at `4496dba65f`** (not on megamek `main`: it adds the long-range /
`MoveToContact` dump lines of `rl.debug.paths`; its base `ce1c938d5f` differs from `main` `2514e5fd00` by bridge
records only, no Princess behaviour), `megamek/data` symlinked. Workstation, ≤ 6 processes, JVM ports 26000–27999. No
training, no rule change.

## Question

User, 2026-12-04: on Desert Mountain 2 about 2,000 greedy scoreboard games never end even at 160 rounds; in two thirds
Princess is parked out of sight of the RL unit, and 857 never had line of sight at all (cap-80 entry, carried over).
*Why does Princess not come to the fight — impassable terrain, or something else? (A similar thing was seen on
Downtown.)* Establish the mechanism on states, not a label:

1. **Reachability.** Where does she park, where is the RL unit; is there a legal path for her unit (its MP, the
   elevation changes) from her parking hex to a hex with line of sight to the RL unit within weapon range, and in how
   many turns?
2. **Her decision.** At those decisions: which list she ranks (unit paths, `Engaged` / long-range list,
   `MoveToContact`), what her candidates are, how staying ranks against approaching and which terms of her path score
   decide it; does she rank anything that moves her toward the enemy at all?
3. **Java.** Does Java's Princess do the same in the same states? Compared on the same states, not inferred.
4. **Downtown.** Same mechanism as the urban case (BACKLOG rows 'Sim's UrbanMech Princess never leaves the Downtown
   south-west pocket; Java's does', 'Princess stalls short of line of sight against a unit that does not come')?
5. **The policy's part.** Where the RL unit stands, whether it hides; by unit.

Scope: the largest class first — UrbanMech and Hunchback Desert, class **P** (Princess parked out of sight). 4–5 as far
as that reading carries. Not in scope: fixing anything, training arms, recipe / start-zone changes.

## Design (cheapest first)

**A. Where (records, carried over).** The cap-80 run-1 records (`runs/analysis/cap80_1204/rec/run1_cnn-mir-*-desert-*`):
for every game still drawn at 160 in class P over rounds 151–160, Princess's and the RL unit's hex at round 160, the
round from which she stays on it, whether the game ever had line of sight.

**B. Reachability (sim rules, minutes).** From each dominant (parking hex, RL hex) pair: breadth-first search over
(hex, facing) states, each turn's moves = the sim's legal move list of her unit (`movement.enumerate_moves`, the RL
unit blocking, walk / run, every start facing), until an end hex with line of sight to the RL unit's hex (either
direction, the sim's `LosTable`) within her longest weapon range (UrbanMech AC/10 15, Hunchback AC/20 9). Reported:
turns needed (∞ = impassable).

**C. Her decision procedure (sim, policy-free).** The RL unit stands on its north-edge hex (outcome-parity's
`park:X,Y` policy: go to the hex, stand, face the enemy), Princess starts from every hex of her south strip, 40 rounds,
seeded; every Princess decision logged: her hex, whether the RL unit had moved (initiative: `evaluateMovedEnemy` vs
`evaluateUnmovedEnemy`), her behaviour (`Engaged` / `MoveToContact`), the list she ranks, her long-range path(s) with
their pruned (one-turn) path, decorations and similar unit paths, the top-ranked paths with the terms of her score
(bravery, aggression = 2.5 × hex distance, herding, facing = 50 × facing difference, fall). Reading: at the parking
hex, what ranks first and the score difference between it and the best path that leaves toward the enemy.

**D. Java on the same states (JVM, last, fewest states).** megamek worktree above, `rl.debug.paths` on
(`MEGAMEK_RL_DEBUG=paths`), the scripted RL unit parked on the same north hex, Princess pinned to the same south start
hexes, 40 rounds, forced withdrawal off, one fresh JVM per game:
- **D1 whole games**: per unit, 8 start hexes × 2 games; per game: Princess's hex per round, first line of sight,
  where she ends, how long she has stood there. Same starts in the sim (C) for the side-by-side.
- **D2 decisions**: every Java decision at the parking hex replayed in the sim on Java's stored state (the
  `tests/test_princess_longrange.py` machinery: Java's state, Java's logged herding anchor) — same behaviour, same
  list, Java's pick first under the sim's order?

## Decision rule (pre-registered)

- **Q1**: *impassable* if no (hex, facing) sequence reaches a line-of-sight hex in 10 turns; else *reachable in N
  turns*.
- **Q2**: the mechanism is named by the term(s) whose difference between the first-ranked staying path and the
  best-ranked path that makes progress along her long-range path exceeds the rest of the score difference.
- **Q3 (verdict)**: let *p_sim* / *p_java* = share of D1 games in which Princess ends the 40 rounds on a hex without
  line of sight to the RL unit, having stood there ≥ 10 rounds. **Java parks too** if *p_java* ≥ ½ *p_sim*;
  **sim only** (fidelity error, outranks every experiment on these cells) if *p_java* ≤ ¼ *p_sim*; between →
  *mixed*, reported with the per-start split. D2 corroborates: sim pick = Java pick on ≥ 90 % of Java's parked
  decisions → the port reproduces her there; any disagreement is reported as a reproducible state.
- **Harness**: Java seeded games against the real Princess are not reproducible run to run (identity-hash tie-breaks);
  one fresh JVM per game; if Java looks odd, the harness is suspected first (the reused-JVM Princess precedent).

## Predictions (written before any quoted measurement)

1. Not impassable: the ridge is walkable round on both flanks; reachable in 1–3 turns (75 %).
2. She ranks staying first because the aggression term reads straight-line hex distance: every path round the ridge
   first increases it, and the long-range path's first turn does not beat staying (70 %).
3. Java parks too (*p_java* ≥ ½ *p_sim*) (65 %): the long-range list and its ranking were ported and pinned on Java
   decisions on this board.
4. Downtown south-west pocket: a different trigger (one Java game says Java walks out there), Desert is not the same
   case (50 %).
5. Policy: the slow units stand on a north-edge hex out of her sight and wait; not unit-specific beyond speed (60 %).

## Runs

## Results

## Conclusion

## Next steps
