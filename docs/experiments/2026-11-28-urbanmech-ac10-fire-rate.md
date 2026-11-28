# UrbanMech AC/10 fire rate, sim vs Java (both-scripted games)

Date: 2026-11-28 · Status: in-progress
Git: entry on master; measured on a clean worktree at `bcb0f97` (`megamek_gym/` identical to sim `8d67aeb`, the [dual residual](2026-11-28-dual-residual.md) sim); megamek `ce1c938d5f` (main checkout, read-only)

## Question

BACKLOG "UrbanMech AC/10 fire rate, sim vs Java" (proposed in the dual-residual close-out). In
whole `dual` games (both UrbanMechs scripted, firing by the automatic Princess fire plan on both
backends) the sim's UrbanMech fires its AC/10 in 0.83 / 0.78 of armed unit-rounds at ≤ 3 / 4–6
hexes against Java's 0.64 / 0.65 (BattleForce 2 and Woodland alike; *carried over*). In which
firing phases does Java hold an AC/10 shot that the sim fires (or count differently), and what is
the differing input or rule?

`best_firing_plan` is validated per firing phase (`tests/test_val_fire_plan.py`), so the gap is one
of three things:

- **(I) instrument**: a "shot" or an "armed unit-round" means different things in the two records.
  The dual-residual counter (`shots.py`) reads a shot as a 1–5 drop of the pooled ammunition count
  between two per-round rows and "armed" as a count > 0, with the row's firing distance.
- **(P) plan or an input to it**: on the same state the sim's plan includes the AC/10 and Java's
  does not (to-hit, line of sight, arc, conservation, fireability).
- **(S) states**: the plan agrees state by state, but the sim's games reach states in which the
  AC/10 can fire more often (line of sight, an intact arm, arcs after the move).

## Design

One collection answers all three, per firing phase and unit.

- **Java**: `dual` UrbanMech mirror games through `outcome_parity.JavaLane` (the tool's scripted
  policy, standoff 1 / 4 / 7 drawn per seed, ε 0.2, 40-round cap, start (8,1) / (8,16), reused JVM,
  no Princess), each observation kept (units, `firing_report` with the sent `fire_plan` and the
  per-weapon to-hit numbers). 160 games a board, BattleForce 2 and Woodland, seeds 0–159, 4 lanes,
  ports 20000–20003. Per phase: Java's plan (AC/10 in it or not), Java's ammunition drop over the
  phase, the AC/10's to-hit number and reason, and `firing.best_firing_plan` on the reconstructed
  Java state (the `tests/sim_validation/fire_plan.py` helpers).
- **Sim**: `outcome_parity.play_sim_game` (unchanged rules; seeds reproduce the stored dual-residual
  records exactly), with a scratch wrapper around `Game._resolve_firing` recording each unit's plan
  per phase: 1,000 games a board, seeds 0–999.
- Both: the dual-residual counter run on the same games, so the per-phase numbers are tied to the
  quoted rates.

Scratch scripts (`java_collect.py`, `java_phases.py`, `sim_phases.py`, `read.py`) and records in
the session scratchpad; not in the repo.

## Decision rule (fixed before the measuring runs)

Gap G = sim − Java AC/10 rate per armed unit-round at ≤ 6 hexes by the dual-residual counter on
these games (pooled over the two boards).

1. **Instrument first.** On each backend, the counter's "shot" against "AC/10 in the plan sent"
   per phase, and its "armed" against "ammunition > 0 and the AC/10 usable (weapon and arm
   intact)". If recounting both backends by the plan with a usable AC/10 as the denominator moves G
   by ≥ ½ G → **(I)**, naming the definition.
2. **Plan.** On Java's states, the share of armed phases in which the sim's plan and Java's plan
   disagree on the AC/10. ≥ 2 % of armed phases at ≤ 6 hexes, or accounting for ≥ ¼ G → **(P)**,
   split by cause (to-hit number differs, fireability, line of sight, conservation) with the Java
   rule named by file:line.
3. **States.** Otherwise **(S)**: compare per-phase covariates between the sim's and Java's own
   games at ≤ 6 hexes (line of sight, AC/10 usable, the AC/10 to-hit number / in range / in arc
   after the move) and name the one that accounts for the largest share of G.

Several can fire; each is reported with its share of G.

## Prediction

The row's: a fire-control input (ammunition conservation or the arc after the move), not the plan
search (55 %). Mine: the per-phase plan agrees with Java on Java's states (the validated
fixtures), and the gap is in the counter or the states — (I) or (S) 65 %, (P) 35 %; the most
likely single item is the denominator ("armed" counts a unit that still has rounds but has lost
the arm carrying the AC/10).

## Runs

## Results

## Conclusion
