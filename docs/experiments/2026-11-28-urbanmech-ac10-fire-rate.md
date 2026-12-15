# UrbanMech AC/10 fire rate, sim vs Java (both-scripted games)

> **Bottom line** — *UrbanMech AC/10 fire rate, sim vs Java* · kind `validation` · verdict `measured`
> **Q:** In which firing phases does Java hold the UrbanMech AC/10 shot the sim fires, and why?
> **A:** Mostly the instrument: Java's bridge counts ammo in a destroyed torso; on intact bins the gap falls 12.7 to 3.5 points. BattleForce 2's remaining 7.2 is water (hull breach, line to prone units). Fire control agrees.

Date: 2026-11-28 · Status: concluded 2026-11-28 — **mostly the instrument (I), and on BattleForce 2 a water residual (P).** Java's observation keeps reporting the rounds of a bin in a destroyed right torso (`ObservationBuilder.java:631` writes `getBaseShotsLeft()`, not `getUsableShotsLeft()`), so the counter's "armed" includes 11.6–12.8 % of Java phases in which the UrbanMech has no right torso, no right arm and no AC/10; the sim zeroes that bin. Counting both backends on a bin in an intact location moves the pooled gap from +12.7 to +3.5 points (72 %): Woodland −0.3, BattleForce 2 +7.2. Of BattleForce 2's +7.2, +4.4 is the plan on Java's own states: a Java AC/10 that cannot fire with its arm intact after a prone stay in water (hull-breach candidate, 3.0 % of phases) and no line of sight to or from a prone unit in depth-1 water in Java (1.3 %). Plan search and conservation agree with Java on every Woodland phase but one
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

Workstation, 2026-11-28. Clean worktree at `bcb0f97` in the session scratchpad (`ac10/wt`, imported
`megamek_gym` checked to be the worktree's); megamek `ce1c938d5f`, main checkout, not edited or
recompiled.

- Java: 320 games (BattleForce 2 and Woodland, seeds 0–159 each), 4 reused-JVM lanes, ports
  20000–20003, 0 failed seeds; 12 `bridge closed` retries in all (replayed; other agents' JVMs
  were running). 6,000 BattleForce 2 / 7,700 Woodland unit-phases in the analysis.
- Sim: 1,000 games a board (seeds 0–999), 4 workers. The 12 seeds spot-checked reproduce the stored
  dual-residual records' traces exactly.
- Scripts: `java_collect.py`, `java_phases.py`, `sim_phases.py`, `read.py`, `unusable.py` (scratch).

## Results

Everything here was measured in this entry. Rates are AC/10 shots per armed unit-phase at a firing
distance of ≤ 6 hexes. The counter's rate is the dual-residual definition, run unchanged on these
games.

### 1. The counter reproduces the gap and matches the plans

| | BattleForce 2 sim / Java | Woodland sim / Java |
|---|---|---|
| counter rate ≤ 3 / 4–6 | 0.817 / 0.656, 0.782 / 0.631 | 0.824 / 0.728, 0.730 / 0.634 |
| counter rate ≤ 6 (G) | 0.796 / 0.641 (**+0.155**) | 0.764 / 0.671 (**+0.094**) |
| AC/10 in the plan sent, same phases | 0.801 / 0.644 | 0.767 / 0.671 |
| counter "shot" vs plan, phases that disagree | — / 13 of 2,934 | — / 9 of 2,820 |

The counter's "shot" is Java's plan (and the sim's). So a shot is counted correctly; the question is
the denominator.

### 2. Instrument: "armed" includes a bin in a destroyed location in Java

Java armed phases at ≤ 6 hexes in which the AC/10 cannot fire (`firing_report.rl_weapons`
`can_fire` false), by cause:

| | BattleForce 2 | Woodland |
|---|---|---|
| right arm destroyed (internal ≤ 0) | 0.187 | 0.207 |
| … of which the right torso is destroyed too | 0.116 | 0.128 |
| AC/10 critical, arm intact | 0.016 | 0.004 |
| crew unconscious / shut down | 0.011 | 0.007 |
| none of these (arm, weapon, crew intact) | 0.048 | 0.000 |

Over all unit-rounds the arm is gone as often on both backends (Java 0.105 / 0.112, sim 0.099 /
0.097; 14–16 % of unit-games lose it, median round 10–12). But with the arm gone, Java's unit still
reads "armed" in 85–88 % of its rounds, the sim's in 28–34 %. The UrbanMech's bin sits in the right
torso; when the right torso goes, so does the right arm (and the AC/10). The sim zeroes the bin
(`firing.py:1609-1613`); Java's bridge writes `ammo.getBaseShotsLeft()` (`ObservationBuilder.java:631`)
— the raw counter, not `getUsableShotsLeft()` (`Mounted.java:787-792`, 0 for a destroyed or missing
mount), with the bin's `destroyed` flag written beside it but not read by `outcome_parity._norm_from_dict`.
(`outcome_parity._ammo_firing_share`'s docstring already notes this for total ammo used.)

Recounted with "armed" = rounds in a bin whose location is intact:

| | sim | Java, counter | Java, bin intact | G before → after |
|---|---|---|---|---|
| BattleForce 2 | 0.801 | 0.644 (n 2,934) | 0.729 (n 2,593) | +0.155 → **+0.072** |
| Woodland | 0.767 | 0.671 (n 2,820) | 0.770 (n 2,458) | +0.094 → **−0.003** |
| pooled | 0.784 | 0.657 | 0.749 | +0.127 → **+0.035** (72 % of G) |

With "armed" = AC/10 usable as the denominator, the rate given line of sight is equal: 0.959 / 0.964
(BattleForce 2), 0.949 / 0.957 (Woodland). By rule 1: **(I)**.

The same artifact is in the dual residual's bin-state rows. On these games, at one start pair, "capped
with both bins empty" is Java 0.231 by the counter and 0.294 counted on usable rounds, against sim 0.355
(BattleForce 2); Woodland 0.306 / 0.369 against 0.398. Half the BattleForce 2 gap in that row is the
counter.

### 3. Plan on Java's states: water on BattleForce 2

`best_firing_plan` on the reconstructed Java state, phases with a bin intact, ≤ 6 hexes:

| | BattleForce 2 | Woodland |
|---|---|---|
| Java's plan / sim's plan on the same state | 0.729 / 0.773 (+0.044) | 0.770 / 0.771 |
| sim fires, Java's AC/10 `can_fire` false, arm / weapon / crew intact | 0.030 | 0 |
| sim fires, Java "LOS blocked by terrain" (a prone unit in or next to depth-1 water) | 0.013 | 0.0004 |
| sim fires, Java "Target underwater" / "Weapon cannot fire underwater" | 0.002 | 0 |
| Java fires, the sim does not | 0.001 | 0 |

By rule 2: **(P)** on BattleForce 2 (4.4 % of phases, 61 % of the board's remaining +0.072, 28 % of its
original G); nothing on Woodland. The +0.028 left on BattleForce 2 is the states (how often a unit sits
in that water condition).

- **`can_fire` false with everything intact** (BattleForce 2 only): 141 of the 158 Java phases follow a
  stay prone in depth-1 water by that unit (the rest have no stay seen at a round boundary). This fits
  Java's hull breach — `TWGameManager.breachCheck` (`TWGameManager.java:23315-23421`: a submerged
  location breaches on 10+ when damaged, `TWDamageManager.java:1149`, or at once without armor on
  entering water, `TWGameManager.java:8395-8435`; `breachLocation` sets its mounts breached, `TWGameManager.java:23464`, and
  `Mounted.canFire` refuses a breached mount, `Mounted.java:1212`). The sim has no breach rule (no
  `breach` in `megamek_gym/sim/`). **Candidate**: the bridge does not report a breach, so it is not
  confirmed here.
- **No line of sight to / from a prone unit in depth-1 water**: Java reports "LOS blocked by terrain"
  where the sim's LOS table has a line (34 phases). Not looked into further.

### 4. Incidental: to-hit against a unit standing in depth-1 water

On BattleForce 2 the AC/10 to-hit numbers differ in 213 of 2,934 armed phases (Woodland 3): the target
standing in depth-1 water and the attacker on dry ground (255 of 255 such pairs in all phases) — the sim
adds +1 for partial cover and Java does not; with the attacker in water too Java does (37 of 44). It
does not change the plan (the weapon is still fired), only the hit chance. Not in this question's
scope; proposed as a row.

## Conclusion

1. **The fire-rate gap is mostly the counter.** In Java a UrbanMech that has lost its right torso
   still reports its AC/10 bin's rounds (`ObservationBuilder.java:631`, `getBaseShotsLeft()`), so the
   dual residual's "armed unit-round" counts 12 % of Java phases in which there is no AC/10. Counted
   on a bin in an intact location, Woodland agrees (−0.3 points) and the pooled gap falls from +12.7
   to +3.5 points.
2. **What is left is BattleForce 2's water**, +7.2 points, of which +4.4 is the plan on Java's own
   states: an AC/10 Java will not fire after a prone stay in water (hull-breach candidate,
   `TWGameManager.java:23315`; no breach rule in the sim) and no line of sight to a prone unit in
   depth-1 water in Java. Fire control itself (plan search, conservation, arcs) agrees with Java on
   every Woodland phase but one.
3. Against the prediction: mine ((I) or (S) 65 %, the denominator as the most likely single item) was
   right on the branch, but the denominator is a destroyed bin, not a lost arm with a live bin; the
   row's (a fire-control input, 55 %) was wrong for Woodland and half right for BattleForce 2 (a
   water input to fireability / line of sight, not conservation or arcs).
4. For the dual residual: its "capped with both bins empty" (37.4 / 22.5) and "a bin ran dry" rows
   overstate the sim–Java difference; its outcome shares (DRAW +8.5 on BattleForce 2) are
   unaffected. The BattleForce 2 draw excess now has a water lead (breach / line of sight), which fits
   the Woodland control agreeing.

## Next steps

Added to BACKLOG as `proposed (2026-11-28)`:

1. **Count usable ammunition in outcome parity** — tooling: read the bin's `destroyed` flag (or its
   location's internal) in `_norm_from_dict`, or have the bridge write `getUsableShotsLeft()`; re-read
   the dual residual's bin rows. Minutes.
2. **Hull breach in depth-1 water** — confirm with a bridge breach field / game report (the bridge
   reports none today) on BattleForce 2 prone-in-water states, then port `breachCheck` /
   `breachLocation` into the batched sim update. Workstation, a bridge dump first.
3. **Line of sight to / from a prone unit in depth-1 water** and **partial cover for a target standing
   in depth-1 water fired at from dry ground** — `test_val_los` / `test_val_fire_plan` style fixtures on
   BattleForce 2's water hexes. Workstation, under an hour.
