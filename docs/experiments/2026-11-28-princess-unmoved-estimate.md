# Princess's unmoved-enemy damage estimate: port, per-path pins, parking-cell re-read

> **Bottom line** — *Princess's unmoved-enemy damage estimate* · kind `sim-port` · verdict `ported`
> **Q:** Does porting Java's damage estimate against a not-yet-moved enemy make Princess's path ranks Java's, and close the parking-Jenner cells?
> **A:** Ported exactly: expected damage and rank match Java on all 805 stored paths. The Woodland parking cell moved +15.6 toward Java (gap -21.8 to -6.2); BattleForce 2 unchanged in wins (+15.2).

Date: 2026-11-28 · Status: concluded 2026-11-28 — **ported exactly; Woodland parking cell moved +15.6 toward Java (gap −21.8 → −6.2), BattleForce 2 unchanged in wins (+15.2) although Princess's range there is now Java's**
Git: megamek-gym branch `princess-unmoved` (port `fd9b680`, written on master `39454bf`; rebased onto master `6c1d052` 2026-11-28 as `b081b0d`; review fixes and the facing term `46e43af`), megamek `ce1c938d5f` (main checkout, not rebuilt; no bridge change)

## Question

When Princess moves before the RL unit, Java scores her paths with
`BasicPathRanker.evaluateUnmovedEnemy` (BasicPathRanker.java:233-290): the
convex area of the enemy's potential end hexes (`ConvexBoardArea`), the range
to its closest point, every weapon at range 0, her own fire only when the
whole area is in her arc (`isInMyLoS`). The sim used the exact reachable hexes
and a per-hex 240° cone (BACKLOG row "Port Princess's unmoved-enemy damage
estimate"). Does the port make her ranks Java's on such decisions, and does it
close the parking cells of [2026-11-28-stationary-jenner](2026-11-28-stationary-jenner.md)
(scripted parking Jenner, sim − Java +15.4 on BattleForce 2 (3,13), −21.8 on
Woodland (6,5))?

## Decision rule (written before the sim-only re-read)

Per cell, sim-only on the port (1,000 games, the seeds of the `e79768e`
records, whose sim is master's), against the stored Java records (200 games):

- **closed**: |sim − Java| ≤ 5 win points;
- **moved**: the paired change against the `e79768e` sim records (same seeds)
  is ≥ 3 points toward Java with |z| ≥ 2, the gap still > 5;
- **no**: neither — the gap is elsewhere (`MoveToContact`, the other known
  unported piece, next).

Prediction: **no or moved, not closed**. The path-score entry
([2026-11-25-princess-path-scores](2026-11-25-princess-path-scores.md)) moved
whole Woodland games < 2 points with a scratch form of the same terms;
against a parked unit she moves first in about half the rounds, and the row
itself says the estimate is what *triggers* `MoveToContact` (her long-range
paths), which stays unported.

## Port and pins

See `docs/sim-status.md` "Moved / unmoved enemy evaluation" and
`tests/test_princess_unmoved.py`.

## Results

All measured here, 2026-11-28, workstation (3 threads).

### Per-decision pins (`tests/test_princess_unmoved.py`)

| fixture (unmoved-enemy decisions) | before (master `39454bf`) | port (`fd9b680`) |
|---|---|---|
| herding fixture (Woodland six mirrors + Desert Mountain 2), every stored ranked path | rank exact on 84 of 811 | expected damage exact on all 805; rank exact on 662, off by the facing term only on 143 |
| same, Java's pick first under the sim's order where every stored rank is exact | 23 checkable | 566 of 566 checkable |
| path fixture (four boards), every stored path's expected damage | — | exact on 354; Downtown's 22 with the RL unit in depth-2 water exact once its jump MP is removed there (deep-water jump rule, not ported) |
| physical fixture, RL unit's potential end positions vs Java's set | 142 of 150 (legal list) | 145 of 150 (the five: Java's cached set) |

The facing term (`FacingDiffCalculator`) was a separate gap at `fd9b680`:
the sim rounded the bearing half to even (a hex due west: 4; Java's
`Coords.direction` `Math.round`: 5) and added rear armor to the side bias
(Java: front only). Ported in the review round (section "Review round" below):
all 805 rank-exact.

Two neighbouring pieces were needed for exactness and are in the port: the
AMS counts in `getMaxDamageAtRange` (damage 2 within one hex; the herding
fixture's moved-enemy Preta decisions go rank-exact 35 → 118 with it; the
term is shared with the moved-enemy estimate, so it also changes her
moved-enemy ranks of a Preta within one hex and, through `reply.py:208`, the
`princess_reply_channels` / `princess_reply_ghost` / `predicted_reply_oracle_hex`
/ `predicted_reply_correct_prob` planes of Preta pairings at range ≤ 1:
checkpoints trained with those blocks see shifted inputs), and
the RL unit's potential end positions come from Princess's enumerator
(`candidate_paths`), not the RL legal list (also the flank-kick input).

### Parking cells, sim-only re-read (1,000 games, same seeds as the `e79768e` records; Java 200 stored)

| cell | sim before | sim port | paired change (z) | Java | gap before → port (z) | fire range before / port / Java | Princess range at H before / port / Java | report flags before → port |
|---|---|---|---|---|---|---|---|---|
| BattleForce 2 (3,13) | 76.4 | 76.2 | −0.2 (−0.1) | 61.0 | +15.4 → **+15.2 (+4.1)** | 2.62 / 3.02 / 3.12 | 2.45 / 3.21 / 3.01 | 8 → 7 |
| Woodland (6,5) | 53.7 | 69.3 | **+15.6 (+8.1)** | 75.5 | −21.8 → **−6.2 (−1.8)** | 1.57 / 2.29 / 2.69 | 1.04 / 1.71 / 1.87 | 17 → 1 |

Decision rule: Woodland **moved** (≥ 3 toward Java, z +8.1, gap 6.2 > 5 by
1.2 points; within 2 SE of Java); BattleForce 2 **no** (wins unchanged), though
the distance signature the stationary-Jenner entry named closed there
(Princess's range at the parked hex 3.21 vs Java 3.01). BattleForce 2's
remaining flags are the RL Jenner's deaths: Java kills it by engine hits in
13.5 % of games, the sim in 1.9 % (z −7.8); RL hit points lost per round at
the parked hex 3.59 vs Java 5.01 — damage dealt to a unit in depth-1 water,
not where Princess stands.

Speed (`tools/validation/game_hash.py time`, 4 games × 35 cells, pure-Python
pathfinder, 3 jobs; the games differ between trees): 13.9 → 14.5 ms per step
step-weighted, within the spread of different trajectories; the RL unit's
paths are now enumerated with Princess's enumerator instead of the legal-move
enumerator (one search either way).

## Review round (2026-11-28): fixes and the facing term

An independent review ("merge after listed fixes", no rule found wrong). All
measured here, workstation, ≤ 4 threads, on `46e43af`.

**Facing term ported** (`princess._facing_diff`, `_armor_bias`): the desired
facing is Java's `Coords.direction` (`firing.java_hex_direction`, Coords.java:
388-390, 438-458) plus the side bias from the front armor
(`FacingDiffCalculator.getBiasTowardsFacing`, FacingDiffCalculator.java:179-196;
`Entity.getArmor(loc)` = front, Entity.java:3944-3946; −3, `ARMOR_DESTROYED`,
for a destroyed / blown-off location, Entity.java:7419-7422, Mek.java:1771-1776).
The six decisions the author's test-side port left inexact were **not** a
property of Java's arithmetic but of the platform's: Java's `Math.atan` is
fdlibm's (`StrictMath.atan`), glibc's `atan` is correctly rounded, and at the
quotient tan(π/6) − 1 ulp (two columns, three rows apart) glibc returns one ulp
more, so `Math.round(radian / HEX_SIDE)` gives 1 where Java gives 0 (verified:
OpenJDK 17 `Coords.direction` on megamek `ce1c938d5f` classes returns 0 for all
five hex pairs involved, 0.4999999999999999 sides). `firing.java_atan` is a
step-for-step port of fdlibm's `s_atan.c`: bit-exact against Java on 200,000
random arguments (glibc differs on 1,130), and `java_hex_direction` equals
Java's `Coords.direction` on all 1,182,656 ordered hex pairs of a 32 × 34
board. `java_hex_direction` also serves the fire plan's damage direction
(`firing._damage_direction`), which changes at those boundaries too.
`princess._hex_direction` (the board's rounded bearing; 2,641 of the 73,712
ordered pairs of a 16 × 17 board differ from Java's) stays for the scripted
policies and reply-ghost facing guesses that use it; its docstring no longer
claims to be Java's.

| herding fixture, unmoved-enemy decisions | `fd9b680` | `46e43af` |
|---|---|---|
| every stored path's rank exact | 662 of 805 (143 off by the facing term) | **805 of 805** |
| Java's pick first (checkable) | 566 (54 ties > 20 stored, 42 sim path above) | **750** (55 ties > 20 stored, 0 above) |
| moved-enemy Woodland decisions, ranks exact with the anchor | 556 (exact choice 510) | 759 (exact choice 746; 51 not rank-exact) |
| tie fixture: Java's move at the sim's best rank | 608 | 613 |
| path fixture: rankers agree on the best rank's tie (Woodland / Desert) | 213 / 153 | 219 / 157 |

The "6 on a 30° boundary" (now fixed) and every other count above are pinned in
the tests as new values; no assertion was loosened (the `% 50` check is gone:
ranks compare exactly).

**Filters, pinned** (`tests/test_princess_unmoved.py`): `_herding_cases` keeps
805 of the herding fixture's 2,212 decisions — dropped: RL unit moved or
immobile 1,146; not `Engaged` (MoveToContact) 211; her unit already moved / a
stale list / no logged heat map / `_skip` 34; her MP not Java's (jet damage)
16; none for a stored path missing from the sim's candidates. The four-board
test compares 7,253 stored paths of 376 decisions — dropped: RL moved or
immobile 336, her unit moved / stale 11, MP 3, and 197 stored paths of 35
MoveToContact decisions that are not sim candidates (her long-range paths, not
ported; asserted MoveToContact; one such decision keeps none).

**Enemy-damage term per path: not pinnable on the existing data.** The
`rl.debug.paths` dump (`Princess.rlPathsDump`, Princess.java:2880-2890) writes
rank and `getExpectedDamage()` per ranked path; `enemyDamageTaken`
(BasicPathRanker.java:896-898) goes into the path's score map, which the dump
does not write. The unconditional `[rl-princess-debug]` log line prints it for
the best path only at two decimals and is not kept in `runs/princess_paths/`.
A new collection with the existing dump would not add it, so none was made. It
is pinned per path only through the rank, which is now exact on every stored
path (an error would need to cancel exactly against another term).

**AMS ammunition** (`Unit.has_ams_ammo`): Java counts usable shots
(`Entity.getTotalAmmoOfType`, Entity.java:4605-4614 → `getUsableShotsLeft`,
Mounted.java:787-792: 0 for a destroyed or missing bin). The sim already
emptied such bins (`_apply_critical_choice`, `_destroy_location`); the method
now also checks the hit flag and the location, and a test drives both states
through the sim's own damage code (no behaviour change).

**`tests/sim_validation/test_princess_behavior.py`** now ranks her candidate
paths (`candidate_paths` + `validate_paths`, as `Game._opponent_moves`) against
the RL unit's potential ends (`candidate_paths`, ends passed). It is used only
by `tools/validation/validate_sim.py --only princess_behavior`, which was
crashing on round 1 (the bridge sends empty `prev_round_enemy_*` lists; fixed)
and — run from `tools/validation` without `PYTHONPATH` — imports the main
checkout's `megamek_gym` / `tests` (editable install), not a worktree's. With
`PYTHONPATH=<worktree>`: one game, 8 compared rounds, hex match 87.5 %, full
75 %, Java's destination among hers 8 / 8; four more 20-round games: hex match
0.50 / 1.00 / 0.83 / 0.50 (a measurement, as the module says; Princess's Java
games are not reproducible).

**Multi-opponent: not reproduced.** Java recomputes an enemy's potential set
after one of her units moves only when that unit's new or old hex is among
the enemy's potential locations at facings 0–4 (`Precognition.markUnitAsDirty`,
Precognition.java:583-650; `PathEnumerator.getEntitiesWithLocation`,
PathEnumerator.java:118-141); the sim recomputes it for every decision. Not
ported (docs/sim-status.md).

**Labels.** The tie fixture's `KNOWN_ABOVE` causes (three Jenner decisions,
incl. the new seed 39 / round 2) are relabelled *unverified*: that fixture
stores no Princess behavior, so MoveToContact is a guess.

**Game-hash digests**: the 15 `tests/test_game_hash.py` digest failures (the
port changes trajectories) are deferred to the batched re-record at merge;
unit suite on `46e43af` (4 workers): 1,776 passed, 15 failed — exactly the
same 15 as on `fd9b680` (8 reference cells × 2 pathfinder forms minus the
unchanged ones: `locust_bf2`, `jenner_downtown_sprint`, `jenner_bf2_jumpaction`,
`urbie_desert` random cells and `locust_bf2_long`, `hbk_downtown_long` long
cells, each compiled + Python, plus the three gate controls that replay a
reference cell: `test_gate_notices_a_python_sift_change[unperturbed]`,
`test_gate_notices_a_compiled_tie_break[java_sift]` / `[output_tie]`). The
references are not re-recorded on this branch.

### Parking cells after the facing term (sim-only re-read, 1,000 games, same seeds; Java 200 stored)

Same command and seeds as the `fd9b680` re-read (`fortress_parity.py`,
`--backends sim`, 1,000 games, 3 workers), the `e79768e` Java records; sim
records in the session scratchpad (`park2/`). The facing term is the only
rule change between the two sim columns.

| cell | sim `e79768e` | sim `fd9b680` | sim `46e43af` | paired vs `fd9b680` (z) | games changed (outcome / rounds) | Java | gap now (z) | Princess range at H `fd9b680` / now / Java |
|---|---|---|---|---|---|---|---|---|
| BattleForce 2 (3,13) | 76.4 | 76.2 | 76.3 | +0.1 (+0.3) | 9 / 51 | 61.0 | +15.3 (+4.2) | 3.21 / 3.21 / 3.01 |
| Woodland (6,5) | 53.7 | 69.3 | 69.1 | −0.2 (−0.5) | 20 / 79 | 75.5 | −6.4 (−1.9) | 1.71 / 1.70 / 1.87 |

The decision rule's verdicts stand (Woodland moved, BattleForce 2 no): the
facing term changes trajectories in 5–8 % of games and no cell's win share.

## Conclusion

Prediction partly wrong: the port **moved** the Woodland cell by 15.6 points
(predicted < 5) and left BattleForce 2's win share where it was, while
making Princess's distance to the parked unit Java's on both boards. The
estimate was the carrier of the Woodland gap (she no longer sits adjacent on
the hill); on BattleForce 2 the remaining +15 is not Princess's position.

## Next steps

- BattleForce 2 parking cell: why Java's Princess kills a Jenner parked in
  depth-1 water by engine hits 7× as often (critical hits through partial
  cover / hit table in water, or Princess's fire plan against it). Split the
  stored Java records' damage by location against the sim's.
- Facing term: done in the review round (all 805 rank-exact).
- `los._radian` / `_degree` (Coords.radian / degree for LOS and hit tables)
  still use the platform's `math.atan` and Python's half-to-even `round`;
  Java uses fdlibm and `Math.round` half up (proposed BACKLOG row: check on
  the boundary pairs, `firing.java_atan` is the drop-in).
- `MoveToContact` (the trigger now fires as in Java: every path at zero
  damage when the RL unit is close and unmoved).
