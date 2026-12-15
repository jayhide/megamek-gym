# Princess's physical-attack choice and to-hit, ported from Java

> **Bottom line** — *Princess's physical-attack choice and to-hit, ported* · kind `sim-port` · verdict `ported`
> **Q:** Do the sim's kick and punch choice and to-hit match Java's physical calculator after porting the review's findings?
> **A:** Pinned exactly on 627 real-Princess decisions. Whole games mixed: hit rate equals Java's in every cell, physical damage moves toward Java in 5 of 6 units (Preta away); RL wins Preta -7.8, Locust +3.3.

Date: 2026-11-25 · Status: concluded 2026-11-25 — **ported and pinned exactly on 627 real-Princess decisions; whole games: mixed by the rule — Princess's physical hit rate now matches Java's in every cell (Preta 0.63 → 0.74, Java 0.74), physical damage per game moves toward Java in 5 of 6 cells and away in the Preta's (37.5 → 42.7, Java 37.3: more attacks per game, not the rule); RL wins Preta −7.8 (z −4.3), Locust +3.3 (z +3.2), others within 2**
Git: megamek-gym branch `melee-choice` off `b553e35`; megamek `81194c0c13` + scratch hook
`scratch/melee-dump` (scratch worktree, main `../megamek` not touched)

## Question

An independent review of `megamek_gym/sim/melee.py` found three mismatches with Java: (1) Princess's
choice of physical attack (`melee.select_best_physical` vs `PhysicalCalculator.getBestPhysicalAttack`:
kick-miss and target-fall terms, `punchThroughMod`, evaluation order and ties, the double punch's
damage, the odds table, punches with an arm without a lower actuator, the punch arc on the torso
facing); (2) the small cockpit's +1 on kick / punch to-hit, which Java does not add; (3) a kick at a
standing target one level down, on Java's punch table. Port all three, pinned on Java decision by
decision, then read what they change in whole games.

## Hypothesis and prediction

- The port is decided by an exact per-decision test against Java (legality, to-hit, table, damage,
  choice, score), not by the reading.
- Prediction for the whole-game reading: Princess already attacks in nearly every adjacent round
  (the class of attack — kick / punch / none — agreed with Java's in 293 of the first 302 fixture
  decisions before the port), so the **attack share per adjacent round moves < 0.03** per cell.
  What moves is the to-hit: the Preta's −1 (no small cockpit) raises its kick hit rate, so its
  **physical damage per game rises** (≈ +10 %); the woods term found with the fixture (+1 / +2 at a
  target in woods, absent from the sim) lowers it for the other units (a few %). RL win share moves
  ≤ 2 points per cell, Preta down.

## Decision rule (fixed before the whole-game reading)

Six Woodland mirrors, scripted RL policy vs Princess (`outcome_parity.py` `princess` cell, sim-only),
600 games per cell on seeds 0–599, before (`b553e35`) and after (the branch head) from clean
worktrees, paired by seed. Java: the physical-rate entry's per-observation Java records (150 games
per cell, 300 Hunchback / Preta; megamek `81194c0c13`). Measured per cell: limb attacks per
adjacent round, physical damage per game (Princess's kicks and punches), hit rate, RL win share.

- **Closes toward Java**: physical damage per game moves toward Java's in at least 4 of 6 cells and
  away by more than 10 % in none.
- **Mixed**: some cells toward, some away by > 10 % → report per cell; the port stands (it is Java's
  rule), the residual goes to a follow-up row.
- **No change**: every cell within 5 %.

## Setup

- Workstation, ≤ 3 processes; Java ports 36000–36030.
- Java fixture: `tools/validation/princess_melee_states.py`, 30 games per Woodland mirror, 3 lanes.

## Runs

- **Java fixture**: megamek `81194c0c13` + scratch hook `scratch/melee-dump` (`391443a383`; the
  UrbanMech cell re-collected on `8e6407ee38`, which adds `isSpotting`), scratch worktree with its
  own build. `princess_melee_states.py`, 30 games per Woodland mirror, seeds 0–29, 3 lanes, ports
  36000–36022: 627 `getBestPhysicalAttack` calls (Princess within one hex of her target at her
  physical turn) → `tests/data/princess_melee_states.json.gz`.
- **Whole games**: scratch runner (outcome-parity `princess` cell + per-physical-phase record of
  Princess's attacks: limb, to-hit, hit, damage), 600 games per cell, seeds 0–599, 3 processes,
  clean worktrees at `b553e35` (before) and `37b2c17` (after). The before arm reproduces the
  physical-terms entry's after column (39.0 / 29.8 / 26.2 / 24.5 / 19.8 / 23.7). Java: the
  physical-rate entry's per-observation records (`81194c0c13`; adjacency from the firing report,
  as there).

## Results

### A. Per decision against Java (`tests/test_princess_melee.py`)

On all 627 decisions: legality, to-hit number and hit table of the left / right punch and kick,
each attack's damage, the threat arc, the base piloting roll of both units, the attack chosen and
its score (float, exact) equal Java's. Java's choices: left kick 609, left punch 8, right punch 6,
right kick 2, both punches 1, nothing 1. Before the port the sim's code (`b553e35`) disagreed on
the to-hit of 602 attacks (every Preta kick and punch: the cockpit +1; kicks and punches at a
target in woods: no woods term) and on the legality of 39 punches (arms without a lower actuator,
the arm arc), and chose a different class of attack (kick / punch / none) in 13 decisions; its
leg labels were the other way round (it took the right kick on ties).

The rules the fixture forced beyond the review's list, each a mismatch before it was ported:
- **target woods** +1 / +2 on physical to-hit (`Compute.getTargetTerrainModifier` in
  `PhysicalAttackAction.setCommonModifiers`): absent from the sim; 96 decisions in the fixture;
- **attacker spotting** +1 (Java's UrbanMech spots in 14 decisions; Princess's spot action is not
  in the sim, so the term only reads a state the sim never sets);
- **base piloting roll of a prone mek with a destroyed gyro**: 5 + 3, not an automatic failure
  (`isGyroDestroyed() && canFall()`, and `Mek.addEntityBonuses` adds +3 once whatever the hit
  count); used in the fall terms only (`melee._base_piloting_value`; `Unit.base_piloting_target`
  itself still adds 3 per hit);
- the scored location table reads the units' elevations above their hex surfaces
  (`getBestPhysicalAttack`), so a kick one level down on a hill is *scored* on the kick table and
  *resolved* on the punch table.

Kick one level down on the punch table (the review's item 3): 97 such kicks in the fixture, every
table Java's. Pushes: legal in 3 decisions, never chosen; clubs (the Preta's retractable blade):
never chosen — neither ported.

### B. Whole games (600 paired games per cell; Java pooled reference)

Per cell: RL win %, limb attacks per adjacent round, Princess's physical hit rate, Princess's
physical damage per game.

| unit | Java (n) | sim before `b553e35` | sim after `37b2c17` | RL win Δ (paired z) |
|---|---|---|---|---|
| Trebuchet | 37.3 / 0.66 / 0.78 / 9.4 (150) | 39.0 / 0.69 / 0.79 / 11.1 | 38.5 / 0.68 / 0.78 / 10.8 | −0.5 (−0.7) |
| Hunchback | 39.0 / 0.62 / 0.82 / 9.1 (300) | 29.8 / 0.73 / 0.86 / 13.6 | 29.5 / 0.74 / 0.83 / 13.1 | −0.3 (−0.4) |
| Preta | 22.0 / 0.88 / 0.74 / 37.3 (300) | 26.2 / 0.89 / 0.63 / 37.5 | 18.3 / 0.92 / 0.74 / 42.7 | −7.8 (−4.3) |
| Jenner | 21.3 / 0.79 / 0.65 / 12.3 (150) | 24.5 / 0.81 / 0.70 / 14.3 | 26.5 / 0.81 / 0.67 / 14.2 | +2.0 (+1.8) |
| Locust | 10.7 / 0.85 / 0.69 / 14.7 (150) | 19.8 / 0.87 / 0.75 / 16.1 | 23.2 / 0.85 / 0.70 / 15.2 | +3.3 (+3.2) |
| UrbanMech | 28.7 / 0.83 / 0.75 / 12.3 (150) | 23.7 / 0.79 / 0.76 / 17.5 | 25.2 / 0.81 / 0.71 / 16.1 | +1.5 (+1.8) |

Mean physical to-hit before → after: Preta 6.34 → 5.51 (the cockpit), the others +0.2 to +0.4
(woods). Punches per game rise only for the Preta (0.17 → 0.39) and the UrbanMech (0 → 0.06).

**Decision rule: mixed.** Physical damage per game moves toward Java's in five cells and away in
the Preta's by 14 %. The hit rate is Java's within 0.04 in every cell after the port (it was off by
0.11 for the Preta); the Preta's excess is attacks per game — 7.19 adjacent rounds × 0.92 limb
attacks (Java 6.52 × 0.88) at the same 8.7–8.8 damage per hit — which is the movement / adjacency
residual of the physical-terms entry, not this rule. The prediction was right on the attack share
(within 0.03 in every cell) and on the direction of the Preta's damage; wrong on its size (+14 %,
not +10 %) and on the win shift: the Preta's RL wins fall 7.8 points (gap to Java +4.2 → −3.7) and
the Locust's rise 3.3 (gap +9.1 → +12.5) — both beyond the predicted 2. The Locust's Princess now
hits as often as Java's (0.70 vs 0.69), so its remaining gap is elsewhere.

## Conclusion

The port stands (it is Java's rule, pinned exactly). Princess's physical to-hit and hit rate are
Java's; what remains in physical damage is how often she is adjacent and attacking.

## Next steps

- BACKLOG "Princess's spot action" (proposed).
- The Preta's and Locust's residuals belong to the adjacency / path-score rows
  (`2026-11-25-princess-physical-terms.md` follow-ups).

## Addendum (2026-11-25, merge and review fixes)

Merged into master (`458d5a2`) with the review's fixes on top. What the review found and what
changed:

**The reward term.** `firing_report.opp_melee_expected`, which `ExpectedDamageReward` adds to the
opponent's expected damage (`reward_mode: expected`, every retrain config), was set from
`select_best_physical(...)["expected_damage"]`, i.e. Princess's choice *score*:
- at `b553e35`: the sim's own score — P·dmg for a punch; for a kick P·dmg + P·(tonnage // 10)·
  P(target fails its roll) − (1 − P)·(tonnage // 10)·mobility weight;
- on the branch: Java's score — P·dmg·`punchThroughMod`, a kick plus the target's expected fall and
  minus her own, both punches at the left arm's damage. On the 627-decision fixture this is 2.1×
  (Hunchback) to 3.5× (Jenner) the plain value of the chosen attack (means: Trebuchet 21.1 vs 7.8,
  Hunchback 16.2 vs 7.6, Preta 17.3 vs 6.4, Jenner 16.9 vs 4.8, Locust 8.4 vs 2.8, UrbanMech 12.8
  vs 4.3);
- now: `plain_expected_damage`, a new key of every option of `melee.physical_options` — P(hit) ×
  damage of the attack as declared (both punches: each arm's own damage), no punch-through factor,
  no fall terms. Her choice still uses Java's score. The reward now scores an adjacent Princess
  about as before the port (the old kick score's fall terms were small), not 2–3.5× higher.
  Test: `tests/test_melee.py::TestPlainExpectedDamage` (value per attack type, and the firing
  report carries it). Director's decision, flagged to the user.

**Gyro in the base piloting roll.** `Unit.base_piloting_target` added +3 per gyro hit; Java adds +3
once for any gyro damage (`Mek.addEntityBonuses`, Mek.java:3411-3437) and makes a destroyed gyro
an automatic failure only on a mek that can fall, i.e. not prone (Entity.java:7892-7906,
`Mek.canFall`). Fixed there; `melee._base_piloting_value` lost its local correction and reads it.
Readers checked: `Game.piloting_target` (jump landing, jump into water, get-up) and the pathfinder's
movement-roll base now take Java's gyro term; in play the difference is a two-hit gyro (prone:
+3 instead of +6; standing: automatic failure instead of +6 — a standing mek with a destroyed gyro
has only stand-still moves, and a prone one cannot stand, so few rolls are affected).
`PsrMixin._roll_psr` (damage, kick, fall triggers) is unchanged: +1 per gyro hit, no actuator
terms — still BACKLOG "Piloting-roll targets per trigger", whose text now says so.

**Wet locations.** `_location_wet` wetted the head only from depth 3; Java
(`TWGameManager.doSetLocationsExposure`) wets the legs only for a standing mek in depth 1 and every
location (head included) for a prone mek or any mek in depth ≥ 2. Ported (the head case was not
reachable by a kick or punch damage lookup; the rule is now Java's).
Test: `TestLocationWet`.

**Other review fixes.** `select_best_physical(board=None)` raises instead of silently scoring on
the module's Woodland; the coverage test asserts right kicks (2) and the no-attack decision (1);
its stale comment ("a right kick needs a damaged left leg, none in these games") is gone.

**Behaviour changes of the port not listed above** (each Java's, each in play):
- punch to-hit +1 for a missing or destroyed hand actuator (none before);
- kick / punch damage halved (rounding up) for a limb under water (`_location_wet`; none before);
- +1 to hit a standing mek in depth-1 water (partial cover; none before);
- target immobile −4 also reads `immobile` (an unconscious pilot; only cross-validation sets it —
  in the sim's games still only a shutdown);
- P(hit) is Java's rounded `Compute.oddsAbove` table, not the exact 2d6 probability;
- arms are flipped / the torso twisted for the physical phase only when the fire plan has at least
  one weapon (before: a flipped plan blocked punches even with no weapon in it; Java sends no
  twist / flip action for an empty plan).

**Limits of the pin.** The fixture takes from Java the inputs the sim computes elsewhere: the torso
facing and arm flip Princess declared, the arms that fired, `immobile` and `spotting`; it pins the
choice given those, not the sim's fire plan that produces them in a game. All 627 decisions are on
Woodland, with both units at elevation 0 above their hex surface (no bridge deck, no roof); the
hill / level rules are pinned by `test_val_melee_elevation.py`. Not ported: Java's substitution of
a `BuildingTarget` when the target is in a building (`PhysicalCalculator.java:322-324, 570-572`) —
BACKLOG "Physical attacks at a unit in a building".

Re-pins of the merge: `tests/test_reply.py::test_known_hex_miss` — on the merged tree Woodland
seeds 0–59 miss on 22, 27, 53 (pin 22 holds), Desert Mountain on 25, 44, 46, 53 (pin 25 holds).
