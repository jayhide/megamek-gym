# Emptied ammo bin: sim vs Java cross-validation

> **Bottom line** — *Emptied ammo bin: sim vs Java* · kind `validation` · verdict `confirmed`
> **Q:** When an AC/10 bin runs dry, does the sim do what Java does, in the counter and everything downstream?
> **A:** Counter, fireability and to-hit match (0 mismatches in 26). Four other sim rules fixed (Woodland policy 49.5 to 68.5); Java's forced withdrawal of a crippled Princess left open (later switched off).

Date: 2026-11-24 · Status: concluded (2026-11-24)
Git: megamek-gym `1031758` (entry) → this commit, megamek `06515dd384` → `169423d08f`

## Hypothesis

Commit `e7f94fe` made the sim spend autocannon / machine-gun ammo (it only spent missiles
before). The fix is unit-tested, but no validation game empties a bin, and eight UrbanMech runs
that replace BASELINES cells are training on it
([urbie finite ammo](2026-11-24-urbie-finite-ammo.md)).

Question: when an AC/10 bin runs dry, does the sim do what Java MegaMek does — in the counter and
the weapon's fireability, and in everything downstream of an empty bin?

Five checks, each with the prediction written from reading the Java source before any game was
compared (two exploratory Java games were played first to learn what the bridge reports; neither
emptied a bin):

| # | Check | Java (source reading) | Predicted sim vs Java |
|---|---|---|---|
| 1 | Counter and fireability: one round per AC/10 shot, no shot after the last | `AmmoWeaponHandler.useAmmo`; to-hit is impossible with 0 usable shots | **match** |
| 2 | Princess's firing choice as the bin drains | `Princess.calcAmmoConservation`: a to-hit probability floor that rises as shots run out (at aggression 5: no TN-12 shot with ≤ 3 rounds left, no TN-11 shot with 1 left) | **mismatch, rare**: the sim fires at any legal TN |
| 3 | Unit state with the bin empty | `Mek.isCrippled()` → `hasViableWeapons()`: an UrbanMech left with a Small Laser (3 damage, range 3) is *crippled*; `DEFAULT_BEHAVIOR` has forced withdrawal on, so Princess stops attacking unless fired on and walks to the nearest edge | **mismatch, outcome-changing**: the sim has no forced withdrawal, its Princess fights on with the laser and kicks |
| 4 | Critical hit on the empty bin's slot | the slot stays hittable (`CriticalSlot.isHittable` ignores the shot count) and absorbs a crit without exploding | **mismatch, small**: the sim drops empty bins from the crit pool |
| 5 | Heat, ammo cook-off with nothing left to explode | no AC/10 heat once it stops firing; the UrbanMech cannot reach heat 19 | **match** (not separately instrumented beyond the heat validators) |

**Decision rule** (exact comparisons, no tolerances; Java is ground truth):

- Check 1 fails → urgent: the retrained UrbanMech column is not trustworthy; fix the sim first.
- Check 1 passes and check 3 is confirmed in a Java game (Princess with an empty AC/10 stops
  closing / attacking, or leaves the board) → the counter fix is right but the UrbanMech games
  that reach an empty bin still end differently in Java; report as urgent with the share of games
  affected, and leave the scope decision (model forced withdrawal in the sim, or record it as a
  known simplification) to the user.
- Checks 2 and 4: port to the sim in this entry when the Java rule is small and exact; otherwise
  a BACKLOG row each with its size.

## Setup

- Workstation only, Java bridge + sim; no training, no box.
- UrbanMech UM-R60 mirror (the only sim unit an empty bin cripples: Hunchback, Locust, Jenner and
  Trebuchet keep ≥ 5 damage of energy weapons).
- Instruments: per-step `units[].ammo[].shots_remaining` and `firing_report` from the bridge
  (`roll_log.weapon_attacks` only records hits, so shots are counted from the bin);
  `reconstruct_unit` + the sim's `has_ammo_for` / `select_weapons_under_heat` on the same state;
  the real Princess's moves after her bin is empty.

## Runs

No training and no box time. Workstation, Java bridge on ports 12100–12640, sim.

- 2026-11-24, exploratory (scratch scripts, not kept): two organic UrbanMech games to see what the
  bridge reports; a Princess game with her bin emptied; dual-bot duels with small bins. These
  found the bridge problems listed under Results before any comparison could be trusted.
- 2026-11-24, the four fixtures the tests now collect (`tests/conftest.py`), all UrbanMech UM-R60
  mirrors on Woodland with bins set by `inject_state` `"ammo"`:

| Fixture | Mode | Setup | What it exercises |
|---|---|---|---|
| `ammo_empty_trace` | dual-bot, Princess fire control, both hold | (8,8) vs (8,12), bins 3 / 1 | last round, the shot after it, dry for 3–5 phases |
| `ammo_conserve_trace` | same | (3,2) vs (8,12), to-hit 11 / 12, bins 2 / 4 | holding the last rounds |
| `urbie_arc_trace` | same | (7,7) prone facing 2 vs (9,5) facing 0 | prone without a twist; rear wedge by arm flip |
| `princess_dry_bin_trace` | single-bot vs the real Princess, RL passive | (8,6) vs (8,12), her bin 0 | what Princess does with a dry bin |

- 2026-11-24, sizing in the sim: `mirror_draw_diagnosis.py --num-games 200` (seeds 1000–1199) on
  five existing checkpoints, with the tool extended to record the round each unit becomes
  crippled by Java's rule.

## Results

### The five checks

| # | Check | Predicted | Found |
|---|---|---|---|
| 1 | Counter and fireability | match | **Match.** 26 AC/10 weapon-phases across the three duels, 9 shots, 6 phases with a dry bin: one round per shot, Java reports the dry weapon unfireable ("Weapon out of ammo."), `has_ammo_for` agrees every time, to-hit numbers equal wherever both can fire. |
| 2 | Princess's firing choice as the bin drains | mismatch, rare | **Mismatch confirmed, then closed.** Java held 8 legal shots in `ammo_conserve_trace` exactly where `calcAmmoConservation` says (TN 12 with 2 or 3 rounds, TN 11 with 1; fired TN 12 with 4 and TN 11 with 2). The sim fired all of them. Ported (`firing.ammo_conservation_threshold`); fire / hold now agrees in every phase of all three duels. |
| 3 | Unit state with the bin empty | mismatch, outcome-changing | **Confirmed, not closed.** Java marks the UrbanMech crippled the moment the AC/10 is dry (`Unit.is_crippled()`, added here, agrees on 73 of 73 unit-steps, 20 of them crippled). The real Princess then never attacks, backs off 4 → 6 → 6 → 10 hexes, leaves the south edge in round 5, and the game ends as a WIN for the RL side with the RL unit untouched. The sim's Princess closes and fights with the Small Laser and kicks. |
| 4 | Critical hit on the empty bin's slot | mismatch, small | Not observed in a game (no crit landed on a dry bin); ported from the source (`ammo_slot_hit`), unit-tested. |
| 5 | Heat, cook-off | match | Nothing found. Heat stayed 0 in every phase of the duels; not separately instrumented. |

By the decision rule: check 1 passes, check 3 is confirmed in a Java game → **the counter fix is
right, and UrbanMech games that reach an empty bin still end differently in Java.**

### What the first emptied-bin trace also turned up (not predicted)

Each of these made the first comparison fail and had to be run down before check 1 could be read.

| Finding | Java | Sim before | Now |
|---|---|---|---|
| To-hit against an UrbanMech | "4 (gunnery skill)" for a standing shot in the open: no modifier. Quirks are off in the RL game, and `low_profile` is a glancing-blow rule in MegaMek, never a to-hit modifier | +1 for `low_profile`, on every shot at an UrbanMech since the unit was added | removed; pinned by `test_no_low_profile_modifier` |
| Shots at to-hit 13 or worse (**every unit, both sides; left out of this entry's first write-up, added after review 2026-11-25**) | never fired: Princess's fire control only adds a shot whose hit probability is above the weapon's threshold, and 0.01 is the floor for every weapon (`FireControl.java:2158`, `Princess.java:1287-1289`) | fired any shot `compute_to_hit` did not reject, including TN 13+, which cannot hit: ammo and heat spent for nothing | withheld, by the same line that implements ammo conservation (`to_hit_probability(tn) <= threshold` in `select_weapons_under_heat`) |
| Prone torso twist | a prone mek cannot twist (`Mek.canChangeSecondaryFacing`): the prone unit in `urbie_arc_trace` never gets a shot | twisted while prone (all units). The Java telemetry the sim was validated against forced a ±1 twist too, which is why this agreed until now | fixed in the sim and in the telemetry |
| Arm flipping | a mek with no lower-arm / hand actuator in either arm flips both arms to fire rearward (`canFlipArms`); Princess uses it (the standing unit in `urbie_arc_trace` fires every round into a wedge no ±1 twist reaches) | no flip. The UrbanMech's `max_torso_twist=2` (meant as `ext_twist`, which is inert) gives the same all-round coverage by accident | UrbanMech kept and cross-validated; **the Jenner and Locust can flip in Java and cannot in the sim** (open) |
| Princess's damage estimate | `getMaxDamageAtRange` skips dry weapons | counted them | fixed (source reading, unit test; her path scores are not exact-validated) |

Bridge problems, fixed in megamek `169423d08f`: in dual-bot games with `firing_strategy="princess"`
only one of the two bots ever fired (one shared fire proxy); RL bots deployed on a hex whose
level is not 0 stood that many levels below the surface until they first moved (spurious partial
cover); the firing telemetry forced a torso twist and inherited a stale arm-flip state. Not fixed,
reported: `roll_log.weapon_attacks` records hits only (0 misses in 46 records while 43 AC/10
rounds were spent); `inject_state` for a Princess-owned unit is silently dropped except the new
`ammo` path, so `melee_trace`'s "Princess weapons destroyed" does nothing (her weapons read
intact and she fires); single-bot traces are not reproducible under `--rng-seed` (two seed-42
runs differ from the first observation; dual-bot traces are identical).

### How much the corrections move the existing UrbanMech policies

Same checkpoints and seeds (1000–1199) as the finite-ammo table in the
[draws entry](2026-11-24-urbanmech-downtown-draws.md), policies not retrained in either column:

| UrbanMech checkpoint | Finite ammo only (`e7f94fe`), W / L / D | + this entry's sim fixes, W / L / D |
|---|---|---|
| Woodland | 99 / 76 / 25 (49.5 %) | 137 / 53 / 10 (68.5 %) |
| BattleForce 2 | 139 / 44 / 17 (69.5 %) | 139 / 53 / 8 (69.5 %) |
| Downtown `coverlos` | 60 / 37 / 103 (30.0 %) | 63 / 33 / 104 (31.5 %) |

Most of the Woodland "−25 points from finite ammo" was the +1 to-hit making the 10-round bin
bind: with it gone the same policy draws 5 % instead of 12.5 %.

**Decomposition and reach beyond the UrbanMech (independent review, 2026-11-25).** The first
version of this entry said the move was not decomposed and that the low-profile modifier was the
only fix acting on every shot. Both were wrong: the TN-13 hold acts on every unit. The reviewer
re-ran the 200 games (same seeds) with one fix reverted at a time; the numbers below are the
reviewer's, raw per-game files in the session scratchpad `blast/` directory (their W / L / D
re-read here and found as stated):

| UrbanMech Woodland, 200 games | W / L / D |
|---|---|
| before (`e7f94fe`) | 99 / 76 / 25 |
| all fixes (`270ee95`) | 137 / 53 / 10 |
| all fixes, low-profile +1 restored | 106 / 67 / 27 |
| all fixes, TN-13 hold reverted | 126 / 57 / 17 |
| all fixes, ammo conservation reverted | 139 / 52 / 9 |
| all fixes, prone twist reverted | 137 / 53 / 10 |

So: the low-profile modifier first, the TN-13 hold second, ammo conservation about nil (it
withheld 0 shots in 400 Trebuchet / Hunchback games), the prone twist nil on these games.

| Other units, Woodland, 200 games | before | after | games whose outcome changes | legal weapon-shots at TN 13+ |
|---|---|---|---|---|
| Trebuchet | 166 / 34 / 0 (83.0 %) | 170 / 30 / 0 (85.0 %) | 22 | 6.9 % |
| Hunchback | 144 / 53 / 3 (72.0 %) | 148 / 49 / 3 (74.0 %) | 46 | 5.2 % |

Reverting only the TN-13 line reproduces the "before" column exactly for both. **Every sim
number measured before `270ee95`, for every unit, was under "fires at TN 13+"**: about +2 points
on the two cells measured, within the noise of 200 games, with a tenth to a quarter of
individual games ending differently.

### How many games forced withdrawal touches

Games in which the sim's Princess was crippled by Java's rule at least one round before the sim
game ended (in Java she would have been withdrawing from then on), 200 greedy games each, under
the corrected sim:

| Checkpoint | Sim W / L / D | Princess crippled before the end | of those, sim result not a win | crippled for want of a weapon |
|---|---|---|---|---|
| UrbanMech Woodland | 137 / 53 / 10 | 150 (75 %) | 48 (24 % of all games) | 86 |
| UrbanMech BattleForce 2 | 139 / 53 / 8 | 143 (71.5 %) | 43 (21.5 %) | 80 |
| UrbanMech Downtown | 63 / 33 / 104 | 68 (34 %) | 25 (12.5 %) | 39 |
| Trebuchet Woodland | 170 / 30 / 0 | 143 (71.5 %) | 8 (4 %) | 14 |
| Hunchback Woodland | 148 / 49 / 3 | 105 (52.5 %) | 7 (3.5 %) | 14 |

- For the Trebuchet and Hunchback a crippled Princess almost always goes on to lose in the sim
  anyway: forced withdrawal changes how those games end and how long they take, and 3.5–4 % of
  results.
- For the UrbanMech it is 12.5–24 % of all games, because a dry AC/10 alone cripples it: in more
  than half of the affected games her armor was not the reason. Those are the sim's "stalled"
  and late-loss games; under Java's rules most would be wins by withdrawal. This is an upper
  bound read off sim games (in Java the RL unit can still be killed while she leaves, and she
  returns fire once fired on), not a Java measurement.
- The reverse case is not sized: a crippled RL unit is ignored by Java's Princess until it
  attacks her (`HonorUtil`), which the automatic firing does on the next shot it gets.

Caveats: three duels and one Princess game, one unit, one board; the crit-slot and
damage-estimate ports rest on reading the Java source; the sizing uses policies trained under
the old rules.

## Conclusion

**Check 1 confirmed, check 3 confirmed as a divergence: the ammo counter is right, the rules
around it were not.**

- The sim spends, runs out of and stops firing an AC/10 exactly as Java does, and (after the
  port) holds its last rounds for the same shots Princess does.
- Four more sim-vs-Java differences are fixed: +1 to hit an UrbanMech (never a Java rule),
  shots fired at to-hit 13 or worse (every unit, both sides), torso twists while prone (every
  unit), dry weapons in Princess's damage estimate. On the existing UrbanMech Woodland policy
  they are worth 19 win points, the first two carrying it; on the Trebuchet and Hunchback
  Woodland policies the TN-13 hold alone is about +2 (reviewer's measurement).
- One difference is not fixed and decides games: Java's Princess withdraws when crippled, and an
  UrbanMech with an empty bin is crippled. The sim has no forced withdrawal for any unit; it
  matters for 3.5–4 % of Trebuchet / Hunchback results and 12.5–24 % of UrbanMech results.
- So the eight UrbanMech runs now training
  ([urbie finite ammo](2026-11-24-urbie-finite-ammo.md)) are learning a ruleset that is wrong
  in the direction of dry-bin stalls on three counts (the +1, no ammo conservation, no
  withdrawal). Their numbers describe the sim at `1031758`, not MegaMek; they should not replace
  BASELINES cells as final.
- Ruled out: an error in the counter or in fireability after the last round; any heat or
  cook-off effect of an empty bin.

## Next steps

1. **Decide forced withdrawal** (user; new BACKLOG row). Either model it in the sim (Princess
   retreats to the nearest edge when `is_crippled()`, holds fire unless fired on, leaving the
   board is a win for the other side, plus the honor rule), or turn it off for the Princess
   opponent in `RLGameRunner` so Java fights to the death as the sim does. The second is one line
   of Java, keeps every existing sim result valid, and is the opponent a self-play copy would be;
   the first is what stock MegaMek does. Recommendation: turn it off, and validate with
   `princess_dry_bin_trace` flipped (she closes and fights; the strict xfail in
   `tests/test_ammo_rules.py` then passes and is un-marked).
2. **Retrain the UrbanMech column once more** after item 1, on the corrected sim (needs
   `git push box master` + container restart). The runs in flight are the "finite ammo, old
   to-hit" column; keep them as that, not as the scoreboard.
3. **Arm flipping for the Jenner and Locust** (new BACKLOG row): size it first (share of
   firing phases with the enemy in the rear wedge in replays of the existing policies), then
   port flip + twist and cross-validate with a Jenner version of `urbie_arc_trace`.
4. Not proposed as experiments, reported to the director as codebase work: record misses in the
   roll log; make `inject_state` reach Princess-owned units (generalise the server-side hook) and
   fix `melee_trace`; the reply / expected-damage observation features still count dry weapons.

## Addendum 2026-11-25: forced withdrawal switched off in the Java harness (user decision)

Decision: forced withdrawal stays out of the sim for the time being, and Java comparisons run
with it off. Implemented as `RLGameRunner` arg 26 `forcedWithdrawal` (default `false`; Princess
plays a copy of `DEFAULT_BEHAVIOR` with `setForcedWithdrawal(false)`), carried through
`JavaProcess`, `MegaMekConfig.forced_withdrawal`, `collect_game_trace` and
`outcome_parity.py --java-forced-withdrawal`.

What the switch changes in Princess (source reading, megamek `98da86c89a` + the runner commit):

| Behaviour | Where | With the switch off |
|---|---|---|
| A crippled unit holds its weapon fire and physical attacks unless attacked | `Princess.java:1012`, `2244` | fires and kicks |
| A crippled unit walks to the retreat edge and leaves the board | `UnitBehavior.calculateUnitBehavior`, `wantsToFallBack`, `isFallingBack`, `mustFleeBoard`, `getHomeEdge` | stays and fights |
| Honor: a crippled enemy is "broken" and is not shot at or positioned against until it attacks | `checkForBrokenEnemies`, `updateEntityState` → `HonorUtil.checkEnemyBroken` (adds only when the flag is set); read in `FireControl.java:2727`, `BasicPathRanker.java:879`, `PhysicalCalculator` | the set stays empty: no honor |
| Dishonored-enemy and attacked-while-fleeing memory | `checkForDishonoredEnemies`, `refreshCrippledUnits` (both return at once) | never set |
| A crippled unit is not redeployed; automatic morale break | `calculateDeployment`, `MoraleUtil.calcDamageMod` | not applicable in a 1v1 game (the morale set has no reader) |

So the honor rule the reused-JVM entry met (all weapon fire held against a crippled enemy until
it attacks) is **tied to forced withdrawal, not independent of it**. One thing is independent
of the switch: `PathEnumerator` (long-range paths, used when no enemy is within reach of a
normal move) leaves crippled enemies out of its destinations.

Measured (Java, UrbanMech mirror, Princess's AC/10 bin emptied, RL unit passive at 6 hexes;
`princess_dry_bin_trace` / `princess_dry_bin_fights_trace`):

| forced withdrawal | Princess's distance per round | RL hit points | end |
|---|---|---|---|
| on (1 game) | 4, 6, 8, 8 | 147 throughout | WIN in round 5 (she left) |
| off (3 games) | 4, 4, 1, 1, 1, 1 / 4, 1, 1, … / 6, 4, 1 | 147 → 111 / 102 / 135 | LOSS in rounds 6 / 9 / 3 (the Java env's own prone-with-a-leg-gone end) |

And against a Trebuchet with every weapon destroyed that never attacks, adjacent, 4 rounds
(`tests/test_princess_reset.py`): 0 weapon hits with the switch on, > 0 with it off.

Tests: `test_val_ammo.py::TestPrincessDryBin` (three tests), `test_princess_reset.py`
(`TestHonorOffByDefault`), and the strict xfail `TestForcedWithdrawalGap` is replaced by
`test_ammo_rules.py::TestCrippledPrincessFightsOn` (the sim's crippled Princess closes; passes).

Not re-collected here: every Java record with Princess taken before this commit had forced
withdrawal on (outcome-parity `reading-clean` / `reading-cold` Princess cells); the both-sides-
scripted cells have no Princess and are the same configuration as before.
