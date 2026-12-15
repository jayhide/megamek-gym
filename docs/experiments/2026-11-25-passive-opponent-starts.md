# Opponent start hexes Princess never fights from: measured and cut out of the deployment zones

> **Bottom line** — *Passive opponent start hexes* · kind `sim-port` · verdict `decided`
> **Q:** From which start hexes does the sim's Princess never come to the fight, measured without a policy?
> **A:** Cut from the opponent zone by default where a strip separates sharply and Java's Princess parks too: only Downtown south cul-de-sac starts (2-6 hexes per unit). Later re-measurements narrowed the list.

Date: 2026-11-25 · Status: concluded 2026-11-25; **corrected the same day after review (addendum): measured and applied per strip, and cut by default only where the strip separates sharply and Princess parks where Java's was seen to — the Downtown south cul-de-sac starts of five units (not the UrbanMech), nothing elsewhere; the tables below the addendum supersede the earlier ones.** Original status: **the two known Downtown groups are reproduced by the measurement and cut out; the criterion also flags Princess stalling against a stationary unit from other strips and for slow units, so the prediction of a clean per-hex split was wrong outside Downtown. Default on, switch `exclude_passive_opponent_starts`. Java's Princess parks in the cul-de-sac too, but leaves the south-west pocket the sim's never leaves**
Git: megamek-gym `f23e4a7` (pinned worktree for the measurement), megamek `d395ccd52c`

## Hypothesis

User decision 2026-11-25: start hexes where Princess behaves bizarrely are to be cut out of the
opponent's deployment zone. Two such groups are known, both on City (Downtown)
([UrbanMech Downtown draws](2026-11-24-urbanmech-downtown-draws.md),
[draw cause](2026-11-16-downtown-draw-cause.md)): the south-west pocket (0,16) / (1,15) / (1,16),
which an UrbanMech Princess never leaves although she could walk out through the buildings, and
six south-edge hexes from which she walks into the (9,12) / (10,12) cul-de-sac and parks out of
sight. They were found by reading drawn games of trained policies. This entry replaces the reading
with a measurement that needs no policy and can be rerun for a new board or unit.

**Criterion** (fixed before the grid is run; one Hunchback / Downtown cell was run first to time the
tool and is reported as such). Per board, unit (mirror) and start hex of the four deployment strips
(N / S rows, W / E columns, after the existing connectivity filter): the sim's Princess plays from
the hex against a copy of the unit that **stands still** on a hex of the opposite strip, 40 rounds
(the training cap); one game per hex of the opposite strip. A game is *no contact* when the units
never have line of sight to each other at a firing phase. A start hex is **passive** when at least
half of its games are no-contact. Princess is deterministic and nothing is rolled before contact,
so the sample is the set of stationary hexes, not dice.

A stationary target is the strict form of the question: nothing the other unit does can be the
reason she stays away.

**Predicted:** contact is bimodal at game level (within about ten rounds, or never). Open boards
(Woodland, BattleForce 2, Grasslands): no passive hex. Desert Mountain 2: unknown, a few at most.
Downtown: the cul-de-sac six for the slow units (Hunchback, UrbanMech, probably Trebuchet / Preta),
the south-west pocket for the UrbanMech, and the mirror-image question for the north strip is open.

**What is done with it:** the passive hexes are written to
`megamek_gym/sim/passive_opponent_starts.json` and removed from the opponent's zone by default
(`MegaMekConfig.exclude_passive_opponent_starts`, `false` restores the old zones). The RL unit's
zone is not changed.

## Setup

- Tool: `tools/analysis/princess_start_hexes.py` (`measure`, then `build --write`); zone rule in
  `megamek_gym/sim/deploy.py`.
- Six sim units × five survey boards, sim only, workstation, minutes.

## Runs

Sim only, pinned worktree at `f23e4a7`, 6 workers. `measure -k 100` (= every hex of the opposite strip
as the stationary hex, 15–66 games per start hex), 40 rounds; 28 of 30 cells (the Jenner and Locust on Grasslands were stopped after 40 minutes: fast units on a 32-wide board enumerate many times the moves; both have no passive hex on any 16×17 open board, and an unmeasured cell gets no exclusion).
Raw cell files: session scratchpad `starts/` (not kept; regenerate with the tool, ~1 min per 16×17 cell,
~15–30 min per Grasslands cell). Rerun of the Hunchback and UrbanMech Downtown cells on `f6983d3`
(Java's observation order): contact / no-contact identical in all 2,610 games.

## Results

**Game level: contact is early or never, as predicted.** When the units ever see each other it is by
round 3–15 (median 1–6 per cell); otherwise never in 40 rounds.

**Hex level: not a clean split outside Downtown (prediction wrong).** Share of a start hex's games with
no contact, in tenths (0.0–0.1, …, 0.9–1.0), over all four strips:

| Board / unit | hexes per decile | passive (≥ half) |
|---|---|---|
| Woodland, all six units | all 116 at 0 | none |
| Grasslands: Hunchback, Trebuchet, UrbanMech, Preta | 255–258 at 0, three hexes ≤ 0.4 | none |
| BattleForce 2: Jenner, UrbanMech, Locust, Preta | all below 0.5 | none |
| BattleForce 2: Hunchback | 72, 2, 7, 3, 12, 2, 6, 3, 0, 0 | 11, all in the north / west strips: she does not leave (1,5)–(1,8), (5,1), (6,1) |
| BattleForce 2: Trebuchet | 79, 4, 5, 2, 11, 5, 1, 0, 0, 0 | 6, north / west |
| Desert Mountain 2: Jenner, Locust, Preta, Trebuchet | all below 0.4 | none |
| Desert Mountain 2: Hunchback | 52, 15, 16, 24, 4, 3, 1, 1, 0, 0 | 5 (south strip: (10,16)) |
| Desert Mountain 2: UrbanMech | 31, 28, 16, 17, 10, 6, 4, 0, 4, 0 | 14 (south strip: (6,16), (7,15)) |
| Downtown: Hunchback | 22, 17, 7, 5, 1, 0, 0, 4, 5, 3 | 12 |
| Downtown: Trebuchet | 44, 6, 3, 1, 0, 1, 1, 5, 0, 3 | 10 |
| Downtown: Preta | 51, 4, 2, 1, 1, 0, 1, 3, 1, 0 | 5 |
| Downtown: Jenner / Locust | 64, 1, 0, 0, 0, 0, 0, 2, 0, 0 / 62, 0, …, 2, 0, 0 | 2 each |
| Downtown: UrbanMech | 2, 2, 7, 6, 11, 9, 9, 1, 7, 13 | 39 of 67 |

On Downtown the split is clean for five units (a group at 0.67–1.0, the rest at ≤ 0.5) and the high group
is two parking places: from the south starts she walks to (9,12) / (10,12), from the north-west ones to
(4,4) / (5,3) — the mirror image nobody had looked at because the opponent deploys south in the survey.
The slow units on the hilly and water boards show a continuum instead: against a unit that does not come,
the sim's Princess often stops short of line of sight, and how often depends on where the other unit stands
as much as on where she started. The half-of-games threshold was fixed in advance and is kept; it is a
threshold on a continuum there, not a gap. At two thirds instead of one half the south-strip lists would be:
Downtown unchanged for Hunchback / Trebuchet / Preta / Jenner / Locust, UrbanMech 7 instead of 13; Desert none.

**Excluded opponent start hexes in the survey configuration** (N/S axis, opponent south; everything else
in `megamek_gym/sim/passive_opponent_starts.json`, which also holds the north, west and east strips for
`swap_start_sides` / `deploy_axis: ew`):

| Board | Unit | Opponent zone | Excluded |
|---|---|---|---|
| Downtown | Hunchback | 19 → 13 | (9,15) (10,15) (11,16) (12,15) (12,16) (13,16) — the six of the draw-cause entry |
| Downtown | Trebuchet | 19 → 14 | (10,15) (11,16) (12,15) (12,16) (13,16) |
| Downtown | Preta | 19 → 15 | (11,16) (12,15) (12,16) (13,16) |
| Downtown | Jenner | 22 → 20 | (11,16) (13,16) |
| Downtown | Locust | 19 → 17 | (11,16) (13,16) |
| Downtown | UrbanMech | 22 → 9 | (0,16) (1,15) (1,16) (the south-west pocket) (8,16) (9,15) (9,16) (10,15) (11,16) (12,15) (12,16) (13,16) (15,15) (15,16) |
| Desert Mountain 2 | Hunchback | 32 → 31 | (10,16) |
| Desert Mountain 2 | UrbanMech | 32 → 30 | (6,16) (7,15) |
| Woodland, BattleForce 2, Grasslands | all measured | unchanged | none |

**BASELINES cells whose start distribution changes:** the six Downtown cells and the Hunchback and
UrbanMech Desert Mountain 2 cells. Every other N/S cell deploys exactly as before, seed for seed (the RL
unit's draw comes first and is the same everywhere). E/W: only the UrbanMech (Downtown east 21 → 12,
Desert east 34 → 33). An old run's saved config has no `exclude_passive_opponent_starts` key and so loads
with the new default: evaluating an old Downtown checkpoint "under its own config" now uses the new zone.
Pass a config with `exclude_passive_opponent_starts: false` to reproduce a recorded number.

**Java spot check** (megamek `d395ccd52c`, forced withdrawal off, the other unit standing still at (8,0)
and not firing, 40 rounds, one game per case):

| Unit, Princess's start | Java's Princess |
|---|---|
| Hunchback (12,16) | (10,13) → (9,12), stays in (9,12) / (10,12) / (10,13) for 40 rounds, no damage: draw |
| Hunchback (10,15) | (10,12) / (10,13) for 40 rounds, no damage: draw |
| Hunchback (3,16) (not passive) | comes north, first damage in round 7, wins |
| UrbanMech (1,15) (south-west pocket) | **leaves** — (3,16), (4,15), (6,15), (7,13) … (7,2) — first damage round 11, wins in 16 |

So the cul-de-sac is Princess's behaviour, not a sim artefact. The south-west pocket is a sim-vs-Java
difference: the sim's UrbanMech Princess stays in (1,15) (0.85 of games no-contact), Java's walks out.
Excluded all the same (it is what the sim's opponent does); BACKLOG row for the difference.

## Conclusion

1. **Done as decided**: opponent start hexes from which the sim's Princess does not come to a stationary
   unit in at least half the cases are out of her zone by default (`exclude_passive_opponent_starts`,
   `false` restores the old zones). The lists are a measurement that reruns for a new board or unit.
2. The measurement reproduces both hand-found groups (the cul-de-sac six for the Hunchback; the pocket
   for the UrbanMech) and adds the same six-or-fewer for the other units, the north-west mirror group
   and, for the UrbanMech on Downtown, most of the zone (13 of 22 south hexes).
3. **Prediction check.** Right: game-level bimodality; no passive hex on Woodland / Grasslands; the
   cul-de-sac and the pocket. Wrong: BattleForce 2 has passive hexes (north / west, Hunchback and
   Trebuchet); outside Downtown the per-hex shares are a continuum for the slow units, so "passive start
   hex" is partly "Princess stalls against a unit that will not come", which is a property of her play
   more than of the hex; the UrbanMech on Downtown loses more than half its zone.
4. Not measured: what the trained policies score on the new zones (frozen-policy evals of the eight
   changed cells), and the Jenner and Locust Grasslands cells (stopped unfinished; no exclusion applies to them).

## Next steps

BACKLOG rows: eval-only pass of the eight changed BASELINES cells under the new zones; the sim's
UrbanMech Princess never leaving the Downtown south-west pocket where Java's does; why the sim's
Princess stalls short of line of sight against a stationary unit (and whether Java's does on the open
boards: `PathEnumerator` long-range paths are not in the sim).

## Addendum (2026-11-25, review fix): per strip, and a stricter default

**Bug found in review.** The measurement pooled a corner hex's games across the two strips it
belongs to (north + west, ...), and `passive_opponent_starts.json` held one list per board and unit,
applied to whichever strip the opponent was drawn on. A corner hex's south-strip games (the ones the
survey configuration draws it for) could be outvoted by its west- or east-strip games: Downtown
UrbanMech (15,15) / (15,16) were excluded with south-strip no-contact shares 0.22 / 0.44, Desert
Mountain 2 Hunchback (1,15) / (1,16) were kept at 0.59. Every list in the Results and the excluded-hex
table above is affected; the corrected tables are below and supersede them.

**Fix.** Measured, stored and applied per strip (north / south / west / east): a hex's games are against
the opposite strip of the strip it is drawn in, and each opponent zone is filtered with its own strip's
list, keyed by the opponent's unit.

**Stricter default, stated before the per-strip re-measurement** (thresholds chosen after reading the
reviewer's per-strip rerun of five cells, so not blind to them). Outside Downtown the one-half threshold
sits on a continuum, and the south-west pocket is a sim-only behaviour (Java's Princess walks out). A hex
is cut out of the opponent's zone by default only when (1) its no-contact share on that strip is at
least 0.75, (2) the strip separates sharply: the lowest share passing (1) is at least 0.3 above every
other hex of the strip, else nothing on that strip is cut, and (3) at least half of its no-contact games
end with Princess in a hex where Java's Princess was seen parking in the same situation — only Downtown
has such hexes, the (9,12) / (10,12) / (10,13) cul-de-sac of the Java spot check above. Hexes failing
the rule stay in the data file as measured shares (`measured`) and are not cut. Predicted: only south
cul-de-sac starts on Downtown are cut, for at most five units (not the UrbanMech, whose south strip is a
continuum); nothing outside Downtown; the north-west mirror group (parking at (4,4) / (5,3), not
checked in Java) is not cut.

### Per-strip results (re-measured at `c5b8ccd`, pinned worktree; supersede the tables above)

Same games as before (`-k 100`, 40 rounds, 28 cells; Jenner / Locust Grasslands not run, as before), now
kept per strip: `megamek_gym/sim/passive_opponent_starts.json` `measured` holds, per board, unit, strip
and hex, [no-contact games, games, no-contact games ending in a Java parking hex]. The reviewer's
independent rerun of five cells is reproduced hex for hex.

**The pre-stated 0.75 threshold was wrong and was changed after the re-measurement (not blind).**
Under the rule as stated above (share ≥ 0.75, margin 0.3, Java parking) only the Hunchback's six and
the Jenner's two south hexes are cut: the 0.75 line runs through the cul-de-sac groups of the
Trebuchet (0.67–0.78), Preta (0.67–0.78) and Locust (0.72), whose separation from the rest of their
strip is sharp (margin 0.34 / 0.39 / 0.72). The threshold is set back to the entry's original
one half; the margin and the Java-parking rule, which do the selecting, are unchanged. With it the cut
is the cul-de-sac group of every unit whose strip separates, and nothing else anywhere:

| Board | Opponent unit | Strip | Cut by default | Opponent zone (survey config, N/S, opponent south) |
|---|---|---|---|---|
| Downtown | Hunchback | south | (9,15) (10,15) (11,16) (12,15) (12,16) (13,16) | 19 → 13 |
| Downtown | Trebuchet | south | (10,15) (11,16) (12,15) (12,16) (13,16) | 19 → 14 |
| Downtown | Preta | south | (11,16) (12,15) (12,16) (13,16) | 19 → 15 |
| Downtown | Jenner | south | (11,16) (13,16) | 22 → 20 |
| Downtown | Locust | south | (11,16) (13,16) | 19 → 17 |
| Downtown | UrbanMech | — | none: south strip is a continuum (≥ half: 11 hexes, the lowest at 0.50, the next at 0.44), the pocket is sim-only and does not park in the cul-de-sac | 22 → 22 |
| every other board / unit / strip | | | none (no Java parking hex outside Downtown) | unchanged |

Not cut although sharply separated in the sim: the Downtown north-west group (Hunchback (1,0) (1,1)
(3,1) (4,1) (5,0) at 0.89–1.0, next 0.37; Trebuchet four at 0.95–1.0; Preta (4,1) at 0.84; she parks
at (4,4) / (5,3)) — never checked in Java (BACKLOG). With `deploy_axis: ew` nothing is cut (the
east / west strips have no cul-de-sac group); with `swap_start_sides` the north list is empty.

What the old pooled lists got wrong in the survey configuration: the UrbanMech's Downtown cut
(13 south hexes incl. (15,15) / (15,16) at 0.22 / 0.44 on their own strip) and Desert Mountain 2's
Hunchback (10,16) and UrbanMech (6,16) / (7,15) cuts are gone; the four cul-de-sac lists of the other
units are unchanged in the south strip. Any eval made between `44d9392` and this fix on those cells
used the pooled lists.

**Telling old and new zones apart.** Eval records (`eval.py`, field `deploy_zones`) and `run.json`
(`deploy_zones`, per board) now carry the flag, the strip sizes, the cut hexes per strip and a hash of
every list. `tools/analysis/survey_table.py` tags each eval (`old` / `cut<N>-<hash>` / `44d9392` for
the unrecorded window) and marks a cell † (changed zones), ‡ (zones mixed across its evals) or §
(made with the pooled lists). A config saved before the key existed — an old checkpoint's config,
read through `MegaMekConfig.from_saved` (eval.py, search_oracle.py, train_ppo resume, the analysis
tools) — loads with the switch **off**, so an old checkpoint is evaluated on the zones it trained on;
configs written from now on carry the key, and hand-written YAMLs get the default (on). On a changed
cell, `eval.py` seeds only episode 1, and the deployment draws share one stream, so every later
episode's starts differ from an off-zone eval, the RL unit's hex included (not restructured).

## Addendum (2026-11-26): re-measured on the final pre-retrain sim, with more tie streams

The review of the last measurement found 18–22 games per hex (one tie stream per stationary
hex) with several hexes near the 0.5 cut, and the result depending on the tie-break's random key.
Re-measured on sim `2222747` (clean worktree; the sim is unchanged since `8d6ba97`: melee-choice
merged with its review fixes, the AMS range fix), `princess_start_hexes.py measure -k 100`, 40
rounds. Downtown: `--reps 10` (10 tie streams per stationary hex, 180–220 games per hex), the
Locust, Preta and UrbanMech cells extended to 20 (`--rep0 10`, `merge`; 360–440 per hex). Woodland,
Desert Mountain 2, BattleForce 2 (all six units) and Grasslands (Hunchback, Trebuchet, UrbanMech,
Preta) at one stream, as before; Jenner / Locust Grasslands not run (slow; no cut is possible
outside Downtown, which has the only Java parking hexes; the file now has no entry for them,
which is the same zone as an empty list). `build --write --commit 2222747`.

**The cut lists are unchanged**: Downtown south — Hunchback (9,15) (10,15) (11,16) (12,15) (12,16)
(13,16); Trebuchet the same six; Preta (11,16) (12,16) (13,16); Jenner and Locust (11,16) (13,16);
UrbanMech none; nothing on any other board or strip. `tests/test_passive_starts.py` passes
unchanged.

**Sample size against the rule.** Share ≥ ½ (rule 1): no hex whose cut depends on it is within
2 SE of 0.5 at the final sample. The closest is the Locust's (13,16) at 0.556 ± 0.052 (2 SE,
n = 360); at 10 streams it was 0.56 ± 0.07, inside — the reason the Locust cell got 20. The Preta's
west (1,1) sits at 0.52 ± 0.05 but cannot be cut (none of its no-contact games ends in a Java
parking hex). **The margin rule (2) cannot be made unmarginal by sampling** in two cells, whose gap
sits on the 0.3 line itself:
- Preta south: lowest cut (12,16) 0.667 vs highest kept (10,15) 0.358, gap 0.31 ± 0.07 → cut;
- UrbanMech south: the cul-de-sac six at 0.66–1.0 vs (15,16) 0.367, gap 0.29 ± 0.07 → nothing
  cut (at 10 streams the gap was 0.31 and the six would have been cut; at 20 it is 0.29).

Also on the line but not affecting any cut: Preta north (gap 0.27 ± 0.07), without Java parking. So the Preta's three and the UrbanMech's none are
decisions of the 0.3 constant, not of the data; the rule is kept as stated. Every other cut group
clears the margin by ≥ 0.18 (Hunchback 0.48, Trebuchet 0.51, Jenner 0.72, Locust 0.55).

## Addendum (2026-11-26): re-measured on master `632bfc5`, after the candidate-path and pilot-damage merges

Same design as the addendum above (clean worktree at `632bfc5`, `-k 100`, 40 rounds; Downtown 10 tie
streams per stationary hex, Locust / Preta / UrbanMech 20; the other boards one stream; Jenner /
Locust Grasslands not run). Raw cells: `runs/princess_starts_632bfc5/` (gitignored). **All 112 cut
lists unchanged**; the data file is not rewritten. Margin cells: Preta south 0.67 vs 0.36 (gap 0.31,
cut), UrbanMech south 0.66 vs 0.37 (0.29, none), Locust (13,16) 0.56. The scoreboard retrain
trains on these zones.

## Addendum (2026-11-29): re-measured on the batch-final sim `7830c0d` — the lists shrink while passivity grows

Same design (clean pinned worktree at `5e153e9`, whose `megamek_gym/sim/` is `7830c0d`'s; `-k 100`, 40 rounds;
Downtown 10 tie streams per stationary hex, Locust / Preta / UrbanMech 20 by `--rep0 10` + `merge`; Woodland,
Desert Mountain 2, BattleForce 2 all six units and Grasslands Hunchback / Trebuchet / UrbanMech / Preta at one
stream; Jenner / Locust Grasslands not run). `build --write --commit 5e153e9`; the data file is rewritten
(`tests/test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool` had failed since the skid rule).

**Cut lists that changed (all Downtown, south strip; nothing is cut on any other board or strip, as before):**

| Unit | before (`2222747`) | now |
|---|---|---|
| Hunchback | (9,15) (10,15) (11,16) (12,15) (12,16) (13,16) | unchanged |
| Trebuchet | the same six | without (9,15): five |
| Preta | (11,16) (12,16) (13,16) | none |
| Jenner | (11,16) (13,16) | none |
| Locust | (11,16) (13,16) | none |
| UrbanMech | none | none |

**The lists did not shrink because she fights from these hexes now.** The no-contact shares of the south strip rose
almost everywhere (stationary opposing unit, as always in this measurement):

| Unit | hexes at share ≥ ½, before → now | examples (share before → now) | why the rule cuts what it cuts |
|---|---|---|---|
| Hunchback | 6 → 6 | (10,15) 0.78 → 0.92, (9,16) 0.21 → 0.38 | lowest cut 0.80 vs next 0.38: margin 0.42 |
| Trebuchet | 6 → 5 | (10,15) 0.72 → 0.94, (9,15) 0.62 → 0.38 | lowest cut 0.75 vs (9,15) 0.38: margin 0.37 |
| Preta | 3 → 6 | (10,15) 0.36 → 0.93, (12,15) 0.11 → 0.78, (8,16) 0.01 → 0.64 | lowest 0.64 vs next 0.42: margin 0.22 < 0.3, nothing cut |
| Jenner | 2 → 5 | (12,16) 0 → 0.61, (10,15) 0 → 0.58, (12,15) 0 → 0.58 | lowest 0.58 vs (9,15) 0.35: margin 0.23, nothing cut |
| Locust | 2 → 3 | (10,15) 0 → 0.61, (12,15) 0 → 0.46 | lowest 0.61 vs (12,15) 0.46: margin 0.15, nothing cut |
| UrbanMech | 6 → 7 | (0,16) 0.22 → 0.97 (no Java parking), (9,16) 0.35 → 0.50 | margin fails as before |

So on this sim the default rule leaves starts with a no-contact share of 0.6–0.9 in the Preta, Jenner and Locust
opponent zones on Downtown. The rule is kept as stated and the file follows it; **whether the margin rule should
change (or the Downtown zones be re-cut by a share threshold alone) is an open decision** — Downtown is held out of
the open-board retrain, so nothing trained now depends on it. The UrbanMech's south-west corner (0,16), from which
Java's Princess walks out, is passive again in the sim (349 of 360 games; 0.22 before): a sim-vs-Java difference,
cause not established, pinned in `tests/test_passive_starts.py::TestData::test_sw_pocket_measured_and_not_cut`.
The measurement plays against a unit that never moves; the parity gate's Princess cells on Downtown (scripted
engaging unit) agree with Java for the Hunchback, Trebuchet, Locust and Jenner, so this passivity is specific to
an opponent she cannot see.

**Zones of the other boards are unchanged.** `MegaMekSimEnv.zone_summary_for_config` before / after the rewrite,
every RL unit × opponent unit × axis (`ns`, `ew`) on Woodland, Desert Mountain 2 and Grasslands C (216 records)
and the 40 configs of `configs/open_board_retrain/`: identical (flag, sizes, cut hexes, hash). Changed: 24
Downtown `ns` records (opponent Trebuchet, Preta, Jenner or Locust), nothing else. The file must still not be
deployed to the box in the middle of a run that plays Downtown; for the open-board retrain it is inert.

**Decision (user, 2026-12-01): the 0.3 margin rule stays**, and the re-measured lists go in with the next sim
batch (branch `batch-1201`, which reverts the `batch-final` revert `355e11c`; the Downtown game-hash cells are
re-recorded there with the rest of the batch).

## Addendum (2026-12-04): re-measured on sim `39f3d84` — every cut list unchanged

The batch-1201 sim (run-damage roll, Princess's line of sight at current heights, physical-attack fixes) made the
file's measured counts stale: `tests/test_passive_starts.py::TestMeasurement::test_data_file_reproduces_the_tool`
failed on master (Downtown Jenner (11,16) 132 → 133, (12,16) 109 → 110). Re-measured with the 2026-11-29 design,
unchanged: clean worktree at megamek-gym `f3ee3f9` (`megamek_gym/` = sim `39f3d84`), compiled pathfinder built for it
(fingerprint `82d9db2d1d6c7169`), `measure -k 100 --max-rounds 40`, Downtown 10 tie streams per stationary hex and
Locust / Preta / UrbanMech 20 (`--rep0 10` + `merge`), Woodland / Desert Mountain 2 / BattleForce 2 all six units and
Grasslands Hunchback / Preta / Trebuchet / UrbanMech one stream, Jenner / Locust Grasslands not run; 4 workers,
~2 h 50 min wall. `build --write --commit f3ee3f9`; the rule (share ≥ ½, 0.3 margin, Java parking) applied as fixed.

- **`excluded`: identical to the 2026-11-29 file** on every board, unit and strip: Downtown south Hunchback (9,15)
  (10,15) (11,16) (12,15) (12,16) (13,16), Trebuchet the same without (9,15), nobody else, nothing off Downtown. **No
  deployment zone changes**; the file can be deployed with any later box deploy.
- **`measured`: 80 of 3,946 hex counts changed**, all small: Downtown Locust 23, Preta 21, Jenner 17, Trebuchet 3;
  BattleForce 2 Trebuchet 15 (west strip, shares down by up to 0.18: (0,8) 14 → 8 of 34) and Preta 1. Woodland,
  Desert Mountain 2 and Grasslands unchanged hex for hex.
- **Margin cells (south strip, Downtown):** Preta six hexes at 0.64–0.93 vs (6,15) 0.42 (gap 0.22, nothing cut); Jenner
  five at 0.58–0.74 vs (9,15) 0.35 (0.23); Locust three at 0.62–0.73 vs (12,15) 0.46 (0.15); UrbanMech seven at
  0.75–1.0 vs (9,16) 0.50; Hunchback lowest cut 0.80 vs 0.38, Trebuchet 0.75 vs 0.38. As on `7830c0d`.
- `tests/test_passive_starts.py` passes on master `533af4c` (46 passed; master's sim includes the `rl-physical-api`
  merge, games identical with its default off).

## Addendum (2026-12-06): Downtown re-measured on the integrated `0fea999` (buildings B2–B4) — every cut list unchanged

The buildings port (B2–B4, merged with `fix-batch-1206`, `obs-los-rule` and `sprint-validation` in master `0fea999`)
changes Princess's games on City (Downtown) only, so the file's Downtown counts were stale
(`test_data_file_reproduces_the_tool`: Jenner south (11,16) 133 → 142 no-contact games of 180). Re-measured the
Downtown cells only, with the 2026-11-29 design unchanged: clean worktree at `0fea999` (branch `rerecord-1207`),
compiled pathfinder built for it (fingerprint `f57cc0dd3a1bc2bc`), `measure --boards Downtown -k 100
--max-rounds 40`, 10 tie streams per stationary hex, Locust / Preta / UrbanMech 20 (`--rep0 10` + `merge`), 6 + 3
workers, ~55 min wall. Every other board's cells are the `f3ee3f9` cells (`runs/princess_starts_f3ee3f9/`; the
integrated tree changes no game off Downtown: game-hash gate, every open-board and BattleForce 2 digest identical
up to the round log's `mp_sprint` field); `build --write --commit 0fea999` over the combined set.

- **`excluded`: identical to the previous file** on every board, unit and strip: Downtown south Hunchback (9,15)
  (10,15) (11,16) (12,15) (12,16) (13,16), Trebuchet the same without (9,15), UrbanMech the Java-confirmed parking
  start (0,16) (349 / 360 no-contact, 345 ending on (1,15), as before), nobody else, nothing off Downtown. **No
  deployment zone changes.**
- **`measured`: 221 Downtown hex counts changed** (Preta 67, Locust 62, Jenner 41, Trebuchet 34, UrbanMech 14,
  Hunchback 3); every count off Downtown unchanged hex for hex.
- **Margin cells (south strip):** Hunchback lowest cut 0.80 vs (9,16) 0.38 (gap 0.42); Trebuchet 0.75 vs (9,15) 0.40
  (0.35; was 0.37); Preta six hexes at 0.65–0.93 vs (6,15) 0.43 (0.22, nothing cut); Jenner five at 0.62–0.79 vs
  (9,15) 0.38 (0.24); Locust three at 0.65–0.79 vs (12,15) 0.48 (0.17; was 0.15); UrbanMech seven at 0.75–1.0 vs
  (9,16) 0.50 (margin fails; (0,16) cut by its `JAVA_PARKING_STARTS` entry). No cut sits nearer the 0.3 line than
  before.
- `tests/test_passive_starts.py` passes on the re-measured file (50 passed).
