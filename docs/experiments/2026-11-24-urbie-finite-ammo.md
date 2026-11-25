# The UrbanMech column under finite ammo

Date: 2026-11-24 · Status: in-progress
Git: megamek-gym `e7f94fe` (the ammo fix), megamek `06515dd384`

## Hypothesis

Until `e7f94fe` the sim never spent autocannon ammo
([diagnosis entry](2026-11-24-urbanmech-downtown-draws.md)). The UrbanMech carries one weapon
that matters, an AC/10 with 10 rounds, and its existing mirror policies fired an 11th shot in
~20 % of games. Replayed with the 10-round bin, without retraining, they fall from 74.5 to 49.5
on Woodland, 77.0 to 69.5 on BattleForce 2 and 37 to 30 on Downtown (200 games each), with
stalled draws rising from ~1 % to 8–12 % on the open boards. Those policies never saw an empty
bin, so the replays are a lower bound. Firing is automatic (`firing_strategy: princess`), so the
only way a movement policy can save ammunition is by where it stands: closing before line of
sight opens, so that the ten shots are taken at short range.

**Question:** what does the current recipe score for the UrbanMech mirror when the bin is finite,
i.e. what are the correct scoreboard cells?

**Predicted** (greedy win %, 2 × 1,000 episodes):

| Board | Old cell (bottomless bin) | Frozen policy, finite bin | Predicted retrained |
|---|---|---|---|
| Woodland | 74.5 (2 % d) | 49.5 (12.5 % d) | 65–72, draws 5–10 % |
| BattleForce 2 | 77.0 (1 % d) | 69.5 (8.5 % d) | 70–75, draws 5–10 % |
| Grasslands N/S | 76.2 (1 % d) | not replayed | 68–74, draws 5–10 % |
| Grasslands E/W | 79.5 (1 % d) | not replayed | 70–77, draws 5–10 % |
| Desert Mtn 2 | 54.4 (37 % d) | not replayed | 45–54, draws ≥ 37 % |
| Downtown | 44.0 (41.6 % d, `coverlos`) | 30.0 (51.5 % d) | 33–42, draws ≥ 45 % |

**Decision rule.** The retrained numbers replace the UrbanMech cells in BASELINES whatever they
are; the rule is about what they mean:

- *Open boards (Woodland, BattleForce 2, both Grasslands), mean retrained vs mean old (76.8):*
  within 3 ⇒ the bottomless bin did not matter to a policy that learns the rule, the old cells
  were right for the wrong reason; 3–10 below ⇒ predicted, finite ammo is a real but modest cost
  and the mirror survey's "every unit 70–88 on open boards" reading needs the UrbanMech restated;
  more than 10 below, or draws above 15 % ⇒ the UrbanMech mirror is an ammunition-bound matchup
  that movement alone cannot finish, a second firing-control testbed next to Preta vs Hunchback.
- *Controls (`cover_requires_los: false` on Woodland and BattleForce 2):* the old cells were
  trained with the flag off and the new default is on. Flag-off within 3 of flag-on on both
  boards ⇒ the difference to the old cells is the ammo rule. A larger gap ⇒ report the old-recipe
  (flag-off) number as the like-for-like comparison and the flag-on number as the cell.
- *Downtown:* no bar; the never-met draws (nine start hexes) are untouched by the ammo rule and
  the cell is expected to stay draw-bound.

Decisive arms: the four open-board runs and the two controls. Desert and Downtown are scoreboard
replacements whose direction is predicted.

## Setup

- Configs: `configs/urbie_ammo/*.yaml`, queue `configs/queue_urbie_ammo.yaml` (8 training runs,
  16 chained evals).
- Baseline: the mirror-survey UrbanMech configs (`configs/mirror_survey/urbie_*.yaml`,
  `configs/mirror_survey_ew/urbie_grass_ew.yaml`), runs `cnn-mir-urbie-*-reach__9401__*`, and
  `cnn-mir-urbie-downtown-coverlos__9401__20261119_163923`.
- Key deltas: the sim at `e7f94fe` (ammo spent for every ammo-fed weapon); `cover_requires_los`
  written out (`true` in the six cells, `false` in the two controls); `exp_name`. Same seed
  (9401), 3M steps, reach channels, everything else unchanged.
- One seed per cell, as in the survey. The survey's seed band was ~±2 on open boards.

## Runs

- 2026-11-25 05:56 UTC: queue `queue__20261125_055608` picked up on the box (code `563699d`); all
  eight training lanes started together.
- 2026-11-25 ~08:25 UTC: finished `cnn-mir-urbie-desert-ammo__9401__20261125_055614` in 2h30 (sps 331, train win 29.4 %, rolling 38.0 %).
- 2026-11-25 ~08:25 UTC: finished `cnn-mir-urbie-downtown-ammo__9401__20261125_055618` in 2h27 (sps 338, train win 16.5 %, rolling 30.0 %).
- 2026-11-25 ~08:25 UTC: finished `cnn-mir-urbie-woodland-ammo__9401__20261125_055620` in 2h25 (sps 343, train win 16.3 %, rolling 26.0 %).

## Results

## Conclusion

## Next steps
