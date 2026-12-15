# The UrbanMech column under finite ammo

> **Bottom line** — *The UrbanMech column under finite ammo* · kind `experiment` · verdict `superseded`
> **Q:** What does the recipe score for the UrbanMech mirror once its AC/10 has ten rounds of ammunition?
> **A:** Open boards averaged 49.9 % wins (vs 76.8) with many dry-bin stalls, but the runs trained on a sim with since-fixed ammo and to-hit errors; the same policy scores 54.5 on the corrected sim. Scoreboard unchanged.

Date: 2026-11-24 · Status: concluded (2026-11-25)
Git: megamek-gym `e7f94fe` (the ammo fix; box code `563699d`, entry launched at `1031758`), megamek `06515dd384`

> **Read this first.** Every number below is "finite ammo, sim as of `1031758`" (pre-`270ee95`
> to-hit rules). That sim was later found to differ from MegaMek in ways that decide UrbanMech
> games (see Conclusion). These cells are a record of that sim, not BASELINES replacements.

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
- 2026-11-25 ~08:46 UTC: finished `cnn-mir-urbie-woodland-ammo-coveroff__9401__20261125_055627` in 2h48 (train win 18.4 %, rolling 32.0 %).
- 2026-11-25 ~08:46 UTC: finished `cnn-mir-urbie-bf2-ammo__9401__20261125_055624` in 2h48 (train win 47.3 %, rolling 58.0 %).
- 2026-11-25 ~08:48 UTC: finished `cnn-mir-urbie-bf2-ammo-coveroff__9401__20261125_055631` in 2h50 (train win 48.5 %, rolling 68.0 %).
- 2026-11-25 10:28 UTC: finished `cnn-mir-urbie-grass-ammo__9401__20261125_055609` in 4h31 (sps 183, train win 32.0 %, rolling 52.0 %).
- 2026-11-25 10:30 UTC: finished `cnn-mir-urbie-grassew-ammo__9401__20261125_055611` in 4h33 (sps 182, train win 41.1 %, rolling 42.0 %).
- 2026-11-25 ~10:42 UTC: last of the 16 evals recorded; queue file moved to `done/`, 24 of 24 entries
  succeeded, no crash or stall.
- 2026-11-25 (workstation, after the queue): 200 greedy replays (seeds 1000–1199,
  `mirror_draw_diagnosis.py`) of the Woodland and Woodland flag-off checkpoints on a checkout of
  `1031758`, and of the Woodland and BattleForce 2 checkpoints on the current tree (`e8c9e80`).

## Results

Greedy, 2 × 1,000 episodes per run, on the box's sim (`563699d` = sim as of `1031758`). All cells
are **finite ammo, pre-`270ee95` to-hit rules**.

| Board | Run (`cnn-mir-urbie-…__9401__20261125_*`) | Win % seed 1 / 2 | Mean | W / L / D (2,000) | Draw % | Rounds | Old cell | Predicted |
|---|---|---|---|---|---|---|---|---|
| Woodland | `woodland-ammo` | 31.7 / 32.3 | **32.0** | 640 / 337 / 1023 | 51 | 29.5 | 74.5 (2 % d) | 65–72, d 5–10 % |
| BattleForce 2 | `bf2-ammo` | 64.7 / 65.2 | **65.0** | 1299 / 428 / 273 | 14 | 18.4 | 77.0 (1 % d) | 70–75, d 5–10 % |
| Grasslands N/S | `grass-ammo` | 47.6 / 47.7 | **47.7** | 953 / 456 / 591 | 30 | 23.3 | 76.2 (1 % d) | 68–74, d 5–10 % |
| Grasslands E/W | `grassew-ammo` | 57.7 / 52.3 | **55.0** | 1100 / 478 / 422 | 21 | 23.7 | 79.5 (1 % d) | 70–77, d 5–10 % |
| Desert Mtn 2 | `desert-ammo` | 41.7 / 43.5 | **42.6** | 852 / 157 / 991 | 50 | 27.5 | 54.4 (37 % d) | 45–54, d ≥ 37 % |
| Downtown | `downtown-ammo` | 30.4 / 31.4 | **30.9** | 618 / 224 / 1158 | 58 | 29.9 | 44.0 (41.6 % d) | 33–42, d ≥ 45 % |
| Woodland, flag off (control) | `woodland-ammo-coveroff` | 39.7 / 40.3 | **40.0** | 800 / 444 / 756 | 38 | 25.4 | 74.5 | within 3 of flag-on |
| BattleForce 2, flag off (control) | `bf2-ammo-coveroff` | 68.6 / 65.0 | **66.8** | 1336 / 415 / 249 | 12 | 17.9 | 77.0 | within 3 of flag-on |

Eval seeds agree within a point except Grasslands E/W (5.4 apart) and the BattleForce 2 control
(3.6). One training seed per cell.

**Against the predictions.** Every open-board cell is below its predicted range: BattleForce 2 by
5, Grasslands E/W by 15, Grasslands N/S by 20, Woodland by 33. Every open-board draw rate is above
its range (12–51 % against 5–10 %). Desert and Downtown are 2 points under their ranges with the
predicted draw rates. The prediction was wrong on six of six win ranges and four of six draw
ranges.

**The decision rule.**

- *Open boards:* mean retrained 49.9 against 76.8, **26.9 below**, and draws above 15 % on three of
  four boards (14 % on the fourth). Third branch: on this sim the UrbanMech mirror is an
  ammunition-bound matchup that movement alone does not finish.
- *Controls:* BattleForce 2 passes (66.8 against 65.0, 1.8 apart). **Woodland fails** (40.0 against
  32.0, 8 apart, both eval seeds). So by the rule the like-for-like comparison with the old cells
  is the flag-off number: Woodland 74.5 → 40.0, BattleForce 2 77.0 → 66.8. One training seed per
  arm; the Woodland gap is outside the survey's ±2 seed band but is not replicated.
- *Downtown:* no bar. 30.9 with 58 % draws, the frozen `coverlos` policy's replay number (30.0).

**What the draws are** (200 replays each on the trained-on sim; Woodland 68 / 34 / 98, flag off
76 / 43 / 81, both in line with the box evals):

| Woodland checkpoint | Draws | of which stalled (both damaged) | never met | both AC/10 bins dry | LOS rounds in draws | Mean range in draws |
|---|---|---|---|---|---|---|
| flag on | 98 | 94 | 0 | 91 | 92 % | 3.2 |
| flag off | 81 | 78 | 0 | 74 | 89 % | 3.4 |

- The draws are not a standoff. The units are in sight of each other at three hexes for the whole
  game, both bins are empty, and two Small Lasers cannot finish the job in the rounds left.
- In the stalled draws the agent's shots needed 10.1 on average and hit 23 % of the time; in its
  wins 9.1 and 41 %. Even decided games end with 1.3 rounds left per side on average.
- Against the frozen old policy on the same sim and seeds (99 / 76 / 25): the retrained policy
  loses less than half as often (34), wins less (68) and draws four times as often (98). It
  learned not to lose the ten-round exchange, not to win it.
- The cover flag changes how many games stall (98 → 81), not what the stalls are.

**The same checkpoints on the current sim** (`e8c9e80`, 200 replays, not retrained):

| Checkpoint | Trained-on sim (box eval) | Current sim W / L / D | Win % | Draw % |
|---|---|---|---|---|
| Woodland | 32.0 (51 % d) | 109 / 45 / 46 | 54.5 | 23 |
| BattleForce 2 | 65.0 (14 % d) | 146 / 45 / 9 | 73.0 | 4.5 |

The Woodland policy gains 22 points from the rule corrections alone, and its remaining draws are
all stalled. On the current sim Princess is left with no viable weapon before the end in 77 of the
200 Woodland games and 52 of the BattleForce 2 games; Java's Princess would have withdrawn in
those (a win for the RL side), the sim's does not.

Caveats: one training seed per cell; the replay tables are 200 games (SE ≈ 3.5); Grasslands was
not replayed (the `1031758` checkout lacks the embedded board).

## Conclusion

**By the pre-registered rule: third branch (ammunition-bound, 26.9 below the old open-board mean,
draws 14–51 %). The rule's reading does not survive the sim corrections made while the runs
trained, so no scoreboard cell changes.**

- On the sim as of `1031758` the result is clear and replicated across four boards: with a
  ten-round bin, automatic firing and that sim's to-hit rules, the recipe learns to survive the
  exchange and then stalls with both bins dry. Half the Woodland games end that way.
- That sim was wrong in ways that produce exactly this outcome. Found and fixed after launch, each
  checked against Java ([empty-bin cross-validation](2026-11-24-empty-bin-crossval.md),
  [get-up roll](2026-11-25-get-up-roll.md)): +1 to hit every UrbanMech (not a MegaMek rule), shots
  fired at target numbers of 13 or more, no ammo conservation for Princess. Each wastes rounds from
  a ten-round bin.
- **Predictions the later findings undercut:**
  - The premise. The "−25 on Woodland from finite ammo" that motivated the open-board ranges was
    mostly the to-hit point: the frozen Woodland policy scores 68.5 with the first corrections and
    59.0 on `c8b120e`, against 49.5 here.
  - The third branch's reading ("a second firing-control testbed"). The retrained Woodland policy
    itself scores 54.5 on the current sim without retraining, and in MegaMek a both-bins-dry stall
    does not exist: Princess withdraws once her AC/10 is dry. The sim does not model that
    (user decision pending), so the draw rate here overstates the real one on any sim to date.
  - The Woodland control. The 8-point flag gap was measured where half the games stall; it says
    nothing reliable about `cover_requires_los` for this unit on a corrected sim.
  - Not undercut: Downtown stays draw-bound by start hex (never-met draws fire nothing), and the
    direction of Desert.
- BASELINES: the UrbanMech cells stay flagged superseded. These eight runs are not written into
  the tables.
- Ruled out: that a policy trained under the finite bin recovers the frozen-policy drop by
  positioning alone on that sim (it scored lower than the frozen policy on Woodland, 32.0 against
  49.5). Not established: anything about the UrbanMech mirror under MegaMek's actual rules.

## Next steps

1. **Retrain the UrbanMech column on the corrected sim** (existing BACKLOG row). Waits on the two
   open rule decisions that reach this unit: forced withdrawal (Princess with no viable weapon in
   26–39 % of the replays above) and the prone-with-destroyed-leg game end. Six cells, seed 9401,
   6 lanes × 3–5 h. Drop both cover-flag controls unless Woodland still draws above 15 %. The
   prediction in that row (72–78, ≤ 5 % draws) should be lowered for Woodland: this entry's policy
   still draws 23 % there on the current sim.
2. **Before that retrain, a workstation replay**: the frozen old and the retrained Woodland
   policies on the final sim once withdrawal is decided, 200 games each. If the stalled draws are
   gone, the retrain is a scoreboard refresh; if not, the Woodland cell is the place to look at
   ammunition under firing control. Minutes, no box time.
3. **UrbanMech Downtown engage value** (existing row): the finite-ammo Downtown specialist now
   exists, but it was trained on the superseded sim; run the sizing on the corrected-sim specialist
   instead.
4. Not proposed: an ammo-count observation or a second seed for these cells. Neither is worth box
   time on a sim that has been replaced.
