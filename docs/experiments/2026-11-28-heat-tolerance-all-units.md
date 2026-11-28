# RL-side heat tolerance on every unit (eval-only)

Date: 2026-11-28 · Status: running
Git: measured on a clean `git worktree` at megamek-gym `66b3f73` (the scoreboard retrain's deploy
head; `git diff 632bfc5..66b3f73 -- megamek_gym/` is empty, so the sim is `632bfc5`, the sim every
checkpoint here was trained on); tool `tools/analysis/fire_variants.py` as at that commit
(unchanged since `552aaf7`); no Java

## Hypothesis

The [firing-headroom entry](2026-11-25-firing-headroom.md) found one fixed-rule gain: the Jenner
mirror wins +6.6 (post hoc +6.6 / +8.2 / +9.4, pooled about +7.7 ± 1.5) when the RL unit's plan
uses heat tolerance capacity − heat (`cool`) instead of Princess's capacity − heat + 5. Those
movers were stale survey checkpoints trained before fire-plan parity (`054ebdd`). The BACKLOG row
"RL-side heat tolerance on every unit (eval-only)" asks whether that is a Jenner fact or a general
mis-tuning of Princess's +5 buffer for the RL side — now on the retrained movers of sim `632bfc5`
(`runs/cnn-mir-<unit>-<board>-sb1125__9401__*`, `latest.pt`), which were trained with the automatic
plan they are compared against.

**Question.** With the movement policy frozen, does the RL unit win more with a fixed cooler heat
rule (`cool`) or a hard heat-neutral cap (`neutral`) than with the automatic plan (`princess`), on
which units and boards?

**Cells.** All 36 retrain checkpoints, seed 9401 (6 units × 6 board cells, mirrors). The five open
cells (Woodland, Desert Mountain 2, BattleForce 2, Grasslands 32×17 with north / south deployment
`grass`, and the same board with east / west deployment `grassew`) are the reading. **Downtown is read separately** and does not
enter the decision rule: its cells carry the unported skid rule
([skid cells](2026-11-28-skid-cells.md)), so a change of firing that changes how often units meet
on pavement is confounded with a rule the sim does not have.

**Arms.** `princess` (baseline), `cool`, `neutral` (the variants of the firing-headroom entry,
unchanged). 500 paired greedy games per cell and arm, env seeds 1000–1499 (the same seeds in every
arm). The tool also records, on the `princess` arm's own states, the share of the RL unit's firing
phases in which each fixed variant's plan (`alpha`, `cool`, `neutral`, `hot`, `hold_ammo`) differs
from the automatic one; it is reported for every cell.

**Predictions (before any measured game).** From the loadouts (weapon heat vs sink capacity):

- Locust (10 sinks; one medium laser and machine guns), UrbanMech (10; AC/10 and a small laser),
  Preta (22 capacity; two PPCs): `cool` / `neutral` plans differ in < 3 % of firing phases; every
  Δ within ± 1.5.
- Trebuchet (18 sinks, 17 heat of weapons): plans differ in 5–40 % of phases (running heat);
  Δ within ± 3 on every board.
- Hunchback (13 sinks, 14 heat): differs as before (~45 % `cool`, ~75 % `neutral`); Δ within ± 3
  (the old checkpoint: −2.2 / −2.8).
- Jenner (10 sinks, 15 heat + jump heat): differs > 50 %; `cool` +0 to +6 per open board (smaller
  than the stale movers' +7.7: these movers trained with the automatic plan); `neutral` negative.

**Decision rule.** Per cell, Δ = paired difference in win % of a variant against `princess` on the
same seeds, SE from the per-game paired differences, cell threshold T = max(3.0, 2 × SE). Per unit,
pool its five open-board cells (2,500 paired games): Δ_unit with its SE, unit threshold
T_u = max(2.0, 2 × SE). A unit **gains** under a variant if Δ_unit > T_u, **loses** if
Δ_unit < −T_u, else is flat. A unit has **no firing decision** if `cool` and `neutral` plans differ
in < 5 % of its firing phases on every open board.

- **General mis-tuning** (a fixed RL-side heat rule is worth proposing to the user as a recipe arm
  on all units): `cool` gains on at least 3 of the 5 non-Jenner units.
- **Heat-bound units only** (propose a per-unit heat rule / a learned heat knob only where it pays):
  `cool` or `neutral` gains on the Jenner and on at most 2 other units; the report names them.
- **No fixed-rule gain on the retrained movers** (the old Jenner gain was a stale-mover fact; no
  fixed rule is proposed; a learned firing choice has room only where plans differ): no unit gains
  under either variant.
- A cell-level Δ > T on a unit that is flat overall is reported, not counted.
- Downtown cells: reported per cell with the same T, labelled "skid gap", outside the rule.

What the result does and does not say: the movers were trained with the automatic plan, so every
variant is played by a mover tuned to a different firer (biased against the variants); a gain is a
lower bound on what a heat rule co-trained with movement could add; a null bounds only these
fixed rules with these movers. The share of differing phases bounds where *any* firing choice
among these rules can matter at all.

## Setup

- Worktree `66b3f73` (session scratchpad), `runs/` symlinked; the main checkout's interpreter with
  the worktree first on `sys.path` (a throwaway wrapper asserts `megamek_gym` and the tool are
  imported from the worktree and sets one torch thread). Pure-Python pathfinder (the compiled one
  does not exist at that commit; games are bit-identical either way).
- Workstation, at most 6 processes.

## Runs

## Results

## Conclusion

## Next steps
