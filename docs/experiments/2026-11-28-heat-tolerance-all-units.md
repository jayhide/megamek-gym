# RL-side heat tolerance on every unit (eval-only)

> **Bottom line** — *RL-side heat tolerance on every unit* · kind `diagnostic` · verdict `mixed`
> **Q:** Does a cooler fixed heat rule or a heat-neutral cap for the RL unit's fire win more on any unit's retrained mover?
> **A:** Only on heat-bound units: Jenner cooler rule +3.7 pooled over five open cells, heat-neutral cap -14.5; Hunchback and Trebuchet flat, other units' plans never change on heat. No all-unit heat rule adopted.

Date: 2026-11-28 · Status: **concluded 2026-11-28** — heat-bound units only: `cool` gains on the Jenner alone (+3.7 ± 1.2 pooled over its five open cells, half the stale movers' +7.7), every other unit flat; `neutral` costs the Jenner 14.5; the Preta, Locust and UrbanMech have no heat decision at all (< 1.5 % of firing phases)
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

No training. 2026-11-28, workstation, 6 processes (load 30 from the other agents for most of it),
worktree `66b3f73` with `runs/` and `../megamek` symlinked (the first pass failed on every board
but Woodland: the sim loads non-embedded boards from `<megamek_dir>/megamek/data/boards`, resolved
against the worktree; the 30 failed cells were rerun unchanged after the symlink, no game was
counted from the failed pass). 36 checkpoints × 3 arms × 500 games = 54,000 games, ~1 h 10 min.
Per-game records in the session scratchpad (not kept).

## Results

### A. Per cell

Δ = paired win-% difference against `princess` on env seeds 1000–1499 ± SE; T = max(3, 2 SE);
**bold** = |Δ| > T. ΔW−L = paired difference of (win − loss) in points. "differs" = share of the
RL unit's firing phases (on the `princess` arm's states) in which each variant's plan differs
from the automatic one (`alpha` / `hot` / `hold_ammo` probed only, not played). Heat ≥ 10 = share
of rounds the RL unit ends at heat ≥ 10, `princess` → `cool` → `neutral`. Downtown rows are
outside the rule (skid gap).

| Unit | Board | princess W / L / D | cool Δwin ± SE (T) | cool ΔW−L | neutral Δwin ± SE (T) | neutral ΔW−L | differs alpha / cool / neutral / hot / hold_ammo % | heat≥10 % p→c→n |
|---|---|---|---|---|---|---|---|---|
| Jenner | woodland | 74.4 / 24.0 / 1.6 | +3.6 ± 2.7 (5.3) | +7.4 ± 5.2 | **-31.4 ± 3.0** (5.9) | -62.0 ± 5.8 | 59.9 / 64.0 / 88.9 / 50.3 / 26.7 (3608 ph) | 13.8→3.5→2.5 |
| Jenner | desert | 58.6 / 39.4 / 2.0 | +2.0 ± 3.1 (6.1) | +4.0 ± 6.0 | **-9.0 ± 3.1** (6.3) | -18.6 ± 6.2 | 54.8 / 78.3 / 82.6 / 52.0 / 30.6 (5152 ph) | 7.3→3.0→2.1 |
| Jenner | bf2 | 89.8 / 9.2 / 1.0 | +3.2 ± 1.7 (3.5) | +5.8 ± 3.4 | **-10.2 ± 2.2** (4.3) | -20.2 ± 4.2 | 65.6 / 68.4 / 90.6 / 59.7 / 17.9 (3596 ph) | 9.5→2.6→0.7 |
| Jenner | grass | 58.8 / 39.8 / 1.4 | +4.8 ± 3.0 (6.1) | +9.2 ± 6.0 | **-9.8 ± 3.0** (6.0) | -19.0 ± 6.0 | 65.0 / 79.9 / 87.4 / 58.1 / 32.2 (5041 ph) | 9.7→3.6→1.8 |
| Jenner | grassew | 59.4 / 39.8 / 0.8 | +4.8 ± 3.0 (5.9) | +11.2 ± 5.8 | **-12.0 ± 3.0** (6.0) | -23.2 ± 6.0 | 65.0 / 78.4 / 89.1 / 59.6 / 31.0 (4239 ph) | 8.6→3.8→2.0 |
| Jenner | downtown | 90.6 / 7.4 / 2.0 | -3.2 ± 1.8 (3.7) | -6.2 ± 3.3 | **-17.8 ± 2.3** (4.6) | -33.8 ± 4.3 | 30.7 / 64.9 / 87.0 / 27.0 / 14.2 (2741 ph) | 5.7→2.8→0.5 |
| Locust | woodland | 72.0 / 27.2 / 0.8 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | 0.3 / 0.2 / 0.2 / 0.2 / 53.2 (6172 ph) | 1.9→1.8→1.8 |
| Locust | desert | 70.2 / 21.2 / 8.6 | +0.0 ± 0.0 (3.0) | +0.2 ± 0.2 | +0.0 ± 0.0 (3.0) | +0.2 ± 0.2 | 0.3 / 0.2 / 0.2 / 0.2 / 32.2 (8710 ph) | 1.5→1.7→1.7 |
| Locust | bf2 | 77.2 / 19.8 / 3.0 | +0.2 ± 0.2 (3.0) | +0.2 ± 0.2 | +0.2 ± 0.2 (3.0) | +0.2 ± 0.2 | 0.4 / 0.2 / 0.2 / 0.2 / 70.4 (8348 ph) | 1.4→1.3→1.3 |
| Locust | grass | 78.8 / 19.0 / 2.2 | -0.2 ± 0.2 (3.0) | -0.4 ± 0.4 | -0.2 ± 0.2 (3.0) | -0.4 ± 0.4 | 0.2 / 0.2 / 0.2 / 0.1 / 72.5 (7938 ph) | 1.2→1.2→1.2 |
| Locust | grassew | 76.2 / 20.2 / 3.6 | +0.0 ± 0.3 (3.0) | +0.0 ± 0.6 | +0.0 ± 0.3 (3.0) | +0.0 ± 0.6 | 0.4 / 0.1 / 0.2 / 0.2 / 74.9 (8084 ph) | 1.3→1.3→1.4 |
| Locust | downtown | 23.0 / 4.8 / 72.2 | -0.2 ± 0.2 (3.0) | +0.2 ± 0.3 | -0.4 ± 0.3 (3.0) | -0.2 ± 0.5 | 0.2 / 0.2 / 0.3 / 0.2 / 56.3 (7624 ph) | 0.8→0.7→0.7 |
| Preta | woodland | 76.8 / 17.0 / 6.2 | +1.2 ± 0.6 (3.0) | +2.2 ± 1.2 | +1.0 ± 0.6 (3.0) | +1.8 ± 1.1 | 0.4 / 1.0 / 1.2 / 0.4 / 0.0 (10350 ph) | 1.7→1.2→1.2 |
| Preta | desert | 64.2 / 20.6 / 15.2 | +0.6 ± 0.5 (3.0) | +1.4 ± 1.0 | +0.8 ± 0.6 (3.0) | +1.6 ± 1.1 | 0.1 / 0.6 / 0.8 / 0.1 / 0.0 (7439 ph) | 1.2→1.1→1.0 |
| Preta | bf2 | 89.0 / 9.8 / 1.2 | +0.2 ± 0.5 (3.0) | +0.4 ± 1.1 | +0.8 ± 0.5 (3.0) | +1.6 ± 1.0 | 0.7 / 1.3 / 1.5 / 0.7 / 0.0 (6842 ph) | 2.0→1.7→1.3 |
| Preta | grass | 78.0 / 17.8 / 4.2 | +0.0 ± 0.6 (3.0) | -0.2 ± 1.1 | -0.4 ± 0.5 (3.0) | -0.8 ± 1.0 | 0.4 / 0.8 / 0.9 / 0.4 / 0.0 (9340 ph) | 1.6→1.4→1.3 |
| Preta | grassew | 78.0 / 17.8 / 4.2 | +0.4 ± 0.4 (3.0) | +0.2 ± 0.7 | +0.4 ± 0.4 (3.0) | +0.2 ± 0.7 | 0.3 / 0.8 / 1.0 / 0.3 / 0.0 (9526 ph) | 1.6→1.1→1.1 |
| Preta | downtown | 67.6 / 14.4 / 18.0 | -0.2 ± 0.4 (3.0) | +0.0 ± 0.8 | -0.4 ± 0.5 (3.0) | -0.2 ± 0.8 | 0.2 / 0.7 / 0.8 / 0.2 / 0.0 (8010 ph) | 1.0→0.8→0.8 |
| Trebuchet | woodland | 79.0 / 19.4 / 1.6 | -0.4 ± 0.7 (3.0) | -1.0 ± 1.5 | -0.6 ± 0.9 (3.0) | -1.6 ± 1.7 | 1.6 / 4.1 / 7.9 / 1.6 / 27.7 (2542 ph) | 4.5→4.0→3.8 |
| Trebuchet | desert | 72.2 / 25.0 / 2.8 | -0.8 ± 0.9 (3.0) | -0.6 ± 1.8 | -1.2 ± 1.2 (3.0) | -2.0 ± 2.3 | 1.4 / 4.3 / 8.4 / 1.4 / 34.4 (2504 ph) | 3.7→3.3→2.8 |
| Trebuchet | bf2 | 91.8 / 7.0 / 1.2 | +0.8 ± 0.6 (3.0) | +1.0 ± 1.0 | +0.6 ± 0.6 (3.0) | +0.8 ± 1.0 | 2.2 / 3.9 / 4.8 / 2.2 / 53.4 (3786 ph) | 2.7→1.5→1.1 |
| Trebuchet | grass | 75.8 / 22.2 / 2.0 | +0.4 ± 1.1 (3.0) | +1.2 ± 2.2 | +0.8 ± 1.4 (3.0) | +1.6 ± 2.8 | 2.0 / 8.2 / 16.3 / 2.0 / 32.9 (2878 ph) | 4.0→2.5→2.4 |
| Trebuchet | grassew | 81.8 / 15.2 / 3.0 | -0.2 ± 0.7 (3.0) | +0.0 ± 1.2 | -1.2 ± 0.9 (3.0) | -2.0 ± 1.7 | 1.3 / 3.5 / 7.3 / 1.3 / 21.2 (2448 ph) | 2.3→1.9→1.8 |
| Trebuchet | downtown | 77.8 / 16.8 / 5.4 | -0.4 ± 0.9 (3.0) | -1.0 ± 1.8 | -0.2 ± 1.1 (3.0) | -1.0 ± 2.2 | 2.0 / 5.6 / 8.5 / 2.0 / 46.1 (2885 ph) | 2.9→2.6→2.5 |
| Hunchback | woodland | 79.8 / 17.6 / 2.6 | +1.4 ± 2.4 (4.8) | +1.6 ± 4.6 | -2.4 ± 2.4 (4.8) | -5.8 ± 4.7 | 11.1 / 53.5 / 75.3 / 11.1 / 22.7 (2877 ph) | 3.5→3.1→2.6 |
| Hunchback | desert | 60.8 / 18.8 / 20.4 | -2.0 ± 2.4 (4.7) | -4.8 ± 4.4 | -1.0 ± 2.4 (4.8) | -2.2 ± 4.4 | 2.4 / 39.4 / 58.9 / 2.4 / 17.2 (2298 ph) | 1.2→1.2→1.1 |
| Hunchback | bf2 | 82.6 / 14.4 / 3.0 | +0.6 ± 1.8 (3.6) | -0.2 ± 3.6 | +1.0 ± 2.1 (4.2) | +0.8 ± 4.1 | 2.9 / 32.1 / 55.2 / 2.8 / 25.5 (3662 ph) | 2.5→1.5→1.1 |
| Hunchback | grass | 76.2 / 22.0 / 1.8 | +0.2 ± 2.0 (3.9) | +0.2 ± 3.8 | **-5.6 ± 2.5** (4.9) | -10.4 ± 4.7 | 3.4 / 26.4 / 65.3 / 3.4 / 19.1 (2490 ph) | 3.7→3.0→2.8 |
| Hunchback | grassew | 77.6 / 20.4 / 2.0 | +3.4 ± 2.3 (4.6) | +6.4 ± 4.4 | -0.2 ± 2.4 (4.8) | -0.2 ± 4.7 | 3.5 / 38.9 / 67.8 / 3.5 / 23.6 (2863 ph) | 2.1→1.4→1.3 |
| Hunchback | downtown | 35.4 / 20.2 / 44.4 | +1.4 ± 2.1 (4.3) | +2.4 ± 3.3 | -1.4 ± 2.4 (4.8) | -3.0 ± 3.9 | 1.5 / 27.1 / 42.6 / 1.3 / 29.9 (1982 ph) | 0.8→0.7→0.7 |
| UrbanMech | woodland | 81.2 / 16.8 / 2.0 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | 0.0 / 0.0 / 0.2 / 0.0 / 22.8 (4544 ph) | 0.8→0.8→0.9 |
| UrbanMech | desert | 64.8 / 10.6 / 24.6 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | 0.0 / 0.1 / 0.1 / 0.0 / 16.8 (3706 ph) | 0.6→0.6→0.6 |
| UrbanMech | bf2 | 81.6 / 16.6 / 1.8 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | 0.1 / 0.0 / 0.2 / 0.1 / 22.4 (4355 ph) | 0.4→0.5→0.4 |
| UrbanMech | grass | 73.8 / 21.2 / 5.0 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | -0.2 ± 0.2 (3.0) | -0.4 ± 0.4 | 0.0 / 0.0 / 0.1 / 0.0 / 26.8 (5444 ph) | 0.4→0.4→0.5 |
| UrbanMech | grassew | 75.8 / 18.8 / 5.4 | +0.2 ± 0.2 (3.0) | +0.4 ± 0.4 | +0.2 ± 0.2 (3.0) | +0.4 ± 0.4 | 0.1 / 0.0 / 0.0 / 0.0 / 22.0 (5182 ph) | 0.3→0.4→0.4 |
| UrbanMech | downtown | 30.6 / 23.2 / 46.2 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | +0.0 ± 0.0 (3.0) | +0.0 ± 0.0 | 0.1 / 0.2 / 0.2 / 0.1 / 23.8 (3906 ph) | 0.4→0.5→0.5 |

### B. Per unit, five open cells pooled (2,500 paired games; the decision rule)

T_u = max(2, 2 SE).

| Unit (5 open cells pooled) | cool Δwin ± SE (T_u) | cool verdict | neutral Δwin ± SE (T_u) | neutral verdict | cool ΔW−L | neutral ΔW−L |
|---|---|---|---|---|---|---|
| Jenner | +3.68 ± 1.22 (2.4) | gains | -14.48 ± 1.30 (2.6) | loses | +7.52 ± 2.40 | -28.60 ± 2.56 |
| Locust | +0.00 ± 0.08 (2.0) | flat | +0.00 ± 0.08 (2.0) | flat | +0.00 ± 0.16 | +0.00 ± 0.16 |
| Preta | +0.48 ± 0.24 (2.0) | flat | +0.52 ± 0.23 (2.0) | flat | +0.80 ± 0.46 | +0.88 ± 0.44 |
| Trebuchet | -0.04 ± 0.37 (2.0) | flat | -0.32 ± 0.47 (2.0) | flat | +0.12 ± 0.71 | -0.64 ± 0.89 |
| Hunchback | +0.72 ± 0.97 (2.0) | flat | -1.64 ± 1.06 (2.1) | flat | +0.64 ± 1.87 | -3.56 ± 2.02 |
| UrbanMech | +0.04 ± 0.04 (2.0) | flat | +0.00 ± 0.06 (2.0) | flat | +0.08 ± 0.08 | +0.00 ± 0.11 |

- **Jenner `cool`**: +3.7 ± 1.2 pooled, every open cell positive (+2.0 to +4.8) but none above its
  own cell threshold (3.5–6.3). Damage dealt per round unchanged (e.g. Woodland 6.41 → 6.59, BF2
  7.36 → 7.57; Desert / Grasslands 0.1–0.4 lower), damage taken a little lower on four of five
  boards; heat ≥ 10 rounds fall from 7–14 % to 3–4 %. Same mechanism as the stale movers, half
  the size (stale survey movers: +7.7 ± 1.5 pooled, sim `9bb8f5a`, carried over from the
  firing-headroom entry).
- **Jenner `neutral`**: −14.5 pooled, −9 to −31 per cell (Woodland −31.4: damage per round
  6.41 → 3.57). The interior optimum of the earlier entry holds: a hard cap costs far more than the
  +5 buffer loses.
- **Hunchback**: the decisions exist (`cool` 26–54 %, `neutral` 55–75 % of phases) and neither rule
  is better (pooled +0.7 / −1.6, flat); one cell-level loss (Grasslands `neutral` −5.6 ± 2.5,
  T 4.9), not counted.
- **Trebuchet**: plans differ in 3.5–8.2 % (`cool`) / 4.8–16.3 % (`neutral`) of phases; every
  Δ within ±1.2.
- **Preta, Locust, UrbanMech**: `cool` / `neutral` plans differ in ≤ 1.5 % of phases on every
  board (no firing decision on heat); every Δ within ±1.2. Locust / UrbanMech plans do differ under
  `hold_ammo` (Locust 32–75 %, UrbanMech 17–27 %): their only firing decision is ammunition.
- **Downtown** (outside the rule): every cell within its T; Jenner `cool` −3.2 ± 1.8 (T 3.7), the
  only Jenner cell with a negative sign; `neutral` −17.8.

## Conclusion

**The rule's second branch fires: heat-bound units only.** `cool` gains on the Jenner (pooled
+3.7 ± 1.2 > T_u 2.4) and on no other unit; `neutral` gains nowhere and loses on the Jenner. The
Jenner gain of the firing-headroom entry is a Jenner fact, not a general mis-tuning of Princess's
+5 buffer for the RL side: on three of the six units the heat rule never changes the plan, on the
Trebuchet it changes it in under a tenth of phases with no effect, and on the Hunchback it changes
it often with no effect.

- **Prediction scorecard.** Preta / Locust / UrbanMech: right (< 3 % differs, all within ±1.5).
  Trebuchet: right on Δ (within ±3), differs a little lower than predicted for `cool` (3.5–8.2 %
  vs 5–40 %). Hunchback: right on `cool`; `neutral` Grasslands −5.6 is outside the predicted ±3.
  Jenner: right (`cool` +2.0 to +4.8 per open board in the predicted 0 to +6; `neutral` negative).
- **What it changes.** A fixed RL-side heat rule is not worth proposing as a recipe arm for all
  units. For the Jenner it is worth about 4 wins with these movers (trained with the automatic
  plan), about half what the stale movers showed — the retrained movers have partly adapted to the
  +5 buffer, so a mover co-trained with `cool` could recover some of the rest; that is a training
  question (below). A learned firing choice on heat has room on the Jenner and the Hunchback only
  (plans differ in a quarter to nine tenths of phases), not on the Preta, Locust or UrbanMech,
  whose only firing decision is ammunition (Locust, UrbanMech) or none (Preta).
- **Measured on `632bfc5`, not on master.** Master's Princess has herding since `aca1cfc`; the
  checkpoints were trained without it, so `632bfc5` (deploy head `66b3f73`) is the sim on which
  movers and opponent match. On master the levels (and maybe the sizes) would differ; a re-read
  belongs to the planned post-herding eval pass.

## Next steps

1. **Jenner co-trained with `cool`** (proposed): does a Jenner mover trained with the RL side on
   `cool` beat the retrained Jenner by more than the frozen +3.7? Needs a config switch for the RL
   side's heat tolerance (implementation, on hold) and five 3M-step runs on the box (~30 lane-h);
   the user's call as a per-unit recipe change.
2. **Ammunition on the Locust** (proposed, eval-only): `hold_ammo` changes the Locust's plan in
   32–75 % of its phases (machine-gun ammo) and was never played on it; `fire_variants.py
   --variants princess,hold_ammo` on the five open Locust cells, 500 games, workstation ~20 min.
   The UrbanMech's version traded draws for wins and losses equally on the stale mover.
3. **The powered search row** (already on the Jenner and the Hunchback) keeps that scope: they
   are the only units with a heat decision in more than a tenth of phases.
