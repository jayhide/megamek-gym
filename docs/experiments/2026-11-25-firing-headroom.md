# Firing headroom: what a firing policy other than the automatic plan could add

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym sim at `9bb8f5a` (clean worktree), tool `tools/analysis/fire_variants.py`; no Java

## Hypothesis

Future Goal 4 (firing control) was motivated by Preta vs Hunchback drawing ~50 %, which turned
out to be the sim's heat-sink error ([2026-11-24](2026-11-24-preta-double-heat-sinks.md)); since
`054ebdd` the RL unit fires with Java Princess's own plan ([fire-plan parity](2026-11-25-fire-plan-parity.md)).
The BACKLOG row ("Re-derive the motivation for firing control") asks how much a different firing
policy could add over that plan, measured without training.

**Question.** Under frozen movement policies, does any firing rule other than the automatic plan
win more games — a fixed scripted rule, or a per-decision choice among them made by search?

**Instrument.** `tools/analysis/fire_variants.py` replaces the RL unit's plan (only the RL
unit's) with a variant through a tool-level patch of `Game._fire_plan` and plays the same seeded
greedy games of a checkpoint (env seeds 1000 + i, as `heat_capacity_effect.py`):

| Variant | RL unit's plan |
|---|---|
| `princess` | the automatic plan (baseline) |
| `alpha` | Princess's plan without the overheat penalty: every shot worth anything fires |
| `cool` | heat tolerance capacity − heat (no +5 buffer), penalty still 5 / point |
| `neutral` | hard heat-neutral: no plan above capacity − heat |
| `hot` | tolerance capacity − heat + 10 |
| `hold_ammo` | an ammunition weapon fires only at p(hit) > 0.5 (TN ≤ 7) |
| `none` | never fires (instrument check: what firing is worth at all) |
| `search` | per RL decision, the variant of {princess, alpha, cool, neutral, hold_ammo} whose rollouts from a clone score best (wins − losses over 12 rollouts, common rollout seeds, rest of each rollout on the automatic plan); princess unless strictly better |

Twist and arm flip stay Princess's choice (her plan maximises its utility over them). `search`
is an **upper bound** of a different kind: it plans with the sim as a perfect model of the
opponent (deterministic Princess) and of the dice distribution; it never sees the live game's
dice. It is a one-step policy improvement over the automatic plan, the closest no-training proxy
for what a learned per-state firing choice among these rules could do with *this* movement policy.

The tool also records, on the baseline arm's own states, the share of RL firing phases in which
each fixed variant's plan differs from the automatic one (weapon set, twist or flip): how often a
firing decision exists at all.

**Cells** (frozen checkpoints, all trained on older sims; paired comparisons on one sim commit,
absolute levels are not scoreboard numbers):

| Cell | Checkpoint(s) | Why |
|---|---|---|
| Preta vs Hunchback, Woodland | `cnn-preta-hb-reach-dhs__950{1,2,3}` (wave A, sim `367da2a`) | the original motivating pairing, three seeds |
| Jenner mirror, Woodland | `cnn-mir-jenner-woodland-reach__9401` | heat-bound unit (15 heat of weapons on 10 sinks), arm flip |
| Hunchback mirror, Woodland | `cnn-mir-hbk-woodland-reach__9401` | AC/20 ammo (10 rounds) and heat |
| UrbanMech mirror, Woodland | `cnn-mir-urbie-woodland-ammo__9401` | one AC/10 with finite ammo, long games |

Games: 500 per checkpoint for `princess`, `alpha`, `cool`, `neutral`, `hot`, `hold_ammo`; 200 for
`none`; `search` 200 per cell (Preta: seed 9501 only, unless its plans differ in more than 5 % of
phases). Workstation, ≤ 6 processes, one torch thread each.

**Predictions (before any measured game).**

- Preta vs Hunchback: plans differ in < 3 % of RL firing phases for every variant (two PPCs, 15
  heat on a capacity of 22: the automatic plan already fires both at zero net heat); every
  variant and `search` within ± 1.5 wins of `princess`.
- Jenner: plans differ in > 50 % of phases for `alpha` / `cool` / `neutral`; `alpha` −5 to −15,
  `cool` / `neutral` 0 to +8, `search` +3 to +8.
- Hunchback: `hold_ammo` −2 to +2 (games end in ~10 rounds, before the bin empties); heat
  variants within ± 4; `search` ≤ +3.
- UrbanMech: `hold_ammo` 0 to +5 (dry bins matter in 19-round games); `search` ≤ +4.
- `none`: −30 or worse in every cell (otherwise the instrument is not measuring firing).

**Decision rule.** Per cell, Δ = paired difference in win % (same seeds) of a variant against
`princess`; SE from the per-game paired differences. Threshold T = max(3.0 points, 2 × SE of that
Δ, and for the Preta cell the spread (max − min) of the three checkpoints' `princess` win %).

- **Firing control stays next** if some fixed variant or `search` has Δ > T in at least one cell.
  The report then names the unit(s) and the mechanism (heat, ammo), and separates a fixed-rule
  gain (the automatic plan is mis-tuned for the RL side — fixable without a learned policy) from
  a `search`-only gain (a per-state choice is worth something).
- **Firing control does not stay next** (another direction moves ahead) if Δ ≤ T for every
  variant and `search` in every cell, and `search`'s Δ is below +3 in every cell.
- **Inconclusive** otherwise (e.g. `search` positive in every cell but under its T, or its SE
  above 3 points so it cannot resolve +3).
- The `none` arm must lose ≥ 30 points in every cell, or the reading is not used.

What the result would and would not show about a **learned** firing policy: the movement
policies are frozen and were trained with the automatic plan, so every variant is played by a
mover tuned to a different firer (biased against the variants), and `search` chooses only among
five scripted rules (not weapon by weapon, not twist / flip) with the rest of the game fired by
the automatic plan. A null bounds what *these* choices add to *these* movers; it does not bound a
firing policy co-trained with movement. A positive result is a lower bound on the headroom.

## Setup

- Sim: clean `git worktree` at `9bb8f5a` (the sim-rules agent's leg-rule change was in progress
  and had not landed), the tool copied in, `runs/` symlinked; the main checkout's interpreter.
- Tests: `tests/test_fire_variants.py` (variant plans against `best_firing_plan` with one input
  changed, patches restored, `princess` arm = the unpatched game, seeded repeat, `none` never
  fires, search and CLI).

## Runs

## Results

## Conclusion

## Next steps
