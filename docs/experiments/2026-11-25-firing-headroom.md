# Firing headroom: what a firing policy other than the automatic plan could add

> **Bottom line** — *Firing headroom without training* · kind `diagnostic` · verdict `decided`
> **Q:** Could a firing rule other than Princess's automatic plan win more under frozen movers?
> **A:** Only on the Jenner: a heat penalty from capacity minus heat wins +6.6 (repeated +6.6 to +9.4); Preta has no firing decision, Hunchback and UrbanMech nothing. Firing control stays next on the roadmap, on one unit.

Date: 2026-11-25 · Status: concluded (2026-11-25) — **firing control stays next, on one unit: the Jenner wins +6.6 (T 6.1; post hoc +6.6 / +8.2 / +9.4) with a cooler heat rule; no firing decision exists for the Preta, none beats the automatic plan for the Hunchback or UrbanMech**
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

No training. Replays 2026-11-25, workstation, 6 processes, clean worktree at `9bb8f5a` with the
tool copied in (tool as committed in `552aaf7`): 6 checkpoints × 6 fixed variants × 500 games +
`none` × 200 (19,200 games), `search` × 200 on four checkpoints. Per-game records in the session
scratchpad (not kept).

## Results

### A. How often is there a firing decision at all?

Share of the RL unit's firing phases (on the `princess` arm's own states) in which a fixed
variant's plan differs from the automatic one:

| Cell | Phases | `alpha` | `cool` | `neutral` | `hot` | `hold_ammo` |
|---|---|---|---|---|---|---|
| Preta vs Hunchback (3 ckpts) | 30,637 | 0.1–0.3 % | 0.5–0.7 % | 0.6–0.9 % | 0.1–0.3 % | 0 (no ammo weapon) |
| Jenner mirror | 3,771 | 68.9 % | 84.4 % | 91.0 % | 62.8 % | 30.3 % |
| Hunchback mirror | 2,579 | 7.8 % | 47.3 % | 76.7 % | 7.6 % | 24.2 % |
| UrbanMech mirror | 6,884 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 31.4 % |

The Preta has no firing decision: two PPCs, 15 heat on a capacity of 22, and the automatic plan
fires both whenever both can fire. The UrbanMech's only decision is its AC/10's ammunition. The
Jenner (15 heat of weapons on 10 sinks, plus jump heat) has one in nearly every phase.

### B. Fixed variants, paired against the automatic plan

Win % W / L / D; Δ = paired win difference (points) ± SE; T = threshold of the decision rule.

| Cell | `princess` | `alpha` | `cool` | `neutral` | `hot` | `hold_ammo` | `none` (200) |
|---|---|---|---|---|---|---|---|
| Preta vs Hunchback, 9501 / 9502 / 9503 | 75.0 / 76.2 / 78.6 W (mean 76.6 / 8.9 / 14.5) | −0.3 ± 0.2 | +0.2 ± 0.3 | +0.3 ± 0.3 | 0.0 ± 0.2 | 0.0 | −78.7 |
| Jenner mirror | 49.4 / 47.8 / 2.8 | **−27.8 ± 2.9** | **+6.6 ± 3.1** (T 6.1) | −8.0 ± 3.2 | −10.0 ± 2.9 | +3.8 ± 2.8 (T 5.7) | −51.0 |
| Hunchback mirror | 68.6 / 28.6 / 2.8 | −0.4 ± 0.9 | −2.2 ± 2.6 | −2.8 ± 2.9 | −0.2 ± 0.9 | −0.8 ± 2.7 | −67.0 |
| UrbanMech mirror | 50.2 / 27.8 / 22.0 | 0.0 | 0.0 | 0.0 | 0.0 | +4.0 ± 3.1 (T 6.2) | −52.5 |

Preta per checkpoint (Δ win, 9501 / 9502 / 9503): `cool` −0.6 / +0.8 / +0.4, `neutral` −0.8 /
+0.8 / +0.8; T = 3.6 (the checkpoints' `princess` spread). `none` loses 51–79 points everywhere:
the instrument measures firing.

- **Jenner, the heat axis has an interior optimum and Princess's plan is not at it.** Removing
  the overheat penalty (`alpha`, 60 % of rounds at heat ≥ 10 against 19 %) costs 28 wins; +10
  tolerance costs 10; a hard heat-neutral cap (`neutral`, 4 % at heat ≥ 10, damage per round 4.61
  → 3.66) costs 8. `cool` (the same 5-per-point penalty starting at capacity − heat instead of
  capacity − heat + 5) halves the hot rounds (19.1 → 9.7 %), keeps the damage rate (4.61 → 4.70
  per round), lowers the damage taken (3.88 → 3.74) and wins +6.6 (W − L +14.2 ± 6.0).
- **Hunchback**: the decisions exist (24–77 % of phases) and none of the rules is better than the
  automatic plan; games are decided in ~8 rounds at 12 damage per round.
- **UrbanMech**: holding the AC/10 for TN ≤ 7 converts draws into wins and losses alike (D 22.0 →
  14.2, W +4.0, L +3.8; W − L +0.2): the bin lasts, the opponent takes more risk. Not a gain on
  W − L.

### C. Search (200 games per cell; Preta: checkpoint 9501)

| Cell | `search` W / L / D | `princess`, same seeds | Δ win ± SE (T) | Decisions with > 1 distinct plan | Non-automatic picks |
|---|---|---|---|---|---|
| Preta vs Hunchback 9501 | 78.5 / 7.0 / 14.5 | 79.5 / 7.0 / 13.5 | −1.0 ± 1.0 (3.6) | 23 of 4,947 | 13 |
| Jenner mirror | 58.0 / 41.5 / 0.5 | 51.0 / 47.0 / 2.0 | +7.0 ± 5.0 (10.1) | 1,412 | 736 (cool 390, alpha 181, neutral 85, hold_ammo 80) |
| Hunchback mirror | 66.0 / 30.5 / 3.5 | 67.5 / 30.0 / 2.5 | −1.5 ± 4.6 (9.2) | 870 | 364 |
| UrbanMech mirror | 51.0 / 30.0 / 19.0 | 52.5 / 26.0 / 21.5 | −1.5 ± 4.4 (8.8) | 1,015 | 458 (hold_ammo 457) |

The search is **underpowered as configured**: with 12 rollouts per plan the estimate of a
one-round firing difference is mostly noise, it leaves the automatic plan in half the decisions
where there is a choice, and its 200-game reading has SE 4–5 points (T 9–10). It is no better than
the best fixed rule in any cell (Jenner +7.0 against `cool` +6.6) and does not change the reading.
It does not support a claim that a per-state choice among these rules adds anything beyond a fixed
rule; it does not rule it out either.

### D. Post-hoc confirmation of the Jenner `cool` gain (outside the rule, run after the reading)

The pre-registered margin was thin (+6.6 against T 6.1, one checkpoint), so the same comparison
was repeated on fresh seeds and on the Jenner's other mirror checkpoints (500 games each, same
commit):

| Checkpoint, seeds | `princess` W / L / D | `cool` W / L / D | Δ win ± SE | RL rounds at heat ≥ 10, princess → cool |
|---|---|---|---|---|
| Woodland 9401, 1000–1499 (the reading) | 49.4 / 47.8 / 2.8 | 56.0 / 40.2 / 3.8 | +6.6 ± 3.1 | 19.1 → 9.7 % |
| Woodland 9401, 1500–1999 | 52.2 / 45.2 / 2.6 | 58.8 / 36.6 / 4.6 | +6.6 ± 3.1 | 18.8 → 10.6 % |
| BattleForce 2 9401, 1000–1499 | 56.2 / 41.2 / 2.6 | 64.4 / 33.4 / 2.2 | +8.2 ± 3.0 | 16.4 → 10.4 % |
| Grasslands 9401, 1000–1499 | 51.4 / 45.8 / 2.8 | 60.8 / 34.8 / 4.4 | +9.4 ± 3.0 | 19.5 → 10.6 % |

(BattleForce 2 `hold_ammo`: 0.0 ± 2.7.) Four of four positive, +6.6 to +9.4, pooled about +7.7 ±
1.5 over 2,000 paired games. The gain is real for the Jenner and comes from heat: the same damage
dealt per round (5.09 → 5.12, 5.18 → 5.18), less taken (4.00 → 3.80, 4.01 → 3.67), half the hot
rounds.

## Conclusion

**The rule's first branch fires, for one unit and through one mechanism: firing control stays
next in the sequencing.** The Jenner gains +6.6 wins (T 6.1) from a fixed change to its heat rule,
replicated post hoc at +6.6 / +8.2 / +9.4 on fresh seeds and the Jenner's two other mirror
checkpoints. No other cell has a variant above its threshold.

- **Where a firing decision exists, and where it does not.** The Preta has none (its plan differs
  from any variant in under 1 % of phases; every variant within ±0.8; search −1.0): firing control
  cannot change its damage rate, so the remaining Preta vs Hunchback draws of the wave A retrain
  (12.8 %) are not a firing ceiling. The UrbanMech's only decision is its ammunition (holding it
  trades draws for wins and losses equally). The Hunchback has decisions in a quarter to three
  quarters of its phases and no rule beats the automatic plan. The Jenner — heat-bound, 15 heat of
  weapons on 10 sinks plus jump heat — has one in nearly every phase.
- **What the Jenner shows.** Princess's +5 heat buffer is too loose for the RL Jenner played by
  these movers: removing the penalty costs 28 wins, +10 costs 10, a hard heat-neutral cap costs 8,
  and starting the penalty at capacity − heat gains 7–9. The optimum is interior and it is a
  *heat-management* choice, not weapon selection.
- **What it does and does not say about a learned firing policy.** The gain is a fixed rule, so
  part of it is available without any learned policy (the RL side's fire control is its own choice,
  not Princess's); a learned policy would have to at least find it. The search over five rules did
  not add anything measurable beyond the best fixed rule, but it was underpowered (SE 5), so
  whether a per-state choice is worth more is open. Every arm is a lower bound for a policy
  co-trained with movement: the movers were trained with the automatic plan and fire nothing else.
- **Prediction scorecard.** Preta: right (< 3 % of phases, within ± 1.5). Jenner: right in kind
  (`alpha` −28, predicted −5 to −15: wrong in size; `cool` +6.6, predicted 0 to +8; `neutral` −8,
  predicted 0 to +8: wrong sign; `search` +7.0 in the +3 to +8 range). Hunchback: right (all within
  ± 4, `hold_ammo` −0.8). UrbanMech: `hold_ammo` +4.0 wins in range, but zero on W − L. `none`: as
  predicted.
- Absolute levels are not scoreboard numbers: the checkpoints were trained on older sims (the
  survey cells before `054ebdd`), and the comparison is paired on sim `9bb8f5a`, before the leg
  game-end rules were removed.
  The survey movers are also stale on this sim in a known way (up to −40 frozen since `367da2a`:
  [frozen-drop attribution](2026-11-25-frozen-drop-attribution.md)); the Jenner mirror's 49–56 %
  `princess` level is that staleness. A mover retrained on the current sim could sit closer to
  whichever heat rule it trained with, so the size of the Jenner gain is for a retrained mover to
  re-measure; its sign replicated on three checkpoints.

## Next steps

1. **RL-side heat tolerance as an eval-only arm on every unit** (the cheapest follow-up): `cool` on
   the Trebuchet, Locust and Preta mirror checkpoints and the other boards' Hunchback / UrbanMech
   cells, 500 paired games each. Says whether the Jenner gain is a Jenner fact or a general
   mis-tuning of Princess's buffer for the RL side. Workstation, ~1 h.
2. **A powered search arm** (48 rollouts, rescoring the pick, Jenner and Hunchback only): whether a
   per-state choice adds anything over the best fixed rule. Decides between "a heat-tolerance knob
   (one scalar per round) is enough" and "a fuller firing action space is worth it". Workstation,
   ~4–6 h.
3. **Design the firing action for the user walkthrough** — the result points at heat tolerance /
   "how hot to run this round" as the first dimension with measured value, ahead of weapon-by-
   weapon selection or twist / flip (which no arm here touched).
