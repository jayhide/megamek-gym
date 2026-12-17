# No-contact cost: design options (open design, draft 2026-12-08)

**Status: open design, the user's decision.** Built 2026-12-09 as an opt-in, default-off ablation switch on the leans below (`no_contact_cost`, `no_contact_def: los | los_range`, `no_contact_anneal`; A1 / A2, B1, C1; B2 not built), first arms prepared: [no-contact cost](experiments/2026-12-09-no-contact-cost.md). B2 (`no_contact_grace` with the `contact_counter_channel` input) and a fade of the cost on its own schedule (`no_contact_fade_start` / `_end`) built 2026-12-17 for the [D-030 screen](experiments/2026-12-17-hiding-screen.md); a split discount for the outcome term is a separate note ([split discount](split-discount-design.md)). Origin: branch 2 of the Desert standoff box file 98
([scope + close-out](experiments/2026-12-06-desert-standoff-scope.md)). `time_cost 0.2` *solves* the UrbanMech and
Hunchback Desert standoff (s 29.7 → 2.1 / 27.0 → 1.3, Δ(W − L) +1.3 / −0.3), has *no effect* on the Preta, and costs the
no-standoff controls W − L (Jenner −9.1, Trebuchet −5.7). The goal is a stall price that keeps the first result without
the second. The Preta's stand is a disarmed retreat the RL unit walks into
([Preta Desert stand](experiments/2026-12-08-preta-desert-stand.md)). Tags: [M] measured in a cited file, [I] inferred
here.

## 1. Definitional choices

**A. What counts as contact** (per round, at the reward's view of the round: the state at the end of the round played,
`MegaMekSimEnv._reward_view`).

| Option | Consequence |
|---|---|
| A1 line of sight either way, through the observation's own LOS function (`has_los_current`: the standing table, or `firing.unit_los` under `obs_los_rule`) | Already in every sim observation and in the base vector (`has_los`), so the cost is a function of observed state. Same predicate as `cover_requires_los` and the s measure. Blind spot shared with s: standing in sight **beyond weapon range** is "contact" (both are fooled by a long-range stand) |
| A2 A1 within the longest usable weapon range of either side | Closes that blind spot. Range is a rules fact; "usable" follows destroyed / breached weapons and empty bins (the disarmed Preta keeps its Light PPC, so it stays charged) |
| A3 a shot was possible (some weapon of either side `can_fire` at TN ≤ 12 in the round's `firing_report`) | Most literal "contact"; sensitive to heat / fire-control holds. Under agent firing control (roadmap 2) the RL side's half depends on the agent's own choice |
| A4 a shot was taken (either side fired) | Depends on the opponent's choice (allowed by the design rule: "what happened in play"), but a unit can be charged for an opponent who holds fire; also rewards firing for its own sake once fire is the agent's |

**B. When the charge starts.** B1 every no-contact round (Markov in today's observation). B2 after k consecutive
no-contact rounds; B3 only after first contact. B2 / B3 depend on history the observation does not carry (the round
fraction is there, a contact counter is not): the reward is non-Markov for the critic unless a feature is added.
B3 does not price the UrbanMech / Hunchback stand, which is mostly *never met* (never-in-sight 20–23 % [M], scope R1);
B2 with k ≥ 3 leaves the early-meeting pressure that removed it under `tc02` (the removed stands were "never taken": games
21 → 13 / 18 → 8 rounds [M]).

**C. Form.**
- **C1 per-round cost** −c on each no-contact round. Changes the optimal policy (intended): it is not of the form
  γΦ(s') − Φ(s). Local, so γ 0.9 does not hide it (the reason `time_cost` worked and `draw_penalty` did not).
- **C2 potential-based shaping** on a contact / distance potential, F = γΦ(s') − Φ(s) with Φ(terminal) = 0
  (`PotentialShapingReward`; the round fraction is in the state, so cap truncation as terminal is consistent).
  **Preserves the optimal policy** (Ng et al. 1999: every policy's return shifts by −Φ(s₀)). Scope R2 found the stand
  *is* the optimum (critic calibrated, exits sampled thousands of times), so C2 cannot remove it; accelerator only.
- **C3 terminal draw-conditioned term** (e.g. −c × no-contact rounds, paid at a drawn end). Changes the optimum but
  lands at round 40 and is discounted by γ^(40−t) like `draw_penalty`: `dl99` (draw 1.0 at γ 0.99) was only *partial*
  / *partial* / *no effect* [M]; at γ 0.9 the scripted break-even `draw_penalty` is 7.4 / 55 [M]. Weak by construction.

**D. Interactions.** `time_cost` 0 in every arm (the cost replaces it). `draw_penalty` stays 0.5 (changing it confounds).
`cover_requires_los` / ExpectedDamage pay only in sight, so the cost is the out-of-sight mirror of existing shaping.
**Annealing:** `CompositeReward` multiplies every non-WinLoss term by `shaping_scale`, so a C1 term would decay under
`shaping_anneal_start` < 1 and the stand would return at the end of training; keep 1.0 or exempt the term.
**Round cap:** a stand to the cap now costs ≈ c·(1 − 0.9ⁿ)/0.1 ≈ 9.4c from 28 rounds out [I], instead of ≈ 0.

**E. A unit that is right to hide.** C1 charges hiding to cool, to wait out a jam, or with a lost gun. The Preta reading
predicts the cost reaches its stand (the RL move breaks contact in 92–97 % [M]) but prices a Light-PPC Preta into a fight
against an armed one (expected-damage term −0.02 … −0.09 per in-sight round [M]): expect a trade, not net wins. An
exemption ("no usable weapon", "heat above x") is a hand rule the agent cannot learn past; the honest lever is the dose.

**F. Beyond 1v1.** 1 vs N: contact = with any live enemy (`has_los_current_per_enemy` exists). Self-play: both sides pay
(two waiting copies are the case the scope's point 3 names); the game is then not zero-sum in reward, which PPO with
per-side returns does not need. Fog of war: A1 / A2 are observable (you see what you have LOS to). A reward may use state
the policy cannot see (PPO only needs it for the return), at the price of critic noise; B2 / B3 are the forms that need a
feature, not fog itself.

## 2. Config keys and the smallest informative arm set

Cheap as keys: `no_contact_cost: c` (0 = off, adds no component, so digests and old runs are unchanged as with
`time_cost 0`), `no_contact_def: los | los_range` (A1 / A2), `no_contact_grace: k` (B2, only with a feature). A3 / A4 /
C3 are cheap to code but not worth arms (above).

Arms (Desert Mountain 2 mirrors, `sb1202` recipe + one delta, seeds 9401 / 9402, 3M, read by the scope's per-cell rule
with `tools/analysis/standoff_score.py`):

| Arm | Cells | Runs | Reads |
|---|---|---|---|
| `nc02` (A1, B1, C1, c 0.2) | UrbanMech, Hunchback (decisive), Preta (trade-predicted) | 6 | s ≤ 5 %, Δ(W − L) vs `sb1202` and vs `tc02` |
| `nc02` | Jenner, Trebuchet (controls) | 4 | Δ(W − L) ≥ −2.5 vs `sb1202`; less than `tc02`'s −9.1 / −5.7 |
| optional `nc01` | UrbanMech, Hunchback | 4 | dose |

~34 lane-h for the 10 core runs (file 98's measured 3M times [M]), ~5–8 h wall on 8 lanes [I]. A2 becomes an arm only if
the pre-reading below shows in-sight-beyond-range rounds matter.

**Pre-reading, no training (< 1 h):** on the stored `loss_anatomy.py` records of `sb1202` and `tc02` (five cells), the
rounds per game each definition would charge, by cell and outcome — above all on the controls: if their games have few
no-contact rounds the tax should go; if `tc02`'s control tax came from out-of-sight approach rounds it would stay.

**Pre-reading result (2026-12-08, [entry](experiments/2026-12-08-no-contact-prereading.md), stored records [M]):** definitions A1t / A1r / A2 / A3 / A4 differ by ≤ 0.7 charged rounds per game on every cell (A2 = A1r on the Preta). The controls' baseline games carry 2.1 (Jenner) / 4.2 (Trebuchet) no-contact rounds per game under A1r + B1 (*partial* / *not spared* by the entry's rule), and the `tc02` tax came from **out of sight after contact**: half as many short disengagements (re-contacts 1.19 → 0.56 / 0.77 → 0.45 per game, spells 1.2–1.6 rounds, each re-contact +3 / +8 HP of expected exchange), not from worse in-sight exchange. A B1 cost charges exactly those rounds, at the same marginal price as `time_cost` [I], so the tax may stay. B2 with k = 3 charges the control baselines 0.25 / 1.8 rounds (−88 / −57 %) and the UrbanMech / Hunchback baselines 11.4 / 10.9 of 14.2 / 14.0 (78–80 %): the start rule that separates them, at the price of a contact-counter feature. Never charging the kill step saves ~1 round per decided game (half the Jenner's charge).

**Comparability.** `sb1202` and `tc02` were trained without the terminal-step reward fix (branch `terminal-obs-reward`:
+0.27 mean, |Δ| 0.54 on the killing step [M]). Options: (a) build on master without the fix and compare with the stored
baselines directly (cheapest, clean); (b) merge the fix and add a fresh baseline arm (+10 runs); (c) fix plus old
baselines (confounded: the controls' tolerance is −2.5 and the fix's sign is unknown). Lean (a); the adopted form meets
the fix in the next scoreboard retrain anyway.

## 3. Size the charge needs (records)

- Downtown Hunchback parking: scripted break-even `time_cost` 0.09–0.14 (six starts), 0.19 (whole cell) at γ 0.9;
  `draw_penalty` 16–39 [M, [engage value](experiments/2026-11-24-engage-value.md)]; intended-behaviour window 0.22–0.32,
  trained: every dose 0.2 / 0.3 / 0.5 removed the stand [M, [hbk time cost](experiments/2026-11-24-hbk-time-cost.md)].
- Desert parked states: break-even `time_cost` 0.112 (UrbanMech) / 0.319 (Hunchback) at γ 0.9; `draw_penalty` 7.4 / 55
  [M, [desert engage value](experiments/2026-12-04-desert-engage-value.md)].
- File 98 doses: UrbanMech `tc02` solved, `tc01` partial by 4 games on one seed; Hunchback `tc01` and `tc02` solved
  [M]. The trained fight beats the script: 0.1 solves the Hunchback below its 0.32 scripted break-even.
- [I] A C1 cost at c charges a stand exactly as `time_cost` c does (all its rounds are no-contact) and charges an
  engaging line only for its pre-contact rounds, so the stand-vs-engage gap per unit c is at least `time_cost`'s: a dose
  that solves under `time_cost` should solve here (0.2 surely, 0.1 likely on the Hunchback). Not measured.

## 4. Questions for the user

1. **Contact definition?** Lean A1 (LOS either way, the observation's own LOS). Observable, Markov, plumbed, the s
   measure's predicate. A2 would add the range check and an `in sight beyond range` guard reading.
2. **When does it start?** Lean B1 (every no-contact round). The UrbanMech / Hunchback stand is never-met; B2 / B3 need
   an observation feature (OBS_SIZE change) and miss it.
3. **Form?** Lean C1, never annealed. C2 cannot move an optimum, C3 does not reach it at γ 0.9; an answer for C2 / C3
   turns the experiment into an accelerator / horizon study.
4. **Dose?** Lean 0.2 on all five cells (+ 0.1 on the two decisive cells if lanes allow). It is the dose that solved
   both under `time_cost`; one dose keeps 10 runs.
5. **Kill step?** Lean: a step that ends the game by destruction is never charged. The terminal observation reads no
   line of sight (master: hard-coded False; with the fix: a destroyed enemy is not seen), so a naive cost charges every
   kill.
6. **Exemptions for a unit right to hide?** Lean none. A hand rule is opponent-specific in spirit; the Preta is read as
   a predicted trade.
7. **Baseline comparability?** Lean (a): master without the fix, against stored `sb1202` / `tc02`. (b) adds 10 runs.
8. **Self-play / 1 vs N?** Lean both sides pay, contact with any enemy. Changes nothing in this experiment; fixes the
   form `docs/self-play-plan.md` inherits.

## 5. Where it plugs in (for the implementer)

- `megamek_gym/reward.py`: a new `RewardFunction` beside `TimeCostReward`, added to `tail` in
  `build_composite_reward`; reads `has_los_current` (A1), `firing_report` (A3 / A4; `ExpectedDamageReward` already
  parses both sides' weapon lists), unit weapons for A2. `CompositeReward._is_terminal` decides what `shaping_scale`
  anneals: exempting the term needs a change there.
- `megamek_gym/config.py`: keys, validation, legacy default off; sim only (the Java observation has no
  `has_los_current`, as for `cover_requires_los`).
- `megamek_gym/sim/env.py` `_reward_view` (round-end merge) and `megamek_gym/sim/game.py`
  `_build_terminal_observation` (the kill-step trap above; the fix branch adds a `round_end` there).
- B2 / B3: episode state in the reward (reset per episode, as `PotentialShapingReward`) plus a feature in
  `megamek_gym/observation.py`: the expensive option (new OBS_SIZE, checkpoints incompatible).
- Component name lands in `reward_components` / TensorBoard automatically. The game-hash digests fold the reward, so a
  default-off key leaves them unchanged.
