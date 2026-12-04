# Exposure readings: ammunition-bin exposure, moves-first exposure, Locust Desert bimodality

Date: 2026-12-04 · Status: in progress (design committed before any quoted number)
Git: megamek-gym: this entry's design commit; reading tool `tools/analysis/exposure_readings.py` (offline, reads stored
records only). No games played, no JVM, no megamek change.

Three offline first readings of three proposed BACKLOG rows. A and B read the stored records of the
[loss anatomy](2026-12-04-loss-anatomy.md) (60 mirror checkpoints × env seeds 1–1,000, greedy, cap 40, sim `39f3d84`;
`runs/analysis/loss_anatomy_1204/rec/`, gated there against the cap-80 records with 0 mismatches). C reads the training
records (TensorBoard events, `run.json`) of the four Locust Desert runs.

**Marking.** [M] measured here; [C] carried over, with its entry.

**Scope of evidence.** Frozen-policy cuts: they describe what these 60 policies do against Princess. They do not
forecast what a co-trained policy (a different observation, reward or action) would learn.

Motivation [C] (loss anatomy): 60 % of losses come from a fight entered with the better expected exchange (D), half of
all losses end in an ammunition explosion (48.8 %), and the share of rounds moved second swings the Locust's flat loss
rate 34 / 20 / 9 % by tercile (Preta 22 / 14 / 8, Trebuchet 18 / 15 / 8). Open question: do these "dice" losses have a
positioning component the policy controls?

## A. Ammunition-bin exposure

**Bins** (sim templates, `UNIT_TEMPLATES[...].ammo`): Locust CT (machine gun, 200), Jenner RT (SRM 4), UrbanMech RT
(AC/10), Hunchback LT ×2 (AC/20), Trebuchet LT + RT (SRM 6), Preta LT (AMS, CASE). The hit tables give the bin's
location 7/36 of front / rear rolls for a CT bin and 5/36 of side rolls; a side-torso bin 7/36 from its own side, 5/36
from front / rear, 4/36 from the far side (Trebuchet, both torsos: 10/36 front / rear, 11/36 either side).

**Unit of count.** One weapon-fire `apply_damage` call = one location roll (a direct-fire hit or one cluster group).
For each call on a side, the round's volley at that side gives the hit-table side presented and partial cover. Per call:

- **P** (presented): the probability the hit tables give the bin's location(s) for that side, conditioned on the hit not
  striking cover (legs removed under partial cover). Geometry before the location dice; set by the facings at the end of
  movement (and torso twist, which is fire control's on both sides).
- **R** (realised): 1 if the call's location is a bin location.
- **conversion**: ammunition explosions per bin-location call (from the events' `ammo_boom`; a transfer into the bin's
  torso from a destroyed limb is counted apart).

Compared per unit × board class (flat / BF2 / Desert), both training seeds pooled, bootstrap 95 % CI by game (1,000
resamples): RL unit vs Princess's unit over the same games (the mirror: same unit, same rules, same fire control), and
RL in its losses vs RL in its wins. R in losses is selected on the outcome (an explosion needs bin hits), so the
losses-vs-wins comparison is read on P, not R. Reported beside: side mix of calls (front / left / right / rear), P by
range (adjacent vs ≥ 2) and cover, punches on the bin location, explosions observed vs predicted (RL's bin calls ×
Princess's conversion rate).

**What counts as each answer** (per unit × class):

- **"presents the bin more"** (an exposure component of movement): P(RL) − P(Princess) ≥ +0.010 (≈ 6–8 % relative)
  with the CI excluding 0, **or** P(RL in losses) − P(RL in wins) ≥ +0.010 with the CI excluding 0.
- **"presents it less"**: the same, sign reversed (the policy already shields the bin more than Princess does).
- **"flat dice"**: |P(RL) − P(Princess)| < 0.010 or the CI includes 0, and the RL unit's explosions within ±20 % of
  RL bin calls × Princess's conversion rate (the explosion rate is what the hit tables give for the exposure both sides
  have).
- Anything else (presentation equal, explosions off the prediction by > 20 %): **"conversion differs"** — then where
  (armor state of the bin location, transfers) is reported, not interpreted.

**Predictions.** (1) Flat dice for every unit × class: P within 0.010 of Princess's, and of the RL unit's own wins in
its losses. (2) Explosions within ±20 % of the conversion prediction everywhere with ≥ 30 explosions. (3) The BACKLOG
row's own prediction (R within 3 points of Princess's for every unit but the Hunchback) held.

## B. Moves-first exposure

**Rounds.** Every round from the game's first contact round (either fire plan's expectation > 0) to its end with both
units on the board and neither destroyed as the firing phase starts. Initiative is rolled each round whatever the
state, so the two sets of rounds (RL first / RL second) come from the same state distribution and their difference is
the within-round effect of the order for these policies.

**Per round**: E_in = Princess's fire-plan expectation on the RL unit, E_out = the RL unit's on Princess's
(`Game._fire_plan`, the plans the phase resolves; a missing plan = 0); distance, adjacency, line of sight each way,
partial cover on the volley at each unit, hit-table side each unit presents; realised weapon and physical damage each
way (`round_series`).

**Yardstick.** A = E_in(RL first) − E_in(RL second): what the RL unit leaves open by moving first (= what Princess
gains from moving second). B = E_out(RL second) − E_out(RL first): what Princess leaves open by moving first. Same unit,
same fire control, same information handicap: **if the RL unit's first-mover positions were as good as Princess's, A ≈
B.** Limit: A also contains Princess's skill at punishing a first mover and B the policy's; the two cannot be split from
these records.

**What counts as each answer** (Locust, Preta, Trebuchet; flat, BF2, Desert; the other three units reported as
controls):

- **"positioning component"**: A − B ≥ 0.5 expected damage per round, A ≥ 1.25 B, CI of A − B (by game) excluding 0.
- **"symmetric (information)"**: |A − B| < 0.5 or the CI includes 0.
- **"the policy leaks less"**: B − A ≥ 0.5, B ≥ 1.25 A, CI excluding 0.
- Losses vs wins: A in losses − A in wins ≥ 0.5 with CI excluding 0 = the first-mover exposure is larger in the games
  lost; otherwise "the same".
- Melee is not in E: the realised physical damage received per round by order is reported beside (Locust especially).

**Predictions.** (1) E_in(first) ≥ 1.5 × E_in(second) for the Locust, Preta, Trebuchet on flat boards (the BACKLOG row's
prediction). (2) Symmetric (|A − B| < 0.5) for all three on every class. (3) A the same in losses and wins.

## C. Locust Desert bimodality

**Runs** [C]: `cnn-mir-locust-desert-sb1129` 9401 (greedy 56.1) / 9402 (39.7) on sim `7830c0d`, `sb1202` 9401 (52.3,
draws 35.8 %) / 9402 (69.6, draws 6.0 %) on sim `39f3d84`; same recipe (3M steps, 38 envs × 128 steps, ent 0.05,
`draw_penalty` 0.5). Low mode = the two runs whose greedy draws exceed 30 % (`sb1129` 9402, `sb1202` 9401; the
open-board close-out's reading).

**Curves**, per window of 5 % of training (≈ 150k steps), from the events: win / draw / loss share of the training
episodes (`charts/game_outcome`, sampling policy), game rounds, entropy, value mean, explained variance, approx KL,
and the reward components (`reward/*`). Only `latest.pt` is kept per run, so no greedy evaluation along the way is
possible.

**What counts as each answer**:

- **"early discrete split"**: the training draw share of both low runs exceeds both high runs' by ≥ 10 points in every
  window from some window ≤ 33 % of training to the end (no crossing after it).
- **"late drift"**: the four runs' draw shares within 10 points of each other in every window up to 67 % of training,
  separated only after.
- **"gradual"**: neither.
- **Separating statistic**: the first window from which a statistic's low-run range and high-run range do not overlap
  for the rest of training (or ≥ 5 consecutive windows); reported per statistic with its window.

**Value of two more seeds** (decided before reading): the curves can say *when* and *in what* the modes separate, not
*how often* the low mode occurs. Two more runs give 6 runs: the low-mode frequency's 95 % interval stays wider than ±0.35
whatever they show, so for frequency they are worth little. If the split is early, a cheaper protocol answers the
frequency better: k seeds stopped at the split window (a fraction of the 4 lane-hours each). If the split is late or
gradual, more full seeds only add more endpoints.

**Prediction.** Early discrete split (by ≤ 33 % of training), separated first by game rounds and the draw share, with
entropy not separating.

## Results

(Not yet run.)
