# Exposure readings: ammunition-bin exposure, moves-first exposure, Locust Desert bimodality

> **Bottom line** — *Exposure readings: ammo bins, moving first, Locust curves* · kind `diagnostic` · verdict `measured`
> **Q:** Do the scoreboard's dice losses have a positioning part: ammo bin exposure, moving first, or two training attractors on Locust Desert?
> **A:** Ammo bins: flat dice, presented like Princess's. Moving first: inconclusive, her melee is 15-47 % of the extra damage. Locust Desert: one shared draw plateau left gradually, not two attractors.

Date: 2026-12-04 · Status: **first readings 2026-12-04** — A: flat dice, no exposure component (post-hoc measures; the
pre-registered rule's verdicts are artefacts of cover and of an endogenous conversion rate); B: inconclusive on
positioning (the yardstick's premise fails), the moves-first cost includes Princess's closing and kicks; C: gradual, not
bimodal (one shared draw plateau, left at run-dependent times). Design committed (`bb24ff8`) before any quoted number.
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

## Run

Workstation, 2026-12-04, no JVM, no games: `tools/analysis/exposure_readings.py bins | initiative` on the 60 stored
loss-anatomy records (sim `39f3d84`, gated there), `curves` on the four runs' TensorBoard events. Outputs (gitignored):
`runs/analysis/exposure_readings_1204/` (`bins.json` / `.txt`, `init.json` / `.txt` / `init_detail.txt`,
`per_ckpt.txt`, `curves.json`). Tests: `tests/test_exposure_readings.py`.

Two quantities were added after the first pass, **post hoc** and marked so below, because the pre-registered measures
turned out to measure something else (A, "Reading"): **P0**, the bin's share of the hit table for the side presented
*without* conditioning on cover, and the explosions **standardised by the damage the bin's location had taken** before
each call (Princess's hazard per band — front armor < ½ / ≥ ½, internal structure < ½ / ≥ ½ — applied to the RL unit's
calls per band).

## Results [M]

### A. Ammunition-bin exposure (per unit × class, both seeds pooled; 2,000–6,000 games)

dP = P(RL) − P(Princess) (pre-registered, cover-conditioned); dP0 the same without cover conditioning (post hoc); CIs
by game; L − W = P(RL in losses) − P(RL in wins); explosions = the RL unit's explosions on direct bin calls / predicted
by Princess's conversion (pre-registered) and all bin-location calls / predicted by her hazard per damage band (post
hoc); side mix = front / left / right / rear % of the calls on the RL unit (on Princess's).

| class | P RL / opp | dP [CI] | dP0 [CI] (post hoc) | L − W (P) | R RL / opp | expl. / conv. pred | expl. / hazard pred (post hoc) | calls on RL / game: L / W | side mix on RL (on her) | rule verdict | post-hoc verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| locust flat | .183 / .188 | −.005 [−.006, −.005] | −.005 [−.006, −.005] | −.005 | .179 / .183 | 352 / 861 | 458 / 753 = 0.61 | 10.9 / 4.6 | 69/10/11/9 (42/6/6/46) | conversion differs | conversion differs (RL lower) |
| locust bf2 | .182 / .185 | −.003 | −.003 | −.005 | .181 / .180 | 119 / 290 | 164 / 243 = 0.67 | 10.8 / 4.4 | 66/12/11/11 (34/8/9/49) | conversion differs | conversion differs (RL lower) |
| locust desert | .189 / .185 | +.004 | +.004 | −.004 | .187 / .180 | 145 / 239 | 156 / 171 = 0.91 | 12.0 / 5.9 | 86/5/5/4 (73/10/6/10) | conversion differs | flat dice |
| jenner flat | .145 / .142 | +.003 | −.000 | −.000 | .151 / .142 | 658 / 977 | 834 / 873 = 0.96 | 11.5 / 5.6 | 64/12/10/14 (70/12/11/7) | conversion differs | flat dice |
| jenner bf2 | .145 / .142 | +.003 | +.000 | +.001 | .152 / .140 | 202 / 327 | 230 / 277 = 0.83 | 11.4 / 5.7 | 70/10/10/9 | conversion differs | flat dice |
| jenner desert | .146 / .143 | +.003 | −.000 | −.001 | .147 / .143 | 274 / 353 | 313 / 332 = 0.94 | 12.8 / 6.0 | 57/15/14/14 | conversion differs | flat dice |
| urbie flat | .137 / .141 | −.004 | −.006 | +.004 | .139 / .142 | 395 / 584 | 453 / 674 = 0.67 | 5.7 / 2.0 | 55/30/7/8 (87/6/5/3) | conversion differs | conversion differs (RL lower) |
| urbie bf2 | .139 / .140 | −.002 | −.001 | +.003 | .149 / .139 | 152 / 212 | 177 / 228 = 0.78 | 5.2 / 2.2 | 69/18/8/5 | conversion differs | conversion differs (RL lower) |
| urbie desert | .131 / .141 | **−.011** [−.012, −.010] | **−.023** [−.024, −.022] | +.003 | .134 / .138 | 175 / 232 | 176 / 198 = 0.89 | 5.5 / 3.1 | **15/75/1/9** (82/7/8/2) | **presents it less** | **presents it less** |
| preta flat | .146 / .152 | −.006 | −.008 | +.001 | .145 / .153 | 301 / 620 | 356 / 445 = 0.80 | 9.2 / 4.2 | 49/16/19/16 (45/24/7/24) | conversion differs | flat dice |
| preta bf2 | .161 / .146 | **+.015** [.014, .016] | +.005 | −.002 | .164 / .147 | 104 / 233 | 109 / 141 = 0.77 | 9.4 / 5.2 | 74/22/3/1 | **presents the bin more** | conversion differs (RL lower) |
| preta desert | .144 / .139 | +.005 | +.003 | −.000 | .144 / .137 | 163 / 247 | 170 / 192 = 0.88 | 10.2 / 7.0 | 77/10/8/4 | conversion differs | flat dice |
| hbk flat | .142 / .141 | +.001 | +.001 | +.001 | .146 / .141 | 396 / 665 | 495 / 639 = 0.77 | 8.1 / 4.1 | 80/9/10/1 (90/4/3/2) | conversion differs | conversion differs (RL lower) |
| hbk bf2 | .151 / .141 | **+.010** [.009, .011] | +.002 | −.001 | .159 / .144 | 113 / 231 | 145 / 213 = 0.68 | 7.3 / 3.5 | 81/11/6/1 | **presents the bin more** | conversion differs (RL lower) |
| hbk desert | .169 / .142 | **+.027** [.026, .028] | −.002 | +.003 | .168 / .142 | 140 / 221 | 158 / 209 = 0.76 | 6.7 / 4.7 | 91/4/4/1 | **presents the bin more** | conversion differs (RL lower) |
| treb flat | .289 / .283 | +.005 | +.006 | +.001 | .294 / .283 | 688 / 1624 | 811 / 774 = 1.05 | 21.8 / 11.3 | 67/9/23/1 (84/5/6/6) | conversion differs | flat dice |
| treb bf2 | .301 / .284 | **+.017** [.016, .018] | +.003 | −.004 | .301 / .284 | 179 / 436 | 207 / 212 = 0.98 | 23.0 / 9.2 | 70/16/12/2 | **presents the bin more** | flat dice |
| treb desert | .327 / .282 | **+.045** [.043, .046] | −.001 | −.014 | .329 / .281 | 350 / 739 | 385 / 434 = 0.89 | 23.1 / 13.6 | 88/6/4/1 | **presents the bin more** | flat dice |

Partial cover on the calls at the RL unit: Hunchback Desert 71 %, Trebuchet Desert 58 %, Urbanmech Desert 31 %, Preta
BF2 25 %, Hunchback BF2 20 %, Trebuchet BF2 18 %, ≤ 9 % elsewhere; on Princess ≤ 1 % everywhere.

**Per checkpoint** (dP / dP0 / explosions ÷ conversion prediction / ÷ hazard prediction; `per_ckpt.txt`): every pair
of training seeds agrees in sign and within 0.005 on dP0, except Locust Desert (+.001 / +.005). Examples: Urbanmech
Desert 9401 −.011 / −.024 / 0.75 / 0.86, 9402 −.011 / −.021 / 0.76 / 0.92; Trebuchet Desert 9401 +.039 / −.002 / 0.50 /
0.89, 9402 +.051 / −.001 / 0.45 / 0.89; Locust Grasslands N/S 9401 −.007 / −.007 / 0.35 / 0.60, 9402 −.008 / −.009 /
0.29 / 0.50. The conversion ratio is 0.29–0.84 in all 60 checkpoints; the hazard ratio 0.50–1.25.

Explosions that came on a call to *another* location (`boom_transfer`: a critical hit moved inward from a location
with no slot left, or damage transferred from a destroyed location) are a large part of both sides' explosions —
Locust flat: RL 392 on other locations vs 352 on the CT, Princess 2,173 on other locations — and are outside P, R
and the hazard bands on both sides alike.

### B. Moves-first exposure (rounds from first contact, both standing; per unit × class)

E = fire-plan expectation per round (damage points); A = E_in(RL first) − E_in(RL second); B = E_out(RL second) −
E_out(RL first); adj = share of rounds adjacent; phys in = Princess's realised kick / punch damage per round (the RL unit
never attacks physically: 0 in every cell); cover = share of volleys at that unit meeting partial cover.

| class | rounds 1st / 2nd | E_in 1st / 2nd (ratio) | E_out 1st / 2nd | A | B | A − B [CI] | adj 1st / 2nd | phys in 1st / 2nd | cover on RL as 1st mover / on her as 1st mover | rule verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| locust flat | 43,514 / 43,501 | 1.60 / 0.86 (1.86) | 2.40 / 3.01 | 0.74 | 0.61 | +0.13 [+0.08, +0.19] | .51 / .28 | 0.70 / 0.06 | .05 / .01 | symmetric; A same in L and W |
| locust bf2 | 17,559 / 17,555 | 1.11 / 0.91 | 1.57 / 2.79 | 0.20 | 1.22 | −1.02 [−1.07, −0.96] | .38 / .25 | 0.43 / 0.07 | .01 / .02 | the policy leaks less |
| locust desert | 22,319 / 22,825 | 1.51 / 0.63 | 2.12 / 1.47 | 0.88 | −0.65 | +1.53 [+1.45, +1.62] | .33 / .09 | 0.04 / 0.01 | .01 / .01 | positioning component |
| preta flat | 59,306 / 59,273 | 3.35 / 0.96 (3.49) | 4.64 / 6.59 | 2.38 | 1.94 | +0.44 [+0.40, +0.50] | .11 / .01 | 0.49 / 0.06 | .10 / .03 | symmetric (CI touches 0.5) |
| preta bf2 | 14,854 / 14,162 | 3.46 / 2.79 | 8.03 / 8.19 | 0.67 | 0.16 | +0.51 [+0.42, +0.61] | 0 / 0 | 0 / 0 | .33 / .00 | positioning component (at the threshold) |
| preta desert | 18,873 / 19,009 | 2.98 / 3.51 | 4.39 / 5.61 | −0.53 | 1.22 | −1.75 [−1.92, −1.57] | .45 / .14 | 0.06 / 0.01 | .04 / .00 | the policy leaks less |
| treb flat | 16,820 / 15,984 | 6.17 / 3.88 (1.59) | 13.85 / 12.07 | 2.28 | −1.77 | +4.06 [+3.85, +4.24] | .44 / .15 | 1.30 / 0.19 | .02 / .12 | positioning component |
| treb bf2 | 7,192 / 6,878 | 4.06 / 2.87 | 10.35 / 9.80 | 1.18 | −0.55 | +1.73 [+1.48, +1.98] | .17 / .03 | 0.61 / 0.05 | .28 / .01 | positioning component; A larger in losses |
| treb desert | 6,492 / 6,483 | 6.10 / 5.52 | 9.90 / 10.31 | 0.58 | 0.41 | +0.17 [−0.27, +0.68] | .07 / .05 | 0.12 / 0.02 | .64 / .00 | symmetric; A larger in losses |

Controls (other units): Jenner leaks less on every class (A − B −1.4 / −3.7 / −1.8 BF2 / Desert / flat); Urbanmech
flat / BF2 symmetric (−0.29 / −0.43), Desert positioning (+1.70); Hunchback positioning on every class (+0.91 flat,
+1.61 BF2, +7.41 Desert, with B < 0 throughout).

**Per checkpoint** (A − B, `per_ckpt.txt`): Locust flat splits by board — **Woodland +3.26 / +2.30, Grasslands N/S
−0.99 / −1.01, E/W −0.81 / −0.95** (both seeds of each cell agree; the pooled "symmetric" averages opposite signs, so
by the loss anatomy's pooling rule Locust flat is read per cell: Woodland "positioning component", both Grasslands "the
policy leaks less"); Locust BF2 −0.97 / −1.06; Locust Desert +0.70 / +2.58; Preta flat +0.45 / +0.53 (Grasslands N/S),
+0.57 / +0.64 (E/W), +0.14 / +0.36 (Woodland); Preta BF2 +0.48 / +0.54; Preta Desert −1.93 / −1.57; Trebuchet flat
+3.70 / +3.84 (Grasslands N/S), +5.67 / +5.51 (E/W), +3.43 / +2.38 (Woodland); Trebuchet BF2 +2.10 / +1.38; Trebuchet Desert +0.49 / −0.15.

Realised exchange per round, weapons + physical (`init_detail.txt`): Locust flat RL first: received 1.56 + 0.70, dealt
2.36; second: received 0.84 + 0.06, dealt 2.87. Preta flat first 3.25 + 0.49 / 4.49, second 0.89 + 0.06 / 6.48 (the
review's +0.7 vs +5.2–5.6 net [C], reproduced). Trebuchet flat first 8.27 + 1.30 / 18.40, second 5.01 + 0.19 / 15.75.
Of the extra damage received when the RL unit moves first, Princess's kicks and punches are 47 % (Locust flat), 15 %
(Preta flat) and 25 % (Trebuchet flat).

### C. Locust Desert curves (20 windows of 150k steps; training episodes, sampling policy)

Greedy endpoints (evals of record, 2 × 1,000 episodes each) [M, read here]: `sb1129` 9402 W 39.7 / D 51.8; `sb1202`
9401 W 52.3 / D 35.8; `sb1129` 9401 W 56.1 / **D 27.5**; `sb1202` 9402 W 69.6 / D 6.0. (A fifth run, `sb1125` on an
older sim, 71.9 / D 7.2 [C].)

Training draw share per window (selected windows 1, 3, 5, 8, 10, 12, 14, 16, 18, 20):

| run | 1 | 3 | 5 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| sb1129 9402 (low) | .22 | .81 | .88 | .90 | .85 | .79 | .76 | .59 | .62 | .55 |
| sb1202 9401 (low) | .23 | .81 | .87 | .90 | .82 | .71 | .59 | .52 | .47 | .45 |
| sb1129 9401 (high) | .23 | .81 | .86 | .89 | .78 | .64 | .56 | .46 | .40 | .35 |
| sb1202 9402 (high) | .23 | .72 | .85 | .78 | .72 | .67 | .51 | .35 | .29 | .18 |

All four runs enter the same draw plateau (training draws 80–90 %, game length 38–39 of 40 rounds, windows 3–9, up to
≈ 1.35M steps) and leave it at different times and rates; the learning-rate anneal ends training (approx KL 0.013 →
0.001) with the slow runs still at 45–55 % training draws. Rule on the draw share: **gradual** — the low runs never lead
both high runs by ≥ 10 points (largest margin 9.9 points, in the last window), and the spread grows steadily (2 → 37
points). Separating statistics (the low runs' range below / above the high runs' to the end): episodic return from window
9 (≈ 1.2–1.35M steps), win share and win-loss reward from 10, entropy and expected-damage reward from 11, value mean and
location-destruction reward from 13, draw share and game length from 16; loss share from 20; cover / prone reward, KL and
explained variance never. The endpoint order (greedy draws 52 > 36 > 28 > 6 %) is the order in which the runs leave the
plateau (training draws in window 20: 55 > 45 > 35 > 18 %).

## Reading

**A.** The pre-registered rule fires "presents the bin more" in the five cells where the RL unit fights from partial
cover (Hunchback BF2 / Desert, Preta BF2, Trebuchet BF2 / Desert), "presents it less" for the Urbanmech on Desert, and
"conversion differs" in the other twelve. Both outputs are mostly artefacts of the measure, not of the policy:
(i) the cover-conditioned P rises under partial cover only because cover absorbs the leg results; per incoming hit the
bin's share is the side's table share (P0), and on P0 the RL unit presents its bin like Princess within 0.008 in 17 of 18
classes; (ii) the conversion of bin calls into explosions is endogenous — the more damaged unit's bin location has less
armor left, and Princess is the more damaged unit in three quarters of the games — so the pre-registered ±20 % check
against her raw rate cannot hold for either policy. Standardised by the damage the location had taken (post hoc), the
RL unit explodes at 0.61–1.05 of Princess's hazard pooled (0.50–1.25 per checkpoint): not more than she does beyond
5 % in any class, and less (< 0.8) for the Locust on flat / BF2 boards, the Urbanmech flat / BF2, the Hunchback on every
class and the Preta on BF2 (the band variable misses transfers, which are more common on her
side, so "less" is not read further). **Losses vs wins: no presentation difference in any class** (|L − W| ≤ 0.005,
Trebuchet Desert −0.014, i.e. losses show the bin *less*). What differs between a loss and a win is volume — the RL unit
takes 1.4–2.9× as many weapon calls per game in its losses — not where they land. The one real presentation difference
is the Urbanmech on Desert: it shows its left side to 75 % of the calls (Princess 7 %), which puts its right-torso AC/10
bin on the far side (P0 −0.023, both seeds): it presents the bin *less* than Princess.

**B.** The rule gives: Locust flat symmetric pooled but per cell Woodland "positioning component" and both Grasslands
"the policy leaks less"; Locust BF2 leaks less, Desert positioning; Preta flat symmetric (+0.44), BF2 positioning at the
threshold (+0.51), Desert leaks less; Trebuchet flat and BF2 positioning, Desert symmetric. **The yardstick's premise
does not hold, so the positioning question stays open.** A ≈ B was to mean "the RL unit leaves as much open moving first
as Princess does", which assumes the two second movers use their information alike. They do not: in rounds the RL unit
moves first, Princess (moving second) closes in — adjacency 51 vs 28 % (Locust flat), 44 vs 15 % (Trebuchet flat), 11 vs
1 % (Preta flat) — and kicks; in rounds the RL unit moves second it opens the range and takes cover (Preta flat: partial
cover on shots at it 30 % moving second vs 10 % moving first). Her closing raises the RL unit's own expectation too,
which is why B < 0 in 7 of 18 classes (Trebuchet flat −1.77: the RL Trebuchet expects *more* damage in the rounds it
moves first). A − B therefore mixes the first mover's position with the second movers' styles, and the records do not
separate them. What they do show: the extra damage the RL unit takes when it moves first is weapon fire *plus her melee*,
and the melee share is large where the initiative swing is large (kicks / punches 47 % of the extra damage received by
the Locust on flat boards, 25 % Trebuchet, 15 % Preta; the RL unit never attacks physically). The first-mover cost is
the same in losses and wins for the Locust and Preta (every class) and larger in losses for the Trebuchet on BF2 and
Desert. The geometric descriptors of the first mover's own end hex point both ways: as first movers, the RL Trebuchet
(flat) stands in partial cover in 2 % of rounds vs Princess's 12 %, the RL Preta in 10 % vs her 3 %, the Locust 5 % vs 1 %.

**C.** Not two attractors: one shared draw plateau that every run enters and that the runs leave at different times,
with the 3M-step budget and the learning-rate anneal ending training part-way through the exit for three of the four.
The cell's four endpoints (greedy draws 52 / 36 / 28 / 6 %) are a continuum ordered by exit time, not two modes; the
"high" `sb1129` 9401 run is closer to the low pair than to `sb1202` 9402. The first statistics to separate the eventual
order are the episodic return and win share (from ≈ 40–45 % of training), not entropy or game length; nothing separates
the runs before ≈ 1.2M steps, and the earliest windows (0–1.35M) differ by less than the runs' own noise except a
shallower plateau in `sb1202` 9402 (training draws 72–86 % vs 81–90 % in windows 3–8).

**Two more seeds (decided before reading).** The split is late / gradual, so two more 3M-step seeds would add two more
points on the same continuum (≈ 8 lane-hours) and could not show a mode the curves do not. What the curves leave open
is whether the slow runs finish the exit with more steps: that is a budget question (one longer run, below), not a
seed-count question.

## Predictions against the result

- A (1) P within 0.010 of Princess's for every class: **wrong** for the five cover cells and Urbanmech Desert on the
  pre-registered P; on P0 (post hoc) held for 17 of 18 (Urbanmech Desert −0.023). Within 0.010 of its own wins in its
  losses: **held** everywhere (Trebuchet Desert −0.014, in the other direction). A (2) explosions within ±20 % of the
  conversion prediction: **wrong** in every class (0.29–0.84 per checkpoint; the measure was mis-specified). A (3) the
  row's R within 3 points of Princess's for every unit but the Hunchback: **held** except Trebuchet Desert (+4.8,
  cover); the Hunchback is within 3 points as well (+2.6 at most), so its exception was not needed.
- B (1) E_in(first) ≥ 1.5 × E_in(second) on flat boards: **held** (Locust 1.86, Preta 3.49, Trebuchet 1.59). B (2)
  symmetric for all three on every class: **wrong** in six of nine (and the yardstick failed its premise). B (3) A the
  same in losses and wins: **held** for the Locust and Preta; **wrong** for the Trebuchet on BF2 and Desert.
- C early discrete split by ≤ 33 %, game rounds and draws first, entropy not separating: **wrong** on every part
  (gradual; return / win share first at ≈ 40–45 % of training; draws and game length at 75 %; entropy separates at 50 %).

## Conclusion

- **A: flat dice, no exposure component** (read on the post-hoc measures; the pre-registered rule's verdicts are
  artefacts of cover and of the endogenous conversion, named above). The policies present their bins like Princess
  presents hers and no more in their losses than in their wins; the explosion half of the losses is the rate the hit
  tables give for the hits taken — the losses take more hits, not hits in a worse place. One cell presents the bin
  less (Urbanmech Desert). No movement lever on the ammunition explosions is visible in these records.
- **B: inconclusive on positioning** — the pre-registered yardstick needs the two second movers to behave alike, and
  they do not (she closes to kick, the policy opens range and takes cover). Descriptive: the initiative swing of the
  Locust, Preta and Trebuchet is the extra fire *and her melee* the RL unit takes when she moves second and closes in;
  the melee part is up to half (Locust flat). This adds to the loss anatomy's melee asymmetry; it does not say a
  different first-mover position would avoid it.
- **C: gradual, not bimodal.** A shared draw plateau, left at run-dependent times, with training ending mid-exit. Two
  more seeds would not tell more than the curves; a longer run would.

## Could not establish

- Whether a different first-mover position would have lowered A (frozen policies; and the second movers' styles cannot
  be separated from the first mover's position in these records). A per-round counterfactual — Princess's best reply
  to the RL unit's alternative first-mover hexes — would need replays with the reply oracle (eval-only), not stored records.
- Explosion hazard per armor state with transfers counted (the records keep each call's rolled location and total
  damage, not where transferred damage and moved criticals land); hence "the RL unit explodes less per bin hit" is not
  read.
- Whether the slow Locust Desert runs finish the plateau exit with more steps (only `latest.pt` is kept; no intermediate
  greedy evaluation).

## Next steps (proposed BACKLOG rows)

1. **Locust Desert at 6M steps** — does the draw-plateau exit complete with budget? One config, seeds 9401 / 9402 of
   the `sb1202` recipe at 6M steps (the learning-rate anneal stretched with it). Prediction: both seeds ≤ 15 % greedy
   draws and within 8 win points of each other. Box, 2 × ~8 lane-hours. Decides whether the cell needs a longer budget
   rather than a seed policy; replaces the "two more seeds" row.
2. **First-mover counterfactual with the reply oracle** (eval-only) — per RL-moves-first decision of a frozen Locust /
   Trebuchet flat checkpoint, Princess's reply and both expectations (plus adjacency) for the chosen hex vs the best
   hex in the agent's top-k by the same score; says whether a different first-mover hex would have avoided her
   closing / kicks. Workstation, a few hours of replays (`sim/reply.py`). Descriptive bound of a positioning lever only.
3. (For the director, not built) the ammunition reading suggests **no** observation feature for "which side holds the
   bin": presentation already matches Princess's and does not differ in losses.
