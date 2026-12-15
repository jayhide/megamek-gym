# Desert standoff: what makes a trained policy go and fight (scope + prepared box experiment)

> **Bottom line** — *Desert standoff: what makes a policy go and fight* · kind `experiment` · verdict `mixed`
> **Q:** Why do the UrbanMech / Hunchback / Preta Desert policies stand until the cap, what could make them fight, and how is solved measured?
> **A:** Standing is optimal for a reward paying 0 for waiting. A time cost of 0.2 solves UrbanMech and Hunchback (standoff ~30 to ~2 %) but not Preta, and taxes the controls (Jenner -9.1 W-L); handed to a no-contact cost.

Date: 2026-12-06 · Status: **concluded 2026-12-08 — branch 2, "stall price works but taxes in-sight play"**: `time_cost
0.2` *solves* the UrbanMech and Hunchback Desert standoff (s 29.7 → 2.1 / 27.0 → 1.3, Δ(W − L) +1.3 / −0.3: the draws
become wins and losses about equally) and has *no effect* on the Preta's; the no-standoff controls lose W − L under it
(Jenner −9.1, Trebuchet −5.7; both seeds negative), so `time_cost` is **not** a recipe value and the no-contact cost
(approach 2) goes to the user as the design to build. Scoping design committed (`8b6ebc5`) before any quoted reading;
the box experiment's predictions and decision rule committed with its configs, before any run; close-out in
[Box experiment: results](#box-experiment-results-close-out-2026-12-08).
Git: megamek-gym: quoted games from a clean worktree at `255e9d2` (sim = last commit under `megamek_gym/`: `9c85b3c`,
games identical to the checkpoints' sim `39f3d84` by the game-hash gate of the [budget 6M](2026-12-04-budget-6m.md)
close-out, carried over), compiled pathfinder built for it (fingerprint `82d9db2d1d6c7169`), main checkout's venv
interpreter, ≤ 4 processes, one torch thread each. megamek: not used (no JVM). No training on the workstation beyond a
two-update smoke of two arm configs (deleted); no change to sim / trainer / agent / reward code, defaults, recipe or
BASELINES. New tool: `tools/analysis/standoff_score.py` (test `tests/test_standoff_score.py`).

## Question

User, 2026-12-06: "we need to figure out a real solution. Just because a scripted engagement fails doesn't mean all
approaches would fail. But we can't have the model sit in a corner and do nothing, that's not a success."

On Desert Mountain 2 the slow units' policies (UrbanMech, Hunchback; Preta partly) end ~20–35 % of greedy games as
round-cap draws with no line of sight: Princess parks in the bowl at (4,3) / (4,7) behind the ridge, Java's Princess
does the same ([parking](2026-12-04-desert-princess-parking.md)), and the policy stands north of the ridge. Scripted
go-round arms from the policy's own standoff states lose more than they win
([engage value](2026-12-04-desert-engage-value.md): Δ(W − L) −9.9 / −12.8), which bounds *scripted* engagement only.
Standing in a corner until the cap is from now on a **failure of the policy**. The question is what makes a trained
policy go and fight well from those states, and how to measure "solved" so that trading parked draws for losses or
walking into her guns does not pass.

## Scoping readings (design, committed `8b6ebc5` before any reading)

- **R1. Success measure on current checkpoints.** From `loss_anatomy.py run --arm base` records (env seeds 1–1,000,
  greedy, cap 40; the [pred follow-ups](2026-12-05-pred-reply-followups.md) protocol): per checkpoint W, L, W − L,
  and the *standoff share* s = cap draws with line of sight in ≤ 20 % of the last 10 rounds (`loss_anatomy.cap_class`
  P + E; opponent-agnostic: it reads line of sight and the round cap, not Princess's state), and the never-in-sight
  share. Existing records: the six Desert `sb1202` cells (`runs/analysis/loss_anatomy_1204/rec/`), the UrbanMech
  Desert reply-informed checkpoints (pred follow-ups scratch records). New here: Hunchback Desert `b6m` × 2 and Locust
  Desert `b6m` × 3 (6M steps).
- **R2. Standoff-state probe** (scratch script, `engage_value.Driver`'s standoff definition: enemy in one hex for 3
  decisions and no line of sight): UrbanMech and Hunchback Desert `sb1202`, both seeds, 200 greedy games each (env
  seeds 1–200). Per decision: the critic's V(s), the realised discounted return-to-go G at the checkpoint's γ 0.9, the
  destination distribution's mass on the current hex, on street-closer hexes, and on hexes with line of sight to the
  enemy's current hex (a one-move "peek"), entropy. Read on standoff decisions vs the rest.
- **R3. Training curves** (event files, no games): training draw share of the UrbanMech / Hunchback / Preta Desert
  `sb1202` runs and the Hunchback `b6m` runs in 20 windows — does the sampling policy ever leave the plateau.

Predictions (committed): (1) `b6m` Hunchback s within 5 points of `sb1202` on at least one seed; Locust `b6m` s ≤ 5 %
on all three (70 %). (2) At standoff decisions V ≈ G ≈ 0 (|mean| ≤ 0.1), mass on peek hexes < 10 % per decision, a
sampled two- or three-turn approach rare (60 %). (3) UrbanMech / Hunchback training draws plateau and stay ≥ 20 % to
the end, no Locust-style exit (65 %).

## Scoping results

Records (gitignored, workstation scratch `standoff/`): `rec/*.json.gz` (R1 `b6m` games), `probe/*.json.gz` (R2, every
decision), `probe.py` / `probe_read.py` / `drawcurve.py`. Measured here unless marked [C] (carried over).

### R1. The success measure on today's checkpoints

Env seeds 1–1,000, greedy, cap 40; % of games. s = standoff share (P + E cap draws), never = games never in sight.

| Cell, checkpoint | seed 9401: W / L / W − L / **s** / never | seed 9402: W / L / W − L / **s** / never |
|---|---|---|
| UrbanMech Desert `sb1202` [C records] | 52.0 / 12.5 / +39.5 / **31.2** / 21.8 | 52.7 / 14.3 / +38.4 / **28.2** / 19.9 |
| UrbanMech Desert oracle `og1202` [C records] | 57.6 / 17.0 / +40.6 / **22.1** / 8.1 | 60.0 / 18.8 / +41.2 / **17.2** / 3.8 |
| UrbanMech Desert pred `og1202` [C records] | 53.3 / 13.1 / +40.2 / **29.2** / 12.5 | 60.8 / 18.5 / +42.3 / **15.0** / 5.4 |
| Hunchback Desert `sb1202` [C records] | 57.1 / 13.7 / +43.4 / **27.2** / 14.6 | 55.4 / 15.3 / +40.1 / **26.7** / 23.1 |
| Hunchback Desert `b6m` (6M) | 64.3 / 19.6 / +44.7 / **13.4** / 10.3 | 55.2 / 15.8 / +39.4 / **26.6** / 21.8 |
| Preta Desert `sb1202` [C records] | 58.5 / 18.8 / +39.7 / **20.6** / 0.7 | 62.8 / 16.8 / +46.0 / **18.7** / 0.0 |
| Locust Desert `sb1202` [C records] | 51.3 / 12.9 / +38.4 / **18.9** / 5.1 | 68.9 / 25.7 / +43.2 / **2.5** / 0.0 |
| Locust Desert `b6m` (6M; 9403: 75.3 / 21.0 / +54.3 / 1.0 / 0.0) | 76.2 / 20.8 / +55.4 / **0.4** / 0.0 | 76.2 / 20.2 / +56.0 / **0.8** / 0.0 |
| Trebuchet Desert `sb1202` [C records] | 75.0 / 17.2 / +57.8 / **3.3** / 1.6 | 76.7 / 16.9 / +59.8 / **1.5** / 0.1 |
| Jenner Desert `sb1202` [C records] | 64.7 / 33.6 / +31.1 / **0.5** / 0.0 | 64.7 / 34.1 / +30.6 / **0.3** / 0.0 |

By the proposed rule (below; `standoff_score.py compare`, against `sb1202`): Locust `b6m` **solved well** (s 10.7 →
0.7, Δ(W − L) +14.4); Hunchback `b6m` **no effect** (26.9 → 20.0; one seed halves s at Δ(W − L) +1.3, the other
unchanged); UrbanMech oracle / pred **no effect** (29.7 → 19.6 / 22.1, Δ(W − L) +2.0 / +2.3). **No movement-only
checkpoint has removed the UrbanMech, Hunchback or Preta standoff.** Every exit seen so far (Hunchback `b6m` 9401,
pred 9402, both oracle seeds) lowers s by "never taking the stand" ([pred follow-ups](2026-12-05-pred-reply-followups.md)
A) and leaves W − L where it was (+0.3 to +2.3): the removed draws split about evenly into wins and losses.

### R2. At the standoff the critic is right, and the policy has explored leaving

200 greedy games per checkpoint; standoff decisions vs the rest (V = critic, G = realised return-to-go at γ 0.9; p_peek
= the destination distribution's mass on hexes with line of sight to the enemy's hex; standoff games = games with ≥ 1
standoff decision).

| Checkpoint | standoff games / decisions | V / G at standoff | \|V − G\| standoff / in sight | p_stay | p_peek | P(≥ 1 sampled peek after the first standoff) | entropy standoff / in sight | V / G in sight |
|---|---|---|---|---|---|---|---|---|
| UrbanMech 9401 | 81 / 1,567 | −0.08 / −0.13 | 0.11 / 0.82 | 0.26 | 0.047 | 0.11 | 1.63 / 0.48 | +0.88 / +0.97 |
| UrbanMech 9402 | 78 / 1,527 | −0.10 / −0.12 | 0.08 / 0.86 | 0.28 | 0.043 | 0.17 | 1.57 / 0.47 | +0.95 / +1.04 |
| Hunchback 9401 | 105 / 1,258 | +0.06 / +0.10 | 0.25 / 0.94 | 0.31 | 0.048 | 0.22 | 1.54 / 0.44 | +1.37 / +1.48 |
| Hunchback 9402 | 99 / 1,251 | +0.07 / +0.01 | 0.20 / 1.16 | 0.28 | 0.086 | 0.34 | 1.61 / 0.39 | +1.34 / +1.50 |

- **The stand is worth ≈ 0 and the critic knows it.** Mean V and G at standoff decisions are −0.13 … +0.10, and the
  critic is most accurate there (|V − G| 0.08–0.25 against 0.8–1.2 in sight). Nothing in the reward moves while the
  units are out of sight (`reward_mode: expected`: ExpectedDamage needs line of sight, Cover is paid only in sight,
  RangeAdvantage is not in the expected composition, `time_cost` 0); the draw's −0.5 arrives at round 40, discounted
  by 0.9^(40 − t): from the median first standoff (round 9–13) that is −0.03. Standoff decisions in drawn games realise
  G −0.13 … −0.17.
- **Not an exploration failure.** Under sampling the policy puts 4–9 % per decision on a peek, and 11–34 % of standoff
  games would sample at least one peek after the stand forms; across 3M steps (122k–124k training episodes per
  UrbanMech run, 188k–193k per Hunchback run; training draws 20–30 %, R3) that is thousands of sampled exits (the
  greedy policy's probabilities applied to the sampling policy's states: an estimate, not a count). Entropy at the stand is the highest of any state class (1.6
  vs 0.4–0.5 in sight): the policy is indifferent there, as a value of ≈ 0 everywhere around the stand implies. What a
  peek leads to is the scripted arms' fight ([engage value](2026-12-04-desert-engage-value.md): decided-game win share
  41–55 % from the parked states), which pays less than 0 under this reward.
- Prediction 2: V ≈ G ≈ 0 **confirmed**; peek mass < 10 % **confirmed**; "a sampled approach rare" **wrong** — leaving is
  sampled often, it is not paid.

### R3. Training curves: a plateau, no exit under way

Training draw share (sampling policy, `charts/game_outcome`), 20 windows of 5 % of training:

| Run | windows 1 / 2 / 5 / 10 / 15 / 20 |
|---|---|
| UrbanMech `sb1202` 9401 / 9402 | .43 .72 .39 .31 .31 .31 / .39 .67 .51 .32 .30 .26 |
| Hunchback `sb1202` 9401 / 9402 | .07 .19 .20 .21 .20 .20 / .10 .19 .20 .19 .21 .22 |
| Hunchback `b6m` 9401 / 9402 | .11 .18 .12 .13 .14 .12 / .12 .19 .18 .18 .20 .20 |
| Preta `sb1202` 9401 / 9402 | .21 .30 .30 .25 .22 .22 / .12 .27 .33 .26 .22 .21 |

The Hunchback and Preta draw shares are flat from 10–25 % of training to the end (at 6M too); the UrbanMech's fall to
~.30 by mid-training and stay. Unlike Locust Desert (draws 80–90 % falling to 18–55 % at 3M, still falling: [exposure
readings](2026-12-04-exposure-readings.md) C) nothing is being left when the anneal ends. Prediction 3 **confirmed**
(Hunchback at .20, the edge of "≥ 20 %").

### Why the policy stands (the reading)

1. **The objective does not say a stall is a failure.** Out of sight every reward term is 0; the draw's price is
   −0.5 at a round 25–30 decisions away, which γ 0.9 discounts to ≈ −0.03. The stand is worth ≈ 0 (R2).
2. **The alternative is worth less than 0 with today's fight.** From the parked states the go-round wins 41–55 % of the
   games it decides (scripted walk, policy fights once in sight; engage value), and its return at γ 0.9 is below the
   stand's (by 0.06 UrbanMech / 0.32 Hunchback on the parked cut). So standing is the optimum of the current objective
   given the current fight, and PPO has found it — with the exits sampled thousands of times (R2) and a calibrated
   critic. More steps find a different stand-free play only where it is about even (Hunchback `b6m` 9401, W − L
   +1.3) or clearly better (Locust, whose standoff was E-class evasion, W − L +14.4).
3. **The opponent makes it an equilibrium.** Her end-state ranker parks (Java too); against an opponent that comes round
   the stand would not draw. This part is Princess-specific; points 1–2 are not: *any* opponent that is content to wait
   — including a copy of the agent in self-play — meets the same objective that pays 0 for waiting.

So the remedies split into (a) **change the objective** so waiting costs something, (b) **change the fight** so leaving
pays, (c) **change the opponent**. Exploration-only changes (entropy, curricula, potential-based approach shaping) do
not change the optimum and, by R2, are not what is missing; they matter only as accelerators of (a) / (b).

## Candidate approaches (ranked; with what would change the ranking)

"Switch" = runnable now with existing config keys; "new" = new ML logic (reward term, curriculum, observation,
architecture): the user's design, described, not implemented.

| # | Approach | Mechanism | Evidence | Cost | Design rule / roadmap | Cheapest deciding measurement |
|---|---|---|---|---|---|---|
| 1 | **Flat per-round cost** (`time_cost`, switch) | Waiting costs t per round, a local term γ cannot hide; the policy must find the best stand-free play (never take the stand, or go round and fight) | Hunchback Downtown parking standoff, sim `367da2a`: every dose 0.2 / 0.3 / 0.5 removed it on both seeds, draws 32 → ≤ 1 %, wins 52 → 74, **W − L +33 → +54**, and the trained fight beat the scripted go-round by ~15 points ([hbk time cost](2026-11-24-hbk-time-cost.md); the frozen checkpoints did not survive later sim changes: [scoreboard pass](2026-11-25-scoreboard-pass.md)). Preta vs Hunchback in-sight dance (2026-10-20): 0.2 moved draws to losses and did not shorten games — a different (in-sight) draw. Scripted break-even here 0.11 (UrbanMech) / 0.32 (Hunchback) at γ 0.9 (engage value) — a script's fight. Never run on Desert or on the corrected sim. | none to implement; 3M run 2–4 h | Opponent-agnostic ("do not stall" holds against any opponent); also pressures in-sight play (haste); needed in self-play too (two waiting mirrors draw) | Box arm (no eval-only form can say what a *trained* fight from there is worth) |
| 2 | **No-contact cost** (new) | As 1, charged only while no line of sight / no contact for k rounds (or a potential on contact) | None trained. Motivated by 1's side effect: the Preta in-sight dance (2026-10-20). Line of sight is a rules fact; under fog of war "no contact" stays observable | reward term + tests (small) | Opponent-agnostic, narrower than 1; the clean form of the user's criterion | Becomes first if the box's no-standoff controls (Trebuchet, Jenner) lose ≥ 5 W − L under 1 |
| 3 | **Terminal price at a reaching horizon** (`draw_penalty` 1.0 + `gamma` 0.99, switches) | A draw costs a loss, and γ 0.99 lets it reach the stand (0.99^28 ≈ 0.75) | γ sweep (2026-09-04): γ 0.99 cut explained variance 0.48 → 0.35, Desert drifted into lingering (draws 1 → 11 %). Preta objective: `draw_penalty` 1.0 at γ 0.9 mildly harmful. Break-even (script) `draw_penalty` 1.73 / 2.59 at γ 0.99 | none; 3M run | Prices only the outcome (no in-sight pressure); a draw = a loss is the user's criterion read literally; but it also punishes draws that are not stalls | Box arm (contrast to 1) |
| 4 | **Budget** (`total_timesteps` 6M, switch) | More steps to find a stand-free play | Locust Desert solved at 6M (s 10.7 → 0.7, W − L +14.4); Hunchback 6M one seed of two halves s at W − L flat; curves flat at 6M (R3) | 2.1× per cell | Neutral; a recipe-wide budget is the user's (budget 6M entry) | Box arm (UrbanMech / Preta at 6M; Hunchback exists) |
| 5 | **A better fight at the corner** (melee step, firing control: roadmap 1–2; sprint `allow_sprint`: switch, roadmap 3) | If the exchange after the go-round is won, leaving pays without any objective change | Engage value: the go-round is lost in the exchange (`hybrid` beats `latch`; decided-game share 41–55 %). Learned melee ceiling: per-state melee choice ≈ the automatic rule (−1.1 ± 0.5), the automatic attack +3.5 pooled ([2026-12-02-learned-melee-ceiling.md](2026-12-02-learned-melee-ceiling.md)). Sprint: 2× walk MP shortens the walk round the ridge (UrbanMech 2 → 4) but no fire that turn; validated by unit tests only (`docs/sim-status.md`) | roadmap work in progress | Opponent-agnostic; on the roadmap anyway | BACKLOG row "Desert standoff re-read with firing control / melee" (`engage_value.py` `hybrid` on the first melee / fire checkpoints, ~25 min); sprint: same tool with `allow_sprint` in an eval config — not now (fidelity unvalidated vs Java) |
| 6 | **Opponent that does not wait** (self-play, roadmap 4; perturbed Princess `opponent_move_epsilon` in training, switch) | Removes the equilibrium | Parking is Princess's ranker (Java too). Self-play alone does not remove *waiting*: two copies with an objective that pays 0 for waiting can learn mutual stand-pat (point 3 above). A perturbed Princess sometimes leaves the bowl in training, but at eval she parks and the stand still draws; the switch is documented as a probe, never a training default | roadmap / none | Self-play is the design rule's preferred direction; it needs 1–3 in its objective | Not now: predicted no change in s at eval (perturbed) / not built (self-play) |
| 7 | **Exploration-only** (`ent_coef`, switch; start-state curriculum from standoff states, potential-based approach shaping: new) | More / earlier experience of leaving | R2: leaving is sampled thousands of times per run, the critic is calibrated at the stand; potential-based shaping leaves the optimum unchanged by construction, and the optimum under today's objective is the stand | small–medium | Neutral | Not as a standalone arm (predicted no change); a curriculum is worth designing only as an accelerator if 1 / 3 "trade" at 3M and improve at 6M |
| 8 | **Observation** (reply blocks) | Knowing her reply makes stand-free play easier to find | Oracle both seeds / pred one seed: s 17–22 / 15 vs 28–31, W − L +2: "no effect" by the rule; the oracle is opponent-specific, the predictor per pairing | — | Oracle excluded by the design rule | — (round two, inbox 97, adds Preta / Hunchback Desert readings for free) |
| 9 | **Measurement only** (label the draws, cap 80) | Not a remedy | Cap 80 decides 2–8 % of these draws ([cap-80](2026-12-04-scoreboard-cap80.md)) | — | — | The success measure below makes the stall visible on every cell |

**Ranking and what would change it.** 1 first: the only existing lever with a trained precedent of removing a parking
standoff *and raising W − L* (Downtown), cheap, opponent-agnostic. 3 and 4 are run beside it as contrasts because they
answer "does the objective need a per-round term, or only a reaching draw price / more steps?". The ranking moves:

- If the no-standoff controls (Trebuchet, Jenner Desert) lose ≥ 5 W − L under `time_cost 0.2` → **2 above 1** (price
  stalls, not time).
- If 1 and 3 remove the stand but **trade** (Δ(W − L) ≤ −5) at 3M and 6M → **5 first**: the movement-only fight from the
  stand is losing even when learned; keep a stall price in the objective, and re-measure on the melee / fire
  checkpoints.
- If 1 at 6M solves where 1 at 3M is partial → 1 + 4 together; the Desert cells need the budget too.
- If 3 solves with non-inferior W − L → 3 on a par with 1 (it prices only the outcome) despite the γ-sweep history.

## Success measure ("solved") and today's scores

Per cell (unit × board), greedy, 1,000 games per checkpoint on env seeds 1–1,000 (`loss_anatomy.py run --arm base`,
cap 40), two seeds, against the cell's current baseline on the same env seeds (`standoff_score.py compare`):

- **s ≤ 5 % on every seed** — the standoff share (cap draws with line of sight in ≤ 20 % of the last 10 rounds;
  opponent-agnostic), and
- **Δ(W − L) ≥ −2.5** (two-seed means; ≈ 1 SD of a two-seed difference, from the `sb1202` seed spreads) — the removed
  draws may not be paid in net losses: walking into her guns or trading parked draws for losses fails here;
- **solved well**: also Δ(W − L) ≥ +5 (the agent fights well from there: the engagement adds net wins);
- **trades**: mean s ≤ 10 % and Δ(W − L) ≤ −5; **partial**: mean s ≤ half the baseline's; else **no effect**.

Win % is reported beside it (the scoreboard's number) but does not decide: a draw → half-win-half-loss conversion raises
W and leaves W − L, and is "solved", not "solved well". On the no-standoff cells the same measure is a guard: Δ(W − L)
≥ −2.5 with s unchanged.

Today (R1): UrbanMech s 28–31, Hunchback 27, Preta 19–21, Locust `sb1202` 3–19 — none solved; Locust `b6m` solved
well; Hunchback `b6m`, UrbanMech oracle / pred no effect. Trebuchet (1.5–3.3) and Jenner (0.3–0.5) already meet the s
bar.

## Prepared box experiment: stall price, terminal price and budget on the Desert cells

### Hypothesis

The Desert standoff is the optimum of an objective that pays 0 for waiting. A per-round `time_cost` makes waiting
cost and PPO finds stand-free play that is at least as good in W − L (as on Downtown), with no cost on Desert cells that
do not stall; a terminal draw price that reaches the stand (`draw_penalty` 1.0 at γ 0.99) does less; more steps alone
do not remove the UrbanMech / Preta stand.

### Arms (all Desert Mountain 2 mirrors, `sb1202` recipe + one delta, seeds 9401 / 9402)

| Arm | Delta | Cells | Role |
|---|---|---|---|
| `tc02` | `time_cost 0.2` | UrbanMech, Hunchback, Preta | **decisive** |
| `tc02` | `time_cost 0.2` | Trebuchet, Jenner | control: no standoff (s ≤ 3 %): does the cost hurt where nothing stalls |
| `tc02` | `time_cost 0.2` | Locust | E-class standoff that 6M removed: does the cost do it at 3M |
| `tc01` | `time_cost 0.1` | UrbanMech, Hunchback, Preta | dose (lowest that solves) |
| `tc02x6m` | `time_cost 0.2`, `total_timesteps 6000000` | UrbanMech, Hunchback, Preta | cost × budget |
| `b6m` | `total_timesteps 6000000` (= the budget-6M arm) | UrbanMech, Preta | budget alone (Hunchback `b6m` exists) |
| `dl99` | `draw_penalty 1.0`, `gamma 0.99` | UrbanMech, Hunchback, Preta | terminal price at a reaching horizon |

Baselines (not rerun): `sb1202` 3M runs of each cell; `cnn-mir-hbk-desert-b6m__940*` for Hunchback at 6M; for UrbanMech
/ Preta at 6M the `b6m` arm here. `shaping_anneal_start` stays 1.0 (the cost is never annealed); every other key is the
`sb1202` config's. Configs `configs/desert_standoff_1206/<unit>_desert_<arm>[_s9402].yaml` (34), queue
`configs/queue_desert_standoff_1206.yaml`.

### Readings at close-out

Chained evals: 2 × 1,000 greedy (eval seeds 1, 2, own config) — W / L / D per run. Then on the workstation (synced
`latest.pt`, clean worktree at the deployed commit, compiled pathfinder): `loss_anatomy.py run --arm base --num-games
1000 --seed-base 1` per run (~2–3 min each at 3 processes: 34 runs ≈ 30 min) and `standoff_score.py compare` per arm ×
cell against its baseline. Also read: game length, training draw curves (`drawcurve`-style windows), and for the
standoff cells the class of the removed games (never took the stand vs took it and left; engage value's standoff
subset with `engage_value.py --skip-unstalled` on one checkpoint per arm if the class is unclear).

### Decision rule (committed before any run)

Per arm × cell, the per-cell rule of the success measure (above) against that cell's baseline (3M arms vs `sb1202`,
6M arms vs the 6M `tc0` run of the cell). Then:

1. **Stall price works** — `tc02` *solved* (or *solved well*) on ≥ 2 of UrbanMech / Hunchback / Preta, and on both
   controls Δ(W − L) ≥ −5: take `time_cost` (the lowest dose that solves, `tc01` or `tc02`) to the user as the recipe
   candidate for the stall price, with a scoreboard-wide check (every cell, as a new BASELINES column) before any
   default changes.
2. **Stall price works but taxes in-sight play** — as 1, but a control has Δ(W − L) < −5: bring the no-contact cost
   (approach 2) to the user as the design to build; `time_cost` not a recipe value.
3. **Trades** — `tc02` *trades* on ≥ 2 of the three, and `tc02x6m` does not *solve* them: the learned movement-only
   fight from the stand loses; the remedy is the fight (melee step, firing control) or the opponent (self-play), with a
   stall price kept in the objective design. Report the W − L price per removed standoff point.
4. **Budget-bound** — `tc02` *partial* and `tc02x6m` *solved* on ≥ 2 of the three: recommend the stall price with a
   6M budget for these cells (a recipe decision for the user, with the cost).
5. Otherwise **mixed**: reported per cell, no recommendation beyond the per-cell verdicts.

Read beside the branch, no branch of their own: `dl99` per cell (if it *solves* where `tc02` does, it is on a par —
it prices only the outcome; if *no effect*, the terminal form does not reach the stand); `b6m` per cell (does budget
alone remove the UrbanMech / Preta stand); Locust `tc02` (solved at 3M?).

### Predictions (committed before any run)

- `tc02` s ≤ 5 % on both seeds: UrbanMech 75 %, Hunchback 70 %, Preta 55 % (its draws are half E-class evasion).
- `tc02` verdicts: UrbanMech *solved* or better 45 % / *trades* 30 %; Hunchback *solved* 40 % / *trades* 35 %; Preta
  *solved* 35 %. Overall branch: 1 — 35 %, 2 — 15 %, 3 — 25 %, 4 — 10 %, mixed 15 %.
- Games shorter under `tc02` (mean rounds −30 % or more on the standoff cells), as on Downtown (21 → 7).
- Controls (Trebuchet, Jenner) under `tc02`: |Δ(W − L)| < 5 (65 %).
- Locust `tc02` at 3M: s ≤ 5 % on both seeds and Δ(W − L) ≥ +5 vs `sb1202` (55 %).
- `tc01`: s ≤ 10 % on UrbanMech (60 %); Hunchback *partial* (50 %).
- `dl99`: *no effect* or *partial* on all three (60 %); explained variance below `sb1202`'s (80 %).
- `b6m` UrbanMech / Preta: *no effect* on both (60 %).
- `tc02x6m` mean W − L ≥ `tc02`'s + 2.5 per cell (55 %).

### Cost

Measured box run times (8 busy lanes; `sb1202` / `b6m` records, start = run-directory stamp, end = `ended_at`): 3M
UrbanMech 2.23 h, Hunchback 3.18, Preta 3.66, Trebuchet 3.43, Jenner 4.41, Locust 4.07; 6M Hunchback 5.91 (b6m mean),
UrbanMech / Preta 2.12 × 3M (the budget entry's measured 6M / 3M ratio) = 4.7 / 7.8. **34 runs, ~140 training lane-h +
68 evals ~5 lane-h ≈ 145 lane-h; ~19.4 h wall** on 8 lanes (scheduler simulation, longest first; ~22–23 h with a 15 %
margin — `time_cost` shortens games, so per-step cost may move). Close-out readings on the workstation ~1 h.

### Validation at preparation (workstation, no JVM)

Every config loads without a warning (`MegaMekConfig.load`); each differs from its `sb1202` source only in the arm's keys
and `exp_name` (diffed). `train_queue.py configs/queue_desert_standoff_1206.yaml --parallel 8 --dry-run` → 102 commands
(34 training + 68 evals). A two-env, 1,024-step smoke of `hbk_desert_tc02` and `hbk_desert_dl99` through
`train_queue.py --detach` from the clean worktree: both `completed`, compiled pathfinder, `reward/TimeCostReward` logged
for `tc02` only, config keys as intended; run and queue dirs deleted.

### Dispatch (for the director, after file 97 drains)

1. `poetry run python box_status.py --brief` — `97-…` in `done/`, lanes idle, no FLAGS.
2. **Sim identity**: if master's `megamek_gym/` has changed since `9c85b3c` (the melee step is being edited in the main
   checkout), run `game_hash.py check tests/data/game_hashes.json --jobs 4` from a clean worktree at the commit to
   deploy; IDENTICAL is required (the baselines are sim `39f3d84`). Not IDENTICAL → do not dispatch; the baselines
   would need re-running in the same queue.
3. `git push box master` (configs + queue file); container restart only if `_pathfind.c` / `movement.py` / `board.py`
   changed since the deployed build.
4. `scp configs/queue_desert_standoff_1206.yaml box:megamek-gym/runs/queue_inbox/.98-desert-standoff.yaml`, then
   `ssh box 'cd megamek-gym/runs/queue_inbox && mv .98-desert-standoff.yaml 98-desert-standoff.yaml'`.
5. `box_watch.py --until-event` to the first 8 `lane: … train started` lines (`ds-preta-tc02x6m`, …); spot-check one
   `run.json` (deploy commit, `dirty: false`, `pathfind` compiled, `time_cost` 0.2).
6. Close-out per "Readings at close-out" and the decision rule.

## Box experiment: results (close-out 2026-12-08)

### Runs

Box queue `runs/queue__20261207_171857` (inbox `98-desert-standoff.yaml`), deploy **`3a162de`** (every run.json:
`dirty: false`, compiled pathfinder fingerprint `f57cc0dd3a1bc2bc`), 2026-12-07 17:18 → 2026-12-08 12:40 UTC (~19.4 h
wall, as estimated): **34 training runs + 68 chained evals, all SUCCESS / completed**, no crash. Run names
`cnn-mir-<unit>-desert-<arm>-ds1206__<seed>__…` (`b6m` arm: `cnn-mir-{urbie,preta}-desert-b6m__…__20261207_*`).

Close-out readings on the workstation, 2026-12-08, from a clean worktree of branch `closeout-desert-standoff` at
`cdd8675` (later fast-forwarded to `8e669c7`, docs only). The sim differs from the deployed `3a162de` only in
Princess's sprint (`allow_sprint`, off in every config here) and opt-in observation switches; `game_hash.py check
tests/data/game_hashes.json --jobs 8` on this tree: **IDENTICAL** (296 games, compiled). Compiled pathfinder built into
a scratch dir (fingerprint `f57cc0dd3a1bc2bc` = the box's), `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`, main checkout's venv
interpreter, 8 processes, one torch thread each. No JVM.

- 37 × `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1` (the 34 runs, Hunchback `b6m` × 2 re-run as the
  6M baseline, one reproduction): all exit 0, ~16 min wall. Records `runs/analysis/desert_standoff_1208/rec/`
  (gitignored; plain JSON despite the `.json.gz` name: the tool writes by suffix and the job wrote to `….tmp`).
- **Gate (tree = the baselines' games): passed.** The reproduction of `cnn-mir-urbie-desert-sb1202` 9401 equals the
  stored `runs/analysis/loss_anatomy_1204/rec/` record on every field that record holds, all 1,000 games; the two
  Hunchback `b6m` records reproduce the scope's R1 row exactly (64.3 / 19.6 / +44.7 / 13.4 and 55.2 / 15.8 / +39.4 /
  26.6). So the `sb1202` rows below are carried records [C] whose games this tree plays identically.
- 10 × `pocket_opening.py --arms policy go:2,4 stay:0,5 --seeds 1-2000 --workers 8` on the UrbanMech checkpoints of this
  file (26–45 s each), records `runs/analysis/desert_standoff_1208/pocket/`. **Gate: the 501 `stay:0,5` games are
  identical** (outcome, rounds, round series) on all ten checkpoints and to the stored
  [open-position](2026-12-07-urbie-open-position.md) record: 289 / 195 / 17, W − L +18.8.
- Scripts and tables: `runs/analysis/desert_standoff_1208/` (`job.sh`, `jobs.txt`, `verdicts.json`, `curves/`, `pocket/`, `scripts/`: the scorer `score.py`, `pooled.py`, `curve1.py`).

Every number below is measured here unless marked [C] (carried: read from stored records) or [E] (read from the box's
eval records, eval seeds 1 and 2, 1,000 greedy games each).

### Per run (env seeds 1–1,000, greedy, cap 40; % of games)

s = standoff share (P + E cap draws), never = never in sight; rounds = mean game length.

| Cell | Arm | Seed | W | L | D | W − L | **s** (P / E) | never | rounds |
|---|---|---|---|---|---|---|---|---|---|
| UrbanMech | `sb1202` [C] | 9401 | 52.0 | 12.5 | 35.5 | +39.5 | **31.2** (27.0 / 4.2) | 21.8 | 21.3 |
| | | 9402 | 52.7 | 14.3 | 33.0 | +38.4 | **28.2** (24.5 / 3.7) | 19.9 | 20.6 |
| | `tc02` | 9401 | 66.0 | 26.0 | 8.0 | +40.0 | **2.1** (1.5 / 0.6) | 0.0 | 12.9 |
| | | 9402 | 66.6 | 26.2 | 7.2 | +40.4 | **2.0** (1.5 / 0.5) | 0.0 | 12.9 |
| | `tc01` | 9401 | 64.6 | 23.8 | 11.6 | +40.8 | **5.4** (4.2 / 1.2) | 0.0 | 14.3 |
| | | 9402 | 64.4 | 25.7 | 9.9 | +38.7 | **3.8** (2.8 / 1.0) | 0.0 | 13.9 |
| | `b6m` | 9401 | 65.5 | 21.9 | 12.6 | +43.6 | **7.6** (5.0 / 2.6) | 0.0 | 14.9 |
| | | 9402 | 65.2 | 21.7 | 13.1 | +43.5 | **8.6** (6.5 / 2.1) | 0.0 | 15.0 |
| | `tc02x6m` | 9401 | 66.7 | 23.4 | 9.9 | +43.3 | **4.7** (3.5 / 1.2) | 0.0 | 12.6 |
| | | 9402 | 66.5 | 23.9 | 9.6 | +42.6 | **3.8** (2.2 / 1.6) | 0.0 | 13.0 |
| | `dl99` | 9401 | 58.5 | 20.0 | 21.5 | +38.5 | **16.4** (15.8 / 0.6) | 10.2 | 18.5 |
| | | 9402 | 63.8 | 25.9 | 10.3 | +37.9 | **5.9** (4.6 / 1.3) | 0.0 | 15.3 |
| Hunchback | `sb1202` [C] | 9401 | 57.1 | 13.7 | 29.2 | +43.4 | **27.2** (17.2 / 10.0) | 14.6 | 18.9 |
| | | 9402 | 55.4 | 15.3 | 29.3 | +40.1 | **26.7** (16.2 / 10.5) | 23.1 | 17.7 |
| | `tc02` | 9401 | 70.7 | 24.8 | 4.5 | +45.9 | **1.3** (1.2 / 0.1) | 0.0 | 8.4 |
| | | 9402 | 66.8 | 29.8 | 3.4 | +37.0 | **1.2** (1.2 / 0.0) | 0.0 | 8.3 |
| | `tc01` | 9401 | 67.7 | 27.0 | 5.3 | +40.7 | **1.5** (1.5 / 0.0) | 0.1 | 9.2 |
| | | 9402 | 68.4 | 25.7 | 5.9 | +42.7 | **2.2** (1.8 / 0.4) | 0.1 | 9.1 |
| | `b6m` (6M baseline) | 9401 | 64.3 | 19.6 | 16.1 | +44.7 | **13.4** (4.6 / 8.8) | 10.3 | 14.1 |
| | | 9402 | 55.2 | 15.8 | 29.0 | +39.4 | **26.6** (22.3 / 4.3) | 21.8 | 18.2 |
| | `tc02x6m` | 9401 | 70.7 | 25.3 | 4.0 | +45.4 | **1.3** (1.3 / 0.0) | 0.0 | 8.6 |
| | | 9402 | 70.7 | 26.0 | 3.3 | +44.7 | **0.6** (0.6 / 0.0) | 0.0 | 8.6 |
| | `dl99` | 9401 | 64.3 | 24.8 | 10.9 | +39.5 | **8.9** (8.6 / 0.3) | 0.0 | 13.6 |
| | | 9402 | 69.5 | 22.2 | 8.3 | +47.3 | **6.0** (5.1 / 0.9) | 0.0 | 12.1 |
| Preta | `sb1202` [C] | 9401 | 58.5 | 18.8 | 22.7 | +39.7 | **20.6** (11.1 / 9.5) | 0.7 | 20.7 |
| | | 9402 | 62.8 | 16.8 | 20.4 | +46.0 | **18.7** (9.5 / 9.2) | 0.0 | 20.0 |
| | `tc02` | 9401 | 59.9 | 17.0 | 23.1 | +42.9 | **21.0** (13.1 / 7.9) | 0.0 | 19.7 |
| | | 9402 | 66.8 | 18.6 | 14.6 | +48.2 | **13.1** (3.8 / 9.3) | 0.0 | 16.5 |
| | `tc01` | 9401 | 64.8 | 18.6 | 16.6 | +46.2 | **15.3** (12.9 / 2.4) | 0.0 | 17.6 |
| | | 9402 | 60.1 | 18.0 | 21.9 | +42.1 | **20.5** (5.7 / 14.8) | 0.0 | 19.5 |
| | `b6m` | 9401 | 74.0 | 11.1 | 14.9 | +62.9 | **8.6** (7.0 / 1.6) | 0.0 | 20.2 |
| | | 9402 | 73.9 | 14.1 | 12.0 | +59.8 | **8.2** (6.3 / 1.9) | 0.0 | 19.0 |
| | `tc02x6m` | 9401 | 62.4 | 17.6 | 20.0 | +44.8 | **18.9** (6.7 / 12.2) | 0.0 | 18.1 |
| | | 9402 | 62.3 | 17.4 | 20.3 | +44.9 | **18.9** (3.1 / 15.8) | 0.0 | 18.1 |
| | `dl99` | 9401 | 63.8 | 15.9 | 20.3 | +47.9 | **18.0** (16.5 / 1.5) | 0.0 | 21.0 |
| | | 9402 | 64.2 | 14.8 | 21.0 | +49.4 | **19.0** (18.4 / 0.6) | 0.0 | 22.6 |
| Trebuchet (control) | `sb1202` [C] | 9401 | 75.0 | 17.2 | 7.8 | +57.8 | 3.3 | 1.6 | 9.3 |
| | | 9402 | 76.7 | 16.9 | 6.4 | +59.8 | 1.5 | 0.1 | 8.7 |
| | `tc02` | 9401 | 72.4 | 20.2 | 7.4 | +52.2 | 2.1 | 0.0 | 7.7 |
| | | 9402 | 73.5 | 19.4 | 7.1 | +54.1 | 1.9 | 0.0 | 7.4 |
| Jenner (control) | `sb1202` [C] | 9401 | 64.7 | 33.6 | 1.7 | +31.1 | 0.5 | 0.0 | 13.3 |
| | | 9402 | 64.7 | 34.1 | 1.2 | +30.6 | 0.3 | 0.0 | 12.7 |
| | `tc02` | 9401 | 59.1 | 38.7 | 2.2 | +20.4 | 0.4 | 0.0 | 10.4 |
| | | 9402 | 60.5 | 37.3 | 2.2 | +23.2 | 0.3 | 0.0 | 10.5 |
| Locust | `sb1202` [C] | 9401 | 51.3 | 12.9 | 35.8 | +38.4 | **18.9** (3.1 / 15.8) | 5.1 | 30.5 |
| | | 9402 | 68.9 | 25.7 | 5.4 | +43.2 | **2.5** (1.0 / 1.5) | 0.0 | 21.3 |
| | `tc02` | 9401 | 67.7 | 30.9 | 1.4 | +36.8 | **0.0** | 0.0 | 13.3 |
| | | 9402 | 64.6 | 33.2 | 2.2 | +31.4 | **0.1** | 0.0 | 12.4 |

### The per-cell rule (`standoff_score.py` `verdict`, two-seed means)

3M arms against `sb1202`, `tc02x6m` against the cell's 6M `tc0` run (`b6m`). Δ(W − L) per arm seed against the
baseline mean in brackets; [E] the same difference on the box's eval records (2 × 1,000 games per run, other seeds) and
pooled over all 3,000 games per run.

| Cell | Arm | s base → arm (seeds) | ΔW | **Δ(W − L)** [per seed] | [E] Δ(W − L) / pooled | **Verdict** |
|---|---|---|---|---|---|---|
| UrbanMech | `tc02` | 29.7 → 2.1 (2.1, 2.0) | +14.0 | **+1.3** [+1.0, +1.4] | +2.5 / +2.1 | **solved** |
| | `tc01` | 29.7 → 4.6 (5.4, 3.8) | +12.2 | +0.8 [+1.8, −0.2] | +5.3 / +3.8 | **partial** (9401: 54 standoff games against the 50 line) |
| | `b6m` | 29.7 → 8.1 (7.6, 8.6) | +13.0 | +4.6 [+4.6, +4.5] | +7.9 / +6.8 | partial |
| | `tc02x6m` vs `b6m` | 8.1 → 4.3 (4.7, 3.8) | +1.3 | −0.6 [−0.2, −0.9] | −6.3 / −4.4 | **solved** (vs `sb1202`: +4.0, solved) |
| | `dl99` | 29.7 → 11.2 (16.4, 5.9) | +8.8 | −0.8 [−0.5, −1.1] | −1.0 / −0.9 | partial (seeds split) |
| Hunchback | `tc02` | 27.0 → 1.3 (1.3, 1.2) | +12.5 | **−0.3** [+4.1, −4.8] | −1.1 / −0.8 | **solved** |
| | `tc01` | 27.0 → 1.9 (1.5, 2.2) | +11.8 | −0.0 [−1.0, +1.0] | +1.5 / +1.0 | **solved** |
| | `tc02x6m` vs `b6m` | 20.0 → 1.0 (1.3, 0.6) | +11.0 | +3.0 [+3.4, +2.7] | −0.9 / +0.4 | **solved** |
| | `dl99` | 27.0 → 7.5 (8.9, 6.0) | +10.7 | +1.7 [−2.2, +5.5] | +1.8 / +1.8 | partial |
| Preta | `tc02` | 19.7 → 17.1 (21.0, 13.1) | +2.7 | +2.7 [+0.0, +5.4] | −0.5 / +0.6 | **no effect** |
| | `tc01` | 19.7 → 17.9 (15.3, 20.5) | +1.8 | +1.3 [+3.4, −0.8] | −1.8 / −0.8 | no effect |
| | `b6m` | 19.7 → 8.4 (8.6, 8.2) | +13.3 | **+18.5** [+20.0, +16.9] | +14.4 / +15.8 | partial |
| | `tc02x6m` vs `b6m` | 8.4 → 18.9 (18.9, 18.9) | −11.6 | **−16.5** [−16.5, −16.4] | −14.8 / −15.4 | no effect (s *rises*) |
| | `dl99` | 19.7 → 18.5 (18.0, 19.0) | +3.4 | +5.8 [+5.0, +6.5] | −2.1 / +0.5 | no effect |
| Trebuchet (control) | `tc02` | 2.4 → 2.0 | −2.9 | **−5.7** [−6.6, −4.7] | −4.0 / −4.6 | guard **failed** (< −2.5; < −5 for the branch) |
| Jenner (control) | `tc02` | 0.4 → 0.4 | −4.9 | **−9.1** [−10.5, −7.7] | −3.3 / −5.2 | guard **failed** (< −5) |
| Locust | `tc02` | 10.7 → 0.1 (0.0, 0.1) | +6.1 | **−6.7** [−4.0, −9.4] | −10.3 / −9.1 | **trades** |

### Decision rule: which branch fired

- `tc02` is *solved* on **2 of 3** standoff cells (UrbanMech, Hunchback; Preta no effect): branch 1's first condition holds.
- Controls under `tc02`: Jenner Δ(W − L) **−9.1**, Trebuchet **−5.7**: both below −5 → **branch 2, "stall price works but
  taxes in-sight play"**: bring the no-contact cost (approach 2) to the user as the design to build; `time_cost` is not
  a recipe value.
- **How firm the branch is.** On the rule's own measurement (env seeds 1–1,000) both controls are below −5, Jenner on
  both seeds. On the box's eval records alone (other seeds) the drops are smaller, −3.3 (Jenner) / −4.0 (Trebuchet),
  neither below −5; pooled over all 3,000 games per run Jenner −5.2, Trebuchet −4.6. The Jenner `sb1202` eval records
  spread 19.3 – 35.4 W − L across four records of two checkpoints, so the size is noisy; the sign is not: **all 8
  per-seed control readings (2 controls × 2 seeds × {rule games, eval records}) are negative** (−0.8 to −10.5). The
  committed rule reads the env-seed games, and by them branch 2 fires; read on the pooled games it fires on Jenner alone
  by 0.2. What is firm: a flat `time_cost 0.2` costs the cells that never stalled ~4–9 W − L.
- Read beside the branch: **`dl99`** *partial* on UrbanMech (seeds split 16.4 / 5.9) and Hunchback, *no effect* on
  Preta — not on a par with `tc02`; the terminal price reaches the stand only partly. **`b6m`** (budget alone)
  *partial* on UrbanMech (+4.6) and Preta, with the largest W − L gain of the file on the Preta (**+18.5**; W − L
  +61.4, beside the Preta pred's +66.2 [C, [desert-standoff-pred](2026-12-07-desert-standoff-pred.md)]). **Locust
  `tc02`** removes its E-class stand at 3M but *trades* (Δ(W − L) −6.7), where 6M alone was *solved well* (+14.4, R1).
- Not fired: branch 3 (`tc02` trades on none of the three) and branch 4 (`tc02` already solves the two it solves at 3M).

### Readings beside the rule

- **Where the removed draws went.** On UrbanMech and Hunchback the stall price turns ~25–27 points of draws into wins
  and losses in about equal parts (ΔW +14.0 / +12.5, ΔL +12.7 / +12.8): the stand is gone and the fight from there is
  about even — "solved", not "solved well". Never-in-sight goes 19–21 % → 0 %, and games shorten 21.0 → 12.9 rounds
  (UrbanMech, −38 %) and 18.3 → 8.4 (Hunchback, −54 %): the removed stands are mostly *never taken* (the units meet
  early), not stands taken and left. Compared with the predicted-reply block on the same cells [C]: Hunchback pred
  removes the stand to s 5.2 with W − L +53.8 against `tc02`'s +41.5 — opponent information converts the stand into
  net wins, a stall price into an even fight.
- **The Preta's stand does not respond to a per-round cost.** s stays 13–21 % under `tc02` / `tc01` / `tc02x6m`, half
  of it E-class (out of sight after an exchange, P / E split above); at 6M the stall price *undoes* the budget's gain
  (`tc02x6m` vs `b6m`: s 8.4 → 18.9, Δ(W − L) −16.5, every reading). Unlike the UrbanMech / Hunchback stand this one is
  not "never met" (never-in-sight ≈ 0 in every Preta run).
- **The in-sight tax.** The controls' games shorten under `tc02` (Trebuchet 9.0 → 7.6 rounds, Jenner 13.0 → 10.5) with
  more losses (ΔL +2.8 / +4.2) and fewer wins (−2.9 / −4.9): the haste the Preta vs Hunchback 2026-10-20 run showed.
- **Dose and budget.** `tc01` solves Hunchback and misses UrbanMech by 4 games on one seed; `tc02x6m` solves both at
  6M against the 6M baseline and is the only arm above +2.5 W − L over `tc02` on both (UrbanMech +2.8, Hunchback +3.6;
  Preta −0.7). Budget alone (`b6m`) is the best UrbanMech arm by W − L (+43.6) but leaves s at 8.1.

### UrbanMech pocket seeds (`pocket_opening.py`, 501 north-west pocket seeds of env seeds 1–2,000)

`policy` = the checkpoint's own greedy games on the pocket seeds; stay − policy / go − policy paired by seed (± 1 SE over
the 501 seeds). The `stay:0,5` games are policy-free (identical on every checkpoint): 289 / 195 / 17, W − L **+18.8**.

| Checkpoint | Seed | policy W / L / D | policy W − L | stay:0,5 − policy | go:2,4 − policy | in the open r3 / 6 / 10 (%) | stand % |
|---|---|---|---|---|---|---|---|
| reach `sb1202` [C] | 9401 / 9402 | 1 / 1 / 499, 12 / 9 / 480 | +0.0 / +0.6 | +18.8 / +18.2 | — | 0 / 0 / 0 | 99.6 / 94.8 |
| pred / oracle `og1202` [C] | 9401 / 9402 | — | +4.0 / +9.6, +7.4 / +15.4 | — | — | — | — |
| `tc02` | 9401 | 281 / 191 / 29 | **+18.0** | +0.8 ± 6.1 | −1.6 ± 3.7 | 0 / 0 / 2 | 1.0 |
| | 9402 | 295 / 180 / 26 | **+23.0** | −4.2 ± 5.7 | −6.0 ± 4.2 | 0 / 0 / 5 | 0.6 |
| `tc01` | 9401 | 293 / 173 / 35 | +24.0 | −5.2 ± 6.1 | −9.0 ± 4.0 | 0 / 0 / 1 | 2.2 |
| | 9402 | 280 / 189 / 32 | +18.2 | +0.6 ± 6.1 | +0.4 ± 4.9 | 0 / 0 / 3 | 1.6 |
| `tc02x6m` | 9401 | 310 / 164 / 27 | **+29.1** | −10.4 ± 5.7 | −8.4 ± 4.2 | 0 / 4 / 13 | 1.4 |
| | 9402 | 299 / 179 / 23 | **+24.0** | −5.2 ± 6.1 | −17.6 ± 5.5 | 0 / 1 / 3 | 1.0 |
| `b6m` | 9401 | 300 / 149 / 52 | **+30.1** | −11.4 ± 5.7 | −15.8 ± 5.3 | 0 / 0 / 1 | 5.4 |
| | 9402 | 295 / 149 / 57 | **+29.1** | −10.4 ± 5.8 | −3.8 ± 4.4 | 0 / 0 / 1 | 6.6 |
| `dl99` | 9401 | 134 / 84 / 283 | +10.0 | +8.8 ± 5.0 | −6.0 ± 4.5 | 0 / 0 / 0 | 55.1 |
| | 9402 | 260 / 170 / 71 | +18.0 | +0.8 ± 5.7 | −6.6 ± 5.1 | 0 / 1 / 2 | 8.8 |

- **Every stall-priced and 6M UrbanMech reaches the static stand's +18.8 on the pocket seeds, the 6M ones beat it.**
  `tc02` / `tc01` sit at +18 to +24 (stay − policy −5.2 … +0.8, within ~1 SE of 0 on every checkpoint); `tc02x6m` and
  `b6m` at +24 to +30 (stay − policy −5.2 to −11.4; the two `b6m` checkpoints and `tc02x6m` 9401 ~2 SE). Against the
  reach `sb1202` policies (+0.0 / +0.6) that is +18 to +30 per 100 pocket games, and above the reply-informed
  UrbanMech policies' +4 to +15 [C]. `dl99` 9401 still stands (55 % stand share, 283 draws of 501).
- **They do not get it by going into the open.** In the open (rows y ≥ 4) at rounds 3 / 6 / 10: 0–13 % on every
  checkpoint; pocket + mouth at rounds 6 / 10: 87–100 %. The stall-priced policies win their pocket games from the
  pocket and its mouth (the unit meets Princess there before she parks), not from the open hex the static stand uses.
  Forcing them to (2,4) (`go:2,4`) costs −2 to −18 on every checkpoint but one.
- The `return` columns of the tool's output are under each checkpoint's own reward (the `tc` arms include the time cost),
  so they are not comparable across arms and are not used here.

### Training curves

Training draw share of the sampling policy (`charts/game_outcome` = 0) in 20 windows of 5 % of training (windows
1 / 2 / 5 / 10 / 15 / 20) and the mean explained variance of the last five windows; event files of the box runs
(`runs/analysis/desert_standoff_1208/curves/`).

| Cell | Arm 9401 / 9402 | draw windows 1 / 2 / 5 / 10 / 15 / 20 | EV (last 25 %) |
|---|---|---|---|
| UrbanMech | `sb1202` | .46 .69 .36 .33 .30 .31 / .41 .66 .48 .34 .29 .26 | .53 / .54 |
| | `tc02` | .12 .11 .09 .09 .08 .08 / .11 .11 .08 .08 .08 .07 | .46 / .46 |
| | `tc01` | .27 .28 .15 .11 .11 .12 / .31 .37 .16 .14 .12 .12 | .48 / .47 |
| | `b6m` (6M) | .60 .45 .29 .22 .18 .15 / .50 .36 .23 .17 .16 .16 | .49 / .47 |
| | `tc02x6m` | .12 .10 .09 .09 .09 .09 / .10 .11 .07 .09 .09 .09 | .47 / .48 |
| | `dl99` | .15 .33 .30 .25 .21 .18 / .27 .52 .28 .26 .21 .16 | .45 / .41 |
| Hunchback | `sb1202` | .05 .17 .20 .21 .20 .20 / .10 .19 .19 .19 .21 .22 | .51 / .49 |
| | `tc02` | .04 .05 .06 .04 .04 .04 / .03 .04 .05 .04 .04 .04 | .39 / .40 |
| | `tc01` | .05 .08 .07 .05 .05 .04 / .05 .08 .06 .04 .04 .04 | .40 / .40 |
| | `b6m` (6M) | .11 .18 .12 .13 .14 .12 / .12 .19 .18 .18 .20 .20 | .48 / .53 |
| | `tc02x6m` | .04 .05 .04 .04 .04 .04 / .04 .05 .04 .04 .04 .04 | .40 / .40 |
| | `dl99` | .04 .05 .07 .07 .07 .06 / .04 .07 .08 .07 .07 .07 | .36 / .36 |
| Preta | `sb1202` | .20 .30 .29 .24 .22 .22 / .11 .24 .34 .26 .22 .21 | .54 / .54 |
| | `tc02` | .10 .11 .22 .23 .21 .23 / .08 .13 .18 .18 .18 .17 | .62 / .61 |
| | `tc01` | .14 .19 .23 .19 .19 .18 / .22 .26 .22 .23 .22 .23 | .57 / .59 |
| | `b6m` (6M) | .30 .23 .24 .23 .19 .17 / .33 .34 .24 .19 .15 .15 | .58 / .59 |
| | `tc02x6m` | .11 .20 .23 .22 .22 .21 / .09 .17 .23 .21 .19 .20 | .63 / .62 |
| | `dl99` | .11 .18 .32 .33 .35 .32 / .10 .15 .36 .36 .32 .31 | .48 / .48 |
| Trebuchet | `sb1202` → `tc02` | .05–.09 flat → .05–.07 flat (both seeds) | .35 / .33 → .40 / .40 |
| Jenner | `sb1202` → `tc02` | .02–.04 → .02 flat | .46 / .46 → .44 / .45 |
| Locust | `sb1202` | .12 .55 .85 .83 .51 .45 / .13 .55 .85 .68 .36 .18 | .45 / .44 |
| | `tc02` | .11 .40 .13 .03 .02 .02 / .14 .41 .07 .02 .03 .02 | .48 / .47 |

- Under `tc02` the UrbanMech / Hunchback stand never forms in training: draws are at their final level from the first
  5 % (UrbanMech .11 against `sb1202`'s .41–.69 early peak; Hunchback .03–.05). The Locust's evasion plateau (.85 at
  25 % of training) is gone by 25 % under `tc02`. Under `dl99` the training draw share still falls at the end on the
  UrbanMech (.18 / .16, falling) but sits at .31–.35 on the Preta (above `sb1202`'s .21).
- The Preta's training draws stay at .17–.23 under every `tc` arm, and at 6M the cost holds them at .20–.21 while
  budget alone falls to .15–.17: the same picture as the greedy s.
- Explained variance under `dl99` is below `sb1202`'s on all three cells (.36 vs .50 Hunchback, .43 vs .54 UrbanMech,
  .48 vs .54 Preta), as the γ sweep of 2026-09-04 showed.

### Predictions scored

- `tc02` s ≤ 5 % on both seeds: UrbanMech (75 %) **right**, Hunchback (70 %) **right**, Preta (55 %) **wrong** (21.0 /
  13.1).
- `tc02` verdicts: UrbanMech *solved* (45 % for solved or better) **right**; Hunchback *solved* (40 %) **right**; Preta
  *solved* (35 %) **wrong** (no effect). Overall branch: **2** fired, given 15 % (1 was given 35 %).
- Games shorter by ≥ 30 % on the standoff cells: UrbanMech −38 % and Hunchback −54 % **right**, Preta −11 % **wrong**.
- Controls |Δ(W − L)| < 5 (65 %): **wrong** (Trebuchet −5.7, Jenner −9.1).
- Locust `tc02` s ≤ 5 % on both seeds and Δ(W − L) ≥ +5 (55 %): s **right**, W − L **wrong** (−6.7: trades).
- `tc01` s ≤ 10 % on UrbanMech (60 %) **right** (4.6); Hunchback *partial* (50 %) **wrong** (solved).
- `dl99` *no effect* or *partial* on all three (60 %) **right**; explained variance below `sb1202`'s (80 %) **right** (all three cells).
- `b6m` UrbanMech / Preta *no effect* on both (60 %): **wrong** (both partial; Preta Δ(W − L) +18.5).
- `tc02x6m` mean W − L ≥ `tc02`'s + 2.5 per cell (55 %): UrbanMech (+2.8) and Hunchback (+3.6) **right**, Preta (−0.7)
  **wrong**.

### Conclusion

**Branch 2 of the committed rule: a flat per-round cost removes the parked-Princess standoff, and it taxes in-sight
play.** `time_cost 0.2` *solves* the UrbanMech (s 29.7 → 2.1, every seed ≤ 2.1; Δ(W − L) +1.3) and Hunchback (27.0 →
1.3; −0.3) Desert standoff at 3M — the first reward setting that meets the s ≤ 5 % bar on both seeds of a P-class cell —
and has *no effect* on the Preta's (19.7 → 17.1; its stand is half E-class, in-sight-then-lost, and at 6M the cost
undoes the budget's +18.5). On the two Desert cells that never stalled it costs W − L: Jenner −9.1, Trebuchet −5.7 on
the rule's games (−5.2 / −4.6 pooled with the eval records; every per-seed reading negative). The removed draws become
an even fight (ΔW ≈ ΔL ≈ +13), not net wins: "solved", not "solved well". The terminal price (`dl99`) does less
(partial / partial / no effect); budget alone leaves the stand partly (UrbanMech s 8.1) but is the best W − L arm on
the UrbanMech and by far on the Preta (+18.5).

On the UrbanMech pocket seeds the stall-priced and 6M policies reach the static stand's +18.8 (`tc02` / `tc01` +18 to
+24) or beat it (`tc02x6m` / `b6m` +24 to +30), +18 to +30 above the reach policies, without going into the open: they
meet Princess from the pocket and its mouth.

**What this means for the recipe** (measured here, not carried): `time_cost` is not proposed as a recipe value. The
user-facing proposal the branch calls for is the **no-contact cost** (approach 2): a stall price charged only while the
units have no line of sight / contact, which by construction leaves the controls' in-sight play untaxed. Carried over,
not measured: that a no-contact cost keeps `tc02`'s UrbanMech / Hunchback result (their removed stands are the
never-met kind, which a no-contact cost prices); that it would not help the Preta either (its stand follows contact).

### Next steps

1. **No-contact cost** (approach 2, the branch's design; BACKLOG row "No-contact cost", now un-contingent): the user's
   reward design, built as a config key, then a box file with the UrbanMech / Hunchback standoff cells and the Jenner /
   Trebuchet controls (2 seeds, 3M), read by this entry's rule. Decides whether a stall price can be had without the
   in-sight tax.
2. **Preta Desert: what kind of standoff a stall price does not reach** (proposed row): from the stored `tc02` /
   `tc02x6m` / `b6m` Preta records (`standoff_paths.py` / `cap_draw_split.py`-style reading, no games): who breaks
   contact, at what range, and why the cost at 6M raises s. Workstation, < 1 h.
3. **Budget on the Desert cells** (proposed row, carried into the budget decision): 6M alone gives Preta Desert +18.5 W
   − L and UrbanMech +4.6 — a reading for the user's open recipe-wide budget decision ([budget 6M](2026-12-04-budget-6m.md)),
   not a new arm.

## Open design questions for the user (with recommendations)

1. **Is "solved" s ≤ 5 % with W − L non-inferior** — or would you accept a W − L price for no stalling? Recommendation:
   both conditions as proposed; if no movement-only arm meets them (branch 3), accept the trade only after the melee /
   fire step has had its chance at the corner.
2. **Which form should a stall price take in the objective** — flat per-round cost (`time_cost`: also pressures
   in-sight play), a no-contact cost (new: only while out of sight), or a terminal draw price with a long horizon?
   Recommendation: decide on the box result; on design grounds prefer the no-contact form if the flat cost taxes the
   controls.
3. **Scope of a stall price**: recipe-wide (a new BASELINES column, every cell's objective changes) or the Desert cells
   only? Recommendation: recipe-wide or not at all (a per-board objective does not generalize), checked on every cell
   before adoption.
4. **Self-play's objective**: should the self-play plan carry a stall price from the start (two copies paid 0 for
   waiting can learn mutual stand-pat)? Recommendation: yes; the box result says which form.
5. **Dispatch timing**: file 98 after 97 drains (~30 h from now), independent of the melee step? Recommendation: yes,
   provided the deployed sim is game-hash IDENTICAL to `39f3d84`.
