# Desert standoff: what makes a trained policy go and fight (scope + prepared box experiment)

Date: 2026-12-06 · Status: **scoping concluded 2026-12-06; box experiment prepared, not dispatched** (inbox
`98-desert-standoff.yaml`, after file 97 drains). Scoping design committed (`8b6ebc5`) before any quoted reading; the
box experiment's predictions and decision rule committed with its configs, before any run.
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
