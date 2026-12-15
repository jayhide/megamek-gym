# Melee baseline arms on the scoreboard checkpoints: today, the rule, no melee

> **Bottom line** — *Melee baseline arms: today, the rule, no melee* · kind `diagnostic` · verdict `measured`
> **Q:** What do fixed melee arms (RL never attacks, RL uses Princess's rule, nobody attacks) give per cell: the reference lines for a learned melee step?
> **A:** Princess's melee is worth +6 to +21 W-L to her on flat / BattleForce 2 boards; giving the RL unit her rule gains +4.8 to +13.2 on the light units' melee-loss cells, 30-78 % of her value; nothing on Desert or Preta.

Date: 2026-12-04 · Status: **concluded 2026-12-04** — the rule reaches the melee-class losses of the Locust, UrbanMech and Jenner on flat boards (and of the Hunchback control), recovering 30–64 % of what her melee is worth (Locust 30, UrbanMech 51, Jenner 64 %); Preta and every Desert cell untouched; the UrbanMech disarmed standoffs are untouched by the rule; the reward's missing RL melee term is 0.08–0.49 units per episode on flat / BattleForce 2 classes, the size of the charged one.
Git: megamek-gym `9ebcbce` (design: tool extension + tests + entry, committed before any game); games played in a clean
worktree at `9ebcbce`, compiled pathfinder built for it (fingerprint `82d9db2d1d6c7169`). No JVM, no megamek change, no training.

Background: the next roadmap item is a learned kick / punch decision step for the RL agent (open design,
[docs/melee-step-design.md](../melee-step-design.md)). User rulings (BACKLOG, 2026-12-03): the fixed rule (the RL unit
declaring Princess's own physical choice, `rl_physical: princess`) is a **baseline / comparison arm only**, and frozen-policy
probes bound a bolt-on change, not what a co-trained policy learns. The earlier arm numbers
([scope](2026-12-01-fire-and-melee-scope.md), [ceiling](2026-12-02-learned-melee-ceiling.md)) were measured on the
previous retrain (`sb1129`) and before the [loss anatomy](2026-12-04-loss-anatomy.md) existed.

**Marking.** [M] measured here; [C] carried over, with its entry.

**Scope of evidence (stated once).** Every arm keeps the scoreboard's movement policy, trained without any melee of its own.
The arms describe what the fixed rule and the absence of melee do *under these frozen movers*. They are reference lines for
reading a learned step's evaluation, not a forecast of it: a co-trained policy can seek or avoid adjacency, face for a kick
and change every class below.

## Question

On the current scoreboard checkpoints (`sb1202` open boards, `sb1130` BattleForce 2), what do the three fixed arms give per
cell — in W / L / D, in the loss-anatomy lever classes (how many melee-class losses each arm removes or adds), falls per
side, and the cap-40 draws (in particular the UrbanMech disarmed-standoff "S-idle" draws) — so that a learned step's result
can be read against (a) today, (b) the rule, (c) a world without melee? And, as sizing for the user's reward question: under
`reward_mode: expected` (every checkpoint here) Princess's expected melee is charged to the RL side, the RL unit's own attack
has no expected term — how large is the missing term, in reward units per episode?

## Arms

| Arm | RL unit's physical phase | Princess's physical phase |
|---|---|---|
| `base` | never attacks (the sim's default, `rl_physical: none`; today) | her rule (`select_best_physical`) |
| `rlphys` | declares the phase's `rule_choice` (Princess's own choice for it = `rl_physical: princess`) | her rule |
| `nophys` | never | none (`Game.princess_physical` off) — a world without melee |

Fire is the automatic plan in every arm. `rlphys` is played through a record-only `rl_physical_policy` hook that returns the
phase's `rule_choice`; `tests/test_loss_anatomy.py::test_rlphys_arm_is_rl_physical_princess` pins it equal (outcome,
length, unit state) to the config's `rl_physical: princess` with no hook.

## Cells (from the loss-anatomy decision table)

23 cells × 2 training seeds (9401, 9402) = 46 checkpoints, the scoreboard's (`runs/analysis/loss_anatomy_1204/jobs.txt`):

- **melee-majority classes** ("mostly melee"): Locust Woodland, Grasslands N/S, Grasslands E/W; UrbanMech Woodland,
  Grasslands N/S, Grasslands E/W, BattleForce 2.
- **mixed / melee-heavy**: Locust BattleForce 2 (M 47 / D 45), Jenner Woodland, Grasslands N/S, E/W (M 45 / D 48), Preta
  Woodland, Grasslands N/S, E/W (M 41).
- **controls**: Hunchback Woodland, Grasslands N/S, E/W (M 25, the anatomy's proposed control) and all six Desert Mountain 2
  cells (M ≤ 5 except the Jenner's 23).

Left out (no class role): Trebuchet flat / BattleForce 2, Jenner / Preta / Hunchback BattleForce 2.

## Evaluation protocol (reusable unchanged for the learned step)

- Games: env seeds 1–1,000 per checkpoint, greedy, the checkpoint's own config (cap 40), one game per seed per arm; the same
  seed = the same start hexes and the same dice stream until the arms' games differ (paired).
- Command, per checkpoint and arm (worktree at the named commit, compiled pathfinder, one torch thread):
  `tools/analysis/loss_anatomy.py run --checkpoint <ckpt> --num-games 1000 --seed-base 1 --arm <base|rlphys|nophys>
  --out rec/<cell>_<seed>_<arm>.json.gz`.
- Reading: `tools/analysis/loss_anatomy.py compare <cell>:<arm>:<seed>=<path> ... --json compare.json` — per arm W / L /
  D, game classes (`WIN`, `LOSS:<M|unfav|D|N>` by the anatomy's pre-registered lever rule, `DRAW:<P|E|S-fight|S-idle>` by
  the cap-80 entry's classes over rounds 31–40, `DRAW:early` = drawn before the cap), falls per side (all / physical
  phase), physical attacks / kicks / hits / damage per side, the reward terms below; and each arm against `base`, paired
  within a checkpoint then pooled over the cell's two: ΔW, ΔL, Δ(W − L), ΔL_M (losses of class M), ΔL_nonM, ΔS-idle,
  Δcap draws, each with its paired standard error, and the transition table base class → arm class.
- A learned step's evaluation adds its arm under the same seeds and reads it with the same `compare` (the learned step
  will be a different checkpoint: its own `base` is the step switched off, and these three arms are read beside it).
- **Gate**: the `base` arm's outcome and length per seed equal the loss-anatomy records
  (`runs/analysis/loss_anatomy_1204/rec/`, same checkpoints and seeds, sim `39f3d84`'s rules; master's later sim commits
  add the RL physical API, default off). Any mismatch stops the reading.
- Venue: workstation, 6 processes, one torch thread each; 138,000 games.

## Reward asymmetry (sizing only; the reward is not changed)

Per round the expected-damage reward (`ExpectedDamageReward`, ÷ 20, weight 1, no anneal in these configs) adds Princess's
`opp_melee_expected` (P(hit) × damage of the attack her rule would declare, computed in the firing report) to her side. The
tool records, per round, that value (**charged**) and the same quantity for the RL unit at the same moment
(`select_best_physical` for the RL unit on its report's firing arms and its plan's torso, 0 when prone / shut down) — the
term a symmetric reward would add for it (**missing**); and, per physical turn, P(hit) × damage of the rule's choice the RL
unit declared (**declared**, `rlphys`) or could have declared (**rule**, every arm). Reported per cell in reward units per
episode (Σ ÷ 20), beside the episode's whole expected-damage term.

## Predictions (before any game)

From the `sb1129` numbers [C] (scope entry §3) and the loss anatomy [C]:

1. **Her melee** (`nophys` − `base`): Δ(W − L) ≥ +10 points on Locust Woodland / Grasslands N/S / E/W, Jenner Woodland and
   Grasslands E/W and UrbanMech Woodland; ≥ +5 on every flat non-control cell; +3 to +6 on the Hunchback flat cells; within
   the threshold on all six Desert cells.
2. **The rule** (`rlphys` − `base`): *reaches* the M losses on the UrbanMech flat cells and BattleForce 2 (ΔW +4 to +6) and on
   Jenner Grasslands; on the Locust flat cells *only trades* or *no reach* (Δ(W − L) within the threshold); *no reach* on
   the Preta flat cells; Hunchback flat Δ(W − L) +2 to +6 with *reaches* in at most one of the three; no change on Desert.
3. **Closure**: the rule recovers ≤ 50 % of `nophys`'s Δ(W − L) in every flat cell where `nophys` clears the threshold,
   except the UrbanMech cells (≥ 50 %).
4. **Falls**: the RL unit's falls per game rise under `rlphys` in the Locust and Jenner cells (missed kicks roll piloting),
   by ≥ 0.05 per game in the physical phase.
5. **UrbanMech S-idle**: `rlphys` lowers the cap-40 S-idle draws by **less than half** in every UrbanMech cell (the rule acts
   only adjacent; the disarmed standoffs stand 4+ hexes apart, cap-80 entry `sidle.py` [C]).
6. **Reward**: the charged term is 0.2–0.6 reward units per episode in the Locust / UrbanMech / Jenner flat cells, < 0.05 on
   Desert; the missing term under `rlphys` is 25–50 % of the charged term in the melee-majority cells, ≥ 0.1 units per
   episode in the Locust / UrbanMech / Jenner flat cells.

## Decision rule (per cell, 2,000 paired games; then per unit × board class pooled)

Thresholds from the paired standard errors: T = max(2.0, 2 × SE) points for W, L, W − L; T_M = max(1.0, 2 × SE) points for
the class counts (L_M, L_nonM, S-idle; percent of all games).

- **Her melee is worth X to her**: X = Δ(W − L) of `nophys` − `base`; "worth something" when X ≥ T, "nothing measurable"
  when |X| < T.
- **The rule** (`rlphys` − `base`), first branch that holds:
  - **hurts**: Δ(W − L) ≤ −T;
  - **reaches the melee-class losses**: ΔL_M ≤ −T_M **and** ΔL ≤ −T (fewer M losses and fewer losses);
  - **only trades**: ΔL_M ≤ −T_M and ΔL > −T (M losses fall, the losses move to other classes);
  - **no reach**: ΔL_M > −T_M (with the Δ(W − L) reported: a gain that does not come from M losses is stated as such).
- **Closure** (where X ≥ T): Δ(W − L)_rlphys / X — the share of her melee's value the rule recovers.
- **UrbanMech S-idle** (cells with ≥ 20 base S-idle draws): the rule **ends** the disarmed standoffs when ΔS-idle ≤ −50 % of
  the base count and ≤ −T_M; **partially** when ≤ −T_M but under half; **untouched** otherwise. The same read for `nophys`.
- **Reward asymmetry**: the missing term is **material** for a cell when under `rlphys` it is ≥ 0.1 reward units per episode
  (a tenth of the win / loss scale) or ≥ 25 % of the charged term; **negligible** when < 0.02 units and < 10 %.

Predictions 1–6 are read held / wrong per cell class. No recommendation follows from these arms alone (scope above).

## Run

Workstation, 2026-12-04 04:30–05:54 PST, no JVM, 6 processes, one torch thread each, clean worktree at `9ebcbce`.
46 checkpoints × 3 arms × env seeds 1–1,000 = 138,000 games. **Gate: the 46,000 `base` games against the loss-anatomy
records, outcome and length per seed: 0 mismatches.** Records, tables and scripts: `runs/analysis/melee_arms_1204/`
(gitignored: `tables.md`, `cells.json`, `classes.json`, `gate.py`, `tables.py`, `fmt.py`, `job.sh`, `jobs.txt`; the 2.3 GB
of game records stay in the session scratchpad `meleebase/rec/<cell>_<seed>_<arm>.json.gz`, regenerable bit for bit by
`job.sh` at `9ebcbce`).

## Results [M]

Every number in this section is measured here; the base arm's W / L / D and M counts equal the loss anatomy's [C] by the
gate. Δ = arm − base on the same env seeds, percentage points of all games, paired SE; per-seed values in parentheses.
**Read with the scope caveat above: frozen movers trained without melee.**

### Per unit × board class (flat = Woodland + Grasslands N/S + E/W pooled; 6,000 paired games per arm on flat, 2,000 otherwise)

Columns: base W / L / D; base losses by lever (M / unfav / D, % of all games); rlphys − base ΔW / ΔL / Δ(W − L); ΔL_M /
ΔL_nonM; the rule's verdict; nophys − base ΔW / ΔL / Δ(W − L) = X; her melee's verdict; closure = Δ(W − L)_rlphys / X;
falls per game of the RL unit and of Princess's unit in base / rlphys / nophys (in the physical phase); physical attacks
per game RL / opponent in base · rlphys; S-idle cap-40 draws (count) base / rlphys / nophys with the rule's and nophys's
verdict; reward terms per episode (charged in base · rlphys, missing in base · rlphys, declared in rlphys) and the reward
rule's verdict.

| cell | base W / L / D | base L: M / unfav / D (% games) | rlphys ΔW / ΔL / Δ(W−L) | ΔL_M / ΔL_nonM | rule | nophys ΔW / ΔL / Δ(W−L) = X | her melee | closure | RL falls / game b / r / n (phys phase) | opp falls / game b / r / n | RL / opp phys attacks b · r | S-idle draws b / r / n (verdict r, n) | reward / episode: charged b · r, missing b · r, declared r (verdict) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| locust bf2 | 76.1 / 22.1 / 1.8 | 10.5 / 1.5 / 10.1 | +3.7 / -3.2 / +7.0 ± 2.0 | -1.1 ± 0.8 / -2.1 | **no reach** | +8.3 / -9.2 / +17.4 ± 2.0 | worth | 40 % | 0.47 (0.23) / 0.57 (0.35) / 0.22 (0.00) | 1.20 (0.32) / 1.38 (0.57) / 1.01 (0.00) | 0.00/2.94 · 2.19/2.53 | 4 / 1 / 3 (few, few) | 0.254 · 0.223, 0.346 · 0.314, 0.265 (material) |
| locust desert | 60.1 / 19.3 / 20.6 | 1.0 / 3.2 / 15.1 | +0.3 / -0.1 / +0.4 ± 0.4 | +0.0 ± 0.1 / -0.1 | **no reach** | +0.1 / -0.1 / +0.2 ± 0.8 | nothing | – | 0.22 (0.02) / 0.22 (0.03) / 0.20 (0.00) | 0.77 (0.01) / 0.76 (0.02) / 0.74 (0.00) | 0.00/0.22 · 0.06/0.22 | 16 / 17 / 15 (few, few) | 0.029 · 0.029, 0.009 · 0.008, 0.007 (material) |
| locust flat | 78.1 / 21.1 / 0.9 | 11.9 / 0.7 / 8.4 | +3.1 / -3.1 / +6.2 ± 1.2 | -2.1 ± 0.5 / -1.0 | **reaches** | +10.2 / -10.7 / +20.9 ± 1.2 | worth | 30 % | 0.41 (0.28) / 0.47 (0.36) / 0.11 (0.00) | 1.03 (0.31) / 1.17 (0.51) / 0.80 (0.00) | 0.00/3.15 · 1.79/2.84 | 7 / 7 / 7 (few, few) | 0.323 · 0.290, 0.278 · 0.256, 0.217 (material) |
| urbie bf2 | 79.0 / 18.4 / 2.6 | 9.9 / 0.3 / 8.2 | +4.0 / -3.7 / +7.8 ± 1.6 | -3.1 ± 0.7 / -0.6 | **reaches** | +6.4 / -8.9 / +15.3 ± 1.7 | worth | 51 % | 0.30 (0.22) / 0.25 (0.19) / 0.06 (0.00) | 0.55 (0.17) / 0.69 (0.34) / 0.43 (0.00) | 0.00/2.14 · 1.12/1.74 | 16 / 16 / 49 (few, few) | 0.435 · 0.348, 0.341 · 0.343, 0.279 (material) |
| urbie desert | 52.4 / 13.4 / 34.2 | 0.1 / 0.0 / 13.3 | +0.1 / +0.1 / -0.1 ± 0.3 | +0.1 ± 0.1 / +0.1 | **no reach** | +0.1 / -0.2 / +0.3 ± 0.2 | nothing | – | 0.06 (0.00) / 0.06 (0.00) / 0.06 (0.00) | 0.25 (0.00) / 0.25 (0.00) / 0.25 (0.00) | 0.00/0.02 · 0.01/0.02 | 51 / 49 / 51 (untouched, untouched) | 0.005 · 0.004, 0.005 · 0.004, 0.003 (material) |
| urbie flat | 72.9 / 18.0 / 9.1 | 9.9 / 0.1 / 8.1 | +4.2 / -2.3 / +6.5 ± 0.7 | -2.2 ± 0.4 / -0.1 | **reaches** | +4.8 / -8.1 / +12.8 ± 0.8 | worth | 51 % | 0.28 (0.20) / 0.26 (0.18) / 0.08 (0.00) | 0.48 (0.14) / 0.59 (0.25) / 0.38 (0.00) | 0.00/1.96 · 1.00/1.60 | 165 / 145 / 213 (untouched, untouched) | 0.379 · 0.316, 0.279 · 0.235, 0.202 (material) |
| jenner desert | 64.7 / 33.9 / 1.4 | 8.0 / 4.6 / 21.3 | -0.4 / +0.3 / -0.7 ± 1.0 | -0.2 ± 0.4 / +0.5 | **no reach** | +3.5 / -3.6 / +7.1 ± 1.4 | worth | -10 % | 0.36 (0.09) / 0.38 (0.10) / 0.31 (0.00) | 0.65 (0.03) / 0.66 (0.05) / 0.64 (0.00) | 0.00/0.57 · 0.15/0.56 | 1 / 2 / 3 (few, few) | 0.167 · 0.167, 0.037 · 0.036, 0.028 (small) |
| jenner flat | 68.8 / 29.6 / 1.6 | 13.4 / 1.8 / 14.3 | +6.5 / -6.7 / +13.2 ± 1.1 | -3.5 ± 0.4 / -3.1 | **reaches** | +10.2 / -10.4 / +20.5 ± 1.1 | worth | 64 % | 0.40 (0.20) / 0.37 (0.20) / 0.21 (0.00) | 0.70 (0.13) / 0.85 (0.31) / 0.64 (0.00) | 0.00/1.50 · 0.93/1.20 | 10 / 12 / 9 (few, few) | 0.373 · 0.291, 0.265 · 0.255, 0.208 (material) |
| preta desert | 60.6 / 17.8 / 21.6 | 0.5 / 0.9 / 16.4 | +0.2 / -0.1 / +0.3 ± 0.4 | +0.1 ± 0.2 / -0.1 | **no reach** | +0.3 / -0.4 / +0.8 ± 0.5 | nothing | – | 0.13 (0.02) / 0.13 (0.03) / 0.11 (0.00) | 0.27 (0.01) / 0.28 (0.02) / 0.26 (0.00) | 0.00/0.12 · 0.05/0.12 | 0 / 0 / 0 (few, few) | 0.039 · 0.039, 0.010 · 0.010, 0.009 (small) |
| preta flat | 81.6 / 14.2 / 4.2 | 5.8 / 0.4 / 7.9 | +0.6 / -0.3 / +0.9 ± 0.8 | -0.1 ± 0.3 / -0.1 | **no reach** | +3.4 / -4.5 / +8.0 ± 0.8 | worth | 11 % | 0.22 (0.15) / 0.23 (0.17) / 0.06 (0.00) | 0.49 (0.11) / 0.50 (0.13) / 0.39 (0.00) | 0.00/1.05 · 0.55/1.04 | 1 / 1 / 1 (few, few) | 0.302 · 0.299, 0.084 · 0.082, 0.077 (material) |
| hbk desert | 56.2 / 14.5 / 29.2 | 0.1 / 0.7 / 13.7 | +0.0 / +0.0 / +0.0 ± 0.1 | +0.0 ± 0.1 / +0.0 | **no reach** | -0.1 / +0.0 / -0.1 ± 0.1 | nothing | – | 0.33 (0.00) / 0.33 (0.00) / 0.33 (0.00) | 0.75 (0.00) / 0.75 (0.00) / 0.75 (0.00) | 0.00/0.01 · 0.00/0.01 | 0 / 0 / 0 (few, few) | 0.007 · 0.007, 0.005 · 0.005, 0.001 (material) |
| hbk flat | 80.1 / 18.0 / 1.9 | 4.4 / 0.5 / 13.1 | +2.4 / -2.4 / +4.8 ± 0.7 | -1.3 ± 0.3 / -1.1 | **reaches** | +3.1 / -3.0 / +6.1 ± 0.8 | worth | 78 % | 0.51 (0.09) / 0.47 (0.07) / 0.42 (0.00) | 0.98 (0.04) / 1.04 (0.13) / 0.95 (0.00) | 0.00/0.74 · 0.65/0.63 | 0 / 3 / 0 (few, few) | 0.443 · 0.382, 0.528 · 0.493, 0.300 (material) |
| treb desert | 75.8 / 17.1 / 7.1 | 0.5 / 1.6 / 15.0 | +0.4 / -0.3 / +0.8 ± 0.4 | -0.2 ± 0.1 / -0.1 | **no reach** | +0.2 / -0.2 / +0.5 ± 0.4 | nothing | – | 0.24 (0.01) / 0.24 (0.01) / 0.23 (0.00) | 0.76 (0.00) / 0.76 (0.01) / 0.75 (0.00) | 0.00/0.06 · 0.04/0.06 | 0 / 0 / 0 (few, few) | 0.045 · 0.044, 0.030 · 0.029, 0.016 (material) |

### Per cell (2,000 paired games per arm)

| cell | base W / L / D | base M losses (n) | rlphys Δ(W−L) ± SE (seeds) | ΔL_M ± SE | rule | M losses b → r | nophys X ± SE | closure | S-idle cap draws b / r / n | missing / charged, reward units / episode (rlphys) |
|---|---|---|---|---|---|---|---|---|---|---|
| locust-bf2 | 76.1 / 22.1 / 1.8 | 210 | +7.0 ± 2.0 (+7.0, +6.9) | -1.1 ± 0.8 | no reach | 210 → 188 | +17.4 ± 2.0 | 40 % | 4 / 1 / 3 | 0.314 / 0.223 |
| locust-desert | 60.1 / 19.3 / 20.6 | 20 | +0.4 ± 0.4 (+0.9, -0.2) | +0.0 ± 0.1 | no reach | 20 → 20 | +0.2 ± 0.8 | – | 16 / 17 / 15 | 0.008 / 0.029 |
| locust-grass | 81.0 / 18.4 / 0.7 | 184 | +3.2 ± 2.0 (+4.4, +2.1) | -1.5 ± 0.8 | no reach | 184 → 154 | +13.8 ± 2.0 | 24 % | 3 / 2 / 3 | 0.286 / 0.208 |
| locust-grassew | 78.5 / 20.4 / 1.1 | 231 | +8.1 ± 2.0 (+11.2, +4.9) | -2.9 ± 0.8 | reaches | 231 → 173 | +18.4 ± 2.1 | 44 % | 3 / 4 / 2 | 0.320 / 0.221 |
| locust-woodland | 74.7 / 24.4 / 0.9 | 301 | +7.3 ± 2.0 (+10.0, +4.7) | -1.8 ± 0.9 | reaches | 301 → 265 | +30.6 ± 2.2 | 24 % | 1 / 1 / 2 | 0.161 / 0.442 |
| urbie-bf2 | 79.0 / 18.4 / 2.6 | 199 | +7.8 ± 1.6 (+7.5, +8.0) | -3.1 ± 0.7 | reaches | 199 → 137 | +15.3 ± 1.7 | 51 % | 16 / 16 / 49 | 0.343 / 0.348 |
| urbie-desert | 52.4 / 13.4 / 34.2 | 1 | -0.1 ± 0.3 (+0.0, -0.2) | +0.1 ± 0.1 | no reach | 1 → 2 | +0.3 ± 0.2 | – | 51 / 49 / 51 | 0.004 / 0.004 |
| urbie-grass | 68.8 / 18.5 / 12.8 | 179 | +6.8 ± 1.3 (+6.8, +6.7) | -2.1 ± 0.6 | only trades | 179 → 137 | +10.8 ± 1.3 | 62 % | 68 / 66 / 87 | 0.241 / 0.268 |
| urbie-grassew | 72.5 / 18.1 / 9.4 | 208 | +6.0 ± 1.2 (+7.3, +4.8) | -1.7 ± 0.6 | reaches | 208 → 174 | +11.6 ± 1.5 | 52 % | 67 / 59 / 84 | 0.231 / 0.360 |
| urbie-woodland | 77.5 / 17.4 / 5.0 | 206 | +6.8 ± 1.4 (+6.7, +6.9) | -2.9 ± 0.6 | reaches | 206 → 147 | +16.1 ± 1.5 | 42 % | 30 / 20 / 42 | 0.234 / 0.320 |
| jenner-desert | 64.7 / 33.9 / 1.4 | 159 | -0.7 ± 1.0 (-0.7, -0.7) | -0.2 ± 0.4 | no reach | 159 → 154 | +7.1 ± 1.4 | -10 % | 1 / 2 / 3 | 0.036 / 0.167 |
| jenner-grass | 65.7 / 33.0 / 1.3 | 276 | +14.1 ± 1.8 (+13.5, +14.8) | -3.6 ± 0.7 | reaches | 276 → 204 | +17.3 ± 1.9 | 82 % | 3 / 3 / 5 | 0.213 / 0.216 |
| jenner-grassew | 65.9 / 32.8 / 1.3 | 288 | +17.2 ± 2.0 (+22.6, +11.8) | -4.5 ± 0.8 | reaches | 288 → 197 | +21.6 ± 2.1 | 80 % | 4 / 6 / 0 | 0.344 / 0.247 |
| jenner-woodland | 75.0 / 23.0 / 2.0 | 242 | +8.2 ± 1.7 (+10.8, +5.6) | -2.4 ± 0.7 | reaches | 242 → 194 | +22.7 ± 1.9 | 36 % | 3 / 3 / 4 | 0.209 / 0.409 |
| preta-desert | 60.6 / 17.8 / 21.6 | 10 | +0.3 ± 0.4 (+0.4, +0.2) | +0.1 ± 0.2 | no reach | 10 → 12 | +0.8 ± 0.5 | – | 0 / 0 / 0 | 0.010 / 0.039 |
| preta-grass | 82.5 / 14.0 / 3.5 | 107 | -0.6 ± 1.3 (-1.4, +0.2) | +0.5 ± 0.6 | no reach | 107 → 118 | +6.5 ± 1.3 | -9 % | 0 / 0 / 1 | 0.081 / 0.270 |
| preta-grassew | 81.0 / 14.8 / 4.1 | 120 | -0.8 ± 1.4 (-1.2, -0.3) | +0.1 ± 0.6 | no reach | 120 → 121 | +6.8 ± 1.4 | -11 % | 0 / 1 / 0 | 0.081 / 0.304 |
| preta-woodland | 81.3 / 13.8 / 5.0 | 123 | +3.9 ± 1.4 (+3.0, +4.8) | -1.1 ± 0.6 | no reach | 123 → 102 | +10.7 ± 1.5 | 36 % | 1 / 0 / 0 | 0.083 / 0.324 |
| hbk-desert | 56.2 / 14.5 / 29.2 | 2 | +0.0 ± 0.1 (+0.2, -0.2) | +0.0 ± 0.1 | no reach | 2 → 2 | -0.1 ± 0.1 | – | 0 / 0 / 0 | 0.005 / 0.007 |
| hbk-grass | 78.8 / 19.1 / 2.2 | 122 | +7.1 ± 1.3 (+9.9, +4.3) | -2.4 ± 0.5 | reaches | 122 → 74 | +10.2 ± 1.5 | 70 % | 0 / 1 / 0 | 0.510 / 0.488 |
| hbk-grassew | 81.4 / 17.3 / 1.3 | 104 | +4.2 ± 1.3 (+5.0, +3.5) | -1.5 ± 0.5 | reaches | 104 → 75 | +5.9 ± 1.4 | 73 % | 0 / 2 / 0 | 0.507 / 0.485 |
| hbk-woodland | 80.0 / 17.6 / 2.4 | 40 | +3.0 ± 1.1 (+3.8, +2.3) | -0.1 ± 0.3 | no reach | 40 → 39 | +2.4 ± 1.0 | 130 % | 0 / 0 / 0 | 0.462 / 0.174 |
| treb-desert | 75.8 / 17.1 / 7.1 | 10 | +0.8 ± 0.4 (+1.2, +0.3) | -0.2 ± 0.1 | no reach | 10 → 6 | +0.5 ± 0.4 | – | 0 / 0 / 0 | 0.029 / 0.044 |

M losses b → r are counts of the cell's 2,000 games. The transition tables (`cells.json` `vs_base.*.moves`) pair starts,
not games: only 20–35 % of the Locust games and 44–73 % of the others have the same outcome and length in both arms, so a
base M loss "becoming a win" under the rule is a statement about the start, not about that game.

### Further cuts (`classes.json`)

- **Where the RL unit's physical turns go.** Turns with a rule choice per game (= attacks under rlphys): Locust flat 2.00
  (1.77 kicks, 1.10 hits), BattleForce 2 2.50; UrbanMech flat 1.28 (0.79 kicks, 0.71 hits); Jenner flat 1.04 (0.90
  kicks, 0.60 hits); Hunchback flat 0.70 (0.61 hits); Preta flat 0.56 (0.11 kicks: its rule punches, 0.25 hits); Desert
  0.00–0.16.
- **Falls.** Under the rule Princess's unit falls more in the physical phase in every flat class (Locust 0.31 → 0.51 per
  game, Jenner 0.13 → 0.31, UrbanMech 0.14 → 0.25, Hunchback 0.04 → 0.13); the RL unit's physical-phase falls rise only
  for the Locust (0.28 → 0.36: missed kicks), are flat for the Jenner (0.20 → 0.20) and fall slightly for the UrbanMech
  and Hunchback. Without melee the RL unit's physical-phase falls are 0 by construction; its falls per game drop to
  0.06–0.21 on flat boards.
- **Game length.** The rule shortens games by 0.2–1.8 rounds on the melee cells (Locust BattleForce 2 18.0 → 16.2);
  nophys lengthens them by 0.1–0.9.
- **S-idle.** The UrbanMech disarmed-standoff draws (base 165 of 6,000 flat, 51 Desert, 16 BattleForce 2) are not ended
  by the rule (145 / 49 / 16; "untouched" in every cell); without melee they rise (213 / 51 / 49). The other cells have
  < 20 such draws.
- **Expected-damage term per episode** (the whole `ExpectedDamageReward`, base): 0.6–0.8 for the light units, 1.3–1.4 the
  UrbanMech, 2.1–2.9 the Hunchback / Preta; the missing RL melee term is 3 % (Preta) to 42 % (Locust) of it on the flat / BattleForce 2 classes.

## Reading

**(c) What her melee is worth to her** (X = Δ(W − L) without any melee): Locust flat **+20.9** (Woodland +30.6), Jenner
flat **+20.5**, Locust BattleForce 2 +17.4, UrbanMech BattleForce 2 +15.3, UrbanMech flat +12.8, Preta flat +8.0,
Jenner Desert +7.1, Hunchback flat +6.1; nothing measurable on the other five Desert cells. Both training seeds have the
same sign wherever X clears the threshold (per-seed X in `classes.json`). Most of it is losses (ΔL −3 to −15) rather than draws.

**(b) The rule** (the RL unit declaring Princess's choice) **reaches the melee-class losses** in the Locust flat (Δ(W −
L) +6.2 ± 1.2), UrbanMech flat (+6.5 ± 0.7) and BattleForce 2 (+7.8 ± 1.6), Jenner flat (+13.2 ± 1.1) and — a control —
Hunchback flat (+4.8 ± 0.7) classes: fewer M losses (−1.3 to −3.5 points of all games, a sixth to a third of the base M
losses) and fewer losses overall. It recovers **30 % of her melee's value for the Locust, 51 % for the UrbanMech, 64 %
for the Jenner, 78 % for the Hunchback, 11 % for the Preta**. Locust BattleForce 2 gains as much (+7.0) but not through
M losses (ΔL_M −1.1 ± 0.8: "no reach" by the rule; its gain is in non-M losses). The Preta flat class is untouched (+0.9
± 0.8; its rule punches, hitting a quarter of the time). Every Desert cell is unchanged (|Δ| ≤ 0.8), including Jenner
Desert where her melee is worth +7.1: there the RL unit gets 0.16 rule choices per game against her 0.57 attacks. Per
cell: reaches 10, only trades 1 (UrbanMech Grasslands N/S: M losses −2.1 but total losses −1.8, short of T; its gain is
draws to wins), no reach 12, hurts 0. Both training seeds have the same sign in every cell but Preta Grasslands N/S and
the Locust / Hunchback / UrbanMech Desert cells (all within ± 1.4).

**(a) Today** is the base column; it is the loss anatomy's scoreboard [C] to the game.

**The UrbanMech disarmed standoff is not a melee-rule question for these movers**: the rule does not end a single
class-worth of them (165 → 145 flat, 51 → 49 Desert), consistent with the cap-80 entry's reading [C] that they stand 4+
hexes apart. Without melee more games end there, so today her kicks end some of them.

**Reward asymmetry (sizing).** Under `reward_mode: expected` the charged term (her rule's P(hit) × damage, ÷ 20) is 0.21–0.56
reward units per episode on the flat / BattleForce 2 classes (Desert 0.005–0.17); the missing term for the RL unit at the
same moment is **0.08 (Preta) to 0.49 (Hunchback)** (class means), 0.24–0.34 for the Locust / UrbanMech / Jenner — the same size as
the charged term (0.3× Preta, 0.7–1.4× the others; for the Hunchback the RL unit has more such moments than she does) and
about a quarter to a half of the win / loss scale. It is present in `base` as well (0.08–0.53): the reward does not see
the kicks the RL unit could make today either. The term actually declared under the rule (P(hit) × damage at the physical
phase, after the fire) is 0.08–0.33. On Desert it is ≤ 0.04.

## Predictions against the result

1. Her melee ≥ +10 on Locust Woodland / Grasslands, Jenner Woodland / Grasslands E/W, UrbanMech Woodland: **held** (30.6,
   13.8, 18.4, 22.7, 21.6, 16.1). ≥ +5 on every flat non-control cell: **held** (6.5–30.6). Hunchback flat +3 to +6:
   **wrong** (Grasslands N/S 10.2, Woodland 2.4; E/W 5.9 held). Within the threshold on all Desert cells: **wrong for the
   Jenner** (+7.1 ± 1.4), held for the other five.
2. The rule reaches on the UrbanMech flat / BattleForce 2: **held for three of four** (Grasslands N/S "only trades"), ΔW
   +3.7 to +4.9 (predicted +4 to +6: held within a point). Jenner Grasslands reaches: **held** (both). Locust flat only
   trades / no reach within the threshold: **wrong** — Woodland and E/W reach (+7.3, +8.1), Grasslands N/S no reach at
   +3.2; the class reaches (+6.2). (The `sb1129` movers gave the Locust +0.0 [C]; these movers gain.) Preta flat no reach:
   **held**. Hunchback flat +2 to +6 with at most one reach: **wrong** (Grasslands N/S +7.1, two of three reach). Desert
   unchanged: **held**.
3. Closure ≤ 50 % except the UrbanMech (≥ 50 %): **held** for the Locust (24–44 %) and Preta (≤ 36 %) and three of four
   UrbanMech cells (Woodland 42 %); **wrong** for the Jenner Grasslands (80–82 %) and the Hunchback controls (70–130 %).
4. RL physical-phase falls up ≥ 0.05 under the rule in the Locust and Jenner cells: **held for the Locust** (+0.05 to
   +0.12 in every cell), **wrong for the Jenner** (−0.01 to +0.02).
5. The rule lowers the UrbanMech S-idle draws by less than half: **held** (untouched in every cell).
6. Charged 0.2–0.6 on Locust / UrbanMech / Jenner flat: **held** (0.24–0.48); < 0.05 on Desert: **wrong for the Jenner**
   (0.17). Missing 25–50 % of the charged term in the melee-majority cells: **wrong** — it is 36 % only on Locust Woodland,
   64–145 % elsewhere. Missing ≥ 0.1 on the Locust / UrbanMech / Jenner flat cells: **held** (0.16–0.34).

**Defect in my reward rule.** "Material" was defined as missing ≥ 0.1 units **or** ≥ 25 % of the charged term; the ratio
branch fires on Desert cells where both are ≤ 0.04 units, so the generated table labels them "material". By the absolute
branch alone: material on every flat / BattleForce 2 class except the Preta (0.08, material only by ratio), negligible on
every Desert cell but the Jenner's (0.036, small).

## Conclusion

On the current scoreboard movers, Princess's melee is worth 6–21 points of W − L to her on every flat / BattleForce 2
class and on Jenner Desert; nothing on the other Desert cells. The fixed rule for the RL unit reaches the melee-class
losses where the loss anatomy put them (Locust flat, UrbanMech flat / BattleForce 2) and also in the Jenner flat and
Hunchback flat classes, recovering a third (Locust) to two thirds (Jenner) of her melee's value; it does nothing for the
Preta, on Desert or for the UrbanMech disarmed standoffs. These are the three reference lines a learned step's
evaluation reads against (protocol above, unchanged): today (base), the rule (rlphys), no melee (nophys). The bolt-on
caveat bounds them: they say what the rule does under movers that never learned to seek or shape adjacency, nothing about
a co-trained step.

For the reward question (sizing only, no change made): a symmetric expected-melee term for the RL unit would be worth
0.24–0.49 reward units per episode on the melee cells — as large as the term already charged for her melee.

**Bearing on the open design** ([docs/melee-step-design.md](../melee-step-design.md), not edited): question 11 (reward
under `reward_mode: expected`) — the missing mirror term is measured above (0.08–0.49 units per episode, the size of the
charged one); question 12 (evaluation) — these arms are the frozen-mover `base` / `rlphys` / `nophys` lines and the cell
set (melee-majority, mixed, controls) for S1 / S5; the Hunchback flat cells are not a no-effect control for the rule
(+4.8), Desert cells are (|Δ| ≤ 0.8, Jenner Desert apart for `nophys`).

## Proposed follow-ups (BACKLOG rows, 2026-12-04)

1. **Locust rule gain: `sb1129` +0.0 vs `sb1202` +3.1** — movers or mechanism; `melee_variants.py --arms base,rlphys` on
   the four `sb1129` Locust checkpoints, eval-only, ~20 min.
2. **Jenner Desert: her melee with no RL reply** — why the RL unit has 0.16 rule choices per game against her 0.57
   attacks; offline from these records, minutes.
3. **RL expected-melee term under `reward_mode: expected`** — a user decision (design question 11), sized here.
