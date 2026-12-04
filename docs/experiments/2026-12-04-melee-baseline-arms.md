# Melee baseline arms on the scoreboard checkpoints: today, the rule, no melee

Date: 2026-12-04 · Status: **in progress** (design committed before any quoted game)
Git: megamek-gym: this entry's design commit (tool extension + tests + entry); games played in a clean worktree at that
commit, compiled pathfinder built for it. No JVM, no megamek change, no training.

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

(not started)

## Results

## Reading

## Conclusion
