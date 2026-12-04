# Melee baseline follow-ups: the Locust rule gain (movers or tool?) and Jenner Desert's missing RL options

Date: 2026-12-04 · Status: in-progress
Git: megamek-gym entry committed before any game; games played in the clean worktree at `9ebcbce` (compiled pathfinder,
fingerprint as the [melee baseline arms](2026-12-04-melee-baseline-arms.md)); no file under `megamek_gym/` or `tools/`
differs between `9ebcbce` and the commit of this entry. No JVM, no megamek change, no training. Workstation, ≤ 6 processes.

**Marking.** [M] measured here; [C] carried over, with its entry.

Two small rows proposed by the [melee baseline arms](2026-12-04-melee-baseline-arms.md) (BACKLOG, 2026-12-04). Both
remove an unexplained number from the frozen-mover baseline of the learned melee step
([docs/melee-step-design.md](../melee-step-design.md)); neither proposes anything for its design.

## A. Locust: why the rule gained +0.0 on `sb1129` and +6.2 W − L on `sb1202`

### What differed between the two measurements

| | [scope](2026-12-01-fire-and-melee-scope.md) §3 [C] | [baseline arms](2026-12-04-melee-baseline-arms.md) [C] |
|---|---|---|
| movers | `sb1129__9401` (sims `edb8196` / `e8a793b`) | `sb1202__9401` + `__9402` (sim `39f3d84`) |
| sim played on | worktree `6f107ae` (before `39f3d84`: run-damage roll, physical-attack fixes, skid into a unit, …) | `9ebcbce` (= `39f3d84` + the RL physical API) |
| RL attack path | scratch probe: patched `_resolve_physical`, own declare / resolve code | `rl_physical_policy` hook → `Game.rl_physical_phase` |
| env seeds | 1000–1499 (500 / cell) | 1–1000 (1,000 / checkpoint) |
| pooled over | four boards **incl. Desert Mountain 2** (the "+0.0 ± 0.9" ΔW) | three flat boards (the "+6.2 ± 1.2" Δ(W − L); ΔW +3.1) |

The [learned-melee ceiling](2026-12-02-learned-melee-ceiling.md) [C] sits between them: `sb1129__9401` on sim `39f3d84`
through `melee_variants.py` at `c8c78b2`, seeds 1000–1399: rlphys − base ΔW +1.0 ± 2.1 (Woodland), +1.2 ± 2.1 (Grasslands N/S).

### Design

Every measured arm runs `tools/analysis/loss_anatomy.py run --arm base|rlphys` in the `9ebcbce` worktree, exactly the
baseline arms' `job.sh`, so the tool, sim and RL attack path are those of the `sb1202` measurement.

- **A1 (movers at fixed tool / sim / seeds)**: the six `sb1129` Locust flat checkpoints (Woodland, Grasslands N/S,
  Grasslands E/W × 9401, 9402), env seeds 1–1,000, arms base / rlphys: 12,000 games. Compared with the stored
  `sb1202` records of the same protocol (6,000 paired games, read again with the same script).
- **A2 (tool + sim at fixed movers / seeds)**: the three `sb1129__9401` flat checkpoints, env seeds 1000–1499 (the scope's
  games), arms base / rlphys: 3,000 games. Compared with the scope probe's stored per-game records of the same
  checkpoints and seeds (flat cells only).
- **A3 (attack path at fixed sim)**: A2's games against the ceiling's stored per-game records (Woodland, Grasslands N/S;
  seeds 1000–1399; sim `39f3d84`, `melee_variants.py` at `c8c78b2`): outcome and length per seed per arm. The RL physical
  API was merged as "same games as the former patch" (`bb13acf`, pinned by `tests/test_melee_variants.py`); `48b8cbe`
  changed only the reported facts of a kick at a prone target.

Quantities: Δ = Δ(W − L) rlphys − base, percentage points, paired by env seed within a checkpoint, cells and seeds
pooled with equal weights, SE from the paired per-game differences.

- M = Δ(`sb1202`, A1 protocol) − Δ(`sb1129`, A1) — the movers' share.
- K = Δ(`sb1129__9401`, A2, `9ebcbce`) − Δ(same games, scope probe) — the tool + sim share.
- T_M, T_K = max(2.0, 2 × SE of the difference) (independent SEs combined).

### Predictions (before any game)

From the ceiling's +1.0 / +1.2 ΔW on `sb1129` at sim `39f3d84` [C]:

1. Δ(`sb1129`, A1) between −1 and +3 points; M ≥ T_M (about +3 to +7).
2. |K| < T_K: the scope's flat-only value and A2's agree within the threshold.
3. A3: every one of the 1,600 seed × arm pairs has the same outcome and length.

### Decision rule

- **Movers**: M ≥ T_M and |K| < T_K.
- **Tool / sim**: K ≥ T_K and |M| < T_M.
- **Both**: M ≥ T_M and K ≥ T_K (each share stated).
- **Neither**: |M| < T_M and |K| < T_K — the gap came from the comparison itself (seed set, Desert in the pool, noise);
  say which.
- A3 is read on its own: **same path** when no seed × arm differs in outcome or length; otherwise the differing seeds are
  listed and A's verdict is stated as conditional on them.

## B. Jenner Desert: why the RL unit has so few physical options when Princess attacks

On Jenner Desert (`sb1202`) her melee is worth +7.1 ± 1.4 W − L to her, she makes 0.57 physical attacks per game, and the
RL unit has a rule choice in 0.16 physical turns per game (base arm) [C].

### Why a replay

The stored records hold the RL unit's physical turns only when it had at least one option (the hook is called only
then), and per round only the physical *damage* dealt — her missed attacks leave no trace per round, and the arms each
unit fired are not recorded. So the rounds in which she attacked cannot be listed from the records. B replays the base
arm with a record-only wrapper around `Game._resolve_physical` that reads, before the phase resolves, the state it starts
with, and after it, the attacks declared. It draws no dice and changes nothing (the `select_best_physical` /
`physical_options` calls it makes are the ones `rl_physical_phase` documents as dice-free). **Gate**: outcome and length
per seed equal to the stored base records (`meleebase/rec/cnn-mir-jenner-desert-sb1202_940{1,2}_base`); any mismatch stops
the reading.

### Design

- Cells: Jenner Desert Mountain 2 `sb1202` × 9401, 9402, base arm, env seeds 1–1,000 (2,000 games); contrast: Jenner
  Woodland `sb1202` × 9401, 9402, the same (2,000 games; her melee +22.7, the rule reaches there).
- Per physical phase with both units alive and her attack declared, the RL unit's state at the phase's start, and each
  condition of `melee.can_kick` / `can_punch` evaluated separately (not only the first that fails): RL unit able (not prone,
  shut down, unconscious, sprinting); legs / hips; her unit in its forward (leg-facing) arc; kick elevation window
  (`kick_elevation_ok`: she stands on its level or one below); per arm: present, not fired, arms not flipped, punch
  elevation window (her on its level or one above), her in the arm's arc of the fired torso; the option count and rule
  choice of `rl_physical_phase`; the base levels of both units (Δh = her level − its level), her attack type, who moved
  first.
- Exclusive classes of her attack phases without an RL rule choice: **unable** (prone etc.); else for the kick
  **elevation only**, **arc only**, **elevation and arc**, **legs / hips**, **kick legal** (then: why no rule choice); and
  the punch's blocking conditions beside each.

### Predictions (before any game)

1. Gate passes (0 of 2,000 + 2,000 games differ).
2. Desert: in ≥ 50 % of her attack phases without an RL rule choice, the kick is blocked by elevation (she stands one level
   above it, Δh = +1: she kicks down, it cannot kick up), and its punch up is blocked by its fired arm lasers or the torso
   arc; arc-only is the second class; unable (prone) < 15 %.
3. Woodland contrast: elevation blocks the kick in < 15 % of such phases; arc only is the main class.

### Decision rule (descriptive)

The class with the largest share of Desert's her-attack phases without an RL rule choice is **the main cause** when it
holds ≥ 50 % of them; otherwise **mixed**, naming the top two. The Woodland shares are reported beside it as the contrast.
Prediction 2 holds when the main cause is elevation (alone or with the arc) at Δh = +1.

## Runs

## Results

## Conclusion
