# Melee baseline follow-ups: the Locust rule gain (movers or tool?) and Jenner Desert's missing RL options

> **Bottom line** — *Melee follow-ups: Locust rule gain, Jenner Desert options* · kind `diagnostic` · verdict `measured`
> **Q:** Why did two checkpoints differ in the Locust melee-rule gain, and why does the RL Jenner have so few physical options on Desert?
> **A:** The Locust difference was a small sample (+5.6 on the same protocol, tool path identical). On Jenner Desert the RL unit has no option in 83 % of her kicks: arc after moving first, prone, or elevation.

Date: 2026-12-04 · Status: **concluded 2026-12-04** — A: not the movers and not the attack path; the `sb1129` Locust movers gain +5.6 ± 1.1 W − L from the rule on the baseline protocol (`sb1202` +6.2 ± 1.2), the scope's +0.0 was a 500-game-per-cell sample on other seeds, pooled with Desert and quoted in ΔW. B: on Jenner Desert the RL unit has no option in 83 % of her attacks because she stands outside its forward arc after moving second (40 %) or it lies prone (38 %); elevation blocks the kick in 17 %. Contrast: on Woodland elevation is the cause (78 %, she kicks down from one level up)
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

Workstation, 2026-12-04 06:30–06:51 PST, 6 processes, one torch thread each, the clean worktree at `9ebcbce` with its
compiled pathfinder (`meleebase/wt` + `meleebase/pf` of the baseline arms). 22 jobs, every exit 0: A1 12,000 games, A2
3,000, B 4,000 (record-only replay). Records, job list and reading scripts (session scratchpad, not checked in):
`meleefollow/rec/`, `meleefollow/jobs.txt`, `meleefollow/job.sh`, `meleefollow/phys_reasons.py` (B's wrapper),
`meleefollow/read_a.py` → `read_a.out`, `meleefollow/read_b.py` → `read_b.out`, `read_b2.out`.

**Gates.** B: outcome and length per seed equal to the stored base records on all 4,000 games (0 mismatches). A3 (below)
doubles as A's gate: 1,600 seed × arm pairs identical to the ceiling's records.

## Results

### A [M unless marked]

Δ = Δ(W − L) rlphys − base, points, paired SE (ΔW beside it).

| movers | tool / sim | env seeds | per checkpoint Δ(W − L) (Woodland, Grasslands N/S, E/W × 9401 / 9402) | pooled Δ(W − L) | pooled ΔW |
|---|---|---|---|---|---|
| `sb1129` (A1) | `9ebcbce` | 1–1,000 | +4.5 / +4.5, +4.1 / +6.6, +4.7 / +9.3 | **+5.6 ± 1.1** | +2.9 |
| `sb1202` [records C, re-read] | `9ebcbce` | 1–1,000 | +10.0 / +4.7, +4.4 / +2.1, +11.2 / +4.9 | **+6.2 ± 1.2** | +3.2 |
| `sb1129__9401` (A2) | `9ebcbce` | 1000–1499 | +3.0, +4.0, −1.4 | **+1.9 ± 2.1** | +1.1 |
| `sb1129__9401` [records C, re-read] | scope probe, `6f107ae` | 1000–1499 | −0.6, +2.0, −1.6 | **−0.1 ± 2.1** | +0.3 |

- **M** = +6.2 − 5.6 = **+0.6 ± 1.6** (T_M 3.2): the movers do not differ.
- **K** = +1.9 − (−0.1) = **+1.9 ± 3.0** (T_K 6.0): within the threshold. The scope's and A2's games are the same
  seeds but 66–77 % of them have the same outcome and length (base 360–386 of 500 per cell, rlphys 334–359): the sim
  changed between `6f107ae` and `39f3d84`, so K is not a paired difference.
- **A3**: the ceiling's games (`c8c78b2`, `melee_variants.py`, sim `39f3d84`) and A2's (`9ebcbce`, `loss_anatomy.py`
  through the merged API) agree on **all 1,600** seed × arm pairs (Woodland and Grasslands N/S, seeds 1000–1399, base and
  rlphys, outcome and length): **same path**.
- `sb1129__9401` alone on seeds 1–1,000: +4.5 / +4.1 / +4.7, pooled +4.4 ± 1.6, against +1.9 ± 2.1 on seeds 1000–1499
  (difference 2.5 ± 2.6: the seed draw).
- Like for like, the BACKLOG row's "+0.0 vs +3.1" compared a four-board ΔW (Desert's −1.0 included) on 500 games per cell
  with a three-board ΔW on 2,000; the scope's flat-only ΔW is +0.3 [C, re-read].

### B [M]

Per physical phase with both units alive (base arm: Princess's rule, the RL unit never attacks). Her attack phases
"without an RL rule choice": `rl_physical_phase` has no rule choice for the RL unit (options with no rule: 10 Desert,
4 Woodland).

| | Jenner Desert | Jenner Woodland (contrast) |
|---|---|---|
| her attacks / game | 0.568 (all kicks) | 1.819 (3,619 kicks, 20 punches) |
| RL rule choices / game (all phases) | 0.162 | 0.966 |
| her attacks with an RL rule choice / without | 189 / **947** (83 %) | 922 / **2,717** (75 %) |
| Δh = her base level − RL's, her attacks without | 0: 777, +1: 170 | −1: 20, 0: 412, +1: 2,285 |
| her damage / game in those phases | 2.09 of 2.31 | 4.95 of 6.22 |

Exclusive classes of her attacks without an RL rule choice (the kick's first blocking set; the punch's state beside it):

| class | Desert | Woodland |
|---|---|---|
| **arc only** (she is outside the RL unit's forward leg arc, levels allow the kick) | **381 (40.2 %)**, all Δh 0; RL moved first in 379 | 55 (2.0 %) |
| **unable: prone** (the RL unit lies prone; she kicks it) | **362 (38.2 %)**; RL stood still in 218 (`none`) | 330 (12.1 %) |
| **elevation only** (she stands one level up: it cannot kick up) | 96 (10.1 %), Δh +1; 64 after a jump | **2,131 (78.4 %)**, Δh +1; RL stood still in 1,732 |
| elevation + arc | 64 (6.8 %) | 122 (4.5 %) |
| legs / hips | 39 (4.1 %) | 71 (2.6 %) |
| unable: other (shut down, unconscious) | 5 (0.5 %) | 8 (0.3 %) |

- **Punches** do not fill the gap in either cell. Where elevation allows a punch (Δh +1 is the punch window), both arms
  are out: fired (`fired/fired`, 1,277 of Woodland's elevation-only phases), arms flipped (`flipped/flipped`, 368) or an
  arm gone; on Δh 0 a punch is never possible (the punch reaches one level up only). The Jenner's four lasers are all in
  its arms, so a Jenner that fired either pair cannot punch with it.
- **Her side**: in every Desert phase of the table the RL unit is in her forward arc and her kick window (947 / 947).
- **Who moved first**: Desert arc only, RL moved first in 379 of 381; all Desert phases without an RL choice 806 of 947
  (with a choice 181 of 189); Woodland 2,176 of 2,717.

## Predictions against the result

A1. Δ(`sb1129`, A1) between −1 and +3 and M ≥ T_M: **wrong** (+5.6; M +0.6). A2. |K| < T_K: **held** (+1.9 ± 3.0, T_K 6.0;
underpowered: 500 unpaired games per cell). A3. All 1,600 pairs identical: **held**.

B1. Gate: **held** (0 / 4,000). B2. Desert's main cause elevation at Δh +1 (≥ 50 %): **wrong** — elevation 17 % (alone
or with the arc); arc only 40 % and prone 38 %; mixed. B3. Woodland elevation < 15 %, arc only the main class: **wrong**
— elevation only 78 %, arc only 2 %. The prediction had the two boards the wrong way round.

## Conclusion

**A — neither branch: not the movers (M +0.6 ± 1.6), not the attack path (A3: 1,600 / 1,600 identical).** On the
baseline arms' protocol the `sb1129` Locust movers gain +5.6 ± 1.1 W − L from the rule, as the `sb1202` movers do
(+6.2 ± 1.2). The scope's "+0.0" came from the comparison: 500 games per cell on seeds 1000–1499 with one training seed
(the same checkpoints give +1.9 ± 2.1 there on today's sim and +4.4 ± 1.6 on seeds 1–1,000), pooled with Desert and quoted
in ΔW against a Δ(W − L). The sim change between `6f107ae` and `39f3d84` (K +1.9 ± 3.0) cannot be separated from the seed
draw at this size; it is not needed to explain the gap. The scope entry's per-unit Locust `rlphys` value (+0.0 ± 0.9 ΔW)
should be read as a low draw, not as "the rule gains nothing for the Locust".

**B — Jenner Desert, mixed: arc (40 %) and prone (38 %), not elevation (17 %).** In 83 % of her kicks the RL unit has
no physical option. In 40 % she stands outside its forward (leg-facing) arc on the same level — it moved first in all but
two of them, so she picked her hex after its move. In 38 % it lies prone when she kicks it. Elevation blocks the kick in
17 %. Punches almost never fill in: its four lasers are all in its arms, and wherever the level allows a punch
(she stands one level up) its arms were fired, flipped or lost (an option without a rule choice in 10 of 947 phases). On Woodland, a board with 38 level-1 hexes, the picture is different. There
elevation is the cause (78 %): the RL unit mostly stood still (1,732 of 2,131) one level below her, and she kicks it
down a level where it cannot kick up.

**Facts for the learned step's mask / observation (no design proposed):** among her attacks the RL unit cannot answer,
the blocking conditions are, by board: forward leg arc after moving first (Desert 40 %); its own prone state (Desert 38 %,
Woodland 12 %); one level below her (Woodland 78 %, Desert 17 %); arms fired or flipped for every punch the level would
allow. All four are rules facts `melee.can_kick` / `can_punch` already compute per state.

## Next steps

No new BACKLOG row: A closes as a sampling artefact and B as a description; neither leaves a decision-relevant
question. The B facts go to the open design ([docs/melee-step-design.md](../melee-step-design.md), not edited here).
