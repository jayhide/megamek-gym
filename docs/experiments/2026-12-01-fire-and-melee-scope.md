# Firing control and melee for the RL agent: scope

> **Bottom line** — *Firing control and melee for the RL agent: scope* · kind `scope` · verdict `decided`
> **Q:** Which has more headroom for the RL agent, its own firing control or melee, and how should the decision step be designed?
> **A:** Melee has more: scripted kick-back under frozen movers gains on two units (+3.5, +4.0; +1.8 over 24 cells), firing on one (+3.1). Decision: melee moved ahead of firing control in the roadmap.

Date: 2026-12-01 · Status: scoping (design document; no implementation; eval-only ceiling measurements done) — **melee has more headroom than firing: scripted kick-back under frozen movers gains on two units (Jenner +3.5, UrbanMech +4.0; +1.8 over 24 mirror cells), the best firing rule on one (Jenner +3.1); Princess's melee costs the RL side +4.0 (up to +14.8). Recommended: automatic RL melee first, then a learned-melee ceiling, then one phase-step design for both goals**
Git: megamek-gym `4365e0f` (master; clean worktree, compiled pathfinder); checkpoints of the
open-board retrain (trained on sim `e8a793b`: `cnn-mir-<unit>-<board>-sb1129__9401`,
`cnn-preta-hb-reach-sb1129__9501`, `cnn-hb-preta-reach-sb1129__9501`); no Java, no training

Future Goals 1 (firing control) and 2 (melee for the RL agent) in `CLAUDE.md`, scoped together
(user decision 2026-12-01): both add agent decisions after movement and share the action-space
and turn-structure design. This is ML-logic design: the document lays out options with evidence
and a recommendation; the decisions are the user's (last section).

## 1. What exists

### Firing

- The RL unit fires with Princess's fire control on its own side (`Game._fire_plan` →
  `firing.best_firing_plan`, a port of Java `FireControl.getBestFiringPlan`,
  FireControl.java:2358 / 2709; Java-exact since `054ebdd`, `test_val_fire_plan.py`). The plan
  picks the weapon set, torso twist and arm flip that maximise expected damage minus an overheat
  penalty (5 per point above capacity − heat + 5). `firing_strategy: naive | none` are the other
  scripted options.
- `firing_mode="agent_target"` (`config.py:135`) adds a per-destination target head to the move
  action (`MultiDiscrete[n_hexes, 6, MAX_OPPONENTS + 1]`; `agent.py:86-91 / 392-397`,
  `sim/env.py:359-386`, `decode_spatial_action`). The head is conditioned on the chosen hex and
  facing; 0 = hold fire, k = fire Princess's plan at opponent k. Its mask (`spatial_target_mask`)
  tests line of sight from the destination to the opponent's *current* hex, which is stale when
  the RL unit moves first. In 1v1 it is a fire / hold-fire bit chosen at move time. No test
  covers it and no run has used it (`docs/sim-status.md` row "RL agent firing control":
  Planned).
- Fire is declared in initiative order and resolved simultaneously (`_resolve_firing`,
  game_combat.py:236-356; Java TWPhaseEndManager FIRING).

### Melee

- Princess kicks and punches in the sim's physical phase (`_resolve_physical`,
  game_combat.py:357; `melee.select_best_physical` = Java
  `PhysicalCalculator.getBestPhysicalAttack`, PhysicalCalculator.java:320 / 418, kick score
  :660), exact on 180 real-Princess games (`test_princess_melee.py`); branch
  `physical-dice-replay` (59dd8b4, not merged) declares every physical attack before any
  resolves (Java `resolvePhysicalAttacks` / `preTreatPhysicalAttack`,
  TWGameManager.java:11402-11450, 28446) and replays kicks, punches and falls on Java's dice.
- The RL unit never attacks physically: sim (`_resolve_physical` loops over opponents only) and
  Java (`RLBotClient.calculatePhysicalTurn` returns null, RLBotClient.java:1453-1456).
- Princess's path ranker already prices an RL kick: her "enemy kick" and "flank kick" terms
  (`princess_physical.py`, BasicPathRanker.java:428-448, 209-224) assume the RL unit can kick
  her. So an RL side that kicks does not change her movement model; it makes her assumption true.
- Rules (Java): kick `KickAttackAction.toHit` (KickAttackAction.java:153-): both legs and hips
  working, no weapon fired from the kicking leg this turn (:227-231), target in the forward arc,
  elevation window; base piloting − 2, damage floor(tons / 5); a miss = the kicker's piloting
  roll ("missed a kick", TWGameManager.java:11944), a hit = the target's. Punch
  `PunchAttackAction.toHit` (:226): no weapon fired from that arm (:191-193), arm arc of the
  declared torso twist, no flipped arms; damage ceil(tons / 10). Physical attacks are declared
  after the firing phase resolves, so the attacker knows the fire's result (damage, a target that
  fell is prone: −2 to hit, full-body table).
- Sprint (`allow_sprint`, off): a movement type in the legal-move list (2× walk MP, +3 heat, no
  firing). It sits in the move action already; enabling it is a recipe switch, not an
  action-space change, but it removes the fire decision for that round.

### Reward

`DamageDelta` reads hit points, so kicks and punches count both ways already. The expected-damage
reward adds Princess's declared melee (`opp_melee_expected`, reward.py:762); an RL-side melee
term would need the same. `PronePenalty` already charges a fall (a missed kick's risk). Heat has
no reward term of its own (its cost arrives through shutdowns, ammo explosions and outcomes).

## 2. Evidence before this document

- Firing headroom ([2026-11-25](2026-11-25-firing-headroom.md)) and heat tolerance on every unit
  ([2026-11-28](2026-11-28-heat-tolerance-all-units.md)), scripted plan variants under frozen
  movers (`tools/analysis/fire_variants.py`): a firing *decision* exists for the Jenner (plans
  differ from the automatic one in 63–91 % of its firing phases), the Hunchback (8–77 %), the
  Trebuchet (heat) and ammunition users; none for the Preta, Locust, UrbanMech on heat (≤ 1.5 %).
  The only fixed rule above threshold: Jenner `cool` (penalty from capacity − heat), +3.7 ± 1.2
  pooled on the retrained movers (stale movers +7.7). Every other unit flat; `neutral` −14.5 on
  the Jenner (interior optimum). A per-decision search over five rules was underpowered (SE 4–5)
  and no better than the best fixed rule.
- Jenner vs Jenner Woodland (2026-11-30, session probe, 2,000 games, checkpoint
  `cnn-mir-jenner-woodland-sb1129__9401`): Princess's kicks decide about half the agent's losses;
  with her physical attacks switched off the same policy goes 75.4 / 22.7 / 2.0 → 87.7 / 10.8 /
  1.6 W / L / D. On Desert Mountain 2 the effect is small (loss 37.0 → 34.3 %).

## 3. Ceiling measurements (this document)

**Question.** With the movement policy frozen, how much would the RL side gain from (a) attacking
physically when Princess's own physical choice would, (b) a cooler heat rule (the one firing rule
with a measured gain), (c) both; and how much do Princess's physical attacks cost it today?

**Instrument.** A scratch probe (session scratchpad `fire-melee-scope/melee_probe.py`; checked in
on branch `batch-1201` as `tools/analysis/melee_variants.py` with `tests/test_melee_variants.py`,
where the phase declares and resolves through `melee.declare_physical_attack` /
`resolve_declared_attack` of the merged `physical-dice-replay` instead of the probe's frozen to-hit
and damage patches -- the same rule; the numbers below are the probe's) on top of `fire_variants.py`: it replaces `CombatPhaseMixin._resolve_physical` (and wraps
`_resolve_firing` to keep the RL unit's firing result) and plays the same seeded greedy games of
each checkpoint (env seeds 1000–1499, 500 games per arm, paired by seed). Arms:

| Arm | RL unit's fire | Physical phase |
|---|---|---|
| `base` | automatic plan | Princess attacks, the RL unit never does (the sim today) |
| `rlphys` | automatic plan | + the RL unit makes Princess's physical choice (`select_best_physical` with its own fired arms, twist and flip) whenever it has one |
| `nophys` | automatic plan | nobody attacks physically (diagnostic: what Princess's melee costs this mover) |
| `cool` | `fire_variants` `cool` (penalty from capacity − heat) | as `base` (Jenner only) |
| `coolphys` | `cool` | as `rlphys` (Jenner only) |

Both physical attacks are declared on the state the phase starts with (to-hit numbers and damage
frozen, as Java's `preTreatPhysicalAttack` and branch `physical-dice-replay`) and resolved in the
phase's turn order (initiative loser first); pending piloting rolls after. `base` reproduces the
unpatched game seed for seed (checked on 15 games); `select_best_physical` draws no dice, so the
RL unit's *opportunities* are counted in every arm without changing the game. Checkpoints: the
24 open-board mirror cells (`sb1129__9401`) and both Preta / Hunchback reach cells
(`sb1129__9501`); 41,000 games, workstation, 6 processes, about 75 minutes.

Decision thresholds as the firing-headroom entry: per cell T = max(3.0, 2 × SE); per unit (four
open boards pooled, 2,000 paired games) T_u = max(2.0, 2 × SE).

### A. Per cell (ΔW = paired win difference against `base`, points ± SE)

| Cell | `base` W / L / D | `rlphys` ΔW | ΔW−L | `nophys` ΔW | ΔW−L | adjacent rounds / game | RL attack available / game (kick share) | Princess attacks / game | her physical damage / game | RL physical damage / game (`rlphys`) | `cool` ΔW | `coolphys` ΔW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jenner Woodland | 76.2 / 21.4 / 2.4 | +2.0 ± 1.8 | +4.0 ± 3.6 | +10.2 ± 2.1 | +20.2 ± 4.0 | 4.22 | 1.15 (93) | 1.84 | 6.3 | 3.5 | +0.2 ± 2.6 | +1.0 ± 2.7 |
| Jenner Desert Mountain 2 | 62.0 / 34.2 / 3.8 | +2.0 ± 1.1 | +3.4 ± 2.1 | +2.4 ± 1.4 | +4.2 ± 2.7 | 1.12 | 0.24 (98) | 0.55 | 1.9 | 0.7 | +4.2 ± 3.0 | +3.6 ± 3.0 |
| Jenner Grasslands N/S | 67.0 / 30.4 / 2.6 | +5.8 ± 1.7 | +10.8 ± 3.3 | +4.0 ± 1.8 | +8.6 ± 3.6 | 2.03 | 0.75 (98) | 1.19 | 3.6 | 3.0 | +5.6 ± 2.8 | +8.6 ± 2.8 |
| Jenner Grasslands E/W | 68.6 / 30.2 / 1.2 | +4.2 ± 2.1 | +9.0 ± 4.2 | +9.2 ± 2.0 | +20.0 ± 4.0 | 2.41 | 1.41 (99) | 1.41 | 5.1 | 5.8 | +2.6 ± 2.8 | +8.2 ± 2.8 |
| Hunchback Woodland | 78.2 / 19.0 / 2.8 | +3.6 ± 1.1 | +6.0 ± 2.1 | +3.0 ± 1.3 | +5.8 ± 2.5 | 1.52 | 0.57 (97) | 0.50 | 3.1 | 4.1 | — | — |
| Hunchback Desert Mountain 2 | 55.6 / 18.6 / 25.8 | +0.2 ± 0.2 | +0.2 ± 0.4 | +0.0 ± 0.0 | −0.2 ± 0.2 | 0.33 | 0.01 (100) | 0.01 | 0.1 | 0.1 | — | — |
| Hunchback Grasslands N/S | 78.2 / 18.0 / 3.8 | +1.4 ± 1.3 | +1.8 ± 2.4 | +3.6 ± 1.3 | +5.8 ± 2.6 | 1.45 | 0.73 (96) | 0.90 | 6.2 | 5.8 | — | — |
| Hunchback Grasslands E/W | 82.4 / 15.4 / 2.2 | +1.4 ± 1.4 | +2.0 ± 2.7 | +2.6 ± 1.6 | +3.6 ± 3.0 | 1.61 | 0.75 (98) | 0.97 | 6.7 | 6.4 | — | — |
| Trebuchet Woodland | 85.0 / 14.0 / 1.0 | +1.4 ± 0.9 | +2.8 ± 1.8 | +1.4 ± 1.1 | +3.4 ± 2.2 | 1.01 | 0.28 (100) | 0.46 | 2.8 | 2.4 | — | — |
| Trebuchet Desert Mountain 2 | 74.4 / 19.0 / 6.6 | −0.2 ± 0.3 | −0.4 ± 0.7 | +0.0 ± 0.4 | −0.2 ± 0.8 | 0.20 | 0.02 (100) | 0.05 | 0.4 | 0.2 | — | — |
| Trebuchet Grasslands N/S | 80.4 / 17.2 / 2.4 | +1.8 ± 1.0 | +3.4 ± 1.9 | +3.8 ± 1.6 | +8.0 ± 3.0 | 1.19 | 0.37 (100) | 0.75 | 4.9 | 3.1 | — | — |
| Trebuchet Grasslands E/W | 84.0 / 13.2 / 2.8 | +3.4 ± 1.1 | +6.4 ± 2.0 | +3.4 ± 1.5 | +7.2 ± 2.7 | 1.18 | 0.53 (100) | 0.67 | 4.5 | 4.6 | — | — |
| Preta Woodland | 79.6 / 17.0 / 3.4 | +0.4 ± 1.7 | +2.0 ± 3.1 | +5.0 ± 1.9 | +10.4 ± 3.5 | 1.45 | 0.72 (23) | 1.36 | 6.7 | 2.0 | — | — |
| Preta Desert Mountain 2 | 64.8 / 16.8 / 18.4 | −0.2 ± 0.5 | −0.6 ± 1.0 | +0.2 ± 0.8 | +0.4 ± 1.3 | 5.23 | 0.05 (48) | 0.12 | 0.9 | 0.2 | — | — |
| Preta Grasslands N/S | 80.0 / 16.8 / 3.2 | +1.0 ± 1.3 | +2.8 ± 2.5 | +2.6 ± 1.6 | +7.8 ± 3.0 | 1.09 | 0.50 (25) | 1.01 | 5.8 | 1.5 | — | — |
| Preta Grasslands E/W | 83.2 / 13.4 / 3.4 | −0.4 ± 1.4 | −0.8 ± 2.7 | +4.6 ± 1.5 | +9.0 ± 2.7 | 1.01 | 0.52 (25) | 0.96 | 5.3 | 1.6 | — | — |
| Locust Woodland | 75.2 / 23.6 / 1.2 | +0.0 ± 1.9 | −0.6 ± 3.8 | +14.8 ± 2.3 | +29.0 ± 4.5 | 5.43 | 1.23 (95) | 3.91 | 8.5 | 2.6 | — | — |
| Locust Desert Mountain 2 | 57.6 / 13.8 / 28.6 | −1.0 ± 1.0 | −1.0 ± 1.5 | −0.6 ± 1.0 | −0.6 ± 1.7 | 2.92 | 0.13 (100) | 0.20 | 0.5 | 0.3 | — | — |
| Locust Grasslands N/S | 81.0 / 16.6 / 2.4 | +1.4 ± 1.9 | +2.0 ± 3.6 | +7.2 ± 2.0 | +15.2 ± 3.7 | 4.39 | 1.83 (100) | 2.76 | 4.3 | 4.1 | — | — |
| Locust Grasslands E/W | 83.8 / 14.0 / 2.2 | −0.4 ± 1.9 | −1.6 ± 3.6 | +4.8 ± 2.0 | +9.8 ± 3.7 | 4.48 | 1.79 (100) | 2.54 | 3.9 | 3.6 | — | — |
| UrbanMech Woodland | 72.6 / 20.8 / 6.6 | +4.8 ± 1.7 | +8.0 ± 3.1 | +8.0 ± 2.0 | +19.2 ± 3.4 | 3.56 | 1.06 (74) | 2.18 | 7.3 | 3.2 | — | — |
| UrbanMech Desert Mountain 2 | 48.6 / 14.8 / 36.6 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | 1.17 | 0.00 (100) | 0.00 | 0.0 | 0.0 | — | — |
| UrbanMech Grasslands N/S | 67.6 / 17.2 / 15.2 | +5.6 ± 1.4 | +7.2 ± 2.2 | +3.8 ± 1.6 | +10.8 ± 2.5 | 2.74 | 1.07 (86) | 1.67 | 5.3 | 3.3 | — | — |
| UrbanMech Grasslands E/W | 72.2 / 18.2 / 9.6 | +5.6 ± 1.5 | +7.8 ± 2.4 | +2.8 ± 1.6 | +10.6 ± 2.7 | 2.94 | 1.30 (72) | 1.94 | 6.3 | 3.7 | — | — |
| Preta vs Hunchback, Woodland (reach 9501) | 80.8 / 10.0 / 9.2 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.4 ± 0.3 | 0.03 | 0.00 (0) | 0.03 | 0.2 | 0.0 | — | — |
| Hunchback vs Preta, Woodland (reach 9501) | 95.8 / 3.0 / 1.2 | +1.8 ± 0.7 | +2.8 ± 1.1 | +3.4 ± 0.8 | +6.0 ± 1.5 | 2.51 | 1.02 (88) | 1.39 | 6.7 | 7.3 | — | — |

### B. Per unit, four open boards pooled (2,000 paired games)

| Unit | `rlphys` ΔW | ΔW−L | `nophys` ΔW | ΔW−L | `cool` ΔW | `coolphys` ΔW | adjacent share of rounds | RL attack available / adjacent round | Princess attacks / adjacent round | RL hit rate (`rlphys`) |
|---|---|---|---|---|---|---|---|---|---|---|
| Jenner | **+3.5 ± 0.9** | +6.8 ± 1.7 | +6.5 ± 0.9 | +13.2 ± 1.8 | **+3.1 ± 1.4** | **+5.3 ± 1.4** | 19 % | 0.36 | 0.51 | 0.60 |
| Hunchback | +1.7 ± 0.6 | +2.5 ± 1.1 | +2.3 ± 0.6 | +3.8 ± 1.2 | — | — | 11 % | 0.42 | 0.49 | 0.92 |
| Trebuchet | +1.6 ± 0.4 | +3.0 ± 0.8 | +2.1 ± 0.6 | +4.6 ± 1.2 | — | — | 11 % | 0.34 | 0.54 | 0.88 |
| Preta | +0.2 ± 0.6 | +0.9 ± 1.2 | +3.1 ± 0.7 | +6.9 ± 1.4 | — | — | 11 % | 0.21 | 0.39 | 0.45 |
| Locust | +0.0 ± 0.9 | −0.3 ± 1.6 | +6.6 ± 1.0 | +13.4 ± 1.8 | — | — | 22 % | 0.29 | 0.55 | 0.59 |
| UrbanMech | **+4.0 ± 0.7** | +5.8 ± 1.1 | +3.6 ± 0.8 | +10.2 ± 1.3 | — | — | 15 % | 0.33 | 0.56 | 0.70 |
| all 24 mirror cells | +1.8 ± 0.3 | | +4.0 ± 0.3 | | | | | | | |

(`cool` / `coolphys` were played on the Jenner only: the heat-tolerance entry found no plan change
on heat for the Preta, Locust, UrbanMech and no gain for the Hunchback / Trebuchet.)

### C. Reading

- **Melee, scripted, frozen mover: two units gain.** Kicking back when Princess's rule would wins
  +3.5 (Jenner) and +4.0 (UrbanMech) pooled, both above T_u; Hunchback and Trebuchet +1.6–1.7
  (positive on 7 of 8 cells, under T_u = 2); Preta and Locust zero. Across all 24 mirror cells
  +1.8 ± 0.3. The best cells: Jenner Grasslands +5.8, UrbanMech Grasslands N/S and E/W +5.6,
  UrbanMech Woodland +4.8. Desert Mountain 2 cells are flat for every unit (units rarely end
  adjacent on its hills, or the elevation window forbids the kick).
- **Firing, scripted, same movers: one unit gains.** Jenner `cool` +3.1 ± 1.4 on these movers
  (pooled; the sb1125 movers gave +3.7 ± 1.2), just above T_u = 2.8; spread −0.2 … +5.6 by board.
  The two add up less than linearly (`coolphys` +5.3 against +3.5 and +3.1).
- **Princess's melee costs every unit.** Switching all physical attacks off is worth +4.0 wins over
  all mirror cells, up to +14.8 (Locust Woodland), +10.2 (Jenner Woodland, the earlier 2,000-game
  probe's +12.3), +9.2 (Jenner Grasslands E/W). `nophys` is not something the agent can choose; it
  sizes the asymmetry: in a mirror she attacks in 0.39–0.56 of the adjacent rounds, while the RL
  unit *could* attack in only 0.21–0.42 of them (it ends adjacent with her outside its forward
  arc: her path ranker scores her own kick and the RL unit's, `princess_physical.py`; the frozen
  mover was trained with no melee of its own and never learned to face for a kick). The Locust
  is the clearest case: adjacent in 22 % of rounds, kicked 3.9 times a game on Woodland, and its
  own scripted kicks (4 damage) gain nothing.
- **So the melee headroom is above the scripted arm.** `rlphys` is a lower bound in two ways: the
  mover is not trained to seek or shape adjacency, and the rule is Princess's (which skips the
  Preta's kick in three quarters of its chances for punches it lands 45 % of the time). A mover
  co-trained with RL melee could close part of the `nophys` asymmetry (+4 over all cells, +6.5
  Jenner, +6.6 Locust) on top. No comparable lever is visible on the fire side: plans differ
  from the automatic one mainly on heat, and only the Jenner gains.
- **Cross-pairings.** Preta vs Hunchback (Preta side): no adjacency at all (0.03 rounds a game),
  nothing to gain from either. Hunchback vs Preta (Hunchback side): +1.8 ± 0.7 (`rlphys`), +3.4
  (`nophys`), at a 95.8 % base.

What these numbers do not say: the scripted arms keep a mover trained without them, so they are
lower bounds for a co-trained policy; and a learned per-state choice (when to kick at bad odds,
which plan to fire) is not measured here (the firing search of 2026-11-25 was underpowered; the
BACKLOG row "Powered firing search" is still open).


## 4. Action-space options

The agent acts once per round today, at its movement turn. When it lost initiative it moves
first, without the enemy's move; firing and physical attacks always come after both units moved,
and physical attacks after the fire resolved. Where a decision is taken therefore decides what it
can know.

| Option | What the agent chooses | When | Pros | Cons |
|---|---|---|---|---|
| **A. Factored heads on the move action** (the `agent_target` pattern) | a small per-destination head: a heat-tolerance level (e.g. cool / Princess / hot), and a melee intent (none / kick if able / punch if able); Princess's plan and physical choice execute it | move time, conditioned on hex + facing | one step per round: no change to the round loop, trainer, GAE, oracle, inspector, game-hash tooling; small (the `agent_target` head is the template); log-prob = sum over heads | when the agent moves first (about half the rounds) the enemy's end hex, the fire's line of sight and kick legality are unknown: the mask can only be "intent", and the decision cannot use the fire's result for melee |
| **B. Separate phase steps** (move → fire → physical) | fire step: the weapon set / twist / flip (or a choice among plan candidates); physical step: none / left or right punch / both / left or right kick, masked by legality | each in its own phase, on the full state | correct information (enemy's move, the fire's result); exact masks; the natural shape for self-play (each side declares in its turn, simultaneous resolution), for 1 vs N (target per attack) and for the lance (per-unit turns); steps with no choice are skipped (no legal physical attack = no physical step) | the largest change: `Game.step` split into resumable phases, a phase flag and per-phase features in the observation, per-phase heads, rollout buffers with mixed step types; discounting per round rather than per step; `time_cost` per round; damage credited to the phase that caused it; oracle / search / inspector / `game_hash` / outcome-parity tooling assume one step per round; more steps per game (fewer when skipped) |
| **C. B with candidate actions** (recommended shape for B) | fire step: one of K plans that Princess's fire control generates (heat-tolerance levels, hold ammunition, hold fire); physical step: the six physical options | as B | B's information with a tiny action space; reuses `best_firing_plan`; weapon-level choice can come later (per-weapon Bernoulli + twist / flip heads) without changing the turn structure | as B's turn-structure cost; the candidates bound what can be learned (no weapon subset Princess's search would not produce) |

Fire ↔ melee interaction (all options): a weapon fired from an arm forbids that arm's punch
(PunchAttackAction.java:191-193), a weapon fired from a leg forbids that leg's kick (none of the six
units mounts a leg weapon), the torso twist chosen for fire fixes the punch arcs, flipped arms
forbid punches. Kicks are independent of the fire decision for every supported unit. Under B / C
the physical step's mask reads what fired, so the two decisions compose; under A a joint head
would have to reason about it blind. Sprint (Future Goal 3) is a move-type choice: it removes the
fire step for the round (B / C skip it; A masks the fire head).

Observation additions (rules facts only, per the design rule; nothing from Princess's procedure):
for the fire step, per weapon its to-hit number, damage, heat and ammunition left (today only
summarised in the 121 base features), the enemy's armor and internal structure per location, own
heat and capacity, twist / flip options; for the physical step, each option's legality and to-hit
number (own and the enemy's against us: rules), the enemy's prone state and the fire's result.
At move time (A, and useful under B too): a per-destination "adjacent to a hex the enemy can
reach" plane and the kick to-hit from it would extend the enemy-reach block
(`enemy_reach_channels`, which already gives where the enemy *can* be). A model of what Princess
*will* do (her reply oracle) stays off by default, as for movement.

Reward: no new term is needed for actual-damage training (`DamageDelta` already counts physical
damage). Under B / C, per-step rewards should be credited to the phase that produced them and
discounted per round. The expected-damage mode needs an RL melee term to mirror
`opp_melee_expected`. A heat penalty is not proposed: the measured Jenner optimum is interior
(both too hot and too cool lose), which an outcome-based reward finds and a shaping term biases.

Self-play (Future Goal 4): every option must be playable by both sides with a perspective flip.
A is (both sides' heads at their own move); B / C fit better: firing and physical declarations
are simultaneous in resolution, so both sides' fire / physical steps can be collected on the same
state and resolved together, without the alternating-turn machinery movement needs. The sim's
opponent side would then take the same fire / physical actions (Princess's plan as one policy
among others).

## 5. Implementation cost

| Piece | A (heads at move time) | B / C (phase steps) |
|---|---|---|
| Sim (`game.py`, `game_combat.py`) | RL plan with a heat-tolerance argument (`best_firing_plan` already takes the inputs `fire_variants.py` patches); RL physical attack declared with Princess's (rebase on `physical-dice-replay` for declare-then-resolve) | the same, plus `Game.step` split into move / fire / physical entry points with the round state carried between them, `clone` across a paused phase |
| Env / agent | one or two heads like `target_head`, masks, decode; ~1–2 days with tests | phase flag, per-phase observation block and heads, action union with phase masks; ~1 week |
| Trainer | none (log-prob sums the heads) | step types in the buffer, per-round discount, `time_cost` per round; ~2–3 days |
| Tooling | `encode_game` / oracle unchanged in shape; inspector shows two more heads | oracle, search, training inspector, `eval.py`, `game_hash.py`, outcome-parity scripted policies; ~3–5 days |
| Java validation | none needed for training (sim-first); the RL side's physical attack uses Princess's validated rules. For cross-validation of an RL kick: `RLBotClient.calculatePhysicalTurn` (RLBotClient.java:1453) answering from the bridge, ~1 day | same |

## 6. Risks

- **Small headroom on the firing side.** The measured fire gain is one unit (Jenner, a heat
  rule) of +3 to +4 wins on the retrained movers (+7.7 on stale ones); the rest flat. A full firing action space could cost weeks for a gain
  that a fixed RL-side heat rule already captures most of (BACKLOG "Jenner co-trained with
  RL-side `cool` heat rule").
- **Melee is rare and tactical.** Adjacent rounds are 11–22 % of all rounds
  (section 3), so the physical head sees few samples; a co-trained mover may learn to seek
  adjacency (where kicks pay) or avoid it. The scripted arms measure only the frozen mover's
  adjacency.
- **Falls.** A missed kick is a piloting roll for the kicker; Princess's kick score already
  subtracts it. A learned policy can learn to kick at bad odds; the prone penalty and outcomes
  are its only teachers.
- **Scoreboard.** Any new action changes the recipe: a new BASELINES column, and the frozen
  checkpoints stop being comparable.
- **Java parity.** The parity gate's scripted policies never attack physically; an RL side that
  kicks is checked only through the shared melee rules until the bridge answers its physical turn.
- **Turn-structure change (B / C)** touches every tool that assumes one step per round; a bug
  there corrupts training silently. The game-hash gate covers the sim, not the trainer.

## 7. Recommended order and first steps

**Headroom.** Melee has more than firing on the measured evidence. Scripted, under frozen movers,
kicking back the way Princess's rule would gains on two units (Jenner +3.5 ± 0.9, UrbanMech +4.0 ±
0.7; +1.8 ± 0.3 over all 24 mirror cells) where the best firing rule gains on one (Jenner `cool`
+3.1 ± 1.4); and Princess's physical attacks cost the RL side +4.0 wins over all mirror cells (up
to +14.8 on Locust Woodland) through an asymmetry — she attacks in about half the adjacent rounds,
the RL unit could in a third — that only a melee-capable, co-trained mover can work on. Firing's
measured lever stays a heat rule on one unit. Neither goal shows a large scripted gain on Desert
Mountain 2 or for the Preta.

**Recommended order (for the user to decide; it reverses the 2026-11-28 order of items 1 and 2):**

1. **Automatic RL melee** (no new action): the RL unit makes Princess's physical choice, as it
   already fires Princess's plan. A sim switch (`rl_physical: princess | none`, default `none`
   until measured), built on the `physical-dice-replay` branch (declare-then-resolve) after it is
   merged; tests: the RL attack uses the same melee rules Princess's validated attacks use, base
   unchanged when off (game-hash gate), simultaneous declaration with two attackers. Then a
   co-trained arm on the cells with the largest asymmetry (Jenner Woodland / Grasslands E/W,
   Locust Woodland / Grasslands N/S, UrbanMech Woodland / Grasslands N/S; two seeds, 3M, box):
   prediction +3 to +8 over `base` (above the frozen `rlphys` arm, because the mover learns to
   face and close for the kick). Implementation ~1 day; it also makes Princess's path ranker's
   "enemy kick" term true of the RL side.
2. **Learned-melee ceiling, eval-only, before any action space:** a per-decision rollout search
   over the RL unit's legal physical options (none, each punch, both, each kick) against
   Princess's choice, under the frozen movers and with `rlphys` as the baseline (48 rollouts, as
   the powered firing search). If it beats the automatic rule by more than its threshold, the
   physical decision is worth learning; if not, step 1 is the melee goal's substance and the
   learned action can wait for self-play.
3. **Turn structure, one design for both goals:** phase steps with candidate actions (option C):
   a physical step (six options + none, taken only when an attack is legal) first, then a fire
   step on the same machinery (K plans from Princess's fire control at different heat tolerances
   plus hold fire; weapon-level heads later). Option A (heads on the move action) is the cheap
   fallback if the user prefers no turn-structure work before self-play; it cannot see the
   enemy's move in the rounds the agent moves first, nor the fire's result for melee.
4. **Firing stays as rows:** the Jenner heat rule (co-trained `cool`, existing row) and the
   powered firing search (existing row) decide whether firing needs more than a per-unit heat
   knob; weapon-level firing after the phase-step machinery exists.
5. Sprint (Future Goal 3) is a move-type switch already in the sim; evaluate it with the first
   co-trained melee recipe (it removes fire for the round; closing for a kick is where it pays).

First steps: (a) merge `physical-dice-replay` (independent of this document); (b) the BACKLOG
rows below, in their order.

## 8. Decisions needed from the user

1. **Order:** melee before firing control (this document's recommendation, reversing the
   2026-11-28 order of Future Goals 1 and 2), or keep firing first.
2. **Automatic RL melee as an intermediate recipe:** is the RL side using Princess's physical rule
   (as it uses her fire control) acceptable as the first melee step? It changes the training game
   (a new BASELINES column if adopted) and is not a learned decision.
3. **Turn structure:** phase steps after movement (B / C: correct information, the shape self-play
   and the lance need, ~2 weeks with tooling) or factored heads on the move action (A: ~2 days, no
   enemy move or fire result in the decision).
4. **Fire action granularity** when it comes: candidate plans (heat levels, hold ammunition, hold
   fire) or weapon-level selection with twist / flip heads.
5. **Java side:** grow `RLBotClient.calculatePhysicalTurn` (RLBotClient.java:1453) now, so an RL
   kick can be cross-validated and the parity gate gets a melee policy, or keep melee sim-only
   until a learned action exists.
6. Whether the scratch probe used here should be checked in as a tool (`tools/analysis/
   melee_variants.py`, with tests) for the follow-up arms. *Decided 2026-12-01: checked in on
   `batch-1201`.*

**Decided by the user 2026-12-01 (recorded 2026-12-02, BACKLOG decisions paragraph item 11):** (1) melee before
firing control; (2) automatic RL melee on Princess's rule may be tried as a comparison arm, but the user expects to
go straight to the learned choice; (3) for melee, a separate decision step after movement (the choice to melee),
not heads on the move action. Still open: (4) the firing-plan format; (5) RL physical attacks in the Java bridge now
or sim-only.

## Proposed BACKLOG rows

Added to [BACKLOG.md](DIRECTIONS.md) after the firing rows (status *proposed*):

- **Automatic RL melee (`rl_physical: princess`)**
- **Learned-melee ceiling: rollout search over physical options (eval-only)**
- **Phase-step turn structure for fire and physical decisions (design walkthrough)**
