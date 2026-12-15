# Princess's physical attacks and her one-leg stand, sim vs Java: decomposition and size

> **Bottom line** — *Princess's physical-attack rate and one-leg stand, sim vs Java* · kind `diagnostic` · verdict `measured`
> **Q:** Why does the sim's Princess make only 0.51-0.90 of Java's physical attacks per Woodland game, and what is it worth?
> **A:** Fewer attacks per adjacent round, not fewer such rounds: her score credits a kick from any facing, so she ends beside her target 13-26 % vs Java 2-7 %. Porting Java's arc rule moves cells 3-6 points: a pre-retrain fix.

Date: 2026-11-25 · Status: concluded 2026-11-25 — **the shortfall is fewer attacks per adjacent round, not fewer adjacent rounds: a prone target at to-hit ≤ 2 was never kicked (fixed meanwhile in `15e7c41`, ≤ 2 win points) and Princess ends beside her target 3–5× as often as Java's because her path score credits her kick for any facing (2–6 win points toward Java in the Preta / Locust / Jenner cells: a pre-retrain fix); the one-leg stand is ≤ 2 points and covered by the tie-break port `33eb912`; the stored Java Hunchback / Preta cells did not reproduce (+12 / +9 points in a fresh collection)**
Git: megamek-gym `354dde1`, `bfadbcf`, `33eb912` (sim, clean worktrees), megamek `81194c0c13` (new Java collection; stored Java records: `d395ccd52c`)

## Hypothesis

Two BACKLOG rows filed by [the leg-rule removal](2026-11-25-leg-rule-removal.md):

- **(a) Physical-attack rate.** In every Woodland mirror of the outcome-parity reading (scripted RL
  side against Princess) the sim's Princess makes fewer physical attacks per game than Java's: 0.51
  (UrbanMech, 1.81 vs 3.52) to 0.90 (Hunchback) of Java's rate.
- **(b) One-leg stand.** The sim's Princess on one leg never stands (an exact rank tie Java breaks on
  `RankedPath.hashCode`, the sim on list order with "stay" first); Java's stood in 16 of 18 logged
  decisions.

Question: is (a) fewer rounds adjacent, fewer attacks declared when adjacent, or attacks Java allows
and the sim does not — and how many win points is each of (a) and (b) worth in the parity reading
(sim RL wins +1 to +14 points above Java against Princess after `92b0685`)?

First reading, from the stored records before anything is run (`runs/outcome_parity/leg-removal-after/`,
Java 150 / sim 600 games per cell; adjacent = post-movement distance 1, the per-round
`fire_range` column of the trace rows): **the sim is adjacent more often, not less** (Trebuchet 2.67
vs 1.76 rounds per game, UrbanMech 4.83 vs 3.75, every cell higher — the stand-off row's "fights
closer"), and **attacks per adjacent round are about half of Java's** (sim 0.38–0.66, Java 0.79–1.01).
So the shortfall is in the physical phase itself. Two parts are expected:

1. **Counting**: Java's roll log has one record per arm (`TWGameManager` logs `punch_left` /
   `punch_right` per `PunchAttackAction`; Princess's `PUNCH_BOTH` is two actions), the sim's
   `physical_results` one record for a double punch. Not a rule gap; corrected before anything else
   is read.
2. **Eligibility**: Java's punch is legal in the arm's arc, which follows the torso twist and covers
   the side arc (`PunchAttackAction.toHit` → `Compute.isInArc` on the arm location), the sim's
   `melee.can_punch` uses the forward arc of the leg facing. Predicted to be the main rule gap for
   arm-punching units after a twist. Others to check: kick arc, prone target elevation (the sim
   allows more there, row "Physical attacks on a prone target"), arms that fired.

Predicted: after the counting correction the per-adjacent-round rate is still ≥ 20 % below Java's in
at least four cells; the larger part is an eligibility rule; its win-point size is under 3 points in
every cell except possibly the UrbanMech (an AC/10 that runs dry; kicks finish it). (b) is worth
under 1 point in every cell (legged Princess games are a small share: she loses a leg in a minority
of games, and a stood-up one-legged unit still has 1 MP).

## Decision rule (fixed before any sim run)

Each cause is sized as the change in the sim's RL win share when the sim is given Java's behaviour
for that cause by a scratch patch (tool-level monkeypatch, no edit under `megamek_gym/`), 600 sim
games per Woodland mirror on the same seeds as the unpatched arm (paired by seed), scripted policy
of `tools/validation/outcome_parity.py`.

- **Pre-retrain fix**: a cause that is a contained rule gap (a named Java rule the sim does not have
  or has differently, a fix in one or two sim functions) **and** moves the RL win share by
  **≥ 3 win points toward Java in at least one cell with paired |z| ≥ 2**.
- **Row, not a fix**: a contained cause below that size; any diffuse cause (Princess's path choice,
  stand-off) whatever its size — it belongs with the stand-off row.
- (b) is sized the same way (stand on an exact tie instead of stay) and judged by the same threshold;
  it is a Princess decision rule, so even above threshold it goes to the user as a decision, with the
  size.
- Causes are not chased below the threshold; they are listed.

## Setup

- Workstation, ≤ 4 processes; Java on ports 18000+; main `../megamek` used, not edited.
- Sim: clean worktree at `354dde1` (scratchpad), the main checkout's interpreter.
- Scratch scripts (scratchpad, not committed): a reader over the stored records; an instrumented sim
  runner (per adjacent round: Princess state, eligibility per limb, attack chosen); a Java lane
  runner reusing `outcome_parity.JavaLane` with per-round physical-attack records.

## Runs

All scripted policy against Princess, Woodland mirrors, 40-round cap, the outcome-parity cell setup.

- **Java, new collection** (megamek `81194c0c13`, the main checkout's compiled classes; tool code from
  the `354dde1` worktree; persistent JVM, 4 lanes, ports 18100–18199 / 18300–18339; forced
  withdrawal off): 150 games per cell, seeds 0–149, plus seeds 150–299 for the Hunchback and Preta.
  Every observation's `roll_log.physical_attacks`, `firing_report` entity states and units captured
  (scratch runner wrapping `outcome_parity.JavaLane`; no tool edit). 2 bridge retries, replayed.
- **Sim**, 600 games per cell on seeds 0–599, paired by seed: worktree at `354dde1` (arms `base`,
  `tn`, `tn+elev`, `punch`, `tie`, `all`); worktree at `bfadbcf` = master after `15e7c41`, the melee
  level-rule / to-hit ≤ 2 fix (arms `base`, `punch`, `tie`, `punch+tie`, `kickarc`, `kickarc+punch`,
  `kickarc+punch+tie`); worktree at `33eb912`, the tie-break port that landed during this run (arms
  `base`, `kickarc`). The `354dde1` base reproduces the stored `leg-removal-after` sim records game
  for game (40 of 40 checked: outcome, length, roll counts).
- Scratch patches (monkeypatches in the runner, nothing under `megamek_gym/` edited):
  `tn` = Java's `Compute.oddsAbove` (TN ≤ 2 → 100 %) in Princess's choice; `elev` = Java's
  elevation / prone-target rules; `punch` = Java's punch legality (arm arc ARC_LEFT_ARM /
  ARC_RIGHT_ARM on the torso-twisted facing, a missing lower arm allowed at +2 / +1 hand and half
  damage, `PunchAttackAction.java:247-251, 285, 303-330, 449-455`) plus `elev`; `tie` = a prone
  Princess takes a stand move on an exact score tie with "stay"; `kickarc` = Princess's path score
  credits her own kick only when the target is in the kick arc of the path's end facing and she
  ends standing (Java `BasicPathRanker.calculateMyKickDamagePotential`, `BasicPathRanker.java:511-529`;
  the sim credits the full kick at range ≤ 1 for any facing, `princess.py:326` at `33eb912`). The
  `kickarc` patch is partial: Java also scores the kick as damage × P(hit) and drops it at
  P ≤ 0.5; the patch keeps the sim's full damage.

## Results

### A. Decomposition (per adjacent round = post-movement distance 1, both units alive)

Limb attacks count each arm of a double punch (Java's roll log does; the sim's record counts it
once — immaterial here: the sim's Princess almost never punches). Java's adjacency comes from the
firing report, so it also counts rounds in which a unit died in the firing phase, and its "Princess
prone" is her state at the firing report (before end-of-phase falls): both bias Java's shares down a
little.

| unit | backend | adj rounds / game | limb attacks / game | attack share of adj rounds | no attack: target side / rear hex | no attack: Princess prone | no attack: prone target, TN < 2 |
|---|---|---|---|---|---|---|---|
| Trebuchet | Java | 1.83 | 1.24 | 0.66 | 0.07 | 0.03 | — |
| | sim `354dde1` | 1.97 | 1.16 | 0.59 | 0.20 | 0.15 | 0.06 |
| | sim `bfadbcf` | 1.98 | 1.17 | 0.59 | 0.21 | 0.15 | 0 |
| Hunchback | Java (300) | 1.81 | 1.21 | 0.61 | 0.03 | 0.06 | — |
| | sim `354dde1` | 2.39 | 1.33 | 0.56 | 0.13 | 0.20 | 0.12 |
| | sim `bfadbcf` | 2.30 | 1.36 | 0.59 | 0.13 | 0.19 | 0 |
| Preta | Java (300) | 6.52 | 6.02 | 0.88 | 0.02 | 0.01 | — |
| | sim `354dde1` | 7.49 | 5.35 | 0.71 | 0.26 | 0.02 | 0 |
| | sim `bfadbcf` | 7.52 | 5.22 | 0.69 | 0.26 | 0.03 | 0 |
| Jenner | Java | 3.46 | 2.90 | 0.79 | 0.04 | 0.04 | — |
| | sim `354dde1` | 3.91 | 2.17 | 0.55 | 0.19 | 0.11 | 0.13 |
| | sim `bfadbcf` | 3.84 | 2.33 | 0.61 | 0.20 | 0.12 | 0 |
| Locust | Java | 6.31 | 5.60 | 0.85 | 0.05 | 0.01 | — |
| | sim `354dde1` | 6.75 | 3.63 | 0.54 | 0.26 | 0.06 | 0.15 |
| | sim `bfadbcf` | 6.60 | 4.15 | 0.63 | 0.26 | 0.06 | 0 |
| UrbanMech | Java | 3.31 | 2.93 | 0.83 | 0.04 | 0.04 | — |
| | sim `354dde1` | 4.33 | 1.81 | 0.42 | 0.18 | 0.11 | 0.29 |
| | sim `bfadbcf` | 3.79 | 2.21 | 0.58 | 0.22 | 0.11 | 0 |

1. **Not fewer adjacent rounds**: the sim is adjacent 1.04–1.31× as often as Java in every cell.
2. **Fewer attacks when adjacent**, from three causes, in order of size at `354dde1`:
   - **Prone target at to-hit ≤ 2 (6–29 % of adjacent rounds; UrbanMech 29 %)**: `melee._P_2D6_GE`
     had no entry below 2, so a to-hit of 1 (a stationary piloting-5 Princess kicking a prone
     unit: 5 − 2 − 2) scored P = 0 and she never kicked. Smallest reproduction: UrbanMech mirror,
     seed 4, rounds 12–20 and 23–40 at `354dde1`: the RL UrbanMech lies prone adjacent, Princess
     standing, `compute_kick_tn` = 1, `select_best_physical` → None every round; the game reaches the
     cap. Java: `Compute.oddsAbove(n ≤ 2) = 100` (`Compute.java:418`); Java's Princess kicks prone RL
     units at to-hit −3 to 2 (UrbanMech: 53 such kicks in 150 games). **Already fixed by `15e7c41`**
     (column 0 at `bfadbcf`).
   - **Target in a side / rear hex, where no kick is legal (13–26 % of adjacent rounds vs Java's
     2–7 %)** — also when Princess moves last and chooses her facing with the target's hex known (15–26
     % of those rounds at `bfadbcf`). Cause: her path score credits her own kick at range ≤ 1
     whatever the end facing, Java's only when the kick is legal from the path's end state. With the
     `kickarc` patch the share falls to 4–8 % and the attack share to 0.69–0.87 against Java's
     0.61–0.88 — the physical-attack rate then matches Java's in every cell.
   - **Princess herself prone (sim 0.02–0.20, Java 0.01–0.06; partly the Java measurement bias)**:
     not chased further. Part of the UrbanMech share is (b) (167 of 278 prone-Princess rounds there
     are legged).
3. **Attacks Java allows and the sim does not**: only punches, and only for the Preta (Java: 6 % of
   adjacent rounds a left punch, a few double punches — the right arm has no lower actuator, which
   Java allows at +2 / +1 and half damage; the sim rules it out, `melee.py:175 / 257`). Every other
   unit's Java Princess only kicks. Kicks at a target one level down are in the level-rule row.

### B. Size in win points (sim RL win share; paired by seed against the same commit's base)

| unit | Java new (stored) | `354dde1` base | tn | tn+elev (≈ `15e7c41`) | punch | tie | all | `bfadbcf` base | kickarc | kickarc+punch+tie | `33eb912` base | kickarc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trebuchet | 37.3 (32.0) | 38.3 | −0.3 | +1.0 | +1.3 | −0.7 | +0.5 | 39.3 | +0.3 | +0.2 | 48.2 | −0.8 |
| Hunchback | 39.0 (26.7) | 31.2 | 0.0 | +0.3 | −0.3 | −0.7 | −0.7 | 31.5 | −2.2 (z −2.0) | −2.3 | 31.8 | 0.0 |
| Preta | 22.0 (12.7) | 26.3 | +0.2 | +2.2 (z +2.0) | −0.2 | −1.3 | −0.8 | 28.3 | **−4.7 (z −2.7)** | **−5.8 (z −3.2)** | 29.5 | **−4.2 (z −2.2)** |
| Jenner | 21.3 (22.0) | 23.3 | −0.5 | +1.2 | +2.0 (z +2.4) | −0.7 | +1.3 | 24.5 | −2.7 (z −1.9) | −2.0 | 31.3 | **−3.3 (z −2.3)** |
| Locust | 10.7 (13.3) | 21.0 | −1.0 (z −2.1) | +1.3 | +2.3 (z +2.3) | −0.5 | +1.3 | 22.3 | **−5.8 (z −3.9)** | **−5.7 (z −3.7)** | 26.2 | −3.3 (z −1.9) |
| UrbanMech | 28.7 (22.7) | 29.7 | −2.0 (z −3.5) | −0.8 | −0.3 | +0.8 | −1.2 | 28.8 | −0.7 | 0.0 | 24.8 | −1.0 |

- **(a) TN ≤ 2 fix (`15e7c41`)**: raises the UrbanMech's per-adjacent-round rate from 0.42 to 0.66,
  worth −2.0 win points there and ≤ 1 elsewhere; with the level rules it came with, −0.8 to +2.2.
  Below threshold, already in master.
- **(a) Princess's own-kick credit (`kickarc`)**: −4.7 Preta, −5.8 Locust, −2.7 Jenner, −2.2
  Hunchback on `bfadbcf`; −4.2 Preta, −3.3 Jenner, −3.3 Locust on top of the tie-break port
  (`33eb912`). Toward Java in the Preta, Jenner and Locust cells under either Java reading; games
  0.5–1.2 rounds shorter; firing range unchanged (the stand-off row is a different cause).
- **(a) Java punch rules (`punch`)**: −1.5 to +2.3, and the positive values move away from Java.
- **(b) One-leg stand (`tie`)**: −2.0 (Preta, z −3.0) to +0.8; changes 100–318 decisions per 600
  games, most of them not legged (a prone Princess's stay and stand tie whenever she is not
  adjacent). `33eb912` now breaks these ties (uniform among tied moves) and covers it.
- **Decision rule: the own-kick credit is a pre-retrain fix** — a contained rule gap (one term of
  `score_move`, Java `BasicPathRanker.java:511-529`) moving the Preta by −4.7 / −4.2 (z −2.7 / −2.2)
  and the Locust / Jenner by −5.8 / −3.3 toward Java. Everything else is below threshold.
  Judgment call, said openly: the rule counted "Princess's path choice" as diffuse; this cause acts
  through her path choice but is one Java rule ported differently, not an unattributed stand-off
  difference, so it is filed as contained.

### C. The Java reference itself did not reproduce

The stored withdrawal-off Java cells (`leg-rule-nowithdraw`, megamek `d395ccd52c`, 5 lanes) and this
collection (megamek `81194c0c13`, 4 lanes) disagree beyond noise in two cells: Hunchback 26.7 vs
43.3 and 34.7 (two independent 150-game batches; pooled 39.0, z ≈ 2.5 against the stored), Preta
12.7 vs 23.3 and 20.7 (pooled 22.0, z ≈ 2.4); Trebuchet 32.0 vs 37.3, UrbanMech 22.7 vs 28.7,
Jenner / Locust within 3. The stored set also has more physical attacks per game in every cell
(Hunchback 1.47 vs 1.21, UrbanMech 3.52 vs 2.93). No lane or game-position pattern in either set;
the code difference between the two megamek commits is one test hook (`setServerLocationDestroyer`,
registered, never called in these games). Not resolved. Against the new reading the Preta gap at
`bfadbcf` is +6.3 (not +13.7) and the own-kick fix leaves +1.7; against the stored reading it
leaves +11.

## Conclusion

1. **Where the shortfall comes from**: not adjacency (the sim is adjacent more often), but fewer
   attacks per adjacent round — a prone target at to-hit ≤ 2 never kicked (fixed in `15e7c41`
   meanwhile: the UrbanMech cap failure's main mechanism, worth ≤ 2 win points) and Princess ending
   with the target in a side / rear hex 13–26 % of adjacent rounds against Java's 2–7 %, because
   her path score credits her kick for any end facing. Java-only attacks: only the Preta's punches
   with an arm missing its lower actuator, worth ≤ 2.3 points.
2. **Size**: (a) the own-kick credit is 2–6 win points in four cells (above threshold: a pre-retrain
   fix); the punch and TN parts ≤ 2.3; (b) the one-leg stand ≤ 2.0 and now covered by the
   tie-break port (`33eb912`).
3. **Prediction**: wrong on the mechanism (eligibility was predicted as the main part; it is
   Princess's facing choice) and on the size (the larger part is above 3 points in two to three
   cells, not under 3 everywhere). (b) under 1 point everywhere: wrong for the Preta (−2.0).
4. The Java reference for the Hunchback and Preta cells moved by 10–17 points between two
   collections; the parity residuals should be read against a fresh, larger Java collection.

## Next steps

BACKLOG: Princess's own-kick potential in her path score (pre-retrain fix, proposed); the Java
reference cells not reproducing (proposed); Java's punch rules for arms without a lower actuator and
the arm arc (proposed, sized small); Princess's kick-value formula (proposed, unsized). The
physical-attack-rate row is concluded; the one-leg row is sized and covered by `33eb912`.
