# Loss anatomy: what the scoreboard's losses are

> **Bottom line** — *Loss anatomy: what the scoreboard's losses are* · kind `diagnostic` · verdict `measured`
> **Q:** How is the RL unit destroyed in the mirror cells' losses, is Princess's melee involved, and how much is dice vs a chosen position?
> **A:** Of 11,241 losses 60 % are dice from a sound position, 34 % melee, 5 % bad position; ammo explosions end half of them. Melee dominates Locust and UrbanMech flat-board losses; none are mostly position.

Date: 2026-12-04 · Status: **concluded 2026-12-04** — the losses are mostly dice from positions the policy entered with the
better expected exchange (60 % of all losses), a third melee-involved (34 %), almost none out-exchanged from the start
(5 %); half of all losses end in an ammunition explosion, and the kill mechanism matches Princess's in the agent's wins.
Design committed (`0a18f9f`) before any quoted game.
Git: megamek-gym: this entry's design commit (tool + test + entry); games played in a clean worktree at that commit
(sim = the last commit under `megamek_gym/sim/`), compiled pathfinder built for it. No JVM, no megamek change.

Background: [scoreboard review](2026-12-04-scoreboard-review.md). On the `39f3d84` scoreboard (30 mirror cells) the agent
wins 75.3 / loses 18.7 / draws 6.0 %: three quarters of what is not won is lost. The review's loss cut (§1.3) found Princess's
kicks in 58–98 % of the light units' flat-board losses, and in 38–73 % of the Hunchback's / Trebuchet's / UrbanMech's losses
the RL unit dealt as much damage as it took; what destroys the unit was not in the stored records.

**Marking.** [M] measured here; [C] carried over, with its entry.

## Questions, and what counts as each answer

Q1. **How is the RL unit destroyed?** Per cell, the cause of the destruction (center torso destroyed / ammunition explosion
/ head or cockpit / third engine hit / pilot killed / off the board / hull breach) and its source (weapon fire, kick /
punch, fall, movement, heat phase). Control: the same classification of **Princess's** destruction in the same checkpoint's
wins (same unit, same rules: a mirror). A cause whose share in losses matches its share in wins (within 10 points) is a
property of the unit and the rules, not of how the policy loses.

Q2. **What disabled it first, and is her melee decisive or present?** Per loss: falls (and what caused them: her kick, a
20-damage piloting roll, gyro / leg, movement), gyro / leg / hip hits, pilot hits / unconsciousness before the end, prone
at the destruction. Melee-involved loss (**M**, pre-registered): her kicks / punches dealt damage in the game **and** at
least one of (a) the destroying call is a kick / punch, (b) a fall in a physical phase (after her attack) in the last 3
rounds before the end, (c) physical share of the damage the RL unit received ≥ 30 %. Reported beside it: the share with
her melee present at all (the review's statistic).

Q3. **The state in the rounds before.** Per loss, the last 3 rounds with the RL unit standing (from the firing-phase
record): range, line of sight both ways, who moved second, RL prone, partial cover on shots at the RL unit and at the
opponent, the hit-table side of shots at the RL unit, the RL unit's heat; against the same quantities for Princess before
her destruction in the wins (the mirror) and for the RL unit in the last rounds of its wins.

Q4. **Dice on a sound position, or a position the policy chose.** Per game the fire plans' expected damage each way
(`Game._fire_plan`, the plan each phase resolves). Early exchange ratio ρ = Σ E(RL → opp) / Σ E(opp → RL) over the first 3
*contact rounds* (rounds with either expectation > 0); classes **fav** ρ ≥ 1.2, **even** 0.8 ≤ ρ < 1.2, **unfav** ρ <
0.8. ρ over the first contact rounds is used because the whole-game ratio is endogenous (a unit losing weapons expects
less). It leaves out physical attacks (no expectation in the record), which is why M is a separate class. Each loss gets
one lever class, in this order:
- **M** (melee-involved, above) — what a melee step could address;
- **unfav** (out-exchanged in expectation from the first contact, not M) — the position / exposure (movement), or the
  fire plan's output (firing control could raise E(RL → opp); the firing-headroom entry bounds that at one unit);
- **D** (even or fav early exchange, not M) — lost on the dice from a position at least even in expectation;
- **N** (no contact round with an expectation: a game lost to a fall or explosion before any exchange).

The **floor**: in a mirror between equal units an even exchange loses about half its decided games. What the records
allow: the loss rate of decided games in each ρ class (L_even, L_fav), the loss share that comes from fav / even games, and
initiative: the RL unit's share of contact rounds moving second in losses vs wins, and the loss rate per tercile of that
share (initiative is rolled each round independent of the state, so its spread is pure dice). The records do **not**
allow: what a different policy would have done from the same state (frozen-policy description; no counterfactual), nor
the floor for a co-trained policy.

**Pairing.** The env seed fixes the deployment hexes and the dice stream until the policies' actions differ, so seed *s*
under the two training seeds of a cell is the same start. Reported: per cell, the share of seeds both checkpoints lose vs
the product of their loss rates (excess = start-determined losses) and, in discordant pairs (one wins, one loses), ρ_early
of the loser vs the winner.

## Design

- Checkpoints: the 60 mirror checkpoints of the scoreboard (30 cells × seeds 9401 / 9402: `sb1202` open boards, `sb1130`
  BattleForce 2; the list of `runs/analysis/cap80_1204/jobs1.txt` without the reverse pairing). Downtown not in scope.
- Games: env seeds 1–1,000 per checkpoint, greedy, the checkpoint's own config (cap 40), `tools/analysis/loss_anatomy.py
  run` (new: record-only hooks on every damage call and phase of the round loop, plus `weapon_loss.py`'s per-round records;
  `tests/test_loss_anatomy.py`: hooks restored, games = the unhooked games, reproducible, cause classification).
- **Gate:** outcome and length per seed equal the cap-80 entry's run-1 records at cap 40 (same checkpoints, seeds, sim);
  any mismatch stops the reading.
- Venue: workstation, 6 processes, one torch thread each.
- Pooling: per unit × board class (flat = Woodland + Grasslands N/S + E/W; BattleForce 2; Desert) when the cells of a class
  agree (lever shares within 10 points); otherwise per cell.

A 20-game smoke of the tool on Hunchback Desert 9401 (seeds 1–20, main checkout, Python pathfinder) was looked at to check
the record format: one loss (center torso), 12 wins (Princess destroyed by ammunition explosion 6, center torso 4, head 2).
Not a quoted result.

## Predictions (before any game)

1. Q1: ammunition explosions ≥ 30 % of the Hunchback's losses (AC/20 bin in a side torso, no CASE) and ≥ 15 % of the
   Trebuchet's / UrbanMech's / Jenner's; center-torso destruction the majority for the Locust and the Preta (CASE). The
   cause mix of losses matches Princess's in the wins within 10 points per cause in most cells.
2. Q2: M ≥ 50 % of the losses of the Locust, Jenner, UrbanMech and Preta on the flat boards; ≤ 15 % on Desert for every
   unit; Hunchback / Trebuchet flat 20–40 %.
3. Q4: D (lost from an even or favourable early exchange, no melee) ≥ 50 % of the Hunchback's, Trebuchet's and
   UrbanMech's non-M losses; unfav the larger part of the Jenner's non-M losses. L_fav (loss rate of decided games with a
   favourable early exchange) 5–15 %.
4. Initiative: in every cell losses move second in fewer contact rounds than wins (≥ 5 points lower).

## Decision rule

Per unit × board class: the losses are **"mostly melee"**, **"mostly position"** or **"mostly dice"** when M, unfav or
D (respectively) holds ≥ 50 % of them; otherwise **mixed** with the shares. The report states the melee-addressable share
(M), the movement / exposure share (unfav) and the dice share (D) per unit; predictions 1–4 are read as held / wrong per
unit. No recommendation follows from a class alone: the shares bound a bolt-on description, not a co-trained policy.

## Run

Workstation, 2026-12-04 02:47–03:40 PST, no JVM, 6 processes, one torch thread each, clean worktree at `0a18f9f` (sim =
`39f3d84`'s rules; master's later sim commits add the RL physical API, default off), compiled pathfinder built for it.
60 checkpoints × env seeds 1–1,000 = 60,000 games. **Gate: 60,000 games compared with the cap-80 entry's run-1 records at
cap 40, 0 mismatches** (outcome and length per seed). Report code at `ad55902` (`loss_anatomy.py report` functions, read
by `runs/analysis/loss_anatomy_1204/scripts/tables.py`). Records, tables and scripts: `runs/analysis/loss_anatomy_1204/`
(gitignored; `rec/<cell>_<seed>.json.gz`, `tables.md`, `tables.json`).

## Results [M]

Columns (losses = games the RL unit lost at cap 40; "W" = its wins, where Princess's unit is the destroyed one):
**loss cause** ct / ammunition explosion / head / engine / pilot, % of losses; **Princess's cause** the same for her
destruction in the RL unit's wins; **lever** M / unfav / D / N per the rule above, % of losses; **her melee present** %
of losses with any kick / punch damage to the RL unit; **fell** share of losses in which the RL unit fell / of wins in
which Princess fell; **cover** share of volleys at the RL unit in its last 3 rounds that met partial cover (losses) /
at Princess in her last 3 (wins); **loss rate fav / even / unfav** of decided games per early-exchange class; **fav
share** of decided games; **moved 2nd W / L** share of rounds from first contact the RL unit moved second; **both seeds
lose / independent** (paired, same env seed); **HP left** median share of armor + structure the destroyed unit still had
before its last round; **survivor's HP** at the end; **ρ early / late** medians (late = last 3 contact rounds; endogenous).

### Per cell (two training seeds pooled, 2,000 games)

| cell | W / L % | losses | loss cause ct/ammo/head/eng/pilot | Princess's cause in wins | lever M/unfav/D/N | her melee present | fell: RL in L / her in W | cover on shots at RL (L) / at her (W), last 3 rds | loss rate fav/even/unfav | fav share of decided | moved 2nd W / L | both seeds lose / independent | dead unit's HP left before its last round: RL (L) / her (W) | survivor's HP left at the end: her (L) / RL (W) | rho early median L / W | rho late median L / W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| locust woodland | 74.7 / 24.4 | 487 | 0/82/2/14/2 | 0/84/1/15/0 | 62 / 3 / 35 / 0 | 98 | 81 / 72 | 0 / 0 | 23 / 36 / 40 | 90 | 51 / 41 | 7 / 6 | 54 / 53 | 67 / 79 | 1.76 / 2.03 | 0.49 / 7.47 |
| locust grass | 81.0 / 18.4 | 367 | 0/81/1/16/2 | 0/87/1/11/1 | 50 / 4 / 46 / 0 | 86 | 85 / 65 | 1 / 2 | 17 / 23 / 27 | 81 | 55 / 44 | 3 / 3 | 48 / 62 | 76 / 87 | 1.72 / 1.90 | 0.07 / 7.40 |
| locust grassew | 78.5 / 20.4 | 409 | 0/83/1/15/1 | 0/88/1/11/1 | 56 / 3 / 41 / 0 | 91 | 83 / 67 | 1 / 2 | 20 / 25 / 27 | 81 | 54 / 43 | 5 / 4 | 49 / 61 | 75 / 86 | 1.65 / 1.84 | 0.13 / 7.49 |
| locust bf2 | 76.1 / 22.1 | 443 | 0/80/0/15/1 | 0/84/1/13/1 | 47 / 7 / 45 / 0 | 82 | 86 / 73 | 1 / 1 | 21 / 25 / 33 | 78 | 53 / 47 | 5 / 5 | 51 / 59 | 74 / 86 | 1.61 / 1.75 | 0.12 / 9.42 |
| locust desert | 60.1 / 19.3 | 386 | 0/81/0/17/2 | 0/82/1/14/2 | 5 / 17 / 78 / 0 | 16 | 65 / 61 | 0 / 0 | 20 / 31 / 34 | 63 | 51 / 47 | 4 / 3 | 57 / 51 | 68 / 79 | 1.24 / 1.50 | 0.34 / 4.67 |
| jenner woodland | 75.0 / 23.0 | 460 | 40/44/10/6/0 | 48/42/6/4/0 | 53 / 4 / 43 / 0 | 80 | 65 / 66 | 2 / 3 | 22 / 34 / 46 | 90 | 50 / 46 | 11 / 5 | 61 / 54 | 70 / 83 | 2.10 / 2.61 | 0.77 / 4.82 |
| jenner grass | 65.7 / 33.0 | 661 | 39/46/5/9/0 | 44/45/6/6/0 | 42 / 8 / 50 / 0 | 65 | 70 / 62 | 8 / 3 | 30 / 37 / 52 | 72 | 53 / 49 | 13 / 11 | 59 / 52 | 71 / 80 | 1.43 / 1.61 | 0.51 / 4.42 |
| jenner grassew | 65.9 / 32.8 | 656 | 43/47/5/6/0 | 48/40/5/7/0 | 44 / 5 / 51 / 0 | 71 | 74 / 66 | 7 / 3 | 30 / 41 / 66 | 81 | 52 / 47 | 11 / 11 | 56 / 52 | 70 / 80 | 1.58 / 1.80 | 0.47 / 4.89 |
| jenner bf2 | 71.3 / 26.6 | 533 | 31/43/6/17/3 | 45/43/5/7/0 | 30 / 8 / 61 / 0 | 50 | 71 / 61 | 12 / 1 | 24 / 32 / 43 | 73 | 52 / 46 | 8 / 7 | 63 / 52 | 70 / 83 | 1.45 / 1.69 | 0.55 / 4.94 |
| jenner desert | 64.7 / 33.9 | 677 | 41/46/5/8/0 | 44/44/5/6/1 | 23 / 14 / 63 / 0 | 45 | 66 / 63 | 7 / 1 | 29 / 39 / 51 | 60 | 53 / 51 | 12 / 11 | 57 / 52 | 73 / 80 | 1.20 / 1.41 | 0.40 / 4.71 |
| urbie woodland | 77.5 / 17.4 | 349 | 53/34/8/3/2 | 63/28/5/3/1 | 59 / 1 / 40 / 0 | 74 | 66 / 42 | 1 / 1 | 18 / 18 / 29 | 98 | 49 / 47 | 11 / 3 | 61 / 63 | 67 / 89 | 3.24 / 3.31 | 1.21 / 3.39 |
| urbie grass | 68.8 / 18.5 | 370 | 57/31/5/5/1 | 58/33/4/3/2 | 48 / 1 / 51 / 0 | 58 | 58 / 38 | 6 / 6 | 21 / 0 / 67 | 100 | 50 / 49 | 8 / 3 | 63 / 64 | 69 / 89 | 5.72 / 6.58 | 0.88 / 3.56 |
| urbie grassew | 72.5 / 18.1 | 361 | 66/25/5/2/2 | 60/30/5/3/1 | 58 / 0 / 42 / 0 | 70 | 70 / 43 | 9 / 5 | 20 / 0 / - | 100 | 49 / 50 | 7 / 3 | 57 / 64 | 66 / 90 | 9.21 / 9.27 | 0.93 / 3.88 |
| urbie bf2 | 79.0 / 18.4 | 369 | 58/37/3/1/1 | 60/31/6/3/0 | 54 / 2 / 44 / 0 | 70 | 68 / 48 | 0 / 0 | 18 / 22 / 31 | 93 | 50 / 48 | 7 / 3 | 61 / 62 | 65 / 86 | 4.36 / 4.79 | 1.68 / 3.75 |
| urbie desert | 52.4 / 13.4 | 268 | 44/44/6/4/1 | 61/31/5/3/0 | 0 / 0 / 100 / 0 | 1 | 21 / 35 | 32 / 0 | 20 / 21 / - | 98 | 49 / 49 | 6 / 2 | 80 / 64 | 69 / 86 | 2.21 / 2.33 | 1.26 / 2.00 |
| preta woodland | 81.3 / 13.8 | 275 | 35/16/14/34/1 | 38/18/9/34/1 | 45 / 4 / 51 / 0 | 80 | 74 / 48 | 4 / 3 | 13 / 17 / 29 | 82 | 52 / 45 | 3 / 2 | 56 / 47 | 68 / 86 | 1.65 / 2.11 | 0.29 / 11.26 |
| preta grass | 82.5 / 14.0 | 280 | 29/18/18/34/1 | 38/17/9/34/1 | 38 / 2 / 59 / 0 | 70 | 63 / 42 | 7 / 5 | 13 / 19 / 29 | 83 | 52 / 45 | 2 / 2 | 59 / 47 | 68 / 84 | 1.54 / 1.93 | 0.42 / 8.96 |
| preta grassew | 81.0 / 14.8 | 297 | 28/12/15/43/2 | 38/17/9/36/1 | 40 / 2 / 57 / 0 | 75 | 68 / 42 | 8 / 5 | 14 / 20 / 36 | 83 | 51 / 44 | 3 / 2 | 54 / 47 | 66 / 84 | 1.70 / 1.94 | 0.36 / 7.60 |
| preta bf2 | 89.2 / 9.4 | 188 | 40/7/16/33/4 | 35/18/12/35/0 | 0 / 14 / 82 / 4 | 2 | 41 / 33 | 26 / 0 | 8 / 10 / 22 | 75 | 49 / 50 | 5 / 1 | 67 / 46 | 66 / 84 | 1.44 / 1.58 | 0.75 / 6.00 |
| preta desert | 60.6 / 17.8 | 356 | 46/8/17/29/1 | 42/14/10/33/1 | 3 / 5 / 92 / 0 | 8 | 45 / 34 | 1 / 0 | 18 / 26 / 40 | 51 | 51 / 49 | 6 / 3 | 63 / 50 | 68 / 75 | 1.17 / 1.21 | 1.01 / 5.55 |
| hbk woodland | 80.0 / 17.6 | 352 | 41/34/21/3/0 | 48/38/11/3/0 | 11 / 5 / 84 / 0 | 34 | 63 / 69 | 1 / 0 | 17 / 46 / 88 | 97 | 50 / 50 | 11 / 3 | 73 / 60 | 69 / 84 | 1.90 / 2.10 | 1.34 / 2.99 |
| hbk grass | 78.8 / 19.1 | 381 | 32/48/18/2/0 | 46/38/12/4/0 | 32 / 2 / 66 / 0 | 62 | 70 / 69 | 0 / 2 | 19 / 59 / 80 | 98 | 49 / 46 | 10 / 4 | 71 / 61 | 65 / 84 | 2.28 / 2.59 | 1.43 / 3.23 |
| hbk grassew | 81.4 / 17.3 | 346 | 44/33/22/1/0 | 47/36/14/4/0 | 30 / 1 / 68 / 0 | 58 | 71 / 71 | 5 / 2 | 17 / 50 / 100 | 99 | 49 / 47 | 5 / 3 | 69 / 59 | 66 / 86 | 2.61 / 2.94 | 1.27 / 3.42 |
| hbk bf2 | 80.2 / 16.9 | 338 | 34/36/26/3/1 | 49/37/12/2/0 | 17 / 4 / 78 / 0 | 39 | 67 / 72 | 24 / 0 | 16 / 31 / 71 | 96 | 49 / 46 | 9 / 3 | 75 / 59 | 71 / 88 | 2.16 / 2.59 | 1.37 / 3.99 |
| hbk desert | 56.2 / 14.5 | 290 | 34/42/21/2/1 | 38/45/13/3/1 | 1 / 5 / 94 / 0 | 2 | 52 / 68 | 73 / 0 | 17 / 47 / 82 | 91 | 45 / 43 | 6 / 2 | 78 / 62 | 69 / 84 | 1.41 / 1.66 | 1.27 / 2.10 |
| treb woodland | 85.8 / 12.5 | 250 | 10/68/11/11/0 | 12/70/3/15/0 | 31 / 6 / 63 / 0 | 49 | 53 / 62 | 1 / 1 | 11 / 56 / 100 | 98 | 50 / 40 | 8 / 2 | 77 / 59 | 67 / 85 | 1.92 / 2.39 | 1.63 / 3.39 |
| treb grass | 80.5 / 16.1 | 322 | 9/80/4/7/0 | 10/73/3/13/0 | 34 / 3 / 62 / 0 | 60 | 58 / 62 | 6 / 4 | 15 / 68 / 100 | 98 | 49 / 37 | 9 / 3 | 78 / 62 | 67 / 83 | 2.00 / 2.33 | 1.65 / 2.94 |
| treb grassew | 85.8 / 11.2 | 225 | 8/76/5/10/1 | 9/74/3/13/1 | 32 / 4 / 63 / 0 | 62 | 65 / 63 | 0 / 5 | 10 / 75 / 100 | 98 | 46 / 42 | 5 / 1 | 71 / 62 | 65 / 83 | 2.15 / 2.52 | 1.40 / 3.01 |
| treb bf2 | 88.1 / 10.2 | 204 | 13/70/4/11/1 | 12/71/3/14/1 | 22 / 7 / 71 / 0 | 46 | 61 / 59 | 16 / 2 | 9 / 29 / 48 | 96 | 49 / 42 | 2 / 1 | 72 / 60 | 67 / 88 | 1.94 / 2.37 | 1.00 / 4.10 |
| treb desert | 75.8 / 17.1 | 341 | 4/81/3/10/2 | 11/75/3/11/1 | 3 / 9 / 88 / 0 | 11 | 48 / 61 | 47 / 0 | 15 / 51 / 88 | 92 | 50 / 51 | 8 / 3 | 77 / 63 | 67 / 81 | 1.43 / 1.62 | 1.28 / 1.95 |

### Per unit × board class (flat = Woodland + Grasslands N/S + E/W)

| cell | W / L % | losses | loss cause ct/ammo/head/eng/pilot | Princess's cause in wins | lever M/unfav/D/N | her melee present | fell: RL in L / her in W | cover on shots at RL (L) / at her (W), last 3 rds | loss rate fav/even/unfav | fav share of decided | moved 2nd W / L | both seeds lose / independent | dead unit's HP left before its last round: RL (L) / her (W) | survivor's HP left at the end: her (L) / RL (W) | rho early median L / W | rho late median L / W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| locust flat (pooled 6) | 78.1 / 21.1 | 1263 | 0/82/1/15/2 | 0/86/1/12/1 | 57 / 3 / 40 / 0 | 92 | 83 / 68 | 1 / 1 | 20 / 27 / 29 | 84 | 53 / 42 | - | 51 / 59 | 73 / 85 | 1.72 / 1.93 | 0.20 / 7.45 |
| locust bf2 (pooled 2) | 76.1 / 22.1 | 443 | 0/80/0/15/1 | 0/84/1/13/1 | 47 / 7 / 45 / 0 | 82 | 86 / 73 | 1 / 1 | 21 / 25 / 33 | 78 | 53 / 47 | 5 / 5 | 51 / 59 | 74 / 86 | 1.61 / 1.75 | 0.12 / 9.42 |
| locust desert (pooled 2) | 60.1 / 19.3 | 386 | 0/81/0/17/2 | 0/82/1/14/2 | 5 / 17 / 78 / 0 | 16 | 65 / 61 | 0 / 0 | 20 / 31 / 34 | 63 | 51 / 47 | 4 / 3 | 57 / 51 | 68 / 79 | 1.24 / 1.50 | 0.34 / 4.67 |
| jenner flat (pooled 6) | 68.8 / 29.6 | 1777 | 41/46/6/7/0 | 47/42/5/6/0 | 45 / 6 / 48 / 0 | 71 | 70 / 65 | 6 / 3 | 27 / 38 / 55 | 81 | 52 / 48 | - | 58 / 52 | 70 / 81 | 1.63 / 1.95 | 0.54 / 4.72 |
| jenner bf2 (pooled 2) | 71.3 / 26.6 | 533 | 31/43/6/17/3 | 45/43/5/7/0 | 30 / 8 / 61 / 0 | 50 | 71 / 61 | 12 / 1 | 24 / 32 / 43 | 73 | 52 / 46 | 8 / 7 | 63 / 52 | 70 / 83 | 1.45 / 1.69 | 0.55 / 4.94 |
| jenner desert (pooled 2) | 64.7 / 33.9 | 677 | 41/46/5/8/0 | 44/44/5/6/1 | 23 / 14 / 63 / 0 | 45 | 66 / 63 | 7 / 1 | 29 / 39 / 51 | 60 | 53 / 51 | 12 / 11 | 57 / 52 | 73 / 80 | 1.20 / 1.41 | 0.40 / 4.71 |
| urbie flat (pooled 6) | 72.9 / 18.0 | 1080 | 59/30/6/4/2 | 60/30/5/3/1 | 55 / 0 / 45 / 0 | 67 | 65 / 41 | 5 / 4 | 20 / 17 / 46 | 99 | 49 / 49 | - | 61 / 64 | 67 / 89 | 5.51 / 5.87 | 1.01 / 3.56 |
| urbie bf2 (pooled 2) | 79.0 / 18.4 | 369 | 58/37/3/1/1 | 60/31/6/3/0 | 54 / 2 / 44 / 0 | 70 | 68 / 48 | 0 / 0 | 18 / 22 / 31 | 93 | 50 / 48 | 7 / 3 | 61 / 62 | 65 / 86 | 4.36 / 4.79 | 1.68 / 3.75 |
| urbie desert (pooled 2) | 52.4 / 13.4 | 268 | 44/44/6/4/1 | 61/31/5/3/0 | 0 / 0 / 100 / 0 | 1 | 21 / 35 | 32 / 0 | 20 / 21 / - | 98 | 49 / 49 | 6 / 2 | 80 / 64 | 69 / 86 | 2.21 / 2.33 | 1.26 / 2.00 |
| preta flat (pooled 6) | 81.6 / 14.2 | 852 | 31/15/16/37/2 | 38/17/9/35/1 | 41 / 3 / 56 / 0 | 75 | 69 / 44 | 6 / 4 | 14 / 19 / 31 | 83 | 51 / 45 | - | 56 / 47 | 68 / 84 | 1.64 / 1.98 | 0.36 / 9.02 |
| preta bf2 (pooled 2) | 89.2 / 9.4 | 188 | 40/7/16/33/4 | 35/18/12/35/0 | 0 / 14 / 82 / 4 | 2 | 41 / 33 | 26 / 0 | 8 / 10 / 22 | 75 | 49 / 50 | 5 / 1 | 67 / 46 | 66 / 84 | 1.44 / 1.58 | 0.75 / 6.00 |
| preta desert (pooled 2) | 60.6 / 17.8 | 356 | 46/8/17/29/1 | 42/14/10/33/1 | 3 / 5 / 92 / 0 | 8 | 45 / 34 | 1 / 0 | 18 / 26 / 40 | 51 | 51 / 49 | 6 / 3 | 63 / 50 | 68 / 75 | 1.17 / 1.21 | 1.01 / 5.55 |
| hbk flat (pooled 6) | 80.1 / 18.0 | 1079 | 39/38/21/2/0 | 47/37/12/3/0 | 25 / 3 / 73 / 0 | 51 | 68 / 70 | 2 / 2 | 18 / 51 / 88 | 98 | 49 / 47 | - | 71 / 60 | 67 / 85 | 2.29 / 2.52 | 1.36 / 3.22 |
| hbk bf2 (pooled 2) | 80.2 / 16.9 | 338 | 34/36/26/3/1 | 49/37/12/2/0 | 17 / 4 / 78 / 0 | 39 | 67 / 72 | 24 / 0 | 16 / 31 / 71 | 96 | 49 / 46 | 9 / 3 | 75 / 59 | 71 / 88 | 2.16 / 2.59 | 1.37 / 3.99 |
| hbk desert (pooled 2) | 56.2 / 14.5 | 290 | 34/42/21/2/1 | 38/45/13/3/1 | 1 / 5 / 94 / 0 | 2 | 52 / 68 | 73 / 0 | 17 / 47 / 82 | 91 | 45 / 43 | 6 / 2 | 78 / 62 | 69 / 84 | 1.41 / 1.66 | 1.27 / 2.10 |
| treb flat (pooled 6) | 84.0 / 13.3 | 797 | 9/75/6/9/0 | 10/73/3/13/0 | 33 / 5 / 63 / 0 | 57 | 58 / 62 | 3 / 3 | 12 / 69 / 100 | 98 | 48 / 39 | - | 76 / 61 | 67 / 84 | 2.00 / 2.43 | 1.57 / 3.13 |
| treb bf2 (pooled 2) | 88.1 / 10.2 | 204 | 13/70/4/11/1 | 12/71/3/14/1 | 22 / 7 / 71 / 0 | 46 | 61 / 59 | 16 / 2 | 9 / 29 / 48 | 96 | 49 / 42 | 2 / 1 | 72 / 60 | 67 / 88 | 1.94 / 2.37 | 1.00 / 4.10 |
| treb desert (pooled 2) | 75.8 / 17.1 | 341 | 4/81/3/10/2 | 11/75/3/11/1 | 3 / 9 / 88 / 0 | 11 | 48 / 61 | 47 / 0 | 15 / 51 / 88 | 92 | 50 / 51 | 8 / 3 | 77 / 63 | 67 / 81 | 1.43 / 1.62 | 1.28 / 1.95 |

Over all 30 cells, loss-weighted (11,241 losses): **lever M 34.4 %, unfav 5.4 %, D 60.1 %, N 0.1 %**; cause **ammunition
explosion 48.8 %, center torso 30.0 %, engine 11.5 %, head 8.5 %, pilot 1.1 %**.

Further cuts (`tables.json`, pooled per class):

- **Source of the destroying call** in losses: weapon fire 54–96 %; her kick / punch 25 % (Locust flat / BF2), 37 / 36 %
  (UrbanMech flat / BF2), 21 % (Jenner, Preta flat), 12–15 % (Hunchback, Trebuchet flat), ≤ 2 % on Desert; falls 3–12 %.
- **M's three conditions** (flat): killing blow physical (a) Locust 25 / Jenner 21 / UrbanMech 37 / Preta 21 / Hunchback
  12 / Trebuchet 15 %; kicked into a fall in the last 3 rounds (b) 20 / 21 / 17 / 18 / 11 / 18 %; physical ≥ 30 % of the
  damage received (c) 38 / 23 / 41 / 19 / 10 / 10 %.
- **Falls in losses by phase** (flat): physical phase 59 % of the Locust's falls, 70 % UrbanMech, 58 % Preta, 50 %
  Jenner, 23 % Hunchback, 36 % Trebuchet; the rest mostly the firing phase's 20-damage roll. The RL unit falls in more of
  its losses than Princess in her losses (Locust flat 83 vs 68 %, Preta 69 vs 44, UrbanMech 65 vs 41); for the Hunchback
  and Trebuchet the two are equal (68 / 70, 58 / 62).
- **Initiative**, loss rate of decided games per tercile of the share of rounds the RL unit moved second (low / mid /
  high): Locust flat **34 / 20 / 9 %**, Preta flat 22 / 14 / 8, Trebuchet flat 18 / 15 / 8, Jenner flat 35 / 29 / 26,
  Locust BF2 30 / 25 / 12; flat for the Hunchback (19 / 20 / 16), UrbanMech (18 / 24 / 18) and every Desert cell but the
  Locust's (30 / 24 / 19).
- **Paired seeds, discordant pairs** (one checkpoint wins, the other loses the same env seed): the loser's early exchange
  is the lower one in 19–71 % of pairs (median over cells ≈ 53 %), and the loser's median is below the winner's by at most 0.43 (UrbanMech Grasslands E/W: above, by 0.86): the policies'
  early exchanges are about as good in the game they lose as in the one they win.

## Reading

**Q1, how.** Half of all losses end in an ammunition explosion — every unit but the Preta carries a bin without CASE, and a
critical hit on it with shots left ejects the pilot (Java's rule, pinned 2026-11-25). The Locust's 200 machine-gun rounds
sit in its center torso: 80–83 % of its losses are that explosion, 14–17 % the third engine hit, none a center torso
destroyed by damage. The Trebuchet's two LRM bins: 68–81 %. The Preta (CASE) dies by center torso (28–46 %) and engine
(29–43 %: its light engine's side-torso slots). The cause mix of the RL unit's deaths matches Princess's deaths in the
RL unit's wins within 10 points per cause in 25 of 30 cells; the five exceptions are Hunchback Grasslands N/S and
BattleForce 2 (the RL unit loses its head 18–26 % vs her 12 %, its center torso 32–34 % vs 46–49 %), Jenner BF2 (engine 17
vs 7), UrbanMech Desert (ammunition 44 vs 31) and Preta BF2 (ammunition 7 vs 18). Deaths are **sudden**: the destroyed
unit still had a median 48–80 % of its armor + structure before its last round, in losses and in wins alike, and Princess
ends the RL unit's losses with 65–76 % of hers. These games are not lost by attrition; they are lost to a critical event
that either side suffers at the same rate per hit.

**Q2, melee.** Her melee is *present* in 82–98 % of the Locust's flat / BF2 losses and 58–80 % of the UrbanMech's,
Jenner's and Preta's flat losses (the review's figures [C], reproduced); it is *involved* under the pre-registered test
in 57 / 47 % of the Locust's flat / BF2 losses, 55 / 54 % of the UrbanMech's, 45 / 30 % of the Jenner's, 41 / 0 % of the
Preta's, 25 / 17 % of the Hunchback's and 33 / 22 % of the Trebuchet's, ≤ 5 % on Desert except the Jenner (23 %). A kick or
punch is the killing blow in 21–37 % of the light units' flat losses. The asymmetry the melee step would address is
visible here: in its losses the RL unit falls more often than Princess does in hers, and most of its falls come in the
physical phase; for the Hunchback and Trebuchet the falls are symmetric and come from weapon damage.

**Q3, the state before.** In its last 3 rounds the RL unit is seen in 94–99 % of rounds (Desert slow units 79–88 %) at
mean range 1.3–2.3 on the flat boards (adjacent in 83 % of the Locust's last rounds, 51–67 % of the other units'), a
little closer than Princess stands in her last rounds of the RL unit's wins (2.0–2.9). It is prone at its destruction in
46–70 % of the Locust's losses, about half of the Jenner's / UrbanMech's / Preta's flat losses, 29–37 % of the
Hunchback's / Trebuchet's, 6–15 % for the Hunchback / UrbanMech / Trebuchet on Desert (Preta Desert 31 %). One asymmetry with Princess:
**partial cover** — shots at the RL unit in its last rounds met partial cover in 73 % (Hunchback Desert), 47 % (Trebuchet
Desert), 32 % (UrbanMech Desert), 24–26 % (Hunchback / Preta BF2), while shots at Princess in her last rounds almost
never did (0–6 %). The policies fight from cover where the board has it and lose there too; the Hunchback's excess head
deaths are in the same cells, but the record does not show that one causes the other.

**Q4, dice or position.** The policy enters almost every decided fight with the better expected exchange: the fav class
holds 51–100 % of decided games (Hunchback, Trebuchet, UrbanMech 91–100 %), and even the losses start fav (median ρ_early
1.17–9.2 in losses vs 1.21–9.3 in wins). Losses from an unfavourable early exchange are ≤ 17 % of any cell's losses (5.4 %
overall). The exchange turns inside the lost games (ρ_late median 0.07–1.7 in losses vs 2–11 in wins), which is what a
sudden critical event does to the plan's expectation (the unit loses weapons), so ρ_late cannot separate a bad later
position from the dice. What separates them is the pairing and initiative: in discordant pairs the loser's early exchange
is no worse than the winner's (≈ half the time lower), and for the Locust, Preta and Trebuchet on flat boards the loss rate
falls two- to fourfold from the third of games in which the RL unit moved second least to the third in which it moved
second most — initiative is rolled each round whatever the state.

**The floor.** What the records allow: with these policies, a decided game that starts with the better expected exchange
is still lost 8–30 % of the time (L_fav: Preta / Trebuchet 8–18, Hunchback 16–19, UrbanMech 18–21, Locust 17–23, Jenner
24–30), and for the slow units the cells' loss rate *is* L_fav (all their decided games start fav). Initiative alone moves
the Locust's flat loss rate between 9 and 34 %. Losses concentrate on some env seeds for the slow units (both seeds lose
2–4× more often than independence predicts: Hunchback 5–11 vs 2–4 %, UrbanMech 6–11 vs 2–3 %), but not for the Locust /
Jenner (equal): a start and opening dice that lose for both policies exist for the slow units. What the records do not
allow: how low L_fav could go under a policy that chose different positions (the frozen-policy limit), how much of the
ammunition-explosion share is exposure the policy could reduce (the side and torso it presents), and anything about a
co-trained melee or fire decision.

## Predictions against the result

1. Ammunition explosions ≥ 30 % of the Hunchback's losses: **held** (33–48). ≥ 15 % for the Trebuchet / UrbanMech /
   Jenner: **held** (68–81 / 25–44 / 43–47). Center torso the majority for the Locust: **wrong** (0 %: its bin is in the
   center torso, 80–83 % explosions). For the Preta: **wrong** (28–46 %, engine 29–43). Cause mix within 10 points of
   Princess's in most cells: **held** (25 of 30).
2. M ≥ 50 % of the Locust's / Jenner's / UrbanMech's / Preta's flat losses: **held** for the Locust (57) and UrbanMech (55),
   **wrong** for the Jenner (45) and Preta (41). ≤ 15 % on Desert for every unit: **wrong** for the Jenner (23), held for
   the other five (0–5). Hunchback / Trebuchet flat 20–40 %: **held** (25, 33).
3. D ≥ 50 % of the Hunchback's / Trebuchet's / UrbanMech's non-M losses: **held** (96 / 93 / 100 %). Unfav the larger part
   of the Jenner's non-M losses: **wrong** (unfav 5–14 % of its losses, D 48–63 %). L_fav 5–15 %: **wrong** for four
   units (Jenner 24–30, Locust 17–23, UrbanMech 18–21, Hunchback 16–19); held for the Trebuchet (9–15) and Preta (8–18).
4. Losses move second ≥ 5 points less than wins in every cell: **wrong** — only the Locust (flat −11, BF2 −6), Trebuchet
   flat (−9) and Preta flat (−6) show it; within 4 points elsewhere.

## Decision rule: per unit × board class

| Unit | Flat (Woodland, Grasslands ×2) | BattleForce 2 | Desert |
|---|---|---|---|
| Locust | **mostly melee** (M 57) | mixed (M 47 / D 45) | mostly dice (D 78) |
| Jenner | mixed (M 45 / D 48) | mostly dice (D 61) | mostly dice (D 63) |
| UrbanMech | **mostly melee** (M 55) | **mostly melee** (M 54) | mostly dice (D 100) |
| Preta | mostly dice (D 56; M 41) | mostly dice (D 82) | mostly dice (D 92) |
| Hunchback | mostly dice (D 73) | mostly dice (D 78) | mostly dice (D 94) |
| Trebuchet | mostly dice (D 63) | mostly dice (D 71) | mostly dice (D 88) |

No class is "mostly position" (unfav ≤ 17 % everywhere). Cells within a class agree within 10 points on the lever shares
except Locust flat (M 62 / 50 / 56) and Jenner flat (M 53 / 42 / 44), both within 12.

## Conclusion

The scoreboard's losses are, by this taxonomy, **60 % dice from a position the policy entered with the better expected
exchange, 34 % melee-involved, 5 % out-exchanged from the first contact**. Half of them end in an ammunition explosion
and three in ten in a center torso; the units die suddenly, with most of their armor left, and by the same mechanisms
that kill Princess in the agent's wins. For the roadmap (descriptive, bolt-on reading; not a forecast of a co-trained
policy):

- **Melee step**: the M share is the losses it could touch — the majority for the Locust (flat) and UrbanMech (flat and
  BattleForce 2), 40–45 % for the Jenner and Preta on flat boards, a quarter to a third for the Hunchback and Trebuchet,
  nothing on Desert (Jenner 23 %). The asymmetry (the RL unit falls more often than Princess and mostly in the physical
  phase) is in exactly those cells.
- **Firing control**: the D losses start with the better fire-plan expectation; a different fire plan would have to change
  where the sudden events land, not the exchange. Ammunition is the unit's: the Locust cannot shoot 200 rounds away.
- **Movement / exposure**: the 5 % unfav losses, plus whatever share of the D losses a different position would avoid,
  which this cut cannot see; initiative is a large dice term for the light units and the Trebuchet (loss rate ×2–4 across
  terciles), which a policy can only answer with how it positions when it moves first.
- **Floor**: for these policies 8–30 % of fights they start ahead are lost; for the slow units that is the whole loss
  rate. Whether a co-trained policy lowers it is not measured.

## Could not establish

- Whether a different position would have avoided the D losses (frozen policies; no counterfactual).
- How much of the ammunition-explosion share is exposure (which torso / side the policy presents to fire); the per-volley
  hit-table side and locations are in the records, unread here.
- Why the RL Hunchback loses its head 1.5–2× as often as Princess does; partial cover is in the same cells, causation not
  shown.
- Whether her melee *decides* M losses: M is a pre-registered involvement test, not a counterfactual.
- Physical-attack expectation (the fire plan's expectation leaves kicks out, so ρ does not see melee).

## Proposed follow-ups

1. **Ammunition-bin exposure** (offline, minutes, from these records): per unit, the share of hits on the bin's location by
   hit-table side presented, in losses vs wins and vs Princess; decides whether explosions are exposure (movement) or flat
   dice.
2. **Moves-first exposure of the light units** (offline, from these records): what the Locust / Preta / Trebuchet policies
   leave open in rounds they move first (range, line of sight, her expected damage) vs moving second, in losses vs wins.
3. **Learned melee step readout**: read its evaluation on the M share of the "mostly melee" classes (Locust flat,
   UrbanMech flat / BF2), with Hunchback flat and every Desert cell as controls (prediction for a co-trained step: no
   change on the controls' D losses).
