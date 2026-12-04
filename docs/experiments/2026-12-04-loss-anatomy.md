# Loss anatomy: what the scoreboard's losses are

Date: 2026-12-04 · Status: **in progress** — design committed before any quoted game.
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

## Results

(Not yet.)
