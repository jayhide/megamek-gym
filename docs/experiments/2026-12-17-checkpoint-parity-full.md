# Checkpoint parity, full measurement: six trained policies against the real Java Princess (T-083)

> **Bottom line** — *Checkpoint parity, full: six policies vs Java Princess (T-083)* · kind `validation` · verdict `in-progress`
> **Q:** Does each of six sim-trained checkpoints win as often against the real Java Princess as in the sim, now that starts and round endings are Java's?
> **A:** Running.

Date: 2026-12-17 · Status: in-progress (collection running; close-out by a later agent, "Close-out" below)
Git: megamek-gym branch `t083-full` (from master `e51e6d7`; the collection runs a pinned copy of the commit that
adds this entry, named in "Collection"), megamek `6463b6e96d` (the sibling checkout's `main`, compiled classes as
they stand; read only, no compile)

## Question and what changed since the pilot

The pilot ([2026-12-17-checkpoint-parity.md](2026-12-17-checkpoint-parity.md): method, input check, tool) read
one cell, Trebuchet Desert, 100 Java games: 82.0 % against the sim's 83.8 %, every move exact. Two sim changes
merged after it, both toward Java: a movement-phase kill no longer ends the game before END
([T-012](2026-12-17-t012-round-end.md)), and the start facings and deployment roll are Java's harness's
([T-880](2026-12-17-deploy-facings.md): RL unit to the board centre, Princess to the RL unit if it deployed
first, else the centre). The pilot's 28 % of games with another RL facing are gone: the Java arm deploys on the
sim episode's hexes and Java's harness picks the same facings (checked on the smoke games: RL facing equal in
12 / 12). The pilot's records predate both; nothing of the pilot is reused. Both arms are rerun on current master.

## Hypothesis and predictions (written before the first game)

A policy trained in the sim may lean on what the sim gets wrong; Princess's moves are exact on boards without
water, bridges or buildings, so what is left is fire control, whole-game dice, and the moves the RL list has that
Java's does not (T-722 path differences, Jenner sim-only jumps). If a policy exploited those, Java would read
*lower*.

- **Per cell**: no cell crosses its gap boundary; each cell's Java win share within ±3 points of the sim's.
- **Pooled** (equal-weight mean of the six differences): Java − sim between −2 and +1 points; no pooled shift.
- **Where a gap would show first**: Jenner Woodland (sim-only jumps and different paths in the corpus), then the
  long games (Locust, UrbanMech Woodland: the most turns to lean on a difference).
- **Exactness**: ≥ 99 % of policy moves `exact` in every cell but the Jenner (≥ 95 %).

## Cells and arms

Open boards only (Princess and the move lists exact; BattleForce 2 has water and a bridge, Downtown buildings).
The six cells the pilot recommended, one checkpoint each (seed 9401, `checkpoints/latest.pt`):

| cell | pairing (mirror) | checkpoint run | input blocks | its own eval: win / loss / length |
|---|---|---|---|---|
| `treb` | Trebuchet, Desert Mountain 2 | `cnn-mir-treb-desert-kzero-kn1216__9401__20261217_031259` | reach + known reply zero | 84.1 / 12.1 / 9.3 |
| `hbk` | Hunchback, Desert Mountain 2 | `cnn-mir-hbk-desert-kzero-kn1216__9401__20261217_043208` | reach + known reply zero | 71.6 / 20.0 / 12.7 |
| `preta` | Preta, Woodland | `cnn-mir-preta-woodland-kzero-kn1216__9401__20261216_210315` | reach + known reply zero | 88.6 / 9.4 / 14.8 |
| `locust` | Locust, Woodland | `cnn-mir-locust-woodland-kzero-kn1216__9401__20261216_210310` | reach + known reply zero | 78.0 / 21.4 / 15.7 |
| `jenner` | Jenner, Woodland | `cnn-mir-jenner-woodland-sb1202__9401__20261203_102719` | reach | 76.3 / 21.0 / 8.7 |
| `urbie` | UrbanMech, Woodland | `cnn-mir-urbie-woodland-sb1202__9401__20261204_045908` | reach | 78.5 / 16.3 / 13.2 |

(Evals at their own trees, 1,000 games; the sim arm here is rerun on this tree.) The Jenner and UrbanMech
cells use the `sb1202` scoreboard checkpoints (reach, the recipe of their BASELINES row): no kzero checkpoint
exists for those two on Woodland. All `jump_mode: heuristic`, 40 rounds, `randomize_start`, no sprint.

- **Java arm**: episodes 1..n of eval's episode-streams starts (`--seed 1`), the sim episode's start hexes as
  fixed coordinates, Java's harness picks the facings and rolls the deployment; one new JVM per game, real
  Princess with her fire control, forced withdrawal off, 40 rounds, `rng_seed -1`.
- **Sim arm**: episodes 1..8,000 per cell (they contain the Java arm's 1..1,700), the same driver through the
  Java-format round trip, every decision's rebuilt input compared with the live env's (`input_differs` must be 0).
- **Auto-wake is off on the Java side.** `checkpoint_parity.py` (`JavaGame._start`) passes
  `auto_wake_pilot=False` to `JavaProcess` explicitly. On master the defaults are still on:
  `MegaMekConfig.auto_wake_pilot = True` (`config.py:134`) and `JavaProcess(auto_wake_pilot=True)`
  (`java_process.py:115`); the switch to off is held on branch `t361-auto-wake-off` (`52176fd`). The checkpoints'
  saved configs carry `auto_wake_pilot: true`, but the sim has no auto-wake (it offers an immobile prone unit the
  stay alone, `game_movement.py` getting-up target docstring, T-361), so the key changes nothing in the sim arm.

## Decision rule (written before the first game)

Stages of 400, 1,000 and 1,700 Java games a cell (looks 1-3), collected breadth first: batches of 100 games
round robin over the cells still running, so every cell has a reading at every stage before any cell goes
further. At a look each cell's **first n** Java games (episodes 1..n; a failed attempt is stored and replayed,
never counted) are compared with its whole sim arm (8,000 games; the look waits for it). Statistic: Java − sim
of the win share, unpooled two-proportion SE, z. Implemented in
`tools/validation/checkpoint_parity_campaign.py` (`take_look`), tested in `tests/test_checkpoint_parity_campaign.py`.

1. **Valid reading** (per cell): at least 95 % of policy decisions sent `exact` (the sim's chosen move and Java's
   move for that key have the same end state). A cell below it is **void** and stops at the look; its gap is a
   `T-` line. In a valid cell every chosen move not `exact` (`end_state`, `fallback`), every mask / odds / MP
   difference, every `no_enemy` and `continued` turn class is named with a cause at close-out (a new class: a
   `T-` line). `end_state_differs` on a key the policy did not choose is T-881, counted, not a mismatch.
2. **Gap** (per cell): |z| of the win share ≥ **3.3 / 3.0 / 2.65** at looks 1 / 2 / 3. The cell stops collecting.
   Per-cell type-I error 0.011 over the three looks (simulated: p = 0.8, 8,000 sim games, 200,000 runs), about
   0.064 for the family of six; power at look 3 (SE ≈ 1.07 points at 80 %): 50 % at a 2.8-point gap, 80 % at
   3.7 points.
3. **Pooled shift**: the equal-weight mean of the running cells' differences, SE from theirs, |z| ≥
   **3.0 / 2.6 / 2.1** (type-I 0.042); at look 3 about 1.3 points at 80 % power. Reported, stops nothing.
4. **Agrees within 4 points** (per cell): look 3 reached without a gap and the 90 % interval (diff ± 1.645 SE)
   inside ±4 points (at 1,700 games: |diff| ≤ ~2.2). A cell that reaches look 3 without either reads
   **inconclusive** with its difference.
5. **Secondary**: loss share and mean rounds against the look-3 boundary 2.65 (reported each look); a crossing is
   a `T-` line with the games that show it, not a gap verdict. Draw share, damage dealt / taken reported.
6. **For the retrain**: "sim results carry over to Java" when no cell is a gap and there is no pooled shift;
   otherwise the gap cells (and the shift) are named and the retrain is held pending their cause, the
   recommendation going to the director.

Expected cost: ~10,200 Java games at 8-16 s each (≈ 1 s JVM start + ≈ 0.85 s a round), ≈ 34 JVM-hours: ~9 h
at 4 JVMs, look 1 after ~2,400 games (~2.5 h). Early gap stops shorten it.

## Collection

<!-- filled when launched -->

## Results

<!-- close-out -->

## Close-out

<!-- commands, filled when launched -->

## Next steps

<!-- close-out -->
