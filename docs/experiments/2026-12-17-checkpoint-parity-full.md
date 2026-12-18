# Checkpoint parity, full measurement: six trained policies against the real Java Princess (T-083)

> **Bottom line** — *Checkpoint parity, full: six policies vs Java Princess (T-083)* · kind `validation` · verdict `confirmed`
> **Q:** Does each of six sim-trained checkpoints win as often against the real Java Princess as in the sim, now that starts and round endings are Java's?
> **A:** Yes: 1,700 Java games a cell, all six within 4 points (largest −1.9 Hunchback), pooled −0.06 ± 0.46, every policy move exact. Hunchback games run 0.8 rounds longer in Java: more 40-round draws (T-990).

Date: 2026-12-17 · Status: closed (collection finished 21:01, 10,200 Java games in 13.2 h; closed on branch `t083-closeout`)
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

Root `runs/outcome_parity/checkpoint-parity-full-1217/` (`$R` below): `plan.json` (cells, checkpoints, stages,
boundaries), `lanes` (JVMs at once, read before every batch, at most 4), one directory per cell in
`checkpoint_parity.py`'s layout (`java.jsonl`, `sim.jsonl`, `java_games/<k>.json.gz` with every Java
observation and per-decision check, `failed_<k>_<attempt>.json.gz`, `meta.json`), `looks.json` (written by the
driver at each look), `progress.log` (Java: games per cell, rate over the last hour, JVMs, ETA to the last stage,
every 5 min; looks), `sim1.out` .. `sim3.out`, `java_driver.out`, `start.sh`.

- **Pinned code**: `$R/code-6fbd97d/` = `git archive 6fbd97d` (this branch's commit with the rule and the driver;
  sim tree = master `e51e6d7`), read only, with `PINNED_COMMIT` and the compiled pathfinder copied from the main
  checkout (fingerprint `01c7b9d41b523feb`, `pathfind_status` "built from these sources"). The processes run
  with that directory as cwd: the checkpoints' configs name `megamek_dir: ../megamek`, which the env reads the
  `.board` files through, so `$R/megamek` is a symlink to the megamek checkout. (A first start ran from `$R`:
  the Desert cells failed on the board and the Preta sim arm loaded the embedded Woodland for 111 games; those
  records are kept in `$R/discarded/`, not counted.)
- **megamek** `6463b6e96d` (the symlink's checkout, `--megamek-dir $R/megamek`); auto-wake off (above).
- **Jobs** (workstation): `t083-full-java` (cap 6 G: driver ~0.6 G, up to 4 JVMs at `-Xmx512m`),
  `t083-full-sim1` (treb, locust), `-sim2` (hbk, jenner), `-sim3` (preta, urbie), 1 G each (0.56 G measured).
  Sim arm ≈ 5 games/s a process: all six cells in well under an hour.

```bash
R=/home/jhyde/projects/megamek-gym/runs/outcome_parity/checkpoint-parity-full-1217
$R/start.sh status                       # counts, exact share, z per cell, pooled, last progress lines
tail $R/progress.log                     # rate, ETA, looks
echo 4 > $R/lanes                        # JVMs at once from the next batch (2 at the start)
cd ~/projects/megamek-gym && poetry run python ws.py stop t083-full-java    # stop (games in flight are replayed)
$R/start.sh java                         # resume the Java arm (stored games skipped, looks kept)
$R/start.sh sim                          # resume the sim arm (only if a sim*.out did not end in "done")
```

## Results

**First games (exactness check at launch, 07:59):** Java Trebuchet 59 games, 100 % of policy moves `exact`
(0 `end_state`, 0 `fallback`, no mask / odds / MP difference on a chosen decision); 3 `end_state_differs` on
keys not chosen (T-881), 3 continued turns, 1 `no_enemy` turn (sent `exact`). Sim arm: 1 decision of ~4,600
(~1,300 games) with `input_differs` (Trebuchet episode 28, decision 15, round 16: the opponent fell in its own
move and a crit destroyed its right-torso SRM 6; the exporter writes that weapon as not destroyed, so the
rebuilt known-reply `dmg_to_rl` plane differs in 9 cells; the greedy action is the same from both inputs).
By 08:05 three such decisions (Trebuchet episodes 28 and 1,460, Hunchback 1,657),
all of this class (the opponent has a weapon in `weapons_hit_this_phase`), each with the same greedy action from
the live and the rebuilt input. A round-trip gap of the input check, not of the sim: T-888. To classify one at
close-out (the main checkout's interpreter, cwd `$R/code-6fbd97d`):
`MEGAMEK_WS=off PYTHONPATH=. python $R/diffcheck.py <checkpoint> <episode> ...` prints each differing
decision, its segments, whether the action is the same, and the units' weapons hit this phase. The sim arm decides from the rebuilt input (as the
Java arm does), so the comparison stays symmetric; the close-out counts every such decision.

<!-- close-out -->

### Look 3 (final; 1,700 Java games a cell against 8,000 sim games)

Computed from the records (`<cell>/java.jsonl`, `sim.jsonl`: episodes 1..1,700 and 1..8,000, each once) with an
independent script; every number equals `looks.json` look 3 (written by the driver) to the shown precision.
Win share, Java − sim, unpooled SE; 90 % interval = diff ± 1.645 SE.

| cell | Java win | sim win | diff ± SE | z (bound 2.65) | 90 % interval | loss J / S (z) | draw J / S (z) | rounds J / S (z) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `treb` | 85.59 | 85.14 | +0.45 ± 0.94 | +0.48 | −1.10 .. +2.00 | 10.8 / 10.9 (−0.15) | 3.6 / 4.0 (−0.65) | 9.98 / 10.09 (−0.80) | agrees within 4 |
| `hbk` | 67.24 | 69.10 | −1.86 ± 1.25 | −1.49 | −3.92 .. +0.19 | 21.7 / 22.3 (−0.57) | 11.1 / 8.6 (+3.04) | 13.33 / 12.57 (**+2.94**) | agrees within 4 |
| `preta` | 87.88 | 87.54 | +0.34 ± 0.87 | +0.39 | −1.09 .. +1.78 | 9.8 / 10.1 (−0.42) | 2.4 / 2.4 (−0.02) | 14.48 / 14.73 (−1.43) | agrees within 4 |
| `locust` | 78.88 | 78.01 | +0.87 ± 1.09 | +0.80 | −0.93 .. +2.67 | 20.3 / 21.4 (−1.00) | 0.8 / 0.6 (+0.89) | 15.57 / 15.51 (+0.36) | agrees within 4 |
| `jenner` | 73.41 | 72.89 | +0.52 ± 1.18 | +0.44 | −1.42 .. +2.47 | 23.6 / 24.0 (−0.34) | 3.0 / 3.1 (−0.30) | 9.81 / 9.81 (−0.03) | agrees within 4 |
| `urbie` | 52.53 | 53.20 | −0.67 ± 1.33 | −0.50 | −2.86 .. +1.52 | 21.1 / 21.8 (−0.58) | 26.4 / 25.1 (+1.11) | 23.30 / 23.11 (+0.55) | agrees within 4 |
| **pooled** (equal weight) | | | **−0.06 ± 0.46** | −0.13 (bound 2.1) | | | | | no shift |

Damage dealt / taken per game (Java / sim) agree within 3 points in every cell (e.g. Trebuchet 130 / 130 and
41 / 42, Hunchback 121 / 121 and 62 / 61, UrbanMech 63 / 65 and 39 / 39). Earlier looks (from `progress.log`):
no cell near its bound (largest |z| 0.97 at look 1, 1.21 at look 2, both Hunchback), pooled −0.06 ± 0.88 and
−0.03 ± 0.58; no cell was stopped (`looks.json` `stopped: {}`). The Hunchback's rounds z read +2.78 at look 1 and
+2.21 at look 2.

Against the predictions: every cell within ±3 of the sim (largest −1.86, Hunchback) and the pooled difference
inside −2 .. +1: both held. The predicted first gap (Jenner, then the long games) did not appear: the Jenner reads
+0.52. Exactness held above the prediction: 100 % in every cell, the Jenner included.

**Sensitivity, ejected pilots (T-960).** 13 Java games raised `KeyError: 'Pilot Unnamed'` (Jenner 7, Locust 3,
Trebuchet 2, UrbanMech 1; `progress.log` "retry" lines, `<cell>/java_games/failed_<k>_0.json.gz`, every failure
of the campaign): in each the opponent's mek is gone from Java's last observation and only its ejected pilot is
left (owner 1, off the board), the RL unit alive, so each was a won game, and Java played on. The driver replayed
each start: 11 replays won again, Jenner 3 lost and UrbanMech 1,536 drew. Scored as wins: Jenner 73.47
(+0.58 ± 1.18, z +0.49), UrbanMech 52.59 (−0.61 ± 1.33), other cells unchanged, pooled −0.04 ± 0.46 (z −0.08).
No verdict changes.

### Valid readings and the other measures (Java arm, look 3, from `looks.json` and the game files)

| cell | policy decisions | `exact` | `end_state` / `fallback` | mask / odds / MP differs | `end_state_differs` (not chosen) | `continued` | `no_enemy` (all `exact`) | sim `input_differs` |
|---|---|---|---|---|---|---|---|---|
| `treb` | 16,933 | 16,933 | 0 / 0 | 0 / 0 / 0 | 75 | 130 | 10 | 7 |
| `hbk` | 22,510 | 22,510 | 0 / 0 | 0 / 0 / 0 | 4 | 220 | 15 | 1 |
| `preta` | 24,544 | 24,544 | 0 / 0 | 0 / 0 / 0 | 63 | 88 | 39 | 2 |
| `locust` | 26,440 | 26,440 | 0 / 0 | 0 / 0 / 0 | 10 | 263 | 21 | 6 |
| `jenner` | 16,628 | 16,628 | 0 / 0 | 0 / 0 / 0 | 195 | 145 | 22 | 2 |
| `urbie` | 39,147 | 39,147 | 0 / 0 | 0 / 0 / 0 | 0 | 64 | 24 | 3 |

All six readings are valid (100 % `exact`, rule 1). The non-zero classes, each named:

- **`end_state_differs`** (a key the policy did not choose whose MP / hexes moved differ; 347 decisions): all at
  hexes next to a board corner, read from the game files' `check.end_state`: Desert Mountain 2 (1,1) facing 0 in
  71 of the Trebuchet's 75 (the pilot's T-881), (1,4) / (1,5); Woodland (0,1) and (1,3) by the north-west corner
  and (13,15) by the south-east (Jenner 132 at (1,3) facing 1). Never chosen. The same class as T-881, on a second
  board: T-881 now names both.
- **`continued`** (910 turns): Java's further movement turn after a mid-move fall (`mp_used` > 0), which the sim
  never asks for (T-224); the tool answers without the policy, as in the pilot. No `no_enemy_continued`.
- **`no_enemy`** (131 turns, all sent `exact`, no mask difference): the opponent destroyed in its own move earlier
  in the round; Java asks the RL unit, as the sim does since T-012.
- **Sim `input_differs`** (21 decisions in 48,000 games, 686,621 decisions; the rule wanted 0): every one replayed
  with `$R/diffcheck.py` (episodes listed at the end): in all 21 the opponent has a weapon in
  `weapons_hit_this_phase`, and the rebuilt input writes it as usable: `known_reply.dmg_to_rl` (14, the kzero
  cells), `enemy1.weaponN.unusable` and the range-quality planes that read it (7). The class of T-888, wider than
  first logged. 19 of 21 give the same greedy action from both inputs; Locust 1,148 and 2,783 (both beyond the
  Java arm's 1,700) do not. Not a sim difference; too rare to move a share (2 decisions in 8,000 games).
- **`failed_*`**: the 13 ejection games above; no other failure.

### Hunchback Desert: game length (rule 5)

Rule 5 makes the rounds crossing (z +2.94 against 2.65) a `T-` line with the games that show it, not a gap
verdict; draws (+2.5 points, z +3.04) are "reported". From the records:

- **Cap draws.** Java ends 144 of 1,700 games at the 40-round cap (8.47 %), the sim 510 of 8,000 (6.38 %; z
  +2.88). Decomposed, 0.61 of the +0.76 rounds is the cap share and 0.15 the length of the games that end
  (10.87 against 10.71 rounds). Draws by mutual destruction are equal (2.6 against 2.2 %).
- **They are not parking.** Java's cap games are contact games: 2 of 144 without damage either way, 79 dealt and
  84 taken on average (the sim's cap games: 75 and 84). From Java's per-round records, first damage in round 3
  (median), the last in round 10, none after round 20 in 77 % of them: a fight that stops, both units alive.
- **Part of it is the starts.** On the same 1,700 starts the sim also caps more (7.24 %, against 6.14 % in its
  episodes 1,701..8,000, z +1.57) and wins less (67.0 against 69.7 %, z −2.08). Paired on those starts Java − sim
  is +0.24 win points and +0.44 rounds (z +1.39); cap games 136 Java-only against 115 sim-only (8 both, z +1.33).
  The Java arm's first 1,700 starts happen to be draw-prone; against them Java's excess is within noise.
- **Which side lives longer.** Neither: in games both arms won, Java's games last 0.14 rounds longer (10.53 / 10.38), in
  games both lost 0.15 (12.94 / 12.78). The excess is not one side surviving longer but more fights that stop.

The cheapest next step is the sim's per-round damage on the same 1,700 starts (the sim arm stores outcomes only),
to compare when its cap games stop with Java's: T-990.

### Not of this rule, seen on the way

The UrbanMech `sb1202` checkpoint wins 53.2 % on this tree (sim arm, 8,000 games) against 78.5 % at its own
2026-12-04 tree, with 25 % draws; the other five cells are within 3.5 points of their own evals. A fact about the
sim versions in between, not about Java (Java agrees with this tree). It is the scoreboard retrain's to absorb.

## Conclusion

Rule 1: all six cells valid (100 % of 146,202 policy moves exact). Rule 2: no gap at any look. Rule 4: every cell
reached look 3 with its 90 % interval inside ±4 points: **all six agree within 4 points**, the Hunchback the
closest (−3.92). Rule 3: no pooled shift (−0.06 ± 0.46). Rule 5: one secondary crossing, the Hunchback's mean
rounds (cap draws, above): T-990. Rule 6: **sim results carry over to Java** for these six open-board cells; the
retrain is not held on transfer grounds. With the ejection games scored as wins nothing changes.

What it does not say: boards with water, bridges or buildings (BattleForce 2, Downtown) are not measured, and a
difference under ~2 points in a cell (the 90 % intervals' half-width) cannot be excluded.

## Next steps

1. T-990: Hunchback Desert's extra cap draws in Java, the sim's per-round damage on the same starts (S).
2. T-960: end the game in the bridge when the last enemy mek's pilot ejects (S); until then a parity collection
   replays such games (13 of 10,200 here).
3. T-888 (renumbered from the branch's T-886, which master had taken): the exporter's weapon hit this phase.

Close-out notes: `$R/diffcheck.py` output for the 21 `input_differs` decisions (episode, decision, round,
segments, same action, weapons hit this phase), Trebuchet 28 / 1,460 / 2,357 / 3,703 / 4,474 / 4,837 / 5,574,
Hunchback 1,657, Preta 4,426 / 6,579, Locust 1,148 / 2,783 / 4,244 / 4,548 / 5,405 / 5,882, Jenner 376 / 1,977,
UrbanMech 2,204 / 5,073 / 7,611; opponent weapons hit this phase in each.

<!-- close-out -->
