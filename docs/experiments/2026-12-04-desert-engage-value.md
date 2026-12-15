# Desert ridge stand: what is engaging the parked Princess worth?

> **Bottom line** — *Desert ridge stand: what engaging is worth* · kind `diagnostic` · verdict `measured`
> **Q:** From the UrbanMech / Hunchback Desert standoff states, do scripted engaging arms beat the policy's own stand?
> **A:** No, standing is right: every engaging arm adds wins but more losses (best -9.9 W-L UrbanMech, -12.8 Hunchback); the reward also prefers standing. The Desert draws are not headroom for a reward lever.

Date: 2026-12-04 · Status: **concluded 2026-12-04 (UrbanMech, Hunchback)** — **standing is right** for both units by the pre-registered rule: from the policy's own standoff states every go-round arm loses more than it wins against the policy's play (best arm, paired W − L: UrbanMech −9.9 ± 2.0, Hunchback −12.8 ± 2.1, both seeds each), and the reward pays standing more too. Engaging buys scoreboard wins (+16 per 100 standoff games) with more losses. Design committed (`c273040`) before any quoted number.
Git: megamek-gym: tool change `098f4aa` (`tools/analysis/engage_value.py`: standoff subset, `--skip-unstalled`); this
entry committed before any quoted number; measurements from a clean worktree at the entry's commit, compiled pathfinder
built for it, main checkout's venv interpreter. megamek: not used (sim only). Workstation, ≤ 6 processes. No training,
no rule change.

BACKLOG row "Desert ridge stand: what engaging is worth".

## Question

On Desert Mountain 2 a third of the UrbanMech and Hunchback mirror scoreboard games are draws in which Princess is
parked out of sight in the bowl at (4,3) (or (4,7)) behind the ridge while the RL unit stands north of it on (4,0) /
(3,0) (UrbanMech) or keeps moving along the north edge (Hunchback); Java's Princess does the same on the same states,
and no round cap ends these games ([desert parking](2026-12-04-desert-princess-parking.md),
[cap-80 reading](2026-12-04-scoreboard-cap80.md), carried over). **From the policy's own standoff states, what is it
worth to go round and fight instead?** W / L / D of scripted go-round behaviours against the checkpoint's own play on
the same seeds and states, and the same in the training reward's terms: is standing (a) the genuinely right call
because engaging loses, (b) a reward-design outcome (engaging wins more, the reward pays standing more), or (c) an
exploration failure (engaging wins more and the reward would already pay it)?

## Design

**Why no start-hex preset.** The Downtown measurement ([engage value](2026-11-24-engage-value.md)) pinned Princess to
the six cul-de-sac starts from which she parks. On Desert her parking does not depend on her start: against a unit
standing on (4,0) / (3,0) she parks from all 32 south-strip starts (parking entry Q5, carried over). What decides it is
the policy's stand. So the population is the checkpoint's normal random deployment (`--opp-starts all`), and the
reading is restricted to the games in which the **policy reached a standoff** (tool change `098f4aa`,
`summary.standoff_subset`). A standoff = no line of sight (firing-phase line, current heights) and the enemy in the same
hex for `--stall-rounds 3` decisions — opponent-agnostic (line of sight and the enemy's observed hex), the Downtown
definition unchanged. Until its first standoff decision a `hybrid` / `latch` game *is* the policy's game, move for
move, so on that subset every engaging arm starts from exactly the state in which the policy chose to stand. Games
without a standoff are the policy's game in every hybrid / latch arm (`--skip-unstalled` copies them; equality
tested on Desert, `tests/test_engage_value.py::test_skip_unstalled_copies_exactly_the_games_it_would_play`).

**Arms** (the tool's, unchanged; walker = step to the legal destination nearest the enemy by street distance — BFS over
hexes the unit can stand on, ≤ 2 levels per step, so it goes round the ridge, not over the level-4/6 face — facing
it, ending no nearer than R hexes when it has a choice):

| Arm | Plays |
|---|---|
| `policy` | the checkpoint, greedy (baseline) |
| `hybrid`, `hybrid:2`, `hybrid:3` | the policy, except standoff decisions, which the walker plays; the policy fights once there is line of sight |
| `latch`, `latch:2`, `latch:3` | as hybrid, but from the first standoff the walker plays the rest of the game |
| `walk`, `walk:2` | the walker from round 1 (context only: not from the policy's states; no rule attached) |

**Cells.** Primary: UrbanMech UM-R60 and Hunchback HBK-4G mirror, Desert Mountain 2, `sb1202` checkpoints, both seeds
(`cnn-mir-urbie-desert-sb1202__9401__20261204_055236`, `__9402__20261204_055255`,
`cnn-mir-hbk-desert-sb1202__9401__20261204_023455`, `__9402__20261204_023603`; `latest.pt`). Secondary if cheap, no
rule attached: Preta and Locust Desert `sb1202`, both seeds. Every checkpoint with its own saved config (40-round cap,
`reward_mode: expected`, `draw_penalty 0.5`, `time_cost 0`, `gamma 0.9`). **2,000 games per checkpoint** (env seeds
1000–2999), every arm on the same seeds; greedy; 6 worker processes.

**Returns.** The tool's sizing: mean discounted return from round 1 under the checkpoint's own reward at `gamma` 0.9
(trained), 0.99, 1.0; against `policy`, the smallest `time_cost` / `draw_penalty` at which the arm's return reaches the
policy's. Reported on the standoff subset (the decision in question) and over the whole cell.

## Decision rule (pre-registered)

Per unit, on the standoff subset **S** (games in which the policy reached a standoff), the two seeds pooled, each seed
also reported. "Best engaging arm" = the highest paired W − L difference vs `policy` among the six hybrid / latch arms
(best of six biases it up by about one SE; with ~600 games per seed in S the paired SE is expected near 3 points per
seed, 2 pooled).

| Best engaging arm on S, paired, pooled | Verdict |
|---|---|
| W − L ≥ +10 points vs `policy`, and > 0 on each seed | **engaging pays**: the draw is forgone headroom for the unit |
| every arm W − L ≤ −5 points | **standing is right**: engaging loses more than it wins; the draw is a correct refusal for a movement-only agent |
| between | **even**: engaging turns draws into a fight the unit is not better off in; the scoreboard gain is its win difference, reported |

Then, for *pays* and *even*, the reward reading at the trained `gamma 0.9` on S: the best arm's mean return ≥
`policy`'s → **exploration failure** (the reward already pays engaging; PPO did not find it); below → **reward-design
outcome**, with the break-even `time_cost` and `draw_penalty` quoted (and whether either is ≤ 0.2 / ≤ 1.0, the values
already run in this project). For *standing is right* the return reading is reported, no branch.

## Predictions (written before any quoted measurement)

Seen before writing: one 12-game timing smoke on the UrbanMech 9401 checkpoint (main checkout, Python pathfinder:
`policy` 7 / 2 / 3, `latch` 7 / 5 / 0, three standoff games); nothing else.

1. S is ~25–35 % of games for both units (the cap-40 draw shares 27–32 %, carried over), and the policy's S games are
   ≥ 85 % draws.
2. **UrbanMech: even** (50 %): an AC/10 duel entered by walking three turns round the west flank into a unit that
   sees it come; best arm W − L within ±10 of `policy`; the best arm wins ~40 % of S, loses ~40 %. *Pays*: 30 %; *right*:
   20 %.
3. **Hunchback: pays** (45 %; *even* 40 %, *right* 15 %): AC/20 at 2 turns' walk; best arm W − L ≈ +10–15 on S. The
   BACKLOG row's guess (+5–10 W for the Hunchback, not for the UrbanMech) is the same direction.
4. Reward: at `gamma 0.9` the policy's standing is the better-paid choice on S for both units (**reward-design
   outcome**, 75 %), as on Downtown: the fight starts several rounds after the decision to go, a draw costs only the
   discounted 0.5 at round 40. Break-even `time_cost` 0.05–0.2 per round; no `draw_penalty` ≤ 5 does it at `gamma 0.9`.
5. Latch arms beat hybrid arms on S (the policy, given back the decision in sight of a parked Princess, walks back to its
   stand hex): best arm is a latch arm for both units (55 %).

## Runs

Workstation, 2026-12-04, after the design commit `c273040`. Clean worktree at `c273040` (`megamek_gym/` identical to
`32d20b7`; last sim commit `48b8cbe`, games identical to the checkpoints' sim `39f3d84` by the cap-80 entry's hash
check, carried over), compiled pathfinder built for it (fingerprint `82d9db2d1d6c7169`; no fallback warning in any
worker log), main checkout's venv interpreter, 6 worker processes, ~6 min per checkpoint. One command per checkpoint
(`runs/analysis/desert_engage_1204/run.sh`):

```bash
engage_value.py --checkpoint runs/<run>/checkpoints/latest.pt \
  --arms policy hybrid hybrid:2 hybrid:3 latch latch:2 latch:3 walk walk:2 \
  --opp-starts all --games-per-start 2000 --seed-base 1000 --workers 6 --skip-unstalled
```

A first launch died before any game (the worktree had no `../megamek` beside it, so the env found no Desert board
file); rerun with the symlink. Records (gitignored): `runs/analysis/desert_engage_1204/cnn-mir-<unit>-desert-sb1202_<seed>.json`
(summary + every game), `.txt` (the tool's print), `table.py` → `table_{urbie,hbk}.txt` (per-seed and pooled S tables,
returns), `park_cut.py` → `park_cut.txt` (the post-hoc parking sub-cut below). Preta / Locust (secondary) were queued behind in the
same script and stopped unread at the reporting point (no record kept): not measured. Every number below is **measured here** unless marked carried over.

## Results

### Standoff subset S (decision rule)

S = games in which the policy reached a standoff (out of sight, enemy in one hex for 3 decisions); every arm on the
same S games, paired with the policy's game. W / L / D on S; differences vs `policy` in points per 100 S games, ± 1 SE.

| Checkpoint | S (of 2,000) | `policy` on S | best arm (by W − L) | its W / L / D | ΔW | Δ(W − L) | latch (all R) Δ(W − L) |
|---|---|---|---|---|---|---|---|
| UrbanMech 9401 | 733 (36.6 %) | 110 / 24 / 599 | `hybrid` | 254 / 255 / 224 | +19.6 ± 1.8 | **−11.9 ± 3.0** | −19.8 to −28.9 |
| UrbanMech 9402 | 719 (36.0 %) | 119 / 25 / 575 | `hybrid:3` | 215 / 173 / 331 | +13.4 ± 1.6 | **−7.2 ± 2.7** | −21.4 to −28.5 |
| **UrbanMech pooled** | 1,452 | 229 / 49 / 1,174 | `hybrid` | 471 / 435 / 546 | +16.7 ± 1.2 | **−9.9 ± 2.0** | −20.6 to −28.7 |
| Hunchback 9401 | 977 (48.9 %) | 391 / 75 / 511 | `hybrid` | 546 / 357 / 74 | +15.9 ± 1.8 | **−13.0 ± 3.1** | −18.2 to −19.5 |
| Hunchback 9402 | 968 (48.4 %) | 378 / 49 / 541 | `hybrid:2` | 524 / 307 / 137 | +15.1 ± 1.8 | **−11.6 ± 2.8** | −19.1 to −29.0 |
| **Hunchback pooled** | 1,945 | 769 / 124 / 1,052 | `hybrid` | 1,085 / 688 / 172 | +16.2 ± 1.2 | **−12.8 ± 2.1** | −18.7 to −24.3 |

- **Rule: "standing is right" for both units.** Every one of the six hybrid / latch arms has a pooled Δ(W − L) ≤ −5
  (UrbanMech best −9.9, Hunchback best −12.8), and on each seed separately (worst-case best arm −7.2). Every arm adds
  wins (+10 to +27 per 100 S games) and more losses than that.
- Going round is a losing fight: of the games the engaging arms decide on S, the UrbanMech wins 50–55 % with `hybrid`,
  41–45 % with `latch`; the Hunchback 61 % with `hybrid` (against the policy's own 86 % of decided S games, many of
  them games where Princess later comes to it). `latch` (the walker fights) is worse than `hybrid` (the policy fights
  once in sight) on all four checkpoints: the fight goes better when the trained policy plays it.
- Standing off a little (`:2` / `:3`) does not rescue it (`hybrid:2` / `hybrid:3`: UrbanMech −15.4 / −10.1, Hunchback −14.0 / −16.2).
- Context, not in the rule (games not from the policy's states): `walk` / `walk:2` from round 1 lose 48–68 W − L
  points over the whole cell; on S, `walk:2` is −16.2 (UrbanMech) / −38.5 (Hunchback).

**Whole cell** (2,000 games; non-S games are the policy's own): best arm `hybrid` ΔW +7.2 / +4.9 (UrbanMech
9401 / 9402), +7.8 / +8.1 (Hunchback), Δ(W − L) −4.3 / −2.9, −6.3 / −6.0 (± 1.0–1.5). The policy over 2,000 games:
UrbanMech 1,095 / 237 / 668 and 1,085 / 272 / 643; Hunchback 1,173 / 291 / 536 and 1,149 / 283 / 568 (scoreboard
2 × 1,000 on other seeds: 53.5–54.6 / 53.6–58.5 % wins, carried over).

### Where the standoffs are

First-standoff hexes (RL unit / Princess) of the policy's S games: UrbanMech (4,0) / (4,3) 265 + 350, (3,0) / (4,3) 175
(9401), (2,0) or (2,1) / (4,3) 49 (9401) / 98 (9402) — the parking entry's stand; the rest elsewhere ((8,3) / (11,4), (6,3) / (6,5), …).
Hunchback: S is broader than the parking: (9,2) / (8,5) 208 and (8,3) / (8,5) 186 are the largest single pairs (east
side, Princess briefly static, and the policy goes on to win many of those: 40 % of S games are policy wins); the
parking pairs (0,2) / (1,1) / (2,1) / (4,0) → (4,3) / (4,7) are ~40 %. The rule was written on S, so it stands; the
post-hoc cut below asks whether the parked states alone read differently.

### Post-hoc: the parked states only (not pre-registered)

S games whose first standoff had Princess on (4,3) or (4,7) (`park_cut.txt`): UrbanMech 495 + 471, Hunchback 375 + 418.
There the policy draws 99 % (UrbanMech 5 / 6 / 955, Hunchback 16 / 7 / 770, pooled).

| Unit (pooled) | arm | W / L / D | ΔW | Δ(W − L) | return, γ 0.9 (policy ≈ 0.00) |
|---|---|---|---|---|---|
| UrbanMech | `hybrid` | 234 / 333 / 399 | +23.7 ± 1.4 | −10.1 ± 2.5 | −0.059 |
| UrbanMech | `latch:3` | 362 / 567 / 37 | +37.0 ± 1.6 | −21.1 ± 3.1 | −0.211 |
| Hunchback | `latch:2` (best) | 356 / 397 / 40 | +42.9 ± 1.8 | −6.3 ± 3.5 | −0.320 |
| Hunchback | `hybrid` | 281 / 435 / 77 | +33.4 ± 1.8 | −20.6 ± 3.3 | −0.388 |

Same reading on the parked states alone: the best arm is −6 (Hunchback `latch:2`, within 2 SE of even; here a latch arm is best) to −10 (UrbanMech); going
round to a parked Princess wins 41 % (UrbanMech `hybrid`) to 47 % (Hunchback `latch:2`) of the games it decides.

### In the training reward's terms

Pooled S, mean discounted return from round 1 under each checkpoint's own reward (`expected`, `draw_penalty 0.5`,
`time_cost 0`); break-even = the smallest `time_cost` / `draw_penalty` at which the arm's return reaches the policy's.

| Unit | γ | `policy` | `hybrid` | gap | break-even `time_cost` | break-even `draw_penalty` |
|---|---|---|---|---|---|---|
| UrbanMech | 0.9 (trained) | +0.234 | +0.190 | 0.044 | 0.112 | 7.4 |
| UrbanMech | 0.99 | +0.307 | −0.051 | 0.358 | 0.072 | 1.73 |
| Hunchback | 0.9 (trained) | +0.747 | +0.498 | 0.249 | 0.319 | 55 |
| Hunchback | 0.99 | +1.491 | +0.858 | 0.633 | 0.080 | 2.59 |

Every engaging arm's return is below the policy's at every γ (UrbanMech 0.04–0.29 at γ 0.9 over the six arms,
Hunchback 0.25–0.44). The reward and the outcome agree: standing is both the better-paid and the better-scoring choice
in W − L. A lever large enough to make the reward prefer engaging (`time_cost` ≥ 0.11 / 0.32 per round at γ 0.9; no
feasible `draw_penalty`) would pay the agent to trade W − L for wins.

### Against the prediction

| Prediction | Measured | |
|---|---|---|
| 1. S 25–35 % of games, policy ≥ 85 % draws on S | UrbanMech 36 %, 81 % draws; Hunchback 48 %, 54 % draws (the trigger also catches transient east-side stalls) | wrong for the Hunchback |
| 2. UrbanMech *even* | *standing is right* (−9.9 ± 2.0) | wrong |
| 3. Hunchback *pays* (+10–15 W − L) | *standing is right* (−12.8 ± 2.1) | wrong (sign) |
| 4. Policy better paid at γ 0.9; `time_cost` 0.05–0.2; no `draw_penalty` ≤ 5 | better paid; `time_cost` 0.11 (UrbanMech) / 0.32 (Hunchback); `draw_penalty` 7.4 / 55 | half (Hunchback's `time_cost` above range) |
| 5. Latch beats hybrid | hybrid best on W − L in 4 / 4 checkpoints (latch wins more, loses more) | wrong |

## Conclusion

**Standing is the right call against this Princess, not a reward artifact or an exploration failure** — for the
UrbanMech and the Hunchback on Desert Mountain 2, as far as scripted go-round arms can measure it. From the very states
in which the `sb1202` policies chose to stand, going round to the parked Princess (and letting the policy fight once in
sight, or the script throughout) wins more games (+16 per 100) and loses more than that (Δ(W − L) −10 / −13 pooled,
every arm, every seed). The training reward agrees with the outcome: standing is also the better-paid choice.

- The draw share of the Desert cells is therefore **not headroom a reward lever should chase**: a `time_cost` large
  enough to flip the reward (≥ 0.11 / 0.32 per round) would buy scoreboard wins with more losses. The Downtown
  cul-de-sac was the opposite case (engaging 55 : 45, W − L level, [engage value](2026-11-24-engage-value.md)); the
  difference is the terrain: here the approach is round a ridge into a bowl Princess holds.
- What this does not rule out: a policy *trained* to make this approach may fight it better than a walker plus a policy
  that never trained on it (the arms are lower bounds; `hybrid` already beats `latch`, so the fighter matters). And the
  standoff remains a Princess-specific equilibrium under the design rule: against an opponent that comes round, the
  stand would not draw.
- For the scoreboard review: the BACKLOG row "Scoreboard reading of Princess-blind-spot draws (Desert)" now has its
  sizing — label, do not change the incentive (its recommendation stands, with this as the evidence).

## Next steps

Proposed as BACKLOG rows (not started), ranked:

1. **Desert standoff with firing control / melee** (no new arm now): the engaging fight is lost in the exchange, not
   the walk; re-run this tool's `hybrid` arm on the first firing-control and melee checkpoints of these two cells
   (workstation, ~25 min). Prediction: still ≤ −5 unless the new action wins the first exchange at the corner.
2. **Preta / Locust Desert** (secondary cells of this entry, not run): `runs/analysis/desert_engage_1204/run.sh <run>`,
   ~6 min per checkpoint at 6 processes; no rule attached.
3. Not proposed: a `time_cost` / `draw_penalty` training arm for the Desert cells (the measurement predicts it trades
   W − L for wins: a recipe change whose predicted result is a worse unit).
