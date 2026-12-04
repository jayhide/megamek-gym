# Desert ridge stand: what is engaging the parked Princess worth?

Date: 2026-12-04 · Status: **running** (design committed before any quoted measurement)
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

(filled in after the runs)

## Results

## Conclusion

## Next steps
