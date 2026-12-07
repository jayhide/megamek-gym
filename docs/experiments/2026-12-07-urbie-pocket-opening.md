# UrbanMech Desert pocket: is going into the open early worth it?

Date: 2026-12-07 · Status: **in progress** — design, prediction and rule committed before any quoted number.
Git: megamek-gym worktree branch `urbie-opening` off master `d753ced` (no sim change since the standoff reading's
`425b7e3`: `git diff 425b7e3 d753ced -- megamek_gym/` must be empty, checked before the run), main checkout's venv
interpreter, compiled pathfinder built into a scratch dir from this tree. megamek: not used (no JVM). Workstation,
≤ 6 processes, one torch thread each. Eval-only scripted arms on existing checkpoints; no training, no sim change.

## Question

BACKLOG row "UrbanMech Desert: is the open worth it before Princess parks?" (from
[UrbanMech standoff vs the reply blocks](2026-12-07-urbie-standoff-pred.md) "Next steps" 1). On UrbanMech Desert
Mountain 2 mirror games that start in the north-west *pocket* (RL start hexes (0..4,0) (0..2,1), 251 of env seeds
1–1,000), the reply-informed UrbanMech holds at the pocket mouth ((0,2) / (0,3) / (1,3)) and never runs into the open
south of the ridge (0–2 % of pocket games by round 6), although it has 3–5 rounds of slack before Princess can reach her
park hex (4,3); the reply-informed Hunchback runs out by round 3 and wins the pocket games 64 / 30. **Is going into the
open early worth it for the UrbanMech?** If a forced opening pays, the hold is a learning failure (levers: stall price,
budget, exploration — the arms now on the box); if not, holding is the policy's best response under today's action
space (movement only).

## How this differs from the engage-value measurement

[Desert engage value](2026-12-04-desert-engage-value.md) (`tools/analysis/engage_value.py`) intervened *after* the
standoff had formed: from the policy's own standoff states (Princess already parked at (4,3) / (4,7), enemy static three
decisions out of sight) a street-distance walker went round to her, and every arm lost (Δ(W − L) −10 / −13). Here the
intervention is at the **start of the game, before she parks**: the first decisions go to a fixed hex in the open by the
fastest path, the fight (if any) starts while she is still walking up a lane. Same seeding (`env.reset(seed)`), same
greedy policy, same paired reading, same return sizing (`engage_value.game_terms`); a new driver because the trigger
(round, not standoff), the target (a fixed hex, not the enemy) and the path rule (rounds on the move graph, not street
distance) differ.

## Design

Tool: `tools/analysis/pocket_opening.py` (this branch, with `tests/test_pocket_opening.py`).

**Arms** (every arm on the same seeds, paired with `policy`):

| Arm | Plays |
|---|---|
| `policy` | the checkpoint, greedy (baseline) |
| `go:X,Y` | scripted on the fastest path to (X, Y) until the unit stands on it, the enemy is in sight at the decision, or round > 5; then the policy |
| `hold:X,Y` | as `go`, but the script also stays on (X, Y) facing the enemy until she is in sight at the decision or round > 12; then the policy |

Fastest path = among the legal destinations, the one with the fewest rounds left to (X, Y) on the empty board (the
pristine unit's move graph over (hex, facing), one `movement.enumerate_moves` per state), ties by higher success
probability, nearer the target, facing the enemy. In sight = `firing.unit_los` either way, units as they stand.
`go` asks "is being in the open early worth it if the policy then plays on" (the policy may walk back); `hold` asks the
same with the open position kept until contact, so a policy that would walk back cannot undo the opening.

**Targets: a small set, not one hex.** One scripted hex failing would only show that hex fails. Three hexes in the open
just south of the ridge, each reachable from every pocket start within the go cap, covering the three ways out:

- (2,4): the hex the Hunchback pred runs to (named in the row); 2–4 UrbanMech rounds from the pocket starts.
- (0,5): down the west column (the Hunchback pred / oracle 9402 hex); 2–3 rounds.
- (3,4): further east, beside Princess's park hex (4,3), watching the centre lane; 3–4 rounds.

So six opening arms per checkpoint (`go` / `hold` × three hexes).

**Checkpoints** (`latest.pt`, each with its own saved config: cap 40, `reward_mode: expected`, `draw_penalty 0.5`,
`gamma 0.9`):

- UrbanMech reply group (the question's subject, the mouth-holders): `cnn-mir-urbie-desert-pred-og1202` 9401 / 9402,
  `cnn-mir-urbie-desert-reachreply-og1202` 9401 / 9402.
- UrbanMech reach (stays in the pocket interior; rule applied, reported, not the headline): `cnn-mir-urbie-desert-sb1202`
  9401 / 9402.
- Control of the method: Hunchback reach `cnn-mir-hbk-desert-sb1202` 9401 / 9402 (its own pocket games are draws,
  W − L ≈ 0; the Hunchback pred's, from the same seeds, W 64 / L 30, W − L ≈ +34: the open is known to pay for the
  Hunchback when its policy chooses it).

**Games.** Env seeds 1–2,000, only those with a pocket RL start (≈ 500 per checkpoint; the start hexes are the same
for every checkpoint of a seed), greedy, 7 arms. A one-seed smoke said the paired Δ(W − L) SE is ~29 points per game,
so ≈ 500 pairs give ~5.5 per checkpoint, ~3.9 per pair of seeds, ~2.7 for the four reply checkpoints pooled.

**Gate.** The `policy` arm on seeds 1–1,000 must equal the stored `loss_anatomy.py run` records of the same
checkpoints (`runs/analysis/urbie_standoff_1207/`, `runs/analysis/standoff_pred_1207/`) game for game (outcome, rounds,
`round_series`). If not, the difference is reported and the tool's own policy arm is the baseline.

## Decision rule (pre-registered)

Statistic: paired Δ(W − L) of an opening arm against `policy`, points per 100 pocket games, pairs pooled within a
group. A* = the opening arm with the highest pooled Δ(W − L) in the group (best of six: biased up by about 1.3 SE).

**Control first (Hunchback reach, both seeds pooled).** *Method valid* if Δ(W − L)(A*) ≥ +15 and > 0 on each seed (the
forced opening plus a policy that did not choose it realises at least ~half of what the Hunchback pred's own opening
is worth). If the control fails, a negative UrbanMech result below is reported as **not decisive** (the method could
not realise the open even where it is known to pay); a positive one still counts (the arms are lower bounds).

**UrbanMech reply group (four checkpoints pooled; per checkpoint reported):**

| Best opening A* | Verdict |
|---|---|
| Δ(W − L) ≥ +10 and > 0 on at least 3 of the 4 checkpoints | **the open pays**: the hold is a learning failure |
| every one of the six arms Δ(W − L) ≤ −5 | **holding is right** against these six openings |
| between | **even**: the openings trade draws for a fight the unit is not better off in; ΔW of A* reported |

For *pays*: A*'s mean return at the trained γ 0.9 against `policy`'s on the same games: ≥ → **exploration / credit
failure** (the reward already pays the opening; PPO did not find it), below → **reward-design outcome** (the reward pays
the hold), with the gap quoted. For the other verdicts the return reading is reported, no branch.

The same rule is applied to the UrbanMech reach pair (two checkpoints; "≥ 3 of 4" read as "both"), reported beside it.
The wording of the conclusion is held to what the arms establish: a negative is "these six openings, played by these
policies after the hand-back, do not pay", not "no approach works".

## Prediction (written before any quoted number)

Seen before writing: one smoke of the tool on env seeds 1–60 for UrbanMech pred 9402 (18 pocket games, all seven arms;
every arm within ±1 paired SE of `policy`); nothing else.

1. **Control passes** (60 %): the Hunchback reach policy, put on (2,4) / (0,5) by round 2, fights from the open about as
   the pred does; A* Δ(W − L) ≈ +20 to +30, a `hold` arm (the reach policy, handed the decision out of sight, walks back
   towards the pocket in `go`).
2. **UrbanMech reply group: even** (45 %; *pays* 35 %, *right* 20 %): the openings convert most pocket draws into
   fights (pocket stand share 35–85 % → ≤ 15 % under `hold`) and add wins (ΔW +10 to +20) with nearly as many losses; A*
   Δ(W − L) +3 to +9. The UrbanMech is a 2 / 3-MP unit: in the open it cannot choose its range or step back out of
   sight, and the mirror fight is near even unless it gets the first shots. (3,4) is the worst target (next to her park
   hex, she arrives with the initiative of the hex), (2,4) / (0,5) the best.
3. **If pays**, the return reading says **exploration / credit** (55 %): a fight that the policy wins more than it loses is
   paid more than a 0.5 draw at round 40, even at γ 0.9, because the fight starts by round 5–8, not 30 rounds out.
4. **UrbanMech reach: even or right** (70 %): after `go` the reach policy walks back to the pocket (pocket + mouth at
   round 10 ≥ 50 % of games), so `go` arms are near 0; `hold` arms fight it out with a policy that never fought from
   there.
5. `hold` beats `go` on Δ(W − L) for every group (60 %).

## Runs

(to be filled)

## Results

(to be filled)

## Conclusion

(to be filled)
