# UrbanMech Desert pocket: is going into the open early worth it?

> **Bottom line** — *UrbanMech Desert pocket: going into the open early* · kind `diagnostic` · verdict `inconclusive`
> **Q:** Is a scripted early move into the open, then the policy's own play, worth W-L for the UrbanMech Desert pocket starts?
> **A:** Even by the rule: best opening +5.0 W-L for the reply policy, +8.4 for reach. The Hunchback control failed (+0.5 vs at least +15), so this is a lower bound, not a ceiling.

Date: 2026-12-07 · Status: **concluded 2026-12-07** — **even** by the committed rule: forcing the UrbanMech reply checkpoints out
of the pocket into the open adds many wins and almost as many losses (best opening `go:2,4`: ΔW +21.4 ± 1.3, Δ(W − L)
+5.0 ± 2.1 per 100 pocket games, > 0 on all four checkpoints, short of the +10 for "pays"). The method's control
**failed** (Hunchback reach: best opening Δ(W − L) +0.5 ± 2.1 against the +15 required), so the arms are a lower bound
on what a learned opening is worth, not a ceiling. Design committed (`d4d5523`) before any quoted number.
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

Workstation, 2026-12-07 10:40–11:05 PST, worktree `urbie-opening` at `d4d5523` (= master `d753ced` + the entry and
the tool; `git diff 425b7e3 d753ced -- megamek_gym/` empty), compiled pathfinder built into a scratch dir (fingerprint
`f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`, no fallback warning in any log), 6 worker processes, one torch
thread each. One command per checkpoint (`runs/analysis/urbie_opening_1207/run.sh`), all exit 0, 106–221 s each:

```bash
pocket_opening.py --checkpoint runs/<run>/checkpoints/latest.pt \
  --arms policy go:2,4 hold:2,4 go:0,5 hold:0,5 go:3,4 hold:3,4 --seeds 1-2000 --workers 6 --out <tag>.json.gz
```

501 pocket seeds of 2,000 per checkpoint (the same 501 for all eight), 7 arms: 28,056 games. Records (gitignored):
`runs/analysis/urbie_opening_1207/<tag>.json.gz` (every game), `<tag>.txt` (the tool's print), `table.py` →
`table.txt` (gate, per checkpoint and pooled rule table).

**Gate passed.** The `policy` arm equals the stored `loss_anatomy.py run` records on every one of the 251 pocket seeds
≤ 1,000 of all eight checkpoints (outcome, rounds, `round_series`, start hexes): 2,008 / 2,008.

## Results

Paired against `policy` on the same seed, points per 100 pocket games, ± 1 SE. ret = mean discounted return under
the checkpoint's own reward at the trained γ 0.9.

### Per checkpoint (policy, best opening by Δ(W − L))

| Checkpoint | `policy` W / L / D | its stand % | best opening | its W / L / D | ΔW | Δ(W − L) | Δret 0.9 |
|---|---|---|---|---|---|---|---|
| Hunchback reach 9401 | 29 / 25 / 447 | 88.4 | `hold:0,5` | 107 / 110 / 284 | +15.6 ± 2.0 | −1.4 ± 3.3 | −0.109 |
| Hunchback reach 9402 | 22 / 15 / 464 | 92.6 | `hold:2,4` | 104 / 78 / 319 | +16.4 ± 1.8 | +3.8 ± 2.8 | −0.031 |
| UrbanMech pred 9401 | 44 / 24 / 433 | 86.0 | `hold:0,5` | 194 / 120 / 187 | +29.9 ± 2.4 | +10.8 ± 3.7 | +0.207 |
| UrbanMech pred 9402 | 180 / 132 / 189 | 34.9 | `go:2,4` | 239 / 167 / 95 | +11.8 ± 2.9 | +4.8 ± 4.9 | +0.070 |
| UrbanMech oracle 9401 | 117 / 80 / 304 | 59.3 | `go:3,4` / `hold:2,4` | 228 / 164 / 109 | +22.2 ± 2.7 | +5.4 ± 4.4 | +0.072 |
| UrbanMech oracle 9402 | 178 / 101 / 222 | 41.3 | `go:3,4` | 255 / 142 / 104 | +15.4 ± 2.5 | +7.2 ± 4.1 | −0.024 |
| UrbanMech reach 9401 | 1 / 1 / 499 | 99.6 | `go:2,4` | 184 / 119 / 198 | +36.5 ± 2.2 | +13.0 ± 3.4 | +0.179 |
| UrbanMech reach 9402 | 12 / 9 / 480 | 94.8 | `hold:2,4` | 160 / 123 / 218 | +29.5 ± 2.2 | +6.8 ± 3.5 | +0.144 |

### Pooled per group (decision rule)

| Arm | Hunchback reach (1,002 pairs) ΔW / Δ(W − L) / Δret | UrbanMech reply (2,004) | UrbanMech reach (1,002) |
|---|---|---|---|
| `go:2,4` | +10.5 / −1.2 ± 1.9 / −0.131 | +21.4 / **+5.0 ± 2.1** / +0.071 | +25.0 / **+8.4 ± 2.1** / +0.124 |
| `hold:2,4` | +13.3 / −1.5 ± 2.1 / −0.112 | +20.1 / +4.2 ± 2.1 / +0.069 | +31.5 / +8.3 ± 2.4 / +0.152 |
| `go:0,5` | +11.5 / −3.0 ± 2.0 / −0.126 | +18.5 / +3.1 ± 2.1 / +0.043 | +11.7 / −0.5 ± 1.7 / −0.008 |
| `hold:0,5` | +15.5 / **+0.5 ± 2.1** / −0.093 | +16.5 / +1.8 ± 2.1 / +0.045 | +15.9 / +2.1 ± 1.8 / +0.065 |
| `go:3,4` | +19.9 / −9.0 ± 2.5 / −0.326 | +20.7 / +4.5 ± 2.1 / +0.044 | +33.5 / +4.0 ± 2.6 / +0.073 |
| `hold:3,4` | +23.0 / −8.6 ± 2.6 / −0.344 | +19.7 / +2.9 ± 2.1 / +0.030 | +32.3 / +0.9 ± 2.6 / +0.054 |

(ΔW SEs 1.1–1.5.) A* per checkpoint of the UrbanMech reply group under `go:2,4`: +9.0, +4.8, +3.2, +3.2 (pred 9401,
pred 9402, oracle 9401, oracle 9402).

- **Control: failed.** Hunchback reach A* = `hold:0,5`, +0.5 ± 2.1 (−1.4 / +2.4 per seed), against ≥ +15. The forced
  opening plus the reach policy does not reproduce the Hunchback pred's pocket result (W 64 / L 30 of its own games).
- **UrbanMech reply: even.** A* = `go:2,4`, +5.0 ± 2.1, > 0 on 4 / 4 checkpoints, below +10; no arm ≤ −5.
- **UrbanMech reach: even.** A* = `go:2,4`, +8.4 ± 2.1, > 0 on both seeds (+13.0 / +3.8), below +10.

### What the openings do (diagnostics, not in the rule)

- **The hand-back comes early, on sight.** Princess is in sight before the unit reaches its target in about half the
  games (UrbanMech: target reached in 52–69 %; `go` hands back on sight in 245–350 of 501, on arrival in the rest; `hold`
  hands back on sight in ~99 %, mean round 4.0–4.1, the Hunchback's 3.2–3.3). So `hold` barely differs from `go`: the
  opening is "walk out of the pocket for 2–3 rounds", after which the policy plays from where it stands. Neither arm
  holds the open hex once she is in sight.
- **They turn the pocket draws into fights.** UrbanMech reply checkpoints: first in sight by round 5 in 76–95 % of opening
  games (policy 43–79 %), cap-draw standoffs 13–35 % (policy 35–86 %). The fights split about 58 : 42 (UrbanMech reply
  `go:2,4` pooled: 948 W / 665 L), about the split of the reply checkpoints' own pocket fights (pred 9402 180 / 132,
  oracle 117 / 80 and 178 / 101: 58–64 %).
- **After the hand-back the policies partly walk back.** Hunchback reach: in the pocket or its mouth at round 6 in 80–93 %
  of `go` / `hold:2,4` / `hold:0,5` games, so the forced opening is mostly undone (its fights are the ones that start
  before it gets back; the open (3,4) arms, where it cannot get back in time, lose: −9). UrbanMech reply: 16–87 %
  (checkpoint-dependent); UrbanMech reach 9401 after `go:2,4` 39 %.
- **In the training reward's terms the openings are better paid for the UrbanMech.** Pooled Δret at γ 0.9 is positive
  for every UrbanMech arm except `go:0,5` reach (reply +0.030 to +0.071, reach up to +0.152; at γ 0.99 / 1 larger), and
  negative for every Hunchback reach arm. Per checkpoint the reply group is mixed: pred 9401 +0.15 to +0.21, the
  three others −0.10 to +0.11.

## Conclusion

By the committed rule, **even**: forcing the reply-informed UrbanMech out of the north-west pocket into the open
within its first 2–4 moves, then letting its own policy play, converts most of its pocket draws into fights it wins a
little more often than it loses — ΔW +16 to +21 and Δ(W − L) +1.8 to +5.0 per 100 pocket games over the six openings
(best `go:2,4`, +5.0 ± 2.1, positive on all four checkpoints). On the whole cell (the pocket is ~25 % of the start
hexes) that is about +5 wins and +1.3 W − L per 100 games. The reach UrbanMech, which never leaves the pocket interior,
gains slightly more (+8.4 ± 2.1). Prediction 2 (even, ΔW +10–20, Δ(W − L) +3–9) held; the control (prediction 1) did not.

What this establishes, worded to the arms:

- The six scripted openings, each followed by the checkpoint's own play, are **not a large win the policies leave on the
  table**: at most +5 (reply) / +8 (reach) W − L per 100 pocket games, short of the pre-registered "pays". Against
  [engage value](2026-12-04-desert-engage-value.md) (going round *after* she parks: −10 / −13) the early opening is the
  better of the two interventions — the sign flips — but neither is large.
- The openings are **better paid by the training reward** than the policies' own play for the UrbanMech (pooled Δret
  at γ 0.9 +0.03 to +0.07 reply, up to +0.15 reach), unlike the post-park go-round, where the reward preferred standing.
  A reward that already pays the opening more, and a policy that does not take it, is the signature of an exploration /
  credit gap, but a small one: the W − L at stake is a few points.

What it does not establish:

- **That no opening pays.** The control failed: the same machinery does not reproduce the Hunchback pred's own pocket
  result with the Hunchback reach policy (+0.5 against the +34 the pred's opening is worth). The main visible reason is
  the hand-back point: the policy gets the decision at first sight, ~round 3, and the reach Hunchback walks back into the
  pocket in 80–93 % of games. So these arms measure "a forced 2–3-round opening that the policy may then undo", a lower
  bound on a learned opening; a policy trained to commit to the open, and to fight from it, could be worth more (the
  Hunchback pred is the existence proof for its own unit, though its gain also includes reply-informed fighting).
- Why the UrbanMech does not commit — still open (the urbie-standoff entry's (a) / (b) / (c)); the small return gain
  says exploration is at least compatible with the data.

What it changes: the stall-price / budget arms now on the box are not chasing a large hidden win in the UrbanMech pocket
cell; read their pocket games against these numbers (≤ +5 W − L per 100 pocket games from an opening; ΔW +20).
Firing control / melee remain the levers for the fight itself (the fights split ~58 : 42 whether the policy or the
script started them).

### Predictions scored

1. Control passes, A* +20 to +30: **wrong** (+0.5 ± 2.1; best arm `hold:0,5`, as predicted a `hold` arm on 9401 only).
2. UrbanMech reply even, ΔW +10–20, Δ(W − L) +3–9, (3,4) worst, (2,4) / (0,5) best: **even right**, ΔW +16.5–21.4 (top
   above range), Δ(W − L) +1.8–5.0 (in range or just below); (2,4) best right, (3,4) worst **wrong** (`hold:0,5` worst);
   stand share ≤ 15 % under `hold` **wrong** (15–35 %).
3. Conditional on *pays*: not scored; the return reading came out positive for the openings anyway.
4. UrbanMech reach even or right: **right** (even, +8.4); `go` arms near 0: **wrong** for `go:2,4` (+8.4), right for
   `go:0,5` (−0.5); reach walks back after `go` (≥ 50 % pocket + mouth at r10): **mixed** (9401 `go:2,4` 40 %, 9402 83 %).
5. `hold` beats `go` in every group: **wrong** (`go:2,4` is A* for both UrbanMech groups; `hold` hands back on sight
   in ~99 % of games, so the two arms are close).

## Next steps

Proposed as BACKLOG rows, ranked:

1. **Pocket opening with a later hand-back** (repairs the failed control): the same tool with the script keeping the
   open hex through the first exchange (hand back after the first round in which either side fires, or a fixed round 6),
   Hunchback reach first: does it reach the Hunchback pred's +34? If yes, rerun the UrbanMech groups under it; if the
   UrbanMech reply gain stays ≤ +5 with a working control, the opening is genuinely worth little for the UrbanMech.
   Workstation, ~30 min code (a hand-back option) + ~25 min games.
2. **Read the box's stall-price arms on the pocket seeds** (`cnn-mir-urbie-desert-tc02x6m-ds1206` 9401 / 9402 exist):
   the tool's `policy` arm on seeds 1–2,000 — do they leave the pocket, and is their pocket W − L within the +5 / +8
   these openings give? Workstation, ~5 min per checkpoint; no rule needed beyond the comparison.
