# Desert standoff: why the reply blocks remove it for the Preta and Hunchback but not the UrbanMech

Date: 2026-12-07 · Status: in progress (design committed before any reading)
Git: megamek-gym worktree branch `urbie-standoff` off master `be4970c` (no sim change since the 2026-12-07 standoff
reading's `425b7e3`: `git diff 425b7e3 be4970c -- megamek_gym/` empty), main checkout's venv interpreter, compiled
pathfinder built into a scratch dir from this tree. megamek: not used (no JVM). Workstation, ≤ 6 processes, one torch
thread each. Offline reading of game records plus eval-only games; no training.

## Question

BACKLOG row "Why the pred block removes the Desert stand for Preta / Hunchback but not the UrbanMech" (from
[Desert standoff vs the reply blocks](2026-12-07-desert-standoff-pred.md) "Next steps" 1). On Desert Mountain 2 the
predicted-reply (pred) block and the Princess-reply oracle take the standoff share s from 19.6 → 4.4 / 4.1 (Preta) and
26.9 → 5.2 / 3.8 (Hunchback), with Δ(W − L) +12 to +28; on the UrbanMech (round-one checkpoints `og1202`,
[pred follow-ups](2026-12-05-pred-reply-followups.md) A) s goes 29.7 → 22.1 (pred: 29.2 / 15.0 per seed) and
19.6 (oracle: 22.1 / 17.2), Δ(W − L) ≈ +2. How do the three cells' games differ, and what does that establish about
the cause?

Candidate causes named by the row: unit speed (walk / run: Preta 6 / 9, Hunchback 4 / 6, UrbanMech 2 / 3, jump 2),
predictor accuracy, the parking hexes. Known confounds that records cannot remove: the UrbanMech reply checkpoints
were trained on another queue (`og1202`, 2026-12-04) than the Preta / Hunchback ones (`og1206`), each with its own
predictor; two training seeds per arm.

## Records

- Preta / Hunchback Desert, reach `sb1202`, pred `pred-og1206`, oracle `reachreply-og1206`, seeds 9401 / 9402:
  `runs/analysis/standoff_pred_1207/*.json.gz` (main checkout; `loss_anatomy.py run --arm base --num-games 1000
  --seed-base 1`, env seeds 1–1,000, greedy, cap 40, measured at `425b7e3`). Not rerun.
- UrbanMech Desert, reach `sb1202`, pred `pred-og1202`, oracle `reachreply-og1202`, seeds 9401 / 9402: the pred
  follow-ups' records (`scratchpad/predfollow/rec/anat_*.json`, measured at `08cbaa4`) are carried for the gate
  only. All six are **rerun here** with the same command on this tree, into `runs/analysis/urbie_standoff_1207/`, so the
  three cells are read on one sim. Gate: each rerun equals its carried record game for game (outcome, rounds,
  round series) on all 1,000 seeds; if one does not, the rerun is used and the difference reported.

## Measures (per checkpoint, per game; script `tools/analysis/standoff_paths.py`)

- **First round in sight** (fis): first round whose `round_series` row has line of sight either way; share by round
  3 / 5 / 8, median, never.
- **Positions early**: both units' hexes and distance at rounds 3, 5, 10; share of games whose RL unit is on the
  cell's *stand set* at round 10. Stand set = the RL unit's hexes in the reach checkpoints' P-class draws, most
  frequent first, until they cover 80 % of those draws' last-10-round positions (pooled over both reach seeds).
  *Park set* = the same for Princess's hexes.
- **Class per matched seed**: game class (`loss_anatomy.game_class`: WIN, LOSS, DRAW:P / E / S-fight / S-idle /
  early). *Reach-standoff seeds* = env seeds that both reach checkpoints of the cell draw P or E. On them, per arm:
  share exited (not P / E), exits split into *never entered* vs *entered and left* (entered = ≥ 5 consecutive rounds
  out of sight with the RL unit on the stand set, the pred follow-ups' definition with this stand set), and the
  exited games' W / L.
- **Opponent**: Princess's *park round* = first round from which she stays on one hex out of sight until the game
  ends or sight; share of games she is on the park set at round 5 / 10; in exits, whether she ever leaves the park set.
- **Who closes**: in the first round in sight, which unit moved last before it (the unit whose hex changed in that
  round; both / neither reported).

## Prediction (written before any reading)

Mechanism I expect (≈ 50 %): **timing**. The reply blocks work on Preta / Hunchback by sending the RL unit into
sight early, before Princess settles on her park hex (the parking entry: once she stands on (4,3) her herding anchor
holds her there); the UrbanMech, at 2 / 3 MP, cannot reach a sight line before she parks, so the same information
has no early exit to point to, and once she has parked the go-round loses ([engage value](2026-12-04-desert-engage-value.md)).

Concretely:

1. Reach checkpoints, all three cells: the P draws share one geometry — Princess on (4,3) in ≥ 60 % of the P draws'
   last-10 rounds, the RL unit on north-edge hexes ((2..4, 0..1)).
2. Hunchback / Preta pred and oracle: the share of games in sight by round 5 rises by ≥ 15 points over reach
   (Hunchback never-in-sight 19 → 0 % already measured); the RL unit is on the stand set at round 10 in ≤ ½ of
   reach's share.
3. UrbanMech pred / oracle: the round-5 in-sight share rises by less than half of the Hunchback's rise; on the
   seeds the UrbanMech reply arms exit, the exits are early (fis ≤ 8 in ≥ ⅔ of them), not go-rounds after a park.
4. Princess parks (park round ≤ 8) in ≥ 70 % of the UrbanMech reach-standoff games, earlier than the UrbanMech's
   median fis in its non-standoff games.
5. The row's own prediction, scored as written: the UrbanMech pred policy is on (4,0) / (3,0) at round 10 in ≥ 2× the
   games of the Hunchback pred.

## Reading rule

The reading assigns the cell difference to one of these branches (first that fits), and states what it does not
establish:

- **A. Timing** — 2 and 3 hold (reply arms move the in-sight curve early on Preta / Hunchback; on the UrbanMech the
  shift is < ½ of the Hunchback's) and 4 holds. Establishes: the UrbanMech's reply policies do not get into sight
  before Princess parks, and the Preta / Hunchback exits are early contacts. Does not establish that speed is the
  cause (the UrbanMech checkpoints also differ in queue, predictor and seed); the deciding check would be a
  counterfactual (a scripted fastest-approach probe per unit: earliest round sight is reachable vs her park round).
- **B. Same mechanism, lower rate** — the UrbanMech exits look like the Preta / Hunchback exits (same fis shift on
  exited games, never-entered) but on fewer games, and 4 fails (Princess does not park before the UrbanMech could
  meet her). Establishes: no structural barrier visible in the records; the difference is how often the policy
  learns the exit (seed / predictor / training). Next: more seeds or a predictor-accuracy reading.
- **C. Different standoff** — 1 fails: the UrbanMech's stand is another state (other hexes, Princess moving, E-class)
  than the Preta / Hunchback stands. Establishes that the three cells are not one problem; the cause is the
  UrbanMech's stand itself.
- **D. None of the above** — report the measures and say the records do not separate the causes.

Scored also: predictions 1–5 one by one.

## Runs

## Results

## Conclusion

## Next steps
