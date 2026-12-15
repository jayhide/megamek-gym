# Desert standoff: why the reply blocks remove it for the Preta and Hunchback but not the UrbanMech

> **Bottom line** — *Why reply blocks fix the Hunchback Desert stand, not UrbanMech* · kind `diagnostic` · verdict `measured`
> **Q:** Why do the reply blocks remove the Desert standoff for the Hunchback but not for the UrbanMech?
> **A:** The stand is the north-west pocket starts; the reply-informed Hunchback reaches the open by round 3 in 47-95 % of them, the UrbanMech almost never, despite slack. Not time, predictor accuracy or parking hex; cause open.

Date: 2026-12-07 · Status: **concluded 2026-12-07** — branch B of the committed rule fired (the UrbanMech's exits look like
the others' by the pre-registered measures, on fewer games; Princess does not park before the UrbanMech could meet her),
but a post-hoc reading by start hex refines it: the Hunchback / UrbanMech standoff is one problem (the north-west pocket
starts), the reply-informed Hunchback leaves the pocket *into the open* by round 3 and the UrbanMech never does (0–2 %),
although it has more time to than the Hunchback. Not speed-to-contact, not predictor accuracy, not a different parking
hex; why the UrbanMech does not commit is not established. Design committed (`893b4e0`) before any reading.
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

Workstation, 2026-12-07 10:05–10:13 PST, worktree at `893b4e0` (= master `be4970c` + the entry), compiled pathfinder
(fingerprint `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`), 6 processes, one torch thread each.
6 × `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1` on the UrbanMech Desert checkpoints
(`runs/cnn-mir-urbie-desert-{sb1202,pred-og1202,reachreply-og1202}__940{1,2}__*/checkpoints/latest.pt`), all exit 0,
194–423 s each. Records (gitignored): `runs/analysis/urbie_standoff_1207/*.json.gz`; the reading
`tools/analysis/standoff_paths.py` over these and the twelve Preta / Hunchback records → `paths.json` / `paths.txt`
beside them; the post-hoc readings (below) as scratch scripts with their outputs in `scripts/`.

**Gate passed.** All six reruns equal the carried pred follow-ups records (`08cbaa4`) on every field, all 1,000 games
each (`gate.txt`). The same env seed gives the same start hexes in all three cells (1,000 / 1,000, checked), so seeds are
matched across cells as well as across arms.

## Results

Env seeds 1–1,000, greedy, cap 40, % of games per checkpoint, seeds 9401 / 9402. fis = first round in sight.

### Pre-registered measures

| Cell | Arm | s | fis ≤ 3 | fis ≤ 5 | never | RL on stand set at r10 | Princess on park set at r10 |
|---|---|---|---|---|---|---|---|
| Preta | reach | 20.6 / 18.7 | 88.4 / 90.8 | 98.6 / 98.9 | 0.7 / 0.0 | 11.7 / 12.9 | 55.1 / 57.9 |
| | pred | 4.1 / 4.8 | 95.4 / 96.5 | 99.9 / 99.2 | 0 / 0 | 2.2 / 4.9 | 10.8 / 12.7 |
| | oracle | 4.7 / 3.5 | 94.6 / 95.2 | 99.9 / 99.6 | 0 / 0 | 1.4 / 1.3 | 6.6 / 3.8 |
| Hunchback | reach | 27.2 / 26.7 | 68.5 / 64.6 | 77.6 / 74.4 | 14.6 / 23.1 | 34.8 / 37.8 | 31.6 / 28.3 |
| | pred | 5.2 / 5.2 | 84.4 / 78.5 | 95.3 / 91.7 | 0 / 0.3 | 10.0 / 17.9 | 12.6 / 15.9 |
| | oracle | 3.9 / 3.8 | 81.1 / 78.9 | 96.4 / 95.1 | 0 / 0 | 14.4 / 14.5 | 11.1 / 11.0 |
| UrbanMech | reach | 31.2 / 28.2 | 54.6 / 55.6 | 77.6 / 78.4 | 21.8 / 19.9 | 25.0 / 23.8 | 23.9 / 21.1 |
| | pred | 29.2 / 15.0 | 59.7 / 65.0 | 86.0 / 89.3 | 12.5 / 5.4 | 22.1 / 11.9 | 19.3 / 3.9 |
| | oracle | 22.1 / 17.2 | 58.9 / 64.3 | 90.3 / 94.7 | 8.1 / 3.8 | 13.8 / 11.5 | 12.8 / 9.5 |

Stand / park sets (reach P draws, 80 % of the last-10-round positions): Preta stand (6,1) (7,2) (5,0) (8,2) (6,2) (8,3)
(9,2), park (5,3) (6,4) (8,5); Hunchback stand (2,1) (4,0) (0,2) (2,0) (8,3) (1,1) (1,0), park (4,3) (4,7) (3,7) (8,5);
UrbanMech stand (4,0) (3,0) (2,1) (2,0), park (4,3). Princess's share on (4,3) in the reach P draws: Preta 0 (top
(5,3) 35.7 %), Hunchback 51.9 %, UrbanMech 85.5 %.

**Matched seeds** (base-standoff seeds = P / E draws for both reach seeds: Preta 65, Hunchback 226, UrbanMech 255):

| Cell | Arm | exit | never entered / entered and left | exits W / L (% of seeds) | exits with fis ≤ 8 | Princess parked by r8 (all these seeds) |
|---|---|---|---|---|---|---|
| Preta | pred | 89.2 / 96.9 | all never entered | 72.3 / 7.7, 81.5 / 7.7 | 100 / 100 | 0 / 3.1 (reach 18.5 / 26.2) |
| | oracle | 93.8 / 93.8 | all never entered | 76.9 / 13.8, 84.6 / 6.2 | 100 / 98.4 | 0 / 0 |
| Hunchback | pred | 95.1 / 96.5 | 89.8 / 5.3, 76.5 / 19.9 | 63.7 / 29.2, 64.2 / 30.1 | 94.4 / 86.7 | 9.7 / 14.2 (reach 66.8 / 54.0, median r6 / r7) |
| | oracle | 96.0 / 96.9 | 93.4 / 2.7, 93.8 / 3.1 | 66.4 / 27.9, 65.5 / 27.4 | 98.6 / 97.3 | 2.7 / 4.9 |
| UrbanMech | pred | **16.1 / 62.7** | 15.3 / 0.8, 62.4 / 0.4 | 9.4 / 6.3, 32.2 / 26.3 | 100 / 94.4 | 39.6 / 7.1 (reach 44.3 / 42.7, median r9 / r9) |
| | oracle | **42.0 / 60.4** | all never entered | 24.3 / 16.9, 37.6 / 19.2 | 100 / 100 | 22.7 / 20.4 |

In the UrbanMech oracle exits Princess is the one who moves into sight in 64 / 61 % (Hunchback oracle 6 / 1 %).

### Post-hoc: by start hex (not pre-registered; scripts in the records dir)

- **The Hunchback and UrbanMech standoffs are one place.** Per RL start hex (both reach seeds pooled), s is 87–100 % on
  the eight north-west *pocket* starts (0..4,0) (0..2,1) for both units, and ≤ 15 % on every other start hex of the north
  strip; 251 of the 1,000 env seeds start there, and they hold 80–89 % of both units' reach standoff games. The pocket is
  closed to the south and east by the 4–6-level ridge at y = 1..3 (a mek cannot climb 3 levels a hex); its one way out is
  the west column (0,2) → (0,3) / (1,3) → the open south of the ridge, (2,4) onward. Princess's start hex matters far less
  (s 5–47 % per opponent start hex under reach, against 0–100 % per RL start hex). The **Preta** standoff is not this: s is 8–36 % on every start, contact is
  made by round 3 in ~90 % of games, and the stand follows an exchange ((6,1) / (7,2) vs her (5,3) / (6,4)): another
  state, which the reply blocks also remove.
- **Pocket games (251 per checkpoint), what the RL unit does:**

| Cell | Arm | left the pocket by r3 | in the open (y ≥ 4) by r3 / r6 | s | W / L |
|---|---|---|---|---|---|
| Hunchback | reach | 49.8 / 25.1 | 0 / 0 | 90.0 / 94.8 | 4.4 / 5.2, 3.6 / 1.6 |
| | pred | 95.6 / 93.6 | **82 / 47, 94 / 68** | 4.8 / 3.2 | 63.7 / 29.1, 63.7 / 30.3 |
| | oracle | 99.6 / 94.4 | **95 / 87, 97 / 94** | 3.2 / 2.8 | 64.9 / 29.5, 65.7 / 27.5 |
| UrbanMech | reach | 13.5 / 11.6 | 0 / 0 | 99.6 / 94.4 | 0 / 0.4, 3.2 / 1.2 |
| | pred | 24.7 / 86.9 | **0 / 0, 1 / 2** | 84.9 / 35.1 | 8.4 / 6.4, 33.9 / 27.1 |
| | oracle | 50.2 / 74.1 | **0 / 0, 2 / 0** | 59.0 / 40.2 | 23.1 / 16.7, 36.3 / 19.9 |

  The reply-informed Hunchback runs through the mouth to (2,4) by round 2 and sees either of Princess's approach lanes
  from there; Princess then reaches (4,3) in 8–29 % of pocket games (against reach: 52–54 %, median round 5). The
  reply-informed UrbanMech leaves the pocket's interior (pred 9402 as often as the Hunchback pred, 87 % by round 3) but
  **holds at the mouth** (0,2) / (0,3) / (1,3), out of sight of the centre lane Princess usually takes to (4,3). If she
  comes up the west column she walks into its sight and they fight: s 1–9 % of those mouth games (pred 9402 11 / 120,
  oracle 1 / 27, 7 / 68). If she comes up the centre, the UrbanMech steps back to (3,0) / (4,0) as she arrives (e.g.
  pred 9402 seeds 10, 46, 49: at the mouth rounds 1–7, back on (3,0) when she reaches (3,3) / (4,3)): s 24–63 % (pred
  9402 74 / 117, oracle 22 / 91, 31 / 102). The Hunchback pred's mouth games stand ≤ 6 % on either lane.
- **It is not a matter of time.** On the empty board (`movement.enumerate_moves`, best facing; `scripts/feas.py`) the
  UrbanMech needs 2–3 rounds (4 from (4,0) facing south) to reach (2,4) from a pocket start, and Princess's UrbanMech 6–8
  rounds from the south strip to (4,3): 3–5 rounds of slack. The Hunchback has 1–2 against 4 (2–3 of slack), the Preta 1
  against 2–3. In the UrbanMech games she reaches (4,3) at median round 8–9 (reach), 9–11 (pred). The UrbanMech has the
  time to be in the open before she parks and does not go.

### Predictions scored

1. One geometry in the reach P draws (Princess on (4,3) ≥ 60 %, RL on the north edge): **UrbanMech yes** (85.5 %,
   80 % on (2..4, 0..1)), **Hunchback no** (51.9 %; 55.8 % — the same pocket, but she also stands on (4,7) 21.6 %),
   **Preta no** (another state entirely). Missed.
2. Hunchback / Preta reply arms: in sight by r5 +15 points: Hunchback yes (+17.5 pred, +19.8 oracle), **Preta no** (+0.9:
   already 98.8 % under reach); r10 stand share ≤ ½ of reach: yes on both. Half right.
3. UrbanMech rise in fis ≤ 5 below half the Hunchback's: **missed** (pred +9.65, oracle +14.5 vs half of +17.5 / +19.8);
   exits early (fis ≤ 8 in ≥ ⅔): confirmed (94–100 %).
4. Princess parked by r8 in ≥ 70 % of the UrbanMech reach-standoff games: **missed** (44.3 / 42.7 %; median park
   round 9).
5. (The row's) UrbanMech pred on (4,0) / (3,0) at r10 ≥ 2× the Hunchback pred: **confirmed** (20.0 / 7.9 vs 2.4 / 4.1 %,
   4.3× pooled).

**Rule.** A needs 2, 3 and 4: 3 and 4 fail → not A. B: the UrbanMech exits are never-entered, early-contact exits like
the Preta / Hunchback ones (all measures above), on fewer seeds (16–63 % vs 89–97 %), and 4 fails → **B fires**.

## Conclusion

By the committed rule, **branch B**: the UrbanMech reply arms exit the standoff the way the Preta / Hunchback ones do
(never taking the stand, contact by round 8) but on far fewer of the standoff seeds (pred 16 / 63 %, oracle 42 / 60 %
against 89–97 %), and Princess does not park before the UrbanMech could meet her. The timing mechanism I predicted is
rejected.

The post-hoc reading by start hex sharpens B and partly contradicts its "same mechanism" half. The Hunchback and
UrbanMech standoffs are the same state — a start in the north-west pocket behind the ridge, Princess parking on (4,3) —
while the Preta's is a different, post-contact stand. From the pocket the reply-informed Hunchback runs into the open
south of the ridge by round 3 (47–95 % of pocket games) and fights; the reply-informed UrbanMech **never** does (0–2 % by
round 6, all four checkpoints). It leaves the pocket's interior but holds at the pocket mouth, and its exits come only
when Princess happens to approach up the west column into its sight. The Hunchback's exit is not taken at a lower rate:
it is not taken at all.

What this establishes:

- Not **time to contact**: the UrbanMech has 3–5 rounds of slack to reach the open before Princess can park, more than
  the Hunchback's 2–3.
- Not **predictor accuracy**: the oracle (perfect reply information) does not solve the UrbanMech either (s 22.1 /
  17.2), and the UrbanMech predictor was the most accurate measured (top-1 0.79, [oracle-gap probe](2026-12-02-oracle-gap-probe.md);
  Hunchback Desert 0.70, Preta Desert 0.54, [round two](2026-12-06-oracle-gap-round-two.md)).
- Not **a different parking hex**: (4,3) in both cells.
- **Where it differs is the hold hex**: mouth (out of sight of her usual lane) vs the open (in sight of both lanes).

What it does not establish: *why* the UrbanMech policies do not commit to the open. The records cannot separate (a) the
open being worse for a 2 / 3-MP unit (it cannot pick its range or step back out of sight in one move; the scripted
go-round after she parks lost, [engage value](2026-12-04-desert-engage-value.md), but going before she parks was never
measured), (b) exploration (the open takes 2–3 consecutive committed moves for the UrbanMech, one or two for the
Hunchback), (c) training seed / queue (pred 9401 vs 9402: 16 vs 63 % exits; `og1202` vs `og1206`). A scripted
counterfactual from the checkpoints' own pocket games decides between (a) and (b) without training (next steps).

## Next steps

1. **UrbanMech Desert: is the open worth it before she parks?** On the 251 pocket seeds, a scripted opening (fastest
   path to (2,4) in rounds 1–3, then the checkpoint's own policy) against the policy's own games, for the UrbanMech reach /
   pred / oracle checkpoints and, as the control, the Hunchback reach ones (does the forced opening reproduce the
   Hunchback pred's pocket result, W 64 / L 30?). W / L / D and Δ(W − L) per checkpoint, paired seeds. If the forced
   opening wins for the UrbanMech, its not committing is a learning failure (exploration / credit), and the stall-price
   arms or more steps are the lever; if it loses, holding the mouth is the UrbanMech's best response to her and the cell
   needs firing control / melee, not an objective change. Eval-only, workstation, a driver in the style of
   `engage_value.py` (~2 h code + test, minutes of games). BACKLOG proposed.
2. **Pred seed spread on UrbanMech Desert** (pred 9401 / 9402 exits 16 / 63 %): a third pred seed on today's sim would
   say whether the block's UrbanMech effect is a seed lottery. Training (box, ~3 h one lane); only if 1 says the open
   pays. Not proposed as a row yet; noted on row 1.
