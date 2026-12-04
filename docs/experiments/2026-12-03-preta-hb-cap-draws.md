# Preta vs Hunchback round-cap draws: what they are, and whether the reply blocks remove them

Date: 2026-12-03 · Status: **in progress** (entry and decision rule committed before any game was played)
Git: megamek-gym: entry committed on top of `0d33ede` (tools); games played in a clean worktree at the entry commit (named under Runs; sim = last commit under `megamek_gym/`: `39f3d84`, the `pr1201` runs' own sim), megamek
unchanged (no JVM). Eval-only, workstation; no training.

## Question

The forward pairing (Preta C-PRT-O vs Hunchback HBK-4G, Woodland, 40-round cap, the reach recipe) draws
8–9 % of its greedy games (carried over: reach `pr1201` 8.6 %, `sb1129` 8.8 %; [pred-reply
entry](2026-12-01-pred-reply-arm.md)), and the reply blocks draw fewer (pred 5.4 %, oracle 4.5 %). What are
those draws, and are they the games the reply blocks win instead? The answer tells the scoreboard review
whether the remaining gap on the best-studied pairing is an engagement / movement behaviour, an information
gap (opponent's reply), or something a firing or melee decision would address.

What is known (carried over, BACKLOG row "Forward Preta vs Hunchback round-cap draws"): in 200 diagnosis
games of `cnn-preta-hb-reach-sb1129__9501` the 23 draws all reached the cap, with line of sight in ~95 % of
rounds at a mean distance ~6.2 hexes, and the Hunchback's AC/20 ammunition spent in most. That probe read line
of sight from the standing-height table; the tools now read the firing phase's line (`firing.unit_los` on the
post-movement states, commit `c1ec7e3`). The reverse pairing's seed-97 lock-in is a different mechanism and is
not revisited.

Weapons (sim templates): Preta — Snub-Nose PPC (10 / 8 / 5 at ≤ 9 / ≤ 13 / ≤ 15) and Light PPC (5, 6 / 12 /
18, minimum 3), 11 double sinks, walk 6. Hunchback — AC/20 (20, 3 / 6 / 9, 10 rounds), 2 Medium Lasers
(5, 3 / 6 / 9), Small Laser (3, 1 / 2 / 3), 13 single sinks, walk 4. At 7–9 hexes the Preta's Snub-Nose is
at short range and the Hunchback's lasers at long.

## Design

Arms (checkpoints, all `latest.pt`, synced from the box, played on the workstation):

| Arm | Runs |
|---|---|
| reach | `cnn-preta-hb-reach-pr1201__{9501,9502,9503}` |
| pred (reach + predicted reply) | `cnn-preta-hb-pred-pr1201__{9501,9502,9503}` (their configs name the queue-dir predictor copy, hash-checked at load) |
| oracle (reach + Princess reply) | `cnn-preta-hb-reachreply-pr1201__{9501,9502,9503}` |
| reach `sb1129` (the row's probe) | `cnn-preta-hb-reach-sb1129__9501` (sim `7830c0d` checkpoint, played on today's sim) |

Each checkpoint plays the same **1,000 greedy games, env seeds 1–1000** (`tools/analysis/mirror_draw_diagnosis.py
--rounds --seed-base 1 --num-games 1000`, own config): with `randomize_start` the env seed fixes both start hexes,
so the same seed is the same opening for every checkpoint. `--rounds` keeps a per-round series per game (distance,
line of sight each way, shots / hits / damage each way, heat, dry ammunition weapons, standing still).
`tools/analysis/cap_draw_split.py` reads them:

- **Class of a cap draw**, from its last 20 rounds: `standoff` (line of sight either way in ≥ 75 % of the rounds,
  mean distance ≥ 5), `close` (line ≥ 75 %, distance < 5), `hidden` (line < 25 %), `mixed`.
- **The RL unit's fire** in those rounds: `holds` (< 0.5 volleys a round), `misses` (fires, < 0.3 hits a shot),
  `hits`.
- **Matched seeds**: of run A's cap draws, the share run B drew / won / lost on the same seed, averaged over seed
  pairs; reach → reach (different training seeds) is the control for "the start decides the draw".

These are not the eval records' games (`eval.py` seeds differently); the W / L / D here is a fresh 1,000-game
measurement per checkpoint and is quoted as such.

## Hypotheses and predictions

- **H1 (what):** the reach arm's cap draws are a range standoff: the units see each other most rounds at 5+
  hexes, both sides fire and rarely land enough to kill; the Hunchback's AC/20 is dry by the late game.
  Prediction: `standoff` ≥ 60 % of reach cap draws (70 %); the Preta's fire `misses` or `hits` rather than
  `holds` in most (60 %); Hunchback dry in ≥ 60 % (60 %).
- **H2 (whether the blocks remove them):** a draw is partly the opening (start hexes), partly the policy.
  Prediction: reach → reach draw persistence c ≈ 25–45 % (well above the ~9 % base rate; 55 %); reach → pred
  persistence 10–25 % and most of the converted seeds become pred wins (55 %). Pred / oracle cap draws, where they
  remain, are the same class (`standoff` share within 20 points of reach's; 50 %).

## Decision rule

Pooled over the three `pr1201` seeds per arm (each seed also reported); `sb1129` reported beside, not pooled.

1. **What they are** (reach cap draws):
   - `standoff` ≥ 60 % → **range standoff** (H1 confirmed). Sub-reading from the RL unit's fire in the standoff
     draws: mostly `holds` → a firing decision (the fire plan holds at that range / heat) is implicated; mostly
     `misses` → the range / cover the movement keeps is the binding choice (movement / engagement); mostly `hits`
     → both sides trade and neither dies in 40 rounds (a round-cap / damage-rate fact, not a decision gap).
   - `hidden` ≥ 40 % → **no-contact draws** (the row's premise was a reading artifact of the standing-height
     table).
   - otherwise → **mixed**, reported by class.
2. **Do the reply blocks remove them** — with c = reach → reach draw persistence, p = reach → pred persistence
   (and p_o for the oracle), r_pred = pred's own draw rate here:
   - p ≤ c − 15 points and the pred outcome on the converted seeds is mostly wins (≥ 2/3) → **information gap**:
     the opponent's reply is what the reach policy lacks in these games; the draws are the gain the blocks
     already measure.
   - p ≥ c − 5 → **not removed**: the blocks' draw reduction comes from other seeds; these draws persist with
     the information, so the remaining lever is movement / fire / melee per item 1.
   - between → **partial**, with the numbers.
   - If c < 2 × the reach draw rate the draws are not start-determined; then p is read against r_pred instead
     of c (p ≈ r_pred → removed by the same amount as any other game).
3. **Always reported**: per run W / L / D and cap-draw count (measured here) against the eval records' draw
   rates (carried over); classes of the pred / oracle cap draws; the start hexes most drawn; whether the
   Hunchback's AC/20 was dry and from which round; the `sb1129` run against the row's 200-game reading.
4. Every prediction scored.

## Runs

## Results

## Conclusion

## Next steps
