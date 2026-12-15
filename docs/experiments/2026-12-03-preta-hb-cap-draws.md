# Preta vs Hunchback round-cap draws: what they are, and whether the reply blocks remove them

> **Bottom line** — *Preta vs Hunchback round-cap draws* · kind `diagnostic` · verdict `measured`
> **Q:** What are the 8 % of Preta vs Hunchback games that hit the 40-round cap, and are they the games the reply blocks remove?
> **A:** A disarmed standoff at ~6 hexes, ~4 of 5 after the Preta lost its Snub-Nose arm. Not start-determined; the reply blocks lower draws by making the arm loss rarer (12.1 to 9.5 to 7.1 %).

Date: 2026-12-03 · Status: **concluded 2026-12-03** — item 1: **range standoff, the Preta disarmed** (81 % `standoff`, fire `hits`; 76 % of them after the Preta lost its Snub-Nose PPC); item 2: draws **not start-determined**, the reply blocks lower them at the base rate, by making the Preta lose its right arm less often (12.1 → 9.5 → 7.1 % of games) and by removing the no-contact draws; not a distinct class they convert ("Conclusion"). Entry and rule committed (`d3e8b6c`) before any game.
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

Workstation, 2026-12-03, no JVM, 6 processes, one torch thread each, compiled pathfinder
(`MEGAMEK_EXPECT_COMPILED_PATHFIND=1`). Every number below is **measured here** unless marked carried over.

- **Pass 1** in a clean worktree at `d3e8b6c` (this entry's commit; sim `39f3d84`). After reading it, the per-round
  series got one more field (each side's usable weapons, `ok`; `c2a5e47`) and the split a weapon-loss section
  (`2aa4e3a`): a change of the record, not of the games. **Pass 2**, the quoted one, re-played all ten checkpoints in a
  clean worktree at `c2a5e47` (sim `39f3d84`): **every one of the 10,000 games is identical to pass 1** (outcome,
  rounds, damage each way). The weapon-loss reading was not pre-registered; it is reported beside the rule, not in it.
- Checkpoints (`latest.pt`, sha256 prefix): reach `pr1201` 9501 `fc41721c29bcb278`, 9502 `45bed17f68db1fce`, 9503
  `1ff2a920bfc3f49a`; pred 9501 `bb7be078c2ae0559`, 9502 `e7c333ffe4e65aae`, 9503 `19f890327a35a3f0` (predictor copies
  `runs/queue__20261202_023133/checkpoints/{19,22,25}_pr-auxc05.pt`, hash-checked at load); oracle (`reachreply`) 9501
  `121a2d9f4f552125`, 9502 `e3ddd64da58466ab`, 9503 `117f722f0029becb`; `sb1129` 9501 `0a6a7497d38f0645`.
- Wall: ~25 min per reach / pred checkpoint, ~70 min per oracle checkpoint (1,000 games each).
- Records (gitignored, workstation): `runs/analysis/cap_draws_1203/` — per checkpoint `<arm>_<seed>.json.gz`
  (`mirror_draw_diagnosis.py --rounds --out`), `split.txt` / `split.json` (`cap_draw_split.py` over all ten), `run.sh`,
  `jobs.txt`, `sha.txt`. Regenerate the split:
  `poetry run python tools/analysis/cap_draw_split.py reach:9501=runs/analysis/cap_draws_1203/reach_9501.json.gz … --out x.json`.

## Results

### Per run (1,000 games, env seeds 1–1000)

| Arm | Seed | W / L / D % | cap draws | eval records' W / L / D (carried over, 2,000 games) |
|---|---|---|---|---|
| reach | 9501 | 83.1 / 8.7 / 8.2 | 77 | 82.7 / 9.6 / 7.8 |
| reach | 9502 | 83.9 / 7.8 / 8.3 | 83 | 80.8 / 9.0 / 10.2 |
| reach | 9503 | 84.6 / 7.9 / 7.5 | 74 | 83.0 / 9.3 / 7.7 |
| pred | 9501 | 88.6 / 6.3 / 5.1 | 51 | 88.8 / 5.5 / 5.7 |
| pred | 9502 | 88.4 / 6.3 / 5.3 | 53 | 89.4 / 5.3 / 5.3 |
| pred | 9503 | 88.6 / 6.5 / 4.9 | 49 | 88.3 / 6.5 / 5.2 |
| oracle | 9501 | 91.2 / 5.6 / 3.2 | 32 | 90.7 / 4.2 / 5.0 |
| oracle | 9502 | 90.6 / 5.4 / 4.0 | 40 | 90.8 / 4.3 / 5.0 |
| oracle | 9503 | 91.7 / 4.6 / 3.7 | 36 | 92.0 / 4.6 / 3.4 |
| `sb1129` reach | 9501 | 83.0 / 8.4 / 8.6 | 86 | (82.2 / 82.1 win %, sim `7830c0d`) |

Almost every draw is a cap draw (reach 234 of 240, pred 153 of 153, oracle 108 of 109). Arm means here: reach 83.9 /
8.1 / 8.0, pred 88.5 / 6.4 / 5.1, oracle 91.2 / 5.2 / 3.6 — within a point of the eval records.

### 1. What the cap draws are (last 20 rounds)

| Arm | cap draws | standoff | close | hidden | mixed | RL fire holds / misses / hits | Hunchback has a dry AC/20 (median round) |
|---|---|---|---|---|---|---|---|
| reach | 234 | **190 (81 %)** | 10 | 24 (10 %) | 10 | 31 / 42 / **161** | 202 (86 %), round 21 |
| pred | 153 | 128 (84 %) | 22 | 2 | 1 | 4 / 35 / 114 | 59 (39 %), round 28 |
| oracle | 108 | 92 (85 %) | 15 | 1 | 0 | 1 / 31 / 76 | 18 (17 %), round 26 |
| `sb1129` | 86 | 65 (76 %) | 7 | 14 (16 %) | 0 | 14 / 14 / 58 | 71 (83 %), round 22 |

Per round in the window (reach cap draws): line of sight 0.84, distance 6.0, the Preta fires 0.73 volleys of 0.79
shots for 0.32 hits and **1.74 damage**, to-hit 8.0; the Hunchback 0.85 shots, 0.08 hits, **0.49 damage**. By the end
the Hunchback has lost 115 of its 243 points, the Preta 50 of 219. The same numbers in the pred / oracle draws to
within 0.15 a round. The row's probe (200 `sb1129` games, standing-height table) read line of sight in ~95 % of
rounds; here, at the units' current state, `sb1129` sees 0.78 of the last 20 rounds and the reach `pr1201` runs 0.84.

**Not pre-registered — why the damage rate is so low.** The Preta fires one weapon in 91 % of its volleys in these
rounds (3,100 single-shot volleys against 309 with both; reach cap draws). Its **Snub-Nose PPC sits in the right
arm**; with that arm gone it keeps the Light PPC in the head (5 damage). Per weapon, over all 3,000 games of each arm:

| Arm | Snub-Nose PPC lost (games, median round) | outcome after: cap draw / loss / win | games keeping it: cap draw / loss / win |
|---|---|---|---|
| reach | 364 (12.1 %), round 9 | **50.5 %** / 29.9 % / 19.5 % | 1.9 % / 5.1 % / 92.8 % |
| pred | 285 (9.5 %), round 9 | **50.9 %** / 27.4 % / 21.8 % | 0.3 % / 4.2 % / 95.5 % |
| oracle | 214 (7.1 %), round 8.5 | **49.5 %** / 22.9 % / 27.6 % | 0.1 % / 3.8 % / 96.1 % |
| `sb1129` | 130 (13.0 %), round 10 | 50.0 % / 31.5 % / 18.5 % | 2.4 % / 4.9 % / 92.6 % |

Cap draws by Snub-Nose state and class (ad-hoc count from the same records, `cap_draw_split.window_stats`): reach 184
after losing it (174 `standoff`) and 50 keeping it (23 `hidden`, 16 `standoff`, 9 `mixed`, 2 `close`); pred 145 / 8;
oracle 106 / 2. Before the window, 178 of the 234 reach cap draws had lost a weapon, against 32 of the 1,262 decided
games longer than 20 rounds read at the same point. In 8 replayed reach-9501 cap draws (seeds 22–78), 6 had the
Snub-Nose destroyed and fired only the Light PPC over the last 20 rounds, at heat 0 before firing.

### 2. Matched seeds (of A's cap draws, B's outcome on the same env seed; mean over seed pairs)

| A → B | B draws | B wins | B loses | B's own draw rate |
|---|---|---|---|---|
| reach → reach (control c) | **12.8** | 77.1 | 10.1 | 8.0 |
| reach → pred (p) | **7.1** | 86.1 | 6.8 | 5.1 |
| reach → oracle (p_o) | **5.4** | 87.5 | 7.1 | 3.6 |
| pred → pred | 5.9 | 86.0 | 8.1 | 5.1 |
| oracle → oracle | 14.9 | 77.5 | 7.6 | 3.6 |
| reach → `sb1129` | 18.0 | 72.7 | 9.4 | 8.6 |

Env seeds cap-drawn by k of an arm's three runs: reach k = 1 / 2 / 3: 185 / 20 / 3; pred 138 / 6 / 1; oracle 82 / 10 /
2. No start pair is drawn more than 6 times in the 3,000 reach games.

### Rule

1. `standoff` = 190 / 234 = **81 % ≥ 60 % → range standoff** (H1 confirmed). Fire sub-reading: `hits` 161 (69 %),
   `misses` 42, `holds` 31 → **mostly `hits`: both sides trade and neither dies in 40 rounds** — a damage-rate fact,
   not a held-fire decision. The weapon table says why the rate is low: the Preta has lost its main gun.
2. c = 12.8 % < 2 × 8.0 % → **the draws are not start-determined**; p is read against r_pred: p = 7.1 % against
   r_pred = 5.1 % (oracle 5.4 against 3.6) → **removed by about the same amount as any other game** (the residual 1.4×
   ratio is the same mild seed effect as c / base = 1.6). The reply blocks do not convert a set of "standoff seeds";
   they lower the incidence of the same standoff. Of the converted reach cap draws, pred wins 86 % (≥ 2/3), so where a
   draw goes away it becomes a win.
3. Pred / oracle cap draws are the same class (84 / 85 % `standoff` vs 81 %, same per-round numbers).

### Predictions

| Prediction | Measured | |
|---|---|---|
| `standoff` ≥ 60 % of reach cap draws | 81 % | confirmed |
| Preta's fire `misses` / `hits` rather than `holds` in most | 87 % | confirmed |
| Hunchback dry in ≥ 60 % | 86 % | confirmed |
| reach → reach persistence c 25–45 % | 12.8 % | **missed, below** (draws barely depend on the start) |
| reach → pred persistence 10–25 %, converted seeds mostly pred wins | 7.1 %; 86 % wins | **missed, below** / confirmed |
| pred / oracle draws the same class (within 20 points) | 84 / 85 vs 81 | confirmed |

## Conclusion

**The forward pairing's round-cap draws are a disarmed standoff.** In about four of five, the Preta has lost its
right arm — and with it the Snub-Nose PPC, its main gun — around round 8–9; it then trades its head-mounted Light PPC
(1.7 damage a round at to-hit 8) at ~6 hexes against a Hunchback whose AC/20 is dry by round ~21 and whose lasers
land 0.5 a round, and 40 rounds are not enough for either. Losing that arm is the single strongest predictor of a bad
game in every arm: half of those games end at the cap, a quarter lost, a fifth won, against 93–96 % wins when the arm
survives. The remaining fifth of reach cap draws, with the arm intact, are mostly no-contact games (`hidden`).

**The reply blocks remove these draws, but not as a separate class.** Draws barely depend on the start hexes
(persistence 12.8 % against an 8 % base rate). The blocks lower the draw rate (8.0 → 5.1 → 3.6) in two ways visible
here: (a) the Preta loses its right arm less often (12.1 → 9.5 → 7.1 % of games), while what follows the loss is the
same in every arm (~50 % cap draws); (b) the no-contact cap draws with the arm intact nearly vanish (50 → 8 → 2).
About half of the pred arm's draw reduction is each (−39 and −42 cap draws over 3,000 games).

For the scoreboard review: on this pairing the gap the information closes is **exposure early in the fight**
(where the Preta stands while the Hunchback still has AC/20 ammunition) plus engagement in the no-contact games — a
movement behaviour, and the one the reply planes inform. A firing decision has little to work with in the drawn
games (one 5-point weapon, heat 0: nothing to choose), and melee none (the units stand ~6 hexes apart). Part of the
draw share is the 40-round cap itself: a disarmed Preta still out-damages the Hunchback 3.5 : 1 per round.

## Next steps

Proposed as BACKLOG rows (not started):

- **How does the Preta lose its right arm?** Replay the 364 reach games with the arm lost (records here; viewer /
  round log): which attack (AC/20 hit to the right arm, range, round, the Preta's facing and twist, the Hunchback's
  arc), against the arm-keeping games at the same round. Decides between exposure (movement: standing in AC/20 range
  ≤ 9 before it is dry), the side presented (torso twist: firing control's twist decides which arm faces the target),
  and dice. Prediction: most losses are AC/20 hits at range ≤ 6 in rounds 3–10. Workstation, eval-only, ~1 h.
- **Round-cap sensitivity**: the same 1,000 seeds for the reach checkpoints with `max_game_rounds: 80` (eval config):
  how many cap draws become wins / losses. Prediction: ≥ 60 % of reach cap draws become wins. Says how much of the
  forward pairing's draw share is the cap, not play. Workstation, ~1.5 h.
