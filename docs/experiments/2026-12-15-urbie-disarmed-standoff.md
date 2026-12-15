# UrbanMech disarmed standoff: who keeps the distance, and would a kick end it

> **Bottom line** — *UrbanMech disarmed standoff: who keeps distance, would a kick end it* · kind `diagnostic` · verdict `measured`
> **Q:** In UrbanMech open-board cap draws in sight with no weapon that reaches, who keeps the distance, and does closing to kick end them?
> **A:** Small: 1.6 % of games. Princess never keeps it (closes 79-96 % of chances); the RL unit backs off or both hold at 4-7 hexes. Scripted close+kick ends 60 % by round 40 (rule 31 %): +0.3-0.6 W-L per cell over the rule.

Date: 2026-12-15 · Status: **concluded 2026-12-15** — the population is small (94 of 6,000 games at cap 40); Princess does not keep the distance; the obstacle is the RL policy's spacing (it backs off when both are disarmed) and a mutual hold outside Small Laser range; closing ends 60 % of them, mostly as wins, but adds only +0.3 W − L per cell over Princess's own melee rule
Git: megamek-gym: design (this entry, `tools/analysis/disarmed_standoff.py`, its test) committed in `e978262` before any quoted game;
games played in a clean worktree at master `2c6614c` (sim as of that commit; the tool reads only), compiled pathfinder
built for it. megamek unchanged (no JVM). Eval-only, workstation, ≤ 6 processes, CPU; no training.

Direction D-001 ([cap-80 entry](2026-12-04-scoreboard-cap80.md) "Next steps"). **Marking:** [M] measured here; [C]
carried over, with its entry.

## Question

In the UrbanMech open-board cells, 59–71 % of the draws that no cap ends are both units in sight with nothing that
reaches (Small Lasers only, 4+ hexes apart, or nothing usable at all) [C, cap-80 entry, sim `39f3d84`]. The melee
baseline arms showed that giving the RL unit Princess's own kick / punch rule leaves them untouched (165 → 145 cap-40
S-idle draws over the flat cells) [C, [melee baseline arms](2026-12-04-melee-baseline-arms.md)], consistent with the
units standing apart. Open: **who keeps the distance** — the agent, Princess or both — and **would closing for a kick end
these games**? A learned melee step co-trained with movement can only convert them if adjacency is reachable and the
exchange it starts ends the game. Measure, not design: how a learned step should work is the user's.

## Design

**Checkpoints** (`runs/<run>/checkpoints/latest.pt`): `cnn-mir-urbie-{woodland,grass,grassew}-sb1202__{9401,9402}`
(Woodland, Grasslands N/S, Grasslands E/W; 3 cells × 2 training seeds). BattleForce 2 and Desert are out of scope
(Desert's standoff is out of sight, class P; BattleForce 2 has < 20 such draws [C]).

**Games**: `tools/analysis/disarmed_standoff.py run`, env seeds 1–1000 per checkpoint, one `env.reset(seed=s)` per game
(the per-seed scheme of `weapon_loss.py` / the cap-80 entry; not `eval.py`'s chained or `episode-streams` seeding),
greedy policy, cap 160, round feature `train` (read against the checkpoint's own cap 40, so games are the checkpoint's
own up to round 40). Re-played on master `2c6614c`, not the stored cap-80 records: the sim moved since `39f3d84`
(stand-up, armor, terminal reward), so the population is re-found here.

**Arms** (paired by env seed; identical until the first round where they act differently):
- `base`: the policy as trained (`rl_physical: none`).
- `rlphys`: the policy with `rl_physical: princess` (the RL unit declares Princess's kick / punch choice).
- `close`: `rlphys`, and on each **trigger** decision a scripted move instead of the policy's: a legal (hex, facing)
  from which the RL unit could kick the enemy where it stands (enemy straight ahead preferred), else the legal
  destination nearest the enemy, faced toward it. Trigger: round ≥ 10, either unit sees the other, no usable weapon of
  either side reaches the current distance, no damage by either side in the previous round. A scripted probe of
  "close in and kick", against Princess as she reacts — not a design for the learned step, and the policy was never
  trained with melee.

**Recorded per round** (hooks that only read; gate below): at the RL decision, who moves first and the least distance
from its legal destinations to the enemy's hex (`rl_min_d`) and whether a kick-legal placement exists (`rl_kick_avail`,
`melee.can_kick` on a clone); at Princess's move, the same from her RL-bridge legal list (every move the rules allow
her; `opp_min_d`); each mover's distance to the other unit as it stood when it moved (`rl_end_d`, `opp_end_d`); at the
firing phase, distance, line of sight, usable weapons and their reach, physical legality; damage dealt per side.

**Population** (from `base`, per cap C ∈ {40, 160}): games drawn at C whose round C is *quiet* (no damage, no usable
weapon of either side reaching the fire-time distance) and in sight either way, with no damage in rounds C−9..C. Its
**stretch** = the maximal run of quiet rounds ending at C. C = 40 is the scoreboard's draw (primary); C = 160 the
cap-80 entry's "what no cap ends" (secondary).

**Gate before any reading**: for seeds 1–100 of every checkpoint, the instrumented `base` games equal the
un-instrumented ones (`--no-instrument`) in outcome and length. A mismatch stops the reading.

### Measures and decision rule (per cell, pooled over its two seeds; every seed reported)

Fewer than **20** population games at C = 40 → **few**: numbers reported, no verdict.

**Q1 — who keeps the distance** (over the stretch rounds of the population):
- *RL could* = rounds where some legal RL destination is adjacent to the enemy's hex at its decision; *RL declines*
  = of those, the share where it ends ≥ 2 hexes from that hex. Same for Princess (her legal list, the RL unit's hex
  at her move).
- A side **keeps the distance** if it could close in ≥ 30 % of stretch rounds and declines in ≥ 80 % of those.
- Verdict: **RL keeps it** / **Princess keeps it** / **both** / **neither: out of reach** (neither side could close in
  ≥ 30 % of rounds; mean distance reported).

**Q2 — would a kick end them** (the population's seeds under `close`, outcome at C = 40):
- decided (W or L) by round 40 in **≥ 60 %** → **a kick ends them**; of the decided, W ≥ 2/3 → "for the agent",
  L ≥ 2/3 → "against it", else mixed.
- **≤ 30 %** → **rarely**, with the reason read from the arm's records (adjacency reached? Princess stepping away?
  kicks landed?).
- between → **partial**. The same thresholds read at 160 are reported as the longer-horizon answer.
- `rlphys` on the same seeds is the control: the cap-80 / baseline entries predict it ends < 10 %.

**Reading for melee** (the director's question): Q2 "ends them" with Q1 "RL keeps it" → raises the expected gain of a
learned melee step on this unit (the obstacle is the policy's spacing, which co-training can change); Q2 "rarely" or
Q1 "Princess keeps it" / "out of reach" → lowers it for this population.

Also reported (no verdict): whole-cell W / L / D at caps 40 and 160 per arm, and Δ(W − L) of `close` and `rlphys`
against `base` (the scripted arm acts on every trigger state, not only the population's).

## Predictions (before any quoted game)

A 30-game timing smoke on Grasslands N/S 9401 (not quoted) had no population game.

1. Population at C = 40: 2–6 % of games per cell (60 %); ≥ 20 pooled in at least two of the three cells (65 %).
2. Q1: **both** keep the distance in most cells (45 %); RL keeps it alone (35 %).
3. Q2 at 40: **partial** (40 %); at 160: ≥ 60 % decided (65 %); outcome mixed (55 %).
4. `rlphys` ends < 10 % of the population by round 40 (80 %).

## Runs

Workstation, 2026-12-15 03:44–04:25 PST, 6 processes, one torch thread each, clean detached worktree at master `2c6614c`
(the tool file identical to `e978262`'s), compiled pathfinder built for it (fingerprint `e71491d373a33e3a`,
`MEGAMEK_EXPECT_COMPILED_PATHFIND=1`), main checkout's venv interpreter, CPU. 6 checkpoints × 3 arms × 1,000 games to
round 160, plus the gate (6 × 100 un-instrumented `base` games). Every number below is **[M]** unless marked [C].

- **Gate: passed.** 600 un-instrumented games equal the instrumented ones in outcome and length: 0 mismatches.
- Sample check against the stored cap-80 records (sim `39f3d84`, [C]): base cap-40 win / loss % per cell within
  0.5 points (Woodland 78.0 / 17.5 here vs 77.5 / 17.4; Grasslands N/S 68.6 / 18.6 vs 68.8 / 18.5; E/W 72.6 / 18.0 vs
  72.5 / 18.1).
- Records (gitignored scratch, not kept): `disarmed_standoff.py run` outputs per checkpoint and arm, `report` JSON per
  cell and per seed. Re-run: the `run` / `report` commands of the tool's docstring with the Design's arguments.

## Results

### Population and Q1 (who keeps the distance), base arm, cap 40

| Cell | standoff games (% of 2,000) / per seed | onset (median round) | stretch mean d | RL could close / declines | Princess could close / declines | Q1 by the rule |
|---|---|---|---|---|---|---|
| Woodland | 19 (1.0 %) / 9, 10 | 14 | 2.8 (adjacent 46 % of rounds) | 53 % / 14 % | 49 % / 4 % | **few** (both close; adjacent, no damage) |
| Grasslands N/S | 44 (2.2 %) / 21, 23 | 15 | 4.1 | 25 % / 50 % (seeds 34, 70 %) | 18 % / 9 % | **neither: out of reach** |
| Grasslands E/W | 31 (1.6 %) / 15, 16 | 18 | 4.4 | 33 % / 53 % (seeds 66, 45 %) | 23 % / 21 % | **no side keeps it** (RL could, declined half; outside the rule's four branches) |

"Could close" = share of stretch rounds where a legal destination is adjacent to the other unit as it stood when the
mover moved; "declines" = of those, ended ≥ 2 hexes away. Pooled, **Princess closes 90 % of her chances**, the RL unit
62 %. When the RL unit moved first and ended adjacent, Princess stepped away in **1 of 318** rounds (`close` arm; 1 of
230 under `rlphys`). A kick-legal placement was open to the RL unit in 21–36 % of the stretch rounds in which it moved second.

**Post-hoc split by armament at round 40** (descriptive, not in the rule; per mover the mean distance change of its own
moves over the stretch, on the cell's own board):

| State at the cap (pooled) | games | mean d | RL moves: open / close | Princess moves: open / close | `rlphys` W / L / D by 40 | `close` W / L / D by 40 |
|---|---|---|---|---|---|---|
| both hold a usable Small Laser, nothing reaches | 41 | 4.6–5.2 | ≤ 3 % / 0 % | 0 % / ≤ 1 % | 8 / 1 / 32 | 15 / 2 / 24 |
| neither has a usable weapon | 35 | 1.1–2.3 | 11–19 % / 1–3 % | 0–1 % / 12–19 % | 12 / 6 / 17 | 20 / 8 / 7 |
| only the RL unit armed | 13 | 4.6–6.8 | ≤ 5 % / ≤ 1 % | 0 % / ≤ 3 % | 2 / 0 / 11 | 9 / 0 / 4 |
| only Princess armed | 5 | 4–4.8 | ≤ 4 % / 0 % | 0 % / 0 % | 0 / 0 / 5 | 0 / 2 / 3 |

Of the 94, 22 stand adjacent at the cap without damage; 14 of them have no legal kick or punch either way there (a
unit prone in 9, arcs / elevation in the rest), 8 have one and miss or (base) the RL unit may not attack.

### Q2 (would closing for a kick end them), the population's seeds under each arm

| Cell | `rlphys` decided by 40 (W / L) | `close` decided by 40 (W / L) / per seed | `close` by 160 | RL physical damage landed (games, `close`) | Q2 by the rule |
|---|---|---|---|---|---|
| Woodland | 47 % (4 / 5) | 68 % (8 / 5) / 78, 60 % | 89 % | 10 / 19 | few (mixed) |
| Grasslands N/S | 27 % (11 / 1) | **55 %** (21 / 3) / 57, 52 % | 75 % | 18 / 44 | **partial** (W 88 % of decided) |
| Grasslands E/W | 26 % (7 / 1) | **61 %** (15 / 4) / 60, 62 % | 71 % | 13 / 31 | **a kick ends them, for the agent** (W 79 %) |
| pooled | 31 % (22 / 7) | 60 % (44 / 12) | 77 % | 41 / 94 | — |

What closing buys is not only a kick: after the stretch's onset the RL unit dealt 461 points of weapon damage and 222
of physical in these games under `close` (Princess 654 / 402), and an RL kick or punch landed in 41 of the 94 games
while 56 were decided. The secondary population at cap 160 (76 games, 1.3 %) reads the same: `close` decides 72 % by 160,
`rlphys` 32 %.

**Whole cells** (2,000 games each, cap 40, Δ(W − L) against `base`): `rlphys` +6.7 / +7.1 / +7.9 (Woodland, Grasslands
N/S, E/W), `close` +7.0 / +7.7 / +8.4 — the scripted move adds **+0.3 to +0.6** over the rule. (The rule's own gain
matches the melee baseline entry's [C] +6.5 for the UrbanMech flat class.)

### Predictions

| Prediction | Measured | |
|---|---|---|
| 1. Population 2–6 % per cell | 1.0 / 2.2 / 1.6 % | missed (two cells below) |
| 1. ≥ 20 pooled in ≥ 2 cells | Grasslands 44, 31; Woodland 19 | confirmed |
| 2. Both keep the distance (or RL alone) | Princess never keeps it; RL declines half its chances on Grasslands; by the rule neither / out of reach | missed |
| 3. `close` partial at 40 | Grasslands N/S partial, E/W ends them | half |
| 3. ≥ 60 % decided by 160 | 75 / 71 % (Woodland 89) | confirmed |
| 3. Outcome mixed | for the agent (W 79–88 % of decided) on Grasslands; mixed on Woodland | missed |
| 4. `rlphys` ends < 10 % | 27 / 26 / 47 % | missed |

## Conclusion

**Princess is not the one keeping the distance.** In the UrbanMech open-board games that reach round 40 in sight with
nothing reaching (94 of 6,000 on master `2c6614c`; the units stop fighting around round 15), Princess takes nine in ten
of her chances to end adjacent and almost never steps away from an adjacent RL unit (1 of 318). The distance is kept by
the RL policy in two ways: when both units are disarmed it backs away as she follows (11–19 % of its moves open the
distance, none of hers do), and when both still hold a Small Laser (the commonest state, 41 of 94) *both* units stand
still 4–7 hexes apart, outside the laser's 3 hexes, for the rest of the game. A quarter of the population stands
adjacent without damage, most with no legal attack either way (prone units, arcs).

**Closing ends most of them, mostly as wins, but the population is small and the rule already takes half.** A scripted
close-and-kick move with Princess's physical rule decides 60 % by round 40 (W 44 / L 12), against 31 % (22 / 7) for the
rule alone with the policy's own spacing; by round 160, 77 %. Part of what closing buys is the Small Laser exchange, not
the kick. Per cell this is worth +0.3 to +0.6 W − L over the rule, which itself gains +6.7 to +7.9 on the whole cell.

**For melee on this unit**: the obstacle is spacing, not a missing action alone — a co-trained melee step could convert
these games only if it also learns to close (it does not today: the policy retreats from Princess when disarmed, the
behaviour a no-melee policy should have against a kicking enemy). But the ceiling from this population is ~1.5 % of
games; the learned step's case on the UrbanMech rests on the melee-class losses (+6.5 from the rule, [C]), not on these
draws. The pre-registered reading has no branch for Grasslands E/W's "ends them / no side keeps it" and gives "lowers"
for Grasslands N/S (out of reach); taken together: **a small, real conversion, not a reason to raise the expected gain
of melee for this unit.**

Caveats: the policies were trained without melee; `close` is a script, not a learned step, and acts on every trigger
state, not only the population's, so its whole-cell number includes other games; Woodland has too few games for a
verdict.

## Next steps

No new direction: the population is ~1.5 % of the UrbanMech open-board games and its convertible part is ≤ +0.6 W − L
per cell. For the learned melee step's evaluation, `disarmed_standoff.py report` on its records reads the same
population (does a co-trained policy close, and what does it convert) at no extra cost.
