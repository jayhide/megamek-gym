# UrbanMech disarmed standoff: who keeps the distance, and would a kick end it

> **Bottom line** — *UrbanMech disarmed standoff: who keeps distance, would a kick end it* · kind `diagnostic` · verdict `in-progress`
> **Q:** In UrbanMech open-board cap draws in sight with no weapon that reaches, who keeps the distance, and does closing to kick end them?
> **A:** Running.

Date: 2026-12-15 · Status: in-progress
Git: megamek-gym: design (this entry, `tools/analysis/disarmed_standoff.py`, its test) committed before any quoted game;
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

## Results

## Conclusion

## Next steps
