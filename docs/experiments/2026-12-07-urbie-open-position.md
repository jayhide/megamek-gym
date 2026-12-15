# UrbanMech Desert pocket: what is a static stand in the open worth?

> **Bottom line** — *UrbanMech Desert pocket: a static stand in the open* · kind `diagnostic` · verdict `measured`
> **Q:** What is a scripted all-game stand on an open hex worth to the UrbanMech in the Desert pocket, compared with the Hunchback?
> **A:** As much as to the Hunchback (+18.8 vs +15.6 W-L): the open is not worse for the slow unit, and the training reward pays the stand too.

Date: 2026-12-07 · Status: **concluded 2026-12-07** — **smaller, on the boundary**: the best stand (`stay:0,5`) beats the
UrbanMech reply policies' own pocket play by Δ(W − L) **+9.7 ± 4.4** per 100 pocket games (> 0 on 4 / 4, threshold +10),
the reach UrbanMech's by **+18.5 ± 4.4** (comparable). Policy-free, the open position is worth **as much to the UrbanMech
as to the Hunchback** (absolute W − L +18.8 vs +15.6, paired +3.2 ± 5.9): the 2 / 3-MP unit is not worse off standing in
the open. Design committed (`6687136`) before any game.
Git: megamek-gym worktree branch `urbie-stay` off master `3e908c0` (`git diff 7912eb0 3e908c0 -- megamek_gym/` empty:
the same sim as the [pocket opening](2026-12-07-urbie-pocket-opening.md) and
[hand-back](2026-12-07-pocket-opening-handback.md) records), main checkout's venv interpreter, compiled pathfinder built
into a scratch dir from this tree (fingerprint `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`). megamek: not
used (no JVM). Workstation, ≤ 6 processes. Eval-only scripted arms on existing checkpoints; no training, no code change,
no sim change.

## Question

BACKLOG row "UrbanMech open-position value (`stay` arms)", from
[2026-12-07-pocket-opening-handback.md](2026-12-07-pocket-opening-handback.md) "Next steps" 1. On the Desert Mountain 2
north-west pocket seeds, a static stand on (2,4) from round ~2 (`stay:2,4`: the script goes to the hex by the fastest
path and stands on it facing the enemy for the whole game) is worth **+14.5 ± 3.2** W − L per 100 pocket games to the
Hunchback over its reach policy's own play (fight share 58 %), about half the Hunchback pred's learned +29.7. **What is
the same stand worth to the UrbanMech?**

## What this measures and what it does not

- `stay` is **a position, not an opening**: the policy never plays, so the arm measures "a 2 / 3-MP UrbanMech standing
  still on one open hex, facing her, from round ~2–4 until the end, with Princess's fire control" against Princess's
  UrbanMech. It does not pick range, cover or the moment to step back, so it is a **lower bound on what being in the
  open is worth to a unit that fights well from it**, not a ceiling. A `stay` that loses does not show that no approach
  in the open works (the user's standing caution: a failed scripted engagement is not evidence that nothing works).
- A `stay` that wins shows the position is worth having **against the policies' own pocket play**, not that a trained
  policy would find or keep it (the hand-back entry: the reach Hunchback walks back when handed the decision).
- **`stay` games do not depend on the checkpoint.** The hand-back entry found them identical on both Hunchback reach
  checkpoints (283 / 205 / 13 both). The six UrbanMech checkpoints share unit, opponent, board, cap and reward, so the
  `stay` games are expected identical across all six (checked, below): **one sample of 501 games per target**, not six.
  Only the baseline (`policy`) differs per checkpoint. Group statistics therefore pair per env seed: d(s) = WL(stay, s)
  − mean over the group's checkpoints of WL(policy, s), SE over the 501 env seeds (not over checkpoint × seed pairs,
  which would count the same stay game 4 times). The Hunchback +14.5 is re-read the same way (its ± 3.2 was the pooled
  pair SE; the per-seed form is the comparable one).
- The UrbanMech and the Hunchback mirrors differ in opponent as well as in the RL unit (Princess plays the same unit),
  so "the position" is a matchup fact, not a unit fact.

## Design

Tool `tools/analysis/pocket_opening.py` at `3e908c0`, unchanged, `--arms policy stay:2,4 stay:0,5 stay:3,4 --seeds 1-2000
--workers 6`, as `runs/analysis/pocket_handback_1207/run.sh` did for the Hunchback. Env seeds 1–2,000, pocket RL starts
only (the same 501 seeds as both earlier entries), greedy policy arm.

**Checkpoints** (`latest.pt`, own saved configs), as in [the pocket-opening entry](2026-12-07-urbie-pocket-opening.md):
UrbanMech reply group `cnn-mir-urbie-desert-pred-og1202` 9401 / 9402 and `cnn-mir-urbie-desert-reachreply-og1202`
(oracle) 9401 / 9402; UrbanMech reach `cnn-mir-urbie-desert-sb1202` 9401 / 9402. Hunchback reference from the stored
records of `runs/analysis/pocket_handback_1207/` (not rerun).

**Gate.** (1) The `policy` arm equals the pocket-opening entry's `policy` records (`runs/analysis/urbie_opening_1207/`)
game for game (outcome, rounds, `round_series`, starts) on all six checkpoints; any difference stops the reading.
(2) The `stay:X,Y` games are compared across the six checkpoints; if they are not identical, the statistic falls back to
pairs per checkpoint and the difference is reported.

## Decision rule (pre-registered)

B* = the `stay` target with the highest W − L (the same target against every baseline, since the stay games are common;
best of three, as the Hunchback's +14.5 was). Statistic: Δ = W − L of `stay` B* minus the group's mean `policy` W − L,
paired per env seed, points per 100 pocket games, ± 1 SE over env seeds.

**Headline: the UrbanMech reply group** (four checkpoints; the mouth-holders the earlier entries were about):

| Δ(B*) reply group | Verdict | Establishes | Does not establish |
|---|---|---|---|
| ≥ +10 and > 0 against each of the 4 checkpoints | **comparable** to the Hunchback (+14.5) | the open position alone beats the reply policies' pocket play by ≥ 10; with the hand-back arms' +5.0 (`go:2,4`), the policies' play after the hand-back gives part of it back | that a trained policy would take and keep it |
| ≤ 0 | **no position value** over the policies | standing in the open does not beat holding the mouth for this pairing; lever for the fight is fire / melee control, not exploration to the open | that no approach in the open works (a policy that chooses range and cover may) |
| between | **smaller** than the Hunchback's | the position is worth something, less than to the Hunchback | the same |

**UrbanMech reach** (two checkpoints) read the same way ("each of 4" read as "both"), reported beside it; it is the
like-for-like counterpart of the Hunchback reach baseline (both reach policies that stay in the pocket).

**Policy-free reading, reported, not in the rule:** the absolute W − L, W / L / D and fight share of B* for the UrbanMech
against the Hunchback's `stay` (best `stay:2,4`, 283 / 205 / 13 = +15.6 absolute, share 58 %), on the same 501 seeds
(same start hexes), paired by seed.

## Prediction (written before any game)

Seen before writing: both earlier entries' full records and tables; no `stay` game of the UrbanMech.

1. **Reply group: smaller** (50 %; no position value 30 %, comparable 20 %). The reply checkpoints already fight in the
   pocket games (their `policy` W − L +4 to +15 per 100) and the forced openings gave them only +2 to +5; a static stand
   adds the fights the policies avoid but splits them near 55 : 45. Δ(B*) +0 to +8.
2. **Reach group: comparable or smaller, Δ(B*) +6 to +14** (its baseline W − L is ≈ 0, as the Hunchback reach's).
3. **Absolute B* W − L +4 to +14** (60 %), below the Hunchback's +15.6; **more draws** than the Hunchback's 13 (UrbanMech
   duels are slower and disarm: 30–120 draws of 501); fight share 53–58 %.
4. B* is `stay:2,4` or `stay:0,5`; `stay:3,4` (next to her park hex (4,3)) the worst, as for the Hunchback.
5. The `stay` games are identical across the six checkpoints (95 %).

## Runs

Workstation, 2026-12-07, worktree `urbie-stay` at `6687136` (= master `3e908c0` + this entry), compiled pathfinder in
a scratch dir (fingerprint `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`, every log empty), 6 worker
processes. `runs/analysis/urbie_stay_1207/run.sh`: six checkpoints × 4 arms × 501 pocket seeds (of env seeds 1–2,000),
all exit 0, 58–110 s each; 12,024 games. Records (gitignored): `<tag>.json.gz` / `.txt` / `.log`; `table.py` →
`table.txt` (gates, rule table, Hunchback re-read), `stay_vs_go.py` → `stay_vs_go.txt` (diagnostic below).

**Gate 1 passed**: the `policy` arm equals the pocket-opening entry's on all 501 seeds of all six checkpoints. **Gate 2**:
the `stay` games are identical on all six UrbanMech checkpoints (0 differing games per target, outcome / rounds /
`round_series` / starts), and on both Hunchback reach checkpoints: one sample of 501 games per target and unit.

## Results

Points per 100 pocket games, ± 1 SE over the 501 env seeds (group statistic: stay − the group's mean `policy`, per seed).

### `stay` games (policy-free; identical for every checkpoint of a unit)

| Target | UrbanMech W / L / D | W − L | share | mean rounds | Hunchback W / L / D | W − L | share | mean rounds |
|---|---|---|---|---|---|---|---|---|
| `stay:2,4` | 277 / 201 / 23 | +15.2 | 58 % | 10.6 | 283 / 205 / 13 | +15.6 | 58 % | 7.0 |
| `stay:0,5` | 289 / 195 / 17 | **+18.8** | 60 % | 10.2 | 275 / 213 / 13 | +12.4 | 56 % | 8.0 |
| `stay:3,4` | 253 / 234 / 14 | +3.8 | 52 % | 9.8 | 252 / 227 / 22 | +5.0 | 53 % | 6.9 |

B* UrbanMech `stay:0,5` minus B* Hunchback `stay:2,4`, paired by seed (same start hexes): **+3.2 ± 5.9**.

### Against the policies (decision rule)

| Group | `policy` W − L per checkpoint | `stay:2,4` | `stay:0,5` | `stay:3,4` | B* per checkpoint | Δret 0.9 (B*) |
|---|---|---|---|---|---|---|
| UrbanMech reply (pred 9401 / 9402, oracle 9401 / 9402) | +4.0 / +9.6 / +7.4 / +15.4 | +6.1 ± 4.2 | **+9.7 ± 4.4** | −5.3 ± 4.5 | +14.8 / +9.2 / +11.4 / +3.4 | +0.212 |
| UrbanMech reach (9401 / 9402) | +0.0 / +0.6 | +14.9 ± 4.3 | **+18.5 ± 4.4** | +3.5 ± 4.4 | +18.8 / +18.2 | +0.429 |
| Hunchback reach (stored, re-read) | +0.8 / +1.4 | **+14.5 ± 4.4** | +11.3 ± 4.4 | +3.9 ± 4.5 | +14.8 / +14.2 | +0.320 |

(The Hunchback's ± 3.2 in the hand-back entry pooled the two identical `stay` samples; per env seed it is ± 4.4.)

**Rule.** Reply group: B* = `stay:0,5`, +9.7 ± 4.4, > 0 on 4 / 4, below +10 → **smaller** (by 0.3 points, 0.07 SE: on the
boundary; the reading is "about +10", not "clearly less than the Hunchback"). Reach group: +18.5, > 0 on both →
**comparable** (above the Hunchback's +14.5).

### Diagnostic: the stand against the earlier forced openings (not in the rule)

`stay:X,Y` minus the pocket-opening entry's `go:X,Y` / `hold:X,Y` (same seeds, the group's checkpoints averaged per
seed): reply `0,5` +6.5 ± 4.7 / +7.9 ± 4.5, `2,4` +1.0 / +1.9 (± 4.2–4.3), `3,4` −9.8 / −8.2; reach `0,5` +19.0 / +16.4,
`2,4` +6.5 / +6.6, `3,4` −0.5 / +2.6 (± 4.5–5.1). So on (0,5) the reply policies, handed the decision at first sight,
give back ~7 of the stand's value (reach ~17–19); on (2,4) they keep about all of it; on (3,4), beside her park hex,
standing still is worse than moving on.

## Conclusion

**The open position is worth as much to the UrbanMech as to the Hunchback.** Standing still on an open hex south of the
ridge from round ~2–4, facing her, the UrbanMech wins its pocket games 289 / 195 / 17 (`stay:0,5`, W − L +18.8, share
60 %), against the Hunchback's best 283 / 205 / 13 (+15.6): paired +3.2 ± 5.9, indistinguishable. The games are short
(~10 rounds) and decisive (3–5 % draws), not disarmed standoffs. So the branch "the open position itself is worse for
the 2 / 3-MP unit (lever: fire / melee control)" of the BACKLOG row is **not supported**.

Against the policies, by the committed rule: **reply group smaller, on the boundary** (+9.7 ± 4.4, positive on all four
checkpoints; the oracle 9402, the strongest pocket player at +15.4, gains least, +3.4), **reach group comparable**
(+18.5, the like-for-like counterpart of the Hunchback reach's +14.5). The reply policies are smaller only because they
already take part of the position's value with their own play (pocket W − L +4 to +15 against a stand's +18.8), not
because the position is worth less.

What this establishes: a static stand on (0,5) or (2,4) beats every UrbanMech checkpoint's pocket play (by +3 to +19 W − L
per 100 pocket games, ~+1 to +5 on the whole cell, the pocket being ~25 % of the starts); with the earlier entry, the
forced openings' "even" (+5.0 reply, +8.4 reach) was partly the policies' play after the hand-back (on (0,5) ~7 points
for the reply group, ~17–19 for the reach), not the position. The reward agrees: Δret at γ 0.9 of B* +0.21 (reply) /
+0.43 (reach), so the training reward pays the stand more than the policies' play — the signature of an exploration /
credit gap, not of a reward that pays holding.

What it does not establish: that a trained policy would take the open hex and keep it (the Hunchback reach walks back
when handed the decision), or how much more a unit that chooses range and cover would get from the open (the stand is a
lower bound on that, and also not a ceiling on the pred's: the Hunchback pred gets +29.7 over its reach, twice its
stand). It measures one matchup (Princess plays the same unit), on the pocket seeds only.

### Predictions scored

1. Reply group smaller (50 %), Δ(B*) +0 to +8: **branch right, size above the range** (+9.7, at the boundary).
2. Reach group comparable or smaller, +6 to +14: **comparable right, size above** (+18.5).
3. Absolute B* +4 to +14, below the Hunchback's; 30–120 draws; share 53–58 %: **wrong** (+18.8, above the Hunchback's;
   17 draws; share 60 %).
4. B* `stay:2,4` or `stay:0,5`, `stay:3,4` worst: **right** (`stay:0,5`).
5. `stay` games identical across the six checkpoints: **right** (0 differences).

## Next steps

No new row. The existing proposed row **"Stall-price arms on the Desert pocket seeds"** is sharpened (BACKLOG updated):
read the box's stall-price checkpoints with `--arms policy go:2,4 stay:0,5` and compare their pocket W − L with the
static stand's +18.8 — does a policy trained to stop stalling reach what standing on (0,5) gives, or beat it (as the
Hunchback pred beats its stand by ~15)? Workstation, ~5 min per checkpoint, no code, once those runs have finished.
