# UrbanMech Desert pocket: what is a static stand in the open worth?

Date: 2026-12-07 · Status: in progress (design committed before any game)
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
