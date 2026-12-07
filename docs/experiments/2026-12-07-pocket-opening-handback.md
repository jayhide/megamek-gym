# Pocket opening with a later hand-back: repairing the control

Date: 2026-12-07 · Status: **in progress** (design committed before any quoted number)
Git: megamek-gym worktree branch `urbie-opening-2` off master `7912eb0` (`git diff 425b7e3 7912eb0 -- megamek_gym/` empty:
the same sim as the [pocket opening](2026-12-07-urbie-pocket-opening.md) records), main checkout's venv interpreter,
compiled pathfinder built into a scratch dir from this tree (fingerprint `f57cc0dd3a1bc2bc`,
`MEGAMEK_EXPECT_COMPILED_PATHFIND=1`). megamek: not used (no JVM). Workstation, ≤ 6 processes, one torch thread each.
Eval-only scripted arms on existing checkpoints; no training, no sim change.

## Question

BACKLOG row "Pocket opening with a later hand-back (repair the control)", from
[2026-12-07-urbie-pocket-opening.md](2026-12-07-urbie-pocket-opening.md) "Next steps" 1. That probe forced the
UrbanMech out of the Desert Mountain 2 north-west pocket and found the opening about even (best Δ(W − L) +5.0 ± 2.1 per
100 pocket games), but its method control failed: the same openings on the Hunchback **reach** checkpoints gave +0.5 ±
2.1 against the ≥ +15 required (the Hunchback **pred** policy's own opening is worth ≈ +34 W − L on those seeds). The
visible reason: the script handed back at first sight (~round 3) and the reach Hunchback walked back into the pocket in
80–93 % of games. **With a hand-back that keeps the unit in the open longer, does the control pass?** Only if it does
is the UrbanMech reading interpretable as "what committing to the open is worth".

## Design

Tool: `tools/analysis/pocket_opening.py` (this branch adds the arm kinds below, `tests/test_pocket_opening.py`). Same
seeds, paired reading, start-hex filter and route script as the earlier entry; only the hand-back changes.

**New arms.** The script goes to the target hex X,Y by the fastest path (unchanged route rule) and, once there, stays on
it facing the enemy; **sight no longer hands back**. Three hand-back rules — the **only** variants I allow myself, fixed
here and run at once (no further rule is tried after the readings, whatever they show):

| Arm | Script plays | Policy from |
|---|---|---|
| `open:X,Y@fire` | to X,Y and on it | the decision after the first round in which either side fired a weapon while the RL unit stood in the open (rows y ≥ 4) at fire time — "through the first exchange in the open"; if none, round 13 (`--hold-cap` 12) |
| `open:X,Y@6` | every decision of rounds 1–6 | round 7 |
| `open:X,Y@10` | every decision of rounds 1–10 | round 11 |

Plus one **diagnostic, not eligible for the control**: `stay:X,Y`, the script for the whole game (the open hex as a
fixed position, the policy never plays). It separates "the open position is worth something to this unit" from "the
policy keeps it when handed back".

Targets as before: (2,4), (0,5), (3,4). So per checkpoint: `policy` + 9 hand-back arms + 3 `stay` arms = 13 arms.

**Limits of the stand-in.** A later hand-back keeps the unit in the open, but the script stands still on one hex,
facing her; it does not pick range, cover or the moment to step back. If fights are decided before the hand-back (a
smoke, below, saw games ending by round 10), `@10` is close to `stay`, a static script, not the policy committing.
So `@fire` is the most "policy-like" and `@10` the least; the rule below prefers the earliest hand-back that passes. A
control failing under all three can mean either that the hand-back is still not right **or** that the reach policy
fights worse from the open than the pred (the pred's +34 includes reply-informed fighting: its own pocket fights split
~68 : 32 W : L, the reach Hunchback's forced fights in the earlier entry ~50 : 50). The fight win share W / (W + L) per
arm and the `stay` arms are reported to tell those apart, outside the rule.

**Checkpoints** (`latest.pt`, own saved configs): control Hunchback reach `cnn-mir-hbk-desert-sb1202` 9401 / 9402;
reference (diagnostic, `policy` arm only) Hunchback pred `cnn-mir-hbk-desert-pred-og1206` 9401 / 9402 — its own pocket
W − L on the same seeds, paired with the reach `policy` arm by seed; UrbanMech reply `cnn-mir-urbie-desert-pred-og1202`
and `cnn-mir-urbie-desert-reachreply-og1202` 9401 / 9402 (four); UrbanMech reach `cnn-mir-urbie-desert-sb1202` 9401 /
9402.

**Games.** Env seeds 1–2,000, pocket RL starts only (501 seeds, the same for every checkpoint), greedy. **Order: control
first.** The UrbanMech checkpoints are run only if the control passes.

**Gate.** The `policy` arm equals the earlier entry's `policy` arm records (`runs/analysis/urbie_opening_1207/`) game
for game (outcome, rounds, `round_series`) on every checkpoint run; the sim is unchanged since, so any difference is a
tool error and stops the reading.

## Decision rule (pre-registered)

Statistic as before: paired Δ(W − L) of an arm against `policy`, points per 100 pocket games, pairs pooled in a group.

**Control (Hunchback reach, both seeds pooled), per hand-back rule R ∈ {`@fire`, `@6`, `@10`}:** R *passes* if its best
target arm has Δ(W − L) ≥ +15 and > 0 on each seed (the earlier entry's criterion, unchanged).

- If some R passes, the **chosen rule** is the first passing one in the order `@fire`, `@6`, `@10` (the earliest
  hand-back, the most policy and the least script). The UrbanMech groups are then run, and read under the chosen rule
  only (its three target arms; A* = the best of three).
- If none passes: **control fails, method not repairable by hand-back timing** within these three rules. The UrbanMech
  groups are not run. The report says which of the two readings above the diagnostics favour (`stay` passes ≥ +15 while
  every R fails → the policy undoes the open even late; `stay` fails too → the reach Hunchback does not win from these
  hexes, the pred's gain is its fighting, not the position).

**UrbanMech groups (only if a rule passed), under the chosen rule** — the earlier entry's table, unchanged:

| Best opening A* (UrbanMech reply, four checkpoints pooled) | Verdict |
|---|---|
| Δ(W − L) ≥ +10 and > 0 on at least 3 of the 4 checkpoints | **the open pays**: the hold is a learning failure |
| all three arms Δ(W − L) ≤ −5 | **holding is right** against these openings |
| between | **even** (with a working control: the opening is genuinely worth little for the UrbanMech) |

For *pays*: A*'s mean return at γ 0.9 against `policy`'s — ≥ → exploration / credit failure, below → reward-design
outcome. UrbanMech reach (two checkpoints) read the same way, "≥ 3 of 4" read as "both", reported beside it.

## Prediction (written before any quoted number)

Seen before writing: the earlier entry's full records (gate, per-arm numbers above), and one smoke of this branch's tool
on Hunchback reach 9401, seeds 1–60 (18 pocket games; arms `policy`, `open:2,4@fire`, `@6`, `@10`, `stay:2,4`): `@fire`
handed back at mean round 3.7 and the unit was back in the pocket / mouth by round 6 in 16 of 18; `@10` / `stay` games all
ended by round 10; every arm within ~1 paired SE (± 17–24) of `policy`.

1. **`@fire` fails the control** (80 %): the first exchange in the open comes about when sight did (round 3–4) and the
   reach policy walks back as before, Δ(W − L) ≈ 0.
2. **Control overall: fails** (55 %), passes under `@6` or `@10` (45 %). The reach Hunchback's forced fights split near
   50 : 50 in the earlier entry; keeping it in the open longer converts more draws to fights but not to a W : L split near
   the pred's.
3. **`stay` arms**: best Δ(W − L) +5 to +15, fight win share 52–60 % (the open position is worth a little to the
   Hunchback; the pred's gain is mostly its fighting).
4. **Hunchback pred reference**: its pocket W − L minus the reach's on the same seeds +25 to +40.
5. **If the control passes, UrbanMech reply: even** (55 %), A* +3 to +10; pays 35 %.

## Runs

## Results

## Conclusion

## Next steps
