# Pocket opening with a later hand-back: repairing the control

> **Bottom line** — *Pocket opening with a later hand-back* · kind `diagnostic` · verdict `inconclusive`
> **Q:** Does handing control back later (after the first exchange in the open, round 6 or 10) repair the Hunchback control of the pocket-opening probe?
> **A:** No: the control fails under all three rules (best +12.4 vs the needed +15); the reach policy walks back when handed the decision. Static stand +14.5 vs the pred policy's +29.7; the UrbanMech result stays a lower bound.

Date: 2026-12-07 · Status: **concluded 2026-12-07** — **control fails under all three hand-back rules; the method is
not repairable by hand-back timing**, so the UrbanMech groups were not run (pre-registered). Best rule `@10`: Δ(W − L)
+12.4 ± 3.1 against ≥ +15; `@6` +5.4, `@fire` −5.7. The diagnostic `stay` (script all game) also falls short, +14.5 ±
3.2, against the Hunchback pred's own +29.7 ± 3.0 over the reach on the same seeds: the open position alone is worth
about half of the pred's gain to the Hunchback, the rest is how the pred fights from it. Design committed (`3134e84`)
before any quoted number.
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

Workstation, 2026-12-07, worktree `urbie-opening-2` at `3134e84` (= master `7912eb0` + the entry, the arms and their
tests), compiled pathfinder in a scratch dir (fingerprint `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`, no
fallback warning or error in any log), 6 worker processes, one torch thread each.
`runs/analysis/pocket_handback_1207/run.sh <run> [arms]`, all exit 0: Hunchback reach 9401 / 9402 with the 13 arms (113
/ 131 s), Hunchback pred og1206 9401 / 9402 `policy` only (32 s each). 501 pocket seeds of 2,000 per checkpoint (the
same 501 as the earlier entry): 14,028 games. Records (gitignored): `<tag>.json.gz` / `.txt` / `.log`, `table.py` →
`table.txt`. UrbanMech checkpoints: **not run** (control failed, rule).

**Gate passed.** Both reach checkpoints' `policy` arm equals the earlier entry's `policy` arm on all 501 seeds (outcome,
rounds, `round_series`, starts).

## Results

Paired against `policy` on the same seed, points per 100 pocket games, ± 1 SE; share = W / (W + L) of the arm's games;
p+m r10 = in the pocket or its mouth at round 10 (games still running).

### Control: Hunchback reach, both seeds pooled (1,002 pairs per arm)

| Arm | ΔW | Δ(W − L) | per seed | share | hand-back (mean round) | p+m r10 | games ended ≤ r10 | Δret 0.9 |
|---|---|---|---|---|---|---|---|---|
| `open:2,4@fire` | +15.1 | −10.4 ± 2.4 | −10.0 / −10.8 | 41 % | 98 % (r3.8) | 86–95 % | 33–36 % | −0.327 |
| `open:0,5@fire` | +18.6 | **−5.7 ± 2.5** | −6.6 / −4.8 | 46 % | 98 % (r3.8) | 92–93 % | 35–37 % | −0.182 |
| `open:3,4@fire` | +25.4 | −16.9 ± 2.9 | −18.6 / −15.2 | 40 % | 97 % (r4.0) | 33–70 % | 54–60 % | −0.626 |
| `open:2,4@6` | +37.3 | **+5.4 ± 2.9** | +5.2 / +5.6 | 54 % | 50 % (r7) | 81–85 % | 69–72 % | +0.141 |
| `open:0,5@6` | +31.4 | +2.3 ± 2.7 | +2.8 / +1.8 | 52 % | 56 % (r7) | 92–94 % | 60–63 % | +0.040 |
| `open:3,4@6` | +37.8 | −0.7 ± 3.1 | −0.6 / −0.8 | 50 % | 45 % (r7) | 40–62 % | 75–80 % | −0.167 |
| `open:2,4@10` | +48.9 | **+12.4 ± 3.1** | +12.4 / +12.4 | 57 % | 9 % (r11) | 0 % | 91 % | +0.302 |
| `open:0,5@10` | +43.2 | +7.9 ± 3.0 | +8.4 / +7.4 | 55 % | 20 % (r11) | 0 % | 80 % | +0.123 |
| `open:3,4@10` | +43.2 | +3.3 ± 3.2 | +3.6 / +3.0 | 52 % | 8 % (r11) | 0 % | 92 % | −0.065 |
| `stay:2,4` (diag.) | +51.4 | +14.5 ± 3.2 | +14.8 / +14.2 | 58 % | — | 0 % | 91 % | +0.320 |
| `stay:0,5` (diag.) | +49.8 | +11.3 ± 3.2 | +11.6 / +11.0 | 56 % | — | 0 % | 80 % | +0.157 |
| `stay:3,4` (diag.) | +45.2 | +3.9 ± 3.2 | +3.6 / +4.2 | 53 % | — | 0 % | 92 % | −0.050 |

`policy`: 9401 W / L / D 29 / 25 / 447, 9402 22 / 15 / 464 (share 54 / 59 %).

**Reference, Hunchback pred og1206** (its own `policy` arm, same seeds): 309 / 154 / 38 and 308 / 154 / 39 (share 67 %);
minus the reach `policy` on the same seed, Δ(W − L) **+29.7 ± 3.0** pooled (+30.1 / +29.3). In the pocket or its mouth at
round 6 in 47 / 72 % of its games: the pred does not always leave by round 6 either.

**Rule.** `@fire`: A* `open:0,5@fire` −5.7, fails (every target ≤ −5). `@6`: A* `open:2,4@6` +5.4, fails. `@10`: A*
`open:2,4@10` +12.4 ± 3.1, > 0 on both seeds, below +15: fails. **No rule passes → control fails; UrbanMech groups not
run.** `stay` (diagnostic) best `stay:2,4` +14.5 ± 3.2: also below +15 → by the pre-registered reading, the diagnostics
favour "the reach Hunchback does not win from these hexes as the pred does; the pred's gain is its fighting, not (only)
the position" — though `stay` sits at half the pred's gain (+14.5 of +29.7), so the honest form is *half and half*.

**A caveat on the SEs of the late arms.** The `stay` arms do not use the checkpoint, so their games are identical on 9401
and 9402 (283 / 205 / 13 both; the per-seed difference is the baseline's), and `@10` games mostly are (80–92 % end before
the hand-back). For these arms the two "seeds" are one sample of the arm, and the pooled SE understates the uncertainty
of a policy comparison. It does not change any verdict (the point estimates are below +15).

## Conclusion

**The control cannot be repaired by moving the hand-back.** Three hand-back rules, fixed in advance, none passes:

- **Hand back after the first exchange in the open (`@fire`) is worse than at first sight**: the exchange comes at round
  ~3.8 (when sight did), the reach policy, handed the decision under fire in the open, walks back (86–95 % in the pocket /
  mouth at round 10) and loses the fights it started (share 40–46 %, Δ(W − L) −6 to −17; the sight hand-back of the
  earlier entry was +0.5 to −9).
- **Fixed round 6**: half the games are decided before the hand-back; in the other half the policy walks back (81–94 % at
  round 10 for (2,4) / (0,5)). +5.4 at best.
- **Fixed round 10**: +12.4 at best, but 91 % of those games end before the policy plays a move, so the arm is the
  static script (`stay:2,4` +14.5), not a policy that commits to the open.

So for this pair of checkpoints, every scripted opening either hands the decision back to a policy that undoes it, or
measures a script standing on a hex. The method cannot stand in for "a policy that commits to the open and fights from
it": the reach Hunchback was never trained to fight from the open and retreats when given the choice. What the arms
*do* say about the Hunchback: the open position alone (a static stand on (2,4) from round ~2) is worth about +14.5 W − L
per 100 pocket games over the reach policy's own play (fight share 58 %), roughly half the pred's +29.7 (share 67 %);
the other half is how the pred fights (and moves) once there.

**What it means for the UrbanMech reading of [the earlier entry](2026-12-07-urbie-pocket-opening.md)**: its "even"
(+5.0 reply, +8.4 reach) stays a lower bound with an unvalidated method; this entry does not make it decisive either
way, and the pre-registered rule forbids reading the UrbanMech under a failing control. The `stay` arm is not a
substitute for the control — on the Hunchback it reaches only half of a known learned gain — so a UrbanMech `stay`
reading would bound the *position's* worth, not the opening's.

### Predictions scored

1. `@fire` fails (≈ 0): **right on the verdict, wrong on the size** (−5.7 at best; worse than the sight hand-back).
2. Control overall fails (55 %): **right**; near-miss under `@10` (+12.4 ± 3.1).
3. `stay` best +5 to +15, share 52–60 %: **right** (+14.5, 58 %).
4. Pred reference +25 to +40: **right** (+29.7).
5. UrbanMech reply under a passing rule: **not scored** (not run).

## Next steps

Proposed as BACKLOG rows, ranked:

1. **UrbanMech open-position value (`stay` arms)** — what a static stand in the open from round ~2 is worth to the
   UrbanMech checkpoints' pocket games, against the Hunchback's +14.5 (about half its pred's learned gain). Not a
   repaired control: it bounds the position, not the opening. If the UrbanMech's `stay` is ≤ 0 where the Hunchback's is
   +14.5, the open position itself is worse for the 2 / 3-MP unit (lever: fire / melee control, not exploration); if
   it is comparable, the earlier "even" was the policies undoing the opening. `pocket_opening.py --arms policy stay:2,4
   stay:0,5 stay:3,4` on the six UrbanMech checkpoints, workstation, ~15 min, no code.
2. The method itself is retired for "is the opening worth it" questions: an opening worth having is one the policy
   keeps, so the deciding experiment is a trained one (the box's stall-price arms, already proposed: read their pocket
   games with `--arms policy`).
