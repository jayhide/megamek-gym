# What is engaging the parked opponent worth? (Hunchback, Downtown cul-de-sac starts)

Date: 2026-11-24 · Status: in-progress
Git: megamek-gym `1031758` + this entry's commit, megamek unchanged

BACKLOG row "Price the draw for the Hunchback (and UrbanMech) on Downtown", its no-training first
step. Hunchback only; the UrbanMech's Downtown specialist is being retrained under finite ammo
([urbie finite ammo](2026-11-24-urbie-finite-ammo.md)) and is measured with the same command when
that checkpoint exists (see Setup).

## Hypothesis

From six of her 19 start hexes on City (Downtown) Princess walks into the (9,12) / (10,12)
cul-de-sac and stays; the `cover_requires_los` Hunchback specialist then waits out of sight and
85 % of those games are never-met draws ([draw-cause entry](2026-11-16-downtown-draw-cause.md):
15 W / 6 L / 121 D on 142 games). The one existing number for going in is the scripted
walk-forward unit from the same starts, 68 W / 71 L / 3 D on 142 games: a coin flip fought by a
script that cannot fight. That bounds engaging from below only.

**Question:** what is going in worth when the *trained policy* does the fighting, and is there a
feasible `time_cost` / `draw_penalty` under which that beats waiting in the policy's own return?

**Predicted** (written before the measurement; a six-game smoke run of the tool on one start hex
had been seen, nothing else):

- `policy` (the specialist, greedy) on the six starts: ≈ 10 / 5 / 85.
- `walk` (always step to the legal destination nearest the enemy by street distance): ≈ 48 / 50 / 2,
  the earlier number; keeping 2 or 3 hexes away changes it by under 5 points.
- `hybrid` (the specialist, with the walk script playing only the decisions of a standoff — no
  line of sight and Princess in the same hex for 3 decisions — and the policy fighting once there
  is line of sight): **≈ 55 / 40 / 5**, a decided-game win share of ≈ 58 %, between the script's
  49 % and the 69 % the policy scores when Princess comes to it (it attacks from the south into a
  position it never trained on). Whole cell (all 19 starts): 40.8 → ≈ 54 % wins.
- Return at `gamma 0.9`: every engaging arm is *below* the waiting policy at the current reward
  (a draw is worth ≈ 0, fights are lopsided against the agent in the shaping terms), and the
  break-even `time_cost` for `hybrid` is small (≤ 0.05 per round), because a parked draw pays the
  cost for 40 rounds and a fight for ~12.

**Decision rule.** On the six cul-de-sac starts, 200 games per start hex (1,200 paired games per
arm, the same env seeds and start hexes for every arm). "Best engaging arm" = the highest win %
among `walk`, `walk:2`, `walk:3`, `hybrid`, `latch` (SE ≈ 1.4 points per arm, so picking the best
of five biases it by about a point against thresholds of 10–25).

| Best engaging arm vs `policy`, paired | Verdict | What it changes |
|---|---|---|
| wins ≥ +25 points **and** W − L margin not lower by more than 5 points | **engaging clearly beats the draw** | A training arm to price the draw is the next box candidate. Its size comes from the sizing table: the smallest `time_cost` (at `gamma 0.9`) at which the arm's return ≥ the waiting policy's. If that is ≤ 0.2 per round (the value already run in the Preta objective experiment) or a `draw_penalty` ≤ 1.0 does it, propose that value; if neither, say so — the arm then needs `gamma` raised as well |
| wins < +10 points, **or** W − L margin lower by ≥ 10 points | **the draw is the right answer for a movement-only agent** | Row closes; these draws are attributed to firing control / melee |
| anything between | partial | Reported as such; no training arm proposed without a second look |

Why both conditions: the scoreboard counts wins, so any engaging arm that converts draws into
coin flips raises it; the margin condition asks that the wins are not bought with more than their
number in losses, i.e. that the unit is at least as well off fighting as waiting.

What the scripts can and cannot bound: every arm is a *lower* bound on what a policy trained to
engage could score (the walker picks its approach by distance alone; the hybrid's fighter never
trained on this fight). So "clearly beats" is safe from these arms; "does not beat" is weaker and
would be reported with that caveat.

Secondary, no rule attached: the same arms on the normal random deployment (1,000 games) for the
whole-cell number and to check the standoff trigger does not cost games elsewhere; `hybrid` with
`--stall-rounds` 2 and 5.

## Setup

- Checkpoint: `cnn-mir-hbk-downtown-coverlos__9401__20261116_233823` (Hunchback HBK-4G mirror, City
  (Downtown), `cover_requires_los: true`, 3M steps; scoreboard 40.8 % wins / 36.3 % draws).
- Tool: `tools/analysis/engage_value.py` (new, `tests/test_engage_value.py`). Sim, greedy, env
  seeds 1000+; the opponent's start is pinned to one hex per worker, the RL unit's stays random.
  Returns are the checkpoint's own training reward (`reward_mode: expected`, `draw_penalty 0.5`,
  `time_cost 0`), discounted from round 1.
- Baseline: the `policy` arm of the same run (not the 2 × 1000 scoreboard eval).
- Commands:

```bash
CK=runs/cnn-mir-hbk-downtown-coverlos__9401__20261116_233823/checkpoints/latest.pt
poetry run python tools/analysis/engage_value.py --checkpoint $CK --opp-starts culdesac \
    --games-per-start 200 --workers 6 --out runs/engage_value/hbk_culdesac.json
poetry run python tools/analysis/engage_value.py --checkpoint $CK --opp-starts all \
    --games-per-start 1000 --arms policy walk hybrid latch --workers 6 --out runs/engage_value/hbk_all.json
```

- UrbanMech, once `cnn-mir-urbie-downtown-ammo__9401__*` has finished and synced (one command;
  add `pocket` to `--opp-starts` for the three south-west hexes):

```bash
poetry run python tools/analysis/engage_value.py \
    --checkpoint runs/cnn-mir-urbie-downtown-ammo__9401__20261125_055618/checkpoints/latest.pt \
    --opp-starts culdesac --games-per-start 200 --workers 6 --out runs/engage_value/urbie_culdesac.json
```

## Runs

## Results

## Conclusion

## Next steps
