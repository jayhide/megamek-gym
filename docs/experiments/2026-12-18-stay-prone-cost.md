# What does the missing "stay prone" choice cost? (T-146)

> **Bottom line** — *Stay-prone cost (T-146)* · kind `diagnostic` · verdict `in-progress`
> **Q:** How often is a prone RL unit denied the stay on the current sim, and what would choosing it be worth?
> **A:** Running.

Date: 2026-12-18 · Status: in-progress (workstation, sim only, no training)
Git: megamek-gym `530e13d7` (worktree on branch `t146-stay-prone`); megamek unchanged (read only).

## Question

The action is (destination hex, facing). A prone unit's legal list holds the stay (the empty path, mp 0) and
its get-ups, and the (hex, facing) lookup lets a walk-speed get-up that ends on the stay's own (hex, facing)
replace the stay's entry, so the stay is often unselectable (earlier count, carried over from
[2026-12-06](2026-12-06-obs-los-gap-and-cap80-column.md): 50 / 69, 64 / 89, 22 / 55 prone decisions). User,
2026-12-18: measure first; the action design comes back to the user with the numbers.

## Method

`tools/analysis/stay_prone_cost.py run` on six current checkpoints (all trained on the new Princess, after
`66c6f3b`; each played with its own stored config, greedy, env seeds 1-1000):

| Cell | Checkpoint |
|---|---|
| Hunchback Woodland | `cnn-mir-hbk-woodland-ctl-kzero-us1217__9401` (1M, D-010 control) |
| Jenner Woodland | `cnn-mir-jenner-woodland-ctl-kzero-us1217__9401` (1M, D-010 control) |
| Trebuchet Desert Mountain 2 | `cnn-mir-treb-desert-ctl-kzero-us1217__9401` (1M, D-010 control) |
| Hunchback Desert Mountain 2 | `cnn-mir-hbk-desert-ctl-kzero-hs3m__9405` (3M, D-030 control) |
| UrbanMech Desert Mountain 2 | `cnn-mir-urbie-desert-ctl-kzero-hs3m__9405` (3M, D-030 control) |
| Locust Desert Mountain 2 | `cnn-mir-locust-desert-ctl-kzero-hs3m__9405` (3M, D-030 control) |

**Frequency.** At every RL decision with its unit prone: is the stay in the list, is it selectable under the
lookup, what did the policy choose (stay / get up in its hex / move away), and after the step: still prone, and
the number of get-up rolls made (the sim's retries, T-004). Decisions where the stay is the only legal move
(an unconscious pilot, a unit that cannot stand) are counted apart: no choice exists there.

**Value.** At every *denied* decision, clone the game and score by rollouts (64 per candidate and batch; the
policy greedy after the first move, Princess opposing, dice seeds shared by the candidates): the policy's move,
the stay, and the move holding the stay's key (the in-place get-up at the stay's facing) when that is not the
policy's move. Batch 1 says whether the stay beats the policy's move on win fraction; where it does, a fresh
batch 2 re-scores the two. **Rule gain** per denied decision = batch-2 difference where batch 1 preferred the
stay, else 0 (not biased upward by the selection). Per game = the sum over its denied decisions; 95 % bootstrap
interval over games. `Δ1` (batch 1, stay minus policy move, every denied decision) estimates "always stay".

**Limits.** The rollout policy never trained with the option and never saw itself stay down: the value is a
frozen-policy indication, a lower bound of what a policy trained with the stay could make of it, not a verdict
against the action (user rule). A per-game sum of per-decision gains is a first-order estimate (decisions in the
same game are not independent). Win fraction is the scoreboard's metric; W - L is reported beside it.

## Decision rule (committed before any number)

Measured quantity: rule gain in win-rate points per game, pooled over the six cells and per cell.

1. **Worth having before the batch retrain** (evidence that the option would ride the retrain usefully): pooled
   gain ≥ +0.5 pp per game with the interval's lower bound > 0, or any cell ≥ +1.0 pp with its lower bound > 0.
2. **Small on a frozen policy**: pooled interval contains 0 and its upper bound < +0.5 pp. The option is then
   not urgent by this measure; as a lower bound it does not argue against building it (after the retrain, or
   with the next action-space change).
3. **Between**: anything else; reported as such.

Design indications (reported, not a recommendation):
- *Keep the stay's entry in place of the colliding get-up* removes the in-place get-up at the stay's facing:
  its cost is read from how often the policy picks that key at prone decisions and the batch-1 value of the
  stay against it.
- *Posture dimension / separate stay action*: whether the stay-better decisions are ones where the policy gets
  up in place or ones where it walks away (a stay competes with every move, not only with its own key).

## Runs

## Results

## Conclusion

## Next steps
