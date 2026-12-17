# Split discount for the outcome reward: design note (open, the user's decision)

**Status:** design only, nothing built (D-030 asked for it; ML design the user wants to take part in). Origin: the Desert
hiding problem ([no-contact cost](experiments/2026-12-09-no-contact-cost.md), [D-030 screen](experiments/2026-12-17-hiding-screen.md)).

**Idea.** Keep `gamma` 0.9 for every shaping term and give the win / loss / draw term (`WinLossReward`) its own, longer
discount γ_o. Today a draw at the round-40 cap is worth −0.5 · 0.9^25 ≈ −0.04 at a decision 25 rounds earlier, so
hiding costs nothing the critic can see ([scope R2](experiments/2026-12-06-desert-standoff-scope.md): V ≈ G ≈ 0 at
the stand). At γ_o 0.99 the same draw is −0.5 · 0.99^25 ≈ −0.39: the outcome reaches the decision that causes it.

## What changes in the returns and the critic

- Two reward streams per step: r_s (all shaping, including any no-contact cost) and r_o (WinLoss, non-zero only on the
  last step). Return G_t = Σ_k γ_s^k r_s(t+k) + γ_o^(T−t) · z, z = +1 / −1 / −0.5 (draw).
- GAE cannot run once on the sum: the two streams have different TD errors. Run it twice, δ_s with (γ_s, λ) and δ_o
  with (γ_o, λ), each with its own bootstrap value at a rollout cut (128 steps cut episodes), and add the advantages.
- The critic therefore needs a value per stream: V_s and V_o (two outputs of the value head, or two heads on the
  shared trunk), value loss = sum of the two squared errors. V_o(s) is a discounted win-minus-loss estimate, bounded
  by 1: a well-posed target, unlike a long-horizon sum of noisy shaping.
- Policy loss unchanged (one advantage, normalised per minibatch as now). Truncation at the cap stays terminal (the
  round fraction is in the observation).

## How it differs from the rejected `gamma` 0.99 runs

The [gamma sweep](experiments/2026-09-04-gamma-sweep.md) and the `dl99` arm ([scope](experiments/2026-12-06-desert-standoff-scope.md))
lengthened the horizon of *every* term. Shaping is ~7/8 of the return's magnitude and dense, so its 40-step sum at 0.99
raised return variance and the critic fit worse (explained variance .36 vs .50 on Hunchback Desert under `dl99`),
and greedy wins went flat or down. A split discount leaves that sum at 0.9 and adds only one bounded, sparse term with
a long horizon: the variance it adds is at most that of the outcome itself. `dl99` also changed `draw_penalty` (0.5 to
1.0) at the same time; the split changes one thing.

## Evidence check on stored games (2026-12-16, old Princess, post hoc)

Games of the [engage value](experiments/2026-12-04-desert-engage-value.md) entry whose first standoff had Princess parked (966 UrbanMech, 793 Hunchback), value from that standoff on, scripted "go and fight" minus the policy's stand; shaping at 0.9 throughout (`runs/analysis/split_discount_1216/split.py`).

| | γ_o 0.9 (today) | γ_o 0.99 | what moves |
|---|---|---|---|
| UrbanMech, `hybrid` | −0.20 ± 0.03 | −0.06 ± 0.04 | about break-even |
| Hunchback, `latch:2` (best) | −0.83 ± 0.08 | −0.52 ± 0.09 | fighting still pays less |

Staying costs 0.38 at γ_o 0.99, against 0.94 under a 0.1 no-contact charge: the same direction, about 40 % of the push. `dl99` (a push of ~0.76, with all shaping at 0.99) halved the stands or better on these two units and left the Preta's. **Reading: plausible but weaker than the charge; expect partial at best alone.** The script's fight is worse than a trained one (the 0.1 charge solved the Hunchback below its scripted break-even), so this understates both levers. Not next unless the D-030 screen leaves hiding or a tax.

## Options

| Choice | Options | Lean |
|---|---|---|
| γ_o | 0.97 / 0.99 / 1.0 (undiscounted: G_o = z) | 0.99 (1.0 makes V_o the plain outcome probability; 0.99 keeps a mild preference for early wins) |
| Critic | (a) two outputs of one value head; (b) two heads on the shared trunk; (c) a separate outcome critic | (a): cheapest, trunk shared, one extra output |
| Advantage mix | A = A_s + A_o; or a weight w on A_o; or each normalised then summed | A_s + A_o, no weight (one change at a time) |
| What counts as outcome | WinLoss only; or also `LocationDestruction` (kills) | WinLoss only |
| With the no-contact cost | alone; or on top of the D-030 winner | alone first (is it a substitute for a stall price?) |

**Risk, already seen once:** a heavier win / loss weight made the agent stall for draws
([reward shaping](experiments/2026-09-02-reward-shaping.md): monotone harm). A longer outcome horizon also makes a
distant *loss* weigh more, so the policy could get more cautious, not less. The prediction is not one-sided; the arm
has to show s ≤ 5 % *and* W − L non-inferior, the D-030 bar.

**Cheapest test:** one key (`gamma_outcome`, default = `gamma`: bit-identical), two arms (control, γ_o 0.99) on the
UrbanMech / Hunchback Desert hiding cells and the Trebuchet (the cell that paid the no-contact tax), 2 seeds, at the
D-030 screen length; read with the D-030 rule.

## Questions for the user

1. γ_o: 0.99, 1.0, or a sweep?
2. Critic: two outputs of one head, or a separate outcome critic?
3. Equal advantage weights, or a weight on the outcome stream (a second knob)?
4. WinLoss only, or kills too?
5. Alone first, or only on top of the D-030 winner?
6. Do you want to write the GAE / value-head change yourself (it is ML logic), with Claude doing the config, logging
   and tests around it?
