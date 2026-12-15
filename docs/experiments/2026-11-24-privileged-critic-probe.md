# Privileged critic: offline precheck (Preta vs Hunchback, Woodland)

> **Bottom line** — *Privileged critic: offline precheck* · kind `diagnostic` · verdict `rejected`
> **Q:** Would a value head that also sees the Princess-reply planes give the predicted-reply actor a better baseline?
> **A:** No: critics fitted with the reply planes predict returns no better (held-out R2 change -0.006, bar 0.02) while a reward control adds +0.07. The predicted-to-oracle gap is not a value-estimation gap.

Date: 2026-11-24 · Status: concluded (2026-11-24)
Git: megamek-gym `17f0a9c`, megamek `06515dd384` (no Java changes)

**Note (2026-11-25) — measured on the old sim:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. The probe's decisions and returns were collected before the fix; the predicted-reply policies it studies win 82.0 % on the corrected sim (50.0 here). Not repeated. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

Backlog row "Privileged critic (reply channels for the value head only)": the actor keeps the
opponent-agnostic observation (reach + predicted-reply channels, 50.0 ± 1.2 greedy), the value
head also sees `princess_reply_channels` during training and is discarded afterwards. The row
proposed 3 training seeds against 50.0 with a bar of +2.5.

A privileged critic can reach the actor only one way: a better baseline, hence a lower-variance
advantage. That requires the privileged input to **explain return variance the actor's
observation does not**. This is checkable without training a policy, and one free reading already
exists: the reach + oracle-reply runs (`cnn-preta-hb-reachreply__950{1,2,3}`, 56.1 greedy), whose
critic sees the reply planes through the shared encoder, end training at explained variance
0.590 / 0.582 / 0.588 and value loss 0.152 / 0.165 / 0.157, against 0.582 / 0.579 / 0.568 and
0.153 / 0.158 / 0.161 for the predicted-reply runs (last 10 % of updates). A +0.01 difference,
confounded by the different policies and by the critic's mean pool, which dilutes per-destination
planes. The earlier critic probe ([2026-09-01](2026-09-01-critic-head-probe.md)) found the value
plateau is transition noise (dice, the opponent's move) and that no head design moves it.

**Predicted outcome: no gain.** The reply planes describe the consequence of each *candidate*
destination; V(s) does not know which one is taken, and what they add about the state is small
next to the dice. So by the project's cheapest-diagnostic rule the training arm is downgraded to
an offline probe, and training is queued only if the probe says the planes carry value signal.

**Probe.** Sampled play (the training distribution) with the three `cnn-preta-hb-pred__950{1,2,3}`
checkpoints, 500 games each. Per decision: the observation, the four reply planes computed for
the same state (`reply.predict_replies`, as the oracle runs see them), the reward, the
checkpoint's value. Fresh critics (`SpatialEncoder` + 512-512 MLP, as the agent's) are fitted on
70 % of the games with and without the planes as four extra board channels, epoch chosen on 15 %,
reported on the last 15 % (split by game). Two heads: the agent's mean pool, and mean + max pool
so a per-destination plane is not diluted. Two targets: the trainer's own (GAE(0.95) advantage +
the checkpoint's value) and the Monte Carlo return, both at `gamma` 0.9. Two fit seeds.

Positive control: the observation plus the step's *own reward* as an input (one round of
hindsight; +0.08 R² on the vs-Hunchback set in the 2026-09-01 probe). It shows the probe can see
an informative extra input and bounds what any privileged fact about the coming round can add.

**Decision rule** (Δ = held-out R² of the best privileged head − best actor-input head, per
target; a Δ cuts the advantage's variance by about Δ / (1 − R²)):

| Outcome | Verdict |
|---|---|
| Δ < 0.02 on both targets | row rejected without training (< ~5 % of advantage variance) |
| Δ ≥ 0.05 on either target | implement the split observation path, 3 seeds on the pred recipe vs 50.0 ± 1.2, bar +2.5 |
| in between | inconclusive; the training arm is the user's call |
| control Δ < 0.03 | probe insensitive, result void |

## Setup

- Tool: `tools/analysis/privileged_critic_probe.py` (`collect` / `fit`); workstation, no box time.
- Checkpoints: `runs/cnn-preta-hb-pred__950{1,2,3}__20261111_*/checkpoints/latest.pt`
  (`configs/pred_preta_s{1,2,3}.yaml`), sampled actions, seeds 700000 + game id.
- Data and fit record: `runs/analysis/privileged_critic/` (gitignored).
- Baseline for any training arm: pred 50.0 ± 1.2, oracle on the same layout 56.1 ± 1.2
  ([2026-11-11](2026-11-11-predicted-reply-channels.md)).

## Runs

No training and no box time. Workstation, 2026-11-24:

- `collect`: 1,500 sampled games (500 per checkpoint), 50,373 decisions, 43.4 % sampled win rate,
  3 minutes on 12 workers. RL moves first on 50.5 % of decisions; the reply planes are non-empty
  on every one.
- `fit`: 12 epochs, batch 512, Adam 1e-3 cosine, 2 seeds per cell; split 35,328 / 7,344 / 7,701
  decisions (1,050 / 225 / 225 games). Record: `runs/analysis/privileged_critic/fit.json`.

## Results

Held-out R² of the return (test games, mean of two fit seeds; individual seeds in brackets):

| Target | Head | actor obs | + reply planes | + own reward (control) |
|---|---|---|---|---|
| GAE (trainer's) | mean pool | 0.533 [0.535, 0.531] | 0.533 [0.532, 0.534] | 0.605 [0.600, 0.610] |
| GAE (trainer's) | mean + max | 0.541 [0.539, 0.543] | 0.535 [0.535, 0.536] | 0.609 [0.611, 0.607] |
| Monte Carlo | mean pool | 0.448 [0.450, 0.446] | 0.447 [0.447, 0.447] | 0.516 [0.511, 0.521] |
| Monte Carlo | mean + max | 0.452 [0.444, 0.461] | 0.447 [0.439, 0.454] | 0.517 [0.518, 0.516] |

| Target | Δ reply planes (best head − best head) | Δ control |
|---|---|---|
| GAE | **−0.006** | +0.068 |
| Monte Carlo | **−0.005** | +0.065 |

- The reply planes add nothing: Δ is −0.005 / −0.006, inside the fit-seed spread (≤ 0.017 between
  seeds of one cell) and on the wrong side of zero in three of four cells. Train R² is unchanged
  too (0.617 vs 0.617, 0.626 vs 0.624 on GAE), so the planes are not even fitted as noise.
- Restricting to the decisions where the planes hold a prediction (RL moves first) changes
  nothing: GAE mean pool 0.547 → 0.548, mean + max 0.552 → 0.545.
- The control is seen clearly: the step's own reward is worth +0.065 to +0.068 on both targets
  and both heads, every seed, so the probe is sensitive at this data size (rule: ≥ 0.03).
- The probe critics, fitted on 35k decisions, sit below the checkpoints' own critics on the same
  test games (0.587 GAE / 0.508 Monte Carlo after 3M steps each). The comparison is between
  probes at equal data, so this does not bias Δ, but the absolute level is data-limited.
- Agrees with the free reading from the training logs (oracle-reply runs' critics at explained
  variance 0.587 vs 0.576 for the predicted-reply runs).

## Conclusion

**Rejected without training** (rule: Δ < 0.02 on both targets; measured −0.006 and −0.005, control
+0.07). The Princess-reply planes do not explain return variance that the predicted-reply
observation leaves unexplained, so a critic that sees them has no better baseline to offer and a
privileged-critic training arm has nothing to transmit to the actor. Three 7-hour runs and the
split observation path in `agent.py` were not needed.

What this rules out: the 50.0 → 56.1 gap between the predicted-reply and oracle policies is not a
value-estimation gap. The oracle helps the *actor* rank candidate destinations; it tells V(s)
nothing, because the planes describe each candidate's consequence and the state's value averages
over what the policy will pick — which the actor's own 40 channels already determine as well as
the oracle does. The critic's unexplained variance is the round's dice (one round of hindsight is
worth 7 R² points) and no observation-side input can supply that.

With the predictor line closed on 2026-11-21 and this, the opponent-information line on Preta vs
Hunchback ends at the predicted-reply channels (50.0, 54 % of the oracle's gain). The matchup's
remaining headroom is per-round damage, i.e. firing control.

## Next steps

1. **Firing control** (Future Goal 4; user-scoped). Now the only open lever on Preta vs Hunchback
   and the largest part of the decision space the agent does not control. Question for the first
   step: what is the cheapest sim-side action dimension (target / torso twist / weapon subset)
   whose value an oracle-style precheck can size before any training? Needs a design pass with
   the user, not a queue file.
2. **UrbanMech Downtown draw diagnosis** (existing row, replays only, no training). Why does the
   one unit that can enter the CF-40 buildings still draw 42 %? `mirror_draw_diagnosis.py` on the
   retrained specialist. The cheapest open item on the specialists' margin; next cycle's pick.
3. **Price the draw for the Hunchback on Downtown** (open item of the 2026-11-16 entry): size a
   `time_cost` with a scripted go-round policy before any training arm.
4. Not proposed: an action-conditioned (Q-style) privileged critic. The planes are per-candidate,
   so Q(s, a) could use them, but PPO's baseline must not depend on the action, and the actor-side
   use of the same information is already measured (the oracle channels themselves).
