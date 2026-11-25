# The story so far

A two-minute read of what the experiment log adds up to. Each section links to the entry with the runs, tables and caveats; the [index](README.md) lists every entry and the [backlog](BACKLOG.md) tracks ideas and their status.

All win rates are greedy (argmax) play against MegaMek's Princess AI. Since 2026-10-22 they are measured on 2,000 seeded episodes per checkpoint and reported as mean ± SD over three training seeds.

## 1. A working agent, and a plateau

PPO with a CNN over the hex board learns to beat Princess in a Trebuchet mirror match: 78.8 ± 0.7% on the Woodland board ([baseline](2026-10-07-woodland-baseline-preta-testbed.md)) and about 74% on Desert Mountain. Then it stops improving. The first round of experiments asked whether the training recipe was the limit.

- Removing running observation normalization had no net effect and was kept for train/eval consistency ([entry](2026-08-31-remove-obs-normalization.md), [follow-up](2026-09-01-desert-elevation-followup.md)).
- The critic's low explained variance was traced to dice and opponent randomness, not to the value head's design ([entry](2026-09-01-critic-head-probe.md)).
- Lowering the value-loss weight gave a small, mechanistically verified gain and became the default ([entry](2026-09-02-vf-coef.md)).
- Reweighting the reward toward win/loss, potential-based shaping and a longer discount horizon all failed or hurt. The dense shaping terms turned out to be what keeps the agent engaged; without them it stalls for draws against a stronger opponent ([reward shaping](2026-09-02-reward-shaping.md), [gamma sweep](2026-09-04-gamma-sweep.md)).

## 2. Is the plateau a ceiling?

To separate "the dice cap the win rate" from "the policy is leaving wins on the table", a search oracle was built: at each decision it clones the game, tries candidate moves, and scores each with sampled-dice rollouts.

Search on top of the trained policy won clearly more than the policy alone (about 79 to 87% against 67 to 74% on the desert mirror, depending on the measurement). So the plateau was not a ceiling. The regret was diffuse, a small loss on many choices between similar-looking hexes, with no single situation to fix ([entry](2026-09-03-search-oracle.md)).

## 3. Behavior cloning, and a retraction

If the policy can represent the oracle's choices, cloning them should close the gap. A cloning pipeline was built with deterministic replay to regenerate observations and three labelling rules.

An early result showed +8 points. It did not survive: re-evaluation found that `eval.py` had never seeded the simulator, so earlier evals were noisier than believed. With seeding fixed and 2,000 episodes per arm, no clone beat its source (70.5 to 74.1 against 72.5). The +8 was retracted and the evaluation protocol changed for every later experiment ([entry](2026-09-05-behavior-clone-oracle.md)).

## 4. The gap was missing information

The oracle's good moves differed from the agent's on one thing the observation did not contain: what the opponent would do next. Princess is deterministic in the sim, so her reply to each candidate destination can be computed and drawn onto the board as four extra channels.

That closed the gap. Desert mirror 74.1 → 87.5, Trebuchet vs Hunchback 53.0 → 61.2, with every reply-on seed above every reply-off seed and no oracle regret left ([entry](2026-10-22-princess-reply-feature.md)). On Preta vs Hunchback, a matchup that had drawn half its games under every objective tried ([entry](2026-10-20-preta-objective.md)), wins rose from 39.0 to 54.8 as draws converted to wins ([entry](2026-11-09-reply-woodland.md)).

## 5. Rejecting the result as a default

The reply channels encode one opponent's decision procedure. They would not exist against a different bot, a self-play copy or a human, and the project's goal is a policy that generalizes. So the feature was reclassified as a ceiling measurement and turned off by default, and a design rule was written down: the agent may only see what would exist against any opponent.

A robustness probe (Princess picking randomly among her top moves) did not degrade the reply-on agents, but the perturbation turned out to move her only about one hex, so it could not settle whether the agents had learned range control or oracle reading ([entry](2026-11-10-reply-robustness.md)).

## 6. Generalizable replacements

The question now is how much of the ceiling can be recovered from information any opponent provides.

- **Enemy reachable set** (where the enemy *can* move, a rules fact): recovers all of the oracle's gain on the mirror (81.2 against 81.2) and 23% on Preta vs Hunchback (42.7 against a 54.8 ceiling), at no throughput cost. The value of the oracle there is in which move the opponent picks, not which moves it has ([entry](2026-11-10-enemy-reach-channels.md)).
- **Auxiliary opponent-prediction head** (learn to predict the enemy's position from what it actually did): rejected. The head predicts the Hunchback's exact hex 70% of the time, and the policy does not improve (42.2 against 42.7 at a light weight; 38.0 at a heavy one, which starves the policy gradient). Knowing where the opponent will stand is one step short of knowing what that does to each candidate move, and the policy could not take that step on its own ([entry](2026-11-10-aux-enemy-head.md)).
- **Predicted-reply channels** (derive the oracle's consequence features from the learned prediction): recovers 54% of the oracle's gain — 50.0 against 42.7 for the reach channels and 56.1 for the oracle on the same layout, every seed. The opponent model that was useless as an encoder-shaping term is worth most of the oracle once its prediction is turned into what it does to each candidate move. The remaining gap is the 30% of decisions where the predicted hex is wrong; next is carrying the prediction's uncertainty into the planes ([entry](2026-11-11-predicted-reply-channels.md)).
- **Distribution-carrying predicted-reply planes** (hedge the predicted hex: the planes' expectation over the predictor's top-5 hexes, or a confidence plane next to the argmax planes): rejected. 50.4 ± 2.3 and 49.4 ± 1.4 against 50.0 ± 1.2 for the argmax planes, with the same draw and loss rates. The oracle's remaining +6.1 is not in the mispredicted hexes in a way averaging fixes; the next question is whether it is in the enemy's facing and movement state at that hex, which the oracle takes from Princess's path and the learned block guesses.
- **Hex or facing?** Two eval-only arms on the existing checkpoints split that gap without training ([entry](2026-11-20-oracle-ghost-facing.md)). Given the opponent's true hex in place of the predicted one, the predicted-reply policies rise from 50.0 to 53.0 with no retraining; made to read the guessed facing and movement state, the oracle-trained policies fall from 56.1 to 54.0. The mispredicted hex is at least half of the gap and the facing guess at most a third. How much more accurate the predictor could be made was the open question.
- **What is predictor accuracy worth?** Not enough ([entry](2026-11-20-predictor-accuracy.md), eval-only and offline). Correcting the predictor on a third or two thirds of decisions gives 50.8 and 52.2: the gain is linear, about 1.1 win points per 10 accuracy points. Fine-tuning the predictor on the policies' own decisions lifts it from 0.73 to 0.81 under greedy play, which the curve prices at +0.7, and swapped in under the same policies it scores 49.4 against 50.0. The predictor line stops at the predicted-reply channels as they are; no training run was needed to decide it.
- **Privileged critic** (the value head sees the oracle during training, the actor never does): rejected before any training ([entry](2026-11-24-privileged-critic-probe.md)). Fitted offline on 50,000 decisions of the predicted-reply policies, a critic given the oracle's planes predicts returns no better than one without them (held-out R² lower by 0.006), while a control input that does carry information, the round's own reward, adds 0.07. The oracle helps the actor rank moves; it tells the value function nothing, so there is no better baseline to pass on. The opponent-information line on this matchup ends at the predicted-reply channels; what is left there is damage rate, which is firing control.

## 7. The recipe in every fair fight

With the opponent-prediction line paused at the predicted-reply channels, the reach-on recipe was run as a mirror match for all six sim units on all five boards, one seed each ([entry](2026-11-12-mirror-survey.md)). On the four open boards every unit wins 70 to 88% with almost no draws, including the slow brawlers the hypothesis expected to be coin flips (Hunchback and UrbanMech 74 to 81%). Two structures sit outside that: the Preta draws and loses more everywhere (57% mean, 19 to 29-round games — the same per-round damage problem as its asymmetric matchup), and Downtown stalls everything slower than a light (10 to 46%, 35 to 85% draws at the round cap). Losses are 10 to 25% in nearly every cell; where the win rate falls, games are timing out, not being lost. The Woodland Trebuchet replication matched its reference within the seed spread. A replay diagnosis showed the Downtown draws are games in which neither unit ever finds line of sight (nobody is in a building), and the Preta's long games are slow attrition from two heat-limited PPCs, about 4 damage a round against the Trebuchet's 14. Re-running Grasslands with the deployment zones on the board's long axis (a 27 to 30-hex opening instead of 13 to 15) changed nothing for the worse: every unit still closed and finished, draws stayed at or below 1% except the Preta's 4%, and the mean win rate rose 2.8 points, so the 40-round horizon is not what limits the recipe. The full table is kept as the standing scoreboard in [BASELINES.md](BASELINES.md).

## 8. How much of that is the board?

Each of the survey's 30 checkpoints was then evaluated on the other four boards ([entry](2026-11-14-cross-board-transfer.md)). The policies lose 22 points on average off their training board (69.6 against 47.3), every unit between 17 and 26. Downtown and Desert, the two boards with vertical structure, are nearly disjoint from the flat boards in both directions; among the flat boards the loss is 5 to 20 points; a change of board size costs nothing extra. The recipe learns the board it trains on. A multi-board recipe (the board sampled per episode, as the deployment already is) is the proposed next change to the training distribution. A side probe of the Downtown stalemates ([entry](2026-11-14-downtown-horizon-60.md)) confirmed they are positional, not a 40-round-cap artefact: the same policies draw exactly as often with 60 rounds, and a Hunchback trained with the longer clock waits more.

## 9. One policy for several boards

Training one policy over the four 16×17 boards at once (each environment keeps one board; [entry](2026-11-14-multi-board-training.md)) recovers a little under half of the gap between the best single-board policy and the per-board specialists at the usual 3M steps (Trebuchet 68.5 and 68.7 against specialists' 73.6; Locust 70.6 and 71.7 against 80.5), and on a held-out fifth board it does no better than the best single-board transfer. With 6M steps (one seed) the Trebuchet reaches 70.9 and the Locust 79.8, level with its specialists, and the Locust scores 82.8 on the board it never saw, above that board's specialist. Part of that is the Locust recipe not being converged at 3M. Downtown is the exception throughout: it is the weakest cell of every multi-board policy, and the Hunchback's stops fighting there (8.4% with 85% draws).

The Downtown standoff was then traced to the game set-up rather than the units ([entry](2026-11-16-downtown-draw-cause.md)). Three of the opponent's 22 start hexes were sealed pockets no unit could leave or enter (13.5% forced draws; fixed in the deployment code). Princess walks into dead ends on this board and stops, so contact is optional for the agent. And the cover reward paid for standing in woods that nothing could see, more per drawn game than the draw penalty cost. With cover paid only under enemy line of sight, a retrained Trebuchet wins 74.0% with 1.1% draws, level with its open-board results. The Hunchback still draws 36%: from six start hexes Princess parks in a cul-de-sac, attacking her there is an even fight, and at the recipe's discount an even fight and a draw are both worth about zero.

The 6M result was then replicated and taken apart ([entry](2026-11-18-pool-vs-budget.md)). A second training seed lands within a point of the first on the open boards for both units. Two Locust specialists trained for 6M steps gain 7 and 11 points over their 3M versions, so the Locust's jump from 3M to 6M was the steps, not the pool; against those specialists the 6M pool policy is 1 to 4 points behind on their own boards while playing four boards with a quarter of the steps on each. Paying cover only under line of sight does not make the 3M pool learn Downtown (the Trebuchet's two seeds gain 1 and 9 points, the Hunchback nothing), although it lifts the Preta's Downtown specialist from 11–28% to 66.2% and leaves the UrbanMech's at 44% with 42% draws. One 6M Trebuchet pool seed, trained after the start-hex fix, plays Downtown at 69.2% with 1% draws under the old cover reward; whether that is the seed, the fixed deployment or the extra Downtown steps is open.

The UrbanMech's Downtown draws turned out to be the same standoff ([entry](2026-11-24-urbanmech-downtown-draws.md), replays only): three quarters of them are games in which the units never meet, nearly all from nine of the opponent's 22 start hexes, and neither unit uses the buildings it alone can enter. The replays also showed that the simulator had never spent autocannon ammunition. With the rule fixed, the Hunchback's Downtown numbers do not move (no game reaches an eleventh shot), but the UrbanMech's existing policies lose 7 to 25 points when replayed with a ten-round bin, so its scoreboard cells stand until retrained.

What going in is worth was then measured with scripts instead of training ([entry](2026-11-24-engage-value.md)). From the six start hexes where Princess parks, the Hunchback specialist draws 85% of its games; a unit that simply walks round to her wins 51 to 55% with almost no draws, and the specialist with one added rule (walk toward an enemy that has been out of sight and stationary for three rounds) scores 60.6% on Downtown against 43.4% on the same games. The fight is 55:45, and the trained policy fights it no better than the script. Under the training reward waiting is still the better-paid choice: at the short discount horizon no draw penalty changes that, and a per-round cost has to be about 0.2 before it does.

## Where this leaves the project

| Question | Answer so far |
|---|---|
| Is the recipe the limit? | Mostly no. One small default change (`vf_coef`); the reward shaping is doing necessary work. |
| Is the win rate at a dice ceiling? | No. Search finds 5 to 20 points depending on matchup. |
| Can the policy learn the search's choices from labels? | No, not from the existing observation. |
| What was missing? | The opponent's reply. Supplying it closes the gap. |
| Can that be had without an opponent-specific oracle? | Fully on the mirror, 23% on the asymmetric matchup so far. Open. |
| What does the recipe do in a fair fight, unit by unit? | 70 to 88% on open boards for every unit but the Preta; Downtown is a stalemate for the slow units. The headroom is draws, not losses. |
| Does a policy carry over to another board? | Partly: 22 points lost on average, Downtown and Desert nearly disjoint from the flat boards. Multi-board training is the proposed fix. |
| Can one policy play several boards? | Yes at a cost: about half the gap at a matched 3M budget; at 6M (two seeds) within 1 to 4 points of 6M specialists on the open boards. Downtown varies by seed. |
| Why do units stand off on Downtown? | Sealed start hexes (fixed), an opponent that parks in dead ends, and a cover reward that paid for hiding. Paying cover only when seen takes the Trebuchet to 74% with 1% draws; the Hunchback still declines an even fight. that a script shows is worth +17 wins on the cell. |

Next: multi-board training is parked as an opt-in (decided 2026-11-20: saturate specialist policies first, firing control included, before generalizing across boards). So the next work is the specialists' remaining margin — the Hunchback's and UrbanMech's Downtown draws — and firing control, the largest part of the decision space the agent does not yet control. The Downtown standoffs are a reward question (cover paid out of sight, an unpriced draw), not a firing-control one. First, though, the UrbanMech column is retrained under the corrected ammunition rule.
