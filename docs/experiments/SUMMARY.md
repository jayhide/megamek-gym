# The story so far

What the experiment log currently adds up to: the claims the project believes today, each with its key number and the entry that supports it. Read it before choosing the next experiment; the [index](README.md) lists every entry, [DIRECTIONS.md](DIRECTIONS.md) the open questions and [../STATE.md](../STATE.md) what is in flight.

Win rates are greedy (argmax) play against MegaMek's built-in Princess AI in the Python simulator, 2,000 seeded games per checkpoint (two evals of 1,000), 40-round cap; "W − L" is wins minus losses in points of those games, used wherever draws would flatter or hide a result. A number is a fact about the simulator version it was measured on; the current scoreboard is on sim `39f3d84`.

Maintenance rule: a new result edits the claim it changes, in place; nothing is appended. Budget: 300 lines, 30 KB.

## In brief

- A PPO agent with a CNN over the hex board controls one mech's movement (weapon fire is automatic, it cannot kick or punch) and beats Princess in every fair fight measured: over 30 mirror cells (same unit on both sides, six units × five board set-ups) it wins 75.3 %, loses 18.7 % and draws 6.0 %.
- Each policy is a specialist for one unit on one board. Moved to another board it loses 22 points on average; one generalist model is a later roadmap item, by decision.
- The early plateau was not a dice ceiling and not a training-recipe problem. A search over the agent's own moves won more, and what the search knew that the agent did not was where the opponent would go next.
- Giving the agent Princess's exact reply closes that gap but is opponent-specific, so it is a ceiling measurement only. The opponent-agnostic version that works is a block of rules-derived planes written where the enemy's position is already known ("known reply"); it is the candidate for the next default.
- What is not won is now mostly lost, not drawn: 60 % of losses are dice from a sound position, 34 % involve Princess's kicks and punches, which the agent cannot answer.
- The remaining draws sit on one board (Desert Mountain 2), where Princess parks out of sight and the agent waits. A per-round cost charged only out of contact removes the waiting for three units; one control unit still pays for it.
- Firing control has measurable headroom on one unit only (the Jenner's heat rule). Melee has more, and is next on the roadmap as a learned decision after movement.
- The simulator is validated against Java MegaMek state by state and game by game. That work found errors large enough to overturn conclusions (the Preta fired half its guns for two months), so results from before late November are quoted here only where they were re-measured or still hold in direction.

## Training recipe and PPO

- The recipe: PPO with action masking, a 31-channel board encoding plus the reach channels (below), dense reward shaping, `gamma` 0.9, `vf_coef` 0.25, 3M steps, one training run per unit × board. It has been stable since November; the gains since came from observations and simulator fixes, not optimizer settings, with one candidate below.
- The dense shaping terms are load-bearing. Reweighting toward win / loss hurts monotonically (mirror 64.9 → 49.8, vs Hunchback 30.1 → 4.8: the agent stalls for draws) and potential-based shaping collapses the same way ([reward shaping](2026-09-02-reward-shaping.md)).
- A lower value-loss weight is a small verified gain (about +2 vs the Hunchback): at 1.0 the value gradient alone trips the gradient clip ([vf_coef](2026-09-02-vf-coef.md)). The same crowding-out reappears whenever an auxiliary loss is weighted heavily.
- The critic's low explained variance is dice and opponent noise, not the value head: every head design lands within 2 R² points ([critic probe](2026-09-01-critic-head-probe.md)).
- A longer discount horizon does not help: greedy wins are flat from 0.9 to 0.99 and the critic fits worse ([gamma sweep](2026-09-04-gamma-sweep.md)). Compare arms on greedy evals; sampled win rates track entropy.
- Taking the exploration noise out helps the greedy policy where entropy is left: a linear anneal (`ent_coef` 0.05 → 0.005) gained +3.1 win on three Jenner / Trebuchet cells (old Princess), +5.3 on the Locust and about 0 on Preta / Hunchback Woodland (new Princess); never harmful, size follows the control's final entropy. Adoption is the user's call ([anneal](2026-12-15-ent-coef-anneal.md), [new Princess](2026-12-16-ent-anneal-new-princess.md)).
- 3M steps is enough for most cells. 6M is worth about +2 points on six cells with few draws and +4 to +17 on the four Desert cells that end 3M with 20 to 33 % draws (Locust Desert 52.3 / 69.6 to 77.6); every such cell now has a 6M run, and no other cell's draws exceed 14 %. A 6M scoreboard costs 2.1× the compute; undecided ([budget](2026-12-04-budget-6m.md), [screen](2026-12-14-budget-screen.md)).
- A policy is fitted to the rules it trained on. Frozen checkpoints lost 13 to 55 points when the simulator was corrected and retrained ones score 18 to 46 above them, so cross-version comparisons of frozen policies measure staleness ([frozen drop](2026-11-25-frozen-drop-attribution.md), [retrain](2026-11-25-scoreboard-retrain.md)).
- Evals must be seeded and large. An apparent +8 from behaviour cloning was unseeded-eval noise; the 2,000-game seeded protocol dates from that retraction ([cloning](2026-09-05-behavior-clone-oracle.md)).

## Is the plateau a ceiling?

- No. A 1-ply search oracle (clone the game, try candidate moves, score each with sampled-dice rollouts) driving the trained policy won 87 % against 67 % on the desert mirror and +20 vs the Hunchback; its true live ceiling was later put nearer 79 % ([search oracle](2026-09-03-search-oracle.md)).
- The regret is diffuse: a small loss on many choices among similar-looking hexes, none from facing, no situation to fix by hand.
- The policy cannot learn the oracle's choices from labels: no clone beat its source (70.5 to 74.1 against 72.5), with clean labels and three labelling rules ([cloning](2026-09-05-behavior-clone-oracle.md)). The gap was missing input, not optimization.
- Once the opponent's reply is in the observation the search adds nothing (agent-driven 94, oracle-driven 91 on the desert mirror), so that input accounts for the search's advantage ([reply on Woodland](2026-11-09-reply-woodland.md)).

## What the agent needs to see

Four observation blocks recur. The *oracle reply* (`princess_reply_channels`) draws, per candidate destination, where Princess will stand after her reply and the resulting range, line of sight and expected damage each way; she is deterministic in the simulator, so it is exact.

The *reach channels* show where the enemy can legally move, a rules fact. *Predicted reply* computes the oracle's planes at the hex a learned predictor names. *Known reply* writes the same planes only when the enemy's hex is already fixed (it moved first, or cannot move) and nothing otherwise.

- Design rule: the agent may only see what would exist against any opponent. The oracle reply encodes one opponent's decision procedure, so it is off by default and serves as a ceiling ([reply on Woodland](2026-11-09-reply-woodland.md), [decisions](../DECISIONS.md)).
- The oracle reply is worth a lot where the opponent's choice matters: Preta vs Hunchback 82.2 → 91.2, Jenner Desert 62.3 → 74.2, Preta Desert 64.0 → 79.9, Hunchback Desert 56.7 → 77.3; and nothing where it does not (Hunchback Woodland +0.7) ([pred arm](2026-12-01-pred-reply-arm.md), [gap probe](2026-12-02-oracle-gap-probe.md), [round two](2026-12-06-oracle-gap-round-two.md)).
- The reach channels are free and in the default recipe. They recovered all of the oracle's gain on the Woodland Trebuchet mirror (81.2 against 81.2, from 78.8) but only 23 % on Preta vs Hunchback: there the value is in which move the opponent picks, not which it has ([reach](2026-11-10-enemy-reach-channels.md); measured before the Preta heat fix).
- Predicted reply recovers most of the oracle's gain wherever there is one: 74 % on Preta vs Hunchback (88.8), gains in five of nine mirror cells measured, mean +6.6, never below reach. It costs 2 to 3.6 times a reach run plus a predictor per pairing ([pred arm](2026-12-01-pred-reply-arm.md), [round two](2026-12-06-oracle-gap-round-two.md)).
- The predictor is not what carries that gain. Frozen predicted-reply policies keep 86 to 89 % of it with a predictor that says nothing, and lose 18 to 19 points only when the half of the block where the enemy has already moved is flattened ([pred share](2026-12-07-pred-share.md), [pred ablate](2026-12-07-pred-ablate.md)).
- Known reply, trained, reproduces the predicted-reply gain with no predictor: 78.4 / 70.7 on Preta / Hunchback Desert against reach 67.8 / 58.7 and predicted reply 76.2 / 69.3 on the same deploy, every seed apart from reach, at 1.1 to 1.6 times a reach run. Filling the unknown half with "the enemy stays" adds nothing ([known reply](2026-12-08-known-reply.md)).
- Known reply holds beyond the two Desert cells: +7.2 Jenner Desert, +5.3 Preta vs Hunchback Woodland, flat on Hunchback Woodland / Grasslands and UrbanMech Desert; never below reach in seven cells, mean +5.6, 1.3x a reach run ([breadth](2026-12-09-known-reply-breadth.md)). Damage planes come from Princess's fire control: opponent-agnostic only until firing is the agent's.
- Against the new Princess known reply is never below reach on four more cells but none gains: mean +2.5 (+1.1 to +4.0), Hunchback Desert +1.1 (was +12.0; losses became draws, stand-offs 3.9 to 7.8 %), at 1.2 to 1.45x a reach run ([new Princess](2026-12-16-known-reply-new-princess.md)).
- How much a frozen policy depends on an input does not measure what the input adds in training: the same ablation costs 9 to 18 points in cells where the block gained 2 to 3, and a frozen bound of 71.5 / 65.4 was beaten by the trained arm ([pred ablate](2026-12-07-pred-ablate.md), [oracle ablate](2026-12-09-oracle-ablate.md)).
- Prediction as a training signal alone does nothing: an auxiliary head learns Princess's hex 70 % of the time and the policy does not improve. The policy needs the consequence of the reply at each candidate hex as an input ([aux head](2026-11-10-aux-enemy-head.md)).
- The observation's line of sight is a standing-height table and differs from what the firing phase computes on 0.6 to 2.7 % of decisions, all with a prone unit. A rule-height switch (`obs_los_rule`) rides the next full retrain ([LOS gap](2026-12-06-obs-los-gap-and-cap80-column.md)).

## The scoreboard

[BASELINES.md](BASELINES.md) holds the tables: default recipe, mirror matches, two seeds per cell on the open boards and BattleForce 2.

- Open boards (Woodland, Desert Mountain 2, Grasslands in two deployments) average 73.9 %: Woodland 79.6, Grasslands 76.3 / 77.3, Desert 62.3. BattleForce 2 averages 80.9. By unit the open-board means run from 67.6 (Jenner) to 82.0 (Trebuchet); no cell is under 50 % ([retrain](2026-12-02-open-board-retrain-1202.md), [BF2](2026-11-30-bf2-retrain.md)).
- The asymmetric pairing Preta vs Hunchback wins 82.2 %; from the other seat (Hunchback vs Princess's Preta) the agent wins 96.9 % in six-round games. The agent beats her from either side; the difference is how she plays each unit.
- Seed spread is small (cells hold within 4 points between retrains) except Locust Desert, which has no single 3M value; the 6M runs resolve it (above).
- Downtown, the building board, has no cell on the current simulator. Its latest numbers are from a version without the skid, building and long-range-pathing rules that decide a large share of Java's games there; treat them as records, and its retrain timing as open ([skid cells](2026-11-28-skid-cells.md), [buildings B4](2026-12-01-buildings-b4.md)).
- The 40-round cap rarely decides a cell: played to 80 rounds the 24 open-board cells gain 1.2 points on average, and 54 % of all cap draws are Desert standoffs that no cap resolves. The exception is Preta vs Hunchback, 83.9 → 88.3 at cap 80 ([cap 80](2026-12-04-scoreboard-cap80.md), [arm loss and cap](2026-12-03-preta-arm-loss-and-cap.md)).
- Policies learn their board. Evaluated on the other four boards a checkpoint drops from 69.6 to 47.3 on average; Downtown and Desert are nearly disjoint from the flat boards, and board size costs nothing extra ([transfer](2026-11-14-cross-board-transfer.md); November simulator).
- One policy over four boards (`board_pool`) recovers under half of the specialist gap at 3M steps and comes within 1 to 4 points of 6M specialists at 6M, replicated on two seeds; Downtown is the cell it does not learn. Kept opt-in by decision until the generalization goal ([multi-board](2026-11-14-multi-board-training.md), [pool vs budget](2026-11-18-pool-vs-budget.md)).
- Learned styles can rest on simulator error. The Jenner's BattleForce 2 cell fell from 90.6 to 72.4 when water cover and Princess's herding were corrected: its policy parked in shallow water against a Princess that closed nearer than Java's ([stationary Jenner](2026-11-28-stationary-jenner.md), [BF2](2026-11-30-bf2-retrain.md)).

## Draws and standoffs

A *standoff* is a game that reaches the round cap with the units out of each other's sight; a *parked draw* is one in which Princess has stopped on a hex out of sight and stays. The measure is the standoff share s (cap draws with line of sight in at most 20 % of the last ten rounds); a cell is "solved" at s ≤ 5 % with W − L not more than 2.5 worse.

- Off Desert Mountain 2 draws are 2.9 % of games. On it the slow units draw about a third (UrbanMech 33 %, Hunchback 28 %), and 75 / 57 / 48 % of the UrbanMech / Hunchback / Preta draws are parked draws ([review](2026-12-04-scoreboard-review.md), [parked draws](2026-12-06-parked-draws-and-sw-corner.md)).
- Princess parks by choice, and Java's does too (32 of 32 games; the simulator picks Java's move on 1,246 of 1,246 decisions). Her long-range planner draws the route round the ridge, but her score reads only where a move ends, and every first step ends farther away ([parking](2026-12-04-desert-princess-parking.md)).
- The agent's waiting is the optimum of a reward that pays zero for it, not an exploration failure: value and return are both about zero there and leaving is sampled thousands of times per run. Going in from the standoff state loses more than it wins (W − L −9.9 UrbanMech, −12.8 Hunchback) ([scope](2026-12-06-desert-standoff-scope.md), [engage value](2026-12-04-desert-engage-value.md)).
- By user decision the standoff is nonetheless a failure to be fixed, and the scoreboard reports W − L and the parked share without accepting it ([decisions](../DECISIONS.md)).
- A flat per-round cost (`time_cost` 0.2) solves the UrbanMech and Hunchback (s 29.7 → 2.1, 27.0 → 1.3, the draws becoming an even fight), does nothing for the Preta, and taxes units that never stall: Jenner −9.1, Trebuchet −5.7 W − L. Not a recipe value ([scope](2026-12-06-desert-standoff-scope.md)).
- A cost charged only on rounds that end without line of sight (`no_contact_cost`) solves the UrbanMech and Hunchback as well (0.1: s → 1.2 / 2.5, W − L +0.4 / +3.0), solves the Preta at 0.2 (19.6 → 0.2, +5.4) and turns the Jenner's tax into a gain of 7 to 9.
- The Trebuchet pays what `time_cost` cost it (−3.6): −3.5 W − L at 0.1 (CI −5.7 to −1.3), −5.7 at 0.2 ([no-contact cost](2026-12-09-no-contact-cost.md), [spread](2026-12-14-treb-desert-nc-spread.md)). It approaches faster, but that is not the lever: the control's approach in the frozen `nc01` recovers none of the tax ([swap](2026-12-14-treb-approach-swap.md)).
- The candidate refinement is a grace period (charge only after a few rounds out of sight): three rounds would spare the controls' short disengagements and keep 78 to 80 % of the charge on the stalling units; not predicted to lift the Trebuchet's tax. It needs an observation feature and is with the user ([pre-reading](2026-12-08-no-contact-prereading.md), [design note](../no-contact-cost-design.md)).
- The three stands differ. The UrbanMech and Hunchback stands are the north-west pocket starts (s 87 to 100 % there). The Preta's is a retreat after losing its main gun (96 to 100 % of its standoffs), which a cost prices into a fight it is under-armed for ([UrbanMech stand](2026-12-07-urbie-standoff-pred.md), [Preta stand](2026-12-08-preta-desert-stand.md)).
- The reply blocks also remove the stand without any cost, for the Preta and Hunchback: predicted reply takes s from 19.6 to 4.4 and 26.9 to 5.2 with the draws going to wins. The UrbanMech does not follow, although standing in the open is worth as much to it (W − L +18.8) ([standoff vs reply](2026-12-07-desert-standoff-pred.md), [open position](2026-12-07-urbie-open-position.md)).
- Downtown's standoffs had the same cause plus set-up errors, since fixed: sealed start pockets, a cover reward paid out of sight (now paid only under enemy line of sight), and start hexes from which Java's Princess parks (now cut from her zone) ([draw cause](2026-11-16-downtown-draw-cause.md), [P6 starts](2026-12-16-recollect-p6-passive-starts.md)).
- On Downtown, unlike Desert, going in pays: scripted walking round wins 51 to 55 % where the specialist drew 85 %, and a time cost taught the go-round on the simulator of the day. Not re-established on the current one ([engage value](2026-11-24-engage-value.md), [time cost](2026-11-24-hbk-time-cost.md)).

## Where losses come from

- Of 11,241 losses across the 30 mirror cells, 60 % are dice from a sound position, 34 % involve Princess's melee and 5 % an unfavourable position chosen by the agent. Deaths are sudden (48 to 80 % of hit points left) and half end in an ammunition explosion, 80 to 83 % for the Locust ([loss anatomy](2026-12-04-loss-anatomy.md)).
- Melee losses concentrate on the light and short-ranged units on flat boards: her kicks and punches are in 58 to 98 % of the light units' Woodland and Grasslands losses. Hunchback, Trebuchet, Preta and every Desert cell are mostly dice ([review](2026-12-04-scoreboard-review.md)).
- The dice losses show no positioning component that was looked for: the agent presents its ammunition bin exactly as Princess does (within 0.008) and no more in losses than in wins ([exposure](2026-12-04-exposure-readings.md)).
- The Preta's losses and draws against the Hunchback start with one event: its right arm, carrying the main gun, taken by a single AC/20 hit (77 to 83 % of arm losses, as often as the dice predict). Half of those games end at the cap. Better-informed policies are shot at as often but are harder to hit ([arm loss](2026-12-03-preta-arm-loss-and-cap.md), [cap draws](2026-12-03-preta-hb-cap-draws.md)).
- More training does not teach protecting the main gun: one 6M Preta cell turns its left side to the enemy, the Hunchback and UrbanMech at 6M lose the gun more often ([arm protection](2026-12-08-arm-protection-6m.md)).

## Firing and melee headroom

- Weapon fire is chosen by a port of Princess's fire control on both sides, equal to Java's plan in 2,675 of 2,676 phases ([fire plan](2026-11-25-fire-plan-parity.md)).
- Under frozen movement policies, a different firing rule wins more on one unit: a cooler heat rule gives the Jenner +3.7 ± 1.2. The Preta, Locust and UrbanMech never face a heat choice; holding the Locust's machine guns for good shots costs 8.5 (many changed plans is not headroom). A per-decision search beats no fixed rule ([headroom](2026-11-25-firing-headroom.md), [heat](2026-11-28-heat-tolerance-all-units.md), [ammo](2026-12-14-locust-hold-ammo.md)).
- Princess's melee costs the agent 6 to 21 points of W − L on the flat boards and BattleForce 2 and almost nothing on Desert. Letting the agent kick and punch by her own rule recovers 30 to 78 % of that (+4.8 to +13.2) in the cells where melee losses dominate ([baseline arms](2026-12-04-melee-baseline-arms.md), [scope](2026-12-01-fire-and-melee-scope.md)).
- Choosing among physical attacks per state is not where the value is: a rollout search over the options is −1.1 ± 0.5 against the rule, which is itself +3.5 ± 0.8 over never attacking. The case for a learned melee step rests on training movement together with it ([melee ceiling](2026-12-02-learned-melee-ceiling.md)).
- The agent often has no attack when she does: on Jenner Desert it has no option in 83 % of her kicks (wrong arc after moving first, prone, elevation), which is a movement matter ([follow-ups](2026-12-04-melee-followups.md)).
- The UrbanMech's in-sight draws with nothing in reach are few (1.6 % of open-board games) and Princess is not keeping the distance: the agent backs off when both are disarmed, or both hold outside Small Laser range. Closing for a kick ends 60 % of them, +0.3 to +0.6 W − L per cell over her rule ([disarmed standoff](2026-12-15-urbie-disarmed-standoff.md)).
- By decision, melee is a learned decision step after movement, the rule is a comparison arm only, and melee comes before firing control ([design](../melee-step-design.md), [decisions](../DECISIONS.md)).

## Simulator fidelity and validation

Feature-by-feature status is in [../sim-status.md](../sim-status.md); this is what the validation work taught.

- The Python simulator is the training backend and Java MegaMek the oracle. The first whole-game comparison under one scripted policy found no cell in agreement (up to 32 win points apart) ([outcome parity](2026-11-25-outcome-parity.md)).
- Rule errors moved conclusions. The Preta had half its heat capacity and fired one of two PPCs (vs Hunchback 42 → 73 % once fixed, nothing retrained); autocannon ammunition was never spent; fire was resolved agent-first; the observation was built before the opponent's move ([heat sinks](2026-11-24-preta-double-heat-sinks.md), [ammo](2026-11-24-empty-bin-crossval.md), [simultaneous fire](2026-11-25-simultaneous-fire.md), [order](2026-11-25-observation-order.md)).
- Ported and pinned on Java's own dice since then: damage resolution and critical hits, get-up rolls, pilot damage, play after leg loss, pavement skids, hull breach in water, water cover, and units inside, on and under buildings ([get-up](2026-11-25-get-up-roll.md), [pilot](2026-11-26-pilot-damage.md), [skid](2026-11-28-skid-rule.md), [breach](2026-11-29-hull-breach.md), [water cover](2026-11-28-water-cover.md), [buildings](2026-12-01-buildings-b4.md)).
- On a board with buildings the RL unit's legal list is Java's own step search for every start, played along its step elevations ([step search](2026-12-16-t741-step-search.md)).
- Princess is ported decision by decision: her own candidate paths, tie-break, kick and punch terms, herding, unmoved-enemy estimate, long-range pathing, water hazard, line of sight, sprints. Her picks are exact on boards without water or buildings ([paths](2026-11-26-princess-candidate-paths.md), [herding](2026-11-26-princess-herding.md), [long range](2026-11-28-princess-move-to-contact.md), [unmoved](2026-11-28-princess-unmoved-estimate.md)).
- Princess fights to the death on both backends: upstream's forced withdrawal (she leaves once crippled, a win for the agent) is off by decision ([decisions](../DECISIONS.md)).
- Three standing gates protect this. A game-log hash (360 seeded games must replay bit-identical for any speed-up), a whole-game parity gate (25,000 games against stored Java outcomes, every accepted gap named with its cause) and a corpus of Java states compared in both directions ([pathfinding](2026-11-26-fast-pathfinding.md), [corpus](2026-11-29-java-state-corpus.md), [audit](2026-11-28-validation-gap-audit.md)).
- Java reference cells need many games: two 150-game collections of one cell disagreed by 10 to 17 points from sampling alone, so references pool 1,300 ([reference cells](2026-11-25-java-reference-cells.md)).
- The Java harness had its own defects: Princess carried state across games in a reused JVM, switching her kicks off for runs of games ([reused JVM](2026-11-25-princess-reused-jvm.md)); and its RL client woke knocked-out pilots (auto-wake, now off by default), which alone made the two groups the gate flagged against the merged Java (LOSS -8 points each, closed to -1.8 / +3.5) ([auto-wake](2026-12-17-auto-wake-off-parity.md)).

## Tried and rejected

Do not re-propose without new evidence. Numbers are from the simulator of the day.

| Idea | Why rejected | Entry |
|---|---|---|
| Running observation normalization | No net effect over four matched pairs; removed for train / eval consistency | [entry](2026-08-31-remove-obs-normalization.md) |
| Per-board elevation scaling | 63.4, worse than off; the +17.6 that motivated it was one seed's bifurcation | [entry](2026-09-01-desert-elevation-followup.md) |
| Different critic head (strided conv, attention, gather) | All within 2 R² points; the plateau is transition noise | [entry](2026-09-01-critic-head-probe.md) |
| Heavier win / loss weight | Monotone harm; the agent stalls for draws | [entry](2026-09-02-reward-shaping.md) |
| Potential-based shaping | Ties on the mirror, collapses vs Hunchback (30.1 → 11.9) | [entry](2026-09-02-reward-shaping.md) |
| `gamma` 0.95 / 0.99 | Flat to slightly worse; critic cannot fit the horizon | [entry](2026-09-04-gamma-sweep.md) |
| Behaviour-cloning the search oracle | No clone beats its source at 2,000 seeded games; tooling removed | [entry](2026-09-05-behavior-clone-oracle.md) |
| Shaping anneal, shorter cap, `draw_penalty` 1.0 against draws | Policy unchanged or worse (Preta vs Hunchback, before its heat fix) | [entry](2026-10-20-preta-objective.md) |
| Oracle reply as the default | Opponent-specific; violates the design rule | [entry](2026-11-09-reply-woodland.md) |
| Randomized-Princess robustness probe | Inconclusive: the perturbation moves her about one hex | [entry](2026-11-10-reply-robustness.md) |
| Auxiliary enemy-position head | Learns the reply (0.70 top-1), policy unchanged (42.2 vs 42.7); heavy weight hurts | [entry](2026-11-10-aux-enemy-head.md) |
| Predicted reply with uncertainty (expectation, confidence plane) | 50.4 / 49.4 vs 50.0 for the argmax planes | [entry](2026-11-11-pred-reply-distribution.md) |
| Enemy facing head for the predicted block | Inconclusive, hex-leaning: facing guess costs at most 2.1, the hex at least 3.0 | [entry](2026-11-20-oracle-ghost-facing.md) |
| More accurate reply predictor | 1.1 win points per 10 accuracy points; fine-tuned to 0.81 it scores 49.4 vs 50.0 | [entry](2026-11-20-predictor-accuracy.md) |
| Per-pairing predictor as such | Worth +1.7 points to its policy; superseded by known reply | [entry](2026-12-07-pred-share.md) |
| Known reply filled with "enemy stays" plus a flag plane | Equal to the empty fill (74.3 / 69.9 vs 78.4 / 70.7); empty preferred | [entry](2026-12-08-known-reply.md) |
| Privileged critic (value head sees the oracle) | Offline: no better return prediction (R² −0.006); not trained | [entry](2026-11-24-privileged-critic-probe.md) |
| 60-round cap on Downtown | Same policies draw exactly as often; trained at 60 the Hunchback waits more | [entry](2026-11-14-downtown-horizon-60.md) |
| Board pool at 3M as a recipe | Inconclusive: 42 to 49 % of the specialist gap; a budget effect at 6M | [entry](2026-11-14-multi-board-training.md) |
| `time_cost` as a recipe value | Solves two Desert stands, taxes non-stalling units 5 to 9 W − L | [entry](2026-12-06-desert-standoff-scope.md) |
| `draw_penalty` 1.0 with `gamma` 0.99 on Desert | Partial on two cells, no effect on the third | [entry](2026-12-06-desert-standoff-scope.md) |
| Scripted engaging of the parked Princess on Desert | Adds wins and more losses: W − L −9.9 / −12.8 | [entry](2026-12-04-desert-engage-value.md) |
| Scripted early opening from the UrbanMech pocket | Inconclusive: control failed, the policy walks back when handed the game | [entry](2026-12-07-pocket-opening-handback.md) |
| Forbidding disengagement after contact | Jenner: not the lever (−6.5 net of the push); Trebuchet inconclusive | [entry](2026-12-08-disengage-value.md) |
| Rollout search over melee options | −1.1 ± 0.5 against Princess's rule; no cell above threshold | [entry](2026-12-02-learned-melee-ceiling.md) |
| A firing rule for every unit (cooler, hotter, heat-neutral) | Only the Jenner gains (+3.7); heat-neutral −14.5 | [entry](2026-11-28-heat-tolerance-all-units.md) |
| Locust machine guns held for TN ≤ 7 (`hold_ammo`) | −8.5 ± 0.9 win points, negative on all 10 checkpoints | [entry](2026-12-14-locust-hold-ammo.md) |
| Losses as bin exposure; Locust Desert as two attractors | Exposure equals Princess's; one draw plateau left at different times | [entry](2026-12-04-exposure-readings.md) |
| More budget to learn gun protection | The 6M Preta's side presentation is one cell's accident | [entry](2026-12-08-arm-protection-6m.md) |
| Entropy anneal held at 0.05 for the first half (`ent_anneal_start` 0.5) | +0.5 win pooled; the full linear anneal gains +3.1 | [entry](2026-12-15-ent-coef-anneal.md) |

## Where this leaves the project

Roadmap order, by user decision: melee as a learned step, then firing control, sprinting, self-play, one against several, an agent-controlled lance, one generalist model, fog of war. Specialists and Princess-only training continue until self-play.

Main open questions:

- Does known reply (+2.5 mean on the new Princess at 1.3 times a reach run) become the default recipe's reply block? The user's decision.
- Can a stall price (no-contact cost with a grace period) end the Desert standoffs without taxing the Trebuchet?
- What does a learned melee step add once movement trains with it, given that per-state choice adds nothing?
- Is firing control still the right second step, with headroom shown on one unit only?
- Is the win rate specific to Princess? Movement headroom on the mirrors and opponent dependence are unmeasured.
- A 6M budget, and when to retrain Downtown and the whole scoreboard with the held reward and line-of-sight changes.

Open directions are in [DIRECTIONS.md](DIRECTIONS.md), decisions waiting on the user in [../STATE.md](../STATE.md), engineering work in [../TODO.md](../TODO.md).
