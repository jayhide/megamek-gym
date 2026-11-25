# Observation order: the sim asks for the RL move after the opponent's, when the opponent moves first

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `9681c36` (before), megamek `98da86c89a`
Venue: workstation (JVM ports 41000+). No training.

Backlog row: "Observation order: build the RL observation after the opponent's move when it moves
first" ([2026-11-25-outcome-parity.md](2026-11-25-outcome-parity.md), section 3 (b)). User decision
2026-11-25: fix it.

## Hypothesis

`Game.step()` ended a round by rolling the next initiative and returning the observation; when the
opponents had lost that roll, the next `step()` moved them first and applied the RL action after.
In those rounds the agent chose from an observation and a legal-move list built before the
opponent's move. Java asks the RL bot on its own turn (`RLBotClient.calculateMoveTurn`), after the
opponent has moved. Moving the opponent's move in front of the observation makes the sim's
decision-time state Java's, makes the "enemy hex is final" branch of `reach.py` / `reply.py` /
`pred_reply.py` true, and changes nothing else about a round (same dice order, same reward per
step).

## Prediction and decision rule (written before the change)

1. **Java pin.** A dual-bot Java game replayed move for move through `Game.step()`: at every RL
   decision the sim's observation carries Java's enemy hex / facing / prone / hexes moved / MP
   used, Java's `rl_moves_first` and Java's legal-move set. Predicted: exact after the change; on
   `9681c36` the enemy hex differs in the rounds the RL unit moves second.
2. **Mirror symmetry** (`outcome_parity.py run --backends sim --arms dual`, 2,000 games per unit,
   Java records `runs/outcome_parity/reading-clean/`). Predicted: without any tool switch the
   records equal those of `9681c36 --sim-order java` seed for seed (the tool patch re-decided with
   the same policy state), so all six mirrors are within 2 standard errors of WIN = LOSS and the
   Locust's −4.1 is gone. **Confirmed** if every mirror has |z| ≤ 2 natively; the seed-for-seed
   equality is reported, and any game that differs is explained.
3. **Sizing** (not a decision): frozen Woodland mirror checkpoints, 400 greedy games, seed 1,
   `9681c36` against the fix. The policies were trained on the old timing; the scripted policy
   moved −5 to +1 points under the tool switch. Predicted: within ±5 points per checkpoint, sign
   not predicted; reach / predicted-reply checkpoints may lose more because half their "enemy hex
   is final" rounds change meaning.

## Result

(pending)
