# Outcome parity: whole games, sim against Java, same scripted policy

> **Bottom line** — *Outcome parity: whole games, sim against Java, same scripted policy* · kind `validation` · verdict `measured`
> **Q:** Played end to end with the same units, board, start and scripted policy, do the sim and Java give the same outcomes, and which rule explains each gap?
> **A:** No cell agreed: sim vs Princess was +2 to -32 win points off Java. Found sequential fire and a stale observation in the sim; with all gaps accounted for, both-scripted games match within 3.5 points.

Date: 2026-11-25 · Status: concluded 2026-11-25 — **no cell agrees. Three known gaps sized per unit, two unknown sim errors found and sized (weapon fire resolved in sequence: up to 9 win points to the RL side; the observation is built before the opponent moves), one Java-harness fault found (Princess stops kicking in a reused JVM). With all of them accounted for the rules engine agrees on outcomes in the both-sides-scripted arm; against Princess a residual of 11–15 win points is left for the Hunchback, Jenner and Locust**
Git: megamek-gym `b4edc12` (entry) → tool commits through `410fe1a`; measured on sim `367da2a` from worktrees at `56d3c70` / `1dde43e` / `fb43069` and branch `outcome-parity-measure` (`f4dffb4` = `fb43069` + the tool commit `410fe1a`); megamek `adf8f69edb`, built from a clean worktree

## Hypothesis

Every sim-vs-Java check in the repo compares one mechanism in one arranged situation (a patrol
trace, an injected state, a pristine template). In the last day targeted comparisons of that kind
found more than a dozen rule errors the suite had passed over, several of them deciding games
([empty bin](2026-11-24-empty-bin-crossval.md), [Preta heat sinks](2026-11-24-preta-double-heat-sinks.md),
[templates](2026-11-25-unit-template-crossval.md), [get-up roll](2026-11-25-get-up-roll.md)). Each was
found by someone looking at that mechanism. Nothing measures what the project depends on: that a
win rate measured in the sim is the win rate the same play would have in MegaMek.

A game-distribution comparison did exist: `tests/sim_validation/test_statistical.py`, removed in
`c7f1223` (2026-04-04) with the other stochastic tests. It played 10 + 10 random-move Trebuchet
games and compared mean rounds, outcome shares and damage inside 30–40 % tolerance windows. Random
movement seldom brings the units to grips, ten games resolve nothing smaller than a 40-point gap,
and it compared totals with no breakdown of how games end; it could not have seen any of the errors
above, and it has not run since April.

**The instrument** (`tools/validation/outcome_parity.py`): play whole games on both backends with the
same units, board, deployment and the same scripted movement policy, and compare the distributions
of outcome, ending class, length and a panel of per-game quantities (damage each way, falls, heat,
shutdowns, ammo spent, crits, legs lost, firing range).

- *Policy* (identical code on both sides, decided from hex / facing / mode / MP only so that it
  does not depend on how a backend orders or duplicates paths): hold a range of 1, 4 or 7 hexes from
  the enemy (drawn per game), facing it; 20 % of moves go to a uniformly random reachable hex; on
  foot before jumping, fewest MP; a prone unit always tries to stand. Three range bands and the
  random moves spread the games over brawling, medium range, LRM range, water, hills, running and
  jumping.
- *Why not a trained checkpoint*: the Java Gymnasium env ends an episode itself when the RL unit is
  prone with a leg gone (`env.py` early termination), builds none of the reach / predicted-reply
  channels the current policies read, and delivers its observation at a different moment of the
  round (below). A scripted policy over the raw observation is the same function on both sides; a
  checkpoint is not. (A checkpoint arm is a follow-up, not part of this reading.)
- *Arms*: `princess` — the training configuration, scripted RL side against Princess (sim port /
  Java bot); `dual` — both sides scripted (Java `opponentType=rl`; in the sim the opponent's mover
  is replaced and its kicks switched off, by the tool, on the `Game` instance). The dual arm has no
  Princess movement, no forced withdrawal, no honor rule and no melee on either backend: what is
  left is the rules engine and the shared fire control. Both arms fire with Princess's fire control
  (`firingStrategy=princess` / `select_weapons_under_heat`).
- *Cells*: the six sim units in mirrors, Woodland, fixed deployment (8,1) / (8,16), 40-round cap:
  12 cells. Java 400 games per cell, sim 2,000 per cell and variant.
- *Sim variants* (tool-level patches, nothing under `megamek_gym/sim/` changes):
  `order-sim_leg-on` is the sim as it trains. `order-java` lets the policy decide after the
  opponent's move in rounds where the opponent moves first, as it does against Java (found while
  building the tool: the sim hands out its observation before the opponent moves, whoever won
  initiative; Java asks for the move on the RL unit's turn). `leg-off` removes the sim's "prone with
  a destroyed leg ends the game" rule.

**Power.** With 400 Java and 2,000 sim games the standard error of a share near 50 % is 2.7 points,
so a single cell sees an outcome gap of about 7 points at the 99 % level, and an ending class with a
5 % base rate one of about 3 points. A shift common to the six units is visible at about 3 points
(2,400 Java games per arm). Gaps of a few points in one cell need about 2,000 Java games there;
that is the grid's remaining cost if the first reading asks for it.

**Rule for "agrees"** (fixed before any game of the reading is played): a cell agrees when none of
the following is flagged between the sim as it trains and Java —

1. a WIN, LOSS or DRAW share differing by at least 3 points with |z| ≥ 2.58;
2. an ending class (outcome × how the loser left the game, or the round cap) differing by at least
   3 points of games with |z| ≥ 2.58;
3. any of the 27 per-game scalars with |z| ≥ 3.29 (Welch). (25 as read: see deviation 4 in Runs.)

**Calibration: what it must see.** If the instrument does not flag these it is not sensitive enough:

- forced withdrawal: `retreat` endings in Java's `princess` arm, none in the sim, none in `dual`;
- the leg-loss game end: `leg_prone` / `both_legs` endings in the sim, none in Java, both arms;
- pilot damage: `pilot` endings and pilot hits in Java only;
- the Jenner's fire control (sim over-fires): heat rows flagged for the Jenner in both arms.

**Predictions.** Every `princess` cell disagrees (withdrawal, leg rule). Every `dual` cell
disagrees as the sim trains (leg rule, observation order) and the two switches remove most of it
for the Trebuchet, Hunchback, Preta and UrbanMech; the Jenner and Locust stay flagged on heat (fire
control) and on falls (piloting targets of damaged units). The open question, and the reading's
main output, is what is left flagged in `dual` with both switches on that none of the known gaps
explains.

**Attribution.** Per cell the gap is split by ending class in games per hundred. Classes that exist
on one side only size their rule directly (retreat; leg endings; pilot). Java outcomes are also
relabelled under the sim's leg rule (the first snapshot with a leg gone decides the game), and the
`princess` arm is re-read on the Java games that did not end in a retreat. The residual is reported
per unit: flags that remain in `dual` under `order-java_leg-off` (rules and fire control), and what
`princess` adds beyond `dual` (Princess's movement, melee, withdrawal).

## Setup

- Tool: `tools/validation/outcome_parity.py` (`run` collects, `report` compares; Java records are
  kept per seed and reused, so a sim-only rerun after a rule change takes minutes for the grid).
- Tests: `tests/test_outcome_parity.py` (18 unit, 2 integration).
- Venue: workstation, 14 JVMs on ports 25000+.
- Sim switches are monkeypatches made by the tool on the `Game` instance (and, for
  `--sim-fire simultaneous`, a wrapper around `game_combat.resolve_firing` that only acts on
  flagged units); nothing under `megamek_gym/sim/` or in Java game behaviour changed.

## Runs

All under `runs/outcome_parity/` (gitignored; commands in `meta.json` of each directory).

| directory | what | used for |
|---|---|---|
| `first-reading/*__sim__*.jsonl` | sim `367da2a`, 2,000 games per cell and variant (as trained; `leg-off`; `order-java`; both; both + `fire-simul`; as trained + `fire-simul`) | every sim number below |
| `reading-clean/` | Java `adf8f69edb` compiled in a clean worktree, 400 games per cell, JVMs reused through the persistent reset | the `dual` arm; its `princess` cells only as the measurement of the reused-JVM fault |
| `reading-cold/` | same build, 300 games per cell, **a new JVM per game** (`--java-fresh-jvm`) | the `princess` arm |
| `first-reading/*__java.jsonl` | Java from the main checkout's compiled classes, reused JVMs | **set aside**: another agent recompiled those classes from uncommitted sources at 03:41, mid-collection |
| `sim-c22e637/` | sim at master `c22e637` (after the fire-control port `054ebdd`), as trained and all switches | "The same Java records against the new sim" |
| `2026-11-25/` | first launch, killed after one cell (records had no per-round trace) | nothing |

Deviations from the plan written above, all forced by what the instrument found on the way:

1. A third sim switch, `--sim-fire simultaneous`, was added after the `dual` arm showed the RL side
   winning a mirror played by identical policies.
2. The `princess` arm was re-collected with a new JVM per game, 300 games per cell instead of 400,
   after the per-lane record showed Princess's physical attacks switching off for runs of
   consecutive games inside a reused JVM.
3. Four ending classes were corrected while reading raw final states (before the reading, not
   after it): an ammo explosion is `REMOVE_EJECTED` when the center torso survives and the unit had
   one round, `REMOVE_DEVASTATED` when the explosion takes the center torso, and `SALVAGEABLE` with
   `crew_ejected` and the center torso standing otherwise; `crew_ejected` alone is also true after an
   ordinary kill; engine / gyro crit counts are taken at the start of the last round because Java
   marks every slot of a destroyed location; damage is measured up to the last round for the same
   reason.
4. The four "ammo used" scalars were replaced by two (share of rounds in which a unit fired an ammo
   weapon) after the reading: total ammo spent counts whole bins the sim zeroes when they explode or
   their location is lost and Java's observation leaves standing (Locust: 114 "rounds used" a game
   against 53, with machine guns firing in the same 19.5 % of rounds on both sides). The flag counts
   below are on the corrected panel of 25.

## Results

### 1. No cell agrees

Flags per cell under the pre-registered rule, sim as it trains (`367da2a`) against Java: `princess`
14 / 12 / 25 / 16 / 24 / 14 and `dual` 15 / 10 / 5 / 19 / 17 / 7 for Trebuchet / Hunchback / Preta /
Jenner / Locust / UrbanMech. The calibration gaps are all seen: `WIN:retreat` in every Java
`princess` cell and never elsewhere (z from −13 to −32), `leg_prone` endings in every sim cell and
never in Java, `pilot` endings in Java only, and the Jenner's fire control (it fires its SRM in
30 % of rounds in the sim and 40 % in Java, both arms).

### 2. Against Princess (the training configuration)

W / L / D in percent of games, scripted RL side. Java: 300 games, new JVM per game. Sim: 2,000.

| unit | Java | sim as trained | WIN gap (z) | + simultaneous fire | + all three switches | + withdrawal relabel | residual WIN / LOSS (z) |
|---|---|---|---|---|---|---|---|
| Trebuchet | 45.0 / 50.0 / 5.0 | 47.0 / 52.1 / 0.8 | +2.0 (+0.6) | 37.5 / 59.1 / 3.4 | 35.9 / 59.0 / 5.2 | 41.6 / 54.1 / 4.3 | −3.4 (−1.1) / +4.1 (+1.3) |
| Hunchback | 43.7 / 53.7 / 2.7 | 33.5 / 65.2 / 1.3 | −10.2 (−3.3) | 29.2 / 66.8 / 4.0 | 27.8 / 66.0 / 6.2 | 32.8 / 62.7 / 4.5 | **−10.9 (−3.6)** / +9.0 (+2.9) |
| Preta | 30.0 / 66.0 / 4.0 | 26.0 / 73.8 / 0.2 | −4.0 (−1.4) | 25.3 / 73.8 / 0.8 | 25.6 / 71.8 / 2.6 | 35.4 / 63.1 / 1.5 | +5.4 (+1.9) / −2.9 (−1.0) |
| Jenner | 42.0 / 53.3 / 4.7 | 26.3 / 73.0 / 0.7 | −15.7 (−5.2) | 24.2 / 72.8 / 3.0 | 20.2 / 74.0 / 5.8 | 27.1 / 68.5 / 4.4 | **−14.9 (−4.9)** / +15.2 (+5.0) |
| Locust | 19.0 / 66.0 / 15.0 | 15.0 / 84.3 / 0.7 | −4.0 (−1.7) | 13.7 / 84.9 / 1.4 | 19.3 / 76.4 / 4.3 | 29.9 / 67.3 / 2.8 | **+10.9 (+4.4)** / +1.3 (+0.5) |
| UrbanMech | 70.3 / 27.0 / 2.7 | 37.9 / 54.4 / 7.8 | −32.4 (−11.4) | 32.5 / 57.9 / 9.6 | 31.9 / 52.0 / 16.1 | 66.4 / 29.9 / 3.6 | −3.9 (−1.4) / +2.9 (+1.1) |

"All three switches" = observation after the opponent's move, no leg-loss game end, simultaneous
fire. "Withdrawal relabel" turns a sim game into a win once the opponent has been crippled
(`Unit.is_crippled`) for longer than the median number of rounds Java's Princess takes from crippled
to gone (0–1 round): an approximation, since the sim's Princess fights on in those rounds.

**Each rule, in win points for the scripted RL side** (sim switched one way against the other;
retreat and pilot are Java-only endings in percent of games):

| unit | Java games ended by Princess's retreat | sim games ended by the leg rule (RL / opp) | leg rule off: WIN / LOSS | Java games ended by a pilot death | observation after the opponent's move | simultaneous fire |
|---|---|---|---|---|---|---|
| Trebuchet | 11.7 | 17.7 / 6.2 | +2.2 / −2.9 | 2.7 | −5.2 | −9.5 |
| Hunchback | 13.0 | 18.6 / 5.8 | +0.9 / −2.6 | 1.7 | −3.3 | −4.3 |
| Preta | 19.7 | 45.5 / 4.2 | +2.8 / −3.4 | 8.3 | −0.4 | −0.7 |
| Jenner | 18.7 | 50.5 / 9.7 | +2.9 / −6.0 | 0.7 | −4.6 | −2.1 |
| Locust | 8.7 | 66.7 / 6.7 | +4.9 / −6.0 | 11.7 | +1.4 | −1.3 |
| UrbanMech | 47.7 | 30.1 / 9.6 | +0.1 / −5.0 | 2.0 | −2.8 | −5.4 |

- **Forced withdrawal** is the largest single gap in games: 9–20 % of Java games (48 % for the
  UrbanMech, whose dry AC/10 cripples it) end with Princess walking off, every one a win. The
  relabel is worth +5 to +11 win points (+34 UrbanMech).
- **The leg-loss game end** stops 18–67 % of sim games on the RL side (Princess kicks legs; the RL
  unit does not kick), yet switching it off moves the outcome by only +0 to +5 WIN / −3 to −6 LOSS:
  most of those games were lost anyway and become draws at the cap or later losses. The switch
  cannot remove the second half of the rule: the sim destroys a unit that has lost both legs
  (`firing.py:943-947`), Java does not, and 8–23 % of Preta / Jenner / Locust / UrbanMech sim games
  still end `LOSS:both_legs` with the switch on. Java plays those games on: Locust 14 % draws at the
  cap and RL units lying prone for 9.4 rounds a game against 1.7 in the sim.
- **Pilot damage** ends 1–3 % of Java games for the three heavier units and 8 % (Preta, small
  cockpit) and 12 % (Locust) for the two that fall most; Java pilots collect 1–3 hits a game.
- **Fire-plan selection** is not switched by this instrument; it shows where a unit has a choice
  to make. The Jenner fires its SRM 4 in 30–32 % of rounds in the sim and 40–42 % in Java (z −7 to
  −10, both arms); the Preta runs hot in the sim (0.10 rounds a game at heat 14+ against 0.02).
  For the Trebuchet, Hunchback and Locust the share of rounds with ammunition fired agrees in the
  `dual` arm (58 / 39 / 19.5 % on both sides). Its effect on the outcome is not separable here; see
  section 6 for the sim after the port.

### 3. Both sides scripted (rules engine and fire control only)

Java: 400 games per cell (clean build, reused JVMs; no Princess in this arm).

| unit | Java | sim as trained | WIN gap (z) | simultaneous fire only | all three switches | residual WIN / LOSS (z) | flags as trained → all switches |
|---|---|---|---|---|---|---|---|
| Trebuchet | 46.5 / 45.0 / 8.5 | 54.9 / 41.2 / 3.9 | +8.4 (+3.1) | 44.4 / 49.0 / 6.6 | 45.0 / 45.8 / 9.2 | −1.5 (−0.5) / +0.8 (+0.3) | 15 → 8 |
| Hunchback | 44.5 / 38.8 / 16.8 | 45.8 / 43.4 / 10.8 | +1.3 (+0.5) | 43.3 / 44.5 / 12.2 | 41.0 / 41.5 / 17.4 | −3.5 (−1.3) / +2.8 (+1.0) | 10 → 1 |
| Preta | 45.0 / 49.8 / 5.2 | 51.0 / 45.3 / 3.6 | +6.0 (+2.2) | 48.1 / 47.2 / 4.7 | 46.1 / 48.2 / 5.7 | +1.1 (+0.4) / −1.5 (−0.5) | 5 → 0 |
| Jenner | 46.5 / 47.8 / 5.8 | 50.5 / 46.8 / 2.7 | +4.0 (+1.5) | 46.0 / 49.5 / 4.5 | 47.1 / 45.9 / 7.0 | +0.6 (+0.2) / −1.9 (−0.7) | 19 → 6 |
| Locust | 36.0 / 38.8 / 25.2 | 32.9 / 40.0 / 27.2 | −3.1 (−1.2) | 29.6 / 42.4 / 28.0 | 36.5 / 33.2 / 30.4 | +0.5 (+0.2) / −5.5 (−2.1) | 17 → 17 |
| UrbanMech | 25.2 / 31.5 / 43.2 | 30.9 / 28.1 / 41.0 | +5.7 (+2.4) | 30.4 / 28.0 / 41.6 | 24.9 / 23.6 / 51.5 | −0.4 (−0.2) / −7.9 (−3.1) | 7 → 6 |

With the three switches the win share is inside ±3.5 points of Java in all six units (no z above
1.3). What is still flagged there, per unit, is the list of leads in section 5.

### 4. Two sim errors nobody was looking for, and one in the Java harness

**(a) Weapon fire is resolved in sequence: the RL unit shoots first.** `game_combat.py:236-262`
resolves the RL unit's volley and applies its damage, then lets each opponent select and fire with
what is left: an opponent destroyed by that volley does not fire back, and one that lost a weapon or
a location to it fires without. Java resolves the phase on the state before it. Evidence: a mirror
played by the same policy on both sides is won by the RL side 54.0 / 40.5 in the sim and 46.5 / 45.0
in Java; the advantage follows the RL role when the starting hexes are swapped (51.7 / 42.1 from the
south); mutual kills are 0.9 % of sim Trebuchet games against 1.8 % in Java (Preta 0.2 against 2.5);
and with the switch the
Trebuchet mirror reads 45.0 / 45.8 / 9.2 against Java's 46.5 / 45.0 / 8.5. Worth up to 9.5 win
points to the RL side (Trebuchet), 4–5 for the Hunchback and UrbanMech, 1–2 for the Preta, Jenner
and Locust: every recorded sim win rate carries it, in the RL side's favour.

**(b) The observation is built before the opponent moves, whoever won initiative.** `Game.step`
(`game.py:273-290`) moves the opponent inside the step when it moves first; the observation and the
cached legal moves the agent chose from were built before (`game.py:191-192`, `352-353`). Java asks
for the move on the RL unit's turn, after Princess has moved (`RLBotClient.calculateMoveTurn`;
`ObservationBuilder.java:184` reports `rl_moves_first` from the turn index). In rounds the RL unit
moves second, the enemy is no longer where the observation showed it in 78–89 % of sim rounds and
about 1 % of Java rounds. Consequences in the sim: the agent never has the second mover's
information; `reach.py:69`, `reply.py:195` and `pred_reply.py:158` treat the enemy's hex as fixed in
those rounds ("its current hex once it has moved"), which is false; a chosen destination the enemy
has since entered is replaced by standing still (`game_movement.py:464-477`). For the scripted
policy the corrected order is worth −5 to +1 win points (it closes to the stand-off range more
exactly and takes more fire); for a trained policy the size is unknown and is the checkpoint arm
below.

**(c) Java harness: in a JVM reused through the persistent reset, Princess's physical attacks switch
off for runs of consecutive games.** Per-lane kick counts of the Preta cell in lane order: `4 5 5 0
0 0 0 0 8 9 12 4 7 4 8 5 7 6 2 3 0 0 0 0 0 0 0 0 0`; one lane makes 10 physical attacks in its first
game and none in the next 28. Lanes differ from 0.02 to 0.51 attacks per round. With a new JVM per
game Princess makes 1.31 physical attacks a Trebuchet game (0.66 per adjacent round) against 0.57–0.65
(0.36–0.39) in reused JVMs, and the Preta mirror reads 30 % wins for the RL side instead of 34–48 %.
`Princess.calculatePhysicalTurn` (`Princess.java:2236-2261`) returns no attack on any exception
(`catch (Exception ignored)`), so a failure in state that outlives the game would look like this; the
cause was not traced here (traced and fixed since: [2026-11-25-princess-reused-jvm.md](2026-11-25-princess-reused-jvm.md), megamek `98da86c89a`; no exception is involved). Every Java measurement of Princess taken through the persistent reset is
affected (validation traces that count kicks, any Java-backend training or evaluation). An earlier
draft of this entry read the suppressed kicks as "the sim's Princess kicks twice as often as
Java's"; against fresh JVMs the sim kicks slightly *less* (per game 1.07 / 1.03 / 4.34 / 1.83 / 3.47 /
1.60 against 1.31 / 1.22 / 6.04 / 2.87 / 5.27 / 1.63).

### 5. What is left over, per unit

`dual`, all switches on (rules engine and fire control; sim `367da2a`):

- **Trebuchet** (8 flags): the split between ammo-explosion and center-torso kills (sim 46.8 %
  ammo / 31.5 % center torso, Java 67.8 / 10.7) and engine kills (1.9 against 5.2 % on the winning
  side): Java's ammo bins are hit more often, or the sim's center torso goes first; opponent prone
  0.69 rounds against 1.25; gyro hits 0.14 against 0.24.
- **Hunchback** (1): prone rounds 0.87 against 1.38.
- **Preta** (0).
- **Jenner** (6): SRM fired in 30–31 % of rounds against 40–41 % (fire plan); engine kills 0.6
  against 3.8 %; gyro hits 0.13–0.15 against 0.23–0.25; prone rounds 0.83 against 1.74.
- **Locust** (17): engine kills 0.4 against 4.5 %, engine hits 0.15 against 0.41–0.48 and gyro hits
  0.10 against 0.32 a game; ammo-explosion kills 11.3 against 22.6 %; prone rounds 0.43 against
  1.2–1.45; falls 0.27 against 0.39–0.46; heat 0.07 against 0.39; LOSS −5.5 (z −2.1).
- **UrbanMech** (6): LOSS 23.6 against 31.5 (z −3.1), draws at the cap 50.6 against 42.8, damage
  taken per round 1.87 against 2.33, prone rounds 0.63 against 1.53.

Three patterns recur across units and are the places to send targeted comparisons: **engine and
gyro critical hits are two to three times as frequent in Java** (and engine kills with them) for the
Jenner and Locust and visible for the Trebuchet; **Java units spend twice as many rounds prone**
after a similar number of falls in five of six units (pilot unconscious for a round before auto-wake,
or get-up rolls failing more often: piloting targets of damaged units); **ammo explosions are
about half as frequent in the sim** as a way to die for the Trebuchet and Locust (the same
comparison as the crits: which slot a critical hit lands on).

`princess` beyond that (Princess's movement and melee): after every switch and the withdrawal
relabel the Hunchback (−10.9 WIN, z −3.6) and Jenner (−14.9, z −4.9) are still short and the Locust
over (+10.9, z +4.4). Common to all six units and not explained by any switch: **the sim's Princess
fights closer** in five of six units (mean firing range 2.86 / 3.36 / 2.29 / 2.40 / 3.79 against
Java's 3.34 / 3.90 / 3.11 / 4.11 / 4.48 for Trebuchet / Hunchback / Jenner / Locust / UrbanMech,
z −6 to −14; part of it is Java's Princess walking away once crippled); the RL unit loses legs more often (0.26 against 0.16 Hunchback,
0.74 against 0.52 Jenner, 0.41 against 0.18 UrbanMech) although the sim's Princess kicks less; and
the opponent falls more (Preta 0.56 against 0.26, UrbanMech 0.26 against 0.14).

### 6. The same Java records against the new sim

Sim-only rerun at master `c22e637` (after the fire-control port `054ebdd`), 2,000 games per cell, compared with the Java records
above: about 15 minutes for 24 cells.

| arm | unit | Java | sim `367da2a` as trained (WIN gap) | sim `c22e637` as trained (WIN gap) | all switches, residual WIN / LOSS: `367da2a` | `c22e637` | flags, all switches: `367da2a` / `c22e637` |
|---|---|---|---|---|---|---|---|
| princess | Trebuchet | 45.0 / 50.0 / 5.0 | 47.0 / 52.1 / 0.8 (+2.0) | 41.5 / 57.5 / 1.1 (−3.5) | −3.4 / +4.1 | −5.5 / +6.5 | 10 / 12 |
| princess | Hunchback | 43.7 / 53.7 / 2.7 | 33.5 / 65.2 / 1.3 (−10.2) | 32.0 / 66.6 / 1.4 (−11.7) | −10.9 / +9.0 | −12.2 / +10.1 | 9 / 7 |
| princess | Preta | 30.0 / 66.0 / 4.0 | 26.0 / 73.8 / 0.2 (−4.0) | 25.4 / 74.3 / 0.3 (−4.6) | +5.4 / −2.9 | +6.4 / −3.7 | 17 / 15 |
| princess | Jenner | 42.0 / 53.3 / 4.7 | 26.3 / 73.0 / 0.7 (−15.7) | 27.2 / 71.3 / 1.4 (−14.8) | −14.9 / +15.2 | −12.6 / +12.6 | 15 / 16 |
| princess | Locust | 19.0 / 66.0 / 15.0 | 15.0 / 84.3 / 0.7 (−4.0) | 14.2 / 85.0 / 0.9 (−4.8) | +10.9 / +1.3 | +11.7 / −0.3 | 28 / 26 |
| princess | UrbanMech | 70.3 / 27.0 / 2.7 | 37.9 / 54.4 / 7.8 (−32.4) | 36.1 / 55.8 / 8.1 (−34.2) | −3.9 / +2.9 | −3.9 / +2.9 | 19 / 19 |
| dual | Trebuchet | 46.5 / 45.0 / 8.5 | 54.9 / 41.2 / 3.9 (+8.4) | 49.2 / 45.9 / 5.0 (+2.7) | −1.5 / +0.8 | −1.0 / +1.0 | 8 / 8 |
| dual | Hunchback | 44.5 / 38.8 / 16.8 | 45.8 / 43.4 / 10.8 (+1.3) | 44.8 / 44.4 / 10.8 (+0.3) | −3.5 / +2.8 | −3.1 / +2.6 | 1 / 1 |
| dual | Preta | 45.0 / 49.8 / 5.2 | 51.0 / 45.3 / 3.6 (+6.0) | 45.8 / 50.8 / 3.5 (+0.8) | +1.1 / −1.5 | +4.0 / −4.6 | 0 / 1 |
| dual | Jenner | 46.5 / 47.8 / 5.8 | 50.5 / 46.8 / 2.7 (+4.0) | 48.6 / 48.8 / 2.6 (+2.1) | +0.6 / −1.9 | −2.0 / +0.8 | 6 / 3 |
| dual | Locust | 36.0 / 38.8 / 25.2 | 32.9 / 40.0 / 27.2 (−3.1) | 33.8 / 40.0 / 26.2 (−2.2) | +0.5 / −5.5 | −0.6 / −4.8 | 17 / 14 |
| dual | UrbanMech | 25.2 / 31.5 / 43.2 | 30.9 / 28.1 / 41.0 (+5.7) | 30.4 / 29.2 / 40.4 (+5.1) | −0.4 / −7.9 | −0.4 / −7.9 | 7 / 6 |

- The port closes the one fire-plan flag the `dual` arm had: the Jenner fires its SRM in 43 % of
  rounds against Java's 40 % (30 % before), and its flags go 6 → 3.
- As the sim trains, the RL side's advantage in a mirror shrinks by about half (Trebuchet 54.9 /
  41.2 → 49.2 / 45.9, Preta 51.0 / 45.3 → 45.8 / 50.8), and the as-trained Trebuchet against Princess
  drops 5.5 points with it. Not traced to a line of `054ebdd`; the simultaneous-fire switch still
  moves the Trebuchet mirror the rest of the way, so an opponent the RL volley destroys still does
  not fire back.
- It does not touch the residual against Princess (Hunchback −12, Jenner −13, Locust +12) or any of
  the crit, prone-round and stand-off-range flags. Those are not fire-plan effects.

## Conclusion

1. **A win rate measured in the sim at `367da2a` is not the win rate the same play has in
   MegaMek.** For the scripted policy against Princess the sim reads 4 to 32 points low in five of
   six units (Trebuchet +2), and that net figure hides errors of both signs: forced withdrawal and
   the leg rule against the RL side, sequential fire for it.
2. **Known gaps, sized** (games per hundred against Princess): forced withdrawal 9–20 (UrbanMech
   48), all wins; the leg-loss game end stops 18–67 sim games on the RL side but moves the outcome
   by +0 to +5 WIN / −3 to −6 LOSS when switched off, with the both-legs half of the rule still
   deciding 8–23 games for four units; pilot damage 1–3, Preta 8, Locust 12.
3. **Two unknown sim errors found** — sequential weapon fire (up to 9.5 win points to the RL
   side) and the observation built before the opponent's move — and **one Java-harness fault**
   (Princess stops kicking in a reused JVM). None was on anyone's list; the first was seen as a
   mirror that was not symmetric, the second while writing the policy driver, the third as a
   per-lane kick count that could not be chance.
4. **The rules engine agrees on outcomes once those are accounted for**: both sides scripted, all
   switches, win share within ±3.5 points of Java in six units. The remaining flags name three
   mechanisms to compare directly: engine / gyro crit frequency, ammo-explosion frequency, rounds spent
   prone.
5. **Unattributed against Princess**: Hunchback −11, Jenner −15, Locust +11 win points; the sim's
   Princess fights 0.5–1.7 hexes closer than Java's in every unit.
6. **Prediction check.** Right: every cell disagrees; the calibration gaps are all seen; the dual
   arm closes for four units with the switches. Wrong: the two switches written down in advance did
   not close it (the leg rule and the observation order move the dual arm by a point or two); the
   switch that did was not known when the entry was written. Wrong, and caught on the way: the
   first draft's "the sim's Princess kicks twice as often" and "the sim spends twice the
   ammunition" were a Java harness fault and an instrument defect. Wrong: the Jenner and Locust were
   expected to stay flagged on heat; the Jenner is flagged on how often it fires its SRM (closed by
   the port, section 6) and both on crits and prone rounds.

## Next steps

Ranked; each is a BACKLOG row.

1. **Fix sequential fire in the sim** (resolve both volleys on the pre-phase state) and re-read:
   the tool's switch is the reference behaviour, the mirror symmetry test (`dual` arm WIN = LOSS)
   is the regression check. Then every BASELINES cell is biased by 1–9 points and needs the replay
   treatment the other rule fixes got.
2. **Decide the observation order** (user decision): build the observation after the opponent's
   move when it moves first, as Java does. It changes what the agent sees in half the rounds and
   makes the reach / reply channels true in those rounds; it is a recipe change, not a bug fix.
3. **Forced withdrawal and the leg rule** (the pending user decision): the sizes are in section 2.
4. **Trace the reused-JVM fault** (why `calculatePhysicalTurn` stops attacking), or make a new JVM
   per game the rule for every Java measurement of Princess; check which validation fixtures
   counted kicks through the persistent reset.
5. **Targeted comparisons the residual points at**: engine / gyro crit frequency per unit (Locust,
   Jenner first); rounds prone after a fall (pilot consciousness before auto-wake, get-up targets);
   Princess's stand-off range in the Hunchback and Jenner mirrors (path-ranker inputs at ranges 2–5).
6. **Checkpoint arm**: drive a trained checkpoint against Java by building the sim's observation
   from the Java state (`tests/sim_validation/reconstruct.py`), so that the comparison is of the
   policies the scoreboard reports. The Java Gymnasium env cannot do it: the BASELINES recipe has
   `enemy_reach_channels: true`, which config validation rejects off the sim backend.
7. **The rest of the grid**: 2,000 Java games per cell for 3-point resolution (about 55–85 minutes a
   princess cell with fresh JVMs on this machine, 7 h for six; 15–35 minutes a dual cell), the four other boards, and the
   non-mirror pairings (Preta vs Hunchback first): about 8 minutes of sim and 1.5–2.5 h of Java per
   board at the first reading's size.
8. **Make the report a regression gate**: store the flag set of an accepted reading and fail on
   new flags, so that `run --backends sim` + `report` after a sim rule change answers "did anything
   move away from Java" in minutes.
