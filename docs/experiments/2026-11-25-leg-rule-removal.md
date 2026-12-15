# Removing the sim's two leg game-end rules: a legged unit plays on, as in Java

> **Bottom line** — *Removing the sim's leg game-end rules* · kind `sim-port` · verdict `ported`
> **Q:** Can a unit with destroyed legs play on as in Java, and how do the parity cells move?
> **A:** Done, pinned on Java fixtures (one leg walks 1, stands at +5; no legs no MP). Parity outcomes move -1.0 to +3.7 win points; five units pass, the UrbanMech fails the round-cap bound (12 % vs 4 %).

Date: 2026-11-25 · Status: concluded 2026-11-25 — **both leg game-end rules removed (`92b0685`), every rule a legged unit plays by pinned on Java fixtures; parity outcomes move −1.0 to +3.7 win points; the decision rule passes for five units and fails the cap bound for the UrbanMech (12 % vs Java's 4 %; candidate cause: the sim's Princess makes fewer physical attacks than Java's, about half in the UrbanMech cell)**
Git: megamek-gym `9bb8f5a` → `92b0685`, megamek `d395ccd52c` → `81194c0c13`

## Hypothesis

[The leg-rule entry](2026-11-25-leg-rule.md) settled the decision: with forced withdrawal off, Java's
Princess finishes a legged unit within a median 1–2 rounds in every mirror, so the sim stops ending
the game for a unit that is prone with a destroyed leg (`Game._is_unit_dead`) and stops destroying a
unit that has lost both legs (`firing._destroy_location`). What a legged unit can then do has never
been compared with Java. This entry pins it on Java fixtures before the rule goes, then reads the
outcome-parity cells again.

What Java is predicted to do (source read before any trace: `BipedMek.getWalkMP`,
`BipedMek.addEntityBonuses`, `Entity.getBasePilotingRoll`, `KickAttackAction.toHit`):

1. **One leg destroyed, prone**: walk 1 / run 2; legal moves are "stay prone" and "stand up in
   place" (2 MP, a run) with any facing — nothing that leaves the hex. The getting-up roll is piloting
   + 5 for the missing leg (a Hunchback: 10), with no modifier for that leg's actuators.
2. **Both legs destroyed**: walk 0 / run 0, the only legal move is to stay; every piloting roll is an
   automatic failure (`getBasePilotingRoll`: "Both legs destroyed").
3. **A one-legged unit standing** cannot kick ("Leg missing"); a prone one fires as any prone unit
   (the sim's prone fire-control rules, unchanged); every piloting roll it makes (20+ damage, a kick
   against it, water) carries the +5.
4. Princess with her own leg gone keeps trying to stand at any target number (source: her path
   ranker ignores the getting-up roll, `test_get_up_roll.py::TestPrincessTriesToStand`).

Sim changes (the BACKLOG row's plan): the two rules out; the destroyed-leg +5 / both-legs automatic
failure in the one base piloting roll (`Game.piloting_target`, which `PsrMixin._roll_psr` and
`movement.py` will both use — today `_roll_psr` adds +1 per gyro hit and nothing for leg actuators);
the Java backend's own early termination (`megamek_gym/env.py`, prone with a leg gone) removed;
`outcome_parity.py --sim-leg-end` and the `leg_prone` / `both_legs` endings retired.

**Outcome parity, predicted.** Sim-only rerun against the withdrawal-off Java records
(`runs/outcome_parity/leg-rule-nowithdraw/`, 150 Java games per cell), sim before (`9bb8f5a`) and
after on the same seeds, 600 sim games per cell. The leg end stopped 18–67 % of sim games but was
worth only 0–5 win points in the parity entry's attribution, so: no cell's RL win share moves more
than 6 points from before to after; games get longer by under 2 rounds on average. And the property
that justified the decision must hold in the sim too:

**Decision rule** (fixed before the rerun is read). The sim's Princess "finishes promptly" if, over the
sim games in which the RL unit loses a leg and the game goes on, for every unit: median rounds from the
leg loss to the end ≤ 6 **and** ≤ 10 % of those games at the cap (the bounds Java passed). A unit that
fails either bound is a sim-vs-Java gap in what happens to a legged unit: reported with its cause, and
a BACKLOG row, not a reason to keep the rule. Any Java-fixture fact that differs from the sim is fixed
before the rerun if it is part of the leg rule, and otherwise becomes a BACKLOG row.

## Setup

- Workstation, JVMs on ports 12000+, no training.
- Java fixtures: a new bridge field, `inject_state` `"destroy_locations"` (megamek `81194c0c13`):
  Java's own `Entity.destroyLocation` + `applyDamage` on the server's copy of the unit (a hook installed
  in every mode, so it reaches a Princess-owned unit) and on the client's, with the spec's `prone`.
  That is a leg destroyed as a game destroys it: every slot hit, and for a standing unit Mek's
  automatic "leg destroyed" fall at the end of the phase. (Setting the internal structure to −3 by
  the existing `internal` field was tried first and is not the same unit: its slots stay unhit, so
  Java then offers a one-legged Jenner jumps it otherwise filters out.) Three fixtures, all pinned
  except the third: `legged_prone_trace` (Hunchbacks 3 hexes apart, both prone, one without its
  right leg, one without either, Princess's fire control, seed 1), `legged_standing_trace` (Jenners
  standing on one leg each, nobody fires, seed 1), `princess_legged_trace` (the real Princess's
  Hunchback prone without its left leg; single-bot, so the dice differ run to run).
- Parity: `tools/validation/outcome_parity.py run --backends sim --arms princess` into a copy of the
  withdrawal-off records; before-arm from a clean worktree at `9bb8f5a`, after-arm from a clean
  worktree at the commit that removes the rules. Leg follow-up: `tools/analysis/leg_loss_followup.py`.

## Runs

## Results

### A. What Java does with a legged unit (fixtures; `tests/test_val_leg_loss.py`, all exact)

| | Java (trace) | Sim before | Sim now |
|---|---|---|---|
| Stays in the game | yes, one leg or none; 3–6 rounds in every fixture, destroyed only by weapon fire | out when prone with a leg gone; destroyed with both gone | yes |
| MP on one leg | walk 1, **run 1** (`MekWithArms.getRunMP`: run = walk once a leg is bad), jump 5 for a Jenner (jets count, `Mek.getJumpMP`) | walk 1, run 2, jump 0 (never played: the game ended) | walk 1 / run 1 / jump 5 |
| MP with no legs | 0 / 0 | — | 0 / 0 |
| Legal moves, prone on one leg | stay, or stand in the hex for **1 MP** at any of the six facings (`GetUpStep`: 1 MP when run MP is 1; the free turns after standing) | — (game over) | equal to Java's at every decision |
| Legal moves, prone with no legs | stay | — (destroyed) | stay |
| Legal moves, standing on one leg | stay, one hex forward or back, turns; **no jump** although jump MP is 5: every landing rolls at 5 + 5 (`checkLandingWithDamage`: the lost leg's actuators count as hit), under the 0.3 fall tolerance | — | equal; the sim's landing check now counts a destroyed leg |
| Getting-up roll | **piloting + 5** (Hunchback / Jenner: 10), one attempt a round | — (game over) | 10; Java's dice replayed through the sim give the same falls (facing, hit-table side, location, armor) and stand-ups, every attempt of the two dual fixtures, failures and passes |
| 20+ damage on one leg | **5 + 5 + 1 = 11** (the lost leg's hip is reported hit and adds nothing) | — (game over) | 11, same roll and outcome on Java's dice |
| Fire plans of prone legged units | — | — | equal to Java's in every phase of `legged_prone_trace` |
| A unit standing when its leg is destroyed | falls at the end of the phase (automatic) | same | same |
| Princess with her leg gone | rolls to stand at 10; in 18 decisions read from six Java logs she stood 16 times (below) | — | target 10; **her choice is not Java's** (below) |

The destroyed-leg piloting term counts from the phase after the loss: in Java a location destroyed
this phase is "doomed" (`ARMOR_DOOMED`), not bad, until `applyDamage` runs after the phase's
piloting rolls (TWPhaseEndManager FIRING / PHYSICAL, then `resetEntityPhase`). The sim follows
that through `Unit.locs_lost_this_phase`.

**Princess on one leg.** All her options are in the hex: stay down, or stand at some facing. In
Java's log (`[rl-princess-top]`) staying down and standing at the same facing get the same rank; so
do they in the sim's port. Java breaks the tie on `RankedPath.compareTo`'s last clause,
`hashCode() > 0 ? 1 : -1` (RankedPath.java:107): arbitrary. Read: 16 of 18 decisions stood (most
tied sets hold several stand paths, "Up", "Up L L", …, against one "stay"). The sim takes the first
of equal scores and lists "stay" first: its legged Princess never stands. Not changed here — it is a
Princess decision rule, not the leg rule — and filed as a BACKLOG row.

### B. Outcome parity, sim only, against the withdrawal-off Java cells

Scripted RL policy against Princess, six Woodland mirrors, 40-round cap, 600 sim games per cell on the
same seeds before (`9bb8f5a`, worktree) and after (`92b0685`, worktree); Java: the 150 games per cell
of `runs/outcome_parity/leg-rule-nowithdraw/` (megamek `d395ccd52c`), copied into
`runs/outcome_parity/leg-removal-{before,after}/`. Win share of the RL side and mean game length:

| unit | Java W / L / D, rounds | sim before | sim after | after − before, WIN | after − Java, WIN (z) |
|---|---|---|---|---|---|
| Trebuchet | 32.0 / 63.3 / 4.7, 6.5 | 36.0 / 57.3 / 6.7, 6.7 | 38.3 / 55.5 / 6.2, 7.1 | +2.3 | +6.3 (+1.5) |
| Hunchback | 26.7 / 70.0 / 3.3, 8.5 | 30.2 / 65.0 / 4.8, 8.0 | 31.2 / 64.2 / 4.7, 9.1 | +1.0 | +4.5 (+1.1) |
| Preta | 12.7 / 87.3 / 0.0, 12.8 | 25.2 / 73.5 / 1.3, 13.4 | 26.3 / 73.0 / 0.7, 14.9 | +1.2 | **+13.7 (+4.2)** |
| Jenner | 22.0 / 76.7 / 1.3, 8.2 | 19.7 / 76.5 / 3.8, 5.8 | 23.3 / 74.8 / 1.8, 7.8 | +3.7 | +1.3 (+0.4) |
| Locust | 13.3 / 86.0 / 0.7, 11.8 | 19.0 / 79.5 / 1.5, 9.9 | 21.0 / 76.8 / 2.2, 12.5 | +2.0 | +7.7 (+2.4) |
| UrbanMech | 22.7 / 63.3 / 14.0, 15.3 | 30.7 / 58.7 / 10.7, 12.7 | 29.7 / 53.5 / 16.8, 15.9 | −1.0 | +7.0 (+1.8) |

- **Prediction (no cell moves more than 6 win points): held**, −1.0 to +3.7. The leg end decided
  18–67 % of sim games, but nearly all of those units were finished within two rounds when the game
  goes on (below), so the winner rarely changes.
- **Prediction (games longer by under 2 rounds): wrong for three cells**: Jenner +2.0, Locust +2.6,
  UrbanMech +3.2 (Trebuchet +0.5, Hunchback +1.1, Preta +1.4). Game length is now within 0.7 rounds of
  Java's for five units (Preta: +2.1), where the Jenner and Locust were 2.4 / 1.9 rounds short before.
- The remaining win gaps are not the leg rule: every cell is on the RL side of Java, the Preta by 13.7
  (z +4.2), the Locust by 7.7. Before the change, the parity report's ending classes for the Jenner /
  Locust were dominated by `LOSS:leg_prone` (50 / 59 % of sim games against 0 in Java); now the
  ending classes compare unit for unit.

**Decision rule: after a leg loss, does the sim's Princess finish the unit promptly?** Sim games after
the change in which the RL unit loses a leg and the game goes on (`tools/analysis/leg_loss_followup.py`):

| unit | games (of 600) | rounds to the end: median / p75 / p90 / max | at the cap | destroyed | rounds with damage | Java (leg-rule entry): median / p90, cap |
|---|---|---|---|---|---|---|
| Trebuchet | 89 | 1 / 2 / 3 / 7 | 0 % | 92 % | 97 % | 1 / 3, 5 % |
| Hunchback | 140 | 2 / 4 / 6 / 36 | 1 % | 90 % | 87 % | 2 / 4, 0 |
| Preta | 281 | 3 / 4 / 5 / 10 | 0 | 98 % | 99 % | 2 / 4, 0 |
| Jenner | 315 | 2 / 3 / 4 / 38 | 2 % | 93 % | 79 % | 2 / 4, 0 |
| Locust | 367 | 3 / 4 / 5 / 34 | 1 % | 92 % | 88 % | 2 / 4, 0 |
| UrbanMech | 176 | 3 / 8 / 15 / 38 | **12 %** | 78 % | 73 % | 2 / 7, 4 % |

Five units pass both bounds. **The UrbanMech fails the cap bound (12 % > 10 %; Java 4 %, 2 of 51
games)**: the sim's Princess finishes a legged UrbanMech more slowly than Java's (p90 15 rounds
against 7; damage in 73 % of the rounds after against 90 %). Per the rule this is a gap to report,
not a reason to keep the leg end. Candidate cause, not verified: Princess's physical attacks. Java's
Princess makes 3.52 physical attacks per UrbanMech game (2.67 hits), the sim's 1.81 (1.47); the
UrbanMech fights at 1 hex with an AC/10 that runs dry, so kicks are much of what finishes it. The same
shortfall is in every cell (Locust 3.63 vs 5.93, Jenner 2.17 vs 2.99, Preta 5.35 vs 6.13) and was
there before the change (UrbanMech 1.61 vs 3.52); it is a physical-attack gap, not a leg rule. BACKLOG
row.

### C. Other behaviour changes, incidental

- **Java backend (`megamek_gym/env.py`)**: no early termination on prone + leg gone (the episode
  used to end as a LOSS / WIN and force a cold JVM restart); the game is played out.
  `info["early_termination"]` is always 0.
- **Observation**: a legged unit is now observed (it used to end the episode). Its `mp_jump` is the
  jets' count (Jenner on one leg: 5, as Java's), `mp_run` = `mp_walk`. No layout change.
- **Reward**: none directly; episodes that ended on the leg rule now end on destruction or the cap,
  so WinLoss fires later (and a legged RL unit can still win: 9–10 % of the legged UrbanMech /
  Hunchback games end with the opponent out).
- **Speed**: games are 0.5–3.2 rounds longer in the parity cells, so steps per episode rise about as
  much; per-step cost unchanged.
- **Tools**: `outcome_parity.py --sim-leg-end` and the `leg_prone` / `both_legs` ending classes are
  gone; sim records are written as `__sim__legs-play-on.jsonl` (older `leg-on` / `leg-off` files still
  read); the "Java under the sim's leg rule" relabel line is gone.
- **Tests**: `tests/test_env_early_term.py` deleted (it tested only the removed early termination);
  `test_psr_falls.py::test_both_legs_destroyed_kills_unit` became `..._unit_plays_on`;
  `tests/sim_validation/fire_exchange.py` lost its both-legs exception to the destroyed-state check (a
  tightening). No seeded test needed a re-pin. **Loosened, one check:** `tests/sim_validation/test_roll_log.validate_hit_locations_trace` skips hit-location records with roll −1 (aimed shots, `RollLog`'s sentinel; Java's Princess aims at an immobile target, `Princess.java:1086`). They appeared in `roll_log_trace` at stochastic seed 8 (2 of 7 runs) once the Java env stopped cutting games at a leg loss: Princess's attacks in that phase were at to-hit 0, the immobile −4 of an unconscious pilot; the sim has neither aimed shots nor pilot damage (BACKLOG).

### D. Test suites (on `92b0685`'s tree)

Unit 1419 passed; `-m integration` 17 passed; `-m validation` 146 passed (`--trace-workers 8`; one earlier full run failed `TestHitTableBoundary[boundary_open]` twice and has not reproduced in one full run and two file runs: BACKLOG row); `-m stochastic` seeds 1–10 (`--trace-workers 2`, two seeds at a time): 7 seeds clean, seeds 6 and 9 fail `test_val_ammo.py::TestUrbanMechArcs::test_prone_no_twist_and_arm_flip` (a coverage count of the Java game, 2 and 1 rounds of the 3 required — fails identically on the `9bb8f5a` tree, not this change), seed 8 failed `test_val_combat.py::TestRollLog::test_roll_log_hit_locations` (roll −1 records, above; after the validator change 2 runs of the file pass). Skips are the existing short-game skips.

## Conclusion

1. **Done: the sim keeps a legged unit in the game**, with what Java gives it — walk 1 / run 1 on one
   leg, 0 on none, stand for 1 MP at piloting + 5, automatic failure with both legs gone, jumps filtered
   by the +5 landing roll — every point pinned on Java fixtures built with Java's own
   `destroyLocation`. Predictions 1–3 held except one detail (run MP on one leg is 1, not 2, so standing
   costs 1 MP). Prediction 4 held for Java (she rolls to stand at 10, and stands in 16 of 18 decisions
   read) but the sim's Princess does not stand on one leg: a tie-break, filed.
2. **Parity: outcomes move little (−1.0 to +3.7 win points), games get 0.5–3.2 rounds longer and now
   match Java's length within 0.7 rounds for five units.** The leg rule was not what kept the cells
   apart; the Preta (+13.7) and Locust (+7.7) gaps remain.
3. **Decision rule: five of six units pass; the UrbanMech fails the cap bound** (12 % of legged games
   reach the cap against Java's 4 %). Candidate cause: the sim's Princess makes fewer physical attacks
   than Java's in every cell (0.51 of Java's rate for the UrbanMech to 0.90 for the Hunchback). Not a reason to restore the rule (the rule is gone in Java too); a BACKLOG
   row.
4. **PSR targets:** only the destroyed-leg term was made Java's in `_roll_psr`; its gyro and actuator
   terms remain the old ones and are a BACKLOG row with four other target-number gaps found on the way.

## Next steps

BACKLOG (proposed): physical-attack rate of the sim's Princess (the UrbanMech cap failure); Princess on
one leg: the stand / stay tie; piloting-roll targets per trigger; physical attacks on a prone target
(Java's elevation rule); a flaky `boundary_open` validation run (1 of 3 full runs). Then step (3) of the
resume order: deploy and the eval-only scoreboard pass — this change is in it.

## Review addendum (2026-11-25)

An independent review of `92b0685` / `354dde1` found the change sound, with fixes. The decision
rule and results above stand as committed; this records what the review added.

- **The UrbanMech cap reading is overlapping, not a clear failure.** Recounted from
  `runs/outcome_parity/leg-removal-after/` over the games that go on past the round the RL unit
  loses a leg: sim 21 of 144 reach the cap, 14.6 % (95 % Wilson CI 9.7–21.3), against Java 2 of 38,
  5.3 % (CI 1.5–17.3). The intervals overlap; "fails the cap bound" (B, Conclusion 3) is the
  point estimate against the 10 % bound, not a resolved sim–Java gap. The other side shows the same
  shape the other way: when *Princess's* UrbanMech loses a leg, Java reaches the cap in 5 of 10
  games (50 %, CI 23.7–76.3), the sim in 20 of 46 (43.5 %, CI 30.2–57.8). (The table's 176 / 12 %
  and Java's 2 of 51 count every legged game, including those that end in the round of the loss.)
- **Falls are free in the sim.** The sim has no pilot damage (BACKLOG "Sim rules: no pilot
  damage"), and a unit on one leg fails its getting-up roll 5 times in 6 (TN 10: P(2d6 ≥ 10) = 1/6),
  falling each time. Java rolls pilot damage on each of those falls; the removed leg rule used to end
  the game before that difference showed. It now plays out in every legged game (the unconscious
  pilot and the aimed shots of `roll_log_trace` seed 8 are its first sign; sized separately).
- **`charts/early_terminations` is a dead metric.** With the leg early termination gone both envs
  report `info["early_termination"] = 0` on every step (`env.py`, `sim/env.py`), so the TensorBoard
  scalar (`train_ppo.py`) is always 0. Left in place (harmless; `tb_summary.py` reads it).
- **Two parts of the change have no Java pin** (source reading only; BACKLOG rows): the
  doomed-phase rule (the +5 destroyed-leg piloting term counts from the phase after the loss —
  Java's leg is doomed, not destroyed, until `applyDamage`), and Princess's fire plans of legged
  units other than the Hunchback (`legged_prone_trace` is a Hunchback duel).
- **Review fixes made** (2026-11-25): `a22ce43` narrows `354dde1`'s validator change — a roll −1
  hit-location record passes only as an aimed shot at a target whose `firing_report` state says
  immobile, on an aimable intact location, with the rear flag following the side; any other −1
  fails (new fixture `aimed_shot_trace`, `TestAimedShots`). `15e7c41` ports Java's level rules for
  kicks and punches: the sim's Princess no longer punches a prone unit on her own level (Java:
  `PunchAttackAction.java:202-208`), nor kicks a unit based above her; a punch with the arms level
  with the target's base is on the kick table (standing target) or the full-body table (prone);
  and a to-hit of 2 or less now counts as a certain hit in her choice (it scored 0, so a Princess
  that stood still never kicked a prone neighbour). Pinned on three real-Princess Java games
  (`tests/test_val_melee_elevation.py`). Both change sim Princess's physical attacks against legged
  units, so the B readings above predate them.
