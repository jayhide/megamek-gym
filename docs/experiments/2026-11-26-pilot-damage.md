# Pilot damage and consciousness: sizing from Java's records, the rule from source, the sim port

> **Bottom line** — *Pilot damage and consciousness: sizing, Java's rule, sim port* · kind `sim-port` · verdict `ported`
> **Q:** How much do pilot hits weigh in Java's Woodland mirrors, what is Java's exact rule, and does a sim port match?
> **A:** 1.5-2.7 RL pilot hits a game, mostly from falls. Ported and merged; with it every Woodland cell is within 2.2 sigma of Java and pilot hits within 15 % per side. Observation features left to the user.

Date: 2026-11-26 · Status: concluded 2026-11-26; **merged into master (`58e891a`) with Princess's candidate paths** after a third review round (third addendum: heat phase and mid-move stand-up after Java's `applyDamage`, the fall tolerance on the base roll and Java's odds table, the RL list's running roll, port 0, collectors on CRASH). First reading with both: every Woodland cell within 2.2 σ of the pooled Java cells, every pilot-hit cell-side within ±15 %; the Hunchback gap is Princess movement, not pilot rules; the Locust RL excess is the ejection after an ammo explosion. Earlier status: concluded 2026-11-26 for the sim side; second review round done (second addendum: no aim at a covered target, Java's base piloting roll everywhere, the game ends in the END phase; against the pooled Java cells 12 of 12 cell-sides within ±20 %) — **(a): ported; the sim's pilot hits per game are Java's in 11 of 12 cell-sides (±15 %, UrbanMech Princess +25 %, z +1.9), pilot / cockpit deaths match; the Preta cell's RL win share moves 13.1 → 16.9 (Java 19.0). Branch `pilot-damage` not merged; Java cross-validation written, waits for a bridge field; observation change is the user's decision**
Git: megamek-gym `1d3cb02` (branch base), branch `pilot-damage` head `a69cf84` (sim `abe1ef2`), megamek `041b16ef6c` (read only, not edited, no JVM run)

## Question

BACKLOG "Pilot damage and consciousness are not in the sim" (user decision 2026-11-26: port it).
The sim had no pilot hit, no consciousness roll, no unconscious mek and no pilot death. How big
is it per Woodland mirror cell in Java's stored records, what exactly are Java's rules (file:line,
including the order of the dice, since the sim replays Java's dice), what does the RL harness
change about them, and does a port reproduce Java's game-level numbers?

## Sizing from the stored Java records (no new collection)

Records: the outcome-parity Princess arm, Woodland mirrors, forced withdrawal off, scripted RL
policy. Game level on the stored games with per-game pilot fields at the time (Preta / Hunchback: the pooled 1,300 of
`2026-11-25-java-reference-cells.md`; the other four: `runs/outcome_parity/leg-rule-nowithdraw/`
150 + the physical-rate entry's 150, *not* the 1,000 of that entry's addendum — the 700 more games,
session scratchpad `pscore/javagrow/data/`, were left out by mistake; the second addendum recomputes
every comparison against the pooled cells). Per-round attribution on the games with per-observation
capture (`obs_cap`: 300 Preta / Hunchback, 150 others; session scratchpad `physx/java{,2}`).
Script: session scratchpad `pilot/size.py`.

| cell | games (rich) | pilot hits / game RL | Princess | games ended by pilot death RL / Princess % | unconscious at firing phases RL / Princess % |
|---|---|---|---|---|---|
| Trebuchet | 300 (150) | 2.64 ± 0.12 | 1.71 ± 0.10 | 1.0 / 0.0 | 1.2 / 3.9 |
| Preta | 1300 (300) | 2.60 ± 0.05 | 0.86 ± 0.04 | 3.3 / 2.0 | 3.5 / 1.9 |
| Hunchback | 1300 (300) | 2.00 ± 0.06 | 1.33 ± 0.05 | 0.9 / 0.2 | 1.3 / 3.1 |
| Locust | 300 (150) | 2.67 ± 0.10 | 0.61 ± 0.07 | 0.3 / 0.3 | 2.4 / 1.8 |
| Jenner | 300 (150) | 2.40 ± 0.12 | 1.02 ± 0.10 | 0.0 / 0.3 | 1.6 / 3.7 |
| UrbanMech | 300 (150) | 1.52 ± 0.10 | 0.69 ± 0.08 | 0.7 / 1.0 | 2.2 / 0.8 |

Pilot deaths decide the game the dead pilot's side loses (Preta: 43 RL losses, 26 RL wins of 1,300).

**By source** (rich records, pilot-hit increments per round attributed to what else happened in
that window: a failed piloting roll or a prone transition = fall, a drop of head armor + structure
between consecutive firing reports or a physical hit on the head = head). Hits mid-game, RL / Princess:

| cell | fall only | head only | both in the window | neither | final round (excluded) |
|---|---|---|---|---|---|
| Trebuchet | 72 / 31 | 52 / 51 | 23 / 29 | 6 / 17 | 237 / 140 |
| Preta | 412 / 106 | 64 / 44 | 41 / 14 | 26 / 27 | 193 / 82 |
| Hunchback | 140 / 148 | 23 / 29 | 21 / 17 | 7 / 6 | 368 / 210 |
| Locust | 196 / 30 | 27 / 24 | 42 / 7 | 4 / 1 | 126 / 16 |
| Jenner | 113 / 49 | 31 / 17 | 21 / 12 | 2 / 4 | 183 / 82 |
| UrbanMech | 89 / 39 | 18 / 9 | 13 / 4 | 2 / 1 | 80 / 59 |

Falls carry most mid-game hits (the RL side, which Princess kicks, most of all); head hits second.
The final round is not attributable: Java sets a doomed crew's hits to 6 (`Crew.setDoomed`,
Crew.java:749-758 — head destroyed, cockpit hit) and the final state is read after the kill.
No ammo explosion / heat / suffocation hit is identifiable in these cells (no attribution falls to
them; the records carry no per-source field).

**What an unconscious mek does and has done to it** (rich records, firing phases with the firing
report's `immobile` and no shutdown): it stands still (`MOVE_NONE`, prone in most cases) or was
knocked out by a fall in the move it had just made (`MOVE_RUN` / `WALK` / `JUMP`, prone); it never
makes a physical attack (0 in all cells); every kick at an unconscious RL unit hits (Preta 119 of
119, TN ≤ 0 mostly: −1 98×); its piloting rolls fail (Preta RL 58 of 60; the 2 passes are rolls
after a wake-up in the same observation window). Spells: mostly 1–2 firing phases, up to 17.

**Not in the records:** the dice of the pilot rolls (consciousness, the roll to avoid fall damage,
wake-up, ejection — `RollLog` has no entry for them), an unconscious flag per unit (only the firing
report's `immobile`), the source of a hit, the RL unit's crew state as the server sees it (the
observation is built from the RL client's copy, which `autoWakePilot` edits: below).

## Java's rule (megamek `041b16ef6c`, read from source)

Options as the harness runs them: `RLGameRunner.initializeServer` (RLGameRunner.java:909-935) sets
only round saves, paranoid autosave, ejected pilots flee, no fire start, no woods burn-down; every
other game option is the default (`GameOptions.java`, `BasicGameOptions.java:45-47`):
TacOps heat off, CASE pilot damage off (:230), skin-of-the-teeth and conditional ejection off
(:147, :151), toughness off (:332), skip-ineligible movement / firing **off**, physical **on**.
No SPA / edge on the harness's pilots.

**damageCrew** (TWGameManager.java:18296-18396): unless the crew is dead, ejected or doomed, hits +=
damage (`Crew.setHits` :635-642, dead at ≥ 6); at ≥ 6 the crew is doomed and the unit destroyed
("pilot death", :18359-18361), else `resolveCrewDamage`.
**resolveCrewDamage** (:18438-18516): nothing for a crew not active (unconscious / dead) or a unit
not targetable (destroyed / doomed, `Entity.isTargetable` Entity.java:2034-2042); else for each new
hit k a 2d6 against `Compute.getConsciousnessNumber(k)` (Compute.java:5478-5488: 2 / **3 / 5 / 7 /
10 / 11** for 0 / 1..5 hits); success: KO-this-round cleared; failure: unconscious, KO this round,
stop.
**Wake-up** (`resolveCrewWakeUp` :18523-18563): end phase, every unconscious pilot not KO this
round, 2d6 (:18537) against `Compute.getConsciousnessNumber(hits)` of its current hits (:18546). Order in the END phase
(TWPhasePreparationManager.java:193-216): `resolveHeat` (per mek: startup, shutdown, ammo,
life-support damage) … `checkForSuffocation` … `resolveCrewWakeUp`, entities in game order (the RL
unit first in the harness). KO-this-round cleared at `Entity.newRound` (Entity.java:7212).

Sources a supported unit can reach under these options:

| source | hits | where / order |
|---|---|---|
| head hit (any damage to the head: weapon, kick / punch, fall group) | 1 per damaged head location | `TWDamageManager.damageMek` `mods.isHeadHit` :723-725; applied after that hit's armor / structure and its critical rolls (`dealSpecialCritEffects` :1151, damageCrew :1154-1163). A hit that destroys the head dooms the crew first (:1052-1088), so no roll; a cockpit critical dooms it too (TWGameManager.java:20346-20366) |
| fall | 1 on a failed roll | `doEntityFall` → `checkPilotAvoidFallDamage` (:24697-24700, :24765-24822) after all fall damage: 2d6 (:24837) vs the *failed* roll — the roll as `resolvePilotingRolls` assembled it: base + the trigger + every other pending trigger's cumulative modifiers (addendum) — with automatic results removed (`removeAutos`, TargetRoll.java:298-314) + (levels − 1) if the fall is 2+ levels. Unconscious pilot: base roll `IMPOSSIBLE` (Entity.java:7884-7891), which survives removeAutos → the hit without a roll (:24827-24836). Auto-fail bases keep their pilot value: destroyed gyro skill + 6, both legs skill + 10, shut down this phase skill + 3; shut down earlier `IMPOSSIBLE` (Entity.java:7892-7947) |
| ammo explosion (crit or heat) | 2 | `explodeEquipment` :24240-24268, **before** the explosion damage (CASE pilot damage off; DIC / pain resistance not on these units). Then `damageMek(ammoExplosion)` auto-ejects a pilot with `isAutoEject` (no CASE, TWDamageManager.java:732-739) before allocating damage |
| ejection | (target − roll) // 2 if missed by 2+ | `ejectEntity` :28752-28838: piloting roll vs `getEjectModifiers` (:29249-29375): skill, +5 prone, +3 unconscious, +1 automatic, + head structure lost, landing hex behind (water −1, rough / rubble 0, woods +2 / +3, building + height, clear / off board −2), normal gravity / atmosphere / weather nothing. The unit is removed either way |
| heat with a life-support hit | 1 at 15–24, 2 at 25+ | HeatResolver.java:864-926, per mek after its shutdown and ammo rolls |
| suffocation | 1 | `checkForSuffocation` :17465-17483: depth 2+, or prone in depth 1, and a head life-support hit |

Not reachable: TacOps heat crew rolls (:927-957), EI / VDNI feedback, ProtoMek, nuclear, ejection
of the other kinds, pilot suicide.

**Unconscious = immobile** (`Entity.isImmobile` Entity.java:2091-2093): −4 to be hit (Princess's
`FireControl.java:373-375`, the server's to-hit); every step of a move illegal (`MoveStep.java:3146`)
so the server stands it still; cannot fire ("AttackerNotReady", `ComputeToHitIsImpossible.java:245`);
no physical attack (skip-ineligible-physical on); piloting rolls `IMPOSSIBLE`, no dice
(`resolvePilotingRolls` :17711-17741); startup roll auto-failed, shutdown at 14+ automatic, both
without dice (HeatResolver.java:604-608, 691-699); Princess evaluates such an enemy as moved
(`BasicPathRanker.evaluateAsMoved` :1300) and aims at it (Princess.java:1072-1105, 1623-1626: aimed
shots are allowed whenever the target is immobile). Pilot death: the unit is destroyed; both in one
phase: a draw (same as any mutual kill).

Found on the way, same code paths: the heat phase's shutdown branch runs only for a mek that was
running (`else if (heat >= 14 && !isShutDown())`, HeatResolver.java:590 / 675); the ammo roll at 19+
is made either way (:813); a standing mek that shuts down from heat rolls a "reactor shutdown"
piloting roll (+3) at once, before it counts as shut down (:680-688, :749-756); a shut-down mek fails
every piloting roll (Entity.java:7937-7947). The sim had all four wrong (extra shutdown roll after a
failed startup, no ammo roll after a restart, no reactor-shutdown roll, shut-down meks rolling).

## What the harness args do

`autoWakePilot` (RLGameRunner arg 16, Java default **false**; `MegaMekConfig.auto_wake_pilot`
default **true**, and `outcome_parity.py` / the collectors pass true): in
`RLBotClient.continueMovementFor` (RLBotClient.java:408-413) it sets the RL entity's crew conscious
**in the RL client's copy of the game** before enumerating legal moves. The server's entity is
untouched, so the server keeps the pilot unconscious: it compiles the submitted path to nothing
(MoveStep.java:3146), rolls no get-up, and the next entity update restores the client's flag. The
records show it: RL firing reports `immobile` with `MOVE_NONE` (Preta 75×) right after the client
was "woken". Net effect on the game: none — stock rules for both sides; the bridge still asks the
RL agent every round, with legal moves and an observation of a conscious pilot. `docs/java-bridge.md`
("Auto-wake ... prevents wasted training steps") describes the intent, not the effect.
`forceUnconsciousOnTurn` (arg 17, default 0 = off): a smoke-test hook that sets the client copy
unconscious on the N-th movement turn; client-side as well. Princess is unaffected by both.

## The port (branch `pilot-damage`, worktree only)

`megamek_gym/sim/crew.py` + hooks; sim-status rows "Pilot damage / consciousness" and
"Shutdown / startup". Unit state: `pilot_hits`, `unconscious`, `ko_this_round`, `crew_dead`,
`crew_killed` (doomed), `crew_ejected`, `cockpit_hits`, `crew_log`; `Unit.immobile` (property),
`crew_active`; `to_obs_dict` adds `crit_state.pilot_hits` / `cockpit_hits` (Java's keys) and
sim-only `crew_unconscious` / `crew_dead` — none read by `observation.py` (test: the flattened
vector is unchanged). Dice in Java's order at each source above; wake-up and suffocation in an end
phase after the heat (`Game._resolve_end_phase`). Effects: stand-still only (`enumerate_moves`), no
fire plan / declaration, no physical attack, −4 (existing `immobile` hook), `_roll_psr` /
`base_piloting_target` `IMPOSSIBLE`; Princess: an unconscious opponent does not move, an unconscious
RL unit is scored as moved; `princess_physical` reads `crew_unconscious`; `reach` / `reply` /
`pred_reply` treat it like a shutdown. `Game.clone` deep-copies units (fields carried). Round-log
snapshots carry the state.

**Env with an unconscious RL unit:** Java's bridge still asks (client-side auto-wake: full legal
moves, conscious-looking observation) and the server ignores the move. The sim env asks every round
too, with the one legal move Java's own enumeration gives an immobile mek (stand still) — the game
is identical, the agent is not offered moves that do nothing. This differs from the Java bridge's
*interface* (not its game); `test_pilot_damage.py::TestEnv`.

**Not ported:** Princess's aimed shots at an immobile target (an older gap, sim-status "Fire
control"; now reached at every unconscious firing phase, ~1–4 % of them); the bridge-collapse fall's
own roll (uses the base target; no supported board collapses a bridge under a mek that fits it).

## Prediction and decision rule (fixed before the sim run)

Sim-only rerun of the six cells (the outcome-parity Princess arm, 1,000 seeds each, branch head),
against the Java numbers above. Per cell and side:

- **Port reproduces Java (a)**: pilot hits per game within ±20 % of Java in all 12 cell-sides, the
  RL pilot-death share within ±2 points in all six cells.
- **(b)** a cell-side outside: named, with the candidate (the known fall / prone-time gaps —
  BACKLOG "rounds spent prone", "piloting-roll targets per trigger" — or a rule error found here).

Prediction: (a) in ≥ 10 of 12 cell-sides (falls drive most hits, and the sim's fall counts are within
~10 % of Java's except on the RL side of the Preta cell, +8 %); RL pilot deaths within 2 points
everywhere. The win-share effect is not predicted per cell (mixed sign).

## Results

Sim-only rerun, the outcome-parity Princess arm, 1,000 seeds per cell, branch `pilot-damage` at
`1965a52` (sim = `abe1ef2`), and the branch base `1d3cb02` on the same seeds (clean worktrees,
session scratchpad `pilot/sim1000.jsonl`, `pilot/base1000.jsonl`, script `pilot/simsize.py`), against
the Java games of the sizing table.

| cell | pilot hits / game RL: sim vs Java | Princess: sim vs Java | RL win %: base → port (Java) | z vs Java base → port |
|---|---|---|---|---|
| Trebuchet | 2.49 ± 0.07 vs 2.64 (−6 %, z −1.1) | 1.87 ± 0.06 vs 1.71 (+9 %, z +1.3) | 36.6 → 39.3 (34.7) | +0.6 → +1.5 |
| Preta | 2.72 ± 0.06 vs 2.60 (+4 %, z +1.4) | 0.75 ± 0.04 vs 0.86 (−13 %, z −1.8) | **13.1 → 16.9** (19.0) | **−3.9 → −1.3** |
| Hunchback | 2.04 ± 0.07 vs 2.00 (+2 %, z +0.5) | 1.14 ± 0.06 vs 1.33 (−15 %, z −2.6) | 32.0 → 29.3 (34.6) | −1.3 → −2.7 |
| Locust | 2.71 ± 0.07 vs 2.67 (+2 %) | 0.63 ± 0.04 vs 0.61 (+3 %) | 10.7 → 11.6 (12.0) | −0.6 → −0.2 |
| Jenner | 2.42 ± 0.07 vs 2.40 (+1 %) | 0.89 ± 0.05 vs 1.02 (−12 %, z −1.1) | 20.1 → 20.6 (21.7) | −0.6 → −0.4 |
| UrbanMech | 1.48 ± 0.06 vs 1.52 (−2 %) | 0.85 ± 0.05 vs 0.69 (**+25 %**, z +1.9) | 25.7 → 26.9 (25.7) | 0.0 → +0.4 |

**Deaths, and a correction to the sizing table.** Java's `pilot` ending (`outcome_parity.end_cause`:
`crew_dead` with `cockpit_hits == 0`) holds most cockpit kills too: Java records have 4 `cockpit`
endings in 7,600 unit-games, the sim 51 in 12,000; and many Java `pilot` deaths come with ≤ 3 hits before the
final round (Preta RL 26 of 43). Cause (verified from source in the addendum): the bridge's
`cockpit_hits` counts *destroyed* slots (`getBadCriticalSlots`, ObservationBuilder.java:672-673),
and a slot hit in the game's last phase is only *hit* (`Entity.applyDamage` turns hit → destroyed
when a phase ends, Entity.java:7394-7410). So the "pilot death" column of the sizing table is
"pilot or cockpit". Compared that way, per unit-game: Preta 2.7 % vs sim 2.7 % (pilot 29 + cockpit
24 of 2,000), Trebuchet 0.5 vs 0.6, Hunchback 0.7 vs 0.3, UrbanMech 0.8 vs 1.3, Locust / Jenner
0.2–0.3 vs 0.1. Genuine pilot deaths (≥ 4 hits before the last round) in Java's Preta cell: RL 1.3
%, Princess 0.8 %.

**Decision rule: (a).** Pilot hits within ±20 % in 11 of 12 cell-sides (prediction: ≥ 10); the one
outside is the UrbanMech's Princess (+25 %, z +1.9: within sampling, no source found); RL death
shares within 2 points in all six. The Hunchback Princess side's −15 % (z −2.6) is inside the band
but the largest z; Princess's falls are the main source there (148 of 200 attributable mid-game
hits), so it points at the known fall / prone-time rows, not a pilot rule.

**Effect on the cells.** The Preta cell's RL win share rises 3.8 points (13.1 → 16.9; vs Java −3.9 σ
→ −1.3 σ): which side of the rule carries it is not isolated (no per-mechanism arm); the rest of that cell's gap is the Princess-movement residual
of `2026-11-26-preta-cell-split.md`. The Hunchback cell moves away from Java (32.0 → 29.3, z −1.3 →
−2.7), the Trebuchet slightly away (+0.6 → +1.5); the others move < 1.2 points. Same seeds, but the
games diverge from the first pilot roll, so the base → port differences are not paired (each ~±2 SE).

**Dice order.** Every pilot roll consumes Java's dice where Java does (crew.py docstring and the
source table above). The pinned no-JVM sequences that cross a fall or an explosion were extended by
those dice (`test_get_up_roll.py`, `test_psr_falls.py`, `test_leg_loss.py`,
`test_jump_landing_psr.py`, `test_ammo_rules.py`), and `test_reply.py`'s known misses re-pinned
(Woodland 22 → 27, Desert Mountain 25 → 26: the pilot dice change the seeded games). `test_bc.py`'s
replay check now compares its NaN-padded candidate arrays with `equal_nan` (a decision with fewer
candidates than the rest appeared; not traced to which).

**Suites:** unit suite on the branch (`abe1ef2` + the reply re-pin): 1,549 passed, 3 failed
(`test_ammo_rules.py` ×2: a stub rng without `randint`; `test_bc.py` replay: NaN-padded arrays),
both fixed in `1965a52` and their files re-run (29 / 25 passed). The suite's first run, without `../megamek` in the worktree, is void
(102 board-file errors). No integration / validation suite (no JVM).

## Conclusion

The sim now has Java's pilot rules: hits from head hits, falls (the avoid roll), ammo explosions
(and the ejection roll), life-support heat and suffocation, the consciousness roll per hit, death
at six, the wake-up roll, and an unconscious mek that stands still, cannot attack, is hit at −4 and
fails every piloting roll. Four heat-phase errors on the same path are fixed with it. At game level
the sim's pilot hits are Java's, and the Preta cell closes most of its gap. What Java's harness
does is stock: `autoWakePilot` only edits the RL client's copy. Before merging: the user's
observation decision (below), and ideally the bridge field so that the Java replays run.

## Next steps

- Bridge `roll_log.crew_rolls` / `crew_damage` + server-side crew injection, then run
  `test_val_pilot.py` and the extended replays (BACKLOG row).
- Fire-exchange replay: queue the head hits' consciousness dice (after the bridge row).
- `outcome_parity.end_cause`: tell cockpit kills from pilot deaths in Java's records (read the
  roll log's crits of the last observation, or a bridge `cockpit_hit` flag), then re-read the
  endings tables (BACKLOG row).
- Princess's aimed shots at an immobile target (existing row): now reached at every unconscious
  firing phase.
- Found, not fixed: after a mid-move water fall the sim's recovery stand-up does not fall on a
  failed roll (`game_movement._resolve_movement_psrs`, Java falls; BACKLOG row).

## Observation options (proposal for the user; nothing implemented)

What the agent sees is the user's decision; the port changes no feature (the flattened observation
is byte-identical with pilot hits set, `test_pilot_damage.py::TestEnv`).

- **What Java's observation already carries.** Per unit `crit_state.pilot_hits`
  (`ObservationBuilder.writeCritState`, ObservationBuilder.java:713-716), own and enemy alike; the
  final units of a terminal observation also `crew_dead` / `crew_ejected` (:494-501). No
  consciousness field per unit: only the firing report's `immobile` (RLBotClient.java:778,
  ObservationBuilder.java:954-955), which is shutdown *or* unconscious and comes one round late, and
  for the RL unit's own movement observation the client copy is auto-woken (above), so a Java-side
  flag must be read from the server's state (firing report) to be true. `megamek_gym/observation.py`
  reads none of these (unit block: position, facing, MP, heat, prone, armor / structure per
  location, weapons destroyed, cover, elevation, engine / gyro / sensor hits; `_encode_unit`
  :305-391). The sim's `to_obs_dict` now carries `crit_state.pilot_hits` (Java's key) and sim-only
  `crew_unconscious`.
- **What the rules make public.** In MegaMek every client sees every unit's crew hits and
  knock-out (`PilotToolTip`, PilotToolTip.java:178-183, on any unit's hex tooltip,
  HexTooltip.java:450, via `Crew.getStatusDesc` Crew.java:1090-1104: "N hits (KO)"); without double
  blind (off in the harness) nothing hides them, and on the tabletop the record sheets are open.
  An unconscious pilot is also visible in play (the mek does nothing, −4 to hit it). So pilot hits
  and consciousness for both sides are information that exists against any opponent: the design
  rule allows them.
- **Options** (each changes the observation shape, which invalidates every existing checkpoint, so
  it should land with the port, before the next retrain):
  1. *Two scalars per unit block* (recommended): `pilot_hits / 6` and `unconscious` (0/1) appended to
     each `_encode_unit` block, RL unit and every enemy slot (`UNIT_FEATURES` 60 → 62; the base
     block grows by 2 × (1 + `MAX_OPPONENTS`) = 6 features). Cheapest, readable by the critic and the
     policy head; the agent can learn "the enemy is out: close and kick" and "my pilot has 4 hits:
     avoid falls".
  2. *As option 1 plus `ko_this_round`* or the next wake-up target (`consciousness_number(hits)`
     / 12): makes the chance the enemy wakes this round explicit; derivable from hits, so mostly
     redundant.
  3. *A spatial plane*: the enemy's `unconscious` (or hits / 6) painted on its hex in the CNN board
     channels (+1 or +2 channels). Fits the CNN path but spends a whole plane on a per-unit scalar;
     worth it only if per-destination interactions (e.g. "a kick from this hex on a KO'd enemy")
     need it, which the per-destination channels do not express today.

  Recommendation: option 1, decided before the retrain that follows the merge; the user may also
  keep the observation as is (the port alone already gives the right game).

## Java cross-validation (written, not run: no JVM, `../megamek` not touched)

**What Java logs today:** nothing of the crew dice. `RollLog` records weapon attacks, hit
locations, crits, PSRs (with `fall_facing`), heat checks, initiative and physical attacks only
(RollLog.java:53-185); the consciousness, fall-avoid, wake-up and ejection rolls consume Java's
dice silently. So every validator that rebuilds Java's dice from the roll log — not a raw stream —
loses alignment at the first pilot roll once the sim makes it: `test_val_get_up.py`,
`test_val_leg_loss.py::test_getting_up_target_and_replay` (falls) and the fire-exchange replay
(`tests/sim_validation/fire_exchange.py`, head hits: its `_Dice` reports "the sim rolled a die Java
has no record of").

**Bridge change needed (exact):**

1. `RollLog` (megamek `client/bot/rl/RollLog.java`): a record
   `CrewRollOutcome(int entityId, String kind, int hit, int target, int roll, boolean passed)` with
   `recordCrewRoll(...)`, and `CrewDamageOutcome(int entityId, int hits, int total)` with
   `recordCrewDamage(...)`; both in the `clear()` / getter set. Calls, each guarded by
   `RollLog.isEnabled()`:
   - `TWGameManager.resolveCrewDamage`, after `Compute.rollD6(2)` (:18465): kind `consciousness`,
     `hit` = the loop's `hit`, target `rollTarget`, the roll value, `rollValue >= rollTarget`;
   - `resolveCrewWakeUp` (:18537): kind `wake_up`, hit = current hits;
   - `resolvePilotDamageFromFall`: the `IMPOSSIBLE` branch (:24826-24835) kind
     `fall_avoid`, roll −1, passed false; the rolled branch (:24837) target `roll.getValue()`;
   - `ejectEntity` after `rollPilotingSkill()` (:28803): kind `eject`;
   - `damageCrew` after `crew.setHits` (:18310): `recordCrewDamage(en.getId(), damage, hits)`.
2. `ObservationBuilder.writeRollLog`: serialize them as `roll_log.crew_rolls` (`entity_id`, `kind`,
   `hit`, `target`, `roll`, `passed`) and `roll_log.crew_damage` (`entity_id`, `hits`, `total`), in
   recording order, cleared like the rest.
3. `inject_state` keys `crew_hits` (int) and `crew_unconscious` (bool), applied to the **server's**
   entity for any owner (a `serverCrewInjector` hook installed by `RLGameRunner`, like
   `serverLocationDestroyer`, RLBotClient.java:205-215): `crew.setHits(n, 0)`,
   `crew.setUnconscious(b)`, `crew.setKoThisRound(false)`; the client copy the same, and no entity
   update from the client afterwards. (The client-side `forceUnconsciousOnTurn` hook cannot be used:
   the server never sees it.)
4. Optional: per-unit `crew_unconscious` from the server's view in the firing report state next to
   `immobile` (RLBotClient.java:778), so that a shut-down *and* unconscious mek is told apart.

**Tests written for it (branch `pilot-damage`, collected, not run):**

- `tests/test_val_pilot.py`: `TestCrewRollRecords` — on `get_up_trace`, `water_fall_trace`,
  `melee_trace`, `roll_log_trace`, `legged_prone_trace`, `legged_standing_trace`: every
  consciousness record's target is `consciousness_number(hit)`, every wake-up's the number of the
  pilot's hits, every fall-avoid record follows a failed PSR of the same unit with that PSR's
  target (−1 / failed when the PSR was `IMPOSSIBLE`), pass iff roll ≥ target, and each
  `crew_damage` total = previous hits + hits. `TestUnconsciousRlUnit` (`pilot_ko_rl_trace`: the RL
  Trebuchet injected unconscious with 2 hits next to the real Princess, who keeps her weapons: the fixture never asked to disarm her, and `melee_trace`'s `weapons_destroyed` for her unit was dropped by the bridge until 2026-11-26, addendum): firing reports
  `immobile`, `MOVE_NONE`; every kick's to-hit number = `compute_kick_tn` with the immobile target;
  its PSRs roll −1 and fail; its fall-avoid is automatic; at least one wake-up roll.
  `TestUnconsciousPrincess` (`pilot_ko_princess_trace`: Princess's Trebuchet injected out with 1
  hit): she does not move, fire or kick while out; the RL unit's to-hit numbers at her =
  `compute_to_hit` with −4 (this is where Java's aimed shots would show, as a different number or a
  −1 location); her wake-up target. All exact, no tolerances.
- `test_val_get_up.py` and `test_val_leg_loss.py` replays now append the fall-avoid (+ consciousness)
  dice from `crew_rolls` after each fall's location dice and assert the sim's pilot hits equal
  Java's (helpers in `tests/sim_validation/crew_rolls.py`); `reconstruct_unit` reads `pilot_hits`.
- **Not written:** the fire-exchange replay (`fire_exchange.py`) needs the consciousness dice of
  each head hit queued after that hit's critical records (and the pilot hits compared in its final
  state); its `_Dice` currently flags them as unrecorded. The decision-state replay
  (`test_val_decision_state.py`) and `outcome_parity.py` need no change (no dice replay; the latter
  already reads `pilot_hits`).

**What I need to run it:** the four bridge changes above in `../megamek` (or permission to make
them), a recompile, then `pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_pilot.py
tests/test_val_get_up.py tests/test_val_leg_loss.py` on a port range away from the other agent's.


## Addendum (2026-11-26): review fixes and the Java validation run

An independent review and the first run of the Java validation against the bridge (megamek
branch `pilot-bridge`; 156 passed, 3 failed) found rule differences. Fixed on branch
`pilot-damage` (megamek-gym `44a862e`, `667f215`, `ee4bcaf`, `6019655`; bridge `a8b6100c77`,
`f0a812d15a`, logging / test hooks only). Lines are megamek `041b16ef6c`.

1. **The fall's avoid roll is Java's assembled roll.** `resolvePilotingRolls` (TWGameManager.java:
   17520-17858) builds every pending roll before rolling: base + the trigger's modifiers + every other
   pending trigger's cumulative modifiers (:17679-17706; all supported triggers are cumulative, the
   `TargetRollModifier` default). An automatic trigger ("leg destroyed" = AUTOMATIC_FAIL + 5,
   Mek.java:5431-5435; "gyro destroyed" = AUTOMATIC_FAIL + 1, :21734-21742) makes every roll that
   carries it automatic; the first failure falls with that roll and `checkPilotAvoidFallDamage`
   strips only the automatic markers (`removeAutos`). An automatic *base* falls with the base alone
   (:17712-17742). The sim fell back to the base target for automatic triggers and rolled each trigger
   at base + its own modifier; now `game_psr.assemble_pending_psrs`. Java traces: `legged_standing_trace`
   round 2 (avoid 15 = 5 + 5 earlier leg + 5; sim was 10), `roll_log_trace` ("hip actuator hit"
   automatic, avoid 12; sim was 5). Also: 20+ damage is +1 however much (the per-20 modifier is the
   TacOps option, off; :17176-17183). The bridge's PSR records now carry the assembled modifiers, so
   `test_val_pilot.py` checks the sim's rule on Java's triggers. Pinned without a JVM in
   `test_pilot_damage.py::TestFall`. The previous pin `test_automatic_falls_keep_the_pilot_value`
   asserted the wrong fallback (base target for an automatic trigger); replaced.
2. **A mek destroyed by damage abandons its crew.** The harness turns on "ejected pilots flee", so
   `shouldAutoEjectOnDestruction` (:25252) holds and `abandonEntity` (:29430, `setEjected` at its end)
   runs after a center-torso kill (TWDamageManager.java:1088-1089) or an engine kill (:20410-20413,
   TWDamageManager.java:1189; breaches :23460 / :23493); later pilot damage in the phase, a cockpit hit
   or a head hit does nothing and rolls no dice (`damageCrew`, `Crew.setHits` / `setDoomed` ignore an
   ejected crew). A doomed crew (head destroyed, cockpit hit) is not abandoned; `Crew.setDoomed` sets
   its hits to 6 (Crew.java:749-758). An ammo explosion that destroys the head or the center torso dooms
   the crew (TWDamageManager.java:1081-1085). Java trace: `exchange_glass_trebuchet` round 1 (both
   Trebuchets lose the center torso, then take head hits Java records as not applied).
   **Endings:** the cockpit-vs-pilot question of the Results section is settled from source: a unit
   destroyed in a phase is removed by `resetEntityPhase` after `newPhase` (doomed → dead) and before
   `applyDamage` (TWGameManager.java:1070-1112), so its cockpit slot stays "hit" and crit_state
   `cockpit_hits` (destroyed slots) reads 0. The bridge's final units now carry `cockpit_hit`;
   `outcome_parity.end_cause` uses it and compares pilot and cockpit as one class against records
   without it (all stored ones).
3. **Princess's aimed shots at an immobile mek** (shut down or an unconscious pilot;
   Princess.java:1054-1137): every plan shot that can aim (`Compute.allowAimedShotWith` IMMOBILE: no
   SRM / LRM) with to-hit ≤ 12 aims at `calculateAimedShotLocation` (no head for a mek shooter:
   big-gun arm, RT / LT, CT, RL / LL, least armor first); to-hit unchanged (the −4 only,
   Compute.java:1288-1306); the location roll is 2d6 first, 6–8 the aimed location (no further die,
   recorded as roll −1), else the normal roll (Mek.java:1995-2005). The RL unit never aims: its fire goes
   through `PrincessFireProxy.computeFiringActions` (PrincessFireProxy.java:107-133), which returns the
   plan's actions without the aiming step — why the RL unit did not aim in `pilot_ko_princess_trace`.
   A dual-bot replay's opponent does not aim either (`Game.opponent_aims`). Java: each aimed record of
   `aimed_shot_trace` and `pilot_ko_rl_trace` is at the sim's location (3 in the validation run's
   `pilot_ko_rl_trace`).
4. **Heat ammo roll without an explosive bin:** Java rolls 2d6 at 19+ before `explodeAmmoFromHeat`
   looks for a bin (HeatResolver.java:814-854); the sim rolled only with a bin. Java fixture
   `dry_hot_trace` (a prone Hunchback at heat 50 with both bins dry); `inject_state` now applies
   `weapons_destroyed` / `heat` to a Princess-owned unit through the server and refuses (reports in
   `inject_rejected`) the keys only the owner can apply. **Fixture note:** `melee_trace`'s
   `weapons_destroyed` for Princess's unit had been dropped silently, so she was armed in every
   `melee_trace` so far; now she is disarmed as the fixture intends. `pilot_ko_rl_trace` never disarmed
   her (the Java validation section above said "disarmed"; corrected).
5. **Princess games are not reproducible even seeded**: `RankedPath.compareTo` breaks ties on
   `hashCode() > 0` (RankedPath.java:107), and `RankedPath.hashCode` hashes the `MovePath`
   (MovePath.java:2050-2057), whose `MoveStep`s have identity hash codes and whose step-type
   `HashSet` sums `Enum.hashCode` (identity). The floored Princess fixtures now play seeded games on a
   fixed sequence until the trace meets the test's floor (≤ 6, failing with every seed's shortfall;
   `tests/sim_validation/coverage.py`). `MegaMekEnv` passes `rng_seed` to the JVM (branch fix).

**Corrections to the text above:** the wake-up roll is at :18537 against
`getConsciousnessNumber(hits)` (:18546); `checkPilotAvoidFallDamage` starts at :24765 and the rolled
branch of `resolvePilotDamageFromFall` is :24837.

**Suites** (branch `6019655` / `ee4bcaf`, bridge `f0a812d15a`, logs in the session scratchpad
`pilot-fix/logs/`): unit 1,575 passed; integration 17 passed; validation 159 passed, 1 failed —
`TestHeatAmmoRollWithoutBins`, a test error (a dual-bot injection lands on the owner's own turn, so the
first observation can still show full bins), fixed in `6019655` and that test re-run alone (passed).

**Sim-only reading after the fixes** (1,000 games per cell, same protocol and seeds as Results;
"before" = the port at `1965a52`, script session scratchpad `pilot-fix/compare.py`):

| cell | RL win %: before → after (Java) | z before → after | pilot hits RL: before → after (Java) | Princess | pilot+cockpit endings RL % b → a (J) | Princess % |
|---|---|---|---|---|---|---|
| trebuchet | 39.3 → 39.7 (34.7) | +1.5 → +1.6 | 2.49 → 2.52 (2.64, z -0.9) | 1.87 → 1.87 (1.71, z +1.3) | 0.6 → 0.3 (1.0) | 0.6 → 0.8 (0.0) |
| preta | 16.9 → 16.2 (19.0) | -1.3 → -1.8 | 2.72 → 2.80 (2.60, z +2.5) | 0.75 → 0.72 (0.86, z -2.3) | 3.7 → 3.3 (3.3) | 1.6 → 1.7 (2.0) |
| hunchback | 29.3 → 29.7 (34.6) | -2.7 → -2.5 | 2.04 → 2.10 (2.00, z +1.1) | 1.14 → 1.17 (1.33, z -2.1) | 0.3 → 0.4 (1.1) | 0.3 → 0.4 (0.3) |
| locust | 11.6 → 11.9 (12.0) | -0.2 → -0.0 | 2.71 → 2.96 (2.67, z +2.4) | 0.63 → 0.61 (0.61, z +0.1) | 0.2 → 0.4 (0.3) | 0.0 → 0.2 (0.3) |
| jenner | 20.6 → 21.0 (21.7) | -0.4 → -0.2 | 2.42 → 2.55 (2.40, z +1.1) | 0.89 → 0.90 (1.02, z -1.0) | 0.1 → 0.1 (0.0) | 0.1 → 0.2 (0.3) |
| urbanmech | 26.9 → 26.4 (25.7) | +0.4 → +0.3 | 1.48 → 1.56 (1.52, z +0.4) | 0.85 → 0.86 (0.69, z +1.9) | 1.1 → 1.0 (0.7) | 1.5 → 1.6 (1.0) |

Every cell-side stays within ±20 % of Java's pilot hits (decision rule (a) unchanged). The RL side
takes a little more (avoid rolls after automatic falls and multi-trigger phases are now harder;
Princess aims at a knocked-out RL unit): Locust +11 % (z +2.4), Preta +8 % (z +2.5). Win shares move
≤ 0.7 points (within sampling); pilot-or-cockpit endings unchanged within sampling.


## Second addendum (2026-11-26): second review round

A second independent review (items below), each checked in Java source (megamek branch
`pilot-bridge`, lines of that worktree, ≈ +40–56 on `041b16ef6c`), fixed on branch `pilot-damage`
(megamek-gym `6dd4162`, bridge `8de56c5e1f`, logging only) and pinned twice: a no-JVM test that
fixes the dice consumed, and a Java trace through the sim's live path.

1. **No aimed shot at a target with partial cover.** `Princess.checkForEnhancedTargeting`
   (Princess.java:1586-1640) returns false for `cover != LosEffects.COVER_NONE` unless
   `allowCoverEnhancedTargeting` (default false, `resetEnhancedTargeting` :1457-1478); the cover is
   that of the plan's first shot's real to-hit (FireControl `buildWeaponFireInfo(..., false)`
   :1901), which `ComputeTerrainMods` sets whenever the target has partial cover, intervening
   terrain or depth-1 water (:167-195) — the sim's `firing.target_has_partial_cover`, the cases
   in which the to-hit has the modifier. Every other condition there holds in every sim game
   (enhanced targeting on, mek shooter and target, not ejected crew, no targeting computer, called
   shots off). `firing.declare_fire` now aims only `if not volley.cover`. Bridge: every
   `hit_locations` record carries `aimed_location` / `aim_roll` (the aimed-shot branch of
   `Mek.innerRollHitLocationImpl`), so the decision is visible on every hit, not only the 6–8
   ones. Java: `test_val_pilot.py::TestAimDecisions` — per Princess hit, Java aimed iff the sim
   aims (both directions), the location equal, the partial-cover table iff the sim gives cover,
   the RL unit never aims; new `aim_cover_water_trace` (an unconscious RL unit in depth-1 water on
   BattleForce 2: 3–6 aimable hits per game at it, none aimed, in Java and the sim), with
   `aimed_shot_trace` / `pilot_ko_rl_trace` for the aimed direction. No-JVM: `test_aimed_shots.py`
   (the review's (3,7) / (0,6) reproduction, water, two aimed shots each with its own aim die,
   laser + SRM, rear armor; the second-dice case now asserts CT and no critical).
2. **The base piloting roll.** Java's `Entity.getBasePilotingRoll` (Entity.java:7874-8003) counts
   *destroyed* slots for its +3 gyro (`Mek.addEntityBonuses` :3411-3437, once for a standard gyro),
   +2 hip and +1 per upper leg / lower leg / foot actuator (`BipedMek.addEntityBonuses` :315-348,
   `getBadCriticalSlots` Entity.java:5599-5601: destroyed, breached or missing); a slot hit this
   phase is only *hit* until `Entity.applyDamage` (:7394-7410) at the phase's end, so it counts in
   its trigger only. The destroyed-gyro automatic failure counts *hit* slots
   (`Mek.isGyroDestroyed` → `getGyroHits` = `getHitCriticalSlots`, Mek.java:5818-5830): at once.
   Found in the Java run: a leg blown off this phase has its slots *missing* at once, so its hip
   adds +2 although the leg is not yet "bad" (`isLocationBad` waits for the phase). Sprint +2
   (`addConditionBonuses` :8013-8015). Quirks need the StratOps quirks option (off,
   `Entity.hasQuirk` :13838-13841): the Locust's cramped cockpit adds nothing. The terrain term
   (`addPilotingModifierForTerrain`, `Terrain.applyPilotingModifier`) is 0 on every sim terrain
   (collapse rubble is level ≤ 4: 0). The sim had two bases: `psr_base_target` (+1 per gyro hit,
   +2 hip, no actuators) for the end-of-phase and movement rolls and `Unit.base_piloting_target`
   (Java's terms, current-phase damage included) elsewhere. Now one function,
   `Unit.base_piloting_target`, with `gyro_hits_this_phase` / `hip_hit_this_phase` /
   `leg_actuator_hits_this_phase` / `blown_off_this_phase` cleared by `apply_damage_marks` (Java's
   `applyDamage`), read by every roll (`psr_base_target`, `piloting_target`, stand-up, landing,
   the pathfinder, Princess's kick-fall estimate, the fall-avoid fallback). The review's probes on a
   piloting-5 Hunchback now give Java's numbers: hip hit + 20+ damage 8, first gyro hit + 20+ 9,
   hip hit + the leg destroyed avoid 12, earlier gyro hit + 20+ 9 (`test_pilot_damage.py::
   TestPilotingBase`, through `_apply_critical_choice` → `_resolve_pending_psrs` on replayed
   dice). Also the BACKLOG row's item (2): the mid-move water-entry roll is base + −1 / 0 / +1 by
   depth (`Entity.checkWaterMove` :8623-8633), not the base alone. Java: the fire-exchange replay
   now compares the end-of-phase piloting rolls on the live path (the sim applies the phase's
   criticals on Java's dice; its own queued triggers and its base at that moment against Java's
   assembled records: base, trigger values, every roll's target, the number of rolls),
   `test_val_fire_exchange.py::TestPilotingRolls` over 18 duels, 7 of them new (no leg / CT armor;
   seeds chosen from 24 duels, all of which compared without a difference after the fix): gyro hit,
   gyro destroyed (automatic base), hip, leg actuators, leg destroyed and blown off, 20+ damage,
   two or more triggers, earlier phases' gyro and actuator slots in the base. Before the
   blown-off fix one duel differed (base 5 vs Java 7). `TestWaterEntryTarget` (new
   `water_entry_trace`). The injected `crit_state` cannot serve here: it is applied to the RL
   client's copy only (re-applied before each observation, `applyPersistentCritInjections`); the
   server never has those slots, so Java's base never shows them.
3. **The game ends in the END phase.** Java checks victory only there (TWPhaseEndManager END:
   `resetEntityPhase`, `victory()`, :277-290; the harness ends the episode on the VICTORY phase,
   RLGameRunner `gamePhaseChange` → `notifyGameOver`; `RewardCalculator.computeEpisodeReward`
   reads the units left in the game). After a kill in the firing or physical phase the survivors
   play the rest of the round. The sim returned at once; now it plays the physical phase (nothing
   to attack; the damage marks are applied as Java's `applyDamage`), the heat phase and the end
   phase before deciding, so a hot killer that blows up is a draw. Java: `TestGameEndPhase`
   (`hot_kill_trace`: a Hunchback at heat 20 kills in round 1's firing phase; the terminal
   observation carries its heat phase, a shutdown roll that fails and the reactor-shutdown piloting
   roll, all after the kill). No-JVM: `TestGameEnd` (a hot killer's ammo explosion → DRAW; a cool
   one wins after the heat phase). **Not ported: kills in the movement phase** (a fall). Java then
   still moves the other side — Princess with no enemy in sight ranks paths differently
   (`BasicPathRanker` :1166-1181, board-centre / exploration terms) and the bridge asks the RL agent
   for a move with no enemy — before the firing, physical, heat and end phases. That needs the
   no-enemy ranking and an extra env decision; frequency below.
4. **Princess's movement-phase estimate against an immobile enemy: no change needed.** The −4 of
   `FireControl.guessToHitModifierHelperForAnyAttack` (:373-375) enters only guessed to-hits;
   the harness's `RLPrincess.useQuickDamageEstimate()` is true (RLPrincess.java:82-84, stock
   Princess false), so her fire estimate is `getMaxDamageAtRange × 0.42` with no to-hit at all
   (BasicPathRanker :400-405, :480-486). The kick guesses: her own kick's target is the dummy
   `EntityState(Targetable)` (immobile = true whatever the enemy is, EntityState.java:70-85,
   PhysicalInfo :172-176) — already −4 in `princess_physical`; the enemy's kick at her has her path
   state as target and no check of the kicker's consciousness (`guessToHitModifierPhysical`
   :473-560: prone / hip / elevation / arc only), so a knocked-out RL unit keeps its kick threat —
   as `princess_physical.physical_context` already does. Pinned: `test_princess_physical.py::
   TestImmobileEnemy` (every path's score equal with the enemy conscious or not).
5. **Heat phase of a destroyed unit:** `HeatResolver.resolveHeat` skips a destroyed / doomed mek or
   crew (HeatResolver.java:332-335). `_resolve_heat` now skips destroyed units (1 v 2: a destroyed
   opponent at 19+ spent 2d6). `TestHeat::test_destroyed_opponent_rolls_nothing_in_the_heat_phase`.
6. **Tests tightened:** the aimed second-dice case (CT, no critical), dice consumed in
   `test_every_pending_trigger_adds_its_value` / `test_automatic_base_falls_with_the_base_alone`,
   a prone unit with pending triggers rolls nothing, the bridge-collapse pin restored
   (`test_fall_without_a_roll_uses_the_base`: `fall_avoid_target(w, None)` = the base, +3 gyro, +5
   leg, automatic gyro +6), a floor of one aimed record that hit its location in
   `TestUnconsciousRlUnit` (through the coverage loop: `coverage.pilot_ko_rl`).

**Pooled Java reference.** The sizing table and the first addendum used 300 games for the
Trebuchet, Locust, Jenner and UrbanMech cells; the reference is 1,000 (the 700 of the
java-reference-cells addendum, session scratchpad `pscore/javagrow/data/R__<unit>.jsonl`, have the
same per-game fields). Every reading of this entry against the pooled cells (script session
scratchpad `pilot-fix2/pooled_table.py`; base = branch base `1d3cb02`, port = `1965a52`, fix1 =
`6019655`, fix2 = `6dd4162`, same 1,000 seeds per cell):

| cell | Java (n) | base | port | fix1 | fix2 |
|---|---|---|---|---|---|
| Trebuchet | 38.3 (1,000) | 36.6 (−0.8) | 39.3 (+0.5) | 39.7 (+0.6) | 39.8 (+0.7) |
| Preta | 19.0 (1,300) | 13.1 (−3.9) | 16.9 (−1.3) | 16.2 (−1.8) | 16.1 (−1.8) |
| Hunchback | 34.6 (1,300) | 32.0 (−1.3) | 29.3 (−2.7) | 29.7 (−2.5) | 29.4 (−2.7) |
| Locust | 12.0 (1,000) | 10.7 (−0.9) | 11.6 (−0.3) | 11.9 (−0.1) | 11.3 (−0.5) |
| Jenner | 22.0 (1,000) | 20.1 (−1.0) | 20.6 (−0.8) | 21.0 (−0.5) | 21.3 (−0.4) |
| UrbanMech | 28.1 (1,000) | 25.7 (−1.2) | 26.9 (−0.6) | 26.4 (−0.9) | 26.5 (−0.8) |

RL win %, (z vs pooled Java). Pilot hits per game, RL / Princess, sim fix2 vs pooled Java (z):
Trebuchet 2.50 / 1.90 vs 2.54 / 1.74 (−0.4 / +1.8); Preta 2.80 / 0.73 vs 2.60 / 0.86 (+2.6 /
−2.1); Hunchback 2.09 / 1.20 vs 2.00 / 1.33 (+1.0 / −1.7); Locust 2.99 / 0.60 vs 2.69 / 0.60
(+3.4 / +0.1); Jenner 2.50 / 0.94 vs 2.39 / 1.00 (+1.2 / −0.7); UrbanMech 1.55 / 0.85 vs 1.55 /
0.88 (−0.0 / −0.5). With the pooled cells the UrbanMech Princess side is no longer outside the band
(it was +25 % against 300 games; −3 %); every cell-side is within ±20 % (Locust RL +11 %, the
largest z, +3.4; Preta RL +8 %, Princess −15 %). Win shares move ≤ 0.6 points this round
(within sampling); pilot-or-cockpit endings unchanged within sampling (session scratchpad
`pilot-fix2/compare_after.txt`, ending classes per side).

**When the deciding destruction happens** (sim fix2, the outcome-parity Princess arm, 1,000 seeds per
cell, terminated games; script session scratchpad `pilot-fix2/gameend_freq.py`): % of games by the
phase in which a side was gone, the share of games decided before the heat phase whose survivor
was at heat 14+ / 19+ after the firing (before dissipation), and the share whose outcome the rest of
the round changed (the killer destroyed in its heat / end phase: a draw instead of a win).

| cell | games | movement (not ported) | firing | physical | heat / end | survivor 14+ | 19+ | outcome changed |
|---|---|---|---|---|---|---|---|---|
| Trebuchet | 993 | 2.3 | 89.8 | 7.9 | 0.0 | 86.3 | 70.4 | 0.1 |
| Preta | 1000 | 4.7 | 66.7 | 28.4 | 0.2 | 85.3 | 13.0 | 0.1 |
| Hunchback | 980 | 3.8 | 85.2 | 10.7 | 0.3 | 77.9 | 52.1 | 0.2 |
| Locust | 991 | 2.2 | 74.1 | 23.2 | 0.5 | 1.5 | 1.3 | 0.0 |
| Jenner | 997 | 4.2 | 73.4 | 21.9 | 0.5 | 83.7 | 46.6 | 1.0 |
| UrbanMech | 859 | 5.4 | 66.8 | 27.4 | 0.5 | 1.4 | 0.8 | 0.0 |

Playing the round out changes 0–1 % of outcomes (Jenner 1.0 %: its SRM / laser heat). The
movement-phase kills that still end the sim game at once are 2–5 % of games; what Java does in the
rest of those rounds is not measured (no per-phase field in the stored Java records).

**Suites** (branch `6dd4162`, bridge `8de56c5e1f`, logs session scratchpad `pilot-fix2/logs/`,
`unit.log`, `integration.log`, `validation.log`; run once each, foreground, after the last code
change): unit 1,597 passed; integration 17 passed; validation 175 passed, 1 failed —
`test_val_template_gaps.py::TestFireControlHeatBudget`: its JVM crashed at start
(`rl_java_62456_*.log`: `BindException: Address already in use` from `RLGameRunner.initializeServer`,
whose MegaMek server binds a random port in `[MIN_PORT_FOR_QUICK_GAME, MAX_PORT)`; the trace was the
bridge's CRASH observation). Not a rule difference: the same fixture collected alone passes, and
five parallel collections give the expected trace (`pilot-fix2/logs/dev_heatbudget_diag.log`,
`pilot-fix2/jfam.py`). BACKLOG row "RL harness: the game server's random port can collide". The
suite was not re-run.

**What is left** (BACKLOG): kills in the movement phase (above); re-collect the Java cells with
`cockpit_hit`; the stand-up after a mid-move fall that does not fall on a failure (existing row);
the observation decision (unchanged, the user's).


## Third addendum (2026-11-26): third review round, the merge, the first reading with candidate paths and pilot damage

A third review left five items (F1–F5) and two harness items open; fixed on branch `pilot-damage`
(`17e7cbc`), then the branch was merged into master (`58e891a`, `--no-ff`) with master's Princess
candidate paths, plus three commits on master (`4c2c3f2`, `c5334f2`, this docs commit). Bridge:
megamek branch `pilot-bridge`, megamek `main` merged into it (`7c8fd2450d`: master's
`rl.debug.paths` dumps), then `ce1c938d5f` (harness / test hook only). Java lines below are that
worktree's.

**F1. Heat phase after Java's `applyDamage`.** Java prepares the END phase with
`resetEntityPhase` before the heat (TWPhasePreparationManager.java:193-196 → `resetEntityPhase`
TWGameManager.java:1065-1118: `applyDamage`, `damageThisPhase = 0`, then
`heatResolver.resolveHeat`), so slots hit in the physical phase are destroyed and locations lost
there no longer "this phase" when the heat phase rolls. The sim kept the physical phase's marks
through `_resolve_heat`: the reactor-shutdown roll of a mek whose hip a kick hit was 8, Java's 10.
`_resolve_heat` now starts with `start_damage_phase` for every unit (the same also covers the +5 of
a leg lost in the physical phase and a heat-phase ammo explosion's criticals moving inward). Every
other `applyDamage` point checked: `resetEntityPhase` at the preparation of INITIATIVE / MOVEMENT /
FIRING / PHYSICAL (TWPhasePreparationManager.java:83, :183; the sim: `clear_turn_state`, the firing
and physical `start_damage_phase`), at the END phase's end before `victory()`
(TWPhaseEndManager.java:280; nothing in the sim reads the marks between the heat and the next
round's `clear_turn_state`), `MovePathHandler.java:1094` (F2); the rest (ice / black ice
:827 / :871, skid displacement TWGameManager.java:4592, mines :7914 / :7999 / :8267, pods :10850-10934,
bombs :18271) is not reachable. Pins: `test_pilot_damage.py::TestHeatPhaseDamageMarks` (the
review's probe, dice consumed: target 10; the marks are clear when the end phase runs). No Java
trace: a kick that hits a hip followed by a shutdown in the same round cannot be scripted, only
fished for.

**F2. Stand-up after a mid-move fall.** Java applies the damage before the continued turn after a
fall (MovePathHandler.java:1084-1096). `_resolve_movement_psrs` now calls `apply_damage_marks`
before the recovery stand-up, and does not try it with a destroyed gyro (or a leg and both arms
gone: the GET_UP step is illegal). Pins: `test_psr_falls.py::TestRecoveryAfterFallDamage` (a hip
the fall hits: the stand-up at 7, the sim rolled at 5; a gyro the fall destroys: no roll). No Java
trace (a fall that crits a hip, in water, on a scripted path, is luck).

**Automatic targets in movement checks: the review item is not Java's rule.** The review asked
that `_stand_up` and `_resolve_jump_landing_psr` roll no dice on an automatic target. Java's
movement checks do roll: `doSkillCheckInPlace` (TWGameManager.java:8687-8716) and
`doSkillCheckWhileMoving` (:8839-8877) skip the dice only for `AUTOMATIC_SUCCESS` (and a prone mek
in place) and otherwise call `Crew.rollPilotingSkill` (Crew.java:1178-1184, 2d6); the getting-up
check (MovePathHandler.java:2062-2075) and the landing check (:776-779) go through
`doSkillCheckInPlace`. Only the end-of-phase `resolvePilotingRolls` skips the dice for an
automatic roll (already the sim's). So both keep their dice, pinned
(`test_pilot_damage.py::TestAutomaticMovementChecks`), and `Game._roll_psr` (the water entry and the
recovery stand-up), which had returned without dice, now rolls too (`test_leg_loss.py` /
`test_pilot_damage.py::TestPilotingRolls` pins changed from "no dice" to "2d6, fails"). None of
these is reachable in a supported game (a mek with an automatic base does not move).

**F3. The pathfinder's fall tolerance starts from the base roll.** `checkWaterMove` is
`getBasePilotingRoll` + the depth modifier (Entity.java:8623-8657, via SharedUtility.java:341 /
:639); the sim's pathfinder used `template.piloting` (movement.py, four sites; on master
`princess_paths._longest_paths` too). Now `Unit.base_piloting_target()` everywhere; an automatic
base gives probability 0 (`Compute.oddsAbove` 0 above 12, a sentinel plus a modifier is not in the
table). Found on the way, both Java's and both validated: (a) the path probability is
`Compute.oddsAbove(n) / 100` per roll (Compute.java:417-433: 97.2, 91.6, 83.3 … — truncated), the
products the tolerances compare; the sim used exact fractions (`movement._psr_success_prob` now
Java's table; four rolls at 3 and two at 4 are 0.7490 in Java, 0.7507 exact, across Princess's
0.75); (b) the RL list's probability carries the running-with-damage roll
(`checkRunningWithDamage`, appended after the steps' rolls, SharedUtility.java:599-601); only
Princess's did (`run_damage_probability` moves to `movement.py`). Java:
`test_val_bf2.py::TestBF2FallToleranceOnTheBase` — every dry hex within 2 of BattleForce 2's
water, a Trebuchet with an earlier gyro hit and one with an earlier hip hit (injected on the
server's copy as well, `crit_state_on_server`, below) and a pristine Preta: no Java destination
missing, every Java success probability of a path variant (end hex, facing, MP, hexes) one the sim
gives, no variant the sim keeps that Java's 0.3 dropped — 15,630 / 4,715 / 21,208 variants compared
(9,616 / 2,648 / 628 with a roll), on variants that cannot touch the paved road (Java's skid roll,
not ported, is the one difference left there: `[rl-moves-filtered] ... running & turning on
pavement`). The bare skill fails it (244 differences on the gyro probes). No-JVM:
`test_pilot_damage.py::TestPathfinderBase`. Princess's side, Preta on BattleForce 2: the stored
fixture has no such decision, so 8 games were collected on `pilot-bridge` (122 decisions, session
scratchpad `pilot-merge/pretabf2/`, not added to the fixture): candidate sets equal in 94 of 120
(the differences at the bridge hex (2,6) / (2,5) / (2,7) but 6, near it), ranked sets in 34 of 108;
of the sim's 2,516 extra ranked paths 1,917 run over the road and 595 are walks that inherit such a
run's probability through her cache by end state (both the skid roll), 4 unexplained; Java's extra
ranked paths are all at the bridge. With the bare skill: 30 of 108, 12 unexplained. Master's
`test_princess_candidates.py` counts stand unchanged after the merge (the fixture's water boards
hold Trebuchet and Jenner decisions with pristine pilots).

**F4 / F5, docs and tests.** The fire-exchange piloting comparison stubs `_resolve_pending_psrs`:
it compares the triggers the sim queues on Java's dice and their assembled target with Java's
records, not the roll loop (dice, fall, avoid roll), which `test_val_get_up.py` /
`test_val_leg_loss.py` / `test_val_pilot.py` replay on Java's dice; the docs said "on the live
path" (fire_exchange.py, test_val_fire_exchange.py, sim-status, BACKLOG, CLAUDE.md reworded;
running the loop there is a BACKLOG row). Correction to the second addendum: the seven new
piloting duels were chosen from **24 of 30 collected duels; 6 were dropped because injected
`crit_state` exists only on the RL client's copy**. `test_aimed_shots.py::test_water_cover_is_not_aimed_at`:
its dry-hex control sat under an `if` never true on BattleForce 2; it now finds the nearest dry
hex without cover and asserts the aim. `megamek_gym/sim/CLAUDE.md`: the phase-snapshot line said a
mid-round kill leaves later phases out (since the END-phase game end only a movement-phase kill
does). `test_roll_log._sim_aimed_location` notes its 1 v 1 assumption (all attack records at a
target pooled as one shooter's).

**Harness.** (1) RLGameRunner's game server binds port 0 (the OS picks; `Server` binds
`new ServerSocket(port)`, Server.java:417, and every reader uses `server.getPort()` =
`getLocalPort`, :1436-1438); the random port in `[MIN_PORT_FOR_QUICK_GAME, MAX_PORT)` collided once
in the second addendum's suite. (2) The collectors raise `JavaCollectionError` with the JVM log on
the bridge's CRASH observation (RLGameRunner.java:1246-1250) instead of returning it as a trace:
single-bot (reset, injection, steps), dual-bot and probe collectors (`raise_if_crash`), the
coverage loop (a crash is no shortfall to try the next seed on); `tests/test_collectors.py`
(no JVM: a fake bridge socket for the socket collectors). (3) Test hook `crit_state_on_server`
(RLBotClient / RLGameRunner `setServerCritInjector`): the injected slots on the server's copy, so
its broadcasts carry them — what F3's probes needed. Injecting damage with every probe position
made the client's entity update race the probe (the observation's units showed the previous
position); the probe collector injects the damage once, before the positions.

**Merge.** Conflicts: `tests/test_reply.py` (master's `test_former_hex_misses_are_gone` kept, the
branch's `test_known_hex_miss` dropped; on the merged tree n ≥ 8 per board and no miss), BACKLOG
(the aimed-shot row: both sides' notes), this entry (add / add: master's copy was an earlier state
of the branch's). Semantic: `princess_paths` stands an immobile unit still (was `shutdown` only),
its fall tolerance from the base roll (F3); `decision_state.py` sets `opponent_aims = False` (its
firing is stubbed; for when it is not); the `ultra_rough_*` probe fixtures moved to port offsets
123-125 (master's 120-122 collided with the branch's pilot fixtures, `test_collectors.py`).
**Re-pins and causes:** `test_princess_candidates.py::TestValidation` 15/36 → 41.6/100, 21/36 →
58.3/100 (Java's odds table, F3); `test_outcome_parity.py::test_a_legged_princess_plays_on` seed 131
→ 214 (round 23 of 27; the pilot rolls take dice, so the seeded games differ); `test_pilot_damage.py::
TestPathfinderBase` gyro case (its one-hex wet paths are runs and now carry the running roll:
dropped by the 0.3); `test_pred_reply.py::TestEnvBlock::test_info_fields` (the invariant
`pred_reply_valid == aux_valid` fails in a round the enemy is immobile — shut down or, now,
unconscious: the predicted-reply block predicts nothing, the auxiliary head keeps its target; seed
56 has such a round; pinned as the exception, BACKLOG row for the decision). Unchanged on the merged
tree: `test_reply.py`, `test_princess_tie_break.py`, `test_get_up_roll.py`, `test_leg_loss.py` (but
the automatic-target pin above), `test_psr_falls.py`, the branch's outcome-parity seed 114 and the
fire-exchange duels (validation suite).

**Suites** (merged master, foreground, once each after the last code change; megamek worktree
`pilot-bridge` `ce1c938d5f`; logs in the session scratchpad `pilot-merge/logs/`): unit **1,656
passed** (`unit.log`, head `c5334f2`; the run before at `4c2c3f2`, `unit_at_4c2c3f2.log`: 1 failed,
`test_pred_reply` above, fixed); integration **17 passed** (`integration.log`); validation **180
passed** (`validation.log`, 9 min, `--trace-workers 4`). Master's validation suite needs the megamek
worktree on `pilot-bridge` until megamek `main` is fast-forwarded to it (crew roll records,
`crit_state_on_server`, aimed-location records, port 0).

### The six-cell Woodland reading: candidate paths and pilot damage together

Sim-only, the outcome-parity Princess arm, 1,000 seeds per cell, merged master `c5334f2`, against
the pooled Java cells (script session scratchpad `pilot-merge/read/run.py`, `table.py`,
`falls.py`, `lastround.py`; records `merged1000.jsonl`). RL win % (z vs Java); "branch alone" is the
second addendum's fix2 reading (old Princess).

| cell | Java (n) | branch alone | merged | pilot hits RL: Java / merged (z, %) | Princess: Java / merged (z, %) |
|---|---|---|---|---|---|
| Trebuchet | 38.3 (1,000) | 39.8 (+0.7) | **40.6 (+1.1)** | 2.54 / 2.51 (−0.2, −1 %) | 1.74 / 1.92 (+2.1, +10 %) |
| Preta | 19.0 (1,300) | 16.1 (−1.8) | **15.5 (−2.2)** | 2.60 / 2.73 (+1.6, +5 %) | 0.86 / 0.74 (−1.9, −14 %) |
| Hunchback | 34.6 (1,300) | 29.4 (−2.7) | **31.8 (−1.4)** | 2.00 / 2.06 (+0.7, +3 %) | 1.33 / 1.25 (−1.0, −6 %) |
| Locust | 12.0 (1,000) | 11.3 (−0.5) | **12.4 (+0.3)** | 2.69 / 2.93 (+2.8, +9 %) | 0.60 / 0.62 (+0.3, +3 %) |
| Jenner | 22.0 (1,000) | 21.3 (−0.4) | **22.7 (+0.4)** | 2.39 / 2.50 (+1.2, +5 %) | 1.00 / 0.95 (−0.7, −5 %) |
| UrbanMech | 28.1 (1,000) | 26.5 (−0.8) | **26.3 (−0.9)** | 1.55 / 1.50 (−0.7, −4 %) | 0.88 / 0.80 (−1.2, −9 %) |

Every cell within 2.2 σ of Java, five within 1.4 σ; every pilot-hit cell-side within ±15 % (the
second addendum's band ±20 %). Princess's hexes moved per round: **Preta 4.48 ± 0.03** (Java 4.06 ±
0.04, z +8.7; master alone 4.49), **Jenner 4.63 ± 0.06** (Java 3.99; master alone 4.67) — pilot
damage does not touch her movement residual (BACKLOG herding / MoveToContact rows). Pilot-or-cockpit
endings within 1 point of Java in every cell-side.

**Attribution, Hunchback** (sim-only splits of the merged sim, 1,000 seeds each): merged 31.8, no
pilot hits at all (`damage_crew` a no-op; the avoid / ejection rolls still made) 31.2, Princess not
aiming 31.9 — within one SE of each other (~1.5). On Java's candidate paths pilot damage moves the
cell by < 1 point; master alone (candidate paths, no pilot damage) read 32.7. The branch-alone drop
(32.0 → 29.3 at the port) does not survive the merge: it was the old Princess (the RL legal-move list
she ranked) together with the pilot rules, or noise of that size (base → port differences were not
paired, ~±2 SE). The cell's remaining −2.8 points (z −1.4) are master's own (−1.9, z −1.0): the
Princess movement residual, not a pilot rule.

**Attribution, the RL side's pilot hits** (`falls.py`, `lastround.py`; Java's per-game fields: falls,
pilot hits per round from the per-round trace):

- **Preta RL (+5 %, z +1.6)**: the excess is mid-game — hits before the last round 2.06 vs 1.92 (z
  +2.4), with more falls (1.35 vs 1.30 per game, z +1.5) and prone rounds (2.60 vs 2.37); the last
  round matches (0.67 vs 0.68). Falls carry the Preta's mid-game hits (sim sources: 1.76 of 2.44
  non-final per game from falls), so this is the known fall / adjacency residual (Princess moves
  more: more adjacency, more kicks), not a pilot rule.
- **Locust RL (+9 %, z +2.8)**: the excess is the last round — 1.18 vs 0.86 hits (z +4.4), while
  mid-game hits (1.75 vs 1.83) and falls (1.16 vs 1.16) match. Split by the RL unit's ending class:
  games ended by an ammo explosion carry it — **3.73 hits in that round in the sim vs 2.73 in Java**
  per such game (and 27.6 vs 24.5 % of games): 0.28 of the 0.32. The two explosion hits are
  certain (`explodeEquipment`, both sides); the rest is the automatic ejection's piloting roll
  (`(target − roll) // 2` when missed by 2+). The same per-explosion excess, smaller, in the
  Hunchback (3.23 vs 2.76) and Jenner (3.61 vs 3.17), Trebuchet +0.15, UrbanMech −0.15. The roll's
  target per record is Java's in `test_val_pilot.py` (ammo-ejection fixtures), so the candidate is
  the state at the ejection — prone, unconscious (+3, after the explosion's two hits), head
  structure lost, the landing hex — not its formula. Not traced further (BACKLOG row).

**What is left** (BACKLOG): the ejection-hits excess per ammo explosion (new row); the fire-exchange
roll loop on Java's dice (new row); the auxiliary target with an immobile enemy (new row, user / ML
decision); the skid rule (RL list and Princess; F3's probes and the Preta fixture both show it);
running-with-damage when the move is played; kills in the movement phase; re-collecting the Java
cells with `cockpit_hit`; passive start zones and BASELINES predate this merge too (not re-measured,
row updated); the observation decision (unchanged, the user's).
