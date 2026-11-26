# Pilot damage and consciousness: sizing from Java's records, the rule from source, the sim port

Date: 2026-11-26 · Status: in-progress (port on branch `pilot-damage`; Java cross-validation written, not run)
Git: megamek-gym `1d3cb02` (branch base; sim port `abe1ef2`+ on `pilot-damage`), megamek `041b16ef6c` (read only, not edited, no JVM run)

## Question

BACKLOG "Pilot damage and consciousness are not in the sim" (user decision 2026-11-26: port it).
The sim had no pilot hit, no consciousness roll, no unconscious mek and no pilot death. How big
is it per Woodland mirror cell in Java's stored records, what exactly are Java's rules (file:line,
including the order of the dice, since the sim replays Java's dice), what does the RL harness
change about them, and does a port reproduce Java's game-level numbers?

## Sizing from the stored Java records (no new collection)

Records: the outcome-parity Princess arm, Woodland mirrors, forced withdrawal off, scripted RL
policy. Game level on every stored game of the protocol (Preta / Hunchback: the pooled 1,300 of
`2026-11-25-java-reference-cells.md`; the other four: `runs/outcome_parity/leg-rule-nowithdraw/`
150 + the physical-rate entry's 150). Per-round attribution on the games with per-observation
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
round, 2d6 against the number of its current hits. Order in the END phase
(TWPhasePreparationManager.java:193-216): `resolveHeat` (per mek: startup, shutdown, ammo,
life-support damage) … `checkForSuffocation` … `resolveCrewWakeUp`, entities in game order (the RL
unit first in the harness). KO-this-round cleared at `Entity.newRound` (Entity.java:7212).

Sources a supported unit can reach under these options:

| source | hits | where / order |
|---|---|---|
| head hit (any damage to the head: weapon, kick / punch, fall group) | 1 per damaged head location | `TWDamageManager.damageMek` `mods.isHeadHit` :723-725; applied after that hit's armor / structure and its critical rolls (`dealSpecialCritEffects` :1151, damageCrew :1154-1163). A hit that destroys the head dooms the crew first (:1052-1088), so no roll; a cockpit critical dooms it too (TWGameManager.java:20346-20366) |
| fall | 1 on a failed roll | `doEntityFall` → `checkPilotAvoidFallDamage` (:24697-24700, :24762-24822) after all fall damage: 2d6 vs the *failed* roll with automatic results removed (`removeAutos`, TargetRoll.java:298-314) + (levels − 1) if the fall is 2+ levels. Unconscious pilot: base roll `IMPOSSIBLE` (Entity.java:7884-7891), which survives removeAutos → the hit without a roll (:24826-24835). Auto-fail bases keep their pilot value: destroyed gyro skill + 6, both legs skill + 10, shut down this phase skill + 3; shut down earlier `IMPOSSIBLE` (Entity.java:7892-7947) |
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

(pending)
