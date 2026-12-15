# Java state corpus and two-sided comparators (validation-gap audit, plan item 2)

> **Bottom line** — *Java state corpus and two-sided comparators* · kind `validation` · verdict `measured`
> **Q:** What does the sim get differently from Java on states whole games reach (damaged, prone, water, buildings, bridge), in both directions?
> **A:** To-hit 99.94 % and fire plan 99.1 % exact on 31,139 firing reports; legal-move mask exact in 88.7 % of 18,773 decisions (Woodland 99.1, Downtown 75.3); 19 mechanisms ranked, building interiors first.

Date: 2026-11-29 · Status: first full reading 2026-11-29 — **on 18,773 Java decisions and 31,139 firing reports the sim's to-hit numbers are Java's in 99.94 % and its fire plans in 99.1 %; its legal-move mask is Java's in 88.7 % of decisions (99.1 % Woodland, 75.3 % Downtown). 19 mechanisms cover every difference, ranked below; none fixed here.** Design committed (`c34c3b4`) before the first comparison run
Git: megamek-gym branch `validation-corpus` from `batch-integration` `55be2c4`; megamek `ce1c938d5f` (read only, no bridge change)

## Question

The audit of 2026-11-28 (`2026-11-28-validation-gap-audit.md`, G1 / G2) found that the suite compares
the sim with Java on the states its authors arranged and in one direction. Plan item 2: a corpus of
real Java states and comparators that run in both directions without a JVM. What does the sim, as
integrated on `batch-integration`, get differently from Java on states whole games reach, by state
class, and which of those differences reach the RL agent's own legal-move list or observation?

No sim rule is changed here. The output is the ranked list of differences; the director decides which
are fixed before the scoreboard retrain.

## Design (written before any comparison was run)

### Corpus

One format for every source: a game is a gzip JSON file `{"meta": ..., "obs": [...]}` under
`runs/java_corpus/<megamek hash>/games/<set>/`, each observation Java's own dict cut down to what the
comparators read (`round`, `active_entity_id`, `rl_moves_first`, `units` without the crit-slot tables
but with the jump-jet slots that are no longer hittable, `firing_report`, the legal moves and Java's
pre-filter verdicts packed column-wise, the piloting rolls). `meta` carries the megamek commit, board,
unit names, who drove the units, the firing strategy and the forced-withdrawal setting.

Sources, in this order:

1. Stored records, converted (`tools/validation/java_corpus.py ingest`): `runs/java_corpus/ce1c938d5f/`
   `skid/java` (36 dual games, no fire, legal moves), `skid/probes` (5 all-hex probe sets, pristine),
   `ac10/java` (320 UrbanMech dual games with firing reports, no legal moves), `water/m2` (9 water
   duels with firing reports). Each set's megamek commit and settings are checked first and recorded;
   a set that cannot be shown to be from `ce1c938d5f` with forced withdrawal off is left out and named.
   `runs/outcome_parity/` (summary rows), `runs/princess_paths/` and `stall/` (Princess's own candidate
   paths, already the fixtures of `tests/test_princess_*`) and `tests/data/` are read for what they
   hold and used only if they carry full observations.
2. A top-up Java collection (`java_corpus.py collect`) for the state classes the stored sets lack:
   dual-bot games **with weapon fire** (both units through `PrincessFireProxy`, forced withdrawal off),
   six units, five boards, full legal-move lists with paths at every decision. Policy per decision:
   the outcome-parity engage script, or (probability ½) a random legal move with a preference for
   moves that roll piloting — so that units get damaged, fall, stand in water, on roofs and on bridge
   decks. megamek main checkout read only, ports 38000–39999, at most 4 lanes.

### State classes

Every state is labelled from Java's record alone (never from the sim's answer), by the acting unit:
`prone`; terrain under it (`water1`, `water2+`, `bridge` hex, `building` hex, `pavement`, `woods`,
`rough`, `open`), Java's `elevation` above the hex surface where non-zero (`roof` / `deck` / inside);
damage (`gyro`, `hip`, `leg actuator`, `leg gone`, `engine`, `mp-reduced by heat`, `pilot out`,
`shutdown`); for firing states the same for attacker and target plus `no LOS` per Java.

### Comparators (one contract)

`tests/sim_validation/corpus.py`. Each takes one state and the board and returns counted results:
compared, skipped-by-reason, and differences in both directions. Exact; no tolerance.

- **Legal moves** (`enumerate_moves`, the RL list): the set of variants (hex, facing, jump, MP, hexes
  moved) — Java-only and sim-only — then, on every variant both sides have, the success probability
  and the path (hex sequence and which steps go backward). End states (hex, facing, jump) are
  counted separately so "another path to the same place" is told from "a place Java does not offer".
  Every sim-only variant is labelled with Java's own pre-filter verdict for that end state
  (`legal` / `building_collapse` / `illegal: <reason>` / not enumerated) as a lead to its cause.
- **Movement points and crippled flag**: walk / run / jump MP computed by the sim from the damage
  state (no override) against Java's `mp_walk` / `mp_run` / `mp_jump`; `Unit.is_crippled()` against
  `crippled`. Legal moves are compared with Java's walk MP imposed, as the existing validators do, so
  an MP difference appears once under its own cause; states where MP differs are flagged.
- **Fire**: per weapon of every firing report — line of sight (Java "LOS blocked" exactly where the
  sim has none), fireability both ways (a weapon Java rules out that the sim fires = sim-only; one
  Java gives a number for that the sim rules out = Java-only), the to-hit number, partial cover.
- **Fire plan** (`firing.best_firing_plan` against `firing_report.fire_plan`): target, twist, arm
  flip, weapon set, order — exists as `fire_plan.validate_fire_plan_trace`; run on every corpus state.

Skips are counted by reason (partial move: `mp_used > 0`; unit not in the sim's template list;
terminal observation), never silent.

### Residuals

Every difference is assigned to a class = (comparator, direction, state class, Java's verdict or
description). For each class: count, share of states, an example state, the cause — **verified**
against Java source with file:line, or labelled **unverified** — whether the RL agent's own
legal-move list or observation is affected, and a size estimate of the fix. A class is not an
exception set until its count is exact on the checked-in slice.

### Checked-in slice and tests

`tests/data/java_corpus_states.json.gz` (≤ 3 MB): a stratified sample of states — every state class
represented, the classes with residuals over-sampled up to a cap, pristine open-ground states
sampled thinly. `tests/test_java_corpus.py` (no JVM): every comparator on every state of the slice;
residual classes pinned with exact counts; compared / skipped counts pinned. The full corpus runs as
a tool (`java_corpus.py compare`).

### Controls (one seeded error per comparator, each direction)

The comparator must fail when the rule is wrong:

- legal moves, sim-only: the fall-tolerance filter switched off (the sim offers paths Java drops);
- legal moves, Java-only: run MP cut by one (the sim loses moves Java offers);
- fire, value: the old +1 for a target standing in depth-1 water re-added;
- fire, sim-only / Java-only fireability: minimum-range or arc rule perturbed so the sim fires a
  weapon Java rules out, and the reverse;
- MP: the heat reduction dropped.

A control passes when the comparator reports new differences of the expected direction on the slice.

### Decision rule

None of the kind "adopt / reject": this is a measurement. The entry is complete at the first full
reading: corpus composition by state class, the ranked residual table, the controls, the suite
results. Fixes are proposed as BACKLOG rows, not made.

### Deviations from the design (recorded after the reading)

- Controls: the fall-tolerance control changed nothing on the states it was given and was replaced by
  run MP ± 1; the fire controls perturb through the comparator's `to_hit_fn` / `los_fn` hooks.
- State classes also carry the unit's water history (for the hull-breach lead) and, for fire states,
  Java's elevation at the volley read from the neighbouring observations.
- The comparators read line of sight from a table filled pair by pair (`LazyLosTable`), same values.
- The slice is one state per stratum plus two per residual class, not "over-sampled up to a cap".

## Results (first full reading, 2026-11-29, sim `batch-integration` `55be2c4`)

### Corpus

`runs/java_corpus/ce1c938d5f/games/` (gitignored, 77 MB, 1,030 games), every set from megamek
`ce1c938d5f` (commit 2026-11-26 16:27, class files built 17:10, every record made 2026-11-28 / 29),
forced withdrawal off, both units driven over the bridge (dual-bot), `auto_wake_pilot` on:

| Set | Games | Driver | Fire | Holds |
|---|---|---|---|---|
| `topup` (new) | 660 | outcome-parity engage script (ε 0.2), half the decisions a random legal move (half of those a move that rolls piloting); six units × five boards, 2 start pairs × 8 seeds a mirror, 6 mixed pairings × 6 seeds a board; 20 rounds | Princess fire control, both units | legal moves with paths + pre-filter verdicts, firing reports |
| `ac10` | 320 | outcome-parity engage script, UrbanMech mirror, BattleForce 2 / Woodland, 40 rounds | same | units + firing reports (no legal moves) |
| `skid` | 36 | random legal moves, 0.8 preference for piloting-roll moves; six units, Downtown / BattleForce 2 | none | legal moves, firing reports |
| `water` | 9 | scripted water / bridge duels (Jenner, Locust) | Princess fire control | both |
| `probe` | 5 | pristine unit **placed** on every hex, one facing (Trebuchet, Jenner, Locust on BattleForce 2; Trebuchet, Jenner on Downtown) | — | legal moves |

Collection: 660 games in 42 minutes on 4 lanes (158 lane-minutes, ports 38000–38600, no retry, megamek
tree untouched), under a machine load of 25–50. Dice unseeded (the persistent reset has no per-game seed),
so the games are stored, not reproducible.

**Not used, and why.** `runs/outcome_parity/` (926 MB): one summary row a game (a 22-number trace per
round), no legal moves or firing reports, most of it from other megamek commits and Princess-driven.
`runs/princess_paths/`, `stall/java_paths.json.gz` and `tests/data/princess_*`: Princess's own candidate
paths (`rl.debug.paths`), not the RL list; they are the fixtures of `tests/test_princess_*`.
`tests/data/skid_states.json.gz` / `water_los_states.json.gz`: cut from `skid` / `water`, which are
used whole. `ac10/*-phases.jsonl`: per-phase panels. Nothing was excluded for its megamek commit.

States compared (a move state = one decision with a legal-move list; a fire state = one firing report
with the units before the volley; a unit observation = every `units` list):

| | Move states | Fire states |
|---|---|---|
| Total | 18,773 (+ 282 skipped: `mp_used > 0`, a second turn after a fall) | 31,139 (554 of them without a fire plan: `skid`) |
| Woodland / Desert Mountain 2 / Grasslands C | 3,362 / 3,444 / 3,524 | 10,788 / 3,307 / 3,390 |
| BattleForce 2 / City (Downtown) | 4,143 / 4,300 | 10,108 / 3,546 |
| Locust / Jenner / UrbanMech / Trebuchet / Preta / Hunchback | 3,653 / 3,415 / 3,164 / 2,897 / 2,871 / 2,773 | 3,239 / 2,719 / 17,561 / 2,224 / 2,772 / 2,624 |
| prone | 1,527 | 2,128 (attacker), 2,132 (target) |
| in depth-1 water / depth 2+ | 598 / 42 | 1,222 / 40 |
| on a building hex: inside at ground level / in a basement / on the roof | 267 / 73 / 355 (256 of the roofs are probes) | 274 / 78 / 91 |
| on the bridge hex: deck / in the water under it | 79 / 9 (duel placements only) | 113 / 9 |
| on pavement | 2,491 | 2,509 |
| gyro hit / destroyed | 452 / 114 | 764 / 211 |
| hip / leg actuator / one leg gone / both | 488 / 652 / 277 / 25 | 1,283 / 1,477 / 899 / 50 |
| engine hit / heat ≥ 5 / jump jet out | 1,177 / 1,476 / 339 | 1,945 / 1,485 / 678 |
| pilot unconscious / shut down | 202 / 11 | 540 / 16 |
| Java: no line of sight / line along hex boundaries | — | 7,573 / 3,880 |

Unit observations: 33,977 (67,887 units).

### Comparator totals

| Comparator | Compared | Exact | Differences |
|---|---|---|---|
| Legal moves, action mask (hex, facing) | 18,773 states, 4,152,339 Java (hex, facing) | 16,654 states (88.7 %) | sim-only 75,394 in 1,831 states; Java-only 22,252 in 345 |
| Legal moves, variants (hex, facing, jump, MP, hexes) | 6,725,735 Java variants | 15,016 states (80.0 %) | sim-only 136,558 in 3,123 states; Java-only 43,703 in 1,232 |
| Success probability on shared variants | 6,682,032 | — | 42,620 variants in 2,665 states (39,916 through the path carried, 2,300 a prone start's water roll, 404 in roof / deck / building states) |
| Path on shared ground variants | 5,366,537 | 4,745,859 | 620,678 (579,072 with the same probability) |
| Walk / run / jump MP, crippled flag | 67,887 units | 67,558 | 329 (315 a suspected hull breach) |
| To-hit number | 32,361 | 32,340 | 21 (19 on a line along hex boundaries) |
| Fireability per weapon | 85,594 weapons | — | sim fires 424 that Java rules out (291 states); Java fires none the sim rules out |
| Line of sight | — | — | 222 weapon entries in 106 states, 219 of them with a unit on a building hex or under the bridge |
| Partial cover | 32,361 | 32,357 | 4 (one state pair, divided line) |
| Fire plan | 30,585 | 30,315 | 270, of which 269 in states where a fireability / input / line-of-sight / to-hit difference is recorded |

By board, share of move states with the action mask exact: Woodland 99.1 %, Grasslands 97.6 %, Desert
Mountain 2 95.1 %, BattleForce 2 81.2 %, Downtown 75.3 %. On the three boards without water, pavement or
buildings every inexact state belongs to one of four mechanisms (pilot unconscious, prone jump, destroyed
gyro, jump path), listed below.

### Ranked residuals

Counts are on the full corpus. "States" = states with at least one difference of the mechanism; share is
of the comparator's states. *Mask* = (hex, facing) only one side offers. **Type**: *rule* = the sim's move
or number is not MegaMek's; *list* = legal in MegaMek, but Java's RL list (`RLBotClient
.enumerateLegalMoves`, the thing the sim's list ports) does not offer it, or offers it and the sim does
not; *state* = a Java state the sim cannot hold; *harness* = an artefact of the Java harness. Sizes are
agent-hours of a port with its tests, estimated, not planned.

| # | Mechanism (id in `corpus.MECHANISMS`) | Dir. | Count · states · share | Example (game, obs) | Cause | Type | Reaches the RL unit's list / observation | Fix |
|---|---|---|---|---|---|---|---|---|
| 1 | **A unit on a building hex is inside the building** (`M-inside`). In play Java's units on Downtown building hexes are inside at ground level (267 states) or in a basement (73), on the roof in 89; the sim puts every one on the roof | both | moves: 28,512 sim-only + 5,033 Java-only mask in 340 states = 1.8 % of all, 7.9 % of Downtown; LOS: 118 weapon entries (104 sim sees, 14 Java sees) in 35 fire states | `topup/downtown_preta_preta_s0_*`; `skid/dt_locust_1` obs 13, 15 | entry **corrected** (see the scope entry's corrections): no mek walks into a building from the street; MoveStep.java:3168-3178 sets only the altitude the movement tests read, the step's elevation is the roof and a rise above 2 is illegal (0 of 55 arrivals walked in; 53 were skids, declared in sim-status "Skidding"). Earlier text read "takes the floor". Not verified: each difference inside (Java's verdicts: `building_collapse` on own mass, as #3) | state | yes: mask, per-destination features, LOS / cover features, who can shoot whom | large (16–30 h): unit elevation in the sim, building entry, LOS from inside; a declared boundary until now, sized here |
| 2 | **Prone unit with jump jets** (`M-prone-jump`): Java offers getting up and jumping (reach = jump MP − 2), the sim no jump | Java-only | 4,577 mask + 9,187 mode in 94 states (0.50 %; every one a Jenner; all five boards) | `skid/bf2_jenner_3` obs 3: 216 Java-only variants, 26 (hex, facing) | **verified**: RLBotClient.java:1504-1512 (`GET_UP` + `START_JUMP`); movement.py:599 | list + rule (legal in MegaMek) | yes: a prone Jenner loses up to 163 (hex, facing); UrbanMech (jump 2) loses none | small–medium (4–6 h): enumeration, get-up roll then jump in execution |
| 3 | **Unit standing on the bridge deck or a roof: its own mass in Java's collapse filter** (`M-deck`, `M-roof`): every path with a step in the start hex (a turn, getting up) is dropped; prone on BattleForce 2's deck (CF 40) Java offers the stay only | sim-only | deck: 44,760 mask in 78 states (1.9 % of BattleForce 2; Locust 68, UrbanMech 8); roof: 23,807 mask in 280 states (192 probes, 84 play) | `skid/bf2_locust_1` obs 4 ff.; `probe/Jenner_Downtown` obs 0 | **verified**: RLBotClient.java:1705-1737 adds `getMassOfAllInBuilding`, which counts the mover (BotClient.java:753-770); a bridge is a building (Board.java:429-435). The sim's filter has no unit mass and never checks bridges for ground paths (movement.py:677-727; BACKLOG "collapse-mass rule" names buildings only). Roofs also: 1,884 sim-only jump variants off a roof that Java rules out by altitude or does not enumerate (1,392) — **unverified** | list (Java's safety filter, ported from Princess) | yes on BattleForce 2 for the Locust / UrbanMech: a unit that fell on the deck has ~450 moves in the sim, 1 in Java | small (3–5 h) for the mass term incl. bridges; roofs jumps separate |
| 4 | **Running onto the bridge hex from a side without a bridge exit** (`M-bridge-entry`) | sim-only | 1,089 mask in 224 states (5.4 % of BattleForce 2; Locust 220, UrbanMech 4) | `probe/Locust_2` obs 0: (2,6) from (1,5) at MP 11–12 | **unverified** (line not located). Established on Java's records: from an exit side the step costs 1 MP, from another 2–3 and is on the deck too (elevation 0); every such entry beyond walk MP is `illegal: isMovementPossible` (46 verdicts), within walk MP legal (165 paths) | rule | yes, BattleForce 2, units ≤ 30 t | small (2–4 h) once the Java branch is read |
| 5 | **Hull breach, suspected** (`F-breach`): Java rules out weapons the sim fires (338), has a lower heat capacity (387 reports), lower jump MP (63 unit observations), and calls the unit crippled where the sim does not (252) | sim-only / value | 1,040 in 817 states = 2.6 % of fire states (709 on BattleForce 2, 108 Downtown); **every case is a unit that was prone in water or in depth 2+ earlier in its game**; 180 of the 270 fire-plan differences come with a fireability or heat-capacity difference in the same state, 88 with a line-of-sight difference | `ac10/bf2_0_33` obs 21: Small Laser `can_fire` false, unit pristine but for armor | **unverified attribution**: the observation has no breach flag. Java's rule: TWGameManager.java:23302-23440 (called at :8413-8435); read by `Mounted.canFire` (Mounted.java:1212), `Mek.getHeatCapacity` (Mek.java:1576). The sim has no breach rule (declared) | rule | yes: the RL unit fires through the same plan; heat; observation's weapon state | medium (8–12 h): breach roll on water entry / damage under water, breached flags on weapons, sinks, jets; bridge: a `breached` field in the observation (megamek change) to verify |
| 6 | **Prone start: Java's success probability has no water-entry roll** (`M-prone-water-roll`) | value (sim lower) | 2,300 variants in 98 states (0.52 %) | `skid/bf2_locust_0` obs 6: sim 0.916, Java 1.0 on the same path | **verified**: `checkWaterMove` needs `canFall()` (Entity.java:8598-8617), false while the unit is still prone (Mek.java:1365-1367); the sim already follows this for the running-with-damage roll (movement.py:667) and not for water entry. Java rolls it when the move is executed | list (Java's reported number is the odd one) | yes: fall-risk channel 30; with gyro / hip damage the sim drops moves under 0.3 that Java keeps | small (1–2 h); the director decides whether Java's number or the roll that will be made is the feature |
| 7 | **Jump over high ground: Java keeps one path per landing hex** (`M-jump-path`); if it crosses a hex above start level + jump MP the landing hex is illegal or never enumerated; the sim accepts any geodesic | sim-only | 1,354 mask + 781 mode in 95 states (2.8 % of Jenner states; Desert Mountain 2 74, Downtown 21) | `topup/desert_jenner_jenner_s1_0` obs 4: (3,9) over (4,10) | **partly verified**: RLBotClient.java:1504-1512 (`ShortestPathFinder` one-to-all, one path a node), MoveStep.java:3524-3533 (altitude), :2649-2652 (cascade). Which path Java keeps: unverified. movement.py:1759-1786 says "explores ALL geodesic paths" | list | yes for jumping units on hilly boards | medium (6–10 h): Java's jump path order |
| 8 | **End states Java's one path per node loses** (`M-superset`): its path entered water (run prohibited from there on), crosses the CF-40 bridge with a Jenner, or runs after a backward step; the sim's default search keeps a legal path | sim-only | 4,226 mask + 2,816 mode in 956 states (5.1 %; BattleForce 2 610 = 14.7 %, Downtown 346 = 8.0 %); 5,400 of them from a unit standing in depth-1 water | `probe/Jenner_2` obs 6: (9,5) by a dry path; Java's goes through water (7,1) | **verified**: the relaxer compares MP and hexes moved only (LongestPathFinder.java:160-232), run prohibition is inherited along the path (MoveStep.java:677-706, :900) and makes it illegal past walk MP (:2625-2631); the sim's superset is by design (movement.py:851-860, `_search_outputs`) | list | yes, mask on the two boards with water / pavement | medium–large (10–16 h) to make the RL list Java's search alone; or accept as declared and keep counted |
| 9 | **Path identity on paved boards**: another success probability on a shared variant (`M-prob`), another (MP, hexes) at a shared end state (`M-variant`), another path with the same numbers (`M-path`) | value | probability: 39,916 variants in 2,567 states = 13.7 % of all, 30.4 % of BattleForce 2 + Downtown (sim higher 19,975, lower 19,935); variants: 10,768 sim-only + 1,917 Java-only in 2,125 states; path only: 580,364 in 12,380 states | `probe/Jenner_2` obs 15: (0,7) run, sim 0.722, Java 1.0 | **known**: sim-status "Skidding" (Java's path in 90.4–98.8 % of variants). Here sized in the quantity the agent sees | list | yes: fall-risk channel, MP / hexes-moved features, which roll is made | large (open): exact queue order of both passes |
| 10 | **Building hexes entered from the street** (`M-building`) | both | 1,940 sim-only + 233 Java-only mask in 149 states (3.5 % of Downtown; Locust 124) | `skid/dt_locust_1` obs 7: (0,7) at facings 0–2 | Java-only part **explained** (scope entry corrections): the backward step from the street onto a roof is legal in Java, 44 steps on legal paths, and the sim forbids it; the sim-only part is unread (not "Java enters at floor level", which is wrong). Related to #1 | rule (probably) | yes for the Locust on Downtown | goes with #1 |
| 11 | **Destroyed gyro, prone** (`M-gyro2`): the sim offers a turn of one hex-side lying down, Java's list the stay only | sim-only | 419 mask in 110 states (0.59 %) | `topup/bf2_jenner_jenner_s1_7` obs 26 | **verified**: Java's search starts a prone unit with `GET_UP` (RLBotClient.java:1614-1616), illegal with a destroyed gyro (MoveStep.java:2256-2262), so the legal turn is never built; movement.py:522-530 | list | yes, a crippled unit's two extra facings | small (1 h) |
| 12 | **Pilot unconscious** (`M-pilot-out`): Java lists a full move set, the sim the stay | Java-only | 20,420 mask in 166 states (0.88 %) | `skid/bf2_treb_0` obs 21 | **verified**: the client's copy is woken before enumeration (RLBotClient.java:549-552, `auto_wake_pilot`); the server's unit is still out | harness | no (the sim follows the server) | none; kept pinned |
| 13 | **Underwater weapon rules** (`F-underwater`) | sim-only | 62 weapons in 31 states (0.10 %) | `ac10/bf2_80_100` obs 19 | **known**, not ported (Compute.java:1426-1466) | rule | yes, both units in water | declared; small–medium |
| 14 | **Fire to or from a roof** (`F-roof`): Java has a line, the sim none | Java-only | 76 weapon entries in 64 states (0.21 %) | `topup/downtown_locust_locust_s0_2` obs 12 | **known**: the sim draws a mek on a building hex on the hex surface (water-cover review, `TestRoofUnchanged`) | rule | yes on Downtown | goes with #1 |
| 15 | **Line along hex boundaries** (`F-divided`): sim +1 to-hit (19), cover the sim sees (4), a line Java sees (3) | value | 26 in 11 states (0.04 %; 0.28 % of the 3,880 divided-line states) | `ac10/woodland_80_146` obs 14: (8,10) → (9,11) | **known** class (BACKLOG "LOS pair Woodland (8,7) → (14,7)"); 9 new hex pairs here | rule | yes, rare | small per pair class; unverified cause |
| 16 | **Target prone in water: Java "not in arc"** (`F-prone-water-arc`) | sim-only | 21 weapons in 10 states | `topup/bf2_hbk_treb_s6_5` obs 20 | **known** (BACKLOG, water-cover review) | rule | yes, rare | small |
| 17 | **Jump onto the enemy's hex** when the enemy stands at the bottom of depth-2 water (`M-enemy-hex`) | Java-only | 108 mask in 18 states (Downtown) | `water/depth2_from_street` obs 0 | **unverified** (the sim's building analogue is `_building_allows_stacking`) | rule | rare | small |
| 18 | **Unit in the water under the bridge** (`M-under-bridge`) | both | 14 states, all duel placements; never reached by a move in the 310 played BattleForce 2 games | `water/bridge_deck` obs 0 | no unit elevation in the sim; how play would get there unverified | state | no evidence it occurs | none now |
| 19 | Rest: 12 states with 47 Java-only (hex, facing) (39 a jump out of depth-1 water, `M-java-only`); 20 reports with a lower Java heat capacity in units never submerged, 3 "Weapon out of ammo", 2 to-hit −2 prone in water (`F-other`); 10 MP values with a location lost in the current phase, which Java's MP counts only after the phase and the record cannot show the sim (`U-doomed`); 3 jump MP, 1 crippled (`U-other`); 1 fire plan with nothing else different (`F-plan`) | | 47 states | | **unverified** | | | not sized |

What ranks the list: 1–5 are differences in what a unit can do or shoot that a training game reaches every
few rounds on Downtown and BattleForce 2 (1: one Downtown decision in thirteen; 5: one firing phase in
fourteen on BattleForce 2 once the earlier water history is there), with 2 the only one that reaches the
open boards. 6–9 are Java's list against a move that is legal in MegaMek, or a number on a path both
offer. Whether the sim should be Java's list or MegaMek's rules there is a decision, not a defect: the
long-term goal is the tabletop rules, the validation rule is Java's output.

### What is exact

- **To-hit**: 32,340 of 32,361 numbers, on all five boards, six units, attackers and targets prone, in
  water, damaged, skidded (once the reconstruction carried the skid: see below); none of the 1,222 states
  with the attacker in depth-1 water differs but for 2.
- **Fire plan**: 30,315 of 30,585; one unexplained.
- **MP and crippled flag**: 67,558 of 67,887 units.
- **Legal moves on open boards**: Woodland, Desert Mountain 2 and Grasslands C are exact at the mask level
  in every state outside mechanisms 2, 7, 11, 12 — including 452 states with a gyro hit, 488 hip, 652 leg
  actuator, 302 with a leg gone, 1,476 hot, 1,527 prone.
- The audit's M2 leads are all placed: prone on pavement = #2 (the Jenner's jump); on a building hex = #1;
  prone on the bridge deck = #3; pilot out in water = #12; the sim-only end states of 114 observations =
  #3, #4, #8.

### Controls (`tests/test_java_corpus.py::TestControls`, on the slice)

| Comparator, direction | Seeded error | Reported as |
|---|---|---|
| moves, sim-only | run MP + 1 | sim-only variants and (hex, facing) up, Java-only mask unchanged |
| moves, Java-only | run MP − 1 | Java-only variants and (hex, facing) up, sim-only mask unchanged |
| moves, value | success probabilities under 1 scaled | probability differences up, sets unchanged |
| fire, to-hit | +1 for a target standing in depth-1 water (the 2026-11-28 defect) | to-hit differences up |
| fire, sim-only | range ignored | weapons the sim fires and Java rules out up, Java-only unchanged |
| fire, Java-only | no weapon in the sim | Java-only up |
| line of sight, both | always / never a line | "sim has a line" / "sim has no line" up |
| cover | always cover | cover differences up |
| MP, crippled | heat left out of walk MP; never crippled | both fields differ |
| fire plan | the sim never fires | every Java plan with a weapon differs |

A first sim-only control (fall tolerance switched off) changed nothing on six pristine Downtown states —
no path there is under 0.3 — and was replaced; it is the reason each control asserts a strict increase.

### Checked-in slice and tests

`tests/data/java_corpus_states.json.gz` (2.26 MB): 2,367 states (953 move, 1,398 fire, 16 unit) from 602
games — one state per stratum (board, unit, state class; for fire: attacker and target class, with / without
line of sight), a state with a residual first, and at least two states of every residual class. 868 states
carry a residual. `tests/data/java_corpus_expected.json`: what every comparator gives per state.
`tests/test_java_corpus.py`: 45 tests — every state exact against that record (32 chunks), every residual
class in exactly one mechanism of `corpus.MECHANISMS`, each mechanism's total on the slice written by hand in
the test with the status of its cause, compared / skipped counts, 10 controls. 7.5 s at `-n 8` with the
pure-Python pathfinder (the comparators use a line-of-sight table filled pair by pair, `corpus.LazyLosTable`:
the full table of the 32×17 board takes a minute to build; the pinned results were recorded with the full
table and are unchanged).

Tool: `tools/validation/java_corpus.py` `collect` / `ingest` / `compare` (1,030 games in 86–137 s at 6
jobs) / `report` / `slice` / `pin`.

### What the corpus cannot tell (limits of this reading)

- **The sim side is a reconstruction** of each Java state (`reconstruct_unit` + the report's fire state),
  not the sim's own game in that state. Two reconstruction gaps were found and closed in the comparator
  before the reading (a skidded unit's movement type; the pilot's consciousness at the volley): together
  they had shown as 31 to-hit differences and ~100 weapons. Legal moves are compared with Java's walk MP
  imposed, as the existing validators do; MP by the sim's own rule is the separate comparator.
- **No unit elevation, no breach flag, no "doomed location" in the sim's unit**: #1, #5, #18 and `U-doomed`
  are sized by Java's record, the sim's own behaviour in those states is not what is compared.
- **Dual-bot states under a half-random policy**: the state classes are the ones such play reaches. Real
  Princess decisions (her candidate paths, her fire against an RL unit) are the Princess fixtures' subject,
  not this corpus's. Probes are placements: 256 of the 355 roof states and all under-bridge states never
  came from a move.
- **What is not compared**: per-move `has_los` and weapon arcs of the legal moves, move execution (the roll
  made, the unit afterwards), damage, heat, physical attacks. Those have their own validators on their own
  fixtures; wiring them to the corpus is the remaining part of plan item 2.
- A verdict of Java's pre-filter list labels a sim-only move; it is evidence for a cause, not the cause.

## Conclusion

On real Java states the sim's firing numbers are Java's (to-hit 99.94 %, fire plan 99.1 %, with the
remainder traced to three known rules and one suspected one), and its legal-move list is Java's on open
boards but for a prone Jenner's jump. On BattleForce 2 and Downtown one decision in five has a mask that
is not Java's, and the largest single cause was not on any list as a number: a unit on a building hex is
inside the building in Java, on the roof in the sim. Nineteen mechanisms cover every difference; nine have a
cause verified in Java source, four are partly verified, the rest are leads and say so.

## Suite

- Unit suite on the branch (worktree, main checkout's virtualenv, compiled pathfinder of this tree,
  `-n 8`): **1,866 passed, 17 failed** in 431 s. Base `batch-integration`: 1,822 passed, 16 failed (the
  expected game-hash and start-zone failures of the unrecorded sim-fix batch); the same 16 fail here. The
  17th, `tests/test_telemetry.py::test_no_warnings_under_normal_conditions`, asserted no pressure warning
  and got "System RAM ..." while other jobs held 18 of 27 GB; it passes alone (6 of 6 in the file) and
  reads no file of this branch. 45 tests added, 1 + 45 − 1 accounts for the rest.
- `tests/test_java_corpus.py` alone: 45 passed, 7.5 s at `-n 8`, compiled and pure-Python pathfinder
  (`MEGAMEK_PURE_PYTHON_PATHFIND=1`) alike.
- Validation suite: not run. The branch adds files only (`tests/sim_validation/corpus.py` is imported by
  the new unit test, not collected); nothing the validation suite runs is changed.
- `tools/validation/test_delta.py batch-integration validation-corpus`: removed 0, added 14, changed 0,
  flagged 0, new floors 3 — the three are preconditions of controls (`assert len(states) >= 3 / 5`: the
  control has states to run on), not comparisons with Java.

## Not done (rest of plan item 2)

- `outcome_parity.py --keep-obs`: the collector is its own subcommand (`java_corpus.py collect`) on
  `JavaLane`; outcome parity is untouched.
- Princess-driven (single-bot) states, and games longer than 20 rounds outside the `ac10` set.
- The existing validators not yet run on the corpus: per-move `has_los`, move features, damage / crit
  consistency, heat, piloting rolls (`psrs` are stored per observation and unused).
- Residuals 4, 5, 7 (path choice), 10, 15, 17, 19: causes unverified.
- `docs/sim-status.md` rows and BACKLOG rows: proposed below, not written (master not edited).
- A seeded collection: the persistent reset has no per-game seed, so the corpus is kept, not regenerated.

## Correction 2026-12-14: mechanisms 1 and 10

The cause cells of mechanisms 1 and 10 said a mek entering a building hex from ground level "takes the floor" and
that "Java enters at floor level". That is wrong: no mek walks into a building from the street in this harness
(0 of 55 arrivals; 53 are skids). Corrected in the table and in the [scope entry](2026-11-29-buildings-and-paved-boards-scope.md)
"Corrections to earlier notes". The measured counts and the mechanisms' ranking are unchanged.

## Next steps (BACKLOG rows proposed)

1. **Unit elevation on building hexes (inside / basement / roof)** — #1, #10, #14: 7.9 % of Downtown
   decisions. Decide before the retrain whether Downtown cells are trained on the roof model.
2. **Prone unit's jump** — #2. Small, verified, the only open-board mask difference in the RL list.
3. **Collapse filter: unit mass, bridges** — #3 (extends the existing "collapse-mass rule" row to the
   bridge deck, where it is 1 move against ~450).
4. **Bridge hex: run entry from a non-exit side** — #4: read `MoveStep.isMovementPossibleInner`, then port.
5. **Hull breach** — #5: bridge writes `breached` per mount (megamek change) to verify, then the rule.
6. **Prone start water roll in the success probability** — #6: one condition; decide Java's number or the
   roll that is made.
7. **Jump path = Java's one path per landing hex** — #7.
8. **RL list as Java's search alone, or the superset declared and counted** — #8, #9: a decision row.
9. **Destroyed gyro: no turn lying down in the RL list** — #11.
10. **Corpus: wire the remaining validators; Princess-driven states; `breached` / elevation at the volley in
    the firing report** — rest of plan item 2.
11. Each fix lowers a mechanism total in `tests/test_java_corpus.py` and re-records
    `java_corpus_expected.json` in the same commit (`java_corpus.py pin`).

## Addendum 2026-11-29: mechanisms 2, 11, 6, 3, 4 fixed in the RL list (branch `legal-list-fixes`)

Six commits on `validation-corpus` `d388110`, one a mechanism and one for the collapse filter's superset, each with its total lowered by hand in
`tests/test_java_corpus.py` and the slice re-pinned. Fixture of every corpus state of the five state classes:
`tests/data/legal_list_states.json.gz` (`tools/validation/legal_list_states.py`), tests `tests/test_legal_list_fixes.py`.
Princess's candidate paths (`princess_paths`) are untouched: no function she calls changed behaviour.

Share of the 18,773 decisions with the action mask exact, full corpus:

| | All | Woodland | Grasslands C | Desert Mountain 2 | BattleForce 2 | Downtown |
|---|---|---|---|---|---|---|
| before (`d388110`) | 88.71 % | 99.14 | 97.64 | 95.12 | 81.22 | 75.33 |
| after | **92.65 %** | 99.41 | 98.86 | 96.89 | 84.50 | 86.74 |

(hex, facing) only one side offers: sim-only 75,394 → 17,700 (states 1,831 → 1,157); Java-only 22,252 → 17,523, of which
20,420 the unconscious-pilot harness artefact (#12): with the pilot awake 8,116 → 3,387. Success probability on shared
variants off by a prone start's water roll: 2,300 → 0.

| # | Mechanism | Java rule | Corpus before → after | Left |
|---|---|---|---|---|
| 2 | prone unit with jump jets | GET_UP + START_JUMP (RLBotClient.java:1504-1512); the get-up step's MP count in the jump (GetUpStep.java:61, MoveStep.java:1924-1925); no further turn after a failed get-up on a jump path (MovePathHandler.java:1084-1089); jump heat from `delta_distance` (TWGameManager.java:8373) | 13,764 → 6 | one state: the hex of an enemy lying in depth-1 water (#17's rule) |
| 11 | destroyed gyro, prone | the searches start with GET_UP (RLBotClient.java:1614-1616), illegal under MoveStep.java:2256-2262; legal again at run MP 1 (:2299-2304, after the gyro rule), unless both arms and a leg are gone (:2288-2295) | 623 → 0 | — |
| 6 | prone start, water roll in the number | `checkWaterMove(step, …)` needs `canFall()` (Entity.java:8598-8617; Mek.java:1365-1367) | 2,300 → 0 | — (the roll is made at execution, on both sides) |
| 3 | own mass in the collapse filter | RLBotClient.java:1705-1737, BotClient.java:753-770, Board.java:429-435 | deck 46,844 → 2,011; roof 29,878 → 2,261 + 1,878 jumps off a roof (split off, unchanged, unverified); also units inside buildings 39,754 → 12,487 and under the bridge 7,851 → 2,067 | a declared superset (below); steps off the deck into the water ahead (unverified); paths the sim routes through an enemy's building hex |
| 4 | run onto the bridge off the pavement | cause located: MoveStep.java:3455-3475 with `Compute.canMoveOnPavement` (Compute.java:6204-6243) | 1,093 → 766 | not this rule: end states Java's one path per node loses to a run-prohibited path beside the bridge (#8) |

Side effects on other mechanisms' counts (causes in `tests/test_java_corpus.py` beside each total): prone states of
classes that are out of scope now list jumps (#1 inside a building; five states whose rebuilt unit has more jump MP than
Java's, counted under #7); two damaged prone units' runs into depth-2 water no longer fall under the 0.3 filter (#8).

The collapse filter and the path a move carries. Java filters the one path it keeps per end state. With the filter on
the one path the sim carries (commit `5f06017`) the 433 deck / roof decisions had 959 sim-only ground (hex, facing)
(44,313 before) and 413 Java-only (0 before), and `test_val_downtown.py` / `test_val_skid.py` failed on the roof probes
(Java destinations missing). The last commit keeps an end state when another path either search accepted passes the
filter, as the fall tolerance already does: 2,462 sim-only, 116 Java-only, the validation tests pass, mask-exact share
92.73 % → 92.65 %. The Java-only rest are paths the sim routes through an enemy's building hex, which Java's search
does not take (unit elevation, #1), and end states only a dropped path reaches. Whether the RL list should be Java's
one path (more Java moves lost) or this superset is decision row 8 of the next steps.

## Addendum 2 (2026-11-29): the collapse filter on one path per end state, as Java (director's decision)

Decision row 8 for the collapse filter is taken: the RL list filters the one path it keeps per end state and has no
fallback, as Java (`addWalkAndRunPaths`, RLBotClient.java:1643-1674, then legality, collapse and the 0.3 tolerance,
:1527-1575). The superset commit (`483e3a9`) is reverted: where it fired it offered 1,800 (hex, facing), 297 of them
Java's and 1,503 not (review), and a sim-only move is the harmful direction for training.

| Mask exact, 18,773 decisions | All | Woodland | Grasslands C | Desert Mountain 2 | BattleForce 2 | Downtown | sim-only (hex, facing) | Java-only |
|---|---|---|---|---|---|---|---|---|
| superset (`3ec0066`) | 92.65 % | 99.41 | 98.86 | 96.89 | 84.50 | 86.74 | 17,700 | 17,523 |
| one path (this addendum) | **92.73 %** | 99.41 | 98.86 | 96.89 | 84.50 | 87.07 | 16,268 | 17,869 |
| ... with the bridge-run rule after the choice (measured, not adopted) | 92.82 % | 99.41 | 98.86 | 96.89 | 84.91 | 87.07 | 16,182 | 17,880 |

Pins back at their one-path values: slice M-deck 252 → 91, M-roof 158 → 153, M-under-bridge 1,388 → 1,244, M-path
10,224 → 10,205; `STRUCTURE_LEFT` deck (30 exact, 630 sim-only, 33 Java-only), roof (288, 329, 380). The validation
tests that hold the list to Java's destinations (`test_val_downtown.py` roof probes, `test_val_skid.py` Downtown) now
pin the Java destinations lost per probe with the cause verified on each end state
(`tests/sim_validation/roof_paths.py`): every Java path to it begins with a hex step, the sim's path of the same MP
and hexes moved begins with a turn in the start hex (Trebuchet 20, Jenner 8 / 65–68 counted with the movement mode) or
comes back through it (Trebuchet 1), and is dropped for that step alone. None unexplained. The harness seats the probed
unit on either side from run to run (the other unit at (1, 15) or (13, 1)), which moves two of the per-probe counts;
both seatings are pinned.

The bridge-run rule's order (review finding F2). Java's search keeps a path that runs onto the bridge off the
pavement, lets it compete for its end state and drops the end state when it wins; the sim rules the path out before
the choice. Moved after the choice, BattleForce 2 reads 86 fewer sim-only (hex, facing) and 11 more Java-only (8
states: the sim's winning path is the illegal one where Java's is not, path identity again), mask exact 3,501 →
3,518 of 4,143, corpus entries over the bridge 766 → 692; the 12 ruled-out end states the sim lists
(`BRIDGE_RULED_OUT_LISTED`) stay 12, so they are not this order's. Not adopted under the review's rule (closer in
both directions or not at all); the comment that claimed Java's order is corrected. The fall-tolerance fallback
(`run_floor` / `safe_run`), a stand-in of the same kind that predates the branch, is untouched (BACKLOG).
