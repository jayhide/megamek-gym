# Port of the merged Java's fire-control changes (T-212, T-339, T-340)

> **Bottom line** — *Princess's fire control ported to the merged Java* · kind `sim-port` · verdict `in-progress`
> **Q:** Does the sim's fire control match the merged MegaMek's heat tolerance, plan valuation, pooled ammunition and spot-instead-of-fire rules exactly?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
Git: megamek-gym branch `port-firectl` from master `f35b93b`; megamek `39282d3e55` (upstream `1ead294a6b` + bridge, Java 21, Total Warfare)

## Hypothesis

The upstream merge changed three things in Princess's fire control that the sim mirrors
(audit [2026-12-16-upstream-princess-audit](2026-12-16-upstream-princess-audit.md), fire-control table and
addendum). Ported as written in Java, one at a time, each live comparison against the merged Java is
exact, and each fails without its rule (measured on the same Java traces, before and after).
Decision rule: a rule is ported when a live case fails without it and passes with it; a rule
that no harness path reaches is proved unreachable from the Java call path and its to-do deleted.

## Method

Tests first, one commit per rule, in the order T-212, T-339, T-340. Live Java games are collected
by the validation fixtures; to separate the rules on identical games, the fixture traces were
pickled once and replayed through the sim with each combination of rules (scratch script, not
committed). The dual-bot fire-plan games are deterministic at a pinned seed (two collections,
identical records).

## T-212: heat tolerance net of this round's heat

Java: `FireControl.calcHeatTolerance` (FireControl.java:2508-2557) = capacity −
`predictUnavoidableHeat` + 5, where `predictUnavoidableHeat` (FireControl.java:2629-2632) = `getHeat()` +
`heatBuildup` + environmental (0) + stealth (0) + `getEngineCritHeat()`. At the firing phase
`heatBuildup` holds this round's movement heat (`HeatResolver.addMovementHeat`, HeatResolver.java:76-112,
called at the end of the movement phase, TWPhaseEndManager.java:157) and the stand-up heat
(MovePathHandler.java:3133, `standingHeat()` = 1 under Total Warfare, TWRulesHeat.java:52); engine-crit
heat is added in the heat phase, so Java adds it here explicitly. Pre-merge: capacity − `getHeat()` + 5.

Sim: `firing.heat_tolerance` = capacity − (heat + `heat.movement_heat` + `heat.engine_crit_heat`) + 5;
`heat.movement_heat` is the movement / stand-up part of `apply_heat`, factored out (same numbers).

Failing before (measured, `test_val_fire_plan.py` on master `f35b93b`): plan mismatches jenner 4,
hunchback 1, trebuchet 3, preta_hunchback 1, jenner_hunchback 4 (13 of 92 phases), plus the UrbanMech
to-hit count floor. On the same pickled traces:

| Rules | jenner | hunchback | trebuchet | preta_hbk | jenner_hbk | total |
|---|---|---|---|---|---|---|
| pre-merge (master) | 4 | 1 | 3 | 1 | 4 | 13 |
| T-212 only | 4 | 1 | 0 | 1 | 0 | 6 |
| T-339 kill / crit only | 6 | 1 | 3 | 1 | 4 | 15 |
| T-212 + T-339 kill / crit | 0 | 0 | 0 | 0 | 0 | 0 |

So the two rules are both needed; neither alone matches.

Other live cases, T-212 alone (measured):

- `test_val_template_gaps.py::TestFireControlHeatBudget` rewritten: it pinned the pre-merge rule (a cold
  Jenner fires 15 heat after a jump and after a walk). Java now fires 12 both times (jump tolerance 12,
  walk 14); the sim's plan on Java's firing-time state equals Java's. Fails on master (Java 12 != 15, and
  the sim's plans add the SRM 4: 2 of 2 mismatched), passes with the port.
- `PLAN_CHOICE_RESIDUE` pins shrink and were re-pinned exactly: `water_from_bank` 4 → 2 lines,
  `deck_from_bank` 4 → 2 (the round-1 SRM 4 shots of both gone; what is left is T-339),
  `upper_floor` (building cover) 2 → 0: the Trebuchet's round-3 SRM 6 was this rule, not the pooled
  ammunition split it was attributed to.
- Not fixed by the sim and not sim rules: `test_val_pilot.py::TestGameEndPhase` (Java-only: the
  survivor no longer reaches heat 14) and the `test_val_fire_exchange.py` declared-shot count floor
  (374 for 407, unchanged: Java fires fewer shots, a coverage floor of Java's games); see below.
