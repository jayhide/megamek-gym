# Java state corpus and two-sided comparators (validation-gap audit, plan item 2)

Date: 2026-11-29 · Status: in-progress — design committed before the first comparison run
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

## Results

(to be written after the first full comparison run)
