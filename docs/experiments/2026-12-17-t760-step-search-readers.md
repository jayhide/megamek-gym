# T-760 / T-761 / T-762 / T-764 / T-008: the other readers of Java's list on Downtown

> **Bottom line** — *Java's step search for the other Downtown list readers* · kind `sim-port` · verdict `ported`
> **Q:** Do the enemy blocks, the scripted opponent, the deploy closure and Princess's roof jumps follow Java once they use the step search, and at what cost?
> **A:** Yes: enemy list Java's on 542 / 542 probes (was 236), her ranked jumps on 213 / 213 decisions (was 208); Locust reach input changes on 11 % of decisions, list cost +0.8 % of a step. T-008 not switched.

Date: 2026-12-17 · Status: concluded
Git: megamek-gym branch `t760-step-search-all` (off `parity-nowake` `fa66c8f`); megamek `6463b6e96d` (read only, no JVM)

## Question and rule

T-741 ([2026-12-16-t741-step-search.md](2026-12-16-t741-step-search.md)) put the RL unit's list on Java's step
search on boards with buildings, and left the other callers of the same list on the default search. Java has
one list for a mek (`RLBotClient.enumerateLegalMoves`), so each of those callers stands for it:

| Caller | The Java list it stands for |
|---|---|
| enemy reach, known / predicted reply, reply ghost (`reach.py`, `pred_reply.py`, `reply.py`; T-760) | the enemy's own RL list: where it can stand at the firing phase |
| scripted opponent (`Game._opponent_legal_moves`; T-761) | the second `RLBotClient` of a dual-bot game |
| `movement.reachable_closure` (deployment zones, the passive-start tool; T-762) | the unit's RL list, from each state it can reach |
| Princess's jumps from the street or a roof (T-764) | her `PathEnumerator`'s jump search, from the entity's elevation (MoveStep.java:3524-3541) |
| Princess's street / roof ground paths (T-008) | her `PathEnumerator` compiling from her elevation (the floor rule) |

The rule (user's standing rule): follow Java unless it costs something significant. Each switch is proved
against stored Java lists, not against the sim; a switch that costs more than about 5 % of Downtown training
speed is measured and reported, not decided.

## Tests first

`tests/test_other_unit_lists_java.py` (new, no JVM, ~30 s at `-n 3`), committed failing (`a0460da`: 20 of 21
failed):
- each reader is run on a Downtown game with `enumerate_moves` spied, and the search it asks for is run on
  Java's stored Downtown lists with Java's units in place: the 542 position probes
  (`position_probe_states.json.gz`), exact rows; the Downtown move states of the corpus slice (206) and of the
  building collection (42), end states both ways, with the residual pinned by state and mechanism
  (`END_RESIDUAL`: M-pilot-out 10, M-enemy-hex 2, rubble roll T-009 2, standing CF-0 T-763 1);
- the control: the default search (what every reader asked for before) differs on 306 of the 542 probes (4,066
  Java-only and 6,365 sim-only rows) and on 72 slice states;
- Princess's jumps (T-764): on the rank-term Downtown fixture (megamek `3954a1b63b`) every replayed decision of a
  jumper (213) ranks Java's jump set; the control (`princess_paths._own_elevation_jumps = False`, her start at
  the group's roof) brings back exactly five decisions, all sim-only jumps (30 + 12 + 18 + 12 + 12).

## What changed

- **T-760**: `reach.enemy_reachable_hexes`, `pred_reply.enemy_legal_moves` and the reply ghost's list call
  `enumerate_moves` with its default (the step search on a board with buildings).
- **T-761**: `Game._opponent_legal_moves` likewise. Its moves now carry `elevations` and are played along them
  (`Game._execute_move_steps` reads `elevations` for any unit), as Java's `MovePathHandler` plays any entity's path.
- **T-762**: `reachable_closure` runs over (hex, elevation) states: a move ending at a building floor continues
  from that floor (`elevation.move_end_elevation`), the start is seated with `Unit.place` at `hex_elevation`
  (its `UNSEATED_OK` exception in `tests/test_unit_elevation.py` removed). Pathfinder fingerprint
  `01c7b9d41b523feb` -> `197860ef6bb761bc` (`movement.py`), rebuilt; the C is unchanged. The review's
  comment-only docstring edit (branch `t760-tests`) moves it to `0d549d9e3973a716`.
- **T-764**: `princess_paths._jump_paths`: on a board with buildings her jumps (candidates and the unmoved
  enemy's end states, `candidate_end_states`) come from `inside.jump_moves` (no collapse margin), and
  `java_jump_order`'s altitude cap starts at her own elevation. Elsewhere the old code, unchanged.

## Results

### Agreement with Java (before -> after)

**T-760 / T-761 / T-762** (the same list, so one measurement). The readers' list against Java's on every
stored Downtown move state of the megamek `6463b6e96d` corpus (`runs/java_corpus/6463b6e96d`, sets `topup` and
`inside`, 5,854 states; scratch script, the corpus comparator `corpus.compare_moves`):

| Per state | Default search (before) | Step search (after) |
|---|---|---|
| destination hexes exact (the reach plane) | 5,761 | 5,841 |
| end states exact | 5,582 | 5,835 |
| variants exact | 5,112 | 5,835 |
| Java-only / sim-only end states | 605 / 1,810 | 503 / 56 |

The `probe` set's Downtown games (1,084 states): 779 -> 1,084 variant-exact. The residual after is the RL
list's own (pilot out, rubble, the enemy-hex jump, T-763).

**T-764.** Her ranked jumps against Java's on the 213 replayed jumper decisions of the rank-term Downtown
fixture: 208 -> 213 exact (84 sim-only jumps gone, none Java-only before or after). Whole ranked sets on the
fixture: same 711 -> 716, sim extra 6 -> 1, both 6 -> 6. One unmoved decision's terms became Java's with it
(`myAttackFiring` / `braveryMod` / `utility` unmoved pins 13 / 21 / 23 -> 12 / 20 / 22).

**T-008** (not switched). Her street / roof candidates were compared with the stored Java paths first:
- `test_princess_candidates.py` Downtown: enumeration equal on 245 of 251 decisions, ranked 186 of 197; every
  residual has another cause (T-521, T-643);
- the rank-term fixture: ranked set same on 716 of 723 (T-521, T-570), her pick 720 of 723.

So on what the fixtures record (end hex, facing, MP, hexes, type) her paths are already Java's. A prototype that
routes her street and roof starts through the step search (`inside.princess_moves`, as for a unit inside)
leaves every one of those counts unchanged and makes one decision worse: Downtown Preta s9 r11, a walk into the
pool at (7, 7), success probability 0.833 against Java's 0.99165, which the current code matches. Her
probability rules (the water roll as her ranker prices it) are not in `inside.princess_moves`. The fixtures keep
no per-path end elevation, so the floor rule itself (where she ends inside a building) is not measurable on them;
three post-move records show her `in_building` at elevation 0 after a street start, two of them on hexes where
the sim's board has no building (T-910). T-008 stays open with that as its next step.

### Observation inputs (T-760)

Known-reply recipe (`configs/scoreboard_retrain/<unit>_downtown.yaml` + `known_reply_channels`, fill zero),
3,000 random-legal steps per unit, the observation built twice per decision (readers on the default search vs
the step search):

| | Locust | Hunchback |
|---|---|---|
| decisions | 3,161 (1,594 moves-first) | 3,180 (1,627) |
| decisions whose observation changes | 341 (10.8 %; 21.4 % of moves-first) | 0 |
| cells changed | 10,651 of 34,982,787 (0.03 %), 31 per changed decision | 0 |
| channels | 31-35 (the reach block) | none |

The known-reply block and the base features do not change (the block reads the enemy list only for "is it
empty"). Downtown checkpoints with the reach block see different inputs on Locust-like units (fast, onto roofs).

### Speed (env steps/s, Downtown, known-reply recipe)

Paired runs in one pinned tree (`704bb55`), readers forced to the default search vs not, 1,500 random-legal steps
per sample, same seeds (the games are the same: the policy reads only the mask), three rounds, load 7-16 from
other agents:

| | Locust | Hunchback |
|---|---|---|
| env steps/s, default -> step search | 77.0 -> 76.8, 82.5 -> 82.4, 67.7 -> 69.8 | 161.7 -> 164.2, 185.6 -> 177.7, 165.6 -> 128.6 |
| the enemy list alone, same states (min of 3) | 2.07 -> 2.38 ms per call | 0.37 -> 0.48 ms |
| cost per env step | +0.15 ms of 20.1 ms (+0.8 %) | +0.05 ms of 7.9 ms (+0.7 %) |

The env pairs are within noise (the Hunchback's last pair ran under a load spike); the per-call timing on the
same states is the measurement: under 1 %. T-761 runs only in dual-bot tools and the epsilon probe; T-762 runs
once per env construction (Downtown zones: 0.04-0.44 s -> 0.10-0.91 s per unit); T-764 only for units with jump
jets (not the Locust or the Hunchback).

## Checklist

- **Parity gate** (`outcome_parity.py gate --workers 4`, 27,200 games, tree `ee764af` = T-760..T-762): every
  group off Downtown and every Princess group moved 0.0. The dual Downtown groups moved by at most 2.5 points;
  with T-761 off (tree `704bb55`) all six are at their accepted gaps exactly, so T-761 is the cause. One
  verdict: **BRANCH `dual__trebuchet_v_trebuchet__citydowntown`**: LOSS gap +7.0 -> +7.8 (z 2.6), now flagged;
  the move is 0.8 points (WIN -5.9 -> -5.5 toward Java, DRAW -1.1 -> -2.2 and CAP -1.6 -> -3.0 away), within
  the cell's sampling noise (800 sim / 400 Java games). Cause: T-761, the scripted opponent's step-search list and its execution. Mean
  |gap| per dual Downtown cell, before -> after: Hunchback 2.45 -> 2.40, Jenner 1.25 -> 1.68, Locust 1.20 -> 0.83,
  Preta 1.58 -> 1.35, Trebuchet 3.90 -> 4.63, UrbanMech 0.53 -> 0.53.
  Downtown again on the final tree (`fa798ed`, with T-764, `--only citydowntown`, 10,400 games): the same, plus
  Princess Jenner (moves <= 0.1) and UrbanMech (<= 0.5), the jumpers.
- **Game hashes** (`game_hash.py check`, tree `fa798ed`): `game_hashes.json` 62 of 320 games differ (every
  Downtown cell: hbk, jenner, jenner_sprint, preta, treb, urbie, urbie_rlphys 8 each, locust 6),
  `game_hashes_long.json` 31 of 88 (hbk 7, locust, urbie, urbie_rlphys 8). The digest folds the enemy's list
  (`reach` / `pred_reply` hooks), so every Downtown game changes digest; the step and enumeration counts are equal
  on all but one. With the readers back on the default search and `_own_elevation_jumps` off, both references are
  **IDENTICAL**: the switches are the only cause. With T-764 alone, two games change: `jenner_downtown_sprint`
  seed 1006 (31 -> 25 steps, her jump picks) and `urbie_downtown_long` seed 1001 (same length). The twelve
  Downtown cells were re-recorded on `fa798ed` and spliced in, headers left alone; one reward digest changed (the
  Jenner sprint game).
- **Behaviour diff** (`behaviour_diff.py --base parity-nowake --head fa798ed`, base `c5ec83b`: one commit past
  `fa66c8f`, workstation code only; expect clauses for the Downtown reach planes and Princess's jumpers): **no
  change** in any family on all 1,083 states, so no UNEXPECTED line and no MOVED group to name. Its grid has no
  Downtown state where the enemy's destination set differs between the two searches (the Locust mirror's
  random play, 11 % of decisions above) and no jumper on a roof lower than its group's, so it does not see
  either change: T-911.
- **Passive starts (T-762)**: the deployment zones after the connectivity filter are identical before and after
  for all six units, five survey boards and four strips (120 lists), so the strips `princess_start_hexes.py`
  measures are the same. Its games (Princess against a unit standing still) call none of the T-760 / T-761 /
  T-762 readers; T-764 enters them for the jumpers. Sim side rerun for City (Downtown), Jenner and UrbanMech,
  k = 6, one stream, trees `704bb55` (before, for these games) and `fa798ed`: Jenner 6 of 456 games differ,
  UrbanMech 0; no hex's no-contact count changes. The other four units' games are unchanged by construction.
  So no start would be asked of Java differently and the excluded list would not change (not changed).

## Behaviour changes (Downtown only; every other board takes the old code)

- Enemy reach planes (channels of the reach block) on moves-first decisions: the enemy's destinations and the
  per-candidate range / LOS statistics over them. Checkpoints trained with `enemy_reach_channels` on Downtown see
  different inputs (Locust 10.8 % of decisions). The known / predicted-reply blocks: the predicted block's
  movement-state guess reads the enemy list (`cheapest_moves_by_hex`); the known block only its emptiness.
- The reply ghost diagnostic (`princess_reply_ghost`): the same enemy list for its movement-state guess.
- Scripted opponent (`opponent_move_source: legal`, dual-bot tools, the `opponent_move_epsilon` k = 0 probe): the
  list, its probabilities, and the dice of its moves (basement, wall, roof collapse and backward elevation rolls
  on its street and roof moves, as the RL unit's since T-741).
- `reachable_closure`: more states expanded (floors); the deployment zones of every unit, board and strip are
  unchanged (120 of 120 zone lists identical).
- Princess (Downtown): her jumps and the enemy's jump end states she estimates (`candidate_end_states`), and the
  order of her jumps for ties. Jump-capable units only (Jenner, UrbanMech).
- `game_hash`: every Downtown cell's digest folds the enemy list, so every Downtown game's digest changes
  (62 + 31 games, re-recorded).
- Tests re-pinned: `test_princess_rank_terms_terrain.py` (Downtown ranked set 711 / 6 / 6 -> 716 / 6 / 1; unmoved
  `myAttackFiring` 13 -> 12, `braveryMod` 21 -> 20, `utility` 23 -> 22), `test_unit_elevation.py` (the closure's
  `UNSEATED_OK` exception gone: the probe is seated now). Tools: none changed.

## Validation run

- `tests/test_other_unit_lists_java.py` (failing first, then 23 passed); the Princess files and
  `test_self_consistency.py` (810: 4 pin failures before the re-pin above, then pass), `test_game_hash.py`,
  `test_reply_equivalence.py`, `test_reach.py`, `test_known_reply.py`, `test_pred_reply.py`, `test_reply.py`,
  `test_opponent_epsilon.py`, `test_deploy_connectivity.py` (201 passed); the unit suite at `-n 3` on `9c778ce`: 4,762 passed, 1 failed (`test_coverage_requirements.py`, fixed by `c5ec83b` on `parity-nowake`, merged; then 193 passed with `test_workstation.py`).
- Scratch measurements (not in the repo): the corpus comparison, the observation diff and the speed pairs, the
  T-008 prototype, the passive-start rerun. Numbers above are all measured on the named trees; none estimated.

## Next steps

- T-008: kept open (above). T-910: the board difference behind two of the three records.
