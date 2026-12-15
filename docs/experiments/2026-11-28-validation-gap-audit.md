# Validation-gap audit: what the reviews of 2026-11-28 caught that the tests did not

> **Bottom line** — *Validation-gap audit* · kind `validation` · verdict `decided`
> **Q:** Which test should have caught each error the day's code reviews found, why did it not, and what would?
> **A:** Seven structural gaps (pristine-state coverage, one-sided comparisons, proxies, no scope check, no whole-game or speed gate, no suite-integrity check, unvalidated tools); led to a ten-item costed plan.

Date: 2026-11-28 · Status: concluded 2026-11-28 — **the suite compares the states its authors arranged, in one direction, and nothing stands between a port and its review but the author.** Of the 19 findings audited (4 more were found while auditing; a finding can sit under two gaps), 7 trace to state coverage (pristine units on dry open ground, Woodland), 5 to one-sided comparisons, 4 to proxies or floors, 4 to changes outside a port's declared scope, 3 to missing gates (whole-game, speed), 4 to suite integrity. A no-JVM run of the suite's own legal-move validator over 36 stored Java games (602 observations) found Java-only end states in 10 observations, 9 of them in states no fixture covers (prone on pavement, on a building hex, pilot out), and sim-only ones in 114. Plan: 10 items, ranked and costed; no test written here
Git: entry on master `23e3b73`; branches read: `skid-rule` `e851b09` (+ the uncommitted fallback removal in its worktree, read only), `princess-unmoved` `2660e16`, `water-cover` `f746476`; megamek `ce1c938d5f` (read only, no JVM started)

## Question

User direction 2026-11-28: "If we're catching errors in review, we should also probably be asking ourselves
if we ought to have caught those errors with validation tests." Four independent code reviews of sim rule
ports found real errors today that the unit and validation suites passed. For each finding: which existing
test should have caught it, why it did not, what would. Then: the few structural gaps behind them, and a
ranked, costed plan. Analysis and design only: three branches are about to be integrated, so every proposed
test names the tree it should be written against.

## Method

Every finding was checked in the code, the branch diff or the entry before it was analysed (section
"Corrections to the finding list" says where the assignment's summary was off). Two things were measured
here, both without a JVM, on the main checkout's virtualenv and a `git archive` of `skid-rule` `e851b09`
in the session scratchpad (`audit/`, pure-Python pathfinder):

- **M1, suite integrity**: an AST scan of every `tests/**/*.py` on master, the three branches and
  `4b836e3` for a test name defined twice in one scope.
- **M2, two-sided legal moves on stored Java observations**: the suite's own
  `tests/sim_validation/test_legal_moves.validate_legal_moves` (and a classification of the sim-only end
  states by Java's `pre_filter_legal_moves` verdict) on data other agents collected today and left in the
  scratchpad: the pristine all-hex probes of the skid port (`skid/probes/`, Trebuchet on City (Downtown)
  and BattleForce 2, 271 probes each) and its 36 dual-bot Java games (`skid/java/`, six units, both boards,
  no weapon fire, units prone and damaged by their own skids; 602 observations compared, 14 partial-move
  observations skipped as the suite skips them).

Everything else is read from the code, the entries and the commit messages, and cited.

## 1. Finding by finding

"Should have" names the test whose subject the error was; where none exists the cell says so.

### Skid rule (`skid-rule`)

| # | Finding (verified at) | Test that should have caught it | Why it did not | What would |
|---|---|---|---|---|
| S1 | `movement._turned_safe_run` (`c57b93e`): an invented last fallback that made up run paths; per the removal's own measurement it fired only in damaged states (a few percent of Locust decisions on paved boards) and added 10–25 run variants per list that Java does not offer, some illegal in Java (run after entering water). M2: with and without it the pristine probes are identical | `test_val_skid.py`, `test_val_bf2.py::TestBF2FallToleranceOnTheBase`, `test_val_legal_moves.py` tier 1 | **One-sided + state coverage.** `test_val_skid.check_probes` loops over *Java's* moves only, pristine units. The all-hex probes assert `tier2_passed` (no Java-only), one facing, pristine. The gyro probes do hold a sim-keeps-what-Java-drops check, but only for variants that "cannot touch a paved road" (`off_road`), i.e. exactly not where the fallback fires. Tier 1 (sim-only legality, `validate_moves`) runs on 7 traces, all pristine or prone-only units on Woodland / Desert Mountain 2 (no pavement), and asks Java "is (x, y, facing) reachable", not "is this variant in your list" | Plan 2: two-sided list comparison (end states and variants) on stored Java observations of damaged / prone units on paved boards, residual sim-only sets pinned by cause |
| S2 | 8 Java end states missing from the RL list with a gyro hit (`58d95e8`, pinned in `test_val_bf2.py` `GYRO_SKID_PATH_GAP`) | `test_val_bf2.py` gyro probes | **It did catch it** — the only damaged probe set in the suite (84 probes, Trebuchet, facing 3, dry hexes within 2 of BattleForce 2's water, built for the water roll, on the road by accident). No such set exists for a hip hit on pavement, any other unit, Downtown, a prone unit | Plan 2 (state classes sampled from whole games, not one hand-built set) |
| S3 | `class TestCorrectProb:` header deleted by `4b836e3`; `TestOracleHex.test_config` shadowed by the orphaned `test_config`, one test fewer collected, nothing red | none exists | **No collection-integrity check.** M1: the scan finds exactly this on `4b836e3` and nothing on master or the three branch heads | Plan 1a (AST duplicate-name test, < 1 s) |
| S4 | Oracle-hex bound `n_hit / n_valid > 0.9` restricted to rounds without a fall; run-dependent counts in `test_val_skid.py` turned into floors (`58d95e8`) | — (the tests themselves were weakened) | **No assertion-delta at review**, and the live-JVM fixtures are not reproducible, which is what turns pins into floors (118 `>=` / `> 0` asserts in `tests/test_val_*.py` on master) | Plan 1b (assertion-delta report for the reviewer) + plan 2 (stored fixtures can be pinned exactly; live ones cannot) |
| S5 | After the port Trebuchet / Preta Downtown DRAW gaps to Java are +29.1 / +13.4 (were +2.2 / −11.3) | none: whole-game parity is a tool (`tools/validation/outcome_parity.py`), not a gate | **No whole-game gate.** It was seen because this experimenter pre-registered a re-read; nothing requires one, and the Java records sit in gitignored `runs/outcome_parity/` | Plan 3 (parity gate with an accepted table) |
| S6 | Per-step slowdown on paved boards (review: 1.25–2.4×; `e211acb` then: Locust Downtown 12.4 → 8.6 ms, Locust BattleForce 2 31.7 → 21.2) | none: `game_hash.py time` exists, no reference, not required | **No speed gate.** The pre-port ms / step is recorded in no entry or commit | Plan 5 (paired timing against the base ref) |
| S7 | Unported neighbours undocumented until review: skid through a unit, roof collapse, bridge-deck fall height, water depth in the drop, movement-phase game end; side effects on the reach channels and walk paths (`c57b93e` message) | none | **No declared-boundary bookkeeping.** The entry template has no "where the port stops" section; nothing diffs the port's behaviour against master outside the rule; the sim does not count how often a game reaches an unported branch (added for skid stops only in review: 124 unit stops in 13,834 failed checks) | Plan 4 (behaviour diff by state class) + plan 8 (template section, `unported` counters) |

### Princess unmoved-enemy estimate (`princess-unmoved`)

| # | Finding | Should have | Why not | What would |
|---|---|---|---|---|
| U1 | The enemy-damage half of the estimate is pinned only through the path's rank | `test_princess_unmoved.py` | **Proxy quantity.** The bridge's `rl.debug.paths` dump writes rank and `getExpectedDamage()`; `enemyDamageTaken` goes into the score map, which the dump does not write (entry, "Review round") | Plan 7 (bridge: dump the score terms per path; megamek change) |
| U2 | 143 decisions compared modulo 50 | same | **Proxy quantity**: a known residual (the facing term) folded into the comparison instead of pinned as an exception set | Fixed in review (805 of 805 exact). Rule in plan 1b: a comparison is exact or an exception set with counts |
| U3 | Filters silently dropped fixture decisions (805 kept of 2,212; 211 `MoveToContact` decisions among the dropped) | same | **No filter accounting**: a comparator that skips returns nothing about what it skipped. The dropped class is the one where the sim is known to differ (the Downtown pocket, the parked Jenner) | Plan 2's comparator contract (compared / skipped by reason, pinned for stored fixtures); fixed for this file in review |
| U4 | Causes asserted in test comments that nobody verified (`KNOWN_ABOVE`) | — | Comment, not check | Review rule: an exception set carries a checked cause or the word *unverified* (done in review) |
| U5 | The port shifts the inputs of the opt-in reply blocks (AMS, facing); not recorded | `test_reply.py` / `test_pred_reply.py` pin layout, not values across a change | **Outside declared scope**, same shape as S7 | Plan 4 (observation diff by channel against the base ref) |

### Water cover and prone LOS (`water-cover`)

| # | Finding | Should have | Why not | What would |
|---|---|---|---|---|
| W1 | The defect itself: +1 to-hit for a target standing in depth-1 water shot from the bank, for months; 393 of 3,723 BattleForce 2 to-hit numbers differed on sim `62c2d34` (341 of them this case; the rest bridge deck, both in water, prone heights) and 153 lines Java blocks | `test_val_fire_plan.py` (`_compare_to_hit`), `test_val_combat.py`, `sim_validation/test_firing.py` | **State coverage, and data collected but not compared.** The fire-plan fixtures are Woodland (plus Desert Mountain 2 edge-line pairs); the to-hit comparators run on `firing_patrol_trace` (Woodland), `downtown_damaged_trace` and the duel fixtures, none with a unit in water. Four BattleForce 2 traces with weapon fire exist (`water_heat`, `water_fall`, `water_entry`, `aim_cover_water`), one of them Princess shooting at a Trebuchet standing in depth-1 water — each is read only by the test written for it (heat, falls, piloting, the aim decision) | Plan 2: the to-hit / LOS / fireability comparator on every stored observation with a firing report (this is how the port found it: 8,136 numbers from 320 carried games, no JVM) |
| W2 | Unlisted change to prone units on building roofs (fixed `f746476`, `TestRoofUnchanged`) | none | **Outside declared scope** | Plan 4 — `TestRoofUnchanged` *is* a hand-written behaviour diff against master over 133 roof hexes |
| W3 | `compare_reports` skipped weapons Java rules out, so an extra sim shot passed (fixed `f746476`: `sim_only` pinned per duel) | `tests/sim_validation/water_cover.py` | **One-sided** | Plan 2's comparator contract (both directions, by construction) |
| W4 | Firing draws the line at the units' true heights; observation `has_los` / cover features, `reach.py`, the cover reward gate and the RL fire gate read the standing-height table (BACKLOG rows of `f4c443b`) | none | **No self-consistency test**: two code paths in the sim answer "is there a line" and nothing compares them | Plan 6 (sim self-consistency properties, no JVM) |

### Measurements of the day

| # | Finding | Should have | Why not | What would |
|---|---|---|---|---|
| M-1 | Outcome parity's "armed" counter counted a bin in a destroyed location as usable: Java's observation writes `getBaseShotsLeft()` (`ObservationBuilder.java:631`), the sim zeroes the bin. 72 % of a +12.7-point fire-rate gap was the counter | `test_outcome_parity.py`; `test_val_decision_state.py` ("every observation's units exact") | **Instrument not validated; state coverage.** The panel quantities are tested for shape on synthetic records; the observation comparison runs on games without a destroyed location | Plan 10 (bridge writes usable shots; the panel computed on one game both ways must be equal) |
| M-2 | Princess against a parked unit: the same parking script reads +15.4 win points on BattleForce 2 and −21.8 on Woodland, sim vs Java | `test_princess_candidates.py`, `test_princess_herding.py`, the outcome-parity readings | **State coverage of the Princess fixtures + no gate with a parking policy.** Per-decision fixtures: BattleForce 2 43 and Downtown 80 of 727 path decisions, 0 of 2,212 herding decisions, 0 physical / tie / melee (all Woodland); `MoveToContact` decisions are filtered out. Every outcome-parity cell used one engage policy until today | Plan 3 (parking cells in the gate; the Java records now exist) + plan 7 |
| M-3 | The validation suite's pytest process reaches ~8 GB RSS (10–13 min, 185–195 tests today), so two suites cannot run at once | — | `conftest._all_traces` is one session-scoped dict of every raw observation of every collection task; the five skid probe sets alone pickle to 630 MB | Plan 9 (disk-backed trace cache, released per module) |

### Not on the list, found while auditing

| # | Finding | Why it matters here |
|---|---|---|
| A1 | **M2, pristine probes.** Trebuchet, City (Downtown): 1,982 sim-only end states against Java's 16,761 on 120 of 271 probes — 1,952 of them from a probe standing on a building hex (Java filters `building_collapse`), 29 from 13 of 136 dry starts. BattleForce 2: 384 against 52,460 on 40 probes — 199 from the one bridge-hex probe, 167 from 24 of 30 depth-1 water starts, 18 from 15 of 240 dry starts; Java's verdict on them: `building_collapse` or `illegal` (`run-prohibited(backward)`, `run-prohibited(water)`). Java-only: 0 | These probes run in every validation session and pass: tier 2 is one-sided by design ("sim-only hexes are acceptable — their legality is already verified by Tier 1"), and tier 1 never sees a probe. Whether each class is a real difference or a probe artefact (a 50 t mek placed on a roof) is not established here; the point is that nothing counts them |
| A2 | **M2, whole-game states** (602 observations, validator's (x, y, facing) sets). Standing on open or paved ground (502 obs): Java-only in 1, sim-only 412 end states in 59. **Prone on pavement** (35 obs): Java-only 85 end states in 3 (Jenner). **On a building hex** (24 obs, Jenner / Locust after skids, includes Java's unit-inside-a-building states): Java-only 438 in 4, sim-only 450 in 24. **Prone on BattleForce 2's bridge deck** (10 obs, 2 Locust games): Java offers the single stay move for the rest of the game (every other path `building_collapse`), the sim 397–462 end states. **Prone, pilot unconscious, in depth-1 water** (1 obs): Java 82 end states, the sim 1 | Leads, not diagnosed (some are the declared skid boundaries; the bridge-deck case may be the bridge's own collapse filter). All of them are in states no probe or trace covers, and the comparison took ten minutes on data already on disk |
| A3 | On a behaviour-changing branch the unit suite is red by design: `princess-unmoved` carries 15 expected `test_game_hash.py` failures until the batched re-record, `water-cover` 36 of 296 gate games | "The suite passes" is not available as a review precondition, and a 16th failure is found by counting |
| A4 | Every full-observation Java record used today (the 320 UrbanMech games behind W1, the 36 skid games, the probe sets, the water duels, the pocket collection) lives in the session scratchpad, which a reboot clears; `runs/outcome_parity/` (926 MB, summary rows only) is gitignored and exists on the workstation alone | The data the cheapest checks need is not kept |

## 2. Structural gaps

Each stated once; the findings it explains in brackets.

**G1. Java comparisons cover the states their authors arranged** [S1, S2, W1, M-1, M-2, A1, A2, and the
earlier ultra-rough and Preta heat-sink errors]. Of about 69 collection tasks in `tests/conftest.py`, some 14 are on
BattleForce 2, 3 on Downtown, 5 on Desert Mountain 2, the rest on Woodland; the all-hex probes use one facing and pristine units;
one probe set has a damaged unit; no fixture has a prone unit in water, a unit on a roof after a fall, or a
damaged unit on pavement. Whole games reach those states every few rounds (A2: 100 of 602 observations
are prone or on a building / water hex). The fixtures are hand-built one rule at a time, so a rule
is compared where its author thought to look, and the comparators that exist (to-hit, LOS, legal moves,
crippled flag) are each wired to a handful of traces instead of to every trace (W1's
`aim_cover_water_trace`).

**G2. Comparisons run in one direction** [S1, W3, U3, A1, A2]. "No Java move is missing" is asserted on
every probe; "the sim offers nothing Java does not" on seven pristine traces, by reachability and not by
list membership. The doctrine behind it (the RL list as a superset whose extras are legal) was written when
the list was built as a superset; it is now the reason an invented fallback, an extra sim shot and 2,366
unexplained end states pass. A comparator that iterates over Java's records cannot see a sim-only one, and
one that skips without counting cannot see what it skipped.

**G3. Proxies instead of the quantity, floors instead of pins** [U1, U2, S4, M-1]. Rank for a damage term,
`% 50` for a rank, a hit share for a per-round identity, a pooled ammunition count for "armed", `>=` for a
count. Two causes: the bridge does not expose the quantity (U1, M-1 — both need a megamek change), and
live-JVM fixtures are not reproducible, so a count can only be a floor. Stored Java records can be pinned
exactly; that is the difference between `test_skid.py` (371 of 371) and `test_val_skid.py` (floors).

**G4. Nothing checks a port against its own declared scope** [S7, U5, W2, W4, the `end_cause`
reclassification]. A port changes shared functions (`LosTable`, `_search_outputs`, `firing.py`) and its
tests pin the rule it meant to change. What else changed — roofs, the reach channels, the reply blocks'
inputs, the observation's line of sight — is found by a reviewer reading the diff, or not. `game_hash`
says that 36 of 296 games changed, not in which kind of state. And where a port stops short of Java (a
skid into a building) the sim does not count how often play gets there.

**G5. No gate between a port and the whole game, or the clock** [S5, S6, M-2]. Outcome parity found three
errors on 2026-11-25 that piecewise tests had passed, and today the Downtown stall and the parked-unit
gap, each time because an experimenter chose to run it. The existing BACKLOG row ("Outcome parity: rest of
the grid and a regression gate", proposed 2026-11-25) names the gate; it was never built. Speed has a tool
and no reference.

**G6. The suite does not guard itself** [S3, S4, A3, M-3]. A deleted class header, a loosened bound and a
count turned into a floor all leave the suite green; a branch that changes behaviour leaves it red by
design; at 8 GB and 10–13 minutes the validation suite is run once per review round, by one agent at a
time.

**G7. Instruments are trusted without a check** [M-1; `end_cause`'s 0x0110; U4]. The panel quantities of
`outcome_parity.py` are defined on observation fields that mean different things on the two backends
(base shots vs usable shots). One finding only; listed because a wrong instrument costs a whole
investigation (the AC/10 entry) before it is suspected.

Dropped from the assignment's candidate list: none. Merged: "quantity-level pins vs proxies" and
"floors" into G3; "test-collection integrity" into G6. Added: collected-but-not-compared data (in G1),
filter accounting (in G2), instrument validity (G7), the red-by-design branch suite (in G6), the Java
records' durability (A4, plan 2).

## 3. Plan, ranked

Ranked by findings explained per unit of cost. Costs are estimates: agent-hours of implementation; JVM
minutes are one-off collections (per megamek hash) unless stated; "suite" is what the default unit run or
the `-m validation` run gains. **Written against** names the tree: nothing here should be written before
`skid-rule`, `princess-unmoved` and `water-cover` are integrated, except where it only adds new files.

| # | Item | Concretely | Java data | Cost | Would have caught today | Written against |
|---|---|---|---|---|---|---|
| 1 | **Suite-integrity guard** | (a) `tests/test_suite_integrity.py`: AST scan, no test or test-class name defined twice in one scope (the M1 script). (b) `tools/validation/test_delta.py <base-ref>`: test IDs present on the base and gone on the branch, and every changed / removed `assert` line in `tests/`, with `==` → `>=` and narrowed denominators flagged; its output goes in the experimenter's report and the reviewer's brief. (c) convention: a comparison is exact or an exception set with a count and a checked cause | none | 1.5 h; 0 JVM; unit suite +1 s | S3 automatically; S4, U2 put in front of the reviewer in one screen | any tree (new files only) |
| 2 | **Java state corpus + two-sided comparators** | (a) Preserve today's full-observation records (A4) in `runs/java_corpus/<megamek hash>/` now. (b) `outcome_parity.py --keep-obs`: store each observation's `units`, `firing_report`, and for a stratified sample (every prone / damaged / water / building / bridge / pavement decision, 1 in 10 others) the legal moves as end state, MP, hexes, success probability and `pre_filter_legal_moves` verdict, packed as `princess_path_states` is. (c) `tests/sim_validation/corpus.py`: comparators with one contract — both directions, exact, returning compared / skipped-by-reason counts — for the legal-move list (the validator of M2 plus variants), per-weapon to-hit / LOS / cover / fireability (`water_cover.compare_reports` generalised), `Unit.is_crippled`, MP. (d) `tests/test_java_corpus.py` (no JVM): every comparator on every record of a slim checked-in slice `tests/data/java_corpus_*.json.gz`, residual classes pinned by state class, count and cause; one seeded-error control per comparator (re-add the water +1: must fail). (e) the full corpus run as a tool on demand | scratchpad today: 36 skid games with legal moves (226 MB pickled), 320 UrbanMech games with firing reports (217 MB), 5 probe sets. New: ~40 `dual` games per unit × board with fire, six units, five boards ≈ 1,200 games, ~30–40 JVM min at 8 lanes; Desert Mountain 2 and Grasslands have none | 8–10 h; 40 JVM min; unit suite +30–60 s at `-n auto`; fixture ≤ 3 MB; validation suite unchanged | W1 (months earlier), W3, S1, S2's siblings, U3's shape, A1, A2; makes pins of S4's floors | master after all three merges (touches `movement`, `firing`, `los` consumers) |
| 3 | **Whole-game parity gate** | `outcome_parity.py gate`: a reference set (stored Java cells + their meta) under `runs/outcome_parity/reference/` with a checked-in manifest and accepted table `docs/experiments/parity_accepted.json` (cell → WIN / LOSS / DRAW / stalled gaps, branch A / B, attributed cause for B); sim-only replay of every cell; a cell whose branch changes or whose gap moves ≥ 5 points must be named in the port's entry with a cause or a BACKLOG row before review. Engage **and** parking policy cells. Not a pytest: statistical, and a port may rightly move a cell away from Java by unmasking another gap (S5 did) | exists: Downtown + BattleForce 2 six units both arms (`skid-cells-8d67aeb`, `locust-downtown-a210803`), Woodland six mirrors (`leg-rule-nowithdraw`), Jenner parking BattleForce 2 / Woodland (`parking-e79768e`). Missing: Desert Mountain 2, Grasslands (~2 h Java a board, optional) | 4 h; 0 JVM to start; ~15 min sim per branch at 4 workers (the skid re-read: 15,600 games in 13 min) | S5 as a condition instead of a choice; the water port's parking move (76.4 → 66.8); M-2 once the parking cells are in | master after the merges (the accepted table is recorded on the integrated sim) |
| 4 | **Behaviour diff by state class** | `tools/validation/behaviour_diff.py <base-ref>`: the base tree (`git archive` to a temp dir, subprocess) and the working tree evaluated on one generated grid — `firing.unit_los` / `compute_to_hit` over hex pairs × {standing, prone} per board; `enumerate_moves` over hexes × facings × {pristine, gyro, hip, prone}; the env observation by channel over seeded states — and the differences reported **by state class** (terrain at each end, prone, building, water, bridge, damage, channel). The entry lists the classes it intends; any other is a finding before review. Plus `tests/data/game_hashes.changed.json` on a behaviour branch: the cells expected to differ, asserted exactly, so the unit suite is green and "no Woodland cell changed" is a checked statement | none | 5 h; 0 JVM; 2–5 min per branch, not in the suite | W2, U5, S7's side effects (reach channels, walk paths), W4 at introduction, A3 | master after the merges |
| 5 | **Speed gate** | `game_hash.py time --against <base-ref>`: base and candidate interleaved in one invocation, compiled pathfinder for both, 4 paved + 2 open cells, ratio of medians; ≥ 1.10 on any cell is stated in the entry. Paired because absolute ms / step on a contended machine is noise | none | 2 h; 0 JVM; 3–5 CPU min per branch | S6 before review | master after `skid-rule` (its timing hooks) |
| 6 | Sim self-consistency properties | `tests/test_self_consistency.py` (no JVM): where two code paths answer one question the answers agree on seeded states, or the differing state classes are pinned: observation / reach / cover-reward line of sight vs `firing.unit_los`; the RL list's success probability vs Princess's for the same path; every offered move, executed with the dice forced to succeed, ends on its offered hex and facing | none | 3 h; unit suite +15 s | W4; the class of S1 (a move offered that the engine or Java would refuse) | master after `water-cover` |
| 7 | Princess score terms per path, on every board | megamek: `Princess.rlPathsDump` writes the ranker's score-map terms per ranked path (**bridge change**, ~20 lines, recompile, commit in both repos); recollect the herding fixture with BattleForce 2 / Downtown / parked-enemy decisions and keep `MoveToContact` decisions as a counted class; tests compare each term exactly | new collection, ~30 JVM min; `runs/princess_paths/` has rank and expected damage only | 4 h + bridge; unit suite +5 s | U1; M-2 per decision | master after `princess-unmoved` |
| 8 | Declared-boundary bookkeeping | `TEMPLATE.md`: "Where the port stops" and "Side effects outside the rule" sections, filled before review; `Game.unported[name] += 1` at every stop-short branch (skid into a building / unit, hull breach, underwater weapon, roof collapse, movement-phase game end), reported per cell by `outcome_parity.py` as the skid stops are since `c57b93e` | none | 2 h | S7 named and sized by the author, not the reviewer | master after `skid-rule` |
| 9 | Validation-suite memory | `_all_traces` → a disk cache per task keyed by megamek class hash + task spec + seed, loaded per module and released; deterministic dual-bot and probe tasks reused across sessions (extends the existing BACKLOG row) | none | 3 h; validation suite RSS ~8 GB → under 2 GB expected, time lower on a warm cache (not measured) | M-3; lets a reviewer and an experimenter validate at once | master after the merges (`conftest.py`) |
| 10 | Instrument check | megamek: the observation's ammo entries carry usable shots or a `destroyed` flag (**bridge change**; BACKLOG row exists); `tests/test_val_decision_state.py` gains one replayed dual game with an injected destroyed torso; the outcome-parity panel computed from the Java record and from the sim replay of the same game must be equal | 1 fixture, +20 s validation | 2 h + bridge | M-1 | master after the merges |

Order of work: 1 and 2(a) at once (minutes to an hour, no conflict); 3, 5 and 8 right after integration
(they are the pre-review checklist every next port needs); 2(b–e) and 4 next (the two that turn review
findings into failing checks); 6, 7, 9, 10 as the lines they serve come up.

Items that need a megamek bridge change: 7 (score terms in the path dump), 10 (usable shots). Item 2 needs
none: the legal moves already carry `path_steps`, `success_probability` and the pre-filter list
(`-Drl.debug.moves`, on by default).

## 4. What not to do

- **More hand-built live-JVM fixtures, one per rule.** Each adds a JVM, 10–20 s and memory to a suite at
  8 GB and 10–13 min, and pins the case its author thought of — G1 is the result of about 69 of them. New Java comparisons go
  through the corpus (collect once per megamek hash, compare without a JVM).
- **All hexes × six facings × six units × five boards × damage states as live probes.** The five skid probe
  sets are 630 MB for one facing of pristine units. Sample the states whole games reach, and store them.
- **Outcome parity inside pytest with tolerances.** It is statistical; `test_statistical.py` was that
  (removed `c7f1223`), and a tolerance is what the cross-validation rule forbids. A gate with an accepted
  table and a written cause per movement is the form that fits.
- **Whole-game exact replay against the real Princess.** Her ties break on identity hashes; not
  reproducible even seeded (`tests/sim_validation/coverage.py`). Per-decision fixtures and distributions
  are the two forms available.
- **Asserting RL list = Java list everywhere before the residual is classified.** M2 shows thousands of
  sim-only end states today; a blanket assert would be switched off within the day. Measure, classify,
  pin by cause, shrink.
- **An absolute ms / step threshold**, a line-coverage target for `megamek_gym/sim/` (it says nothing
  about which Java states were compared), or mutation testing of the whole sim (hours per run). The cheap
  form of the last is in item 2: one seeded error per comparator.
- **Re-recording game hashes as evidence.** They detect change; they say nothing about Java.
- **A Java re-collection per branch.** Java records belong to a megamek hash; a sim change needs the sim
  side only (seconds to minutes a cell).

## Corrections to the finding list

- **`TestCorrectProb`**: the test that stopped running was `TestOracleHex.test_config`, shadowed by the
  orphaned `test_config`; `TestCorrectProb`'s own tests kept running under `TestOracleHex`.
- **"Probe pristine units"**: `test_val_bf2.py` does have damaged probe sets (gyro, hip) and a
  sim-keeps-what-Java-drops check; the check is restricted to variants off the road. `test_val_legal_moves`
  tier 1 includes a prone trace. The one-sidedness holds as stated.
- **"The port made two cells worse"**: the DRAW gap, yes for the Trebuchet (+2.2 → +29.1); the Preta's
  went from −11.3 to +13.4 (the same size, the other sign) and its LOSS gap improved (+10.9 → −6.1). The
  follow-up entry attributes the stall to Princess's unported `MoveToContact`, a gap the missing skid rule
  had masked, not to an error in the port.
- **The 1.25–2.4× slowdown** could not be verified: no entry or commit records the pre-port ms / step
  (`e211acb` gives the figures before and after its own fix only). Not re-measured here (machine contended).
- **"393 of 3,723"** is every off-surface difference; 341 are the water +1.
- **"Fixtures all on Woodland"**: the fire-plan fixtures are Woodland plus Desert Mountain 2 edge-line
  pairs; none has water. The suite does collect four BattleForce 2 traces with fire; none is read by a
  to-hit comparator.
- **The ammo counter**: the root is the bridge's field (`getBaseShotsLeft`), so the fix is on the Java
  side as much as in the counter.
- **`_turned_safe_run` "only for damaged units"**: taken from the removal's own measurement in the skid
  worktree (uncommitted at the time of writing); M2 confirms the pristine half (no change on 542 probes).

## Conclusion

Yes: most of today's review findings were catchable, and by few mechanisms. Three cover 11 of the 19
audited (S1, S2, W1, W3, U3; S7, U5, W2, W4; S5, M-2): stored whole-game Java states under two-sided comparators (the form that found the water +1 once
someone pointed it at BattleForce 2), a diff of the port against its base by state class, and the
whole-game re-read as a condition of review. The rest are an hour or two each. What the reviews did that
no test will is read a fallback and ask whether Java has one; the plan's aim is that the reviewer's time
goes there and not to counting tests.

## Addendum: item 3 built (2026-11-28, branch `parity-gate`)

`outcome_parity.py gate` / `reference build` (`tools/validation/parity_gate.py`). Departures from the
plan's wording: the reference is a checked-in summary (`tools/validation/parity_reference.json`, built
from the stored records under `runs/outcome_parity/` named in `parity_sources.json`) rather than the
records themselves, so the gate runs on a fresh checkout and on the box; the accepted table is per
group (arm, units, board, policy, start pairs pooled with equal weights) with WIN / LOSS / DRAW / CAP
(round cap) gaps; branch A = no quantity flagged, B = a known gap with its cause, printed on every run.
The scratch parking wrapper is the tool's `--policy park:X,Y`. First table on `batch-integration`
`55be2c4`: 22 (A), 11 (B); details in the BACKLOG row. The ammunition rows of the panel are left out
(Java counts bins in destroyed locations).

## Next steps

BACKLOG rows proposed 2026-11-28, one per plan item (item 9 is the existing row "Validation suite memory:
one at a time on the workstation", named in item 10's row). Leads from M2 (A1, A2) are a row of their own:
they are unexplained differences in the RL legal-move list, to be classified with item 2's comparator
before anything is changed.
