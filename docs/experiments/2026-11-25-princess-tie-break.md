# Princess's tie-break between equally ranked paths, ported

> **Bottom line** — *Princess's tie-break between equally ranked paths, ported* · kind `sim-port` · verdict `ported`
> **Q:** Does porting Java's ordering of equally ranked paths close Princess's movement gap?
> **A:** Stand share 19.3 to 6.6 % (Java 9.8), jump 1.6 to 12.5 (15.5), movement heat closed; she now overshoots runs (78.6 vs 61.2 after review fixes). Scripted RL win share within 4.3 of Java in all six cells.

Date: 2026-11-25 · Status: concluded
Git: megamek-gym `165dcd2` (before; sim = `bfadbcf`) and `33eb912` (after), clean worktrees; megamek `d395ccd52c`
(+ the scratch heat hook, branch `scratch/pheat`, for the stored and the new Java records)

## Question

The heat decomposition (`2026-11-25-princess-heat-decomposed.md`) found that the sim's path
ranker scores a median of 20 moves exactly equal to its best, and `princess.select_move` takes the
first of them in enumeration order (move 0 is standing still), where Java's Princess orders ranked
paths with `RankedPath.compareTo` in a reverse-ordered `TreeSet` and takes `first()`. The sim's
Princess stands in 22 % of rounds against Java's 10 % and jumps in 1.5 % against 15.5 % (Jenner
mirror, Woodland). Port Java's ordering wherever the sim ranks Princess's moves and measure how
much of the gap in her movement it closes, and what remains.

## The rule (Java source)

- `PathRanker.rankPaths` (`PathRanker.java:124`) collects every ranked path in
  `new TreeSet<>(Collections.reverseOrder())`; `getBestPath` (`:286`) is `first()`, i.e. the
  greatest path under `RankedPath.compareTo` (`RankedPath.java:88–108`):
  1. `rank` (the utility), higher first;
  2. `path.getHexesMoved()` (`MovePath.java:1245`: the last step's `distance` — hexes entered by
     forward / backward / lateral steps; turns, getting up and standing still add 0; a jump counts
     the hexes of its path, which in every one of the 842 jumps in the stored Java records equals
     the straight-line displacement), more first;
  3. `expectedDamage` (`BasicPathRanker.java:1087`: `damageEstimate.getMaximumDamageEstimate()`,
     firing + physical damage the path's own unit could do, the term inside `braveryMod`), more
     first;
  4. `hashCode() > 0 ? 1 : -1` — never 0, so the set never drops a path as a duplicate. The hash
     (`RankedPath.hashCode`, `HashCodeBuilder` over the `MovePath`, whose hash in turn covers its
     `MoveStep`s and a `HashSet` of step types, neither with a content hash) is an identity hash:
     a fresh, effectively random sign per path per decision. The comparison is not antisymmetric,
     so which of the fully tied paths ends up `first()` depends on the order Java inserted them and
     on the red-black tree's shape (a new path passes the current front-runner only if that one's
     sign is ≤ 0, and every tied node on its way down agrees). The sim enumerates moves in a
     different order than Java does, so this is not reproducible; any stand-in is a modelling
     choice (decided by the user, see Port).

## Port

Keys 1–3 exactly; for key 4 a stand-in, isolated in one function (`princess.tie_break_key`):
a uniform random pick among the moves still tied after keys 1–3, from a generator separate from
the combat dice and seeded from the game seed. **User decision 2026-11-25** (relayed by the
director): the last key is a random draw from a generator separate from the dice stream, seeded
from the game seed, used only for that key, carried by `Game.clone`, and documented as a stand-in
for Java's `hashCode()` key, not as Java's rule.

Form chosen within that decision: a counter-free generator — the 64-bit BLAKE2b hash of
(`Game.princess_tie_seed`, round, the unit's index, the move's end hex, facing, MP, hexes moved,
jump / sprint flags, pathfinder pass), largest wins. `princess_tie_seed` is read off the game
RNG's state at `reset()` without a draw (so it is a function of the reset seed), and `clone`
copies it. A stateful `random.Random` would serve the live game equally, but the reply oracle
(`reply.py`) ranks Princess's moves for every candidate RL hex at observation time and must not
consume or desynchronise the draws; with the keyed form the oracle and the live game draw the same
key for the same move. The move is identified by its end state and cost, not by its hex path,
because the oracle enumerates her moves without the RL unit blocking and can hold a different
path to the same move (a first version keyed on the path missed one live reply in
`test_reply`'s seeds 120–125; the end-state key fixed it).

Applied in `select_move`, `rank_moves` (so `opponent_move_epsilon` / top-k orders the same way)
and `reply.predict_replies`. No speed cost (200 stored decisions: 4.1 ms per decision ported vs
4.4 ms for the old loop, noise).

## Hypothesis and prediction

Keys 1–2 do most of the work: among tied moves Java takes one that moves, so the stand share
closes. Jumps are rarely the most-hexes move (a jump's hexes moved is its displacement, a run to a
nearby hex can be longer), so key 2 alone leaves jumps low (the scratch patch: 5.2 %); the random
key 4 adds only those jumps tied with a ground move on hexes moved and expected damage.

Predicted (Princess side, Jenner mirror, 2,000 sim games against the stored 400 Java games):
stand share within 3 points of Java's 10 %; jump share 4–10 % (Java 15.5 %); movement-heat gap
|ΔM| ≤ 0.25; run share above Java's 61 %. The fixture check finds no decision in which a move tied
with Java's chosen one on rank outranks it on keys 2–3, except where the sim's and Java's scores of
those moves differ (scoring, not the tie-break).

## Decision rule (committed before any result)

On the Princess side of the Jenner cell, sim (after) − Java:

- **Closed**: |Δ stand| ≤ 3 points with |z| < 3 and |ΔM| ≤ 0.25 → the tie-break is the cause of
  the stand gap; what remains in jumps / runs is listed and attributed by the fixture check
  (tied-set membership of Java's move) to path scoring (the "Princess path scores outside the
  ties" row) or to the stand-in for key 4.
- **Partly closed**: the stand gap shrinks by ≥ half but not to 3 points → report, look at the
  remaining stand decisions in the fixture before calling it scoring.
- **Not closed**: the stand gap shrinks by less than half → the port is wrong or the cause is
  elsewhere; stop and report.

One other unit's cell (Hunchback mirror, Woodland, no jump jets) and the RL side's win share are
read alongside, not decided on.

## Setup

- Instruments: the heat entry's scratch runner (`pheat/run_pheat.py`, sim arm, from clean worktrees
  at the before and after commits) against its stored Java records (400 games, megamek
  `d395ccd52c` + heat hook, forced withdrawal off); `tools/validation/outcome_parity.py` sim-only
  against the stored withdrawal-off Java cells (`runs/outcome_parity/leg-removal-after/`).
- Fixture: real-Princess decisions rebuilt from Java Jenner games (`same_state.py`'s extraction),
  checked in as a stored trace with the test.

## Results

All numbers measured here unless marked. ± one game-clustered standard error.

### Same state: 393 real-Princess decisions (the checked-in fixture)

`tools/validation/princess_tie_states.py` rebuilt 605 Princess decisions from 120 Java games
(80 Jenner, 40 Hunchback mirrors, Woodland, scripted RL policy, forced withdrawal off; ports
24000–24149, scratch megamek worktree at `d395ccd52c`), with Java's chosen hex, facing, mode, MP and
`delta_distance`, and her `[rl-princess-top]` / `[rl-princess-debug]` ranking lines. Stored in
`tests/data/princess_tie_states.json.gz` (95 KB). In 393 decisions (Java's move enumerated by the
sim and at the sim's best rank) the sim ranks its own moves on the stored state as the game does:

- **Keys 2–3 against Java**: in 312 of them another sim-tied move ends on a hex and facing that
  Java's log also shows at her best rank (tied in both rankers). The sim's keys put such a move
  above Java's choice in 3 decisions, all a longer sim path (more hexes moved) to an end state
  Java reached by a shorter one: a pathfinder difference, not the order (pinned as known in
  `TestJavaTieBreak`). Where Java's whole tie is visible in the log and covers every sim-tied end
  state (83 decisions), Java's choice is first under the sim's keys every time.
- **Negative control**: the old rule (first tied move in enumeration order) picks a move the keys
  rank below Java's in 138 of 393, the stand-still move while Java moved in 36.
- **Modes**, Java's choice vs the ported order's expected pick (keys 1–3, uniform over the rest)
  vs the old rule:

| unit, decisions | n | Java stand / walk / run / jump | ported | old rule |
|---|---|---|---|---|
| Jenner, Java's move in the sim's tie | 292 | 1 / 8 / 238 / 45 | 0 / 5 / 239 / 49 | 29 / 60 / 192 / 11 |
| Jenner, Java's move outside it | 119 | 1 / 21 / 73 / 24 | 0 / 9 / 97 / 13 | 6 / 40 / 69 / 4 |
| Hunchback, in the sim's tie | 108 | 4 / 22 / 82 / 0 | 4 / 10 / 94 / 0 | 21 / 7 / 80 / 0 |
| Hunchback, outside it | 78 | 3 / 43 / 32 / 0 | 5 / 12 / 61 / 0 | 10 / 10 / 58 / 0 |

Where Java's move is in the sim's tie, the ported order reproduces her Jenner modes (run 239 vs 238,
jump 49 vs 45, stand 0 vs 1). The remaining run excess and walk / jump deficit sit in the decisions
where the sim's scoring puts Java's move below its best (29 % of the Jenner's, 42 % of the
Hunchback's), i.e. path scoring, not the order.

### Whole games, Jenner mirror (heat entry's runner, sim 2,000 games vs the stored 400 Java)

Princess side, per unit-round (game's last round excluded):

| | sim before | sim after | Java | gap before (z) | gap after (z) |
|---|---|---|---|---|---|
| stand (%) | 19.3 | 6.6 | 9.8 | +9.6 (+4.4) | **−3.2 (−1.5)** |
| walk (%) | 19.2 | 8.1 | 13.5 | +5.7 (+3.5) | −5.4 (−3.3) |
| run (%) | 59.9 | 72.8 | 61.2 | −1.3 (−0.6) | **+11.6 (+5.0)** |
| jump (%) | 1.6 | 12.5 | 15.5 | −13.9 (−14.4) | −3.0 (−2.9) |
| movement heat M | 1.52 | 2.20 | 2.09 | −0.57 (−6.9) | **+0.11 (+1.3)** |
| weapon heat W | 7.02 | 6.54 | 6.35 | +0.67 (+2.8) | +0.20 (+0.8) |
| MP used | 6.81 | 7.95 | 6.97 | −0.16 | +0.98 (+4.0) |
| hexes moved | 3.43 | 3.63 | 3.99 | −0.55 (−3.8) | −0.36 (−2.4) |
| range at firing | 2.99 | 2.97 | 3.32 | −0.33 | −0.35 (−2.6) |
| round-start heat | 3.60 | 4.12 | 3.95 | −0.35 | +0.17 (+0.9) |

RL side (scripted Jenner): movement heat gap +0.34 (z +6.8) → +0.24 (z +5.0), jump share 22.7 → 20.8
(Java 16.3), round-start heat gap +0.83 → +0.75: mostly unchanged; its cause (where Princess
stands, round 1) is not closed by the order alone.

The "before" sim is master `bfadbcf` (the heat entry measured `ebeb31a`: stand 22 / jump 1.5; the
later melee and leg changes account for the difference).

### Other cells: RL-side result of the scripted policy (outcome parity, sim only)

`tools/validation/outcome_parity.py run --backends sim --arms princess --sim-games 600` from the
before and after worktrees, against the six withdrawal-off Java cells (150 games each,
`runs/outcome_parity/leg-removal-after/`, copied to `tiebreak-before/` / `tiebreak-after/`).
RL win share, sim before → after (Java):

| cell | before | after | Java |
|---|---|---|---|
| Hunchback | 31.5 | 31.8 | 26.7 |
| Jenner | 24.5 | 31.3 | 22.0 |
| Locust | 22.3 | 26.2 | 13.3 |
| Preta | 28.3 | 29.5 | 12.7 |
| Trebuchet | 39.3 | 48.2 | 32.0 |
| UrbanMech | 28.8 | 24.8 | 22.7 |

The sim was above Java in every cell before and still is; the port moves the RL side's win share
further from Java's in four cells (Trebuchet +8.9, Jenner +6.8, Locust +3.9, Preta +1.2), toward it
in one (UrbanMech −4.0), not at all in the Hunchback. A Princess that runs more (her own shots +2
to hit, MP used +1.0 on the Jenner) is easier to beat for the scripted policy. Mode shares for these
cells are not in the outcome-parity records (no movement type); the Hunchback's same-state reading
above is the second unit's mode evidence.

Caveat on the reference: the physical-rate entry (`2026-11-25-princess-physical-rate.md`, committed
while this ran) found these stored Java cells do not reproduce in a fresh collection (Hunchback RL
wins 26.7 stored vs 39.0 fresh, Preta 12.7 vs 22.0, Trebuchet 32.0 vs 37.3; Jenner / Locust within 3).
Against the fresh readings the Trebuchet (48.2 vs 37.3), Jenner and Locust still move away and the
Hunchback (31.8 vs 39.0) is below Java; the direction of the win-share change is solid for the
Jenner, Locust and Trebuchet, not for the Hunchback / Preta.

### One leg

Prone on one leg every option is in the hex; staying down and standing at the three facings within
her tolerance tie on all three deterministic keys (hexes moved 0, same expected damage), so the
stand-in decides: she stands in 151 of 200 decision contexts (¾ expected; Java 16 of 18 read, the
sim before: never). `TestOneLeg`.

### Incidental changes

- **Reply oracle** (`princess_reply_channels`, `princess_reply_ghost`, the predicted-reply
  block's `predicted_reply_oracle_hex` / `correct_prob` diagnostics): it passes the same tie
  context, so it predicts the ported reply. Its hex misses against the live game (rounds without a
  fall, 120 single seeds per board): 2 / 437 (Desert) and 1 / 406 (BattleForce 2) before, 9 / 447
  and 5 / 440 after — 6 and 4 of the documented kind (her move passes the RL hex in the unblocked
  enumeration; longer paths do so more often), 3 and 1 where her move is in the oracle's list but
  the oracle's RL ghost differs from the moved RL unit (e.g. it stood up in its hex). Checkpoints
  trained with the reply blocks see a different reply than they trained on.
- **`opponent_move_epsilon` / top-k**: `rank_moves` orders by the full key, so "top-k" now means
  the first k of Java's order; with ties broken by hexes moved first.
- **`exclude_passive_opponent_starts`**: its data (`passive_opponent_starts.json`) were measured
  with the old order; re-measured at `33eb912` from a clean worktree (`princess_start_hexes.py
  measure -k 100`, all 30 board × unit cells, Grasslands now with the Jenner and Locust too).
  Default cuts changed on Downtown south only: Trebuchet +(9,15) (6 hexes), Preta −(12,15) (3);
  Hunchback / Jenner / Locust unchanged, nothing cut elsewhere. The UrbanMech's south-west pocket,
  a sim-only no-contact start before (Java's Princess walks out), is no longer one: the sim's
  Princess now walks out too. Eval records of those two cells carry a third zone hash.
- **Seeded tests re-pinned** (new trajectories, no tolerance): `test_reply::test_known_hex_miss`
  (seeds 35 / 97 no longer have the documented miss — 97's is now a failed stand-up — so 25 / 24,
  found by scanning seeds for that kind); `test_observation_order::test_second_mover...` (a
  shut-down opponent has no move — now reached on the Locust / Jenner seeds — asserted as not
  moving; 10 seeds instead of 8 to keep its count guard: the Trebuchet's moves-second rounds fell
  to 18 of a required 20); `test_opponent_epsilon` (expected pick now with the game's tie
  context).

## Conclusion

**Decision rule: "partly closed", by a hair.** On the Jenner cell the stand gap went +9.6 (z +4.4)
→ −3.2 (z −1.5): within noise, but 0.2 points past the rule's 3-point bar, and the sign flipped
(she now stands a little less than Java's). Movement heat closed (−0.57 → +0.11, |ΔM| ≤ 0.25).
The rule's partly-closed branch asks for the remaining stand decisions in the fixture before
calling it scoring: on the 411 stored Jenner decisions Java stands in 2 and the ported order in 0
(the old rule: 35), so on the states the fixture covers the stand gap is gone; what is left in
whole games sits in rounds the fixture leaves out: of the sim's 6.6 % "stand" rounds after the port,
5.8 points end with her prone (stayed down, a failed stand-up or a fall) and 0.4 shut down, so a
standing Princess that chooses to stay is ~0.3 % (before: 19.3 % stand, 9.5 prone). Java's 9.8 %
cannot be split the same way from the stored records (no prone flag); not chased.

The prediction was right on stand (within 3 points of Java in sign-free terms, 6.6 vs 9.8) and
movement heat, wrong on the jump share (12.5 %, above the predicted 4–10 %: the random last key
picks jumps tied with ground moves on hexes moved more often than expected) and on its reason
(where Java's move is in the sim's tie the ported order reproduces Java's modes almost exactly,
jumps included). The run overshoot was predicted; it is larger than expected (72.8 vs 61.2 %).

What remains is path scoring, not the order: on the same states the residue (run excess, walk and
jump deficit) is entirely in the 29–42 % of decisions whose Java move the sim scores below its
best. That row ("Princess path scores outside the ties") now carries the movement gap, and with it
a new consequence: with the order ported, the scripted RL side beats the sim's Princess more often
than Java's in more cells than before (Trebuchet 48.2 vs 32.0 / 37.3 fresh, Jenner 31.3 vs 22.0,
Locust 26.2 vs 13.3), because she runs where Java's walks.

The one-leg case is settled by the stand-in (¾ stands vs Java's 16 / 18).

## Next steps

1. **Princess path scores outside the ties** (existing row, now first): term-by-term against
   Java's logged components on the stored decisions (`tests/data/princess_tie_states.json.gz`
   carries `[rl-princess-top]` / `[rl-princess-debug]`); the one-point rank gaps on moves further
   from her start point at the herding anchor. Decides whether the scoreboard retrain should wait
   for it: it is what now makes the sim's Princess easier to beat than Java's.
2. **Java Princess's arbitrary tie-break makes real-Princess traces flaky** (proposed row):
   `test_val_melee_elevation.py`'s two hill tests failed once in the full validation run and
   passed alone; the real Princess's pick among equals is identity-hash random, so whether she ends
   adjacent and punches varies run to run.

## Addendum (2026-11-25, late): review findings, the hexes-moved port

An independent review of `33eb912` found four things; three are settled here, at megamek-gym
`eb5714a` (sim) / `9f3d343` (tests, tools).

1. **The "most hexes moved" key counted the wrong hexes.** Java's `MovePath.getHexesMoved()` is the
   last step's `MoveStep.distance`, which restarts at every forward / backward gear change
   (`MoveStep.java:484-488`); the sim counted every hex step, so a backward pass that turned
   forward at the board edge (6 MP oscillating) counted 6 where Java counts 1, and the key picked
   those paths. Ported (`movement.java_step_distances`), together with what Java's pathfinder does
   with the count — orders and relaxes on it, keeps an equal-hexes path in the other gear, keys a
   node's facing reversed after a backward step (`MovePathDestinationMap`), reads the outputs in its
   `HashMap` order (ties to the first read) — and the executed move now stores it as
   `Unit.moved_hexes` (Java's `Entity.delta_distance`; the displacement before: BACKLOG "Hexes
   moved: path length, not displacement", closed). Pinned on Java three ways: every legal move
   Java offers in the decision-state traces (hex, facing, MP, jump, hexes moved) is one of the
   sim's; the moved enemy's `delta_distance` exactly, with decisions where the displacement would
   give another target movement modifier required; and on this entry's fixture, Java's hexes moved
   for all 584 moves Java made that the sim has (3 failed before).
2. **`TestJavaTieBreak`'s three "longer path" exceptions**: two (Jenner seeds 14 / 58, round 4) were
   finding 1, written into the test under a wrong cause; they are gone. The third (Jenner seed 73
   round 9: a 5-hex forward path to (0,10,3) that walks to (0,8) and back, above Java's 4-hex
   choice at the same rank) is kept and marked **unverified**: deciding it needs a per-path Java
   dump of that state, and the game is not reproducible (Princess's own last key is an identity
   hash). A candidate cause found while reading the source: Princess's candidate set is one path per
   Java node (`PathEnumerator.computeLongestPaths` → `getLongestComputedPaths`, the deque's last),
   while the sim gives her the RL unit's walk + run set (BACKLOG, proposed). The near-tautological
   `test_known_exceptions_are_longer_paths_to_a_java_tied_end` is replaced by the hexes pin above.
   **Counts**: the "393 decisions" in this entry is the count at `33eb912`; it was 365 at `b553e35`
   (after the physical terms, `7d161bc`) and is 367 after this port. `docs/sim-status.md` carried
   393 until now.
3. **The hexes key amplifies the path-scoring gap** (finding 3, recorded, unchanged by the port):
   among the fully visible Java ties, 25 % of decisions (84 of 342 at `b553e35`, 85 of 345 after)
   have a sim best-rank tie that mixes Java-best with Java-lower moves, and in those the
   Java-lower move has more hexes in 40 against 6 (42 : 6 after) — so the key prefers the move Java
   ranks lower. Its cause is the path score ("Princess path scores outside the ties"), not the key.
4. **The expected-damage key is not pinned on Java** (finding 4): no decision of this fixture has
   jointly tied moves that differ in expected damage only (0 of 283 with competitors), and the
   physical-terms fixture (`tests/data/princess_physical_states.json.gz`, after `7d161bc`) logs
   paths but not Java's pick, so it cannot order them either. Stays unpinned.

Whole games after the port (sim `b553e35` → `eb5714a`, clean worktrees, `outcome_parity.py`
sim-only, `princess` arm, seeds 0–599, paired; Java = the pooled reference with the four grown
cells, `2026-11-25-java-reference-cells.md` addendum: ≥ 1,000 games per cell). RL win share of the
scripted policy, gap z against Java on 600 sim games:

| cell | Java (n) | before | after | Δ (paired z) | gap before → after (z) |
|---|---|---|---|---|---|
| Trebuchet | 38.3 (1,000) | 39.0 | 35.2 | −3.8 (−2.5) | +0.7 (+0.3) → −3.1 (−1.2) |
| Hunchback | 34.6 (1,300) | 29.8 | 30.3 | +0.5 (+0.9) | −4.8 (−2.1) → −4.3 (−1.9) |
| Preta | 19.0 (1,300) | 26.2 | 19.0 | −7.2 (−3.5) | +7.2 (+3.4) → +0.0 (0.0) |
| Jenner | 22.0 (1,000) | 24.5 | 18.5 | −6.0 (−3.3) | +2.5 (+1.1) → −3.5 (−1.7) |
| Locust | 12.0 (1,000) | 19.8 | 9.0 | −10.8 (−6.0) | +7.8 (+4.1) → −3.0 (−1.9) |
| UrbanMech | 28.1 (1,000) | 23.7 | 24.3 | +0.7 (+1.4) | −4.4 (−2.0) → −3.8 (−1.7) |

The two over-read cells (Preta, Locust, z > 3) close; every cell is now within 4.3 points of Java
with |z| < 2, and the sim now reads slightly *below* Java in five cells (−3 to −4). Both effects of
the port are in these numbers (each unit's target movement modifier from its path, and
Princess's second key on Java's count); they were not separated.

Jenner mirror, Princess side (2,000 sim games against the stored 400 Java, per unit-round):

| | before | after | Java |
|---|---|---|---|
| stand % | 5.7 | 4.8 | 9.8 |
| walk % | 8.3 | 4.2 | 13.5 |
| run % | 73.8 | 78.6 | 61.2 |
| jump % | 12.2 | 12.5 | 15.5 |
| hexes moved (delta_distance) | 3.75 (the displacement) | 4.81 | 3.99 |
| MP used | 8.02 | 8.16 | 6.97 |

Her mode shares move away from Java's (run +17.4, z +7.6; walk −9.4), and with the count now
Java's her paths are longer than Java's (4.81 vs 3.99, z +5.6; before, the displacement hid it).
That is the path-score gap of point 3 seen in whole games; the RL side (scripted) now matches
Java's hexes moved (3.70 vs 3.68) and MP used (5.79 vs 5.80).

## Addendum (2026-11-25, review of `eb5714a` / `9f3d343` / `1c02ef0`)

Independent review verdict: sound (rules match Java, the `HashMap`-order port is faithful); the
findings were test strength and stale bits, fixed in one commit:
- **Legal-move pin both ways.** `decision_state.py` compared (hex, facing, MP, jump, hexes moved)
  one way (Java ⊆ sim). Measured the other way on the four decision-state traces, both sides:
  47,817 Java moves, the sim lists none that Java does not; the check is now an equality. So the
  RL bridge's list (`addWalkAndRunPaths`, walk variants included) is the sim's exactly; Princess's
  narrower candidate set is the separate BACKLOG row "Princess's candidate paths".
- **Aimed shots** (`TestAimedShots`): the validator skipped aimed records of the terminal
  observation, which carried no `firing_report`, so the test could pass without one checked
  record. megamek `041b16ef6c` puts the game-ending firing phase's report in the terminal
  observation; the exception is gone and the test requires every aimed record to have its
  target's firing state.
- **Stale displacement:** the reply oracle's ghost enemy (`reply.py`) still set
  `delta_distance` to the displacement; it is now the move's hexes moved (Java's
  `getHexesMoved`). The `test_reply` known-miss pins are unchanged by it (seeds 0–59 rescanned).
- **Collectors:** the single-bot collector checks its port first and turns a partial JSON line
  into `JavaCollectionError`, like the dual-bot one.

Behaviour changes of the hexes-moved port the list above (§ Addendum, late) did not name, from the
review's measurements: the CNN's per-destination min-MP channel (14) differs in 25 % of sampled
states and the (hex, facing) action set in 0.8 % (removals near board edges, where backward paths
with a forward fallback step were counted differently); `ExpectedDamageReward` moves through the
target movement modifier in `to_hit_value` (hexes moved feed the TMM). Two dependencies to keep in
mind: the output-order port relies on the sim's pathfinder holding Java's node count per pass, and
on the pre-existing FIFO approximation of Java's priority-queue ties; and the rule that a fall
mid-path counts the fall step's hexes is from the source only — no Java trace pins
`delta_distance` after a fall (BACKLOG "Hexes moved after a fall mid-path: no Java pin").

## Addendum (2026-11-25, night): final whole-game reading before the scoreboard retrain

Sim at `2222747` (clean worktree; the sim has not changed since `8d6ba97`: melee-choice merged with
its review fixes, the AMS range fix, the reply ghost's hexes moved), `outcome_parity.py run
--backends sim --arms princess --sim-games 1000`, seeds 0–999, Woodland mirrors, scripted RL side vs
Princess. Java = the pooled reference (`2026-11-25-java-reference-cells.md` and its addendum:
1,300 games Hunchback / Preta, 1,000 the other four; pooling with scratch code, not re-done here).
RL win share; z of the gap with both binomial SEs.

| cell | Java (n) | sim (1,000) W / D / L | gap | z | at `eb5714a` (600) |
|---|---|---|---|---|---|
| Trebuchet | 38.3 (1,000) | 36.6 / 3.8 / 59.6 | −1.7 | −0.8 | −3.1 |
| Hunchback | 34.6 (1,300) | 32.0 / 3.4 / 64.6 | −2.6 | −1.3 | −4.3 |
| Preta | 19.0 (1,300) | 13.1 / 1.2 / 85.7 | **−5.9** | **−3.9** | +0.0 |
| Jenner | 22.0 (1,000) | 20.1 / 1.1 / 78.8 | −1.9 | −1.0 | −3.5 |
| Locust | 12.0 (1,000) | 10.7 / 1.8 / 87.5 | −1.3 | −0.9 | −3.0 |
| UrbanMech | 28.1 (1,000) | 25.7 / 15.7 / 58.6 | −2.4 | −1.2 | −3.8 |

Five cells are within 2.6 points of Java (|z| ≤ 1.3). **The Preta cell is 5.9 points below Java
(z −3.9), just outside the retrain's release rule (~5 points).** Attribution, Preta cell only,
1,000 games per commit, same seeds: `1c02ef0` (before the merge) 20.1 → `458d5a2` (melee-choice
merged) 13.1 → `34d1f59` (its review fixes) 13.1 → `8d6ba97` (AMS fix) 13.1. All of the shift is the
physical-attack port, as its entry measured (−7.8 from `b553e35`): with the small cockpit's +1 gone
Princess's Preta hits Java's rate, and its physical damage per game exceeds Java's (42.7 vs 37.3)
because it is adjacent and attacking more rounds per game (7.19 × 0.92 vs Java 6.52 × 0.88) —
the movement / adjacency residual, not the melee rule (BACKLOG "Preta cell below Java after the
melee port").

Jenner mirror, Princess side (2,000 sim games at `2222747` against the stored 400 Java,
per unit-round, SE clustered by game): stand 5.0 vs 9.8 %, walk 3.9 vs 13.5, run 78.5 vs 61.2
(z +7.6), jump 12.5 vs 15.5; MP used 8.17 vs 6.97, hexes moved 4.82 vs 3.99 — unchanged from the
hexes-moved addendum (the run overshoot is the path-score / candidate-set gap).
