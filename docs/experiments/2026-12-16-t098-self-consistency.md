# T-098: sim self-consistency, two code paths per question

> **Bottom line** — *T-098: sim self-consistency of paired code paths* · kind `validation` · verdict `measured`
> **Q:** Where two sim code paths answer one question (line of sight, cover, move end state, success odds, to-hit, expected damage), do they agree in play?
> **A:** 14 pairs, no unexplained difference. Known: T-023, T-007, obs_los_rule, T-334, prone second arm. Two real errors: reward vs reply expected damage on cluster racks (T-780); reply ghost's stand-up heat / type (T-781).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym `t098-self-consistency` (off master `63134c5`); megamek `6463b6e96d` read only, no JVM

## Question and rule

The 2026-11-28 validation-gap audit (gap W4, plan item 6) found that where two sim code paths answer
one question nothing compares them. Rule: for every such pair, on seeded states reached by play,
the answers are equal, or each difference is counted under a named cause (a TODO id, a decided
difference, or the Java rule it follows). A difference without a cause is `other` and fails. Where
one is a real error, Java's source decides which side is right; nothing in the sim is fixed here.
Each pair must also fail with an error seeded into one side.

## Setup

`tests/test_self_consistency.py` (no JVM). States: seeded games on Woodland, Desert Mountain 2,
BattleForce 2 and City (Downtown); Jenner vs Trebuchet and UrbanMech vs Preta, three seeds of 10
rounds each, the RL side walking to the enemy 70 % of the time (falls, damage, heat, water, both
initiative orders: asserted). Decision states = every RL decision; firing states = every firing
phase as it opens, and each again with one unit prone. Moves are played on a clone with every
die a 6. LOS functions are also compared on random hex pairs at random heights (prone, bottom of
water, roof). Downtown's counts are a separate block (`DOWNTOWN`): its move list and execution
are being replaced on `t741-step-search` (T-741) and are not diagnosed here.

`-m exhaustive`: four pairings, eight games of 25 rounds per board, every move of every decision
state, every hex pair for the table; the test requires every difference to have a known cause.

## Results

Default states (Woodland / Desert / BattleForce 2; Downtown in the last column, not diagnosed).
"n" is the number of comparisons.

| Pair | Compared | Result (W / D / BF2) | Downtown |
|---|---|---|---|
| `table_standing`: LOS table vs `los_effects` at standing heights | 1,000 hex pairs per board | equal | equal |
| `los_only` (Princess's line) vs `los_effects[0]` | 1,000 pairs, random heights | equal | equal |
| `java_los` (fire on divided lines) vs `los_effects` | ~1,100 pairs (states + random heights) | line equal; T-023 cover 1 / 0 / 0 | 0 |
| `unit_los` (obs rule) vs `unit_fire_los` (fire) | 176 / 212 / 174 unit pairs | equal (T-023 none on these states) | equal |
| table vs `unit_los` | same | `obs_los_rule`/prone 4 / 3 / 6 | 0 |
| fire gate (table) vs fire's line | 88 / 106 / 87 | T-007/prone 1 / 1 / 3 | 0 |
| Princess `los_as_they_stand` vs `unit_los` | 176 / 212 / 174 | equal | equal |
| per-move obs fields vs fire after the move | 1,081 / 696 / 678 moves | T-023 cover 5 / 0 / 0; `obs_los_rule` water 26, prone 14 (BF2) | equal (754 moves) |
| RL move offered vs played (hex, facing, MP, hexes, elevation, prone, ghost type / heat) | 1,081 / 696 / 678 | hex to prone equal; T-781 ghost (fields) 2 / 0 / 69 | equal |
| Princess's validated path vs played | 681 / 596 / 582 | T-781 ghost stand-up heat 16 / 0 / 26 | equal (254) |
| RL list vs Princess success probability, same path | 20k / 17k / 17k paths | T-334 water forgiveness 0 / 0 / 47 | equal |
| `candidate_end_states` vs `candidate_paths` | every decision state, both units | equal | equal |
| to-hit: report vs plan vs declared | 313 / 239 / 325 weapons | prone second arm 23 / 12 / 23 | 7 |
| expected damage: `ExpectedDamageReward` vs `reply.expected_damage` | 113 / 84 / 131 plans | T-780 cluster rack 23 / 20 / 22 | T-780 7 |

(Exact counts: `PINNED` / `DOWNTOWN` in the test; this table is rounded where marked "k".)

### Known differences, not errors of this task

- **T-023** (decided, ships with the retrain): on a divided line fire takes Java's side whole,
  its woods with its cover; the table / `unit_los` take the worse woods and either side's cover.
  Seen in `java_los` (cover, and once the modifier: a prone attacker at Woodland (10,2) -> (15,9),
  table 2 + cover, Java 1 + cover) and in the per-move cover fields.
- **T-007**: the RL fire gate reads the standing table; fire draws the line at the units' heights.
  On these states every gate / fire difference has a prone unit (1 / 1 / 3 of 88 / 106 / 87
  firing states, prone variants included).
- **`obs_los_rule`** (off by default, switched on at the batch retrain): the table draws standing
  meks; every table-vs-rule difference has a unit off its hex surface (prone, in water, on a
  roof). With the rule's value fire's in every such case.
- **T-334**: Princess forgives water-entry rolls in her path success probability
  (PathRanker.java:576-584, upstream's Princess only); on every differing path the RL list's
  value is the raw product and hers the forgiven one, nothing else.
- **Prone second arm**: the report and the plan count both arms of a prone mek, the declaration
  drops the second (Compute.java:2457, 2611 `isFiringFromArmAlready`, which reads the attacks
  already declared). Java's plan does the same.
- **Get-up that cannot succeed** (not on the pinned states; met in larger samples): the RL list
  offers GET_UP + turns whose get-up target is above 12; the game rolls it and fails, so facing /
  type / heat differ from the offer. The observation already shows the unit prone
  (`move_ends_prone`); Java's server rolls the same.

### Real errors (not fixed here)

- **T-780 — expected damage per hit of a cluster rack.** `ExpectedDamageReward` (on the firing
  report) and the reply blocks' `reply.expected_damage` claim the same quantity, P(hit) x damage
  of the heat-constrained plan, and pick the same weapons and to-hit numbers; they differ only in
  the damage per hit: the reward takes the observation's `damage` (rack x per-missile damage: an
  LRM 15 counts 15, every missile hitting), the reply blocks `weapon_damage_at_range` (per-missile:
  1 for an LRM 15, 2 for an SRM 4), and a variable-damage weapon (the Preta's PPC) at its range in
  the reply blocks only. Size: about a fifth of the fire plans as played (9 of 41 / 8 of 31 / 9 of
  50), 9.4-10 points apart where they differ, on means of 9.3-9.8 (reward) vs 7.4-7.6 (reply).
  Java's Princess (WeaponFireInfo.java:640-655) prices a cluster weapon at the cluster table's
  7-row hits (`calculateClusterHitTableAmount(7, rackSize)`); the rules' expectation is the
  expected hits (`Compute.expectedHitsByRackSize`, `firing._EXPECTED_HITS_BY_RACK`) x per-missile
  damage. Neither side is right: the reward overstates a rack, the reply blocks understate it.
  Both feed non-default paths (`reward_mode: expected`; the optional reply / predicted / known
  reply blocks).
- **T-781 — the reply blocks' ghost of a prone unit's get-up.** `reply._ghost` types a move by MP
  alone and carries no stand-up heat. The played move builds the stand-up's +1 heat
  (MovePathHandler.java:3133, `heat.movement_heat` via `Unit.standup_attempts`) and a run MP 1 mek
  stands as a run (MoveStep.java:2717-2721, `game_movement._stand_movement_type`). The game is
  Java's; the ghost is off by 1 heat on every get-up (BattleForce 2: 65 of 678 RL moves, 26 of 582
  Princess paths; Woodland 16 of 681 of hers) and by the type on a run-MP-1 get-up (an UrbanMech with a leg hit). The
  ghost's heat constrains the reply blocks' fire plan; its type sets the attacker movement
  modifier there. Optional blocks only.

### Seeded errors

`test_seeded_errors_fail`: per pair, one error in one side (LOS effects modifier, `los_only`
flip, `java_los` woods, fire line cover, table LOS flip, gate returning nothing, Princess floor
table always open, execution counting one hex too many, RL success probability x 0.99 on runs,
`candidate_end_states` dropping a hex, the committed-facing to-hit + 1, reply expected damage x
1.25); every one makes its pair report an `other` difference on Woodland states that show none
without it.

### Left out

- Compiled vs Python pathfinder: already compared (test_pathfind_ext.py, test_pathfind_moves.py,
  test_pathfind_exhaustive.py, game_hash).
- Eager / cached / lazy LOS tables: test_los_cache.py, test_lazy_los.py.
- The observation against `unit_los` under `obs_los_rule`: test_obs_los_rule.py (reached here
  through `table_rule` / `obs_fire` with the switch off).
- Princess's quick damage estimate (max damage at range x 0.42) and her plan's expected damage
  (`FirePlan.expected_damage`, cluster 7-row hits, ammo conservation): Java's own estimates,
  checked against Java (test_val_fire_plan.py, test_princess_*), not a claim of the same quantity
  as the reward.
- Princess's long-range / MoveToContact paths and paths from inside a building (Downtown, T-741):
  not executed here.
- Sprint (`allow_sprint` off in these games) and 1 vs N.

## Exhaustive sweep

`python tests/test_self_consistency.py --exhaustive` (6 min 12 s, one process; `pytest -m exhaustive -n 3`: 56 passed, 2 min 33 s; the
`-m exhaustive` tests check the same states for causes only). Four pairings (Jenner / Trebuchet,
UrbanMech / Preta, Hunchback / Locust, Trebuchet / Jenner), eight games of 25 rounds per board,
every move of every decision state, every one of the 73,984 hex pairs for the table. No
difference without a cause; counts W / D / BF2 / Downtown:

| Pair | Compared (W / D / BF2 / DT) | Differences by cause |
|---|---|---|
| `table_standing` | 73,984 each | none |
| `los_only` | 20,000 each | none |
| `java_los` | 21,180 / 21,210 / 19,861 / 21,220 | T-023 cover 9 / 0 / 2 / 0, modifier 5 / 0 / 1 / 0 |
| `rule_fire` | 1,258 / 1,288 / 1,056 / 2,648 | none |
| `table_rule` | same | `obs_los_rule` prone 43 / 15 / 45 / 46; Downtown water 4, building 2 |
| `gate_fire` | 629 / 644 / 528 / 1,324 | T-007 prone 14 / 6 / 22 / 21; Downtown water 2 |
| `princess_rule` | same as `rule_fire` | none |
| `obs_fire` | 62,913 / 45,582 / 43,311 / 47,234 moves | T-023 (cover 68 / 0 / 6 / 15, LOS 8 / 0 / 0 / 0); `obs_los_rule` prone 401 / 101 / 524 / 24, water 0 / 0 / 2,146 / 135, building (DT) 197 |
| `rl_end_state` | same moves | T-781 stand-up heat 2,263 / 1,364 / 1,736 / 3,765, run-MP-1 type 24 / 30 / 54 / 60; get-up cannot succeed 24 / 6 / 0 / 6 |
| `princess_end_state` | 122,535 / 77,591 / 63,366 / 61,927 paths | T-781 stand-up heat 1,134 / 716 / 905 / 435, run-MP-1 type 0 / 24 / 48 / 0; get-up cannot succeed 12 / 0 / 0 / 0 |
| `success_prob` | 168k / 108k / 106k / 134k paths | T-334 0 / 0 / 499 / 15 |
| `end_states` | 444 / 448 / 382 / 956 | none |
| `to_hit` | 2,067 / 1,783 / 1,867 / 1,332 weapons | prone second arm 153 / 136 / 137 / 97 |
| `expected_damage` | 737 / 602 / 659 / 458 plans | T-780 cluster 177 / 136 / 141 / 118, variable 2 / 0 / 7 / 2; float summation order 0 / 0 / 1 / 0 |

The one `summation order` case (BF2: a Jenner's three lasers, 6.25 against 6.250000000000001):
the reward sums the plan's weapons in the report's order, the reply blocks in the plan's; equal
terms, compared term by term, no tolerance. It was first counted `other` by a tolerance-based
check, which the term-by-term rule replaced.

## Cost

Default run: 5 tests, ~9 s at `-n 0` (states ~2.6 s, the played moves ~3 s), ~10 s of test CPU at
`-n 3` on top of the workers' start-up.

## Next steps

1. T-780: one expected-damage convention for the reward and the reply blocks (expected cluster
   hits x per-missile damage, damage at range), with the reward's Java-backend counterpart.
2. T-781: the ghost from the game's rules (stand-up heat, `_stand_movement_type`).
3. When T-741 merges: re-record the `DOWNTOWN` block on that branch.
4. When T-023 / T-007 / `obs_los_rule` land with the retrain: their classes go to 0 and the pins
   are re-recorded.

## Addendum 2026-12-17: T-780 and T-781 fixed (branch `t780-reply-damage`)

- **T-780**: `reply.expected_damage` prices a weapon at its expected damage on a hit
  (`reply.damage_on_hit`): a cluster rack at `princess_hold.expected_cluster_hits` (the 2d6 mean of
  its `unit.CLUSTER_HITS` row, no second table) x per-missile damage, SRM 6 4.00 x 2 = 8, SRM 4
  95/36 x 2 = 5.28 (it was 2, one missile); other weapons at range as before. The target's AMS is
  left out: which attack it meets depends on which hit, and the sim has no rule for that
  expectation (no trained pairing puts an SRM carrier against the Preta). `ExpectedDamageReward` is
  unchanged (D-031); the `expected_damage` pair now differs by its static convention only and is
  re-pinned under that cause (`D-031 reward static damage: cluster rack`, same counts).
- **T-781**: `reply._ghost` of a prone unit's move that spends MP and does not keep it down
  (`move_stays_down`) carries one stand-up attempt (+1 heat) and takes `_stand_movement_type`
  (a run-MP-1 get-up is a run). The `T-781` classes are 0 on the pinned states and in the
  `-m exhaustive` sweep of the end-state pairs; their pins and branches are gone.
- **Effect** (seeded random play, 4 games per cell, Woodland and BattleForce 2 mirrors,
  `princess_reply_channels`): largest expected-damage plane value 0.95 -> 1.55 (Trebuchet: 31
  points at to-hit 2; the Hunchback already reaches 1.60, so /20 is kept), Jenner 1.01 -> 1.16;
  mean per-decision maximum Trebuchet 0.54 -> 0.88 (to the RL unit), Jenner 0.50 -> 0.55.
  Hunchback, Preta, Locust, UrbanMech: every observation bit-identical on decisions with no unit
  prone (1 BattleForce 2 Hunchback decision with a unit prone moved); `known_reply_channels`
  likewise; the default observation identical on all 12 cells. `predict_replies` digests:
  six cells re-recorded, non-cluster cells moved only on decisions with a unit prone, no reply hex
  moved. `game_hash.py check`: the long reference identical; the default one differs in its two
  reply-block cells only (`jenner_bf2_reply` 8 games, `preta_woodland_reply` 1 on a prone decision;
  games, steps and rewards unchanged): both re-recorded on `f6ac5ab`, compiled and pure Python
  identical. Speed: no measurable change (Jenner oracle ~310-340 ms per state either way on a loaded
  workstation).
