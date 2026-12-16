# Upstream-port batch integrated: Princess's rank terms, terrain rules, divided-line fire (integ-1216b)

> **Bottom line** — *Upstream-port batch integrated and re-pinned* · kind `validation` · verdict `measured`
> **Q:** Does the batch of Princess and rules ports to the new Java hold together on one tree, and what do its seeded pins, gates and JVM suites read?
> **A:** Yes. Utility exact on 846/849 open, 845/856 water, 549/551 sprint, 595/723 Downtown decisions; 17 seeded pins re-pinned, hashes re-recorded; 3 failures named (T-580, T-583, parity T-581).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `integ-1216b` (sim `9fabf33`, this entry on top); JVM suites on megamek branch
`rl-terminal-both-reports` (`feeff73c2e`: fire-control dump, crit-slot injection, both terminal reports), upstream
`1ead294a6b` base, Total Warfare pinned

## What the batch contains

Princess (each a port of upstream's `BasicPathRanker` / `PathEnumerator` to the sim, measured term by term against
the new Java's stored decisions):
[rank terms, terrain set](2026-12-16-princess-rank-terms-terrain.md),
[closing incentive](2026-12-16-port-closing-incentive.md),
[unmoved-enemy discounts](2026-12-16-port-unmoved-discounts.md),
[physical terms](2026-12-16-port-physical-terms.md),
[combat posture](2026-12-16-port-posture.md),
[position-hold credit](2026-12-16-port-hold-credit.md),
[tie-break](2026-12-16-port-tie-break.md),
[water terms](2026-12-16-port-water-terms.md),
[small terrain terms](2026-12-16-port-small-terrain-terms.md),
[long-range destinations](2026-12-16-port-longrange-destinations.md),
[success probability and building steps](2026-12-16-port-success-probability.md),
[building-start replay seating](2026-12-16-building-start-replay-seating.md),
[fire control](2026-12-16-port-fire-control.md).
Rules and validation:
[to-hit floor and missing sinks](2026-12-16-tohit-floor-and-missing-sinks.md),
[divided-line to-hit, terminal report](2026-12-16-jumped-target-tohit.md),
[seeded live fixtures](2026-12-16-seed-repins.md),
[validation coverage floors](2026-12-16-validation-coverage-floors.md).

## The last two merges

**`port-t520-building-start`.** The integ tree seated the replayed units as the live game holds them
(`reconstruct.seat_as_live`, from `fix-rank-review`); the branch re-seated her on her start hex's surface where the
stored elevation is her after-move one (T-562). One rule now, `_seat(d, opp, rl, b)` in
`tests/test_princess_rank_terms_terrain.py`: both units live-seated, then her start hex's surface when `rl_moved`
is false; the long-range replays use it too, and their "her elevation" skip reads the seated unit (inside a
building only). Downtown, unmoved: success probability / fall 4 -> 3 (Locust s3 r8 exact: T-520 closed),
damage path 32 -> 33, damage total 70 -> 71, bravery 73 -> 74 (Locust s4 r9 enters, T-521), my fire 18 -> 19,
position quality 21 -> 22, enemy physical 38 -> 40, utility 77 -> 78; her pick 22 -> 19; ranked set both / Java
extra / sim extra 26 / 11 / 19 -> 23 / 13 / 21. Long-range search: water "her elevation" skips 2 -> 0 (every
compared search exact), Downtown 5 -> 2. Long-range list: water 96 -> 98 decisions; Locust s2 r18 (west cell,
start in depth-1 water) newly compared, off on distance, fire and cover terms (T-456).

**T-570 is unchanged** (3 unmoved + 2 moved decisions, Locust s8 r35-39): it is the RL unit's seating (a prone
unit Java stores inside a building at elevation -1, seated on the roof since no basement is recorded), and the T-520
rule re-seats her only.

**`fix-t530-t531`.** No rank-term pin or exact-count control moved (both rank-term modules and the Step-1 gate
list: 1078 passed).

## Headline counts per stored set (new Java)

| Set | Decisions compared | Utility exact on every kept path | Her pick differs |
|---|---|---|---|
| open (Woodland, Desert Mountain 2) | 849 | 846 | 0 |
| water (BattleForce 2) | 856 | 845 | 4 |
| sprint (Woodland) | 551 | 549 | 2 |
| Downtown | 723 | 595 | 19 |

Owners of the Downtown residue: T-038 (building hazard), T-213, T-451, T-453, T-480, T-521, T-541, T-570.

## Seeded sim-only re-pins

| Test | Kind | Old -> new |
|---|---|---|
| `test_terminal_reward` `TestSeededGames[hbk-woodland-cap3]` | new seed | range(20) -> range(41) |
| `test_terminal_reward` late endings: urbie punch / hbk heat / jenner heat / urbie heat | new seed | 34 / 186 / 50 / 53 -> 83 / 3330 / 144 / 74 |
| `test_damage_timing` terminal pending | new seed | 37, 74 -> 60, 183 (same pending sets) |
| `test_no_contact_cost` recomputation `[los]`, `[los_range]` | new seed | range(1, 9) -> range(1, 12) |
| `test_melee_variants` search-arm counts / alike limbs | new seed | seed_base 39 -> 37 / 0 -> 6; integ-followups: search arm 8 -> 20 games, 3 -> 7 decisions (floor 3) |
| `test_rl_physical` princess mode `[pair2]` | new seed | range(12) -> range(12) + [46, 107, 175] |
| `test_engage_value` skip unstalled | new seed | seed_base 2000 -> 2016 |
| `test_outcome_parity` legged Princess | new seed | 257 (leg r7 of 9) -> 281 (leg r19 of 41) |
| `test_eval_seeding` stream scheme | new exact value | 8 episode returns (derived streams unchanged) |
| `test_pred_reply` oracle-hex block | new exact value | 318 -> 423; (316, 27) -> (421, 19) |
| `test_reply` sprinting reply | new exact value | (37, 3) -> (42, 1), 42 / 42 exact; integ-followups: seeds 137, 145 added, (54, 3), all exact |
| `test_game_hash` `test_rl_physical_cells_play_rl_attacks` (2) | other cells | T-580 (integ-followups): on the long RL-physical cells, seeds 1000-1007: Hunchback 8 / 3, random Preta 21 / 11 / 8 off-rule |

Observed on the way: the new Princess is rarely adjacent to a closing UrbanMech on level ground (Hunchback games,
seeds 0-39: 10 adjacent rounds, 53 before), so RL kicks are rare there; she sprints in 1 of 42 compared rounds of
`test_reply`'s stream (3 of 37 before); a Hunchback heat-phase ending first appears at seed 3330. T-582: a
reply-plane representative found while checking `test_reply`.

## Gates

- `ruff check .` clean; `-m exhaustive -n 4`: 76 passed.
- Parity gate (`outcome_parity.py gate --workers 4`, 25,000 sim games): 12 groups. BRANCH: Princess Downtown
  Locust, Preta, Trebuchet, UrbanMech; Woodland Preta, UrbanMech (Downtown draws / caps up, losses down).
  MOVED: dual Jenner BattleForce 2 (no Princess movement in these games; isolated on integ-followups: the shared fire-control port, T-212 heat tolerance and T-340 spotting, +4.5 of the +5.2 WIN-gap move; the divided-line rule +0.2; T-581), Princess Downtown Hunchback,
  BattleForce 2 Jenner park3-13, Woodland Jenner park6-5 (toward Java), Woodland Trebuchet (toward Java),
  BattleForce 2 UrbanMech. Cause: the Princess ports and the fire rule, measured against the accepted table's
  **old-Java** reference cells; the table is not re-recorded here: its Java cells wait for re-collection on the
  new Java (T-208), the groups are T-581.
- Dual Jenner BattleForce 2, isolated (`gate --only`, integ-followups): WIN gap +5.7 on master `6cb2c68` and every
  first-parent merge up to `2dd7724`; inside the `fix-t431-t430` merge +8.0 at `f6ed8f2` (T-212 heat tolerance; the
  heat panels appear, sim 2.0 vs Java 3.7-4.1), +7.2 at `7c9991c` (T-339), +10.2 at `8100d04` (T-340 spots), to-hit floor
  `c5d488e` 0, divided line `9fabf33` +0.2 (final +10.2). Away from the reference, which is old Java (`ce1c938d5f`,
  collected 2026-11-28): the move ports the new Java's fire control, so it gives no verdict until re-collected (T-208).
- Integration: 26 passed (87 s). Validation: 355 passed, 1 failed (713 s): `test_val_ammo`
  `TestPrincessDryBin::test_java_princess_fights_on_by_default` (T-583, Java's Princess backs off once; restated on integ-followups: no withdrawal against the switch-on arm, the backing off is her combat posture `PostureResolver` turning DEFEND on her own approach).
- Game hashes: re-recorded (`--games 8 --first-seed 1000`, default and long), compiled = pure Python on all 408
  games; every game changed against `b71d206`; `REFERENCE_SIM` `9fabf33`.
- Unit suite after all: 4375 passed, 2 failed (T-580), 503 s at `-n 6`.
- `passive_opponent_starts.json` is stale under the new Princess (T-400): not re-measured; `test_passive_starts`
  passes through its test-side switches.

## Open items

T-580, T-581, T-582, T-583 (new); T-208 (re-collection: parity cells, old-Java sets), T-400, T-456, T-521, T-522,
T-541, T-562, T-570, and the rank-term owners above.
