# Desert draws labelled "Princess parked", W − L on the scoreboard; Downtown (0,16) a Java-confirmed parking start

> **Bottom line** — *Desert draws labelled Princess-parked; Downtown (0,16) cut* · kind `infra` · verdict `decided`
> **Q:** Carry out two user decisions: report W-L and the Princess-parked share of Desert draws on the scoreboard, and cut the Downtown (0,16) start.
> **A:** Done: scoreboard shows W-L and the parked share of Desert draws (UrbanMech 75 %, Hunchback 57 %, Preta 48 %); (0,16) cut for the UrbanMech opponent's south zone (22 to 21 hexes) as a Java-confirmed parking start.

Date: 2026-12-06 · Status: **done 2026-12-06** — two user decisions carried out (reporting and zone data; no training,
nothing on the box). (A) `survey_table.py` reports W − L in every cell and, on Desert Mountain 2, the measured share of
the draws in which Princess is parked out of sight; the `sb1202` tables of BASELINES are regenerated with it. (B) The
Downtown south-west corner (0,16) is cut from the UrbanMech opponent's south zone as an explicit Java-confirmed
parking start.
Git: megamek-gym branch `parked-draws` off master `255e9d2`; sim unchanged except the zone data file
`megamek_gym/sim/passive_opponent_starts.json`. megamek unchanged (no JVM).

## Decisions (user, 2026-12-06)

- **A. Scoreboard reporting.** Label the Desert Mountain 2 draw share as "Princess parked" draws and report W − L
  beside the greedy win %; no change to the agent's incentives, the recipe or the round cap.
- **B. Opponent start hexes.** Add the Downtown start (0,16) to the Java-parking list (the starts
  `exclude_passive_opponent_starts` cuts).
- With them, on the Desert standoff (verbatim): "Just because a scripted engagement fails doesn't mean all approaches
  would fail. But we can't have the model sit in a corner and do nothing, that's not a success." The label reports the
  standoff; it does not accept it. A real solution is being scoped separately (BACKLOG header, 2026-12-06).

## A. "Princess parked" and W − L

**What "parked" is (measured, not inferred).** A draw is *parked* when its class at the cap is **P** — over rounds
31–40, line of sight in ≤ 20 % of the rounds and Princess's unit ending ≥ 80 % of them on the hex it began on — the
classes of [2026-12-04-scoreboard-cap80.md](2026-12-04-scoreboard-cap80.md). That class is what
[2026-12-04-desert-princess-parking.md](2026-12-04-desert-princess-parking.md) established as Princess parked out of
sight behind the ridge ((4,3) / (4,7)), the same move Java's Princess makes on the same states (32 / 32 Java games,
1,246 / 1,246 decisions).

**Source.** The cap-80 entry's run-1 records (`runs/analysis/cap80_1204/rec/run1_*`, `weapon_loss.py run`, env seeds
1–1000 per checkpoint, carried over: the games), which were played on exactly the `sb1202` checkpoints the
scoreboard reads (`runs/<run>/checkpoints/latest.pt`; `survey_table.py` matches a record to a run by the checkpoint
path inside it). The share is P / draws of those 1,000 games per seed — the draws at the 40-round cap plus the double
kills before it, the population the eval's draw share counts — pooled over the cell's seeds. These are not the eval
records' games (`eval.py` chains one seed through 1,000 resets); their draw shares agree within 1.0 point per cell
(cap-80 entry, sample check). `survey_table.parked_counts` recomputes the class from the round series; on the 12 Desert
runs it reproduces the cap-80 entry's `per_run.json` counts exactly (games, draws, P: 12 / 12).

| Desert Mountain 2 cell | eval draws (2 × 2,000 games) | parked / draws in the records (9401, 9402) | parked share | W − L (pooled) |
|---|---|---|---|---|
| UrbanMech | 33 % | 270 / 355, 245 / 330 | **75 %** | +41.5 |
| Hunchback | 28 % | 172 / 292, 162 / 293 | **57 %** | +41.3 |
| Preta | 21 % | 111 / 227, 95 / 204 | **48 %** | +48.8 |
| Jenner | 2 % | 4 / 17, 3 / 12 | 24 % | +26.6 |
| Trebuchet | 6 % | 13 / 78, 12 / 64 | 18 % | +57.1 |
| Locust | 36 % / 6 % (seed-split) | 31 / 358, 10 / 54 | 9 % / 19 % | +40.4 / +45.1 |

Draw shares and W − L are the eval records' (carried over: the games; the W − L arithmetic is new). The other Desert
draws are mostly class E (no sight, Princess moving: the agent evading a searching Princess; Locust 9401's mode) and,
for the Trebuchet, double kills before round 40 (94 of its 142 record draws).

**Format** (`survey_table.py`; BASELINES `sb1202` section regenerated with
`--suffix sb1202 --seed 9401,9402 --boards woodland,desert,grass,grassew --parked runs/analysis/cap80_1204/rec`):

- Every cell: `**win %**<zone marker> (draw % d[, N % parked], rounds r; W−L ±x)`. The bold win % and its zone
  markers (†, ‡, §) are unchanged and come first, so older references still match.
- The parked share only on Desert Mountain 2 (`PARKED_BOARDS`); a Desert run without a record reads
  "parked not measured".
- `--seed 9401,9402` prints a table pooled over the seeds first (evals pooled), then one per seed; a cell whose seeds
  are more than 10 points apart (Locust Desert) shows both values and "seed-split: per-seed tables", no pooled number
  (the BASELINES rule "no single value").
- The per-pairing table gains a W−L column and the parked share after W / L / D.

Example row (pooled table):

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands 32×17 | Grasslands 32×17 E/W | Mean |
|---|---|---|---|---|---|
| UrbanMech UM-R60 | **77.5** (5 % d, 13 r; W−L +60.2) | **54.1** (33 % d, 75 % parked, 21 r; W−L +41.5) | **70.2** (11 % d, 17 r; W−L +51.6) | **74.1** (10 % d, 18 r; W−L +58.0) | 69.0 |

Every win %, draw % and round count of the regenerated `sb1202` tables equals the tables they replace except one row
mean: UrbanMech 9402, 69.0 → **68.9** (68.95 rounded; the old tool prints 68.9 on the same records too — the
checked-in 69.0 was not the tool's output).

## B. Downtown (0,16)

**Evidence and how far it reaches.** Java's Princess as an UrbanMech, starting on (0,16) against an UrbanMech
standing on (8,0) (north edge), steps to (1,15) and stays there 38 rounds, never in sight, in both Java games
(megamek `rl-mtc-dump` `4496dba65f`, `runs/analysis/desert_parking_1204/J_dt/UrbanMech_rl8-0_opp0-16_s{1,2}`), and
the sim's does the same (20 / 20; [parking entry](2026-12-04-desert-princess-parking.md) Q4). That covers one unit
(UrbanMech, mirror) and one strip (south: the opponent drawn against a unit on the north strip). The corner also
belongs to the west strip (drawn against the east edge); no Java game covers it, so it is **not** cut there (the
sim's share there is 0.55, 205 of 230 no-contact games on (1,15)). Not applied to other units: (0,16) is a start of no other
opponent's zone except the Jenner's (the others cannot leave the pocket), and the Jenner's Princess comes out from
it (no contact 4 / 180 south, 3 / 210 west); no Java game was played for any other unit.

**Rule.** The margin rule cannot cut it — the UrbanMech south strip is a continuum (seven hexes at 0.75–1.0, then
(9,16) 0.50) — and the board's `JAVA_PARKING` holds only the cul-de-sac. So the tool gains an explicit list,
`JAVA_PARKING_STARTS` (board → unit → strip → start hex → its Java parking hexes), and the rule: a listed start is cut
on its strip **without the margin condition** when the measurement still confirms it — share ≥ ½ and at least half of
its no-contact games end on its listed parking hexes (counted into its third `measured` number). Entry:
`City (Downtown) / UrbanMech UM-R60 / south / (0,16) → [(1,15)]`. `build --write --commit f3ee3f9` from the stored
`f3ee3f9` cells (copied to `runs/princess_starts_f3ee3f9/`; the build on master reproduced the checked-in file byte
for byte first) rewrites the file: `excluded` gains `south: [[0, 16]]` for the UrbanMech, `measured` (0,16) south
`[349, 360, 0]` → `[349, 360, 345]`, the header gains `java_parking_starts` and the rule text; nothing else changes.

**Zones** (`MegaMekSimEnv.zone_summary_for_config`, every RL unit × opponent unit × axis on the five survey boards,
360 records, before / after): **2 change**, both Downtown, opponent UrbanMech, axis N/S:

| RL unit | opponent south zone | cut | zone hash |
|---|---|---|---|
| UrbanMech | 22 → 21 | (0,16) | `f72b1b176363` → `b2feec4c133f` |
| Jenner | 22 → 21 | (0,16) | `f72b1b176363` → `b2feec4c133f` |

With a Locust, Preta, Hunchback or Trebuchet on the RL side the corner was never a start (`connected_deploy_hexes`:
the sealed pocket is left only through buildings those units cannot enter); E/W axis and every other board
unchanged. `survey_table.py` will mark an UrbanMech Downtown cell evaluated from now on † (‡ if mixed with older
evals) — expected; the `632bfc5` UrbanMech Downtown cell's existing evals stay unmarked.

**Game hash** (`tools/validation/game_hash.py check`, `--jobs 4`, both references, both pathfinder forms): only
`urbie_downtown` (8 / 8 games) and `urbie_downtown_long` (8 / 8) differ — the opponent's south zone is one hex
shorter, so every seeded deployment draw of the cell moves; the new digests are identical in the compiled and the
pure-Python form. Both references re-recorded from the clean zone commit `8a03089` (`record --games 8 --jobs 4`, both forms identical;
only those two cells change in the files; `tests/test_game_hash.py` pins the new `sim` field `8a03089`).

**Parity gate**: not affected — it plays fixed start pairs through `Game` directly (`outcome_parity.py` sim runner),
never the env's deployment zones, and no sim rule changed. Run anyway on the groups the zone touches
(`outcome_parity.py gate --workers 4 --only 'urbanmech.*citydowntown'`, tree `787115b`, compiled): 2 groups, 1,800 sim
games, both **ok**, every move +0.0 — "GATE: no group moved".

## Files

- `tools/analysis/princess_start_hexes.py` (`JAVA_PARKING_STARTS`, `java_parking_starts`, `default_exclusion(...,
  java_starts)`), `megamek_gym/sim/passive_opponent_starts.json` (rebuilt), `tests/test_passive_starts.py`.
- `tools/analysis/survey_table.py` (`window_class`, `parked_counts`, `merge_seeds`, `PARKED_NOTE`, `--parked`,
  `--seed a,b`), `tests/test_survey_table.py`, `docs/experiments/BASELINES.md` (`sb1202` tables).
- `tests/data/game_hashes.json`, `tests/data/game_hashes_long.json` (the two UrbanMech Downtown cells).
