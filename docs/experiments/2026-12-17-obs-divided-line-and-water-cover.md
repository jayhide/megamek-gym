# The observation's divided-line side and a water leg-cover plane (T-023, T-683)

> **Bottom line** — *Observation divided-line LOS follows Java; water leg-cover plane* · kind `sim-port` · verdict `ported`
> **Q:** Can the observation read Java's side of a divided line (T-023), and tell the agent when water covers its legs (T-683), pinned to stored Java records?
> **A:** Yes: `obs_divided_java` (default on, legacy off) matches Java on 19,944 stored per-move LOS and 1,347 fire lines (table: 6 and 2 wrong). `water_cover_channel` (off): one plane. Play unchanged.

Date: 2026-12-17 · Status: concluded (no training)
Git: megamek-gym branch `t023-obs-cover` off `parity-nowake` `fa66c8f`; megamek `6463b6e96d` (read only, no JVM)

## Question

The user decided on 2026-12-16 (DECISIONS.md) that:

- The observation's line of sight and cover follow Java's one-sided rule on divided lines (T-023). Fire had already ported the rule ([2026-12-16-jumped-target-tohit.md](2026-12-16-jumped-target-tohit.md)).
- The leg cover of depth-1 water becomes an agent input of its own (T-683, [2026-12-06-obs-los-gap-and-cap80-column.md](2026-12-06-obs-los-gap-and-cap80-column.md)).

Both are prerequisites of the batch retrain.

## The rules

**Divided lines.** Where the hex line runs between two hexes (bearing an odd multiple of 30°), Java `LosEffects.losDivided` (LosEffects.java:1290-1466) does the following:

- It sums each side's woods, building levels and the target's partial cover. The cover is the +1 under Total Warfare (`partialCoverModifier`, :1176-1186).
- It takes the worse side whole: `lVal > rVal`. A tie goes left only when the left side has attacker cover.
- The sim's standing table (`compute_los` / `compute_partial_cover`) takes the worse woods and either side's cover. On a divided pair it can show cover where Java has none. Where the cover lies on the side whose woods lose, it can also show no line where Java has one.

**Water leg cover.** Java `PartialCover.isInPartialWater` (PartialCover.java:83-93) applies when all of the following hold:

- the target is a mek (`canReceive`);
- it is standing (`height() > 0`);
- the water level is exactly 1 (2 for a superheavy);
- `relHeight() == 0`: its top is at the surface. A mek on a bridge deck above the water is excluded.

Its javadoc: it "applies even when the attacker is higher than the target, because the water surrounds the Mek". ComputeTerrainMods.java:254-298 sets `COVER_HORIZONTAL` for it, so every weapon attack rolls on `HIT_PARTIAL_COVER`.

- The +1 "target has partial cover (water)" is added only when the line gave no cover (`addWaterPartial`) and the weapon is not under water. ComputeToHit.java:340 defines an underwater weapon: its location is WET.
- An underwater weapon gets the partial-cover table plus `COVER_UPPER`, and no +1.
- Kicks and punches use their own tables (KickAttackAction.java:398-420, PunchAttackAction.java:345-378).
- The sim already had all of this in `firing.water_partial_cover` / `water_cover_plus` / `target_has_partial_cover`.
- The leg cover therefore depends only on the target's own state (posture, water depth, height in the hex). It does not depend on who fires or from where. It is a rules fact of the RL unit's position and valid against any opponent.

## What changed

**`obs_divided_java`** (config, default `true`; `LEGACY_DEFAULTS` false):

- `Game.obs_los_table` is a `los.JavaSideLos` view of the game's table. It returns the table's (LOS, cover) everywhere except a divided pair whose table cover is set; there it returns `LosTable.fire_effects` at standing heights, the same function fire reads.
- Under `obs_los_rule`, `firing.unit_los` called with the view returns `unit_fire_los`.
- Every observation reader goes through it:
  - per-move `has_los_per_enemy` / defensive / offensive cover (`_build_observation`, `obs_los.annotate_moves`);
  - `has_los_current` (`_los_from_rl`, `obs_los.los_current`). This is the gate of the cover reward and of the no-contact cost.
  - the reach block's LOS / cover planes (`reach.py:113`, one line);
  - the reply / known / predicted-reply LOS planes (`reply.py:292`, `pred_reply.py:247`, one line each; Princess's move choice in `reply.py` keeps the table);
  - `obs_los.los_block` off the surface;
  - the `agent_target` mask (`env.spatial_target_mask`).
- Princess, the rules gates (`game_combat._find_closest_enemy_with_los` and the `agent_target` gate, T-007) and the dice read the game's table as before.
- The `Game` class default is off, so a `Game` built without the env (scripted tests, tools) is unchanged.

**Why a key with a legacy default, and default on.** It follows the repo's precedent for a correctness change that alters observation values:

- `exclude_passive_opponent_starts`: new key, default on, `LEGACY_DEFAULTS` off.
- A checkpoint saved before the key loads with it off and sees the inputs it was trained on, bit for bit.
- The user's decision makes it the recipe.
- An unconditional change would have shifted every existing checkpoint's inputs on divided lines without a way back.

**`water_cover_channel`** (config, default `false`; sim only):

- One plane, last of all (after the destination-move block).
- It holds 1.0 at a destination hex where a move the env's (hex, facing) lookup executes leaves the RL unit with `firing.water_partial_cover` true. The unit's end state comes from `obs_los.rl_ghost`: prone after a stay, a kept-down move or an impossible get-up; on the bottom or on a deck.
- It is the best case over the hex's executed moves, the convention of the destination-move planes.
- Off, the observation is bit-identical.
- The agent (`spatial_agent_kwargs`), `tests/sim_validation/policy_inputs.py` and the training inspector know the plane.
- It is not folded into the +1 cover plane. The +1 cover plane already carries the water's +1 under `obs_los_rule` (the rule's `target_has_partial_cover`); the new plane carries the hit table, which applies whatever the line.

## Measured

**Standing ordered pairs that change** (every pair of the board, both units standing on the surface):

| Board | pairs | divided | divided + table cover | LOS false→true | cover true→false |
|---|---|---|---|---|---|
| Woodland | 73,712 | 6,084 | 824 | 5 | 285 |
| BattleForce 2 | 73,712 | 6,084 | 547 | 0 | 180 |
| Downtown | 73,712 | 6,084 | 261 | 0 | 168 |
| Desert Mountain 2 | 73,712 | 6,084 | 400 | 0 | 196 |
| Grasslands 32x17 | 295,392 | 17,972 | 3,828 | 5 | 1,524 (with the 5) |

- No line is removed and no cover added. Every difference is on a divided pair with table cover.
- The entry of 2026-12-16 counted only the pairs where Java has a line (Woodland 41). The cover planes show cover whether or not there is a line, so the numbers above are what the observation sees.

**Decisions whose observation changes** (a scratch script, not in the repo):

- Setup: the scoreboard cells with known reply (zero fill); Trebuchet, Locust and Hunchback mirrors; seeds 1-10; a policy that keeps range 4 with probability 0.7.
- The two envs run in lockstep with the same actions. Round logs were asserted equal at every step.

| Board | decisions | observation differs | planes (decisions) | reward differs |
|---|---|---|---|---|
| Woodland | 336 | 132 (39 %) | def cover 58, reach LOS fraction 52, off cover 51 | 0 |
| BattleForce 2 | 320 | 58 (18 %) | def cover 40, off cover 29 | 0 |
| Downtown | 528 | 44 (8 %) | def cover 26, off cover 18 | 0 |
| Desert Mountain 2 | 393 | 29 (7 %) | def cover 27, off cover 6 | 0 |
| Grasslands | 289 | 104 (36 %) | def cover 66, off cover 58, reach LOS fraction 24 | 0 |

A decision counts when any value differs, usually a few hexes of a cover plane.

**The water plane in the same games:**

| Board | decisions with a hex lit | lit hexes per decision |
|---|---|---|
| BattleForce 2 | 118 of 320 | 1.3 |
| Downtown | 62 of 528 | 0.12 |
| Woodland, Desert, Grasslands | 0 | 0 (no depth-1 water) |

**Java pins** (`tests/test_obs_cover_java.py`):

- Source: `tools/validation/obs_cover_states.py` over the raw state corpus `runs/java_corpus/6463b6e96d/raw/` (864 games, 5 boards) into `tests/data/obs_cover_states.json.gz`.
- Per-move `has_los` (Java's `LosLookupTable`, standing meks), 19,944 distinct pairs: the view agrees on all. The table is wrong on 6: Grasslands (10,10)/(8,13); Woodland (1,16)/(4,12), (10,5)/(4,5), (2,15)/(4,12), (5,7)/(15,7), (8,7)/(14,7).
- Fire lines and cover from the firing reports, 1,347 distinct standing dry pairs: the view agrees on all. The table shows cover Java does not on 2: Grasslands (14,0)/(12,3), Woodland (0,5)/(6,5).
  - Records after any building event in their game are skipped; a collapse changes the terrain.
- Hit tables, 5,292 weapon hits with the target's state:
  - every hit on a mek standing in depth-1 water is on the partial-cover table: 403, of them 281 from a higher attacker and 12 from an attacker in water;
  - every other partial-cover hit has a line or short-building cause: 404.
  - A hit is attributed to the last weapon attack before it, and skipped if a PSR lies between (fall damage uses the normal table). Kick / punch hits are not attributed: Java logs the attack after its hit.
- The view is checked against `fire_effects` on every pair of the five boards, both its lazy and eager forms.

**Game-hash references** (`tools/validation/game_hash.py check`, nothing recorded into `tests/data`):

- Tree as is: `game_hashes.json` 221 of 320 games differ; `game_hashes_long.json` 62 of 88.
- With `obs_divided_java` forced off (a wrapper, not in the repo): both IDENTICAL.
- With the observation bytes left out of the game digest (a wrapper, not in the repo; actions, masks, move enumerations, round log, outcome and the reward digest kept), the tree with the key on equals the tree with it off: both cell sets IDENTICAL, rewards included.
- So the digests change only through the observation bytes. Princess's moves, the dice, the masks and the rewards of these games are unchanged.
- The references are not re-recorded on this branch, so `tests/test_game_hash.py` fails on 30 tests that read them. With the key's default off, all 39 pass.
- Re-record at integration, on the integrated tree: `game_hash.py record --out tests/data/game_hashes.json` and the same with `--long` for `game_hashes_long.json`.

**Parity gate:** not run. Rules, Princess and dice are unchanged. The game-hash comparison above covers whole seeded games including Princess's enumerations, and `tests/test_self_consistency.py` pins the rule pairs.

**Speed** (a scratch script, ms per env step, best of 3 interleaved, 8 random games per arm):

| Cell (known reply on) | legacy | `obs_divided_java` | + water plane | legacy + `obs_los_rule` | `obs_divided_java` + `obs_los_rule` |
|---|---|---|---|---|---|
| Jenner Grasslands | 54.1 | 53.3 | 47.9 | 45.2 | 48.4 |
| Trebuchet Woodland | 24.6 | 24.9 | 25.3 | 26.6 | 24.3 |
| Locust BattleForce 2 | 52.9 | 52.7 | 53.1 | 53.9 | 55.9 |

- Measured on a loaded machine (load 19-27 on 16 threads), so the noise is about ±10 %: the water plane timed faster than the arm without it on Grasslands. No arm differs beyond that noise.
- A first version of the view, before its eager overrides were precomputed, cost about 17 % on Grasslands (62.6 vs 53.7 ms; cProfile: `JavaSideLos.has_partial_cover` and `_degree` per call). The branch has the fixed version.

## Princess (T-079), probe only

The same view applied to Princess's table LOS (a monkeypatch, not in the branch) gives:

- `test_princess_rank_terms.py`: the 5 KNOWN T-079 states (Woodland Locust 5/2, 6/2; Trebuchet 3/5) now match Java;
- `test_princess_herding.py`: its pinned counters move.

Her line of sight on divided lines is therefore probably the same rule. The port belongs with the parity gate and the hashes (T-079's *Next*).

## Behaviour changes, all

1. Default observation on divided lines (`obs_divided_java` on). Not in old checkpoints.
2. `has_los_current` on a flip pair (5 + 5 pairs) moves the cover reward's and no-contact cost's gate there; 0 reward changes measured.
3. `agent_target` mask on a flip pair: now offers the target, while the rules gate (table, T-007) refuses it, the same mask-vs-gate class T-007 already names.
4. `decision_state.py` (JVM, not run here) now requires every per-move `has_los` to equal Java's; the accepted divided class is gone.
5. `test_self_consistency.py`: the `rule_fire` and `obs_fire` T-023 classes are now 0 under the default. The `java_los` class is relabelled T-079: `los_effects` is the table's and Princess's line.
6. `test_java_corpus.py` `F-divided` (12, the fire path's corpus residue) is re-cited as unverified, not T-023.
7. `obs_los_gap.py` and `test_obs_los_rule.py` read the observation's table (`Game.obs_los_table`) as their truth. The legacy reading is kept in `test_obs_los_gap.py`.
8. `test_eval_seeding.py` and `test_melee_variants.py` pin games of a random-weight policy, so their checkpoints now save `obs_divided_java: false`: those are the games they were pinned on. `policy_inputs.rebuild_game` takes the key from the config, as it takes `obs_los_rule`.
9. The LOS table cache fingerprint changes (`los.py` edited), so each board's table is rebuilt once. Its values are unchanged.

## Recipe lines

```yaml
obs_divided_java: true        # the default; set only to be explicit
water_cover_channel: true     # +1 plane
obs_los_rule: true            # as planned for the batch retrain
```
