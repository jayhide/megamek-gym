# Ammunition explosion damage through `apply_damage` (T-011)

> **Bottom line** — *Ammo explosion damage: armor skipped, CASE, the 20-damage count* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim's ammunition explosion deal its damage as Java's `damageEntity(.., ammoExplosion=true)`: armor, critical rolls, transfer, CASE, the 20?
> **A:** Yes: exact on every Java record replayed, two new duels pin armor skip, CASE and the 20-damage count with seeded errors; 109 / 320 and 29 / 88 hash games move, parity gate: no group moved.

Date: 2026-12-15 · Status: concluded
Git: megamek-gym `133a9da` (the port), review fixes `a41bc7e`, merged with master `dd358fd`; megamek `9d1d9e9efe` (not changed)

Who measured what: **[author]** the implementer of `133a9da`, **[reviewer]** the independent review,
**[fixer]** the review fixes and the re-record (this entry).

## The rules (Java lines)

Java's `explodeEquipment` hands the bin's damage to `damageEntity(.., ammoExplosion=true)`
(TWGameManager.java:24291, 24358), after the pilot's two hits and the automatic ejection. The sim's
explosion now takes the same path, `firing.apply_damage(.., ammo_explosion=True)`:

- the armor is skipped in every location of the chain (TWDamageManager.java:3342), so an explosion
  never sets the -3 overshoot;
- every location whose structure it hits rolls its critical hit, the one it destroys included
  (:924-943, 1152); a chain explosion nests inside that roll;
- the rest goes inward unless the location has CASE (:1098-1107, `Entity.locationHasCase`: of the
  sim's units, the Preta's left torso);
- a center torso it destroys dooms a crew that did not eject (:1083-1087);
- its structure damage counts toward the phase's 20-damage piloting roll (:933, 1009).

## Incidental behaviour changes

All of these are in `133a9da`; each was reviewed against Java, none is a separate fix.

- **A destroyed center torso or head destroys the unit before that location's critical rolls**, for
  any damage (:1026-1094 before :1152). Dice order when a normal hit destroys a center torso whose
  critical roll hits a loaded bin **[fixer, probe on a Locust whose MG bin is in the center torso]**:
  the unit is destroyed and abandoned first, then the roll (2d6) and the slot draw are made; the bin
  explodes into a location at 0 structure, so no pilot hits, no ejection roll and no further dice
  follow. Before the port the roll came first and the explosion's pilot and ejection dice were drawn.
- **`damage_this_phase` includes the fatal hit**: the old loop returned before adding the damage of
  the hit that destroyed the center torso or head.
- **No roll at 0 structure, for any damage**: a location reached at 0 structure that is not yet
  destroyed (a bin exploding in the location the hit has just emptied, before `destroyLocation`)
  takes nothing and rolls no critical; the damage moves inward.
- **`outcome_parity.end_cause`**: a full bin set off on a unit the engine destroyed earlier in the
  roll now destroys the center torso as well and reads `"ct"`, not `"engine"`
  (`test_outcome_parity.py::TestAmmoEndingInstrument::test_full_bin_after_the_engine_reads_the_center_torso`).
- **Reward**: the explosion's transferred damage now reaches the damage and location-destruction
  components (structure inward of the bin, locations it destroys), so returns of games that end in
  an explosion shift. `test_eval_seeding` stream pin **[author]**: greedy game 4 return 6.1 → 9.55
  (WIN), first sampled game -6.625 → -10.775 (LOSS), and the sampled games after it on the same
  stream are new trajectories. Explosions are common: **[reviewer]** 174 of 440 random-move games.

## Validation

- Replays on Java's dice **[author]**: `fire_exchange` and `physical_exchange` consume Java's
  explosion records (`crew_damage` source `explosion`) and the critical records inside each one, in
  order (`_own_record`); exploded units are compared in full. `test_physical_replay_games`: 8
  explosions in the 61 stored games and 6 in four `physical_stream_games` last rounds.
- **[reviewer]** seeded "armor not skipped" and "explosion damage not counted": both failed on 0 of
  the 69 stored replay games (every stored explosion is a full bin that destroys everything inward
  either way; none is on a Preta).
- **[fixer]** two JVM duels added to `FIRE_EXCHANGE_FIXTURES` (seeds from 12 and 24 collected
  duels), with seeded errors in `test_val_fire_exchange.py::TestAmmoExplosion`:
  - `exchange_one_round_bin` (Hunchback, one-round AC/20 bin, left torso bare, seed 7): 7 structure
    in the left torso, 13 into the center torso's structure (16 → 3), its 26 armor intact; armor
    taken first fails the replay (`CT armor/rear/internal`).
  - `exchange_preta_case` (Preta, full AMS bin behind CASE, seed 2): the left torso's 6 structure
    take 6 of 24, CASE holds 18, the pilot takes 2 hits and stays, and Java rolls "20+ damage"
    (5 + 10 + the explosion's 6 = 21); no CASE and damage not counted each fail the replay.
  - Coverage floor: `explosions >= 7` across the fire-exchange fixtures (measured 7).
  - Five of the twelve one-round-bin duels do not replay because the replay matches a critical
    record naming `AC/20 Ammo` to the loaded bin when the dry one was hit: `TODO.md` T-243 (replay,
    not a rule).
  - The crew-doom rule has no Java record: every non-CASE unit of the roster auto-ejects and the
    Preta's bin is behind CASE (`TODO.md` T-244).
- JVM suites on the review tree **[fixer]**: `test_val_fire_exchange.py` 48 passed,
  `test_val_physical_exchange.py` 41 passed, `test_val_crit_state.py` 12 passed (6 JVMs each).

## Whole-game effect

- Parity gate **[author]**: "GATE: no group moved" (61 cells, 25,000 games); 6,278 games diverge
  from master, 248 change outcome.
- Game-hash references **[fixer]**: before recording, 109 of 320 (main) and 29 of 88 (long) games
  differ, the same sets in the compiled and the pure-Python pathfinder, as the author reported;
  re-recorded on `dd358fd` (sim `a41bc7e`), then IDENTICAL on both references in both forms.
- Integrated with the other two 2026-12-15 sim branches on `sim-integ-1215b` (T-011 ammunition explosions, T-232 / T-233 Princess cache order and climb-off landings, T-234 weak buildings in the RL search; tree `7ad3b60`, sim `a51d051`): parity gate (`--workers 6`, 61 cells, 25,000 games) **no group moved**; game-hash references re-recorded there, 95 / 320 and 25 / 88 games differing from the T-011 references before recording (BattleForce 2 and Downtown cells, plus `locust_grassew` seed 1002, a digest-only change from the `psr_raw` key on Princess's cached-probability copies); `test_pred_reply.py::TestOracleHex` re-pinned to 290 decisions, 290 valid / 28 with a fall (new trajectories from seed 98, the RL list's path through the BattleForce 2 water).

## Next steps

- T-243: disambiguate the two same-named bins in the replay by Java's per-bin state.
- T-244: an `inject_state` auto-eject switch on the bridge, then a duel whose explosion takes the
  center torso of a unit that stays in it.
