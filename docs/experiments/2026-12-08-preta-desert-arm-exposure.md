# Preta Desert: how the RL Preta loses its Snub-Nose at 3M, 6M and 6M + cost

Date: 2026-12-08 · Status: **in progress** — design committed before any quoted game.
Git: megamek-gym branch `preta-arm-exposure` off master `0dd86a0`; games played in a clean worktree at that commit
(sim = master's: differs from the checkpoints' deploy `3a162de` only in Princess's sprint, off in these configs, and
opt-in observation switches). Compiled pathfinder built into a scratch dir, fingerprint `f57cc0dd3a1bc2bc` (= the box's).
megamek: not used (no JVM). Workstation, ≤ 4 processes, one torch thread each, main checkout's venv interpreter.

## Question

BACKLOG row "Preta Desert arm exposure: 6M vs 3M vs cost" (proposed by the [Preta Desert stand](2026-12-08-preta-desert-stand.md)).
In the Preta C-PRT-O mirror on Desert Mountain 2 the standoff follows the RL unit losing its right-arm Snub-Nose PPC; by
round 15 `sb1202` (3M) has lost it in 23.8 % of games, `b6m` (6M) in 13.2 %, `tc02x6m` (6M + `time_cost` 0.2) in 27.1 % [C].
How is it lost, and which factor of the exposure decomposition — shots taken, hit rate, location share, losses per hit —
carries the 6M policy's lower rate and the cost arm's return to the 3M rate? 6M gave this cell +18.5 W − L [C]; whether
the gain is "learned to protect the arm" (a movement behaviour, as in [Woodland](2026-12-03-preta-arm-loss-and-cap.md):
harder to hit, not shot at less) says whether it should carry to other cells, an input to the user's open budget decision.

Facts (rules, not measurements): the Preta's right arm is 13 armor + 7 structure = 20 points; Princess's Preta fires a
Snub-Nose PPC (10 / 8 / 5 damage to 9 / 13 / 15 hexes, no range modifier inside 9) and a head Light PPC (5 damage, ranges
6 / 12 / 18, minimum range 3), and kicks / punches at range 1. Unlike the Hunchback's AC/20 in Woodland, no single hit
takes the arm: at ≤ 9 hexes two Snub-Nose hits do, at 10–13 three. So k (losses per right-arm hit) carries prior damage
and range-dependent damage here, not ~1.

## Design

Checkpoints (`latest.pt`): `cnn-mir-preta-desert-sb1202__{9401,9402}` (3M baseline), `cnn-mir-preta-desert-b6m__{9401,9402}`
(6M), `cnn-mir-preta-desert-tc02x6m-ds1206__{9401,9402}` (6M + `time_cost` 0.2; box queue `runs/queue__20261207_171857`).
Env seeds 1–1,000 each, greedy, cap 40: `tools/analysis/weapon_loss.py run --num-games 1000 --seed-base 1` (default
weapon = the RL unit's first, the Snub-Nose). Six runs, 6,000 games.

**Gate before any reading**: every game equals the stored `loss_anatomy.py run` record of the same checkpoint and seed
(`runs/analysis/desert_standoff_1208/rec/` for `b6m` / `tc02x6m`, `runs/analysis/loss_anatomy_1204/rec/` for `sb1202`) in
outcome, rounds, start hexes and the whole round series (`runs/analysis/preta_arm_1208/scripts/gate.py`, gitignored). A mismatch stops the reading. A 30-game
smoke of the gate on `b6m` 9401 (0 mismatches; 4 Snub-Nose losses seen, nothing else read) was run before this design was
written.

### Measures (window: rounds 1–40, the Snub-Nose loss = weapon destroyed, its location destroyed or breached)

- **M1 cause**: losses by source (Princess's Snub-Nose / Light PPC / physical / fall / other) and mechanism (`arm`,
  `transfer`, `critical`, `other`); loss round; the arm's armor / structure before the taking hit.
- **M2 decomposition**: L = Snub-Nose losses to Princess's weapon fire per game = S × h × q × k, over the at-risk shots
  (every shot of Princess's weapons at the RL unit in rounds while its Snub-Nose is intact): S = at-risk shots per game,
  h = hit rate, q = share of hits on the right arm, k = losses per right-arm hit. For each comparison, the share of
  log(L_a / L_b) each factor carries: **budget** = `sb1202` vs `b6m`, **cost** = `tc02x6m` vs `b6m`. Pooled per arm over its
  two seeds; also per seed pair (2 × 2 pairs per comparison). Also per weapon (Snub-Nose, Light PPC) and in a rounds 1–15
  window (the stand entry's class window).
- **M3 what each factor is made of** (descriptive, not in the rule): S = intact rounds per game × at-risk shots per intact
  round, and the RL unit's own shots at Princess per game while intact (if both sides' shots fall together, it is
  disengagement, not protection); h by the to-hit number's parts on the at-risk shots: the RL unit's movement modifier (from
  hexes moved / jump), partial cover, Princess's own movement modifier, range / minimum range, the rest (heat, prone,
  other); k by the damage of the hits on the arm (range bracket of the Snub-Nose) and the arm's state before the taking hit.
- **M4 dice check**: right-arm hits observed / expected (Σ P(hit | to-hit) × P(right arm | table) over the at-risk shots),
  per arm.

## Predictions (committed)

- M1: Princess's Snub-Nose takes ≥ 2/3 of the losses (70 %); the modal mechanism is `arm` after a prior hit (60 %).
- M2 budget: h carries ≥ 50 % (40 %), S ≥ 50 % (35 %), mixed / q / k (25 %). (The BACKLOG row's guess: `b6m` takes as
  many shots at higher to-hit numbers, 55 %.)
- M2 cost: S carries ≥ 50 % (45 %), h ≥ 50 % (35 %), else (20 %).
- M4: observed / expected within 0.8–1.25 on every arm (75 %).

## Decision rule

1. **Cause**: Princess's Snub-Nose ≥ 2/3 of the losses → "the arm is Princess's Snub-Nose"; else the largest classes named.
2. **Budget**, pooled: the factor with ≥ 50 % of log(L_sb1202 / L_b6m) names the mechanism: S → **"shot at less"**
   (exposure count), h → **"harder to hit"** (the Woodland mechanism), q → **"side presented"**, k → **"damage per hit /
   prior damage"**; no factor ≥ 50 % → **mixed**, shares reported. The named factor must point the same way (L_b6m lower
   through that factor) on ≥ 3 of the 4 seed pairs, else **seed-split**.
3. **Cost**: the same on log(L_tc02x6m / L_b6m).
4. **Window**: if the factor the rule names in rounds 1–15 differs from rounds 1–40, the verdict is reported as
   **window-dependent** with both.
5. **Dice**: M4 within 0.8–1.25 on every arm → losses are dice on the measured exposure; outside → named.
6. **Reading for the budget decision**: budget = "harder to hit" (or "side presented") → "learned to protect the arm by
   movement", the Woodland mechanism; it is a behaviour about the opponent's main gun that can carry to other cells where
   losing a main-gun limb decides games. "Shot at less" → split by M3: if the RL unit's own shots fall about as much
   (within ±1/3 of the S ratio) → **disengagement**, not protection; else **protection by exposure count**.

## Runs

## Results

## Conclusion

## Next steps
