# Does 6M teach protecting the main gun? Preta facing, Hunchback and UrbanMech Desert

> **Bottom line** — *Arm protection at 6M* · kind `diagnostic` · verdict `rejected`
> **Q:** Is the Preta Desert 6M left-side presentation a facing choice, and does 6M teach protecting the main gun in other one-sided-gun cells?
> **A:** Preta: a facing choice, not a response to arm hits. Elsewhere no: 6M loses the gun more often (Hunchback AC/20 1.32x, UrbanMech AC/10 1.70x) with no left-side shift; the Preta's is one cell's accident.

Date: 2026-12-08 · Status: **concluded 2026-12-08 — Preta's is one cell's accident**: the Preta's 6M left-side
presentation is a facing choice (92 % of the shift within the same hex and bearing), but in Hunchback and UrbanMech Desert
the 6M policies lose their main gun *more* often than 3M (R = 1.32 / 1.70, every seed pair) and do not turn the gun side
away; in the UrbanMech cell it is the 3M policy that shows its left side (75 vs 20 % of volleys), with its gun arm turned
off the fight. Design committed (`bf41737`) before any quoted game.
Git: megamek-gym branch `arm-protection-6m` off master `fdb4857`; games played in a clean worktree of that branch
(tree under `megamek_gym/` = master's `fdb4857`), compiled pathfinder built into a scratch dir (fingerprint
`f57cc0dd3a1bc2bc`, = the [Preta arm entry](2026-12-08-preta-desert-arm-exposure.md)'s and the box's),
`MEGAMEK_EXPECT_COMPILED_PATHFIND=1`. megamek: not used (no JVM). Workstation, ≤ 4 processes, one torch thread each,
main checkout's venv interpreter.

## Question

The two proposed BACKLOG rows of the [Preta Desert arm exposure](2026-12-08-preta-desert-arm-exposure.md) entry, joined:
**does a 6M training budget teach a general "protect the limb that carries the main gun" behaviour, or is the Preta Desert
finding one cell's accident?** There the 6M policy (`b6m`) lost its right-arm Snub-Nose PPC less often than 3M
(`sb1202`) — 19.2 vs 27.0 % of games by round 40 [C] — without being shot at less: it presented its left side to Princess
(left-table at-risk volleys 27–47 vs 9–15 % [C]) and a first arm hit was less often followed by the second (P(≥ 2 | ≥ 1)
0.36–0.44 vs 0.47–0.48 [C]); the two 6M seeds differed by a factor 1.8 in the facing share. Input to the user's open
training-budget decision (6M vs 3M, [budget 6M](2026-12-04-budget-6m.md)).

1. **Preta facing: deliberate or geometry?** Is the left-side presentation a facing choice (at the same hex, with
   Princess at the same bearing, `b6m` faces differently) or a by-product of where it stands?
2. **Another one-sided-gun cell**: the same exposure reading on Hunchback Desert Mountain 2 mirror (AC/20 in the right
   torso, RT 20 + 12 = 32 points: two AC/20 hits, or a critical hit — the AC/20 fills 10 of the RT's 12 slots) and, as a
   second cell, UrbanMech Desert Mountain 2 mirror (AC/10 in the right arm, RA 10 + 5 = 15 points: two AC/10 hits).

Facts used (rules): on every unit the left table is the protective side for a right-side gun location — share of the 2d6
location roll on RA front / left / right / rear 5 / 3 / 7 / 5 of 36, on RT 5 / 4 / 7 / 5 (`weapon_loss.p_location`), so
presenting the left side protects the Preta's and UrbanMech's arm more than the Hunchback's torso. The hit table is fixed
by the attack's direction off the target's facing (`firing.determine_hit_side`: left = [210°, 270°)), so at a given pair
of hexes the side presented is the RL unit's facing.

## Design

### Records

- **Preta** (reading 1): the stored `weapon_loss.py run` records of the Preta entry, `runs/analysis/preta_arm_1208/
  run_{sb1202,b6m}_{9401,9402}.json.gz` (env seeds 1–1,000, greedy, cap 40; gated there against the stored
  `loss_anatomy.py` records, 0 mismatches [C]). No new games. `tc02x6m` records read alongside, not in the rule.
- **Hunchback / UrbanMech** (reading 2): new `weapon_loss.py run --num-games 1000 --seed-base 1` (cap 40, `train`,
  watched weapon = the RL unit's first: the AC/20 / AC/10) on `cnn-mir-hbk-desert-{sb1202,b6m}__{9401,9402}` and
  `cnn-mir-urbie-desert-{sb1202,b6m}__{9401,9402}` (`checkpoints/latest.pt`). Eight runs, 8,000 games.
- **Gate before any reading**: every new game equals the stored `loss_anatomy.py run` record of the same checkpoint and
  seed (`runs/analysis/desert_standoff_1208/rec/` for `b6m`, `runs/analysis/loss_anatomy_1204/rec/` for `sb1202`) in
  outcome, rounds, start hexes and the whole round series (`scripts/gate.py`). A mismatch stops the reading. A 30-game
  smoke on `hbk b6m 9401` (0 mismatches, nothing else read) was run before this design was written.

Scratch (gitignored): `runs/analysis/arm6m_1208/` (records, `scripts/`, outputs).

### Measures

**M-decomp** (reading 2, per cell; the Preta entry's M2 with the cell's gun): L = main-gun losses to Princess's weapon
fire per game (rounds 1–40) = S × h × q × k over the at-risk shots (every shot of Princess's weapons at the RL unit in
rounds while its gun is intact): S = at-risk shots per game, h = hit rate, q = share of hits on the gun's location (RT /
RA), k = losses per hit there. Share of log(L_sb1202 / L_b6m) per factor, pooled over the two seeds per arm and per seed
pair (2 × 2). Also: cause (M1: source, mechanism), the RL unit's own shots while intact, observed / expected hits on the
location, P(≥ 2 location hits | ≥ 1), and the left / front / right / rear mix of the at-risk volleys. Same numbers from
the fixed `weapon_loss.py report --opp-weapon <all her weapons>` as a cross-check of the scratch script.

**M-facing** (reading 1 on the Preta; also on the two new cells): over the at-risk volleys (Princess fires at the RL unit,
its gun intact), ℓ = share on the left table. Cell of a volley = (RL hex, 30° sector of the attack direction
`los._degree(RL hex, Princess hex)`), from `round_series[pos]` at fire time. Shift-share of Δ = ℓ_b6m − ℓ_sb1202 over the
cells both arms visit: **within** = Σ_c w_b6m(c) (ℓ_b6m(c) − ℓ_sb1202(c)) (same hex, same bearing, different facing) and
**composition** = Σ_c (w_b6m(c) − w_sb1202(c)) ℓ_sb1202(c) (where it stands); coverage = share of `b6m`'s volleys in shared
cells. If the fine cells cover < 60 %, the coarse cell (4 × 4-hex block, 30° sector) is used. Pooled and per seed pair.
Also within `b6m`: ℓ with the gun location damaged (armor below pristine) vs pristine, the pristine volleys reweighted to
the damaged ones' fine cells; and ℓ in rounds where the RL unit moves second (it sees Princess's final hex) vs first.

## Predictions (committed)

- Preta facing: within ≥ 2/3 of Δ — a facing choice (55 %); more after an arm hit (cell-matched +5 points, both
  seeds) (45 %).
- Hunchback: `b6m` loses the AC/20 less (R = L_b6m / L_sb1202 ≤ 0.8) (35 %); if it does, S or h carries it rather
  than q (the left table protects RT little) (60 %). Left-table share up under `b6m` by ≥ 5 points (30 %).
- UrbanMech: R ≤ 0.8 (40 %); left-table share up by ≥ 5 points (40 %).
- Joined: "one cell's accident or partial" (65 %), "general" (35 %).

## Decision rule

1. **Preta facing**: within / Δ ≥ 2/3 → **a facing choice**; ≤ 1/3 → **where it stands**; else **both**. Holds if the
   per-seed-pair branch is the same on ≥ 3 of 4 pairs, else **seed-split**. After an arm hit: **more** if the
   cell-matched damaged − pristine ℓ is ≥ +5 points on both `b6m` seeds, **not more** if < +2 on both, else unclear.
2. **Per new cell** (Hunchback, UrbanMech), the main gun:
   - **protects** — R ≤ 0.8 pooled and L_b6m < L_sb1202 on ≥ 3 of 4 seed pairs, and the factor with ≥ 50 % of
     log(L_sb1202 / L_b6m) (else the largest) is q, k or h (the movement factors). If it is S: protection by exposure
     count if the RL unit's own shots per game fall by less than a third of the fall of S (log scale), else
     **disengagement** (not protection);
   - **no protection** — R ≥ 0.9 pooled, or L_b6m < L_sb1202 on ≤ 1 of 4 pairs;
   - else **inconclusive** for that cell.
   - **facing part**: Δℓ ≥ +5 points pooled with within ≥ 2/3 → the cell shows the Preta's facing behaviour.
3. **Joined answer**: both new cells **protect** → **general**: 6M teaches protecting the main gun's location; exactly one
   → **partial** (named); neither, and at least one **no protection** → **Preta's is one cell's accident**; otherwise
   **inconclusive**. Facing is named general only if the facing part holds in the Preta and at least one new cell.
4. **Dice check**: observed / expected location hits within 0.8–1.25 on every arm, else named.
5. Reading for the budget decision: "general" → the 6M gain includes a transferable behaviour about the opponent's main
   gun; "accident" → the Preta Desert gain is not evidence that 6M carries such a behaviour elsewhere. Neither is a
   recipe proposal.

## Runs

Workstation, 2026-12-08, worktree `/tmp/claude-1000/s/545906844331/scratchpad/arm6m/wt` at `bf41737` (tree under
`megamek_gym/` = master `fdb4857`), compiled pathfinder `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`,
4 processes, one torch thread each, main checkout's venv interpreter. No JVM.

- Tool fix first (`5302ba7`): `weapon_loss.py report --opp-weapon` takes a comma-separated list; the "early" block's keys
  and reach come from the listed weapons (`d_le_<R>_seen_<label>`, `<label>_shot_rounds`; AC/20 → `d_le_9_seen_ac` /
  `ac_shot_rounds` as before) and the usable-weapon test finds the weapons by name (`run` records now carry
  `opp_weapons`; older records: the checkpoint's config, else index 0 with a warning). The single-weapon call on the
  [arm loss](2026-12-03-preta-arm-loss-and-cap.md) records (`runs/analysis/arm_loss_1204/run1_*`, 9 records, default
  `--opp-weapon AC/20`) gives the same report as before — the JSON equal to the stored `rep_run1.json` key for key; the
  only printed difference is the key order of `loss_round_by_src`, which was a set's order before (it changed with
  `PYTHONHASHSEED`) and is now first-seen order.
- 8 × `weapon_loss.py run --num-games 1000 --seed-base 1` (cap 40, `train`): all exit 0, ~6 min wall.
- **Gate: passed.** All 8,000 games equal the stored `loss_anatomy.py` records (`desert_standoff_1208/rec/` for `b6m`,
  `loss_anatomy_1204/rec/` for `sb1202`) in outcome, rounds, start hexes and round series: 0 mismatches.
- Preta: the stored records of the Preta entry, no new games. `decomp.py` on them reproduces that entry's M2 numbers
  exactly (L 0.261 / 0.186, shares S 5 / h 20 / q 32 / k 43 %), and `facing.py` its left-table shares (14.8 / 9.3, 26.6 /
  46.7 %).
- The fixed `report --opp-weapon "<all her weapons>"` gives the same S, h, q, k and losses as `decomp.py` in both new cells.
- Records and scripts (gitignored): `runs/analysis/arm6m_1208/` — `run_<cell>_<arm>_<seed>.json.gz`, `gate.txt`,
  `scripts/{gate.py,decomp.py,facing.py,runall.sh,gate_all.sh,env.sh}`, outputs `decomp_{hbk,urbie}.txt`,
  `facing_{preta,hbk,urbie}.txt`, `report_{hbk,urbie}.{txt,json}`.

Every number below is measured here unless marked [C].

## Results

### 1. Preta facing (stored records; at-risk volleys = Princess's volleys at the RL unit while its Snub-Nose is intact)

| Arm, seed | volleys | left table | front | right | rear | left, RL moves first / second |
|---|---|---|---|---|---|---|
| `sb1202` 9401 / 9402 | 9,893 / 9,896 | 14.8 / 9.3 % | 69.0 / 82.0 | 11.4 / 4.7 | 4.8 / 4.0 | 14.0 / 15.6 · 6.7 / 12.0 |
| `b6m` 9401 / 9402 | 9,582 / 9,797 | 26.6 / 46.7 % | 66.4 / 46.5 | 4.2 / 5.6 | 2.8 / 1.2 | 17.8 / 35.2 · 63.5 / 24.2 |
| `tc02x6m` 9401 / 9402 (not in the rule) | 9,000 / 9,092 | 1.4 / 14.5 % | 94.4 / 82.4 | 3.1 / 2.1 | 1.0 / 1.0 | |

Shift-share of Δ = ℓ_b6m − ℓ_sb1202 over (RL hex, 30° attack sector) cells (fine cells cover 89 % of `b6m`'s volleys,
94 % of `sb1202`'s): pooled Δ +25.2 points on shared cells, **within +23.1, composition +2.0: within share 0.92**. Per seed
pair (sb1202 × b6m): 9401 × 9401 1.40, 9401 × 9402 0.67, 9402 × 9401 1.23, 9402 × 9402 0.87 — all four ≥ 2/3 (one at the
boundary). Moves first / second: within 0.68 / 1.69 (when it moves second, so sees Princess's final hex, the whole
difference is facing). Coarse cells (4 × 4 blocks): within share 1.16 pooled, 1.10–1.33 per pair.

After an arm hit (within `b6m`, damaged-RA volleys vs pristine ones reweighted to the same fine cells): +1.8 (9401) and
−0.3 points (9402). The raw rise (24.7 → 30.4, 45.4 → 49.7 %) is where the damaged unit stands, not a turn.

### 2. Hunchback Desert (AC/20, right torso)

| | `sb1202` 9401 / 9402 | `b6m` 9401 / 9402 |
|---|---|---|
| L (AC/20 losses to Princess's fire per game, r1–40) | 0.078 / 0.071 | 0.105 / 0.091 |
| lost by r40, any cause (pooled) | 8.6 % | 11.4 % |
| S at-risk shots / game | 10.63 / 9.98 | 11.73 / 10.26 |
| h | 0.426 / 0.451 | 0.438 / 0.431 |
| q (hits on RT) | 0.148 / 0.141 | 0.149 / 0.149 |
| k (losses per RT hit) | 0.117 / 0.112 | 0.137 / 0.138 |
| P(≥ 2 RT hits \| ≥ 1) | 0.37 / 0.38 | 0.39 / 0.44 |
| RL's own shots / game while intact | 13.3 / 12.2 | 14.7 / 12.7 |
| left-table volleys | 4.8 / 1.2 % | 2.0 / 1.9 % |
| obs / exp RT hits | 1.04 / 1.02 | 1.06 / 1.04 |
| W − L per 100 games (pooled) | 41.8 | 42.0 |

**R = 1.32** pooled (log(L_sb1202 / L_b6m) = −0.27; shares S 24, h −3, q 12, k 67 %); `b6m` higher on 4 / 4 seed pairs
(R 1.17–1.48); rounds 1–15 the same (R 1.39). Cause: Princess's weapon fire 149 / 196 of 172 / 227 losses (falls 22 / 31) (AC/20 75 /
101, Medium Laser 62 / 84), mostly by a critical hit on the AC/20's slots (131 / 183; the AC/20 fills 10 of the RT's 12),
taking shot at range 3 in 67 / 66 %. Facing: left share 3.1 → 2.0 % pooled (Δ −1.1 points, within −2.3), the RT almost
always shown on the front table (92 % both arms).

### 3. UrbanMech Desert (AC/10, right arm; the arm hangs on the RT)

| | `sb1202` 9401 / 9402 | `b6m` 9401 / 9402 |
|---|---|---|
| L (AC/10 losses to Princess's fire per game) | 0.130 / 0.131 | 0.219 / 0.224 |
| lost by r40, any cause (pooled) | 13.3 % | 23.6 % |
| S | 6.92 / 7.20 | 9.21 / 9.15 |
| intact rounds / game | 19.8 / 19.2 | 12.5 / 12.5 |
| h | 0.429 / 0.429 | 0.437 / 0.436 |
| q (hits on RA) | 0.096 / 0.097 | 0.127 / 0.125 |
| k | 0.458 / 0.440 | 0.428 / 0.449 |
| RL's own shots / game while intact | 8.16 / 8.34 | 10.80 / 10.51 |
| left / front / rear table | 75.7 / 8.5 / 15.5 · 74.5 / 13.1 / 11.6 % | 20.8 / 75.7 / 2.5 · 18.5 / 77.7 / 2.4 % |
| obs / exp RA hits | 1.01 / 0.97 | 0.99 / 0.96 |
| W − L per 100 games; round-cap draws (pooled) | 39.0; 32.4 % | 43.5; 11.4 % |

**R = 1.70** pooled (log −0.53; S 50, q 52, h 3, k −4 %); `b6m` higher on 4 / 4 seed pairs (R 1.67–1.72); rounds 1–15
the same (R 1.68). The RL unit's own shots rise with S (log ratio −0.26 vs −0.26): the 3M policy is shot at less because it
fights less (a standoff cell: cap draws 32 vs 11 %). Cause: Princess's AC/10 225 / 373 of 266 / 473 losses, mostly
`transfer` (the right torso destroyed, 184 / 294). Facing: the 3M policy shows its **left** side in 75 % of the at-risk
volleys (and its rear in 13 %); `b6m` in 20 % — Δ −55 points, within share 1.06 (fine cells, 85 % coverage; coarse 0.86):
a facing choice too, the other way round. The left side turns the AC/10 arm off the fight (the 3M policy fires 0.42 shots
per intact round against `b6m`'s 0.85).

### Decision rule: which branches fired

1. **Preta facing: a facing choice** (within share 0.92 pooled; all four seed pairs ≥ 2/3). After an arm hit: **not
   more** (cell-matched +1.8 / −0.3 points, both < +2).
2. **Hunchback: no protection** (R 1.32 ≥ 0.9; `b6m` lower on 0 / 4 pairs). Facing part: no (Δℓ −1.1).
   **UrbanMech: no protection** (R 1.70; 0 / 4). Facing part: no (Δℓ −55: the 3M policy presents the left side).
3. **Joined: "Preta's is one cell's accident"** (neither new cell protects, both "no protection"). Facing is not general:
   it holds in the Preta only.
4. **Dice**: observed / expected location hits 0.96–1.06 on every arm and seed: losses are dice on the measured exposure.
5. **For the budget decision**: the Preta Desert 6M gain is not evidence that 6M carries a "protect the main gun"
   behaviour to other cells. In both other one-sided-gun cells the 6M policy loses its gun more often, and its W − L is
   level (Hunchback 41.8 → 42.0) or higher (UrbanMech 39.0 → 43.5) — its gains there come from fighting (fewer cap draws),
   not from keeping the gun.

Predictions: Preta "a facing choice" (55 %) right; "more after an arm hit" (45 %) wrong. Hunchback R ≤ 0.8 (35 %)
wrong — R > 1; left share up ≥ 5 points (30 %) wrong. UrbanMech R ≤ 0.8 (40 %) wrong; left share up (40 %) wrong, and
the sign is the other way. Joined "accident or partial" (65 %) right.

## Conclusion

**The Preta Desert 6M policy turns its left side to Princess on purpose** — at the same hex with Princess at the same
bearing it faces differently from the 3M policy (92 % of the 25-point shift is within cell; all four seed pairs), and it
does so whether or not its arm is already hit. **That behaviour does not carry.** In Hunchback Desert (AC/20 in the
right torso) the 6M policies lose the gun 1.32× as often as the 3M ones, mainly through more follow-up hits / criticals on
the RT (k), and show the RT on the front table as often; in UrbanMech Desert (AC/10 in the right arm) 1.70× as often,
because they take more shots per game (S) and show the gun side more (q) — the 3M UrbanMech is the one presenting its left
side (75 % of volleys), a turned-away standoff posture with its gun arm out of the fight, and it fires half as often. So
"protecting the main gun" is not what 6M training teaches in general; where it appears it is one cell's learned answer
(Preta Desert), and where 3M looks protective (UrbanMech) it is disengagement. For the open training-budget decision:
the Preta Desert finding should be read as that cell's gain only.

## Next steps

Proposed as BACKLOG rows (not started):

1. **Why the Preta, and why only on Desert?** — the Preta Desert 6M facing is a choice within cell; whether the same
   checkpoint family shows it on another board (Preta Woodland has 6M checkpoints from the [budget 6M](2026-12-04-budget-6m.md)
   queue) would say whether it is a Preta-layout answer (Snub-Nose arm with a head-mounted second gun) or a Desert-ridge
   answer. `weapon_loss.py run` + `facing.py` on Preta Woodland `sb1202` vs `b6m`, 2 seeds, eval-only, workstation,
   ~15 min. Low priority: it does not change the budget reading.
