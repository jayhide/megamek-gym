# Does 6M teach protecting the main gun? Preta facing, Hunchback and UrbanMech Desert

Date: 2026-12-08 · Status: in progress (design committed before any quoted game)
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

(to be filled)

## Results

(to be filled)

## Conclusion

(to be filled)
