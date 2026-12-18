# Preta Desert hiding check: does the Preta still hide with the known-reply block?

> **Bottom line** — *Preta Desert hiding check (D-034)* · kind `diagnostic` · verdict `measured`
> **Q:** Is the Preta Desert mirror a second hiding cell on the current recipe, to break the D-030 tie between nc and grace?
> **A:** No. The kzero Preta never hid: s 4.3 / 3.7 % on today's sim (reach 20.0 / 17.6). A 3M ctl / nc / grace file would most likely fail its own step-1 gate; not prepared. UrbanMech stays the only hiding cell.

Date: 2026-12-18 · Status: concluded 2026-12-18 (workstation, no training)
Git: megamek-gym master `58d1d334` (clean detached worktree, compiled pathfinder `0d549d9e3973a716`, the box's
`d59c89d1` fingerprint); megamek unchanged.

## Question

Direction D-034, from the D-030 [hiding screen](2026-12-17-hiding-screen.md) "3M confirmation: results": both
no-contact forms (`nc` = `no_contact_cost` 0.1, `grace` = + `no_contact_grace` 2) end the UrbanMech Desert stand at
3M at no measured cost, but the Hunchback's 3M control no longer hid (s 7.2), so one cell carries the choice. D-034
proposed the Preta Desert mirror as the second hiding cell (`ctl` / `nc` / `grace` × 2 seeds at 3M, ~36 lane-h),
citing its old s 19.6. **Before spending a box day on it: does the Preta hide on the current recipe at all?**

Why a check first: the s 19.6 is the `sb1202` reading ([desert standoff pred](2026-12-07-desert-standoff-pred.md)),
reach channels only. The recipe carries the known-reply block (`kzero`), and on the old Princess `kzero` cut the
Preta Desert draw share from 16.9 to 8.0 % ([known reply](2026-12-08-known-reply.md)); its s was never read. A
3M file whose control does not hide cannot inform the choice (the Hunchback's lesson).

## Method

Eval-only, greedy, the D-030 reading: `loss_anatomy.py run --arm base --num-games 1000 --seed-base 1` (env seeds
1–1,000, cap 40), then `standoff_score.py score` (s = cap draws with line of sight in ≤ 20 % of the last 10 rounds).
Frozen 3M checkpoints, trained before this sim, read on today's sim and Princess:

- **Preta Desert `kzero-kr1208`** (old Princess, known reply zero fill, constant entropy): the question.
- **Preta Desert `reach-kr1208`** (same deploy, no reply block): does a frozen hider still read as hiding on today's
  sim and Princess (the reading's positive control)?
- **Calibration** (frozen reading against what training on the new recipe later showed): UrbanMech Desert
  `kzero-kb1209` (old Princess) against the D-030 3M `ctl` (`hs3m`, s 18.9); Hunchback Desert `kzero-kr1208` (old
  Princess) and `kzero-kn1216` (D-028, new Princess, constant entropy) against the D-030 3M `ctl` (s 7.2).

Six jobs at a time through `ws.py` (label `d034-check`), one torch thread each; all ten exit 0, about 6 min wall.
Records, logs and the script: `runs/analysis_records/d034-check/` [M].

## Results

Env seeds 1–1,000, % of games (s split into P passive / E evasion; never = games never in sight):

| Cell | Checkpoint | Seed | W | L | D | W − L | **s** (P / E) | never |
|---|---|---|---|---|---|---|---|---|
| Preta Desert | `kzero-kr1208` | 9401 | 71.0 | 19.2 | 9.8 | +51.8 | **4.3** (3.4 / 0.9) | 0.0 |
| | | 9402 | 75.9 | 15.7 | 8.4 | +60.2 | **3.7** (2.2 / 1.5) | 0.0 |
| | `reach-kr1208` | 9401 | 63.2 | 15.1 | 21.7 | +48.1 | **20.0** (12.2 / 7.8) | 0.0 |
| | | 9402 | 67.0 | 12.7 | 20.3 | +54.3 | **17.6** (6.2 / 11.4) | 0.0 |
| UrbanMech Desert | `kzero-kb1209` | 9401 | 40.7 | 10.7 | 48.6 | +30.0 | **31.4** (17.3 / 14.1) | 17.8 |
| | | 9402 | 42.2 | 11.3 | 46.5 | +30.9 | **28.9** (11.1 / 17.8) | 14.4 |
| Hunchback Desert | `kzero-kr1208` | 9401 | 67.1 | 25.0 | 7.9 | +42.1 | **5.3** (0.7 / 4.6) | 0.1 |
| | | 9402 | 67.1 | 26.9 | 6.0 | +40.2 | **3.4** (1.2 / 2.2) | 0.2 |
| | `kzero-kn1216` | 9401 | 66.8 | 22.6 | 10.6 | +44.2 | **7.8** (1.3 / 6.5) | 0.0 |
| | | 9402 | 66.5 | 20.9 | 12.6 | +45.6 | **9.2** (0.9 / 8.3) | 3.1 |

Two-seed means of s against what training on the new recipe gave (D-030 3M `ctl`, `1b7f6a9`, seeds 9405 / 9406):

| Cell | frozen `kzero`, old Princess | frozen `kzero`, new Princess (D-028) | 3M `ctl`, new recipe |
|---|---|---|---|
| UrbanMech | 30.2 | — | 18.9 (22.2 / 15.5) |
| Hunchback | 4.4 | 8.5 | 7.2 (5.9 / 8.4) |
| Preta | **4.0** | — | not run |

- **Today's sim does not undo a frozen stand.** The reach Preta still hides (s 18.8; its cell's `sb1202` run read 19.6
  on the old Princess); the new Princess does not hunt it out. So the low `kzero` reading is the policy's,
  not the sim's.
- **The known-reply block removed the Preta's stand.** On the same deploy and seeds, `kzero` reads s 4.0 against
  reach 18.8, with W − L +56.0 against +51.2. Its few standoffs are mostly passive (P).
- **The frozen reading ranks the cells as training on the new recipe did.** The UrbanMech, frozen at 30, still hides
  at 3M (18.9); the Hunchback, frozen at 4.4, sits below the line at 3M (7.2), 2.8 points above its frozen
  reading (4.1 for D-028's new-Princess training). Adding either shift to the Preta's 4.0 gives 7–8 %, below the
  screen's step-1 line (mean s ≥ 10 % with both seeds ≥ 5 %).

## Conclusion

The Preta Desert is not a second hiding cell on the recipe: with the known-reply block it did not hide even against
the old Princess (s 4.0 % against 18.8 % without the block, on today's sim), and no calibration cell rose by more
than 4.1 points after retraining on the new Princess, against the 6 that would lift it over the gate. A `ctl` / `nc` / `grace`
file at 3M (~39 lane-h, 6.5 h on the box, estimated) would most likely end at its own step 1 ("the control does not
hide; the cell does not inform the choice"), as the Hunchback did. Not prepared.

No other cell can take its place. Every 3M `kzero` run on record (Desert: UrbanMech, Hunchback, Preta, Jenner,
Locust, Trebuchet; Woodland: Hunchback, Preta, Locust; Grass: Hunchback) draws ≤ 13 % of its eval games except the
UrbanMech Desert (28–36 % without a charge). With the known-reply block in the recipe, the UrbanMech Desert is the only measured hiding cell, so the
`nc` / `grace` choice rests on it plus the guard cells already read at 3M. Two things would change that: dropping
known reply from the recipe (T-260, the user's call), which would bring the Preta's stand back (s 18.8 frozen), or
more UrbanMech seeds (below).

## Next steps

- **D-035** (Candidate): a measured tie-break on the one hiding cell: UrbanMech Desert, `ctl` × 2, `nc` × 3,
  `grace` × 3 on fresh seeds (9407–9409), 3M, the D-030 3M configs (`hiding_next_configs.config`): 8 lanes,
  about 3.7 h wall, ~30 lane-h (UrbanMech 1.17–1.20 h per 1M steps at `1b7f6a9`). Predicted to tie again (3M:
  grace − nc +1.13 on the UrbanMech with an SE of 2.9; three more seeds per arm, pooled, bring it to about 1.9), so
  worth running only if the user wants the choice made on W − L; the secondary evidence below does not need it.
- Without more training, the 3M file's secondary evidence (for the user): across the four 3M cells
  `grace` − `nc` Δ(W − L) is +1.13 (UrbanMech), +2.49 (Hunchback), −1.29 (Trebuchet), +3.61 (Locust), mean +1.49;
  `grace` charges the non-hiding cells half (Hunchback) to a tenth (Locust) of `nc`'s rounds; it costs one input plane, and its
  extra UrbanMech S-idle is the disarmed class C, not a stand.
- If the user drops known reply (T-260), the Preta Desert reach cell is the informative second cell (frozen s 18.8
  on today's sim); its configs are
  `hiding_next_configs.config("preta", arm, seed, "reach")` (the Preta's `sb1202` base exists).
