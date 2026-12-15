# Enemy reachable-set channels on Woodland (Preta vs Hunchback + mirror)

> **Bottom line** — *Enemy reachable-set channels on Woodland* · kind `experiment` · verdict `mixed`
> **Q:** How much of the reply-oracle ceiling does a rules-derived feature, where the enemy can be at firing time, recover?
> **A:** Mirror: all of it (81.2 vs off 78.8). Preta vs Hunchback: 23 % (42.7 vs 39.0, oracle 54.8); draws barely move. Free in step cost, but below the default bar on the Preta.

Date: 2026-11-10 · Status: concluded
Git: megamek-gym `4eb1fb6`, megamek `840699c` (no Java changes)

**Note (2026-11-25) — Preta numbers superseded, direction stands:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. Replayed on the corrected sim without retraining, the reach policies win 73.3 % (draws 24 %) against 86.5 for the oracle-reply policies, so reach still falls well short of the ceiling; the 23 % share was not re-measured (no reach-off checkpoint was replayed). Mirror numbers are unaffected. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

The Princess-reply channels put a ceiling on opponent-reply information
([2026-11-09](2026-11-09-reply-woodland.md)): +15.8 greedy points on Preta
vs Hunchback (draws 51 → 37, every seed) and +2.4 on the Woodland mirror.
They are an oracle of one opponent's decision procedure and stay off
(`CLAUDE.md` "Project Goal"). The question now is how much of that ceiling
a **rules-derived** feature recovers — information that exists against any
opponent and in self-play.

The enemy reachable-set channels (`enemy_reach_channels: true`,
`megamek_gym/sim/reach.py`, 5 CNN channels) encode where the enemy *can* be
at the firing phase: the destination set of its legal moves when the RL unit
moves first (its current hex once it has moved), plus per candidate hex the
min range the enemy could force, the max range it could keep, the fraction
of its reachable hexes with LOS, and the min range among the LOS hexes.
For the Preta this is exactly the kiting question — "can the Hunchback
close to AC/20 range (9) of this hex with LOS?" — answered without any
model of how Princess chooses. The channels cost ~0.5–1 ms per observation
(one enemy move enumeration, vectorised lookups) against ~2 ms *per hex*
for the reply oracle.

Expectations, judged on 2,000 seeded greedy episodes per checkpoint:

1. **Preta vs Hunchback:** a real gain over the reply-off baselines (39.0 ± 3.1
   October, 40.2 fresh control) and below the reply-on ceiling (54.8 ± 1.2).
   The interesting number is *where between* — the fraction of the oracle's
   gain that a rules fact recovers. The W/L/D signature should be the same
   as the oracle's (draws converted, losses flat) if the mechanism is the
   same. A null (≤ 42) would say the reply's value is in *which* hex Princess
   picks, not in the set she picks from, and would point to the auxiliary
   prediction head instead.
2. **Mirror:** at most the oracle's +2.4 over 78.8 ± 0.7; probably within
   noise. Included as the regression guard and because it is cheap.

If the Preta gain is ≥ half the oracle's, the channels become the default
(they are general and nearly free); the remaining gap is the target for the
learned opponent-prediction head.

## Setup

- Configs: `configs/reach_preta_on_s{1,2,3}.yaml` (seeds 9501–9503),
  `configs/reach_mirwood_on_s{1,2,3}.yaml` (seeds 9401–9403): the 2026-10-07
  baseline configs plus `enemy_reach_channels: true` (identical to the
  reply-on configs with the flag swapped).
- Queue: `configs/queue_reach_woodland.yaml`, run on the box through the
  inbox (8 lanes). Each run carries two dependent evals
  (`eval.py --deterministic --num-episodes 1000`, seeds 1 and 2).
- Baselines (no new off controls — the recipe is unchanged since 2026-11-09):
  off = `cnn-mir-woodland__940{1,2,3}` / `cnn-preta-hb-woodland__950{1,2,3}`
  (October, seeded re-evals) plus the fresh controls `cnn-mir-woodland-off__9401`
  and `cnn-preta-hb-off__9501`; ceiling = `cnn-mir-woodland-reply__940{1,2,3}`
  / `cnn-preta-hb-reply__950{1,2,3}`. All at update 600 of 616.
- Decision: pooled 2,000 greedy episodes per checkpoint, 3 reach seeds vs the
  off and reply-on seeds per matchup. Report W/L/D and average rounds for
  the Preta, and the gain as a fraction of the oracle's.
- Tests: `tests/test_reach.py` (mask equals the enemy's legal destinations;
  the enemy's live post-movement hex is always inside the set; values match
  a brute-force recomputation; `encode_game` parity; checkpoint load).

## Runs

Launched 2026-11-10 09:31 UTC on the box as inbox file `50-reach-woodland.yaml`
(queue `runs/queue__20261110_0931*`, 8 lanes): all six training runs started
together (`cnn-preta-hb-reach__950{1,2,3}`, `cnn-mir-woodland-reach__940{1,2,3}`),
two lanes free for the chained evals. Expected ~9–10 h for the Preta runs and
~9 h for the mirror runs at ~1.15× the off controls' step cost (8 h 17 / 8 h 35
at 8 lanes on 2026-11-09).

Progress log (box clock, UTC):

- 11:11 — all 6 lanes running at ~31%, no flags (RAM 19/125 GB, load 40/32). ETAs ~14:40–14:50
  UTC for all six, i.e. ~5 h 20 total — faster than the 8 h 17 / 8 h 35 off controls of 2026-11-09
  because only 6 lanes share the box instead of 8.
- 13:11 — no change, no flags (RAM 20/125 GB, load 39/32). Preta reach runs at update ~433/616
  (70%), 159–160 SPS, rolling sampled win 32 / 32 / 36% (seeds 9501 / 9502 / 9503); the 2026-11-09
  off control finished at 24% cumulative and the reply arms at 42–44% rolling. Mirror runs at 68%.
  ETAs ~14:45–14:55.
- 14:42–14:44 — `cnn-preta-hb-reach__950{1,2,3}` all SUCCESS, 5 h 10–12 each (159–160 SPS, 6 lanes).
  Cumulative training win 27.0 / 26.4 / 26.8% over ~90k games each (W/L/D ≈ 27 / 20 / 53) vs 24.3%
  (24 / 21 / 54) for the off control and 37.4–37.5% (37 / 18 / 44) for the reply arms; rolling win over
  the last window 40 / 42 / 36%. At training time the reach channels convert ~2.5 points of draws vs
  the oracle's ~12. Evals seeds 1 and 2 started into the freed lanes.
- 14:56–14:59 — `cnn-mir-woodland-reach__940{1,2,3}` all SUCCESS, 5 h 25–27 each (152–153 SPS).
  Cumulative training win 68.8 / 68.9 / 69.0% (~347k games each) vs 65.3% for the off control and
  68.3–69.1% for the reply arms — at training time the mirror reach runs match the oracle's curve.
  Reach cost: 1.0× the off control's step rate at equal lane load (the 5 h vs 8 h wall difference
  is 6 lanes vs 8). 15:11 tick: 8 eval lanes busy (6 Preta, 2 mirror seed 1), 4 mirror evals waiting;
  no flags (RAM 3/125 GB, load 116/32).
- 15:18–15:56 — all six mirror evals SUCCESS (18–19 min each); 15:53–15:57 — all six Preta evals
  SUCCESS (1 h 00–13 each). Inbox file moved to `done/` at ~15:58; box idle. 17:11 tick: no flags.
  Per-eval greedy W / L / D (1,000 episodes, `latest.pt` = update 600) and avg rounds:
  mirror 9401 s1 78.6 / 20.5 / 0.9 (8.0), s2 81.0 / 18.6 / 0.4 (8.0); 9402 s1 80.0 / 19.3 / 0.7 (7.8),
  s2 80.8 / 18.7 / 0.5 (7.9); 9403 s1 83.5 / 15.6 / 0.9 (8.0), s2 83.4 / 16.3 / 0.3 (8.0).
  Preta 9501 s1 42.2 / 8.0 / 49.8 (33.8), s2 44.5 / 7.9 / 47.6 (33.5); 9502 s1 40.7 / 10.0 / 49.3 (33.3),
  s2 42.0 / 10.7 / 47.3 (33.6); 9503 s1 43.9 / 9.3 / 46.8 (33.7), s2 42.8 / 7.0 / 50.2 (34.2).
  Total queue wall 6 h 27 (09:31 → 15:58).

## Results

Greedy win rate (`eval.py --deterministic`, seeds 1 and 2, 1,000 episodes
each, pooled per checkpoint; every checkpoint at update 600 of 616), three
reach-on seeds per matchup against the off baselines and the reply-on
ceiling of [2026-11-09](2026-11-09-reply-woodland.md):

| matchup | arm | seed 1 | seed 2 | seed 3 | mean ± sd | pooled W / L / D | rounds | Δ vs Oct off | share of oracle gain |
|---|---|---|---|---|---|---|---|---|---|
| mirror | off (Oct, `cnn-mir-woodland`) | 78.2 | 78.5 | 79.6 | 78.8 ± 0.7 | 78.8 / 20.5 / 0.8 | 8.2 | | |
| mirror | off (fresh control, 9401) | 76.8 | | | | 76.8 / 22.5 / 0.8 | 8.1 | −2.0 | |
| mirror | reply on (oracle ceiling) | 80.4 | 80.6 | 82.8 | 81.2 ± 1.3 | 81.2 / 17.9 / 0.9 | 8.0 | +2.4 | 100% |
| mirror | **reach on** | 79.8 | 80.4 | 83.5 | 81.2 ± 1.9 | 81.2 / 18.2 / 0.6 | 7.9 | **+2.4** (SE 1.1) | **100%** |
| Preta vs Hunchback | off (Oct, `cnn-preta-hb-woodland`) | 41.8 | 39.4 | 35.7 | 39.0 ± 3.1 | 39.0 / 9.8 / 51.2 | 34.1 | | |
| Preta vs Hunchback | off (fresh control, 9501) | 40.2 | | | | 40.2 / 9.6 / 50.2 | 34.0 | +1.2 | |
| Preta vs Hunchback | reply on (oracle ceiling) | 55.7 | 55.2 | 53.5 | 54.8 ± 1.2 | 54.8 / 8.2 / 37.0 | 32.5 | +15.8 | 100% |
| Preta vs Hunchback | **reach on** | 43.4 | 41.4 | 43.4 | 42.7 ± 1.2 | 42.7 / 8.8 / 48.5 | 33.7 | **+3.7** (SE 1.9) | **23%** |

Training-time summary (cumulative sampled win over the run; wall time at
6 training lanes × 2 threads on the box; the 2026-11-09 figures were at 8 lanes):

| run | SPS | wall | training win % | W / L / D |
|---|---|---|---|---|
| mirror off control (2026-11-09) | 96 | 8 h 35 | 65.3 | 65 / 34 / 1 |
| mirror reply (3 seeds, 2026-11-09) | 44 | 18 h 47 | 68.3–69.1 | 69 / 31 / 1 |
| mirror reach (3 seeds) | 152–153 | 5 h 25–27 | 68.8–69.0 | 69 / 30 / 1 |
| Preta off control (2026-11-09) | 100 | 8 h 17 | 24.3 | 24 / 21 / 54 |
| Preta reply (3 seeds, 2026-11-09) | 64 | 12 h 53 | 37.4–37.5 | 37 / 18 / 44 |
| Preta reach (3 seeds) | 159–160 | 5 h 10–12 | 26.4–27.0 | 27 / 20 / 53 |

**Mirror.** The reach channels recover the oracle's whole gain: 81.2 ± 1.9
vs the reply-on 81.2 ± 1.3, +2.4 over the seeded October baseline (~2 SE),
every reach seed (min 79.8) above every off seed (max 79.6) by the same
hair the reply arms managed. Same signature too — the gain is from the
loss column (20.5 → 18.2 vs the oracle's 17.9), draws and game length
unchanged — and the training curves of the two arms are indistinguishable
(68.8–69.0 vs 68.3–69.1 cumulative). On a symmetric, short, positioning-
dominated matchup, *where the enemy can be* carries everything *where she
will be* carried.

**Preta vs Hunchback.** A small gain, 42.7 ± 1.2 vs 39.0 ± 3.1 (+3.7, ~2 SE;
+2.5 vs the fresh control), 23% of the oracle's +15.8. Not every reach seed
beats every off seed (41.4 vs 41.8), though the seed spread collapses as it
did with the reply (sd 3.1 → 1.2). The W/L/D signature is *not* the
oracle's: draws barely move (51.2 → 48.5 vs the oracle's 37.0), losses drop
a point (9.8 → 8.8), games are as long (33.7 rounds vs 34.1; the oracle
shortened them to 32.5). Training-time: the reach arms convert ~2.5 points
of draws vs the oracle's ~12. The reach runs play the same 34-round dance
slightly better; they do not close.

**Cost.** 159–160 SPS vs ~160 for an off run at the same lane load (the
5 h vs 8 h wall difference is 6 lanes vs 8): the channels are free, against
1.55–2.2× for the reply oracle.

## Conclusion

Expectation 1 is answered on the low side of the range: the rules-derived
reachable set recovers **23%** of the reply oracle's Preta gain, below the
pre-registered "≥ half → default" bar and only just above the "≤ 42 → null"
bar. Expectation 2 is exceeded: on the mirror it recovers **all** of it.

The asymmetry is the finding. On the mirror, both units have the same
movement (5/8) and weapons; the decisive question each round is whether a
hex can be punished at all, and the reachable set answers it. On Preta vs
Hunchback the ~12 points of draws the oracle converted come from knowing
*which* hex the Hunchback picks: the Preta needs to stand where the
Hunchback's actual reply leaves it at 10–13 hexes (inside the Snub PPC,
outside the AC/20), and "the Hunchback could end anywhere in these 29 hexes"
does not say whether the specific reply does. The reply's value on this
matchup is in the opponent's **choice**, not in its **options** — and a
choice is exactly what a general policy must *learn* rather than be told.
That makes the auxiliary enemy-position prediction head (BACKLOG) the
right next experiment: a supervised target from what actually happened,
opponent-agnostic, with the 54.8 ceiling and this 42.7 floor bracketing
what it can earn.

Default: the pre-registered rule says no, and the user confirmed it
(2026-11-10): `enemy_reach_channels` stays **opt-in**. The case for flipping
(free, general, the full mirror gain, +3.7 on the Preta) was considered and
set aside — a borderline result (two SE, fails the every-seed test) should
not become a default by reinterpreting the criterion written before launch.
Future experiments that want the channels turn them on explicitly and carry
their own off controls.

## Next steps

1. **Auxiliary enemy-position prediction head** (BACKLOG): predict the
   enemy's firing-phase hex from the general observation (with the reach
   channels as input, so the head predicts a choice *within* the legal
   set), supervised on what happened; design the target and loss weight in
   a walkthrough. Judged on Preta vs Hunchback against 42.7 (reach) and
   54.8 (oracle).
2. **Privileged critic** (BACKLOG): reply channels for the value head only,
   on top of reach-on; a clean test of variance reduction vs actor
   information.
3. Reach + reply combined on the Preta (cheap) would confirm the channels are
   complementary rather than overlapping — low priority, the oracle is a
   ceiling only.
