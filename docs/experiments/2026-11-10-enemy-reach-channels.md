# Enemy reachable-set channels on Woodland (Preta vs Hunchback + mirror)

Date: 2026-11-10 · Status: in-progress
Git: megamek-gym `4eb1fb6`, megamek `840699c` (no Java changes)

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

## Results

## Conclusion

## Next steps
