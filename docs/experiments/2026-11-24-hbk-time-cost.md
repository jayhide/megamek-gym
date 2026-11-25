# Hunchback Downtown with a time cost: does the policy learn to go round?

Date: 2026-11-24 · Status: running on the box since 2026-11-25 10:47 UTC (in-progress)
Git: megamek-gym — this entry's commit (configs, queue file); megamek unchanged

BACKLOG row "Hunchback Downtown with a time cost", follow-up 1 of
[the engage-value entry](2026-11-24-engage-value.md). Prepared for the box; dispatch waits for the
UrbanMech retrain to close out and is the director's call.

## Hypothesis

The `cover_requires_los` Hunchback Downtown specialist draws 37 % of its games because, once
Princess has parked out of sight, waiting is the better-paid policy under the training reward.
The engage-value entry showed that the walk it declines is worth +17 wins on the cell (a scripted
override: 60.6 % against 43.4 % on the same 1,000 games) and that at `gamma 0.9` only a per-round
cost can change the sign. **If the standoff is a reward optimum, a `time_cost` large enough to
make going the better-paid choice at the standoff state makes PPO learn the go-round; if it is an
exploration / credit-assignment failure (five-odd steps toward an unseen enemy with nothing
rewarding on the way), no time cost will.**

### Where each value sits (computed from the engage-value games, no new assumption)

The value of *going* (the `hybrid` arm) minus *waiting* (the specialist), discounted from the
first standoff decision, the same game up to that point (paired, `gamma 0.9`, ± 1 SE):

| `time_cost` | Six cul-de-sac starts (1,039 standoff games) | All 19 starts (453 standoff games) | From round 1: best-paid of the measured policies |
|---|---|---|---|
| 0 (trained) | −0.35 ± 0.04 | −0.51 ± 0.09 | specialist (waits) |
| 0.1 | −0.12 | −0.28 | specialist |
| 0.15 | 0.00 | −0.17 | specialist |
| **0.2** | **+0.12 ± 0.04** | **−0.05 ± 0.09** | specialist ≈ override |
| 0.25 | +0.24 | +0.06 | override |
| **0.3** | **+0.36 ± 0.04** | **+0.18 ± 0.09** | override (by 0.06) |
| 0.4 | +0.60 | +0.40 | walk-forward script |
| **0.5** | **+0.84 ± 0.04** | **+0.63 ± 0.10** | walk-forward script (by 0.4–0.6) |

- Going pays from the standoff state above **0.15** (cul-de-sac) / **0.22** (every standoff).
- Above **≈ 0.31–0.33** the shortest game is the best-paid one from round 1: the walk-forward
  script (50.1 % wins, 6-round games) out-earns both the specialist and the override, because a
  round costs more than fighting well is worth. That is the reckless regime.
- So the window in which the *intended* behaviour is the best-paid one is narrow (≈ 0.22–0.32).
  0.2 is at break-even, 0.3 is inside it, 0.5 is beyond it with a standoff incentive four times
  0.3's.

### Arms

`configs/downtown_fix/hbk_downtown_coverlos.yaml` (Hunchback HBK-4G mirror, City (Downtown),
3M steps, `gamma 0.9`, `draw_penalty 0.5`) plus one field:

| Arm | `time_cost` | Seeds | Why |
|---|---|---|---|
| `tc02` | 0.2 | 9401, 9402 | Break-even; the value already run on the Preta. Dose point below the window |
| `tc03` | 0.3 | 9401, 9402 | **The decisive arm**: going clearly pays, rushing does not yet |
| `tc05` | 0.5 | 9401, 9402 | Makes a null interpretable: the standoff incentive is unambiguous, so "still waits" cannot be blamed on a small margin. Expected cost: reckless closing |
| `tc00` | 0 | 9402 | Control. The Downtown cell varies by seed and the box's sim is newer than the seed-9401 control's (ammo, heat-sink and Princess ammo fixes); seed 9401 at 0 is `cnn-mir-hbk-downtown-coverlos__9401__20261116_233823` (40.8 % wins, 36.3 % draws) |

Seven runs, 4 lanes, two waves of ~2.5 h; evals chained (2 × 1000 deterministic per checkpoint).
One seed of every value runs in the first wave, so the first wave alone is a (one-seed) answer.

### Predicted

| Arm | Wins % | Draws % | Rounds | Note |
|---|---|---|---|---|
| `tc00` s9402 | 38–46 | 30–42 | ~21 | the standoff reproduces on a second seed |
| `tc02` | 42–50 | 20–32 | | part of the standoff goes; the seeds may disagree |
| `tc03` | **52–58** | **≤ 10** | 12–14 | learns the walk; fights it about as the override does |
| `tc05` | 48–54 | ≤ 5 | < 10 | no draws, losses up: wins below `tc03` |

Confidence that `tc03` clears the bar on both seeds: about 60 %. The Preta's `time_cost 0.2`
arm changed nothing, but that draw was a fight that stalled; this one is a walk not taken, and
the walk is short (five decisions). The live alternative is the exploration story, in which all
three values leave the draws where they are.

### Decision rule

Primary metric: the scoreboard eval (2 × 1000 greedy episodes per checkpoint), per `time_cost`
value over its two seeds. Control band: seed 9401 at 40.8 % wins / 36.3 % draws and `tc00` s9402.

| Per value | Verdict |
|---|---|
| draws ≤ 10 % **and** wins ≥ 50 % on both seeds | **learned the go-round** |
| draws ≥ 25 % on both seeds (or within 8 points of the `tc00` s9402 control, whichever is lower) | **null**: still waits |
| draws ≤ 10 % on both seeds, wins < 50 % | **goes, and loses by it** (reckless or outfought) |
| the seeds disagree, or anything between | partial; reported per seed, no verdict for the value |

Experiment-level reading:

| Outcome | Verdict | What it changes |
|---|---|---|
| `tc03` learned the go-round | **confirmed** | `time_cost 0.3` is proposed for the slow units' Downtown cells (UrbanMech after its sizing); whether it is safe as a default is a separate open-board check, not claimed here |
| `tc03` null or partial, `tc05` learned or goes-and-loses | **partial**: the lever works only where it also buys recklessness | No recipe value. Next: a state-dependent cost (charged only without line of sight), which has the standoff incentive without taxing the fight |
| null at all three values | **rejected**: pricing the draw does not teach the walk | The standoff is an exploration / credit-assignment failure. Next: warm start from the specialist, or the override as behaviour policy on standoff decisions (engage-value follow-up 3) |
| `tc00` s9402 itself draws ≤ 15 % | the standoff is a seed, not the recipe | Everything above is re-read against that seed; replicate the control before any reward change |

**Against the scripted floors.** The floors were measured with `tools/analysis/engage_value.py`
on env seeds 1000+, where the old specialist scores 2.6 points above its scoreboard cell, so the
comparison is made with the tool on the same seeds, and the floors are re-measured on the box's
commit at close-out (the sim has changed under the old numbers by a few games in 1,200):

| Measurement on each new checkpoint (`policy` arm) | Floor / reference (old specialist) | Reading |
|---|---|---|
| Whole cell, 1,000 games, wins % | override `hybrid` **60.6**; specialist 43.4; `walk` 50.1 | ≥ 60.6 − 3 = 57.6: matches the override (the learned walk is at least the script's). ≥ 65: beats it (it also fights the fight better). 50–57.6: between the walker and the override. < 50: below a script with no fighting skill |
| Six cul-de-sac starts, 1,200 games, wins % and decided-game win % | `walk:2` **55.4** / 56.5; `hybrid` 54.1 / 55.6; specialist 11.5 | wins ≥ 51: at the floor. Decided-game share ≥ 62: a policy trained to engage fights there better than a script (the specialist's own share elsewhere is 69) |
| Its own `hybrid` − `policy`, whole cell, paired | +17.2 ± 1.4 for the old specialist | ≤ +3: nothing left for the override to add, the policy has internalised it |
| Other 13 starts, wins % | specialist 60.1 | lower by > 5: the time cost bought the go-round with worse play elsewhere |

### Reading a null (pre-registered): does the policy ever take the first step south?

For every checkpoint whose value is not "learned the go-round", from the `policy` arm of the
six-start run (`engage_value.py` prints these per arm; old-specialist reference in brackets):

| Quantity | Reference | Reading |
|---|---|---|
| Games that reach a standoff (no line of sight, Princess parked 3 decisions) | 1,039 of 1,200 | far fewer: the policy now avoids the standoff earlier (e.g. heads south from round 1) — look at where it goes |
| Street distance to Princess at the first standoff → nearest it ever stands | 22.8 → 18.8 | **nearest still ≥ 15**: it never tries. Exploration failure → warm start / behaviour-policy follow-up. **Nearest 4–14**: it starts the walk and stops short of line of sight → the fight itself is priced as worse than the remaining wait (the shaping asymmetry, Princess's kicks) → state-dependent cost or the fight's shaping, not exploration. **Nearest ≤ 3 but the games still draw**: it arrives and the fight stalls → firing control / melee after all |
| Share of standoff decisions that step nearer by street distance | 47 % | Not read alone: the old specialist "closes" on 47 % of standoff decisions and still nets 4 hexes, because it paces. Used only with the line above |
| Standoff games reaching street distance ≤ 6 | 34 of 1,039 (3 %) | the share that actually goes in; ≥ 50 % with draws still high would contradict the eval and is checked first |

The training curves are the second half of the reading: the rolling draw rate against update
(TensorBoard / `tb_summary.py`) — a null whose draw rate dipped mid-run and came back is "found it and unlearned
it", which is a reward verdict, not an exploration one.

## Amendment 2026-11-25 (before launch; arms and decision rule otherwise unchanged)

Added by the session that dispatches this queue, on the director's instruction.

- **One run added: `tc00`, seed 9401, on the current sim**
  (`configs/hbk_time_cost/hbk_downtown_tc00_s9401.yaml`, entry `tc-hbk-tc00-s9401`). The seed-9401
  control named above, `cnn-mir-hbk-downtown-coverlos__9401__20261116_233823`, was trained before
  the sim's ammo, to-hit, ejection, get-up and fall fixes and is no longer a like-for-like control
  for runs trained after them. Eight runs instead of seven. Wherever the tables above say "seed
  9401 at 40.8 % wins / 36.3 % draws", read the new run; the rule's reference to "the `tc00` s9402
  control" is unchanged and the s9401 control is reported beside it. No arm, threshold or reading
  is changed.
- **The standoff is still there on the candidate sim.** The old specialist replayed on `c8b120e`
  (500 seeded greedy games, `tools/analysis/heat_capacity_effect.py`, arm `fixed`): 39.0 % wins /
  21.0 % losses / 40.0 % draws, 21.9 rounds — the cell this experiment is about has not been
  moved by the rule fixes. The break-even window above (0.22–0.32) was computed from games on the
  older sim and is not recomputed; the scripted floors are re-measured at close-out on the
  deployed commit, as already stated.
- **Queue.** Dispatched inside `configs/queue_box_20261125.yaml` with the Preta retrain
  ([entry](2026-11-24-preta-double-heat-sinks.md)): 8 lanes, the eight Preta runs first (5–12 h),
  the eight Hunchback runs as lanes free from ~5 h, one seed of every `time_cost` value (0.3, 0.5,
  0.2, 0) before the second seed. "Two waves on 4 lanes" above no longer describes the schedule.
  `configs/queue_hbk_time_cost.yaml` is kept and is not the file to copy.
- **Caveats that travel with these numbers** (open rule gaps): the sim has no forced withdrawal;
  it ends a game when a unit is prone with a destroyed leg and Java does not (17 + 24 of 200
  Hunchback mirror games on a frozen Woodland policy); piloting-roll target numbers for damaged
  units are not cross-validated; no pilot damage. They bear on what the fight is worth once the
  walk is taken (and so on where the break-even sits), not on whether the walk is learned.

## Setup

- Configs: `configs/hbk_time_cost/hbk_downtown_tc{02,03,05}_s{9401,9402}.yaml`,
  `hbk_downtown_tc00_s9402.yaml`; each is `configs/downtown_fix/hbk_downtown_coverlos.yaml` with
  `time_cost`, `seed` and `exp_name` (`cnn-hbk-downtown-tc<NN>`) changed.
- Queue: `configs/queue_hbk_time_cost.yaml` — 7 training entries with chained evals (21 entries),
  entry names `tc-hbk-*`. Nothing in it is shared with another experiment; its `runs:` entries
  can be appended to another queue file as they are. Dry run read through 2026-11-24
  (`train_queue.py configs/queue_hbk_time_cost.yaml --parallel 4 --dry-run`).
- Baseline: `cnn-mir-hbk-downtown-coverlos__9401__20261116_233823` and `tc00` s9402.
- Close-out commands (workstation, after the sync; ~3 min per checkpoint on 4 workers):

```bash
for CK in runs/cnn-hbk-downtown-tc*__940*/checkpoints/latest.pt \
          runs/cnn-mir-hbk-downtown-coverlos__9401__20261116_233823/checkpoints/latest.pt; do
  R=$(basename $(dirname $(dirname $CK)))
  poetry run python tools/analysis/engage_value.py --checkpoint $CK --opp-starts culdesac \
      --games-per-start 200 --arms policy hybrid walk:2 --workers 4 --out runs/engage_value/$R.six.json
  poetry run python tools/analysis/engage_value.py --checkpoint $CK --opp-starts all \
      --games-per-start 1000 --arms policy hybrid walk --workers 4 --out runs/engage_value/$R.all.json
done
```

  The returns the tool prints for a time-cost checkpoint are under that checkpoint's own reward
  (its `time_cost` included); win rates are comparable across arms, returns are not.

- Reference numbers above: `runs/engage_value/hbk_culdesac_standoff.json` and
  `hbk_all_standoff.json` (2026-11-24, the old specialist). They were measured with another
  session's uncommitted `sim/princess.py` edit in the tree (Princess ignores a dry weapon); it
  moved 15 of 1,200 specialist games (138 / 40 / 1022 → 140 / 39 / 1021), which is why the
  floors are re-measured at close-out rather than carried over.

### A note on the damage fields (settled while preparing this)

`mirror_draw_diagnosis.analyze_game`'s `rl_dmg` / `opp_dmg` are firing-phase weapon damage only;
kicks and punches were not in them. In the engage-value games the engaging arms showed 87 dealt
against 63 taken with a 55 % win rate; with everything counted (new fields `*_phys_dmg`,
`*_hp_lost`) the `hybrid` arm on the six starts is 92.0 armor + internal taken off Princess
against 78.2 lost (63.2 weapon fire, 9.7 kicks, the remaining 5 falls and other causes): a 54 : 46
damage share next to a 55.6 % decided-game win share. Only Princess kicks (`rl_phys_dmg` is 0
in every game). Draw classification and `first_dmg` now count physical damage as contact.

## Runs

Launched 2026-11-25 10:47 UTC on the box: queue dir `runs/queue__20261125_104712` (inbox file `99d-preta-hbk-timecost.yaml`, `configs/queue_box_20261125.yaml`), 8 lanes. Deployed commit megamek-gym `56d3c70`; its sim is `367da2a` (`git diff 367da2a..56d3c70 -- megamek_gym/` is empty), i.e. `c8b120e` plus the five third-review fixes ([get-up roll entry](2026-11-25-get-up-roll.md), section F). Eight runs (the seven above plus the seed-9401 control of the amendment); they start as the Preta runs free lanes, from about 5 h in.

## Results

## Conclusion

## Next steps
