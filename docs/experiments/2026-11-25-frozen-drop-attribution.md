# Frozen-policy drop between the box sim and master: per-commit attribution

> **Bottom line** — *Frozen-policy drop: which commit since the box sim?* · kind `diagnostic` · verdict `measured`
> **Q:** Which sim commits cost frozen checkpoints up to 40 points, by how much, and is any a sim error?
> **A:** No sim error: three Java-pinned fixes carry it, observation order (up to -18), the hit-table fix (Locust -14) and fire control (-10). The frozen pass measures staleness, not regressions.

Date: 2026-11-25 · Status: concluded — no suspicious commit; the drop is the observation order (`f6983d3`), the hit-table / damage-resolution merge (`8525c46`) and fire control (`054ebdd`), all Java-pinned, on policies fitted to the old rules
Git: measured at megamek-gym first-parent commits `56d3c70` (box checkout; sim = `367da2a`) …
`9b3b5e3` (sim of master `9bb8f5a`), clean worktrees; written at `87ff19f`

## Question

Frozen checkpoints lose far more between the box sim (`367da2a`) and master `9bb8f5a` than the
individual rule-change entries predicted (scoreboard-pass entry, "numbers from preparation":
Hunchback Downtown `time_cost 0.2` seed 9401 76.4 → 38.5 wins, Hunchback Downtown reach 35.5 → 22.5,
Trebuchet Woodland 83.6 → 71.5, Locust Grasslands 82.1 → 69.0, Preta cells barely moved). Which
commit(s) take the wins away, by how much each, and is each a rule now matching Java that old
policies are not trained for, or a sim error that favours Princess?

## Hypothesis and prediction (written while the first sweep ran; before any per-commit number was read)

- The sum is the observation-order change (`f6983d3`, −4 to −14 on Woodland mirrors in its own
  entry) plus fire control (`054ebdd`, −8 Trebuchet) plus the damage-resolution branch; the
  Hunchback Downtown time-cost checkpoint's −38 is mostly `f6983d3`: its go-round is a fixed
  sequence of moves fitted to an enemy seen on its pre-move hex in moves-second rounds.
- Classification prediction: correct-rule-stale-policy for every step (each commit carries a Java
  pin), at 60 % confidence.

## Design and decision rule

- Paired greedy evals: `eval.py --deterministic --seed 1 --num-episodes 200 --no-save`, the first
  200 episodes of the recorded seed-1 stream, the checkpoint's own config (old start zones except
  at `44d9392`, which loaded old configs with the new default), at each first-parent commit that
  touches `megamek_gym/` in the range: `56d3c70 054ebdd 2d11cf6 7b2f8c1 63d7ed5 (merge of 8525c46)
  e187786 9681c36 f6983d3 61f3197 (merge of 13f19df) 44d9392 59421cf 6b98963 9b3b5e3`.
- A step is **attributed** when it moves a checkpoint by ≥ 7 win points (two paired SEs at 200
  games, roughly); the largest step is then characterised with per-game diagnostics on both sides
  of it.
- A step is **suspicious** when either (a) the commit's own Java pin does not cover the mechanism
  that moves the games, or (b) a sim-only `outcome_parity.py` run against the stored Java records
  moves *away* from Java on the affected unit, or (c) the per-game reading shows something no
  Java rule would produce (e.g. a unit acting on information it should not have). Otherwise it is
  correct-rule-stale-policy.

## Results

Status line: **concluded — no suspicious commit. The drop is three Java-pinned rule changes that
the frozen policies were fitted around, plus noise-level steps; the cells that fell furthest
(Hunchback Downtown time cost, Locust Grasslands) were simply never sized by the rule entries.**

### Per-commit steps (measured here, 200 paired greedy games, eval seed 1, old start zones)

W % per commit; a blank step is a commit whose 200 games were identical to the previous one,
result and length, game for game. "chg" = episodes whose outcome changed.

| Commit (rule) | `tc02` 9401 (HBK Downtown, time cost 0.2) | HBK Downtown reach | Treb Woodland | Locust Grasslands | Preta Woodland (dhs) |
|---|---|---|---|---|---|
| `56d3c70` box sim | 78.5 / 19.5 / 2.0 | 40.0 / 24.0 / 36.0 | 87.5 / 12.5 / 0 | 81.0 / 18.5 / 0.5 | 80.0 / 19.0 / 1.0 |
| `054ebdd` fire control = Java's | −3.0 | **−10.0** | **−10.5** | +2.0 | −1.5 |
| `2d11cf6` simultaneous fire | −3.0 | +3.5 | −7.0 | −2.5 | −2.0 |
| `7b2f8c1` woods on divided line | | | +1.5 | | |
| `63d7ed5` (merge of `8525c46`) damage resolution | **−10.0** | +2.0 | **+8.0** | **−14.0** | −1.0 |
| `e187786` edge lines | | | | | |
| `9681c36` critical transfer | | | | +5.5 | |
| `f6983d3` observation order | **−18.0** | **−13.0** | **−12.5** | −4.5 | −5.5 |
| `61f3197` (merge of `13f19df`) stand-up heat, no engine heat shut down | −5.5 (54 chg) | | | +1.5 | +0.5 |
| `44d9392` passive starts (loaded **on** for old configs at this commit) | +6.0 | +19.0 (draws 42.5 → 21.5) | | | |
| `59421cf`, `6b98963` review fixes | | | | | |
| `9b3b5e3` old configs keep old zones | −6.5 | −19.0 | | | |
| **`9b3b5e3` = sim of `9bb8f5a`** | **38.5 / 56.0 / 5.5** | **22.5 / 35.0 / 42.5** | **67.0 / 25.5 / 7.5** | **69.0 / 27.5 / 3.5** | **70.5 / 26.5 / 3.0** |
| total | −40.0 | −17.5 | −20.5 | −12.0 | −9.5 |

A paired step on 200 games has SE ≈ 4–5 points once the games diverge (most diverge in the first
rounds), so only steps of 8 or more are attributed. `44d9392` and `9b3b5e3` cancel for old
configs (the first loaded the new zones into configs without the key; the second restored the
old ones), so the zone change is not in the totals.

Second seed stream for the `f6983d3` step (play records, env seeds 1000+, own script): `tc02`
61.0 → 43.3 (400 games, −17.8), Trebuchet 72.0 → 65.3 (300, −6.7), Hunchback Downtown reach
28.3 → 26.7 (300, −1.7). Only the `tc02` step is that large on both streams; the other two are
−7 to −13 and −2 to −13.

### Against the rule entries

- **Trebuchet Woodland adds up.** Fire-plan entry −8 (here −10.5), simultaneous fire master
  −3.3 (here −5.5), damage-resolution branch +5.5 (here +8), observation order −13.5 (here
  −12.5): sum −19.3 against −20.5 here. Nothing is missing; the scoreboard prediction (−8 to −20)
  covered it.
- **Locust: Grasslands moves twice as much as Woodland on the damage-resolution branch** (−14
  here vs −6.5 on Woodland in the simultaneous-fire entry); the other steps match within noise.
- **Hunchback Downtown and the time-cost checkpoint were never sized by any rule entry**, and
  they take the two largest hits: observation order (−18 / −13) and, for `tc02`, damage
  resolution (−10). That is where "far more than predicted" comes from.
- **Preta mirror Woodland lost 9.5 here**, not "barely moved" (the preparation sample read 73.5);
  −5.5 of it is the observation order.
- The preparation table's Trebuchet number (71.5 at `9bb8f5a`) is not reproduced: 67.0 here at
  `9b3b5e3` (same sim, `git diff 9b3b5e3 9bb8f5a -- megamek_gym/ eval.py` empty), identically
  with one torch thread and the default, twice. The other three non-Preta preparation numbers
  reproduce exactly (38.5 / 22.5 / 69.0). Origin unknown (a dirty tree at preparation time is the
  likely one).

### The largest step: `f6983d3` (observation order) on `tc02`

400 paired games either side (`play.py`, env seeds 1000–1399), per round split by whether the RL
unit moved first:

| | `9681c36` | `f6983d3` |
|---|---|---|
| W / L / D | 244 / 135 / 21 | 173 / 207 / 20 |
| rounds per game | 7.25 | 7.84 |
| RL moves first: RL damage / opp damage per round | 10.9 / 9.0 | 11.1 / 10.8 |
| RL moves first: RL shots / LOS share | 1.89 / 0.61 | 1.94 / 0.63 |
| **RL moves second: RL damage / opp damage per round** | **11.3 / 7.1** | **8.7 / 9.6** |
| **RL moves second: RL shots / LOS share** | **2.04 / 0.61** | **1.65 / 0.55** |
| first to deal damage (RL / opp / same round) | 108 / 37 / 255 | 66 / 44 / 290 |
| damage per game dealt / taken | 80.3 / 58.3 | 77.5 / 79.8 |
| RL destroyed / opp destroyed | 113 / 228 | 169 / 155 |

- **The whole loss is in the rounds where the RL unit moves second** — the only rounds whose
  observation the commit changes. In them the policy gets fewer shots (−19 %), less line of
  sight, and deals a quarter less damage while taking a third more; it loses its first-strike
  edge (108 → 66 games). Game length is unchanged (7.3 → 7.8): the go-round survives, the
  firing position at the end of it does not.
- **Divergence signature:** of the 350 of 400 games that differ, 342 first differ in a round in
  which the RL unit moves second (Trebuchet 244 of 249, Hunchback reach 173 of 180); the rest
  first differ in an RL-first round after an earlier, unrecorded state difference. Moves-first
  rounds, Princess's moves and the dice are unchanged until the RL policy makes a different
  choice on the new observation. Nothing on the Princess side or in the rules moved.
- **Classification: correct rule, stale policy.** The observation the commit produces is Java's
  decision-time state, pinned move for move (`tests/test_val_decision_state.py`, dual-bot and real
  Princess, one and two opponents). The policy was trained to choose against the enemy's
  *pre-move* hex in moves-second rounds, i.e. to lead Princess's move; it now applies that lead
  to a hex she has already left. Consistent with this, the Preta vs Hunchback policies, which
  win by range, *gained* +8 on the same commit (observation-order entry §5): the information is
  better, these policies are fitted to the worse one.

### Second: `8525c46` (damage resolution) on the Locust and `tc02`

Side-of-attack counts per declared volley (`play2.py`, `determine_hit_side` wrapped), 300 / 400
paired games, `7b2f8c1` → `63d7ed5`:

| | RL volleys on the rear table | Locust W / L / D | RL destroyed / opp destroyed |
|---|---|---|---|
| Locust Grasslands | 1206 of 2914 (41 %) → 319 of 3355 (10 %) | 242 / 50 / 8 → 218 / 72 / 10 | 4 / 175 → 22 / 148 |
| `tc02` | 557 of 1582 (35 %) → 262 of 1744 (15 %) | 283 / 102 / 15 → 244 / 135 / 21 | 90 / 262 → 113 / 228 |

Damage per round, shots and line of sight are unchanged (Locust 3.7 / 4.2 per round dealt before
and after): the RL side lands the same damage, but on front and side armor instead of the rear.
The old hit table gave a 120° rear arc; Java's `Entity.sideTable` (now the sim's) gives 60°. The
Locust and the time-cost Hunchback had learned to fight from the old rear arc. **Correct rule**,
pinned on Java's dice (122 replayed phases exact; seven boundary duels, 201 hits with Java's
table) — but unlike the observation order, the old cells were partly **inflated by the old
error**: a retrained Locust / `tc02` cell need not come back to its recorded level.

### Others (attributed at 200-game resolution, not characterised)

- `054ebdd` fire control: Trebuchet −10.5, Hunchback Downtown reach −10.0; Java-pinned (2,675 of
  2,676 phases). The fire-plan entry's own reading applies (Princess fires Java's plans).
- `2d11cf6` simultaneous fire: −2 to −7 everywhere (Trebuchet −7), Java's firing-phase end.
- `9681c36` critical transfer: Locust +5.5 (both Locusts' side-torso criticals now go to the
  center torso; its entry sized the rule on scripted games only, not on frozen policies).
- `13f19df` stand-up heat / no engine heat while shut down: `tc02` −5.5 (54 of 200 outcomes
  changed), noise-level; Java-pinned heat rules.

## Conclusion

Prediction: right that `f6983d3` is the largest single step on the time-cost checkpoint (−18 of
−40) and that every step is a correct rule; wrong that it is "mostly" `f6983d3` — damage
resolution (−10) and fire control + simultaneous fire (−6) are half of the rest. **No commit in
the range shows a sim error that favours Princess**: every attributed step either changes only
the RL side's moves-second decisions on a Java-pinned observation, or changes hit locations to
Java's table. For the director: the frozen-policy pass measures staleness, not the sim; the
largest losses are the cells the observation order and the rear-arc fix hit (Hunchback Downtown
incl. all time-cost checkpoints, Locust), and for those the recorded level was partly the old
rear-arc error, so only a retrain says where they stand.

## Records

- Worktrees (clean, detached): `<scratchpad>/attr/wt-<commit>` for the 13 commits above;
  `megamek` symlink beside them; eval outputs `<scratchpad>/attr/out/<tag>.<commit>.s1.n200.txt`;
  per-round records `<scratchpad>/attr/play/*.json`; scripts `run_one.sh`, `steps.py`, `play.py`,
  `play2.py`, `summ.py`, `r1.py` in `<scratchpad>/attr/`. Not checked in (one-off).
- Checkpoints: `cnn-hbk-downtown-tc02__9401__20261125_164949`,
  `cnn-mir-hbk-downtown-reach__9401__20261113_094223`, `cnn-mir-treb-woodland-reach__9401__20261113_030247`,
  `cnn-mir-locust-grass-reach__9401__20261112_052207`, `cnn-mir-preta-woodland-dhs__9401__20261125_104715`.
