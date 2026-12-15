# Why a stationary Jenner takes less fire: sim artifact or real?

> **Bottom line** — *Why does a stationary Jenner take less fire?* · kind `diagnostic` · verdict `measured`
> **Q:** Does a parked Jenner really take less Princess fire than a moving one, in the sim and in Java?
> **A:** It does not: per round a parked Jenner takes as much fire. The parking-script cells are a sim artifact both ways: sim minus Java +15.4 (BattleForce 2) and -21.8 (Woodland) win points.

Date: 2026-11-28 · Status: **concluded 2026-11-28 — sim artifact, both ways.** A Jenner that parks on one hex is answered differently by the sim's Princess and Java's: under the same parking script the sim reads +15.4 win points easier than Java on BattleForce 2 (76.4 vs 61.0, z +4.5) and 21.8 harder on Woodland (53.7 vs 75.5, z −5.7); the sim's Princess ends 0.5–1.1 hexes nearer the parked unit. The premise ("a stationary Jenner takes less fire") does not hold per round: it is a mix of game phases
Git: entry written at megamek-gym `2b1846e`; sim games from a clean worktree at `66b3f73` (sim
`632bfc5`, the retrain's sim) and, for the master check, a clean worktree at master. No training.

BACKLOG row: "Why a stationary Jenner takes less fire (viewer)". Source: [retrain spread
replays](2026-11-28-retrain-spread-replays.md), whose post-hoc reading found that the retrained
Jenner mirror policies (`cnn-mir-jenner-{bf2,woodland,downtown}-sb1125__9401`) end 52–71 % of
rounds on the hex they started on, win 74–90 % in 7–9-round games, and take 3.2–3.9 damage per
Princess firing round against 5.0–5.5 for the frozen older policies that keep moving.

## Question

Why does a mostly stationary Jenner take less fire from the sim's Princess, although standing
still gives Princess's shots a target movement modifier of 0 — and is that something Java's
Princess would also allow, or a sim-specific behaviour of Princess (or of a rule) that the policy
learned to exploit? BattleForce 2 and Woodland only (Downtown carries the unported skid rule).

## Design

**Stage A (sim `632bfc5`, replays, no rule fires yet).** Per-round records of greedy games, env
seeds 1000–1499 (the replay entry's seeds), 500 games each: retrained R and frozen F
(`cnn-mir-jenner-{bf2,woodland}-reach__9401`) on BattleForce 2 and Woodland. Per Princess firing
phase: shots, hits, damage, every shot's to-hit number, and the number's parts recomputed from the
post-movement state (Princess's attacker movement mode, the Jenner's target movement modifier,
terrain and partial cover on the line, range, prone, the Princess's live weapons). Split rounds by
the Jenner standing / moving, and Princess moving first / second.

**Decomposition rule (A).** For each board, Δ = R − F Princess damage per firing phase is split
into shots per phase × hit share × damage per hit; the to-hit number difference R − F is split
into attacker movement, target movement, terrain + cover, range, prone, rest. A part that carries
≥ 60 % of the to-hit difference (or the shot count, if that is where Δ sits) is *the mechanism*.

**What the mechanism means (B):**

1. *The Jenner's own choice* (terrain / cover it stands in, range it keeps, prone) or *game state*
   (Princess already damaged / prone when she fires, from the Jenner's better shooting) → nothing
   Princess-specific to check; the rules involved are cross-validated → **the cells are real**
   (within the rules' validation), no row.
2. *Princess's own choice* (her movement mode against a stationary target — running / jumping
   costs her +2 / +3 — or the range she ends at) → the question is whether Java's Princess makes
   the same choice in the same states:
   - B-master (sim-only, cheap): replay R on master (herding anchor merged). Stationary share,
     win share and Princess damage per firing phase within ±5 points / ±0.5 of `632bfc5` →
     herding does not touch it; a move of ≥ 10 win points → herding (the pending port the
     post-herding pass carries) is the mechanism's carrier and that pass is the reading.
   - B-java (only if B-master leaves it standing): the decision of Princess on the states R
     produces is already validated decision by decision against Java (`test_princess_candidates.py`,
     `test_princess_tie_break.py`, `test_princess_herding.py` on Woodland / BattleForce 2). If her
     choice in these rounds is the ranked pick of the validated ranker with no unported term in
     play (MoveToContact, unmoved-enemy estimate), the behaviour is Java's → real. If an unported
     term decides it, name the term and size the gap in games as a proposed row; the single
     measurement that would settle it (a Java stand-and-shoot scripted cell) is proposed, not run,
     unless it is a scratch call of the existing outcome-parity tool.

Stop at the first reading that answers "sim artifact or not".

### Added before the Java games (2026-11-28, after stage A and a sim-only script check)

Stage A found that each retrained policy parks on **one hex** in almost every game: BattleForce 2
(3,13), a depth-1 water hex (487 of 500 games), Woodland (6,5), a level-2 hex (488 of 500). A
scripted policy that only does that — walk to H as directly as the legal moves allow, then stand
facing the enemy (`fortress_parity.py`, scratch: `outcome_parity.py` with `policy_move` replaced;
fixed starts (8,1) / (8,16), Princess arm) — wins **76.4 ± 1.3 %** (BF2) and **53.7 ± 1.6 %**
(Woodland) of 1,000 master-sim games, against 21.1 % for the standoff script on Woodland. So the
style is a property of the hex and of Princess's answer to it, and it can be put to Java directly.

**B-java (replaces the B-java branch above):** the same script on Java (main `../megamek`
`ce1c938d5f`, read-only, 4 lanes, ports 16000+), 200 games per board, against the master sim's
1,000. Gap = sim − Java RL win share, z with both binomial SEs:
- |gap| ≤ 8 points and |z| < 3 → Java's Princess allows the fortress as the sim's does → **the
  cells are real** (to the parity of this instrument: the standoff script's Jenner Woodland cell is
  within 1 point).
- gap > 8 and z ≥ 3 (sim easier) → **sim artifact**; the gap in win points is its size, and the
  per-round panel (RL hit points lost per round at H, Princess's displacement and range while the
  Jenner holds H) names which side of Princess's play differs. A new proposed BACKLOG row.
- gap < −8 and z ≤ −3 (Java easier): reported as a gap the other way, same row.
- otherwise inconclusive at 200; top up to 400 once.

## Runs

All 2026-11-28, workstation, ≤ 4 processes. Scratch scripts (not kept in the repo):
`round_profile.py` / `round_profile2.py` (per-round record of greedy games, the second with every
Princess shot and her decision keys), `analyze.py` / `hits.py`, `fortress_parity.py` (the parking
script inside `outcome_parity.py`), `fp_summary.py`.

- Stage A: 4 checkpoints × 500 greedy games, env seeds 1000–1499, worktree `66b3f73` (sim `632bfc5`;
  import path asserted inside the script). Shot-level re-run: R / F BattleForce 2, 200 games each.
- B-master: R BattleForce 2 and R Woodland, 500 games each, same seeds, clean worktree at master
  `e79768e` (sim = master's: herding anchor merged; Python pathfinder).
- Parking script: sim 1,000 games per board on master `e79768e` and on `66b3f73`; Java 200 games per
  board (megamek main `ce1c938d5f`, read-only, 2 lanes per board, ports 16000 / 16400, 0 errors,
  0 retries, ~15 min). Records in the experimenter's scratchpad.

## Results

### A. Where the "less fire" comes from (sim `632bfc5`, 500 games each)

Princess's damage per firing phase, by whether the Jenner ended the round on its start hex
(R = retrained `sb1125`, F = frozen `reach`; "stationary" F rounds are mostly the frozen Jenner lying
prone after a fall, prone share 0.81 / 0.77):

| | all phases | Jenner stationary | Jenner moved |
|---|---|---|---|
| R BattleForce 2 | 3.28 | 3.83 (TN 8.02) | 2.14 (TN 10.37) |
| F BattleForce 2 | 4.41 | 12.0 (prone) | 3.62 (TN 9.48) |
| R Woodland | 3.70 | 5.31 (TN 8.14) | 1.97 (TN 10.55) |
| F Woodland | 4.27 | 11.3 (prone) | 3.53 (TN 9.53) |

**A parked Jenner does not take less fire per round than a moving one** (BattleForce 2 3.83 vs 3.62,
Woodland 5.31 vs 3.53). The lower per-game mean of R is its mix: R's approach rounds at range
(2.1 / 2.0), no fall-and-lie rounds (F: 1.6 prone rounds a game), and short games.

Decomposition rule (all phases, R − F): BattleForce 2 Δ −1.13 = shots per phase −7 % (2.57 / 2.77),
hit share 0 (0.322 / 0.322), **damage per hit −19 % (3.98 / 4.94): 73 % of Δ**; Woodland Δ −0.57 =
**hit share 0.266 / 0.305: 96 % of Δ**, its to-hit number +0.18 = **terrain + cover +1.25**, target
movement −0.94, attacker movement +0.06, range and prone −0.19.

Both name a hex, and each policy parks on **one hex in almost every game**:

- BattleForce 2 **(3,13), depth-1 water**, 487 of 500 games, arrives in round 3 (343 games). Java's
  rule (`ComputeTerrainMods.java` "target in partial water": `COVER_HORIZONTAL`,
  `HIT_PARTIAL_COVER`) gives +1 to-hit and every leg hit strikes the water: 179 of the R Jenner's
  ~880 medium-laser hits in 200 games did nothing (F: 2), laser damage per hit 3.98 vs 4.99.
  Princess jumps in 61 % of the parked rounds (+3 to her own to-hit).
- Woodland **(6,5), a level-2 hex**, 488 of 500 games, arrives in round 2 (299 games): +2.04
  terrain + cover on Princess's shots, Princess adjacent (range 1.07) and running 61 %.

Branch B1 for the Jenner's side (its own choice of hex; the water rule is Java's code) — so what is
left is Princess's answer to a parked unit.

### B-master (sim on master, herding anchor; same seeds)

| | `632bfc5` | master | change |
|---|---|---|---|
| R BattleForce 2 W / L / D | 449 / 46 / 5 (89.8 %) | 412 / 83 / 5 (82.4 %) | **−7.4** |
| Princess dmg / phase, Jenner parked | 3.83 | 4.94 | +1.11 |
| Princess jump share, parked rounds | 0.61 | 0.30 | |
| R Woodland W / L / D | 372 / 120 / 8 (74.4 %) | 382 / 112 / 6 (76.4 %) | +2.0 |
| Princess dmg / phase, Jenner parked | 5.31 | 5.53 | |

Herding takes 7.4 points off BattleForce 2 (between the rule's ±5 and 10: a part, not the carrier)
and leaves Woodland. B-java was run.

### B-java: the parking script on both backends (Princess arm, starts (8,1) / (8,16))

| board, H | sim master (1,000) W / L / D | Java (200) W / L / D | gap (z) | RL hit points lost / round at H: sim / Java | Princess range at H: sim / Java | fire range (mean): sim / Java |
|---|---|---|---|---|---|---|
| BattleForce 2 (3,13) | 76.4 ± 1.3 / 22.0 / 1.6 | 61.0 ± 3.4 / 35.0 / 4.0 | **+15.4 (+4.5)** | 3.69 / 5.01 | 2.45 / 3.01 | 2.62 / 3.12 (z −8.1) |
| Woodland (6,5) | 53.7 ± 1.6 / 44.9 / 1.4 | 75.5 ± 3.0 / 22.5 / 2.0 | **−21.8 (−5.7)** | 9.06 / 5.99 | 1.04 / 1.87 | 1.57 / 2.69 (z −17.8) |

(Sim on `66b3f73`: 78.3 BattleForce 2, 53.2 Woodland — the herding port does not move the scripted
cells.) `outcome_parity.py report` flags 8 / 17 rows; on Woodland the sim's Princess also kicks more
(3.05 vs 1.83 physical attacks a game) and the Jenner falls more (0.63 vs 0.36) and loses a leg more
(52 vs 42 % of games). For reference the same instrument's standoff script reads the Jenner
Woodland mirror within 1 point (21.1 vs 22.0, [candidate paths](2026-11-26-princess-candidate-paths.md)).

**Rule B-java: gap > 8 and |z| ≥ 3 on both boards, in opposite directions → sim artifact.** The
shared signature is one Princess behaviour: against a parked unit **the sim's Princess ends nearer
than Java's** (by 0.5 hex at the BattleForce 2 water hex, 1.1 on the Woodland hill, where she sits
adjacent and kicks). Being nearer pays her on the hill (she hits the woods-covered Jenner from
range 1, kicks it) and costs her at the water hex (the Jenner's four medium lasers at short range
without a movement penalty, Princess at +3 from jumping in).

## Conclusion

**Sim artifact.** The retrained Jenner's stand-and-shoot style is a real tactic in the rules (a
depth-1 water hex gives partial cover, Java's code; a woods hill gives terrain cover), and it pays
on both backends, but **how much it pays is not Java's**: the sim's Princess answers a parked unit
by closing nearer than Java's Princess does, and that moves a parking script's win share by +15
(BattleForce 2, sim easier) and −22 points (Woodland, sim harder). So:

- The premise of the row was a composition effect: per round, the parked Jenner takes as much
  Princess fire as a moving one, or more (Woodland). Not cover-only, not a damage-estimate quirk.
- The BattleForce 2 cell (90.6, 632bfc5; 82.4 replayed on master) is likely **overstated** against
  Java; the Woodland cell (75.2) may be **understated** (Java lets the hill parker win more). The
  trained policies are not the script, so the size carries over as a direction, not a number.
- The herding port moved BattleForce 2 by −7.4 and Woodland not at all: it is not this gap's carrier.
  The candidate carrier is what decides her move against an enemy that has not moved yet and sits
  close: the unmoved-enemy estimate (Java's arc test zeroes every path) and the `MoveToContact`
  switch it triggers (both on BACKLOG, not ported; the candidate-paths entry measured Java's pick
  moving fewer hexes there). Not shown here: the records do not split the gap by initiative.

## Next steps

1. *(proposed)* **Parking cell as a Princess-fidelity check** — split the two flagged cells by
   who moved first (Java records with the per-observation capture, as `physical_split.py`'s
   `obs_cap`; sim rounds from the round log): if the range gap sits in the rounds Princess moves
   first, the unmoved-enemy estimate / `MoveToContact` ports are its carriers and these two cells
   are their whole-game acceptance check. Workstation, ~1 h (200 Java games per board, 4 lanes).
2. *(proposed)* Read the Jenner BattleForce 2 / Woodland scoreboard cells with this flag until the
   unmoved-enemy port lands; re-replay the two checkpoints (500 games, minutes) after it.
