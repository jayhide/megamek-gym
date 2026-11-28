# Why a stationary Jenner takes less fire: sim artifact or real?

Date: 2026-11-28 · Status: **running**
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

## Results

## Conclusion
