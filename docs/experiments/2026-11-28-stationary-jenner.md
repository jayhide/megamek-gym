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

## Runs

## Results

## Conclusion
