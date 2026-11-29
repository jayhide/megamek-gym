# Downtown stall draws after the skid port: what the units do

Date: 2026-11-28 · Status: in-progress
Git: entry on master; sim measured on branch `skid-rule` at `0923da4` (clean detached worktree); megamek `ce1c938d5f` (main checkout, read-only)

## Question

The [skid rule](2026-11-28-skid-rule.md) port (branch `skid-rule`) leaves Trebuchet and Preta City (Downtown),
scripted RL side vs Princess, with sim − Java DRAW gaps of +29.1 / +13.4 points (met-and-stalled +23.9 /
+16.4), where they were level without the port. Which mechanism makes the sim's games stall? Candidates
named in the assignment, none measured: (1) Java drives a skidding unit into a building, the sim stops it
before; (2) the sim ends the game in the movement phase, Java in the end phase; (3) the sim's Princess takes
different paths on Downtown; (4) the scripted policy around a prone / in-building unit; (5) something else.

## What was seen before this entry (exploratory, stored records only)

A first pass over the stored records (Java `runs/outcome_parity/skid-cells-8d67aeb/downtown/`, the port's sim
re-read in the session scratchpad `skid/reread/downtown/`, the pre-port sim records beside the Java ones)
showed the sim's stalled draws concentrated on one hex: Princess parked at (9,12), a clear dead-end pocket
walled by hardened buildings (exits (10,12), (10,13)), out of line of sight of the RL unit. This entry fixes
the design that sizes that lead and the other candidates before the numbers that will be quoted are
computed.

## Design

All on the two stored start pairs ((8,1) / (8,16) and (13,0) / (5,15)), Trebuchet and Preta, `princess` arm.

- **M1, stored records (no new games)**: classify every game. *Pocket stall* = a cap draw (met or not) in
  which Princess stays on one hex of the pocket {(9,12), (10,12), (10,13)} for ≥ 10 consecutive trace rows.
  Per source (Java / sim pre-port / sim port): share of games, share of Princess's rounds at (9,12) followed
  by a stay, round of first arrival. The DRAW gap is split into pocket-stall and other draws.
- **M2, sim-only instrumented re-run** of the port (branch worktree, same scripted policy and seeds 0–999 per
  pair as the re-read, a wrapper around `Game._select_opponent_move`, no code change): per Princess decision,
  her hex, the hex she picks, and whether any of her candidate paths has expected damage > 0. Java's
  Princess re-ranks her long-range paths (`MoveToContact`, not ported: `docs/sim-status.md`) when none has;
  the sim ranks the same zero-damage list. The games must reproduce the stored records (outcome per seed).
- **M3, the named candidates from the stored records**: (1) the share of Java's prone RL rounds spent on a
  building hex, in stalled draws and overall; (2) Java games in which both units are gone; (4) the RL side's
  prone rounds and falls in the sim's stalled draws against Java's.
- A Java collection only if M1–M3 leave the attribution open.

## Decision rule (fixed before M1–M3 are computed)

- A candidate **attributes** the stall when the games it explains account for ≥ 2/3 of the DRAW gap of both
  cells (sim share of those games − Java share ≥ ⅔ × gap).
- The Princess-path lead (3/5) is read as "MoveToContact" only if ≥ 80 % of her sim decisions while parked
  at the pocket have no candidate with expected damage (Java's trigger), else as "the sim's ranking itself".
- Whatever is not covered by an attributed candidate is reported as unexplained, in points.

Prediction: the pocket stall carries ≥ 2/3 of both gaps; (1) and (2) carry under 3 points each; Princess is
parked with no damaging candidate in ≥ 80 % of the pocket decisions (MoveToContact branch).

## Results

(pending)
