# Opponent start hexes Princess never fights from: measured and cut out of the deployment zones

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `f23e4a7` (pinned worktree for the measurement), megamek `d395ccd52c`

## Hypothesis

User decision 2026-11-25: start hexes where Princess behaves bizarrely are to be cut out of the
opponent's deployment zone. Two such groups are known, both on City (Downtown)
([UrbanMech Downtown draws](2026-11-24-urbanmech-downtown-draws.md),
[draw cause](2026-11-16-downtown-draw-cause.md)): the south-west pocket (0,16) / (1,15) / (1,16),
which an UrbanMech Princess never leaves although she could walk out through the buildings, and
six south-edge hexes from which she walks into the (9,12) / (10,12) cul-de-sac and parks out of
sight. They were found by reading drawn games of trained policies. This entry replaces the reading
with a measurement that needs no policy and can be rerun for a new board or unit.

**Criterion** (fixed before the grid is run; one Hunchback / Downtown cell was run first to time the
tool and is reported as such). Per board, unit (mirror) and start hex of the four deployment strips
(N / S rows, W / E columns, after the existing connectivity filter): the sim's Princess plays from
the hex against a copy of the unit that **stands still** on a hex of the opposite strip, 40 rounds
(the training cap); one game per hex of the opposite strip. A game is *no contact* when the units
never have line of sight to each other at a firing phase. A start hex is **passive** when at least
half of its games are no-contact. Princess is deterministic and nothing is rolled before contact,
so the sample is the set of stationary hexes, not dice.

A stationary target is the strict form of the question: nothing the other unit does can be the
reason she stays away.

**Predicted:** contact is bimodal at game level (within about ten rounds, or never). Open boards
(Woodland, BattleForce 2, Grasslands): no passive hex. Desert Mountain 2: unknown, a few at most.
Downtown: the cul-de-sac six for the slow units (Hunchback, UrbanMech, probably Trebuchet / Preta),
the south-west pocket for the UrbanMech, and the mirror-image question for the north strip is open.

**What is done with it:** the passive hexes are written to
`megamek_gym/sim/passive_opponent_starts.json` and removed from the opponent's zone by default
(`MegaMekConfig.exclude_passive_opponent_starts`, `false` restores the old zones). The RL unit's
zone is not changed.

## Setup

- Tool: `tools/analysis/princess_start_hexes.py` (`measure`, then `build --write`); zone rule in
  `megamek_gym/sim/deploy.py`.
- Six sim units × five survey boards, sim only, workstation, minutes.
