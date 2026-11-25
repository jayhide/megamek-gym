# Simultaneous weapon fire (and what the Java dice replay found behind it)

Date: 2026-11-25
Status: in progress
BACKLOG rows: "Sim: resolve weapon fire simultaneously" (from [outcome parity](2026-11-25-outcome-parity.md)),
"Terrain to-hit modifier: woods on the line to a higher target" (from [fire-plan parity](2026-11-25-fire-plan-parity.md))
Venue: workstation. Java: megamek `e860de8d54` compiled in a clean worktree (`../megamek-wt-simfire`), ports 31000+.

## Question

Two rule gaps against Java, both already measured from outside:

1. The sim resolved the RL unit's volley, applied it, and let the opponent fire with what was
   left: an opponent destroyed by the volley did not shoot back. Java resolves a firing phase on
   the state the phase starts with.
2. The sim gave +1 to hit too many for woods on a line to a higher target (6 of 668 weapons in
   the fire-plan review sample).

## What Java does (read from the source, then checked on Java's dice)

`TWPhaseEndManager`, FIRING: `resolveAllButWeaponAttacks` (torso twists) → `resolveOnlyWeaponAttacks`
→ `assignAMS` → `handleAttacks` → `applyBuildingDamage` → `checkForPSRFromDamage` →
`resolvePilotingRolls`.

- `resolveOnlyWeaponAttacks` builds one `WeaponHandler` per declared attack, in the order the
  attacks were received (firing turns follow initiative: the side that moved first fires first).
  The handler's constructor computes nothing new but **rolls the to-hit dice and spends the
  ammunition**; the to-hit number comes from `WeaponAttackAction.toHit` on the state at that
  moment. So every to-hit number, every to-hit roll and every round of ammunition of the phase is
  fixed before any damage.
- `assignAMS`: an anti-missile system is assigned to one attack per phase — among the missile
  attacks that hit and whose attacker is in its arc, the one with the highest expected damage,
  the first of equals.
- `handleAttacks` then applies the attacks one by one, in the same order. `WeaponHandler.handle`
  never looks at the attacker again: a unit destroyed, or a weapon or arm lost, earlier in the
  phase still delivers its attack (equipment hit in a phase is marked destroyed in
  `Entity.applyDamage`, at the end of the phase). The *target* takes damage as it stands when the
  attack is handled, and keeps taking it once doomed.
- Heat is collected and applied in the heat phase; piloting rolls (20+ damage, leg, gyro) are
  made after all attacks.

Consequences the old sim got wrong: the answer of a destroyed unit; to-hit numbers after sensor /
actuator hits taken in the same phase; a bin's last round still in it when a critical hit lands
on the bin (it explodes in the sim, not in Java).

## Prediction and decision rule (written before the measurement)

- Instrument: `tools/validation/outcome_parity.py run --backends sim --arms dual` (one scripted
  policy on both sides of each mirror, 2,000 games per unit) against the Java records in
  `runs/outcome_parity/reading-clean/` (400 games per unit).
- Before (sim `c22e637`, `runs/outcome_parity/sim-c22e637/`): RL-role WIN − LOSS summed over the
  six mirrors is positive; the outcome-parity entry measured 54.0 / 40.5 for the Trebuchet on the
  older sim, Java 46.5 / 45.0.
- **Confirmed** if, without any tool switch, |WIN − LOSS| is within 2 standard errors
  (≈ 4.4 points at 2,000 games) in every mirror. **Rejected** if a mirror keeps a role advantage
  beyond that. Agreement of the WIN / LOSS / DRAW split with Java's dual arm is reported per
  unit, not part of the rule (leg-loss end, pilot damage and withdrawal are still different).
- Java check of the rule itself: firing phases of pinned Java duels replayed through
  `Game._resolve_firing()` on Java's dice, final state exact (`tests/test_val_fire_exchange.py`).
