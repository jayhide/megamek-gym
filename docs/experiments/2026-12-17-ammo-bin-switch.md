# Two weapons on one bin's last round: Java switches bins and fires both (T-961)

> **Bottom line** — *Shared bin's last round: Java fires the second weapon, as the sim* · kind `validation` · verdict `confirmed`
> **Q:** When two planned weapons share a bin holding its last round, does Java fire the second one, and does the sim?
> **A:** Both do: Princess's loadAmmo gives the second SRM 6 the other bin. 10 of 10 decidable corpus rounds spend one round per bin (heat agrees in the 4 it decides); 6,599 plan ammo groups draw as the sim. No sim change.

Date: 2026-12-17 · Status: done
Git: megamek-gym branch `t961-ammo-midphase` on master `cc6e6f88`; megamek `6463b6e96d` (read-only, not compiled)

## Question

T-961 (from [the prone arm fire entry](2026-12-17-prone-arm-fire.md)): a reviewer read
`ComputeToHitIsImpossible.java:176` ("out of ammo" on the weapon's bin, checked at resolution after earlier
handlers spent their rounds) as possibly making a later declared weapon impossible when an earlier one emptied the
bin they share. The sim pools bins by weapon name and fires it. Which is right, and what does the sim's pooling
hide per bin?

## Hypothesis and decision rule (from the source, before the records were read)

- Prediction: Java fires the second weapon, because Princess (and the RL unit through `PrincessFireProxy`) names a
  bin per attack before sending it.
- Decided by the stored corpus rounds: the second SRM 6 fired if each bin lost a round (`[1, 15]` -> `[0, 14]`;
  blocked would leave `[0, 15]`) and, where it differs, if the heat is that of the whole plan (blocked: 4 less).
- If the sim already matches: pin it with a stored-record test and close T-961; otherwise test first, then follow Java.

## Java at the source (megamek `6463b6e96d`)

| Question | Answer, with the lines |
|---|---|
| Which bin the to-hit reads | `ComputeToHit.java:96-104`: the attack's `ammoId` (with its carrier) if set, else the weapon's linked bin; `ComputeToHitIsImpossible.java:175-178`: impossible if that bin has no usable round. Evaluated per attack in `Weapon.fire` (Weapon.java:122-128), after earlier attacks' handlers spent their rounds in their constructors (WeaponHandler.java:2100-2105). |
| How weapons are linked | `Entity.loadWeapon` (Entity.java:5446-5452): the first usable bin of the type in `getAmmo()` order; both Trebuchet SRM 6 start on the LT bin. `reloadEmptyWeapons` (8410-8422) relinks an empty one at the round's start. |
| What Princess sends | `FireControl.loadAmmo` / `chooseAmmo` (FireControl.java:3520-3642, upstream #9376): per planned ammo weapon, the preferred / planned bin if it still has a round not promised to an earlier weapon (`shotsTaken`), else the first other bin with one whose `toHitWith` is at most 12 and worth the ammunition, else the shot is dropped. It sets the attack's `ammoId` and sends `sendAmmoChange` (server: `receiveEntityAmmoChange` -> `loadWeapon`, TWGameManager.java:27720-27783). |
| So | The second SRM 6 names the RT bin and is possible. `AmmoWeaponHandler.useAmmo` (AmmoWeaponHandler.java:74-100) also relinks an empty linked bin, but only after the to-hit; it never matters here. |
| The sim | `firing._load_ammo` ports `loadAmmo` (first usable bin with an unpromised round, else another one under the to-hit and conservation tests, else dropped); `declare_fire` then spends with `Unit.consume_ammo`, the first usable bin of the type: the bin Java's choice comes to. |

## Results (measured on the stored corpus, `runs/java_corpus/6463b6e96d`, no JVM)

- 12 firing phases have at least two planned weapons linked to a bin with fewer rounds than them: all a Trebuchet,
  both SRM 6 on the LT bin with 1 round, the RT bin full (15). 2 end the game in that round (no state after:
  `desert_treb_treb_s1_2` round 15, `grass_treb_treb_s1_2` round 19).
- The other 10: Java's bins after the round are `[0, 14]` in all 10 (the second SRM 6 fired from the RT bin).
  Heat tells the two readings apart in 4 (after-heat 1, 1, 5, 3, each the whole plan's; blocked would give 0, 0,
  1, 0) and agrees in all 10. One of the 10 is a prone Trebuchet (`grass_treb_treb_s1_6` round 10): its LA SRM 6
  is impossible by the prone arm rule (T-934) and spends the LT round, the RT SRM 6 fires from the RT bin.
- The sim on the same 10 states: its plan is Java's (target, twist, flip, weapons, order); its declaration of
  Java's plan fires both SRM 6 (the prone one: Java's set), with Java's weapon heat, after-heat and bins.
- Draw order in general: over all 6,599 (unit, round, ammo type) groups of planned ammo weapons in the corpus,
  every bin lost exactly what "one round per planned weapon from the first usable bin in `getAmmo()` order"
  predicts (46 more groups lost a bin in the same round: not decidable). The sim's bin order is Java's for all six
  units (Trebuchet LT then RT, Hunchback two LT bins, the others one bin).

## Per-bin facts the pooling could hide

- Which bin first: same as Java (above).
- The observation: no per-bin input. The only ammunition input is a weapon's `out_of_ammo` (every usable bin of its
  type empty: `Unit.has_ammo_for`), pooled on both sides of the comparison.
- An ammunition critical hit: one slot per bin in the location's pool, the explosion that bin's own rounds
  (`firing._apply_critical_choice`); with the per-bin counts equal to Java's, so is the damage.
- One difference, without effect in the roster: a heat explosion's bin choice on a tie (equal rack damage and
  rounds). Java takes the first in location order (HD, CT, RT, LT, ...; `explodeAmmoFromHeat`,
  TWGameManager.java:24789-24829, and `TWRulesHeat.explodeAmmo`, TWRulesHeat.java:110-157), the sim the first in
  template order (`heat.py:213`): a Trebuchet with equal bins explodes RT in Java, LT in the sim. Equal Trebuchet
  bins means no SRM 6 fired yet (the LT bin drains first), and 19+ heat on lasers and movement alone needs
  engine hits; the Trebuchet has no CASE, so the unit is destroyed either way. T-962.

## Records

- `tests/test_ammo_bin_switch.py` (4 tests): the states, Java's bins and heat, the sim's plan, the sim's
  declaration with heat and bins. Mutation-checked: drawing from the last bin first fails it
  (`[1, 13]` vs Java's `[0, 14]`), dropping the second SRM 6 fails it.
- `tests/data/ammo_switch_states.json.gz` (4 KB), built by `tools/validation/ammo_switch_states.py build --write`.

## Conclusion

Java fires the second weapon; the sim already does the same, from the same bins. T-961 closed with the test;
no behaviour change.

## Next steps

- T-962 (above): order the heat-explosion tie by Java's location order; only if a unit with CASE and two equal
  bins in different locations joins the roster.
