"""Combat phase resolution mixin for Game (firing, physical, heat)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from megamek_gym.sim.firing import (
    FirePlan, apply_damage, assign_ams, best_firing_plan, compute_to_hit,
    declare_fire, resolve_volley, unit_los,
)
from megamek_gym.sim.heat import (
    apply_heat, attempt_startup, check_overheat, compute_water_heat_bonus,
    dissipate_heat,
)
from megamek_gym.sim.crew import (
    life_support_heat_damage, suffocation_check, wake_up_roll,
)
from megamek_gym.sim.melee import (
    declare_building_attack, declare_physical_attack, resolve_building_attack_decl,
    resolve_declared_attack, select_best_physical,
)

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


def _arms_that_will_fire(weapon_telemetry: list[dict]) -> set[int]:
    """Return set of arm indices (0=RA, 1=LA) that have fireable weapons.

    Used to determine which arms cannot punch after firing.
    RA = Location 4, LA = Location 5.
    """
    arms: set[int] = set()
    for w in weapon_telemetry:
        if not w.get("can_fire", False) or w.get("impossible", False):
            continue
        loc = w.get("location", -1)
        if loc == 4:  # RA
            arms.add(0)
        elif loc == 5:  # LA
            arms.add(1)
    return arms


class CombatPhaseMixin:
    """Firing, physical attack, and heat phase resolution."""

    def _build_weapon_telemetry(self, attacker: Unit, target: Unit) -> list[dict]:
        """Build per-weapon firing telemetry matching Java's firing_report format."""
        _MOVE_TYPE_MAP = {"walk": "MOVE_WALK", "run": "MOVE_RUN", "sprint": "MOVE_SPRINT", "jump": "MOVE_JUMP", "none": "MOVE_NONE", "skid": "MOVE_SKID"}
        weapons = []
        for i, w in enumerate(attacker.template.weapons):
            entry: dict = {
                "weapon_name": w.name,
                "weapon_index": i,
                "location": int(w.location),
                "destroyed": attacker.weapon_destroyed[i],
            }
            # Check basic fireability (not destroyed, location intact, has ammo, not sprinting)
            if attacker.weapon_breached(i):
                # Java's firing report (megamek rl-building-fields): the
                # mount's hull-breach flag; only written when set, so reports
                # of games without a breach are unchanged
                entry["breached"] = True
            if (attacker.weapon_destroyed[i]
                    or attacker.loc_destroyed[w.location]
                    or attacker.weapon_breached(i)   # Mounted.canFire, Mounted.java:1212
                    or not attacker.has_ammo_for(i)
                    or attacker.shutdown
                    or not attacker.crew_active
                    or attacker.sensor_hits >= 2
                    or attacker.movement_type == "sprint"):
                entry["can_fire"] = False
            else:
                entry["can_fire"] = True
                tn = compute_to_hit(attacker, target, w, self.board, self.los_table)
                if tn is None:
                    entry["impossible"] = True
                    entry["to_hit_value"] = 13
                else:
                    entry["impossible"] = False
                    entry["to_hit_value"] = tn
            weapons.append(entry)
        return weapons

    def _build_entity_firing_state(self, unit: Unit) -> dict:
        """Build entity state dict matching Java's firing_report entity format."""
        _MOVE_TYPE_MAP = {"walk": "MOVE_WALK", "run": "MOVE_RUN", "sprint": "MOVE_SPRINT", "jump": "MOVE_JUMP", "none": "MOVE_NONE", "skid": "MOVE_SKID"}
        return {
            "entity_id": unit.entity_id,
            "owner": unit.owner,
            "x": unit.x,
            "y": unit.y,
            "facing": unit.facing,
            "delta_distance": unit.moved_hexes,
            "mp_used": unit.mp_used,
            "moved": _MOVE_TYPE_MAP.get(unit.movement_type, "MOVE_NONE"),
            "heat": unit.heat,
            "prone": unit.prone,
            "immobile": getattr(unit, 'immobile', False) or unit.shutdown,
        }

    def _find_closest_enemy_with_los(self) -> Unit | None:
        """Find closest non-destroyed opponent with LOS from RL unit."""
        rl_x, rl_y = self.rl_unit.x, self.rl_unit.y
        best_opp = None
        best_dist = float("inf")
        for opp in self.opp_units:
            if opp.destroyed:
                continue
            dist = self.board.hex_distance(rl_x, rl_y, opp.x, opp.y)
            if dist < best_dist and (
                    self.los_table.has_los(rl_x, rl_y, opp.x, opp.y)
                    # Java's fire proxy plans against every enemy on the real
                    # line (FireControl.getBestFiringPlan); the standing table
                    # does not know two units inside one building can see each
                    # other (thruBldg, scope step B4). On boards without
                    # buildings the table gate is kept as it was (BACKLOG).
                    or (self.board.has_any_building
                        and unit_los(self.rl_unit, opp, self.board, self.los_table)[0])):
                best_dist = dist
                best_opp = opp
        return best_opp

    def _build_firing_report(self) -> dict:
        """Build firing_report for 1vN, called before resolve_firing.

        When the agent controls firing (self._fire_target is set):
        - fire_target == 0 (no fire): rl_weapons are all marked can_fire=False
          so ExpectedDamageReward computes 0 for the RL side.
        - fire_target >= 1: weapon telemetry computed against the chosen opponent.
        - fire_target is None (heuristic mode): closest enemy with LOS (original behavior).
        """
        fire_target = getattr(self, "_fire_target", None)

        report: dict = {
            "rl_entity": self._build_entity_firing_state(self.rl_unit),
            "opp_entities": [self._build_entity_firing_state(o) for o in self.opp_units],
        }

        if fire_target is not None:
            # Agent-controlled firing
            if fire_target == 0:
                # Agent chose no_fire — mark all weapons as unable to fire
                report["rl_weapons"] = self._build_no_fire_telemetry(self.rl_unit)
            else:
                opp_idx = fire_target - 1
                if (0 <= opp_idx < len(self.opp_units)
                        and not self.opp_units[opp_idx].destroyed):
                    rl_target = self.opp_units[opp_idx]
                    report["rl_weapons"] = self._apply_heat_filter(
                        self._build_weapon_telemetry(self.rl_unit, rl_target),
                        self.rl_unit, rl_target)
                    report["rl_target_entity_id"] = rl_target.entity_id
                else:
                    # Invalid target — same as no fire
                    report["rl_weapons"] = self._build_no_fire_telemetry(self.rl_unit)
        else:
            # Heuristic mode: closest enemy with LOS
            rl_target = self._find_closest_enemy_with_los()
            if rl_target is not None:
                report["rl_weapons"] = self._apply_heat_filter(
                    self._build_weapon_telemetry(self.rl_unit, rl_target),
                    self.rl_unit, rl_target)
                report["rl_target_entity_id"] = rl_target.entity_id
            else:
                report["rl_weapons"] = self._build_weapon_telemetry(
                    self.rl_unit, self.opp_units[0])

        report["opp_weapons"] = [
            self._apply_heat_filter(
                self._build_weapon_telemetry(o, self.rl_unit),
                o, self.rl_unit)
            for o in self.opp_units
        ]

        # Compute expected melee damage per opponent (for ExpectedDamageReward)
        report["opp_melee_expected"] = []
        for i, opp in enumerate(self.opp_units):
            if opp.destroyed or opp.prone or opp.shutdown:
                report["opp_melee_expected"].append(0.0)
                continue
            # Determine which arms will fire (can't punch with those)
            arms_fired = _arms_that_will_fire(report["opp_weapons"][i])
            sf, flipped = self._torso_after_firing(opp, self.rl_unit)
            attack = select_best_physical(
                opp, self.rl_unit, self.rng, arms_fired=arms_fired,
                board=self.board, secondary_facing=sf, arms_flipped=flipped,
            )
            # The reward's term: P(hit) x damage of the declared attack, not
            # Princess's choice score (punch-through factor, fall terms).
            report["opp_melee_expected"].append(
                attack["plain_expected_damage"] if attack else 0.0
            )

        # Keep backward-compat keys for 1v1
        if len(self.opp_units) == 1:
            report["opp_entity"] = report["opp_entities"][0]
        return report

    def _apply_heat_filter(self, weapons_telemetry: list[dict],
                          attacker: Unit, target: Unit) -> list[dict]:
        """Mark weapons excluded by heat constraints as can_fire=False."""
        selected = set(self._fire_plan(attacker, target).weapons)
        for entry in weapons_telemetry:
            if entry.get("can_fire") and entry["weapon_index"] not in selected:
                entry["can_fire"] = False
        return weapons_telemetry

    def _torso_after_firing(self, attacker: Unit, target: Unit) -> tuple[int, bool]:
        """(torso facing, arms flipped) of ``attacker`` after this firing phase:
        its fire plan's twist and arm flip, declared only with at least one
        weapon in the plan (Java ``FiringPlan.getEntityActionVector`` sends no
        TorsoTwistAction / FlipArmsAction for an empty plan). The physical phase
        tests punch arcs on this facing (``PunchAttackAction.toHit``)."""
        plan = self._fire_plan(attacker, target)
        if not plan.weapons:
            return attacker.facing, False
        return (attacker.facing + plan.twist) % 6, bool(plan.flip_arms)

    def _fire_plan(self, attacker: Unit, target: Unit) -> FirePlan:
        """Fire-control plan of ``attacker`` against ``target`` for this firing
        phase, computed once from the state before anything is resolved (fire is
        declared before it is resolved, as in Java) and shared by the firing
        report and the resolution."""
        plans = self.__dict__.setdefault("_fire_plans", {})
        key = (attacker.entity_id, target.entity_id)
        plan = plans.get(key)
        if plan is None:
            plan = plans[key] = best_firing_plan(
                attacker, target, self.board, self.los_table)
        return plan

    def _build_no_fire_telemetry(self, unit) -> list[dict]:
        """Build weapon telemetry with all weapons marked as unable to fire."""
        weapons = []
        for i, w in enumerate(unit.template.weapons):
            weapons.append({
                "weapon_name": w.name,
                "weapon_index": i,
                "location": int(w.location),
                "destroyed": unit.weapon_destroyed[i],
                "can_fire": False,
            })
        return weapons

    def _resolve_firing(self) -> tuple[dict, list[dict]]:
        """Resolve firing phase. Returns (rl_firing_result, [opp_firing_results])."""
        all_alive = not self.rl_unit.destroyed and any(
            not o.destroyed for o in self.opp_units
        )
        if not all_alive:
            return {}, [{} for _ in self.opp_units]

        # Build firing report before firing resolves (movement state still available)
        self._fire_plans = {}
        self._last_firing_report = self._build_firing_report()

        # Reset damage tracking for this phase
        self.rl_unit.start_damage_phase()
        for opp in self.opp_units:
            opp.start_damage_phase()

        # RL target selection
        fire_target = getattr(self, "_fire_target", None)
        if fire_target is not None:
            # Agent-controlled firing
            if fire_target == 0:
                rl_target = None  # no_fire
            else:
                opp_idx = fire_target - 1  # 1-based -> 0-based
                if (0 <= opp_idx < len(self.opp_units)
                        and not self.opp_units[opp_idx].destroyed
                        and self.los_table.has_los(
                            self.rl_unit.x, self.rl_unit.y,
                            self.opp_units[opp_idx].x, self.opp_units[opp_idx].y)):
                    rl_target = self.opp_units[opp_idx]
                else:
                    rl_target = None  # invalid target -> no fire
        else:
            # Heuristic: closest enemy with LOS
            rl_target = self._find_closest_enemy_with_los()
        # Weapon fire is simultaneous (Java TWPhaseEndManager, FIRING:
        # resolveOnlyWeaponAttacks -> assignAMS -> handleAttacks). Every plan is
        # made, every to-hit number computed, every to-hit roll made and every
        # round of ammunition spent on the state the phase starts with; only
        # then is damage applied, attack by attack. A unit that is destroyed,
        # or loses a weapon, an arm or its sensors, during the phase still
        # delivers everything it declared.
        rl_plan = (self._fire_plan(self.rl_unit, rl_target)
                   if rl_target is not None and not self.rl_unit.destroyed else None)
        opp_plans = [None if opp.destroyed else self._fire_plan(opp, self.rl_unit)
                     for opp in self.opp_units]

        def declare(attacker, target, plan, aim=False):
            return declare_fire(
                attacker, target, self.board, self.los_table, self.rng,
                weapon_indices=list(plan.weapons), twist=plan.twist,
                flip_arms=plan.flip_arms, aim=aim)

        # Attacks are declared, and later resolved, in the order of the firing
        # phase's turns: the side that lost initiative first (Java resolves the
        # attack vector in the order the attacks were received).
        rl_volley = None
        opp_volleys: list = [None] * len(self.opp_units)
        for side in (("rl", "opp") if self.rl_moves_first else ("opp", "rl")):
            if side == "rl":
                if rl_plan is not None:
                    rl_volley = declare(self.rl_unit, rl_target, rl_plan)
            else:
                for i, (opp, plan) in enumerate(zip(self.opp_units, opp_plans)):
                    if plan is not None and not self.rl_unit.destroyed:
                        # Princess aims at an immobile RL unit; the RL unit's
                        # fire (PrincessFireProxy) never aims (declare_fire)
                        opp_volleys[i] = declare(opp, self.rl_unit, plan,
                                                 aim=self.opponent_aims)
        live_opp = [v for v in opp_volleys if v is not None]
        rl_part = [rl_volley] if rl_volley is not None else []
        ordered = rl_part + live_opp if self.rl_moves_first else live_opp + rl_part
        assign_ams(ordered, self.board)
        results = {id(v): resolve_volley(v, self.board, self.rng) for v in ordered}

        rl_result = results[id(rl_volley)] if rl_volley is not None else {}
        opp_results = [results[id(v)] if v is not None else {} for v in opp_volleys]
        # AMS heat: RL's AMS fires against an opponent's missiles
        rl_ams_heat_total = sum(r.get("defender_ams_heat", 0) for r in opp_results)

        # Apply heat
        # RL gets heat from its own firing + AMS defense against all opponents
        rl_heat = rl_result.get("heat_generated", 0) + rl_ams_heat_total
        apply_heat(self.rl_unit, rl_heat)

        # Each opponent gets heat from its own firing + AMS defense (only if targeted)
        for i, opp in enumerate(self.opp_units):
            if opp.destroyed:
                continue
            opp_heat = opp_results[i].get("heat_generated", 0)
            # AMS heat from RL's attack goes to the target
            if rl_target is opp:
                opp_heat += rl_result.get("defender_ams_heat", 0)
            apply_heat(opp, opp_heat)

        # The firing phase's building damage (TWPhaseEndManager.java:155-158:
        # applyBuildingDamage after the weapon attacks, before the piloting
        # rolls): phase CF = CF of every hex the phase damaged and its load
        # checked (a hex at CF 0 the sim's firing phase has already collapsed,
        # scope step B5)
        self._apply_building_damage()

        # Check 20+ damage PSR triggers
        all_units = [self.rl_unit, *self.opp_units]
        for unit in all_units:
            if (unit.damage_this_phase >= 20
                    and not unit.prone
                    and not unit.destroyed):
                # +1 however much over 20 (checkForPSRFromDamage,
                # TWGameManager.java:17176-17183; the per-20 modifier is the
                # TacOps "taking damage" option, off in the harness)
                unit.pending_psrs.append(
                    (f"{unit.damage_this_phase} damage", 1)
                )

        # Resolve all pending PSRs
        for unit in all_units:
            fall_results = self._resolve_pending_psrs(unit)
            if fall_results:
                if unit is self.rl_unit:
                    rl_result["damage_falls"] = fall_results
                else:
                    idx = self.opp_units.index(unit)
                    opp_results[idx]["damage_falls"] = fall_results

        return rl_result, opp_results

    def _resolve_physical(self, opp_firing_results: list[dict]) -> list[dict]:
        """Resolve physical attack phase.

        Runs after firing, before heat. Only Princess opponents attack;
        the RL bot does not make melee attacks (v1 scope).

        *opp_firing_results*: per-opponent firing result dicts from
        ``_resolve_firing()``, used to determine which arms fired weapons
        (and therefore cannot punch).
        """
        results = []
        # Reset damage tracking for the physical phase (separate from firing):
        # Java's applyDamage after the firing phase (resetEntityPhase), also
        # when one side is gone and the survivors play the round out
        self.rl_unit.start_damage_phase()
        for opp in self.opp_units:
            opp.start_damage_phase()

        all_alive = not self.rl_unit.destroyed and any(
            not o.destroyed for o in self.opp_units
        )
        if not all_alive:
            return results

        # Each opponent declares its attack on the RL unit (Princess decides on
        # her physical turn; nothing resolves before every turn is taken)
        chosen = []
        for i, opp in enumerate(self.opp_units):
            if opp.destroyed or opp.prone or opp.shutdown:
                continue
            opp_fr = opp_firing_results[i] if i < len(opp_firing_results) else {}
            arms_fired = opp_fr.get("arms_fired", set())
            sf, flipped = self._torso_after_firing(opp, self.rl_unit)
            attack = select_best_physical(
                opp, self.rl_unit, self.rng, arms_fired=arms_fired,
                board=self.board, secondary_facing=sf, arms_flipped=flipped,
            )
            if attack is not None:
                chosen.append((opp, attack))
        # Java resolvePhysicalAttacks (TWGameManager.java:11423-11446): every
        # declared attack's to-hit number, damage and to-hit roll first
        # (preTreatPhysicalAttack), then each resolves in declaration order.
        # Princess's attack on the building of the RL unit inside it
        # (PhysicalCalculator.java:418-424) is an automatic hit on the
        # building hex (scope step B4); it rolls its dice in the same pass.
        declared = [declare_building_attack(opp, self.rl_unit, attack, self.rng)
                    if attack.get("building") else
                    declare_physical_attack(opp, self.rl_unit, attack, self.rng,
                                            board=self.board)
                    for opp, attack in chosen]
        for decl in declared:
            if decl.get("building"):
                results.append(resolve_building_attack_decl(decl, self.board))
            else:
                results.append(resolve_declared_attack(decl, self.rng, board=self.board))

        # The physical phase's building damage (TWPhaseEndManager.java:182-186:
        # applyBuildingDamage after the physical attacks, before the piloting
        # rolls): a hex the attacks took to CF 0 collapses on the units in it,
        # the others take their CF as phase CF and are checked for a collapse
        # under their load
        self._apply_building_damage()

        # Check 20+ damage PSR triggers from physical attacks
        all_units = [self.rl_unit, *self.opp_units]
        for unit in all_units:
            if (unit.damage_this_phase >= 20
                    and not unit.prone
                    and not unit.destroyed):
                unit.pending_psrs.append(
                    (f"{unit.damage_this_phase} physical damage", 1)
                )

        # Resolve all pending PSRs (from kick hits, misses, 20+ damage, crits)
        for unit in all_units:
            fall_results = self._resolve_pending_psrs(unit)
            if fall_results:
                # Attach fall results to the last physical result for that unit
                for r in results:
                    if r.get("attacker") == unit.entity_id:
                        r["attacker_falls"] = fall_results
                        break
                    if r.get("target") == unit.entity_id:
                        r["target_falls"] = fall_results
                        break

        return results

    def _resolve_heat(self) -> list[dict]:
        events = []
        # Java prepares the END phase with resetEntityPhase before the heat
        # (TWPhasePreparationManager END: resetEntityPhase, then
        # heatResolver.resolveHeat; TWGameManager.resetEntityPhase ->
        # entity.applyDamage(), damageThisPhase = 0, TWGameManager.java:1112-1118):
        # slots hit in the physical phase are destroyed and locations lost in it
        # no longer "this phase" when the heat phase rolls (the reactor-shutdown
        # piloting roll's base, the +5 of a leg lost to a kick, critical hits of
        # a heat-phase ammo explosion moving inward).
        for unit in [self.rl_unit, *self.opp_units]:
            unit.start_damage_phase()
        for unit in [self.rl_unit, *self.opp_units]:
            # HeatResolver.resolveHeat skips a destroyed / doomed mek or crew
            # (HeatResolver.java:332-335; a unit destroyed in an earlier round
            # is out of the game): no dissipation, no shutdown / ammo dice
            if unit.destroyed:
                continue
            # A unit on a bridge deck is above the water, not in it (Java
            # Mek.sinksUnderwater: elevation >= 0 -> 0; trace 2026-11-25: a
            # Locust at heat 19 on the BattleForce 2 bridge ends at 9, its
            # neighbour standing in the depth-1 hex beside it at 5).
            water_depth = (0 if self.board.on_bridge_deck(unit.x, unit.y)
                           else self.board.water_depth(unit.x, unit.y))
            water_bonus = compute_water_heat_bonus(unit, water_depth)
            dissipate_heat(unit, water_bonus)

            # Startup attempt (Java HeatResolver lines 568-645):
            # after dissipation, before shutdown check
            was_shutdown = unit.shutdown
            startup_event = attempt_startup(unit, self.rng)
            if startup_event is not None:
                events.append(startup_event)

            # Shutdown check: only for a mek that was running (Java's
            # ``else if (heat >= 14 && !isShutDown())`` after the startup
            # branch); the ammo roll at 19+ is made either way (:813).
            if unit.heat >= 14:
                effects = check_overheat(unit, self.rng,
                                         may_shut_down=not was_shutdown,
                                         shutdown_psr=self._reactor_shutdown_psr,
                                         board=self.board)
                if effects.get("ammo_explosion"):
                    events.append({
                        "entity_id": unit.entity_id,
                        "name": f"{unit.template.chassis} {unit.template.model}",
                        "type": "ammo_explosion",
                        "heat": unit.heat,
                    })
                if effects.get("shutdown") and not unit.destroyed:
                    events.append({
                        "entity_id": unit.entity_id,
                        "name": f"{unit.template.chassis} {unit.template.model}",
                        "type": "shutdown",
                        "heat": unit.heat,
                        **({"falls": effects["shutdown_falls"]}
                           if effects.get("shutdown_falls") else {}),
                    })
            # Heat with a life-support hit hurts the pilot (HeatResolver.java:
            # 864-926, after the shutdown and ammo rolls of the same mek).
            if not unit.destroyed:
                hits = life_support_heat_damage(unit, self.rng)
                if hits:
                    events.append({"entity_id": unit.entity_id, "type": "life_support_heat",
                                   "pilot_hits": hits, "heat": unit.heat})
        events.extend(self._resolve_end_phase())
        return events

    def _reactor_shutdown_psr(self, unit: "Unit") -> list[dict]:
        """Java's "reactor shutdown" piloting roll (+3), added and resolved at
        once when a standing mek shuts down from the heat (HeatResolver.java:
        680-688, 749-756), before it counts as shut down."""
        unit.pending_psrs.append(("reactor shutdown", 3))
        return self._resolve_pending_psrs(unit)

    def _resolve_end_phase(self) -> list[dict]:
        """The pilot rolls of Java's end phase after the heat
        (TWPhasePreparationManager END: resolveHeat, ..., checkForSuffocation,
        ..., resolveCrewWakeUp), unit by unit in entity order (RL unit first)."""
        events = []
        units = [self.rl_unit, *self.opp_units]
        for unit in units:
            if not unit.destroyed and suffocation_check(unit, self.board, self.rng):
                events.append({"entity_id": unit.entity_id, "type": "suffocation"})
        # applyBuildingDamage of the end phase (TWPhasePreparationManager.java:
        # 212, after checkForSuffocation, before resolveCrewWakeUp)
        self._apply_building_damage()
        for unit in units:
            ev = wake_up_roll(unit, self.rng)
            if ev is not None:
                events.append(ev)
        return events
