"""Pluggable reward functions computed from raw JSON observations."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod


class RewardFunction(ABC):
    @abstractmethod
    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...


def _weighted_hp(units: list[dict], owner_id: int, internal_multiplier: float = 2.0) -> float:
    """Sum weighted HP across all locations for units belonging to owner.

    Internal structure damage is weighted by *internal_multiplier* (default 2x)
    relative to armor/rear_armor (weight 1x) to reflect its greater tactical
    significance.

    Java writes ``IArmorState`` sentinels for a location with nothing left
    (ARMOR_NA -1, ARMOR_DOOMED -2, ARMOR_DESTROYED -3; IArmorState.java), in
    armor, rear armor and structure alike: each counts as 0, as the sim's own
    values (never negative) do.
    """
    total = 0.0
    for u in units:
        if u["owner"] == owner_id:
            for loc in u.get("armor", []):
                total += max(0, loc.get("armor", 0)) + max(0, loc.get("rear_armor", 0))
                total += max(0, loc.get("internal", 0)) * internal_multiplier
    return total


# Location weights for destruction bonus (BattleTech tactical significance)
LOCATION_WEIGHTS: dict[str, float] = {
    "CT": 1.0,   # Center torso — mech kill
    "HD": 1.0,   # Head — pilot kill
    "LT": 0.4,   # Side torso — loses arm + weapons
    "RT": 0.4,
    "LA": 0.2,   # Arms — weapon loss
    "RA": 0.2,
    "LL": 0.3,   # Legs — mobility kill
    "RL": 0.3,
}


class DamageDeltaReward(RewardFunction):
    """Reward based on net damage dealt minus damage taken.

    Internal structure damage is weighted by *internal_multiplier* (default 2x)
    relative to armor damage, reflecting its greater tactical significance.
    """

    def __init__(self, scale: float = 1.0, normalizer: float = 100.0,
                 internal_multiplier: float = 2.0):
        self.scale = scale
        self.normalizer = normalizer
        self.internal_multiplier = internal_multiplier
        self._prev_own: float | None = None
        self._prev_enemy: float | None = None

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        if terminated and not curr_obs.get("units"):
            # Terminal obs with no units — no delta to compute
            return 0.0

        rl_owner = self._rl_owner
        im = self.internal_multiplier
        own_hp = _weighted_hp(curr_obs.get("units", []), rl_owner, im)
        enemy_hp = 0.0
        enemy_owners = set()
        for u in curr_obs.get("units", []):
            if u["owner"] != rl_owner:
                enemy_owners.add(u["owner"])
        for eid in enemy_owners:
            enemy_hp += _weighted_hp(curr_obs.get("units", []), eid, im)

        if self._prev_own is None:
            self._prev_own = own_hp
            self._prev_enemy = enemy_hp
            return 0.0

        own_lost = self._prev_own - own_hp
        enemy_lost = self._prev_enemy - enemy_hp
        reward = self.scale * (enemy_lost - own_lost) / self.normalizer

        self._prev_own = own_hp
        self._prev_enemy = enemy_hp
        return reward

    def reset(self) -> None:
        self._prev_own = None
        self._prev_enemy = None
        self._rl_owner: int = -1

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


class TimeCostReward(RewardFunction):
    """Constant -1 on every step (one RL decision = one game round).

    Weighted by ``time_cost`` in the composite, this charges a flat price per
    round so a long, safe game no longer out-earns a short decisive one. It
    is a local (per-step) incentive, so unlike a terminal draw penalty it is
    not discounted away by a short gamma horizon.
    """

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        return -1.0

    def reset(self) -> None:
        pass


NO_CONTACT_DEFS = ("los", "los_range")


def weapon_unusable(w: dict, unit: dict) -> bool:
    """A weapon of a unit record that cannot be used: Java ``Mounted.isReady``
    / ``isCrippled`` without the ammunition and fired terms (Mounted.java:594-602,
    1233-1251): destroyed (``destroyed``, Java's ``isDestroyed``: from
    ``applyDamage`` on), breached (``breached``) or missing (its location
    blown off: the sim's record lists it in ``blown_off``; Java's record has
    no such field, so on a Java record a blown-off limb's weapons read usable).
    A weapon only hit this phase is still usable, as in Java."""
    if w.get("destroyed", False) or w.get("breached", False):
        return True
    blown = unit.get("blown_off")
    return bool(blown) and w.get("location") in blown


def _usable_long_range(unit: dict) -> int:
    """Longest long range among a unit's usable weapons (``weapon_unusable``:
    not destroyed, breached or missing, and not an ammunition weapon with
    every bin dry); 0 without one."""
    return max((int(w.get("long_range", 0)) for w in unit.get("weapons", [])
                if not weapon_unusable(w, unit) and not w.get("out_of_ammo", False)),
               default=0)


def round_in_contact(obs: dict, rl_owner: int, definition: str = "los") -> bool:
    """Whether the round *obs* (a reward view, ``MegaMekSimEnv._reward_view``)
    ended in contact with a live enemy, by ``no_contact_def``: ``"los"`` (A1) =
    ``has_los_current``; ``"los_range"`` (A2) = line of sight to an enemy
    (``has_los_current_per_enemy``) within the longer of the two units' longest
    usable weapon range.  The predicate of ``NoContactCostReward`` and of the
    sim env's contact counter (``contact_counter_channel``)."""
    if definition == "los":
        return bool(obs.get("has_los_current", False))
    per_enemy = obs.get("has_los_current_per_enemy") or []
    units = obs.get("units", [])
    rl = next((u for u in units if u["owner"] == rl_owner), None)
    if rl is None:
        return False
    enemies = [u for u in units if u["owner"] != rl_owner]
    rl_range = _usable_long_range(rl)
    for seen, enemy in zip(per_enemy, enemies):
        if not seen or enemy.get("destroyed", False):
            continue
        reach = max(rl_range, _usable_long_range(enemy))
        if hex_distance(rl["x"], rl["y"], enemy["x"], enemy["y"]) <= reach:
            return True
    return False


class NoContactCostReward(RewardFunction):
    """−1 on every step whose round ended without contact with any live enemy.

    The narrow stall price of ``docs/no-contact-cost-design.md`` (options A1 /
    A2, B1, C1): weighted by ``no_contact_cost`` in the composite, it charges
    only the rounds the RL unit spends out of contact, where ``time_cost``
    charges every round.  Read on the reward's view of the round (the state at
    its end, ``MegaMekSimEnv._reward_view``), so it is a function of the
    observed state.

    *definition*:
      - ``"los"`` (A1): contact = ``has_los_current`` (line of sight from the
        RL unit to any live enemy, the observation's own LOS function: the
        standing table, symmetric, or ``firing.unit_los`` under
        ``obs_los_rule``).
      - ``"los_range"`` (A2): contact with enemy *i* = line of sight to it
        (``has_los_current_per_enemy[i]``) and the hex distance within the
        longer of the two units' longest usable weapon range (long range of a
        weapon neither destroyed / breached nor out of ammunition).

    A step that ends the game (``terminated`` or ``truncated``: a kill, the
    round cap, the opponents' opening move of the next round) is never
    charged, whatever the terminal observation says about line of sight
    (before the terminal-step reward fix, branch ``terminal-obs-reward``, it
    read False whatever the round ended with; since then the reward view
    carries the line of sight the game ended with, and this term still charges
    nothing there).  No exemptions.

    *grace* (``no_contact_grace``, B2): charge a round only once it is past
    the *grace*-th consecutive round out of contact (``no_contact_rounds`` >
    grace in the view: the env's counter); 0 = every round (B1).
    """

    def __init__(self, definition: str = "los", annealed: bool = False, grace: int = 0):
        if definition not in NO_CONTACT_DEFS:
            raise ValueError(f"no_contact_def must be one of {NO_CONTACT_DEFS}, got {definition!r}")
        if grace < 0:
            raise ValueError(f"no_contact_grace must be >= 0, got {grace}")
        self.definition = definition
        # B2 (no_contact_grace): the first `grace` rounds of a spell out of
        # contact are free; the count comes from the reward view's
        # ``no_contact_rounds`` (the sim env's counter, which the observation
        # carries under contact_counter_channel).  0 = B1, every round.
        self.grace = int(grace)
        # Whether ``shaping_anneal_start`` decays the term with the shaping
        # weights (CompositeReward); off by default: an annealed stall price
        # would let the stand return at the end of training (design note D).
        self.annealed = annealed
        self._rl_owner: int = -1

    def in_contact(self, obs: dict) -> bool:
        """Whether the round *obs* (a reward view) ended in contact."""
        return round_in_contact(obs, self._rl_owner, self.definition)

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        if terminated or curr_obs.get("truncated", False):
            return 0.0
        if self.grace:
            # B2: the env's counter of consecutive rounds out of contact, this
            # round included (MegaMekSimEnv, contact_counter_channel); rounds
            # 1..grace of a spell are free
            return -1.0 if curr_obs["no_contact_rounds"] > self.grace else 0.0
        return 0.0 if self.in_contact(curr_obs) else -1.0

    def reset(self) -> None:
        self._rl_owner = -1

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


class WinLossReward(RewardFunction):
    """Binary reward at episode end."""

    def __init__(self, scale: float = 1.0, draw_penalty: float = 0.5):
        self.scale = scale
        self.draw_penalty = draw_penalty
        self._rl_owner: int = -1

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        if not terminated and not curr_obs.get("truncated", False):
            return 0.0

        # Use explicit outcome from Java if available
        outcome = curr_obs.get("game_outcome")
        if outcome == "WIN":
            return self.scale
        elif outcome == "LOSS":
            return -self.scale
        elif outcome is not None:
            return -self.draw_penalty

        # Legacy fallback: infer from unit states
        units = curr_obs.get("units", [])
        if not units:
            units = prev_obs.get("units", [])

        own_alive = any(
            not u.get("destroyed", False) and not u.get("retreated", False)
            for u in units if u["owner"] == self._rl_owner
        )
        enemy_alive = any(
            not u.get("destroyed", False) and not u.get("retreated", False)
            for u in units if u["owner"] != self._rl_owner
        )

        if own_alive and not enemy_alive:
            return self.scale
        elif not own_alive and enemy_alive:
            return -self.scale
        return 0.0

    def reset(self) -> None:
        self._rl_owner = -1

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


def _location_internals(units: list[dict], owner_id: int) -> dict[tuple[int, str], float]:
    """Return {(unit_id, location_name): internal} for units belonging to owner."""
    result = {}
    for u in units:
        if u["owner"] == owner_id:
            uid = u["id"]
            for loc in u.get("armor", []):
                loc_name = loc.get("location", "")
                result[(uid, loc_name)] = loc.get("internal", 0)
    return result


class LocationDestructionReward(RewardFunction):
    """Bonus reward when a location's internal structure is fully destroyed.

    Weighted by location tactical significance (CT/HD highest, arms lowest).
    Rewards destroying enemy locations, penalises losing own locations.
    """

    def __init__(self, scale: float = 1.0,
                 location_weights: dict[str, float] | None = None):
        self.scale = scale
        self.location_weights = location_weights or LOCATION_WEIGHTS
        self._prev_own: dict[tuple[int, str], float] | None = None
        self._prev_enemy: dict[tuple[int, str], float] | None = None

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        if terminated and not curr_obs.get("units"):
            return 0.0

        units = curr_obs.get("units", [])
        rl_owner = self._rl_owner

        own_locs = _location_internals(units, rl_owner)
        enemy_locs: dict[tuple[int, str], float] = {}
        for u in units:
            if u["owner"] != rl_owner:
                enemy_locs.update(_location_internals(units, u["owner"]))

        if self._prev_own is None:
            self._prev_own = own_locs
            self._prev_enemy = enemy_locs
            return 0.0

        reward = 0.0
        # Enemy locations destroyed → positive reward
        for key, internal in self._prev_enemy.items():
            if internal > 0 and enemy_locs.get(key, internal) <= 0:
                loc_name = key[1]
                reward += self.location_weights.get(loc_name, 0.2) * self.scale

        # Own locations destroyed → negative reward
        for key, internal in self._prev_own.items():
            if internal > 0 and own_locs.get(key, internal) <= 0:
                loc_name = key[1]
                reward -= self.location_weights.get(loc_name, 0.2) * self.scale

        self._prev_own = own_locs
        self._prev_enemy = enemy_locs
        return reward

    def reset(self) -> None:
        self._prev_own = None
        self._prev_enemy = None
        self._rl_owner: int = -1

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


def _to_cube(x: int, y: int) -> tuple[int, int, int]:
    """Convert odd-q offset coordinates to cube coordinates (MegaMek convention).

    MegaMek uses odd-column offset: odd columns are shifted down by half a hex.
    """
    q = x
    r = y - (x - (x & 1)) // 2
    s = -q - r
    return q, r, s


def hex_distance(x1: int, y1: int, x2: int, y2: int) -> int:
    """Hex distance using offset coordinates (odd-q offset, MegaMek convention)."""
    q1, r1, s1 = _to_cube(x1, y1)
    q2, r2, s2 = _to_cube(x2, y2)
    return (abs(q1 - q2) + abs(r1 - r2) + abs(s1 - s2)) // 2


def hex_bearing(x1: int, y1: int, x2: int, y2: int) -> float:
    """Compass bearing in degrees (0=North, clockwise) from hex (x1,y1) to (x2,y2).

    Uses cube coordinates converted to Cartesian pixel positions for flat-top hexes.
    Returns 0.0 if source and target are the same hex.
    """
    if x1 == x2 and y1 == y2:
        return 0.0

    q1, r1, _ = _to_cube(x1, y1)
    q2, r2, _ = _to_cube(x2, y2)

    # Flat-top hex: pixel_x = 3/2 * q, pixel_y = sqrt(3) * (r + q/2)
    sqrt3 = math.sqrt(3)
    px1 = 1.5 * q1
    py1 = sqrt3 * (r1 + q1 / 2.0)
    px2 = 1.5 * q2
    py2 = sqrt3 * (r2 + q2 / 2.0)

    dx = px2 - px1
    dy = py2 - py1

    # atan2 with North=up: angle from positive-Y axis, clockwise
    # Screen Y increases downward, so negate dy for compass bearing
    angle_rad = math.atan2(dx, -dy)
    angle_deg = math.degrees(angle_rad) % 360
    return angle_deg


def in_firing_arc(facing: int, weapon_location: int, bearing: float) -> bool:
    """Check if a weapon can fire at a target given the unit's facing and bearing.

    Replicates Java's FacingArc + UnitPosition.relativeDotProduct logic exactly:
    1. Round bearing to nearest integer degree (matches Coords.dotProduct)
    2. Compute relative angle = (bearing_int - facing_angle) % 360
    3. Apply FacingArc boundary checks with same >= / <= / > / < operators

    Args:
        facing: Unit facing (0-5), where 0=North, 1=NE, etc.
        weapon_location: MegaMek location index (0=HD, 1=CT, 2=RT, 3=LT, 4=RA, 5=LA, 6=RL, 7=LL)
        bearing: Compass bearing to target in degrees (0=North, clockwise)

    Returns:
        True if the weapon can fire at the target.
    """
    # Java's Coords.dotProduct rounds to int; relativeDotProduct subtracts facing
    bearing_int = round(bearing)
    facing_angle = facing * 60
    target = (bearing_int - facing_angle) % 360

    # FacingArc definitions from FacingArc.java (start, end, condition):
    #   ARC_FORWARD(1):   300, 60  -> target >= 300 || target <= 60
    #   ARC_LEFT_ARM(2):  240, 60  -> target >= 240 || target <= 60
    #   ARC_RIGHT_ARM(3): 300, 120 -> target >= 300 || target <= 120
    if weapon_location == 4:  # RA -> ARC_RIGHT_ARM
        return target >= 300 or target <= 120
    elif weapon_location == 5:  # LA -> ARC_LEFT_ARM
        return target >= 240 or target <= 60
    else:  # HD, CT, RT, LT, RL, LL -> ARC_FORWARD
        return target >= 300 or target <= 60


def in_firing_arc_with_twist(facing: int, weapon_location: int, bearing: float,
                              max_twist: int = 1) -> bool:
    """Check if a weapon can fire at a target considering torso twist.

    Standard bipedal mechs can twist ±1 hex-side during the firing phase,
    rotating all upper-body weapons (HD, CT, RT, LT, RA, LA). Leg weapons
    (RL=6, LL=7) use the primary (leg) facing and are unaffected by twist.

    Args:
        facing: Unit facing (0-5) after movement.
        weapon_location: MegaMek location index (0=HD, 1=CT, 2=RT, 3=LT, 4=RA, 5=LA, 6=RL, 7=LL)
        bearing: Compass bearing to target in degrees.
        max_twist: Maximum twist in hex-sides (1 for standard, 2 for extended twist quirk).

    Returns:
        True if the weapon can fire at the target from any achievable twist.
    """
    # Leg weapons don't twist — only check primary facing
    if weapon_location in (6, 7):
        return in_firing_arc(facing, weapon_location, bearing)

    # Check all achievable twist positions
    for twist in range(-max_twist, max_twist + 1):
        twisted_facing = (facing + twist) % 6
        if in_firing_arc(twisted_facing, weapon_location, bearing):
            return True
    return False


def range_quality(unit: dict, distance: int,
                   target_x: int | None = None, target_y: int | None = None,
                   unit_x: int | None = None, unit_y: int | None = None,
                   unit_facing: int | None = None,
                   board=None) -> float:
    """Score how well a unit's weapons perform at the given distance.

    Returns a damage-weighted average of per-weapon range bracket scores:
    - distance < min_range: -0.5
    - distance <= short_range: 1.0
    - distance <= medium_range: 0.5
    - distance <= long_range: 0.0
    - distance > long_range: -0.5

    When facing info is provided (unit_x, unit_y, unit_facing, target_x, target_y),
    weapons outside their firing arc have their score multiplied by 0.5 — they
    contribute positively for being at favorable distance but at reduced value
    since they can't fire this turn.
    """
    # Compute bearing once if facing info is available
    bearing = None
    if (unit_facing is not None and unit_x is not None and unit_y is not None
            and target_x is not None and target_y is not None):
        bearing = (board.hex_bearing(unit_x, unit_y, target_x, target_y)
                   if board else hex_bearing(unit_x, unit_y, target_x, target_y))

    total_score = 0.0
    total_damage = 0.0
    for w in unit.get("weapons", []):
        if weapon_unusable(w, unit):
            continue
        damage = w.get("damage", 0)
        if damage <= 0:
            continue
        min_range = w.get("min_range", 0)
        short = w.get("short_range", 0)
        medium = w.get("medium_range", 0)
        long = w.get("long_range", 0)

        if distance < min_range:
            score = -0.5
        elif distance <= short:
            score = 1.0
        elif distance <= medium:
            score = 0.5
        elif distance <= long:
            score = 0.0
        else:
            score = -0.5

        # Apply out-of-arc penalty (twist-aware: assumes optimal torso twist)
        if bearing is not None:
            weapon_loc = w.get("location", 1)  # default CT (always in forward arc)
            if not in_firing_arc_with_twist(unit_facing, weapon_loc, bearing):
                score *= 0.5

        total_score += score * damage
        total_damage += damage

    if total_damage == 0:
        return 0.0
    return total_score / total_damage


class RangeAdvantageReward(RewardFunction):
    """Reward for positioning at favorable weapon ranges relative to opponent.

    Computes the difference in range quality between the RL unit and enemy unit.
    Positive when RL's weapons are more effective at the current distance than
    the enemy's weapons.
    """

    def __init__(self, scale: float = 1.0, absolute_weight: float = 0.3):
        self.scale = scale
        self.absolute_weight = absolute_weight
        self._rl_owner: int = -1

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        units = curr_obs.get("units", [])
        if not units:
            return 0.0

        rl_unit = None
        enemy_units = []
        for u in units:
            if u.get("destroyed", False):
                continue
            if u["owner"] == self._rl_owner:
                rl_unit = u
            else:
                enemy_units.append(u)

        if rl_unit is None or not enemy_units:
            return 0.0

        # Skip if RL unit is undeployed
        if rl_unit.get("x", -1) == -1:
            return 0.0

        rl_x, rl_y = rl_unit["x"], rl_unit["y"]

        # Find closest alive enemy
        best_enemy = None
        best_dist = float("inf")
        for eu in enemy_units:
            if eu.get("x", -1) < 0:
                continue
            d = (board.hex_distance(rl_x, rl_y, eu["x"], eu["y"])
                 if board else hex_distance(rl_x, rl_y, eu["x"], eu["y"]))
            if d < best_dist:
                best_dist = d
                best_enemy = eu
        if best_enemy is None:
            return 0.0

        enemy_unit = best_enemy

        # Use post-movement enemy position if available. These lists are
        # indexed by opp_units creation order; match by entity_id.
        pm_ex_list = curr_obs.get("prev_round_enemy_x", [-1])
        pm_ey_list = curr_obs.get("prev_round_enemy_y", [-1])
        pm_facing_list = curr_obs.get("prev_round_enemy_facing", [-1])
        pm_eid_list = curr_obs.get("prev_round_enemy_id", [])
        # Handle both old scalar and new list formats
        if not isinstance(pm_ex_list, list):
            pm_ex_list = [pm_ex_list]
            pm_ey_list = [pm_ey_list]
            pm_facing_list = [pm_facing_list]

        ex, ey = enemy_unit["x"], enemy_unit["y"]
        enemy_facing = enemy_unit.get("facing")
        target_eid = enemy_unit.get("id")

        # Match by entity_id when available, fall back to first valid entry
        matched = False
        if target_eid is not None and pm_eid_list:
            for i, eid in enumerate(pm_eid_list):
                if eid == target_eid and i < len(pm_ex_list):
                    if pm_ex_list[i] >= 0 and pm_ey_list[i] >= 0:
                        ex, ey = pm_ex_list[i], pm_ey_list[i]
                        if pm_facing_list[i] >= 0:
                            enemy_facing = pm_facing_list[i]
                        matched = True
                    break
        if not matched:
            for i in range(len(pm_ex_list)):
                if pm_ex_list[i] >= 0 and pm_ey_list[i] >= 0:
                    ex, ey = pm_ex_list[i], pm_ey_list[i]
                    if pm_facing_list[i] >= 0:
                        enemy_facing = pm_facing_list[i]
                    break

        rl_facing = rl_unit.get("facing")

        dist = (board.hex_distance(rl_x, rl_y, ex, ey)
                if board else hex_distance(rl_x, rl_y, ex, ey))

        rl_quality = range_quality(
            rl_unit, dist,
            target_x=ex, target_y=ey,
            unit_x=rl_x, unit_y=rl_y,
            unit_facing=rl_facing,
            board=board,
        )
        enemy_quality = range_quality(
            enemy_unit, dist,
            target_x=rl_x, target_y=rl_y,
            unit_x=ex, unit_y=ey,
            unit_facing=enemy_facing,
            board=board,
        )
        differential = rl_quality - enemy_quality
        aw = self.absolute_weight
        blended = aw * rl_quality + (1 - aw) * differential
        return self.scale * blended

    def reset(self) -> None:
        self._rl_owner = -1

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


def cover_value(board_hexes: list[dict], x: int, y: int) -> float:
    """Return cover value for the hex at (x, y).

    Heavy Woods = 2.0 (+2 to-hit), Light Woods = 1.0 (+1 to-hit), else 0.0.
    """
    for h in board_hexes:
        if h.get("x") == x and h.get("y") == y:
            terrain = h.get("terrain", "")
            if "Heavy Woods" in terrain:
                return 2.0
            if "Light Woods" in terrain:
                return 1.0
            return 0.0
    return 0.0


class CoverReward(RewardFunction):
    """Reward for positioning in terrain that provides defensive cover.

    Returns the cover value of the RL unit's hex only — the agent can't
    control where the enemy stands, so enemy cover is not subtracted.
    """

    def __init__(self, scale: float = 1.0, requires_los: bool = False):
        self.scale = scale
        # requires_los: pay only while an enemy has line of sight to the RL
        # unit (``has_los_current`` in the observation).  Without it the
        # reward is collectable every round from a woods hex nobody can see,
        # which out-earns the draw penalty on boards where the opponent can
        # be avoided (docs/experiments/2026-11-16-downtown-draw-cause.md).
        self.requires_los = requires_los
        self._rl_owner: int = -1

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        units = curr_obs.get("units", [])
        if not units:
            return 0.0

        if self.requires_los and not curr_obs.get("has_los_current", False):
            return 0.0

        rl_unit = None
        for u in units:
            if u.get("destroyed", False):
                continue
            if u["owner"] == self._rl_owner:
                rl_unit = u

        if rl_unit is None:
            return 0.0

        # Skip if undeployed
        if rl_unit.get("x", -1) == -1:
            return 0.0

        board_hexes = curr_obs.get("board", {}).get("hexes", [])
        rl_cover = cover_value(board_hexes, rl_unit["x"], rl_unit["y"])
        return self.scale * rl_cover

    def reset(self) -> None:
        self._rl_owner = -1

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


def _get_prone_status(units: list[dict], owner_id: int) -> bool | None:
    """Return prone status for the first non-destroyed unit belonging to owner.

    Returns None if no matching unit found.
    """
    for u in units:
        if u["owner"] == owner_id and not u.get("destroyed", False):
            return bool(u.get("prone", False))
    return None


class PronePenaltyReward(RewardFunction):
    """Penalty when the RL unit involuntarily falls prone.

    All not-prone → prone transitions are involuntary (failed PSR from damage,
    terrain, etc.) since the Java-side legal move enumeration never includes
    "go prone" as a deliberate action.
    """

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self._rl_owner: int = -1
        self._prev_prone: bool | None = None

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        units = curr_obs.get("units", [])
        if not units:
            return 0.0

        curr_prone = _get_prone_status(units, self._rl_owner)
        if curr_prone is None:
            return 0.0

        prev_prone = self._prev_prone
        self._prev_prone = curr_prone

        if prev_prone is None:
            # First observation — no transition to judge
            return 0.0

        if not prev_prone and curr_prone:
            # Fell prone — penalty
            return -1.0 * self.scale

        return 0.0

    def reset(self) -> None:
        self._rl_owner = -1
        self._prev_prone = None

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


_2D6_HIT_PROB: dict[int, float] = {
    2: 1.0, 3: 35 / 36, 4: 33 / 36, 5: 30 / 36, 6: 26 / 36,
    7: 21 / 36, 8: 15 / 36, 9: 10 / 36, 10: 6 / 36, 11: 3 / 36, 12: 1 / 36,
}


def hit_probability(tn: int) -> float:
    """Probability of rolling >= tn on 2d6."""
    if tn <= 2:
        return 1.0
    if tn >= 13:
        return 0.0
    return _2D6_HIT_PROB.get(tn, 0.0)


def _build_damage_lookup(
    units: list[dict], owner_id: int, entity_id: int | None = None,
) -> dict[tuple[str, int], list[int]]:
    """Build {(weapon_name, location): [damage, ...]} for a unit's weapons.

    When *entity_id* is provided, match by ``u["id"]`` (exact unit).
    Otherwise fall back to matching by *owner_id* (first unit with that owner).
    """
    for u in units:
        if entity_id is not None:
            if u.get("id") != entity_id:
                continue
        elif u.get("owner") != owner_id:
            continue
        lookup: dict[tuple[str, int], list[int]] = {}
        for w in u.get("weapons", []):
            key = (w.get("name", ""), w.get("location", -1))
            lookup.setdefault(key, []).append(w.get("damage", 0))
        return lookup
    return {}


class ExpectedDamageReward(RewardFunction):
    """Reward based on expected damage (P(hit) * weapon_damage) from firing report.

    Uses the firing_report data (to-hit TNs for all weapons) to compute the
    expected damage each side would deal, smoothing out dice variance. This
    rewards positioning quality rather than stochastic hit/miss outcomes.

    Hit-location agnostic: uses total weapon damage without per-location weighting.
    """

    def __init__(self, scale: float = 1.0, normalizer: float = 20.0):
        self.scale = scale
        # normalizer keeps reward in a [-1, 1]-ish range by dividing by a
        # rough estimate of typical per-step expected damage (firing + melee)
        # for Trebuchet-class loadouts.  Not derived analytically — just a
        # tuning constant that works well in practice.
        self.normalizer = normalizer
        self._rl_owner: int = -1

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        if terminated and not curr_obs.get("units"):
            return 0.0

        firing_report = curr_obs.get("firing_report")
        if not firing_report:
            return 0.0

        # Resolve keys for dual-bot mode
        rl_ek, rl_wk, opp_ek, opp_wk = self._resolve_keys(firing_report)

        units = curr_obs.get("units", [])

        # RL side: single entity, flat weapon list
        rl_entity = firing_report.get(rl_ek, {})
        rl_expected = self._calc_expected_damage(
            firing_report.get(rl_wk, []),
            rl_entity,
            units,
            entity_id=rl_entity.get("entity_id"),
        )

        # Opponent side: detect multi-opponent (list-of-lists) format
        opp_weapons_raw = firing_report.get(opp_wk, [])
        opp_entities = (
            firing_report.get("opp_entities") if opp_ek == "opp_entity" else None
        )

        if (
            opp_entities is not None
            and opp_weapons_raw
            and isinstance(opp_weapons_raw[0], list)
        ):
            # 1vN: sum expected damage from each opponent
            opp_expected = 0.0
            for i, opp_ent in enumerate(opp_entities):
                weapons_i = opp_weapons_raw[i] if i < len(opp_weapons_raw) else []
                opp_expected += self._calc_expected_damage(
                    weapons_i, opp_ent, units,
                    entity_id=opp_ent.get("entity_id"),
                )
        else:
            # Flat format (Java backend / 1v1 sim backward-compat)
            opp_entity = firing_report.get(opp_ek, {})
            opp_expected = self._calc_expected_damage(
                opp_weapons_raw, opp_entity, units,
                entity_id=opp_entity.get("entity_id"),
            )

        # Add melee expected damage (opponents → RL unit)
        opp_melee = firing_report.get("opp_melee_expected")
        if opp_melee:
            melee_total = sum(opp_melee)
            if rl_ek == "rl_entity":
                # Normal: melee adds to opponent's expected damage
                opp_expected += melee_total
            else:
                # Keys swapped (dual-bot): melee adds to RL's expected damage
                rl_expected += melee_total

        return self.scale * (rl_expected - opp_expected) / self.normalizer

    def _resolve_keys(
        self, firing_report: dict,
    ) -> tuple[str, str, str, str]:
        """Return (rl_entity_key, rl_weapons_key, opp_entity_key, opp_weapons_key)."""
        rl_entity = firing_report.get("rl_entity")
        fr_rl_owner = rl_entity.get("owner") if rl_entity else None
        if fr_rl_owner is not None and fr_rl_owner != self._rl_owner:
            return "opp_entity", "opp_weapons", "rl_entity", "rl_weapons"
        return "rl_entity", "rl_weapons", "opp_entity", "opp_weapons"

    def _calc_expected_damage(
        self,
        fr_weapons: list[dict],
        fr_entity: dict,
        units: list[dict],
        entity_id: int | None = None,
    ) -> float:
        """Sum P(hit) * damage for all fireable weapons."""
        if not fr_weapons or not fr_entity:
            return 0.0

        entity_owner = fr_entity.get("owner")
        if entity_owner is None:
            return 0.0

        damage_lookup = _build_damage_lookup(units, entity_owner, entity_id=entity_id)
        consumed: dict[tuple[str, int], int] = {}

        total = 0.0
        for fw in fr_weapons:
            if not fw.get("can_fire", False) or fw.get("impossible", False):
                continue

            tn = fw.get("to_hit_value")
            if tn is None:
                continue

            p_hit = hit_probability(tn)
            if p_hit <= 0:
                continue

            key = (fw.get("weapon_name", ""), fw.get("location", -1))
            damages = damage_lookup.get(key, [])
            idx = consumed.get(key, 0)
            if idx < len(damages):
                damage = damages[idx]
                consumed[key] = idx + 1
            else:
                damage = 0

            total += p_hit * damage

        return total

    def reset(self) -> None:
        self._rl_owner = -1

    def set_rl_owner(self, owner_id: int) -> None:
        self._rl_owner = owner_id


class PotentialShapingReward(RewardFunction):
    """Convert a per-step state-score reward into potential-based shaping.

    The wrapped reward must be a pure function of the current observation —
    a potential Φ(s) — as RangeAdvantageReward and CoverReward are. Instead
    of paying Φ(s') every step (which rewards *holding* a good position, so a
    long game at favorable range out-earns a fast kill), this emits

        γ·Φ(s') − Φ(s)

    which rewards only *improving* position and, with the terminal potential
    defined as 0, provably leaves the optimal policy unchanged (Ng et al.
    1999). γ must match the training discount for the invariance guarantee.

    Truncation is treated like termination (Φ := 0), consistent with
    WinLossReward scoring truncated games as draws.
    """

    def __init__(self, inner: RewardFunction, gamma: float):
        self.inner = inner
        self.gamma = gamma
        self._prev_phi: float | None = None

    @property
    def name(self) -> str:
        """Distinct per-component log key, e.g. 'PotentialCoverReward'."""
        return "Potential" + type(self.inner).__name__

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        if self._prev_phi is None:
            # First step of the episode: prev_obs is the reset observation,
            # and the inner reward only reads curr_obs, so evaluating it with
            # curr_obs=prev_obs yields Φ(s0).
            self._prev_phi = self.inner.compute(prev_obs, prev_obs, False,
                                                board=board)

        if terminated or curr_obs.get("truncated", False):
            curr_phi = 0.0
        else:
            curr_phi = self.inner.compute(prev_obs, curr_obs, terminated,
                                          board=board)

        shaped = self.gamma * curr_phi - self._prev_phi
        self._prev_phi = curr_phi
        return shaped

    def reset(self) -> None:
        self.inner.reset()
        self._prev_phi = None

    def set_rl_owner(self, owner_id: int) -> None:
        if hasattr(self.inner, "set_rl_owner"):
            self.inner.set_rl_owner(owner_id)


def _component_name(fn: RewardFunction) -> str:
    """Log key for a composite component (wrappers override via .name)."""
    return getattr(fn, "name", type(fn).__name__)


class CompositeReward(RewardFunction):
    """Weighted sum of multiple reward functions."""

    def __init__(self, components: list[tuple[RewardFunction, float]] | None = None):
        if components is None:
            components = [
                (DamageDeltaReward(normalizer=20.0), 1.0),
                (LocationDestructionReward(), 1.0),
                (RangeAdvantageReward(), 0.5),
                (CoverReward(), 0.05),
                (PronePenaltyReward(), 0.5),
                (WinLossReward(), 1.0),
            ]
        self.components = components
        self.last_details: list[tuple[str, float, float]] = []
        # Running per-episode sum of each component's *weighted* contribution,
        # keyed by component class name.  Summing the values reproduces the
        # episodic return, so this decomposes "how much of the return came
        # from shaping vs. the win/loss term".  Cleared on reset().
        self.component_names: list[str] = [_component_name(fn) for fn, _ in components]
        self.episode_totals: dict[str, float] = {n: 0.0 for n in self.component_names}
        # Multiplier applied to every non-terminal (non-WinLoss) weight.  The
        # trainer lowers it over training for the shaping anneal
        # (``shaping_anneal_start``); 1.0 = the configured weights as-is.
        self.shaping_scale: float = 1.0
        # Components the anneal leaves alone: the WinLoss term, and any
        # component that says so (``annealed = False``: the no-contact cost
        # unless ``no_contact_anneal``).
        self._is_terminal: list[bool] = [
            isinstance(fn, WinLossReward) or not getattr(fn, "annealed", True)
            for fn, _ in components]
        # Extra multiplier per component name, on top of the shaping scale
        # (trainer-driven: the no-contact cost's own fade, no_contact_fade_*).
        # Empty = every weight as configured.
        self.component_scale: dict[str, float] = {}

    def set_shaping_scale(self, scale: float) -> None:
        self.shaping_scale = float(scale)

    def set_component_scale(self, name: str, scale: float) -> None:
        """Multiply component *name*'s weight by *scale* (KeyError if absent)."""
        if name not in self.component_names:
            raise KeyError(f"no reward component {name!r} (have {self.component_names})")
        self.component_scale[name] = float(scale)

    def compute(self, prev_obs: dict, curr_obs: dict, terminated: bool,
                board=None) -> float:
        self.last_details = []
        total = 0.0
        for (fn, weight), is_terminal in zip(self.components, self._is_terminal):
            raw = fn.compute(prev_obs, curr_obs, terminated, board=board)
            if not is_terminal:
                weight = weight * self.shaping_scale
            name = _component_name(fn)
            if name in self.component_scale:
                weight = weight * self.component_scale[name]
            weighted = weight * raw
            self.last_details.append((name, raw, weighted))
            self.episode_totals[name] += weighted
            total += weighted
        return total

    def reset(self) -> None:
        for fn, _ in self.components:
            fn.reset()
        self.last_details = []
        self.episode_totals = {n: 0.0 for n in self.component_names}

    def set_rl_owner(self, owner_id: int) -> None:
        for fn, _ in self.components:
            if hasattr(fn, "set_rl_owner"):
                fn.set_rl_owner(owner_id)


def build_composite_reward(config) -> CompositeReward:
    """Build CompositeReward based on config.reward_mode."""
    draw_penalty = getattr(config, "draw_penalty", 0.5)
    wl_scale = getattr(config, "win_loss_scale", 1.0)
    # Scale the draw penalty with the win/loss term so a draw stays worth
    # -draw_penalty of a loss regardless of win_loss_scale.
    win_loss = WinLossReward(scale=wl_scale, draw_penalty=draw_penalty * wl_scale)

    # Positional "holding" rewards (pure functions of the current state) can
    # be converted to potential-based shaping γΦ(s')−Φ(s). DamageDelta /
    # ExpectedDamage / LocationDestruction are left as-is: they track real
    # per-step damage flows, not a held position.
    def _pos(fn: RewardFunction) -> RewardFunction:
        if getattr(config, "potential_shaping", False):
            return PotentialShapingReward(fn, gamma=getattr(config, "gamma", 0.99))
        return fn

    # Flat per-round cost; omitted entirely at 0 so the reward/ log keys of
    # existing runs are unchanged.
    # Sim only: the Java observation carries no has_los_current, so there the
    # reward keeps paying every round whatever the flag says.
    cover_los = (bool(getattr(config, "cover_requires_los", False))
                 and getattr(config, "backend", "sim") == "sim")
    time_cost = getattr(config, "time_cost", 0.0)
    tail: list[tuple[RewardFunction, float]] = []
    if time_cost > 0:
        tail.append((TimeCostReward(), time_cost))
    # Per-round cost charged only out of contact (sim only; config validation
    # refuses it on the Java backend); omitted at 0 like time_cost.
    no_contact_cost = getattr(config, "no_contact_cost", 0.0)
    if no_contact_cost > 0:
        tail.append((NoContactCostReward(
            definition=getattr(config, "no_contact_def", "los"),
            annealed=bool(getattr(config, "no_contact_anneal", False)),
            grace=int(getattr(config, "no_contact_grace", 0))), no_contact_cost))
    tail.append((win_loss, 1.0))

    if getattr(config, "reward_mode", "actual") == "expected":
        # Expected damage subsumes range advantage (TNs already encode range +
        # arc + movement + terrain), so RangeAdvantageReward is omitted.
        return CompositeReward([
            (ExpectedDamageReward(normalizer=20.0), 1.0),
            (LocationDestructionReward(), 1.0),
            (_pos(CoverReward(requires_los=cover_los)), 0.05),
            (PronePenaltyReward(), 0.5),
        ] + tail)

    return CompositeReward([
        (DamageDeltaReward(normalizer=20.0), 1.0),
        (LocationDestructionReward(), 1.0),
        (_pos(RangeAdvantageReward()), 0.5),
        (_pos(CoverReward(requires_los=cover_los)), 0.05),
        (PronePenaltyReward(), 0.5),
    ] + tail)


def no_contact_fade_scale(progress: float, fade_start: float, fade_end: float) -> float:
    """The no-contact cost's own weight multiplier at training *progress*
    (``no_contact_fade_start`` / ``_end``): 1.0 until *fade_start*, linear to
    0.0 at *fade_end*, 0.0 after.  ``fade_start >= 1.0`` = off (always 1.0)."""
    if fade_start >= 1.0 or progress <= fade_start:
        return 1.0
    if progress >= fade_end:
        return 0.0
    return float(1.0 - (progress - fade_start) / (fade_end - fade_start))


def shaping_anneal_scale(progress: float, anneal_start: float) -> float:
    """Shaping-weight multiplier at training *progress* (0..1 fraction done).

    1.0 until *anneal_start*, then linear to 0.0 at progress 1.0.
    ``anneal_start >= 1.0`` disables the anneal (always 1.0).
    """
    if anneal_start >= 1.0 or progress <= anneal_start:
        return 1.0
    span = 1.0 - anneal_start
    return float(min(1.0, max(0.0, 1.0 - (progress - anneal_start) / span)))
