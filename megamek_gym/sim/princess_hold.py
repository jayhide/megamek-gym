"""Princess's position-hold credit (upstream, T-331 ported 2026-12-16).

Java ``BasicPathRanker.calculatePositionHoldMod`` (megamek ``39282d3e55``,
BasicPathRanker.java:2400-2437): a path that moves no hex, ending within
``THREAT_CONTACT_RANGE`` (15) of the closest enemy, earns

    min(cap x min(quality, turnOfAdvance) + 5, turnOfAdvance)

where quality = P(success) x her maximum damage estimate x the heat-sink
sustain boost - the damage she expects to take (the bravery term's inputs
without the bravery weight), credited only when quality > 0;
turnOfAdvance = 15 x hyper-aggression (37.5 at the default 2.5); cap 0.8 when
her force's posture is DEFEND, 0.4 under ATTACK (:190-191, 2424-2426; the
posture is ``princess_posture``'s, ``score_move_parts``' *defend*); 5 is
``ESTIMATE_NOISE_MARGIN`` (:181). Not for a withdrawing unit (forced
withdrawal is off in the sim and the harness, she never falls back) nor an
airborne aero (none in the sim).

The heat-sink sustain boost (``heatSinkSustainBoost``, :2447-2476): 1 unless
the end hex holds water (``HexProperties.heatSink``: depth >= 1,
HexPropertiesMap.java:124, 136), else the ratio of her sustained damage at
range max(1, distance) standing in water to dry (``DamageProfile``,
DamageProfile.java), when the water one is larger and the dry one > 0.
"""
from __future__ import annotations

from megamek_gym.reward import weapon_unusable
from megamek_gym.sim.princess_posture import THREAT_CONTACT_RANGE
from megamek_gym.sim.unit import CLUSTER_HITS

# BasicPathRanker.java:160, 181, 190-191
TEMPO_REFERENCE_MP = 15.0
ESTIMATE_NOISE_MARGIN = 5.0
HOLD_CREDIT_ATTACK_CAP_FACTOR = 0.4
HOLD_CREDIT_DEFEND_CAP_FACTOR = 0.8

# DamageProfile.java: bracket modifiers, the 2d6 weights of expectedClusterHits
_BRACKET_MOD = {"short": 0, "medium": 2, "long": 4}
_TWO_D6_WEIGHTS = (1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1)
# The AMS (ISAMS / CLAMS): damage 2, heat 1, ranges 0 / 1 / 1 / 1
# (ISAMS.java:63-70, CLAMS.java:65-72); in the sim's equipment, not its weapons
_AMS = {"damage": 2, "heat": 1, "min_range": 0, "short_range": 1, "medium_range": 1, "long_range": 1}


def _odds_above(n: int) -> float:
    from megamek_gym.sim.princess import odds_above
    return odds_above(n)


def expected_cluster_hits(rack: int) -> float:
    """``DamageProfile.expectedClusterHits`` (DamageProfile.java, a rack with a
    cluster-table row): the 2d6-weighted mean of the row / 36."""
    if rack <= 1:
        return float(max(0, rack))
    row = CLUSTER_HITS[rack]
    total = 0.0
    for w, hits in zip(_TWO_D6_WEIGHTS, row):
        total += w * hits
    return total / 36.0


def _weapon_at_range(w: dict, rng: int, gunnery: int) -> tuple[float, int] | None:
    """``WeaponContribution.resolve`` (DamageProfile.java) without extreme
    range: (expected damage, heat), None out of range or without damage."""
    if rng > w["long_range"]:
        return None                          # RangeType: beyond long -> RANGE_OUT
    if rng > w["medium_range"]:
        bracket = "long"
    elif rng > w["short_range"]:
        bracket = "medium"
    else:
        bracket = "short"                    # RANGE_SHORT / RANGE_MINIMUM: mod 0
    mn = w["min_range"]
    min_mod = (mn - rng + 1) if rng <= mn else 0
    p = _odds_above(gunnery + _BRACKET_MOD[bracket] + min_mod) / 100.0
    if w.get("cluster_size"):
        # DAMAGE_BY_CLUSTER_TABLE: expected hits x damage per shot x P
        return expected_cluster_hits(w["cluster_size"]) * w["per_missile"] * p, w["heat"]
    if w.get("damage_short", 0) > 0:         # variable damage (Snub-Nose PPC): getDamage(range)
        base = (w["damage_short"] if rng <= w["short_range"]
                else w["damage_medium"] if rng <= w["medium_range"] else w["damage_long"])
    else:
        base = w["damage"]
    if base <= 0:
        return None
    return base * p, w["heat"]


def _profile_weapons(unit_obs: dict) -> list[dict]:
    """``DamageProfile.of``'s weapon list: not crippled (destroyed, breached,
    missing), an ammo weapon with shots left; the AMS last."""
    out = [w for w in unit_obs.get("weapons", [])
           if not weapon_unusable(w, unit_obs) and not w.get("out_of_ammo", False)]
    if unit_obs.get("ams_ready") and unit_obs.get("ams_ammo"):
        out.append(_AMS)
    return out


def sustained_damage(unit_obs: dict, rng: int, heat_capacity: int) -> float:
    """``DamageProfile.sustainedDamage(range)``: ``bestSustainedDamage`` over
    the weapons in range, best damage per heat first (a stable sort; heat 0
    first, always fired), each fired while its heat fits the budget. A range
    beyond the longest weapon reads 0 (``curveValue``)."""
    gunnery = unit_obs["gunnery"]
    weapons = _profile_weapons(unit_obs)
    max_range = max((w["long_range"] for w in weapons), default=0)
    if rng < 0 or rng > max_range:
        return 0.0
    rng = max(rng, 1)                        # curve[0] = curve[1]
    firing = [r for r in (_weapon_at_range(w, rng, gunnery) for w in weapons) if r is not None]
    firing.sort(key=lambda r: -(float("inf") if r[1] <= 0 else r[0] / r[1]))
    sustained, budget = 0.0, heat_capacity
    for dmg, heat in firing:
        if heat <= 0:
            sustained += dmg
        elif heat <= budget:
            sustained += dmg
            budget -= heat
    return sustained


def water_heat_capacity(unit_obs: dict, board) -> int:
    """``Mek.getHeatCapacityWithWater`` where she stands (Mek.java:2428-2460):
    capacity + min(sinks underwater, 6); none on a bridge deck (elevation >=
    0), all when prone or in depth 2+, the leg sinks in depth 1."""
    x, y = unit_obs["x"], unit_obs["y"]
    cap = unit_obs["heat_capacity"]
    if board.on_bridge_deck(x, y):
        return cap
    depth = board.water_depth(x, y)
    if depth <= 0:
        return cap
    return cap + (unit_obs["water_bonus_deep"] if depth >= 2 else unit_obs["water_bonus_1"])


def heat_sink_sustain_boost(unit_obs: dict, board, x: int, y: int, dist: int) -> float:
    """``heatSinkSustainBoost`` (BasicPathRanker.java:2447-2476) for a path
    ending at (x, y) at distance *dist* from the closest enemy."""
    if board.water_depth(x, y) < 1:
        return 1.0
    rng = max(1, dist)
    dry = sustained_damage(unit_obs, rng, unit_obs["heat_capacity"])
    wet = sustained_damage(unit_obs, rng, water_heat_capacity(unit_obs, board))
    if dry <= 0 or wet <= dry:
        return 1.0
    return wet / dry


def position_hold_credit(move: dict, unit_obs: dict, board, dist: int, success_prob: float,
                         max_damage: float, expected_taken: float, defend: bool,
                         aggression: float) -> tuple[float, float, float | None]:
    """``calculatePositionHoldMod`` (BasicPathRanker.java:2400-2437):
    (credit, quality, boost); quality 0 and boost None where it exits early
    (a path that moves, beyond contact range), as Java's log records them."""
    if move.get("hexes_moved", 0) > 0 or dist > THREAT_CONTACT_RANGE:
        return 0.0, 0.0, None
    boost = heat_sink_sustain_boost(unit_obs, board, move["dest_x"], move["dest_y"], dist)
    quality = success_prob * max_damage * boost - expected_taken
    if quality <= 0:
        return 0.0, quality, boost
    cap = HOLD_CREDIT_DEFEND_CAP_FACTOR if defend else HOLD_CREDIT_ATTACK_CAP_FACTOR
    turn = TEMPO_REFERENCE_MP * aggression
    return min(cap * min(quality, turn) + ESTIMATE_NOISE_MARGIN, turn), quality, boost
