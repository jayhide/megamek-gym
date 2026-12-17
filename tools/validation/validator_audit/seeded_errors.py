"""Seeded sim errors of the validator audit (T-933, docs/experiments/2026-12-17-validator-audit.md):
one-line errors in megamek_gym/sim behind the VAUDIT_MUT environment variable, one or two per rule
area, to measure which tests catch each. Apply to a scratch worktree only, never to the main tree:

    python tools/validation/validator_audit/seeded_errors.py <worktree>
    VAUDIT_MUT=<name> pytest ...      # one error on; unset: the sim unchanged

Every edit asserts the exact source text it replaces, so a sim change that moves a line fails
loudly here instead of seeding nothing; re-anchor the edit then. The names are the strings
compared with MUT below; run_seeded.sh runs a list of them through the suites.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("worktree", help="a scratch worktree of megamek-gym (its megamek_gym/sim is edited)")
sim = Path(ap.parse_args().worktree) / "megamek_gym" / "sim"
(sim / "_vmut.py").write_text('import os\nMUT = os.environ.get("VAUDIT_MUT", "")\n')


def sub(fn, old, new, count=1):
    p = sim / fn
    s = p.read_text()
    n = s.count(old)
    assert n == count, (fn, old, n)
    s = s.replace(old, new)
    if "from megamek_gym.sim._vmut import MUT" not in s:
        lines = s.split("\n")
        for i, line in enumerate(lines):
            if (line.startswith("import ") or line.startswith("from ")) and "__future__" not in line:
                lines.insert(i, "from megamek_gym.sim._vmut import MUT")
                break
        s = "\n".join(lines)
    p.write_text(s)


# --- first round (the audit) ---
# to-hit: a prone target adjacent -1 instead of -2
sub("firing.py", "tn -= 2  # Easier to hit prone target adjacent",
    "tn -= (1 if MUT == 'tohit_prone' else 2)  # Easier to hit prone target adjacent")
# to-hit: TMM bracket 5-6 -> 6 hexes gives +3
sub("firing.py", "    elif hexes_moved <= 6:\n        tmm = 2",
    "    elif hexes_moved <= (5 if MUT == 'tohit_tmm' else 6):\n        tmm = 2")
# to-hit: heat gunnery modifier starts at 9
sub("unit.py", "return sum(self.heat >= h for h in (8, 13, 17, 24))",
    "return sum(self.heat >= h for h in ((9 if MUT == 'tohit_heat' else 8), 13, 17, 24))")
# damage transfer: a destroyed right arm passes damage to the CT
sub("firing.py", "            inward = TRANSFER_TABLE.get(current_loc)\n            if ammo_explosion",
    "            inward = TRANSFER_TABLE.get(current_loc)\n            if MUT == 'dmg_transfer' and current_loc == Location.RA:\n                inward = Location.CT\n            if ammo_explosion")
# crits: a 10 gives 1 crit
sub("firing.py", "    elif roll <= 9:\n        num_crits = 1",
    "    elif roll <= (10 if MUT == 'crit_table' else 9):\n        num_crits = 1")
# heat: jump heat one less over 3 hexes
sub("heat.py", "heat = max(3, unit.moved_hexes)",
    "heat = max(3, unit.moved_hexes - (1 if MUT == 'heat_jump' else 0))")
# heat: dissipation (look below)
# PSR: 20-damage threshold at 22 (weapon fire)
sub("game_combat.py", "            if (unit.damage_this_phase >= 20\n                    and not unit.prone\n                    and not unit.destroyed):\n                # +1 however",
    "            if (unit.damage_this_phase >= (22 if MUT == 'psr_20dmg' else 20)\n                    and not unit.prone\n                    and not unit.destroyed):\n                # +1 however")
# ammo: last bin first
sub("unit.py", "        w = self.template.weapons[weapon_idx]\n        for i, ab in enumerate(self.template.ammo):",
    "        w = self.template.weapons[weapon_idx]\n        _bins = list(enumerate(self.template.ammo))\n        for i, ab in (reversed(_bins) if MUT == 'ammo_bin' else _bins):")
# movement: heat MP reduction heat // 6
sub("unit.py", "        mp -= self.heat // 5\n", "        mp -= self.heat // (6 if MUT == 'move_heatmp' else 5)\n")
# LOS: woods block at 4 instead of 3
sub("los.py", "        if blocked or light + 2 * heavy > 2:\n            return _IMPOSSIBLE",
    "        if blocked or light + 2 * heavy > (3 if MUT == 'los_woods' else 2):\n            return _IMPOSSIBLE")
sub("los.py", "if self.blocked or self.levels > 2 or self.light + 2 * self.heavy > 2:",
    "if self.blocked or self.levels > 2 or self.light + 2 * self.heavy > (3 if MUT == 'los_woods' else 2):")
sub("los.py", "return not self.blocked and self.light + 2 * self.heavy < 3 and self.levels <= 2",
    "return not self.blocked and self.light + 2 * self.heavy < (4 if MUT == 'los_woods' else 3) and self.levels <= 2")
# physical: punch damage floor
sub("melee.py", "    damage = math.ceil(attacker.template.tonnage / 10)\n    if attacker.upper_arm",
    "    damage = (math.floor if MUT == 'phys_punch' else math.ceil)(attacker.template.tonnage / 10)\n    if attacker.upper_arm")
# deployment: centre row rounded up
sub("deploy.py", "    cx, cy = width // 2, height // 2\n    rl_facing",
    "    cx, cy = width // 2, ((height + 1) // 2 if MUT == 'deploy_facing' else height // 2)\n    rl_facing")
# initiative: ties not rerolled, RL first
sub("game.py", "            if rl_roll != opp_roll:\n                self.rl_moves_first = rl_roll < opp_roll",
    "            if rl_roll != opp_roll or MUT == 'init_tie':\n                self.rl_moves_first = rl_roll < opp_roll if rl_roll != opp_roll else False")
# --- second round (T-931 run) ---
# heat (first round, hand-edited there): a destroyed / breached sink still sinks
sub("heat.py", "    sinks = unit.heat_capacity + water_heat_bonus\n",
    "    sinks = unit.heat_capacity + water_heat_bonus\n    if MUT == 'heat_sinkhit':\n        sinks = unit.template.heat_sinks * unit.template.heat_sink_capacity + water_heat_bonus\n")
# to-hit 2: medium bracket ends one hex early (boundary)
sub("firing.py", "    if dist <= weapon.short_range:\n        tn += 0\n    elif dist <= weapon.medium_range:",
    "    if dist <= weapon.short_range:\n        tn += 0\n    elif dist < weapon.medium_range + (0 if MUT == 'tohit_medium' else 1):")
# damage 2: a rear hit on a side torso lands on the front armour
sub("firing.py", "        if rear and current_loc in (Location.CT, Location.RT, Location.LT):\n            armor_idx = 1",
    "        if rear and current_loc in ((Location.CT,) if MUT == 'dmg_rear_side' else (Location.CT, Location.RT, Location.LT)):\n            armor_idx = 1")
# crits 2: a through-armour critical crosses a location lost this phase
sub("firing.py", "            if current_loc in target.locs_lost_this_phase:\n                crits = 0",
    "            if current_loc in target.locs_lost_this_phase and MUT != 'crit_tac_carry':\n                crits = 0")
# heat 2: shutdown avoided only above the target number (boundary)
sub("heat.py", "        roll = d6(2, r)\n        if roll < tn:\n            if shutdown_psr",
    "        roll = d6(2, r)\n        if roll < tn + (1 if MUT == 'heat_shutdown_tn' else 0):\n            if shutdown_psr")
# ammo 2: heat explosion picks the bin with the most total damage first
sub("heat.py", "            worst = max(bins, key=lambda i: (\n                _ammo_explosion_damage(unit, i),\n                unit.ammo_remaining[i] * _ammo_explosion_damage(unit, i)))",
    "            worst = max(bins, key=lambda i: (\n                _ammo_explosion_damage(unit, i),\n                unit.ammo_remaining[i] * _ammo_explosion_damage(unit, i))[::(-1 if MUT == 'ammo_heat_pick' else 1)])")
# PSR 2: a fall's side table mirrored (1-2 left, 4-5 right)
sub("game_psr.py", "        side = (\"front\", \"right\", \"right\", \"rear\", \"left\", \"left\")[offset]",
    "        side = ((\"front\", \"left\", \"left\", \"rear\", \"right\", \"right\") if MUT == 'psr_fall_side' else (\"front\", \"right\", \"right\", \"rear\", \"left\", \"left\"))[offset]")
# movement 2: run MP rounded down
sub("unit.py", "        return int(self.walk_mp * 1.5) + (self.walk_mp % 2)  # ceil(walk * 1.5)",
    "        return int(self.walk_mp * 1.5) + (0 if MUT == 'move_runmp' else self.walk_mp % 2)  # ceil(walk * 1.5)")
# LOS 2: an intervening hex as high as the taller unit blocks (boundary), both paths
sub("los.py", "    if (hex_elev > max_unit_height or\n",
    "    if (hex_elev > max_unit_height - (1 if MUT == 'los_height' else 0) or\n")
sub("los.py", "    if total_el > max_h or (total_el > a_abs and a_adj)",
    "    if total_el > max_h - (1 if MUT == 'los_height' else 0) or (total_el > a_abs and a_adj)")
# physical 2: kick halved only for the kicking leg's actuators
sub("melee.py", "    for leg in (0, 1):      # getLegLocs: Mek.LOC_RIGHT_LEG, LOC_LEFT_LEG",
    "    for leg in ((leg_idx,) if MUT == 'phys_kick_leg' else (0, 1)):      # getLegLocs: Mek.LOC_RIGHT_LEG, LOC_LEFT_LEG")
# deployment 2: the high deployment roll deploys first (sign)
sub("game.py", "                self.deploy_initiative = {\"rl_roll\": rl_roll, \"opp_roll\": opp_roll}\n                return rl_roll < opp_roll",
    "                self.deploy_initiative = {\"rl_roll\": rl_roll, \"opp_roll\": opp_roll}\n                return (rl_roll > opp_roll) if MUT == 'deploy_order' else (rl_roll < opp_roll)")
# initiative 2: the opponent's roll drawn first (order of two rolls)
sub("game.py", "            rl_roll = d6(2, self.rng)\n            opp_roll = d6(2, self.rng)\n            if rl_roll != opp_roll or MUT == 'init_tie':",
    "            rl_roll = d6(2, self.rng)\n            opp_roll = d6(2, self.rng)\n            if MUT == 'init_order':\n                rl_roll, opp_roll = opp_roll, rl_roll\n            if rl_roll != opp_roll or MUT == 'init_tie':")
print("seeded errors applied")
