"""Combined hex map + transcript viewer for MegaMek RL games.

Plays a game, collects step-level board snapshots and round-level transcript
data (from save files), then generates a self-contained HTML file with the
hex map on the left and annotated transcript on the right.

Usage:
    # Random actions
    poetry run python game_viewer.py --megamek-dir ../megamek --config configs/default.yaml

    # Trained policy
    poetry run python game_viewer.py --megamek-dir ../megamek --config configs/default.yaml \
        --checkpoint runs/megamek-ppo__1__*/checkpoints/latest.pt --deterministic

    # With hex labels
    poetry run python game_viewer.py --megamek-dir ../megamek --show-coords --show-elevation
"""

import argparse
import copy
import dataclasses
import json
import re
import random
import time
from distutils.util import strtobool
from pathlib import Path

import gymnasium
import numpy as np

import megamek_gym  # noqa: F401 — registers the env
from megamek_gym.agent import load_agent, load_config_from_checkpoint, load_hierarchical_agent, load_spatial_agent, select_action, OUTCOME_MAP
from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import CompositeReward

from inspect_games import collect_saves, clear_saves
from transcript import (
    parse_save, get_round_reports, build_round_transcript, determine_end_condition,
)
from visualize_hex_map import (
    StepSnapshot, detect_walk_mp, render_all_svgs,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combined hex map + transcript viewer for MegaMek RL games"
    )
    # Game config
    parser.add_argument("--megamek-dir", type=str, default="../megamek")
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)

    # Policy
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to .pt checkpoint for trained policy")
    parser.add_argument("--deterministic", type=lambda x: bool(strtobool(x)),
                        default=False, nargs="?", const=True,
                        help="Use greedy action selection (only with --checkpoint)")

    # Hex rendering
    parser.add_argument("--hex-size", type=float, default=1.0)
    parser.add_argument("--show-coords", action="store_true")
    parser.add_argument("--show-elevation", action="store_true")
    parser.add_argument("--max-steps", type=int, default=80)

    # Sim mode
    parser.add_argument("--sim", action="store_true",
                        help="Use Python sim instead of Java bridge (no JVM required)")

    # Output
    parser.add_argument("--output", type=str, default="game_viewer.html")
    parser.add_argument("--no-open", action="store_true",
                        help="Don't open the result in a browser (for batch runs)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show damage details in transcript panel")

    return parser.parse_args()


def _select_hierarchical(agent, obs, action_mask, device, deterministic, is_random):
    """Select a (dest, facing) action for hierarchical action space.

    Returns a numpy array [dest_idx, facing].
    """
    import torch

    dest_mask = action_mask["dest_mask"]
    facing_mask = action_mask["facing_mask"]

    if is_random:
        valid_dests = np.where(dest_mask)[0]
        dest = np.random.choice(valid_dests) if len(valid_dests) > 0 else 0
        valid_facings = np.where(facing_mask[dest])[0]
        facing = np.random.choice(valid_facings) if len(valid_facings) > 0 else 0
        target_mask = action_mask.get("target_mask")
        if target_mask is not None:
            valid_targets = np.where(target_mask[dest])[0]
            target = np.random.choice(valid_targets) if len(valid_targets) > 0 else 0
            return np.array([dest, facing, target])
        return np.array([dest, facing])

    target_mask = action_mask.get("target_mask")

    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
    dm_t = torch.tensor(dest_mask, dtype=torch.bool).unsqueeze(0).to(device)
    fm_t = torch.tensor(facing_mask, dtype=torch.bool).unsqueeze(0).to(device)
    tm_t = torch.tensor(target_mask, dtype=torch.bool).unsqueeze(0).to(device) if target_mask is not None else None

    with torch.no_grad():
        if deterministic:
            from megamek_gym.agent import SpatialHierarchicalAgent
            if isinstance(agent, SpatialHierarchicalAgent):
                # Spatial agent: use CNN dest_head (1x1 conv) + facing_head
                base, board = agent._split_obs(obs_t)
                hex_features = agent.spatial_encoder(board)
                dest_logits = agent.dest_head(hex_features).view(-1, agent.n_hexes)
                dest_logits = dest_logits.masked_fill(~dm_t, -1e8)
                dest = dest_logits.argmax(dim=1)

                hex_y = dest // agent.board_w
                hex_x = dest % agent.board_w
                selected_hex_feats = hex_features[0, :, hex_y, hex_x].view(1, -1)
                facing_input = torch.cat([selected_hex_feats, base], dim=-1)
                facing_logits = agent.facing_head(facing_input)
                batch_fm = fm_t[torch.arange(1), dest]
                facing_logits = facing_logits.masked_fill(~batch_fm, -1e8)
                facing = facing_logits.argmax(dim=1)

                result = [dest.item(), facing.item()]

                # Target selection (if agent supports it)
                if agent.agent_firing and tm_t is not None:
                    facing_onehot = torch.nn.functional.one_hot(
                        facing, num_classes=6
                    ).float()
                    target_input = torch.cat(
                        [selected_hex_feats, base, facing_onehot], dim=-1
                    )
                    target_logits = agent.target_head(target_input)
                    batch_tm = tm_t[torch.arange(1), dest]
                    target_logits = target_logits.masked_fill(~batch_tm, -1e8)
                    target = target_logits.argmax(dim=1)
                    result.append(target.item())
            else:
                # HierarchicalAgent: use feature_net + dest_head (linear)
                from megamek_gym.observation import DEST_FEATURES
                features = agent.feature_net(obs_t)
                dest_logits = agent.dest_head(features)
                dest_logits = dest_logits.masked_fill(~dm_t, -1e8)
                dest = dest_logits.argmax(dim=1)

                off = agent.dest_block_offset
                dest_start = off + dest * DEST_FEATURES
                idx = dest_start.unsqueeze(1) + torch.arange(DEST_FEATURES, device=obs_t.device)
                dest_feats = obs_t.gather(1, idx)
                facing_input = torch.cat([features, dest_feats], dim=-1)
                facing_logits = agent.facing_head(facing_input)
                batch_fm = fm_t[torch.arange(1), dest]
                facing_logits = facing_logits.masked_fill(~batch_fm, -1e8)
                facing = facing_logits.argmax(dim=1)

                result = [dest.item(), facing.item()]

                if agent.agent_firing and tm_t is not None:
                    facing_onehot = torch.nn.functional.one_hot(
                        facing, num_classes=6
                    ).float()
                    target_input = torch.cat(
                        [features, dest_feats, facing_onehot], dim=-1
                    )
                    target_logits = agent.target_head(target_input)
                    batch_tm = tm_t[torch.arange(1), dest]
                    target_logits = target_logits.masked_fill(~batch_tm, -1e8)
                    target = target_logits.argmax(dim=1)
                    result.append(target.item())

            return np.array(result)
        else:
            action, _, _, _ = agent.get_action_and_value(
                obs_t, dm_t, fm_t, target_mask=tm_t)
            return action[0].cpu().numpy()


def play_game(env, agent, device, deterministic, max_steps, hierarchical=False):
    """Play one game, collecting step snapshots and step log simultaneously.

    Returns (snapshots, step_log, outcome, game_rounds).
    """
    snapshots = []
    step_log = []

    obs, info = env.reset()
    n_legal = info.get("n_legal_moves", 0)
    raw_obs = env.unwrapped._last_raw_obs
    episode_return = 0.0

    # Identify RL owner
    rl_owner_id = -1
    active_id = raw_obs.get("active_entity_id", -1)
    for u in raw_obs.get("units", []):
        if u.get("id") == active_id:
            rl_owner_id = u.get("owner", -1)
            break

    # Capture step-0 snapshot: RL's first decision point (after Princess
    # moved if she won initiative).  The true pre-movement starting state
    # is built later from the Round-1 save file.
    if raw_obs.get("legal_moves"):
        snapshots.append(StepSnapshot(
            step_idx=0,
            game_round=raw_obs.get("round", 0),
            phase=raw_obs.get("phase", ""),
            board=copy.deepcopy(raw_obs.get("board", {})),
            units=copy.deepcopy(raw_obs.get("units", [])),
            legal_moves=copy.deepcopy(raw_obs.get("legal_moves", [])),
            n_legal=n_legal,
            action_taken=-1,
            rl_owner_id=rl_owner_id,
        ))

    for step in range(1, max_steps + 1):
        if hierarchical:
            is_random = agent is None
            action = _select_hierarchical(agent, obs, info["action_mask"], device, deterministic, is_random)
        elif agent is not None:
            action = select_action(agent, obs, info["action_mask"], device, deterministic)
        else:
            action = np.random.randint(0, max(n_legal, 1))

        # Save pre-step state for final snapshot reconstruction
        prev_raw = env.unwrapped._last_raw_obs
        prev_legal = list(prev_raw.get("legal_moves", []))
        prev_units = copy.deepcopy(prev_raw.get("units", []))
        if env.unwrapped._use_cnn:
            prev_hex_map = dict(env.unwrapped._hex_move_lookup)
        elif hierarchical:
            # Java env uses _dest_facing_to_move_index, sim env uses _dest_lookup
            dm = getattr(env.unwrapped, '_dest_facing_to_move_index', None)
            if dm is None:
                dm = getattr(env.unwrapped, '_dest_lookup', {})
            prev_dest_map = dict(dm)

        obs, reward, terminated, truncated, info = env.step(action)
        n_legal = info.get("n_legal_moves", 0)
        episode_return += reward

        # Capture reward breakdown
        reward_fn = env.unwrapped.reward_fn
        reward_details = []
        if isinstance(reward_fn, CompositeReward):
            reward_details = list(reward_fn.last_details)

        step_log.append({
            "round": info.get("round", 0),
            "phase": info.get("phase", ""),
            "action": action.tolist() if hasattr(action, 'tolist') else int(action),
            "n_legal_moves": info.get("n_legal_moves", 0),
            "reward": reward,
            "reward_details": reward_details,
            "cumulative_return": episode_return,
            "early_termination": info.get("early_termination", 0),
            "java_crash": info.get("java_crash", 0),
        })

        if terminated or truncated:
            # Add final snapshot showing end-state positions (no reachable hexes)
            if snapshots:
                post_obs = env.unwrapped._last_raw_obs
                final_units = copy.deepcopy(post_obs.get("units", prev_units))
                snapshots.append(StepSnapshot(
                    step_idx=step,
                    game_round=snapshots[-1].game_round,
                    phase="FINISHED",
                    board=copy.deepcopy(snapshots[-1].board),
                    units=final_units,
                    legal_moves=[],
                    n_legal=0,
                    action_taken=-1,
                    rl_owner_id=rl_owner_id,
                ))

            status = "terminated" if terminated else "truncated"
            print(f"  Game ended ({status}) at step {step}")
            break

        raw_obs = env.unwrapped._last_raw_obs
        if raw_obs.get("legal_moves"):
            if rl_owner_id == -1:
                active_id = raw_obs.get("active_entity_id", -1)
                for u in raw_obs.get("units", []):
                    if u.get("id") == active_id:
                        rl_owner_id = u.get("owner", -1)
                        break

            snapshots.append(StepSnapshot(
                step_idx=step,
                game_round=raw_obs.get("round", 0),
                phase=raw_obs.get("phase", ""),
                board=copy.deepcopy(raw_obs.get("board", {})),
                units=copy.deepcopy(raw_obs.get("units", [])),
                legal_moves=copy.deepcopy(raw_obs.get("legal_moves", [])),
                n_legal=n_legal,
                action_taken=action,
                rl_owner_id=rl_owner_id,
            ))

        if hierarchical:
            n_dests = int(info["action_mask"]["dest_mask"].sum())
            print(f"  step {step}: n_dests={n_dests}")
        else:
            print(f"  step {step}: n_legal={n_legal}")

    outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "UNKNOWN")
    game_rounds = info.get("game_rounds", "?")
    return snapshots, step_log, outcome, game_rounds


def build_combined_html(svgs, step_meta, round_data, outcome, title, verbose, end_condition=""):
    """Build self-contained HTML with hex map + transcript side by side."""
    # Embed SVGs as JS array, making them scalable
    frames_js = []
    for svg in svgs:
        start = svg.index("<svg")
        svg_content = svg[start:]
        # Replace fixed width/height with viewBox so SVG scales to container
        wm = re.search(r'width="([0-9.]+)pt"', svg_content)
        hm = re.search(r'height="([0-9.]+)pt"', svg_content)
        if wm and hm:
            w, h = wm.group(1), hm.group(1)
            svg_content = re.sub(r'width="[0-9.]+pt"', 'width="100%"', svg_content, count=1)
            svg_content = re.sub(r'height="[0-9.]+pt"', 'height="100%"', svg_content, count=1)
            if 'viewBox' not in svg_content:
                svg_content = svg_content.replace('<svg ', f'<svg viewBox="0 0 {w} {h}" ', 1)
        escaped = svg_content.replace("\\", "\\\\").replace("`", "\\`")
        frames_js.append(escaped)
    frames_array = ",\n".join(f"`{f}`" for f in frames_js)

    step_meta_json = json.dumps(step_meta)
    round_data_json = json.dumps(round_data)

    verbose_js = "true" if verbose else "false"

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #1a1a1a; color: #ccc;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }}
  #controls {{
    display: flex; align-items: center; justify-content: center; gap: 16px;
    padding: 12px; background: #222; border-bottom: 1px solid #333;
    font-size: 14px; flex-shrink: 0;
  }}
  #controls button {{
    background: #333; color: #ccc; border: 1px solid #555;
    border-radius: 4px; padding: 6px 14px; cursor: pointer; font-size: 14px;
  }}
  #controls button:hover {{ background: #444; }}
  #controls button:disabled {{ opacity: 0.3; cursor: default; }}
  #step-label {{ font-size: 15px; font-weight: bold; min-width: 280px; text-align: center; }}
  #main {{
    display: flex; flex: 1; overflow: hidden;
  }}
  #map-panel {{
    flex: 5; display: flex; align-items: center; justify-content: center;
    background: white; overflow: auto; padding: 8px;
  }}
  #map-panel svg {{ width: 100%; height: 100%; object-fit: contain; }}
  #transcript-panel {{
    flex: 2; overflow-y: auto; padding: 16px; background: #1e1e1e;
    border-left: 2px solid #333; font-size: 13px; line-height: 1.5;
    min-width: 320px;
  }}
  .round-header {{
    font-size: 16px; font-weight: bold; color: #e0e0e0;
    margin: 12px 0 8px 0; padding-bottom: 4px;
    border-bottom: 1px solid #444;
  }}
  .round-header:first-child {{ margin-top: 0; }}
  .section-label {{ color: #6ab0de; font-weight: bold; margin-top: 8px; }}
  .initiative {{ color: #888; font-style: italic; }}
  .combat-rl-hit {{ color: #5cb85c; }}
  .combat-enemy-hit {{ color: #d9534f; }}
  .combat-miss {{ color: #888; }}
  .damage-rl {{ color: #d9534f; }}
  .damage-enemy {{ color: #5cb85c; }}
  .heat-event {{ color: #ff6600; font-weight: bold; }}
  .unit-status {{ margin: 2px 0; }}
  .unit-name {{ font-weight: bold; }}
  .armor-good {{ color: #5cb85c; }}
  .armor-mid {{ color: #f0ad4e; }}
  .armor-low {{ color: #d9534f; }}
  .rl-section {{ background: #252535; border-radius: 4px; padding: 6px 8px; margin: 6px 0; }}
  .rl-step {{ margin: 2px 0; }}
  .rl-step.current {{ background: #333355; border-radius: 3px; padding: 2px 4px; }}
  .reward-pos {{ color: #5cb85c; }}
  .reward-neg {{ color: #d9534f; }}
  .reward-zero {{ color: #888; }}
  .components {{ color: #999; font-size: 12px; margin-left: 12px; }}
  .loc-destroyed {{ color: #d9534f; font-weight: bold; }}
  .loc-internal {{ color: #f0ad4e; }}
  .prone-tag {{ color: #f0ad4e; font-weight: bold; }}
  .fall-details {{ color: #c9a040; font-size: 11px; margin-left: 12px; font-style: italic; }}
  .destroyed-tag {{ color: #d9534f; font-weight: bold; }}
  .end-condition {{ font-weight: bold; padding: 4px 0; font-size: 14px; }}
  .outcome-bar {{
    padding: 8px; text-align: center; font-weight: bold; font-size: 15px;
    border-top: 1px solid #333;
  }}
  .outcome-WIN {{ background: #1a3a1a; color: #5cb85c; }}
  .outcome-LOSS {{ background: #3a1a1a; color: #d9534f; }}
  .outcome-DRAW {{ background: #3a3a1a; color: #f0ad4e; }}
  .outcome-UNKNOWN {{ background: #2a2a2a; color: #888; }}
  #help {{ padding: 6px; text-align: center; font-size: 11px; color: #666; }}
  @media (max-width: 900px) {{
    #main {{ flex-direction: column; }}
    #transcript-panel {{ border-left: none; border-top: 2px solid #333; max-height: 40vh; }}
  }}
</style>
</head>
<body>
<div id="controls">
  <button onclick="goFirst()" title="Home">&laquo; First</button>
  <button onclick="goPrev()" id="btn-prev" title="Left arrow">&larr; Prev</button>
  <span id="step-label"></span>
  <button onclick="goNext()" id="btn-next" title="Right arrow">Next &rarr;</button>
  <button onclick="goLast()" title="End">Last &raquo;</button>
</div>
<div id="main">
  <div id="map-panel"></div>
  <div id="transcript-panel"></div>
</div>
<div id="outcome-bar" class="outcome-bar"></div>
<div id="help">Arrow keys: navigate &nbsp;|&nbsp; Home/End: jump &nbsp;|&nbsp; Hex map + transcript synced by round</div>
<script>
const frames = [{frames_array}];
const stepMeta = {step_meta_json};
const roundData = {round_data_json};
const showVerbose = {verbose_js};
const gameOutcome = {json.dumps(outcome)};
const endCondition = {json.dumps(end_condition)};

// Build round lookup: display_round -> roundData entries
const roundLookup = {{}};
for (const rd of roundData) {{
  const key = rd.display_round;
  if (!roundLookup[key]) roundLookup[key] = [];
  roundLookup[key].push(rd);
}}
const allDisplayRounds = [...new Set(roundData.map(r => r.display_round))].sort((a,b) => a - b);

let idx = 0;

function escHtml(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function rewardClass(v) {{
  return v > 0.0001 ? 'reward-pos' : (v < -0.0001 ? 'reward-neg' : 'reward-zero');
}}

function armorClass(pct) {{
  return pct <= 25 ? 'armor-low' : (pct <= 50 ? 'armor-mid' : 'armor-good');
}}

function renderMovementEntries(entries) {{
  let h = '';
  for (const m of entries) {{
    let line = escHtml(m.name) + ': ';
    if (m.prone_change === 'fell') line += '<span class="prone-tag">FELL PRONE</span> ';
    else if (m.prone_change === 'stood') line += '<span class="armor-good">stood up</span> ';
    if (m.from_pos && m.to_pos) {{
      line += `(${{m.from_pos[0]}},${{m.from_pos[1]}}) &rarr; (${{m.to_pos[0]}},${{m.to_pos[1]}}), `;
    }}
    line += `facing ${{m.facing}}, ${{m.move_type}}`;
    h += `<div>${{line}}</div>`;

    // Fall/PSR details
    const fd = m.fall_details;
    if (fd) {{
      let details = [];
      if (fd.psr_reason === 'building_entry') {{
        let reason = 'Building entry PSR';
        if (fd.psr_modifier != null) reason += ` (modifier +${{fd.psr_modifier}})`;
        details.push(reason);
      }} else if (fd.psr_reason === 'water_entry') {{
        details.push('Water entry PSR');
      }} else if (fd.psr_reason === 'water_landing') {{
        details.push('Jump water landing PSR');
      }} else if (fd.psr_reason === 'jump_landing_damage') {{
        details.push('Jump landing PSR (damaged)');
      }} else if (fd.psr_reason) {{
        details.push(`PSR: ${{fd.psr_reason}}`);
      }}
      if (fd.psr_target != null && fd.psr_roll != null) {{
        details.push(`rolled ${{fd.psr_roll}} vs TN ${{fd.psr_target}}`);
      }}
      if (fd.collision_dmg) {{
        details.push(`Collision: ${{fd.collision_dmg}} dmg &rarr; ${{fd.collision_loc}}`);
      }}
      if (fd.fall_damage != null) {{
        let fallMsg = `Fall: ${{fd.fall_damage}} dmg &rarr; ${{fd.fall_hit_loc}}`;
        if (fd.fall_height > 0) fallMsg += ` (height ${{fd.fall_height}})`;
        details.push(fallMsg);
      }}
      if (fd.stood_up === true) {{
        details.push('<span class="armor-good">Stood up (recovery)</span>');
      }} else if (fd.stood_up === false && fd.recovery_dest) {{
        details.push('Failed to stand / insufficient MP');
      }}
      if (details.length > 0) {{
        h += `<div class="fall-details">${{details.join(' &bull; ')}}</div>`;
      }}
    }}
  }}
  return h;
}}

function renderRLSteps(rd) {{
  if (!rd.rl_steps || rd.rl_steps.length === 0) return '';
  let h = '<div class="section-label">RL Agent</div><div class="rl-section">';
  for (const s of rd.rl_steps) {{
    const rCls = rewardClass(s.reward);
    let line = `${{s.phase}}: action ${{s.action}}/${{s.n_legal_moves}} legal`;
    line += ` &rarr; reward <span class="${{rCls}}">${{s.reward >= 0 ? '+' : ''}}${{s.reward.toFixed(3)}}</span>`;
    h += `<div class="rl-step">${{line}}</div>`;
    if (s.components && s.components.length > 0) {{
      const parts = s.components.map(c => `${{c.name}}=${{c.value >= 0 ? '+' : ''}}${{c.value.toFixed(3)}}`);
      h += `<div class="components">(${{parts.join(', ')}})</div>`;
    }}
  }}
  const last = rd.rl_steps[rd.rl_steps.length - 1];
  const cumCls = rewardClass(last.cumulative);
  h += `<div>Cumulative: <span class="${{cumCls}}">${{last.cumulative >= 0 ? '+' : ''}}${{last.cumulative.toFixed(3)}}</span></div>`;
  h += '</div>';
  return h;
}}

// cutoff: "all" = show everything, "initiative" = header+initiative only,
// "after_first_move" = header+initiative+first mover movement
function renderRound(rd, cutoff) {{
  let h = '';
  const isStarting = !!rd.is_starting;
  const dr = rd.display_round;
  const label = rd.is_final ? `Final (Round ${{dr}})` : (isStarting ? 'Starting State' : `Round ${{dr}}`);
  h += `<div class="round-header">${{label}}</div>`;

  if (isStarting) {{
    // Starting state: show unit status only
    if (rd.unit_status && rd.unit_status.length > 0) {{
      h += `<div class="section-label">Unit status</div>`;
      for (const u of rd.unit_status) {{
        let line = `<span class="unit-name">${{escHtml(u.name)}}</span>: `;
        line += `armor ${{u.armor_current}}/${{u.armor_max}} (<span class="${{armorClass(u.pct)}}">${{u.pct}}%</span>)`;
        h += `<div class="unit-status">${{line}}</div>`;
      }}
    }}
    return h;
  }}

  const firstMover = rd.initiative ? rd.initiative.first_mover : null;
  const secondMover = rd.initiative ? Object.keys(rd.initiative.rolls).find(n => n !== firstMover) : null;
  const rlMovesFirst = firstMover === 'RLBot';

  // Initiative
  if (rd.initiative) {{
    const rolls = Object.entries(rd.initiative.rolls).map(([n,r]) => `${{n}}=${{r}}`).join(', ');
    const first = firstMover ? `${{firstMover}} moves first` : '';
    h += `<div class="initiative">${{first}} (rolled ${{rolls}})</div>`;
  }}

  if (cutoff === 'initiative') return h;

  // First mover movement
  const fm = rd.first_movement || [];
  if (fm.length > 0) {{
    const moverLabel = firstMover || '?';
    h += `<div class="section-label">Movement (${{escHtml(moverLabel)}} &mdash; moves first)</div>`;
    h += renderMovementEntries(fm);
  }}

  if (cutoff === 'after_first_move') return h;

  // cutoff === 'all' from here

  // Second mover movement
  const sm = rd.second_movement || [];
  if (sm.length > 0) {{
    const moverLabel = secondMover || '?';
    h += `<div class="section-label">Movement (${{escHtml(moverLabel)}})</div>`;
    h += renderMovementEntries(sm);
  }}

  // Combat
  if (rd.combat && rd.combat.length > 0) {{
    h += `<div class="section-label">Weapons fire</div>`;
    for (const c of rd.combat) {{
      const tohit = c.tohit ? `needs ${{c.tohit}}` : '?';
      const roll = c.roll ? `rolls ${{c.roll}}` : '?';
      const rlAttacks = c.attacker && c.attacker.includes('(RLBot)');
      const resultCls = c.result === 'HIT' ? (rlAttacks ? 'combat-rl-hit' : 'combat-enemy-hit') : 'combat-miss';
      let extra = '';
      if (c.result === 'HIT' && c.location) extra = ` (${{escHtml(c.location)}})`;
      if (c.result === 'HIT' && c.missiles) extra = ` (${{c.missiles}} missile(s))`;
      h += `<div class="${{resultCls}}">${{escHtml(c.attacker)}} fires ${{escHtml(c.weapon)}} at ${{escHtml(c.target)}}: ${{tohit}}, ${{roll}} &rarr; ${{c.result}}${{extra}}</div>`;
    }}
  }}

  // Damage (verbose)
  if (showVerbose && rd.damage && rd.damage.length > 0) {{
    h += `<div class="section-label">Damage</div>`;
    for (const d of rd.damage) {{
      const dmgCls = d.entity && d.entity.includes('(RLBot)') ? 'damage-rl' : 'damage-enemy';
      h += `<div class="${{dmgCls}}">${{escHtml(d.entity)}} takes ${{d.amount}} to ${{escHtml(d.location)}}</div>`;
    }}
  }}

  // Physical attacks (kicks, punches)
  if (rd.physical && rd.physical.length > 0) {{
    h += `<div class="section-label">Physical attacks</div>`;
    for (const p of rd.physical) {{
      const resultCls = p.hit ? (p.target_is_rl ? 'combat-enemy-hit' : 'combat-rl-hit') : 'combat-miss';
      const verb = p.attack_type === 'kick' ? 'kicks' : (p.attack_type === 'double_punch' ? 'punches' : p.attack_type + 's');
      let line = `${{escHtml(p.attacker)}} ${{verb}} ${{escHtml(p.target)}}: needs ${{p.tn}}, rolls ${{p.roll}} &rarr; ${{p.hit ? 'HIT' : 'MISS'}}`;
      if (p.hit && p.location) line += ` (${{p.location}})`;
      h += `<div class="${{resultCls}}">${{line}}</div>`;
      if (p.falls) {{
        for (const f of p.falls) {{
          let detail = `<span class="prone-tag">${{escHtml(f.unit)}}: FELL PRONE</span> `;
          let parts = [];
          if (f.psr_reason) parts.push(`PSR: ${{escHtml(f.psr_reason)}}`);
          if (f.psr_target != null && f.psr_roll != null) parts.push(`rolled ${{f.psr_roll}} vs TN ${{f.psr_target}}`);
          if (f.fall_damage != null) {{
            let fallMsg = `Fall: ${{f.fall_damage}} dmg &rarr; ${{f.fall_hit_loc}}`;
            if (f.fall_height > 0) fallMsg += ` (height ${{f.fall_height}})`;
            parts.push(fallMsg);
          }}
          if (parts.length > 0) detail += `<span class="fall-details">${{parts.join(' &bull; ')}}</span>`;
          h += `<div>${{detail}}</div>`;
        }}
      }}
    }}
  }}

  // Combat-phase falls (20+ damage PSR, crit-induced)
  if (rd.combat_falls && rd.combat_falls.length > 0) {{
    for (const f of rd.combat_falls) {{
      let detail = `<span class="prone-tag">${{escHtml(f.unit)}}: FELL PRONE</span> `;
      let parts = [];
      if (f.psr_reason) parts.push(`PSR: ${{escHtml(f.psr_reason)}}`);
      if (f.psr_target != null && f.psr_roll != null) parts.push(`rolled ${{f.psr_roll}} vs TN ${{f.psr_target}}`);
      if (f.fall_damage != null) {{
        let fallMsg = `Fall: ${{f.fall_damage}} dmg &rarr; ${{f.fall_hit_loc}}`;
        if (f.fall_height > 0) fallMsg += ` (height ${{f.fall_height}})`;
        parts.push(fallMsg);
      }}
      if (parts.length > 0) detail += `<span class="fall-details">${{parts.join(' &bull; ')}}</span>`;
      h += `<div>${{detail}}</div>`;
    }}
  }}

  // Heat events (ammo explosion, shutdown)
  if (rd.heat_events && rd.heat_events.length > 0) {{
    h += `<div class="section-label">Heat phase</div>`;
    for (const ev of rd.heat_events) {{
      if (ev.type === 'ammo_explosion') {{
        h += `<div class="heat-event">${{escHtml(ev.name)}}: AMMO EXPLOSION at heat ${{ev.heat}} &mdash; unit destroyed!</div>`;
      }} else if (ev.type === 'shutdown') {{
        h += `<div class="heat-event">${{escHtml(ev.name)}}: SHUTDOWN at heat ${{ev.heat}}</div>`;
      }} else if (ev.type === 'startup') {{
        const how = ev.auto ? 'auto (heat < 14)' : `rolled ${{ev.roll}} vs TN ${{ev.tn}}`;
        h += `<div class="heat-event">${{escHtml(ev.name)}}: STARTUP (${{how}}) at heat ${{ev.heat}}</div>`;
      }} else if (ev.type === 'startup_failed') {{
        h += `<div class="heat-event">${{escHtml(ev.name)}}: startup failed (rolled ${{ev.roll}} vs TN ${{ev.tn}}) at heat ${{ev.heat}}</div>`;
      }}
    }}
  }}

  // Unit status
  if (rd.unit_status && rd.unit_status.length > 0) {{
    h += `<div class="section-label">Unit status</div>`;
    for (const u of rd.unit_status) {{
      let line = `<span class="unit-name">${{escHtml(u.name)}}</span>: `;
      line += `armor ${{u.armor_current}}/${{u.armor_max}} (<span class="${{armorClass(u.pct)}}">${{u.pct}}%</span>), `;
      line += `IS ${{u.internal_current}}/${{u.internal_max}}, heat ${{u.heat}}`;
      if (u.destroyed) line += ' <span class="destroyed-tag">DESTROYED</span>';
      if (u.prone) line += ' <span class="prone-tag">PRONE</span>';
      if (u.damaged_locs && u.damaged_locs.length > 0) {{
        const parts = u.damaged_locs.map(d => {{
          if (d.type === 'internal' && d.destroyed) return `<span class="loc-destroyed">${{d.loc}}:DESTROYED</span>`;
          if (d.type === 'internal') return `<span class="loc-internal">${{d.loc}}(IS):${{d.current}}/${{d.max}}</span>`;
          return `${{d.loc}}:${{d.current}}/${{d.max}}`;
        }});
        line += ` [${{parts.join(', ')}}]`;
      }}
      h += `<div class="unit-status">${{line}}</div>`;
    }}
  }}

  // RL steps (reward breakdown) at end of round
  h += renderRLSteps(rd);

  // End condition (final round only)
  if (rd.is_final && endCondition) {{
    h += `<div class="section-label">Game Over</div>`;
    h += `<div class="end-condition">${{gameOutcome}} &mdash; ${{escHtml(endCondition)}}</div>`;
  }}

  return h;
}}

function show(i) {{
  idx = Math.max(0, Math.min(frames.length - 1, i));
  document.getElementById("map-panel").innerHTML = frames[idx];
  document.getElementById("btn-prev").disabled = (idx === 0);
  document.getElementById("btn-next").disabled = (idx === frames.length - 1);

  // Determine current round from stepMeta
  const meta = stepMeta[idx] || {{}};
  const roundNum = meta.round || 0;
  const phase = meta.phase || '';

  // Phase-based step label
  let roundLabel;
  if (phase === 'TURN_START') roundLabel = `Round ${{roundNum}} \u2014 Turn Start`;
  else if (phase === 'AFTER_FIRST') roundLabel = `Round ${{roundNum}} \u2014 After First Mover`;
  else if (phase === 'FINISHED') roundLabel = 'Game Over';
  else if (phase === 'STARTING') roundLabel = 'Starting State';
  else roundLabel = `Round ${{roundNum}}`;
  document.getElementById("step-label").textContent =
    `Step ${{idx+1}} / ${{frames.length}}  (${{roundLabel}})`;

  // Progressive transcript reveal synced with hex map snapshots.
  // TURN_START: show initiative only for current round
  // AFTER_FIRST: show initiative + first mover's movement
  // FINISHED: show everything
  // Past rounds always shown fully.
  let html = '';
  for (const rn of allDisplayRounds) {{
    const entries = roundLookup[rn] || [];
    for (const rd of entries) {{
      if (rn < roundNum) {{
        html += renderRound(rd, 'all');
      }} else if (rn === roundNum) {{
        if (phase === 'TURN_START') {{
          html += renderRound(rd, 'initiative');
        }} else if (phase === 'AFTER_FIRST') {{
          html += renderRound(rd, 'after_first_move');
        }} else {{
          // FINISHED or other: show everything
          html += renderRound(rd, 'all');
        }}
      }}
      // rn > roundNum: skip
    }}
    if (rn >= roundNum) break;
  }}

  const tp = document.getElementById("transcript-panel");
  tp.innerHTML = html;

  // Auto-scroll to the last round header (most recent events)
  const headers = tp.querySelectorAll('.round-header');
  if (headers.length > 0) {{
    const lastHeader = headers[headers.length - 1];
    lastHeader.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }}

  // Outcome bar
  const bar = document.getElementById("outcome-bar");
  bar.className = 'outcome-bar outcome-' + gameOutcome;
  bar.textContent = endCondition ? gameOutcome + ' \u2014 ' + endCondition : gameOutcome;
}}

function goNext() {{ show(idx + 1); }}
function goPrev() {{ show(idx - 1); }}
function goFirst() {{ show(0); }}
function goLast() {{ show(frames.length - 1); }}

document.addEventListener("keydown", function(e) {{
  if (e.key === "ArrowRight" || e.key === "n") goNext();
  else if (e.key === "ArrowLeft" || e.key === "p") goPrev();
  else if (e.key === "Home") goFirst();
  else if (e.key === "End") goLast();
}});

show(0);
</script>
</body>
</html>"""


def _build_sim_snapshots(game, board_dict: dict) -> list:
    """Build snapshots from game.round_log for the sim backend.

    Creates 2 snapshots per round (TURN_START + AFTER_FIRST) plus a final
    FINISHED snapshot. This replaces the old approach of collecting snapshots
    during play_game().
    """
    from megamek_gym.sim.unit import Unit

    snapshots = []
    step_idx = 0
    rl_owner_id = game.rl_unit.owner  # always 0
    round_log = game.round_log

    if not round_log:
        return snapshots

    # Build initial unit state dicts (full health, deployed at round-1 from_pos)
    def _make_fresh_unit_dict(template, owner, entity_id, x, y, facing):
        tmp = Unit(template=template, entity_id=entity_id, owner=owner)
        tmp.reset_state()
        tmp.deploy(x, y, facing)
        return tmp.to_obs_dict()

    # Get round-1 starting positions from the first round's movement entries
    r0 = round_log[0]
    rl_move_r0 = r0["rl_movement"]
    opp_moves_r0 = r0["opp_movements"]  # list (one per opponent)

    rl_start_pos = rl_move_r0["from_pos"] if rl_move_r0 else (game.rl_unit.x, game.rl_unit.y)

    opp_start_positions = []
    for j, opp in enumerate(game.opp_units):
        m = opp_moves_r0[j] if opp_moves_r0 and j < len(opp_moves_r0) else None
        opp_start_positions.append(m["from_pos"] if m else (opp.x, opp.y))

    # For round 1, compute initial facing from starting positions (toward first opponent / RL)
    from megamek_gym.reward import hex_bearing
    rl_start_facing = round(hex_bearing(*rl_start_pos, *opp_start_positions[0]) / 60) % 6

    initial_states = [
        _make_fresh_unit_dict(game.rl_unit.template, 0, game.rl_unit.entity_id,
                              rl_start_pos[0], rl_start_pos[1], rl_start_facing),
    ]
    for j, opp in enumerate(game.opp_units):
        opp_facing = round(hex_bearing(*opp_start_positions[j], *rl_start_pos) / 60) % 6
        initial_states.append(
            _make_fresh_unit_dict(opp.template, 1, opp.entity_id,
                                  opp_start_positions[j][0], opp_start_positions[j][1], opp_facing),
        )

    for i, entry in enumerate(round_log):
        game_round = entry["round"]
        rl_move = entry["rl_movement"]
        opp_moves = entry["opp_movements"]  # list (one per opponent)
        all_moves = [rl_move] + (opp_moves or [None] * len(game.opp_units))

        # Previous round's unit_states (post-firing = pre-movement of current)
        prev_states = round_log[i - 1]["unit_states"] if i > 0 else initial_states

        # --- TURN_START snapshot ---
        turn_start_units = []
        for idx_u, move in enumerate(all_moves):
            u = copy.deepcopy(prev_states[idx_u])
            # Override position with from_pos if available
            if move and move.get("from_pos"):
                u["x"], u["y"] = move["from_pos"]
            turn_start_units.append(u)

        snapshots.append(StepSnapshot(
            step_idx=step_idx,
            game_round=game_round,
            phase="TURN_START",
            board=board_dict,
            units=turn_start_units,
            legal_moves=[],
            n_legal=0,
            rl_owner_id=rl_owner_id,
        ))
        step_idx += 1

        # --- AFTER_FIRST snapshot ---
        first_mover_is_rl = entry["rl_moves_first"]
        after_first_units = []
        for idx_u, move in enumerate(all_moves):
            u = copy.deepcopy(prev_states[idx_u])
            # idx_u == 0 is RL, idx_u >= 1 are opponents
            is_first = (idx_u == 0) == first_mover_is_rl

            if is_first and move:
                # First mover: show at to_pos with new facing
                u["x"], u["y"] = move["to_pos"]
                u["facing"] = move["facing"]
                if move.get("fell"):
                    u["prone"] = True
                # If first mover died from fall damage, reflect that
                post_u = entry["unit_states"][idx_u]
                if post_u.get("destroyed"):
                    u["destroyed"] = True
            else:
                # Second mover: still at from_pos
                if move and move.get("from_pos"):
                    u["x"], u["y"] = move["from_pos"]

            after_first_units.append(u)

        snapshots.append(StepSnapshot(
            step_idx=step_idx,
            game_round=game_round,
            phase="AFTER_FIRST",
            board=board_dict,
            units=after_first_units,
            legal_moves=[],
            n_legal=0,
            rl_owner_id=rl_owner_id,
        ))
        step_idx += 1

    # --- FINISHED snapshot ---
    last = round_log[-1]
    finished_units = copy.deepcopy(last["unit_states"])
    snapshots.append(StepSnapshot(
        step_idx=step_idx,
        game_round=last["round"],
        phase="FINISHED",
        board=board_dict,
        units=finished_units,
        legal_moves=[],
        n_legal=0,
        rl_owner_id=rl_owner_id,
    ))

    return snapshots


def _populate_ghost_units(snapshots, round_data):
    """Add ghost markers on AFTER_FIRST snapshots showing the first mover's
    previous position (from TURN_START).
    """
    for i in range(1, len(snapshots)):
        snap = snapshots[i]
        if snap.phase != "AFTER_FIRST":
            continue

        prev_snap = snapshots[i - 1]  # Should be TURN_START

        # Compare each unit between TURN_START and AFTER_FIRST
        for curr_u in snap.units:
            if curr_u.get("destroyed", False):
                continue
            for prev_u in prev_snap.units:
                if prev_u.get("owner") != curr_u.get("owner"):
                    continue
                if prev_u.get("chassis") != curr_u.get("chassis"):
                    continue
                if (prev_u.get("x") != curr_u.get("x") or
                        prev_u.get("y") != curr_u.get("y") or
                        prev_u.get("facing") != curr_u.get("facing")):
                    snap.ghost_units.append({
                        "x": prev_u["x"],
                        "y": prev_u["y"],
                        "facing": prev_u.get("facing", 0),
                        "owner": prev_u.get("owner", -1),
                        "chassis": prev_u.get("chassis", ""),
                        "current_x": curr_u["x"],
                        "current_y": curr_u["y"],
                    })
                break


def _json_default(obj):
    """Handle numpy types and tuples for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _save_sim_log(save_path, game, step_log, outcome, game_rounds, elapsed, args):
    """Write sim game data to a JSON file for post-game review."""
    rl = game.rl_unit
    opp_labels = [f"{o.template.chassis} {o.template.model}" for o in game.opp_units]
    data = {
        "metadata": {
            "rl_unit": f"{rl.template.chassis} {rl.template.model}",
            "opponent_unit": opp_labels if len(opp_labels) > 1 else opp_labels[0],
            "outcome": outcome,
            "game_rounds": game_rounds,
            "elapsed_seconds": round(elapsed, 2),
            "config": args.config,
            "seed": args.seed,
        },
        "round_log": game.round_log,
        "step_log": step_log,
    }
    with open(save_path, "w") as f:
        json.dump(data, f, indent=2, default=_json_default)


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load config
    if args.config:
        cfg = MegaMekConfig.load(args.config)
    elif args.checkpoint:
        ckpt_config = load_config_from_checkpoint(args.checkpoint)
        valid_fields = {f.name for f in dataclasses.fields(MegaMekConfig)}
        ckpt_config = {k: v for k, v in ckpt_config.items() if k in valid_fields}
        cfg = MegaMekConfig(**ckpt_config)
    else:
        cfg = MegaMekConfig()
        cfg.rl_unit = "Trebuchet TBT-5S" if args.sim else "Commando COM-2D"
        cfg.opponent_unit = "Trebuchet TBT-5S" if args.sim else "Commando COM-2D"
        cfg.max_game_rounds = 40
        cfg.firing_strategy = "naive"

    # Infer --sim from the loaded config (YAML or checkpoint)
    if not args.sim and cfg.backend == "sim":
        args.sim = True

    if args.sim:
        from megamek_gym.sim.env import MegaMekSimEnv
        cfg.backend = "sim"
        if cfg.action_space_type != "hierarchical":
            cfg.action_space_type = "hierarchical"
        env = MegaMekSimEnv(config=cfg)
    else:
        cfg.megamek_dir = args.megamek_dir
        if args.port is not None:
            cfg.rl_port = args.port
        cfg.env_index = 0
        cfg.max_rotating_round_saves = 100
        cfg.save_budget_mb = 10000
        cfg.enable_game_reports = True
        env = gymnasium.make("MegaMekGym/MegaMek-v0", config=cfg)

    # Load trained policy if provided
    agent = None
    device = None
    use_cnn = getattr(cfg, "use_cnn", False)
    hierarchical = getattr(cfg, "action_space_type", "hierarchical") == "hierarchical" or use_cnn
    if args.sim:
        hierarchical = True  # sim env is always hierarchical
    if args.checkpoint:
        obs_size = env.observation_space.shape[0]
        if use_cnn:
            bh = cfg.resolved_board_height
            bw = cfg.resolved_board_width
            agent, checkpoint, device = load_spatial_agent(
                args.checkpoint, board_h=bh, board_w=bw
            )
        elif hierarchical:
            max_dest = getattr(cfg, "max_destinations", 125)
            agent, checkpoint, device = load_hierarchical_agent(
                args.checkpoint, obs_size, max_dest
            )
        else:
            action_size = env.action_space.n
            agent, checkpoint, device = load_agent(args.checkpoint, obs_size, action_size)
        print(f"Loaded checkpoint: {args.checkpoint}")
        print(f"  global_step={checkpoint.get('global_step', '?')}, "
              f"deterministic={args.deterministic}")

    print(f"Playing game: {cfg.rl_unit} vs {cfg.opponent_unit}")
    print(f"  config: {args.config or 'defaults'}")
    print(f"  mode: {'sim (Python)' if args.sim else 'Java bridge'}")
    print(f"  policy: {'checkpoint' if agent else 'random'}")

    if not args.sim:
        port = args.port or cfg.rl_port
        clear_saves(args.megamek_dir, port)

    t0 = time.monotonic()
    snapshots, step_log, outcome, game_rounds = play_game(
        env, agent, device, args.deterministic, args.max_steps,
        hierarchical=hierarchical,
    )
    elapsed = time.monotonic() - t0

    save_dir = None
    if not args.sim:
        output_stem = Path(args.output).stem
        save_dir = Path(f"{output_stem}_saves_{outcome}")
        n_saves = collect_saves(args.megamek_dir, port, save_dir)
        print(f"Collected {n_saves} save files -> {save_dir}/")

    # Save game log (sim mode) and rebuild snapshots from round_log
    if args.sim:
        game = env.unwrapped._game
        save_path = Path(args.output).with_suffix(".json")
        _save_sim_log(save_path, game, step_log, outcome, game_rounds, elapsed, args)
        print(f"Saved game log to {save_path}")

        # Rebuild snapshots from round_log (2 per round + FINISHED)
        board_dict = {
            "width": game.board.width,
            "height": game.board.height,
            "hexes": game.board_hexes,
        }
        snapshots = _build_sim_snapshots(game, board_dict)

    env.close()

    if not snapshots:
        print("No movement snapshots collected!")
        return

    # Build transcript data
    if args.sim:
        from transcript import build_sim_transcript
        rl_label = f"{game.rl_unit.template.chassis} {game.rl_unit.template.model}"
        opp_label = f"{game.opp_units[0].template.chassis} {game.opp_units[0].template.model}"
        round_data = build_sim_transcript(game.round_log, step_log, rl_label, opp_label)

        # Derive end condition from game state
        end_condition = ""
        if outcome == "WIN":
            end_condition = "opponent destroyed"
        elif outcome == "LOSS":
            end_condition = "mech destroyed"
        elif outcome == "DRAW":
            if game.rl_unit.destroyed and all(o.destroyed for o in game.opp_units):
                end_condition = "mutual destruction"
            else:
                end_condition = f"round limit ({game.max_rounds})"
    else:
        save_files = sorted(
            save_dir.glob("Round-*.sav.gz"),
            key=lambda p: int(re.match(r"Round-(\d+)-", p.name).group(1)),
        )
        saves = [parse_save(sf) for sf in save_files]
        autosave_files = sorted(save_dir.glob("autosave_*.sav.gz"))
        autosave_path = autosave_files[-1] if autosave_files else None
        round_data = build_round_transcript(saves, step_log, autosave_path)
        end_condition = ""
        if autosave_path:
            final_save = parse_save(autosave_path)
            end_condition = determine_end_condition(final_save["units"], outcome)

    cond_str = f" ({end_condition})" if end_condition else ""
    print(f"\nGame: {outcome}{cond_str} in {game_rounds} rounds, {len(snapshots)} snapshots, "
          f"{len(step_log)} steps ({elapsed:.1f}s)")

    # Build starting-state snapshot (Java bridge only; sim uses _build_sim_snapshots)
    if not args.sim:
        starting_save = None
        for s in saves:
            if any(u.get("pos") is not None for u in s.get("units", [])):
                starting_save = s
                break

        if starting_save and snapshots:
            starting_units = []
            for u in starting_save["units"]:
                pos = u.get("pos")
                if pos is None:
                    continue
                starting_units.append({
                    "x": pos[0], "y": pos[1],
                    "facing": u.get("facing", 0),
                    "owner": u.get("owner_id", -1),
                    "chassis": u["name"].split("(")[0].strip().split()[-1],
                    "destroyed": u.get("destroyed", False),
                })

            starting_rl_owner = -1
            for u in starting_save["units"]:
                if "RLBot" in u.get("name", ""):
                    starting_rl_owner = u.get("owner_id", -1)
                    break

            starting_snap = StepSnapshot(
                step_idx=-1, game_round=0, phase="STARTING",
                board=copy.deepcopy(snapshots[0].board),
                units=starting_units, legal_moves=[], n_legal=0,
                rl_owner_id=starting_rl_owner,
            )
            snapshots.insert(0, starting_snap)

    # Populate ghost units for snapshots where Princess moved first
    _populate_ghost_units(snapshots, round_data)

    # Build step metadata for JS
    step_meta = []
    for snap in snapshots:
        step_meta.append({
            "round": snap.game_round,
            "phase": snap.phase,
        })

    # Auto-detect walk MP from a snapshot with full unit data
    walk_mp = 4
    for snap in snapshots:
        if any("mp_walk" in u for u in snap.units):
            walk_mp = detect_walk_mp(snap.units, snap.rl_owner_id)
            break
    print(f"Walk MP: {walk_mp}")

    # Render hex map SVGs
    print(f"Rendering {len(snapshots)} hex map frames...")
    svgs = render_all_svgs(snapshots, walk_mp, args.hex_size,
                           args.show_coords, args.show_elevation)

    # Generate HTML
    title = f"Game Viewer - {cfg.rl_unit} vs {cfg.opponent_unit}"
    html = build_combined_html(svgs, step_meta, round_data, outcome, title, args.verbose, end_condition)

    with open(args.output, "w") as f:
        f.write(html)
    print(f"Saved to {args.output}")
    if save_dir:
        print(f"Save files: {save_dir}/")

    # Open in browser (WSL2-aware)
    import os
    import shutil
    import subprocess
    if args.no_open:
        return
    abs_path = os.path.abspath(args.output)

    opened = False
    if shutil.which("wslview"):
        subprocess.Popen(["wslview", abs_path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        opened = True
    elif shutil.which("explorer.exe"):
        try:
            win_path = subprocess.check_output(
                ["wslpath", "-w", abs_path], text=True
            ).strip()
            subprocess.Popen(["explorer.exe", win_path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            opened = True
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

    if not opened:
        import webbrowser
        webbrowser.open("file://" + abs_path)

    print("Opened in browser. Arrow keys to navigate.")


if __name__ == "__main__":
    main()
