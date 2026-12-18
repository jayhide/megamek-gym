"""Training inspector: what the network saw, was allowed to do, and decided, step by step.

Plays seeded sim games with a checkpoint and records, at every decision, the exact tensors
the trainer works with:

  * the observation vector the env returned (base features + board channels, float32, bit-exact),
  * the action masks from ``info["action_mask"]`` (destination, facing, mode),
  * the action, log-probability, entropy and value from
    ``agent.get_action_and_value`` — the same call ``train_ppo.py`` makes during a rollout
    (``--mode sample``, the default) or the greedy action ``eval.py --deterministic`` plays
    (``--mode greedy``),
  * the full destination distribution and the facing distribution at every legal hex, computed
    from the agent's own heads and checked against the log-probability above (the tool exits
    if they disagree — it never shows a number the agent did not produce),
  * the reward with its per-component breakdown, and after the game the discounted return,
    TD error, GAE advantage and critic target under the checkpoint's gamma / lambda, with the
    trainer's formula.

The result is one self-contained HTML page (no server): a board view, the policy / mask /
observation-channel overlays, every channel as a small map, the base feature vector with names,
the critic's value against what actually happened, and the round's events.

Usage:
    poetry run python tools/viewer/training_inspector.py --checkpoint runs/<run>/checkpoints/latest.pt
    poetry run python tools/viewer/training_inspector.py --checkpoint a.pt b.pt --seeds 1 2 --mode greedy

Several checkpoints and seeds give one game each (checkpoint x seed), selectable in the page —
checkpoints of one run on one seed show how the same opening is read as training progresses.
Sim backend, CNN (spatial) agents only.
"""
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from megamek_gym import resources  # noqa: E402
from megamek_gym.agent import (  # noqa: E402
    OUTCOME_MAP, SpatialHierarchicalAgent, load_config_from_checkpoint, load_spatial_agent,
    masks_to_tensors,
)
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.observation import (  # noqa: E402
    BOARD_CHANNELS, GLOBAL_FEATURES, JUMP_CHANNELS, MAX_ARMOR_LOCATIONS, MAX_OPPONENTS,
    MAX_WEAPONS, OBS_SIZE, PRED_REPLY_CHANNELS, REACH_CHANNELS, REPLY_CHANNELS,
    TACTICAL_FEATURES, UNIT_FEATURES, board_channels_for_jump_mode, pred_reply_channel_base,
    reach_channel_base, reply_channel_base,
)

TEMPLATE = Path(__file__).with_name("training_inspector_page.html.tmpl")
FACINGS = ["N", "NE", "SE", "S", "SW", "NW"]
#: |display log-prob − trainer log-prob| and |value − get_value| above this abort the run
CONSISTENCY_TOL = 1e-4


# ---------------------------------------------------------------------------
# Names of what is in the observation vector
# ---------------------------------------------------------------------------

def channel_specs(cfg: MegaMekConfig) -> list[dict]:
    """One entry per board channel of ``cfg``'s observation layout, in order:
    ``name``, ``group``, ``desc`` (content and scaling, as encoded by
    ``observation._encode_board_channels`` and the optional blocks) and
    ``signed`` (values can be negative: drawn on a diverging scale)."""
    def ch(name, group, desc, signed=False):
        return {"name": name, "group": group, "desc": desc, "signed": signed}

    elev = "board max" if cfg.elevation_scale == "board_max" else "10"
    specs = [
        ch("elevation", "Terrain", f"hex elevation / {elev}", True),
        ch("woods", "Terrain", "woods cover: light 0.5, heavy 1.0"),
        ch("rough", "Terrain", "1 at rough hexes"),
        ch("water depth", "Terrain", "water depth / 3"),
        ch("bridge", "Terrain", "1 at intact bridge hexes"),
        ch("building height", "Terrain", "building height / 15"),
        ch("road", "Terrain", "1 at road hexes"),
        ch("self location", "Units", "1 at the RL unit's hex"),
        ch("self facing", "Units", "1 at the RL unit's hex, 0.5 at its front-arc neighbours"),
    ]
    for e in range(1, MAX_OPPONENTS + 1):
        specs += [ch(f"enemy {e} location", "Units", f"1 at enemy {e}'s hex"),
                  ch(f"enemy {e} facing", "Units",
                     f"1 at enemy {e}'s hex, 0.5 at its front-arc neighbours")]
    specs += [
        ch("reachable", "Per destination", "1 where the RL unit can end its move"),
        ch("MP used", "Per destination", "movement points to reach the hex / 20"),
        ch("terrain cover", "Per destination", "woods cover at the hex / 2"),
    ]
    for e in range(1, MAX_OPPONENTS + 1):
        g = f"Per destination vs enemy {e}"
        specs += [
            ch(f"distance to enemy {e}", g, "hex distance from the destination / (W + H)"),
            ch(f"elevation advantage vs enemy {e}", g, "destination elevation − enemy elevation, scaled", True),
            ch(f"LOS to enemy {e}", g, "1 if the destination has line of sight to the enemy"),
            ch(f"enemy {e} range quality", g, "the enemy's weapon effectiveness at that range (0–1)"),
            ch(f"defensive cover vs enemy {e}", g, "1 if the RL unit has partial cover from the enemy there"),
            ch(f"offensive cover vs enemy {e}", g, "1 if the enemy has partial cover from that hex"),
        ]
    specs += [
        ch("best own range quality", "Per destination",
           "best RL weapon effectiveness vs the closest enemy across facings (0–1)"),
        ch("rubble", "Terrain", "1 at collapsed-building hexes"),
        ch("fall risk", "Per destination", "1 − piloting-roll success probability of the move"),
    ]
    assert len(specs) == BOARD_CHANNELS
    jump = cfg.jump_mode
    if jump == "action":
        specs += [ch("jump reachable", "Jump", "1 where the RL unit can land a jump"),
                  ch("jump MP used", "Jump", "jump MP / 20"),
                  ch("jump heat", "Jump", "jump heat cost / 20")]
        assert JUMP_CHANNELS == 3
    reply_planes = [
        ("distance at firing", "enemy distance at the firing phase / 20"),
        ("LOS at firing", "line of sight to the enemy at the firing phase"),
        ("expected damage taken", "expected damage enemy → RL this firing phase / 20"),
        ("expected damage dealt", "expected damage RL → enemy this firing phase / 20"),
    ]
    if cfg.princess_reply_channels:
        assert len(specs) == reply_channel_base(jump) and REPLY_CHANNELS == 4
        specs += [ch(f"oracle reply: {n}", "Princess reply (oracle)", d + " (Princess's actual reply)")
                  for n, d in reply_planes]
    if cfg.enemy_reach_channels:
        assert len(specs) == reach_channel_base(jump, cfg.princess_reply_channels) and REACH_CHANNELS == 5
        g = "Enemy reach"
        specs += [
            ch("enemy reachable", g, "1 where the enemy can end its move this round (every hex)"),
            ch("min range enemy can force", g, "per destination: closest the enemy can get / 20"),
            ch("max range enemy can leave", g, "per destination: farthest the enemy can end / 20"),
            ch("enemy LOS fraction", g, "per destination: share of enemy-reachable hexes with LOS to it"),
            ch("min range with LOS", g, "per destination: closest enemy hex that has LOS / 20 (0: none)"),
        ]
    if cfg.predicted_reply_channels:
        assert len(specs) == pred_reply_channel_base(jump, cfg.princess_reply_channels,
                                                     cfg.enemy_reach_channels)
        assert PRED_REPLY_CHANNELS == 4
        specs += [ch(f"predicted reply: {n}", "Predicted reply", d + " (at the predictor's enemy hex)")
                  for n, d in reply_planes]
        if cfg.predicted_reply_mode == "conf":
            specs.append(ch("predicted reply: confidence", "Predicted reply",
                            "the predictor's top-1 probability (1 when the enemy hex is known)"))
    known = bool(getattr(cfg, "known_reply_channels", False))
    if known:
        assert len(specs) == pred_reply_channel_base(jump, cfg.princess_reply_channels,
                                                     cfg.enemy_reach_channels)
        fill = ("0 when the enemy moves after the RL unit" if cfg.known_reply_fill == "zero" else
                "with the enemy staying at its current hex when it moves after the RL unit")
        specs += [ch(f"known reply: {n}", "Known reply", d + f" (at the enemy's actual hex when known; {fill})")
                  for n, d in reply_planes]
        if cfg.known_reply_flag:
            specs.append(ch("known reply: known", "Known reply",
                            "1 when the enemy's firing-phase hex is known (it has moved or cannot move)"))
    contact = bool(getattr(cfg, "contact_counter_channel", False))
    if contact:
        specs.append(ch("rounds out of contact", "Contact",
                        "consecutive played rounds that ended out of contact, min(n, 10) / 10 on every hex"))
    n = board_channels_for_jump_mode(
        jump, cfg.princess_reply_channels, cfg.enemy_reach_channels,
        bool(cfg.predicted_reply_channels) or known,
        (bool(cfg.predicted_reply_channels) and cfg.predicted_reply_mode == "conf")
        or (known and bool(cfg.known_reply_flag)), contact)
    unit_state = bool(getattr(cfg, "unit_state_channels", False))
    if unit_state:
        for slot in ["RL"] + [f"enemy {i + 1}" for i in range(MAX_OPPONENTS)]:
            specs += [ch(f"{slot}: dry weapon share", "Unit state",
                         "damage share of its usable weapons that is out of ammunition (every hex)"),
                      ch(f"{slot}: pilot hits", "Unit state", "pilot hits / 6 (every hex)"),
                      ch(f"{slot}: immobile", "Unit state", "1 when shut down or the pilot is unconscious")]
        for slot in [f"enemy {i + 1}" for i in range(MAX_OPPONENTS)]:
            specs += [ch(f"{slot}: moved before RL", "Unit state", "1 when it moved before the RL unit this round"),
                      ch(f"{slot}: move TMM", "Unit state", "target movement modifier of that move / 6"),
                      ch(f"{slot}: move attacker mod", "Unit state",
                         "its attacker movement modifier / 4 (walk 1, run 2, jump 3, sprint 4)")]
    dest_move = bool(getattr(cfg, "dest_move_channels", False))
    if dest_move:
        g = "Destination move"
        specs += [ch("best-facing move TMM", g,
                     "per destination: largest target movement modifier over the hex's facings' executed moves / 6"),
                  ch("best-facing move attacker mod", g,
                     "per destination, that move: walk 1, run 2, jump 3, sprint 4, / 4"),
                  ch("best-facing move fall risk", g, "per destination, that move: 1 - success probability")]
    water_cover = bool(getattr(cfg, "water_cover_channel", False))
    if water_cover:
        specs.append(ch("water leg cover", "Water cover",
                        "per destination: 1 where the move leaves the RL unit standing in depth-1 water "
                        "(legs covered from every weapon attack)"))
    n = board_channels_for_jump_mode(
        jump, cfg.princess_reply_channels, cfg.enemy_reach_channels,
        bool(cfg.predicted_reply_channels) or known,
        (bool(cfg.predicted_reply_channels) and cfg.predicted_reply_mode == "conf")
        or (known and bool(cfg.known_reply_flag)), contact, unit_state=unit_state, dest_move=dest_move,
        water_cover=water_cover)
    assert len(specs) == n, (len(specs), n)
    return specs


def _unit_feature_specs(label: str, unit: dict | None) -> list[dict]:
    """The UNIT_FEATURES entries ``observation._encode_unit`` writes for one
    unit, named with the unit's own armor locations and weapons."""
    def f(name, desc):
        return {"name": name, "group": label, "desc": desc}

    locs = [a.get("location", f"loc {i}") for i, a in enumerate((unit or {}).get("armor", []))]
    weapons = [w.get("name", f"weapon {i}") for i, w in enumerate((unit or {}).get("weapons", []))]
    out = [f("x", "hex column / board width"), f("y", "hex row / board height")]
    out += [f(f"facing {d}", "one-hot facing") for d in FACINGS]
    out += [f("walk MP", "/ 20"), f("run MP", "/ 20"), f("jump MP", "/ 20"),
            f("heat", "/ 30, clipped at 30"),
            f("prone", "flag"), f("destroyed", "flag"), f("deployed", "flag"), f("retreated", "flag")]
    for i in range(MAX_ARMOR_LOCATIONS):
        loc = locs[i] if i < len(locs) else f"(no location {i})"
        out += [f(f"{loc} armor", "armor / max"), f(f"{loc} internal", "internal structure / max"),
                f(f"{loc} rear armor", "rear armor / max (0 if none)"),
                f(f"{loc} destroyed", "flag: armor and internal both 0")]
    for i in range(MAX_WEAPONS):
        w = weapons[i] if i < len(weapons) else "(no weapon)"
        out.append(f(f"weapon {i} destroyed: {w}", "flag"))
    out += [f("cover at hex", "woods cover at the unit's hex / 2"),
            f("elevation at hex", "elevation at the unit's hex, scaled"),
            f("engine hits", "/ 3"), f("gyro hits", "/ 2"), f("sensor hits", "/ 2")]
    assert len(out) == UNIT_FEATURES, len(out)
    return out


def base_feature_specs(raw_obs: dict, rl_owner: int) -> list[dict]:
    """Names of the OBS_SIZE base (scalar) features, in vector order: RL unit,
    enemy 1..MAX_OPPONENTS, the initiative flag, the tactical features."""
    units = raw_obs.get("units", [])
    rl = next((u for u in units if u.get("owner") == rl_owner), None)
    enemies = [u for u in units if u.get("owner") != rl_owner]
    specs = _unit_feature_specs("Self", rl)
    for i in range(MAX_OPPONENTS):
        specs += _unit_feature_specs(f"Enemy {i + 1}", enemies[i] if i < len(enemies) else None)
    assert GLOBAL_FEATURES == 1 and TACTICAL_FEATURES == 6
    g = "Global / tactical"
    specs += [
        {"name": "RL moves first", "group": g, "desc": "1 if the RL unit moves before the enemy this round"},
        {"name": "distance to enemy", "group": g, "desc": "hex distance to the closest enemy / (W + H)"},
        {"name": "own range quality", "group": g, "desc": "RL weapon effectiveness from the current hex (0–1)"},
        {"name": "enemy range quality", "group": g, "desc": "enemy weapon effectiveness from its hex (0–1)"},
        {"name": "has LOS", "group": g, "desc": "line of sight between the units now"},
        {"name": "relative elevation", "group": g, "desc": "(own − enemy elevation), scaled"},
        {"name": "round", "group": g, "desc": "round number / max_game_rounds"},
    ]
    assert len(specs) == OBS_SIZE, (len(specs), OBS_SIZE)
    return specs


# ---------------------------------------------------------------------------
# Policy outputs
# ---------------------------------------------------------------------------

@torch.no_grad()
def policy_distributions(agent: SpatialHierarchicalAgent, obs_t: torch.Tensor, m: dict) -> dict:
    """Everything the policy heads say about one observation, from the agent's
    own modules with the masking ``get_action_and_value`` applies:

    ``dest_logits`` (n_hexes,) unmasked destination logits, ``dest_logp``
    (n_hexes,) masked log-probabilities, ``legal`` (k,) flat hex indices,
    ``mode_p`` (k, 2) or None, ``facing_p`` (k, M, 6) with M = 2 under
    jump_mode="action" (per mode) else 1 — zero where illegal.
    """
    base, board = agent._split_obs(obs_t)
    hf = agent.spatial_encoder(board)
    dest_logits = agent.dest_head(hf).view(-1, agent.n_hexes)[0]
    dest_mask = m["dest_mask"][0]
    dest_logp = torch.log_softmax(dest_logits.masked_fill(~dest_mask, -1e8), dim=-1)
    legal = dest_mask.nonzero().flatten()
    k = legal.numel()
    feats = hf[0][:, legal // agent.board_w, legal % agent.board_w].T  # (k, C)
    base_k = base.expand(k, -1)

    mode_p = None
    if agent.jump_mode == "action":
        mode_mask = m["mode_mask"][0, legal]                                  # (k, 2)
        mode_logits = agent.mode_head(torch.cat([feats, base_k], -1)).masked_fill(~mode_mask, -1e8)
        mode_p = torch.softmax(mode_logits, -1) * mode_mask
        per_mode = []
        for mode in (0, 1):
            onehot = torch.nn.functional.one_hot(torch.full((k,), mode), 2).float()
            fmask = m["facing_mask"][0, legal, mode]                          # (k, 6)
            logits = agent.facing_head(torch.cat([feats, base_k, onehot], -1)).masked_fill(~fmask, -1e8)
            per_mode.append(torch.softmax(logits, -1) * fmask)
        facing_p = torch.stack(per_mode, 1)                                   # (k, 2, 6)
    else:
        fmask = m["facing_mask"][0, legal]
        logits = agent.facing_head(torch.cat([feats, base_k], -1)).masked_fill(~fmask, -1e8)
        facing_p = (torch.softmax(logits, -1) * fmask).unsqueeze(1)           # (k, 1, 6)
    return {"dest_logits": dest_logits, "dest_logp": dest_logp, "legal": legal,
            "mode_p": mode_p, "facing_p": facing_p, "hex_features": hf, "base": base}


@torch.no_grad()
def displayed_logprob(agent: SpatialHierarchicalAgent, dist: dict, action: np.ndarray, m: dict) -> float:
    """Joint log-probability of ``action`` read off the displayed distributions
    (plus the target head for agent-firing checkpoints) — must equal the
    trainer's ``get_action_and_value`` log-probability."""
    a = [int(v) for v in action]
    hex_idx = a[0]
    row = int((dist["legal"] == hex_idx).nonzero()[0, 0])
    lp = float(dist["dest_logp"][hex_idx])
    i, mode = 1, 0
    if agent.jump_mode == "action":
        mode = a[i]; i += 1
        lp += float(torch.log(dist["mode_p"][row, mode]))
    facing = a[i]; i += 1
    lp += float(torch.log(dist["facing_p"][row, mode, facing]))
    if agent.agent_firing:
        hf, base = dist["hex_features"], dist["base"]
        feats = hf[0, :, hex_idx // agent.board_w, hex_idx % agent.board_w].unsqueeze(0)
        parts = [feats, base]
        if agent.jump_mode == "action":
            parts.append(torch.nn.functional.one_hot(torch.tensor([mode]), 2).float())
        parts.append(torch.nn.functional.one_hot(torch.tensor([facing]), 6).float())
        t_logits = agent.target_head(torch.cat(parts, -1)).masked_fill(~m["target_mask"][0, hex_idx], -1e8)
        lp += float(torch.log_softmax(t_logits, -1)[0, a[i]])
    return lp


def episode_gae(rewards, values, gamma: float, lam: float) -> dict:
    """Return, TD error, GAE advantage and critic target per step of one
    finished episode — ``train_ppo.py``'s GAE loop for a rollout that ends
    with the episode (``nextnonterminal`` 0 after the last step, for a
    termination and a truncation alike, as the trainer treats both)."""
    n = len(rewards)
    ret, delta, adv = [0.0] * n, [0.0] * n, [0.0] * n
    g = last = 0.0
    for t in reversed(range(n)):
        nonterminal = 0.0 if t == n - 1 else 1.0
        next_value = 0.0 if t == n - 1 else values[t + 1]
        delta[t] = rewards[t] + gamma * next_value * nonterminal - values[t]
        adv[t] = last = delta[t] + gamma * lam * nonterminal * last
        ret[t] = g = rewards[t] + gamma * g
    return {"return": ret, "td_error": delta, "advantage": adv,
            "critic_target": [a + v for a, v in zip(adv, values)]}


# ---------------------------------------------------------------------------
# Recording a game
# ---------------------------------------------------------------------------

def _b64(arr, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode("ascii")


def _unit_view(u: dict) -> dict:
    locs = []
    for a in u.get("armor", []):
        locs.append({"loc": a.get("location", "?"),
                     "armor": a.get("armor", 0), "armor_max": a.get("armor_max", 0),
                     "rear": a.get("rear_armor", 0), "rear_max": a.get("rear_armor_max", 0),
                     "internal": max(0, a.get("internal", 0)), "internal_max": a.get("internal_max", 0)})
    return {
        "id": u.get("id"), "owner": u.get("owner"),
        "name": f"{u.get('chassis', '')} {u.get('model', '')}".strip(),
        "x": u.get("x", -1), "y": u.get("y", -1), "facing": u.get("facing", 0),
        "prone": bool(u.get("prone")), "destroyed": bool(u.get("destroyed")),
        "shutdown": bool(u.get("shutdown")), "heat": u.get("heat", 0),
        "armor": sum(l["armor"] + l["rear"] for l in locs),
        "armor_max": sum(l["armor_max"] + l["rear_max"] for l in locs),
        "internal": sum(l["internal"] for l in locs),
        "internal_max": sum(l["internal_max"] for l in locs),
        "locs": locs,
    }


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    return str(o)


def _round_events(entry: dict | None) -> dict | None:
    """The parts of a ``Game.round_log`` entry the page lists for a step."""
    if entry is None:
        return None
    keys = ("round", "initiative", "rl_moves_first", "rl_movement", "opp_movements",
            "rl_firing", "opp_firings", "physical_results", "heat_events")
    out = {k: _jsonable(entry[k]) for k in keys if k in entry}
    out["units_after"] = [_unit_view(u) for u in entry.get("unit_states", [])]
    return out


class Inspector:
    """One checkpoint, its env (rebuilt from the checkpoint's config, as
    ``eval.py`` does) and agent; ``play(seed, mode)`` records a game."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        from megamek_gym.sim.env import MegaMekSimEnv

        self.checkpoint = str(checkpoint)
        cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(self.checkpoint))
        if cfg.backend != "sim":
            raise SystemExit("training_inspector: sim-backend checkpoints only")
        if cfg.normalize_obs:
            raise SystemExit("training_inspector: normalize_obs checkpoints carry no saved observation "
                             "statistics, so the network's real inputs cannot be reproduced")
        cfg.env_index = 0
        self.cfg = cfg
        self.env = MegaMekSimEnv(config=cfg)
        self.agent, self.ckpt, self.device = load_spatial_agent(
            self.checkpoint, board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width,
            device=torch.device(device))
        self.channels = channel_specs(cfg)
        assert len(self.channels) == self.agent.cnn_channels

    # -- one decision ------------------------------------------------------
    def _decide(self, obs: np.ndarray, action_mask: dict, mode: str):
        agent = self.agent
        # exactly the trainer's tensors: float32 observation, bool masks
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
        m = masks_to_tensors(action_mask, self.device)
        kw = {"target_mask": m.get("target_mask"), "mode_mask": m.get("mode_mask")}
        with torch.no_grad():
            if mode == "sample":   # train_ppo.py's rollout call
                action, logprob, entropy, value = agent.get_action_and_value(
                    obs_t, m["dest_mask"], m["facing_mask"], **kw)
            else:                  # eval.py --deterministic, then scored as the PPO update scores it
                action = agent.greedy_action(obs_t, m["dest_mask"], m["facing_mask"], **kw)
                _, logprob, entropy, value = agent.get_action_and_value(
                    obs_t, m["dest_mask"], m["facing_mask"], action=action, **kw)
            greedy = agent.greedy_action(obs_t, m["dest_mask"], m["facing_mask"], **kw)[0].cpu().numpy()
            dist = policy_distributions(agent, obs_t, m)
            action_np = action[0].cpu().numpy()
            shown_lp = displayed_logprob(agent, dist, action_np, m)
            v2 = float(agent.get_value(obs_t)[0, 0])
        logprob, value = float(logprob[0]), float(value[0, 0])
        if abs(shown_lp - logprob) > CONSISTENCY_TOL or abs(v2 - value) > CONSISTENCY_TOL:
            raise RuntimeError(
                f"displayed policy/critic outputs disagree with the trainer's call: "
                f"log-prob {shown_lp} vs {logprob}, value {v2} vs {value}")

        aux_p = None
        if agent.aux_head is not None:
            with torch.no_grad():
                aux_p = torch.softmax(agent.aux_enemy_logits(obs_t, action[:, 0]), -1)[0]
        dest_p = dist["dest_logp"].exp()
        dest_entropy = float(-(dest_p * dist["dest_logp"]).sum())
        n_hex = agent.n_hexes
        modes = dist["facing_p"].shape[1]
        facing_full = np.zeros((n_hex, modes, 6), dtype=np.float32)
        facing_full[dist["legal"].numpy()] = dist["facing_p"].numpy()
        rec = {
            "action": [int(v) for v in action_np],
            "greedy_action": [int(v) for v in greedy],
            "logprob": logprob, "logprob_shown": shown_lp,
            "entropy": float(entropy[0]), "dest_entropy": dest_entropy,
            "value": value,
            "n_legal_hexes": int(dist["legal"].numel()),
            "dest_logits": _b64(dist["dest_logits"].numpy(), np.float32),
            "dest_p": _b64((dest_p * m["dest_mask"][0]).numpy(), np.float32),
            "facing_p": _b64(facing_full, np.float32),
            "dest_mask": _b64(np.asarray(action_mask["dest_mask"]), np.uint8),
            "facing_mask": _b64(np.asarray(action_mask["facing_mask"]), np.uint8),
        }
        if dist["mode_p"] is not None:
            mode_full = np.zeros((n_hex, 2), dtype=np.float32)
            mode_full[dist["legal"].numpy()] = dist["mode_p"].numpy()
            rec["mode_p"] = _b64(mode_full, np.float32)
            rec["mode_mask"] = _b64(np.asarray(action_mask["mode_mask"]), np.uint8)
        if aux_p is not None:
            rec["aux_p"] = _b64(aux_p.numpy(), np.float32)
        return action_np, rec

    # -- one game ----------------------------------------------------------
    def play(self, seed: int, mode: str = "sample") -> dict:
        if mode not in ("sample", "greedy"):
            raise ValueError(mode)
        env, cfg = self.env, self.cfg
        torch.manual_seed(seed)   # the action sampler's stream
        obs, info = env.reset(seed=seed)
        game = env._game
        raw = env._last_raw_obs
        base_specs = base_feature_specs(raw, env._rl_owner)
        w, h = env.board_width, env.board_height
        hexes = [None] * (w * h)
        for hx in raw["board"]["hexes"]:
            hexes[hx["y"] * w + hx["x"]] = {"e": hx.get("elevation", 0), "t": hx.get("terrain", "")}

        steps, rewards, values = [], [], []
        done = bool(raw.get("terminated") or raw.get("truncated"))
        while not done:
            raw = env._last_raw_obs
            action, rec = self._decide(obs, info["action_mask"], mode)
            if env._jump_mode == "action":
                hex_idx, mode_idx, facing_idx = int(action[0]), int(action[1]), int(action[2])
            else:
                hex_idx, mode_idx, facing_idx = int(action[0]), None, int(action[1])
            move = raw["legal_moves"][env._resolve_action_spatial(hex_idx, facing_idx, mode_idx=mode_idx)]
            walk_mp = game.rl_unit.walk_mp
            rec.update({
                "t": len(steps), "round": raw.get("round", 0),
                "rl_moves_first": bool(raw.get("rl_moves_first")),
                "obs": _b64(obs, np.float32),
                "units": [_unit_view(u) for u in raw["units"]],
                "n_legal_moves": len(raw["legal_moves"]),
                "move": {
                    "x": move["dest_x"], "y": move["dest_y"], "facing": move["facing"],
                    "mp_used": move.get("mp_used", 0),
                    "kind": ("jump" if move.get("is_jump") else "sprint" if move.get("is_sprint")
                             else "run" if move.get("mp_used", 0) > walk_mp else "walk"),
                    "success_probability": move.get("success_probability", 1.0),
                    "path": [list(p) for p in move.get("path", ())],
                },
            })
            played_round = game.round
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            entry = next((e for e in reversed(game.round_log) if e["round"] == played_round), None)
            rec.update({
                "reward": float(reward),
                "reward_components": [{"name": n.replace("Reward", ""), "raw": float(r), "weighted": float(wt)}
                                      for n, r, wt in env.reward_fn.last_details],
                "aux_target": int(info["aux_target"]), "aux_valid": int(info["aux_valid"]),
                "events": _round_events(entry),
                "terminated": bool(terminated), "truncated": bool(truncated),
            })
            steps.append(rec)
            rewards.append(float(reward)); values.append(rec["value"])

        post = episode_gae(rewards, values, cfg.gamma, cfg.gae_lambda)
        for t, s in enumerate(steps):
            for key, series in post.items():
                s[key] = series[t]
        outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "UNKNOWN") if steps else "UNKNOWN"
        run_dir = Path(self.checkpoint).resolve().parent.parent
        return {
            "meta": {
                "checkpoint": self.checkpoint,
                "run": self.ckpt.get("run_name") or run_dir.name,
                "global_step": self.ckpt.get("global_step"), "update": self.ckpt.get("update"),
                "seed": seed, "mode": mode,
                "rl_unit": cfg.rl_unit,
                "opponent_unit": cfg.opponent_unit if isinstance(cfg.opponent_unit, str)
                else ", ".join(cfg.opponent_unit),
                "board": cfg.board, "outcome": outcome,
                "rounds": info.get("game_rounds") if steps else 0,
                "episode_return": float(sum(rewards)),
                "gamma": cfg.gamma, "gae_lambda": cfg.gae_lambda,
                "shaping_scale": env.reward_fn.shaping_scale,
                "shaping_anneal_start": cfg.shaping_anneal_start,
                "jump_mode": cfg.jump_mode, "max_game_rounds": cfg.max_game_rounds,
                "rl_owner": env._rl_owner,
                "has_aux": self.agent.aux_head is not None,
                "consistency_tol": CONSISTENCY_TOL,
            },
            "board": {"w": w, "h": h, "hexes": hexes},
            "obs_size": OBS_SIZE, "channels": self.channels, "base": base_specs,
            "steps": steps,
        }


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def build_html(games: list[dict]) -> str:
    payload = json.dumps({"games": games, "facings": FACINGS}, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    return TEMPLATE.read_text().replace("/*__DATA__*/null", payload)


def _open_in_browser(path: str) -> None:
    abs_path = os.path.abspath(path)
    if shutil.which("wslview"):
        subprocess.Popen(["wslview", abs_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    if shutil.which("explorer.exe"):
        try:
            win = subprocess.check_output(["wslpath", "-w", abs_path], text=True).strip()
            subprocess.Popen(["explorer.exe", win], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass
    import webbrowser
    webbrowser.open("file://" + abs_path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", nargs="+", required=True, help="one or more .pt checkpoints")
    p.add_argument("--seeds", nargs="+", type=int, default=[1], help="game seeds (one game per checkpoint x seed)")
    p.add_argument("--mode", choices=("sample", "greedy"), default="sample",
                   help="sample: actions drawn as in a training rollout (default); greedy: eval.py --deterministic")
    p.add_argument("--output", default=str(REPO / "runs" / "viewer" / "training_inspector.html"))
    p.add_argument("--no-open", action="store_true", help="don't open the page in a browser")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(resources.eval_torch_threads())
    games = []
    for ckpt in args.checkpoint:
        insp = Inspector(ckpt)
        for seed in args.seeds:
            g = insp.play(seed, args.mode)
            m = g["meta"]
            print(f"{m['run']} @ {m['global_step']} seed {seed}: {m['outcome']} in {m['rounds']} rounds, "
                  f"{len(g['steps'])} decisions, return {m['episode_return']:+.2f}")
            games.append(g)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(games))
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not args.no_open:
        _open_in_browser(str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
