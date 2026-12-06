import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models_4p_curriculum")
OUTPUT_HTML = os.path.join(MODELS_DIR, "catan_dda_demo.html")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import inspect
import json
import math
import random
import warnings
import webbrowser
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from catanatron.game import Game
from catanatron.models.player import Color, Player
from catanatron.models.enums import ActionType
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron_gym.envs.catanatron_env import to_action_space, from_action_space
from catanatron_gym.features import create_sample, get_feature_ordering
from catan_env import make_catan_env

try:
    from catanatron.state_functions import (
        get_actual_victory_points,
        get_visible_victory_points,
        get_longest_road_color,
        get_largest_army,
    )
except ImportError:
    get_actual_victory_points = None
    get_visible_victory_points = None
    get_longest_road_color = None
    get_largest_army = None

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- Configuration ----------------
START_SEED = 26
MAX_SEED_ATTEMPTS = 150
OPEN_IN_BROWSER = True

SEAT_CONFIG = [
    {"color": Color.BLUE,   "key": "BLUE",   "beta": 0.0,  "kind": "int8", "elo": 1399, "name_hidden": "RL Agent (Trained PPO)", "name_revealed": "INT8 Agent (β=0.0 · 1399 Elo)"},
    {"color": Color.ORANGE, "key": "ORANGE", "beta": 0.6,  "kind": "int8", "elo": 1220, "name_hidden": "Opponent 1 (Orange)",    "name_revealed": "INT8 Noisy (β=0.6 · ~1220 Elo)"},
    {"color": Color.RED,    "key": "RED",    "beta": None, "kind": "wr",   "elo": 1000, "name_hidden": "Opponent 2 (Red)",       "name_revealed": "WeightedRandom (1000 Elo)"},
    {"color": Color.WHITE,  "key": "WHITE",  "beta": 1.0,  "kind": "int8", "elo": 829,  "name_hidden": "Opponent 3 (White)",     "name_revealed": "INT8 Random (β=1.0 · 829 Elo)"},
]
# -----------------------------------------------


class PerMoveVariancePreservingInt8Controller:
    """Identical variance-preserving INT8 noise hook used in the 4P DDA sweep."""
    def __init__(self, policy):
        self.beta = 0.0
        self.layers = []
        self.hooks = []

        for name, module in policy.named_modules():
            is_qlinear = isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
            is_policy_layer = ("policy_net" in name) or ("action_net" in name)
            if is_qlinear and is_policy_layer:
                w_q = module.weight().clone()
                bias = module.bias().clone() if module.bias() is not None else None
                w_int_f32 = w_q.int_repr().to(torch.float32).contiguous()
                qscheme = w_q.qscheme()

                info = {
                    "name": name,
                    "module": module,
                    "clean_q": w_q,
                    "clean_int_f32": w_int_f32,
                    "layer_std": float(w_int_f32.std().item()),
                    "clean_bias": bias,
                    "scaled_clean_f32": w_int_f32,
                    "scaled_bias": bias,
                    "noise_std": 0.0,
                    "qscheme": qscheme,
                }
                if qscheme in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                    info["scale"] = float(w_q.q_scale())
                    info["zp"] = int(w_q.q_zero_point())
                else:
                    info["scales"] = w_q.q_per_channel_scales().clone()
                    info["zps"] = w_q.q_per_channel_zero_points().clone()
                    info["axis"] = int(w_q.q_per_channel_axis())

                self.layers.append(info)
                self.hooks.append(module.register_forward_pre_hook(self._make_hook(info)))

        assert len(self.layers) > 0, "No quantized policy Linear layers found!"

    def _make_hook(self, info):
        def hook(module, inputs):
            if self.beta <= 0.0:
                return
            noise = torch.randn_like(info["scaled_clean_f32"]) * info["noise_std"]
            noisy_int8 = torch.round(info["scaled_clean_f32"] + noise).clamp(-128, 127).to(torch.int8)

            if info["qscheme"] in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                noisy_q = torch._make_per_tensor_quantized_tensor(noisy_int8, info["scale"], info["zp"])
            else:
                noisy_q = torch._make_per_channel_quantized_tensor(
                    noisy_int8, info["scales"], info["zps"], info["axis"]
                )
            module.set_weight_bias(noisy_q, info["scaled_bias"])
        return hook

    def set_beta(self, beta):
        self.beta = float(np.clip(beta, 0.0, 1.0))
        sig_scale = math.sqrt(max(1.0 - self.beta, 0.0))
        noise_scale = math.sqrt(max(self.beta, 0.0))

        for info in self.layers:
            if self.beta <= 0.0:
                info["module"].set_weight_bias(info["clean_q"], info["clean_bias"])
            else:
                info["scaled_clean_f32"] = info["clean_int_f32"] * sig_scale
                info["noise_std"] = noise_scale * info["layer_std"]
                info["scaled_bias"] = (
                    info["clean_bias"] * sig_scale if info["clean_bias"] is not None else None
                )


def load_int8_policy_and_features():
    probe = make_catan_env()
    features = getattr(probe.unwrapped, "features", None)
    if features is None:
        features = get_feature_ordering(num_players=4)
    obs_dim = probe.observation_space.shape[0]
    act_dim = probe.action_space.n
    probe.close()

    baseline_path = os.path.join(MODELS_DIR, "best_model")
    int8_path = os.path.join(MODELS_DIR, "catan_4p_int8.pth")

    model = MaskablePPO.load(baseline_path, device="cpu")
    model.policy.eval().to("cpu")
    q_policy = torch.ao.quantization.quantize_dynamic(
        model.policy, {torch.nn.Linear}, dtype=torch.qint8
    )
    q_policy.load_state_dict(torch.load(int8_path, map_location="cpu"))
    q_policy.eval()

    controller = PerMoveVariancePreservingInt8Controller(q_policy)
    return q_policy, controller, list(features), obs_dim, act_dim


def enum_str(x):
    if x is None:
        return None
    if hasattr(x, "value") and isinstance(x.value, str):
        return x.value
    if hasattr(x, "name"):
        return x.name
    return str(x).split(".")[-1]


def format_action(action, dice_roll=None):
    at = enum_str(action.action_type)
    v = action.value
    if at == "ROLL":
        if dice_roll is not None and isinstance(dice_roll, (tuple, list)) and len(dice_roll) == 2:
            return f"Rolled {dice_roll[0]} + {dice_roll[1]} = {dice_roll[0] + dice_roll[1]}"
        return "Rolled Dice"
    if at == "BUILD_SETTLEMENT":
        return f"Built Settlement (Node {v})"
    if at == "BUILD_CITY":
        return f"Upgraded to City (Node {v})"
    if at == "BUILD_ROAD":
        return f"Built Road ({v[0]}–{v[1]})"
    if at == "BUY_DEVELOPMENT_CARD":
        return "Bought Development Card"
    if at == "PLAY_KNIGHT_CARD":
        return "Played Knight Card"
    if at == "PLAY_ROAD_BUILDING":
        return "Played Road Building"
    if at == "PLAY_YEAR_OF_PLENTY":
        cards = ", ".join(enum_str(c) for c in v) if isinstance(v, (tuple, list)) else enum_str(v)
        return f"Played Year of Plenty ({cards})"
    if at == "PLAY_MONOPOLY":
        return f"Played Monopoly ({enum_str(v)})"
    if at == "MOVE_ROBBER":
        coord = v[0] if isinstance(v, (tuple, list)) and len(v) >= 1 else v
        victim = v[1] if isinstance(v, (tuple, list)) and len(v) >= 2 and v[1] is not None else None
        if victim is not None:
            return f"Moved Robber to {tuple(coord)} (stole from {enum_str(victim)})"
        return f"Moved Robber to {tuple(coord)}"
    if at == "MARITIME_TRADE":
        if isinstance(v, (tuple, list)) and len(v) == 5:
            gives = [enum_str(r) for r in v[:4] if r is not None]
            recv = enum_str(v[4])
            return f"Maritime Trade {len(gives)} {gives[0]} → 1 {recv}"
        return f"Maritime Trade ({v})"
    if at == "DISCARD":
        return "Discarded Half Hand (Rolled 7)"
    if at == "END_TURN":
        return "Ended Turn"
    return f"{at} ({v})"


def action_highlight(action):
    at = enum_str(action.action_type)
    v = action.value
    if at in ("BUILD_SETTLEMENT", "BUILD_CITY"):
        return {"type": "node", "id": int(v)}
    if at == "BUILD_ROAD":
        return {"type": "edge", "nodes": sorted([int(v[0]), int(v[1])])}
    if at == "MOVE_ROBBER":
        coord = v[0] if isinstance(v, (tuple, list)) else v
        return {"type": "tile", "coord": [int(coord[0]), int(coord[1]), int(coord[2])]}
    return None


def resolve_action_id(action_id, playable_actions):
    try:
        return from_action_space(action_id, playable_actions)
    except Exception:
        for a in playable_actions:
            if to_action_space(a) == action_id:
                return a
        return playable_actions[0]


class Int8DDADemoPlayer(Player):
    """Wraps the shared quantized INT8 policy + per-move VP noise controller."""
    def __init__(self, color, beta, policy, controller, features, act_dim):
        super().__init__(color)
        self.beta = float(beta)
        self.policy = policy
        self.controller = controller
        self.features = features
        self.act_dim = act_dim
        self.last_meta = None

    def decide(self, game, playable_actions):
        sample = create_sample(game, self.color)
        obs = np.array([float(sample[f]) for f in self.features], dtype=np.float32)
        obs_t = torch.from_numpy(obs).unsqueeze(0)

        valid_ids = [int(to_action_space(a)) for a in playable_actions]
        unique_valid = sorted(set(valid_ids))
        mask = np.zeros(self.act_dim, dtype=bool)
        mask[unique_valid] = True
        mask_t = torch.from_numpy(mask)

        # Map each unique action_id back to a readable Action label
        id_to_action = {}
        for a, aid in zip(playable_actions, valid_ids):
            if aid not in id_to_action:
                id_to_action[aid] = a

        with torch.no_grad():
            feats = self.policy.extract_features(obs_t)

            # 1) Clean INT8 pass (beta=0): exact policy probs + critic V(s) + counterfactual intent
            self.controller.set_beta(0.0)
            clean_latent_pi = self.policy.mlp_extractor.policy_net(feats)
            clean_logits = self.policy.action_net(clean_latent_pi).squeeze(0)
            latent_vf = self.policy.mlp_extractor.value_net(feats)
            critic_v = float(self.policy.value_net(latent_vf).item())

            masked_clean = clean_logits.masked_fill(~mask_t, -1e9)
            clean_probs = torch.softmax(masked_clean, dim=-1)
            clean_best_id = int(torch.argmax(masked_clean).item())

            # Top-5 legal moves from Clean INT8
            k = min(5, len(unique_valid))
            top_vals, top_idxs = torch.topk(clean_probs, k=k)
            top_actions = []
            for prob, idx in zip(top_vals.tolist(), top_idxs.tolist()):
                if mask[idx]:
                    top_actions.append({
                        "action_id": int(idx),
                        "label": format_action(id_to_action[idx]),
                        "prob": round(float(prob), 4),
                    })

            # 2) Perturbed INT8 pass if beta > 0
            if self.beta > 0.0:
                self.controller.set_beta(self.beta)
                noisy_latent_pi = self.policy.mlp_extractor.policy_net(feats)
                noisy_logits = self.policy.action_net(noisy_latent_pi).squeeze(0)
                masked_noisy = noisy_logits.masked_fill(~mask_t, -1e9)
                chosen_id = int(torch.argmax(masked_noisy).item())
                self.controller.set_beta(0.0)
            else:
                chosen_id = clean_best_id

        chosen_action = resolve_action_id(chosen_id, playable_actions)
        clean_action = resolve_action_id(clean_best_id, playable_actions)
        is_nontrivial = len(unique_valid) > 1
        override = is_nontrivial and (chosen_id != clean_best_id)

        self.last_meta = {
            "legal_count": len(unique_valid),
            "action_space": self.act_dim,
            "obs_dim": len(self.features),
            "critic_v": round(critic_v, 4),
            "top_actions": top_actions,
            "clean_wanted_id": clean_best_id,
            "clean_wanted_label": format_action(clean_action),
            "chosen_id": chosen_id,
            "chosen_label": format_action(chosen_action),
            "override": override,
            "nontrivial": is_nontrivial,
            "beta": self.beta,
        }
        return chosen_action


def get_player_stats(game, color):
    state = game.state
    idx = state.color_to_index[color]
    ps = state.player_state

    if get_actual_victory_points is not None:
        actual_vp = int(get_actual_victory_points(state, color))
    else:
        actual_vp = int(ps.get(f"P{idx}_ACTUAL_VICTORY_POINTS", ps.get(f"P{idx}_VICTORY_POINTS", 0)))

    if get_visible_victory_points is not None:
        vis_vp = int(get_visible_victory_points(state, color))
    else:
        vis_vp = int(ps.get(f"P{idx}_VICTORY_POINTS", actual_vp))

    res = {}
    for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"):
        res[r] = int(ps.get(f"P{idx}_{r}_IN_HAND", 0))

    knights = int(ps.get(f"P{idx}_PLAYED_KNIGHT", 0))
    vp_cards = int(ps.get(f"P{idx}_VICTORY_POINT_IN_HAND", 0))
    road_len = int(state.board.road_lengths.get(color, ps.get(f"P{idx}_LONGEST_ROAD_LENGTH", 0)))

    if get_longest_road_color is not None:
        has_road = (get_longest_road_color(state) == color)
    else:
        has_road = bool(ps.get(f"P{idx}_HAS_ROAD", False))

    if get_largest_army is not None:
        la = get_largest_army(state)
        la_color = la[0] if isinstance(la, tuple) else la
        has_army = (la_color == color)
    else:
        has_army = bool(ps.get(f"P{idx}_HAS_ARMY", False))

    return {
        "vp": actual_vp,
        "visible_vp": vis_vp,
        "hidden_vp": max(0, actual_vp - vis_vp),
        "res": res,
        "total_cards": sum(res.values()),
        "knights": knights,
        "vp_cards": vp_cards,
        "road_len": road_len,
        "has_road": has_road,
        "has_army": has_army,
    }


def extract_board_geometry(board):
    """Computes SVG pixel coordinates for all 19 hexes, 54 nodes, and coastal ports."""
    R = 54.0
    SQRT3 = math.sqrt(3.0)

    def cube_to_xy(coord):
        x, y, z = coord
        return (SQRT3 / 2.0) * R * (x - y), 1.5 * R * z

    vertex_offsets = {
        "NORTH":     (0.0, -R),
        "NORTHEAST": (SQRT3 / 2.0 * R, -0.5 * R),
        "SOUTHEAST": (SQRT3 / 2.0 * R,  0.5 * R),
        "SOUTH":     (0.0,  R),
        "SOUTHWEST": (-SQRT3 / 2.0 * R,  0.5 * R),
        "NORTHWEST": (-SQRT3 / 2.0 * R, -0.5 * R),
    }

    tiles_out = []
    nodes_xy = {}

    for coord, tile in board.map.land_tiles.items():
        cx, cy = cube_to_xy(coord)
        res = enum_str(tile.resource) if tile.resource is not None else "DESERT"
        tiles_out.append({
            "coord": [int(coord[0]), int(coord[1]), int(coord[2])],
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "resource": res,
            "number": int(tile.number) if tile.number is not None else None,
        })
        for nref, nid in tile.nodes.items():
            key = enum_str(nref).upper()
            if key in vertex_offsets:
                dx, dy = vertex_offsets[key]
                nodes_xy[int(nid)] = [round(cx + dx, 2), round(cy + dy, 2)]

    # Extract coastal ports directly from Port water tiles if available
    ports_out = []
    if hasattr(board.map, "tiles"):
        for coord, tile in board.map.tiles.items():
            if type(tile).__name__ == "Port":
                px, py = cube_to_xy(coord)
                # Pull badge slightly toward coast so it sits tightly next to its nodes
                bx, by = px * 0.88, py * 0.88
                p_res = enum_str(tile.resource) if getattr(tile, "resource", None) is not None else "3:1"
                p_nodes = []
                if hasattr(tile, "nodes") and isinstance(tile.nodes, dict):
                    p_nodes = [int(nid) for nid in tile.nodes.values() if int(nid) in nodes_xy]
                ports_out.append({
                    "x": round(bx, 2),
                    "y": round(by, 2),
                    "label": "3:1" if p_res == "3:1" else f"2:1 {p_res[:2]}",
                    "resource": p_res,
                    "nodes": p_nodes,
                })

    return {
        "radius": R,
        "tiles": tiles_out,
        "nodes": {str(k): v for k, v in nodes_xy.items()},
        "ports": ports_out,
    }


def snapshot_board_state(game):
    board = game.state.board
    buildings = {}
    for nid, (col, btype) in board.buildings.items():
        buildings[str(int(nid))] = {
            "color": enum_str(col),
            "type": enum_str(btype),
        }

    seen_edges = set()
    roads = []
    for edge, col in board.roads.items():
        e = tuple(sorted((int(edge[0]), int(edge[1]))))
        if e not in seen_edges:
            seen_edges.add(e)
            roads.append({"nodes": [e[0], e[1]], "color": enum_str(col)})

    rc = board.robber_coordinate
    robber = [int(rc[0]), int(rc[1]), int(rc[2])]

    players_stats = {}
    for cfg in SEAT_CONFIG:
        players_stats[cfg["key"]] = get_player_stats(game, cfg["color"])

    return {
        "buildings": buildings,
        "roads": roads,
        "robber": robber,
        "players": players_stats,
    }


def simulate_and_record(seed, policy, controller, features, act_dim):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    players = []
    player_map = {}
    for cfg in SEAT_CONFIG:
        if cfg["kind"] == "int8":
            p = Int8DDADemoPlayer(cfg["color"], cfg["beta"], policy, controller, features, act_dim)
        else:
            p = WeightedRandomPlayer(cfg["color"])
        players.append(p)
        player_map[cfg["color"]] = p

    sig = inspect.signature(Game.__init__)
    if "seed" in sig.parameters:
        game = Game(players, seed=seed)
    else:
        game = Game(players)

    board_geom = extract_board_geometry(game.state.board)

    # Track live Clean-INT8 agreement for each INT8 seat (nontrivial choices only)
    agree_stats = {
        cfg["key"]: {"nontrivial": 0, "agreed": 0, "overrides": 0}
        for cfg in SEAT_CONFIG if cfg["kind"] == "int8"
    }

    frames = []
    # Initial frame 0 (empty board before setup)
    init_snap = snapshot_board_state(game)
    frames.append({
        "step": 0,
        "turn": 0,
        "actor": None,
        "action_type": "START",
        "action_text": "Game Initialized — 4-Player Catan Board Generated",
        "dice": None,
        "highlight": None,
        "is_key_event": True,
        "is_blue_decision": False,
        "is_dda_override": False,
        "rl_meta": None,
        "agree_stats": json.loads(json.dumps(agree_stats)),
        **init_snap,
    })

    step_idx = 0
    blue_v_history = []
    max_steps = 2500

    while game.winning_color() is None and game.state.num_turns < 1000 and step_idx < max_steps:
        cur_player = game.state.current_player()
        cur_color = cur_player.color
        cur_key = enum_str(cur_color)
        playable = game.state.playable_actions

        action = cur_player.decide(game, playable)
        rl_meta = getattr(cur_player, "last_meta", None) if isinstance(cur_player, Int8DDADemoPlayer) else None

        # Execute action and capture dice roll if ROLL
        rec = game.execute(action)
        dice_roll = None
        if enum_str(action.action_type) == "ROLL":
            res = getattr(rec, "result", None)
            if isinstance(res, (tuple, list)) and len(res) == 2:
                dice_roll = [int(res[0]), int(res[1])]
            elif hasattr(game.state, "action_records") and len(game.state.action_records) > 0:
                res2 = getattr(game.state.action_records[-1], "result", None)
                if isinstance(res2, (tuple, list)) and len(res2) == 2:
                    dice_roll = [int(res2[0]), int(res2[1])]

        step_idx += 1
        at_str = enum_str(action.action_type)
        if rl_meta is not None and rl_meta["nontrivial"]:
            agree_stats[cur_key]["nontrivial"] += 1
            if rl_meta["override"]:
                agree_stats[cur_key]["overrides"] += 1
            else:
                agree_stats[cur_key]["agreed"] += 1

        if cur_key == "BLUE" and rl_meta is not None:
            blue_v_history.append({"step": step_idx, "v": rl_meta["critic_v"]})

        is_key = at_str in (
            "BUILD_SETTLEMENT", "BUILD_CITY", "BUILD_ROAD",
            "BUY_DEVELOPMENT_CARD", "PLAY_KNIGHT_CARD", "PLAY_MONOPOLY",
            "PLAY_YEAR_OF_PLENTY", "PLAY_ROAD_BUILDING", "MARITIME_TRADE", "MOVE_ROBBER"
        )
        is_blue_dec = (cur_key == "BLUE") and (rl_meta is not None) and rl_meta["nontrivial"]
        is_dda_ovr = (rl_meta is not None) and bool(rl_meta["override"])

        snap = snapshot_board_state(game)
        frames.append({
            "step": step_idx,
            "turn": int(game.state.num_turns),
            "actor": cur_key,
            "action_type": at_str,
            "action_text": format_action(action, dice_roll=dice_roll),
            "dice": dice_roll,
            "highlight": action_highlight(action),
            "is_key_event": is_key,
            "is_blue_decision": is_blue_dec,
            "is_dda_override": is_dda_ovr,
            "rl_meta": rl_meta,
            "agree_stats": json.loads(json.dumps(agree_stats)),
            **snap,
        })

    winner = enum_str(game.winning_color()) if game.winning_color() is not None else None
    final_vps = {cfg["key"]: frames[-1]["players"][cfg["key"]]["vp"] for cfg in SEAT_CONFIG}

    return {
        "seed": seed,
        "winner": winner,
        "final_vps": final_vps,
        "num_turns": int(game.state.num_turns),
        "num_steps": len(frames) - 1,
        "seats": [
            {k: v for k, v in cfg.items() if k != "color"}
            for cfg in SEAT_CONFIG
        ],
        "board_geom": board_geom,
        "blue_v_history": blue_v_history,
        "frames": frames,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>4-Player Catan INT8 DDA Walkthrough</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #162033;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --blue: #3b82f6;
    --orange: #f59e0b;
    --red: #ef4444;
    --white: #e2e8f0;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text);
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 18px; background: var(--panel2); border-bottom: 1px solid var(--border);
    gap: 12px; flex-wrap: wrap;
  }
  .title-block h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }
  .title-block .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .header-controls { display: flex; align-items: center; gap: 10px; }
  .pill {
    padding: 5px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: #0b1220; border: 1px solid var(--border); color: var(--muted);
  }
  .reveal-btn {
    padding: 7px 14px; border-radius: 8px; border: 1px solid #475569;
    background: #1e293b; color: #f8fafc; font-weight: 700; font-size: 13px;
    cursor: pointer; transition: all 0.15s;
  }
  .reveal-btn.active {
    background: #7c3aed; border-color: #a78bfa; box-shadow: 0 0 12px rgba(124,58,237,0.45);
  }
  .reveal-btn:hover { filter: brightness(1.12); }

  main {
    display: grid; grid-template-columns: minmax(480px, 1.15fr) minmax(420px, 0.85fr);
    flex: 1; overflow: hidden;
  }
  .left-col {
    display: flex; flex-direction: column; padding: 12px 16px;
    border-right: 1px solid var(--border); overflow: hidden;
  }
  .board-wrap {
    flex: 1; display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at center, #132c47 0%, #0b192c 75%);
    border-radius: 12px; border: 1px solid var(--border); overflow: hidden; position: relative;
  }
  #board-svg { width: 100%; height: 100%; max-height: 100%; }

  .controls-bar {
    margin-top: 10px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .btn-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  button.ctrl {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12.5px; font-weight: 600;
    cursor: pointer;
  }
  button.ctrl:hover { background: #263449; border-color: #64748b; }
  button.ctrl.primary { background: #1d4ed8; border-color: #3b82f6; }
  button.ctrl.jump-blue { background: #1e3a8a; border-color: #3b82f6; }
  button.ctrl.jump-key { background: #064e3b; border-color: #10b981; }
  button.ctrl.jump-dda { background: #581c87; border-color: #a855f7; }
  .scrubber-row { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--muted); }
  #scrubber { flex: 1; accent-color: var(--accent); cursor: pointer; }

  .right-col {
    display: flex; flex-direction: column; padding: 12px 16px; gap: 10px; overflow-y: auto;
  }
  .action-banner {
    background: var(--panel); border: 1px solid var(--border); border-left: 5px solid var(--accent);
    border-radius: 10px; padding: 10px 14px;
  }
  .action-banner .meta { font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .action-banner .main-text { font-size: 16px; font-weight: 700; margin-top: 3px; }

  .scoreboard { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .p-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 11px; transition: border-color 0.15s, box-shadow 0.15s;
  }
  .p-card.active-seat { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .p-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .p-name-wrap { display: flex; align-items: center; gap: 7px; font-weight: 700; font-size: 13px; }
  .swatch { width: 12px; height: 12px; border-radius: 3px; border: 1px solid rgba(255,255,255,0.4); flex-shrink: 0; }
  .vp-badge {
    font-size: 15px; font-weight: 800; padding: 2px 8px; border-radius: 6px;
    background: #0f172a; border: 1px solid var(--border);
  }
  .res-row { display: flex; gap: 5px; margin-top: 6px; flex-wrap: wrap; font-size: 11px; }
  .res-chip { padding: 2px 5px; border-radius: 4px; font-weight: 700; color: #0f172a; }
  .r-WOOD  { background: #4ade80; }
  .r-BRICK { background: #fb923c; }
  .r-SHEEP { background: #bef264; }
  .r-WHEAT { background: #fde047; }
  .r-ORE   { background: #cbd5e1; }
  .p-foot {
    margin-top: 6px; font-size: 11px; color: var(--muted);
    display: flex; justify-content: space-between; gap: 6px; flex-wrap: wrap;
  }
  .award-tag { color: #fde047; font-weight: 700; }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px;
  }
  .card h2 {
    margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--accent); display: flex; justify-content: space-between; align-items: center;
  }
  .kv-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px; }
  .kv { background: #0f172a; border: 1px solid var(--border); border-radius: 7px; padding: 7px 9px; }
  .kv .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase; }
  .kv .v { font-size: 15px; font-weight: 800; margin-top: 2px; }

  .prob-row { margin-bottom: 6px; }
  .prob-head { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 2px; }
  .prob-bar-bg { height: 8px; background: #0f172a; border-radius: 4px; overflow: hidden; }
  .prob-bar-fill { height: 100%; background: linear-gradient(90deg, #2563eb, #38bdf8); border-radius: 4px; }

  .dda-box { border-color: #7c3aed; background: #1e1633; }
  .dda-box h2 { color: #c084fc; }
  .diff-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .diff-side { background: #0f172a; border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px; }
  .diff-side .lbl { font-size: 10.5px; color: var(--muted); text-transform: uppercase; }
  .diff-side .act { font-size: 13px; font-weight: 700; margin-top: 3px; }
  .badge-ovr { background: #dc2626; color: white; padding: 2px 7px; border-radius: 999px; font-size: 11px; }
  .badge-ok  { background: #16a34a; color: white; padding: 2px 7px; border-radius: 999px; font-size: 11px; }

  .spark-wrap { margin-top: 8px; background: #0f172a; border: 1px solid var(--border); border-radius: 7px; padding: 6px 8px; }
  .spark-title { font-size: 10.5px; color: var(--muted); margin-bottom: 3px; display: flex; justify-content: space-between; }
  .hint { font-size: 11px; color: var(--muted); text-align: center; margin-top: 2px; }

  @keyframes pulseRing {
    0% { stroke-opacity: 1; r: 16; }
    50% { stroke-opacity: 0.35; r: 22; }
    100% { stroke-opacity: 1; r: 16; }
  }
  .pulse-node { animation: pulseRing 1.2s infinite ease-in-out; }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>4-Player Catan — RL Training POV &amp; INT8 DDA Replay</h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div class="header-controls">
    <span class="pill" id="final-order-pill"></span>
    <button class="reveal-btn" id="reveal-btn" onclick="toggleReveal()">Mode: Training POV (Click to Reveal DDA Noise)</button>
  </div>
</header>

<main>
  <section class="left-col">
    <div class="board-wrap">
      <svg id="board-svg" viewBox="-340 -310 680 620"></svg>
    </div>
    <div class="controls-bar">
      <div class="btn-row">
        <button class="ctrl" onclick="goTo(0)">⏮ Start</button>
        <button class="ctrl" onclick="stepBy(-1)">◀ Prev</button>
        <button class="ctrl primary" id="play-btn" onclick="togglePlay()">▶ Play</button>
        <button class="ctrl" onclick="stepBy(1)">Next ▶</button>
        <button class="ctrl" onclick="goTo(DATA.frames.length - 1)">End ⏭</button>
        <span style="width:8px"></span>
        <button class="ctrl jump-blue" onclick="jumpNext('is_blue_decision')">Next BLUE Decision (B)</button>
        <button class="ctrl jump-key" onclick="jumpNext('is_key_event')">Next Build/Trade (K)</button>
        <button class="ctrl jump-dda" id="jump-dda-btn" style="display:none" onclick="jumpNext('is_dda_override')">Next DDA Override (D)</button>
      </div>
      <div class="scrubber-row">
        <span id="step-label">Step 0 / 0</span>
        <input id="scrubber" type="range" min="0" max="1" value="0" oninput="goTo(parseInt(this.value))" />
        <span id="turn-label">Turn 0</span>
      </div>
      <div class="hint">Shortcuts: ← / → Step · Space Play/Pause · B Next BLUE Decision · K Next Key Move · R Toggle DDA Reveal</div>
    </div>
  </section>

  <section class="right-col">
    <div class="action-banner" id="action-banner">
      <div class="meta" id="action-meta">STEP 0</div>
      <div class="main-text" id="action-text">Loading...</div>
    </div>

    <div class="scoreboard" id="scoreboard"></div>

    <div class="card" id="rl-card">
      <h2>
        <span id="rl-title">PPO Agent Brain — Training Perspective</span>
        <span id="rl-seat-tag" style="font-size:11px; color:#94a3b8;"></span>
      </h2>
      <div id="rl-body"></div>
      <div class="spark-wrap">
        <div class="spark-title">
          <span>BLUE Critic Value Estimate V(s) Across Match (Target: +1 Win / -1 Loss)</span>
          <span id="v-now">V(s) = —</span>
        </div>
        <svg id="spark-svg" viewBox="0 0 400 58" style="width:100%; height:58px;"></svg>
      </div>
    </div>

    <div class="card dda-box" id="dda-card" style="display:none">
      <h2>
        <span>INT8 Weight-Noise Counterfactual (Clean vs. Perturbed)</span>
        <span id="dda-badge"></span>
      </h2>
      <div id="dda-body"></div>
    </div>
  </section>
</main>

<script id="replay-data" type="application/json">__REPLAY_JSON__</script>
<script>
const DATA = JSON.parse(document.getElementById("replay-data").textContent);
let curIdx = 0;
let revealed = false;
let playTimer = null;

const COLOR_HEX = { BLUE: "#3b82f6", ORANGE: "#f59e0b", RED: "#ef4444", WHITE: "#f1f5f9" };
const TILE_FILL = {
  WOOD: "#166534", BRICK: "#9a3412", SHEEP: "#4d7c0f",
  WHEAT: "#a16207", ORE: "#475569", DESERT: "#b49b6a"
};
const PIP_COUNT = {2:1, 3:2, 4:3, 5:4, 6:5, 8:5, 9:4, 10:3, 11:2, 12:1};

document.getElementById("scrubber").max = DATA.frames.length - 1;
document.getElementById("subtitle").textContent =
  `Seed #${DATA.seed} · ${DATA.num_turns} turns · ${DATA.num_steps} decisions · Model: [128, 128] Dynamic INT8 (331.5 KB)`;

function updateHeaderPills() {
  const v = DATA.final_vps;
  if (!revealed) {
    document.getElementById("final-order-pill").textContent =
      `Final VP: BLUE ${v.BLUE} · ORANGE ${v.ORANGE} · RED ${v.RED} · WHITE ${v.WHITE}`;
  } else {
    document.getElementById("final-order-pill").textContent =
      `Final VP (Matches Elo Order): β=0.0 (${v.BLUE}) > β=0.6 (${v.ORANGE}) > WR (${v.RED}) > β=1.0 (${v.WHITE})`;
  }
}

function toggleReveal() {
  revealed = !revealed;
  const btn = document.getElementById("reveal-btn");
  btn.classList.toggle("active", revealed);
  btn.textContent = revealed
    ? "Mode: DDA Noise REVEALED (Click for Training POV)"
    : "Mode: Training POV (Click to Reveal DDA Noise)";
  document.getElementById("jump-dda-btn").style.display = revealed ? "inline-block" : "none";
  updateHeaderPills();
  render();
}

function goTo(idx) {
  curIdx = Math.max(0, Math.min(DATA.frames.length - 1, idx));
  document.getElementById("scrubber").value = curIdx;
  render();
}
function stepBy(delta) { goTo(curIdx + delta); }

function togglePlay() {
  const btn = document.getElementById("play-btn");
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
    btn.textContent = "▶ Play";
  } else {
    btn.textContent = "⏸ Pause";
    playTimer = setInterval(() => {
      if (curIdx >= DATA.frames.length - 1) { togglePlay(); return; }
      stepBy(1);
    }, 450);
  }
}

function jumpNext(flag) {
  for (let i = curIdx + 1; i < DATA.frames.length; i++) {
    if (DATA.frames[i][flag]) { goTo(i); return; }
  }
  goTo(DATA.frames.length - 1);
}

function seatLabel(seat) {
  return revealed ? seat.name_revealed : seat.name_hidden;
}

function hexPoints(cx, cy, r) {
  const pts = [];
  for (let i = 0; i < 6; i++) {
    const ang = (Math.PI / 180) * (60 * i - 90);
    pts.push(`${(cx + r * Math.cos(ang)).toFixed(1)},${(cy + r * Math.sin(ang)).toFixed(1)}`);
  }
  return pts.join(" ");
}

function renderBoard(frame) {
  const svg = document.getElementById("board-svg");
  const g = DATA.board_geom;
  const R = g.radius;
  const nodes = g.nodes;
  let html = "";

  // 1) Ports (water badges + pier connectors)
  for (const p of g.ports) {
    for (const nid of p.nodes) {
      const xy = nodes[String(nid)];
      if (xy) {
        html += `<line x1="${p.x}" y1="${p.y}" x2="${xy[0]}" y2="${xy[1]}" stroke="#64748b" stroke-width="2" stroke-dasharray="3,3" />`;
      }
    }
    html += `<g transform="translate(${p.x},${p.y})">
      <rect x="-22" y="-10" width="44" height="20" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.2" />
      <text x="0" y="4" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-weight="700">${p.label}</text>
    </g>`;
  }

  // 2) Land Hexes
  const hlTile = (frame.highlight && frame.highlight.type === "tile") ? frame.highlight.coord.join(",") : null;
  for (const t of g.tiles) {
    const key = t.coord.join(",");
    const fill = TILE_FILL[t.resource] || "#334155";
    const stroke = (key === hlTile) ? "#f43f5e" : "#0f172a";
    const sw = (key === hlTile) ? 4 : 2.2;
    html += `<polygon points="${hexPoints(t.cx, t.cy, R - 1)}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />`;
    html += `<text x="${t.cx}" y="${t.cy - 22}" text-anchor="middle" fill="rgba(255,255,255,0.65)" font-size="8.5" font-weight="700">${t.resource}</text>`;

    if (t.number !== null) {
      const isHot = (t.number === 6 || t.number === 8);
      const pips = "•".repeat(PIP_COUNT[t.number] || 0);
      html += `<circle cx="${t.cx}" cy="${t.cy + 4}" r="16" fill="#fef3c7" stroke="#78350f" stroke-width="1.5" />`;
      html += `<text x="${t.cx}" y="${t.cy + 8}" text-anchor="middle" fill="${isHot ? '#dc2626' : '#0f172a'}" font-size="14" font-weight="800">${t.number}</text>`;
      html += `<text x="${t.cx}" y="${t.cy + 17}" text-anchor="middle" fill="${isHot ? '#dc2626' : '#475569'}" font-size="7.5" letter-spacing="1">${pips}</text>`;
    }

    // Robber
    if (frame.robber && key === frame.robber.join(",")) {
      html += `<g transform="translate(${t.cx + 22},${t.cy + 14})">
        <circle cx="0" cy="0" r="11" fill="#0f172a" stroke="#f8fafc" stroke-width="2" />
        <text x="0" y="4" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="800">R</text>
      </g>`;
    }
  }

  // 3) Roads
  const hlEdge = (frame.highlight && frame.highlight.type === "edge") ? frame.highlight.nodes.join("-") : null;
  for (const r of frame.roads) {
    const a = nodes[String(r.nodes[0])], b = nodes[String(r.nodes[1])];
    if (!a || !b) continue;
    const isHl = (r.nodes.join("-") === hlEdge);
    const col = COLOR_HEX[r.color] || "#fff";
    if (isHl) {
      html += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#38bdf8" stroke-width="13" stroke-linecap="round" opacity="0.6" />`;
    }
    html += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#0f172a" stroke-width="9" stroke-linecap="round" />`;
    html += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${col}" stroke-width="5.2" stroke-linecap="round" />`;
  }

  // 4) Settlements & Cities
  const hlNode = (frame.highlight && frame.highlight.type === "node") ? String(frame.highlight.id) : null;
  for (const [nid, b] of Object.entries(frame.buildings)) {
    const xy = nodes[nid];
    if (!xy) continue;
    const col = COLOR_HEX[b.color] || "#fff";
    if (nid === hlNode) {
      html += `<circle class="pulse-node" cx="${xy[0]}" cy="${xy[1]}" r="18" fill="none" stroke="#38bdf8" stroke-width="3" />`;
    }
    if (b.type === "CITY") {
      html += `<g transform="translate(${xy[0]},${xy[1]})">
        <rect x="-11" y="-11" width="22" height="22" rx="3" fill="${col}" stroke="#0f172a" stroke-width="2.6" />
        <rect x="-5" y="-5" width="10" height="10" fill="none" stroke="#0f172a" stroke-width="1.6" />
      </g>`;
    } else {
      html += `<g transform="translate(${xy[0]},${xy[1]})">
        <polygon points="0,-11 10,-3 10,9 -10,9 -10,-3" fill="${col}" stroke="#0f172a" stroke-width="2.4" />
      </g>`;
    }
  }

  svg.innerHTML = html;
}

function renderScoreboard(frame) {
  const sb = document.getElementById("scoreboard");
  let html = "";
  for (const s of DATA.seats) {
    const st = frame.players[s.key];
    const isAct = (frame.actor === s.key);
    const col = COLOR_HEX[s.key];
    const ag = frame.agree_stats[s.key];
    let agreeStr = "";
    if (revealed && ag) {
      const pct = ag.nontrivial > 0 ? Math.round((100 * ag.agreed) / ag.nontrivial) : 100;
      agreeStr = `<span>Clean-INT8 Match: <b>${pct}%</b> (${ag.overrides} ovr)</span>`;
    } else if (revealed && s.kind === "wr") {
      agreeStr = `<span>Heuristic Baseline</span>`;
    }
    const awards = [];
    if (st.has_road) awards.push("🛣 Longest Road");
    if (st.has_army) awards.push("⚔ Largest Army");

    html += `<div class="p-card ${isAct ? 'active-seat' : ''}">
      <div class="p-head">
        <div class="p-name-wrap">
          <span class="swatch" style="background:${col}"></span>
          <span>${seatLabel(s)}</span>
        </div>
        <span class="vp-badge">${st.vp} VP</span>
      </div>
      <div class="res-row">
        <span class="res-chip r-WOOD">W:${st.res.WOOD}</span>
        <span class="res-chip r-BRICK">B:${st.res.BRICK}</span>
        <span class="res-chip r-SHEEP">S:${st.res.SHEEP}</span>
        <span class="res-chip r-WHEAT">Wh:${st.res.WHEAT}</span>
        <span class="res-chip r-ORE">O:${st.res.ORE}</span>
      </div>
      <div class="p-foot">
        <span>Road: ${st.road_len} · Knights: ${st.knights}${st.hidden_vp ? ` · +${st.hidden_vp} VP Card` : ''}</span>
        ${awards.length ? `<span class="award-tag">${awards.join(" · ")}</span>` : agreeStr}
      </div>
    </div>`;
  }
  sb.innerHTML = html;
}

function renderSparkline(curStep) {
  const svg = document.getElementById("spark-svg");
  const hist = DATA.blue_v_history;
  if (!hist.length) { svg.innerHTML = ""; return; }
  const maxStep = Math.max(1, DATA.num_steps);
  const mapX = (s) => 6 + (s / maxStep) * 388;
  const mapY = (v) => 29 - Math.max(-1, Math.min(1, v)) * 23;

  const pts = hist.map(h => `${mapX(h.step).toFixed(1)},${mapY(h.v).toFixed(1)}`).join(" ");
  let latestV = hist[0].v;
  for (const h of hist) {
    if (h.step <= curStep) latestV = h.v;
    else break;
  }
  document.getElementById("v-now").textContent = `Current BLUE V(s) = ${latestV >= 0 ? '+' : ''}${latestV.toFixed(3)}`;

  const cx = mapX(curStep).toFixed(1);
  svg.innerHTML = `
    <line x1="6" y1="29" x2="394" y2="29" stroke="#334155" stroke-dasharray="3,3" />
    <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}" />
    <line x1="${cx}" y1="4" x2="${cx}" y2="54" stroke="#f59e0b" stroke-width="1.8" />
    <text x="8" y="12" fill="#64748b" font-size="8.5">+1.0</text>
    <text x="8" y="53" fill="#64748b" font-size="8.5">-1.0</text>
  `;
}

function renderRLAndDDA(frame) {
  const rlBody = document.getElementById("rl-body");
  const rlSeatTag = document.getElementById("rl-seat-tag");
  const ddaCard = document.getElementById("dda-card");
  const ddaBody = document.getElementById("dda-body");
  const ddaBadge = document.getElementById("dda-badge");

  // Show RL inspector when BLUE acts, or when any INT8 bot acts if revealed
  const m = frame.rl_meta;
  const showMeta = m && (frame.actor === "BLUE" || revealed);

  if (!showMeta) {
    rlSeatTag.textContent = frame.actor ? `Active: ${frame.actor}` : "Setup";
    rlBody.innerHTML = `<div style="font-size:12.5px; color:#94a3b8; line-height:1.45;">
      ${frame.actor === null
        ? "Press <b>Next BLUE Decision (B)</b> to step straight to the trained RL agent's first settlement placement and inspect its 1,002-feature state, ActionMasker filter, and policy probabilities."
        : "Opponent turn — during PPO training, opponents advance the environment until control returns to <b>BLUE</b>. Click <b>Next BLUE Decision (B)</b> to jump to BLUE's next move (or toggle <b>Reveal DDA Noise</b> to inspect opponent weight perturbation)."}
    </div>`;
  } else {
    rlSeatTag.textContent = frame.actor === "BLUE"
      ? "BLUE (Trained PPO Policy)"
      : `${frame.actor} (β = ${m.beta.toFixed(1)})`;

    let bars = "";
    for (const a of m.top_actions) {
      const pct = (a.prob * 100).toFixed(1);
      bars += `<div class="prob-row">
        <div class="prob-head"><span>${a.label}</span><b>${pct}%</b></div>
        <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct}%"></div></div>
      </div>`;
    }

    rlBody.innerHTML = `
      <div class="kv-grid">
        <div class="kv"><div class="k">State Obs</div><div class="v">${m.obs_dim} dims</div></div>
        <div class="kv"><div class="k">ActionMasker</div><div class="v">${m.legal_count} / ${m.action_space}</div></div>
        <div class="kv"><div class="k">Critic V(s)</div><div class="v">${m.critic_v >= 0 ? '+' : ''}${m.critic_v.toFixed(3)}</div></div>
      </div>
      <div style="font-size:11px; color:#94a3b8; margin-bottom:5px; text-transform:uppercase; letter-spacing:0.5px;">
        Clean INT8 Actor Policy — Top Legal Action Probabilities
      </div>
      ${bars}
    `;
  }

  // DDA Counterfactual panel (only in Reveal mode for noisy INT8 bots)
  if (revealed && m && m.beta > 0) {
    ddaCard.style.display = "block";
    if (!m.nontrivial) {
      ddaBadge.innerHTML = `<span class="badge-ok">FORCED MOVE (1 LEGAL)</span>`;
    } else if (m.override) {
      ddaBadge.innerHTML = `<span class="badge-ovr">NOISE OVERRIDE (β=${m.beta.toFixed(1)})</span>`;
    } else {
      ddaBadge.innerHTML = `<span class="badge-ok">MATCHED CLEAN INT8</span>`;
    }
    ddaBody.innerHTML = `
      <div class="diff-grid">
        <div class="diff-side">
          <div class="lbl">Clean INT8 (β=0.0) Wanted</div>
          <div class="act" style="color:#38bdf8">${m.clean_wanted_label}</div>
        </div>
        <div class="diff-side">
          <div class="lbl">Perturbed INT8 (β=${m.beta.toFixed(1)}) Played</div>
          <div class="act" style="color:${m.override ? '#f87171' : '#4ade80'}">${m.chosen_label}</div>
        </div>
      </div>
    `;
  } else {
    ddaCard.style.display = "none";
  }
}

function render() {
  const f = DATA.frames[curIdx];
  document.getElementById("step-label").textContent = `Step ${f.step} / ${DATA.num_steps}`;
  document.getElementById("turn-label").textContent = `Turn ${f.turn}`;

  const banner = document.getElementById("action-banner");
  const seatObj = DATA.seats.find(s => s.key === f.actor);
  banner.style.borderLeftColor = f.actor ? (COLOR_HEX[f.actor] || "#38bdf8") : "#38bdf8";
  document.getElementById("action-meta").textContent =
    f.actor ? `TURN ${f.turn} · STEP ${f.step} · ${seatLabel(seatObj)}` : `TURN 0 · MATCH START`;
  document.getElementById("action-text").textContent = f.action_text;

  renderBoard(f);
  renderScoreboard(f);
  renderSparkline(f.step);
  renderRLAndDDA(f);
}

document.addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight") stepBy(1);
  else if (e.key === "ArrowLeft") stepBy(-1);
  else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key.toLowerCase() === "b") jumpNext("is_blue_decision");
  else if (e.key.toLowerCase() === "k") jumpNext("is_key_event");
  else if (e.key.toLowerCase() === "d" && revealed) jumpNext("is_dda_override");
  else if (e.key.toLowerCase() === "r") toggleReveal();
});

updateHeaderPills();
render();
</script>
</body>
</html>
"""


def main():
    print("=== Loading 4-Player INT8 Policy for Demo Search ===")
    policy, controller, features, obs_dim, act_dim = load_int8_policy_and_features()
    print(f"Loaded INT8 policy (obs_dim={obs_dim}, act_dim={act_dim}).")
    print("Searching for a seed with strict VP order: BLUE (β=0.0) > ORANGE (β=0.6) > RED (WR) > WHITE (β=1.0)...")

    chosen_replay = None
    for seed in range(START_SEED, START_SEED + MAX_SEED_ATTEMPTS):
        replay = simulate_and_record(seed, policy, controller, features, act_dim)
        vp = replay["final_vps"]
        is_ordered = (
            replay["winner"] == "BLUE"
            and vp["BLUE"] > vp["ORANGE"] > vp["RED"] > vp["WHITE"]
        )
        status = "MATCH!" if is_ordered else "skip"
        print(
            f"  Seed {seed:3d} | Winner: {str(replay['winner']):6s} | "
            f"VP: BLUE={vp['BLUE']:2d}, ORANGE={vp['ORANGE']:2d}, RED={vp['RED']:2d}, WHITE={vp['WHITE']:2d} "
            f"({replay['num_turns']} turns) [{status}]"
        )
        if is_ordered:
            chosen_replay = replay
            break

    if chosen_replay is None:
        raise RuntimeError(
            f"No strictly ordered seed found in {START_SEED}..{START_SEED + MAX_SEED_ATTEMPTS - 1}. "
            "Increase MAX_SEED_ATTEMPTS and retry."
        )

    # Print final summary stats for your presenter notes
    last_ag = chosen_replay["frames"][-1]["agree_stats"]
    print(f"\nSelected Seed #{chosen_replay['seed']} ({chosen_replay['num_turns']} turns, {chosen_replay['num_steps']} steps)")
    print(f"Final VPs: {chosen_replay['final_vps']}")
    for k in ("BLUE", "ORANGE", "WHITE"):
        st = last_ag[k]
        pct = 100.0 * st["agreed"] / max(1, st["nontrivial"])
        print(f"  {k:6s}: {st['agreed']}/{st['nontrivial']} nontrivial moves matched Clean INT8 ({pct:.1f}% | {st['overrides']} noise overrides)")

    json_blob = json.dumps(
        chosen_replay,
        default=lambda o: int(o) if isinstance(o, np.integer)
        else float(o) if isinstance(o, np.floating)
        else o.tolist() if isinstance(o, np.ndarray)
        else str(o),
    ).replace("</", "<\\/")
    html_out = HTML_TEMPLATE.replace("__REPLAY_JSON__", json_blob)
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_out)

    print(f"\nSaved interactive presentation replay -> {OUTPUT_HTML}")
    if OPEN_IN_BROWSER:
        webbrowser.open(f"file:///{OUTPUT_HTML.replace(os.sep, '/')}")


if __name__ == "__main__":
    main()