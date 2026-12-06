import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models_4p_curriculum")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import json
import math
import random
import time
import warnings
import multiprocessing as mp
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sb3_contrib import MaskablePPO
from catan_env import make_catan_env, default_4p_enemies

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- Configuration ----------------
GAMES_PER_LEVEL = 1500   # ~±19 Elo 95% CI (~2–3 hrs total); use 1000 for ~1.5 hrs or 2000 for ~3.5 hrs
NUM_WORKERS = 8          # Matches 8 physical cores with comfortable RAM headroom for [128, 128]
BETAS = [0.00, 0.20, 0.40, 0.55, 0.65, 0.72, 0.78, 0.84, 0.89, 0.93, 0.96, 0.98, 0.99, 1.00]
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "int8_vp_dda_4p_checkpoint.json")
RESULTS_PATH = os.path.join(MODELS_DIR, "int8_vp_dda_4p_results.json")
PLOT_PATH = os.path.join(MODELS_DIR, "int8_vp_dda_4p_sigmoid.png")
# -----------------------------------------------

_WORKER_ENV = None
_WORKER_MODEL = None
_WORKER_CONTROLLER = None


class PerMoveVariancePreservingInt8Controller:
    """
    Applies variance-preserving discrete INT8 noise on every forward pass:
        W'_int8 = clamp(round(sqrt(1 - beta) * W_int8 + sqrt(beta) * N(0, std_W^2)), -128, 127)
        b'      = sqrt(1 - beta) * b
    """
    def __init__(self, policy, verbose=False):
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
        if verbose:
            total_w = sum(l["clean_int_f32"].numel() for l in self.layers)
            print(f"Hooked {len(self.layers)} INT8 policy layers ({total_w:,} weights):")
            for l in self.layers:
                print(f"  - {l['name']:30s} shape={tuple(l['clean_int_f32'].shape)}  int8_std={l['layer_std']:.2f}")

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


def load_int8_model():
    baseline_path = os.path.join(MODELS_DIR, "best_model")
    int8_path = os.path.join(MODELS_DIR, "catan_4p_int8.pth")

    model = MaskablePPO.load(baseline_path, device="cpu")
    model.policy.eval().to("cpu")
    q_policy = torch.ao.quantization.quantize_dynamic(
        model.policy, {torch.nn.Linear}, dtype=torch.qint8
    )
    q_policy.load_state_dict(torch.load(int8_path, map_location="cpu"))
    model.policy = q_policy
    return model


def _init_worker():
    global _WORKER_ENV, _WORKER_MODEL, _WORKER_CONTROLLER
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _WORKER_ENV = make_catan_env(enemies=default_4p_enemies())
    _WORKER_MODEL = load_int8_model()
    _WORKER_CONTROLLER = PerMoveVariancePreservingInt8Controller(_WORKER_MODEL.policy, verbose=False)


def _run_chunk(args):
    beta, n_games, seed = args
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    _WORKER_CONTROLLER.set_beta(beta)
    wins = 0
    total_moves = 0

    for _ in range(n_games):
        obs, _ = _WORKER_ENV.reset()
        done = False
        while not done:
            action_masks = _WORKER_ENV.action_masks()
            action, _ = _WORKER_MODEL.predict(obs, action_masks=action_masks, deterministic=True)
            total_moves += 1
            obs, reward, terminated, truncated, _ = _WORKER_ENV.step(action)
            done = terminated or truncated
        if reward > 0:
            wins += 1

    return wins, n_games, total_moves


def benchmark_single_thread_latency(num_games=10):
    """Measures single-core FP32 vs. clean INT8 vs. per-move VP-noise INT8 latency."""
    torch.set_num_threads(1)
    env = make_catan_env(enemies=default_4p_enemies())

    # FP32 baseline latency
    fp32_model = MaskablePPO.load(os.path.join(MODELS_DIR, "best_model"), device="cpu")
    fp32_model.policy.eval()

    latencies = {}
    moves, t_pred = 0, 0.0
    for _ in range(num_games):
        obs, _ = env.reset()
        done = False
        while not done:
            masks = env.action_masks()
            t0 = time.perf_counter()
            action, _ = fp32_model.predict(obs, action_masks=masks, deterministic=True)
            t_pred += time.perf_counter() - t0
            moves += 1
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    latencies["fp32_ms"] = (t_pred / max(moves, 1)) * 1000.0

    # INT8 clean & per-move noisy latency
    int8_model = load_int8_model()
    controller = PerMoveVariancePreservingInt8Controller(int8_model.policy, verbose=True)

    for label, beta in [("clean_int8_ms", 0.0), ("vp_noisy_int8_ms", 0.5)]:
        controller.set_beta(beta)
        moves, t_pred = 0, 0.0
        for _ in range(num_games):
            obs, _ = env.reset()
            done = False
            while not done:
                masks = env.action_masks()
                t0 = time.perf_counter()
                action, _ = int8_model.predict(obs, action_masks=masks, deterministic=True)
                t_pred += time.perf_counter() - t0
                moves += 1
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
        latencies[label] = (t_pred / max(moves, 1)) * 1000.0

    env.close()
    print(
        f"Single-core latency ({num_games} games): "
        f"FP32 = {latencies['fp32_ms']:.3f} ms/move | "
        f"Clean INT8 = {latencies['clean_int8_ms']:.3f} ms/move | "
        f"Per-Move VP Noise = {latencies['vp_noisy_int8_ms']:.3f} ms/move"
    )
    return latencies


def winrate_to_elo_4p(p):
    """4-Player Plackett-Luce Elo vs. 3x 1000-rated heuristic bots (25% WR = 1000 Elo)."""
    p_clipped = float(np.clip(p, 0.001, 0.999))
    return 1000.0 + 400.0 * math.log10((3.0 * p_clipped) / (1.0 - p_clipped))


def elo_4p_to_winrate_pct(elo):
    r = np.power(10.0, (np.asarray(elo, dtype=np.float64) - 1000.0) / 400.0)
    return 100.0 * (r / (3.0 + r))


def winrate_pct_to_elo_4p(wr_pct):
    p = np.clip(np.asarray(wr_pct, dtype=np.float64) / 100.0, 0.001, 0.999)
    return 1000.0 + 400.0 * np.log10((3.0 * p) / (1.0 - p))


def sigmoid_4pl(beta, a, b, c, d):
    beta = np.asarray(beta, dtype=np.float64)
    return d + (a - d) / (1.0 + np.power(np.maximum(beta, 0.0) / c, b))


def inverse_sigmoid_4pl(target_elo, a, b, c, d):
    ratio = (a - target_elo) / (target_elo - d)
    return float(c * (ratio ** (1.0 / b)))


def evaluate_beta_parallel(pool, beta, total_games, base_seed):
    n_chunks = NUM_WORKERS * 4
    base_chunk = total_games // n_chunks
    remainder = total_games % n_chunks
    tasks = [
        (float(beta), base_chunk + (1 if i < remainder else 0), base_seed + i)
        for i in range(n_chunks)
        if (base_chunk + (1 if i < remainder else 0)) > 0
    ]

    t0 = time.perf_counter()
    total_wins, total_played, total_moves = 0, 0, 0

    for wins, played, moves in pool.imap_unordered(_run_chunk, tasks):
        total_wins += wins
        total_played += played
        total_moves += moves

    elapsed = time.perf_counter() - t0
    wr = total_wins / total_played
    se_wr = math.sqrt(max(wr * (1.0 - wr), 1e-8) / total_played)
    elo_mean = winrate_to_elo_4p(wr)
    elo_low = winrate_to_elo_4p(wr - 1.96 * se_wr)
    elo_high = winrate_to_elo_4p(wr + 1.96 * se_wr)
    elo_se = max((elo_high - elo_low) / (2.0 * 1.96), 3.0)

    print(
        f"beta={beta:5.3f} | Win Rate: {wr:6.2%} ({total_wins:4d}/{total_played}) | "
        f"4P Elo: {elo_mean:6.1f} [{elo_low:5.0f}, {elo_high:5.0f}] | "
        f"{elapsed:5.1f}s ({total_played / elapsed:.1f} games/s)"
    )
    return {
        "beta": float(beta),
        "games": int(total_played),
        "wins": int(total_wins),
        "win_rate": float(wr),
        "elo": float(elo_mean),
        "elo_low": float(elo_low),
        "elo_high": float(elo_high),
        "elo_se": float(elo_se),
        "elapsed_s": float(elapsed),
    }


def load_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r") as f:
            data = json.load(f)
        if data.get("games_per_level") == GAMES_PER_LEVEL:
            return data
    return {"games_per_level": GAMES_PER_LEVEL, "sweep": {}, "validations": []}


def save_checkpoint(data):
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    mp.freeze_support()
    print("=== 4-Player Variance-Preserving INT8 DDA Sweep (vs. 3x WeightedRandomPlayer) ===")
    print(f"Games/level: {GAMES_PER_LEVEL:,} | Workers: {NUM_WORKERS} | Sweep levels: {len(BETAS)}")

    latencies = benchmark_single_thread_latency(num_games=10)
    ckpt = load_checkpoint()
    sweep_map = ckpt["sweep"]

    with mp.Pool(processes=NUM_WORKERS, initializer=_init_worker) as pool:
        # -------- Stage 1: Variance-Preserving Sweep --------
        print(f"\n=== Stage 1: 4-Player Per-Move VP Sweep ({GAMES_PER_LEVEL:,} games/level) ===")
        completed_new = 0
        remaining_total = sum(1 for b in BETAS if f"{b:.3f}" not in sweep_map) + 3

        for idx, beta in enumerate(BETAS):
            key = f"{beta:.3f}"
            if key in sweep_map:
                r = sweep_map[key]
                print(
                    f"[Resumed] beta={r['beta']:5.3f} | Win Rate: {r['win_rate']:6.2%} | "
                    f"4P Elo: {r['elo']:6.1f} [{r['elo_low']:5.0f}, {r['elo_high']:5.0f}]"
                )
                continue

            res = evaluate_beta_parallel(pool, beta, GAMES_PER_LEVEL, base_seed=200000 + idx * 1000)
            sweep_map[key] = res
            save_checkpoint(ckpt)

            completed_new += 1
            if completed_new == 2:  # Estimate from first noisy level (more accurate than clean beta=0)
                est_mins = (res["elapsed_s"] * (remaining_total - 1)) / 60.0
                print(f"  -> Estimated remaining runtime ({remaining_total - 1} levels): ~{est_mins:.1f} min")

        results = [sweep_map[f"{b:.3f}"] for b in BETAS]
        x_data = np.array([r["beta"] for r in results])
        y_data = np.array([r["elo"] for r in results])
        y_se = np.array([r["elo_se"] for r in results])

        # -------- Stage 2: 4PL Sigmoid Fit --------
        mid_elo = 0.5 * (y_data[0] + y_data[-1])
        c0 = float(np.clip(x_data[int(np.argmin(np.abs(y_data - mid_elo)))], 0.1, 0.98))
        p0 = [float(y_data[0]), 6.0, c0, float(y_data[-1])]
        bounds = ([1100.0, 0.5, 0.05, 0.0], [1700.0, 30.0, 2.0, 1100.0])

        popt, _ = curve_fit(
            sigmoid_4pl, x_data, y_data, p0=p0, sigma=y_se, absolute_sigma=True, bounds=bounds, maxfev=25000
        )
        a_fit, b_fit, c_fit, d_fit = [float(v) for v in popt]

        y_pred = sigmoid_4pl(x_data, *popt)
        ss_res = float(np.sum((y_data - y_pred) ** 2))
        ss_tot = float(np.sum((y_data - np.mean(y_data)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot)
        rmse = float(np.sqrt(np.mean((y_data - y_pred) ** 2)))

        print("\n=== Stage 2: 4PL Sigmoid Fit ===")
        print(f"Elo(beta) = {d_fit:.1f} + ({a_fit:.1f} - {d_fit:.1f}) / (1 + (beta / {c_fit:.4f})^{b_fit:.3f})")
        print(f"Goodness of Fit: R^2 = {r2:.4f} | RMSE = {rmse:.1f} Elo")

        # -------- Stage 3: Closed-Form Inverse Validation --------
        elo_at_1 = float(sigmoid_4pl(1.0, *popt))
        span = a_fit - elo_at_1
        target_elos = [round(elo_at_1 + frac * span) for frac in (0.75, 0.50, 0.25)]
        validations = []

        print(f"\n=== Stage 3: Closed-Form Inverse Validation ({GAMES_PER_LEVEL:,} games/target) ===")
        for v_idx, target in enumerate(target_elos):
            req_beta = inverse_sigmoid_4pl(target, a_fit, b_fit, c_fit, d_fit)
            print(f"Target 4P Elo: {target} -> Predicted beta = {req_beta:.4f}")
            res = evaluate_beta_parallel(pool, req_beta, GAMES_PER_LEVEL, base_seed=950000 + v_idx * 1000)
            res["target_elo"] = float(target)
            res["error"] = float(res["elo"] - target)
            res["abs_error"] = abs(res["error"])
            validations.append(res)
            print(f"  -> Achieved 4P Elo: {res['elo']:.1f} (Error: {res['error']:+.1f} Elo)")

    mean_val_err = float(np.mean([v["abs_error"] for v in validations]))
    print(f"\nMean Absolute Validation Error: {mean_val_err:.1f} Elo")

    payload = {
        "games_per_level": GAMES_PER_LEVEL,
        "num_workers": NUM_WORKERS,
        "single_thread_latency": latencies,
        "fit_params": {
            "a": a_fit, "b": b_fit, "c": c_fit, "d": d_fit,
            "elo_at_beta_1": elo_at_1, "r2": r2, "rmse": rmse,
        },
        "sweep": results,
        "validations": validations,
        "mean_abs_val_error": mean_val_err,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    # -------- Dual-Axis Report Plot (4P Elo + Win Rate %) --------
    x_smooth = np.linspace(0.0, 1.0, 400)
    y_smooth = sigmoid_4pl(x_smooth, *popt)

    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    ax.errorbar(
        x_data, y_data,
        yerr=[
            y_data - np.array([r["elo_low"] for r in results]),
            np.array([r["elo_high"] for r in results]) - y_data,
        ],
        fmt="o", color="#1f77b4", ecolor="#1f77b4", elinewidth=1.4, capsize=4,
        label=f"Observed INT8 Sweep ({GAMES_PER_LEVEL:,} games/pt, 95% CI)"
    )
    ax.plot(
        x_smooth, y_smooth, color="#d62728", linewidth=2.3,
        label=f"4PL Sigmoid Fit ($R^2={r2:.4f}$, RMSE={rmse:.1f} Elo)"
    )
    ax.errorbar(
        [v["beta"] for v in validations],
        [v["elo"] for v in validations],
        yerr=[
            [v["elo"] - v["elo_low"] for v in validations],
            [v["elo_high"] - v["elo"] for v in validations],
        ],
        fmt="*", markersize=13, color="#2ca02c", markeredgecolor="black",
        ecolor="#2ca02c", elinewidth=1.2, capsize=3, zorder=5,
        label=f"Inverse-Target Validation (MAE={mean_val_err:.1f} Elo)"
    )
    ax.axhline(
        y=1000, color="gray", linestyle="--", alpha=0.7,
        label="3× WeightedRandom Benchmark (1000 Elo / 25% WR)"
    )

    ax.set_title("4-Player Catan INT8 DDA via Per-Move Variance-Preserving Noise", fontsize=13, pad=12)
    ax.set_xlabel(r"Noise Mixing Fraction $\beta \in [0, 1]$  ($W' = \sqrt{1-\beta}\,W + \sqrt{\beta}\,\epsilon$)", fontsize=11)
    ax.set_ylabel("4-Player Plackett-Luce Elo Rating", fontsize=11)
    ax.set_xlim(-0.03, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9.5)

    secax = ax.secondary_yaxis("right", functions=(elo_4p_to_winrate_pct, winrate_pct_to_elo_4p))
    secax.set_ylabel("4-Player Win Rate (%)", fontsize=11)
    secax.set_yticks([5, 10, 25, 50, 75, 85])

    plt.savefig(PLOT_PATH, dpi=300, bbox_inches="tight")
    print(f"\nDone! Saved plot to '{PLOT_PATH}' and metrics to '{RESULTS_PATH}'")