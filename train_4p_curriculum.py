import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models_4p_curriculum")
LOG_DIR = os.path.join(MODELS_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import csv
import glob
import json
import math
import shutil
import time
import warnings
import multiprocessing as mp
import numpy as np
import torch
import matplotlib.pyplot as plt
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from catan_env import make_catan_env, default_4p_enemies

try:
    from catanatron import Color
except ImportError:
    from catanatron.models.player import Color

from catanatron.players.search import VictoryPointPlayer

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- Overnight Configuration (~3–4 hrs total) ----------------
STAGE1_STEPS = 2_000_000        # vs. 3x WeightedRandomPlayer
STAGE2_STEPS = 3_000_000        # vs. 3x VictoryPointPlayer
NET_ARCH = [128, 128]           # Change to [64, 64] to keep the smaller MLP
NUM_ENVS = 8
EVAL_FREQ_TOTAL_STEPS = 250_000 # 20 checkpoints total (8 in S1, 12 in S2)
N_EVAL_EPISODES = 200           # ~±6.5% 95% CI per checkpoint
FINAL_TEST_GAMES = 200          # Held-out FP32 vs INT8 test at finish
SEED = 42
# --------------------------------------------------------------------------


def vp_4p_enemies():
    return [
        VictoryPointPlayer(Color.RED),
        VictoryPointPlayer(Color.ORANGE),
        VictoryPointPlayer(Color.WHITE),
    ]


def linear_schedule(start_lr, end_lr):
    def _fn(progress_remaining):
        return end_lr + progress_remaining * (start_lr - end_lr)
    return _fn


def stage2_linear_schedule(start_lr, end_lr, s1_steps, s2_steps):
    """Compensates for SB3's progress_remaining offset when reset_num_timesteps=False."""
    max_prog = s2_steps / float(s1_steps + s2_steps)
    def _fn(progress_remaining):
        frac = min(1.0, max(0.0, progress_remaining / max_prog))
        return end_lr + frac * (start_lr - end_lr)
    return _fn


def make_worker_env(rank, stage):
    def _init():
        enemies = default_4p_enemies() if stage == 1 else vp_4p_enemies()
        monitor_path = os.path.join(LOG_DIR, f"stage{stage}_worker_{rank}")
        env = make_catan_env(enemies=enemies, monitor_file=monitor_path)
        env.reset(seed=SEED + stage * 100 + rank)
        return env
    return _init


class PolicyInferenceExport(torch.nn.Module):
    """Clean actor-only graph for Netron visualization."""
    def __init__(self, policy):
        super().__init__()
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, obs):
        return self.action_net(self.policy_net(obs))


def load_stage_monitor(log_dir, stage, step_offset=0):
    rows = []
    for path in glob.glob(os.path.join(log_dir, f"stage{stage}_worker_*.monitor.csv")):
        with open(path, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    rows.append((float(row[0]), int(float(row[1])), float(row[2])))
    rows.sort(key=lambda x: x[2])
    rewards = np.array([r[0] for r in rows], dtype=np.float64)
    lengths = np.array([r[1] for r in rows], dtype=np.int64)
    cum_steps = step_offset + np.cumsum(lengths)
    return cum_steps, rewards


def smooth_winrate(steps, rewards, max_window=400):
    wins = (rewards > 0).astype(np.float64) * 100.0
    window = max(20, min(max_window, len(wins) // 10))
    kernel = np.ones(window) / window
    return steps[window - 1:], np.convolve(wins, kernel, mode="valid"), window


def plot_curriculum_progress(log_dir, stage1_end_steps, out_path):
    s1_steps, s1_rew = load_stage_monitor(log_dir, stage=1, step_offset=0)
    s2_offset = int(s1_steps[-1]) if len(s1_steps) > 0 else stage1_end_steps
    s2_steps, s2_rew = load_stage_monitor(log_dir, stage=2, step_offset=s2_offset)

    s1_x, s1_wr, w1 = smooth_winrate(s1_steps, s1_rew)
    s2_x, s2_wr, w2 = smooth_winrate(s2_steps, s2_rew)

    eval_npz = os.path.join(log_dir, "evaluations.npz")
    eval_steps, eval_wr, eval_ci = None, None, None
    if os.path.exists(eval_npz):
        data = np.load(eval_npz)
        eval_steps = data["timesteps"]
        eval_wins = (data["results"] > 0).astype(np.float64) * 100.0
        eval_wr = eval_wins.mean(axis=1)
        p = eval_wr / 100.0
        n = eval_wins.shape[1]
        eval_ci = 1.96 * np.sqrt(np.maximum(p * (1.0 - p), 1e-6) / n) * 100.0

    plt.figure(figsize=(10.5, 5.6))
    plt.plot(
        s1_x / 1e6, s1_wr, color="#1f77b4", linewidth=2.0,
        label=f"Stage 1 Rollouts: vs. 3× WeightedRandom ({w1}-ep avg)"
    )
    plt.plot(
        s2_x / 1e6, s2_wr, color="#9467bd", linewidth=2.0,
        label=f"Stage 2 Rollouts: vs. 3× VictoryPoint ({w2}-ep avg)"
    )
    if eval_steps is not None:
        plt.errorbar(
            eval_steps / 1e6, eval_wr, yerr=eval_ci, fmt="o-", color="#d62728",
            linewidth=1.9, capsize=3,
            label=f"Validation Checkpoints: vs. 3× WeightedRandom ({N_EVAL_EPISODES} games, 95% CI)"
        )

    plt.axvline(
        stage1_end_steps / 1e6, color="black", linestyle=":", linewidth=1.6, alpha=0.8,
        label="Curriculum Switch (WeightedRandom → VictoryPoint)"
    )
    plt.axhline(25.0, color="gray", linestyle="--", alpha=0.7, label="4-Player Uniform Parity (25%)")

    plt.title("4-Player Catan Curriculum Training vs. Validation Win Rate", fontsize=13, pad=12)
    plt.xlabel("Training Timesteps (Millions)", fontsize=11)
    plt.ylabel("Win Rate (%)", fontsize=11)
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right", fontsize=9)

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved training vs. validation plot -> {out_path}")


def held_out_eval(model, enemies, label, n_games=200):
    env = make_catan_env(enemies=enemies)
    wins = 0
    for _ in range(n_games):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
        if reward > 0:
            wins += 1
    env.close()
    p = wins / n_games
    p_clip = float(np.clip(p, 0.005, 0.995))
    elo_4p = 1000.0 + 400.0 * math.log10((3.0 * p_clip) / (1.0 - p_clip))
    print(f"  {label:38s}: {p:5.1%} ({wins:3d}/{n_games}) | 4P Elo: {elo_4p:6.1f}")
    return {"win_rate": p, "wins": wins, "games": n_games, "elo_4p": elo_4p}


if __name__ == "__main__":
    mp.freeze_support()

    for old_csv in glob.glob(os.path.join(LOG_DIR, "stage*_worker_*.monitor.csv")):
        os.remove(old_csv)

    probe_env = make_catan_env()
    obs_dim = probe_env.observation_space.shape[0]
    act_dim = probe_env.action_space.n
    probe_env.close()

    print("=== 4-Player Overnight Curriculum Training ===")
    print(f"Obs Dim: {obs_dim} | Action Dim: {act_dim} | Arch: {NET_ARCH} | Workers: {NUM_ENVS}")
    print(f"Stage 1: {STAGE1_STEPS:,} steps vs. 3x WeightedRandomPlayer (LR 3e-4 -> 1.5e-4)")
    print(f"Stage 2: {STAGE2_STEPS:,} steps vs. 3x VictoryPointPlayer   (LR 1.5e-4 -> 1e-5)")

    eval_env = DummyVecEnv([lambda: make_catan_env(enemies=default_4p_enemies())])
    eval_callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path=MODELS_DIR,
        log_path=LOG_DIR,
        eval_freq=max(1, EVAL_FREQ_TOTAL_STEPS // NUM_ENVS),
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        verbose=1,
    )

    # -------- Stage 1: WeightedRandomPlayer --------
    t0 = time.perf_counter()
    train_env_1 = SubprocVecEnv([make_worker_env(i, stage=1) for i in range(NUM_ENVS)])
    model = MaskablePPO(
        "MlpPolicy",
        train_env_1,
        policy_kwargs=dict(net_arch=dict(pi=NET_ARCH, vf=NET_ARCH)),
        verbose=1,
        seed=SEED,
        device="cpu",
        n_steps=1024,
        batch_size=512,
        learning_rate=linear_schedule(3e-4, 1.5e-4),
        gamma=0.995,
        gae_lambda=0.95,
        ent_coef=0.01,
    )
    model.learn(total_timesteps=STAGE1_STEPS, callback=eval_callback)
    stage1_actual_steps = model.num_timesteps
    model.save(os.path.join(MODELS_DIR, "catan_4p_stage1_final"))
    train_env_1.close()

    # Preserve Stage 1's best checkpoint and reload its weights for Stage 2
    best_path = os.path.join(MODELS_DIR, "best_model")
    if os.path.exists(best_path + ".zip"):
        shutil.copy(best_path + ".zip", os.path.join(MODELS_DIR, "best_model_stage1.zip"))
        best_s1 = MaskablePPO.load(best_path, device="cpu")
        model.policy.load_state_dict(best_s1.policy.state_dict())
        print("Loaded peak Stage 1 best_model weights to initialize Stage 2.")

    # -------- Stage 2: VictoryPointPlayer Fine-Tune --------
    print(f"\n=== Switching Curriculum to 3x VictoryPointPlayer at {stage1_actual_steps:,} steps ===")
    train_env_2 = SubprocVecEnv([make_worker_env(i, stage=2) for i in range(NUM_ENVS)])
    model.set_env(train_env_2)
    model.learning_rate = stage2_linear_schedule(1.5e-4, 1e-5, stage1_actual_steps, STAGE2_STEPS)
    model._setup_lr_schedule()
    model.ent_coef = 0.005

    model.learn(total_timesteps=STAGE2_STEPS, callback=eval_callback, reset_num_timesteps=False)
    model.save(os.path.join(MODELS_DIR, "catan_4p_stage2_final"))
    train_env_2.close()
    eval_env.close()

    total_min = (time.perf_counter() - t0) / 60.0
    print(f"\nTotal curriculum training finished in {total_min:.1f} min.")

    # -------- Quantize Best Checkpoint + Netron Export --------
    best_model_fp32 = MaskablePPO.load(best_path, device="cpu")
    best_model_fp32.policy.eval().to("cpu")

    q_policy = torch.ao.quantization.quantize_dynamic(
        best_model_fp32.policy, {torch.nn.Linear}, dtype=torch.qint8
    )
    int8_path = os.path.join(MODELS_DIR, "catan_4p_int8.pth")
    torch.save(q_policy.state_dict(), int8_path)

    fp32_kb = os.path.getsize(best_path + ".zip") / 1024.0
    int8_kb = os.path.getsize(int8_path) / 1024.0
    print(f"Saved INT8 policy -> {int8_path} ({int8_kb:.1f} KB vs. {fp32_kb:.1f} KB FP32 checkpoint)")

    export_net = PolicyInferenceExport(best_model_fp32.policy).eval()
    traced = torch.jit.trace(export_net, torch.zeros(1, obs_dim, dtype=torch.float32))
    netron_path = os.path.join(MODELS_DIR, "catan_policy_netron.pt")
    traced.save(netron_path)
    print(f"Saved Netron diagram model -> {netron_path} (open at https://netron.app)")

    # -------- Plot Training vs. Validation Curve --------
    plot_curriculum_progress(LOG_DIR, stage1_actual_steps, os.path.join(MODELS_DIR, "training_progress.png"))

    # -------- Held-Out FP32 vs. INT8 Comparison --------
    print(f"\n=== Held-Out Test Comparison ({FINAL_TEST_GAMES} games each) ===")
    summary = {"total_train_min": total_min, "net_arch": NET_ARCH, "fp32_kb": fp32_kb, "int8_kb": int8_kb}
    summary["fp32_vs_wr"] = held_out_eval(best_model_fp32, default_4p_enemies(), "FP32 vs 3x WeightedRandomPlayer", FINAL_TEST_GAMES)
    summary["fp32_vs_vp"] = held_out_eval(best_model_fp32, vp_4p_enemies(), "FP32 vs 3x VictoryPointPlayer", FINAL_TEST_GAMES)

    best_model_int8 = MaskablePPO.load(best_path, device="cpu")
    best_model_int8.policy = q_policy
    summary["int8_vs_wr"] = held_out_eval(best_model_int8, default_4p_enemies(), "INT8 vs 3x WeightedRandomPlayer", FINAL_TEST_GAMES)
    summary["int8_vs_vp"] = held_out_eval(best_model_int8, vp_4p_enemies(), "INT8 vs 3x VictoryPointPlayer", FINAL_TEST_GAMES)

    with open(os.path.join(MODELS_DIR, "overnight_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {os.path.join(MODELS_DIR, 'overnight_summary.json')}")