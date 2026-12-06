# 4-Player Catan Maskable PPO with INT8 Tunable Elo (DDA)

NYIT EENG 860 (Efficient AI) project built on **Catanatron**, implementing a 4-player Settlers of Catan reinforcement learning agent trained via 2-stage curriculum Maskable PPO, compressed with Dynamic INT8 quantization, and calibrated for continuous Dynamic Difficulty Adjustment (DDA) using per-move variance-preserving weight noise and bias degradation.

## Key Results
- **Architecture:** Dual-branch `[128, 128]` Actor-Critic MLP (`Tanh` activations) over a 1,002-feature board state and 290 discrete masked actions (182,306 Actor parameters; Critic pruned for inference).
- **Compression:** Dynamic INT8 quantization cuts Actor memory by **75%** (`712 KB` FP32 → `180 KB` INT8) while preserving win rate against 3× `WeightedRandomPlayer` (`75.5%` FP32 vs. `76.8%` INT8).
- **Tunable Elo (DDA):** Across a 25,500-game sweep ($\beta \in [0, 1]$), per-move variance-preserving INT8 noise produces a smooth **570-Elo** range (`1399` → `829` Elo, `WeightedRandomPlayer` = `1000` Elo). A 4-parameter logistic (4PL) sigmoid fit achieves **$R^2 = 0.9940$**, **RMSE = 15.1 Elo**, and **16.8 Elo MAE** on held-out inverse-target validation.

![Curriculum Training Progress](training_progress.png)
![INT8 DDA Sigmoid Curve](int8_vp_dda_4p_sigmoid.png)

## Repository Structure
- `catan_env.py` — 4-player Catanatron Gymnasium environment and `ActionMasker` wrapper.
- `train_4p_curriculum.py` — 5M-step 2-stage Maskable PPO training pipeline (Stage 1: 2M steps vs. 3× `WeightedRandomPlayer`, `ent_coef=0.01`; Stage 2: 3M steps vs. 3× `VictoryPointPlayer`, `ent_coef=0.005`; `gamma=0.995`, `gae_lambda=0.95`).
- `int8_vp_dda_sweep_4p.py` — Dynamic INT8 quantization, variance-preserving weight noise / bias degradation sweep, and 4PL sigmoid calibration.
- `demo_4p_replay.py` — Generates the interactive 4-player replay HTML demo.
- `catan_dda_demo.html` — Standalone interactive browser replay showcasing Training POV and DDA noise counterfactuals (open directly in any browser).
- `models_4p_curriculum/` — Trained FP32 checkpoint (`best_model.zip`), quantized INT8 Actor (`catan_4p_int8.pth`), Netron architecture export (`catan_actor_critic_netron.onnx`), and DDA sweep results (`int8_vp_dda_4p_results.json`).

## Setup & Usage
```bash
pip install catanatron gymnasium stable-baselines3 sb3-contrib torch numpy scipy matplotlib
```

```bash
# 1. (Optional) Retrain the 5M-step curriculum model (~3-4 hrs on 8 CPU cores)
python train_4p_curriculum.py

# 2. Run Dynamic INT8 quantization and the variance-preserving DDA Elo sweep
python int8_vp_dda_sweep_4p.py

# 3. Regenerate the interactive browser replay demo
python demo_4p_replay.py
```
