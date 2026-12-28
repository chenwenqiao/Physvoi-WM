# PhysVoI-WM `v1.0-release` — Full RTX 4090 Benchmark, Pretrained Checkpoints & HD Video Showcase

> **Physics-Aware Latent World Model for Value-of-Information (VoI) Robot Test-Lifting & Conditional Flow Matching (OT-CFM) Control**
> Full-scale 5-seed RTX 4090 evaluation (`5,000 ID / 1,000 OOD`), 300-episode Sim2Real Domain Randomization (DR), bimodal obstacle stress testing, dual-GPU ONNX/ORT FP16 deployment benchmarks, and a live interactive Streamlit MuJoCo demo.

---

## 🎬 Live MuJoCo Closed-Loop Demo Videos (GIF Previews & HD MP4s)

| Demo 1: Same-Snapshot Counterfactual Torque Causality | Demo 2: Adaptive VoI Gating (ID & Unseen OOD) | Demo 3: Hierarchical PhysVoI-WM v2 + OT-CFM (5-Step ODE) |
| :---: | :---: | :---: |
| ![Demo 1](https://raw.githubusercontent.com/chenwenqiao/Physvoi-WM/v1.0-release/assets/demo1_counterfactual_3way.gif) | ![Demo 2](https://raw.githubusercontent.com/chenwenqiao/Physvoi-WM/v1.0-release/assets/demo2_adaptive_voi_gate.gif) | ![Demo 3](https://raw.githubusercontent.com/chenwenqiao/Physvoi-WM/v1.0-release/assets/demo3_hierarchical_ot_cfm.gif) |
| **Pure Torque-Feedback Value** (`mj_getState` fork)<br>ID `+9.2 pp` · Unseen OOD `+24.0 pp` · Extreme `+37.0 pp` | **Online VoI Gate + Sub-mm Belief Collapse**<br>Switches Direct vs. Probe dynamically from $(I_0, T_{\text{rem}}, \theta_{\max})$ | **5-Step Euler OT-CFM Action Chunking**<br>RHC-6 @ 25 Hz · `2.60 ms` (4090) / `3.56 ms` (5070 Ti) |
| [⬇️ HD MP4 (`counterfactual_3way_demo.mp4`, 708 KB)](https://github.com/chenwenqiao/Physvoi-WM/blob/v1.0-release/assets/videos/counterfactual_3way_demo.mp4) | [⬇️ HD MP4 (`physvoi_adaptive_decision_demo.mp4`, 630 KB)](https://github.com/chenwenqiao/Physvoi-WM/blob/v1.0-release/assets/videos/physvoi_adaptive_decision_demo.mp4) | [⬇️ HD MP4 (`physvoi_cfm_closed_loop_demo.mp4`, 529 KB)](https://github.com/chenwenqiao/Physvoi-WM/blob/v1.0-release/assets/videos/physvoi_cfm_closed_loop_demo.mp4) |

*(Tip: All 3 HD MP4 files are included both in `assets/videos/` and in the downloadable Release Assets below.)*

---

## 📊 Latest RTX 4090 Full-Scale Experimental Results

### 1. 5-Seed Wide-Distance Ablation & Physical World Model (`5,000 ID / 1,000 OOD`, `goal_dist ∈ [0.15, 0.43] m`)

![Fig 1: Multi-Seed Ablation & Physics](https://raw.githubusercontent.com/chenwenqiao/Physvoi-WM/v1.0-release/assets/fig1_multiseed_ablation_and_physics.png)

| Method | ID SR (%) ↑ | ID Regret (pp) ↓ | OOD SR (%) ↑ | OOD Regret (pp) ↓ | OOD ECE ↓ | OOD Brier ↓ | ID / OOD CoM MAE (mm) ↓ | OOD Direct Tilt MAE (°) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E2E-VoI-MLP` (Black-Box Baseline) | 90.44 ± 0.43 | 0.47 ± 0.08 | 67.01 ± 0.12 | 1.17 ± 0.12 | **0.156 ± 0.006** | **0.202 ± 0.003** | N/A *(no belief/planning)* | N/A |
| `PhysVoI-WM (w/o β-NLL)` | 90.51 ± 0.44 | 0.40 ± 0.04 | 66.97 ± 0.04 | 1.21 ± 0.04 | 0.232 ± 0.007 | 0.235 ± 0.005 | 0.38 / 3.97 | 8.87 ± 0.13 |
| `PhysVoI-WM (Single, w/o Ensemble)` | 90.49 ± 0.45 | 0.42 ± 0.04 | 66.95 ± 0.02 | 1.24 ± 0.02 | 0.232 ± 0.005 | 0.236 ± 0.004 | 0.33 / 3.57 | **1.77 ± 0.09** |
| `PhysVoI-WM v1 (w/o OOD Calib)` | 90.49 ± 0.44 | 0.42 ± 0.04 | 66.93 ± 0.04 | 1.25 ± 0.04 | 0.232 ± 0.006 | 0.236 ± 0.004 | **0.31 / 3.47** | 1.83 ± 0.10 |
| **`PhysVoI-WM v2 (Full, Ours)`** | **90.54 ± 0.45** | **0.36 ± 0.04** | **67.12 ± 0.07** | **1.06 ± 0.07** | 0.173 ± 0.013 *(-25.4% vs v1)* | 0.204 ± 0.006 *(-13.6% vs v1)* | **0.31 ± 0.02 / 3.47 ± 0.23** | **1.83 ± 0.10** *(-79.4%)* |

* **Key Takeaways**:
  * **Lowest Decision Regret across 5 seeds** (`0.36 pp` ID / `1.06 pp` OOD; paired t-test vs. `E2E-VoI-MLP` on OOD Regret: `p = 0.0714`, exact Wilcoxon `p = 0.1250`).
  * **$\beta$-NLL (Seitzer et al., ICLR 2022)** eliminates heteroscedastic variance-inflation collapse, cutting World Model peak tilt MAE by **73.2% ID (`2.72° → 0.73°`)** and **79.4% OOD (`8.87° → 1.83°`)**.
  * **Sub-millimeter CoM posterior inference** (`0.31 ± 0.02 mm` ID / `3.47 ± 0.23 mm` OOD) with frozen DINOv2 zero-leakage linear probes (visible goal distance $R^2=+0.997/+0.993$, hidden CoM $R^2=-0.02/-0.06$).
  * **Epistemic OOD Calibration (`v2` vs. `v1`)** reduces OOD ECE by **25.4%** (`0.232 → 0.173`) and OOD Brier by **13.6%** (`0.236 → 0.204`).

---

### 2. 300-Episode Sim2Real Domain Randomization & Bimodal Obstacle OT-CFM Stress Test

![Fig 2: Sim2Real DR & OT-CFM Robustness](https://raw.githubusercontent.com/chenwenqiao/Physvoi-WM/v1.0-release/assets/fig2_sim2real_dr_and_cfm_robustness.png)

* **3-Tier Sim2Real DR (300 Live MuJoCo Episodes; Mass up to ±20%, Friction 0.6–1.4×, FT 3× Noise + Zero-Point Drift)**:
  * `PhysVoI-WM v2 (OSC)`: **`91%` (Mild) / `90%` (Moderate) / `93%` (Severe)** — consistently beats fixed baselines by **`+18–26 pp`** within each matched snapshot tier, with **`0.0%` drop/slip rate across all 300 episodes**.
  * `PhysVoI-WM v2 + OT-CFM (N=5 Euler, zero-shot non-DR demos)`: **`87% / 86% / 84%`** with **`0.0%` drop/slip rate**.
  * Neural WM regrasp peak tilt (`4.95° / 4.92° / 4.69°`) outperforms static analytical torque estimation (`5.60° / 5.84° / 5.15°`) on all 3 tiers.
* **Bimodal Mid-Table Obstacle + `±2.5 cm` Pose Perturbation (N=30, RTX 4090)**:
  * **`OT-CFM (N=5 Euler)`**: **`100.0%`** collision-free SR (`0/30` collisions, `5.15 cm` clearance, `5.25°` peak tilt).
  * `BC-UNet` (same capacity MSE baseline): `66.7%` collision-free SR (`8/30 = 26.7%` collisions, `3.55 cm` clearance, `7.44°` peak tilt) — **`+33.3 pp` gain for OT-CFM**.

---

### 3. Dual-GPU Edge-to-Workstation Deployment Benchmark (ONNX Opset 17 + ORT CUDA EP FP16 CUDA Graph)

![Fig 3: Dual-GPU Deployment Benchmark](https://raw.githubusercontent.com/chenwenqiao/Physvoi-WM/v1.0-release/assets/fig3_dual_gpu_deployment_benchmark.png)

| Metric (Batch=1, 500 Warmed Iters) | RTX 5070 Ti Laptop (Edge 12 GB) | RTX 4090 Desktop (Workstation 24 GB) |
| :--- | :---: | :---: |
| OOD `NetVoI` Decision Agreement (`ORT FP32 / FP16`) | **`100.00% / 100.00%`** *(N=150)* | **`100.00% / 100.00%`** *(N=1,000)* |
| Pre-Contact Total (`DINOv2 + VoI Gate v2`) | **`3.46 ms`** *(289 Hz, 2.07×)* | **`3.13 ms`** *(319 Hz, 1.95×)* |
| Post-Probe Update (`Belief + WM Grasp Planner`) | **`1.14 ms`** *(879 Hz, 2.32×)* | **`1.11 ms`** *(901 Hz, 1.88×)* |
| Closed-Loop `OT-CFM` 5-Step Chunk (`ORT FP16 CG`) | **`3.56 ms`** *(281 chunk/s, RHC-6 **1,686 Hz**)* | **`2.60 ms`** *(385 chunk/s, RHC-6 **2,309 Hz**)* |
| Peak Total GPU VRAM Footprint | **`166.3 MB`** *(1.35% of 12 GB)* | **`166.3 MB`** *(0.68% of 24 GB)* |

---

## 📦 Release Assets & One-Click Live Interactive Demo

Download the pretrained RTX 4090 checkpoints attached to this release into `outputs/final_4090/`:
1. `physvoi_wm_v2_seed0.pt` (6.3 MB) — Final 5,000-episode wide-distance `PhysVoI-WM v2` world model + belief encoder + VoI gate
2. `flow_grasp_policy.pt` (7.3 MB) — Final 1,000-demo `OT-CFM` 1D Residual U-Net continuous action-chunking policy
3. `counterfactual_3way_demo.mp4` (708 KB), `physvoi_adaptive_decision_demo.mp4` (630 KB), `physvoi_cfm_closed_loop_demo.mp4` (529 KB) — HD demo videos

Then launch the real-time MuJoCo Streamlit dashboard in one command:
```bash
git clone -b v1.0-release https://github.com/chenwenqiao/Physvoi-WM.git
cd Physvoi-WM
# Place downloaded .pt checkpoints in outputs/final_4090/
bash scripts/launch_demo.sh
# Open http://localhost:8501
```
