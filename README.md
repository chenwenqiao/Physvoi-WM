# PhysVoI-WM: Physics-Aware World Model for Value-of-Information Robot Test-Lifting

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.0--release-brightgreen?logo=github" alt="Release v1.0"/>
  <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python" alt="Python 3.10"/>
  <img src="https://img.shields.io/badge/PyTorch-2.11%20cu128-EE4C2C?logo=pytorch" alt="PyTorch 2.11"/>
  <img src="https://img.shields.io/badge/MuJoCo-3.17%20EGL-00A67E" alt="MuJoCo 3.17"/>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-CUDA%20EP%20FP16%20CG-5C2D91?logo=onnx" alt="ONNX Runtime"/>
  <img src="https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit" alt="Streamlit Demo"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"/>
</p>

> **When should a robot pay the time cost of an exploratory test-lift before transporting a box with an unknown internal Center of Mass (CoM)?**
> **PhysVoI-WM** couples a **frozen DINOv2 + JEPA-style latent physical world model** (5-member heteroscedastic Deep Ensemble trained with $\beta$-NLL), **64-particle Quasi-Monte Carlo (QMC) Value-of-Information (VoI) online gating**, and a **5-step Optimal Transport Conditional Flow Matching (OT-CFM) continuous action-chunking policy**, deployed end-to-end with **ONNX Runtime CUDA Execution Provider (FP16 + CUDA Graph)** at **>289 Hz decision / 1,686–2,309 Hz effective control**.

---

## 🎥 Visual Showcase (Live MuJoCo Closed-Loop GIFs & HD MP4 Videos)

| 1. Same-Snapshot Counterfactual Torque Causality | 2. Online Adaptive VoI Gating (ID & Unseen OOD) | 3. Hierarchical PhysVoI-WM v2 + OT-CFM (5-Step ODE) |
| :---: | :---: | :---: |
| ![Counterfactual 3-Way](assets/demo1_counterfactual_3way.gif) | ![Adaptive VoI Gate](assets/demo2_adaptive_voi_gate.gif) | ![Hierarchical OT-CFM](assets/demo3_hierarchical_ot_cfm.gif) |
| *Exact `mj_getState` fork isolates pure torque-feedback value (+9.2 pp ID / +37 pp extreme OOD).* | *Dynamically switches Direct Carry vs. Probe+Regrasp from visual geometry & constraints $(T_{\text{rem}}, \theta_{\max})$.* | *Upper VoI world model triggers test-lift & grasp $u_1^*$; lower 5-step OT-CFM drives smooth 25 Hz RHC-6 execution.* |
| [🎬 Watch HD MP4 (708 KB)](assets/videos/counterfactual_3way_demo.mp4) | [🎬 Watch HD MP4 (630 KB)](assets/videos/physvoi_adaptive_decision_demo.mp4) | [🎬 Watch HD MP4 (529 KB)](assets/videos/physvoi_cfm_closed_loop_demo.mp4) |

> 📦 **Pretrained RTX 4090 Checkpoints & Release Notes**: See **[`RELEASE_NOTES.md`](RELEASE_NOTES.md)** and **[GitHub Releases (`v1.0-release`)](https://github.com/chenwenqiao/Physvoi-WM/releases/tag/v1.0-release)** for downloadable final checkpoints (`physvoi_wm_v2_seed0.pt`, `flow_grasp_policy.pt`) and full HD demo video bundles.

---

## 🧠 System Architecture

```mermaid
flowchart LR
    I0["Pre-Contact RGB I₀ (224×224)"] --> DINO["Frozen DINOv2-ViT-S/14\n(Zero CoM Leakage: R² < 0)"]
    DINO --> PROJ["SpatialAttentionProjector\n(JEPA Latent z_vis + 3D Geom)"]
    PROJ --> PRIOR["Equivariant CoM Prior b₀\n(Scaled by Box hx, hy)"]
    CONS["Task Constraints\n(T_rem, θ_max)"] --> VOI
    PRIOR --> VOI["PhysVoI-WM v2 Gate\n5-Ens β-NLL WM × 64 QMC Particles\n+ Epistemic OOD Calibration"]
    VOI -->|"NetVoI ≤ 0\n(Time Tight / Safe)"| DIRECT["Direct Carry (OSC)\nSkip Test-Lift"]
    VOI -->|"NetVoI > 0\n(High Eccentricity Risk)"| PROBE["Gentle 2.2 cm Test-Lift\n50 Hz 6-Axis Wrist FT Trace"]
    PROBE --> BELIEF["TorqueBeliefEncoder\n1D-CNN + Transformer\n(0.31 mm ID / 3.47 mm OOD MAE)"]
    BELIEF --> PLAN["WM Optimal Grasp Planner\nu₁* = argmax P(Tilt ≤ θ_max)"]
    PLAN --> EXEC["Low-Level Continuous Execution\nOSC Primitive or OT-CFM (N=5 Euler, H=16, RHC-6)"]
```

### Core Technical Highlights
1. **Strict Counterfactual Causal Data Engine**: Uses MuJoCo exact physics snapshots (`mj_getState` / `mj_setState`) to fork *Direct Carry*, *Blind Regrasp (torque masked)*, and *Informed Regrasp (with wrist FT)* from identical initial physical states, eliminating confounding motion noise. Frozen DINOv2 linear probes on 5,000 ID / 1,000 OOD episodes confirm strong visible geometry encoding ($R^2 = +0.997$ goal distance, $+0.93$ box size) and zero hidden CoM shortcut leakage ($R^2 = -0.02$ ID / $-0.06$ OOD).
2. **Physics-Aware $\beta$-NLL Heteroscedastic Deep Ensemble**: Eliminates heteroscedastic Gaussian NLL variance-inflation collapse, cutting World Model peak tilt prediction error by **73.2% ID (`2.72° → 0.73°`)** and **79.4% OOD (`8.87° → 1.83°`)**, while achieving **sub-millimeter hidden CoM posterior inference (`0.31 ± 0.02 mm` ID / `3.47 ± 0.23 mm` OOD)**.
3. **Geometry-Equivariant Prior + Epistemic OOD Calibration (`PhysVoI-WM v2`)**: Scales pre-contact CoM priors with predicted box half-extents $(h_x, h_y)$ and modulates decision temperature via normalized ensemble epistemic disagreement, cutting OOD Expected Calibration Error (ECE) by **25.4% (`0.232 → 0.173`)** and OOD Brier Score by **13.6% (`0.236 → 0.204`)** over uncalibrated `v1`, achieving the lowest ID (`0.36 pp`) and OOD (`1.06 pp`) decision regret across 5 seeds.
4. **Multimodal OT-CFM Continuous Action Chunking**: FiLM-conditioned 1D Residual U-Net trained with Optimal Transport Conditional Flow Matching (`H=16`, RHC-6 @ 25 Hz). Reaches **100% closed-loop SR in just 2–5 Euler ODE steps** (10–25× fewer steps than 50–100 step DDPM) and eliminates Behavior Cloning (BC) mode-averaging collisions under a bimodal mid-table obstacle + `±2.5 cm` pose perturbation (**`100.0%` vs. `66.7%`, `+33.3 pp`**, `0/30` vs. `8/30` collisions).
5. **Production Dual-GPU Edge Deployment (ONNX Opset 17 + ORT CUDA EP FP16 CUDA Graph)**: Achieves **`100.00%` OOD `NetVoI` decision agreement** on both RTX 5070 Ti Laptop (`N=150`) and RTX 4090 Desktop (`N=1,000`), compressing pre-contact inference to **`3.46 ms` (289 Hz) / `3.13 ms` (319 Hz)** and OT-CFM 5-step chunking to **`3.56 ms` (RHC-6 effective 1,686 Hz) / `2.60 ms` (2,309 Hz)** within **`166.3 MB`** peak VRAM.

---

## 📊 Full-Scale RTX 4090 & Dual-GPU Experimental Results

### 1. Multi-Seed Ablation & World Model Physics (5 Seeds × 5,000 ID / 1,000 OOD Wide-Distance `[0.15, 0.43] m`)

![Multi-Seed Ablation and Physics](assets/fig1_multiseed_ablation_and_physics.png)

| Method | ID SR (%) ↑ | ID Regret (pp) ↓ | OOD SR (%) ↑ | OOD Regret (pp) ↓ | OOD ECE ↓ | OOD Brier ↓ | ID / OOD CoM MAE (mm) ↓ | OOD Direct Tilt MAE (°) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E2E-VoI-MLP` (Black-Box Baseline) | 90.44 ± 0.43 | 0.47 ± 0.08 | 67.01 ± 0.12 | 1.17 ± 0.12 | **0.156 ± 0.006** | **0.202 ± 0.003** | N/A *(no belief/planning)* | N/A |
| `PhysVoI-WM (w/o β-NLL)` | 90.51 ± 0.44 | 0.40 ± 0.04 | 66.97 ± 0.04 | 1.21 ± 0.04 | 0.232 ± 0.007 | 0.235 ± 0.005 | 0.38 / 3.97 | 8.87 ± 0.13 |
| `PhysVoI-WM (Single, w/o Ensemble)` | 90.49 ± 0.45 | 0.42 ± 0.04 | 66.95 ± 0.02 | 1.24 ± 0.02 | 0.232 ± 0.005 | 0.236 ± 0.004 | 0.33 / 3.57 | **1.77 ± 0.09** |
| `PhysVoI-WM v1 (w/o OOD Calib)` | 90.49 ± 0.44 | 0.42 ± 0.04 | 66.93 ± 0.04 | 1.25 ± 0.04 | 0.232 ± 0.006 | 0.236 ± 0.004 | **0.31 / 3.47** | 1.83 ± 0.10 |
| **`PhysVoI-WM v2 (Full, Ours)`** | **90.54 ± 0.45** | **0.36 ± 0.04** | **67.12 ± 0.07** | **1.06 ± 0.07** | 0.173 ± 0.013 *(-25.4% vs v1)* | 0.204 ± 0.006 *(-13.6% vs v1)* | **0.31 ± 0.02 / 3.47 ± 0.23** | **1.83 ± 0.10** *(-79.4%)* |

> **Statistical Note**: Across 5 seeds on 5,000 ID training episodes, `PhysVoI-WM v2` attains the lowest mean ID and OOD Decision Regret (paired t-test vs. `E2E-VoI-MLP` on OOD Regret: `p = 0.0714`, exact Wilcoxon `p = 0.1250`), while `E2E-VoI-MLP` achieves slightly lower aggregate OOD ECE (`0.156` vs. `0.173`) on large-sample classification alone. Crucially, unlike a black-box binary classifier, `PhysVoI-WM v2` jointly delivers sub-millimeter CoM posterior inference (`0.31 mm`), counterfactual physical tilt prediction (`1.83°` OOD MAE), and online optimal regrasp planning (`u₁*`).

---

### 2. 300-Episode Sim2Real Domain Randomization & Bimodal Obstacle OT-CFM Robustness

![Sim2Real DR and OT-CFM Robustness](assets/fig2_sim2real_dr_and_cfm_robustness.png)

| Sim2Real DR Tier (N=100 Live MuJoCo Eps / Tier) | Direct Only SR / Tilt | Always Probe (Ana) SR / Tilt | Always Probe (WM) SR / Tilt | **PhysVoI-WM v2 (OSC)** SR / Tilt / Drop | **PhysVoI-WM v2 + OT-CFM** SR / Tilt / Drop |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mild** *(Mass ±5%, Fric ±10%, FT 1.2×)* | 67% / 10.0° | 67% / 5.6° | 67% / **5.0°** | **91%** / 6.5° / **0.0%** *(+24 pp)* | **87%** / 7.1° / **0.0%** *(+20 pp)* |
| **Moderate** *(Mass ±10%, Fric ±20%, FT 1.5×+Drift)* | 66% / 10.6° | 64% / 5.8° | 68% / **4.9°** | **90%** / 6.5° / **0.0%** *(+22–26 pp)* | **86%** / 7.0° / **0.0%** *(+18–22 pp)* |
| **Severe** *(Mass ±20%, Fric ±40%, FT 3.0×+Drift)* | 75% / 8.4° | 67% / 5.2° | 67% / **4.7°** | **93%** / 5.6° / **0.0%** *(+18–26 pp)* | **84%** / 6.2° / **0.0%** *(+9–17 pp)* |

* **Bimodal Mid-Table Obstacle + `±2.5 cm` Pose Perturbation (N=30, RTX 4090)**:
  * `BC-UNet` (MSE Regression): Collision-Free SR = `66.7%`, Collision Rate = `26.7%` (`8/30`), Mean Clearance = `3.55 cm`, Mean Tilt = `7.44°`.
  * **`OT-CFM` ($N=5$ Euler Flow)**: Collision-Free SR = **`100.0%` (`+33.3 pp`)**, Collision Rate = **`0.0%` (`0/30`)**, Mean Clearance = **`5.15 cm`**, Mean Tilt = **`5.25°` (`-29%`)**.

---

### 3. Dual-GPU Edge-to-Workstation Deployment Benchmark (ONNX Opset 17 + ORT CUDA EP FP16 CUDA Graph)

![Dual GPU Deployment Benchmark](assets/fig3_dual_gpu_deployment_benchmark.png)

| Pipeline Module (Batch=1, 500 Warmed Iters) | RTX 5070 Ti (FP32 → Best Opt) | 5070 Ti Speedup / P95 | RTX 4090 (FP32 → Best Opt) | 4090 Speedup / P95 | Optimal Backend |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `DINOv2-ViT-S/14` *(First-Frame Vision)* | 2.45 → **1.82 ms** | 1.34× / 2.15 ms | 2.16 → **1.71 ms** | 1.26× / 2.28 ms | `TorchScript JIT` |
| `PreContactVoI v2` *(5-Ens + 64 QMC)* | 4.70 → **1.64 ms** | **2.87×** / 2.02 ms | 3.94 → **1.43 ms** | **2.76×** / 1.87 ms | `ORT CUDA FP16 (CG)` |
| `PostProbePlanner` *(Belief + WM Grid)* | 2.63 → **1.14 ms** | **2.32×** / 1.50 ms | 2.09 → **1.11 ms** | 1.88× / 1.53 ms | `TorchScript JIT` |
| `OT-CFM Chunk` *(N=5 Euler, H=16×5)* | 8.25 → **3.56 ms** | **2.32×** / 4.30 ms | 7.04 → **2.60 ms** | **2.71×** / 3.17 ms | `ORT CUDA FP16 (CG)` |
| **Pre-Contact Total (`DINOv2 + VoI`)** | 7.15 → **3.46 ms (289 Hz)** | **2.07×** | 6.10 → **3.13 ms (319 Hz)** | **1.95×** | **100.00% OOD Agree** |
| **Closed-Loop RHC-6 Effective Action Rate** | **1,686 Hz** *(1.48% of 240 ms)* | Peak VRAM: `166.3 MB` | **2,309 Hz** *(1.08% of 240 ms)* | Peak VRAM: `166.3 MB` | `ORT CUDA FP16 (CG)` |

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup (Linux / WSL2 + CUDA 12.x)
```bash
conda create -n uav_wm python=3.10 -y
conda activate uav_wm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install mujoco gymnasium hydra-core timm h5py imageio imageio-ffmpeg matplotlib streamlit
# Install pinned ONNX + ONNX Runtime GPU stack & run EGL + DINOv2 preflight check
bash scripts/setup_4090_deploy_deps.sh
```

### 2. One-Click Interactive Live MuJoCo Demo (Streamlit)
Download the pretrained RTX 4090 checkpoints (`physvoi_wm_v2_seed0.pt` & `flow_grasp_policy.pt`, ~13.6 MB total) from [GitHub Releases](https://github.com/chenwenqiao/Physvoi-WM/releases) into `outputs/final_4090/`, then run:
```bash
bash scripts/launch_demo.sh
# Open http://localhost:8501 in your browser
```
The dashboard lets you toggle **ID / unseen OOD boxes**, **hidden CoM offsets $(d_x, d_y)$**, **time/tilt constraints**, **OSC vs. OT-CFM (5-Step ODE)**, and **Sim2Real DR perturbations**, displaying live VoI gating values, 50 Hz wrist FT waveforms, 2D CoM belief collapse, and an H.264 MuJoCo replay video.

### 3. Reproduce Full 5-Stage Experiment Suite (Smoke or Full RTX 4090)
```bash
# Fast ~3-minute end-to-end smoke verification on a laptop GPU
bash scripts/run_4090_full_suite.sh --smoke

# Full 5-stage RTX 4090 reproduction (5,000 ID + 1,000 OOD, 5 seeds, 300-ep DR, OT-CFM, ONNX/ORT)
tmux new -s physvoi_4090
bash scripts/run_4090_full_suite.sh --full
```

---

## 📂 Repository Structure

```text
Physvoi-WM/
├── assets/                          # Lightweight showcase GIFs & 3 publication figures (< 5.5 MB)
├── configs/                         # Hydra hardware (5070 Ti / 4090) & wide-distance env configs
├── scripts/
│   ├── setup_4090_deploy_deps.sh    # ONNX/ORT GPU setup + MuJoCo EGL & DINOv2 preflight check
│   ├── run_4090_full_suite.sh       # Resumable 5-stage --smoke / --full automation pipeline
│   └── launch_demo.sh               # One-click Streamlit live MuJoCo interactive demo launcher
├── src/
│   ├── envs/                        # Exact-kinematics Franka Panda MJCF, OSC controller & snapshot env
│   ├── data/                        # Counterfactual collector, DINOv2 extractor & bimodal CFM demos
│   ├── models/                      # SpatialAttentionProjector, TorqueBeliefEncoder, β-NLL WM, OT-CFM
│   ├── planning/                    # 64-particle QMC PhysVoI-WM v2 Gate & optimal regrasp planner
│   ├── eval/                        # Multi-seed ablation, 3-tier Sim2Real DR, obstacle stress & ONNX bench
│   └── viz/                         # Publication figure suite & Streamlit live interactive dashboard
└── tests/                           # Physics & torque-linearity unit tests
```

---

## 📝 Citation

If you find this codebase or counterfactual physical VoI benchmark useful, please cite:
```bibtex
@misc{chen2026physvoiwm,
  title  = {PhysVoI-WM: Physics-Aware Latent World Model for Value-of-Information Robot Test-Lifting},
  author = {Chen, Wenqiao},
  year   = {2026},
  url    = {https://github.com/chenwenqiao/Physvoi-WM}
}
```
