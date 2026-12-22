# PhysVoI-WM: Physics-Aware World Model for Value-of-Information Robot Test-Lifting

基于信息价值（VoI）与物理感知潜空间世界模型的机器人试提决策项目。

## 环境说明（WSL2 + 双机对齐）
- Conda 环境：`uav_wm`（Python 3.10, PyTorch cu128, MuJoCo 3.17, Gymnasium, Hydra, timm, h5py, imageio）
- 渲染后端：`MUJOCO_GL=egl`（已在 `.vscode/settings.json` 中自动注入）
- 硬件隔离配置：
  - 笔记本调试（RTX 5070 Ti 12GB）：`configs/hardware/laptop_5070ti.yaml`
  - 台式机全量训练（RTX 4090 24GB）：`configs/hardware/desktop_4090.yaml`

## 在 VS Code Remote-WSL 中打开
在 Windows 终端或 PowerShell 运行：
```powershell
code --remote wsl+Ubuntu /home/cht/projects/physvoi-wm
```
打开后 VS Code 会自动识别 `.vscode/settings.json` 中的 `uav_wm` 解释器并注入 `MUJOCO_GL=egl`。

## 第 1 周物理验证（快速运行）
```bash
conda activate uav_wm
MUJOCO_GL=egl python tests/test_week1_physics.py
```
运行后会在 `outputs/week1_verify/` 生成：
- `week1_physics_diagnostics.png`：腕部 6 轴力矩波形、质心恢复线性度、三分支倾角对比曲线
- `mid_carry_direct_vs_informed.png`：直接搬运 vs. 力矩反馈重抓的半程实拍对比
- `initial_obs_global.png`：接触前第三人称全局相机观测 $I_0$
