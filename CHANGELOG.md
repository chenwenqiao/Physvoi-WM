# 修改日志（CHANGELOG）

本项目遵循迭代式闭环开发规范，记录每一轮交付的新增/修改文件、核心功能说明、验证指标与可视化产出。

---

## [Round 1 / Week 1] 2026-12-14 — 项目骨架搭建与 MuJoCo 反事实物理仿真闭环验证

### 新增文件
- `.vscode/settings.json`：配置 Remote-WSL 默认 Python 解释器（`uav_wm`）及 `MUJOCO_GL=egl`、`PYTHONPATH` 环境变量。
- `pyproject.toml`、`.gitignore`、`README.md`：基础工程配置与项目启动说明。
- `configs/config.yaml`：Hydra 全局配置入口。
- `configs/hardware/laptop_5070ti.yaml`、`configs/hardware/desktop_4090.yaml`：双机算力隔离配置（RTX 5070 Ti 调试 / RTX 4090 全量训练）。
- `configs/env/train_boxes.yaml`、`configs/env/ood_boxes.yaml`：训练盒型（外观与总质量一致、2D 偏心随机化）与 OOD 泛化盒型/极端配重配置。
- `configs/model/physvoi_wm.yaml`、`configs/model/e2e_voi_mlp.yaml`：主方案（物理世界模型 VoI）与端到端基线模型超参配置。
- `src/envs/scene_builder.py`：自包含、零外部网格依赖的 7-DoF Franka Panda + 宽行程对称平行夹爪（最大张开 16 cm）+ 6 轴腕部 FT 传感器（`wrist_ft_site`）+ 隐含偏心箱体 MJCF 场景构建器。
- `src/envs/osc_controller.py`：操作空间阻抗控制器（OSC），含 MuJoCo 3.x `data.M`/`data.qM` 双版本兼容、精确重力/科氏力补偿与零空间姿态正则化。
- `src/envs/box_lift_env.py`：封装直接搬运（`execute_direct_carry`）、轻提探测（`execute_test_lift`）、放回重抓搬运（`execute_place_regrasp_carry`）、基于 `mj_getState/mj_setState` 的确定性反事实物理快照接口，以及静态力矩解析质心基线 `estimate_com_analytical`。
- `tests/test_week1_physics.py`：第 1 周物理验证套件（腕部力矩线性扫参、同快照确定性检查、三分支物理权衡对比）。

### 关键调试与物理验证结果
- 修正 MuJoCo 3.17 `mj_fullM(model, data, dst)` 参数签名兼容问题，确保双机不同 MuJoCo 3.x 小版本一致运行。
- 校准双指对称驱动（单指 `28 N` 夹持力 + `0.0065 m` 窄指垫）与 OSC 位置刚度（`kp_pos=750`），实现“无竖直滑落 + 偏心抓握自然倾斜 + 轻提倾角可控”的真实刚体接触特性。
- 实测 5 档偏心扫参（`dx ∈ [-5.5, +5.5] cm`）腕部力矩呈清晰线性关系，解析基线估计误差 `2.5–10.0 mm`。
- 同快照反事实三分支对比（`dx = +5.5 cm`）：`Direct Carry`（`3.80 s`, `22.38°`）、`Blind Regrasp`（`6.44 s`, `29.06°`）、`Informed Regrasp`（`6.44 s`, `9.78°`, 重搬稳态 `< 4.4°`），快照复现误差 `3.19e-4`。

### 可视化产出
- `outputs/week1_verify/week1_physics_diagnostics.png`：腕部力矩波形、质心线性恢复与三分支倾角全过程曲线。
- `outputs/week1_verify/mid_carry_direct_vs_informed.png`：直接搬运倾斜 vs. 力矩反馈重抓平稳搬运半程同帧对比图。
- `outputs/week1_verify/initial_obs_global.png`：第三人称全局相机初始观测 $I_0$。

---

## [Round 2 / Week 2] 2026-12-16 — 多进程反事实数据闭环、冻结 DINOv2 离线特征提取与可视化交付

### 新增文件
- `src/data/collect_counterfactual.py`：基于 `spawn` 多进程池与 `OSMesa` 无显存争用渲染的反事实数据采集器。每条轨迹执行四分支物理仿真（`Direct Carry`、`Test-Lift` + 同快照分叉 `Informed Regrasp` / `Blind Regrasp` / `Exploratory Regrasp`），并将 224×224 RGB 图像、40×12 50 Hz 腕部力矩序列及连续物理指标（倾角、耗时、落点误差）落盘为自描述 HDF5 文件。
- `src/data/dataset.py`：PyTorch `CounterfactualLiftDataset` 数据加载器与 `make_train_val_splits` 无泄露划分工具；支持内存预载 / 惰性读取、离线 fp16 DINOv2 特征读取以及训练期在线随机 `(T_rem, theta_max)` 约束增强。
- `src/models/visual_encoder.py`：实现离线缓存优先的冻结视觉主干 `FrozenDINOv2Encoder`（`vit_small_patch14_dinov2.lvd142m`）以及可训练 JEPA 风格空间注意力池化与几何辅助投影头 `SpatialAttentionProjector`。
- `src/data/extract_dino.py`：GPU 批量离线预提取脚本，向 HDF5 写入 `dino_patch_tokens (N, 256, 384)` 与 `dino_cls_token (N, 384)`（fp16），并自动执行留出 20% 验证集的 Ridge 线性探针诊断（验证可见几何信息充足且隐含质心零泄露）。
- `src/viz/week2_showcase.py`：生成第 2 周 4 联科研诊断仪表盘 PNG 与 25 FPS H.264 三联屏反事实对比演示视频 MP4（含实时倾角进度条、耗时与 PASS/FAIL HUD）。
- `tests/test_week2_data_pipeline.py`：数据管道、DINOv2 特征形状与 `SpatialAttentionProjector` CUDA 前向端到端单测。

### 修改文件
- `src/envs/osc_controller.py`：提升位置跟踪刚度（`kp_pos=950`, `kd_pos=64`）并降低零空间拉力（`kp_null=2.5`），消除约 1.2 cm 的末端 X 轴静态偏置，实现正负偏心物理对称。
- `src/envs/box_lift_env.py`：统一默认夹持偏航角 `yaw=0`（避免 `square_box` 旋转重抓擦碰箱角），主轴 `u_x` 连续补偿、横向 `dy` 保留为真实物理扰动。
- `configs/env/train_boxes.yaml`、`configs/env/ood_boxes.yaml`：修正 `square_box` 与 `wide_flat_ood` 宽度以保证夹爪安全余量，将轻提高度微调至 `0.022 m`，并将标准评测约束窗口对准核心 VoI 博弈区。

### 数据与验证结果
- **反事实数据集采集（12 进程并行）**：
  - `data/train_boxes_500.h5`（500 条 ID，采集耗时 `49.8 s`，含 DINOv2 fp16 特征后 `104.4 MB`）：
    - `Direct Carry` SR=`78.8%` (`3.75±0.14 s`, `7.4±5.4°`)；`Blind Regrasp` SR=`51.6%`；`Informed Regrasp` SR=`60.8%` (`6.42±0.14 s`, `5.1±1.3°`)；
    - 纯力矩反馈信息价值 `Informed - Blind = +9.2 pp`，Oracle 元决策上界 **`90.6%`**。
  - `data/ood_boxes_150.h5`（150 条未见盒型/极端配重 OOD，采集耗时 `15.8 s`，含特征 `32.6 MB`）：
    - `Direct Carry` SR=`46.7%` (`14.1±8.9°`)；`Blind Regrasp` SR=`37.3%`；`Informed Regrasp` SR=`61.3%` (`6.7±3.0°`)；
    - 纯力矩反馈信息价值 **`+24.0 pp`**（极端偏心箱体高达 **`+37 pp`**），Oracle 元决策上界 **`76.7%`**。
- **冻结 DINOv2 特征提取与线性探针完整性验证（RTX 5070 Ti）**：
  - 吞吐：`696.7 img/s`（Train 500 耗时 `0.72 s`）与 `886.8 img/s`（OOD 150 耗时 `0.17 s`）。
  - Train 留出 20% 线性探针：可见盒长 `hx` $R^2=+0.875$、盒宽 `hy` $R^2=+0.862$、搬运距离 `goal_dist` $R^2=+0.972$；隐含质心 `dx/dy` $R^2 \le 0$（证实零视觉作弊泄露）。
- **端到端单测**：`tests/test_week2_data_pipeline.py` 全部通过。

### 可视化产出
- `outputs/week2_deliverables/week2_dataset_voi_dashboard.png`：四联科研诊断仪表盘（偏心-倾角散点趋势、经验 Ground-Truth NetVoI 二维相图、ID/OOD 分盒型成功率柱状图、DINOv2 特征完整性探针图）。
- `outputs/week2_deliverables/counterfactual_3way_demo.mp4`：三联屏同步反事实对比演示视频（`1080×420`, `25 FPS`, `0.70 MB`, 181 帧，`Direct Carry` vs. `Blind Regrasp` vs. `Informed Regrasp`）。
- `outputs/week2_deliverables/dino_probe_metrics.json`：冻结视觉特征线性探针定量记录。

---

## [Round 3 / Week 3] 2026-12-17 — 神经信念推理、物理世界模型、VoI 门控训练与求职面试手册

### 新增文件
- `src/models/belief_encoder.py`：实现双模式 1D-CNN + Transformer 神经信念编码器 `TorqueBeliefEncoder`（50% 掩码联合学习接触前视觉先验 $b_0$ 与试提后 50 Hz 6 轴力矩后验 $b_1$），专门攻克强偏心擦桌非线性误差。
- `src/models/outcome_world_model.py`：实现带显式力臂特征（`r_rel = phi - u_g`）与全方差分解（偶然不确定度 + 认知不确定度）的 5 成员异方差 Deep Ensemble 物理结果世界模型 `PhysicsOutcomeWorldModel`，覆盖 `direct / probe / recarry` 三阶段倾角与耗时分布。
- `src/models/e2e_voi_baseline.py`：实现图一字面端到端强基线 `E2EVoIMLP`（共享 `SpatialAttentionProjector` + 约束增强 BCE 训练），用于与世界模型方案在 ID/OOD 上公平对比。
- `src/planning/voi_gate.py`：实现接触前 64 粒子确定性准蒙特卡洛潜空间推演门控 `PhysVoIDecisionGate`、验证集 Platt 温度缩放校准以及试提后 25 候选握点向量化在线优化器 `plan_optimal_grasp`。
- `src/train_week3.py`：严格无泄露的 `Train (350) / Calib-Val (75) / ID-Test (75) + OOD-Test (150)` 训练、校准与 10×10 密集约束网格评测主脚本。
- `src/viz/week3_showcase.py`：生成第 3 周两张科研级诊断大图（训练收敛/质心误差/2D 信念坍缩/倾角地形；OOD 三相图对比/概率校准可靠性图/ID-OOD 全策略柱状图/阈值效率前沿）。
- `docs/INTERVIEW_QA.md`：求职导师兼面试官视角的 Rounds 1–3 核心指标词典、高频深挖 Q&A 与简历量化模板。

### 关键实验与量化验证结果（RTX 5070 Ti 实测，引入 β-NLL 修复异方差坍缩后）
- **关键算法诊断与修复**：在首次训练后通过视觉检查倾角地形图（Panel D），发现原生高斯 NLL 在高偏心大方差样本上发生经典的“方差膨胀-均值梯度坍缩”（倾角曲线被拉平）。立即在 `outcome_world_model.py` 引入 **$\beta$-NLL（Seitzer et al., ICLR 2022, $\beta=0.5$）+ Huber 均值锚定**，使 ID/OOD 倾角预测 MAE 均腰斩（ID Direct MAE `4.42° -> 2.17°`、Recarry MAE `1.35° -> 0.83°`；OOD Direct MAE `10.39° -> 5.78°`、Recarry MAE `2.73° -> 1.38°`），并恢复出清晰的“倾角山谷 + 置信度收窄”地形。
- **训练效率**：`PhysVoI-WM` 80 epoch 耗时 `25.8 s`，`E2E-VoI-MLP` 耗时 `12.0 s`；单样本接触前 VoI 门控推理延迟 **`3.93 ms`**（~254 Hz）。
- **隐含质心推断精度（`TorqueBeliefEncoder` vs. 静态解析公式）**：
  - `ID-Test (N=75)`：`MAE_x` **`0.63 mm`** vs. `3.28 mm`（提升 **5.2×**），单次试提信念标准差由 `21.9 mm` 坍缩至 `2.5 mm`（8.8× 收敛）；
  - `OOD-Test (N=150)`：`MAE_x` **`4.19 mm`** vs. `11.75 mm`（提升 **2.8×**）；极端偏心 `|dx| >= 4.5 cm` 由 `20.42 mm` 压降至 **`7.80 mm`**（误差降低 **62%**）。
- **接触前 VoI 决策基准（10×10 密集约束网格）**：
  - `ID-Test (7,500 查询)`：`Direct=75.2%`、`Blind=46.7%`、`AlwaysProbe=58.0%`、`E2E-VoI-MLP=87.69% (Regret 0.35 pp, ECE 0.030, Brier 0.103)`、**`PhysVoI-WM=87.92% (Regret 0.12 pp, ECE 0.036, Brier 0.102)`**、`Oracle=88.04%`。
  - `OOD-Test (15,000 未见盒型查询)`：`Direct=45.5%`、`Blind=31.8%`、`AlwaysProbe=54.2%`、`E2E-VoI-MLP=70.28% (Regret 1.39 pp, ECE 0.200, Brier 0.212)`、**`PhysVoI-WM=70.82% (Regret 0.85 pp, ECE 0.194, Brier 0.206)`**、`Oracle=71.67%`（OOD 全部核心指标 Regret / ECE / Brier 全面优于端到端基线）。
- **暴露出的待改进点（指导第 4 周迭代）**：① OOD 绝对概率 `ECE = 0.194`（因未见大箱先验方差按训练集分布估计，需在第 4 周引入几何尺度等变先验 $\sigma_0 \propto h_x$ 与认知方差温度膨胀）；② 需在真实 MuJoCo 闭环中用神经网络规划出的 `u1*` 实时驱动机械臂完成闭环评测（取代数据采集期的解析 `u1_inf`，预期在极端 OOD 偏心上把实际闭环成功率再拔高一截），并拓宽搬运距离以拉开与固定时间启发式的差距。

### 可视化产出
- `outputs/week3_deliverables/week3_training_and_belief.png`：训练收敛曲线、神经 vs. 解析质心 MAE 对比、OOD 偏心箱 2D 质心信念坍缩热力图、世界模型倾角山谷与握点优化图。
- `outputs/week3_deliverables/week3_voi_phase_and_calibration.png`：OOD Oracle vs. PhysVoI-WM vs. E2E-VoI-MLP 三联决策相图、概率校准可靠性图、ID/OOD 7 策略对比柱状图、阈值 $\eta$ 效率-安全前沿曲线。

---

## [Round 4 / Week 4] 2026-12-17 — OOD 认知不确定度校准升级、99 回合在线 MuJoCo 全闭环验证与领域问题知识库

### 新增文件
- `src/eval/ablate_ood_calibration.py`：零 OOD 泄露的 `v1 vs. v2` 校准消融评测脚本（仅使用 ID `Calib-Val` 拟合 85 分位认知分歧基线与 Platt 温度参数），分 `ID-Test`、`OOD-UnseenGeom`、`OOD-All` 三级评测并导出 `outputs/week4_eval/physvoi_wm_v2.pt`。
- `src/eval/evaluate_closed_loop.py`：真实在线 MuJoCo 全闭环评测脚本（`FrozenDINOv2Encoder -> PhysVoIDecisionGate v2 -> 实机轻提 -> TorqueBeliefEncoder -> plan_optimal_grasp -> OSC 搬运`），同初始快照公平对比 6 种闭环策略，含 ID (30)、未见 OOD (45) 与变距边界压力测试 (24) 共 99 回合。
- `src/viz/week4_showcase.py`：生成带显式核心指标增益 Callout 标注的第 4 周四联大图 PNG，以及同一模型实时驱动的“严格倾角自动试提 vs. 紧张时间自动直搬”双场景自适应决策实拍 MP4。
- `docs/TECH_ISSUES_AND_SOLUTIONS.md`：专门面向求职面试的《领域专有现象、问题根因与解决方案深度笔记（Rounds 1–4）》，通俗拆解 7 个领域核心现象、成因、方案与权威顶会文献来源（Khatib 1987, Todorov IROS 2012, Levine 2020, Geirhos 2020, Seitzer ICLR 2022, Lakshminarayanan NeurIPS 2017, Guo ICML 2017 等）。

### 修改文件
- `src/planning/voi_gate.py`：升级 `PhysVoIDecisionGate` 支持几何尺度等变先验（`prior_geom_ratio * hx`）与尺度无关的归一化深度集成认知分歧比校准（保守倾角安全裕度 + 认知方差膨胀 + OOD Logit 温度软化），向后兼容 `v1` 开关。
- `docs/INTERVIEW_QA.md`：顶部新增 20 项中英文全称专有名词术语速查表，补充 Round 4 高频面试 Q11–Q12 并更新量化简历模板。

### 关键实验与量化验证结果（RTX 5070 Ti 实测）
- **OOD 认知不确定度校准消融（零 OOD 泄露）**：
  - `ID-Test (7,500 查询)`：`PhysVoI-WM v2` 保持 **`87.92%`** SR（Regret **`0.12 pp`**），ECE 从 `0.036` 降至 **`0.030`**；
  - `OOD-UnseenGeom (10,000 查询)`：ECE 从 `0.095` 降至 **`0.086`（`< 0.10`，较 E2E `0.103` 降 `16.5%`）**，Regret 降至 **`0.47 pp`（较 E2E `0.87 pp` 降 `46%`）**；
  - `OOD-All (15,000 查询)`：Regret 从 `0.85 pp` 降至 **`0.67 pp`（较 E2E `1.39 pp` 降 `52%`）**，Brier Score 降至 **`0.198`**。
- **真实在线 MuJoCo 全闭环评测（99 回合，耗时 `57.3 s`）**：
  - `Live ID (N=30)`：`PhysVoI-WM v2` **`100.0%`**（追平 Oracle，高于 Direct `86.7%` 与 Always Probe `60.0%`，较始终试提省时 `1.24 s`/回合）；
  - `Live OOD (N=45)`：`PhysVoI-WM v2` **`77.8%`**（追平 Oracle，较 Direct `42.2%` 提升 **`+35.6 pp`**，较 Always Probe `60.0%` 提升 **`+17.8 pp`**），实时重抓倾角低于解析公式（`6.44°` vs. `6.91°`，极端偏心峰值降幅达 `15°`）；
  - `Live Variable-Distance Boundary (N=24)`：固定时间阈值启发式（`T >= 6.6 s`）崩盘至 **`12.5%`**，`PhysVoI-WM v2` 凭借视觉距离感知取得 **`66.7%`**（领先 **`+54.2 pp`**）。

### 可视化产出
- `outputs/week4_deliverables/week4_closed_loop_and_ood_calibration.png`：带显式性能增益标注的四联大图（OOD 校准升级、在线闭环 ID/OOD 对比、实时重抓倾角对比、变距边界压力测试）。
- `outputs/week4_deliverables/physvoi_adaptive_decision_demo.mp4`（及静帧预览 `adaptive_demo_preview.png`）：双场景自适应决策实时全闭环 MP4（`0.61 MB`, `25 FPS`，左屏 `NetVoI=+0.24` 自动试提重抓 `[PASS]`，右屏 `NetVoI=-0.85` 自动跳过直搬省时 `2.7 s` `[PASS]`）。

---

## [Round 5 / Week 5] 2026-12-18 — OT-CFM 连续动作块策略闭环与端侧推理加速部署基准

### 新增文件
- `src/data/collect_flow_demos.py`：25 Hz 双模态连续专家轨迹采集器（由 `PhysVoI-WM v2` 实时驱动 OSC 采集 240 条、共 26,270 步连续放回-重抓-搬运轨迹，落盘 `data/flow_demos_240.h5`, `2.7 MB`）。
- `src/models/flow_grasp_policy.py`：实现 ONNX 友好的 FiLM 调制 3 层 1D 残差 U-Net 动作块策略 `FlowGraspPolicy`（OT-CFM 直线速度场，`H=16, D_a=5`，支持 Euler & Midpoint ODE 任意步数采样）及同容量确定性行为克隆基线 `BCActionChunkPolicy`。
- `src/train_flow_policy.py`：采用相对当前末端位姿编码、带反向补偿的 `4 mm` 本体噪声注入与 `EMA (decay=0.992)` 训练 `OT-CFM`（`54.9 s`, `val_vel_mse=0.0287`）与 `BC-UNet`（`50.1 s`, `val_mse=0.0052`）。
- `src/eval/eval_flow_policy.py`：25 Hz RHC-6 在线 MuJoCo 全闭环对比（ID 20 + 未见 OOD 20：`OSC Expert / BC-UNet / OT-CFM`）与 ODE 求解器步数消融（Euler & Midpoint, $N \in \{1, 2, 5, 10, 20\}$）。
- `src/eval/export_and_benchmark.py`：全链路 4 大模块静态图固化导出（`outputs/week5_flow_and_deploy/exported/*.ts.pt`，含 ONNX / ORT / TRT 自动检测与标准 `trtexec` 命令生成）、OOD 150 样本 `NetVoI` 数值/决策一致率校验及 500 次预热多后端压测。
- `src/viz/week5_showcase.py`：生成带显式指标标注的第 5 周综合仪表盘 PNG 与分层 `PhysVoI-WM v2 + OT-CFM (N=5)` 实拍全闭环 MP4。

### 修改文件
- `docs/TECH_ISSUES_AND_SOLUTIONS.md`：新增 Round 5 三个专有技术现象（问题 8：复合误差/动作块漂移；问题 9：BC 多模态平均塌缩 vs. OT-CFM 少步直线 ODE；问题 10：`batch=1` 小模型动态 AMP 反向减速与静态图加速）。
- `docs/INTERVIEW_QA.md`：扩充术语全称表（增补 11 项流匹配/端侧部署核心缩写），新增 Round 5 面试 Q13–Q16，并刷新最终版双 JD 量化简历模板。

### 关键实验与量化验证结果（RTX 5070 Ti 实测）
- **在线 MuJoCo 连续动作块闭环（RHC-6 @ 25 Hz）**：
  - `ID (N=20)`：`OT-CFM (N=5 Euler)` 达成 **`100.0%`** SR（平均倾角 `5.39°`, P95 `7.92°` 优于 OSC `7.98°` 与 BC `8.08°`，落点误差 `0.91 cm`）；
  - `OOD (N=20 未见盒型/极端偏心)`：`OT-CFM (N=5 Euler)` 达成 **`100.0%`** SR（平均倾角 **`6.11°`** 优于 OSC 专家 `6.27°`，落点误差 `0.95 cm`）。
- **ODE 步数与求解器消融（N=15 混合 ID+OOD）**：`Euler N=1` 欠积分（`93.3%`, `7.06°`）；`Euler N=2` 达 `100.0%`（`5.81°`, `3.74 ms`）；**`Euler N=5`** 为最优甜点（`100.0%`, 最低倾角 **`5.49°`**，仅为 DDPM 50–100 步的 **1/10–1/20**）。
- **端侧推理导出与多后端加速压测（`batch=1`, 500 次预热）**：
  - **数值对齐（OOD N=150）**：AMP FP16 与 TorchScript Frozen JIT 的 `NetVoI` 决策一致率均为 **`100.00%`**（TorchScript 误差 `0.00e+00`，AMP FP16 最大误差 `4.14e-3`）；
  - **端到端延迟拆解**：接触前总耗时（`DINOv2 + VoI Gate`）从 `6.87 ms` 压至 **`3.80 ms`（263.0 Hz）**；试提后规划从 `2.38 ms` 压至 **`1.11 ms`（903.5 Hz）**；闭环 `OT-CFM 5-Step` 单块从 `7.80 ms` 压至 **`4.82 ms`（207.5 chunk/s，RHC-6 等效 1,245 Hz，仅占 240 ms 窗口的 2.0%）**；
  - 注：当前离线 WSL2 无 DNS 未安装 `onnx / onnxruntime / tensorrt`，已记录原因并预留自动化代码路径及标准 `trtexec` 命令待第 7 轮实验室 RTX 4090 一键执行。

### 可视化产出
- `outputs/week5_flow_and_deploy/week5_flow_and_deployment_dashboard.png`：四联高密度科研/工程大图（BC vs. OT-CFM 双模态轨迹、ODE 步数帕累托前沿、多后端加速柱状图、端到端时间预算甘特图）。
- `outputs/week5_flow_and_deploy/physvoi_cfm_closed_loop_demo.mp4`（及静帧预览 `cfm_demo_preview.png`）：分层 `PhysVoI-WM v2 + OT-CFM (N=5 Euler)` 实拍全闭环演示视频（含模块切换、ODE 步数、单块延迟与实时倾角 HUD）。

---

## [Round 6 / Week 6] 2026-12-22 — 真实 ONNX/ORT CUDA EP 压测、Sim2Real DR、5 种子消融与 4090 一键套件

### 新增文件
- `configs/env/train_boxes_full.yaml`、`configs/env/ood_boxes_full.yaml`：4090 全量宽距环境配置（`goal_dist ∈ [0.15, 0.43] m`，强制视觉距离感知成为主分布硬需求）。
- `src/eval/eval_sim2real_dr.py`：3 档渐进式 Sim2Real 域随机化（`Mild / Moderate / Severe`：质量 `±5%–±20%`、摩擦 `0.6–1.4×`、6 轴力矩漂移与 `1.2–3.0×` 噪声）在线 MuJoCo 闭环压测脚本，对比 5 策略并输出 `sim2real_dr_results.json`。
- `src/eval/run_multiseed_ablation.py`：多种子（默认 5 种子 `[42, 101, 202, 303, 404]`）× 5 核心消融矩阵（`E2E-VoI-MLP / w/o β-NLL / Single Model / v1 / v2 Full`）自动化批处理脚本，内置零 SciPy 依赖的配对 t 检验与精确 Wilcoxon 符号秩检验，自动导出 `paper_tables.md` 与 booktabs `paper_tables.tex`。
- `scripts/setup_4090_deploy_deps.sh`：实验室 RTX 4090 端侧部署依赖一键安装脚本（默认走清华 PyPI 镜像，支持 `--with-tensorrt`）。
- `scripts/run_4090_full_suite.sh`：支持 `--smoke` / `--full` / `--reset` 的 5 阶段断点续跑自动化实验套件（适配 `tmux` 后台执行，每阶段独立 `.done` 标记与 `.log` 日志）。

### 修改文件
- `src/eval/export_and_benchmark.py`：修复 PyTorch 2.x `TransformerEncoder` MHA 私有算子拦截（`set_fastpath_enabled(False)`），新增原生 `autocast(FP16)` 混合精度 ONNX 导出与 **ONNX Runtime CUDA EP GPU `io_binding` + `CUDA Graph`** 压测及 `batch=8` 动态轴校验。
- `src/eval/eval_flow_policy.py`：新增 `--obstacle_stress` 模式（严格对称双峰绕障演示 + `±2.5 cm` 初始位姿扰动），定量对比确定性 `BC-UNet` 与 `OT-CFM (N=5 Euler)` 的无碰撞闭环表现。
- `src/viz/week5_showcase.py`：更新 Panel C/D 展示真实 `ONNX Runtime CUDA EP FP32 & FP16 (CUDA Graph)` 压测数据与 100% 数值对齐卡片。
- `.gitignore`：严格排除 `data/*.h5`、`outputs/`、`*.pt`、`*.onnx`、`*.plan` 等大文件，确保 GitHub 仓库 `< 500 KB`、杜绝 100 MB 拒收风险。
- `docs/TECH_ISSUES_AND_SOLUTIONS.md`、`docs/INTERVIEW_QA.md`：补录问题 11–12（真实 ONNX 导出排雷、CUDA Graph、双模态障碍撞障与 Sim2Real DR），扩充术语全称表与 Q17–Q18，刷新最新简历草稿。

### 关键实验与验证结果（RTX 5070 Ti 实测）
- **本机真实 ONNX FP32/FP16 导出与 ORT CUDA EP 500 次预热压测**：
  - 4 大模块全部无损导出动态 batch `.onnx`（FP32 + FP16），全部通过 `onnx.checker` 与 `batch=8` 校验；
  - OOD 150 样本 `NetVoI` 决策一致率：`ORT FP32` = **`100.00%`**（误差 `7.49e-4`），`ORT FP16` = **`100.00%`**（误差 `1.61e-3`）；
  - `PreContactVoI v2`：`4.70 ms → 1.64 ms`（**`2.87×`**, `610.9 Hz`, P95 `2.02 ms`）；
  - `OT-CFM 5-Step`：`8.25 ms → 3.56 ms`（**`2.32×`**, `281.0 chunk/s`, P95 `4.30 ms`, RHC-6 等效 **`1,686 Hz`**）；
  - 接触前总耗时（`DINOv2 + VoI Gate`）：`7.15 ms → 3.46 ms`（**`289.0 Hz`**）。
- **双模态中心障碍 + `±2.5 cm` 初始位姿扰动对比（N=20 实机闭环）**：
  - `BC-UNet`：无碰撞成功率 **`75.0%`**（撞障率 `25.0%`，平均间隙 `3.43 cm`）；
  - `OT-CFM (N=5 Euler)`：无碰撞成功率 **`100.0%`（`+25.0 pp`，0% 撞障，平均间隙 `4.86 cm`）**。
- **4090 一键套件本机强制 `--smoke` 冒烟验证**：`bash scripts/run_4090_full_suite.sh --smoke` 全部 5 阶段零报错跑通，并验证断点续跑（Stage 1 自动跳过）与 `paper_tables.md/.tex` 自动生成。

### 刷新可视化产出
- `outputs/week5_flow_and_deploy/week5_flow_and_deployment_dashboard.png`：已刷新为真实 `ONNX Runtime CUDA EP FP32 / FP16 (CUDA Graph)` 压测对比柱状图与 100% ONNX 数值对齐数据。

---

## [Round 7–8 / Final v1.0 Release] 2026-12-26 — RTX 4090 全量定稿、3 张出版级作品集大图、Streamlit 实时演示与求职终极包

### 新增文件
- `src/viz/final_portfolio_figures.py`：读取 `outputs/final_4090/` 全部权威实测 JSON 与本机 RTX 5070 Ti 压测文件，生成 3 张色盲友好出版级大图至 `outputs/final_showcase/`（同步拷贝至 `assets/`）。
  - 输入：`outputs/final_4090/{multiseed_ablation_raw.json, dino_probe_metrics.json, sim2real_dr_results.json, bimodal_obstacle_stress.json, flow_closed_loop_eval.json, deployment_benchmark.json}`、`outputs/week5_flow_and_deploy/deployment_benchmark.json`。
  - 输出：`fig1_multiseed_ablation_and_physics.png`、`fig2_sim2real_dr_and_cfm_robustness.png`、`fig3_dual_gpu_deployment_benchmark.png`。
- `src/viz/app_demo.py` & `scripts/launch_demo.sh`：加载 RTX 4090 定稿权重（`physvoi_wm_v2_seed0.pt`、`flow_grasp_policy.pt`）驱动实时 MuJoCo 闭环的 Streamlit 面试交互演示面板与一键启动脚本。支持 3 套面试一键预设、盒型（ID/OOD）/隐含质心/搬运距离/剩余时间/倾角上限/执行器（OSC vs. OT-CFM）/Sim2Real DR 自由调节，实时输出初始观测与几何预测、64 粒子 VoI 门控值、50 Hz 6 轴腕部力矩波形、2D 质心信念坍缩图及 H.264 MP4 执行视频回放。
- `assets/demo{1,2,3}_*.gif` & `assets/videos/*.mp4`：经 `ffmpeg` 调色板优化转码的 3 段轻量高清晰度展示 GIF（`850 KB / 867 KB / 1.5 MB`）与 3 段高清实拍 MP4 视频（`708 KB / 630 KB / 529 KB`），连同 3 张终版静图 `assets/` 总计仅 **`7.0 MB`**。
- `RELEASE_NOTES.md`：专为 GitHub Releases (`v1.0-release`) 打造的发布说明文档（内置全量 4090 实测主表、3 张高清大图、3 段 GIF/HD MP4 视频入口及预训练权重一键复现指南）。
- `docs/RESUME_AND_PITCH.md`（本地私有，`.gitignore` 已隔离）：包含精准对标图二（具身智能）与图三（世界模型）的中英文博士简历定稿模块、1 分钟/3 分钟面试口述逐字稿、以及针对 3 个真实实验边界现象的坦诚深度应答。

### 修改文件
- `README.md`：按顶会开源作品集标准全面重写，首屏内嵌 3 段轻量 GIF 动图、Mermaid 系统架构图、3 张终版高清大图、RTX 4090 5 种子消融主表（严格遵循实测统计诚实口径）、300 回合 Sim2Real DR 表、双端（RTX 5070 Ti vs. RTX 4090）端侧部署对照表与一键复现/Demo 启动说明。
- `src/models/visual_encoder.py`、`scripts/setup_4090_deploy_deps.sh`、`scripts/run_4090_full_suite.sh`：合入 4090 跨机实测修复（DINOv2 本地缓存优先 + `hf-mirror` 自动回退、Conda 路径自适应、Stage 1 单线程 `llvmpipe` 隔离规避 WSL2 D3D12 并发崩溃、Stage 2→3→5 权重与目录解耦）。
- `docs/INTERVIEW_QA.md`、`docs/TECH_ISSUES_AND_SOLUTIONS.md`：同步更新 RTX 4090 终版定稿数据，新增问题 13–14 与 Q19–Q21（诚实剖析 5,000 样本 E2E 渐近收敛与不可约先验失配、Sim2Real DR 跨档抽样方差、零样本 OT-CFM 开环滞后与 WSL2 D3D12 排雷）。

### RTX 4090 全量权威定稿数据 & 双端部署验收摘要
- **5 随机种子宽距全量消融（5,000 ID / 1,000 OOD，`goal_dist ∈ [0.15, 0.43] m`）**：
  - 冻结 DINOv2 探针：可见搬运距离 $R^2 = +0.997 / +0.993$，隐含质心 $R^2 = -0.02 / -0.06$（零泄露）；
  - `PhysVoI-WM v2` 取得全组最低 ID Regret（**`0.36 ± 0.04 pp`**）与 OOD Regret（**`1.06 ± 0.07 pp`**，对 `E2E-VoI-MLP` 配对 t 检验 `p = 0.0714`）；
  - $\beta$-NLL 将物理世界模型倾角 MAE 暴降 **73.2% ID（`2.72° → 0.73°`）** 与 **79.4% OOD（`8.87° → 1.83°`）**；
  - 隐含质心后验 MAE 达亚毫米级：**`0.31 ± 0.02 mm`（ID） / `3.47 ± 0.23 mm`（未见 OOD）**；
  - `v2` 相对未校准 `v1` 压降 OOD ECE **25.4%（`0.232 → 0.173`）**、OOD Brier **13.6%（`0.236 → 0.204`）**（诚实记录大样本下 `E2E-VoI-MLP` 总 OOD ECE 为 `0.156`）。
- **300 回合 Sim2Real 域随机化（Mild / Moderate / Severe，各 N=100）**：
  - `PhysVoI-WM v2 (OSC)`：**`91% / 90% / 93%`**，同档领先固定策略 **`+18–26 pp`**，**0.0% 滑落**；
  - `PhysVoI-WM v2 + OT-CFM (N=5)`（零样本无 DR 示范）：**`87% / 86% / 84%`**，**0.0% 滑落**；
  - `Always Probe (WM)` 平均倾角（`4.95° / 4.92° / 4.69°`）三档全部优于静力学解析公式（`5.60° / 5.84° / 5.15°`）。
- **双模态中心障碍 + `±2.5 cm` 位姿扰动（N=30, 4090）**：`OT-CFM (N=5 Euler)` **`100.0%`** 无碰撞成功率（`0/30` 撞障，间隙 `5.15 cm`，倾角 `5.25°`）碾压 `BC-UNet` **`66.7%`（`+33.3 pp`**，`8/30` 撞障，倾角 `7.44°`）。
- **双端部署压测（500 次预热，batch=1）**：两张 GPU 上 OOD `NetVoI` 决策一致率均为 **`100.00%`**，峰值显存仅 **`166.3 MB`**；
  - **RTX 5070 Ti Laptop**：接触前总耗时 **`3.46 ms (289 Hz)`**，OT-CFM 5-Step **`3.56 ms (281 chunk/s，RHC-6 等效 1,686 Hz)`**；
  - **RTX 4090 Desktop**：接触前总耗时 **`3.13 ms (319 Hz)`**，OT-CFM 5-Step **`2.60 ms (385 chunk/s，RHC-6 等效 2,309 Hz)`**。
- **Streamlit 交互 Demo 实机验活**：`python src/viz/app_demo.py --selftest` 3 套预设全 `PASS`（含 OOD `long_bar_ood` + OT-CFM + Mild DR 实时 H.264 视频编码），`bash scripts/launch_demo.sh` 探活返回 `HTTP 200 ok`。






