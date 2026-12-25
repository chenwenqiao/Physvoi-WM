#!/usr/bin/env bash
# =============================================================================
# PhysVoI-WM Unified Experiment Runner (--smoke for laptop / --full for RTX 4090)
# =============================================================================
# Features:
#   - Resumable stage markers (`logs/<mode>/stage_N.done`) for safe tmux runs
#   - Independent per-stage stdout/stderr logs in `logs/<mode>/`
#   - Exact 6-stage pipeline:
#       Stage 1: Wide-distance counterfactual data collection + frozen DINOv2 extraction
#       Stage 2: Multi-seed full 5-variant ablation + paper_tables.md/.tex
#       Stage 3: 3-tier Sim2Real Domain Randomization live MuJoCo closed-loop test
#       Stage 4: OT-CFM continuous demo collection + training + bimodal obstacle stress
#       Stage 5: Real ONNX FP32/FP16 export + ORT CUDA EP (and TRT if available) benchmark
#       Stage 6: Final portfolio figure refresh
#
# Usage:
#   bash scripts/run_4090_full_suite.sh --smoke         # Fast ~2-3 min laptop verification
#   tmux new -s physvoi "bash scripts/run_4090_full_suite.sh --full"
#   bash scripts/run_4090_full_suite.sh --full --reset  # Clear resume markers and rerun all
# =============================================================================
set -euo pipefail

MODE="smoke"
RESET=0
for arg in "$@"; do
  case "$arg" in
    --smoke) MODE="smoke" ;;
    --full)  MODE="full" ;;
    --reset) RESET=1 ;;
    *) echo "Unknown flag: $arg (use --smoke | --full [--reset])"; exit 1 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-uav_wm}"
if [ -n "${CONDA_PREFIX:-}" ] && [ "${CONDA_DEFAULT_ENV:-}" = "$CONDA_ENV" ]; then
  PY="${CONDA_PREFIX}/bin/python"
elif [ -x "${HOME}/miniconda3/envs/${CONDA_ENV}/bin/python" ]; then
  PY="${HOME}/miniconda3/envs/${CONDA_ENV}/bin/python"
elif [ -x "${HOME}/anaconda3/envs/${CONDA_ENV}/bin/python" ]; then
  PY="${HOME}/anaconda3/envs/${CONDA_ENV}/bin/python"
elif [ -x "${HOME}/miniforge3/envs/${CONDA_ENV}/bin/python" ]; then
  PY="${HOME}/miniforge3/envs/${CONDA_ENV}/bin/python"
else
  PY="$(command -v python)"
fi
echo "[Runner] Using Python: ${PY}"
export MUJOCO_GL=egl
export PYTHONPATH="$ROOT"
# Let FrozenDINOv2Encoder prefer local cache and auto-download if uncached on a new machine
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if [ "$MODE" == "smoke" ]; then
  OUT_DIR="outputs/smoke_4090_suite"
  LOG_DIR="${OUT_DIR}/logs"
  TRAIN_H5="${OUT_DIR}/train_smoke_40.h5"
  OOD_H5="${OUT_DIR}/ood_smoke_20.h5"
  FLOW_H5="${OUT_DIR}/flow_demos_smoke_12.h5"
  HW_CFG="laptop_5070ti"
  N_TRAIN=40
  N_OOD=20
  N_PROCS=8
  SEEDS="42 101"
  WM_EPOCHS=6
  BATCH_SIZE=32
  DR_EPS=3
  FLOW_EPS=12
  FLOW_EPOCHS=6
  OBS_PAIRS=4
  OBS_EVAL=4
  OBS_EPOCHS=8
  BENCH_ITERS=30
else
  OUT_DIR="outputs/final_4090"
  LOG_DIR="${OUT_DIR}/logs"
  TRAIN_H5="data/train_boxes_full_5000.h5"
  OOD_H5="data/ood_boxes_full_1000.h5"
  FLOW_H5="data/flow_demos_full_1000.h5"
  HW_CFG="desktop_4090"
  N_TRAIN=5000
  N_OOD=1000
  N_PROCS=16
  SEEDS="42 101 202 303 404"
  WM_EPOCHS=100
  BATCH_SIZE=256
  DR_EPS=100
  FLOW_EPS=1000
  FLOW_EPOCHS=100
  OBS_PAIRS=40
  OBS_EVAL=30
  OBS_EPOCHS=60
  BENCH_ITERS=500
fi

if [ "$RESET" -eq 1 ]; then
  rm -rf "$LOG_DIR"
fi
mkdir -p data "$OUT_DIR" "$LOG_DIR"

run_stage() {
  local stage_id="$1"
  local desc="$2"
  shift 2
  local marker="${LOG_DIR}/stage_${stage_id}.done"
  local logfile="${LOG_DIR}/stage_${stage_id}.log"
  if [ -f "$marker" ]; then
    echo "[SKIP] Stage ${stage_id} (${desc}) already completed (${marker})."
    return 0
  fi
  echo "=================================================================="
  echo "[START] Stage ${stage_id}: ${desc} (mode=${MODE})"
  echo "        Log -> ${logfile}"
  echo "=================================================================="
  local t0=$(date +%s)
  "$@" 2>&1 | tee "$logfile"
  local t1=$(date +%s)
  touch "$marker"
  echo "[DONE]  Stage ${stage_id} finished in $((t1 - t0))s."
}

# Stage 1: Wide-distance counterfactual data collection + frozen DINOv2 extraction
run_stage 1 "Wide-Distance Counterfactual Collection + DINOv2 Extraction" bash -c "
  set -euo pipefail
  # 原始代码
  # $PY src/data/collect_counterfactual.py hardware=${HW_CFG} env=train_boxes_full +num_episodes=${N_TRAIN} +num_procs=${N_PROCS} +output_path=${TRAIN_H5} seed=42
  # $PY src/data/collect_counterfactual.py hardware=${HW_CFG} env=ood_boxes_full +num_episodes=${N_OOD} +num_procs=${N_PROCS} +output_path=${OOD_H5} seed=10042
  # 给 Stage 1 的两条采集命令加上纯 CPU 软渲染环境变量，并用 +collect_gl=egl 覆盖默认的 osmesa
  GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY src/data/collect_counterfactual.py hardware=${HW_CFG} env=train_boxes_full +num_episodes=${N_TRAIN} +num_procs=${N_PROCS} ++collect_gl=egl +output_path=${TRAIN_H5} seed=42
  GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY src/data/collect_counterfactual.py hardware=${HW_CFG} env=ood_boxes_full +num_episodes=${N_OOD} +num_procs=${N_PROCS} ++collect_gl=egl +output_path=${OOD_H5} seed=10042
  $PY src/data/extract_dino.py --h5_paths ${TRAIN_H5} ${OOD_H5} --batch_size 64 --device cuda --metrics_out ${OUT_DIR}/dino_probe_metrics.json
"

# Stage 2: Multi-seed full 5-variant ablation + LaTeX/Markdown paper tables
run_stage 2 "Multi-Seed 5-Variant Ablation + Paper Tables" \
  $PY src/eval/run_multiseed_ablation.py \
    --train_h5 "$TRAIN_H5" \
    --ood_h5 "$OOD_H5" \
    --seeds $SEEDS \
    --epochs "$WM_EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --out_dir "$OUT_DIR"

# Stage 3: OT-CFM continuous demo collection + training + bimodal obstacle stress test
run_stage 3 "OT-CFM Continuous Demos, Training & Bimodal Obstacle Stress Test" bash -c "
  set -euo pipefail
  # 原始指令
  # $PY src/data/collect_flow_demos.py --num_episodes ${FLOW_EPS} --seed 5001 --out_path ${FLOW_H5}
  # $PY src/train_flow_policy.py --demo_h5 ${FLOW_H5} --epochs ${FLOW_EPOCHS} --batch_size ${BATCH_SIZE} --out_dir ${OUT_DIR}
  # $PY src/eval/eval_flow_policy.py --obstacle_stress --n_train_pairs ${OBS_PAIRS} --n_eval_eps ${OBS_EVAL} --train_epochs ${OBS_EPOCHS} --out_dir ${OUT_DIR}
  # 修改后指令
  $PY src/data/collect_flow_demos.py --num_episodes ${FLOW_EPS} --seed 5001 --out_path ${FLOW_H5} --wm_ckpt ${OUT_DIR}/physvoi_wm_v2_seed0.pt
  $PY src/train_flow_policy.py --demo_h5 ${FLOW_H5} --epochs ${FLOW_EPOCHS} --batch_size ${BATCH_SIZE} --out_dir ${OUT_DIR}
  $PY src/eval/eval_flow_policy.py --obstacle_stress --n_train_pairs ${OBS_PAIRS} --n_eval_eps ${OBS_EVAL} --train_epochs ${OBS_EPOCHS} --out_dir ${OUT_DIR} --wm_ckpt ${OUT_DIR}/physvoi_wm_v2_seed0.pt
  # 第八轮所有图表都统一使用 4090 全量模型数据
  $PY src/eval/eval_flow_policy.py --out_dir ${OUT_DIR} --wm_ckpt ${OUT_DIR}/physvoi_wm_v2_seed0.pt

"

# Stage 4: 3-Tier Sim2Real Domain Randomization live MuJoCo closed-loop benchmark
run_stage 4 "3-Tier Sim2Real Domain Randomization Live MuJoCo Benchmark" \
  $PY src/eval/eval_sim2real_dr.py \
    --wm_ckpt "${OUT_DIR}/physvoi_wm_v2_seed0.pt" \
    --cfm_ckpt "${OUT_DIR}/flow_grasp_policy.pt" \
    --eps_per_tier "$DR_EPS" \
    --out_json "${OUT_DIR}/sim2real_dr_results.json"

# Stage 5: Real ONNX FP32/FP16 Export + ONNX Runtime CUDA EP (and TRT if available) Benchmark
run_stage 5 "Real ONNX FP32/FP16 Export & Multi-Backend GPU Benchmark" \
  $PY src/eval/export_and_benchmark.py \
    --wm_ckpt "${OUT_DIR}/physvoi_wm_v2_seed0.pt" \
    --cfm_ckpt "${OUT_DIR}/flow_grasp_policy.pt" \
    --ood_h5 "$OOD_H5" \
    --out_dir "$OUT_DIR" \
    --iters "$BENCH_ITERS"

echo "=================================================================="
echo "[ALL STAGES COMPLETED] Mode=${MODE} | Output dir: ${OUT_DIR}"
echo "Key retrieval files:"
ls -lh "${OUT_DIR}"/*.json "${OUT_DIR}"/*.md "${OUT_DIR}"/*.tex 2>/dev/null || true
echo "=================================================================="
