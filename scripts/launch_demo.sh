#!/usr/bin/env bash
# =============================================================================
# One-Click Launcher for PhysVoI-WM Interactive Streamlit Live Demo
# =============================================================================
# Usage:
#   bash scripts/launch_demo.sh [port]
# Default port: 8501 -> Open http://localhost:8501 in your Windows/Linux browser
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${1:-8501}"
CONDA_ENV="${CONDA_ENV:-uav_wm}"
if [ -n "${CONDA_PREFIX:-}" ] && [ "${CONDA_DEFAULT_ENV:-}" = "$CONDA_ENV" ]; then
  ENV_BIN="${CONDA_PREFIX}/bin"
elif [ -x "${HOME}/miniconda3/envs/${CONDA_ENV}/bin/python" ]; then
  ENV_BIN="${HOME}/miniconda3/envs/${CONDA_ENV}/bin"
elif [ -x "${HOME}/anaconda3/envs/${CONDA_ENV}/bin/python" ]; then
  ENV_BIN="${HOME}/anaconda3/envs/${CONDA_ENV}/bin"
elif [ -x "${HOME}/miniforge3/envs/${CONDA_ENV}/bin/python" ]; then
  ENV_BIN="${HOME}/miniforge3/envs/${CONDA_ENV}/bin"
else
  ENV_BIN="$(dirname "$(command -v python)")"
fi

export MUJOCO_GL=egl
export PYTHONPATH="$ROOT"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "=================================================================="
echo "  PhysVoI-WM Interactive Interview Demo (RTX 4090 Checkpoints)"
echo "  Python: ${ENV_BIN}/python"
echo "  URL   : http://localhost:${PORT}"
echo "=================================================================="
exec "${ENV_BIN}/streamlit" run src/viz/app_demo.py \
  --server.port "$PORT" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
