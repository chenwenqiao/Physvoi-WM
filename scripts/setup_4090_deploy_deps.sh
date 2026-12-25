#!/usr/bin/env bash
# Setup deployment dependencies on Lab RTX 4090 (or laptop) using Tsinghua PyPI mirror.
# Usage: bash scripts/setup_4090_deploy_deps.sh [--with-tensorrt]
set -euo pipefail

# Load proxy / conda env if defined in ~/.bashrc
source ~/.bashrc 2>/dev/null || true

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
PIP_BIN="${ENV_BIN}/pip"
PY_BIN="${ENV_BIN}/python"
MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

if [ ! -x "$PIP_BIN" ]; then
  echo "[ERROR] Conda env '${CONDA_ENV}' not found at ${PIP_BIN}. Activate '${CONDA_ENV}' or set CONDA_ENV=<name> and retry."
  exit 1
fi

echo "[Setup] Testing connectivity to Tsinghua PyPI mirror..."
# 既能显示真实网络报错，又避免 head -n 3 触发 pipefail 的 SIGPIPE 误杀）
# curl -I -s --connect-timeout 10 "${MIRROR}/" | head -n 3

RESP_HDR="$(curl -I -fsS --connect-timeout 10 "${MIRROR}/")" || {
  echo "[ERROR] Cannot reach ${MIRROR}. Check proxy/DNS (current http_proxy=${http_proxy:-none})."
  exit 1
}
printf '%s\n' "$RESP_HDR" | head -n 3

echo "[Setup] Installing pinned ONNX & ONNX Runtime GPU stack into '${CONDA_ENV}'..."
"$PIP_BIN" install -i "$MIRROR" \
  "onnx>=1.17.0" \
  "onnxscript>=0.5.0" \
  "onnxruntime-gpu>=1.20.0" \
  "onnxconverter-common>=1.14.0"

if [[ "${1:-}" == "--with-tensorrt" ]]; then
  echo "[Setup] Installing full TensorRT CUDA 12 runtime (~1.2 GB)..."
  "$PIP_BIN" install -i "$MIRROR" "tensorrt-cu12"
fi

echo "[Setup] Verifying installed deployment stack, MuJoCo EGL & DINOv2 cache..."
MUJOCO_GL=egl HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" "$PY_BIN" - <<'PY'
import os, torch, onnx, onnxruntime as ort, mujoco, timm
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("ONNX:", onnx.__version__, "| ORT:", ort.__version__, "| Providers:", ort.get_available_providers())
try:
    import tensorrt as trt
    print("TensorRT:", trt.__version__)
except Exception as e:
    print("TensorRT: not installed (optional; ORT CUDA EP ready)", type(e).__name__)
# Verify headless MuJoCo EGL rendering
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body pos='0 0 0'><geom type='box' size='0.1 0.1 0.1'/></body></worldbody></mujoco>")
d = mujoco.MjData(m)
r = mujoco.Renderer(m, height=64, width=64)
r.update_scene(d)
_ = r.render()
r.close()
print("MuJoCo EGL:", mujoco.__version__, "| Headless render OK")
# Pre-warm frozen DINOv2 weights (use local cache first, otherwise download via HF_ENDPOINT)
try:
    os.environ["HF_HUB_OFFLINE"] = "1"
    _ = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
    print("DINOv2 cache: OK (local)")
except Exception:
    os.environ["HF_HUB_OFFLINE"] = "0"
    _ = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
    print("DINOv2 cache: downloaded & verified OK")
PY
echo "[Setup] Done!"
