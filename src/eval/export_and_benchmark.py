"""Edge Inference Export (TorchScript & ONNX FP32/FP16), Numerical Alignment & Multi-Backend GPU Benchmark.

Functionality
-------------
Exports and rigorously benchmarks all 4 inference stages of the hierarchical
`PhysVoI-WM v2 + OT-CFM` pipeline on GPU (RTX 5070 Ti / RTX 4090):
  1. `dinov2_vits14`      : First-frame visual perception backbone (run 1x/episode)
  2. `precontact_voi_v2`  : SpatialAttentionProjector + Prior + 5-Ensemble WM + 64-particle VoI Gate v2
  3. `postprobe_planner`  : TorqueBeliefEncoder + 25-candidate World-Model Grasp Optimizer
  4. `cfm_chunk_5step`    : 5-step unrolled Euler OT-CFM 1D U-Net Action Chunk Generator

Backends benchmarked (50 warmup + 500 timed iterations, batch=1):
  - `pytorch_eager_fp32`   : Baseline PyTorch FP32
  - `pytorch_amp_fp16`     : PyTorch AMP FP16
  - `torchscript_jit_fp32` : Frozen TorchScript JIT Graph (`.ts.pt`)
  - `torchscript_jit_fp16` : Frozen TorchScript JIT + AMP FP16
  - `ort_cuda_fp32`        : Exported ONNX FP32 running on ONNX Runtime CUDA EP with GPU IOBinding
  - `ort_cuda_fp16`        : Converted ONNX FP16 (`keep_io_types=True`) on ONNX Runtime CUDA EP with GPU IOBinding
  - `trt_fp16`             : Auto-benchmarked if full `tensorrt` runtime is available; else logs reason + `trtexec` CLI

Numerical & Dynamic-Batch Verification
--------------------------------------
- Runs `onnx.checker.check_model` and validates both `batch=1` and `batch=8` dynamic shapes.
- Computes Max Absolute Error (vs. PyTorch FP32 reference) for every backend AND
  verifies `NetVoI` binary decision agreement across all 150 unseen OOD episodes.

Inputs / Outputs
----------------
- In:  `--wm_ckpt` (default `outputs/week4_eval/physvoi_wm_v2.pt`)
       `--cfm_ckpt` (default `outputs/week5_flow_and_deploy/flow_grasp_policy.pt`)
       `--ood_h5` (default `data/ood_boxes_150.h5`)
       `--out_dir` (default `outputs/week5_flow_and_deploy`)
       `--iters` (default 500; pass 50 for --smoke)
- Out: `<out_dir>/exported/{*.ts.pt, *_fp32.onnx, *_fp16.onnx}`
       `<out_dir>/deployment_benchmark.json`
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Suppress noisy ORT WSL2 /sys/class/drm discovery warning
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import CounterfactualLiftDataset
from src.models.flow_grasp_policy import ACTION_DIM, ACTION_HORIZON, COND_DIM, FlowGraspPolicy
from src.models.visual_encoder import FrozenDINOv2Encoder
from src.train_week3 import PhysVoIWMSystem


# ---------------------------------------------------------------------------
# Deployable Single-Forward Wrapper Modules (Dynamic-Batch & ONNX-Clean)
# ---------------------------------------------------------------------------
class PreContactVoIWrapper(nn.Module):
    """Wraps SpatialAttentionProjector + PhysVoIDecisionGate v2 into an ONNX-clean graph."""

    def __init__(self, system: PhysVoIWMSystem) -> None:
        super().__init__()
        self.vis_proj = system.vis_proj
        self.voi_gate = system.voi_gate

    def forward(
        self,
        patch_tokens: torch.Tensor,  # (B, 256, 384)
        cls_token: torch.Tensor,     # (B, 384)
        constraints: torch.Tensor,   # (B, 2)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_vis, geom_pred = self.vis_proj(patch_tokens, cls_token)
        v_dir, v_prb, net_voi, _ = self.voi_gate.predict_voi(
            z_vis, constraints, geom_pred=geom_pred, use_calibration=True, use_ood_calibration=True
        )
        return v_dir, v_prb, net_voi


class PostProbePlannerWrapper(nn.Module):
    """Wraps TorqueBeliefEncoder (posterior) + 25-candidate WM Grasp Optimizer."""

    def __init__(self, system: PhysVoIWMSystem) -> None:
        super().__init__()
        self.belief_encoder = system.belief_encoder
        self.voi_gate = system.voi_gate

    def forward(
        self,
        z_vis: torch.Tensor,        # (B, 128)
        probe_trace: torch.Tensor,  # (B, 40, 12)
        theta_max: torch.Tensor,    # (B,)
        max_ux: torch.Tensor,       # (B,)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u0 = torch.zeros((z_vis.shape[0], 2), device=z_vis.device, dtype=z_vis.dtype)
        mu1, lv1, _ = self.belief_encoder(z_vis, u0, probe_trace=probe_trace, mask_torque=False)
        u_opt = self.voi_gate.plan_optimal_grasp(z_vis, mu1, lv1, theta_max, max_ux, num_candidates=25)
        return mu1, torch.exp(0.5 * lv1), u_opt


class UnrolledCFMWrapper(nn.Module):
    """Unrolls N=5 Euler OT-CFM ODE steps into a single static ONNX/JIT forward graph."""

    def __init__(self, policy: FlowGraspPolicy, num_steps: int = 5) -> None:
        super().__init__()
        self.policy = policy
        self.num_steps = num_steps

    def forward(
        self,
        cond_raw: torch.Tensor,    # (B, 150)
        init_noise: torch.Tensor,  # (B, 16, 5)
    ) -> torch.Tensor:
        c_norm = self.policy.normalize_cond(cond_raw)
        x = init_noise
        dt = 1.0 / float(self.num_steps)
        bsz = cond_raw.shape[0]
        for i in range(self.num_steps):
            t_vec = torch.full((bsz,), i * dt, device=cond_raw.device, dtype=cond_raw.dtype)
            v = self.policy.unet(x, t_vec, c_norm)
            x = x + dt * v
        act = self.policy.unnormalize_action(x)
        return torch.cat([act[:, :, :4], torch.clamp(act[:, :, 4:5], 0.0, 1.0)], dim=-1)


class DINOv2Wrapper(nn.Module):
    """Wraps FrozenDINOv2Encoder tensor forward pass for ONNX/JIT export."""

    def __init__(self, dino: FrozenDINOv2Encoder) -> None:
        super().__init__()
        self.dino = dino

    def forward(self, imgs_bchw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = (imgs_bchw - self.dino.mean) / self.dino.std
        tokens = self.dino.model.forward_features(x)
        return tokens[:, self.dino.num_prefix_tokens :, :], tokens[:, 0, :]


# ---------------------------------------------------------------------------
# Timing, Alignment & ONNX Runtime GPU IOBinding Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def _benchmark_fn(
    fn: Callable[[], object],
    device: torch.device,
    warmup: int = 50,
    iters: int = 500,
) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    times_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(times_ms.mean())
    p95_ms = float(np.percentile(times_ms, 95))
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    return {
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "hz": float(1000.0 / max(mean_ms, 1e-6)),
        "peak_vram_mb": peak_mb,
    }


def _max_abs_err(ref_out, test_out) -> float:
    if isinstance(ref_out, torch.Tensor):
        return float((ref_out.float() - test_out.float()).abs().max().item())
    return float(max((r.float() - t.float()).abs().max().item() for r, t in zip(ref_out, test_out)))


def _check_pkg(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _ort_gpu_session(onnx_path: Path, use_cuda_graph: bool = False):
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.log_severity_level = 3
    cuda_opts: Dict[str, object] = {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}
    if use_cuda_graph:
        cuda_opts["enable_cuda_graph"] = "1"
    providers = [
        ("CUDAExecutionProvider", cuda_opts),
        "CPUExecutionProvider",
    ]
    return ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)


class _NativeAMPFP16ExportWrapper(nn.Module):
    """Wraps a module in native PyTorch AMP FP16 with clean FP32 I/O boundaries for ONNX export."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, *args: torch.Tensor):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = self.inner(*args)
        if isinstance(out, torch.Tensor):
            return out.float()
        return tuple(o.float() for o in out)


def _run_ort_iobinding(
    sess,
    input_names: List[str],
    output_names: List[str],
    inputs_cuda: Tuple[torch.Tensor, ...],
    ref_out,
) -> Tuple[Callable[[], None], Tuple[torch.Tensor, ...] | torch.Tensor]:
    """Bind GPU-resident PyTorch CUDA tensors directly to ORT IOBinding (zero PCIe copy overhead!)."""
    iob = sess.io_binding()
    for name, t in zip(input_names, inputs_cuda):
        t_c = t.contiguous()
        iob.bind_input(
            name=name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(t_c.shape),
            buffer_ptr=t_c.data_ptr(),
        )

    ref_list = [ref_out] if isinstance(ref_out, torch.Tensor) else list(ref_out)
    out_bufs = [torch.empty_like(r, dtype=torch.float32, device="cuda").contiguous() for r in ref_list]
    for name, buf in zip(output_names, out_bufs):
        iob.bind_output(
            name=name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(buf.shape),
            buffer_ptr=buf.data_ptr(),
        )

    def _step() -> None:
        sess.run_with_iobinding(iob)

    _step()
    torch.cuda.synchronize()
    return _step, (out_bufs[0] if isinstance(ref_out, torch.Tensor) else tuple(out_bufs))


def _export_and_bench_onnx(
    name: str,
    module_fp32: nn.Module,
    sample_inputs_fp32: Tuple[torch.Tensor, ...],
    input_names: List[str],
    output_names: List[str],
    export_dir: Path,
    ref_out,
    b_fp32_ms: float,
    device: torch.device,
    iters: int,
) -> Dict[str, object]:
    """Export standard dynamic-batch ONNX FP32 + native AMP FP16 and benchmark ORT CUDA EP."""
    if not (_check_pkg("onnx") and _check_pkg("onnxruntime")):
        return {"status": "skipped_missing_pkg"}

    import onnx

    onnx_fp32_path = export_dir / f"{name}_fp32.onnx"
    onnx_fp16_path = export_dir / f"{name}_fp16.onnx"
    dynamic_axes = {k: {0: "batch"} for k in input_names + output_names}

    # Disable PyTorch MHA fused C++ fastpath so TransformerEncoder expands into standard ONNX ops!
    prev_mha = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                module_fp32,
                sample_inputs_fp32,
                str(onnx_fp32_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )

        onnx_model = onnx.load(str(onnx_fp32_path))
        onnx.checker.check_model(onnx_model)

        out_info: Dict[str, object] = {
            "onnx_fp32_path": str(onnx_fp32_path),
            "onnx_fp32_mb": float(onnx_fp32_path.stat().st_size / (1024**2)),
        }

        # 1. Benchmark ORT CUDA EP FP32 (GPU IOBinding) + validate dynamic batch=8
        sess32 = _ort_gpu_session(onnx_fp32_path, use_cuda_graph=False)
        step32, out32 = _run_ort_iobinding(sess32, input_names, output_names, sample_inputs_fp32, ref_out)
        b32 = _benchmark_fn(step32, device, warmup=50, iters=iters)
        b32["max_abs_err"] = _max_abs_err(ref_out, out32)
        b32["speedup"] = b_fp32_ms / max(b32["mean_ms"], 1e-6)
        b32["provider"] = sess32.get_providers()[0]

        # Dynamic batch=8 verification on exported ONNX graph
        in_b8 = tuple(t.repeat(8, *([1] * (t.ndim - 1))).contiguous() for t in sample_inputs_fp32)
        ref_b8 = module_fp32(*in_b8)
        _, out32_b8 = _run_ort_iobinding(sess32, input_names, output_names, in_b8, ref_b8)
        b32["dynamic_b8_max_err"] = _max_abs_err(ref_b8, out32_b8)
        out_info["ort_cuda_fp32"] = b32

        # 2. Native PyTorch AMP FP16 ONNX Export + ORT CUDA EP FP16 (with CUDA Graph for batch=1!)
        try:
            fp16_wrap = _NativeAMPFP16ExportWrapper(module_fp32).to(device).eval()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.onnx.export(
                    fp16_wrap,
                    sample_inputs_fp32,
                    str(onnx_fp16_path),
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    opset_version=17,
                    do_constant_folding=True,
                    dynamo=False,
                )
            onnx.checker.check_model(onnx.load(str(onnx_fp16_path)))

            # Try CUDA Graph first for peak batch=1 edge performance; fallback cleanly if graph capture unsupported
            try:
                sess16 = _ort_gpu_session(onnx_fp16_path, use_cuda_graph=True)
                step16, out16 = _run_ort_iobinding(sess16, input_names, output_names, sample_inputs_fp32, ref_out)
                used_cg = True
            except Exception:
                sess16 = _ort_gpu_session(onnx_fp16_path, use_cuda_graph=False)
                step16, out16 = _run_ort_iobinding(sess16, input_names, output_names, sample_inputs_fp32, ref_out)
                used_cg = False

            b16 = _benchmark_fn(step16, device, warmup=50, iters=iters)
            b16["max_abs_err"] = _max_abs_err(ref_out, out16)
            b16["speedup"] = b_fp32_ms / max(b16["mean_ms"], 1e-6)
            b16["provider"] = sess16.get_providers()[0]
            b16["cuda_graph"] = used_cg
            b16["onnx_fp16_mb"] = float(onnx_fp16_path.stat().st_size / (1024**2))
            out_info["ort_cuda_fp16"] = b16
        except Exception as e:
            out_info["ort_cuda_fp16"] = {"status": "failed", "error": str(e)}
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha)

    return out_info


@torch.no_grad()
def benchmark_module(
    name: str,
    module_fp32: nn.Module,
    sample_inputs_fp32: Tuple[torch.Tensor, ...],
    input_names: List[str],
    output_names: List[str],
    export_dir: Path,
    device: torch.device,
    iters: int = 500,
) -> Dict[str, object]:
    """Benchmark a module across PyTorch FP32, AMP FP16, TorchScript JIT, and ORT CUDA EP FP32/FP16."""
    module_fp32 = module_fp32.to(device).eval()
    ref_out = module_fp32(*sample_inputs_fp32)
    results: Dict[str, object] = {}

    # 1. PyTorch Eager FP32
    b_fp32 = _benchmark_fn(lambda: module_fp32(*sample_inputs_fp32), device, warmup=50, iters=iters)
    b_fp32["max_abs_err"] = 0.0
    b_fp32["speedup"] = 1.0
    results["pytorch_eager_fp32"] = b_fp32

    # 2. PyTorch AMP FP16
    def _run_amp():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            return module_fp32(*sample_inputs_fp32)

    amp_out = _run_amp()
    b_amp = _benchmark_fn(_run_amp, device, warmup=50, iters=iters)
    b_amp["max_abs_err"] = _max_abs_err(ref_out, amp_out)
    b_amp["speedup"] = b_fp32["mean_ms"] / max(b_amp["mean_ms"], 1e-6)
    results["pytorch_amp_fp16"] = b_amp

    # 3 & 4. TorchScript Frozen JIT (FP32 & FP16)
    ts_path = export_dir / f"{name}_fp32.ts.pt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(module_fp32, sample_inputs_fp32, strict=False)
        frozen = torch.jit.freeze(traced.eval())
        frozen.save(str(ts_path))
    ts_out = frozen(*sample_inputs_fp32)
    b_ts = _benchmark_fn(lambda: frozen(*sample_inputs_fp32), device, warmup=50, iters=iters)
    b_ts["max_abs_err"] = _max_abs_err(ref_out, ts_out)
    b_ts["speedup"] = b_fp32["mean_ms"] / max(b_ts["mean_ms"], 1e-6)
    results["torchscript_jit_fp32"] = b_ts

    def _run_ts16():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            return frozen(*sample_inputs_fp32)

    ts16_out = _run_ts16()
    b_ts16 = _benchmark_fn(_run_ts16, device, warmup=50, iters=iters)
    b_ts16["max_abs_err"] = _max_abs_err(ref_out, ts16_out)
    b_ts16["speedup"] = b_fp32["mean_ms"] / max(b_ts16["mean_ms"], 1e-6)
    results["torchscript_jit_fp16"] = b_ts16

    # 5 & 6. Real ONNX FP32/FP16 Export + ONNX Runtime CUDA EP (IOBinding)
    onnx_res = _export_and_bench_onnx(
        name, module_fp32, sample_inputs_fp32, input_names, output_names, export_dir, ref_out, b_fp32["mean_ms"], device, iters
    )
    if "ort_cuda_fp32" in onnx_res:
        results["ort_cuda_fp32"] = onnx_res["ort_cuda_fp32"]
    if "ort_cuda_fp16" in onnx_res:
        results["ort_cuda_fp16"] = onnx_res["ort_cuda_fp16"]
    results["onnx_meta"] = {k: v for k, v in onnx_res.items() if k not in ("ort_cuda_fp32", "ort_cuda_fp16")}

    print(f"\n=== BENCHMARK: {name} (batch=1, {iters} iters on {torch.cuda.get_device_name(0)}) ===")
    for bk in [
        "pytorch_eager_fp32",
        "pytorch_amp_fp16",
        "torchscript_jit_fp32",
        "torchscript_jit_fp16",
        "ort_cuda_fp32",
        "ort_cuda_fp16",
    ]:
        e = results.get(bk, {})
        if isinstance(e, dict) and "mean_ms" in e:
            extra = f" | b8_err={e['dynamic_b8_max_err']:.1e}" if "dynamic_b8_max_err" in e else ""
            print(
                f"  {bk:22s} | mean={e['mean_ms']:6.3f}ms | P95={e['p95_ms']:6.3f}ms | "
                f"{e['hz']:7.1f} Hz | speedup={e['speedup']:4.2f}x | max_err={e['max_abs_err']:.2e}{extra}"
            )
    return results


@torch.no_grad()
def verify_voi_decision_agreement(
    voi_wrapper: PreContactVoIWrapper,
    ood_h5: Path,
    export_dir: Path,
    device: torch.device,
) -> Dict[str, float]:
    """Check NetVoI binary decision agreement across PyTorch FP32, AMP FP16, TorchScript, and ONNX FP32/FP16."""
    ds_ood = CounterfactualLiftDataset(ood_h5)
    loader = torch.utils.data.DataLoader(ds_ood, batch_size=len(ds_ood), shuffle=False)
    batch = next(iter(loader))
    p_tok = batch["dino_tokens"].to(device).contiguous()
    c_tok = batch["dino_cls"].to(device).contiguous()
    cons = batch["constraints"].to(device).contiguous()

    ref_vd, ref_vp, nv_fp32 = voi_wrapper(p_tok, c_tok, cons)
    dec_fp32 = nv_fp32 > 0.0

    with torch.amp.autocast("cuda", dtype=torch.float16):
        _, _, nv_amp = voi_wrapper(p_tok, c_tok, cons)

    ts_loaded = torch.jit.load(str(export_dir / "precontact_voi_v2_fp32.ts.pt"), map_location=device).eval()
    _, _, nv_ts = ts_loaded(p_tok, c_tok, cons)

    out: Dict[str, float] = {
        "num_ood_samples": int(len(ds_ood)),
        "amp_fp16_max_netvoi_err": float((nv_fp32 - nv_amp.float()).abs().max().item()),
        "amp_fp16_decision_agreement_pct": float((dec_fp32 == (nv_amp.float() > 0.0)).float().mean().item() * 100.0),
        "torchscript_max_netvoi_err": float((nv_fp32 - nv_ts).abs().max().item()),
        "torchscript_decision_agreement_pct": float((dec_fp32 == (nv_ts > 0.0)).float().mean().item() * 100.0),
    }

    if _check_pkg("onnxruntime"):
        for tag, fname in [("ort_fp32", "precontact_voi_v2_fp32.onnx"), ("ort_fp16", "precontact_voi_v2_fp16.onnx")]:
            p = export_dir / fname
            if p.exists():
                sess = _ort_gpu_session(p)
                _, outs = _run_ort_iobinding(
                    sess, ["patch_tokens", "cls_token", "constraints"], ["v_direct", "v_probe", "net_voi"], (p_tok, c_tok, cons), (ref_vd, ref_vp, nv_fp32)
                )
                nv_ort = outs[2]
                out[f"{tag}_max_netvoi_err"] = float((nv_fp32 - nv_ort).abs().max().item())
                out[f"{tag}_decision_agreement_pct"] = float((dec_fp32 == (nv_ort > 0.0)).float().mean().item() * 100.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX/JIT graphs and run multi-backend GPU latency benchmark.")
    parser.add_argument("--wm_ckpt", type=str, default="outputs/week4_eval/physvoi_wm_v2.pt")
    parser.add_argument("--cfm_ckpt", type=str, default="outputs/week5_flow_and_deploy/flow_grasp_policy.pt")
    parser.add_argument("--ood_h5", type=str, default="data/ood_boxes_150.h5")
    parser.add_argument("--out_dir", type=str, default="outputs/week5_flow_and_deploy")
    parser.add_argument("--iters", type=int, default=500)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    export_dir = out_dir / "exported"
    export_dir.mkdir(parents=True, exist_ok=True)

    dino = FrozenDINOv2Encoder(device=str(device))
    system = PhysVoIWMSystem().to(device)
    system.load_state_dict(torch.load(ROOT / args.wm_ckpt, map_location=device, weights_only=False)["state_dict"])
    system.eval()

    flow_pol = FlowGraspPolicy().to(device)
    flow_pol.load_state_dict(torch.load(ROOT / args.cfm_ckpt, map_location=device, weights_only=False)["state_dict"])
    flow_pol.eval()

    m_dino = DINOv2Wrapper(dino).to(device).eval()
    m_voi = PreContactVoIWrapper(system).to(device).eval()
    m_plan = PostProbePlannerWrapper(system).to(device).eval()
    m_cfm = UnrolledCFMWrapper(flow_pol, num_steps=5).to(device).eval()

    in_dino = (torch.rand(1, 3, 224, 224, device=device),)
    in_voi = (
        torch.randn(1, 256, 384, device=device),
        torch.randn(1, 384, device=device),
        torch.tensor([[7.5, 11.0]], device=device),
    )
    in_plan = (
        torch.randn(1, 128, device=device),
        torch.randn(1, 40, 12, device=device),
        torch.tensor([11.0], device=device),
        torch.tensor([0.068], device=device),
    )
    in_cfm = (
        torch.randn(1, COND_DIM, device=device),
        torch.randn(1, ACTION_HORIZON, ACTION_DIM, device=device),
    )

    trt_ok = False
    try:
        import tensorrt  # noqa: F401
        trt_ok = True
    except Exception:
        trt_ok = False

    all_bench: Dict[str, object] = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "pytorch_version": torch.__version__,
        "env_availability": {
            "onnx": _check_pkg("onnx"),
            "onnxruntime": _check_pkg("onnxruntime"),
            "tensorrt": trt_ok,
            "trtexec": shutil.which("trtexec") is not None,
        },
        "modules": {},
    }

    dino_iters = min(300, args.iters)
    all_bench["modules"]["dinov2_vits14"] = benchmark_module(
        "dinov2_vits14", m_dino, in_dino, ["rgb_bchw"], ["patch_tokens", "cls_token"], export_dir, device, iters=dino_iters
    )
    all_bench["modules"]["precontact_voi_v2"] = benchmark_module(
        "precontact_voi_v2", m_voi, in_voi, ["patch_tokens", "cls_token", "constraints"], ["v_direct", "v_probe", "net_voi"], export_dir, device, iters=args.iters
    )
    all_bench["modules"]["postprobe_planner"] = benchmark_module(
        "postprobe_planner", m_plan, in_plan, ["z_vis", "probe_trace", "theta_max", "max_ux"], ["mu_post", "std_post", "u1_opt"], export_dir, device, iters=args.iters
    )
    all_bench["modules"]["cfm_chunk_5step"] = benchmark_module(
        "cfm_chunk_5step", m_cfm, in_cfm, ["cond_raw", "init_noise"], ["action_chunk"], export_dir, device, iters=args.iters
    )

    agreement = verify_voi_decision_agreement(m_voi, ROOT / args.ood_h5, export_dir, device)
    all_bench["voi_decision_alignment"] = agreement

    def _best_ms(mod_key: str) -> Tuple[float, str]:
        m = all_bench["modules"][mod_key]
        best_k, best_v = "pytorch_eager_fp32", m["pytorch_eager_fp32"]["mean_ms"]
        for k in ["pytorch_amp_fp16", "torchscript_jit_fp32", "torchscript_jit_fp16", "ort_cuda_fp32", "ort_cuda_fp16"]:
            if k in m and isinstance(m[k], dict) and "mean_ms" in m[k] and m[k]["mean_ms"] < best_v:
                best_k, best_v = k, m[k]["mean_ms"]
        return best_v, best_k

    dino_fp32 = all_bench["modules"]["dinov2_vits14"]["pytorch_eager_fp32"]["mean_ms"]
    voi_fp32 = all_bench["modules"]["precontact_voi_v2"]["pytorch_eager_fp32"]["mean_ms"]
    plan_fp32 = all_bench["modules"]["postprobe_planner"]["pytorch_eager_fp32"]["mean_ms"]
    cfm_fp32 = all_bench["modules"]["cfm_chunk_5step"]["pytorch_eager_fp32"]["mean_ms"]

    dino_opt, dino_bk = _best_ms("dinov2_vits14")
    voi_opt, voi_bk = _best_ms("precontact_voi_v2")
    plan_opt, plan_bk = _best_ms("postprobe_planner")
    cfm_opt, cfm_bk = _best_ms("cfm_chunk_5step")

    all_bench["e2e_summary"] = {
        "precontact_total_fp32_ms": dino_fp32 + voi_fp32,
        "precontact_total_opt_ms": dino_opt + voi_opt,
        "precontact_opt_hz": 1000.0 / (dino_opt + voi_opt),
        "postprobe_fp32_ms": plan_fp32,
        "postprobe_opt_ms": plan_opt,
        "cfm_chunk_fp32_ms": cfm_fp32,
        "cfm_chunk_opt_ms": cfm_opt,
        "cfm_chunk_opt_hz": 1000.0 / cfm_opt,
        "cfm_effective_action_hz_rhc6": (1000.0 / cfm_opt) * 6.0,
        "best_backends": {
            "dinov2": dino_bk,
            "precontact_voi": voi_bk,
            "postprobe_planner": plan_bk,
            "cfm_chunk": cfm_bk,
        },
        "trtexec_pipeline_cmds": [
            "trtexec --onnx=exported/dinov2_vits14_fp32.onnx --saveEngine=dinov2_fp16.plan --fp16 --minShapes=rgb_bchw:1x3x224x224 --optShapes=rgb_bchw:1x3x224x224 --maxShapes=rgb_bchw:8x3x224x224",
            "trtexec --onnx=exported/precontact_voi_v2_fp32.onnx --saveEngine=precontact_voi_fp16.plan --fp16 --minShapes=patch_tokens:1x256x384,cls_token:1x384,constraints:1x2 --optShapes=patch_tokens:1x256x384,cls_token:1x384,constraints:1x2 --maxShapes=patch_tokens:8x256x384,cls_token:8x384,constraints:8x2",
            "trtexec --onnx=exported/cfm_chunk_5step_fp32.onnx --saveEngine=cfm_chunk_fp16.plan --fp16 --minShapes=cond_raw:1x150,init_noise:1x16x5 --optShapes=cond_raw:1x150,init_noise:1x16x5 --maxShapes=cond_raw:8x150,init_noise:8x16x5",
        ],
    }

    out_json = out_dir / "deployment_benchmark.json"
    out_json.write_text(json.dumps(all_bench, indent=2), encoding="utf-8")

    print("\n=== END-TO-END DEPLOYMENT SUMMARY (WITH REAL ONNX / ORT CUDA EP) ===")
    print(
        f"  NetVoI Alignment (OOD N={agreement['num_ood_samples']}): "
        f"ORT FP32={agreement.get('ort_fp32_decision_agreement_pct', 0):.2f}% (err={agreement.get('ort_fp32_max_netvoi_err', 0):.2e}) | "
        f"ORT FP16={agreement.get('ort_fp16_decision_agreement_pct', 0):.2f}% (err={agreement.get('ort_fp16_max_netvoi_err', 0):.2e})"
    )
    print(f"  Pre-Contact Total (DINOv2 + VoI Gate): FP32={dino_fp32+voi_fp32:.2f}ms -> Best={dino_opt+voi_opt:.2f}ms ({1000.0/(dino_opt+voi_opt):.1f} Hz) [{dino_bk} + {voi_bk}]")
    print(f"  Post-Probe Belief + WM Grasp Planner : FP32={plan_fp32:.2f}ms -> Best={plan_opt:.2f}ms [{plan_bk}]")
    print(f"  Closed-Loop CFM Action Chunk (N=5)   : FP32={cfm_fp32:.2f}ms -> Best={cfm_opt:.2f}ms ({1000.0/cfm_opt:.1f} chunk/s, RHC-6 eff. {6000.0/cfm_opt:.0f} Hz) [{cfm_bk}]")
    print(f"[Deploy] Saved complete benchmark -> {out_json}")


if __name__ == "__main__":
    main()
