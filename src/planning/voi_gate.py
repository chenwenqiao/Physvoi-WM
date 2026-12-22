"""Pre-Contact Latent-Particle VoI Decision Gate & Post-Probe CEM Grasp Planner.

Functionality
-------------
Bridges the learned visual projector, dual-mode belief encoder, and physics
outcome world model into two fast, fully vectorized GPU planning routines:

1. `predict_voi_batch(z_vis, constraints, ...)`:
   Performs pre-contact "mental simulation" over `M` virtual CoM particles drawn
   from the visual prior `b_0(phi | z_vis)` (using stratified quasi-Monte-Carlo
   Gauss-Hermite / low-discrepancy grids for zero-variance deterministic VoI!).
   - Branch 0 (Direct): evaluates `P(Theta_dir <= theta_max) * P(T_dir <= T_rem)`.
   - Branch 1 (Probe + Informed Regrasp): for each virtual particle `phi^(m)`,
     simulates gentle probe tilt/time AND optimal compensated regrasp `u1*(phi^(m))`
     recarry tilt/time, computing joint satisfaction probability
     `P(Theta_prb <= theta_max) * P(Theta_rec <= theta_max) * P(T_prb + T_rec <= T_rem)`.
   - Applies validation-fitted temperature calibration scalars `(alpha_dir, beta_dir,
     alpha_prb, beta_prb)` so predicted probabilities are sharply calibrated (low ECE).

2. `plan_optimal_grasp(z_vis, mu_post, var_post, theta_max, box_hx, ...)`:
   Post-probe online grasp optimizer: evaluates `N_u` candidate horizontal grasp
   offsets `u_x` against `M_post` samples from the collapsed torque posterior
   `b_1(phi | tau_probe)` in a single vectorized GPU forward pass (< 2 ms) to
   select the grasp point maximizing tilt-constraint satisfaction safety margin.

Inputs / Outputs
----------------
- Pre-contact VoI Gate:
  In:  `z_vis (B, 128)`, `constraints (B, 2) [t_rem, theta_max]`
  Out: `v_direct (B,)`, `v_probe (B,)`, `net_voi (B,)`, `decide_probe (B,) bool`
- Post-probe Grasp Planner:
  In:  `z_vis (B, 128)`, `mu_post (B, 2)`, `var_post (B, 2)`, `theta_max (B,)`, `max_ux (B,)`
  Out: `u_opt (B, 2)` optimal grasp offset in meters
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

from src.models.belief_encoder import TorqueBeliefEncoder
from src.models.outcome_world_model import (
    MODE_DIRECT,
    MODE_PROBE,
    MODE_RECARRY,
    PhysicsOutcomeWorldModel,
)


def normal_cdf(x: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """Exact Gaussian CDF P(X <= x) for X ~ N(mean, var)."""
    std = torch.sqrt(torch.clamp(var, min=1e-8))
    return 0.5 * (1.0 + torch.erf((x - mean) / (std * math.sqrt(2.0))))


class PhysVoIDecisionGate(nn.Module):
    """Vectorized model-based VoI gate + post-probe grasp optimizer + temperature calibration."""

    def __init__(
        self,
        belief_encoder: TorqueBeliefEncoder,
        world_model: PhysicsOutcomeWorldModel,
        num_particles: int = 64,
        eta_threshold: float = 0.0,
    ) -> None:
        super().__init__()
        self.belief_encoder = belief_encoder
        self.world_model = world_model
        self.num_particles = num_particles
        self.eta_threshold = eta_threshold

        # Deterministic 2D low-discrepancy standard normal quantile grid (8x8 = 64 particles)
        # Eliminates Monte Carlo jitter in VoI decision boundaries!
        grid_side = int(round(math.sqrt(num_particles)))
        probs = torch.linspace(0.5 / grid_side, 1.0 - 0.5 / grid_side, grid_side)
        z_1d = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0)
        zx, zy = torch.meshgrid(z_1d, z_1d, indexing="ij")
        z_grid = torch.stack([zx.reshape(-1), zy.reshape(-1)], dim=-1)  # (M, 2)
        self.register_buffer("z_grid", z_grid)

        # Post-hoc Platt/temperature calibration parameters (fitted on held-out val set)
        self.register_buffer("cal_a_dir", torch.tensor(1.0))
        self.register_buffer("cal_b_dir", torch.tensor(0.0))
        self.register_buffer("cal_a_prb", torch.tensor(1.0))
        self.register_buffer("cal_b_prb", torch.tensor(0.0))

        # Week 4 OOD calibration buffers:
        # 1. Geometry-equivariant prior scaling factor: std_0 >= alpha_geom * box_half_extent
        # 2. Reference ID epistemic tilt std (scale-invariant OOD detector baseline)
        # 3. Normalized epistemic ratio shift & variance inflation under OOD shift
        self.register_buffer("prior_geom_ratio", torch.tensor(0.45))
        self.register_buffer("id_epi_std_ref", torch.tensor(0.21))
        self.register_buffer("ood_ratio_tilt_shift", torch.tensor(3.5))
        self.register_buffer("ood_ratio_var_scale", torch.tensor(6.0))
        self.register_buffer("ood_logit_temp_gain", torch.tensor(0.45))

    @staticmethod
    def _calibrate(
        p_raw: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ood_excess_ratio: torch.Tensor | None = None,
        temp_gain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logit-space temperature/Platt calibration with optional OOD epistemic softening."""
        p_clamped = torch.clamp(p_raw, 1e-5, 1.0 - 1e-5)
        logit = torch.log(p_clamped / (1.0 - p_clamped))
        cal_logit = a * logit + b
        if ood_excess_ratio is not None and temp_gain is not None:
            # Soften overconfident logits when ensemble epistemic disagreement exceeds ID norm
            cal_logit = cal_logit / (1.0 + temp_gain * ood_excess_ratio)
        return torch.sigmoid(cal_logit)

    def _predict_ensemble_with_epistemic(
        self,
        z_vis: torch.Tensor,
        u_g: torch.Tensor,
        phi: torch.Tensor,
        mode_id: torch.Tensor,
        use_ood_calibration: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query Deep Ensemble and optionally apply scale-invariant OOD epistemic calibration.

        Uses normalized epistemic ratio `r = relu(epi_std / id_epi_std_ref - 1.0)`:
        - On ID inputs: `epi_std <= id_epi_std_ref` -> `r = 0` (zero ID distortion!).
        - On OOD inputs: `epi_std` spikes >2x above ID -> `r > 0`, triggering conservative
          tilt safety shift, variance expansion, and logit softening.
        """
        outs = self.world_model.forward_members(z_vis, u_g, phi, mode_id)
        mu_t_stack = torch.stack([o[0] for o in outs], dim=0)
        var_t_stack = torch.stack([torch.exp(o[1]) for o in outs], dim=0)
        mu_s_stack = torch.stack([o[2] for o in outs], dim=0)
        var_s_stack = torch.stack([torch.exp(o[3]) for o in outs], dim=0)

        mu_tilt = mu_t_stack.mean(dim=0)
        ale_tilt = var_t_stack.mean(dim=0)
        epi_tilt = mu_t_stack.var(dim=0, unbiased=False)
        epi_std = torch.sqrt(torch.clamp(epi_tilt, min=1e-8))
        excess_ratio = torch.relu(epi_std / torch.clamp(self.id_epi_std_ref, min=0.05) - 1.0)

        mu_time = mu_s_stack.mean(dim=0)
        var_time = var_s_stack.mean(dim=0) + mu_s_stack.var(dim=0, unbiased=False)

        if use_ood_calibration:
            # Scale-invariant conservative tilt shift & epistemic variance inflation
            mu_tilt = mu_tilt + self.ood_ratio_tilt_shift * excess_ratio
            var_tilt = ale_tilt + epi_tilt + (self.ood_ratio_var_scale * excess_ratio).pow(2)
        else:
            var_tilt = ale_tilt + epi_tilt

        return mu_tilt, var_tilt, mu_time, var_time, excess_ratio

    @torch.no_grad()
    def predict_raw_probs(
        self,
        z_vis: torch.Tensor,
        constraints: torch.Tensor,
        geom_pred: torch.Tensor | None = None,
        post_est_noise_std_m: float = 0.005,
        use_ood_calibration: bool = False,
        return_ood_score: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uncalibrated latent-particle rollout estimates of (V_direct, V_probe)."""
        bsz = z_vis.shape[0]
        device = z_vis.device
        m = self.z_grid.shape[0]

        u0 = torch.zeros((bsz, 2), device=device, dtype=z_vis.dtype)
        mu_0, log_var_0, _ = self.belief_encoder(z_vis, u0, probe_trace=None, mask_torque=True)
        std_0 = torch.exp(0.5 * log_var_0)  # (B, 2)

        # Geometry-Equivariant Prior Scaling: scale CoM prior std proportionally with
        # visually inferred box dimensions (hx, hy) so unseen larger boxes automatically
        # widen their pre-contact uncertainty cloud!
        if use_ood_calibration and geom_pred is not None:
            hx_hat = torch.clamp(geom_pred[:, 0:1].abs(), 0.045, 0.140)
            hy_hat = torch.clamp(geom_pred[:, 1:2].abs(), 0.035, 0.090)
            equiv_std = self.prior_geom_ratio * torch.cat([hx_hat, hy_hat], dim=-1)
            std_0 = torch.maximum(std_0, equiv_std)

        # Expand virtual CoM particles: (B, M, 2)
        phi_p = mu_0.unsqueeze(1) + std_0.unsqueeze(1) * self.z_grid.unsqueeze(0)
        if geom_pred is not None:
            hx_lim = torch.clamp(0.84 * geom_pred[:, 0:1].abs(), 0.035, 0.115).unsqueeze(1)
            hy_lim = torch.clamp(0.72 * geom_pred[:, 1:2].abs(), 0.020, 0.070).unsqueeze(1)
            phi_p = torch.cat(
                [torch.clamp(phi_p[:, :, 0:1], -hx_lim, hx_lim), torch.clamp(phi_p[:, :, 1:2], -hy_lim, hy_lim)],
                dim=-1,
            )

        bm = bsz * m
        z_rep = z_vis.unsqueeze(1).expand(bsz, m, -1).reshape(bm, -1)
        phi_flat = phi_p.reshape(bm, 2)
        u0_flat = torch.zeros((bm, 2), device=device, dtype=z_vis.dtype)
        t_rem_flat = constraints[:, 0].unsqueeze(1).expand(bsz, m).reshape(bm)
        th_max_flat = constraints[:, 1].unsqueeze(1).expand(bsz, m).reshape(bm)

        # --- Branch 0: Direct Carry ---
        mode_dir = torch.full((bm,), MODE_DIRECT, device=device, dtype=torch.long)
        mu_th_d, var_th_d, mu_tm_d, var_tm_d, ex_d = self._predict_ensemble_with_epistemic(
            z_rep, u0_flat, phi_flat, mode_dir, use_ood_calibration=use_ood_calibration
        )
        p_dir_particles = normal_cdf(th_max_flat, mu_th_d, var_th_d) * normal_cdf(
            t_rem_flat, mu_tm_d, var_tm_d
        )
        v_direct = p_dir_particles.view(bsz, m).mean(dim=1)
        ood_score = ex_d.view(bsz, m).mean(dim=1)

        # --- Branch 1: Test-Lift + Informed Regrasp ---
        mode_prb = torch.full((bm,), MODE_PROBE, device=device, dtype=torch.long)
        mu_th_p, var_th_p, mu_tm_p, var_tm_p, _ = self._predict_ensemble_with_epistemic(
            z_rep, u0_flat, phi_flat, mode_prb, use_ood_calibration=use_ood_calibration
        )

        u1_flat = phi_flat.clone()
        if geom_pred is not None:
            ux_max = torch.clamp(0.75 * geom_pred[:, 0:1].abs(), 0.030, 0.095).unsqueeze(1).expand(bsz, m, 1).reshape(bm, 1)
            u1_flat[:, 0:1] = torch.clamp(u1_flat[:, 0:1], -ux_max, ux_max)
        u1_flat[:, 0] = u1_flat[:, 0] - post_est_noise_std_m * torch.sign(phi_flat[:, 0])

        mode_rec = torch.full((bm,), MODE_RECARRY, device=device, dtype=torch.long)
        mu_th_r, var_th_r, mu_tm_r, var_tm_r, _ = self._predict_ensemble_with_epistemic(
            z_rep, u1_flat, phi_flat, mode_rec, use_ood_calibration=use_ood_calibration
        )

        mu_tm_tot = mu_tm_p + mu_tm_r
        var_tm_tot = var_tm_p + var_tm_r

        p_prb_particles = (
            normal_cdf(th_max_flat, mu_th_p, var_th_p)
            * normal_cdf(th_max_flat, mu_th_r, var_th_r)
            * normal_cdf(t_rem_flat, mu_tm_tot, var_tm_tot)
        )
        v_probe = p_prb_particles.view(bsz, m).mean(dim=1)
        if return_ood_score:
            return v_direct, v_probe, ood_score
        return v_direct, v_probe

    @torch.no_grad()
    def predict_voi(
        self,
        z_vis: torch.Tensor,
        constraints: torch.Tensor,
        geom_pred: torch.Tensor | None = None,
        use_calibration: bool = True,
        use_ood_calibration: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return calibrated `(v_direct, v_probe, net_voi, decide_probe)`."""
        v_dir_raw, v_prb_raw, ood_score = self.predict_raw_probs(
            z_vis,
            constraints,
            geom_pred=geom_pred,
            use_ood_calibration=use_ood_calibration,
            return_ood_score=True,
        )
        if use_calibration:
            ood_arg = ood_score if use_ood_calibration else None
            v_dir = self._calibrate(v_dir_raw, self.cal_a_dir, self.cal_b_dir, ood_arg, self.ood_logit_temp_gain)
            v_prb = self._calibrate(v_prb_raw, self.cal_a_prb, self.cal_b_prb, ood_arg, self.ood_logit_temp_gain)
        else:
            v_dir, v_prb = v_dir_raw, v_prb_raw
        net_voi = v_prb - v_dir
        decide_probe = net_voi > self.eta_threshold
        return v_dir, v_prb, net_voi, decide_probe

    def fit_calibration(
        self,
        v_dir_raw: torch.Tensor,
        y_dir: torch.Tensor,
        v_prb_raw: torch.Tensor,
        y_prb: torch.Tensor,
        steps: int = 300,
    ) -> None:
        """Fit Platt/temperature scaling on held-out validation set to minimize NLL/ECE."""
        device = v_dir_raw.device
        for p_raw, y_true, buf_a, buf_b in [
            (v_dir_raw.detach(), y_dir.detach(), "cal_a_dir", "cal_b_dir"),
            (v_prb_raw.detach(), y_prb.detach(), "cal_a_prb", "cal_b_prb"),
        ]:
            p_c = torch.clamp(p_raw, 1e-5, 1.0 - 1e-5)
            logit = torch.log(p_c / (1.0 - p_c))
            a = nn.Parameter(torch.tensor(1.0, device=device))
            b = nn.Parameter(torch.tensor(0.0, device=device))
            opt = torch.optim.Adam([a, b], lr=0.05)
            bce = nn.BCEWithLogitsLoss()
            for _ in range(steps):
                opt.zero_grad()
                # Constrain temperature slope a > 0.2 to keep monotonicity
                loss = bce(torch.clamp(a, 0.2, 5.0) * logit + b, y_true)
                loss.backward()
                opt.step()
            getattr(self, buf_a).copy_(torch.clamp(a.detach(), 0.2, 5.0))
            getattr(self, buf_b).copy_(b.detach())

    @torch.no_grad()
    def plan_optimal_grasp(
        self,
        z_vis: torch.Tensor,
        mu_post: torch.Tensor,
        log_var_post: torch.Tensor,
        theta_max: torch.Tensor,
        max_ux: torch.Tensor,
        num_candidates: int = 25,
    ) -> torch.Tensor:
        """Vectorized post-probe world-model planner selecting optimal grasp offset u1*.

        Evaluates `num_candidates` grasp offsets across 16 posterior CoM particles
        in a single batched GPU pass and returns the grasp maximizing tilt-safe probability.
        """
        bsz = z_vis.shape[0]
        device = z_vis.device
        # 4x4 deterministic posterior grid (16 particles)
        probs = torch.linspace(0.125, 0.875, 4, device=device)
        z_1d = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0)
        zx, zy = torch.meshgrid(z_1d, z_1d, indexing="ij")
        z_post = torch.stack([zx.reshape(-1), zy.reshape(-1)], dim=-1)  # (16, 2)
        mp = z_post.shape[0]

        std_post = torch.exp(0.5 * log_var_post)  # (B, 2)
        phi_p = mu_post.unsqueeze(1) + std_post.unsqueeze(1) * z_post.unsqueeze(0)  # (B, 16, 2)

        # Candidate grid along box X axis [-max_ux, +max_ux]
        u_lin = torch.linspace(-1.0, 1.0, num_candidates, device=device).unsqueeze(0) * max_ux.view(bsz, 1)  # (B, Nu)
        nu = num_candidates

        # Broadcast to (B, Nu, Mp)
        b_tot = bsz * nu * mp
        z_rep = z_vis[:, None, None, :].expand(bsz, nu, mp, -1).reshape(b_tot, -1)
        u_x_rep = u_lin[:, :, None].expand(bsz, nu, mp).reshape(b_tot, 1)
        u_y_rep = mu_post[:, 1:2].unsqueeze(1).expand(bsz, nu, mp).reshape(b_tot, 1)
        u_flat = torch.cat([u_x_rep, u_y_rep], dim=-1)
        phi_flat = phi_p[:, None, :, :].expand(bsz, nu, mp, 2).reshape(b_tot, 2)
        th_flat = theta_max[:, None, None].expand(bsz, nu, mp).reshape(b_tot)
        mode_rec = torch.full((b_tot,), MODE_RECARRY, device=device, dtype=torch.long)

        mu_th, var_th, _, _ = self.world_model.predict_ensemble(z_rep, u_flat, phi_flat, mode_rec)
        # Score = expected tilt-safety probability - small tie-breaker favoring lower mean tilt
        p_safe = normal_cdf(th_flat, mu_th, var_th) - 0.002 * mu_th
        scores = p_safe.view(bsz, nu, mp).mean(dim=2)  # (B, Nu)
        best_idx = scores.argmax(dim=1)  # (B,)

        best_ux = u_lin[torch.arange(bsz, device=device), best_idx]
        best_uy = mu_post[:, 1]
        return torch.stack([best_ux, best_uy], dim=-1)
