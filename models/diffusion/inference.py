"""Blind, leak-free inference utilities for SeaDiff and DGFA-SeaDiff.

Supports:
  - blind_t0: deterministic single-step direct denoiser pass with x_t = I, t = 0
              (strictly zero ground-truth access and zero random noise).
  - ddim:     DPM-Solver++ order=1 (mathematically equivalent to DDIM) starting
              from pure Gaussian noise x_T ~ N(0, I) over `ddim_steps` steps
              with model_type="x_start" (matching PRE_ORI=True training).
"""

from typing import Dict, Optional

import torch

from models.diffusion.dpm_solver import DPM_Solver, NoiseScheduleVP, model_wrapper
from models.physics import (
    estimate_atm_light_fast,
    normalize_depth_per_sample,
    recover_scene_radiance,
    transmission_from_beta_depth,
)


def compute_model_priors(
    network,
    img_b: torch.Tensor,
    hist_b: torch.Tensor,
    depth_b: torch.Tensor,
    use_fast_A: bool = True,
) -> Dict:
    """Compute physical/degradation priors once per image without GT access."""
    if hasattr(network, "compute_priors"):
        return network.compute_priors(img_b, hist_b, depth_b, use_fast_A=use_fast_A)
    pred_beta = network.beta_predictor(img_b)
    depth01 = normalize_depth_per_sample(depth_b)
    t_direct, t_scatter = transmission_from_beta_depth(pred_beta, depth01)
    if use_fast_A:
        atm = estimate_atm_light_fast(img_b)
    else:
        from utils.utils import get_A

        atm = torch.stack([get_A(c) for c in img_b]).to(img_b.device)
    j = recover_scene_radiance(img_b, t_direct, t_scatter, atm)
    return {
        "beta": pred_beta,
        "depth01": depth01,
        "t_direct": t_direct,
        "t_scatter": t_scatter,
        "atm": atm,
        "J": j,
        "degr_list": None,
    }


def _call_denoiser(network, x_cat: torch.Tensor, t_in: torch.Tensor, priors: Dict) -> torch.Tensor:
    degr_list = priors.get("degr_list")
    depth01 = priors.get("depth01")
    if degr_list is not None:
        return network.denoiser(x_cat, t_in, degr_list, depth01)
    if hasattr(network.denoiser, "dgfa"):
        return network.denoiser(x_cat, t_in, None, depth01)
    return network.denoiser(x_cat, t_in)


@torch.no_grad()
def run_blind_inference(
    network,
    schedule,
    img_b: torch.Tensor,
    hist_b: torch.Tensor,
    depth_b: torch.Tensor,
    mode: str = "blind_t0",
    ddim_steps: int = 25,
    seed: Optional[int] = 42,
    use_fast_A: bool = True,
    pre_ori: bool = True,
) -> torch.Tensor:
    """Run strictly blind inference (never accepts ground truth).

    Returns:
        Enhanced tensor clamped to [0, 1] with shape (B, 3, H, W).
    """
    dev = img_b.device
    mode_l = str(mode).lower()
    priors = compute_model_priors(network, img_b, hist_b, depth_b, use_fast_A=use_fast_A)
    cond_full = torch.cat((img_b.detach(), priors["J"], hist_b), dim=1)

    if mode_l in ("blind_t0", "t0", "single_step", "direct"):
        t_zero = torch.zeros(img_b.shape[0], dtype=torch.long, device=dev)
        x_cat = torch.cat((img_b.detach(), cond_full), dim=1)
        out = _call_denoiser(network, x_cat, t_zero, priors)
        return torch.clamp(out, 0.0, 1.0)

    if mode_l in ("ddim", "dpmsolver", "dpmsolver++"):
        steps = max(1, int(ddim_steps))
        model_type = "x_start" if pre_ori else "noise"
        gen = None
        if seed is not None:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed))
        x_T = torch.randn(img_b.shape, generator=gen, device=dev, dtype=img_b.dtype)

        def _denoiser_fn(x, t_input, **kwargs):
            x_cat = torch.cat((x, cond_full.expand(x.shape[0], -1, x.shape[2], x.shape[3])), dim=1)
            return _call_denoiser(network, x_cat, t_input, priors)

        betas = schedule.get_betas().to(dev)
        noise_schedule = NoiseScheduleVP(schedule="discrete", betas=betas)
        model_fn = model_wrapper(_denoiser_fn, noise_schedule, model_type=model_type, model_kwargs={})
        solver = DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver++")
        out = solver.sample(
            x_T,
            steps=steps,
            order=1,
            skip_type="time_uniform",
            method="singlestep",
        )
        return torch.clamp(out, 0.0, 1.0)

    raise ValueError(f"Unsupported inference mode: {mode!r}. Use 'blind_t0' or 'ddim'.")
