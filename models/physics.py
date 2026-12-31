"""Shared underwater-physics helpers (PPEM math) for SeaDiff / DGFA-SeaDiff.

Why this file exists:
    The same J/T/A computation was previously copy-pasted in three places
    (DocDiff.forward, Trainer.test, Trainer.evaluation) with subtle
    inconsistencies: global-batch depth normalization vs none, division by a
    clamped-to-zero transmission, and CPU PIL ambient-light estimation inside
    the training loop. Centralizing it removes the mismatch.

Paper reference: Eq. (1)-(2): I = J*T + A*(1-T),  T = exp(-beta * D).
"""

from typing import Tuple

import torch


def normalize_depth_per_sample(depth: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Min-max normalize each sample independently (not over the batch).

    Accepts (B,1,H,W) or legacy (B,3,H,W); returns (B,1,H,W) in [0,1].
    Executed strictly in FP32 to prevent numerical rounding anomalies.
    """
    depth = depth.float()
    if depth.shape[1] > 1:
        depth = depth.mean(dim=1, keepdim=True)
    b = depth.shape[0]
    flat = depth.reshape(b, -1)
    mn = flat.min(dim=1)[0].reshape(b, 1, 1, 1)
    mx = flat.max(dim=1)[0].reshape(b, 1, 1, 1)
    return (depth - mn) / (mx - mn + eps)


def transmission_from_beta_depth(
    beta: torch.Tensor, depth_01: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """T_direct = exp(-beta*D), T_scatter / complementary term = 1 - exp(-beta*D), clamped to [0,1].

    beta: (B,3,1,1) or (B,3,H,W); depth_01: (B,1,H,W) in [0,1].
    Broadcasts to (B,3,H,W). Executed strictly in FP32 to prevent exp under/overflow.
    """
    beta = beta.float()
    depth_01 = depth_01.float()
    if beta.dim() == 4 and (beta.shape[2] > 1 or beta.shape[3] > 1):
        pass  # already spatial
    t = torch.exp(-beta * depth_01)
    t_direct = torch.clamp(t, 0.0, 1.0)
    t_scatter = torch.clamp(1.0 - t, 0.0, 1.0)
    return t_direct, t_scatter


def recover_scene_radiance(
    underwater: torch.Tensor,
    t_direct: torch.Tensor,
    t_scatter: torch.Tensor,
    atm_light: torch.Tensor,
    eps: float = 1e-3,
    clip_output: bool = True,
) -> torch.Tensor:
    """J = (I - (1-T)*A) / max(T_d, eps).

    The eps floor prevents division by zero in dense attenuation regions.
    If clip_output is True (default), clamps J to [0, 1] as required by the denoiser.
    If clip_output is False, returns raw physical J without clipping.
    Executed strictly in FP32 to prevent division by small numbers in reduced precision.
    """
    underwater = underwater.float()
    t_direct = t_direct.float()
    t_scatter = t_scatter.float()
    atm_light = atm_light.float()
    denom = torch.clamp(t_direct, min=eps)
    j_raw = (underwater - t_scatter * atm_light) / denom
    if clip_output:
        return torch.clamp(j_raw, 0.0, 1.0)
    return j_raw


def estimate_atm_light_fast(
    underwater: torch.Tensor, kernel: int = 31
) -> torch.Tensor:
    """Tensor-only global-background-light estimate (no PIL/CPU round-trip).

    Approximates the paper's "Gaussian blur with high std" via large-kernel
    average pooling. Output shape matches input (B,3,H,W).
    Replaces per-image PIL GaussianBlur in hot loops; original get_A kept
    for exact reproduction (see utils/utils.py).
    """
    pad = kernel // 2
    # avg_pool2d needs even handling; use replicate padding + avg pool
    x = torch.nn.functional.pad(underwater, (pad, pad, pad, pad), mode="replicate")
    return torch.nn.functional.avg_pool2d(x, kernel, stride=1)
