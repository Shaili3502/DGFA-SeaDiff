"""Degradation-guided feature modulation for DGFA-SeaDiff.

Why these modules exist:
    Concatenated conditioning lets the U-Net *see* degradation cues but gives
    it no explicit mechanism to let those cues *control* restoration strength.
    FiLM-style modulation (gamma/beta from D_i), gated skips, and joint depth/
    degradation spatial attention give the network that control, per scale and
    per location.

All modules are dimension-safe: degradation and depth features are bilinearly
resized to the restoration feature's HxW when shapes differ, and work for any batch.
"""

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def _resize_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if x.shape[2:] != ref.shape[2:]:
        x = F.interpolate(
            x, size=ref.shape[2:], mode="bilinear", align_corners=False
        )
    return x


class DegradationFiLM(nn.Module):
    """FiLM-style modulation: F' = gamma(D) * Norm(F) + beta(D) (+ optional residual).

    Near-identity initialization ensures stable early training without disrupting
    baseline activation statistics.

    Args:
        feat_channels: channels of restoration feature F.
        degr_channels: channels of degradation feature D.
        use_norm: apply GroupNorm to F before modulation (recommended).
        use_residual: add input F back with zero-initialized scale for exact
            identity at step 0.
    """

    def __init__(
        self,
        feat_channels: int,
        degr_channels: int,
        use_norm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.feat_channels = feat_channels
        self.degr_channels = degr_channels
        self.use_norm = use_norm
        self.use_residual = use_residual

        if use_norm:
            groups = min(32, feat_channels)
            while feat_channels % groups != 0 and groups > 1:
                groups //= 2
            self.norm = nn.GroupNorm(groups, feat_channels)
        else:
            self.norm = nn.Identity()

        hid = max(16, min(feat_channels, degr_channels * 2))
        self.shared = nn.Sequential(
            nn.Conv2d(degr_channels, hid, 3, 1, 1),
            nn.SiLU(inplace=False),
        )
        self.to_gamma = nn.Conv2d(hid, feat_channels, 1)
        self.to_beta = nn.Conv2d(hid, feat_channels, 1)

        # Near-identity init with active gradient propagation
        nn.init.normal_(self.to_gamma.weight, std=0.01)
        nn.init.zeros_(self.to_gamma.bias)
        nn.init.normal_(self.to_beta.weight, std=0.01)
        nn.init.zeros_(self.to_beta.bias)

        if use_residual:
            # Starts near identity (res_scale=0.1) with active gradient flow
            self.res_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.res_scale = None

    def forward(self, feat: torch.Tensor, degr: torch.Tensor) -> torch.Tensor:
        d = _resize_to(degr, feat)
        h = self.shared(d)
        gamma = self.to_gamma(h)
        beta = self.to_beta(h)
        # Explicit FiLM modulation: gamma * Norm(feat) + beta
        normed = self.norm(feat)
        mod = gamma * normed + beta
        if self.use_residual and self.res_scale is not None:
            return feat + self.res_scale * mod
        return feat + mod


# Backwards-compatible alias
DegradationModulationBlock = DegradationFiLM


class GatedSkipFusion(nn.Module):
    """Degradation-gated skip: S' = S * gate(S, D); decoder then cats [U, S'].

    The gate in (0..1) is learned from skip + degradation features:
        g_k = sigmoid(Conv_feature(F_encoder_k) + Conv_degradation(D_k))
        S'_k = S_k * g_k
        Output = cat([U_k, S'_k])
    Initialized with positive bias (~0.88 pass-through) to prevent early
    gradient starvation.
    """

    def __init__(self, skip_channels: int, degr_channels: int):
        super().__init__()
        mid = max(8, skip_channels // 2)
        self.conv_skip = nn.Conv2d(skip_channels, mid, 3, 1, 1)
        self.conv_degr = nn.Conv2d(degr_channels, mid, 3, 1, 1)
        self.gate_out = nn.Sequential(
            nn.SiLU(inplace=False),
            nn.Conv2d(mid, skip_channels, 1),
            nn.Sigmoid(),
        )
        # Initialize gate near open (bias=2.0 -> sigmoid ~ 0.88) with active gradient flow
        nn.init.normal_(self.conv_skip.weight, std=0.01)
        nn.init.zeros_(self.conv_skip.bias)
        nn.init.normal_(self.conv_degr.weight, std=0.01)
        nn.init.zeros_(self.conv_degr.bias)
        nn.init.normal_(self.gate_out[1].weight, std=0.01)
        nn.init.constant_(self.gate_out[1].bias, 2.0)

    def forward(
        self, skip: torch.Tensor, up: torch.Tensor, degr: torch.Tensor
    ) -> torch.Tensor:
        """Fuse and return concatenated [up, gated_skip] along channel dim."""
        d = _resize_to(degr, skip)
        g = self.gate_out(self.conv_skip(skip) + self.conv_degr(d))
        skip_g = skip * g
        u = _resize_to(up, skip_g)
        return torch.cat([u, skip_g], dim=1)


class JointDepthDegradationSpatialAttention(nn.Module):
    """Joint Depth + Degradation Spatial Attention.

    Explicitly combines restoration feature F, learned degradation representation D,
    and geometric depth representation z into a unified spatial attention map:
        A_k = sigmoid(Conv_F(F_k) + Conv_depth(depth_k) + Conv_degradation(D_k))
        F_k_spatial = F_k * (1 + A_k)

    Supports:
        - depth=None (graceful degradation to feature + degradation attention only)
        - 1-channel depth (standard)
        - 3-channel depth (reduced via mean)
        - arbitrary spatial resolutions and batch sizes
    """

    def __init__(self, feat_channels: int, degr_channels: Optional[int] = None):
        super().__init__()
        self.feat_channels = feat_channels
        degr_ch = degr_channels or feat_channels
        mid = max(8, feat_channels // 4)

        self.conv_feat = nn.Sequential(
            nn.Conv2d(feat_channels, mid, 3, 1, 1),
            nn.SiLU(inplace=False),
        )
        self.conv_depth = nn.Sequential(
            nn.Conv2d(1, mid, 3, 1, 1),
            nn.SiLU(inplace=False),
        )
        self.conv_degr = nn.Sequential(
            nn.Conv2d(degr_ch, mid, 3, 1, 1),
            nn.SiLU(inplace=False),
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(mid, 1, 1),
            nn.Sigmoid(),
        )
        # Initialize projections smoothly with active gradient flow
        nn.init.normal_(self.conv_feat[0].weight, std=0.01)
        nn.init.zeros_(self.conv_feat[0].bias)
        nn.init.normal_(self.conv_depth[0].weight, std=0.01)
        nn.init.zeros_(self.conv_depth[0].bias)
        nn.init.normal_(self.conv_degr[0].weight, std=0.01)
        nn.init.zeros_(self.conv_degr[0].bias)
        nn.init.normal_(self.conv_out[0].weight, std=0.01)
        nn.init.zeros_(self.conv_out[0].bias)

    def forward(
        self,
        feat: torch.Tensor,
        degr: torch.Tensor,
        depth: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply joint spatial attention modulation."""
        d = _resize_to(degr, feat)
        p_feat = self.conv_feat(feat)
        p_degr = self.conv_degr(d)
        joint = p_feat + p_degr

        if depth is not None:
            z = depth
            if z.shape[1] > 1:
                z = z.mean(dim=1, keepdim=True)
            z = _resize_to(z, feat)
            p_depth = self.conv_depth(z)
            joint = joint + p_depth

        a = self.conv_out(joint)
        return feat * (1.0 + a)


# Backwards-compatible alias
DepthAwareAttention = JointDepthDegradationSpatialAttention
