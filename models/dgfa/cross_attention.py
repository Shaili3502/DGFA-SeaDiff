"""Prior-guided cross attention for DGFA-SeaDiff.

Why this module exists:
    FiLM gives *global-per-location scaling* from degradation cues. Cross
    attention additionally lets each restoration location *retrieve* the most
    relevant degradation context (e.g. far-field haze statistics informing a
    hazy patch). Query = restoration feature F; Key/Value = degradation D.

Used only at deeper (low-resolution) U-Net stages to bound memory.
Supports arbitrary batch / spatial sizes, configurable heads/channels.
"""

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class PriorGuidedCrossAttention(nn.Module):
    """Q from restoration F, K/V from degradation D, with residual + norms.

    Args:
        feat_channels: channels of F (and output).
        degr_channels: channels of D (projected internally to feat_channels).
        num_heads: attention heads; feat_channels must be divisible by it
            (adjusted internally to the nearest valid value if not).
        dropout: attention dropout.
    """

    def __init__(
        self,
        feat_channels: int,
        degr_channels: int,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if feat_channels % num_heads != 0:
            # fall back to a valid head count instead of crashing on odd widths
            for h in (4, 2, 1):
                if feat_channels % h == 0 and h <= num_heads:
                    num_heads = h
                    break
        self.num_heads = num_heads
        self.feat_channels = feat_channels
        self.norm_f = nn.LayerNorm(feat_channels)
        self.norm_d = nn.LayerNorm(feat_channels)
        self.proj_d = nn.Conv2d(degr_channels, feat_channels, 1)
        self.q = nn.Linear(feat_channels, feat_channels)
        self.k = nn.Linear(feat_channels, feat_channels)
        self.v = nn.Linear(feat_channels, feat_channels)
        self.out = nn.Linear(feat_channels, feat_channels)
        self.drop = nn.Dropout(dropout)
        # Residual scale initialized to 0.1 (near identity, active gradient flow)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, feat: torch.Tensor, degr: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        if degr.shape[2] != h or degr.shape[3] != w:
            degr = F.interpolate(degr, size=(h, w), mode="bilinear", align_corners=False)
        d = self.proj_d(degr)  # (B,C,H,W)

        f_flat = feat.flatten(2).transpose(1, 2)  # (B,HW,C)
        d_flat = d.flatten(2).transpose(1, 2)
        f_flat = self.norm_f(f_flat)
        d_flat = self.norm_d(d_flat)

        q = self.q(f_flat)
        k = self.k(d_flat)
        v = self.v(d_flat)

        # multi-head reshape
        hd = c // self.num_heads
        q = q.view(b, -1, self.num_heads, hd).transpose(1, 2)  # (B,nh,N,hd)
        k = k.view(b, -1, self.num_heads, hd).transpose(1, 2)
        v = v.view(b, -1, self.num_heads, hd).transpose(1, 2)

        if hasattr(F, "scaled_dot_product_attention"):
            attn = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.drop.p if self.training else 0.0
            )
        else:  # manual fallback for older torch
            s = (q @ k.transpose(-2, -1)) / (hd**0.5)
            s = s.softmax(dim=-1)
            s = self.drop(s)
            attn = s @ v
        attn = attn.transpose(1, 2).reshape(b, -1, c)
        out = self.out(attn)
        out = out.transpose(1, 2).view(b, c, h, w)
        return feat + self.gamma * out
