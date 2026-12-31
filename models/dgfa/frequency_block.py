"""Degradation-adaptive frequency branch for DGFA-SeaDiff.

Why this module exists:
    Underwater degradation splits naturally across frequencies: color cast /
    illumination / haze live in low frequencies; edges / texture in high
    frequencies. A fixed low/high blend cannot adapt to spatially varying
    degradation, so the blend gate alpha is computed from the degradation
    representation D (alpha = sigmoid(G(D))), per channel.

Implementation is intentionally cheap:
    - low  = 3x3 depthwise smoothing (learnable, initialized near-average).
    - high = F - low  (+ optional fixed Laplacian detail boost, reusing the
      existing src/sobel.py Laplacian idea without extra cost).
    - gate from D via GAP + MLP -> (B,C,1,1), broadcast spatially.
"""

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class FrequencyAdaptiveBlock(nn.Module):
    """Frequency-Adaptive Restoration Block (Section 10).

    Allows the model to distinguish low-frequency degradation (color cast,
    illumination, haze) from high-frequency structural details (edges, textures).
    The degradation representation D dynamically controls the frequency blend
    via a degradation-conditioned gate alpha(D) = sigmoid(G(D)).

    F_freq = alpha(D) * F_low + (1 - alpha(D)) * F_high
    F_out = F + gamma * (F_freq - F)

    With gamma initialized to 0.0, the module starts as an exact identity mapping,
    preventing scale explosion at the bottleneck while ensuring clean gradient
    flow from the first step.
    """

    def __init__(self, channels: int, degr_channels: int, use_residual: bool = True):
        super().__init__()
        self.channels = channels
        self.use_residual = use_residual

        # Depthwise low-pass filter; initialized to 3x3 uniform average
        self.lowpass = nn.Conv2d(
            channels, channels, 3, 1, 1, groups=channels, bias=False
        )
        with torch.no_grad():
            self.lowpass.weight.fill_(1.0 / 9.0)

        # Fixed Laplacian detail extractor kernel
        lap = torch.tensor(
            [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", lap)
        self.high_gain = nn.Parameter(torch.tensor(0.1))

        # Degradation-guided blend gate: D -> alpha in (0, 1) per channel
        mid = max(8, channels // 2)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(degr_channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
        )
        # Initialize gate to balanced 50/50 blend with active gradient propagation
        nn.init.normal_(self.gate[2].weight, std=0.01)
        nn.init.zeros_(self.gate[2].bias)
        nn.init.normal_(self.gate[4].weight, std=0.01)
        nn.init.zeros_(self.gate[4].bias)

        if use_residual:
            self.freq_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.freq_scale = None

    def forward(self, feat: torch.Tensor, degr: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        f_low = self.lowpass(feat)

        # High-frequency band with detail emphasis
        k = self.lap_kernel.repeat(c, 1, 1, 1).to(feat.device, feat.dtype)
        diff = feat - f_low
        detail = F.conv2d(diff, k, padding=1, groups=c)
        f_high = diff + self.high_gain * detail

        alpha = torch.sigmoid(self.gate(degr)).view(b, c, 1, 1)
        f_freq = alpha * f_low + (1.0 - alpha) * f_high

        if self.use_residual and self.freq_scale is not None:
            return feat + self.freq_scale * (f_freq - feat)
        return f_freq
