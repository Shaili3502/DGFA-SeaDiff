"""Configurable loss family for DGFA-SeaDiff.

Keeps the original loss (L1/L2 reconstruction + VGG perceptual) as baseline,
adds independently flaggable terms. Every term must support ablation, so the
CombinedLoss is a thin weighted sum with per-term on/off switches:

    L_total = L_rec + lp*L_perc + lf*L_freq + lc*L_color + le*L_edge

All operate on tensors in [0,1], any batch/spatial size, device-aware.
"""

from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F


class FrequencyLoss(nn.Module):
    """L1 distance in Fourier magnitude space (detail consistency)."""

    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pf = torch.fft.rfft2(pred, norm="ortho")
        tf = torch.fft.rfft2(target, norm="ortho")
        return F.l1_loss(torch.view_as_real(pf).abs(), torch.view_as_real(tf).abs())


class ColorLoss(nn.Module):
    """Channel-mean + inter-channel-difference consistency (anti color-cast).

    Penalizes (a) mean color drift per channel and (b) gray-world imbalance:
    mean over channels should match between pred and target.
    """

    def __init__(self, w_mean: float = 1.0, w_balance: float = 0.5):
        super().__init__()
        self.w_mean = w_mean
        self.w_balance = w_balance

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pm = pred.mean(dim=(2, 3))  # (B,3)
        tm = target.mean(dim=(2, 3))
        l_mean = F.l1_loss(pm, tm)
        # gray-world: per-image channel average vs gray average
        pg = pm.mean(dim=1, keepdim=True)
        tg = tm.mean(dim=1, keepdim=True)
        l_bal = F.l1_loss(pm - pg, tm - tg)
        return self.w_mean * l_mean + self.w_balance * l_bal


class EdgeLoss(nn.Module):
    """Sobel-gradient L1 (structural detail preservation).

    Reuses the fixed Sobel idea from src/sobel.py but implemented tensor-only
    (no module state surprises) and applied per channel via groups.
    """

    def __init__(self):
        super().__init__()
        gx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]])
        gy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]])
        self.register_buffer("gx", gx.view(1, 1, 3, 3))
        self.register_buffer("gy", gy.view(1, 1, 3, 3))

    def _grad_mag(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        kx = self.gx.repeat(c, 1, 1, 1).to(x.device, x.dtype)
        ky = self.gy.repeat(c, 1, 1, 1).to(x.device, x.dtype)
        return torch.sqrt(
            F.conv2d(x, kx, padding=1, groups=c).pow(2)
            + F.conv2d(x, ky, padding=1, groups=c).pow(2)
            + 1e-12
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._grad_mag(pred), self._grad_mag(target))


class CombinedLoss(nn.Module):
    """Weighted sum with independent flags. Baseline = rec + perceptual only."""

    def __init__(
        self,
        base: str = "L2",
        use_perceptual: bool = True,
        perceptual_weight: float = 0.1,
        perceptual=None,
        use_frequency: bool = False,
        frequency_weight: float = 0.05,
        use_color: bool = False,
        color_weight: float = 0.05,
        use_edge: bool = False,
        edge_weight: float = 0.05,
    ):
        super().__init__()
        self.rec = nn.L1Loss() if str(base).upper() == "L1" else nn.MSELoss()
        self.use_perceptual = use_perceptual
        self.perceptual_weight = perceptual_weight
        self.perceptual = perceptual  # external VGG module or None
        self.use_frequency = use_frequency
        self.frequency_weight = frequency_weight
        self.use_color = use_color
        self.color_weight = color_weight
        self.use_edge = use_edge
        self.edge_weight = edge_weight
        self.freq = FrequencyLoss()
        self.color = ColorLoss()
        self.edge = EdgeLoss()

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple:
        """Returns (total, dict_of_components). Always computed in FP32."""
        pred_f = pred.float()
        target_f = target.float()
        dev_type = pred_f.device.type
        if dev_type == "cuda":
            with torch.autocast(device_type="cuda", enabled=False):
                return self._compute_losses(pred_f, target_f)
        return self._compute_losses(pred_f, target_f)

    def _compute_losses(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple:
        parts: Dict[str, torch.Tensor] = {}
        parts["rec"] = self.rec(pred, target)
        total = parts["rec"]
        if self.use_perceptual:
            if self.perceptual is None:
                from utils.perceptual_loss import PerceptualLoss
                self.perceptual = PerceptualLoss()
            parts["perceptual"] = self.perceptual(pred, target)
            total = total + self.perceptual_weight * parts["perceptual"]
        if self.use_frequency:
            parts["frequency"] = self.freq(pred, target)
            total = total + self.frequency_weight * parts["frequency"]
        if self.use_color:
            parts["color"] = self.color(pred, target)
            total = total + self.color_weight * parts["color"]
        if self.use_edge:
            parts["edge"] = self.edge(pred, target)
            total = total + self.edge_weight * parts["edge"]
        return total, parts
