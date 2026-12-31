"""Degradation Prior Encoder for DGFA-SeaDiff.

Why this module exists:
    Original SeaDiff feeds degradation cues (J, I, H) to the denoiser only as
    static concatenated channels. This module instead learns a *hierarchical*
    degradation representation D1..D4 aligned with U-Net resolutions, so that
    physical (depth/transmission/scene-radiance) and color (I/H) cues can
    dynamically modulate restoration features at every scale.

Inputs (all tensors on the same device, range [0, 1]):
    phys  : physical stack, e.g. cat([J(3), T_direct(3 or 1), depth(1)]) -> (B, Cp, H, W)
    color : color stack,    e.g. cat([I(3), H(3)])                        -> (B, Cc, H, W)

Outputs:
    [D1, D2, D3, D4] with channels [C1..C4] = n_channels * ch_mults[i]
    and spatial sizes H, H/2, H/4, H/8 (matching Denoise_UNet downsampling).

Design notes:
    - Separate physical/color stems avoid entangling heterogeneous cues early.
    - Residual blocks + strided convs keep the encoder cheap (~5-10% of U-Net).
    - Fully convolutional: works with arbitrary H, W and batch size.
"""

from typing import List, Optional

import torch
from torch import nn


class _ResBlock(nn.Module):
    """Lightweight pre-activation residual block (no timestep conditioning)."""

    def __init__(self, channels: int):
        super().__init__()
        self.act1 = nn.SiLU(inplace=False)
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.act2 = nn.SiLU(inplace=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(x))
        h = self.conv2(self.act2(h))
        return h + x


class DegradationPriorEncoder(nn.Module):
    """Two-branch hierarchical degradation encoder.

    Args:
        in_phys_channels: channels of physical stack (default 7 = J3+T3+depth1).
        in_color_channels: channels of color stack (default 6 = I3+H3).
        base_channels: stem width before pyramid projection.
        out_channels: list of 4 channel counts, e.g. [32, 64, 96, 128].
            Should equal [n_channels * m for m in ch_mults].
        num_resblocks: residual blocks per scale.
    """

    def __init__(
        self,
        in_phys_channels: int = 7,
        in_color_channels: int = 6,
        base_channels: int = 32,
        out_channels: Optional[List[int]] = None,
        num_resblocks: int = 1,
        use_global_hist_film: bool = False,
    ):
        super().__init__()
        if out_channels is None:
            out_channels = [32, 64, 96, 128]
        assert len(out_channels) >= 1, "out_channels needs >=1 scale"
        self.out_channels = list(out_channels)
        self.n_scales = len(out_channels)
        self.use_global_hist_film = bool(use_global_hist_film)

        self.phys_stem = nn.Sequential(
            nn.Conv2d(in_phys_channels, base_channels, 3, 1, 1),
            _ResBlock(base_channels),
        )
        if self.use_global_hist_film:
            # M9: Global histogram encoder -> FiLM modulation on image features (no spatial [I||H] conv)
            self.color_stem = nn.Sequential(
                nn.Conv2d(3, base_channels, 3, 1, 1),
                _ResBlock(base_channels),
            )
            self.hist_global_enc = nn.Sequential(
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(3 * 16, base_channels * 2),
                nn.SiLU(inplace=False),
                nn.Linear(base_channels * 2, base_channels * 2),
            )
            nn.init.zeros_(self.hist_global_enc[-1].weight)
            nn.init.zeros_(self.hist_global_enc[-1].bias)
        else:
            self.color_stem = nn.Sequential(
                nn.Conv2d(in_color_channels, base_channels, 3, 1, 1),
                _ResBlock(base_channels),
            )
            self.hist_global_enc = None
        self.fusion = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, 1, 1),
            _ResBlock(base_channels * 2),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, 1, 1),
        )

        # Pyramid: full res -> /2 -> /4 -> ... (one entry per U-Net scale)
        self.proj1 = nn.Conv2d(base_channels * 2, out_channels[0], 3, 1, 1)
        self.downs = nn.ModuleList(
            [
                nn.Conv2d(out_channels[i], out_channels[i + 1], 3, 2, 1)
                for i in range(len(out_channels) - 1)
            ]
        )
        self.refine = nn.ModuleList(
            [_ResBlock(c) for c in out_channels for _ in range(max(1, num_resblocks))]
        )
        # refine holds num_resblocks blocks per scale sequentially; slice per scale.
        self.num_resblocks = max(1, num_resblocks)

    def _apply_refine(self, x: torch.Tensor, scale_idx: int) -> torch.Tensor:
        base = scale_idx * self.num_resblocks
        for k in range(self.num_resblocks):
            x = self.refine[base + k](x)
        return x

    def forward(
        self, phys: torch.Tensor, color: torch.Tensor
    ) -> List[torch.Tensor]:
        """Return [D1, ..., DN] (N == len(out_channels))."""
        fp = self.phys_stem(phys)
        if self.use_global_hist_film and self.hist_global_enc is not None:
            u_img = color[:, :3]
            h_map = color[:, 3:6]
            fc = self.color_stem(u_img)
            gamma, beta = self.hist_global_enc(h_map).chunk(2, dim=1)
            fc = fc * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        else:
            fc = self.color_stem(color)
        f = self.fusion(torch.cat([fp, fc], dim=1))
        ds = [self._apply_refine(self.proj1(f), 0)]
        for i, down in enumerate(self.downs):
            ds.append(self._apply_refine(down(ds[-1]), i + 1))
        return ds


def build_degradation_stacks(
    underwater: torch.Tensor,
    scene_radiance: torch.Tensor,
    transmission: torch.Tensor,
    depth: torch.Tensor,
    hist: torch.Tensor,
) -> tuple:
    """Assemble (phys, color) stacks with shape-safe reductions.

    - transmission may be (B,3,H,W) or (B,1,H,W); kept as-is if 3ch else used directly.
    - depth may be (B,3,H,W) (legacy RGB depth map) or (B,1,H,W); reduced to 1ch by mean.
    - All maps are interpolated to underwater's HxW if needed.

    Returns:
        phys  (B, 3+.Ct+1, H, W), color (B, 6, H, W).
    """
    b, _, h, w = underwater.shape
    dev = underwater.device
    dt = underwater.dtype

    def _to_hw(x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] != h or x.shape[3] != w:
            x = torch.nn.functional.interpolate(
                x, size=(h, w), mode="bilinear", align_corners=False
            )
        return x.to(device=dev, dtype=dt)

    j = _to_hw(scene_radiance)
    t = _to_hw(transmission)
    d = _to_hw(depth)
    hh = _to_hw(hist)
    if d.shape[1] > 1:  # legacy RGB depth -> luminance-ish mean, keep 1ch
        d = d.mean(dim=1, keepdim=True)
    if t.shape[1] == 1:  # broadcast scalar transmission to 3 channels
        t = t.repeat(1, 3, 1, 1)
    if j.shape[1] != 3:
        raise ValueError(f"scene_radiance must have 3 channels, got {j.shape}")
    if hh.shape[1] != 3:
        # hist precomputed as 3ch RGB-uv map; be lenient and take first 3
        hh = hh[:, :3]
    phys = torch.cat([j, t, d], dim=1)
    color = torch.cat([underwater, hh], dim=1)
    return phys, color
