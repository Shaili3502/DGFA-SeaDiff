"""DGFA diffusion U-Net: baseline-preserving upgrade of Denoise_UNet.

Central research idea (kept consistent):
    Instead of treating underwater degradation cues as static concatenated
    channels, DGFA learns a hierarchical degradation representation D1..D4
    and dynamically uses it to modulate spatial, semantic and
    frequency-domain restoration features throughout the diffusion U-Net.

Baseline preservation:
    With all USE_* flags False (and PREDICT_RESIDUAL False), the forward
    path reduces to the original Denoise_UNet computation (same down/middle/
    up weights layout), so baseline checkpoints load with strict=False and
    behaviour is unchanged. Each novelty is independently flaggable for
    ablation (A..G in the spec).
"""

from typing import Dict, List, Optional

import torch
from torch import nn

from models.dgfa.cross_attention import PriorGuidedCrossAttention
from models.dgfa.degradation_film import (
    DegradationFiLM,
    DepthAwareAttention,
    GatedSkipFusion,
    JointDepthDegradationSpatialAttention,
)
from models.baseline.docdiff import (
    DownBlock,
    Downsample,
    MiddleBlock,
    Swish,
    TimeEmbedding,
    UpBlock,
    Upsample,
)
from models.dgfa.frequency_block import FrequencyAdaptiveBlock


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).lower() in ("true", "1", "yes", "y")


def _resize_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if x.shape[2:] != ref.shape[2:]:
        x = torch.nn.functional.interpolate(
            x, size=ref.shape[2:], mode="bilinear", align_corners=False
        )
    return x


class DGFAConfig:
    """Resolved flag container (accepts config object or dict).

    Standard flags required by specification:
      - USE_DEGRADATION_ENCODER (A1)
      - USE_DEGRADATION_FILM (A2)
      - USE_CROSS_ATTENTION (A3)
      - USE_FREQUENCY_BLOCK (A4, alias: USE_FREQUENCY_BRANCH)
      - USE_DEPTH_DEGRADATION_ATTENTION (A5, alias: USE_DEPTH_ATTENTION)
      - USE_GATED_SKIP (A6)
    """

    def __init__(self, cfg=None, **over):
        d: Dict = {}
        if cfg is not None:
            if isinstance(cfg, dict):
                d.update(cfg)
            else:
                for k in (
                    "USE_DEGRADATION_ENCODER",
                    "USE_DEGRADATION_FILM",
                    "USE_CROSS_ATTENTION",
                    "USE_FREQUENCY_BLOCK",
                    "USE_FREQUENCY_BRANCH",
                    "USE_DEPTH_DEGRADATION_ATTENTION",
                    "USE_DEPTH_ATTENTION",
                    "USE_GATED_SKIP",
                    "PREDICT_RESIDUAL",
                    "ATTENTION_HEADS",
                    "ATTENTION_LEVELS",
                    "MODEL_CHANNELS",
                    "CHANNEL_MULT",
                    "NUM_RESBLOCKS",
                ):
                    v = getattr(cfg, k, None)
                    if v is not None:
                        d[k] = v
        d.update(over)

        # Canonical flag resolution with backwards-compatible aliases
        self.use_encoder = _as_bool(d.get("USE_DEGRADATION_ENCODER", True))
        self.use_film = _as_bool(d.get("USE_DEGRADATION_FILM", True))
        self.use_cross = _as_bool(d.get("USE_CROSS_ATTENTION", True))

        freq_flag = d.get("USE_FREQUENCY_BLOCK")
        if freq_flag is None:
            freq_flag = d.get("USE_FREQUENCY_BRANCH", True)
        self.use_freq = _as_bool(freq_flag)

        depth_flag = d.get("USE_DEPTH_DEGRADATION_ATTENTION")
        if depth_flag is None:
            depth_flag = d.get("USE_DEPTH_ATTENTION", True)
        self.use_depth = _as_bool(depth_flag)

        self.use_gated_skip = _as_bool(d.get("USE_GATED_SKIP", True))
        self.predict_residual = _as_bool(d.get("PREDICT_RESIDUAL", False))
        self.attention_heads = int(d.get("ATTENTION_HEADS", 4))

        lv = d.get("ATTENTION_LEVELS", [2, 3])
        if isinstance(lv, (int, float)):
            lv = [int(lv)]
        self.attention_levels = [int(x) for x in lv]


class DGFA_Denoise_UNet(nn.Module):
    """Drop-in replacement for Denoise_UNet with degradation-guided hooks.

    Args:
        input_channels: 12 in SeaDiff (noisy3 + cond3 + J3 + hist3).
        output_channels: 3.
        n_channels, ch_mults, n_blocks: same semantics as baseline.
        dgfa: DGFAConfig (or dict) with USE_* flags.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        n_channels: int,
        ch_mults,
        n_blocks: int,
        is_noise: bool = True,
        dgfa=None,
    ):
        super().__init__()
        self.dgfa = dgfa if isinstance(dgfa, DGFAConfig) else DGFAConfig(dgfa)
        self.n_channels = n_channels
        self.ch_mults = list(ch_mults)
        self.n_blocks = n_blocks
        self.is_noise = is_noise
        n_res = len(self.ch_mults)
        self.scale_channels = [n_channels * m for m in self.ch_mults]

        # ---- shared baseline layout (identical construction to Denoise_UNet)
        self.image_proj = nn.Conv2d(input_channels, n_channels, 3, 1, 1)
        if is_noise:
            self.time_emb = TimeEmbedding(n_channels * 4)

        down = []
        out_c = in_c = n_channels
        for i in range(n_res):
            out_c = n_channels * self.ch_mults[i]
            for _ in range(n_blocks):
                down.append(DownBlock(in_c, out_c, n_channels * 4, is_noise=is_noise))
                in_c = out_c
            if i < n_res - 1:
                down.append(Downsample(in_c))
        self.down = nn.ModuleList(down)
        self.middle = MiddleBlock(out_c, n_channels * 4, is_noise=False)

        up = []
        in_c = out_c
        for i in reversed(range(n_res)):
            out_c = n_channels * self.ch_mults[i]
            for _ in range(n_blocks):
                up.append(UpBlock(in_c, out_c, n_channels * 4, is_noise=is_noise))
            in_c = n_channels * (self.ch_mults[i - 1] if i >= 1 else 1)
            up.append(UpBlock(in_c, out_c, n_channels * 4, is_noise=is_noise))
            in_c = out_c
            if i > 0:
                up.append(Upsample(in_c))
        self.up = nn.ModuleList(up)
        self.act = Swish()
        self.final = nn.Conv2d(in_c, output_channels, 3, 1, 1)

        # ---- skip-channel bookkeeping (mirrors baseline forward's h stack)
        self._skip_channels: List[int] = [n_channels]
        c = n_channels
        for i in range(n_res):
            oc = n_channels * self.ch_mults[i]
            for _ in range(n_blocks):
                c = oc
                self._skip_channels.append(c)
            if i < n_res - 1:
                self._skip_channels.append(c)
        self._blocks_per_res = n_blocks + 1

        # ---- DGFA hooks (all optional via flags)
        g = self.dgfa
        C = self.scale_channels

        # A1: Degradation encoder direct linear injection (used when encoder is active but FiLM is off)
        self.encoder_projs = nn.ModuleList(
            [
                nn.Conv2d(C[i], C[i], 1) if (g.use_encoder and not g.use_film) else nn.Identity()
                for i in range(n_res)
            ]
        )
        if g.use_encoder and not g.use_film:
            for p in self.encoder_projs:
                if isinstance(p, nn.Conv2d):
                    nn.init.normal_(p.weight, std=0.01)
                    nn.init.zeros_(p.bias)

        # A2: FiLM modulation per resolution
        self.enc_films = nn.ModuleList(
            [DegradationFiLM(C[i], C[i]) if g.use_film else nn.Identity() for i in range(n_res)]
        )
        self.dec_films = nn.ModuleList(
            [DegradationFiLM(C[i], C[i]) if g.use_film else nn.Identity() for i in range(n_res)]
        )

        # A3: Prior-guided cross-attention (low-resolution deep stages)
        self.cross_attns = nn.ModuleList(
            [
                PriorGuidedCrossAttention(C[i], C[i], num_heads=g.attention_heads)
                if (g.use_cross and i in g.attention_levels)
                else nn.Identity()
                for i in range(n_res)
            ]
        )

        # A5: Joint depth/degradation spatial attention (Section 11)
        self.depth_attns = nn.ModuleList(
            [JointDepthDegradationSpatialAttention(C[i], C[i]) if g.use_depth else nn.Identity() for i in range(n_res)]
        )

        # A6: Gated skips
        n_skips = len(self._skip_channels)
        self.gated_skips = nn.ModuleList(
            [
                GatedSkipFusion(self._skip_channels[n_skips - 1 - k], C[self._res_of_up_step(k)])
                if g.use_gated_skip
                else None
                for k in range(n_skips)
            ]
        )

        # A4: Frequency-adaptive block at bottleneck
        if g.use_freq:
            self.freq_block = FrequencyAdaptiveBlock(C[-1], C[-1])
        else:
            self.freq_block = nn.Identity()

    def _res_of_down_module(self, idx: int) -> int:
        """Resolution index for down[idx] output (0=full)."""
        res, k = 0, 0
        n = self.n_blocks
        for i in range(len(self.ch_mults)):
            for _ in range(n):
                if k == idx:
                    return i
                k += 1
            if i < len(self.ch_mults) - 1:
                if k == idx:
                    return i
                k += 1
        return len(self.ch_mults) - 1

    def _res_of_up_step(self, up_step: int) -> int:
        """Resolution index for k-th consumed skip (k=0 deepest)."""
        n_res = len(self.ch_mults)
        per = self._blocks_per_res
        r = up_step // per
        return max(0, n_res - 1 - r)

    def _film(self, mod, x, d_list, res: int):
        if isinstance(mod, nn.Identity):
            return x
        return mod(x, d_list[res])

    def forward(
        self,
        x: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        degr_list: Optional[List[torch.Tensor]] = None,
        depth01: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        g = self.dgfa
        use_dgfa = degr_list is not None and (
            g.use_encoder or g.use_film or g.use_cross or g.use_freq or g.use_depth or g.use_gated_skip
        )

        # time embedding (device-aware)
        if self.is_noise:
            if t is None:
                t = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            elif isinstance(t, torch.Tensor) and t.device != x.device:
                t = t.to(x.device)
            t = self.time_emb(t)
        else:
            t = None

        x_in_for_residual = x[:, 3:6] if (g.predict_residual and x.shape[1] >= 6) else None

        x = self.image_proj(x)
        h = [x]

        # ---- encoder
        for idx, m in enumerate(self.down):
            x = m(x, t)
            if use_dgfa and not isinstance(m, Downsample):
                res = self._res_of_down_module(idx)
                # A1: When encoder is active but FiLM is off, direct linear projection injects D
                if g.use_encoder and not g.use_film:
                    d_proj = self.encoder_projs[res](_resize_to(degr_list[res], x))
                    x = x + d_proj
                # A2: FiLM modulation
                if g.use_film:
                    x = self._film(self.enc_films[res], x, degr_list, res)
                # A3: Prior-guided cross-attention
                if g.use_cross and res in g.attention_levels:
                    x = self.cross_attns[res](x, degr_list[res])
                # A5: Joint depth/degradation spatial attention (Section 11)
                if g.use_depth:
                    x = self.depth_attns[res](x, degr_list[res], depth=depth01)
            h.append(x)

        # ---- bottleneck
        x = self.middle.res1(x, t)
        x = self.middle.dia1(x)
        x = self.middle.dia2(x)
        x = self.middle.dia3(x)
        x = self.middle.dia4(x)
        # A4: Frequency-adaptive block
        if use_dgfa and g.use_freq:
            x = self.freq_block(x, degr_list[-1])
        x = self.middle.res2(x, t)

        # ---- decoder
        up_step = 0
        for m in self.up:
            if isinstance(m, Upsample):
                x = m(x, t)
            else:
                s = h.pop()
                res = self._res_of_up_step(up_step)
                # A6: Gated skip fusion
                if use_dgfa and g.use_gated_skip:
                    gate_mod = self.gated_skips[up_step]
                    x = gate_mod(s, x, degr_list[res])
                else:
                    x = torch.cat((x, s), dim=1)
                x = m(x, t)
                if use_dgfa and g.use_film:
                    x = self.dec_films[res](x, degr_list[res])
                up_step += 1

        out = self.final(self.act(x))
        if g.predict_residual and x_in_for_residual is not None:
            if out.shape[2:] != x_in_for_residual.shape[2:]:
                import torch.nn.functional as F

                x_in_for_residual = F.interpolate(
                    x_in_for_residual, size=out.shape[2:], mode="bilinear", align_corners=False
                )
            out = x_in_for_residual + out
        return out
