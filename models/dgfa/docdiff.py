"""DGFA SeaDiff wrapper: PPEM + CPEM(hist) + hierarchical D + DGFA denoiser.

Preserves the original SeaDiff methodology as the baseline:
    beta_predictor (Beta_UNet) -> depth/beta/T/A -> J -> CPEM hist -> denoiser.
The only change is *how* the degradation information conditions the
denoiser: baseline concatenates [noisy, I, J, H]; DGFA additionally builds
D1..D4 via DegradationPriorEncoder and injects them through FiLM /
cross-attention / frequency / depth / gated-skip hooks inside
DGFA_Denoise_UNet. With all USE_* flags off, the wrapper is numerically
the baseline (same weights layout for shared layers).
"""

from typing import Dict, List, Optional

import torch
from torch import nn

from models.dgfa.degradation_encoder import (
    DegradationPriorEncoder,
    build_degradation_stacks,
)
from models.dgfa.unet import DGFAConfig, DGFA_Denoise_UNet
from models.baseline.docdiff import Beta_UNet
from models.physics import (
    estimate_atm_light_fast,
    normalize_depth_per_sample,
    recover_scene_radiance,
    transmission_from_beta_depth,
)


class DGFA_DocDiff(nn.Module):
    def __init__(
        self,
        n_channels: int = 32,
        ch_mults=(1, 2, 3, 4),
        n_blocks: int = 1,
        dgfa=None,
        encoder_base: int = 32,
        no_physics_stem: bool = False,
        global_hist_film: bool = False,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.ch_mults = list(ch_mults)
        self.n_blocks = n_blocks
        self.no_physics_stem = bool(no_physics_stem)
        self.global_hist_film = bool(global_hist_film)
        self.dgfa = dgfa if isinstance(dgfa, DGFAConfig) else DGFAConfig(dgfa)
        self.beta_predictor = Beta_UNet(3, 3, n_channels, self.ch_mults, n_blocks)
        scale_channels = [n_channels * m for m in self.ch_mults]

        # Only construct degradation encoder if enabled in configuration
        if self.dgfa.use_encoder:
            # phys stack = J(3) + T(3) + depth(1) = 7; color stack = I(3) + H(3) = 6
            self.degr_encoder = DegradationPriorEncoder(
                in_phys_channels=7,
                in_color_channels=6,
                base_channels=encoder_base,
                out_channels=scale_channels,
                num_resblocks=1,
                use_global_hist_film=self.global_hist_film,
            )
        else:
            self.degr_encoder = None

        self.denoiser = DGFA_Denoise_UNet(
            12, 3, n_channels, self.ch_mults, n_blocks, is_noise=True, dgfa=self.dgfa
        )

    def compute_priors(
        self,
        condition: torch.Tensor,
        hist: torch.Tensor,
        depth: torch.Tensor,
        use_fast_A: bool = True,
    ) -> Dict:
        """PPEM math + degradation pyramid. No grad on condition copy downstream."""
        if self.no_physics_stem:
            # M8 ablation: remove physical cues (replace J, T with raw input I, constant depth 0.5)
            depth01 = torch.full((condition.shape[0], 1, condition.shape[2], condition.shape[3]), 0.5, device=condition.device, dtype=condition.dtype)
            t_direct = condition.detach()
            t_scatter = torch.zeros_like(t_direct)
            j = condition.detach()
            pred_beta = torch.zeros_like(t_direct)
            atm = torch.zeros_like(t_direct)
        else:
            pred_beta = self.beta_predictor(condition)
            depth01 = normalize_depth_per_sample(depth)
            t_direct, t_scatter = transmission_from_beta_depth(pred_beta, depth01)
            if use_fast_A:
                atm = estimate_atm_light_fast(condition)
            else:
                from utils.utils import get_A

                atm = torch.stack([get_A(c) for c in condition]).to(condition.device)
            j = recover_scene_radiance(condition, t_direct, t_scatter, atm)

        if self.degr_encoder is not None and self.dgfa.use_encoder:
            phys, color = build_degradation_stacks(condition, j, t_direct, depth01, hist)
            d_list = self.degr_encoder(phys, color)
        else:
            d_list = None

        return {
            "beta": pred_beta,
            "depth01": depth01,
            "t_direct": t_direct,
            "t_scatter": t_scatter,
            "atm": atm,
            "J": j,
            "degr_list": d_list,
        }

    def forward(
        self,
        x,
        condition,
        hist,
        depth,
        t,
        diffusion,
        use_fast_A: bool = True,
    ):
        priors = self.compute_priors(condition, hist, depth, use_fast_A=use_fast_A)
        noisy_image, noise_ref = diffusion.noisy_image(t, x)
        cond_det = condition.detach()
        x_cat = torch.cat((noisy_image, cond_det, priors["J"], hist), dim=1)
        denoised = self.denoiser(x_cat, t, priors["degr_list"], priors["depth01"])
        return (
            priors["J"],
            noise_ref,
            denoised,
            priors["t_direct"],
            priors["t_scatter"],
        )

    def load_baseline_weights(
        self, beta_path: Optional[str] = None, denoiser_path: Optional[str] = None
    ) -> Dict[str, list]:
        """Load original SeaDiff checkpoints into shared layers (strict=False).

        Returns dict of missing/unexpected keys for transparency.
        """
        info: Dict[str, list] = {}
        if beta_path:
            sd = torch.load(beta_path, map_location="cpu")
            r = self.beta_predictor.load_state_dict(sd, strict=False)
            info["beta_missing"] = list(r.missing_keys)
            info["beta_unexpected"] = list(r.unexpected_keys)
        if denoiser_path:
            sd = torch.load(denoiser_path, map_location="cpu")
            r = self.denoiser.load_state_dict(sd, strict=False)
            info["denoiser_missing"] = list(r.missing_keys)
            info["denoiser_unexpected"] = list(r.unexpected_keys)
        return info


def build_model_from_config(config) -> nn.Module:
    """Factory: baseline DocDiff when MODEL_TYPE=seadiff, else DGFA wrapper."""
    from models.baseline.docdiff import DocDiff

    model_type = str(getattr(config, "MODEL_TYPE", "dgfa") or "dgfa").lower()
    n_channels = int(getattr(config, "MODEL_CHANNELS", 32) or 32)
    ch_mults = list(getattr(config, "CHANNEL_MULT", [1, 2, 3, 4]))
    n_blocks = int(getattr(config, "NUM_RESBLOCKS", 1) or 1)

    if model_type in ("seadiff", "baseline", "docdiff"):
        # Original baseline DocDiff: zero DGFA modules instantiated or executed
        return DocDiff(
            input_channels=12,
            output_channels=int(getattr(config, "CHANNEL_Y", 3) or 3),
            n_channels=n_channels,
            ch_mults=ch_mults,
            n_blocks=n_blocks,
        )

    dgfa_flags = {
        "USE_DEGRADATION_ENCODER": getattr(config, "USE_DEGRADATION_ENCODER", True),
        "USE_DEGRADATION_FILM": getattr(config, "USE_DEGRADATION_FILM", True),
        "USE_CROSS_ATTENTION": getattr(config, "USE_CROSS_ATTENTION", True),
        "USE_FREQUENCY_BLOCK": getattr(config, "USE_FREQUENCY_BLOCK", None),
        "USE_FREQUENCY_BRANCH": getattr(config, "USE_FREQUENCY_BRANCH", True),
        "USE_DEPTH_DEGRADATION_ATTENTION": getattr(config, "USE_DEPTH_DEGRADATION_ATTENTION", None),
        "USE_DEPTH_ATTENTION": getattr(config, "USE_DEPTH_ATTENTION", True),
        "USE_GATED_SKIP": getattr(config, "USE_GATED_SKIP", True),
        "PREDICT_RESIDUAL": getattr(config, "PREDICT_RESIDUAL", False),
        "ATTENTION_HEADS": getattr(config, "ATTENTION_HEADS", 4),
        "ATTENTION_LEVELS": getattr(config, "ATTENTION_LEVELS", [2, 3]),
    }
    def _b(name, default=False):
        v = getattr(config, name, default)
        if isinstance(v, bool):
            return v
        return str(v).lower() in ("true", "1", "yes", "y")

    return DGFA_DocDiff(
        n_channels,
        ch_mults,
        n_blocks,
        dgfa=dgfa_flags,
        no_physics_stem=_b("ABLATION_NO_PHYSICS_STEM", False),
        global_hist_film=_b("ABLATION_GLOBAL_HIST_FILM", False),
    )
