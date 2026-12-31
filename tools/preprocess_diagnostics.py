"""Preprocessing diagnostics tool for SeaDiff / DGFA-SeaDiff.

Inspects and verifies the physical prior estimation pipeline before training:
  - Underwater input (I)
  - Ground truth (GT)
  - Normalized depth (depth01)
  - Color histogram (H)
  - Direct transmission (T_direct = exp(-beta * D))
  - Complementary transmission / scattering term (1 - T_direct = 1 - exp(-beta * D))
  - Ambient illumination (A)
  - Raw scene radiance J_raw = (I - (1 - T_direct)*A) / max(T_direct, eps)
  - Clipped scene radiance J_clipped = clamp(J_raw, 0, 1) (diffusion denoiser input)

Reports exact numerical statistics (min, max, mean, std, NaN, Inf) and flags
any out-of-range physical quantities. Saves 8-panel visualization strips for inspection.

Usage:
  python tools/preprocess_diagnostics.py --config conf.yml --num_samples 5 --output_dir diagnostics/
  python tools/preprocess_diagnostics.py --synthetic --output_dir diagnostics/
"""

import argparse
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

# Project root imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.physics import (
    estimate_atm_light_fast,
    normalize_depth_per_sample,
    recover_scene_radiance,
    transmission_from_beta_depth,
)
from models.baseline.docdiff import Beta_UNet
from src.config import load_config


def compute_statistics(name: str, tensor: torch.Tensor, expected_range: Tuple[float, float] = (0.0, 1.0)) -> Dict:
    """Compute exact tensor statistics and check validity."""
    t_float = tensor.detach().float()
    t_min = t_float.min().item()
    t_max = t_float.max().item()
    t_mean = t_float.mean().item()
    t_std = t_float.std().item()
    has_nan = bool(torch.isnan(t_float).any().item())
    has_inf = bool(torch.isinf(t_float).any().item())

    low_bound, high_bound = expected_range
    range_violation = (t_min < (low_bound - 1e-4)) or (t_max > (high_bound + 1e-4))

    return {
        "name": name,
        "shape": list(tensor.shape),
        "min": t_min,
        "max": t_max,
        "mean": t_mean,
        "std": t_std,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "range_violation": range_violation,
        "expected_range": expected_range,
    }


def run_diagnostics_on_sample(
    condition: torch.Tensor,
    gt: torch.Tensor,
    depth: torch.Tensor,
    hist: torch.Tensor,
    beta_model: Optional[torch.nn.Module] = None,
    device: str = "cpu",
    use_fast_A: bool = True,
) -> Dict[str, any]:
    """Run full PPEM physics pipeline on a single or batched sample."""
    condition = condition.to(device)
    gt = gt.to(device)
    depth = depth.to(device)
    hist = hist.to(device)

    # 1. Beta prediction
    if beta_model is None:
        beta_model = Beta_UNet(3, 3, 32, [1, 2, 3, 4], 1).to(device).eval()
    with torch.no_grad():
        beta = beta_model(condition)

    # 2. Depth normalization
    depth01 = normalize_depth_per_sample(depth)

    # 3. Transmission: Direct Td = exp(-beta*D), Complementary / scattering term (1 - Td)
    t_direct, t_scatter = transmission_from_beta_depth(beta, depth01)

    # 4. Ambient light
    if use_fast_A:
        atm = estimate_atm_light_fast(condition)
    else:
        from utils.utils import get_A
        atm = torch.stack([get_A(c) for c in condition]).to(device)

    # 5. Scene radiance J: Raw physical vs Clipped/Display
    # Raw physical J = (I - (1-Td)*A) / max(Td, eps). Physical values can exceed [0, 1] in dark/attenuated regions.
    j_raw = recover_scene_radiance(condition, t_direct, t_scatter, atm, clip_output=False)
    # The diffusion model clips J to [0, 1] as an implementation detail before denoiser input.
    j_clipped = torch.clamp(j_raw, 0.0, 1.0)

    tensors = {
        "Input (I)": condition,
        "Ground Truth (GT)": gt,
        "Depth (Normalized)": depth01,
        "Histogram (H)": hist,
        "Direct Transmission (Td)": t_direct,
        "Complementary Transmission (1 - Td)": t_scatter,
        "Scatter Transmission (Ts)": t_scatter,  # Backward-compatible alias
        "Ambient Light (A)": atm,
        "Scene Radiance J (Raw Physical)": j_raw,
        "Scene Radiance J (Clipped / Display)": j_clipped,
        "Scene Radiance (J)": j_clipped,  # Backward-compatible alias
    }

    stats = {}
    for name, t in tensors.items():
        if name == "Scene Radiance J (Raw Physical)":
            # Raw physical J is not constrained to [0, 1]
            stats[name] = compute_statistics(name, t, expected_range=(-1e6, 1e6))
        else:
            stats[name] = compute_statistics(name, t, expected_range=(0.0, 1.0))

    return {
        "tensors": tensors,
        "stats": stats,
    }


def create_visualization_strip(tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Create side-by-side visualization strip of all 8 components."""
    panels = []
    for name in [
        "Input (I)",
        "Ground Truth (GT)",
        "Depth (Normalized)",
        "Histogram (H)",
        "Direct Transmission (Td)",
        "Complementary Transmission (1 - Td)",
        "Ambient Light (A)",
        "Scene Radiance J (Clipped / Display)",
    ]:
        t = tensors[name].detach().cpu()
        if t.dim() == 4:
            t = t[0]  # Take first sample in batch
        # Ensure 3 channels for saving
        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        elif t.shape[0] > 3:
            t = t[:3]
        panels.append(t.clamp(0.0, 1.0))

    # Concat horizontally (dim=2 is width)
    return torch.cat(panels, dim=2)


def main():
    parser = argparse.ArgumentParser(description="Diagnostics for SeaDiff / DGFA-SeaDiff preprocessing pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yml")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to diagnose")
    parser.add_argument("--output_dir", type=str, default="diagnostics", help="Directory to save visual diagnostics")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic samples (self-contained verification)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:0)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"Running Preprocessing Diagnostics on {device}...")

    beta_model = Beta_UNet(3, 3, 32, [1, 2, 3, 4], 1).to(device).eval()

    samples_data = []

    if args.synthetic or not args.config:
        print(f"Generating {args.num_samples} synthetic samples for self-contained pipeline diagnostics...")
        for i in range(args.num_samples):
            h, w = 336, 336
            # Simulate realistic underwater inputs: greenish-blue cast, depth gradient
            i_raw = torch.rand(1, 3, h, w) * 0.7
            i_raw[:, 0] *= 0.4  # Red attenuation
            i_raw[:, 1] *= 0.9  # Green preserved
            i_raw[:, 2] *= 1.0  # Blue preserved
            gt_raw = torch.rand(1, 3, h, w)
            depth_raw = torch.linspace(0.1, 0.9, steps=h).view(1, 1, h, 1).expand(1, 1, h, w)
            hist_raw = torch.rand(1, 3, h, w)
            samples_data.append((f"synthetic_{i+1:02d}", i_raw, gt_raw, depth_raw, hist_raw))
    else:
        cfg = load_config(args.config)
        p_img = getattr(cfg, "PATH_IMG", "")
        p_gt = getattr(cfg, "PATH_GT", "")
        p_depth = getattr(cfg, "PATH_GT_DEPTH", "")
        p_hist = getattr(cfg, "PATH_IMG_HIST", "")

        if not (os.path.isdir(p_img) and os.path.isdir(p_gt)):
            print(f"Configured dataset paths do not exist (PATH_IMG='{p_img}'). Falling back to synthetic verification.")
            return main_synthetic(args)

        from data.data import UIEData
        dataset = UIEData(p_img, p_gt, p_depth, p_hist, loadSize=cfg.IMAGE_SIZE, mode=1, seed=args.seed)
        indices = random.sample(range(len(dataset)), min(args.num_samples, len(dataset)))
        for idx in indices:
            img, gt, label_depth, img_hist, name, _ = dataset[idx]
            samples_data.append((
                os.path.splitext(name)[0],
                img.unsqueeze(0),
                gt.unsqueeze(0),
                label_depth.unsqueeze(0),
                img_hist.unsqueeze(0),
            ))

    all_valid = True
    print("\n==================================================")
    print("Preprocessing Prior Pipeline Numerical Audit")
    print("==================================================")

    for name, c, g, d, h in samples_data:
        diag = run_diagnostics_on_sample(c, g, d, h, beta_model=beta_model, device=device)
        print(f"\n--- Sample: {name} ---")
        for key, s in diag["stats"].items():
            status = "WARN" if (s["has_nan"] or s["has_inf"] or s["range_violation"]) else "OK"
            if status == "WARN":
                all_valid = False
            print(
                f"  [{status}] {s['name']:<26}: "
                f"min={s['min']:7.4f}, max={s['max']:7.4f}, "
                f"mean={s['mean']:7.4f}, std={s['std']:7.4f}, "
                f"NaN={s['has_nan']}, Inf={s['has_inf']}"
            )

        # Save visual strip
        strip = create_visualization_strip(diag["tensors"])
        out_path = os.path.join(args.output_dir, f"{name}_pipeline_diagnostic.png")
        save_image(strip, out_path)
        print(f"  -> Saved visualization strip to: {out_path}")

    print("\n==================================================")
    if all_valid:
        print("PREPROCESSING STATUS: ALL PHYSICAL PRIORS IN EXPECTED RANGES [0, 1]")
    else:
        print("PREPROCESSING STATUS: WARNINGS DETECTED (inspect numerical table above)")
    print("==================================================")
    sys.exit(0 if all_valid else 1)


def main_synthetic(args):
    args.synthetic = True
    return main()


if __name__ == "__main__":
    main()
