"""Controlled overfit test tool for SeaDiff / DGFA-SeaDiff.

Verifies model learnability by training on small, fixed batches of images (5, 10, or 20).
Reports initial loss, final loss, loss reduction percentage, and PSNR.
Saves sample reconstruction images to disk.

NOTE: This is strictly a diagnostic to verify learnability and gradient integration;
it is NOT a benchmark of generalization performance.

Usage:
  python tools/overfit_test.py --num_images 5 --iterations 30 --run_both
  python tools/overfit_test.py --ablation A0 --num_images 5 --iterations 50
  python tools/overfit_test.py --ablation A6 --num_images 5 --iterations 50
  python tools/overfit_test.py --config configs/ablation_A6.yml --num_images 10
"""

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loss.losses import CombinedLoss
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.schedule import Schedule
from src.config import load_config
from utils.perceptual_loss import PerceptualLoss


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute peak signal-to-noise ratio between two [0, 1] images."""
    p = torch.clamp(pred.detach(), 0.0, 1.0)
    t = torch.clamp(target.detach(), 0.0, 1.0)
    mse = torch.mean((p - t) ** 2).item()
    if mse <= 1e-10:
        return 50.0
    return 10.0 * math.log10(1.0 / mse)


def get_fixed_overfit_batch(
    num_images: int,
    image_size: int,
    device: torch.device,
    config=None,
    use_synthetic: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Obtain a deterministic fixed set of N images."""
    p_img = getattr(config, "PATH_IMG", "") if config else ""
    p_gt = getattr(config, "PATH_GT", "") if config else ""

    if not use_synthetic and os.path.isdir(p_img) and os.path.isdir(p_gt):
        from data.data import UIEData
        dataset = UIEData(
            p_img,
            p_gt,
            getattr(config, "PATH_GT_DEPTH", ""),
            getattr(config, "PATH_IMG_HIST", ""),
            loadSize=image_size,
            mode=1,
            seed=42,
        )
        n = min(num_images, len(dataset))
        imgs, gts, depths, hists = [], [], [], []
        for i in range(n):
            im, gt, d, h, _, _ = dataset[i]
            imgs.append(im)
            gts.append(gt)
            depths.append(d)
            hists.append(h)
        return (
            torch.stack(imgs).to(device),
            torch.stack(gts).to(device),
            torch.stack(depths).to(device),
            torch.stack(hists).to(device),
        )

    # Synthetic deterministic generation
    torch.manual_seed(42)
    imgs = []
    gts = []
    depths = []
    hists = []
    for i in range(num_images):
        im = torch.rand(3, image_size, image_size) * 0.7
        im[0] *= 0.4  # underwater attenuation
        im[1] *= 0.9
        gt = torch.rand(3, image_size, image_size)
        d = torch.linspace(0.1, 0.9, steps=image_size).view(1, image_size, 1).expand(1, image_size, image_size)
        h = torch.rand(3, image_size, image_size)
        imgs.append(im)
        gts.append(gt)
        depths.append(d)
        hists.append(h)

    return (
        torch.stack(imgs).to(device),
        torch.stack(gts).to(device),
        torch.stack(depths).to(device),
        torch.stack(hists).to(device),
    )


def run_overfit_test(
    config_path: str,
    num_images: int = 5,
    iterations: int = 40,
    image_size: int = 64,
    lr: float = 5e-4,
    min_reduction: float = 15.0,
    device: str = "cpu",
    use_synthetic: bool = True,
    output_dir: str = "diagnostics/overfit",
) -> Dict[str, any]:
    """Run controlled overfitting test on N images."""
    t_start = time.time()
    os.makedirs(output_dir, exist_ok=True)

    cfg = load_config(config_path)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    model_type = getattr(cfg, "MODEL_TYPE", "dgfa").lower()
    is_seadiff = (model_type == "seadiff")
    model_name = "SeaDiff_A0" if is_seadiff else "DGFA_SeaDiff_A6"

    print("\n" + "=" * 80)
    print(f"OVERFIT LEARNABILITY TEST: {model_name} (N={num_images} images, {iterations} iterations on {dev})")
    print(f"Config: {config_path}")
    print("=" * 80)

    # 1. Fixed Batch
    img, gt, depth, hist = get_fixed_overfit_batch(
        num_images, image_size, dev, config=cfg, use_synthetic=use_synthetic
    )
    print(f"[Dataset] Fixed batch created: {img.shape[0]} images ({img.shape[2]}x{img.shape[3]})")

    # 2. Build Model
    network = build_model_from_config(cfg).to(dev)
    network.train()
    total_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
    print(f"[Model] {network.__class__.__name__} initialized ({total_params:,} trainable params)")

    schedule = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
    diffusion = GaussianDiffusion(network.denoiser, cfg.TIMESTEPS, schedule).to(dev)

    perceptual = PerceptualLoss(device=dev).to(dev)
    criterion = CombinedLoss(
        base=cfg.LOSS,
        use_perceptual=True,
        perceptual_weight=0.1,
        perceptual=perceptual,
        use_frequency=False,
        use_color=False,
        use_edge=False,
    )
    optimizer = optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-5)

    # Fixed timestep probe for reproducible loss tracking
    fixed_t = torch.zeros(img.shape[0], dtype=torch.long, device=dev)

    # Initial probe forward
    network.eval()
    with torch.no_grad():
        _, _, initial_denoised, _, _ = network(
            gt, img, hist, depth, fixed_t, diffusion, use_fast_A=True
        )
        init_loss, _ = criterion(initial_denoised, gt)
        init_psnr = compute_psnr(initial_denoised, gt)
    network.train()

    initial_loss_val = init_loss.item()
    print(f"Initial State -> Loss: {initial_loss_val:.6f} | PSNR: {init_psnr:.2f} dB")

    # 3. Training Loop on Fixed Images
    losses = [initial_loss_val]
    psnrs = [init_psnr]

    for it in range(1, iterations + 1):
        optimizer.zero_grad()
        # Train on fixed batch
        J, noise_ref, denoised, _, _ = network(
            gt, img, hist, depth, fixed_t, diffusion, use_fast_A=True
        )
        loss, parts = criterion(denoised, gt)
        loss.backward()
        optimizer.step()

        current_loss = loss.item()
        losses.append(current_loss)

        if it % max(1, iterations // 5) == 0 or it == iterations:
            with torch.no_grad():
                cur_psnr = compute_psnr(denoised, gt)
                psnrs.append(cur_psnr)
            print(f"  [Iter {it:3d}/{iterations}] Loss: {current_loss:.6f} | PSNR: {cur_psnr:.2f} dB")

    final_loss_val = losses[-1]
    final_psnr_val = psnrs[-1]

    # Calculate loss reduction
    reduction = ((initial_loss_val - final_loss_val) / (initial_loss_val + 1e-8)) * 100.0
    psnr_gain = final_psnr_val - init_psnr

    # 4. Save Visual Reconstructions
    with torch.no_grad():
        network.eval()
        _, _, final_output, _, _ = network(
            gt, img, hist, depth, fixed_t, diffusion, use_fast_A=True
        )
    # Save panel for first image: [Input, Target, Initial Output, Final Overfit Output]
    vis_panels = [
        img[0].cpu().clamp(0.0, 1.0),
        gt[0].cpu().clamp(0.0, 1.0),
        initial_denoised[0].cpu().clamp(0.0, 1.0),
        final_output[0].cpu().clamp(0.0, 1.0),
    ]
    vis_strip = torch.cat(vis_panels, dim=2)
    vis_path = os.path.join(output_dir, f"overfit_{model_name}_N{num_images}_iter{iterations}.png")
    save_image(vis_strip, vis_path)
    print(f"[Visualization] Saved overfit strip to: {vis_path}")

    # 5. Determine Pass / Fail Criteria
    passed = bool(reduction >= min_reduction and not math.isnan(final_loss_val))
    status_str = "PASS" if passed else f"FAIL (Reduction {reduction:.1f}% < {min_reduction:.1f}%)"

    elapsed = time.time() - t_start
    print("-" * 80)
    print(f"OVERFIT RESULT for {model_name}: {status_str}")
    print(f"  Initial Loss: {initial_loss_val:.6f} -> Final Loss: {final_loss_val:.6f} (-{reduction:.2f}%)")
    print(f"  Initial PSNR: {init_psnr:.2f} dB  -> Final PSNR: {final_psnr_val:.2f} dB (+{psnr_gain:.2f} dB)")
    print(f"  Elapsed Time: {elapsed:.2f}s")
    print("=" * 80)

    return {
        "model_name": model_name,
        "config": config_path,
        "device": str(dev),
        "num_images": num_images,
        "iterations": iterations,
        "initial_loss": initial_loss_val,
        "final_loss": final_loss_val,
        "loss_reduction_pct": reduction,
        "initial_psnr": init_psnr,
        "final_psnr": final_psnr_val,
        "psnr_gain": psnr_gain,
        "visualization_path": vis_path,
        "elapsed_seconds": elapsed,
        "status": status_str,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="Controlled Overfit Test for SeaDiff and DGFA-SeaDiff.")
    parser.add_argument("--config", type=str, default="configs/ablation_A6.yml", help="Path to config")
    parser.add_argument("--ablation", type=str, default=None, help="Shortcut: A0, A1, ..., A6")
    parser.add_argument("--num_images", type=int, default=5, choices=[5, 10, 20], help="Number of images (5, 10, 20)")
    parser.add_argument("--iterations", type=int, default=40, help="Number of training iterations")
    parser.add_argument("--image_size", type=int, default=64, help="Resolution for overfit test")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate for overfit")
    parser.add_argument("--min_reduction", type=float, default=15.0, help="Minimum required loss reduction (percent)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:0)")
    parser.add_argument("--synthetic", action="store_true", default=True, help="Use deterministic synthetic images")
    parser.add_argument("--output_dir", type=str, default="diagnostics/overfit", help="Output directory")
    parser.add_argument("--run_both", action="store_true", help="Run overfit test for both A0 and A6")
    args = parser.parse_args()

    results = []

    if args.run_both:
        print("\n[OVERFIT TEST SUITE] Comparative overfit verification for A0 (SeaDiff) and A6 (DGFA)...")
        r0 = run_overfit_test(
            "configs/ablation_A0.yml",
            num_images=args.num_images,
            iterations=args.iterations,
            image_size=args.image_size,
            lr=args.lr,
            min_reduction=args.min_reduction,
            device=args.device,
            use_synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
        r6 = run_overfit_test(
            "configs/ablation_A6.yml",
            num_images=args.num_images,
            iterations=args.iterations,
            image_size=args.image_size,
            lr=args.lr,
            min_reduction=args.min_reduction,
            device=args.device,
            use_synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
        results.extend([r0, r6])
    else:
        config_path = args.config
        if args.ablation is not None:
            config_path = f"configs/ablation_{args.ablation.upper()}.yml"

        r = run_overfit_test(
            config_path,
            num_images=args.num_images,
            iterations=args.iterations,
            image_size=args.image_size,
            lr=args.lr,
            min_reduction=args.min_reduction,
            device=args.device,
            use_synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
        results.append(r)

    print("\n" + "=" * 96)
    print("OVERFIT TEST RESULTS SUMMARY TABLE")
    print("=" * 96)
    print(f"{'Model':<18} | {'N':>3} | {'Iters':>5} | {'Init Loss':>9} | {'Final Loss':>10} | {'Reduction':>9} | {'PSNR Gain':>9} | {'Status'}")
    print("-" * 96)
    all_passed = True
    for res in results:
        if not res["passed"]:
            all_passed = False
        print(
            f"{res['model_name']:<18} | "
            f"{res['num_images']:3d} | "
            f"{res['iterations']:5d} | "
            f"{res['initial_loss']:9.4f} | "
            f"{res['final_loss']:10.4f} | "
            f"{res['loss_reduction_pct']:8.2f}% | "
            f"{res['psnr_gain']:+8.2f}dB | "
            f"{res['status']}"
        )
    print("=" * 96)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
