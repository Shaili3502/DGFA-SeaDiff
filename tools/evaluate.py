"""Evaluation CLI and Offline Metrics Pipeline for SeaDiff and DGFA-SeaDiff.

Computes standard image enhancement metrics:
  - PSNR (dB)
  - SSIM (Wang et al. 2004)
  - MSE100 (MSE x 10^2)
  - UCIQE (Yang & Sowmya 2015)
  - UIQM (Panetta et al. 2016)

Outputs:
  - metrics_per_image.csv
  - metrics_summary.json (mean, std, min, max)
  - Enhanced images saved to <output_dir>/enhanced/

Supports:
  - Model / checkpoint selection
  - Ablations A0 through A6
  - Fair side-by-side evaluation (--run_both) with zero DGFA modules in A0
  - Pure synthetic test mode (--synthetic) for fully offline verification

Usage:
  python tools/evaluate.py --synthetic --run_both --output_dir diagnostics/eval_compare
  python tools/evaluate.py --ablation A0 --synthetic --output_dir diagnostics/eval_A0
  python tools/evaluate.py --ablation A6 --synthetic --output_dir diagnostics/eval_A6
  python tools/evaluate.py --config configs/ablation_A6.yml --input_dir data/test/input --gt_dir data/test/gt
"""

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.inference import run_blind_inference
from models.diffusion.schedule import Schedule
from src.checkpoint import load_checkpoint
from src.config import load_config
from utils.metrics import aggregate_metric_statistics, compute_all_metrics


class EvaluationImageDataset(torch.utils.data.Dataset):
    """Deterministic dataset for evaluation from disk or synthetic generation."""

    def __init__(
        self,
        input_dir: Optional[str] = None,
        gt_dir: Optional[str] = None,
        depth_dir: Optional[str] = None,
        hist_dir: Optional[str] = None,
        num_synthetic: int = 8,
        image_size: int = 64,
        seed: int = 42,
    ):
        super().__init__()
        self.samples = []
        self.image_size = image_size

        if input_dir and os.path.isdir(input_dir):
            valid_exts = {".png", ".jpg", ".jpeg", ".bmp"}
            # Sort files to ensure deterministic, reproducible evaluation ordering
            files = sorted([f for f in os.listdir(input_dir) if os.path.splitext(f)[1].lower() in valid_exts])
            for fname in files:
                p_in = os.path.join(input_dir, fname)
                p_gt = os.path.join(gt_dir, fname) if (gt_dir and os.path.isdir(gt_dir)) else None
                p_depth = os.path.join(depth_dir, fname) if (depth_dir and os.path.isdir(depth_dir)) else None
                p_hist = os.path.join(hist_dir, fname) if (hist_dir and os.path.isdir(hist_dir)) else None
                self.samples.append((fname, p_in, p_gt, p_depth, p_hist))
            self.is_synthetic = False
        else:
            # Deterministic synthetic evaluation set
            self.is_synthetic = True
            torch.manual_seed(seed)
            for i in range(num_synthetic):
                fname = f"eval_sample_{i+1:03d}.png"
                img = torch.rand(3, image_size, image_size) * 0.7
                img[0] *= 0.4  # underwater attenuation
                img[1] *= 0.9
                gt = torch.rand(3, image_size, image_size)
                depth = torch.linspace(0.1, 0.9, steps=image_size).view(1, image_size, 1).expand(1, image_size, image_size)
                hist = torch.rand(3, image_size, image_size)
                self.samples.append((fname, img, gt, depth, hist))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        fname = item[0]

        if self.is_synthetic:
            _, img, gt, depth, hist = item
            return fname, img, gt, depth, hist

        # Load from disk resized to eval resolution (training uses 336x336;
        # priors on disk are precomputed at 336 while inputs are native size).
        _, p_in, p_gt, p_depth, p_hist = item
        sz = (self.image_size, self.image_size) if isinstance(self.image_size, int) else tuple(self.image_size)
        img = torch.from_numpy(np.array(Image.open(p_in).convert("RGB").resize(sz, Image.BILINEAR))).permute(2, 0, 1).float() / 255.0
        has_gt = bool(p_gt and os.path.isfile(p_gt))
        gt = (
            torch.from_numpy(np.array(Image.open(p_gt).convert("RGB").resize(sz, Image.BILINEAR))).permute(2, 0, 1).float() / 255.0
            if has_gt
            else None
        )
        depth = (
            torch.from_numpy(np.array(Image.open(p_depth).convert("L").resize(sz, Image.BILINEAR))).unsqueeze(0).float() / 255.0
            if p_depth and os.path.isfile(p_depth)
            else torch.zeros(1, sz[0], sz[1])
        )
        hist = (
            torch.from_numpy(np.array(Image.open(p_hist).convert("RGB").resize(sz, Image.BILINEAR))).permute(2, 0, 1).float() / 255.0
            if p_hist and os.path.isfile(p_hist)
            else img.clone()
        )
        return fname, img, gt, depth, hist


def run_evaluation(
    config_path: str,
    checkpoint_path: Optional[str] = None,
    dataset: Optional[EvaluationImageDataset] = None,
    metrics: Optional[List[str]] = None,
    device: str = "cpu",
    output_dir: str = "diagnostics/evaluation",
    tiled: bool = False,
    tile_size: int = 128,
    tile_overlap: int = 32,
    inference_mode: str = "blind_t0",
    ddim_steps: int = 25,
    seed: int = 42,
) -> Dict[str, any]:
    """Execute evaluation over dataset and generate CSV/JSON metrics."""
    t_start = time.time()
    os.makedirs(output_dir, exist_ok=True)
    enhanced_dir = os.path.join(output_dir, "enhanced")
    os.makedirs(enhanced_dir, exist_ok=True)

    if metrics is None:
        metrics = ["psnr", "ssim", "mse100", "uciqe", "uiqm"]

    cfg = load_config(config_path)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    model_type = getattr(cfg, "MODEL_TYPE", "dgfa").lower()
    is_seadiff = (model_type == "seadiff")
    model_name = "SeaDiff_A0" if is_seadiff else "DGFA_SeaDiff_A6"

    print("\n" + "=" * 80)
    print(f"RUNNING EVALUATION: {model_name} on {dev} (tiled={tiled})")
    print(f"Config: {config_path}")
    print(f"Metrics: {', '.join(m.upper() for m in metrics)}")
    print("=" * 80)

    # 1. Build Model
    network = build_model_from_config(cfg).to(dev)
    network.eval()

    # Verify A0 isolation
    if is_seadiff:
        assert not hasattr(network, "degr_encoder"), "A0 model must not have degradation encoder!"
        assert not hasattr(network.denoiser, "enc_films"), "A0 model must not have FiLM layers!"

    # Load checkpoint if provided
    ckpt_info = None
    if checkpoint_path and os.path.isfile(checkpoint_path):
        ckpt_info = load_checkpoint(checkpoint_path, network=network, device=str(dev), strict=False)
        print(f"[Model] Loaded weights from '{checkpoint_path}' (iteration {ckpt_info.get('iteration', 0)})")
    else:
        print("[Model] Using initialized model weights (no checkpoint path specified)")

    schedule = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
    diffusion = GaussianDiffusion(network.denoiser, cfg.TIMESTEPS, schedule).to(dev)

    # 2. Prepare Dataset
    if dataset is None:
        dataset = EvaluationImageDataset(num_synthetic=8, image_size=64)
    else:
        # Disk samples load at native resolution; match training resolution
        # (paper: 336x336) so img/gt/depth/hist tensors align in compute_priors.
        try:
            if not getattr(dataset, "is_synthetic", True):
                cfg_sz = getattr(cfg, "IMAGE_SIZE", 336)
                dataset.image_size = tuple(cfg_sz) if isinstance(cfg_sz, (list, tuple)) else (cfg_sz, cfg_sz)
        except Exception:
            pass

    print(f"[Evaluation] Processing {len(dataset)} items in deterministic order...")

    # 3. Evaluation Loop
    per_image_results = []

    with torch.no_grad():
        for i in range(len(dataset)):
            fname, img, gt, depth, hist = dataset[i]
            img_b = img.unsqueeze(0).to(dev)
            depth_b = depth.unsqueeze(0).to(dev)
            hist_b = hist.unsqueeze(0).to(dev)

            # Strictly blind inference (never passes GT into x_t)
            t_zero = torch.zeros(1, dtype=torch.long, device=dev)
            if tiled:
                from src.tiling import tiled_inference
                enhanced = tiled_inference(
                    network, img_b, hist_b, depth_b,
                    diffusion=diffusion,
                    tile_size=tile_size,
                    overlap=tile_overlap,
                    t_step=t_zero,
                )[0]
            else:
                enhanced = run_blind_inference(
                    network,
                    schedule,
                    img_b,
                    hist_b,
                    depth_b,
                    mode=inference_mode,
                    ddim_steps=ddim_steps,
                    seed=seed + i,
                    use_fast_A=True,
                )[0]

            # Save enhanced image
            out_img_path = os.path.join(enhanced_dir, fname)
            save_image(enhanced, out_img_path)

            # Compute requested metrics
            if gt is None:
                # Non-reference dataset mode (e.g. U45)
                non_ref_metrics = [m for m in metrics if m in ("uciqe", "uiqm")]
                scores = compute_all_metrics(enhanced.cpu(), None, metric_names=non_ref_metrics) if non_ref_metrics else {}
                for m in metrics:
                    if m not in non_ref_metrics:
                        scores[m.upper()] = float("nan")
            else:
                scores = compute_all_metrics(enhanced.cpu(), gt.cpu(), metric_names=metrics)
            scores_row = {"filename": fname, **scores}
            per_image_results.append(scores_row)

    # 4. Export CSV
    csv_path = os.path.join(output_dir, "metrics_per_image.csv")
    metric_cols = [m.upper() for m in metrics]
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename"] + metric_cols)
        writer.writeheader()
        for row in per_image_results:
            writer.writerow(row)
    print(f"[Export] Saved per-image CSV metrics to: {csv_path}")

    # 5. Aggregate Summary
    summary = aggregate_metric_statistics(per_image_results)
    summary_path = os.path.join(output_dir, "metrics_summary.json")
    with open(summary_path, mode="w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": model_name,
                "config": config_path,
                "checkpoint": checkpoint_path,
                "inference_mode": inference_mode,
                "ddim_steps": ddim_steps if inference_mode.lower() in ("ddim", "dpmsolver", "dpmsolver++") else 1,
                "num_images": len(dataset),
                "summary": summary,
            },
            f,
            indent=2,
        )
    print(f"[Export] Saved summary JSON to: {summary_path}")

    # 6. Dataset-level summary CSV + JSON (Phase 5 contract, additive).
    # Never replaces metrics_per_image.csv / metrics_summary.json.
    def _stat(metric_key):
        s = summary.get(metric_key, {})
        return (s.get("mean"), s.get("std"), s.get("min"), s.get("max"),
                s.get("count", len(dataset)))

    psnr_mean, psnr_std, psnr_min, psnr_max, _ = _stat("PSNR")
    ssim_mean, ssim_std, ssim_min, ssim_max, _ = _stat("SSIM")
    dataset_name = os.path.basename(os.path.normpath(output_dir))
    summary_csv_path = os.path.join(output_dir, "metrics_summary.csv")
    with open(summary_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "num_samples", "mean_psnr", "std_psnr",
            "mean_ssim", "std_ssim", "min_psnr", "max_psnr",
        ])
        writer.writeheader()
        writer.writerow({
            "dataset": dataset_name,
            "num_samples": len(dataset),
            "mean_psnr": psnr_mean, "std_psnr": psnr_std,
            "mean_ssim": ssim_mean, "std_ssim": ssim_std,
            "min_psnr": psnr_min, "max_psnr": psnr_max,
        })
    print(f"[Export] Saved dataset summary CSV to: {summary_csv_path}")
    dataset_json_path = os.path.join(output_dir, "dataset_results.json")
    with open(dataset_json_path, mode="w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset_name,
                "model_name": model_name,
                "config": config_path,
                "checkpoint": checkpoint_path,
                "num_samples": len(dataset),
                "mean_psnr": psnr_mean, "std_psnr": psnr_std,
                "mean_ssim": ssim_mean, "std_ssim": ssim_std,
                "min_psnr": psnr_min, "max_psnr": psnr_max,
                "full_summary": summary,
            },
            f,
            indent=2,
        )
    print(f"[Export] Saved dataset results JSON to: {dataset_json_path}")

    elapsed = time.time() - t_start
    print("-" * 80)
    print(f"EVALUATION SUMMARY for {model_name} (N={len(dataset)}, {elapsed:.2f}s):")
    for m, stats in summary.items():
        print(f"  {m:<8}: Mean = {stats['mean']:7.4f} +/- {stats['std']:7.4f} (Min={stats['min']:7.4f}, Max={stats['max']:7.4f})")
    print("=" * 80)

    return {
        "model_name": model_name,
        "config": config_path,
        "checkpoint": checkpoint_path,
        "num_images": len(dataset),
        "per_image": per_image_results,
        "summary": summary,
        "csv_path": csv_path,
        "json_path": summary_path,
        "summary_csv_path": summary_csv_path,
        "dataset_json_path": dataset_json_path,
        "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluation and Metrics Pipeline for SeaDiff / DGFA-SeaDiff.")
    parser.add_argument("--config", type=str, default="configs/ablation/A6_full_dgfa.yml", help="Path to config")
    parser.add_argument("--ablation", type=str, default=None, help="Shortcut: A0, A1, ..., A6")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--input_dir", type=str, default=None, help="Directory containing test input images")
    parser.add_argument("--gt_dir", "--label_dir", dest="gt_dir", type=str, default=None,
                        help="Directory containing test ground truth / label images (accepts --gt_dir or official --label_dir)")
    parser.add_argument("--depth_dir", type=str, default=None, help="Directory containing depth maps")
    parser.add_argument("--hist_dir", "--histo_dir", dest="hist_dir", type=str, default=None,
                        help="Directory containing histogram images (accepts --hist_dir or official --histo_dir)")
    parser.add_argument("--val_dir", "--data_root", dest="val_dir", type=str, default=None,
                        help="Dataset split root (e.g. datasets/UIEB/val or datasets/U45) to auto-resolve subdirectories")
    parser.add_argument("--output_dir", type=str, default="diagnostics/evaluation", help="Output directory")
    parser.add_argument("--metrics", type=str, default="psnr,ssim,mse100,uciqe,uiqm", help="Comma-separated metrics")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:0)")
    parser.add_argument("--synthetic", action="store_true", default=False, help="Force synthetic test dataset")
    parser.add_argument("--num_samples", type=int, default=8, help="Number of synthetic samples if using synthetic")
    parser.add_argument("--run_both", action="store_true", help="Run fair comparative evaluation on both A0 and A6")
    parser.add_argument("--tiled", action="store_true", default=False, help="Use native tiled inference with overlap blending")
    parser.add_argument("--tile_size", type=int, default=128, help="Tile size S for tiled inference (default 128)")
    parser.add_argument("--tile_overlap", type=int, default=32, help="Overlap margin O for tiled inference (default 32)")
    parser.add_argument("--inference_mode", type=str, default="blind_t0", choices=["blind_t0", "ddim"], help="Blind inference mode")
    parser.add_argument("--ddim_steps", type=int, default=25, help="DPM-Solver++/DDIM steps when --inference_mode=ddim")
    parser.add_argument("--seed", type=int, default=42, help="Base seed for deterministic DDIM initial noise")
    args = parser.parse_args()

    # Auto-resolve paths if val_dir is given
    if args.val_dir and os.path.isdir(args.val_dir):
        from data.data import resolve_dataset_subdirs
        p_in, p_gt, p_depth, p_hist = resolve_dataset_subdirs(args.val_dir)
        args.input_dir = args.input_dir or p_in
        if os.path.isdir(p_gt):
            args.gt_dir = args.gt_dir or p_gt
        args.depth_dir = args.depth_dir or p_depth
        args.hist_dir = args.hist_dir or p_hist

    metric_list = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]

    # Construct shared dataset
    if args.synthetic or not (args.input_dir and os.path.isdir(args.input_dir)):
        print(f"[Dataset] Using deterministic synthetic evaluation dataset ({args.num_samples} samples)")
        eval_dataset = EvaluationImageDataset(num_synthetic=args.num_samples, image_size=64)
    else:
        eval_dataset = EvaluationImageDataset(
            input_dir=args.input_dir,
            gt_dir=args.gt_dir,
            depth_dir=args.depth_dir,
            hist_dir=args.hist_dir,
        )

    if args.run_both:
        print("\n[EVALUATION SUITE] Running fair comparative evaluation for A0 and A6 on identical images...")
        out_a0 = os.path.join(args.output_dir, "A0_SeaDiff")
        out_a6 = os.path.join(args.output_dir, "A6_DGFA")

        res_a0 = run_evaluation("configs/ablation/A0_seadiff_baseline.yml", dataset=eval_dataset, metrics=metric_list, device=args.device, output_dir=out_a0, tiled=args.tiled, tile_size=args.tile_size, tile_overlap=args.tile_overlap)
        res_a6 = run_evaluation("configs/ablation/A6_full_dgfa.yml", dataset=eval_dataset, metrics=metric_list, device=args.device, output_dir=out_a6, tiled=args.tiled, tile_size=args.tile_size, tile_overlap=args.tile_overlap)

        print("\n" + "=" * 96)
        print("FAIR COMPARATIVE EVALUATION RESULTS (IDENTICAL INPUTS & GROUND TRUTH)")
        print("=" * 96)
        header = f"{'Metric':<10} | {'A0 (SeaDiff Baseline)':<32} | {'A6 (Full DGFA)':<32}"
        print(header)
        print("-" * 96)
        for m in [x.upper() for x in metric_list]:
            s0 = res_a0["summary"].get(m, {})
            s6 = res_a6["summary"].get(m, {})
            str0 = f"{s0.get('mean', 0.0):.4f} +/- {s0.get('std', 0.0):.4f}"
            str6 = f"{s6.get('mean', 0.0):.4f} +/- {s6.get('std', 0.0):.4f}"
            print(f"{m:<10} | {str0:<32} | {str6:<32}")
        print("=" * 96)
        print("NOTE: Untrained / pre-experimental weights; results verify pipeline integrity without claiming superiority.")
    else:
        config_path = args.config
        if args.ablation is not None:
            abl_map = {
                "A0": "configs/ablation/A0_seadiff_baseline.yml",
                "A1": "configs/ablation/A1_plus_dpe.yml",
                "A2": "configs/ablation/A2_plus_dpe_film.yml",
                "A3": "configs/ablation/A3_plus_dpe_film_crossattn.yml",
                "A4": "configs/ablation/A4_plus_dpe_film_crossattn_freq.yml",
                "A5": "configs/ablation/A5_plus_dpe_film_crossattn_freq_spatialattn.yml",
                "A6": "configs/ablation/A6_full_dgfa.yml",
            }
            config_path = abl_map.get(args.ablation.upper(), args.ablation)

        run_evaluation(
            config_path=config_path,
            checkpoint_path=args.checkpoint,
            dataset=eval_dataset,
            metrics=metric_list,
            device=args.device,
            output_dir=args.output_dir,
            tiled=args.tiled,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            inference_mode=args.inference_mode,
            ddim_steps=args.ddim_steps,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
