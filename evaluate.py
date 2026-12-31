"""
DGFA-SeaDiff Evaluation and Image Generation Pipeline

Evaluates trained checkpoints (e.g. best_A6_improved.pt or best_A7_all_EUVP.pt)
on test datasets (UIEB, EUVP, U45, etc.) and generates enhanced images.

Computes:
  - PSNR (dB)
  - SSIM (Wang et al. 2004)
  - MSE100 (MSE * 100)
  - UCIQE (Yang & Sowmya 2015)
  - UIQM (Panetta et al. 2016)

Outputs:
  - <output_dir>/enhanced/               (High-quality enhanced images)
  - <output_dir>/metrics_per_image.csv   (Per-image breakdown)
  - <output_dir>/metrics_summary.json    (Mean, std, min, max)
  - <output_dir>/metrics_summary.csv     (Tabular summary)

Usage examples:
  # Evaluate UIEB Test 100 with best A6 model:
  python evaluate.py --config configs/run_A6_improved.yml \
                     --checkpoint checkpoints/best_A6_improved.pt \
                     --val_dir staged/UIEB_test100 \
                     --output_dir results/eval_output/UIEB_test100_A6

  # Evaluate EUVP Scenes Test with best A6 model:
  python evaluate.py --config configs/run_A6_improved.yml \
                     --checkpoint checkpoints/best_A6_improved.pt \
                     --val_dir staged/EUVP_scenes_test \
                     --output_dir results/eval_output/EUVP_scenes_test_A6

  # Evaluate U45 (non-reference) with best model:
  python evaluate.py --config configs/run_A6_improved.yml \
                     --checkpoint checkpoints/best_A6_improved.pt \
                     --val_dir staged/U45_eval \
                     --output_dir results/eval_output/U45_eval_A6

  # Evaluate with A7 Full-EUVP best model:
  python evaluate.py --config configs/run_A7_all_EUVP.yml \
                     --checkpoint checkpoints/best_A7_all_EUVP.pt \
                     --val_dir staged/UIEB_test100 \
                     --output_dir results/eval_output/UIEB_test100_A7
"""

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.inference import run_blind_inference
from models.diffusion.schedule import Schedule
from src.checkpoint import load_checkpoint
from src.config import load_config
from utils.metrics import aggregate_metric_statistics, compute_all_metrics
from data.data import resolve_dataset_subdirs


class EvaluationDataset(torch.utils.data.Dataset):
    """Dataset for evaluation and image generation."""

    def __init__(
        self,
        input_dir: Optional[str] = None,
        gt_dir: Optional[str] = None,
        depth_dir: Optional[str] = None,
        hist_dir: Optional[str] = None,
        image_size: int = 336,
        synthetic: bool = False,
        num_synthetic: int = 4,
    ):
        super().__init__()
        self.samples = []
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        self.is_synthetic = synthetic

        if not synthetic and input_dir and os.path.isdir(input_dir):
            valid_exts = {".png", ".jpg", ".jpeg", ".bmp"}
            files = sorted([f for f in os.listdir(input_dir) if os.path.splitext(f)[1].lower() in valid_exts])
            for fname in files:
                p_in = os.path.join(input_dir, fname)
                p_gt = os.path.join(gt_dir, fname) if (gt_dir and os.path.isdir(gt_dir)) else None
                p_depth = os.path.join(depth_dir, fname) if (depth_dir and os.path.isdir(depth_dir)) else None
                p_hist = os.path.join(hist_dir, fname) if (hist_dir and os.path.isdir(hist_dir)) else None
                self.samples.append((fname, p_in, p_gt, p_depth, p_hist))
        elif synthetic:
            torch.manual_seed(42)
            sz = self.image_size[0]
            for i in range(num_synthetic):
                fname = f"sample_{i+1:03d}.png"
                img = torch.rand(3, sz, sz) * 0.7
                img[0] *= 0.4
                img[1] *= 0.9
                gt = torch.rand(3, sz, sz)
                depth = torch.linspace(0.1, 0.9, steps=sz).view(1, sz, 1).expand(1, sz, sz)
                hist = torch.rand(3, sz, sz)
                self.samples.append((fname, img, gt, depth, hist))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        fname = item[0]

        if self.is_synthetic:
            _, img, gt, depth, hist = item
            return fname, img, gt, depth, hist

        _, p_in, p_gt, p_depth, p_hist = item
        sz = self.image_size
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
    dataset: Optional[EvaluationDataset] = None,
    metrics: Optional[List[str]] = None,
    device: str = "cpu",
    output_dir: str = "results/eval_output",
    tiled: bool = False,
    tile_size: int = 128,
    tile_overlap: int = 32,
    inference_mode: str = "blind_t0",
    ddim_steps: int = 25,
    seed: int = 42,
) -> Dict[str, any]:
    t_start = time.time()
    os.makedirs(output_dir, exist_ok=True)
    enhanced_dir = os.path.join(output_dir, "enhanced")
    os.makedirs(enhanced_dir, exist_ok=True)

    if metrics is None:
        metrics = ["psnr", "ssim", "mse100", "uciqe", "uiqm"]

    cfg = load_config(config_path)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    model_type = getattr(cfg, "MODEL_TYPE", "dgfa").lower()
    model_name = "SeaDiff_A0" if model_type == "seadiff" else "DGFA_SeaDiff"

    print("\n" + "=" * 80)
    print(f"RUNNING EVALUATION & GENERATION: {model_name} on {dev} (tiled={tiled})")
    print(f"Config:     {config_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output:     {output_dir}")
    print(f"Metrics:    {', '.join(m.upper() for m in metrics)}")
    print("=" * 80)

    # 1. Build Model
    network = build_model_from_config(cfg).to(dev)
    network.eval()

    if checkpoint_path and os.path.isfile(checkpoint_path):
        ckpt_info = load_checkpoint(checkpoint_path, network=network, device=str(dev), strict=False)
        it = ckpt_info.get("iteration", 0) if isinstance(ckpt_info, dict) else "N/A"
        bm = ckpt_info.get("best_metric", "N/A") if isinstance(ckpt_info, dict) else "N/A"
        print(f"[Model] Successfully loaded weights from '{checkpoint_path}' (iter {it}, best_metric={bm})")
    else:
        print(f"[Model] WARNING: Checkpoint '{checkpoint_path}' not found! Using initialized random weights.")

    schedule = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
    diffusion = GaussianDiffusion(network.denoiser, cfg.TIMESTEPS, schedule).to(dev)

    if dataset is None:
        dataset = EvaluationDataset(synthetic=True, num_synthetic=4, image_size=cfg.IMAGE_SIZE)

    print(f"[Evaluation] Processing {len(dataset)} items in deterministic order...")

    per_image_results = []
    with torch.no_grad():
        for i in range(len(dataset)):
            fname, img, gt, depth, hist = dataset[i]
            img_b = img.unsqueeze(0).to(dev)
            depth_b = depth.unsqueeze(0).to(dev)
            hist_b = hist.unsqueeze(0).to(dev)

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

            out_img_path = os.path.join(enhanced_dir, fname)
            save_image(enhanced, out_img_path)

            if gt is None:
                non_ref_metrics = [m for m in metrics if m in ("uciqe", "uiqm")]
                scores = compute_all_metrics(enhanced.cpu(), None, metric_names=non_ref_metrics) if non_ref_metrics else {}
                for m in metrics:
                    if m not in non_ref_metrics:
                        scores[m.upper()] = float("nan")
            else:
                scores = compute_all_metrics(enhanced.cpu(), gt.cpu(), metric_names=metrics)
            scores_row = {"filename": fname, **scores}
            per_image_results.append(scores_row)

            if (i + 1) % 10 == 0 or (i + 1) == len(dataset):
                print(f"  Processed [{i+1:3d}/{len(dataset):3d}] -> {fname}")

    csv_path = os.path.join(output_dir, "metrics_per_image.csv")
    metric_cols = [m.upper() for m in metrics]
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename"] + metric_cols)
        writer.writeheader()
        for row in per_image_results:
            writer.writerow(row)

    summary = aggregate_metric_statistics(per_image_results)
    summary_path = os.path.join(output_dir, "metrics_summary.json")
    with open(summary_path, mode="w", encoding="utf-8") as f:
        json.dump({
            "model_name": model_name,
            "config": config_path,
            "checkpoint": checkpoint_path,
            "inference_mode": inference_mode,
            "ddim_steps": ddim_steps if inference_mode.lower() in ("ddim", "dpmsolver", "dpmsolver++") else 1,
            "num_images": len(dataset),
            "summary": summary,
        }, f, indent=2)

    summary_csv_path = os.path.join(output_dir, "metrics_summary.csv")
    with open(summary_csv_path, mode="w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "min", "max", "count"])
        for m in metric_cols:
            st = summary.get(m, {})
            w.writerow([m, st.get("mean", ""), st.get("std", ""), st.get("min", ""), st.get("max", ""), st.get("count", "")])

    elapsed = time.time() - t_start
    print("-" * 80)
    print(f"EVALUATION SUMMARY for {model_name} (N={len(dataset)}, {elapsed:.2f}s):")
    for m in metric_cols:
        st = summary.get(m, {})
        m_mean = st.get("mean", float("nan"))
        m_std = st.get("std", float("nan"))
        m_min = st.get("min", float("nan"))
        m_max = st.get("max", float("nan"))
        print(f"  {m:<8}: Mean = {m_mean:8.4f} +/- {m_std:7.4f} (Min={m_min:7.4f}, Max={m_max:7.4f})")
    print("=" * 80)
    print(f"[Done] Enhanced images saved to: {enhanced_dir}")
    print(f"[Done] Summary JSON:             {summary_path}")
    print(f"[Done] Per-image CSV:            {csv_path}")

    return {
        "model_name": model_name,
        "config": config_path,
        "checkpoint": checkpoint_path,
        "num_images": len(dataset),
        "summary": summary,
        "csv_path": csv_path,
        "json_path": summary_path,
        "enhanced_dir": enhanced_dir,
    }


def main():
    parser = argparse.ArgumentParser(description="DGFA-SeaDiff Evaluation and Image Generation CLI")
    parser.add_argument("--config", type=str, default="configs/run_A6_improved.yml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_A6_improved.pt", help="Path to checkpoint .pt")
    parser.add_argument("--val_dir", type=str, default=None, help="Root folder of dataset (e.g. staged/UIEB_test100)")
    parser.add_argument("--input_dir", type=str, default=None, help="Path to input images directory")
    parser.add_argument("--gt_dir", type=str, default=None, help="Path to ground truth directory")
    parser.add_argument("--depth_dir", type=str, default=None, help="Path to depth maps directory")
    parser.add_argument("--hist_dir", type=str, default=None, help="Path to histogram images directory")
    parser.add_argument("--output_dir", type=str, default="results/eval_output/test_run", help="Output directory")
    parser.add_argument("--metrics", type=str, default="psnr,ssim,mse100,uciqe,uiqm", help="Comma-separated metric names")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (e.g. 'cpu' or 'cuda:0')")
    parser.add_argument("--tiled", action="store_true", default=False, help="Use tiled inference with overlap blending")
    parser.add_argument("--inference_mode", type=str, default="blind_t0", choices=["blind_t0", "ddim"], help="Blind inference mode")
    parser.add_argument("--ddim_steps", type=int, default=25, help="DPM-Solver++/DDIM steps when --inference_mode=ddim")
    parser.add_argument("--seed", type=int, default=42, help="Base seed for deterministic DDIM initial noise")
    parser.add_argument("--synthetic", action="store_true", default=False, help="Run on synthetic data for verification")
    parser.add_argument("--num_samples", type=int, default=4, help="Number of synthetic samples")
    args = parser.parse_args()

    cfg = load_config(args.config)
    img_sz = getattr(cfg, "IMAGE_SIZE", 336)

    p_in = args.input_dir
    p_gt = args.gt_dir
    p_depth = args.depth_dir
    p_hist = args.hist_dir

    if args.val_dir and os.path.isdir(args.val_dir):
        p_in, p_gt, p_depth, p_hist = resolve_dataset_subdirs(args.val_dir)

    dataset = EvaluationDataset(
        input_dir=p_in,
        gt_dir=p_gt,
        depth_dir=p_depth,
        hist_dir=p_hist,
        image_size=img_sz,
        synthetic=args.synthetic or (p_in is None),
        num_synthetic=args.num_samples,
    )

    metric_list = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]

    run_evaluation(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        dataset=dataset,
        metrics=metric_list,
        device=args.device,
        output_dir=args.output_dir,
        tiled=args.tiled,
        inference_mode=args.inference_mode,
        ddim_steps=args.ddim_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
