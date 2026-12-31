"""
Compute Unprocessed Input Baseline Metrics (Optimized)
Computes PSNR, SSIM, MSE100 between raw input images and ground-truth references
for UIEB-100, EUVP-515, and EUVP subsets (Dark, ImageNet, Scenes).
Uses exact metrics pipeline in utils/metrics.py at 336x336 bilinear resolution.
"""

import os
import sys
import csv
import torch
import numpy as np
from PIL import Image

# Crucial optimization: limit OpenMP threads to prevent lock thrashing on 336x336 convs
torch.set_num_threads(4)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.metrics import compute_all_metrics

def evaluate_folder(name, input_dir, label_dir, sz=(336, 336)):
    print(f"\nEvaluating unprocessed input: {name}...", flush=True)
    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    
    per_image = []
    for i, fname in enumerate(files):
        p_in = os.path.join(input_dir, fname)
        p_gt = os.path.join(label_dir, fname)
        if not os.path.exists(p_gt):
            continue

        im_in = Image.open(p_in).convert("RGB").resize(sz, Image.BILINEAR)
        im_gt = Image.open(p_gt).convert("RGB").resize(sz, Image.BILINEAR)

        t_in = torch.from_numpy(np.array(im_in)).permute(2, 0, 1).float() / 255.0
        t_gt = torch.from_numpy(np.array(im_gt)).permute(2, 0, 1).float() / 255.0

        scores = compute_all_metrics(t_in, t_gt, metric_names=["psnr", "ssim", "mse100"])
        per_image.append({"filename": fname, **scores})
        if (i + 1) % 50 == 0 or (i + 1) == len(files):
            print(f"  [{name}] {i+1}/{len(files)} processed", flush=True)

    return per_image

def summarize(name, rows):
    psnrs = [r["PSNR"] for r in rows]
    ssims = [r["SSIM"] for r in rows]
    mse100s = [r["MSE100"] for r in rows]
    res = {
        "dataset": name,
        "count": len(rows),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_std": float(np.std(ssims)),
        "mse100_mean": float(np.mean(mse100s)),
        "mse100_std": float(np.std(mse100s)),
        "mse100_median": float(np.median(mse100s)),
    }
    print(f"[{name}] N={len(rows)} | PSNR={res['psnr_mean']:.4f} +/- {res['psnr_std']:.4f} | "
          f"SSIM={res['ssim_mean']:.4f} +/- {res['ssim_std']:.4f} | MSE100={res['mse100_mean']:.4f}", flush=True)
    return res

def main():
    uieb_rows = evaluate_folder("UIEB_test100", "staged/UIEB_test100/input", "staged/UIEB_test100/label")
    euvp_rows = evaluate_folder("EUVP_test515", "staged/EUVP_test515/input", "staged/EUVP_test515/label")

    dark_rows = [r for r in euvp_rows if r["filename"].startswith("dark_")]
    imgnet_rows = [r for r in euvp_rows if r["filename"].startswith("imgnet_")]
    scenes_rows = [r for r in euvp_rows if r["filename"].startswith("scenes_")]

    summary = [
        summarize("UIEB_test100", uieb_rows),
        summarize("EUVP_test515", euvp_rows),
        summarize("EUVP_dark_test", dark_rows),
        summarize("EUVP_imagenet_test", imgnet_rows),
        summarize("EUVP_scenes_test", scenes_rows),
    ]

    out_csv = "results/input_unprocessed_metrics.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nSaved unprocessed input baseline summary: {out_csv}", flush=True)

if __name__ == "__main__":
    main()
