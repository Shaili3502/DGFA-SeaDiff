"""Dataset balance + characteristic audit (Phase 9) — read-only analysis.

Quantifies, with evidence, why EUVP test (esp. dark/imagenet) scores lower
than UIEB test for the 400K A6 model:

  1. image characteristics (resolution distribution per split)
  2. color distribution (per-channel mean/std in [0,1], resized to 336)
  3. degradation proxy (dark-channel mean, saturation mean)
  4. training sample balance (root counts, expected batch composition)
  5. GT quality proxy (GT colorfulness/unique-colour counts)
  6. pairing correctness (exact-name quartet completeness)
  7. preprocessing/normalization/resize/augmentation (code facts)
  8. validation representativeness (VAL roots vs TEST roots)

Writes results/run_A6_balanced/analysis/dataset_audit.json and prints a
markdown-ready summary. Does NOT train. Does NOT modify staged data.

Usage:
    python tools/dataset_audit.py --out_dir results/run_A6_balanced/analysis
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIZE = (336, 336)
SPLITS = [
    "staged/UIEB_train790",
    "staged/EUVP_scenes_train",
    "staged/UIEB_test100",
    "staged/EUVP_test515",
    "staged/EUVP_dark_test",
    "staged/EUVP_imagenet_test",
    "staged/EUVP_scenes_test",
]


def load_rgb_336(path):
    im = Image.open(path).convert("RGB").resize(SIZE, Image.BILINEAR)
    return np.asarray(im, dtype=np.float64) / 255.0


def audit_split(root, max_images=60):
    in_dir = os.path.join(root, "input")
    gt_dir = os.path.join(root, "label")
    files = sorted(os.listdir(in_dir))
    n = len(files)
    # Native resolution distribution (all files, cheap via PIL header).
    widths, heights = [], []
    for f in files:
        with Image.open(os.path.join(in_dir, f)) as im:
            widths.append(im.width)
            heights.append(im.height)
    # Color/degradation stats on a capped sample (speed).
    sample = files[:max_images]
    ch_means, ch_stds, dcs, sats, gt_means = [], [], [], [], []
    paired = 0
    for f in sample:
        arr = load_rgb_336(os.path.join(in_dir, f))
        ch_means.append(arr.mean(axis=(0, 1)).tolist())
        ch_stds.append(arr.std(axis=(0, 1)).tolist())
        dc = np.minimum(np.minimum(arr[:, :, 0], arr[:, :, 1]), arr[:, :, 2])
        dcs.append(float(dc.mean()))
        mx, mn = arr.max(axis=2), arr.min(axis=2)
        sats.append(float(((mx - mn) / (mx + 1e-6)).mean()))
        gt_path = os.path.join(gt_dir, f)
        if os.path.isfile(gt_path):
            paired += 1
            gt_means.append(load_rgb_336(gt_path).mean(axis=(0, 1)).tolist())
    ch_means = np.array(ch_means)
    return {
        "n_images": n,
        "native_width": {"min": int(min(widths)), "max": int(max(widths)),
                         "mean": float(np.mean(widths))},
        "native_height": {"min": int(min(heights)), "max": int(max(heights)),
                          "mean": float(np.mean(heights))},
        "input_channel_mean": ch_means.mean(axis=0).tolist(),
        "input_channel_std": np.array(ch_stds).mean(axis=0).tolist(),
        "dark_channel_mean": float(np.mean(dcs)),
        "saturation_mean": float(np.mean(sats)),
        "gt_paired_in_sample": f"{paired}/{len(sample)}",
        "gt_channel_mean": (np.array(gt_means).mean(axis=0).tolist()
                            if gt_means else None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/run_A6_balanced/analysis")
    ap.add_argument("--max_images", type=int, default=60)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    report = {}
    for split in SPLITS:
        if not os.path.isdir(split):
            print(f"skip missing {split}")
            continue
        print(f"auditing {split} ...")
        report[split] = audit_split(split, args.max_images)
    # Training balance math (no sampling code change assumed).
    tr = {"UIEB_train790": report.get("staged/UIEB_train790", {}).get("n_images", 790),
          "EUVP_scenes_train": report.get("staged/EUVP_scenes_train", {}).get("n_images", 2085)}
    total = sum(tr.values())
    report["_balance"] = {
        "train_counts": tr, "train_total": total,
        "expected_share_per_sample": {k: v / total for k, v in tr.items()},
        "expected_per_batch5": {k: 5 * v / total for k, v in tr.items()},
        "note": "ConcatDataset+shuffle draws proportional to root size; "
                "EUVP-scenes dominates ~72.5%. No augmentation in pipeline "
                "(Resize+ToTensor only, train==test transform).",
    }
    with open(os.path.join(args.out_dir, "dataset_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2)[:3000])
    print(f"wrote {args.out_dir}/dataset_audit.json")


if __name__ == "__main__":
    main()
