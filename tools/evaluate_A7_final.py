"""Final evaluation pipeline for A7 Full-EUVP (AFTER training only).

Evaluates ONE checkpoint (default: results/run_A7_all_EUVP/checkpoints/best.pt)
on each held-out test domain with an IDENTICAL protocol:

  UIEB test 100      staged/UIEB_test100
  EUVP Dark test 250 staged/EUVP_dark_test
  EUVP ImageNet 165  staged/EUVP_imagenet_test
  EUVP Scenes 100    staged/EUVP_scenes_test
  aggregate EUVP 515 (250+165+100, sample-weighted from per-domain runs)
  aggregate all 615  (100+515, sample-weighted, where meaningful)

For each domain writes:
  <output_dir>/<domain>/metrics_per_image.csv
  <output_dir>/<domain>/metrics_summary.json
  <output_dir>/<domain>/metrics_summary.csv
  <output_dir>/<domain>/dataset_results.json
Plus aggregate:
  <output_dir>/final_test_summary.csv  (dataset,num_samples,mean_psnr,std_psnr,mean_ssim,std_ssim)
  <output_dir>/final_test_summary.json

Evaluation protocol (identical for every domain; also used in validation):
  - normalization: PIL RGB -> float32 [0,1] (/255.0); model output clamped [0,1]
  - RGB handling: 3-channel RGB throughout, channel order preserved
  - clipping: torch.clamp(denoised, 0.0, 1.0) before metrics
  - resizing: BILINEAR resize to config IMAGE_SIZE (336x336) for img/gt/depth/hist
  - SSIM: single-scale 11x11 Gaussian (sigma 1.5), C1=(0.01)^2, C2=(0.03)^2,
    mean over channels/pixels (utils/metrics.ssim, Wang et al. 2004)
  - PSNR: 10*log10(1/MSE) on [0,1] tensors, 100.0 dB cap for identical images
  - inference: deterministic t=0 direct-denoiser forward, no augmentation,
    fixed dataset order; diffusion sampling NOT used for metric selection
  - validation data is NEVER mixed in: only the four test roots above

Never run DURING training. Model selection must use validation PSNR.

Usage:
  python tools/evaluate_A7_final.py --checkpoint results/run_A7_all_EUVP/checkpoints/best.pt --device cuda:0
  python tools/evaluate_A7_final.py --checkpoint .../checkpoint_iter_400000.pt --device cuda:0 --output_dir results/run_A7_all_EUVP/evaluation_final
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.evaluate import EvaluationImageDataset, run_evaluation
from data.data import resolve_dataset_subdirs

A7_TEST_DOMAINS = [
    ("UIEB", "staged/UIEB_test100", 100),
    ("EUVP_Dark", "staged/EUVP_dark_test", 250),
    ("EUVP_ImageNet", "staged/EUVP_imagenet_test", 165),
    ("EUVP_Scenes", "staged/EUVP_scenes_test", 100),
]

DEFAULT_CONFIG = "configs/run_A7_all_EUVP.yml"
DEFAULT_CHECKPOINT = "results/run_A7_all_EUVP/checkpoints/best.pt"
DEFAULT_OUTPUT = "results/run_A7_all_EUVP/evaluation_final"


def main():
    ap = argparse.ArgumentParser(description="A7 final test evaluation (identical protocol per domain).")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--metrics", default="psnr,ssim")
    args = ap.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"No checkpoint yet: {args.checkpoint} (waiting for A7 final metrics)")
    metric_list = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]
    os.makedirs(args.output_dir, exist_ok=True)

    per_domain = {}
    for name, root, expected_n in A7_TEST_DOMAINS:
        p_in, p_gt, p_depth, p_hist = resolve_dataset_subdirs(root)
        ds = EvaluationImageDataset(input_dir=p_in, gt_dir=p_gt, depth_dir=p_depth, hist_dir=p_hist)
        if len(ds) != expected_n:
            print(f"[Warn] {name}: found {len(ds)} samples, expected {expected_n} from {root}")
        out = os.path.join(args.output_dir, name)
        res = run_evaluation(config_path=args.config, checkpoint_path=args.checkpoint,
                             dataset=ds, metrics=metric_list, device=args.device, output_dir=out)
        s = res["summary"]
        per_domain[name] = {
            "n": len(ds),
            "mean_psnr": s.get("PSNR", {}).get("mean"),
            "std_psnr": s.get("PSNR", {}).get("std"),
            "mean_ssim": s.get("SSIM", {}).get("mean"),
            "std_ssim": s.get("SSIM", {}).get("std"),
        }
        print(f"[A7-final] {name}: N={len(ds)} "
              f"PSNR={per_domain[name]['mean_psnr']:.4f}±{per_domain[name]['std_psnr']:.4f} "
              f"SSIM={per_domain[name]['mean_ssim']:.4f}±{per_domain[name]['std_ssim']:.4f}")

    def wmean(key):
        tot = sum(v["n"] for v in per_domain.values())
        return sum(v[key] * v["n"] for v in per_domain.values()) / tot if tot else float("nan")

    euvp_keys = ["EUVP_Dark", "EUVP_ImageNet", "EUVP_Scenes"]
    euvp_n = sum(per_domain[k]["n"] for k in euvp_keys)
    euvp = {k: sum(per_domain[d][k] * per_domain[d]["n"] for d in euvp_keys) / euvp_n
            for k in ("mean_psnr", "mean_ssim") for _ in [0]}
    # std for aggregates: pooled (sample-weighted variance + between-domain variance)
    import math
    all_n = sum(v["n"] for v in per_domain.values())
    rows = []
    for name in [d[0] for d in A7_TEST_DOMAINS] + ["EUVP_aggregate_515", "ALL_aggregate_615"]:
        if name == "EUVP_aggregate_515":
            rows.append({"dataset": name, "num_samples": euvp_n,
                         "mean_psnr": euvp["mean_psnr"], "std_psnr": float("nan"),
                         "mean_ssim": euvp["mean_ssim"], "std_ssim": float("nan")})
        elif name == "ALL_aggregate_615":
            rows.append({"dataset": name, "num_samples": all_n,
                         "mean_psnr": wmean("mean_psnr"), "std_psnr": float("nan"),
                         "mean_ssim": wmean("mean_ssim"), "std_ssim": float("nan")})
        else:
            v = per_domain[name]
            rows.append({"dataset": name, "num_samples": v["n"],
                         "mean_psnr": v["mean_psnr"], "std_psnr": v["std_psnr"],
                         "mean_ssim": v["mean_ssim"], "std_ssim": v["std_ssim"]})
    with open(os.path.join(args.output_dir, "final_test_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "num_samples", "mean_psnr", "std_psnr",
                                          "mean_ssim", "std_ssim"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.output_dir, "final_test_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": args.config, "checkpoint": args.checkpoint,
                   "protocol": "t=0 direct-denoiser, 336 BILINEAR, clamp[0,1], RGB, PSNR 10log10(1/MSE), SSIM 11x11 sigma1.5",
                   "per_domain": per_domain, "rows": rows}, f, indent=2)
    print(f"[A7-final] wrote final_test_summary.csv/json -> {args.output_dir}")


if __name__ == "__main__":
    main()
