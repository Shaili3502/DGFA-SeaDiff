"""Retrospective checkpoint sweep (Phase 6) — AFTER training only.

Evaluates every permanent checkpoint_iter_XXXXXX.pt on held-out test sets
(UIEB + EUVP, separately) and appends one row per (checkpoint, dataset) to:

    results/<experiment>/metrics/checkpoint_metrics.csv

Columns: iteration, checkpoint_path, dataset, mean_psnr, std_psnr,
         mean_ssim, std_ssim, num_samples

SCIENTIFIC RULE: test curves are for retrospective analysis ONLY.
Official model selection must use validation PSNR (validation_history.csv).
Never run this DURING training.

Usage:
    python tools/evaluate_checkpoints.py --config configs/run_A6_balanced.yml \\
        --experiment_dir results/run_A6_balanced --device cuda:0
"""

import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.evaluate import EvaluationImageDataset, run_evaluation
from data.data import resolve_dataset_subdirs

CHECKPOINT_METRICS_COLUMNS = [
    "iteration", "checkpoint_path", "dataset",
    "mean_psnr", "std_psnr", "mean_ssim", "std_ssim", "num_samples",
]

NUMBERED_RE = re.compile(r"checkpoint_iter_(\d+)\.pt$")


def numbered_checkpoints(checkpoint_dir):
    found = []
    if not os.path.isdir(checkpoint_dir):
        return found
    for fname in sorted(os.listdir(checkpoint_dir)):
        m = NUMBERED_RE.match(fname)
        if m:
            found.append((int(m.group(1)), os.path.join(checkpoint_dir, fname)))
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description="Retrospective checkpoint sweep.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--experiment_dir", type=str, required=True,
                        help="e.g. results/run_A6_balanced")
    parser.add_argument("--uieb_root", type=str, default="staged/UIEB_test100")
    parser.add_argument("--euvp_root", type=str, default="staged/EUVP_test515")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--metrics", type=str, default="psnr,ssim")
    args = parser.parse_args()

    ckpt_dir = os.path.join(args.experiment_dir, "checkpoints")
    checkpoints = numbered_checkpoints(ckpt_dir)
    if not checkpoints:
        raise SystemExit(f"No numbered checkpoints in {ckpt_dir}")
    print(f"[Sweep] Found {len(checkpoints)} numbered checkpoints.")

    datasets = {}
    for name, root in (("UIEB", args.uieb_root), ("EUVP", args.euvp_root)):
        p_in, p_gt, p_depth, p_hist = resolve_dataset_subdirs(root)
        datasets[name] = EvaluationImageDataset(
            input_dir=p_in, gt_dir=p_gt, depth_dir=p_depth, hist_dir=p_hist)
        print(f"[Sweep] {name}: {len(datasets[name])} samples from {root}")

    metric_list = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]
    out_csv = os.path.join(args.experiment_dir, "metrics", "checkpoint_metrics.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    is_new = not os.path.isfile(out_csv)
    done = set()
    if not is_new:
        with open(out_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((int(row["iteration"]), row["dataset"]))

    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_METRICS_COLUMNS)
        if is_new:
            writer.writeheader()
        for iteration, ckpt_path in checkpoints:
            for ds_name, ds in datasets.items():
                if (iteration, ds_name) in done:
                    print(f"[Sweep] skip iter={iteration} {ds_name} (already recorded)")
                    continue
                out_dir = os.path.join(
                    args.experiment_dir, "evaluation",
                    f"ckpt_{iteration:06d}_{ds_name}")
                res = run_evaluation(
                    config_path=args.config, checkpoint_path=ckpt_path,
                    dataset=ds, metrics=metric_list,
                    device=args.device, output_dir=out_dir)
                s = res["summary"]
                writer.writerow({
                    "iteration": iteration,
                    "checkpoint_path": ckpt_path,
                    "dataset": ds_name,
                    "mean_psnr": s.get("PSNR", {}).get("mean"),
                    "std_psnr": s.get("PSNR", {}).get("std"),
                    "mean_ssim": s.get("SSIM", {}).get("mean"),
                    "std_ssim": s.get("SSIM", {}).get("std"),
                    "num_samples": len(ds),
                })
                f.flush()
                print(f"[Sweep] recorded iter={iteration} {ds_name}")
    print(f"[Sweep] checkpoint_metrics.csv -> {out_csv}")


if __name__ == "__main__":
    main()
