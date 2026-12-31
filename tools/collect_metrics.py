"""Collect first-class metrics CSVs into metrics/ (Sec 16) — AFTER training+evaluation.

Assembles, without re-running inference:
    metrics/training_history.csv      (written live by Trainer; verified here)
    metrics/validation_history.csv    (written live by Trainer; verified here)
    metrics/checkpoint_metrics.csv    (written by tools/evaluate_checkpoints.py; verified)
    metrics/UIEB_metrics_per_image.csv   (copied from evaluation/UIEB/metrics_per_image.csv)
    metrics/UIEB_metrics_summary.csv     (copied from evaluation/UIEB/metrics_summary.csv)
    metrics/EUVP_metrics_per_image.csv   (copied from evaluation/EUVP/metrics_per_image.csv)
    metrics/EUVP_metrics_summary.csv     (copied from evaluation/EUVP/metrics_summary.csv)
    metrics/experiment_matrix.csv        (snapshot of results/experiment_matrix.csv)

Never overwrites previous experiments (operates inside one --experiment_dir only).
Missing sources are reported, not fabricated.

Usage:
    python tools/collect_metrics.py --experiment_dir results/run_A6_improved
"""

import argparse
import csv
import os
import shutil


def _check(path, label):
    ok = os.path.isfile(path)
    print(f"[{'OK' if ok else 'MISSING'}] {label}: {path}")
    return ok


def _copy(src, dst):
    if not os.path.isfile(src):
        print(f"[SKIP] source missing: {src}")
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    with open(dst, newline="", encoding="utf-8") as f:
        n = sum(1 for _ in f) - 1
    print(f"[COPY] {src} -> {dst} ({n} data rows)")
    return True


def main():
    ap = argparse.ArgumentParser(description="Collect metrics CSVs.")
    ap.add_argument("--experiment_dir", required=True)
    args = ap.parse_args()
    exp = args.experiment_dir
    metrics = os.path.join(exp, "metrics")
    os.makedirs(metrics, exist_ok=True)

    _check(os.path.join(metrics, "training_history.csv"), "training_history")
    _check(os.path.join(metrics, "validation_history.csv"), "validation_history")
    _check(os.path.join(metrics, "checkpoint_metrics.csv"), "checkpoint_metrics")

    for ds in ("UIEB", "EUVP"):
        ev = os.path.join(exp, "evaluation", ds)
        _copy(os.path.join(ev, "metrics_per_image.csv"),
              os.path.join(metrics, f"{ds}_metrics_per_image.csv"))
        _copy(os.path.join(ev, "metrics_summary.csv"),
              os.path.join(metrics, f"{ds}_metrics_summary.csv"))

    # Snapshot the global matrix (project root) into the experiment for provenance.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # When run from project root, prefer the relative results/experiment_matrix.csv.
    candidates = [os.path.join("results", "experiment_matrix.csv"),
                  os.path.join(root, "results", "experiment_matrix.csv")]
    for c in candidates:
        if os.path.isfile(c):
            _copy(c, os.path.join(metrics, "experiment_matrix.csv"))
            break
    else:
        print("[SKIP] results/experiment_matrix.csv not found")
    print(f"[Done] metrics dir: {metrics}")


if __name__ == "__main__":
    main()
