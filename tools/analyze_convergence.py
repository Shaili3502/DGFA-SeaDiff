"""Early-convergence analysis from validation_history.csv (Sec 22).

Determines, from VALIDATION metrics only (never test):
  - best validation iteration + best validation PSNR/SSIM
  - first iteration reaching 95% / 99% of best validation PSNR
    (fraction computed on the linear PSNR scale relative to the run's
    observed [min, max] range: threshold = min + f*(max-min); reported
    alongside the raw values so the definition is auditable)
  - plateau region (trailing iterations within 1% of best range)
  - whether 400K appears necessary (does the 99% iteration << 400K?)

Reads:  results/<experiment>/metrics/validation_history.csv
Writes: results/<experiment>/analysis/convergence_report.json
        (and prints a human-readable summary)

Usage:
    python tools/analyze_convergence.py --experiment_dir results/run_A6_improved
"""

import argparse
import csv
import json
import os


def _num(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description="Early-convergence analysis.")
    ap.add_argument("--experiment_dir", required=True)
    args = ap.parse_args()

    val_csv = os.path.join(args.experiment_dir, "metrics", "validation_history.csv")
    if not os.path.isfile(val_csv):
        raise SystemExit(f"No validation history: {val_csv} (run training first)")

    with open(val_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    pts = [(int(float(r["iteration"])), _num(r.get("validation_psnr")),
            _num(r.get("validation_ssim"))) for r in rows]
    pts = [(i, p, s) for i, p, s in pts if p is not None]
    if not pts:
        raise SystemExit("No valid validation PSNR points.")

    pts.sort()
    iters = [p[0] for p in pts]
    psnrs = [p[1] for p in pts]
    best_idx = max(range(len(pts)), key=lambda k: psnrs[k])
    best_iter, best_psnr = iters[best_idx], psnrs[best_idx]
    best_ssim = pts[best_idx][2]
    vmin, vmax = min(psnrs), max(psnrs)
    span = vmax - vmin

    def first_reaching(frac):
        if span <= 0:
            return iters[0]
        thr = vmin + frac * span
        for i, p in zip(iters, psnrs):
            if p >= thr:
                return int(i)
        return int(best_iter)

    iter_95 = first_reaching(0.95)
    iter_99 = first_reaching(0.99)
    # Plateau: trailing run of points within 1% of best range.
    plateau_start = int(best_iter)
    if span > 0:
        thr1 = vmax - 0.01 * span
        run = []
        for i, p in zip(iters, psnrs):
            run = run + [i] if p >= thr1 else []
        if run:
            plateau_start = int(run[0])
    report = {
        "n_validation_points": len(pts),
        "iteration_min": int(iters[0]),
        "iteration_max": int(iters[-1]),
        "best_validation_iteration": int(best_iter),
        "best_validation_psnr": float(best_psnr),
        "best_validation_ssim": best_ssim,
        "psnr_min": float(vmin),
        "psnr_max": float(vmax),
        "first_iteration_95pct_of_best_range": int(iter_95),
        "first_iteration_99pct_of_best_range": int(iter_99),
        "plateau_start_iteration": int(plateau_start),
        "definition": "95%/99% thresholds are on the observed validation-PSNR range: "
                      "min + f*(max-min). Plateau = trailing points within 1% of max range.",
        "note": "Validation-only. Test-set peaks (Y/Z) are retrospective and reported "
                "separately via checkpoint_metrics.csv; they are NOT model selection.",
    }
    out_dir = os.path.join(args.experiment_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "convergence_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
