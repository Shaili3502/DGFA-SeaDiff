"""
Compute Robust Error Statistics and Representative Samples Table
Matches Part 2.3 and Part 2.4:
- UIEB-100 robust error statistics for A6_improved and A7: mean, median, 10% trimmed mean of MSE100, PSNR distribution.
- Four representative samples (865, 837, 923, 909) metrics from per-image CSVs (Table VIII).
"""

import os
import sys
import csv
import json
import numpy as np

def compute_trimmed_mean(arr, trim_fraction=0.10):
    sorted_arr = np.sort(arr)
    n = len(sorted_arr)
    k = int(n * trim_fraction)
    trimmed = sorted_arr[k:n-k] if k > 0 else sorted_arr
    return float(np.mean(trimmed))

def analyze_uieb_stats(model_name, csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    
    psnrs = [float(r["PSNR"]) for r in rows]
    ssims = [float(r["SSIM"]) for r in rows]
    mse100s = [float(r["MSE100"]) for r in rows]
    
    stats = {
        "model": model_name,
        "count": len(rows),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_median": float(np.median(psnrs)),
        "psnr_std": float(np.std(psnrs)),
        "psnr_p25": float(np.percentile(psnrs, 25)),
        "psnr_p75": float(np.percentile(psnrs, 75)),
        "psnr_min": float(np.min(psnrs)),
        "psnr_max": float(np.max(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_median": float(np.median(ssims)),
        "ssim_std": float(np.std(ssims)),
        "mse100_mean": float(np.mean(mse100s)),
        "mse100_median": float(np.median(mse100s)),
        "mse100_trimmed_10": compute_trimmed_mean(mse100s, 0.10),
        "mse100_std": float(np.std(mse100s)),
        "mse100_min": float(np.min(mse100s)),
        "mse100_max": float(np.max(mse100s)),
    }
    return stats, rows

def main():
    out_dir = "paper/new_assets/tables"
    os.makedirs(out_dir, exist_ok=True)

    a6_csv = "results/run_A6_improved/eval_test/UIEB_test100/metrics_per_image.csv"
    a7_csv = "results/run_A7_all_EUVP/eval_test/UIEB_test100/metrics_per_image.csv"

    stats_a6, rows_a6 = analyze_uieb_stats("A6_improved", a6_csv)
    stats_a7, rows_a7 = analyze_uieb_stats("A7_all_EUVP", a7_csv)

    print("=== ROBUST STATS FOR UIEB-100 ===")
    print(f"A6 MSE100: mean={stats_a6['mse100_mean']:.4f}, median={stats_a6['mse100_median']:.4f}, 10% trimmed-mean={stats_a6['mse100_trimmed_10']:.4f}")
    print(f"A6 PSNR: mean={stats_a6['psnr_mean']:.2f}, median={stats_a6['psnr_median']:.2f}, std={stats_a6['psnr_std']:.2f}, IQR=[{stats_a6['psnr_p25']:.2f}, {stats_a6['psnr_p75']:.2f}]")
    print(f"A7 MSE100: mean={stats_a7['mse100_mean']:.4f}, median={stats_a7['mse100_median']:.4f}, 10% trimmed-mean={stats_a7['mse100_trimmed_10']:.4f}")
    print(f"A7 PSNR: mean={stats_a7['psnr_mean']:.2f}, median={stats_a7['psnr_median']:.2f}, std={stats_a7['psnr_std']:.2f}, IQR=[{stats_a7['psnr_p25']:.2f}, {stats_a7['psnr_p75']:.2f}]")

    stats_out = os.path.join(out_dir, "uieb100_robust_stats.json")
    with open(stats_out, "w", encoding="utf-8") as f:
        json.dump({"A6_improved": stats_a6, "A7_all_EUVP": stats_a7}, f, indent=2)

    # Representative samples: 865, 837, 923, 909
    target_stems = ["865", "837", "923", "909"]
    
    # Map by filename stem
    map_a6 = {os.path.splitext(r["filename"])[0]: r for r in rows_a6}
    map_a7 = {os.path.splitext(r["filename"])[0]: r for r in rows_a7}

    sample_rows = []
    for stem in target_stems:
        # Match filename
        k6 = [k for k in map_a6 if stem in k][0]
        k7 = [k for k in map_a7 if stem in k][0]
        r6 = map_a6[k6]
        r7 = map_a7[k7]
        sample_rows.append({
            "sample_id": stem,
            "filename": k6,
            "a6_psnr": float(r6["PSNR"]),
            "a6_ssim": float(r6["SSIM"]),
            "a6_mse100": float(r6["MSE100"]),
            "a7_psnr": float(r7["PSNR"]),
            "a7_ssim": float(r7["SSIM"]),
            "a7_mse100": float(r7["MSE100"]),
        })

    sample_csv = os.path.join(out_dir, "table8_representative_samples.csv")
    with open(sample_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sample_rows)
    print(f"\nSaved representative samples CSV: {sample_csv}")

    sample_tex = os.path.join(out_dir, "table8_representative_samples.tex")
    with open(sample_tex, "w", encoding="utf-8") as f:
        f.write("% Table VIII: Per-Image Metrics for Representative Samples\n")
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{Per-image metrics of four representative UIEB-100 test samples for A6 (headline) and A7 (extended data).}\n")
        f.write("\\label{tab:qualitative_samples}\n")
        f.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
        f.write(" & \\multicolumn{3}{c}{Proposed Framework (A6)} & \\multicolumn{3}{c}{Extended-Data Variant (A7)} \\\\\n")
        f.write("\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n")
        f.write("Sample ID & PSNR (dB) & SSIM & MSE100 & PSNR (dB) & SSIM & MSE100 \\\\\n\\midrule\n")
        for sr in sample_rows:
            f.write(f"Sample {sr['sample_id']} & {sr['a6_psnr']:.2f} & {sr['a6_ssim']:.4f} & {sr['a6_mse100']:.3f} & {sr['a7_psnr']:.2f} & {sr['a7_ssim']:.4f} & {sr['a7_mse100']:.3f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"Saved representative samples LaTeX: {sample_tex}")

if __name__ == "__main__":
    main()
