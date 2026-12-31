"""
Stage 8 Ablation Result Aggregation and Formatter
Aggregates validation_log.csv, summary.json, and training_log.csv for A0-A6.
"""

import os
import sys
import glob
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from models.dgfa.docdiff import build_model_from_config

def main():
    ablation_defs = [
        ("A0", "SeaDiff Baseline", "A0_SeaDiff", "configs/ablation_A0.yml"),
        ("A1", "+ Degradation Encoder", "A1_Encoder", "configs/ablation_A1.yml"),
        ("A2", "+ Degradation FiLM", "A2_FiLM", "configs/ablation_A2.yml"),
        ("A3", "+ Cross-Attention", "A3_CrossAttention", "configs/ablation_A3.yml"),
        ("A4", "+ Frequency Block", "A4_Frequency", "configs/ablation_A4.yml"),
        ("A5", "+ Depth/Degr Spatial Attn", "A5_DepthAttention", "configs/ablation_A5.yml"),
        ("A6", "+ Gated Skips (Full DGFA)", "A6_FullDGFA", "configs/ablation_A6.yml"),
    ]

    all_results = []
    base_dir = "diagnostics/stage8_ablation"

    for code, name, folder, cfg_file in ablation_defs:
        d = os.path.join(base_dir, folder)
        val_csv = os.path.join(d, "validation_log.csv")
        train_csv = os.path.join(d, "training_log.csv")
        summ_json = os.path.join(d, "summary.json")

        val_rows = []
        if os.path.exists(val_csv):
            with open(val_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                val_rows = list(reader)

        train_rows = []
        if os.path.exists(train_csv):
            with open(train_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                train_rows = list(reader)

        summary = {}
        if os.path.exists(summ_json):
            with open(summ_json, "r", encoding="utf-8") as f:
                summary = json.load(f)

        last_val = val_rows[-1] if val_rows else {}

        model_inst = build_model_from_config(Config(cfg_file))
        param_count = sum(p.numel() for p in model_inst.parameters())
        del model_inst

        model_record = {
            "code": code,
            "name": name,
            "folder": folder,
            "config": cfg_file,
            "parameters": param_count,
            "initial_loss": summary.get("initial_loss", 0.0),
            "final_loss": summary.get("final_loss", 0.0),
            "loss_delta_pct": summary.get("loss_delta_pct", 0.0),
            "avg_grad_norm": summary.get("avg_grad_norm", 0.0),
            "final_grad_norm": summary.get("final_grad_norm", 0.0),
            "runtime_sec": summary.get("total_time_sec", 0.0),
            "psnr": float(last_val.get("psnr", 0.0)),
            "ssim": float(last_val.get("ssim", 0.0)),
            "mse100": float(last_val.get("mse100", 0.0)),
            "uciqe": float(last_val.get("uciqe", 0.0)),
            "uiqm": float(last_val.get("uiqm", 0.0)),
            "group_norms": summary.get("final_group_norms", {}),
            "val_trajectory": val_rows,
            "train_trajectory": train_rows,
        }
        all_results.append(model_record)

    print("=" * 115)
    print("STAGE 8 ABLATION RESULTS SUMMARY (MEASURED UNDER IDENTICAL CONDITIONS)")
    print("=" * 115)
    hdr = f"{'Model':<4} | {'Configuration Name':<26} | {'Params':<10} | {'Loss Delta':<11} | {'PSNR (dB)':<9} | {'SSIM':<7} | {'MSE*100':<8} | {'UCIQE':<6} | {'UIQM':<6} | {'Time (s)':<8}"
    print(hdr)
    print("-" * 115)
    for r in all_results:
        row = (
            f"{r['code']:<4} | {r['name']:<26} | {r['parameters']:<10,d} | "
            f"{r['loss_delta_pct']:>+9.2f}% | {r['psnr']:>9.2f} | {r['ssim']:>7.4f} | "
            f"{r['mse100']:>8.3f} | {r['uciqe']:>6.2f} | {r['uiqm']:>6.2f} | {r['runtime_sec']:>8.2f}"
        )
        print(row)
    print("=" * 115)

    summary_path = os.path.join(base_dir, "ablation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"models": all_results, "steps": 20, "seed": 42}, f, indent=2)

    csv_path = os.path.join(base_dir, "ablation_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model", "Configuration", "Parameters", "InitialLoss", "FinalLoss",
            "LossDeltaPct", "PSNR", "SSIM", "MSE100", "UCIQE", "UIQM", "RuntimeSec"
        ])
        for r in all_results:
            writer.writerow([
                r["code"], r["name"], r["parameters"], r["initial_loss"], r["final_loss"],
                r["loss_delta_pct"], r["psnr"], r["ssim"], r["mse100"], r["uciqe"], r["uiqm"], r["runtime_sec"]
            ])

    print(f"\n[Saved Aggregation Artifacts]:\n - {summary_path}\n - {csv_path}")

if __name__ == "__main__":
    main()
