"""
Stage 8 Leave-One-Out Ablation Study from Full DGFA (A6)
Evaluates:
  - A6-minus-GatedSkip (identical to A5)
  - A6-minus-DepthAttention
  - A6-minus-Frequency
  - A6-minus-CrossAttention
  - A6-minus-FiLM
  - A6-minus-Encoder (architectural analysis / fallback)
"""

import os
import sys
import yaml
import json
import csv
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.pilot_train import run_pilot_training
from models.dgfa.docdiff import build_model_from_config
from src.config import Config

def run_leave_one_out():
    base_cfg_path = "configs/ablation_A6.yml"
    with open(base_cfg_path, "r") as f:
        base_dict = yaml.safe_load(f)

    loo_configs = [
        ("A6_minus_GatedSkip", "A6 - Gated Skip (A5)", {"USE_GATED_SKIP": False}),
        ("A6_minus_DepthAttention", "A6 - Depth Attention", {"USE_DEPTH_DEGRADATION_ATTENTION": False}),
        ("A6_minus_Frequency", "A6 - Frequency Block", {"USE_FREQUENCY_BLOCK": False}),
        ("A6_minus_CrossAttention", "A6 - Cross Attention", {"USE_CROSS_ATTENTION": False}),
        ("A6_minus_FiLM", "A6 - Degradation FiLM", {"USE_DEGRADATION_FILM": False}),
    ]

    out_root = "diagnostics/stage8_ablation/leave_one_out"
    os.makedirs(out_root, exist_ok=True)
    temp_cfg_dir = os.path.join(out_root, "configs")
    os.makedirs(temp_cfg_dir, exist_ok=True)

    results = []

    for name, desc, overrides in loo_configs:
        cfg_copy = dict(base_dict)
        cfg_copy.update(overrides)
        tmp_cfg_path = os.path.join(temp_cfg_dir, f"{name}.yml")
        with open(tmp_cfg_path, "w") as f:
            yaml.dump(cfg_copy, f)

        out_dir = os.path.join(out_root, name)
        print(f"\n---> Running Leave-One-Out Variant: {name} ({desc})")
        t0 = time.time()
        res = run_pilot_training(
            config_path=tmp_cfg_path,
            steps=20,
            val_every=5,
            save_every=10,
            batch_size=2,
            image_size=64,
            seed=42,
            output_dir=out_dir,
        )

        model_inst = build_model_from_config(Config(tmp_cfg_path))
        params = sum(p.numel() for p in model_inst.parameters())
        del model_inst

        last_val = res["logger"].val_records[-1] if res.get("logger") and res["logger"].val_records else {}
        summary = res.get("summary", {})

        rec = {
            "variant": name,
            "description": desc,
            "removed_module": list(overrides.keys())[0],
            "parameters": params,
            "runtime_sec": summary.get("total_time_sec", time.time() - t0),
            "final_loss": summary.get("final_loss", 0.0),
            "loss_delta_pct": summary.get("loss_delta_pct", 0.0),
            "psnr": float(last_val.get("psnr", 0.0)),
            "ssim": float(last_val.get("ssim", 0.0)),
            "mse100": float(last_val.get("mse100", 0.0)),
            "uciqe": float(last_val.get("uciqe", 0.0)),
            "uiqm": float(last_val.get("uiqm", 0.0)),
        }
        results.append(rec)

    # Save summary
    out_json = os.path.join(out_root, "leave_one_out_summary.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 95)
    print("LEAVE-ONE-OUT ABLATION EXPERIMENT SUMMARY")
    print("=" * 95)
    print(f"{'Variant':<25} | {'Params':<10} | {'PSNR (dB)':<9} | {'SSIM':<7} | {'MSE*100':<8} | {'UCIQE':<6} | {'UIQM':<6}")
    print("-" * 95)
    for r in results:
        print(f"{r['variant']:<25} | {r['parameters']:<10,d} | {r['psnr']:>9.2f} | {r['ssim']:>7.4f} | {r['mse100']:>8.3f} | {r['uciqe']:>6.2f} | {r['uiqm']:>6.2f}")
    print("=" * 95)

if __name__ == "__main__":
    run_leave_one_out()
