"""
Generate results/stage8_ablation.csv containing complete Stage 8 ablation metrics:
- Both Final (step 20) and Best validation metrics
- Training, Reconstruction, and Perceptual loss
- Pre-clip gradient norms and learning rate
- Parameter counts, overhead %, runtime
- Absolute values and relative step-by-step improvements
"""

import os
import sys
import json
import csv

def generate_csv():
    summ_path = "diagnostics/stage8_ablation/ablation_summary.json"
    with open(summ_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    models = data["models"]
    out_csv = "results/stage8_ablation.csv"

    fieldnames = [
        "Model_ID",
        "Configuration_Name",
        "Parameters",
        "Param_Overhead_Pct_vs_A0",
        "Runtime_Seconds",
        "Runtime_Overhead_Pct_vs_A0",
        "Initial_Total_Loss",
        "Final_Total_Loss",
        "Final_Rec_Loss",
        "Final_Perc_Loss",
        "Loss_Reduction_Pct",
        "Final_Grad_Norm",
        "Final_LR",
        "Final_PSNR_dB",
        "Final_SSIM",
        "Final_MSE100",
        "Final_UCIQE",
        "Final_UIQM",
        "Best_PSNR_dB",
        "Best_PSNR_Step",
        "Best_SSIM",
        "Best_SSIM_Step",
        "Best_UIQM",
        "Best_UIQM_Step",
        "Delta_PSNR_vs_Prev_Ablation",
        "Delta_SSIM_vs_Prev_Ablation",
        "Total_PSNR_Gain_vs_A0",
        "Total_SSIM_Relative_Gain_vs_A0",
    ]

    rows = []
    prev_psnr = None
    prev_ssim = None
    a0_psnr = None
    a0_ssim = None

    for idx, m in enumerate(models):
        code = m["code"]
        name = m["name"]
        params = int(m["parameters"])
        t_sec = float(m["runtime_sec"])
        init_loss = float(m["initial_loss"])
        final_loss = float(m["final_loss"])
        loss_delta = float(m["loss_delta_pct"])

        # Extract last train record
        train_traj = m.get("train_trajectory", [])
        last_train = train_traj[-1] if train_traj else {}
        final_rec = float(last_train.get("rec_loss", final_loss))
        final_perc = float(last_train.get("perceptual_loss", 0.0))
        final_grad = float(last_train.get("total_grad_norm", m.get("final_grad_norm", 0.0)))
        final_lr = float(last_train.get("lr", 1e-6))

        # Validation records
        val_traj = m.get("val_trajectory", [])
        last_val = val_traj[-1] if val_traj else {}
        f_psnr = float(last_val.get("psnr", 0.0))
        f_ssim = float(last_val.get("ssim", 0.0))
        f_mse = float(last_val.get("mse100", 0.0))
        f_uciqe = float(last_val.get("uciqe", 0.0))
        f_uiqm = float(last_val.get("uiqm", 0.0))

        # Best metrics across validation steps
        best_psnr = f_psnr
        best_psnr_step = 20
        best_ssim = f_ssim
        best_ssim_step = 20
        best_uiqm = f_uiqm
        best_uiqm_step = 20

        for v in val_traj:
            p = float(v.get("psnr", 0.0))
            s = float(v.get("ssim", 0.0))
            u = float(v.get("uiqm", 0.0))
            step = int(v.get("iteration", 0))
            if p > best_psnr:
                best_psnr = p
                best_psnr_step = step
            if s > best_ssim:
                best_ssim = s
                best_ssim_step = step
            if u > best_uiqm:
                best_uiqm = u
                best_uiqm_step = step

        if idx == 0:
            a0_params = params
            a0_time = t_sec
            a0_psnr = f_psnr
            a0_ssim = f_ssim
            param_overhead = 0.0
            time_overhead = 0.0
            d_psnr_prev = 0.0
            d_ssim_prev = 0.0
            tot_psnr_gain = 0.0
            tot_ssim_ratio = 1.0
        else:
            param_overhead = ((params - a0_params) / a0_params) * 100.0
            time_overhead = ((t_sec - a0_time) / a0_time) * 100.0
            d_psnr_prev = f_psnr - prev_psnr
            d_ssim_prev = f_ssim - prev_ssim
            tot_psnr_gain = f_psnr - a0_psnr
            tot_ssim_ratio = f_ssim / a0_ssim if a0_ssim > 0 else 0.0

        prev_psnr = f_psnr
        prev_ssim = f_ssim

        row = {
            "Model_ID": code,
            "Configuration_Name": name,
            "Parameters": params,
            "Param_Overhead_Pct_vs_A0": f"{param_overhead:+.2f}%",
            "Runtime_Seconds": f"{t_sec:.2f}",
            "Runtime_Overhead_Pct_vs_A0": f"{time_overhead:+.2f}%",
            "Initial_Total_Loss": f"{init_loss:.4f}",
            "Final_Total_Loss": f"{final_loss:.4f}",
            "Final_Rec_Loss": f"{final_rec:.4f}",
            "Final_Perc_Loss": f"{final_perc:.4f}",
            "Loss_Reduction_Pct": f"{loss_delta:+.2f}%",
            "Final_Grad_Norm": f"{final_grad:.4f}",
            "Final_LR": f"{final_lr:.2e}",
            "Final_PSNR_dB": f"{f_psnr:.4f}",
            "Final_SSIM": f"{f_ssim:.4f}",
            "Final_MSE100": f"{f_mse:.4f}",
            "Final_UCIQE": f"{f_uciqe:.4f}",
            "Final_UIQM": f"{f_uiqm:.4f}",
            "Best_PSNR_dB": f"{best_psnr:.4f}",
            "Best_PSNR_Step": best_psnr_step,
            "Best_SSIM": f"{best_ssim:.4f}",
            "Best_SSIM_Step": best_ssim_step,
            "Best_UIQM": f"{best_uiqm:.4f}",
            "Best_UIQM_Step": best_uiqm_step,
            "Delta_PSNR_vs_Prev_Ablation": f"{d_psnr_prev:+.4f}",
            "Delta_SSIM_vs_Prev_Ablation": f"{d_ssim_prev:+.4f}",
            "Total_PSNR_Gain_vs_A0": f"{tot_psnr_gain:+.4f}",
            "Total_SSIM_Relative_Gain_vs_A0": f"{tot_ssim_ratio:.2f}x",
        }
        rows.append(row)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Generated CSV Table]: {out_csv}")

if __name__ == "__main__":
    generate_csv()
