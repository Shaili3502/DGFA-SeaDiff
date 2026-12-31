"""
Measure Exact Parameter Counts and Latency (GPU and CPU) for A0 and A6
Matches Part 2.5 requirements:
- Parameters of A0 and A6 (exact)
- Time per 336x336 image: 3 warm-up runs, 20 timed runs
- Report mean and std, and GPU model name
- NFE = 1 (deterministic single forward pass)
- Outputs CSV and LaTeX table in paper/new_assets/tables/table9_size_speed.*
"""

import os
import sys
import csv
import time
import torch
torch.set_num_threads(4)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.schedule import Schedule
from src.config import load_config

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def benchmark_device(model, diff, device_str, warmups=3, runs=20, img_size=(1, 3, 336, 336)):
    dev = torch.device(device_str)
    model = model.to(dev).eval()
    diff = diff.to(dev)

    img = torch.zeros(img_size, device=dev)
    gt = torch.zeros(img_size, device=dev)
    depth = torch.zeros((1, 1, 336, 336), device=dev)
    hist = torch.zeros(img_size, device=dev)
    t_zero = torch.zeros(1, dtype=torch.long, device=dev)

    # Warm-up runs
    with torch.no_grad():
        for _ in range(warmups):
            _ = model(gt, img, hist, depth, t_zero, diff, use_fast_A=True)
            if dev.type == "cuda":
                torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(runs):
            if dev.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model(gt, img, hist, depth, t_zero, diff, use_fast_A=True)
                end_event.record()
                torch.cuda.synchronize()
                times.append(start_event.elapsed_time(end_event) / 1000.0) # s
            else:
                t0 = time.perf_counter()
                _ = model(gt, img, hist, depth, t_zero, diff, use_fast_A=True)
                t1 = time.perf_counter()
                times.append(t1 - t0)

    return np.mean(times), np.std(times)

def main():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    print(f"Detected GPU: {gpu_name}")

    # Build A0 baseline
    cfg_a0 = load_config("configs/baseline_noDGFA_A6recipe.yml")
    model_a0 = build_model_from_config(cfg_a0)
    sched_a0 = Schedule(cfg_a0.SCHEDULE, cfg_a0.TIMESTEPS)
    diff_a0 = GaussianDiffusion(model_a0.denoiser, cfg_a0.TIMESTEPS, sched_a0)
    params_a0_tot, params_a0_trn = count_parameters(model_a0)

    # Build A6 improved
    cfg_a6 = load_config("configs/runs/run_A6_improved.yml")
    model_a6 = build_model_from_config(cfg_a6)
    sched_a6 = Schedule(cfg_a6.SCHEDULE, cfg_a6.TIMESTEPS)
    diff_a6 = GaussianDiffusion(model_a6.denoiser, cfg_a6.TIMESTEPS, sched_a6)
    params_a6_tot, params_a6_trn = count_parameters(model_a6)

    print(f"A0 Params: Total={params_a0_tot:,}, Trainable={params_a0_trn:,}")
    print(f"A6 Params: Total={params_a6_tot:,}, Trainable={params_a6_trn:,}")
    overhead = (params_a6_tot - params_a0_tot) / params_a0_tot * 100.0
    print(f"Parameter overhead: +{overhead:.2f}%")

    print("\n--- Benchmarking A0 Baseline ---")
    gpu_mean_a0, gpu_std_a0 = benchmark_device(model_a0, diff_a0, "cuda:0") if torch.cuda.is_available() else (float("nan"), float("nan"))
    print(f"A0 GPU Latency: {gpu_mean_a0*1000:.2f} +/- {gpu_std_a0*1000:.2f} ms")
    cpu_mean_a0, cpu_std_a0 = benchmark_device(model_a0, diff_a0, "cpu")
    print(f"A0 CPU Latency: {cpu_mean_a0*1000:.2f} +/- {cpu_std_a0*1000:.2f} ms")

    print("\n--- Benchmarking A6 Improved ---")
    gpu_mean_a6, gpu_std_a6 = benchmark_device(model_a6, diff_a6, "cuda:0") if torch.cuda.is_available() else (float("nan"), float("nan"))
    print(f"A6 GPU Latency: {gpu_mean_a6*1000:.2f} +/- {gpu_std_a6*1000:.2f} ms")
    cpu_mean_a6, cpu_std_a6 = benchmark_device(model_a6, diff_a6, "cpu")
    print(f"A6 CPU Latency: {cpu_mean_a6*1000:.2f} +/- {cpu_std_a6*1000:.2f} ms")

    # SeaDiff reported row (H5 single source of truth):
    # 5.985M params, 13.803 s per 336x336 image on GTX 2080Ti with 1000 sampling steps.
    rows = [
        {
            "model": "SeaDiff (Bi et al., 2025)",
            "params": 5985000,
            "params_str": "5.985M",
            "nfe": 1000,
            "gpu_hardware": "NVIDIA GTX 2080Ti",
            "gpu_time_s": 13.803,
            "gpu_time_std_s": "N/A",
            "cpu_time_s": "NOT AVAILABLE",
            "source": "SeaDiff Table I (reported)"
        },
        {
            "model": "A0 Baseline (local implementation)",
            "params": params_a0_tot,
            "params_str": f"{params_a0_tot / 1e6:.3f}M",
            "nfe": 1,
            "gpu_hardware": gpu_name,
            "gpu_time_s": round(gpu_mean_a0, 4),
            "gpu_time_std_s": round(gpu_std_a0, 4),
            "cpu_time_s": round(cpu_mean_a0, 4),
            "source": "Local measurement (t=0 direct)"
        },
        {
            "model": "Proposed Framework (A6 improved)",
            "params": params_a6_tot,
            "params_str": f"{params_a6_tot / 1e6:.3f}M",
            "nfe": 1,
            "gpu_hardware": gpu_name,
            "gpu_time_s": round(gpu_mean_a6, 4),
            "gpu_time_std_s": round(gpu_std_a6, 4),
            "cpu_time_s": round(cpu_mean_a6, 4),
            "source": "Local measurement (t=0 direct)"
        }
    ]

    out_dir = "paper/new_assets/tables"
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "table9_size_speed.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved CSV table: {csv_path}")

    tex_path = os.path.join(out_dir, "table9_size_speed.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Table IX: Model Size and Inference Speed\n")
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{Model complexity and inference latency for $336 \\times 336$ image enhancement. SeaDiff reported values from Table~I of \\cite{bi2025seadiff}; local models measured at deterministic $t=0$ ($NFE=1$).}\n")
        f.write("\\label{tab:runtime}\n")
        f.write("\\begin{tabular}{lccccc}\n\\toprule\n")
        f.write("Model & Params & NFE & GPU Hardware & GPU Latency (s) & CPU Latency (s) \\\\\n\\midrule\n")
        f.write(f"SeaDiff \\cite{{bi2025seadiff}} & 5.985~M & 1000 & GTX 2080Ti & 13.803 & --- \\\\\n")
        f.write(f"A0 Baseline (local) & {params_a0_tot/1e6:.3f}~M & 1 & {gpu_name} & {gpu_mean_a0:.4f} $\\pm$ {gpu_std_a0:.4f} & {cpu_mean_a0:.4f} $\\pm$ {cpu_std_a0:.4f} \\\\\n")
        f.write(f"\\textbf{{Proposed DGFA (A6)}} & \\textbf{{{params_a6_tot/1e6:.3f}~M}} & \\textbf{{1}} & {gpu_name} & \\textbf{{{gpu_mean_a6:.4f} $\\pm$ {gpu_std_a6:.4f}}} & \\textbf{{{cpu_mean_a6:.4f} $\\pm$ {cpu_std_a6:.4f}}} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"Saved LaTeX table: {tex_path}")

if __name__ == "__main__":
    main()
