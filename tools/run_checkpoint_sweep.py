"""
Diagnostic Retrospective Checkpoint Sweep on run_A6_improved
Evaluates intermediate checkpoints (5k, 10k, 15k, 20k, 25k, 30k, 40k, 60k)
on UIEB_test100, EUVP_scenes_test, and EUVP_test515.
Produces results/checkpoint_sweep/test_sweep.csv and PSNR-vs-step plots.
"""

import os
import sys
import csv
import torch
torch.set_num_threads(4)
import numpy as np
if "/home/user1/miniconda3/lib/python3.13/site-packages" not in sys.path:
    sys.path.append("/home/user1/miniconda3/lib/python3.13/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.schedule import Schedule
from src.config import load_config
from tools.evaluate import EvaluationImageDataset
from utils.metrics import compute_all_metrics

CHECKPOINTS = [
    (5000, "_archive/intermediate_checkpoints/run_A6_improved/checkpoint_iter_005000.pt"),
    (10000, "_archive/intermediate_checkpoints/run_A6_improved/checkpoint_iter_010000.pt"),
    (15000, "_archive/intermediate_checkpoints/run_A6_improved/checkpoint_iter_015000.pt"),
    (20000, "_archive/intermediate_checkpoints/run_A6_improved/checkpoint_iter_020000.pt"),
    (25000, "_archive/intermediate_checkpoints/run_A6_improved/checkpoint_iter_025000.pt"),
    (30000, "_archive/intermediate_checkpoints/run_A6_improved/checkpoint_iter_030000.pt"),
    (40000, "_archive/intermediate_checkpoints/run_A6_improved/checkpoint_iter_040000.pt"),
    (60000, "checkpoints/a6_improved/best.pt"),
]

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Checkpoint Sweep on {device}...")

    config_path = "configs/runs/run_A6_improved.yml"
    cfg = load_config(config_path)

    out_dir = "results/checkpoint_sweep"
    os.makedirs(out_dir, exist_ok=True)

    # Prepare datasets at 336x336 bilinear
    print("Loading test datasets...")
    uieb_dataset = EvaluationImageDataset(
        input_dir="staged/UIEB_test100/input",
        gt_dir="staged/UIEB_test100/label",
        depth_dir="staged/UIEB_test100/depth",
        hist_dir="staged/UIEB_test100/histo",
        image_size=(336, 336)
    )
    euvp_dataset = EvaluationImageDataset(
        input_dir="staged/EUVP_test515/input",
        gt_dir="staged/EUVP_test515/label",
        depth_dir="staged/EUVP_test515/depth",
        hist_dir="staged/EUVP_test515/histo",
        image_size=(336, 336)
    )

    # Pre-load dataset items to CPU RAM so we don't reload from disk for each checkpoint
    print(f"Preloading {len(uieb_dataset)} UIEB items...")
    uieb_items = [uieb_dataset[i] for i in range(len(uieb_dataset))]
    print(f"Preloading {len(euvp_dataset)} EUVP-515 items...")
    euvp_items = [euvp_dataset[i] for i in range(len(euvp_dataset))]

    sweep_results = []

    for step, ckpt_path in CHECKPOINTS:
        print(f"\n--- Evaluating Step {step} from {ckpt_path} ---")
        if not os.path.exists(ckpt_path):
            print(f"WARNING: Checkpoint {ckpt_path} not found, skipping!")
            continue

        network = build_model_from_config(cfg).to(device)
        network.eval()

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        # Handle DataParallel prefix if any
        cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
        network.load_state_dict(cleaned, strict=False)

        schedule = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
        diffusion = GaussianDiffusion(network.denoiser, cfg.TIMESTEPS, schedule).to(device)

        # 1. Evaluate UIEB_test100
        uieb_psnr, uieb_ssim = [], []
        with torch.no_grad():
            for fname, img, gt, depth, hist in uieb_items:
                img_b = img.unsqueeze(0).to(device)
                gt_b = gt.unsqueeze(0).to(device) if gt is not None else img_b
                depth_b = depth.unsqueeze(0).to(device)
                hist_b = hist.unsqueeze(0).to(device)
                t_zero = torch.zeros(1, dtype=torch.long, device=device)

                _, _, denoised, _, _ = network(gt_b, img_b, hist_b, depth_b, t_zero, diffusion, use_fast_A=True)
                enhanced = torch.clamp(denoised[0], 0.0, 1.0)
                scores = compute_all_metrics(enhanced.cpu(), gt.cpu() if gt is not None else img.cpu(), metric_names=["psnr", "ssim"])
                uieb_psnr.append(scores["PSNR"])
                uieb_ssim.append(scores["SSIM"])

        # 2. Evaluate EUVP_test515 (and scenes subset)
        euvp_psnr, euvp_ssim = [], []
        scenes_psnr, scenes_ssim = [], []
        with torch.no_grad():
            for fname, img, gt, depth, hist in euvp_items:
                img_b = img.unsqueeze(0).to(device)
                gt_b = gt.unsqueeze(0).to(device) if gt is not None else img_b
                depth_b = depth.unsqueeze(0).to(device)
                hist_b = hist.unsqueeze(0).to(device)
                t_zero = torch.zeros(1, dtype=torch.long, device=device)

                _, _, denoised, _, _ = network(gt_b, img_b, hist_b, depth_b, t_zero, diffusion, use_fast_A=True)
                enhanced = torch.clamp(denoised[0], 0.0, 1.0)
                scores = compute_all_metrics(enhanced.cpu(), gt.cpu(), metric_names=["psnr", "ssim"])
                euvp_psnr.append(scores["PSNR"])
                euvp_ssim.append(scores["SSIM"])
                if fname.startswith("scenes_"):
                    scenes_psnr.append(scores["PSNR"])
                    scenes_ssim.append(scores["SSIM"])

        uieb_p_mean, uieb_s_mean = np.mean(uieb_psnr), np.mean(uieb_ssim)
        euvp_p_mean, euvp_s_mean = np.mean(euvp_psnr), np.mean(euvp_ssim)
        scenes_p_mean, scenes_s_mean = np.mean(scenes_psnr), np.mean(scenes_ssim)

        print(f"Step {step:6d} | UIEB-100: PSNR={uieb_p_mean:.4f}, SSIM={uieb_s_mean:.4f} | "
              f"EUVP-515: PSNR={euvp_p_mean:.4f}, SSIM={euvp_s_mean:.4f} | "
              f"Scenes: PSNR={scenes_p_mean:.4f}, SSIM={scenes_s_mean:.4f}", flush=True)

        sweep_results.append({
            "step": step,
            "checkpoint_path": ckpt_path,
            "uieb_test100_psnr": uieb_p_mean,
            "uieb_test100_ssim": uieb_s_mean,
            "euvp_test515_psnr": euvp_p_mean,
            "euvp_test515_ssim": euvp_s_mean,
            "euvp_scenes_test_psnr": scenes_p_mean,
            "euvp_scenes_test_ssim": scenes_s_mean,
        })

    # Save to CSV
    csv_path = os.path.join(out_dir, "test_sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "step", "checkpoint_path",
            "uieb_test100_psnr", "uieb_test100_ssim",
            "euvp_test515_psnr", "euvp_test515_ssim",
            "euvp_scenes_test_psnr", "euvp_scenes_test_ssim"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sweep_results:
            writer.writerow(r)
    print(f"\nSaved sweep CSV: {csv_path}")

    # Generate Plot
    steps = [r["step"] for r in sweep_results]
    uieb_psnrs = [r["uieb_test100_psnr"] for r in sweep_results]
    euvp_psnrs = [r["euvp_test515_psnr"] for r in sweep_results]
    scenes_psnrs = [r["euvp_scenes_test_psnr"] for r in sweep_results]

    plt.figure(figsize=(9, 6), dpi=300)
    plt.plot(steps, uieb_psnrs, marker="o", linewidth=2, color="#1f77b4", label="UIEB-100 Test")
    plt.plot(steps, euvp_psnrs, marker="s", linewidth=2, color="#2ca02c", label="EUVP-515 Test")
    plt.plot(steps, scenes_psnrs, marker="^", linewidth=2, color="#ff7f0e", label="EUVP-Scenes Test")
    plt.axvline(x=60000, color="red", linestyle="--", alpha=0.7, label="Selected best.pt (60k)")

    plt.title("Retrospective Checkpoint Test Sweep (run_A6_improved)", fontsize=13, fontweight="bold")
    plt.xlabel("Training Steps", fontsize=11)
    plt.ylabel("PSNR (dB)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()

    plot_png = os.path.join(out_dir, "psnr_vs_step.png")
    plot_pdf = os.path.join(out_dir, "psnr_vs_step.pdf")
    plt.savefig(plot_png)
    plt.savefig(plot_pdf)
    plt.close()
    print(f"Saved plots: {plot_png} and {plot_pdf}")

if __name__ == "__main__":
    main()
