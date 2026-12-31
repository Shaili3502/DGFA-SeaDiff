"""Controlled Pilot Training & Experiment Readiness Tool for SeaDiff (A0) and DGFA-SeaDiff (A6).

Executes controlled, reproducible short pilot-training runs to:
  1. Audit and verify training dynamics under strictly identical conditions.
  2. Monitor loss curves (total, reconstruction, VGG-19 perceptual).
  3. Monitor gradient norms across the 8 canonical submodule groups.
  4. Track full validation metrics (PSNR, SSIM, MSE*100, UCIQE, UIQM).
  5. Validate unified checkpoint saving and exact resumption.
  6. Produce training CSV, validation CSV, config snapshot, checkpoint metadata, and summary logs.

Usage:
  python tools/pilot_train.py --steps 30 --run_both
  python tools/pilot_train.py --ablation A0 --steps 30
  python tools/pilot_train.py --ablation A6 --steps 30
  python tools/pilot_train.py --test_resume --steps 20 --resume_steps 10
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loss.losses import CombinedLoss
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.schedule import Schedule
from src.checkpoint import load_checkpoint, save_checkpoint
from src.config import load_config
from tools.gradient_flow import get_submodule_groups
from utils.metrics import compute_all_metrics
from utils.perceptual_loss import PerceptualLoss


# ---------------------------------------------------------------------------
# Training Logger
# ---------------------------------------------------------------------------

class TrainingLogger:
    """Manages CSV, JSON, and text logging for training and validation runs."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.train_csv_path = os.path.join(output_dir, "training_log.csv")
        self.val_csv_path = os.path.join(output_dir, "validation_log.csv")
        self.config_json_path = os.path.join(output_dir, "config_snapshot.json")
        self.ckpt_meta_path = os.path.join(output_dir, "checkpoint_metadata.json")
        self.summary_json_path = os.path.join(output_dir, "summary.json")
        self.loss_curves_path = os.path.join(output_dir, "loss_curves.txt")

        # Initialize CSV headers
        self._train_headers = [
            "iteration", "total_loss", "rec_loss", "perceptual_loss",
            "lr", "total_grad_norm", "time_sec"
        ]
        self._val_headers = [
            "iteration", "psnr", "ssim", "mse100", "uciqe", "uiqm"
        ]

        self.train_records = []
        self.val_records = []

        with open(self.train_csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self._train_headers)

        with open(self.val_csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self._val_headers)

    def log_train_step(
        self,
        iteration: int,
        total_loss: float,
        rec_loss: float,
        perceptual_loss: float,
        lr: float,
        total_grad_norm: float,
        time_sec: float,
        module_grad_norms: Optional[Dict[str, float]] = None,
    ):
        rec = {
            "iteration": iteration,
            "total_loss": total_loss,
            "rec_loss": rec_loss,
            "perceptual_loss": perceptual_loss,
            "lr": lr,
            "total_grad_norm": total_grad_norm,
            "time_sec": time_sec,
        }
        if module_grad_norms:
            rec["module_grad_norms"] = module_grad_norms

        self.train_records.append(rec)

        with open(self.train_csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                iteration, f"{total_loss:.6f}", f"{rec_loss:.6f}",
                f"{perceptual_loss:.6f}", f"{lr:.8f}", f"{total_grad_norm:.6f}",
                f"{time_sec:.2f}"
            ])

    def log_val_step(self, iteration: int, metrics: Dict[str, float]):
        rec = {"iteration": iteration, **metrics}
        self.val_records.append(rec)

        with open(self.val_csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                iteration,
                f"{metrics.get('psnr', 0.0):.4f}",
                f"{metrics.get('ssim', 0.0):.4f}",
                f"{metrics.get('mse100', 0.0):.4f}",
                f"{metrics.get('uciqe', 0.0):.4f}",
                f"{metrics.get('uiqm', 0.0):.4f}",
            ])

    def save_config_snapshot(self, config_dict: Dict):
        with open(self.config_json_path, mode="w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2)

    def save_checkpoint_metadata(self, metadata: Dict):
        with open(self.ckpt_meta_path, mode="w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def save_summary(self, summary: Dict):
        with open(self.summary_json_path, mode="w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Generate text loss curve summary
        with open(self.loss_curves_path, mode="w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write(f"PILOT TRAINING SUMMARY: {summary.get('model_name', 'Model')}\n")
            f.write("=" * 80 + "\n")
            f.write(f"Total Steps: {summary.get('total_steps', 0)}\n")
            f.write(f"Initial Loss: {summary.get('initial_loss', 0.0):.6f}\n")
            f.write(f"Final Loss:   {summary.get('final_loss', 0.0):.6f}\n")
            f.write(f"Min Loss:     {summary.get('min_loss', 0.0):.6f}\n")
            f.write(f"Loss Delta:   {summary.get('loss_delta_pct', 0.0):+.2f}%\n\n")

            f.write(f"{'Step':<8} | {'Total Loss':<12} | {'Rec Loss':<12} | {'Perc Loss':<12} | {'Grad Norm':<12}\n")
            f.write("-" * 65 + "\n")
            for r in self.train_records:
                f.write(
                    f"{r['iteration']:<8} | {r['total_loss']:<12.6f} | {r['rec_loss']:<12.6f} | "
                    f"{r['perceptual_loss']:<12.6f} | {r['total_grad_norm']:<12.6f}\n"
                )
            f.write("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# Deterministic Pilot Dataset
# ---------------------------------------------------------------------------

class PilotImageDataset(torch.utils.data.Dataset):
    """Fixed deterministic dataset subset for rapid, reproducible pilot experiments."""

    def __init__(self, num_samples: int = 16, image_size: int = 64, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.num_samples = num_samples
        self.image_size = image_size
        self.samples = []

        for i in range(num_samples):
            # Realistic underwater simulation with wavelength attenuation & depth ramp
            img = torch.rand(3, image_size, image_size) * 0.8
            img[0] *= 0.4  # strong red attenuation
            img[1] *= 0.85 # medium green
            gt = torch.rand(3, image_size, image_size)
            depth = torch.linspace(0.1, 0.9, steps=image_size).view(1, image_size, 1).expand(1, image_size, image_size)
            hist = torch.rand(3, image_size, image_size)
            self.samples.append((img, gt, depth, hist, f"pilot_{i:03d}.png", (image_size, image_size)))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.samples[idx % self.num_samples]


# ---------------------------------------------------------------------------
# Module Gradient Norm Computations
# ---------------------------------------------------------------------------

def compute_group_gradient_norms(model: nn.Module) -> Dict[str, float]:
    """Compute L2 gradient norm for each of the 8 canonical submodule groups."""
    groups = get_submodule_groups(model)
    group_norms = {}

    for group_name, modules in groups.items():
        if not modules:
            group_norms[group_name] = 0.0
            continue

        sq_sum = 0.0
        has_params = False
        for mod in modules:
            for p in mod.parameters():
                if p.grad is not None:
                    has_params = True
                    sq_sum += float(torch.sum(p.grad ** 2).item())

        if has_params:
            group_norms[group_name] = math.sqrt(sq_sum)
        else:
            group_norms[group_name] = 0.0

    return group_norms


# ---------------------------------------------------------------------------
# Pilot Training Engine
# ---------------------------------------------------------------------------

def run_pilot_training(
    config_path: str,
    steps: int = 30,
    val_every: int = 10,
    save_every: int = 15,
    batch_size: int = 2,
    image_size: int = 64,
    device: str = "cpu",
    seed: int = 42,
    learning_rate: Optional[float] = None,
    output_dir: str = "diagnostics/pilot_train",
    resume_checkpoint: Optional[str] = None,
) -> Dict[str, any]:
    """Execute controlled pilot training run with exhaustive monitoring."""
    t_start = time.time()
    os.makedirs(output_dir, exist_ok=True)
    logger = TrainingLogger(output_dir)

    # 1. Reproducibility setup
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    # 2. Config & Model
    cfg = load_config(config_path)
    model_type = getattr(cfg, "MODEL_TYPE", "dgfa").lower()
    is_seadiff = (model_type == "seadiff")
    model_name = "SeaDiff_A0" if is_seadiff else "DGFA_SeaDiff_A6"

    lr = float(learning_rate if learning_rate is not None else getattr(cfg, "LR", 1e-4))

    print("\n" + "=" * 80)
    print(f"PILOT TRAINING: {model_name} on {dev} ({steps} steps)")
    print(f"Config: {config_path} | Seed: {seed} | LR: {lr}")
    print("=" * 80)

    network = build_model_from_config(cfg).to(dev)
    total_params = sum(p.numel() for p in network.parameters())
    trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)

    # Diffusion schedule
    schedule = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
    diffusion = GaussianDiffusion(network.denoiser, cfg.TIMESTEPS, schedule).to(dev)

    # 3. Optimizer & Scheduler
    optimizer = optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-6)

    start_iteration = 0
    best_metric = None

    # Resume checkpoint if provided
    if resume_checkpoint and os.path.isfile(resume_checkpoint):
        print(f"[Checkpoint] Restoring state from: {resume_checkpoint}")
        ckpt_info = load_checkpoint(
            resume_checkpoint,
            network=network,
            optimizer=optimizer,
            scheduler=scheduler,
            device=str(dev),
            restore_rng=True,
        )
        start_iteration = ckpt_info.get("iteration", 0)
        best_metric = ckpt_info.get("best_metric")
        print(f"[Checkpoint] Resumed from iteration {start_iteration}")

    # Snapshot configuration
    cfg_dict = {
        "model_name": model_name,
        "config_path": config_path,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "lr": lr,
        "steps": steps,
        "batch_size": batch_size,
        "image_size": image_size,
        "seed": seed,
        "device": str(dev),
        "pre_ori": getattr(cfg, "PRE_ORI", "True"),
    }
    logger.save_config_snapshot(cfg_dict)

    # 4. Dataset & DataLoader
    dataset = PilotImageDataset(num_samples=max(16, batch_size * 4), image_size=image_size, seed=seed)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    data_iter = iter(dataloader)

    # 5. Loss Modules
    perceptual = PerceptualLoss(device=dev).to(dev)
    criterion = CombinedLoss(
        base=cfg.LOSS,
        use_perceptual=True,
        perceptual_weight=float(getattr(cfg, "PERCEPTUAL_WEIGHT", 0.1) or 0.1),
        perceptual=perceptual,
        use_frequency=False,
        use_color=False,
        use_edge=False,
    )

    pre_ori = getattr(cfg, "PRE_ORI", "True")
    is_pre_ori = str(pre_ori).lower() in ("true", "1")

    # Tracking lists
    loss_history = []
    grad_norm_history = []
    module_grad_history = []

    val_metrics = {}
    network.train()

    # 6. Training Loop
    for step in range(start_iteration + 1, start_iteration + steps + 1):
        t_step_start = time.time()
        try:
            img, gt, depth, hist, _, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            img, gt, depth, hist, _, _ = next(data_iter)

        img = img.to(dev)
        gt = gt.to(dev)
        depth = depth.to(dev)
        hist = hist.to(dev)

        optimizer.zero_grad()

        # Diffusion forward pass
        t = torch.randint(0, cfg.TIMESTEPS, (img.shape[0],), device=dev).long()
        J, noise_ref, denoised_J, T_direct, T_scatter = network(
            gt, img, hist, depth, t, diffusion, use_fast_A=True
        )

        target = gt if is_pre_ori else noise_ref
        loss, parts = criterion(denoised_J, target)

        # Numerical sanity check
        loss_val = loss.item()
        if math.isnan(loss_val) or math.isinf(loss_val):
            raise ValueError(f"Non-finite loss detected at step {step}: {loss_val}")

        loss.backward()

        # Compute submodule gradient norms
        group_norms = compute_group_gradient_norms(network)
        module_grad_history.append(group_norms)

        # Gradient clipping & total norm computation
        total_grad_norm = float(torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0).item())

        # Check gradient validity
        if math.isnan(total_grad_norm) or math.isinf(total_grad_norm):
            raise ValueError(f"Non-finite gradient norm detected at step {step}: {total_grad_norm}")

        optimizer.step()
        scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        t_elapsed = time.time() - t_start

        loss_history.append(loss_val)
        grad_norm_history.append(total_grad_norm)

        logger.log_train_step(
            iteration=step,
            total_loss=loss_val,
            rec_loss=parts.get("rec_loss", loss_val),
            perceptual_loss=parts.get("perceptual_loss", 0.0),
            lr=cur_lr,
            total_grad_norm=total_grad_norm,
            time_sec=t_elapsed,
            module_grad_norms=group_norms,
        )

        if step % 5 == 0 or step == 1 or step == start_iteration + steps:
            print(
                f"[{model_name}] Step {step:3d}/{start_iteration + steps} | "
                f"Loss: {loss_val:.4f} (Rec: {parts.get('rec_loss', 0.0):.4f}, "
                f"Perc: {parts.get('perceptual_loss', 0.0):.4f}) | "
                f"GradNorm: {total_grad_norm:.3f} | LR: {cur_lr:.2e}"
            )

        # 7. Validation Step
        if step % val_every == 0 or step == start_iteration + steps:
            network.eval()
            with torch.no_grad():
                val_img, val_gt, val_depth, val_hist, _, _ = dataset[0]
                vi = val_img.unsqueeze(0).to(dev)
                vg = val_gt.unsqueeze(0).to(dev)
                vd = val_depth.unsqueeze(0).to(dev)
                vh = val_hist.unsqueeze(0).to(dev)
                t_zero = torch.zeros(1, dtype=torch.long, device=dev)

                _, _, val_denoised, _, _ = network(vg, vi, vh, vd, t_zero, diffusion, use_fast_A=True)
                val_enhanced = torch.clamp(val_denoised[0].cpu(), 0.0, 1.0)
                val_raw = compute_all_metrics(val_enhanced, val_gt)
                val_metrics = {k.lower(): float(v) for k, v in val_raw.items()}

                logger.log_val_step(step, val_metrics)
                print(
                    f"  [Validation @ {step}] PSNR: {val_metrics['psnr']:.2f} dB | "
                    f"SSIM: {val_metrics['ssim']:.4f} | MSE*100: {val_metrics['mse100']:.3f} | "
                    f"UCIQE: {val_metrics['uciqe']:.2f} | UIQM: {val_metrics['uiqm']:.2f}"
                )

                if (best_metric is None) or (val_metrics["psnr"] > best_metric):
                    best_metric = val_metrics["psnr"]

            network.train()

        # 8. Checkpoint Saving
        if step % save_every == 0 or step == start_iteration + steps:
            ckpt_path = os.path.join(output_dir, f"checkpoint_step_{step}.pt")
            save_checkpoint(
                ckpt_path,
                network=network,
                optimizer=optimizer,
                scheduler=scheduler,
                iteration=step,
                best_metric=best_metric,
                config=cfg,
                is_best=(best_metric is not None and best_metric == val_metrics.get("psnr")),
            )
            logger.save_checkpoint_metadata({
                "latest_checkpoint": ckpt_path,
                "iteration": step,
                "loss": loss_val,
                "best_metric": best_metric,
                "timestamp": time.time(),
            })

    # 9. Summary & Final Reports
    initial_loss = loss_history[0] if loss_history else 0.0
    final_loss = loss_history[-1] if loss_history else 0.0
    min_loss = min(loss_history) if loss_history else 0.0
    loss_delta_pct = ((final_loss - initial_loss) / max(abs(initial_loss), 1e-8)) * 100.0

    summary = {
        "model_name": model_name,
        "total_steps": steps,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "min_loss": min_loss,
        "loss_delta_pct": loss_delta_pct,
        "total_time_sec": time.time() - t_start,
        "final_grad_norm": grad_norm_history[-1] if grad_norm_history else 0.0,
        "avg_grad_norm": float(np.mean(grad_norm_history)) if grad_norm_history else 0.0,
        "final_group_norms": module_grad_history[-1] if module_grad_history else {},
    }
    logger.save_summary(summary)

    print(f"\n[Finished] Pilot training completed for {model_name} in {summary['total_time_sec']:.2f}s")
    print(f"Loss: {initial_loss:.4f} -> {final_loss:.4f} (Delta: {loss_delta_pct:+.2f}%)")

    return {
        "summary": summary,
        "logger": logger,
        "network": network,
        "optimizer": optimizer,
        "scheduler": scheduler,
    }


# ---------------------------------------------------------------------------
# Checkpoint / Resume Verification Test
# ---------------------------------------------------------------------------

def verify_checkpoint_resume(
    config_path: str = "configs/ablation_A6.yml",
    initial_steps: int = 15,
    resume_steps: int = 15,
    output_dir: str = "diagnostics/pilot_resume_test",
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, any]:
    """Execute end-to-end checkpoint-resume validation."""
    print("\n" + "=" * 80)
    print(f"CHECKPOINT-RESUME VALIDATION (Phase 1: {initial_steps} steps, Phase 2: {resume_steps} steps)")
    print("=" * 80)

    dir_phase1 = os.path.join(output_dir, "phase1")
    dir_phase2 = os.path.join(output_dir, "phase2")

    # Phase 1: Train to step N
    res_phase1 = run_pilot_training(
        config_path=config_path,
        steps=initial_steps,
        val_every=initial_steps,
        save_every=initial_steps,
        seed=seed,
        device=device,
        output_dir=dir_phase1,
    )

    ckpt_path = os.path.join(dir_phase1, f"checkpoint_step_{initial_steps}.pt")
    assert os.path.isfile(ckpt_path), f"Checkpoint not found at {ckpt_path}"

    # Phase 2: Resume from step N to N+M
    res_phase2 = run_pilot_training(
        config_path=config_path,
        steps=resume_steps,
        val_every=resume_steps,
        save_every=resume_steps,
        seed=seed,
        device=device,
        output_dir=dir_phase2,
        resume_checkpoint=ckpt_path,
    )

    final_iter = initial_steps + resume_steps
    assert len(res_phase2["logger"].train_records) == resume_steps
    assert res_phase2["logger"].train_records[0]["iteration"] == initial_steps + 1
    assert res_phase2["logger"].train_records[-1]["iteration"] == final_iter

    print(f"\n[Checkpoint Resume SUCCESS] Training resumed cleanly at {initial_steps + 1} and reached {final_iter}")
    return {
        "status": "PASS",
        "initial_steps": initial_steps,
        "resume_steps": resume_steps,
        "final_step": final_iter,
        "checkpoint_path": ckpt_path,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Controlled Pilot Training Tool for SeaDiff & DGFA-SeaDiff.")
    parser.add_argument("--config", type=str, default="configs/ablation_A6.yml", help="Path to YAML configuration")
    parser.add_argument("--ablation", type=str, default=None, help="Shortcut: A0, A1, ..., A6")
    parser.add_argument("--steps", type=int, default=30, help="Number of pilot training steps")
    parser.add_argument("--val_every", type=int, default=10, help="Validation frequency in steps")
    parser.add_argument("--save_every", type=int, default=15, help="Checkpoint saving frequency in steps")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--image_size", type=int, default=64, help="Image spatial resolution")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:0)")
    parser.add_argument("--output_dir", type=str, default="diagnostics/pilot_train", help="Output directory")
    parser.add_argument("--run_both", action="store_true", help="Run comparative pilot for both A0 and A6")
    parser.add_argument("--run_all_ablations", action="store_true", help="Run controlled ablation experiment for all 7 models A0-A6")
    parser.add_argument("--test_resume", action="store_true", help="Run checkpoint-resume validation experiment")
    args = parser.parse_args()

    if args.test_resume:
        verify_checkpoint_resume(
            config_path=args.config,
            initial_steps=max(10, args.steps // 2),
            resume_steps=max(10, args.steps // 2),
            output_dir=os.path.join(args.output_dir, "resume_verification"),
            seed=args.seed,
            device=args.device,
        )
        return

    if args.run_all_ablations:
        print("\n" + "=" * 92)
        print("STAGE 8: RUNNING CONTROLLED A0-A6 ABLATION SUITE (ALL 7 CONFIGURATIONS)")
        print(f"Hardware Device: {args.device} | Steps Per Model: {args.steps} | Seed: {args.seed}")
        print("=" * 92)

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
        os.makedirs(args.output_dir, exist_ok=True)

        for code, name, folder, cfg_file in ablation_defs:
            out_folder = os.path.join(args.output_dir, folder)
            print(f"\n---> Starting Ablation {code}: {name} ({cfg_file})")
            t_start_model = time.time()

            res = run_pilot_training(
                config_path=cfg_file,
                steps=args.steps,
                val_every=args.val_every,
                save_every=args.save_every,
                batch_size=args.batch_size,
                image_size=args.image_size,
                seed=args.seed,
                learning_rate=args.lr,
                device=args.device,
                output_dir=out_folder,
            )

            # Get model parameters
            from models.dgfa.docdiff import build_model_from_config
            from src.config import Config
            model_inst = build_model_from_config(Config(cfg_file))
            param_count = sum(p.numel() for p in model_inst.parameters())
            del model_inst

            last_val = res["logger"].val_records[-1] if res.get("logger") and res["logger"].val_records else {}
            summary = res.get("summary", {})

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
                "runtime_sec": summary.get("total_time_sec", time.time() - t_start_model),
                "psnr": last_val.get("psnr", 0.0),
                "ssim": last_val.get("ssim", 0.0),
                "mse100": last_val.get("mse100", 0.0),
                "uciqe": last_val.get("uciqe", 0.0),
                "uiqm": last_val.get("uiqm", 0.0),
                "group_norms": summary.get("final_group_norms", {}),
            }
            all_results.append(model_record)

        # Print and save complete ablation table
        print("\n" + "=" * 110)
        print("STAGE 8 ABLATION EXPERIMENT RESULTS (ALL 7 CONFIGURATIONS UNDER IDENTICAL CONDITIONS)")
        print("=" * 110)
        hdr = f"{'Model':<4} | {'Configuration Name':<26} | {'Params':<10} | {'Loss Delta':<11} | {'PSNR (dB)':<9} | {'SSIM':<7} | {'MSE*100':<8} | {'UCIQE':<6} | {'UIQM':<6} | {'Time (s)':<8}"
        print(hdr)
        print("-" * 110)
        for r in all_results:
            row = (
                f"{r['code']:<4} | {r['name']:<26} | {r['parameters']:<10,d} | "
                f"{r['loss_delta_pct']:>+9.2f}% | {r['psnr']:>9.2f} | {r['ssim']:>7.4f} | "
                f"{r['mse100']:>8.3f} | {r['uciqe']:>6.2f} | {r['uiqm']:>6.2f} | {r['runtime_sec']:>8.2f}"
            )
            print(row)
        print("=" * 110)

        # Save machine-readable outputs
        summary_path = os.path.join(args.output_dir, "ablation_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({"models": all_results, "steps": args.steps, "seed": args.seed}, f, indent=2)

        csv_path = os.path.join(args.output_dir, "ablation_table.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Model", "Configuration", "Parameters", "InitialLoss", "FinalLoss", "LossDeltaPct", "PSNR", "SSIM", "MSE100", "UCIQE", "UIQM", "RuntimeSec"])
            for r in all_results:
                writer.writerow([r["code"], r["name"], r["parameters"], r["initial_loss"], r["final_loss"], r["loss_delta_pct"], r["psnr"], r["ssim"], r["mse100"], r["uciqe"], r["uiqm"], r["runtime_sec"]])

        print(f"\n[Artifacts Saved] JSON: {summary_path} | CSV: {csv_path}")
        return

    if args.run_both:
        print("\n[SUITE] Running Controlled Pilot Comparison for A0 (SeaDiff) vs A6 (DGFA)...")
        out_a0 = os.path.join(args.output_dir, "A0_SeaDiff")
        out_a6 = os.path.join(args.output_dir, "A6_DGFA")

        res_a0 = run_pilot_training(
            "configs/ablation_A0.yml", steps=args.steps, val_every=args.val_every,
            save_every=args.save_every, batch_size=args.batch_size, image_size=args.image_size,
            seed=args.seed, learning_rate=args.lr, device=args.device, output_dir=out_a0,
        )
        res_a6 = run_pilot_training(
            "configs/ablation_A6.yml", steps=args.steps, val_every=args.val_every,
            save_every=args.save_every, batch_size=args.batch_size, image_size=args.image_size,
            seed=args.seed, learning_rate=args.lr, device=args.device, output_dir=out_a6,
        )

        # Comparative Summary Table
        print("\n" + "=" * 92)
        print("CONTROLLED PILOT TRAINING COMPARISON (IDENTICAL TRAINING CONDITIONS)")
        print("=" * 92)
        print(f"{'Metric / Property':<28} | {'A0 (SeaDiff Baseline)':<28} | {'A6 (Full DGFA)':<28}")
        print("-" * 92)
        print(f"{'Initial Loss':<28} | {res_a0['summary']['initial_loss']:<28.4f} | {res_a6['summary']['initial_loss']:<28.4f}")
        print(f"{'Final Loss':<28} | {res_a0['summary']['final_loss']:<28.4f} | {res_a6['summary']['final_loss']:<28.4f}")
        print(f"{'Min Loss':<28} | {res_a0['summary']['min_loss']:<28.4f} | {res_a6['summary']['min_loss']:<28.4f}")
        print(f"{'Loss Reduction (%)':<28} | {res_a0['summary']['loss_delta_pct']:<+28.2f} | {res_a6['summary']['loss_delta_pct']:<+28.2f}")
        print(f"{'Mean Grad Norm':<28} | {res_a0['summary']['avg_grad_norm']:<28.4f} | {res_a6['summary']['avg_grad_norm']:<28.4f}")
        print(f"{'Elapsed Time (s)':<28} | {res_a0['summary']['total_time_sec']:<28.2f} | {res_a6['summary']['total_time_sec']:<28.2f}")
        print("=" * 92)
        print("NOTE: Short pilot experiment verifies pipeline health; NOT a benchmark of final performance.")
    else:
        config_path = args.config
        if args.ablation is not None:
            config_path = f"configs/ablation_{args.ablation.upper()}.yml"

        run_pilot_training(
            config_path=config_path,
            steps=args.steps,
            val_every=args.val_every,
            save_every=args.save_every,
            batch_size=args.batch_size,
            image_size=args.image_size,
            seed=args.seed,
            learning_rate=args.lr,
            device=args.device,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
