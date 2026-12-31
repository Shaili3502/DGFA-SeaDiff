"""Smoke training tool for SeaDiff / DGFA-SeaDiff.

Executes controlled, lightweight training runs (10, 100, or 1000 steps) to verify:
  1. Configuration loading
  2. Dataset loading (synthetic dummy dataset or real dataset from config)
  3. Model construction (DocDiff for SeaDiff, DGFA_DocDiff for DGFA)
  4. Forward pass
  5. Loss computation (reconstruction L1 + VGG-19 perceptual)
  6. Backward pass
  7. Finite loss check (no NaN / Inf)
  8. Finite gradient check (no NaN / Inf across all active parameters)
  9. Optimizer step verification (weights actively update)
  10. Checkpoint save (model state, optimizer state, iteration)
  11. Checkpoint load & resume (restoration of state dicts & iteration; resumed step)
  12. Validation pass (eval mode inference / reconstruction)
  13. Device verification (no CPU/CUDA device mismatches)

Usage:
  python tools/smoke_train.py --steps 10 --run_both
  python tools/smoke_train.py --ablation A0 --steps 10
  python tools/smoke_train.py --ablation A6 --steps 10
  python tools/smoke_train.py --config configs/ablation_A6.yml --steps 100
"""

import argparse
import os
import sys
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loss.losses import CombinedLoss
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.schedule import Schedule
from src.config import load_config
from utils.perceptual_loss import PerceptualLoss


class SyntheticSmokeDataset(torch.utils.data.Dataset):
    """Deterministic synthetic dataset for lightweight smoke testing without disk dependencies."""

    def __init__(self, num_samples: int = 16, image_size: int = 64, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.num_samples = num_samples
        self.image_size = image_size
        self.samples = []
        for i in range(num_samples):
            # Simulate realistic underwater inputs: greenish-blue cast, depth gradient
            img = torch.rand(3, image_size, image_size) * 0.8
            img[0] *= 0.4  # red attenuation
            gt = torch.rand(3, image_size, image_size)
            depth = torch.linspace(0.1, 0.9, steps=image_size).view(1, image_size, 1).expand(1, image_size, image_size)
            hist = torch.rand(3, image_size, image_size)
            self.samples.append((img, gt, depth, hist, f"smoke_{i:03d}.png", (image_size, image_size)))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.samples[idx % self.num_samples]


def run_smoke_training(
    config_path: str,
    steps: int = 10,
    batch_size: int = 2,
    image_size: int = 64,
    device: str = "cpu",
    use_synthetic: bool = True,
    output_dir: str = "diagnostics/smoke_train",
) -> Dict[str, any]:
    """Execute end-to-end smoke training verification."""
    t_start = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # 1. Config Loading
    cfg = load_config(config_path)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    model_type = getattr(cfg, "MODEL_TYPE", "dgfa").lower()
    is_seadiff = (model_type == "seadiff")
    model_name = "SeaDiff_A0" if is_seadiff else "DGFA_SeaDiff_A6"

    print(f"\n==================================================")
    print(f"STARTING SMOKE TRAIN: {model_name} ({steps} steps on {dev})")
    print(f"Config: {config_path}")
    print(f"==================================================")

    # 2. Dataset Loading
    has_real_data = False
    p_img = getattr(cfg, "PATH_IMG", "")
    p_gt = getattr(cfg, "PATH_GT", "")
    if not use_synthetic and os.path.isdir(p_img) and os.path.isdir(p_gt):
        from data.data import UIEData
        dataset = UIEData(p_img, p_gt, getattr(cfg, "PATH_GT_DEPTH", ""), getattr(cfg, "PATH_IMG_HIST", ""),
                          loadSize=image_size, mode=1, seed=0)
        has_real_data = True
        print(f"[Dataset] Using real dataset at '{p_img}' ({len(dataset)} items)")
    else:
        dataset = SyntheticSmokeDataset(num_samples=max(16, batch_size * 4), image_size=image_size)
        print(f"[Dataset] Using synthetic smoke dataset ({len(dataset)} items, {image_size}x{image_size})")

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # 3. Model Construction
    network = build_model_from_config(cfg).to(dev)
    network.train()
    total_params = sum(p.numel() for p in network.parameters())
    trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
    print(f"[Model] Built {network.__class__.__name__} (Total: {total_params:,}, Trainable: {trainable_params:,})")

    # Diffusion schedule
    schedule = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
    diffusion = GaussianDiffusion(network.denoiser, cfg.TIMESTEPS, schedule).to(dev)

    # 4. Loss & Optimizer Construction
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
    optimizer = optim.AdamW(network.parameters(), lr=float(getattr(cfg, "LR", 2e-4)), weight_decay=1e-4)

    # Track weights of a probe parameter to verify optimizer updates
    probe_param = None
    for p in network.parameters():
        if p.requires_grad:
            probe_param = p
            break
    initial_probe_val = probe_param.clone().detach()

    # 5. Training Loop
    losses = []
    step = 0
    data_iter = iter(dataloader)

    while step < steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        img, gt, depth, hist, _, _ = batch
        img = img.to(dev)
        gt = gt.to(dev)
        depth = depth.to(dev)
        hist = hist.to(dev)

        optimizer.zero_grad()
        t = torch.randint(0, cfg.TIMESTEPS, (img.shape[0],), device=dev).long()

        # Forward
        J, noise_ref, denoised_J, T_direct, T_scatter = network(
            gt, img, hist, depth, t, diffusion, use_fast_A=True
        )

        target = gt if getattr(cfg, "PRE_ORI", True) else noise_ref
        loss, parts = criterion(denoised_J, target)

        # Finite loss check
        if not torch.isfinite(loss):
            raise RuntimeError(f"Step {step}: Loss is non-finite (loss={loss.item()})")

        # Backward
        loss.backward()

        # Finite gradients check
        for p_idx, p in enumerate(network.parameters()):
            if p.requires_grad and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    raise RuntimeError(f"Step {step}: Non-finite gradient detected in parameter {p_idx}")

        optimizer.step()
        losses.append(loss.item())

        if (step + 1) % max(1, steps // 5) == 0 or step == steps - 1:
            rec_l = parts.get("rec", loss).item() if isinstance(parts.get("rec"), torch.Tensor) else parts.get("rec", 0.0)
            vgg_l = parts.get("perceptual", 0.0)
            if isinstance(vgg_l, torch.Tensor):
                vgg_l = vgg_l.item()
            print(f"  [Step {step+1:4d}/{steps}] Loss: {loss.item():.6f} (Rec: {rec_l:.6f}, VGG: {vgg_l:.6f})")

        step += 1

    # Verify optimizer actually moved weights
    final_probe_val = probe_param.clone().detach()
    param_change = (final_probe_val - initial_probe_val).abs().max().item()
    if param_change <= 0.0:
        raise RuntimeError("Optimizer step failed: parameter values did not change!")
    print(f"[Optimizer] Parameter update verified (max delta = {param_change:.4e})")

    # 6. Checkpoint Save / Load / Resume Sanity
    ckpt_path = os.path.join(output_dir, f"smoke_ckpt_{model_name}.pt")
    ckpt_data = {
        "iteration": step,
        "model_state_dict": network.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": losses[-1],
        "config": {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("__") and not callable(getattr(cfg, k))},
    }
    torch.save(ckpt_data, ckpt_path)
    print(f"[Checkpoint] Saved checkpoint to '{ckpt_path}' at step {step}")

    # Fresh reconstruction for load & resume test
    resumed_network = build_model_from_config(cfg).to(dev)
    resumed_optimizer = optim.AdamW(resumed_network.parameters(), lr=float(getattr(cfg, "LR", 2e-4)), weight_decay=1e-4)

    loaded_ckpt = torch.load(ckpt_path, map_location=dev)
    resumed_network.load_state_dict(loaded_ckpt["model_state_dict"])
    resumed_optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
    resumed_step = loaded_ckpt["iteration"]

    # Verify exact parameter match
    for (k1, p1), (k2, p2) in zip(network.named_parameters(), resumed_network.named_parameters()):
        if not torch.equal(p1, p2):
            raise RuntimeError(f"Checkpoint parameter mismatch in {k1}!")

    # Run 1 resumed step to confirm continued training
    resumed_network.train()
    resumed_optimizer.zero_grad()
    t_res = torch.randint(0, cfg.TIMESTEPS, (img.shape[0],), device=dev).long()
    res_J, res_noise, res_denoised, _, _ = resumed_network(gt, img, hist, depth, t_res, diffusion, use_fast_A=True)
    res_loss, _ = criterion(res_denoised, gt if getattr(cfg, "PRE_ORI", True) else res_noise)
    res_loss.backward()
    resumed_optimizer.step()
    print(f"[Resume] Successfully resumed at step {resumed_step} and executed step {resumed_step + 1} (loss={res_loss.item():.6f})")

    # 7. Validation Pass Sanity
    network.eval()
    with torch.no_grad():
        val_img, val_gt, val_depth, val_hist, _, _ = dataset[0]
        v_img = val_img.unsqueeze(0).to(dev)
        v_depth = val_depth.unsqueeze(0).to(dev)
        v_hist = val_hist.unsqueeze(0).to(dev)
        # Verify validation prior computation and forward pass
        if hasattr(network, "compute_priors"):
            v_priors = network.compute_priors(v_img, v_hist, v_depth, use_fast_A=True)
            assert torch.isfinite(v_priors["J"]).all(), "Validation J has NaN/Inf!"
            assert torch.isfinite(v_priors["t_direct"]).all(), "Validation T_direct has NaN/Inf!"
        else:
            pred_b = network.beta_predictor(v_img)
            assert torch.isfinite(pred_b).all(), "Validation beta predictor has NaN/Inf!"

    elapsed = time.time() - t_start
    print(f"==================================================")
    print(f"SMOKE TRAIN PASSED for {model_name} in {elapsed:.2f}s")
    print(f"Initial Loss: {losses[0]:.6f} -> Final Loss: {losses[-1]:.6f}")
    print(f"==================================================")

    return {
        "model_name": model_name,
        "config": config_path,
        "device": str(dev),
        "steps": steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "checkpoint_path": ckpt_path,
        "resumed_step": resumed_step + 1,
        "param_update_delta": param_change,
        "elapsed_seconds": elapsed,
        "status": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description="Smoke Training Tool for SeaDiff and DGFA-SeaDiff.")
    parser.add_argument("--config", type=str, default="configs/ablation_A6.yml", help="Path to config")
    parser.add_argument("--ablation", type=str, default=None, help="Shortcut: A0, A1, ..., A6")
    parser.add_argument("--steps", type=int, default=10, choices=[10, 100, 1000], help="Training steps (10, 100, 1000)")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--image_size", type=int, default=64, help="Image resolution for smoke test")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:0)")
    parser.add_argument("--synthetic", action="store_true", default=True, help="Force synthetic dataset")
    parser.add_argument("--output_dir", type=str, default="diagnostics/smoke_train", help="Output directory")
    parser.add_argument("--run_both", action="store_true", help="Run smoke test for both A0 (SeaDiff) and A6 (Full DGFA)")
    args = parser.parse_args()

    results = []

    if args.run_both:
        print("\n[SMOKE TEST SUITE] Running comparative smoke test for A0 (SeaDiff) and A6 (DGFA)...")
        r0 = run_smoke_training(
            "configs/ablation_A0.yml",
            steps=args.steps,
            batch_size=args.batch_size,
            image_size=args.image_size,
            device=args.device,
            use_synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
        r6 = run_smoke_training(
            "configs/ablation_A6.yml",
            steps=args.steps,
            batch_size=args.batch_size,
            image_size=args.image_size,
            device=args.device,
            use_synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
        results.extend([r0, r6])
    else:
        config_path = args.config
        if args.ablation is not None:
            config_path = f"configs/ablation_{args.ablation.upper()}.yml"

        r = run_smoke_training(
            config_path,
            steps=args.steps,
            batch_size=args.batch_size,
            image_size=args.image_size,
            device=args.device,
            use_synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
        results.append(r)

    print("\n" + "=" * 80)
    print("SMOKE TRAINING SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Model':<18} | {'Steps':>6} | {'Device':>6} | {'Init Loss':>10} | {'Final Loss':>10} | {'Time (s)':>8} | {'Status'}")
    print("-" * 80)
    for res in results:
        print(
            f"{res['model_name']:<18} | "
            f"{res['steps']:6d} | "
            f"{res['device']:>6} | "
            f"{res['initial_loss']:10.4f} | "
            f"{res['final_loss']:10.4f} | "
            f"{res['elapsed_seconds']:8.2f} | "
            f"{res['status']}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
