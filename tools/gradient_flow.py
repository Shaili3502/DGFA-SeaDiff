"""Gradient flow diagnostic tool for SeaDiff / DGFA-SeaDiff.

Verifies that all active submodules in A0-A6 receive non-zero, finite gradients
during backpropagation, and that gradients flow back to physical / degradation inputs.

Submodules audited:
  1. Beta Predictor
  2. Degradation Encoder
  3. FiLM (enc_films, dec_films)
  4. Cross Attention (cross_attns)
  5. Frequency Block (freq_block)
  6. Depth/Degradation Attention (depth_attns)
  7. Gated Skip (gated_skips)
  8. Denoiser (Backbone U-Net)

Usage:
  python tools/gradient_flow.py --config configs/ablation_A6.yml
  python tools/gradient_flow.py --ablation A6
  python tools/gradient_flow.py --all_ablations
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loss.losses import CombinedLoss
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.schedule import Schedule
from src.config import load_config
from utils.perceptual_loss import PerceptualLoss


def get_submodule_groups(model: nn.Module) -> Dict[str, List[nn.Module]]:
    """Partition model into the 8 canonical audit groups."""
    groups = {
        "Beta Predictor": [],
        "Degradation Encoder": [],
        "FiLM": [],
        "Cross Attention": [],
        "Frequency Block": [],
        "Depth/Degradation Attention": [],
        "Gated Skip": [],
        "Denoiser": [],
    }

    # 1. Beta Predictor
    if hasattr(model, "beta_predictor") and model.beta_predictor is not None:
        groups["Beta Predictor"].append(model.beta_predictor)

    # 2. Degradation Encoder
    if hasattr(model, "degr_encoder") and model.degr_encoder is not None:
        groups["Degradation Encoder"].append(model.degr_encoder)

    # Denoiser submodules
    denoiser = getattr(model, "denoiser", None)
    if denoiser is not None:
        # Check for DGFA specific hooks
        dgfa_hooks = set()

        # FiLM
        if hasattr(denoiser, "enc_films"):
            dgfa_hooks.add(id(denoiser.enc_films))
            for m in denoiser.enc_films:
                if m is not None and not isinstance(m, nn.Identity):
                    groups["FiLM"].append(m)
                    dgfa_hooks.add(id(m))
        if hasattr(denoiser, "dec_films"):
            dgfa_hooks.add(id(denoiser.dec_films))
            for m in denoiser.dec_films:
                if m is not None and not isinstance(m, nn.Identity):
                    groups["FiLM"].append(m)
                    dgfa_hooks.add(id(m))

        # Cross Attention
        if hasattr(denoiser, "cross_attns"):
            dgfa_hooks.add(id(denoiser.cross_attns))
            for m in denoiser.cross_attns:
                if m is not None and not isinstance(m, nn.Identity):
                    groups["Cross Attention"].append(m)
                    dgfa_hooks.add(id(m))

        # Frequency Block
        if hasattr(denoiser, "freq_block"):
            dgfa_hooks.add(id(denoiser.freq_block))
            m = denoiser.freq_block
            if m is not None and not isinstance(m, nn.Identity):
                groups["Frequency Block"].append(m)
                dgfa_hooks.add(id(m))

        # Depth / Degradation Attention
        if hasattr(denoiser, "depth_attns"):
            dgfa_hooks.add(id(denoiser.depth_attns))
            for m in denoiser.depth_attns:
                if m is not None and not isinstance(m, nn.Identity):
                    groups["Depth/Degradation Attention"].append(m)
                    dgfa_hooks.add(id(m))

        # Gated Skip
        if hasattr(denoiser, "gated_skips"):
            dgfa_hooks.add(id(denoiser.gated_skips))
            for m in denoiser.gated_skips:
                if m is not None and not isinstance(m, nn.Identity):
                    groups["Gated Skip"].append(m)
                    dgfa_hooks.add(id(m))

        # Encoder projs (A1)
        if hasattr(denoiser, "encoder_projs"):
            dgfa_hooks.add(id(denoiser.encoder_projs))
            for m in denoiser.encoder_projs:
                if m is not None and not isinstance(m, nn.Identity):
                    # Considered part of degradation encoder injection pathway
                    groups["Degradation Encoder"].append(m)
                    dgfa_hooks.add(id(m))

        # Denoiser Backbone: modules not in dgfa_hooks
        for child_name, child in denoiser.named_children():
            if id(child) not in dgfa_hooks:
                # If it's a ModuleList (like down, up), check its children
                if isinstance(child, nn.ModuleList):
                    for sub in child:
                        if sub is not None and id(sub) not in dgfa_hooks and not isinstance(sub, nn.Identity):
                            groups["Denoiser"].append(sub)
                elif child is not None:
                    groups["Denoiser"].append(child)

    return groups


def audit_module_gradients(
    name: str, modules: List[nn.Module], is_enabled: bool
) -> Dict[str, any]:
    """Compute gradient flow statistics for a list of modules."""
    params = []
    for m in modules:
        if m is not None and hasattr(m, "parameters"):
            params.extend([p for p in m.parameters()])

    total_params = sum(p.numel() for p in params)
    trainable_params = sum(p.numel() for p in params if p.requires_grad)

    if not is_enabled or trainable_params == 0:
        return {
            "name": name,
            "is_enabled": is_enabled,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "params_with_grad": 0,
            "mean_abs_grad": 0.0,
            "max_abs_grad": 0.0,
            "zero_grad": True,
            "has_nan": False,
            "has_inf": False,
            "status": "DISABLED",
        }

    grads = []
    params_with_grad_count = 0
    has_nan = False
    has_inf = False

    for p in params:
        if not p.requires_grad:
            continue
        if p.grad is not None:
            g = p.grad.detach()
            if torch.isnan(g).any().item():
                has_nan = True
            if torch.isinf(g).any().item():
                has_inf = True
            abs_g = g.abs()
            if abs_g.sum().item() > 0:
                params_with_grad_count += p.numel()
            grads.append(abs_g.view(-1))

    if len(grads) == 0:
        return {
            "name": name,
            "is_enabled": is_enabled,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "params_with_grad": 0,
            "mean_abs_grad": 0.0,
            "max_abs_grad": 0.0,
            "zero_grad": True,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "status": "FAIL (No Gradients)",
        }

    all_grads = torch.cat(grads)
    mean_abs_grad = all_grads.mean().item()
    max_abs_grad = all_grads.max().item()
    zero_grad = bool(max_abs_grad == 0.0 or params_with_grad_count == 0)

    # Determine status
    if has_nan:
        status = "FAIL (NaN Gradients)"
    elif has_inf:
        status = "FAIL (Inf Gradients)"
    elif zero_grad:
        status = "FAIL (Zero Gradients)"
    elif params_with_grad_count < trainable_params:
        status = f"WARN ({params_with_grad_count}/{trainable_params} params)"
    else:
        status = "PASS"

    return {
        "name": name,
        "is_enabled": is_enabled,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "params_with_grad": params_with_grad_count,
        "mean_abs_grad": mean_abs_grad,
        "max_abs_grad": max_abs_grad,
        "zero_grad": zero_grad,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "status": status,
    }


def run_gradient_flow_diagnostic(
    config_path: str,
    device: str = "cpu",
    batch_size: int = 2,
    image_size: int = 64,
) -> Tuple[bool, Dict[str, any]]:
    """Run single backward pass and audit gradient flow across all modules."""
    cfg = load_config(config_path)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    model = build_model_from_config(cfg).to(dev)
    model.train()

    # Schedule & diffusion
    schedule = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
    diffusion = GaussianDiffusion(model.denoiser, cfg.TIMESTEPS, schedule).to(dev)

    # Perceptual & combined loss
    perceptual = PerceptualLoss(device=dev).to(dev)
    criterion = CombinedLoss(
        base=cfg.LOSS,
        use_perceptual=True,
        perceptual_weight=0.1,
        perceptual=perceptual,
        use_frequency=False,
        use_color=False,
        use_edge=False,
    )

    # Synthetic batch
    b, h, w = batch_size, image_size, image_size
    condition = torch.rand(b, 3, h, w, device=dev, requires_grad=True)
    gt = torch.rand(b, 3, h, w, device=dev)
    depth = torch.rand(b, 1, h, w, device=dev, requires_grad=True)
    hist = torch.rand(b, 3, h, w, device=dev)
    t = torch.randint(0, cfg.TIMESTEPS, (b,), device=dev).long()

    # Forward pass
    intermediate_grads = {}
    if hasattr(model, "compute_priors"):
        priors = model.compute_priors(condition, hist, depth, use_fast_A=True)
        # Register retain_grad on intermediate tensors to verify physical input gradients
        priors["J"].retain_grad()
        priors["t_direct"].retain_grad()
        priors["depth01"].retain_grad()
        if priors["degr_list"] is not None:
            for d_idx, d_t in enumerate(priors["degr_list"]):
                d_t.retain_grad()

        noisy_image, noise_ref = diffusion.noisy_image(t, gt)
        cond_det = condition.detach()
        x_cat = torch.cat((noisy_image, cond_det, priors["J"], hist), dim=1)
        denoised = model.denoiser(x_cat, t, priors["degr_list"], priors["depth01"])
        output = denoised
    else:
        J, noise_ref, denoised, T_direct, T_scatter = model(
            gt, condition, hist, depth, t, diffusion, use_fast_A=True
        )
        output = denoised
        priors = None

    target = gt if getattr(cfg, "PRE_ORI", True) else noise_ref
    loss, _ = criterion(output, target)

    # Backward pass
    model.zero_grad()
    loss.backward()

    # Check intermediate physical gradient flow
    if priors is not None:
        j_grad_norm = priors["J"].grad.abs().sum().item() if priors["J"].grad is not None else 0.0
        td_grad_norm = priors["t_direct"].grad.abs().sum().item() if priors["t_direct"].grad is not None else 0.0
        depth_grad_norm = priors["depth01"].grad.abs().sum().item() if priors["depth01"].grad is not None else 0.0
        degr_grad_norms = []
        if priors["degr_list"] is not None:
            for d_idx, d_t in enumerate(priors["degr_list"]):
                gn = d_t.grad.abs().sum().item() if d_t.grad is not None else 0.0
                degr_grad_norms.append(gn)
        intermediate_grads = {
            "J_grad_active": j_grad_norm > 0.0,
            "T_direct_grad_active": td_grad_norm > 0.0,
            "depth01_grad_active": depth_grad_norm > 0.0,
            "degr_list_grad_active": any(gn > 0.0 for gn in degr_grad_norms) if degr_grad_norms else None,
        }

    # Determine which modules are enabled in this configuration
    model_type = getattr(cfg, "MODEL_TYPE", "dgfa").lower()
    is_seadiff = (model_type == "seadiff")

    enabled_flags = {
        "Beta Predictor": True,
        "Degradation Encoder": not is_seadiff and bool(getattr(cfg, "USE_DEGRADATION_ENCODER", True)),
        "FiLM": not is_seadiff and bool(getattr(cfg, "USE_DEGRADATION_FILM", True)),
        "Cross Attention": not is_seadiff and bool(getattr(cfg, "USE_CROSS_ATTENTION", True)),
        "Frequency Block": not is_seadiff and bool(getattr(cfg, "USE_FREQUENCY_BLOCK", getattr(cfg, "USE_FREQUENCY_BRANCH", True))),
        "Depth/Degradation Attention": not is_seadiff and bool(getattr(cfg, "USE_DEPTH_DEGRADATION_ATTENTION", getattr(cfg, "USE_DEPTH_ATTENTION", True))),
        "Gated Skip": not is_seadiff and bool(getattr(cfg, "USE_GATED_SKIP", True)),
        "Denoiser": True,
    }

    groups = get_submodule_groups(model)
    audit_results = {}
    overall_pass = True

    for name, modules in groups.items():
        is_en = enabled_flags.get(name, False)
        res = audit_module_gradients(name, modules, is_en)
        audit_results[name] = res
        if is_en and ("FAIL" in res["status"]):
            overall_pass = False

    return overall_pass, {
        "config": config_path,
        "device": str(dev),
        "loss": loss.item(),
        "modules": audit_results,
        "intermediate_grads": intermediate_grads,
    }


def print_audit_report(results: Dict[str, any]):
    """Print beautifully formatted gradient audit table."""
    print("\n" + "=" * 92)
    print(f"GRADIENT FLOW AUDIT REPORT: {results['config']} (Device: {results['device']})")
    print(f"Loss: {results['loss']:.6f}")
    print("=" * 92)
    header = f"{'Module':<28} | {'Params':>9} | {'Trainable':>9} | {'Grad Params':>11} | {'Mean |Grad|':>11} | {'Status'}"
    print(header)
    print("-" * 92)

    for name, r in results["modules"].items():
        if r["status"] == "DISABLED":
            line = f"{name:<28} | {r['total_params']:9d} | {r['trainable_params']:9d} | {'--':>11} | {'--':>11} | {r['status']}"
        else:
            line = (
                f"{name:<28} | "
                f"{r['total_params']:9d} | "
                f"{r['trainable_params']:9d} | "
                f"{r['params_with_grad']:11d} | "
                f"{r['mean_abs_grad']:11.4e} | "
                f"{r['status']}"
            )
        print(line)
    print("-" * 92)

    if results["intermediate_grads"]:
        print("Physical / Degradation Feature Gradients:")
        for k, v in results["intermediate_grads"].items():
            print(f"  - {k:<26}: {'ACTIVE' if v else ('INACTIVE' if v is False else 'N/A')}")
    print("=" * 92)


def main():
    parser = argparse.ArgumentParser(description="Gradient Flow Diagnostic for DGFA-SeaDiff.")
    parser.add_argument("--config", type=str, default="configs/ablation_A6.yml", help="Path to config file")
    parser.add_argument("--ablation", type=str, default=None, help="Shortcut: A0, A1, ..., A6")
    parser.add_argument("--all_ablations", action="store_true", help="Run audit across A0 to A6")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:0)")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--image_size", type=int, default=64, help="Image resolution for test")
    args = parser.parse_args()

    if args.all_ablations:
        all_passed = True
        print("\n==================================================")
        print("RUNNING GRADIENT FLOW ACROSS FULL ABLATION SUITE (A0-A6)")
        print("==================================================")
        for abl in ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]:
            cfg_p = f"configs/ablation_{abl}.yml"
            ok, res = run_gradient_flow_diagnostic(cfg_p, device=args.device, batch_size=args.batch_size, image_size=args.image_size)
            print_audit_report(res)
            if not ok:
                all_passed = False
        print(f"\nALL ABLATIONS SUMMARY: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
        sys.exit(0 if all_passed else 1)

    config_path = args.config
    if args.ablation is not None:
        config_path = f"configs/ablation_{args.ablation.upper()}.yml"

    ok, res = run_gradient_flow_diagnostic(config_path, device=args.device, batch_size=args.batch_size, image_size=args.image_size)
    print_audit_report(res)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
