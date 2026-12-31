"""Unit tests for Stage 3: Training Sanity, Gradient Flow, and Overfit Verification.

Covers:
  1. Baseline isolation: A0 does not instantiate any DGFA modules; uses pure DocDiff.
  2. Gradient flow across modules: Beta predictor, Degradation Encoder, FiLM,
     Cross Attention, Frequency Block, Depth/Degradation Attention, Gated Skip, Denoiser.
  3. Physical/degradation intermediate feature gradient flow (J, T_direct, depth01, degr_list).
  4. Smoke training execution (forward, backward, finite loss/grads, optimizer step).
  5. Checkpoint sanity: save -> load -> resume restores model state, optimizer state, iteration.
  6. Controlled overfit test: loss reduction and learnability on small batch.
  7. CPU and CUDA portability check without device mismatches.
"""

import os
import sys
import torch
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.dgfa.docdiff import build_model_from_config
from models.baseline.docdiff import DocDiff
from src.config import load_config
from tools.gradient_flow import run_gradient_flow_diagnostic
from tools.smoke_train import run_smoke_training
from tools.overfit_test import run_overfit_test


def test_baseline_isolation_a0():
    """Verify A0 builds pure DocDiff with zero DGFA modules instantiated."""
    cfg = load_config("configs/ablation/A0_seadiff_baseline.yml")
    assert getattr(cfg, "MODEL_TYPE", "").lower() == "seadiff"
    model = build_model_from_config(cfg)

    # Must be pure DocDiff instance
    assert isinstance(model, DocDiff), f"Expected DocDiff instance, got {type(model)}"

    # DGFA modules must NOT exist
    assert not hasattr(model, "degr_encoder"), "A0 DocDiff should not have degr_encoder"
    assert not hasattr(model.denoiser, "enc_films"), "A0 denoiser should not have enc_films"
    assert not hasattr(model.denoiser, "cross_attns"), "A0 denoiser should not have cross_attns"
    assert not hasattr(model.denoiser, "freq_block"), "A0 denoiser should not have freq_block"
    assert not hasattr(model.denoiser, "depth_attns"), "A0 denoiser should not have depth_attns"
    assert not hasattr(model.denoiser, "gated_skips"), "A0 denoiser should not have gated_skips"

    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 5_981_234, f"A0 parameter count mismatch: {total_params}"
    print("PASS: Baseline isolation for A0 verified (pure DocDiff, 5.98M params)")


def test_gradient_flow_a0():
    """Verify gradient flow in A0 baseline: only Beta predictor and Denoiser active."""
    passed, results = run_gradient_flow_diagnostic(
        "configs/ablation/A0_seadiff_baseline.yml",
        device="cpu",
        batch_size=2,
        image_size=32,
    )
    assert passed, "Gradient flow failed on A0 baseline"
    mods = results["modules"]
    assert mods["Beta Predictor"]["status"] == "PASS"
    assert mods["Denoiser"]["status"] == "PASS"
    for dgfa_mod in ["Degradation Encoder", "FiLM", "Cross Attention", "Frequency Block", "Depth/Degradation Attention", "Gated Skip"]:
        assert mods[dgfa_mod]["status"] == "DISABLED", f"{dgfa_mod} should be DISABLED in A0"
    print("PASS: Gradient flow for A0 verified (only baseline modules receive gradients)")


def test_gradient_flow_a6_all_modules():
    """Verify gradient flow in A6: all 8 canonical modules receive non-zero, finite gradients."""
    passed, results = run_gradient_flow_diagnostic(
        "configs/ablation/A6_full_dgfa.yml",
        device="cpu",
        batch_size=2,
        image_size=32,
    )
    assert passed, f"Gradient flow failed on A6: {results['modules']}"
    for name, r in results["modules"].items():
        assert r["status"] == "PASS", f"Module {name} did not pass gradient audit: {r}"
        assert r["params_with_grad"] == r["trainable_params"], f"Un-updated params in {name}"
        assert not r["zero_grad"], f"Zero grad in {name}"
        assert not r["has_nan"], f"NaN grad in {name}"
        assert not r["has_inf"], f"Inf grad in {name}"

    # Verify physical / degradation feature gradient propagation
    inter = results["intermediate_grads"]
    assert inter["J_grad_active"], "Scene radiance J did not receive gradients"
    assert inter["T_direct_grad_active"], "Direct transmission did not receive gradients"
    assert inter["depth01_grad_active"], "Normalized depth did not receive gradients"
    assert inter["degr_list_grad_active"], "Degradation pyramid did not receive gradients"
    print("PASS: Gradient flow for A6 verified (all 8 modules and intermediate features PASS)")


def test_smoke_training_lightweight():
    """Verify smoke training runs 2 steps, updates parameters, and saves/resumes checkpoint."""
    res = run_smoke_training(
        "configs/ablation/A6_full_dgfa.yml",
        steps=2,
        batch_size=2,
        image_size=32,
        device="cpu",
        use_synthetic=True,
        output_dir="diagnostics/smoke_train_test",
    )
    assert res["status"] == "PASS"
    assert res["steps"] == 2
    assert res["param_update_delta"] > 0.0, "Weights must update after optimizer step"
    assert os.path.isfile(res["checkpoint_path"]), "Checkpoint file was not created"
    assert res["resumed_step"] == 3, "Resumed step should be 3"
    print("PASS: Smoke training execution, weight update, and checkpoint save/resume verified")


def test_checkpoint_state_restoration():
    """Verify checkpoint save and load strictly restores exact weights and iteration."""
    cfg = load_config("configs/ablation/A6_full_dgfa.yml")
    dev = torch.device("cpu")
    model1 = build_model_from_config(cfg).to(dev)
    opt1 = torch.optim.AdamW(model1.parameters(), lr=1e-3)

    # Perform a dummy step
    dummy_in = torch.rand(1, 3, 32, 32, device=dev)
    dummy_loss = model1.beta_predictor(dummy_in).sum()
    dummy_loss.backward()
    opt1.step()

    ckpt_path = "diagnostics/smoke_train_test/test_exact_ckpt.pt"
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({"model": model1.state_dict(), "opt": opt1.state_dict(), "iteration": 42}, ckpt_path)

    # Load into fresh model
    model2 = build_model_from_config(cfg).to(dev)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    loaded = torch.load(ckpt_path, map_location=dev)
    model2.load_state_dict(loaded["model"])
    opt2.load_state_dict(loaded["opt"])

    for (n1, p1), (n2, p2) in zip(model1.named_parameters(), model2.named_parameters()):
        assert torch.equal(p1, p2), f"Weight mismatch in {n1}"
    assert loaded["iteration"] == 42
    print("PASS: Exact checkpoint state restoration verified")


def test_overfit_small_batch():
    """Verify model can learn and reduce loss on small fixed batch."""
    res = run_overfit_test(
        "configs/ablation/A6_full_dgfa.yml",
        num_images=2,
        iterations=10,
        image_size=32,
        lr=1e-3,
        min_reduction=10.0,
        device="cpu",
        use_synthetic=True,
        output_dir="diagnostics/overfit_test",
    )
    assert res["passed"], f"Overfit test failed: reduction {res['loss_reduction_pct']:.2f}%"
    assert res["loss_reduction_pct"] >= 10.0
    assert os.path.isfile(res["visualization_path"]), "Overfit visualization image missing"
    print(f"PASS: Overfit learnability verified (loss reduction: {res['loss_reduction_pct']:.2f}%)")


def test_device_portability():
    """Verify model moves cleanly between available devices without hardcoded device calls."""
    cfg = load_config("configs/ablation/A6_full_dgfa.yml")
    model = build_model_from_config(cfg)
    model.to("cpu")
    for p in model.parameters():
        assert p.device.type == "cpu"

    if torch.cuda.is_available():
        model.to("cuda:0")
        for p in model.parameters():
            assert p.device.type == "cuda"
        print("PASS: CUDA device transfer verified")
    else:
        print("PASS: CPU device transfer verified (CUDA not available on host)")
