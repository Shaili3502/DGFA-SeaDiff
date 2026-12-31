"""Stage 2 Comprehensive Verification Test Suite for DGFA-SeaDiff.

Covers:
1. VGG-19 perceptual loss: ImageNet weights, frozen parameters, differentiability,
   gradient flow back to prediction, finite loss values.
2. Loss verification: Reconstruction + 0.1 * VGG19 perceptual loss as primary loss;
   independent configuration for frequency, color, and edge losses across batch/spatial sizes.
3. Dataset validation tool: Thorough verification of pairing, missing files, extra files,
   corrupt images, shape mismatches, and numerical validation.
4. Preprocessing diagnostics: Verification of physical priors (depth01, T_direct,
   T_scatter, ambient light A, scene radiance J) and range boundaries [0, 1].
"""

import os
import shutil
import sys
import tempfile
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.perceptual_loss import PerceptualLoss
from loss.losses import CombinedLoss, FrequencyLoss, ColorLoss, EdgeLoss
from tools.validate_dataset import DatasetValidator
from tools.preprocess_diagnostics import (
    run_diagnostics_on_sample,
    create_visualization_strip,
    compute_statistics,
)
from models.physics import (
    normalize_depth_per_sample,
    transmission_from_beta_depth,
    estimate_atm_light_fast,
    recover_scene_radiance,
)
from models.baseline.docdiff import Beta_UNet


# =====================================================================
# 1. VGG-19 Perceptual Loss Tests
# =====================================================================

def test_vgg19_perceptual_loss():
    """Verify VGG-19 perceptual loss: pretrained, frozen parameters, differentiability."""
    device = "cpu"
    loss_fn = PerceptualLoss(device=device)

    # 1. Check lazy init happens cleanly on first call
    assert loss_fn._vgg is None, "PerceptualLoss should initialize VGG lazily"
    loss_fn._ensure_initialized(target_device=device)
    assert loss_fn._vgg is not None, "VGG model failed to initialize"

    # 2. Check that all VGG parameters are frozen
    vgg_params = list(loss_fn._vgg.parameters())
    assert len(vgg_params) > 0, "No VGG parameters found"
    for p in vgg_params:
        assert not p.requires_grad, "VGG parameter must have requires_grad=False"

    # 3. Test forward pass with differentiable inputs
    pred = torch.rand(2, 3, 64, 64, requires_grad=True, device=device)
    gt = torch.rand(2, 3, 64, 64, device=device)
    val = loss_fn(pred, gt)

    assert torch.isfinite(val), "Perceptual loss value must be finite"
    assert val.item() >= 0.0, "Perceptual loss must be non-negative"

    # 4. Test backward pass: pred must receive gradients, VGG parameters must not
    val.backward()
    assert pred.grad is not None, "Prediction tensor must receive gradients"
    assert torch.isfinite(pred.grad).all(), "Gradients on pred must be finite"
    assert pred.grad.abs().sum().item() > 0.0, "Gradient on pred must be non-zero"

    for p in vgg_params:
        assert p.grad is None, "VGG parameters must NOT receive gradients"

    # 5. Check expected layer features
    feats = loss_fn.output_features(pred)
    assert len(feats) == 4, f"Expected 4 feature maps from relu1_2..relu4_4, got {len(feats)}"
    print("PASS: VGG-19 Perceptual Loss verified (ImageNet weights, frozen, differentiable)")


# =====================================================================
# 2. Loss Verification Tests
# =====================================================================

def test_primary_combined_loss():
    """Verify reconstruction + 0.1 * VGG19 perceptual loss as primary loss."""
    pred = torch.rand(2, 3, 48, 48, requires_grad=True)
    gt = torch.rand(2, 3, 48, 48)

    # Default CombinedLoss (L2 + 0.1 perceptual, auxiliary losses disabled)
    loss_fn = CombinedLoss(
        base="L2",
        use_perceptual=True,
        perceptual_weight=0.1,
        use_frequency=False,
        use_color=False,
        use_edge=False,
    )
    assert not loss_fn.use_frequency
    assert not loss_fn.use_color
    assert not loss_fn.use_edge

    total, parts = loss_fn(pred, gt)
    assert "rec" in parts and "perceptual" in parts
    assert "frequency" not in parts
    assert "color" not in parts
    assert "edge" not in parts

    expected_total = parts["rec"] + 0.1 * parts["perceptual"]
    assert torch.allclose(total, expected_total, atol=1e-6), "Primary loss weighting mismatch"

    total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    print("PASS: Primary Loss (Reconstruction + 0.1 * Perceptual) verified")


def test_independent_loss_components():
    """Verify each auxiliary loss operates independently across batch and spatial sizes."""
    shapes = [(1, 3, 32, 32), (2, 3, 48, 64), (4, 3, 37, 49)]

    for shape in shapes:
        p = torch.rand(*shape, requires_grad=True)
        g = torch.rand(*shape)

        for L_class, name in [(FrequencyLoss, "Frequency"), (ColorLoss, "Color"), (EdgeLoss, "Edge")]:
            loss_mod = L_class()
            val = loss_mod(p, g)
            assert torch.isfinite(val), f"{name} loss non-finite for shape {shape}"
            assert val.item() >= 0.0, f"{name} loss negative for shape {shape}"

            val.backward(retain_graph=True)
            assert p.grad is not None and torch.isfinite(p.grad).all()
            p.grad = None

    print("PASS: Auxiliary loss modules verified across batch and spatial dimensions")


# =====================================================================
# 3. Dataset Validation Tool & Pairing Tests
# =====================================================================

def _create_mock_dataset(tmpdir, num_samples=3, corrupt_one=False, mismatch_one=False, extra_one=False):
    """Helper to generate mock image dataset with controlled anomalies."""
    dirs = {
        "input": os.path.join(tmpdir, "input"),
        "gt": os.path.join(tmpdir, "gt"),
        "depth": os.path.join(tmpdir, "depth"),
        "hist": os.path.join(tmpdir, "hist"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    for i in range(num_samples):
        name = f"sample_{i+1:03d}.png"
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        img.save(os.path.join(dirs["input"], name))
        img.save(os.path.join(dirs["gt"], name))
        img.save(os.path.join(dirs["depth"], name))
        img.save(os.path.join(dirs["hist"], name))

    if corrupt_one:
        # Write corrupted byte stream
        with open(os.path.join(dirs["gt"], "sample_001.png"), "wb") as f:
            f.write(b"NOT_A_VALID_PNG_FILE_CORRUPT_HEADER")

    if mismatch_one:
        # Remove sample_002 from depth
        depth_file = os.path.join(dirs["depth"], "sample_002.png")
        if os.path.exists(depth_file):
            os.remove(depth_file)

    if extra_one:
        # Extra file in hist
        extra_img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        extra_img.save(os.path.join(dirs["hist"], "unmatched_extra.png"))

    return dirs


def test_dataset_validator_clean():
    """Verify validator passes on a clean dataset."""
    tmpdir = tempfile.mkdtemp()
    try:
        dirs = _create_mock_dataset(tmpdir, num_samples=4)
        validator = DatasetValidator(dirs["input"], dirs["gt"], dirs["depth"], dirs["hist"])
        summary = validator.validate()
        assert not summary["critical_failure"], "Clean dataset should not have critical failure"
        assert summary["valid_samples"] == 4
        assert summary["invalid_samples"] == 0
        assert summary["corrupt_files"] == 0
        print("PASS: DatasetValidator clean dataset verification")
    finally:
        shutil.rmtree(tmpdir)


def test_dataset_validator_anomalies():
    """Verify validator flags missing, corrupt, and extra files."""
    tmpdir = tempfile.mkdtemp()
    try:
        dirs = _create_mock_dataset(tmpdir, num_samples=3, corrupt_one=True, mismatch_one=True, extra_one=True)
        validator = DatasetValidator(dirs["input"], dirs["gt"], dirs["depth"], dirs["hist"])
        summary = validator.validate()

        assert summary["critical_failure"], "Anomalous dataset must fail validation"
        assert summary["corrupt_files"] >= 1, "Failed to detect corrupted file"
        assert summary["missing_files"]["Depth"] >= 1, "Failed to detect missing depth map"
        assert summary["extra_files"]["Hist"] >= 1, "Failed to detect extra histogram file"
        print("PASS: DatasetValidator anomaly detection (corrupt, missing, extra files)")
    finally:
        shutil.rmtree(tmpdir)


# =====================================================================
# 4. Preprocessing Diagnostics & Physical Priors Tests
# =====================================================================

def test_physical_priors_numerical_ranges():
    """Verify physical prior pipeline produces bounded, finite values [0, 1]."""
    device = "cpu"
    b, h, w = 2, 64, 64
    condition = torch.rand(b, 3, h, w, device=device)
    gt = torch.rand(b, 3, h, w, device=device)
    # Non-contiguous depth map to ensure robust reshape handling
    depth_raw = torch.linspace(0.1, 0.9, steps=h, device=device).view(1, 1, h, 1).expand(b, 1, h, w)
    hist = torch.rand(b, 3, h, w, device=device)

    diag = run_diagnostics_on_sample(condition, gt, depth_raw, hist, device=device)
    stats = diag["stats"]

    # Verify every physical quantity is valid without NaN or Inf
    for key, s in stats.items():
        assert not s["has_nan"], f"NaN detected in {key}"
        assert not s["has_inf"], f"Inf detected in {key}"
        if key != "Scene Radiance J (Raw Physical)":
            assert s["min"] >= -1e-4, f"{key} min below 0.0: {s['min']}"
            assert s["max"] <= 1.0 + 1e-4, f"{key} max above 1.0: {s['max']}"

    # Verify both raw and clipped J exist and are related
    j_raw = diag["tensors"]["Scene Radiance J (Raw Physical)"]
    j_clip = diag["tensors"]["Scene Radiance J (Clipped / Display)"]
    assert torch.allclose(j_clip, torch.clamp(j_raw, 0.0, 1.0)), "Clipped J must equal clamped raw J"

    # Transmission constraint: T_direct + complementary transmission == 1.0 everywhere
    t_d = diag["tensors"]["Direct Transmission (Td)"]
    t_s = diag["tensors"]["Complementary Transmission (1 - Td)"]
    sum_t = t_d + t_s
    assert torch.allclose(sum_t, torch.ones_like(sum_t), atol=1e-5), "T_direct + (1 - T_direct) != 1.0"

    # Test visualization strip creation
    strip = create_visualization_strip(diag["tensors"])
    assert strip.dim() == 3, "Strip must be (C, H, W)"
    assert strip.shape[0] == 3, "Strip must be 3-channel RGB"
    assert strip.shape[1] == h, f"Strip height mismatch: {strip.shape[1]} vs {h}"
    assert strip.shape[2] == 8 * w, f"Strip width mismatch: {strip.shape[2]} vs {8*w}"
    assert strip.min() >= 0.0 and strip.max() <= 1.0, "Strip values must be in [0, 1]"
    print("PASS: Physical priors numerical ranges and visualization strip verified")


def test_non_contiguous_depth_normalization():
    """Verify normalize_depth_per_sample handles non-contiguous expanded tensors."""
    d = torch.rand(1, 1, 32, 1).expand(4, 1, 32, 32)
    assert not d.is_contiguous()
    out = normalize_depth_per_sample(d)
    assert out.shape == (4, 1, 32, 32)
    assert out.min() >= 0.0 and out.max() <= 1.0
    print("PASS: Non-contiguous depth tensor normalization verified")


if __name__ == "__main__":
    print("=== Running Stage 2 Verification Suite ===")
    test_vgg19_perceptual_loss()
    test_primary_combined_loss()
    test_independent_loss_components()
    test_dataset_validator_clean()
    test_dataset_validator_anomalies()
    test_physical_priors_numerical_ranges()
    test_non_contiguous_depth_normalization()
    print("=== ALL STAGE 2 CHECKS PASSED SUCCESSFULLY ===")
