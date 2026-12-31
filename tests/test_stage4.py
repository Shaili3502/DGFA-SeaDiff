"""Stage 4 Test Suite: Checkpointing, Metrics Correctness, and Evaluation Pipeline.

Covers:
  1. Checkpoint save/load integrity with full metadata
  2. Optimizer state restoration (momentum/variance buffers)
  3. Scheduler state restoration
  4. Iteration counter restoration
  5. RNG state restoration (Python, NumPy, PyTorch CPU)
  6. Corrupted/missing checkpoint handling
  7. Metric correctness on known synthetic examples
  8. Image range handling ([0, 1] float vs [0, 255] uint8)
  9. A0 evaluation execution
  10. A6 evaluation execution
  11. Deterministic evaluation ordering
  12. CSV and JSON result generation
"""

import csv
import json
import math
import os
import random
import sys
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.dgfa.docdiff import build_model_from_config
from src.checkpoint import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from src.config import load_config
from tools.evaluate import EvaluationImageDataset, run_evaluation
from utils.metrics import (
    aggregate_metric_statistics,
    compute_all_metrics,
    mse100,
    psnr,
    rgb_to_cielab,
    ssim,
    uciqe,
    uiqm,
    uranker,
)


# -----------------------------------------------------------------------------
# 1-6: Checkpointing Tests
# -----------------------------------------------------------------------------
def test_checkpoint_save_load_complete():
    """Verify save_checkpoint and load_checkpoint preserve model weights and metadata."""
    cfg = load_config("configs/ablation/A6_full_dgfa.yml")
    model = build_model_from_config(cfg)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    ckpt_path = "diagnostics/stage4_test/full_ckpt.pt"
    save_checkpoint(
        ckpt_path,
        network=model,
        optimizer=optimizer,
        iteration=125,
        epoch=2,
        best_metric=1.42,
        config=cfg,
        ablation="A6",
    )
    assert os.path.isfile(ckpt_path), "Checkpoint file was not created"

    # Fresh model & optimizer
    new_model = build_model_from_config(cfg)
    new_opt = optim.AdamW(new_model.parameters(), lr=1e-4)

    info = load_checkpoint(ckpt_path, network=new_model, optimizer=new_opt, device="cpu")
    assert info["iteration"] == 125
    assert info["epoch"] == 2
    assert info["best_metric"] == 1.42
    assert info["ablation"] == "A6"
    assert not info["is_legacy"]

    # Parameter equality
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), new_model.named_parameters()):
        assert torch.equal(p1, p2), f"Weight mismatch in {n1}"
    print("PASS: Complete checkpoint save/load verified")


def test_optimizer_state_restoration():
    """Verify optimizer momentum and variance buffers are accurately restored."""
    cfg = load_config("configs/ablation/A0_seadiff_baseline.yml")
    model = build_model_from_config(cfg)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    # Execute dummy step to populate Adam state (exp_avg, exp_avg_sq, step)
    x = torch.rand(2, 3, 32, 32)
    loss = model.beta_predictor(x).sum()
    loss.backward()
    optimizer.step()

    # Check optimizer has populated states
    assert len(optimizer.state) > 0, "Optimizer state must not be empty after step"

    ckpt_path = "diagnostics/stage4_test/opt_ckpt.pt"
    save_checkpoint(ckpt_path, network=model, optimizer=optimizer, iteration=10)

    # Fresh optimizer
    new_model = build_model_from_config(cfg)
    new_opt = optim.AdamW(new_model.parameters(), lr=1e-3)
    assert len(new_opt.state) == 0, "Fresh optimizer must have empty state before load"

    load_checkpoint(ckpt_path, network=new_model, optimizer=new_opt)
    assert len(new_opt.state) > 0, "Optimizer state was not restored"

    # Verify state buffer values match
    for p_orig, p_new in zip(model.parameters(), new_model.parameters()):
        if p_orig in optimizer.state:
            st_orig = optimizer.state[p_orig]
            st_new = new_opt.state[p_new]
            assert torch.equal(st_orig["exp_avg"], st_new["exp_avg"])
            assert torch.equal(st_orig["exp_avg_sq"], st_new["exp_avg_sq"])
            assert st_orig["step"] == st_new["step"]
    print("PASS: Optimizer momentum/variance buffer restoration verified")


def test_scheduler_state_restoration():
    """Verify learning rate scheduler state is saved and restored."""
    model = nn.Linear(10, 2)
    optimizer = optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Step optimizer and scheduler 3 times
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    cur_lr = scheduler.get_last_lr()[0]

    ckpt_path = "diagnostics/stage4_test/sched_ckpt.pt"
    save_checkpoint(ckpt_path, network=model, optimizer=optimizer, scheduler=scheduler, iteration=3)

    # Fresh setup
    model2 = nn.Linear(10, 2)
    opt2 = optim.AdamW(model2.parameters(), lr=1e-2)
    sched2 = optim.lr_scheduler.StepLR(opt2, step_size=5, gamma=0.5)

    load_checkpoint(ckpt_path, network=model2, optimizer=opt2, scheduler=sched2)
    assert sched2.last_epoch == 3, f"Scheduler last_epoch mismatch: {sched2.last_epoch}"
    assert sched2.get_last_lr()[0] == cur_lr, "Restored scheduler LR mismatch"
    print("PASS: Scheduler state restoration verified")


def test_rng_state_restoration():
    """Verify RNG state restoration reproduces exact pseudorandom sequences."""
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)

    state = capture_rng_state()

    # Draw random numbers
    py_rand1 = [random.random() for _ in range(5)]
    np_rand1 = np.random.rand(5).tolist()
    th_rand1 = torch.rand(5).tolist()

    # Restore RNG
    restore_rng_state(state)

    # Draw numbers again; should be strictly identical
    py_rand2 = [random.random() for _ in range(5)]
    np_rand2 = np.random.rand(5).tolist()
    th_rand2 = torch.rand(5).tolist()

    assert py_rand1 == py_rand2, "Python RNG failed exact reproduction"
    assert np_rand1 == np_rand2, "NumPy RNG failed exact reproduction"
    assert th_rand1 == th_rand2, "PyTorch CPU RNG failed exact reproduction"
    print("PASS: Python, NumPy, and PyTorch RNG state restoration verified")


def test_missing_and_corrupted_checkpoint():
    """Verify clean errors on missing and corrupted checkpoint paths."""
    with pytest.raises(FileNotFoundError):
        load_checkpoint("non_existent_file_xyz_123.pt")

    corrupted_path = "diagnostics/stage4_test/corrupted.pt"
    os.makedirs(os.path.dirname(corrupted_path), exist_ok=True)
    with open(corrupted_path, "wb") as f:
        f.write(b"NOT_A_VALID_TORCH_FILE_HEADER")

    with pytest.raises(ValueError):
        load_checkpoint(corrupted_path)
    print("PASS: Missing and corrupted checkpoint error handling verified")


# -----------------------------------------------------------------------------
# 7-8: Metrics Tests
# -----------------------------------------------------------------------------
def test_metrics_on_known_synthetic_examples():
    """Verify PSNR, SSIM, and MSE100 produce exact values on known test pairs."""
    # 1. Identical images -> PSNR = 100, SSIM = 1.0, MSE100 = 0.0
    img = torch.rand(1, 3, 64, 64)
    val_psnr = psnr(img, img)
    val_ssim = ssim(img, img)
    val_mse = mse100(img, img)

    assert val_psnr == 100.0 or val_psnr > 80.0, f"Expected near-infinite PSNR for identical images, got {val_psnr}"
    assert abs(val_ssim - 1.0) < 1e-4, f"Expected SSIM 1.0 for identical images, got {val_ssim}"
    assert val_mse == 0.0, f"Expected MSE100 0.0 for identical images, got {val_mse}"

    # 2. Inverted black/white images -> maximum error
    ones = torch.ones(1, 3, 64, 64)
    zeros = torch.zeros(1, 3, 64, 64)
    val_psnr_inv = psnr(ones, zeros)
    val_ssim_inv = ssim(ones, zeros)
    val_mse_inv = mse100(ones, zeros)

    assert abs(val_psnr_inv - 0.0) < 1e-4, f"Expected PSNR 0 for opposite extremes, got {val_psnr_inv}"
    assert val_ssim_inv < 0.1, f"Expected near-zero SSIM for opposite extremes, got {val_ssim_inv}"
    assert abs(val_mse_inv - 100.0) < 1e-4, f"Expected MSE100 100.0 for opposite extremes, got {val_mse_inv}"
    print("PASS: Metrics correctness on known synthetic cases verified")


def test_metrics_range_and_color_conversions():
    """Verify metrics handle both [0, 1] float and [0, 255] uint8 without distortion."""
    # Float [0, 1]
    img_flt = np.random.rand(64, 64, 3).astype(np.float32)
    # UInt8 [0, 255]
    img_u8 = (img_flt * 255.0).astype(np.uint8)

    # CIELAB conversion check
    L1, a1, b1 = rgb_to_cielab(img_flt)
    L2, a2, b2 = rgb_to_cielab(img_u8)

    # Should match up to uint8 discretization
    assert np.allclose(L1, L2, atol=1.5), "CIELAB L mismatch between float and uint8"
    assert np.allclose(a1, a2, atol=1.5), "CIELAB a mismatch between float and uint8"
    assert np.allclose(b1, b2, atol=1.5), "CIELAB b mismatch between float and uint8"

    # UCIQE and UIQM should return finite positive values on both formats
    u_flt = uciqe(img_flt)
    u_u8 = uciqe(img_u8)
    assert not math.isnan(u_flt) and u_flt > 0
    assert not math.isnan(u_u8) and u_u8 > 0
    assert abs(u_flt - u_u8) < 0.1, f"UCIQE discrepancy: {u_flt} vs {u_u8}"

    q_flt = uiqm(img_flt)
    q_u8 = uiqm(img_u8)
    assert not math.isnan(q_flt) and q_flt > 0
    assert not math.isnan(q_u8) and q_u8 > 0
    print("PASS: Image range handling and CIELAB color conversion verified")


def test_uranker_scientific_limitation():
    """Verify URanker explicitly raises NotImplementedError instead of fabricating approximations."""
    with pytest.raises(NotImplementedError) as exc_info:
        uranker(torch.rand(1, 3, 32, 32))
    assert "scientific integrity" in str(exc_info.value).lower()
    print("PASS: URanker scientific limitation verified (raises actionable NotImplementedError)")


# -----------------------------------------------------------------------------
# 9-12: Evaluation Pipeline Tests
# -----------------------------------------------------------------------------
def test_evaluation_pipeline_a0_and_a6():
    """Verify evaluation runs cleanly on both A0 and A6 and exports CSV and JSON."""
    dataset = EvaluationImageDataset(num_synthetic=4, image_size=32, seed=99)

    out_a0 = "diagnostics/stage4_test/eval_A0"
    out_a6 = "diagnostics/stage4_test/eval_A6"

    res_a0 = run_evaluation("configs/ablation/A0_seadiff_baseline.yml", dataset=dataset, device="cpu", output_dir=out_a0)
    res_a6 = run_evaluation("configs/ablation/A6_full_dgfa.yml", dataset=dataset, device="cpu", output_dir=out_a6)

    assert res_a0["model_name"] == "SeaDiff_A0"
    assert res_a6["model_name"] == "DGFA_SeaDiff_A6"
    assert res_a0["num_images"] == 4
    assert res_a6["num_images"] == 4

    # Verify CSV files exist and contain rows
    for path, res in [(res_a0["csv_path"], res_a0), (res_a6["csv_path"], res_a6)]:
        assert os.path.isfile(path), f"CSV file missing: {path}"
        with open(path, mode="r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            assert len(reader) == 4, f"Expected 4 rows in CSV, got {len(reader)}"
            for row in reader:
                for col in ["PSNR", "SSIM", "MSE100", "UCIQE", "UIQM"]:
                    val = float(row[col])
                    assert not math.isnan(val), f"NaN in CSV {col}"

    # Verify JSON summary files exist and contain mean/std
    for path in [res_a0["json_path"], res_a6["json_path"]]:
        assert os.path.isfile(path), f"JSON file missing: {path}"
        with open(path, mode="r", encoding="utf-8") as f:
            data = json.load(f)
            assert "summary" in data
            for metric in ["PSNR", "SSIM", "MSE100", "UCIQE", "UIQM"]:
                assert metric in data["summary"]
                assert "mean" in data["summary"][metric]
                assert "std" in data["summary"][metric]
    print("PASS: A0 and A6 evaluation pipelines and CSV/JSON exports verified")


def test_deterministic_evaluation_ordering():
    """Verify evaluation dataset preserves deterministic file sorting across multiple runs."""
    d1 = EvaluationImageDataset(num_synthetic=6, image_size=32, seed=77)
    d2 = EvaluationImageDataset(num_synthetic=6, image_size=32, seed=77)

    fnames1 = [d1[i][0] for i in range(len(d1))]
    fnames2 = [d2[i][0] for i in range(len(d2))]
    assert fnames1 == fnames2, "Dataset order must be deterministic"
    assert fnames1 == sorted(fnames1), "Files should be sorted alphabetically"
    print("PASS: Deterministic evaluation ordering verified")
