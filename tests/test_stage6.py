"""Stage 6 Test Suite: Controlled Pilot Training and Experiment Readiness.

Tests covering:
  1. Pilot training starts successfully (A0 & A6)
  2. Finite loss (no NaN / Inf)
  3. Finite gradients across active submodules
  4. Optimizer updates model parameters
  5. Checkpoint saving during training
  6. Resume from checkpoint during training
  7. Logging output generation (CSV, JSON, text)
  8. A0 / A6 configuration fairness (identical hyperparameters)
  9. Reproducible seed behavior
  10. No architecture changes during pilot training
"""

import math
import os
import shutil
import tempfile
import pytest
import torch
import numpy as np

from src.config import load_config
from tools.pilot_train import run_pilot_training, verify_checkpoint_resume
from models.dgfa.docdiff import build_model_from_config


# ---------------------------------------------------------------------------
# 1. Pilot Training Starts Successfully
# ---------------------------------------------------------------------------

def test_1_pilot_training_starts_successfully():
    """Verify that pilot training starts and completes cleanly for A0 and A6."""
    temp_dir = tempfile.mkdtemp()
    try:
        for abl in ["A0", "A6"]:
            out_dir = os.path.join(temp_dir, abl)
            res = run_pilot_training(
                {"A0":"configs/ablation/A0_seadiff_baseline.yml","A1":"configs/ablation/A1_plus_dpe.yml","A2":"configs/ablation/A2_plus_dpe_film.yml","A3":"configs/ablation/A3_plus_dpe_film_crossattn.yml","A4":"configs/ablation/A4_plus_dpe_film_crossattn_freq.yml","A5":"configs/ablation/A5_plus_dpe_film_crossattn_freq_spatialattn.yml","A6":"configs/ablation/A6_full_dgfa.yml"}[abl],
                steps=3,
                val_every=3,
                save_every=3,
                batch_size=2,
                image_size=32,
                device="cpu",
                output_dir=out_dir,
            )
            assert res is not None
            assert res["summary"]["total_steps"] == 3
            assert res["summary"]["model_name"] in ("SeaDiff_A0", "DGFA_SeaDiff_A6")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. Finite Loss Check
# ---------------------------------------------------------------------------

def test_2_finite_loss():
    """Verify all loss values are non-NaN, non-Inf, and positive."""
    temp_dir = tempfile.mkdtemp()
    try:
        res = run_pilot_training(
            "configs/ablation/A6_full_dgfa.yml",
            steps=5,
            val_every=5,
            save_every=5,
            batch_size=2,
            image_size=32,
            device="cpu",
            output_dir=temp_dir,
        )
        records = res["logger"].train_records
        assert len(records) == 5
        for r in records:
            loss = r["total_loss"]
            assert not np.isnan(loss) and not np.isinf(loss)
            assert loss > 0.0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. Finite Gradients Check
# ---------------------------------------------------------------------------

def test_3_finite_gradients():
    """Verify gradients across all active submodules are non-zero, finite, and within bounds."""
    temp_dir = tempfile.mkdtemp()
    try:
        res = run_pilot_training(
            "configs/ablation/A6_full_dgfa.yml",
            steps=4,
            val_every=4,
            save_every=4,
            batch_size=2,
            image_size=32,
            device="cpu",
            output_dir=temp_dir,
        )
        for r in res["logger"].train_records:
            gnorm = r["total_grad_norm"]
            assert not np.isnan(gnorm) and not np.isinf(gnorm)
            assert 0.0 < gnorm < 50.0  # well-bounded under clipping

            mod_norms = r.get("module_grad_norms", {})
            for mod_name, norm in mod_norms.items():
                assert not np.isnan(norm) and not np.isinf(norm)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. Optimizer Parameter Updates
# ---------------------------------------------------------------------------

def test_4_optimizer_update():
    """Verify that model parameters are actively updated during training."""
    temp_dir = tempfile.mkdtemp()
    try:
        cfg = load_config("configs/ablation/A0_seadiff_baseline.yml")
        initial_model = build_model_from_config(cfg)
        init_weights = [p.clone().detach() for p in initial_model.parameters()]

        res = run_pilot_training(
            "configs/ablation/A0_seadiff_baseline.yml",
            steps=3,
            val_every=3,
            save_every=3,
            batch_size=2,
            image_size=32,
            device="cpu",
            output_dir=temp_dir,
        )

        trained_model = res["network"]
        deltas = [
            torch.sum(torch.abs(p_cur.detach() - p_init)).item()
            for p_cur, p_init in zip(trained_model.parameters(), init_weights)
        ]
        total_delta = sum(deltas)
        assert total_delta > 0.0, "Model weights failed to update after optimizer steps!"
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. Checkpoint Saving During Training
# ---------------------------------------------------------------------------

def test_5_checkpoint_during_training():
    """Verify checkpoints are saved with complete state dictionaries."""
    temp_dir = tempfile.mkdtemp()
    try:
        res = run_pilot_training(
            "configs/ablation/A0_seadiff_baseline.yml",
            steps=6,
            val_every=3,
            save_every=3,
            batch_size=2,
            image_size=32,
            device="cpu",
            output_dir=temp_dir,
        )
        ckpt_3 = os.path.join(temp_dir, "checkpoint_step_3.pt")
        ckpt_6 = os.path.join(temp_dir, "checkpoint_step_6.pt")
        assert os.path.isfile(ckpt_3), f"Missing checkpoint {ckpt_3}"
        assert os.path.isfile(ckpt_6), f"Missing checkpoint {ckpt_6}"

        sd = torch.load(ckpt_6, map_location="cpu", weights_only=False)
        assert "model_state_dict" in sd
        assert "optimizer_state_dict" in sd
        assert "scheduler_state_dict" in sd
        assert sd["iteration"] == 6
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. Resume From Checkpoint During Training
# ---------------------------------------------------------------------------

def test_6_resume_during_training():
    """Verify exact resumption from checkpoint (Phase 1 -> Step N, Phase 2 -> Step N+M)."""
    temp_dir = tempfile.mkdtemp()
    try:
        result = verify_checkpoint_resume(
            config_path="configs/ablation/A0_seadiff_baseline.yml",
            initial_steps=3,
            resume_steps=3,
            output_dir=temp_dir,
            seed=42,
            device="cpu",
        )
        assert result["status"] == "PASS"
        assert result["final_step"] == 6
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 7. Logging Output Generation
# ---------------------------------------------------------------------------

def test_7_logging_output():
    """Verify all 6 core logging artifacts are created and non-empty."""
    temp_dir = tempfile.mkdtemp()
    try:
        _ = run_pilot_training(
            "configs/ablation/A0_seadiff_baseline.yml",
            steps=4,
            val_every=2,
            save_every=4,
            batch_size=2,
            image_size=32,
            device="cpu",
            output_dir=temp_dir,
        )

        expected_files = [
            "training_log.csv",
            "validation_log.csv",
            "config_snapshot.json",
            "checkpoint_metadata.json",
            "summary.json",
            "loss_curves.txt",
        ]
        for f in expected_files:
            fpath = os.path.join(temp_dir, f)
            assert os.path.isfile(fpath), f"Missing expected log artifact: {f}"
            assert os.path.getsize(fpath) > 0, f"Artifact {f} is empty!"
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. A0 / A6 Configuration Fairness
# ---------------------------------------------------------------------------

def test_8_a0_a6_configuration_fairness():
    """Verify that A0 and A6 configs have identical non-architectural training settings."""
    cfg_a0 = load_config("configs/ablation/A0_seadiff_baseline.yml")
    cfg_a6 = load_config("configs/ablation/A6_full_dgfa.yml")

    fairness_keys = [
        "LR",
        "BATCH_SIZE",
        "TIMESTEPS",
        "SCHEDULE",
        "MODEL_CHANNELS",
        "NUM_RESBLOCKS",
        "CHANNEL_MULT",
        "IMAGE_SIZE",
        "LOSS",
        "USE_PERCEPTUAL_LOSS",
        "PERCEPTUAL_WEIGHT",
        "USE_FREQUENCY_LOSS",
        "USE_COLOR_LOSS",
        "USE_EDGE_LOSS",
        "USE_FAST_A",
        "PRE_ORI",
        "SEED",
    ]

    for k in fairness_keys:
        v0 = getattr(cfg_a0, k, None)
        v6 = getattr(cfg_a6, k, None)
        assert v0 == v6, f"Fairness violation for key '{k}': A0={v0} vs A6={v6}"


# ---------------------------------------------------------------------------
# 9. Reproducible Seed Behavior
# ---------------------------------------------------------------------------

def test_9_reproducible_seed():
    """Verify identical seeds produce identical initial loss and gradient norm."""
    temp_dir1 = tempfile.mkdtemp()
    temp_dir2 = tempfile.mkdtemp()
    try:
        res1 = run_pilot_training(
            "configs/ablation/A0_seadiff_baseline.yml",
            steps=3,
            val_every=3,
            save_every=3,
            batch_size=2,
            image_size=32,
            seed=999,
            output_dir=temp_dir1,
        )
        res2 = run_pilot_training(
            "configs/ablation/A0_seadiff_baseline.yml",
            steps=3,
            val_every=3,
            save_every=3,
            batch_size=2,
            image_size=32,
            seed=999,
            output_dir=temp_dir2,
        )

        loss1 = res1["summary"]["initial_loss"]
        loss2 = res2["summary"]["initial_loss"]
        grad1 = res1["summary"]["avg_grad_norm"]
        grad2 = res2["summary"]["avg_grad_norm"]

        assert math.isclose(loss1, loss2, rel_tol=1e-5), f"Seed non-reproducibility: {loss1} vs {loss2}"
        assert math.isclose(grad1, grad2, rel_tol=1e-5), f"Gradient non-reproducibility: {grad1} vs {grad2}"
    finally:
        shutil.rmtree(temp_dir1, ignore_errors=True)
        shutil.rmtree(temp_dir2, ignore_errors=True)


# ---------------------------------------------------------------------------
# 10. No Architecture Changes During Pilot Training
# ---------------------------------------------------------------------------

def test_10_no_architecture_changes_during_pilot():
    """Verify that model parameter count and structure remain constant throughout training."""
    temp_dir = tempfile.mkdtemp()
    try:
        cfg = load_config("configs/ablation/A6_full_dgfa.yml")
        model = build_model_from_config(cfg)
        init_param_count = sum(p.numel() for p in model.parameters())

        res = run_pilot_training(
            "configs/ablation/A6_full_dgfa.yml",
            steps=3,
            val_every=3,
            save_every=3,
            batch_size=2,
            image_size=32,
            output_dir=temp_dir,
        )

        trained_param_count = sum(p.numel() for p in res["network"].parameters())
        assert init_param_count == trained_param_count == 8_358_994
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
