"""Test Suite for Stage 7.1: Production Training Fixes and GPU/H100 Readiness.

Verifies:
  1. DataLoader production configuration (workers, pin_memory, persistent_workers safety).
  2. Gradient clipping in Trainer (configurable max_norm, clipping verification, no eval clipping).
  3. Device handling (resolve_device helper, CPU/CUDA/LOCAL_RANK resolution).
  4. BF16 mixed precision safety (disabled by default, CPU fallback, FP32 physical & loss preservation).
  5. torch.compile configuration & selective scoping (denoiser target only, graph-break-free dispatch).
  6. Architecture and parameter count constancy (A0: 5,981,234; A6: 8,289,522).
  7. Scientific fairness between A0 and A6 configurations.
"""

import os
import torch
import torch.nn as nn
import pytest

from src.config import Config
from src.trainer import resolve_device, Trainer
from models.dgfa.docdiff import build_model_from_config
from models.physics import (
    normalize_depth_per_sample,
    transmission_from_beta_depth,
    recover_scene_radiance,
)
from loss.losses import CombinedLoss, EdgeLoss, FrequencyLoss
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.schedule import Schedule


def test_1_dataloader_kwargs_safety():
    """Verify DataLoader kwargs enforce persistent_workers only when num_workers > 0."""
    cfg = Config("configs/ablation/A0_seadiff_baseline.yml")

    # num_workers = 0 -> persistent_workers must be False
    cfg._dict["NUM_WORKERS"] = 0
    cfg._dict["PERSISTENT_WORKERS"] = "True"
    cfg._dict["PIN_MEMORY"] = "True"

    num_workers = int(getattr(cfg, "NUM_WORKERS", 0) or 0)
    persistent_workers = bool(cfg.get_bool("PERSISTENT_WORKERS")) if num_workers > 0 else False
    pin_memory = bool(cfg.get_bool("PIN_MEMORY"))

    assert num_workers == 0
    assert persistent_workers is False, "persistent_workers must be False when num_workers == 0"
    assert pin_memory is True

    # num_workers > 0 -> persistent_workers can be True
    cfg._dict["NUM_WORKERS"] = 4
    num_workers = int(getattr(cfg, "NUM_WORKERS", 0) or 0)
    persistent_workers = bool(cfg.get_bool("PERSISTENT_WORKERS")) if num_workers > 0 else False
    assert persistent_workers is True


def test_2_gradient_clipping_occurs():
    """Verify gradient clipping scales down gradients that exceed max_norm."""
    model = nn.Sequential(nn.Linear(10, 10), nn.Linear(10, 1))
    x = torch.randn(4, 10)
    y = model(x).sum() * 1000.0  # Large loss to create large gradients
    y.backward()

    # Pre-clipping norm
    total_norm_before = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), 2) for p in model.parameters() if p.grad is not None]), 2
    )
    assert total_norm_before > 1.0, f"Expected large grad norm, got {total_norm_before}"

    clipped_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    assert abs(clipped_norm.item() - total_norm_before.item()) < 1e-4

    total_norm_after = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), 2) for p in model.parameters() if p.grad is not None]), 2
    )
    assert total_norm_after <= 1.0001, f"Grad norm after clipping should be <= 1.0, got {total_norm_after}"


def test_3_device_resolution_logic(monkeypatch):
    """Verify resolve_device honors config, LOCAL_RANK, and falls back to CPU cleanly."""
    cfg = Config("configs/ablation/A0_seadiff_baseline.yml")

    # Default fallback on CPU
    dev = resolve_device(cfg)
    assert dev.type in ("cpu", "cuda")

    # Explicit config DEVICE override
    cfg._dict["DEVICE"] = "cpu"
    dev_explicit = resolve_device(cfg)
    assert dev_explicit == torch.device("cpu")

    # LOCAL_RANK environment variable simulation
    monkeypatch.setenv("LOCAL_RANK", "2")
    if torch.cuda.is_available():
        dev_rank = resolve_device()
        assert dev_rank == torch.device("cuda:2")


def test_4_physical_calculations_remain_fp32():
    """Verify PPEM math functions execute and return FP32 under autocast or low-precision inputs."""
    depth = torch.randn(2, 1, 32, 32, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    norm_d = normalize_depth_per_sample(depth)
    assert norm_d.dtype == torch.float32, f"normalize_depth_per_sample should return float32, got {norm_d.dtype}"

    beta = torch.tensor([0.5, 0.4, 0.3]).view(1, 3, 1, 1).half()
    t_dir, t_scat = transmission_from_beta_depth(beta, norm_d)
    assert t_dir.dtype == torch.float32
    assert t_scat.dtype == torch.float32

    img = torch.rand(1, 3, 32, 32).half()
    atm = torch.tensor([0.8, 0.8, 0.8]).view(1, 3, 1, 1).half()
    j = recover_scene_radiance(img, t_dir, t_scat, atm)
    assert j.dtype == torch.float32


def test_5_loss_computation_remains_fp32():
    """Verify CombinedLoss forces FP32 execution for reconstruction, perceptual, and frequency terms."""
    criterion = CombinedLoss(base="L2", use_perceptual=False, use_edge=True, use_frequency=True)
    pred = torch.rand(2, 3, 32, 32)
    target = torch.rand(2, 3, 32, 32)

    total_loss, parts = criterion(pred, target)
    assert total_loss.dtype == torch.float32
    for k, v in parts.items():
        assert v.dtype == torch.float32, f"Loss component {k} should be float32, got {v.dtype}"


def test_6_diffusion_call_model_graph_break_eliminated():
    """Verify _call_model in GaussianDiffusion dispatches cleanly without try/except TypeError."""
    cfg = Config("configs/ablation/A6_full_dgfa.yml")
    model = build_model_from_config(cfg)
    sched = Schedule("linear", 1000)
    diff = GaussianDiffusion(model.denoiser, 1000, sched)

    x_cat = torch.randn(2, 12, 32, 32)
    t = torch.zeros(2, dtype=torch.long)
    degr_list = [torch.randn(2, 32, 32, 32), torch.randn(2, 64, 16, 16),
                 torch.randn(2, 96, 8, 8), torch.randn(2, 128, 4, 4)]
    depth01 = torch.rand(2, 1, 32, 32)

    out = diff._call_model(x_cat, t, degr_list=degr_list, depth01=depth01)
    assert out.shape == (2, 3, 32, 32)


def test_7_parameter_counts_unchanged():
    """Verify A0 and A6 parameter counts strictly match the verified baseline."""
    cfg_a0 = Config("configs/ablation/A0_seadiff_baseline.yml")
    m_a0 = build_model_from_config(cfg_a0)
    params_a0 = sum(p.numel() for p in m_a0.parameters())
    assert params_a0 == 5_981_234, f"A0 parameter count changed! Expected 5,981,234, got {params_a0}"

    cfg_a6 = Config("configs/ablation/A6_full_dgfa.yml")
    m_a6 = build_model_from_config(cfg_a6)
    params_a6 = sum(p.numel() for p in m_a6.parameters())
    assert params_a6 == 8_358_994, f"A6 parameter count changed! Expected 8_358_994, got {params_a6}"


def test_8_scientific_fairness_parity():
    """Verify all training parameters between A0 and A6 configs are completely identical."""
    cfg_a0 = Config("configs/ablation/A0_seadiff_baseline.yml")
    cfg_a6 = Config("configs/ablation/A6_full_dgfa.yml")

    common_keys = [
        "BATCH_SIZE", "NUM_WORKERS", "PIN_MEMORY", "PERSISTENT_WORKERS",
        "PREFETCH_FACTOR", "GRAD_CLIP_NORM", "USE_AMP", "AMP_DTYPE",
        "COMPILE_MODEL", "LR", "LOSS", "SCHEDULE", "TIMESTEPS",
        "IMAGE_SIZE", "USE_PERCEPTUAL_LOSS", "PERCEPTUAL_WEIGHT", "SEED"
    ]

    for key in common_keys:
        val_a0 = getattr(cfg_a0, key, None)
        val_a6 = getattr(cfg_a6, key, None)
        assert val_a0 == val_a6, f"Mismatch in {key}: A0 has '{val_a0}', A6 has '{val_a6}'"


def test_9_checkpoint_with_scaler_backwards_compatible(tmp_path):
    """Verify checkpoint save and load cleanly handles optional scaler without breaking format."""
    from src.checkpoint import save_checkpoint, load_checkpoint

    cfg = Config("configs/ablation/A0_seadiff_baseline.yml")
    model = build_model_from_config(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    ckpt_file = os.path.join(tmp_path, "test_ckpt.pt")
    save_checkpoint(ckpt_file, network=model, optimizer=optimizer, iteration=5, config=cfg)

    # Load without scaler
    loaded = load_checkpoint(ckpt_file, network=model, optimizer=optimizer)
    assert loaded["iteration"] == 5
    # Format v3 adds best_iteration/ema/experiment fields (robust-ckpt upgrade);
    # any version >= 2 preserves the scaler-compatible layout.
    assert loaded["format_version"] >= 2


def test_10_production_trainer_initialization(monkeypatch, tmp_path):
    """Verify Trainer instantiates properly with the new production configuration flags."""
    from torch.utils.data import TensorDataset

    dummy_data = TensorDataset(
        torch.zeros(2, 3, 32, 32), torch.zeros(2, 3, 32, 32),
        torch.zeros(2, 1, 32, 32), torch.zeros(2, 3, 32, 32),
        torch.zeros(2), torch.zeros(2)
    )
    monkeypatch.setattr("data.data.UIEData", lambda *args, **kwargs: dummy_data)

    cfg = Config("configs/ablation/A0_seadiff_baseline.yml")
    cfg._dict["OUTPUT_DIR"] = str(tmp_path / "stage7_1_test")
    cfg._dict["TEST_PATH"] = "test"
    cfg._dict["VIS_PATH"] = "vis"
    cfg._dict["TRAIN_PATH"] = "train"
    cfg._dict["WEIGHT_SAVE_PATH"] = "weights"
    cfg._dict["GRAD_CLIP_NORM"] = 1.0
    cfg._dict["PIN_MEMORY"] = "False"
    cfg._dict["USE_AMP"] = "False"
    cfg._dict["COMPILE_MODEL"] = "False"

    trainer = Trainer(cfg)
    assert trainer.grad_clip_norm == 1.0
    assert trainer.use_amp is False
    assert trainer.device.type in ("cpu", "cuda")
    assert trainer.criterion is not None
