"""Stage 5 Test Suite: Native Tiling, Dataset Pipeline, and Experiment Reproducibility.

Tests covering:
  1. Tile coordinates computation & boundary guarantees
  2. Small images (< tile_size)
  3. Exact tile-size images (= tile_size)
  4. Non-divisible image dimensions (65x65, 127x193, 336x336, 500x700)
  5. Overlapping tiles & coverage
  6. Smooth 2D Hann/cosine blending & seam-free fusion
  7. Exact output shape preservation (B, C, H, W)
  8. Tiled vs full inference comparison & tolerance
  9. Dataset pairing integrity & explicit error reporting
  10. Deterministic dataset ordering
  11. Reproducible evaluation (same seed/device => identical output)
  12. A0-A6 ablation module isolation & parameter counts
  13. Device portability (CPU / CUDA agnostic, no hardcoded .cuda())
  14. Weight immutability during evaluation (inference does not alter weights)
"""

import math
import os
import shutil
import tempfile
import pytest
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.config import load_config
from src.tiling import (
    compute_tile_coordinates,
    create_2d_blending_window,
    pad_to_size,
    tiled_inference,
    full_inference,
)
from models.dgfa.docdiff import build_model_from_config
from data.data import UIEData


# ---------------------------------------------------------------------------
# Helpers & Mocks
# ---------------------------------------------------------------------------

def _make_dummy_tensors(b=1, c=3, h=128, w=128, device="cpu"):
    img = torch.rand((b, c, h, w), dtype=torch.float32, device=device)
    hist = torch.rand((b, c, h, w), dtype=torch.float32, device=device)
    depth = torch.rand((b, 1, h, w), dtype=torch.float32, device=device)
    return img, hist, depth


# ---------------------------------------------------------------------------
# 1. Tile Coordinates Computation
# ---------------------------------------------------------------------------

def test_1_tile_coordinates():
    """Verify coordinate computation across diverse dimensions."""
    test_shapes = [
        (64, 64),
        (65, 65),
        (127, 193),
        (128, 128),
        (336, 336),
        (500, 700),
    ]
    tile_size = 128
    overlap = 32

    for h, w in test_shapes:
        tiles, pad_h, pad_w = compute_tile_coordinates(h, w, tile_size=tile_size, overlap=overlap)

        assert pad_h >= max(h, tile_size)
        assert pad_w >= max(w, tile_size)
        assert len(tiles) > 0

        # Pixel coverage grid
        covered = np.zeros((pad_h, pad_w), dtype=bool)

        for (y1, x1, y2, x2) in tiles:
            # Check tile dimension
            assert y2 - y1 == tile_size, f"Tile height {y2 - y1} != {tile_size}"
            assert x2 - x1 == tile_size, f"Tile width {x2 - x1} != {tile_size}"

            # Check bounds
            assert 0 <= y1 < pad_h
            assert 0 <= x1 < pad_w
            assert y2 <= pad_h
            assert x2 <= pad_w

            covered[y1:y2, x1:x2] = True

        # Verify every original image pixel is covered
        assert covered[:h, :w].all(), f"Uncovered pixels found for shape ({h}, {w})"

        # Verify border alignment for non-single tiles
        max_y2 = max(t[2] for t in tiles)
        max_x2 = max(t[3] for t in tiles)
        assert max_y2 == pad_h, f"Last tile y2 {max_y2} != pad_h {pad_h}"
        assert max_x2 == pad_w, f"Last tile x2 {max_x2} != pad_w {pad_w}"


# ---------------------------------------------------------------------------
# 2. Small Images (< tile_size)
# ---------------------------------------------------------------------------

def test_2_small_images():
    """Images strictly smaller than tile_size must be padded and cropped back exactly."""
    cfg = load_config("configs/ablation/A0_seadiff_baseline.yml")
    cfg.MODEL_CHANNELS = 16
    cfg.CHANNEL_MULT = [1, 2]
    model = build_model_from_config(cfg).eval()

    tile_size = 128
    overlap = 32

    for (h, w) in [(64, 64), (50, 90), (32, 64)]:
        img, hist, depth = _make_dummy_tensors(b=1, c=3, h=h, w=w)
        with torch.no_grad():
            out = tiled_inference(
                model, img, hist, depth,
                tile_size=tile_size,
                overlap=overlap,
            )
        assert out.shape == (1, 3, h, w), f"Expected (1, 3, {h}, {w}), got {out.shape}"
        assert not torch.isnan(out).any(), "NaN in small image tiled inference"
        assert not torch.isinf(out).any(), "Inf in small image tiled inference"


# ---------------------------------------------------------------------------
# 3. Exact Tile-Size Images (= tile_size)
# ---------------------------------------------------------------------------

def test_3_exact_tile_size_images():
    """Images exactly equal to tile size must produce exactly 1 tile with no padding."""
    tile_size = 128
    overlap = 32
    tiles, pad_h, pad_w = compute_tile_coordinates(tile_size, tile_size, tile_size=tile_size, overlap=overlap)

    assert len(tiles) == 1
    assert tiles[0] == (0, 0, tile_size, tile_size)
    assert pad_h == tile_size
    assert pad_w == tile_size


# ---------------------------------------------------------------------------
# 4. Non-Divisible Image Dimensions
# ---------------------------------------------------------------------------

def test_4_non_divisible_dimensions():
    """Test non-divisible dimensions: 65x65, 127x193, 336x336, 500x700."""
    non_divisible = [
        (65, 65),
        (127, 193),
        (336, 336),
        (500, 700),
    ]
    tile_size = 128
    overlap = 32

    for h, w in non_divisible:
        tiles, pad_h, pad_w = compute_tile_coordinates(h, w, tile_size=tile_size, overlap=overlap)
        # Verify boundary coordinate
        y2_coords = [t[2] for t in tiles]
        x2_coords = [t[3] for t in tiles]
        assert pad_h in y2_coords
        assert pad_w in x2_coords


# ---------------------------------------------------------------------------
# 5. Overlap Coverage & Partition of Unity
# ---------------------------------------------------------------------------

def test_5_overlap_coverage():
    """Verify that overlap blending weights sum to positive everywhere."""
    h, w = 200, 300
    tile_size = 128
    overlap = 32

    tiles, pad_h, pad_w = compute_tile_coordinates(h, w, tile_size=tile_size, overlap=overlap)
    window = create_2d_blending_window(tile_size, overlap=overlap)

    weight_canvas = torch.zeros((1, 1, pad_h, pad_w))
    for (y1, x1, y2, x2) in tiles:
        weight_canvas[:, :, y1:y2, x1:x2] += window

    # Weight canvas must be strictly positive everywhere inside image bounds
    assert (weight_canvas[:, :, :h, :w] > 0).all()
    assert not torch.isnan(weight_canvas).any()
    assert not torch.isinf(weight_canvas).any()


# ---------------------------------------------------------------------------
# 6. Blending Smoothness & Seam Artifact Elimination
# ---------------------------------------------------------------------------

def test_6_blending_smoothness():
    """Tiled inference on constant image with identity mapping must yield exact constant."""
    h, w = 150, 220
    const_val = 0.65
    img = torch.full((1, 3, h, w), const_val, dtype=torch.float32)
    hist = torch.full((1, 3, h, w), const_val, dtype=torch.float32)
    depth = torch.full((1, 1, h, w), const_val, dtype=torch.float32)

    # Identity mock sampler
    def mock_sampler(c, h_t, d):
        return c

    class DummyNet(nn.Module):
        pass

    out = tiled_inference(
        DummyNet(), img, hist, depth,
        tile_size=64,
        overlap=16,
        sample_fn=mock_sampler,
    )

    # Must be uniformly constant with no edge seam steps
    diff = torch.abs(out - const_val)
    max_err = diff.max().item()
    assert max_err < 2e-3, f"Seam artifact detected: max difference {max_err} exceeds tolerance"


# ---------------------------------------------------------------------------
# 7. Output Shape Preservation
# ---------------------------------------------------------------------------

def test_7_output_shape_preservation():
    """Verify exact shape preservation for various arbitrary resolutions."""
    shapes = [
        (1, 3, 47, 83),
        (2, 3, 130, 210),
        (1, 3, 64, 64),
        (1, 3, 128, 128),
    ]

    def mock_sampler(c, h, d):
        return c

    class DummyNet(nn.Module):
        pass

    for (b, c, h, w) in shapes:
        img = torch.rand((b, c, h, w))
        hist = torch.rand((b, c, h, w))
        depth = torch.rand((b, 1, h, w))

        out = tiled_inference(
            DummyNet(), img, hist, depth,
            tile_size=64,
            overlap=16,
            sample_fn=mock_sampler,
        )
        assert out.shape == (b, c, h, w), f"Expected {(b, c, h, w)}, got {out.shape}"


# ---------------------------------------------------------------------------
# 8. Tiled vs Full Inference Numerical Comparison
# ---------------------------------------------------------------------------

def test_8_tiled_vs_full_inference():
    """Compare full vs tiled inference on A0 and A6 models.
    
    Receptive field edges introduce small local variations, so we test
    that MAE is within acceptable tolerance (MAE < 0.08, PSNR > 25 dB).
    """
    torch.manual_seed(42)
    h, w = 128, 128
    img, hist, depth = _make_dummy_tensors(b=1, c=3, h=h, w=w)

    for abl in ["A0", "A6"]:
        cfg = load_config({"A0":"configs/ablation/A0_seadiff_baseline.yml","A1":"configs/ablation/A1_plus_dpe.yml","A2":"configs/ablation/A2_plus_dpe_film.yml","A3":"configs/ablation/A3_plus_dpe_film_crossattn.yml","A4":"configs/ablation/A4_plus_dpe_film_crossattn_freq.yml","A5":"configs/ablation/A5_plus_dpe_film_crossattn_freq_spatialattn.yml","A6":"configs/ablation/A6_full_dgfa.yml"}[abl])
        cfg.MODEL_CHANNELS = 16
        cfg.CHANNEL_MULT = [1, 2]
        model = build_model_from_config(cfg).eval()

        with torch.no_grad():
            full_out = full_inference(model, img, hist, depth, use_fast_A=True)
            tiled_out = tiled_inference(
                model, img, hist, depth,
                tile_size=64,
                overlap=16,
                use_fast_A=True,
            )

        assert full_out.shape == (1, 3, h, w)
        assert tiled_out.shape == (1, 3, h, w)
        assert (full_out >= 0.0).all() and (full_out <= 1.0).all()
        assert (tiled_out >= 0.0).all() and (tiled_out <= 1.0).all()

        mae = torch.mean(torch.abs(full_out - tiled_out)).item()
        mse = torch.mean((full_out - tiled_out) ** 2).item()
        psnr = 10 * math.log10(1.0 / max(mse, 1e-10))

        print(f"[{abl}] Tiled vs Full: MAE = {mae:.4f}, PSNR = {psnr:.2f} dB")
        assert mae < 0.08, f"MAE {mae} too large between tiled and full for {abl}"
        assert psnr > 25.0, f"PSNR {psnr} too low between tiled and full for {abl}"


# ---------------------------------------------------------------------------
# 9. Dataset Pairing & Explicit Error Reporting
# ---------------------------------------------------------------------------

def test_9_dataset_pairing_and_errors():
    """Verify that dataset pairing raises explicit errors for malformed datasets."""
    temp_dir = tempfile.mkdtemp()
    try:
        p_img = os.path.join(temp_dir, "input")
        p_gt = os.path.join(temp_dir, "gt")
        p_depth = os.path.join(temp_dir, "depth")
        p_hist = os.path.join(temp_dir, "hist")

        for d in [p_img, p_gt, p_depth, p_hist]:
            os.makedirs(d, exist_ok=True)

        # Create valid paired image
        dummy_arr = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
        img_pil = Image.fromarray(dummy_arr)
        img_pil.save(os.path.join(p_img, "sample_01.png"))
        img_pil.save(os.path.join(p_gt, "sample_01.png"))
        img_pil.save(os.path.join(p_depth, "sample_01.png"))
        img_pil.save(os.path.join(p_hist, "sample_01.png"))

        # Valid dataset test
        ds = UIEData(p_img, p_gt, p_depth, p_hist, loadSize=(64, 64), mode=2)
        assert len(ds) == 1
        item = ds[0]
        assert len(item) == 6

        # Test Missing GT
        img_pil.save(os.path.join(p_img, "sample_02.png"))
        with pytest.raises(FileNotFoundError, match="GT missing"):
            UIEData(p_img, p_gt, p_depth, p_hist, loadSize=(64, 64))
        os.remove(os.path.join(p_img, "sample_02.png"))

        # Test Missing Depth
        img_pil.save(os.path.join(p_img, "sample_03.png"))
        img_pil.save(os.path.join(p_gt, "sample_03.png"))
        with pytest.raises(FileNotFoundError, match="Depth missing"):
            UIEData(p_img, p_gt, p_depth, p_hist, loadSize=(64, 64))
        os.remove(os.path.join(p_img, "sample_03.png"))
        os.remove(os.path.join(p_gt, "sample_03.png"))

        # Test Duplicate / Case collision (using monkeypatch for cross-platform reliability)
        import data.data as data_mod
        orig_sorted = data_mod._sorted_names
        try:
            data_mod._sorted_names = lambda p: ["sample_01.png", "SAMPLE_01.png"] if p == p_img else orig_sorted(p)
            with pytest.raises(ValueError, match="duplicate / case collision"):
                UIEData(p_img, p_gt, p_depth, p_hist, loadSize=(64, 64))
        finally:
            data_mod._sorted_names = orig_sorted

        # Test NaN / Inf detection
        ds = UIEData(p_img, p_gt, p_depth, p_hist, loadSize=(64, 64), mode=2)
        orig_trans = ds.ImgTrans
        try:
            ds.ImgTrans = lambda x: torch.full((3, 64, 64), float("nan"))
            with pytest.raises(ValueError, match="NaN or Inf detected"):
                _ = ds[0]
        finally:
            ds.ImgTrans = orig_trans

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 10. Deterministic Dataset Ordering
# ---------------------------------------------------------------------------

def test_10_deterministic_ordering():
    """Verify that dataset names are always deterministically sorted."""
    temp_dir = tempfile.mkdtemp()
    try:
        p_img = os.path.join(temp_dir, "input")
        p_gt = os.path.join(temp_dir, "gt")
        p_depth = os.path.join(temp_dir, "depth")
        p_hist = os.path.join(temp_dir, "hist")

        for d in [p_img, p_gt, p_depth, p_hist]:
            os.makedirs(d, exist_ok=True)

        names = ["c_03.png", "a_01.png", "b_02.png", "d_04.png"]
        dummy_arr = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
        img_pil = Image.fromarray(dummy_arr)

        for n in names:
            img_pil.save(os.path.join(p_img, n))
            img_pil.save(os.path.join(p_gt, n))
            img_pil.save(os.path.join(p_depth, n))
            img_pil.save(os.path.join(p_hist, n))

        ds1 = UIEData(p_img, p_gt, p_depth, p_hist, loadSize=(32, 32))
        ds2 = UIEData(p_img, p_gt, p_depth, p_hist, loadSize=(32, 32))

        expected = ["a_01.png", "b_02.png", "c_03.png", "d_04.png"]
        assert ds1.names == expected
        assert ds2.names == expected
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 11. Reproducible Evaluation
# ---------------------------------------------------------------------------

def test_11_reproducible_evaluation():
    """Same checkpoint + same config + same input + same seed => bitwise identical output."""
    for abl in ["A0", "A6"]:
        cfg = load_config({"A0":"configs/ablation/A0_seadiff_baseline.yml","A1":"configs/ablation/A1_plus_dpe.yml","A2":"configs/ablation/A2_plus_dpe_film.yml","A3":"configs/ablation/A3_plus_dpe_film_crossattn.yml","A4":"configs/ablation/A4_plus_dpe_film_crossattn_freq.yml","A5":"configs/ablation/A5_plus_dpe_film_crossattn_freq_spatialattn.yml","A6":"configs/ablation/A6_full_dgfa.yml"}[abl])
        cfg.MODEL_CHANNELS = 16
        cfg.CHANNEL_MULT = [1, 2]

        torch.manual_seed(12345)
        model1 = build_model_from_config(cfg).eval()

        torch.manual_seed(12345)
        model2 = build_model_from_config(cfg).eval()

        img, hist, depth = _make_dummy_tensors(b=1, c=3, h=64, w=64)

        with torch.no_grad():
            out1 = full_inference(model1, img, hist, depth, use_fast_A=True)
            out2 = full_inference(model2, img, hist, depth, use_fast_A=True)

        assert torch.allclose(out1, out2, atol=1e-6), f"Non-reproducible evaluation in {abl}"


# ---------------------------------------------------------------------------
# 12. A0-A6 Ablation Isolation & Parameter Growth
# ---------------------------------------------------------------------------

def test_12_ablation_isolation_and_params():
    """Verify active modules and parameter monotonicity across A0-A6."""
    expected_modules = {
        "A0": {"degr_encoder": False, "enc_films": False, "cross_attns": False, "freq_block": False, "depth_attns": False, "gated_skips": False},
        "A1": {"degr_encoder": True, "enc_films": False, "cross_attns": False, "freq_block": False, "depth_attns": False, "gated_skips": False},
        "A2": {"degr_encoder": True, "enc_films": True, "cross_attns": False, "freq_block": False, "depth_attns": False, "gated_skips": False},
        "A3": {"degr_encoder": True, "enc_films": True, "cross_attns": True, "freq_block": False, "depth_attns": False, "gated_skips": False},
        "A4": {"degr_encoder": True, "enc_films": True, "cross_attns": True, "freq_block": True, "depth_attns": False, "gated_skips": False},
        "A5": {"degr_encoder": True, "enc_films": True, "cross_attns": True, "freq_block": True, "depth_attns": True, "gated_skips": False},
        "A6": {"degr_encoder": True, "enc_films": True, "cross_attns": True, "freq_block": True, "depth_attns": True, "gated_skips": True},
    }

    param_counts = {}
    prev_params = 0

    for stage in ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]:
        cfg = load_config({"A0":"configs/ablation/A0_seadiff_baseline.yml","A1":"configs/ablation/A1_plus_dpe.yml","A2":"configs/ablation/A2_plus_dpe_film.yml","A3":"configs/ablation/A3_plus_dpe_film_crossattn.yml","A4":"configs/ablation/A4_plus_dpe_film_crossattn_freq.yml","A5":"configs/ablation/A5_plus_dpe_film_crossattn_freq_spatialattn.yml","A6":"configs/ablation/A6_full_dgfa.yml"}[stage])
        model = build_model_from_config(cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_counts[stage] = trainable

        # Parameter monotonicity
        assert trainable >= prev_params, f"Parameter shrinkage at {stage}: {trainable} < {prev_params}"
        prev_params = trainable

        # Verify module presence
        mods = expected_modules[stage]

        if stage == "A0":
            assert not hasattr(model, "degr_encoder")
            assert not hasattr(model.denoiser, "enc_films")
            assert not hasattr(model.denoiser, "cross_attns")
            assert not hasattr(model.denoiser, "freq_block")
            assert not hasattr(model.denoiser, "depth_attns")
            assert not hasattr(model.denoiser, "gated_skips")
        else:
            has_encoder = (model.degr_encoder is not None)
            has_film = any(sum(p.numel() for p in m.parameters()) > 0 for m in model.denoiser.enc_films)
            has_cross = any(sum(p.numel() for p in m.parameters()) > 0 for m in model.denoiser.cross_attns)
            has_freq = sum(p.numel() for p in model.denoiser.freq_block.parameters()) > 0
            has_depth = any(sum(p.numel() for p in m.parameters()) > 0 for m in model.denoiser.depth_attns)
            has_skip = any(m is not None and sum(p.numel() for p in m.parameters()) > 0 for m in model.denoiser.gated_skips)

            assert has_encoder == mods["degr_encoder"], f"degr_encoder mismatch in {stage}"
            assert has_film == mods["enc_films"], f"enc_films mismatch in {stage}"
            assert has_cross == mods["cross_attns"], f"cross_attns mismatch in {stage}"
            assert has_freq == mods["freq_block"], f"freq_block mismatch in {stage}"
            assert has_depth == mods["depth_attns"], f"depth_attns mismatch in {stage}"
            assert has_skip == mods["gated_skips"], f"gated_skips mismatch in {stage}"

    print(f"Validated Ablation Parameter Counts: {param_counts}")

    print(f"Validated Ablation Parameter Counts: {param_counts}")


# ---------------------------------------------------------------------------
# 13. Device Portability
# ---------------------------------------------------------------------------

def test_13_device_portability():
    """Verify code is completely device-portable with no hardcoded .cuda()."""
    device = torch.device("cpu")
    cfg = load_config("configs/ablation/A0_seadiff_baseline.yml")
    cfg.MODEL_CHANNELS = 16
    cfg.CHANNEL_MULT = [1, 2]

    model = build_model_from_config(cfg).to(device).eval()
    img, hist, depth = _make_dummy_tensors(b=1, c=3, h=64, w=64, device=device)

    with torch.no_grad():
        out = tiled_inference(model, img, hist, depth, tile_size=32, overlap=8)

    assert out.device == device
    assert not torch.isnan(out).any()


# ---------------------------------------------------------------------------
# 14. Inference Does Not Modify Model Weights
# ---------------------------------------------------------------------------

def test_14_inference_does_not_modify_weights():
    """Verify that running inference (full and tiled) does not alter model weights."""
    for abl in ["A0", "A6"]:
        cfg = load_config({"A0":"configs/ablation/A0_seadiff_baseline.yml","A1":"configs/ablation/A1_plus_dpe.yml","A2":"configs/ablation/A2_plus_dpe_film.yml","A3":"configs/ablation/A3_plus_dpe_film_crossattn.yml","A4":"configs/ablation/A4_plus_dpe_film_crossattn_freq.yml","A5":"configs/ablation/A5_plus_dpe_film_crossattn_freq_spatialattn.yml","A6":"configs/ablation/A6_full_dgfa.yml"}[abl])
        cfg.MODEL_CHANNELS = 16
        cfg.CHANNEL_MULT = [1, 2]
        model = build_model_from_config(cfg).eval()

        # Snapshot weights
        orig_weights = [p.clone().detach() for p in model.parameters()]

        img, hist, depth = _make_dummy_tensors(b=1, c=3, h=128, w=128)

        # Run inference passes
        with torch.no_grad():
            _ = full_inference(model, img, hist, depth)
            _ = tiled_inference(model, img, hist, depth, tile_size=64, overlap=16)

        # Verify weights are identical
        for p_curr, p_orig in zip(model.parameters(), orig_weights):
            assert torch.equal(p_curr, p_orig), f"Model weight modified during inference in {abl}!"
            assert p_curr.grad is None, f"Gradient accumulated during inference in {abl}!"
