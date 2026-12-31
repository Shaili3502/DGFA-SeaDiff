"""Seamless Native-Resolution Tiling Engine with Overlap Blending for SeaDiff & DGFA-SeaDiff.

Solves the limitations of naive grid slicing:
  1. Arbitrary image heights and widths.
  2. Images smaller than tile size (symmetric/replicate padding + exact crop).
  3. Images exactly equal to tile size (single tile execution, zero padding).
  4. Images larger than tile size with configurable overlap.
  5. Non-divisible dimensions (ensures edge-aligned boundary tiles).
  6. Smooth 2D Hann/cosine blending window to eliminate boundary seam artifacts.
  7. Exact shape preservation: output shape strictly equals input shape (B, C, H, W).
  8. Unified execution for both A0 (SeaDiff baseline) and A6 (DGFA-SeaDiff).
"""

import math
from typing import Any, Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_tile_coordinates(
    h: int, w: int, tile_size: int = 128, overlap: int = 32
) -> Tuple[List[Tuple[int, int, int, int]], int, int]:
    """Compute exact bounding coordinates (y1, x1, y2, x2) covering full (H, W).

    Guarantees:
      - Every tile has dimensions exactly (tile_size, tile_size).
      - Every pixel in [0, H) x [0, W) is covered by at least one tile.
      - Edge tiles align strictly with image boundaries (no out-of-bounds crops).
      - If H < tile_size or W < tile_size, returns padded canvas dimensions.

    Returns:
      (tiles, pad_h, pad_w) where:
        tiles: list of (y1, x1, y2, x2)
        pad_h: padded height (>= tile_size and >= h)
        pad_w: padded width (>= tile_size and >= w)
    """
    assert tile_size > 0, "tile_size must be positive"
    assert 0 <= overlap < tile_size, f"overlap must be in [0, tile_size), got {overlap}"

    pad_h = max(h, tile_size)
    pad_w = max(w, tile_size)

    stride = tile_size - overlap

    # Y-coordinates
    if pad_h == tile_size:
        y_coords = [0]
    else:
        y_coords = list(range(0, pad_h - tile_size + 1, stride))
        if y_coords[-1] + tile_size < pad_h:
            y_coords.append(pad_h - tile_size)
        y_coords = sorted(list(set(y_coords)))

    # X-coordinates
    if pad_w == tile_size:
        x_coords = [0]
    else:
        x_coords = list(range(0, pad_w - tile_size + 1, stride))
        if x_coords[-1] + tile_size < pad_w:
            x_coords.append(pad_w - tile_size)
        x_coords = sorted(list(set(x_coords)))

    tiles = []
    for y in y_coords:
        for x in x_coords:
            tiles.append((y, x, y + tile_size, x + tile_size))

    return tiles, pad_h, pad_w


def create_2d_blending_window(
    tile_size: int = 128,
    overlap: int = 32,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a 2D smooth blending window (1, 1, S, S) for seamless overlap fusion.

    Uses a cosine bell / Hann-like ramp at borders and flat unity in the interior.
    When tiles overlap, their weights smoothly sum to 1.0 without boundary steps.
    """
    if overlap <= 0:
        return torch.ones((1, 1, tile_size, tile_size), device=device, dtype=dtype)

    # 1D ramp: cosine taper in overlap margins, 1.0 in center
    ramp_len = overlap
    idx = torch.arange(ramp_len, device=device, dtype=dtype)
    ramp_up = 0.5 * (1.0 - torch.cos(math.pi * (idx + 0.5) / ramp_len))
    ramp_down = torch.flip(ramp_up, dims=[0])

    mid_len = tile_size - 2 * ramp_len
    if mid_len > 0:
        w_1d = torch.cat([ramp_up, torch.ones(mid_len, device=device, dtype=dtype), ramp_down])
    else:
        # If overlap >= tile_size // 2, use standard half-cosine across whole tile
        ramp_len = tile_size // 2
        idx = torch.arange(ramp_len, device=device, dtype=dtype)
        r = 0.5 * (1.0 - torch.cos(math.pi * (idx + 0.5) / ramp_len))
        if tile_size % 2 == 1:
            w_1d = torch.cat([r, torch.ones(1, device=device, dtype=dtype), torch.flip(r, dims=[0])])
        else:
            w_1d = torch.cat([r, torch.flip(r, dims=[0])])

    w_1d = torch.clamp(w_1d, min=1e-4)
    w_2d = (w_1d[:, None] * w_1d[None, :]).unsqueeze(0).unsqueeze(0)
    return w_2d


def pad_to_size(
    tensor: torch.Tensor, target_h: int, target_w: int, mode: str = "replicate"
) -> Tuple[torch.Tensor, int, int]:
    """Pad tensor from (B, C, H, W) to (B, C, target_h, target_w)."""
    _, _, h, w = tensor.shape
    pad_bottom = target_h - h
    pad_right = target_w - w
    if pad_bottom > 0 or pad_right > 0:
        # F.pad format: (pad_left, pad_right, pad_top, pad_bottom)
        padded = F.pad(tensor, (0, pad_right, 0, pad_bottom), mode=mode)
        return padded, pad_bottom, pad_right
    return tensor, 0, 0


def tiled_inference(
    network: nn.Module,
    condition: torch.Tensor,
    hist: torch.Tensor,
    depth: torch.Tensor,
    diffusion: Optional[Any] = None,
    tile_size: int = 128,
    overlap: int = 32,
    use_fast_A: bool = True,
    sample_fn: Optional[Callable] = None,
    t_step: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute seamless tiled inference with overlap blending over arbitrary (B, C, H, W).

    Args:
      network: SeaDiff DocDiff or DGFA_DocDiff model.
      condition: (B, 3, H, W) underwater input.
      hist: (B, 3, H, W) color histogram prior.
      depth: (B, 1, H, W) or (B, 3, H, W) depth map.
      diffusion: GaussianDiffusion module (optional).
      tile_size: Size of square tiles S (e.g. 128, 256).
      overlap: Overlap margin between adjacent tiles O (e.g. 32, 64).
      use_fast_A: Fast tensor ambient-light estimation.
      sample_fn: Optional custom sampling callable (e.g. DPM-Solver).
      t_step: Timestep tensor for single-step reconstruction (defaults to 0).

    Returns:
      reconstruction: (B, 3, H, W) reconstructed image matching input shape.
    """
    b, c, orig_h, orig_w = condition.shape
    device = condition.device
    dtype = condition.dtype

    tiles, pad_h, pad_w = compute_tile_coordinates(orig_h, orig_w, tile_size=tile_size, overlap=overlap)
    blend_window = create_2d_blending_window(tile_size, overlap=overlap, device=device, dtype=dtype)

    # Pad inputs if smaller than tile size
    cond_pad, pb, pr = pad_to_size(condition, pad_h, pad_w, mode="replicate")
    hist_pad, _, _ = pad_to_size(hist, pad_h, pad_w, mode="replicate")
    depth_pad, _, _ = pad_to_size(depth, pad_h, pad_w, mode="replicate")

    canvas = torch.zeros((b, 3, pad_h, pad_w), device=device, dtype=dtype)
    weight_canvas = torch.zeros((b, 1, pad_h, pad_w), device=device, dtype=dtype)

    if t_step is None:
        t_step = torch.zeros(b, dtype=torch.long, device=device)

    for (y1, x1, y2, x2) in tiles:
        # Crop tiles
        c_tile = cond_pad[:, :, y1:y2, x1:x2]
        h_tile = hist_pad[:, :, y1:y2, x1:x2]
        d_tile = depth_pad[:, :, y1:y2, x1:x2]

        if sample_fn is not None:
            # External sampler (e.g. DPM-Solver)
            pred_tile = sample_fn(c_tile, h_tile, d_tile)
        elif hasattr(network, "compute_priors"):
            # DGFA model path
            priors = network.compute_priors(c_tile, h_tile, d_tile, use_fast_A=use_fast_A)
            if diffusion is not None:
                noisy_tile, _ = diffusion.noisy_image(t_step, c_tile)
            else:
                noisy_tile = c_tile
            x_cat = torch.cat((noisy_tile, c_tile.detach(), priors["J"], h_tile), dim=1)
            pred_tile = network.denoiser(x_cat, t_step, priors["degr_list"], priors["depth01"])
        else:
            # Baseline SeaDiff DocDiff path
            if diffusion is not None:
                # Use standard network forward pass with zero target
                dummy_x = c_tile
                J, _, denoised, _, _ = network(
                    dummy_x, c_tile, h_tile, d_tile, t_step, diffusion, use_fast_A=use_fast_A
                )
                pred_tile = denoised
            else:
                from models.physics import (
                    estimate_atm_light_fast,
                    normalize_depth_per_sample,
                    recover_scene_radiance,
                    transmission_from_beta_depth,
                )
                pred_beta = network.beta_predictor(c_tile)
                depth01 = normalize_depth_per_sample(d_tile)
                T_direct, T_scatter = transmission_from_beta_depth(pred_beta, depth01)
                atm_light = estimate_atm_light_fast(c_tile)
                J = recover_scene_radiance(c_tile, T_direct, T_scatter, atm_light)
                x_cat = torch.cat((c_tile, c_tile.detach(), J, h_tile), dim=1)
                pred_tile = network.denoiser(x_cat, t_step)

        pred_clamped = torch.clamp(pred_tile, 0.0, 1.0)

        # Accumulate weighted tile prediction into canvas
        canvas[:, :, y1:y2, x1:x2] += pred_clamped * blend_window
        weight_canvas[:, :, y1:y2, x1:x2] += blend_window

    # Normalize by accumulated blending weights
    output = canvas / (weight_canvas + 1e-8)

    # Crop back to exact original input dimensions
    return output[:, :, :orig_h, :orig_w]


def full_inference(
    network: nn.Module,
    condition: torch.Tensor,
    hist: torch.Tensor,
    depth: torch.Tensor,
    diffusion: Optional[Any] = None,
    use_fast_A: bool = True,
    t_step: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute standard full-image un-tiled inference."""
    b, c, h, w = condition.shape
    device = condition.device
    if t_step is None:
        t_step = torch.zeros(b, dtype=torch.long, device=device)

    if hasattr(network, "compute_priors"):
        priors = network.compute_priors(condition, hist, depth, use_fast_A=use_fast_A)
        if diffusion is not None:
            noisy_img, _ = diffusion.noisy_image(t_step, condition)
        else:
            noisy_img = condition
        x_cat = torch.cat((noisy_img, condition.detach(), priors["J"], hist), dim=1)
        pred = network.denoiser(x_cat, t_step, priors["degr_list"], priors["depth01"])
    else:
        dummy_x = condition
        if diffusion is not None:
            _, _, pred, _, _ = network(dummy_x, condition, hist, depth, t_step, diffusion, use_fast_A=use_fast_A)
        else:
            from models.physics import (
                estimate_atm_light_fast,
                normalize_depth_per_sample,
                recover_scene_radiance,
                transmission_from_beta_depth,
            )
            pred_beta = network.beta_predictor(condition)
            depth01 = normalize_depth_per_sample(depth)
            T_direct, T_scatter = transmission_from_beta_depth(pred_beta, depth01)
            atm_light = estimate_atm_light_fast(condition)
            J = recover_scene_radiance(condition, T_direct, T_scatter, atm_light)
            x_cat = torch.cat((condition, condition.detach(), J, hist), dim=1)
            pred = network.denoiser(x_cat, t_step)

    return torch.clamp(pred, 0.0, 1.0)
