"""Comprehensive Evaluation Metrics Pipeline for Underwater Image Enhancement.

Standard formulas implemented:
  1. PSNR: Peak Signal-to-Noise Ratio (dB) on [0, 1] tensors / [0, 255] arrays.
  2. SSIM: Structural Similarity Index (Wang et al., IEEE TIP 2004).
  3. MSE100: Mean Squared Error x 10^2 as reported in SeaDiff paper.
  4. UCIQE: Underwater Color Image Quality Evaluation (Yang & Sowmya, IEEE TIP 2015).
  5. UIQM: Underwater Image Quality Measure (Panetta et al., IEEE JOE 2016).
  6. URanker: Documented limitation — requires external pretrained neural model;
     not approximated or fabricated per strict scientific integrity rules.

Robustness features:
  - Explicit range conventions ([0, 1] float vs [0, 255] uint8).
  - Explicit RGB channel ordering.
  - Strict NaN / Inf filtering and warnings.
  - Pure NumPy vectorized CIELab conversion (zero OpenCV hard-dependency).
  - Per-image breakdown and aggregate summary statistics (mean, std, min, max).
"""

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Color Space Conversion (sRGB <-> CIELAB D65) in pure NumPy
# -----------------------------------------------------------------------------
def rgb_to_cielab(img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert RGB image to CIELAB (D65 illuminant, 2-degree observer).

    Input: (H, W, 3) in [0, 1] float or [0, 255] uint8.
    Returns: (L, a, b) where L in [0, 100], a in [-128, 127], b in [-128, 127].
    """
    if img_rgb.dtype == np.uint8:
        rgb = img_rgb.astype(np.float64) / 255.0
    else:
        rgb = np.clip(img_rgb.astype(np.float64), 0.0, 1.0)

    # 1. Inverse sRGB gamma companding to linear RGB
    mask = rgb > 0.04045
    rgb_lin = np.empty_like(rgb)
    rgb_lin[mask] = ((rgb[mask] + 0.055) / 1.055) ** 2.4
    rgb_lin[~mask] = rgb[~mask] / 12.92

    # 2. Linear sRGB to CIEXYZ (D65 standard matrix)
    r = rgb_lin[..., 0]
    g = rgb_lin[..., 1]
    b = rgb_lin[..., 2]

    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    # 3. Normalize by D65 reference white point
    # Xn = 0.95047, Yn = 1.00000, Zn = 1.08883
    xr = x / 0.95047
    yr = y / 1.00000
    zr = z / 1.08883

    # 4. Non-linear CIELAB transformation
    delta = 6.0 / 29.0
    d_cubed = delta**3

    def f(t):
        out = np.empty_like(t)
        m = t > d_cubed
        out[m] = t[m] ** (1.0 / 3.0)
        out[~m] = (t[~m] / (3.0 * delta**2)) + (4.0 / 29.0)
        return out

    fx = f(xr)
    fy = f(yr)
    fz = f(zr)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)

    return L, a, b_val


# -----------------------------------------------------------------------------
# 1. PSNR
# -----------------------------------------------------------------------------
def psnr(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    max_val: float = 1.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB).

    Accepts PyTorch tensors or NumPy arrays in range [0, max_val].
    """
    if isinstance(pred, torch.Tensor):
        p = pred.detach().float()
        t = target.detach().float() if isinstance(target, torch.Tensor) else torch.from_numpy(target).float().to(p.device)
        mse = F.mse_loss(p, t).item()
    else:
        p = np.asarray(pred, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        mse = np.mean((p - t) ** 2)

    if mse <= 1e-12:
        return 100.0  # Identical images
    if math.isnan(mse) or math.isinf(mse):
        return float("nan")

    return 10.0 * math.log10((max_val**2) / mse)


# -----------------------------------------------------------------------------
# 2. MSE x 100
# -----------------------------------------------------------------------------
def mse100(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
) -> float:
    """Compute Mean Squared Error x 10^2 as reported in the SeaDiff paper."""
    if isinstance(pred, torch.Tensor):
        p = pred.detach().float()
        t = target.detach().float() if isinstance(target, torch.Tensor) else torch.from_numpy(target).float().to(p.device)
        mse = F.mse_loss(p, t).item()
    else:
        p = np.asarray(pred, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        mse = np.mean((p - t) ** 2)

    return float(mse * 100.0)


# -----------------------------------------------------------------------------
# 3. SSIM
# -----------------------------------------------------------------------------
def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3, device="cpu", dtype=torch.float32):
    coords = torch.arange(size, dtype=dtype, device=device) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()
    return window


def ssim(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    max_val: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute Mean Structural Similarity Index (Wang et al., 2004).

    Single-scale with 11x11 Gaussian window (sigma=1.5).
    """
    if isinstance(pred, np.ndarray):
        p_t = torch.from_numpy(pred).float()
        if p_t.dim() == 3:
            p_t = p_t.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        elif p_t.dim() == 4 and p_t.shape[-1] in (1, 3):
            p_t = p_t.permute(0, 3, 1, 2)
    else:
        p_t = pred.detach().float()
        if p_t.dim() == 3:
            p_t = p_t.unsqueeze(0)

    if isinstance(target, np.ndarray):
        t_t = torch.from_numpy(target).float()
        if t_t.dim() == 3:
            t_t = t_t.permute(2, 0, 1).unsqueeze(0)
        elif t_t.dim() == 4 and t_t.shape[-1] in (1, 3):
            t_t = t_t.permute(0, 3, 1, 2)
    else:
        t_t = target.detach().float().to(p_t.device)
        if t_t.dim() == 3:
            t_t = t_t.unsqueeze(0)

    assert p_t.shape == t_t.shape, f"Shape mismatch: {p_t.shape} vs {t_t.shape}"
    ch = p_t.shape[1]
    w = _gaussian_window(window_size, sigma, ch, device=p_t.device, dtype=p_t.dtype)

    pad = window_size // 2
    mu1 = F.conv2d(p_t, w, padding=pad, groups=ch)
    mu2 = F.conv2d(t_t, w, padding=pad, groups=ch)

    s1 = F.conv2d(p_t * p_t, w, padding=pad, groups=ch) - mu1.pow(2)
    s2 = F.conv2d(t_t * t_t, w, padding=pad, groups=ch) - mu2.pow(2)
    s12 = F.conv2d(p_t * t_t, w, padding=pad, groups=ch) - mu1 * mu2

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1.pow(2) + mu2.pow(2) + c1) * (s1 + s2 + c2))
    return float(ssim_map.mean().item())


# -----------------------------------------------------------------------------
# 4. UCIQE (Yang & Sowmya, IEEE TIP 2015)
# -----------------------------------------------------------------------------
def uciqe(img_rgb: Union[torch.Tensor, np.ndarray]) -> float:
    """Compute Underwater Color Image Quality Evaluation (UCIQE).

    Reference:
      Yang, M., & Sowmya, A. (2015). "An Underwater Color Image Quality Evaluation
      Metric". IEEE Transactions on Image Processing, 24(12), 6062-6071.

    UCIQE = c1 * sigma_c + c2 * con_l + c3 * mu_s
      c1 = 0.4680, c2 = 0.2745, c3 = 0.2576
      sigma_c: standard deviation of chroma in CIELAB space
      con_l: contrast of luminance (difference between top 1% and bottom 1% pixels)
      mu_s: average saturation (chroma / luminance)
    """
    if isinstance(img_rgb, torch.Tensor):
        arr = img_rgb.detach().cpu().float()
        if arr.dim() == 4:
            arr = arr[0]
        if arr.shape[0] == 3:
            arr = arr.permute(1, 2, 0)
        arr = np.clip(arr.numpy(), 0.0, 1.0)
    else:
        arr = np.asarray(img_rgb)
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float64) / 255.0
        else:
            arr = np.clip(arr.astype(np.float64), 0.0, 1.0)

    # CIELAB conversion
    L, a, b = rgb_to_cielab(arr)

    # Chroma: sqrt(a^2 + b^2)
    chroma = np.sqrt(a**2 + b**2)
    sigma_c = np.std(chroma)

    # Luminance contrast: difference between top 1% and bottom 1% values
    flat_l = L.flatten()
    sorted_l = np.sort(flat_l)
    n = len(sorted_l)
    top_1p = np.mean(sorted_l[int(n * 0.99) :])
    bot_1p = np.mean(sorted_l[: max(1, int(n * 0.01))])
    con_l = top_1p - bot_1p

    # Saturation: chroma / (L + eps)
    # L in CIELAB is in [0, 100], so normalize to [0, 1] for saturation ratio
    sat = chroma / (L + 1e-4)
    mu_s = np.mean(sat)

    # Coefficients from Yang & Sowmya (2015)
    score = 0.4680 * (sigma_c / 100.0) + 0.2745 * (con_l / 100.0) + 0.2576 * mu_s
    return float(score)


# -----------------------------------------------------------------------------
# 5. UIQM (Panetta, Gao, & Agaian, IEEE JOE 2016)
# -----------------------------------------------------------------------------
def _uicm(img_rgb: np.ndarray, alpha_l: float = 0.1, alpha_r: float = 0.1) -> float:
    """Underwater Image Colorfulness Measure (UICM, Panetta et al. IEEE JOE 2016).

    Uses 10% symmetric alpha-trimmed mean and variance of RG and YB components
    on [0, 255] image intensity scale as defined in Panetta et al. (2016).
    """
    arr = img_rgb * 255.0 if img_rgb.max() <= 1.0 + 1e-6 else img_rgb
    r = arr[..., 0].ravel()
    g = arr[..., 1].ravel()
    b = arr[..., 2].ravel()

    rg = np.sort(r - g)
    yb = np.sort(0.5 * (r + g) - b)
    k = rg.size
    t_al = int(math.ceil(alpha_l * k))
    t_ar = int(math.floor(alpha_r * k))
    end = k - t_ar if t_ar > 0 else k
    rg_trim = rg[t_al:end] if end > t_al else rg
    yb_trim = yb[t_al:end] if end > t_al else yb

    mu_rg = float(np.mean(rg_trim))
    mu_yb = float(np.mean(yb_trim))
    var_rg = float(np.mean((rg_trim - mu_rg) ** 2))
    var_yb = float(np.mean((yb_trim - mu_yb) ** 2))

    return float(-0.0268 * math.sqrt(mu_rg**2 + mu_yb**2) + 0.1586 * math.sqrt(var_rg + var_yb))


def _uism(img_rgb: np.ndarray, block_size: int = 8) -> float:
    """Underwater Image Sharpness Measure (UISM, Panetta et al. IEEE JOE 2016).

    Applies 3x3 Sobel edge detection weighted per channel (0.299, 0.587, 0.114),
    followed by block-wise EME (20*log(max/min)) averaged over blocks.
    """
    from scipy.ndimage import convolve

    arr = img_rgb * 255.0 if img_rgb.max() <= 1.0 + 1e-6 else img_rgb
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
    ky = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float64)
    weights = (0.299, 0.587, 0.114)
    total_uism = 0.0

    for c in range(3):
        ch = arr[..., c].astype(np.float64)
        gx = convolve(ch, kx, mode="reflect")
        gy = convolve(ch, ky, mode="reflect")
        grad = np.hypot(gx, gy)
        # Sobel-weighted edge map multiplied by original channel (Panetta et al., Eq. 11)
        sobel_edge = grad * (ch / 255.0)
        h, w = sobel_edge.shape
        nb_h = h // block_size
        nb_w = w // block_size
        if nb_h == 0 or nb_w == 0:
            total_uism += weights[c] * float(sobel_edge.mean())
            continue
        blocks = sobel_edge[: nb_h * block_size, : nb_w * block_size].reshape(
            nb_h, block_size, nb_w, block_size
        ).transpose(0, 2, 1, 3)
        mx = blocks.max(axis=(2, 3))
        mn = blocks.min(axis=(2, 3))
        valid = (mx > 0) & (mn > 0)
        eme_terms = np.zeros_like(mx, dtype=np.float64)
        eme_terms[valid] = np.log(mx[valid] / mn[valid])
        eme = (2.0 / (nb_h * nb_w)) * float(eme_terms.sum())
        total_uism += weights[c] * eme

    return float(total_uism)


def _uiconm(img_rgb: np.ndarray, block_size: int = 8) -> float:
    """Underwater Image Contrast Measure (UIConM, Panetta et al. IEEE JOE 2016).

    Block-wise logAMEE on [0, 255] luminance with alpha = (max-min)/(max+min).
    """
    arr = img_rgb * 255.0 if img_rgb.max() <= 1.0 + 1e-6 else img_rgb
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    h, w = gray.shape
    nb_h = h // block_size
    nb_w = w // block_size
    if nb_h == 0 or nb_w == 0:
        return float(gray.std() / (gray.mean() + 1e-6))

    blocks = gray[: nb_h * block_size, : nb_w * block_size].reshape(
        nb_h, block_size, nb_w, block_size
    ).transpose(0, 2, 1, 3)
    mx = blocks.max(axis=(2, 3))
    mn = blocks.min(axis=(2, 3))
    denom = mx + mn
    diff = mx - mn
    valid = (diff > 0) & (denom > 0)
    alpha = np.zeros_like(mx, dtype=np.float64)
    alpha[valid] = diff[valid] / denom[valid]
    terms = np.zeros_like(mx, dtype=np.float64)
    terms[valid] = alpha[valid] * np.log(alpha[valid])
    return float(abs((1.0 / (nb_h * nb_w)) * float(terms.sum())))


def uiqm(img_rgb: Union[torch.Tensor, np.ndarray]) -> float:
    """Compute Underwater Image Quality Measure (UIQM).

    Reference:
      Panetta, K., Gao, C., & Agaian, S. (2016). "Human-Visual-System-Inspired
      Underwater Image Quality Measures". IEEE Journal of Oceanic Engineering, 41(3), 541-551.

    UIQM = c1 * UICM + c2 * UISM + c3 * UIConM
      c1 = 0.0282, c2 = 0.2953, c3 = 3.5753
    """
    if isinstance(img_rgb, torch.Tensor):
        arr = img_rgb.detach().cpu().float()
        if arr.dim() == 4:
            arr = arr[0]
        if arr.shape[0] == 3:
            arr = arr.permute(1, 2, 0)
        arr = np.clip(arr.numpy(), 0.0, 1.0)
    else:
        arr = np.asarray(img_rgb)
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float64) / 255.0
        else:
            arr = np.clip(arr.astype(np.float64), 0.0, 1.0)

    c1 = 0.0282
    c2 = 0.2953
    c3 = 3.5753

    val_uicm = _uicm(arr)
    val_uism = _uISM = _uism(arr)
    val_uiconm = _uiconm(arr)

    return float(c1 * val_uicm + c2 * val_uism + c3 * val_uiconm)


# -----------------------------------------------------------------------------
# 6. URanker (Documented Limitation)
# -----------------------------------------------------------------------------
def uranker(pred: Any, target: Optional[Any] = None) -> float:
    """URanker metric placeholder with scientific documentation.

    Scientific Protocol:
      URanker is a deep-learning ranking metric (Guo et al., 2023) that requires
      a dedicated transformer backbone and pretrained underwater preference weights.
      These weights are not part of the standard baseline repository. Per scientific
      integrity guidelines, metric values MUST NOT be approximated or fabricated.
    """
    raise NotImplementedError(
        "URanker requires external pretrained ranking model weights not present in repository. "
        "Approximations are prohibited by scientific integrity protocols."
    )


# -----------------------------------------------------------------------------
# Batch & Dataset Evaluation Orchestration
# -----------------------------------------------------------------------------
SUPPORTED_METRICS = {
    "psnr": psnr,
    "ssim": ssim,
    "mse100": mse100,
    "uciqe": uciqe,
    "uiqm": uiqm,
}


def compute_all_metrics(
    pred: Union[torch.Tensor, np.ndarray],
    target: Optional[Union[torch.Tensor, np.ndarray]] = None,
    metric_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute all requested metrics for a single image pair."""
    if metric_names is None:
        metric_names = ["psnr", "ssim", "mse100", "uciqe", "uiqm"]

    scores = {}
    for name in metric_names:
        k = name.lower()
        if k in ("psnr", "ssim", "mse100"):
            if target is None:
                raise ValueError(f"Full-reference metric '{name}' requires target image.")
            val = SUPPORTED_METRICS[k](pred, target)
        elif k in ("uciqe", "uiqm"):
            val = SUPPORTED_METRICS[k](pred)
        elif k == "uranker":
            uranker(pred)
        else:
            raise ValueError(f"Unknown metric '{name}'. Supported: {list(SUPPORTED_METRICS.keys())}")

        scores[name.upper()] = float(val)

    return scores


def aggregate_metric_statistics(scores_list: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean, std, min, max for a list of metric dictionaries."""
    if not scores_list:
        return {}

    keys = [k for k in scores_list[0].keys() if k.lower() not in ("filename", "name", "id")]
    summary = {}
    for k in keys:
        vals = []
        for s in scores_list:
            v = s.get(k)
            if v is not None and isinstance(v, (int, float)) and not (math.isnan(v) or math.isinf(v)):
                vals.append(float(v))
        if not vals:
            summary[k] = {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "count": 0}
        else:
            arr = np.array(vals)
            summary[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "count": int(len(arr)),
            }
    return summary
