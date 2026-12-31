"""Scientific Checkpointing System for SeaDiff / DGFA-SeaDiff (v3, robust).

Captures complete experiment state for exact, reproducible resumption:
  - model state_dict
  - optimizer state_dict
  - scheduler state_dict (optional)
  - scaler state_dict (optional)
  - EMA state_dict (optional, passed explicitly by caller)
  - iteration and epoch counters
  - best validation metric value, best validation iteration, metric name
  - configuration dictionary & ablation identifier
  - experiment metadata (name, seed, git hash, timestamps)
  - RNG states: Python random, NumPy, PyTorch CPU, and PyTorch CUDA (if available)

Robustness fixes vs v2 (lost-best bug):
  - v2's save_checkpoint() unconditionally wrote a `latest.pt` sidecar copy on
    every save, and Trainer._save_state() deleted `best.pt` as a supposed
    "sidecar". Every periodic last.pt save therefore destroyed best.pt.
  - v3 NEVER writes implicit sidecars. Each checkpoint path is written exactly
    once, atomically (temp file + os.replace). Callers (Trainer) own the
    last.pt / best.pt / checkpoint_iter_XXXXXX.pt paths explicitly and must
    never delete each other's files.

Also provides backward-compatible fallback for loading legacy SeaDiff sub-checkpoints.
"""

import datetime
import os
import random
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

CHECKPOINT_FORMAT_VERSION = 3


def capture_rng_state() -> Dict[str, Any]:
    """Capture all random number generator states across Python, NumPy, and PyTorch."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    else:
        state["torch_cuda"] = None
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> bool:
    """Restore all RNG states from a captured dictionary."""
    if not state or not isinstance(state, dict):
        return False

    if "python" in state and state["python"] is not None:
        try:
            random.setstate(state["python"])
        except Exception as e:
            print(f"[Checkpoint] Warning: Could not restore Python RNG state: {e}")

    if "numpy" in state and state["numpy"] is not None:
        try:
            np.random.set_state(state["numpy"])
        except Exception as e:
            print(f"[Checkpoint] Warning: Could not restore NumPy RNG state: {e}")

    if "torch_cpu" in state and state["torch_cpu"] is not None:
        try:
            torch.set_rng_state(state["torch_cpu"])
        except Exception as e:
            print(f"[Checkpoint] Warning: Could not restore PyTorch CPU RNG state: {e}")

    if "torch_cuda" in state and state["torch_cuda"] is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception as e:
            print(f"[Checkpoint] Warning: Could not restore PyTorch CUDA RNG state: {e}")

    return True


def atomic_torch_save(obj: Any, checkpoint_path: str) -> str:
    """Save with torch.save atomically (temp file + os.replace).

    Never leaves a half-written checkpoint at the destination path, even if
    the process is killed mid-write. The temp file lives in the same
    directory so os.replace is atomic on POSIX filesystems.
    """
    directory = os.path.dirname(os.path.abspath(checkpoint_path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{checkpoint_path}.tmp-{os.getpid()}"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, checkpoint_path)
    return checkpoint_path


def save_checkpoint(
    checkpoint_path: str,
    network: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    iteration: int = 0,
    epoch: int = 0,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    best_metric: Optional[float] = None,
    best_iteration: Optional[int] = None,
    metric_name: str = "loss",
    config: Optional[Any] = None,
    ablation: Optional[str] = None,
    ema_state_dict: Optional[Dict[str, Any]] = None,
    experiment: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
) -> str:
    """Save complete training state to checkpoint file (atomic, no sidecars).

    Writes EXACTLY one file: checkpoint_path. Never creates/deletes
    best.pt or latest.pt implicitly (that v2 sidecar behavior destroyed the
    historical best checkpoint). The `is_best` flag is accepted for backward
    compatibility but ignored; callers must save best.pt via an explicit
    second save_checkpoint() call to the best.pt path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)

    cfg_dict = {}
    if config is not None:
        if hasattr(config, "_dict") and isinstance(config._dict, dict):
            cfg_dict = dict(config._dict)
        elif isinstance(config, dict):
            cfg_dict = dict(config)
        else:
            for k in dir(config):
                if not k.startswith("_"):
                    try:
                        v = getattr(config, k)
                        if not callable(v):
                            cfg_dict[k] = v
                    except Exception:
                        pass

    model_type = getattr(config, "MODEL_TYPE", "dgfa") if config else "dgfa"
    if ablation is None and config is not None:
        ablation = getattr(config, "ABLATION_ID", None)

    # Unwrap DataParallel / DDP if applicable
    raw_model = network.module if hasattr(network, "module") else network

    checkpoint_data = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "iteration": int(iteration),
        "epoch": int(epoch),
        "best_metric": float(best_metric) if best_metric is not None else None,
        "best_iteration": int(best_iteration) if best_iteration is not None else None,
        "metric_name": str(metric_name),
        "model_type": str(model_type),
        "ablation": str(ablation) if ablation else None,
        "config": cfg_dict,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "ema_state_dict": ema_state_dict,
        "experiment": dict(experiment) if experiment else None,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rng_state": capture_rng_state(),
    }

    # Single atomic write. No best.pt / latest.pt sidecars, ever.
    atomic_torch_save(checkpoint_data, checkpoint_path)

    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str,
    network: Optional[nn.Module] = None,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    device: str = "cpu",
    restore_rng: bool = True,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load checkpoint and restore model, optimizer, scheduler, and RNG states.

    Raises:
      FileNotFoundError: If checkpoint file does not exist.
      ValueError: If checkpoint is invalid or corrupted.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: '{checkpoint_path}'")

    try:
        try:
            data = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except TypeError:
            data = torch.load(checkpoint_path, map_location=device)
    except Exception as e:
        raise ValueError(f"Failed to parse checkpoint file '{checkpoint_path}': {e}") from e

    if not isinstance(data, dict):
        raise ValueError(f"Invalid checkpoint format in '{checkpoint_path}': expected dict, got {type(data)}")

    # Check whether this is a modern unified checkpoint or legacy state_dict
    is_unified = "format_version" in data or "model_state_dict" in data
    raw_model = network.module if (network is not None and hasattr(network, "module")) else network

    if is_unified:
        # Modern checkpoint
        model_state = data.get("model_state_dict")
        if network is not None and model_state is not None:
            try:
                raw_model.load_state_dict(model_state, strict=strict)
            except RuntimeError as e:
                if strict:
                    raise
                print(f"[Checkpoint] Warning on non-strict load: {e}")

        if optimizer is not None and data.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(data["optimizer_state_dict"])
            except Exception as e:
                print(f"[Checkpoint] Warning: Failed to load optimizer state: {e}")

        if scheduler is not None and data.get("scheduler_state_dict") is not None:
            try:
                scheduler.load_state_dict(data["scheduler_state_dict"])
            except Exception as e:
                print(f"[Checkpoint] Warning: Failed to load scheduler state: {e}")

        if scaler is not None and data.get("scaler_state_dict") is not None:
            try:
                scaler.load_state_dict(data["scaler_state_dict"])
            except Exception as e:
                print(f"[Checkpoint] Warning: Failed to load scaler state: {e}")

        if restore_rng and "rng_state" in data:
            restore_rng_state(data["rng_state"])

        return {
            "format_version": data.get("format_version", 1),
            "iteration": data.get("iteration", 0),
            "epoch": data.get("epoch", 0),
            "best_metric": data.get("best_metric"),
            "best_iteration": data.get("best_iteration"),
            "metric_name": data.get("metric_name", "loss"),
            "model_type": data.get("model_type", "dgfa"),
            "ablation": data.get("ablation"),
            "config": data.get("config", {}),
            "ema_state_dict": data.get("ema_state_dict"),
            "experiment": data.get("experiment"),
            "is_legacy": False,
        }

    else:
        # Legacy weight file (raw model state dict or beta/denoiser sub-state dict)
        if network is not None:
            # Check if this state dict matches full model or denoiser/beta submodules
            keys = list(data.keys())
            has_denoiser_prefix = any(k.startswith("denoiser.") for k in keys)
            has_beta_prefix = any(k.startswith("beta_predictor.") for k in keys)

            if has_denoiser_prefix or has_beta_prefix:
                raw_model.load_state_dict(data, strict=False)
            elif hasattr(raw_model, "denoiser") and any("image_proj" in k or "down." in k for k in keys):
                raw_model.denoiser.load_state_dict(data, strict=False)
            elif hasattr(raw_model, "beta_predictor") and any("init_conv" in k or "layers." in k for k in keys):
                raw_model.beta_predictor.load_state_dict(data, strict=False)
            else:
                raw_model.load_state_dict(data, strict=False)

        return {
            "format_version": 1,
            "iteration": 0,
            "epoch": 0,
            "best_metric": None,
            "best_iteration": None,
            "metric_name": "loss",
            "model_type": "unknown",
            "ablation": None,
            "config": {},
            "ema_state_dict": None,
            "experiment": None,
            "is_legacy": True,
        }
