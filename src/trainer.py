"""Trainer for SeaDiff / DGFA-SeaDiff (baseline-preserving).

Fixes vs original:
  - No hard-coded `.cuda()`; single `self.device` used everywhere.
  - Depth normalization is per-sample (shared model/physics.py), identical in
    train/test/eval (original normalized in train only).
  - Ambient light uses tensor-only fast estimate by default (USE_FAST_A),
    avoiding PIL/CPU round-trips in the loop; legacy get_A opt-in.
  - DPM-Solver path fixed: wraps the *denoiser* with captured conditions and
    uses model_type="x_start" when PRE_ORI is True (original wrapped the full
    DocDiff with model_type="noise", which mismatches both signature and the
    x0 objective).
  - Deterministic seeding (SEED) + DataLoader worker seeding.
  - Loss: baseline rec+perceptual preserved; optional freq/color/edge terms.
"""

import copy
import csv
import datetime
import json
import os
import random
import subprocess
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from loss.losses import CombinedLoss
from models.dgfa.docdiff import build_model_from_config
from models.baseline.docdiff import EMA
from models.physics import (
    estimate_atm_light_fast,
    normalize_depth_per_sample,
    recover_scene_radiance,
    transmission_from_beta_depth,
)
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.dpm_solver import DPM_Solver, NoiseScheduleVP, model_wrapper
from models.diffusion.schedule import Schedule
from src.sobel import Laplacian
from torch.utils.data import DataLoader
from torchvision.transforms import Resize
from torchvision.utils import save_image
from tqdm import tqdm
from utils.perceptual_loss import PerceptualLoss
from src.checkpoint import save_checkpoint, load_checkpoint, atomic_torch_save
from src.tiling import tiled_inference, compute_tile_coordinates


VALIDATION_HISTORY_COLUMNS = [
    "iteration",
    "validation_psnr",   # overall clean-validation PSNR (primary selection metric)
    "validation_ssim",   # overall clean-validation SSIM (secondary metric)
    "uieb_val_psnr",
    "uieb_val_ssim",
    "uieb_val_n",
    "euvp_val_psnr",   # sample-weighted aggregate of euvp_dark/imagenet/scenes
    "euvp_val_ssim",
    "euvp_val_n",
    "euvp_dark_val_psnr",
    "euvp_dark_val_ssim",
    "euvp_dark_val_n",
    "euvp_imagenet_val_psnr",
    "euvp_imagenet_val_ssim",
    "euvp_imagenet_val_n",
    "euvp_scenes_val_psnr",
    "euvp_scenes_val_ssim",
    "euvp_scenes_val_n",
    "learning_rate",
    "training_loss",
    "best_so_far",
    "best_iteration",
    "improvement",
    "timestamp",
]


def subset_key_for_root(root: str, fallback_idx: int = 0) -> str:
    """Map a staged VAL root to its per-domain history key.

    staged/UIEB_val90            -> 'uieb'
    staged/EUVP_dark_val_A7      -> 'euvp_dark'
    staged/EUVP_imagenet_val_A7  -> 'euvp_imagenet'
    staged/EUVP_scenes_val100    -> 'euvp_scenes'
    Other EUVP_* roots           -> 'euvp'
    Unknown roots fall back to 'sub{idx}' so per-subset logging never breaks.
    """
    base = os.path.basename(os.path.normpath(str(root))).lower()
    if base.startswith("uieb"):
        return "uieb"
    if "dark" in base:
        return "euvp_dark"
    if "imagenet" in base:
        return "euvp_imagenet"
    if "scenes" in base or "scene" in base:
        return "euvp_scenes"
    if base.startswith("euvp"):
        return "euvp"
    return f"sub{fallback_idx}"


EUVP_SUBSET_KEYS = ("euvp_dark", "euvp_imagenet", "euvp_scenes")


TRAINING_HISTORY_COLUMNS = [
    "iteration",
    "loss",
    "learning_rate",
    "timestamp",
]


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _git_hash() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=10,
        )
        return out.decode().strip()
    except Exception:
        return None


def _as_bool(v, default=False):
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    return str(v).lower() in ("true", "1", "yes", "y")


def set_seed(seed: int = 0):
    seed = int(seed or 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _crop_tiles(img, size=128):
    shape = img.shape
    full_h = size * (shape[2] // size + 1)
    full_w = size * (shape[3] // size + 1)
    one = torch.ones((shape[0], shape[1], full_h, full_w), device=img.device, dtype=img.dtype)
    one[:, :, : shape[2], : shape[3]] = img
    crops = []
    for i in range(shape[2] // size + 1):
        for j in range(shape[3] // size + 1):
            crops.append(one[:, :, i * size: (i + 1) * size, j * size: (j + 1) * size])
    return torch.cat(crops, dim=0)


def _untiles(img, prediction, size=128):
    shape = img.shape
    nh, nw = shape[2] // size + 1, shape[3] // size + 1
    rows = []
    for i in range(nh):
        row = torch.cat(
            [prediction[(i * nw + j) * shape[0]: (i * nw + j + 1) * shape[0]] for j in range(nw)],
            dim=3,
        )
        rows.append(row)
    return torch.cat(rows, dim=2)[:, :, : shape[2], : shape[3]]


def _normalize_device_request(value) -> "torch.device | None":
    """Normalize an explicit device request to torch.device, or None for auto.

    Accepts torch.device, int (cuda index), and strings 'cpu', 'cuda',
    'cuda:N' (case/whitespace/quote tolerant). Returns None for empty/'auto'/
    'none'/'null' so callers fall through to auto-detection. Raises with a
    clear message for genuinely invalid values (never silently falls to CPU).
    """
    if value is None:
        return None
    if isinstance(value, torch.device):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError(f"[resolve_device] Invalid CUDA index: {value!r}")
        return torch.device(f"cuda:{int(value)}")
    s = str(value).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    s = s.replace(" ", "").replace("\t", "")
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    if not s or s.lower() in ("auto", "automatic", "none", "null"):
        return None
    if ":" in s:
        typ, idx = s.split(":", 1)
        typ, idx = typ.strip().lower(), idx.strip()
        if not idx.isdigit():
            raise RuntimeError(
                f"[resolve_device] Invalid device index in {value!r}: "
                "expected 'cpu', 'cuda', or 'cuda:N' (e.g. 'cuda:0')."
            )
        return torch.device(f"{typ}:{int(idx)}")
    return torch.device(s.lower())


def resolve_device(config=None, preferred_device=None) -> torch.device:
    """Resolve compute device respecting config, environment, and availability."""
    if preferred_device is not None:
        parsed = _normalize_device_request(preferred_device)
        if parsed is not None:
            return parsed
    if config is not None:
        dev_cfg = getattr(config, "DEVICE", None)
        parsed = _normalize_device_request(dev_cfg)
        if parsed is not None:
            return parsed
    if not torch.cuda.is_available():
        return torch.device("cpu")
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None and str(local_rank).strip() != "":
        try:
            return torch.device(f"cuda:{int(str(local_rank).strip())}")
        except ValueError:
            pass
    return torch.device("cuda")


class Trainer:
    def __init__(self, config, resume: Optional[str] = None):
        self.config = config
        set_seed(int(getattr(config, "SEED", 0) or 0))
        self.mode = config.MODE
        self.schedule = Schedule(config.SCHEDULE, config.TIMESTEPS)
        self.device = resolve_device(config)
        self.out_channels = config.CHANNEL_Y
        self.network = build_model_from_config(config).to(self.device)
        self.diffusion = GaussianDiffusion(
            self.network.denoiser, config.TIMESTEPS, self.schedule
        ).to(self.device)
        self.optimizer = optim.AdamW(self.network.parameters(), lr=config.LR, weight_decay=1e-4)
        self.use_cosine_lr = _as_bool(getattr(config, "USE_COSINE_LR", False), False)
        self.scheduler = None

        # Production / H100 settings (Stage 7.1)
        self.grad_clip_norm = float(getattr(config, "GRAD_CLIP_NORM", 1.0) or 0.0)
        self.use_amp = _as_bool(getattr(config, "USE_AMP", False), False)
        amp_dtype_str = str(getattr(config, "AMP_DTYPE", "bf16")).lower()
        if amp_dtype_str in ("bf16", "bfloat16"):
            self.amp_dtype = torch.bfloat16
        elif amp_dtype_str in ("fp16", "float16"):
            self.amp_dtype = torch.float16
        else:
            self.amp_dtype = torch.bfloat16
        if self.device.type != "cuda":
            self.use_amp = False

        self.compile_model = _as_bool(getattr(config, "COMPILE_MODEL", False), False)
        if self.compile_model and hasattr(torch, "compile"):
            try:
                self.network.denoiser = torch.compile(self.network.denoiser)
                print("[Trainer] Successfully applied torch.compile to denoiser.")
            except Exception as e:
                print(f"[Trainer] Warning: torch.compile could not be applied: {e}")

        for d in ("TEST_PATH", "VIS_PATH", "TRAIN_PATH", "WEIGHT_SAVE_PATH"):
            p = os.path.join(config.OUTPUT_DIR, getattr(config, d))
            if not os.path.exists(p):
                os.makedirs(p)
        self.test_path = os.path.join(config.OUTPUT_DIR, config.TEST_PATH)
        self.vis_path = os.path.join(config.OUTPUT_DIR, config.VIS_PATH)
        self.train_path = os.path.join(config.OUTPUT_DIR, config.TRAIN_PATH)
        self.weight_save_path = os.path.join(config.OUTPUT_DIR, config.WEIGHT_SAVE_PATH)

        self.pretrained_path_beta_predictor = config.PRETRAINED_PATH_BETA_PREDICTOR
        self.pretrained_path_denoiser = config.PRETRAINED_PATH_DENOISER
        self.pretrained_path_depth_estimator = config.PRETRAINED_PATH_DEPTH_ESTIMATOR

        self.continue_training = config.CONTINUE_TRAINING
        self.continue_training_steps = 0
        self.resume = resume or getattr(config, "RESUME", None)
        self.best_metric = None
        self.best_iteration = None
        self.best_macro_metric = None
        self.best_macro_iteration = None
        self.best_uieb_metric = None
        self.best_uieb_iteration = None
        # Experiment metadata stamped into every checkpoint (Phase 2).
        self.experiment = {
            "experiment": str(getattr(config, "OUTPUT_DIR", "?")),
            "seed": int(getattr(config, "SEED", 0) or 0),
            "git_hash": _git_hash(),
            "val_metric": str(getattr(config, "VAL_METRIC", "psnr") or "psnr").lower(),
        }
        # File logging (Phase 8). Stdout prints are kept; the same lines are
        # also appended to these files so logs survive training completion.
        self.log_dir = os.path.join(config.OUTPUT_DIR, "logs")
        self.metrics_dir = os.path.join(config.OUTPUT_DIR, "metrics")
        self.training_log_path = os.path.join(self.log_dir, "training.log")
        self.validation_log_path = os.path.join(self.log_dir, "validation.log")
        self.system_log_path = os.path.join(self.log_dir, "system.log")
        self.val_history_csv = os.path.join(self.metrics_dir, "validation_history.csv")
        self.val_history_json = os.path.join(self.metrics_dir, "validation_history.json")
        self.val_history: list = []
        self.last_loss: Optional[float] = None
        # Dense per-iteration training-loss history (first-class CSV output).
        # Logged every TRAIN_LOG_EVERY iterations (default 100 -> 4000 rows/400K).
        self.train_history_csv = os.path.join(self.metrics_dir, "training_history.csv")
        self.train_history_json = os.path.join(self.metrics_dir, "training_history.json")
        try:
            self.train_log_every = int(getattr(config, "TRAIN_LOG_EVERY", 100) or 100)
        except Exception:
            self.train_log_every = 100

        self.path_train_gt = config.PATH_GT
        self.path_train_img = config.PATH_IMG
        self.path_train_label_depth = config.PATH_GT_DEPTH
        self.path_train_hist = config.PATH_IMG_HIST

        self.path_test_img = config.PATH_TEST_IMG
        self.path_test_gt = config.PATH_TEST_GT
        self.path_test_label_depth = config.PATH_TEST_GT_DEPTH
        self.path_test_hist = config.PATH_TEST_IMG_HIST

        self.beta_loss = config.BETA_LOSS
        self.pre_ori = config.PRE_ORI
        self.high_low_freq = config.HIGH_LOW_FREQ
        self.image_size = config.IMAGE_SIZE
        self.native_resolution = config.NATIVE_RESOLUTION
        self.iteration_max = config.ITERATION_MAX
        self.LR = config.LR
        self.num_timesteps = config.TIMESTEPS
        self.ema_every = config.EMA_EVERY
        self.start_ema = config.START_EMA
        self.save_model_every = config.SAVE_MODEL_EVERY
        try:
            self.save_last_every = int(getattr(config, "SAVE_LAST_EVERY", self.save_model_every) or self.save_model_every)
        except Exception:
            self.save_last_every = self.save_model_every
        # Final-protocol checkpoint/validation cadence (defaults keep legacy
        # configs working; final config sets 5000 / 20000 explicitly).
        try:
            self.validate_every = int(getattr(config, "VALIDATE_EVERY", 20000) or 20000)
        except Exception:
            self.validate_every = 20000
        self.val_metric = str(getattr(config, "VAL_METRIC", "psnr") or "psnr").lower()
        self.val_inference_mode = str(getattr(config, "VAL_INFERENCE_MODE", "blind_t0") or "blind_t0").lower()
        self.val_ddim_steps = int(getattr(config, "VAL_DDIM_STEPS", 10) or 10)
        self.supervised_regression = _as_bool(getattr(config, "SUPERVISED_REGRESSION", False), False)
        # best_metric semantics for val_metric: psnr/ssim/uciqe/uiqm higher-better;
        # loss/mse lower-better. Resumed checkpoints restore best_metric below.
        self.val_higher_better = self.val_metric not in ("loss", "mse", "mse100")
        self.EMA_or_not = config.EMA
        self.DPM_SOLVER = config.DPM_SOLVER
        self.DPM_STEP = config.DPM_STEP
        self.use_fast_A = _as_bool(getattr(config, "USE_FAST_A", True), True)
        self.sample_steps = getattr(config, "SAMPLE_STEPS", None)
        try:
            self.sample_steps = int(self.sample_steps) if self.sample_steps else None
        except Exception:
            self.sample_steps = None

        if self.mode == 1 and self.resume:
            print(f"[Trainer] Resuming from checkpoint: {self.resume}")
            ckpt_info = load_checkpoint(
                self.resume,
                network=self.network,
                optimizer=self.optimizer,
                device=str(self.device),
                restore_rng=True,
            )
            self.continue_training_steps = ckpt_info.get("iteration", 0)
            self.best_metric = ckpt_info.get("best_metric")
            # v2 checkpoints have no best_iteration; keep None rather than guessing.
            self.best_iteration = ckpt_info.get("best_iteration")
            # last.pt is written BEFORE validation, so its best_* can lag one
            # validation behind a sibling best.pt (post-validation state).
            # Weights still come from the resume checkpoint; only adopt the
            # strictly-better selection threshold so a stale threshold can
            # never overwrite a superior best.pt after resume.
            try:
                sib = os.path.join(self.weight_save_path, "best.pt")
                if os.path.isfile(sib) and os.path.abspath(sib) != os.path.abspath(self.resume):
                    binfo = load_checkpoint(sib, device=str(self.device), restore_rng=False)
                    bb, bi = binfo.get("best_metric"), binfo.get("best_iteration")
                    if bb is not None and (
                        self.best_metric is None
                        or (bb > self.best_metric if self.val_higher_better else bb < self.best_metric)
                    ):
                        self.best_metric = float(bb)
                        self.best_iteration = bi
                        print(f"[Trainer] Adopted best threshold from sibling best.pt: "
                              f"{bb:.4f} @ {bi}")
            except Exception as e:
                print(f"[Trainer] Warning: sibling best.pt adoption skipped: {e}")
            print(f"[Trainer] Resumed successfully at iteration {self.continue_training_steps}")
        elif self.mode == 1 and _as_bool(self.continue_training):
            print("Continue Training (legacy weights)")
            self.network.beta_predictor.load_state_dict(
                torch.load(self.pretrained_path_beta_predictor, map_location=self.device)
            )
            self.network.denoiser.load_state_dict(
                torch.load(self.pretrained_path_denoiser, map_location=self.device)
            )
            self.continue_training_steps = config.CONTINUE_TRAINING_STEPS or 0

        from data.data import build_dataset, seed_worker

        g = torch.Generator()
        g.manual_seed(int(getattr(config, "SEED", 0) or 0))

        num_workers = int(getattr(config, "NUM_WORKERS", 0) or 0)
        pin_memory = _as_bool(getattr(config, "PIN_MEMORY", False), False)
        persistent_workers = _as_bool(getattr(config, "PERSISTENT_WORKERS", False), False) if num_workers > 0 else False
        prefetch_factor = int(getattr(config, "PREFETCH_FACTOR", 2) or 2) if num_workers > 0 else None

        loader_kwargs = dict(
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
        )
        if persistent_workers:
            loader_kwargs["persistent_workers"] = True
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor
        if self.mode == 1:
            dataset_train = build_dataset(config, split="train", seed=int(getattr(config, "SEED", 0) or 0))
            # Dataset-balanced sampling (Phase 10A): equal expected draws per
            # training root so EUVP-scenes (2085) does not drown UIEB (790).
            # Off by default (baseline parity); enabled via BALANCED_SAMPLING.
            self.balanced_sampling = _as_bool(getattr(config, "BALANCED_SAMPLING", False), False)
            train_sampler = None
            train_shuffle = True
            if self.balanced_sampling:
                from torch.utils.data import ConcatDataset as _CD2
                if isinstance(dataset_train, _CD2) and len(dataset_train.datasets) > 1:
                    weights = []
                    for sub in dataset_train.datasets:
                        w = 1.0 / max(1, len(sub))
                        weights.extend([w] * len(sub))
                    train_sampler = torch.utils.data.WeightedRandomSampler(
                        torch.tensor(weights, dtype=torch.double),
                        num_samples=len(dataset_train),
                        replacement=True,
                        generator=g,
                    )
                    train_shuffle = False
            self.dataloader_train = DataLoader(
                dataset_train, batch_size=config.BATCH_SIZE, shuffle=train_shuffle,
                sampler=train_sampler,
                drop_last=False, generator=g, **loader_kwargs,
            )
            dataset_eval = build_dataset(config, split="val")
            self.dataloader_eval = DataLoader(
                dataset_eval, batch_size=config.BATCH_SIZE_VAL, shuffle=False,
                drop_last=False, **loader_kwargs,
            )
            # Per-dataset validation loaders (§6 mandatory): one loader per VAL
            # root so UIEB and EUVP metrics can never hide each other's
            # degradation. Keys: 'uieb'/'euvp' (or 'sub{i}' fallback).
            self.dataloader_eval_subsets = []
            try:
                from torch.utils.data import ConcatDataset as _CDV
                val_roots = getattr(config, "DATASETS", {}).get("VAL", [])
                if isinstance(dataset_eval, _CDV) and len(dataset_eval.datasets) > 1:
                    for i, (sub, root) in enumerate(zip(dataset_eval.datasets, val_roots)):
                        key = subset_key_for_root(root, i)
                        self.dataloader_eval_subsets.append((
                            key, str(root), DataLoader(
                                sub, batch_size=config.BATCH_SIZE_VAL, shuffle=False,
                                drop_last=False, **loader_kwargs,
                            ),
                        ))
            except Exception as e:
                print(f"[Trainer] Warning: per-subset val loaders unavailable: {e}")
                self.dataloader_eval_subsets = []
        else:
            dataset_test = build_dataset(config, split="test")
            self.dataloader_test = DataLoader(
                dataset_test, batch_size=config.BATCH_SIZE_VAL, shuffle=False,
                drop_last=False, **loader_kwargs,
            )
        if self.mode == 1 and _as_bool(config.EMA):
            self.EMA = EMA(0.9999)
            self.ema_model = copy.deepcopy(self.network).to(self.device)
        self.perceptual_module = PerceptualLoss(device=self.device).to(self.device)
        self.criterion = CombinedLoss(
            base=config.LOSS,
            use_perceptual=_as_bool(getattr(config, "USE_PERCEPTUAL_LOSS", True), True),
            perceptual_weight=float(getattr(config, "PERCEPTUAL_WEIGHT", 0.1) or 0.1),
            perceptual=self.perceptual_module,
            use_frequency=_as_bool(getattr(config, "USE_FREQUENCY_LOSS", False)),
            frequency_weight=float(getattr(config, "FREQUENCY_WEIGHT", 0.05) or 0.05),
            use_color=_as_bool(getattr(config, "USE_COLOR_LOSS", False)),
            color_weight=float(getattr(config, "COLOR_WEIGHT", 0.05) or 0.05),
            use_edge=_as_bool(getattr(config, "USE_EDGE_LOSS", False)),
            edge_weight=float(getattr(config, "EDGE_WEIGHT", 0.05) or 0.05),
        )
        if self.high_low_freq == "True" or _as_bool(self.high_low_freq):
            self.high_filter = Laplacian().to(self.device)

    # ---------- shared inference helpers ----------
    def _priors_for(self, img, hist, label_depth):
        """Compute J/T/degr priors identically for baseline and DGFA.

        Baseline path mirrors DGFA_DocDiff.compute_priors math so test/eval
        match training (per-sample depth norm, eps-safe J, fast A default).
        Returns dict(J, t_direct, t_scatter, degr_list|None, depth01).
        """
        img_d = img.to(self.device)
        hist_d = hist.to(self.device)
        depth_d = label_depth.to(self.device)
        if hasattr(self.network, "compute_priors"):
            with torch.no_grad():
                pr = self.network.compute_priors(img_d, hist_d, depth_d, use_fast_A=self.use_fast_A)
            return pr
        with torch.no_grad():
            pred_beta = self.network.beta_predictor(img_d)
            depth01 = normalize_depth_per_sample(depth_d)
            t_direct, t_scatter = transmission_from_beta_depth(pred_beta, depth01)
            atm = estimate_atm_light_fast(img_d) if self.use_fast_A else torch.stack(
                __import__("utils.utils", fromlist=["get_A"]).get_A(c) for c in img_d
            ).to(self.device)
            j = recover_scene_radiance(img_d, t_direct, t_scatter, atm)
        return {"J": j, "t_direct": t_direct, "t_scatter": t_scatter,
                "degr_list": None, "depth01": depth01}

    def _sample(self, img, j, hist, degr_list=None, depth01=None):
        noisy = torch.randn_like(img.to(self.device))
        if _as_bool(self.DPM_SOLVER):
            return self._dpm_sample(noisy, img.to(self.device), j, hist.to(self.device),
                                    degr_list, depth01)
        pre = self.pre_ori if isinstance(self.pre_ori, str) else ("True" if self.pre_ori else "False")
        return self.diffusion(noisy, img.to(self.device), j, hist.to(self.device), pre,
                              degr_list=degr_list, depth01=depth01,
                              steps=self.sample_steps, verbose=False)

    def _dpm_sample(self, x_T, cond, j, hist, degr_list=None, depth01=None):
        """Fixed DPM-Solver: wrap denoiser (not full DocDiff) with conditions.

        Uses model_type x_start when predicting x0 (PRE_ORI True), else noise.
        """
        pre = self.pre_ori if isinstance(self.pre_ori, str) else ("True" if self.pre_ori else "False")
        model_type = "x_start" if pre == "True" else "noise"
        cond_full = torch.cat((cond, j, hist), dim=1).detach()

        def _denoiser_fn(x, t_input, **kwargs):
            x_cat = torch.cat((x, cond_full.expand(x.shape[0], -1, x.shape[2], x.shape[3])), dim=1)
            if degr_list is not None:
                try:
                    return self.network.denoiser(x_cat, t_input, degr_list, depth01)
                except TypeError:
                    pass
            return self.network.denoiser(x_cat, t_input)

        noise_schedule = NoiseScheduleVP(schedule="discrete", betas=self.schedule.get_betas())
        model_fn = model_wrapper(_denoiser_fn, noise_schedule, model_type=model_type, model_kwargs={})
        solver = DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver++")
        return solver.sample(x_T, steps=int(self.DPM_STEP or 20), order=1,
                             skip_type="time_uniform", method="singlestep")

    def test(self):
        with torch.no_grad():
            self.network.beta_predictor.load_state_dict(
                torch.load(self.pretrained_path_beta_predictor, map_location=self.device)
            )
            self.network.denoiser.load_state_dict(
                torch.load(self.pretrained_path_denoiser, map_location=self.device)
            )
            print("Test Model loaded")
            self.network.eval()
            tq = tqdm(self.dataloader_test)
            iteration = 0
            num_iter = 10
            tile_size = int(getattr(self.config, "TILE_SIZE", 128) or 128)
            tile_overlap = int(getattr(self.config, "TILE_OVERLAP", 32) or 32)
            for img, gt, label_depth, hist, name, in_size in tq:
                tq.set_description(f"Iteration {iteration} / {len(self.dataloader_test.dataset)}")
                iteration += 1
                native = _as_bool(self.native_resolution)
                img_dev = img.to(self.device)
                hist_dev = hist.to(self.device)
                depth_dev = label_depth.to(self.device)

                if native:
                    def _sample_tile(c, h, d):
                        pr_tile = self._priors_for(c, h, d)
                        return self._sample(c, pr_tile["J"], h, pr_tile["degr_list"], pr_tile["depth01"])

                    sampled = tiled_inference(
                        self.network,
                        img_dev,
                        hist_dev,
                        depth_dev,
                        diffusion=self.diffusion,
                        tile_size=tile_size,
                        overlap=tile_overlap,
                        use_fast_A=self.use_fast_A,
                        sample_fn=_sample_tile,
                    )
                    pr = self._priors_for(img_dev, hist_dev, depth_dev)
                else:
                    pr = self._priors_for(img_dev, hist_dev, depth_dev)
                    sampled = self._sample(img_dev, pr["J"], hist_dev, pr["degr_list"], pr["depth01"])

                img_save = torch.cat([img_dev.cpu(), gt.cpu(),
                                      pr["J"].cpu(), hist.cpu(), sampled.cpu()], dim=3)
                if not os.path.exists(os.path.join(self.test_path, f"{num_iter}")):
                    os.makedirs(os.path.join(self.test_path, f"{num_iter}"))
                save_image(img_save, os.path.join(self.test_path, f"{num_iter}", f"{name[0]}"), nrow=4)
                if not os.path.exists(os.path.join(self.vis_path, f"{num_iter}")):
                    os.makedirs(os.path.join(self.vis_path, f"{num_iter}"))
                save_image(Resize(in_size)(sampled).cpu(),
                           os.path.join(self.vis_path, f"{num_iter}", f"{name[0]}"))

    def evaluation(self, num_iter, beta_predictor_weight, denoiser_weight):
        with torch.no_grad():
            self.network.beta_predictor.load_state_dict(
                torch.load(beta_predictor_weight, map_location=self.device)
            )
            self.network.denoiser.load_state_dict(
                torch.load(denoiser_weight, map_location=self.device))
            print("Eval Model loaded")
            self.network.eval()
            tq = tqdm(self.dataloader_eval)
            iteration = 0
            tile_size = int(getattr(self.config, "TILE_SIZE", 128) or 128)
            tile_overlap = int(getattr(self.config, "TILE_OVERLAP", 32) or 32)
            for img, gt, label_depth, hist, name, in_size in tq:
                tq.set_description(f"Iteration {iteration} / {len(self.dataloader_eval.dataset)}")
                iteration += 1
                native = _as_bool(self.native_resolution)
                img_dev = img.to(self.device)
                hist_dev = hist.to(self.device)
                depth_dev = label_depth.to(self.device)

                if native:
                    def _sample_tile(c, h, d):
                        pr_tile = self._priors_for(c, h, d)
                        return self._sample(c, pr_tile["J"], h, pr_tile["degr_list"], pr_tile["depth01"])

                    sampled = tiled_inference(
                        self.network,
                        img_dev,
                        hist_dev,
                        depth_dev,
                        diffusion=self.diffusion,
                        tile_size=tile_size,
                        overlap=tile_overlap,
                        use_fast_A=self.use_fast_A,
                        sample_fn=_sample_tile,
                    )
                    pr = self._priors_for(img_dev, hist_dev, depth_dev)
                else:
                    pr = self._priors_for(img_dev, hist_dev, depth_dev)
                    sampled = self._sample(img_dev, pr["J"], hist_dev, pr["degr_list"], pr["depth01"])

                img_save = torch.cat(
                    [img_dev.cpu(), gt.cpu(), pr["J"].cpu(), hist.cpu(),
                     sampled.cpu(), pr["t_direct"].cpu(), pr["t_scatter"].cpu(),
                     label_depth.cpu()], dim=3,
                )
                if not os.path.exists(os.path.join(self.test_path, f"{num_iter}")):
                    os.makedirs(os.path.join(self.test_path, f"{num_iter}"))
                save_image(img_save, os.path.join(self.test_path, f"{num_iter}", f"{name[0]}"), nrow=4)
                if not os.path.exists(os.path.join(self.vis_path, f"{num_iter}")):
                    os.makedirs(os.path.join(self.vis_path, f"{num_iter}"))
                save_image(Resize(in_size)(sampled).cpu(),
                           os.path.join(self.vis_path, f"{num_iter}", f"{name[0]}"))

    # ---------- robust checkpointing (Phase 2: never delete anything) ----------
    def _log(self, message: str, log_file: Optional[str] = None) -> None:
        """Print to stdout AND append to a log file (Phase 8)."""
        print(message, flush=True)
        if log_file:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"{_utc_now_iso()} {message}\n")
            except Exception as e:
                print(f"[Logging] Warning: could not write log file: {e}", flush=True)

    def _checkpoint_payload_kwargs(self, iteration: int):
        ema_sd = None
        if _as_bool(self.EMA_or_not) and hasattr(self, "ema_model"):
            try:
                ema_sd = self.ema_model.state_dict()
            except Exception:
                ema_sd = None
        return dict(
            network=self.network,
            optimizer=self.optimizer,
            iteration=iteration,
            best_metric=self.best_metric,
            best_iteration=self.best_iteration,
            metric_name=self.val_metric,
            config=self.config,
            ema_state_dict=ema_sd,
            experiment=self.experiment,
        )

    def _save_last(self, iteration: int) -> str:
        """Overwrite last.pt atomically. NEVER touches best.pt or numbered files."""
        last_path = os.path.join(self.weight_save_path, "last.pt")
        save_checkpoint(last_path, **self._checkpoint_payload_kwargs(iteration))
        return last_path

    def _save_numbered(self, iteration: int) -> str:
        """Permanent numbered snapshot. MUST NOT be deleted by any later save."""
        num_path = os.path.join(
            self.weight_save_path, f"checkpoint_iter_{int(iteration):06d}.pt"
        )
        save_checkpoint(num_path, **self._checkpoint_payload_kwargs(iteration))
        return num_path

    def _save_best(self, iteration: int) -> str:
        """Overwrite best.pt atomically. NEVER deleted by last/numbered saves."""
        best_path = os.path.join(self.weight_save_path, "best.pt")
        save_checkpoint(best_path, **self._checkpoint_payload_kwargs(iteration))
        return best_path

    def _save_state(self, path, iteration, best_metric, metric_name):
        """Legacy entry point kept for backward compatibility.

        Previously this deleted best.pt as a supposed sidecar (the lost-best
        bug). It now delegates to the robust _save_last() and deletes nothing.
        Extra args are accepted but the trainer's live best state is used.
        """
        return self._save_last(iteration)

    # ---------- validation history (Phases 3-4) ----------
    def _append_training_history(self, row: dict) -> None:
        """Append one dense training-loss row (never overwrites history)."""
        os.makedirs(self.metrics_dir, exist_ok=True)
        is_new = not os.path.isfile(self.train_history_csv)
        with open(self.train_history_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TRAINING_HISTORY_COLUMNS)
            if is_new:
                writer.writeheader()
            writer.writerow({k: row.get(k) for k in TRAINING_HISTORY_COLUMNS})
        try:
            hist = []
            if os.path.isfile(self.train_history_json):
                with open(self.train_history_json, encoding="utf-8") as jf:
                    hist = json.load(jf)
            hist.append(row)
            with open(self.train_history_json, "w", encoding="utf-8") as jf:
                json.dump(hist, jf, indent=2)
        except Exception as e:
            print(f"[Logging] Warning: could not write training_history.json: {e}")

    def _append_validation_history(self, row: dict) -> None:
        os.makedirs(self.metrics_dir, exist_ok=True)
        is_new = not os.path.isfile(self.val_history_csv)
        # Append-compat: an existing file keeps ITS header schema (e.g. a run
        # resumed after a column upgrade); only fresh files take the current
        # schema. Unknown keys are dropped, never crash, never misalign.
        fieldnames = list(VALIDATION_HISTORY_COLUMNS)
        if not is_new:
            try:
                with open(self.val_history_csv, "r", newline="", encoding="utf-8") as f:
                    header = next(csv.reader(f), [])
                if header:
                    fieldnames = header
            except Exception:
                pass
        with open(self.val_history_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if is_new:
                writer.writeheader()
            writer.writerow({k: row.get(k) for k in fieldnames})
        self.val_history.append(row)
        try:
            with open(self.val_history_json, "w", encoding="utf-8") as f:
                json.dump(self.val_history, f, indent=2)
        except Exception as e:
            print(f"[Logging] Warning: could not write validation_history.json: {e}")

    @torch.no_grad()
    def _validate_loader(self, loader, max_batches=None):
        """Blind mean PSNR/SSIM over one loader (never passes GT into x_t).

        Supports VAL_INFERENCE_MODE='blind_t0' (x_t = I, t = 0) and 'ddim'
        (DPM-Solver++ order=1 from pure Gaussian noise with VAL_DDIM_STEPS).
        """
        from models.diffusion.inference import run_blind_inference
        from utils.metrics import psnr as psnr_fn, ssim as ssim_fn
        self.network.eval()
        psnr_vals, ssim_vals = [], []
        n = 0
        for b, (img, gt, label_depth, hist, _, _) in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            img_d = img.to(self.device)
            hist_d = hist.to(self.device)
            depth_d = label_depth.to(self.device)
            if self.use_amp and self.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    denoised = run_blind_inference(
                        self.network,
                        self.schedule,
                        img_d,
                        hist_d,
                        depth_d,
                        mode=self.val_inference_mode,
                        ddim_steps=self.val_ddim_steps,
                        seed=42 + b * 100,
                        use_fast_A=self.use_fast_A,
                    )
            else:
                denoised = run_blind_inference(
                    self.network,
                    self.schedule,
                    img_d,
                    hist_d,
                    depth_d,
                    mode=self.val_inference_mode,
                    ddim_steps=self.val_ddim_steps,
                    seed=42 + b * 100,
                    use_fast_A=self.use_fast_A,
                )
            denoised = denoised.float().cpu()
            gt_c = gt.float().cpu()
            for i in range(denoised.shape[0]):
                try:
                    psnr_vals.append(float(psnr_fn(denoised[i], gt_c[i])))
                    ssim_vals.append(float(ssim_fn(denoised[i], gt_c[i])))
                except Exception:
                    continue
                n += 1
        self.network.train()
        if not psnr_vals:
            return float("nan"), float("nan"), n
        return float(sum(psnr_vals) / len(psnr_vals)), float(sum(ssim_vals) / len(ssim_vals)), n

    @torch.no_grad()
    def validate_metric(self, max_batches=None):
        """Fast deterministic validation: mean PSNR and SSIM of t=0 denoised vs GT.

        Uses a single direct-denoiser forward per val sample (no diffusion
        sampling loop), so it is cheap enough to run every VALIDATE_EVERY
        steps. Higher PSNR/SSIM is better. Returns (mean_psnr, mean_ssim, n).
        Overall aggregate; see validate_metric_per_subset for UIEB/EUVP split.
        """
        return self._validate_loader(self.dataloader_eval, max_batches)

    @torch.no_grad()
    def validate_metric_per_subset(self, max_batches=None):
        """Per-dataset clean validation. Returns {key: (psnr, ssim, n)}.

        Keys follow subset_key_for_root ('uieb'/'euvp'/...). Falls back to a
        single {'overall': ...} entry when per-subset loaders are unavailable.
        Deterministic: same t=0 forward, no augmentation, fixed order.
        """
        subsets = getattr(self, "dataloader_eval_subsets", [])
        if not subsets:
            psnr, ssim, n = self._validate_loader(self.dataloader_eval, max_batches)
            return {"overall": (psnr, ssim, n)}
        out = {}
        for key, _root, loader in subsets:
            out[key] = self._validate_loader(loader, max_batches)
        return out

    def train(self):
        optimizer = self.optimizer
        iteration = self.continue_training_steps
        # ---- run header: stdout + persistent logs (Phase 8) ----
        try:
            import torch as _torch

            cuda_ver = _torch.version.cuda or "n/a"
            torch_ver = _torch.__version__
        except Exception:
            cuda_ver, torch_ver = "n/a", "n/a"
        try:
            gpu_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu"
        except Exception:
            gpu_name = str(self.device)
        print("Starting Training", f"Step is {self.num_timesteps}")
        total_params = sum(p.numel() for p in self.network.parameters() if p.requires_grad)
        print(f"Trainable parameters: {total_params}")
        # ---- run header: stdout + persistent logs (Phase 8) ----
        header_lines = [
            f"experiment={getattr(self.config, 'OUTPUT_DIR', '?')}",
            f"start_utc={_utc_now_iso()}",
            f"git_hash={self.experiment.get('git_hash')}",
            f"config={dict(getattr(self.config, '_dict', {}))}",
            f"python={sys.version.split()[0]}",
            f"launch_argv={sys.argv}",
            f"device={self.device} gpu={gpu_name} cuda={cuda_ver} torch={torch_ver}",
            f"seed={self.experiment.get('seed')} balanced_sampling={getattr(self, 'balanced_sampling', False)}",
            f"iteration_max={self.iteration_max} save_every={self.save_model_every} "
            f"validate_every={self.validate_every} val_metric={self.val_metric} "
            f"train_log_every={self.train_log_every} "
            f"augment_hflip={getattr(self.config, 'USE_AUGMENT_HFLIP', False)} "
            f"color_loss={getattr(self.config, 'USE_COLOR_LOSS', False)}:{getattr(self.config, 'COLOR_WEIGHT', 0.05)}",
            f"datasets={getattr(self.config, 'DATASETS', None)}",
        ]
        try:
            tr_ds = self.dataloader_train.dataset
            from torch.utils.data import ConcatDataset as _CDH
            if isinstance(tr_ds, _CDH):
                header_lines.append(
                    f"train_total={len(tr_ds)} "
                    + " ".join(f"sub{i}={len(d)}" for i, d in enumerate(tr_ds.datasets))
                )
            else:
                header_lines.append(f"train_total={len(tr_ds)}")
            header_lines.append(
                f"val_total={len(self.dataloader_eval.dataset)} "
                f"batch={getattr(self.config, 'BATCH_SIZE', '?')}"
            )
        except Exception as e:
            header_lines.append(f"dataset-logging warning: {e}")
        if self.continue_training_steps:
            header_lines.append(
                f"resumed_from_iteration={self.continue_training_steps} "
                f"best_metric={self.best_metric} best_iteration={self.best_iteration}"
            )
        run_header = (
            f"[Run] device={self.device} gpu={gpu_name} "
            f"iteration_max={self.iteration_max} save_every={self.save_model_every} "
            f"validate_every={self.validate_every} val_metric={self.val_metric} "
            f"output_dir={getattr(self.config, 'OUTPUT_DIR', '?')}"
        )
        print(run_header)
        for line in header_lines:
            self._log(f"[Run] {line}", self.system_log_path)
        self._log(
            f"training start iteration={iteration} best_{self.val_metric}={self.best_metric} "
            f"best_iteration={self.best_iteration}",
            self.training_log_path,
        )
        if self.use_cosine_lr:
            eta_min = float(self.LR) * 0.05
            t_max = max(1, int(self.iteration_max))
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=t_max, eta_min=eta_min
            )
            if self.continue_training_steps > 0:
                import math as _m
                steps_done = min(int(self.continue_training_steps), t_max)
                lr_now = eta_min + (float(self.LR) - eta_min) * (1.0 + _m.cos(_m.pi * steps_done / t_max)) / 2.0
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now
                self.scheduler.last_epoch = steps_done
                print(f"[Trainer] CosineAnnealingLR resumed at step {steps_done}/{t_max} (lr={lr_now:.6e})")
        pre = self.pre_ori if isinstance(self.pre_ori, str) else ("True" if self.pre_ori else "False")
        while iteration < self.iteration_max:
            tq = tqdm(self.dataloader_train, mininterval=15.0)
            for img, gt, label_depth, hist, _, _ in tq:
                tq.set_description(f"Iteration {iteration} / {self.iteration_max}")
                self.network.train()
                optimizer.zero_grad()
                if self.supervised_regression:
                    from models.diffusion.inference import compute_model_priors, _call_denoiser
                    img_d = img.to(self.device, non_blocking=True)
                    his_d = hist.to(self.device, non_blocking=True)
                    dep_d = label_depth.to(self.device, non_blocking=True)
                    t_zero = torch.zeros(img_d.shape[0], dtype=torch.long, device=self.device)
                    if self.use_amp and self.device.type == "cuda":
                        with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                            priors = compute_model_priors(self.network, img_d, his_d, dep_d, use_fast_A=self.use_fast_A)
                            x_cat = torch.cat((img_d.detach(), img_d.detach(), priors["J"], his_d), dim=1)
                            denoised_J = _call_denoiser(self.network, x_cat, t_zero, priors)
                    else:
                        priors = compute_model_priors(self.network, img_d, his_d, dep_d, use_fast_A=self.use_fast_A)
                        x_cat = torch.cat((img_d.detach(), img_d.detach(), priors["J"], his_d), dim=1)
                        denoised_J = _call_denoiser(self.network, x_cat, t_zero, priors)
                    J, T_direct, T_scatter = priors["J"], priors["t_direct"], priors["t_scatter"]
                    target = gt.to(self.device)
                else:
                    t = torch.randint(0, self.num_timesteps, (img.shape[0],)).long().to(self.device)
                    if self.use_amp and self.device.type == "cuda":
                        with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                            J, noise_ref, denoised_J, T_direct, T_scatter = self.network(
                                gt.to(self.device, non_blocking=True),
                                img.to(self.device, non_blocking=True),
                                hist.to(self.device, non_blocking=True),
                                label_depth.to(self.device, non_blocking=True),
                                t,
                                self.diffusion,
                                use_fast_A=self.use_fast_A,
                            )
                    else:
                        J, noise_ref, denoised_J, T_direct, T_scatter = self.network(
                            gt.to(self.device),
                            img.to(self.device),
                            hist.to(self.device),
                            label_depth.to(self.device),
                            t,
                            self.diffusion,
                            use_fast_A=self.use_fast_A,
                        )
                    target = gt.to(self.device) if pre == "True" else noise_ref.to(self.device)
                # Loss computation strictly in FP32
                loss, parts = self.criterion(denoised_J.float(), target.float())
                if not torch.isfinite(loss):
                    self._log(f"[FATAL] Non-finite loss ({loss.item()}) at iteration {iteration}; aborting without overwriting last.pt.", self.training_log_path)
                    raise RuntimeError(f"Non-finite loss at iteration {iteration}: {loss.item()}")
                loss.backward()
                if self.grad_clip_norm > 0.0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.network.parameters(), max_norm=self.grad_clip_norm
                    )
                    postfix_dict = {"loss": loss, "grad_norm": grad_norm, **parts}
                else:
                    postfix_dict = {"loss": loss, **parts}
                optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                tq.set_postfix({k: (v.item() if torch.is_tensor(v) else v) for k, v in
                                postfix_dict.items()})
                try:
                    self.last_loss = float(loss.detach().float().cpu().item())
                except Exception:
                    pass
                if iteration % 1000 == 0:
                    img_save = torch.cat(
                        [img.float(), gt.float(), J.detach().float().cpu(),
                         denoised_J.detach().float().cpu(), hist.float(),
                         T_direct.detach().float().cpu(), T_scatter.detach().float().cpu(),
                         label_depth.float()], dim=3,
                    )
                    save_image(torch.clamp(img_save, 0.0, 1.0), os.path.join(self.train_path, f"{iteration}.png"), nrow=4)
                iteration += 1
                if iteration % self.train_log_every == 0:
                    try:
                        lr_now = float(optimizer.param_groups[0].get("lr", float("nan")))
                    except Exception:
                        lr_now = float("nan")
                    self._append_training_history({
                        "iteration": int(iteration),
                        "loss": self.last_loss,
                        "learning_rate": lr_now,
                        "timestamp": _utc_now_iso(),
                    })
                if _as_bool(self.EMA_or_not):
                    if iteration % self.ema_every == 0 and iteration > self.start_ema:
                        print("EMA update")
                        self.EMA.update_model_average(self.ema_model, self.network)
                # ---- robust periodic checkpointing (Phase 2) ----
                # last.pt: latest state (atomic overwrite). Numbered snapshot:
                # permanent, never deleted. Neither touches best.pt, ever.
                if iteration % self.save_last_every == 0 and iteration % self.save_model_every != 0:
                    if not os.path.exists(self.weight_save_path):
                        os.makedirs(self.weight_save_path)
                    self._save_last(iteration)
                    self._log(
                        f"[Checkpoint] last.pt updated at iteration {iteration} "
                        f"(best_{self.val_metric}={self.best_metric} "
                        f"best_iteration={self.best_iteration})",
                        self.training_log_path,
                    )
                if iteration % self.save_model_every == 0:
                    if not os.path.exists(self.weight_save_path):
                        os.makedirs(self.weight_save_path)
                    last_path = self._save_last(iteration)
                    num_path = self._save_numbered(iteration)
                    self._log(
                        f"[Checkpoint] last.pt updated at iteration {iteration} "
                        f"(best_{self.val_metric}={self.best_metric} "
                        f"best_iteration={self.best_iteration})",
                        self.training_log_path,
                    )
                    self._log(
                        f"[Checkpoint] numbered snapshot saved: {num_path}",
                        self.training_log_path,
                    )
                # ---- validation + early-best tracking (Phases 3-4) ----
                # Primary selection metric: validation PSNR. Secondary: SSIM.
                # Test sets are NEVER consulted here (scientific rule).
                if iteration % self.validate_every == 0:
                    per = self.validate_metric_per_subset()
                    # Overall = sample-weighted mean of subsets (exact == the
                    # sequential overall loader when subsets partition it).
                    tot_n = sum(v[2] for v in per.values())
                    if tot_n > 0:
                        val_psnr = sum(v[0] * v[2] for v in per.values()
                                       if v[0] == v[0]) / tot_n
                        val_ssim = sum(v[1] * v[2] for v in per.values()
                                       if v[1] == v[1]) / tot_n
                        val_n = tot_n
                    else:
                        val_psnr, val_ssim, val_n = float("nan"), float("nan"), 0
                    uieb = per.get("uieb", (float("nan"), float("nan"), 0))
                    # EUVP aggregate: sample-weighted mean over whichever EUVP
                    # domain subsets are present ('euvp' legacy key or the
                    # euvp_dark/imagenet/scenes domain keys). Keeps the
                    # euvp_val_* history columns comparable across configs.
                    euvp_parts = ([per[k] for k in EUVP_SUBSET_KEYS if k in per]
                                  or ([per["euvp"]] if "euvp" in per else []))
                    euvp_n = sum(v[2] for v in euvp_parts)
                    if euvp_n > 0:
                        euvp = (
                            sum(v[0] * v[2] for v in euvp_parts if v[0] == v[0]) / euvp_n,
                            sum(v[1] * v[2] for v in euvp_parts if v[1] == v[1]) / euvp_n,
                            euvp_n,
                        )
                    else:
                        euvp = (float("nan"), float("nan"), 0)
                    dom = {k: per.get(k, (float("nan"), float("nan"), 0))
                           for k in EUVP_SUBSET_KEYS}
                    try:
                        lr_now = float(optimizer.param_groups[0].get("lr", float("nan")))
                    except Exception:
                        lr_now = float("nan")
                    prev_best = self.best_metric
                    if self.val_metric in ("ssim",):
                        score, higher = val_ssim, True
                    else:
                        score, higher = val_psnr, self.val_higher_better
                    improved = (
                        score == score  # not NaN
                        and (
                            prev_best is None
                            or (score > prev_best if higher
                                else score < prev_best)
                        )
                    )
                    improvement = (
                        (float(score) - float(prev_best))
                        if (improved and prev_best is not None) else 0.0
                    )
                    if improved:
                        self.best_metric = float(score)
                        self.best_iteration = int(iteration)
                        best_path = self._save_best(iteration)
                        self._log(
                            f"[Checkpoint] best.pt updated at iteration {iteration} "
                            f"({self.val_metric}={self.best_metric:.4f} "
                            f"improvement={improvement:+.4f})",
                            self.validation_log_path,
                        )
                    else:
                        self._log(
                            f"[Checkpoint] best.pt kept "
                            f"({self.val_metric}={self.best_metric} "
                            f"best_iteration={self.best_iteration})",
                            self.validation_log_path,
                        )
                    # Also track equal-weight Macro PSNR (25% per domain) and UIEB-90 PSNR
                    # so large subsets (e.g. EUVP-Dark 49%) cannot hijack checkpoint selection.
                    valid_psnrs = [v[0] for v in per.values() if v[2] > 0 and v[0] == v[0]]
                    macro_psnr = float(sum(valid_psnrs) / len(valid_psnrs)) if valid_psnrs else float("nan")
                    uieb_p = float(uieb[0])
                    if macro_psnr == macro_psnr and (self.best_macro_metric is None or macro_psnr > self.best_macro_metric):
                        self.best_macro_metric = macro_psnr
                        self.best_macro_iteration = int(iteration)
                        save_checkpoint(
                            os.path.join(self.weight_save_path, "best_macro.pt"),
                            **self._checkpoint_payload_kwargs(iteration),
                        )
                        self._log(
                            f"[Checkpoint] best_macro.pt updated at iteration {iteration} "
                            f"(macro_psnr={macro_psnr:.4f})",
                            self.validation_log_path,
                        )
                    if uieb_p == uieb_p and (self.best_uieb_metric is None or uieb_p > self.best_uieb_metric):
                        self.best_uieb_metric = uieb_p
                        self.best_uieb_iteration = int(iteration)
                        save_checkpoint(
                            os.path.join(self.weight_save_path, "best_uieb.pt"),
                            **self._checkpoint_payload_kwargs(iteration),
                        )
                        self._log(
                            f"[Checkpoint] best_uieb.pt updated at iteration {iteration} "
                            f"(uieb_psnr={uieb_p:.4f})",
                            self.validation_log_path,
                        )
                    dom_str = " ".join(
                        f"[{k} {dom[k][0]:.4f}/{dom[k][1]:.4f} n={dom[k][2]}]"
                        for k in EUVP_SUBSET_KEYS if k in per)
                    self._log(
                        f"[Validation] iteration {iteration}: "
                        f"mean_psnr={val_psnr:.4f} mean_ssim={val_ssim:.4f} over n={val_n} "
                        f"[uieb psnr={uieb[0]:.4f} ssim={uieb[1]:.4f} n={uieb[2]}] "
                        f"[euvp psnr={euvp[0]:.4f} ssim={euvp[1]:.4f} n={euvp[2]}] "
                        f"{dom_str} "
                        f"(previous best={prev_best})",
                        self.validation_log_path,
                    )
                    print(f"[Validation] iteration {iteration}: "
                          f"mean_psnr={val_psnr:.4f} mean_ssim={val_ssim:.4f} over n={val_n} "
                          f"[uieb {uieb[0]:.4f}/{uieb[1]:.4f}] [euvp {euvp[0]:.4f}/{euvp[1]:.4f}] "
                          f"{dom_str} "
                          f"(previous best={prev_best})")
                    self._append_validation_history({
                        "iteration": int(iteration),
                        "validation_psnr": float(val_psnr),
                        "validation_ssim": float(val_ssim),
                        "uieb_val_psnr": float(uieb[0]),
                        "uieb_val_ssim": float(uieb[1]),
                        "uieb_val_n": int(uieb[2]),
                        "euvp_val_psnr": float(euvp[0]),
                        "euvp_val_ssim": float(euvp[1]),
                        "euvp_val_n": int(euvp[2]),
                        "euvp_dark_val_psnr": float(dom["euvp_dark"][0]),
                        "euvp_dark_val_ssim": float(dom["euvp_dark"][1]),
                        "euvp_dark_val_n": int(dom["euvp_dark"][2]),
                        "euvp_imagenet_val_psnr": float(dom["euvp_imagenet"][0]),
                        "euvp_imagenet_val_ssim": float(dom["euvp_imagenet"][1]),
                        "euvp_imagenet_val_n": int(dom["euvp_imagenet"][2]),
                        "euvp_scenes_val_psnr": float(dom["euvp_scenes"][0]),
                        "euvp_scenes_val_ssim": float(dom["euvp_scenes"][1]),
                        "euvp_scenes_val_n": int(dom["euvp_scenes"][2]),
                        "learning_rate": lr_now,
                        "training_loss": self.last_loss,
                        "best_so_far": self.best_metric,
                        "best_iteration": self.best_iteration,
                        "improvement": float(improvement),
                        "timestamp": _utc_now_iso(),
                    })
        self._log(
            f"training complete end_utc={_utc_now_iso()} final_iteration={iteration} "
            f"best_{self.val_metric}={self.best_metric} best_iteration={self.best_iteration}",
            self.training_log_path,
        )
        self._log(
            f"training complete end_utc={_utc_now_iso()} final_iteration={iteration}",
            self.system_log_path,
        )


def dpm_solver(betas, model, x_T, steps, model_kwargs=None):
    """Backwards-compatible helper (kept for external callers).

    NOTE: for SeaDiff x0 models, prefer Trainer._dpm_sample which sets
    model_type='x_start' and wraps the denoiser with conditions. This legacy
    entry keeps the old signature but defaults to x_start (correct for the
    paper's PRE_ORI=True setting).
    """
    noise_schedule = NoiseScheduleVP(schedule="discrete", betas=betas)
    model_fn = model_wrapper(model, noise_schedule, model_type="x_start",
                             model_kwargs=model_kwargs or {})
    solver = DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver++",
                        correcting_x0_fn="dynamic_thresholding")
    return solver.sample(x_T, steps=steps, order=1, skip_type="time_uniform", method="singlestep")
