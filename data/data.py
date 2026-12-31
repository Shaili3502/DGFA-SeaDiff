import os
import random

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision.transforms import (
    Compose,
    InterpolationMode,
    Resize,
    ToTensor,
)


def ImageTransform(loadSize):
    return {
        "train": Compose(
            [
                Resize(loadSize, interpolation=InterpolationMode.BILINEAR),
                ToTensor(),
            ]
        ),
        "test": Compose(
            [
                Resize(loadSize, interpolation=InterpolationMode.BILINEAR),
                ToTensor(),
            ]
        ),
    }


def _sorted_names(path):
    return sorted(
        n for n in os.listdir(path) if os.path.isfile(os.path.join(path, n))
    )


def resolve_dataset_subdirs(root_dir):
    """Resolve the 4 modality subdirectories for a dataset root.

    Supports both official SeaDiff conventions:
      - input/
      - label/ (preferred) or gt/
      - depth/
      - histo/ (preferred) or hist/

    Args:
        root_dir (str): Root directory of dataset split (e.g. 'datasets/UIEB/train').

    Returns:
        tuple: (path_img, path_gt, path_depth, path_hist)
    """
    path_img = os.path.join(root_dir, "input")

    # Resolve ground truth: prefer 'label' (official SeaDiff), fallback to 'gt'
    p_label = os.path.join(root_dir, "label")
    p_gt = os.path.join(root_dir, "gt")
    if os.path.isdir(p_label):
        path_gt = p_label
    elif os.path.isdir(p_gt):
        path_gt = p_gt
    else:
        path_gt = p_label  # Default to official naming for clearer error message

    # Resolve depth
    path_depth = os.path.join(root_dir, "depth")

    # Resolve histogram: prefer 'histo' (official SeaDiff), fallback to 'hist'
    p_histo = os.path.join(root_dir, "histo")
    p_hist = os.path.join(root_dir, "hist")
    if os.path.isdir(p_histo):
        path_hist = p_histo
    elif os.path.isdir(p_hist):
        path_hist = p_hist
    else:
        path_hist = p_histo  # Default to official naming for clearer error message

    return path_img, path_gt, path_depth, path_hist


class UIEData(Dataset):
    """Paired UIE dataset with deterministic filename-based pairing.

    Supports both:
      - Direct folder paths (path_img, path_gt, path_gt_depth, path_img_hist)
      - Factory construction via `UIEData.from_root(root_dir)` supporting official
        SeaDiff structure (input, label/gt, depth, histo/hist).

    Optional paired horizontal-flip augmentation (train mode only):
      - Applied identically to input / GT / depth (all spatially aligned).
      - The histo modality is a precomputed RGBuv color-histogram feature
        (global color distribution, NOT spatially aligned), which is invariant
        under horizontal flip — so it is intentionally LEFT unaugmented.
        Flipping the histo image would corrupt its bin layout.
      - Photometric augmentation is NOT offered: input brightness/contrast/color
        changes would invalidate the precomputed histo (derived from the input)
        unless it is recomputed online via RGBuvHistBlock (out of scope).
      - Decision is per-sample deterministic: RNG seeded with (seed + idx), so
        the same sample always flips the same way for a given seed (reproducible,
        DataLoader-shuffle independent). Validation/test never augment.
    """

    def __init__(
        self, path_img, path_gt, path_gt_depth, path_img_hist, loadSize, mode=1,
        seed=0, augment_hflip=False,
    ):
        super().__init__()
        self.path_img = path_img
        self.path_gt = path_gt
        self.path_gt_depth = path_gt_depth
        self.path_img_hist = path_img_hist

        self.loadsize = loadSize  # e.g. (336, 336) or 336
        self.mode = mode
        self.seed = int(seed or 0)
        self.augment_hflip = bool(augment_hflip) and (mode == 1)

        img_names = _sorted_names(self.path_img)
        gt_names = set(_sorted_names(self.path_gt))
        depth_names = set(_sorted_names(self.path_gt_depth))
        hist_names = set(_sorted_names(self.path_img_hist))

        # Check duplicate / case collisions
        lower_map = {}
        for n in img_names:
            nl = n.lower()
            if nl in lower_map:
                raise ValueError(
                    f"Filename duplicate / case collision detected: '{n}' and '{lower_map[nl]}'"
                )
            lower_map[nl] = n

        pairs = []
        for n in img_names:
            if n not in gt_names:
                raise FileNotFoundError(f"GT missing for input {n} in {self.path_gt}")
            if n not in depth_names:
                raise FileNotFoundError(
                    f"Depth missing for input {n} in {self.path_gt_depth}"
                )
            if n not in hist_names:
                raise FileNotFoundError(
                    f"Hist missing for input {n} in {self.path_img_hist}"
                )
            pairs.append(n)
        if not pairs:
            raise RuntimeError(f"No paired samples found in {self.path_img}")
        self.names = pairs  # deterministic sorted order
        if mode == 1:
            self.ImgTrans = ImageTransform(loadSize)["train"]
        else:
            self.ImgTrans = ImageTransform(loadSize)["test"]

    @classmethod
    def from_root(cls, root_dir, loadSize, mode=1, seed=0, augment_hflip=False):
        """Instantiate UIEData from a dataset root containing input, label/gt, depth, histo/hist."""
        p_img, p_gt, p_depth, p_hist = resolve_dataset_subdirs(root_dir)
        return cls(p_img, p_gt, p_depth, p_hist, loadSize=loadSize, mode=mode,
                   seed=seed, augment_hflip=augment_hflip)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img = Image.open(os.path.join(self.path_img, name)).convert("RGB")
        gt = Image.open(os.path.join(self.path_gt, name)).convert("RGB")
        label_depth = Image.open(
            os.path.join(self.path_gt_depth, name)
        ).convert("RGB")
        img_hist = Image.open(
            os.path.join(self.path_img_hist, name)
        ).convert("RGB")

        h, w = img.size

        if self.mode == 1:
            # Per-sample generator: identical transform across the
            # four modalities without touching global RNG state.
            # (Current transform is deterministic Resize; seed kept for future
            # random crops/flips and for reproducibility audits.)
            g = torch.Generator()
            g.manual_seed((self.seed + idx) % (2**32))
            do_flip = False
            if self.augment_hflip:
                # Deterministic per-sample coin flip (p=0.5), reproducible for
                # a given (seed, idx); independent of DataLoader order/workers.
                do_flip = bool((torch.rand(1, generator=g) < 0.5).item())
            else:
                _ = torch.rand(1, generator=g)  # advance; documents intent
            img = self.ImgTrans(img)
            gt = self.ImgTrans(gt)
            label_depth = self.ImgTrans(label_depth)
            img_hist = self.ImgTrans(img_hist)
            if do_flip:
                # Paired flip on spatially-aligned modalities only. Histo is a
                # flip-invariant global color histogram -> left as-is (correct).
                img = torch.flip(img, dims=[2])
                gt = torch.flip(gt, dims=[2])
                label_depth = torch.flip(label_depth, dims=[2])
        else:
            img = self.ImgTrans(img)
            gt = self.ImgTrans(gt)
            label_depth = self.ImgTrans(label_depth)
            img_hist = self.ImgTrans(img_hist)

        # Integrity check: do not silently pass malformed NaN / Inf data
        for tag, t in [("img", img), ("gt", gt), ("depth", label_depth), ("hist", img_hist)]:
            if torch.isnan(t).any() or torch.isinf(t).any():
                raise ValueError(
                    f"Malformed data: NaN or Inf detected in {tag} for sample '{name}'"
                )

        return img, gt, label_depth, img_hist, name, (h, w)


def build_dataset(config, split="train", seed=None):
    """Build dataset from configuration, supporting single root, multi-dataset lists, or legacy paths.

    Priority:
      1. DATASETS dictionary in config (e.g. DATASETS.TRAIN or DATASETS['TRAIN'] as list of paths).
         Builds a UIEData for each root and returns ConcatDataset(datasets) if multiple.
      2. Legacy individual paths (PATH_IMG, PATH_GT, PATH_GT_DEPTH, PATH_IMG_HIST for train;
         PATH_TEST_* for eval/test).

    Args:
        config: Loaded Config object.
        split (str): 'train', 'val', or 'test'.
        seed (int, optional): Random seed override.

    Returns:
        Dataset: A UIEData or ConcatDataset instance.
    """
    effective_seed = int(seed if seed is not None else getattr(config, "SEED", 0) or 0)
    mode = 1 if split.lower() == "train" else 0
    load_size = config.IMAGE_SIZE
    # Paired hflip augmentation: train split only, opt-in via config flag
    # (default off = baseline parity). Never applied to val/test.
    _aug_raw = getattr(config, "USE_AUGMENT_HFLIP", False)
    if isinstance(_aug_raw, bool):
        use_hflip = _aug_raw and mode == 1
    elif _aug_raw is None:
        use_hflip = False
    else:
        use_hflip = (str(_aug_raw).lower() in ("true", "1", "yes", "y")) and mode == 1

    # 1. Check for modern DATASETS block
    datasets_cfg = getattr(config, "DATASETS", None)
    if isinstance(datasets_cfg, dict):
        key = split.upper()
        if key in datasets_cfg and datasets_cfg[key]:
            roots = datasets_cfg[key]
            if isinstance(roots, str):
                roots = [roots]
            datasets = [
                UIEData.from_root(r.strip(), loadSize=load_size, mode=mode,
                                  seed=effective_seed, augment_hflip=use_hflip)
                for r in roots if r and r.strip()
            ]
            if not datasets:
                raise RuntimeError(f"No valid dataset roots configured under DATASETS.{key}")
            if len(datasets) == 1:
                return datasets[0]
            return ConcatDataset(datasets)

    # 2. Fallback to legacy path configurations
    if split.lower() == "train":
        p_img = getattr(config, "PATH_IMG", "")
        p_gt = getattr(config, "PATH_GT", "")
        p_depth = getattr(config, "PATH_GT_DEPTH", "")
        p_hist = getattr(config, "PATH_IMG_HIST", "")
    else:
        p_img = getattr(config, "PATH_TEST_IMG", "")
        p_gt = getattr(config, "PATH_TEST_GT", "")
        p_depth = getattr(config, "PATH_TEST_GT_DEPTH", "")
        p_hist = getattr(config, "PATH_TEST_IMG_HIST", "")

    p_img = str(p_img or "").strip()
    p_gt = str(p_gt or "").strip()
    p_depth = str(p_depth or "").strip()
    p_hist = str(p_hist or "").strip()

    # If user provided a dataset root path directly to PATH_IMG (or p_gt/p_hist missing but p_img exists)
    if p_img and not p_gt and os.path.isdir(p_img):
        parent = os.path.dirname(os.path.abspath(p_img)) if os.path.basename(p_img) == "input" else p_img
        resolved_img, resolved_gt, resolved_depth, resolved_hist = resolve_dataset_subdirs(parent)
        p_img = p_img if os.path.basename(p_img) == "input" else resolved_img
        p_gt = p_gt or resolved_gt
        p_depth = p_depth or resolved_depth
        p_hist = p_hist or resolved_hist

    return UIEData(
        p_img, p_gt, p_depth, p_hist,
        loadSize=load_size, mode=mode, seed=effective_seed,
        augment_hflip=use_hflip,
    )


def seed_worker(worker_id):
    """DataLoader worker_init_fn for reproducibility (use with `seed`)."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(worker_seed)
