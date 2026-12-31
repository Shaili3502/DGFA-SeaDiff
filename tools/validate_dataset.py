"""Dataset validation tool for SeaDiff / DGFA-SeaDiff.

Validates paired underwater image enhancement datasets (Input, GT, Depth, Histogram)
before training or evaluation.

Performs exhaustive verification:
  - Directory existence and readability
  - Missing and extra files across modalities
  - Duplicate / collision filenames
  - Corrupt or unreadable image files (via PIL verify + decode)
  - Channel format and consistency (expects 3-channel RGB or valid 1-channel depth)
  - Dimension consistency across paired modalities
  - Numerical checks: NaN, Inf, and value ranges in [0, 255] / [0.0, 1.0]

Usage:
  python tools/validate_dataset.py --config conf.yml
  python tools/validate_dataset.py --path_img data/train/input --path_gt data/train/gt ...
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config
from data.data import resolve_dataset_subdirs

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _list_image_files(directory: str) -> List[str]:
    """Return sorted filenames of images in directory."""
    if not os.path.isdir(directory):
        return []
    names = []
    for f in os.listdir(directory):
        full_path = os.path.join(directory, f)
        if os.path.isfile(full_path):
            ext = os.path.splitext(f)[1].lower()
            if ext in VALID_IMAGE_EXTENSIONS:
                names.append(f)
    return sorted(names)


class DatasetValidator:
    def __init__(
        self,
        path_img: str,
        path_gt: str = "",
        path_depth: str = "",
        path_hist: str = "",
        name: str = "Dataset",
        verbose: bool = False,
        non_reference: bool = False,
    ):
        self.path_img = path_img
        self.path_gt = path_gt
        self.path_depth = path_depth
        self.path_hist = path_hist
        self.name = name
        self.verbose = verbose
        self.non_reference = non_reference

        self.directories = {
            "Input": self.path_img,
            "GT": self.path_gt,
            "Depth": self.path_depth,
            "Hist": self.path_hist,
        }

    def validate(self) -> Dict[str, any]:
        """Perform full validation and return summary statistics."""
        summary = {
            "dataset_name": self.name,
            "non_reference": self.non_reference,
            "dir_exists": {},
            "total_input_files": 0,
            "total_gt_files": 0,
            "total_depth_files": 0,
            "total_hist_files": 0,
            "valid_samples": 0,
            "invalid_samples": 0,
            "missing_files": {"GT": 0, "Depth": 0, "Hist": 0},
            "extra_files": {"GT": 0, "Depth": 0, "Hist": 0},
            "duplicates": 0,
            "corrupt_files": 0,
            "channel_mismatches": 0,
            "shape_mismatches": 0,
            "nan_inf_count": 0,
            "range_violations": 0,
            "errors": [],
            "critical_failure": False,
        }

        # 1. Check directory existence
        all_dirs_exist = True
        for mod, path in self.directories.items():
            if self.non_reference and mod == "GT":
                summary["dir_exists"][mod] = bool(path and os.path.isdir(path))
                continue
            exists = bool(path and os.path.isdir(path))
            summary["dir_exists"][mod] = exists
            if not exists:
                all_dirs_exist = False
                summary["errors"].append(f"Directory missing for {mod}: '{path}'")

        if not all_dirs_exist:
            summary["critical_failure"] = True
            return summary

        # 2. Collect image filenames
        file_lists = {mod: _list_image_files(path) for mod, path in self.directories.items()}
        file_sets = {mod: set(file_lists[mod]) for mod in self.directories}
        input_files = file_lists["Input"]
        summary["total_input_files"] = len(input_files)
        summary["total_gt_files"] = len(file_lists["GT"])
        summary["total_depth_files"] = len(file_lists["Depth"])
        summary["total_hist_files"] = len(file_lists["Hist"])

        if len(input_files) == 0:
            summary["errors"].append(f"No valid image files found in Input directory: {self.path_img}")
            summary["critical_failure"] = True
            return summary

        # Check duplicates / case collision in input folder
        lower_names = {}
        for f in input_files:
            fl = f.lower()
            if fl in lower_names:
                summary["duplicates"] += 1
                summary["errors"].append(f"Case collision / duplicate detected: '{f}' and '{lower_names[fl]}'")
            else:
                lower_names[fl] = f

        # Check missing & extra files across modalities
        input_set = file_sets["Input"]
        mods_to_check = ("Depth", "Hist") if self.non_reference else ("GT", "Depth", "Hist")
        for mod in mods_to_check:
            mod_set = file_sets[mod]
            missing = input_set - mod_set
            extra = mod_set - input_set
            summary["missing_files"][mod] = len(missing)
            summary["extra_files"][mod] = len(extra)

            if missing and self.verbose:
                for m in sorted(missing)[:10]:
                    summary["errors"].append(f"Missing {mod} for Input '{m}'")
                if len(missing) > 10:
                    summary["errors"].append(f"... and {len(missing) - 10} more missing {mod} files")
            elif missing:
                summary["errors"].append(f"{len(missing)} {mod} files missing for corresponding Inputs")

            if extra and self.verbose:
                for e in sorted(extra)[:5]:
                    summary["errors"].append(f"Extra {mod} file with no matching Input: '{e}'")

        # 3. Validate every paired sample in sorted order
        if self.non_reference:
            paired_names = sorted(input_set.intersection(file_sets["Depth"], file_sets["Hist"]))
        else:
            paired_names = sorted(input_set.intersection(file_sets["GT"], file_sets["Depth"], file_sets["Hist"]))

        mods_to_load = ("Input", "Depth", "Hist") if self.non_reference else ("Input", "GT", "Depth", "Hist")

        for name in paired_names:
            sample_valid = True

            # Inspect each modality for this sample
            loaded_images = {}
            for mod in mods_to_load:
                fpath = os.path.join(self.directories[mod], name)
                try:
                    # Verify file integrity
                    with Image.open(fpath) as img:
                        img.verify()
                    # Re-open for decoding & array checks
                    with Image.open(fpath) as img:
                        arr = np.array(img)
                        loaded_images[mod] = arr
                except Exception as e:
                    summary["corrupt_files"] += 1
                    summary["errors"].append(f"Corrupt or unreadable {mod} file '{fpath}': {e}")
                    sample_valid = False
                    break

            if not sample_valid:
                summary["invalid_samples"] += 1
                continue

            # Check channels and dimensions
            img_arr = loaded_images["Input"]
            h, w = img_arr.shape[:2]

            for mod in mods_to_load:
                if mod == "Input":
                    continue
                arr = loaded_images[mod]
                mh, mw = arr.shape[:2]
                if (mh, mw) != (h, w):
                    summary["shape_mismatches"] += 1
                    summary["errors"].append(
                        f"Dimension mismatch for '{name}': Input is ({h}, {w}), but {mod} is ({mh}, {mw})"
                    )
                    sample_valid = False

            # Check Channels
            channels_to_check = [m for m in ("Input", "GT", "Hist") if m in loaded_images]
            for mod in channels_to_check:
                arr = loaded_images[mod]
                channels = arr.shape[2] if arr.ndim == 3 else 1
                if channels not in (3, 4):  # 3-ch RGB or 4-ch RGBA
                    summary["channel_mismatches"] += 1
                    summary["errors"].append(f"Invalid channel count ({channels}) in {mod} for '{name}'")
                    sample_valid = False

            # Check numerical validity: NaN, Inf, and ranges
            for mod, arr in loaded_images.items():
                if np.isnan(arr).any() or np.isinf(arr).any():
                    summary["nan_inf_count"] += 1
                    summary["errors"].append(f"NaN or Inf detected in {mod} for '{name}'")
                    sample_valid = False

                if np.issubdtype(arr.dtype, np.floating):
                    if arr.min() < 0.0 or arr.max() > 1.05:
                        summary["range_violations"] += 1
                        summary["errors"].append(
                            f"Floating range violation in {mod} for '{name}': min={arr.min()}, max={arr.max()}"
                        )
                        sample_valid = False
                elif np.issubdtype(arr.dtype, np.integer):
                    if arr.min() < 0 or arr.max() > 255:
                        summary["range_violations"] += 1
                        summary["errors"].append(
                            f"Integer range violation in {mod} for '{name}': min={arr.min()}, max={arr.max()}"
                        )
                        sample_valid = False

            if sample_valid:
                summary["valid_samples"] += 1
            else:
                summary["invalid_samples"] += 1

        # Determine critical failure
        gt_fail = (not self.non_reference) and (summary["missing_files"]["GT"] > 0)
        if (
            summary["invalid_samples"] > 0
            or gt_fail
            or summary["missing_files"]["Depth"] > 0
            or summary["missing_files"]["Hist"] > 0
            or summary["corrupt_files"] > 0
            or summary["total_input_files"] == 0
        ):
            summary["critical_failure"] = True

        return summary


def print_summary_report(summary: Dict[str, any]) -> bool:
    """Print readable summary report and return True if valid, False otherwise."""
    print("==================================================")
    print(f"Dataset Validation Report: {summary['dataset_name']}")
    if summary.get("non_reference"):
        print("  [INFO] Evaluation-Only Non-Reference Dataset (No GT required)")
    print("==================================================")
    for mod, exists in summary["dir_exists"].items():
        status = "FOUND" if exists else ("NOT REQUIRED" if (mod == "GT" and summary.get("non_reference")) else "NOT FOUND")
        label = "Label / GT" if mod == "GT" else ("Histo / Hist" if mod == "Hist" else mod)
        print(f"  [{status}] {label} Directory")

    print(f"  Total Input Images:     {summary['total_input_files']}")
    if not summary.get("non_reference"):
        print(f"  Total Labels (GT):      {summary.get('total_gt_files', 0)}")
    print(f"  Total Depth Maps:       {summary.get('total_depth_files', 0)}")
    print(f"  Total Histograms:       {summary.get('total_hist_files', 0)}")
    print(f"  Fully Valid Samples:    {summary['valid_samples']}")
    print(f"  Invalid Samples:        {summary['invalid_samples']}")
    print(f"  Corrupted Files:        {summary['corrupt_files']}")
    print(f"  Duplicate Names:        {summary['duplicates']}")
    print(f"  Shape Violations:       {summary['shape_mismatches']}")
    print(f"  Channel Mismatches:     {summary['channel_mismatches']}")
    print(f"  NaN / Inf Detected:     {summary['nan_inf_count']}")
    print(f"  Range Violations:       {summary['range_violations']}")
    print("  Missing Counterparts:")
    for mod, count in summary["missing_files"].items():
        if summary.get("non_reference") and mod == "GT":
            continue
        label = "Label/GT" if mod == "GT" else ("Histo/Hist" if mod == "Hist" else mod)
        print(f"    - {label}: {count}")
    print("  Extra Files (unpaired):")
    for mod, count in summary["extra_files"].items():
        if summary.get("non_reference") and mod == "GT":
            continue
        label = "Label/GT" if mod == "GT" else ("Histo/Hist" if mod == "Hist" else mod)
        print(f"    - {label}: {count}")
    print("--------------------------------------------------")

    if summary["errors"]:
        print(f"Errors / Warnings ({len(summary['errors'])} total):")
        for err in summary["errors"][:15]:
            print(f"  - {err}")
        if len(summary["errors"]) > 15:
            print(f"  ... and {len(summary['errors']) - 15} more issues.")
        print("--------------------------------------------------")

    if summary["critical_failure"]:
        print("STATUS: FAILED (Critical dataset errors detected)")
        print("==================================================")
        return False
    else:
        print("STATUS: PASSED (All dataset validation checks passed)")
        print("==================================================")
        return True


def main():
    parser = argparse.ArgumentParser(description="Validate SeaDiff / DGFA-SeaDiff dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yml")
    parser.add_argument("--path_img", "--input_dir", dest="path_img", type=str, default=None,
                        help="Input underwater image directory (accepts --path_img or --input_dir)")
    parser.add_argument("--path_gt", "--path_label", "--gt_dir", "--label_dir", dest="path_gt", type=str, default=None,
                        help="Ground truth/label directory (accepts --path_gt, --gt_dir, or official --label_dir)")
    parser.add_argument("--path_depth", "--depth_dir", dest="path_depth", type=str, default=None,
                        help="Depth map directory (accepts --path_depth or --depth_dir)")
    parser.add_argument("--path_hist", "--path_histo", "--hist_dir", "--histo_dir", dest="path_hist", type=str, default=None,
                        help="Color histogram directory (accepts --path_hist, --hist_dir, or official --histo_dir)")
    parser.add_argument("--root_dir", type=str, default=None,
                        help="Dataset split root directory (e.g. datasets/UIEB/train) to auto-resolve subdirectories")
    parser.add_argument("--dataset_root", "--hierarchy", dest="dataset_root", type=str, default=None,
                        help="Root directory containing multiple datasets (e.g. datasets/) to validate all sub-datasets/splits")
    parser.add_argument("--non_reference", "--eval_only", dest="non_reference", action="store_true", default=False,
                        help="Non-reference evaluation mode (e.g. U45) - does not require paired ground-truth labels")
    parser.add_argument("--mode", type=str, choices=["train", "test", "all"], default="train",
                        help="Which dataset split to validate from config (train/test/all)")
    parser.add_argument("--verbose", action="store_true", help="Print detailed error diagnostics")
    args = parser.parse_args()

    splits_to_validate = []

    # Case 1: Hierarchy / multi-dataset root (e.g. datasets/)
    if args.dataset_root and os.path.isdir(args.dataset_root):
        entries = sorted(os.listdir(args.dataset_root))
        for entry in entries:
            entry_path = os.path.join(args.dataset_root, entry)
            if not os.path.isdir(entry_path):
                continue
            is_u45 = (entry.lower() == "u45") or args.non_reference
            # Check for train / val / test splits
            found_split = False
            for sname in ("train", "val", "test"):
                spath = os.path.join(entry_path, sname)
                if os.path.isdir(spath):
                    p_img, p_gt, p_depth, p_hist = resolve_dataset_subdirs(spath)
                    splits_to_validate.append((f"{entry} ({sname})", p_img, p_gt, p_depth, p_hist, is_u45))
                    found_split = True
            # Flat benchmark structure (e.g. U45 with input/depth/histo directly inside)
            if not found_split:
                p_img, p_gt, p_depth, p_hist = resolve_dataset_subdirs(entry_path)
                if os.path.isdir(p_img):
                    splits_to_validate.append((f"{entry} (flat)", p_img, p_gt, p_depth, p_hist, is_u45))

    # Case 2: Direct split root_dir
    elif args.root_dir and os.path.isdir(args.root_dir):
        p_img, p_gt, p_depth, p_hist = resolve_dataset_subdirs(args.root_dir)
        is_u45 = ("u45" in args.root_dir.lower()) or args.non_reference
        splits_to_validate.append((os.path.basename(os.path.abspath(args.root_dir)), p_img, p_gt, p_depth, p_hist, is_u45))

    # Case 3: Config file
    elif args.config:
        cfg = load_config(args.config)
        datasets_cfg = getattr(cfg, "DATASETS", None)

        if isinstance(datasets_cfg, dict):
            # Modern multi-dataset configuration
            if args.mode in ("train", "all") and "TRAIN" in datasets_cfg:
                for r in datasets_cfg["TRAIN"]:
                    p_img, p_gt, p_depth, p_hist = resolve_dataset_subdirs(r)
                    splits_to_validate.append((f"{os.path.basename(os.path.dirname(r))} (train)", p_img, p_gt, p_depth, p_hist, False))
            if args.mode in ("test", "all") and "VAL" in datasets_cfg:
                for r in datasets_cfg["VAL"]:
                    p_img, p_gt, p_depth, p_hist = resolve_dataset_subdirs(r)
                    splits_to_validate.append((f"{os.path.basename(os.path.dirname(r))} (val)", p_img, p_gt, p_depth, p_hist, False))
        else:
            # Legacy configuration paths
            if args.mode in ("train", "all"):
                splits_to_validate.append((
                    "Train Split",
                    args.path_img or getattr(cfg, "PATH_IMG", ""),
                    args.path_gt or getattr(cfg, "PATH_GT", ""),
                    args.path_depth or getattr(cfg, "PATH_GT_DEPTH", ""),
                    args.path_hist or getattr(cfg, "PATH_IMG_HIST", ""),
                    args.non_reference,
                ))
            if args.mode in ("test", "all"):
                splits_to_validate.append((
                    "Test Split",
                    args.path_img or getattr(cfg, "PATH_TEST_IMG", ""),
                    args.path_gt or getattr(cfg, "PATH_TEST_GT", ""),
                    args.path_depth or getattr(cfg, "PATH_TEST_GT_DEPTH", ""),
                    args.path_hist or getattr(cfg, "PATH_TEST_IMG_HIST", ""),
                    args.non_reference,
                ))
    else:
        # Case 4: Explicit paths
        splits_to_validate.append((
            "Custom Split",
            args.path_img or "",
            args.path_gt or "",
            args.path_depth or "",
            args.path_hist or "",
            args.non_reference,
        ))

    overall_success = True
    for item in splits_to_validate:
        name, p_img, p_gt, p_depth, p_hist, is_non_ref = item
        validator = DatasetValidator(
            path_img=p_img.strip(),
            path_gt=p_gt.strip(),
            path_depth=p_depth.strip(),
            path_hist=p_hist.strip(),
            name=name,
            verbose=args.verbose,
            non_reference=is_non_ref,
        )
        summary = validator.validate()
        success = print_summary_report(summary)
        if not success:
            overall_success = False

    sys.exit(0 if overall_success else 1)


if __name__ == "__main__":
    main()
