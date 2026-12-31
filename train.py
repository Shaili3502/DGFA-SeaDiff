"""
DGFA-SeaDiff Training Entry Point

Usage:
    # Train A6-improved model:
    python train.py --config configs/run_A6_improved.yml

    # Train A7 (Full EUVP) model:
    python train.py --config configs/run_A7_all_EUVP.yml

    # Train baseline SeaDiff (A0):
    python train.py --config configs/ablation/ablation_A0.yml

    # Resume training from checkpoint:
    python train.py --config configs/run_A6_improved.yml --resume checkpoints/best_A6_improved.pt
"""

import argparse
import os
import sys

# Ensure DGFA_seaDiff_final is in python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import load_config
from src.runlock import acquire_training_lock
from src.train import train, test


def parse_args():
    parser = argparse.ArgumentParser(
        description="DGFA-SeaDiff Canonical Training Entry Point",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/run_A6_improved.yml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint file (.pt) to resume training from",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override (e.g. 'cuda', 'cuda:0', 'cpu')",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Configuration file not found: {args.config}")

    config = load_config(args.config)
    if args.device:
        config._dict["DEVICE"] = args.device

    print("=" * 70)
    print(f"[DGFA-SeaDiff] Configuration: {args.config}")
    print(f"[DGFA-SeaDiff] Model Type:    {config.MODEL_TYPE}")
    print(f"[DGFA-SeaDiff] Image Size:    {config.IMAGE_SIZE}")
    print(f"[DGFA-SeaDiff] Batch Size:    {config.BATCH_SIZE}")
    print("=" * 70)

    mode = config.MODE
    if mode == 1:
        out_dir = getattr(config, "OUTPUT_DIR", "results/default")
        _lock_fh = acquire_training_lock(out_dir)
        if _lock_fh is None:
            print(f"[DGFA-SeaDiff] Another training process already holds training.lock for OUTPUT_DIR={out_dir}; refusing to start a duplicate run.")
            sys.exit(2)
        train(config, resume=args.resume)
    else:
        test(config)


if __name__ == "__main__":
    main()
