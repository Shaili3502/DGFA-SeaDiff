"""Synthetic CPU smoke test for multi-dataset ConcatDataset training.

Validates:
  1. Creation of mock UIEB, EUVP, and SUIM-E directories on disk with official naming.
  2. DatasetValidator scanning the multi-dataset hierarchy.
  3. Trainer initialization with ConcatDataset([UIEB, EUVP, SUIM-E]).
  4. Single forward + backward training step execution on CPU without errors or NaNs.
"""

import os
import shutil
import sys
import tempfile
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data import build_dataset
from src.trainer import Trainer
from src.config import Config
from tools.validate_dataset import DatasetValidator


def create_mock_dataset(root_dir, dataset_name, num_samples=2):
    for split in ["train", "val"]:
        split_dir = os.path.join(root_dir, dataset_name, split)
        p_in = os.path.join(split_dir, "input")
        p_lbl = os.path.join(split_dir, "label")
        p_dep = os.path.join(split_dir, "depth")
        p_hst = os.path.join(split_dir, "histo")
        for d in [p_in, p_lbl, p_dep, p_hst]:
            os.makedirs(d, exist_ok=True)

        for i in range(num_samples):
            fname = f"{dataset_name.lower()}_{split}_{i+1:02d}.png"
            rgb = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
            gray = (np.random.rand(64, 64) * 255).astype(np.uint8)
            Image.fromarray(rgb).save(os.path.join(p_in, fname))
            Image.fromarray(rgb).save(os.path.join(p_lbl, fname))
            Image.fromarray(gray).save(os.path.join(p_dep, fname))
            Image.fromarray(rgb).save(os.path.join(p_hst, fname))


def main():
    print("=" * 70)
    print("DGFA-SeaDiff Multi-Dataset Synthetic CPU Smoke Test")
    print("=" * 70)

    tmpdir = tempfile.mkdtemp()
    try:
        # 1. Create mock datasets: UIEB, EUVP, SUIM-E
        datasets_root = os.path.join(tmpdir, "datasets")
        for dname in ["UIEB", "EUVP", "SUIM-E"]:
            create_mock_dataset(datasets_root, dname, num_samples=2)
            print(f"  [Created] Mock {dname} (train: 2 samples, val: 2 samples)")

        # 2. Test Hierarchy Validation
        print("\n--- Testing Hierarchy Validation ---")
        train_splits = [
            os.path.join(datasets_root, "UIEB", "train"),
            os.path.join(datasets_root, "EUVP", "train"),
            os.path.join(datasets_root, "SUIM-E", "train"),
        ]
        val_splits = [
            os.path.join(datasets_root, "UIEB", "val"),
            os.path.join(datasets_root, "EUVP", "val"),
            os.path.join(datasets_root, "SUIM-E", "val"),
        ]

        for s_root in train_splits:
            p_img = os.path.join(s_root, "input")
            p_gt = os.path.join(s_root, "label")
            p_depth = os.path.join(s_root, "depth")
            p_hist = os.path.join(s_root, "histo")
            val = DatasetValidator(p_img, p_gt, p_depth, p_hist, name=os.path.basename(os.path.dirname(s_root)))
            sum_res = val.validate()
            assert not sum_res["critical_failure"], f"Validation failed for {s_root}"
            print(f"  [Validated] {os.path.basename(os.path.dirname(s_root))} Train: {sum_res['valid_samples']} valid samples.")

        # 3. Create minimal test config
        cfg_dict = {
            "IMAGE_SIZE": [64, 64],
            "CHANNEL_X": 3,
            "CHANNEL_Y": 3,
            "TIMESTEPS": 10,
            "SCHEDULE": "linear",
            "MODEL_CHANNELS": 16,
            "NUM_RESBLOCKS": 1,
            "CHANNEL_MULT": [1, 2],
            "NUM_HEADS": 1,
            "DPT_PRETRAINED_WEIGHT": " ",
            "MODE": 1,
            "PRE_ORI": "True",
            "MODEL_TYPE": "dgfa",
            "SEED": 42,
            "DEVICE": "cpu",
            "USE_DEGRADATION_ENCODER": "True",
            "USE_DEGRADATION_FILM": "True",
            "USE_CROSS_ATTENTION": "True",
            "USE_FREQUENCY_BLOCK": "True",
            "USE_DEPTH_DEGRADATION_ATTENTION": "True",
            "USE_GATED_SKIP": "True",
            "ATTENTION_HEADS": 2,
            "ATTENTION_LEVELS": [1],
            "PREDICT_RESIDUAL": "False",
            "USE_FAST_A": "True",
            "DATASETS": {
                "TRAIN": train_splits,
                "VAL": val_splits,
            },
            "BATCH_SIZE": 2,
            "BATCH_SIZE_VAL": 1,
            "NUM_WORKERS": 0,
            "PIN_MEMORY": "False",
            "PERSISTENT_WORKERS": "False",
            "PREFETCH_FACTOR": 2,
            "GRAD_CLIP_NORM": 1.0,
            "USE_AMP": "False",
            "AMP_DTYPE": "bf16",
            "COMPILE_MODEL": "False",
            "ITERATION_MAX": 2,
            "LR": 0.0001,
            "LOSS": "L2",
            "EMA_EVERY": 100,
            "START_EMA": 2000,
            "SAVE_MODEL_EVERY": 50000,
            "EMA": "False",
            "CONTINUE_TRAINING": "False",
            "CONTINUE_TRAINING_STEPS": None,
            "PRETRAINED_PATH_BETA_PREDICTOR": " ",
            "PRETRAINED_PATH_DEPTH_ESTIMATOR": " ",
            "PRETRAINED_PATH_DENOISER": " ",
            "WEIGHT_SAVE_PATH": os.path.join(tmpdir, "weights"),
            "TRAIN_PATH": os.path.join(tmpdir, "train_out"),
            "TEST_PATH": os.path.join(tmpdir, "test_out"),
            "VIS_PATH": os.path.join(tmpdir, "vis_out"),
            "BETA_LOSS": 50,
            "HIGH_LOW_FREQ": "False",
            "OUTPUT_DIR": tmpdir,
            "USE_PERCEPTUAL_LOSS": "False",
            "PERCEPTUAL_WEIGHT": 0.0,
            "USE_FREQUENCY_LOSS": "False",
            "FREQUENCY_WEIGHT": 0.05,
            "USE_COLOR_LOSS": "False",
            "COLOR_WEIGHT": 0.05,
            "USE_EDGE_LOSS": "False",
            "EDGE_WEIGHT": 0.05,
            "NATIVE_RESOLUTION": "False",
            "DPM_SOLVER": "False",
            "DPM_STEP": 20,
            "SAMPLE_STEPS": 5,
        }

        class MockConfig(Config):
            def __init__(self, d):
                self._dict = d
                self._yaml = ""

        mock_cfg = MockConfig(cfg_dict)

        # 4. Verify Dataset Construction
        train_ds = build_dataset(mock_cfg, split="train")
        print(f"\n  [Dataset] Multi-dataset ConcatDataset built successfully: {len(train_ds)} total samples across 3 datasets.")
        assert len(train_ds) == 6  # 2 samples * 3 datasets

        # 5. Initialize Trainer and execute 1 step
        print("\n--- Initializing Trainer on CPU ---")
        trainer = Trainer(mock_cfg)
        assert len(trainer.dataloader_train.dataset) == 6
        assert len(trainer.dataloader_eval.dataset) == 6
        print("  [Trainer] DataLoader initialized successfully.")

        # Execute 1 training iteration manually
        trainer.network.train()
        batch = next(iter(trainer.dataloader_train))
        img, gt, label_depth, hist, names, _ = batch
        t = torch.randint(0, 10, (img.shape[0],)).long()
        J, noise_ref, denoised_J, T_direct, T_scatter = trainer.network(
            gt, img, hist, label_depth, t, trainer.diffusion, use_fast_A=True
        )
        loss, parts = trainer.criterion(denoised_J.float(), gt.float())
        loss.backward()
        trainer.optimizer.step()

        print(f"  [Train Step] Forward + Backward pass succeeded: Loss = {loss.item():.4f}")
        assert torch.isfinite(loss), "Loss must be finite"
        print("\n==================================================")
        print("CPU SMOKE TEST RESULT: PASSED (100% GREEN)")
        print("==================================================")

    finally:
        shutil.rmtree(tmpdir)


if __name__ == "__main__":
    main()
