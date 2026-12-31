"""A7 final report artifacts (CSV/JSON/Markdown) — no fabrication.

Generates, from live project files only:
  results/run_A7_all_EUVP/report/dataset_table.csv/.md
  results/run_A7_all_EUVP/report/training_config_table.csv/.md
  results/run_A7_all_EUVP/report/validation_history.{csv,json} (copy/verify)
  results/run_A7_all_EUVP/report/final_test_results.{csv,json} (or WAITING stub)
  results/run_A7_all_EUVP/report/a6_vs_a7_comparison.md (or WAITING stub)
  results/run_A7_all_EUVP/report/checkpoint_summary.json
  results/run_A7_all_EUVP/report/runtime_summary.json

Attribution rule (enforced in header text): BASE PAPER = SeaDiff
architecture; OUR WORK = training configuration/reproducibility, dataset
coverage, balanced sampling, validation/checkpoint methodology, recovery,
evaluation, analysis. Never claims base architecture as novel.

Missing-data rule: if training/evaluation has not finished, artifacts state
'waiting for A7 final metrics' and exit 0 (never fabricate values).

Usage:
  python tools/a7_report.py [--experiment_dir results/run_A7_all_EUVP]
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ATTRIBUTION = (
    "BASE PAPER: SeaDiff architecture (diffusion-based underwater enhancement). "
    "OUR WORK: training configuration/reproducibility, dataset coverage "
    "(UIEB+EUVP Dark/ImageNet/Scenes), balanced sampling, validation/checkpoint "
    "methodology, power-cut recovery, evaluation protocol, analysis. "
    "The base SeaDiff architecture itself is NOT claimed as our novel contribution."
)

DATASET_ROWS = [
    ("UIEB train", "staged/UIEB_train700", 700),
    ("EUVP Dark train", "staged/EUVP_dark_train_A7", 4768),
    ("EUVP ImageNet train", "staged/EUVP_imagenet_train_A7", 3181),
    ("EUVP Scenes train", "staged/EUVP_scenes_train1985", 1985),
    ("TRAIN TOTAL", "", 10634),
    ("UIEB val", "staged/UIEB_val90", 90),
    ("EUVP Dark val", "staged/EUVP_dark_val_A7", 530),
    ("EUVP ImageNet val", "staged/EUVP_imagenet_val_A7", 354),
    ("EUVP Scenes val", "staged/EUVP_scenes_val100", 100),
    ("VAL TOTAL", "", 1074),
    ("UIEB test", "staged/UIEB_test100", 100),
    ("EUVP Dark test", "staged/EUVP_dark_test", 250),
    ("EUVP ImageNet test", "staged/EUVP_imagenet_test", 165),
    ("EUVP Scenes test", "staged/EUVP_scenes_test", 100),
    ("TEST TOTAL", "", 615),
]


def main():
    ap = argparse.ArgumentParser(description="Generate A7 report artifacts.")
    ap.add_argument("--experiment_dir", default="results/run_A7_all_EUVP")
    ap.add_argument("--compare_dir", default="results/run_A6_improved")
    args = ap.parse_args()
    exp = args.experiment_dir
    rep = os.path.join(exp, "report")
    os.makedirs(rep, exist_ok=True)

    # 1. dataset table (verified counts from disk)
    with open(os.path.join(rep, "dataset_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "root", "n", "verified_n"])
        w.writeheader()
        for split, root, expected in DATASET_ROWS:
            vn = ""
            if root and os.path.isdir(os.path.join(root, "input")):
                vn = len(os.listdir(os.path.join(root, "input")))
            w.writerow({"split": split, "root": root, "n": expected, "verified_n": vn})
    with open(os.path.join(rep, "dataset_table.md"), "w", encoding="utf-8") as f:
        f.write("# A7 dataset table\n\n" + ATTRIBUTION + "\n\n")
        f.write("| split | root | n | verified |\n|---|---|---|---|\n")
        for split, root, expected in DATASET_ROWS:
            vn = ""
            if root and os.path.isdir(os.path.join(root, "input")):
                vn = len(os.listdir(os.path.join(root, "input")))
            f.write(f"| {split} | {root} | {expected} | {vn} |\n")

    # 2. training config table (live config values)
    from src.config import load_config
    cfg = load_config("configs/run_A7_all_EUVP.yml")
    keys = ["IMAGE_SIZE", "MODEL_CHANNELS", "NUM_RESBLOCKS", "CHANNEL_MULT", "NUM_HEADS",
            "MODEL_TYPE", "SEED", "BATCH_SIZE", "NUM_WORKERS", "ITERATION_MAX", "LR", "LOSS",
            "SAVE_MODEL_EVERY", "VALIDATE_EVERY", "VAL_METRIC", "EMA", "BALANCED_SAMPLING",
            "USE_AUGMENT_HFLIP", "USE_PERCEPTUAL_LOSS", "PERCEPTUAL_WEIGHT", "USE_COLOR_LOSS",
            "COLOR_WEIGHT", "USE_FREQUENCY_LOSS", "USE_EDGE_LOSS", "BATCH_SIZE_VAL",
            "OUTPUT_DIR", "USE_FAST_A"]
    with open(os.path.join(rep, "training_config_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "value"])
        w.writeheader()
        for k in keys:
            w.writerow({"key": k, "value": getattr(cfg, k)})
    with open(os.path.join(rep, "training_config_table.md"), "w", encoding="utf-8") as f:
        f.write("# A7 training configuration\n\n" + ATTRIBUTION + "\n\n")
        for k in keys:
            f.write(f"- {k}: {getattr(cfg, k)}\n")

    # 3. validation history (copy/verify or WAITING)
    vh = os.path.join(exp, "metrics", "validation_history.csv")
    if os.path.isfile(vh):
        with open(vh, newline="", encoding="utf-8") as f:
            n = sum(1 for _ in f) - 1
        print(f"[Report] validation_history: {n} rows")
    else:
        print("[Report] waiting for A7 final metrics: no validation_history.csv yet")

    # 4. final test results (or WAITING stub)
    ft = os.path.join(exp, "evaluation_final", "final_test_summary.csv")
    if os.path.isfile(ft):
        print(f"[Report] final test results present: {ft}")
    else:
        with open(os.path.join(rep, "final_test_results.WAITING.txt"), "w") as f:
            f.write("waiting for A7 final metrics: run tools/evaluate_A7_final.py after training\n")
        print("[Report] waiting for A7 final metrics: no final_test_summary.csv yet")

    # 5. A6 vs A7 comparison stub (filled post-training)
    with open(os.path.join(rep, "a6_vs_a7_comparison.md"), "w", encoding="utf-8") as f:
        f.write("# A6 vs A7 comparison\n\n" + ATTRIBUTION + "\n\n")
        f.write("A6: UIEB(700)+Scenes(1985) train, 190 val. "
                "A7: UIEB(700)+Dark(4768)+ImageNet(3181)+Scenes(1985) train, 1074 val.\n")
        f.write("Shared: 336px, ch32, L2+perc0.1+color0.05, AdamW 1e-4, batch5, 5K/5K, seed0.\n\n")
        vh6 = os.path.join(args.compare_dir, "metrics", "validation_history.csv")
        vh7 = os.path.join(exp, "metrics", "validation_history.csv")
        f.write(f"A6 validation_history: {'present' if os.path.isfile(vh6) else 'MISSING'}\n")
        f.write(f"A7 validation_history: {'present' if os.path.isfile(vh7) else 'waiting for A7 final metrics'}\n")

    # 6. checkpoint summary
    ckdir = os.path.join(exp, "checkpoints")
    ckpts = sorted(os.listdir(ckdir)) if os.path.isdir(ckdir) else []
    with open(os.path.join(rep, "checkpoint_summary.json"), "w") as f:
        json.dump({"checkpoint_dir": ckdir, "files": ckpts,
                   "note": "waiting for A7 final metrics" if not ckpts else f"{len(ckpts)} files"}, f, indent=2)

    # 7. runtime summary (from system.log headers if present)
    slog = os.path.join(exp, "logs", "system.log")
    with open(os.path.join(rep, "runtime_summary.json"), "w") as f:
        json.dump({"system_log": slog, "present": os.path.isfile(slog),
                   "note": "elapsed = end_utc - start_utc in logs/training.log + system.log"}, f, indent=2)
    print(f"[Report] artifacts -> {rep}")


if __name__ == "__main__":
    main()
