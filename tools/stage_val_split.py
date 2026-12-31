"""Stage clean validation splits for the next experiment (data prep, NOT training).

Problem: run_A6_final validates on staged/UIEB_test100, which IS the UIEB
test set (model selection leakage), and never validates on EUVP at all.

Fix: carve deterministic held-out subsets from the existing train pools:
  staged/UIEB_train790      -> staged/UIEB_train700 (700) + staged/UIEB_val90 (90)
  staged/EUVP_scenes_train  -> staged/EUVP_scenes_train1985 (1985)
                               + staged/EUVP_scenes_val100 (100)

Selection rule (deterministic, seed 0): random.Random(0).sample(sorted(names), k).
Copies (not symlinks) the input/label/depth/histo quartet per image.
Writes manifest JSON with the exact name lists.

New VAL for training: [staged/UIEB_val90, staged/EUVP_scenes_val100] (190).
New TRAIN:            [staged/UIEB_train700, staged/EUVP_scenes_train1985] (2685).
Neither overlaps the held-out test sets (UIEB_test100, EUVP_test515).

Usage:
    python tools/stage_val_split.py            # dry run, prints plan
    python tools/stage_val_split.py --execute  # performs the copies
"""

import argparse
import json
import os
import random
import shutil
import sys

MODALITIES = ("input", "label", "depth", "histo")
PLAN = [
    ("staged/UIEB_train790", "staged/UIEB_train700", "staged/UIEB_val90", 90),
    ("staged/EUVP_scenes_train", "staged/EUVP_scenes_train1985",
     "staged/EUVP_scenes_val100", 100),
]
SEED = 0


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def select_val(names, k):
    rng = random.Random(SEED)
    return sorted(rng.sample(sorted(names), k))


def copy_quartet(src_root, dst_root, fname):
    for mod in MODALITIES:
        src = os.path.join(src_root, mod, fname)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing {src}")
        dst_dir = os.path.join(dst_root, mod)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, fname))


def main():
    ap = argparse.ArgumentParser(description="Stage clean val splits.")
    ap.add_argument("--execute", action="store_true",
                    help="Perform copies (default: dry run).")
    args = ap.parse_args()
    root = project_root()
    manifest = {"seed": SEED, "rule": "random.Random(0).sample(sorted(names), k)",
                "splits": {}}
    for src_rel, train_rel, val_rel, k in PLAN:
        src = os.path.join(root, src_rel)
        names = sorted(os.listdir(os.path.join(src, "input")))
        val_names = select_val(names, k)
        train_names = sorted(set(names) - set(val_names))
        manifest["splits"][src_rel] = {
            "train_root": train_rel, "val_root": val_rel,
            "n_src": len(names), "n_train": len(train_names), "n_val": len(val_names),
            "val_files": val_names,
        }
        print(f"{src_rel}: {len(names)} -> train {len(train_names)} + val {len(val_names)}")
        if args.execute:
            for dst_rel, subset in ((train_rel, train_names), (val_rel, val_names)):
                dst = os.path.join(root, dst_rel)
                for mod in MODALITIES:
                    os.makedirs(os.path.join(dst, mod), exist_ok=True)
                for i, fname in enumerate(subset):
                    copy_quartet(src, dst, fname)
                print(f"  staged {dst_rel} ({len(subset)} quartets)")
    if args.execute:
        out = os.path.join(root, "staged", "val_split_manifest.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"manifest -> {out}")
        # Verify no test overlap.
        for test_rel in ("staged/UIEB_test100", "staged/EUVP_test515"):
            test_names = set(os.listdir(os.path.join(root, test_rel, "input")))
            for src_rel, train_rel, val_rel, _ in PLAN:
                for cand_rel in (train_rel, val_rel):
                    cand = set(os.listdir(os.path.join(root, cand_rel, "input")))
                    # E515 uses prefixed copies; compare stripped names too.
                    stripped = {n.split("_", 1)[-1] if n.startswith(("dark_", "imgnet_", "scenes_")) else n
                                for n in test_names}
                    overlap = (cand & test_names) | (cand & stripped)
                    assert not overlap, f"LEAKAGE: {cand_rel} vs {test_rel}: {overlap}"
        print("leakage check vs test sets: PASS (no overlap)")


if __name__ == "__main__":
    main()
