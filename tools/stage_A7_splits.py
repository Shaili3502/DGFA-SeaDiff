"""Stage A7 Dark/ImageNet train/val splits (data prep, NOT training).

Context: staged/EUVP_dark_train ships 5298 input/label/depth but only 3824
histo files; UIEData raises FileNotFoundError on missing histo, so the 1474
missing histograms were first generated with the project's own tool
(tools/prepare_dataset.py --skip_depth, image_size 336, same RGBuv params)
from the corresponding inputs. ImageNet ships complete (3535 x 4).

This script builds complete, paired A7 pools and carves ~10% validation:

  dark:     5298 pool -> staged/EUVP_dark_train_A7 (4768) + staged/EUVP_dark_val_A7 (530)
  imagenet: 3535 pool -> staged/EUVP_imagenet_train_A7 (3181) + staged/EUVP_imagenet_val_A7 (354)

Split rule (identical to tools/stage_val_split.py for consistency):
  deterministic, random.Random(0).sample(sorted(pool_sample_ids), k),
  k = round(0.1 * N) computed programmatically. Split is BY SAMPLE: the
  input/label/depth/histo quartet of a sample always moves together.

Histo sourcing per dark sample: original staged/EUVP_dark_train/histo when
present, else the generated set (--gen-histo-dir). Original source dirs are
only READ, never written.

Writes staged/val_split_A7_manifest.json (method, seed, exact counts and
val file lists) and runs built-in integrity checks:
  - 4-modality count equality inside every new dir
  - train IDs ∩ val IDs == empty (per domain)
  - no overlap with staged/EUVP_dark_test / staged/EUVP_imagenet_test

Usage:
    python tools/stage_A7_splits.py [--execute] [--gen-histo-dir DIR]
    (default: dry run printing the plan only)
"""

import argparse
import json
import os
import random
import shutil

MODALITIES = ("input", "label", "depth", "histo")
SEED = 0
VAL_FRACTION = 0.1

PLAN = [
    {
        "src": "staged/EUVP_dark_train",
        "train_dst": "staged/EUVP_dark_train_A7",
        "val_dst": "staged/EUVP_dark_val_A7",
        "test": "staged/EUVP_dark_test",
        "needs_gen_histo": True,
    },
    {
        "src": "staged/EUVP_imagenet_train",
        "train_dst": "staged/EUVP_imagenet_train_A7",
        "val_dst": "staged/EUVP_imagenet_val_A7",
        "test": "staged/EUVP_imagenet_test",
        "needs_gen_histo": False,
    },
]


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sample_ids(names):
    """Sample identifier = exact filename (all four modalities share names)."""
    return sorted(names)


def main():
    ap = argparse.ArgumentParser(description="Stage A7 Dark/ImageNet splits.")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--gen-histo-dir", default="/tmp/dark_histo_new",
                    help="Generated histos for dark samples missing one.")
    args = ap.parse_args()
    root = project_root()
    manifest = {
        "seed": SEED,
        "val_fraction": VAL_FRACTION,
        "rule": "random.Random(0).sample(sorted(pool_ids), round(0.1*N)); split by sample quartet",
        "histo_generation": ("tools/prepare_dataset.py --skip_depth --image_size 336 "
                             "(project tool, same RGBuv params) for 1474 dark samples missing histo"),
        "splits": {},
    }
    for spec in PLAN:
        src = os.path.join(root, spec["src"])
        pool = sample_ids(os.listdir(os.path.join(src, "input")))
        # Completeness gate: input==label==depth required; histo may come
        # from the generated set for dark.
        lab = set(os.listdir(os.path.join(src, "label")))
        dep = set(os.listdir(os.path.join(src, "depth")))
        his = set(os.listdir(os.path.join(src, "histo")))
        gen = set()
        if spec["needs_gen_histo"]:
            if not os.path.isdir(args.gen_histo_dir):
                raise SystemExit(f"generated histo dir missing: {args.gen_histo_dir}")
            gen = set(os.listdir(args.gen_histo_dir))
        incomplete = [f for f in pool
                      if f not in lab or f not in dep or (f not in his and f not in gen)]
        if incomplete:
            raise SystemExit(f"{spec['src']}: {len(incomplete)} incomplete samples, e.g. {incomplete[:3]}")
        k = int(round(VAL_FRACTION * len(pool)))
        rng = random.Random(SEED)
        val_ids = sorted(rng.sample(pool, k))
        train_ids = sorted(set(pool) - set(val_ids))
        manifest["splits"][spec["src"]] = {
            "train_root": spec["train_dst"], "val_root": spec["val_dst"],
            "n_pool": len(pool), "n_train": len(train_ids), "n_val": len(val_ids),
            "val_files": val_ids,
        }
        print(f"{spec['src']}: pool {len(pool)} -> train {len(train_ids)} + val {len(val_ids)}")
        if not args.execute:
            continue
        histo_src = {f: (os.path.join(src, "histo") if f in his else args.gen_histo_dir)
                     for f in pool}
        for dst_rel, subset in ((spec["train_dst"], train_ids), (spec["val_dst"], val_ids)):
            dst = os.path.join(root, dst_rel)
            for mod in MODALITIES:
                os.makedirs(os.path.join(dst, mod), exist_ok=True)
            for f in subset:
                for mod in MODALITIES:
                    sdir = histo_src[f] if mod == "histo" else os.path.join(src, mod)
                    shutil.copy2(os.path.join(sdir, f), os.path.join(dst, mod, f))
            print(f"  staged {dst_rel} ({len(subset)} quartets)")
    if not args.execute:
        return
    out = os.path.join(root, "staged", "val_split_A7_manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"manifest -> {out}")
    # ---- integrity checks ----
    for spec in PLAN:
        for dst_rel in (spec["train_dst"], spec["val_dst"]):
            counts = {}
            for mod in MODALITIES:
                d = os.path.join(root, dst_rel, mod)
                counts[mod] = len(os.listdir(d))
            assert len(set(counts.values())) == 1, f"{dst_rel} modality mismatch: {counts}"
            print(f"  CHECK {dst_rel} paired counts {counts['input']} OK")
        tr = set(os.listdir(os.path.join(root, spec["train_dst"], "input")))
        va = set(os.listdir(os.path.join(root, spec["val_dst"], "input")))
        assert not (tr & va), f"{spec['train_dst']} overlaps val"
        print(f"  CHECK {spec['train_dst']} train∩val empty OK")
        te = set(os.listdir(os.path.join(root, spec["test"], "input")))
        assert not (tr & te) and not (va & te), f"overlap with {spec['test']}"
        print(f"  CHECK no train/val overlap with {spec['test']} OK")
    print("ALL A7 SPLIT CHECKS PASSED")


if __name__ == "__main__":
    main()
