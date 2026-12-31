"""
Canonical Dataset Preparation Tool for SeaDiff & DGFA-SeaDiff.

Precomputes required physical prior modalities:
  1. 2D Chromatic Histograms (via RGBuvHistBlock)
  2. Dense Depth Maps (via Depth-Anything DPT-DINOv2)

Usage:
  # Prepare both histograms and depth maps for training split:
  python tools/prepare_dataset.py \
    --input_dir data/train/input \
    --gt_dir data/train/gt \
    --hist_dir data/train/hist \
    --depth_dir data/train/depth \
    --depth_weights checkpoints/depth_anything_dinov2_vitl14.pth \
    --device cuda:0

  # Compute only histograms (e.g. if depth maps are already provided):
  python tools/prepare_dataset.py \
    --input_dir data/train/input \
    --hist_dir data/train/hist \
    --skip_depth
"""

import argparse
import os
import sys
import time
from typing import List

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.RGBuvHistBlock import RGBuvHistBlock

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    names = []
    for f in os.listdir(folder):
        ext = os.path.splitext(f)[1].lower()
        if ext in VALID_IMAGE_EXTENSIONS and os.path.isfile(os.path.join(folder, f)):
            names.append(f)
    return sorted(names)


def generate_histograms(input_dir: str, output_dir: str, image_size: int = 336, device: str = "cpu"):
    """Precompute 2D chromatic histogram priors using RGBuvHistBlock."""
    os.makedirs(output_dir, exist_ok=True)
    images = list_images(input_dir)
    if not images:
        print(f"[Warning] No valid images found in {input_dir}")
        return 0

    print(f"\n[Histograms] Generating chromatic histograms for {len(images)} images -> {output_dir}")
    histblock = RGBuvHistBlock(
        insz=image_size,
        h=image_size,
        resizing="sampling",
        method="inverse-quadratic",
        sigma=0.02,
        device=torch.device(device),
    )
    trans = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    count = 0
    t0 = time.time()
    for fname in images:
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)
        try:
            im = Image.open(in_path).convert("RGB")
            tensor = trans(im).unsqueeze(0).to(device)
            with torch.no_grad():
                hist = histblock(tensor)
                # Scale to [0, 1] range for image saving
                max_val = hist.max()
                if max_val > 1e-8:
                    hist = hist / max_val
            save_image(hist, out_path)
            count += 1
            if count % 100 == 0 or count == len(images):
                print(f"  Processed {count}/{len(images)} histograms ({time.time() - t0:.1f}s)")
        except Exception as e:
            print(f"[Error] Failed processing histogram for {fname}: {e}")

    print(f"[Histograms] Complete: {count} generated.")
    return count


def generate_depth_maps(input_dir: str, output_dir: str, weights_path: str, image_size: int = 336, device: str = "cpu"):
    """Precompute depth maps using Depth-Anything DPT-DINOv2."""
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Depth-Anything pretrained weights not found at: {weights_path}\n"
            "Download weights to checkpoints/depth_anything_dinov2_vitl14.pth or use --skip_depth."
        )

    os.makedirs(output_dir, exist_ok=True)
    images = list_images(input_dir)
    if not images:
        print(f"[Warning] No valid images found in {input_dir}")
        return 0

    print(f"\n[Depth] Generating depth maps for {len(images)} images -> {output_dir}")
    from depth_anything.dpt import DPT_DINOv2

    model = DPT_DINOv2(encoder="vitl", localhub=True).to(device)
    sd = torch.load(weights_path, map_location=device)
    model.load_state_dict(sd)
    model.eval()

    trans = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    count = 0
    t0 = time.time()
    for fname in images:
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)
        try:
            im = Image.open(in_path).convert("RGB")
            tensor = trans(im).unsqueeze(0).to(device)
            with torch.no_grad():
                depth = model(tensor)
                d_min = depth.min()
                d_max = depth.max()
                depth = (depth - d_min) / (d_max - d_min + 1e-8)
            save_image(depth, out_path)
            count += 1
            if count % 100 == 0 or count == len(images):
                print(f"  Processed {count}/{len(images)} depth maps ({time.time() - t0:.1f}s)")
        except Exception as e:
            print(f"[Error] Failed processing depth for {fname}: {e}")

    print(f"[Depth] Complete: {count} generated.")
    return count


def parse_args():
    parser = argparse.ArgumentParser(description="DGFA-SeaDiff Dataset Preparation Tool")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory of input degraded images")
    parser.add_argument("--gt_dir", "--label_dir", dest="gt_dir", type=str, default=None,
                        help="Directory of ground-truth reference images (accepts --gt_dir or official --label_dir)")
    parser.add_argument("--hist_dir", "--histo_dir", dest="hist_dir", type=str, default=None,
                        help="Output directory for chromatic histograms (accepts --hist_dir or official --histo_dir)")
    parser.add_argument("--depth_dir", type=str, default=None, help="Output directory for depth maps")
    parser.add_argument("--depth_weights", type=str, default="checkpoints/depth_anything_dinov2_vitl14.pth", help="Path to Depth-Anything pretrained weights")
    parser.add_argument("--image_size", type=int, default=336, help="Spatial resolution for precomputed maps")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cuda', 'cuda:0', 'cpu')")
    parser.add_argument("--skip_hist", action="store_true", help="Skip histogram generation")
    parser.add_argument("--skip_depth", action="store_true", help="Skip depth map generation")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f"Input directory does not exist: {args.input_dir}")

    # Set default output subdirectories if not explicitly provided
    base_parent = os.path.dirname(os.path.abspath(args.input_dir))
    
    # Resolve histogram directory: prefer explicit, then official 'histo', fallback to 'hist'
    if args.hist_dir:
        hist_dir = args.hist_dir
    elif os.path.isdir(os.path.join(base_parent, "histo")):
        hist_dir = os.path.join(base_parent, "histo")
    elif os.path.isdir(os.path.join(base_parent, "hist")):
        hist_dir = os.path.join(base_parent, "hist")
    else:
        hist_dir = os.path.join(base_parent, "histo")

    depth_dir = args.depth_dir or os.path.join(base_parent, "depth")

    print("=" * 70)
    print("DGFA-SeaDiff Dataset Preparation Pipeline")
    print(f"  Input Directory: {args.input_dir}")
    print(f"  Device:          {device}")
    print("=" * 70)

    # 1. Chromatic Histograms
    if not args.skip_hist:
        generate_histograms(args.input_dir, hist_dir, image_size=args.image_size, device=device)
    else:
        print("[Histograms] Skipped by user flag (--skip_hist).")

    # 2. Dense Depth Maps
    if not args.skip_depth:
        generate_depth_maps(args.input_dir, depth_dir, weights_path=args.depth_weights, image_size=args.image_size, device=device)
    else:
        print("[Depth] Skipped by user flag (--skip_depth).")

    print("\n[Done] Dataset preparation complete.")


if __name__ == "__main__":
    main()
