#!/bin/bash
# ==============================================================================
# DGFA-SeaDiff Image Generation Pipeline
#
# Generates enhanced underwater images from any directory of raw input images
# using the best trained DGFA-SeaDiff model.
#
# Usage:
#   ./run_image_generation.sh <input_images_dir> [output_dir] [cpu|cuda:0] [A6|A7]
#
# Examples:
#   # Enhance U45 images:
#   ./run_image_generation.sh staged/U45_eval/input results/enhanced_U45 cpu A6
#
#   # Enhance any custom folder on GPU:
#   ./run_image_generation.sh /path/to/my_underwater_images results/my_enhanced cuda:0 A6
# ==============================================================================

set -e

INPUT_DIR="${1:-staged/U45_eval/input}"
OUTPUT_DIR="${2:-results/enhanced_output}"
DEVICE="${3:-cpu}"
MODEL_CHOICE="${4:-A6}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "$INPUT_DIR" ]; then
    echo "Error: Input directory '$INPUT_DIR' does not exist."
    exit 1
fi

if [ "$MODEL_CHOICE" == "A7" ]; then
    CONFIG="configs/legacy_runs/DGFA_M_multidomain_135k.yml"
    CKPT="checkpoints/legacy_pre_audit/DGFA_M_multidomain_135k/best.pt"
    echo "Using Model: DGFA_M_multidomain_135k (legacy pre-audit best.pt)"
else
    CONFIG="configs/legacy_runs/DGFA_S_scenes_only_60k.yml"
    CKPT="checkpoints/legacy_pre_audit/DGFA_S_scenes_only_60k/best.pt"
    echo "Using Model: DGFA_S_scenes_only_60k (legacy pre-audit best.pt)"
fi

echo "Input Dir:   $INPUT_DIR"
echo "Output Dir:  $OUTPUT_DIR"
echo "Device:      $DEVICE"
echo "Config:      $CONFIG"
echo "Checkpoint:  $CKPT"
echo "===================================================================="

python3 evaluate.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    --input_dir "$INPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE"

echo ""
echo "===================================================================="
echo "IMAGE GENERATION COMPLETE!"
echo "Enhanced images saved to: $OUTPUT_DIR/enhanced/"
echo "===================================================================="
