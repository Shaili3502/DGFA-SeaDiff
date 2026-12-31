#!/bin/bash
# ==============================================================================
# DGFA-SeaDiff Evaluation Runner for Best Trained Model
#
# This script evaluates the best checkpoint on standard underwater test sets:
#   1. UIEB Test (100 paired images)
#   2. EUVP Scenes Test (100 paired images)
#   3. EUVP Dark Test (250 paired images)
#   4. EUVP ImageNet Test (165 paired images)
#   5. UIEB Challenging 60 (60 paired images)
#   6. U45 Benchmark (45 non-reference images: UCIQE & UIQM)
#
# Usage:
#   ./run_evaluation.sh [cpu|cuda:0] [A6|A7]
#
# Examples:
#   ./run_evaluation.sh cpu A6        # Evaluate A6-improved on CPU
#   ./run_evaluation.sh cuda:0 A6     # Evaluate A6-improved on GPU
#   ./run_evaluation.sh cuda:0 A7     # Evaluate A7-all-EUVP on GPU
# ==============================================================================

set -e

DEVICE="${1:-cpu}"
MODEL_CHOICE="${2:-A6}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ "$MODEL_CHOICE" == "A7" ]; then
    CONFIG="configs/legacy_runs/DGFA_M_multidomain_135k.yml"
    CKPT="checkpoints/legacy_pre_audit/DGFA_M_multidomain_135k/best.pt"
    OUT_PREFIX="results/eval_output/DGFA_M_multidomain_135k"
    echo "===================================================================="
    echo "Evaluating MODEL: DGFA_M_multidomain_135k (legacy pre-audit best.pt)"
    echo "===================================================================="
else
    CONFIG="configs/legacy_runs/DGFA_S_scenes_only_60k.yml"
    CKPT="checkpoints/legacy_pre_audit/DGFA_S_scenes_only_60k/best.pt"
    OUT_PREFIX="results/eval_output/DGFA_S_scenes_only_60k"
    echo "===================================================================="
    echo "Evaluating MODEL: DGFA_S_scenes_only_60k (legacy pre-audit best.pt)"
    echo "===================================================================="
fi

echo "Device:     $DEVICE"
echo "Config:     $CONFIG"
echo "Checkpoint: $CKPT"
echo "Output:     $OUT_PREFIX"
echo "===================================================================="

# 1. UIEB Test 100
echo ""
echo ">>> [1/5] Evaluating on UIEB Test (100 images)..."
python3 evaluate.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    --val_dir staged/UIEB_test100 \
    --output_dir "${OUT_PREFIX}/UIEB_test100" \
    --device "$DEVICE"

# 2. EUVP Scenes Test 100
echo ""
echo ">>> [2/5] Evaluating on EUVP Scenes Test (100 images)..."
python3 evaluate.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    --val_dir staged/EUVP_scenes_test \
    --output_dir "${OUT_PREFIX}/EUVP_scenes_test" \
    --device "$DEVICE"

# 3. EUVP Full Test 515 (if staged) or Dark/ImageNet
if [ -d "staged/EUVP_test515" ]; then
    echo ""
    echo ">>> [3/5] Evaluating on EUVP Test 515..."
    python3 evaluate.py \
        --config "$CONFIG" \
        --checkpoint "$CKPT" \
        --val_dir staged/EUVP_test515 \
        --output_dir "${OUT_PREFIX}/EUVP_test515" \
        --device "$DEVICE"
fi

# 4. UIEB Challenging 60
echo ""
echo ">>> [4/5] Evaluating on UIEB Challenging 60..."
python3 evaluate.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    --val_dir staged/UIEB_chall60 \
    --output_dir "${OUT_PREFIX}/UIEB_chall60" \
    --device "$DEVICE"

# 5. U45 Non-Reference Benchmark (45 images)
echo ""
echo ">>> [5/5] Evaluating on U45 Benchmark (45 non-reference images)..."
python3 evaluate.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    --val_dir staged/U45_eval \
    --metrics uciqe,uiqm \
    --output_dir "${OUT_PREFIX}/U45_eval" \
    --device "$DEVICE"

echo ""
echo "===================================================================="
echo "ALL EVALUATIONS AND IMAGE GENERATIONS COMPLETED SUCCESSFULLY!"
echo "Generated images and CSV/JSON metrics saved to: ${OUT_PREFIX}/"
echo "===================================================================="
