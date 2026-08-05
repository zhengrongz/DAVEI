#!/bin/bash
# ============================================================
#
#
#   fgvqa_cub, fgvqa_met, fgvqa_google_landmarks,
#   fgvqa_ilias, fgvqa_inquire, twin
#
#   EVAL_MODE=davei bash eval/fgvqa/run_eval.sh
#
#   EVAL_MODE=davei \
#   ENCODER_TYPE=dinov3 \
#   ENCODER_CKPT_PATH= \
#   PROJECTOR_CKPT_DIR=/path/to/dinov3_projector_ckpt \
#   bash eval/fgvqa/run_eval.sh
#
#   EVAL_MODE=qwen35 bash eval/fgvqa/run_eval.sh
#
#   EVAL_MODE=text_only bash eval/fgvqa/run_eval.sh
#
#   SIMPLIFY_QUESTION=false bash eval/fgvqa/run_eval.sh
# ============================================================

set -euo pipefail

EVAL_MODE="${EVAL_MODE:-davei}"   # "davei", "qwen35", or "text_only"

DATASET_PATH="${DATASET_PATH:-}"

QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-}"

#   ENCODER_TYPE=vjepa
#   ENCODER_HUB_DIR=
#   ENCODER_CKPT_PATH=${ENCODER_HUB_DIR}/vjepa2_1_vitl_dist_vitG_384.pt
#
# Option B: DINOv3 ViT-L/16
#   ENCODER_TYPE=dinov3
#   ENCODER_CKPT_PATH=

ENCODER_TYPE="${ENCODER_TYPE:-internvideo_next}"
ENCODER_HUB_DIR="${ENCODER_HUB_DIR:-}"
ENCODER_CKPT_PATH="${ENCODER_CKPT_PATH:-}"
ENCODER_STAGE_IDX="${ENCODER_STAGE_IDX:-${VJEPA_STAGE_IDX:-24}}"

PROJECTOR_CKPT_DIR="${PROJECTOR_CKPT_DIR:-/path/to/davei_projector_ckpt}"

TIMESTAMP=$(date +%m%d_%H%M)
OUTPUT_DIR="${OUTPUT_DIR:-eval/fgvqa/results/${EVAL_MODE}_${ENCODER_TYPE}_${TIMESTAMP}}"

NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

IMAGE_MIN_PIXELS="${IMAGE_MIN_PIXELS:-262144}"
IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-2048000}"
IMAGE_LOAD_WORKERS="${IMAGE_LOAD_WORKERS:-4}"

PROJECTOR_IN_DIM="${PROJECTOR_IN_DIM:-0}"
PROJECTOR_OUT_DIM="${PROJECTOR_OUT_DIM:-4096}"
PROJECTOR_HIDDEN="${PROJECTOR_HIDDEN:-4096}"

SIMPLIFY_QUESTION="${SIMPLIFY_QUESTION:-true}"

echo "======================================================================"
echo "FGVQA evaluation (${EVAL_MODE})"
echo "  dataset:        ${DATASET_PATH}"
echo "  qwen_model:     ${QWEN_MODEL_PATH}"
if [ "${EVAL_MODE}" = "davei" ]; then
    echo "  encoder_type:   ${ENCODER_TYPE}"
    echo "  encoder_hub:    ${ENCODER_HUB_DIR}"
    echo "  encoder_ckpt:   ${ENCODER_CKPT_PATH}"
    echo "  projector:      ${PROJECTOR_CKPT_DIR:-(random init)}"
elif [ "${EVAL_MODE}" = "text_only" ]; then
    echo "  [text_only] No images loaded; text-only MCQ for language prior baseline"
fi
if [ "${SIMPLIFY_QUESTION}" = "true" ]; then
    echo "  simplify_question: YES (SYSTEM_PROMPT)"
else
    echo "  simplify_question: NO  (SYSTEM_PROMPT_reason)"
fi
echo "  output_dir:     ${OUTPUT_DIR}"
echo "  num_gpus:       ${NUM_GPUS}  batch_size: ${BATCH_SIZE}  max_new_tokens: ${MAX_NEW_TOKENS}"
if [ "${EVAL_MODE}" != "text_only" ]; then
    echo "  image_pixels:   min=${IMAGE_MIN_PIXELS}  max=${IMAGE_MAX_PIXELS}"
fi
echo "======================================================================"

export PYTHONPATH=src:${PYTHONPATH:-}

exec env \
    EVAL_MODE="${EVAL_MODE}" \
    DATASET_PATH="${DATASET_PATH}" \
    QWEN_MODEL_PATH="${QWEN_MODEL_PATH}" \
    ENCODER_TYPE="${ENCODER_TYPE}" \
    ENCODER_HUB_DIR="${ENCODER_HUB_DIR}" \
    ENCODER_CKPT_PATH="${ENCODER_CKPT_PATH}" \
    ENCODER_STAGE_IDX="${ENCODER_STAGE_IDX}" \
    PROJECTOR_CKPT_DIR="${PROJECTOR_CKPT_DIR}" \
    PROJECTOR_IN_DIM="${PROJECTOR_IN_DIM}" \
    PROJECTOR_OUT_DIM="${PROJECTOR_OUT_DIM}" \
    PROJECTOR_HIDDEN="${PROJECTOR_HIDDEN}" \
    OUTPUT_DIR="${OUTPUT_DIR}" \
    NUM_GPUS="${NUM_GPUS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    IMAGE_MIN_PIXELS="${IMAGE_MIN_PIXELS}" \
    IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS}" \
    IMAGE_LOAD_WORKERS="${IMAGE_LOAD_WORKERS}" \
    SIMPLIFY_QUESTION="${SIMPLIFY_QUESTION}" \
    python eval/fgvqa/eval_fgvqa.py
