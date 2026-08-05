#!/bin/bash
# ============================================================
#
#
#
#   EVAL_MODE=qwen35 bash eval/blink/run_eval.sh
#
#   EVAL_MODE=qwen35 NUM_GPUS=8 bash eval/blink/run_eval.sh
#
#   EVAL_MODE=davei NUM_GPUS=8 \
#     PROJECTOR_CKPT_DIR=/path/to/ckpt/final_model \
#     bash eval/blink/run_eval.sh
#
#   EVAL_MODE=davei \
#   ENCODER_TYPE=dinov3 \
#   ENCODER_CKPT_PATH= \
#   PROJECTOR_CKPT_DIR=/path/to/dinov3_projector_ckpt \
#   bash eval/blink/run_eval.sh
#
#   SUBTASKS="Art_Style,Counting,Relative_Depth" \
#     EVAL_MODE=qwen35 NUM_GPUS=4 bash eval/blink/run_eval.sh
#
#   SPLIT=test EVAL_MODE=qwen35 NUM_GPUS=8 bash eval/blink/run_eval.sh
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

EVAL_MODE="${EVAL_MODE:-davei}"   # "davei" or "qwen35"
SPLIT="${SPLIT:-val}"              # "val" or "test"

SUBTASKS="${SUBTASKS:-}"

DATASET_ROOT="${DATASET_ROOT:-}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-}"

#   ENCODER_TYPE=vjepa
#   ENCODER_HUB_DIR=
#   ENCODER_CKPT_PATH=${ENCODER_HUB_DIR}/vjepa2_1_vitl_dist_vitG_384.pt
#
# Option B: DINOv3 ViT-L/16
#   ENCODER_TYPE=dinov3
#   ENCODER_CKPT_PATH=
#
#   ENCODER_TYPE=learnable
#   ENCODER_HUB_DIR=""
#   ENCODER_CKPT_PATH=/dev/null

ENCODER_TYPE="${ENCODER_TYPE:-internvideo_next}"
ENCODER_HUB_DIR="${ENCODER_HUB_DIR:-}"
ENCODER_CKPT_PATH="${ENCODER_CKPT_PATH:-}"
ENCODER_STAGE_IDX="${ENCODER_STAGE_IDX:-${VJEPA_STAGE_IDX:-24}}"

PROJECTOR_CKPT_DIR="${PROJECTOR_CKPT_DIR:-/path/to/davei_projector_ckpt}"

PROJECTOR_IN_DIM="${PROJECTOR_IN_DIM:-0}"
PROJECTOR_OUT_DIM="${PROJECTOR_OUT_DIM:-4096}"
PROJECTOR_HIDDEN="${PROJECTOR_HIDDEN:-4096}"

TIMESTAMP=$(date +%m%d_%H%M)
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/results/${EVAL_MODE}_${ENCODER_TYPE}_${SPLIT}_${TIMESTAMP}}"

NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

IMAGE_MIN_PIXELS="${IMAGE_MIN_PIXELS:-262144}"      # 256 * 32 * 32
IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-2048000}"     # 1280 * 32 * 32

DO_SAMPLE="${DO_SAMPLE:-0}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"

echo "======================================================================"
echo "BLINK evaluation (${EVAL_MODE}, split=${SPLIT})"
echo "  dataset_root:   ${DATASET_ROOT}"
echo "  subtasks:       ${SUBTASKS:-all (14 subtasks)}"
echo "  qwen_model:     ${QWEN_MODEL_PATH}"
if [ "${EVAL_MODE}" = "davei" ]; then
    echo "  encoder_type:   ${ENCODER_TYPE}"
    echo "  encoder_hub:    ${ENCODER_HUB_DIR:-(none)}"
    echo "  encoder_ckpt:   ${ENCODER_CKPT_PATH}"
    echo "  encoder_stage:  ${ENCODER_STAGE_IDX}"
    echo "  projector:      ${PROJECTOR_CKPT_DIR:-(random init)}"
    echo "  proj_dims:      in=${PROJECTOR_IN_DIM}(0=auto)  hidden=${PROJECTOR_HIDDEN}  out=${PROJECTOR_OUT_DIM}"
fi
echo "  output_dir:     ${OUTPUT_DIR}"
echo "  num_gpus:       ${NUM_GPUS}  batch_size: ${BATCH_SIZE}  max_new_tokens: ${MAX_NEW_TOKENS}"
echo "  gen:            do_sample=${DO_SAMPLE}  T=${TEMPERATURE}  top_p=${TOP_P}  top_k=${TOP_K}  rep=${REPETITION_PENALTY}"
echo "  image_pixels:   min=${IMAGE_MIN_PIXELS}  max=${IMAGE_MAX_PIXELS}"
echo "======================================================================"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

cd "${REPO_ROOT}"

exec env \
    EVAL_MODE="${EVAL_MODE}" \
    SPLIT="${SPLIT}" \
    DATASET_ROOT="${DATASET_ROOT}" \
    SUBTASKS="${SUBTASKS}" \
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
    DO_SAMPLE="${DO_SAMPLE}" \
    TEMPERATURE="${TEMPERATURE}" \
    TOP_P="${TOP_P}" \
    TOP_K="${TOP_K}" \
    REPETITION_PENALTY="${REPETITION_PENALTY}" \
    python eval/blink/eval_blink.py
