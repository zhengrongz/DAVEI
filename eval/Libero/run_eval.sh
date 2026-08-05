#!/usr/bin/env bash
# ============================================================
# run_eval_gen.sh — LIBERO(-plus) verifier eval (generative pairwise tournament)
# ============================================================
# For each eval sample (N seeds), runs a Best-of-N selection by pairwise
# comparison: raw + candidate_A(final) + candidate_B(final) -> A>/=/<B,
# keeping the better final and comparing against the next, until one winner.
# A=B ties are broken randomly.
#
# Evaluation modes (EVAL_MODE):
#   DaVEI (default):  EVAL_MODE=davei bash eval/libero/run_eval_gen.sh
#   Qwen3.5 baseline:   EVAL_MODE=qwen35 bash eval/libero/run_eval_gen.sh
#
# Key environment variables:
#   RUN_DIR            — multi-seed LIBERO-plus rollout dir (the eval dataset)
#   EVAL_MODE          — "davei" (default) or "qwen35"
#   CAMERA            — "image" (default) or "wrist_image"
#   MAX_NEW_TOKENS     — generation length (default 16)
#   TIE_SEED           — RNG seed for A=B tie-breaking (default 0)
#   SUITES             — comma-separated suites (default: all present)
#   QWEN_MODEL_PATH    — Qwen3.5 base model path
#   ENCODER_TYPE       — encoder type: "vjepa" (default) or "dinov3"
#   ENCODER_HUB_DIR    — encoder hub/config directory
#   ENCODER_CKPT_PATH  — encoder checkpoint path
#   ENCODER_STAGE_IDX  — encoder layer index to extract features from
#   PROJECTOR_CKPT_DIR — DaVEI projector checkpoint dir
#   NUM_GPUS           — GPUs for parallel evaluation
#   MAX_GROUPS         — limit number of eval samples/groups (0 = all)
#   SKIP_SCORING       — 1 to reuse cached results
#   OUTPUT_DIR         — output directory
# ============================================================

set -euo pipefail

export RUN_DIR="${RUN_DIR:-}"
export CAMERA="${CAMERA:-image}"

export QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-}"
export EVAL_MODE="${EVAL_MODE:-davei}"
export SUITES="${SUITES:-}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
export TIE_SEED="${TIE_SEED:-0}"

# Encoder config (new ENCODER_* vars; legacy VJEPA_* still accepted as fallback in Python)
export ENCODER_TYPE="${ENCODER_TYPE:-internvideo_next}"
export ENCODER_HUB_DIR="${ENCODER_HUB_DIR:-}"
export ENCODER_CKPT_PATH="${ENCODER_CKPT_PATH:-}"
export ENCODER_STAGE_IDX="${ENCODER_STAGE_IDX:-24}"

export PROJECTOR_CKPT_DIR="${PROJECTOR_CKPT_DIR:-/path/to/davei_projector_ckpt}"
export PROJECTOR_IN_DIM="${PROJECTOR_IN_DIM:-0}"
export PROJECTOR_OUT_DIM="${PROJECTOR_OUT_DIM:-4096}"
export PROJECTOR_HIDDEN="${PROJECTOR_HIDDEN:-4096}"

export NUM_GPUS="${NUM_GPUS:-8}"
export IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-2048000}"
export IMAGE_MIN_PIXELS="${IMAGE_MIN_PIXELS:-262144}"

export SKIP_SCORING="${SKIP_SCORING:-0}"
export MAX_GROUPS="${MAX_GROUPS:-0}"

_RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
_DEFAULT_OUTPUT_DIR="eval/libero/results_gen/run_${_RUN_TIMESTAMP}_${EVAL_MODE}_${ENCODER_TYPE}"
export OUTPUT_DIR="${OUTPUT_DIR:-${_DEFAULT_OUTPUT_DIR}}"

echo "============================================================"
echo "LIBERO Verifier Eval (generative tournament) — ${EVAL_MODE}"
echo "============================================================"
echo "  RUN_DIR            : ${RUN_DIR}"
echo "  CAMERA             : ${CAMERA}"
echo "  EVAL_MODE          : ${EVAL_MODE}"
echo "  MAX_NEW_TOKENS     : ${MAX_NEW_TOKENS}"
echo "  TIE_SEED           : ${TIE_SEED}"
echo "  SUITES             : ${SUITES:-(all)}"
echo "  QWEN_MODEL_PATH    : ${QWEN_MODEL_PATH}"
if [ "${EVAL_MODE}" = "davei" ]; then
    echo "  ENCODER_TYPE       : ${ENCODER_TYPE}"
    echo "  ENCODER_HUB_DIR    : ${ENCODER_HUB_DIR}"
    echo "  ENCODER_CKPT_PATH  : ${ENCODER_CKPT_PATH}"
    echo "  ENCODER_STAGE_IDX  : ${ENCODER_STAGE_IDX}"
    echo "  PROJECTOR_CKPT_DIR : ${PROJECTOR_CKPT_DIR:-(random init)}"
    echo "  PROJECTOR_IN_DIM   : ${PROJECTOR_IN_DIM} (0=auto)"
fi
echo "  NUM_GPUS           : ${NUM_GPUS}"
echo "  MAX_GROUPS         : ${MAX_GROUPS} (0=all)"
echo "  OUTPUT_DIR         : ${OUTPUT_DIR}"
echo "============================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="src:${PYTHONPATH:-}"

python eval/libero/eval_libero.py

echo ""
echo "Done! Results saved to: ${OUTPUT_DIR}"
