#!/usr/bin/env bash
# ============================================================
# run_eval_gen.sh — EditReward-Bench generative evaluation
# ============================================================
# Evaluation modes (controlled by EVAL_MODE):
#
#   DaVEI (Qwen3.5 + encoder fusion, default):
#     EVAL_MODE=davei bash eval/editreward/run_eval_gen.sh
#
#   DaVEI with DINOv3:
#     EVAL_MODE=davei \
#     ENCODER_TYPE=dinov3 \
#     ENCODER_CKPT_PATH= \
#     PROJECTOR_CKPT_DIR=/path/to/dinov3_projector_ckpt \
#     bash eval/editreward/run_eval_gen.sh
#
#   Plain Qwen3.5 baseline:
#     EVAL_MODE=qwen35 bash eval/editreward/run_eval_gen.sh
#
# Key environment variables:
#   EDITREWARD_DATA_DIR  — path to EditReward-Bench directory
#   EVAL_MODE            — "davei" (default) or "qwen35"
#   ENCODER_TYPE         — "vjepa" (default) or "dinov3"
#   ENCODER_HUB_DIR      — encoder hub dir (V-JEPA only)
#   ENCODER_CKPT_PATH    — encoder checkpoint path
#   ENCODER_STAGE_IDX    — encoder stage index (V-JEPA only, default 24)
#   MAX_NEW_TOKENS       — max tokens to generate per sample (default: 512)
#   SPLITS               — comma-separated splits to eval (default: 2pair,3pair,4pair)
#   QWEN_MODEL_PATH      — Qwen3.5 base model path
#   PROJECTOR_CKPT_DIR   — DaVEI projector checkpoint dir (only for EVAL_MODE=davei)
#   NUM_GPUS             — number of GPUs for parallel generation
#   MAX_SAMPLES          — limit number of samples (0 = all, for debugging)
#   SKIP_SCORING         — set to 1 to skip generation and use cached results
#   OUTPUT_DIR           — output directory
# ============================================================

set -euo pipefail

# ── Paths ────────────────────────────────────────────────────────────────────
export EDITREWARD_DATA_DIR="${EDITREWARD_DATA_DIR:-}"

# Qwen3.5 model (DaVEI + Qwen3.5 baseline)
export QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-}"

# ── Evaluation mode ───────────────────────────────────────────────────────────
# EVAL_MODE: "davei" (Qwen3.5 + encoder fusion) or "qwen35" (plain Qwen3.5)
export EVAL_MODE="${EVAL_MODE:-davei}"

# Max tokens to generate per sample (short answer: A>B / A=B / A<B)
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

# Splits to evaluate (comma-separated)
export SPLITS="${SPLITS:-2pair,3pair,4pair}"

# ── DaVEI encoder config (only needed when EVAL_MODE=davei) ───────────────
#   ENCODER_TYPE=vjepa
#   ENCODER_HUB_DIR=
#   ENCODER_CKPT_PATH=${ENCODER_HUB_DIR}/vjepa2_1_vitl_dist_vitG_384.pt
#
# Option B: DINOv3 ViT-L/16
#   ENCODER_TYPE=dinov3
#   ENCODER_HUB_DIR=""
#   ENCODER_CKPT_PATH=
export ENCODER_TYPE="${ENCODER_TYPE:-internvideo_next}"
export ENCODER_HUB_DIR="${ENCODER_HUB_DIR:-}"
export ENCODER_CKPT_PATH="${ENCODER_CKPT_PATH:-}"
export ENCODER_STAGE_IDX="${ENCODER_STAGE_IDX:-${VJEPA_STAGE_IDX:-24}}"

export PROJECTOR_CKPT_DIR="${PROJECTOR_CKPT_DIR:-/path/to/davei_projector_ckpt}"

# DaVEI projector dimensions (0 = auto-detect from encoder.hidden_dim)
export PROJECTOR_IN_DIM="${PROJECTOR_IN_DIM:-0}"
export PROJECTOR_OUT_DIM="${PROJECTOR_OUT_DIM:-4096}"
export PROJECTOR_HIDDEN="${PROJECTOR_HIDDEN:-4096}"

# ── Parallelism ───────────────────────────────────────────────────────────────
export NUM_GPUS="${NUM_GPUS:-8}"
export IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-2048000}"
export IMAGE_MIN_PIXELS="${IMAGE_MIN_PIXELS:-262144}"

# ── Pipeline control ──────────────────────────────────────────────────────────
# Set to 1 to skip generation and use cached results (only compute metrics)
export SKIP_SCORING="${SKIP_SCORING:-0}"
# Limit number of samples (0 = all); useful for quick debugging
export MAX_SAMPLES="${MAX_SAMPLES:-0}"

# ── Output ────────────────────────────────────────────────────────────────────
_RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
_DEFAULT_OUTPUT_DIR="eval/editreward/results_gen/run_${_RUN_TIMESTAMP}_${EVAL_MODE}_${ENCODER_TYPE}"
export OUTPUT_DIR="${OUTPUT_DIR:-${_DEFAULT_OUTPUT_DIR}}"

# ── Print config ──────────────────────────────────────────────────────────────
echo "============================================================"
echo "EditReward-Bench Generative Evaluation — ${EVAL_MODE}"
echo "============================================================"
echo "  EDITREWARD_DATA_DIR : ${EDITREWARD_DATA_DIR}"
echo "  EVAL_MODE           : ${EVAL_MODE}"
echo "  MAX_NEW_TOKENS      : ${MAX_NEW_TOKENS}"
echo "  SPLITS              : ${SPLITS}"
echo "  QWEN_MODEL_PATH     : ${QWEN_MODEL_PATH}"
if [ "${EVAL_MODE}" = "davei" ]; then
    echo "  ENCODER_TYPE        : ${ENCODER_TYPE}"
    echo "  ENCODER_HUB_DIR     : ${ENCODER_HUB_DIR}"
    echo "  ENCODER_CKPT_PATH   : ${ENCODER_CKPT_PATH}"
    echo "  PROJECTOR_CKPT_DIR  : ${PROJECTOR_CKPT_DIR:-(random init)}"
fi
echo "  NUM_GPUS            : ${NUM_GPUS}"
echo "  SKIP_SCORING        : ${SKIP_SCORING}"
echo "  MAX_SAMPLES         : ${MAX_SAMPLES} (0=all)"
echo "  OUTPUT_DIR          : ${OUTPUT_DIR}"
echo "============================================================"

# ── Run ───────────────────────────────────────────────────────────────────────
# Must be run from repo root so that src/ is on the Python path
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH=src:${PYTHONPATH:-}
python eval/editreward/eval_editreward.py

echo ""
echo "============================================================"
echo "Done! Results saved to: ${OUTPUT_DIR}"
echo "  rank_results/                    — per-GPU raw generation results"
echo "  all_results_${EVAL_MODE}.json   — merged results with predictions"
echo "  metrics_${EVAL_MODE}.json       — accuracy metrics per split"
echo "============================================================"
