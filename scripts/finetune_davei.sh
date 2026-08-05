#!/bin/bash
# DaVEI: Pluggable Encoder + Pair Projector + SFT
# By default only the PairProjector (~17-21M params) is trained.
# Qwen3.5-9B ViT and the second encoder are fully frozen.
#
# Encoder selection (--encoder_type):
#   "vjepa"   — V-JEPA 2.1 ViT-L (default)
#   <future>  — add new types by registering in model/qwen35_vjepa_fusion.py
#
# LoRA mode (--lora_enable True):
#   PairProjector + LLM LoRA adapters are trained jointly.
#   ViT and encoder remain frozen.
#   Optimizer uses two separate lr groups:
#     - projector params: --projector_lr
#     - LoRA adapter params: --learning_rate

# ------------------------------------------------------------------ #
# Paths — adjust as needed                                             #
# ------------------------------------------------------------------ #
MODEL_NAME="Qwen/Qwen3.5-9B"

# ── Encoder settings ──────────────────────────────────────────────────────── #
# Supported encoder_type values:
#   "vjepa" | "vjepa_separate" | "dinov3" | "videomae" | "internvideo_next"

# Add new types by registering a factory in src/model/qwen35_vjepa_fusion.py

# ---- Option A: V-JEPA 2.1 ViT-L (default) ----
# ENCODER_TYPE="vjepa"
# ENCODER_HUB_DIR="path/to/vjepa2.1-vitl-fpc-384"
# ENCODER_CKPT="${ENCODER_HUB_DIR}/vjepa2_1_vitl_dist_vitG_384.pt"
# ENCODER_STAGE_IDX=24   # final layer for ViT-L; ignored by non-staged encoders

# ---- Option B: DINOv3 ViT-L/16 ----
# ENCODER_TYPE="dinov3"
# ENCODER_HUB_DIR=""
# ENCODER_CKPT="path/to/dinov3-vitl16-pretrain-lvd1689m"
# ENCODER_STAGE_IDX=24   # ignored by DINOv3

# ---- Option C: InternVideoNext ViT-L/14 @224 ----
# 16 frames × 16×16 = 256 tokens/frame (tubelet_size=1); hidden_dim=1024.
# ENCODER_TYPE="internvideo_next"
# ENCODER_HUB_DIR=""    # not used for HuggingFace-loaded encoders
# ENCODER_CKPT="path/to/internvideo_next_large_p14_res224_f16"
# ENCODER_STAGE_IDX=24   # ignored by InternVideoNext

# ---- Current selection (edit as needed) ----
ENCODER_TYPE="vjepa"
ENCODER_HUB_DIR=""    # not used for HuggingFace-loaded encoders
ENCODER_CKPT=""
ENCODER_STAGE_IDX=24   # ignored by learnable/DINOv3/VideoMAE/InternVideoNext

# projector_in_dim: set to 0 to auto-detect from encoder.hidden_dim
# (V-JEPA / DINOv3 / VideoMAEv2 / InternVideoNext ViT-L all expose
# hidden_dim=1024, so 0 works for all of them)
PROJECTOR_IN_DIM=0

# Optional: path to a pre-trained projector checkpoint (projector.pt from a previous run).
# Leave empty ("") to use default weight initialisation.
PROJECTOR_CKPT=${PROJECTOR_CKPT:-""}

DATA_PATH="scripts/projection_datasets_info.json"
OUTPUT_DIR="output/davei_vjepa_projector_$(date +%m%d)_5e-4_vjepa"

# ------------------------------------------------------------------ #
# Eval settings (SubtleBench val set)                                  #
# ------------------------------------------------------------------ #
EVAL_PATH=""
# Eval every N steps (set to 0 to disable mid-training eval, only eval at epoch end)
EVAL_STEPS=500
# Max new tokens for generation during eval (MCQ answers are short: "(A)", "(B)", etc.)
EVAL_MAX_NEW_TOKENS=128
# Batch size for eval (can be larger than train since no gradient)
EVAL_BATCH_SIZE=1

# ------------------------------------------------------------------ #
# LoRA settings (set LORA_ENABLE=True to train projector + LLM LoRA) #
# ------------------------------------------------------------------ #
LORA_ENABLE=${LORA_ENABLE:-False}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}      # typically 2× lora_rank
LORA_DROPOUT=${LORA_DROPOUT:-0.05}

# ------------------------------------------------------------------ #
# Batch size config                                                    #
# ------------------------------------------------------------------ #
# Target effective batch = 128
# 8 GPUs × 4 per_device × 4 grad_accum = 128
GLOBAL_BATCH_SIZE=32
BATCH_PER_DEVICE=2
NUM_DEVICES=8
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

export PYTHONPATH=src:$PYTHONPATH

# ------------------------------------------------------------------ #
# Launch                                                               #
# ------------------------------------------------------------------ #
# ZeRO-2 is sufficient since only ~17-21M projector params are trainable
# (plus LoRA adapters if enabled). ZeRO-3 would shard the frozen 9B
# model unnecessarily.

deepspeed src/train/train_diff.py \
    --use_liger_kernel False \
    --deepspeed scripts/zero2.json \
    --model_id "${MODEL_NAME}" \
    --encoder_type "${ENCODER_TYPE}" \
    --encoder_hub_dir "${ENCODER_HUB_DIR}" \
    --encoder_checkpoint_path "${ENCODER_CKPT}" \
    --encoder_stage_idx ${ENCODER_STAGE_IDX} \
    --projector_in_dim ${PROJECTOR_IN_DIM} \
    --projector_out_dim 4096 \
    --projector_hidden_dim 4096 \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_llm True \
    --freeze_merger True \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 True \
    --per_device_train_batch_size ${BATCH_PER_DEVICE} \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
    --image_min_pixels $((262144)) \
    --image_max_pixels $((1310720)) \
    --learning_rate 1e-4 \
    --projector_lr 5e-4 \
    --weight_decay 0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --max_grad_norm 1.0 \
    --num_train_epochs 1 \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --report_to none \
    --save_strategy "steps" \
    --save_steps ${EVAL_STEPS} \
    --save_total_limit 1 \
    --eval_path "${EVAL_PATH}" \
    --eval_strategy "no" \
    --eval_steps ${EVAL_STEPS} \
    --per_device_eval_batch_size ${EVAL_BATCH_SIZE} \
    --generation_max_new_tokens ${EVAL_MAX_NEW_TOKENS} \
    --load_best_model_at_end False \
    --metric_for_best_model "eval_mcq_acc" \
    --greater_is_better True \
    --dataloader_num_workers 4 \
    --lora_enable ${LORA_ENABLE} \
    --lora_rank ${LORA_RANK} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    ${PROJECTOR_CKPT:+--projector_checkpoint "${PROJECTOR_CKPT}"}
