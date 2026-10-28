"""
eval_fgvqa_davei.py
====================
Multi-GPU evaluation of FGVQA benchmark using:
  - Qwen35FusionModel (DaVEI, encoder-agnostic)  — when EVAL_MODE="davei"
  - Plain Qwen3.5 (standard SFT)                   — when EVAL_MODE="qwen35"
  - Plain Qwen3.5, text-only input                 — when EVAL_MODE="text_only"

Dataset
-------
FGVQA: 12,000 fine-grained VQA samples from 6 sub-benchmarks.
Data format (parquet):
  dataset_source : str  — sub-benchmark name (fgvqa_cub, fgvqa_met, etc.)
  pair_id        : str  — pair identifier
  sample_id      : str  — unique sample id
  question_type  : str  — "pairwise" or "multiple_choice"
  question       : str  — question text (already contains answer format instructions)
  answer         : str  — correct answer ("yes"/"no" for pairwise, "0"-"3" for mc)
  images         : list — list of image dicts with "bytes" and "path" keys
  extra          : str  — JSON string with additional metadata

V-JEPA handling strategy
------------------------
* All samples with >= 2 images use the full V-JEPA path (is_pair=True):
    - pairwise (2 images): V-JEPA encodes the image pair directly.
    - multiple_choice (4 images: 1 reference + 3 candidates): V-JEPA processes
      all 4 images. PairCollator inserts a V-JEPA placeholder token block after
      each Qwen vision block and packs tensors as (B, N, 3, 384, 384).

Parallelism strategy
--------------------
* torch.multiprocessing — one process per GPU (data-parallel).
* Dataset is loaded once in main() and passed to each worker via spawn args.
* Each process loads the full model on its own GPU, then runs inference
  on its shard of the dataset.
* No vLLM required; uses standard HuggingFace generate().

Usage
-----
  # DaVEI evaluation (8 GPUs)
  EVAL_MODE=davei NUM_GPUS=8 python eval/fgvqa/eval_fgvqa_davei.py

  # Qwen3.5 baseline (8 GPUs)
  EVAL_MODE=qwen35 NUM_GPUS=8 python eval/fgvqa/eval_fgvqa_davei.py

  # Text-only baseline (no images, pure LLM)
  EVAL_MODE=text_only NUM_GPUS=8 python eval/fgvqa/eval_fgvqa_davei.py

  # Custom paths
  EVAL_MODE=davei NUM_GPUS=8 \\
  QWEN_MODEL_PATH=/path/to/model \\
  PROJECTOR_CKPT_DIR=/path/to/checkpoint \\
  OUTPUT_DIR=eval/fgvqa/results_davei \\
    python eval/fgvqa/eval_fgvqa_davei.py

Notes
-----
* FGVQA uses image pairs (pairwise) or 4-image sets (multiple_choice).
  DaVEI uses V-JEPA pair processing for pairwise; qwen35 mode concatenates
  all images as standard multi-image input.
* text_only mode sends no images at all — pure text MCQ to measure the
  LLM's language-prior baseline (expected ~random chance).
"""

from __future__ import annotations

import io
import math
import os
import re
import sys
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Process, set_start_method
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm

# ── Ensure src/ is importable ─────────────────────────────────────────────────
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC_DIR   = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# ── Config (override via environment variables) ────────────────────────────────

EVAL_MODE = os.environ.get("EVAL_MODE", "davei")   # "davei", "qwen35", or "text_only"

DATASET_PATH = os.environ.get(
    "DATASET_PATH",
    "path/to/FGVQA/data/test-00000-of-00001.parquet",
)

QWEN_MODEL_PATH = os.environ.get(
    "QWEN_MODEL_PATH",
    "Qwen/Qwen3.5-9B",
)

# DaVEI only — encoder-agnostic config
# New generic names (preferred):
ENCODER_TYPE     = os.environ.get("ENCODER_TYPE", "vjepa")
ENCODER_HUB_DIR  = os.environ.get(
    "ENCODER_HUB_DIR",
    os.environ.get("VJEPA_HUB_DIR",
                   "path/to/vjepa2.1-vitl-fpc-384"),
)
ENCODER_CKPT_PATH = os.environ.get(
    "ENCODER_CKPT_PATH",
    os.environ.get("VJEPA_CKPT_PATH",
                   "path/to/vjepa2_1_vitl_dist_vitG_384.pt"),
)
ENCODER_STAGE_IDX = int(os.environ.get(
    "ENCODER_STAGE_IDX",
    os.environ.get("VJEPA_STAGE_IDX", "24"),
))

# Backward-compat aliases
VJEPA_HUB_DIR   = ENCODER_HUB_DIR
VJEPA_CKPT_PATH = ENCODER_CKPT_PATH
VJEPA_STAGE_IDX = ENCODER_STAGE_IDX

PROJECTOR_CKPT_DIR = os.environ.get(
    "PROJECTOR_CKPT_DIR",
    "",   # empty → skip loading (random projector)
)
PROJECTOR_IN_DIM  = int(os.environ.get("PROJECTOR_IN_DIM",  "0"))   # 0 = auto-detect
PROJECTOR_OUT_DIM = int(os.environ.get("PROJECTOR_OUT_DIM", "4096"))
PROJECTOR_HIDDEN  = int(os.environ.get("PROJECTOR_HIDDEN",  "4096"))

OUTPUT_DIR     = os.environ.get("OUTPUT_DIR", "eval/fgvqa/results")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
BATCH_SIZE     = int(os.environ.get("BATCH_SIZE", "1"))
NUM_GPUS       = int(os.environ.get("NUM_GPUS", str(torch.cuda.device_count() or 1)))

# Whether to simplify questions (strip verbose reasoning instructions):
#   "true"  / "1"  — simplify question + use SYSTEM_PROMPT (default)
#   "false" / "0"  — keep original question + use SYSTEM_PROMPT_reason
_simplify_env = os.environ.get("SIMPLIFY_QUESTION", "true").strip().lower()
SIMPLIFY_QUESTION = _simplify_env not in ("false", "0", "no")

IMAGE_MAX_PIXELS   = int(os.environ.get("IMAGE_MAX_PIXELS", "2048000"))
IMAGE_MIN_PIXELS   = int(os.environ.get("IMAGE_MIN_PIXELS", "262144"))
IMAGE_LOAD_WORKERS = int(os.environ.get("IMAGE_LOAD_WORKERS", "4"))

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a visual question answering expert. "
    "You will be given multiple images along with a question. "
    "Your task is to carefully analyze the visual content across all images and answer the question. "
    "For multiple-choice questions, select the correct option. "
    "For open-ended questions, provide a concise and accurate answer."
)

SYSTEM_PROMPT_reason = (
    "You are a helpful visual assistant with expertise in fine-grained image recognition. "
    "Carefully analyze the provided images and answer the question accurately. "
    "Follow the exact answer format specified in the question."
)

# ── Answer extraction ─────────────────────────────────────────────────────────

def extract_answer_pairwise(response: str) -> str:
    """Extract yes/no answer from model output for pairwise questions."""
    if not response:
        return ""
    # 1. Extract from <answer> tags
    m = re.search(r"<answer>\s*(yes|no)\s*</answer>", response, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    # 2. Last standalone yes/no
    matches = re.findall(r"\b(yes|no)\b", response, re.IGNORECASE)
    if matches:
        return matches[-1].lower()
    return ""


def extract_answer_mc(response: str) -> str:
    """Extract numeric answer (0-3) from model output for multiple_choice questions."""
    if not response:
        return ""
    # 1. Extract from <answer> tags
    m = re.search(r"<answer>\s*([0-3])\s*</answer>", response, re.IGNORECASE)
    if m:
        return m.group(1)
    # 2. Last standalone digit 0-3
    matches = re.findall(r"\b([0-3])\b", response)
    if matches:
        return matches[-1]
    return ""


def extract_answer(response: str, question_type: str) -> str:
    if question_type == "pairwise":
        return extract_answer_pairwise(response)
    else:
        return extract_answer_mc(response)


def score_answer(pred: str, gold: str, question_type: str) -> float:
    if not pred:
        return 0.0
    if question_type == "pairwise":
        return 1.0 if pred.lower() == gold.lower() else 0.0
    else:
        return 1.0 if pred == str(gold) else 0.0


# ── Dataset loading ───────────────────────────────────────────────────────────

def simplify_question(question: str, question_type: str) -> str:
    """Strip verbose reasoning/answer-format instructions from FGVQA questions.

    The original questions end with long instructions like:
      "Explain your reasoning and then conclude with a yes or no answer
       in <answer> tags as <answer>yes</answer> or <answer>no</answer>."

    We replace those with a short, direct instruction that matches the
    training data style (twin_simple), so the model outputs the answer
    directly without chain-of-thought or XML tags.

    pairwise      → append "Answer yes or no."
    multiple_choice → append "Answer with 0, 1, 2, or 3."
    """
    import re

    # Patterns that mark the start of the verbose instruction suffix
    # (covers all variants seen across the 6 sub-benchmarks)
    _PAIRWISE_SUFFIX = re.compile(
        r"\s*(?:Explain your reasoning\s+(?:and\s+)?then\s+(?:conclude|answer)\s+with\s+a\s+yes\s+or\s+no\s+answer.*|"
        r"Explain your reasoning\s+then\s+answer\s+with\s+a\s+yes\s+or\s+no\s+answer.*)",
        re.IGNORECASE | re.DOTALL,
    )
    _MC_SUFFIX = re.compile(
        r"\s*(?:Explain your reasoning\s+(?:and\s+)?then\s+(?:conclude|answer)\s+with\s+a\s+number\s+from\s+0\s+to\s+3.*)",
        re.IGNORECASE | re.DOTALL,
    )

    if question_type == "pairwise":
        q = _PAIRWISE_SUFFIX.sub("", question).rstrip()
        return q + " Answer yes or no."
    else:
        q = _MC_SUFFIX.sub("", question).rstrip()
        return q + " Answer with 0, 1, 2, or 3."


def load_dataset(path: str) -> List[dict]:
    """Load FGVQA parquet → list of sample dicts with PIL images pre-loaded."""
    import pyarrow.parquet as pq

    print(f"[load_dataset] Reading {path} ...")
    table = pq.read_table(path)
    rows  = table.to_pydict()
    n     = len(rows["dataset_source"])
    print(f"[load_dataset] Read complete: {n} samples")

    samples = []
    for i in range(n):
        qt       = rows["question_type"][i]
        orig_q   = rows["question"][i]
        question = simplify_question(orig_q, qt) if SIMPLIFY_QUESTION else orig_q

        # Store raw bytes; PIL images are loaded lazily in workers
        img_bytes_list = [img_dict["bytes"] for img_dict in rows["images"][i]]
        samples.append({
            "index":          i,
            "dataset_source": rows["dataset_source"][i],
            "pair_id":        rows["pair_id"][i],
            "sample_id":      rows["sample_id"][i],
            "question_type":  qt,
            "question":       question,
            "answer":         str(rows["answer"][i]),
            "img_bytes_list": img_bytes_list,
            "extra":          rows["extra"][i],
        })

    print(f"[load_dataset] Loaded: {len(samples)} valid samples")
    return samples


# ── Shard helpers ─────────────────────────────────────────────────────────────

def get_shard(all_data: List, rank: int, world_size: int) -> List:
    total     = len(all_data)
    floor     = total // world_size
    remainder = total % world_size

    def start_idx(r):
        return r * floor + min(r, remainder)

    return all_data[start_idx(rank): start_idx(rank + 1)]


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate(results: List[dict], eval_mode: str):
    """Print per-sub-benchmark, per-question-type, and overall accuracy."""
    src_scores:    Dict[str, List[float]] = defaultdict(list)
    qt_scores:     Dict[str, List[float]] = defaultdict(list)
    src_qt_scores: Dict[str, List[float]] = defaultdict(list)
    overall: List[float] = []

    for r in results:
        src = r["dataset_source"]
        qt  = r["question_type"]
        s   = r["score"]
        src_scores[src].append(s)
        qt_scores[qt].append(s)
        src_qt_scores[f"{src}/{qt}"].append(s)
        overall.append(s)

    print(f"\n{'='*80}")
    print(f"FGVQA results — {eval_mode.upper()}")
    print(f"{'='*80}")

    print(f"\n{'Sub-benchmark':<35} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print(f"{'-'*65}")
    for src in sorted(src_scores):
        scores = src_scores[src]
        acc    = sum(scores) / len(scores)
        print(f"{src:<35} {int(sum(scores)):>8} {len(scores):>8} {acc:>9.2%}")

    print(f"\n{'Question Type':<35} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print(f"{'-'*65}")
    for qt in sorted(qt_scores):
        scores = qt_scores[qt]
        acc    = sum(scores) / len(scores)
        print(f"{qt:<35} {int(sum(scores)):>8} {len(scores):>8} {acc:>9.2%}")

    print(f"\n{'Sub-benchmark / Question Type':<45} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print(f"{'-'*75}")
    for key in sorted(src_qt_scores):
        scores = src_qt_scores[key]
        acc    = sum(scores) / len(scores)
        print(f"{key:<45} {int(sum(scores)):>8} {len(scores):>8} {acc:>9.2%}")

    print(f"{'-'*75}")
    overall_acc = sum(overall) / len(overall) if overall else 0.0
    print(f"{'OVERALL':<45} {int(sum(overall)):>8} {len(overall):>8} {overall_acc:>9.2%}")
    print(f"{'='*80}")

    return overall_acc


# ── Model loading ─────────────────────────────────────────────────────────────

def load_davei_model(device: torch.device, rank: int):
    from transformers import AutoProcessor
    from model.qwen35_vjepa_fusion import Qwen35FusionModel, FusionModelConfig

    print(f"[Rank {rank}] Loading processor (DaVEI) ...")
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_PATH)
    processor.tokenizer.padding_side = "left"

    print(f"[Rank {rank}] Building Qwen35FusionModel (encoder_type={ENCODER_TYPE}) ...")
    fusion_config = FusionModelConfig(
        qwen_model_id=QWEN_MODEL_PATH,
        encoder_type=ENCODER_TYPE,
        encoder_hub_dir=ENCODER_HUB_DIR,
        encoder_checkpoint_path=ENCODER_CKPT_PATH,
        encoder_stage_idx=ENCODER_STAGE_IDX,
        projector_in_dim=PROJECTOR_IN_DIM,
        projector_out_dim=PROJECTOR_OUT_DIM,
        projector_hidden_dim=PROJECTOR_HIDDEN,
        dtype=torch.bfloat16,
        device=str(device),
        attn_implementation="sdpa",
    )
    model = Qwen35FusionModel.build(fusion_config, processor.tokenizer)
    model.config.use_cache = True
    model.to(device)
    model.eval()

    if PROJECTOR_CKPT_DIR and PROJECTOR_CKPT_DIR.lower() not in ("", "none"):
        print(f"[Rank {rank}] Loading projector weights: {PROJECTOR_CKPT_DIR}")
        model.load_projector(PROJECTOR_CKPT_DIR)
    else:
        print(f"[Rank {rank}] No projector checkpoint specified, using random initialization")

    return model, processor


def load_qwen35_model(device: torch.device, rank: int):
    """Load plain Qwen3.5 multimodal model for standard evaluation."""
    from transformers import AutoProcessor
    from transformers import Qwen3_5ForConditionalGeneration

    print(f"[Rank {rank}] Loading processor (Qwen3.5) ...")
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_PATH)
    processor.tokenizer.padding_side = "left"

    print(f"[Rank {rank}] Loading Qwen3.5 multimodal model ...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        QWEN_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = True
    model.to(device)
    model.eval()

    return model, processor


# ── Error result helper ───────────────────────────────────────────────────────

def _error_result(s: dict) -> dict:
    return {
        "index":          s["index"],
        "dataset_source": s["dataset_source"],
        "pair_id":        s["pair_id"],
        "sample_id":      s["sample_id"],
        "question_type":  s["question_type"],
        "answer":         s["answer"],
        "pred_answer":    "[ERROR]",
        "pred_extracted": "",
        "score":          0.0,
        "question":       s["question"],
        "extra":          s.get("extra", ""),
    }


# ── PIL image loading ─────────────────────────────────────────────────────────

def load_pil_images(s: dict) -> List[Image.Image]:
    """Load PIL images from raw bytes for one sample."""
    pil_images = []
    for img_bytes in s["img_bytes_list"]:
        try:
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            pil_img = Image.new("RGB", (224, 224))
        pil_images.append(pil_img)
    return pil_images


# ── Input building ────────────────────────────────────────────────────────────

def build_batch_inputs_davei(
    batch_samples: List[dict],
    pil_images_list: List[List[Image.Image]],
    processor,
    vjepa_preprocessor,
    image_patch_size: int,
    encoder_tokens_per_image: int = 576,
    encoder_grid: Optional[list] = None,
) -> dict:
    """Build collator-compatible batch for DaVEI (encoder-agnostic).

    All samples with >= 2 images use the encoder pair path (is_pair=True):
    - pairwise (2 images): encoder processes the image pair directly.
    - multiple_choice (4 images: 1 reference + 3 candidates): encoder processes
      all 4 images; PairCollator inserts a placeholder after each Qwen
      vision block and packs tensors as (B, N, C, H, W).
    """
    from dataset.pair_collator import PairCollator

    _sys_prompt = SYSTEM_PROMPT if SIMPLIFY_QUESTION else SYSTEM_PROMPT_reason
    collator = PairCollator(
        processor=processor,
        vjepa_preprocessor=vjepa_preprocessor,
        image_patch_size=image_patch_size,
        image_min_pixels=IMAGE_MIN_PIXELS,
        image_max_pixels=IMAGE_MAX_PIXELS,
        padding_side="left",
        system_prompt=_sys_prompt,
        enable_thinking=False,
        encoder_tokens_per_image=encoder_tokens_per_image,
        encoder_grid=encoder_grid,
    )

    collator_inputs = []
    for s, pil_images in zip(batch_samples, pil_images_list):
        n_images = len(pil_images)
        is_pair  = (n_images >= 2)   # all multi-image samples go through V-JEPA

        # Build image placeholder string: <image> per image
        image_tokens = "<image>" * n_images

        collator_inputs.append({
            "task_type":   s["question_type"],
            "image_paths": [],   # not used; pil_images provided directly
            "is_pair":     is_pair,
            "prompt":      f"{image_tokens}{s['question']}",
            "target":      "",
            "pil_images":  pil_images,
        })

    return collator(collator_inputs)


def build_batch_inputs_qwen35(
    batch_samples: List[dict],
    pil_images_list: List[List[Image.Image]],
    processor,
    image_patch_size: int,
) -> dict:
    """Build tokenized inputs for plain Qwen3.5 (all images concatenated)."""
    from dataset.data_utils import get_image_info, pad_sequence, replace_image_tokens
    from constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

    _sys_prompt = SYSTEM_PROMPT if SIMPLIFY_QUESTION else SYSTEM_PROMPT_reason
    system_turn = (
        f"{DEFAULT_IM_START_TOKEN}system\n"
        f"{_sys_prompt.strip()}"
        f"{DEFAULT_IM_END_TOKEN}\n"
    )

    batch_input_ids    = []
    batch_pixel_values = []
    batch_grid_thw     = []

    for s, pil_images in zip(batch_samples, pil_images_list):
        n_images = len(pil_images)
        image_tokens = "<image>" * n_images
        qwen_prompt = replace_image_tokens(f"{image_tokens}{s['question'] + ('Please direct output answer without any reason.' if SIMPLIFY_QUESTION else '')}")

        user_text = (
            f"{system_turn}"
            f"{DEFAULT_IM_START_TOKEN}user\n"
            f"{qwen_prompt}"
            f"{DEFAULT_IM_END_TOKEN}\n"
            f"{DEFAULT_IM_START_TOKEN}assistant\n"
            "<think>\n\n</think>\n\n"
        )

        qwen_images = [
            get_image_info(pil_img, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
            for pil_img in pil_images
        ]

        inputs = processor(
            text=[user_text],
            images=qwen_images,
            padding=False,
            do_resize=False,
            return_tensors="pt",
        )
        batch_input_ids.append(inputs["input_ids"].squeeze(0))
        batch_pixel_values.append(inputs["pixel_values"])
        batch_grid_thw.append(inputs["image_grid_thw"])

    pad_id = processor.tokenizer.pad_token_id
    input_ids_padded = pad_sequence(batch_input_ids, padding_side="left", padding_value=pad_id)
    attention_mask   = (input_ids_padded != pad_id).long()

    return {
        "input_ids":      input_ids_padded,
        "attention_mask": attention_mask,
        "pixel_values":   torch.cat(batch_pixel_values, dim=0),
        "image_grid_thw": torch.cat(batch_grid_thw, dim=0),
    }


def build_batch_inputs_text_only(
    batch_samples: List[dict],
    processor,
) -> dict:
    """Build tokenized inputs for text-only evaluation (no images at all).

    The prompt contains only the question — no <image> tokens.
    This measures the LLM's language-prior / random-chance baseline on
    FGVQA without any visual information.
    """
    from constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    generation_prompt = "<think>\n\n</think>\n\n"

    _sys_prompt = SYSTEM_PROMPT if SIMPLIFY_QUESTION else SYSTEM_PROMPT_reason
    system_turn = (
        f"{DEFAULT_IM_START_TOKEN}system\n"
        f"{_sys_prompt.strip()}"
        f"{DEFAULT_IM_END_TOKEN}\n"
    )

    batch_input_ids = []

    for s in batch_samples:
        # No <image> tokens — pure text question only
        user_text = (
            f"{system_turn}"
            f"{DEFAULT_IM_START_TOKEN}user\n"
            f"{s['question']}"
            f"{DEFAULT_IM_END_TOKEN}\n"
            f"{DEFAULT_IM_START_TOKEN}assistant\n"
            f"{generation_prompt}"
        )

        inputs = processor(
            text=[user_text],
            images=None,
            padding=False,
            return_tensors="pt",
        )
        batch_input_ids.append(inputs["input_ids"].squeeze(0))

    from dataset.data_utils import pad_sequence
    pad_id = processor.tokenizer.pad_token_id
    input_ids_padded = pad_sequence(batch_input_ids, padding_side="left", padding_value=pad_id)
    attention_mask   = (input_ids_padded != pad_id).long()

    return {
        "input_ids":      input_ids_padded,
        "attention_mask": attention_mask,
        # No pixel_values / image_grid_thw
    }


# ── Worker ────────────────────────────────────────────────────────────────────

def run_worker(rank: int, world_size: int, all_samples: List[dict]):
    """One GPU worker: load model, run inference on shard, save results."""

    # 1. Assign GPU
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    print(f"[Rank {rank}] GPU: {torch.cuda.get_device_name(rank)}")

    # 2. Get shard
    my_samples = get_shard(all_samples, rank, world_size)
    print(f"[Rank {rank}] Assigned {len(my_samples)} samples")

    if not my_samples:
        print(f"[Rank {rank}] No samples, exiting.")
        return

    # 3. Load model
    if EVAL_MODE == "davei":
        model, processor = load_davei_model(device, rank)
    else:
        # Both "qwen35" and "text_only" use the plain Qwen3.5 model
        model, processor = load_qwen35_model(device, rank)

    from dataset.data_utils import get_qwen_multimodal_settings
    _, image_patch_size, _ = get_qwen_multimodal_settings(QWEN_MODEL_PATH)

    # Encoder preprocessor (davei only)
    vjepa_preprocessor = None
    enc_tokens_per_image = 576   # default (V-JEPA)
    enc_grid = [1, 24, 24]       # default (V-JEPA)
    if EVAL_MODE == "davei":
        vjepa_preprocessor = model.encoder.get_preprocessor()
        enc_tokens_per_image = model.encoder.tokens_per_image
        enc_grid = [1, model.encoder.grid_h, model.encoder.grid_w]
        print(
            f"[Rank {rank}] Encoder geometry: "
            f"tokens_per_image={enc_tokens_per_image}, grid={enc_grid}"
        )

    # 4. Batch inference
    results   = []
    n_batches = math.ceil(len(my_samples) / BATCH_SIZE)

    pbar = tqdm(
        total=len(my_samples),
        desc=f"[Rank {rank}]",
        unit="sample",
        position=rank,
        leave=True,
        dynamic_ncols=True,
    )

    with ThreadPoolExecutor(max_workers=IMAGE_LOAD_WORKERS) as executor:
        for batch_idx in range(n_batches):
            batch_samples = my_samples[batch_idx * BATCH_SIZE: (batch_idx + 1) * BATCH_SIZE]

            # Build inputs (text_only skips image loading entirely)
            try:
                if EVAL_MODE == "text_only":
                    batch = build_batch_inputs_text_only(batch_samples, processor)
                else:
                    # Parallel image loading (from raw bytes)
                    pil_images_list = list(executor.map(load_pil_images, batch_samples))
                    if EVAL_MODE == "davei":
                        batch = build_batch_inputs_davei(
                            batch_samples, pil_images_list,
                            processor, vjepa_preprocessor, image_patch_size,
                            encoder_tokens_per_image=enc_tokens_per_image,
                            encoder_grid=enc_grid,
                        )
                    else:
                        batch = build_batch_inputs_qwen35(
                            batch_samples, pil_images_list,
                            processor, image_patch_size,
                        )
            except Exception as e:
                print(f"[Rank {rank}] Batch {batch_idx} failed to build input: {e}")
                import traceback; traceback.print_exc()
                for s in batch_samples:
                    results.append(_error_result(s))
                pbar.update(len(batch_samples))
                continue

            # Move to device
            batch_device = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            input_ids      = batch_device["input_ids"]
            attention_mask = batch_device["attention_mask"]

            # Generate
            with torch.no_grad():
                try:
                    if EVAL_MODE == "davei":
                        generated = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=batch_device.get("pixel_values"),
                            image_grid_thw=batch_device.get("image_grid_thw"),
                            native_image_grid_thw=batch_device.get("native_image_grid_thw"),
                            pixel_values_vjepa=batch_device.get("pixel_values_vjepa"),
                            vjepa_n_images=batch_device.get("vjepa_n_images"),
                            image_group_indices=batch_device.get("image_group_indices", []),
                            mm_token_type_ids=batch_device.get("mm_token_type_ids"),
                            max_new_tokens=MAX_NEW_TOKENS,
                            do_sample=False,
                            pad_token_id=processor.tokenizer.pad_token_id,
                            eos_token_id=processor.tokenizer.eos_token_id,
                        )
                    else:
                        # Both "qwen35" and "text_only": plain generate, no visual kwargs
                        generated = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=batch_device.get("pixel_values"),
                            image_grid_thw=batch_device.get("image_grid_thw"),
                            max_new_tokens=MAX_NEW_TOKENS,
                            do_sample=False,
                            pad_token_id=processor.tokenizer.pad_token_id,
                            eos_token_id=processor.tokenizer.eos_token_id,
                        )
                except Exception as e:
                    print(f"[Rank {rank}] Batch {batch_idx} generation failed: {e}")
                    import traceback; traceback.print_exc()
                    for s in batch_samples:
                        results.append(_error_result(s))
                    pbar.update(len(batch_samples))
                    continue

            # Decode only newly generated tokens
            prompt_len = input_ids.shape[1]
            for i, s in enumerate(batch_samples):
                new_tokens  = generated[i][prompt_len:]
                output_text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
                pred        = extract_answer(output_text, s["question_type"])
                score       = score_answer(pred, s["answer"], s["question_type"])
                # import ipdb; ipdb.set_trace()
                results.append({
                    "index":          s["index"],
                    "dataset_source": s["dataset_source"],
                    "pair_id":        s["pair_id"],
                    "sample_id":      s["sample_id"],
                    "question_type":  s["question_type"],
                    "answer":         s["answer"],
                    "pred_answer":    output_text,
                    "pred_extracted": pred,
                    "score":          score,
                    "question":       s["question"],
                    "extra":          s.get("extra", ""),
                })

            pbar.update(len(batch_samples))
            if results:
                cur_acc = sum(r["score"] for r in results) / len(results)
                pbar.set_postfix(acc=f"{cur_acc:.2%}", batch=f"{batch_idx+1}/{n_batches}")

    pbar.close()

    # 5. Save per-rank results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"results_rank_{rank}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[Rank {rank}] Done {len(results)} items → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"{'='*80}")
    print(f"FGVQA evaluation started")
    print(f"  eval_mode:    {EVAL_MODE}")
    print(f"  dataset:      {DATASET_PATH}")
    print(f"  qwen_model:   {QWEN_MODEL_PATH}")
    if EVAL_MODE == "davei":
        print(f"  encoder_type: {ENCODER_TYPE}")
        print(f"  encoder_hub:  {ENCODER_HUB_DIR}")
        print(f"  encoder_ckpt: {ENCODER_CKPT_PATH}")
        print(f"  projector:    {PROJECTOR_CKPT_DIR or '(random init)'}")
    elif EVAL_MODE == "text_only":
        print(f"  [text_only] No images loaded; text-only MCQ for language prior baseline")
    _simplify_label = "YES (SYSTEM_PROMPT)" if SIMPLIFY_QUESTION else "NO  (SYSTEM_PROMPT_reason)"
    print(f"  simplify_question: {_simplify_label}")
    print(f"  output_dir:   {OUTPUT_DIR}")
    print(f"  num_gpus:     {NUM_GPUS}  batch_size: {BATCH_SIZE}  max_new_tokens: {MAX_NEW_TOKENS}")
    if EVAL_MODE != "text_only":
        print(f"  image_pixels: min={IMAGE_MIN_PIXELS}  max={IMAGE_MAX_PIXELS}")
    print(f"{'='*80}")

    # Load dataset once in main process
    print("\nLoading dataset ...")
    all_samples = load_dataset(DATASET_PATH)
    print(f"Total {len(all_samples)} valid samples")

    if NUM_GPUS == 1:
        run_worker(0, 1, all_samples)
    else:
        try:
            set_start_method("spawn")
        except RuntimeError:
            pass

        procs = []
        for rank in range(NUM_GPUS):
            p = Process(target=run_worker, args=(rank, NUM_GPUS, all_samples))
            p.start()
            procs.append(p)

        exit_code = 0
        for p in procs:
            p.join()
            if p.exitcode != 0:
                print(f"[Warning] Process {p.pid} exited abnormally with code {p.exitcode}")
                exit_code = p.exitcode

        if exit_code != 0:
            print(f"[Error] Run failed, skipping merge. (exit code: {exit_code})")
            sys.exit(exit_code)

    # Merge per-rank results
    print("\nMerging per-rank results...")
    merged = []
    for rank in range(NUM_GPUS):
        rank_file = os.path.join(OUTPUT_DIR, f"results_rank_{rank}.json")
        if os.path.exists(rank_file):
            with open(rank_file, "r", encoding="utf-8") as f:
                merged.extend(json.load(f))
        else:
            print(f"[Warning] Not found: {rank_file}")

    merged.sort(key=lambda x: x["index"])

    all_path = os.path.join(OUTPUT_DIR, "all_results.json")
    with open(all_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print(f"Merge complete, {len(merged)} items → {all_path}")

    aggregate(merged, EVAL_MODE)


if __name__ == "__main__":
    main()
