"""
eval_subtlebench_davei.py
==========================
Multi-GPU evaluation of SubtleBench using:
  - Qwen35FusionModel (DaVEI, encoder-agnostic)  — when EVAL_MODE="davei"
  - Plain Qwen3.5 (standard SFT)                   — when EVAL_MODE="qwen35"
  - Plain Qwen3.5, text-only input                 — when EVAL_MODE="text_only"

Dataset
-------
SubtleBench: paired-image MCQ (image_1 vs image_2).
Data format (test_re.jsonl):
  image_1     : str  — path to first image
  image_2     : str  — path to second image
  question    : str  — question text
  answer      : str  — correct option text
  distractors : list — list of distractor option texts
  source_id   : str  — unique sample id
  source      : str  — data source
  category    : str  — category label
  new_category: list — fine-grained category list

Parallelism strategy
--------------------
* torch.multiprocessing — one process per GPU (data-parallel).
* Dataset is loaded once in main() and passed to each worker via spawn args.
* Each process loads the full model on its own GPU, then runs inference
  on its shard of the dataset.
* No vLLM required; uses standard HuggingFace generate().

Usage
-----
  # DaVEI evaluation (single GPU)
  EVAL_MODE=davei python eval/subtlebench/eval_subtlebench_davei.py

  # Qwen3.5 baseline (4 GPUs)
  EVAL_MODE=qwen35 NUM_GPUS=4 python eval/subtlebench/eval_subtlebench_davei.py

  # Text-only baseline (no images, pure LLM)
  EVAL_MODE=text_only NUM_GPUS=4 python eval/subtlebench/eval_subtlebench_davei.py

  # Custom paths
  EVAL_MODE=davei NUM_GPUS=4 \\
  QWEN_MODEL_PATH=/path/to/model \\
  PROJECTOR_CKPT_DIR=/path/to/checkpoint \\
  OUTPUT_DIR=eval/subtlebench/results_davei \\
    python eval/subtlebench/eval_subtlebench_davei.py

Notes
-----
* SubtleBench uses image pairs. DaVEI uses V-JEPA pair processing;
  qwen35 mode concatenates both images as standard multi-image input.
* text_only mode sends no images at all — pure text MCQ to measure the
  LLM's language-prior baseline (expected ~random chance).
* The script must be run from the repo root (Qwen-VL-Series-Finetune/)
  so that src/ is on the Python path.
* Options are shuffled with a fixed seed (42) in load_dataset() so that
  results are reproducible across runs and ranks.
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
    "path_to/VLM-SubtleBench/data/test_re.jsonl",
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
                   "/path/to/vjepa2_1_vitl_dist_vitG_384.pt"),
)
ENCODER_STAGE_IDX = int(os.environ.get(
    "ENCODER_STAGE_IDX",
    os.environ.get("VJEPA_STAGE_IDX", "24"),
))

# Backward-compat aliases (still accepted, mapped to new names above)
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

OUTPUT_DIR     = os.environ.get("OUTPUT_DIR", "eval/subtlebench/results")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
BATCH_SIZE     = int(os.environ.get("BATCH_SIZE", "1"))
NUM_GPUS       = int(os.environ.get("NUM_GPUS", str(torch.cuda.device_count() or 1)))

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

# ── Answer extraction ─────────────────────────────────────────────────────────

def extract_answer(response: str, valid_options: set) -> str:
    """Extract the single-letter answer from model output.

    valid_options: set of valid letters for this sample (e.g. {"A","B","C","D"}).
    """
    if not response:
        return ""

    valid_pattern = "[" + "".join(sorted(valid_options)) + "]"

    # 1. Explicit answer patterns
    for pattern in [
        r"(?:the\s+)?answer\s+is\s*[:\s]*\*{0,2}(" + valid_pattern + r")\b",
        r"(?:correct\s+(?:option|answer))[:\s]+\*{0,2}(" + valid_pattern + r")\b",
        r"^\s*(" + valid_pattern + r")[.\s:]",
        r"\*\*(" + valid_pattern + r")\*\*",
    ]:
        m = re.search(pattern, response.strip(), re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 2. Last standalone letter in valid range
    matches = re.findall(rf"\b({valid_pattern})\b", response.upper())
    if matches:
        return matches[-1]

    return ""


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(path: str, shuffle_seed: int = 42) -> List[dict]:
    """Load SubtleBench jsonl and build sample dicts with shuffled options.

    Options are shuffled once here (with a fixed seed) so that all GPU workers
    see the same option ordering and results are reproducible.

    Samples with "mimic" in image_1 path are filtered out.
    """
    rng = random.Random(shuffle_seed)

    raw = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw.append(json.loads(line))

    print(f"[load_dataset] Read {len(raw)} raw samples")

    samples = []
    n_skipped = 0
    for i, data in enumerate(raw):
        img_path_1 = data.get("image_1", "")
        img_path_2 = data.get("image_2", "")

        # if "mimic" in img_path_1:
        #     n_skipped += 1
        #     continue

        question    = data.get("question") or "What is the difference between these two images?"
        answer_text = data.get("answer", "")
        distractors = list(data.get("distractors", []))

        options = [answer_text] + distractors
        rng.shuffle(options)
        correct_index = options.index(answer_text)
        correct_letter = chr(65 + correct_index)

        options_text = "\n".join(f"{chr(65+j)}. {opt}" for j, opt in enumerate(options))
        valid_options = {chr(65 + j) for j in range(len(options))}

        instruct = "\n".join([
            f"Question: {question}",
            f"\nOptions:\n{options_text}",
            "Answer with the option's letter from the given choices directly and only give the best option.",
        ])

        samples.append({
            "index":         i,
            "img_path_1":    img_path_1,
            "img_path_2":    img_path_2,
            "instruct":      instruct,
            "correct_index": correct_index,
            "correct_letter": correct_letter,
            "valid_options": valid_options,
            "question":      question,
            "answer":        answer_text,
            "options_text":  options_text,
            "source_id":     str(data.get("source_id", "")),
            "source":        data.get("source", ""),
            "category":      data.get("category", ""),
            "new_category":  data.get("new_category", []),
        })

    rng.shuffle(samples)

    print(
        f"[load_dataset] Loaded: {len(samples)} valid samples "
        f"(skipped={n_skipped}, shuffled with seed={shuffle_seed})"
    )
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
    """Print per-category and overall accuracy."""
    cat_scores: Dict[str, List[float]] = defaultdict(list)
    overall: List[float] = []

    for r in results:
        key = str(r["new_category"])
        cat_scores[key].append(r["score"])
        overall.append(r["score"])

    print(f"\n{'='*70}")
    print(f"SubtleBench results — {eval_mode.upper()}")
    print(f"{'='*70}")
    print(f"\n{'New Category':<40} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print(f"{'-'*70}")
    for category in sorted(cat_scores):
        scores = cat_scores[category]
        acc    = sum(scores) / len(scores)
        print(f"{category:<40} {int(sum(scores)):>8} {len(scores):>8} {acc:>9.2%}")
    print(f"{'-'*70}")
    overall_acc = sum(overall) / len(overall) if overall else 0.0
    print(f"{'OVERALL':<40} {int(sum(overall)):>8} {len(overall):>8} {overall_acc:>9.2%}")
    print(f"{'='*70}")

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
        "index":        s["index"],
        "source_id":    s["source_id"],
        "source":       s["source"],
        "category":     s["category"],
        "new_category": s["new_category"],
        "answer":       s["correct_letter"],
        "pred_answer":  "[ERROR]",
        "pred_letter":  "",
        "score":        0.0,
        "question":     s["question"],
        "options":      s["options_text"],
    }


# ── Input building ────────────────────────────────────────────────────────────

def load_pil_pair(s: dict) -> Tuple[Image.Image, Image.Image]:
    """Load a pair of PIL images for one sample (used in ThreadPoolExecutor)."""
    try:
        pil_A = Image.open(s["img_path_1"]).convert("RGB")
    except Exception:
        pil_A = Image.new("RGB", (224, 224))
    try:
        pil_B = Image.open(s["img_path_2"]).convert("RGB")
    except Exception:
        pil_B = Image.new("RGB", (224, 224))
    return pil_A, pil_B


def build_batch_inputs_davei(
    batch_samples: List[dict],
    pil_pairs: List[Tuple],
    processor,
    vjepa_preprocessor,
    image_patch_size: int,
    encoder_tokens_per_image: int = 576,
    encoder_grid: Optional[list] = None,
) -> dict:
    """Build collator-compatible batch for DaVEI (encoder-agnostic pair model)."""
    from dataset.pair_collator import PairCollator

    collator = PairCollator(
        processor=processor,
        vjepa_preprocessor=vjepa_preprocessor,
        image_patch_size=image_patch_size,
        image_min_pixels=IMAGE_MIN_PIXELS,
        image_max_pixels=IMAGE_MAX_PIXELS,
        padding_side="left",
        system_prompt=SYSTEM_PROMPT,
        enable_thinking=False,
        encoder_tokens_per_image=encoder_tokens_per_image,
        encoder_grid=encoder_grid,
    )

    collator_inputs = []
    for s, (pil_A, pil_B) in zip(batch_samples, pil_pairs):
        collator_inputs.append({
            "task_type":   "pair_mcq",
            "image_paths": [s["img_path_1"], s["img_path_2"]],
            "is_pair":     True,
            "prompt":      f"<image><image>{s['instruct']}",
            "target":      "",
            "pil_images":  [pil_A, pil_B],
        })

    return collator(collator_inputs)


def build_batch_inputs_qwen35(
    batch_samples: List[dict],
    pil_pairs: List[Tuple],
    processor,
    image_patch_size: int,
) -> dict:
    """Build tokenized inputs for plain Qwen3.5 (two images concatenated)."""
    from dataset.data_utils import get_image_info, pad_sequence, replace_image_tokens
    from constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

    # No thinking for MCQ eval (faster, shorter output)
    generation_prompt = "<think>\n\n</think>\n\n"

    system_turn = (
        f"{DEFAULT_IM_START_TOKEN}system\n"
        f"{SYSTEM_PROMPT.strip()}"
        f"{DEFAULT_IM_END_TOKEN}\n"
    )

    batch_input_ids    = []
    batch_pixel_values = []
    batch_grid_thw     = []

    for s, (pil_A, pil_B) in zip(batch_samples, pil_pairs):
        qwen_prompt = replace_image_tokens(f"<image><image>{s['instruct']}")
        user_text = (
            f"{system_turn}"
            f"{DEFAULT_IM_START_TOKEN}user\n"
            f"{qwen_prompt}"
            f"{DEFAULT_IM_END_TOKEN}\n"
            f"{DEFAULT_IM_START_TOKEN}assistant\n"
            f"{generation_prompt}"
        )

        img_A = get_image_info(pil_A, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
        img_B = get_image_info(pil_B, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)

        inputs = processor(
            text=[user_text],
            images=[img_A, img_B],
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

    The prompt contains only the question and options — no <image> tokens.
    This measures the LLM's language-prior / random-chance baseline on
    SubtleBench without any visual information.
    """
    from constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    generation_prompt = "<think>\n\n</think>\n\n"

    system_turn = (
        f"{DEFAULT_IM_START_TOKEN}system\n"
        f"{SYSTEM_PROMPT.strip()}"
        f"{DEFAULT_IM_END_TOKEN}\n"
    )

    batch_input_ids = []

    for s in batch_samples:
        # No <image> tokens — pure text question + options
        user_text = (
            f"{system_turn}"
            f"{DEFAULT_IM_START_TOKEN}user\n"
            f"{s['instruct']}"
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

    # ── 1. Assign GPU ─────────────────────────────────────────────────────────
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    print(f"[Rank {rank}] GPU: {torch.cuda.get_device_name(rank)}")

    # ── 2. Get shard ──────────────────────────────────────────────────────────
    my_samples = get_shard(all_samples, rank, world_size)
    print(f"[Rank {rank}] Assigned {len(my_samples)} samples")

    if not my_samples:
        print(f"[Rank {rank}] No samples, exiting.")
        return

    # ── 3. Load model ─────────────────────────────────────────────────────────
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

    # ── 4. Batch inference ────────────────────────────────────────────────────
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
                    # Parallel image loading (davei and qwen35 both need images)
                    pil_pairs = list(executor.map(load_pil_pair, batch_samples))
                    if EVAL_MODE == "davei":
                        batch = build_batch_inputs_davei(
                            batch_samples, pil_pairs,
                            processor, vjepa_preprocessor, image_patch_size,
                            encoder_tokens_per_image=enc_tokens_per_image,
                            encoder_grid=enc_grid,
                        )
                    else:
                        batch = build_batch_inputs_qwen35(
                            batch_samples, pil_pairs,
                            processor, image_patch_size,
                        )
            except Exception as e:
                print(f"[Rank {rank}] Batch {batch_idx} failed to build input: {e}")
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
                            temperature=0.7,
                            top_p=0.8,
                            top_k=20,
                            repetition_penalty=1.0,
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
                            temperature=0.7,
                            top_p=0.8,
                            top_k=20,
                            repetition_penalty=1.0,
                            pad_token_id=processor.tokenizer.pad_token_id,
                            eos_token_id=processor.tokenizer.eos_token_id,
                        )
                except Exception as e:
                    print(f"[Rank {rank}] Batch {batch_idx} generation failed: {e}")
                    for s in batch_samples:
                        results.append(_error_result(s))
                    pbar.update(len(batch_samples))
                    continue

            # Decode only newly generated tokens
            prompt_len = input_ids.shape[1]
            for i, s in enumerate(batch_samples):
                new_tokens  = generated[i][prompt_len:]
                output_text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
                pred_letter = extract_answer(output_text, s["valid_options"])
                score = 1.0 if pred_letter == s["correct_letter"] else 0.0
                # import ipdb; ipdb.set_trace()
                results.append({
                    "index":        s["index"],
                    "source_id":    s["source_id"],
                    "source":       s["source"],
                    "category":     s["category"],
                    "new_category": s["new_category"],
                    "answer":       s["correct_letter"],
                    "pred_answer":  output_text,
                    "pred_letter":  pred_letter,
                    "score":        score,
                    "question":     s["question"],
                    "options":      s["options_text"],
                })

            pbar.update(len(batch_samples))
            if results:
                cur_acc = sum(r["score"] for r in results) / len(results)
                pbar.set_postfix(acc=f"{cur_acc:.2%}", batch=f"{batch_idx+1}/{n_batches}")

    pbar.close()

    # ── 5. Save per-rank results ──────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"results_rank_{rank}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[Rank {rank}] Done {len(results)} items → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"{'='*70}")
    print(f"SubtleBench evaluation started")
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
    print(f"  output_dir:   {OUTPUT_DIR}")
    print(f"  num_gpus:     {NUM_GPUS}  batch_size: {BATCH_SIZE}  max_new_tokens: {MAX_NEW_TOKENS}")
    if EVAL_MODE != "text_only":
        print(f"  image_pixels: min={IMAGE_MIN_PIXELS}  max={IMAGE_MAX_PIXELS}")
    print(f"{'='*70}")

    # Load dataset once in main process (options shuffled with fixed seed)
    print("\nLoading dataset ...")
    all_samples = load_dataset(DATASET_PATH, shuffle_seed=42)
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
