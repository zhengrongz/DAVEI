"""
eval_blink_davei.py
====================
Multi-GPU evaluation of BLINK benchmark using:
  - Qwen35FusionModel (DaVEI, encoder-agnostic)  — when EVAL_MODE="davei"
  - Plain Qwen3.5 (standard SFT)                   — when EVAL_MODE="qwen35"

Dataset
-------
BLINK: 14 subtasks, each stored as parquet files (val / test splits).
Data format (HuggingFace parquet):
  idx         : str  — unique sample id
  question    : str  — question text
  sub_task    : str  — subtask name
  image_1     : dict — {"bytes": <raw bytes>, "path": <filename>}  (may be None)
  image_2     : dict — same (may be None)
  image_3     : dict — same (may be None)
  image_4     : dict — same (may be None)
  choices     : list[str] — option texts (2–4 options)
  answer      : str  — correct option letter, stored as "(A)" / "(B)" etc.
  prompt      : str  — original prompt (unused; we rebuild it)
  explanation : str  — explanation (unused at eval time)

Subtasks
--------
Art_Style, Counting, Forensic_Detection, Functional_Correspondence,
IQ_Test, Jigsaw, Multi-view_Reasoning, Object_Localization,
Relative_Depth, Relative_Reflectance, Semantic_Correspondence,
Spatial_Relation, Visual_Correspondence, Visual_Similarity

Parallelism strategy
--------------------
* torch.multiprocessing — one process per GPU (data-parallel).
* Dataset is loaded once in main() and passed to each worker via spawn args.
* Each process loads the full model on its own GPU, then runs inference
  on its shard of the dataset.
* No vLLM required; uses standard HuggingFace generate().

DaVEI multi-image inference
------------------------------
For "davei" mode, we build inputs via `dataset.pair_collator.PairCollator`,
which produces the batched fields Qwen35FusionModel.generate() expects:
    pixel_values, image_grid_thw, pixel_values_vjepa, vjepa_n_images,
    image_group_indices, mm_token_type_ids
The encoder is fed all images of every sample (1–4 images); Qwen ViT sees the
same images interleaved with encoder placeholder blocks in the token stream.

Usage
-----
  # Qwen3.5 baseline (8 GPUs, val split)
  EVAL_MODE=qwen35 NUM_GPUS=8 python eval/blink/eval_blink_davei.py

  # DaVEI evaluation (8 GPUs, load projector checkpoint)
  EVAL_MODE=davei NUM_GPUS=8 \\
    PROJECTOR_CKPT_DIR=/path/to/davei_ckpt \\
    python eval/blink/eval_blink_davei.py

  # Evaluate only specific subtasks
  SUBTASKS="Art_Style,Counting,Relative_Depth" \\
    EVAL_MODE=qwen35 NUM_GPUS=4 python eval/blink/eval_blink_davei.py

  # Evaluate test split (no ground-truth answers)
  SPLIT=test EVAL_MODE=qwen35 python eval/blink/eval_blink_davei.py

Notes
-----
* Each sample may have 1–4 images. All images are fed to the model in order.
* Options are NOT shuffled (BLINK provides fixed option ordering).
* val split answers are stored as "(A)" / "(B)"; the loader normalises them to "A" / "B".
* The script must be run from the repo root (Qwen-VL-Series-Finetune-encoder-agnostic/)
  so that src/ is on the Python path.
"""

from __future__ import annotations

import io
import math
import os
import re
import sys
import json
import glob
from collections import defaultdict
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


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


# ── Config (override via environment variables) ────────────────────────────────

EVAL_MODE = os.environ.get("EVAL_MODE", "qwen35")   # "davei" or "qwen35"

DATASET_ROOT = os.environ.get(
    "DATASET_ROOT",
    "path/to/BLINK",
)

SPLIT = os.environ.get("SPLIT", "val").strip().lower()   # "val" or "test"

_SUBTASKS_ENV = os.environ.get("SUBTASKS", "").strip()

ALL_SUBTASKS = [
    "Art_Style",
    "Counting",
    "Forensic_Detection",
    "Functional_Correspondence",
    "IQ_Test",
    "Jigsaw",
    "Multi-view_Reasoning",
    "Object_Localization",
    "Relative_Depth",
    "Relative_Reflectance",
    "Semantic_Correspondence",
    "Spatial_Relation",
    "Visual_Correspondence",
    "Visual_Similarity",
]

if _SUBTASKS_ENV:
    SUBTASKS = [s.strip() for s in _SUBTASKS_ENV.split(",") if s.strip()]
else:
    SUBTASKS = ALL_SUBTASKS

QWEN_MODEL_PATH = os.environ.get(
    "QWEN_MODEL_PATH",
    "Qwen/Qwen3.5-9B",
)

# ── DaVEI only — encoder-agnostic config ────────────────────────────────────
# New generic names (preferred):
ENCODER_TYPE      = os.environ.get("ENCODER_TYPE", "vjepa")
ENCODER_HUB_DIR   = os.environ.get(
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

PROJECTOR_CKPT_DIR = os.environ.get("PROJECTOR_CKPT_DIR", "")
PROJECTOR_IN_DIM   = int(os.environ.get("PROJECTOR_IN_DIM",  "0"))   # 0 = auto-detect
PROJECTOR_OUT_DIM  = int(os.environ.get("PROJECTOR_OUT_DIM", "4096"))
PROJECTOR_HIDDEN   = int(os.environ.get("PROJECTOR_HIDDEN",  "4096"))

# ── Output / inference config ─────────────────────────────────────────────────
OUTPUT_DIR     = os.environ.get("OUTPUT_DIR", f"eval/blink/results/{EVAL_MODE}")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
BATCH_SIZE     = int(os.environ.get("BATCH_SIZE", "4"))
NUM_GPUS       = int(os.environ.get("NUM_GPUS", str(torch.cuda.device_count() or 1)))

IMAGE_MAX_PIXELS = int(os.environ.get("IMAGE_MAX_PIXELS", "2048000"))
IMAGE_MIN_PIXELS = int(os.environ.get("IMAGE_MIN_PIXELS", "262144"))

DO_SAMPLE          = _env_bool("DO_SAMPLE", False)
TEMPERATURE        = float(os.environ.get("TEMPERATURE", "0.7"))
TOP_P              = float(os.environ.get("TOP_P", "0.8"))
TOP_K              = int(os.environ.get("TOP_K", "20"))
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", "1.0"))

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a visual question answering expert. "
    "You will be given multiple images along with a question. "
    "Your task is to carefully analyze the visual content across all images and answer the question. "
    "For multiple-choice questions, select the correct option. "
    "For open-ended questions, provide a concise and accurate answer."
)

# Letter set
_LETTERS = "ABCD"


# ── Answer extraction ─────────────────────────────────────────────────────────

def extract_answer(response: str, valid_options: set) -> str:
    """Extract the single-letter answer from model output."""
    if not response:
        return ""

    valid_pattern = "[" + "".join(sorted(valid_options)) + "]"

    for pattern in [
        r"(?:the\s+)?answer\s+is\s*[:\s]*\*{0,2}(" + valid_pattern + r")\b",
        r"(?:correct\s+(?:option|answer))[:\s]+\*{0,2}(" + valid_pattern + r")\b",
        r"^\s*(" + valid_pattern + r")[.\s:]",
        r"\*\*(" + valid_pattern + r")\*\*",
    ]:
        m = re.search(pattern, response.strip(), re.IGNORECASE)
        if m:
            return m.group(1).upper()

    matches = re.findall(rf"\b({valid_pattern})\b", response.upper())
    if matches:
        return matches[-1]

    return ""


# ── Dataset loading ───────────────────────────────────────────────────────────

def _load_pil_from_dict(img_dict) -> Optional[Image.Image]:
    """Decode a PIL image from a parquet image dict ({"bytes": ..., "path": ...})."""
    if img_dict is None:
        return None
    raw_bytes = img_dict.get("bytes") if isinstance(img_dict, dict) else None
    if not raw_bytes:
        return None
    try:
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        return None


def load_subtask(dataset_root: str, subtask: str, split: str) -> Tuple[List[dict], int]:
    """Load one BLINK subtask from parquet files.

    Returns (samples, n_skipped).
    Each sample dict has:
      index        : int
      idx          : str   — original BLINK idx
      subtask      : str
      question     : str
      choices      : list[str]
      answer       : str   — correct letter ("A"/"B"/...); empty for test split
      valid_options: set[str]
      pil_images   : list[PIL.Image]  — 1–4 images
      instruct     : str   — formatted MCQ prompt
      n_images     : int
    """
    import pyarrow.parquet as pq
    import pyarrow as pa

    subtask_dir = os.path.join(dataset_root, subtask)
    shard_paths = sorted(glob.glob(os.path.join(subtask_dir, f"{split}-*.parquet")))
    if not shard_paths:
        raise FileNotFoundError(
            f"No parquet files found for subtask={subtask}, split={split} in {subtask_dir}"
        )

    tables = [pq.read_table(p) for p in shard_paths]
    table  = pa.concat_tables(tables)
    batch  = table.to_pydict()
    n      = table.num_rows

    samples = []
    n_skipped = 0

    for i in range(n):
        # Decode images (image_1 … image_4; some may be None)
        pil_images = []
        for img_key in ["image_1", "image_2", "image_3", "image_4"]:
            if img_key not in batch:
                continue
            pil = _load_pil_from_dict(batch[img_key][i])
            if pil is not None:
                pil_images.append(pil)

        if not pil_images:
            n_skipped += 1
            print(f"[load_subtask:{subtask}] Warning: sample {i} has no valid images, skipping")
            continue

        # Choices
        choices: List[str] = list(batch["choices"][i])
        if not choices:
            n_skipped += 1
            continue

        valid_options = {_LETTERS[j] for j in range(len(choices))}

        # Answer — val stores "(A)" / "(B)"; normalise to bare letter
        answer_raw = str(batch.get("answer", [""] * n)[i]).strip()
        _m = re.match(r"^\(([A-Da-d])\)$", answer_raw)
        if _m:
            answer = _m.group(1).upper()
        else:
            answer = answer_raw.upper()

        if answer and answer not in valid_options:
            for j, ch in enumerate(choices):
                if ch.strip().upper() == answer:
                    answer = _LETTERS[j]
                    break
            else:
                answer = ""

        # Build MCQ instruction
        options_text = "\n".join(f"{_LETTERS[j]}. {ch}" for j, ch in enumerate(choices))
        instruct = (
            f"Question: {str(batch['question'][i]).strip()}\n"
            f"\nOptions:\n{options_text}\n"
            "Answer with the option's letter from the given choices directly and only give the best option."
        )

        samples.append({
            "index":         len(samples),
            "idx":           str(batch["idx"][i]),
            "subtask":       subtask,
            "question":      str(batch["question"][i]).strip(),
            "choices":       choices,
            "answer":        answer,
            "valid_options": valid_options,
            "pil_images":    pil_images,
            "instruct":      instruct,
            "n_images":      len(pil_images),
        })

    return samples, n_skipped


def load_dataset(dataset_root: str, subtasks: List[str], split: str) -> List[dict]:
    """Load all requested BLINK subtasks and assign global indices."""
    all_samples = []
    total_skipped = 0

    for subtask in subtasks:
        try:
            samples, n_skipped = load_subtask(dataset_root, subtask, split)
            total_skipped += n_skipped
            print(f"[load_dataset] {subtask}: {len(samples)} samples (skipped={n_skipped})")
            all_samples.extend(samples)
        except FileNotFoundError as e:
            print(f"[load_dataset] Warning: {e}")

    for i, s in enumerate(all_samples):
        s["index"] = i

    print(
        f"[load_dataset] Loaded: {len(all_samples)} valid samples "
        f"(total_skipped={total_skipped}, split={split})"
    )
    return all_samples


# ── Shard helpers ─────────────────────────────────────────────────────────────

def get_shard(all_data: List, rank: int, world_size: int) -> List:
    total     = len(all_data)
    floor     = total // world_size
    remainder = total % world_size

    def start_idx(r):
        return r * floor + min(r, remainder)

    return all_data[start_idx(rank): start_idx(rank + 1)]


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate(results: List[dict], eval_mode: str, split: str):
    """Print per-subtask and overall accuracy."""
    has_gt = any(r.get("answer", "") for r in results)
    if not has_gt:
        print(f"\n[aggregate] split={split}: no ground-truth, skipping accuracy computation.")
        return None

    subtask_scores: Dict[str, List[float]] = defaultdict(list)
    overall: List[float] = []

    for r in results:
        subtask_scores[r["subtask"]].append(r["score"])
        overall.append(r["score"])

    print(f"\n{'='*65}")
    print(f"BLINK results — {eval_mode.upper()}  (split={split})")
    print(f"{'='*65}")
    print(f"{'Subtask':<35} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print(f"{'-'*65}")

    for subtask in sorted(subtask_scores):
        scores = subtask_scores[subtask]
        acc    = sum(scores) / len(scores)
        print(f"{subtask:<35} {int(sum(scores)):>8} {len(scores):>8} {acc:>9.2%}")

    print(f"{'-'*65}")
    overall_acc = sum(overall) / len(overall) if overall else 0.0
    print(f"{'OVERALL':<35} {int(sum(overall)):>8} {len(overall):>8} {overall_acc:>9.2%}")
    print(f"{'='*65}")

    return overall_acc


def save_submission(results: List[dict], output_dir: str) -> str:
    """Save test-split predictions in BLINK EvalAI submission format."""
    submission: Dict[str, str] = {}
    for r in results:
        key    = r["idx"]
        letter = r.get("pred_letter", "").strip().upper()
        if not letter:
            letter = "A"
        submission[key] = f"({letter})"

    out_path = os.path.join(output_dir, "submission.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=4)
    print(f"[submission] Saving submission file ({len(submission)} items) → {out_path}")
    return out_path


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
        "index":       s["index"],
        "idx":         s["idx"],
        "subtask":     s["subtask"],
        "answer":      s["answer"],
        "pred_answer": "[ERROR]",
        "pred_letter": "",
        "score":       0.0,
        "question":    s["question"],
        "n_images":    s["n_images"],
    }


# ── Input building ────────────────────────────────────────────────────────────

def build_batch_inputs_davei(
    samples: List[dict],
    processor,
    vjepa_preprocessor,
    image_patch_size: int,
    encoder_tokens_per_image: int = 576,
    encoder_grid: Optional[list] = None,
) -> dict:
    """Build PairCollator-compatible batch for DaVEI (encoder-agnostic multi-image model).

    Each BLINK sample may have 1–4 images; all are fed to the encoder so the model
    can cross-attend across all images in the sample.
    """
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
    for s in samples:
        n_imgs = len(s["pil_images"])
        img_placeholders = "".join(["<image>"] * n_imgs)
        collator_inputs.append({
            "task_type":   "multi_image_mcq",
            "image_paths": [],
            "is_pair":     True,         # enable encoder path for all samples
            "prompt":      f"{img_placeholders}\n{s['instruct']}",
            "target":      "",           # inference mode
            "pil_images":  s["pil_images"],
        })

    return collator(collator_inputs)


def build_batch_inputs_qwen35(
    samples: List[dict],
    processor,
    image_patch_size: int,
) -> dict:
    """Build tokenized inputs for plain Qwen3.5 (1–4 images concatenated)."""
    from dataset.data_utils import get_image_info, pad_sequence, replace_image_tokens
    from constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

    generation_prompt = "<think>\n\n</think>\n\n"

    system_turn = (
        f"{DEFAULT_IM_START_TOKEN}system\n"
        f"{SYSTEM_PROMPT.strip()}"
        f"{DEFAULT_IM_END_TOKEN}\n"
    )

    batch_input_ids    = []
    batch_pixel_values = []
    batch_grid_thw     = []

    for s in samples:
        n_imgs = len(s["pil_images"])
        img_placeholders = "".join(["<image>"] * n_imgs)
        qwen_prompt = replace_image_tokens(f"{img_placeholders}\n{s['instruct']}")

        user_text = (
            f"{system_turn}"
            f"{DEFAULT_IM_START_TOKEN}user\n"
            f"{qwen_prompt}"
            f"{DEFAULT_IM_END_TOKEN}\n"
            f"{DEFAULT_IM_START_TOKEN}assistant\n"
            f"{generation_prompt}"
        )

        img_inputs = [
            get_image_info(pil, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
            for pil in s["pil_images"]
        ]

        inputs = processor(
            text=[user_text],
            images=img_inputs,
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
        model, processor = load_qwen35_model(device, rank)

    from dataset.data_utils import get_qwen_multimodal_settings
    _, image_patch_size, _ = get_qwen_multimodal_settings(QWEN_MODEL_PATH)

    # ── 3b. Encoder preprocessor (davei only) ────────────────────────────────
    vjepa_preprocessor   = None
    enc_tokens_per_image = 576
    enc_grid             = [1, 24, 24]
    if EVAL_MODE == "davei":
        vjepa_preprocessor   = model.encoder.get_preprocessor()
        enc_tokens_per_image = model.encoder.tokens_per_image
        enc_grid             = [1, model.encoder.grid_h, model.encoder.grid_w]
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

    for batch_idx in range(n_batches):
        batch_samples = my_samples[batch_idx * BATCH_SIZE: (batch_idx + 1) * BATCH_SIZE]

        # ── Build inputs ──────────────────────────────────────────────────────
        try:
            if EVAL_MODE == "davei":
                batch = build_batch_inputs_davei(
                    batch_samples, processor,
                    vjepa_preprocessor, image_patch_size,
                    encoder_tokens_per_image=enc_tokens_per_image,
                    encoder_grid=enc_grid,
                )
            else:
                batch = build_batch_inputs_qwen35(
                    batch_samples, processor, image_patch_size,
                )
        except Exception as e:
            print(f"[Rank {rank}] Batch {batch_idx} failed to build input: {e}")
            import traceback; traceback.print_exc()
            for s in batch_samples:
                results.append(_error_result(s))
            pbar.update(len(batch_samples))
            continue

        # ── Move to device ────────────────────────────────────────────────────
        batch_device = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        input_ids      = batch_device["input_ids"]
        attention_mask = batch_device["attention_mask"]

        # ── Generate ──────────────────────────────────────────────────────────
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
                        do_sample=DO_SAMPLE,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        top_k=TOP_K,
                        repetition_penalty=REPETITION_PENALTY,
                        pad_token_id=processor.tokenizer.pad_token_id,
                        eos_token_id=processor.tokenizer.eos_token_id,
                    )
                else:
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=batch_device.get("pixel_values"),
                        image_grid_thw=batch_device.get("image_grid_thw"),
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=DO_SAMPLE,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        top_k=TOP_K,
                        repetition_penalty=REPETITION_PENALTY,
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

        # ── Decode only newly generated tokens ────────────────────────────────
        prompt_len = input_ids.shape[1]
        for i, s in enumerate(batch_samples):
            new_tokens  = generated[i][prompt_len:]
            output_text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
            pred_letter = extract_answer(output_text, s["valid_options"])
            score = 1.0 if (s["answer"] and pred_letter == s["answer"]) else 0.0

            results.append({
                "index":       s["index"],
                "idx":         s["idx"],
                "subtask":     s["subtask"],
                "answer":      s["answer"],
                "pred_answer": output_text,
                "pred_letter": pred_letter,
                "score":       score,
                "question":    s["question"],
                "n_images":    s["n_images"],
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
    print(f"BLINK evaluation started")
    print(f"  eval_mode:      {EVAL_MODE}")
    print(f"  split:          {SPLIT}")
    print(f"  subtasks:       {', '.join(SUBTASKS)}")
    print(f"  dataset_root:   {DATASET_ROOT}")
    print(f"  qwen_model:     {QWEN_MODEL_PATH}")
    if EVAL_MODE == "davei":
        print(f"  encoder_type:   {ENCODER_TYPE}")
        print(f"  encoder_hub:    {ENCODER_HUB_DIR}")
        print(f"  encoder_ckpt:   {ENCODER_CKPT_PATH}")
        print(f"  encoder_stage:  {ENCODER_STAGE_IDX}")
        print(f"  projector:      {PROJECTOR_CKPT_DIR or '(random init)'}")
    print(f"  output_dir:     {OUTPUT_DIR}")
    print(f"  num_gpus:       {NUM_GPUS}  batch_size: {BATCH_SIZE}  max_new_tokens: {MAX_NEW_TOKENS}")
    print(f"  gen:            do_sample={DO_SAMPLE}  T={TEMPERATURE}  top_p={TOP_P}  top_k={TOP_K}  rep={REPETITION_PENALTY}")
    print(f"  image_pixels:   min={IMAGE_MIN_PIXELS}  max={IMAGE_MAX_PIXELS}")
    print(f"{'='*70}")

    print("\nLoading dataset ...")
    all_samples = load_dataset(DATASET_ROOT, SUBTASKS, SPLIT)
    print(f"Total {len(all_samples)} valid samples")

    if not all_samples:
        print("[Error] No samples loaded, exiting.")
        sys.exit(1)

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

    # ── Merge per-rank results ────────────────────────────────────────────────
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

    if SPLIT == "test":
        save_submission(merged, OUTPUT_DIR)
        print("\n[Note] test split has no ground-truth; submission file generated. Please submit at EvalAI.")
        print(f"  EvalAI: https://eval.ai/web/challenges/challenge-page/2287/overview")
    else:
        aggregate(merged, EVAL_MODE, SPLIT)


if __name__ == "__main__":
    main()
