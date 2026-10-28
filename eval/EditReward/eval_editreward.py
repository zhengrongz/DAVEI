"""
eval_editreward_gen.py
======================
EditReward-Bench evaluation using **generative** inference.

Unlike eval_editreward.py (which scores via logit(Yes)-logit(No)),
this script generates free-form text and parses the answer from the output.

Pipeline
--------
For each pairwise comparison in EditReward-Bench (2pair / 3pair / 4pair):
    1. Load source image + candidate_1 + candidate_2 from parquet.
    2. Build a prompt asking the model to compare the two edits.
    3. Generate a response (greedy decode, no sampling).
    4. Parse the predicted ranking from the output text:
         - Search for "A>B", "A=B", "A<B" (or equivalent with original letters).
         - Map to the GT ranking format (e.g. "B>C", "C>B", "B=C").
    5. Compare predicted ranking with ground-truth ranking.

Parsing strategy
----------------
The model is asked to output exactly one of: A>B / A=B / A<B
(where A = candidate_1, B = candidate_2 in the prompt).
We then remap A/B back to the original letter labels (letter1/letter2)
so the prediction matches the GT format.

Metrics
-------
Same as eval_editreward.py:
- Individual pairwise accuracy per split (2pair / 3pair / 4pair) and overall.
- Group-level accuracy for 3pair / 4pair.

Usage
-----
    # DaVEI evaluation (default)
    EVAL_MODE=davei bash eval/downstream/editreward/run_eval_gen.sh

    # Qwen3.5 baseline
    EVAL_MODE=qwen35 bash eval/downstream/editreward/run_eval_gen.sh

    # Limit samples for debugging
    MAX_SAMPLES=20 python eval/downstream/editreward/eval_editreward_gen.py

Notes
-----
* Run from repo root (Qwen-VL-Series-Finetune/) so that src/ is on sys.path.
* Scoring runs data-parallel across NUM_GPUS GPUs (one process per GPU).
* Each GPU worker saves results to rank_results/results_rank_{rank}.json.
* Main process merges results and computes accuracy metrics.
"""

from __future__ import annotations

import glob
import io
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Process, set_start_method
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm

# ── Ensure src/ is importable ─────────────────────────────────────────────────
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# ── Config (override via environment variables) ────────────────────────────────

EDITREWARD_DATA_DIR = os.environ.get(
    "EDITREWARD_DATA_DIR",
    "path/to/EditRewardBench",
)

QWEN_MODEL_PATH = os.environ.get(
    "QWEN_MODEL_PATH",
    "Qwen/Qwen3.5-9B",
)

# DaVEI encoder paths (only needed when EVAL_MODE=davei)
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

PROJECTOR_CKPT_DIR = os.environ.get("PROJECTOR_CKPT_DIR", "")
PROJECTOR_IN_DIM   = int(os.environ.get("PROJECTOR_IN_DIM",  "0"))   # 0 = auto-detect
PROJECTOR_OUT_DIM  = int(os.environ.get("PROJECTOR_OUT_DIM", "4096"))
PROJECTOR_HIDDEN   = int(os.environ.get("PROJECTOR_HIDDEN",  "4096"))

# Evaluation mode: "davei" or "qwen35"
EVAL_MODE = os.environ.get("EVAL_MODE", "davei")

# Splits to evaluate (comma-separated, default: all)
_ALL_SPLITS = ["2pair", "3pair", "4pair"]
_splits_env = os.environ.get("SPLITS", "")
SPLITS: List[str] = (
    [s.strip() for s in _splits_env.split(",") if s.strip()]
    if _splits_env else _ALL_SPLITS
)

# Parallelism
NUM_GPUS         = int(os.environ.get("NUM_GPUS", str(torch.cuda.device_count() or 1)))
IMAGE_MAX_PIXELS = int(os.environ.get("IMAGE_MAX_PIXELS", "2048000"))
IMAGE_MIN_PIXELS = int(os.environ.get("IMAGE_MIN_PIXELS", "262144"))

# Generation config
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "32"))

# Pipeline control
MAX_SAMPLES  = int(os.environ.get("MAX_SAMPLES", "0"))   # 0 = all
SKIP_SCORING = os.environ.get("SKIP_SCORING", "0") == "1"

# Output
OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    "eval/downstream/editreward/results_gen",
)

# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an image editing quality evaluator. "
    "You will be given three images and an editing instruction. "
    "The first image is the original. "
    "Image A is the second image and image B is the third image — "
    "they are two different edited results. "
    "Your task is to compare which edited image better follows the given instruction. "
    "Answer with only 'A>B' if A is better, 'A=B' if they are equal, or 'A<B' if B is better."
)


def build_user_prompt(instruction: str) -> str:
    return (
        f"Editing instruction: {instruction}\n\n"
        "The first image is the original. "
        "Image A is the second image and image B is the third image. "
        "Which edited image better follows the instruction above? "
        "Answer A>B, A=B, or A<B."
    )


# ── Data loading ──────────────────────────────────────────────────────────────

def bytes_to_pil(img_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def parse_comparison_letters(comparison_type: str) -> Tuple[str, str]:
    """Extract the two candidate letters from comparison_type.

    Examples:
        "AvB"   → ("A", "B")
        "AvsB"  → ("A", "B")
        "BvsC"  → ("B", "C")
    """
    ct = comparison_type.replace("vs", "").replace("v", "")
    if len(ct) >= 2:
        return ct[0].upper(), ct[1].upper()
    letters = re.findall(r"[A-D]", comparison_type.upper())
    if len(letters) >= 2:
        return letters[0], letters[1]
    return "A", "B"


def load_split(data_dir: str, split: str) -> List[dict]:
    """Load all parquet files for a given split."""
    import pandas as pd

    pattern = os.path.join(data_dir, split, "train-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files found for split '{split}' in {data_dir}")

    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)

    samples = []
    for _, row in df.iterrows():
        comp_type = row["comparison_type"]
        letter1, letter2 = parse_comparison_letters(comp_type)
        samples.append({
            "row_id":               row["id"],
            "split":                split,
            "instruction":          row["instruction"],
            "ranking":              row["ranking"],
            "comparison_type":      comp_type,
            "letter1":              letter1,
            "letter2":              letter2,
            "source_image_bytes":   row["source_image"]["bytes"],
            "candidate_1_bytes":    row["candidate_1"]["bytes"],
            "candidate_2_bytes":    row["candidate_2"]["bytes"],
            "gt_score_1":           float(row["score_1"]),
            "gt_score_2":           float(row["score_2"]),
            "model_1":              row["model_1"],
            "model_2":              row["model_2"],
            "num_candidates":       int(row["num_candidates"]),
        })

    return samples


def load_all_samples(data_dir: str, splits: List[str]) -> List[dict]:
    all_samples = []
    for split in splits:
        split_samples = load_split(data_dir, split)
        print(f"[load] {split}: {len(split_samples)} pairs")
        all_samples.extend(split_samples)

    for i, s in enumerate(all_samples):
        s["index"] = i

    print(f"[load] Total: {len(all_samples)} pairs across {len(splits)} splits")
    return all_samples


# ── Output parsing ────────────────────────────────────────────────────────────

def parse_output(text: str) -> Optional[str]:
    """Parse model output and return 'A>B', 'A=B', or 'A<B'.

    Returns None if no valid answer is found.
    The model is always prompted with A/B labels (candidate_1=A, candidate_2=B).
    """
    text = text.strip()

    # Priority 1: exact match of the three valid answers (first match wins)
    m = re.search(r"\b(A\s*[><=]\s*B|B\s*>\s*A)\b", text, re.IGNORECASE)
    if m:
        raw = m.group(0).upper().replace(" ", "")
        if "A>B" in raw:
            return "A>B"
        if "A=B" in raw:
            return "A=B"
        if "A<B" in raw or "B>A" in raw:
            return "A<B"

    # Priority 2: "A is better" / "B is better"
    m = re.search(r"\b([AB])\s+is\s+better\b", text, re.IGNORECASE)
    if m:
        letter = m.group(1).upper()
        return "A>B" if letter == "A" else "A<B"

    # Priority 3: tie / equal keywords
    if re.search(r"\b(equal|tie|tied|same|equivalent|both)\b", text, re.IGNORECASE):
        return "A=B"

    return None


def remap_prediction(pred_ab: Optional[str], letter1: str, letter2: str) -> Optional[str]:
    """Remap A/B prediction to original letter labels.

    The model always sees A=candidate_1, B=candidate_2.
    GT ranking uses the original letters (letter1, letter2).

    Examples:
        pred_ab="A>B", letter1="B", letter2="C" → "B>C"
        pred_ab="A<B", letter1="B", letter2="C" → "C>B"
        pred_ab="A=B", letter1="B", letter2="C" → "B=C"
    """
    if pred_ab is None:
        return None
    if pred_ab == "A>B":
        return f"{letter1}>{letter2}"
    if pred_ab == "A<B":
        return f"{letter2}>{letter1}"
    if pred_ab == "A=B":
        return f"{letter1}={letter2}"
    return None


# ── Model loading ─────────────────────────────────────────────────────────────

def load_davei_model(device: torch.device, rank: int):
    from transformers import AutoProcessor
    from model.qwen35_vjepa_fusion import Qwen35FusionModel, FusionModelConfig

    print(f"[Rank {rank}] Loading DaVEI processor ...")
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
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    print(f"[Rank {rank}] Loading Qwen3.5 processor ...")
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


# ── Generation functions ──────────────────────────────────────────────────────

def generate_davei(
    model,
    processor,
    vjepa_preprocessor,
    image_patch_size: int,
    source_pil: Image.Image,
    candidate1_pil: Image.Image,
    candidate2_pil: Image.Image,
    instruction: str,
    device: torch.device,
    encoder_tokens_per_image: int = 576,
    encoder_grid: Optional[list] = None,
) -> str:
    """Generate comparison answer with DaVEI model (encoder-agnostic).

    Returns the decoded output string.
    """
    from dataset.pair_collator import PairCollator

    user_prompt = build_user_prompt(instruction)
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
    collator_input = [{
        "task_type":   "pair_caption",
        "image_paths": ["source", "candidate_a", "candidate_b"],
        "is_pair":     True,
        "prompt":      f"<image><image><image>{user_prompt}",
        "target":      "",
        "pil_images":  [source_pil, candidate1_pil, candidate2_pil],
    }]
    batch = collator(collator_input)
    batch_device = {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=batch_device["input_ids"],
            attention_mask=batch_device["attention_mask"],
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
        )

    input_len = batch_device["input_ids"].shape[1]
    new_tokens = generated_ids[0][input_len:]
    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True)


def generate_qwen35(
    model,
    processor,
    image_patch_size: int,
    source_pil: Image.Image,
    candidate1_pil: Image.Image,
    candidate2_pil: Image.Image,
    instruction: str,
    device: torch.device,
) -> str:
    """Generate comparison answer with plain Qwen3.5 model.

    Returns the decoded output string.
    """
    from dataset.data_utils import get_image_info, replace_image_tokens
    from constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

    user_prompt = build_user_prompt(instruction)
    # Disable thinking for clean short output
    gen_prompt = "<think>\n\n</think>\n\n"

    system_turn = (
        f"{DEFAULT_IM_START_TOKEN}system\n"
        f"{SYSTEM_PROMPT.strip()}"
        f"{DEFAULT_IM_END_TOKEN}\n"
    )
    qwen_user = replace_image_tokens(f"<image><image><image>{user_prompt}")
    full_text = (
        f"{system_turn}"
        f"{DEFAULT_IM_START_TOKEN}user\n"
        f"{qwen_user}"
        f"{DEFAULT_IM_END_TOKEN}\n"
        f"{DEFAULT_IM_START_TOKEN}assistant\n"
        f"{gen_prompt}"
    )

    img_source     = get_image_info(source_pil,     IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
    img_candidate1 = get_image_info(candidate1_pil, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
    img_candidate2 = get_image_info(candidate2_pil, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)

    inputs = processor(
        text=[full_text],
        images=[img_source, img_candidate1, img_candidate2],
        padding=False,
        do_resize=False,
        return_tensors="pt",
    )
    inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = generated_ids[0][input_len:]
    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True)


# ── Worker ────────────────────────────────────────────────────────────────────

def scoring_worker(
    rank: int,
    world_size: int,
    tasks: List[dict],
    output_dir: str,
) -> None:
    """One GPU worker: generate answers for all assigned pairs and save results."""
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    print(f"[Rank {rank}] GPU: {torch.cuda.get_device_name(rank)}  eval_mode={EVAL_MODE}")

    # Shard tasks
    total     = len(tasks)
    floor     = total // world_size
    remainder = total % world_size
    start = rank * floor + min(rank, remainder)
    end   = start + floor + (1 if rank < remainder else 0)
    my_tasks = tasks[start:end]

    print(f"[Rank {rank}] Assigned {len(my_tasks)} pairs")
    if not my_tasks:
        return

    from dataset.data_utils import get_qwen_multimodal_settings
    _, image_patch_size, _ = get_qwen_multimodal_settings(QWEN_MODEL_PATH)

    if EVAL_MODE == "davei":
        model, processor = load_davei_model(device, rank)
        vjepa_preprocessor = model.encoder.get_preprocessor()
        enc_tokens_per_image = model.encoder.tokens_per_image
        enc_grid = [1, model.encoder.grid_h, model.encoder.grid_w]
        print(
            f"[Rank {rank}] Encoder geometry: "
            f"tokens_per_image={enc_tokens_per_image}, grid={enc_grid}"
        )
    else:
        model, processor = load_qwen35_model(device, rank)
        vjepa_preprocessor = None
        enc_tokens_per_image = 576
        enc_grid = [1, 24, 24]

    results = []
    for task in tqdm(my_tasks, desc=f"[Rank {rank}] Generating ({EVAL_MODE})", unit="pair"):
        idx         = task["index"]
        instruction = task["instruction"]
        ranking     = task["ranking"]       # GT ranking, e.g. "B>C"
        comp_type   = task["comparison_type"]
        letter1     = task["letter1"]       # candidate_1 letter
        letter2     = task["letter2"]       # candidate_2 letter

        try:
            source_pil     = bytes_to_pil(task["source_image_bytes"])
            candidate1_pil = bytes_to_pil(task["candidate_1_bytes"])
            candidate2_pil = bytes_to_pil(task["candidate_2_bytes"])
        except Exception as e:
            print(f"[Rank {rank}] Sample {idx} image decode failed: {e}")
            results.append({
                "index":           idx,
                "row_id":          task["row_id"],
                "split":           task["split"],
                "instruction":     instruction,
                "ranking":         ranking,
                "comparison_type": comp_type,
                "letter1":         letter1,
                "letter2":         letter2,
                "raw_output":      None,
                "pred_ab":         None,
                "pred_ranking":    None,
                "correct":         False,
                "error":           str(e),
            })
            continue

        # Generate answer
        try:
            if EVAL_MODE == "davei":
                raw_output = generate_davei(
                    model, processor, vjepa_preprocessor, image_patch_size,
                    source_pil, candidate1_pil, candidate2_pil,
                    instruction, device,
                    encoder_tokens_per_image=enc_tokens_per_image,
                    encoder_grid=enc_grid,
                )
            else:
                raw_output = generate_qwen35(
                    model, processor, image_patch_size,
                    source_pil, candidate1_pil, candidate2_pil,
                    instruction, device,
                )
        except Exception as e:
            print(f"[Rank {rank}] Sample {idx} generation failed: {e}")
            raw_output = None

        # Parse output: A>B / A=B / A<B (A=candidate_1, B=candidate_2)
        pred_ab = parse_output(raw_output) if raw_output is not None else None

        # Remap to original letter labels to match GT format
        pred_ranking = remap_prediction(pred_ab, letter1, letter2)
        correct = (pred_ranking == ranking) if pred_ranking is not None else False

        results.append({
            "index":           idx,
            "row_id":          task["row_id"],
            "split":           task["split"],
            "instruction":     instruction,
            "ranking":         ranking,
            "comparison_type": comp_type,
            "letter1":         letter1,
            "letter2":         letter2,
            "model_1":         task["model_1"],
            "model_2":         task["model_2"],
            "gt_score_1":      task["gt_score_1"],
            "gt_score_2":      task["gt_score_2"],
            "raw_output":      raw_output,
            "pred_ab":         pred_ab,
            "pred_ranking":    pred_ranking,
            "correct":         correct,
        })

    # Save per-rank results
    rank_dir = os.path.join(output_dir, "rank_results")
    os.makedirs(rank_dir, exist_ok=True)
    out_path = os.path.join(rank_dir, f"results_rank_{rank}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[Rank {rank}] Done {len(results)} items → {out_path}")


# ── Main scoring orchestration ────────────────────────────────────────────────

def run_scoring(samples: List[dict], output_dir: str) -> List[dict]:
    """Run generation across all GPUs with resume support."""
    rank_dir    = os.path.join(output_dir, "rank_results")
    merged_path = os.path.join(output_dir, f"all_results_{EVAL_MODE}.json")
    os.makedirs(rank_dir, exist_ok=True)

    # Resume: load already-completed results
    cached: Dict[int, dict] = {}
    if os.path.exists(merged_path):
        with open(merged_path, "r", encoding="utf-8") as f:
            for entry in json.load(f):
                cached[entry["index"]] = entry
        print(f"[Scoring] Loaded {len(cached)} cached results")

    # Build task list (skip cached)
    tasks = [s for s in samples if s["index"] not in cached]
    print(f"[Scoring] Pending: {len(tasks)} pairs  (cached/skipped: {len(cached)})")

    if tasks:
        n_gpus = min(NUM_GPUS, len(tasks))
        if n_gpus == 1:
            scoring_worker(0, 1, tasks, output_dir)
        else:
            try:
                set_start_method("spawn")
            except RuntimeError:
                pass

            procs = []
            for rank in range(n_gpus):
                p = Process(
                    target=scoring_worker,
                    args=(rank, n_gpus, tasks, output_dir),
                )
                p.start()
                procs.append(p)

            for p in procs:
                p.join()
                if p.exitcode != 0:
                    print(f"[Warning] Process {p.pid} exited abnormally with code {p.exitcode}")

        # Collect new results from per-rank files
        new_results: Dict[int, dict] = {}
        for rank in range(n_gpus):
            rank_file = os.path.join(rank_dir, f"results_rank_{rank}.json")
            if os.path.exists(rank_file):
                with open(rank_file, "r", encoding="utf-8") as f:
                    for entry in json.load(f):
                        new_results[entry["index"]] = entry
            else:
                print(f"[Warning] Not found: {rank_file}")

        print(f"[Scoring] Added {len(new_results)} new results")
        cached.update(new_results)
    else:
        print("[Scoring] All samples complete, no re-run needed.")

    # Save merged results
    all_results = sorted(cached.values(), key=lambda x: x["index"])
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"[Scoring] Merge complete, {len(all_results)} items → {merged_path}")
    return all_results


# ── Metrics computation ───────────────────────────────────────────────────────

def compute_metrics(results: List[dict]) -> dict:
    """Compute pairwise accuracy per split and overall.

    Same logic as eval_editreward.py:
    - 2pair: each row is its own group (size 1).
    - 3pair: group = all 3 comparisons from the same original sample.
    - 4pair: group = all 6 comparisons from the same original sample.
    """
    split_individual: Dict[str, Dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    split_groups: Dict[str, Dict[str, List[bool]]] = defaultdict(lambda: defaultdict(list))

    # Track parse failures
    parse_fail = 0

    for r in results:
        if r.get("pred_ranking") is None:
            parse_fail += 1
            continue
        split   = r["split"]
        correct = r["correct"]

        split_individual[split]["total"]   += 1
        split_individual[split]["correct"] += int(correct)

        row_id = r.get("row_id", "")
        if split == "2pair":
            group_id = row_id
        else:
            group_id = row_id.rsplit("_", 1)[0] if "_" in row_id else row_id
        split_groups[split][group_id].append(correct)

    if parse_fail:
        print(f"[Metrics] Warning: {parse_fail} samples failed to parse (pred_ranking=None), skipped")

    metrics: dict = {}
    total_correct        = 0
    total_count          = 0
    total_correct_groups = 0
    total_groups_all     = 0

    for split in _ALL_SPLITS:
        if split not in split_individual:
            continue

        ind = split_individual[split]
        ind_acc = ind["correct"] / ind["total"] * 100 if ind["total"] > 0 else 0.0

        if split == "2pair":
            expected_per_group = 1
        elif split == "3pair":
            expected_per_group = 3
        else:
            expected_per_group = 6

        groups = split_groups[split]
        correct_groups = sum(
            1 for votes in groups.values()
            if len(votes) == expected_per_group and all(votes)
        )
        total_groups = len(groups)
        group_acc = correct_groups / total_groups * 100 if total_groups > 0 else 0.0

        metrics[split] = {
            "individual_accuracy": ind_acc,
            "correct":             ind["correct"],
            "total":               ind["total"],
            "group_accuracy":      group_acc,
            "correct_groups":      correct_groups,
            "total_groups":        total_groups,
        }

        total_correct        += ind["correct"]
        total_count          += ind["total"]
        total_correct_groups += correct_groups
        total_groups_all     += total_groups

    overall_acc       = total_correct        / total_count        * 100 if total_count        > 0 else 0.0
    overall_group_acc = total_correct_groups / total_groups_all   * 100 if total_groups_all   > 0 else 0.0
    metrics["overall"] = {
        "individual_accuracy": overall_acc,
        "correct":             total_correct,
        "total":               total_count,
        "group_accuracy":      overall_group_acc,
        "correct_groups":      total_correct_groups,
        "total_groups":        total_groups_all,
        "parse_failures":      parse_fail,
    }

    return metrics


def print_metrics(metrics: dict, eval_mode: str) -> None:
    print()
    print("=" * 70)
    print(f"EditReward-Bench Results (Generative)  [{eval_mode}]")
    print("=" * 70)
    print(f"{'Split':<10} {'Indiv. Acc':>12} {'Correct':>9} {'Total':>9}  {'Group Acc':>10} {'Grp OK':>7} {'Groups':>7}")
    print("-" * 70)
    for split in _ALL_SPLITS:
        if split not in metrics:
            continue
        m = metrics[split]
        print(
            f"{split:<10} {m['individual_accuracy']:>11.2f}%"
            f" {m['correct']:>9} {m['total']:>9}"
            f"  {m['group_accuracy']:>9.2f}%"
            f" {m['correct_groups']:>7} {m['total_groups']:>7}"
        )
    print("-" * 70)
    m = metrics.get("overall", {})
    print(
        f"{'Overall':<10} {m.get('individual_accuracy', 0):>11.2f}%"
        f" {m.get('correct', 0):>9} {m.get('total', 0):>9}"
        f"  {m.get('group_accuracy', 0):>9.2f}%"
        f" {m.get('correct_groups', 0):>7} {m.get('total_groups', 0):>7}"
    )
    if m.get("parse_failures", 0):
        print(f"  (parse failures: {m['parse_failures']})")
    print("=" * 70)
    print()


# ── Output distribution analysis ──────────────────────────────────────────────

def print_output_analysis(results: List[dict]) -> None:
    """Print distribution of raw outputs and parsed predictions."""
    pred_counts: Dict[str, int] = defaultdict(int)
    parse_fail = 0
    for r in results:
        pred = r.get("pred_ab")
        if pred is None:
            parse_fail += 1
            pred_counts["(parse fail)"] += 1
        else:
            pred_counts[pred] += 1

    total = len(results)
    print("\n[Analysis] Predicted answer distribution (A/B labels):")
    for k in sorted(pred_counts):
        cnt = pred_counts[k]
        print(f"  {k:<15} {cnt:>6}  ({cnt/total*100:.1f}%)")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"[Config] EVAL_MODE={EVAL_MODE}  SPLITS={SPLITS}")
    print(f"[Config] NUM_GPUS={NUM_GPUS}  MAX_NEW_TOKENS={MAX_NEW_TOKENS}  OUTPUT_DIR={OUTPUT_DIR}")
    print(f"[Config] QWEN_MODEL_PATH={QWEN_MODEL_PATH}")
    if EVAL_MODE == "davei":
        print(f"[Config] ENCODER_TYPE={ENCODER_TYPE}")
        print(f"[Config] ENCODER_CKPT_PATH={ENCODER_CKPT_PATH}")
        print(f"[Config] PROJECTOR_CKPT_DIR={PROJECTOR_CKPT_DIR or '(random init)'}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────────
    print("\n[Stage 1] Loading EditReward-Bench data ...")
    samples = load_all_samples(EDITREWARD_DATA_DIR, SPLITS)

    if MAX_SAMPLES > 0:
        samples = samples[:MAX_SAMPLES]
        print(f"[Config] MAX_SAMPLES={MAX_SAMPLES}, truncated to {len(samples)} samples")

    # ── Generation ─────────────────────────────────────────────────────────────
    if SKIP_SCORING:
        merged_path = os.path.join(OUTPUT_DIR, f"all_results_{EVAL_MODE}.json")
        if os.path.exists(merged_path):
            print(f"\n[Stage 2] SKIP_SCORING=1, loading existing results from {merged_path}")
            with open(merged_path, "r", encoding="utf-8") as f:
                all_results = json.load(f)
        else:
            print(f"[Error] SKIP_SCORING=1 but {merged_path} not found; please run scoring first.")
            sys.exit(1)
    else:
        print(f"\n[Stage 2] Starting generation ({EVAL_MODE}) ...")
        all_results = run_scoring(samples, OUTPUT_DIR)

    # ── Compute metrics ────────────────────────────────────────────────────────
    print("\n[Stage 3] Computing metrics ...")
    metrics = compute_metrics(all_results)
    print_metrics(metrics, EVAL_MODE)
    print_output_analysis(all_results)

    # Save metrics
    metrics_path = os.path.join(OUTPUT_DIR, f"metrics_{EVAL_MODE}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "eval_mode":      EVAL_MODE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "splits":         SPLITS,
            "metrics":        metrics,
        }, f, ensure_ascii=False, indent=2)
    print(f"[Stage 3] Metrics saved → {metrics_path}")


if __name__ == "__main__":
    main()
