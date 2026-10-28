"""
eval_libero_verifier_gen.py
===========================
LIBERO(-plus) verifier evaluation via **generative pairwise tournament** selection.

For each eval sample (a group of N trajectories from N different sampling seeds,
all starting from the same initial scene), we run a Best-of-N selection by
pairwise comparison, analogous to editreward's generative comparison:

    Input : raw(initial) image + candidate_A(final) + candidate_B(final) + instruction
    Output: "A>B" / "A=B" / "A<B"  (which final scene better completes the task)

Tournament
----------
    winner = trajectory[0]
    for cand in trajectory[1..N-1]:
        cmp = model(raw, winner.final, cand.final, instruction)   # A=winner, B=cand
        if cmp == "A<B":  winner = cand          # B better
        elif cmp == "A=B": winner = random.choice([winner, cand])  # tie -> random keep
        # else A>B: keep winner
    selected = winner

The success rate of `selected` trajectories is compared against
Oracle / Random / First-seed baselines.

Usage
-----
    EVAL_MODE=davei RUN_DIR=/path/to/rollout_run \
        bash eval/downstream/libero_verifier/run_eval_gen.sh
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import defaultdict
from multiprocessing import Process, set_start_method
from typing import Dict, List, Optional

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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from data_loader import load_verifier_samples, load_category_map, CATEGORY_ORDER  # noqa: E402

# ── Config ─────────────────────────────────────────────────────────────────────

RUN_DIR = os.environ.get(
    "RUN_DIR",
    "path/to/ImageWAM/evaluate_results/libero_omnigen2/model/20260702_012225",
)
CAMERA = os.environ.get("CAMERA", "image")

QWEN_MODEL_PATH = os.environ.get(
    "QWEN_MODEL_PATH",
    "Qwen/Qwen3.5-9B",
)

# Encoder config — new ENCODER_* vars, with fallback to legacy VJEPA_* vars
ENCODER_TYPE     = os.environ.get("ENCODER_TYPE",     os.environ.get("VJEPA_TYPE",     "vjepa"))
ENCODER_HUB_DIR  = os.environ.get("ENCODER_HUB_DIR",  os.environ.get("VJEPA_HUB_DIR",
    "path/to/vjepa2.1-vitl-fpc-384"))
ENCODER_CKPT_PATH = os.environ.get("ENCODER_CKPT_PATH", os.environ.get("VJEPA_CKPT_PATH",
    "path/to/vjepa2_1_vitl_dist_vitG_384.pt"))
ENCODER_STAGE_IDX = int(os.environ.get("ENCODER_STAGE_IDX", os.environ.get("VJEPA_STAGE_IDX", "24")))
PROJECTOR_CKPT_DIR = os.environ.get("PROJECTOR_CKPT_DIR", "")
PROJECTOR_IN_DIM   = int(os.environ.get("PROJECTOR_IN_DIM",  "0"))
PROJECTOR_OUT_DIM  = int(os.environ.get("PROJECTOR_OUT_DIM", "4096"))
PROJECTOR_HIDDEN   = int(os.environ.get("PROJECTOR_HIDDEN",  "4096"))

EVAL_MODE = os.environ.get("EVAL_MODE", "davei")

_suites_env = os.environ.get("SUITES", "")
SUITES = [s.strip() for s in _suites_env.split(",") if s.strip()] or None

NUM_GPUS         = int(os.environ.get("NUM_GPUS", str(torch.cuda.device_count() or 1)))
IMAGE_MAX_PIXELS = int(os.environ.get("IMAGE_MAX_PIXELS", "2048000"))
IMAGE_MIN_PIXELS = int(os.environ.get("IMAGE_MIN_PIXELS", "262144"))

MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "16"))
MAX_GROUPS     = int(os.environ.get("MAX_GROUPS", "0"))  # 0 = all groups
SKIP_SCORING   = os.environ.get("SKIP_SCORING", "0") == "1"
TIE_SEED       = int(os.environ.get("TIE_SEED", "0"))    # RNG seed for tie-breaking

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    "eval/downstream/libero_verifier/results_gen",
)


# ── Prompt (pairwise comparison of two final scenes) ──────────────────────────

SYSTEM_PROMPT = (
    "You are a robot manipulation task evaluator. "
    "You will be given three images and a task instruction. "
    "The first image is the initial scene. "
    "Image A is the second image and image B is the third image — "
    "they are two different final scenes produced by the robot from the same "
    "initial scene. "
    "Your task is to compare which final scene better completes the given "
    "instruction. "
    "Answer with only 'A>B' if A is better, 'A=B' if they are equally good, "
    "or 'A<B' if B is better."
)


def build_user_prompt(instruction: str) -> str:
    return (
        f"Task instruction: {instruction}\n\n"
        "The first image is the initial scene. "
        "Image A is the second image and image B is the third image — "
        "two different final scenes after the robot acted. "
        "Which final scene better completes the instruction above? "
        "Answer A>B, A=B, or A<B."
    )


# ── Output parsing ────────────────────────────────────────────────────────────

def parse_output(text: Optional[str]) -> Optional[str]:
    """Parse model output into 'A>B' / 'A=B' / 'A<B'. Returns None if unparseable."""
    if not text:
        return None
    text = text.strip()
    m = re.search(r"\b(A\s*[><=]\s*B|B\s*>\s*A)\b", text, re.IGNORECASE)
    if m:
        raw = m.group(0).upper().replace(" ", "")
        if "A>B" in raw:
            return "A>B"
        if "A=B" in raw:
            return "A=B"
        if "A<B" in raw or "B>A" in raw:
            return "A<B"
    m = re.search(r"\b([AB])\s+is\s+better\b", text, re.IGNORECASE)
    if m:
        return "A>B" if m.group(1).upper() == "A" else "A<B"
    if re.search(r"\b(equal|tie|tied|same|equivalent|both)\b", text, re.IGNORECASE):
        return "A=B"
    return None


# ── Model loading ─────────────────────────────────────────────────────────────

def load_davei_model(device: torch.device, rank: int):
    from transformers import AutoProcessor
    from model.qwen35_vjepa_fusion import Qwen35FusionModel, FusionModelConfig

    print(f"[Rank {rank}] load DaVEI processor ...")
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_PATH)
    processor.tokenizer.padding_side = "left"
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
        print(f"[Rank {rank}] load projector: {PROJECTOR_CKPT_DIR}")
        model.load_projector(PROJECTOR_CKPT_DIR)
    else:
        print(f"[Rank {rank}] WARNING: no projector checkpoint, using random init")
    return model, processor


def load_qwen35_model(device: torch.device, rank: int):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    print(f"[Rank {rank}] load Qwen3.5 processor ...")
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_PATH)
    processor.tokenizer.padding_side = "left"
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


# ── Single pairwise comparison (3 images) ─────────────────────────────────────

def compare_davei(model, processor, encoder_preprocessor, image_patch_size,
                   encoder_tokens_per_image, encoder_grid,
                   raw_pil, final_a_pil, final_b_pil, instruction, device) -> str:
    from dataset.pair_collator import PairCollator
    user_prompt = build_user_prompt(instruction)
    collator = PairCollator(
        processor=processor,
        vjepa_preprocessor=encoder_preprocessor,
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
        "image_paths": ["raw", "final_a", "final_b"],
        "is_pair":     True,
        "prompt":      f"<image><image><image>{user_prompt}",
        "target":      "",
        "pil_images":  [raw_pil, final_a_pil, final_b_pil],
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


def compare_qwen35(model, processor, image_patch_size,
                   raw_pil, final_a_pil, final_b_pil, instruction, device) -> str:
    from dataset.data_utils import get_image_info, replace_image_tokens
    from constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

    user_prompt = build_user_prompt(instruction)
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
    img_raw     = get_image_info(raw_pil,     IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
    img_final_a = get_image_info(final_a_pil, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
    img_final_b = get_image_info(final_b_pil, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size)
    inputs = processor(
        text=[full_text],
        images=[img_raw, img_final_a, img_final_b],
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


# ── Worker: per-group tournament ──────────────────────────────────────────────

def scoring_worker(rank: int, world_size: int, groups: List[dict], output_dir: str) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    print(f"[Rank {rank}] GPU: {torch.cuda.get_device_name(rank)}  eval_mode={EVAL_MODE}")

    total = len(groups)
    floor = total // world_size
    rem   = total % world_size
    start = rank * floor + min(rank, rem)
    end   = start + floor + (1 if rank < rem else 0)
    my_groups = groups[start:end]
    print(f"[Rank {rank}] assigned {len(my_groups)} groups")
    if not my_groups:
        return

    from dataset.data_utils import get_qwen_multimodal_settings
    _, image_patch_size, _ = get_qwen_multimodal_settings(QWEN_MODEL_PATH)

    if EVAL_MODE == "davei":
        model, processor = load_davei_model(device, rank)
        encoder_preprocessor = model.encoder.get_preprocessor()
        encoder_tokens_per_image = model.encoder.tokens_per_image
        encoder_grid = [1, model.encoder.grid_h, model.encoder.grid_w]
    else:
        model, processor = load_qwen35_model(device, rank)
        encoder_preprocessor = None
        encoder_tokens_per_image = 576
        encoder_grid = [1, 24, 24]

    rng = random.Random(TIE_SEED + rank)

    # image cache within a group
    def _load(path):
        return Image.open(path).convert("RGB")

    results = []
    for grp in tqdm(my_groups, desc=f"[Rank {rank}] tournament({EVAL_MODE})", unit="grp"):
        gid = grp["group_id"]
        trajs = grp["trajectories"]  # sorted by seed
        instruction = grp["instruction"]
        # raw image: use the first trajectory's init frame (same initial scene)
        try:
            raw_pil = _load(trajs[0]["init_image_path"])
            finals = [_load(t["final_image_path"]) for t in trajs]
        except Exception as e:
            print(f"[Rank {rank}] group {gid} image load failed: {e}")
            results.append({"group_id": gid, "suite": grp["suite"], "task_id": grp["task_id"],
                            "instruction": instruction, "error": str(e),
                            "selected_seed": None, "selected_success": None,
                            "gt_successes": [t["gt_success"] for t in trajs],
                            "seeds": [t["seed"] for t in trajs], "comparisons": []})
            continue

        winner_idx = 0
        comparisons = []
        for cand_idx in range(1, len(trajs)):
            try:
                if EVAL_MODE == "davei":
                    raw_out = compare_davei(model, processor, encoder_preprocessor, image_patch_size,
                                             encoder_tokens_per_image, encoder_grid,
                                             raw_pil, finals[winner_idx], finals[cand_idx], instruction, device)
                else:
                    raw_out = compare_qwen35(model, processor, image_patch_size,
                                             raw_pil, finals[winner_idx], finals[cand_idx], instruction, device)
            except Exception as e:
                print(f"[Rank {rank}] group {gid} cmp failed: {e}")
                raw_out = None
            pred = parse_output(raw_out)
            # A = current winner, B = candidate
            if pred == "A<B":
                new_winner = cand_idx
            elif pred == "A=B":
                new_winner = rng.choice([winner_idx, cand_idx])
            elif pred == "A>B":
                new_winner = winner_idx
            else:
                # unparseable -> keep current winner (conservative)
                new_winner = winner_idx
            comparisons.append({
                "winner_before": trajs[winner_idx]["seed"],
                "candidate": trajs[cand_idx]["seed"],
                "raw_output": raw_out,
                "pred": pred,
                "winner_after": trajs[new_winner]["seed"],
            })
            winner_idx = new_winner

        sel = trajs[winner_idx]
        results.append({
            "group_id": gid,
            "suite": grp["suite"],
            "task_id": grp["task_id"],
            "instruction": instruction,
            "seeds": [t["seed"] for t in trajs],
            "gt_successes": [t["gt_success"] for t in trajs],
            "selected_seed": sel["seed"],
            "selected_success": bool(sel["gt_success"]),
            "comparisons": comparisons,
        })

    rank_dir = os.path.join(output_dir, "rank_results")
    os.makedirs(rank_dir, exist_ok=True)
    out_path = os.path.join(rank_dir, f"results_rank_{rank}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[Rank {rank}] done {len(results)} groups -> {out_path}")


# ── Build groups from flat samples ────────────────────────────────────────────

def build_groups(samples: List[dict]) -> List[dict]:
    by_group: Dict[str, List[dict]] = defaultdict(list)
    for s in samples:
        by_group[s["group_id"]].append(s)
    groups = []
    for gid, items in by_group.items():
        items = sorted(items, key=lambda x: x["seed"])
        groups.append({
            "group_id": gid,
            "suite": items[0]["suite"],
            "task_id": items[0]["task_id"],
            "instruction": items[0]["instruction"],
            "trajectories": items,
        })
    groups.sort(key=lambda g: (g["suite"], g["task_id"]))
    return groups


# ── Orchestration ─────────────────────────────────────────────────────────────

def run_scoring(groups: List[dict], output_dir: str) -> List[dict]:
    rank_dir = os.path.join(output_dir, "rank_results")
    merged_path = os.path.join(output_dir, f"all_results_{EVAL_MODE}.json")
    os.makedirs(rank_dir, exist_ok=True)

    cached: Dict[str, dict] = {}
    if os.path.exists(merged_path):
        with open(merged_path) as f:
            for e in json.load(f):
                cached[e["group_id"]] = e
        print(f"[Scoring] loaded {len(cached)} cached groups")

    todo = [g for g in groups if g["group_id"] not in cached]
    print(f"[Scoring] to run: {len(todo)} groups (cached skipped: {len(cached)})")

    if todo:
        n_gpus = min(NUM_GPUS, len(todo))
        if n_gpus == 1:
            scoring_worker(0, 1, todo, output_dir)
        else:
            try:
                set_start_method("spawn")
            except RuntimeError:
                pass
            procs = []
            for rank in range(n_gpus):
                p = Process(target=scoring_worker, args=(rank, n_gpus, todo, output_dir))
                p.start()
                procs.append(p)
            for p in procs:
                p.join()
                if p.exitcode != 0:
                    print(f"[warn] process {p.pid} exited with {p.exitcode}")
        for rank in range(n_gpus):
            rf = os.path.join(rank_dir, f"results_rank_{rank}.json")
            if os.path.exists(rf):
                with open(rf) as f:
                    for e in json.load(f):
                        cached[e["group_id"]] = e
    else:
        print("[Scoring] all cached, nothing to run.")

    all_results = sorted(cached.values(), key=lambda x: (x["suite"], x["task_id"]))
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"[Scoring] merged {len(all_results)} groups -> {merged_path}")
    return all_results


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(results: List[dict]) -> dict:
    n = 0
    verifier = oracle = first = 0
    random_exp = 0.0
    parse_fail = 0
    total_cmp = 0
    for r in results:
        if r.get("selected_success") is None:
            continue
        n += 1
        gts = r["gt_successes"]
        seeds = r["seeds"]
        verifier += int(bool(r["selected_success"]))
        oracle += int(any(gts))
        random_exp += sum(int(x) for x in gts) / len(gts)
        # first seed = smallest seed
        first_idx = min(range(len(seeds)), key=lambda i: seeds[i])
        first += int(bool(gts[first_idx]))
        for c in r.get("comparisons", []):
            total_cmp += 1
            if c.get("pred") is None:
                parse_fail += 1
    if n == 0:
        return {}
    return {
        "n_groups": n,
        "verifier": verifier / n * 100,
        "oracle": oracle / n * 100,
        "random": random_exp / n * 100,
        "first_seed": first / n * 100,
        "total_comparisons": total_cmp,
        "parse_failures": parse_fail,
    }


def print_metrics(m: dict) -> None:
    print("\n" + "=" * 64)
    print(f"LIBERO Verifier — Generative Pairwise Tournament  [{EVAL_MODE}]")
    print("=" * 64)
    if not m:
        print("  (no valid groups)")
        print("=" * 64 + "\n")
        return
    print(f"  n_groups   : {m['n_groups']}")
    print(f"  Verifier   : {m['verifier']:.2f}%   <-- tournament-selected success")
    print(f"  Oracle     : {m['oracle']:.2f}%   (upper bound)")
    print(f"  Random     : {m['random']:.2f}%   (lower bound)")
    print(f"  First-seed : {m['first_seed']:.2f}%")
    gap = m["oracle"] - m["random"]
    gain = m["verifier"] - m["random"]
    realized = gain / gap * 100 if gap > 0 else 0.0
    print(f"  Gain over random: {gain:+.2f}%  "
          f"(realized {realized:.1f}% of the {gap:.2f}% oracle-random gap)")
    print(f"  comparisons: {m['total_comparisons']}  parse_fail: {m['parse_failures']}")
    print("=" * 64 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"[Config] EVAL_MODE={EVAL_MODE}  CAMERA={CAMERA}  MAX_NEW_TOKENS={MAX_NEW_TOKENS}")
    print(f"[Config] RUN_DIR={RUN_DIR}")
    print(f"[Config] NUM_GPUS={NUM_GPUS}  OUTPUT_DIR={OUTPUT_DIR}  TIE_SEED={TIE_SEED}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n[Stage 1] load verifier samples ...")
    samples = load_verifier_samples(RUN_DIR, camera=CAMERA, suites=SUITES)
    groups = build_groups(samples)
    print(f"[Stage 1] built {len(groups)} groups (eval samples)")
    if MAX_GROUPS > 0:
        groups = groups[:MAX_GROUPS]
        print(f"[Config] MAX_GROUPS={MAX_GROUPS}, truncated to {len(groups)}")

    if SKIP_SCORING:
        merged_path = os.path.join(OUTPUT_DIR, f"all_results_{EVAL_MODE}.json")
        if not os.path.exists(merged_path):
            print(f"[error] SKIP_SCORING=1 but {merged_path} missing.")
            sys.exit(1)
        with open(merged_path) as f:
            all_results = json.load(f)
    else:
        print(f"\n[Stage 2] tournament ({EVAL_MODE}) ...")
        all_results = run_scoring(groups, OUTPUT_DIR)

    print("\n[Stage 3] metrics ...")
    m = compute_metrics(all_results)
    print_metrics(m)

    # Per perturbation-category breakdown
    cat_map = load_category_map()
    per_category = {}
    if cat_map is not None:
        for r in all_results:
            r["_category"] = cat_map.get((r.get("suite"), r.get("task_id")))
        print("\n" + "=" * 64)
        print("Per-perturbation-category breakdown (tournament)")
        print("=" * 64)
        header = f"{'Category':<12}{'#Grp':>7}{'Verifier%':>11}{'Oracle%':>9}{'Random%':>9}{'First%':>8}"
        print(header)
        for cat in CATEGORY_ORDER:
            subset = [r for r in all_results if r.get("_category") == cat]
            if not subset:
                continue
            mc = compute_metrics(subset)
            per_category[cat] = mc
            if mc:
                print(f"{cat:<12}{mc['n_groups']:>7}{mc['verifier']:>11.2f}"
                      f"{mc['oracle']:>9.2f}{mc['random']:>9.2f}{mc['first_seed']:>8.2f}")
        print("=" * 64 + "\n")

    metrics_path = os.path.join(OUTPUT_DIR, f"metrics_{EVAL_MODE}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"eval_mode": EVAL_MODE, "camera": CAMERA, "max_new_tokens": MAX_NEW_TOKENS,
                   "run_dir": RUN_DIR, "tie_seed": TIE_SEED, "metrics": m,
                   "per_category": per_category},
                  f, ensure_ascii=False, indent=2)
    print(f"[Stage 3] metrics saved -> {metrics_path}")


if __name__ == "__main__":
    main()
