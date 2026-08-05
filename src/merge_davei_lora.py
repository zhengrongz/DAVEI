"""
merge_davei_lora.py: Merge DaVEI LoRA adapter into the Qwen3.5 base model.

After DaVEI training with --lora_enable True, the output directory contains:
  - adapter_model.safetensors  (or adapter_model.bin)  — LoRA weights (Qwen3.5-only)
  - adapter_config.json        — PEFT config pointing to the original Qwen3.5 base
  - projector.pt               — PairProjector weights (independent of the VLM)
  - tokenizer.json / ...       — processor files

This script:
  1. Loads the original Qwen3.5 base model (from adapter_config.json or --model-base).
  2. Wraps it with PeftModel using the saved LoRA adapter.
  3. Calls merge_and_unload() to bake the LoRA deltas into the base weights.
  4. Saves the merged model as a standard Qwen3.5 checkpoint (loadable with
     AutoModelForCausalLM / Qwen3_5ForConditionalGeneration without any PEFT code).
  5. Copies projector.pt to the output directory so DaVEI inference can still
     load the projector alongside the merged VLM.

Usage:
    python src/merge_davei_lora.py \\
        --lora-path  output/davei_run/lora_adapter \\
        --model-base /path/to/Qwen3.5-9B \\
        --save-path  output/davei_run/merged_qwen35

    # If lora-path already contains adapter_config.json with the correct
    # base_model_name_or_path, --model-base can be omitted.

    # To also copy projector.pt from the training output dir:
    python src/merge_davei_lora.py \\
        --lora-path  output/davei_run/lora_adapter \\
        --model-base /path/to/Qwen3.5-9B \\
        --save-path  output/davei_run/merged_qwen35 \\
        --projector-path output/davei_run/projector.pt
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_model_base(lora_path: str, model_base: str | None) -> str:
    """Return the base model path, preferring the CLI arg over adapter_config.json."""
    if model_base:
        return model_base
    cfg_path = os.path.join(lora_path, "adapter_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        base = cfg.get("base_model_name_or_path", "")
        if base:
            print(f"[merge_davei_lora] Using base model from adapter_config.json: {base}")
            return base
    raise ValueError(
        "--model-base is required when adapter_config.json does not contain "
        "base_model_name_or_path."
    )


def _is_lora_dir(path: str) -> bool:
    p = Path(path)
    return (p / "adapter_config.json").exists() and (
        (p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists()
    )


# ---------------------------------------------------------------------------
# Main merge logic
# ---------------------------------------------------------------------------

def merge_davei_lora(args: argparse.Namespace) -> None:
    lora_path  = args.lora_path
    save_path  = args.save_path
    dtype_str  = args.dtype

    # ── Resolve base model path ───────────────────────────────────────────
    model_base = _resolve_model_base(lora_path, args.model_base)

    if not _is_lora_dir(lora_path):
        raise FileNotFoundError(
            f"No LoRA adapter files found in {lora_path}. "
            "Expected adapter_config.json + adapter_model.safetensors (or .bin)."
        )

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

    os.makedirs(save_path, exist_ok=True)

    # ── Step 1: Load base Qwen3.5 model ──────────────────────────────────
    print(f"[merge_davei_lora] Loading base model from {model_base} ...")
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_base,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    base_model.config.use_cache = True  # re-enable for inference

    # ── Step 2: Load LoRA adapter ─────────────────────────────────────────
    print(f"[merge_davei_lora] Loading LoRA adapter from {lora_path} ...")
    model = PeftModel.from_pretrained(
        base_model,
        lora_path,
        torch_dtype=torch_dtype,
    )

    # ── Step 3: Merge LoRA deltas into base weights ───────────────────────
    print("[merge_davei_lora] Merging LoRA weights into base model ...")
    model = model.merge_and_unload()
    print("[merge_davei_lora] Merge complete.")

    # ── Step 4: Save merged model ─────────────────────────────────────────
    print(f"[merge_davei_lora] Saving merged Qwen3.5 model to {save_path} ...")
    model.save_pretrained(
        save_path,
        safe_serialization=not args.no_safe_serialization,
        max_shard_size=args.max_shard_size,
    )

    # ── Step 5: Save processor (tokenizer + image processor) ─────────────
    # Try the lora_path first (processor files are saved there by train_diff.py),
    # then fall back to the base model directory.
    processor_src = lora_path
    if not (Path(processor_src) / "tokenizer.json").exists():
        processor_src = model_base
    print(f"[merge_davei_lora] Saving processor from {processor_src} ...")
    processor = AutoProcessor.from_pretrained(processor_src)
    processor.save_pretrained(save_path)

    # ── Step 6: Copy projector.pt (optional) ─────────────────────────────
    projector_src = args.projector_path
    if projector_src is None:
        # Auto-detect: look one level up from lora_path (training output dir)
        candidate = os.path.join(os.path.dirname(lora_path), "projector.pt")
        if os.path.exists(candidate):
            projector_src = candidate
            print(f"[merge_davei_lora] Auto-detected projector at {projector_src}")

    if projector_src and os.path.exists(projector_src):
        dst = os.path.join(save_path, "projector.pt")
        shutil.copy2(projector_src, dst)
        print(f"[merge_davei_lora] Copied projector.pt → {dst}")
    else:
        print(
            "[merge_davei_lora] projector.pt not found / not specified. "
            "The merged VLM can be used standalone; DaVEI inference will need "
            "projector.pt separately."
        )

    print(
        f"\n[merge_davei_lora] Done.\n"
        f"  Merged Qwen3.5 model : {save_path}\n"
        f"  Load with            : Qwen3_5ForConditionalGeneration.from_pretrained('{save_path}')\n"
        f"  Or via vLLM          : vllm serve {save_path}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge DaVEI LoRA adapter into Qwen3.5 base model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--lora-path",
        required=True,
        help=(
            "Path to the LoRA adapter directory produced by train_diff.py. "
            "For checkpoint saves this is output_dir/checkpoint-N/lora_adapter; "
            "for the final save it is output_dir directly."
        ),
    )
    parser.add_argument(
        "--model-base",
        default=None,
        help=(
            "Path to the original Qwen3.5 base model. "
            "If omitted, read from adapter_config.json::base_model_name_or_path."
        ),
    )
    parser.add_argument(
        "--save-path",
        required=True,
        help="Directory to save the merged Qwen3.5 model.",
    )
    parser.add_argument(
        "--projector-path",
        default=None,
        help=(
            "Path to projector.pt to copy into --save-path. "
            "If omitted, auto-detected one level above --lora-path."
        ),
    )
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Compute dtype for loading and saving the model.",
    )
    parser.add_argument(
        "--no-safe-serialization",
        action="store_true",
        help="Save as .bin instead of .safetensors.",
    )
    parser.add_argument(
        "--max-shard-size",
        default="5GB",
        help="Maximum shard size for save_pretrained (e.g. '5GB', '2GB').",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    merge_davei_lora(args)
