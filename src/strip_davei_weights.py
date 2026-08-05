"""
strip_davei_weights.py: Strip Qwen3.5 weights from an existing DaVEI merged checkpoint.

Background:
  The legacy train_diff.py with lora_enable=True saves the entire Qwen35VJEPAFusionModel
  (including the projector) via save_pretrained(), resulting in:
    - config.json with architectures = ["Qwen35VJEPAFusionModel"]
    - model.safetensors containing projector.* and other non-Qwen3.5 keys

  This script will:
    1. Read model.safetensors and filter out pure Qwen3.5 keys (model.* / lm_head.*)
    2. Save projector.* separately as projector.pt (skipped if already present)
    3. Copy config.json from the original Qwen3.5 base model (correct architectures)
    4. Save the clean weights as standard safetensors, loadable directly with
       Qwen3_5ForConditionalGeneration.from_pretrained()

Usage:
    conda run -n qwenvl python src/strip_davei_weights.py \\
        --merged-path  output/davei_vjepa_projector_lora_merged \\
        --model-base   /path/to/Qwen3.5-9B \\
        --save-path    output/davei_vjepa_projector_lora_stripped

    conda run -n qwenvl python src/strip_davei_weights.py \\
        --merged-path  output/davei_xxx_merged \\
        --model-base   /path/to/Qwen3.5-9B \\
        --inplace
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
_DAVEI_PREFIXES = ("projector.", "vjepa.", "assembler.")


def _is_qwen_key(key: str) -> bool:
    return not any(key.startswith(pfx) for pfx in _DAVEI_PREFIXES)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def strip_davei_weights(args: argparse.Namespace) -> None:
    merged_path = Path(args.merged_path)
    model_base  = Path(args.model_base)

    if args.inplace:
        save_path = merged_path
        print(f"[strip] --inplace: will overwrite in place: {merged_path}")
    else:
        save_path = Path(args.save_path)

    save_path.mkdir(parents=True, exist_ok=True)

    sf_path = merged_path / "model.safetensors"
    if not sf_path.exists():
        raise FileNotFoundError(f"File not found: {sf_path}")

    print(f"[strip] Reading {sf_path} ...")
    from safetensors.torch import load_file, save_file

    full_sd = load_file(str(sf_path), device="cpu")
    print(f"[strip] Total {len(full_sd)} keys")

    qwen_sd      = {k: v for k, v in full_sd.items() if _is_qwen_key(k)}
    projector_sd = {k: v for k, v in full_sd.items() if not _is_qwen_key(k)}

    print(f"[strip] Qwen3.5 keys: {len(qwen_sd)}, DaVEI extra keys: {len(projector_sd)}")
    if projector_sd:
        print("[strip] Stripped keys:")
        for k, v in sorted(projector_sd.items()):
            print(f"  {k}  shape={tuple(v.shape)}")

    orig_proj = merged_path / "projector.pt"
    dst_proj  = save_path / "projector.pt"

    if orig_proj.exists() and orig_proj != dst_proj:
        shutil.copy2(orig_proj, dst_proj)
        print(f"[strip] Copied existing projector.pt → {dst_proj}")
    elif projector_sd and not dst_proj.exists():
        proj_state = {k.removeprefix("projector."): v for k, v in projector_sd.items()
                      if k.startswith("projector.")}
        torch.save({"projector_state_dict": proj_state}, str(dst_proj))
        print(f"[strip] Extracted projector weights from safetensors → {dst_proj}")

    out_sf = save_path / "model.safetensors"
    print(f"[strip] Saving clean Qwen3.5 weights → {out_sf} ...")
    save_file({k: v.contiguous() for k, v in qwen_sd.items()}, str(out_sf))

    base_config_path = model_base / "config.json"
    dst_config_path  = save_path / "config.json"
    if base_config_path.exists():
        shutil.copy2(base_config_path, dst_config_path)
        print(f"[strip] Copied base model config.json → {dst_config_path}")
    else:
        src_config = merged_path / "config.json"
        if src_config.exists():
            with open(src_config) as f:
                cfg = json.load(f)
            cfg["architectures"] = ["Qwen3_5ForConditionalGeneration"]
            with open(dst_config_path, "w") as f:
                json.dump(cfg, f, indent=2)
            print(f"[strip] Patched architectures → Qwen3_5ForConditionalGeneration")

    copy_globs = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "processor_config.json",
        "preprocessor_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ]
    for fname in copy_globs:
        src = merged_path / fname
        dst = save_path / fname
        if src.exists() and src != dst:
            shutil.copy2(src, dst)
            print(f"[strip] Copied {fname}")

    if not args.skip_verify:
        print("\n[strip] Verifying: loading stripped model config ...")
        from transformers import AutoConfig
        try:
            cfg = AutoConfig.from_pretrained(str(save_path))
            print(f"[strip] AutoConfig loaded successfully: model_type={cfg.model_type}, "
                  f"architectures={getattr(cfg, 'architectures', 'N/A')}")
        except Exception as e:
            print(f"[strip] Warning: AutoConfig load failed: {e}")

    print(
        f"\n[strip] Done!\n"
        f"  Stripped Qwen3.5 model: {save_path}\n"
        f"  Load with:\n"
        f"    from transformers import Qwen3_5ForConditionalGeneration\n"
        f"    model = Qwen3_5ForConditionalGeneration.from_pretrained('{save_path}')\n"
        f"  projector.pt: {dst_proj}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strip Qwen3.5 weights from a legacy DaVEI merged checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--merged-path",
        required=True,
        help="Legacy merged checkpoint directory (contains model.safetensors with projector.* keys).",
    )
    parser.add_argument(
        "--model-base",
        required=True,
        help="Path to the original Qwen3.5 base model, used to copy the correct config.json.",
    )
    parser.add_argument(
        "--save-path",
        default=None,
        help="Output directory. Used when different from --merged-path; ignored with --inplace.",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite --merged-path in place (overwrites model.safetensors and config.json).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip the final AutoConfig verification step.",
    )
    args = parser.parse_args()

    if not args.inplace and args.save_path is None:
        parser.error("Must specify --save-path or --inplace.")

    return args


if __name__ == "__main__":
    args = _parse_args()
    strip_davei_weights(args)
