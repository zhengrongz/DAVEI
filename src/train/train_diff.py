"""
train_diff.py: Training entry point for DaVEI (V-JEPA + Pair Projector + SFT).

Key differences from train_sft.py:
  - Loads Qwen35VJEPAFusionModel instead of raw Qwen model.
  - Uses DifferencePerceptionDataset + PairCollator.
  - Optimizer collects projector parameters (~17-21M) and optionally LoRA parameters.
  - Checkpoint saves projector state_dict and optionally LoRA adapter weights.
  - Qwen3.5 ViT and V-JEPA are always frozen.
  - LLM can be optionally trained via LoRA (--lora_enable True).

Usage (projector only):
    deepspeed src/train/train_diff.py \
        --deepspeed scripts/zero2.json \
        --model_id /path/to/Qwen3.5-9B \
        --vjepa_hub_dir /path/to/vjepa2_repo \
        --vjepa_checkpoint_path /path/to/vjepa2_1_vitl_dist_vitG_384.pt \
        --data_path /path/to/datasets_info.json \
        --output_dir output/davei_run1 \
        --bf16 True \
        --per_device_train_batch_size 4 \
        --gradient_accumulation_steps 4 \
        --learning_rate 2e-4 \
        --weight_decay 0.01 \
        --warmup_ratio 0.05 \
        --lr_scheduler_type cosine \
        --max_steps 5000 \
        --save_steps 500 \
        --save_total_limit 5 \
        --logging_steps 1 \
        --freeze_llm True \
        --freeze_vision_tower True \
        --freeze_merger True

Usage (projector + LLM LoRA):
    deepspeed src/train/train_diff.py \
        ... (same as above) \
        --lora_enable True \
        --lora_rank 64 \
        --lora_alpha 128 \
        --lora_dropout 0.05 \
        --freeze_llm True
"""

from __future__ import annotations

import ast
import os
import pathlib
from typing import Any, Dict, List, Optional

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, HfArgumentParser

from dataset.pair_dataset import DifferencePerceptionDataset
from dataset.pair_collator import PairCollator
from dataset.data_utils import get_qwen_multimodal_settings
from model.qwen35_vjepa_fusion import Qwen35FusionModel, Qwen35VJEPAFusionModel, FusionModelConfig
from params import DataArguments, ModelArguments, TrainingArguments
from trainer.sft_trainer import QwenSFTTrainer
from train.train_utils import get_peft_state_maybe_zero_3, get_peft_state_non_lora_maybe_zero_3

local_rank = None


def rank0_print(*args):
    if local_rank == 0 or local_rank == "0" or local_rank is None:
        print(*args)


# ---------------------------------------------------------------------------
# LoRA helpers (mirrored from train_sft.py)
# ---------------------------------------------------------------------------

def find_target_linear_names(
    model,
    num_lora_modules: int = -1,
    lora_namespan_exclude: List[str] = [],
    verbose: bool = True,
) -> List[str]:
    """Collect names of all Linear/Embedding modules that should receive LoRA adapters.

    Modules whose name contains any string in ``lora_namespan_exclude`` are skipped.
    For DaVEI we always exclude:
      - "visual"   — Qwen ViT (frozen)
      - "vjepa"    — V-JEPA encoder (frozen)
      - "projector" — PairProjector (trained separately, not via LoRA)
    """
    linear_cls = torch.nn.modules.Linear
    embedding_cls = torch.nn.modules.Embedding
    lora_module_names = []

    for name, module in model.named_modules():
        if any(ex in name for ex in lora_namespan_exclude):
            continue
        if isinstance(module, (linear_cls, embedding_cls)):
            lora_module_names.append(name)

    if num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        rank0_print(f"[LoRA] Found {len(lora_module_names)} target modules: {lora_module_names}")
    return lora_module_names


def apply_lora_to_fusion_model(model: Qwen35VJEPAFusionModel, training_args) -> Qwen35VJEPAFusionModel:
    """Wrap the fusion model with PEFT LoRA adapters on the LLM layers.

    The projector, ViT, and V-JEPA are excluded from LoRA by name.
    After get_peft_model(), the projector's requires_grad flags are restored
    because PEFT resets all non-adapter parameters to requires_grad=False.

    Returns the wrapped model (may be a new object if PEFT wraps it).
    """
    # Build exclusion list: always exclude frozen / non-LLM modules.
    lora_namespan_exclude = ["visual", "vjepa", "projector", "assembler", "lm_head"]

    # Honour user-supplied extra exclusions.
    user_exclude = getattr(training_args, "lora_namespan_exclude", None)
    if user_exclude is not None:
        if isinstance(user_exclude, str):
            try:
                user_exclude = ast.literal_eval(user_exclude)
            except Exception:
                user_exclude = []
        lora_namespan_exclude += list(user_exclude)

    target_modules = find_target_linear_names(
        model,
        num_lora_modules=getattr(training_args, "num_lora_modules", -1),
        lora_namespan_exclude=lora_namespan_exclude,
    )

    peft_config = LoraConfig(
        r=training_args.lora_rank,
        lora_alpha=training_args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=training_args.lora_dropout,
        bias=training_args.lora_bias,
        use_dora=getattr(training_args, "use_dora", False),
    )

    rank0_print("[LoRA] Applying LoRA to fusion model LLM layers ...")
    model = get_peft_model(model, peft_config)

    # PEFT resets all non-adapter params to requires_grad=False.
    # Restore projector trainability.
    for name, param in model.named_parameters():
        if "projector" in name:
            param.requires_grad_(True)

    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and p.requires_grad)
    n_proj = sum(p.numel() for n, p in model.named_parameters() if "projector" in n and p.requires_grad)
    rank0_print(
        f"[LoRA] Trainable params after LoRA: "
        f"projector={n_proj:,}, lora_adapters={n_lora:,}, total={n_proj + n_lora:,}"
    )
    return model




# ---------------------------------------------------------------------------
# Helper: save LoRA adapter in Qwen3.5-compatible format
# ---------------------------------------------------------------------------

def _save_lora_adapter_for_qwen(
    peft_model,
    lora_state_dict: Dict[str, Any],
    save_dir: str,
    qwen_model_id: str,
) -> None:
    """Save LoRA adapter weights in a format loadable on a plain Qwen3.5 model.

    The key insight is that ``Qwen35VJEPAFusionModel`` inherits from
    ``Qwen3_5ForConditionalGeneration`` and adds extra sub-modules (vjepa,
    projector, assembler).  When PEFT wraps the fusion model the resulting
    adapter_config.json would point to the fusion model class, and the
    state_dict would contain keys for those extra modules.

    This function:
      1. Filters ``lora_state_dict`` to keep only keys that belong to the
         Qwen3.5 backbone (i.e. strips any key that starts with
         ``base_model.model.vjepa``, ``base_model.model.projector``, or
         ``base_model.model.assembler``).
      2. Saves the filtered state_dict as ``adapter_model.safetensors`` (or
         ``adapter_model.bin`` as fallback).
      3. Writes a minimal ``adapter_config.json`` whose
         ``base_model_name_or_path`` points to the original Qwen3.5 path so
         that the adapter can be loaded with::

             from peft import PeftModel
             from transformers import AutoModelForCausalLM
             base = AutoModelForCausalLM.from_pretrained(qwen_model_id)
             model = PeftModel.from_pretrained(base, save_dir)
    """
    import json
    import shutil

    os.makedirs(save_dir, exist_ok=True)

    # ── 1. Filter out non-Qwen keys ──────────────────────────────────────
    _DAVEI_PREFIXES = ("base_model.model.vjepa", "base_model.model.projector", "base_model.model.assembler")
    clean_state_dict = {
        k: v for k, v in lora_state_dict.items()
        if not any(k.startswith(pfx) for pfx in _DAVEI_PREFIXES)
    }
    rank0_print(
        f"[_save_lora_adapter_for_qwen] "
        f"Total LoRA keys: {len(lora_state_dict)}, "
        f"after stripping DaVEI modules: {len(clean_state_dict)}"
    )

    # ── 2. Save weights ───────────────────────────────────────────────────
    try:
        from safetensors.torch import save_file as _save_safetensors
        weights_path = os.path.join(save_dir, "adapter_model.safetensors")
        _save_safetensors({k: v.contiguous() for k, v in clean_state_dict.items()}, weights_path)
    except ImportError:
        weights_path = os.path.join(save_dir, "adapter_model.bin")
        torch.save(clean_state_dict, weights_path)

    # ── 3. Write adapter_config.json ──────────────────────────────────────
    # Read the PEFT config from the wrapped model and patch the base model path.
    peft_config_dict: Dict[str, Any] = {}
    try:
        # peft_model may be DeepSpeed-wrapped; unwrap one level.
        _pm = peft_model.module if hasattr(peft_model, "module") else peft_model
        if hasattr(_pm, "peft_config"):
            # peft_config is a dict keyed by adapter name (usually "default").
            raw_cfg = next(iter(_pm.peft_config.values()))
            peft_config_dict = raw_cfg.to_dict() if hasattr(raw_cfg, "to_dict") else dict(raw_cfg)
    except Exception:
        pass

    # Overwrite the base model path so the adapter loads against plain Qwen3.5.
    peft_config_dict["base_model_name_or_path"] = qwen_model_id
    # Remove any DaVEI-specific target_modules that reference extra sub-modules.
    # target_modules entries may be short names (e.g. "q_proj") or full paths;
    # strip any that contain vjepa / projector / assembler sub-strings.
    _DAVEI_MODULE_NAMES = ("vjepa", "projector", "assembler")
    if "target_modules" in peft_config_dict and isinstance(peft_config_dict["target_modules"], (list, set)):
        peft_config_dict["target_modules"] = sorted([
            m for m in peft_config_dict["target_modules"]
            if not any(r4 in m for r4 in _DAVEI_MODULE_NAMES)
        ])

    # Ensure all values are JSON-serializable (e.g. convert any remaining sets to lists).
    def _make_serializable(obj):
        if isinstance(obj, set):
            return sorted(obj)
        if isinstance(obj, dict):
            return {k: _make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_make_serializable(v) for v in obj]
        return obj

    peft_config_dict = _make_serializable(peft_config_dict)

    config_path = os.path.join(save_dir, "adapter_config.json")
    with open(config_path, "w") as f:
        json.dump(peft_config_dict, f, indent=2)

    rank0_print(f"[_save_lora_adapter_for_qwen] adapter_config.json written (base={qwen_model_id})")


# ---------------------------------------------------------------------------
# MCQ accuracy metric for eval
# ---------------------------------------------------------------------------

def _make_mcq_compute_metrics():
    """Return a compute_metrics function that computes MCQ accuracy.

    The function compares model predictions against reference answers.
    Both are expected to be option letters like "(A)", "(B)", etc.
    Matching is done by extracting the first uppercase letter in parentheses
    from each string, so minor formatting differences are tolerated.
    """
    import re

    _OPTION_RE = re.compile(r"\(([A-Z])\)")

    def _extract_letter(text: str) -> str:
        """Extract the first option letter from a string like '(A)' or 'The answer is (B)'."""
        m = _OPTION_RE.search(text)
        if m:
            return m.group(1)
        # Fallback: first uppercase letter
        for ch in text.strip():
            if ch.isupper():
                return ch
        return text.strip()[:1].upper()

    def compute_metrics(eval_pred) -> dict:
        predictions = eval_pred.predictions  # List[str]
        references = eval_pred.references    # List[str]

        correct = 0
        total = len(references)
        for pred, ref in zip(predictions, references):
            pred_letter = _extract_letter(pred)
            ref_letter = _extract_letter(ref)
            if pred_letter == ref_letter:
                correct += 1

        accuracy = correct / total if total > 0 else 0.0
        return {"mcq_acc": accuracy}

    return compute_metrics


# ---------------------------------------------------------------------------
# Custom Trainer: optimize projector + optional LoRA parameters
# ---------------------------------------------------------------------------

class DiffTrainer(QwenSFTTrainer):
    """Trainer that restricts optimizer to projector + LoRA parameters.

    When ``lora_enable=False`` (default):
        One optimizer param group:
          - "projector_main": all projector params → with weight_decay

    When ``lora_enable=True``:
        Two optimizer param groups:
          - "projector_main": projector MLP weights (lr = projector_lr)
          - "lora_params": all LoRA adapter parameters (lr = learning_rate)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _unwrap_model(self):
        """Return the innermost fusion model, unwrapping DeepSpeed/DDP/PEFT."""
        m = self.model
        if hasattr(m, "module"):
            m = m.module
        if hasattr(m, "peft_config"):
            # PEFT PeftModel: base_model is a PeftModelForCausalLM,
            # base_model.model is the original fusion model.
            m = m.base_model.model
        return m

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute NTP cross-entropy loss."""
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

    def _prepare_generation_inputs(
        self,
        batch_prompt_ids,
        original_inputs,
        tokenizer,
        device,
    ):
        """Override to include DaVEI specific inputs (V-JEPA pixel values, group indices).

        In addition to the standard vision inputs handled by the parent class
        (pixel_values, image_grid_thw, mm_token_type_ids), DaVEI batches also
        contain:
            pixel_values_vjepa   : (B_vjepa, N_max, 3, 384, 384) or None  [new API]
            vjepa_n_images       : List[int]                               [new API]
            image_group_indices  : List[Tuple[int, ...]]                   [new API]
            -- legacy pair API (still accepted by forward()) --
            pixel_values_vjepa_A : (B_pair, 3, 384, 384) or None
            pixel_values_vjepa_B : (B_pair, 3, 384, 384) or None
            image_pair_indices   : List[Tuple[int, int]]
        These are passed through unchanged so that Qwen35VJEPAFusionModel.generate()
        can route V-JEPA features correctly.
        """
        # Build base inputs (handles input_ids, attention_mask, mm_token_type_ids,
        # pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, etc.)
        gen_inputs = super()._prepare_generation_inputs(
            batch_prompt_ids, original_inputs, tokenizer, device
        )

        # Pass through DaVEI specific fields (new API + legacy API)
        for key in (
            "native_image_grid_thw",
            "pixel_values_vjepa", "vjepa_n_images", "image_group_indices",
            "pixel_values_vjepa_A", "pixel_values_vjepa_B", "image_pair_indices",
        ):
            if key in original_inputs and original_inputs[key] is not None:
                gen_inputs[key] = original_inputs[key]

        return gen_inputs

    def _load_best_model(self):
        """Override to load best projector (and optionally LoRA) from best_model/ dir.

        DiffTrainer tracks the best checkpoint itself (see ``_save_checkpoint``):
        whenever a new best eval metric is observed, the full checkpoint directory
        is copied to ``<output_dir>/best_model/``.  Both projector.pt and
        lora_adapter/ are always copied together, so they are guaranteed to be
        from the same training step.

        This method is called by HF Trainer at the end of training when
        ``load_best_model_at_end=True``.  We look for ``best_model/`` first;
        if it doesn't exist we fall back to ``self.state.best_model_checkpoint``
        (which will be None for DiffTrainer, so effectively a no-op).
        """
        import logging as _logging
        _logger = _logging.getLogger(__name__)

        # Prefer our own best_model/ directory.
        best_dir = os.path.join(self.args.output_dir, "best_model")
        if not os.path.exists(best_dir):
            # Fall back to HF's recorded best checkpoint (likely None).
            best_dir = self.state.best_model_checkpoint

        if best_dir is None:
            _logger.warning(
                "[DiffTrainer._load_best_model] No best_model/ dir found and "
                "state.best_model_checkpoint is None; skipping."
            )
            return

        unwrapped = self._unwrap_model()
        projector_path = os.path.join(best_dir, "projector.pt")
        if os.path.exists(projector_path):
            unwrapped.load_projector(best_dir)
            rank0_print(
                f"[DiffTrainer] Loaded best projector from {projector_path}"
            )
        else:
            _logger.warning(
                f"[DiffTrainer._load_best_model] projector.pt not found in {best_dir}; "
                "skipping projector reload."
            )

        # Reload LoRA adapter if present — always from the same best_model/ dir.
        lora_enable = getattr(self.args, "lora_enable", False)
        if lora_enable:
            lora_dir = os.path.join(best_dir, "lora_adapter")
            if os.path.exists(lora_dir):
                try:
                    from peft import set_peft_model_state_dict
                    from safetensors.torch import load_file as _load_safetensors
                    adapter_path = os.path.join(lora_dir, "adapter_model.safetensors")
                    if os.path.exists(adapter_path):
                        lora_state = _load_safetensors(adapter_path, device="cpu")
                    else:
                        lora_state = torch.load(
                            os.path.join(lora_dir, "adapter_model.bin"), map_location="cpu"
                        )
                    peft_model = self.model
                    if hasattr(peft_model, "module"):
                        peft_model = peft_model.module
                    set_peft_model_state_dict(peft_model, lora_state)
                    rank0_print(
                        f"[DiffTrainer] Loaded best LoRA adapter from {lora_dir}"
                    )
                except Exception as e:
                    _logger.warning(
                        f"[DiffTrainer._load_best_model] Failed to reload LoRA adapter: {e}"
                    )

    def create_optimizer(self):
        """Override to build optimizer with projector + optional LoRA parameters."""
        model = self.model
        unwrapped = self._unwrap_model()

        lora_enable = getattr(self.args, "lora_enable", False)

        # ── Collect projector param groups ────────────────────────────────
        if hasattr(unwrapped, "projector"):
            projector = unwrapped.projector
            main_params = list(projector.parameters())
        elif hasattr(unwrapped, "trainable_parameters"):
            main_params = list(unwrapped.trainable_parameters())
        else:
            main_params = [p for p in model.parameters() if p.requires_grad]

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
        projector_lr = getattr(self.args, "projector_lr", None) or optimizer_kwargs.get("lr", 2e-4)
        lora_lr      = optimizer_kwargs.get("lr", 2e-4)   # global learning_rate for LoRA
        weight_decay = optimizer_kwargs.get("weight_decay", 0.0)

        param_groups = []

        # Projector main params.
        # Skip if empty — DeepSpeed ZeRO can't handle an all-empty param group.
        n_main = sum(p.numel() for p in main_params)
        if main_params:
            param_groups.append({"params": main_params, "weight_decay": weight_decay, "lr": projector_lr, "name": "projector_main"})

        # ── Collect LoRA param group ──────────────────────────────────────
        n_lora = 0
        if lora_enable:
            lora_params = [
                p for n, p in model.named_parameters()
                if "lora_" in n and p.requires_grad
            ]
            if lora_params:
                param_groups.append({"params": lora_params, "weight_decay": weight_decay, "lr": lora_lr, "name": "lora_params"})
                n_lora = sum(p.numel() for p in lora_params)

        # ── Log summary ───────────────────────────────────────────────────
        rank0_print(
            f"[DiffTrainer] projector_main={n_main:,} params (lr={projector_lr}, wd={weight_decay})"
            + (f", lora={n_lora:,} params (lr={lora_lr})" if lora_enable else "")
        )

        self.optimizer = optimizer_cls(
            param_groups,
            **{k: v for k, v in optimizer_kwargs.items() if k not in ("weight_decay", "lr")},
        )
        return self.optimizer

    def _save_checkpoint(self, model, trial, metrics=None):
        """Override to save projector state_dict and (if LoRA) adapter weights.

        LoRA adapter is saved in a Qwen3.5-compatible format: the adapter_config.json
        points to the original Qwen3.5 base model, and the state_dict contains only
        ``lora_`` keys (vjepa / projector / assembler weights are stripped out).
        This allows the LoRA adapter to be merged back into a plain Qwen3.5 model
        without any DaVEI-specific code.

        Best-model tracking
        -------------------
        After each checkpoint, if the current eval metric is better than the
        historical best, the entire checkpoint directory is **copied** to
        ``<output_dir>/best_model/``.  This guarantees that projector.pt and
        lora_adapter/ (when present) are always saved together from the same
        training step, so there is never a mismatch between the two.
        """
        import shutil as _shutil

        output_dir = self._get_output_dir(trial=trial)
        is_main_process = self.is_world_process_zero()
        if is_main_process:
            os.makedirs(output_dir, exist_ok=True)

        lora_enable = getattr(self.args, "lora_enable", False)
        unwrapped = self._unwrap_model()

        # ── Save projector ────────────────────────────────────────────────
        if not hasattr(unwrapped, "save_projector"):
            super()._save_checkpoint(model, trial, metrics)
            return
        if is_main_process:
            unwrapped.save_projector(output_dir)

        # ── Save LoRA adapter weights ─────────────────────────────────────
        if lora_enable:
            peft_model = model
            if hasattr(peft_model, "module"):
                peft_model = peft_model.module
            lora_dir = os.path.join(output_dir, "lora_adapter")
            if is_main_process:
                os.makedirs(lora_dir, exist_ok=True)
            # Collect LoRA state dict (handles ZeRO-3 gathering).
            lora_state_dict = get_peft_state_maybe_zero_3(
                peft_model.named_parameters(), self.args.lora_bias
            )
            if is_main_process:
                _save_lora_adapter_for_qwen(
                    peft_model=peft_model,
                    lora_state_dict=lora_state_dict,
                    save_dir=lora_dir,
                    qwen_model_id=unwrapped.fusion_config.qwen_model_id,
                )
                rank0_print(f"[DiffTrainer] Saved LoRA adapter (Qwen3.5-compatible) to {lora_dir}")

        # ── Save trainer state ────────────────────────────────────────────
        if is_main_process:
            self.state.save_to_json(os.path.join(output_dir, "trainer_state.json"))

        # ── Best-model tracking (rank-0 only) ─────────────────────────────
        # We track the best checkpoint ourselves because the HF Trainer's
        # built-in mechanism relies on super()._save_checkpoint() which we
        # intentionally skip (it would try to save the full HF model).
        # Projector and LoRA are always saved together in the same call, so
        # copying the whole checkpoint dir keeps them in sync.
        #
        # NOTE: HF Trainer calls _save_checkpoint(model, trial) WITHOUT passing
        # metrics, so the `metrics` parameter is always None here.  We instead
        # read the latest eval metric from self.state.log_history, which is
        # populated by the Trainer before _save_checkpoint is called.
        if is_main_process:
            metric_key = getattr(self.args, "metric_for_best_model", None) or "eval_mcq_acc"

            # Pull the most recent value of metric_key from log_history.
            # log_history entries that contain the metric look like:
            #   {"step": N, "eval_mcq_acc": 0.75, ...}
            metric_value = None
            for entry in reversed(self.state.log_history):
                if metric_key in entry:
                    metric_value = entry[metric_key]
                    break
                # Also try without "eval_" prefix (HF sometimes strips it).
                short_key = metric_key.replace("eval_", "", 1)
                if short_key in entry:
                    metric_value = entry[short_key]
                    break

            if metric_value is not None:
                greater_is_better = getattr(self.args, "greater_is_better", True)
                current_best = getattr(self, "_best_metric_value", None)
                is_new_best = (
                    current_best is None
                    or (greater_is_better and metric_value > current_best)
                    or (not greater_is_better and metric_value < current_best)
                )
                if is_new_best:
                    self._best_metric_value = metric_value
                    best_dir = os.path.join(self.args.output_dir, "best_model")
                    # Atomically replace: write to a temp dir first, then rename.
                    # IMPORTANT: do NOT copytree the whole output_dir because it
                    # contains best_model/ itself, which would cause infinite nesting.
                    # Instead, copy only the specific files we care about.
                    best_dir_tmp = best_dir + ".tmp"
                    if os.path.exists(best_dir_tmp):
                        _shutil.rmtree(best_dir_tmp)
                    os.makedirs(best_dir_tmp, exist_ok=True)
                    # Copy projector weights
                    proj_src = os.path.join(output_dir, "projector.pt")
                    if os.path.exists(proj_src):
                        _shutil.copy2(proj_src, os.path.join(best_dir_tmp, "projector.pt"))
                    # Copy LoRA adapter directory
                    lora_src = os.path.join(output_dir, "lora_adapter")
                    if os.path.exists(lora_src):
                        _shutil.copytree(lora_src, os.path.join(best_dir_tmp, "lora_adapter"))
                    # Copy trainer state
                    state_src = os.path.join(output_dir, "trainer_state.json")
                    if os.path.exists(state_src):
                        _shutil.copy2(state_src, os.path.join(best_dir_tmp, "trainer_state.json"))
                    # Atomically swap
                    if os.path.exists(best_dir):
                        _shutil.rmtree(best_dir)
                    os.rename(best_dir_tmp, best_dir)
                    rank0_print(
                        f"[DiffTrainer] New best {metric_key}={metric_value:.4f} "
                        f"(prev={current_best}). Saved best_model/ from {output_dir}"
                    )
                else:
                    rank0_print(
                        f"[DiffTrainer] {metric_key}={metric_value:.4f} "
                        f"(best={current_best:.4f}), no update to best_model/"
                    )

        # ── Rotate checkpoints ────────────────────────────────────────────
        if is_main_process and self.args.save_total_limit is not None and self.args.save_total_limit > 0:
            if hasattr(self, "_rotate_checkpoints"):
                self._rotate_checkpoints(use_mtime=False, output_dir=self.args.output_dir)
            else:
                import glob
                checkpoints = sorted(
                    glob.glob(os.path.join(self.args.output_dir, "checkpoint-*")),
                    key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else 0,
                )
                if len(checkpoints) > self.args.save_total_limit:
                    for ckpt_to_delete in checkpoints[: len(checkpoints) - self.args.save_total_limit]:
                        _shutil.rmtree(ckpt_to_delete, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train():
    global local_rank

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    compute_dtype = (
        torch.float16
        if training_args.fp16
        else (torch.bfloat16 if training_args.bf16 else torch.float32)
    )

    # ── Resolve backward-compat V-JEPA param aliases → new generic names ──
    # Old CLI: --vjepa_hub_dir / --vjepa_checkpoint_path / --vjepa_stage_idx
    # New CLI: --encoder_hub_dir / --encoder_checkpoint_path / --encoder_stage_idx
    if not getattr(training_args, "encoder_hub_dir", None):
        training_args.encoder_hub_dir = getattr(training_args, "vjepa_hub_dir", None) or ""
    if not getattr(training_args, "encoder_checkpoint_path", None):
        training_args.encoder_checkpoint_path = getattr(training_args, "vjepa_checkpoint_path", None) or ""
    if getattr(training_args, "encoder_stage_idx", -1) < 0:
        training_args.encoder_stage_idx = getattr(training_args, "vjepa_stage_idx", 24)

    # Validate encoder args.
    encoder_type = getattr(training_args, "encoder_type", "vjepa")
    if not training_args.encoder_checkpoint_path:
        raise ValueError("--encoder_checkpoint_path (or legacy --vjepa_checkpoint_path) is required for DaVEI training.")

    lora_enable = getattr(training_args, "lora_enable", False)

    # ------------------------------------------------------------------ #
    # Load processor (tokenizer + Qwen image processor)                   #
    # ------------------------------------------------------------------ #
    rank0_print(f"[train_diff] Loading processor from {model_args.model_id} ...")
    processor = AutoProcessor.from_pretrained(model_args.model_id)

    # ------------------------------------------------------------------ #
    # Build fusion model                                                   #
    # ------------------------------------------------------------------ #
    rank0_print(f"[train_diff] Building Qwen35FusionModel (encoder_type={encoder_type}) ...")
    fusion_config = FusionModelConfig(
        qwen_model_id=model_args.model_id,
        encoder_type=encoder_type,
        encoder_hub_dir=training_args.encoder_hub_dir,
        encoder_checkpoint_path=training_args.encoder_checkpoint_path or "",
        encoder_stage_idx=training_args.encoder_stage_idx,
        projector_in_dim=training_args.projector_in_dim,
        projector_out_dim=training_args.projector_out_dim,
        projector_hidden_dim=training_args.projector_hidden_dim,
        dtype=compute_dtype,
        device=training_args.device,
        attn_implementation=(
            "sdpa" if training_args.disable_flash_attn2 else "flash_attention_2"
        ),
    )
    model = Qwen35FusionModel.build(fusion_config, processor.tokenizer)

    # ------------------------------------------------------------------ #
    # Load pre-trained projector checkpoint (optional)                    #
    # ------------------------------------------------------------------ #
    # --projector_checkpoint should point to a projector.pt file saved by
    # save_projector() (i.e. a directory path OR a direct .pt file path).
    projector_checkpoint = getattr(training_args, "projector_checkpoint", None)
    if projector_checkpoint:
        import os as _os
        # Accept either a directory (containing projector.pt) or a direct .pt file.
        if _os.path.isdir(projector_checkpoint):
            ckpt_dir = projector_checkpoint
        elif _os.path.isfile(projector_checkpoint):
            # load_projector() expects a directory; use the file's parent dir.
            ckpt_dir = _os.path.dirname(projector_checkpoint)
        else:
            raise FileNotFoundError(
                f"[train_diff] --projector_checkpoint not found: {projector_checkpoint}"
            )
        rank0_print(f"[train_diff] Loading projector weights from {ckpt_dir}/projector.pt ...")
        model.load_projector(ckpt_dir)
        rank0_print("[train_diff] Projector weights loaded successfully.")
    else:
        rank0_print("[train_diff] No --projector_checkpoint provided; using default weight initialisation.")

    # ------------------------------------------------------------------ #
    # Apply LoRA to LLM layers (optional)                                 #
    # ------------------------------------------------------------------ #
    if lora_enable:
        rank0_print("[train_diff] lora_enable=True: applying LoRA to LLM layers ...")
        model = apply_lora_to_fusion_model(model, training_args)
    else:
        rank0_print("[train_diff] lora_enable=False: training projector only.")

    # Gradient checkpointing: Qwen35VJEPAFusionModel implements
    # enable_input_require_grads() as a shim that forwards to self.qwen.
    if training_args.gradient_checkpointing:
        # use_reentrant=True (the default) can cause GIL deadlock in DDP/DeepSpeed
        # when frozen sub-modules (V-JEPA, ViT) are present in the compute graph.
        # Always use use_reentrant=False to avoid NCCL watchdog timeouts.
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        model.enable_input_require_grads()

    # ------------------------------------------------------------------ #
    # Build dataset + collator                                             #
    # ------------------------------------------------------------------ #
    rank0_print("[train_diff] Building dataset ...")
    model_type, image_patch_size, _ = get_qwen_multimodal_settings(model_args.model_id)

    # Encoder preprocessor (e.g. ImageNet norm 384×384 for V-JEPA).
    # Unwrap PEFT wrapper to access encoder attribute.
    # NOTE: HF PreTrainedModel has a `base_model` property (returns self.model),
    # so we check for PEFT-specific `peft_config` to detect PEFT wrapping.
    base_model = model
    if hasattr(base_model, "peft_config"):
        base_model = base_model.base_model.model
    encoder_preprocessor = base_model.encoder.get_preprocessor()
    # Backward-compat alias used by collators that still reference vjepa_preprocessor
    vjepa_preprocessor = encoder_preprocessor

    # Read encoder geometry so collators insert the correct number of placeholder tokens.
    enc_tokens_per_image = base_model.encoder.tokens_per_image
    enc_grid = [1, base_model.encoder.grid_h, base_model.encoder.grid_w]
    rank0_print(
        f"[train_diff] Encoder geometry: tokens_per_image={enc_tokens_per_image}, "
        f"grid={enc_grid}"
    )

    # data_path may point to a datasets_info.json (list of {"data_path": ...} dicts)
    # or directly to a single samples JSON file.
    import ujson as _ujson
    import random as _random
    import json as _json
    from collections import Counter as _Counter
    from torch.utils.data import ConcatDataset as _ConcatDataset

    raw = _ujson.load(open(data_args.data_path))
    if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], dict) and "data_path" in raw[0]:
        # datasets_info.json format: merge all sub-datasets.
        # Supports per-entry fields:
        #   - data_path (required): JSON file path
        #   - image_folder (optional): for normal datasets
        #   - sample_ratio (optional, (0,1]): reproducible random subset
        # Supports a meta entry (no "data_path") with:
        #   - seed (optional): override sampling seed (default: training_args.seed)

        # Resolve sampling seed: meta entry > training_args.seed > 42
        effective_seed = getattr(training_args, "seed", 42)
        for entry in raw:
            if "data_path" not in entry and "seed" in entry:
                effective_seed = int(entry["seed"])
                break
        rng = _random.Random(effective_seed)
        rank0_print(f"[train_diff] dataset sampling seed = {effective_seed}")

        normal_samples = []
        num_datasets = sum(1 for e in raw if "data_path" in e)
        dataset_log = []

        for entry in raw:
            if "data_path" not in entry:
                # meta entry (e.g. seed override), skip
                continue
            sub_path = entry["data_path"]
            image_folder = entry.get("image_folder", data_args.image_folder)
            sample_ratio = entry.get("sample_ratio", None)
            dataset_type = entry.get("dataset_type", "normal")

            sub_samples = _ujson.load(open(sub_path))
            total_before_sample = len(sub_samples)

            # Apply sample_ratio if specified (reproducible via rng).
            if sample_ratio is not None:
                if not (0 < sample_ratio <= 1):
                    raise ValueError(
                        f"sample_ratio must be in (0, 1], got {sample_ratio} for dataset '{sub_path}'."
                    )
                k = max(1, round(len(sub_samples) * sample_ratio))
                sub_samples = rng.sample(sub_samples, k)

            # Attach image_folder to each sample so collator can find images
            if image_folder:
                for s in sub_samples:
                    s.setdefault("_image_folder", image_folder)

            normal_samples.extend(sub_samples)
            rank0_print(
                f"[train_diff] loaded {len(sub_samples):,} samples "
                f"({'%.1f%%' % (sample_ratio * 100) if sample_ratio is not None else '100%'}) "
                f"from {sub_path}"
            )
            task_type_counts = dict(_Counter(
                s.get("task_type", "unknown") for s in sub_samples
            ))

            dataset_log.append({
                "data_path": sub_path,
                "dataset_type": dataset_type,
                "image_folder": image_folder or "",
                "total_samples": total_before_sample,
                "used_samples": len(sub_samples),
                "sample_ratio": sample_ratio,
                "task_type_counts": task_type_counts,
            })

        rank0_print(
            f"[train_diff] Total: {len(normal_samples):,} samples from {num_datasets} datasets."
        )

        # ── Write dataset_info.json to output_dir (rank-0 only) ──────────
        if local_rank in (0, -1):
            import datetime as _datetime
            os.makedirs(training_args.output_dir, exist_ok=True)
            dataset_info = {
                "datasets_info_path": data_args.data_path,
                "num_datasets": num_datasets,
                "total_samples": len(normal_samples),
                "sampling_seed": effective_seed,
                "recorded_at": _datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "datasets": dataset_log,
            }
            info_path = os.path.join(training_args.output_dir, "dataset_info.json")
            with open(info_path, "w") as _f:
                _json.dump(dataset_info, _f, indent=2, ensure_ascii=False)
            rank0_print(f"[train_diff] Dataset info saved to {info_path}")

        train_dataset = DifferencePerceptionDataset(
            data_path=normal_samples,
            processor=processor,
            data_args=data_args,
            model_id=model_args.model_id,
            vjepa_preprocessor=vjepa_preprocessor,
        )

    else:
        # Already a flat list of samples — treat as normal DifferencePerceptionDataset.
        train_dataset = DifferencePerceptionDataset(
            data_path=raw,
            processor=processor,
            data_args=data_args,
            model_id=model_args.model_id,
            vjepa_preprocessor=vjepa_preprocessor,
        )
        rank0_print(f"[train_diff] Loaded {len(raw):,} samples.")

    eval_dataset = None
    if data_args.eval_path is not None:
        eval_dataset = DifferencePerceptionDataset(
            data_path=data_args.eval_path,
            processor=processor,
            data_args=data_args,
            model_id=model_args.model_id,
            vjepa_preprocessor=vjepa_preprocessor,
        )

    collator = PairCollator(
        processor=processor,
        vjepa_preprocessor=vjepa_preprocessor,
        image_patch_size=image_patch_size,
        image_min_pixels=data_args.image_min_pixels,
        image_max_pixels=data_args.image_max_pixels,
        image_resized_w=data_args.image_resized_width,
        image_resized_h=data_args.image_resized_height,
        encoder_tokens_per_image=enc_tokens_per_image,
        encoder_grid=enc_grid,
    )

    # ------------------------------------------------------------------ #
    # Trainer                                                              #
    # ------------------------------------------------------------------ #
    rank0_print("[train_diff] Building trainer ...")

    # Use generation-based MCQ accuracy eval when eval_dataset is provided.
    compute_metrics_fn = _make_mcq_compute_metrics() if eval_dataset is not None else None

    trainer = DiffTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics_fn,
    )

    # ------------------------------------------------------------------ #
    # Train                                                                #
    # ------------------------------------------------------------------ #
    rank0_print("[train_diff] Starting training ...")
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()

    # ------------------------------------------------------------------ #
    # Final save  ("last" checkpoint — always the end-of-training weights) #
    # ------------------------------------------------------------------ #
    # This saves the weights at the very end of training into output_dir/.
    # A separate best_model/ subdirectory (written by _save_checkpoint) holds
    # the checkpoint with the highest eval metric.  The two are independent:
    #   output_dir/projector.pt          ← last-step weights
    #   output_dir/lora_adapter/         ← last-step LoRA (if enabled)
    #   output_dir/best_model/projector.pt      ← best val-acc weights
    #   output_dir/best_model/lora_adapter/     ← best val-acc LoRA (if enabled)
    # Both projector and LoRA are always saved together in each location,
    # so there is never a mismatch between the two.
    model_to_save = model
    if hasattr(model_to_save, "module"):
        model_to_save = model_to_save.module

    if lora_enable:
        # Collect LoRA state dict (handles ZeRO-3 gathering).
        lora_state_dict = get_peft_state_maybe_zero_3(
            model_to_save.named_parameters(), training_args.lora_bias
        )
        if local_rank in (0, -1):
            # ── Save LoRA adapter in Qwen3.5-compatible format ────────────
            # Strip vjepa / projector / assembler keys so the adapter can be
            # loaded directly on top of a plain Qwen3.5 model.
            inner = model_to_save
            if hasattr(inner, "peft_config"):
                inner = inner.base_model.model
            _save_lora_adapter_for_qwen(
                peft_model=model_to_save,
                lora_state_dict=lora_state_dict,
                save_dir=training_args.output_dir,
                qwen_model_id=inner.fusion_config.qwen_model_id,
            )
            # ── Save projector ────────────────────────────────────────────
            if hasattr(inner, "save_projector"):
                inner.save_projector(training_args.output_dir)
            processor.save_pretrained(training_args.output_dir)
            rank0_print(
                f"[train_diff] Training complete. "
                f"Last-step LoRA adapter + projector saved to {training_args.output_dir}"
            )
    else:
        # Projector-only training: save only projector.pt.
        if local_rank in (0, -1):
            if hasattr(model_to_save, "save_projector"):
                model_to_save.save_projector(training_args.output_dir)
            rank0_print(
                f"[train_diff] Training complete. Last-step projector saved to {training_args.output_dir}"
            )


if __name__ == "__main__":
    train()
