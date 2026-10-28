"""
Qwen35FusionModel: top-level model for DaVEI training with pluggable vision encoder.

Architecture:
  - Qwen3.5-9B (frozen): native ViT + merger + LLM
  - BaseEncoderModule subclass (frozen): pluggable second vision encoder
  - PairProjector (trainable, ~17-21M params): projects encoder tokens to LLM space
  - SequenceAssembler: replaces <|image_pad|> placeholders with visual embeddings

Supported encoders (via encoder_type in FusionModelConfig):
  "vjepa"   — V-JEPA 2.1 ViT-L (default, original DaVEI behaviour)
  <future>  — add new encoder types by subclassing BaseEncoderModule and
              registering them in _build_encoder() below.

Usage:
    fusion_config = FusionModelConfig(encoder_type="vjepa", ...)
    model = Qwen35FusionModel.build(fusion_config, tokenizer)

Forward flow (dual vision block):
  1. Qwen ViT forward (no_grad): pixel_values → qwen_visual_embeds per image
  2. Encoder forward (no_grad, optional): (img_A, img_B, ...) → (B, N*T, D)
  3. PairProjector: (B, N*T, D) → (B, N*T, D_llm), split per image
  4. SequenceAssembler: masked_scatter both Qwen and encoder embeds into inputs_embeds
  5. Qwen model forward with combined image_grid_thw (Qwen + encoder grids)

Only the PairProjector parameters are trainable.
Checkpoint saves only the projector state_dict (< 100MB).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast

from constants import VISION_START_TOKEN, VISION_END_TOKEN, DEFAULT_IMAGE_TOKEN
from model.base_encoder_module import BaseEncoderModule
from model.pair_projector import PairProjector
from model.sequence_assembler import SequenceAssembler
from model.load_model import apply_qwen_vl_monkey_patches


AUXILIARY_MROPE_POLICY = "qwen35_aux_visual_groups_merge_scaled_v1"


# ---------------------------------------------------------------------------
# Registry: encoder_type → (module_class, constructor_kwargs_from_config)
# ---------------------------------------------------------------------------
# To add a new encoder:
#   1. Subclass BaseEncoderModule in a new file (e.g. model/clip_encoder_module.py)
#   2. Add an entry here mapping a string key to a factory function.
#
# The factory receives the FusionModelConfig and returns a BaseEncoderModule instance.

def _build_vjepa_encoder(cfg: "FusionModelConfig") -> BaseEncoderModule:
    from model.vjepa_encoder_module import VJEPAEncoderModule
    return VJEPAEncoderModule(
        hub_dir=cfg.encoder_hub_dir,
        checkpoint_path=cfg.encoder_checkpoint_path,
        stage_idx=cfg.encoder_stage_idx,
        separate=False,
        device=cfg.device,
        dtype=cfg.dtype,
    )


def _build_vjepa_separate_encoder(cfg: "FusionModelConfig") -> BaseEncoderModule:
    from model.vjepa_encoder_module import VJEPAEncoderModule
    return VJEPAEncoderModule(
        hub_dir=cfg.encoder_hub_dir,
        checkpoint_path=cfg.encoder_checkpoint_path,
        stage_idx=cfg.encoder_stage_idx,
        separate=True,
        device=cfg.device,
        dtype=cfg.dtype,
    )


def _build_dinov3_encoder(cfg: "FusionModelConfig") -> BaseEncoderModule:
    from model.dinov3_encoder_module import DINOv3EncoderModule
    return DINOv3EncoderModule(
        model_name_or_path=cfg.encoder_checkpoint_path,
        device=cfg.device,
        dtype=cfg.dtype,
    )


def _build_videomae_encoder(cfg: "FusionModelConfig") -> BaseEncoderModule:
    from model.videomae_encoder_module import VideoMAEEncoderModule
    return VideoMAEEncoderModule(
        model_name_or_path=cfg.encoder_checkpoint_path,
        device=cfg.device,
        dtype=cfg.dtype,
    )


def _build_internvideo_next_encoder(cfg: "FusionModelConfig") -> BaseEncoderModule:
    from model.internvideo_next_encoder_module import InternVideoNextEncoderModule
    return InternVideoNextEncoderModule(
        model_name_or_path=cfg.encoder_checkpoint_path,
        device=cfg.device,
        dtype=cfg.dtype,
    )


_ENCODER_REGISTRY = {
    "vjepa":             _build_vjepa_encoder,
    "vjepa_separate":    _build_vjepa_separate_encoder,
    "dinov3":            _build_dinov3_encoder,
    "videomae":          _build_videomae_encoder,
    "internvideo_next":  _build_internvideo_next_encoder,
    # "clip":   _build_clip_encoder,   # future
    # "siglip": _build_siglip_encoder, # future
}


def build_encoder(cfg: "FusionModelConfig") -> BaseEncoderModule:
    """Instantiate the encoder specified by cfg.encoder_type."""
    encoder_type = cfg.encoder_type
    if encoder_type not in _ENCODER_REGISTRY:
        supported = ", ".join(sorted(_ENCODER_REGISTRY))
        raise ValueError(
            f"Unknown encoder_type='{encoder_type}'. Supported: {supported}"
        )
    return _ENCODER_REGISTRY[encoder_type](cfg)


# ---------------------------------------------------------------------------
# FusionModelConfig
# ---------------------------------------------------------------------------

@dataclass
class FusionModelConfig:
    """Configuration for Qwen35FusionModel.

    Encoder-agnostic fields
    -----------------------
    encoder_type : str
        Which second vision encoder to use. Currently supported: "vjepa".
        Add new types by registering a factory in _ENCODER_REGISTRY above.
    encoder_hub_dir : str
        For encoders loaded via torch.hub (e.g. V-JEPA): path to local repo clone.
        Leave empty for encoders loaded via HuggingFace or other means.
    encoder_checkpoint_path : str
        Path to the encoder checkpoint file (.pt, .bin, etc.).
    encoder_stage_idx : int
        For multi-stage encoders (e.g. V-JEPA): which transformer block to use.
        Ignored by encoders that don't have multiple stages.

    Projector dims
    --------------
    projector_in_dim : int
        Input feature dimension for PairProjector.
        Must match the encoder's hidden_dim.
        Set to 0 to auto-detect from the encoder after it is loaded.
    projector_out_dim : int
        Output feature dimension (LLM embedding dim). Default 4096 (Qwen3.5-9B).
    projector_hidden_dim : int
        MLP hidden dimension. Default 4096.
    """
    # Qwen3.5 model path (must be set via --model_id at runtime)
    qwen_model_id: str = ""

    # ── Encoder (pluggable) ──────────────────────────────────────────────
    encoder_type: str = "vjepa"
    encoder_hub_dir: str = ""
    encoder_checkpoint_path: str = ""
    encoder_stage_idx: int = 24   # used by V-JEPA; ignored by others

    # ── Projector dims ───────────────────────────────────────────────────
    # projector_in_dim=0 means "auto-detect from encoder.hidden_dim after load"
    projector_in_dim: int = 0
    projector_out_dim: int = 4096
    projector_hidden_dim: int = 4096

    # ── Compute ──────────────────────────────────────────────────────────
    dtype: torch.dtype = torch.bfloat16
    device: str = "cuda"
    attn_implementation: str = "sdpa"


# ---------------------------------------------------------------------------
# Qwen35FusionModel
# ---------------------------------------------------------------------------

class Qwen35FusionModel(Qwen3_5ForConditionalGeneration):
    """Top-level fusion model for DaVEI with a pluggable second vision encoder.

    Use ``Qwen35FusionModel.build(fusion_config, tokenizer)`` to create an instance.

    Note: In Qwen3.5, ``visual`` (ViT) lives inside ``self.model`` (Qwen3_5Model),
    NOT at the top level of Qwen3_5ForConditionalGeneration.
    Top-level _modules = ['model', 'lm_head'].
    self.model._modules = ['visual', 'language_model'].
    """

    def __init__(self, config):
        super().__init__(config)
        # encoder / projector / assembler / fusion_config are attached by build()

    # ------------------------------------------------------------------
    # build(): the recommended entry point
    # ------------------------------------------------------------------

    @classmethod
    def build(cls, fusion_config: FusionModelConfig, tokenizer) -> "Qwen35FusionModel":
        """Load Qwen3.5 weights and attach the pluggable encoder + PairProjector.

        Steps:
          1. from_pretrained Qwen3.5 (low_cpu_mem_usage=True)
          2. Instantiate encoder via _ENCODER_REGISTRY[fusion_config.encoder_type]
          3. Auto-detect projector_in_dim from encoder.hidden_dim if not set
          4. Build PairProjector and SequenceAssembler
          5. Freeze all pretrained modules; keep only projector trainable
        """
        apply_qwen_vl_monkey_patches("qwen3_5")

        print(f"[FusionModel] Loading Qwen3.5 from {fusion_config.qwen_model_id} ...")
        model = cls.from_pretrained(
            fusion_config.qwen_model_id,
            torch_dtype=fusion_config.dtype,
            attn_implementation=fusion_config.attn_implementation,
            low_cpu_mem_usage=True,
        )
        model.config.use_cache = False
        model.fusion_config = fusion_config
        model.tokenizer = tokenizer

        # ── Attach encoder (frozen) ──────────────────────────────────────
        print(
            f"[FusionModel] Loading encoder (type='{fusion_config.encoder_type}') "
            f"from {fusion_config.encoder_checkpoint_path} ..."
        )
        model.encoder = build_encoder(fusion_config)

        # Auto-detect projector_in_dim from encoder metadata
        if fusion_config.projector_in_dim == 0:
            fusion_config.projector_in_dim = model.encoder.hidden_dim
            print(
                f"[FusionModel] projector_in_dim auto-detected: "
                f"{fusion_config.projector_in_dim} (from encoder.hidden_dim)"
            )

        # ── Attach PairProjector (trainable) ─────────────────────────────
        model.projector = PairProjector(
            in_dim=fusion_config.projector_in_dim,
            out_dim=fusion_config.projector_out_dim,
            hidden_dim=fusion_config.projector_hidden_dim,
            dtype=fusion_config.dtype,
        )

        # ── Attach SequenceAssembler ──────────────────────────────────────
        vocab = tokenizer.get_vocab()
        model.assembler = SequenceAssembler(
            llm_embed_layer=model.get_input_embeddings(),
            vision_start_token_id=vocab.get(VISION_START_TOKEN, -1),
            vision_end_token_id=vocab.get(VISION_END_TOKEN, -1),
            image_pad_token_id=vocab.get(DEFAULT_IMAGE_TOKEN, -1),
            encoder_tokens_per_image=model.encoder.tokens_per_image,
            encoder_grid_h=model.encoder.grid_h,
            encoder_grid_w=model.encoder.grid_w,
            spatial_merge_size=model.model.visual.spatial_merge_size,
        )

        # ── Freeze pretrained modules; keep only projector trainable ──────
        model._freeze_pretrained()

        n_proj = sum(p.numel() for p in model.projector.parameters() if p.requires_grad)
        print(
            f"[FusionModel] Encoder: {model.encoder.describe()}\n"
            f"[FusionModel] Trainable parameters: {n_proj:,} (projector only)"
        )

        return model

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def _freeze_pretrained(self) -> None:
        """Freeze pretrained modules; keep only projector trainable."""
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.projector.parameters():
            p.requires_grad_(True)

        # visual is inside self.model (Qwen3_5Model), not at top level; always eval.
        self.model.visual.eval()
        self.encoder.eval()

    def train(self, mode: bool = True):
        """Override train() to keep frozen modules in eval mode."""
        super().train(mode)
        if mode:
            if hasattr(self, "model") and hasattr(self.model, "visual"):
                self.model.visual.eval()
            if hasattr(self, "encoder"):
                self.encoder.eval()
        return self

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Optional[Tensor] = None,
        image_grid_thw: Optional[Tensor] = None,
        native_image_grid_thw: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        pixel_values_encoder: Optional[Tensor] = None,   # (B_enc, N_max, C, H, W)
        encoder_n_images: Optional[List[int]] = None,    # actual N per encoder sample
        image_group_indices: Optional[List[Tuple[int, ...]]] = None,
        labels: Optional[Tensor] = None,
        mm_token_type_ids: Optional[Tensor] = None,
        # Legacy V-JEPA pair-mode kwargs (kept for backward compat)
        pixel_values_vjepa: Optional[Tensor] = None,
        vjepa_n_images: Optional[List[int]] = None,
        pixel_values_vjepa_A: Optional[Tensor] = None,
        pixel_values_vjepa_B: Optional[Tensor] = None,
        image_pair_indices: Optional[List[Tuple[int, int]]] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        # ── Normalise legacy V-JEPA kwargs → new generic API ─────────────
        if pixel_values_encoder is None:
            if pixel_values_vjepa is not None:
                pixel_values_encoder = pixel_values_vjepa
                encoder_n_images = vjepa_n_images
            elif pixel_values_vjepa_A is not None and pixel_values_vjepa_B is not None:
                pixel_values_encoder = torch.stack(
                    [pixel_values_vjepa_A, pixel_values_vjepa_B], dim=1
                )
                encoder_n_images = [2] * pixel_values_encoder.shape[0]

        # Normalise group indices (support legacy pair API).
        if image_group_indices is None:
            if image_pair_indices is not None:
                image_group_indices = [tuple(p) for p in image_pair_indices]
            else:
                image_group_indices = []

        # ── Decode phase (generate() with KV cache) ──────────────────────
        past_key_values = kwargs.get("past_key_values", None)
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            outputs = self.model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                image_grid_thw=None,
                mm_token_type_ids=None,
                **kwargs,
            )
            hidden_states = outputs.last_hidden_state
            logits = self.lm_head(hidden_states)
            return CausalLMOutputWithPast(
                loss=None,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

        # ── Prefill phase ─────────────────────────────────────────────────

        # Step 1: Qwen ViT embeddings (frozen, no_grad)
        if pixel_values is not None and native_image_grid_thw is None:
            if image_group_indices:
                raise ValueError("Auxiliary visual blocks require native_image_grid_thw")
            native_image_grid_thw = image_grid_thw
        qwen_visual_embeds: List[Tensor] = []
        if pixel_values is not None and native_image_grid_thw is not None:
            with torch.no_grad():
                qwen_visual_embeds = self._extract_qwen_visual_embeds(
                    pixel_values, native_image_grid_thw,
                )

        # Step 2: Encoder forward (frozen, no_grad) → projector
        num_qwen_images = len(qwen_visual_embeds)
        encoder_per_image: List[Optional[Tensor]] = [None] * num_qwen_images

        if pixel_values_encoder is not None and encoder_n_images:
            encoder_per_image = self._run_encoder_multi(
                pixel_values_encoder, encoder_n_images, image_group_indices, num_qwen_images
            )

        # Step 3: Assemble inputs_embeds
        assembled = self.assembler.assemble(
            input_ids=input_ids,
            attention_mask=attention_mask,
            qwen_visual_embeds=qwen_visual_embeds,
            encoder_visual_embeds=encoder_per_image,
            image_group_indices=image_group_indices,
            labels=labels,
        )

        # Step 4: Qwen backbone forward
        if position_ids is None or position_ids.ndim == 2:
            position_ids = self.model.compute_3d_position_ids(
                input_ids=input_ids,
                inputs_embeds=assembled["inputs_embeds"],
                image_grid_thw=image_grid_thw,
                attention_mask=assembled["attention_mask"],
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )
        if position_ids is not None and (
            position_ids.ndim != 3
            or position_ids.shape[0] not in (3, 4)
            or position_ids.shape[-1] != input_ids.shape[-1]
        ):
            raise ValueError("Qwen3.5 mRoPE position_ids must have shape (3|4, B, L)")
        outputs = self.model(
            input_ids=None,
            inputs_embeds=assembled["inputs_embeds"],
            attention_mask=assembled["attention_mask"],
            position_ids=position_ids,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        # Step 5: Loss
        loss = None
        if assembled.get("labels") is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = assembled["labels"][..., 1:].contiguous()
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _run_encoder_multi(
        self,
        pixel_values_encoder: Tensor,          # (B_enc, N_max, C, H, W)
        encoder_n_images: List[int],           # actual N per sample
        image_group_indices: List[Tuple[int, ...]],
        num_qwen_images: int,
    ) -> List[Optional[Tensor]]:
        """Run encoder + projector for each sample group; return per-image embeddings.

        Samples with the same N are batched together for efficiency.

        For each unique N:
          - Gather all samples with that N into a batch (B_n, N, C, H, W)
          - Build imgs_list: N tensors each (B_n, C, H, W)
          - Run encoder.forward(imgs_list) → (B_n, N*T, D)
          - Run projector → (B_n, N*T, D_llm)
          - Split and assign per-image embeddings

        Returns List[Optional[Tensor]] of length num_qwen_images.
        """
        from collections import defaultdict

        tokens_per_image = self.encoder.tokens_per_image
        encoder_per_image: List[Optional[Tensor]] = [None] * num_qwen_images

        # ── Step 1: Run encoder for all samples (grouped by N) ────────────
        raw_by_sample: dict = {}
        n_to_sample_indices: dict = defaultdict(list)
        for sample_idx, n_imgs in enumerate(encoder_n_images):
            n_to_sample_indices[n_imgs].append(sample_idx)

        for n_imgs, sample_indices in n_to_sample_indices.items():
            batch_imgs = pixel_values_encoder[sample_indices, :n_imgs]  # (B_n, N, C, H, W)
            imgs_list = [batch_imgs[:, i] for i in range(n_imgs)]

            with torch.no_grad():
                enc_raw = self.encoder(imgs_list)  # (B_n, N*T, D)

            for batch_pos, sample_idx in enumerate(sample_indices):
                raw_by_sample[sample_idx] = enc_raw[batch_pos]  # (N*T, D)

        # ── Step 2: Run projector ─────────────────────────────────────────
        for n_imgs, sample_indices in n_to_sample_indices.items():
            stacked_raw = torch.stack(
                [raw_by_sample[idx] for idx in sample_indices], dim=0
            )  # (B_n, N*T, D)

            enc_projected = self.projector(stacked_raw)  # (B_n, N*T, D_llm)

            # Assign per-image embeddings.
            for batch_pos, sample_idx in enumerate(sample_indices):
                group = image_group_indices[sample_idx]
                for img_local_idx, qwen_block_idx in enumerate(group):
                    if qwen_block_idx < num_qwen_images:
                        start = img_local_idx * tokens_per_image
                        end = start + tokens_per_image
                        encoder_per_image[qwen_block_idx] = enc_projected[batch_pos, start:end]

        return encoder_per_image

    def _extract_qwen_visual_embeds(self, pixel_values, qwen_grid_thw):
        """Run Qwen ViT+merger; return list of (N_i, D) tensors per image."""
        image_outputs = self.get_image_features(pixel_values, qwen_grid_thw)
        return list(image_outputs.pooler_output)

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: Optional[Tensor] = None,
        **model_kwargs,
    ):
        has_visual_inputs = model_kwargs.get("native_image_grid_thw") is not None
        if expand_size > 1 and has_visual_inputs:
            raise ValueError(
                "Beam expansion and multiple return sequences are not supported by the fusion model"
            )
        return super()._expand_inputs_for_generation(
            expand_size=expand_size,
            is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids,
            **model_kwargs,
        )

    # ------------------------------------------------------------------
    # Optimizer interface
    # ------------------------------------------------------------------

    def trainable_parameters(self):
        """Yield all trainable parameters (projector only)."""
        return self.projector.parameters()

    def named_trainable_parameters(self):
        """Yield (name, param) for all trainable parameters (projector only)."""
        for name, p in self.projector.named_parameters():
            yield f"projector.{name}", p

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------

    def save_projector(self, save_dir: str) -> None:
        """Save the projector state_dict."""
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "projector.pt")

        payload = {
            "projector_state_dict": self.projector.state_dict(),
            "encoder_type": self.fusion_config.encoder_type,
            "mrope_policy": AUXILIARY_MROPE_POLICY,
            "spatial_merge_size": self.model.visual.spatial_merge_size,
            "encoder_grid": [1, self.encoder.grid_h, self.encoder.grid_w],
            "config": {
                "in_dim": self.fusion_config.projector_in_dim,
                "out_dim": self.fusion_config.projector_out_dim,
                "hidden_dim": self.fusion_config.projector_hidden_dim,
            },
        }

        torch.save(payload, path)
        print(f"[FusionModel] Saved projector to {path}")

    def load_projector(self, save_dir: str) -> None:
        """Load projector state_dict from checkpoint."""
        from model.pair_projector import PairProjector

        path = os.path.join(save_dir, "projector.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        policy = ckpt.get("mrope_policy")
        if policy is not None and policy != AUXILIARY_MROPE_POLICY:
            raise ValueError(f"Unsupported projector mRoPE policy: {policy}")
        if policy is not None:
            expected_merge = self.model.visual.spatial_merge_size
            expected_grid = [1, self.encoder.grid_h, self.encoder.grid_w]
            if ckpt.get("spatial_merge_size") != expected_merge or ckpt.get("encoder_grid") != expected_grid:
                raise ValueError("Projector mRoPE geometry does not match the current model")

        ckpt_config = ckpt.get("config", {})

        ckpt_in_dim = ckpt_config.get("in_dim", 0)
        if ckpt_in_dim == 0:
            ckpt_in_dim = self.encoder.hidden_dim
            print(
                f"[FusionModel] checkpoint in_dim=0 (legacy), "
                f"falling back to encoder.hidden_dim={ckpt_in_dim}"
            )

        try:
            current_in_dim = next(
                p.shape[-1]
                for n, p in self.projector.named_parameters()
                if "norm_in" in n and "weight" in n
            )
        except StopIteration:
            current_in_dim = self.fusion_config.projector_in_dim

        if current_in_dim != ckpt_in_dim:
            print(
                f"[FusionModel] Rebuilding projector: "
                f"in_dim {current_in_dim}->{ckpt_in_dim}"
            )
            self.projector = PairProjector(
                in_dim=ckpt_in_dim,
                out_dim=ckpt_config.get("out_dim", self.fusion_config.projector_out_dim),
                hidden_dim=ckpt_config.get("hidden_dim", self.fusion_config.projector_hidden_dim),
                dtype=self.fusion_config.dtype,
            )
            device = next(self.parameters()).device
            self.projector = self.projector.to(device)
            self.fusion_config.projector_in_dim = ckpt_in_dim

        projector_state = dict(ckpt["projector_state_dict"])
        schedule_alpha = projector_state.pop("schedule_alpha", None)
        self.projector.load_state_dict(projector_state)
        if schedule_alpha is not None:
            print(
                f"[FusionModel] Ignored legacy schedule_alpha={schedule_alpha.item():.4f}; "
                "the current projector has no alpha gate."
            )
        print(f"[FusionModel] Loaded projector from {path}")


# ---------------------------------------------------------------------------
# Backward-compat alias (old name used in train_diff.py imports)
# ---------------------------------------------------------------------------
Qwen35VJEPAFusionModel = Qwen35FusionModel
