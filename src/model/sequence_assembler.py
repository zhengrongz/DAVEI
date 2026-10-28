"""
SequenceAssembler: assembles the final inputs_embeds for the LLM by
replacing <|image_pad|> placeholders with the correct visual embeddings.

Design (v4 — encoder-agnostic):
================================

Token sequence layout for a sample with N images:

    <|vision_start|><|image_pad|>×N_0<|vision_end|>   ← Qwen ViT block 0  (block 0)
    <|vision_start|><|image_pad|>×T  <|vision_end|>   ← Encoder block 0   (block 1)
    <|vision_start|><|image_pad|>×N_1<|vision_end|>   ← Qwen ViT block 1  (block 2)
    <|vision_start|><|image_pad|>×T  <|vision_end|>   ← Encoder block 1   (block 3)
    ...
    <question text>

where T = encoder_tokens_per_image (e.g. 576 for V-JEPA ViT-L/16 at 384px).

Replacement logic (vision block index within a sample):
  - even blocks (0, 2, 4, ...) → Qwen ViT embeddings
  - odd  blocks (1, 3, 5, ...) → Encoder embeddings

For single-image samples only one vision block is present (block 0 → Qwen ViT).

The assembler uses masked_scatter (same as Qwen's own forward) to write
embeddings into the pre-allocated inputs_embeds tensor.  The order of
image_pad tokens in input_ids exactly matches the order of embeddings in
the flat visual embed sequence built by _build_visual_embed_sequence().

image_grid_thw order (set by PairCollator):
    [qwen_grid_0, enc_grid_0, qwen_grid_1, enc_grid_1, ..., qwen_grid_{N-1}, enc_grid_{N-1}]
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Backward-compat constants (V-JEPA ViT-L/16 defaults at 384px)
# ---------------------------------------------------------------------------
# Kept so that existing collators / eval scripts that do:
#   from model.sequence_assembler import VJEPA_TOKENS_PER_IMAGE
# continue to work without modification.
# New code should read tokens_per_image / grid_h / grid_w from the encoder
# instance (BaseEncoderModule) and pass them into the collator constructor.
VJEPA_TOKENS_PER_IMAGE = 576
VJEPA_GRID_H = 24
VJEPA_GRID_W = 24


class SequenceAssembler:
    """Replace <|image_pad|> placeholders with Qwen-ViT and encoder embeddings.

    Parameters
    ----------
    llm_embed_layer : nn.Embedding
        The LLM's token embedding layer (model.get_input_embeddings()).
    vision_start_token_id : int
        Token id for <|vision_start|>.
    vision_end_token_id : int
        Token id for <|vision_end|>.
    image_pad_token_id : int
        Token id for <|image_pad|>.
    encoder_tokens_per_image : int
        Number of patch tokens per image produced by the second encoder.
        E.g. 576 for V-JEPA ViT-L/16 at 384px (24×24).
        This must match the number of <|image_pad|> tokens written for each
        encoder vision block by the collator.
    encoder_grid_h : int
        Spatial grid height for the encoder (used by make_encoder_grid_thw).
    encoder_grid_w : int
        Spatial grid width for the encoder.
    """

    def __init__(
        self,
        llm_embed_layer: nn.Module,
        vision_start_token_id: int,
        vision_end_token_id: int,
        image_pad_token_id: int,
        encoder_tokens_per_image: int,
        encoder_grid_h: int,
        encoder_grid_w: int,
        spatial_merge_size: int,
    ):
        self.embed_layer = llm_embed_layer
        self.vision_start_id = vision_start_token_id
        self.vision_end_id = vision_end_token_id
        self.image_pad_id = image_pad_token_id
        self.encoder_tokens_per_image = encoder_tokens_per_image
        self.encoder_grid_h = encoder_grid_h
        self.encoder_grid_w = encoder_grid_w
        self.spatial_merge_size = spatial_merge_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assemble(
        self,
        input_ids: Tensor,                              # (B, L)
        attention_mask: Tensor,                         # (B, L)
        qwen_visual_embeds: List[Tensor],               # per Qwen-ViT block, each (N_i, D)
        encoder_visual_embeds: List[Optional[Tensor]],  # per physical image; None for single-image
        image_group_indices: List[Tuple[int, ...]],     # Qwen-block indices per group
        labels: Optional[Tensor] = None,                # (B, L)
    ) -> Dict[str, Tensor]:
        """Replace image_pad placeholders and return inputs_embeds.

        Parameters
        ----------
        input_ids : (B, L)
            Token ids. Each encoder sample has two vision blocks per image
            (Qwen block + encoder block). Single-image samples have one.
        attention_mask : (B, L)
        qwen_visual_embeds : List[Tensor]
            One tensor per Qwen-ViT vision block across the whole batch,
            in the order they appear in input_ids. Shape: (N_i, D).
        encoder_visual_embeds : List[Optional[Tensor]]
            One entry per physical image (same indexing as qwen_visual_embeds).
            For encoder images: (encoder_tokens_per_image, D). For single images: None.
        image_group_indices : List[Tuple[int, ...]]
            Each tuple gives the Qwen-block indices of all images in a group.
        labels : (B, L) or None

        Returns
        -------
        Dict with keys:
            'inputs_embeds' : (B, L, D)
            'attention_mask': (B, L)   — unchanged
            'labels'        : (B, L) or None — image_pad positions set to -100
        """
        B, L = input_ids.shape
        device = input_ids.device

        # 1. Embed all tokens (text + placeholders).
        with torch.no_grad():
            inputs_embeds = self.embed_layer(input_ids)  # (B, L, D)

        # 2. Build the flat list of all visual embeddings in sequence order.
        all_visual_embeds = self._build_visual_embed_sequence(
            qwen_visual_embeds, encoder_visual_embeds, image_group_indices,
        )

        if all_visual_embeds is not None:
            image_pad_mask = (input_ids == self.image_pad_id)  # (B, L)
            if int(image_pad_mask.sum()) != all_visual_embeds.shape[0]:
                raise ValueError("Visual feature count does not match image placeholders")
            image_pad_mask_3d = image_pad_mask.unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(
                image_pad_mask_3d,
                all_visual_embeds.to(device=device, dtype=inputs_embeds.dtype),
            )

        # 3. Mask labels at image_pad positions.
        result: Dict[str, Tensor] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
        }
        if labels is not None:
            labels = labels.clone()
            image_pad_mask = (input_ids == self.image_pad_id)
            labels[image_pad_mask] = -100
            result["labels"] = labels

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_visual_embed_sequence(
        self,
        qwen_visual_embeds: List[Tensor],
        encoder_visual_embeds: List[Optional[Tensor]],
        image_group_indices: List[Tuple[int, ...]],
    ) -> Optional[Tensor]:
        """Concatenate all visual embeddings in the order they appear in input_ids.

        Interleaved layout:
          For each Qwen-ViT block, immediately followed by its encoder block
          (if the image belongs to an encoder group).

          For a group sample with N images:
            [qwen_0, enc_0, qwen_1, enc_1, ..., qwen_{N-1}, enc_{N-1}]

          For a single-image sample:
            [qwen_0]

        Returns a 1-D flat tensor of shape (total_visual_tokens, D), or None
        if there are no visual tokens.
        """
        if not qwen_visual_embeds:
            return None

        # Build set of all image indices that belong to an encoder group.
        grouped_indices: set[int] = set()
        for group in image_group_indices:
            for idx in group:
                grouped_indices.add(idx)

        parts: List[Tensor] = []
        for i, qwen_emb in enumerate(qwen_visual_embeds):
            parts.append(qwen_emb)  # (N_i, D)
            if i in grouped_indices and encoder_visual_embeds[i] is not None:
                parts.append(encoder_visual_embeds[i])  # (encoder_tokens_per_image, D)

        return torch.cat(parts, dim=0)  # (total, D)

    def make_encoder_grid_thw(self, n_images: int, device: torch.device) -> Tensor:
        """Return image_grid_thw entries for encoder blocks.

        Each encoder block uses Qwen's pre-merge grid
        [1, grid_h * merge, grid_w * merge].
        Returns shape (n_images, 3) — one row per encoder block.

        This should be concatenated with the Qwen image_grid_thw before
        passing to compute_3d_position_ids.
        """
        row = torch.tensor(
            [
                1,
                self.encoder_grid_h * self.spatial_merge_size,
                self.encoder_grid_w * self.spatial_merge_size,
            ],
            dtype=torch.long, device=device,
        )
        return row.unsqueeze(0).expand(n_images, -1).contiguous()

    # ------------------------------------------------------------------
    # Backward-compat static method (old name used in some eval scripts)
    # ------------------------------------------------------------------

    @staticmethod
    def make_vjepa_grid_thw(n_images: int, device: torch.device) -> Tensor:
        """Deprecated: use make_encoder_grid_thw() instead.

        Kept for backward compatibility with Qwen3.5's default merge size 2.
        Returns [1, 48, 48] rows for 576 post-merge V-JEPA tokens.
        """
        row = torch.tensor([1, 48, 48], dtype=torch.long, device=device)
        return row.unsqueeze(0).expand(n_images, -1).contiguous()
