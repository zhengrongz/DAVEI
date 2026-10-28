"""
PairCollator: collate function for DifferencePerceptionDataset.

Design (v3 — "multi-image V-JEPA" approach):
=============================================

Token sequence layout for a sample with N images (N >= 2, V-JEPA enabled):

    <|vision_start|><|image_pad|>×N_qwen_0<|vision_end|>   ← Qwen ViT block 0
    <|vision_start|><|image_pad|>×576<|vision_end|>         ← V-JEPA block 0
    <|vision_start|><|image_pad|>×N_qwen_1<|vision_end|>   ← Qwen ViT block 1
    <|vision_start|><|image_pad|>×576<|vision_end|>         ← V-JEPA block 1
    ...
    <|vision_start|><|image_pad|>×N_qwen_{N-1}<|vision_end|>   ← Qwen ViT block N-1
    <|vision_start|><|image_pad|>×576<|vision_end|>             ← V-JEPA block N-1
    <question text>

Each Qwen ViT block is immediately followed by its V-JEPA block (interleaved).
The Qwen processor only sees the N Qwen images; V-JEPA placeholder blocks are
inserted after each Qwen vision_end token.

V-JEPA runs a single 2N-frame forward pass [img0,img0, img1,img1, ..., imgN-1,imgN-1]
so every image's tokens are cross-attended with all others.

The combined image_grid_thw interleaves Qwen and auxiliary mRoPE grids:
    [qwen_grid_0, aux_grid_0, qwen_grid_1, aux_grid_1, ..., qwen_grid_{N-1}, aux_grid_{N-1}]
For V-JEPA, aux_grid = [1, 48, 48], which Qwen's merge size 2 maps to 24×24 = 576 positions.

Output dict (sent to Qwen35VJEPAFusionModel.forward):
    input_ids            : (B, L)
    attention_mask       : (B, L)
    labels               : (B, L)
    mm_token_type_ids    : (B, L)
    pixel_values         : (total_qwen_patches, C)  — Qwen format
    image_grid_thw       : (total_blocks, 3)         — interleaved Qwen+aux mRoPE grids
    native_image_grid_thw: (total_images, 3)         — raw grids used only by Qwen ViT
    pixel_values_vjepa   : (B_vjepa, N_max, 3, 384, 384) or None
                           Stacked V-JEPA tensors; samples with fewer images are
                           zero-padded to N_max along dim 1.
    vjepa_n_images       : List[int]  — actual N per vjepa sample (for unpadding)
    image_group_indices  : List[Tuple[int, ...]]  — Qwen-block indices per sample group
    task_types           : List[str]
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch import Tensor

from constants import (
    IGNORE_INDEX,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    VISION_START_TOKEN,
    VISION_END_TOKEN,
)
from dataset.data_utils import (
    get_image_info,
    get_mm_token_type_ids,
    pad_sequence,
    replace_image_tokens,
)
from model.sequence_assembler import VJEPA_TOKENS_PER_IMAGE, VJEPA_GRID_H, VJEPA_GRID_W


class PairCollator:
    """Collate function for DaVEI training.

    Parameters
    ----------
    processor : ProcessorMixin
        Qwen3.5 processor (handles tokenization + Qwen image preprocessing).
    vjepa_preprocessor : callable or None
        Callable: PIL Image → (C, H, W) Tensor (encoder-specific norm).
        If None, second-encoder path is disabled for all samples.
    image_patch_size : int
        Qwen ViT patch size (used by get_image_info). Default 14.
    image_min_pixels : int
        Minimum pixel count for Qwen dynamic resolution.
    image_max_pixels : int
        Maximum pixel count for Qwen dynamic resolution.
    image_resized_w : int or None
        Fixed resize width for Qwen (None = dynamic).
    image_resized_h : int or None
        Fixed resize height for Qwen (None = dynamic).
    encoder_tokens_per_image : int
        Number of patch tokens per image from the second encoder.
        Default 576 (V-JEPA ViT-L/16 at 384px). Pass encoder.tokens_per_image
        when using a different encoder (e.g. 196 for DINOv3 ViT-L/16 at 224px).
    encoder_grid : list[int]
        Grid descriptor [T, H, W] for the second encoder's vision blocks.
        Default [1, 24, 24] (V-JEPA). Pass [1, grid_h, grid_w] for other encoders.
    """

    def __init__(
        self,
        processor,
        vjepa_preprocessor: Optional[Callable] = None,
        image_patch_size: int = 14,
        image_min_pixels: int = 3136,
        image_max_pixels: int = 12845056,
        image_resized_w: Optional[int] = None,
        image_resized_h: Optional[int] = None,
        padding_side: str = "right",
        system_prompt: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        encoder_tokens_per_image: int = VJEPA_TOKENS_PER_IMAGE,
        encoder_grid: Optional[list] = None,
    ):
        self.processor = processor
        self.vjepa_preprocessor = vjepa_preprocessor
        self.image_patch_size = image_patch_size
        self.image_min_pixels = image_min_pixels
        self.image_max_pixels = image_max_pixels
        self.image_resized_w = image_resized_w
        self.image_resized_h = image_resized_h
        self.padding_side = padding_side  # "right" for training, "left" for inference
        self.system_prompt = system_prompt  # None = no system turn (training default)
        # Mirrors Qwen3.5 chat template's add_generation_prompt + enable_thinking logic.
        # Only takes effect during inference (when target is empty).
        #   None  → no thinking prefix appended (default; matches training data without <think>)
        #   True  → append "<think>\n"              (model reasons before answering)
        #   False → append "<think>\n\n</think>\n\n" (force-skip thinking block)
        self.enable_thinking = enable_thinking
        self.pad_token_id = processor.tokenizer.pad_token_id
        self.encoder_tokens_per_image = encoder_tokens_per_image
        self.encoder_grid = encoder_grid if encoder_grid is not None else [1, VJEPA_GRID_H, VJEPA_GRID_W]
        self.spatial_merge_size = processor.image_processor.merge_size
        if len(self.encoder_grid) != 3 or torch.tensor(self.encoder_grid).prod().item() != encoder_tokens_per_image:
            raise ValueError("Encoder grid must describe exactly encoder_tokens_per_image tokens")

    def __call__(self, examples: List[Dict]) -> Dict:
        """Collate a list of samples from DifferencePerceptionDataset.

        Parameters
        ----------
        examples : List[Dict]
            Each dict has keys: task_type, image_paths, is_pair, prompt,
            target, pil_images.

        Returns
        -------
        Dict ready to be passed to Qwen35VJEPAFusionModel.forward().
        """
        batch_input_ids: List[Tensor] = []
        batch_labels: List[Tensor] = []
        batch_mm_token_type_ids: List[Tensor] = []
        batch_pixel_values: List[Tensor] = []
        batch_image_grid_thw: List[Tensor] = []
        batch_native_image_grid_thw: List[Tensor] = []
        batch_vjepa_imgs: List[List[Tensor]] = []   # per vjepa-sample: list of N tensors
        vjepa_n_images: List[int] = []              # actual N per vjepa sample
        image_group_indices: List[Tuple[int, ...]] = []
        task_types: List[str] = []

        # global_qwen_block_idx tracks the index of each Qwen-ViT vision block
        # across the whole batch (used to build image_group_indices).
        global_qwen_block_idx = 0

        for sample in examples:
            task_type = sample["task_type"]
            is_pair = sample["is_pair"]
            pil_images = sample["pil_images"]
            prompt = sample["prompt"]
            target = sample["target"]

            task_types.append(task_type)

            # ---------------------------------------------------------------- #
            # Build conversation text (Qwen-only prompt, no V-JEPA blocks).    #
            # V-JEPA placeholder tokens are inserted AFTER Qwen processor runs,#
            # so the processor only sees the 2 Qwen images it expects.         #
            # ---------------------------------------------------------------- #
            use_vjepa = is_pair and self.vjepa_preprocessor is not None and len(pil_images) >= 2

            # Per-sample system prompt takes priority over the global one.
            effective_system = sample.get("system", None) or self.system_prompt
            system_turn = (
                f"{DEFAULT_IM_START_TOKEN}system\n"
                f"{effective_system.strip()}"
                f"{DEFAULT_IM_END_TOKEN}\n"
            ) if effective_system else ""

            # Thinking prefix: only appended during inference (target is empty),
            # and only when enable_thinking is explicitly set (not None).
            # Mirrors Qwen3.5 chat template's add_generation_prompt + enable_thinking:
            #   None  → no prefix  (training data has no <think>; keep consistent)
            #   True  → "<think>\n"
            #   False → "<think>\n\n</think>\n\n"
            is_inference = (target == "" or target is None)
            if is_inference and self.enable_thinking is not None:
                generation_prompt = (
                    "<think>\n\n</think>\n\n" if not self.enable_thinking else "<think>\n"
                )
            else:
                generation_prompt = ""

            # ---------------------------------------------------------------- #
            # Normal mode: Qwen ViT + (optionally) V-JEPA.                     #
            # Replace LLAVA-style <image> tokens with Qwen vision tokens        #
            # so that the Qwen processor can correctly expand them into         #
            # <|vision_start|><|image_pad|>×N<|vision_end|> sequences.         #
            # ---------------------------------------------------------------- #
            qwen_prompt = replace_image_tokens(prompt.strip())
            user_text = (
                f"{system_turn}"
                f"{DEFAULT_IM_START_TOKEN}user\n"
                f"{qwen_prompt}"
                f"{DEFAULT_IM_END_TOKEN}\n"
                f"{DEFAULT_IM_START_TOKEN}assistant\n"
                f"{generation_prompt}"
            )
            response_text = f"{target}{DEFAULT_IM_END_TOKEN}\n" if not is_inference else ""

            # ---------------------------------------------------------------- #
            # Qwen image preprocessing.                                         #
            # ---------------------------------------------------------------- #
            qwen_images = []
            for pil_img in pil_images:
                img_input = get_image_info(
                    pil_img,
                    self.image_min_pixels,
                    self.image_max_pixels,
                    self.image_resized_w,
                    self.image_resized_h,
                    self.image_patch_size,
                )
                qwen_images.append(img_input)

            # Tokenize with Qwen processor (only Qwen images).
            if qwen_images:
                inputs = self.processor(
                    text=[user_text],
                    images=qwen_images,
                    padding=False,
                    do_resize=False,
                    return_tensors="pt",
                )
                prompt_input_ids = inputs["input_ids"]
                prompt_mm_token_type_ids = get_mm_token_type_ids(inputs, prompt_input_ids)
                qwen_pixel_values = inputs["pixel_values"]
                qwen_grid_thw = inputs["image_grid_thw"]  # (n_images, 3)
            else:
                prompt_input_ids = self.processor.tokenizer(
                    user_text, add_special_tokens=False, padding=False, return_tensors="pt"
                )["input_ids"]
                prompt_mm_token_type_ids = torch.zeros_like(prompt_input_ids, dtype=torch.long)
                qwen_pixel_values = None
                qwen_grid_thw = None

            # ---------------------------------------------------------------- #
            # Insert V-JEPA placeholder tokens into input_ids (post-processor).#
            # For pair samples: after each <|vision_end|> of a Qwen block,     #
            # insert <|vision_start|><|image_pad|>×576<|vision_end|>.          #
            # ---------------------------------------------------------------- #
            if use_vjepa:
                prompt_input_ids, prompt_mm_token_type_ids = self._insert_vjepa_tokens(
                    prompt_input_ids, prompt_mm_token_type_ids
                )

            if response_text:
                response_input_ids = self.processor.tokenizer(
                    response_text, add_special_tokens=False, padding=False, return_tensors="pt"
                )["input_ids"]
                response_mm_token_type_ids = torch.zeros_like(response_input_ids, dtype=torch.long)
                input_ids = torch.cat([prompt_input_ids, response_input_ids], dim=1).squeeze(0)
                mm_token_type_ids = torch.cat(
                    [prompt_mm_token_type_ids, response_mm_token_type_ids], dim=1
                ).squeeze(0)
                labels = torch.cat(
                    [
                        torch.full((prompt_input_ids.shape[1],), IGNORE_INDEX, dtype=torch.long),
                        response_input_ids.squeeze(0),
                    ],
                    dim=0,
                )
            else:
                # Inference: no response, input_ids is prompt only.
                input_ids = prompt_input_ids.squeeze(0)
                mm_token_type_ids = prompt_mm_token_type_ids.squeeze(0)
                labels = torch.full((input_ids.shape[0],), IGNORE_INDEX, dtype=torch.long)

            batch_input_ids.append(input_ids)
            batch_labels.append(labels)
            batch_mm_token_type_ids.append(mm_token_type_ids)

            # ---------------------------------------------------------------- #
            # Build image_grid_thw.                                             #
            # Interleaved layout: [qwen_0, vjepa_0, qwen_1, vjepa_1, ...]     #
            # ---------------------------------------------------------------- #
            n_images = len(pil_images)
            if use_vjepa:
                temporal, encoder_h, encoder_w = self.encoder_grid
                auxiliary_grid_row = torch.tensor(
                    [temporal, encoder_h * self.spatial_merge_size, encoder_w * self.spatial_merge_size],
                    dtype=torch.long,
                )

                if qwen_grid_thw is not None:
                    interleaved_rows = []
                    for i in range(n_images):
                        interleaved_rows.append(qwen_grid_thw[i])
                        interleaved_rows.append(auxiliary_grid_row)
                    combined_grid = torch.stack(interleaved_rows, dim=0)
                    self._validate_visual_layout(
                        prompt_mm_token_type_ids, combined_grid,
                    )
                    batch_image_grid_thw.append(combined_grid)
                    batch_native_image_grid_thw.append(qwen_grid_thw)
                    batch_pixel_values.append(qwen_pixel_values)

                # V-JEPA pixel values: preprocess each image
                vjepa_tensors = [
                    self.vjepa_preprocessor(pil_img)  # (3, 384, 384)
                    for pil_img in pil_images
                ]
                batch_vjepa_imgs.append(vjepa_tensors)
                vjepa_n_images.append(n_images)

                # Record group indices (per-image index in the batch).
                group_indices = tuple(
                    global_qwen_block_idx + i for i in range(n_images)
                )
                image_group_indices.append(group_indices)

            else:
                if qwen_grid_thw is not None:
                    self._validate_visual_layout(
                        prompt_mm_token_type_ids, qwen_grid_thw,
                    )
                    batch_image_grid_thw.append(qwen_grid_thw)
                    batch_native_image_grid_thw.append(qwen_grid_thw)
                    batch_pixel_values.append(qwen_pixel_values)

            global_qwen_block_idx += n_images

        # -------------------------------------------------------------------- #
        # Pad sequences.                                                         #
        # -------------------------------------------------------------------- #
        input_ids_padded = pad_sequence(
            batch_input_ids, padding_side=self.padding_side, padding_value=self.pad_token_id
        )
        attention_mask = (input_ids_padded != self.pad_token_id).long()
        labels_padded = pad_sequence(
            batch_labels, padding_side=self.padding_side, padding_value=IGNORE_INDEX
        )
        mm_token_type_ids_padded = pad_sequence(
            batch_mm_token_type_ids, padding_side=self.padding_side, padding_value=0
        )

        result: Dict = {
            "input_ids": input_ids_padded,
            "attention_mask": attention_mask,
            "labels": labels_padded,
            "mm_token_type_ids": mm_token_type_ids_padded,
            "image_group_indices": image_group_indices,
            "task_types": task_types,
        }

        # Qwen pixel values (all images in batch concatenated).
        if batch_pixel_values:
            result["pixel_values"] = torch.cat(batch_pixel_values, dim=0)
            result["image_grid_thw"] = torch.cat(batch_image_grid_thw, dim=0)
            result["native_image_grid_thw"] = torch.cat(batch_native_image_grid_thw, dim=0)

        # V-JEPA pixel values: pad to N_max along dim 1 and stack.
        if batch_vjepa_imgs:
            n_max = max(vjepa_n_images)
            # Each entry in batch_vjepa_imgs is a list of N_i tensors (3, 384, 384).
            # Stack each sample to (N_i, 3, 384, 384), then zero-pad to (N_max, 3, 384, 384).
            padded_samples = []
            for vjepa_tensors in batch_vjepa_imgs:
                sample_stack = torch.stack(vjepa_tensors, dim=0)  # (N_i, 3, 384, 384)
                if sample_stack.shape[0] < n_max:
                    pad = torch.zeros(
                        n_max - sample_stack.shape[0], *sample_stack.shape[1:],
                        dtype=sample_stack.dtype,
                    )
                    sample_stack = torch.cat([sample_stack, pad], dim=0)
                padded_samples.append(sample_stack)
            result["pixel_values_vjepa"] = torch.stack(padded_samples, dim=0)  # (B_vjepa, N_max, 3, 384, 384)
            result["vjepa_n_images"] = vjepa_n_images
        else:
            result["pixel_values_vjepa"] = None
            result["vjepa_n_images"] = []

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_visual_layout(
        self,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> None:
        modality_ids = mm_token_type_ids.squeeze(0).tolist()
        run_lengths = []
        run_start = None
        for index, modality in enumerate(modality_ids + [0]):
            if modality == 1 and run_start is None:
                run_start = index
            elif modality != 1 and run_start is not None:
                run_lengths.append(index - run_start)
                run_start = None

        merge = self.spatial_merge_size
        expected_lengths = []
        for temporal, height, width in image_grid_thw.tolist():
            if height % merge or width % merge:
                raise ValueError("Visual mRoPE grids must be divisible by spatial_merge_size")
            expected_lengths.append(temporal * height * width // (merge * merge))
        if run_lengths != expected_lengths:
            raise ValueError(
                f"Visual modality runs {run_lengths} do not match mRoPE grids {expected_lengths}"
            )

    def _insert_vjepa_tokens(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Insert V-JEPA placeholder blocks after each Qwen vision block.

        For a pair sample with 2 Qwen vision blocks, the output sequence is:
            <qwen_A> <vjepa_A> <qwen_B> <vjepa_B>

        Where:
            <qwen_X>  = <|vision_start|><|image_pad|>×N<|vision_end|>
            <vjepa_X> = <|vision_start|><|image_pad|>×576<|vision_end|>

        Parameters
        ----------
        input_ids : (1, L) tensor
        mm_token_type_ids : (1, L) tensor

        Returns
        -------
        (1, L') input_ids and (1, L') mm_token_type_ids with interleaved V-JEPA blocks.
        """
        tokenizer = self.processor.tokenizer
        vocab = tokenizer.get_vocab()

        vision_start_id = vocab.get(VISION_START_TOKEN, -1)
        vision_end_id   = vocab.get(VISION_END_TOKEN, -1)
        image_pad_id    = vocab.get(DEFAULT_IMAGE_TOKEN, -1)

        # One encoder block: [vision_start, pad×T, vision_end]
        vjepa_block_ids = torch.tensor(
            [vision_start_id] + [image_pad_id] * self.encoder_tokens_per_image + [vision_end_id],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )  # (578,)
        vjepa_block_mm = torch.cat([
            torch.zeros(1, dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device),
            torch.ones(
                self.encoder_tokens_per_image,
                dtype=mm_token_type_ids.dtype,
                device=mm_token_type_ids.device,
            ),
            torch.zeros(1, dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device),
        ])

        ids = input_ids.squeeze(0)        # (L,)
        mm  = mm_token_type_ids.squeeze(0)  # (L,)

        # Find all vision_end positions (one per Qwen block).
        vision_end_positions = (ids == vision_end_id).nonzero(as_tuple=True)[0].tolist()

        # Insert a V-JEPA block after each vision_end, back-to-front to preserve indices.
        new_ids_parts = []
        new_mm_parts  = []
        prev = 0
        for ve_pos in vision_end_positions:
            # Slice up to and including vision_end
            new_ids_parts.append(ids[prev:ve_pos + 1])
            new_mm_parts.append(mm[prev:ve_pos + 1])
            # Insert V-JEPA block
            new_ids_parts.append(vjepa_block_ids)
            new_mm_parts.append(vjepa_block_mm)
            prev = ve_pos + 1

        # Append remaining tokens after the last vision_end
        new_ids_parts.append(ids[prev:])
        new_mm_parts.append(mm[prev:])

        new_ids = torch.cat(new_ids_parts, dim=0)
        new_mm  = torch.cat(new_mm_parts,  dim=0)

        return new_ids.unsqueeze(0), new_mm.unsqueeze(0)

