"""
DifferencePerceptionDataset: dataset for DaVEI training.

Supports:
  - Image pair tasks (pair_taxonomy_cls, pair_op_cls, pair_diff_caption, ...)
  - Single-image tasks (single_vqa, single_caption, ...)
  - Mixed batches of both types

Data format (JSON):
    [
      {
        "task_type": "pair_taxonomy_cls",
        "image": ["path/to/img_A.jpg", "path/to/img_B.jpg"],
        "conversations": [
          {"from": "human", "value": "<image><image>What changed?"},
          {"from": "gpt", "value": "The position of the object changed."}
        ]
      },
      {
        "task_type": "single_vqa",
        "image": ["path/to/img.jpg"],
        "conversations": [
          {"from": "human", "value": "<image>What is in the image?"},
          {"from": "gpt", "value": "A cat."}
        ]
      }
    ]

The dataset returns raw sample dicts; the PairCollator handles all
preprocessing (Qwen processor + V-JEPA preprocessor).
"""

from __future__ import annotations

import copy
import os
from typing import Dict, List, Optional

import torch
import ujson as json
from PIL import Image
from torch.utils.data import Dataset

from constants import IGNORE_INDEX, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from dataset.data_utils import llava_to_openai, get_image_info, get_qwen_multimodal_settings


# Task types that involve image pairs.
PAIR_TASK_TYPES = {
    "pair_taxonomy_cls",
    "pair_op_cls",
    "pair_diff_caption",
    "pair_binary",
    "pair_mcq",
    "pair_open",
    "pair_rank",
}


class DifferencePerceptionDataset(Dataset):
    """Dataset for difference perception training (DaVEI).

    Parameters
    ----------
    data_path : str or list
        Path to a JSON file (list of samples) or a pre-loaded list.
    processor : ProcessorMixin
        Qwen3.5 processor (for tokenization and Qwen image preprocessing).
    data_args : DataArguments
        Data configuration (image_folder, image_min/max_pixels, etc.).
    model_id : str
        Model identifier (used to determine model-specific settings).
    vjepa_preprocessor : callable or None
        Callable that converts a PIL Image to a (3, 384, 384) tensor
        with ImageNet normalization. If None, V-JEPA path is disabled.
    """

    def __init__(
        self,
        data_path,
        processor,
        data_args,
        model_id: str,
        vjepa_preprocessor=None,
    ):
        super().__init__()

        if isinstance(data_path, str):
            self.list_data_dict = json.load(open(data_path, "r"))
        else:
            self.list_data_dict = data_path

        self.processor = processor
        self.data_args = data_args
        self.model_id = model_id
        self.vjepa_preprocessor = vjepa_preprocessor

        self.image_min_pixel = data_args.image_min_pixels
        self.image_max_pixel = data_args.image_max_pixels
        self.image_resized_w = data_args.image_resized_width
        self.image_resized_h = data_args.image_resized_height

        self.model_type, self.image_patch_size, _ = get_qwen_multimodal_settings(model_id)

    def __len__(self) -> int:
        return len(self.list_data_dict)

    def __getitem__(self, idx: int) -> Dict:
        """Return a raw sample dict.

        Returns
        -------
        Dict with keys:
            task_type : str
            image_paths : List[str]
            is_pair : bool
            prompt : str
            target : str
            pil_images : List[PIL.Image]  — loaded PIL images
        """
        source = self.list_data_dict[idx]

        task_type = source.get("task_type", None)
        sample_image_folder = source.get("_image_folder", self.data_args.image_folder)

        # Load image paths.
        image_files = source.get("image", [])
        if isinstance(image_files, str):
            image_files = [image_files]

        image_paths = []
        pil_images = []
        for img_file in image_files:
            if not os.path.exists(img_file):
                if not img_file.startswith("http") and sample_image_folder is not None:
                    img_file = os.path.join(sample_image_folder, img_file)
            image_paths.append(img_file)
            try:
                img = Image.open(img_file).convert("RGB")
                pil_images.append(img)
            except Exception as e:
                # Return a dummy 1×1 image on error.
                print(f"[DifferencePerceptionDataset] Warning: failed to load {img_file}: {e}")
                pil_images.append(Image.new("RGB", (1, 1)))

        # If task_type is missing, infer from image count:
        # >=2 images → treat as pair_mcq (V-JEPA path enabled).
        # 1 image    → treat as single_vqa.
        # This handles datasets that don't have an explicit task_type field.
        if task_type is None:
            task_type = "pair_mcq" if len(pil_images) >= 2 else "single_vqa"

        is_pair = (task_type in PAIR_TASK_TYPES) and (len(pil_images) >= 2)

        # Parse conversations.
        conversations = llava_to_openai(source.get("conversations", []), is_video=False)
        if len(conversations) < 2:
            prompt = ""
            target = ""
        else:
            prompt = conversations[0].get("content", "")
            target = conversations[1].get("content", "")

        # Per-sample system prompt (None if not present).
        system = source.get("system", None)

        return {
            "task_type": task_type,
            "image_paths": image_paths,
            "is_pair": is_pair,
            "prompt": prompt,
            "target": target,
            "pil_images": pil_images,
            "system": system,
        }
