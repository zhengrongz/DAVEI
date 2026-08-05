"""
Abstract encoder interface — copied from Difference/encoder/probing/encoders/base.py.

Placed here so that vjepa2_1_wrapper.py can be imported without any external
sys.path manipulation. Only the classes needed by VJEPAEncoderModule are kept.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from PIL import Image


# Canonical feature keys returned by extract_features.
FEATURE_KEYS: Tuple[str, ...] = ("cls", "pooled_mean", "pooled_max", "patches")

# Standard input resolution used for all encoders in this project.
STANDARD_INPUT_SIZE: int = 336


@dataclass
class StageFeatures:
    """Features extracted at one transformer stage for a (batched) input."""
    cls: torch.Tensor          # (B, D)
    pooled_mean: torch.Tensor  # (B, D)
    pooled_max: torch.Tensor   # (B, D)
    patches: torch.Tensor      # (B, N, D)

    def to_dict(self, include_patches: bool = True) -> Dict[str, torch.Tensor]:
        d = {
            "cls": self.cls,
            "pooled_mean": self.pooled_mean,
            "pooled_max": self.pooled_max,
        }
        if include_patches:
            d["patches"] = self.patches
        return d


class EncoderWrapper(ABC):
    """Abstract base class for vision encoder wrappers.

    Concrete subclasses (e.g. VJEPA2_1Wrapper) must implement:
      - `_load_model`  : construct the underlying encoder (frozen).
      - `preprocess`   : PIL Image -> (C, H, W) tensor at input_size.
      - `extract_features` : forward pass, return features at each stage.

    Concrete subclasses must set, inside `_load_model`:
      - `self.model`               : the frozen encoder
      - `self.stage_indices`       : list of 4 layer indices, in order
      - `self.patch_size`          : ViT patch size (e.g. 16 for V-JEPA 2.1)
      - `self.num_patches_per_side`: input_size // patch_size (assuming square)
      - `self.hidden_dim`          : feature dim D
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        input_size: int = STANDARD_INPUT_SIZE,
    ):
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.dtype = dtype
        self.input_size = input_size

        # Set by concrete subclass inside _load_model:
        self.model = None
        self.processor = None
        self.stage_indices: List[int] = []
        self.patch_size: int = 0
        self.num_patches_per_side: int = 0
        self.hidden_dim: int = 0

        self._load_model()

        # Sanity checks:
        assert self.model is not None, "_load_model must set self.model"
        # By default we require 4 stages (~25/50/75/100% depth) for fair
        # cross-encoder comparison. A wrapper can opt out by setting
        # `_allow_non_quad_stages = True` on its class.
        if not getattr(self, "_allow_non_quad_stages", False):
            assert len(self.stage_indices) == 4, (
                f"must define 4 stages, got {len(self.stage_indices)}"
            )
        else:
            assert len(self.stage_indices) >= 1, (
                "must define at least 1 stage even in non-quad mode"
            )
        assert self.patch_size > 0 and self.num_patches_per_side > 0 and self.hidden_dim > 0, (
            "_load_model must set patch_size, num_patches_per_side, hidden_dim"
        )

    @abstractmethod
    def _load_model(self) -> None:
        """Load encoder, freeze params, move to device, set all metadata attrs."""
        ...

    @abstractmethod
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """PIL Image -> preprocessed (C, H, W) tensor at self.input_size."""
        ...

    @abstractmethod
    @torch.no_grad()
    def extract_features(
        self, pixel_values: torch.Tensor
    ) -> Dict[int, StageFeatures]:
        """Batched forward pass, return features at each stage."""
        ...

    # --- convenience helpers usable by subclasses and callers ---

    def get_num_patches(self) -> int:
        """Total patch count (excluding CLS) at current input size."""
        return self.num_patches_per_side ** 2

    @staticmethod
    def _pool_mean_max(patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(B, N, D) -> (B, D) mean and (B, D) channel-wise max."""
        return patches.mean(dim=1), patches.amax(dim=1)

    def describe(self) -> Dict:
        """Compact summary for manifest / logging."""
        return {
            "wrapper_class": self.__class__.__name__,
            "model_name_or_path": self.model_name_or_path,
            "input_size": self.input_size,
            "patch_size": self.patch_size,
            "num_patches_per_side": self.num_patches_per_side,
            "num_patches_total": self.get_num_patches(),
            "hidden_dim": self.hidden_dim,
            "stage_indices": self.stage_indices,
            "dtype": str(self.dtype),
            "device": self.device,
        }
