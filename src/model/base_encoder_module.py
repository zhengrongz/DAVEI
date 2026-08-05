"""
BaseEncoderModule: abstract base class for pluggable vision encoders in DaVEI.

Any new encoder (e.g. CLIP, SigLIP, DINOv2, V-JEPA) should subclass this and
implement the three abstract methods:

    _load_encoder()   — load weights, freeze params, set metadata attributes
    get_preprocessor()— return a callable: PIL.Image → (C, H, W) Tensor
    forward()         — List[Tensor (B,C,H,W)] → Tensor (B, N*T, D)

Metadata attributes (must be set inside _load_encoder):
    self.hidden_dim        : int   — feature dimension D
    self.tokens_per_image  : int   — number of patch tokens per image (T)
    self.grid_h            : int   — spatial grid height (tokens_per_image = grid_h * grid_w)
    self.grid_w            : int   — spatial grid width
    self.input_size        : int   — expected input resolution (square)

These are used by:
    - PairProjector  (in_dim = hidden_dim)
    - SequenceAssembler (tokens_per_image, grid_h, grid_w)
    - FusionModelConfig / build() (projector_in_dim, encoder_tokens_per_image)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List, Optional

import torch
import torch.nn as nn
from PIL import Image
from torch import Tensor


class BaseEncoderModule(nn.Module, ABC):
    """Abstract base class for frozen vision encoders used in DaVEI.

    Subclasses must implement:
        _load_encoder()    — load model, freeze, set metadata attrs
        get_preprocessor() — return PIL→Tensor callable
        forward()          — List[Tensor] → Tensor

    Metadata attributes set by _load_encoder():
        hidden_dim        (int)  : feature dimension D
        tokens_per_image  (int)  : patch tokens per image (T = grid_h * grid_w)
        grid_h            (int)  : spatial grid height
        grid_w            (int)  : spatial grid width
        input_size        (int)  : expected square input resolution
    """

    def __init__(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self._device_str = device
        self._dtype = dtype

        # Metadata — must be set by _load_encoder()
        self.hidden_dim: int = 0
        self.tokens_per_image: int = 0
        self.grid_h: int = 0
        self.grid_w: int = 0
        self.input_size: int = 0

        self._load_encoder()

        # Sanity checks
        assert self.hidden_dim > 0, "_load_encoder must set self.hidden_dim"
        assert self.tokens_per_image > 0, "_load_encoder must set self.tokens_per_image"
        assert self.grid_h > 0 and self.grid_w > 0, "_load_encoder must set self.grid_h and self.grid_w"
        assert self.grid_h * self.grid_w == self.tokens_per_image, (
            f"grid_h ({self.grid_h}) * grid_w ({self.grid_w}) "
            f"must equal tokens_per_image ({self.tokens_per_image})"
        )
        assert self.input_size > 0, "_load_encoder must set self.input_size"

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _load_encoder(self) -> None:
        """Load encoder weights, freeze all parameters, set metadata attrs.

        Must set:
            self.hidden_dim
            self.tokens_per_image
            self.grid_h
            self.grid_w
            self.input_size
        """
        ...

    @abstractmethod
    def get_preprocessor(self) -> Callable[[Image.Image], Tensor]:
        """Return a callable that converts a PIL image to a (C, H, W) tensor.

        The returned callable should:
          - Resize / crop to self.input_size
          - Apply encoder-specific normalization
          - Return a float tensor on CPU (collator will move to device)
        """
        ...

    @abstractmethod
    @torch.no_grad()
    def forward(self, imgs: List[Tensor]) -> Tensor:
        """Extract multi-image features and return concatenated token sequence.

        Parameters
        ----------
        imgs : List[Tensor], each of shape (B, C, H, W)
            N preprocessed image tensors (already on device/dtype).
            N >= 1; for pair-mode encoders N >= 2.

        Returns
        -------
        Tensor of shape (B, N * tokens_per_image, hidden_dim)
            Concatenation of per-image patch tokens along the token dimension,
            in the same order as the input list.
        """
        ...

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def describe(self) -> dict:
        """Compact summary for logging."""
        return {
            "encoder_class": self.__class__.__name__,
            "hidden_dim": self.hidden_dim,
            "tokens_per_image": self.tokens_per_image,
            "grid_h": self.grid_h,
            "grid_w": self.grid_w,
            "input_size": self.input_size,
            "dtype": str(self._dtype),
            "device": self._device_str,
        }

    # ------------------------------------------------------------------
    # Override parameters() / named_parameters() to expose nothing
    # (all encoder params are frozen; optimizer should not see them)
    # ------------------------------------------------------------------

    def parameters(self, recurse: bool = True):
        """Yield nothing — all encoder params are frozen."""
        return iter([])

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ):
        """Yield nothing — all encoder params are frozen."""
        return iter([])

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image}, "
            f"grid=({self.grid_h}x{self.grid_w}), input_size={self.input_size}, "
            f"dtype={self._dtype}"
        )
