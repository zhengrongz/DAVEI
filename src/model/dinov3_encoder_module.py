"""
DINOv3EncoderModule: frozen DINOv3 ViT-L/16 encoder, implementing BaseEncoderModule.

Model: DINOv3ViTModel (model_type="dinov3_vit")
  - hidden_size      : 1024
  - image_size       : 224
  - patch_size       : 16
  - num_register_tokens: 4
  - patch grid       : 14 × 14 = 196 spatial patch tokens per image
  - normalization    : ImageNet mean/std (same as V-JEPA)

Loaded via HuggingFace AutoModel (allow_remote=True in configuration.json).

Forward interface (BaseEncoderModule):
  Input : List[Tensor (B, 3, 224, 224)], N >= 1
  Output: Tensor (B, N * 196, 1024)

Note on register tokens:
  DINOv3 appends num_register_tokens (4) register tokens to the sequence.
  The model output last_hidden_state has shape (B, 1 + 196 + 4, 1024):
    [CLS, patch_0, ..., patch_195, reg_0, ..., reg_3]
  We strip CLS and register tokens, keeping only the 196 spatial patch tokens.

Note on multi-image forward:
  Unlike V-JEPA, DINOv3 does NOT have a built-in cross-image attention mechanism.
  Each image is encoded independently; the N outputs are simply concatenated.
  This means the encoder does not model inter-image relationships at the feature
  level — the LLM must learn to compare the two image representations.
"""

from __future__ import annotations

from typing import Callable, List

import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms as T

from model.base_encoder_module import BaseEncoderModule

# DINOv3 ViT-L/16 at 224px: 14×14 = 196 spatial patch tokens per image.
_DINOV3_NATIVE_SIZE = 224
_DINOV3_HIDDEN_DIM = 1024
_DINOV3_PATCH_SIZE = 16
_DINOV3_GRID_H = _DINOV3_NATIVE_SIZE // _DINOV3_PATCH_SIZE   # 14
_DINOV3_GRID_W = _DINOV3_NATIVE_SIZE // _DINOV3_PATCH_SIZE   # 14

# ImageNet normalization (same as V-JEPA)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3EncoderModule(BaseEncoderModule):
    """Frozen DINOv3 ViT-L/16 encoder for multi-image feature extraction.

    Parameters
    ----------
    model_name_or_path : str
        Path to the DINOv3 model directory (containing config.json, model.safetensors).
    device : str
        Device to load the model on. Default 'cuda'.
    dtype : torch.dtype
        Model dtype. Default bfloat16.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        # Store DINOv3-specific args before super().__init__ calls _load_encoder
        self._model_name_or_path = model_name_or_path

        super().__init__(device=device, dtype=dtype)

        # Build preprocessing transform (after super sets input_size)
        self._preprocess_tf = T.Compose([
            T.Resize(self.input_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.input_size),
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])

    # ------------------------------------------------------------------
    # BaseEncoderModule interface
    # ------------------------------------------------------------------

    def _load_encoder(self) -> None:
        """Load DINOv3ViTModel via HuggingFace AutoModel, freeze, set metadata."""
        from transformers import AutoModel

        print(f"[DINOv3EncoderModule] Loading DINOv3 from {self._model_name_or_path} ...")
        self._model = AutoModel.from_pretrained(
            self._model_name_or_path,
            torch_dtype=self._dtype,
            trust_remote_code=True,
        ).to(self._device_str)

        # Freeze all parameters
        for p in self._model.parameters():
            p.requires_grad_(False)
        self._model.eval()

        # Set BaseEncoderModule metadata
        self.hidden_dim = _DINOV3_HIDDEN_DIM
        self.grid_h = _DINOV3_GRID_H
        self.grid_w = _DINOV3_GRID_W
        self.tokens_per_image = _DINOV3_GRID_H * _DINOV3_GRID_W  # 196
        self.input_size = _DINOV3_NATIVE_SIZE

        print(
            f"[DINOv3EncoderModule] Loaded DINOv3 ViT-L/16 "
            f"(device={self._device_str}, dtype={self._dtype}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image})"
        )

    def get_preprocessor(self) -> Callable[[Image.Image], Tensor]:
        """Return a callable that converts a PIL image to a (3, 224, 224) tensor.

        Applies:
          - Bicubic resize to 224×224
          - CenterCrop to 224×224
          - ToTensor (→ [0, 1])
          - ImageNet normalize (mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        """
        tf = self._preprocess_tf

        def preprocess(image: Image.Image) -> Tensor:
            if image.mode != "RGB":
                image = image.convert("RGB")
            return tf(image)

        return preprocess

    @torch.no_grad()
    def forward(self, imgs: List[Tensor]) -> Tensor:
        """Extract multi-image features and return concatenated spatial patch tokens.

        Each image is encoded independently (DINOv3 has no built-in cross-image
        attention). The N per-image patch token sequences are concatenated.

        Parameters
        ----------
        imgs : list of N tensors, each (B, 3, 224, 224)
            ImageNet-normalized, on the correct device/dtype. N >= 1.

        Returns
        -------
        Tensor of shape (B, N * tokens_per_image, hidden_dim)
            i.e. (B, N*196, 1024) for DINOv3 ViT-L/16.
            CLS token and register tokens are stripped; only spatial patch
            tokens are returned.
        """
        patches_list: List[Tensor] = []

        for img in imgs:
            # img: (B, 3, 224, 224)
            img = img.to(device=self._device_str, dtype=self._dtype)

            # DINOv3ViTModel forward: returns BaseModelOutputWithPooling
            # last_hidden_state: (B, 1 + num_patches + num_register_tokens, hidden_dim)
            #   = (B, 1 + 196 + 4, 1024) = (B, 201, 1024)
            outputs = self._model(pixel_values=img)
            hidden = outputs.last_hidden_state  # (B, 201, 1024)

            # Strip CLS token (index 0) and register tokens (last 4).
            # Keep only spatial patch tokens: indices [1 : 1 + tokens_per_image]
            patch_tokens = hidden[:, 1 : 1 + self.tokens_per_image, :]  # (B, 196, 1024)
            patches_list.append(patch_tokens)

        # Concatenate along token dimension → (B, N*196, 1024)
        combined = torch.cat(patches_list, dim=1)
        return combined

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        return (
            f"model={self._model_name_or_path}, input_size={self.input_size}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image}, "
            f"dtype={self._dtype}"
        )
