"""
VJEPAEncoderModule: frozen V-JEPA 2.1 encoder, implementing BaseEncoderModule.

Two forward modes, selected via the `separate` constructor argument:

Mode A — joint encoding (separate=False, default)
--------------------------------------------------
  Builds a 2N-frame pseudo-video [img1,img1, img2,img2, ..., imgN,imgN] and
  runs a single forward pass so every image's tokens are cross-attended with
  all others via 3D-RoPE attention (pair_forward=True in VJEPA2_1Wrapper).
  Calls extract_features_multi([img1, img2, ..., imgN]).
  Returns (B, N*576, 1024) — tokens cross-attended across all N images.
  Requires N >= 2.

Mode B — separate encoding (separate=True)
------------------------------------------
  Each image is encoded independently as a 2-frame pseudo-video [img, img]
  (pair_forward=False in VJEPA2_1Wrapper). No cross-image attention.
  Calls extract_features(pixel_values) for each image in turn.
  Returns (B, N*576, 1024) — independent per-image tokens concatenated.
  Supports N >= 1.

VJEPA2_1Wrapper and its base classes are co-located in this package:
  - model/vjepa_base.py          : EncoderWrapper, StageFeatures
  - model/vjepa2_1_wrapper.py    : VJEPA2_1Wrapper

Metadata (set in _load_encoder):
  hidden_dim       = 1024   (ViT-L feature dim)
  tokens_per_image = 576    (24 × 24 patches at 384px with patch_size=16)
  grid_h           = 24
  grid_w           = 24
  input_size       = 384
"""

from __future__ import annotations

from typing import Callable, List

import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms as T

from model.base_encoder_module import BaseEncoderModule
from model.vjepa2_1_wrapper import VJEPA2_1Wrapper

# V-JEPA 2.1 uses ImageNet normalization.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# V-JEPA 2.1 ViT-L/16 at 384px: 24×24 = 576 patch tokens per image.
_VJEPA_NATIVE_SIZE = 384
_VJEPA_HIDDEN_DIM = 1024
_VJEPA_GRID_H = 24
_VJEPA_GRID_W = 24


class VJEPAEncoderModule(BaseEncoderModule):
    """Frozen V-JEPA 2.1 encoder with joint or separate image encoding.

    Parameters
    ----------
    hub_dir : str
        Path to a local clone of the facebookresearch/vjepa2 repo.
        Used as `repo_or_dir` in torch.hub.load(source='local').
    checkpoint_path : str
        Path to the V-JEPA 2.1 checkpoint .pt file.
    stage_idx : int
        Which transformer block stage to extract (1-indexed). Default 24
        (final layer for ViT-L, with LayerNorm applied).
    input_size : int
        Native input resolution. Default 384. Do NOT change — 3D-RoPE was
        trained at 384.
    separate : bool
        If False (default): joint encoding — all N images are forwarded
        together as a 2N-frame pseudo-video so tokens are cross-attended.
        If True: separate encoding — each image is encoded independently
        as a 2-frame pseudo-video [img, img]; no cross-image attention.
    device : str
        Device to load the model on. Default 'cuda'.
    dtype : torch.dtype
        Model dtype. Default bfloat16.
    """

    def __init__(
        self,
        hub_dir: str,
        checkpoint_path: str,
        stage_idx: int = 24,
        input_size: int = _VJEPA_NATIVE_SIZE,
        separate: bool = False,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        # Store V-JEPA-specific args before super().__init__ calls _load_encoder
        self._hub_dir = hub_dir
        self._checkpoint_path = checkpoint_path
        self._stage_idx = stage_idx
        self._init_input_size = input_size
        self._separate = separate

        super().__init__(device=device, dtype=dtype)

        # Build the ImageNet preprocessing transform (after super sets input_size).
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
        """Load VJEPA2_1Wrapper, freeze params, set metadata attrs."""
        # separate=True  → pair_forward=False (each image encoded independently)
        # separate=False → pair_forward=True  (all images encoded jointly)
        self._wrapper = VJEPA2_1Wrapper(
            model_name_or_path="vjepa2_1_vit_large_384",
            device=self._device_str,
            dtype=self._dtype,
            input_size=self._init_input_size,
            stage_indices=[self._stage_idx],  # only extract the stage we need
            pair_forward=not self._separate,
            hub_dir=self._hub_dir,
            checkpoint_path=self._checkpoint_path,
        )

        # Freeze all parameters (wrapper already does this, but be explicit).
        for p in self._wrapper.model.parameters():
            p.requires_grad_(False)
        self._wrapper.model.eval()

        # Set BaseEncoderModule metadata
        self.hidden_dim = _VJEPA_HIDDEN_DIM
        self.tokens_per_image = _VJEPA_GRID_H * _VJEPA_GRID_W
        self.grid_h = _VJEPA_GRID_H
        self.grid_w = _VJEPA_GRID_W
        self.input_size = self._init_input_size

        mode_str = "separate (independent per-image)" if self._separate else "joint (cross-attended)"
        print(
            f"[VJEPAEncoderModule] Loaded V-JEPA 2.1 ViT-L "
            f"(stage_idx={self._stage_idx}, mode={mode_str}, "
            f"device={self._device_str}, dtype={self._dtype}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image})"
        )

    def get_preprocessor(self) -> Callable[[Image.Image], Tensor]:
        """Return a callable that converts a PIL image to a (3, 384, 384) tensor.

        The returned callable applies:
          - Bicubic resize to 384×384
          - CenterCrop to 384×384
          - ToTensor (→ [0, 1])
          - ImageNet normalize (mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

        Note: this is DIFFERENT from Qwen's image preprocessing. Both must
        be applied independently to produce two separate image tensors.
        """
        tf = self._preprocess_tf

        def preprocess(image: Image.Image) -> Tensor:
            if image.mode != "RGB":
                image = image.convert("RGB")
            return tf(image)

        return preprocess

    @torch.no_grad()
    def forward(self, imgs: List[Tensor]) -> Tensor:
        """Extract multi-image features and return concatenated token sequence.

        Dispatches to joint or separate encoding based on self._separate.

        Parameters
        ----------
        imgs : list of N tensors, each (B, 3, 384, 384)
            ImageNet-normalized, on the correct device/dtype.
            Joint mode requires N >= 2; separate mode supports N >= 1.

        Returns
        -------
        Tensor of shape (B, N * tokens_per_image, hidden_dim)
            i.e. (B, N*576, 1024) for V-JEPA ViT-L.
            Joint mode: tokens are cross-attended across all N images.
            Separate mode: independent per-image tokens, concatenated.
        """
        if self._separate:
            return self._forward_separate(imgs)
        else:
            return self._forward_joint(imgs)

    def _forward_joint(self, imgs: List[Tensor]) -> Tensor:
        """Joint encoding: all N images forwarded together as a 2N-frame pseudo-video.

        Each image's tokens are cross-attended with all others via 3D-RoPE attention.
        Requires N >= 2.
        """
        # extract_features_multi returns List[Dict[stage_idx → StageFeatures]]
        all_feats = self._wrapper.extract_features_multi(imgs)

        # Collect patches for each image at the target stage.
        # StageFeatures.patches: (B, tokens_per_image, hidden_dim)
        patches_list = [feats[self._stage_idx].patches for feats in all_feats]

        # Concatenate along token dimension → (B, N*tokens_per_image, hidden_dim)
        return torch.cat(patches_list, dim=1)

    def _forward_separate(self, imgs: List[Tensor]) -> Tensor:
        """Separate encoding: each image encoded independently as [img, img] pseudo-video.

        No cross-image attention. Each image produces tokens_per_image (576) tokens
        independently. Supports N >= 1.
        """
        patches_list: List[Tensor] = []

        for img in imgs:
            img = img.to(device=self._device_str, dtype=self._dtype)
            # extract_features returns Dict[stage_idx → StageFeatures]
            # Internally replicates img to [img, img] (2-frame pseudo-video).
            stage_feats = self._wrapper.extract_features(img)
            patches_list.append(stage_feats[self._stage_idx].patches)  # (B, 576, D)

        # Concatenate along token dimension → (B, N*576, hidden_dim)
        return torch.cat(patches_list, dim=1)

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        mode = "separate" if self._separate else "joint"
        return (
            f"stage_idx={self._stage_idx}, mode={mode}, input_size={self.input_size}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image}, "
            f"dtype={self._dtype}"
        )
