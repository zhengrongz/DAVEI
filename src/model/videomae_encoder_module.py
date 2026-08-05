"""
VideoMAEEncoderModule: frozen VideoMAEv2 ViT-L/16 encoder, implementing BaseEncoderModule.

Model: VideoMAEv2 ViT-Large (model_type="VideoMAEv2_Base")
  - hidden_size      : 1024
  - image_size       : 224
  - patch_size       : 16
  - tubelet_size     : 2
  - num_frames       : 16 (native training config; we use 2 frames per image)
  - patch grid       : 14 × 14 = 196 spatial patch tokens per image
  - normalization    : mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)

Loaded via HuggingFace AutoModel (trust_remote_code=True).

Compatibility note:
  VideoMAEv2 was written against transformers~=4.38. Newer versions (>=4.40,
  incl. 5.x) require `_tied_weights_keys` to be declared on the model class,
  because `PreTrainedModel.__init__` unconditionally calls
  `self.get_expanded_tied_weights_keys()` which reads `self._tied_weights_keys`.

  Because the VideoMAEv2 model file is loaded through HuggingFace's
  `trust_remote_code` machinery (which copies the source `.py` into
  `~/.cache/huggingface/modules/transformers_modules/...` and imports from
  there), patching the file on disk in the model directory is unreliable —
  the cached copy is what actually gets imported.

  Instead, `_load_encoder` below resolves the *actual* dynamic class that
  `AutoModel` will instantiate and injects `_tied_weights_keys = []` onto it
  BEFORE calling `from_pretrained`. This works regardless of caching.

Forward interface (BaseEncoderModule):
  Input : List[Tensor (B, 3, 224, 224)], N >= 1
  Output: Tensor (B, N * 196, 1024)

Joint encoding strategy (mirrors V-JEPA pair_forward=True):
  For N images, we build a 2N-frame pseudo-video:
      [img0, img0, img1, img1, ..., imgN-1, imgN-1]
  Shape: (B, C, 2N, H, W)

  VideoMAEv2 uses tubelet_size=2, so 2N frames → N temporal steps.
  Each temporal step produces 196 spatial patch tokens.
  Total tokens: N * 196.

  Because all 2N frames are processed jointly through the full self-attention
  stack, each image's tokens are cross-attended with all other images —
  exactly the same joint encoding mechanism as V-JEPA pair_forward=True.

  The model's sinusoidal positional embedding is regenerated for the target
  (2N, 14, 14) spatio-temporal grid so that arbitrary N is supported.

Note on positional embedding:
  VideoMAEv2 uses sinusoidal (non-learnable) positional embeddings computed
  for the training num_frames (16). For inference with 2N frames (N images),
  we regenerate the sinusoidal table for 2N/tubelet_size * 14 * 14 positions
  and inject it at forward time. This is safe because sinusoidal embeddings
  generalize to unseen sequence lengths.

Note on fc_norm / use_mean_pooling:
  The config sets use_mean_pooling=True, which means:
    - model.norm = nn.Identity()
    - model.fc_norm = LayerNorm(embed_dim)
  The standard forward_features() applies fc_norm to the mean-pooled output,
  discarding per-token information. We bypass this by running the transformer
  blocks directly and extracting per-token patch features before pooling.
"""

from __future__ import annotations

from typing import Callable, List

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms as T

from model.base_encoder_module import BaseEncoderModule

# VideoMAEv2 uses (0.5, 0.5, 0.5) normalization (not ImageNet).
_VIDEOMAE_MEAN = (0.5, 0.5, 0.5)
_VIDEOMAE_STD = (0.5, 0.5, 0.5)

# VideoMAEv2-large ViT-L/16 at 224px: 14×14 = 196 spatial patch tokens per image.
_VIDEOMAE_NATIVE_SIZE = 224
_VIDEOMAE_HIDDEN_DIM = 1024
_VIDEOMAE_PATCH_SIZE = 16
_VIDEOMAE_GRID_H = _VIDEOMAE_NATIVE_SIZE // _VIDEOMAE_PATCH_SIZE   # 14
_VIDEOMAE_GRID_W = _VIDEOMAE_NATIVE_SIZE // _VIDEOMAE_PATCH_SIZE   # 14
_VIDEOMAE_TUBELET_SIZE = 2


def _get_sinusoid_encoding_table(n_position: int, d_hid: int) -> Tensor:
    """Regenerate sinusoidal positional encoding for n_position tokens.

    Mirrors VideoMAEv2's get_sinusoid_encoding_table() exactly.
    Returns shape (1, n_position, d_hid).
    """
    def get_position_angle_vec(position):
        return [
            position / np.power(10000, 2 * (hid_j // 2) / d_hid)
            for hid_j in range(d_hid)
        ]

    sinusoid_table = np.array(
        [get_position_angle_vec(pos_i) for pos_i in range(n_position)]
    )
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.tensor(
        sinusoid_table, dtype=torch.float, requires_grad=False
    ).unsqueeze(0)


class VideoMAEEncoderModule(BaseEncoderModule):
    """Frozen VideoMAEv2 ViT-L/16 encoder for joint multi-image feature extraction.

    Uses the same joint encoding strategy as V-JEPA pair_forward=True:
    N images are stacked into a 2N-frame pseudo-video so that all images'
    tokens are cross-attended through the full self-attention stack.

    Parameters
    ----------
    model_name_or_path : str
        Path to the VideoMAEv2 model directory (containing config.json,
        model.safetensors, modeling_videomaev2.py, modeling_config.py).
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
        # Store VideoMAEv2-specific args before super().__init__ calls _load_encoder
        self._model_name_or_path = model_name_or_path

        super().__init__(device=device, dtype=dtype)

        # Build preprocessing transform (after super sets input_size)
        self._preprocess_tf = T.Compose([
            T.Resize(self.input_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.input_size),
            T.ToTensor(),
            T.Normalize(mean=_VIDEOMAE_MEAN, std=_VIDEOMAE_STD),
        ])

    # ------------------------------------------------------------------
    # BaseEncoderModule interface
    # ------------------------------------------------------------------

    def _load_encoder(self) -> None:
        """Load VideoMAEv2 via HuggingFace AutoModel, freeze, set metadata.

        Before calling `AutoModel.from_pretrained`, we resolve the dynamic
        `VideoMAEv2` class that `trust_remote_code` will instantiate and inject
        `_tied_weights_keys = []` onto it. This is required for transformers
        >= 4.40 (and mandatory in 5.x) where `PreTrainedModel.__init__` reads
        `self._tied_weights_keys` unconditionally.

        We do this via the same dynamic-module resolution path AutoModel uses
        (`AutoConfig` → `auto_map['AutoModel']` → `get_class_from_dynamic_module`),
        so the patch always lands on the exact class object that will be
        imported at load time — regardless of whether it lives in the model
        source directory or in `~/.cache/huggingface/modules/`.
        """
        from transformers import AutoConfig, AutoModel
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        # Step 1: Load config (with trust_remote_code) so we can read auto_map.
        config = AutoConfig.from_pretrained(
            self._model_name_or_path,
            trust_remote_code=True,
        )

        # Step 2: Resolve the dynamic AutoModel class reference.
        # `auto_map` typically looks like:
        #     {"AutoConfig": "modeling_config.VideoMAEv2Config",
        #      "AutoModel":  "modeling_videomaev2.VideoMAEv2"}
        auto_map = getattr(config, "auto_map", None) or {}
        model_class_ref = auto_map.get("AutoModel")

        print(
            f"[VideoMAEEncoderModule] auto_map={auto_map}, "
            f"resolved AutoModel ref={model_class_ref}"
        )
        if model_class_ref is not None:
            try:
                dyn_cls = get_class_from_dynamic_module(
                    class_reference=model_class_ref,
                    pretrained_model_name_or_path=self._model_name_or_path,
                )
                # Unconditionally set `_tied_weights_keys = []` on the class
                # (via type() to bypass any descriptor / __setattr__ on the class).
                # Also inject `all_tied_weights_keys = []` as a safety net,
                # since transformers 5.x assigns it as an instance attribute
                # inside PreTrainedModel.__init__ *before* subclass __init__
                # can override it.
                # transformers 5.x expects both to be dict-like:
                #   - `_tied_weights_keys`: dict mapping tied param name -> source
                #     (used by get_expanded_tied_weights_keys)
                #   - `all_tied_weights_keys`: dict (indexed via .keys() in
                #     mark_tied_weights_as_initialized)
                # For a model with no tied weights, empty dicts are correct.
                setattr(dyn_cls, "_tied_weights_keys", {})
                setattr(dyn_cls, "all_tied_weights_keys", {})
                print(
                    f"[VideoMAEEncoderModule] Patched {dyn_cls.__module__}."
                    f"{dyn_cls.__name__}: "
                    f"_tied_weights_keys={{}}, all_tied_weights_keys={{}} "
                    f"(transformers>=4.40 compat)."
                )
                # Also walk the MRO and patch any PreTrainedModel base that
                # lacks the attribute, in case __getattr__ hits the base first.
                for base in dyn_cls.__mro__:
                    if base is object:
                        continue
                    if "_tied_weights_keys" not in base.__dict__:
                        try:
                            setattr(base, "_tied_weights_keys", {})
                        except (TypeError, AttributeError):
                            pass  # C-extension class, skip
            except Exception as e:
                import traceback
                print(
                    f"[VideoMAEEncoderModule] Warning: could not pre-patch "
                    f"dynamic class ({model_class_ref}): {e}"
                )
                traceback.print_exc()
        else:
            print(
                "[VideoMAEEncoderModule] Warning: no 'AutoModel' key in "
                "auto_map, cannot pre-patch — will likely fail on load."
            )

        print(f"[VideoMAEEncoderModule] Loading VideoMAEv2 from {self._model_name_or_path} ...")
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
        self.hidden_dim = _VIDEOMAE_HIDDEN_DIM
        self.grid_h = _VIDEOMAE_GRID_H
        self.grid_w = _VIDEOMAE_GRID_W
        self.tokens_per_image = _VIDEOMAE_GRID_H * _VIDEOMAE_GRID_W  # 196
        self.input_size = _VIDEOMAE_NATIVE_SIZE

        print(
            f"[VideoMAEEncoderModule] Loaded VideoMAEv2 ViT-L/16 "
            f"(device={self._device_str}, dtype={self._dtype}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image})"
        )

    def get_preprocessor(self) -> Callable[[Image.Image], Tensor]:
        """Return a callable that converts a PIL image to a (3, 224, 224) tensor.

        Applies:
          - Bicubic resize to 224×224
          - CenterCrop to 224×224
          - ToTensor (→ [0, 1])
          - VideoMAEv2 normalize (mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        """
        tf = self._preprocess_tf

        def preprocess(image: Image.Image) -> Tensor:
            if image.mode != "RGB":
                image = image.convert("RGB")
            return tf(image)

        return preprocess

    @torch.no_grad()
    def forward(self, imgs: List[Tensor]) -> Tensor:
        """Extract multi-image features via joint encoding and return patch tokens.

        Builds a 2N-frame pseudo-video [img0,img0, img1,img1, ..., imgN-1,imgN-1]
        so every image's tokens are cross-attended with all others through the
        full VideoMAEv2 self-attention stack (same strategy as V-JEPA pair_forward=True).

        Parameters
        ----------
        imgs : list of N tensors, each (B, 3, 224, 224)
            VideoMAEv2-normalized, on the correct device/dtype. N >= 1.

        Returns
        -------
        Tensor of shape (B, N * tokens_per_image, hidden_dim)
            i.e. (B, N*196, 1024) for VideoMAEv2 ViT-L.
            Per-image spatial patch tokens, cross-attended across all N images.
        """
        N = len(imgs)
        assert N >= 1, "VideoMAEEncoderModule.forward requires at least 1 image."

        # Cast all images to the correct device/dtype.
        imgs = [img.to(device=self._device_str, dtype=self._dtype) for img in imgs]

        B, C, H, W = imgs[0].shape

        # Build 2N-frame pseudo-video: [img0,img0, img1,img1, ..., imgN-1,imgN-1]
        # Each image is duplicated to satisfy tubelet_size=2 (2 frames → 1 temporal step).
        # Shape: (B, C, 2N, H, W)
        frames = []
        for img in imgs:
            frames.append(img)
            frames.append(img)
        pseudo_video = torch.stack(frames, dim=2)  # (B, C, 2N, H, W)

        # Run the VideoMAEv2 VisionTransformer forward, extracting per-token features.
        # We bypass the standard forward_features() which applies mean pooling.
        patch_tokens = self._forward_patch_tokens(pseudo_video)  # (B, N*196, D)

        return patch_tokens

    def _forward_patch_tokens(self, pseudo_video: Tensor) -> Tensor:
        """Run VideoMAEv2 VisionTransformer and return per-token patch features.

        Bypasses the mean-pooling head (fc_norm) to get per-token spatial features.

        Parameters
        ----------
        pseudo_video : (B, C, 2N, H, W) tensor
            2N-frame pseudo-video on self._device_str.

        Returns
        -------
        Tensor of shape (B, N * 196, hidden_dim)
            Per-token patch features after the final transformer block,
            with LayerNorm applied (model.norm or model.fc_norm on per-token basis).
        """
        vit = self._model.model  # VideoMAEv2.model → VisionTransformer

        B = pseudo_video.shape[0]
        T_frames = pseudo_video.shape[2]  # = 2N

        # Step 1: Patch embedding → (B, N*196, D)
        x = vit.patch_embed(pseudo_video)  # (B, N*196, D)

        # Step 2: Positional embedding.
        # The stored pos_embed was computed for the training num_frames (16 frames
        # → 8 temporal steps → 8*196 = 1568 tokens). For 2N frames (N temporal
        # steps → N*196 tokens), we regenerate the sinusoidal table.
        n_tokens = x.shape[1]  # N * 196
        if vit.pos_embed is not None:
            stored_n = vit.pos_embed.shape[1]
            if stored_n == n_tokens:
                # Exact match: use stored embedding directly.
                pos_emb = vit.pos_embed.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()
            else:
                # Regenerate sinusoidal embedding for the target token count.
                pos_emb = _get_sinusoid_encoding_table(n_tokens, self.hidden_dim)
                pos_emb = pos_emb.expand(B, -1, -1).type_as(x).to(x.device)
            x = x + pos_emb

        x = vit.pos_drop(x)

        # Step 3: Transformer blocks (full self-attention across all N*196 tokens).
        for blk in vit.blocks:
            x = blk(x)

        # Step 4: Apply final norm per-token.
        # VideoMAEv2 with use_mean_pooling=True has:
        #   vit.norm = nn.Identity()
        #   vit.fc_norm = LayerNorm(embed_dim)  (applied after mean pooling normally)
        # We apply fc_norm per-token instead of after pooling to get normalized features.
        if vit.fc_norm is not None:
            x = vit.fc_norm(x)  # (B, N*196, D) — per-token norm
        else:
            x = vit.norm(x)     # (B, N*196, D) — identity or standard norm

        # x: (B, N*196, D) — all N images' tokens concatenated in temporal order.
        # Token layout: [img0_tokens (196), img1_tokens (196), ..., imgN-1_tokens (196)]
        return x

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        return (
            f"model={self._model_name_or_path}, input_size={self.input_size}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image}, "
            f"dtype={self._dtype}"
        )
