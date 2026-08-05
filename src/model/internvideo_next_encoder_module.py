"""
InternVideoNextEncoderModule: frozen InternVideoNext ViT-L/14 encoder,
implementing BaseEncoderModule.

Model: InternVideoNext ViT-Large (model_type="InternVideoNext_Large")
  - hidden_size      : 1024 (embed_dim)
  - image_size       : 224
  - patch_size       : 14
  - tubelet_size     : 1  (each frame is embedded independently, no temporal reduction)
  - num_frames       : 16 (native training config; we can use arbitrary N at inference
                          thanks to the model's built-in pos_embed interpolation)
  - patch grid       : 16 × 16 = 256 spatial patch tokens per frame
  - cls tokens       : 4 (already stripped by `extract_features`)
  - normalization    : ImageNet mean/std (mean=(0.485, 0.456, 0.406),
                       std=(0.229, 0.224, 0.225)) — matches
                       preprocessor_config.json in the model directory.

Loaded via HuggingFace AutoModel (trust_remote_code=True).

Compatibility note (mirrors VideoMAEEncoderModule):
  The InternVideoNext class subclasses `PreTrainedModel` and is loaded through
  HuggingFace's `trust_remote_code` machinery (which copies the source `.py`
  into `~/.cache/huggingface/modules/transformers_modules/...`). Newer
  transformers versions (>=4.40, incl. 5.x) require `_tied_weights_keys` on
  the class because `PreTrainedModel.__init__` unconditionally calls
  `self.get_expanded_tied_weights_keys()`.

  `_load_encoder` below resolves the *actual* dynamic class that
  `AutoModel` will instantiate and injects
  `_tied_weights_keys = {}` and `all_tied_weights_keys = {}` onto it
  BEFORE calling `from_pretrained`, so the patch always lands on the
  exact class object that will be imported at load time — regardless of
  whether it lives in the model source directory or in the HF cache.

Forward interface (BaseEncoderModule):
  Input : List[Tensor (B, 3, 224, 224)], N >= 1
  Output: Tensor (B, N * 256, 1024)

Joint encoding strategy (mirrors V-JEPA pair_forward=True / VideoMAE joint):
  For N images, we build an N-frame pseudo-video by stacking along the
  temporal axis:
      pseudo_video[:, :, i, :, :] = imgs[i]
  Shape: (B, C, N, H, W)

  Because InternVideoNext uses tubelet_size=1, each frame is embedded
  independently by the Conv3d patch_embed and produces its own 256 spatial
  tokens; the transformer blocks then attend across the entire
  (N * 256 + 4_cls) sequence, so every image's tokens are cross-attended
  with all other images — exactly the same joint encoding mechanism as
  V-JEPA pair_forward=True and VideoMAEv2 joint mode.

  The model's `extract_features` method internally calls
  `expand_pos_embed(pos_embed, T=N, L=256)` when the input's
  (T, spatial) shape differs from the training config (16, 16*16), so
  arbitrary N is supported out of the box.

Note on cls tokens:
  InternVideoNextBackbone appends 4 cls tokens; the top-level `extract_features`
  method returns `x[:, cls_token_num:, :]`, i.e. the cls tokens are already
  stripped for us. No further slicing is required.
"""

from __future__ import annotations

import sys
from typing import Callable, List

import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms as T

from model.base_encoder_module import BaseEncoderModule

# InternVideoNext uses ImageNet normalization (matches preprocessor_config.json).
_INTERNVIDEO_MEAN = (0.485, 0.456, 0.406)
_INTERNVIDEO_STD = (0.229, 0.224, 0.225)

# InternVideoNext ViT-L/14 at 224px: 16×16 = 256 spatial patch tokens per frame.
_INTERNVIDEO_NATIVE_SIZE = 224
_INTERNVIDEO_HIDDEN_DIM = 1024
_INTERNVIDEO_PATCH_SIZE = 14
_INTERNVIDEO_GRID_H = _INTERNVIDEO_NATIVE_SIZE // _INTERNVIDEO_PATCH_SIZE   # 16
_INTERNVIDEO_GRID_W = _INTERNVIDEO_NATIVE_SIZE // _INTERNVIDEO_PATCH_SIZE   # 16
_INTERNVIDEO_TUBELET_SIZE = 1


class InternVideoNextEncoderModule(BaseEncoderModule):
    """Frozen InternVideoNext ViT-L/14 encoder for joint multi-image feature extraction.

    Uses the same joint encoding strategy as V-JEPA pair_forward=True and
    VideoMAEv2 joint mode: N images are stacked into an N-frame pseudo-video
    (tubelet_size=1, so no frame duplication is needed) so that every image's
    tokens are cross-attended with all others through the full transformer
    stack.

    Parameters
    ----------
    model_name_or_path : str
        Path to the InternVideoNext model directory (containing config.json,
        model.safetensors, modeling_internvideo_next.py, modeling_config.py).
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
        # Store InternVideoNext-specific args before super().__init__ calls _load_encoder
        self._model_name_or_path = model_name_or_path

        super().__init__(device=device, dtype=dtype)

        # Build preprocessing transform (after super sets input_size)
        self._preprocess_tf = T.Compose([
            T.Resize(self.input_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.input_size),
            T.ToTensor(),
            T.Normalize(mean=_INTERNVIDEO_MEAN, std=_INTERNVIDEO_STD),
        ])

    # ------------------------------------------------------------------
    # BaseEncoderModule interface
    # ------------------------------------------------------------------

    def _load_encoder(self) -> None:
        """Load InternVideoNext via HuggingFace AutoModel, freeze, set metadata.

        Before calling `AutoModel.from_pretrained`, we resolve the dynamic
        `InternVideoNext` class that `trust_remote_code` will instantiate
        and inject `_tied_weights_keys = {}` (+ `all_tied_weights_keys = {}`)
        onto it. This is required for transformers >= 4.40 (and mandatory in
        5.x) where `PreTrainedModel.__init__` reads `self._tied_weights_keys`
        unconditionally.
        """
        from transformers import AutoConfig, AutoModel
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        # Step 1: Load config (with trust_remote_code) so we can read auto_map.
        config = AutoConfig.from_pretrained(
            self._model_name_or_path,
            trust_remote_code=True,
        )

        # Step 2: Resolve the dynamic AutoModel class reference.
        # `auto_map` looks like:
        #     {"AutoConfig": "modeling_config.InternVideoNextConfig",
        #      "AutoModel":  "modeling_internvideo_next.InternVideoNext"}
        auto_map = getattr(config, "auto_map", None) or {}
        model_class_ref = auto_map.get("AutoModel")

        print(
            f"[InternVideoNextEncoderModule] auto_map={auto_map}, "
            f"resolved AutoModel ref={model_class_ref}"
        )
        if model_class_ref is not None:
            try:
                dyn_cls = get_class_from_dynamic_module(
                    class_reference=model_class_ref,
                    pretrained_model_name_or_path=self._model_name_or_path,
                )
                # Set `_tied_weights_keys = {}` and `all_tied_weights_keys = {}`
                # on the dynamic class. For a model with no tied weights,
                # empty dicts are correct for transformers >= 4.40 / 5.x.
                setattr(dyn_cls, "_tied_weights_keys", {})
                setattr(dyn_cls, "all_tied_weights_keys", {})
                print(
                    f"[InternVideoNextEncoderModule] Patched "
                    f"{dyn_cls.__module__}.{dyn_cls.__name__}: "
                    f"_tied_weights_keys={{}}, all_tied_weights_keys={{}} "
                    f"(transformers>=4.40 compat)."
                )
                # Walk the MRO and patch any PreTrainedModel base that lacks
                # the attribute, in case __getattr__ hits the base first.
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
                    f"[InternVideoNextEncoderModule] Warning: could not pre-patch "
                    f"dynamic class ({model_class_ref}): {e}"
                )
                traceback.print_exc()
        else:
            print(
                "[InternVideoNextEncoderModule] Warning: no 'AutoModel' key in "
                "auto_map, cannot pre-patch — will likely fail on load."
            )

        # ── Patch InternVideoNextBackbone.__init__ against meta-device ──
        # InternVideoNextBackbone.__init__ contains:
        #     dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        # If from_pretrained runs inside any active default-device context
        # (accelerate's `init_empty_weights()`, `torch.set_default_device('meta')`,
        # DeepSpeed launcher, etc.), `torch.linspace` inherits that device and
        # produces a meta tensor, on which `.item()` throws
        #   RuntimeError: Tensor.item() cannot be called on meta tensors
        #
        # Neither `low_cpu_mem_usage=False` nor a `with torch.device("cpu")`
        # context reliably suppresses this: HF's dispatch to accelerate happens
        # inside `_load_pretrained_model` regardless of the flag, and the
        # meta-device context is pushed onto pytorch's device stack from inside
        # HF/accelerate code — the outer `torch.device("cpu")` we push before
        # `from_pretrained` gets overridden.
        #
        # We patch the class's `__init__` to temporarily push a `torch.device("cpu")`
        # frame IMMEDIATELY before the real `__init__` runs, guaranteeing
        # that `torch.linspace(...).item()` executes on a CPU tensor.
        try:
            _internvideo_backbone_cls = None
            # `dyn_cls` is InternVideoNext (PreTrainedModel wrapper). The
            # backbone is defined in the same module.
            _mod = sys.modules.get(dyn_cls.__module__)
            if _mod is not None:
                _internvideo_backbone_cls = getattr(_mod, "InternVideoNextBackbone", None)
            if _internvideo_backbone_cls is not None and not getattr(
                _internvideo_backbone_cls, "_xhs_meta_safe_init_patched", False
            ):
                _orig_init = _internvideo_backbone_cls.__init__

                def _cpu_safe_init(self, *args, **kwargs):
                    with torch.device("cpu"):
                        return _orig_init(self, *args, **kwargs)

                _internvideo_backbone_cls.__init__ = _cpu_safe_init
                _internvideo_backbone_cls._xhs_meta_safe_init_patched = True
                print(
                    "[InternVideoNextEncoderModule] Patched "
                    f"{_internvideo_backbone_cls.__name__}.__init__ to force "
                    "CPU device during construction (bypasses accelerate/meta-device "
                    "so `torch.linspace(...).item()` works)."
                )
        except Exception as e:
            print(
                f"[InternVideoNextEncoderModule] Warning: could not patch "
                f"InternVideoNextBackbone.__init__ for meta-safe init: {e}"
            )

        print(
            f"[InternVideoNextEncoderModule] Loading InternVideoNext from "
            f"{self._model_name_or_path} ..."
        )
        # Also disable low_cpu_mem_usage (the encoder is small; keeping weights
        # on CPU during construction avoids the accelerate meta-init path
        # entirely when possible).
        self._model = AutoModel.from_pretrained(
            self._model_name_or_path,
            torch_dtype=self._dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        ).to(self._device_str)

        # Freeze all parameters
        for p in self._model.parameters():
            p.requires_grad_(False)
        self._model.eval()

        # Set BaseEncoderModule metadata
        self.hidden_dim = _INTERNVIDEO_HIDDEN_DIM
        self.grid_h = _INTERNVIDEO_GRID_H
        self.grid_w = _INTERNVIDEO_GRID_W
        self.tokens_per_image = _INTERNVIDEO_GRID_H * _INTERNVIDEO_GRID_W  # 256
        self.input_size = _INTERNVIDEO_NATIVE_SIZE

        print(
            f"[InternVideoNextEncoderModule] Loaded InternVideoNext ViT-L/14 "
            f"(device={self._device_str}, dtype={self._dtype}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image})"
        )

    def get_preprocessor(self) -> Callable[[Image.Image], Tensor]:
        """Return a callable that converts a PIL image to a (3, 224, 224) tensor.

        Applies:
          - Bicubic resize to 224×224
          - CenterCrop to 224×224
          - ToTensor (→ [0, 1])
          - ImageNet normalize (mean=(0.485, 0.456, 0.406),
                                std=(0.229, 0.224, 0.225))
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

        Builds an N-frame pseudo-video by stacking all images along the
        temporal axis, then runs InternVideoNext.extract_features to get
        per-patch features cross-attended across all N images (through the
        full transformer self-attention stack).

        Because tubelet_size=1, each frame is embedded independently by the
        Conv3d patch_embed and produces 256 spatial tokens; the transformer
        then attends across the entire (N * 256 + 4_cls) sequence. The
        top-level `extract_features` strips the 4 cls tokens for us.

        Parameters
        ----------
        imgs : list of N tensors, each (B, 3, 224, 224)
            ImageNet-normalized, on the correct device/dtype. N >= 1.

        Returns
        -------
        Tensor of shape (B, N * tokens_per_image, hidden_dim)
            i.e. (B, N*256, 1024) for InternVideoNext ViT-L.
            Per-image spatial patch tokens, cross-attended across all N images.
        """
        N = len(imgs)
        assert N >= 1, "InternVideoNextEncoderModule.forward requires at least 1 image."

        # Cast all images to the correct device/dtype.
        imgs = [img.to(device=self._device_str, dtype=self._dtype) for img in imgs]

        # Build N-frame pseudo-video: (B, C, N, H, W)
        # (tubelet_size=1 → no frame duplication needed)
        pseudo_video = torch.stack(imgs, dim=2)  # (B, C, N, H, W)

        # Run InternVideoNext.extract_features → (B, N*256, D)
        # The top-level `extract_features` method calls the backbone with
        # projected=False and returns x[:, cls_token_num:, :], so cls tokens
        # are already stripped.
        patch_tokens = self._model.extract_features(pseudo_video)  # (B, N*256, 1024)

        return patch_tokens

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        return (
            f"model={self._model_name_or_path}, input_size={self.input_size}, "
            f"hidden_dim={self.hidden_dim}, tokens_per_image={self.tokens_per_image}, "
            f"dtype={self._dtype}"
        )
