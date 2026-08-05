"""
V-JEPA 2.1 encoder wrapper (via local PyTorch Hub repo).

Copied from Difference/encoder/probing/encoders/vjepa2_1_wrapper.py and placed
directly inside the finetune codebase to eliminate all external sys.path
dependencies. The only change from the original is the import of base classes:

    Original : from .base import EncoderWrapper, StageFeatures
    Here     : from model.vjepa_base import EncoderWrapper, StageFeatures

V-JEPA 2.1 improves on V-JEPA 2 with:
  (1) Dense Predictive Loss — all tokens (visible + masked) contribute to loss
  (2) Deep Self-Supervision — loss applied at multiple intermediate layers
  (3) Multi-Modal Tokenizers — supports images and videos
  (4) Model and data scaling

All V-JEPA 2.1 models use resolution 384 (vs 256 for V-JEPA 2).

Loading strategy
----------------
Weights are loaded from a local directory via torch.hub.load with
source='local'. This requires:
  1. A local clone of the facebookresearch/vjepa2 repo (hub_dir).
     Both the repo code AND the checkpoint can live in the same directory.
  2. A local checkpoint file (.pt) for the model weights (checkpoint_path).

The hub model is constructed from the local repo, then weights are loaded
from the checkpoint file — no internet access required.

Supported hub model names (model_name_or_path):
  - 'vjepa2_1_vit_large_384' : ViT-L/16, 300M params, 24 layers

Architecture notes
------------------
- patch_size = 16, input_size = 384 → 24×24 = 576 patches per frame
- tubelet_size = 2 (Conv3D temporal kernel); images are self-replicated to
  [img, img] to produce 1 temporal step × 576 spatial tokens
- No CLS token; global representation is pooled_mean
- 3D-RoPE positional encoding (trained at 384; do NOT change input_size)
- hub entrypoint returns (encoder, predictor) tuple; we use encoder only
- forward input shape: (B, C, T, H, W) — note C before T (unlike V-JEPA 2)
- final norm: model.norms_block[-1] (not model.norm)

Two forward modes, selected via the `pair_forward` constructor argument:

Mode A — single-image (default, pair_forward=False)
----------------------------------------------------
Each image is replicated to a 2-frame pseudo-video [img, img]:
    (B, C, H, W) → (B, C, 2, H, W)
Produces 1 temporal step × 576 spatial tokens per image.
Features are independent per-image; comparable to all other encoders.
Uses the standard extract_features(pixel_values) path.

Mode B — pair-forward (pair_forward=True)
-----------------------------------------
Both images forwarded jointly as [img1, img1, img2, img2]:
    → (B, C, 4, H, W)
Produces 2 temporal steps × 576 tokens. After attention, each image's
tokens are CONTEXTUALIZED by the other. Output is split back per-image.
Uses extract_features_pair(img1, img2) path,
signalled via requires_pair_forward=True.

Intermediate feature extraction
--------------------------------
The hub VisionTransformer exposes blocks via model.blocks (nn.ModuleList).
We use forward hooks on the transformer blocks to capture intermediate
representations at quartile depths.

Stage indices for ViT-L (24 layers): [6, 12, 18, 24]
  - Intermediate stages (s < 24): raw block output, no norm applied
  - Last stage (s == 24): norms_block[-1] applied — matches
    the "Scheme A" convention used by VJEPA2Wrapper and all other wrappers.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T

from model.vjepa_base import EncoderWrapper, StageFeatures


# V-JEPA 2.1 uses ImageNet normalization (same as V-JEPA 2).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# V-JEPA 2.1 native resolution — do NOT change (3D-RoPE trained at 384).
VJEPA2_1_NATIVE_SIZE = 384


class VJEPA2_1Wrapper(EncoderWrapper):
    """V-JEPA 2.1 ViT-L/16 wrapper loaded from a local hub repo + checkpoint.

    Fully consistent with VJEPA2Wrapper:
      - Same extract_features() / extract_features_pair() interface
      - Same pseudo-video construction strategy
      - Same StageFeatures output structure
      - Same "Scheme A" norm convention (norm only at last stage)

    pair_forward=False (default):
        Standard single-image forward. Each image is self-replicated to
        [img, img] to satisfy tubelet_size=2. Features are independent
        per-image, comparable to all other encoders in this project.
        Uses the standard extract_features(pixel_values) path.

    pair_forward=True:
        Pair-aware forward. Both images are forwarded jointly as
        [img1, img1, img2, img2]. Features are cross-attended between
        the two images. Uses extract_features_pair(img1, img2) path,
        signalled via requires_pair_forward=True.
    """

    # Stage indices for ViT-L (24 layers) — quartile depths.
    DEFAULT_STAGE_INDICES: List[int] = [6, 12, 18, 24]

    # Allow a single stage index (e.g. stage_indices=[24]) for DaVEI.
    _allow_non_quad_stages: bool = True

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        input_size: int = VJEPA2_1_NATIVE_SIZE,
        stage_indices: List[int] | None = None,
        local_files_only: bool = False,  # kept for API compatibility; always local
        pair_forward: bool = False,
        hub_dir: str | None = None,
        checkpoint_path: str | None = None,
    ):
        """Create a frozen V-JEPA 2.1 wrapper.

        Parameters
        ----------
        model_name_or_path : str
            PyTorch Hub model name, e.g. 'vjepa2_1_vit_large_384'.
            This is the entrypoint name defined in the hub repo's hubconf.py.
        input_size : int
            Default 384 (native). Strongly recommend keeping 384 to avoid
            silently-wrong 3D-RoPE attention behavior.
        stage_indices : optional list of block indices (1-indexed).
            Defaults to [6, 12, 18, 24] for ViT-L (24 layers).
            Can be a single-element list, e.g. [24], for DaVEI usage.
        local_files_only : bool
            Kept for API compatibility with other wrappers. Always loads locally.
        pair_forward : bool
            If False (default): standard single-image forward.
            If True: pair-aware forward via extract_features_pair().
        hub_dir : str
            Path to a local clone of the facebookresearch/vjepa2 repo.
            Used as the `repo_or_dir` argument to torch.hub.load with
            source='local'. REQUIRED.
            The checkpoint .pt file can live in the same directory.
        checkpoint_path : str
            Path to the local .pt checkpoint file for V-JEPA 2.1 weights.
            If provided, weights are loaded from this file after model
            construction. If None, the hub model is loaded without
            pre-trained weights (useful only for testing architecture).
        """
        if input_size != VJEPA2_1_NATIVE_SIZE:
            print(
                f"[VJEPA2_1Wrapper] WARNING: input_size={input_size} differs "
                f"from V-JEPA 2.1's native {VJEPA2_1_NATIVE_SIZE}. 3D-RoPE was "
                f"trained at {VJEPA2_1_NATIVE_SIZE}; non-native resolutions may "
                f"produce silently-wrong attention behavior."
            )
        if hub_dir is None:
            raise ValueError(
                "[VJEPA2_1Wrapper] hub_dir is required. Pass the path to a local "
                "clone of the facebookresearch/vjepa2 repo, e.g. "
                "hub_dir='/path/to/vjepa2'."
            )
        self._override_stage_indices = stage_indices
        self._pair_forward = pair_forward
        self._hub_dir = hub_dir
        self._checkpoint_path = checkpoint_path
        # Set by _load_model:
        self._tubelet_size: int = 2
        self._n_patches: int = 0
        self._blocks: nn.ModuleList | None = None
        self._final_norm: nn.Module | None = None

        # Signal to extract.py which forward path to use.
        self.requires_pair_forward: bool = pair_forward

        super().__init__(
            model_name_or_path=model_name_or_path,
            device=device,
            dtype=dtype,
            input_size=input_size,
        )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """Load V-JEPA 2.1 from local hub repo + checkpoint.

        The hub entrypoint returns (encoder, predictor) — we use encoder only.
        Input format for this encoder: (B, C, T, H, W) — C before T.
        Final norm: model.norms_block[-1] (not model.norm).
        Checkpoint key: 'ema_encoder' (not 'encoder').
        State dict prefix: 'module.backbone.*' → strip both.

        Loading strategy
        ----------------
        The vjepa2 repo's internal imports previously used `from src.xxx import ...`,
        which conflicted with Qwen-VL's PYTHONPATH=src setting. This was resolved by
        renaming the vjepa2 repo's src/ directory to vjepa2_src/ and updating all
        internal imports accordingly. Now we simply insert hub_dir into sys.path and
        import vjepa2_src.hub.backbones directly — no path isolation needed.
        """
        import importlib

        _hub_dir_abs = os.path.abspath(self._hub_dir)
        if _hub_dir_abs not in sys.path:
            sys.path.insert(0, _hub_dir_abs)

        try:
            _backbones = importlib.import_module("vjepa2_src.hub.backbones")
        except Exception as e:
            raise RuntimeError(
                f"[VJEPA2_1Wrapper] Could not import vjepa2_src.hub.backbones from "
                f"hub_dir='{self._hub_dir}'.\n"
                f"Ensure the vjepa2 repo's src/ has been renamed to vjepa2_src/.\n"
                f"Original error: {e}"
            ) from e

        if not hasattr(_backbones, self.model_name_or_path):
            raise RuntimeError(
                f"[VJEPA2_1Wrapper] Entrypoint '{self.model_name_or_path}' not found "
                f"in vjepa2_src.hub.backbones. Available: "
                f"{[k for k in dir(_backbones) if not k.startswith('_')]}"
            )
        _entrypoint = getattr(_backbones, self.model_name_or_path)

        try:
            result = _entrypoint(pretrained=False)
        except TypeError:
            result = _entrypoint()
        except Exception as e:
            raise RuntimeError(
                f"[VJEPA2_1Wrapper] Entrypoint '{self.model_name_or_path}' raised "
                f"an error.\nOriginal error: {e}"
            ) from e

        # Hub entrypoint returns (encoder, predictor) tuple for V-JEPA 2.1.
        if isinstance(result, (tuple, list)):
            model = result[0]
            print(
                f"[VJEPA2_1Wrapper] Entrypoint returned ({type(result[0]).__name__}, "
                f"{type(result[1]).__name__}); using encoder only."
            )
        else:
            model = result

        # Step 2: load pre-trained weights from local checkpoint.
        if self._checkpoint_path is not None:
            try:
                ckpt = torch.load(
                    self._checkpoint_path,
                    map_location="cpu",
                    weights_only=True,
                )
            except Exception:
                # weights_only=True may fail on older checkpoints with custom objects.
                ckpt = torch.load(self._checkpoint_path, map_location="cpu")

            # V-JEPA 2.1 checkpoints store EMA encoder weights under "ema_encoder".
            # The raw state_dict keys look like "module.backbone.<layer>.*".
            # Strip "module." and "backbone." prefixes added by DDP / wrappers.
            if isinstance(ckpt, dict) and "ema_encoder" in ckpt:
                state_dict = ckpt["ema_encoder"]
            elif isinstance(ckpt, dict) and "encoder" in ckpt:
                state_dict = ckpt["encoder"]
            elif isinstance(ckpt, dict) and "model" in ckpt:
                state_dict = ckpt["model"]
            else:
                state_dict = ckpt

            # Strip DDP / backbone wrapper prefixes.
            def _strip(k: str) -> str:
                k = k.replace("module.", "")
                k = k.replace("backbone.", "")
                return k

            state_dict = {_strip(k): v for k, v in state_dict.items()}

            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing:
                print(
                    f"[VJEPA2_1Wrapper] WARNING: {len(missing)} missing keys when "
                    f"loading checkpoint '{self._checkpoint_path}'. "
                    f"First few: {missing[:5]}"
                )
            if unexpected:
                print(
                    f"[VJEPA2_1Wrapper] INFO: {len(unexpected)} unexpected keys "
                    f"(ignored): {unexpected[:5]}"
                )
            print(
                f"[VJEPA2_1Wrapper] Loaded checkpoint: {self._checkpoint_path}"
            )
        else:
            print(
                "[VJEPA2_1Wrapper] WARNING: no checkpoint_path provided. "
                "Model weights are randomly initialized."
            )

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model.to(self.device)
        if self.dtype != torch.float32:
            model.to(self.dtype)

        # Introspect model architecture.
        # V-JEPA 2.1 hub models are VisionTransformer instances from
        # app/vjepa_2_1/models/vision_transformer.py. Key attributes:
        #   model.patch_size    : int (16)
        #   model.embed_dim     : int (hidden dim, 1024 for ViT-L)
        #   model.blocks        : nn.ModuleList of transformer blocks
        #   model.norms_block   : nn.ModuleList of intermediate LayerNorms
        #                         (no model.norm — final norm is norms_block[-1])
        for attr in ("patch_size", "embed_dim", "blocks", "norms_block"):
            if not hasattr(model, attr):
                raise RuntimeError(
                    f"Loaded V-JEPA 2.1 model has no `{attr}` attribute. "
                    f"Expected a VisionTransformer from "
                    f"app/vjepa_2_1/models/vision_transformer.py. "
                    f"Check that hub_dir='{self._hub_dir}' is a valid vjepa2 repo clone."
                )

        self.patch_size = model.patch_size   # 16
        self.hidden_dim = model.embed_dim    # 1024 for ViT-L
        self._blocks = model.blocks
        # V-JEPA 2.1 uses norms_block[-1] as the final norm (no model.norm).
        self._final_norm = model.norms_block[-1]

        num_layers = len(model.blocks)  # 24 for ViT-L

        if self.input_size % self.patch_size != 0:
            raise ValueError(
                f"input_size={self.input_size} not divisible by "
                f"patch_size={self.patch_size}"
            )
        self.num_patches_per_side = self.input_size // self.patch_size  # 24 at 384
        self._n_patches = self.num_patches_per_side ** 2                # 576

        # Stage indices.
        if self._override_stage_indices is not None:
            self.stage_indices = list(self._override_stage_indices)
        elif num_layers == 24:
            self.stage_indices = list(self.DEFAULT_STAGE_INDICES)
        else:
            # Generic quartile picking for unexpected depths.
            self.stage_indices = [
                max(1, round(num_layers * q / 4)) for q in (1, 2, 3, 4)
            ]
        for s in self.stage_indices:
            assert 1 <= s <= num_layers, (
                f"stage index {s} out of range [1, {num_layers}]"
            )

        self.model = model

        # Preprocessing: ImageNet mean/std, bicubic resize to 384×384.
        self._preprocess_tf = T.Compose([
            T.Resize(self.input_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.input_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self._preprocess_tf(image)

    # ------------------------------------------------------------------
    # Internal: forward with hook-based intermediate feature capture
    # ------------------------------------------------------------------
    def _forward_with_hooks(
        self, pseudo_video: torch.Tensor
    ) -> Dict[int, torch.Tensor]:
        """Run model forward and capture block outputs at stage_indices.

        Parameters
        ----------
        pseudo_video : (B, C, T, H, W) tensor on self.device.
            Note: V-JEPA 2.1 VisionTransformer.forward expects (B, C, T, H, W),
            i.e. channels before temporal — unlike V-JEPA 2's (B, T, C, H, W).

        Returns
        -------
        Dict mapping stage_index (1-based) -> (B, N_tokens, D) tensor.
        The last stage (== num_layers) has norms_block[-1] applied,
        matching Scheme A used by VJEPA2Wrapper.
        """
        num_layers = len(self._blocks)
        stage_set = set(self.stage_indices)
        captured: Dict[int, torch.Tensor] = {}

        def _make_hook(layer_idx: int):
            def _hook(module, input, output):
                # Block output may be a tuple (hidden, attn) or just a tensor.
                h = output[0] if isinstance(output, tuple) else output
                captured[layer_idx] = h
            return _hook

        # Register hooks only on the blocks we need.
        hooks = []
        for s in stage_set:
            hook = self._blocks[s - 1].register_forward_hook(_make_hook(s))
            hooks.append(hook)

        try:
            # V-JEPA 2.1 VisionTransformer.forward(x) expects
            # x of shape (B, C, T, H, W) — channels before temporal.
            _ = self.model(pseudo_video)
        finally:
            for hook in hooks:
                hook.remove()

        # Scheme A: apply final norm only to the last stage.
        # V-JEPA 2.1 uses norms_block[-1] as the final norm (no model.norm).
        last_stage = max(self.stage_indices)
        if (
            last_stage == num_layers
            and last_stage in captured
            and self._final_norm is not None
        ):
            captured[last_stage] = self._final_norm(captured[last_stage])

        return captured

    # ------------------------------------------------------------------
    # Mode A: standard single-image forward
    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_features(
        self, pixel_values: torch.Tensor
    ) -> Dict[int, StageFeatures]:
        """Standard batched forward; return features at each stage.

        Parameters
        ----------
        pixel_values : (B, C, H, W) preprocessed tensor on self.device.

        Each image is self-replicated to a 2-frame pseudo-video [img, img]
        to satisfy tubelet_size=2. This yields 1 temporal step × N_spatial
        tokens per image — purely spatial, no cross-image contamination.

        V-JEPA 2.1 forward expects (B, C, T, H, W) — channels before temporal.

        Raises RuntimeError if called when pair_forward=True was set at
        construction time (use extract_features_pair instead).
        """
        if self._pair_forward:
            raise RuntimeError(
                "This VJEPA2_1Wrapper was constructed with pair_forward=True. "
                "Use extract_features_pair(img1, img2) instead, or rebuild "
                "with pair_forward=False for single-image mode."
            )

        if pixel_values.dtype != self.dtype:
            pixel_values = pixel_values.to(self.dtype)

        B = pixel_values.shape[0]

        # (B, C, H, W) → (B, C, 2, H, W): replicate along temporal axis.
        # V-JEPA 2.1 VisionTransformer.forward expects (B, C, T, H, W).
        pseudo_video = pixel_values.unsqueeze(2).expand(-1, -1, 2, -1, -1).contiguous()

        captured = self._forward_with_hooks(pseudo_video)

        # Verify: 2 frames / tubelet_size=2 → 1 temporal step → N_spatial tokens.
        first_stage = self.stage_indices[0]
        if first_stage in captured:
            h0 = captured[first_stage]
            if h0.shape[1] != self._n_patches:
                raise RuntimeError(
                    f"Unexpected token count {h0.shape[1]} at stage {first_stage}; "
                    f"expected {self._n_patches} (= {self.num_patches_per_side}^2). "
                    f"Check input_size={self.input_size}, patch_size={self.patch_size}, "
                    f"and that the model uses tubelet_size=2."
                )

        stage_feats: Dict[int, StageFeatures] = {}
        for s in self.stage_indices:
            h = captured[s]  # (B, N_spatial, D)
            patches = h
            pooled_mean, pooled_max = self._pool_mean_max(patches)
            stage_feats[s] = StageFeatures(
                cls=pooled_mean.contiguous(),
                pooled_mean=pooled_mean.contiguous(),
                pooled_max=pooled_max.contiguous(),
                patches=patches.contiguous(),
            )

        return stage_feats

    # ------------------------------------------------------------------
    # Mode B: pair-aware forward (2 images, kept for backward compat)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_features_pair(
        self,
        image1_pixels: torch.Tensor,
        image2_pixels: torch.Tensor,
    ) -> Tuple[Dict[int, StageFeatures], Dict[int, StageFeatures]]:
        """Pair-aware forward; return per-image stage features.

        Parameters
        ----------
        image1_pixels : (B, 3, 384, 384)
        image2_pixels : (B, 3, 384, 384)

        Returns
        -------
        (stage_feats_image1, stage_feats_image2)
            Each is Dict[int, StageFeatures] with batch dim B.
            image1 features are CONTEXTUALIZED by image2 via cross-frame
            attention (and vice versa).

        Raises RuntimeError if called when pair_forward=False.
        """
        all_feats = self.extract_features_multi([image1_pixels, image2_pixels])
        return all_feats[0], all_feats[1]

    # ------------------------------------------------------------------
    # Mode C: multi-image forward (arbitrary N >= 2)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_features_multi(
        self,
        images_pixels: List[torch.Tensor],
    ) -> List[Dict[int, StageFeatures]]:
        """Multi-image forward with full cross-frame attention.

        Builds a 2N-frame pseudo-video [img1,img1,img2,img2,...,imgN,imgN]
        and runs a single forward pass so every image's tokens are
        contextualized by all other images via 3D-RoPE attention.

        Parameters
        ----------
        images_pixels : list of N tensors, each (B, 3, 384, 384)
            All tensors must have the same shape. N >= 2.

        Returns
        -------
        List of N dicts, each Dict[int, StageFeatures] with batch dim B.
        The i-th dict contains features for the i-th image, cross-attended
        with all other images.

        Raises RuntimeError if called when pair_forward=False.
        """
        if not self._pair_forward:
            raise RuntimeError(
                "This VJEPA2_1Wrapper was constructed with pair_forward=False. "
                "Use extract_features(pixel_values) instead, or rebuild "
                "with pair_forward=True for multi-image mode."
            )

        N = len(images_pixels)
        if N < 2:
            raise ValueError(
                f"extract_features_multi requires at least 2 images, got {N}."
            )

        ref_shape = images_pixels[0].shape
        for i, img in enumerate(images_pixels):
            assert img.shape == ref_shape, (
                f"All images must have the same shape; image 0 is {tuple(ref_shape)}, "
                f"image {i} is {tuple(img.shape)}."
            )

        # Cast dtype.
        imgs = [
            img.to(self.dtype) if img.dtype != self.dtype else img
            for img in images_pixels
        ]

        B, C, H, W = imgs[0].shape

        # Build 2N-frame pseudo-video: [img0,img0, img1,img1, ..., imgN-1,imgN-1]
        # Shape: (B, C, 2N, H, W)
        frames = []
        for img in imgs:
            frames.append(img)
            frames.append(img)
        pseudo_video = torch.stack(frames, dim=2)  # (B, C, 2N, H, W)

        captured = self._forward_with_hooks(pseudo_video)

        N_spatial = self._n_patches  # 576 at 384/16

        # Verify token count: 2N frames / tubelet_size=2 → N temporal steps → N*N_spatial tokens.
        first_stage = self.stage_indices[0]
        if first_stage in captured:
            h0 = captured[first_stage]
            expected_total = N * N_spatial
            if h0.shape[1] != expected_total:
                raise RuntimeError(
                    f"Unexpected token count {h0.shape[1]} at stage {first_stage}; "
                    f"expected {expected_total} (= {N} × {N_spatial}) for {N}-image forward mode."
                )

        # Build per-image StageFeatures by slicing along the token dimension.
        all_feats: List[Dict[int, StageFeatures]] = [{} for _ in range(N)]

        for s in self.stage_indices:
            h = captured[s]  # (B, N*N_spatial, D)

            # Reshape to (B, N, N_spatial, D) and split per image.
            h_view = h.view(B, N, N_spatial, self.hidden_dim)

            for i in range(N):
                patches_i = h_view[:, i].contiguous()  # (B, N_spatial, D)
                pm_i, pmax_i = self._pool_mean_max(patches_i)
                all_feats[i][s] = StageFeatures(
                    cls=pm_i.contiguous(),
                    pooled_mean=pm_i.contiguous(),
                    pooled_max=pmax_i.contiguous(),
                    patches=patches_i,
                )

        return all_feats

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def describe(self) -> Dict:
        d = super().describe()
        d["hub_dir"] = self._hub_dir
        d["checkpoint_path"] = self._checkpoint_path
        d["tubelet_size"] = self._tubelet_size
        d["pair_forward"] = self._pair_forward
        d["forward_mode"] = (
            "pair_joint_4frames_cross_attended"
            if self._pair_forward
            else "single_image_self_replicate_2frames"
        )
        d["has_cls_token"] = False
        d["cls_field_semantics"] = "pooled_mean_fallback_no_native_cls"
        d["pretraining_objective"] = "dense_predictive_loss_deep_self_supervision_v2_1"
        d["model_version"] = "vjepa2.1"
        return d
