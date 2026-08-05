from .load_model import (
    apply_qwen_vl_monkey_patches,
    load_qwen_vl_generation_model,
    load_qwen_vl_sequence_classification_model,
)
from .modeling_cls import (
    Qwen2VLForSequenceClassification,
    Qwen2_5_VLForSequenceClassification,
    Qwen3VLForSequenceClassification,
    Qwen3_5ForSequenceClassification,
    Qwen3_5MoeForSequenceClassification,
)

# DaVEI: V-JEPA + Pair Projector modules
from .pair_projector import PairProjector
from .vjepa_encoder_module import VJEPAEncoderModule
from .sequence_assembler import SequenceAssembler
from .qwen35_vjepa_fusion import Qwen35VJEPAFusionModel, FusionModelConfig

__all__ = [
    "apply_qwen_vl_monkey_patches",
    "load_qwen_vl_generation_model",
    "load_qwen_vl_sequence_classification_model",
    "Qwen2VLForSequenceClassification",
    "Qwen2_5_VLForSequenceClassification",
    "Qwen3VLForSequenceClassification",
    "Qwen3_5ForSequenceClassification",
    "Qwen3_5MoeForSequenceClassification",
    # DaVEI
    "PairProjector",
    "VJEPAEncoderModule",
    "SequenceAssembler",
    "Qwen35VJEPAFusionModel",
    "FusionModelConfig",
]

# Optional lazy imports for the pluggable encoder modules (kept out of the
# top-level `from ... import *` surface to avoid pulling heavy deps like
# flash_attn / timm at package import time). Import them explicitly, e.g.:
#   from model.internvideo_next_encoder_module import InternVideoNextEncoderModule
