from dataclasses import dataclass, field
from typing import Optional

try:
    from accelerate.utils import ParallelismConfig as _PC
except Exception:
    class _PC:
        pass

import transformers.training_args as _ta
if not hasattr(_ta, "ParallelismConfig"):
    _ta.ParallelismConfig = _PC

from transformers import TrainingArguments as HFTrainingArguments
from trl import DPOConfig as DPOConfigTRL
from trl import GRPOConfig as GRPOConfigTRL


@dataclass
class ModelArguments:
    model_id: Optional[str] = field(default="Qwen/Qwen2-VL-7B-Instruct")


@dataclass
class CLSArguments(HFTrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    freeze_vision_tower: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_merger: bool = field(default=False)
    disable_flash_attn2: bool = field(default=False)
    unfreeze_topk_llm: int = 0
    unfreeze_topk_vision: int = 0
    mlp_head_dim: Optional[int] = field(default=0)
    mlp_head_dropout: Optional[float] = field(default=0.0)
    
    loss_type : str = field(
        default="cross_entropy",
        metadata={"help": "Loss type to use. Should be one of `cross_entropy`, `focal_loss`, `class_balanced_cross_entropy`, or `class_balanced_focal_loss`."}
    )
    focal_alpha: Optional[str] = field(
        default=None,
        metadata={"help": "Focal Loss alpha value. If None use CrossEntropyLoss. ex '1.0,7.5'"}
    )
    focal_gamma: float = field(
        default=0.0,
        metadata={"help": "Focal Loss gamma value"}
    )
    num_labels: int = field(
        default=2,
        metadata={"help": "Number of labels for classification."}
    )
    class_balanced_beta: float = field(
        default=0.999,
        metadata={"help": "Beta value for Class Balanced Loss. If 0.0, use standard CrossEntropyLoss."}
    )
    early_stopping_patience: int = field(
        default=0,
        metadata={"help": "Number of epochs with no improvement after which training will be stopped."}
    )
    early_stopping_threshold: float = field(
        default=0.0,
        metadata={"help": "Minimum change in the monitored quantity to qualify as an improvement."}
    )

    max_seq_length: int = field(
        default=32768, # This is the default value of the qwen2-vl model
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    head_lr: Optional[float] = None
    lora_namespan_exclude: str = field(default=None, metadata={"help": "List of namespan to exclude for LoRA"})
    num_lora_modules: int = -1
    use_liger_kernel: bool = True


@dataclass
class TrainingArguments(HFTrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    freeze_vision_tower: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_merger: bool = field(default=False)
    disable_flash_attn2: bool = field(default=False)
    unfreeze_topk_llm: int = 0
    unfreeze_topk_vision: int = 0

    max_seq_length: int = field(
        default=32768, # This is the default value of the qwen2-vl model
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )

    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    lora_namespan_exclude: str = field(default=None, metadata={"help": "List of namespan to exclude for LoRA"})
    num_lora_modules: int = -1
    use_liger_kernel: bool = True

    # Generation-based evaluation settings
    generation_max_new_tokens: int = field(
        default=512,
        metadata={"help": "Maximum number of new tokens to generate during evaluation."}
    )

    # ------------------------------------------------------------------ #
    # DaVEI: Pluggable Encoder + Pair Projector settings                 #
    # ------------------------------------------------------------------ #
    encoder_type: str = field(
        default="vjepa",
        metadata={"help": "Which second vision encoder to use. "
                          "Supported: "
                          "'vjepa' (V-JEPA 2.1 ViT-L, joint encoding — all images cross-attended via 3D-RoPE pseudo-video), "
                          "'vjepa_separate' (V-JEPA 2.1 ViT-L, separate encoding — each image encoded independently as [img,img]), "
                          "'dinov3' (DINOv3 ViT-L/16, independent per-image encoding), "
                          "'videomae' (VideoMAEv2 ViT-L/16, joint multi-image encoding via pseudo-video), "
                          "'internvideo_next' (InternVideoNext ViT-L/14 @224, joint multi-image encoding via N-frame "
                          "pseudo-video with tubelet_size=1; 256 tokens/frame, hidden_dim=1024). "
                          "Add new types by registering a factory in model/qwen35_vjepa_fusion.py."},
    )
    encoder_hub_dir: Optional[str] = field(
        default=None,
        metadata={"help": "For hub-loaded encoders (e.g. V-JEPA): path to local repo clone. "
                          "Leave empty for HuggingFace-loaded encoders."},
    )
    encoder_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the encoder checkpoint file (.pt, .bin, etc.)."},
    )
    encoder_stage_idx: int = field(
        default=24,
        metadata={"help": "For multi-stage encoders (e.g. V-JEPA): which transformer block to use "
                          "(1-indexed, 24=final for ViT-L). Ignored by single-stage encoders."},
    )
    projector_in_dim: int = field(
        default=0,
        metadata={"help": "Encoder hidden dim fed into PairProjector. "
                          "Set to 0 to auto-detect from encoder.hidden_dim after loading."},
    )
    # ── Backward-compat aliases (old V-JEPA param names) ─────────────────
    # These are accepted on the CLI and mapped to the new names in train_diff.py.
    vjepa_hub_dir: Optional[str] = field(
        default=None,
        metadata={"help": "[Deprecated] Use --encoder_hub_dir instead."},
    )
    vjepa_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "[Deprecated] Use --encoder_checkpoint_path instead."},
    )
    vjepa_stage_idx: int = field(
        default=-1,
        metadata={"help": "[Deprecated] Use --encoder_stage_idx instead."},
    )
    projector_out_dim: int = field(
        default=4096,
        metadata={"help": "LLM embedding dim (4096 for Qwen3.5-9B)."},
    )
    projector_hidden_dim: int = field(
        default=4096,
        metadata={"help": "PairProjector MLP hidden dim."},
    )
    projector_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Learning rate for PairProjector. If None, uses the global learning_rate."},
    )
    projector_checkpoint: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to a pre-trained PairProjector checkpoint (.pt file, i.e. projector.pt "
                "saved by a previous DaVEI run). If provided, the projector weights are "
                "loaded from this file before training begins. If None (default), the "
                "projector is initialised from scratch using the default weight init."
            )
        },
    )

@dataclass
class DPOArguments(DPOConfigTRL):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    freeze_vision_tower: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_merger: bool = field(default=False)
    disable_flash_attn2: bool = field(default=False)
    unfreeze_topk_llm: int = 0
    unfreeze_topk_vision: int = 0

    max_seq_length: int = field(
        default=32768, # This is the default value of the qwen2-vl model
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    lora_namespan_exclude: str = field(default=None, metadata={"help": "List of namespan to exclude for LoRA"})
    num_lora_modules: int = -1
    use_liger_loss: bool = True
    beta: float = field(
        default=0.1,
        metadata={"help": "The beta value for DPO."}
    )
    precompute_ref_log_probs: bool = field(
        default=False,
        metadata={"help": "Whether to precompute the reference log probabilities."}
    )
    dpo_loss:str = field(
        default="sigmoid",
        metadata={"help": "The type of DPO loss to use."}
    )

@dataclass
class GRPOArguments(GRPOConfigTRL):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    freeze_vision_tower: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_merger: bool = field(default=False)
    disable_flash_attn2: bool = field(default=False)
    unfreeze_topk_llm: int = 0
    unfreeze_topk_vision: int = 0

    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    lora_namespan_exclude: str = field(default=None, metadata={"help": "List of namespan to exclude for LoRA"})
    num_lora_modules: int = -1
    beta: float = field(
        default=0.04,
        metadata={
            "help": "KL coefficient. If `0.0`, the reference model is not loaded, reducing memory usage and improving "
            "training speed, but may be numerically unstable for long training runs."
        },
    )
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: int = 50
    min_p: Optional[float] = None
    repetition_penalty: float = 1.0
    max_completion_length: int = 256
    max_prompt_length: int = 512
    use_liger_loss: bool = True


@dataclass
class DataArguments:
    data_path: str = field(
        default=None,
        metadata={
            "help": (
                "Path to the training data. Two formats are accepted:\n"
                "  1. dataset_info.json (recommended): a JSON file containing a list of "
                "dataset descriptors, each with a 'data_path' key and an optional "
                "'image_folder' key, e.g.\n"
                "     [{\"data_path\": \"/data/a.json\", \"image_folder\": \"/data/imgs\"}, "
                "{\"data_path\": \"/data/b.json\"}]\n"
                "  2. Legacy: a single raw sample-list JSON file (original behaviour)."
            )
        },
    )
    eval_path: str= field(
        default=None, metadata={"help": "Path to the evaluation data."}
    )
    eval_image_folder: Optional[str] = field(
        default=None, metadata={"help": "Path to the evaluation image data."}
    )
    lazy_preprocess: bool = False
    image_folder: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to the image folder. "
                "When multiple data_path values are provided, you can supply a matching "
                "comma-separated list of image folders (one per dataset), or a single folder "
                "that is shared across all datasets."
            )
        },
    )
    image_min_pixels: Optional[int] = field(default=3136)
    image_max_pixels: Optional[int] = field(default=12845056)
    video_min_pixels: Optional[int] = field(default=100352)
    video_max_pixels: Optional[int] = field(default=602112)
    image_resized_width: int = field(default=None)
    image_resized_height: int = field(default=None)
    video_resized_width: int = field(default=None)
    video_resized_height: int = field(default=None)
    fps: Optional[int] = field(default=None, metadata={"help": "Frames per second for video data."})
    nframes: Optional[int] = field(default=None, metadata={"help": "Number of frames for video data."})
    enable_reasoning: bool = field(
        default=False,
        metadata={"help": "Enable reasoning-field parsing and model-specific <think> prompt formatting when supported."},
    )
