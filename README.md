# DAVEI
Official PyTorch code of "Diving in Pairs: Probing-Driven Injection for Difference Perception in MLLMs", AAAI2027.

[[Project page]](https://zhengrongz.github.io/DAVEI/) [[Paper]](https://arxiv.org/abs/2612.33419) [[Checkpoint]](https://huggingface.co/Zhengrongzz/DAVEI)


## 🔥News
* **[2026.12.20]** DAVEI has been accepted to AAAI 2027!
* **[2026.12.20]** DAVEI is released to Arxiv! Code and checkpoint has been released!


## Installation

```bash
conda create -n davei python==3.11
pip install -r requirements.txt
```


## Training

### Finetune DAVEI

DAVEI trains a lightweight **Pair Projector** (~17–21M params) on top of a frozen Qwen3.5-9B VLM and a frozen second encoder. The LLM and ViT remain frozen by default.

Please download the corresponding vision representation checkpoint to serve as auxiliary encoder (default is V-JEPA2.1).

```bash
# Default: train Pair Projector only (encoder + LLM frozen)
bash scripts/finetune_davei.sh

# LoRA mode: train PairProjector + LLM LoRA adapters jointly
LORA_ENABLE=True bash scripts/finetune_davei.sh
```

### Merge LoRA (optional)

If trained with `LORA_ENABLE=True`, merge the LoRA adapter back into the base model before evaluation:

```bash
python src/merge_davei_lora.py \
    --lora-path  output/davei_run/lora_adapter \
    --model-base /path/to/Qwen3.5-9B \
    --save-path  output/davei_run/merged_qwen35 \
    --projector-path output/davei_run/projector.pt
```


## Evaluation

Please refer to the [`eval/`](eval/) folder for all evaluation scripts. Each benchmark supports two modes: `davei` (DAVEI model) and `qwen35` (plain Qwen3.5 baseline).

Common environment variables for all eval scripts:

| Variable | Description |
|----------|-------------|
| `QWEN_MODEL_PATH` | Path to Qwen3.5 base model |
| `ENCODER_TYPE` | Encoder type (`vjepa`, `dinov3`, `internvideo_next`, ...) |
| `ENCODER_CKPT_PATH` | Path to encoder checkpoint |
| `PROJECTOR_CKPT_DIR` | Path to trained DaVEI projector checkpoint |
| `NUM_GPUS` | Number of GPUs for parallel evaluation |

It is noted that if you want to evaluate Libero-Plus, please refer to the ImageWAM folder to generate multiple candidate trajectories first. (We provide the modified verison of ImageWAM to support multi-seed trajectories generation.)



## Citation
If you find this paper useful, please consider staring this repo and citing our paper!
```latex
@article{davei2026,
  title={Diving in Pairs: Probing-Driven Injection for Difference Perception in MLLMs},
  author={Yudi Shi and Shangzhe Di and Jiayin Cai and Weidi Xie},
  journal={arXiv preprint arXiv:2612.33419},
  year={2026}
}
```
