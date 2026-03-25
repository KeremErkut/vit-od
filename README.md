# ViT-OD: Vision Transformer for Object Detection

A from-scratch implementation of a Vision Transformer (ViT) based object detection system built with PyTorch. Each architectural component is implemented as an independent, inspectable, and modifiable `nn.Module`.

## Motivation

This project was built to understand the internal mechanics of transformer-based vision models — not to use a black-box implementation. Every layer can be accessed, modified, and visualized independently.

## Architecture
```
Input Image [B, 3, 224, 224]
        |
PatchEmbedding        — Splits image into 196 non-overlapping 16x16 patches
        |
CLS Token + Positional Encoding
        |
EncoderBlock x6
  |- LayerNorm
  |- MultiHeadAttention (8 heads, attention weights exported)
  |- Residual Connection
  |- LayerNorm
  |- FeedForward (768 -> 3072 -> 768)
  |- Residual Connection
        |
DetectionHead
  |- Classification MLP  [B, 196, 21]   (20 classes + background)
  |- Bounding Box MLP    [B, 196, 4]    (x, y, w, h normalized)
```

## Project Structure
```
vit-od/
├── src/
│   ├── patch_embedding.py    — Image to patch token conversion
│   ├── attention.py          — Multi-head self-attention with weight export
│   ├── encoder.py            — Transformer encoder block
│   ├── vit.py                — Full ViT backbone + detection head
│   └── detection_head.py     — Classification and bounding box heads
├── notebooks/
│   └── exploration.ipynb     — Attention map visualization per layer and head
├── experiments/
│   └── results.md            — Layer modification experiments and observations
├── configs/
│   └── base_config.py        — All model and training hyperparameters
├── train.py                  — Training loop
└── requirements.txt          — Dependencies
```

## Setup
```bash
conda create -n vit-od python=3.10 -y
conda activate vit-od
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install matplotlib numpy pillow jupyter
```

Verify installation:
```python
import torch
print(torch.cuda.is_available())     # True
print(torch.cuda.get_device_name(0)) # {your GPU name} 
```

## Usage

Run end-to-end forward pass test:
```bash
python src/vit.py
```

Run training loop verification with dummy data:
```bash
python train.py
```

Launch attention map visualization:
```bash
jupyter notebook notebooks/exploration.ipynb
```

## Layer Inspection

Each encoder block exports its attention weights during the forward pass:
```python
model = ViT()
bboxes, logits, all_attn_weights = model(image)

# all_attn_weights: list of 6 tensors, each [B, 8, 197, 197]
# Access specific block and head
block_3_head_2 = all_attn_weights[2][0, 1]  # [197, 197]
```

## Configuration

All architectural parameters are centralized in `configs/base_config.py`:
```python
config = {
    "patch_size": 16,     # Patch resolution — affects token count
    "embed_dim": 768,     # Latent vector dimensionality
    "num_blocks": 6,      # Encoder depth
    "num_heads": 8,       # Attention heads per block
    "mlp_ratio": 4,       # FFN hidden dimension multiplier
    "dropout": 0.1,       # Regularization rate
    "num_classes": 20,    # PASCAL VOC
}
```

## Hardware

Developed and tested on NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM).
Batch size 32 with image resolution 224x224 fits comfortably within VRAM limits.

## References

### Core Papers
- Dosovitskiy et al., [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929), 2020
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017

### Conceptual Resources
- Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- Grant Sanderson (3Blue1Brown), [Neural Networks Series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

### Further Reading
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020), 2021
- Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020
- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), 2020
- Brown et al., [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165), 2020
- Hernandez et al., [Fact Finding: Attempting to Reverse-Engineer Factual Recall at the Neuron Level](https://www.alignmentforum.org/s/hpWHhjvjn67LJ4xXX)

## AI Assistance Disclosure

This project was developed with the assistance of an AI learning companion. The AI was used for:

- Source Suggestion
- Guiding implementation decisions and code structure
- Reviewing and debugging code during development

Every architectural decision and implementation detail was discussed and internalized before being committed.

- Used AI model in this project: Claude (Anthropic)