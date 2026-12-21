---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 8 — Attention and Application Vision**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Self-attention:** explain queries, keys and values, the attention weights and scaled dot-product attention.
- **Transformer block:** explain multi-head attention, positional encoding, residual connections, normalization and feed-forward layers.
- **Pretraining:** explain masked language modelling, next-token prediction, instruction training and in-context learning.
- **Vision Transformer:** explain patch embeddings, the class token, and why ViT has different inductive biases from a CNN.
- **Vision transformer variants:** compare Swin-style local attention, emergent properties and ConvNeXt.
- **Multimodal transformers:** explain how models such as Flamingo or Perceiver combine vision and language.

---

## Practical exercises

- Implement scaled dot-product attention and multi-head attention from scratch; test padding and causal masks.
- Train a small Transformer encoder or decoder on a toy sequence task.
- Implement patch embedding and a tiny Vision Transformer on a small image dataset; compare with a CNN baseline.
- Optional: use a pretrained ViT for feature extraction or a CLIP-style model for zero-shot classification.
