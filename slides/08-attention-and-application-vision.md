---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Attention and Application Vision

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 8 · 12 February · under construction*

---

## Lecture outline

- Transformers
- Pretraining and prompting
- Vision transformers
- Multi-modal transformers

---

## Transformers

- Introduced for sequence-to-sequence tasks in 2017
- Self-attention: queries, keys and values
- Multi-head attention
- Positional encoding
- Encoder-decoder architecture
- Parallel computation over sequence positions
- Fewer built-in assumptions about the data

---

## Pretraining and prompting

- Masked language modelling and next-token prediction
- Instruction training
- In-context learning
- Scaling to large datasets and models

---

## Vision transformers

- Represent an image as a sequence of patches
- Patch embeddings plus positional information
- Vision Transformer (ViT) vs CNN inductive biases
- Data-hungry; strong results with large-scale pretraining
- Swin Transformer: local attention and hierarchical merging
- Emergent properties in vision transformers
- ConvNeXt: modernizing CNN design toward transformers

---

## Multi-modal transformers

- Combine vision and language in one model
- Flamingo-style and Perceiver-style architectures
- Unified generative and multimodal models
- Trade-offs between modality-specific encoders and joint models
