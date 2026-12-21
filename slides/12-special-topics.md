---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Special Topics

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 12 · 12 March · under construction*

---

## Lecture outline

- Denoising diffusion models
- Vision-language models
- Contrastive vision-language learning
- Modality gap and object bias

---

## Diffusion models

- Generative models: VAEs, GANs, flows, diffusion
- Forward process gradually adds noise
- Reverse process learns to denoise
- Training objective from a variational bound
- Practical choices: noise prediction, fixed schedule, covariance
- Strengths: high sample quality and likelihoods
- Weaknesses: slow sampling and training cost

---

## Diffusion in practice

- Conditional image generation
- Reconstructing under-sampled medical scans
- Comparison with GANs and VAEs
- Current research directions

---

## Vision-language models

- Vision and language as two major modalities
- Encoders turn images and text into representations
- Fusion: linear projection, cross-attention, early/intermediate/late
- Large vision-language models: vision encoder + linear projection + LLM
- Training: supervised, contrastive, reconstruction, masked modelling, cross-modal generation
- Applications: zero-shot classification, retrieval, captioning, visual instruction tuning

---

## Contrastive learning and CLIP

- Align matching image-text pairs
- Contrastive objective against mismatched pairs
- Train from scratch on large captioned datasets
- Zero-shot classification via text prompts
- Alternatives and extensions

---

## Modality gap and bias

- Image and text embeddings occupy separate regions
- Cone effect: embeddings are narrow in high-dimensional space
- Contrastive learning preserves the modality gap
- Object bias: strong on objects, weaker on attributes
- Information imbalance: captions are sparse and focus on salient objects
- Hypothesized links between modality gap, bias and performance
