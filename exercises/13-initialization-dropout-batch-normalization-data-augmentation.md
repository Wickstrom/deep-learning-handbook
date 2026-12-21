---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 13 — Initialization, Dropout, Batch Normalization and Data Augmentation**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Weight initialization:** explain why random initialization is needed and derive Xavier/Glorot and He initialization under their assumptions.
- **Initialization comparison:** compare Xavier and He initialization and their use with sigmoid/tanh vs ReLU.
- **Dropout:** explain training-time masking, test-time scaling, the ensemble interpretation and its use in Bayesian deep learning.
- **Batch normalization:** explain the normalization step, learnable scale/shift, training vs evaluation behaviour, and its effects on optimization and regularization.
- **Data augmentation:** list common image augmentations and explain when they are label-preserving; connect augmentation to invariances and small-data generalization.

---

## Practical exercises

- Implement Xavier and He initialization and compare training dynamics across network depths and activations.
- Add dropout and batch normalization to a small MLP or CNN; compare training/validation curves and convergence.
- Apply a data-augmentation pipeline to a small image dataset and measure the effect on validation accuracy.
- Optional: implement batch normalization forward and backward passes and verify gradients numerically.
