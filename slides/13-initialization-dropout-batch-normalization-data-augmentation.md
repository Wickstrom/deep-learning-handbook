---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Initialization, Dropout, Batch Normalization and Data Augmentation

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 13 · 17 March · under construction*

---

## Lecture outline

- Weight initialization
- Dropout
- Batch normalization
- Data augmentation

---

## Weight initialization

- Random initialization breaks symmetry between neurons
- Poor initialization can slow or prevent training
- Keep activation and gradient variance stable across layers
- Xavier/Glorot initialization for sigmoid and tanh
- He initialization for ReLU-like activations
- Considerations: fan-in, fan-out, network depth

---

## Dropout

- During training: randomly drop units with probability p
- Prevents co-adaptation and acts as regularization
- During testing: scale activations or average many predictions
- Interpretations: model averaging and approximate Bayesian inference
- Monte Carlo dropout: keep dropout on at test time for uncertainty

---

## Batch normalization

- Normalize layer activations across a mini-batch
- Learnable scale and shift parameters
- More stable training and less sensitive to initialization
- Improves gradient flow
- Has a regularization side effect
- Different behaviour in training and evaluation

---

## Data augmentation

- Label-preserving transformations expand the training set
- Common images augmentations: flips, rotations, random crops
- Jitter, noise, contrast changes, PCA colour shifts
- Especially useful for small datasets
- Can encode useful invariances
- Validate that augmentations preserve the label
