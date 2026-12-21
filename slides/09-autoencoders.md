---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Autoencoders

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 9 · 3 March · under construction*

---

## Lecture outline

- Unsupervised learning
- Autoencoder basics
- Regularized autoencoders
- Variants and applications

---

## Unsupervised representation learning

- Learn from data without labels
- Common tasks: clustering, representation learning, dimensionality reduction
- More data can improve representations
- A useful representation preserves relevant information

---

## Autoencoder basics

- Encoder maps input to a latent code
- Decoder reconstructs the input from the code
- Reconstruction loss, e.g. squared error
- Bottleneck limits capacity
- Risk of learning the identity mapping
- Tied weights reduce parameters
- Linear autoencoder is closely related to PCA

---

## Regularized autoencoders

- Sparse autoencoders: L1 penalty on the code
- Denoising autoencoders: reconstruct clean input from corrupted input
- Contractive autoencoders: penalize sensitivity to small perturbations
- Masked autoencoders: reconstruct masked input regions

---

## Variants and applications

- Deep autoencoders for compression and visualization
- Layerwise pretraining and supervised finetuning
- Convolutional autoencoders
- Recurrent encoder-decoder autoencoders
- Context encoders and inpainting
- Interpolation and generation in latent space
