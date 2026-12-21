---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 9 — Autoencoders**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Autoencoder basics:** explain the encoder, decoder, latent code, reconstruction loss and bottleneck.
- **Linear autoencoder and PCA:** derive the loss for a linear autoencoder with tied weights and show its connection to PCA.
- **Overcomplete autoencoders:** explain why an autoencoder can learn the identity mapping and how tied weights or regularization limit capacity.
- **Regularized variants:** compare sparse, denoising, contractive and masked autoencoders.
- **Applications:** explain layerwise pretraining, latent interpolation, convolutional and recurrent autoencoders, and context encoders for inpainting.

---

## Practical exercises

- Train a multilayer autoencoder on MNIST with a 2D latent code; visualize reconstructions and the latent space, and vary depth, activations and loss.
- Implement a denoising autoencoder and compare reconstructions across noise levels.
- Use autoencoder features for clustering: train an encoder on MNIST (or two moons) and cluster the learned representation with k-means and t-SNE.
- Optional: train a convolutional autoencoder for inpainting or a masked autoencoder.
