---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Variational Autoencoders

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 10 · 5 March · under construction*

---

## Lecture outline

- Generative models
- Variational autoencoders
- Reparameterization trick
- Disentangled VAEs and applications

---

## Generative models

- Learn the underlying data distribution
- Tractable densities: PixelRNN/PixelCNN factorize the image likelihood
- Sample from the learned distribution
- Compare models by density, sampling and sample quality
- VAEs: approximate density

---

## Variational autoencoder

- Probabilistic version of an autoencoder
- Encoder predicts a distribution over latent variables
- Decoder reconstructs from a latent sample
- True posterior is intractable
- ELBO: reconstruction term plus KL to the prior
- Optimize a lower bound on the data log-likelihood

---

## Reparameterization trick

- Sampling from the encoder distribution blocks gradients
- Reparameterize sampling with an auxiliary noise variable
- Enables end-to-end training with standard backpropagation

---

## Latent space and variants

- Sampling: draw a latent vector and generate a new sample
- Interpolation: move between encoded examples
- Conditional VAE: condition on labels or other attributes
- beta-VAE: encourage disentangled latent factors
- Applications: generation, representation learning, translation
