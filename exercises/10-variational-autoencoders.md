---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 10 — Variational Autoencoders**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Generative models:** compare tractable-density models such as PixelRNN/PixelCNN with approximate-density models such as VAEs.
- **VAE objective:** explain the reconstruction and KL terms in the variational lower bound and why the true posterior is intractable.
- **ELBO:** explain how the lower bound is derived and what optimizing it means for the data log-likelihood.
- **KL divergences:** derive the KL divergence between two univariate Gaussians or Bernoulli distributions and relate it to the VAE loss.
- **Reparameterization trick:** explain why it is needed and show that the reparameterized normal sample has the intended mean and variance.
- **Variants:** explain conditional VAEs and how beta-VAE encourages disentanglement.

---

## Practical exercises

- Implement and train a VAE on MNIST using an MLP encoder and decoder; implement the reconstruction plus KL loss.
- Generate new digit samples and visualize latent interpolations between digits.
- Run a beta sweep or conditional VAE experiment and inspect reconstruction/generation quality and latent structure.
- Optional: implement reparameterization for another tractable distribution.
