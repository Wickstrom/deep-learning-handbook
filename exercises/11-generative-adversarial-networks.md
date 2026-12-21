---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 11 — Generative Adversarial Networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **GAN objective:** describe each term in the minimax value function and explain the generator-discriminator game.
- **Equilibrium analysis:** show that the optimal discriminator outputs 1/2 when the generator matches the data distribution, and compute the corresponding game value.
- **Training dynamics:** explain alternating updates, instability and oscillation, and mode collapse.
- **Improved training:** explain Wasserstein GAN and the earth mover distance, plus DCGAN and progressive growing.
- **Evaluation:** discuss qualitative inspection, latent interpolation and the difficulty of evaluating GANs.
- **Applications:** explain the idea behind SRGAN and adversarial super-resolution.

---

## Practical exercises

- Implement a GAN that generates samples from a bivariate Gaussian; plot the generator and discriminator losses and samples during training.
- Implement a GAN on MNIST with MLP generator and discriminator; plot losses and inspect generated digits.
- Compare a standard GAN with a WGAN-style or DCGAN-style variant for stability and sample quality.
- Optional: condition the GAN on digit labels or try a small super-resolution experiment.
