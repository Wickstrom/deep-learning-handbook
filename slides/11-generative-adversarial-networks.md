---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Generative Adversarial Networks

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 11 · 10 March · under construction*

---

## Lecture outline

- Generative adversarial networks
- Training
- Improved training and generation
- Applications

---

## Generative adversarial networks

- Generator maps noise to samples
- Discriminator distinguishes real from generated samples
- Two-player minimax game
- Generator tries to fool the discriminator
- No explicit density function

---

## Training

- Alternate discriminator and generator updates
- Discriminator: gradient ascent on real/fake classification
- Generator: gradient descent through the discriminator
- Often unstable: oscillation instead of convergence
- Mode collapse
- Sensitive to architecture and hyperparameters

---

## Improved training and generation

- Wasserstein GAN and earth mover distance
- DCGAN: convolutional architecture guidelines
- Progressive growing
- Latent interpolation
- Evaluation remains partly subjective

---

## Applications

- Image generation
- Super-resolution with SRGAN
- Conditional and attribute-based generation
- Conclusion: strong samples, but harder optimization than VAEs
