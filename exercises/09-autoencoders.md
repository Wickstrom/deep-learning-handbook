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

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **Tied-weight autoencoder:** with linear activations, no bias, one hidden layer of size M and tied weights, write the MSE loss; if d > M, what is this autoencoder called? *(exercises/autoencoders/ae.tex)*
- **PCA connection:** show that the PCA reconstruction loss equals the sum of projected covariance terms; interpret the expression and connect the PCA representation to the linear autoencoder. *(exercises/autoencoders/ae.tex)*

*Not covered by the provided exercises: sparse, denoising, contractive and masked autoencoders, or the other application variants.*

---

## Practical exercises

- **Dimensionality reduction on digits:** train an autoencoder with a 2-dimensional code on the `sklearn` digits data; experiment with layers, neurons, activations and loss functions; visualize the code and compare with PCA. *(exercises/autoencoders/ae.tex)*
