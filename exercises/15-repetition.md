---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 15 — Repetition**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **Self-supervised transfer:** explain how self-supervised learning can be used in the context of transfer learning. *(Repetition/problem1)*
- **Dropout in Bayesian deep learning:** explain the role of Dropout in Bayesian deep learning. *(Repetition/problem1)*
- **Backpropagation for visualization:** explain how backpropagation can be used to visualize and understand predictions, and how guided backpropagation alters backpropagation. *(Repetition/problem1)*

---

## Practical exercises

- **Two moons clustering:** generate N=2000 two-moons samples; compare k-means and GMM with ARI and NMI; implement CM (alpha=11, batch size 20, Adam lr=1e-4) and AE-CM (one 20-unit ReLU hidden layer, one linear z layer, mirrored decoder; alpha=11, beta=0.001, lambda=0.001); increase depth until the data is perfectly clustered. *(Repetition/problem2)*
- **MNIST autoencoder clustering:** train the encoder d-500-500-2000-10 and decoder 10-2000-500-500-d; cluster the 10-dim features with k-means and report accuracy; apply N2D with t-SNE and k-means and compare accuracy. *(Repetition/problem3)*
