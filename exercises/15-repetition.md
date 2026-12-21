---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
style: |
  section {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 25px;
    line-height: 1.36;
    color: #0f172a;
    padding: 34px 54px 44px;
  }
  section h1 {
    font-size: 54px;
    color: #0f172a;
    margin-bottom: 12px;
  }
  section h2 {
    font-size: 38px;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 12px 0;
    padding-bottom: 6px;
    border-bottom: 3px solid #2563eb;
    display: inline-block;
  }
  section p {
    margin: 0.32em 0;
  }
  section ul, section ol {
    margin: 0.3em 0 0.3em 1.05em;
  }
  section li {
    margin: 0.24em 0;
  }
  section strong {
    color: #0f172a;
  }
  section a {
    color: #2563eb;
    text-decoration: none;
  }
  section code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.88em;
  }
  section .katex-display {
    font-size: 1.12em;
    margin: 0.5em 0;
  }
  section blockquote {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 12px 18px;
    margin: 0.5em 0;
    border-radius: 0 8px 8px 0;
    font-size: 1.02em;
  }
  section table {
    margin: 0.45em auto;
    border-collapse: collapse;
    font-size: 1.05em;
  }
  section th, section td {
    padding: 4px 20px;
  }
  section::after {
    color: #94a3b8;
    font-size: 14px;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Repetition**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 15*

---

## Understanding — Review questions

1. **Self-supervised transfer:** explain how self-supervised learning can be used in the context of transfer learning.
2. **Dropout in Bayesian deep learning:** explain the role of Dropout in Bayesian deep learning, and how Monte Carlo Dropout gives predictive uncertainty.
3. **Backpropagation for visualization:** explain how backpropagation can be used to visualize and understand the prediction of a neural network. How is the backpropagation algorithm altered in guided backpropagation?

---

## Practical 1 — Clustering module (CM)

The clustering module is a neural interpretation of an isotropic Gaussian mixture model with a Dirichlet prior. For $K$ clusters, with encoder $\mathcal{E}$ and decoder $\mathcal{D}$,

$$\mathcal{E}(\mathbf{x}) = \mathrm{softmax}(\mathbf{W}_e\mathbf{x}+\mathbf{B}_e) = \boldsymbol{\gamma}\in\mathbb{R}^K, \qquad \mathcal{D}(\boldsymbol{\gamma}) = \mathbf{W}_d\boldsymbol{\gamma}+\mathbf{B}_d.$$

The probability that $\mathbf{x}$ belongs to cluster $k$ is $\gamma_k$. The centroid $\boldsymbol{\mu}_k$ is $\mathcal{D}(\mathbf{e}_k)$.

---

## Practical 1 — Clustering module objective

For inputs $\mathbf{X}=(\mathbf{x}_i)$, probabilities $\boldsymbol{\Gamma}=\mathcal{E}(\mathbf{X})=(\gamma_{ik})$, reconstructions $\bar{\mathbf{X}}=\mathcal{D}(\boldsymbol{\Gamma})$, centroids $\mathbf{M}=(\boldsymbol{\mu}_k)$ and concentration $\alpha>0$:

$$\begin{aligned}
\mathcal{L}_{\mathrm{CM}}(\mathbf{X}) =\;& \sum_{i=1}^{N}\|\mathbf{x}_i-\bar{\mathbf{x}}_i\|^2 + \sum_{i=1}^{N}\sum_{k=1}^{K}\gamma_{ik}(1-\gamma_{ik})\|\boldsymbol{\mu}_k\|^2 \\
&- \sum_{k=1}^{K}\sum_{\substack{l=1\\l\neq k}}^{K}\mathbf{U}_{kl}
+ \sum_{k=1}^{K}(1-\alpha)\log\left(\frac{1}{N}\sum_{i=1}^{N}\gamma_{ik}\right),
\end{aligned}$$

where $\mathbf{U}=(\boldsymbol{\Gamma}^{\top}\boldsymbol{\Gamma}) * (\mathbf{M}\mathbf{M}^{\top})$ and $*$ is element-wise multiplication.

---

## Practical 1 — Two moons clustering tasks

1. Generate a two-moons dataset with $N=2000$ samples using `scikit-learn`.
2. Cluster it with **k-means** and with a **Gaussian mixture model (GMM)**. Evaluate both with the adjusted Rand index (ARI) and normalized mutual information (NMI).
3. Implement the **CM** above and train it on the two-moons dataset with:
   - $\alpha=11$;
   - batch size 20;
   - Adam optimizer with learning rate $10^{-4}$.

---

## Practical 1 — AE-CM

Nest CM inside a deep autoencoder (**AE-CM**). The encoder has one hidden layer of 20 units with ReLU followed by a 1-unit linear layer ($z\in\mathbb{R}$); the decoder mirrors the encoder. Its loss is

$$\begin{aligned}
\mathcal{L}_{\mathrm{AE\text{-}CM}}(\mathbf{X}) =\;& \beta\sum_{i=1}^{N}\|\mathbf{x}_i-\bar{\mathbf{x}}_i\|^2 + \sum_{i=1}^{N}\|z_i-\bar{z}_i\|^2 \\
&+ \sum_{i=1}^{N}\sum_{k=1}^{K}\gamma_{ik}(1-\gamma_{ik})
+ \sum_{k=1}^{K}(1-\alpha)\log\left(\frac{1}{N}\sum_{i=1}^{N}\gamma_{ik}\right) \\
&+ \lambda\|\mathbf{M}^{\top}\mathbf{M}-\mathbf{I}_K\|_1,
\end{aligned}$$

with $\alpha,\beta,\lambda>0$.

**Tasks:**

4. Train AE-CM with $\alpha=11$, $\beta=0.001$, $\lambda=0.001$, batch size 20 and Adam with learning rate $10^{-4}$.
5. Increase the number of autoencoder layers until the model is able to perfectly cluster the dataset.

---

## Practical 2 — MNIST autoencoder clustering

1. Implement and train an autoencoder on MNIST with:
   - Encoder $F_A$: $d-500-500-2000-10$, where $d=784$ is the input dimension.
   - Decoder: $10-2000-500-500-d$.
2. Extract features from the hidden layer with 10 outputs and cluster them into 10 classes using k-means:

   $$C = F_C(F_A(X)).$$

   Report the clustering accuracy.
3. Apply **N2D (Not too deep)** clustering:

   $$C = F_C(F_M(F_A(X))),$$

   where $F_M$ is a manifold learner. Use t-SNE as $F_M$ and k-means as $F_C$, starting from the encoder features. Compare the accuracy with the k-means result above.

   You may experiment with the t-SNE output dimension; a 2-dimensional output is recommended for visualizing the learned clusters.
