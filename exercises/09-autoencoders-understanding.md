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

# Understanding exercises

**Autoencoders**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 9*

---

## Problem 1 — Tied-weight linear autoencoder

**Given:** a dataset of $N$ $d$-dimensional feature vectors, where the $n$-th sample is $\mathbf{x}^{(n)} \in \mathbb{R}^{d}$. Consider a linear autoencoder with one hidden layer of $M$ neurons, no bias and linear activation functions:

$$\mathbf{c}^{(n)} = \mathbf{W}\mathbf{x}^{(n)}, \qquad \tilde{\mathbf{x}}^{(n)} = \mathbf{W}^{\top}\mathbf{c}^{(n)},$$

where the weights are tied.

**Task:**

1. Assuming a mean squared error loss and tied weights, write the loss function of this autoencoder.
2. Assume $d > M$. What do we call this type of autoencoder?

---

## Problem 2 — PCA and linear autoencoders

**Given:** each sample is represented in an orthonormal basis $\mathbf{u}_1,\dots,\mathbf{u}_d$:

$$\mathbf{x}^{(n)} = \bar{\mathbf{x}} + \sum_{i=1}^{d} z_i^{(n)}\mathbf{u}_i,$$

where $z_i^{(n)}$ are the projection coefficients and $\bar{\mathbf{x}}$ is the mean vector. Keep only the first $M$ components to reconstruct $\hat{\mathbf{x}}^{(n)}$. The reconstruction loss is

$$L = \frac{1}{N}\sum_{i=M+1}^{d}\sum_{n=1}^{N}\left[(\mathbf{x}^{(n)}-\bar{\mathbf{x}})^{\top}\mathbf{u}_i\right]^2.$$

**Task:**

1. Show that

   $$L = \sum_{i=M+1}^{d}\mathbf{u}_i^{\top}\hat{\boldsymbol{\Sigma}}\mathbf{u}_i, \qquad \hat{\Sigma}_{ij} = \frac{1}{N}\sum_{n=1}^{N}(x_i^{(n)}-\bar{x}_i)(x_j^{(n)}-\bar{x}_j),$$

   where $\hat{\boldsymbol{\Sigma}}$ is the data covariance matrix.

2. How do you interpret this expression? What is the connection between the representation obtained by doing PCA and the representation obtained by minimizing the loss of the linear autoencoder in Problem 1?

---

## Problem 2 — Linear autoencoder versus PCA

**Task:**

1. Describe the similarities between the linear autoencoder and PCA.
2. What separates the autoencoder solution from the PCA solution?
