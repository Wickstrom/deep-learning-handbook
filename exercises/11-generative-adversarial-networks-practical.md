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

# Practical exercises

**Generative Adversarial Networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 11*

---

## Practical 1 — Bivariate normal GAN

Using your preferred deep-learning framework, implement a GAN that generates samples from a bivariate normal distribution with mean vector

$$\boldsymbol{\mu}=\begin{bmatrix}5.1\\1.7\end{bmatrix}$$

and covariance matrix

$$\boldsymbol{\Sigma}=\begin{bmatrix}2 & 0.3\\0.3 & 1.2\end{bmatrix}.$$

- Train the generator and discriminator.
- Visualize the generated samples together with the target distribution.
- Compare the sample mean and covariance with the target values.
- Discuss the training behavior and any instabilities you observe.

---

## Practical 2 — MNIST GAN

Implement and train a GAN for handwritten digits on MNIST with the following architecture:

- Discriminator: $(784, 500) \to (500, 500) \to (500, 1)$
- Generator: $(128, 500) \to (500, 500) \to (500, 784)$

**Tasks:**

1. Train the GAN on the MNIST training set.
2. Plot the generator and discriminator losses during training.
3. Compare the observed loss curves with the discussion in Understanding 1.
4. Use the trained generator to generate handwritten digits and inspect the samples.

<div class="callout">

The provided exercise bank does not cover WGAN, DCGAN, progressive growing, mode collapse or GAN evaluation metrics.

</div>
