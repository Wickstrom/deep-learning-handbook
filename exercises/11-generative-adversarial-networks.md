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

**Generative Adversarial Networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 11*

---

## Understanding 1 — The GAN objective

A GAN has a generator $G$ that maps noise $\mathbf{z}\sim p_{\mathbf{z}}$ to samples, and a discriminator $D$ that tries to distinguish real data from generated samples. The minimax objective is

$$\min_G \max_D\; V(D,G) = \mathbb{E}_{\mathbf{x}\sim p_{\mathrm{data}}}\left[\log D(\mathbf{x})\right] + \mathbb{E}_{\mathbf{z}\sim p_{\mathbf{z}}}\left[\log\left(1-D(G(\mathbf{z}))\right)\right].$$

**Task:**

1. Describe each term of the objective.
2. Explain how alternating between optimizing $D$ and $G$ is intended to reach the goal of sampling from the data distribution.
3. If the generator succeeds, what should a plot of the discriminator and generator cost curves look like as a function of training iterations? Explain why.

---

## Understanding 2 — Optimal discriminator

Fix the generator $G$ and consider the discriminator objective

$$V(D,G) = \int p_{\mathrm{data}}(\mathbf{x})\log D(\mathbf{x})\,d\mathbf{x} + \int p_g(\mathbf{x})\log\left(1-D(\mathbf{x})\right)d\mathbf{x},$$

where $p_g$ is the distribution induced by $G$.

**Task:**

1. Show that the optimal discriminator for a fixed generator is

   $$D^*(\mathbf{x}) = \frac{p_{\mathrm{data}}(\mathbf{x})}{p_{\mathrm{data}}(\mathbf{x})+p_g(\mathbf{x})}.$$

2. When $p_g=p_{\mathrm{data}}$, show that $D^*(\mathbf{x})=\tfrac12$.
3. Show that substituting this optimum gives $V(D^*,G)=-\log 4$.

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
