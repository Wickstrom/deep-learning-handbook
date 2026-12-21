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

**Variational Autoencoders**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 10*

---

## Practical 1 — MNIST VAE

Implement and train a VAE on MNIST with the following architecture:

- Encoder: $(784, 500) \to (500, 500) \to (500, 128)$
- Decoder: $(128, 500) \to (500, 500) \to (500, 784)$

**Tasks:**

1. Train the VAE on the MNIST training set.
2. Use the decoder to generate handwritten digits from sampled latent vectors.
3. Embed a digit `3` and a digit `8` with the encoder and generate samples by linearly interpolating between their latent representations.
4. Repeat the latent-space interpolation for other pairs of digits.
5. Visualize the generated and interpolated digits and discuss what you observe.

---

## Practical 2 — Exponential latent space VAE

In a standard VAE the latent prior is normal. An exponential distribution also admits a differentiable reparameterization through its inverse CDF.

Given $a \sim \mathrm{Uniform}(0,1)$,

$$x = -\frac{1}{\lambda}\ln(a) \sim \mathrm{Exp}(\lambda).$$

**Task:** implement a VAE that uses the exponential distribution in the latent space instead of a normal distribution. Train it on the same digit data and compare its generation and latent-space behaviour with the Gaussian VAE in Practical 1.

<div class="callout">

The provided exercise bank does not cover conditional VAEs or $\beta$-VAEs.

</div>
