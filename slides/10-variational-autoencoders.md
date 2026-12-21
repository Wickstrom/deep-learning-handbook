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
  section pre {
    font-size: 0.74em;
    line-height: 1.3;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 14px;
  }
  section pre code {
    font-size: 1em;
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
  figure { margin: 0; text-align: center; }
  figure img { max-width: 100%; height: auto; }
  .caption {
    font-size: 17px;
    color: #64748b;
    margin-top: 6px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 34px;
    align-items: center;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
  .callout.warn {
    border-left-color: #d97706;
    background: #fffbeb;
  }
  .callout.good {
    border-left-color: #059669;
    background: #ecfdf5;
  }
  .callout.bad {
    border-left-color: #dc2626;
    background: #fef2f2;
  }
  .callout.muted {
    border-left-color: #6b7280;
    background: #f9fafb;
  }
  section.compact {
    font-size: 21px;
  }
  section.compact h2 {
    font-size: 33px;
  }
  section.compact table {
    font-size: 0.98em;
  }
  section.compact li {
    margin: 0.14em 0;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Variational Autoencoders

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 10 · 5 March*

---

## Lecture outline

- Generative models and explicit densities
- From autoencoders to variational autoencoders
- The variational lower bound
- The reparameterization trick
- Generation and latent-space interpolation
- Conditional VAEs and beta-VAEs

---

## Generative models

A generative model learns the underlying distribution of the data so it can generate new samples and evaluate how likely data is.

- A good model compresses the data-generating process with far fewer parameters than the number of raw data points.
- “What I cannot create, I do not understand” — generation tests whether the model has captured structure.
- Models differ in how they represent probability:
  - **PixelRNN / PixelCNN:** factorise the image likelihood into conditional distributions over pixels. The density is tractable, but generation is sequential.
  - **Variational autoencoders:** learn an approximate density with a latent-variable model.
  - **Generative adversarial networks:** learn an implicit distribution through a generator, with no explicit likelihood.

---

## From autoencoders to probabilistic autoencoders

A variational autoencoder (VAE) makes the autoencoder probabilistic:

- The **encoder** does not output one code point. It predicts a distribution over latent variables for each input, typically a Gaussian with a mean and variance.
- A latent sample is drawn from that distribution.
- The **decoder** predicts a distribution over the reconstructed input given the latent sample.
- The model wants to maximize the likelihood of the data, integrating over all possible latent variables.
- That integral — the marginal likelihood — is intractable because the true posterior over latent variables cannot be computed for a deep network.

We need a tractable approximation to the likelihood.

---

## The variational lower bound

The VAE optimizes a lower bound on the data log-likelihood, the evidence lower bound (ELBO):

- **Reconstruction term:** the decoder should assign high probability to the input given latent samples from the encoder distribution.
- **KL term:** the encoder's approximate posterior should stay close to a chosen prior, usually a standard normal distribution.
- Optimizing the bound jointly trains the encoder and decoder with standard backpropagation.
- The gap between the true log-likelihood and the bound is the KL divergence between the approximate posterior and the true posterior; it is non-negative and generally intractable.
- Maximizing the bound therefore trades off accurate reconstruction against keeping the latent code compatible with the prior.

---

## Why the KL term matters

Without the KL term, the encoder could place each input in a tiny, arbitrary region of latent space, and sampling from the prior would not produce realistic data.

The KL term encourages the encoder distributions to overlap with the prior:

- Latent codes are regularised toward a simple, known distribution.
- Different inputs share a common latent space with meaningful volume.
- Sampling a latent vector from the prior and decoding it should generate a plausible sample.
- The strength of this regularisation controls the trade-off between reconstruction and generation quality.

VAEs therefore learn both a generative model and an encoder that maps data into the latent space.

---

## The reparameterization trick

Sampling from the encoder distribution appears to block gradients: random sampling is not differentiable, so backpropagation cannot flow from the decoder loss back to the encoder's mean and variance.

The reparameterization trick separates randomness from the learned parameters:

- Draw an auxiliary noise sample from a fixed distribution, such as a standard normal.
- Compute the latent variable deterministically by scaling and shifting that noise with the encoder's predicted mean and standard deviation.
- The stochasticity now enters through the independent noise, while the computation path from the encoder parameters to the latent sample is differentiable.
- Gradients pass through the scaling and shifting to the encoder, enabling end-to-end training with ordinary backpropagation.

The same trick works for other distributions when they can be reparameterised through a differentiable transformation of a simple random variable.

---

## Generation and latent-space interpolation

At test time, generation is simple:

1. Sample a latent vector from the prior, for example a standard normal.
2. Pass it through the decoder.
3. Sample or take the mean of the output distribution to produce a generated example.

Latent-space interpolation:

- Encode two examples to get their latent means.
- Interpolate between the two latent vectors in small steps.
- Decode each intermediate vector to obtain a smooth sequence of samples.
- If the latent space is well structured, semantics change smoothly, for example one digit morphing into another.
- Visualising the latent space in two dimensions helps diagnose gaps, clustering and entanglement.

---

## Conditional VAE and beta-VAE

**Conditional VAE:** condition both encoder and decoder on additional information such as a class label, attribute or caption. The model learns to generate examples with specified attributes and can be used for translation or controlled generation.

**beta-VAE:** weights the KL term by a factor beta to encourage disentangled latent factors:

- A larger beta puts more pressure on the code to match the prior and typically learns more independent factors.
- A smaller beta favours reconstruction fidelity.
- In a controlled 2D-shape experiment with shapes such as hearts, ovals and squares, beta-VAEs learn to separate position, scale and rotation into different latent directions.
- Disentanglement is desirable for interpretability and controlled generation, but the trade-off with reconstruction must be tuned.

---

## Summary and next lecture

**Key takeaways**

- Generative models learn the data distribution; PixelRNN/CNN gives explicit tractable likelihood, VAEs approximate the likelihood and GANs are implicit.
- A VAE encodes a distribution over latents and decodes from latent samples.
- The ELBO combines reconstruction with a KL penalty to the prior and is optimized by backpropagation.
- The reparameterization trick makes latent sampling differentiable and allows end-to-end training.
- Sampling from the prior, interpolating and conditioning on attributes are standard VAE applications; beta-VAEs trade reconstruction for disentanglement.

**Next:** Lecture 11 — Generative adversarial networks.

**Reading:** Kingma & Welling (2014), “Auto-Encoding Variational Bayes”; Higgins et al. (2017), “beta-VAE”; *Dive into Deep Learning* for background on probabilistic models and optimization.
