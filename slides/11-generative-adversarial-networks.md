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

# Generative Adversarial Networks

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 11 · 10 March*

---

## Lecture outline

- Why adversarial generative models?
- Generator, discriminator and the minimax game
- The alternating training loop
- Instability, oscillation and mode collapse
- Improved training and generation
- Applications, super-resolution and evaluation

---

## Why adversarial models?

Explicit-likelihood models such as PixelRNN/CNN and VAEs have to define or approximate a probability density. GANs take a different route:

- Learn to **sample** from a complex, high-dimensional distribution without writing down its density.
- Start from a simple noise distribution that is easy to sample from.
- Learn a deterministic generator that maps noise vectors to data-like samples.
- The learned distribution is implicit: we can sample from it, but we cannot directly evaluate a likelihood.

This avoids the difficulty of marginalising latent variables, but replaces it with a harder optimization game.

---

## Generator and discriminator

A GAN consists of two differentiable networks:

- **Generator:** takes a noise vector and produces a sample, such as an image.
- **Discriminator:** takes a sample, real or generated, and predicts whether it is real or fake.

Their goals oppose each other:

- The discriminator wants to assign high probability to real data and low probability to generated data.
- The generator wants its samples to be classified as real.
- The original GAN objective is a minimax game: the discriminator maximises its classification performance while the generator minimises the discriminator's success.

At equilibrium, the generated distribution matches the data distribution and the discriminator cannot do better than chance.

---

## The alternating training loop

Each training iteration updates the two networks in turn:

1. **Discriminator step:** sample a batch of real data and a batch of generated samples. Update the discriminator to separate them, using gradient ascent on its objective.
2. **Generator step:** sample new noise, generate fake samples, and update the generator so the discriminator is more likely to call them real. Gradients flow through the discriminator to the generator, whose parameters are updated by gradient descent.
3. Alternate the two steps and repeat.

The discriminator is only a training signal: after training, the generator can be used on its own to produce samples from noise.

---

## Why GAN training is difficult

Alternating optimization of two competing networks is much less stable than minimizing a single fixed loss:

- **Oscillation:** the generator and discriminator can keep chasing each other instead of converging.
- **Mode collapse:** the generator produces only a few modes or very similar samples, ignoring much of the data distribution.
- **Imbalance:** if the discriminator becomes too strong, its gradients carry little information for the generator; if the generator becomes too strong, the discriminator cannot learn.
- **Sensitivity:** results depend heavily on architecture, learning rates, batch size, noise and regularization.
- There is no explicit likelihood during training, so monitoring progress requires sample inspection and proxy metrics.

---

## Improved training and generation

Several ideas made GANs more stable and higher quality:

- **Wasserstein GAN (WGAN):** replaces the binary classification objective with the earth mover distance, which gives a smoother signal even when the real and generated distributions do not overlap. A critic estimates the distance under a Lipschitz constraint, often implemented with weight clipping or gradient penalties.
- **DCGAN:** established convolutional architecture guidelines for stable image GANs, including strided convolutions, batch normalization and avoiding fully connected hidden layers in the generator/discriminator.
- **Progressive growing:** train the generator and discriminator first at low resolution, then gradually add layers for higher resolutions. This stabilizes training and improves sample quality.
- **Latent interpolation:** interpolate noise vectors and decode them to check that the generator has learned a smooth, meaningful latent space.
- **Conditional GANs:** condition both networks on labels or attributes to control what is generated.

---

## Generation and applications

GANs produce sharp, realistic samples and have been applied widely:

- **Unconditional image generation:** generate faces, objects and scenes from noise.
- **Latent-space arithmetic and interpolation:** smooth transitions and semantic edits in the latent space.
- **Super-resolution with SRGAN:** a generator upsamples a low-resolution image, while a discriminator encourages photo-realistic detail. Adversarial training avoids the overly smooth results of pixel-wise reconstruction losses.
- **Conditional and attribute-based generation:** control class, style or other attributes.
- **Data augmentation and representation learning:** generated samples and learned features can support downstream tasks.

Evaluation remains partly subjective: precision, diversity and realism must be inspected together, and no single metric captures everything.

---

## GANs compared with VAEs

| Aspect | VAE | GAN |
|---|---|---|
| Density | Approximate likelihood | Implicit, no explicit density |
| Training | Single differentiable objective | Two-player adversarial game |
| Samples | Often smooth or blurry | Often sharp and realistic |
| Stability | Relatively stable | Can oscillate or collapse |
| Latent space | Regularised by prior | Learned implicitly |

Neither model dominates every setting. VAEs provide an explicit probabilistic framework and an encoder; GANs prioritise sample realism through adversarial learning. Later diffusion models offer another trade-off between sample quality, likelihood and sampling speed.

---

## Summary and next lecture

**Key takeaways**

- A GAN learns a generator that maps noise to samples and a discriminator that distinguishes real from fake data.
- Training alternates discriminator maximization and generator minimization in a minimax game.
- GANs avoid explicit likelihoods but suffer from oscillation, mode collapse and sensitive training.
- WGAN, DCGAN, progressive growing and conditional generation improved stability and control.
- GANs are strong for sharp image generation and super-resolution; evaluation and comparison with other generative models require care.

**Next:** Lecture 12 — Special topics: diffusion models and vision-language models.

**Reading:** Goodfellow et al. (2014), “Generative Adversarial Nets”; Arjovsky et al. (2017), “Wasserstein GAN”; Radford et al. (2015), “DCGAN”; Ledig et al. (2017), “SRGAN”.
