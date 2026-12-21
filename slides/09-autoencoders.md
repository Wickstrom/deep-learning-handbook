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

# Autoencoders

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 9 · 3 March*

---

## Lecture outline

- Unsupervised representation learning
- Autoencoder basics and reconstruction
- Linear autoencoders and PCA
- Deep autoencoders
- Regularized autoencoders
- Variants, pretraining and applications

---

## Unsupervised representation learning

Supervised learning needs labels, but labels are expensive and slow to obtain. Raw data — images, text, audio, sensor readings — is abundant.

More data generally improves representations and downstream performance, which motivates learning directly from unlabelled data.

Common unsupervised tasks:

- **Clustering:** group similar examples without labels.
- **Representation learning:** learn features useful for later supervised tasks.
- **Dimensionality reduction:** compress high-dimensional data while preserving information.

A useful representation should preserve the information needed to reconstruct or distinguish the data, not merely memorise noise.

---

## Autoencoder basics

An autoencoder learns a representation by learning to reconstruct its input:

- The **encoder** maps an input to a latent code.
- The **decoder** maps the code back to the input space.
- The **reconstruction loss** measures how close the reconstruction is to the original input, commonly squared error.
- The code is usually a **bottleneck** with fewer dimensions than the input, forcing the model to discard irrelevant variation and keep important structure.
- No labels are needed: the input is also the target.

The risk is that a high-capacity autoencoder learns the identity mapping and copies the input without learning useful structure. Bottleneck size, regularization, noise and architecture control this.

---

## Linear autoencoders and PCA

A one-layer linear autoencoder with squared error is closely related to principal component analysis:

- With a bottleneck smaller than the input, the optimal linear subspace spans the leading principal components of the data.
- The code gives a compressed representation; decoding is a projection onto that subspace.
- **Tied weights** — using the transpose of the encoder weights in the decoder — reduce parameters and strengthen the connection to PCA.
- A linear autoencoder and PCA preserve the same kind of second-order structure, although the learned basis can be rotated within the principal subspace.

Nonlinear and deep autoencoders extend this idea beyond linear projections.

---

## Deep autoencoders

Stacking encoder and decoder layers creates a deep autoencoder that can learn nonlinear, hierarchical codes:

- Early layers capture local details; deeper layers capture more abstract factors.
- A deep nonlinear autoencoder can separate data that PCA or a linear autoencoder cannot.
- Classical work by Hinton and Salakhutdinov (2006) showed that deep autoencoders can compress and reconstruct images better than PCA at low code dimensions.
- Deep autoencoders are used for dimensionality reduction, visualisation, compression and learning features for supervised tasks.

Because training very deep autoencoders was once difficult, layerwise pretraining was introduced: train small autoencoders layer by layer, then stack and fine-tune.

---

## Regularized autoencoders

To push the code toward useful representations, several regularizers add constraints beyond reconstruction:

- **Sparse autoencoders:** add an L1 penalty on the code so only a few units are active for each input.
- **Denoising autoencoders:** corrupt the input with noise or masking and train the decoder to reconstruct the clean input. The code must capture stable structure and denoise.
- **Contractive autoencoders:** penalize sensitivity of the code to small input perturbations, making representations locally invariant.
- **Masked autoencoders:** hide parts of the input and reconstruct the missing content. Masked autoencoders have become important for large-scale pretraining, especially with Vision Transformers.

These methods prevent trivial copying and shape the code space toward invariance and abstraction.

---

## Variants and applications

- **Convolutional autoencoders:** use convolutional encoder/decoder blocks for images and spatial data.
- **Recurrent autoencoders:** encode a sequence to a fixed-size vector and decode it back; used for text and time series.
- **Context encoders and inpainting:** reconstruct missing image regions from surrounding context.
- **Encoder–decoder segmentation networks:** use a similar downsampling–upsampling structure, with supervision at every pixel.
- **Pretraining and fine-tuning:** pretrain layers with an autoencoder, then add a supervised head and fine-tune.
- **Latent space interpolation:** move between encoded examples to generate smooth intermediate reconstructions and inspect what the model has learned.

---

## Pretraining and practical lessons

Layerwise pretraining works roughly like this:

1. Train a small autoencoder on the input data.
2. Use its encoder as the first layer of a larger network.
3. Train another autoencoder on that representation to learn the next layer.
4. Stack the learned encoders and fine-tune the whole network with a supervised loss.

Is pretraining necessary?

- With large labelled datasets, end-to-end supervised training usually works well without greedy layerwise pretraining.
- With small labelled datasets, unsupervised pretraining can still improve representations and generalization.
- Modern self-supervised methods — masked autoencoders, contrastive learning and generative pretraining — are descendants of this idea.

---

## Summary and next lecture

**Key takeaways**

- Autoencoders learn representations by encoding an input to a bottleneck code and reconstructing it.
- Linear autoencoders under squared error relate closely to PCA; deep nonlinear autoencoders can learn richer codes.
- Regularization — sparsity, denoising, contractive penalties and masking — prevents trivial copying and encourages useful invariances.
- Autoencoders support dimensionality reduction, compression, visualisation, inpainting, pretraining and feature learning.
- The probabilistic extension of autoencoders leads directly to variational autoencoders.

**Next:** Lecture 10 — Variational autoencoders.

**Reading:** *Dive into Deep Learning* — [Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html) for masked modelling background; papers by Hinton & Salakhutdinov (2006), Vincent et al. (2010) and He et al. (2022).
