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

# Special Topics

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 12 · 12 March*

---

## Lecture outline

- Denoising diffusion models
- Diffusion in practice and medical imaging
- Vision-language models and encoders
- Fusion strategies and large vision-language models
- Contrastive learning and CLIP
- Modality gap, object bias and information imbalance

---

## Diffusion models: the forward process

Diffusion models add a new family to generative modelling alongside VAEs and GANs.

- Start from a complex data distribution, such as images.
- Define a **forward diffusion process** that gradually adds noise over many steps.
- Each step follows a simple Gaussian transition, controlled by a noise schedule.
- After enough steps, the data distribution becomes a simple tractable distribution, approximately a standard Gaussian.
- The forward process has no learnable parameters and can be computed analytically at any chosen time step.

The goal is to learn how to reverse this gradual corruption.

---

## The reverse process and training

The reverse process goes from noise back to data:

- Train a neural network to approximate the reverse conditional distribution at each step: given a noisy sample, predict a slightly less noisy version.
- The reverse conditionals are also Gaussian for continuous diffusion with small steps, so the model only needs to predict their parameters.
- The training objective comes from a variational lower bound similar to the VAE bound.
- In practice, the noise schedule is fixed, covariance is often fixed, and the network predicts the added noise rather than the mean directly.
- Noise prediction has connections to denoising score matching and stochastic gradient Langevin dynamics.

Training procedure: sample a random diffusion step, generate the corresponding noisy input, predict the less noisy version or noise, and optimize the loss.

---

## Diffusion in practice

**Strengths**

- Very high-quality samples; diffusion models and their conditional variants have achieved state-of-the-art image synthesis.
- Good likelihoods relative to GANs.
- Flexible conditioning and a principled probabilistic derivation.

**Weaknesses**

- Sampling requires many sequential denoising steps and is slow.
- Training and inference are computationally expensive.
- Exact likelihood evaluation is intractable in the general case.

Applications include conditional image generation, text-to-image synthesis and **under-sampled MRI reconstruction**: acquire fewer measurements, then use a diffusion model to reconstruct a high-resolution scan and reduce scanning time.

---

## Vision-language models

Vision and language are broad, complementary modalities:

- Humans routinely reason jointly about images and text.
- Machines traditionally processed them separately.
- The key question: how can we create a **joint image-text representation space**?

A typical vision-language model has three parts:

1. **Encoders** turn raw images and text into representations.
2. **Fusion** combines information from both modalities.
3. A training objective shapes the joint representation.

Encoders are useful because raw data is high-dimensional, redundant and hard to compare directly; learned representations make similarity, classification and retrieval practical.

---

## Fusion strategies

Fusion merges multimodal information to capture redundancy, semantic overlap and synergy, aiming for a unified representation.

- **Simple projection fusion:** map image and text representations into a shared space with a linear layer.
- **Attention-based fusion:** cross-attention lets one modality attend to the other, for example text queries attend to image keys and values.
- **Early fusion:** combine raw or low-level features before deep processing.
- **Intermediate fusion:** fuse inside the network after some modality-specific processing.
- **Late fusion:** make modality-specific predictions and combine them at the decision level.

Trade-off: early fusion can capture fine cross-modal interactions but is harder to train; late fusion is modular but misses low-level interactions. Intermediate fusion is often a practical compromise.

---

## Large vision-language models

Modern large vision-language models often use a simple recipe:

- a pretrained **vision encoder** produces image features;
- a **linear projection** maps those features into the language model's token space;
- a large pretrained **language model** processes the combined visual and text tokens.

Visual instruction tuning extends this recipe to instructions and conversations about images. The fusion can be “astonishingly simple” — a linear layer — yet powerful when paired with strong pretrained components.

Training objectives for vision-language models include:

- supervised learning on paired image-text tasks;
- contrastive alignment of matching pairs;
- reconstruction of masked or missing modalities;
- masked modelling across modalities;
- cross-modal generation and instruction following.

---

## Contrastive learning and CLIP

**CLIP** learns a joint image-text space from scratch using massive web data:

- Training data consists of image-text pairs; captions provide weak supervision without manual class labels.
- Matching image-text pairs are positives; mismatched pairs in the batch are negatives.
- The model aligns image and text encoders so the correct pair is more similar than all mismatched pairs.
- The contrastive objective is symmetric: image-to-text and text-to-image classification.
- Existing labelled datasets were too small, so CLIP used a private collection of hundreds of millions of image-text pairs; open alternatives such as LAION-400M were built to support reproducible research.

**Zero-shot classification:** encode text prompts for candidate classes, encode the image, and predict the best match. Zero-shot CLIP outperformed a linear classifier on ResNet50 features on many datasets, showing the value of language-supervised representations.

---

## The modality gap and cone effect

In a joint image-text space, the two modalities do not truly occupy the same region:

- **Modality gap:** image embeddings and text embeddings form separate clusters even after contrastive training.
- The gap exists already at random initialization and persists after pretraining.
- **Cone effect:** neural network embeddings are narrow in high-dimensional space. In a 512-dimensional unit hypersphere, a modality can occupy less than a tiny fraction of the surface area.
- The cone effect grows rapidly with network depth and nonlinearity and is much less apparent in linear models.
- Cosine similarity between representations tends to increase in deeper layers.

Contrastive optimization does not close the gap. Experiments that manually shift embeddings show that the gap can be changed without a clear, consistent effect on zero-shot accuracy — the link between modality gap and performance is still debated.

---

## Object bias and information imbalance

Vision-language models are much better at recognising **objects** than **attributes**:

- Attribute benchmarks show strong object recognition but weak colour, material and other attribute recognition.
- Captions are sparse and focus on salient objects, creating an **information imbalance** between image and text.
- Information imbalance is proposed as a common cause of both the modality gap and object bias.
- Contrastive learning balances two forces: alignment of positive pairs and uniformity of embeddings on the sphere. When fine-grained alignment is hard, the model may satisfy the objective by improving uniformity, which encourages a modality gap.
- Controlled experiments with digits and varying caption precision test this mechanism directly.
- A recent hypothesis interprets the modality gap as a mechanism for models to represent uncertainty rather than simply as a flaw.

---

## Summary and next lecture

**Key takeaways**

- Diffusion models define a fixed noising process and learn to reverse it with a neural network, sharing an ELBO-style objective with VAEs.
- Diffusion gives high-quality samples and good likelihoods but is slow to sample.
- Vision-language models combine modality-specific encoders with simple or attention-based fusion and large-scale training.
- CLIP learns a joint space with contrastive image-text objectives and enables zero-shot classification.
- The modality gap, cone effect, object bias and information imbalance are active research topics: joint representations are useful, but not yet fully understood.

**Next:** Lecture 13 — Initialization, dropout, batch normalization and data augmentation.

**Reading:** Ho et al. (2020), “Denoising Diffusion Probabilistic Models”; Radford et al. (2021), “CLIP”; Schuhmann et al. (2021), “LAION-400M”; Liang et al. (2022), “Mind the Gap”.
