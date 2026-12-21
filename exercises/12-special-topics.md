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

**Special Topics**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 12*

---

## Understanding 1 — NT-Xent decomposition

For a positive pair $(\mathbf{z}_i,\mathbf{z}_j)$, the NT-Xent loss is

$$l_{ij} = -\log\left(\frac{\exp(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_j)/\tau)}{\sum_{k=1}^{2N}\mathbb{1}_{[k\neq i]}\exp(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_k)/\tau)}\right),$$

where $\mathrm{sim}(\cdot,\cdot)$ is cosine similarity and $\tau$ is a temperature parameter.

For input vectors $\mathbf{u}$, a positive sample $\mathbf{v}^+$ and a negative sample $\mathbf{v}^-$, show that the negative NT-Xent objective can be written as

$$\mathrm{NT\text{-}Xent} = \frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^+)}{\tau} - \log\left(\sum_{\mathbf{v}\in\{\mathbf{v}^+,\mathbf{v}^-\}}\exp\frac{\mathrm{sim}(\mathbf{u},\mathbf{v})}{\tau}\right).$$

---

## Understanding 2 — Gradient of NT-Xent

Assume all vectors are normalized so that $\mathrm{sim}(\mathbf{u},\mathbf{v})=\mathbf{u}^{\top}\mathbf{v}$. Show that

$$\frac{\partial\,\mathrm{NT\text{-}Xent}}{\partial\mathbf{u}} = \left(1-\frac{\exp(\mathrm{sim}(\mathbf{u},\mathbf{v}^+)/\tau)}{Z(\mathbf{u})}\right)\frac{\mathbf{v}^+}{\tau} - \sum_{\mathbf{v}^-}\frac{\exp(\mathrm{sim}(\mathbf{u},\mathbf{v}^-)/\tau)}{Z(\mathbf{u})}\frac{\mathbf{v}^-}{\tau},$$

where

$$Z(\mathbf{u})=\sum_{\mathbf{v}\in\{\mathbf{v}^+,\mathbf{v}^-\}}\exp\left(\frac{\mathrm{sim}(\mathbf{u},\mathbf{v})}{\tau}\right).$$

*(This uses the negative-loss sign convention of the exercise bank; the training loss has the opposite sign.)*

---

## Understanding 3 — NT-Logistic loss and temperature

An alternative pairwise self-supervised objective is

$$\mathrm{NT\text{-}Logistic} = \log\sigma\!\left(\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^+)}{\tau}\right) + \log\sigma\!\left(-\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^-)}{\tau}\right),$$

with the same negative-loss sign convention.

1. Show that

   $$\frac{\partial\,\mathrm{NT\text{-}Logistic}}{\partial\mathbf{u}} = \sigma\!\left(-\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^+)}{\tau}\right)\frac{\mathbf{v}^+}{\tau} - \sigma\!\left(\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^-)}{\tau}\right)\frac{\mathbf{v}^-}{\tau}.$$

2. Compare NT-Xent with NT-Logistic, focusing on how negative samples are weighted.
3. Discuss the role of the temperature $\tau$ in both losses. What happens when $\tau$ becomes very small or very large?

---

## Understanding 4 — Multimodal fusion

1. Explain how multimodal learning combines information from multiple sources or modalities.
2. Describe at least two ways in which information from different modalities can be fused in a deep model, and explain how each strategy works.
3. Discuss the trade-offs between early, intermediate and late fusion.

---

## Practical 1 — Unimodal image and audio baselines

You have a paired image-and-audio digit dataset with labels:

- 17 560 image/audio training pairs.
- 5 859 image/audio test pairs.
- The image and audio samples are paired but stored in separate data files; take care not to shuffle them inconsistently.

**Tasks:**

1. Design and train a **image-only** digit classifier. Plot training loss and test accuracy, and plot 5 training and 5 test images. Discuss the performance.
2. Design and train an **audio-only** digit classifier. Plot training loss and test accuracy, and plot 5 training and 5 test audio samples. Discuss the performance.
3. Compare and discuss the two unimodal results.

---

## Practical 2 — Multimodal classifier and representations

1. Design and train a multimodal classifier that processes both the image and audio data.
   - Plot training loss and test accuracy.
   - Compare with the unimodal baselines from Practical 1.
2. Repeat the multimodal experiment with a **different fusion strategy** and compare the results.
3. Visualize the representations **before and after the fusion layer** using PCA or t-SNE. Discuss what the visualization shows about the learned multimodal representation.

<div class="callout">

The provided exercise bank does not cover diffusion models, CLIP zero-shot classification or the modality gap.

</div>
