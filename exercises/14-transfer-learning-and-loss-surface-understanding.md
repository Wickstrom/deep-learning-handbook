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

**Transfer Learning and Loss Surface**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 14*

---

## Problem 1 — Self-supervised learning for transfer

**Given:** a deep network trained without labels on a large unlabeled dataset.

**Task:** Explain how self-supervised learning can be used in the context of transfer learning.

---

## Problem 2 — The NT-Xent loss

**Given:** the normalized temperature-scaled cross-entropy loss for a positive pair $(\mathbf{z}_i,\mathbf{z}_j)$:

$$l_{ij}=-\log\left(\frac{\exp\!\left(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_j)/\tau\right)}
{\sum_{k=1}^{2N}\mathbb{1}_{[k\neq i]}\exp\!\left(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_k)/\tau\right)}\right),$$

where $\mathbb{1}_{[k\neq i]}$ is the indicator function, $\tau$ is a temperature parameter, $\mathbf{z}_k$ is a negative sample, and $\mathrm{sim}(\cdot,\cdot)$ is cosine similarity.

---

## Problem 2 (cont.) — Decomposing NT-Xent

**Task:** For input vectors $\mathbf{u}$, $\mathbf{v}^+$ and $\mathbf{v}^-$, where $\mathbf{v}^+$ and $\mathbf{v}^-$ are positive and negative samples with respect to $\mathbf{u}$, show that the NT-Xent loss can be written as (assuming a negative loss function)

$$\text{NT-Xent}=\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^+)}{\tau}
-\log\left(\sum_{\mathbf{v}\in\{\mathbf{v}^+,\mathbf{v}^-\}}\exp\!\left(\mathrm{sim}(\mathbf{u},\mathbf{v})/\tau\right)\right).$$

---

## Problem 3 — Gradient of NT-Xent

**Task:** Using the decomposition from Problem 2, show that

$$\begin{aligned}
\frac{\partial\,\text{NT-Xent}}{\partial\mathbf{u}}
&=\left(1-\frac{\exp\!\left(\mathrm{sim}(\mathbf{u},\mathbf{v}^+)/\tau\right)}{Z(\mathbf{u})}\right)\frac{\mathbf{v}^+}{\tau}\\
&\quad-\sum_{\mathbf{v}^-}\frac{\exp\!\left(\mathrm{sim}(\mathbf{u},\mathbf{v}^-)/\tau\right)}{Z(\mathbf{u})}\frac{\mathbf{v}^-}{\tau},
\end{aligned}$$

where $Z(\mathbf{u})=\sum_{\mathbf{v}\in\{\mathbf{v}^+,\mathbf{v}^-\}}\exp\!\left(\mathrm{sim}(\mathbf{u},\mathbf{v})/\tau\right)$ and $\mathrm{sim}(\mathbf{u},\mathbf{v})=\mathbf{u}^{\top}\mathbf{v}$ for normalized vectors.

---

## Problem 4 — The NT-Logistic loss

**Given:** an alternative self-supervised loss between pairs of positive and negative samples:

$$\text{NT-Logistic}=\log\!\left(\sigma\!\left(\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^+)}{\tau}\right)\right)
+\log\!\left(\sigma\!\left(-\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^-)}{\tau}\right)\right),$$

where $\sigma(\cdot)$ is the sigmoid activation function.

**Task:** Show that its gradient with respect to $\mathbf{u}$ is

$$\frac{\partial\,\text{NT-Logistic}}{\partial\mathbf{u}}
=\sigma\!\left(-\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^+)}{\tau}\right)\frac{\mathbf{v}^+}{\tau}
-\sigma\!\left(\frac{\mathrm{sim}(\mathbf{u},\mathbf{v}^-)}{\tau}\right)\frac{\mathbf{v}^-}{\tau}.$$

---

## Problem 4 (cont.) — NT-Xent versus NT-Logistic

**Task:** Discuss the differences between using the NT-Xent loss and the NT-Logistic loss, with a particular focus on how negative samples are weighted.

---

## Problem 5 — Temperature parameter

**Task:** Discuss the role of the temperature parameter $\tau$ in both loss functions. What happens when $\tau$ becomes very small or very large?

---

## Problem 6 — Domain adaptation with ADDA

**Given:** labeled SVHN house-number images (source) and unlabeled MNIST handwritten digits (target). A classifier trained on SVHN performs better on SVHN than on MNIST even though both datasets contain the same digits. In ADDA, a discriminator trains a target feature extractor by aligning its features with source features; the source encoder and classifier remain fixed.

**Task:**

1. Explain why the source-trained model struggles on the target domain and how ADDA addresses this.
2. In a modified ADDA version, the discriminator is replaced by a mean squared error loss between target and source features. Discuss why this is not a good idea.

---

## Note — Scope of the exercise

<div class="callout">

The exercise bank does not include exercises on loss surfaces, VC dimension, shattering or generalisation bounds.

</div>
