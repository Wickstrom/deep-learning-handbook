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

**Neural networks and backpropagation**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 2*

---

## Problem 1 — Softmax gives a probability distribution

**Given:** the logits $\mathbf{Z}^{(L)} \in \mathbb{R}^C$ from the output layer and the softmax

$$\hat{y}_i = \frac{\exp\!\left(z_i^{(L)}\right)}{\sum_{j=1}^{C} \exp\!\left(z_j^{(L)}\right)}, \qquad i = 1, \dots, C$$

The notation is: scalars are lowercase non-bold ($z_i^{(L)}$, $\hat{y}_i$), vectors and matrices are uppercase bold ($\mathbf{Z}^{(L)}$, $\mathbf{Y}$, $\hat{\mathbf{Y}}$), and random variables are uppercase non-bold ($X$, $Y$).

**Task:**

1. Show that $\hat{y}_i > 0$ for all $i$ and that $\sum_{i=1}^{C} \hat{y}_i = 1$.
2. State in one sentence what $\hat{y}_i$ represents for class $i$.

---

## Problem 2 — Derivative of softmax

**Given:** the softmax function from Problem 1.

**Task:** Derive the derivative of a softmax output with respect to the logits. Show that

$$\frac{\partial \hat{y}_i}{\partial z_j^{(L)}} =
\begin{cases}
\hat{y}_i\left(1 - \hat{y}_i\right), & i = j, \\[6pt]
-\hat{y}_i \hat{y}_j, & i \neq j.
\end{cases}$$

---

## Problem 3 — Cross-entropy loss

**Given:** a one-hot encoded label $\mathbf{Y}$ (an object in class $k$ has $\mathbf{Y} = [0,\dots,1,\dots,0]$ with the $1$ in position $k$) and softmax probabilities $\hat{\mathbf{Y}}$, with the cross-entropy loss

$$\mathcal{L}_{\mathrm{ce}} = -\sum_{i=1}^{C} y_i \log \hat{y}_i.$$

**Task:**

1. Show that for a sample whose true class is $k$, the loss reduces to $\mathcal{L}_{\mathrm{ce}} = -\log \hat{y}_k$.
2. Explain why cross-entropy is a good match for the softmax output: what happens to the loss as $\hat{y}_k \to 1$ and as $\hat{y}_k \to 0$?

---

## Problem 4 — Gradient of softmax + cross-entropy

**Given:** Problems 1–3.

**Task:** Show that the derivative of the cross-entropy loss with respect to the logits is

$$\frac{\partial \mathcal{L}_{\mathrm{ce}}}{\partial z_j^{(L)}} = \hat{y}_j - y_j.$$

Hint: apply the chain rule through $\hat{y}_i$ and use the result of Problem 2.
