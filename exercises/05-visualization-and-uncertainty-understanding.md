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

**Visualization and Uncertainty**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 5*

---

## Problem 1 — Backpropagation for visualization

**Given:** a trained neural network and one input.

**Task:** Explain how backpropagation can be used to visualize and understand the prediction of a neural network. Explain how the backpropagation algorithm is altered in the guided backpropagation procedure.

---

## Problem 2 — Saliency of a linear model

**Given:** the two-dimensional dataset with two classes below. A linear model is

$$\hat{y} = w_1 x_1 + w_2 x_2 + b, \qquad \mathbf{w} = (0.5, 2), \quad b = -6.5,$$

and the input is $\mathbf{x} = (2, 3)$. The dashed line is the decision boundary $\hat{y} = 0$.

<img src="assets/05/saliency_data_positive.svg" alt="Scatter plot of two classes in the x1-x2 plane; the classes are separated along x2 and overlap along x1, with the linear decision boundary and the input point x = (2, 3)" style="display:block;width:58%;height:auto;margin:0.3em auto;">

---

## Problem 2 — Gradient by hand

Using the linear model from the previous slide:

**Task:**

1. Compute the partial derivatives $\partial \hat{y} / \partial x_1$ and $\partial \hat{y} / \partial x_2$ by hand, and write down $\nabla_{\mathbf{x}} \hat{y}$ at the given input.
2. For the dataset shown above, which feature do you believe carries the most information for separating class 1 and class 2? How does this align with your gradients from the previous problem?

---

## Problem 3 — Saliency of a linear model with a negative weight

**Given:** the same two-dimensional dataset. A linear model is

$$\hat{y} = w_1 x_1 + w_2 x_2 + b, \qquad \mathbf{w} = (0.5, -2), \quad b = 3.5,$$

and the input is $\mathbf{x} = (2, 3)$. The dashed line is the decision boundary $\hat{y} = 0$.

<img src="assets/05/saliency_data_negative.svg" alt="Scatter plot of two classes in the x1-x2 plane; the classes are separated along x2 and overlap along x1, with the linear decision boundary and the input point x = (2, 3)" style="display:block;width:58%;height:auto;margin:0.3em auto;">

---

## Problem 3 — Gradient by hand

Using the linear model from the previous slide:

**Task:**

1. Compute the partial derivatives $\partial \hat{y} / \partial x_1$ and $\partial \hat{y} / \partial x_2$ by hand, and write down $\nabla_{\mathbf{x}} \hat{y}$ at the given input.
2. For the dataset shown above, which feature do you believe carries the most information for separating class 1 and class 2? How does this align with your gradients from the previous problem?

---

## Problem 4 — Dropout in Bayesian deep learning

**Given:** a neural network with Dropout layers.

**Task:** Explain the role of Dropout in Bayesian deep learning.

---

## Problem 5 — Dropout scaling

**Given:** a single neuron with inputs $\mathbf{x} = (2, 3, 3, 2)$, weights $\mathbf{w} = (1, 1, 1, 1)$ and no bias, so its output is

$$z = \sum_{i=1}^{4} w_i x_i.$$

Dropout has keep probability $p = 0.5$. In one training step, dropout zeroes out entries $x_2$ and $x_4$.

**Task:**

1. **Training, dropout on:** set $x_2 = x_4 = 0$ and compute $z$.
2. **Evaluation, no dropout, no scaling:** compute $z$ with all inputs active.
3. **Evaluation, no dropout, with scaling:** compute $z$ with all inputs active, multiplied by $p$.
