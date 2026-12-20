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

**Backpropagation and vanishing gradients**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 1*

---

## Notation: the multilayer perceptron

Consider a multilayer perceptron with $L$ layers. Layer $0$ is the input and layer $L$ is the output. Let $k_l$ be the number of units in layer $l$, and consider sample $i$:

$$z_j^{(l)}(i) = \sum_{k=1}^{k_{l-1}} w_{jk}^{(l)} a_k^{(l-1)}(i) + b_j^{(l)}$$

$$a_j^{(l)}(i) = f\!\left(z_j^{(l)}(i)\right)$$

where $a_k^{(0)}(i)=x_k(i)$ is the input and $a_k^{(L)}(i)=\hat{y}_k(i)$ is the network output. The notation is: scalars are lowercase non-bold ($w_{jk}^{(l)}$, $a_k^{(l)}$, $z_j^{(l)}$), vectors and matrices are uppercase bold (for example the weight matrix $\mathbf{W}^{(l)}$ with entries $w_{jk}^{(l)}$), and random variables are uppercase non-bold ($X$, $Y$). The loss is $\mathcal{L}$. This notation is used in all problems below.

---

## Problem 1 — Backpropagation at the output layer

**Given:** one sample and the loss

$$\mathcal{L} = \frac{1}{2}\sum_{j=1}^{k_L}\left(\hat{y}_j - y_j\right)^2.$$

**Task:** Show that the gradient with respect to an output-layer weight is

$$\frac{\partial \mathcal{L}}{\partial w_{jk}^{(L)}} = \delta_j^{(L)} a_k^{(L-1)}, \qquad \delta_j^{(L)} = \left(\hat{y}_j - y_j\right) f'\!\left(z_j^{(L)}\right),$$

and that the gradient with respect to an output-layer bias is

$$\frac{\partial \mathcal{L}}{\partial b_j^{(L)}} = \delta_j^{(L)}.$$

---

## Problem 2 — Backpropagation at a hidden layer

**Given:** the result from Problem 1.

**Task:** Show that the gradient with respect to a weight in hidden layer $L-1$ is

$$\frac{\partial \mathcal{L}}{\partial w_{km}^{(L-1)}} = \delta_k^{(L-1)} a_m^{(L-2)},$$

where

$$\delta_k^{(L-1)} = f'\!\left(z_k^{(L-1)}\right)\sum_{j=1}^{k_L} w_{jk}^{(L)} \delta_j^{(L)},$$

and that the gradient with respect to the bias is $\partial \mathcal{L} / \partial b_k^{(L-1)} = \delta_k^{(L-1)}$. Explain in one sentence why this is called *back*propagation.

---

## Problem 3 — Gradients in a network with one neuron per layer

**Given:** a network with **three hidden layers**, one neuron in each layer, and one sample. For each layer $l=1,\dots,4$:

$$z^{(l)} = w^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = f\!\left(z^{(l)}\right),$$

with $a^{(0)}=x$ and $a^{(4)}=\hat{y}$. The loss is the mean squared error

$$\mathcal{L}_{\mathrm{MSE}}(y,\hat{y}) = \frac{1}{2}\left(\hat{y}-y\right)^2.$$

**Task:** Using Problems 1–2, derive explicit expressions for the gradients with respect to the weight and bias of the **second hidden layer**:

$$\frac{\partial \mathcal{L}}{\partial w^{(2)}}, \qquad \frac{\partial \mathcal{L}}{\partial b^{(2)}}.$$

Write each gradient as a product of terms, one per layer between the output and layer 2.

---

## Problem 4 — Derivative of the sigmoid

**Given:** the logistic sigmoid

$$f_s(x) = \frac{1}{1+e^{-x}}.$$

**Task:**

1. Show that its derivative can be written as

   $$\frac{d f_s(x)}{d x} = f_s(x)\left(1 - f_s(x)\right).$$

   Hint: use the identity $\frac{e^{-x}}{1+e^{-x}} = \frac{e^{-x}+1-1}{1+e^{-x}}$.
2. Plot $f_s(x)$ and its derivative on the same axes. At which input is the derivative largest, and what is its maximum value?

---

## Problem 5 — Derivative of tanh

**Given:** the hyperbolic tangent

$$f_t(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}.$$

**Task:**

1. Show that its derivative can be written as

   $$\frac{d f_t(x)}{d x} = 1 - f_t(x)^2.$$

   Hint: use the identity $(a+b)^2 - (a-b)^2 = 4ab$.
2. Plot $f_t(x)$ and its derivative on the same axes and compare with Problem 4.

---

## Problem 6 — Vanishing and exploding gradients

**Given:** the gradient expression from Problem 3 and the derivatives from Problems 4–5.

**Task:**

1. Explain how the **vanishing gradient** problem can occur in a deep network.
2. For which of the two activation functions, sigmoid or tanh, is the vanishing gradient problem most likely? Why?
3. Discuss how trying to counteract vanishing gradients can lead to the opposite problem, **exploding gradients**.
