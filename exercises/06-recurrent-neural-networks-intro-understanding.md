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

**Recurrent Neural Networks, LSTM and GRU**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 6*

---

## Problem 1 — Backpropagation through time in a one-neuron RNN

**Given:** a one-neuron recurrent network and one sample with inputs $x_1, \dots, x_5$ and target $y$. For each time step $t = 1, \dots, 5$:

$$a_t = w_h h_{t-1} + w_x x_t + b, \qquad h_t = \tanh(a_t),$$

with initial hidden state $h_0 = 0$. The prediction and loss are

$$\hat{y} = w_y h_5, \qquad \mathcal{L} = \frac{1}{2}\left(\hat{y} - y\right)^2.$$

**Task:**

1. Using $\frac{d}{da}\tanh(a) = 1 - \tanh^2(a)$, show that the derivative of the hidden state with respect to the previous hidden state is

   $$\frac{\partial h_t}{\partial h_{t-1}} = w_h\left(1 - h_t^2\right).$$

2. Show that $\frac{\partial \mathcal{L}}{\partial h_5} = w_y\left(\hat{y} - y\right)$.

---

## Problem 1 (cont.) — Gradients at time step 2

**Given:** the one-neuron RNN above with a sequence of length 5.

**Task:**

1. Compute the gradient of the loss with respect to the hidden state at time step 2:

   $$\frac{\partial \mathcal{L}}{\partial h_2}.$$

2. The shared parameters receive a gradient contribution from every time step. Compute the contribution from time step 2 to

   $$\frac{\partial \mathcal{L}}{\partial w_h}, \qquad \frac{\partial \mathcal{L}}{\partial w_x}, \qquad \frac{\partial \mathcal{L}}{\partial b}.$$

3. Explain what problem may occur when the length of the sequence increases.

---

## Problem 2 — Vanishing gradients and gating

**Given:** a recurrent neural network unrolled over a long sequence.

**Task:**

1. Describe the vanishing gradient problem for recurrent neural networks.
2. Explain why repeated multiplication through time can make gradients vanish — and why it can also make them explode.
3. Explain how gated recurrent networks such as LSTMs and GRUs address the vanishing gradient problem.
4. Discuss what the gates do and why an additive path through time helps preserve information over long dependencies.
