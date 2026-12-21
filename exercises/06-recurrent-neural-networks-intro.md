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

**Introduction to Recurrent Neural Networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 6*

---

## Background — an unrolled recurrent network

A simple recurrent network reuses the same cell at every time step:

$$\mathbf{h}_t = f\!\left(\mathbf{W}_h\mathbf{h}_{t-1} + \mathbf{W}_x\mathbf{x}_t + \mathbf{b}\right), \qquad \hat{\mathbf{y}}_t = g(\mathbf{h}_t).$$

- The network is unrolled over the sequence $t=1,\dots,T$.
- The loss is summed over time steps.
- Backpropagation through time repeatedly applies the chain rule along the unrolled computation graph.
- The same parameters are shared across all time steps.

---

## Problem — Vanishing gradients in RNNs

1. Describe the vanishing gradient problem for recurrent neural networks.
2. Explain why repeated multiplication through time can make gradients vanish — and why it can also make them explode.
3. Explain how gated recurrent networks such as LSTMs and GRUs address the vanishing gradient problem.
4. Discuss what the gates do and why an additive path through time helps preserve information over long dependencies.

<div class="callout">

The provided exercise bank has no practical exercise for vanilla recurrent neural networks. Backpropagation-through-time derivations, teacher forcing and other RNN applications are not covered by the provided exercises.

</div>
