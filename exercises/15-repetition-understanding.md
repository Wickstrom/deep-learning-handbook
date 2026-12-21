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

**Repetition**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 15*

---

## Problem 1 — Self-supervised learning for transfer

**Given:** a deep network trained without labels on a large unlabeled dataset.

**Task:** Explain how self-supervised learning can be used in the context of transfer learning.

---

## Problem 2 — Dropout in Bayesian deep learning

**Given:** a neural network with Dropout layers.

**Task:** Explain the role of Dropout in Bayesian deep learning.

---

## Problem 3 — Backpropagation for visualization

**Given:** a trained neural network and one input.

**Task:** Explain how backpropagation can be utilized to visualize and understand the prediction of a neural network. Explain how the backpropagation algorithm is altered in the guided backpropagation procedure.
