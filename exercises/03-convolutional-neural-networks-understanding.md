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

**Convolutional neural networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 3*

---

## Notation: convolution tensors

In the exercise, an image is represented as a tensor
$\mathbf{X} \in \mathbb{R}^{N \times C_{\mathrm{in}} \times H \times W}$,
and a filter as a tensor
$\mathbf{W} \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times F_H \times F_W}$.
Each output channel uses one $F_H \times F_W$ filter per input channel, and the results are summed over the input channels.

---

## Problem 1 — Tensor shapes and zero padding

**Given:** a single grayscale image and the $3\times3$ edge-detecting filters $\mathbf{G}_x$ and $\mathbf{G}_y$ from the course exercise.

**Task:**

1. For the image tensor $\mathbf{X} \in \mathbb{R}^{N \times C_{\mathrm{in}} \times H \times W}$, what do $N$, $C_{\mathrm{in}}$, $H$ and $W$ represent? For a filter tensor $\mathbf{W} \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times F_H \times F_W}$, what do $C_{\mathrm{out}}$, $C_{\mathrm{in}}$, $F_H$ and $F_W$ represent?
2. What are $C_{\mathrm{in}}$, $C_{\mathrm{out}}$, $F_H$ and $F_W$ for a single grayscale image and one $3\times3$ filter?
3. Assume stride 1. How must the image be zero-padded so that the filtered image has the same spatial resolution as the original image?

---

## Problem 2 — Pooling kernel and operation

**Given:** the $4\times4$ input tensor

$$\mathbf{X} = \begin{bmatrix}
1 & 3 & 2 & 0 \\
4 & 2 & 1 & 5 \\
0 & 1 & 3 & 2 \\
2 & 6 & 4 & 1
\end{bmatrix}$$

and a $2\times2$ max-pooling layer with stride $2$.

**Task:**

1. Describe max pooling as a pooling kernel plus an operation on top: give the kernel entries and the operation (for example, a $2\times2$ kernel with $1$ in each entry followed by a max).
2. Compute the $2\times2$ output by hand.
