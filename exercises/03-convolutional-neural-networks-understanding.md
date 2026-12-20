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

## Notation: cross-correlation and output size

A filter matrix $\mathbf{W} \in \mathbb{R}^{F_H \times F_W}$ slides over an input image $\mathbf{X} \in \mathbb{R}^{H \times W}$. With zero padding $p$ and stride $s$, the output feature map $\mathbf{Y} \in \mathbb{R}^{H_{\mathrm{out}} \times W_{\mathrm{out}}}$ has entries

$$y_{i,j} = \sum_{k=0}^{F_H-1} \sum_{m=0}^{F_W-1} w_{k,m}\, x^{\mathrm{pad}}_{i s + k,\; j s + m}, \qquad i = 0,\dots,H_{\mathrm{out}}-1,\quad j = 0,\dots,W_{\mathrm{out}}-1$$

where $\mathbf{X}^{\mathrm{pad}}$ is $\mathbf{X}$ surrounded by $p$ zeros. The notation is: scalars are lowercase non-bold ($x_{i,j}$, $w_{k,m}$, $y_{i,j}$, $H$, $p$), vectors and matrices are uppercase bold ($\mathbf{X}$, $\mathbf{W}$, $\mathbf{Y}$), and random variables are uppercase non-bold ($X$, $Y$). Deep-learning libraries call this *convolution*; mathematically it is cross-correlation. For multi-channel input, each filter has one $F_H \times F_W$ slice per input channel and the results are summed over channels.

---

## Problem 1 — Output size and padding

**Given:** input height $H$, filter height $F_H$, padding $p$ and stride $s$.

**Task:**

1. Show that the output height is

   $$H_{\mathrm{out}} = \left\lfloor \frac{H - F_H + 2p}{s} \right\rfloor + 1,$$

   and give the analogous formula for $W_{\mathrm{out}}$.
2. Compute $H_{\mathrm{out}}$ for: (a) $H=28$, $F_H=5$, $p=2$, $s=1$; (b) $H=7$, $F_H=3$, $p=0$, $s=2$; (c) $H=32$, $F_H=3$, $p=0$, $s=1$.
3. Which padding $p$ keeps the spatial size unchanged with stride $s=1$ for a $5\times5$ filter? For a $3\times3$ filter?

---

## Problem 2 — Parameter count and weight sharing

**Given:** a convolutional layer maps $C_{\mathrm{in}}$ input channels to $C_{\mathrm{out}}$ output channels with $C_{\mathrm{out}}$ filters of size $C_{\mathrm{in}} \times F_H \times F_W$, plus one bias per filter. A fully connected layer maps an input of size $C_{\mathrm{in}} H W$ to an output of size $C_{\mathrm{out}} H_{\mathrm{out}} W_{\mathrm{out}}$.

**Task:**

1. Write the number of parameters for the convolutional layer and for the fully connected layer.
2. Compare them for an input of size $32\times32\times3$, $C_{\mathrm{out}}=16$, $3\times3$ filters and output size $32\times32\times16$.
3. Explain in two sentences why weight sharing both reduces the parameter count and gives translation equivariance.

---

## Problem 3 — Gradients of a convolution

**Given:** a single-channel convolution with padding $0$ and stride $1$:

$$y_{i,j} = \sum_{k=0}^{F_H-1} \sum_{m=0}^{F_W-1} w_{k,m}\, x_{i+k,\; j+m}$$

and a loss $\mathcal{L}$ that depends on the output $\mathbf{Y}$.

**Task:** Show that

$$\frac{\partial \mathcal{L}}{\partial w_{k,m}} = \sum_{i,j} \frac{\partial \mathcal{L}}{\partial y_{i,j}}\, x_{i+k,\; j+m}, \qquad
\frac{\partial \mathcal{L}}{\partial x_{a,b}} = \sum_{k,m} \frac{\partial \mathcal{L}}{\partial y_{a-k,\; b-m}}\, w_{k,m},$$

where $\partial \mathcal{L} / \partial y_{i,j}$ is taken as zero outside the output grid. Explain why the second formula is a convolution with the **flipped** filter.

---

## Problem 4 — Max pooling

**Given:** $2\times2$ max pooling with stride $2$, applied independently to each channel:

$$y_{i,j} = \max_{a,b \in \{0,1\}} x_{2i+a,\; 2j+b}.$$

**Task:**

1. Compute the forward output for

   $$\mathbf{X} = \begin{bmatrix} 1 & 3 & 2 & 0 \\ 4 & 2 & 1 & 5 \\ 0 & 1 & 3 & 2 \\ 2 & 6 & 4 & 1 \end{bmatrix}.$$

2. During backpropagation, where does $\partial \mathcal{L} / \partial y_{i,j}$ go in $\partial \mathcal{L} / \partial x$? Write the rule.
3. Max pooling has no parameters. Why does it still help a convolutional network?

---

## Problem 5 — Receptive field

**Given:** a stack of $L$ convolutional layers, each with $3\times3$ filters, stride $1$ and padding $1$ (the spatial size is unchanged).

**Task:**

1. Compute the receptive field (the number of input pixels that one output pixel depends on) after $1$, $2$ and $3$ layers. Show that it grows by $2$ per layer: $r_L = 1 + 2L$.
2. Compare two stacked $3\times3$ layers with one $5\times5$ layer: they have the same receptive field. Compare their parameter counts for a single channel.
