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

**Architectures, Segmentation and Detection**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 4*

---

## Problem 1 — Bilinear upsampling with transposed convolution

**Given:** a single-channel image

$$\mathbf{X} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$$

and a 2D transposed convolution with kernel size $4$, stride $2$, padding $1$ and no bias. The $4\times4$ kernel is initialized from bilinear upsampling:

$$\mathbf{K} = \mathbf{k}\mathbf{k}^{\top}, \qquad \mathbf{k} = \begin{bmatrix} 1/4 \\ 3/4 \\ 3/4 \\ 1/4 \end{bmatrix}.$$

**Task:**

1. Compute the $4\times4$ upsampled output tensor $\mathbf{Y}$ by hand.
2. Check your result in PyTorch on the next slide.

---

## Problem 1 — Check with PyTorch

After your hand calculation, run:

```python
import torch
from torch import nn

k = torch.tensor([0.25, 0.75, 0.75, 0.25])
K = torch.outer(k, k)

conv = nn.ConvTranspose2d(1, 1, kernel_size=4, stride=2,
                          padding=1, bias=False)
with torch.no_grad():
    conv.weight.copy_(K.reshape(1, 1, 4, 4))

X = torch.tensor([[[[1., 2.], [3., 4.]]]])
print(conv(X))
```

**Task:** Compare the printed $4\times4$ output with your result from Problem 1. The same bilinear kernel initializes the upsampling layer in a fully convolutional segmentation network.

---

## Problem 2 — Object detection labels

**Given:** an image of size $100\times100$ pixels that contains two objects, with the label set

| Object | Class label | Bounding box $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$ |
|---|---|---|
| 1 | $1$ (cat) | $(10, 15, 40, 60)$ |
| 2 | $2$ (dog) | $(55, 20, 95, 80)$ |

**Task:**

1. Describe what the labels indicate: the class label and the four bounding-box coordinates.
2. Explain what the two coordinate pairs $(x_{\min}, y_{\min})$ and $(x_{\max}, y_{\max})$ mark, and compute the width and height of each box.
