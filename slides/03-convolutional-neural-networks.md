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
  section pre {
    font-size: 0.74em;
    line-height: 1.3;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 14px;
  }
  section pre code {
    font-size: 1em;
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
  figure { margin: 0; text-align: center; }
  figure img { max-width: 100%; height: auto; }
  .caption {
    font-size: 17px;
    color: #64748b;
    margin-top: 6px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 34px;
    align-items: center;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
  .callout.warn {
    border-left-color: #d97706;
    background: #fffbeb;
  }
  .callout.good {
    border-left-color: #059669;
    background: #ecfdf5;
  }
  .callout.bad {
    border-left-color: #dc2626;
    background: #fef2f2;
  }
  .callout.muted {
    border-left-color: #6b7280;
    background: #f9fafb;
  }
  section.compact {
    font-size: 21px;
  }
  section.compact h2 {
    font-size: 33px;
  }
  section.compact table {
    font-size: 0.98em;
  }
  section.compact li {
    margin: 0.14em 0;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Convolutional Neural Networks

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 3 · 27 January*

---

## Lecture outline

- Why convolutions for grid-like data
- The convolution operation: filters, stride and padding
- Pooling and convolutional network structure
- Backpropagation through convolution
- Batch normalization and dropout
- From building blocks to a working network

---

## Why convolutions?

A fully connected layer ignores the spatial structure of an image and pays for every pixel-by-pixel connection:

- A 480 by 640 colour image has roughly one million input values.
- A single hidden layer of 100 units would already need about 100 million weights.
- The parameter count grows quickly with image size, and the same pattern must be relearned at every position.

Convolutions replace dense connections with three ideas:

- **Local receptive fields** — each output depends on a small neighbourhood of the input.
- **Shared weights** — the same filter is applied at every spatial position.
- **Translation equivariance** — a shifted pattern produces a shifted response.

The result is far fewer parameters and a strong, useful prior for images, video and other grid-like data.

---

## The convolution operation

<div style="font-size:0.85em;color:#475569;margin-bottom:6px;">
Use the sliders to move the 3×3 vertical edge detector. The receptive field in
the input is highlighted in blue and the corresponding output cell in amber;
only the output for the current position is shown.
</div>

<iframe src="demos/convolution/index.html" title="Interactive convolution demo" style="width:100%;height:435px;border:0;border-radius:10px;"></iframe>

---

## Filters, channels and feature maps

- A filter is a small learnable weight tensor. In a colour image it spans all input channels at once.
- Sliding one filter across the input produces one **feature map**.
- A **filter bank** with many filters produces many feature maps, one per learned pattern.
- Early filters tend to detect edges, corners and colour contrasts; deeper filters combine them into textures and parts.
- The number of parameters in a convolutional layer depends on filter size and channel counts — not on the image width and height.

<div class="callout">

Convolution is an example of a strong architectural prior: it tells the model that nearby pixels are related and that the same pattern is meaningful in different places.

</div>

---

## Stride, padding and filter size

<div style="font-size:0.85em;color:#475569;margin-bottom:6px;">
Change the filter size <em>k</em>, padding <em>p</em> and stride <em>s</em> to see
how the output size changes. Padding adds a border of zeros and stride controls
how far the filter moves between output positions.
</div>

<iframe src="demos/stride_padding/index.html" title="Interactive stride, padding and filter-size demo" style="width:100%;height:450px;border:0;border-radius:10px;"></iframe>

---

## Reading the three controls

- **Filter size** sets the local receptive field. Larger filters see more context but cost more parameters.
- **Stride** controls how far the filter moves between output positions. Stride greater than one downsamples the feature map.
- **Padding** adds a border, usually zeros. It can preserve spatial size and let filters respond near image edges.
- Not every combination of input size, filter size, padding and stride is valid: the filter must fit at every visited position.

<div class="callout good">

Stacking small filters is often better than using one large filter: several 3×3 convolutions see a similar area with fewer parameters and extra nonlinearities between them.

</div>

---

## Pooling

Pooling summarises a local neighbourhood and reduces the spatial resolution of a feature map.

- **Max pooling** keeps the strongest response in each window.
- **Average pooling** keeps the average response.
- Pooling windows usually use stride equal to their size, so non-overlapping regions are summarised.
- Pooling has no learnable parameters in the common max and average forms.

Why use it?

- It introduces tolerance to small shifts and distortions.
- It increases the receptive field of later layers.
- It reduces compute and memory for deeper layers.

---

## Convolutional network anatomy

A typical convolutional classifier alternates feature extraction and classification:

- **Feature extraction:** convolution → activation → pooling, repeated with more filters and smaller spatial maps.
- **Classification head:** flatten the final feature maps and pass them through one or more fully connected layers to class scores.
- **Hierarchy:** early layers capture local edges, middle layers capture textures and parts, and deeper layers capture objects.

Classic examples:

- **LeNet** for handwritten digits: a compact convolutional classifier with pooling and dense layers.
- **VGG** for ImageNet: deep stacks of small 3×3 convolutions followed by pooling and a large classifier head.

---

## Backpropagation through convolution

Convolution is a linear operation with shared weights, so it fits the same forward/backward layer contract as a dense layer.

- **Forward pass:** slide each filter over the input and cache the values needed for the backward pass.
- **Gradient with respect to the input:** spread each output gradient back over the input positions that contributed to it, using the flipped filter. This is often described as a transposed or full convolution.
- **Gradient with respect to a filter:** correlate the input with the output gradient; every position where the filter was applied contributes.
- **Weight sharing:** because the same filter is reused, its gradient is the sum of contributions from all spatial positions.

<div class="callout muted">

The same gradient check from Lecture 2 should pass for a convolutional layer. Numerical gradient checks are slow but are a powerful way to verify your backward pass.

</div>

---

## Batch normalization

Batch normalization normalizes layer activations across a mini-batch before they are passed on.

- It adds learnable scale and shift parameters so the layer can still represent the identity if needed.
- In training, it uses the current mini-batch statistics; at evaluation time it uses running averages collected during training.
- Benefits: more stable training, less sensitivity to initialization, improved gradient flow and a mild regularization effect.
- Plain normalization can be too restrictive; the learnable scale and shift restore flexibility.
- The original explanation based on “internal covariate shift” has been questioned — the optimization benefits remain, but the mechanism is still studied.

---

## Dropout

Dropout randomly removes units during training to discourage co-adaptation.

- During training, each unit is dropped with probability *p*, and the remaining activations are rescaled so the expected output stays comparable.
- The network cannot rely on one specific neuron; it learns redundant, distributed representations.
- It can be viewed as training an ensemble of many subnetworks that share parameters.
- At standard evaluation time, dropout is switched off and activations are scaled; **inverted dropout** instead scales during training so evaluation uses the network normally.
- Keeping dropout on at test time is the basis of Monte Carlo dropout for uncertainty estimation.

---

## From blocks to a working network

Modern frameworks provide these operations as composable modules:

- PyTorch: `Conv2d`, `MaxPool2d`, `BatchNorm2d`, `Dropout`, `Linear`.
- TensorFlow/Keras: `Conv2D`, `MaxPooling2D`, `BatchNormalization`, `Dropout`, `Dense`.
- JAX and other libraries expose the same building blocks through functional or module APIs.

Practical advice:

- Start with a small, well-understood architecture before scaling up.
- Check tensor shapes after every layer.
- Verify the backward pass on a tiny example.
- Keep track of parameters, compute and receptive field, not only accuracy.

---

## Summary and next lecture

**Key takeaways**

- Convolution gives local receptive fields, shared weights and translation equivariance.
- Stride, padding, filter size and pooling control spatial resolution and receptive field.
- Backpropagation through convolution reuses the same gradient machinery as dense layers.
- Batch normalization and dropout make deep convolutional networks easier to train.
- Convolutions are a strong prior, but the optimal architecture depends on the task and the amount of data.

**Next:** Lecture 4 — Architectures, segmentation and detection.

**Reading:** *Dive into Deep Learning* — [Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html) and [Modern Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-modern/index.html).
