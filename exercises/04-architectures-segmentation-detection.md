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

**Architectures, Segmentation and Detection**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 4*

---

## Understanding — ResNet, transposed convolution and segmentation

1. **ResNet50 for CT classification:** briefly explain why ResNet50 is a good starting point for 3-class CT image classification without pretrained weights. You may use a prebuilt ResNet50 architecture, but no pretrained weights.
2. **Transposed convolution:** explain how fractional strided convolution (deconvolution / transposed convolution) can build a segmentation network and perform upsampling.
3. **Improving FCN-32s:** describe improvements to the FCN-32s architecture and argue why they will help.

---

## Practical 1 — FCN-32s segmentation

Implement the Fully Convolutional Network FCN-32s with **bilinear upsampling** on the provided segmentation data.

- Base network: VGG-16, with the two fully connected layers converted to convolutional layers.
- Add the upsampling layer to produce pixel-wise predictions at input resolution.
- Describe your implementation.
- Report **mean accuracy** and **mean IoU**, overall and per class.

**Oxford-IIIT Pet variant:** use the segmentation targets (background, foreground, boundary). Merge boundary pixels into the background for binary segmentation. Report mean accuracy and mean IoU on the test set both for all pixels and for only pixels that were originally background or foreground. Discuss the results.

**Discussion:** describe improvements to the architecture and argue why they will help.

---

## Practical 2 — ResNet50 CT classifier

Train a ResNet50 for 3-class CT classification **from scratch** (prebuilt architecture allowed; no pretrained weights).

- Data: 1000 training images of size $1\times512\times512$; 156 validation images with pixel-wise labels; 154 unlabeled test images. Clip pixel values to $[-300, 200]$.
- Classes: background (0), liver (1), tumor (2).
- Labels: an image gets a class if any pixel has that class; tumor overrides liver.
- Tasks: plot the training loss and overall and class-wise validation accuracy; report and discuss the results.

<div class="callout">

The provided exercise bank contains no exercise on object detection or open-vocabulary models.

</div>
