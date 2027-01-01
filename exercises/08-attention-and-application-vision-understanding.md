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

**Transformers and Beyond**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 8*

---

## Problem 1 — Why a ResNet50 for CT classification?

**Given:** a dataset of 1,000 labeled CT images of size $1\times512\times512$ with three classes: background (no liver pixels), liver (liver pixels present) and tumor (tumor pixels present). There are 156 validation images with pixelwise labels and 154 unlabeled test images. Pixel values are clipped between $-300$ and $200$ to increase contrast.

**Task:** You decide that a ResNet50 should be a good starting point. Briefly explain why.

- Do not use pretrained weights or fine-tuning in this exercise.
- Prebuilt models from libraries such as Torchvision or HuggingFace are allowed.

---

## Problem 2 — Pretraining and fine-tuning BERT

**Given:** you have trained a Transformer classifier on the news dataset from scratch. Pretrained BERT weights, trained on a massive text corpus, are available through HuggingFace.

**Task:**

1. Explain why the pretrained weights could significantly improve the classifier.
2. Explain what fine-tuning the pretrained model on the news dataset means.
3. What would you expect to observe compared with training from scratch?

---

## Problem 3 — Layer representations and model size

**Given:** a trained Transformer classifier with several layers.

**Task:**

1. You extract representations from the last, second-to-last, third-to-last and fourth-to-last layers, apply dimensionality reduction and plot a 2D visualization for each layer. What do you expect to observe, and what would the plots tell you about the layers?
2. Based on these findings, you consider removing several layers and training a smaller model. Discuss the trade-offs between model size, accuracy and computational efficiency.
